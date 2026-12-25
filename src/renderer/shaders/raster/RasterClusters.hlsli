// A raster view's clusters (PrimaryRaster, docs/architecture.md §8.23): thread group i draws the view's i-th
// cluster of the frame's level of detail (RasterCull.hlsl), its vertices from the geometry pool and its
// triangles from their 8-bit indices (ClusterShared.h), with the ids the trace's hits use. A cascade's
// draw takes the clusters of cutout materials (kRasterEntriesCutouts, for the pixel shaders with the alpha
// test) or the others: the opaque ones keep a pixel shader without discard, whose depth test runs before it. The
// camera's draws take its clusters that split in halves (kClusterHalves), two thread groups each, a half of its
// triangles and the vertices they use in each, with half the outputs (RasterClusterHalves.hlsl, AIR_RASTER_HALVES),
// and the others whole (kRasterEntriesWhole), of every material both. A terrain's cluster (§8.30), never a cutout:
// its 81 vertices from the vertex pool, its triangles from its slot's template (TerrainAccess.hlsli). A cutout's
// vertices carry their texture coordinates and its triangles their material for the pixel shaders' test
// (MaterialCutsOut; kInvalidIndex: the cluster is no cutout), which so read no cluster data: the geometry pool stays in
// the state of non-pixel shaders, as DirectStorage writes into it while frames draw (docs/architecture.md §8.33).
#ifndef AIR_PT_RASTER_CLUSTERS_HLSLI
#define AIR_PT_RASTER_CLUSTERS_HLSLI

#include "RasterAccess.hlsli"
#include "air/renderer/shader/TerrainAccess.hlsli"

#include "air/renderer/shader/PlantSway.hlsli"

// The pixel shaders' inputs (RasterClusterIds.hlsl, RasterClusterIdsCutout.hlsl, RasterClusterCutout.hlsl) declare
// these in this order.
struct RasterClusterVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0; // a cutout draw's (0 in the others)
};

struct RasterClusterPrimitive
{
    uint instance : INSTANCE;   // scene instance + 1
    uint primitive : PRIMITIVE; // HitInfo::primitive (ClusterHitPrimitive)
    uint material : MATERIAL;   // a cutout's (ClusterSlotData::material), else kInvalidIndex
};

#ifdef AIR_RASTER_HALVES
static const uint kParts = 2u; // thread groups per cluster
#else
static const uint kParts = 1u;
#endif
static const uint kOutputVertices = kClusterMaxVertices / kParts;
static const uint kOutputTriangles = kClusterMaxTriangles / kParts;

[outputtopology("triangle")]
[numthreads(64, 1, 1)] // kRasterMeshThreads
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex,
          out vertices RasterClusterVertex vertices[kOutputVertices],
          out indices uint3 triangles[kOutputTriangles],
          out primitives RasterClusterPrimitive primitives[kOutputTriangles])
{
    // The rows' last groups lie beyond the view's clusters: they read its last one and output nothing. (A
    // view without clusters launches no group. No branch before SetMeshOutputCounts: the compiler would
    // copy the call into both sides, which the validator rejects.)
    // A draw from the end (kRasterEntriesCutouts, kRasterEntriesWhole) takes its clusters backwards from its list's end
    // (kRasterCounts).
    StructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    bool fromEnd = g.entries != kRasterEntriesStart;
    uint count = counts[fromEnd ? kRasterCounts + g.view : g.view];
    uint group = groupId.y * kRasterGroupsX + groupId.x;
    uint index = group / kParts;
    uint part = group % kParts; // the half
    bool active = index < count;
    StructuredBuffer<uint2> culled = ResourceDescriptorHeap[g.culled];
    uint at = min(index, count - 1u);
    uint2 entry = culled[fromEnd ? g.first - at : g.first + at];
    // A cluster's slot, from the cut's table beside its instance rather than through the instance's descriptor: the
    // vertices wait for one load less. (A terrain's entry reads a slot it does not use.)
    ClusterSlotData slot = (ClusterSlotData)0;
    if (g.slots != kInvalidIndex)
    {
        StructuredBuffer<ClusterSlotData> slotTable = ResourceDescriptorHeap[g.slots];
        slot = slotTable[entry.y];
    }
    InstanceData instance = LoadInstance(entry.x);
    bool terrain = (instance.flags & kInstanceTerrain) != 0u;
    // A clustered mesh's geometry pool, or the terrain's vertex pool and info buffer (the instance's descriptors,
    // read as what they are below).
    ClusterSlotData s = (ClusterSlotData)0;
    uint mask = 0u;
    if (terrain)
    {
        ByteAddressBuffer info = ResourceDescriptorHeap[instance.indexBuffer];
        mask = TerrainSlotMask(info.Load(kTerrainSlotOffset + entry.y * 4u));
    }
    else
    {
        s = slot;
    }
    bool cutout = !terrain && ClusterIsCutout(s.counts);
#ifdef AIR_RASTER_HALVES
    // (A cluster that does not split lies here only where the list overflowed.) A terrain's always splits: 81 vertices.
    bool drawn = active && (terrain || ClusterSplitsInHalves(s.counts));
#else
    bool drawn = active && (g.entries == kRasterEntriesWhole || cutout == (g.entries == kRasterEntriesCutouts));
#endif
    uint clusterTriangles = terrain ? 128u - 4u * countbits(mask) : ClusterTriangleCount(s.counts);
    uint clusterVertices = terrain ? kTerrainNodeVertices : ClusterVertexCount(s.counts);
    // Its triangles from firstTriangle, and the vertices they use from firstVertex (ClusterHalfFirstVertex).
    uint firstTriangle = part * kOutputTriangles;
    uint triangleCount =
        drawn && clusterTriangles > firstTriangle ? min(clusterTriangles - firstTriangle, kOutputTriangles) : 0u;
    uint firstVertex = kParts > 1u ? ClusterHalfFirstVertex(clusterVertices, part) : 0u;
    uint vertexCount = triangleCount > 0u ? min(clusterVertices, kOutputVertices) : 0u;
    SetMeshOutputCounts(vertexCount, triangleCount);
    ByteAddressBuffer pool = ResourceDescriptorHeap[terrain ? instance.vertexBuffer : instance.indexBuffer];
    uint vertexBase = (terrain ? entry.y * kTerrainNodeVertices : s.vertexOffset) + firstVertex;
    for (uint v = thread; v < vertexCount; v += kRasterMeshThreads)
    {
        float3 p = asfloat(pool.Load3((vertexBase + v) * 16u)); // ClusterVertex::position, TerrainVertex::position
        float3 world = RasterToWorld(instance, p);
        [branch]
        if (g.sway != kInvalidIndex && (instance.flags & kInstanceSways) != 0u)
        {
            PlantSwayFrame d = LoadPlantSway(g.sway, g.swayOffset);
            float3 now;
            float3 before;
            PlantOffsets(d, PlantStandOf(d, instance), world, now, before);
            world += now;
        }
        vertices[v].position = RasterClip(world);
        vertices[v].uv = cutout ? ClusterVertexUv(pool, s, firstVertex + v) : float2(0.0f, 0.0f);
    }
    ByteAddressBuffer info = ResourceDescriptorHeap[instance.indexBuffer]; // the terrain's templates
    for (uint k = thread; k < triangleCount; k += kRasterMeshThreads)
    {
        uint t = firstTriangle + k;
        triangles[k] =
            (terrain ? TerrainTemplateTriangle(info, mask, t) : ClusterTriangleVertices(pool, s, t)) - firstVertex;
        RasterClusterPrimitive p;
        p.instance = entry.x + 1u;
        p.primitive = ClusterHitPrimitive(t, entry.y);
        p.material = cutout ? s.material : kInvalidIndex;
        primitives[k] = p;
    }
}

#endif
