// A raster view's clusters (PrimaryRaster, docs/architecture.md §8.23): thread group i draws the view's i-th
// cluster of the frame's level of detail (RasterCull.hlsl), its vertices from the geometry pool and its
// triangles from their 8-bit indices (ClusterShared.h), with the ids the trace's hits use. A draw takes the
// clusters of cutout materials (RasterDrawConstants::cutouts, for the pixel shaders with the alpha test) or the
// others: the opaque ones keep a pixel shader without discard, whose depth test runs before it. A terrain's cluster
// (§8.30), never a cutout: its 81 vertices from the vertex pool, its triangles from its slot's template
// (TerrainAccess.hlsli). A cutout draw's vertices carry their texture coordinates and its triangles their material
// for the pixel shaders' test (MaterialCutsOut), which so read no cluster data: the geometry pool stays in the state of
// non-pixel shaders, as DirectStorage writes into it while frames draw (docs/architecture.md §8.33).

#include "RasterAccess.hlsli"
#include "air/renderer/shader/TerrainAccess.hlsli"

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
    uint material : MATERIAL;   // the scene's (ClusterSlotData::material)
};

[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex,
          out vertices RasterClusterVertex vertices[kClusterMaxVertices],
          out indices uint3 triangles[kClusterMaxTriangles],
          out primitives RasterClusterPrimitive primitives[kClusterMaxTriangles])
{
    // The rows' last groups lie beyond the view's clusters: they read its last one and output nothing. (A
    // view without clusters launches no group. No branch before SetMeshOutputCounts: the compiler would
    // copy the call into both sides, which the validator rejects.)
    // A cutout draw's clusters run backwards from its list's end (kRasterCounts).
    StructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    uint count = counts[g.cutouts != 0u ? kRasterCounts + g.view : g.view];
    uint index = groupId.y * kRasterGroupsX + groupId.x;
    bool active = index < count;
    StructuredBuffer<uint2> culled = ResourceDescriptorHeap[g.culled];
    uint at = min(index, count - 1u);
    uint2 entry = culled[g.cutouts != 0u ? g.first - at : g.first + at];
    InstanceData instance = LoadInstance(entry.x);
    bool terrain = (instance.flags & kInstanceTerrain) != 0u;
    // A clustered mesh's slot table and geometry pool, or the terrain's vertex pool and info buffer (the same
    // descriptors, read as what they are below).
    ClusterSlotData s = (ClusterSlotData)0;
    uint mask = 0u;
    if (terrain)
    {
        ByteAddressBuffer info = ResourceDescriptorHeap[instance.indexBuffer];
        mask = TerrainSlotMask(info.Load(kTerrainSlotOffset + entry.y * 4u));
    }
    else
    {
        StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[instance.vertexBuffer];
        s = slots[entry.y];
    }
    bool cutout = !terrain && ClusterIsCutout(s.counts);
    bool drawn = active && cutout == (g.cutouts != 0u);
    uint triangleCount = drawn ? (terrain ? 128u - 4u * countbits(mask) : ClusterTriangleCount(s.counts)) : 0u;
    uint vertexCount = drawn ? (terrain ? kTerrainNodeVertices : ClusterVertexCount(s.counts)) : 0u;
    SetMeshOutputCounts(vertexCount, triangleCount);
    ByteAddressBuffer pool = ResourceDescriptorHeap[terrain ? instance.vertexBuffer : instance.indexBuffer];
    uint vertexBase = terrain ? entry.y * kTerrainNodeVertices : s.vertexOffset;
    for (uint v = thread; v < vertexCount; v += 128u)
    {
        float3 p = asfloat(pool.Load3((vertexBase + v) * 16u)); // ClusterVertex::position, TerrainVertex::position
        vertices[v].position = RasterClip(RasterToWorld(instance, p));
        vertices[v].uv = cutout ? ClusterVertexUv(pool, s, v) : float2(0.0f, 0.0f);
    }
    if (thread < triangleCount)
    {
        ByteAddressBuffer info = ResourceDescriptorHeap[instance.indexBuffer]; // the terrain's templates
        triangles[thread] =
            terrain ? TerrainTemplateTriangle(info, mask, thread) : ClusterTriangleVertices(pool, s, thread);
        RasterClusterPrimitive p;
        p.instance = entry.x + 1u;
        p.primitive = ClusterHitPrimitive(thread, entry.y);
        p.material = terrain ? instance.materialIndex : s.material;
        primitives[thread] = p;
    }
}
