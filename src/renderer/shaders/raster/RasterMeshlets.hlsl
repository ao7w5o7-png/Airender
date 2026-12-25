// The camera's mesh instances as meshlets (PrimaryRaster, RasterMeshlets.h, docs/architecture.md §8.23): thread group
// i draws the i-th meshlet of the list RasterCull.hlsl made (kRasterMeshletList, or the late kRasterMeshletLateList),
// each of its vertices loaded and transformed once from its mesh's vertex buffer, its triangles from their 8-bit
// corners, with the ids the rays' hits use (the mesh's triangle). A draw takes the meshlets of instances of cutout
// materials (kRasterEntriesCutouts, for the pixel shader with the alpha test) or the others (kRasterEntriesStart), as
// the cascades' cluster draws do (RasterClusters.hlsli), whose pixel shaders it shares.

#include "RasterAccess.hlsli"

// RasterClusters.hlsli's outputs, in their order (the pixel shaders read these).
struct RasterMeshletVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0; // a cutout draw's (0 in the others)
};

struct RasterMeshletPrimitive
{
    uint instance : INSTANCE;   // scene instance + 1
    uint primitive : PRIMITIVE; // HitInfo::primitive: the mesh's triangle
    uint material : MATERIAL;   // the instance's
};

[outputtopology("triangle")]
[numthreads(64, 1, 1)] // kRasterMeshThreads
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex,
          out vertices RasterMeshletVertex vertices[kClusterMaxVertices],
          out indices uint3 triangles[kClusterMaxTriangles],
          out primitives RasterMeshletPrimitive primitives[kClusterMaxTriangles])
{
    // The rows' last groups lie beyond the list: they read its last meshlet and output nothing (no branch before
    // SetMeshOutputCounts: the compiler would copy the call into both sides, which the validator rejects).
    // A cutout draw's meshlets run backwards from its list's end (kRasterCounts).
    StructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    uint count = counts[g.entries != kRasterEntriesStart ? kRasterCounts + g.view : g.view];
    uint index = groupId.y * kRasterGroupsX + groupId.x;
    StructuredBuffer<uint2> culled = ResourceDescriptorHeap[g.culled];
    uint at = min(index, count - 1u);
    uint2 entry = culled[g.entries != kRasterEntriesStart ? g.first - at : g.first + at];
    InstanceData instance = LoadInstance(entry.x);
    StructuredBuffer<RasterMeshlet> meshlets = ResourceDescriptorHeap[g.meshlets];
    RasterMeshlet m = meshlets[entry.y & ~kRasterMeshletCutout];
    bool cutout = (entry.y & kRasterMeshletCutout) != 0u;
    bool drawn = index < count && cutout == (g.entries != kRasterEntriesStart);
    uint vertexCount = drawn ? m.counts & 0xFFFFu : 0u;
    uint triangleCount = drawn ? m.counts >> 16u : 0u;
    SetMeshOutputCounts(vertexCount, triangleCount);
    StructuredBuffer<uint> meshletVertices = ResourceDescriptorHeap[g.meshletVertices];
    for (uint v = thread; v < vertexCount; v += kRasterMeshThreads)
    {
        Vertex vertex = LoadVertex(instance, meshletVertices[m.vertexOffset + v]);
        vertices[v].position = RasterClip(RasterToWorld(instance, vertex.position));
        vertices[v].uv = cutout ? float2(vertex.u, vertex.v) : float2(0.0f, 0.0f);
    }
    StructuredBuffer<uint> meshletTriangles = ResourceDescriptorHeap[g.meshletTriangles];
    for (uint k = thread; k < triangleCount; k += kRasterMeshThreads)
    {
        uint corners = meshletTriangles[m.triangleOffset + k];
        triangles[k] = uint3(corners & 0xFFu, (corners >> 8u) & 0xFFu, (corners >> 16u) & 0xFFu);
        RasterMeshletPrimitive p;
        p.instance = entry.x + 1u;
        p.primitive = m.firstTriangle + k;
        p.material = instance.materialIndex;
        primitives[k] = p;
    }
}
