// A raster view's clusters (PrimaryRaster, docs/architecture.md §8.23): thread group i draws the view's i-th
// cluster of the frame's level of detail (RasterCull.hlsl), its vertices from the geometry pool and its
// triangles from their 8-bit indices (ClusterShared.h), with the ids the trace's hits use.

#include "RasterAccess.hlsli"

struct RasterClusterVertex
{
    float4 position : SV_Position;
};

struct RasterClusterPrimitive
{
    uint instance : INSTANCE;   // scene instance + 1
    uint primitive : PRIMITIVE; // HitInfo::primitive (ClusterHitPrimitive)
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
    StructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    uint count = counts[g.view];
    uint index = groupId.y * kRasterGroupsX + groupId.x;
    bool active = index < count;
    StructuredBuffer<uint2> culled = ResourceDescriptorHeap[g.culled];
    uint2 entry = culled[g.first + min(index, count - 1u)];
    InstanceData instance = LoadInstance(entry.x);
    StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[instance.vertexBuffer];
    ClusterSlotData s = slots[entry.y];
    uint triangleCount = active ? ClusterTriangleCount(s.counts) : 0u;
    uint vertexCount = active ? ClusterVertexCount(s.counts) : 0u;
    SetMeshOutputCounts(vertexCount, triangleCount);
    ByteAddressBuffer pool = ResourceDescriptorHeap[instance.indexBuffer];
    for (uint v = thread; v < vertexCount; v += 128u)
    {
        float3 p = asfloat(pool.Load3((s.vertexOffset + v) * 16u)); // ClusterVertex::position
        vertices[v].position = RasterClip(RasterToWorld(instance, p));
    }
    if (thread < triangleCount)
    {
        uint at = s.indexOffset + thread * 3u;
        uint2 words = pool.Load2(at & ~3u);
        uint shift = (at & 3u) * 8u;
        uint bits = shift == 0u ? words.x : (words.x >> shift) | (words.y << (32u - shift));
        triangles[thread] = uint3(bits & 0xFFu, (bits >> 8u) & 0xFFu, (bits >> 16u) & 0xFFu);
        RasterClusterPrimitive p;
        p.instance = entry.x + 1u;
        p.primitive = ClusterHitPrimitive(thread, entry.y);
        primitives[thread] = p;
    }
}
