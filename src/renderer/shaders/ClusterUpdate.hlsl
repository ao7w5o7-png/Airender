// Writes the frame's changes to the group, slot and BLAS record tables (groups that became resident or were
// evicted, the slots of the clusters streamed in, the instances whose BLAS block moved): records of a table index,
// an element index and 32 bytes, the element (ClusterGroupData and ClusterSlotData are 32 bytes, ClusterBlasRecord
// the first 16). A thread group per record: its first thread writes the record, and a slot's threads together make
// its sphere (slots::kClusterSlotSpheres) from its cluster's vertices in the pool (there since its CLAS was sized) and
// check whether its triangles split in halves, which its record's counts then say (kClusterHalves).

#include "air/renderer/shader/ClusterAccess.hlsli"

[[vk::push_constant]] ConstantBuffer<ClusterUpdateConstants> g : register(b0);

static const uint kThreads = 32u;
groupshared float3 gLo[kThreads];
groupshared float3 gHi[kThreads];
groupshared float gFar[kThreads];
groupshared uint gWhole; // 1: a slot's triangle lies beyond its half's vertices (ClusterTriangleInHalf)

[numthreads(32, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    // Rows of kClusterUpdateRowGroups records; the last row's groups beyond them write nothing (they do not return:
    // every thread reaches the barriers).
    uint record = groupId.y * kClusterUpdateRowGroups + groupId.x;
    bool valid = record < g.count;
    ByteAddressBuffer records = ResourceDescriptorHeap[g.records];
    uint at = g.offset + min(record, g.count - 1u) * 40u;
    uint table = records.Load(at);
    uint index = records.Load(at + 4u);
    uint4 a = records.Load4(at + 8u);
    uint4 b = records.Load4(at + 24u);
    if (thread == 0u)
    {
        gWhole = 0u;
    }
    if (valid && thread == 0u)
    {
        if (table == 0u)
        {
            RWStructuredBuffer<ClusterGroupData> groups = ResourceDescriptorHeap[g.groups];
            ClusterGroupData e;
            e.center = asfloat(a.xyz);
            e.radius = asfloat(a.w);
            e.error = asfloat(b.x);
            e.firstSlot = b.y;
            e.clusterCount = b.z;
            e.pad0 = b.w;
            groups[index] = e;
        }
        else if (table == 2u)
        {
            RWStructuredBuffer<ClusterBlasRecord> blasRecords = ResourceDescriptorHeap[g.blasRecords];
            ClusterBlasRecord e;
            e.addressLow = a.x;
            e.addressHigh = a.y;
            e.capacity = a.z;
            e.generation = a.w;
            blasRecords[index] = e;
        }
    }
    // A slot's sphere around its vertices: the centre of their box, the radius the farthest one's distance, made larger
    // by more than the rounding of the distances (it bounds them exactly as the raster draws them). Each thread takes
    // every kThreads-th vertex (ClusterSlotData::vertexOffset in a.x, counts in a.z).
    uint count = valid && table == 1u ? ClusterVertexCount(a.z) : 0u;
    ByteAddressBuffer pool = ResourceDescriptorHeap[g.pool];
    float3 lo = float3(3.4e38f, 3.4e38f, 3.4e38f);
    float3 hi = -lo;
    for (uint v = thread; v < count; v += kThreads)
    {
        float3 p = asfloat(pool.Load3((a.x + v) * 16u)); // ClusterVertex::position
        lo = min(lo, p);
        hi = max(hi, p);
    }
    gLo[thread] = lo;
    gHi[thread] = hi;
    GroupMemoryBarrierWithGroupSync();
    for (uint i = 0u; i < kThreads; ++i)
    {
        lo = min(lo, gLo[i]);
        hi = max(hi, gHi[i]);
    }
    float3 centre = count > 0u ? 0.5f * (lo + hi) : float3(0.0f, 0.0f, 0.0f);
    float far2 = 0.0f;
    for (uint u = thread; u < count; u += kThreads)
    {
        float3 d = asfloat(pool.Load3((a.x + u) * 16u)) - centre;
        far2 = max(far2, dot(d, d));
    }
    gFar[thread] = far2;
    // Its triangles (ClusterSlotData::indexOffset in a.y), each within its half's vertices or not.
    uint triangles = count > 0u ? ClusterTriangleCount(a.z) : 0u;
    for (uint t = thread; t < triangles; t += kThreads)
    {
        uint3 corners = ClusterLoadTriangle(pool, a.y + t * 3u);
        if (!ClusterTriangleInHalf(t, corners.x, corners.y, corners.z, count))
        {
            InterlockedOr(gWhole, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (valid && table == 1u && thread == 0u)
    {
        RWStructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[g.slots];
        ClusterSlotData e;
        e.vertexOffset = a.x;
        e.indexOffset = a.y;
        e.counts = a.z | (count > 0u && gWhole == 0u ? kClusterHalves : 0u);
        e.material = a.w;
        e.refinedGroup = b.x;
        e.group = b.y;
        e.clasLow = b.z;
        e.clasHigh = b.w;
        slots[index] = e;
    }
    if (count > 0u && thread == 0u)
    {
        for (uint j = 0u; j < kThreads; ++j)
        {
            far2 = max(far2, gFar[j]);
        }
        RWStructuredBuffer<float4> spheres = ResourceDescriptorHeap[g.spheres];
        spheres[index] = float4(centre, sqrt(far2) * 1.0001f + 1e-6f);
    }
}
