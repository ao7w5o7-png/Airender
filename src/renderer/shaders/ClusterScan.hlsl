// Where each instance's picked clusters go in the CLAS address array, and the cluster BLAS build's
// arguments: one thread per instance takes its range with an atomic add (the ranges need no order), then
// writes its count and its part of the array (0 clusters for an instance that takes its coarse BLAS: an
// empty BLAS nobody uses).

#include "air/renderer/shader/ClusterShared.h"

[[vk::push_constant]] ConstantBuffer<ClusterScanConstants> g : register(b0);

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.instanceCount)
    {
        return;
    }
    StructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    RWStructuredBuffer<uint> cursors = ResourceDescriptorHeap[g.cursors];
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.blasArgs];
    RWStructuredBuffer<ClusterQueueState> state = ResourceDescriptorHeap[g.state];

    uint n = counts[id.x];
    uint offset = 0u;
    if (n > 0u)
    {
        InterlockedAdd(state[g.allocator].count, n, offset);
    }
    // The selection never holds more than maxSelected (the traversal dropped the rest).
    n = offset >= g.maxSelected ? 0u : min(n, g.maxSelected - offset);
    cursors[id.x] = offset;
    // D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS: count, stride, address of the first.
    uint low = g.clasArrayLow + offset * 8u;
    uint carry = low < g.clasArrayLow ? 1u : 0u;
    args.Store4(id.x * 16u, uint4(n, 8u, low, g.clasArrayHigh + carry));
}
