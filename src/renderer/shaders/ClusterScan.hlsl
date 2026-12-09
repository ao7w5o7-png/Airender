// Which instances' cluster BLAS this frame builds, and from where: one thread per instance. An instance whose picks
// (their count and hash) and block (ClusterBlasRecord) are what its block's BLAS was built from keeps it; any other
// traversed one takes a range of the CLAS address array with an atomic add (the ranges need no order), then an
// argument of the explicit build into its block if the block holds its clusters, else of the arena's build (its
// block too small or none yet: the CPU sees its count a few frames later). An instance without picks takes its
// mesh's coarse BLAS, or the shared level ClusterSeed chose for it.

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
    RWStructuredBuffer<ClusterBlasBuilt> built = ResourceDescriptorHeap[g.built];
    RWStructuredBuffer<uint> verdicts = ResourceDescriptorHeap[g.verdicts];
    RWStructuredBuffer<uint> cursors = ResourceDescriptorHeap[g.cursors];
    RWStructuredBuffer<uint> blasCounts = ResourceDescriptorHeap[g.blasCounts];

    uint n = counts[id.x];
    ClusterBlasBuilt last = built[id.x];
    cursors[id.x] = kClusterNoRange;
    if (n == 0u)
    {
        StructuredBuffer<uint> traversed = ResourceDescriptorHeap[g.traversedFlags];
        uint flag = traversed[id.x];
        if (flag >= kClusterTraversedShared)
        {
            verdicts[id.x] = kClusterBlasShared | (flag - kClusterTraversedShared);
            InterlockedAdd(blasCounts[4], 1u); // ClusterBlasCounts::sharedInstances
        }
        else
        {
            verdicts[id.x] = kClusterBlasCoarse;
        }
        if (last.count != 0u)
        {
            last.count = 0u; // its block is built again when it is traversed again
            built[id.x] = last;
        }
        return;
    }
    RWByteAddressBuffer hashes = ResourceDescriptorHeap[g.hashes];
    StructuredBuffer<ClusterBlasRecord> records = ResourceDescriptorHeap[g.records];
    uint2 hash = hashes.Load2(id.x * 8u);
    hashes.Store2(id.x * 8u, uint2(0u, 0u)); // for the next build's sums
    ClusterBlasRecord record = records[id.x];
    bool fits = record.capacity >= n && (record.addressLow | record.addressHigh) != 0u;
    if (fits && last.count == n && last.hashLow == hash.x && last.hashHigh == hash.y &&
        last.generation == record.generation)
    {
        verdicts[id.x] = kClusterBlasKept;
        InterlockedAdd(blasCounts[3], 1u); // ClusterBlasCounts::kept
        return;
    }
    RWStructuredBuffer<ClusterQueueState> state = ResourceDescriptorHeap[g.state];
    // The ranges fit the CLAS address array: an instance counts only the picks the traversal stored (maxSelected).
    uint offset;
    InterlockedAdd(state[g.allocator].count, n, offset);
    cursors[id.x] = offset;
    InterlockedAdd(blasCounts[2], n); // ClusterBlasCounts::clusters
    // D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS: count, stride, address of the first.
    uint low = g.clasArrayLow + offset * 8u;
    uint carry = low < g.clasArrayLow ? 1u : 0u;
    uint4 arg = uint4(n, 8u, low, g.clasArrayHigh + carry);
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.blasArgs];
    uint k;
    if (fits)
    {
        InterlockedAdd(blasCounts[0], 1u, k); // ClusterBlasCounts::rebuilt
        args.Store4(k * 16u, arg);
        RWStructuredBuffer<uint2> destinations = ResourceDescriptorHeap[g.destinations];
        destinations[k] = uint2(record.addressLow, record.addressHigh);
        ClusterBlasBuilt now;
        now.count = n;
        now.hashLow = hash.x;
        now.hashHigh = hash.y;
        now.generation = record.generation;
        built[id.x] = now;
        verdicts[id.x] = kClusterBlasRebuilt | k;
    }
    else
    {
        InterlockedAdd(blasCounts[1], 1u, k); // ClusterBlasCounts::arena
        args.Store4(g.arenaArgs + k * 16u, arg);
        last.count = 0u; // its block holds nothing of this frame's
        built[id.x] = last;
        verdicts[id.x] = kClusterBlasArena | k;
    }
}
