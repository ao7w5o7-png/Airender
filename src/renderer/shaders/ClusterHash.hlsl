// Every picked cluster's part of its instance's hash (ClusterPickHash), summed per instance: with the instance's pick
// count, what ClusterScan compares with what the instance's BLAS was built from (and zeroes for the next build). One
// thread per pick, after the traversal: inside its steps the hash's work slowed them down by a third (few threads,
// each looping over a group's clusters). The picks of many instances come interleaved: the lanes of each instance add
// their sum at once, a 64-bit atomic.

#include "ClusterCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<ClusterHashConstants> g : register(b0);

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<ClusterQueueState> state = ResourceDescriptorHeap[g.state];
    uint count = min(state[0].count, g.maxSelected);
    if (id.x >= count)
    {
        return;
    }
    StructuredBuffer<uint2> selected = ResourceDescriptorHeap[g.selected];
    RWByteAddressBuffer hashes = ResourceDescriptorHeap[g.hashes];
    uint2 pick = selected[id.x];
    uint64_t h = ClusterPickHash(pick.y);
    uint4 lanes = WaveMatch(pick.x);
    uint64_t sum = WaveMultiPrefixSum(h, lanes) + h;
    uint last = lanes.w != 0u ? 96u + firstbithigh(lanes.w)
                : lanes.z != 0u ? 64u + firstbithigh(lanes.z)
                : lanes.y != 0u ? 32u + firstbithigh(lanes.y)
                                : firstbithigh(lanes.x);
    if (WaveGetLaneIndex() == last) // the instance's last lane holds their sum
    {
        hashes.InterlockedAdd64(pick.x * 8u, sum);
    }
}
