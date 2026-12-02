// The frame's clusters for raster views (slots::kClusterDrawList): the same as the TLAS's, as (scene
// instance, slot) pairs. Mode 0 copies the traversal's picks; mode 1 adds the coarsest clusters of the
// instances it did not traverse (their mesh's coarse BLAS holds those).

#include "air/renderer/shader/ClusterShared.h"

[[vk::push_constant]] ConstantBuffer<ClusterDrawListConstants> g : register(b0);

void Append(RWStructuredBuffer<uint2> list, uint at, uint2 pair)
{
    if (at < g.capacity)
    {
        list[at] = pair;
    }
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint2> list = ResourceDescriptorHeap[g.list];
    RWStructuredBuffer<uint> count = ResourceDescriptorHeap[g.count];
    if (g.mode == 0u)
    {
        StructuredBuffer<ClusterQueueState> state = ResourceDescriptorHeap[g.state];
        if (id.x >= min(state[0].count, g.maxSelected))
        {
            return;
        }
        StructuredBuffer<uint2> selected = ResourceDescriptorHeap[g.selected];
        uint2 pick = selected[id.x];
        uint at;
        InterlockedAdd(count[0], 1u, at);
        Append(list, at, uint2(g.firstInstance + pick.x, pick.y));
        return;
    }
    if (id.x >= g.instanceCount)
    {
        return;
    }
    StructuredBuffer<uint> traversed = ResourceDescriptorHeap[g.traversedFlags];
    if (traversed[id.x] != 0u)
    {
        return;
    }
    StructuredBuffer<ClusterInstanceData> instances = ResourceDescriptorHeap[g.instances];
    StructuredBuffer<uint2> meshCoarse = ResourceDescriptorHeap[g.meshCoarse];
    StructuredBuffer<uint> coarseGroups = ResourceDescriptorHeap[g.coarseGroups];
    StructuredBuffer<ClusterGroupData> groups = ResourceDescriptorHeap[g.groups];
    uint2 range = meshCoarse[instances[id.x].mesh];
    for (uint k = 0u; k < range.y; ++k)
    {
        ClusterGroupData group = groups[coarseGroups[range.x + k]];
        if (group.firstSlot == kClusterNotResident)
        {
            continue; // not streamed in yet: neither is the coarse BLAS
        }
        uint at;
        InterlockedAdd(count[0], group.clusterCount, at);
        for (uint c = 0u; c < group.clusterCount; ++c)
        {
            Append(list, at + c, uint2(g.firstInstance + id.x, group.firstSlot + c));
        }
    }
}
