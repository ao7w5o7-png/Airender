// Every picked cluster's CLAS address into its instance's part of the address array.

#include "air/renderer/shader/ClusterShared.h"

[[vk::push_constant]] ConstantBuffer<ClusterFillConstants> g : register(b0);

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
    StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[g.slots];
    RWStructuredBuffer<uint> cursors = ResourceDescriptorHeap[g.cursors];
    RWStructuredBuffer<uint2> addresses = ResourceDescriptorHeap[g.clasAddresses];
    uint2 pick = selected[id.x];
    uint at;
    InterlockedAdd(cursors[pick.x], 1u, at);
    if (at < g.maxSelected)
    {
        ClusterSlotData s = slots[pick.y];
        addresses[at] = uint2(s.clasLow, s.clasHigh);
    }
}
