// Writes the frame's changes to the group and slot tables (groups that became resident or were evicted,
// the slots of the clusters streamed in): records of a table index, an element index and the 32 bytes of
// the element, which ClusterGroupData and ClusterSlotData both are.

#include "air/renderer/shader/ClusterShared.h"

[[vk::push_constant]] ConstantBuffer<ClusterUpdateConstants> g : register(b0);

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.count)
    {
        return;
    }
    ByteAddressBuffer records = ResourceDescriptorHeap[g.records];
    uint at = g.offset + id.x * 40u;
    uint table = records.Load(at);
    uint index = records.Load(at + 4u);
    uint4 a = records.Load4(at + 8u);
    uint4 b = records.Load4(at + 24u);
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
    else
    {
        RWStructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[g.slots];
        ClusterSlotData e;
        e.vertexOffset = a.x;
        e.indexOffset = a.y;
        e.counts = a.z;
        e.material = a.w;
        e.refinedGroup = b.x;
        e.group = b.y;
        e.clasLow = b.z;
        e.clasHigh = b.w;
        slots[index] = e;
    }
}
