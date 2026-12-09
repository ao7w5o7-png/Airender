// The level of detail of the traversed instances: one step down their meshes' trees per dispatch. A
// node too coarse for the camera passes its children to the next step; a leaf's group whose simplified
// version is too coarse is needed (the CPU streams it in if it is not resident; not while the camera moves
// too fast to see it), and of a resident one the clusters fine enough are picked: those simplified from
// nothing, or from a group fine enough already or not resident (then this coarser cluster stands in for it).

#include "ClusterCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<ClusterTraverseConstants> g : register(b0);

[numthreads(kClusterTraverseGroupSize, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<ClusterQueueState> state = ResourceDescriptorHeap[g.state];
    uint count = min(state[1u + g.iteration].count, g.maxQueue);
    if (id.x >= count)
    {
        return;
    }
    StructuredBuffer<ClusterInstanceData> instances = ResourceDescriptorHeap[g.instances];
    StructuredBuffer<ClusterNodeData> nodes = ResourceDescriptorHeap[g.nodes];
    StructuredBuffer<ClusterGroupData> groups = ResourceDescriptorHeap[g.groups];
    StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[g.slots];
    StructuredBuffer<uint2> queueIn = ResourceDescriptorHeap[g.queueIn];
    RWStructuredBuffer<uint2> queueOut = ResourceDescriptorHeap[g.queueOut];

    uint2 item = queueIn[id.x];
    ClusterInstanceData instance = instances[item.x];
    ClusterNodeData node = nodes[item.y];
    InterlockedAdd(state[0].groupsY, 1u); // ClusterFeedback::nodesVisited
    if (ClusterFineEnough(g.view, instance, node.center, node.radius, node.error))
    {
        return; // every group below is fine enough: none of their clusters is drawn
    }
    if (node.group == kInvalidIndex)
    {
        for (uint c = 0u; c < node.childCount; ++c)
        {
            uint slot;
            InterlockedAdd(state[2u + g.iteration].count, 1u, slot);
            if (slot >= g.maxQueue)
            {
                state[0].groupsZ = 1u; // overflow
                return;
            }
            queueOut[slot] = uint2(item.x, node.childOffset + c);
            if (slot % kClusterTraverseGroupSize == 0u)
            {
                InterlockedAdd(state[2u + g.iteration].groupsX, 1u);
            }
        }
        return;
    }
    // Needed unless the camera moves too fast to see it (ClusterMotionHides): then it is drawn if resident, but not
    // streamed in, nor kept from eviction.
    if (!ClusterMotionHides(g.view, ClusterUnpackMotion(g.motionXY, g.motionZR), instance, node.center, node.radius,
                            node.error))
    {
        RWStructuredBuffer<uint> needed = ResourceDescriptorHeap[g.needed];
        InterlockedOr(needed[node.group >> 5u], 1u << (node.group & 31u));
    }
    ClusterGroupData group = groups[node.group];
    if (group.firstSlot == kClusterNotResident)
    {
        return;
    }
    RWStructuredBuffer<uint2> selected = ResourceDescriptorHeap[g.selected];
    RWStructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    for (uint i = 0u; i < group.clusterCount; ++i)
    {
        uint s = group.firstSlot + i;
        uint refined = slots[s].refinedGroup;
        bool draw = refined == kInvalidIndex;
        if (!draw)
        {
            ClusterGroupData r = groups[refined];
            draw = r.firstSlot == kClusterNotResident ||
                   ClusterFineEnough(g.view, instance, r.center, r.radius, r.error);
        }
        if (draw)
        {
            uint at;
            InterlockedAdd(state[0].count, 1u, at); // ClusterFeedback::selected
            if (at < g.view.maxSelected)
            {
                selected[at] = uint2(item.x, s);
                InterlockedAdd(counts[item.x], 1u);
                if (at % 64u == 0u)
                {
                    InterlockedAdd(state[g.iterations + 2u].groupsX, 1u); // ClusterFill's groups
                }
            }
            else
            {
                state[0].groupsZ = 1u;
            }
        }
    }
}
