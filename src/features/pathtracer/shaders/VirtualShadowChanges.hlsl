// Clusters new in the shadow cut (VirtualShadowMaps, docs/architecture.md §8.32): a thread per cluster of the cut
// sets its two bits in this frame's array and, where last frame's array lacks either, the cluster is new (its
// instance's cut or the clusters' residency changed there: VsmClusterIsNew) and makes the rendered pages under it
// dirty in the levels where its change shows: those whose texels are no larger than its group's error (the most its
// surface and the version it replaces lie apart) over the cut tolerance (VsmInvalidate).
// The terrain's cut, after the clusters' threads: a slot new to it (its word and sphere, which name its node and
// template, as the cluster's group: the slot alone names no node for long) makes the rendered pages under it dirty by
// how far its surface may lie from the one it replaced (TerrainSlotChange).
// kVsmChangesCasting, a thread per box of the streamed instances that began or stopped casting this frame (a cell's
// instances given a slot or giving it back, dropped or shown again, an HLOD taking their place or leaving it:
// slots::kClusterCasterChanges): the rendered pages under it dirty in every level, since what vanished leaves no new
// cluster behind to find.

#include "VirtualShadowCommon.hlsli"

void TerrainChanges(uint index)
{
    if (index >= VsmTerrainCasters())
    {
        return;
    }
    StructuredBuffer<uint2> list = ResourceDescriptorHeap[g.terrain];
    uint2 entry = list[index];
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    InstanceData instance = instances[entry.x];
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    uint word = info.Load(kTerrainSlotOffset + entry.y * 4u);
    float4 sphere = TerrainSlotSphere(info, entry.y); // in the terrain's coordinates: no move of the origin changes it
    uint node = VsmHash(word ^ VsmHash(asuint(sphere.x) ^ VsmHash(asuint(sphere.y) ^ VsmHash(asuint(sphere.z)))));
    VirtualShadowData d = LoadShadowData();
    if (!VsmClusterIsNew(d, entry.x, entry.y, node, g.mode == kVsmChangesFill))
    {
        return;
    }
    float3 centre;
    float radius;
    TerrainSphere(instance, entry.y, centre, radius);
    float change = TerrainSlotChange(word);
    VsmInvalidate(d, VsmLightPosition(d, centre), radius + change, change);
}

[numthreads(64, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint index = (groupId.y * kVsmGroupsX + groupId.x) * 64u + thread;
    if (g.mode == kVsmChangesCasting)
    {
        if (index < g.castingCount)
        {
            StructuredBuffer<float4> boxes = ResourceDescriptorHeap[g.casting];
            float3 lo = boxes[index * 2u].xyz;
            float3 hi = boxes[index * 2u + 1u].xyz;
            VirtualShadowData d = LoadShadowData();
            VsmInvalidate(d, VsmLightPosition(d, 0.5f * (lo + hi)), 0.5f * length(hi - lo), 3.4e38f);
        }
        return;
    }
    uint clusterThreads = g.list != kInvalidIndex ? g.listCapacity : 0u;
    if (index >= clusterThreads)
    {
        TerrainChanges(index - clusterThreads);
        return;
    }
    StructuredBuffer<uint> count = ResourceDescriptorHeap[g.listCount];
    if (index >= min(count[0], g.listCapacity))
    {
        return;
    }
    StructuredBuffer<uint2> list = ResourceDescriptorHeap[g.list];
    uint2 entry = list[index];
    VirtualShadowData d = LoadShadowData();
    StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[g.slots];
    ClusterSlotData slot = slots[entry.y];
    if (!VsmClusterIsNew(d, entry.x, entry.y, slot.group, g.mode == kVsmChangesFill))
    {
        return;
    }
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    StructuredBuffer<ClusterGroupData> groups = ResourceDescriptorHeap[g.groups];
    ClusterGroupData data = groups[slot.group];
    InstanceData instance = instances[entry.x];
    float3 centre;
    float radius;
    ClusterSphere(instance, entry.y, data, centre, radius);
    // Its group's error (the coarsest groups' is unbounded: the group's sphere bounds how far its surface may move);
    // its sphere grown by it holds the surface it replaced.
    float error = min(data.error, data.radius) * InstanceScale(instance);
    VsmInvalidate(d, VsmLightPosition(d, centre), radius + error, error);
}
