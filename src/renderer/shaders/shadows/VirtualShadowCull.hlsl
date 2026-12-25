// The casters of the pages to render (VirtualShadowMaps, docs/architecture.md §8.32): a thread per caster, the
// shadow cut's clusters (their own or their group's sphere: ClusterSphere), the terrain cut's slots (their node's
// sphere: TerrainSphere) and the mesh instances' chunks (their world box), appends a pair (caster, table entry) for
// every page in this frame's render list its bounds cover
// (VsmCullCaster). Cutout chunks and clusters (ClusterIsCutout: of a cutout material, with texture coordinates) go to
// the pairs' end, for the draw with the cutout test.

#include "VirtualShadowCommon.hlsli"

[numthreads(64, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint index = (groupId.y * kVsmGroupsX + groupId.x) * 64u + thread;
    uint clusters = VsmClusterCasters();
    uint terrain = VsmTerrainCasters();
    if (index >= clusters + terrain + g.chunkCount)
    {
        return;
    }
    VirtualShadowData d = LoadShadowData();
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    float3 centre;
    float2 extent; // half the bounds' size across the sun
    uint item;
    bool cutout = false;
    if (index < clusters)
    {
        StructuredBuffer<uint2> list = ResourceDescriptorHeap[g.list];
        StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[g.slots];
        StructuredBuffer<ClusterGroupData> groups = ResourceDescriptorHeap[g.groups];
        uint2 entry = list[index];
        ClusterSlotData slot = slots[entry.y];
        float radius;
        ClusterSphere(instances[entry.x], entry.y, groups[slot.group], centre, radius);
        extent = float2(radius, radius);
        item = index;
        cutout = ClusterIsCutout(slot.counts);
    }
    else if (index < clusters + terrain)
    {
        StructuredBuffer<uint2> list = ResourceDescriptorHeap[g.terrain];
        uint2 entry = list[index - clusters];
        float radius;
        TerrainSphere(instances[entry.x], entry.y, centre, radius);
        extent = float2(radius, radius);
        item = (index - clusters) | kVsmItemTerrain;
    }
    else
    {
        StructuredBuffer<VirtualShadowChunk> chunks = ResourceDescriptorHeap[g.chunks];
        VirtualShadowChunk chunk = chunks[index - clusters - terrain];
        InstanceData instance = instances[chunk.instance & kVsmChunkInstance];
        if ((instance.flags & kInstanceHidden) != 0u)
        {
            return;
        }
        if ((chunk.instance & kVsmChunkMoving) != 0u)
        {
            chunk.centre = VsmPlaceOf(chunk, instance, chunk.extent).centre;
        }
        centre = chunk.centre;
        extent = float2(dot(abs(d.right.xyz), chunk.extent), dot(abs(d.up.xyz), chunk.extent));
        item = (index - clusters - terrain) | kVsmItemChunk;
        cutout = (chunk.instance & kVsmChunkCutout) != 0u;
    }
    VsmCullCaster(d, item, VsmLightPosition(d, centre), extent, cutout);
}
