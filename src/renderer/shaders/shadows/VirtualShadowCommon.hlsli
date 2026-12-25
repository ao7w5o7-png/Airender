// What the virtual shadow maps' passes share (VirtualShadowMaps, docs/architecture.md §8.32): their push constants
// `g`, the frame's data, light space, and the page cache's logic (VirtualShadowCache.hlsli) over the state buffer.
#ifndef AIR_PT_VIRTUAL_SHADOW_COMMON_HLSLI
#define AIR_PT_VIRTUAL_SHADOW_COMMON_HLSLI

#include "air/renderer/shader/ClusterAccess.hlsli"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/TerrainAccess.hlsli"
#include "air/renderer/shader/VirtualShadowPages.hlsli"

[[vk::push_constant]] ConstantBuffer<VirtualShadowConstants> g : register(b0);

VirtualShadowData LoadShadowData()
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.data];
    return data.Load<VirtualShadowData>(g.dataOffset);
}

// VirtualShadowCache.hlsli's hooks: the state (RWByteAddressBuffer g.state), the levels' windows after the frame's
// data, the culled pairs (RWStructuredBuffer<uint2> g.pairs: the opaque ones from the start, the cutout ones from the
// end, as many as fit).
VirtualShadowLevel VsmLoadLevel(uint level)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.data];
    return data.Load<VirtualShadowLevel>(g.dataOffset + kVsmDataBytes + level * 16u);
}

uint VsmLoad(uint at)
{
    RWByteAddressBuffer state = ResourceDescriptorHeap[g.state];
    return state.Load(at);
}

void VsmStore(uint at, uint value)
{
    RWByteAddressBuffer state = ResourceDescriptorHeap[g.state];
    state.Store(at, value);
}

uint VsmAtomicAdd(uint at, uint value)
{
    RWByteAddressBuffer state = ResourceDescriptorHeap[g.state];
    uint before;
    state.InterlockedAdd(at, value, before);
    return before;
}

uint VsmAtomicOr(uint at, uint value)
{
    RWByteAddressBuffer state = ResourceDescriptorHeap[g.state];
    uint before;
    state.InterlockedOr(at, value, before);
    return before;
}

void VsmAtomicMin(uint at, uint value)
{
    RWByteAddressBuffer state = ResourceDescriptorHeap[g.state];
    state.InterlockedMin(at, value);
}

void VsmAtomicMax(uint at, uint value)
{
    RWByteAddressBuffer state = ResourceDescriptorHeap[g.state];
    state.InterlockedMax(at, value);
}

void VsmStorePair(uint at, uint item, uint entry, bool cutout)
{
    RWStructuredBuffer<uint2> pairs = ResourceDescriptorHeap[g.pairs];
    if (at < g.pairCapacity) // the opaque and the cutout pairs overwrite each other only where they overflow
    {
        pairs[cutout ? g.pairCapacity - 1u - at : at] = uint2(item, entry);
    }
}

#include "VirtualShadowCache.hlsli"

float LightDepth(VirtualShadowData d, float3 p)
{
    return d.toSun.w + dot(p - d.anchor.xyz, d.toSun.xyz) * d.up.w;
}

// The largest scale of an instance's transform.
float InstanceScale(InstanceData instance)
{
    float3 column0 = float3(instance.objectToWorld0.x, instance.objectToWorld1.x, instance.objectToWorld2.x);
    float3 column1 = float3(instance.objectToWorld0.y, instance.objectToWorld1.y, instance.objectToWorld2.y);
    float3 column2 = float3(instance.objectToWorld0.z, instance.objectToWorld1.z, instance.objectToWorld2.z);
    return sqrt(max(dot(column0, column0), max(dot(column1, column1), dot(column2, column2))));
}

// Where a chunk of an instance that moves is this frame, with half the size of the world box around it. A skinned
// instance's chunks all have the sphere around it as it is posed: each one's triangles go where its joints take them.
VirtualShadowPlace VsmPlaceOf(VirtualShadowChunk chunk, InstanceData i, out float3 extent)
{
    VirtualShadowPlace at = (VirtualShadowPlace)0;
    uint pose = 0u;
    [branch]
    if ((chunk.instance & kVsmChunkSkinned) != 0u)
    {
        ByteAddressBuffer data = ResourceDescriptorHeap[g.data];
        VirtualShadowPlace posed =
            data.Load<VirtualShadowPlace>(g.dataOffset + kVsmPosesOffset + uint(chunk.centre.x) * 32u);
        float4 c = float4(posed.centre, 1.0f);
        at.centre = float3(dot(i.objectToWorld0, c), dot(i.objectToWorld1, c), dot(i.objectToWorld2, c));
        at.radius = posed.radius * InstanceScale(i);
        extent = float3(at.radius, at.radius, at.radius);
        pose = posed.turn;
    }
    else
    {
        VsmPlacedBox(i.objectToWorld0, i.objectToWorld1, i.objectToWorld2, chunk.centre, chunk.extent);
        at.centre = chunk.centre;
        extent = chunk.extent;
        at.radius = length(extent);
    }
    at.radius = (i.flags & kInstanceHidden) != 0u ? 0.0f : at.radius;
    at.turn = VsmTurn(i.objectToWorld0, i.objectToWorld1, i.objectToWorld2, pose);
    return at;
}

// The casters of the shadow cut and of the terrain's cut this frame.
uint VsmClusterCasters()
{
    if (g.list == kInvalidIndex)
    {
        return 0u;
    }
    StructuredBuffer<uint> count = ResourceDescriptorHeap[g.listCount];
    return min(count[0], g.listCapacity);
}

uint VsmTerrainCasters()
{
    if (g.terrain == kInvalidIndex)
    {
        return 0u;
    }
    StructuredBuffer<uint> count = ResourceDescriptorHeap[g.terrainCount];
    return min(count[0], g.terrainCapacity);
}

// A terrain slot's bounds relative to the render origin: its node's sphere (in the terrain's coordinates) moved by the
// instance's translation.
void TerrainSphere(InstanceData instance, uint slot, out float3 centre, out float radius)
{
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    float4 sphere = TerrainSlotSphere(info, slot);
    centre = sphere.xyz + float3(instance.objectToWorld0.w, instance.objectToWorld1.w, instance.objectToWorld2.w);
    radius = sphere.w;
}

// A cluster's bounds in world space: its own sphere (slots::kClusterSlotSpheres, written with its slot) where it is
// tighter than its group's (which bounds all of the group's clusters: several times wider), through its instance's
// transform.
void ClusterSphere(InstanceData instance, uint slot, ClusterGroupData group, out float3 centre, out float radius)
{
    float4 sphere = float4(group.center, group.radius);
    if (g.bounds != kInvalidIndex && slot < g.slotCapacity)
    {
        StructuredBuffer<float4> spheres = ResourceDescriptorHeap[g.bounds];
        float4 own = spheres[slot];
        sphere = own.w < sphere.w ? own : sphere;
    }
    float4 p = float4(sphere.xyz, 1.0f);
    centre = float3(dot(instance.objectToWorld0, p), dot(instance.objectToWorld1, p), dot(instance.objectToWorld2, p));
    radius = sphere.w * InstanceScale(instance);
}

#endif
