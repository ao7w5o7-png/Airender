// The virtual shadow maps' page management (VirtualShadowMaps, docs/architecture.md §8.32): one pass per mode
// (VirtualShadowConstants::mode, kVsmMode*), a thread per index of what the mode walks (rows of kVsmGroupsX groups),
// running VirtualShadowCache.hlsli's steps over the cache's state; the arguments of the indirect dispatches that
// follow are written here.

#include "VirtualShadowCommon.hlsli"

groupshared uint sThreshold;
groupshared uint sLimit;
groupshared uint sRenders;
groupshared uint sTake;

// Every page free and every bit clear; the clusters' own spheres (VirtualShadowChanges.hlsl) none.
void Reset(VirtualShadowData d, uint i)
{
    VsmReset(d, i);
    if (g.bounds != kInvalidIndex && i < g.slotCapacity)
    {
        RWStructuredBuffer<uint4> bounds = ResourceDescriptorHeap[g.bounds];
        bounds[i] = uint4(kInvalidIndex, 0u, 0u, 0u);
    }
}

// The least recently used pages freed for the requests the free list lacks: the threshold by the group's first
// thread from the ages' histogram (every group finds the same), then a thread per physical page.
void Evict(VirtualShadowData d, uint physical, uint thread)
{
    uint need = VsmEvictNeed();
    if (need == 0u)
    {
        return; // the same for every thread: none waits at the barrier below
    }
    if (thread == 0u)
    {
        uint threshold;
        uint limit;
        VsmEvictThreshold(need, threshold, limit);
        sThreshold = threshold;
        sLimit = limit;
    }
    GroupMemoryBarrierWithGroupSync();
    VsmEvict(d, physical, sThreshold, sLimit);
}

// One group: the dirty pages into what the budget leaves of the render list, then the culling's and the tile
// clear's dispatches.
void Args(VirtualShadowData d, uint thread)
{
    if (thread == 0u)
    {
        uint renders;
        uint take;
        VsmArgsBegin(d, renders, take);
        sRenders = renders;
        sTake = take;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = thread; i < sTake; i += 64u)
    {
        VsmArgsDirty(d, i, sRenders);
    }
    if (thread == 0u)
    {
        uint renders = sRenders + sTake;
        VsmSetCounter(kVsmCounterRenders, renders);
        uint casters = g.chunkCount + VsmClusterCasters() + VsmTerrainCasters();
        uint groups = renders > 0u ? (casters + 63u) / 64u : 0u;
        RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
        args.Store3(kVsmArgsCull, uint3(min(groups, kVsmGroupsX), (groups + kVsmGroupsX - 1u) / kVsmGroupsX, 1u));
        args.Store3(kVsmArgsClear, uint3(renders, 1u, 1u));
    }
}

// The draws' dispatches, a group per pair; none when the pairs overflowed (the frame's renders are dropped).
void DrawArgs()
{
    VsmDrawArgs(g.pairCapacity);
    uint pairs = VsmCounter(kVsmCounterPairs); // the mesh shaders' bounds
    uint cutouts = VsmCounter(kVsmCounterCutoutPairs);
    RWByteAddressBuffer args = ResourceDescriptorHeap[g.args];
    args.Store3(kVsmArgsDraw, uint3(min(pairs, kVsmGroupsX), (pairs + kVsmGroupsX - 1u) / kVsmGroupsX, 1u));
    args.Store3(kVsmArgsDrawCutout, uint3(min(cutouts, kVsmGroupsX), (cutouts + kVsmGroupsX - 1u) / kVsmGroupsX, 1u));
}

[numthreads(64, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    VirtualShadowData d = LoadShadowData();
    uint index = (groupId.y * kVsmGroupsX + groupId.x) * 64u + thread;
    switch (g.mode)
    {
    case kVsmModeReset: Reset(d, index); break;
    case kVsmModeUpdate: VsmUpdate(d, index); break;
    case kVsmModeEvict: Evict(d, index, thread); break;
    case kVsmModeAllocate: VsmAllocate(d, index); break;
    case kVsmModeArgs: Args(d, thread); break;
    case kVsmModeDrawArgs:
        if (thread == 0u)
        {
            DrawArgs();
        }
        break;
    case kVsmModeShift: VsmShift(d, index, g.shift); break;
    default: VsmFinish(d, index, (g.flags & kVsmFlagChanges) != 0u, g.pairCapacity); break;
    }
}
