// What the forest's passes share (ForestScene.h): their constants, the info, a thread's index in a dispatch that goes
// on along y, and the PTLAS's WriteInstance arguments.
#ifndef AIR_RENDERER_FOREST_COMMON_HLSLI
#define AIR_RENDERER_FOREST_COMMON_HLSLI

#include "ForestManageShared.h"

[[vk::push_constant]] ConstantBuffer<ForestConstants> g : register(b0);

ForestInfo LoadForestInfo()
{
    StructuredBuffer<ForestInfo> infos = ResourceDescriptorHeap[g.info];
    return infos[0];
}

// The thread's index in a dispatch of groups of kForestThreads, up to kForestMaxGroupsX of them along x.
uint ForestThreadIndex(uint3 group, uint thread)
{
    return (group.y * kForestMaxGroupsX + group.x) * kForestThreads + thread;
}

// WriteInstance arguments at `at` (in arguments): a row-major 3x4 transform, the InstanceID, mask and flags, the BLAS
// (0: disabled), the TLAS instance and its partition, and with kForestExplicitBounds in the flags its bounds.
void ForestWriteInstance(RWByteAddressBuffer writes, uint at, float4 row0, float4 row1, float4 row2, uint id,
                         uint maskFlags, uint2 blas, uint index, uint partition, float3 lo, float3 hi)
{
    uint offset = at * kForestWriteBytes;
    writes.Store4(offset, asuint(row0));
    writes.Store4(offset + 16u, asuint(row1));
    writes.Store4(offset + 32u, asuint(row2));
    writes.Store4(offset + 48u, uint4(id & 0xFFFFFFu, maskFlags & 0xFFu, 0u, (maskFlags >> 8u) & 0xFFu));
    writes.Store4(offset + 64u, uint4(blas, index, partition));
    writes.Store4(offset + 80u, asuint(float4(lo, hi.x)));
    writes.Store2(offset + 96u, asuint(hi.yz));
}

#endif
