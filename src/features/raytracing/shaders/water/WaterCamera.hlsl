// air-shader-target: cs_6_6
// The water the camera is in (docs/architecture.md §8.37), for the water kernels' camera rays
// (TraceConstants::waterCamera): one thread traces a ray up from the camera to the first water surface above it, under
// water when it sees that surface from behind (WaterScene.hlsli WaterMediumAt).

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "WaterShared.h"

[[vk::push_constant]] ConstantBuffer<WaterCameraConstants> g : register(b0);

#include "air/renderer/shader/SceneAccess.hlsli"

#include "air/renderer/shader/WaterScene.hlsli"

[numthreads(1, 1, 1)]
void Main()
{
    gTextureSets = g.textureSets;
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    RWStructuredBuffer<uint> result = ResourceDescriptorHeap[g.result];
    SetSea(frames[g.frameSlot]);
    uint medium = WaterMediumAt(frames[g.frameSlot].camera.position.xyz);
    result[0] = medium;
    if (g.branches != kInvalidIndex)
    {
        RWByteAddressBuffer branches = ResourceDescriptorHeap[g.branches];
        branches.Store(kWaterCameraOffset, medium);
        branches.Store(kWaterBranchCountOffset, 0u);
        branches.Store3(kWaterBranchArgsOffset, uint3(0u, 1u, 1u));
        branches.Store(kWaterRefractCountOffset, 0u); // the paths across (kFlagWaterRefract)
        branches.Store3(kWaterRefractArgsOffset, uint3(0u, 1u, 1u));
    }
}
