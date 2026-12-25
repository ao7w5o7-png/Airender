#ifndef AIR_PT_SKINNED_MOTION_HLSLI
#define AIR_PT_SKINNED_MOTION_HLSLI

#include "air/renderer/shader/SkinningShared.h"

// The same surface point on the previous pose has the same triangle and barycentrics. The unused normal
// row component stores a numeric descriptor index, or -1 when only rigid motion is available.
float3 MovingHitPreviousPosition(InstanceData d, uint primitive, float2 barycentrics, float3 world)
{
    if ((d.flags & kInstanceSkinned) != 0u && d.normalToWorld0.w >= 0.0f)
    {
        StructuredBuffer<float3> previous = ResourceDescriptorHeap[NonUniformResourceIndex(uint(d.normalToWorld0.w))];
        uint base = 3u * primitive;
        float3 a = previous[LoadIndex(d, base)];
        float3 b = previous[LoadIndex(d, base + 1u)];
        float3 c = previous[LoadIndex(d, base + 2u)];
        float4 p = float4(a * (1.0f - barycentrics.x - barycentrics.y) + b * barycentrics.x + c * barycentrics.y, 1.0f);
        return float3(dot(d.previousToWorld0, p), dot(d.previousToWorld1, p), dot(d.previousToWorld2, p));
    }
    return InstancePreviousPosition(d, world);
}

#endif
