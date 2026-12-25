// What moves a body's instance with the render origin (docs/architecture.md §8.29), for the passes that move bodies.
#ifndef AIR_DYNAMICS_SHIFT_HLSLI
#define AIR_DYNAMICS_SHIFT_HLSLI

#include "air/renderer/shader/SceneShared.h"

// The render origin moved by `shift`: a body's InstanceData (its transform and the one before, so that its motion vector
// stays its own motion) and its TLAS instance's translation move by -shift.
void ShiftInstance(uint instanceBuffer, uint descBuffer, uint index, float3 shift)
{
    RWStructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[instanceBuffer];
    InstanceData d = instances[index];
    d.objectToWorld0.w -= shift.x;
    d.objectToWorld1.w -= shift.y;
    d.objectToWorld2.w -= shift.z;
    d.previousToWorld0.w -= shift.x;
    d.previousToWorld1.w -= shift.y;
    d.previousToWorld2.w -= shift.z;
    instances[index] = d;
    RWByteAddressBuffer descs = ResourceDescriptorHeap[descBuffer];
    uint at = index * 64u;
    descs.Store(at + 12u, asuint(d.objectToWorld0.w));
    descs.Store(at + 28u, asuint(d.objectToWorld1.w));
    descs.Store(at + 44u, asuint(d.objectToWorld2.w));
}

#endif
