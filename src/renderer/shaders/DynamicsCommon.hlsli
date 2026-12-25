// The GPU's side of DynamicsStep.hlsli (docs/architecture.md §8.28): the frame's data, the scene traced by inline ray
// queries (its static instances only, kRayMaskStatic, every surface opaque; foliage, cut out all over, is left out:
// leaves settle through grass to the ground), and the sea the bodies float on (§8.36), which those rays go on past
// (DynamicsTrace). The including kernel defines LoadCollider(), then includes the steps it takes (DynamicsStep.hlsli,
// LeafStep.hlsli, ChunkStep.hlsli) and DynamicsWrite.hlsli.
#ifndef AIR_DYNAMICS_COMMON_HLSLI
#define AIR_DYNAMICS_COMMON_HLSLI

#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/OceanSample.hlsli"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/SceneTrace.hlsli"

SamplerState gLinearWrap : register(s2);

static DynamicsFrame f; // LoadFrame() fills it first

void LoadFrame(uint buffer, uint offset)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[buffer];
    f = data.Load<DynamicsFrame>(offset);
}

// The sea is a water surface (kInstanceMaskWater) as the ponds the bodies land on, but they float on its own surface
// (DynamicsWater): a ray goes on past its instance. Panes that stand still stop bodies too; those that move do not, as
// nothing that moves does.
bool DynamicsTrace(float3 origin, float3 direction, float tMax, out float t, out float3 normal)
{
    // (traceShift: the TLAS's coordinates in a frame after the render origin moved)
    return SceneTrace(f.tlas, f.instances, kRayMaskStatic, kInstanceOcean, origin + f.traceShift, direction, tMax, t,
                      normal);
}

// The sea at p, `back` seconds before the frame's end (DynamicsStep.hlsli). Its fields and its info buffer are the
// last frame's (the sea's passes run after the steps): the surface moves on as it moved in that frame. After a move
// of the render origin they lie in the coordinates before it, as the TLAS does (traceShift). The waves are sampled at
// a footprint of 5 cm: what a leaf or a ball rides on.
bool DynamicsWater(float3 p, float back, out float surface, out float3 flow, out float3 normal)
{
    surface = 0.0f;
    flow = float3(0.0f, 0.0f, 0.0f);
    normal = float3(0.0f, 1.0f, 0.0f);
    if (f.sea == kNoSea)
    {
        return false;
    }
    ByteAddressBuffer info = ResourceDescriptorHeap[f.sea];
    OceanHeader h = OceanLoadHeader(info);
    // The sea's own coordinates (relative to its anchor, as its fields and depth map are): the last frame's GPU
    // coordinates less its instance's translation then.
    float3 at = p + f.traceShift - f.seaTranslation;
    float3 moved;
    OceanShallow shallow;
    float2 depthSlope;
    float height = OceanSurfaceAt(h, gLinearWrap, at.xz, 0.05f, moved, normal, shallow, depthSlope);
    float ahead = f.seaStep > 0.0f ? max(f.timeStep * float(f.substeps) - back, 0.0f) / f.seaStep : 0.0f;
    float advance = moved.y * ahead;
    surface = height + f.seaTranslation.y - f.traceShift.y + advance;
    flow = f.seaStep > 0.0f ? moved / f.seaStep : flow;
    return OceanBodyFlow(at.y, h.surface.seaLevel, height, advance, shallow.depth, depthSlope, shallow.known, flow);
}

#endif
