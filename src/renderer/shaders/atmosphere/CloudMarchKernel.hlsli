// Both base layouts share the same camera rays (docs/architecture.md §8.19).
// Trace one ray per block, cycling through its pixels while the view settles.
// CloudReconstruct.hlsl fills in the rest.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/CloudMarchShared.h"

[[vk::push_constant]] ConstantBuffer<CloudMarchConstants> g : register(b0);

#include "CloudMarch.hlsli"

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.width || id.y >= g.height)
    {
        return;
    }
    float2 location = float2(id.xy) * g.stride + CloudPixelOffset();
    FrameData f = LoadFrame();
#ifdef AIR_CLOUD_NEURAL
    // CloudMarcher selected this variant for the default cumulus budget.
    // Constant inputs let the compiler remove the other profiles and budgets.
    f.clouds.cumulus = 1u;
    const uint lightSamples = 8u;
#else
    uint lightSamples = g.lightSamples;
#endif
    // During a turn the grid tracks the projected cloud. Repeated midpoint
    // samples would then accumulate the same distance slices on every frame.
    float2 u = 0.5f;
    float offset = 0.5f;
    float lightOffset = 0.5f;
    if (CloudCameraMoving())
    {
        // A shared midpoint exposes whole depth slices as we fly through a
        // bank. Stagger the rays even when we cannot accumulate across frames.
        // Keep this pattern fixed and narrower during fast translation.
        uint2 cell = (id.xy + uint2(g.cellX, g.cellY)) % kCloudGridPeriod;
        float ign = frac(52.9829189f * frac(0.06711056f * float(cell.x) + 0.00583715f * float(cell.y)));
        float phase = frac(ign + float(f.frameIndex & 15u) * (9.0f / 16.0f));
        float spatial = lerp(0.5f, ign, 0.68f);
        offset = lerp(spatial, phase, g.interleave);
    }
    else
    {
        uint2 layerPixel = uint2(location);
        float cycle = float(f.frameIndex / (kCloudStride * kCloudStride));
        float ign = frac(52.9829189f * frac(0.06711056f * float(layerPixel.x) + 0.00583715f * float(layerPixel.y)));
        u = frac(ign + cycle * float2(0.7548777f, 0.5698403f) + float2(0.0f, 0.5f));
        offset = CloudViewOffset(f.clouds, layerPixel, ign, cycle);
        lightOffset = CloudLightOffset(f.clouds, layerPixel, ign, cycle);
    }
    float2 at = min(location, float2(g.layerWidth, g.layerHeight) - 1.0f) + u;
    float3 d = CameraRayDirection(f.camera, at, float2(f.width, f.height));
    CloudRay ray = MarchClouds(f, Xyz(f.camera.position), d, 1e30f, offset, lightOffset, g.steps, lightSamples);
    RWTexture2D<float4> marched = ResourceDescriptorHeap[g.target];
    RWTexture2D<float2> depth = ResourceDescriptorHeap[g.targetDepth];
    marched[id.xy] = float4(ray.light, ray.transmittance);
    // Translation in screen space scales with reciprocal distance. Filter
    // that quantity, weighted by opacity, across a moving cloud/sky edge,
    // and its square, which gives the spread of the distances (CloudDepthSpread).
    float weight = CloudDepthWeight(ray.transmittance);
    depth[id.xy] = CloudCameraMoving() ? float2(weight / max(ray.depth, 0.1f), weight * ray.inverseSquare)
                                       : float2(ray.depth, 0.0f);
}
