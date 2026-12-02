// Mirror reflections after the denoiser, data shared by C++ and HLSL (see air/renderer/shader/HlslCompat.h).
// docs/architecture.md §8.26.
//
// Materials marked as mirrors (renderer::Material::mirror: still water, glass, polished metal) have their reflection
// drawn here, at the output resolution after the denoiser and the upscaler, instead of by the path tracer, which then
// leaves their specular lobes out (renderer::slots::kMirrorSurfaces): no denoiser sees the reflection, and it needs
// none. Per output pixel, the camera ray through its centre; on a mirror, the reflected ray. What it meets takes the
// light the denoised frame shows there when the camera sees that point (a ray from the camera reaches it): exactly the
// frame's own light; else the sun's direct light, the sky's towards its normal and its emission. A reflected ray that
// leaves the scene takes the frame's sky in its direction when the image shows it (the clouds with it), else the sky
// model's. The light times the mirror's Fresnel reflectance (Schlick's, F0 0.04, a metal's its colour) is added to the
// frame's pixel, whose diffuse base the path tracer kept.
#ifndef AIR_MIRROR_SHARED_H
#define AIR_MIRROR_SHARED_H

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/SkyShared.h"

#ifdef __cplusplus
namespace air::mirror::gpu
{
using namespace air::hlsl;
using namespace air::gpu;
#endif

AIR_CONST uint kMirrorViewLit = 0u;
AIR_CONST uint kMirrorViewReflection = 1u; // the mirrors' reflected light alone (before the Fresnel), exposed
AIR_CONST uint kMirrorViewSource = 2u;     // where it came from: green the frame, blue the sky, red the stand-in

struct MirrorFrame
{
    float4 position; // the camera's; w = tan(verticalFov / 2)
    float4 forward;  // w = aspect (width / height)
    float4 right;
    float4 up;
    SkyData sky; // aerial tables unused
    uint width;  // the output's
    uint height;
    float exposure; // the frame's values are radiance times this
    uint view;
    uint tlas;        // RaytracingAccelerationStructure
    uint instances;   // StructuredBuffer<InstanceData>
    uint materials;   // StructuredBuffer<MaterialData>
    uint textureSets; // StructuredBuffer<TextureSetData> (the cutouts' alpha)
    uint skyTable;    // StructuredBuffer<float>
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MirrorConstants
{
    uint frameData; // ByteAddressBuffer (the frame's upload memory): the MirrorFrame at byte frameOffset
    uint frameOffset;
    uint frame;  // Texture2D<float4>: the frame as it came (a copy)
    uint output; // RWTexture2D<float4>: the frame, the mirrors' pixels with their reflections
};

#ifdef __cplusplus
static_assert(sizeof(MirrorFrame) == 64 + sizeof(SkyData) + 48);
static_assert(sizeof(MirrorConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::mirror::gpu
#endif

#endif
