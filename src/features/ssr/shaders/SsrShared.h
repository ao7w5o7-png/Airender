// Screen-space reflections, data shared by C++ and HLSL (see air/renderer/shader/HlslCompat.h).
// docs/architecture.md §8.24.
//
// The first surface's specular indirect light, where a GI that adds the indirect light at the first surface
// (probe_gi) leaves its specular lobe to it (renderer::slots::kExternalSpecular): per 2 x 2 pixels a ray drawn
// from one pixel's GGX lobe (in turn) marches the depth buffer; where it meets a surface it takes the light the
// frame shows there (this frame's: the direct light and the diffuse GI, before any specular indirect light),
// else the GI's diffuse irradiance / pi at the pixel (renderer::slots::kIndirectIrradiance). Every pixel then
// reuses the rays around it by its own lobe's density (SsrResolve), keeps a history (SsrTemporal), and the
// result times the specular albedo is added to the frame (SsrComposite).
#ifndef AIR_SSR_SHARED_H
#define AIR_SSR_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
#include <cstddef> // offsetof

namespace air::ssr::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST float kSsrLightScale = 1.0f / 256.0f; // light in the feature's RGBA16F textures: nits times this
AIR_CONST float kSsrSkyDepth = 65000.0f;        // view depths from here on are the sky
AIR_CONST float kSsrFarHit = 60000.0f;          // a ray's distance from here on: no point (it missed)

AIR_CONST uint kSsrViewLit = 0u;
AIR_CONST uint kSsrViewSpecular = 1u; // the specular light before the specular albedo, exposed
AIR_CONST uint kSsrViewHits = 2u;     // the rays' hits: green on screen, red the fallback, black none traced

struct SsrCamera
{
    float4 position; // xyz, w = tan(verticalFov / 2)
    float4 forward;  // xyz, w = aspect (width / height)
    float4 right;
    float4 up;
};

struct SsrFrame
{
    SsrCamera camera;
    SsrCamera previousCamera;
    float2 jitter; // the frame's sub-pixel offset (pixels)
    uint width;
    uint height;
    uint frameIndex;
    float exposure;     // sceneColor = radiance times this
    float maxRoughness; // perceptual: rougher surfaces take the fallback alone
    float roughnessFade;
    float thickness; // relative to the view depth: a ray this far behind a surface still hits it
    uint steps;
    float reach; // of the image's width a ray may cross
    float irradianceScale;
    float historyBlend; // weight of this frame in the history
    uint view;
    uint history; // 1: the history is valid
    uint pad;
};

struct SsrConstants
{
    uint frameData; // ByteAddressBuffer (the frame's upload memory): the SsrFrame at byte frameOffset
    uint frameOffset;
    uint depth;           // Texture2D<float>, view depth
    uint normalRoughness; // Texture2D<float4>
    uint color;           // Trace: the frame (Texture2D<float4>); Composite: RWTexture2D<float4>
    uint emission;        // Texture2D<float4> (kInvalidIndex: none)
    uint irradiance;      // Texture2D<float4> (kInvalidIndex: none)
    uint motion;          // Texture2D<float2>
    uint input0;          // pass specific
    uint input1;
    uint input2;
    uint input3;
    uint output0;
    uint output1;
    uint specularAlbedo;   // Composite: Texture2D<float4>
    uint transmittance;    // Composite: Texture2D<float> (kInvalidIndex: 1)
    uint specularSignal;   // Composite: RWTexture2D<float4> (kInvalidIndex: none)
    uint pad0, pad1, pad2; // 80 bytes
};

#ifdef __cplusplus
static_assert(sizeof(SsrCamera) == 64);
static_assert(sizeof(SsrFrame) == 128 + 64);
static_assert(sizeof(SsrConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::ssr::gpu
#endif

#endif
