// Shared between CloudMarcher.cpp and the real-time clouds' passes (CloudLight.hlsl, CloudShadow.hlsl, CloudSky.hlsl,
// CloudMarch.hlsl, CloudReconstruct.hlsl; docs/architecture.md §8.19).
#ifndef AIR_PT_CLOUD_MARCH_SHARED_H
#define AIR_PT_CLOUD_MARCH_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// The stationary Bayer sequence visits one pixel per 4 x 4 block each frame.
AIR_CONST uint kCloudStride = 4;
AIR_CONST uint kCloudFineStride = 2;
AIR_CONST uint kCloudGridPeriod = 4096;    // cells, a power of two
AIR_CONST float kCloudHistoryLimit = 5.0f; // pixels of parallax, excluding rotation
AIR_CONST uint kCloudShadowMapSize = 512;  // texels over the clouds' tile, each axis
AIR_CONST uint kCloudSkyMapSize = 128;     // texels over the upper hemisphere, each axis
AIR_CONST uint kCloudLightSize = 192;      // x and z over one tile
AIR_CONST uint kCloudLightSlices = 48;     // uniform in altitude
AIR_CONST uint kCloudLightBlock = 4;       // one workgroup per coarse light voxel

struct CloudMarchConstants
{
    uint frameData; // StructuredBuffer<FrameData>: the camera, the sky and the clouds
    uint frameSlot;
    uint skyTable;    // StructuredBuffer<float> (SkyShared.h)
    uint target;      // shadow, sky, march, layer or light volume UAV
    uint targetDepth; // front distance or coarse light volume UAV
    uint width;       // of the target
    uint height;
    uint layerWidth; // the reconstructed layer (the render's size)
    uint layerHeight;
    uint offset;       // Bayer pixel x + y * kCloudStride, or kInvalidIndex for the moving grid
    uint marched;      // Texture2D<float4>: this frame's march (reconstruction)
    uint marchedDepth; // Texture2D<float2>: moving, opacity-weighted 1 / distance and 1 / distance^2; still, distance
    uint history;      // Texture2D<float4>: last frame's layer; kInvalidIndex: none
    uint historyDepth; // Texture2D<float>
    uint steps;        // samples a camera ray may take in the clouds
    uint lightSamples; // samples of the optical depth towards the sun
    float windStepX;   // metres the wind carried the clouds since the last frame (reconstruction)
    float windStepZ;
    uint lightVolume; // Texture3D<float4>: optical depth, sky visibility, reflected light, lower visibility
    uint lightBounce; // Texture3D<float4>: the same averaged over kCloudLightBlock cubed
    float viewMotion; // camera motion in pixels, excluding jitter and wind
    float shiftX;     // moving grid displacement from the block centre in full-resolution pixels
    float shiftY;
    float interleave; // weight of the subpixel pattern when motion has little parallax
    uint neuralLight; // use trained in-scattering for the camera march
    float stride;     // pixel spacing shared by the moving march and its reconstruction
    uint cellX;       // origin of the moving grid before wrapping into one block
    uint cellY;
    float panFrames; // consecutive low-parallax frames on the moving grid, capped at ten
};

AIR_INLINE float CloudRamp(float lo, float hi, float x)
{
    float t = saturate((x - lo) / (hi - lo));
    return t * t * (3.0f - 2.0f * t);
}

// Inside cumulus the fine grid can spend all 96 lit samples in the first 316 m, where extinction is still
// reduced. The remaining cloud then looks like clear sky. Keep the first quarter of the budget at full
// detail. Over the middle half, a quadratic ramp averages 1/3, so a peak spacing of 6 * reach / budget
// carries the ray through the softened region with a quarter left for the cloud behind it.
AIR_CONST float kCloudNearReach = 1050.0f;
AIR_INLINE float CloudNearStep(float spacing, float t, uint steps, uint budget)
{
    float invBudget = 1.0f / max(float(budget), 1.0f);
    float ramp = saturate((float(steps) + 0.5f) * (2.0f * invBudget) - 0.5f);
    float nearWeight = 1.0f - CloudRamp(kCloudNearReach, 2.0f * kCloudNearReach, t);
    float minimum = ramp * ramp * (6.0f * kCloudNearReach * invBudget) * nearWeight;
    return max(spacing, min(minimum, 250.0f));
}

// --- History of the moving layer (CloudReconstruct.hlsl, docs/architecture.md §8.19, docs/clouds/history.md) ---

// How far a reprojected value lies outside the range [lo, hi] of the march's rays around its pixel.
AIR_INLINE float CloudOutsideRange(float value, float lo, float hi)
{
    return max(max(lo - value, value - hi), 0.0f);
}

// The relative difference between the depth the history holds where the layer was and the distance at which this
// frame's layer lies from the previous camera. A depth never written (zero) or not finite matches nothing.
AIR_INLINE float CloudDepthMismatch(float previousDepth, float expected)
{
    if (!(previousDepth > 0.0f && previousDepth < 1e30f))
    {
        return 1e30f;
    }
    return abs(previousDepth - expected) / (40.0f + min(previousDepth, expected));
}

// How much a moving pixel's reprojected history conflicts with this frame's march: 0 the same layer, 1 something
// else. A subpixel move of a thin edge changes the opacity and the light a pixel sees, not the range of the rays around
// it: history within that range shows the same layer (and the clamp bounds it). History outside it shows what those
// rays no longer see: newly exposed sky, a cloud that moved on. The depths are compared where both frames see opaque
// cloud, since the depth of a translucent edge is uncertain; a mismatch there is a layer behind the old one.
AIR_INLINE float CloudHistoryConflict(float transmittance, float historyTransmittance, float transmittanceLo,
                                      float transmittanceHi, float historyLuma, float lumaLo, float lumaHi,
                                      float depthMismatch)
{
    float opacity = CloudOutsideRange(historyTransmittance, transmittanceLo, transmittanceHi);
    float light = CloudOutsideRange(historyLuma, lumaLo, lumaHi) / max(lumaHi + historyLuma, 1.0f);
    float opaque = CloudRamp(0.15f, 0.5f, 1.0f - max(transmittance, historyTransmittance));
    float depth = depthMismatch < 1e30f ? CloudRamp(0.13f, 0.32f, depthMismatch) * opaque : 1.0f;
    return max(max(CloudRamp(0.02f, 0.12f, opacity), CloudRamp(0.03f, 0.15f, light)), depth);
}

// The share of this frame's march in a moving pixel's light. The same layer keeps a short history while its
// parallax spans a few rays, more of the march where it spans several (an error in the depth of a volume moves the
// reprojection by a share of its parallax), and none where it spans many blocks. A conflict takes the march.
// `proximity` is 1 on a traced ray and falls off between rays.
AIR_INLINE float CloudMovingRefresh(float conflict, float parallax, float proximity)
{
    float refresh = lerp(0.12f, 0.40f, CloudRamp(1.5f, kCloudHistoryLimit, parallax)) + 0.23f * proximity;
    return lerp(refresh, 1.0f, max(conflict, CloudRamp(10.0f, 32.0f, parallax)));
}

// The share of this frame's march in a pixel of the moving grid: `stationary`, from the tests a still camera makes,
// below a tenth of a pixel of parallax, the moving refresh (CloudMovingRefresh) from half a pixel up. A conflict takes
// the march at any parallax except where a turn interleaves its rays (`interleave`, CloudMarcher.cpp): where a near
// cloud moved on, the pixel sees past it to a depth near the horizon, without parallax, while its history still holds
// that cloud.
AIR_INLINE float CloudMovingReplace(float stationary, float conflict, float parallax, float proximity, float interleave)
{
    float replace =
        lerp(stationary, CloudMovingRefresh(conflict, parallax, proximity), CloudRamp(0.1f, 0.5f, parallax));
    return max(replace, (1.0f - interleave) * conflict);
}

// A moving pixel's light comes from a range of distances, given by the opacity-weighted means m1 of 1 / distance and
// m2 of 1 / distance^2 along its rays (Clouds.MarchedDepth). Translation moves each part of it by a parallax
// proportional to 1 / distance, so the parts drift apart by sigma / m1 of the pixel's parallax each frame (sigma the
// standard deviation of 1 / distance): the relative spread. A single distance has none.
AIR_INLINE float CloudDepthSpread(float m1, float m2)
{
    return sqrt(max(m2 - m1 * m1, 0.0f)) / max(m1, 1e-30f);
}

// The depth the layer follows when the camera moves: one standard deviation of 1 / distance in front of the
// harmonic mean 1 / m1 (the same for a single distance). The visible contour of a thick cloud is its nearer light,
// which translation carries further than the mean; at the mean the history and the motion vectors trail it.
AIR_CONST float kCloudFrontBias = 1.0f;
AIR_INLINE float CloudFrontDepth(float m1, float m2)
{
    return 1.0f / max(m1 * (1.0f + kCloudFrontBias * CloudDepthSpread(m1, m2)), 1e-8f);
}

// The step (metres) the detail eroding the clouds' fringes moves over their base density in a frame whose base moved
// `wind` (RaytracerFrameData.cpp: half as fast again, and rising at a quarter of the base's speed). The history
// follows the base, so a kept fringe slips this step behind its detail.
AIR_INLINE float3 CloudDetailSlip(float3 wind)
{
    return float3(0.5f * wind.x, 0.25f * length(wind), 0.5f * wind.z);
}

// The share of this frame's march in a pixel whose history drifts from its light each frame: by
// `parallaxSpread` pixels where translation moves the distances its light comes from apart (parallax times
// CloudDepthSpread), and by `slip` pixels where the wind carried the fringes' detail past it (CloudDetailSlip, on the
// screen). A history that takes a share r of each frame's march trails a steady drift e by e (1 - r) / r; the share
// e / (e + kCloudDriftBound) keeps that trail at kCloudDriftBound pixels however fast the drift. A slip below a
// twentieth of a pixel (a breeze) does not count: a still camera's march between its rays is an interpolation, and
// even a small share each frame would blur the detail its history gathered over the Bayer sequence.
AIR_CONST float kCloudDriftBound = 0.15f; // pixels
AIR_INLINE float CloudDriftRefresh(float parallaxSpread, float slip)
{
    float drift = length(float2(parallaxSpread, max(slip - 0.05f, 0.0f)));
    return drift / (drift + kCloudDriftBound);
}

#ifdef __cplusplus
static_assert(sizeof(CloudMarchConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#endif

#endif
