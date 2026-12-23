// Shared between TaaFeature.cpp and Taa.hlsli's passes (TaaFast.hlsl, Taa.hlsl).
#ifndef AIR_TAA_SHARED_H
#define AIR_TAA_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
#include "air/renderer/Camera.h"
#include "air/renderer/Transfer.h"

#include <cmath>

namespace air::taa::gpu
{
using namespace air::hlsl;
#endif

struct TaaConstants
{
    uint color;   // Texture2D<float4>: the frame at the render resolution (sceneColor)
    uint motion;  // XY: previous - current position in render pixels
    uint history; // Texture2D<float4>: last frame's result at the output resolution; kInvalidIndex: none
    uint result;  // RWTexture2D<float4>: this frame's (rgb; a: 1)
    // The fast history: a short average of the frames that only follows the camera, whose
    // neighbourhood the result's history is clipped to (TaaFast.hlsl writes fastResult, Taa.hlsl reads it).
    uint fastHistory; // Texture2D<float4>: last frame's; kInvalidIndex: none
    uint fastResult;  // RWTexture2D<float4> (TaaFast.hlsl) / Texture2D<float4> (Taa.hlsl): this frame's
    uint renderWidth;
    uint renderHeight;
    uint width; // output resolution
    uint height;
    float jitterX; // the frame's samples lie at pixel + 0.5 + jitter (render pixels)
    float jitterY;
    float blend;     // weight of this frame in the result
    float fastBlend; // ... in the fast history
    float clip;      // the history is clipped to the fast history's mean +- clip deviations
    uint frame;      // seeds the stochastic rounding to half precision
    // A moving camera tightens the clip on the background, including the sky behind smoke.
    float cameraMoved;
    uint viewDepth;    // Texture2D<float>: linear view depth at the render resolution, or kInvalidIndex
    uint depthHistory; // Texture2D<float>: last frame's signed depth at the output resolution
    uint depthResult;  // TAA.Fast writes it, TAA reads it. Positive where both passes may use history.
    float4 previousZ;  // previous view depth = dot(xyz, float3(ndc, 1)) * viewDepth + w
    uint motionDepth;  // 0: XY only, 1: depth delta and motion class, 2: includes rough sea
};

#ifdef __cplusplus
static_assert(sizeof(TaaConstants) <= 128, "push constants are limited to 128 bytes");

// Project a point on a current camera ray onto the previous view axis. Both cameras use the same render origin.
inline float4 PreviousViewAxis(const renderer::Camera& camera, const renderer::Camera& previous, float aspect)
{
    const float3 axis = previous.Forward();
    const float slope = std::tan(0.5f * camera.verticalFov);
    return {dot(camera.Right(), axis) * slope * aspect, dot(camera.Up(), axis) * slope, dot(camera.Forward(), axis),
            dot(camera.position - previous.position, axis)};
}
#endif

AIR_CONST float kSkyDepth = 65504.0f;
AIR_CONST uint kSeaMotionDepth = 2u;

// An advancing wave and wet sand have the same depth at contact. In a frame with sea motion,
// spend the low bit of the R16F history on coverage. The depth error stays below 0.2% for
// normal half values, well within MotionDepthRange. Reserve zero and the exact sky sentinel.
AIR_INLINE uint DepthBits(float depth)
{
#ifdef __cplusplus
    return air::renderer::FloatToHalf(depth);
#else
    return f32tof16(depth);
#endif
}

AIR_INLINE float CoastalDepth(float depth, bool sea)
{
    if (depth <= 0.0f || depth >= kSkyDepth)
        return depth;
    uint bits = min(max(DepthBits(depth), 2u), 0x7bfcu);
    return f16tof32((bits & ~1u) | uint(sea));
}

// The sign only tells the second pass whether to accept colour this frame.
// A newly exposed sample still seeds the next frame, including its coverage.
AIR_INLINE float SameCoverage(float signedDepth, bool sea)
{
    float depth = abs(signedDepth);
    bool covered = depth < kSkyDepth && (DepthBits(depth) & 1u) != 0u;
    return sea == covered ? depth : 0.0f;
}

AIR_INLINE float4 HistoryOnSurface(float4 taps, bool sea)
{
    return float4(SameCoverage(taps.x, sea), SameCoverage(taps.y, sea), SameCoverage(taps.z, sea),
                  SameCoverage(taps.w, sea));
}

// The motion guide identifies the same material point in the previous view. Only jitter on a slope
// and precision of the depth history need tolerance, even if the camera or the subject travelled far.
AIR_INLINE float2 MotionDepthRange(float depth, float delta)
{
    if (depth >= kSkyDepth)
    {
        return float2(kSkyDepth, kSkyDepth);
    }
    float previous = depth + delta;
    if (!(depth > 0.0f && previous > 0.0f && previous < kSkyDepth))
    {
        return float2(1.0f, 0.0f);
    }
    return float2(max(previous * 0.94f - 0.05f, 1e-5f), min(previous * 1.06f + 0.05f, kSkyDepth - 1.0f));
}

// The Gaussian reconstruction peaks at the jittered sample nearest to the output position.
// Use its motion, material tag and depth together. Clamping before truncation also handles the edges.
AIR_INLINE uint GuideIndex(float at, float jitter, uint size)
{
    return uint(clamp(at - jitter, 0.0f, float(size - 1u)));
}

// A rigid or skinned subject tracked by a chase camera can be almost still on screen. Keep the
// variance of its history for small residual motion. Backgrounds retain the strict clip.
AIR_INLINE float HistoryMotion(float pixels, float cameraMoved, bool tracked)
{
    return tracked ? saturate(pixels) : max(saturate(2.0f * pixels), cameraMoved);
}

// A mirror reflects different light as waves tilt. Give distant facets a short history even
// during a camera pan. Keep a current-frame clip and reduce support for very large jumps.
AIR_INLINE float SeaHistoryMotion(float motion, float pixels, float sea)
{
    float support = sea * saturate((48.0f - pixels) / 24.0f);
    return motion * (1.0f - 0.55f * support);
}

// A reflected shape can slide across a wave. Keep its two history windows short and
// honour a user asking for still less history. The fast window also sets the variance scale.
AIR_INLINE float2 HistoryBlend(float blend, float fastBlend, float sea, bool tracked, float moving)
{
    float2 weights = float2(lerp(blend, max(blend, 0.30f), sea), lerp(fastBlend, max(fastBlend, 0.53f), sea));
    // A locked chase camera sees nearly the same part of the hull in successive frames.
    // Reduce the current weight only below one pixel of residual motion. Respect a full reset.
    if (tracked)
    {
        weights *= 1.0f - 0.3f * (1.0f - moving) * (1.0f - weights);
    }
    return weights;
}

// A two-channel vector carries no depth change. Allow the range from a
// stationary world point to a point tracking the camera. Small changes
// on a sloping surface between jittered samples and a wave's own motion should keep their noise history.
AIR_INLINE float2 HistoryDepthRange(float depth, float2 ndc, float4 previousZ)
{
    if (depth >= kSkyDepth)
    {
        return float2(kSkyDepth, kSkyDepth);
    }
    float projected = depth * (ndc.x * previousZ.x + ndc.y * previousZ.y + previousZ.z) + previousZ.w;
    if (!(depth > 0.0f && projected > 0.0f))
    {
        return float2(1.0f, 0.0f);
    }
    float nearZ = min(depth, projected);
    float farZ = max(depth, projected);
    return float2(max(nearZ * 0.94f - 0.05f, 1e-5f), min(farZ * 1.06f + 0.05f, kSkyDepth - 1.0f));
}

// Depth is signed for this frame's decision only. Even a rejected pixel seeds a new history next frame.
AIR_INLINE float MatchesDepth(float signedDepth, float2 range)
{
    float depth = abs(signedDepth);
    return depth >= range.x && depth <= range.y ? 1.0f : 0.0f;
}

// Check the central bilinear footprint of the colour history (GatherRed order: bottom left, bottom right,
// top right, top left). A thin rail can contaminate it even when the nearest sample shows the water.
AIR_INLINE bool HistoryVisible(float4 depths, float2 f, float2 range)
{
    float top = lerp(MatchesDepth(depths.w, range), MatchesDepth(depths.z, range), f.x);
    float bottom = lerp(MatchesDepth(depths.x, range), MatchesDepth(depths.y, range), f.x);
    return lerp(top, bottom, f.y) >= 0.8f;
}

#ifdef __cplusplus
} // namespace air::taa::gpu
#endif

#endif
