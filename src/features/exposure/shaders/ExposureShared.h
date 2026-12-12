// Shared between ExposureFeature.cpp and its passes (docs/architecture.md §8.27): eye adaptation (a histogram
// of the frame's luminance metered and followed over time) and local exposure (a bilateral grid of it).
#ifndef AIR_EXPOSURE_SHARED_H
#define AIR_EXPOSURE_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::exposure::gpu
{
using namespace air::hlsl;
#endif

// Luminance (nits) is measured in log2 over a fixed range, wide enough for starlight and the sunlit snow
// alike; the sun's disc and anything darker than its bottom count in the end bins.
AIR_CONST float kLogMin = -12.0f;
AIR_CONST float kLogMax = 20.0f;
AIR_CONST uint kHistogramBins = 256; // an eighth of a stop each
AIR_CONST uint kGridDepth = 64;      // the bilateral grid's luminance axis: half a stop each
// The grid's cells are square, kGridRows of them over the output's height: the local exposure's scale follows
// the image, not its resolution.
AIR_CONST uint kGridRows = 32;
AIR_CONST uint kGridBlurRadius = 9; // taps on either side along the luminance axis (4.5 stops: 3 edgeStops)
// The metering leaves out pixels this many stops darker than its upper end (the meterHigh fraction): the void
// around a closed scene, to which a denoiser leaves a trace of light, would otherwise pull the exposure up.
AIR_CONST float kMeterStops = 12.0f;
// Highlight protection: the brighter half of the pixels (ranked between these fractions, the brightest 2% left
// out: the sun's disc, glints) is metered too, and may lie at most highlightStops above the metering's exposure.
// A shaded view with sunlit parts is otherwise exposed for its shade, and the sunlit parts wash out.
AIR_CONST float kHighlightLow = 0.5f;
AIR_CONST float kHighlightHigh = 0.98f;
// Middle grey: the exposed value the metered luminance is given (before the compensation), and the level
// the local exposure compresses the regions' luminance towards.
AIR_CONST float kMiddleGrey = 0.18f;

AIR_CONST uint kFlagAuto = 1u;  // eye adaptation (else the camera's exposure)
AIR_CONST uint kFlagLocal = 2u; // local exposure
AIR_CONST uint kFlagReset = 4u; // no history: the exposure takes the metered value at once

AIR_CONST uint kViewImage = 0;
AIR_CONST uint kViewBase = 1; // the grid's smoothed luminance, exposed like the image
AIR_CONST uint kViewGain = 2; // the local exposure's change, display colours: blue darker, red brighter

// What Adapt keeps from frame to frame (and the feature reads back for its status).
struct ExposureState
{
    float ev100;       // the adapted exposure (EV100 of renderer::ExposureScale)
    float targetEv100; // what this frame's metering asked for
    float luminance;   // the metered mean (nits, geometric) of the pixels between meterLow and meterHigh
    float valid;       // 1 once written
};

struct ExposureConstants
{
    uint image;      // Texture2D<float4> (Measure) / RWTexture2D<float4> (Apply): the output, scene-linear
    uint histogram;  // RWByteAddressBuffer: kHistogramBins counts (Measure adds, Adapt reads and clears)
    uint state;      // RWStructuredBuffer<ExposureState> (Adapt) / StructuredBuffer<ExposureState> (Apply)
    uint gridInput;  // Texture3D<float2>: the grid a pass reads (sum of weight * log2 luminance, weight)
    uint gridOutput; // RWTexture3D<float2>: the grid a pass writes
    uint width;      // output resolution
    uint height;
    uint cellSize; // pixels per grid cell side
    uint gridWidth;
    uint gridHeight;
    uint flags;           // kFlag*
    uint view;            // kView*
    float cameraExposure; // radiance (nits) -> image (slots::kExposure): what the image is exposed with
    float compensation;   // stops added to the metered exposure
    float minEv100;       // limits of the metered exposure (before the compensation)
    float maxEv100;
    float meterLow;          // the darkest pixels left out of the metering (fraction)
    float meterHigh;         // the metering's upper end (fraction from the darkest)
    float lightRate;         // the exposure's approach per second when the scene brightens (1 / s)
    float darkRate;          // ... when it darkens
    float timeStep;          // seconds since the last frame
    float highlightStops;    // highlight protection: the brighter half's metering at most this far above (stops)
    float highlightContrast; // scale of the regions' log luminance above middle grey (1: unchanged)
    float highlightKnee;     // stops above middle grey beyond which a region keeps kneeContrast instead
    float kneeContrast;      // scale of the regions' log luminance beyond the knee
    float shadowContrast;    // ... below middle grey
    float detailStrength;    // scale of the pixels' log luminance about their region's (1: unchanged)
    float edgeStops;         // the grid's smoothing along log luminance (standard deviation, stops)
};

#ifdef __cplusplus
static_assert(sizeof(ExposureState) == 16);
static_assert(sizeof(ExposureConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::exposure::gpu
#endif

#endif
