// Learn corrections to an endpoint quadrature. Transmittance multiplies
// everything behind this interval. Source gain scales only its cloud light.
#include "CloudSegmentWeights.hlsli"

float2 CloudSegment(float2 mean, float2 slope, float len, CloudData c, float detail, float endT,
                    out float at, out float density, out float baseDensity)
{
    float mid = endT - 0.5f * len;
    float fade = smoothstep(0.0f, 1050.0f, mid);
    // Average the two endpoint extinctions including the near-camera quadratic term.
    float square = mean.x * mean.x + 0.25f * slope.x * slope.x;
    float mass = lerp(0.055f * mean.x + 0.105f * square, mean.x, fade);
    float tau = len * c.extinction * mass;
    float ratio = len / c.sliceHeight;
#ifdef AIR_CLOUD_CAPTURE_RAYS
    // Make the training distribution independent of previously fitted weights.
    float2 transfer = 1.0f;
#else
    float2 transfer = CloudSegmentTransfer(float4(mean.x, abs(slope.x), mean.y, min(ratio, 2.7f)),
                                           float4(slope.x, detail, min(tau, 1.75f), slope.y));
#endif
    // One light query at the first moment of a linear density profile.
    // Its displacement from the midpoint is bounded by a sixth of the interval.
    float shift = slope.x / max(12.0f * mean.x, 1e-4f);
    at = mid + len * shift;
    density = mean.x + slope.x * shift;
    baseDensity = mean.y + slope.y * shift;
    return float2(tau * transfer.x, transfer.y);
}
