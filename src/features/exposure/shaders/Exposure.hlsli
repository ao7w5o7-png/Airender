// Shared by the exposure passes (docs/architecture.md §8.27).

#include "ExposureShared.h"

[[vk::push_constant]] ConstantBuffer<ExposureConstants> g : register(b0);

float Luminance(float3 color)
{
    return dot(color, float3(0.2126f, 0.7152f, 0.0722f));
}

// renderer::ExposureScale and its inverse.
float ExposureScale(float ev100)
{
    return 1.0f / (1.2f * exp2(ev100));
}

float Ev100FromScale(float scale)
{
    return -log2(1.2f * scale);
}

// The log2 of a pixel's luminance in nits, clamped to the measured range (no light: its bottom); false for
// NaN and infinite values, which are left to the tone mapper's check.
bool LogLuminance(float3 color, out float logLuminance)
{
    const float y = Luminance(color) / g.cameraExposure;
    logLuminance = kLogMin;
    if (isnan(y) || isinf(y))
    {
        return false;
    }
    logLuminance = y > 0.0f ? clamp(log2(y), kLogMin, kLogMax) : kLogMin;
    return true;
}

// Pixels without light (the void around a closed scene, black materials in shade) say nothing about the light
// the eye adapts to: the metering leaves out whatever lies at the bottom of the range.
bool Metered(float logLuminance)
{
    return logLuminance > kLogMin;
}

// Position of a log luminance along the measured range, 0 at kLogMin and 1 at kLogMax.
float LogPosition(float logLuminance)
{
    return (logLuminance - kLogMin) / (kLogMax - kLogMin);
}
