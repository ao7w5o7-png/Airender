// Eye adaptation, one group: meters the frame's histogram (the geometric mean of the pixels between the
// meterLow and meterHigh fractions of those within kMeterStops of the upper one, exposed to middle grey), darkens
// that exposure where the brighter half of the pixels lies more than highlightStops above it (highlight
// protection), clamps it, adds the compensation and moves the adapted exposure towards it, faster when the scene
// brightens than when it darkens. Clears the histogram for the next frame's Measure.

#include "Exposure.hlsli"

groupshared uint sCounts[kHistogramBins];

// The mean log2 luminance of the pixels ranked between the lowFraction and highFraction of the total (counted
// from bin `first`), each bin's share of them at its centre; weight: how many pixels that is.
float MeanLog2(uint first, float total, float lowFraction, float highFraction, out float weight)
{
    const float low = lowFraction * total;
    const float high = max(highFraction * total, low + 1.0f);
    float below = 0.0f;
    float sum = 0.0f;
    weight = 0.0f;
    for (uint i = first; i < kHistogramBins; ++i)
    {
        const float count = float(sCounts[i]);
        const float inside = clamp(below + count, low, high) - clamp(below, low, high);
        sum += inside * (kLogMin + (float(i) + 0.5f) * (kLogMax - kLogMin) / float(kHistogramBins));
        weight += inside;
        below += count;
    }
    return weight > 0.0f ? sum / weight : 0.0f;
}

[numthreads(256, 1, 1)]
void Main(uint index : SV_GroupIndex)
{
    RWByteAddressBuffer histogram = ResourceDescriptorHeap[g.histogram];
    sCounts[index] = histogram.Load(index * 4u);
    histogram.Store(index * 4u, 0u);
    GroupMemoryBarrierWithGroupSync();
    if (index != 0u)
    {
        return;
    }

    float total = 0.0f;
    for (uint i = 0; i < kHistogramBins; ++i)
    {
        total += float(sCounts[i]);
    }
    // The bin at the metering's upper end, and the pixels within kMeterStops below it.
    uint first = 0;
    {
        float below = 0.0f;
        uint upper = kHistogramBins - 1u;
        for (uint i = 0; i < kHistogramBins; ++i)
        {
            below += float(sCounts[i]);
            if (below >= g.meterHigh * total)
            {
                upper = i;
                break;
            }
        }
        const uint range = uint(kMeterStops * float(kHistogramBins) / (kLogMax - kLogMin));
        first = upper > range ? upper - range : 0u;
        for (uint i = 0; i < first; ++i)
        {
            total -= float(sCounts[i]);
        }
    }
    RWStructuredBuffer<ExposureState> states = ResourceDescriptorHeap[g.state];
    ExposureState state = states[0];
    const bool history = state.valid != 0.0f && (g.flags & kFlagReset) == 0u;
    const float cameraEv100 = Ev100FromScale(g.cameraExposure);
    // Nothing measured (no valid pixel): the last metering stands.
    float target = state.valid != 0.0f ? state.targetEv100 : cameraEv100;
    float luminance = state.luminance;
    if (total > 0.0f)
    {
        float weight;
        const float meanLog2 = MeanLog2(first, total, g.meterLow, g.meterHigh, weight);
        if (weight > 0.0f)
        {
            luminance = exp2(meanLog2);
            float metered = log2(luminance / (1.2f * kMiddleGrey));
            // Highlight protection: a view whose brighter half lies far above its mean (a shaded arcade with a
            // sunlit palace beyond it) is not exposed for its shade alone. Views whose brighter half lies within
            // highlightStops of their mean (natural ones: about a stop) keep their metering.
            float brightWeight;
            const float brightLog2 = MeanLog2(first, total, kHighlightLow, kHighlightHigh, brightWeight);
            if (brightWeight > 0.0f)
            {
                metered = max(metered, brightLog2 - log2(1.2f * kMiddleGrey) - g.highlightStops);
            }
            target = clamp(metered, g.minEv100, g.maxEv100) - g.compensation;
        }
    }
    float ev100 = cameraEv100;
    if ((g.flags & kFlagAuto) != 0u)
    {
        ev100 = target;
        if (history)
        {
            // A brighter scene asks for a higher exposure value.
            const float rate = target > state.ev100 ? g.lightRate : g.darkRate;
            ev100 = target + (state.ev100 - target) * exp(-rate * g.timeStep);
        }
    }
    state.ev100 = ev100;
    state.targetEv100 = target;
    state.luminance = luminance;
    state.valid = 1.0f;
    states[0] = state;
}
