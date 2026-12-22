#ifndef AIR_COAST_STRAND_MASK_HLSLI
#define AIR_COAST_STRAND_MASK_HLSLI

#include "air/renderer/shader/CoastWaves.h"
#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::hlsl
{
using coast::CoastInland;
using coast::CoastContourReach;
using coast::CoastReach;
using coast::CoastParameters;
using coast::CoastRamp;
using coast::CoastStrand;
#endif

struct CoastStrandSample
{
    float inland;
    float separation;
    float mask;
    bool strand;
};

AIR_INLINE CoastStrandSample CoastSampleStrand(CoastParameters model, float x, float y, float z, float r2)
{
    CoastStrandSample sample = {0.f, 0.f, 0.f, false};
    // Wetting fades out at 12 m inland. At 12 m seaward the bed is below
    // the vertical slab even with the maximum ridge and separation tolerance.
    CoastReach reach = CoastContourReach(model);
    float inner = max(0.f, reach.inner - 12.f);
    float outer = reach.outer + 12.f;
    if (model.shoreRadius <= 0.f || r2 < inner * inner || r2 > outer * outer ||
        y < model.seaLevel - .62f || y > model.seaLevel + 1.03f)
        return sample;
    sample.inland = CoastInland(model, x, z);
    sample.separation = y - model.seaLevel - CoastStrand(model, x, z, sample.inland);
    sample.mask = 1.f - CoastRamp((abs(sample.separation) - .018f) / (.052f - .018f));
    sample.strand = sample.inland > -6.f && sample.inland < 11.f && sample.mask > .9f;
    return sample;
}

#ifdef __cplusplus
} // namespace air::hlsl
#endif
#endif
