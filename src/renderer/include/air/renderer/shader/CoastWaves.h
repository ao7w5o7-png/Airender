#pragma once

// Metres in absolute world space. This is evaluated after FFT displacement on
// the GPU and after inversion of the same displacement by the buoyancy probes.
#include "air/renderer/shader/CoastParameters.h"

#ifdef __cplusplus
#include <cmath>
namespace air::coast
{
using std::abs;
using std::atan2;
using std::cos;
using std::sin;
using std::sqrt;
#define AIR_COAST inline
#else
#define AIR_COAST
#endif

AIR_COAST float CoastRamp(float x)
{
    float t = x < 0.f ? 0.f : (x > 1.f ? 1.f : x);
    return t * t * (3.f - 2.f * t);
}

AIR_COAST float CoastRadius(CoastParameters model, float a)
{
    return model.shoreRadius + model.radiusCos2 * cos(2.f * a + model.phaseCos2) +
           model.radiusSin3 * sin(3.f * a + model.phaseSin3) + model.radiusCos5 * cos(5.f * a + model.phaseCos5) +
           model.radiusSin8 * sin(8.f * a + model.phaseSin8) + model.radiusCos12 * cos(12.f * a + model.phaseCos12);
}

struct CoastReach
{
    float inner, outer;
};

// Conservative contour envelope, including caller-supplied harmonic extrema.
AIR_COAST CoastReach CoastContourReach(CoastParameters model)
{
    float variation = abs(model.radiusCos2) + abs(model.radiusSin3) + abs(model.radiusCos5) + abs(model.radiusSin8) +
                      abs(model.radiusCos12);
    CoastReach reach;
    float inner = model.shoreRadius - variation;
    reach.inner = inner > 0.f ? inner : 0.f;
    reach.outer = model.shoreRadius + variation;
    return reach;
}

// Each broad phase includes the full support of its branch's widest blend.
static const float kCoastHeightSeaward = 31.f;
static const float kCoastSurfSeaward = 29.f;
static const float kCoastSpraySeaward = 16.f;
static const float kCoastSprayRange = 26.f;

AIR_COAST bool CoastHeightRegion(CoastParameters model, float r2)
{
    float outer = CoastContourReach(model).outer + kCoastHeightSeaward;
    return model.shoreRadius > 0.f && r2 < outer * outer;
}

AIR_COAST bool CoastSurfRegion(CoastParameters model, float r2)
{
    float outer = CoastContourReach(model).outer + kCoastSurfSeaward;
    return model.shoreRadius > 0.f && r2 < outer * outer;
}

AIR_COAST bool CoastSprayRegion(CoastParameters model, float r2, float range)
{
    CoastReach reach = CoastContourReach(model);
    float outer = reach.outer + kCoastSpraySeaward + range;
    float inner = reach.inner - range;
    inner = inner > 0.f ? inner : 0.f;
    return model.shoreRadius > 0.f && r2 <= outer * outer && r2 >= inner * inner;
}

AIR_COAST float CoastInland(CoastParameters model, float x, float z)
{
    float dx = x - model.shoreX, dz = z - model.shoreZ;
    float r = sqrt(dx * dx + dz * dz);
    return (r < 1.f ? model.shoreRadius : CoastRadius(model, atan2(dz, dx))) - r;
}

// Sand ridges deflect the waterline and leave small channels behind the
// retreating sheet. Shared by the actual ground mesh and the wetting pass.
AIR_COAST float CoastStrand(CoastParameters model, float x, float z, float d)
{
    x -= model.shoreX;
    z -= model.shoreZ;
    float bar = .034f * sin(.63f * x + .30f * z + .82f * sin(.68f * z)) + .023f * sin(.24f * x - .95f * z);
    // A shallow trough under the breaking line keeps the bed covered
    // between wave groups. Leave the last two metres and run-up intact.
    float trough = .16f * CoastRamp((-d - 2.f) / 3.f) * CoastRamp((d + 18.f) / 8.f);
    return .073f * d + .012f * sin(.97f * x + .31f * z) * cos(.53f * z) +
           bar * CoastRamp((d + 4.f) / 4.f) * CoastRamp((11.f - d) / 4.f) - trough;
}

struct CoastBreaker
{
    float phase;
    float strength;
};

// Sampling the contour only for the envelope keeps a wave group on one
// stretch of beach. Its carrier always uses the full cross-shore distance,
// including the last metres where the crest collapses into a sheet.
AIR_COAST CoastBreaker CoastFront(CoastParameters model, float x, float z, float d, float t, float wind)
{
    float dx = x - model.shoreX, dz = z - model.shoreZ;
    float r = sqrt(dx * dx + dz * dz);
    float inv = 1.f / (r > 1.f ? r : 1.f);
    float exposure = CoastRamp(.46f + .65f * (.94f * dx - .34f * dz) * inv);
    float sx = dx * ((r + d) * inv), sz = dz * ((r + d) * inv);

    // Groups travel in with the wave train. Their centres wander locally
    // instead of sweeping around the perimeter as time increases.
    float age = t - .29f * (d < -2.f ? d + 2.f : 0.f);
    float a = sin(.19f * sz + .12f * sx + 1.25f * sin(.39f * age + .056f * sx));
    float b = cos(.32f * sx - .34f * sz + 1.17f * sin(.53f * age + .034f * sz));
    float group = CoastRamp(.54f + .42f * a + .31f * b + .15f * sin(.12f * sz - .21f * age));
    // A small delay at promontories breaks up the line of arrival without a
    // persistent alongshore phase gradient.
    float bend = 1.17f * sin(.043f * sz + .027f * sx) + .32f * sin(.119f * sz - .073f * sx);
    CoastBreaker front;
    front.strength = (.24f + .76f * group) * (.32f + .22f * wind + (.68f - .22f * wind) * exposure);
    // Two beats carried with the incident sets change the interval between
    // crests. The bounded delay stops advancing with depth at the beach toe.
    float delay = .48f * sin(.34f * age + .64f * bend) + .29f * sin(.57f * age - .35f * bend);
    front.phase = .58f * d - 1.44f * t + bend + .14f * a + delay;
    return front;
}

AIR_COAST float CoastBore(CoastBreaker front, float d, float wind)
{
    // From four metres out, the wave breaks and feeds a connected swash.
    // Smoothly limit the phase delay of the water level at the beach toe.
    // Continuing a full sinusoid up the sand would leave detached crests.
    float x = d + 4.f;
    float loss = x <= 0.f ? 0.f : (x < 4.f ? .125f * x * x : x - 2.f);
    float phase = front.phase - .58f * loss;
    // A stronger shoaling wave has a narrower crest and a steeper front.
    float steep = front.strength * CoastRamp((d + 20.f) / 13.f);
    float crest = cos(phase) + (.16f + .14f * steep) * cos(2.f * phase + .43f + .25f * steep);
    if (crest < 0.f)
        crest *= 1.f - .72f * CoastRamp((d + 6.f) / 4.f);
    float water = (.41f + .40f * wind * wind) * front.strength * crest;
    // Leave a low, advancing ripple in the thin sheet. Its slope is much
    // smaller than the beach grade, even during the backwash.
    float sheet = CoastRamp((d + 3.f) / 3.f);
    return water * (1.f - .28f * CoastRamp((d + 2.f) / 9.f)) + .018f * sheet * front.strength * cos(front.phase);
}

// A scene-defined shelter fades along its axis and across its sides.
// Strong wind reaches farther into the sheltered water.
AIR_COAST float CoastOffshore(CoastParameters model, float x, float z, float wind)
{
    if (model.enabled <= 0.f)
        return 0.f;
    float along = CoastRamp((x - model.shelterAlongStart) / model.shelterAlongWidth);
    float dz = z - model.shelterCentreZ;
    float side = CoastRamp(((dz < 0.f ? -dz : dz) - model.shelterHalfWidth) / model.shelterSideWidth);
    float gale = CoastRamp((wind - .39f) / .56f);
    return CoastRamp((x - model.offshoreStart) / model.offshoreWidth) *
           (1.f - (1.f - along) * (1.f - side) * (1.f - gale));
}

// Vessel probes use the full field. A distant mesh cannot represent the
// shorter waves, but the corresponding reflection can still resolve them.
AIR_COAST float CoastHeightFiltered(CoastParameters model, float x, float z, float t, float wind, float footprint)
{
    float offshore = CoastOffshore(model, x, z, wind);
    if (offshore <= 0.f)
        return 0.f;
    float energy = wind * wind;
    // The incoming short-wave component has limited fetch in the sheltered region.
    // Preserve long swell while short waves build outside the shelter.
    // The scene supplies an oblique exposure ramp for the crossing waves.
    float exposed = CoastRamp((model.exposureSlope * (x - model.exposureStartX) - (z - model.exposureStartZ)) /
                              model.exposureWidth);
    float fetch = exposed + (1.f - exposed) * CoastRamp((wind - .39f) / .56f);
    float worldX = x, worldZ = z;
    x -= model.waveOriginX;
    z -= model.waveOriginZ;
    // Nearby wave vectors interfere to form travelling groups in each train.
    // All frequencies follow sqrt(g * |k|) in deep water.
    float swell = .64f * sin(-.135f * x + .061f * z - 1.205f * t) +
                  .28f * sin(-.093f * x + .084f * z - 1.109f * t + .7f) +
                  .18f * cos(-.192f * x + .023f * z - 1.377f * t);
    float crossSea = .35f * sin(-.165f * x - .194f * z - 1.58f * t) + .23f * cos(-.125f * x - .255f * z - 1.669f * t);
    float shortSea = .19f * cos(.138f * x - .455f * z - 2.16f * t) + .14f * sin(.009f * x - .41f * z - 2.006f * t);
    // A second swell crosses the existing train in exposed water.
    // Let adjacent wave numbers beat against each other. Their group
    // velocity is lower than the speed of individual passing crests.
    float open = exposed * CoastRamp((worldX - model.crossingStart) / model.crossingWidth);
    float group = .5f + .5f * cos(-.058f * x + .022f * z - .196f * t + 1.33f);
    float crossing =
        .37f * cos(-.094f * x - .049f * z - 1.020f * t + 1.63f) + .22f * sin(-.115f * x - .019f * z - 1.069f * t);
    float wave = swell + crossSea + shortSea + open * (crossing + .44f * (group - .5f) * crossSea);
    // Lift converging crests and widen troughs without raising mean sea level.
    // The expected square is half the sum of squared component amplitudes.
    float variance = .37575f + .09265f * open * open;
    float shaped = wave + fetch * (.13f + .06f * wind + .055f * open) * (wave * wave - variance);
    float outer = (.048f + .63f * energy + fetch * (.13f + .18f * wind - .24f * energy)) * shaped;
    float chop = fetch * (1.f - CoastRamp((footprint - 1.4f) / 5.6f));
    if (chop > 0.f)
    {
        // Short wind waves grow on the exposed crests and fade in the troughs.
        float ripples = .70f * sin(-.69f * x + .32f * z - 2.73f * t) + .40f * sin(-.49f * x - .75f * z - 2.96f * t) +
                        .30f * cos(-.93f * x - .11f * z - 3.03f * t) + .20f * cos(-1.25f * x + .39f * z - 3.58f * t);
        outer += (.050f + .074f * wind) * chop * (.92f + .38f * wave) * ripples;
        // Shorter, steeper sets arrive in patches, then weaken on the
        // back of a swell. Filter these before the coarser wind waves.
        float fine = open * (1.f - CoastRamp((footprint - .32f) / 1.06f));
        if (fine > 0.f)
        {
            float facets = .61f * cos(-1.64f * x + .72f * z - 4.192f * t) +
                           .47f * sin(-2.11f * x - .33f * z - 4.577f * t + 2.11f) +
                           .33f * sin(-1.59f * x + 2.03f * z - 5.030f * t) +
                           .24f * cos(-3.47f * x + .28f * z - 5.844f * t + .57f);
            float packet = (.34f + 1.12f * group) * (.46f + .70f * CoastRamp(.5f + .56f * wave));
            outer += fine * (.018f + .037f * wind) * packet * facets;
        }
    }
    x = worldX;
    z = worldZ;
    float dx = x - model.shoreX, dz = z - model.shoreZ;
    if (CoastHeightRegion(model, dx * dx + dz * dz))
    {
        float d = CoastInland(model, x, z);
        float blend = CoastRamp((d + kCoastHeightSeaward) / 24.f);
        if (blend <= 0.f)
            return outer * offshore;
        float wash = CoastRamp((d + 8.f) / 6.f);
        float breaker = CoastBore(CoastFront(model, x, z, d, t, wind), d, wind);
        float level = outer * (1.f - .70f * blend - .30f * wash) + blend * breaker;
        if (wind > .34f && d < -1.f && level < 0.f)
        {
            // Reserve water above the strand's ridges when storm troughs
            // coincide. Compress just the last quarter of the available
            // column, with matching slope at the transition. The fade at
            // the beach leaves the swash free to run back down the sand.
            float column = -.065f * d + .09f * CoastRamp((-d - 2.f) / 3.f) - .04f;
            float excess = -level - .75f * column;
            if (excess > 0.f)
            {
                float weight = blend * CoastRamp((-d - 1.f) / 2.f) * CoastRamp((wind - .34f) / .32f);
                level += weight * excess * excess / (.25f * column + excess);
            }
        }
        return level * CoastRamp((11.f - d) / 7.f);
    }
    return outer * offshore;
}

AIR_COAST float CoastHeight(CoastParameters model, float x, float z, float t, float wind)
{
    return CoastHeightFiltered(model, x, z, t, wind, 0.f);
}
#undef AIR_COAST
#ifdef __cplusplus
} // namespace air::coast
#endif
