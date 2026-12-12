// The ripples on still water (shader/Ripples.hlsli, docs/architecture.md §8.37), run on the shader source itself: the
// waves follow the capillary-gravity dispersion on the clock's period, their slopes have the root mean square they are
// given (scaled by the gusts' patches down to the calm share), the lulls leave the share of the water
// calm their gustiness says, a footprint moves the variance of the waves it averages away to the lobe without losing
// any, and the field repeats over its tile, its period and the drift's wrap, so that a move of the render origin and
// the clocks' wraps leave the water as it was.

#include "TestFramework.h"

#include "air/renderer/shader/HlslCompat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace air::hlsl;

namespace ripples
{
#include "air/renderer/shader/Ripples.hlsli"
} // namespace ripples

namespace
{

constexpr double kPi = 3.14159265358979;
constexpr float kBreeze = 4.0f; // m/s: the waves whole where the gusts strike

struct Moments
{
    double meanSquare = 0.0;  // of the slopes' length
    double unresolved = 0.0;  // the mean variance the footprint took
    double patchSquare = 0.0; // the patches' mean square
    double scaleSquare = 0.0; // RippleStrength's mean square over the same places
};

// The slopes over a grid of points 7 cm apart across 18 m (no multiple of any wave's length), at time `time`.
Moments SlopeMoments(float amplitude, float gusts, float footprint, float time = 3.25f, float wind = kBreeze)
{
    Moments m;
    const float2 heading(std::cos(0.6f), std::sin(0.6f));
    int count = 0;
    for (int i = 0; i < 256; ++i)
    {
        for (int j = 0; j < 256; ++j)
        {
            const float2 p(-9.0f + 0.0703f * float(i), -9.0f + 0.0703f * float(j));
            float unresolved = 0.0f;
            const float2 drift(1.5f, -2.0f);
            const float2 s =
                ripples::RippleSlope(p, amplitude, wind, heading, time, drift, gusts, footprint, unresolved);
            const double patch = ripples::RipplePatch(p, heading, drift, gusts);
            const double scale = ripples::RippleStrength(wind, wind > 0.0f ? float(patch) : 0.0f);
            m.meanSquare += double(s.x) * s.x + double(s.y) * s.y;
            m.unresolved += unresolved;
            m.patchSquare += patch * patch;
            m.scaleSquare += scale * scale;
            ++count;
        }
    }
    m.meanSquare /= count;
    m.unresolved /= count;
    m.patchSquare /= count;
    m.scaleSquare /= count;
    return m;
}

bool Near(double value, double expected, double tolerance, const char* what)
{
    if (std::abs(value - expected) <= tolerance)
    {
        return true;
    }
    std::fprintf(stderr, "  %s = %.6g, expected %.6g +- %.6g\n", what, value, expected, tolerance);
    return false;
}

// A wave's frequency against the dispersion at its wave number, to the clock's resolution, and a whole number of
// cycles over the clock's period.
bool FollowsDispersion(double k, double f)
{
    const double omega = std::sqrt(9.81 * k + 7.4e-5 * k * k * k);
    const double cycles = f * ripples::kRipplePeriod;
    return Near(f, omega / (2.0 * kPi), 0.5 / ripples::kRipplePeriod + 1e-5, "frequency") &&
           Near(cycles, std::round(cycles), 2e-3, "cycles over the period");
}

} // namespace

TEST(Ripples_WavesFollowTheirDispersion)
{
    // Every wave's frequency follows its wave number, longest first, its direction a unit vector, the weights' mean
    // square 1.
    double squares = 0.0;
    for (uint i = 0; i < ripples::kRippleWaves; ++i)
    {
        const double k = ripples::kRippleTable[6 * i];
        EXPECT(FollowsDispersion(k, ripples::kRippleTable[6 * i + 1]));
        const double c = ripples::kRippleTable[6 * i + 2];
        const double s = ripples::kRippleTable[6 * i + 3];
        EXPECT(Near(c * c + s * s, 1.0, 1e-4, "direction's length"));
        if (i > 0)
        {
            EXPECT(k > ripples::kRippleTable[6 * (i - 1)]);
        }
        squares += double(ripples::kRippleTable[6 * i + 5]) * ripples::kRippleTable[6 * i + 5];
    }
    EXPECT(Near(squares / ripples::kRippleWaves, 1.0, 1e-3, "weights' mean square"));
    // Neither centimetre grain nor metre-long swell: the waves lie within 5 - 50 cm.
    EXPECT(2.0 * kPi / ripples::kRippleTable[0] < 0.5);
    EXPECT(2.0 * kPi / ripples::kRippleTable[6 * (ripples::kRippleWaves - 1)] > 0.05);
}

TEST(Ripples_SlopesHaveTheirRootMeanSquare)
{
    // Without gusts the slopes' mean square is RippleVariance's everywhere; with them it is scaled by RippleStrength's
    // mean square over the same places (the waves are the same in a patch and out of it, only weaker), never below the
    // calm share's; in calm air only the calm share is left.
    const float amplitude = 0.05f;
    const Moments steady = SlopeMoments(amplitude, 0.0f, 0.0f);
    const double whole = ripples::RippleVariance(amplitude, kBreeze);
    EXPECT(Near(whole, amplitude * amplitude, 1e-9, "RippleVariance"));
    EXPECT(Near(steady.meanSquare, whole, 0.08 * whole, "mean square, no gusts"));
    EXPECT(steady.unresolved == 0.0);
    EXPECT(steady.patchSquare == 1.0);
    const Moments gusty = SlopeMoments(amplitude, 0.6f, 0.0f);
    EXPECT(gusty.patchSquare > 0.15 && gusty.patchSquare < 0.8);
    const double calmShare = ripples::kRippleCalmShare * ripples::kRippleCalmShare;
    EXPECT(gusty.scaleSquare > calmShare && gusty.scaleSquare < 0.85);
    const double expected = amplitude * amplitude * gusty.scaleSquare;
    EXPECT(Near(gusty.meanSquare, expected, 0.12 * expected, "mean square, gusts 0.6"));
    const Moments calm = SlopeMoments(amplitude, 0.6f, 0.0f, 3.25f, 0.0f);
    const double calmExpected = amplitude * amplitude * calmShare;
    EXPECT(Near(calm.meanSquare, calmExpected, 0.12 * calmExpected, "mean square, calm air"));
}

TEST(Ripples_GustsLeaveCalmPatches)
{
    // Over 256 m of water (no multiple of the front's or the noise's lengths) the lulls leave about a quarter of it
    // calm at gustiness 0.5 and about half at 1, the gusts strike a fifth or so of it whole, and without gusts every
    // place ripples whole. A tile further, and with the drift a wrap further, the patches are the same.
    const float2 heading(std::cos(0.9f), std::sin(0.9f));
    for (float gusts : {0.0f, 0.5f, 1.0f})
    {
        int calm = 0, whole = 0, outside = 0, count = 0;
        double worst = 0.0;
        for (int i = 0; i < 512; ++i)
        {
            for (int j = 0; j < 512; ++j)
            {
                const float2 p(-128.0f + 0.5003f * float(i), -128.0f + 0.4997f * float(j));
                const float2 drift(7.0f, -3.0f);
                const float patch = ripples::RipplePatch(p, heading, drift, gusts);
                outside += patch < 0.0f || patch > 1.0f ? 1 : 0;
                calm += patch == 0.0f ? 1 : 0;
                whole += patch == 1.0f ? 1 : 0;
                ++count;
                if ((i % 16) == 0 && (j % 16) == 0)
                {
                    const float moved = ripples::RipplePatch(
                        float2(p.x + ripples::kRippleTile, p.y - ripples::kRippleTile), heading, drift, gusts);
                    const float carried =
                        ripples::RipplePatch(p, heading, float2(drift.x + ripples::kRippleDriftWrap, drift.y), gusts);
                    worst = std::max({worst, double(std::abs(moved - patch)), double(std::abs(carried - patch))});
                }
            }
        }
        EXPECT(outside == 0);
        EXPECT(Near(worst, 0.0, 0.02, "patches a tile or a wrap further"));
        const double calmShare = double(calm) / count;
        const double wholeShare = double(whole) / count;
        if (gusts == 0.0f)
        {
            EXPECT(whole == count);
        }
        else
        {
            const double expected = gusts == 0.5f ? 0.25 : 0.5;
            EXPECT(Near(calmShare, expected, 0.07, "calm share"));
            EXPECT(wholeShare > 0.12 && wholeShare < 0.32);
        }
    }
}

TEST(Ripples_FootprintKeepsTheVariance)
{
    // Over a wider footprint fewer waves show and the lobe takes the rest: what shows and what the lobe takes add up to
    // the whole variance at every width, what shows falls as the footprint grows, and past the longest waves' length
    // the lobe has it all.
    const float amplitude = 0.04f;
    const double whole = ripples::RippleVariance(amplitude, kBreeze);
    double shown = 1e9;
    for (float footprint : {0.0f, 0.01f, 0.03f, 0.1f, 0.3f, 1.5f})
    {
        const Moments m = SlopeMoments(amplitude, 0.0f, footprint);
        EXPECT(Near(m.meanSquare + m.unresolved, whole, 0.08 * whole, "shown + unresolved"));
        EXPECT(m.meanSquare < shown);
        shown = m.meanSquare;
    }
    EXPECT(shown < 1e-4 * whole);
}

TEST(Ripples_RepeatOverTheirTileAndPeriod)
{
    // Moved by a tile (the render origin's steps are multiples of it), a period later, or with the gusts' patches
    // carried a wrap further, the slopes are the same within the rounding of positions and times.
    const float2 heading(std::cos(-2.1f), std::sin(-2.1f));
    const float amplitude = 0.05f;
    double worst = 0.0;
    for (int i = 0; i < 64; ++i)
    {
        const float2 p(0.37f * float(i) - 11.0f, 5.0f - 0.23f * float(i));
        const float time = 1.7f + 3.1f * float(i);
        float unresolved = 0.0f;
        const float2 drift(-3.0f, 4.0f);
        const float2 s = ripples::RippleSlope(p, amplitude, kBreeze, heading, time, drift, 0.5f, 0.0f, unresolved);
        const float2 moved = ripples::RippleSlope(float2(p.x + ripples::kRippleTile, p.y - ripples::kRippleTile),
                                                  amplitude, kBreeze, heading, time, drift, 0.5f, 0.0f, unresolved);
        const float2 later = ripples::RippleSlope(p, amplitude, kBreeze, heading, time + ripples::kRipplePeriod, drift,
                                                  0.5f, 0.0f, unresolved);
        const float2 carried =
            ripples::RippleSlope(p, amplitude, kBreeze, heading, time,
                                 float2(drift.x + ripples::kRippleDriftWrap, drift.y), 0.5f, 0.0f, unresolved);
        for (const float2& other : {moved, later, carried})
        {
            worst = std::max(worst, double(std::hypot(other.x - s.x, other.y - s.y)));
        }
    }
    EXPECT(Near(worst, 0.0, 0.15 * amplitude, "largest change"));
}
