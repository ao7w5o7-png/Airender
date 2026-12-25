#include "CoastFixture.h"
#include "TestFramework.h"
#include "air/renderer/shader/CoastWaves.h"
#include "air/renderer/shader/HlslCompat.h"

#include <cstdio>

// CPU hooks for the shared whitecap shader. Match the weather lattice's
// scalar arithmetic; no GPU resources or frame globals are needed.
namespace air::hlsl
{
// NOLINTBEGIN(readability-identifier-naming): the intrinsics' own names
inline float smoothstep(float lo, float hi, float value)
{
    const float t = saturate((value - lo) / (hi - lo));
    return t * t * (3.f - 2.f * t);
}

inline void sincos(float2 phase, float2& rise, float2& fall)
{
    rise = {sin(phase.x), sin(phase.y)};
    fall = {cos(phase.x), cos(phase.y)};
}
// NOLINTEND(readability-identifier-naming)

using std::exp2;

float CoastNoise(float2 p)
{
    const auto hash = [](uint x, uint y)
    {
        uint h = x * 0x8da6b343u + y * 0xd8163841u;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        return float(h >> 8) * (1.f / 16777216.f);
    };
    const uint x = uint(int(floor(p.x))), y = uint(int(floor(p.y)));
    const float sx = frac(p.x) * frac(p.x) * (3.f - 2.f * frac(p.x));
    const float sy = frac(p.y) * frac(p.y) * (3.f - 2.f * frac(p.y));
    return lerp(lerp(hash(x, y), hash(x + 1, y), sx), lerp(hash(x, y + 1), hash(x + 1, y + 1), sx), sy);
}

float2 CoastTurn(float2 p)
{
    return {0.8f * p.x + 0.6f * p.y, 0.8f * p.y - 0.6f * p.x};
}
} // namespace air::hlsl

#include "../src/features/raytracing/shaders/water/CoastWhitecaps.hlsli"

TEST(Ocean_CoastParametersMoveWhitecapsWithTheHeightField)
{
    using namespace air;
    using namespace air::hlsl;
    auto model = CoastFixture();
    model.waveOriginX = 64.f;
    model.waveOriginZ = -32.f;
    int whiteSamples = 0, plumeSamples = 0, phaseSensitive = 0;
    float worstHeight = 0.f, worstMask = 0.f;
    for (const float dy : {0.f, 16.f})
    {
        const float dx = 128.f, dz = -64.f;
        const auto moved = coast::CoastParametersRelativeTo(model, -dx, -dy, -dz);
        auto otherPhase = model;
        otherPhase.waveOriginX += 7.f;
        otherPhase.waveOriginZ -= 11.f;
        for (const float wind : {.26f, .7f, 1.f})
            for (const float time : {0.f, 3.f, 57.f})
                for (int i = 0; i < 256; ++i)
                {
                    const int column = i % 16, row = i / 16;
                    const float x = 700.f + float(column) / 4.f, z = -200.f + float(row) / 4.f;
                    const float height = coast::CoastHeight(model, x, z, time, wind);
                    const float translated = coast::CoastHeight(moved, x + dx, z + dz, time, wind);
                    worstHeight = max(worstHeight, abs(height - translated));
                    const float3 p(x, model.seaLevel + height, z), n(0.f, 1.f, 0.f);
                    for (const float pixel : {.004f, .02f, .08f})
                    {
                        float plume, movedPlume, otherPlume;
                        const float mask = CoastWhitecaps(model, p, n, time, wind, pixel, 12.f, plume);
                        const float movedMask =
                            CoastWhitecaps(moved, p + float3(dx, dy, dz), n, time, wind, pixel, 12.f, movedPlume);
                        const float otherMask = CoastWhitecaps(otherPhase, p, n, time, wind, pixel, 12.f, otherPlume);
                        worstMask = max(worstMask, max(abs(mask - movedMask), abs(plume - movedPlume)));
                        whiteSamples += mask > .001f;
                        plumeSamples += plume > .001f;
                        phaseSensitive += abs(otherMask - mask) > .001f || abs(otherPlume - plume) > .001f;
                        EXPECT(std::isfinite(mask) && std::isfinite(plume));
                    }
                }
    }
    EXPECT(worstHeight < 1e-6f);
    EXPECT(worstMask < 1e-4f);
    EXPECT(whiteSamples > 100 && plumeSamples > 100 && phaseSensitive > 100);
    float plume = -1.f;
    EXPECT(CoastWhitecaps(model, {700.f, model.seaLevel - 2.f, -200.f}, {0.f, 1.f, 0.f}, 3.f, .7f, .02f, 12.f, plume) ==
           0.f);
    EXPECT(plume == 0.f);
    EXPECT(CoastWhitecaps(model, {700.f, model.seaLevel + 2.f, -200.f}, {0.f, 1.f, 0.f}, 3.f, .7f, .02f, 135.f,
                          plume) == 0.f);
    EXPECT(plume == 0.f);
    std::fprintf(stderr,
                 "  whitecap translation: height max %.9g m, mask/plume max %.9g; active %d/%d, phase-sensitive %d\n",
                 worstHeight, worstMask, whiteSamples, plumeSamples, phaseSensitive);
}
