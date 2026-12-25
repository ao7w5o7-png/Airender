#include "../src/features/raytracing/shaders/water/CoastStrandMask.hlsli"
#include "CoastFixture.h"
#include "TestFramework.h"

#include <cmath>
#include <numbers>

using namespace air;
using namespace air::hlsl;

TEST(Ocean_CoastParametersClassifySmallAndLegacyStrands)
{
    // Query the actual ground, including its small ridges, around each shore.
    // A radial broad phase must never discard this known strand surface.
    for (const float radius : {.5f, 1.f, 10.f, 27.f, 28.f, 60.f})
    {
        auto model = CoastFixture();
        model.shoreRadius = radius;
        if (radius != 60.f)
            model.radiusCos2 = model.radiusSin3 = model.radiusCos5 = model.radiusSin8 = model.radiusCos12 = 0.f;
        for (int i = 0; i < 360; ++i)
        {
            const float a = float(i) * std::numbers::pi_v<float> / 180.f;
            for (const float inland : {-5.5f, -2.f, 0.f, 4.f, 9.5f})
            {
                const float r = coast::CoastRadius(model, a) - inland;
                if (r <= 0.f)
                    continue;
                const float x = model.shoreX + r * std::cos(a);
                const float z = model.shoreZ + r * std::sin(a);
                const float d = coast::CoastInland(model, x, z);
                const float y = model.seaLevel + coast::CoastStrand(model, x, z, d);
                const float dx = x - model.shoreX, dz = z - model.shoreZ;
                const auto sample = CoastSampleStrand(model, x, y, z, dx * dx + dz * dz);
                EXPECT(sample.strand);
                EXPECT(sample.mask == 1.f);
                EXPECT(std::abs(sample.inland - inland) < 1e-4f);
            }
        }
    }
}

TEST(Ocean_CoastParametersClassifyStrandMasksAndBounds)
{
    auto model = CoastFixture();
    model.shoreRadius = 10.f;
    model.radiusCos2 = model.radiusSin3 = model.radiusCos5 = model.radiusSin8 = model.radiusCos12 = 0.f;
    const float x = model.shoreX + 10.f, z = model.shoreZ;
    const float y = model.seaLevel + coast::CoastStrand(model, x, z, 0.f);
    EXPECT(CoastSampleStrand(model, x, y, z, 100.f).strand);
    const auto partial = CoastSampleStrand(model, x, y + .035f, z, 100.f);
    EXPECT(partial.mask > 0.f && partial.mask < .9f);
    EXPECT(!partial.strand);
    EXPECT(CoastSampleStrand(model, x, y + .06f, z, 100.f).mask == 0.f);
    EXPECT(CoastSampleStrand(model, x, model.seaLevel - 1.f, z, 100.f).mask == 0.f);
    EXPECT(CoastSampleStrand(model, x, model.seaLevel + 2.f, z, 100.f).mask == 0.f);
    // The centre of a tiny shore can itself be wet sand.
    model.shoreRadius = .5f;
    const float centreY = model.seaLevel + coast::CoastStrand(model, model.shoreX, z, .5f);
    EXPECT(CoastSampleStrand(model, model.shoreX, centreY, z, 0.f).strand);
    model.shoreRadius = 0.f;
    EXPECT(CoastSampleStrand(model, x, y, z, 100.f).mask == 0.f);
    // Harmonic extrema outside the old fixed annulus still belong to the shore.
    model.shoreRadius = 60.f;
    model.radiusCos2 = 35.f;
    model.phaseCos2 = 0.f;
    for (const float a : {0.f, std::numbers::pi_v<float> / 2.f})
    {
        const float r = coast::CoastRadius(model, a);
        const float px = model.shoreX + r * std::cos(a), pz = z + r * std::sin(a);
        const float d = coast::CoastInland(model, px, pz);
        const float py = model.seaLevel + coast::CoastStrand(model, px, pz, d);
        EXPECT(CoastSampleStrand(model, px, py, pz, r * r).strand);
    }
}

TEST(Ocean_CoastParametersKeepHeightAndSurfAtHarmonicExtrema)
{
    for (const float radius : {60.f, 100.f})
    {
        auto model = CoastFixture();
        model.shoreRadius = radius;
        model.radiusCos2 = radius == 60.f ? 35.f : 60.f;
        model.phaseCos2 = 0.f;
        model.radiusSin3 = model.radiusCos5 = model.radiusSin8 = model.radiusCos12 = 0.f;
        const float contour = radius + model.radiusCos2;
        const float x = model.shoreX + contour, z = model.shoreZ;
        EXPECT(coast::CoastOffshore(model, x, z, .26f) == 1.f);
        EXPECT(coast::CoastHeightRegion(model, contour * contour));
        EXPECT(coast::CoastSurfRegion(model, contour * contour));
        const float y = model.seaLevel + coast::CoastStrand(model, x, z, 0.f);
        EXPECT(CoastSampleStrand(model, x, y, z, contour * contour).strand);
        for (const float time : {0.f, 3.f, 57.f})
        {
            const float expected = coast::CoastBore(coast::CoastFront(model, x, z, 0.f, time, .26f), 0.f, .26f);
            EXPECT(std::abs(coast::CoastHeight(model, x, z, time, .26f) - expected) < 1e-6f);
        }
        // At the former 110 m cutoff the smaller contour is still blending.
        // Compare to the open-water field combined with the independently queried bore.
        if (radius == 60.f)
        {
            auto open = model;
            open.shoreRadius = 0.f;
            const float px = model.shoreX + 110.f;
            const float d = coast::CoastInland(model, px, z);
            EXPECT(d == -15.f);
            EXPECT(coast::CoastSurfRegion(model, 110.f * 110.f));
            const float blend = 20.f / 27.f;
            for (const float time : {0.f, 3.f, 57.f})
            {
                const float outer = coast::CoastHeight(open, px, z, time, .26f);
                const float bore = coast::CoastBore(coast::CoastFront(model, px, z, d, time, .26f), d, .26f);
                const float expected = outer * (1.f - .7f * blend) + blend * bore;
                EXPECT(std::abs(coast::CoastHeight(model, px, z, time, .26f) - expected) < 1e-6f);
                const float left = coast::CoastHeight(model, px - 1.f / 1024.f, z, time, .26f);
                const float right = coast::CoastHeight(model, px + 1.f / 1024.f, z, time, .26f);
                EXPECT(std::abs(right - left) < .002f);
            }
        }
        // Both harmonic extrema and every point with a nonzero height blend
        // fit the shared height broad phase; the surf blend has its own support.
        for (const float a : {0.f, std::numbers::pi_v<float> / 2.f})
            for (const float d : {-30.9f, -28.9f, -15.f, -5.f, 0.f, 5.f})
            {
                const float r = coast::CoastRadius(model, a) - d;
                EXPECT(coast::CoastHeightRegion(model, r * r));
                if (d > -29.f)
                    EXPECT(coast::CoastSurfRegion(model, r * r));
                if (d > -6.f)
                {
                    const float px = model.shoreX + r * std::cos(a), pz = z + r * std::sin(a);
                    const float py = model.seaLevel + coast::CoastStrand(model, px, pz, d);
                    EXPECT(CoastSampleStrand(model, px, py, pz, r * r).strand);
                }
            }
        // A conservative envelope may include open water on another angle.
        // Outside the blend it must retain that water's shelter multiplier.
        model.shoreX = 200.f;
        model.shoreZ = 0.f;
        model.shelterHalfWidth = 0.f;
        model.shelterSideWidth = 1.f;
        const float pz = radius - model.radiusCos2 + 32.f;
        auto open = model;
        open.shoreRadius = 0.f;
        EXPECT(coast::CoastOffshore(model, model.shoreX, pz, .26f) > 0.f);
        EXPECT(coast::CoastOffshore(model, model.shoreX, pz, .26f) < 1.f);
        EXPECT(coast::CoastHeight(model, model.shoreX, pz, 3.f, .26f) ==
               coast::CoastHeight(open, model.shoreX, pz, 3.f, .26f));
    }
}

TEST(Ocean_CoastParametersBoundEveryHarmonicAndSmallSpray)
{
    auto model = CoastFixture();
    model.shoreRadius = 10.f;
    model.radiusCos2 = -60.f;
    model.radiusSin3 = 35.f;
    model.radiusCos5 = -20.f;
    model.radiusSin8 = 12.f;
    model.radiusCos12 = -5.f;
    const auto reach = coast::CoastContourReach(model);
    EXPECT(reach.inner == 0.f && reach.outer == 142.f);
    for (int i = 0; i < 360; ++i)
    {
        const float a = float(i) * std::numbers::pi_v<float> / 180.f;
        const float radius = coast::CoastRadius(model, a);
        EXPECT(radius <= reach.outer);
        if (radius > 0.f)
            EXPECT(coast::CoastSprayRegion(model, (radius + 15.9f) * (radius + 15.9f), 26.f));
    }
    model.radiusCos2 = model.radiusSin3 = model.radiusCos5 = model.radiusSin8 = model.radiusCos12 = 0.f;
    // A camera inside the former 13 m exclusion can see a small shore's spray.
    EXPECT(coast::CoastSprayRegion(model, 0.f, 26.f));
    EXPECT(coast::CoastSprayRegion(model, 12.f * 12.f, 26.f));
    EXPECT(!coast::CoastSprayRegion(model, 53.f * 53.f, 26.f));
}
