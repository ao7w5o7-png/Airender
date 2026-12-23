// Energy conservation and consistency of the path tracer BSDF, run on the shader source itself.

#include "TestFramework.h"

#include "air/features/pathtracer/Bsdf.h"
#include "air/renderer/SceneDesc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

using air::pt::Material;
using air::pt::Rgb;

namespace
{

constexpr float kRoughness[] = {0.0f, 0.1f, 0.25f, 0.5f, 0.75f, 1.0f};
constexpr float kCosTheta[] = {0.05f, 0.2f, 0.5f, 0.8f, 1.0f};

bool Near(float value, float expected, float tolerance, const char* what, const Material& m, float mu)
{
    if (std::abs(value - expected) <= tolerance)
    {
        return true;
    }
    std::fprintf(stderr, "  %s = %.4f, expected %.4f +- %.4f (roughness %.2f metallic %.2f mu %.2f)\n", what, value,
                 expected, tolerance, m.roughness, m.metallic, mu);
    return false;
}

} // namespace

// A white material must reflect all incoming energy at every angle and roughness: the furnace
// test fails when energy is lost (missing multiple scattering) or created (double counting).
TEST(Bsdf_WhiteFurnaceMetal)
{
    for (float roughness : kRoughness)
    {
        for (float mu : kCosTheta)
        {
            const Material m{{1.0f, 1.0f, 1.0f}, roughness, 1.0f};
            const Rgb albedo = air::pt::EstimateAlbedo(m, mu, 1 << 15);
            EXPECT(Near(albedo[0], 1.0f, 0.02f, "metal albedo", m, mu));
        }
    }
}

TEST(Bsdf_WhiteFurnaceDielectric)
{
    for (float roughness : kRoughness)
    {
        for (float mu : kCosTheta)
        {
            const Material m{{1.0f, 1.0f, 1.0f}, roughness, 0.0f};
            const Rgb albedo = air::pt::EstimateAlbedo(m, mu, 1 << 15);
            EXPECT(Near(albedo[1], 1.0f, 0.02f, "dielectric albedo", m, mu));
        }
    }
}

// A material that keeps part or none of its specular reflection (renderer::Material::specular) hands the rest to its
// diffuse base: white, it still reflects all; black, its reflection scales with the share kept.
TEST(Bsdf_SpecularShareKeepsTheEnergy)
{
    for (float roughness : kRoughness)
    {
        for (float mu : kCosTheta)
        {
            for (float specular : {0.0f, 0.5f})
            {
                Material white{{1.0f, 1.0f, 1.0f}, roughness, 0.0f};
                white.specular = specular;
                EXPECT(
                    Near(air::pt::EstimateAlbedo(white, mu, 1 << 15)[1], 1.0f, 0.02f, "matte white albedo", white, mu));
                if (specular == 0.0f) // Lambert's: uniform directions estimate it well
                {
                    EXPECT(Near(air::pt::EstimateAlbedoUniform(white, mu, 1 << 16)[1], 1.0f, 0.02f,
                                "matte white albedo (uniform)", white, mu));
                }
            }
            Material black{{0.0f, 0.0f, 0.0f}, roughness, 0.0f};
            const float whole = air::pt::EstimateAlbedoUniform(black, mu, 1 << 16)[1];
            black.specular = 0.5f;
            const float half = air::pt::EstimateAlbedoUniform(black, mu, 1 << 16)[1];
            black.specular = 0.0f;
            const float none = air::pt::EstimateAlbedoUniform(black, mu, 1 << 16)[1];
            EXPECT(Near(half, 0.5f * whole, 0.002f + 0.01f * whole, "half the specular albedo", black, mu));
            EXPECT(Near(none, 0.0f, 1e-6f, "no specular albedo", black, mu));
        }
    }
}

TEST(Bsdf_NeverReflectsMoreThanItReceives)
{
    for (float roughness : kRoughness)
    {
        for (float metallic : {0.0f, 0.5f, 1.0f})
        {
            const Material m{{0.9f, 0.5f, 0.1f}, roughness, metallic};
            const Rgb albedo = air::pt::EstimateAlbedo(m, 0.6f, 1 << 14);
            for (float channel : albedo)
            {
                EXPECT(channel >= 0.0f && channel <= 1.01f);
            }
        }
    }
}

// A thin leaf (renderer::Material::translucency): the light arriving at it from behind is reflected (the BSDF's
// directional albedo there, by reciprocity) or let through (LeafTransmittance), never more than arrives, at any
// colour, roughness and angle; and a real leaf's transmission (a dark green let through as much as it reflects) is not
// cut by the bound. Added to a full reflection, the transmission scattered baseColor (1 + translucency).
TEST(Bsdf_LeafScattersNoMoreThanItReceives)
{
    for (float base : {0.1f, 0.5f, 0.9f, 1.0f})
    {
        for (float roughness : {0.2f, 0.5f, 0.9f})
        {
            for (float mu : kCosTheta)
            {
                const Material m{{base, 0.5f * base, 0.2f * base}, roughness, 0.0f};
                const Rgb reflected = air::pt::EstimateAlbedo(m, mu, 1 << 14);
                const Rgb through = air::pt::LeafTransmittance(m, 1.0f, mu);
                for (int c = 0; c < 3; ++c)
                {
                    EXPECT(through[c] >= 0.0f);
                    EXPECT(Near(std::min(reflected[c] + through[c], 1.0f), reflected[c] + through[c], 0.02f,
                                "reflected + let through", m, mu));
                }
            }
        }
    }
    const Material leaf{{0.06f, 0.12f, 0.03f}, 0.5f, 0.0f};
    for (float mu : kCosTheta)
    {
        const Rgb through = air::pt::LeafTransmittance(leaf, 0.8f, mu);
        EXPECT(Near(through[1], 0.8f * 0.12f, 1e-5f, "a leaf's transmission", leaf, mu));
    }
    const Material metal{{0.9f, 0.9f, 0.9f}, 0.5f, 1.0f};
    EXPECT(air::pt::LeafTransmittance(metal, 1.0f, 0.5f)[0] == 0.0f);
}

// The sampler's weights must integrate to the same albedo as brute-force uniform sampling.
TEST(Bsdf_SamplingMatchesUniformIntegration)
{
    for (float roughness : {0.4f, 0.7f, 1.0f})
    {
        for (float metallic : {0.0f, 1.0f})
        {
            const Material m{{0.7f, 0.4f, 0.2f}, roughness, metallic};
            const Rgb sampled = air::pt::EstimateAlbedo(m, 0.7f, 1 << 16);
            const Rgb uniform = air::pt::EstimateAlbedoUniform(m, 0.7f, 1 << 18);
            for (int c = 0; c < 3; ++c)
            {
                EXPECT(Near(sampled[c], uniform[c], 0.015f, "sampled vs uniform", m, 0.7f));
            }
        }
    }
}

TEST(Bsdf_Reciprocity)
{
    const air::pt::Direction a = {0.3f, -0.2f, 0.932738f};
    const air::pt::Direction b = {-0.6f, 0.5f, 0.6244998f};
    for (float roughness : kRoughness)
    {
        for (float metallic : {0.0f, 0.5f, 1.0f})
        {
            const Material m{{0.8f, 0.6f, 0.3f}, roughness, metallic};
            const air::pt::BsdfValue ab = air::pt::EvaluateBsdf(m, a, b);
            const air::pt::BsdfValue ba = air::pt::EvaluateBsdf(m, b, a);
            for (int c = 0; c < 3; ++c)
            {
                const float fab = ab.fCos[c] / b[2];
                const float fba = ba.fCos[c] / a[2];
                EXPECT(std::abs(fab - fba) <= 1e-4f * std::max(1.0f, fab));
            }
        }
    }
}

TEST(Bsdf_SampleWeightMatchesEvaluation)
{
    const Material m{{0.5f, 0.6f, 0.7f}, 0.35f, 0.3f};
    const air::pt::Direction wo = {0.6f, 0.0f, 0.8f};
    const air::pt::BsdfDraw s = air::pt::SampleBsdf(m, wo, 0.3f, 0.42f, 0.77f);
    EXPECT(s.valid);
    const air::pt::BsdfValue e = air::pt::EvaluateBsdf(m, wo, s.wi);
    EXPECT(std::abs(e.pdf - s.pdf) <= 1e-5f * std::max(1.0f, e.pdf));
    EXPECT(std::abs(e.fCos[0] / e.pdf - s.weight[0]) <= 1e-4f);
}

// A shading normal leaning 35 degrees away from the surface's normal (as a normal map bends it): the
// diffuse lobe still reflects all the light that arrives from above the surface, what it sends below
// it mirrored back up; the specular lobes lose their (small) share below it; nothing is gained. A white
// rough dielectric lost up to a third of its light at grazing views without the mirror.
TEST(Bsdf_SurfaceKeepsTheDiffuseLightOfALeaningShadingNormal)
{
    const float tilt = 35.0f * 3.14159265f / 180.0f;
    const air::pt::Direction ng = {std::sin(tilt), 0.0f, std::cos(tilt)};
    for (float roughness : {0.1f, 0.5f, 1.0f})
    {
        for (float metallic : {0.0f, 1.0f})
        {
            const Material m{{1.0f, 1.0f, 1.0f}, roughness, metallic};
            // wo above both the surface and the shading plane, from the side the normal leans to and the other.
            for (const air::pt::Direction& wo :
                 {air::pt::Direction{0.8f, 0.0f, 0.6f}, air::pt::Direction{-0.3f, 0.0f, 0.953939f},
                  air::pt::Direction{0.0f, 0.7f, 0.714143f}})
            {
                const air::pt::Rgb plain = air::pt::EstimateAlbedo(m, wo[2], 1 << 15);
                const air::pt::Rgb surface = air::pt::EstimateSurfaceAlbedo(m, wo, ng, 1 << 15);
                EXPECT(surface[1] <= plain[1] + 0.01f);
                if (metallic == 0.0f && roughness >= 0.5f)
                {
                    EXPECT(Near(surface[1], plain[1], 0.03f, "dielectric albedo on a surface", m, wo[2]));
                }
            }
        }
    }
}

// The mirrored lobes' samples and their evaluation (each direction its own value plus its mirror
// image's, the pdfs likewise) integrate to the same albedo as uniform sampling around the surface.
TEST(Bsdf_SurfaceSamplingMatchesUniformIntegration)
{
    const float tilt = 25.0f * 3.14159265f / 180.0f;
    const air::pt::Direction ng = {0.0f, std::sin(tilt), std::cos(tilt)};
    const air::pt::Direction wo = {0.2f, 0.5f, 0.842615f};
    for (float roughness : {0.4f, 0.8f})
    {
        for (float metallic : {0.0f, 1.0f})
        {
            const Material m{{0.7f, 0.4f, 0.2f}, roughness, metallic};
            const air::pt::Rgb sampled = air::pt::EstimateSurfaceAlbedo(m, wo, ng, 1 << 16);
            const air::pt::Rgb uniform = air::pt::EstimateSurfaceAlbedoUniform(m, wo, ng, 1 << 18);
            for (int c = 0; c < 3; ++c)
            {
                EXPECT(Near(sampled[c], uniform[c], 0.015f, "surface: sampled vs uniform", m, wo[2]));
            }
            const air::pt::BsdfDraw s = air::pt::SampleSurfaceBsdf(m, wo, ng, 0.6f, 0.3f, 0.9f);
            EXPECT(s.valid);
            const air::pt::BsdfValue e = air::pt::EvaluateSurfaceBsdf(m, wo, ng, s.wi);
            EXPECT(std::abs(e.pdf - s.pdf) <= 1e-5f * std::max(1.0f, e.pdf));
            EXPECT(s.wi[0] * ng[0] + s.wi[1] * ng[1] + s.wi[2] * ng[2] > 0.0f);
        }
    }
}

TEST(Bsdf_LutIsBoundedAndMonotonic)
{
    const auto lut = air::pt::GetBsdfLut();
    for (float v : lut)
    {
        EXPECT(v >= 0.0f && v <= 1.0f);
    }
    // At normal incidence a smooth mirror reflects everything and roughness only loses energy.
    EXPECT(lut[31] > 0.99f);
    EXPECT(lut[31 * 32 + 31] < lut[31]);
}
