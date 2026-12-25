// The water's BSDF and medium (air/renderer/shader/Water.hlsli, docs/architecture.md §8.37), run on the shader source
// itself: reciprocity across the interface, energy, sampling against evaluation, free flights and the refracted sun.

#include "TestFramework.h"

#include "air/features/raytracing/WaterBsdf.h"

#include "../shaders/indirect/MirrorLobe.hlsli"

#include <algorithm>
#include <cmath>
#include <cstdio>

using air::pt::Direction;
using air::pt::Rgb;
using air::pt::WaterBsdf;

namespace
{

constexpr float kPi = 3.14159265358979f;

// A low-discrepancy sequence (R2, Roberts 2018) for the integrals below: smoother than random numbers at the same
// count, deterministic.
struct R2
{
    double x = 0.5;
    double y = 0.5;
    double z = 0.5;
    void Next()
    {
        x += 0.8191725133961645;
        y += 0.6710436067037893;
        z += 0.5497004779019703;
        x -= std::floor(x);
        y -= std::floor(y);
        z -= std::floor(z);
    }
};

Direction FromAngles(float cosTheta, float phi)
{
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
    return {sinTheta * std::cos(phi), sinTheta * std::sin(phi), cosTheta};
}

// The index of refraction on a direction's side: the air above, the water below.
float SideIndex(const WaterBsdf& w, const Direction& d)
{
    return d[2] > 0.0f ? 1.0f : w.ior;
}

bool Near(float value, float expected, float tolerance, const char* what)
{
    if (std::abs(value - expected) <= tolerance)
    {
        return true;
    }
    std::fprintf(stderr, "  %s = %.5f, expected %.5f +- %.5f\n", what, value, expected, tolerance);
    return false;
}

// What the surface sends towards wo of the white furnace's light, by its own sampling: radiance L above the water and
// eta^2 L below, which each direction's weight carries relative to wo's side. 1 for a lossless surface.
float FurnaceBySampling(const WaterBsdf& w, const Direction& wo, unsigned count)
{
    double sum = 0.0;
    R2 r;
    for (unsigned i = 0; i < count; ++i)
    {
        r.Next();
        const air::pt::BsdfDraw s = air::pt::SampleWater(w, wo, float(r.x), float(r.y), float(r.z));
        if (s.valid)
        {
            const float ratio = SideIndex(w, s.wi) / SideIndex(w, wo);
            sum += double(s.weight[1] * ratio * ratio);
        }
    }
    return float(sum / count);
}

// The same by uniform directions over the sphere through EvaluateWater, and the integral of the pdf (1).
void FurnaceUniform(const WaterBsdf& w, const Direction& wo, unsigned count, float* furnace, float* pdfIntegral)
{
    double sum = 0.0;
    double pdf = 0.0;
    R2 r;
    for (unsigned i = 0; i < count; ++i)
    {
        r.Next();
        const Direction wi = FromAngles(float(1.0 - 2.0 * r.x), float(2.0 * kPi * r.y));
        const air::pt::BsdfValue v = air::pt::EvaluateWater(w, wo, wi);
        const float ratio = SideIndex(w, wi) / SideIndex(w, wo);
        sum += double(v.fCos[1] * ratio * ratio) * 4.0 * kPi;
        pdf += double(v.pdf) * 4.0 * kPi;
    }
    *furnace = float(sum / count);
    *pdfIntegral = float(pdf / count);
}

} // namespace

// Generalized reciprocity (Veach 1997, 5.3.1): f(wo, wi) / eta(wo)^2 = f(wi, wo) / eta(wi)^2 for every pair of
// directions on either side, the interface's reflection and transmission, total internal reflection and the foam.
TEST(Water_Reciprocity)
{
    for (float roughness : {0.05f, 0.2f, 0.5f})
    {
        for (float foam : {0.0f, 0.4f})
        {
            const WaterBsdf w{1.33f, roughness, foam, {0.8f, 0.85f, 0.9f}};
            R2 r;
            for (int i = 0; i < 400; ++i)
            {
                r.Next();
                const Direction a = FromAngles(float(2.0 * r.x - 1.0), float(2.0 * kPi * r.y));
                r.Next();
                const Direction b = FromAngles(float(2.0 * r.x - 1.0), float(2.0 * kPi * r.y));
                if (std::abs(a[2]) < 0.02f || std::abs(b[2]) < 0.02f)
                {
                    continue;
                }
                const float fab = air::pt::EvaluateWater(w, a, b).fCos[0] / std::abs(b[2]);
                const float fba = air::pt::EvaluateWater(w, b, a).fCos[0] / std::abs(a[2]);
                const float na = SideIndex(w, a);
                const float nb = SideIndex(w, b);
                const float left = fab / (na * na);
                const float right = fba / (nb * nb);
                EXPECT(
                    Near(left, right, 1e-4f + 2e-3f * std::max(left, right), "f(a, b) / n(a)^2 vs f(b, a) / n(b)^2"));
            }
        }
    }
}

// A lossless interface (and white foam) keeps the white furnace's equilibrium: every direction's light comes back
// towards wo, from either side, total internal reflection included. Rough interfaces lose what their single
// scattering misses (GGX without multiple scattering): little at water's roughness.
TEST(Water_FurnaceEnergy)
{
    for (float cosO : {0.05f, 0.3f, 0.7f, 1.0f, -0.2f, -0.6f, -0.95f})
    {
        const Direction wo = FromAngles(cosO, 0.3f);
        const WaterBsdf smooth{1.33f, 0.03f, 0.0f, {1.0f, 1.0f, 1.0f}};
        EXPECT(Near(FurnaceBySampling(smooth, wo, 1 << 15), 1.0f, 0.01f, "smooth interface"));
        const WaterBsdf foam{1.33f, 0.03f, 0.5f, {1.0f, 1.0f, 1.0f}};
        EXPECT(Near(FurnaceBySampling(foam, wo, 1 << 15), 1.0f, 0.01f, "half foam"));
        // White or not, foam absorbs nothing: what it does not reflect passes.
        const WaterBsdf allFoam{1.33f, 0.03f, 1.0f, {0.7f, 0.7f, 0.7f}};
        EXPECT(Near(FurnaceBySampling(allFoam, wo, 1 << 15), 1.0f, 0.01f, "foam alone"));
        const WaterBsdf rough{1.33f, 0.3f, 0.0f, {1.0f, 1.0f, 1.0f}};
        const float roughFurnace = FurnaceBySampling(rough, wo, 1 << 15);
        EXPECT(roughFurnace <= 1.005f && roughFurnace >= 0.9f);
    }
}

// The sampler's weights integrate to what uniform directions through EvaluateWater give, and its pdf integrates to 1:
// sampling, evaluation and the pdf MIS uses agree.
TEST(Water_SamplingMatchesEvaluation)
{
    for (float roughness : {0.3f, 0.5f})
    {
        for (float cosO : {0.2f, 0.8f, -0.3f, -0.9f})
        {
            const Direction wo = FromAngles(cosO, 1.1f);
            const WaterBsdf w{1.33f, roughness, 0.3f, {0.9f, 0.9f, 0.9f}};
            float uniform = 0.0f;
            float pdfIntegral = 0.0f;
            FurnaceUniform(w, wo, 1 << 20, &uniform, &pdfIntegral);
            const float sampled = FurnaceBySampling(w, wo, 1 << 16);
            EXPECT(Near(sampled, uniform, 0.02f, "sampled vs uniform"));
            EXPECT(pdfIntegral <= 1.01f && pdfIntegral >= 0.9f);
        }
    }
    // Every sample's weight is f |cos| / pdf at its own direction.
    const WaterBsdf w{1.33f, 0.1f, 0.2f, {0.9f, 0.9f, 0.9f}};
    R2 r;
    for (int i = 0; i < 2000; ++i)
    {
        r.Next();
        const Direction wo = FromAngles(i % 2 == 0 ? 0.6f : -0.7f, float(r.z) * 6.0f);
        const air::pt::BsdfDraw s = air::pt::SampleWater(w, wo, float(r.x), float(r.y), float(r.z));
        if (!s.valid)
        {
            continue;
        }
        const air::pt::BsdfValue v = air::pt::EvaluateWater(w, wo, s.wi);
        EXPECT(Near(s.pdf, v.pdf, 1e-3f * v.pdf, "sample pdf"));
        EXPECT(Near(s.weight[2], v.fCos[2] / v.pdf, 1e-3f * s.weight[2] + 1e-6f, "sample weight"));
    }
}

// The real-time split (Water.hlsli SampleWaterSide): each side's sampler integrates to that side's part of the
// uniform integral, its weights are f |cos| / pdf, and its pdf is zero on the other side; the two sides sum to the
// whole.
TEST(Water_SidesSplitTheIntegral)
{
    for (float foam : {0.0f, 0.3f})
    {
        for (float cosO : {0.3f, 0.9f, -0.4f, -0.9f})
        {
            const Direction wo = FromAngles(cosO, 0.7f);
            const WaterBsdf w{1.33f, 0.3f, foam, {0.85f, 0.9f, 0.95f}};
            double side[2] = {0.0, 0.0};
            R2 u;
            const unsigned count = 1 << 20;
            for (unsigned i = 0; i < count; ++i)
            {
                u.Next();
                const Direction wi = FromAngles(float(1.0 - 2.0 * u.x), float(2.0 * kPi * u.y));
                const float ratio = SideIndex(w, wi) / SideIndex(w, wo);
                side[wi[2] * wo[2] > 0.0f ? 0 : 1] +=
                    double(air::pt::EvaluateWater(w, wo, wi).fCos[1] * ratio * ratio) * 4.0 * kPi / count;
            }
            double total = 0.0;
            for (int same = 0; same < 2; ++same)
            {
                const bool sameSide = same == 0;
                double sum = 0.0;
                R2 r;
                const unsigned draws = 1 << 16;
                for (unsigned i = 0; i < draws; ++i)
                {
                    r.Next();
                    const air::pt::BsdfDraw d =
                        air::pt::SampleWaterSide(w, wo, float(r.x), float(r.y), float(r.z), sameSide);
                    if (!d.valid)
                    {
                        continue;
                    }
                    EXPECT((d.wi[2] * wo[2] > 0.0f) == sameSide);
                    const float pdf = air::pt::WaterSidePdf(w, wo, d.wi, sameSide);
                    EXPECT(Near(d.pdf, pdf, 1e-3f * pdf, "side pdf"));
                    EXPECT(air::pt::WaterSidePdf(w, wo, d.wi, !sameSide) == 0.0f);
                    const float ratio = SideIndex(w, d.wi) / SideIndex(w, wo);
                    sum += double(d.weight[1] * ratio * ratio) / draws;
                }
                EXPECT(Near(float(sum), float(side[same]), 0.01f + 0.02f * float(side[same]), "side vs uniform"));
                total += sum;
            }
            EXPECT(Near(float(total), FurnaceBySampling(w, wo, 1 << 16), 0.02f, "sides vs whole"));
        }
    }
}

// Rippled water's mirror image without a random choice follows the facets the eye sees: against the integral over the
// slopes along the sight and across it, each facet by the area it shows the eye, the light they return and the lean of
// the one that stands for it; and how far their cosines spread around that one's (MirrorLobe.hlsli MirrorSeenShare).
TEST(Water_MirrorFollowsTheFacetsTheEyeSees)
{
    auto fresnel = [](double cosO)
    {
        const double cosT = std::sqrt(1.0 - (1.0 - cosO * cosO) / (1.33 * 1.33));
        const double rs = (cosO - 1.33 * cosT) / (cosO + 1.33 * cosT);
        const double rp = (1.33 * cosO - cosT) / (1.33 * cosO + cosT);
        return 0.5 * (rs * rs + rp * rp);
    };
    for (double variance : {0.0005, 0.005, 0.02, 0.04})
    {
        for (double mu : {0.005, 0.05, 0.2, 0.4, 0.95})
        {
            const double deviation = std::sqrt(0.5 * variance);
            const double run = std::sqrt(1.0 - mu * mu);
            double seen = 0.0;
            double sums[4] = {}; // the light returned, times the slope towards the eye, the cosine, its square
            for (int i = -500; i <= 500; ++i)
            {
                for (int k = -40; k <= 40; ++k)
                {
                    const double along = 0.01 * i;
                    const double across = 0.1 * k;
                    const double shown = mu + run * along * deviation;
                    if (shown > 0.0)
                    {
                        const double area = std::exp(-0.5 * (along * along + across * across)) * shown;
                        const double length2 = 1.0 + (along * along + across * across) * deviation * deviation;
                        const double cosine = shown / std::sqrt(length2);
                        const double returned = area * fresnel(cosine);
                        seen += area;
                        sums[0] += returned;
                        sums[1] += returned * along * deviation;
                        sums[2] += returned * cosine;
                        sums[3] += returned * cosine * cosine;
                    }
                }
            }
            const auto facets = air::pt::EvaluateWaterFacets(float(mu), float(variance), 1.33f);
            EXPECT(std::abs(facets.share * seen / sums[0] - 1.0) < 0.03);
            EXPECT(std::abs(facets.lean - sums[1] / sums[0]) < 0.004);
            if (mu < 0.5)
            {
                const double cosine = sums[2] / sums[0];
                const double spread = std::sqrt(sums[3] / sums[0] - cosine * cosine);
                const double share = air::pt::gpu::MirrorSeenShare(float(deviation), float(cosine));
                EXPECT(std::abs(share * deviation / spread - 1.0) < 0.1);
            }
        }
    }
    for (float mu : {0.01f, 0.3f, 1.0f})
    {
        const auto level = air::pt::EvaluateWaterFacets(mu, 0.0f, 1.33f);
        EXPECT(Near(level.share, float(fresnel(mu)), 1e-4f, "level water's share") && level.lean == 0.0f);
    }
}

// A smooth interface reflects as Fresnel says, and from below it reflects everything outside Snell's window.
TEST(Water_SmoothFresnelAndTotalInternalReflection)
{
    const WaterBsdf w{1.33f, 0.0f, 0.0f, {1.0f, 1.0f, 1.0f}};
    const float normal = (0.33f / 2.33f) * (0.33f / 2.33f); // 0.0201
    R2 r;
    double reflected = 0.0;
    double below = 0.0;
    const unsigned count = 1 << 14;
    for (unsigned i = 0; i < count; ++i)
    {
        r.Next();
        const air::pt::BsdfDraw s = air::pt::SampleWater(w, {0.0f, 0.0f, 1.0f}, float(r.x), float(r.y), float(r.z));
        reflected += s.valid && s.wi[2] > 0.0f ? s.weight[0] : 0.0;
        // From below at 60 degrees, past the critical angle (48.75): all of it comes back down.
        const air::pt::BsdfDraw t =
            air::pt::SampleWater(w, FromAngles(-0.5f, 0.0f), float(r.x), float(r.y), float(r.z));
        below += t.valid && t.wi[2] < 0.0f ? t.weight[0] : 0.0;
    }
    EXPECT(Near(float(reflected / count), normal, 0.004f, "reflectance at normal incidence"));
    EXPECT(Near(float(below / count), 1.0f, 0.01f, "total internal reflection"));
}

// Free flights are unbiased: what passes a segment averages to its transmittance, what scatters within it to the
// medium's scattering integrated along it, for media that scatter evenly, by colour, or not at all.
TEST(Water_FreeFlights)
{
    const Rgb absorptions[] = {{0.32f, 0.055f, 0.007f}, {0.0f, 0.0f, 0.0f}, {0.3f, 0.26f, 1.2f}};
    const Rgb scatterings[] = {{0.018f, 0.022f, 0.03f}, {0.5f, 0.5f, 0.5f}, {1.85f, 2.0f, 2.24f}};
    for (int m = 0; m < 3; ++m)
    {
        for (int none = 0; none < 2; ++none)
        {
            const Rgb a = absorptions[m];
            const Rgb s = none ? Rgb{0.0f, 0.0f, 0.0f} : scatterings[m];
            const float tMax = 3.0f;
            double passed[3] = {};
            double scattered[3] = {};
            const unsigned count = 1 << 16;
            for (unsigned i = 0; i < count; ++i)
            {
                const air::pt::WaterFlight f = air::pt::SampleWaterFlight(a, s, tMax, (float(i) + 0.5f) / count);
                for (int c = 0; c < 3; ++c)
                {
                    (f.scattered ? scattered : passed)[c] += double(f.weight[c]);
                }
            }
            for (int c = 0; c < 3; ++c)
            {
                const double extinction = double(a[c]) + double(s[c]);
                const double transmittance = std::exp(-extinction * tMax);
                const double scatter = extinction > 0.0 ? double(s[c]) / extinction * (1.0 - transmittance) : 0.0;
                EXPECT(Near(float(passed[c] / count), float(transmittance), 0.002f, "passed"));
                EXPECT(Near(float(scattered[c] / count), float(scatter), 0.002f, "scattered"));
            }
        }
    }
    // Without an end nothing passes absorbing water; lossless water lets all of it through.
    EXPECT(air::pt::SampleWaterFlight({0.3f, 0.05f, 0.01f}, {0.0f, 0.0f, 0.0f}, 1e30f, 0.5f).weight[2] == 0.0f);
    EXPECT(air::pt::SampleWaterFlight({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 1e30f, 0.5f).weight[0] == 1.0f);
}

// The sun seen from inside level water: its direction obeys Snell's law, and the irradiance its factor gives a level
// floor is the Fresnel transmittance of what reached the surface.
TEST(Water_RefractedSun)
{
    for (float elevation : {5.0f, 20.0f, 45.0f, 70.0f, 90.0f})
    {
        const float e = elevation * kPi / 180.0f;
        const Direction toSun = {std::cos(e) * 0.6f, std::sin(e), std::cos(e) * 0.8f};
        float factor = 0.0f;
        const Direction d = air::pt::RefractSunIntoWater(toSun, 1.33f, &factor);
        const float sinAir = std::sqrt(std::max(0.0f, 1.0f - toSun[1] * toSun[1]));
        const float sinWater = std::sqrt(std::max(0.0f, 1.0f - d[1] * d[1]));
        EXPECT(Near(sinWater * 1.33f, sinAir, 1e-4f, "Snell's law"));
        // On a level floor: factor * cos(theta_water) = T * cos(theta_air).
        const float cosAir = toSun[1];
        const float t = 1.0f - [&]
        {
            const float cosT = std::sqrt(1.0f - sinAir * sinAir / (1.33f * 1.33f));
            const float rs = (cosAir - 1.33f * cosT) / (cosAir + 1.33f * cosT);
            const float rp = (1.33f * cosAir - cosT) / (1.33f * cosAir + cosT);
            return 0.5f * (rs * rs + rp * rp);
        }();
        EXPECT(Near(factor * d[1], t * cosAir, 1e-4f, "irradiance on a level floor"));
    }
}
