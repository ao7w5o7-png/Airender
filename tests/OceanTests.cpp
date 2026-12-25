// The ocean (docs/architecture.md §8.36): the spectrum against its formulas (JONSWAP's fetch laws and shape, the
// dispersion relation, the spreading's normalisation and mean direction), the cascades' modes holding the spectrum's
// energy in its direction, the inverse FFT against a direct transform, the fields against a direct sum of their waves,
// the amplitudes the same on every platform, time folded without a jump, the surface queries following the
// displacement, and the foam growing where the crests fold. The surface: every cut restricted and closed (neighbouring
// nodes share their vertices bit for bit, made by the CPU twin of OceanVertices.hlsl), bounded however far it reaches,
// and its vertices the queries' surface anywhere in a large world (the phases reduced per tile from doubles). Shallow
// water: the shoaling against linear theory's, the waves limited by the depth, and the cuts closed over a seabed.

#include "CoastFixture.h"
#include "CoastReference.h"
#include "TestFramework.h"
#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/CoastalState.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Ocean.h"
#include "air/renderer/OceanSurface.h"
#include "air/renderer/QuadtreeCut.h"
#include "air/renderer/Scene.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/Water.h"
#include "air/renderer/shader/CoastWaves.h"
#include "air/renderer/shader/HullWave.h"
#include "air/renderer/shader/OceanFoam.h"
#include "air/renderer/shader/OceanWhitecap.h"
#include "air/renderer/shader/WakeShared.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace air;
using namespace air::hlsl;
using namespace airtest;

namespace
{

constexpr double kG = 9.81;
constexpr double kPi = 3.14159265358979323846;

double Relative(double a, double b)
{
    return std::abs(a - b) / std::max(std::abs(b), 1e-300);
}

// JONSWAP from its formula with the C library's functions (an implementation of its own).
double Jonswap(double w, double alpha, double peak, double gamma)
{
    const double sigma = w <= peak ? 0.07 : 0.09;
    const double r = std::exp(-(w - peak) * (w - peak) / (2.0 * sigma * sigma * peak * peak));
    return alpha * kG * kG / std::pow(w, 5.0) * std::exp(-1.25 * std::pow(peak / w, 4.0)) * std::pow(gamma, r);
}

// The integral of f over [lo, hi] by the midpoint rule in ln w.
template <typename F> double IntegrateLog(F f, double lo, double hi, int steps = 200000)
{
    const double a = std::log(lo);
    const double du = (std::log(hi) - a) / steps;
    double sum = 0.0;
    for (int i = 0; i < steps; ++i)
    {
        const double w = std::exp(a + (i + 0.5) * du);
        sum += f(w) * w * du;
    }
    return sum;
}

// FNV-1a over values' bytes.
template <typename T> u64 HashBits(std::span<const T> values, u64 hash = 0xcbf29ce484222325ull)
{
    const u8* bytes = reinterpret_cast<const u8*>(values.data());
    for (size_t i = 0; i < values.size_bytes(); ++i)
    {
        hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    }
    return hash;
}

i32 Signed(u32 i, u32 n)
{
    return i < n / 2 ? i32(i) : i32(i) - i32(n);
}

// A view from `eye` looking along `forward`: an error of `pixels` pixels of 1080 at a vertical field of view of 1
// radian.
gpu::ClusterTraversalConstants View(float3 eye, float3 forward, float pixels = 1.0f)
{
    gpu::ClusterTraversalConstants view{};
    view.cameraPosition = eye;
    view.viewForward = normalize(forward);
    view.errorScale = 1080.0f / (2.0f * std::tan(0.5f) * pixels);
    view.offscreenScale = 4.0f;
    view.viewCos = std::cos(1.1f);
    view.viewSin = std::sin(1.1f);
    view.zNear = 0.01f;
    return view;
}

u64 NodeKey(u32 level, u32 x, u32 z)
{
    return u64(level) | u64(x) << 8 | u64(z) << 36;
}

// Whether every grid point the cut's templates use has one position, whichever node made it (the CPU twin of
// OceanVertices.hlsl, with the geomorph `morph`): counts the vertices shared and those shared across levels; `check`
// sees every vertex.
template <typename F>
void ExpectClosed(const renderer::Ocean& ocean, const renderer::OceanSurface& surface, const renderer::QuadtreeCut& cut,
                  u32& shared, u32& mixed, F check, const gpu::OceanMorph* morph = nullptr)
{
    std::array<std::vector<u8>, gpu::kTerrainTemplates> templates;
    for (u32 m = 0; m < gpu::kTerrainTemplates; ++m)
    {
        templates[m] = renderer::TerrainTemplateTriangles(m);
    }
    std::unordered_map<u64, std::array<u32, 4>> points; // position bits, and the level that made it first
    std::vector<float3> positions(gpu::kTerrainNodeVertices);
    std::vector<float3> normals(gpu::kTerrainNodeVertices);
    for (const renderer::QuadtreeNode& n : cut.Nodes())
    {
        const gpu::OceanVertexJob job = surface.Job(n, 0, renderer::OceanSurface::Corners(cut, n));
        surface.MakeVertices(ocean, job, positions.data(), normals.data(), morph);
        bool used[gpu::kTerrainNodeVertices] = {};
        for (u8 v : templates[n.mask])
        {
            used[v] = true;
        }
        for (u32 v = 0; v < gpu::kTerrainNodeVertices; ++v)
        {
            if (!used[v])
            {
                continue;
            }
            const u64 gx = (u64(n.x) * gpu::kTerrainGrid + v % 9) << n.level;
            const u64 gz = (u64(n.z) * gpu::kTerrainGrid + v / 9) << n.level;
            std::array<u32, 4> bits{};
            std::memcpy(bits.data(), &positions[v], 12);
            bits[3] = n.level;
            const auto [it, added] = points.try_emplace(gx | gz << 32, bits);
            if (!added)
            {
                ++shared;
                EXPECT(std::memcmp(it->second.data(), bits.data(), 12) == 0);
                mixed += it->second[3] != n.level ? 1u : 0u;
            }
            check(job, v, positions[v], normals[v]);
        }
    }
}

// The wave number of angular frequency w over depth d (linear theory, w^2 = g k tanh(k d)), by Newton's method.
double WaveNumber(double w, double d)
{
    double k = std::max(w * w / kG, w / std::sqrt(kG * d));
    for (int i = 0; i < 100; ++i)
    {
        const double t = std::tanh(k * d);
        const double f = kG * k * t - w * w;
        const double df = kG * t + kG * k * d * (1.0 - t * t);
        k -= f / df;
    }
    return k;
}

} // namespace

TEST(Ocean_SpectrumFollowsItsFormulas)
{
    // Fetch-limited (100 km at 10 m/s): Hasselmann et al.'s laws for alpha and the peak.
    renderer::OceanWaves waves;
    waves.windSpeed = 10.0f;
    waves.fetch = 100e3f;
    const renderer::OceanSpectrum s(waves);
    const double alpha = 0.076 * std::pow(kG * 100e3 / 100.0, -0.22);
    const double peak = 22.0 * std::cbrt(kG * kG / (10.0 * 100e3));
    EXPECT(Relative(s.Alpha(), alpha) < 1e-9);
    EXPECT(Relative(s.PeakFrequency(), peak) < 1e-9);
    for (const double w : {0.3, 0.6, peak, 1.0, 1.7, 4.0, 12.0})
    {
        EXPECT(Relative(s.WindSea(w), Jonswap(w, alpha, peak, 3.3)) < 1e-9);
    }
    const double m0 = IntegrateLog([&](double w) { return Jonswap(w, alpha, peak, 3.3); }, 0.01, 1000.0);
    EXPECT(Relative(s.Variance(), m0) < 1e-4);
    // A fully developed sea (a fetch far beyond it): the peak at 0.855 g / U, and with gamma 1 the energy would be
    // Pierson-Moskowitz's alpha g^2 / (5 w_p^4) (the quadrature checked against the closed form).
    waves.fetch = 5000e3f;
    const renderer::OceanSpectrum full(waves);
    EXPECT(Relative(full.PeakFrequency(), 0.855 * kG / 10.0) < 1e-6);
    const double pm =
        IntegrateLog([&](double w) { return Jonswap(w, full.Alpha(), full.PeakFrequency(), 1.0); }, 0.01, 1000.0);
    EXPECT(Relative(pm, full.Alpha() * kG * kG / (5.0 * std::pow(full.PeakFrequency(), 4.0))) < 1e-4);
    const double hs = 4.0 * std::sqrt(full.Variance());
    std::fprintf(stderr, "  10 m/s: Hs %.2f m fetch-limited (100 km), %.2f m fully developed\n",
                 4.0 * std::sqrt(s.Variance()), hs);
    EXPECT(hs > 2.0 && hs < 3.2); // Beaufort 5 - 6: 2 - 3 m
    // The dispersion relation: deep water (gravity and capillarity) and finite depth.
    for (const double k : {0.01, 0.1, 1.0, 10.0, 300.0})
    {
        const double deep = std::sqrt(kG * k + 0.074 / 1025.0 * k * k * k);
        EXPECT(Relative(s.Frequency(k), deep) < 1e-12);
        const double h = 1e-6;
        EXPECT(Relative(s.FrequencySlope(k), (s.Frequency(k + h * k) - s.Frequency(k - h * k)) / (2.0 * h * k)) < 1e-6);
    }
    waves.depth = 5.0f;
    const renderer::OceanSpectrum shallow(waves);
    for (const double k : {0.01, 0.1, 1.0})
    {
        const double w = std::sqrt((kG * k + 0.074 / 1025.0 * k * k * k) * std::tanh(k * 5.0));
        EXPECT(Relative(shallow.Frequency(k), w) < 1e-12);
        const double h = 1e-6;
        EXPECT(Relative(shallow.FrequencySlope(k),
                        (shallow.Frequency(k + h * k) - shallow.Frequency(k - h * k)) / (2.0 * h * k)) < 1e-6);
    }
    // In shallow water the long waves lose energy (TMA).
    EXPECT(shallow.Variance() < s.Variance());
}

TEST(Ocean_SpreadingIntegratesToOneAboutItsHeading)
{
    renderer::OceanWaves waves;
    const renderer::OceanSpectrum s(waves);
    // Over theta: its integral 1 and its mean cosine s / (s + 1) (the cos^2s(theta / 2) family's).
    for (const double exponent : {0.0, 0.5, 2.0, 7.0, 30.0})
    {
        const int steps = 100000;
        double sum = 0.0;
        double mean = 0.0;
        for (int i = 0; i < steps; ++i)
        {
            const double theta = -kPi + (i + 0.5) * 2.0 * kPi / steps;
            const double d = s.Spreading(exponent, std::cos(theta)) * 2.0 * kPi / steps;
            sum += d;
            mean += d * std::cos(theta);
        }
        EXPECT(std::abs(sum - 1.0) < 1e-6);
        EXPECT(std::abs(mean - exponent / (exponent + 1.0)) < 1e-6);
    }
    // Hasselmann's exponent: narrowest at the peak, about 7 there.
    EXPECT(std::abs(s.WindSpread(s.PeakFrequency()) - 6.97) < 1e-9);
    EXPECT(s.WindSpread(0.5 * s.PeakFrequency()) < 1.0 && s.WindSpread(3.0 * s.PeakFrequency()) < 6.97);
}

TEST(Ocean_CrossingWindWavesConserveEachBand)
{
    renderer::OceanWaves waves;
    waves.windHeading = 53.f;
    const renderer::OceanSpectrum spectrum(waves);
    const double heading = waves.windHeading * kPi / 180.0;
    const double peak = spectrum.PeakFrequency();
    for (double ratio : {1.0, 1.6, 2.5, 5.0, 12.0})
    {
        const double k = ratio * ratio * peak * peak / kG;
        const auto at = [&](double theta)
        { return spectrum.Density(k * std::cos(heading + theta), k * std::sin(heading + theta)); };
        double integral = 0;
        const int steps = 2048;
        // Resolve the sharp upwind cusp of the very broad high-frequency
        // background. The substitution theta = pi sin(phi) packs samples
        // near both ends without evaluating the singular endpoint itself.
        for (int i = 0; i < steps; ++i)
        {
            const double phi = kPi * ((i + 0.5) / steps - 0.5);
            integral += at(kPi * std::sin(phi)) * kPi * std::cos(phi);
        }
        integral *= kPi * k / steps;
        EXPECT(Relative(integral, spectrum.WindSea(spectrum.Frequency(k)) * spectrum.FrequencySlope(k)) < 1e-5);
        const double angle = 37.0 * kPi / 180.0;
        EXPECT(Relative(at(angle), at(-angle)) < 1e-6);
        if (ratio == 1.0)
            EXPECT(at(0.0) > at(angle));
        if (ratio == 2.5 || ratio == 5.0)
            EXPECT(at(angle) > at(0.0));
    }
}

TEST(Ocean_ModesHoldTheSpectrumsEnergyInItsDirection)
{
    renderer::OceanWaves waves;
    waves.windSpeed = 10.0f;
    waves.windHeading = 30.0f;
    waves.fetch = 300e3f;
    renderer::OceanCascades cascades;
    const renderer::Ocean ocean(waves, cascades);
    // The cascades' bands cover the spectrum once: their modes' expected variance is the spectrum's integral up to
    // the grids' discretisation (the peak lies at 6 waves a tile of the longest cascade), and the drawn amplitudes'
    // variance is that within its statistical spread.
    const double integral = ocean.Spectrum().Variance();
    std::fprintf(stderr, "  variance: integral %.4f, modes %.4f (expected), %.4f (drawn) m^2\n", integral,
                 ocean.ExpectedVariance(), ocean.DrawnVariance());
    EXPECT(Relative(ocean.ExpectedVariance(), integral) < 0.08);
    for (u32 c = 1; c < cascades.count; ++c)
    {
        EXPECT(ocean.BandHigh(c - 1) == ocean.BandLow(c));
    }
    // Near the peak the energy-weighted mean direction of the modes is the wind's heading, and their mean cosine to it
    // is the spreading's s / (s + 1) averaged over the band. Each mode's drawn variance spreads as much as its
    // expected one (a + i b with a and b normal: an exponential distribution), so the drawn sum lies within a few
    // square roots of the sum of their squares.
    const renderer::OceanSpectrum& spectrum = ocean.Spectrum();
    const double peakK = spectrum.PeakFrequency() * spectrum.PeakFrequency() / kG;
    const u32 n = cascades.resolution;
    double energy = 0.0;
    double along = 0.0;
    double across = 0.0;
    double squares = 0.0;
    const double heading = 30.0 * kPi / 180.0;
    for (u32 c = 0; c < cascades.count; ++c)
    {
        const double dk = 2.0 * kPi / cascades.tiles[c];
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const double kx = Signed(x, n) * dk;
                const double kz = Signed(z, n) * dk;
                const double k = std::sqrt(kx * kx + kz * kz);
                const float4 a = ocean.Amplitudes()[c * n * n + z * n + x];
                if (a.x == 0.0f && a.y == 0.0f)
                {
                    continue;
                }
                const double e = spectrum.Density(kx, kz) * dk * dk;
                squares += e * e;
                if (k < 0.7 * peakK || k > 1.4 * peakK)
                {
                    continue;
                }
                energy += e;
                along += e * (kx * std::cos(heading) + kz * std::sin(heading)) / k;
                across += e * (-kx * std::sin(heading) + kz * std::cos(heading)) / k;
            }
        }
    }
    EXPECT(std::abs(ocean.DrawnVariance() - ocean.ExpectedVariance()) < 4.0 * std::sqrt(squares));
    double formula = 0.0;
    double weight = 0.0;
    const double w0 = std::sqrt(kG * 0.7 * peakK);
    const double w1 = std::sqrt(kG * 1.4 * peakK);
    for (int i = 0; i < 20000; ++i)
    {
        const double w = w0 + (i + 0.5) * (w1 - w0) / 20000;
        const double sw = spectrum.WindSpread(w);
        formula += spectrum.WindSea(w) * sw / (sw + 1.0);
        weight += spectrum.WindSea(w);
    }
    formula /= weight;
    std::fprintf(stderr, "  near the peak: mean cosine %.3f (formula %.3f), across %.4f\n", along / energy, formula,
                 across / energy);
    EXPECT(std::abs(along / energy - formula) < 0.03);
    EXPECT(std::abs(across / energy) < 0.01);
}

TEST(Ocean_InverseFftMatchesADirectTransform)
{
    renderer::OceanCascades cascades;
    for (const u32 n : {16u, 64u, 256u, 512u})
    {
        cascades.resolution = n;
        cascades.count = 1;
        const renderer::Ocean ocean({}, cascades);
        std::vector<float2> signal(n);
        u32 state = 12345u;
        for (float2& v : signal)
        {
            state = state * 1664525u + 1013904223u;
            v.x = float(state >> 8) / 16777216.0f - 0.5f;
            state = state * 1664525u + 1013904223u;
            v.y = float(state >> 8) / 16777216.0f - 0.5f;
        }
        std::vector<float2> fft = signal;
        ocean.InverseFft(fft.data());
        double worst = 0.0;
        for (u32 x = 0; x < n; ++x)
        {
            std::complex<double> sum = 0.0;
            for (u32 k = 0; k < n; ++k)
            {
                sum += std::complex<double>(signal[k].x, signal[k].y) * std::polar(1.0, 2.0 * kPi * k * x / n);
            }
            worst = std::max(worst, std::abs(sum - std::complex<double>(fft[x].x, fft[x].y)));
        }
        // Float rounding over log2(n) stages of sums of n terms of about 0.3.
        EXPECT(worst < 2e-6 * std::sqrt(double(n)) * std::log2(double(n)));
    }
}

TEST(Ocean_FieldsAreTheSumOfTheirWaves)
{
    renderer::OceanWaves waves;
    waves.windSpeed = 12.0f;
    waves.choppiness = 1.3f;
    renderer::OceanCascades cascades;
    cascades.count = 2;
    cascades.resolution = 32;
    cascades.tiles = {40.0f, 9.3f, 0.0f, 0.0f};
    renderer::Ocean ocean(waves, cascades);
    const double time = 1234.5678;
    ocean.Evaluate(time);
    const u32 n = cascades.resolution;
    double worst = 0.0;
    double scale = 0.0;
    for (u32 c = 0; c < cascades.count; ++c)
    {
        const double tile = cascades.tiles[c];
        const float4* displacement = ocean.Displacement(c, 0);
        const float4* derivatives = ocean.Derivatives(c, 0);
        for (u32 pz = 0; pz < n; pz += 3)
        {
            for (u32 px = 0; px < n; px += 5)
            {
                // Every field by a direct sum over the modes, in double: the height h(k, t) e^(i k x).
                double field[8] = {};
                double imaginary = 0.0;
                for (u32 z = 0; z < n; ++z)
                {
                    for (u32 x = 0; x < n; ++x)
                    {
                        const size_t i = c * n * n + size_t(z) * n + x;
                        const float4 h0 = ocean.Amplitudes()[i];
                        double cycles = ocean.Frequencies()[i] * (time / gpu::kOceanRepeat);
                        cycles -= std::floor(cycles);
                        const std::complex<double> h =
                            std::complex<double>(h0.x, h0.y) * std::polar(1.0, -2.0 * kPi * cycles) +
                            std::complex<double>(h0.z, h0.w) * std::polar(1.0, 2.0 * kPi * cycles);
                        const double kx = Signed(x, n) * 2.0 * kPi / tile;
                        const double kz = Signed(z, n) * 2.0 * kPi / tile;
                        const double k = std::sqrt(kx * kx + kz * kz);
                        const double inverse = k > 0.0 ? 1.0 / k : 0.0;
                        const std::complex<double> e =
                            h *
                            std::polar(1.0, 2.0 * kPi * (double(Signed(x, n)) * px + double(Signed(z, n)) * pz) / n);
                        const std::complex<double> i1(0.0, 1.0);
                        const double lambda = waves.choppiness;
                        const std::complex<double> terms[8] = {i1 * lambda * kx * inverse * e,
                                                               e,
                                                               i1 * lambda * kz * inverse * e,
                                                               -lambda * kx * kz * inverse * e,
                                                               i1 * kx * e,
                                                               i1 * kz * e,
                                                               -lambda * kx * kx * inverse * e,
                                                               -lambda * kz * kz * inverse * e};
                        for (int f = 0; f < 8; ++f)
                        {
                            field[f] += terms[f].real();
                        }
                        imaginary += e.imag();
                    }
                }
                const float4 d = displacement[size_t(pz) * n + px];
                const float4 g = derivatives[size_t(pz) * n + px];
                const float got[8] = {d.x, d.y, d.z, d.w, g.x, g.y, g.z, g.w};
                for (int f = 0; f < 8; ++f)
                {
                    worst = std::max(worst, std::abs(double(got[f]) - field[f]));
                    scale = std::max(scale, std::abs(field[f]));
                }
                EXPECT(std::abs(imaginary) < 1e-9); // the modes come in conjugate pairs: a real surface
            }
        }
    }
    std::fprintf(stderr, "  largest field %.3f, worst error %.2e\n", scale, worst);
    EXPECT(scale > 0.1 && worst < 2e-5 * scale);
}

TEST(Ocean_AmplitudesAreTheSameEverywhere)
{
    // The amplitudes of a seed, hashed: the same bits on every compiler and platform (PortableMath.h), and the same
    // modes at another resolution where both grids hold them.
    renderer::OceanWaves waves;
    waves.windSpeed = 9.0f;
    waves.swell = {.height = 1.2f, .period = 11.0f, .heading = 80.0f};
    renderer::OceanCascades cascades;
    cascades.resolution = 64;
    const renderer::Ocean ocean(waves, cascades);
    const u64 amplitudes = HashBits(std::span(ocean.Amplitudes()));
    const u64 frequencies = HashBits(std::span(ocean.Frequencies()));
    std::fprintf(stderr, "  amplitudes %016llx, frequencies %016llx\n", static_cast<unsigned long long>(amplitudes),
                 static_cast<unsigned long long>(frequencies));
    // The two oblique components redistribute the amplitudes, leaving dispersion unchanged.
    EXPECT(amplitudes == 0xc5e3edc7669dd131ull);
    EXPECT(frequencies == 0x5ed17192f1e0bf64ull);
    cascades.resolution = 128;
    const renderer::Ocean finer(waves, cascades);
    u32 compared = 0;
    for (u32 c = 0; c < cascades.count; ++c)
    {
        for (const i32 sz : {-31, -7, 0, 3, 30})
        {
            for (const i32 sx : {-29, -1, 2, 17, 31})
            {
                const float4 a = ocean.Amplitudes()[c * 64 * 64 + u32((sz + 64) % 64) * 64 + u32((sx + 64) % 64)];
                const float4 b =
                    finer.Amplitudes()[c * 128 * 128 + u32((sz + 128) % 128) * 128 + u32((sx + 128) % 128)];
                EXPECT(SameBits(a, b));
                compared += a.x != 0.0f ? 1u : 0u;
            }
        }
    }
    EXPECT(compared > 50);
}

TEST(Ocean_InterpolatedBedMeetsTheStrand)
{
    renderer::TerrainCoast coast;
    coast.enabled = true;
    // A cell straddling the beach. Interpolation of the coarse offshore samples
    // can still give considerable depth at zero signed distance.
    const renderer::CoastPlace dry{.distance = -8.f};
    const renderer::CoastPlace wet{.distance = 8.f, .sand = 0.54f, .rock = 2.8f};
    for (float rise : {4.f, 12.f, 24.f})
    {
        auto bed = [&](float x)
        {
            auto point = renderer::CoastMix(dry, wet, 0.5f + x / 16.f);
            point.platform = 10.f;
            return renderer::CoastHeight(coast, point, coast.seaLevel + rise);
        };
        EXPECT(std::abs(bed(-0.01f) - bed(0.01f)) < 0.002f);
        EXPECT(std::abs(bed(-0.25f) + bed(0.25f) - 2.f * bed(0.f)) < 0.004f);
        EXPECT(bed(1.f) < bed(0.f) && bed(0.f) < bed(-1.f));
    }
}

// The island's coast on the procedural world (TerrainCoast, docs/architecture.md §8.36) makes the same bits on every
// platform (doubles, PortableMath.h), as the world does (Terrain_ProceduralWorldIsTheSameEverywhere): a hash of the
// heights of a window across coast's beach, from the land down to the seabed. A change shows as a new hash: check it,
// then take it.
TEST(Ocean_CoastWorldIsTheSameEverywhere)
{
    renderer::ProceduralTerrain world;
    world.coast.enabled = true;
    world.windowX = 3584; // 512 m to the south-west of the world's centre: coast's beach and the sea off it
    world.windowZ = 3584;
    world.windowQuads = 512;
    world.textureSize = 0;
    const std::shared_ptr<const renderer::Terrain> terrain = renderer::MakeProceduralTerrain(world);
    const std::span<const u16> heights = terrain->Heights();
    const renderer::Terrain::Desc& d = terrain->GetDesc();
    const auto below = std::count_if(
        heights.begin(), heights.end(), [&](u16 h)
        { return d.heightBase + gpu::TerrainHeightValue(h, d.heightFocus) * d.heightStep < world.coast.seaLevel; });
    EXPECT(below > 1000 && heights.size() - size_t(below) > 1000); // land and sea
    const u64 hash = HashBits(heights);
    std::fprintf(stderr, "  coast world: %zu of %zu heights under the sea, hash %016llx\n", size_t(below),
                 heights.size(), static_cast<unsigned long long>(hash));
    EXPECT(hash == 0x2ced8fca46b930efull);
    EXPECT(d.heightFocus != 0u);
    // The island uses the same encoding even when a window contains very different elevations.
    // Ensure that the samples around mean sea level actually use the finer steps.
    size_t fine = 0;
    for (u16 code : heights)
    {
        const float v = gpu::TerrainHeightValue(code, d.heightFocus);
        if (std::abs(d.heightBase + v * d.heightStep - world.coast.seaLevel) < 0.125f && std::floor(v) != v)
            ++fine;
    }
    EXPECT(fine > 100);
    world.windowX += 192;
    world.windowZ += 320;
    world.windowQuads = 64;
    const auto patch = renderer::MakeProceduralTerrain(world);
    EXPECT(patch->GetDesc().heightFocus == d.heightFocus);
    for (u32 z = 0; z < patch->Samples(); ++z)
        for (u32 x = 0; x < patch->Samples(); ++x)
            EXPECT(patch->SampleHeight(x, z) == terrain->SampleHeight(x + 192, z + 320));
}

TEST(Ocean_TimeFoldsWithoutAJump)
{
    // The frequencies are multiples of 2 pi / kOceanRepeat: the waves at t and t + kOceanRepeat are the same, and the
    // phase stays as precise after days as at the start.
    renderer::OceanCascades cascades;
    cascades.resolution = 32;
    renderer::Ocean ocean({}, cascades);
    ocean.Evaluate(17.25);
    const std::vector<float4> first(ocean.Displacement(0, 0), ocean.Displacement(0, 0) + 32 * 32);
    ocean.Evaluate(17.25 + 3.0 * double(gpu::kOceanRepeat));
    EXPECT(std::memcmp(first.data(), ocean.Displacement(0, 0), first.size() * sizeof(float4)) == 0);
    for (const double t : {0.0, 0.016, 1000.0, 86400.0 * 3.0 + 0.5})
    {
        float high = 0.0f;
        float low = 0.0f;
        renderer::Ocean::TimeParts(t, high, low);
        double fraction = t / gpu::kOceanRepeat;
        fraction -= std::floor(fraction);
        EXPECT(std::abs(double(high) + double(low) - fraction) < 1e-9);
        EXPECT(high * 256.0f == std::floor(high * 256.0f));
        // The fastest mode of a 512 grid on a 3.71 m tile: about 35 000 turns of the repeat.
        const float frequency = 34999.0f;
        double exact = double(frequency) * fraction;
        exact -= std::floor(exact);
        const double got = gpu::OceanCycles(frequency, high, low);
        EXPECT(std::min(std::abs(got - exact), 1.0 - std::abs(got - exact)) < 3e-5);
    }
}

TEST(Ocean_QueriesFollowTheSurface)
{
    renderer::OceanWaves waves;
    waves.windSpeed = 11.0f;
    waves.choppiness = 1.0f;
    renderer::OceanCascades cascades;
    cascades.resolution = 64;
    renderer::Ocean ocean(waves, cascades);
    ocean.Evaluate(42.0);
    // Near the world's origin and far from it (the tiles' phases from the doubles), the height is that of the point
    // whose displacement carries it over (x, z), and the normal is the summed fields' there.
    u32 checked = 0;
    for (const double base : {0.0, 1.0e6, -3.7e7})
    {
        for (int i = 0; i < 16; ++i)
        {
            const double x = base + 13.7 * i;
            const double z = base * 0.5 - 7.3 * i;
            const float height = ocean.HeightAt(x, z);
            // The point the queries found rests where its displacement carries it to (x, z), at that height.
            double px = x;
            double pz = z;
            for (int k = 0; k < 8; ++k)
            {
                const float3 d = ocean.DisplacementAt(px, pz);
                px = x - d.x;
                pz = z - d.z;
            }
            const float3 d = ocean.DisplacementAt(px, pz);
            EXPECT(std::abs(px + d.x - x) < 1e-3 && std::abs(pz + d.z - z) < 1e-3);
            EXPECT(height == d.y);
            const float3 n = ocean.NormalAt(x, z);
            float hx = 0.0f;
            float hz = 0.0f;
            float jxx = 0.0f;
            float jzz = 0.0f;
            float jxz = 0.0f;
            ocean.DerivativesAt(px, pz, hx, hz, jxx, jzz, jxz);
            const float3 expected = normalize(gpu::OceanNormal(hx, hz, jxx, jzz, jxz));
            EXPECT(length(n - expected) < 1e-4f);
            EXPECT(n.y > 0.3f && std::abs(length(n) - 1.0f) < 1e-5f);
            ++checked;
        }
    }
    EXPECT(checked == 48);
}

TEST(Ocean_ExposedShelfDrainsBetweenSets)
{
    const auto wash = [](float depth, float ratio, float exposure, float phase, float lace = 0.0f)
    { return gpu::OceanShoreWash(depth, ratio, exposure, 0.8f, phase, 0.3f, lace); };
    const auto lip = wash(2, 1.6f, 1, 0);
    const auto trough = wash(2, 1.6f, 1, 4.4f);
    EXPECT(lip.x > .90f && trough.x < .32f && trough.y > trough.x);
    EXPECT(wash(0, 5, 1, 4.4f).x > trough.x);
    EXPECT(wash(1, 2, 0, 0) == hlsl::float2(0));
    EXPECT(wash(9, .3f, 1, 0) == hlsl::float2(0));
    EXPECT(wash(2, 1, 1, 0, -1).x < lip.x);
    for (int i = 0; i < 100; ++i)
        for (float hole : {-1.5f, 0.0f, 1.5f})
        {
            const auto foam = wash(.1f * i, 1.5f, 1, .3f * i, hole);
            EXPECT(foam.x >= 0 && foam.x <= 1 && foam.y >= 0 && foam.y <= 1);
            const auto wrapped = wash(.1f * i, 1.5f, 1, .3f * i + 6.2831853f, hole);
            EXPECT(std::abs(foam.x - wrapped.x) < 5e-6f && std::abs(foam.y - wrapped.y) < 5e-6f);
        }
}

TEST(Ocean_SurfFilmTracksTheMovingWaterColumn)
{
    const auto film = [](float column, float crest, float jacobian)
    { return gpu::OceanSurfFilm(column, 1.5f, 1.f, crest, jacobian, 0.5f); };
    const auto lip = film(0.6f, 1.f, 0.7f);
    const auto spreading = film(0.6f, 1.f, 1.2f);
    const auto trough = film(0.6f, 0.f, 0.7f);
    EXPECT(lip.x > spreading.x && lip.y > spreading.y && spreading.x > trough.x);
    EXPECT(trough.x < 0.05f && trough.y == 0.f);
    const auto rim = film(0.03f, 0.5f, 1.f);
    EXPECT(rim.x > spreading.x && rim.y < spreading.y);
    EXPECT(film(-0.1f, 1.f, 0.3f) == float2(0.f));
    // The displaced hit just touches the sand. Keep the surface rim without inventing a submerged plume.
    const float2 slope(0.125f, -0.25f);
    const float contact = gpu::OceanVisibleColumn(0.125f, -0.0625f, slope, float2(0.5f, 0.5f));
    EXPECT(contact == 0.f);
    EXPECT(gpu::OceanVisibleColumn(0.125f, -0.0625f, slope, float2(0.5f, -0.5f)) == 0.25f);
    EXPECT(gpu::OceanVisibleColumn(0.f, -0.01f, slope, float2(0.f)) == 0.f);
    const float2 edge = film(contact, 0.5f, 1.f);
    const float2 thin = film(0.001f, 0.5f, 1.f);
    EXPECT(edge.x >= thin.x && thin.x > rim.x && edge.y == 0.f && thin.y > 0.f);
    // Backwash has no crest. Even at a hole in the pattern, the exposed foam collects at the edge.
    const float2 backwash = gpu::OceanSurfFilm(0.01f, 1.5f, 1.f, 0.f, 1.f, 0.f);
    EXPECT(backwash.x > 0.9f && backwash.y == 0.f);
    EXPECT(gpu::OceanSurfFilm(0.23f, 1.5f, 1.f, 0.f, 1.f, 0.f).x < 0.05f);
    EXPECT(gpu::OceanSurfFilm(contact, 0.f, 1.f, 1.f, 0.f, 1.f) == float2(0.f));
    EXPECT(gpu::OceanSurfFilm(contact, 1.5f, 0.f, 1.f, 0.f, 1.f) == float2(0.f));
    EXPECT(gpu::OceanSurfFilm(0.1f, 0.3f, 1.f, 1.f, 0.f, 1.f) == float2(0.f));
    EXPECT(gpu::OceanSurfFilm(0.1f, 1.5f, 0.f, 1.f, 0.f, 1.f) == float2(0.f));
    for (float depth : {0.001f, 0.05f, 0.2f, 2.f})
        for (float jacobian : {-0.5f, 0.f, 0.8f, 1.1f})
            for (float crest : {0.f, 0.5f, 1.f})
            {
                const auto f = gpu::OceanSurfFilm(depth, 40.f, 1.f, crest, jacobian, 1.f);
                EXPECT(f.x >= 0.f && f.x <= 1.f && f.y >= 0.f && f.y <= 1.f);
            }
}

TEST(Ocean_WakeDrainsToClearWater)
{
    // No surface mass term survives as a coloured plume once the air vents.
    EXPECT(gpu::OceanWakePlume(0.f, .75f) == 0.f);
    EXPECT(gpu::OceanPlumePath(0.f, 0.f) == 3.2f && gpu::OceanPlumePath(0.f, .6f) == 3.2f);
    const float fresh = gpu::OceanWakePlume(1.f, 0.f);
    const float old = gpu::OceanWakePlume(.12f, 0.f);
    EXPECT(fresh > .36f && fresh < .5f && old < .015f);
    const float shallow = gpu::OceanPlumePath(fresh, fresh);
    EXPECT(shallow > 0.f && shallow < gpu::OceanPlumePath(old, old));
    EXPECT(gpu::OceanPlumePath(fresh, .8f) > shallow);
    const auto water = renderer::MakeWaterMedium(renderer::WaterKind::Sea).absorption;
    auto film = gpu::OceanMixFilm(0.f, 0.f, 0.f, 0.f, fresh);
    const auto deep = gpu::OceanFilmColor(film, water);
    film.path = shallow;
    const auto near = gpu::OceanFilmColor(film, water);
    EXPECT(near.x > deep.x && near.z - near.x < deep.z - deep.x);
}

TEST(Ocean_FilmWhiteAndSubmergedFractions)
{
    using renderer::MakeWaterMedium;
    using renderer::WaterKind;
    const auto sea = MakeWaterMedium(WaterKind::Sea).absorption;
    const auto still = gpu::OceanMixFilm(0.3f, 0.24f, 0.0f, 0.88f, 0.0f);
    EXPECT(still.coverage == 0.3f && still.albedo == gpu::OceanFoamAlbedo(0.24f) && still.submerged == 0.0f);
    const auto foam = gpu::OceanFilmColor(gpu::OceanMixFilm(0, 0, 1, 1, 1), sea);
    EXPECT(foam.x == foam.y && foam.y == foam.z && std::abs(foam.x - 0.55f) < 1e-6f);

    // Bubbles below the interface only return light through the open area. The
    // same entrained air should look bluer offshore and greener in coastal water.
    const auto plume = gpu::OceanMixFilm(0, 0, 0, 0, 0.5f);
    const auto open = gpu::OceanFilmColor(plume, sea);
    const auto clear = gpu::OceanFilmColor(plume, MakeWaterMedium(WaterKind::Clear).absorption);
    const auto coastal = gpu::OceanFilmColor(plume, MakeWaterMedium(WaterKind::Coastal).absorption);
    const auto murky = gpu::OceanFilmColor(plume, MakeWaterMedium(WaterKind::Murky).absorption);
    EXPECT(plume.coverage == 0.5f && plume.submerged == 1.0f);
    EXPECT(open.z > open.y && open.y > open.x && clear.z > open.z);
    EXPECT(coastal.y > coastal.z && coastal.z > coastal.x && murky.z < coastal.z);

    const float fractions[] = {0, 0.01f, 0.2f, 0.5f, 0.85f, 1};
    for (const float wind : fractions)
        for (const float wake : fractions)
        {
            float last = 0;
            for (const float bubbles : fractions)
            {
                const auto film = gpu::OceanMixFilm(wind, 0.3f, wake, 0.6f, bubbles);
                const float gap = (1 - wind) * (1 - wake);
                EXPECT(std::abs(film.coverage + gap * (1 - bubbles) - 1) < 1e-6f);
                EXPECT(std::abs(film.submerged * film.coverage - gap * bubbles) < 1e-6f);
                EXPECT(film.coverage >= last && film.coverage <= 1);
                const auto color = gpu::OceanFilmColor(film, sea);
                for (const float channel : {color.x, color.y, color.z})
                    EXPECT(channel >= 0 && channel <= 0.550001f);
                last = film.coverage;
            }
        }
}

TEST(Ocean_FoamGrowsWhereCrestsFold)
{
    const auto residual = [](float film, float area, float decay)
    { return gpu::OceanWhitecap(film, area, decay, 0.7f, 12.f, 1.f / 60.f); };
    EXPECT(residual(0.2f, 1.3f, 0.9f) < residual(0.2f, 1.f, 0.9f));
    EXPECT(residual(0.8f, 1.3f, 0.9f) == residual(0.8f, 1.f, 0.9f));
    EXPECT(residual(0.2f, 1.3f, 1.f) == 0.2f);
    renderer::OceanWaves waves;
    waves.windSpeed = 16.0f;
    renderer::OceanCascades cascades;
    cascades.resolution = 64;
    renderer::Ocean ocean(waves, cascades);
    // The last cascade's waves (shorter than 0.62 m) break without air: no foam.
    for (u32 c = 0; c < cascades.count; ++c)
    {
        EXPECT(c + 1 < cascades.count ? ocean.FoamThreshold(c) > 0.0f && ocean.FoamThreshold(c) < 1.0f
                                      : ocean.FoamThreshold(c) == renderer::Ocean::kNoFoam);
    }
    // Calmer: rarer folds are needed (less of the sea breaks): the threshold lies more of the cascade's spreads of the
    // Jacobian below 1, whatever that spread.
    waves.windSpeed = 7.0f;
    const renderer::Ocean calm(waves, cascades);
    for (u32 c = 0; c + 1 < cascades.count; ++c)
    {
        EXPECT((1.0f - calm.FoamThreshold(c)) * calm.FoamGain(c) > (1.0f - ocean.FoamThreshold(c)) * ocean.FoamGain(c));
    }
    const float dt = 1.0f / 60.0f;
    const float decay = renderer::Ocean::FoamDecay(dt, 3.0f);
    for (int frame = 0; frame < 120; ++frame)
    {
        ocean.Evaluate(frame * double(dt));
        ocean.StepFoam(dt, decay, 8.0f);
    }
    // Some foam, where the Jacobian is low; none where it never fell below the threshold; the mips the texels' means.
    const u32 n = cascades.resolution;
    u32 foamy = 0;
    float most = 0.0f;
    for (u32 c = 0; c < cascades.count; ++c)
    {
        const float4* shading = ocean.Shading(c, 0);
        for (u32 i = 0; i < n * n; ++i)
        {
            foamy += shading[i].w > 0.05f ? 1u : 0u;
            most = std::max(most, shading[i].w);
            EXPECT(shading[i].w >= 0.0f && shading[i].w <= 1.0f);
        }
        const float4* mip = ocean.Shading(c, 1);
        const float4 mean = (shading[0] + shading[1] + shading[n] + shading[n + 1]) * 0.25f;
        EXPECT(std::abs(mip[0].w - mean.w) < 1e-3f);
    }
    std::fprintf(stderr, "  %u foamy texels of %u, the most %.2f\n", foamy, n * n * cascades.count, most);
    EXPECT(foamy > 0 && foamy < n * n * cascades.count / 2);
    EXPECT(std::abs(decay - std::exp(-dt / 3.0f)) < 1e-6f);
}

// Whitecaps: once the foam has settled, the share of the sea it whitens (foam over a half, the cascades' shares summed)
// is the whitecap coverage observed at that wind (Monahan and O'Muircheartaigh 1980: 3.84e-6 U10^3.41), within a
// factor of two, with the default settings.
TEST(Ocean_WhitecapsCoverTheShareTheWindBreaks)
{
    const renderer::OceanSettings settings;
    for (const float wind : {7.0f, 9.0f, 10.5f, 12.0f})
    {
        renderer::OceanWaves waves;
        waves.windSpeed = wind;
        renderer::OceanCascades cascades;
        cascades.resolution = 64;
        renderer::Ocean ocean(waves, cascades);
        const u32 n = cascades.resolution;
        const float dt = 1.0f / 30.0f;
        const float decay = renderer::Ocean::FoamDecay(dt, settings.foamLifetime);
        double white = 0.0;
        u32 samples = 0;
        for (int frame = 0; frame < 300; ++frame)
        {
            ocean.Evaluate(frame * double(dt));
            ocean.StepFoam(dt, decay, settings.foamRate);
            if (frame >= 150 && frame % 5 == 0)
            {
                for (u32 c = 0; c < cascades.count; ++c)
                {
                    const float4* shading = ocean.Shading(c, 0);
                    for (u32 i = 0; i < n * n; ++i)
                    {
                        white += shading[i].w > 0.5f ? 1.0 / (n * n) : 0.0;
                    }
                }
                ++samples;
            }
        }
        const double coverage = white / samples;
        const double observed = 3.84e-6 * std::pow(double(wind), 3.41);
        std::fprintf(stderr, "  wind %.1f m/s: whitecaps over %.2f%% of the sea, %.2f times the observed %.2f%%\n",
                     wind, 100.0 * coverage, coverage / observed, 100.0 * observed);
        EXPECT(coverage > 0.5 * observed && coverage < 2.0 * observed);
    }
}

TEST(Ocean_SurfaceCutsAreRestrictedAndWatertight)
{
    renderer::OceanWaves waves;
    waves.windSpeed = 14.0f;
    renderer::OceanCascades cascades;
    cascades.resolution = 64;
    renderer::Ocean ocean(waves, cascades);
    ocean.Evaluate(37.25);
    renderer::OceanSurface surface(ocean, 0.25f, 3.0f);
    surface.SetAnchor(4096.0 * 3, -4096.0 * 7);
    EXPECT(surface.FlatLevel() > 4 && surface.FlatLevel() < renderer::OceanSurface::kLevels);
    for (u32 l = 1; l <= renderer::OceanSurface::kLevels; ++l)
    {
        EXPECT(surface.NodeError(l, 0, 0) >= surface.NodeError(l - 1, 0, 0)); // monotone up the tree
    }
    EXPECT(surface.NodeError(0, 0, 0) == 0.0f);
    struct Eye
    {
        float3 at;
        float3 forward;
        float pixels;
    };
    // At the waterline, from a cliff, and a vista from high above.
    const Eye eyes[] = {{float3(10.0f, 4.7f, 3.0f), float3(1.0f, -0.05f, 0.3f), 1.0f},
                        {float3(-300.0f, 120.0f, 50.0f), float3(0.5f, -0.3f, 1.0f), 1.0f},
                        {float3(0.0f, 1500.0f, 0.0f), float3(1.0f, -0.2f, 0.0f), 2.0f}};
    renderer::QuadtreeCut cut;
    u32 mixed = 0;
    for (const Eye& eye : eyes)
    {
        cut.Select(surface, View(eye.at, eye.forward, eye.pixels),
                   [](const renderer::QuadtreeNode&, bool) { return true; });
        const std::vector<renderer::QuadtreeNode>& nodes = cut.Nodes();
        std::unordered_map<u64, size_t> index;
        double area = 0.0;
        u32 finest = renderer::OceanSurface::kLevels;
        for (size_t k = 0; k < nodes.size(); ++k)
        {
            const renderer::QuadtreeNode& n = nodes[k];
            index[NodeKey(n.level, n.x, n.z)] = k;
            const double side = double(surface.NodeSide(n.level));
            area += side * side;
            finest = std::min(finest, n.level);
        }
        // The nodes tile the whole quadtree (exactly: sums of powers of two), down to its finest level at the camera.
        const double root = double(surface.NodeSide(renderer::OceanSurface::kLevels));
        EXPECT(area == root * root);
        EXPECT(finest == 0 || eye.at.y > 10.0f);
        std::array<u32, renderer::OceanSurface::kLevels + 1> levels{};
        for (const renderer::QuadtreeNode& n : nodes)
        {
            ++levels[n.level];
        }
        // Past the waves' reach the restriction alone grows the cut: a ring of nodes a level.
        for (u32 l = surface.FlatLevel() + 1; l <= renderer::OceanSurface::kLevels; ++l)
        {
            EXPECT(levels[l] <= 40);
        }
        EXPECT(nodes.size() < 6000);
        // Restricted: across every side a node of the same level, or one coarser (the side stitched), or two finer.
        for (const renderer::QuadtreeNode& n : nodes)
        {
            const u32 side = 1u << (renderer::OceanSurface::kLevels - n.level);
            const int dx[4] = {-1, 1, 0, 0};
            const int dz[4] = {0, 0, -1, 1};
            for (u32 s = 0; s < 4; ++s)
            {
                const i64 x = i64(n.x) + dx[s];
                const i64 z = i64(n.z) + dz[s];
                if (x < 0 || z < 0 || x >= i64(side) || z >= i64(side))
                {
                    EXPECT(((n.mask >> s) & 1u) == 0u);
                    continue;
                }
                u32 up = 0;
                while (up < 3 && !index.contains(NodeKey(n.level + up, u32(x) >> up, u32(z) >> up)))
                {
                    ++up;
                }
                if (up == 3)
                {
                    // Finer: the two children along the side are in the cut.
                    EXPECT(n.level > 0);
                    for (u32 c = 0; c < 2; ++c)
                    {
                        const u32 cx = s < 2 ? u32(x) * 2 + (s == 0 ? 1u : 0u) : u32(x) * 2 + c;
                        const u32 cz = s < 2 ? u32(z) * 2 + c : u32(z) * 2 + (s == 2 ? 1u : 0u);
                        EXPECT(index.contains(NodeKey(n.level - 1, cx, cz)));
                    }
                    EXPECT(((n.mask >> s) & 1u) == 0u);
                    continue;
                }
                EXPECT(up <= 1);
                EXPECT(((n.mask >> s) & 1u) == (up == 1 ? 1u : 0u));
            }
        }
        // Closed: every grid point the nodes' templates use has one position, whichever node made it, with the levels'
        // geomorph and without.
        u32 shared = 0;
        const gpu::OceanMorph morph = surface.Morph(eye.at, View(eye.at, eye.forward, eye.pixels).errorScale);
        for (const gpu::OceanMorph* m : {static_cast<const gpu::OceanMorph*>(nullptr), &morph})
        {
            ExpectClosed(
                ocean, surface, cut, shared, mixed,
                [&](const gpu::OceanVertexJob&, u32, float3 p, float3 n)
                {
                    EXPECT(std::isfinite(p.y) && std::abs(p.y - 3.0f) < 3.0f * surface.Reach());
                    EXPECT(n.y > 0.0f);
                },
                m);
        }
        EXPECT(shared > nodes.size());
        std::fprintf(stderr, "  %zu nodes, %u shared vertices, finest level %u\n", nodes.size(), shared, finest);
    }
    EXPECT(mixed > 0); // the cuts shared vertices across levels
}

// A camera gliding over the sea sees no jumps where the cut splits its nodes or merges them (the levels' geomorph,
// OceanSurfaceVertex): the surface at rest points ahead of it, on the cut's triangles, moves little from step to step
// with the geomorph, and as much as the levels' detail differs without it.
TEST(Ocean_CutChangesDoNotMoveTheSurface)
{
    renderer::OceanWaves waves;
    waves.windSpeed = 14.0f;
    renderer::OceanCascades cascades;
    cascades.resolution = 64;
    renderer::Ocean ocean(waves, cascades);
    ocean.Evaluate(37.25);
    renderer::OceanSurface surface(ocean, 0.25f, 0.0f);
    std::array<std::vector<u8>, gpu::kTerrainTemplates> templates;
    for (u32 m = 0; m < gpu::kTerrainTemplates; ++m)
    {
        templates[m] = renderer::TerrainTemplateTriangles(m);
    }
    // 16 x 8 rest points from 15 m ahead of the camera's last place to 240 m.
    std::vector<float2> points;
    for (u32 j = 0; j < 8; ++j)
    {
        for (u32 i = 0; i < 16; ++i)
        {
            points.push_back(float2(45.0f + 15.0f * float(i) + 0.37f * float(j), -14.0f + 4.0f * float(j)));
        }
    }
    // A node's vertex on its grid of 9 x 9.
    const auto corner = [](u32 vertex)
    {
        const u32 column = vertex % 9, row = vertex / 9;
        return float2(float(column), float(row));
    };
    // The point's place on the triangle of node n (vertices `vertices`) over it.
    const auto onTriangles = [&](const renderer::QuadtreeNode& n, const std::vector<float3>& vertices, float2 p)
    {
        const float spacing = surface.Spacing(n.level);
        const float u = (p.x - surface.NodeOrigin(n.level, n.x)) / spacing;
        const float v = (p.y - surface.NodeOrigin(n.level, n.z)) / spacing;
        const std::vector<u8>& t = templates[n.mask];
        for (size_t k = 0; k + 2 < t.size(); k += 3)
        {
            const float2 a = corner(t[k]);
            const float2 b = corner(t[k + 1]);
            const float2 c = corner(t[k + 2]);
            const float area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
            const float wb = ((u - a.x) * (c.y - a.y) - (c.x - a.x) * (v - a.y)) / area;
            const float wc = ((b.x - a.x) * (v - a.y) - (u - a.x) * (b.y - a.y)) / area;
            const float wa = 1.0f - wb - wc;
            if (wa >= -1e-5f && wb >= -1e-5f && wc >= -1e-5f)
            {
                return vertices[t[k]] * wa + vertices[t[k + 1]] * wb + vertices[t[k + 2]] * wc;
            }
        }
        EXPECT(false);
        return float3(0.0f);
    };
    renderer::QuadtreeCut cut;
    std::vector<float3> normals(gpu::kTerrainNodeVertices);
    std::vector<float3> last[2];
    std::vector<u64> lastNodes(points.size(), ~0ull);
    float worst[2] = {};
    u32 changed = 0;
    for (u32 step = 0; step <= 80; ++step)
    {
        const float3 eye(0.375f * float(step), 4.0f, 0.0f);
        const gpu::ClusterTraversalConstants view = View(eye, float3(1.0f, -0.08f, 0.0f));
        cut.Select(surface, view, [](const renderer::QuadtreeNode&, bool) { return true; });
        const gpu::OceanMorph morph = surface.Morph(eye, view.errorScale);
        std::unordered_set<u64> inCut;
        for (const renderer::QuadtreeNode& n : cut.Nodes())
        {
            inCut.insert(NodeKey(n.level, n.x, n.z));
        }
        std::unordered_map<u64, std::vector<float3>> made[2];
        std::vector<float3> now[2];
        for (size_t k = 0; k < points.size(); ++k)
        {
            // The cut's node over the point, from the root down.
            renderer::QuadtreeNode n{renderer::OceanSurface::kLevels, 0, 0, 0};
            while (!inCut.contains(NodeKey(n.level, n.x, n.z)))
            {
                EXPECT(n.level > 0);
                n.level -= 1;
                n.x = n.x * 2 + (points[k].x >= surface.NodeOrigin(n.level, n.x * 2 + 1) ? 1u : 0u);
                n.z = n.z * 2 + (points[k].y >= surface.NodeOrigin(n.level, n.z * 2 + 1) ? 1u : 0u);
            }
            const auto node = std::find_if(cut.Nodes().begin(), cut.Nodes().end(), [&](const renderer::QuadtreeNode& c)
                                           { return c.level == n.level && c.x == n.x && c.z == n.z; });
            const u64 key = NodeKey(n.level, n.x, n.z);
            changed += step > 0 && key != lastNodes[k] ? 1u : 0u;
            lastNodes[k] = key;
            for (u32 m = 0; m < 2; ++m)
            {
                auto [it, added] = made[m].try_emplace(key);
                if (added)
                {
                    it->second.resize(gpu::kTerrainNodeVertices);
                    surface.MakeVertices(ocean, surface.Job(*node, 0, renderer::OceanSurface::Corners(cut, *node)),
                                         it->second.data(), normals.data(), m == 1 ? &morph : nullptr);
                }
                now[m].push_back(onTriangles(*node, it->second, points[k]));
            }
        }
        for (u32 m = 0; m < 2 && step > 0; ++m)
        {
            for (size_t k = 0; k < points.size(); ++k)
            {
                worst[m] = std::max(worst[m], length(now[m][k] - last[m][k]));
            }
        }
        last[0] = std::move(now[0]);
        last[1] = std::move(now[1]);
    }
    std::fprintf(stderr,
                 "  %u changes of node under the points: the surface moved %.2e m at most, %.2e m without "
                 "the geomorph\n",
                 changed, worst[1], worst[0]);
    EXPECT(changed > 20);
    EXPECT(worst[0] > 0.01f);
    EXPECT(worst[1] < 0.1f * worst[0]);
}

TEST(Ocean_SurfaceCutsAreBoundedToTheHorizon)
{
    renderer::OceanWaves waves;
    waves.windSpeed = 10.0f;
    renderer::OceanCascades cascades;
    cascades.resolution = 32;
    const renderer::Ocean ocean(waves, cascades);
    renderer::OceanSurface surface(ocean, 0.25f, 0.0f);
    renderer::QuadtreeCut cut;
    // From the waterline to 3 km up: the cut stays small, reaches every horizon, and has its finest nodes near the eye.
    size_t most = 0;
    for (float height : {1.7f, 20.0f, 200.0f, 3000.0f})
    {
        // At the render height of 1080 / DLSS Quality: a pixel of 720.
        cut.Select(surface, View(float3(0.5f, height, 0.5f), float3(1.0f, -0.1f, 0.2f), 1.5f),
                   [](const renderer::QuadtreeNode&, bool) { return true; });
        float farthest = 0.0f;
        for (const renderer::QuadtreeNode& n : cut.Nodes())
        {
            farthest = std::max(farthest, std::abs(surface.NodeOrigin(n.level, n.x)));
        }
        EXPECT(farthest > 1e6f);
        EXPECT(cut.Visited() < 2 * cut.Nodes().size());
        most = std::max(most, cut.Nodes().size());
        std::fprintf(stderr, "  eye at %.1f m: %zu nodes (%u visited)\n", height, cut.Nodes().size(), cut.Visited());
    }
    EXPECT(most < 2500);
    // Calm water needs fewer nodes than a gale (its errors are smaller), and no level past its waves.
    waves.windSpeed = 4.0f;
    const renderer::Ocean calm(waves, cascades);
    const renderer::OceanSurface calmSurface(calm, 0.25f, 0.0f);
    EXPECT(calmSurface.FlatLevel() <= surface.FlatLevel());
    EXPECT(calmSurface.Reach() < surface.Reach());
}

TEST(Ocean_NearFieldUsesTheFineGrid)
{
    renderer::OceanWaves waves;
    waves.windSpeed = 7.f;
    renderer::OceanCascades cascades;
    cascades.resolution = 64;
    renderer::Ocean ocean(waves, cascades);
    ocean.Evaluate(9.5);
    renderer::OceanSurface surface(ocean);
    EXPECT(surface.Spacing(0) == renderer::OceanDesc{}.spacing);
    EXPECT(surface.Spacing(0) == 0.0625f);
    surface.SetAnchor(4096.0, -8192.0);
    const auto view = View({0.1f, 2.f, 0.2f}, {1.f, -0.25f, 0.f}, 1.5f);
    renderer::QuadtreeCut cut;
    cut.Select(surface, view, [](const renderer::QuadtreeNode&, bool) { return true; });
    const u32 centre = 1u << (renderer::OceanSurface::kLevels - 1);
    const auto pitch = [&](const renderer::OceanSurface& sea, float metres)
    {
        const u32 x = centre + u32(metres / sea.NodeSide(0));
        u32 level = renderer::OceanSurface::kLevels;
        while (level && cut.IsSplit(level, x >> level, centre >> level))
            --level;
        return sea.Spacing(level);
    };
    std::fprintf(stderr, "  ocean spacing at 2/8/100 m: %.4f/%.4f/%.4f m, %zu nodes\n", pitch(surface, 2),
                 pitch(surface, 8), pitch(surface, 100), cut.Nodes().size());
    EXPECT(pitch(surface, 2) == surface.Spacing(0));
    EXPECT(pitch(surface, 8) <= 0.125f);
    EXPECT(pitch(surface, 100) >= 0.5f);
    EXPECT(cut.Nodes().size() < renderer::OceanSettings{}.maxNodes * 7 / 8);
    const auto morph = surface.Morph(view.cameraPosition, view.errorScale);
    u32 shared = 0, mixed = 0;
    ExpectClosed(ocean, surface, cut, shared, mixed, [](const gpu::OceanVertexJob&, u32, float3, float3) {}, &morph);
    EXPECT(shared > 0 && mixed > 0);

    // A launch can make waves on a mirror-flat sea. The surface must
    // regain its single static node after the wake drains.
    waves.windSpeed = 0.f;
    renderer::Ocean still(waves, cascades);
    renderer::OceanSurface calm(still);
    EXPECT(calm.FlatLevel() == 0);
    calm.SetWakeDetail(1.f);
    EXPECT(calm.Spacing(calm.FlatLevel()) >= 1.25f);
    cut.Select(calm, view, [](const renderer::QuadtreeNode&, bool) { return true; });
    EXPECT(pitch(calm, 2) == calm.Spacing(0) && pitch(calm, 8) <= 0.125f);
    EXPECT(calm.Morph(view.cameraPosition, view.errorScale).range[0].y > 2.f);
    calm.SetWakeDetail(0.f);
    cut.Select(calm, view, [](const renderer::QuadtreeNode&, bool) { return true; });
    EXPECT(calm.FlatLevel() == 0 && cut.Nodes().size() == 1);
}

TEST(Ocean_SurfaceVerticesAreTheQueriesSurfaceAnywhere)
{
    // One cascade, read at mip 0 by the finest levels (its texels are wider than their spacing): the vertices are the
    // queries' samples, at an anchor near the world's origin and one 40 000 km away (the phases reduced per tile).
    renderer::OceanWaves waves;
    waves.windSpeed = 9.0f;
    renderer::OceanCascades cascades;
    cascades.count = 1;
    cascades.resolution = 128;
    cascades.tiles[0] = 251.0f;
    renderer::Ocean ocean(waves, cascades);
    ocean.Evaluate(12.5);
    renderer::OceanSurface surface(ocean, 0.25f, -1.5f);
    std::vector<float3> positions(gpu::kTerrainNodeVertices);
    std::vector<float3> normals(gpu::kTerrainNodeVertices);
    float worst = 0.0f;
    for (double anchor : {0.0, 4096.0 * 9765.0})
    {
        double ax = 0.0;
        double az = 0.0;
        surface.AnchorFor(anchor + 100.0, -anchor + 30.0, ax, az);
        EXPECT(std::abs(ax - anchor) < 1.0 && std::abs(az + anchor) < 1.0);
        surface.SetAnchor(ax, az);
        const u32 middle = 1u << (renderer::OceanSurface::kLevels - 1); // the node just past the anchor
        for (u32 level : {0u, 1u})
        {
            const renderer::QuadtreeNode n{level, middle >> level, (middle >> level) - 3, 0};
            const gpu::OceanVertexJob job = surface.Job(n, 0, 0);
            surface.MakeVertices(ocean, job, positions.data(), normals.data());
            for (u32 v = 0; v < gpu::kTerrainNodeVertices; ++v)
            {
                const u32 column = v % 9, row = v / 9;
                const float gx = job.originX + float(column) * surface.Spacing(level);
                const float gz = job.originZ + float(row) * surface.Spacing(level);
                const float3 d = ocean.DisplacementAt(ax + double(gx), az + double(gz));
                const float3 expected(gx + d.x, -1.5f + d.y, gz + d.z);
                worst = std::max(worst, length(positions[v] - expected));
            }
        }
    }
    std::fprintf(stderr, "  vertices from the queries' surface: %.2e m at most\n", worst);
    EXPECT(worst < 1e-4f);
    // Past the waves' reach the nodes are flat: the grid at sea level.
    const u32 flat = surface.FlatLevel();
    const renderer::QuadtreeNode far{flat, 5, 9, 0};
    surface.MakeVertices(ocean, surface.Job(far, 0, 0), positions.data(), normals.data());
    for (u32 v = 0; v < gpu::kTerrainNodeVertices; ++v)
    {
        EXPECT(positions[v].y == -1.5f && normals[v].y == 1.0f);
        EXPECT(positions[v].x == surface.NodeOrigin(flat, 5) + float(v % 9) * surface.Spacing(flat));
    }
}

// The sea is a water surface (docs/architecture.md §8.37), whose triangles wind towards the air: water's rays tell a
// ray from above the sea from one under it by that winding. Every triangle of the flat nodes does, and nearly every one
// over the waves, where only folding crests may turn one over.
TEST(Ocean_SurfaceTrianglesWindTowardsTheAir)
{
    renderer::OceanWaves waves;
    waves.windSpeed = 12.0f;
    renderer::OceanCascades cascades;
    cascades.resolution = 64;
    renderer::Ocean ocean(waves, cascades);
    ocean.Evaluate(21.0);
    renderer::OceanSurface surface(ocean, 0.25f, 0.0f);
    renderer::QuadtreeCut cut;
    cut.Select(surface, View(float3(3.0f, 6.0f, 2.0f), float3(1.0f, -0.2f, 0.4f)),
               [](const renderer::QuadtreeNode&, bool) { return true; });
    std::vector<float3> positions(gpu::kTerrainNodeVertices);
    std::vector<float3> normals(gpu::kTerrainNodeVertices);
    size_t up = 0;
    size_t total = 0;
    size_t flat = 0;
    for (const renderer::QuadtreeNode& n : cut.Nodes())
    {
        surface.MakeVertices(ocean, surface.Job(n, 0, renderer::OceanSurface::Corners(cut, n)), positions.data(),
                             normals.data());
        const std::vector<u8> triangles = renderer::TerrainTemplateTriangles(n.mask);
        for (size_t t = 0; t + 2 < triangles.size(); t += 3)
        {
            const float3 a = positions[triangles[t]];
            const float3 face = cross(positions[triangles[t + 1]] - a, positions[triangles[t + 2]] - a);
            ++total;
            up += face.y > 0.0f ? 1u : 0u;
            if (n.level >= surface.FlatLevel())
            {
                ++flat;
                EXPECT(face.y > 0.0f);
            }
        }
    }
    std::fprintf(stderr, "  %zu of %zu triangles wind towards the air (%zu flat)\n", up, total, flat);
    EXPECT(flat > 0 && total > flat);
    EXPECT(double(up) > 0.999 * double(total));
}

namespace facets
{
#include "air/renderer/shader/OceanFacets.hlsli"
#include "air/scenes/Scenes.h"
} // namespace facets

TEST(Ocean_SeaFacetsWeighTheirVisibleShare)
{
    // Gaussian slopes about a triangle (x and z, each half the variance), of which `lobe` stays in the shading's lobe:
    // the weighted facets count as the triangle's visible ones, their mean is 1 at every view, and the finest normals
    // facing away count nothing.
    std::mt19937 random(7);
    std::normal_distribution<double> gauss(0.0, 1.0);
    const float3 ng(0.0f, 1.0f, 0.0f);
    double worst = 0.0;
    bool hidden = true;
    for (const double unresolved : {0.005, 0.02, 0.05, 0.1})
    {
        for (const double lobe : {0.0, 0.5})
        {
            for (const double cosView : {0.01, 0.03, 0.1, 0.3, 0.7, 1.0})
            {
                const float3 wo(float(std::sqrt(1.0 - cosView * cosView)), float(cosView), 0.0f);
                const double spread = std::sqrt((1.0 - lobe) * unresolved / 2.0);
                double sum = 0.0;
                const int n = 100000;
                for (int i = 0; i < n; ++i)
                {
                    const double sx = gauss(random) * spread;
                    const double sz = gauss(random) * spread;
                    const double length = std::sqrt(sx * sx + 1.0 + sz * sz);
                    const float3 m(float(-sx / length), float(1.0 / length), float(-sz / length));
                    const float w = facets::OceanFacetWeight(wo, ng, m, float(unresolved), float(lobe * unresolved));
                    hidden = hidden && (lobe > 0.0 || dot(wo, m) > 0.0f || w == 0.0f);
                    sum += double(w);
                }
                const double mean = sum / n;
                worst = std::max(worst, std::abs(mean - 1.0));
                if (std::abs(mean - 1.0) > 0.02)
                {
                    std::fprintf(stderr, "  variance %.3f (lobe %.1f), view cosine %.2f: mean %.4f\n", unresolved, lobe,
                                 cosView, mean);
                }
            }
        }
    }
    std::fprintf(stderr, "  the weights' mean departs from 1 by up to %.4f\n", worst);
    EXPECT(worst < 0.02);
    EXPECT(hidden);
}

TEST(Ocean_ShelterFollowsTheBasinAcrossAnchors)
{
    renderer::OceanDesc sea;
    EXPECT(renderer::ValidateOcean(sea).empty());
    EXPECT(gpu::OceanShelter(sea.basin.Relative(0, 0), 0, 0) == 0.0f);
    EXPECT(gpu::OceanShelter(sea.basin.Relative(12, -7), -12, 7) == 0.0f);

    // Ten metres offshore along (3, 4). A premature cast of either anchor loses its fractional metres.
    sea.basin = {33554432.0f, -33554432.0f, 0.06f, 0.08f};
    EXPECT(renderer::ValidateOcean(sea).empty());
    const float4 basin = sea.basin.Relative(33554431.75, -33554431.5);
    EXPECT(basin.x == 0.25f && basin.y == -0.5f);
    const auto calm = [&](float x, float z) { return gpu::OceanShelter(basin, basin.x + x, basin.y + z); };
    EXPECT(calm(0, 0) == 1.0f);
    EXPECT(std::abs(calm(3, 4) - 0.84375f) < 1e-6f);
    EXPECT(std::abs(calm(-4 / 0.36f, 3 / 0.36f) - calm(3, 4)) < 1e-6f);
    float previous = 1.0f;
    for (int i = 1; i <= 16; ++i)
    {
        const float t = float(i) / 16;
        const float next = calm(6 * t, 8 * t);
        EXPECT(next >= 0.0f && next < previous);
        previous = next;
    }
    EXPECT(previous < 1e-6f && calm(-7, -9) == 0.0f);

    using Basin = renderer::OceanBasin;
    for (auto field : {&Basin::x, &Basin::z, &Basin::offshoreX, &Basin::offshoreZ})
    {
        auto invalid = sea;
        invalid.basin.*field = std::numeric_limits<float>::quiet_NaN();
        EXPECT(!renderer::ValidateOcean(invalid).empty());
        invalid.basin.*field = std::numeric_limits<float>::infinity();
        EXPECT(!renderer::ValidateOcean(invalid).empty());
    }
}

TEST(Ocean_ShelterDampsChopMoreThanSwell)
{
    gpu::OceanShallowConstants s{};
    s.breaking = 0.5f;
    s.cascadeOmega = {0.5f, 1.0f, 2.0f, 4.0f};
    s.cascadeSigma = {0.6f, 0.3f, 0.1f, 0.05f};
    float4 v, h, openV, openH;
    float surf, openSurf;
    gpu::OceanShallowFactors(s, 4, 2, 1, openV, openH, openSurf);
    EXPECT(gpu::OceanLocalFactors(s, 4, 0, 0, 2, 1, v, h, surf) == 0.0f);
    EXPECT(Relative(v.x, openV.x) < 1e-6 && Relative(h.w, openH.w) < 1e-6);
    EXPECT(openSurf > 0.0f && Relative(surf, openSurf) < 1e-6);
    s.shelter = {2, -3, 0, 0.125f};
    EXPECT(gpu::OceanLocalFactors(s, 4, 2, 5, 2, 1, v, h, surf) == 0.0f);
    EXPECT(Relative(v.w, openV.w) < 1e-6 && Relative(h.x, openH.x) < 1e-6);
    EXPECT(gpu::OceanLocalFactors(s, 4, 2, -3, 2, 1, v, h, surf) == 1.0f);
    EXPECT(Relative(v.x, openV.x * 0.85f) < 1e-6 && Relative(h.w, openH.w * 0.21f) < 1e-6);
    EXPECT(Relative(surf, openSurf * 0.85f) < 1e-6);
    // Shelter still acts in the absence of a depth map.
    gpu::OceanLocalFactors(s, 4, 2, -3, 0, 0, v, h, surf);
    EXPECT(1.0f > v.x && v.x > v.y && v.y > v.z && v.z > v.w && v.w > 0.0f);
    EXPECT(h.x == v.x && h.w == v.w && surf == 0.0f);
}

TEST(Ocean_LongWavesReachAndLeaveTheStrand)
{
    gpu::OceanShallowConstants s{};
    s.breaking = 0.5f;
    s.cascadeOmega = {0.6f, 1.5f, 3.f, 6.f};
    s.cascadeSigma = {0.4f, 0.15f, 0.1f, 0.04f};
    const auto gains = [&](float depth, float known = 1.f)
    {
        float4 vertical, horizontal;
        float surf;
        gpu::OceanLocalFactors(s, 4, 0.f, 0.f, depth, known, vertical, horizontal, surf);
        return std::pair{vertical, horizontal};
    };
    // Only a fully mapped point beyond the run-up can skip all wave reads, including the horizontal orbit.
    EXPECT(gains(-0.31f).first == float4(0.f) && gains(-0.31f).second == float4(0.f));
    EXPECT(gains(-0.31f, 0.5f).first.x > 0.f && gains(-0.31f, 0.5f).second.x > 0.f);
    EXPECT(gains(-0.25f).first.x > 0.f && gains(-0.25f).second.x > 0.f);
    EXPECT(gains(0.f, 0.f).first == float4(1.f));
    auto [up, side] = gains(0.f);
    EXPECT(up.x > 0.f && side.x > up.x && side.x <= 1.f);
    EXPECT(up.y == 0.f && up.z == 0.f && up.w == 0.f);
    // A single incoming wave reaches a point 5 cm above still water and uncovers it half a period later.
    float atSand = gains(-0.05f).first.x * s.cascadeSigma.x;
    EXPECT(atSand > 0.05f && atSand < up.x * s.cascadeSigma.x);
    EXPECT(gains(0.05f).first.x * -s.cascadeSigma.x < -0.05f);
    for (float seam : {-0.30f, 0.f, 1.20f})
        EXPECT(std::abs(gains(seam - 1e-5f).first.x - gains(seam + 1e-5f).first.x) < 1e-4f);
    s.shelter = {0.f, 0.f, 0.1f, 0.f};
    EXPECT(gains(-0.05f).first == float4(0.f));
    s.shelter = float4(0.f);
    s.cascadeSigma.x = 0.f;
    EXPECT(gains(0.f).first == float4(0.f));
}

TEST(Ocean_BodySamplesTheDepthPatchAcrossTheMovingShore)
{
    // A sloping, twisted patch. Depth increases towards +x and -z. At (1/4, 3/4) the bed is
    // 5/256 m above mean sea level. Distinct slopes catch swapped axes and either sign error.
    const float a = 0.f, b = 0.0625f, c = -0.0625f, d = 0.0625f;
    const float u = 0.25f, v = 0.75f;
    const float depth = gpu::OceanBilerp(a, b, c, d, u, v);
    const float2 slope = gpu::OceanDepthGradient(a, b, c, d, u, v, 2.f);
    EXPECT(depth == -0.01953125f);
    EXPECT(slope == float2(0.0546875f, -0.0234375f));
    const float2 coarse = gpu::OceanDepthGradient(a, b, c, d, u, v, 2.f * gpu::kOceanDepthRatio);
    EXPECT(coarse * gpu::kOceanDepthRatio == slope);

    const float level = 27.f;
    const float bed = level - depth;
    const float3 rising(0.f, 0.125f, 0.f);
    float3 flow = rising;
    EXPECT(!gpu::OceanBodyFlow(bed, level, level, 0.f, depth, slope, 1.f, flow));
    EXPECT(!gpu::OceanBodyFlow(bed, level, bed, 0.f, depth, slope, 1.f, flow));
    const float surface = bed + 0.125f;
    EXPECT(!gpu::OceanBodyFlow(bed, level, surface, -0.125f, depth, slope, 1.f, flow));
    flow = rising;
    EXPECT(gpu::OceanBodyFlow(surface, level, bed, 0.125f, depth, slope, 1.f, flow));
    EXPECT(flow.x < -0.2f && flow.z > 0.f && flow.y == rising.y);
    EXPECT(std::abs(flow.x * 3.f + flow.z * 7.f) < 1e-5f);
    const float3 runup = flow;
    flow = -rising;
    EXPECT(gpu::OceanBodyFlow(surface, level, surface, 0.f, depth, slope, 1.f, flow));
    EXPECT(length(flow + runup) < 1e-5f);
    flow = rising;
    EXPECT(gpu::OceanBodyFlow(bed + 0.0625f, level, surface, 0.f, depth, slope, 1.f, flow));
    EXPECT(flow.y == 0.5f * rising.y && flow.x > runup.x && flow.x < 0.f);
    flow = rising;
    EXPECT(gpu::OceanBodyFlow(bed, level, surface, 0.f, depth, slope, 1.f, flow));
    EXPECT(flow == float3(0.f));

    // At the map boundary an incomplete bed must not switch the water off.
    flow = rising;
    EXPECT(gpu::OceanBodyFlow(bed, level, level, 0.f, depth, slope, 0.5f, flow));
    EXPECT(flow == 0.5f * rising);
    flow = rising;
    EXPECT(gpu::OceanBodyFlow(bed, level, level, 0.f, depth, slope, 0.f, flow));
    EXPECT(flow == rising);
    EXPECT(gpu::OceanBodyFlow(bed, level, level, 0.f, 3.f, slope, 1.f, flow));
    EXPECT(flow == rising);
}

TEST(Ocean_ColumnFlowReversesOnTheBeachAndSlowsAtTheBed)
{
    const float2 slope(0.04f, 0.f);
    const float3 rising(0.f, 0.15f, 0.3f);
    auto flow = [&](float3 v, float h) { return gpu::OceanColumnFlow(v, 0.10f, h, slope, 1.f); };
    const float3 runup = flow(rising, 0.10f);
    const float3 draining = flow(float3(0.f, -0.15f, 0.3f), 0.10f);
    EXPECT(runup.x < -0.2f && std::abs(runup.x + draining.x) < 1e-5f);
    EXPECT(std::abs(runup.z - rising.z) < 1e-5f && std::abs(runup.y - rising.y) < 1e-5f);
    EXPECT(std::abs(flow(float3(0.f, 100.f, 0.f), 0.1f).x) <= std::sqrt(0.1f * gpu::kOceanGravity));
    const float3 submerged = flow(rising, 0.05f);
    EXPECT(std::abs(submerged.y - 0.5f * rising.y) < 1e-5f);
    EXPECT(submerged.z > 0.f && submerged.z < rising.z);
    EXPECT(flow(rising, 0.f) == float3(0.f));
    EXPECT(gpu::OceanColumnFlow(rising, 0.f, 0.f, slope, 1.f) == float3(0.f));
    EXPECT(gpu::OceanColumnFlow(rising, 0.1f, 0.1f, float2(0.f), 1.f) == rising);
    EXPECT(gpu::OceanColumnFlow(rising, 0.1f, 0.01f, slope, 0.f) == rising);
    EXPECT(gpu::OceanColumnFlow(rising, 4.f, 0.01f, slope, 1.f) == rising);
}

TEST(Ocean_ShallowWaterCalmsAndSteepensTheWaves)
{
    // The shoaling coefficient and coth(k d) against linear theory's (k d from the dispersion relation by Newton's
    // method): Fenton and McKee's explicit k d is within 2%.
    double worst = 0.0;
    float least = 2.0f;
    for (double depth : {0.05, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0})
    {
        for (double w : {0.4, 0.8, 1.6, 3.2, 6.4})
        {
            const double k = WaveNumber(w, depth);
            const double kd = k * depth;
            const double n = 0.5 * (1.0 + 2.0 * kd / std::sinh(2.0 * kd));
            const double shoaling = std::sqrt((kG / (2.0 * w)) / (n * w / k));
            float coth = 0.0f;
            const float s = gpu::OceanShoaling(float(w), float(depth), coth);
            worst = std::max({worst, Relative(s, shoaling), Relative(coth, 1.0 / std::tanh(std::min(kd, 20.0)))});
            least = std::min(least, s);
        }
    }
    EXPECT(worst < 0.02);
    EXPECT(least > 0.9f && least < 0.93f); // its least, 0.913, at k d of about 1.2

    // The factors: none without a depth map, the cascades as they are in deep water, the significant height held to
    // half the depth in the surf zone, the horizontal motion growing against the vertical in shallow water, and the sea
    // flat on land.
    renderer::OceanWaves waves;
    waves.windSpeed = 12.0f;
    renderer::OceanCascades cascades;
    cascades.resolution = 64;
    const renderer::Ocean ocean(waves, cascades);
    const renderer::OceanSurface plain(ocean, 0.25f, 0.0f);
    gpu::OceanShallowConstants shallow = plain.Shallow();
    EXPECT(shallow.depthMap == gpu::kOceanNoDepth && shallow.referenceDepth == 0.0f);
    double variance = 0.0;
    for (u32 c = 0; c < ocean.CascadeCount(); ++c)
    {
        EXPECT(ocean.CascadeSigma(c) > 0.0f && ocean.CascadeFrequency(c) > 0.0f);
        EXPECT(c == 0 || ocean.CascadeFrequency(c) > ocean.CascadeFrequency(c - 1)); // shorter waves, faster
        variance += double(ocean.CascadeSigma(c)) * ocean.CascadeSigma(c);
    }
    EXPECT(Relative(variance, ocean.DrawnVariance()) < 1e-4);
    const float hs = 4.0f * float(std::sqrt(variance));
    float4 vertical;
    float4 horizontal;
    float surf = 0.0f;
    gpu::OceanShallowFactors(shallow, ocean.CascadeCount(), 2.0f, 0.0f, vertical, horizontal, surf);
    EXPECT(vertical.x == 1.0f && vertical.w == 1.0f && horizontal.y == 1.0f && surf == 0.0f);
    gpu::OceanShallowFactors(shallow, ocean.CascadeCount(), 5000.0f, 1.0f, vertical, horizontal, surf);
    for (u32 c = 0; c < ocean.CascadeCount(); ++c)
    {
        EXPECT(std::abs(gpu::OceanComponent(vertical, c) - 1.0f) < 0.02f);
        EXPECT(std::abs(gpu::OceanComponent(horizontal, c) - 1.0f) < 0.02f);
    }
    float last = 0.0f;
    for (float depth : {0.2f, 0.5f, 1.0f, 2.0f, 4.0f})
    {
        gpu::OceanShallowFactors(shallow, ocean.CascadeCount(), depth, 1.0f, vertical, horizontal, surf);
        double held = 0.0;
        for (u32 c = 0; c < ocean.CascadeCount(); ++c)
        {
            const double sigma = double(ocean.CascadeSigma(c)) * gpu::OceanComponent(vertical, c);
            held += sigma * sigma;
            EXPECT(gpu::OceanComponent(horizontal, c) >= gpu::OceanComponent(vertical, c));
        }
        const float height = 4.0f * float(std::sqrt(held));
        EXPECT(height <= shallow.breaking * depth * 1.0001f);
        EXPECT(surf > 1.0f); // breaking: this sea's waves (hs ~3 m) are too high for these depths
        EXPECT(height > last);
        last = height;
    }
    EXPECT(hs > 2.0f);
    gpu::OceanShallowFactors(shallow, ocean.CascadeCount(), -1.0f, 1.0f, vertical, horizontal, surf);
    EXPECT(vertical.x == 0.0f && horizontal.x == 0.0f && vertical.w == 0.0f);

    // A cut at the waterline over a 2% grade (land at x < 20 m). The longest band moves the contact line.
    // Beyond its finite reach vertices must still lie flat. Waves stay low near the shore and full far out.
    renderer::Ocean evaluated(waves, cascades);
    evaluated.Evaluate(12.5);
    renderer::OceanSurface surface(evaluated, 0.25f, 0.0f);
    surface.SetAnchor(4096.0 * 2, 4096.0);
    const auto bed = [](float x) { return 0.02f * (x - 20.0f); };
    std::vector<float> level0(size_t(gpu::kOceanDepthResolution) * gpu::kOceanDepthResolution);
    std::vector<float> level1(level0.size());
    gpu::OceanShallowConstants seabed = surface.Shallow();
    seabed.depthMap = 0u;
    seabed.depthTexel = 2.0f;
    const float half0 = 0.5f * float(gpu::kOceanDepthResolution) * seabed.depthTexel;
    const float half1 = half0 * gpu::kOceanDepthRatio;
    seabed.depthOrigin = float4(-half0, -half0, -half1, -half1);
    for (u32 z = 0; z < gpu::kOceanDepthResolution; ++z)
    {
        for (u32 x = 0; x < gpu::kOceanDepthResolution; ++x)
        {
            level0[size_t(z) * gpu::kOceanDepthResolution + x] = bed(-half0 + (float(x) + 0.5f) * seabed.depthTexel);
            level1[size_t(z) * gpu::kOceanDepthResolution + x] =
                bed(-half1 + (float(x) + 0.5f) * seabed.depthTexel * gpu::kOceanDepthRatio);
        }
    }
    const float deepReach = surface.Reach();
    surface.SetDepthMap(seabed, level0.data(), level1.data());
    EXPECT(surface.Reach() > deepReach); // the culling spheres take what the shallow water raises
    renderer::QuadtreeCut cut;
    cut.Select(surface, View(float3(18.0f, 1.7f, 0.0f), float3(1.0f, -0.05f, 0.1f)),
               [](const renderer::QuadtreeNode&, bool) { return true; });
    u32 shared = 0;
    u32 mixed = 0;
    float nearShore = 0.0f;
    float farOut = 0.0f;
    float moved = 0.0f; // the most a vertex moved from its rest point
    ExpectClosed(evaluated, surface, cut, shared, mixed,
                 [&](const gpu::OceanVertexJob& job, u32 v, float3 p, float3 n)
                 {
                     const u32 column = v % 9, row = v / 9;
                     const float x = job.originX + float(column) * surface.Spacing(job.level);
                     const float z = job.originZ + float(row) * surface.Spacing(job.level);
                     EXPECT(std::isfinite(p.y) && n.y > 0.0f);
                     moved = std::max(moved, length(p - float3(x, 0.0f, z)));
                     if (bed(x) < -0.30f && std::abs(x) < half0 && std::abs(z) < half0)
                     {
                         EXPECT(p.y == 0.0f && p.x == x && p.z == z); // on land: flat, unmoved
                     }
                     if (x > 25.0f && x < 45.0f && std::abs(z) < 100.0f)
                     {
                         nearShore = std::max(nearShore, std::abs(p.y)); // 0.1 - 0.5 m deep
                     }
                     if (std::abs(z) < 100.0f && x > 2000.0f && x < 3000.0f)
                     {
                         farOut = std::max(farOut, std::abs(p.y)); // 40 - 60 m deep
                     }
                 });
    EXPECT(shared > cut.Nodes().size() && mixed > 0);
    EXPECT(nearShore > 0.0f && nearShore < 0.5f * 0.5f + 0.01f);
    EXPECT(farOut > 4.0f * nearShore);
    EXPECT(moved <= surface.Reach());
    // Through a wave train the same vertices on this grade must go from dry to wet and back. Test the intersection
    // at the displaced position against the actual plane, independently of the factors used to move the grid.
    std::array<float3, gpu::kTerrainNodeVertices> positions, normals;
    float low = 1.f, high = -1.f;
    int reversals = 0;
    bool wet = false;
    for (int step = 0; step < 41; ++step)
    {
        evaluated.Evaluate(0.5 * step);
        surface.MakeVertices(evaluated, {.originX = 18.f}, positions.data(), normals.data());
        const float column = positions[0].y + bed(positions[0].x);
        low = std::min(low, column);
        high = std::max(high, column);
        if (step > 0 && wet != (column > 0.f))
            ++reversals;
        wet = column > 0.f;
    }
    std::fprintf(stderr, "  shoreline at x=18 m: column %.3f to %.3f m, %d wet/dry transitions\n", low, high,
                 reversals);
    EXPECT(low < -0.04f && high > 0.01f && reversals >= 2);
    std::fprintf(stderr,
                 "  hs %.2f m; waves up to %.3f m near the shore, %.2f m far out; %zu nodes; vertices moved up to "
                 "%.2f m, culling margin %.2f m (deep water %.2f)\n",
                 hs, nearShore, farOut, cut.Nodes().size(), moved, surface.Reach(), deepReach);
}

namespace
{

// Whether the graph's text (FrameResult::graphText) holds pass `name`, not culled.
bool SeaHasPass(const std::string& graph, std::string_view name)
{
    size_t at = 0;
    const std::string needle = "] " + std::string(name) + " (";
    while ((at = graph.find(needle, at)) != std::string::npos)
    {
        const size_t end = graph.find('\n', at);
        if (graph.substr(at, end - at).find("CULLED") == std::string::npos)
        {
            return true;
        }
        at = end;
    }
    return false;
}

// Pass `name`'s lines in the graph's text (its reads and writes).
std::string SeaPassBlock(const std::string& graph, std::string_view name)
{
    const size_t at = graph.find("] " + std::string(name) + " (");
    if (at == std::string::npos)
    {
        return {};
    }
    const size_t end = graph.find("\n  [", at);
    return graph.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

// The open sea (the `ocean` scene), its cascades small.
renderer::SceneDesc SmallSea()
{
    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("ocean");
    desc.sea.cascades.resolution = 32;
    return desc;
}

// The terrain's validation patch with a sea over its lower half: a seabed for the depth map.
renderer::SceneDesc SeaOverThePatch()
{
    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("terrain_patch");
    const renderer::Terrain& terrain = *desc.terrain;
    const float3 middle(terrain.GetDesc().originX + 0.5f * terrain.Size(), 0.0f,
                        terrain.GetDesc().originZ + 0.5f * terrain.Size());
    renderer::OceanDesc sea;
    sea.level = terrain.HeightAt(middle.x, middle.z);
    sea.cascades.resolution = 32;
    renderer::AddSea(desc, sea);
    return desc;
}

constexpr const char* kSeaPasses[] = {"Ocean.Spectrum", "Ocean.FftRows",  "Ocean.FftColumns", "Ocean.Foam",
                                      "Ocean.Mips",     "Ocean.Vertices", "Ocean.Clas",       "Ocean.Blas"};

// Four bumpy plates, clustered meshes, on the terrain in front of the camera: the clustered meshes then build the TLAS,
// the sea's BLAS among their inputs (OceanScene::AddFramePasses hands it over).
void AddClusteredPlates(renderer::SceneDesc& desc)
{
    constexpr u32 kQuads = 16;
    std::vector<float3> positions;
    std::vector<u32> indices;
    for (u32 z = 0; z <= kQuads; ++z)
    {
        for (u32 x = 0; x <= kQuads; ++x)
        {
            positions.push_back(float3(float(x) / float(kQuads) * 2.0f - 1.0f, 0.05f * float((x * 7 + z * 13) % 5),
                                       float(z) / float(kQuads) * 2.0f - 1.0f));
        }
    }
    for (u32 z = 0; z < kQuads; ++z)
    {
        for (u32 x = 0; x < kQuads; ++x)
        {
            const u32 a = z * (kQuads + 1) + x;
            indices.insert(indices.end(), {a, a + kQuads + 1, a + 1, a + 1, a + kQuads + 1, a + kQuads + 2});
        }
    }
    desc.clusterGeometry =
        renderer::BuildClusterGeometry(1,
                                       [&](u32, std::vector<renderer::ClusterMeshPart>& parts)
                                       {
                                           parts.push_back({.positions = positions, .indices = indices});
                                           return std::string("Plate");
                                       });
    const u32 material = u32(desc.materials.size());
    desc.materials.push_back({.name = "Plate"});
    const float3 target = desc.camera.position + desc.camera.Forward() * 30.0f;
    for (u32 i = 0; i < 4; ++i)
    {
        renderer::ClusterInstance instance{.name = "Plate" + std::to_string(i), .mesh = 0, .materialBase = material};
        instance.transform[0][0] = instance.transform[1][1] = instance.transform[2][2] = 3.0f;
        const float3 at = desc.terrain->Drop(target + float3(float(i) * 8.0f - 12.0f, 0.0f, 0.0f), 0.5f);
        instance.transform[0][3] = at.x;
        instance.transform[1][3] = at.y;
        instance.transform[2][3] = at.z;
        desc.clusterInstances.push_back(instance);
    }
}

} // namespace

TEST(Ocean_WavesKeepSleepingLeavesButNotEmptyBallSlotsStepping)
{
    // Null readbacks mark every leaf asleep and every ball slot empty. In still air the moving sea
    // is the only reason to step again once those readbacks have arrived.
    for (bool leaves : {false, true})
    {
        Headless h({"raytracing"}, 64, 32);
        renderer::SceneDesc desc = SmallSea();
        desc.dynamics.wind.speed = 0.f;
        if (leaves)
        {
            const auto kinds = renderer::MakeLeafKinds(desc);
            renderer::ScatterLeaves(desc, kinds, {0.f, 1.f, 0.f}, 1.f, 8, 1);
        }
        renderer::AddBalls(desc, 8);
        h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
        h.camera = h.scene->Desc().camera;
        for (int frame = 0; frame < 12; ++frame)
        {
            const auto r = h.Frame();
            EXPECT(r.validationErrors.empty());
            if (frame == 1)
                EXPECT(SeaHasPass(r.graphText, "Dynamics.Bodies"));
            if (frame > 7)
            {
                EXPECT(h.scene->GetDynamicsStats().frame > 0);
                EXPECT(SeaHasPass(r.graphText, "Dynamics.Bodies") == leaves);
                EXPECT(SeaHasPass(r.graphText, "Particles.Bodies") == leaves);
            }
        }
        h.scene->SetTimeStep(0.f);
        EXPECT(h.Frame().validationErrors.empty());
        const auto stopped = h.Frame();
        EXPECT(stopped.validationErrors.empty());
        EXPECT(!SeaHasPass(stopped.graphText, "Dynamics.Bodies"));
        EXPECT(!SeaHasPass(stopped.graphText, "Particles.Bodies"));
    }
}

// Every pass of the sea records on the Null device without validation errors: the open sea, the sea with balls floating
// on it (the dynamics' steps read the fields the sea's passes write after them), the sea over a terrain (its depth map
// baked from the terrain's pages), and that with clustered meshes. Whoever builds the TLAS (the sea, the dynamics, the
// clustered meshes) builds it from the sea's BLAS of the frame. A sea standing still (time step 0) makes nothing again.
TEST(Ocean_ScenePassesOnNull)
{
    const char* builders[] = {"Ocean.BuildTlas", "Dynamics.BuildTlas", "Ocean.BuildTlas", "Clusters.BuildTlas"};
    for (int variant = 0; variant < 4; ++variant)
    {
        Headless h({"raytracing"}, 320, 180);
        renderer::SceneDesc desc = variant >= 2 ? SeaOverThePatch() : SmallSea();
        if (variant == 1)
        {
            renderer::AddBalls(desc, 2);
        }
        if (variant == 3)
        {
            AddClusteredPlates(desc);
        }
        const std::string name = desc.name;
        h.scene = std::make_unique<renderer::Scene>(
            *h.device, std::move(desc), renderer::ClusterSettings{.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
        h.camera = h.scene->Desc().camera;
        renderer::FrameResult r = h.Frame();
        EXPECT(r.validationErrors.empty());
        for (const char* pass : kSeaPasses)
        {
            EXPECT(SeaHasPass(r.graphText, pass));
        }
        EXPECT(h.scene->Get().clustered == (variant == 3));
        for (const char* builder : builders)
        {
            EXPECT(SeaHasPass(r.graphText, builder) == (std::string_view(builder) == builders[variant]));
        }
        EXPECT(SeaPassBlock(r.graphText, builders[variant]).find(name + ".Ocean.Blas") != std::string::npos);
        const renderer::OceanStats first = h.scene->GetOceanStats();
        EXPECT(first.built && first.simulated && first.nodes > 0 && first.madeThisFrame == first.nodes);
        EXPECT(first.seabed == (variant >= 2));
        EXPECT(SeaHasPass(r.graphText, "Ocean.Depth") == (variant >= 2));
        // The bodies float on the sea the frame before made: nothing steps in its first frame (a leaf dropped then
        // would find no water).
        EXPECT(!SeaHasPass(r.graphText, "Dynamics.Bodies"));
        // The next frames: the waves move, the waving nodes are made again, the flat ones rest.
        for (int frame = 0; frame < 3; ++frame)
        {
            r = h.Frame();
            EXPECT(r.validationErrors.empty());
            const renderer::OceanStats s = h.scene->GetOceanStats();
            EXPECT(s.simulated && s.built && s.madeThisFrame > 0 && s.madeThisFrame <= s.nodes);
            EXPECT(s.time > first.time);
            if (variant == 1)
            {
                // The bodies' step reads the last frame's fields, before this frame's passes write them.
                const std::string balls = SeaPassBlock(r.graphText, "Dynamics.Bodies");
                EXPECT(balls.find(name + ".Ocean.Displacement0") != std::string::npos);
                EXPECT(balls.find(name + ".Ocean.Displacement1") != std::string::npos);
            }
        }
        // Standing still: nothing is made again (the cut stays: the camera does not move).
        h.scene->SetTimeStep(0.0f);
        h.Frame();
        r = h.Frame();
        EXPECT(r.validationErrors.empty());
        const renderer::OceanStats still = h.scene->GetOceanStats();
        EXPECT(!still.simulated && !still.built && still.madeThisFrame == 0);
        for (const char* pass : kSeaPasses)
        {
            EXPECT(!SeaHasPass(r.graphText, pass));
        }
    }
}

// Waves whose every crossing with a ray is known, for the search the hybrid frame's rays run over the cascades'
// textures (OceanSearch.hlsli): five long-crested ones of 60 to 0.8 metres that carry the surface sideways as the sea's
// do, each averaged away as a footprint grows past it.
struct KnownWaves
{
    float scale = 1.0f; // of their height
    // NOLINTBEGIN(readability-identifier-naming)
    float3 OceanSearchDisplacement(float2 rest, float footprint) const
    {
        constexpr float kWaves[5][4] = {{60.0f, 0.6f, 0.3f, 0.0f},
                                        {25.0f, 0.3f, -0.5f, 1.0f},
                                        {9.0f, 0.12f, 0.9f, 2.0f},
                                        {3.0f, 0.04f, 0.1f, 3.0f},
                                        {0.8f, 0.01f, -1.2f, 4.0f}}; // length, amplitude, heading, phase
        float3 d(0.0f);
        for (const auto& w : kWaves)
        {
            const float k = 6.2831853f / w[0];
            const float x = std::cos(w[2]);
            const float z = std::sin(w[2]);
            const float phase = k * (x * rest.x + z * rest.y) + w[3];
            const float a = w[1] * std::exp(-0.5f * (0.3f * k * footprint) * (0.3f * k * footprint));
            d = d + float3(-a * x * std::sin(phase), a * std::cos(phase), -a * z * std::sin(phase));
        }
        return d * scale;
    }
    void OceanSearchStart(float2) {}
    using uint = air::u32;
#include "air/renderer/shader/OceanSearch.hlsli"
    // NOLINTEND(readability-identifier-naming)

    // The surface's point over (x, z) by many fixed-point steps, and how far a point lies above it.
    float2 Rest(float x, float z) const
    {
        float2 rest(x, z);
        for (int i = 0; i < 15; ++i)
        {
            const float3 d = OceanSearchDisplacement(rest, 0.0f);
            rest = float2(x - d.x, z - d.z);
        }
        return rest;
    }
    float Height(float x, float z) const { return OceanSearchDisplacement(Rest(x, z), 0.0f).y; }
    float3 Normal(float x, float z) const
    {
        constexpr float kStep = 0.01f;
        return hlsl::normalize(float3(Height(x - kStep, z) - Height(x + kStep, z), 2.0f * kStep,
                                      Height(x, z - kStep) - Height(x, z + kStep)));
    }
    // Where a ray that leaves the surface meets it again before `farthest`, in small steps; `farthest` where it does
    // not.
    float Meets(float3 o, float3 d, float side, float farthest) const
    {
        float t = 0.02f;
        while (t < farthest && (o.y + t * d.y - Height(o.x + t * d.x, o.z + t * d.z)) * side > 0.0f)
        {
            t += t < 0.6f ? 0.01f : 0.1f;
        }
        return std::min(t, farthest);
    }
};

// Rays find the waves where they are (docs/architecture.md §8.36): from the air and from the water, within what the
// footprint of their distance averages away; a ray that leaves the surface, a few centimetres off it as the triangles
// are off the fields, does not meet it where it starts, but the crest before it; one that misses the waves finds none.
// A mirror's ray, known to start in the air, that dips under the waves beside its start has met them there.
TEST(Ocean_RaysFindTheWaves)
{
    KnownWaves waves;
    constexpr float kReach = 1.3f;
    std::mt19937 random(7);
    const auto uniform = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(random); };
    const auto cast =
        [&](float3 origin, float3 direction, float farthest = 1e30f, float pixel = 0.005f, float from = 0.0f)
    { return waves.FindOceanCrossing({origin, direction, farthest, 0.0f, kReach, pixel, from, false, false, {}}); };
    int lost = 0;
    float worst = 0.0f;
    for (int i = 0; i < 2000; ++i)
    {
        // From the air down and from the water up, at 12 degrees and steeper.
        const bool below = i % 2 == 1;
        const float turn = uniform(0.0f, 6.28f);
        const float climb = uniform(0.2f, 1.0f);
        const float across = std::sqrt(1.0f - climb * climb);
        const float3 d(across * std::cos(turn), below ? climb : -climb, across * std::sin(turn));
        const float3 o(uniform(-100.0f, 100.0f), below ? uniform(-8.0f, -1.0f) : uniform(1.0f, 20.0f),
                       uniform(-100.0f, 100.0f));
        if (std::abs(o.y - waves.Height(o.x, o.z)) < 0.1f)
        {
            continue;
        }
        const auto hit = cast(o, d);
        if (!hit.found || hit.below != below)
        {
            ++lost;
            continue;
        }
        const float3 p = o + d * hit.t;
        const float off = std::abs(p.y - waves.Height(p.x, p.z));
        worst = std::max(worst, off / (0.02f + hit.t / 32.0f));
        const float3 moved = waves.OceanSearchDisplacement(hit.rest, 0.0f);
        EXPECT(std::abs(hit.rest.x + moved.x - p.x) < 0.1f + hit.t / 32.0f);
    }
    std::printf("  rays to the waves: %d of 2000 lost, off by %.2f footprints at most\n", lost, double(worst));
    EXPECT(lost == 0 && worst < 1.0f);
    int leaving = 0;
    int wrong = 0;
    int meet = 0;
    int missed = 0;
    int dips = 0;
    int through = 0;
    int differ = 0;
    for (int i = 0; i < 1000; ++i)
    {
        // Off the surface, into the air and into the water, half of them along it.
        const float side = i % 2 == 0 ? 1.0f : -1.0f;
        const float x = uniform(-100.0f, 100.0f);
        const float z = uniform(-100.0f, 100.0f);
        const float3 n = waves.Normal(x, z) * side;
        const float turn = uniform(0.0f, 6.28f);
        const float climb = i % 4 < 2 ? uniform(-0.1f, 0.1f) : uniform(0.1f, 1.0f);
        const float across = std::sqrt(1.0f - climb * climb);
        const float3 d(across * std::cos(turn), side * climb, across * std::sin(turn));
        const float3 o(x, waves.Height(x, z), z);
        const float3 start = o + n * uniform(-0.015f, 0.015f);
        if (hlsl::dot(n, d) < 0.05f)
        {
            if (hlsl::dot(n, d) < -0.05f && climb < 0.2f)
            {
                const auto dip = cast(start, d, 1e30f, 0.005f, side);
                ++dips;
                through += dip.found && dip.t < 0.5f && dip.below == (side < 0.0f) ? 0 : 1;
            }
            continue;
        }
        const auto hit = cast(start, d, 1e30f, 0.005f, i % 8 < 4 ? side : 0.0f);
        const float t = waves.Meets(o, d, side, 60.0f);
        ++leaving;
        meet += t < 60.0f ? 1 : 0;
        missed += t < 60.0f && !hit.found ? 1 : 0;
        // Another ray from the same point needs one read there, and finds the same.
        const auto again =
            waves.FindOceanCrossing({start, d, 1e30f, 0.0f, kReach, 0.005f, 0.0f, true, hit.started, hit.start});
        const auto first = cast(start, d);
        differ += again.found == first.found ? 0 : 1;
        // Stopped by nothing, or taken for one on the other side.
        wrong += hit.found && hit.t < 60.0f && (t == 60.0f || hit.below != (side < 0.0f)) ? 1 : 0;
    }
    std::printf(
        "  rays off the waves: %d, %d wrong; %d meet a wave, %d of them found none; %d differ as a second ray\n",
        leaving, wrong, meet, missed, differ);
    std::printf("  rays into the waves beside their start: %d, %d went through\n", dips, through);
    EXPECT(dips > 30 && through * 20 < dips);
    EXPECT(leaving > 300 && wrong * 100 < leaving && differ * 50 < leaving);
    EXPECT(meet > 50 && missed * 3 < meet);
    for (int i = 0; i < 200; ++i)
    {
        // A point in the water a hand's breadth or less under the surface finds it, one a little over the fields' too
        // when it is known to be in the water; which side a point is on is told to the millimetre (pixel 0).
        const float x = uniform(-100.0f, 100.0f);
        const float z = uniform(-100.0f, 100.0f);
        const float3 o(x, waves.Height(x, z), z);
        const float3 up(0.0f, 1.0f, 0.0f);
        const auto out =
            cast(o - up * uniform(-0.015f, 0.1f), hlsl::normalize(float3(0.3f, 1.0f, 0.1f)), 1e30f, 0.03f, -1.0f);
        EXPECT(out.found && out.below && out.t < 0.3f);
        EXPECT(cast(o - up * 0.005f, up, 1e30f, 0.0f).found && !cast(o + up * 0.005f, up, 1e30f, 0.0f).found);
    }
    // Above the waves' reach and along it or away, or ending before them: none.
    EXPECT(!cast(float3(0.0f, 1.5f, 0.0f), float3(1.0f, 0.0f, 0.0f)).found);
    EXPECT(!cast(float3(0.0f, 1.5f, 0.0f), float3(0.0f, 1.0f, 0.0f)).found);
    EXPECT(!cast(float3(0.0f, -9.0f, 0.0f), float3(0.0f, -1.0f, 0.0f)).found);
    EXPECT(!cast(float3(0.0f, 10.0f, 0.0f), float3(0.0f, -1.0f, 0.0f), 8.0f).found);
    // A sea without waves is a plane.
    KnownWaves calm;
    calm.scale = 0.0f;
    const auto down = calm.FindOceanCrossing({float3(1.0f, 5.0f, 2.0f),
                                              hlsl::normalize(float3(1.0f, -1.0f, 0.0f)),
                                              1e30f,
                                              0.0f,
                                              0.0f,
                                              0.005f,
                                              0.0f,
                                              false,
                                              false,
                                              {}});
    EXPECT(down.found && !down.below && std::abs(down.t - 5.0f * std::sqrt(2.0f)) < 0.01f);
    const auto flat = calm.FindOceanCrossing({float3(1.0f, -1.0f, 2.0f),
                                              hlsl::normalize(float3(1.0f, 0.1f, 0.0f)),
                                              1e30f,
                                              0.0f,
                                              0.0f,
                                              0.005f,
                                              0.0f,
                                              false,
                                              false,
                                              {}});
    EXPECT(flat.found && flat.below && std::abs(flat.t - std::sqrt(101.0f)) < 0.1f);
}

// Particles that collide meet the waves by the frame's own fields (docs/architecture.md §8.44), whether the frame's
// rays have the sea in the TLAS or not, and in their warm-up too. An analytic coast's swell is not in the fields: the
// particles' rays meet that sea in the TLAS.
TEST(Ocean_ParticlesMeetTheWavesOnNull)
{
    struct Variant
    {
        bool traced;
        bool overLand;
        bool swell;
    };
    for (const auto& [traced, overLand, swell] :
         {Variant{}, Variant{.traced = true}, Variant{.overLand = true}, Variant{.traced = true, .swell = true}})
    {
        Headless h(traced && !swell ? std::vector<std::string>{"raytracing"} : std::vector<std::string>{}, 320, 180);
        renderer::SceneDesc desc = overLand ? SeaOverThePatch() : SmallSea();
        if (swell)
        {
            desc.coast = CoastFixture();
        }
        renderer::ParticleEmitter rain;
        rain.position = desc.camera.position;
        rain.rate = 500.0f;
        rain.lifetime = 2.0f;
        rain.warmUp = 0.5f;
        rain.collide = true;
        desc.particles.emitters = {rain};
        const std::string name = desc.name;
        h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
        h.camera = h.scene->Desc().camera;
        if (swell)
        {
            h.scene->SetCoast({.time = 3.0f});
        }
        for (u32 i = 0; i < 4; ++i)
        {
            const renderer::FrameResult r = h.Frame();
            EXPECT(r.validationErrors.empty());
            EXPECT(SeaHasPass(r.graphText, "Ocean.Blas") == traced);
            const size_t byFields = airtest::CountLines(r.commands, "SetPipeline pipeline 'Particles.CollideSea'");
            const size_t byRays = airtest::CountLines(r.commands, "SetPipeline pipeline 'Particles.Collide'");
            EXPECT((byFields > 0) == !swell && (byRays > 0) == swell);
            EXPECT(i == 0 ? byFields + byRays > 1 : byFields + byRays == 1); // (the warm-up's steps)
            for (const char* field :
                 {".Ocean.Info", ".Ocean.Displacement0", ".Ocean.Displacement1", ".Ocean.Derivatives"})
            {
                EXPECT(airtest::PassReads(r.graphText, "Particles.Collide", name + field) == !swell);
            }
            EXPECT(airtest::PassReads(r.graphText, "Particles.Collide", name + ".Ocean.Depth") == overLand);
        }
    }
}

// The hybrid's own frames leave the sea out of the TLAS (slots::kSeaRays, docs/architecture.md §8.36): its waves move
// and its vertices are made as ever, no CLAS and no BLAS, and the rays get its instance, level and reach. The first
// frame builds the TLAS all the same, whoever does. raytracing.seaField=0 puts the sea's triangles back, every node's
// CLAS among them though most stood still, and accumulating frames have them as well; each change builds the TLAS anew.
TEST(Ocean_HybridFramesLeaveTheSeaOutOfTheTlasOnNull)
{
    const char* builders[] = {"Ocean.BuildTlas", "Dynamics.BuildTlas", "Ocean.BuildTlas", "Clusters.BuildTlas"};
    for (int variant = 0; variant < 4; ++variant)
    {
        Headless h({"raytracing", "tonemap"}, 320, 180);
        renderer::SceneDesc desc = variant >= 2 ? SeaOverThePatch() : SmallSea();
        if (variant == 1)
        {
            renderer::AddBalls(desc, 2);
        }
        if (variant == 3)
        {
            AddClusteredPlates(desc);
        }
        h.scene = std::make_unique<renderer::Scene>(
            *h.device, std::move(desc), renderer::ClusterSettings{.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
        h.camera = h.scene->Desc().camera;
        for (const char* name : {"accumulate=0", "spp=1", "hybrid=1"})
        {
            const std::string_view text(name);
            const size_t at = text.find('=');
            EXPECT(h.runner->SetParameter("raytracing." + std::string(text.substr(0, at)),
                                          std::string(text.substr(at + 1))));
        }
        const auto frame = [&](bool traced, bool changed)
        {
            const renderer::FrameResult r = h.Frame();
            EXPECT(r.validationErrors.empty());
            EXPECT(SeaHasPass(r.graphText, "Ocean.Vertices"));
            EXPECT(SeaHasPass(r.graphText, "Ocean.Clas") == traced);
            EXPECT(SeaHasPass(r.graphText, "Ocean.Blas") == traced);
            EXPECT(h.runner->FindFeature("raytracing")->GetStatus()["seaField"].AsBool() == !traced);
            const std::string builds = airtest::TlasBuilds(r.commands);
            if (changed)
            {
                EXPECT(SeaHasPass(r.graphText, builders[variant]));
                EXPECT(builds == "B");
            }
            else if (variant == 0)
            {
                EXPECT(builds.empty() == !traced); // nothing else moves
            }
        };
        frame(false, true);
        EXPECT(h.runner->FindFeature("raytracing")->GetStatus()["hybrid"]["ownFrame"].AsBool());
        EXPECT(h.scene->GetOceanStats().clasThisFrame == 0);
        frame(false, false);
        frame(false, false);
        EXPECT(h.runner->SetParameter("raytracing.seaField", "0"));
        frame(true, true);
        const renderer::OceanStats all = h.scene->GetOceanStats();
        EXPECT(all.built && all.clasThisFrame == all.nodes);
        frame(true, false);
        EXPECT(h.scene->GetOceanStats().clasThisFrame == h.scene->GetOceanStats().madeThisFrame);
        EXPECT(h.runner->SetParameter("raytracing.seaField", "1"));
        frame(false, true);
        frame(false, false);
        EXPECT(h.runner->SetParameter("raytracing.accumulate", "1"));
        frame(true, true);
        const auto set = [&](std::string_view name, std::string_view value)
        { EXPECT(h.runner->SetParameter("raytracing." + std::string(name), std::string(value))); };
        set("accumulate", "0");
        frame(true, false); // (the frame before was not the hybrid's own)
        frame(false, true);
        // Without the water kernel or a rasterized first surface the hybrid stands aside: the triangles, at once.
        set("water", "0");
        frame(true, true);
        set("water", "1");
        frame(true, false);
        frame(false, true);
        for (const char* part : {"hybridDirect", "hybridIndirect", "raster"})
        {
            set(part, "1");
        }
        set("hybrid", "0");
        frame(false, false);
        set("raster", "0");
        frame(true, true);
        if (variant == 1)
        {
            EXPECT(h.scene->GetDynamicsStats().frame > 0); // the balls float on the fields throughout
        }
    }
}

// The visibility buffer draws the sea's cut with the terrain's mesh shaders, for the camera alone (it casts into no
// shadow map: its shadows are traced, as the dynamics' movers' are).
TEST(Ocean_RasterDrawsTheCutOnNull)
{
    Headless h({"raytracing", "tonemap"}, 320, 180);
    h.scene = std::make_unique<renderer::Scene>(*h.device, SmallSea());
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
    for (const char* shadows : {"0", "1"})
    {
        EXPECT(h.runner->SetParameter("raytracing.virtualShadows", shadows));
        for (int frame = 0; frame < 3; ++frame)
        {
            const renderer::FrameResult r = h.Frame();
            EXPECT(r.validationErrors.empty());
            EXPECT(SeaHasPass(r.graphText, "Raster.Visibility"));
            EXPECT(SeaPassBlock(r.graphText, "Raster.Cull").find("ocean.Ocean.DrawList") != std::string::npos);
            // Its cull's dispatch over the entries its cut holds (kRasterCullSea).
            EXPECT(SeaPassBlock(r.graphText, "Raster.CullArgs").find("ocean.Ocean.DrawCount") != std::string::npos);
            // Its clusters split in halves (81 vertices): two thread groups each.
            EXPECT(ContainsLine(r.commands, "SetPipeline pipeline 'Raster.VisibilityHalves'"));
            EXPECT(ContainsLine(r.commands, "SetPipeline pipeline 'Raster.VisibilityClusters'"));
        }
    }
}

// The sea is water (docs/architecture.md §8.37): its material is the open sea's, so its frames run water's kernels and
// the pass that finds the camera's water. In mode B (the hybrid's indirect light) the water kernel alone traces the
// frame (the pixels that see water), in mode A the water kernel beside the hybrid's direct light; both with the
// reflection paths in their pass. Above the sea and under it.
TEST(Ocean_SeaIsWaterOnNull)
{
    Headless h({"raytracing", "tonemap"}, 320, 180);
    renderer::SceneDesc desc = SmallSea();
    const renderer::Material& sea = desc.materials[desc.sea.material];
    EXPECT(sea.water && sea.waterIor > 1.0f && sea.foam == 0.0f);
    renderer::Camera under = desc.camera;
    under.position.y = desc.sea.level - 4.0f;
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.spp", "1"));
    EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
    EXPECT(h.runner->SetParameter("raytracing.hybridDirect", "1"));
    for (const char* indirect : {"1", "0"})
    {
        EXPECT(h.runner->SetParameter("raytracing.hybridIndirect", indirect));
        const bool modeB = indirect[0] == '1';
        for (const renderer::Camera& camera : {h.scene->Desc().camera, under})
        {
            h.camera = camera;
            const renderer::FrameResult r = h.Frame();
            EXPECT(r.validationErrors.empty());
            EXPECT(CountLines(r.commands, "BeginEvent 'Water.Camera'") == 1);
            EXPECT(ContainsLine(r.commands, "WaterDefer'"));
            EXPECT(CountLines(r.commands, "BeginEvent 'PathTracer.WaterBranch'") == 1);
            EXPECT(!ContainsLine(r.commands, "SetPipeline pipeline 'PathTracer.Trace'"));
            EXPECT(ContainsLine(r.commands, "SetPipeline pipeline 'PathTracer.TraceWaterDefer'") == modeB);
            EXPECT(h.runner->FindFeature("raytracing")->GetStatus()["hybrid"]["ownFrame"].AsBool() == modeB);
        }
    }
}

// The sea's BLAS is made again in every frame its waves move, and the TLAS it builds itself (SurfaceTlas: no clustered
// meshes, no dynamics) refits the last build's tree: at most `tlasRefits` refits in a row, none with 0
// (docs/architecture.md §8.22, "TLAS refits"). The Null device checks each refit against the last build anew.
TEST(Ocean_MovingSeaRefitsItsTlasOnNull)
{
    for (const u32 refits : {0u, 2u})
    {
        Headless h({"raytracing"}, 320, 180);
        h.scene =
            std::make_unique<renderer::Scene>(*h.device, SmallSea(), renderer::ClusterSettings{.tlasRefits = refits});
        h.camera = h.scene->Desc().camera;
        std::string builds;
        for (int frame = 0; frame < 7; ++frame)
        {
            const renderer::FrameResult r = h.Frame();
            EXPECT(r.validationErrors.empty());
            EXPECT(SeaHasPass(r.graphText, "Ocean.BuildTlas"));
            builds += airtest::TlasBuilds(r.commands);
        }
        EXPECT(builds == (refits == 0 ? "BBBBBBB" : "BRRBRRB"));
    }
}

// The render origin (docs/architecture.md §8.29) moves the sea's instance alone: a move writes its InstanceData and
// builds the TLAS (the sea's own, or the dynamics'), but makes no vertex, CLAS or BLAS again: the sea's anchor stays
// where it was in the world (while the origin lies within OceanSurface::kAnchorStep of it), and its cut with it. A
// scene 3.9 km from the world's zero, to the zero and back.
TEST(Ocean_RenderOriginMovesOnlyItsInstanceOnNull)
{
    const char* builds[] = {"Ocean.BuildTlas", "Dynamics.BuildTlas"};
    for (int variant = 0; variant < 2; ++variant)
    {
        Headless h({"raytracing"}, 320, 180);
        renderer::SceneDesc desc = SmallSea();
        desc.origin = {3000.0, 0.0, -2500.0};
        if (variant == 1)
        {
            renderer::AddBalls(desc, 2);
        }
        h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
        h.scene->SetTimeStep(0.0f); // a still sea: only the move makes anything
        h.camera = h.scene->Desc().camera;
        renderer::FrameResult r;
        bool moved = false;
        const auto frame = [&]
        {
            moved = h.scene->FollowCamera(h.camera);
            r = h.Frame();
            EXPECT(r.validationErrors.empty());
        };
        frame();
        EXPECT(moved); // onto the world's grid
        frame();
        frame();
        const renderer::OceanStats before = h.scene->GetOceanStats();
        EXPECT(!before.built && before.madeThisFrame == 0 && !moved);
        const renderer::WorldPosition eye = h.scene->RenderOrigin() + h.camera.position;
        const std::string instances = "Upload ocean.Instances";
        for (const double reach : {0.0, 1024.0})
        {
            h.scene->SetOriginReach(reach);
            frame();
            EXPECT(moved);
            const renderer::WorldPosition now = h.scene->RenderOrigin() + h.camera.position;
            EXPECT(std::abs(now.x - eye.x) < 1e-2 && std::abs(now.y - eye.y) < 1e-2 && std::abs(now.z - eye.z) < 1e-2);
            const renderer::OceanStats s = h.scene->GetOceanStats();
            EXPECT(!s.built && s.madeThisFrame == 0 && !s.anchorMoved);
            EXPECT(s.nodes == before.nodes && s.anchorX == before.anchorX && s.anchorZ == before.anchorZ);
            EXPECT(SeaHasPass(r.graphText, instances) && SeaHasPass(r.graphText, builds[variant]));
            for (const char* pass : {"Ocean.Vertices", "Ocean.Clas", "Ocean.Blas"})
            {
                EXPECT(!SeaHasPass(r.graphText, pass));
            }
            frame();
            EXPECT(!moved && !h.scene->GetOceanStats().built && !SeaHasPass(r.graphText, instances));
        }
    }
}

TEST(Ocean_WakeShoulderAndTransom)
{
    // The positive crest and the depressed faces displace equal volumes.
    float area = 0.f;
    for (int i = -512; i < 512; ++i)
        area += gpu::HullSection((float(i) + .5f) / 512.f) / 512.f;
    EXPECT(std::abs(area) < 1e-5f);
    EXPECT(gpu::HullSection(0.f) == 1.f && gpu::HullSection(.6f) < 0.f && gpu::HullSection(-1.1f) == 0.f);
    for (float planing : {0.f, .5f, 1.f})
    {
        const float entry = 1.54f - .42f * planing;
        const auto pulse = [&](float front, float x) { return gpu::HullPacket(front, x, entry, planing, 1.f); };
        EXPECT(pulse(entry, 1.48f) > .5f && pulse(-2.32f, 1.64f) > .25f);
        EXPECT(pulse(entry, 1.48f) == pulse(entry, -1.48f));
        EXPECT(pulse(-5.f, 1.64f) == 0.f && pulse(entry, 4.f) == 0.f);
        EXPECT(gpu::HullPacket(entry, 1.48f, entry, planing, 0.f) == 0.f);
    }
}

TEST(Ocean_WakeSeparatesWaveLengths)
{
    // For a sinusoid, the pressure/height ratio gives the squared phase
    // speed relative to the long-wave limit, before grid differencing.
    const auto response = [](float frequency)
    {
        float2 gain = gpu::WakeWeight(0);
        for (u32 i = 1; i <= gpu::kWakeRadius; ++i)
            gain += gpu::WakeWeight(i) * (2.f * std::cos(frequency * float(i)));
        return gpu::WakePressure(1.f, gain);
    };
    const float pi = std::numbers::pi_v<float>;
    EXPECT(std::abs(response(0) - 1.f) < 1e-6f);
    for (int i = 0; i <= 128; ++i)
    {
        const float ratio = response(float(i) * pi / 128.f);
        EXPECT(ratio > 0.f && ratio <= 1.f);
    }
    // In a 12.5 cm grid, a four-metre wave outruns a one-metre ripple.
    const float longWave = response(pi / 16.f);
    const float shortWave = response(pi / 4.f);
    EXPECT(longWave > 0.75f && shortWave < 0.30f && longWave > 3.f * shortWave);
}

TEST(Ocean_WakeTravelsAndDecays)
{
    // Use the actual kernel's integrator at its largest allowed time step.
    const int n = 41;
    std::vector<float4> a(n * n), b(n * n);
    std::vector<float2> rows(n * n);
    std::vector<float> pressure(n * n);
    const int centre = n * (n / 2) + n / 2;
    a[centre].z = 1.0f;
    EXPECT(gpu::WakeHeight({}) == 0.f);
    EXPECT(gpu::WakeHeight({0.f, 0.f, 0.f, 1.f}) > 0.f);
    EXPECT(gpu::WakeHeight({0.f, 0.f, 4.f, 1.f}) < 1.f / 3.f);
    EXPECT(gpu::WakeHeight({0.f, 0.f, -4.f, 0.f}) > -1.f / 3.f);
    float reached = 0.0f;
    for (int step = 0; step < 320; ++step)
    {
        // Match the two group-memory passes with zero outside the patch.
        const int radius = int(gpu::kWakeRadius);
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
            {
                float2 value{};
                for (int j = std::max(-radius, -x); j <= std::min(radius, n - 1 - x); ++j)
                    value += gpu::WakeWeight(u32(std::abs(j))) * a[y * n + x + j].z;
                rows[y * n + x] = value;
            }
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
            {
                float2 value{};
                for (int j = std::max(-radius, -y); j <= std::min(radius, n - 1 - y); ++j)
                    value += gpu::WakeWeight(u32(std::abs(j))) * rows[(y + j) * n + x];
                pressure[y * n + x] = gpu::WakePressure(a[y * n + x].z, value);
            }
        for (int y = 1; y < n - 1; ++y)
            for (int x = 1; x < n - 1; ++x)
            {
                const int i = y * n + x;
                const float4 sides(pressure[i - 1], pressure[i + 1], pressure[i - n], pressure[i + n]);
                const float3 v = gpu::WakeWave(a[i], a[i - 1], a[i + 1], a[i - n], a[i + n], pressure[i], sides,
                                               gpu::kWakeMaxCourant, 0.98f);
                b[i] = {v.x, v.y, v.z, 0.f};
            }
        a.swap(b);
        reached = std::max(reached, std::abs(a[centre + 6].z));
        EXPECT(std::abs(a[centre + 6].z - a[centre + 6 * n].z) < 1e-5f);
    }
    EXPECT(reached > 0.005f);
    for (const auto& cell : a)
        EXPECT(dot(cell, cell) < 1e-6f);
}

TEST(Ocean_WakeTracksContactsAndSleepsOnNull)
{
    Headless h({"raytracing"}, 320, 180);
    auto desc = SmallSea();
    desc.firstMoverWake = true;
    desc.firstMover = u32(desc.instances.size());
    desc.moverCount = 1;
    renderer::Instance hull;
    hull.mesh = u32(desc.meshes.size());
    hull.material = u32(desc.materials.size());
    desc.materials.emplace_back();
    desc.meshes.push_back(renderer::MakeBox("Hull", {1.f, 0.5f, 2.f}));
    hull.transform[1][3] = desc.sea.level;
    desc.instances.push_back(hull);
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.camera = h.scene->Desc().camera;
    int bakes = 0;
    const auto frame = [&](float x, float dt)
    {
        hull.transform[0][3] = x;
        EXPECT(h.scene->SetMoverTransform(h.scene->Desc().firstMover, hull.transform));
        h.scene->SetTimeStep(dt);
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        bakes += SeaHasPass(result.graphText, "Ocean.WakeBake") ? 1 : 0;
        return SeaHasPass(result.graphText, "Ocean.Wake");
    };
    const float tick = 1.f / 60.f;
    EXPECT(!frame(0, tick));
    EXPECT(!frame(0, tick));
    EXPECT(bakes == 0);
    EXPECT(frame(0.2f, tick));
    EXPECT(frame(0.6f, 2 * tick));
    EXPECT(!frame(0.6f, 0));
    EXPECT(frame(0.6f, tick));
    EXPECT(!frame(120, tick));
    EXPECT(!frame(120, tick));
    EXPECT(frame(120.2f, tick));
    // The trail keeps travelling after the hull stops, then stops costing dispatches.
    EXPECT(frame(120.2f, 0.12f));
    for (int i = 0; i < 90; ++i)
        frame(120.2f, 0.12f);
    EXPECT(!frame(120.2f, tick));
    EXPECT(frame(120.4f, tick));
    EXPECT(!frame(120.6f, 0.25f));

    auto settings = h.scene->GetOceanSettings();
    settings.wakePropellers = false;
    h.scene->SetOceanSettings(settings);
    EXPECT(!frame(120.8f, tick));
    EXPECT(frame(121.0f, tick));
    hull.transform[1][3] += 4.f;
    EXPECT(!frame(121.2f, tick));
    EXPECT(!frame(121.4f, tick));
    hull.transform[1][3] -= 4.f;
    EXPECT(frame(121.4f, tick)); // landing without horizontal motion
    settings.wakeMover = ~0u;
    h.scene->SetOceanSettings(settings);
    EXPECT(!frame(121.6f, tick));
    EXPECT(bakes == 1);
}

// The waves' phases come from the anchor in the scene's coordinates: a scene placed 50 km out in the world
// (SceneDesc::origin, aircli --world-offset) keeps its sea. Here both render origins lie within a grid step of the
// scene's zero, so both anchors are its zero (in world coordinates they were 49 km apart, the waves another sea).
TEST(Ocean_WorldOffsetKeepsTheWavesOnNull)
{
    renderer::OceanStats stats[2];
    for (int placed = 0; placed < 2; ++placed)
    {
        Headless h({"raytracing"}, 320, 180);
        renderer::SceneDesc desc = SmallSea();
        desc.origin = placed == 1 ? renderer::WorldPosition{50000.0, 0.0, -30000.0} : renderer::WorldPosition{};
        h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
        h.camera = h.scene->Desc().camera;
        h.scene->FollowCamera(h.camera);
        EXPECT(h.Frame().validationErrors.empty());
        stats[placed] = h.scene->GetOceanStats();
    }
    EXPECT(stats[0].built && stats[1].built);
    EXPECT(stats[0].anchorX == 0.0 && stats[0].anchorZ == 0.0);
    EXPECT(stats[1].anchorX == stats[0].anchorX && stats[1].anchorZ == stats[0].anchorZ);
    EXPECT(stats[1].time == stats[0].time && stats[1].nodes == stats[0].nodes);
}

TEST(Ocean_CoastParametersMatchTheReference)
{
    const auto model = CoastFixture();
    double squared = 0.0;
    float worst = 0.f;
    int samples = 0;
    for (float wind : {0.f, .26f, .5f, 1.f})
    {
        for (float time : {0.f, 3.f, 57.f})
        {
            for (float footprint : {0.f, .5f, 3.f, 10.f})
            {
                for (int z = -430; z <= 240; z += 13)
                {
                    for (int x = 100; x <= 750; x += 13)
                    {
                        const float expected =
                            coast_reference::CoastHeightFiltered(float(x), float(z), time, wind, footprint);
                        const float actual =
                            coast::CoastHeightFiltered(model, float(x), float(z), time, wind, footprint);
                        const float error = std::abs(actual - expected);
                        worst = std::max(worst, error);
                        squared += double(error) * error;
                        ++samples;
                    }
                }
            }
        }
    }
    std::fprintf(stderr, "  coast reference: %d samples, rmse %.9g m, max %.9g m\n", samples,
                 std::sqrt(squared / samples), worst);
    EXPECT(worst < 1e-5f);
    for (const float x : {400.f, 460.f, 520.f})
    {
        const float d = coast_reference::CoastInland(x, -320.f);
        EXPECT(std::abs(coast::CoastInland(model, x, -320.f) - d) < 1e-6f);
        EXPECT(std::abs(coast::CoastStrand(model, x, -320.f, d) - coast_reference::CoastStrand(x, -320.f, d)) < 1e-6f);
    }
}

TEST(Ocean_CoastParametersMoveWithTheSceneAndDefaultToDisabled)
{
    const coast::CoastParameters none{};
    EXPECT(coast::CoastHeight(none, 500.f, -320.f, 3.f, 1.f) == 0.f);
    EXPECT(coast::CoastOffshore(none, 500.f, -320.f, 1.f) == 0.f);
    const auto model = CoastFixture();
    auto moved = model;
    const float dx = 2048.f, dz = -4096.f;
    moved.shoreX += dx;
    moved.shoreZ += dz;
    moved.waveOriginX += dx;
    moved.waveOriginZ += dz;
    moved.offshoreStart += dx;
    moved.shelterAlongStart += dx;
    moved.shelterCentreZ += dz;
    moved.exposureStartX += dx;
    moved.exposureStartZ += dz;
    moved.crossingStart += dx;
    float worst = 0.f;
    for (int z = -420; z < 200; z += 20)
    {
        for (int x = 120; x < 720; x += 20)
        {
            const float a = coast::CoastHeight(model, float(x), float(z), 7.f, .7f);
            const float b = coast::CoastHeight(moved, float(x) + dx, float(z) + dz, 7.f, .7f);
            worst = std::max(worst, std::abs(a - b));
        }
    }
    std::fprintf(stderr, "  translated coast: max %.9g m\n", worst);
    EXPECT(worst < 1e-5f);
}

TEST(Ocean_CoastParametersRebaseBeforeNarrowingCoordinates)
{
    const auto model = CoastFixture();
    auto placed = model;
    const float dx = 4096.f, dz = -8192.f;
    for (float* x : {&placed.shoreX, &placed.waveOriginX, &placed.offshoreStart, &placed.shelterAlongStart,
                     &placed.exposureStartX, &placed.crossingStart, &placed.strikeX, &placed.spoutX})
        *x += dx;
    for (float* z : {&placed.shoreZ, &placed.waveOriginZ, &placed.shelterCentreZ, &placed.exposureStartZ,
                     &placed.strikeZ, &placed.spoutZ})
        *z += dz;
    const auto local = coast::CoastParametersRelativeTo(placed, dx, 0., dz);
    EXPECT(SameBits(local, model));
    const auto lowered = coast::CoastParametersRelativeTo(model, 0., 16., 0.);
    EXPECT(std::abs(lowered.seaLevel + 16.f - model.seaLevel) < 1e-6f);
    EXPECT(lowered.meterY == model.meterY - 16.f);
    float worst = 0.f, narrowedFirst = 0.f;
    for (int iz = 0; iz < 32; ++iz)
        for (int ix = 0; ix < 48; ++ix)
        {
            const float x = 100.12345f + 13.17f * float(ix), z = -420.23456f + 19.31f * float(iz);
            const double worldX = double(x) + dx, worldZ = double(z) + dz;
            const float expected = coast_reference::CoastHeightFiltered(x, z, 7.f, .7f, .3f);
            const float actual =
                coast::CoastHeightFiltered(local, float(worldX - dx), float(worldZ - dz), 7.f, .7f, .3f);
            const float lossy = coast::CoastHeightFiltered(placed, float(worldX), float(worldZ), 7.f, .7f, .3f);
            worst = std::max(worst, std::abs(actual - expected));
            narrowedFirst = std::max(narrowedFirst, std::abs(lossy - expected));
        }
    std::fprintf(stderr, "  rebased coast: max %.9g m; narrowing first %.9g m\n", worst, narrowedFirst);
    EXPECT(worst < 1e-5f);
    EXPECT(narrowedFirst > 1e-5f); // the lossy control exceeds the same reference-error bound
}

TEST(Ocean_CoastParametersValidateAndRemainOptionalOnNull)
{
    auto desc = SmallSea();
    desc.coast = CoastFixture();
    EXPECT(renderer::Validate(desc).empty());
    desc.coast.exposureWidth = 0.f;
    EXPECT(!renderer::Validate(desc).empty());
    desc.coast = CoastFixture();
    desc.coast.strikeX = std::numeric_limits<float>::quiet_NaN();
    EXPECT(!renderer::Validate(desc).empty());
    for (bool enabled : {false, true})
    {
        Headless h({"raytracing", "mirrorSea", "tonemap"}, 320, 180);
        desc = SmallSea();
        if (enabled)
            desc.coast = CoastFixture();
        h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
        h.camera = desc.camera;
        h.scene->SetCoast({.time = 3.f, .air = {.5f, .2f, .7f, .1f}});
        EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
        EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
        for (int frame = 0; frame < 2; ++frame)
        {
            const auto r = h.Frame();
            EXPECT(r.validationErrors.empty());
            EXPECT(SeaHasPass(r.graphText, "Coast.Composite") == enabled);
        }
    }
    for (const char* name : {"ocean", "coast"})
    {
        const auto builtin = scenes::MakeBuiltinScene(name);
        EXPECT(builtin.has_value() && builtin->coast.enabled == 0.f);
    }
}

TEST(Ocean_CoastParametersHarmonicExtremaOnNull)
{
    for (const float radius : {60.f, 100.f})
    {
        auto desc = SmallSea();
        desc.coast = CoastFixture();
        auto& model = desc.coast;
        model.shoreRadius = radius;
        model.radiusCos2 = radius == 60.f ? 35.f : 60.f;
        model.phaseCos2 = 0.f;
        model.radiusSin3 = model.radiusCos5 = model.radiusSin8 = model.radiusCos12 = 0.f;
        EXPECT(renderer::Validate(desc).empty());
        desc.camera.position = {model.shoreX + radius + model.radiusCos2, 3.f, model.shoreZ};
        Headless h({"raytracing", "mirrorSea", "tonemap"}, 320, 180);
        h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
        h.camera = desc.camera;
        h.scene->SetCoast({.time = 3.f, .air = {.5f, .2f, .7f, .1f}});
        EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
        EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
        for (int frame = 0; frame < 2; ++frame)
        {
            const auto result = h.Frame();
            EXPECT(result.validationErrors.empty());
            EXPECT(SeaHasPass(result.graphText, "Coast.Composite"));
        }
    }
}
