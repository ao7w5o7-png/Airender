// The ocean's wave spectrum and the CPU twin of its cascades (Ocean.h, docs/architecture.md §8.36).

#include "air/renderer/Ocean.h"

#include "air/core/Assert.h"
#include "air/renderer/shader/OceanWhitecap.h"

#include "PortableMath.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <iterator>
#include <limits>

namespace air::renderer
{
namespace
{

using hlsl::float2;
using hlsl::float3;
using hlsl::float4;

constexpr double kGravity = 9.81;
constexpr double kPi = 3.14159265358979323846;
constexpr double kLog2E = 1.4426950408889634;
// Surface tension over density (m^3 / s^2): capillary waves' share of the dispersion.
constexpr double kCapillarity = 0.074 / 1025.0;
// The sea surface's roughness length for the wind's logarithmic profile (metres).
constexpr double kSeaRoughness = 2e-4;

double PortableExp(double x)
{
    return detail::PortableExp2(std::clamp(x * kLog2E, -1000.0, 1000.0));
}

double PortableTanh(double x)
{
    if (x > 20.0)
    {
        return 1.0;
    }
    const double e = PortableExp(-2.0 * x);
    return (1.0 - e) / (1.0 + e);
}

// ln Gamma(x) for x > 0: shifted above 8, then Stirling's series (error below 1e-12).
double LogGamma(double x)
{
    double shift = 0.0;
    while (x < 8.0)
    {
        shift += detail::PortableLog(x);
        x += 1.0;
    }
    const double inverse = 1.0 / x;
    const double inverse2 = inverse * inverse;
    const double series =
        inverse * (1.0 / 12.0 - inverse2 * (1.0 / 360.0 - inverse2 * (1.0 / 1260.0 - inverse2 / 1680.0)));
    return (x - 0.5) * detail::PortableLog(x) - x + 0.91893853320467274 + series - shift;
}

// The JONSWAP peak enhancement's exponent at w for a peak at `peak`.
double PeakShape(double w, double peak)
{
    const double sigma = w <= peak ? 0.07 : 0.09;
    const double d = (w - peak) / (sigma * peak);
    return PortableExp(-0.5 * d * d);
}

// w^-5 exp(-5/4 (peak / w)^4) gamma^r: the shape both spectra share.
double SpectrumShape(double w, double peak, double gamma)
{
    const double ratio = peak / w;
    const double ratio2 = ratio * ratio;
    const double w2 = w * w;
    return PortableExp(-1.25 * ratio2 * ratio2) / (w2 * w2 * w) *
           detail::PortableExp2(PeakShape(w, peak) * detail::PortableLog2(gamma));
}

// The TMA depth limit (Kitaigorodskii et al. 1975, Bouws et al. 1985) of w in water of the sea's depth.
double DepthLimit(double w, double depth)
{
    if (depth <= 0.0)
    {
        return 1.0;
    }
    const double wh = w * std::sqrt(depth / kGravity);
    if (wh <= 1.0)
    {
        return 0.5 * wh * wh;
    }
    return wh < 2.0 ? 1.0 - 0.5 * (2.0 - wh) * (2.0 - wh) : 1.0;
}

// SplitMix64's finaliser: the amplitudes' random numbers, a counter-based stream.
u64 Mix(u64 x)
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// Two independent standard normal numbers for a mode (Box-Muller from its own counter): the same wave vector of the
// same cascade and seed draws the same numbers at any resolution.
void DrawNormals(u64 seed, u32 cascade, i32 sx, i32 sz, double& a, double& b)
{
    u64 h = Mix(seed ^ 0x6f6365616eull);
    h = Mix(h ^ cascade);
    h = Mix(h ^ u64(u32(sx + 65536)));
    h = Mix(h ^ u64(u32(sz + 65536)) << 20);
    const double u1 = double((h >> 11) + 1) * (1.0 / 9007199254740992.0); // (0, 1]
    const double u2 = double(Mix(h) >> 11) * (1.0 / 9007199254740992.0);  // [0, 1)
    const double r = std::sqrt(-2.0 * detail::PortableLog(u1));
    double sine = 0.0;
    double cosine = 0.0;
    detail::PortableSinCos(2.0 * kPi * u2, sine, cosine);
    a = r * cosine;
    b = r * sine;
}

// v rounded to the nearest IEEE half float (ties to even): what an RGBA16F texel keeps.
float RoundToHalf(float v)
{
    if (!std::isfinite(v))
    {
        return v;
    }
    const float a = std::fabs(v);
    if (a >= 65520.0f)
    {
        return std::copysign(std::numeric_limits<float>::infinity(), v);
    }
    if (a < 6.103515625e-05f) // the halves' subnormals: multiples of 2^-24
    {
        return std::nearbyint(v * 16777216.0f) / 16777216.0f;
    }
    int exponent = 0;
    std::frexp(a, &exponent);
    const float ulp = std::ldexp(1.0f, exponent - 11);
    return std::nearbyint(v / ulp) * ulp;
}

float4 RoundToHalf(float4 v)
{
    return float4(RoundToHalf(v.x), RoundToHalf(v.y), RoundToHalf(v.z), RoundToHalf(v.w));
}

// The standard normal distribution's quantile at p in (0, 1) (Acklam's rational approximation, relative error below
// 1.2e-9).
double NormalQuantile(double p)
{
    constexpr double a[6] = {-3.969683028665376e+01, 2.209460984245205e+02,  -2.759285104469687e+02,
                             1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
    constexpr double b[5] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                             6.680131188771972e+01, -1.328068155288572e+01};
    constexpr double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                             -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
    constexpr double d[4] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                             3.754408661907416e+00};
    const double low = 0.02425;
    if (p < low)
    {
        const double q = std::sqrt(-2.0 * detail::PortableLog(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if (p > 1.0 - low)
    {
        return -NormalQuantile(1.0 - p);
    }
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
}

u32 ReverseBits(u32 v, u32 bits)
{
    u32 r = 0;
    for (u32 i = 0; i < bits; ++i)
    {
        r |= ((v >> i) & 1u) << (bits - 1 - i);
    }
    return r;
}

// The signed wave number index of grid point i of n.
i32 Signed(u32 i, u32 n)
{
    return i < n / 2 ? i32(i) : i32(i) - i32(n);
}

} // namespace

float OceanWindAt10m(float speed, float height)
{
    if (height <= kSeaRoughness * 2.0 || speed <= 0.0f)
    {
        return std::max(speed, 0.0f);
    }
    return float(double(speed) * detail::PortableLog(10.0 / kSeaRoughness) /
                 detail::PortableLog(double(height) / kSeaRoughness));
}

std::string ValidateOcean(const OceanDesc& desc)
{
    const auto& basin = desc.basin;
    if (!std::isfinite(basin.x) || !std::isfinite(basin.z) || !std::isfinite(basin.offshoreX) ||
        !std::isfinite(basin.offshoreZ))
    {
        return "non-finite ocean basin";
    }
    const OceanCascades& c = desc.cascades;
    if (c.count < 1 || c.count > gpu::kOceanMaxCascades)
    {
        return std::format("{} cascades (1 to {})", c.count, gpu::kOceanMaxCascades);
    }
    if (!std::has_single_bit(c.resolution) || c.resolution < gpu::kOceanMinResolution ||
        c.resolution > gpu::kOceanMaxResolution)
    {
        return std::format("a resolution of {} (a power of two, {} to {})", c.resolution, gpu::kOceanMinResolution,
                           gpu::kOceanMaxResolution);
    }
    for (u32 i = 0; i < c.count; ++i)
    {
        if (!(c.tiles[i] > 0.0f) || (i > 0 && !(c.tiles[i] < c.tiles[i - 1])))
        {
            return std::format("cascade {}'s tile of {} m (positive, each smaller than the one before)", i, c.tiles[i]);
        }
    }
    int exponent = 0;
    if (!(desc.spacing >= 1.0f / 64.0f && desc.spacing <= 4.0f) || std::frexp(desc.spacing, &exponent) != 0.5f)
    {
        return std::format("a spacing of {} m (a power of two, 1/64 to 4)", desc.spacing);
    }
    const OceanWaves& w = desc.waves;
    if (!(w.windSpeed >= 0.0f && w.windSpeed <= 60.0f) || !(w.fetch > 0.0f) || !(w.depth >= 0.0f) ||
        !(w.choppiness >= 0.0f && w.choppiness <= 4.0f) || !(w.swell.height >= 0.0f) || !(w.swell.period > 0.0f) ||
        !(w.swell.spread > 0.0f) || !std::isfinite(desc.level))
    {
        return "waves need a wind of 0 - 60 m/s, a positive fetch, a depth >= 0, a choppiness of 0 - 4, a swell height "
               ">= 0 with a positive period and spread, and a finite level";
    }
    return {};
}

// --- The spectrum ----------------------------------------------------------------------------------------------------

OceanSpectrum::OceanSpectrum(const OceanWaves& waves) : mWaves(waves)
{
    double sine = 0.0;
    double cosine = 0.0;
    detail::PortableSinCos(double(waves.windHeading) * kPi / 180.0, sine, cosine);
    mWindX = cosine;
    mWindZ = sine;
    detail::PortableSinCos(double(waves.swell.heading) * kPi / 180.0, sine, cosine);
    mSwellX = cosine;
    mSwellZ = sine;
    const double u = double(waves.windSpeed);
    if (u > 0.0)
    {
        // Fetch-limited JONSWAP (Hasselmann et al. 1973, in Horvath 2015's form), no further developed than a fully
        // developed sea (Pierson and Moskowitz 1964): the fetch at most where the peak falls to 0.855 g / U.
        const double fullFetch = detail::PortablePow(22.0 / 0.855, 3.0) * u * u / kGravity;
        const double fetch = std::clamp(double(waves.fetch), 10.0, fullFetch);
        mAlpha = 0.076 * detail::PortablePow(kGravity * fetch / (u * u), -0.22);
        mPeak = 22.0 * detail::PortablePow(kGravity * kGravity / (u * fetch), 1.0 / 3.0);
    }
    if (waves.swell.height > 0.0f && waves.swell.period > 0.0f)
    {
        // The swell's shape (gamma 7: narrow), scaled to its significant height 4 sqrt(m0).
        mSwellPeak = 2.0 * kPi / double(waves.swell.period);
        double integral = 0.0;
        constexpr int kSteps = 8192;
        const double lo = detail::PortableLog(mSwellPeak * 0.25);
        const double hi = detail::PortableLog(mSwellPeak * 8.0);
        const double du = (hi - lo) / kSteps;
        for (int i = 0; i < kSteps; ++i)
        {
            const double w = PortableExp(lo + (i + 0.5) * du);
            integral += SpectrumShape(w, mSwellPeak, 7.0) * w * du;
        }
        const double m0 = double(waves.swell.height) * double(waves.swell.height) / 16.0;
        mSwellScale = integral > 0.0 ? m0 / integral : 0.0;
    }
}

double OceanSpectrum::Frequency(double k) const
{
    const double depth = double(mWaves.depth);
    const double shallow = depth > 0.0 ? PortableTanh(k * depth) : 1.0;
    return std::sqrt((kGravity * k + kCapillarity * k * k * k) * shallow);
}

double OceanSpectrum::FrequencySlope(double k) const
{
    const double w = Frequency(k);
    if (w <= 0.0)
    {
        return 0.0;
    }
    const double depth = double(mWaves.depth);
    if (depth <= 0.0)
    {
        return (kGravity + 3.0 * kCapillarity * k * k) / (2.0 * w);
    }
    const double t = PortableTanh(k * depth);
    return ((kGravity + 3.0 * kCapillarity * k * k) * t +
            (kGravity * k + kCapillarity * k * k * k) * depth * (1.0 - t * t)) /
           (2.0 * w);
}

double OceanSpectrum::WindSea(double w) const
{
    if (mAlpha <= 0.0 || w <= 0.0)
    {
        return 0.0;
    }
    return mAlpha * kGravity * kGravity * SpectrumShape(w, mPeak, 3.3) * DepthLimit(w, double(mWaves.depth));
}

double OceanSpectrum::Swell(double w) const
{
    if (mSwellScale <= 0.0 || w <= 0.0)
    {
        return 0.0;
    }
    return mSwellScale * SpectrumShape(w, mSwellPeak, 7.0) * DepthLimit(w, double(mWaves.depth));
}

double OceanSpectrum::WindSpread(double w) const
{
    // Hasselmann et al. 1980's exponent (in Horvath 2015's form): narrowest at the peak.
    const double ratio = w / mPeak;
    if (w <= mPeak)
    {
        return 6.97 * detail::PortablePow(ratio, 4.06);
    }
    const double u = double(mWaves.windSpeed);
    return 9.77 * detail::PortablePow(ratio, -2.33 - 1.45 * (u * mPeak / kGravity - 1.17));
}

double OceanSpectrum::Spreading(double s, double cosTheta) const
{
    // cos^2s(theta / 2) = ((1 + cos theta) / 2)^s, over its integral 2 sqrt(pi) Gamma(s + 1/2) / Gamma(s + 1).
    const double norm = PortableExp(LogGamma(s + 1.0) - LogGamma(s + 0.5)) / (2.0 * std::sqrt(kPi));
    if (s <= 0.0)
    {
        return norm;
    }
    return norm * detail::PortablePow(std::clamp(0.5 * (1.0 + cosTheta), 0.0, 1.0), s);
}

double OceanSpectrum::Density(double kx, double kz) const
{
    const double k = std::sqrt(kx * kx + kz * kz);
    if (k <= 0.0)
    {
        return 0.0;
    }
    const double w = Frequency(k);
    double s = 0.0;
    if (mAlpha > 0.0)
    {
        const double along = (kx * mWindX + kz * mWindZ) / k;
        double spread = Spreading(WindSpread(w), along);
        // Above the wind peak, measured short gravity waves have two oblique
        // maxima (Romero and Melville, 2010). Blend in a normalized pair at
        // +/-37 degrees, retaining the broad background and the single peak.
        // This only changes the initial modes. Swell has its own heading.
        const double ratio = w / mPeak;
        if (ratio > 1.25)
        {
            const double across = (kz * mWindX - kx * mWindZ) / k;
            const double x = along * 0.7986355100472928;
            const double y = across * 0.6018150231520483;
            const auto lobe = [](double cosine)
            {
                // cos^32(theta/2), normalized by 2 pi (32 choose 16) / 4^16.
                double u = std::clamp(0.5 + 0.5 * cosine, 0.0, 1.0);
                u *= u;
                u *= u;
                u *= u;
                return u * u * (4294967296.0 / (2.0 * kPi * 601080390.0));
            };
            const double t = std::clamp((ratio - 1.25) / 1.25, 0.0, 1.0);
            // The very shortest waves lose the two preferred directions.
            const double weight = 0.58 * t * t * (3.0 - 2.0 * t) / (1.0 + 0.0025 * ratio * ratio);
            spread += weight * (0.5 * (lobe(x + y) + lobe(x - y)) - spread);
        }
        s += WindSea(w) * spread;
    }
    if (mSwellScale > 0.0)
    {
        s += Swell(w) * Spreading(double(mWaves.swell.spread), (kx * mSwellX + kz * mSwellZ) / k);
    }
    // S(w) D(w, theta) dw dtheta = S(k) k dk dtheta.
    return s * FrequencySlope(k) / k;
}

double OceanSpectrum::Variance() const
{
    // The midpoint rule over ln w from 0.01 to 1000 rad/s.
    constexpr int kSteps = 40000;
    const double lo = detail::PortableLog(0.01);
    const double hi = detail::PortableLog(1000.0);
    const double du = (hi - lo) / kSteps;
    double sum = 0.0;
    for (int i = 0; i < kSteps; ++i)
    {
        const double w = PortableExp(lo + (i + 0.5) * du);
        sum += FrequencySpectrum(w) * w * du;
    }
    return sum;
}

// --- The cascades ----------------------------------------------------------------------------------------------------

Ocean::Ocean(const OceanWaves& waves, const OceanCascades& cascades) : mSpectrum(waves), mCascades(cascades)
{
    const u32 n = cascades.resolution;
    AIR_CHECK(cascades.count >= 1 && cascades.count <= gpu::kOceanMaxCascades, "ocean: {} cascades", cascades.count);
    AIR_CHECK(std::has_single_bit(n) && n >= gpu::kOceanMinResolution && n <= gpu::kOceanMaxResolution,
              "ocean: resolution {}", n);
    mMips = u32(std::countr_zero(n)) + 1;
    mMipOffsets.resize(mMips + 1);
    for (u32 m = 0; m < mMips; ++m)
    {
        mMipOffsets[m + 1] = mMipOffsets[m] + (n >> m) * (n >> m);
    }
    mCascadeTexels = mMipOffsets[mMips];
    for (u32 c = 0; c < cascades.count; ++c)
    {
        AIR_CHECK(cascades.tiles[c] > 0.0f && (c == 0 || cascades.tiles[c] < cascades.tiles[c - 1]),
                  "ocean: cascade {} tile {}", c, cascades.tiles[c]);
        mDk[c] = float(2.0 * kPi / double(cascades.tiles[c]));
        mBandLow[c] = c == 0 ? 0.0f : float(OceanCascades::kBandWaves * 2.0 * kPi / double(cascades.tiles[c]));
    }
    for (u32 c = 0; c < cascades.count; ++c)
    {
        mBandHigh[c] = c + 1 < cascades.count ? mBandLow[c + 1] : std::numeric_limits<float>::infinity();
        AIR_CHECK(mBandLow[c] < mBandHigh[c], "ocean: cascade {}'s band is empty", c);
    }
    mTwiddles.resize(n / 2);
    for (u32 t = 0; t < n / 2; ++t)
    {
        double sine = 0.0;
        double cosine = 0.0;
        detail::PortableSinCos(2.0 * kPi * double(t) / double(n), sine, cosine);
        mTwiddles[t] = float2(float(cosine), float(sine));
    }

    // The amplitudes: h0(k) = sqrt(S(k) dk^2 / 2) (a + i b) / sqrt(2), a and b standard normal, so that a wave and its
    // conjugate partner hold S(k) dk^2 of the height's variance between them. The grid's Nyquist row and column stay
    // empty (they have no partner), and so does every mode outside the cascade's band.
    const size_t points = size_t(n) * n;
    std::vector<float2> h0(points * cascades.count);
    mFrequencies.assign(points * cascades.count, 0.0f);
    mExpectedVariance = 0.0;
    for (u32 c = 0; c < cascades.count; ++c)
    {
        const double dk = 2.0 * kPi / double(cascades.tiles[c]);
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const i32 sx = Signed(x, n);
                const i32 sz = Signed(z, n);
                const size_t i = c * points + size_t(z) * n + x;
                const double kx = sx * dk;
                const double kz = sz * dk;
                const double k = std::sqrt(kx * kx + kz * kz);
                if (k <= 0.0)
                {
                    continue;
                }
                mFrequencies[i] =
                    float(std::floor(mSpectrum.Frequency(k) * double(gpu::kOceanRepeat) / (2.0 * kPi) + 0.5));
                if (sx == -i32(n / 2) || sz == -i32(n / 2) || k < double(mBandLow[c]) || !(k < double(mBandHigh[c])))
                {
                    continue;
                }
                const double density = mSpectrum.Density(kx, kz);
                if (!(density > 0.0))
                {
                    continue;
                }
                double a = 0.0;
                double b = 0.0;
                DrawNormals(waves.seed, c, sx, sz, a, b);
                const double amplitude = std::sqrt(density * dk * dk * 0.25);
                h0[i] = float2(float(amplitude * a), float(amplitude * b));
                mExpectedVariance += density * dk * dk;
            }
        }
    }
    mAmplitudes.resize(points * cascades.count);
    for (u32 c = 0; c < cascades.count; ++c)
    {
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const size_t i = c * points + size_t(z) * n + x;
                const size_t opposite = c * points + size_t((n - z) % n) * n + (n - x) % n;
                mAmplitudes[i] = float4(h0[i].x, h0[i].y, h0[opposite].x, -h0[opposite].y);
            }
        }
    }

    // The foam's thresholds: the Jacobian's divergence term -lambda |k| h per cascade, its RMS from the modes. The
    // whitecaps' coverage goes to the waves that break with air, longer than kWhitecapWavelength: a cascade's share by
    // the part of its band (in log wavelength) above that (the shortest waves' micro-breaking makes no foam).
    const double coverage = 3.84e-6 * detail::PortablePow(std::max(double(waves.windSpeed), 0.0), 3.41);
    // The wind law measures visible white water, including foam left behind.
    // At larger coverage, fewer new folds are needed to sustain that area.
    // Bound this empirical correction outside the 7-12 m/s calibration range.
    const double folds = coverage / (1.0 + std::clamp(24.0 * (coverage - 0.004), 0.0, 0.34));
    std::array<double, gpu::kOceanMaxCascades> weight{};
    double weights = 0.0;
    for (u32 c = 0; c < cascades.count; ++c)
    {
        const double shortest =
            std::isinf(mBandHigh[c]) ? 2.0 * double(cascades.tiles[c]) / double(n) : 2.0 * kPi / double(mBandHigh[c]);
        const double longest = 2.0 * kPi / double(mBandLow[c]);
        weight[c] = mBandLow[c] <= 0.0f ? 1.0
                                        : std::clamp(detail::PortableLog(longest / kWhitecapWavelength) /
                                                         detail::PortableLog(longest / shortest),
                                                     0.0, 1.0);
        weights += weight[c];
    }
    for (u32 c = 0; c < cascades.count; ++c)
    {
        const double dk = 2.0 * kPi / double(cascades.tiles[c]);
        double divergence = 0.0;
        double variance = 0.0;
        double frequency = 0.0;
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const size_t i = c * points + size_t(z) * n + x;
                const double k2 = (double(Signed(x, n)) * Signed(x, n) + double(Signed(z, n)) * Signed(z, n)) * dk * dk;
                const double v = 2.0 * (double(h0[i].x) * h0[i].x + double(h0[i].y) * h0[i].y);
                divergence += k2 * v;
                variance += v;
                frequency += v > 0.0 ? v * mSpectrum.Frequency(std::sqrt(k2)) : 0.0;
            }
        }
        const double spread = double(waves.choppiness) * std::sqrt(divergence);
        const double share = weights > 0.0 ? folds * weight[c] / weights : 0.0;
        mFoamThreshold[c] = share > 0.0 ? float(1.0 + spread * NormalQuantile(std::clamp(share, 1e-6, 0.2))) : kNoFoam;
        mFoamGain[c] = spread > 0.0 ? float(1.0 / spread) : 0.0f;
        mCascadeSigma[c] = float(std::sqrt(variance));
        // (A cascade without waves: the frequency of its band's lowest waves.)
        mCascadeFrequency[c] =
            float(variance > 0.0 ? frequency / variance : mSpectrum.Frequency(std::max(double(mBandLow[c]), dk)));
    }

    // The node errors' table: every mode's wavelength and the variance it adds (its partner's included).
    mShortWaves.reserve(points);
    for (u32 c = 0; c < cascades.count; ++c)
    {
        const double dk = 2.0 * kPi / double(cascades.tiles[c]);
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const size_t i = c * points + size_t(z) * n + x;
                const double variance = 2.0 * (double(h0[i].x) * h0[i].x + double(h0[i].y) * h0[i].y);
                if (variance > 0.0)
                {
                    const double k =
                        std::sqrt(double(Signed(x, n)) * Signed(x, n) + double(Signed(z, n)) * Signed(z, n)) * dk;
                    mShortWaves.push_back({2.0 * kPi / k, variance});
                }
            }
        }
    }
    std::sort(mShortWaves.begin(), mShortWaves.end(),
              [](const ShortWave& a, const ShortWave& b) { return a.wavelength < b.wavelength; });
    double sum = 0.0;
    for (ShortWave& w : mShortWaves)
    {
        sum += w.variance;
        w.variance = sum;
    }

    mSpectra.assign(points * gpu::kOceanPairs * cascades.count, float2(0.0f, 0.0f));
    const size_t texels = size_t(mCascadeTexels) * cascades.count;
    mDisplacement.assign(texels, float4(0.0f, 0.0f, 0.0f, 0.0f));
    mDerivatives.assign(texels, float4(0.0f, 0.0f, 0.0f, 0.0f));
    mShading.assign(texels, float4(0.0f, 0.0f, 0.0f, 0.0f));
}

double Ocean::DrawnVariance() const
{
    double sum = 0.0;
    for (const float4& a : mAmplitudes)
    {
        sum += double(a.x) * a.x + double(a.y) * a.y;
    }
    return 2.0 * sum;
}

float Ocean::ShortWaveRms(double wavelength) const
{
    const auto it = std::lower_bound(mShortWaves.begin(), mShortWaves.end(), wavelength,
                                     [](const ShortWave& w, double v) { return w.wavelength < v; });
    if (it == mShortWaves.begin())
    {
        return 0.0f;
    }
    const double choppiness = double(mSpectrum.Waves().choppiness);
    return float(std::sqrt(std::prev(it)->variance * (1.0 + choppiness * choppiness)));
}

void Ocean::TimeParts(double time, float& high, float& low)
{
    double fraction = time / double(gpu::kOceanRepeat);
    fraction -= std::floor(fraction);
    const double coarse = std::floor(fraction * 256.0) / 256.0;
    high = float(coarse);
    low = float(fraction - coarse);
}

const float4* Ocean::Field(const std::vector<float4>& field, u32 cascade, u32 mip) const
{
    return field.data() + size_t(cascade) * mCascadeTexels + mMipOffsets[mip];
}

void Ocean::InverseFft(float2* signal) const
{
    const u32 n = mCascades.resolution;
    const u32 bits = mMips - 1;
    std::array<float2, gpu::kOceanMaxResolution> work;
    for (u32 i = 0; i < n; ++i)
    {
        work[ReverseBits(i, bits)] = signal[i];
    }
    for (u32 s = 0; s < bits; ++s)
    {
        const u32 half = 1u << s;
        for (u32 j = 0; j < n / 2; ++j)
        {
            const u32 o = j & (half - 1);
            const u32 i0 = ((j >> s) << (s + 1)) + o;
            gpu::OceanButterfly(work[i0], work[i0 + half], mTwiddles[o << (bits - 1 - s)]);
        }
    }
    for (u32 i = 0; i < n; ++i)
    {
        signal[i] = work[i];
    }
}

void Ocean::MakeMips(std::vector<float4>& field, bool half)
{
    const u32 n = mCascades.resolution;
    for (u32 c = 0; c < mCascades.count; ++c)
    {
        for (u32 m = 0; m + 1 < mMips; ++m)
        {
            const float4* source = field.data() + size_t(c) * mCascadeTexels + mMipOffsets[m];
            float4* destination = field.data() + size_t(c) * mCascadeTexels + mMipOffsets[m + 1];
            const u32 side = n >> (m + 1);
            for (u32 z = 0; z < side; ++z)
            {
                for (u32 x = 0; x < side; ++x)
                {
                    const float4 a = source[size_t(2 * z) * (2 * side) + 2 * x];
                    const float4 b = source[size_t(2 * z) * (2 * side) + 2 * x + 1];
                    const float4 d = source[size_t(2 * z + 1) * (2 * side) + 2 * x];
                    const float4 e = source[size_t(2 * z + 1) * (2 * side) + 2 * x + 1];
                    const float4 mean = (a + b + d + e) * 0.25f;
                    destination[size_t(z) * side + x] = half ? RoundToHalf(mean) : mean;
                }
            }
        }
    }
}

void Ocean::Evaluate(double time)
{
    mTime = time;
    const u32 n = mCascades.resolution;
    const size_t points = size_t(n) * n;
    float high = 0.0f;
    float low = 0.0f;
    TimeParts(time, high, low);
    const float choppiness = mSpectrum.Waves().choppiness;
    // OceanSpectrum.hlsl.
    for (u32 c = 0; c < mCascades.count; ++c)
    {
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const size_t i = c * points + size_t(z) * n + x;
                const float angle = gpu::OceanCycles(mFrequencies[i], high, low) * gpu::kOceanTwoPi;
                const float kx = float(Signed(x, n)) * mDk[c];
                const float kz = float(Signed(z, n)) * mDk[c];
                const gpu::OceanModeSpectra s =
                    gpu::OceanModeAt(mAmplitudes[i], kx, kz, std::sin(angle), std::cos(angle), choppiness);
                for (u32 p = 0; p < gpu::kOceanPairs; ++p)
                {
                    mSpectra[gpu::OceanSpectrumIndex(n, c, p, x, z)] = s.pair[p];
                }
            }
        }
    }
    // OceanFft.hlsl: the rows in place, then the columns into the fields.
    std::vector<float2> transformed(mSpectra);
    for (u32 c = 0; c < mCascades.count; ++c)
    {
        for (u32 p = 0; p < gpu::kOceanPairs; ++p)
        {
            for (u32 z = 0; z < n; ++z)
            {
                InverseFft(&transformed[gpu::OceanSpectrumIndex(n, c, p, 0, z)]);
            }
        }
    }
    std::array<std::array<float2, gpu::kOceanMaxResolution>, gpu::kOceanPairs> column;
    for (u32 c = 0; c < mCascades.count; ++c)
    {
        float4* displacement = mDisplacement.data() + size_t(c) * mCascadeTexels;
        float4* derivatives = mDerivatives.data() + size_t(c) * mCascadeTexels;
        for (u32 x = 0; x < n; ++x)
        {
            for (u32 p = 0; p < gpu::kOceanPairs; ++p)
            {
                for (u32 z = 0; z < n; ++z)
                {
                    column[p][z] = transformed[gpu::OceanSpectrumIndex(n, c, p, x, z)];
                }
                InverseFft(column[p].data());
            }
            for (u32 z = 0; z < n; ++z)
            {
                displacement[size_t(z) * n + x] =
                    float4(column[0][z].x, column[1][z].x, column[0][z].y, column[1][z].y);
                derivatives[size_t(z) * n + x] = float4(column[2][z].x, column[2][z].y, column[3][z].x, column[3][z].y);
            }
        }
    }
    // OceanMips.hlsl.
    MakeMips(mDisplacement, false);
    MakeMips(mDerivatives, false);
}

float Ocean::FoamDecay(float dt, float lifetime)
{
    return lifetime > 0.0f ? float(PortableExp(-double(dt) / double(lifetime))) : 0.0f;
}

void Ocean::StepFoam(float dt, float decay, float rate)
{
    const u32 n = mCascades.resolution;
    for (u32 c = 0; c < mCascades.count; ++c)
    {
        const float4* displacement = Field(mDisplacement, c, 0);
        const float4* derivatives = Field(mDerivatives, c, 0);
        float4* shading = mShading.data() + size_t(c) * mCascadeTexels;
        for (size_t i = 0; i < size_t(n) * n; ++i)
        {
            const float4 g = derivatives[i];
            const float jacobian = gpu::OceanJacobian(g.z, g.w, displacement[i].w);
            const float foam =
                gpu::OceanWhitecap(shading[i].w, jacobian, decay, mFoamThreshold[c], rate * mFoamGain[c], dt);
            shading[i] = RoundToHalf(float4(g.x * g.x, g.y * g.y, g.x * g.y, foam));
        }
    }
    MakeMips(mShading, true);
}

float4 Ocean::Bilinear(const std::vector<float4>& field, u32 cascade, double x, double z) const
{
    const u32 n = mCascades.resolution;
    const double tile = double(mCascades.tiles[cascade]);
    double u = x / tile;
    double v = z / tile;
    u = (u - std::floor(u)) * n;
    v = (v - std::floor(v)) * n;
    const u32 x0 = std::min(u32(u), n - 1);
    const u32 z0 = std::min(u32(v), n - 1);
    const u32 x1 = (x0 + 1) % n;
    const u32 z1 = (z0 + 1) % n;
    const float fx = float(u - double(x0));
    const float fz = float(v - double(z0));
    const float4* f = Field(field, cascade, 0);
    const float4 top = f[size_t(z0) * n + x0] * (1.0f - fx) + f[size_t(z0) * n + x1] * fx;
    const float4 bottom = f[size_t(z1) * n + x0] * (1.0f - fx) + f[size_t(z1) * n + x1] * fx;
    return top * (1.0f - fz) + bottom * fz;
}

float3 Ocean::DisplacementAt(double x, double z, float4 gain) const
{
    float3 d(0.0f, 0.0f, 0.0f);
    for (u32 c = 0; c < mCascades.count; ++c)
    {
        const float4 f = Bilinear(mDisplacement, c, x, z);
        d = d + float3(f.x, f.y, f.z) * gpu::OceanComponent(gain, c);
    }
    return d;
}

void Ocean::DerivativesAt(double x, double z, float& hx, float& hz, float& jxx, float& jzz, float& jxz) const
{
    hx = hz = jxx = jzz = jxz = 0.0f;
    for (u32 c = 0; c < mCascades.count; ++c)
    {
        const float4 g = Bilinear(mDerivatives, c, x, z);
        hx += g.x;
        hz += g.y;
        jxx += g.z;
        jzz += g.w;
        jxz += Bilinear(mDisplacement, c, x, z).w;
    }
}

// The point resting where the displacement carries it to (x, z): x - D(p) iterated (the horizontal displacement's
// gradient is below 1 wherever the surface does not fold, so that it converges).
void Ocean::FindRest(double x, double z, double& px, double& pz, float4 gain) const
{
    px = x;
    pz = z;
    for (int i = 0; i < 8; ++i)
    {
        const float3 d = DisplacementAt(px, pz, gain);
        px = x - double(d.x);
        pz = z - double(d.z);
    }
}

float Ocean::HeightAt(double x, double z, float4 gain) const
{
    double px = 0.0;
    double pz = 0.0;
    FindRest(x, z, px, pz, gain);
    return DisplacementAt(px, pz, gain).y;
}

float3 Ocean::NormalAt(double x, double z) const
{
    double px = 0.0;
    double pz = 0.0;
    FindRest(x, z, px, pz);
    float hx = 0.0f;
    float hz = 0.0f;
    float jxx = 0.0f;
    float jzz = 0.0f;
    float jxz = 0.0f;
    DerivativesAt(px, pz, hx, hz, jxx, jzz, jxz);
    return hlsl::normalize(gpu::OceanNormal(hx, hz, jxx, jzz, jxz));
}

} // namespace air::renderer
