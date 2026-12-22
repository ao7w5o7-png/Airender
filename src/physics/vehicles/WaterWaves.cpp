#include "air/physics/vehicles/WaterWaves.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace air::physics
{
namespace
{
constexpr double kG = 9.80665;
constexpr double kPi = 3.141592653589793;
constexpr double kTwoPi = 2.0 * kPi;

// SplitMix64: the same sea from the same seed on every run.
u64 NextBits(u64& state)
{
    state += 0x9e3779b97f4a7c15ull;
    u64 z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
double NextUnit(u64& state)
{
    return double(NextBits(state) >> 11) * (1.0 / 9007199254740992.0);
}

// JONSWAP's shape without its scale: w^-5 exp(-5/4 (wp / w)^4) gamma^r.
double SpectrumShape(double w, double peak, double gamma)
{
    const double sigma = w <= peak ? 0.07 : 0.09;
    const double d = (w - peak) / (sigma * peak);
    return std::pow(w, -5.0) * std::exp(-1.25 * std::pow(peak / w, 4.0)) * std::pow(gamma, std::exp(-0.5 * d * d));
}

// The wave number of a wave of angular frequency w in water of a depth (0: deep).
double WaveNumber(double w, double depth)
{
    double k = w * w / kG;
    if (depth > 0.0)
    {
        for (int i = 0; i < 40; ++i)
        {
            k = w * w / (kG * std::tanh(k * depth));
        }
    }
    return k;
}

// Trains of equal energy over a spectrum shape between two frequencies, each with a direction drawn from
// cos^2s((theta - heading) / 2), s from `spread(w)`.
template <typename Shape, typename Spread>
void AddTrains(std::vector<WaveTrain>& trains, u32 count, double variance, double lo, double hi, double heading,
               double depth, u64& random, const Shape& shape, const Spread& spread)
{
    if (count == 0 || !(variance > 0.0) || !(hi > lo))
    {
        return;
    }
    // The cumulative energy over ln w.
    constexpr int kSteps = 2048;
    std::array<double, kSteps + 1> cumulative{};
    const double logLo = std::log(lo);
    const double step = (std::log(hi) - logLo) / kSteps;
    for (int i = 0; i < kSteps; ++i)
    {
        const double w = std::exp(logLo + (i + 0.5) * step);
        cumulative[i + 1] = cumulative[i] + shape(w) * w * step;
    }
    const double total = cumulative[kSteps];
    const float amplitude = float(std::sqrt(2.0 * variance / count));
    // A golden-ratio sequence spreads the directions evenly over neighbouring frequencies.
    const double offset = NextUnit(random);
    for (u32 n = 0; n < count; ++n)
    {
        const double target = (n + NextUnit(random)) / count * total;
        const int i = int(std::upper_bound(cumulative.begin(), cumulative.end(), target) - cumulative.begin()) - 1;
        const int cell = std::clamp(i, 0, kSteps - 1);
        const double within = (target - cumulative[cell]) / std::max(cumulative[cell + 1] - cumulative[cell], 1e-300);
        const double w = std::exp(logLo + (cell + std::clamp(within, 0.0, 1.0)) * step);

        const double s = spread(w);
        constexpr int kAngles = 180;
        std::array<double, kAngles + 1> angles{};
        for (int a = 0; a < kAngles; ++a)
        {
            const double theta = -kPi + (a + 0.5) * kTwoPi / kAngles;
            angles[a + 1] = angles[a] + std::pow(0.5 * (1.0 + std::cos(theta)), s);
        }
        double u = offset + (n + 1) * 0.6180339887498949;
        u -= std::floor(u);
        const double wanted = u * angles[kAngles];
        const int a = std::clamp(int(std::upper_bound(angles.begin(), angles.end(), wanted) - angles.begin()) - 1, 0,
                                 kAngles - 1);
        const double inside = (wanted - angles[a]) / std::max(angles[a + 1] - angles[a], 1e-300);
        const double theta = -kPi + (a + std::clamp(inside, 0.0, 1.0)) * kTwoPi / kAngles;

        const double k = WaveNumber(w, depth);
        const double direction = heading + theta;
        trains.push_back({.kx = float(k * std::sin(direction)),
                          .kz = float(k * std::cos(direction)),
                          .amplitude = amplitude,
                          .omega = float(w),
                          .phase = float(kTwoPi * NextUnit(random))});
    }
}
} // namespace

struct WaveField::Sums
{
    float height = 0.0f;                         // sum a cos
    float sinX = 0.0f, sinZ = 0.0f;              // sum a d sin: the horizontal displacement over -choppiness
    float slopeX = 0.0f, slopeZ = 0.0f;          // sum a k sin: minus the height's slope at the rest point
    float velX = 0.0f, velY = 0.0f, velZ = 0.0f; // the orbital velocity
    float jxx = 0.0f, jzz = 0.0f, jxz = 0.0f;    // sum a d_i k_j cos: the horizontal displacement's gradient
};

WaveField::WaveField(std::vector<WaveTrain> trains, float level, float choppiness, float depth)
    : mTrains(std::move(trains)), mLevel(level), mChoppiness(choppiness)
{
    AIR_CHECK(mTrains.size() <= kMaxTrains, "WaveField: {} trains (at most {})", mTrains.size(), kMaxTrains);
    mDirX.reserve(mTrains.size());
    mDirZ.reserve(mTrains.size());
    mHorizontal.reserve(mTrains.size());
    for (const WaveTrain& train : mTrains)
    {
        const float k = std::sqrt(train.kx * train.kx + train.kz * train.kz);
        mDirX.push_back(k > 0.0f ? train.kx / k : 0.0f);
        mDirZ.push_back(k > 0.0f ? train.kz / k : 0.0f);
        // Airy: the surface's horizontal motion is coth(k d) times its vertical.
        mHorizontal.push_back(depth > 0.0f && k > 0.0f ? 1.0f / std::tanh(k * depth) : 1.0f);
    }
}

void WaveField::BasePhases(double x, double z, double time, float* phases) const
{
    // In doubles and reduced, so that a far corner of the world and a late hour keep the phase's precision.
    for (size_t i = 0; i < mTrains.size(); ++i)
    {
        const WaveTrain& train = mTrains[i];
        const double phase = double(train.kx) * x + double(train.kz) * z - double(train.omega) * time + train.phase;
        phases[i] = float(std::remainder(phase, kTwoPi));
    }
}

void WaveField::Accumulate(const float* basePhase, float dx, float dz, Sums& sums) const
{
    sums = {};
    for (size_t i = 0; i < mTrains.size(); ++i)
    {
        const WaveTrain& train = mTrains[i];
        const float phase = basePhase[i] + train.kx * dx + train.kz * dz;
        const float s = train.amplitude * std::sin(phase);
        const float c = train.amplitude * std::cos(phase);
        const float horizontal = mHorizontal[i];
        sums.height += c;
        sums.sinX += mDirX[i] * horizontal * s;
        sums.sinZ += mDirZ[i] * horizontal * s;
        sums.slopeX += train.kx * s;
        sums.slopeZ += train.kz * s;
        sums.velX += train.omega * mDirX[i] * horizontal * c;
        sums.velY += train.omega * s;
        sums.velZ += train.omega * mDirZ[i] * horizontal * c;
        sums.jxx += mDirX[i] * horizontal * train.kx * c;
        sums.jzz += mDirZ[i] * horizontal * train.kz * c;
        sums.jxz += mDirX[i] * horizontal * train.kz * c;
    }
}

WaterSample WaveField::Resolve(const float* basePhase) const
{
    // The surface point resting at p stands over p - c (sinX, sinZ)(p): p = target + c (sinX, sinZ)(p).
    Sums sums;
    float dx = 0.0f;
    float dz = 0.0f;
    if (mChoppiness != 0.0f)
    {
        for (u32 i = 0; i < mIterations; ++i)
        {
            Accumulate(basePhase, dx, dz, sums);
            dx = mChoppiness * sums.sinX;
            dz = mChoppiness * sums.sinZ;
        }
    }
    Accumulate(basePhase, dx, dz, sums);
    WaterSample sample;
    sample.height = mLevel + sums.height;
    // The water's velocity is the waves' orbital velocity whatever the choppiness draws.
    sample.velocity = mCurrent + Vec3{sums.velX, sums.velY, sums.velZ};
    const float c = mChoppiness;
    const Vec3 alongX{1.0f - c * sums.jxx, -sums.slopeX, -c * sums.jxz};
    const Vec3 alongZ{-c * sums.jxz, -sums.slopeZ, 1.0f - c * sums.jzz};
    sample.normal = Normalize(Cross(alongZ, alongX));
    return sample;
}

WaterSample WaveField::Sample(float x, float z, double time) const
{
    std::array<float, kMaxTrains> phases;
    BasePhases(double(x), double(z), time, phases.data());
    return Resolve(phases.data());
}

void WaveField::Sample(const Vec3* points, size_t count, double time, WaterSample* samples) const
{
    if (count == 0)
    {
        return;
    }
    // The phases at the first point once, in doubles; the others' from their offsets to it.
    std::array<float, kMaxTrains> base;
    std::array<float, kMaxTrains> phases;
    BasePhases(double(points[0].x), double(points[0].z), time, base.data());
    for (size_t p = 0; p < count; ++p)
    {
        const float dx = points[p].x - points[0].x;
        const float dz = points[p].z - points[0].z;
        for (size_t i = 0; i < mTrains.size(); ++i)
        {
            phases[i] = base[i] + mTrains[i].kx * dx + mTrains[i].kz * dz;
        }
        samples[p] = Resolve(phases.data());
    }
}

float WaveField::SignificantHeight() const
{
    double variance = 0.0;
    for (const WaveTrain& train : mTrains)
    {
        variance += 0.5 * double(train.amplitude) * double(train.amplitude);
    }
    return float(4.0 * std::sqrt(variance));
}

float WaveField::MeanPeriod() const
{
    double m0 = 0.0;
    double m1 = 0.0;
    for (const WaveTrain& train : mTrains)
    {
        const double energy = double(train.amplitude) * double(train.amplitude);
        m0 += energy;
        m1 += energy * double(train.omega);
    }
    return m1 > 0.0 ? float(kTwoPi * m0 / m1) : 0.0f;
}

float WaveFrequency(float waveNumber, float depth)
{
    const double k = double(waveNumber);
    return float(std::sqrt(kG * k * (depth > 0.0f ? std::tanh(k * double(depth)) : 1.0)));
}

WaveField MakeRegularWave(float height, float length, float heading, float depth, float level)
{
    const float k = float(kTwoPi) / length;
    return WaveField({{.kx = k * std::sin(heading),
                       .kz = k * std::cos(heading),
                       .amplitude = 0.5f * height,
                       .omega = WaveFrequency(k, depth)}},
                     level, 0.0f, depth);
}

WaveField MakeWindSea(const WindSeaDesc& desc)
{
    std::vector<WaveTrain> trains;
    trains.reserve(size_t(desc.trains) + desc.swellTrains);
    u64 random = desc.seed * 0x2545f4914f6cdd1dull + 0x632be59bd9b4e019ull;
    const double u = double(desc.windSpeed);
    const double shortest = std::sqrt(kG * kTwoPi / std::max(double(desc.shortestWave), 0.05));
    if (u > 0.0 && desc.trains > 0)
    {
        const double fullFetch = std::pow(22.0 / 0.855, 3.0) * u * u / kG;
        const double fetch = std::clamp(double(desc.fetch), 10.0, fullFetch);
        const double alpha = 0.076 * std::pow(kG * fetch / (u * u), -0.22);
        const double peak = 22.0 * std::cbrt(kG * kG / (u * fetch));
        const double lo = 0.5 * peak;
        const double hi = std::max(std::min(shortest, 8.0 * peak), 1.5 * peak);
        // The band's variance: alpha g^2 times the shape's integral over it.
        constexpr int kSteps = 4096;
        double integral = 0.0;
        const double step = (std::log(hi) - std::log(lo)) / kSteps;
        for (int i = 0; i < kSteps; ++i)
        {
            const double w = std::exp(std::log(lo) + (i + 0.5) * step);
            integral += SpectrumShape(w, peak, 3.3) * w * step;
        }
        const double variance = alpha * kG * kG * integral;
        const auto shape = [&](double w) { return SpectrumShape(w, peak, 3.3); };
        const auto spread = [&](double w)
        {
            const double ratio = w / peak;
            return ratio <= 1.0 ? 6.97 * std::pow(ratio, 4.06)
                                : 9.77 * std::pow(ratio, -2.33 - 1.45 * (u * peak / kG - 1.17));
        };
        AddTrains(trains, desc.trains, variance, lo, hi, double(desc.heading), double(desc.depth), random, shape,
                  spread);
    }
    if (desc.swellHeight > 0.0f && desc.swellPeriod > 0.0f && desc.swellTrains > 0)
    {
        const double peak = kTwoPi / double(desc.swellPeriod);
        const double variance = double(desc.swellHeight) * double(desc.swellHeight) / 16.0;
        const auto shape = [&](double w) { return SpectrumShape(w, peak, 7.0); };
        const auto spread = [](double) { return 40.0; };
        AddTrains(trains, desc.swellTrains, variance, 0.7 * peak, 1.6 * peak, double(desc.swellHeading),
                  double(desc.depth), random, shape, spread);
    }
    return WaveField(std::move(trains), desc.level, desc.choppiness, desc.depth);
}

float BeaufortWind(float force)
{
    return 0.836f * std::pow(std::max(force, 0.0f), 1.5f);
}

} // namespace air::physics
