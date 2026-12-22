#include "TestFramework.h"

#include "air/physics/vehicles/WaterWaves.h"

#include <cmath>
#include <vector>

using namespace air;
using namespace air::physics;

namespace
{
constexpr float kPi = 3.14159265f;
constexpr float kG = 9.80665f;

bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}
} // namespace

TEST(Water_RegularWaveTravelsAtItsDeepWaterSpeed)
{
    // 1 m high, 40 m long, towards +x (heading 90 degrees): c = sqrt(g L / 2 pi) = 7.90 m/s, T = 5.06 s.
    const WaveField wave = MakeRegularWave(1.0f, 40.0f, 0.5f * kPi);
    const float speed = std::sqrt(kG * 40.0f / (2.0f * kPi));
    const float period = 40.0f / speed;
    EXPECT(Near(wave.Sample(0.0f, 0.0f, 0.0).height, 0.5f, 1e-5f));
    EXPECT(Near(wave.Sample(20.0f, 7.0f, 0.0).height, -0.5f, 1e-4f));
    // The crest is where the wave carried it after 2 s.
    EXPECT(Near(wave.Sample(speed * 2.0f, 0.0f, 2.0).height, 0.5f, 1e-4f));
    EXPECT(Near(wave.Sample(0.0f, 0.0f, double(period)).height, 0.5f, 1e-4f));
    // Under a crest the water moves with the wave at a omega; a quarter of a wave ahead of it the surface rises at
    // a omega and leans back at a k.
    const float omega = 2.0f * kPi / period;
    const WaterSample crest = wave.Sample(0.0f, 0.0f, 0.0);
    EXPECT(Near(crest.velocity.x, 0.5f * omega, 1e-4f) && Near(crest.velocity.y, 0.0f, 1e-4f));
    EXPECT(Near(crest.normal.y, 1.0f, 1e-6f));
    const WaterSample face = wave.Sample(10.0f, 0.0f, 0.0);
    EXPECT(Near(face.height, 0.0f, 1e-4f) && Near(face.velocity.y, 0.5f * omega, 1e-4f));
    const float slope = 0.5f * 2.0f * kPi / 40.0f;
    EXPECT(Near(face.normal.x / face.normal.y, slope, 1e-4f) && Near(face.normal.z, 0.0f, 1e-6f));
    EXPECT(Near(wave.SignificantHeight(), 4.0f * 0.5f / std::sqrt(2.0f), 1e-5f));
}

TEST(Water_ShallowWaterSlowsTheWave)
{
    // In 2 m of water a 40 m wave is long: c -> sqrt(g d tanh(k d) / (k d)).
    const float k = 2.0f * kPi / 40.0f;
    const float omega = WaveFrequency(k, 2.0f);
    EXPECT(Near(omega / k, std::sqrt(kG / k * std::tanh(k * 2.0f)), 1e-4f));
    EXPECT(omega / k < 0.6f * WaveFrequency(k) / k);
}

TEST(Water_KeepsItsPrecisionFarOutAndLate)
{
    // The far corner of an 8 km world after an hour, against the phase in doubles.
    const WaveField wave = MakeRegularWave(1.0f, 12.0f, 0.3f);
    const WaveTrain& train = wave.Trains()[0];
    const double x = 7950.0, z = 8011.5, time = 3600.25;
    const double phase = double(train.kx) * x + double(train.kz) * z - double(train.omega) * time;
    EXPECT(Near(wave.Sample(float(x), float(z), time).height, float(0.5 * std::cos(phase)), 1e-3f));
}

TEST(Water_WindSeaHasItsSpectrumsHeightAndHeading)
{
    // 10 m/s over 100 km of fetch: alpha = 0.01006, peak 1.008 rad/s, and JONSWAP's variance at gamma 3.3 is
    // 0.305 alpha g^2 / peak^4: Hs = 2.14 m (the renderer's "10 m/s sea 2 m high", docs/architecture.md, 8.36).
    WindSeaDesc desc{.windSpeed = 10.0f, .heading = 0.6f, .fetch = 100e3f, .trains = 96, .seed = 7};
    const WaveField sea = MakeWindSea(desc);
    EXPECT(sea.Trains().size() == 96);
    EXPECT(Near(sea.SignificantHeight(), 2.14f, 0.05f));
    // Its peak: 22 (g^2 / (U X))^(1/3) = 1.008 rad/s, 6.2 s; the mean period of a JONSWAP sea is about 0.8 of it.
    EXPECT(sea.MeanPeriod() > 4.3f && sea.MeanPeriod() < 5.6f);
    // The energy travels with the wind.
    double alongX = 0.0, alongZ = 0.0;
    for (const WaveTrain& train : sea.Trains())
    {
        const double k = std::sqrt(double(train.kx) * train.kx + double(train.kz) * train.kz);
        alongX += double(train.amplitude) * train.amplitude * train.kx / k;
        alongZ += double(train.amplitude) * train.amplitude * train.kz / k;
    }
    EXPECT(Near(float(std::atan2(alongX, alongZ)), 0.6f, 0.08f));
    // A point's record over an hour has that variance (4 sigma = Hs) and no mean.
    double sum = 0.0, squares = 0.0;
    const int samples = 14400;
    for (int i = 0; i < samples; ++i)
    {
        const float h = sea.Sample(120.0f, -45.0f, 0.25 * i).height;
        sum += h;
        squares += double(h) * h;
    }
    const double mean = sum / samples;
    const double sigma = std::sqrt(squares / samples - mean * mean);
    EXPECT(std::abs(mean) < 0.02);
    EXPECT(Near(float(4.0 * sigma), sea.SignificantHeight(), 0.08f * sea.SignificantHeight()));
    // The same seed, the same sea; another seed, another.
    const WaveField again = MakeWindSea(desc);
    EXPECT(again.Sample(3.0f, 4.0f, 5.0).height == sea.Sample(3.0f, 4.0f, 5.0).height);
    desc.seed = 8;
    EXPECT(MakeWindSea(desc).Sample(3.0f, 4.0f, 5.0).height != sea.Sample(3.0f, 4.0f, 5.0).height);
    // Beaufort 4 and 5 as the harness uses them: a fully developed 1.30 m sea and a 2.02 m sea of 100 km fetch.
    EXPECT(Near(BeaufortWind(4.0f), 6.69f, 0.01f) && Near(BeaufortWind(5.0f), 9.35f, 0.01f));
    EXPECT(Near(MakeWindSea({.windSpeed = BeaufortWind(4.0f)}).SignificantHeight(), 1.30f, 0.04f));
    EXPECT(Near(MakeWindSea({.windSpeed = BeaufortWind(5.0f)}).SignificantHeight(), 2.02f, 0.05f));
}

TEST(Water_ChoppySeaAnswersOverAWorldPoint)
{
    // A trochoidal train, steepness a k = 0.25: the surface point resting at p stands over p - a sin(k p) at the
    // height a cos(k p). Sample must find it from the world point.
    const float length = 20.0f;
    const float k = 2.0f * kPi / length;
    const float a = 0.25f / k;
    WaveField wave({{.kx = k, .kz = 0.0f, .amplitude = a, .omega = WaveFrequency(k)}}, 0.0f, 1.0f);
    wave.SetInverseIterations(8);
    float worst = 0.0f;
    for (int i = 0; i < 200; ++i)
    {
        const float rest = length * float(i) / 200.0f;
        const float over = rest - a * std::sin(k * rest);
        worst = std::max(worst, std::abs(wave.Sample(over, 0.0f, 0.0).height - a * std::cos(k * rest)));
    }
    EXPECT(worst < 1e-3f);
    // Crests are sharper and troughs flatter than the linear wave's: more than half of the surface lies below zero.
    int below = 0;
    for (int i = 0; i < 400; ++i)
    {
        below += wave.Sample(length * float(i) / 400.0f, 0.0f, 0.0).height < 0.0f ? 1 : 0;
    }
    EXPECT(below > 220);
    // Each fixed-point step shrinks the error by about the steepness: with 2 steps centimetres, with 4 millimetres.
    const auto worstWith = [&](u32 iterations)
    {
        wave.SetInverseIterations(iterations);
        float error = 0.0f;
        for (int i = 0; i < 200; ++i)
        {
            const float rest = length * float(i) / 200.0f;
            const float over = rest - a * std::sin(k * rest);
            error = std::max(error, std::abs(wave.Sample(over, 0.0f, 0.0).height - a * std::cos(k * rest)));
        }
        return error;
    };
    EXPECT(worstWith(2) < 0.03f);
    EXPECT(worstWith(4) < 0.004f);
}

TEST(Water_BatchMatchesSingleSamples)
{
    WaveField sea = MakeWindSea({.windSpeed = 9.0f, .heading = 2.1f, .trains = 48, .seed = 3, .choppiness = 0.8f});
    sea.SetCurrent({0.3f, 0.0f, -0.1f});
    std::vector<Vec3> points;
    for (int i = 0; i < 33; ++i)
    {
        const int column = i % 3, row = i / 3;
        points.push_back({4000.0f + 0.4f * float(column), 0.0f, -2500.0f + 0.5f * float(row)});
    }
    std::vector<WaterSample> batch(points.size());
    sea.Sample(points.data(), points.size(), 1234.5, batch.data());
    for (size_t i = 0; i < points.size(); ++i)
    {
        const WaterSample single = sea.Sample(points[i].x, points[i].z, 1234.5);
        EXPECT(Near(batch[i].height, single.height, 2e-3f));
        EXPECT(Length(batch[i].velocity - single.velocity) < 5e-3f);
        EXPECT(Length(batch[i].normal - single.normal) < 5e-3f);
    }
}
