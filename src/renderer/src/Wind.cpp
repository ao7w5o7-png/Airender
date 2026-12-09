#include "air/renderer/Wind.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace air::renderer
{

namespace
{

// A stream of uniform numbers from the seed, the same on every platform.
struct WindRandom
{
    u32 state;
    float Next()
    {
        state = state * 747796405u + 2891336453u;
        u32 word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        word = (word >> 22u) ^ word;
        return float(word >> 8) * (1.0f / 16777216.0f);
    }
};

constexpr double kTau = 2.0 * std::numbers::pi;

double Wrap(double phase)
{
    return phase - kTau * std::floor(phase / kTau);
}

} // namespace

void WindClock::Advance(const Wind& wind, double seconds)
{
    const double heading = double(wind.heading) * (std::numbers::pi / 180.0);
    const double speed = std::max(double(wind.speed), 0.0);
    driftX += speed * std::cos(heading) * seconds;
    driftZ += speed * std::sin(heading) * seconds;
    travel += speed * seconds;
}

gpu::WindData MakeWindData(const Wind& wind, const WindClock& clock)
{
    gpu::WindData data{};
    const float heading = wind.heading * (std::numbers::pi_v<float> / 180.0f);
    const float speed = std::max(wind.speed, 0.0f);
    data.mean = {speed * std::cos(heading), 0.0f, speed * std::sin(heading)};
    data.speed = speed;
    data.referenceHeight = 2.0f;
    data.roughness = 0.03f;      // short grass, paving and litter
    data.minimumProfile = 0.22f; // the air among the leaves on the ground keeps about a fifth of the speed at 2 m
    data.gustiness = std::max(wind.gustiness, 0.0f);
    data.turbulence = std::max(wind.turbulence, 0.0f);

    WindRandom random{wind.seed * 2654435761u + 1013904223u};
    // Eddies: wavelengths spread evenly in their logarithm over a decade below eddySize, directions uniform on the
    // sphere, amplitudes perpendicular to the wave vectors with Kolmogorov's spectrum (energy k^(-5/3) dk, so k^(-2/3)
    // per mode of a logarithmic spacing), their squares adding up to 2 (spread 1). Each churns at its eddies' turnover
    // rate while its pattern drifts with the mean wind.
    const float largest = std::max(wind.eddySize, 0.1f);
    float energy = 0.0f;
    float weights[gpu::kWindEddyModes];
    for (u32 i = 0; i < gpu::kWindEddyModes; ++i)
    {
        gpu::WindMode& m = data.eddies[i];
        const float wavelength = largest * std::pow(10.0f, -(float(i) + random.Next()) / float(gpu::kWindEddyModes));
        const float k = 2.0f * std::numbers::pi_v<float> / wavelength;
        const float z = 2.0f * random.Next() - 1.0f;
        const float a = 2.0f * std::numbers::pi_v<float> * random.Next();
        const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        const hlsl::float3 direction{r * std::cos(a), z, r * std::sin(a)};
        m.wave = direction * k;
        // A random vector made perpendicular to the wave vector.
        hlsl::float3 other{2.0f * random.Next() - 1.0f, 2.0f * random.Next() - 1.0f, 2.0f * random.Next() - 1.0f};
        hlsl::float3 amplitude = hlsl::cross(direction, other);
        if (hlsl::dot(amplitude, amplitude) < 1e-6f)
        {
            amplitude = hlsl::cross(direction, hlsl::float3{0.0f, 1.0f, 0.0f});
        }
        if (hlsl::dot(amplitude, amplitude) < 1e-6f)
        {
            amplitude = {1.0f, 0.0f, 0.0f};
        }
        weights[i] = std::pow(k, -1.0f / 3.0f);
        m.amplitude = hlsl::normalize(amplitude) * weights[i];
        energy += weights[i] * weights[i];
        const double start = kTau * double(random.Next());
        const double churn = 0.5 * double(k) * double(data.turbulence); // radians per metre the wind travels
        m.phase = float(
            Wrap(start - double(m.wave.x) * clock.driftX - double(m.wave.z) * clock.driftZ + churn * clock.travel));
    }
    const float spread = std::sqrt(2.0f / std::max(energy, 1e-12f));
    for (gpu::WindMode& m : data.eddies)
    {
        m.amplitude = m.amplitude * spread;
    }
    // Gusts: long waves whose fronts lie across the wind (within about 30 degrees), drifting with it and growing and
    // fading slowly as they go.
    const float gust = std::max(wind.gustSize, 1.0f);
    for (u32 i = 0; i < gpu::kWindGustModes; ++i)
    {
        const float wavelength = gust * (0.6f + 0.9f * (float(i) + random.Next()) / float(gpu::kWindGustModes));
        const float k = 2.0f * std::numbers::pi_v<float> / wavelength;
        const float angle = heading + (random.Next() - 0.5f) * 1.0f;
        const float kx = k * std::cos(angle);
        const float kz = k * std::sin(angle);
        const double start = kTau * double(random.Next());
        const double churn = 0.15 * double(k);
        const double phase = Wrap(start - double(kx) * clock.driftX - double(kz) * clock.driftZ + churn * clock.travel);
        data.gusts[i] = {kx, kz, float(phase), std::sqrt(2.0f / float(gpu::kWindGustModes))};
    }
    return data;
}

void PlaceWind(gpu::WindData& wind, double movedX, double movedY, double movedZ)
{
    for (gpu::WindMode& m : wind.eddies)
    {
        m.phase = float(
            Wrap(double(m.phase) + double(m.wave.x) * movedX + double(m.wave.y) * movedY + double(m.wave.z) * movedZ));
    }
    for (hlsl::float4& g : wind.gusts)
    {
        g.z = float(Wrap(double(g.z) + double(g.x) * movedX + double(g.y) * movedZ));
    }
}

} // namespace air::renderer
