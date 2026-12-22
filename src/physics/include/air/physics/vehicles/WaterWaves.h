#pragma once

// Seas for dynamics models without the renderer: wave trains summed into a WaterSurface.
//
// Headless wave fields (one regular wave, a wind sea drawn from the same spectrum the renderer uses),
// and the reference for what a WaterSurface implementation must answer: the
// height over a world point, also where the waves are choppy (the surface's points move sideways, so the
// height over (x, z) belongs to a point that rests elsewhere: Sample finds it), and the water's velocity
// there.
//
// Deep water unless a depth is given. Angles are headings: a train with heading h travels towards
// (sin h, 0, cos h).

#include "air/physics/Dynamics.h"

#include <vector>

namespace air::physics
{

struct WaveTrain
{
    float kx = 0.0f; // the wave vector: the train travels towards (kx, kz), rad/m
    float kz = 0.0f;
    float amplitude = 0.0f; // m, half its height
    float omega = 0.0f;     // rad/s
    float phase = 0.0f;     // rad, at the world's origin at time zero
};

// Linear waves summed: height = level + sum a cos(k . p - omega t + phase). With choppiness c the surface's
// points also move horizontally by -c a (k / |k|) sin(...), which sharpens the crests (c = 1: trochoidal
// waves, the renderer's default); the sample over a world point then belongs to the surface point that the
// waves carried there, found by fixed-point iteration.
class WaveField final : public WaterSurface
{
public:
    static constexpr size_t kMaxTrains = 1024;

    WaveField() = default;
    explicit WaveField(std::vector<WaveTrain> trains, float level = 0.0f, float choppiness = 0.0f, float depth = 0.0f);

    WaterSample Sample(float x, float z, double time) const override;
    void Sample(const Vec3* points, size_t count, double time, WaterSample* samples) const override;

    // A uniform current, m/s: added to the water's velocity (the waves are not carried by it).
    void SetCurrent(Vec3 current) { mCurrent = current; }
    // How many fixed-point steps find the surface point over a world point (choppy seas only). Each costs
    // one pass over the trains; the error falls by the waves' steepness times the choppiness with each.
    void SetInverseIterations(u32 iterations) { mIterations = iterations; }

    const std::vector<WaveTrain>& Trains() const { return mTrains; }
    float Level() const { return mLevel; }
    float Choppiness() const { return mChoppiness; }
    // 4 sqrt(m0), m0 the height's variance: the mean height of the highest third of the waves.
    float SignificantHeight() const;
    // The waves' mean period by their energy (2 pi m0 / m1), s.
    float MeanPeriod() const;

private:
    struct Sums;
    void Accumulate(const float* basePhase, float dx, float dz, Sums& sums) const;
    void BasePhases(double x, double z, double time, float* phases) const;
    WaterSample Resolve(const float* basePhase) const;

    std::vector<WaveTrain> mTrains;
    std::vector<float> mDirX; // unit wave vectors
    std::vector<float> mDirZ;
    std::vector<float> mHorizontal; // the horizontal motion's amplitude over the vertical's (1 in deep water)
    float mLevel = 0.0f;
    float mChoppiness = 0.0f;
    u32 mIterations = 4;
    Vec3 mCurrent;
};

// The angular frequency of a gravity wave of wave number k (rad/m) in water of a depth (m; 0: deep), rad/s.
float WaveFrequency(float waveNumber, float depth = 0.0f);

// One regular wave train: its height (crest to trough, m), length (m), the heading it travels towards (rad).
WaveField MakeRegularWave(float height, float length, float heading, float depth = 0.0f, float level = 0.0f);

// A wind sea: fetch-limited JONSWAP (Hasselmann et al. 1973: alpha = 0.076 (g X / U^2)^-0.22, peak
// 22 (g^2 / (U X))^(1/3), gamma 3.3; no further developed than Pierson and Moskowitz's full sea, peak
// 0.855 g / U) with cos^2s spreading about the wind (Mitsuyasu's s, as Hasselmann et al. 1980 fitted it):
// the formulas of the renderer's ocean (docs/architecture.md, section 8.36), so that a wind and a fetch give
// matching spectral parameters, here as a few dozen trains of equal energy with seeded phases.
struct WindSeaDesc
{
    float windSpeed = 8.0f; // 10 m above the sea, m/s
    float heading = 0.0f;   // where the wind blows to, rad
    float fetch = 100e3f;   // open water upwind, m
    u32 trains = 64;        // more: a sea that repeats later and looks less regular
    u64 seed = 1;
    float shortestWave = 2.0f; // m: shorter waves are left out (they average out over a hull)
    float choppiness = 0.0f;
    float level = 0.0f;
    float depth = 0.0f; // m, 0: deep
    // A swell from a distant storm: significant height (m; 0: none), peak period (s), where it travels (rad).
    float swellHeight = 0.0f;
    float swellPeriod = 10.0f;
    float swellHeading = 0.0f;
    u32 swellTrains = 8;
};
WaveField MakeWindSea(const WindSeaDesc& desc);

// The wind 10 m above the sea at the middle of a Beaufort force (WMO: v = 0.836 B^1.5), m/s.
float BeaufortWind(float force);

inline constexpr float kKnot = 1852.0f / 3600.0f; // m/s

} // namespace air::physics
