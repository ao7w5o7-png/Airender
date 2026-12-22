#pragma once

// The ocean (docs/architecture.md §8.36): a wind-driven directional wave spectrum (JONSWAP of the wind's speed and
// fetch with a directional spreading, in water of a given depth, and an optional swell), sampled on cascades of
// periodic tiles whose fields the GPU makes every frame by inverse FFTs (shader/OceanShared.h), and their CPU twin:
// the same amplitudes, the same transforms in the same order, the same mips, for what floats on the sea and for tests.
//
// The amplitudes come from a seed, drawn with PortableMath.h's functions: the same sea on every platform.

#include "air/core/Types.h"
#include "air/renderer/OceanSettings.h"
#include "air/renderer/shader/OceanShared.h"

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace air
{
class TaskSystem;
}
namespace air::rhi
{
class Device;
}

namespace air::renderer
{

// The directional spectrum of a sea in deep or finite water, in the units of the formulas: angular frequencies w
// (rad/s), wave numbers k (rad/m), the height's variance density per (w, theta) and per wave vector (m^2 s, m^4).
class OceanSpectrum
{
public:
    explicit OceanSpectrum(const OceanWaves& waves);

    // The dispersion relation: gravity and capillary waves in water of the sea's depth.
    double Frequency(double k) const;
    double FrequencySlope(double k) const; // dw / dk
    // The wind sea's peak frequency and the JONSWAP parameters the fetch gives.
    double PeakFrequency() const { return mPeak; }
    double Alpha() const { return mAlpha; }
    // S(w): JONSWAP (with the TMA depth limit) of the wind sea, plus the swell's.
    double WindSea(double w) const;
    double Swell(double w) const;
    double FrequencySpectrum(double w) const { return WindSea(w) + Swell(w); }
    // The spreading functions (unit integrals over theta in [-pi, pi]) at w of the angle to the wind's (swell's)
    // heading, given by its cosine: cos^2s(theta / 2) normalised, s the Hasselmann exponent of w (narrower near the
    // peak); and its exponent.
    double WindSpread(double w) const;
    double Spreading(double s, double cosTheta) const;
    // The variance density per wave vector at (kx, kz): S(w) D(w, theta) (dw / dk) / k, wind sea and swell.
    double Density(double kx, double kz) const;
    // The height's variance: the integral of S(w) (numerically, fine steps), and the significant wave height 4 sqrt.
    double Variance() const;

    const OceanWaves& Waves() const { return mWaves; }

private:
    OceanWaves mWaves;
    double mPeak = 0.0;
    double mAlpha = 0.0;
    double mSwellPeak = 0.0;
    double mSwellScale = 0.0; // of the swell's spectrum shape, for its significant height
    double mWindX = 1.0;
    double mWindZ = 0.0;
    double mSwellX = 1.0;
    double mSwellZ = 0.0;
};

// The cascades of a sea and their fields at a time: the CPU twin of the GPU's passes (OceanSpectrum.hlsl,
// OceanFft.hlsl, OceanFoam.hlsl, OceanMips.hlsl), the same arithmetic in the same order.
class Ocean
{
public:
    Ocean(const OceanWaves& waves, const OceanCascades& cascades);

    const OceanSpectrum& Spectrum() const { return mSpectrum; }
    const OceanCascades& Cascades() const { return mCascades; }
    u32 CascadeCount() const { return mCascades.count; }
    u32 Resolution() const { return mCascades.resolution; }
    u32 Mips() const { return mMips; } // log2(resolution) + 1
    float Tile(u32 cascade) const { return mCascades.tiles[cascade]; }
    float WaveStep(u32 cascade) const { return mDk[cascade]; } // 2 pi / tile, as float (the GPU's dk)
    // The band of wave numbers cascade c holds: [low, high).
    float BandLow(u32 cascade) const { return mBandLow[cascade]; }
    float BandHigh(u32 cascade) const { return mBandHigh[cascade]; }

    // The modes as the GPU's buffer holds them (OceanShared.h): per cascade and point, h0(k) and conj(h0(-k)), and
    // the frequencies in multiples of 2 pi / kOceanRepeat.
    const std::vector<hlsl::float4>& Amplitudes() const { return mAmplitudes; }
    const std::vector<float>& Frequencies() const { return mFrequencies; }
    // e^(2 pi i t / resolution) for t < resolution / 2: the inverse FFT's twiddles.
    const std::vector<hlsl::float2>& Twiddles() const { return mTwiddles; }
    // The height's variance the cascades' modes hold, expected (the sum of S(k) dk^2) and drawn.
    double ExpectedVariance() const { return mExpectedVariance; }
    double DrawnVariance() const;
    // The RMS displacement (height and horizontal) of the waves shorter than `wavelength` metres: what a surface
    // sampled too coarsely for them leaves out (the nodes' errors).
    float ShortWaveRms(double wavelength) const;

    // frac(t / kOceanRepeat) in the two parts the GPU gets (OceanCycles).
    static void TimeParts(double time, float& high, float& low);
    // The fields at `time`: the spectra, the inverse FFTs, the mips (not the foam).
    void Evaluate(double time);
    // exp(-dt / lifetime), as the CPU passes it to the GPU.
    static float FoamDecay(float dt, float lifetime);
    // The Jacobian below which cascade c's crests make foam: its steepest share of the sea, from the Jacobian's spread
    // the cascade's modes give (its divergence's RMS, lambda sqrt(sum k^2 2|h0|^2)). The shares: the whitecap coverage
    // of Monahan and O'Muircheartaigh 1980 at the wind's speed (3.84e-6 U^3.41: 1% at 10 m/s), split among the
    // cascades by the part of their bands longer than kWhitecapWavelength; kNoFoam for a cascade without any.
    static constexpr double kWhitecapWavelength = 1.0; // metres: shorter breaking waves entrain no air
    static constexpr float kNoFoam = -1e30f;
    float FoamThreshold(u32 cascade) const { return mFoamThreshold[cascade]; }
    // 1 over that spread: a cascade's foam grows at OceanSettings::foamRate per second for each spread its Jacobian
    // lies below the threshold, so that the crests of every cascade whiten alike (0: a cascade without waves).
    float FoamGain(u32 cascade) const { return mFoamGain[cascade]; }
    // Cascade c's heights' standard deviation (metres) and its waves' mean angular frequency by their energy (radians
    // per second): what the shallow water's factors work from (OceanShallowFactors).
    float CascadeSigma(u32 cascade) const { return mCascadeSigma[cascade]; }
    float CascadeFrequency(u32 cascade) const { return mCascadeFrequency[cascade]; }
    // The foam after another `dt` seconds at the fields the last Evaluate made (OceanFoam, at `rate` times the
    // cascade's FoamGain), then the shading's mips.
    void StepFoam(float dt, float decay, float rate);
    double Time() const { return mTime; }

    // The fields' texels of cascade c at mip m (x fastest, resolution >> m a side): displacement (Dx, Dy, Dz, Jxz),
    // derivatives (hx, hz, Jxx, Jzz), shading (hx^2, hz^2, hx hz, foam; rounded to half floats as the GPU keeps
    // them).
    const hlsl::float4* Displacement(u32 cascade, u32 mip) const { return Field(mDisplacement, cascade, mip); }
    const hlsl::float4* Derivatives(u32 cascade, u32 mip) const { return Field(mDerivatives, cascade, mip); }
    const hlsl::float4* Shading(u32 cascade, u32 mip) const { return Field(mShading, cascade, mip); }
    // The packed spectra of the last Evaluate, as OceanSpectrum.hlsl writes them (OceanSpectrumIndex).
    const std::vector<hlsl::float2>& Spectra() const { return mSpectra; }

    // The surface point resting at world (x, z): its displacement (every cascade's points at full resolution,
    // bilinear, the tiles' phases from the doubles reduced per tile), its slopes and its Jacobian's terms.
    // A basin scales horizontal and vertical displacement by the same per-band gain.
    hlsl::float3 DisplacementAt(double x, double z, hlsl::float4 gain = hlsl::float4(1.0f)) const;
    void DerivativesAt(double x, double z, float& hx, float& hz, float& jxx, float& jzz, float& jxz) const;
    // The surface's height above the mean level over world (x, z) (at the point whose displacement carries it
    // there), and its unit normal there.
    float HeightAt(double x, double z, hlsl::float4 gain = hlsl::float4(1.0f)) const;
    hlsl::float3 NormalAt(double x, double z) const;

    // The inverse FFT of one complex signal of `resolution` points in place, as OceanFft.hlsl computes it: bit-reversed
    // load, log2(resolution) butterfly stages with Twiddles().
    void InverseFft(hlsl::float2* signal) const;

private:
    struct ShortWave
    {
        double wavelength;
        double variance; // summed over every shorter wave (after the table is sorted)
    };

    const hlsl::float4* Field(const std::vector<hlsl::float4>& field, u32 cascade, u32 mip) const;
    void MakeMips(std::vector<hlsl::float4>& field, bool half);
    hlsl::float4 Bilinear(const std::vector<hlsl::float4>& field, u32 cascade, double x, double z) const;
    void FindRest(double x, double z, double& px, double& pz, hlsl::float4 gain = hlsl::float4(1.0f)) const;

    OceanSpectrum mSpectrum;
    OceanCascades mCascades;
    u32 mMips = 0;
    std::array<float, gpu::kOceanMaxCascades> mDk{};
    std::array<float, gpu::kOceanMaxCascades> mBandLow{};
    std::array<float, gpu::kOceanMaxCascades> mBandHigh{};
    std::array<float, gpu::kOceanMaxCascades> mFoamThreshold{};
    std::array<float, gpu::kOceanMaxCascades> mFoamGain{};
    std::array<float, gpu::kOceanMaxCascades> mCascadeSigma{};
    std::array<float, gpu::kOceanMaxCascades> mCascadeFrequency{};
    std::vector<hlsl::float4> mAmplitudes;
    std::vector<float> mFrequencies;
    std::vector<hlsl::float2> mTwiddles;
    std::vector<ShortWave> mShortWaves;
    std::vector<u32> mMipOffsets; // texels before mip m within a cascade
    u32 mCascadeTexels = 0;       // a cascade's texels over all its mips
    double mExpectedVariance = 0.0;
    double mTime = 0.0;
    std::vector<hlsl::float2> mSpectra;
    std::vector<hlsl::float4> mDisplacement;
    std::vector<hlsl::float4> mDerivatives;
    std::vector<hlsl::float4> mShading;
};

struct SceneDesc;

// Gives a scene a sea (SceneDesc::sea, enabled) of the open sea's water (WaterKind::Sea, docs/architecture.md §8.37):
// aircli --sea.
void AddSea(SceneDesc& scene, const OceanDesc& sea);

// The GPU's sea against its CPU twin (aircli ocean-check): the `ocean` scene's sea made on `device` for `frames` frames
// of 1/60 s, its render origin 2.3 km from the surface's anchor, then its cascades' fields (the inverse FFTs and their
// mips) compared texel by texel with the twin's at the same time, the vertices of every node of the cut with
// OceanSurface::MakeVertices, and the surface the dynamics' bodies float on (DynamicsWater, in the GPU's coordinates)
// with Ocean::HeightAt at the same places of the sea.
struct OceanCheckResult
{
    bool ran = false;          // the device ran it (not the Null device, the shaders found)
    std::string why;           // when it did not
    double time = 0.0;         // the sea's time
    float fieldError = 0.0f;   // the largest difference of a field's texel, relative to the field's largest value
    float shadingError = 0.0f; // the same of the shading's (the slopes' moments, the foam made over the frames)
    float vertexError = 0.0f;  // metres, the largest difference of a vertex's position
    float normalError = 0.0f;  // the largest angle between the vertices' normals (radians)
    u32 nodes = 0;             // compared (those with waves)
    double vertexScale = 0.0;  // metres, the largest displacement among them
    float waterError = 0.0f;   // metres, the largest difference of the bodies' surface height (DynamicsWater)
    u32 waterPoints = 0;       // where the sea answered them
    bool passed = false;
};
OceanCheckResult CheckOcean(rhi::Device& device, TaskSystem& tasks, const std::filesystem::path& shaderRoot, u32 frames,
                            bool shelter = false);

} // namespace air::renderer
