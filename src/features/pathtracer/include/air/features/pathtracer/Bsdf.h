#pragma once

// CPU access to the path tracer's BSDF (shaders/Bsdf.hlsli). The GPU and CPU run the same source,
// so the lookup table built here is the one uploaded to the GPU, and tests can check energy
// conservation (white furnace), reciprocity and sampling of the exact shader code.

#include "air/core/Types.h"

#include <array>
#include <span>
#include <vector>

namespace air::pt
{

using Rgb = std::array<float, 3>;
using Direction = std::array<float, 3>; // local shading frame, z = normal, pointing away from the surface

// How a clear coat's inner part is evaluated (Bsdf.hlsli kCoat*).
enum class CoatModel : u32
{
    None,
    Neural,     // the approximation corrected by the MLP bound with BindNeuralCoat (else approximate)
    RandomWalk, // the reference: one random walk per evaluation
    Approximate,
};

struct Material
{
    Rgb baseColor = {0.8f, 0.8f, 0.8f};
    float roughness = 0.5f; // perceptual; alpha = roughness^2
    float metallic = 0.0f;
    CoatModel coat = CoatModel::None; // a clear coat over it, evaluated so
    float coatRoughness = 0.05f;
    Rgb coatColor = {1.0f, 1.0f, 1.0f}; // let through at normal incidence, one way
    u32 coatSeed = 0;                   // CoatModel::RandomWalk: the walks' random numbers
    float flakes = 0.0f;                // metallic flakes under the coat (renderer::Material::flakes)
    float flakeRoughness = 0.3f;
    Rgb flakeColor = {0.9f, 0.9f, 0.9f};
    bool subsurfaceExit = false; // where subsurface light leaves: the exit lobe alone (Bsdf.hlsli)
    float specular = 1.0f;       // the share of the dielectric's specular lobes kept (renderer::Material::specular)
};

struct BsdfValue
{
    Rgb fCos{};       // f(wo, wi) * cos(theta_i)
    float pdf = 0.0f; // solid angle pdf of SampleBsdf producing wi
};

struct BsdfDraw
{
    Direction wi{};
    Rgb weight{}; // f * cos / pdf
    float pdf = 0.0f;
    bool valid = false;
};

// Directional albedo and Kulla-Conty tables (layout in Bsdf.hlsli). Built once on first use, thread safe.
std::span<const float> GetBsdfLut();

BsdfValue EvaluateBsdf(const Material& material, const Direction& wo, const Direction& wi);
BsdfDraw SampleBsdf(const Material& material, const Direction& wo, float uLobe, float u0, float u1);

// The parameters of the neural coat's MLP (NeuralCoat.hlsli) that CoatModel::Neural evaluates on this
// thread; empty: none.
void BindNeuralCoat(std::span<const float> parameters);

// Monte Carlo estimate of the directional albedo towards wo = (sin, 0, cos) using SampleBsdf (a
// random walk coat draws new walks for every sample).
Rgb EstimateAlbedo(const Material& material, float cosThetaO, u32 sampleCount);
// The same integral with uniform hemisphere sampling of EvaluateBsdf: independent of the sampler.
Rgb EstimateAlbedoUniform(const Material& material, float cosThetaO, u32 sampleCount);

// On a surface whose geometric normal ng (unit, in the shading frame, on wo's side) differs from the
// shading normal z: the lobes with what they send below the surface mirrored back above it
// (Bsdf.hlsli EvaluateSurfaceBsdf / SampleSurfaceBsdf).
BsdfValue EvaluateSurfaceBsdf(const Material& material, const Direction& wo, const Direction& ng, const Direction& wi);
BsdfDraw SampleSurfaceBsdf(const Material& material, const Direction& wo, const Direction& ng, float uLobe, float u0,
                           float u1);
// The albedo towards wo of the light arriving from above the surface: with SampleSurfaceBsdf, or
// (uniform) integrating EvaluateSurfaceBsdf over the hemisphere around ng.
Rgb EstimateSurfaceAlbedo(const Material& material, const Direction& wo, const Direction& ng, u32 sampleCount);
Rgb EstimateSurfaceAlbedoUniform(const Material& material, const Direction& wo, const Direction& ng, u32 sampleCount);

// What a thin leaf of `translucency` lets through of the light arriving from behind at cos `mu` (Bsdf.hlsli
// LeafTransmittance): the transmission's albedo, bounded by what its reflection leaves.
Rgb LeafTransmittance(const Material& material, float translucency, float mu);

} // namespace air::pt
