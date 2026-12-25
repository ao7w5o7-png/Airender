#pragma once

// CPU access to the water's BSDF and medium (air/renderer/shader/Water.hlsli, docs/architecture.md §8.37): the source
// the GPU runs, for tests of reciprocity, energy and sampling.

#include "air/features/raytracing/Bsdf.h"

namespace air::pt
{

// A water surface. Directions are in the frame whose z points out of the water (wo.z < 0: seen from inside it).
struct WaterBsdf
{
    float ior = 1.33f;       // of the water relative to the air
    float roughness = 0.05f; // of the interface, perceptual (alpha = roughness^2)
    float foam = 0.0f;       // the share foam covers
    Rgb foamColor = {0.9f, 0.9f, 0.9f};
};

// f(wo, wi) |cos(theta_i)| (light from wi towards wo, carried as radiance) and the pdf of SampleWater drawing wi.
BsdfValue EvaluateWater(const WaterBsdf& water, const Direction& wo, const Direction& wi);
BsdfDraw SampleWater(const WaterBsdf& water, const Direction& wo, float uLobe, float u0, float u1);
// SampleWater restricted to wo's side (sameSide) or the other, as the real-time path splits a water surface the
// camera sees (Water.hlsli SampleWaterSide), and the pdf of that drawing wi.
BsdfDraw SampleWaterSide(const WaterBsdf& water, const Direction& wo, float uLobe, float u0, float u1, bool sameSide);
float WaterSidePdf(const WaterBsdf& water, const Direction& wo, const Direction& wi, bool sameSide);
// What rippled water mirrors towards an eye that sees its averaged surface at the cosine `mu`, the slopes averaged away
// of `variance` over both axes (Water.hlsli WaterFacets).
struct WaterMirrorFacets
{
    float share = 0.0f; // of the light
    float lean = 0.0f;  // towards the eye, of the facet that stands for that light: a slope
};
WaterMirrorFacets EvaluateWaterFacets(float mu, float variance, float ior);

// A free flight through water of these coefficients (1/m) along a segment of length tMax (1e30: without end), drawn
// with u: where it scatters (scattered) or that it passes, and what it multiplies the path's throughput by.
struct WaterFlight
{
    bool scattered = false;
    float distance = 0.0f;
    Rgb weight{};
};
WaterFlight SampleWaterFlight(const Rgb& absorption, const Rgb& scattering, float tMax, float u);

// The direction towards the sun, `toSun` in the air above level water (y up), seen from inside the water, and the
// factor its radiance times solid angle takes there (Water.hlsli WaterRefractedLight).
Direction RefractSunIntoWater(const Direction& toSun, float ior, float* factor);

} // namespace air::pt
