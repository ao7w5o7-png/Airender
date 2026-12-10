#pragma once

// Water's optical properties (docs/architecture.md §8.37): the media of a few kinds of water as absorption and
// scattering coefficients per linear sRGB channel, and water materials made from them (Scene.h Material::water).
//
// The coefficients come from spectra integrated over each channel. Pure water's absorption (Pope and Fry 1997,
// 380 - 720 nm; Smith and Baker 1981 beyond) and its molecular scattering (Morel 1974, 0.00288 (lambda / 500 nm)^-4.32
// per metre) are the base; coloured dissolved organic matter adds a_g(440) e^(-0.014 (lambda - 440)) and particles
// b_p(550) (550 / lambda)^n with a backscattered share of 1 - 2%. Each channel's coefficient is the one whose
// exponential best matches, over paths of 0 - 10 m, the transmittance of daylight (6504 K) weighted by the CIE 1931
// colour matching functions and taken to linear sRGB: red is gone within a few metres of clear water (0.33 per metre),
// blue travels tens of metres. Henyey-Greenstein's g matches the scattering's backscattered share (Mobley 1994):
// particles scatter strongly forwards (g about 0.92), molecules evenly.

#include "air/renderer/Scene.h"

#include <string>
#include <string_view>

namespace air::renderer
{

struct WaterMedium
{
    float3 absorption = {0.0f, 0.0f, 0.0f}; // 1/m
    float3 scattering = {0.0f, 0.0f, 0.0f}; // 1/m
    float anisotropy = 0.0f;                // Henyey-Greenstein g
};

enum class WaterKind
{
    Clear,   // a pool, a mountain lake: pure water, the floor visible tens of metres down
    Sea,     // the open sea: blue, with a little plankton
    Coastal, // green: dissolved organic matter and fine sediment
    Murky,   // a pond or a river after rain: brown-green, the floor lost within a metre or two
};

WaterMedium MakeWaterMedium(WaterKind kind);
// The kinds by name (clear, sea, coastal, murky); false: none of them.
bool WaterKindFromName(std::string_view name, WaterKind& kind);

// The colour the kernels without water draw a water surface with (Material::baseColor): what a deep body of this water
// sends back up through its surface of light arriving evenly from above. The deep water's reflectance below the
// surface is 0.33 b_b / (a + b_b) (Gordon et al. 1988; b_b the backscattering, Henyey-Greenstein's share of the
// scattering), and about 0.54 of it leaves through the surface (Mobley 1994).
float3 WaterBodyColor(const WaterMedium& medium);
// The same for a body `depth` deep over a floor of albedo `floor` (a pool's tiles, a beach's sand): the reflectance
// below the surface goes from the floor's to the deep body's over twice the depth, R + (A - R) exp(-2 K depth) with the
// diffuse attenuation K = 1.2 (a + b_b) (Maritorena et al. 1994; Gordon 1989), and t R / (1 - r R) of it leaves, t =
// 0.54 and r = 0.46 (what the surface sends back down meets the floor again). Where the kernels without water see a
// shallow body (pathtracer.water=0, the paths of the pixels the water kernels leave to them) it is their colour of its
// surface.
float3 WaterBodyColor(const WaterMedium& medium, float depth, float3 floor);

// A water material (Material::water) of this medium: interface roughness, foam coverage, the index of water
// (1.33), the body colour above as its base colour.
Material MakeWaterMaterial(std::string name, const WaterMedium& medium, float roughness = 0.02f, float foam = 0.0f);

} // namespace air::renderer
