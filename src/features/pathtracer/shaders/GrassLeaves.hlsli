// How the raster grass's leaves scatter light where they are too small to tell apart (docs/architecture.md §8.31): a
// far blade's pixel, a shrub's twigs, the ground of a meadow beyond its last blade. Only scalars and float3: the tests
// include it as C++ (GrassTests.cpp).
#ifndef AIR_PT_GRASS_LEAVES_HLSLI
#define AIR_PT_GRASS_LEAVES_HLSLI

#include "air/renderer/shader/HlslCompat.h"

// What a leaf of albedo `color` passes on of the light from behind: yellower than what it reflects.
float3 GrassPassed(float3 color, float translucency)
{
    return color * translucency * float3(1.15f, 1.1f, 0.55f);
}

// How much mirror light a skin of this roughness shows among many leaves (`gloss` below).
float GrassGloss(float roughness)
{
    return saturate(1.35f - 1.5f * roughness);
}

// How evenly turned leaves of albedo `color`, which pass `translucency` of it on, reflect the sun's light from `wi`
// towards `wo`, per unit of irradiance across its direction: the mean of the leaves in sight, their directions spread
// evenly over the sphere (Ross 1981: the leaves' area scattering phase function over the area that shows), and
// `gloss` of their skins' mirror light, silvery at grazing angles. It is brighter where one looks towards the sun:
// leaves glow.
float3 GrassLeaves(float3 color, float translucency, float gloss, float3 wo, float3 wi)
{
    float c = clamp(dot(wo, wi), -1.0f, 1.0f);
    float turn = acos(-c); // between the light's way in and its way out
    float3 passed = GrassPassed(color, translucency);
    float3 leaf = (color + passed) * ((sin(turn) + turn * c) / (3.0f * 3.14159265f)) - passed * (c / 3.0f);
    float glance = 1.0f - sqrt(saturate(0.5f + 0.5f * c));
    float fresnel = 0.04f + 0.96f * glance * glance * glance * glance * glance;
    return (leaf + fresnel * gloss * 0.125f) * (2.0f / 3.14159265f);
}

// The same for a deep sward of them seen from outside, whose top faces `n`: single scattering in a canopy whose light
// and sight fade alike with its depth, so that it looks as bright at a grazing sight as from above, not darker as a
// plain ground does under a low sun.
float3 GrassCanopy(float3 color, float translucency, float gloss, float3 n, float3 wo, float3 wi)
{
    float muSun = dot(n, wi);
    if (muSun <= 0.0f)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float muEye = max(dot(n, wo), 0.02f);
    return GrassLeaves(color, translucency, gloss, wo, wi) * (muSun / (muSun + muEye));
}

#endif
