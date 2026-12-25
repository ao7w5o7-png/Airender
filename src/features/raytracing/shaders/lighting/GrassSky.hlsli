// The light of the open sky on the raster grass (GrassSkyLight, HybridShared.h; docs/architecture.md §8.31), in
// spherical harmonics of the first three bands: HybridGrassSky.hlsl sums it up, GrassIndirect.hlsl takes from it how the
// light on the ground, which the world radiance cache knows, falls on leaves that face other ways. The tests include it
// as C++ (GrassTests.cpp).
#ifndef AIR_PT_GRASS_SKY_HLSLI
#define AIR_PT_GRASS_SKY_HLSLI

#include "lighting/HybridShared.h"

AIR_CONST uint kGrassSkyTerms = 9u;
// How much of the light that falls on a sward its leaves throw back, as a share of a leaf's albedo: they hide each
// other.
AIR_CONST float kGrassThrownBack = 0.6f;

AIR_INLINE float GrassSkyTerm(uint i, float3 d)
{
    if (i == 0u)
    {
        return 0.282095f;
    }
    if (i < 4u)
    {
        return 0.488603f * (i == 1u ? d.y : (i == 2u ? d.z : d.x));
    }
    if (i == 6u)
    {
        return 0.315392f * (3.0f * d.z * d.z - 1.0f);
    }
    if (i == 8u)
    {
        return 0.546274f * (d.x * d.x - d.y * d.y);
    }
    return 1.092548f * (i == 4u ? d.x * d.y : (i == 5u ? d.y * d.z : d.x * d.z));
}

// Adds a share of the radiance from direction d (its solid angle), or takes it.
AIR_INLINE void GrassSkyAdd(AIR_INOUT(GrassSkyLight) sky, float3 radiance, float3 d, float solidAngle)
{
    for (uint i = 0u; i < kGrassSkyTerms; ++i)
    {
        float3 v = radiance * (GrassSkyTerm(i, d) * solidAngle);
        sky.radiance[i] = sky.radiance[i] + float4(v.x, v.y, v.z, 0.0f);
    }
}

// The irradiance on a surface facing n over pi: what a white one there reflects.
AIR_INLINE float3 GrassSkyIrradiance(GrassSkyLight sky, float3 n)
{
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    AIR_UNROLL
    for (uint i = 0u; i < 9u; ++i)
    {
        float cosine = i == 0u ? 1.0f : (i < 4u ? 2.0f / 3.0f : 0.25f); // the cosine's own bands over pi
        float3 radiance = float3(sky.radiance[i].x, sky.radiance[i].y, sky.radiance[i].z);
        sum = sum + radiance * (GrassSkyTerm(i, n) * cosine);
    }
    return max(sum, float3(0.0f, 0.0f, 0.0f));
}

// The indirect light a surface facing n in the sward gets, over pi. `share`: of the open sky's light, what reaches the
// ground there; `below`: the radiance of the sward around, which a surface sees as far as it faces down.
AIR_INLINE float3 GrassIndirectLight(GrassSkyLight sky, float3 share, float3 below, float3 n)
{
    return GrassSkyIrradiance(sky, n) * share + below * (0.5f - 0.5f * n.y);
}

#endif
