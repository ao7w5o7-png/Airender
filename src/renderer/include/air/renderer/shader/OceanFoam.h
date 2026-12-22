// Optical mixture of surface foam and submerged bubbles. Shared by OceanSample and the CPU tests.
#ifndef AIR_RENDERER_OCEAN_FOAM_H
#define AIR_RENDERER_OCEAN_FOAM_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

// The foam reflects on its lit side and transmits the remainder (Water.hlsli).
// Thick fresh foam reflects 0.55 of the light, aged streaks 0.15.
AIR_INLINE float OceanFoamAlbedo(float amount)
{
    return lerp(0.15f, 0.55f, saturate(amount));
}

struct OceanFilm
{
    float coverage;
    float albedo;
    float submerged;
    float path;
};

// Only entrained air below the free surface scatters on the return path.
// The surface film can outlive it by seconds. Thin clouds leave most light
// on the specular/transmission paths, even under a visible foam raft.
AIR_INLINE float OceanWakePlume(float air, float fold)
{
    float a = saturate(air * (0.94f + 0.38f * fold));
    return a * (0.045f + 0.43f * a);
}

// Only for a hit on the water. Carry the bed depth along the horizontal orbit to first order.
// The visible surface reaches the sand even if the filtered depth map puts the hit just below it.
AIR_INLINE float OceanVisibleColumn(float depth, float rise, float2 depthSlope, float2 horizontal)
{
    return max(0.0f, depth + rise + dot(depthSlope, horizontal));
}

// A terrain coast without a prescribed incident phase. A compressed crest spills, leaving a broader bubble cloud
// underneath. The thin rim follows the instantaneous water column, including the backwash. A depth limit alone
// cannot whiten a calm beach. Return surface coverage and the fraction of the openings occupied by bubbles.
AIR_INLINE float2 OceanSurfFilm(float column, float surf, float exposure, float crest, float jacobian, float pattern)
{
    // A surface film can reach contact. Only the submerged part needs a positive volume of water.
    float energy = column >= 0.0f ? exposure * saturate((surf - 0.65f) * 2.0f) : 0.0f;
    float convergence = saturate((1.0f - jacobian) * 4.0f);
    float lip = saturate((crest - 0.48f) * 2.1f);
    float roller = lip * (0.32f + 0.68f * convergence);
    float rim = saturate(1.0f - column / 0.23f);
    float film = (0.035f + roller + rim * (0.42f + 0.38f * crest)) * (0.5f + 0.8f * pattern);
    // As the sheet drains, the floating froth collects at its edge even after the crest has passed.
    // Close a share of the gaps in the rim, still limited by the local breaking energy and exposure.
    film += (1.0f - saturate(film)) * rim * rim;
    float bubbles = saturate(column * 5.0f) * (0.23f * crest + 0.42f * roller);
    return float2(saturate(energy * film), saturate(energy * bubbles));
}

// Surface coverage and entrained air left by a breaker on an exposed shoal.
// The shoaling solution supplies the wave height/depth ratio and the FFT the
// local crest. The two phases shape the leading edge and the slower draining
// wash. This is an optical approximation, not a second wave displacement.
AIR_INLINE float2 OceanShoreWash(float depth, float surf, float exposure, float crest, float phase, float group,
                                 float lace)
{
    const float energy = saturate((surf - 0.45f) * 1.65f) * exposure;
    const float contact = saturate(1.0f - max(depth, 0.0f) * 0.62f);
    const float roller = saturate(0.5f + 0.5f * cos(phase));
    const float lip = roller * roller * roller * (0.63f + 0.37f * crest);
    const float outflow = 0.5f + 0.5f * cos(phase - 1.27f);
    const float supply = saturate(0.68f + 0.23f * group + 0.32f * crest);
    const float wash = supply * (0.19f + 0.46f * outflow + 0.77f * lip) + 0.44f * contact;
    // Angular holes reveal dark water through the thinner film. Keep the
    // submerged cloud softer and broader than the broken white leading edge.
    const float surface = saturate(energy * (wash + lace * (0.47f + 0.51f * outflow)));
    const float plume = saturate(energy * (0.26f + 0.44f * outflow + 0.23f * crest + 0.1f * lace));
    return float2(surface, plume);
}

// Wind foam covers part of the pixel, then the breaking wake covers some of the
// remainder. Only the open fraction can show a submerged plume. Give the tracer a
// single coverage for both visibility and sampling, retaining separate reflectance.
AIR_INLINE OceanFilm OceanMixFilm(float wind, float windThickness, float wake, float freshness, float bubbles)
{
    OceanFilm film;
    const float added = (1.0f - wind) * wake;
    const float white = wind + added;
    const float wet = (1.0f - white) * bubbles;
    film.coverage = white + wet;
    const float thickness = lerp(windThickness, max(freshness, saturate(1.35f * wake)), added / max(white, 1e-5f));
    film.albedo = OceanFoamAlbedo(thickness);
    film.submerged = wet / max(film.coverage, 1e-5f);
    film.path = 3.2f;
    return film;
}

// Fresh, dense prop wash scatters near the surface. Blend its short
// effective round trip with the deeper surf cloud by optical coverage.
AIR_INLINE float OceanPlumePath(float wakeAir, float totalAir)
{
    float shallow = lerp(1.36f, .38f, saturate(2.f * wakeAir));
    return lerp(3.2f, shallow, saturate(wakeAir / max(1e-5f, totalAir)));
}

// The effective optical paths (metres) and return fraction are art controls.
AIR_INLINE float3 OceanFilmColor(OceanFilm film, float3 absorption)
{
    const float3 white = float3(film.albedo, film.albedo, film.albedo);
    if (film.submerged <= 0.0f)
        return white;
    const float3 backscatter = 0.255f * exp(-film.path * absorption);
    return lerp(white, backscatter, film.submerged);
}

#ifdef __cplusplus
} // namespace air::gpu
#endif
#endif
