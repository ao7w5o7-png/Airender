// Light transport through water for the integrator (Integrator.hlsli, compiled into the water kernels with
// AIR_PT_WATER; docs/architecture.md §8.37): the shadow rays of vertices inside water, the sun seen from there and the
// medium's phase function. Included by Integrator.hlsli after its lights.
//
// Shadow rays from inside water (WaterShadow) go in straight lines: anything but a water surface blocks them, and a
// light across a water surface passes with the Fresnel transmittance light from the air has at the angle the line
// crosses it (less the foam), dimmed by the water along the path refraction takes there (steeper than the line). For
// a light far above level water this gives a level diffuse floor exactly its light: refracted, the light's radiance
// grows by eta^2 and its solid angle shrinks by cos(theta_air) / (eta^2 cos(theta_water)), and the floor's cosine is
// cos(theta_water); the product is the line's, radiance, solid angle and cosine taken along the line. Walls, glossy
// surfaces and the medium see such a light from the line's direction instead of the refracted one, and a light close
// to the surface without refraction's magnification: those are biased. The sun is seen refracted through a level
// surface (WaterSun, WaterRefractedLight): exact for still water at any depth and on any receiver. Waves would focus
// light into caustics, which neither has: with kFlagWaterBlocked water surfaces block shadow rays like anything else,
// and the light under water comes from the paths the BSDFs sample through the surface (unbiased, and noisy where the
// surface is smooth: the reference the straight lines are measured against). A path whose vertex took the light
// across the surface in straight lines leaves out what it finds itself across that surface right after, but for what
// the foam passes (TracePath's waterNee and waterKeep): the straight lines took the rest. A water surface's own vertex
// takes none: its lights are those on its two sides that no other water surface hides, and what lies beyond the next
// surface is that surface's vertex's (a closed body of water, a wave's far side), with MIS against its BSDF.
#ifndef AIR_PT_WATER_TRANSPORT_HLSLI
#define AIR_PT_WATER_TRANSPORT_HLSLI

#include "air/renderer/shader/WaterScene.hlsli"

// Water surfaces a shadow ray from inside water crosses at most (its own surface, a few more where waves fold over
// or bodies of water nest); past them it counts as blocked.
AIR_CONST uint kWaterShadowCrossings = 4u;

// What blocks a shadow ray in water: everything but the water surfaces (kInstanceMaskWater), which it crosses.
AIR_CONST uint kWaterShadowBlockers = 0xFFu & ~kInstanceMaskWater;

// The level of still water: the sun's refraction assumes it.
float3 WaterUp()
{
    return float3(0.0f, 1.0f, 0.0f);
}

// The light a shadow ray from p, inside the water `medium`, lets through towards a light at tMax along d (1e30: the
// sun). Anything but a water surface blocks it; through a water surface (unless kFlagWaterBlocked) it passes less the
// foam, and goes on along dAir once in the air (the sun's direction there) as a plain shadow ray. `straightLine`: d
// leads straight to the light (a triangle's point), which crosses a surface with the Fresnel transmittance light from
// the air has at that angle, and whose path in the water the refraction turns steeper; else d is the sun refracted
// into the water already (its Fresnel term comes with that). `crossed`: it left the water (no BSDF sample of p reaches
// the light in a straight line then). Each stretch in water is two cheap rays: the next water surface among the water
// surfaces alone, and whether anything else lies before it (the first hit ends the search).
float3 WaterShadow(IntegratorParams params, uint medium, float3 p, float3 d, float3 dAir, float tMax,
                   bool straightLine, AIR_OUT(bool) crossed)
{
    crossed = false;
    bool furnace = (params.flags & kFlagFurnace) != 0u;
    float3 pass = float3(1.0f, 1.0f, 1.0f);
    float left = tMax;
    for (uint i = 0u; i < kWaterShadowCrossings && medium != kInvalidIndex; ++i)
    {
#ifndef __cplusplus
        gSeaSide = -1.0f; // (in the water, however near its surface: OceanField.hlsli)
#endif
        HitInfo hit = TraceClosestMasked(p, d, left, kInstanceMaskWater);
#ifndef __cplusplus
        gSeaSide = 0.0f;
#endif
        if (!TraceVisibleMasked(p, d, hit.hit ? hit.t : left, kWaterShadowBlockers))
        {
            return float3(0.0f, 0.0f, 0.0f);
        }
        WaterMedium water = LoadWaterMedium(medium, furnace);
        if (!hit.hit)
        {
            return pass * WaterTransmittance(water, left);
        }
        // (In real time the sea's foam over a footprint of 1/32 of the stretch, as at a path's further hits.)
        WaterHit w = LoadWaterHit(hit, d, params.textureSets, params.pixelSpread > 0.0f ? hit.t / 32.0f : 0.0f);
        if (w.material == kInvalidIndex || (params.flags & kFlagWaterBlocked) != 0u)
        {
            return float3(0.0f, 0.0f, 0.0f);
        }
        float distance = hit.t;
        float through = 1.0f - w.foam;
        if (straightLine)
        {
            float cosAir = abs(dot(d, w.normal));
            float cosWater = sqrt(max(1.0f - (1.0f - cosAir * cosAir) / (w.ior * w.ior), 0.0f));
            distance = w.front ? distance : distance * cosAir / max(cosWater, 1e-6f);
            through *= 1.0f - FrDielectric(cosAir, w.ior);
        }
        pass *= WaterTransmittance(water, distance) * through;
        crossed = crossed || !w.front;
        medium = w.front ? w.material : kInvalidIndex;
        p = OffsetRayOrigin(p + d * hit.t, w.front ? -w.normal : w.normal);
        left -= hit.t;
        d = medium == kInvalidIndex ? dAir : d;
    }
    if (medium != kInvalidIndex || !any(pass))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return TraceVisible(p, d, left) ? pass : float3(0.0f, 0.0f, 0.0f);
}

// One point on one emissive triangle for next event estimation, as the integrator chooses them (the light tree at p
// with the receiver normal n, 0 for none, or the alias table; the same random numbers).
struct EmitterPoint
{
    float3 position;
    float3 normal; // the side it emits to
    float3 radiance;
    float pmfOverArea; // the probability of choosing its triangle over the triangle's area; 0: none
};

EmitterPoint SampleEmitter(IntegratorParams params, float3 p, float3 n, bool lightTree, AIR_INOUT(uint) seed)
{
    float uLight = Rand(seed);
    float uAlias = Rand(seed);
    float2 uPoint = Rand2(seed);
    LightTriangle light = LoadLight(0u);
    float pmf = 0.0f;
    if (lightTree)
    {
        LightChoice choice = SampleLightTree(p, n, uLight);
        if (choice.light != kInvalidIndex)
        {
            light = LoadLight(choice.light);
            pmf = choice.pmf;
        }
    }
    else
    {
        light = SampleLight(uLight, uAlias, params.lightCount);
        pmf = light.probability;
    }
    float2 b = SampleTriangle(uPoint);
    EmitterPoint e;
    e.position = light.p0 + light.e1 * b.x + light.e2 * b.y;
    e.normal = normalize(cross(light.e1, light.e2));
    e.radiance = light.radiance;
    e.pmfOverArea = pmf / light.area;
    return e;
}

// The direction and distance from a shadow ray's origin to the point, and the solid angle pdf of having drawn it
// there (as LightPdf). False: none drawn, or it emits away from the origin.
bool EmitterSeenFrom(EmitterPoint e, float3 origin, AIR_OUT(float3) wi, AIR_OUT(float) dist, AIR_OUT(float) pdf)
{
    float3 toLight = e.position - origin;
    dist = length(toLight);
    wi = toLight / max(dist, 1e-30f);
    float cosLight = dot(-wi, e.normal);
    pdf = cosLight > 0.0f ? e.pmfOverArea * dist * dist / cosLight : 0.0f;
    return pdf > 0.0f;
}

float WaterPhase(WaterMedium m, float cosTheta)
{
    return HgPhase(m.anisotropy, cosTheta);
}

// A direction scattered from `direction` (the way the path goes), distributed as WaterPhase.
float3 SampleWaterPhase(WaterMedium m, float3 direction, float2 u)
{
    float cosTheta = SampleHgCosine(m.anisotropy, u.x);
    float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = kTwoPi * u.y;
    return ToWorld(MakeFrame(direction), float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta));
}

// A direction towards the sun from inside the water `medium`, as WaterSun draws it: refracted into the water (returned)
// and in the air (wiAir), with WaterRefractedLight's factor (0: below the water's horizon, or kFlagWaterBlocked).
float3 WaterSunDirection(IntegratorParams params, uint medium, AIR_INOUT(uint) seed, AIR_OUT(float3) wiAir,
                         AIR_OUT(float) factor)
{
    wiAir = params.sunCentre ? params.sky.sunDirection : SampleSunDirection(params.sky, Rand2(seed));
    float3 wi = WaterRefractedLight(wiAir, WaterUp(), LoadMaterial(medium).waterIor, factor);
    factor = (params.flags & kFlagWaterBlocked) != 0u ? 0.0f : factor;
    return wi;
}

// The sun's light arriving at p inside the water `medium` along WaterSunDirection's wi (wiAir, factor): radiance times
// solid angle, 0 in the shade.
float3 WaterSunAlong(IntegratorParams params, uint medium, float3 p, float3 wi, float3 wiAir, float factor,
                     AIR_INOUT(uint) seed)
{
    if (factor <= 0.0f)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    bool crossed;
    float3 pass = WaterShadow(params, medium, p, wi, wiAir, 1e30f, false, crossed);
    if (!any(pass))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    // One estimate after the other: the operands of * are unsequenced in C++.
    float transmittance = CloudSunTransmittance(params, p, wiAir, seed);
    transmittance *= SunTransmittance(params, p, wiAir, seed);
    return params.sky.sunRadiance * pass * (factor * transmittance * SunSolidAngle(params.sky));
}

// The sun seen from p inside the water `medium` (straight lines only): the direction towards it there and its light
// arriving at p along it, radiance times solid angle (the estimate's whole weight: no BSDF sample reaches it in a
// straight line). 0 below the water's horizon, in the shade, or with kFlagWaterBlocked.
float3 WaterSun(IntegratorParams params, uint medium, float3 p, AIR_INOUT(uint) seed, AIR_OUT(float3) wi)
{
    float3 wiAir;
    float factor;
    wi = WaterSunDirection(params, medium, seed, wiAir, factor);
    return WaterSunAlong(params, medium, p, wi, wiAir, factor, seed);
}

#endif
