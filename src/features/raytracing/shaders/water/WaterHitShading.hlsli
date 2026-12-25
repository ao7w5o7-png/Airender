// The hit shading of the water's refraction (docs/architecture.md §8.37, WaterRefract.hlsl): HitShading.hlsli's for the
// first vertex in clear water of a camera's path (a surface, or a point of the medium where the path scattered;
// Integrator.hlsli's WaterRefracts): x2 behind the camera's water surface, or x1 of a camera in water. Its next event
// estimation is the water kernel's (WaterTransport.hlsli): shadow rays through the water and across its surface in
// straight lines, the sun refracted by a level surface, so that the light from above reaches the vertex as it reaches
// the kernel's vertices in water. The light beyond x2 comes from the world radiance cache (WorldCache.hlsli) as
// ShadeHit takes it: x2's cell, which x2 trains (its direct light, and a share of continuations), where the cell knows
// its light, else a continuation; the light beyond x1 from a continuation, as the GI's rays take the first surfaces'.
//
// A continuation is a walk in the water (TraceWaterWalk): free flights as the kernel draws them, the sun and an emitter
// at each point where it scatters (the light the water scatters towards x2), the kernel's Russian roulette; at the
// surface from below its foam (the sun through it, then diffusely down or up) or its level interface (its reflection,
// wholly beyond the critical angle, or across it the sky or the cached light of a surface above, gaining the index
// squared as radiance does entering water). Across the interface it never counts the sun or an emitter: the straight
// lines took those (TracePath's waterKeep). It ends at the first surface in the water, x3, which its cell lights: its
// diffuse lobe takes the cell's light (its direct light averaged over the cell, as the GI's bounces take it), its
// specular lobe its own next event estimation and the cell's light beyond (a glossy floor or wall reflects the sun
// towards few directions: taken from the cell, the pool's water read 2% too bright). Where the cell does not know its
// light, x3 is shaded as ShadeHit shades a hit that continues, which trains its cell, as a share of the known cells'
// waves do (their light still the cell's): the cells only these walks reach (walls the camera does not see through the
// surface) learn their light that way. Past x3 a walk goes on until it reaches a cell that knows its light, so that
// every sample of a cell is a whole path's light: after a start, and where a moving camera brings new cells, the
// water's light is right from the first frame and the paths are long only until the cells have learned it. The cells in
// the water have keys of their own (WaterCacheKey).
//
// Include after HitShading.hlsli, in a shader compiled with AIR_PT_WATER (the integrator's water transport).
#ifndef AIR_PT_WATER_HIT_SHADING_HLSLI
#define AIR_PT_WATER_HIT_SHADING_HLSLI

#include "indirect/SteadyShading.hlsli"

// The most segments of a path in the water (between the points where it scatters and the reflections off the surface
// from below); Russian roulette ends a walk in the water long before, as the kernel's walks end.
static const uint kWaterPathSegments = 64u;

// The share of the paths in the water reaching a surface whose cell knows its light that train it all the same (as the
// GI's hits at rate 1), so that its light keeps up and stays known. Whether they do is the wave's choice, not each
// lane's, as in ShadeHit (every lane's probability stays the same): a lane that trains alone holds the others of its
// wave as long, and nearly every wave of 32 had one (with the camera in the water the walks took 1.3 ms more a frame).
// The light of a known cell is its cell's whether its lane trains or not, so that which waves train does not show.
static const float kWaterHitTrainShare = 0.25f;

// The size of a highlight, next to the rest of a surface's light (its cell's), from which on its shadow rays are always
// traced; smaller highlights trace them in proportion (WaterHighlight).
static const float kWaterHighlightShare = 0.25f;

// The samples a cell's light takes before the water's vertices read it (its fast mean's for the paths' cells, its slow
// mean's for x2's): a vertex whose cell has fewer is shaded as one whose cell does not know its light (it continues,
// and trains it). Every sample is a whole path's light (the walks go on past the cells the cache has not learned), so
// a young cell's light is right on average: the threshold keeps the few first samples' noise from showing as blotches.
static const float kWaterLearnedSamples = 8.0f;

// The least roughness of a surface a walk in the water meets (TraceWaterWalk) from water shown without a random choice
// (`steady`). A diffuse surface or a point of the water sent the walk there: the sun's highlight on a glazed tile,
// which one walk in hundreds met, lit the whole cell it trained, a soft bright spot on the pool's floor that faded over
// a second.
static const float kWaterWalkRoughness = 0.5f;

// The salts of the water's cells' keys (WaterCacheKey).
static const uint kWaterCameraCells = 0x57415452u; // x2's: trained and read where the camera sees them
static const uint kWaterSteadyCells = 0x57535459u; // x2's shown without a random choice: `beyond` has the lamps' light
static const uint kWaterPathCells = 0x57505448u;   // the paths' ends': trained and read where the paths reach them

// CacheLookup's cell, with the water's keys (`salt`; 0: the air's, CacheKeyAt's): of the two levels the jitter picks
// between, the first whose light the cache has learned (kWaterLearnedSamples), else none (0 samples).
CacheCell WaterCacheLookup(IndirectFrame q, float3 p, float3 n, float distance, float3 u, uint salt)
{
    float level = log2(max(distance * q.cellScale, 1e-6f));
    float other = u.x < 1.0f - frac(level) ? 0.99999f : 0.0f; // the upper level where u picked the lower, and back
    CacheCell cell = (CacheCell)0;
    [unroll]
    for (uint attempt = 0u; attempt < 2u; ++attempt)
    {
        CacheKey key = CacheKeyAt(q, p, n, distance, float3(attempt == 0u ? u.x : other, u.y, u.z));
        if (salt != 0u)
        {
            key = WaterCacheKey(q, key, salt);
        }
        uint slot = CacheFind(key);
        if (slot != kInvalidIndex)
        {
            CacheCell c = CacheLoad(q, slot, key);
            if (c.total.w >= kWaterLearnedSamples)
            {
                cell = c;
                break;
            }
        }
    }
    return cell;
}

// What the vertex sends back along the ray that reached it, by part: its next event estimation (`direct`;
// `directDiffuse` the emitters' part of it through the diffuse lobe, which kFlagDirectSignals hands to the denoisers),
// and the light beyond by the lobe that reflects it (a point of the medium reflects as a diffuse surface does).
struct WaterVertexLight
{
    float3 direct;
    float3 directDiffuse;
    float3 diffuse;
    float3 specular;
};

// A surface's next event estimation in water: what it reflects towards wo (`diffuse`: the emitters' part through its
// diffuse lobe; `sun`: the sun's part) and its irradiance / pi (the cache's `direct` sample; `lamps`: the emitters').
struct WaterDirectLight
{
    float3 reflected;
    float3 diffuse;
    float3 sun;
    float3 irradiance;
    float3 lamps;
};

// A point of the medium's next event estimation, as the kernel's: one emissive triangle (MIS against the phase
// function, unless across the surface) and the sun, through the water and across its surface in straight lines,
// weighed by the phase function towards `direction` (the way the path goes; the light comes back along it).
// `emitters`: the triangles' part.
float3 WaterPointDirectLight(IntegratorParams params, uint medium, WaterMedium water, float3 p, float3 direction,
                             bool lightTree, AIR_INOUT(uint) seed, AIR_OUT(float3) emitters)
{
    float3 light = float3(0.0f, 0.0f, 0.0f);
    emitters = float3(0.0f, 0.0f, 0.0f);
    if ((params.flags & (kFlagNoNee | kFlagFurnace)) != 0u)
    {
        return light;
    }
    if (params.lightCount > 0u)
    {
        EmitterPoint emitter = SampleEmitter(params, p, float3(0.0f, 0.0f, 0.0f), lightTree, seed);
        float3 wi;
        float dist;
        float lightPdf;
        if (EmitterSeenFrom(emitter, p, wi, dist, lightPdf))
        {
            bool crossed;
            float3 pass = WaterShadow(params, medium, p, wi, wi, dist * (1.0f - 1e-4f), true, crossed);
            float phase = WaterPhase(water, dot(direction, wi));
            float weight = crossed ? 1.0f : PowerHeuristic(lightPdf, phase);
            emitters = emitter.radiance * pass * (phase * weight / lightPdf);
            light += emitters;
        }
    }
    if (HasSun(params.sky))
    {
        float3 wi;
        float3 sun = WaterSun(params, medium, p, seed, wi);
        light += sun * WaterPhase(water, dot(direction, wi));
    }
    return light;
}

// A surface's next event estimation in the water `medium`, as the water kernel's vertices in water take it: one
// emissive triangle (the light tree at the surface, or the alias table) and the sun, each through the water and across
// its surface in straight lines (WaterShadow, WaterSun). An emitter in the same water is weighed against a
// continuation taken with probability `continued` (0: weight 1), drawn from the whole BSDF (`whole`) or a cosine; one
// across the surface and the sun are not: no continuation reaches them in a straight line.
WaterDirectLight WaterHitDirectLight(IntegratorParams params, uint medium, Surface s, Frame frame, float3 woLocal,
                                     float3 ngLocal, float3 ng, float3 ns, float3 rayOrigin, bool lightTree,
                                     float continued, bool whole, AIR_INOUT(uint) seed)
{
    WaterDirectLight h;
    h.reflected = float3(0.0f, 0.0f, 0.0f);
    h.diffuse = float3(0.0f, 0.0f, 0.0f);
    h.sun = float3(0.0f, 0.0f, 0.0f);
    h.irradiance = float3(0.0f, 0.0f, 0.0f);
    h.lamps = float3(0.0f, 0.0f, 0.0f);
    if ((params.flags & (kFlagNoNee | kFlagFurnace)) != 0u)
    {
        return h;
    }
    if (params.lightCount > 0u)
    {
        EmitterPoint emitter = SampleEmitter(params, s.position, ns, lightTree, seed);
        float3 wi;
        float dist;
        float lightPdf;
        if (EmitterSeenFrom(emitter, rayOrigin, wi, dist, lightPdf) && dot(wi, ng) > 0.0f)
        {
            float3 wiLocal = ToLocal(frame, wi);
            BsdfEval e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, wiLocal);
            if (any(e.fCos))
            {
                bool crossed;
                float3 pass = WaterShadow(params, medium, rayOrigin, wi, wi, dist * (1.0f - 1e-4f), true, crossed);
                float cosine = max(wiLocal.z, 0.0f);
                float density = whole ? e.pdf : cosine * kInvPi;
                float weight = crossed ? 1.0f : PowerHeuristic(lightPdf, continued * density);
                float3 arriving = emitter.radiance * pass * (weight / lightPdf);
                h.reflected = e.fCos * arriving;
                h.diffuse = e.fCosDiffuse * arriving;
                h.lamps = arriving * (cosine * kInvPi);
                h.irradiance = h.lamps;
            }
        }
    }
    if (HasSun(params.sky))
    {
        float3 wi;
        float3 sun = WaterSun(params, medium, rayOrigin, seed, wi);
        if (any(sun) && dot(wi, ng) > 0.0f)
        {
            float3 wiLocal = ToLocal(frame, wi);
            h.sun = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, wiLocal).fCos * sun;
            h.reflected += h.sun;
            h.irradiance += sun * (max(wiLocal.z, 0.0f) * kInvPi);
        }
    }
    return h;
}

// The specular lobe's next event estimation of a surface `s` in the water `medium` whose cell gives the rest of its
// light (`rest`, reflected towards wo): one emissive triangle (weight 1: no continuation follows) and the sun, through
// the water and across its surface in straight lines (WaterTransport.hlsli's estimate). Its shadow rays are traced
// with a probability in proportion to the highlight's size next to the rest (Russian roulette, weighed by it: the
// same estimate): most directions see no highlight of the sun on a glossy floor or wall, and skip them.
float3 WaterHighlight(IntegratorParams params, uint medium, Surface s, Frame frame, float3 woLocal, float3 ngLocal,
                      float3 ng, float3 ns, float3 rayOrigin, bool lightTree, float3 rest, AIR_INOUT(uint) seed)
{
    float3 light = float3(0.0f, 0.0f, 0.0f);
    if ((params.flags & (kFlagNoNee | kFlagFurnace)) != 0u)
    {
        return light;
    }
    float budget = max(kWaterHighlightShare * Luminance(rest), 1e-12f);
    if (params.lightCount > 0u)
    {
        EmitterPoint emitter = SampleEmitter(params, s.position, ns, lightTree, seed);
        float3 wi;
        float dist;
        float lightPdf;
        if (EmitterSeenFrom(emitter, rayOrigin, wi, dist, lightPdf) && dot(wi, ng) > 0.0f)
        {
            BsdfEval e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, ToLocal(frame, wi));
            float3 highlight = (e.fCos - e.fCosDiffuse) * emitter.radiance / lightPdf;
            float traced = saturate(Luminance(highlight) / budget);
            if (Rand(seed) < traced)
            {
                bool crossed;
                float3 pass = WaterShadow(params, medium, rayOrigin, wi, wi, dist * (1.0f - 1e-4f), true, crossed);
                light += highlight * pass / traced;
            }
        }
    }
    if (HasSun(params.sky) && (params.flags & kFlagWaterBlocked) == 0u)
    {
        float3 wiAir = SampleSunDirection(params.sky, Rand2(seed));
        float factor;
        float3 wi = WaterRefractedLight(wiAir, WaterUp(), LoadMaterial(medium).waterIor, factor);
        if (factor > 0.0f && dot(wi, ng) > 0.0f)
        {
            BsdfEval e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, ToLocal(frame, wi));
            float3 highlight = (e.fCos - e.fCosDiffuse) * params.sky.sunRadiance * (factor * SunSolidAngle(params.sky));
            float traced = saturate(Luminance(highlight) / budget);
            if (Rand(seed) < traced)
            {
                bool crossed;
                float3 pass = WaterShadow(params, medium, rayOrigin, wi, wiAir, 1e30f, false, crossed);
                if (any(pass))
                {
                    // One estimate after the other: the operands of * are unsequenced in C++.
                    float transmittance = CloudSunTransmittance(params, rayOrigin, wiAir, seed);
                    transmittance *= SunTransmittance(params, rayOrigin, wiAir, seed);
                    light += highlight * pass * (transmittance / traced);
                }
            }
        }
    }
    return light;
}

// The light arriving from the air at a water surface's point `start` (above it) from `across`: the sky without the sun
// (the straight lines take it), or the light the surface the ray meets sends back. That is its cell's (the albedos
// times the cell's `total`, as CachedReflection reads it) where the cache has learned it, else the surface shaded as
// ShadeHit shades a hit that continues. That trains its cell, and so does a share of the known cells' waves
// (kWaterHitTrainShare: their light stays the cell's). With the camera in the water nothing else trains the cells of
// the surfaces around it (the GI's rays leave the camera's first surfaces, there all the water kernel's): read as none,
// they left the pool 3% dark seen from under its surface.
float3 WaterLightAbove(IntegratorParams params, IndirectFrame q, float3 eye, float exposure, float3 start,
                       float3 across, AIR_INOUT(uint) seed)
{
    HitInfo above = TraceClosest(start, across, 2u);
    bool cloudMaps = (params.flags & kFlagCloudMaps) != 0u;
    if (!above.hit || (params.clouds.enabled != 0u && start.y > params.clouds.bottom && !cloudMaps))
    {
        Escape escape = EscapeRadiance(params, start, across, above.hit ? above.t : 1e30f, false, seed);
        if (!above.hit || !escape.surface)
        {
            return escape.rest;
        }
    }
    if ((q.flags & kIndirectNoCache) != 0u)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    Surface s = LoadSurface(above, across, params, kSurfaceCoarse);
    float3 ng = s.geometricNormal;
    float3 wo = -across;
    float distance = length(s.position - eye);
    CacheCell cell = WaterCacheLookup(q, s.position, ng, distance, Rand3(seed), 0u);
    bool known = cell.total.w > 0.0f;
    float3 diffuse;
    float3 specular;
    GuideAlbedos(s.material, saturate(dot(s.shadingNormal, wo)), diffuse, specular);
    float3 cached = (diffuse + specular) * cell.total.xyz + CachedThroughLeaf(s, cell);
    float uTrain = WaveReadLaneFirst(Rand(seed));
    if (known && uTrain >= kWaterHitTrainShare)
    {
        return cached;
    }
    // Its next event estimation and a continuation every time (weighed against each other as ShadeHit weighs them),
    // which train its cell: the light where the cell does not know it.
    float3 ns = dot(s.shadingNormal, wo) > 0.0f ? s.shadingNormal : ng;
    Frame frame = MakeFrame(ns);
    float3 woLocal = ToLocal(frame, wo);
    float3 ngLocal = ToLocal(frame, ng);
    float3 rayOrigin = OffsetRayOrigin(s.position, ng);
    HitLight direct = HitDirectLight(params, s, frame, woLocal, ngLocal, ng, rayOrigin, 1.0f, seed);
    uint slot = CacheInsert(q, CacheKeyAt(q, s.position, ng, distance, Rand3(seed)));
    if ((q.flags & kIndirectOneBounce) != 0u)
    {
        CacheAddDirect(q, slot, direct.irradiance, exposure, s.position, ng, seed);
        if (known)
        {
            return cached; // (the cell's own rays find the light beyond)
        }
    }
    else
    {
        CacheAddSample(q, slot, kCacheDirect, direct.irradiance, exposure, seed);
    }
    float3 wcLocal = SampleCosineHemisphere(Rand2(seed));
    float pdf = wcLocal.z * kInvPi;
    float3 wc = ToWorld(frame, wcLocal);
    if (!(pdf > 0.0f && dot(wc, ng) > 0.0f))
    {
        CacheAddSample(q, slot, kCacheBeyond, float3(0.0f, 0.0f, 0.0f), exposure, seed); // below the surface
        return known ? cached : direct.reflected;
    }
    HitContinuation c = TraceContinuation(params, q, eye, rayOrigin, wc, pdf, s.position, ns, seed);
    CacheAddContinuation(q, slot, c, exposure, seed);
    if (known)
    {
        return cached;
    }
    float3 fCos = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, wcLocal).fCos;
    float3 through = s.translucency > 0.0f ? LeafTransmittance(s.material, s.translucency, wcLocal.z)
                                           : float3(0.0f, 0.0f, 0.0f); // (as CachedThroughLeaf)
    return direct.reflected + fCos * ((c.emitted + c.beyond) / pdf) + through * c.beyond;
}

// A walk in the water `medium` from a vertex x (normal n for the light tree, 0 at a point of the medium; lightTree: how
// its next event estimation chose emitters) along `direction`, drawn with density `pdf` (times the probability of
// tracing it: its weight against that estimation): the light it brings back to x. `emitted`: an emitter its first
// segment reached, times its MIS weight against x's next event estimation; `beyond`: the rest (the sun and emitters the
// water scattered towards x, the sky or the cached light of a surface above across the surface, and the light of the
// surface in the water where it ends). Its legs share one loop (one copy of the code: four inlined copies ran each kind
// of vertex after the other in a wave): the first ends at a surface in the water, x3, which its cell lights (its
// diffuse lobe; its specular lobe from WaterHighlight and the cell's light beyond); where that cell does not know its
// light, x3 is shaded as ShadeHit shades a hit that continues (its next event estimation, a second leg in a cosine
// direction), which trains its cell, as a share of the known cells' waves do (kWaterHitTrainShare: their light stays
// the cell's): the cells only these walks reach (walls the camera does not see through the surface) learn their light
// that way. The second leg reads the cache at the first surface whose cell knows its light; the surfaces before it it
// shades as x3 (without training their cells) and goes on from, ended by the kernel's Russian roulette.
struct WaterWalk
{
    float3 beyond;
    float3 emitted;
};

WaterWalk TraceWaterWalk(IntegratorParams params, IndirectFrame q, float3 eye, float exposure, uint medium,
                         float3 origin, float3 direction, float pdf, float3 x, float3 n, bool lightTree, bool steady,
                         AIR_INOUT(uint) seed)
{
    bool nee = params.lightCount > 0u && (params.flags & (kFlagNoNee | kFlagFurnace)) == 0u;
    bool sunNee = HasSun(params.sky) && (params.flags & (kFlagNoNee | kFlagFurnace)) == 0u;
    WaterMedium water = LoadWaterMedium(medium, (params.flags & kFlagFurnace) != 0u);
    // The leg's throughput, its light beyond its first segment and the emitters that segment reached.
    float3 weight = float3(1.0f, 1.0f, 1.0f);
    float3 light = float3(0.0f, 0.0f, 0.0f);
    float3 emitted = float3(0.0f, 0.0f, 0.0f);
    uint legStart = 0u;
    // The vertex that drew `direction` and its density (0: the surface's reflection, which no estimation follows).
    float misPdf = pdf;
    float3 vertex = x;
    float3 vertexNormal = n;
    bool vertexTree = lightTree;
    // x3 where the second leg left it: the first leg's light and throughput there, x3's own light (its next event
    // estimation, its cell's light beyond where known), its BSDF towards the second leg and that leg's density.
    bool second = false;
    WaterWalk first;
    first.beyond = float3(0.0f, 0.0f, 0.0f);
    first.emitted = float3(0.0f, 0.0f, 0.0f);
    float3 firstWeight = float3(0.0f, 0.0f, 0.0f);
    float3 x3Light = float3(0.0f, 0.0f, 0.0f);
    float3 x3FCos = float3(0.0f, 0.0f, 0.0f);
    float x3Pdf = 1.0f;
    bool x3Known = false;
    uint x3Slot = kInvalidIndex;
    for (uint segment = 0u; segment < kWaterPathSegments; ++segment)
    {
        HitInfo hit = TraceClosest(origin, direction, 2u);
        float tEnd = hit.hit ? hit.t : 1e30f;
        float t = tEnd;
        float3 flight;
        bool scatters = WaterFreeFlight(water, tEnd, Rand(seed), t, flight);
        weight *= flight;
        if (scatters)
        {
            float3 p = origin + direction * t;
            bool tree = 2u < params.lightTreeBounces;
            float3 emitters;
            light += weight * WaterPointDirectLight(params, medium, water, p, direction, tree, seed, emitters);
            float3 next = SampleWaterPhase(water, direction, Rand2(seed));
            misPdf = WaterPhase(water, dot(direction, next));
            vertex = p;
            vertexNormal = float3(0.0f, 0.0f, 0.0f);
            vertexTree = tree;
            origin = p;
            direction = next;
            float survive = MaxComponent(weight) * 4.0f; // (the kernel's roulette)
            if (survive < 1.0f)
            {
                if (Rand(seed) >= survive)
                {
                    break;
                }
                weight /= survive;
            }
            continue;
        }
        if (!hit.hit)
        {
            break; // water without end
        }
        Surface s = LoadSurface(hit, direction, params, kSurfaceCoarse);
        if (s.waterIor > 0.0f)
        {
            if (s.waterFront)
            {
                break; // the surface of a body of water inside this one
            }
            // From below (the geometric normal faces the ray), the level surface, its waves left out: its foam
            // (chosen by the share it covers, Water.hlsli's diffuse layer), else its interface. Either goes on down or
            // takes the light from above `across` it, times `through`.
            float3 up = -s.geometricNormal;
            float3 across;
            float3 through;
            if (Rand(seed) < s.waterFoam)
            {
                WaterSurface foam;
                foam.ior = s.waterIor;
                foam.alpha = 0.0f;
                foam.foam = 1.0f;
                foam.foamColor = s.waterFoamColor;
                Frame frame = MakeFrame(up);
                float3 woLocal = ToLocal(frame, -direction);
                // The sun through the foam, as the kernel's vertex at the surface takes it from below: the foam's part
                // alone (the vertex before took the interface's in a straight line), which no leg counts.
                if (sunNee)
                {
                    float3 pAir = OffsetRayOrigin(s.position, up);
                    float3 wiSun = SampleSunDirection(params.sky, Rand2(seed));
                    float cosine = dot(wiSun, up);
                    float visible = cosine > 0.0f ? SunVisibility(pAir, wiSun, up, 2u) : 0.0f;
                    if (visible > 0.0f)
                    {
                        // One estimate after the other: the operands of * are unsequenced in C++.
                        float sunPass = visible * CloudSunTransmittance(params, pAir, wiSun, seed);
                        sunPass *= SunTransmittance(params, pAir, wiSun, seed);
                        light += weight * WaterFoamF(foam, woLocal, ToLocal(frame, wiSun)) * params.sky.sunRadiance *
                                 (cosine * sunPass * SunSolidAngle(params.sky));
                    }
                }
                // Then diffusely back down (as much as it reflects from below) or up into the air.
                float back = WaterFoamReflection(foam, false);
                bool down = Rand(seed) < back;
                float3 wiLocal = SampleCosineHemisphere(Rand2(seed));
                wiLocal.z = down ? -wiLocal.z : wiLocal.z;
                float3 scatter = WaterFoamF(foam, woLocal, wiLocal) * (kPi / (down ? back : 1.0f - back));
                if (down)
                {
                    weight *= scatter;
                    origin = OffsetRayOrigin(s.position, -up);
                    direction = ToWorld(frame, wiLocal);
                    misPdf = 0.0f;
                    continue;
                }
                across = ToWorld(frame, wiLocal);
                through = scatter;
            }
            else
            {
                float etap;
                bool refracts = RefractInterface(-direction, up, s.waterIor, etap, across);
                float reflectance = refracts ? FrDielectric(dot(-direction, up), s.waterIor) : 1.0f;
                if (Rand(seed) < reflectance)
                {
                    origin = OffsetRayOrigin(s.position, -up);
                    direction = reflect(direction, up);
                    misPdf = 0.0f;
                    continue;
                }
                // Across by the interface's Fresnel transmittance (chosen by it: weight 1), the radiance gaining
                // eta^2 into the water.
                through = float3(1.0f, 1.0f, 1.0f) * (s.waterIor * s.waterIor);
            }
            light += weight * through *
                     WaterLightAbove(params, q, eye, exposure, OffsetRayOrigin(s.position, up), across, seed);
            break;
        }
        if (any(s.emission))
        {
            float mis = 1.0f;
            if (nee && misPdf > 0.0f)
            {
                LightTriangle lightTriangle = LoadLight(s.lightIndex);
                float pmf = vertexTree ? LightTreePmf(s.lightIndex, vertex, vertexNormal) : lightTriangle.probability;
                mis = PowerHeuristic(misPdf,
                                     LightPdf(pmf, lightTriangle.area, hit.t, dot(-direction, s.geometricNormal)));
            }
            if (segment == legStart)
            {
                emitted += weight * s.emission * mis;
            }
            else
            {
                light += weight * s.emission * mis;
            }
        }
        if (steady)
        {
            Regularize(s.material, kWaterWalkRoughness);
        }
        // A surface in the water: x3, which ends the first leg, or a vertex past it. Lit by its cell where the cache
        // knows its light (its diffuse lobe by the cell's light, its specular lobe by its highlight and the cell's
        // light beyond), else shaded as ShadeHit shades a hit that continues: past x3 the walk goes on until it
        // reaches light the cache knows (read as none, a cell the cache had not learned darkened the walks after a
        // start, frame after frame, until the cells' light had come through their bounces one at a time). x3 trains
        // its cell where it continues, and in a share of the known cells' waves.
        float3 wo = -direction;
        float3 ng = s.geometricNormal;
        float distance = length(s.position - eye);
        CacheCell cell = WaterCacheLookup(q, s.position, ng, distance, Rand3(seed), kWaterPathCells);
        bool known = cell.total.w > 0.0f;
        if ((q.flags & kIndirectNoCache) != 0u)
        {
            break;
        }
        float3 diffuse;
        float3 specular;
        GuideAlbedos(s.material, saturate(dot(s.shadingNormal, wo)), diffuse, specular);
        float uTrain = WaveReadLaneFirst(Rand(seed));
        bool trains = !second && (!known || uTrain < kWaterHitTrainShare);
        float3 ns = dot(s.shadingNormal, wo) > 0.0f ? s.shadingNormal : ng;
        Frame frame = MakeFrame(ns);
        float3 woLocal = ToLocal(frame, wo);
        float3 ngLocal = ToLocal(frame, ng);
        float3 rayOrigin = OffsetRayOrigin(s.position, ng);
        bool tree = 2u < params.lightTreeBounces;
        float3 cached = float3(0.0f, 0.0f, 0.0f);
        if (known)
        {
            // x3 or a vertex past it whose cell knows its light: its diffuse lobe by the cell's light, its specular
            // lobe by its highlight and the cell's light beyond. Taken whole from the cell (its albedo times the light
            // arriving), a glossy tile's light had the sun's highlight in every direction: at x3 the pool's water read
            // 1.9% too bright, past it 1.6% more from above and 2.1% under the surface.
            float3 rest = diffuse * cell.total.xyz + specular * cell.beyond.xyz;
            cached = rest + WaterHighlight(params, medium, s, frame, woLocal, ngLocal, ng, ns, rayOrigin, tree, rest,
                                           seed);
            if (!trains)
            {
                light += weight * cached;
                break;
            }
        }
        WaterDirectLight direct =
            WaterHitDirectLight(params, medium, s, frame, woLocal, ngLocal, ng, ns, rayOrigin, tree, 1.0f, false,
                                seed);
        if (trains)
        {
            CacheKey x3Key = WaterCacheKey(q, CacheKeyAt(q, s.position, ng, distance, Rand3(seed)), kWaterPathCells);
            x3Slot = CacheInsert(q, x3Key);
            CacheAddSample(q, x3Slot, kCacheDirect, direct.irradiance, exposure, seed);
            // Its light: its cell's where it knows it (the second leg only trains it), else its next event estimation
            // and the second leg's light.
            x3Known = known;
            x3Light = known ? cached : direct.reflected;
        }
        else
        {
            light += weight * direct.reflected;
        }
        float3 wcLocal = SampleCosineHemisphere(Rand2(seed));
        float wcPdf = wcLocal.z * kInvPi;
        float3 wc = ToWorld(frame, wcLocal);
        if (!(wcPdf > 0.0f && dot(wc, ng) > 0.0f))
        {
            if (trains)
            {
                CacheAddSample(q, x3Slot, kCacheBeyond, float3(0.0f, 0.0f, 0.0f), exposure, seed); // below the surface
                light += weight * x3Light;
            }
            break;
        }
        float3 fCos = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, wcLocal).fCos;
        if (trains)
        {
            x3FCos = fCos;
            x3Pdf = wcPdf;
            first.beyond = light;
            first.emitted = emitted;
            firstWeight = weight;
            second = true;
            weight = float3(1.0f, 1.0f, 1.0f);
            light = float3(0.0f, 0.0f, 0.0f);
            emitted = float3(0.0f, 0.0f, 0.0f);
            legStart = segment + 1u;
        }
        else
        {
            weight *= fCos / wcPdf;
            float survive = MaxComponent(weight) * 4.0f; // (the kernel's roulette)
            if (survive < 1.0f)
            {
                if (Rand(seed) >= survive)
                {
                    break;
                }
                weight /= survive;
            }
        }
        misPdf = wcPdf;
        vertex = s.position;
        vertexNormal = ns;
        vertexTree = tree;
        origin = rayOrigin;
        direction = wc;
    }
    if (!second)
    {
        WaterWalk w;
        w.beyond = light;
        w.emitted = emitted;
        return w;
    }
    // The second leg trains x3's cell (the emitters its first segment reached are part of its direct light), and
    // brings x3 its light where the cell does not know it.
    if (CacheAddSample(q, x3Slot, kCacheBeyond, light, exposure, seed) && any(emitted > 0.0f))
    {
        CacheAddLight(x3Slot, kCacheEmitted, emitted, exposure, seed);
    }
    if (!x3Known)
    {
        x3Light += x3FCos * ((emitted + light) / x3Pdf);
    }
    first.beyond += firstWeight * x3Light;
    return first;
}

// The light beyond (irradiance / pi) on a surface in water of the given albedo at `origin`, the sun's on it `sun`,
// where no cell knows it: the open sky's mean through the water's surface, where nothing but water lies straight above
// (a pool under a roof glowed by it), and what of all the light there that surface returns from below (as
// WaterBodyReflectance has it over a bed). For the frame or two until the cells learn.
float3 WaterUnknownLight(IntegratorParams params, uint medium, float3 origin, float3 sun, float3 albedo)
{
    bool crossed;
    float3 open = WaterShadow(params, medium, origin, WaterUp(), WaterUp(), 1e30f, false, crossed);
    return (0.934f * open * params.sky.meanRadiance + sun) / (1.0f - 0.46f * saturate(albedo)) - sun;
}

// What the vertex in the water a camera's path ended at (WaterRefract.hlsl's record: `scatters`, a point of the medium
// at `position`, else the surface `hit`, reached along `direction`) sends back along that ray: its next event
// estimation (the kernel's, through the water and across its surface in straight lines) and the light beyond it. A
// point of the medium continues along the phase function (drawn by it: weight 1) every time and has no cell. A surface
// is shaded as ShadeHit shades a hit (the cell first, then whether it trains and continues): pathRoughness, the
// regularization the path's vertices before gave it; trainShare, the probability that it trains its cell; `first`: the
// camera's first surface (the camera in water), shaded with its details as the kernel's first surfaces are, its light
// beyond from a continuation every time, which reads the cache where it ends (as the GI's rays from the first surfaces
// do): its own cell is neither read nor trained. lightTree: whether the vertex's next event estimation chooses emitters
// with the light tree. `steady`: a surface behind water shown without a random choice, its light the sun's and what the
// cells around it know, the lamps' with it (kWaterSteadyCells), which only the vertices that train them sample. No
// denoiser smooths it: a random sample shown where no cell knew the light was a white dot, and a camera that turned or
// flew over a pool met a strip of them (WaterUnknownLight stands in).
WaterVertexLight WaterVertexShade(IntegratorParams params, IndirectFrame q, float3 eye, float exposure, bool scatters,
                                  float3 position, HitInfo hit, float3 direction, uint medium, float pathRoughness,
                                  bool lightTree, bool first, bool steady, float trainShare,
                                  AIR_INOUT(uint) seed)
{
    WaterVertexLight r;
    r.direct = float3(0.0f, 0.0f, 0.0f);
    r.directDiffuse = float3(0.0f, 0.0f, 0.0f);
    r.diffuse = float3(0.0f, 0.0f, 0.0f);
    r.specular = float3(0.0f, 0.0f, 0.0f);
    // The continuation: where it starts, the vertex's light tree point and normal, its density and the probability of
    // tracing it, and what the vertex makes of the light it brings, by lobe, per unit (its BSDF over the density).
    bool continues = true;
    bool always = true; // the light beyond comes from the continuation (else from the cell, which it trains)
    bool shows = true;  // what its random samples find counts at the pixel (`steady`: only in its cells)
    float3 origin = position;
    float3 wc = direction;
    float pdf = 1.0f;
    float continued = 1.0f;
    float3 x = position;
    float3 n = float3(0.0f, 0.0f, 0.0f);
    float3 diffuseWeight = float3(1.0f, 1.0f, 1.0f);
    float3 specularWeight = float3(0.0f, 0.0f, 0.0f);
    bool train = false;
    uint slot = kInvalidIndex;
    float3 lamps = float3(0.0f, 0.0f, 0.0f); // the emitters' light that goes into the cell's `beyond` (`steady`)
    if (scatters)
    {
        WaterMedium water = LoadWaterMedium(medium, (params.flags & kFlagFurnace) != 0u);
        float3 emitters;
        r.direct = WaterPointDirectLight(params, medium, water, position, direction, lightTree, seed, emitters);
        r.directDiffuse = emitters;
        wc = SampleWaterPhase(water, direction, Rand2(seed));
        pdf = WaterPhase(water, dot(direction, wc));
    }
    else
    {
        Surface s = LoadSurface(hit, direction, params, first || steady ? kSurfaceDetail : kSurfaceCoarse);
        Regularize(s.material, pathRoughness);
        float3 ng = s.geometricNormal;
        float3 wo = -direction;
        float3 ns = dot(s.shadingNormal, wo) > 0.0f ? s.shadingNormal : ng;
        Frame frame = MakeFrame(ns);
        float3 woLocal = ToLocal(frame, wo);
        float3 ngLocal = ToLocal(frame, ng);
        float3 rayOrigin = OffsetRayOrigin(s.position, ng);
        bool deep = first || (!steady && (q.flags & kIndirectCacheDeep) != 0u);
        bool cache = !first && (q.flags & kIndirectNoCache) == 0u;
        // The wave's choices, as ShadeHit makes them (every lane's probabilities stay the same).
        float uTrain = WaveReadLaneFirst(Rand(seed));
        float uContinue = WaveReadLaneFirst(Rand(seed));
        train = cache && uTrain < trainShare;
        CacheCell cell = (CacheCell)0;
        if (cache)
        {
            float distance = length(s.position - eye);
            distance = steady && train ? TrainingDistance(distance, seed) : distance;
            CacheKey air = CacheKeyAt(q, s.position, ng, distance, Rand3(seed));
            CacheKey key = WaterCacheKey(q, air, steady ? kWaterSteadyCells : kWaterCameraCells);
            slot = train ? CacheInsert(q, key) : CacheFind(key);
            if (slot != kInvalidIndex)
            {
                cell = CacheLoad(q, slot, key);
            }
        }
        bool known = cell.beyond.w >= kWaterLearnedSamples;
        float3 beyond = cell.beyond.xyz;
        if (steady && cache)
        {
            float4 around = CacheAround(q, s.position, ng, length(s.position - eye), kWaterSteadyCells);
            known = around.a > 0.0f;
            beyond = around.rgb;
        }
        shows = !steady || !cache;
        always = shows && (deep || (cache && !known));
        float training = steady && !known ? 1.0f : q.training;
        continued = always ? 1.0f : (cache ? saturate(trainShare) * training : 0.0f);
        continues = always || (train && uContinue < training);
        IntegratorParams lit = params;
        lit.lightCount = shows || continues ? params.lightCount : 0u;
        WaterDirectLight light = WaterHitDirectLight(lit, medium, s, frame, woLocal, ngLocal, ng, ns, rayOrigin,
                                                     lightTree, shows ? continued : 0.0f, first, seed);
        r.direct = shows ? light.reflected : light.sun;
        r.directDiffuse = light.diffuse;
        lamps = steady ? light.lamps : lamps;
        if (train)
        {
            CacheAddSample(q, slot, kCacheDirect, light.irradiance, exposure, seed);
        }
        if (!deep && (known || !shows))
        {
            float3 diffuseAlbedo;
            float3 specularAlbedo;
            GuideAlbedos(s.material, saturate(woLocal.z), diffuseAlbedo, specularAlbedo);
            if (!known)
            {
                beyond = WaterUnknownLight(params, medium, rayOrigin, light.irradiance - light.lamps,
                                           diffuseAlbedo + specularAlbedo);
            }
            r.diffuse = diffuseAlbedo * beyond;
            r.specular = specularAlbedo * beyond;
        }
        if (continues)
        {
            // The camera's first surface draws from its whole BSDF: a cosine ray that chanced on the narrow lobe of a
            // glazed tile weighed a hundred times the others, white dots all over a pool's floor that no denoiser took
            // out. The others draw a cosine, which is what their cells learn from.
            float3 wcLocal;
            if (first)
            {
                float uLobe = Rand(seed);
                BsdfSample bs = SampleSurfaceBsdf(s.material, woLocal, ngLocal, uLobe, Rand2(seed));
                wcLocal = bs.wi;
                pdf = bs.valid ? bs.pdf : 0.0f;
                diffuseWeight = bs.diffuseWeight;
                specularWeight = bs.weight - bs.diffuseWeight;
            }
            else
            {
                wcLocal = SampleCosineHemisphere(Rand2(seed));
                pdf = wcLocal.z * kInvPi;
                BsdfEval e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, wcLocal);
                diffuseWeight = pdf > 0.0f ? e.fCosDiffuse / pdf : float3(0.0f, 0.0f, 0.0f);
                specularWeight = pdf > 0.0f ? (e.fCos - e.fCosDiffuse) / pdf : float3(0.0f, 0.0f, 0.0f);
            }
            wc = ToWorld(frame, wcLocal);
            if (pdf > 0.0f && dot(wc, ng) > 0.0f)
            {
                origin = rayOrigin;
                x = s.position;
                n = ns;
            }
            else
            {
                continues = false;
                if (train)
                {
                    CacheAddSample(q, slot, kCacheBeyond, lamps, exposure, seed); // below it
                }
            }
        }
    }
    if (continues)
    {
        WaterWalk walk = TraceWaterWalk(params, q, eye, exposure, medium, origin, wc, pdf * continued, x, n, lightTree,
                                        steady, seed);
        // The emitters it reached as often as the vertex continues (their part of the light beyond the vertex, as the
        // kernel's signals take it); the rest where the cell does not give it.
        float3 brought = walk.emitted / continued + (always ? walk.beyond : float3(0.0f, 0.0f, 0.0f));
        brought = shows ? brought : float3(0.0f, 0.0f, 0.0f);
        r.diffuse += diffuseWeight * brought;
        r.specular += specularWeight * brought;
        // The emitters it reached count where next event estimation was weighed against it.
        float3 emitted = shows ? walk.emitted : float3(0.0f, 0.0f, 0.0f);
        float3 beyond = walk.beyond + lamps + (steady ? emitted : float3(0.0f, 0.0f, 0.0f));
        if (train && CacheAddSample(q, slot, kCacheBeyond, beyond, exposure, seed) && !steady && any(emitted > 0.0f))
        {
            CacheAddLight(slot, kCacheEmitted, emitted, exposure, seed);
        }
    }
    return r;
}

#endif
