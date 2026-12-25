// Hit shading of the hybrid's rays (docs/architecture.md §8.35): what a ray leaving a first surface (the GI's, the
// reflections', the water's refraction) finds, as the light that leaves its hit towards the ray's origin. Built from
// the kernel's own functions, as TracePath composes them at a vertex after the first: the surface (LoadSurface, the
// coarse textures; regularized by the first surface's lobe), its next event estimation (one emissive triangle from
// the light tree, or the alias table beyond lightTreeBounces, and a direction in the sun's disc through the clouds,
// each with a shadow ray: TraceVisible, SunVisibility, LightTransmittance, CloudSunTransmittance, SunTransmittance),
// the BSDF (EvaluateSurfaceBsdf) and the sky and clouds a miss sees (EscapeRadiance).
//
// The hit's emission is left out unless asked for (kHitEmission): the first surface's direct light already holds
// what the first surface sees of the emitters (next event estimation and its BSDF sample's MIS, or ReSTIR DI), and
// likewise the sun's disc a miss sees. The light beyond the hit comes from the world radiance cache (WorldCache.hlsli):
// the hit's albedos (the split sum's, GuideAlbedos) times the cell's `beyond`, as if the hit reflected it diffusely.
// Where the cell is new, or for a share of the hits (the hits that train their cell, times IndirectFrame::training), a
// continuation in a cosine direction trains the cell (the hit's next event estimation and the emitters the
// continuation reaches make its direct light, what the continuation finds beyond them, the cache's `total` where it
// lands or the sky, its `beyond` sample), and where the cell does not know its light yet the continuation's light
// shades the hit instead. With kHitDeep every hit continues and the cache is read one bounce later, at the
// continuation's hit. The hit returns its continuation instead of tracing it (HitShade::continues): the GI queues it
// for IndirectContinue.hlsl (a few lanes continuing held up whole waves) and traces it itself past the queue's capacity
// and with indirectDefer=0, the reflections at their pass's end (IndirectCommon.hlsli's ContinuationLight). With
// kIndirectCoarseFallback a hit that does not train, in a cell that does not know its light yet, takes a coarser cell's
// light instead of continuing.
//
// The hit's direct light weighs next event estimation against the continuation by the power heuristic, as TracePath
// weighs it against the BSDF's sample, with the continuation's density times the probability that the hit traces one
// (a strategy taken by chance counts as often as it is taken). Light sampling alone (weight 1) let a point next to a
// small bright emitter (many_lights' LEDs on the floor) draw rare samples of unbounded value, which the half floats of
// the passes' light and the cache's fixed point clipped: 19% of many_lights' GI was lost. The continuation, taken
// with that probability, carries that light at a bounded weight.
//
// Include after Integrator.hlsli (with SceneAccess.hlsli's hooks and an inline TraceClosest) and WorldCache.hlsli.
#ifndef AIR_PT_HIT_SHADING_HLSLI
#define AIR_PT_HIT_SHADING_HLSLI

#include "WorldCache.hlsli"
#include "air/renderer/shader/GlassRays.hlsli"

AIR_CONST uint kHitEmission = 1u; // add the hit's own emission
AIR_CONST uint kHitDeep = 2u;     // continue from every hit, read the cache at the continuation's hit

struct HitShade
{
    float3 radiance; // leaving the hit towards the ray's origin, or the sky's along the ray
    float distance;  // to the hit; kMissReflectionDistance where the ray left the scene
    bool hit;
#ifdef AIR_PT_HIT_SAMPLE
    // The hit as the GI's reuse takes it (IndirectGi.hlsli defines AIR_PT_HIT_SAMPLE for IndirectGiSamples.hlsl): its
    // geometric normal (facing the ray's origin), and whether its material (as regularized) is rough enough for its
    // light to be taken towards other points than the ray's origin (RoughEnough). Left out for the other callers:
    // unused, it still changed their compiled code, and the rounding of their light with it.
    float3 normal;
    bool shifts;
#endif
    // The hit's own emission (zero but on an emitter's front), added to radiance only with kHitEmission, with its
    // triangle in the light list and the cosine there: a caller weighs it against next event estimation.
    float3 emission;
    uint lightIndex;
    float lightCos;
    // The continuation the hit asks for instead of tracing it (radiance leaves out what it brings; the caller makes it
    // an IndirectContinuation): TraceContinuation's arguments (its origin is the hit's point moved off the surface
    // along the geometric normal), the BSDF's cosine-weighted value in its direction, the probability that the hit
    // continued (its weight against next event estimation), kContinue* (whether the light beyond comes from it, the cell
    // not knowing its own) and the cell it trains (kInvalidIndex: none).
    bool continues;
    float3 continuePosition;
    float3 continueGeometricNormal;
    float3 continueDirection;
    float3 continueNormal;
    float3 continueWeight;
    float continued;
    uint continueFlags;
    uint continueSlot;
};

// The hit's direct light by next event estimation: what it reflects towards wo, and its irradiance / pi (a white
// diffuse surface's light: the cache's `direct` sample), both weighed against the continuation.
struct HitLight
{
    float3 reflected;
    float3 irradiance;
};

// What a cosine continuation from a hit finds: the light that is not straight from the emitters and the sun (the
// cache's `beyond` sample), and the emission and sun it reaches times their MIS weights against next event estimation.
struct HitContinuation
{
    float3 beyond;
    float3 emitted;
};

// One emissive triangle and the sun, each with a shadow ray (TracePath's next event estimation at a vertex after the
// first), weighed against a cosine continuation from the hit taken with probability `continued` (0: weight 1).
HitLight HitDirectLight(IntegratorParams params, Surface s, Frame frame, float3 woLocal, float3 ngLocal, float3 ng,
                        float3 rayOrigin, float continued, AIR_INOUT(uint) seed)
{
    HitLight h;
    h.reflected = float3(0.0f, 0.0f, 0.0f);
    h.irradiance = float3(0.0f, 0.0f, 0.0f);
    bool useNee = params.lightCount > 0u && (params.flags & kFlagNoNee) == 0u && (params.flags & kFlagFurnace) == 0u;
    bool sunNee = HasSun(params.sky) && (params.flags & (kFlagNoNee | kFlagFurnace)) == 0u;
    if (useNee)
    {
        float uLight = Rand(seed);
        float uAlias = Rand(seed);
        float2 uPoint = Rand2(seed);
        LightTriangle light = LoadLight(0u); // the list has an entry even without lights
        float pmf = 0.0f;
        if (1u < params.lightTreeBounces) // the hit is the path's second vertex
        {
            LightChoice choice = SampleLightTree(s.position, frame.n, uLight);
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
        float3 lightPoint = light.p0 + light.e1 * b.x + light.e2 * b.y;
        float3 toLight = lightPoint - rayOrigin;
        float dist = length(toLight);
        float3 wi = toLight / dist;
        float3 lightNormal = normalize(cross(light.e1, light.e2));
        float cosLight = dot(-wi, lightNormal);
        float3 wiLocal = ToLocal(frame, wi);
        if (pmf > 0.0f && cosLight > 0.0f && dot(wi, ng) > 0.0f && wiLocal.z > 0.0f)
        {
            float lightPdf = LightPdf(pmf, light.area, dist, cosLight);
            if (lightPdf > 0.0f && TraceVisible(rayOrigin, wi, dist * (1.0f - 1e-4f)))
            {
                float3 arriving =
                    light.radiance * (LightTransmittance(params, light, rayOrigin, wi, dist, seed) / lightPdf);
                arriving *= PaneFilter(params.flags, rayOrigin, wi, dist);
                BsdfEval e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, wiLocal);
                float weight = PowerHeuristic(lightPdf, continued * wiLocal.z * kInvPi);
                h.reflected += e.fCos * arriving * weight;
                h.irradiance += arriving * (wiLocal.z * kInvPi * weight);
            }
        }
    }
    if (sunNee)
    {
        float sunPdf = 1.0f / SunSolidAngle(params.sky);
        float3 wi = params.sunCentre ? params.sky.sunDirection : SampleSunDirection(params.sky, Rand2(seed));
        float3 wiLocal = ToLocal(frame, wi);
        // Through a thin leaf from behind (Surface::translucency), as TracePath adds it: diffuse transmission, which
        // no continuation samples (weight 1), and not the cell's irradiance (the cache keeps the lit side's light).
        bool through = dot(wi, ng) <= 0.0f && s.translucency > 0.0f;
        if ((dot(wi, ng) > 0.0f && wiLocal.z > 0.0f) || through)
        {
            float3 sunOrigin = through ? OffsetRayOrigin(s.position, -ng) : rayOrigin;
            float visible = SunVisibility(sunOrigin, wi, through ? -ng : ng, 1u);
            if (visible > 0.0f)
            {
                // One estimate after the other: the operands of * are unsequenced in C++.
                float transmittance = visible * CloudSunTransmittance(params, sunOrigin, wi, seed);
                transmittance *= SunTransmittance(params, sunOrigin, wi, seed);
                float3 arriving = params.sky.sunRadiance * (transmittance / sunPdf);
                arriving *= PaneFilter(params.flags, sunOrigin, wi, 1e30f);
                if (through)
                {
                    float mu = abs(dot(wi, s.shadingNormal));
                    h.reflected += LeafTransmittance(s.material, s.translucency, mu) * (kInvPi * mu) * arriving;
                }
                else
                {
                    BsdfEval e = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, wiLocal);
                    float weight = PowerHeuristic(sunPdf, continued * wiLocal.z * kInvPi);
                    h.reflected += e.fCos * arriving * weight;
                    h.irradiance += arriving * (wiLocal.z * kInvPi * weight);
                }
            }
        }
    }
    return h;
}

// What comes through a thin leaf of the light beyond, taken to be as much behind it as its cell knows on this side.
float3 CachedThroughLeaf(Surface s, CacheCell cell)
{
    return s.translucency > 0.0f && cell.beyond.w > 0.0f
               ? LeafTransmittance(s.material, s.translucency, 2.0f / 3.0f) * cell.beyond.xyz
               : float3(0.0f, 0.0f, 0.0f);
}

// The cached light a surface reflects: its albedos times its cell's fast total (CacheCell; CacheLookup: the other
// level's cell where its own does not know it yet), 0 where neither knows it.
float3 CachedReflection(IndirectFrame q, Surface s, float3 direction, float3 eye, AIR_INOUT(uint) seed)
{
    if ((q.flags & kIndirectNoCache) != 0u)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    CacheCell cell = CacheLookup(q, s.position, s.geometricNormal, length(s.position - eye), Rand3(seed));
    float3 diffuse;
    float3 specular;
    GuideAlbedos(s.material, saturate(dot(s.shadingNormal, -direction)), diffuse, specular);
    return (diffuse + specular) * cell.total.xyz + CachedThroughLeaf(s, cell);
}

// The light of the cell at p where its own (CacheKeyAt's jitter u, the same) does not know it yet: the cell at the
// other of the two levels u picks between at this distance, else the next coarser one (kIndirectCoarseFallback).
CacheCell CacheLookupCoarser(IndirectFrame q, float3 p, float3 n, float distance, float3 u)
{
    float level = log2(max(distance * q.cellScale, 1e-6f));
    float other = u.x < 1.0f - frac(level) ? 0.99999f : 0.0f; // the upper level where u picked the lower, and back
    CacheCell cell = (CacheCell)0;
    [unroll]
    for (uint attempt = 0u; attempt < 2u; ++attempt)
    {
        // Twice the distance: one level up from u's own pick.
        CacheKey key = CacheKeyAt(q, p, n, attempt == 0u ? distance : 2.0f * distance,
                                  float3(attempt == 0u ? other : u.x, u.y, u.z));
        uint slot = CacheFind(key);
        if (slot != kInvalidIndex)
        {
            cell = CacheLoad(q, slot, key);
            if (cell.beyond.w > 0.0f)
            {
                break;
            }
        }
    }
    return cell;
}

// The weight of the emitter `lightIndex` that a ray of density `pdf` from the hit at x2 (normal n2) meets at `distance`
// with cosine `lightCos` there, against that hit's light sampling: whole where it samples none.
float HitEmitterWeight(IntegratorParams params, uint lightIndex, float pdf, float3 x2, float3 n2, float distance,
                       float lightCos)
{
    if (params.lightCount == 0u || (params.flags & (kFlagNoNee | kFlagFurnace)) != 0u)
    {
        return 1.0f;
    }
    LightTriangle light = LoadLight(lightIndex);
    float pmf = 1u < params.lightTreeBounces ? LightTreePmf(lightIndex, x2, n2) : light.probability;
    return PowerHeuristic(pdf, LightPdf(pmf, light.area, distance, lightCos));
}

// A cosine continuation from the hit at x2 (normal n2, the shading normal) along `direction`; `pdf`: its density times
// the probability that the hit traces it (the continuation's weight against next event estimation).
HitContinuation TraceContinuation(IntegratorParams params, IndirectFrame q, float3 eye, float3 origin,
                                  float3 direction, float pdf, float3 x2, float3 n2, AIR_INOUT(uint) seed)
{
    HitContinuation c;
    c.beyond = float3(0.0f, 0.0f, 0.0f);
    c.emitted = float3(0.0f, 0.0f, 0.0f);
    HitInfo hit = TraceClosest(origin, direction, 2u);
    float3 pass = PaneFilter(params.flags, origin, direction, hit.hit ? hit.t : 1e30f);
    bool cloudMaps = (params.flags & kFlagCloudMaps) != 0u;
    if (!hit.hit || (params.clouds.enabled != 0u && origin.y > params.clouds.bottom && !cloudMaps))
    {
        Escape escape = EscapeRadiance(params, origin, direction, hit.hit ? hit.t : 1e30f, false, seed);
        if (!hit.hit || !escape.surface)
        {
            c.beyond = escape.rest * pass;
            if (HasSun(params.sky) && (params.flags & (kFlagNoNee | kFlagFurnace)) == 0u)
            {
                c.emitted = pass * escape.sun * PowerHeuristic(pdf, 1.0f / SunSolidAngle(params.sky));
            }
            return c;
        }
    }
    Surface s = LoadSurface(hit, direction, params, kSurfaceHit);
    if (any(s.emission))
    {
        float weight =
            HitEmitterWeight(params, s.lightIndex, pdf, x2, n2, hit.t, dot(-direction, s.geometricNormal));
        c.emitted = pass * s.emission * weight;
    }
    c.beyond = pass * CachedReflection(q, s, direction, eye, seed);
    return c;
}

// The light a cell takes as the light beyond it from a cosine ray that left it with probability 1. With
// kIndirectOneBounce the emitters and the sun the ray reached are in it, by their weight against next event estimation:
// no ray of a hit's own carries that part, and what its cell shows (CacheCell::beyond) must.
float3 CacheBeyond(IndirectFrame q, HitContinuation c)
{
    return (q.flags & kIndirectOneBounce) != 0u ? c.beyond + c.emitted : c.beyond;
}

// Adds the light a hit's continuation brought to its cell `slot` (kInvalidIndex: none).
void CacheAddContinuation(IndirectFrame q, uint slot, HitContinuation c, float exposure, AIR_INOUT(uint) seed)
{
    if (CacheAddSample(q, slot, kCacheBeyond, CacheBeyond(q, c), exposure, seed) && any(c.emitted > 0.0f))
    {
        CacheAddLight(slot, kCacheEmitted, c.emitted, exposure, seed);
    }
}

// Shades the surface `s` a ray along `direction` found, as ShadeHit has it, without the ray's length and the panes in
// front. `lit`: direct light the caller found there already (weight 1, `params` without its source), else 0.
HitShade ShadeSurface(IntegratorParams params, IndirectFrame q, float3 eye, float exposure, Surface s,
                      float3 direction, HitLight lit, uint flags, float trainShare, AIR_INOUT(uint) seed)
{
    HitShade r = (HitShade)0;
    r.hit = true;
    r.continueSlot = kInvalidIndex;
#ifdef AIR_PT_HIT_SAMPLE
    r.normal = s.geometricNormal;
    r.shifts = RoughEnough(s.material.roughness, s.material.metallic);
#endif
    r.emission = s.emission;
    r.lightIndex = s.lightIndex;
    r.lightCos = dot(-direction, s.geometricNormal);
    if ((flags & kHitEmission) != 0u)
    {
        r.radiance += s.emission;
    }
    float3 ng = s.geometricNormal;
    float3 wo = -direction;
    float3 ns = dot(s.shadingNormal, wo) > 0.0f ? s.shadingNormal : ng;
    Frame frame = MakeFrame(ns);
    float3 woLocal = ToLocal(frame, wo);
    float3 ngLocal = ToLocal(frame, ng);
    float3 rayOrigin = OffsetRayOrigin(s.position, ng);
    bool deep = (flags & kHitDeep) != 0u;

    // The cell first: whether it knows its light decides how likely a continuation is, which weighs the direct light.
    // Whether the hit trains and continues is the wave's choice, not each lane's (every lane's probabilities stay the
    // same): a lane that trains or continues alone holds the others of its wave as long (at rate 1 one hit in 16
    // continues, and 87% of the waves of 32 had one).
    bool cache = (q.flags & kIndirectNoCache) == 0u;
    bool oneBounce = cache && !deep && (q.flags & kIndirectOneBounce) != 0u;
    float uTrain = WaveReadLaneFirst(Rand(seed));
    float uContinue = WaveReadLaneFirst(Rand(seed));
    bool train = cache && uTrain < trainShare;
    uint slot = kInvalidIndex;
    CacheCell cell = (CacheCell)0;
    float3 jitter = float3(0.0f, 0.0f, 0.0f); // the cell's (CacheKeyAt), which a coarser cell's lookup takes too
    if (cache)
    {
        jitter = Rand3(seed);
        CacheKey key = CacheKeyAt(q, s.position, ng, length(s.position - eye), jitter);
        slot = train ? CacheInsert(q, key) : CacheFind(key);
        if (slot != kInvalidIndex)
        {
            cell = CacheLoad(q, slot, key);
        }
    }
    bool known = cell.beyond.w > 0.0f;
    // A hit that does not train, in a cell that does not know its light yet: a coarser cell's light, where one knows
    // it, instead of a continuation of its own (kIndirectCoarseFallback); every such hit where none continues.
    if (cache && !known && (!train || oneBounce) && !deep && (q.flags & kIndirectCoarseFallback) != 0u)
    {
        cell = CacheLookupCoarser(q, s.position, ng, length(s.position - eye), jitter);
        known = cell.beyond.w > 0.0f;
    }
    // Every hit continues where the light beyond must come from the continuation; else a share of the training hits,
    // for the cache. The probability of a continuation weighs the direct light. With kIndirectOneBounce only a frame
    // that starts afresh has any (kIndirectFresh): the cells' own rays bring the light beyond, and the emitters' part
    // that the direct light leaves to a continuation (CacheAddContinuation), as if every hit had one.
    bool always = deep || (cache && !known && (!oneBounce || (q.flags & kIndirectFresh) != 0u));
    float continued = always || oneBounce ? 1.0f : (cache ? saturate(trainShare) * q.training : 0.0f);
    bool continues = always || (train && !oneBounce && uContinue < q.training);

    HitLight light = HitDirectLight(params, s, frame, woLocal, ngLocal, ng, rayOrigin, continued, seed);
    light.reflected += lit.reflected;
    light.irradiance += lit.irradiance;
    r.radiance += light.reflected;
    if (train)
    {
        CacheAddDirect(q, slot, light.irradiance, exposure, s.position, ng, seed);
    }
    if (!deep && known)
    {
        float3 diffuse;
        float3 specular;
        GuideAlbedos(s.material, saturate(woLocal.z), diffuse, specular);
        r.radiance += (diffuse + specular) * cell.beyond.xyz + CachedThroughLeaf(s, cell);
    }
    if (continues)
    {
        float3 wcLocal = SampleCosineHemisphere(Rand2(seed));
        float pdf = wcLocal.z * kInvPi;
        float3 wc = ToWorld(frame, wcLocal);
        if (pdf > 0.0f && dot(wc, ng) > 0.0f)
        {
            r.continues = true;
            r.continuePosition = s.position;
            r.continueGeometricNormal = ng;
            r.continueDirection = wc;
            r.continueNormal = ns;
            r.continueWeight = EvaluateSurfaceBsdf(s.material, woLocal, ngLocal, wcLocal).fCos;
            r.continueFlags = always ? kContinueBeyond : 0u;
            if (s.translucency > 0.0f)
            {
                // As above: behind a thin leaf it is taken to be as light as on this side.
                float3 through = LeafTransmittance(s.material, s.translucency, wcLocal.z) * pdf;
                r.continueWeight += through;
                float share = Luminance(through) / max(Luminance(r.continueWeight), 1e-30f);
                r.continueFlags |= uint(saturate(share) * 255.0f + 0.5f) << kContinueLeafShift;
            }
            r.continued = continued;
            r.continueSlot = train ? slot : kInvalidIndex;
        }
        else if (train)
        {
            CacheAddSample(q, slot, kCacheBeyond, float3(0.0f, 0.0f, 0.0f), exposure, seed); // below the surface: none
        }
    }
    return r;
}

// Traces a ray from a first surface and shades what it finds. pathRoughness: the regularization the hit's lobes get
// (IntegratorParams::regularization times the first surface's lobe's roughness, 1 for a diffuse one); trainShare: the
// probability that the hit trains its cell; eye: the camera's position (the cache's cells grow with the distance from
// it); exposure: FrameData::exposure.
HitShade ShadeHit(IntegratorParams params, IndirectFrame q, float3 eye, float exposure, float3 origin,
                  float3 direction, float pathRoughness, uint flags, float trainShare, AIR_INOUT(uint) seed)
{
    HitShade r = (HitShade)0;
    r.distance = kMissReflectionDistance;
    r.continueSlot = kInvalidIndex;
    HitInfo hit = TraceClosest(origin, direction, 1u);
    float3 pass = PaneFilter(params.flags, origin, direction, hit.hit ? hit.t : 1e30f);
    bool cloudMaps = (params.flags & kFlagCloudMaps) != 0u;
    if (!hit.hit || (params.clouds.enabled != 0u && origin.y > params.clouds.bottom && !cloudMaps))
    {
        Escape escape = EscapeRadiance(params, origin, direction, hit.hit ? hit.t : 1e30f, false, seed);
        if (!hit.hit || !escape.surface)
        {
            r.radiance = escape.rest * pass;
            return r;
        }
    }
    Surface s = LoadSurface(hit, direction, params, kSurfaceHit);
    Regularize(s.material, pathRoughness);
    r = ShadeSurface(params, q, eye, exposure, s, direction, (HitLight)0, flags, trainShare, seed);
    r.distance = hit.t;
    // Attenuate the segment to the receiver once. The world cache stores light *at*
    // this hit and can be queried from either side of the pane.
    r.radiance *= pass;
    r.emission *= pass;
    r.continueWeight *= pass;
    return r;
}

#endif
