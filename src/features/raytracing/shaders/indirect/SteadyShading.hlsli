// Hit shading without a random choice (docs/architecture.md §8.37): the light of what a mirror image shows, for pixels
// no denoiser smooths. The sun comes from its disc's centre (IntegratorParams::sunCentre) with one shadow ray, the
// light beyond from the world radiance cache's cells around the hit, blended by how near they lie instead of picked at
// random, and the emissive triangles' from cells of its own: one random point on them a frame, spread over the pixels
// by the mirror's filter, was a mosaic of squares that flashed.
//
// Include after IndirectCommon.hlsli (HitShading.hlsli).
#ifndef AIR_PT_STEADY_SHADING_HLSLI
#define AIR_PT_STEADY_SHADING_HLSLI

#include "MirrorLobe.hlsli"

// The samples a cell's light takes before it counts whole in a blend: a young cell's few samples show as a blotch.
static const float kSteadySamples = 8.0f;

// The least roughness of what a mirror image shows (Regularize), sharp and where the ripples smear it over the pixels
// around (MirrorSmear): of the sun's highlight on gilding one ray in hundreds brought a square of the filter's size,
// up to 30 times as bright as a white wall, that flashed. Wide, the highlight is about as bright as such a wall.
static const float kSteadyRoughness = 0.3f;
static const float kSteadyWideRoughness = 0.7f;

// The share of the mirror rays whose hits train the cells they meet.
static const float kSteadyTrainShare = 0.25f;

// The cells of the lamps' light on what a mirror image shows have keys of their own (WaterCacheKey): the air's know it
// only together with the sun's.
static const uint kSteadyLampCells = 0x534C4D50u;

// The cells of surfaces in the water have keys of their own, the air's (CacheKeyAt's) hashed again, each part from its
// own (a bucket's cells keep fingerprints independent of it): a cell across the water line mixed the light above it,
// the GI's, with the water's (the pool's walls under the sunlit coping read some 10% too bright, and the floor they
// light 3%).
CacheKey WaterCacheKey(IndirectFrame q, CacheKey air, uint salt)
{
    CacheKey k;
    k.bucket = Pcg(air.bucket ^ salt) & (q.buckets - 1u);
    k.fingerprint = Pcg(air.fingerprint ^ salt) | 1u;
    return k;
}

// The light beyond (CacheCell::beyond) around p on a surface of geometric normal n at `distance` from the camera: the
// cells CacheKeyAt's jitter picks among, the four nearest in the surface's plane at each of the two levels around the
// distance's, by their share. `salt`: the water's keys (WaterCacheKey; 0: the air's). a: 0 where they know too little
// of it to show, a random sample or two each.
float4 CacheBlend(IndirectFrame q, float3 p, float3 n, float distance, uint salt)
{
    float3 a = abs(n);
    uint axis = a.x >= a.y && a.x >= a.z ? 0u : (a.y >= a.z ? 1u : 2u);
    float level = clamp(log2(max(distance * q.cellScale, 1e-6f)), float(kCacheMinLevel), float(kCacheMaxLevel) - 1.0f);
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float weights = 0.0f;
    float found = 0.0f;
    for (uint i = 0u; i < 8u; ++i)
    {
        float upper = float(i >> 2u);
        float size = exp2(floor(level) + upper);
        float3 at = (p + q.originRest) / size;
        float2 place = (axis == 0u ? at.yz : (axis == 1u ? at.xz : at.xy)) - 0.5f;
        float2 corner = float2(i & 1u, (i >> 1u) & 1u);
        float2 part = lerp(1.0f - frac(place), frac(place), corner);
        float weight = part.x * part.y * (upper > 0.0f ? frac(level) : 1.0f - frac(level));
        // To the corner's cell's centre along the plane's two axes, and along the third as the surface runs there.
        float2 step = corner - frac(place);
        float3 offset = axis == 0u   ? float3(-(n.y * step.x + n.z * step.y) / n.x, step.x, step.y)
                        : axis == 1u ? float3(step.x, -(n.x * step.x + n.z * step.y) / n.y, step.y)
                                     : float3(step.x, step.y, -(n.x * step.x + n.y * step.y) / n.z);
        CacheKey key = CacheKeyAt(q, p + offset * size, n, size / q.cellScale, float3(0.5f, 0.5f, 0.5f));
        if (salt != 0u)
        {
            key = WaterCacheKey(q, key, salt);
        }
        uint slot = weight > 1e-3f ? CacheFind(key) : kInvalidIndex;
        if (slot != kInvalidIndex)
        {
            CacheCell cell = CacheLoad(q, slot, key);
            found += weight;
            weight *= saturate(cell.beyond.w / kSteadySamples);
            sum += weight * cell.beyond.xyz;
            weights += weight;
        }
    }
    return weights > 0.5f * found ? float4(sum / weights, weights) : float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// The steady cells train a level kFarCells times as large besides, in one of kFarCellsEvery trainings: where the camera
// turns, such a cell reaches from what it saw into what it sees now.
static const float kFarCells = 8.0f;
static const float kFarCellsEvery = 8.0f;

// The distance whose cell a training hit at `distance` from the camera trains (the SIMD wave's choice).
float TrainingDistance(float distance, inout uint seed)
{
    return WaveReadLaneFirst(Rand(seed)) * kFarCellsEvery < 1.0f ? distance * kFarCells : distance;
}

// CacheBlend, or where the cells of this distance know too little the cells of others: a camera that flies up to a
// surface or away from it meets new cells where the ones it leaves know the light, one that turns the far ones'.
float4 CacheAround(IndirectFrame q, float3 p, float3 n, float distance, uint salt)
{
    static const float kOthers[4] = {2.0f, 0.5f, 4.0f, kFarCells};
    float4 around = CacheBlend(q, p, n, distance, salt);
    for (uint i = 0u; i < 4u && around.a <= 0.0f; ++i)
    {
        around = CacheBlend(q, p, n, distance * kOthers[i], salt);
    }
    return around;
}

// The light (irradiance / pi) of the open sky at `p` over a surface of normal `n`, for the frame or two until a cell
// there knows its light: the sky's mean, as much of it as the surface faces, where nothing lies straight above. A
// random sample stood in, and showed as a white dot.
float3 OpenSkyLight(IntegratorParams params, float3 p, float3 n)
{
    return TraceVisible(p, float3(0.0f, 1.0f, 0.0f), 1e30f) ? (0.5f + 0.5f * n.y) * params.sky.meanRadiance
                                                            : float3(0.0f, 0.0f, 0.0f);
}

// The light (irradiance / pi) the emissive triangles give a surface at `p` of normals `ng` and `ns`, `distance` from
// the camera: that of the cells around, which the hits that `train` give a random point on them each; none where no
// cell knows it yet (without the cache the hit's own point's). With kIndirectOneBounce the surfaces' cells hold the
// lamps' part that a cosine ray finds (CacheBeyond), and this is the rest.
float3 SteadyLampLight(IntegratorParams params, IndirectFrame q, float3 p, float3 ng, float3 ns, float distance,
                       float exposure, bool train, inout uint seed)
{
    if (params.lightCount == 0u || (params.flags & (kFlagNoNee | kFlagFurnace)) != 0u)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float4 around = CacheAround(q, p, ng, distance, kSteadyLampCells);
    if (around.a > 0.0f && !train)
    {
        return around.rgb;
    }
    float3 origin = OffsetRayOrigin(p, ng);
    float3 wi;
    float dist;
    float continued = (q.flags & kIndirectOneBounce) != 0u ? 1.0f : 0.0f;
    float3 lamp = WaterLampLight(params, origin, ns, 1u < params.lightTreeBounces, continued, seed, wi, dist);
    lamp *= any(lamp > 0.0f) ? PaneFilter(params.flags, origin, wi, dist) : float3(1.0f, 1.0f, 1.0f);
    if ((q.flags & kIndirectNoCache) != 0u)
    {
        return lamp;
    }
    float at = TrainingDistance(distance, seed);
    uint slot = CacheInsert(q, WaterCacheKey(q, CacheKeyAt(q, p, ng, at, Rand3(seed)), kSteadyLampCells));
    CacheAddSample(q, slot, kCacheDirect, float3(0.0f, 0.0f, 0.0f), exposure, seed); // (puts it on the list)
    CacheAddSample(q, slot, kCacheBeyond, lamp, exposure, seed);
    return around.rgb;
}

// The light a surface `s` that a mirror image shows sends back along `direction`, the ray that found it, its emission
// with it; `known`: the cells around it know the light beyond (else OpenSkyLight stands in); `sunlight`: the sun's
// part. `train`: whether the hit trains the lamps' cells.
float3 SteadyHitLight(IntegratorParams params, IndirectFrame q, float3 eye, float exposure, Surface s, float3 direction,
                      bool train, out bool known, out HitLight sunlight, inout uint seed)
{
    float3 ng = s.geometricNormal;
    float3 wo = -direction;
    float3 ns = dot(s.shadingNormal, wo) > 0.0f ? s.shadingNormal : ng;
    Frame frame = MakeFrame(ns);
    float3 woLocal = ToLocal(frame, wo);
    float distance = length(s.position - eye);
    IntegratorParams sun = params;
    sun.sunCentre = true;
    sun.lightCount = 0u;
    sunlight = HitDirectLight(sun, s, frame, woLocal, ToLocal(frame, ng), ng, OffsetRayOrigin(s.position, ng), 0.0f,
                              seed);
    float3 lamps = SteadyLampLight(params, q, s.position, ng, ns, distance, exposure, train, seed);
    float4 around = CacheAround(q, s.position, ng, distance, 0u);
    known = around.a > 0.0f || (q.flags & kIndirectNoCache) != 0u;
    float3 beyond = known ? around.rgb : OpenSkyLight(params, OffsetRayOrigin(s.position, ng), ng);
    float3 diffuse;
    float3 specular;
    GuideAlbedos(s.material, saturate(woLocal.z), diffuse, specular);
    return s.emission + sunlight.reflected + (diffuse + specular) * (lamps + beyond);
}

// Trains the cell of the surface `at` a mirror ray along `direction` found, by the reflections' hit shading
// (HitShading.hlsli) with the sun's light there, `sunlight`, as the image has it: neither ray is traced again.
void SteadyTrain(FrameData f, IndirectFrame q, uint2 pixel, Surface at, float3 direction, HitLight sunlight,
                 inout uint seed)
{
    IntegratorParams params = MakeParams(f);
    IntegratorParams rest = params;
    rest.sky.sunRadiance = float3(0.0f, 0.0f, 0.0f);
    HitShade s = ShadeSurface(rest, q, f.camera.position.xyz, f.exposure, at, direction, sunlight, 0u, 1.0f, seed);
    if (s.continues)
    {
        IndirectContinuation c;
        c.position = s.continuePosition;
        c.texel = pixel.x | (pixel.y << 16);
        c.normal = s.continueNormal;
        c.continued = s.continued;
        c.direction = IndirectPackUnit(s.continueDirection);
        c.geometricNormal = IndirectPackUnit(s.continueGeometricNormal);
        c.slot = s.continueSlot;
        float3 none = float3(0.0f, 0.0f, 0.0f);
        IndirectPackFactors(c, none, none, none, 0u); // (it shows nowhere)
        float3 unused;
        float3 unused1;
        ContinuationLight(f, q, params, c, kStreamReflectContinue, unused, unused1);
    }
}

// What the mirror ray of a pixel shows at its hit (radiance at the ray's origin, the air between with it), its textures
// over the mirrored pixel's footprint: the pixel's cone over the camera's way to the mirror (`before`, metres) and the
// ray's, widened over the ray's by `spread`, half the lobe's, the share of the ray, one of 16. Water shows the sky once
// more (OceanReflectedWater). Of other surfaces a share of the rays trains the cells with the reflections' own
// estimate, and all where no cell around knows its light yet. `smear`: how far the filter spreads the image there
// (MirrorSmear).
float3 SteadyMirrorHit(FrameData f, IndirectFrame q, IntegratorParams params, uint2 pixel, float3 origin,
                       float3 direction, HitInfo hit, float before, float spread, float smear, inout uint seed)
{
    IntegratorParams cone = params;
    cone.pixelSpread = 1.0f;
    HitInfo wide = hit;
    wide.t = max(params.pixelSpread * (before + hit.t) + spread * hit.t, 1e-6f);
    Surface s = LoadSurface(wide, direction, cone, kSurfaceDetail);
    if (IsSeaFieldHit(LoadInstance(hit.instance), hit.primitive))
    {
        s.position = origin + direction * hit.t; // (the waves averaged over the cone lie elsewhere)
    }
    float3 pass = PaneFilter(params.flags, origin, direction, hit.t);
    float3 light;
#if AIR_PT_WATER
    if (s.water != kInvalidIndex)
    {
        light = OceanReflectedWater(params, s, direction, spread) * pass;
    }
    else
#endif
    {
        s.material.mirror = 0u;
        Regularize(s.material, lerp(kSteadyRoughness, kSteadyWideRoughness, smear));
        bool train = WaveReadLaneFirst(Rand(seed)) < kSteadyTrainShare; // the SIMD wave's choice, as HitShading.hlsli's
        bool known;
        HitLight sunlight;
        light = SteadyHitLight(params, q, f.camera.position.xyz, f.exposure, s, direction, train, known, sunlight,
                               seed) * pass;
        if (train || !known)
        {
            SteadyTrain(f, q, pixel, s, direction, sunlight, seed);
        }
    }
    Aerial air = AerialPerspective(params.sky, direction, hit.t);
    return air.inscatter + air.transmittance * light;
}

// The image of what the water at `pixel` mirrors, for WaterMirrorFilter.hlsl: rgb the light its ray brings, exposed;
// a: 1 + how many pixels wide the ripples smear it there along the sight, negative where the ray met a thing.
// `direction`: the mirror ray's about the facet the pixel resolves, from `origin`, `before` metres from the camera;
// `spread`: the angle the slopes it averages away turn the ray by, of which the ray takes the pixel's own turn
// (MirrorLobe.hlsli). One that leaves for the sky brings the sky over the whole lobe instead (OceanSky): smooth
// already, and the sun's glitter in it. `ng`: the surface's normal.
float4 MirrorImage(FrameData f, IndirectFrame q, IntegratorParams params, uint2 pixel, float3 origin,
                   float3 direction, float before, float spread, float3 ng, inout uint seed)
{
    float3 view = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(f.width, f.height));
    float cosine = saturate(-dot(view, normalize(direction - view))); // the facet's between the two
    float3 ray = MirrorRay(view, direction, ng, spread, pixel.x, pixel.y);
    gSeaSide = ng.y < 0.0f ? -1.0f : 1.0f;
    HitInfo hit = TraceClosest(origin, ray, 1u);
    gSeaSide = 0.0f;
    float width = MirrorWidth(spread * MirrorSeenShare(0.5f * spread, cosine), before, hit.hit ? hit.t : 1e9f,
                              params.pixelSpread);
    float3 light;
    if (hit.hit)
    {
        light = SteadyMirrorHit(f, q, params, pixel, origin, ray, hit, before, 0.5f * spread, MirrorSmear(width),
                                seed);
    }
    else
    {
        light = OceanSky(params, origin, direction, spread) * PaneFilter(params.flags, origin, direction, 1e30f);
    }
    light = min(light * f.exposure, 65504.0f); // the largest finite half float
    width = 1.0f + min(width, 64.0f);
    return all(isfinite(light)) ? float4(light, hit.hit ? -width : width) : float4(0.0f, 0.0f, 0.0f, 0.0f);
}

#endif
