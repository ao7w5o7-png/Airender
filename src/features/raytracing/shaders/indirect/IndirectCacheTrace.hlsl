// air-shader-target: cs_6_6
// Indirect.CacheTrace (HybridIndirectSettings::cacheOwnRays, docs/architecture.md §8.35): the world
// radiance cache's young cells trace rays of their own. A cell trained this frame (on the frame's list) whose slow mean
// of the light beyond (CacheCell::beyond) holds fewer than IndirectFrame::ownSamples samples traces
// IndirectFrame::ownRays cosine rays from the point the first hit that trained it found (kCachePoint), each shaded as a
// continuation is (TraceContinuation: the sky, or the cache's light where it lands), into the cell's own sums
// (kCacheOwn), which the update folds into its slow mean beside the hits' continuations. Those come as often as hits
// land in the cell and continue (a share of them): a cell new where the camera turned learned its light from a few over
// many frames, and its noise showed through every hit that read it; its own rays come at a rate per cell until it knows
// its light. Only the light beyond: the direct light (with the emitters the continuations reach, weighed against next
// event estimation by the hits' probability of a continuation) stays the hits'. Where no hit continues
// (kIndirectOneBounce) the cells that know their light trace too, by the hits that trained them this frame, and those
// emitters are in their light beyond (CacheBeyond). A cell asked for (CacheAsk) traces every
// frame, along directions that fill the hemisphere evenly from frame to frame: what asks shows it with no other noise,
// and no hits may train it. Its rays stand for those the pixels that ask would send, so they shade what they hit as the
// GI's do and train the cells there (onto the frame's next list): nothing else may, where all in view asks. One thread
// per listed cell: the dispatch the training counted, after every pass that trains, before the update.
//   IndirectConstants: the cache's buffers, input0 the list (ByteAddressBuffer; cacheList and cacheArgs: the next one,
//   where cells were asked for).

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "lighting/ReSTIRShared.h"

#include "IndirectCommon.hlsli"

// The rays a cell that knows its light traces for every hit that trained it this frame (kIndirectOneBounce), and the
// most it traces: a cell many hits read brings more of the picture's light. One ray a cell and frame spent as much on
// cells a single pixel sees (sponza's took 20% longer for the same picture); one every four frames left many_lights'
// GI 2.5% darker than the continuations had it, its blotches 45% stronger.
static const float kRaysPerHit = 0.125f;
static const uint kMaxHitRays = 4u;

// What a diffuse surface's GI ray brings it (IndirectGi.hlsli), exposed: the hit's light with its cell trained, and
// where that cell knows nothing yet, or is to learn, the continuation's. With kIndirectOneBounce too: what asks shows the
// cell in this frame, before the cells its rays land in have traced any of their own. The emitters the ray itself lands
// on are the cell's light beyond then, as CacheBeyond has them: by their weight against the light sampling at the hits
// that read the cell, which leave it that part; `emitted` is it. (The sun's is nil: its density is 10^5 times the
// cosine's.)
float3 AskedLight(FrameData f, IndirectFrame q, IntegratorParams params, float3 origin, float3 direction, float pdf,
                  float3 position, float3 normal, uint slot, uint ray, out float3 emitted, AIR_INOUT(uint) seed)
{
    emitted = float3(0.0f, 0.0f, 0.0f);
    q.flags |= kIndirectFresh;
    HitShade s = ShadeHit(params, q, f.camera.position.xyz, f.exposure, origin, direction, f.regularization, 0u, 1.0f,
                          seed);
    float3 light = s.radiance * f.exposure;
    if ((q.flags & kIndirectOneBounce) != 0u && any(s.emission > 0.0f))
    {
        emitted = s.emission *
                  (HitEmitterWeight(params, s.lightIndex, pdf, position, normal, s.distance, s.lightCos) * f.exposure);
        light += emitted;
    }
    if (s.continues)
    {
        IndirectContinuation c;
        c.position = s.continuePosition;
        c.texel = Pcg(slot ^ (ray << 24)); // its seed
        c.normal = s.continueNormal;
        c.continued = s.continued;
        c.direction = IndirectPackUnit(s.continueDirection);
        c.geometricNormal = IndirectPackUnit(s.continueGeometricNormal);
        c.slot = s.continueSlot;
        IndirectPackFactors(c, s.continueWeight, float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f), s.continueFlags);
        float3 beyond;
        float3 unused; // the specular factor is zero
        ContinuationLight(f, q, params, c, kStreamContinue, beyond, unused);
        light += beyond;
    }
    return light;
}

[numthreads(kCacheUpdateGroup, 1, 1)]
void Main(uint id : SV_DispatchThreadID)
{
    IndirectFrame q = LoadIndirectFrame();
    ByteAddressBuffer list = ResourceDescriptorHeap[g.input0];
    if (id >= min(list.Load(0u), q.listCapacity))
    {
        return;
    }
    uint slot = list.Load(4u + id * 4u);
    RWByteAddressBuffer sums = ResourceDescriptorHeap[g.cacheSums];
    uint at = slot * kCacheSumBytes;
    uint4 anchor = sums.Load4(at + kCachePoint * 16u);
    if (all(anchor == 0u))
    {
        return; // trained by none that left a point (the water's hits)
    }
    // The samples its slow mean holds, where the slot still holds the cell and has not forgotten it.
    RWByteAddressBuffer keys = ResourceDescriptorHeap[g.cacheKeys];
    StructuredBuffer<CacheCell> cells = ResourceDescriptorHeap[g.cacheCells];
    uint2 key = keys.Load2(slot * 8u);
    CacheCell cell = cells[slot];
    float samples = cell.key == key.x && q.cacheFrame - key.y <= q.maxAge ? cell.beyond.w : 0.0f;
    FrameData f = LoadFrame();
    uint seed = StreamSeed(uint2(slot & 0xFFFFu, slot >> 16), f.frameIndex, kStreamCacheTrace);
    uint count = sums.Load(at + kCacheDirect * 16u + 12u);
    bool asked = (count & kCacheAsked) != 0u;
    uint rays = CacheOwnRays(count, samples, q.ownSamples, q.ownRays);
    if (rays == 0u)
    {
        float hits = (q.flags & kIndirectOneBounce) != 0u ? float(CacheTrainedHits(count)) : 0.0f;
        rays = min(uint(hits * kRaysPerHit + Rand(seed)), kMaxHitRays);
    }
    if (rays == 0u)
    {
        return;
    }
    SetIndirectRayFlags(q.flags);
    IntegratorParams params = MakeParams(f);
    float3 position = asfloat(anchor.xyz);
    float3 normal = IndirectUnpackUnit(anchor.w);
    Frame frame = MakeFrame(normal);
    float3 origin = OffsetRayOrigin(position, normal);
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float3 emittedSum = float3(0.0f, 0.0f, 0.0f); // the emitters' part of it (kCacheEmitted)
    // The R2 sequence (Roberts 2018), each cell's its own place in it.
    float2 start = float2(Pcg(slot), Pcg(slot ^ 0x9E3779B9u)) * (1.0f / 4294967296.0f);
    uint turn = q.cacheFrame * rays;
    for (uint i = 0u; i < rays; ++i)
    {
        float2 u = asked ? frac(start + float2(uint2(3242174889u, 2447445414u) * (turn + i)) * (1.0f / 4294967296.0f))
                         : Rand2(seed);
        float3 wLocal = SampleCosineHemisphere(u);
        float pdf = wLocal.z * kInvPi;
        if (pdf > 0.0f)
        {
            float3 direction = ToWorld(frame, wLocal);
            float3 light;
            float3 emitted;
            [branch]
            if (asked)
            {
                light = AskedLight(f, q, params, origin, direction, pdf, position, normal, slot, i, emitted, seed);
            }
            else
            {
                HitContinuation h =
                    TraceContinuation(params, q, f.camera.position.xyz, origin, direction, pdf, position, normal, seed);
                light = CacheBeyond(q, h) * f.exposure;
                emitted = h.emitted * f.exposure;
            }
            sum += clamp(light, 0.0f, kCacheMaxSample); // as CacheAddLight bounds a sample
            emittedSum += clamp(emitted, 0.0f, kCacheMaxSample);
        }
    }
    // The cell's own sums, fixed point rounded stochastically (no other thread adds to them: the list holds it once).
    float3 v = sum * kCacheFixedPoint;
    v = select(isnan(v), 0.0f, v);
    sums.Store4(at + kCacheOwn * 16u, uint4(uint3(floor(v + Rand(seed))), rays));
    if ((q.flags & kIndirectOneBounce) != 0u && any(emittedSum > 0.0f))
    {
        // Beside those of the continuations, a pass before.
        uint3 reached = sums.Load3(at + kCacheEmitted * 16u);
        sums.Store3(at + kCacheEmitted * 16u, reached + uint3(floor(emittedSum * kCacheFixedPoint + Rand(seed))));
    }
}
