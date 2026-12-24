// air-shader-target: cs_6_6
// PathTracer.Indirect.CacheTrace (HybridIndirectSettings::cacheOwnRays, docs/architecture.md §8.35): the world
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
// emitters are in their light beyond (CacheBeyond). One thread per listed cell: the
// dispatch the training counted (cacheArgs), after every pass that trains, before the update.
//   IndirectConstants: the cache's buffers (cacheList a ByteAddressBuffer).

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"
#include "PathTracerShared.h"
#include "ReSTIRShared.h"

#include "IndirectCommon.hlsli"

// The rays a cell that knows its light traces for every hit that trained it this frame (kIndirectOneBounce), and the
// most it traces: a cell many hits read brings more of the picture's light. One ray a cell and frame spent as much on
// cells a single pixel sees (sponza's took 20% longer for the same picture); one every four frames left many_lights'
// GI 2.5% darker than the continuations had it, its blotches 45% stronger.
static const float kRaysPerHit = 0.125f;
static const uint kMaxHitRays = 4u;

[numthreads(kCacheUpdateGroup, 1, 1)]
void Main(uint id : SV_DispatchThreadID)
{
    IndirectFrame q = LoadIndirectFrame();
    ByteAddressBuffer list = ResourceDescriptorHeap[g.cacheList];
    if (id >= min(list.Load(0u), q.listCapacity) || q.ownRays == 0u)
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
    uint rays = q.ownRays;
    if (samples >= q.ownSamples)
    {
        float hits = (q.flags & kIndirectOneBounce) != 0u ? float(sums.Load(at + kCacheDirect * 16u + 12u)) : 0.0f;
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
    for (uint i = 0u; i < rays; ++i)
    {
        float3 wLocal = SampleCosineHemisphere(Rand2(seed));
        float pdf = wLocal.z * kInvPi;
        if (pdf > 0.0f)
        {
            HitContinuation h =
                TraceContinuation(params, q, f.camera.position.xyz, origin, ToWorld(frame, wLocal), pdf, position,
                                  normal, seed);
            sum += clamp(CacheBeyond(q, h) * f.exposure, 0.0f, kCacheMaxSample); // as CacheAddLight bounds a sample
        }
    }
    // The cell's own sums, fixed point rounded stochastically (no other thread adds to them: the list holds it once).
    float3 v = sum * kCacheFixedPoint;
    v = select(isnan(v), 0.0f, v);
    sums.Store4(at + kCacheOwn * 16u, uint4(uint3(floor(v + Rand(seed))), rays));
}
