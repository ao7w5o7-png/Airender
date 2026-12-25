// The world radiance cache's update (WorldCache.hlsli), after the frame's rays trained it: every cell on the frame's
// list of trained cells folds this frame's samples into its running means (a frame weighs its samples' share of the
// count, capped at IndirectFrame::sampleCap and at least minBlend for the slow `beyond`, at kCacheFastCap and
// kCacheFastBlend for the fast `total`: CacheCell), empties its sums and records the frame. A slot that went to another
// cell this frame, or a cell not trained for more than maxAge frames, starts afresh. One thread per listed cell: the
// dispatch the training counted (cacheArgs), so the pass costs what the frame's rays touched.
//   IndirectConstants: cacheKeys, cacheCells (RWStructuredBuffer<CacheCell>), cacheSums, cacheList (ByteAddressBuffer).

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"
#include "air/renderer/shader/RaytracerShared.h"

[[vk::push_constant]] ConstantBuffer<IndirectConstants> g : register(b0);

// A running mean (rgb, its samples in w) takes a frame's mean: weighed by its share of the samples, at least minBlend.
float4 Fold(float4 cell, float3 mean, float count, float cap, float minBlend)
{
    float weight = max(count / (cell.w + count), minBlend);
    return float4(lerp(cell.xyz, mean, weight), min(cell.w + count, cap));
}

[numthreads(kCacheUpdateGroup, 1, 1)]
void Main(uint id : SV_DispatchThreadID)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.indirectData];
    IndirectFrame q = data.Load<IndirectFrame>(g.indirectOffset);
    ByteAddressBuffer list = ResourceDescriptorHeap[g.cacheList];
    if (id >= min(list.Load(0u), q.listCapacity))
    {
        return;
    }
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    float exposure = frames[g.frameSlot].exposure;
    uint slot = list.Load(4u + id * 4u);
    RWByteAddressBuffer keys = ResourceDescriptorHeap[g.cacheKeys];
    RWStructuredBuffer<CacheCell> cells = ResourceDescriptorHeap[g.cacheCells];
    RWByteAddressBuffer sums = ResourceDescriptorHeap[g.cacheSums];
    uint at = slot * kCacheSumBytes;
    uint4 direct = sums.Load4(at + kCacheDirect * 16u);
    direct.w = CacheTrainedHits(direct.w);
    uint4 beyond = sums.Load4(at + kCacheBeyond * 16u);
    uint3 emitted = sums.Load3(at + kCacheEmitted * 16u);
    uint4 own = sums.Load4(at + kCacheOwn * 16u);
    for (uint part = 0u; part < kCacheSumBytes / 16u; ++part)
    {
        sums.Store4(at + part * 16u, uint4(0u, 0u, 0u, 0u));
    }
    uint2 key = keys.Load2(slot * 8u); // fingerprint, the frame last trained
    CacheCell cell = cells[slot];
    if (cell.key != key.x || q.cacheFrame - key.y > q.maxAge)
    {
        cell = (CacheCell)0; // a new cell, or one forgotten
        cell.key = key.x;
    }
    float scale = 1.0f / (kCacheFixedPoint * max(exposure, 1e-30f));
    // The cell's own rays (kCacheOwn) sample the light beyond too, and only it: they join the slow `beyond` and this
    // frame's mean of it, while the direct light (the emitters the continuations reached over their count) stays the
    // hits'.
    uint count = beyond.w + own.w;
    bool oneBounce = (q.flags & kIndirectOneBounce) != 0u;
    float3 beyondMean = float3(0.0f, 0.0f, 0.0f);
    if (count != 0u)
    {
        beyondMean = float3(beyond.xyz + own.xyz) * (scale / float(count));
        float3 emittedMean = oneBounce ? float3(emitted) * (scale / float(count)) : float3(0.0f, 0.0f, 0.0f);
        cell.emitted =
            Fold(float4(cell.emitted, cell.beyond.w), emittedMean, float(count), q.sampleCap, q.minBlend).xyz;
        cell.beyond = Fold(cell.beyond, beyondMean, float(count), q.sampleCap, q.minBlend);
    }
    // Where no hit continues (kIndirectOneBounce) the cell's own rays are its samples of the light beyond.
    uint samples = oneBounce ? count : beyond.w;
    if (samples != 0u && direct.w != 0u) // (a cell that is only asked for knows no direct light)
    {
        // A share of the trained hits sample the light beyond (a continuation), every one the direct light: the frame's
        // means add up to a sample of the total. Frames without continuations leave both means as they were (folding
        // the slow `beyond` into the fast `total` there held it back as much as the slow mean lagged). The direct light
        // is the hits' next event estimation plus the emitters the continuations reached (weighed against it by MIS,
        // HitShading.hlsli), each the mean of its own samples: as one sample of the hit that continued, the latter
        // counted as often as a frame folds, which only frames with a continuation do (many_lights' GI 5% too bright).
        // (With kIndirectOneBounce those emitters are in the light beyond already.)
        float3 reached = oneBounce ? float3(0.0f, 0.0f, 0.0f) : float3(emitted) / float(max(beyond.w, 1u));
        float3 directMean = (float3(direct.xyz) / float(max(direct.w, 1u)) + reached) * scale;
        cell.total = Fold(cell.total, directMean + beyondMean, float(samples), kCacheFastCap, kCacheFastBlend);
    }
    cells[slot] = cell;
    keys.Store(slot * 8u + 4u, q.cacheFrame);
}
