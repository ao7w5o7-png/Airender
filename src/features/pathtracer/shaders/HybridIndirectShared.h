// The hybrid's ray-traced GI and reflections (pathtracer.hybridIndirect, docs/architecture.md §8.35), data shared by
// C++ and HLSL (see air/renderer/shader/HlslCompat.h).
//
// The kernel (mode A) or the hybrid's passes (mode B) compute the first surface's emission and direct light alone (as
// under slots::kExternalGi); these passes add the rest: a GI ray per traced pixel (the diffuse lobe, or the whole BSDF
// where it is rough), reflections of the smooth specular lobes (screen space first, a ray where the screen has no
// answer), their hits shaded by HitShading.hlsli with the light beyond from a world-space radiance cache
// (WorldCache.hlsli).
#ifndef AIR_PT_HYBRID_INDIRECT_SHARED_H
#define AIR_PT_HYBRID_INDIRECT_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
#include <cstddef> // offsetof

namespace air::pt::gpu
{
using namespace air::hlsl;
#endif

// The world radiance cache: slots in buckets of this many (a key lives in its bucket, found by scanning all of it).
AIR_CONST uint kCacheBucketSlots = 8u;
// Cell sizes 2^level metres; the render origin moves in steps of 2^kCacheMaxLevel metres (Scene::kOriginStep).
AIR_CONST int kCacheMinLevel = -6;
AIR_CONST int kCacheMaxLevel = 10;
// The frame's training sums: exposed light (radiance times FrameData::exposure) in 32-bit fixed point, rounded
// stochastically. A cell takes at most kCacheMaxCount samples a frame (the rest are left out) of at most
// kCacheMaxSample: they cannot overflow. Samples near small bright emitters reach thousands (the hits' direct light
// weighs a continuation taken by a share of them, HitShading.hlsli): a bound of 1023 lost a part of their light.
AIR_CONST float kCacheFixedPoint = 64.0f;
AIR_CONST float kCacheMaxSample = 16383.0f;
AIR_CONST uint kCacheMaxCount = 4095u;
// A slot's sums: parts of 4 uints, the light's rgb and its sample count.
AIR_CONST uint kCacheDirect = 0u; // the trained hits' next event estimation (count: the trained hits)
AIR_CONST uint kCacheBeyond = 1u; // the continuations' light beyond (count: the continuations)
AIR_CONST uint kCacheEmitted =
    2u;                        // the emitters and the sun the continuations reached (their count is kCacheBeyond's);
                               // with kIndirectOneBounce those in the light of kCacheBeyond and kCacheOwn
AIR_CONST uint kCacheOwn = 3u; // the cell's own rays' light beyond (IndirectCacheTrace.hlsl; count: its rays)
// Not a sum: a point of the cell (xyz, relative to the render origin) and its geometric normal (w, IndirectPackUnit)
// as the first hit that trained it this frame found them, for its own rays (zero: none, as the water's hits leave it).
AIR_CONST uint kCachePoint = 4u;
AIR_CONST uint kCacheSumBytes = 80u;
// In kCacheDirect's count: a pass asked for the cell's light without training it (CacheAsk), whose own rays go on while
// it is asked for (CacheOwnRays).
AIR_CONST uint kCacheAsked = 0x10000u;

// Whether what asks for a cell (CacheAsk) leaves its point and puts it on the list, from the kCacheDirect count
// `before` it: the first to ask always leaves the point (a hit of a pass before may have trained the cell and left
// none), a cell that a hit trained is on the list.
AIR_INLINE bool CacheAskLeavesPoint(uint before)
{
    return (before & kCacheAsked) == 0u;
}

AIR_INLINE bool CacheAskLists(uint before)
{
    return before == 0u;
}

// The trained hits of a kCacheDirect count.
AIR_INLINE uint CacheTrainedHits(uint count)
{
    return count & (kCacheAsked - 1u);
}

// The own rays a listed cell traces this frame, from its kCacheDirect `count` and the samples of the light beyond it
// holds: IndirectFrame::ownRays while it holds fewer than ownSamples. One that is asked for shows its light in the same
// frame: enough of them for that where it knows nothing (new, or the cache began again), then a few every frame.
AIR_INLINE uint CacheOwnRays(uint count, float samples, float ownSamples, uint ownRays)
{
    bool young = samples < ownSamples;
    uint rays = young ? ownRays : 0u;
    if ((count & kCacheAsked) == 0u)
    {
        return rays;
    }
    uint asked = samples < 8.0f ? 16u : (young ? 4u : 2u);
    return rays > asked ? rays : asked;
}
// Threads per group of the cache's update pass (its dispatch counts groups as the list grows).
AIR_CONST uint kCacheUpdateGroup = 64u;
// View depths from here on are the sky (the kernel writes 65504 where the camera ray met nothing).
AIR_CONST float kIndirectSkyDepth = 65000.0f;

// IndirectFrame::flags.
AIR_CONST uint kIndirectReset = 1u;      // the cache starts empty this frame
AIR_CONST uint kIndirectCacheDeep = 2u;  // every hit traces a continuation and reads the cache one bounce later
AIR_CONST uint kIndirectNoCache = 4u;    // the light beyond the hits is left out (to measure the cache's part)
AIR_CONST uint kIndirectRoughCache = 8u; // rough pixels' specular light from the cache at the pixel, no ray
AIR_CONST uint kIndirectSignals = 16u;   // add the lobes to the denoisers' signals
AIR_CONST uint kIndirectNoScreen = 32u;  // reflections never march the screen (every one traced)
AIR_CONST uint kIndirectViewReset = 64u; // the debug views' accumulation starts again
// The GI's rays and its hits' continuations take the opacity micromaps' two states (no alpha tests where micromaps
// exist: an unknown micro-triangle counts as the bake rounded it); with kIndirectTwoStateShadows its hits' shadow rays
// too. Reflections keep four states (mirror images of leaves).
AIR_CONST uint kIndirectTwoState = 256u;
AIR_CONST uint kIndirectTwoStateShadows = 2048u;
// A hit that does not train, in a cell that does not know its light yet, takes a coarser cell's light where one knows
// it instead of continuing (HitShading.hlsli's CacheLookupCoarser).
AIR_CONST uint kIndirectCoarseFallback = 512u;
// The hits' continuations are queued and traced together by PathTracer.Indirect.Continue (IndirectContinuation).
AIR_CONST uint kIndirectDefer = 1024u;
// Mode B: the composite writes the lit frame's parts (output0 / output1) for the hybrid's composition, which adds them
// to the frame and the signals (HybridDirect.h's HybridIndirect).
AIR_CONST uint kIndirectExport = 4096u;
// Mode B without ReSTIR DI: the frame's light sample for the emissive triangles is PathTracer.Indirect.Light's
// (IndirectLight.hlsl), its specular part weighed against the reflections' rays, and the reflections add the emitters
// their rays reach with the other weight, into the frame's samples (output1), not the signals.
AIR_CONST uint kIndirectEmitterMis = 8192u;
// Sample reuse (HybridIndirectSettings::reuse; the GI's samples: IndirectGiSamples.hlsl): the previous frame's final
// reservoirs are there to reuse (PathTracer.Indirect.Reuse).
AIR_CONST uint kIndirectReuseHistory = 16384u;
// The frames accumulate: the resolve of the half resolution reconnects every sample and bounds none, whose bias would
// stay (IndirectResolve.hlsl).
AIR_CONST uint kIndirectAccumulate = 32768u;
// Rays end at their first hit: its direct light and what its cell knows of the light beyond, which the cells' own rays
// alone gather (PathTracer.Indirect.CacheTrace: every cell a hit trained traces). With the cache at the hits only.
AIR_CONST uint kIndirectOneBounce = 65536u;
// The cache was emptied or the view's history dropped (a start, a change of the scene or the settings): in this frame a
// hit in a cell that knows nothing continues in spite of kIndirectOneBounce.
AIR_CONST uint kIndirectFresh = 131072u;
// No GI ray goes through a leaf: the reuse's samples lie on the lit side, and a frame without it (the camera moves) has
// to look as one with it.
AIR_CONST uint kIndirectNoLeaves = 262144u;
// IndirectFrame::reuseVisibility: how PathTracer.Indirect.Reuse tests whether a surface sees a sample's x2 for the MIS
// weights and the samples it moves (IndirectReuse.hlsl). Screen: a march over the frame's depth everywhere, no ray;
// partner: the spatial partner's sample by a ray, the temporal tests (between a surface's points a frame apart) on the
// screen; rays: every test a ray (unbiased).
AIR_CONST uint kIndirectReuseVisibilityScreen = 0u;
AIR_CONST uint kIndirectReuseVisibilityPartner = 1u;
AIR_CONST uint kIndirectReuseVisibilityRays = 2u;
// D3D12_RAY_FLAG_FORCE_OMM_2_STATE (DXR 1.2).
AIR_CONST uint kRayFlagForceTwoState = 0x400u;

// What the composite shows (FrameData::debugView kDebugHybridGi.. kDebugHybridSources, or the lit frame).
AIR_CONST uint kIndirectViewLit = 0u;
AIR_CONST uint kIndirectViewGi = 1u;       // the diffuse light / diffuse albedo (irradiance / pi)
AIR_CONST uint kIndirectViewSpecular = 2u; // the specular light / specular albedo
AIR_CONST uint kIndirectViewSources = 3u;  // where the specular light came from

// Reflect's sources (IndirectOutput specular's view, kIndirectViewSources).
AIR_CONST uint kSourceNone = 0u;
AIR_CONST uint kSourceScreen = 1u;
AIR_CONST uint kSourceTraced = 2u;
AIR_CONST uint kSourceSky = 3u;
AIR_CONST uint kSourceGi = 4u;    // rough: the GI's ray carried it
AIR_CONST uint kSourceCache = 5u; // rough: the cache at the pixel

// A cell of the cache (one per slot): its light as irradiance / pi (nits), each with its sample count in w, and the
// fingerprint of the cell it holds (a slot given to another cell this frame still holds the old one's light until the
// update pass starts it afresh). `beyond` is what does not come straight from the emitters and the sun (the sky and
// the light other surfaces reflect), a slow running mean (IndirectFrame::sampleCap, minBlend): the hits that show it
// add their own direct light. `total` is all of it, a fast one (kCacheFastCap, kCacheFastBlend): the bounces through
// the cache read it, so that light passed over many bounces arrives within a few blends of the fast mean, where the
// slow one took hundreds of frames for a white furnace in a closed box (each bounce waits for a blend). With
// kIndirectOneBounce `beyond` has also what comes straight from the emitters and the sun, by the weight that the hits'
// light sampling leaves it; `emitted` is that part of it.
struct CacheCell
{
    float4 total;
    float4 beyond;
    float3 emitted;
    uint key;
};

// A cell's light beyond for what counts the emitters' light whole by itself (the raster grass): without theirs.
AIR_INLINE float3 CacheBeyondEmitters(CacheCell cell)
{
    return max(float3(cell.beyond.x, cell.beyond.y, cell.beyond.z) - cell.emitted, float3(0.0f, 0.0f, 0.0f));
}
AIR_CONST float kCacheFastCap = 64.0f;
AIR_CONST float kCacheFastBlend = 0.25f;

// The frame's settings of the passes, in the frame's upload memory.
struct IndirectFrame
{
    // The render origin (GpuScene::origin) as whole cells of 2^kCacheMaxLevel metres (wrapping) and the rest.
    int originCellX;
    int originCellY;
    int originCellZ;
    float cellScale; // a cell's size per metre of distance from the camera (its angle: pixels it spans)
    float3 originRest;
    uint rate;             // the GI traces one pixel in 1, 2 (checkerboard) or 4 (one of 2 x 2, in turn)
    uint flags;            // kIndirect*
    uint buckets;          // the cache's slots / kCacheBucketSlots
    uint cacheFrame;       // counts the cache's frames (the keys' frames last trained)
    float training;        // share of the hits in known cells that trace a continuation for the cache
    float maxRoughness;    // perceptual: the GI's rays carry the specular light from here on (no reflection ray)
    float screenRoughness; // perceptual: reflections march the screen below this
    float thickness;       // screen march: how far behind a surface, relative to its view depth, still hits it
    uint steps;
    float reach;     // of the image's width a screen ray may cross
    uint maxAge;     // cache frames after which a cell not trained since is forgotten
    float sampleCap; // samples a cell's slow running mean (CacheCell::beyond) counts at most
    float minBlend;  // a frame's least weight in it
    uint view;       // kIndirectView*
    uint traceWidth; // the GI's traced pixels: the render size / its rate's block
    uint traceHeight;
    uint listCapacity;     // slots the frame's list of trained cells holds
    uint continueCapacity; // entries the continuation queue holds (IndirectContinuation)
    // Sample reuse (IndirectReuse.hlsl): the previous frame's final reservoirs' confidence counts at most reuseHistory
    // frames; reuseRounds partners a pixel's reservoir meets (IndirectReuse.hlsl); the previous reservoirs' light times
    // historyScale (this exposure over the previous one) and their points plus originShift (the previous render origin
    // less this one) are this frame's.
    uint reuseHistory;
    uint reuseRounds;
    float historyScale;
    float3 originShift;
    uint reuseVisibility; // kIndirectReuseVisibility*
    // The cells' own rays (PathTracer.Indirect.CacheTrace): a cell trained this frame whose slow mean holds fewer than
    // ownSamples samples traces ownRays cosine rays of its own from the point its first trained hit found (0: none);
    // with kIndirectOneBounce the others trace by the hits that trained them (IndirectCacheTrace.hlsl).
    uint ownRays;
    float ownSamples;
    // The reuse's outlier filter: a reservoir whose light (its target times W) exceeds this multiple of its 8 x 8
    // block's mean (over the reservoirs with light) after the temporal step is emptied (0: off; never while
    // accumulating).
    float outlierRatio;
    uint pad0;
};

// Push constants. The first twelve are the ones SceneAccess.hlsli and ReSTIRCommon.hlsli read.
struct IndirectConstants
{
    uint frameData; // StructuredBuffer<FrameData>
    uint frameSlot;
    uint tlas;
    uint instances;
    uint materials;
    uint lights;
    uint instanceLights;
    uint lightTree;
    uint bsdfLut;
    uint skyTable;
    uint primaryHits;    // StructuredBuffer<PrimaryHit>, this frame's (the kernel's)
    float spatialRadius; // (ReSTIRCommon.hlsli's neighbours: unused)
    uint indirectData;   // ByteAddressBuffer (the frame's upload memory): the IndirectFrame at indirectOffset
    uint indirectOffset;
    // The cache: per slot its cell's fingerprint (0: empty) and the cache frame it was last trained in
    // (RWByteAddressBuffer, 2 uints a slot); its light (StructuredBuffer<CacheCell>; the update pass's
    // RWStructuredBuffer); this frame's sums (RWByteAddressBuffer, kCacheSumBytes a slot: kCacheDirect ..); the slots
    // trained this frame (RWByteAddressBuffer: [0] their count, then one uint each) and the update pass's dispatch
    // (RWByteAddressBuffer: thread groups x, y, z).
    uint cacheKeys;
    uint cacheCells;
    uint cacheSums;
    uint cacheList;
    uint cacheArgs;
    uint viewDepth; // Texture2D<float>
    uint normalRoughness;
    uint diffuseAlbedo;
    uint specularAlbedo;
    uint emission; // Texture2D<float4> (kInvalidIndex: none)
    // Reflect: Texture2D<float4>, the first surfaces' light the screen shows (TracedIndirect::Frame::surfaceLight);
    // Composite and Light: RWTexture2D<float4>, the frame's samples they add to.
    uint light;
    uint input0; // pass specific
    uint input1;
    uint output0;
    uint output1;
    uint diffuseSignal;  // RWTexture2D<float4> (kInvalidIndex: none)
    uint specularSignal; // RWTexture2D<float4>
    // Reflect: Texture2D<float4>, the air's light `light` holds in front of each surface (rgb exposed, where the air is
    // lit: TracedIndirect::Frame::airLight; a 0 or kInvalidIndex: the aerial perspective's tables' light).
    uint airLight;
};

// A continuation the GI queued (kIndirectDefer) for PathTracer.Indirect.Continue (IndirectContinue.hlsl), in a
// ByteAddressBuffer: the count at 0, then entries of kContinueStride bytes from kContinueHeader, at most
// IndirectFrame::continueCapacity of them (a lane past them continues in the GI itself). TraceContinuation's arguments:
// the hit (x2: where its next event estimation chose its light, so that the light tree's pmf is taken there too) and
// its frame's normal (n2: the cosine lobe's axis), the ray's direction and the geometric normal its origin leaves the
// surface along (IndirectPackUnit: octahedral, 16 bits a coordinate; the cosine's density is taken at the direction as
// traced); the traced texel (x | y << 16), the cell it trains (kInvalidIndex: none), the probability that its hit
// continued (its weight against next event estimation divides the emitters it reaches), and as half floats the factors
// of its light in the texel's outputs (the BSDF's cosine-weighted value times the first surface's diffuse and specular
// weights, demodulated) and in the firefly clamp's luminance (the same before demodulation, both lobes, times the
// luminance's weights), the last half's 16 bits kContinue* flags (IndirectPackFactors).
struct IndirectContinuation
{
    float3 position;
    uint texel;
    float3 normal;
    float continued;
    uint direction;
    uint geometricNormal;
    uint slot;
    uint diffuseXY;
    uint diffuseZSpecularX;
    uint specularYZ;
    uint luminanceXY;
    uint luminanceZFlags;
};
AIR_CONST uint kContinueStride = 64u;
AIR_CONST uint kContinueHeader = 16u;
AIR_CONST uint kContinueGroup = 64u;
AIR_CONST uint kContinueBeyond = 1u; // the hit's cell does not know its light: the light beyond comes from here
// The factors' share that is light through a thin leaf from behind, in bits 8-15: the light beyond is taken to be the
// same there, an emitter the continuation reaches is not.
AIR_CONST uint kContinueLeafShift = 8u;

// Sample reuse (HybridIndirectSettings::reuse, docs/architecture.md §8.35; ReSTIR GI, Ouyang et al. 2021, §8.8): a GI
// sample is the point x2 its ray found, x2's normal and the light x2 sends back towards the pixel's surface (its own
// direct light and the cache's light beyond, as the hit shading gives it), taken to send that light towards any other
// surface too (a Lambertian x2; the sample of an x2 smoother than the reconnection's threshold moves only to its own
// surface in the next frame, kReservoirFixed). A sky sample's point lies kIndirectSkyDistance along its ray (its normal
// facing back), so that it moves to another surface as the same direction. W is per unit area at x2: the sample moves
// to another surface with no Jacobian, its value there the BSDF towards x2 times x2's cosine over the squared distance
// times the light.
AIR_CONST float kIndirectSkyDistance = 100000.0f; // metres
AIR_CONST uint kReservoirConfidenceShift = 16u;   // IndirectReservoir::radianceB: M in bits 16-23
AIR_CONST uint kReservoirFixed = 1u << 24;        // x2 too smooth to move to a partner's surface
AIR_CONST uint kReservoirSky = 1u << 25;          // x2 is the sky's point along the ray
AIR_CONST uint kReservoirMaxConfidence = 255u;
struct IndirectReservoir
{
    float3 position; // x2, relative to the frame's render origin
    float weight;    // W, per unit area at x2 (0: no sample)
    uint normal;     // x2's geometric normal on the side its light leaves (IndirectPackUnit)
    uint radianceRG; // the light x2 sends towards the surfaces that see it, exposed: half floats
    uint radianceB;  // blue (half float) | M << kReservoirConfidenceShift | kReservoir* flags
    // The pixel's first surface the reservoir belongs to, for the next frame's reprojection: its distance from the eye
    // (half float; its sign bit: the surface's GI drew from its whole BSDF) and the shading normal its BSDF used
    // (octahedral, 8 bits a coordinate). 0: none (also a surface whose GI's lobe reflects nothing).
    uint receiver;
};

// A pixel's final reservoir as the next frame takes it (the reuse's history): the reservoir and its surface's point and
// geometric normal, from which the next frame's temporal MIS weights rebuild that surface's target
// (IndirectReuse.hlsl).
struct IndirectHistory
{
    IndirectReservoir reservoir;
    float3 receiverPosition; // relative to the frame's render origin
    uint receiverNormal;     // geometric, facing the eye (IndirectPackUnit)
};

// Push constants of PathTracer.Indirect.Reuse (IndirectReuse.hlsl). The first fields are IndirectConstants' up to the
// cache's (which the shared code names, unused here).
struct IndirectReuseConstants
{
    uint frameData; // StructuredBuffer<FrameData>
    uint frameSlot;
    uint tlas;
    uint instances;
    uint materials;
    uint lights;
    uint instanceLights;
    uint lightTree;
    uint bsdfLut;
    uint skyTable;
    uint primaryHits; // StructuredBuffer<PrimaryHit>, this frame's
    float spatialRadius;
    uint indirectData; // ByteAddressBuffer (the frame's upload memory): the IndirectFrame at indirectOffset
    uint indirectOffset;
    uint cacheKeys;
    uint cacheCells;
    uint cacheSums;
    uint cacheList;
    uint cacheArgs;
    uint initial;       // StructuredBuffer<IndirectReservoir>: this frame's samples (the GI's, at its traced pixels)
    uint previous;      // StructuredBuffer<IndirectHistory>: the previous frame's final ones (kIndirectReuseHistory)
    uint history;       // RWStructuredBuffer<IndirectHistory>: this frame's final ones
    uint motionVectors; // Texture2D<float2> (kInvalidIndex: reprojected with the previous camera)
    uint diffuse;       // RWTexture2D<float4> at the render size, as the GI's outputs (a: the chosen sample's distance)
    uint specular;
    uint viewDepth; // Texture2D<float>, the guides (the screen's visibility tests)
};

// Push constants of PathTracer.Indirect.Upsample (IndirectUpsample.hlsl): every pixel's GI from the traced pixels
// around it.
struct IndirectUpsampleConstants
{
    uint frameData; // StructuredBuffer<FrameData>
    uint frameSlot;
    uint indirectData; // ByteAddressBuffer: the IndirectFrame at indirectOffset
    uint indirectOffset;
    uint viewDepth; // Texture2D<float>, the guides
    uint normalRoughness;
    uint diffuseAlbedo;
    uint tracedDiffuse; // Texture2D<float4> at the traced size (IndirectGi.hlsl)
    uint tracedSpecular;
    uint diffuse; // RWTexture2D<float4> at the render size: exposed light over its lobe's albedo, a the ray's length
    uint specular;
    // The interleaved short history (rates 2 and 4, kInvalidIndex: off): the previous frame's traced light
    // (Texture2D<float4> at the traced size), the surfaces of its traced pixels (Texture2D<float4>: position relative
    // to that frame's render origin, IndirectPackSurface), this frame's (RWTexture2D<float4>, written for the next
    // frame; valid whenever the history is on) and the motion vectors (Texture2D<float2>).
    uint historyDiffuse;
    uint historySpecular;
    uint historySurface;
    uint surface;
    uint motionVectors;
    float3 originShift; // the previous render origin less this one
    float historyScale; // this frame's exposure over the previous frame's
    uint primaryHits;   // StructuredBuffer<PrimaryHit>: the pixels the traced light is not for (kPrimaryHitCacheLit)
};

#ifdef __cplusplus
static_assert(double(kCacheMaxSample) * kCacheFixedPoint * kCacheMaxCount < 4294967296.0, "the sums would overflow");
static_assert(sizeof(CacheCell) == 48);
static_assert(sizeof(IndirectConstants) == 128);
static_assert(sizeof(IndirectFrame) == 144 && offsetof(IndirectFrame, originShift) == 112,
              "a float3 on a 16-byte boundary, as any HLSL packing places it");
static_assert(sizeof(IndirectReservoir) == 32);
static_assert(sizeof(IndirectHistory) == 48);
static_assert(sizeof(IndirectReuseConstants) == 104 &&
                  offsetof(IndirectReuseConstants, cacheArgs) == offsetof(IndirectConstants, cacheArgs),
              "the shared code reads IndirectConstants' first fields");
static_assert(sizeof(IndirectReuseConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(IndirectUpsampleConstants) == 84 && offsetof(IndirectUpsampleConstants, originShift) == 64,
              "HLSL's packing: a float3 does not straddle 16 bytes");
static_assert(sizeof(IndirectContinuation) == kContinueStride, "the queue's entries");
static_assert(sizeof(IndirectUpsampleConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(IndirectConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#endif

#endif
