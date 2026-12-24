#pragma once

// The hybrid's ray-traced GI and reflections (docs/architecture.md §8.35; pathtracer.hybridIndirect): the kernel
// computes the first surface's emission and direct light alone (as under slots::kExternalGi), and compute passes add
// its indirect light: GI rays from the first surfaces at a reduced rate, upsampled by surface; reflections marched in
// screen space first, traced where the screen has no answer; their hits shaded with their own direct light and a
// world-space radiance cache for the light beyond.

#include "air/core/Types.h"

namespace air::pt
{

inline constexpr u32 kHybridIndirectOff = 0;
inline constexpr u32 kHybridIndirectRealTime = 1; // only with accumulate=false
inline constexpr u32 kHybridIndirectAlways = 2;   // also when accumulating (to measure it against the references)

// What lies beyond the hits of the GI's and the reflections' rays.
inline constexpr u32 kIndirectCacheOff = 0;  // nothing (to measure the cache's part)
inline constexpr u32 kIndirectCacheHit = 1;  // the cache's light at the hit
inline constexpr u32 kIndirectCacheDeep = 2; // a continuation from every hit, the cache's light where it lands

// HybridIndirectSettings::rate's automatic choice: a GI ray per pixel while the camera stands still, one of each two
// side by side while it moves (HybridIndirectSettings::motionPixels).
inline constexpr u32 kIndirectRateAuto = 0;

// HybridIndirectSettings::reuse: whether the GI's samples are resampled across frames and pixels (ReSTIR GI).
inline constexpr u32 kIndirectReuseOff = 0;
inline constexpr u32 kIndirectReuseAuto = 1;   // in real time, unless DLSS Ray Reconstruction denoises the frame
inline constexpr u32 kIndirectReuseAlways = 2; // also under it, and when accumulating (to measure it)
// HybridIndirectSettings::reuseVisibility's largest value (gpu::kIndirectReuseVisibility*).
inline constexpr u32 kIndirectReuseVisibilityMax = 2;
// HybridIndirectSettings::reuseHistory's automatic choice, and what it chooses: the first where a denoiser takes the
// frame's light by lobe (slots::kDiffuseSignal), the second elsewhere.
inline constexpr u32 kIndirectReuseHistoryAuto = 0;
inline constexpr u32 kIndirectReuseHistoryDenoised = 2;
inline constexpr u32 kIndirectReuseHistoryAlone = 8;

struct HybridIndirectSettings
{
    u32 mode = kHybridIndirectOff;
    // GI rays per pixel and frame: 1 every pixel, 2 one of each two side by side, 4 one of each 2 x 2 in turn; the
    // others take their light from the traced pixels around them whose surfaces fit theirs. Through DLSS a ray per
    // pixel flickered least by far (the upsampled light's blotches change from frame to frame); 2 and 4 are cheaper.
    // kIndirectRateAuto: 1 while the camera stands still, 2 while it moves, where the image changes anyway and DLSS
    // keeps a short history (the maximized editor's terrain_forest needed the time only while moving). Sample reuse
    // (reuse) at the full resolution runs at rate 1 only, where every pixel has a sample of its own: at rest under
    // kIndirectRateAuto; at half the resolution (reuseHalf) at rate 4, whatever this says.
    u32 rate = kIndirectRateAuto;
    // kIndirectRateAuto: the camera's motion in a frame (CameraMotionPixels: its turn's and its translation's at 5 m,
    // in pixels of the render height) above which it moves; it stands still again once its motion has stayed under half
    // of this for motionHold frames.
    float motionPixels = 1.0f;
    u32 motionHold = 8;
    // Perceptual roughness from which a surface's specular light comes from its GI ray (drawn from its whole BSDF)
    // instead of a reflection ray of its own.
    float maxRoughness = 0.4f;
    // Below it, a reflection ray is marched over the frame's depth first and traced only where the screen has no
    // answer (0: every reflection traced).
    float screenRoughness = 0.4f;
    // Rough surfaces take their specular light from the cache at the surface (no GI ray from the whole BSDF).
    bool roughFromCache = false;
    u32 screenSteps = 24;
    float screenThickness = 0.03f; // relative to the view depth: a ray this far behind a surface still hits it
    float screenReach = 0.5f;      // of the image's width a ray may cross
    u32 cache = kIndirectCacheHit;
    u32 cacheSizeLog2 = 19;   // slots (a change empties the cache)
    float cellPixels = 16.0f; // a cell's size in pixels at its distance from the camera
    float training = 0.25f;   // share of the hits in known cells that trace a continuation to train them
    u32 maxAge = 240;         // frames after which a cell not trained since is forgotten
    float sampleCap = 512.0f; // samples the slow running mean a hit shows counts at most
    float minBlend = 0.03f;   // a frame's least weight in it (light that changes comes through)
    // GI rays and the cache's update on the compute queue. Off: the GI waits for the kernel's first surfaces and the
    // reflections for the GI, so nothing ran beside them and the queues' hand-overs left the GPU idle (0.4 - 3.8 ms a
    // frame, docs/architecture.md §8.35).
    bool asyncCompute = false;
    // The hits' continuations queued and traced together after the GI (PathTracer.Indirect.Continue): inline, the few
    // lanes of a wave that continued held up the whole wave (terrain_forest's GI 5.8 -> 5.0 ms still, 6.9 -> 5.8 ms
    // moving).
    bool deferContinuations = true;
    // A hit that does not train, in a cell that does not know its light yet, takes a coarser cell's light instead of
    // continuing (most of a moving camera's continuations are of new cells: with deferContinuations 0.3 ms less
    // moving).
    bool coarseFallback = true;
    // The opacity micromaps' two states for the GI's rays (no alpha tests where micromaps exist; unknown
    // micro-triangles as the bake rounded them): 0 off, 1 the rays, their continuations and the hits' shadow rays,
    // 2 not the shadow rays. Biased: the GI about 0.5 - 0.7% darker in dense foliage (terrain_forest: 1 saves 0.7 -
    // 0.8 ms, 0.7% darker, 8 x 8 blocks 2.7% at p90; 2 saves 0.5 ms, 0.5% darker, 2.0%).
    u32 twoState = 0;
    // At rates 2 and 4: a pixel the GI did not trace this frame takes the ray the previous frame traced nearest to it
    // (its own at rate 2, reprojected, its surface fitting) before its neighbours' mean: noise from pixel to pixel,
    // as at rate 1, where the mean's blotches flickered through DLSS (sponza at rate 2: 3.3% of the pixels flickering
    // without, 0.56% with, 0.18% at rate 1; the upsampling 0.07 - 0.09 ms longer).
    bool interleave = true;
    // The GI's samples resampled across frames and pixels (ReSTIR GI, PathTracer.Indirect.Reuse; kIndirectReuse*): a
    // ray per pixel gives noise from pixel to pixel, which DLSS Ray Reconstruction denoises and reuse would turn into
    // correlated blotches that flicker through it, but NRD, TAA alone or no denoiser show as noise. At the full
    // resolution only in frames at rate 1 (above): a camera moving at kIndirectRateAuto's rate 2 pauses it.
    u32 reuse = kIndirectReuseAuto;
    // Frames' worth of samples the previous frame's reservoirs count at most (their confidence): longer, a frame's
    // light is smoother, but each sample lives longer, and a denoiser, which averages the frames itself, keeps what
    // they share as blotches (sponza through NRD: at 2 the blocks of 8 x 8 pixels moved a tenth less than at 8 and lay
    // a tenth nearer to the reference, at rest; 6% nearer moving; through TAA alone the pixels flickered a third more).
    u32 reuseHistory = kIndirectReuseHistoryAuto;
    // Spatial rounds: the pixels of 8 x 8 blocks meet in pairs that trade samples, a new pairing a round (each a
    // visibility ray per pixel, reuseVisibility 1 and 2).
    u32 reuseRounds = 1;
    // How the reuse tests visibility (gpu::kIndirectReuseVisibility*): 0 a march over the frame's depth (no ray), 1 a
    // ray for the spatial partner's sample (the temporal tests on the screen), 2 a ray for every test (unbiased; the
    // rays took 2.4 of terrain_forest's 2.83 ms).
    u32 reuseVisibility = 1;
    // The reuse at half the resolution: the GI traces one pixel of each 2 x 2 (in turn, IndirectFrame::rate 4), the
    // reuse resamples the traced texels' samples, and PathTracer.Indirect.Resolve evaluates the final samples of 4
    // texels on a spiral around each pixel (turned every frame) at its surface. A quarter of the rays and of the
    // reuse's work, at rest and moving alike (the reuse runs at every rate then); the denoisers are told the quarter
    // (slots::kSignalSampleRate) and NRD accumulates twice as long.
    bool reuseHalf = true;
    // After the temporal step, a reservoir whose light is more than reuseOutliers times its 8 x 8 block's mean is
    // emptied (0: off; never while accumulating): a rare bright sample that the history keeps and the spatial rounds
    // and the resolve spread turned into a blotch a few pixels wide, which NRD's history reconstruction after a
    // disocclusion widened into a square.
    float reuseOutliers = 40.0f;
    // The world radiance cache's young cells trace rays of their own (PathTracer.Indirect.CacheTrace): a cell trained
    // this frame whose slow mean holds fewer than cacheOwnSamples samples traces cacheOwnRays cosine rays from a point
    // of it, for its light beyond (0: none; the hits' continuations alone).
    u32 cacheOwnRays = 2;
    float cacheOwnSamples = 32.0f;
    // The GI's and the reflections' rays end at their first hit, its direct light and what its cell knows of the light
    // beyond: every bounce after it is the cache's, whose cells trace rays of their own, a young one cacheOwnRays a
    // frame it is hit, the others one for every eight hits. Off: hits continue, all in cells that know nothing and a
    // share (training) of the others; so do they with cacheOwnRays 0, and where the hits do not read the cache (cache
    // not kIndirectCacheHit).
    bool oneBounce = true;

    bool operator==(const HybridIndirectSettings&) const = default;
};

} // namespace air::pt
