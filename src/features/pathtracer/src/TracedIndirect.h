#pragma once

// The hybrid's ray-traced GI and reflections (docs/architecture.md §8.35, HybridIndirectSettings.h): compute passes
// after the first surface's direct light, before PathTracer.Resolve. Mode A: after the kernel's trace (which computed
// the first surface's emission and direct light alone, kFlagExternalGi) and ReSTIR DI. Mode B (a frame of the
// hybrid's own, no kernel for the first surface): after PathTracer.HybridDirectLight, before PathTracer.HybridCompose,
// which adds their parts.
//   PathTracer.Indirect.Light        mode B without ReSTIR DI: the emitters' light sample, before the hybrid's direct
//                                    light (AddLightSamplePass)
//   PathTracer.Indirect.CacheClear   when the cache starts afresh (a new scene, its first frame, a new size)
//   PathTracer.Indirect.Gi           a ray per traced pixel (IndirectGi.hlsl), on the compute queue
//   PathTracer.Indirect.Continue     the GI's hits' continuations, queued by it (indirectDefer), one thread each
//   PathTracer.Indirect.Reuse        with sample reuse (HybridIndirectSettings::reuse): every pixel's GI resampled
//                                    from the GI's samples, the previous frame's and its neighbours' (ReSTIR GI)
//   PathTracer.Indirect.Resolve      with the reuse at half the resolution: every pixel's GI from the final reservoirs
//                                    of the 2 x 2 traced texels around it (HybridIndirectSettings::reuseHalf)
//   PathTracer.Indirect.Upsample     at a reduced rate without reuse: every pixel's GI from the traced ones around it
//   PathTracer.Indirect.Keep         the automatic rate's first frame of a moving camera, at rate 1: the rays rate 2
//                                    would have traced, as the next frame's history (HybridIndirectSettings::rate)
//   PathTracer.Indirect.Reflect      the specular light: screen space first, rays where it has no answer
//   PathTracer.Indirect.CacheTrace   the cache's young cells trace rays of their own
//   (HybridIndirectSettings::cacheOwnRays) PathTracer.Indirect.CacheUpdate  folds the frame's training into the cache,
//   on the compute queue PathTracer.Indirect.Composite    adds both lobes to the accumulation and the denoisers'
//   signals (or a debug view;
//                                    in mode B writes them as the frame's parts)
// Owns the world radiance cache (WorldCache.hlsli), which lives across frames, and the debug views' accumulation.

#include "air/features/pathtracer/HybridIndirectSettings.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/Camera.h"
#include "air/renderer/ShaderLoader.h"
#include "air/rhi/RHIDevice.h"

#include "HybridIndirectShared.h"
#include "MirrorFilter.h"

#include <array>
#include <filesystem>

namespace air::pt
{

class CloudMarcher;

// The cache as the passes bind it, for another feature's rays whose hits are shaded with it and train it.
struct IndirectCacheBinding
{
    gpu::IndirectConstants base; // the scene's indices and the frame's IndirectFrame (indirectData, indirectOffset)
    rdg::BufferRef keys;         // RWByteAddressBuffer
    rdg::BufferRef cells;        // StructuredBuffer<CacheCell>
    rdg::BufferRef sums;         // RWByteAddressBuffer
    rdg::BufferRef list;         // RWByteAddressBuffer
    rdg::BufferRef args;         // RWByteAddressBuffer
};

// Passes of another feature added with the cache bound, after the GI and before the reflections (which take the
// frame's light the screen shows) and the cache's update: the water's refraction (WaterRefract.h).
class IndirectCacheUser
{
public:
    // Before AddPasses, where TracedIndirect::Frame::asksCache is set: the cells it shows (CacheAsk). They trace and
    // learn their light before AddPasses' passes run.
    virtual void AddAsks(rdg::RenderGraph&, const IndirectCacheBinding&) const {}
    virtual void AddPasses(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const = 0;

protected:
    ~IndirectCacheUser() = default;
};

// The camera's motion from `previous` to `camera` in pixels of the render height
// (HybridIndirectSettings::motionPixels): its turn's (as the clusters' motionPixels) and its translation's as a point 5
// m away sees it (the image's motion depends on the depths, which the CPU does not know), and a zoom's at the image's
// top and bottom.
float CameraMotionPixels(const renderer::Camera& previous, const renderer::Camera& camera, u32 renderHeight);

class TracedIndirect
{
public:
    explicit TracedIndirect(rhi::Device& device);
    ~TracedIndirect();

    TracedIndirect(const TracedIndirect&) = delete;
    TracedIndirect& operator=(const TracedIndirect&) = delete;

    // Loads the Indirect*.cs shaders from shaderDir; the pipelines are created when first used.
    void Initialize(const std::filesystem::path& shaderDir);
    bool IsAvailable() const;

    // What the frame gives the passes.
    struct Frame
    {
        u32 width = 0;
        u32 height = 0;
        float verticalFov = 0.0f; // the camera's (the cache's cells span about as many pixels at any distance)
        // The scene's bindless indices the integrator reads (frameData .. skyTable); the rest is filled in here.
        gpu::IndirectConstants scene{};
        rdg::BufferRef primaryHits;   // this frame's first surfaces (the kernel's PrimaryHit per pixel)
        rdg::TextureRef accumulation; // the frame's samples, which the composite adds to
        // The first surfaces' direct light the reflections take where the screen shows what they reflect, written
        // before these passes, rgb / a its mean in nits (through the air in front and with the surfaces' emission,
        // which the reflections take off): in mode A the frame's samples after the kernel and ReSTIR DI (rgb their sum,
        // a their count), in mode B the hybrid's PathTracer.DirectLight (rgb exposed, a the exposure).
        rdg::TextureRef surfaceLight;
        // The air's light surfaceLight holds in front of each surface, where the air is lit (pathtracer.airShadows):
        // rgb exposed, a 1 (0: the tables' light), render size; the kernel's samples' in mode A,
        // PathTracer.HybridDirectLight's in mode B (a 0 for the water kernel's pixels). Invalid: the tables' light.
        rdg::TextureRef airLight;
        rdg::TextureRef viewDepth; // the guides (slots::kViewDepth ...)
        rdg::TextureRef normalRoughness;
        rdg::TextureRef diffuseAlbedo;
        rdg::TextureRef specularAlbedo;
        rdg::TextureRef emission;       // the emission guide (invalid: none)
        rdg::TextureRef diffuseSignal;  // the denoisers' signals (invalid: none)
        rdg::TextureRef specularSignal; // the denoisers' signals (invalid: none)
        // A denoiser takes the frame's light by lobe (slots::kDiffuseSignal), from these passes or, in mode B, from the
        // hybrid's composition of their parts: what kIndirectReuseHistoryAuto goes by.
        bool denoised = false;
        // Mode B (a frame of the hybrid's own): the composite writes the lit frame's parts (Output) for the hybrid's
        // composition instead of adding them to the accumulation and the signals.
        bool exportParts = false;
        // AddLightSamplePass ran this frame: in the lit view the reflections add the emitters their rays reach, weighed
        // against it, to the accumulation (their rays traced, never marched on screen).
        bool emitterMis = false;
        // The frame's samples, which take the mirror image in plain water (gpu::kWaterMirrorPlain in the frame's data;
        // invalid: the reflections are every surface's) through `mirrorFilter`. In the lit view of mode B.
        rdg::TextureRef waterMirror;
        MirrorFilter* mirrorFilter = nullptr;
        const CloudMarcher* clouds = nullptr; // its maps, which the rays' misses read (null: none this frame)
        // Passes of others with the cache (null: none).
        std::array<const IndirectCacheUser*, 2> cacheUsers{};
        bool asksCache = false; // one of them asks for cells (WorldCache.hlsli's CacheAsk)
        u32 view = gpu::kIndirectViewLit;
        bool accumulating = false;      // the path tracer accumulates frames (the screen's light holds earlier frames)
        bool resetViews = false;        // the frame's kFlagReset: the debug views' accumulation starts again
        u64 sceneVersion = 0;           // GpuScene::version: a new one empties the cache
        renderer::WorldPosition origin; // GpuScene::origin
        rdg::TextureRef motionVectors;  // the guides' (HybridIndirectSettings::interleave; invalid: no history)
        float exposure = 1.0f;          // FrameData::exposure (the history's light is exposed)
        float cameraMotion = 0.0f;      // since the previous frame, CameraMotionPixels (kIndirectRateAuto)
        // DLSS Ray Reconstruction denoises the frame (slots::kRayReconstruction): kIndirectReuseAuto reuses nothing.
        bool rayReconstruction = false;
        bool historyValid = true; // the previous frame's samples may be reused (slots::kHistoryReset's opposite)
    };

    // With Frame::exportParts in the lit view, the frame's parts as HybridDirect.h's HybridIndirect takes them (RGBA16F
    // at the render size: rgb the light the first surface reflects through each lobe towards the camera, exposed and
    // through the air and the cloud layer in front; a the lobe's ray's length; zero where the first surface is not the
    // passes', the sky and water); otherwise invalid (the composite added them).
    struct Output
    {
        rdg::TextureRef diffuse;
        rdg::TextureRef specular;
    };

    Output AddPasses(rdg::RenderGraph& graph, const HybridIndirectSettings& settings, const Frame& frame);

    // Mode B without ReSTIR DI (docs/architecture.md §8.35): the emissive triangles' light at the first surfaces, one
    // light sample a pixel in place of the hybrid's own, its specular part weighed against the reflections' rays
    // (Frame::emitterMis then), added to the frame's samples (the accumulation) and its diffuse part to the diffuse
    // signal where the emitters' direct light goes to the denoisers. After the first surfaces (the hybrid's and the
    // water kernel's), before PathTracer.HybridDirectLight. Takes the Frame's width, height, scene, primaryHits,
    // accumulation, diffuseSignal and clouds.
    void AddLightSamplePass(rdg::RenderGraph& graph, const HybridIndirectSettings& settings, const Frame& frame);

    // The GI's rate in the last frame AddPasses added (1, 2 or 4; 0: none yet).
    u32 GetRate() const { return mRate; }
    // Whether the last frame AddPasses added resampled the GI's samples (HybridIndirectSettings::reuse).
    bool Reuses() const { return mReuseHistory != 0; }
    // The frames' worth of samples its reservoirs could count from the previous one (reuseHistory; 0: no reuse).
    u32 GetReuseHistory() const { return mReuseHistory; }

private:
    void AllocateCache(u32 slots);
    void ReleaseCache();
    void AllocateHistory(u32 width, u32 height);
    void ReleaseHistory();
    void AllocateReservoirs(u32 width, u32 height);
    void ReleaseReservoirs();

    rhi::Device& mDevice;
    renderer::LazyComputePipeline mGi;
    renderer::LazyComputePipeline mContinue;
    renderer::LazyComputePipeline mUpsample;
    renderer::LazyComputePipeline mReflect;
    renderer::LazyComputePipeline mReflectWater;
    renderer::LazyComputePipeline mCacheUpdate;
    renderer::LazyComputePipeline mCacheTrace;
    renderer::LazyComputePipeline mCacheClear;
    renderer::LazyComputePipeline mComposite;
    renderer::LazyComputePipeline mLight;
    renderer::LazyComputePipeline mReuse;
    renderer::LazyComputePipeline mResolve;
    renderer::LazyComputePipeline mGiSamples; // the GI and its continuations writing samples for the reuse
    renderer::LazyComputePipeline mContinueSamples;

    // The cache: keys (fingerprint and frame per slot), cells (CacheCell), the frame's sums (8 uints per slot).
    rhi::BufferHandle mKeys;
    rhi::BufferHandle mCells;
    rhi::BufferHandle mSums;
    rhi::Access mKeysAccess = rhi::Access::None;
    rhi::Access mCellsAccess = rhi::Access::None;
    rhi::Access mSumsAccess = rhi::Access::None;
    u32 mSlots = 0;
    bool mCacheValid = false;
    u64 mSceneVersion = 0;
    u32 mCacheFrame = 0;

    // kIndirectRateAuto: whether the camera moves (with the hysteresis of HybridIndirectSettings::motionPixels), the
    // frames it has stood still since, and the rate of the last frame.
    bool mMoving = false;
    u32 mStillFrames = 0;
    u32 mRate = 0;

    // The interleaved short history (rates 2 and 4): the GI's traced light (RGBA16F) and the traced pixels' surfaces
    // (RGBA32F) at the traced size, a pair each, this frame's written and the previous frame's read in turn. Kept at
    // rest under kIndirectRateAuto (rate 2's size), so that a camera starting to move allocates nothing.
    rhi::TextureHandle mHistoryLight[2][2];
    rhi::TextureHandle mHistorySurface[2];
    rhi::Access mHistoryLightAccess[2][2] = {{rhi::Access::None, rhi::Access::None},
                                             {rhi::Access::None, rhi::Access::None}};
    rhi::Access mHistorySurfaceAccess[2] = {rhi::Access::None, rhi::Access::None};
    u32 mHistoryWidth = 0;
    u32 mHistoryHeight = 0;
    u32 mHistoryParity = 0;
    u32 mHistoryRate = 0;
    u32 mHistoryFrame = 0; // the cache frame that wrote it (0: none)
    float mHistoryExposure = 0.0f;
    renderer::WorldPosition mHistoryOrigin;

    // Sample reuse: the final reservoirs at the traced size (IndirectHistory), this frame's written and the previous
    // frame's read in turn; made when reuse first runs, released when it stops.
    rhi::BufferHandle mReservoirs[2];
    rhi::Access mReservoirsAccess[2] = {rhi::Access::None, rhi::Access::None};
    u32 mReservoirsWidth = 0;
    u32 mReservoirsHeight = 0;
    u32 mReservoirsParity = 0;
    u32 mReservoirsFrame = 0; // the cache frame that wrote them (0: none)
    float mReservoirsExposure = 0.0f;
    renderer::WorldPosition mReservoirsOrigin;
    u32 mReuseHistory = 0;

    // The debug views' accumulation (RGBA32F at the render size), made when a view first runs.
    rhi::TextureHandle mViews;
    rhi::Access mViewsAccess = rhi::Access::None;
    u32 mViewsWidth = 0;
    u32 mViewsHeight = 0;
};

} // namespace air::pt
