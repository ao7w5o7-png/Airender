#include "TracedIndirect.h"

#include "CloudMarcher.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace air::pt
{

using rhi::Access;

namespace
{

// Where the cache's buffers rest between frames: the keys and sums are written by every pass that uses them, the
// cells read by all but the update.
constexpr Access kKeysRest = Access::UAVCompute;
constexpr Access kCellsRest = Access::SRVCompute;
constexpr Access kViewsRest = Access::UAVCompute;
// The interleaved history's textures rest as the next frame's upsample reads them, the reservoirs as the next frame's
// reuse reads them.
constexpr Access kHistoryRest = Access::SRVCompute;
constexpr Access kReservoirsRest = Access::SRVCompute;

constexpr u32 kMinCacheLog2 = 12;
constexpr u32 kMaxCacheLog2 = 21; // the clear pass's groups fit one dispatch dimension

// The distance at which CameraMotionPixels takes a translation's motion.
constexpr float kMotionDistance = 5.0f; // metres

u32 Groups(u32 n, u32 size)
{
    return (n + size - 1) / size;
}

// The GI's traced image at a rate: a texel per pixel, per two side by side, per 2 x 2.
u32 TracedWidth(u32 width, u32 rate)
{
    return rate == 1 ? width : (width + 1) / 2;
}

u32 TracedHeight(u32 height, u32 rate)
{
    return rate == 4 ? (height + 1) / 2 : height;
}

} // namespace

float CameraMotionPixels(const renderer::Camera& previous, const renderer::Camera& camera, u32 renderHeight)
{
    const float tanHalf = std::tan(0.5f * camera.verticalFov);
    const float focal = float(renderHeight) / (2.0f * std::max(tanHalf, 1e-6f)); // pixels per radian at the centre
    // The angle between the views (from the chord: exact for the small angles that matter here, where acos is not).
    const float chord = hlsl::length(camera.Forward() - previous.Forward());
    const float turn = 2.0f * std::asin(std::min(0.5f * chord, 1.0f));
    const float shift = hlsl::length(camera.position - previous.position) / kMotionDistance;
    const float zoom = std::abs(tanHalf / std::max(std::tan(0.5f * previous.verticalFov), 1e-6f) - 1.0f);
    return (turn + shift) * focal + zoom * 0.5f * float(renderHeight);
}

TracedIndirect::TracedIndirect(rhi::Device& device) : mDevice(device) {}

TracedIndirect::~TracedIndirect()
{
    ReleaseCache();
    if (mViews.IsValid())
    {
        mDevice.DestroyTexture(mViews);
    }
    ReleaseHistory();
    ReleaseReservoirs();
    for (renderer::LazyComputePipeline* p :
         {&mGi, &mContinue, &mUpsample, &mReflect, &mReflectWater, &mCacheUpdate, &mCacheTrace, &mCacheClear,
          &mComposite, &mLight, &mReuse, &mResolve, &mGiSamples, &mContinueSamples})
    {
        p->Destroy(mDevice);
    }
}

void TracedIndirect::Initialize(const std::filesystem::path& shaderDir)
{
    const u32 bytes = sizeof(gpu::IndirectConstants);
    mGi.Load(mDevice, shaderDir, "IndirectGi.cs", "PathTracer.Indirect.Gi", bytes);
    mContinue.Load(mDevice, shaderDir, "IndirectContinue.cs", "PathTracer.Indirect.Continue", bytes);
    mUpsample.Load(mDevice, shaderDir, "IndirectUpsample.cs", "PathTracer.Indirect.Upsample",
                   sizeof(gpu::IndirectUpsampleConstants));
    mReflect.Load(mDevice, shaderDir, "IndirectReflect.cs", "PathTracer.Indirect.Reflect", bytes);
    mReflectWater.Load(mDevice, shaderDir, "IndirectReflectWater.cs", "PathTracer.Indirect.ReflectWater", bytes);
    mCacheUpdate.Load(mDevice, shaderDir, "IndirectCacheUpdate.cs", "PathTracer.Indirect.CacheUpdate", bytes);
    mCacheTrace.Load(mDevice, shaderDir, "IndirectCacheTrace.cs", "PathTracer.Indirect.CacheTrace", bytes);
    mCacheClear.Load(mDevice, shaderDir, "IndirectCacheClear.cs", "PathTracer.Indirect.CacheClear", bytes);
    mComposite.Load(mDevice, shaderDir, "IndirectComposite.cs", "PathTracer.Indirect.Composite", bytes);
    mLight.Load(mDevice, shaderDir, "IndirectLight.cs", "PathTracer.Indirect.Light", bytes);
    mResolve.Load(mDevice, shaderDir, "IndirectResolve.cs", "PathTracer.Indirect.Resolve",
                  sizeof(gpu::IndirectReuseConstants));
    mReuse.Load(mDevice, shaderDir, "IndirectReuse.cs", "PathTracer.Indirect.Reuse",
                sizeof(gpu::IndirectReuseConstants));
    mGiSamples.Load(mDevice, shaderDir, "IndirectGiSamples.cs", "PathTracer.Indirect.GiSamples", bytes);
    mContinueSamples.Load(mDevice, shaderDir, "IndirectContinueSamples.cs", "PathTracer.Indirect.ContinueSamples",
                          bytes);
    if (!IsAvailable())
    {
        AIR_LOG(Warning, "PathTracer", "hybridIndirect unavailable (shaders did not load)");
    }
}

bool TracedIndirect::IsAvailable() const
{
    return mGi.IsAvailable() && mContinue.IsAvailable() && mUpsample.IsAvailable() && mReflect.IsAvailable() &&
           mCacheUpdate.IsAvailable() && mCacheClear.IsAvailable() && mComposite.IsAvailable() &&
           mLight.IsAvailable() && mReuse.IsAvailable() && mResolve.IsAvailable() && mGiSamples.IsAvailable() &&
           mContinueSamples.IsAvailable() && mCacheTrace.IsAvailable() && mReflectWater.IsAvailable();
}

void TracedIndirect::AllocateCache(u32 slots)
{
    ReleaseCache();
    const auto usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource;
    mKeys = mDevice.CreateBuffer(
        {.size = u64(slots) * 8, .stride = 0, .usage = usage, .debugName = "PathTracer.Indirect.CacheKeys"});
    mCells = mDevice.CreateBuffer({.size = u64(slots) * sizeof(gpu::CacheCell),
                                   .stride = sizeof(gpu::CacheCell),
                                   .usage = usage,
                                   .debugName = "PathTracer.Indirect.CacheCells"});
    mSums = mDevice.CreateBuffer({.size = u64(slots) * gpu::kCacheSumBytes,
                                  .stride = 0,
                                  .usage = usage,
                                  .debugName = "PathTracer.Indirect.CacheSums"});
    mKeysAccess = mCellsAccess = mSumsAccess = Access::None;
    mSlots = slots;
    mCacheValid = false;
}

void TracedIndirect::ReleaseCache()
{
    for (rhi::BufferHandle* buffer : {&mKeys, &mCells, &mSums})
    {
        if (buffer->IsValid())
        {
            mDevice.DestroyBuffer(*buffer);
        }
        *buffer = {};
    }
    mSlots = 0;
    mCacheValid = false;
}

void TracedIndirect::AllocateHistory(u32 width, u32 height)
{
    ReleaseHistory();
    const auto usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource;
    static constexpr const char* kLight[2][2] = {
        {"PathTracer.Indirect.TracedDiffuse.A", "PathTracer.Indirect.TracedSpecular.A"},
        {"PathTracer.Indirect.TracedDiffuse.B", "PathTracer.Indirect.TracedSpecular.B"}};
    static constexpr const char* kSurface[2] = {"PathTracer.Indirect.TracedSurface.A",
                                                "PathTracer.Indirect.TracedSurface.B"};
    for (u32 parity = 0; parity < 2; ++parity)
    {
        for (u32 lobe = 0; lobe < 2; ++lobe)
        {
            mHistoryLight[parity][lobe] = mDevice.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                                                 .width = width,
                                                                 .height = height,
                                                                 .usage = usage,
                                                                 .debugName = kLight[parity][lobe]});
            mHistoryLightAccess[parity][lobe] = Access::None;
        }
        mHistorySurface[parity] = mDevice.CreateTexture({.format = rhi::Format::RGBA32_FLOAT,
                                                         .width = width,
                                                         .height = height,
                                                         .usage = usage,
                                                         .debugName = kSurface[parity]});
        mHistorySurfaceAccess[parity] = Access::None;
    }
    mHistoryWidth = width;
    mHistoryHeight = height;
    mHistoryFrame = 0;
}

void TracedIndirect::ReleaseHistory()
{
    for (u32 parity = 0; parity < 2; ++parity)
    {
        for (rhi::TextureHandle* texture :
             {&mHistoryLight[parity][0], &mHistoryLight[parity][1], &mHistorySurface[parity]})
        {
            if (texture->IsValid())
            {
                mDevice.DestroyTexture(*texture);
            }
            *texture = {};
        }
    }
    mHistoryWidth = 0;
    mHistoryHeight = 0;
    mHistoryFrame = 0;
}

void TracedIndirect::AllocateReservoirs(u32 width, u32 height)
{
    ReleaseReservoirs();
    static constexpr const char* kNames[2] = {"PathTracer.Indirect.Reservoirs.A", "PathTracer.Indirect.Reservoirs.B"};
    for (u32 parity = 0; parity < 2; ++parity)
    {
        mReservoirs[parity] =
            mDevice.CreateBuffer({.size = u64(width) * height * sizeof(gpu::IndirectHistory),
                                  .stride = sizeof(gpu::IndirectHistory),
                                  .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                  .debugName = kNames[parity]});
        mReservoirsAccess[parity] = Access::None;
    }
    mReservoirsWidth = width;
    mReservoirsHeight = height;
    mReservoirsFrame = 0;
}

void TracedIndirect::ReleaseReservoirs()
{
    for (rhi::BufferHandle& buffer : mReservoirs)
    {
        if (buffer.IsValid())
        {
            mDevice.DestroyBuffer(buffer);
        }
        buffer = {};
    }
    mReservoirsWidth = 0;
    mReservoirsHeight = 0;
    mReservoirsFrame = 0;
}

TracedIndirect::Output TracedIndirect::AddPasses(rdg::RenderGraph& graph, const HybridIndirectSettings& settings,
                                                 const Frame& frame)
{
    AIR_CHECK(frame.primaryHits.IsValid() && frame.accumulation.IsValid() && frame.surfaceLight.IsValid() &&
                  frame.viewDepth.IsValid() && frame.normalRoughness.IsValid() && frame.diffuseAlbedo.IsValid() &&
                  frame.specularAlbedo.IsValid(),
              "PathTracer.Indirect: the first surfaces, the accumulation, the surfaces' light and the guides must be "
              "given");
    const u32 width = frame.width;
    const u32 height = frame.height;
    const u32 slots = 1u << std::clamp(settings.cacheSizeLog2, kMinCacheLog2, kMaxCacheLog2);
    if (slots != mSlots)
    {
        AllocateCache(slots);
    }
    const bool clear = !mCacheValid || frame.sceneVersion != mSceneVersion;
    mCacheValid = true;
    mSceneVersion = frame.sceneVersion;
    ++mCacheFrame;

    // The frame's rate. kIndirectRateAuto: 2 while the camera moves, 1 at rest. It moves once its motion in a frame
    // exceeds motionPixels, and stands still again once that has stayed under half of it for motionHold frames (the
    // editor's mouse turns it in steps of about 4 pixels, and some frames of a slow turn have none).
    // While accumulating, 1. The interleaved history (rates 2 and 4, not while accumulating, where it adds nothing):
    // the GI writes into this frame's pair of textures, which the next frame's upsample reads with the surfaces this
    // one's keeps. Under kIndirectRateAuto the first frame that moves stays at rate 1 and keeps the rays rate 2 would
    // have traced (PathTracer.Indirect.Keep), so that the next frame's untraced pixels find their own rays there, not
    // their neighbours' mean.
    // Sample reuse (HybridIndirectSettings::reuse): the GI writes its samples as reservoirs, which
    // PathTracer.Indirect.Reuse resamples with the previous frame's final ones and its neighbours' into every pixel's
    // GI (no upsampling, no interleaved history). It runs in frames at rate 1 only (under kIndirectRateAuto while the
    // camera stands still; a moving camera pauses it for rate 2's interleaved history), where every pixel has a sample
    // of its own: a pixel without one has nothing that reaches the part of its hemisphere no other pixel's ray could
    // (each pixel's normal tilted by its normal map, its jittered point seeing past another edge), and at rate 2 the
    // reuse lost 0.7% of sponza's light with a still camera, 2% while moving (terrain_forest's 5%). At rate 1 while
    // moving, terrain_forest's frame through NRD took 17.4 ms (11.5 ms at rate 2 without reuse); a fixed indirectRate 1
    // still reuses there. At half the resolution (reuseHalf) the reuse runs at rate 4 at rest and moving alike: each
    // traced texel's surface has a sample of its own, and PathTracer.Indirect.Resolve gives every pixel the samples of
    // the texels around it.
    const bool reuseWanted = settings.reuse == kIndirectReuseAlways ||
                             (settings.reuse == kIndirectReuseAuto && !frame.accumulating && !frame.rayReconstruction);
    const bool half = reuseWanted && settings.reuseHalf;
    const bool autoRate = settings.rate == kIndirectRateAuto;
    const bool wasMoving = mMoving;
    if (autoRate && !frame.accumulating)
    {
        const float threshold = std::max(settings.motionPixels, 0.0f);
        if (frame.cameraMotion > (mMoving ? 0.5f * threshold : threshold))
        {
            mMoving = true;
            mStillFrames = 0;
        }
        else if (mMoving && ++mStillFrames >= settings.motionHold)
        {
            mMoving = false;
        }
    }
    else
    {
        mMoving = false;
        mStillFrames = 0;
    }
    const bool canReuse =
        reuseWanted && (half || autoRate || settings.rate <= 1); // but while a moving camera pauses it
    const bool reuse = canReuse && (half || !mMoving);
    mReuseHistory = !reuse                                               ? 0u
                    : settings.reuseHistory != kIndirectReuseHistoryAuto ? std::min(settings.reuseHistory, 64u)
                    : frame.denoised                                     ? kIndirectReuseHistoryDenoised
                                                                         : kIndirectReuseHistoryAlone;
    const bool interleaveWanted = settings.interleave && frame.motionVectors.IsValid() && !frame.accumulating;
    const bool interleaved = interleaveWanted && !reuse;
    const bool keep = autoRate && interleaved && mMoving && !wasMoving;
    const u32 rate = half       ? 4u
                     : autoRate ? (mMoving && !keep ? 2u : 1u)
                                : (settings.rate >= 4   ? 4u
                                   : settings.rate >= 2 ? 2u
                                                        : 1u);
    AIR_CHECK(!reuse || rate == 1u || half,
              "PathTracer.Indirect.Reuse: the reuse needs every pixel's own sample (rate 1) or half the resolution");
    mRate = rate;
    const u32 traceWidth = TracedWidth(width, rate);
    const u32 traceHeight = TracedHeight(height, rate);
    const bool views = frame.view != gpu::kIndirectViewLit;
    const bool newViews = views && (!mViews.IsValid() || mViewsWidth != width || mViewsHeight != height);
    const bool signals = frame.diffuseSignal.IsValid() && frame.specularSignal.IsValid() && !views;
    // The reservoirs (at the traced size): the previous frame's are reused where it reused too, at this size, and the
    // history holds.
    if (reuse && (mReservoirsWidth != traceWidth || mReservoirsHeight != traceHeight || !mReservoirs[0].IsValid()))
    {
        AllocateReservoirs(traceWidth, traceHeight);
    }
    else if (!reuse && !(reuseWanted && autoRate) && mReservoirs[0].IsValid()) // kept while a moving camera pauses it
    {
        ReleaseReservoirs();
    }
    const bool reuseHistory =
        reuse && frame.historyValid && !clear && mReservoirsFrame != 0 && mReservoirsFrame + 1 == mCacheFrame;
    // Rays that end at their first hit need the cells' own rays, and a cache that knows something: in a frame that
    // starts afresh the hits in cells that know nothing continue (kIndirectFresh). An editor's slider changes the scene
    // and empties the cache every frame it is dragged.
    const bool oneBounce = settings.oneBounce && settings.cache == kIndirectCacheHit && settings.cacheOwnRays > 0;
    const bool fresh = clear || !frame.historyValid;
    const bool queued = settings.deferContinuations && (!oneBounce || fresh);
    gpu::IndirectFrame q{};
    // The render origin as whole cells of the largest size and the rest, so that the cells are the world's.
    const double step = double(1u << gpu::kCacheMaxLevel);
    const double cellX = std::floor(frame.origin.x / step);
    const double cellY = std::floor(frame.origin.y / step);
    const double cellZ = std::floor(frame.origin.z / step);
    q.originCellX = i32(i64(cellX));
    q.originCellY = i32(i64(cellY));
    q.originCellZ = i32(i64(cellZ));
    q.originRest = {float(frame.origin.x - cellX * step), float(frame.origin.y - cellY * step),
                    float(frame.origin.z - cellZ * step)};
    q.cellScale = std::max(settings.cellPixels, 0.1f) * 2.0f * std::tan(0.5f * frame.verticalFov) / float(height);
    q.rate = rate;
    q.flags =
        (clear ? gpu::kIndirectReset : 0u) | (settings.cache == kIndirectCacheDeep ? gpu::kIndirectCacheDeep : 0u) |
        (settings.cache == kIndirectCacheOff ? gpu::kIndirectNoCache : 0u) | (canReuse ? gpu::kIndirectNoLeaves : 0u) |
        (settings.roughFromCache ? gpu::kIndirectRoughCache : 0u) | (signals ? gpu::kIndirectSignals : 0u) |
        (frame.accumulating || settings.screenRoughness <= 0.0f ? gpu::kIndirectNoScreen : 0u) |
        (frame.resetViews || newViews ? gpu::kIndirectViewReset : 0u) |
        (settings.twoState >= 1 ? gpu::kIndirectTwoState : 0u) |
        (settings.twoState == 1 ? gpu::kIndirectTwoStateShadows : 0u) |
        (settings.coarseFallback ? gpu::kIndirectCoarseFallback : 0u) | (queued ? gpu::kIndirectDefer : 0u) |
        (oneBounce ? gpu::kIndirectOneBounce : 0u) | (fresh ? gpu::kIndirectFresh : 0u) |
        (frame.exportParts && !views ? gpu::kIndirectExport : 0u) |
        (frame.emitterMis && !views ? gpu::kIndirectEmitterMis : 0u) |
        (reuseHistory ? gpu::kIndirectReuseHistory : 0u) | (frame.accumulating ? gpu::kIndirectAccumulate : 0u);
    q.buckets = slots / gpu::kCacheBucketSlots;
    q.cacheFrame = mCacheFrame;
    q.training = std::clamp(settings.training, 0.0f, 1.0f);
    q.maxRoughness = std::clamp(settings.maxRoughness, 0.0f, 1.01f);
    q.screenRoughness = std::clamp(settings.screenRoughness, 0.0f, 1.0f);
    q.thickness = std::max(settings.screenThickness, 1e-4f);
    q.steps = std::clamp(settings.screenSteps, 1u, 256u);
    q.reach = std::max(settings.screenReach, 0.0f);
    q.maxAge = std::max(settings.maxAge, 1u);
    q.sampleCap = std::max(settings.sampleCap, 1.0f);
    q.minBlend = std::clamp(settings.minBlend, 0.0f, 1.0f);
    q.ownRays = settings.cache == kIndirectCacheOff ? 0u : std::min(settings.cacheOwnRays, 8u);
    q.ownSamples = std::max(settings.cacheOwnSamples, 0.0f);
    q.view = frame.view;
    q.traceWidth = traceWidth;
    q.traceHeight = traceHeight;
    q.listCapacity = slots;
    // Half the traced texels: 11% of terrain_forest's hits continue with a still camera, 33% moving; a start or a
    // camera that jumped (every hit continues) overflows into the GI's own continuations.
    q.continueCapacity = queued ? (traceWidth * traceHeight + 1) / 2 : 0u;
    if (reuse)
    {
        q.reuseHistory = mReuseHistory;
        q.reuseRounds = std::min(settings.reuseRounds, 4u);
        q.reuseVisibility = std::min(settings.reuseVisibility, kIndirectReuseVisibilityMax);
        q.outlierRatio = frame.accumulating ? 0.0f : std::max(settings.reuseOutliers, 0.0f);
        q.historyScale = mReservoirsExposure > 0.0f ? frame.exposure / mReservoirsExposure : 1.0f;
        q.originShift = {float(mReservoirsOrigin.x - frame.origin.x), float(mReservoirsOrigin.y - frame.origin.y),
                         float(mReservoirsOrigin.z - frame.origin.z)};
        mReservoirsParity ^= 1u;
        mReservoirsFrame = mCacheFrame;
        mReservoirsExposure = frame.exposure;
        mReservoirsOrigin = frame.origin;
    }
    const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(q), 16);
    std::memcpy(data.cpu, &q, sizeof(q));

    gpu::IndirectConstants base = frame.scene;
    base.indirectData = data.srv;
    base.indirectOffset = u32(data.offset);
    base.airLight = air::gpu::kInvalidIndex;

    const rdg::BufferRef keys = graph.ImportBuffer(mKeys, mKeysAccess, kKeysRest);
    const rdg::BufferRef cells = graph.ImportBuffer(mCells, mCellsAccess, kCellsRest);
    const rdg::BufferRef sums = graph.ImportBuffer(mSums, mSumsAccess, kKeysRest);
    mKeysAccess = kKeysRest;
    mCellsAccess = kCellsRest;
    mSumsAccess = kKeysRest;
    // The cells the frame trains (a count, then a slot each) and the update's dispatch, counted as they come.
    const u32 zero = 0;
    const u32 noGroups[3] = {0, 1, 1};
    struct Trained
    {
        rdg::BufferRef list;
        rdg::BufferRef args;
    };
    auto startList = [&]
    {
        return Trained{
            graph.UploadBuffer({.size = 4 + u64(slots) * 4,
                                .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                .debugName = "PathTracer.Indirect.CacheList"},
                               &zero, sizeof(zero)),
            graph.UploadBuffer({.size = sizeof(noGroups),
                                .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::Indirect,
                                .debugName = "PathTracer.Indirect.CacheArgs"},
                               noGroups, sizeof(noGroups))};
    };
    Trained trained = startList();

    const CloudMarcher* clouds = frame.clouds;
    const rdg::PassFlags async =
        settings.asyncCompute ? rdg::PassFlags::Compute | rdg::PassFlags::AsyncCompute : rdg::PassFlags::Compute;
    // The cache's buffers as the passes that read and train it bind them.
    auto declareCache = [=](rdg::PassBuilder& b, const Trained& into)
    {
        b.Read(cells, Access::SRVCompute);
        b.Write(keys, Access::UAVCompute);
        b.Write(sums, Access::UAVCompute);
        b.Write(into.list, Access::UAVCompute);
        b.Write(into.args, Access::UAVCompute);
        if (clouds)
        {
            clouds->DeclareReads(b);
        }
    };
    auto bindCache = [=](rdg::PassContext& ctx, gpu::IndirectConstants& c, const Trained& into)
    {
        c.cacheKeys = ctx.UAV(keys);
        c.cacheCells = ctx.SRV(cells);
        c.cacheSums = ctx.UAV(sums);
        c.cacheList = ctx.UAV(into.list);
        c.cacheArgs = ctx.UAV(into.args);
    };
    auto texture = [&](u32 w, u32 h, const char* name)
    {
        return graph.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                    .width = w,
                                    .height = h,
                                    .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                    .debugName = name});
    };

    if (clear)
    {
        const rhi::PipelineHandle pipeline = mCacheClear.Get(mDevice);
        graph.AddPass(
            "PathTracer.Indirect.CacheClear", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Write(keys, Access::UAVCompute);
                b.Write(cells, Access::UAVCompute);
                b.Write(sums, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectConstants c = base;
                c.cacheKeys = ctx.UAV(keys);
                c.cacheCells = ctx.UAV(cells);
                c.cacheSums = ctx.UAV(sums);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(Groups(slots, gpu::kCacheUpdateGroup), 1, 1);
            });
    }

    // The interleaved history (see the rate above): written at rates 2 and 4 and by a frame that keeps its rays for
    // rate 2, its textures kept at rest under kIndirectRateAuto.
    const bool history = interleaved && (rate > 1 || keep);
    const u32 historyRate = rate > 1 ? rate : 2u;
    bool previous = false;
    if (interleaveWanted && (rate > 1 || autoRate)) // under kIndirectRateAuto kept at rest, also where the reuse runs
    {
        const u32 historyWidth = TracedWidth(width, historyRate);
        const u32 historyHeight = TracedHeight(height, historyRate);
        if (mHistoryWidth != historyWidth || mHistoryHeight != historyHeight || !mHistorySurface[0].IsValid())
        {
            AllocateHistory(historyWidth, historyHeight);
        }
    }
    else if (mHistorySurface[0].IsValid())
    {
        ReleaseHistory();
    }
    if (history)
    {
        previous = rate > 1 && !clear && mHistoryFrame != 0 && mHistoryFrame + 1 == mCacheFrame && mHistoryRate == rate;
        mHistoryParity ^= 1u;
    }
    auto importHistory = [&](rhi::TextureHandle handle, Access& access)
    {
        const rdg::TextureRef ref = graph.ImportTexture(handle, access, kHistoryRest);
        access = kHistoryRest;
        return ref;
    };
    const u32 now = mHistoryParity;
    const u32 before = now ^ 1u;
    rdg::TextureRef historyDiffuse;
    rdg::TextureRef historySpecular;
    rdg::TextureRef historySurface;
    rdg::TextureRef keptSurface;
    if (previous)
    {
        historyDiffuse = importHistory(mHistoryLight[before][0], mHistoryLightAccess[before][0]);
        historySpecular = importHistory(mHistoryLight[before][1], mHistoryLightAccess[before][1]);
        historySurface = importHistory(mHistorySurface[before], mHistorySurfaceAccess[before]);
    }
    if (history)
    {
        keptSurface = importHistory(mHistorySurface[now], mHistorySurfaceAccess[now]);
    }
    const gpu::float3 originShift = {float(mHistoryOrigin.x - frame.origin.x), float(mHistoryOrigin.y - frame.origin.y),
                                     float(mHistoryOrigin.z - frame.origin.z)};
    const float historyScale = mHistoryExposure > 0.0f ? frame.exposure / mHistoryExposure : 1.0f;
    mHistoryFrame = history ? mCacheFrame : 0;
    mHistoryRate = historyRate;
    mHistoryExposure = frame.exposure;
    mHistoryOrigin = frame.origin;

    // GI: a ray per traced pixel (at rate 1 into textures of the frame, which a frame that keeps its rays copies; with
    // reuse its samples, into reservoirs at the traced size).
    const rdg::BufferRef hits = frame.primaryHits;
    const bool tracedIntoHistory = history && rate > 1;
    rdg::TextureRef tracedDiffuse;
    rdg::TextureRef tracedSpecular;
    rdg::BufferRef samples;
    if (reuse)
    {
        samples = graph.CreateBuffer({.size = u64(traceWidth) * traceHeight * sizeof(gpu::IndirectReservoir),
                                      .stride = sizeof(gpu::IndirectReservoir),
                                      .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                      .debugName = "PathTracer.Indirect.Samples"});
    }
    else
    {
        tracedDiffuse = tracedIntoHistory ? importHistory(mHistoryLight[now][0], mHistoryLightAccess[now][0])
                                          : texture(traceWidth, traceHeight, "PathTracer.Indirect.TracedDiffuse");
        tracedSpecular = tracedIntoHistory ? importHistory(mHistoryLight[now][1], mHistoryLightAccess[now][1])
                                           : texture(traceWidth, traceHeight, "PathTracer.Indirect.TracedSpecular");
    }
    // What the GI and its continuations write: the traced light, or the samples.
    auto declareTraced = [=](rdg::PassBuilder& b)
    {
        if (samples.IsValid())
        {
            b.Write(samples, Access::UAVCompute);
            return;
        }
        b.Write(tracedDiffuse, Access::UAVCompute);
        b.Write(tracedSpecular, Access::UAVCompute);
    };
    auto bindTraced = [=](rdg::PassContext& ctx, gpu::IndirectConstants& c)
    {
        c.output0 = samples.IsValid() ? ctx.UAV(samples) : ctx.UAV(tracedDiffuse);
        c.output1 = samples.IsValid() ? air::gpu::kInvalidIndex : ctx.UAV(tracedSpecular);
    };
    // Its continuations, queued (a count, then IndirectFrame::continueCapacity entries) for the Continue pass and
    // counted into its dispatch.
    rdg::BufferRef queue;
    rdg::BufferRef queueArgs;
    if (queued)
    {
        const u32 header[4] = {};
        queue = graph.UploadBuffer({.size = gpu::kContinueHeader + u64(q.continueCapacity) * gpu::kContinueStride,
                                    .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                    .debugName = "PathTracer.Indirect.Continuations"},
                                   header, sizeof(header));
        queueArgs = graph.UploadBuffer({.size = sizeof(noGroups),
                                        .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::Indirect,
                                        .debugName = "PathTracer.Indirect.ContinueArgs"},
                                       noGroups, sizeof(noGroups));
    }
    {
        // With reuse its permutation that writes samples (IndirectGiSamples.hlsl), else the GI's light as before.
        const rhi::PipelineHandle pipeline = reuse ? mGiSamples.Get(mDevice) : mGi.Get(mDevice);
        graph.AddPass(
            "PathTracer.Indirect.Gi", async,
            [&](rdg::PassBuilder& b)
            {
                b.Read(hits, Access::SRVCompute);
                declareCache(b, trained);
                declareTraced(b);
                if (queue.IsValid())
                {
                    b.Write(queue, Access::UAVCompute);
                    b.Write(queueArgs, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectConstants c = base;
                c.primaryHits = ctx.SRV(hits);
                bindCache(ctx, c, trained);
                bindTraced(ctx, c);
                if (queue.IsValid())
                {
                    c.input0 = ctx.UAV(queue);
                    c.input1 = ctx.UAV(queueArgs);
                }
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(Groups(traceWidth, 8), Groups(traceHeight, 8), 1);
            });
    }
    if (queue.IsValid())
    {
        const rhi::PipelineHandle pipeline = reuse ? mContinueSamples.Get(mDevice) : mContinue.Get(mDevice);
        graph.AddPass(
            "PathTracer.Indirect.Continue", async,
            [&](rdg::PassBuilder& b)
            {
                b.Read(queue, Access::SRVCompute);
                b.Read(queueArgs, Access::IndirectArgs);
                declareCache(b, trained);
                declareTraced(b);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectConstants c = base;
                c.input0 = ctx.SRV(queue);
                bindCache(ctx, c, trained);
                bindTraced(ctx, c);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchIndirect(ctx.Get(queueArgs), 0);
            });
    }

    // Every pixel's GI from the traced ones around it.
    rdg::TextureRef diffuse = tracedDiffuse;
    rdg::TextureRef giSpecular = tracedSpecular;
    const rdg::TextureRef depth = frame.viewDepth;
    const rdg::TextureRef normals = frame.normalRoughness;
    const rdg::TextureRef diffuseAlbedo = frame.diffuseAlbedo;
    const rdg::TextureRef specularAlbedo = frame.specularAlbedo;
    if (reuse)
    {
        // Every traced texel's GI resampled from the GI's samples (this frame's at its traced pixels), the previous
        // frame's final reservoirs and its neighbours' in its 8 x 8 block (IndirectReuse.hlsl); at rate 1 shaded there,
        // at half the resolution by PathTracer.Indirect.Resolve.
        diffuse = texture(width, height, "PathTracer.Indirect.Diffuse");
        giSpecular = texture(width, height, "PathTracer.Indirect.GiSpecular");
        const rdg::TextureRef outDiffuse = diffuse;
        const rdg::TextureRef outSpecular = giSpecular;
        const u32 current = mReservoirsParity;
        const rdg::BufferRef reservoirs =
            graph.ImportBuffer(mReservoirs[current], mReservoirsAccess[current], kReservoirsRest);
        mReservoirsAccess[current] = kReservoirsRest;
        rdg::BufferRef last;
        if (reuseHistory)
        {
            const u32 older = current ^ 1u;
            last = graph.ImportBuffer(mReservoirs[older], mReservoirsAccess[older], kReservoirsRest);
            mReservoirsAccess[older] = kReservoirsRest;
        }
        const rdg::TextureRef motion = reuseHistory ? frame.motionVectors : rdg::TextureRef{};
        gpu::IndirectReuseConstants constants{};
        constants.frameData = base.frameData;
        constants.frameSlot = base.frameSlot;
        constants.tlas = base.tlas;
        constants.instances = base.instances;
        constants.materials = base.materials;
        constants.lights = base.lights;
        constants.instanceLights = base.instanceLights;
        constants.lightTree = base.lightTree;
        constants.bsdfLut = base.bsdfLut;
        constants.skyTable = base.skyTable;
        constants.indirectData = base.indirectData;
        constants.indirectOffset = base.indirectOffset;
        constants.cacheKeys = constants.cacheCells = constants.cacheSums = constants.cacheList = constants.cacheArgs =
            air::gpu::kInvalidIndex;
        const rhi::PipelineHandle pipeline = mReuse.Get(mDevice);
        graph.AddPass(
            "PathTracer.Indirect.Reuse", async,
            [&](rdg::PassBuilder& b)
            {
                b.Read(hits, Access::SRVCompute);
                b.Read(samples, Access::SRVCompute);
                if (last.IsValid())
                {
                    b.Read(last, Access::SRVCompute);
                }
                if (motion.IsValid())
                {
                    b.Read(motion, Access::SRVCompute);
                }
                b.Read(depth, Access::SRVCompute);
                b.Write(reservoirs, Access::UAVCompute);
                if (!half)
                {
                    b.Write(outDiffuse, Access::UAVCompute);
                    b.Write(outSpecular, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectReuseConstants c = constants;
                c.primaryHits = ctx.SRV(hits);
                c.initial = ctx.SRV(samples);
                c.previous = last.IsValid() ? ctx.SRV(last) : air::gpu::kInvalidIndex;
                c.history = ctx.UAV(reservoirs);
                c.motionVectors = motion.IsValid() ? ctx.SRV(motion) : air::gpu::kInvalidIndex;
                c.diffuse = half ? air::gpu::kInvalidIndex : ctx.UAV(outDiffuse);
                c.specular = half ? air::gpu::kInvalidIndex : ctx.UAV(outSpecular);
                c.viewDepth = ctx.SRV(depth);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                // Blocks moved by up to 7 texels a frame (IndirectReuse.hlsl): a group more each way.
                ctx.cmd.Dispatch(Groups(traceWidth + 7, 8), Groups(traceHeight + 7, 8), 1);
            });
        if (half)
        {
            // Every pixel's GI from the final reservoirs of the 2 x 2 texels around it (IndirectResolve.hlsl).
            const rhi::PipelineHandle resolve = mResolve.Get(mDevice);
            graph.AddPass(
                "PathTracer.Indirect.Resolve", async,
                [&](rdg::PassBuilder& b)
                {
                    b.Read(hits, Access::SRVCompute);
                    b.Read(reservoirs, Access::SRVCompute);
                    b.Write(outDiffuse, Access::UAVCompute);
                    b.Write(outSpecular, Access::UAVCompute);
                },
                [=](rdg::PassContext& ctx)
                {
                    gpu::IndirectReuseConstants c = constants;
                    c.primaryHits = ctx.SRV(hits);
                    c.initial = c.previous = c.motionVectors = c.viewDepth = air::gpu::kInvalidIndex;
                    c.history = ctx.SRV(reservoirs);
                    c.diffuse = ctx.UAV(outDiffuse);
                    c.specular = ctx.UAV(outSpecular);
                    ctx.cmd.SetPipeline(resolve);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(Groups(width, 8), Groups(height, 8), 1);
                });
        }
    }
    else if (rate > 1)
    {
        diffuse = texture(width, height, "PathTracer.Indirect.Diffuse");
        giSpecular = texture(width, height, "PathTracer.Indirect.GiSpecular");
        const rdg::TextureRef outDiffuse = diffuse;
        const rdg::TextureRef outSpecular = giSpecular;
        const rhi::PipelineHandle pipeline = mUpsample.Get(mDevice);
        gpu::IndirectUpsampleConstants upsample{};
        upsample.frameData = base.frameData;
        upsample.frameSlot = base.frameSlot;
        upsample.indirectData = base.indirectData;
        upsample.indirectOffset = base.indirectOffset;
        upsample.originShift = originShift;
        upsample.historyScale = historyScale;
        const rdg::TextureRef motion = frame.motionVectors;
        graph.AddPass(
            "PathTracer.Indirect.Upsample", async,
            [&](rdg::PassBuilder& b)
            {
                b.Read(tracedDiffuse, Access::SRVCompute);
                b.Read(tracedSpecular, Access::SRVCompute);
                b.Read(depth, Access::SRVCompute);
                b.Read(normals, Access::SRVCompute);
                b.Read(diffuseAlbedo, Access::SRVCompute);
                b.Read(hits, Access::SRVCompute);
                b.Write(outDiffuse, Access::UAVCompute);
                b.Write(outSpecular, Access::UAVCompute);
                if (historyDiffuse.IsValid())
                {
                    b.Read(historyDiffuse, Access::SRVCompute);
                    b.Read(historySpecular, Access::SRVCompute);
                    b.Read(historySurface, Access::SRVCompute);
                    b.Read(motion, Access::SRVCompute);
                }
                if (keptSurface.IsValid())
                {
                    b.Write(keptSurface, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectUpsampleConstants c = upsample;
                const bool read = historyDiffuse.IsValid();
                c.historyDiffuse = read ? ctx.SRV(historyDiffuse) : air::gpu::kInvalidIndex;
                c.historySpecular = read ? ctx.SRV(historySpecular) : air::gpu::kInvalidIndex;
                c.historySurface = read ? ctx.SRV(historySurface) : air::gpu::kInvalidIndex;
                c.motionVectors = read ? ctx.SRV(motion) : air::gpu::kInvalidIndex;
                c.surface = keptSurface.IsValid() ? ctx.UAV(keptSurface) : air::gpu::kInvalidIndex;
                c.viewDepth = ctx.SRV(depth);
                c.normalRoughness = ctx.SRV(normals);
                c.diffuseAlbedo = ctx.SRV(diffuseAlbedo);
                c.primaryHits = ctx.SRV(hits);
                c.tracedDiffuse = ctx.SRV(tracedDiffuse);
                c.tracedSpecular = ctx.SRV(tracedSpecular);
                c.diffuse = ctx.UAV(outDiffuse);
                c.specular = ctx.UAV(outSpecular);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(Groups(width, 8), Groups(height, 8), 1);
            });
    }
    else if (keep)
    {
        // The upsample's shader at IndirectFrame::rate 1: the rays rate 2 would have traced this frame, and their
        // pixels' surfaces, into the history at rate 2's traced size.
        const rdg::TextureRef keptDiffuse = importHistory(mHistoryLight[now][0], mHistoryLightAccess[now][0]);
        const rdg::TextureRef keptSpecular = importHistory(mHistoryLight[now][1], mHistoryLightAccess[now][1]);
        const rhi::PipelineHandle pipeline = mUpsample.Get(mDevice);
        gpu::IndirectUpsampleConstants kept{};
        kept.frameData = base.frameData;
        kept.frameSlot = base.frameSlot;
        kept.indirectData = base.indirectData;
        kept.indirectOffset = base.indirectOffset;
        kept.historyDiffuse = air::gpu::kInvalidIndex;
        kept.historySpecular = air::gpu::kInvalidIndex;
        kept.historySurface = air::gpu::kInvalidIndex;
        kept.motionVectors = air::gpu::kInvalidIndex;
        kept.historyScale = 1.0f;
        graph.AddPass(
            "PathTracer.Indirect.Keep", async,
            [&](rdg::PassBuilder& b)
            {
                b.Read(tracedDiffuse, Access::SRVCompute);
                b.Read(tracedSpecular, Access::SRVCompute);
                b.Read(depth, Access::SRVCompute);
                b.Read(normals, Access::SRVCompute);
                b.Read(diffuseAlbedo, Access::SRVCompute);
                b.Read(hits, Access::SRVCompute);
                b.Write(keptDiffuse, Access::UAVCompute);
                b.Write(keptSpecular, Access::UAVCompute);
                b.Write(keptSurface, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectUpsampleConstants c = kept;
                c.surface = ctx.UAV(keptSurface);
                c.viewDepth = ctx.SRV(depth);
                c.normalRoughness = ctx.SRV(normals);
                c.diffuseAlbedo = ctx.SRV(diffuseAlbedo);
                c.primaryHits = ctx.SRV(hits);
                c.tracedDiffuse = ctx.SRV(tracedDiffuse);
                c.tracedSpecular = ctx.SRV(tracedSpecular);
                c.diffuse = ctx.UAV(keptDiffuse);
                c.specular = ctx.UAV(keptSpecular);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(Groups(width, 8), Groups(height, 8), 1);
            });
    }

    // The cache takes what `from` lists: the own rays of the cells that are young, asked for or (with
    // kIndirectOneBounce) trained, whose hits train onto `into`, then the update, both on the compute queue.
    auto addCacheUpdate = [&](const char* traceName, const char* updateName, const Trained& from, const Trained& into)
    {
        if ((q.ownRays > 0 && (oneBounce || q.ownSamples > 0.0f)) || into.list.IsValid())
        {
            const rhi::PipelineHandle pipeline = mCacheTrace.Get(mDevice);
            graph.AddPass(
                traceName, async,
                [&](rdg::PassBuilder& b)
                {
                    b.Read(from.list, Access::SRVCompute);
                    b.Read(from.args, Access::IndirectArgs);
                    b.Read(cells, Access::SRVCompute);
                    b.Write(keys, Access::UAVCompute);
                    b.Write(sums, Access::UAVCompute);
                    if (into.list.IsValid())
                    {
                        b.Write(into.list, Access::UAVCompute);
                        b.Write(into.args, Access::UAVCompute);
                    }
                    if (clouds)
                    {
                        clouds->DeclareReads(b);
                    }
                },
                [=](rdg::PassContext& ctx)
                {
                    gpu::IndirectConstants c = base;
                    c.input0 = ctx.SRV(from.list);
                    c.cacheKeys = ctx.UAV(keys);
                    c.cacheCells = ctx.SRV(cells);
                    c.cacheSums = ctx.UAV(sums);
                    c.cacheList = into.list.IsValid() ? ctx.UAV(into.list) : air::gpu::kInvalidIndex;
                    c.cacheArgs = into.args.IsValid() ? ctx.UAV(into.args) : air::gpu::kInvalidIndex;
                    ctx.cmd.SetPipeline(pipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.DispatchIndirect(ctx.Get(from.args), 0);
                });
        }
        const rhi::PipelineHandle pipeline = mCacheUpdate.Get(mDevice);
        graph.AddPass(
            updateName, async,
            [&](rdg::PassBuilder& b)
            {
                b.Read(from.list, Access::SRVCompute);
                b.Read(from.args, Access::IndirectArgs);
                b.Write(keys, Access::UAVCompute);
                b.Write(cells, Access::UAVCompute);
                b.Write(sums, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectConstants c = base;
                c.cacheList = ctx.SRV(from.list);
                c.cacheKeys = ctx.UAV(keys);
                c.cacheCells = ctx.UAV(cells);
                c.cacheSums = ctx.UAV(sums);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchIndirect(ctx.Get(from.args), 0);
            });
    };
    // What the users ask for (the raster grass's light) the cells learn at once: a cell that knew nothing before this
    // frame, all of them where the cache began again (another sun), would else show a stand-in for its light.
    if (frame.asksCache && settings.cache != kIndirectCacheOff)
    {
        for (const IndirectCacheUser* user : frame.cacheUsers)
        {
            if (user != nullptr)
            {
                user->AddAsks(graph, {base, keys, cells, sums, trained.list, trained.args});
            }
        }
        const Trained next = startList();
        addCacheUpdate("PathTracer.Indirect.AskedTrace", "PathTracer.Indirect.AskedUpdate", trained, next);
        trained = next;
    }
    for (const IndirectCacheUser* user : frame.cacheUsers)
    {
        if (user != nullptr)
        {
            user->AddPasses(graph, {base, keys, cells, sums, trained.list, trained.args});
        }
    }

    // Reflections: the screen first, rays where it has no answer; rough surfaces take the GI's specular light.
    const rdg::TextureRef specular = texture(width, height, "PathTracer.Indirect.Specular");
    const rdg::TextureRef accumulation = frame.accumulation;
    const rdg::TextureRef surfaceLight = frame.surfaceLight;
    const rdg::TextureRef airLight = frame.airLight;
    const rdg::TextureRef emission = frame.emission;
    // With the light sample's MIS (mode B without ReSTIR DI) the emitters the rays reach go to the frame's samples.
    const rdg::TextureRef emitted = frame.emitterMis && !views ? accumulation : rdg::TextureRef{};
    {
        const rhi::PipelineHandle pipeline = mReflect.Get(mDevice);
        graph.AddPass(
            "PathTracer.Indirect.Reflect", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(hits, Access::SRVCompute);
                declareCache(b, trained);
                for (rdg::TextureRef t :
                     {depth, normals, diffuseAlbedo, emission, surfaceLight, airLight, diffuse, giSpecular})
                {
                    if (t.IsValid())
                    {
                        b.Read(t, Access::SRVCompute);
                    }
                }
                b.Write(specular, Access::UAVCompute);
                if (emitted.IsValid())
                {
                    b.Write(emitted, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectConstants c = base;
                c.primaryHits = ctx.SRV(hits);
                bindCache(ctx, c, trained);
                c.viewDepth = ctx.SRV(depth);
                c.normalRoughness = ctx.SRV(normals);
                c.diffuseAlbedo = ctx.SRV(diffuseAlbedo);
                c.emission = emission.IsValid() ? ctx.SRV(emission) : air::gpu::kInvalidIndex;
                c.light = ctx.SRV(surfaceLight);
                c.airLight = airLight.IsValid() ? ctx.SRV(airLight) : air::gpu::kInvalidIndex;
                c.input0 = ctx.SRV(diffuse);
                c.input1 = ctx.SRV(giSpecular);
                c.output0 = ctx.UAV(specular);
                c.output1 = emitted.IsValid() ? ctx.UAV(emitted) : air::gpu::kInvalidIndex;
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(Groups(width, 8), Groups(height, 8), 1);
            });
    }

    // The mirror image in plain water, without a random choice, into the frame's samples: the denoisers leave it alone.
    if (frame.waterMirror.IsValid() && !views)
    {
        const rhi::PipelineHandle pipeline = mReflectWater.Get(mDevice);
        const MirrorFilter::Image image = frame.mirrorFilter->CreateImage(graph, width, height, false);
        graph.AddPass(
            "PathTracer.Indirect.ReflectWater", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(hits, Access::SRVCompute);
                declareCache(b, trained);
                b.Write(image.light, Access::UAVCompute);
                b.Write(image.lobes, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectConstants c = base;
                c.primaryHits = ctx.SRV(hits);
                bindCache(ctx, c, trained);
                c.output0 = ctx.UAV(image.light);
                c.output1 = ctx.UAV(image.lobes);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(Groups(width, 8), Groups(height, 8), 1);
            });
        frame.mirrorFilter->AddPasses(graph, image, frame.waterMirror, {});
    }

    // What every pass since trained.
    addCacheUpdate("PathTracer.Indirect.CacheTrace", "PathTracer.Indirect.CacheUpdate", trained, {});

    // Both lobes into the frame (or a debug view).
    rdg::TextureRef viewSums;
    if (views)
    {
        if (newViews)
        {
            if (mViews.IsValid())
            {
                mDevice.DestroyTexture(mViews);
            }
            mViews = mDevice.CreateTexture({.format = rhi::Format::RGBA32_FLOAT,
                                            .width = width,
                                            .height = height,
                                            .usage = rhi::TextureUsage::UnorderedAccess,
                                            .debugName = "PathTracer.Indirect.Views"});
            mViewsAccess = Access::None;
            mViewsWidth = width;
            mViewsHeight = height;
        }
        viewSums = graph.ImportTexture(mViews, mViewsAccess, kViewsRest);
        mViewsAccess = kViewsRest;
    }
    // Mode B's lit frame: the parts the hybrid's composition adds, instead of the accumulation and the signals.
    Output parts;
    if (frame.exportParts && !views)
    {
        for (auto [part, name] : {std::pair{&parts.diffuse, "PathTracer.Indirect.DiffusePart"},
                                  std::pair{&parts.specular, "PathTracer.Indirect.SpecularPart"}})
        {
            *part =
                graph.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                     .width = width,
                                     .height = height,
                                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                     .debugName = name});
        }
    }
    {
        const rdg::TextureRef diffuseSignal = signals ? frame.diffuseSignal : rdg::TextureRef{};
        const rdg::TextureRef specularSignal = signals ? frame.specularSignal : rdg::TextureRef{};
        const rdg::TextureRef frameSamples = parts.diffuse.IsValid() ? rdg::TextureRef{} : accumulation;
        const rhi::PipelineHandle pipeline = mComposite.Get(mDevice);
        graph.AddPass(
            "PathTracer.Indirect.Composite", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(hits, Access::SRVCompute);
                for (rdg::TextureRef t : {diffuse, specular, diffuseAlbedo, specularAlbedo})
                {
                    b.Read(t, Access::SRVCompute);
                }
                for (rdg::TextureRef t :
                     {frameSamples, diffuseSignal, specularSignal, viewSums, parts.diffuse, parts.specular})
                {
                    if (t.IsValid())
                    {
                        b.Write(t, Access::UAVCompute);
                    }
                }
                if (clouds)
                {
                    clouds->DeclareReads(b); // the layer in front of the surfaces
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectConstants c = base;
                c.primaryHits = ctx.SRV(hits);
                c.diffuseAlbedo = ctx.SRV(diffuseAlbedo);
                c.specularAlbedo = ctx.SRV(specularAlbedo);
                c.light = frameSamples.IsValid() ? ctx.UAV(frameSamples) : air::gpu::kInvalidIndex;
                c.input0 = ctx.SRV(diffuse);
                c.input1 = ctx.SRV(specular);
                c.output0 = viewSums.IsValid()        ? ctx.UAV(viewSums)
                            : parts.diffuse.IsValid() ? ctx.UAV(parts.diffuse)
                                                      : air::gpu::kInvalidIndex;
                c.output1 = parts.specular.IsValid() ? ctx.UAV(parts.specular) : air::gpu::kInvalidIndex;
                c.diffuseSignal = diffuseSignal.IsValid() ? ctx.UAV(diffuseSignal) : air::gpu::kInvalidIndex;
                c.specularSignal = specularSignal.IsValid() ? ctx.UAV(specularSignal) : air::gpu::kInvalidIndex;
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(Groups(width, 8), Groups(height, 8), 1);
            });
    }
    return parts;
}

void TracedIndirect::AddLightSamplePass(rdg::RenderGraph& graph, const HybridIndirectSettings& settings,
                                        const Frame& frame)
{
    AIR_CHECK(frame.primaryHits.IsValid() && frame.accumulation.IsValid(),
              "PathTracer.Indirect.Light: the first surfaces and the frame's samples must be given");
    // Of the frame's settings the light sample reads maxRoughness: where the reflections draw their rays.
    gpu::IndirectFrame q{};
    q.maxRoughness = std::clamp(settings.maxRoughness, 0.0f, 1.01f);
    const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(q), 16);
    std::memcpy(data.cpu, &q, sizeof(q));
    gpu::IndirectConstants c = frame.scene;
    c.indirectData = data.srv;
    c.indirectOffset = u32(data.offset);
    const rdg::BufferRef hits = frame.primaryHits;
    const rdg::TextureRef samples = frame.accumulation;
    const rdg::TextureRef signal = frame.diffuseSignal;
    const CloudMarcher* clouds = frame.clouds;
    const u32 width = frame.width;
    const u32 height = frame.height;
    const rhi::PipelineHandle pipeline = mLight.Get(mDevice);
    graph.AddPass(
        "PathTracer.Indirect.Light", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(hits, Access::SRVCompute);
            b.Write(samples, Access::UAVCompute);
            if (signal.IsValid())
            {
                b.Write(signal, Access::UAVCompute);
            }
            if (clouds)
            {
                clouds->DeclareReads(b); // the layer in front of the surfaces
            }
        },
        [=](rdg::PassContext& ctx) mutable
        {
            c.primaryHits = ctx.SRV(hits);
            c.light = ctx.UAV(samples);
            c.diffuseSignal = signal.IsValid() ? ctx.UAV(signal) : air::gpu::kInvalidIndex;
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(Groups(width, 8), Groups(height, 8), 1);
        });
}

} // namespace air::pt
