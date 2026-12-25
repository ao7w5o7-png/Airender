#include "air/renderer/CloudMarcher.h"

#include "air/core/Assert.h"

#include "air/renderer/shader/CloudMarchShared.h"

#include <algorithm>
#include <cmath>

namespace air::pt
{

using rhi::Access;

namespace
{

constexpr Access kRest = Access::SRVCompute;

void Destroy(rhi::Device& device, rhi::TextureHandle& texture)
{
    if (texture.IsValid())
    {
        device.DestroyTexture(texture);
    }
    texture = {};
}

rhi::TextureHandle MakeTexture(rhi::Device& device, rhi::Format format, u32 width, u32 height, const char* name)
{
    return device.CreateTexture({.format = format,
                                 .width = width,
                                 .height = height,
                                 .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                 .debugName = name});
}

// The layer pixel of every 4 x 4 block marched in frame i (x | y << 2): a 4 x 4 Bayer order, so that
// any 4 consecutive frames cover the block evenly.
constexpr u32 kOffsets[16] = {0u, 10u, 2u, 8u, 5u, 15u, 7u, 13u, 1u, 11u, 3u, 9u, 4u, 14u, 6u, 12u};

// Eight stratified locations within a moving block, one in every row and
// column of an 8 x 8 grid. Keep this phase separate from the accumulated drift.
constexpr u32 kPanSamples[8][2] = {{4, 2}, {3, 5}, {6, 4}, {2, 1}, {1, 6}, {0, 3}, {5, 7}, {7, 0}};

} // namespace

CloudMarcher::CloudMarcher(rhi::Device& device) : mDevice(device) {}

CloudMarcher::~CloudMarcher()
{
    Destroy(mDevice, mShadowMap);
    Destroy(mDevice, mLightVolume);
    Destroy(mDevice, mLightBounce);
    Destroy(mDevice, mSkyMap);
    for (u32 i = 0; i < 2; ++i)
    {
        Destroy(mDevice, mLayers[i]);
        Destroy(mDevice, mDepths[i]);
    }
    for (renderer::LazyComputePipeline* pipeline :
         {&mShadowPipeline, &mLightPipeline, &mSkyPipeline, &mMarchPipeline, &mDenseMarchPipeline,
          &mNeuralMarchPipeline, &mNeuralDenseMarchPipeline, &mSegmentMarchPipeline, &mSegmentDenseMarchPipeline,
          &mReconstructPipeline})
    {
        pipeline->Destroy(mDevice);
    }
}

void CloudMarcher::Initialize(const std::filesystem::path& shaderDir)
{
    const u32 bytes = sizeof(gpu::CloudMarchConstants);
    mShadowPipeline.Load(mDevice, shaderDir, "CloudShadow.cs", "Clouds.Shadow", bytes);
    mLightPipeline.Load(mDevice, shaderDir, "CloudLight.cs", "Clouds.Light", bytes);
    mSkyPipeline.Load(mDevice, shaderDir, "CloudSky.cs", "Clouds.Sky", bytes);
    mMarchPipeline.Load(mDevice, shaderDir, "CloudMarch.cs", "Clouds.March", bytes);
    mDenseMarchPipeline.Load(mDevice, shaderDir, "CloudMarchDense.cs", "Clouds.March.Dense", bytes);
    mNeuralMarchPipeline.Load(mDevice, shaderDir, "CloudMarchNeural.cs", "Clouds.March.Neural", bytes);
    mNeuralDenseMarchPipeline.Load(mDevice, shaderDir, "CloudMarchNeuralDense.cs", "Clouds.March.NeuralDense", bytes);
    mSegmentMarchPipeline.Load(mDevice, shaderDir, "CloudMarchSegment.cs", "Clouds.March.NeuralSegment", bytes);
    mSegmentDenseMarchPipeline.Load(mDevice, shaderDir, "CloudMarchSegmentDense.cs", "Clouds.March.NeuralSegmentDense",
                                    bytes);
    mReconstructPipeline.Load(mDevice, shaderDir, "CloudReconstruct.cs", "Clouds.Reconstruct", bytes);
}

bool CloudMarcher::IsAvailable() const
{
    return mShadowPipeline.IsAvailable() && mLightPipeline.IsAvailable() && mSkyPipeline.IsAvailable() &&
           mMarchPipeline.IsAvailable() && mReconstructPipeline.IsAvailable();
}

void CloudMarcher::BeginFrame(const renderer::GpuScene& scene, u32 width, u32 height, bool historyValid,
                              gpu::FrameData& frame)
{
    if (!mShadowMap.IsValid())
    {
        mShadowMap = MakeTexture(mDevice, rhi::Format::R32_FLOAT, gpu::kCloudShadowMapSize, gpu::kCloudShadowMapSize,
                                 "Clouds.ShadowMap");
        mSkyMap = MakeTexture(mDevice, rhi::Format::RGBA32_FLOAT, gpu::kCloudSkyMapSize, gpu::kCloudSkyMapSize,
                              "Clouds.SkyMap");
        mShadowAccess = Access::None;
        mSkyAccess = Access::None;
        mShadowVersion = ~0ull;
    }
    const u32 layerWidth = width;
    const u32 layerHeight = height;
    if (layerWidth != mLayerWidth || layerHeight != mLayerHeight || !mLayers[0].IsValid())
    {
        for (u32 i = 0; i < 2; ++i)
        {
            Destroy(mDevice, mLayers[i]);
            Destroy(mDevice, mDepths[i]);
            mLayers[i] = MakeTexture(mDevice, rhi::Format::RGBA32_FLOAT, layerWidth, layerHeight,
                                     i == 0 ? "Clouds.Layer[0]" : "Clouds.Layer[1]");
            mDepths[i] = MakeTexture(mDevice, rhi::Format::R32_FLOAT, layerWidth, layerHeight,
                                     i == 0 ? "Clouds.LayerDepth[0]" : "Clouds.LayerDepth[1]");
            mLayersAccess[i] = Access::None;
        }
        mLayerWidth = layerWidth;
        mLayerHeight = layerHeight;
        mHistory = false;
    }
    // The wind moves the base density and, faster, the detail over it: the shadow map follows the base
    // (it is indexed where it lies) and is rendered again once the detail has moved 16 m over it (two
    // of its texels).
    const gpu::CloudData& c = frame.clouds;
    mCurrentExtinction = c.extinction;
    auto wrap = [](float x, float period) { return x - period * std::round(x / period); };
    const std::array<float, 3> drift = {wrap(c.detailOffsetX - c.baseOffsetX, c.detailPeriod), c.detailOffsetY,
                                        wrap(c.detailOffsetZ - c.baseOffsetZ, c.detailPeriod)};
    float moved = 0.0f;
    for (u32 i = 0; i < 3; ++i)
    {
        const float d = wrap(drift[i] - mShadowDrift[i], c.detailPeriod);
        moved += d * d;
    }
    // The flow churns the detail in place: again every 32nd of its period.
    float churned = std::abs(c.flowPhase - mShadowFlowPhase);
    churned = std::min(churned, 1.0f - churned);
    // Animated weather changes the optical depth without changing the scene
    // version. The first clear frame must not inherit the warm-up cloud shadow.
    // Compare against the last bake, not the last tick, so a slow blend accumulates.
    const bool densityChanged =
        c.extinction != mShadowExtinction &&
        (c.extinction == 0.f || c.extinction == scene.clouds.extinction ||
         std::abs(c.extinction - mShadowExtinction) > std::max(.00002f, .08f * mShadowExtinction));
    mRenderShadow = scene.version != mShadowVersion || densityChanged || std::abs(c.bottom - mShadowBottom) > 12.f ||
                    moved > 16.0f * 16.0f || (c.flowAmount > 0.0f && churned > 1.0f / 32.0f);
    mShadowVersion = scene.version;
    if (mRenderShadow)
    {
        mShadowBottom = c.bottom;
        mShadowExtinction = c.extinction;
        mShadowDrift = drift;
        mShadowFlowPhase = c.flowPhase;
    }
    // The wind's step: the render origin's, also in the offsets (RaytracerFrameData.cpp), moves no cloud.
    const float originX = float(scene.origin.x - mOrigin.x);
    const float originZ = float(scene.origin.z - mOrigin.z);
    mWindStep = {wrap(c.baseOffsetX - mBaseOffset[0] + originX, c.tileSize),
                 wrap(c.baseOffsetZ - mBaseOffset[1] + originZ, c.tileSize)};
    mBaseOffset = {c.baseOffsetX, c.baseOffsetZ};
    mOrigin = scene.origin;
    // The camera rays' motion vectors follow the clouds back along the same step (CloudPreviousPixel). Without
    // a frame before there is no step: the first offsets are not one.
    frame.cloudWindX = mHistory && historyValid ? mWindStep[0] : 0.0f;
    frame.cloudWindZ = mHistory && historyValid ? mWindStep[1] : 0.0f;
    // Rotation is independent of cloud depth. Only discard the entire history
    // on a cut; ordinary motion is tested against the parallax of each pixel.
    const auto& eye = frame.camera;
    const auto& prev = frame.previousCamera;
    const auto distance = [](hlsl::float4 a, hlsl::float4 b)
    { return hlsl::length(hlsl::float3(a.x - b.x, a.y - b.y, a.z - b.z)); };
    const float gap = std::max(c.bottom - eye.position.y, eye.position.y - c.top);
    const float focal = float(height) / (2.0f * std::max(eye.position.w, 0.0001f));
    const float turn = std::max(distance(eye.forward, prev.forward), distance(eye.right, prev.right));
    const float shift = distance(eye.position, prev.position) / std::max(gap, 800.0f);
    // Parallax depends on the camera and the layer's distance, independently
    // of which lighting model supplied the cloud samples.
    mViewMotion = focal * (turn + shift + std::abs(eye.position.w - prev.position.w));
    const bool cut =
        turn > 0.15f || shift > 0.12f || std::abs(eye.position.w - prev.position.w) > 0.15f * eye.position.w;
    // Large simulation jumps move the layer beyond the previous frame's
    // reprojection. Ordinary weather transitions retain the moving history.
    const bool weatherCut = (densityChanged && c.extinction == 0.f) || std::abs(c.bottom - mLastBottom) > 45.f;
    mLastBottom = c.bottom;
    mUseHistory = mHistory && historyValid && !cut && !weatherCut;

    // Follow the projection of the cloud in the middle of the view. A pan moves
    // every depth by the same angle. For translation use a representative bank
    // distance here, leaving individual depths to the full-resolution reprojection.
    if (!mHistory || !historyValid)
    {
        mGridShift = {};
        mMovingFrames = 0;
    }
    else
    {
        // A mouse can report no delta for a frame or two during a slow turn.
        // Do not switch back and forth between the moving grid and the Bayer pattern.
        if (mViewMotion > 0.0001f)
            mMovingFrames = 8;
        else if (mMovingFrames)
            --mMovingFrames;

        if (mMovingFrames)
        {
            using hlsl::float3;
            const float toMiddle = std::max(gap, 0.0f) + 0.45f * (c.top - c.bottom);
            const float outside = toMiddle / std::max(std::abs(eye.forward.y), 0.16f);
            const float distanceToBank = std::lerp(2800.0f, outside, std::clamp(gap / 800.0f, 0.0f, 1.0f));
            const float3 ray = float3(prev.forward.x, prev.forward.y, prev.forward.z) * distanceToBank +
                               float3(prev.position.x - eye.position.x + mWindStep[0], prev.position.y - eye.position.y,
                                      prev.position.z - eye.position.z + mWindStep[1]);
            const auto project = [ray](hlsl::float4 axis) { return hlsl::dot(ray, float3(axis.x, axis.y, axis.z)); };
            const float depth = project(eye.forward);
            if (depth > 0.5f * distanceToBank)
            {
                mGridShift[0] += project(eye.right) * focal / depth;
                mGridShift[1] -= project(eye.up) * focal / depth;
            }
            else
                mGridShift = {};
        }
        else
            mGridShift = {};
    }

    // A pure turn revisits the same directions. Interleave samples there, but
    // fade back to a spatial stagger as translation prevents stable accumulation.
    const float reuse = std::clamp((1.1f - focal * shift) / 0.95f, 0.0f, 1.0f);
    mInterleave = mUseHistory && mMovingFrames ? reuse * reuse * (3.0f - 2.0f * reuse) : 0.0f;
    // Rebuild fine detail on entering the moving grid. A cut, a stationary
    // frame or significant translation invalidates the accumulated pan.
    mPanFrames = std::min(mPanFrames + 1.0f, 10.0f) * mInterleave;

    // The indirect sky covers the hemisphere in world space. Rotation does not
    // change it. Cumulus uses the mean erosion here, so only displacement relative
    // to the two layers matters. Keep the thresholds well below a texel's footprint.
    const hlsl::float3 skyEye(eye.position.x - c.baseOffsetX, eye.position.y - c.bottom,
                              eye.position.z - c.baseOffsetZ);
    const hlsl::float2 cirrus(eye.position.x - c.cirrusOffsetX, eye.position.z - c.cirrusOffsetZ);
    hlsl::float3 delta = skyEye - mSkyEye;
    delta.x = wrap(delta.x, c.tileSize);
    delta.z = wrap(delta.z, c.tileSize);
    const float distanceLimit = std::clamp(gap * 0.002f, 1.0f, 4.0f);
    const bool cirrusChanged =
        c.cirrusDepth != mSkyCirrusDepth && (c.cirrusDepth == 0.f || c.cirrusDepth == scene.clouds.cirrusDepth ||
                                             std::abs(c.cirrusDepth - mSkyCirrusDepth) > .02f);
    mRenderSky = !mHistory || !historyValid || mRenderShadow || cirrusChanged || !c.cumulus ||
                 hlsl::length(delta) >= distanceLimit ||
                 (c.cirrusDepth > 0.0f && hlsl::length(cirrus - mSkyCirrus) >= 6.0f);
    if (mRenderSky)
    {
        mSkyEye = skyEye;
        mSkyCirrus = cirrus;
        mSkyCirrusDepth = c.cirrusDepth;
    }
    frame.clouds.shadowMap = mDevice.GetBindlessSRV(mShadowMap);
    frame.clouds.skyMap = mDevice.GetBindlessSRV(mSkyMap);
    frame.cloudLayer = mDevice.GetBindlessSRV(mLayers[mCurrent]);
    frame.cloudDepth = mDevice.GetBindlessSRV(mDepths[mCurrent]);
}

bool CloudMarcher::AddKept(rdg::RenderGraph& graph, gpu::CloudData& clouds)
{
    if (mShadowAccess == Access::None || mSkyAccess == Access::None)
    {
        return false; // (no frame has rendered them)
    }
    mShadowRef = graph.ImportTexture(mShadowMap, mShadowAccess, kRest);
    mSkyRef = graph.ImportTexture(mSkyMap, mSkyAccess, kRest);
    clouds.shadowMap = mDevice.GetBindlessSRV(mShadowMap);
    clouds.skyMap = mDevice.GetBindlessSRV(mSkyMap);
    return true;
}

void CloudMarcher::AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene,
                             const CloudMarchSettings& settings, u32 frameData, u32 frameSlot, u32 skyTable,
                             u32 frameIndex)
{
    gpu::CloudMarchConstants base{};
    base.frameData = frameData;
    base.frameSlot = frameSlot;
    base.skyTable = skyTable;
    base.layerWidth = mLayerWidth;
    base.layerHeight = mLayerHeight;
    const float stride = mMovingFrames
                             ? std::clamp(settings.motionStride, float(gpu::kCloudFineStride), float(gpu::kCloudStride))
                             : float(gpu::kCloudStride);
    base.stride = stride;
    base.viewMotion = mViewMotion;
    base.offset = mMovingFrames ? air::gpu::kInvalidIndex : kOffsets[frameIndex % std::size(kOffsets)];
    base.interleave = mInterleave;
    base.panFrames = mPanFrames;
    // Select the model once per view. Its kernels have no code for the deck
    // or local sun walks. The general kernels also work without specialization.
    // Use the actual frame density. In a clear-to-cloud transition the
    // baked maximum can be in range while the current layer is still thin.
    const float opticalScale = 10.0f * scene.clouds.sliceHeight * mCurrentExtinction;
    base.neuralLight = settings.neuralLight && settings.lightSamples == 8u && scene.clouds.cumulus != 0u &&
                       opticalScale >= 3.0f && opticalScale <= 6.5f;
    // Preserve the ray's sample pattern across whole-cell motion. Wrapping just
    // the pixel offset would assign a different depth jitter to the same ray.
    const auto shift = [&](u32 axis, u32& origin)
    {
        mGridShift[axis] = std::remainder(mGridShift[axis], stride * float(gpu::kCloudGridPeriod));
        const float sample = (float(kPanSamples[frameIndex % 8u][axis]) + 0.5f) / 8.0f;
        const float phase = mGridShift[axis] / stride + (sample - 0.5f) * mInterleave;
        const float whole = std::floor(phase + 0.5f);
        origin = u32(float(gpu::kCloudGridPeriod) - whole) % gpu::kCloudGridPeriod;
        return (phase - whole) * stride;
    };
    base.shiftX = shift(0, base.cellX);
    base.shiftY = shift(1, base.cellY);
    base.history = air::gpu::kInvalidIndex;
    base.historyDepth = air::gpu::kInvalidIndex;
    base.windStepX = mWindStep[0];
    base.windStepZ = mWindStep[1];

    // The light volume follows the base. Its density uses the mean erosion, so moving the camera, rebasing
    // the scene or blowing detail across the base costs no bake. The near march resolves the moving fringe.
    rdg::TextureRef light;
    rdg::TextureRef bounce;
    if (scene.clouds.cumulus != 0)
    {
        const u32 block = gpu::kCloudLightBlock;
        static_assert(gpu::kCloudLightSize % block == 0 && gpu::kCloudLightSlices % block == 0);
        if (!mLightVolume.IsValid())
        {
            auto volume = [&](u32 divisor, const char* name)
            {
                return mDevice.CreateTexture(
                    {.dimension = rhi::TextureDimension::Tex3D,
                     .format = rhi::Format::RGBA8_UNORM,
                     .width = gpu::kCloudLightSize / divisor,
                     .height = gpu::kCloudLightSize / divisor,
                     .depthOrArraySize = gpu::kCloudLightSlices / divisor,
                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                     .debugName = name});
            };
            mLightVolume = volume(1, "Clouds.LightVolume");
            mLightBounce = volume(block, "Clouds.LightBounce");
        }
        light = graph.ImportTexture(mLightVolume, mLightAccess, kRest);
        bounce = graph.ImportTexture(mLightBounce, mLightAccess, kRest);
        mLightAccess = kRest;
        const auto sun = scene.sky.sunDirection;
        const std::array direction{sun.x, sun.y, sun.z};
        // The light volume integrates optical depth too. Keep the last volume
        // under clear skies and refresh it in coarse steps during the blend.
        const bool relight = mShadowExtinction > 0.f && mLightExtinction != mShadowExtinction &&
                             (mShadowExtinction == scene.clouds.extinction ||
                              std::abs(mShadowExtinction - mLightExtinction) > scene.clouds.extinction * .12f);
        if (scene.cloudBase != mLightBase || direction != mLightSun || relight)
        {
            const rhi::PipelineHandle pipeline = mLightPipeline.Get(mDevice);
            AIR_CHECK(pipeline.IsValid(), "Clouds.Light did not compile");
            graph.AddPass(
                "Clouds.Light", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    b.Write(light, Access::UAVCompute);
                    b.Write(bounce, Access::UAVCompute);
                },
                [=](rdg::PassContext& ctx)
                {
                    gpu::CloudMarchConstants c = base;
                    c.target = ctx.UAV(light);
                    c.targetDepth = ctx.UAV(bounce);
                    ctx.cmd.SetPipeline(pipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(gpu::kCloudLightSize / block, gpu::kCloudLightSize / block,
                                     gpu::kCloudLightSlices / block);
                });
            mLightBase = scene.cloudBase;
            mLightSun = direction;
            mLightExtinction = mShadowExtinction;
        }
        base.lightVolume = mDevice.GetBindlessSRV(mLightVolume);
        base.lightBounce = mDevice.GetBindlessSRV(mLightBounce);
    }

    mShadowRef = graph.ImportTexture(mShadowMap, mShadowAccess, kRest);
    mShadowAccess = kRest;
    mSkyRef = graph.ImportTexture(mSkyMap, mSkyAccess, kRest);
    mSkyAccess = kRest;
    const u32 current = mCurrent;
    mLayerRef = graph.ImportTexture(mLayers[current], mLayersAccess[current], kRest);
    mDepthRef = graph.ImportTexture(mDepths[current], mLayersAccess[current], kRest);
    mLayersAccess[current] = kRest;
    rdg::TextureRef past;
    rdg::TextureRef pastDepth;
    if (mUseHistory)
    {
        past = graph.ImportTexture(mLayers[current ^ 1u], mLayersAccess[current ^ 1u], kRest);
        pastDepth = graph.ImportTexture(mDepths[current ^ 1u], mLayersAccess[current ^ 1u], kRest);
        mLayersAccess[current ^ 1u] = kRest;
    }
    mCurrent ^= 1u;
    mHistory = true;

    // A pass over a target of width x height (threads over dispatchWidth x dispatchHeight) with `bind`
    // filling the rest of its constants.
    auto add = [&](const char* name, renderer::LazyComputePipeline& lazy, u32 width, u32 height, u32 dispatchWidth,
                   u32 dispatchHeight, std::initializer_list<rdg::TextureRef> reads,
                   std::initializer_list<rdg::TextureRef> writes, auto bind)
    {
        const rhi::PipelineHandle pipeline = lazy.Get(mDevice);
        AIR_CHECK(pipeline.IsValid(), "{} did not compile", name);
        gpu::CloudMarchConstants c = base;
        c.width = width;
        c.height = height;
        c.steps = settings.steps;
        c.lightSamples = settings.lightSamples;
        const std::vector<rdg::TextureRef> readList(reads);
        const std::vector<rdg::TextureRef> writeList(writes);
        graph.AddPass(
            name, rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                for (rdg::TextureRef t : readList)
                {
                    if (t.IsValid())
                    {
                        b.Read(t, kRest);
                    }
                }
                for (rdg::TextureRef t : writeList)
                {
                    b.Write(t, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx) mutable
            {
                bind(ctx, c);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((dispatchWidth + 7) / 8, (dispatchHeight + 7) / 8, 1);
            });
    };

    if (mRenderShadow)
    {
        ++mShadowRenders;
        const rdg::TextureRef shadow = mShadowRef;
        const u32 size = gpu::kCloudShadowMapSize;
        add("Clouds.Shadow", mShadowPipeline, size, size, size, size, {}, {shadow},
            [=](rdg::PassContext& ctx, gpu::CloudMarchConstants& c) { c.target = ctx.UAV(shadow); });
    }
    if (mRenderSky || mSkySteps != settings.skySteps || mSkyLightSamples != settings.skyLightSamples)
    {
        mSkySteps = settings.skySteps;
        mSkyLightSamples = settings.skyLightSamples;
        const rdg::TextureRef sky = mSkyRef;
        const u32 size = gpu::kCloudSkyMapSize;
        add("Clouds.Sky", mSkyPipeline, size, size, size, size, {mShadowRef, light, bounce}, {sky},
            [=, steps = settings.skySteps, lightSamples = settings.skyLightSamples](rdg::PassContext& ctx,
                                                                                    gpu::CloudMarchConstants& c)
            {
                c.target = ctx.UAV(sky);
                c.steps = steps;
                c.lightSamples = lightSamples;
            });
    }

    const u32 marchWidth = u32(std::ceil(float(mLayerWidth) / stride));
    const u32 marchHeight = u32(std::ceil(float(mLayerHeight) / stride));
    auto make = [&](rhi::Format format, const char* name)
    {
        return graph.CreateTexture({.format = format,
                                    .width = marchWidth,
                                    .height = marchHeight,
                                    .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                    .debugName = name});
    };
    const rdg::TextureRef marched = make(rhi::Format::RGBA32_FLOAT, "Clouds.Marched");
    const rdg::TextureRef marchedDepth = make(rhi::Format::RG32_FLOAT, "Clouds.MarchedDepth");
    const bool direct = scene.clouds.atlasInvDepth == 0.0f && mDenseMarchPipeline.IsAvailable();
    auto& general = direct ? mDenseMarchPipeline : mMarchPipeline;
    auto& neural = direct ? mNeuralDenseMarchPipeline : mNeuralMarchPipeline;
    auto& segment = direct ? mSegmentDenseMarchPipeline : mSegmentMarchPipeline;
    auto& point = base.neuralLight && neural.IsAvailable() ? neural : general;
    auto& march = base.neuralLight && settings.neuralSegments && segment.IsAvailable() ? segment : point;
    mUsedNeuralSegments = &march == &segment;
    add("Clouds.March", march, marchWidth, marchHeight, marchWidth, marchHeight, {mShadowRef, light, bounce},
        {marched, marchedDepth},
        [=](rdg::PassContext& ctx, gpu::CloudMarchConstants& c)
        {
            c.target = ctx.UAV(marched);
            c.targetDepth = ctx.UAV(marchedDepth);
        });

    const rdg::TextureRef layer = mLayerRef;
    const rdg::TextureRef layerDepth = mDepthRef;
    if (past.IsValid())
    {
        add("Clouds.Reconstruct", mReconstructPipeline, marchWidth, marchHeight, mLayerWidth, mLayerHeight,
            {marched, marchedDepth, past, pastDepth}, {layer, layerDepth},
            [=](rdg::PassContext& ctx, gpu::CloudMarchConstants& c)
            {
                c.marched = ctx.SRV(marched);
                c.marchedDepth = ctx.SRV(marchedDepth);
                c.history = ctx.SRV(past);
                c.historyDepth = ctx.SRV(pastDepth);
                c.target = ctx.UAV(layer);
                c.targetDepth = ctx.UAV(layerDepth);
            });
    }
    else
    {
        add("Clouds.Reconstruct", mReconstructPipeline, marchWidth, marchHeight, mLayerWidth, mLayerHeight,
            {marched, marchedDepth}, {layer, layerDepth},
            [=](rdg::PassContext& ctx, gpu::CloudMarchConstants& c)
            {
                c.marched = ctx.SRV(marched);
                c.marchedDepth = ctx.SRV(marchedDepth);
                c.target = ctx.UAV(layer);
                c.targetDepth = ctx.UAV(layerDepth);
            });
    }
}

void CloudMarcher::DeclareReads(rdg::PassBuilder& builder) const
{
    for (rdg::TextureRef t : {mShadowRef, mSkyRef, mLayerRef, mDepthRef})
    {
        builder.Read(t, kRest);
    }
}

} // namespace air::pt
