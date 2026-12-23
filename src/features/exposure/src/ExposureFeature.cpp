// Exposure (docs/architecture.md §8.27): eye adaptation and local exposure, in the Post stage before tonemap.
//
// The producer of the frame exposes its radiance with the camera's EV100 (slots::kExposure); this feature
// measures the output's luminance in nits again and exposes it anew, in place:
//   * Eye adaptation: a histogram of the pixels' log2 luminance (Measure), the geometric mean of those between
//     two fractions of them metered to middle grey (pixels without light, or far darker than the rest, left
//     out) but darker where the brighter half of the pixels lies more than highlightStops above that (a shaded
//     view with sunlit parts: exposed for its shade alone, they washed out), and the exposure moved towards
//     that over time, faster when the scene brightens than when it darkens
//     (Adapt, one group: the adapted EV100 stays on the GPU from frame to frame, and the status reads it back a
//     few frames late). A still camera takes the metered exposure at once, so that a view's exposure does not
//     depend on how fast its frames came; adapting over time starts with the camera's first move.
//   * Local exposure: a bilateral grid of the same luminance (square cells, kGridRows of them over the height,
//     half a stop deep: Measure), smoothed across the image and along luminance (BlurXY, BlurZ), and sliced at
//     every pixel's place and own luminance for the smoothed luminance of its region; regions above middle grey
//     move towards it by highlightContrast, those below by shadowContrast, and the pixel keeps its own detail
//     about its region (Apply). Edges between regions some stops apart keep their contrast: no halo crosses
//     them.
//
// It stands aside for display-referred debug views and the white furnace (whose 0.18 it would hide), and
// does nothing with both parts off.

#include "air/core/Log.h"
#include "air/renderer/Camera.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Transfer.h"

#include "ExposureShared.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>
#include <vector>

namespace air::exposure
{
namespace
{

using rhi::Access;
namespace slots = renderer::slots;

// Frames after a start, or a reset of the frame's history, that take the metered exposure at once: a
// denoiser's first frames and an accumulation's are still settling.
constexpr u32 kSettleFrames = 8;
// The longest time a frame advances the adaptation by (a stall does not jump it).
constexpr double kMaxTimeStep = 0.25;

class ExposureFeature final : public renderer::RenderFeature
{
public:
    ExposureFeature()
    {
        mParameters.Group("Eye adaptation");
        mParameters.Add("autoExposure", &mAuto,
                        "Eye adaptation: the exposure follows the scene's brightness (off: the camera's EV100)");
        mParameters.Add("compensation", &mCompensation, "Stops added to the metered exposure (positive: brighter)",
                        -8.0f, 8.0f);
        mParameters.Add("minEv100", &mMinEv100, "Lowest exposure value metered (darker scenes stay darker)", -10.0f,
                        24.0f);
        mParameters.Add("maxEv100", &mMaxEv100, "Highest exposure value metered (brighter scenes stay brighter)",
                        -10.0f, 24.0f);
        mParameters.Add("meterLow", &mMeterLow, "Darkest fraction of the pixels left out of the metering", 0.0f, 0.98f);
        mParameters.Add("meterHigh", &mMeterHigh,
                        "Upper end of the metering: the brightest 1 - meterHigh of the pixels are left out", 0.02f,
                        1.0f);
        mParameters.Add("highlightStops", &mHighlightStops,
                        "Highlight protection: the brighter half of the pixels lies at most this many stops above the "
                        "metering, else the exposure darkens (8: off)",
                        0.0f, 8.0f);
        mParameters.Add("lightAdaptation", &mLightRate,
                        "Adaptation to a brighter scene: rate per second (95% of the way in 3 / rate seconds)", 0.01f,
                        100.0f);
        mParameters.Add("darkAdaptation", &mDarkRate, "Adaptation to a darker scene: rate per second", 0.01f, 100.0f);
        mParameters.Add("timeStep", &mTimeStep,
                        "Seconds every frame advances the adaptation (0: the time between frames)", 0.0f, 10.0f);
        mParameters.Group("Local exposure");
        mParameters.Add("local", &mLocal,
                        "Local exposure: regions brighter or darker than middle grey move towards it, keeping their "
                        "detail");
        mParameters.Add("highlightContrast", &mHighlightContrast,
                        "Contrast kept above middle grey (1: unchanged; 0: every bright region at middle grey)", 0.0f,
                        1.0f);
        mParameters.Add("highlightKnee", &mHighlightKnee,
                        "Stops above middle grey beyond which a region keeps kneeContrast of its contrast (sunlit "
                        "stone seen from the shade, 3 stops up)",
                        0.0f, 8.0f);
        mParameters.Add("kneeContrast", &mKneeContrast, "Contrast kept beyond the knee (1: unchanged)", 0.0f, 1.0f);
        mParameters.Add("shadowContrast", &mShadowContrast, "Contrast kept below middle grey (1: unchanged)", 0.0f,
                        1.0f);
        mParameters.Add("detailStrength", &mDetailStrength, "Contrast of the pixels within their region (1: unchanged)",
                        0.0f, 4.0f);
        mParameters.Add("edgeStops", &mEdgeStops,
                        "Luminance differences (stops) a region's smoothing spreads over: edges well above it keep "
                        "their contrast",
                        0.25f, 3.0f);
        mParameters.Add("view", &mView,
                        "0 the image, 1 the regions' smoothed luminance, 2 the local exposure's change (blue darker, "
                        "red brighter, fully at 4 stops)",
                        0u, 2u);
    }

    ~ExposureFeature() override
    {
        if (mDevice)
        {
            mDevice->WaitIdle();
            for (rhi::BufferHandle b : {mHistogram, mState, mReadback})
            {
                if (b.IsValid())
                {
                    mDevice->DestroyBuffer(b);
                }
            }
            for (rhi::TextureHandle t : {mGrid, mBlurred})
            {
                if (t.IsValid())
                {
                    mDevice->DestroyTexture(t);
                }
            }
            mMeasure.Destroy(*mDevice);
            mAdapt.Destroy(*mDevice);
            mBlurXY.Destroy(*mDevice);
            mBlurZ.Destroy(*mDevice);
            mApply.Destroy(*mDevice);
        }
    }

    bool Initialize(const renderer::FeatureInitContext& context) override
    {
        mDevice = &context.device;
        mWidth = context.width;
        mHeight = context.height;
        mCellSize = std::max(1u, (mHeight + gpu::kGridRows - 1) / gpu::kGridRows);
        mGridWidth = (mWidth + mCellSize - 1) / mCellSize;
        mGridHeight = (mHeight + mCellSize - 1) / mCellSize;
        const u32 bytes = sizeof(gpu::ExposureConstants);
        mMeasure.Load(*mDevice, context.shaderDir, "ExposureMeasure.cs", "Exposure.Measure", bytes);
        mAdapt.Load(*mDevice, context.shaderDir, "ExposureAdapt.cs", "Exposure.Adapt", bytes);
        mBlurXY.Load(*mDevice, context.shaderDir, "ExposureBlurXY.cs", "Exposure.BlurXY", bytes);
        mBlurZ.Load(*mDevice, context.shaderDir, "ExposureBlurZ.cs", "Exposure.BlurZ", bytes);
        mApply.Load(*mDevice, context.shaderDir, "ExposureApply.cs", "Exposure.Apply", bytes);
        for (const renderer::LazyComputePipeline* p : {&mMeasure, &mAdapt, &mBlurXY, &mBlurZ, &mApply})
        {
            if (!p->IsAvailable())
            {
                AIR_LOG(Error, "Exposure", "a compiled shader is missing from {}", context.shaderDir.string());
                return false;
            }
        }

        const std::vector<u32> zeros(gpu::kHistogramBins, 0u);
        mHistogram = renderer::CreateBufferWithData(
            *mDevice,
            {.usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
             .debugName = "Exposure.Histogram"},
            zeros.data(), zeros.size() * sizeof(u32));
        const gpu::ExposureState initial{};
        mState = renderer::CreateBufferWithData(
            *mDevice,
            {.stride = sizeof(gpu::ExposureState),
             .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource | rhi::BufferUsage::CopySrc,
             .debugName = "Exposure.State"},
            &initial, sizeof(initial));
        mHistogramAccess = Access::SRVCompute;
        mStateAccess = Access::SRVCompute;
        // The grid ping-pongs between the two: Measure writes mGrid, BlurXY mBlurred, BlurZ mGrid again.
        const auto createGrid = [&](const char* name)
        {
            return mDevice->CreateTexture(
                {.dimension = rhi::TextureDimension::Tex3D,
                 .format = rhi::Format::RG32_FLOAT,
                 .width = mGridWidth,
                 .height = mGridHeight,
                 .depthOrArraySize = gpu::kGridDepth,
                 .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                 .debugName = name});
        };
        mGrid = createGrid("Exposure.Grid");
        mBlurred = createGrid("Exposure.GridBlurred");
        // A frame's state is read once the frames in flight after it began: its GPU work is done by then.
        mReadbackSlots = mDevice->GetFramesInFlight() + 2;
        mSlotFrames.assign(mReadbackSlots, 0);
        mReadback = mDevice->CreateBuffer({.size = u64(mReadbackSlots) * sizeof(gpu::ExposureState),
                                           .usage = rhi::BufferUsage::CopyDst,
                                           .memory = rhi::MemoryLocation::Readback,
                                           .debugName = "Exposure.Readback"});
        return mHistogram.IsValid() && mState.IsValid() && mGrid.IsValid() && mBlurred.IsValid() && mReadback.IsValid();
    }

    renderer::FeatureStage GetStage() const override { return renderer::FeatureStage::Post; }

    json::Value GetStatus() const override
    {
        json::Value status = json::Value::MakeObject();
        status["applied"] = mApplied;
        status["adapting"] = mAdapting; // else the exposure takes the metered value at once (a still camera)
        status["cameraEv100"] = mCameraEv100;
        if (mReadState)
        {
            // A few frames old (the frames in flight): the GPU keeps the adapted exposure.
            status["ev100"] = mReadState->ev100;
            status["targetEv100"] = mReadState->targetEv100;
            status["luminance"] = mReadState->luminance;
        }
        return status;
    }

    void AddPasses(renderer::FrameContext& context) override
    {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = mLastTime ? std::chrono::duration<double>(now - *mLastTime).count() : 0.0;
        mLastTime = now;
        ReadBack();
        const u64 frame = mFrames++;
        mApplied = false;

        const renderer::Blackboard& blackboard = context.blackboard;
        if ((!mAuto && !mLocal) || blackboard.GetValue(slots::kOutputIsDisplay) != 0.0 ||
            blackboard.GetValue(slots::kFurnace) != 0.0)
        {
            mValid = false; // the next exposed frame starts over
            return;
        }
        mApplied = true;
        double cameraExposure = blackboard.GetValue(slots::kExposure);
        if (!(cameraExposure > 0.0) || !std::isfinite(cameraExposure))
        {
            cameraExposure = renderer::ExposureScale(context.camera.ev100);
        }
        mCameraEv100 = float(-std::log2(1.2 * cameraExposure));
        // (Where it is now: the render origin may have moved, docs/architecture.md §8.29.)
        renderer::FollowOrigin(mPreviousCamera, mPreviousOrigin, context.scene.origin);
        if (!mValid || blackboard.GetValue(slots::kHistoryReset) != 0.0)
        {
            mFramesSinceReset = 0;
            mCameraMoved = false;
        }
        else if (!(context.camera == mPreviousCamera))
        {
            mCameraMoved = true;
        }
        mPreviousCamera = context.camera;
        mValid = true;
        // Until the camera first moves after a start or a reset, and for the first frames anyway, the exposure
        // is the metered one: a still view's exposure does not depend on how fast its frames came. Adapting
        // over time starts with the camera's first move.
        mAdapting = mFramesSinceReset >= kSettleFrames && mCameraMoved;
        const bool reset = !mAdapting;
        mFramesSinceReset = std::min(mFramesSinceReset + 1, kSettleFrames);

        gpu::ExposureConstants c{};
        c.image = rhi::kInvalidBindless;
        c.histogram = rhi::kInvalidBindless;
        c.state = rhi::kInvalidBindless;
        c.gridInput = rhi::kInvalidBindless;
        c.gridOutput = rhi::kInvalidBindless;
        c.width = mWidth;
        c.height = mHeight;
        c.cellSize = mCellSize;
        c.gridWidth = mGridWidth;
        c.gridHeight = mGridHeight;
        c.flags = (mAuto ? gpu::kFlagAuto : 0u) | (mLocal ? gpu::kFlagLocal : 0u) | (reset ? gpu::kFlagReset : 0u);
        c.view = mLocal ? mView : gpu::kViewImage;
        c.cameraExposure = float(cameraExposure);
        // A scene may identify a high or low key subject for automatic metering.
        c.compensation = mCompensation + float(blackboard.GetValue("scene.meterBias"));
        c.minEv100 = std::min(mMinEv100, mMaxEv100);
        c.maxEv100 = std::max(mMinEv100, mMaxEv100);
        c.meterLow = std::min(mMeterLow, 0.98f);
        c.meterHigh = std::max(mMeterHigh, c.meterLow + 0.02f);
        c.lightRate = mLightRate;
        c.darkRate = mDarkRate;
        c.timeStep = mTimeStep > 0.0f ? mTimeStep : float(std::min(elapsed, kMaxTimeStep));
        c.highlightStops = mHighlightStops;
        c.highlightContrast = mHighlightContrast;
        c.highlightKnee = mHighlightKnee;
        c.kneeContrast = mKneeContrast;
        c.shadowContrast = mShadowContrast;
        c.detailStrength = mDetailStrength;
        c.edgeStops = mEdgeStops;

        rdg::RenderGraph& graph = context.graph;
        const rdg::TextureRef output = context.output;
        const rdg::BufferRef histogram = graph.ImportBuffer(mHistogram, mHistogramAccess, Access::UAVCompute);
        mHistogramAccess = Access::UAVCompute;
        const rdg::BufferRef state = graph.ImportBuffer(mState, mStateAccess, Access::SRVCompute);
        mStateAccess = Access::SRVCompute;
        rdg::TextureRef grid;
        rdg::TextureRef blurred;
        if (mLocal)
        {
            grid = graph.ImportTexture(mGrid, mGridAccess, Access::SRVCompute);
            mGridAccess = Access::SRVCompute;
            blurred = graph.ImportTexture(mBlurred, mBlurredAccess, Access::SRVCompute);
            mBlurredAccess = Access::SRVCompute;
        }

        const rhi::PipelineHandle measure = mMeasure.Get(*mDevice);
        const u32 gridWidth = mGridWidth;
        const u32 gridHeight = mGridHeight;
        graph.AddPass(
            "Exposure.Measure", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(output, Access::SRVCompute);
                b.Write(histogram, Access::UAVCompute);
                if (grid.IsValid())
                {
                    b.Write(grid, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx) mutable
            {
                c.image = ctx.SRV(output);
                c.histogram = ctx.UAV(histogram);
                if (grid.IsValid())
                {
                    c.gridOutput = ctx.UAV(grid);
                }
                ctx.cmd.SetPipeline(measure);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(gridWidth, gridHeight, 1);
            });

        const rhi::PipelineHandle adapt = mAdapt.Get(*mDevice);
        graph.AddPass(
            "Exposure.Adapt", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Write(histogram, Access::UAVCompute);
                b.Write(state, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                c.histogram = ctx.UAV(histogram);
                c.state = ctx.UAV(state);
                ctx.cmd.SetPipeline(adapt);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(1, 1, 1);
            });

        // The state into this frame's readback slot (ReadBack reads it once the GPU is done with the frame).
        const u32 slot = u32(frame % mReadbackSlots);
        mSlotFrames[slot] = frame + 1;
        const rdg::BufferRef readback = graph.ImportBuffer(mReadback, Access::CopyDst, Access::CopyDst);
        graph.AddPass(
            "Exposure.Readback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(state, Access::CopySrc);
                b.Write(readback, Access::CopyDst);
            },
            [=](rdg::PassContext& ctx)
            {
                ctx.cmd.CopyBuffer(ctx.Get(readback), u64(slot) * sizeof(gpu::ExposureState), ctx.Get(state), 0,
                                   sizeof(gpu::ExposureState));
            });

        if (mLocal)
        {
            const u32 groupsX = (gridWidth + 3) / 4;
            const u32 groupsY = (gridHeight + 3) / 4;
            const rhi::PipelineHandle blurXY = mBlurXY.Get(*mDevice);
            graph.AddPass(
                "Exposure.BlurXY", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    b.Read(grid, Access::SRVCompute);
                    b.Write(blurred, Access::UAVCompute);
                },
                [=](rdg::PassContext& ctx) mutable
                {
                    c.gridInput = ctx.SRV(grid);
                    c.gridOutput = ctx.UAV(blurred);
                    ctx.cmd.SetPipeline(blurXY);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(groupsX, groupsY, gpu::kGridDepth / 4);
                });
            const rhi::PipelineHandle blurZ = mBlurZ.Get(*mDevice);
            graph.AddPass(
                "Exposure.BlurZ", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    b.Read(blurred, Access::SRVCompute);
                    b.Write(grid, Access::UAVCompute);
                },
                [=](rdg::PassContext& ctx) mutable
                {
                    c.gridInput = ctx.SRV(blurred);
                    c.gridOutput = ctx.UAV(grid);
                    ctx.cmd.SetPipeline(blurZ);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(groupsX, groupsY, gpu::kGridDepth / 4);
                });
        }

        const rhi::PipelineHandle apply = mApply.Get(*mDevice);
        const u32 width = mWidth;
        const u32 height = mHeight;
        graph.AddPass(
            "Exposure.Apply", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(state, Access::SRVCompute);
                if (grid.IsValid())
                {
                    b.Read(grid, Access::SRVCompute);
                }
                b.Write(output, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                c.image = ctx.UAV(output);
                c.state = ctx.SRV(state);
                if (grid.IsValid())
                {
                    c.gridInput = ctx.SRV(grid);
                }
                ctx.cmd.SetPipeline(apply);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });
        if (c.view == gpu::kViewGain)
        {
            context.blackboard.SetValue(slots::kOutputIsDisplay, 1.0); // its colours are no light to tone map
        }
    }

private:
    // The state of the frame that began kReadbackSlots - 1 frames ago, if it wrote one.
    void ReadBack()
    {
        if (mFrames + 1 < mReadbackSlots)
        {
            return;
        }
        const u64 frame = mFrames + 1 - mReadbackSlots;
        const u32 slot = u32(frame % mReadbackSlots);
        const auto* mapped = static_cast<const u8*>(mDevice->GetMappedPointer(mReadback));
        if (mSlotFrames[slot] != frame + 1 || !mapped)
        {
            return;
        }
        gpu::ExposureState state{};
        std::memcpy(&state, mapped + size_t(slot) * sizeof(gpu::ExposureState), sizeof(state));
        if (state.valid != 0.0f)
        {
            mReadState = state;
        }
    }

    bool mAuto = true;
    // Tonemap's default curve (ACES) shows scene-linear middle grey at 0.11: half a stop more puts the metered
    // luminance at 0.17 there.
    float mCompensation = 0.5f;
    float mMinEv100 = -6.0f;
    float mMaxEv100 = 20.0f;
    float mMeterLow = 0.1f;
    float mMeterHigh = 0.9f;
    // A natural view's brighter half lies about a stop above its metering (Zorah's sunlit dome 0.88, a shaded bay
    // 0.86): those keep it. Zorah's arcade with the sunlit palace beyond it (1.7 stops) was exposed 0.7 stops
    // darker, and no longer washed out its sunlit parts and the sky.
    float mHighlightStops = 1.0f;
    float mLightRate = 3.0f;
    float mDarkRate = 1.0f;
    float mTimeStep = 0.0f;
    bool mLocal = true;
    // 0.4 pressed the sunlit parts of a shaded view to grey: the arcade's light lost its contrast against the
    // reference (Zorah: the brightest 5% at 160 of 255, the demo's frame 239).
    float mHighlightContrast = 0.6f;
    // Regions more than highlightKnee stops above middle grey keep less contrast beyond it: Zorah's palace, sunlit
    // white stone 3 stops above its shaded arcade, came out at 215 of 255 and glowing with 0.6 all the way; a lower
    // highlightContrast (0.45: 193) took the arcade's own sunlit parts down with it (its brightest 5%, 169 -> 151).
    // With the knee at 2 stops and 0.25 beyond it the dome shows at 186, the arcade's brightest 5% at 164.
    float mHighlightKnee = 2.0f;
    float mKneeContrast = 0.25f;
    float mShadowContrast = 0.85f;
    float mDetailStrength = 1.0f;
    // 1.5: a sunlit dome's lit and shaded sides (1 - 2 stops apart) stay one region, whose contrast the compression
    // keeps as detail; at 1.0 they were two regions pressed together (the dome's display values, 5 - 95%, with the
    // knee: 160 - 206; at 1.5: 156 - 210; the demo's frame 169 - 234, its arcade far darker). Edges between sun and
    // shade (3 stops and more: the arch against the palace) stay apart.
    float mEdgeStops = 1.5f;
    u32 mView = gpu::kViewImage;

    rhi::Device* mDevice = nullptr;
    u32 mWidth = 0;
    u32 mHeight = 0;
    u32 mCellSize = 1;
    u32 mGridWidth = 1;
    u32 mGridHeight = 1;
    renderer::LazyComputePipeline mMeasure;
    renderer::LazyComputePipeline mAdapt;
    renderer::LazyComputePipeline mBlurXY;
    renderer::LazyComputePipeline mBlurZ;
    renderer::LazyComputePipeline mApply;
    rhi::BufferHandle mHistogram;
    rhi::BufferHandle mState;
    rhi::BufferHandle mReadback;
    rhi::TextureHandle mGrid;
    rhi::TextureHandle mBlurred;
    Access mHistogramAccess = Access::None;
    Access mStateAccess = Access::None;
    Access mGridAccess = Access::None;
    Access mBlurredAccess = Access::None;
    u32 mReadbackSlots = 0;
    std::vector<u64> mSlotFrames; // per readback slot: the frame that wrote it, plus 1 (0: none)
    u64 mFrames = 0;
    std::optional<std::chrono::steady_clock::time_point> mLastTime;
    bool mValid = false;
    u32 mFramesSinceReset = 0;
    renderer::Camera mPreviousCamera;
    renderer::WorldPosition mPreviousOrigin;
    bool mCameraMoved = false;
    bool mAdapting = false;
    bool mApplied = false;
    float mCameraEv100 = 0.0f;
    std::optional<gpu::ExposureState> mReadState;
};

} // namespace
} // namespace air::exposure

namespace air::features
{

void Register_exposure(renderer::FeatureRegistry& registry)
{
    registry.Register({"exposure",
                       "Eye adaptation (exposure metered from the frame, followed over time) and local exposure "
                       "(bright and dark regions moved towards middle grey); before tonemap",
                       [] { return std::make_unique<exposure::ExposureFeature>(); }});
}

} // namespace air::features
