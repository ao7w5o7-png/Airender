#pragma once

// The real-time clouds (docs/architecture.md §8.19): instead of every path walking through the clouds
// (§8.10: 78 ms for a 960 x 540 frame of `cumulus`), they are ray marched in the manner of
// Schneider's real-time clouds (SIGGRAPH 2015-2023) into three maps the path tracer reads
// (kFlagCloudMaps):
//   Clouds.Shadow       the optical depth along the sun from their base up, over one tile of them;
//                       rendered when the clouds or the sun change
//   Clouds.Light        sunlight and diffuse visibility inside cumulus, in the drifting base's coordinates
//   Clouds.Sky          what they add to and leave of the sky towards each upward direction, seen from
//                       the camera: the light of the rays that leave the scene after a bounce
//   Clouds.March        one ray per block, with optional finer spacing in motion
//   Clouds.Reconstruct  the layer from the sparse march and the history reprojected at the cloud depth
// all before PathTracer.Trace, which lays the layer over its camera rays (AddCloudLayer in
// PathTracerKernel.hlsli).

#include "air/rdg/RenderGraph.h"
#include "air/renderer/AtmosphereSettings.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/ShaderLoader.h"

#include "air/renderer/shader/RaytracerShared.h"

#include <array>
#include <filesystem>

namespace air::pt
{

class CloudMarcher
{
public:
    explicit CloudMarcher(rhi::Device& device);
    ~CloudMarcher();

    CloudMarcher(const CloudMarcher&) = delete;
    CloudMarcher& operator=(const CloudMarcher&) = delete;

    // Loads the real-time cloud passes.
    void Initialize(const std::filesystem::path& shaderDir);
    bool IsAvailable() const;

    // Starts a frame of the given render size: makes the maps (when needed) and points `frame` at them
    // (CloudData::shadowMap, skyMap, FrameData::cloudLayer, cloudDepth).
    void BeginFrame(const renderer::GpuScene& scene, u32 width, u32 height, bool historyValid, gpu::FrameData& frame);
    // The passes, which read the frame's FrameData (with the sky's table).
    void AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const CloudMarchSettings& settings,
                   u32 frameData, u32 frameSlot, u32 skyTable, u32 frameIndex);
    // Instead of the two, for a frame that traces nothing (an accumulated image that is complete): the maps are the
    // last traced one's, which `clouds` is pointed at. False: there are none.
    bool AddKept(rdg::RenderGraph& graph, gpu::CloudData& clouds);
    // What a pass that reads the maps (the trace) declares.
    void DeclareReads(rdg::PassBuilder& builder) const;
    // The frame's maps (CloudMaps.hlsli), once its passes are added.
    rdg::TextureRef ShadowMap() const { return mShadowRef; }
    rdg::TextureRef SkyMap() const { return mSkyRef; }

    bool UsedNeuralSegments() const { return mUsedNeuralSegments; }
    u32 GetShadowRenders() const { return mShadowRenders; }

private:
    bool mUsedNeuralSegments = false;
    rhi::Device& mDevice;
    renderer::LazyComputePipeline mShadowPipeline;
    renderer::LazyComputePipeline mLightPipeline;
    renderer::LazyComputePipeline mSkyPipeline;
    renderer::LazyComputePipeline mMarchPipeline;
    renderer::LazyComputePipeline mDenseMarchPipeline;
    renderer::LazyComputePipeline mNeuralMarchPipeline;
    renderer::LazyComputePipeline mNeuralDenseMarchPipeline;
    renderer::LazyComputePipeline mSegmentMarchPipeline;
    renderer::LazyComputePipeline mSegmentDenseMarchPipeline;
    renderer::LazyComputePipeline mReconstructPipeline;

    rhi::TextureHandle mShadowMap; // R32F, kCloudShadowMapSize^2
    rhi::Access mShadowAccess = rhi::Access::None;
    u64 mShadowVersion = ~0ull; // the scene version it shows
    // Where the wind had moved the detail over the base density when it was rendered (metres).
    std::array<float, 3> mShadowDrift{};
    float mShadowFlowPhase = 0.0f; // and where the flow was
    float mCurrentExtinction = 0.f;
    float mLastBottom = 0.f;
    float mShadowBottom = 0.f;
    float mShadowExtinction = 0.f;
    float mSkyCirrusDepth = 0.f;
    bool mRenderShadow = false;
    u32 mShadowRenders = 0;
    rhi::TextureHandle mLightVolume;
    rhi::TextureHandle mLightBounce;
    rhi::TextureHandle mLightBase; // includes the generation of the density texture
    std::array<float, 3> mLightSun{};
    float mLightExtinction = 0.f;
    rhi::Access mLightAccess = rhi::Access::None;
    rhi::TextureHandle mSkyMap; // RGBA32F, kCloudSkyMapSize^2
    rhi::Access mSkyAccess = rhi::Access::None;
    hlsl::float3 mSkyEye{}; // viewpoint relative to the drifting cloud tile
    hlsl::float2 mSkyCirrus{};
    bool mRenderSky = true;
    u32 mSkySteps = 0;
    u32 mSkyLightSamples = 0;

    // The layer and its depth (the render's size): [mCurrent] is written this frame, the other holds
    // last frame's when mHistory.
    std::array<rhi::TextureHandle, 2> mLayers;
    std::array<rhi::TextureHandle, 2> mDepths;
    std::array<rhi::Access, 2> mLayersAccess{rhi::Access::None, rhi::Access::None};
    u32 mLayerWidth = 0;
    u32 mLayerHeight = 0;
    float mViewMotion = 0.0f;
    float mInterleave = 0.0f;
    float mPanFrames = 0.0f;
    std::array<float, 2> mGridShift{};
    u32 mMovingFrames = 0;
    u32 mCurrent = 0;
    bool mHistory = false;
    bool mUseHistory = false;
    // The base density's offset last frame, and how far the wind carried it since.
    std::array<float, 2> mBaseOffset{};
    std::array<float, 2> mWindStep{};
    renderer::WorldPosition mOrigin; // the render origin of mBaseOffset

    // This frame's, for DeclareReads.
    rdg::TextureRef mShadowRef;
    rdg::TextureRef mSkyRef;
    rdg::TextureRef mLayerRef;
    rdg::TextureRef mDepthRef;
};

} // namespace air::pt
