#pragma once

// The fog in real time (docs/architecture.md §8.38, FroxelFogShared.h): the scene's fog media lit in froxels, before
// Frame.Resolve, which lays them over the frame.
//   Fog.TileDepth  each froxel column's farthest surface (the guides' view depth)
//   Fog.Inject     each froxel's density and light: the sun through its traced visibility (god rays), the
//                            sky through its traced openness, the brightest light groups through shadow rays, kept in
//                            a history over frames (which lives here, reprojected through the previous camera)
//   Fog.Integrate  front to back along each column

#include "air/rdg/RenderGraph.h"
#include "air/renderer/AtmosphereSettings.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/ShaderLoader.h"
#include "air/rhi/RHIDevice.h"

#include "air/renderer/shader/FroxelFogShared.h"

#include <array>
#include <filesystem>
#include <vector>

namespace air::pt
{

class FroxelFog
{
public:
    explicit FroxelFog(rhi::Device& device);
    ~FroxelFog();

    FroxelFog(const FroxelFog&) = delete;
    FroxelFog& operator=(const FroxelFog&) = delete;

    void Initialize(const std::filesystem::path& shaderDir);
    bool IsAvailable() const;

    struct Frame
    {
        u32 width = 0; // the render size
        u32 height = 0;
        gpu::FroxelConstants scene{}; // the scene's bindless indices the passes read (frameData .. skyTable)
        rdg::TextureRef viewDepth;    // the guides'
        hlsl::float3 cameraPosition{};
        hlsl::float3 drift{}; // FrameData::fogDrift
        u32 frameIndex = 0;
        bool historyValid = true;  // the previous frame's history may be reprojected
        bool accumulating = false; // the path tracer accumulates: every froxel traces, the history a running mean
    };

    // What Resolve reads (FroxelFogShared.h): the integrated froxels, the light beyond them, their FroxelFrame.
    struct Output
    {
        rdg::TextureRef fog;
        rdg::TextureRef far;
        u32 data = 0; // ByteAddressBuffer
        u32 offset = 0;
        // Where the slices lie, and the share of the textures the frame covers (slots::kFogVolume).
        u32 slices = 0;
        float nearDepth = 0.0f;
        float farDepth = 0.0f;
        float width = 0.0f;
        float height = 0.0f;
    };
    Output AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const FogSettings& settings,
                     const Frame& frame);

    // Accumulating, the last frame's froxels and view depth are kept: a frame that traces nothing (the accumulation
    // complete) lays them over the image again. None (an invalid fog) when there are none of that size.
    struct Kept
    {
        Output output;
        rdg::TextureRef viewDepth;
    };
    Kept AddKept(rdg::RenderGraph& graph, u32 width, u32 height);

    struct Stats
    {
        u32 gridX = 0;
        u32 gridY = 0;
        u32 gridZ = 0;
        u32 lights = 0; // light groups the froxels weighed this frame
    };
    const Stats& GetStats() const { return mStats; }

private:
    void Resize(u32 gridX, u32 gridY, u32 gridZ);
    void Release();
    void ReleaseKept();
    void MakeKept(u32 width, u32 height);

    rhi::Device& mDevice;
    renderer::LazyComputePipeline mTileDepth;
    renderer::LazyComputePipeline mInject;
    renderer::LazyComputePipeline mIntegrate;
    // The history (the light groups' light and the traced frames it holds; the sun's visibility and the sky's
    // openness), two of each: last frame's, read, and this frame's, written.
    std::array<rhi::TextureHandle, 2> mHistory;
    std::array<rhi::TextureHandle, 2> mVisibility;
    u32 mCurrent = 0;
    bool mFresh = true; // no history yet (made, or made again at another size)
    Stats mStats;
    // Accumulating: the integrated froxels, the light beyond them and the view depth of the last frame that traced,
    // and its FroxelFrame (the lights' list left out: Resolve does not read it).
    struct KeptTextures
    {
        rhi::TextureHandle fog, far, depth;
        u32 width = 0, height = 0, gridX = 0, gridY = 0, gridZ = 0;
        bool valid = false; // written by a frame
        gpu::FroxelFrame frame{};
    } mKept;
    std::vector<std::pair<float, u32>> mLightOrder; // per frame
};

} // namespace air::pt
