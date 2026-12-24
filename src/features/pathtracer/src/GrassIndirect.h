#pragma once
// The raster grass's indirect light from the world radiance cache (docs/architecture.md §8.31, GrassIndirect.hlsl): its
// pixels ask for the cells of the ground they stand on, whose own rays gather the light, and trace none themselves.
//   Grass.Ask       Compute: the cells the grass shows, which then trace (PathTracer.Indirect.AskedTrace)
//   Grass.Indirect  Compute: into the frame's samples, between the GI and the reflections

#include "air/rdg/RenderGraph.h"
#include "air/renderer/ShaderLoader.h"

#include "TracedIndirect.h"

#include <array>
#include <filesystem>

namespace air::pt
{

class GrassIndirect final : public IndirectCacheUser
{
public:
    explicit GrassIndirect(rhi::Device& device) : mDevice(device) {}
    ~GrassIndirect();

    GrassIndirect(const GrassIndirect&) = delete;
    GrassIndirect& operator=(const GrassIndirect&) = delete;

    void Initialize(const std::filesystem::path& shaderDir);
    bool IsAvailable() const { return mPipeline.IsAvailable() && mAsk.IsAvailable(); }

    // What the frame gives the pass.
    struct Frame
    {
        u32 width = 0;
        u32 height = 0;
        rdg::BufferRef primaryHits;
        rdg::TextureRef diffuseAlbedo;
        rdg::TextureRef specularAlbedo;
        std::array<rdg::TextureRef, 2> ground; // Grass::Output's
        rdg::TextureRef sunShare;              // Grass::Output::light
        rdg::BufferRef sky;                    // HybridDirect::GetGrassSky
        rdg::TextureRef samples;               // the frame's, which the light is added to
        rdg::TextureRef surfaceLight;          // the first surfaces' light the reflections' screen hits read
    };

    // This frame's resources, before TracedIndirect adds the pass (AddPasses).
    void SetFrame(const Frame& frame);
    void AddAsks(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const override;
    void AddPasses(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const override;

private:
    rhi::Device& mDevice;
    renderer::LazyComputePipeline mPipeline;
    renderer::LazyComputePipeline mAsk;
    rhi::PipelineHandle mFramePipeline;
    rhi::PipelineHandle mFrameAsk;
    Frame mFrame;
};

} // namespace air::pt
