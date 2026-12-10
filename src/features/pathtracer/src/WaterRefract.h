#pragma once

// PathTracer.WaterRefract (docs/architecture.md §8.37, pathtracer.waterRefract): in real time with the hybrid's traced
// indirect light, the camera's paths end at their first vertex in clear water (kFlagWaterRefract, Integrator.hlsli's
// WaterRefracts), which the water kernel appends after its reflection paths (WaterShared.h). This pass shades
// them with the world radiance cache (WaterRefract.hlsl): TracedIndirect adds it with the cache bound, between its GI
// and its reflections (IndirectCacheUser), so that the reflections see the water's light and the cache's update takes
// the vertices' training.

#include "TracedIndirect.h"

#include "air/rdg/RenderGraph.h"
#include "air/renderer/ShaderLoader.h"
#include "air/rhi/RHIDevice.h"

#include <filesystem>

namespace air::pt
{

class CloudMarcher;

class WaterRefract final : public IndirectCacheUser
{
public:
    explicit WaterRefract(rhi::Device& device);
    ~WaterRefract();

    WaterRefract(const WaterRefract&) = delete;
    WaterRefract& operator=(const WaterRefract&) = delete;

    // Loads WaterRefract.cs from shaderDir; the pipeline is created when first used.
    void Initialize(const std::filesystem::path& shaderDir);
    bool IsAvailable() const { return mPipeline.IsAvailable(); }

    // What the frame gives the pass.
    struct Frame
    {
        rdg::BufferRef paths;         // PathTracer.WaterBranches: the vertices after the reflection paths
        rdg::TextureRef accumulation; // the frame's samples, which their light is added to
        // In a frame of the hybrid's own (mode B) the first surfaces' light the reflections' screen hits take
        // (PathTracer.DirectLight, TracedIndirect::Frame::surfaceLight), written before: their light is added to it
        // too, so that a screen hit on the water takes the light beyond its surface (invalid: mode A, where that light
        // is the accumulation's).
        rdg::TextureRef surfaceLight;
        rdg::TextureRef diffuseSignal;        // the denoisers' signals (invalid: none)
        rdg::TextureRef specularSignal;       // the denoisers' signals (invalid: none)
        const CloudMarcher* clouds = nullptr; // its maps, which the rays' misses read (null: none this frame)
    };

    // This frame's resources, before TracedIndirect adds the pass (AddPasses).
    void SetFrame(const Frame& frame);
    void AddPasses(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const override;

private:
    rhi::Device& mDevice;
    renderer::LazyComputePipeline mPipeline;
    rhi::PipelineHandle mFramePipeline;
    Frame mFrame;
};

} // namespace air::pt
