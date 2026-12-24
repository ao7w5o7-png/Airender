#pragma once

// The camera's water with the world radiance cache (docs/architecture.md §8.37), in real time with the hybrid's traced
// indirect light: what the water kernel leaves in its buffer (WaterShared.h) for passes that TracedIndirect adds with
// the cache bound, between its GI and its reflections (IndirectCacheUser), so that the reflections see the water's
// light and the cache's update takes the training of these passes.
//   PathTracer.WaterMirror (pathtracer.waterMirror, WaterMirror.hlsl): what the mirror rays of the water surfaces shown
//   without a random choice find, and MirrorFilter.h's passes around it.
//   PathTracer.WaterRefract (pathtracer.waterRefract, WaterRefract.hlsl): the camera's paths' first vertex in clear
//   water, where the kernel ends them (kFlagWaterRefract, Integrator.hlsli's WaterRefracts).

#include "MirrorFilter.h"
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

    // Loads WaterRefract.cs and WaterMirror.cs from shaderDir; a pipeline is created when first used.
    void Initialize(const std::filesystem::path& shaderDir);
    bool IsAvailable() const { return mRefract.IsAvailable(); }
    bool IsMirrorAvailable() const { return mMirror.IsAvailable(); }

    // What the frame gives the passes.
    struct Frame
    {
        MirrorFilter* mirrors = nullptr; // adds PathTracer.WaterMirror and this filter's passes (null: not)
        bool refracts = false;           // adds PathTracer.WaterRefract
        u32 width = 0;                   // the frame's (the mirrors')
        u32 height = 0;
        rdg::BufferRef paths;         // PathTracer.WaterBranches: the reflection paths, then the vertices in the water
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

    // This frame's resources, before TracedIndirect adds the passes (AddPasses).
    void SetFrame(const Frame& frame);
    void AddPasses(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const override;

private:
    rhi::Device& mDevice;
    renderer::LazyComputePipeline mRefract;
    renderer::LazyComputePipeline mMirror;
    rhi::PipelineHandle mFrameRefract;
    rhi::PipelineHandle mFrameMirror;
    Frame mFrame;
};

} // namespace air::pt
