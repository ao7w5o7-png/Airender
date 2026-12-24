#pragma once

// The mirror image of the water shown without a random choice (pathtracer.waterMirror, docs/architecture.md §8.37),
// between the passes that trace it (WaterRefract.h's PathTracer.WaterMirror, TracedIndirect's
// PathTracer.Indirect.ReflectWater) and the frame: they leave each pixel's light, and where it comes from and
// what it counts there, in two textures, and PathTracer.WaterMirror.Means and .Filter add the image to the frame's
// samples, as wide as the ripples smear it (WaterMirrorFilter.hlsl).

#include "air/rdg/RenderGraph.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/shader/HlslCompat.h"
#include "air/rhi/RHIDevice.h"

#include "../shaders/PathTracerShared.h"

#include <filesystem>

namespace air::pt
{

class MirrorFilter final
{
public:
    // One pass's image at the render size (WaterMirrorFilterConstants): the light its mirror rays bring (RGBA16F), the
    // lobe each stands for and what it counts at its pixel (RGBA32_UINT).
    struct Image
    {
        rdg::TextureRef light;
        rdg::TextureRef lobes;
        u32 width = 0;
        u32 height = 0;
    };

    explicit MirrorFilter(rhi::Device& device);
    ~MirrorFilter();

    MirrorFilter(const MirrorFilter&) = delete;
    MirrorFilter& operator=(const MirrorFilter&) = delete;

    // Loads WaterMirrorFilter.cs from shaderDir; the pipeline is created when first used.
    void Initialize(const std::filesystem::path& shaderDir);
    bool IsAvailable() const { return mFilter.IsAvailable(); }

    // A new image, empty where `cleared` (for a pass that writes the pixels of its water alone).
    Image CreateImage(rdg::RenderGraph& graph, u32 width, u32 height, bool cleared);

    // The frame's samples per pixel, exposure, camera and jitter (FrameData's), before its passes.
    void SetFrame(u32 samplesPerPixel, float exposure, const gpu::CameraData& camera, hlsl::float2 jitter);

    // Adds the image to `samples`, the frame's, and to `surfaceLight`, the exposed light the reflections' screen hits
    // read, where it is valid.
    void AddPasses(rdg::RenderGraph& graph, const Image& image, rdg::TextureRef samples, rdg::TextureRef surfaceLight);

private:
    rhi::Device& mDevice;
    renderer::LazyComputePipeline mFilter;
    float mToSamples = 1.0f; // WaterMirrorFilterConstants'
    gpu::CameraData mCamera{};
    hlsl::float2 mJitter{};
};

} // namespace air::pt
