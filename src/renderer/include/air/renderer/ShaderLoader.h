#pragma once

#include "air/rhi/RHIDevice.h"

#include <filesystem>
#include <string>
#include <vector>

namespace air::renderer
{

// Loads <root>/<feature>/<stem>.dxil (D3D12) or .spv (Vulkan), falling back to <root>/shaders.airpack
// for packaged builds. A loose output always takes priority, including immediately after hot reload.
// On the Null backend a missing file is fine and yields an empty blob.
rhi::ShaderBlob LoadShader(const rhi::Device& device, const std::filesystem::path& dir, const std::string& stem,
                           std::string entryPoint);

// Offline inventory for pipeline preparation. Returns feature/filename keys, or an empty list for
// a missing or damaged pack. Unlike normal runtime loads this verifies every compressed entry.
std::vector<std::string> ListPackedShaders(const std::filesystem::path& root);

// Call between frames after publishing renderer shaders. The scene and its simulation state
// survive a FrameRunner rebuild, so their pipelines need a separate invalidation.
void InvalidateSceneShaders();

// A compute pipeline whose shader is loaded up front and which is created the first time it is used:
// large kernels take the driver a while to compile, which then costs nothing while the feature that
// needs them is off. A task creates it: a frame asks for all it needs while its graph is built, the driver
// compiles them side by side, and the command lists that bind them wait. Use from the thread that builds frames.
class LazyComputePipeline
{
public:
    // Loads <dir>/<stem>.dxil|spv (entry point Main). Missing is fine: the pipeline is unavailable.
    void Load(const rhi::Device& device, const std::filesystem::path& dir, const std::string& stem,
              std::string debugName, u32 pushConstantBytes);
    // Get calls this automatically. Call before planning a cached pass to invalidate its baked
    // data only when different bytecode was accepted. Failed replacements keep the old pipeline.
    bool Refresh(rhi::Device& device);
    // The shader exists (always on the Null backend) and the driver has not refused the pipeline.
    bool IsAvailable() const { return mAvailable; }
    // The pipeline, asked for on first use. Once the driver has refused it (a validation error of the frame that bound
    // it, whose draws and dispatches do nothing) IsAvailable() is false from the next call on.
    rhi::PipelineHandle Get(rhi::Device& device);
    // Get(), and waits for the driver: whether it took the pipeline, for who has to know at once (CreatePipelines).
    bool Create(rhi::Device& device);
    void Destroy(rhi::Device& device);

private:
    rhi::ComputePipelineDesc mDesc;
    rhi::PipelineHandle mPipeline;
    std::filesystem::path mScenePath;
    u64 mSceneRevision = 0; // zero for feature pipelines owned by FrameRunner
    bool mAvailable = false;
};

// The same for a raster pipeline: `desc` without its shaders, which are <dir>/<stem>.dxil|spv (entry
// point Main) for the stems given: a vertex shader (stem ending in ".vs") or a mesh shader (".ms"), and a
// pixel shader (".ps", none: depth only).
class LazyGraphicsPipeline
{
public:
    void Load(const rhi::Device& device, const std::filesystem::path& dir, rhi::GraphicsPipelineDesc desc,
              const std::string& vertexOrMeshStem, const std::string& pixelStem);
    bool IsAvailable() const { return mAvailable; }
    rhi::PipelineHandle Get(rhi::Device& device);
    bool Create(rhi::Device& device);
    void Destroy(rhi::Device& device);

private:
    rhi::GraphicsPipelineDesc mDesc;
    rhi::PipelineHandle mPipeline;
    bool mAvailable = false;
};

// The same for a ray tracing pipeline: `desc` without its library, which is <dir>/<stem>.dxil|spv.
class LazyRayTracingPipeline
{
public:
    void Load(const rhi::Device& device, const std::filesystem::path& dir, rhi::RayTracingPipelineDesc desc,
              const std::string& stem);
    bool IsAvailable() const { return mAvailable; }
    rhi::PipelineHandle Get(rhi::Device& device);
    void Destroy(rhi::Device& device);

private:
    rhi::RayTracingPipelineDesc mDesc;
    rhi::PipelineHandle mPipeline;
    bool mAvailable = false;
};

// Creates them side by side and waits: whether the driver took them all. For the pipelines whose results the GPU itself
// acts on (TLAS instances, the vertices of a BLAS, indirect arguments and their counts), before a pass is added that
// binds them: what a refused one should have written is whatever the memory held, and can take the device down.
template <typename... Lazy> bool CreatePipelines(rhi::Device& device, Lazy&... pipelines)
{
    (pipelines.Get(device), ...);
    return (pipelines.Create(device) && ...);
}

} // namespace air::renderer
