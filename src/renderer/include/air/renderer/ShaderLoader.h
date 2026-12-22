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

// Check presence without decompressing the bytecode. Like LoadShader, dir is the feature directory.
bool ShaderExists(const rhi::Device& device, const std::filesystem::path& dir, const std::string& stem);

// Offline inventory for pipeline preparation. Returns feature/filename keys, or an empty list for
// a missing or damaged pack. Unlike normal runtime loads this verifies every compressed entry.
std::vector<std::string> ListPackedShaders(const std::filesystem::path& root);

// Call between frames after publishing renderer shaders. The scene and its simulation state
// survive a FrameRunner rebuild, so their pipelines need a separate invalidation.
void InvalidateSceneShaders();

// A compute pipeline whose shader is loaded up front and which is created the first time it is used:
// large kernels take the driver a while to compile, which then costs nothing while the feature that
// needs them is off. Use from the thread that builds frames.
class LazyComputePipeline
{
public:
    // Loads <dir>/<stem>.dxil|spv (entry point Main). Missing is fine: the pipeline is unavailable.
    void Load(const rhi::Device& device, const std::filesystem::path& dir, const std::string& stem,
              std::string debugName, u32 pushConstantBytes);
    // Get calls this automatically. Call before planning a cached pass to invalidate its baked
    // data only when different bytecode was accepted. Failed replacements keep the old pipeline.
    bool Refresh(rhi::Device& device);
    // The shader exists (always on the Null backend) and creating the pipeline has not failed.
    bool IsAvailable() const { return mAvailable; }
    // The pipeline, created on first use; invalid when that fails.
    rhi::PipelineHandle Get(rhi::Device& device);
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
    void Destroy(rhi::Device& device);

private:
    rhi::GraphicsPipelineDesc mDesc;
    rhi::PipelineHandle mPipeline;
    bool mAvailable = false;
};

} // namespace air::renderer
