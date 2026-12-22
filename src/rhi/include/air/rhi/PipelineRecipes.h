#pragma once

#include "air/rhi/RHITypes.h"

#include <filesystem>
#include <map>
#include <optional>
#include <set>

namespace air::rhi
{

struct PipelineRecipeList
{
    std::vector<ComputePipelineDesc> compute;
    std::vector<GraphicsPipelineDesc> graphics;
    std::vector<RayTracingPipelineDesc> rayTracing;
};

// Keep one recorder alive in the game or editor. Creation on any thread adds a recipe. Prewarming
// only calls Load, then resolves each non-empty assetKey against the current shader inventory.
class PipelineRecipes
{
public:
    explicit PipelineRecipes(std::filesystem::path path);
    ~PipelineRecipes();
    PipelineRecipes(const PipelineRecipes&) = delete;
    PipelineRecipes& operator=(const PipelineRecipes&) = delete;

    // Merges with the latest file. On failure the additions remain pending for the next save.
    bool HasPending() const;
    bool Save();
    static std::optional<PipelineRecipeList> Load(const std::filesystem::path& path);

    // Two export layouts can share the same library. Compare the complete replay state.
    static bool SameLayout(const RayTracingPipelineDesc& a, const RayTracingPipelineDesc& b);

    // Backends call these only after successful pipeline creation, including driver cache hits.
    static void Record(const ComputePipelineDesc& desc);
    static void Record(const GraphicsPipelineDesc& desc);
    static void Record(const RayTracingPipelineDesc& desc);

private:
    template <typename T> static void Add(const T& desc);
    std::filesystem::path mPath;
    std::set<std::string> mSeen;
    std::map<std::string, std::string> mPending; // canonical state -> first debug name
};

} // namespace air::rhi
