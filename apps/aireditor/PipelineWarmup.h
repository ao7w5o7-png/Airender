#pragma once

#include "air/rhi/RHIDevice.h"

#include <filesystem>
#include <string_view>

namespace air::editor
{

// Offline, adapter-local preparation. Uses the same pipeline descriptions as the game.
bool PrewarmPipelines(rhi::Device& device, const std::filesystem::path& root, std::string_view batch, u32 part,
                      u32 parts, const std::filesystem::path& recipes, bool requireRecipes);

} // namespace air::editor
