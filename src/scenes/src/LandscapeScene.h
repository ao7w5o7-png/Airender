#pragma once

// The scene `landscape` (Scenes.h), from its files under `root`.

#include "air/renderer/SceneDesc.h"

#include <filesystem>
#include <string>

namespace air::scenes
{

renderer::SceneDesc MakeLandscape(const std::filesystem::path& root, std::string* error);

} // namespace air::scenes
