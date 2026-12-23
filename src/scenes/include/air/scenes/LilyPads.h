#pragma once

// Water lilies for a pond: the plants of the zorah scenes' water.

#include "air/renderer/SceneDesc.h"

#include <array>
#include <optional>
#include <string>

namespace air::scenes
{

// Lily pads floating on a pond (LilyPads.cpp; docs/architecture.md §8.22, Zorah): `water` is its surface, a
// horizontal quad (corners in order). What crosses the water's level there, by its bounds (walls, paving laid over
// the quad's margins, floating bowls), is kept clear; the floor holding the pond (bounds over a quarter of it) is
// not. The pads gather in patches along the open water's edges, a few lie alone near them and the middle stays open
// for the reflections; water lilies' flowers and buds stand among them. With `models` (LoadLilyModels) they are
// instances of its templates, whose meshes, materials and textures the scene's first pond adds; without, one mesh
// per pond made here, in one material whose textures (an atlas of twelve kinds of pads, their underside, petals,
// sepals and stamens) the first pond adds. The same seed lays the same pads in the same places either way. Returns
// how many pads it laid: none on less than 6 m2 of open water, or where less than a third of the surface is open
// (bounds that cover a basin hide its water).
u32 AddLilyPads(renderer::SceneDesc& scene, const std::array<hlsl::float3, 4>& water, u64 seed,
                const renderer::SceneDesc* models = nullptr);

// The water lilies' templates, made in Blender from photos (tools/blender/lilies; `python3 tools/air.py fetch-scenes
// lilies` builds <assets>/lilies/lilies.glb): a scene of the file alone, its meshes named by what they are
// (LilyPad_*, LilyPadCurled_*, WaterLily_White*, WaterLily_Pink*, LilyBud_*; each primitive a mesh "<name>.<i>") at
// unit size round the origin. nullopt with `error` when the file is not built, cannot be read or lacks a kind.
std::optional<renderer::SceneDesc> LoadLilyModels(std::string* error = nullptr);

} // namespace air::scenes
