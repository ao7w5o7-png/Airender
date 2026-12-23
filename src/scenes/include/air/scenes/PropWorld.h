#pragma once

// The world of cells the streaming is shown and tested with (World.h).

#include "air/renderer/SceneDesc.h"

namespace air::scenes
{

// The procedural world of props (`prop_world`, docs/architecture.md §8.29): villages of houses round paved squares,
// colonnades and walls of ruins, fields of boulders and rings of standing stones spread over `sizeKm` x `sizeKm`
// kilometres in cells of 256 m on three levels (small props near the camera; villages, ruins, stone circles and
// boulders farther; towers, windmills and crags farthest), on a meadow. Deterministic, made from procedural clustered
// meshes (`detail` scales their triangles and the meadow's texels: 1 the full ones, less for tests), with no
// downloads.
struct PropWorldOptions
{
    float sizeKm = 4.0f;
    float detail = 1.0f;
    float density = 1.0f; // props per cell, relative
    u32 seed = 1;
    // The cells' HLODs (AddWorldHlods), cached in SceneAssetsDirectory()/prop_world_hlod in a file named by these
    // options unless `hlodCached` is false; none past 8 km (made at load for every cell, they are kept in memory). Off
    // by default: here they halve the TLAS but cost frame time and memory (docs/architecture.md §8.29).
    bool hlod = false;
    bool hlodCached = true;
    float dropPixels = 1.0f; // WorldDesc::dropPixels
};
renderer::SceneDesc MakePropWorld(const PropWorldOptions& options = {});

} // namespace air::scenes
