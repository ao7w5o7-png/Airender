#pragma once

// The clipmap of the raster grass's ground maps over moves of the render origin (docs/architecture.md §8.31).

#include "air/renderer/shader/GrassFrameShared.h"

#include "air/core/Types.h"

#include <cmath>

namespace air::pt
{

// Where the ground's maps stand: per level the first world texel of its window along x and z, counted from the render
// origin, and what its storage adds to a world texel before it wraps (GrassFrame::groundWindow, groundPhase).
struct GrassWindows
{
    i32 at[2 * gpu::kGrassMapLevels] = {};
    i32 phase[2 * gpu::kGrassMapLevels] = {};

    // The render origin moves by whole texels of every level, but not by whole maps of the coarser ones: a texel keeps
    // its place in the storage, the phase takes the rest up.
    void MoveOrigin(double x, double z);
};

inline void GrassWindows::MoveOrigin(double x, double z)
{
    for (u32 i = 0; i < 2 * gpu::kGrassMapLevels; ++i)
    {
        const i32 texels =
            i32(std::llround((i % 2 == 0 ? x : z) / (double(gpu::kGrassMapTexel) * double(1u << (i / 2)))));
        at[i] -= texels;
        phase[i] = (phase[i] + texels) & i32(gpu::kGrassMapSize - 1);
    }
}

} // namespace air::pt
