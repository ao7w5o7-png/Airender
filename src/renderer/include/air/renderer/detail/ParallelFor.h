#pragma once

// A parallel loop for the renderer's CPU precomputation (sky tables, cloud volumes, volume bricks,
// texture decoding), which is handed no TaskSystem: it runs on the scheduler of the calling worker, or
// on TaskSystem::Global() from any other thread. Inside Background work (a scene rebuilt off the
// frame thread) its helpers stay Background, so they never hold up frame work. Shared with
// the built-in scenes (src/scenes); not for games.

#include "air/core/TaskSystem.h"

namespace air::renderer::detail
{

// Runs body(i) for i in [0, count) on the calling thread and the workers, in batches sized to the
// number of threads; returns once every index ran.
template <typename F> void ParallelFor(int count, F&& body)
{
    if (count <= 0)
    {
        return;
    }
    TaskSystem::Current().ParallelFor(u32(count), [&](u32 i) { body(int(i)); }, 0);
}

} // namespace air::renderer::detail
