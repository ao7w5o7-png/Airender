#pragma once

// Refits of a TLAS the GPU builds (docs/architecture.md §8.22, "TLAS refits"). Internal to the renderer.

#include "air/core/Types.h"

namespace air::renderer
{

// Whether a frame's build of the TLAS refits the last one's tree (rhi::CommandList::BuildTlasFromBuffer's `refit`)
// rather than building it anew (ClusterSettings::tlasRefits): only when its instances are the last build's (none came,
// went or was hidden: their transforms and BLAS alone changed), and at most `refits` times in a row, as a refit keeps
// the tree, whose boxes grow as things move apart, and the rays slow down. ClusterScene, DynamicScene and SurfaceTlas
// (a terrain's or a sea's) hold one for the TLAS each builds (a TLAS made with allowUpdate when `refits` > 0).
class TlasRefits
{
public:
    explicit TlasRefits(u32 refits) : mRefits(refits) {}
    // A build: true to refit. `same`: the instances are the last build's.
    bool Next(bool same)
    {
        const bool refit = same && mBuilt && mInARow < mRefits;
        mInARow = refit ? mInARow + 1 : 0;
        mBuilt = true;
        return refit;
    }

private:
    u32 mRefits = 0;
    u32 mInARow = 0;
    bool mBuilt = false;
};

} // namespace air::renderer
