#pragma once

// How the first surface is rasterized (PrimaryRaster.h) and the sun's shadow maps on it.

#include "air/core/Types.h"
#include "air/renderer/VirtualShadows.h"

namespace air::pt
{

// The first surface rasterized (docs/architecture.md §8.23, raytracing.raster): the camera rays' first hits
// from a visibility buffer (mesh instances by vertex pulling, clustered meshes by mesh shaders at the frame's
// level of detail), and the sun's light on that surface through cascaded shadow maps whose penumbrae are as
// wide as the sun's disc makes them. The rest of each path is traced as before.
struct RasterSettings
{
    bool enabled = false;
    // The clusters hidden behind the depth of the clusters drawn first are not drawn (two passes against a
    // depth pyramid: last frame's guess, then this frame's for what it missed); the image does not change.
    bool occlusionCulling = true;
    // With mesh shaders: the mesh instances drawn as meshlets, culled with the clusters on the GPU (frustum and depth
    // pyramid; RasterMeshlets.h); the image does not change. Off: by vertex pulling, culled on the CPU by their boxes.
    bool meshlets = true;
    // The sun's shadows at the first surface from shadow maps; false: they are traced. In the hybrid frame
    // (docs/architecture.md §8.34) the maps are the virtual ones or none, and it traces no edges (traceShadowEdges).
    bool sunShadowMaps = true;
    u32 cascades = 4; // 1 .. gpu::kRasterMaxCascades
    u32 shadowResolution = 2048;
    float shadowDistance = 150.0f;    // metres of view distance the maps cover; beyond, the shadows are traced
    float shadowFilterRadius = 30.0f; // metres: the farthest blocker a penumbra is searched for
    // The points the maps' filter finds partly lit (a shadow's edge) are traced: the maps' texels, several
    // pixels wide near the camera, otherwise show as steps along every shadow. Off: the filter's value.
    bool traceShadowEdges = true;
    // The sun's maps as virtual shadow maps (docs/architecture.md §8.32): clipmap levels of pages around the
    // camera, rendered where the receivers need them and the casters changed, cached otherwise. Off: the cascades.
    bool virtualShadows = true;
    u32 virtualShadowPages = 2048;           // the pool's physical pages (128 x 128 texels each)
    u32 virtualShadowBudget = 384;           // pages a frame renders at most; the others in the next frames
    float virtualShadowLodBias = 0.0f;       // log2 of the texels per pixel footprint: positive is coarser
    float virtualShadowCutTolerance = 24.0f; // texels of a level a changed cluster must move to make its pages dirty
    VirtualShadowSettings VirtualShadows() const
    {
        return {.pages = virtualShadowPages,
                .budget = virtualShadowBudget,
                .filterRadius = shadowFilterRadius,
                .lodBias = virtualShadowLodBias,
                .cutTolerance = virtualShadowCutTolerance,
                .traceEdges = traceShadowEdges};
    }
    bool operator==(const RasterSettings&) const = default;
};

} // namespace air::pt
