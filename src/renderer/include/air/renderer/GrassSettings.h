#pragma once

// How the raster grass is made and lit (Grass.h); what grows is the scene's (GroundCover.h).

#include "air/core/Types.h"

namespace air::pt
{

// Raster grass (docs/architecture.md §8.31): blades and the plants among them, made every frame around the camera into
// the rasterized first surface (RasterSettings) on the materials that grow it (renderer::Material::grass) as the scene
// says (renderer::GroundCover); rays see the ground under them.
struct GrassSettings
{
    bool enabled = true;
    bool plants = true;    // the plants among the blades (renderer::GroundCover::plants)
    bool sway = true;      // the scene's own clustered plants sway in the wind (renderer::PlantSway); not the grass's
    float density = 0.0f;  // blades per square metre, all within fullDistance (at most 2040); 0: the scene's
    float height = 0.0f;   // metres: the mean blade's; 0: the scene's
    float width = 0.0f;    // metres: the mean blade's at its base; 0: the scene's
    float radius = 250.0f; // metres around the camera (at most some 800); beyond, the ground is shaded as the sward
    float fullDistance = 7.0f; // metres: beyond, fewer blades by the square of the distance, each wider
    float translucency = 0.8f; // the sun's light through a blade from behind (a leaf's: near what it reflects)
    float stiffness = 0.04f;   // metres of tip per metre of blade per m/s of wind
    // In the hybrid frame the grass and the ground under it send no rays: the sun reaches them through virtual shadow
    // maps, the indirect light comes from the world radiance cache, whose cells under them gather it; no noise, nothing
    // for a denoiser. Off: by the frame's rays, as every other surface (which see no blades).
    bool rasterLight = true;
    bool operator==(const GrassSettings&) const = default;
};

} // namespace air::pt
