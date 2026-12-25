#pragma once

// The plants that stand in the raster grass (renderer::GroundPlant, GrassPlantShared.h, docs/architecture.md §8.31),
// made by the program: per kind a layer and a few variants of its form, each a list of quads (lengths of stem, leaves,
// petals) in an order whose any first part is a thinner picture of the whole plant.

#include "air/renderer/GroundCover.h"

#include "air/renderer/shader/GrassPlantShared.h"

#include <vector>

namespace air::pt
{

struct GrassPlantSet
{
    std::vector<gpu::GrassPlantLayer> layers;
    std::vector<gpu::GrassPlantTemplate> templates;
    std::vector<gpu::GrassPlantQuad> quads;
    u32 cells = 0; // of all layers' windows
    // How the plants that reach above the sward thin out with the distance (gpu::GrassFrame's): the means of their
    // layers, each by how much of it shows.
    float headsFull = 1.0f;
    float headsThinning = 0.0f;
    float headsRadius = 1.0f;
    float headsHeight = 0.0f; // metres
};

// The same for the same cover. The kinds beyond gpu::kGrassMaxPlantLayers are left out.
GrassPlantSet MakeGrassPlants(const renderer::GroundCover& cover);

} // namespace air::pt
