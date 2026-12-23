#pragma once

// Where a forest's plants and their TLAS instances go on the GPU (ForestScene, docs/architecture.md §8.42): the cells
// its plants are chosen by, the partitions of its partitioned TLAS and how many instances it takes, from the forest
// alone. A camera goes anywhere: what is sized by where one starts runs out where the forest is denser, and the plants
// that find no room there are not drawn, or at the level they had. The plants kept (Forest::plants but the layers') go
// where they stand; those of the layers (Forest::layers) to the chunks ForestNearPlants gives them.

#include "air/renderer/Forest.h"

#include <array>
#include <vector>

namespace air::renderer
{

// The partitions a level's instances go to: 0, one of the plant's own (its model's first level, at full detail), or 1 -
// 3, its cell's in the grid of that band, coarser the further away the level is drawn.
inline constexpr u32 kForestBands = 4;
u32 ForestLevelBand(const ForestLevel& level, bool first);

struct ForestLayout
{
    float x = 0.0f; // the corner every grid starts at (the least x and z of a plant)
    float z = 0.0f;

    // The cells plants are chosen by: `cellSide` along each side, of `cellSize` metres.
    float cellSize = 0.0f;
    u32 cellSide = 0;
    std::vector<u32> order;  // of Forest::plants those kept, the plants of a cell one after another
    std::vector<u32> ranges; // per cell its first plant in `order` and their count

    // The partitions of bands 1 - 3: per band its cells' size and how many along each side, and in `cellPartitions` its
    // first cell. A cell has a partition, or, where its plants' levels may take more instances than a partition holds
    // (kForestMaxLevelParts), as many strips of it along x as hold them: per cell its first partition | their count
    // less one << 24 (gpu::PlantCellPartition).
    std::array<float, kForestBands> bandCell{};
    std::array<u32, kForestBands> bandSide{};
    std::array<u32, kForestBands> bandFirst{};
    std::vector<u32> cellPartitions;
    u32 partitions = 0; // of all of them
    u32 splitCells = 0; // cells of more than one
    u32 fullest = 0;    // the most instances any of them can be asked to hold, whatever the levels of its plants

    // About the most parts the levels for a camera take, wherever over the plants it stands: the kept plants', and
    // those of the layers' about it; and the most plants at full detail (each in a partition of its own).
    u64 mostParts = 0;
    u64 layerParts = 0;
    u32 mostFullDetail = 0;
    u32 layerChunks = 0; // the chunks for the layers' plants (ForestNearChunks)

    // The partition of the plant that stands at (px, pz), at a level of band 1 - 3.
    u32 Partition(u32 band, float px, float pz) const;
};

ForestLayout LayOutForest(const Forest& forest);

} // namespace air::renderer
