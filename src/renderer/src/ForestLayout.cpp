#include "air/renderer/ForestLayout.h"

#include "../shaders/ForestManageShared.h"
#include "air/core/Assert.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/ForestNear.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace air::renderer
{

namespace
{

constexpr float kSelectCell = 32.0f; // metres
constexpr float kBandCell[kForestBands] = {0.0f, 16.0f, 64.0f, 128.0f};
constexpr float kBandFrom[kForestBands] = {0.0f, 0.0f, 150.0f, 800.0f}; // a level goes to the band its distance reaches
constexpr u32 kMaxStrips = 16;                                          // of a cell
// The rows of cells plants are chosen by that hold whole cells of every band: what a task takes to write to the grids'
// cells alone.
constexpr u32 kBlockRows = u32(kBandCell[kForestBands - 1] / kSelectCell);
static_assert(float(kBlockRows) * kSelectCell == kBandCell[kForestBands - 1]);

// PlantScale's least and its root mean square (uniform from 0.8 to 1): the distances at which plants change level cover
// discs of areas that go as its square.
constexpr float kLeastScale = 0.8f;
constexpr float kMeanScale = 0.9018f;
// And the root mean square of the share of its model's radius a plant is drawn within (gpu::PlantRadius).
constexpr float kMeanReach = 0.9345f;

u32 SideOf(float extent, float cell)
{
    return std::max(u32(std::ceil(extent / cell)), 1u);
}

// Calls fn(row) for every row of the select cells, the blocks of kBlockRows rows in parallel.
template <typename F> void ForEachRow(u32 rows, F&& fn)
{
    TaskSystem::Current().ParallelFor((rows + kBlockRows - 1) / kBlockRows,
                                      [&](u32 block)
                                      {
                                          for (u32 z = block * kBlockRows; z < std::min((block + 1) * kBlockRows, rows);
                                               ++z)
                                          {
                                              fn(z);
                                          }
                                      });
}

// The partitions of bands 1 - 3 (ForestLayout::cellPartitions): each cell's plants at the levels of the band that take
// the most instances, together, whatever the camera.
void LayOutPartitions(const Forest& forest, ForestLayout& layout)
{
    // Per model and band the most parts of a level drawn within the model's radius.
    std::vector<std::array<u32, kForestBands>> most(forest.models.size());
    for (size_t m = 0; m < forest.models.size(); ++m)
    {
        const ForestModel& model = forest.models[m];
        for (u32 k = 1; k < model.levelCount; ++k)
        {
            const ForestLevel& level = forest.levels[model.firstLevel + k];
            u32& parts = most[m][ForestLevelBand(level, false)];
            parts = level.distance * kLeastScale <= model.radius ? std::max(parts, level.partCount) : parts;
        }
    }
    std::vector<u32> loads(layout.cellPartitions.size(), 0);
    const auto cellOf = [&](u32 band, const ForestPlant& p)
    { return gpu::PlantGridCell(layout.x, layout.z, layout.bandCell[band], layout.bandSide[band], p.x, p.z); };
    ForEachRow(layout.cellSide,
               [&](u32 row)
               {
                   for (u32 c = row * layout.cellSide; c < (row + 1) * layout.cellSide; ++c)
                   {
                       for (u32 i = 0; i < layout.ranges[2 * c + 1]; ++i)
                       {
                           const ForestPlant& p = forest.plants[layout.order[layout.ranges[2 * c] + i]];
                           for (u32 band = 1; band < kForestBands; ++band)
                           {
                               loads[layout.bandFirst[band] + cellOf(band, p)] += most[p.model][band];
                           }
                       }
                   }
               });
    // A crowded cell's strips: the fewest that hold its plants.
    const auto strips = [&](u32 band, u32 cell, u32& load)
    {
        const u32 column = cell % layout.bandSide[band];
        const u32 row = cell / layout.bandSide[band];
        const float size = layout.bandCell[band];
        const u32 lastX = std::min(u32((float(column) + 1.0f) * size / layout.cellSize - 0.5f), layout.cellSide - 1);
        const u32 lastZ = std::min(u32((float(row) + 1.0f) * size / layout.cellSize - 0.5f), layout.cellSide - 1);
        const u32 firstX = u32(float(column) * size / layout.cellSize);
        const u32 firstZ = u32(float(row) * size / layout.cellSize);
        u32 best = 1;
        for (u32 count = 2; count <= kMaxStrips && load > kForestMaxLevelParts; ++count)
        {
            std::array<u32, kMaxStrips> held{};
            for (u32 z = firstZ; z <= lastZ; ++z)
            {
                for (u32 x = firstX; x <= lastX; ++x)
                {
                    const u32 c = z * layout.cellSide + x;
                    for (u32 i = 0; i < layout.ranges[2 * c + 1]; ++i)
                    {
                        const ForestPlant& p = forest.plants[layout.order[layout.ranges[2 * c] + i]];
                        if (cellOf(band, p) == cell)
                        {
                            held[gpu::PlantCellPartition((count - 1) << 24, layout.x, size, p.x)] +=
                                most[p.model][band];
                        }
                    }
                }
            }
            const u32 fullest = *std::max_element(held.begin(), held.end());
            if (fullest < load)
            {
                load = fullest;
                best = count;
            }
        }
        return best;
    };
    for (u32 band = 1; band < kForestBands; ++band)
    {
        for (u32 cell = 0; cell < layout.bandSide[band] * layout.bandSide[band]; ++cell)
        {
            u32& load = loads[layout.bandFirst[band] + cell];
            const u32 count = load > kForestMaxLevelParts ? strips(band, cell, load) : 1;
            layout.cellPartitions[layout.bandFirst[band] + cell] = layout.partitions | (count - 1) << 24;
            layout.partitions += count;
            layout.splitCells += count > 1 ? 1 : 0;
            layout.fullest = std::max(layout.fullest, load);
        }
    }
}

// What a plant of a model at its level k counts for: its instances, or itself at full detail.
using LevelCount = float (*)(const Forest& forest, const ForestModel& model, u32 k);
float Parts(const Forest& forest, const ForestModel& model, u32 k)
{
    return float(forest.levels[model.firstLevel + k].partCount);
}
float FullDetail(const Forest& forest, const ForestModel& model, u32 k)
{
    return k == 0 && forest.levels[model.firstLevel].partCount > 0 ? 1.0f : 0.0f;
}

// Calls fn(radius, more) for what a plant of the model counts for more within a radius of the camera than beyond it,
// over the levels it goes through (infinite: wherever it is): a level is drawn between two distances, its plants those
// within the one less those within the other.
template <typename F> void ForEachStep(const Forest& forest, const ForestModel& model, LevelCount count, F&& fn)
{
    const float end = model.radius * kMeanReach;
    const auto start = [&](u32 k)
    {
        const ForestLevel& level = forest.levels[model.firstLevel + k];
        const float distance = level.distance * kMeanScale;
        return k == 1 && !level.bounds ? std::min(distance, forest.fullDetail) : distance;
    };
    for (u32 k = 0; k < model.levelCount; ++k)
    {
        const float from = k == 0 ? 0.0f : start(k);
        const float to = std::min(k + 1 < model.levelCount ? start(k + 1) : end, end);
        const float counts = count(forest, model, k);
        if (to > from && counts > 0.0f)
        {
            fn(to, counts);
            fn(from, -counts);
        }
    }
}

// About the most that the kept plants at a camera's levels count for, wherever it stands (ForestLayout::mostParts). It
// is a sum over discs about the camera (ForEachStep), each the plants of an image of the ground: for every place a
// camera may stand at once a few passes over those. The radii are gathered within 5%, an image's cells a sixth of its
// radius at most (32 metres), the plants of one spread over it, the camera on a grid of 8 metres and at the plants'
// height (above them its distances only grow). Within some percent of the count plant by plant.
u64 MostKept(const Forest& forest, const ForestLayout& layout, float extent, LevelCount count)
{
    constexpr float kRatio = 1.05f;
    constexpr float kMostCells = 4096.0f; // along a side of an image
    struct Image
    {
        float radius = 0.0f;
        float size = 0.0f;
        u32 side = 0;
        std::vector<float> sums; // per row its cells' parts, summed along it from 0 on (side + 1 of them)
    };
    struct Step
    {
        u32 image = 0;
        float parts = 0.0f;
    };
    std::vector<Image> images;
    std::vector<std::vector<Step>> steps(forest.models.size());
    std::vector<float> everywhere(forest.models.size(), 0.0f);
    std::map<int, u32> places; // per radius in use (the logarithm to the base kRatio, rounded) its image
    for (size_t m = 0; m < forest.models.size(); ++m)
    {
        ForEachStep(forest, forest.models[m], count,
                    [&](float radius, float parts)
                    {
                        if (!std::isfinite(radius))
                        {
                            everywhere[m] += parts;
                        }
                        else if (radius >= 1.0f && parts != 0.0f)
                        {
                            const int key = int(std::lround(std::log(radius) / std::log(kRatio)));
                            const auto [at, added] = places.try_emplace(key, u32(images.size()));
                            if (added)
                            {
                                Image& image = images.emplace_back();
                                image.radius = std::pow(kRatio, float(key));
                                image.size = kSelectCell;
                                while (image.size > 2.0f && image.size > image.radius / 6.0f)
                                {
                                    image.size *= 0.5f;
                                }
                                while (extent / image.size > kMostCells)
                                {
                                    image.size *= 2.0f;
                                }
                                image.side = SideOf(extent, image.size);
                                image.sums.assign(size_t(image.side) * (image.side + 1), 0.0f);
                            }
                            steps[m].push_back({at->second, parts});
                        }
                    });
    }
    // The images, the cells plants are chosen by a row at a time, or as many rows as a cell of an image covers.
    u32 rows = 1;
    for (const Image& image : images)
    {
        rows = std::max(rows, u32(image.size / kSelectCell));
    }
    std::vector<double> rest(layout.cellSide, 0.0);
    TaskSystem::Current().ParallelFor(
        (layout.cellSide + rows - 1) / rows,
        [&](u32 block)
        {
            for (u32 row = block * rows; row < std::min((block + 1) * rows, layout.cellSide); ++row)
            {
                for (u32 c = row * layout.cellSide; c < (row + 1) * layout.cellSide; ++c)
                {
                    for (u32 i = 0; i < layout.ranges[2 * c + 1]; ++i)
                    {
                        const ForestPlant& p = forest.plants[layout.order[layout.ranges[2 * c] + i]];
                        for (const Step& step : steps[p.model])
                        {
                            Image& image = images[step.image];
                            const u32 cell = gpu::PlantGridCell(layout.x, layout.z, image.size, image.side, p.x, p.z);
                            image.sums[size_t(cell / image.side) * (image.side + 1) + cell % image.side + 1] +=
                                step.parts;
                        }
                        rest[row] += double(everywhere[p.model]);
                    }
                }
            }
        });
    for (Image& image : images)
    {
        TaskSystem::Current().ParallelFor(
            image.side,
            [&](u32 row)
            {
                float* sums = image.sums.data() + size_t(row) * (image.side + 1);
                for (u32 x = 0; x < image.side; ++x)
                {
                    sums[x + 1] += sums[x];
                }
            },
            16);
    }

    // The camera's grid: per place the discs' rows, each as wide as the disc is on average over the row's height.
    float spacing = 0.25f * kSelectCell;
    while (extent / spacing > 1024.0f)
    {
        spacing *= 2.0f;
    }
    const u32 side = SideOf(extent, spacing);
    std::vector<double> best(side, 0.0);
    TaskSystem::Current().ParallelFor(
        side,
        [&](u32 cameraRow)
        {
            std::vector<float> parts(side, 0.0f);
            for (const Image& image : images)
            {
                const float z = (float(cameraRow) + 0.5f) * spacing / image.size;
                const float radius = image.radius / image.size;
                const float top = float(image.side);
                for (int row = std::max(int(std::floor(z - radius)), 0);
                     row <= std::min(int(std::floor(z + radius)), int(image.side) - 1); ++row)
                {
                    constexpr int kSamples = 8;
                    float width = 0.0f;
                    for (int i = 0; i < kSamples; ++i)
                    {
                        const float y = float(row) + (float(i) + 0.5f) / float(kSamples) - z;
                        width += std::sqrt(std::max(radius * radius - y * y, 0.0f)) / float(kSamples);
                    }
                    const float* sums = image.sums.data() + size_t(row) * (image.side + 1);
                    const auto upTo = [&](float x)
                    {
                        const float at = std::clamp(x, 0.0f, top);
                        const u32 i = std::min(u32(at), image.side - 1);
                        return sums[i] + (sums[i + 1] - sums[i]) * (at - float(i));
                    };
                    for (u32 x = 0; x < side; ++x)
                    {
                        const float centre = (float(x) + 0.5f) * spacing / image.size;
                        parts[x] += upTo(centre + width) - upTo(centre - width);
                    }
                }
            }
            best[cameraRow] = double(*std::max_element(parts.begin(), parts.end()));
        });
    double total = *std::max_element(best.begin(), best.end());
    for (const double r : rest)
    {
        total += r;
    }
    return u64(std::max(total, 0.0));
}

// Per layer its models' shares of its plants, in cells of it spread over the ground.
std::vector<std::vector<double>> LayerShares(const Forest& forest)
{
    constexpr u32 kCells = 64;
    std::vector<std::vector<double>> shares;
    for (const ForestLayer& layer : forest.layers)
    {
        std::array<std::vector<ForestPlant>, kCells> cells;
        TaskSystem::Current().ParallelFor(
            kCells,
            [&](u32 i)
            {
                // (the R2 sequence)
                const double u = 0.5 + 0.7548776662466927 * double(i);
                const double v = 0.5 + 0.5698402909980532 * double(i);
                layer.place(std::min(u32((u - std::floor(u)) * double(layer.side)), layer.side - 1),
                            std::min(u32((v - std::floor(v)) * double(layer.side)), layer.side - 1), cells[i]);
            });
        std::vector<double>& perModel = shares.emplace_back(forest.models.size(), 0.0);
        double plants = 0.0;
        for (const std::vector<ForestPlant>& cell : cells)
        {
            plants += double(cell.size());
            for (const ForestPlant& p : cell)
            {
                perModel[p.model] += 1.0;
            }
        }
        for (double& share : perModel)
        {
            share /= std::max(plants, 1.0);
        }
    }
    return shares;
}

// The share of the square from (x, z) to (x + 1, z + 1) that lies within `radius` of the origin.
double DiscShare(float x, float z, float radius)
{
    constexpr u32 kRows = 64;
    double share = 0.0;
    for (u32 row = 0; row < kRows; ++row)
    {
        const float at = z + (float(row) + 0.5f) / float(kRows);
        const float half = std::sqrt(std::max(radius * radius - at * at, 0.0f));
        share += double(std::max(std::min(x + 1.0f, half) - std::max(x, -half), 0.0f)) / double(kRows);
    }
    return share;
}

// About the most that the layers' plants at a camera's levels count for: for each layer, wherever the camera stands,
// its cells' plants spread over them, of its models as its shares say.
u64 MostOfLayers(const Forest& forest, std::span<const std::vector<double>> shares, LevelCount count)
{
    double total = 0.0;
    for (size_t l = 0; l < forest.layers.size(); ++l)
    {
        const ForestLayer& layer = forest.layers[l];
        std::map<int, double> steps; // per radius (within 2%) how much more a plant counts for within it than beyond
        const double ratio = std::log(1.02);
        for (size_t m = 0; m < shares[l].size(); ++m)
        {
            if (shares[l][m] > 0.0)
            {
                ForEachStep(forest, forest.models[m], count,
                            [&](float radius, float more)
                            {
                                if (radius > 0.0f)
                                {
                                    steps[int(std::lround(std::log(double(radius)) / ratio))] +=
                                        shares[l][m] * double(more);
                                }
                            });
            }
        }
        if (steps.empty())
        {
            continue;
        }
        const auto radius = [&](int step) { return float(std::exp(double(step) * ratio)); };
        total += MostAboutCamera(layer, radius(steps.rbegin()->first), layer.cellPlants,
                                 [&](float x, float z)
                                 {
                                     double counts = 0.0;
                                     for (const auto& [step, more] : steps)
                                     {
                                         counts += more * DiscShare(x, z, radius(step) / layer.cellSize);
                                     }
                                     return counts;
                                 });
    }
    return u64(std::max(total, 0.0));
}

} // namespace

u32 ForestLevelBand(const ForestLevel& level, bool first)
{
    if (first)
    {
        return 0;
    }
    u32 band = 1;
    while (band + 1 < kForestBands && level.distance >= kBandFrom[band + 1])
    {
        ++band;
    }
    return band;
}

u32 ForestLayout::Partition(u32 band, float px, float pz) const
{
    const u32 cell = gpu::PlantGridCell(x, z, bandCell[band], bandSide[band], px, pz);
    return gpu::PlantCellPartition(cellPartitions[bandFirst[band] + cell], x, bandCell[band], px);
}

ForestLayout LayOutForest(const Forest& forest)
{
    ForestLayout layout;
    AIR_CHECK(forest.layerPlants <= forest.plants.size(), "a forest of {} plants, {} of them its layers'",
              forest.plants.size(), forest.layerPlants);
    const u32 plants = u32(forest.plants.size()) - forest.layerPlants;
    float maxX = 0.0f;
    float maxZ = 0.0f;
    if (plants > 0)
    {
        layout.x = layout.z = std::numeric_limits<float>::max();
        maxX = maxZ = std::numeric_limits<float>::lowest();
    }
    for (const ForestPlant& p : std::span(forest.plants).first(plants))
    {
        layout.x = std::min(layout.x, p.x);
        layout.z = std::min(layout.z, p.z);
        maxX = std::max(maxX, p.x);
        maxZ = std::max(maxZ, p.z);
    }
    const float extent = std::max(maxX - layout.x, maxZ - layout.z) + 1.0f;

    // The plants by cell.
    layout.cellSize = kSelectCell;
    layout.cellSide = SideOf(extent, kSelectCell);
    const u32 cells = layout.cellSide * layout.cellSide;
    std::vector<u32> cellOf(plants);
    TaskSystem::Current().ParallelFor(
        plants,
        [&](u32 p)
        {
            cellOf[p] = gpu::PlantGridCell(layout.x, layout.z, kSelectCell, layout.cellSide, forest.plants[p].x,
                                           forest.plants[p].z);
        },
        4096);
    layout.ranges.assign(u64(cells) * 2, 0);
    std::vector<u32> cursor(cells + 1, 0);
    for (const u32 c : cellOf)
    {
        ++cursor[c + 1];
    }
    for (u32 c = 0; c < cells; ++c)
    {
        layout.ranges[2 * c] = cursor[c];
        layout.ranges[2 * c + 1] = cursor[c + 1];
        cursor[c + 1] += cursor[c];
    }
    layout.order.resize(plants);
    for (u32 p = 0; p < plants; ++p)
    {
        layout.order[cursor[cellOf[p]]++] = p;
    }

    u32 first = 0;
    for (u32 band = 1; band < kForestBands; ++band)
    {
        layout.bandCell[band] = kBandCell[band];
        layout.bandSide[band] = SideOf(extent, kBandCell[band]);
        layout.bandFirst[band] = first;
        first += layout.bandSide[band] * layout.bandSide[band];
    }
    layout.cellPartitions.assign(first, 0);
    LayOutPartitions(forest, layout);
    AIR_CHECK(layout.partitions < 1u << 24, "a forest of {} partitions", layout.partitions);
    const std::vector<std::vector<double>> shares = LayerShares(forest);
    layout.mostParts = MostKept(forest, layout, extent, Parts);
    layout.layerParts = MostOfLayers(forest, shares, Parts);
    layout.mostFullDetail =
        u32(MostKept(forest, layout, extent, FullDetail) + MostOfLayers(forest, shares, FullDetail));
    layout.layerChunks = ForestNearChunks(forest);
    // A chunk has a partition for its plants at any level but the first.
    for (const ForestLayer& layer : forest.layers)
    {
        for (const u32 m : layer.models)
        {
            const ForestModel& model = forest.models[m];
            for (u32 k = 1; k < model.levelCount; ++k)
            {
                const u32 parts = forest.levels[model.firstLevel + k].partCount;
                AIR_CHECK(parts * gpu::kForestChunkPlants <= kForestMaxLevelParts,
                          "plant '{}' of a forest's layer has {} parts at its level {}: {} at most", model.name, parts,
                          k, kForestMaxLevelParts / gpu::kForestChunkPlants);
            }
        }
    }
    return layout;
}

} // namespace air::renderer
