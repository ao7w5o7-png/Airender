#include "air/renderer/ForestPlacement.h"

#include "air/core/TaskSystem.h"
#include "air/renderer/SceneFiles.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace air::renderer
{
namespace
{

// A stream of random numbers (splitmix64), one per class and cell.
struct Random
{
    u64 state = 0;
    u64 Next()
    {
        u64 z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float Uniform() { return float(Next() >> 40) * (1.0f / 16777216.0f); } // [0, 1), 24 bits
};

u64 StreamSeed(u32 seed, size_t category, u32 cell)
{
    Random r{u64(seed) * 0x2545f4914f6cdd1dull ^ (u64(category) << 56) ^ u64(cell)};
    return r.Next();
}

// How many plants a cell gets of those expected in it: the first number of its stream decides.
u32 PlantsIn(double expected, Random& random)
{
    return u32(std::floor(expected + double(random.Uniform())));
}

// The density a class's plants are spread by, at texel t.
u8 Density(const ForestMaps& maps, size_t category, size_t t)
{
    switch (PlantCategory(category))
    {
    case PlantCategory::Large: return maps.high[t];
    case PlantCategory::Medium: return std::max(maps.high[t], maps.medium[t]);
    default: return std::max({maps.high[t], maps.medium[t], maps.low[t]});
    }
}

// Whether ground of class `ground` holds a class's plants.
bool Holds(u8 ground, size_t category)
{
    const ForestGround g = ForestGround(ground);
    switch (PlantCategory(category))
    {
    case PlantCategory::Large: return g == ForestGround::High;
    case PlantCategory::Medium: return g == ForestGround::High || g == ForestGround::Medium;
    default: return g == ForestGround::High || g == ForestGround::Medium || g == ForestGround::Low;
    }
}

// The red channel (or green: channel 1) of an RGBA8 image, a byte a texel.
std::vector<u8> Channel(const TextureImage& image, u32 channel)
{
    std::vector<u8> out(image.texels.size());
    for (size_t i = 0; i < out.size(); ++i)
    {
        out[i] = u8((image.texels[i] >> (8u * channel)) & 0xFFu);
    }
    return out;
}

} // namespace

u32 ForestMaps::Texel(float x, float z) const
{
    const float scale = float(size) / terrainSize;
    const float col = std::floor((x + 0.5f * terrainSize) * scale);
    const float row = std::floor((z + 0.5f * terrainSize) * scale);
    const float top = float(size - 1);
    return u32(std::clamp(row, 0.0f, top)) * size + u32(std::clamp(col, 0.0f, top));
}

void ForestMaps::ClassGround(std::span<const u8> road, std::span<const u8> rock)
{
    ground.resize(size_t(size) * size);
    for (size_t t = 0; t < ground.size(); ++t)
    {
        ForestGround g = road[t] > 127   ? ForestGround::Road
                         : rock[t] > 127 ? ForestGround::Rock
                         : high[t] > 0   ? ForestGround::High
                         : medium[t] > 0 ? ForestGround::Medium
                         : low[t] > 0    ? ForestGround::Low
                                         : ForestGround::Bare;
        ground[t] = u8(g);
    }
}

std::optional<ForestMaps> ReadForestMaps(const ForestPack& pack, std::string* error)
{
    auto fail = [&](std::string message) -> std::optional<ForestMaps>
    {
        if (error)
        {
            *error = std::move(message);
        }
        return std::nullopt;
    };
    // The density maps of large plants, medium plants and ground cover, and the second mask (road, rock), at once.
    const char* keys[] = {"highVegetation", "mediumVegetation", "lowVegetation", "mask1"};
    std::array<TextureImage, 4> images; // (empty: it cannot be read)
    std::array<std::string, 4> problems;
    TaskSystem::Current().ParallelFor(4,
                                      [&](u32 i)
                                      {
                                          const auto file = pack.terrainMaps.find(keys[i]);
                                          if (file == pack.terrainMaps.end())
                                          {
                                              problems[i] = std::format("the configuration names no {} map", keys[i]);
                                              return;
                                          }
                                          if (std::optional<TextureImage> image =
                                                  LoadTextureImage(file->second, &problems[i]))
                                          {
                                              images[i] = std::move(*image);
                                          }
                                      });
    ForestMaps maps;
    maps.terrainSize = pack.terrainSize;
    for (size_t i = 0; i < images.size(); ++i)
    {
        if (images[i].texels.empty())
        {
            return fail(std::format("{}: {}", keys[i], problems[i]));
        }
        if (images[i].width != images[i].height || images[i].width != images[0].width)
        {
            return fail(std::format("{}: {} x {}, not a square of the other maps' size", keys[i], images[i].width,
                                    images[i].height));
        }
    }
    maps.size = images[0].width;
    maps.high = Channel(images[0], 0);
    maps.medium = Channel(images[1], 0);
    maps.low = Channel(images[2], 0);
    maps.ClassGround(Channel(images[3], 0), Channel(images[3], 1));
    return maps;
}

ForestPlacer::ForestPlacer(const ForestMaps& maps, std::array<std::vector<u32>, kPlantCategories> models,
                           std::function<float(float, float)> height, const ForestPlacementSettings& settings)
    : mSettings(settings), mModels(std::move(models)), mHeight(std::move(height))
{
    const u32 n = maps.size;
    if (n == 0)
    {
        return;
    }
    mMaps.size = n;
    mMaps.terrainSize = maps.terrainSize;
    mMaps.ground = maps.ground;
    const float texel = maps.terrainSize / float(n);
    const u32 cells = std::max(u32(std::ceil(maps.terrainSize / settings.cellSize)), 1u);
    mSide = cells;
    // Each texel row's cell row (the cell holding its centre), and each cell row's texel rows.
    std::vector<u32> rowCell(n);
    for (u32 r = 0; r < n; ++r)
    {
        rowCell[r] = std::min(u32(std::floor((float(r) + 0.5f) * texel / settings.cellSize)), cells - 1);
    }
    std::vector<u32> cellRowStart(cells + 1, n);
    for (u32 r = n; r-- > 0;)
    {
        cellRowStart[rowCell[r]] = r;
    }
    for (u32 c = cells; c-- > 0;)
    {
        cellRowStart[c] = std::min(cellRowStart[c], cellRowStart[c + 1]);
    }
    // Per cell and class: the sum of its map (density in 1/255) over the texels that hold the class, and how many do.
    struct CellSums
    {
        std::array<u64, kPlantCategories> weight{};
        std::array<u64, kPlantCategories> holds{};
    };
    std::vector<CellSums> sums(size_t(cells) * cells);
    TaskSystem::Current().ParallelFor(
        cells,
        [&](u32 cz)
        {
            for (u32 r = cellRowStart[cz]; r < cellRowStart[cz + 1]; ++r)
            {
                for (u32 col = 0; col < n; ++col)
                {
                    const u32 cx =
                        std::min(u32(std::floor((float(col) + 0.5f) * texel / settings.cellSize)), cells - 1);
                    CellSums& s = sums[size_t(cz) * cells + cx];
                    const size_t t = size_t(r) * n + col;
                    for (size_t k = 0; k < kPlantCategories; ++k)
                    {
                        const bool holds = Holds(maps.ground[t], k);
                        s.weight[k] += holds ? Density(maps, k, t) : 0u;
                        s.holds[k] += holds ? 1u : 0u;
                    }
                }
            }
        },
        1);
    for (size_t k = 0; k < kPlantCategories; ++k)
    {
        u64 weightSum = 0;
        u64 holdsSum = 0;
        for (const CellSums& s : sums)
        {
            weightSum += s.weight[k];
            holdsSum += s.holds[k];
        }
        if (mModels[k].empty() || weightSum == 0 || holdsSum == 0)
        {
            continue;
        }
        const double count =
            double(settings.plantsPerHectare[k]) * double(holdsSum) * double(texel) * double(texel) / 10000.0;
        mExpected[k].resize(sums.size());
        for (size_t cell = 0; cell < sums.size(); ++cell)
        {
            mExpected[k][cell] = count * double(sums[cell].weight[k]) / double(weightSum);
        }
    }
}

std::vector<float> ForestPlacer::Expected(PlantCategory category) const
{
    const std::vector<double>& expected = mExpected[size_t(category)];
    std::vector<float> cells(size_t(mSide) * mSide, 0.0f);
    std::transform(expected.begin(), expected.end(), cells.begin(), [](double count) { return float(count); });
    return cells;
}

u32 ForestPlacer::Place(PlantCategory category, u32 cellX, u32 cellZ, std::vector<ForestPlant>& plants) const
{
    const size_t k = size_t(category);
    if (mExpected[k].empty())
    {
        return 0;
    }
    const u32 cell = cellZ * mSide + cellX;
    Random random{StreamSeed(mSettings.seed, k, cell)};
    const u32 count = PlantsIn(mExpected[k][cell], random);
    const float half = 0.5f * mMaps.terrainSize;
    const float trunk = mSettings.trunkRadius[k];
    const float x0 = -half + float(cellX) * mSettings.cellSize;
    const float z0 = -half + float(cellZ) * mSettings.cellSize;
    const float x1 = std::min(x0 + mSettings.cellSize, half);
    const float z1 = std::min(z0 + mSettings.cellSize, half);
    for (u32 p = 0; p < count; ++p)
    {
        for (u32 attempt = 0; attempt < mSettings.attempts; ++attempt)
        {
            const float u = random.Uniform();
            const float v = random.Uniform();
            const float x = x0 + u * (x1 - x0);
            const float z = z0 + v * (z1 - z0);
            if (!Holds(mMaps.ground[mMaps.Texel(x, z)], k))
            {
                continue;
            }
            const float h = mHeight(x, z);
            const float dx = (mHeight(x + 0.5f, z) - h) * 2.0f;
            const float dz = (mHeight(x, z + 0.5f) - h) * 2.0f;
            if (dx * dx + dz * dz > mSettings.maxSlope * mSettings.maxSlope)
            {
                continue;
            }
            const u32 model = mModels[k][u32(random.Next() >> 32) % u32(mModels[k].size())];
            const float y = std::min(
                {h, mHeight(x - trunk, z), mHeight(x + trunk, z), mHeight(x, z - trunk), mHeight(x, z + trunk)});
            plants.push_back({x, y, z, model});
            break;
        }
    }
    return count;
}

u64 ForestPlacer::Total(PlantCategory category) const
{
    const size_t k = size_t(category);
    u64 total = 0;
    for (size_t cell = 0; cell < mExpected[k].size(); ++cell)
    {
        Random random{StreamSeed(mSettings.seed, k, u32(cell))};
        total += PlantsIn(mExpected[k][cell], random);
    }
    return total;
}

ForestPlacement PlaceForestPlants(const ForestPlacer& placer, std::span<const PlantCategory> categories)
{
    ForestPlacement out;
    const u32 side = placer.Side();
    for (size_t k = 0; k < kPlantCategories; ++k)
    {
        out.classStart[k] = u32(out.plants.size());
        if (std::find(categories.begin(), categories.end(), PlantCategory(k)) == categories.end())
        {
            continue;
        }
        // Each cell's plants, in parallel; then in cell order.
        std::vector<std::vector<ForestPlant>> byCell(size_t(side) * side);
        TaskSystem::Current().ParallelFor(
            u32(byCell.size()),
            [&](u32 cell) { placer.Place(PlantCategory(k), cell % side, cell / side, byCell[cell]); }, 16);
        for (const std::vector<ForestPlant>& plants : byCell)
        {
            out.plants.insert(out.plants.end(), plants.begin(), plants.end());
        }
    }
    out.classStart[kPlantCategories] = u32(out.plants.size());
    return out;
}

} // namespace air::renderer
