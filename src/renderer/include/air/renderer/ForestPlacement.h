#pragma once

// Where the forest pack's plants stand (docs/architecture.md §8.42), by the rules of the pack's own viewer. Its
// terrain's maps class the ground: road and rock where the second mask says so (RgbMask02's red and green over half),
// rock also where the ground is steeper than 60 degrees; elsewhere the level of the vegetation, from the density maps
// in the order of the plants' sizes: high where the large plants' map is above zero, else medium where the medium
// plants' map is, else low where the ground cover's is, else bare. Large plants grow on high vegetation, medium ones on
// high or medium, small ones and ground cover on any. A size class has as many plants as its density per hectare gives
// over the ground that can hold it, spread over the terrain's cells (30 m a side) by its map (the large plants' alone,
// the medium plants' the larger of the large and the medium map, the others' the largest of the three) over that
// ground: a cell holds the class's plants in the share its sum has of the whole terrain's (the pack's viewer spreads
// them by the map alone, and loses those of cells little of which holds them). A plant stands at a uniform point of its
// cell where the ground holds its class (up to 20 tries, else nowhere), on the lowest ground under its trunk, a model
// of its class picked uniformly. Its turn about +y and its scale come from where it stands (gpu::PlantSeed).
//
// Deterministic: a cell's plants come from a random stream of its own (the seed, the class and the cell), so that any
// cell can be made alone, whenever a camera comes near (Forest::layers), the arithmetic plain float and integer
// operations.

#include "air/core/Types.h"
#include "air/renderer/Forest.h"
#include "air/renderer/ForestPack.h"

#include <array>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

inline constexpr size_t kPlantCategories = size_t(PlantCategory::Count);
inline constexpr std::array<PlantCategory, kPlantCategories> kAllPlantCategories = {
    PlantCategory::GroundCover, PlantCategory::Small, PlantCategory::Medium, PlantCategory::Large};

// The ground's classes (ForestMaps::ground).
enum class ForestGround : u8
{
    Bare,
    Low,
    Medium,
    High,
    Rock,
    Road,
};

// The pack's maps that place plants, square and of one size, centred on the scene's origin (row 0 at -terrainSize / 2
// in z, column 0 at -terrainSize / 2 in x), 8 bits a texel as the pack's viewer reads them (a 16-bit map's high byte).
struct ForestMaps
{
    u32 size = 0;                // texels a side
    float terrainSize = 5000.0f; // metres a side
    std::vector<u8> high;        // the density maps of large plants, medium plants and ground cover
    std::vector<u8> medium;
    std::vector<u8> low;
    std::vector<u8> ground; // ForestGround per texel, without the slope's rock

    // The texel holding scene point (x, z), clamped to the maps.
    u32 Texel(float x, float z) const;
    // Classes every texel's ground from the density maps and the masks (both 0 - 255 a texel; size * size each).
    void ClassGround(std::span<const u8> road, std::span<const u8> rock);
};

// Reads the pack's density maps and its second mask (terrain/maps, through the configuration's names).
std::optional<ForestMaps> ReadForestMaps(const ForestPack& pack, std::string* error = nullptr);

struct ForestPlacementSettings
{
    float cellSize = 30.0f;
    u32 attempts = 20;
    u32 seed = 1337;
    float maxSlope = 1.7320508f; // the tangent of 60 degrees: steeper ground is rock
    // Plants per hectare of the ground that can hold them, per class (PlantCategory's order).
    std::array<float, kPlantCategories> plantsPerHectare = {20000.0f, 3000.0f, 1000.0f, 500.0f};
    // A plant's trunk is this wide (metres; its ground is the lowest under it), per class.
    std::array<float, kPlantCategories> trunkRadius = {0.05f, 0.1f, 0.2f, 0.3f};
};

// What each cell of the terrain takes of a class's plants, worked out once, and the plants of any cell on demand.
class ForestPlacer
{
public:
    // `models`: per class, the models its plants pick from (what ForestPlant::model takes; none: the class has no
    // plants); `height`: the ground's height at scene point (x, z), from any thread. Runs on TaskSystem::Current().
    ForestPlacer(const ForestMaps& maps, std::array<std::vector<u32>, kPlantCategories> models,
                 std::function<float(float, float)> height, const ForestPlacementSettings& settings);

    u32 Side() const { return mSide; } // cells along each side, from the terrain's corner on
    float CellSize() const { return mSettings.cellSize; }
    // The plants the class gives cell (cellX, cellZ), appended, those that found ground to stand on; returns how many
    // it gives it in all. Any thread.
    u32 Place(PlantCategory category, u32 cellX, u32 cellZ, std::vector<ForestPlant>& plants) const;
    std::vector<float> Expected(PlantCategory category) const; // per cell, row by row: how many on average
    u64 Total(PlantCategory category) const;                   // that all of them are given

private:
    ForestPlacementSettings mSettings;
    ForestMaps mMaps; // the ground's classes alone
    std::array<std::vector<u32>, kPlantCategories> mModels;
    std::function<float(float, float)> mHeight;
    u32 mSide = 0;
    std::array<std::vector<double>, kPlantCategories> mExpected; // per cell; empty: the class has no plants
};

// Every plant of some classes, over the whole terrain.
struct ForestPlacement
{
    std::vector<ForestPlant>
        plants; // by class (PlantCategory's order), each class's by cell; model: the class's list's
    std::array<u32, kPlantCategories + 1> classStart{};
};

ForestPlacement PlaceForestPlants(const ForestPlacer& placer,
                                  std::span<const PlantCategory> categories = kAllPlantCategories);

} // namespace air::renderer
