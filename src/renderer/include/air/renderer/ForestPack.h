#pragma once

// The forest content pack (docs/architecture.md §8.42; python3 tools/air.py fetch-scenes forest_pack, into the scene
// assets' forest_pack folder, never committed): NVIDIA's MIT-licensed scene of a 5 x 5 km mountain valley, its plant
// models (PlantModel.h) in species folders under biome/, its terrain's maps and materials under terrain/, props under
// scatter/, and a configuration (a JSON file) of the view, the time of day, the wind and the terrain's maps.
//
// This file reads the configuration and the plant library and turns plant models into a scene's meshes, materials and
// instances at full detail: every template a mesh, every bone's branches a mesh, every twig an instance.

#include "air/core/Json.h"
#include "air/renderer/PlantLod.h"
#include "air/renderer/PlantModel.h"
#include "air/renderer/SceneDesc.h"

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace air::renderer
{

class Terrain;

// SceneAssetsDirectory()/forest_pack.
std::filesystem::path ForestPackDirectory();

// The plants' size classes, as the pack's plant_categorization.json assigns its models.
enum class PlantCategory : u32
{
    GroundCover,
    Small,
    Medium,
    Large,
    Count,
};
const char* ToString(PlantCategory category);

struct ForestPackPlant
{
    std::filesystem::path file; // the model's XML, absolute
    std::string species;        // its folder under biome/ ("Pine_A")
    PlantCategory category = PlantCategory::Large;
};

// How a pack's leaves and needles (its plants' two-sided materials) are shaded: the share of their specular reflection
// they keep (Material::specular; the configuration's rendering.leafSpecularity) and of the sun's light they let
// through from behind (Material::translucency; rendering.leafSubsurfaceStrength).
struct PlantLeafLook
{
    float specular = 1.0f;
    float translucency = 0.5f;
};

struct ForestPack
{
    std::filesystem::path folder;
    json::Value config; // the configuration file as it is
    std::vector<ForestPackPlant> plants;
    // From the configuration: the view (eye, target in the pack's frame: y up, metres), the time of day (hours),
    // the day of the year, the cloud cover, its clouds' base and thickness (metres), the strength of its distance haze
    // (rendering.clouds.atmosphericHaze: how far its viewer blends surfaces towards its haze, 0 - 1) and the wind
    // (m/s), the terrain's size (metres a side) and its maps.
    float3 eye{0.0f, 0.0f, 0.0f};
    float3 target{0.0f, 0.0f, -1.0f};
    float verticalFovDegrees = 60.0f;
    float timeOfDay = 12.0f;
    float dayOfYear = 180.0f;
    float cloudCover = 0.0f;
    float cloudBase = 1800.0f;
    float cloudThickness = 500.0f;
    float haze = 0.4f;
    float windStrength = 0.0f;
    float scatterRadius = 600.0f; // metres: the scatter's props lie no further from the camera
    float terrainSize = 5000.0f;
    std::map<std::string, std::filesystem::path> terrainMaps; // "albedo", "height", "normal", "highVegetation", ...
    // Plants per hectare of the ground that can hold them, per size class (PlantCategory's order): the viewer's
    // defaults, which the configuration's maxPlantsPerHectare{GroundCover,Small,Medium,Large} override.
    std::array<float, size_t(PlantCategory::Count)> plantsPerHectare = {20000.0f, 3000.0f, 1000.0f, 500.0f};
    PlantLeafLook leaves;
};

// Reads the pack's configuration (its first .json-like file ending in .nvforest) and plant categorization. nullopt
// with `error` when the pack is not there (fetch it) or its files are malformed.
std::optional<ForestPack> OpenForestPack(const std::filesystem::path& folder, std::string* error = nullptr);

// A plant model's full detail as a scene's meshes and materials (no instances): a mesh per template and per bone's
// branches of one material, the materials' textures read from the model's folder (texture sets shared by file names
// through `textures`, which maps a key of the files to the set). `maxTextureSize` bounds every texture's side. Its
// materials follow a card material (cardMaterial), which its levels of detail's cards are drawn with
// (AddPlantLodMeshes): a card's records name one of the plant's materials, which follow it in their order. Without
// `fullDetail` only the materials: for a plant drawn by its levels of detail alone. Its leaves look as `leaves` says.
struct PlantMeshes
{
    struct Part
    {
        u32 mesh = 0;
        u32 material = 0;
        u32 bone = 0;
    };
    std::vector<Part> templates; // per template of the model
    std::vector<Part> branches;  // per bone and material with branches
    std::vector<u32> materials;  // per material of the model: the scene's, cardMaterial + 1 + its index
    u32 cardMaterial = 0;
    u64 triangles = 0; // of the meshes made (templates once)
};
using PlantTextureCache = std::map<std::string, u32>;
bool AddPlantMeshes(SceneDesc& scene, const PlantModel& model, const std::filesystem::path& folder,
                    PlantTextureCache& textures, u32 maxTextureSize, PlantMeshes& meshes, std::string* error = nullptr,
                    bool fullDetail = true, const PlantLeafLook& leaves = {});

// Where a twig rests in its plant (row-major object-to-plant): its template turned, scaled and placed.
void PlantTwigTransform(const PlantTwig& twig, float out[3][4]);

// The plant at full detail, still: an instance per bone's branches and per twig, placed by `transform` (row-major
// object-to-world). Returns how many instances it added.
u32 AddPlantInstances(SceneDesc& scene, const PlantModel& model, const PlantMeshes& meshes,
                      const float transform[3][4]);

// A plant's levels of detail (PlantLod.h) as a scene's meshes: their cards' table in SceneDesc::plantCards, named by
// the plant's card material (PlantMeshes::cardMaterial), and a mesh per part of every level (of those `levels` holds,
// if given: per level, whether to make it; the others' part lists stay empty). Levels from `firstRigid` on are drawn at
// rest, as one body, a mesh per material (its parts' geometry merged; group 0); those before it a mesh per motion group
// and material, which moves as its group's root bone.
struct PlantLodMeshes
{
    struct Part
    {
        u32 mesh = 0;
        u32 material = 0; // the scene's
        u32 group = 0;    // in its level's PlantLodLevel::groupRoots
    };
    std::vector<std::vector<Part>> levels; // as PlantLods::levels
    u64 triangles = 0;                     // of the meshes made
};
PlantLodMeshes AddPlantLodMeshes(SceneDesc& scene, const PlantLods& lods, const PlantMeshes& meshes,
                                 const std::vector<bool>* levels = nullptr, u32 firstRigid = ~0u);

// Level `level` of a plant's levels of detail, still, placed by `transform`. Returns how many instances it added.
u32 AddPlantLodInstances(SceneDesc& scene, const PlantLodMeshes& meshes, u32 level, const float transform[3][4]);

struct ForestMaps;

// The pack's terrain: its height map (8192 x 8192 samples over terrainSize metres a side, centred on the origin, x
// along its columns and z down its rows; fetch-scenes converts it to terrain/maps/height.r32 and height.json) on a
// heightfield of a metre's spacing and 8192 m a side about the same centre, interpolated, mirrored beyond the map's
// edges. With the placement's maps (ReadForestMaps), the pack's terrain materials as its layers and a cover from the
// maps (docs/architecture.md §8.42, "Terrain stamps"): its low vegetation where the ground holds it, the stands of
// trees' floor, rock and road where its masks say, as the reference's terrain draws them; without, or where its
// materials cannot be read, the default layers.
std::shared_ptr<const Terrain> MakeForestPackTerrain(const ForestPack& pack, const ForestMaps* placement,
                                                     std::string* error = nullptr);

} // namespace air::renderer
