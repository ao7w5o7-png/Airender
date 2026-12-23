#pragma once

// The description of a forest (docs/architecture.md §8.42): plants of a few models, which SceneDesc::forest holds and
// ForestScene draws.

#include "air/renderer/Camera.h"
#include "air/renderer/Wind.h"
#include "air/renderer/shader/ForestShared.h"

#include <array>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace air::renderer
{

// A forest (docs/architecture.md §8.42): many plants of a few models, a model's levels of detail each drawn over a
// range of distances, a level's parts meshes of the scene resting in the plant. Every frame the GPU chooses each
// plant's level for the camera and keeps its parts' TLAS instances in a partitioned TLAS (ForestScene: InstanceID
// kInstancePlant | the instance's slot, ForestShared.h), their InstanceData made from the forest's tables; a device
// without one draws the levels chosen for the scene's camera (ChooseForestLevel). A plant turns about +y and scales by
// a hash of where it stands (gpu::PlantSeed). Plants stand where they grow, and the render origin with them; the wind
// (SceneDesc::dynamics.wind) moves the parts of the levels that move: a part moves with a bone of its model and every
// bone above it that moves at its level (ForestPartPose; on the GPU only, where it keeps the TLAS).
struct ForestPart
{
    u32 mesh = 0;
    u32 material = 0;
    float rest[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}; // where it rests in its plant, row-major
    u32 bone = ~0u; // the bone of its model it moves with (ForestModel::firstBone + it), ~0u: it rests
};

struct ForestLevel
{
    u32 firstPart = 0; // Forest::parts
    u32 partCount = 0;
    float distance = 0.0f; // drawn from this far (metres, for a plant of scale 1) to the next level's distance
    bool bounds = false;   // the plant's bounds cards (PlantLodLevel::bounds), the farthest
    // The bones that move at it (its parts' and those above them): per bone of its model,
    // Forest::boneParents[firstParent
    // + bone] is the nearest bone above it that moves (its motion group's root above it), ~0u none; firstParent ~0u:
    // every bone moves (the model itself).
    u32 firstParent = ~0u;
};

// A bone of a forest's model (PlantBone, PlantBoneMotion), at rest in its plant.
struct ForestBone
{
    u32 parent = ~0u;          // the bone of its model above it, ~0u: a root
    float3 joint{};            // where it turns
    float3 direction{0, 1, 0}; // towards its end, unit
    float maxAngle = 0.0f;     // radians: how far the strongest wind turns it relative to its parent
    float frequency = 0.0f;    // its sway's, Hz
    u32 limb = ~0u;            // the bone of its model whose phases its sway takes (its limb's first), ~0u: its own
};

struct ForestModel
{
    std::string name;
    u32 firstLevel = 0; // Forest::levels, the finest first: the model itself
    u32 levelCount = 0;
    // Its plants are drawn within this distance of the camera, over its last fifth fewer and fewer (gpu::PlantRadius).
    float radius = std::numeric_limits<float>::infinity();
    float height = 0.0f; // its bounds' (metres, scale 1): a plant's distance is its centre's, half of it above its foot
    float reach = 0.0f;  // its bounds' farthest from its trunk's axis (metres, scale 1; 0: within its height)
    u32 firstBone = 0;   // Forest::bones
    u32 boneCount = 0;
};

struct ForestPlant
{
    float x = 0.0f; // the ground under its trunk, scene metres
    float y = 0.0f;
    float z = 0.0f;
    u32 model = 0; // Forest::models
};

struct ForestInstance
{
    u32 plant = 0; // Forest::plants
    u32 part = 0;  // Forest::parts
};

// Plants of small models, drawn near the camera alone, of which a forest has too many to keep them all (a square
// kilometre of undergrowth is millions): made a cell of the ground at a time as the camera comes near, and forgotten as
// it leaves (ForestScene; ForestNear.h). The cells are squares from the corner (x, z) on, `side` along each side.
struct ForestLayer
{
    std::vector<u32> models; // what its plants are of (Forest::models, of finite radii: its cells reach as far)
    float x = 0.0f;          // scene metres
    float z = 0.0f;
    float cellSize = 0.0f;
    u32 side = 0;
    std::vector<float> cellPlants; // per cell, row by row: about how many plants it holds (what there is room for)
    // Appends the plants of cell (cellX, cellZ), always the same ones. Any thread, several at once.
    std::function<void(u32 cellX, u32 cellZ, std::vector<ForestPlant>& plants)> place;
};

struct Forest
{
    std::vector<ForestModel> models;
    std::vector<ForestLevel> levels;
    std::vector<ForestPart> parts;
    std::vector<ForestPlant> plants;
    // The plants made as the camera moves; of `plants` the last `layerPlants` are theirs, those the scene's camera
    // draws (what draws the forest for that camera alone needs no layers).
    std::vector<ForestLayer> layers;
    u32 layerPlants = 0;
    std::vector<ForestBone> bones;
    std::vector<u32> boneParents; // ForestLevel::firstParent (bones of the level's model)
    // The model itself (its first level, every twig an instance) only within this distance (metres): beyond, the next
    // level, whatever its own distance says.
    float fullDetail = 15.0f;
};

// The level a plant draws for a camera at `eye` (the scene's coordinates): its model's last level whose distance
// (times the plant's scale) its centre lies beyond, the next one past Forest::fullDetail, none (kForestNoLevel)
// beyond its radius (gpu::PlantRadius of its model's). As an index of Forest::levels. The GPU chooses the same
// (ForestSelect.hlsl).
inline constexpr u32 kForestNoLevel = ~0u;
// A level's parts at most: the instances of a plant at full detail share a TLAS partition, which holds as many.
inline constexpr u32 kForestMaxLevelParts = 8192;
u32 ChooseForestLevel(const Forest& forest, const ForestPlant& plant, float3 eye);
// Every plant's parts at its level for a camera at `eye`, plant by plant.
std::vector<ForestInstance> ChooseForestInstances(const Forest& forest, float3 eye);

// A forest's instances on the GPU (ForestScene) in a frame, as read back a few frames later.
struct ForestStats
{
    u32 plants = 0;
    u32 capacity = 0;   // the TLAS instances (slots) its parts may take
    u32 live = 0;       // slots holding a part
    u32 fullDetail = 0; // plants at their first level (a partition each)
    u32 requests = 0;   // plants whose level changed
    u32 failed = 0;     // of those, the ones that found no room and keep their level (slots, operations, partitions)
    u32 overflow = 0;   // plants that would have changed, beyond the requests a frame takes (they wait a frame)
    u32 writes = 0;     // TLAS instances written
    u32 posed = 0;      // instances the wind moves or moved the frame before (beyond the frame's room they rest)
    u32 cells = 0;      // cells whose plants were chosen again (ForestScene.h)
    u32 nearPlants = 0; // plants of the forest's layers about the camera (Forest::layers), drawn or about to be
    // Of their chunks (ForestNear.h) those that came or went in the frame the CPU records, and the cells within their
    // reach of the camera that found none.
    u32 nearChunks = 0;
    u32 nearWaiting = 0;
    u64 frame = 0; // the frame they describe
};

// A plant's transform (row-major object-to-world, the scene's coordinates): its turn about +y and its scale, hashed
// from where it stands (gpu::PlantSeed, PlantYaw, PlantScale), at its place.
void ForestPlantTransform(const ForestPlant& plant, float out[3][4]);

// How the wind has moved a part of a plant, in its plant (the pose its rest transform takes first; identity for a part
// that rests, or whose plant is out of the view, gpu::PlantWindReaches): its bone's turn under every moving bone's
// above it (gpu::PlantBonePose), for the wind of `wind` at its time or (previous) the time before. The GPU evaluates
// the same (PlantInstances.hlsli, ForestScene).
gpu::PlantPose ForestPartPose(const Forest& forest, const ForestPlant& plant, u32 part, const gpu::PlantWindFrame& wind,
                              bool previous);
// A part's gpu::PlantPartData::sphere: its model's bounds at scale 1 as a sphere about a point above the foot (in
// centimetres, rounded out), its sway's reach included.
u32 ForestPlantSphere(const ForestModel& model);
// The planes of the view in which the wind moves a forest's plants (gpu::PlantWindFrame::view): the camera's (its
// aspect: width over height) widened by `margin` radians on every side, so that plants begin to move before they come
// into view, in the scene's coordinates (the camera's position plus `offset`, the render origin's).
std::array<hlsl::float4, 4> MakePlantWindView(const Camera& camera, float aspect, float3 offset, float margin);
// The wind of a frame as the plants feel it (gpu::PlantWindFrame): `wind` once `clock` has carried it `time` seconds,
// in `view` (none: everywhere), the frame before as `previous` held it (its own fields become this one's previous ones;
// none: as this frame).
gpu::PlantWindFrame MakePlantWindFrame(const Wind& wind, const WindClock& clock, double time,
                                       const gpu::PlantWindFrame* previous,
                                       const std::array<hlsl::float4, 4>* view = nullptr);

} // namespace air::renderer
