#pragma once

// The forest pack's scatter (docs/architecture.md §8.42, "Scatter"): small things strewn over the ground (stones,
// pebbles, boulders on cliffs, dead wood and bark, tufts and patches of grass, ferns, nettles, brambles, sprouts), as
// its manifest (scatter/scatter_manifest.json) lists them: per class of ground the models that lie on it, each with a
// weight. They become models of the scene's forest (renderer::Forest) drawn as they are, with no wind: a prop is a
// plant of one level, its parts the meshes of its file merged per material.
//
// Where they lie, as the pack's viewer has it: a grid of candidate places (`cell` metres a side, each at a random point
// of its cell) holds a prop at each place with probability `spawn`, so that the ground holds `spawn / cell^2` props a
// square metre (0.75 at 0.5 m: 3) times its class's density factor; the prop at a place is drawn from its class's list
// by weight. A foliage prop stays where a noise field of patches (`foliagePatch` metres) is over a share of its range,
// the others where another one (`propPatch`) is, so that both gather in clumps with ground between. On slopes (the
// ground's normal over 2 m) the props thin out (to 0.15 of them from 1 - n.y = 0.45 / 2.2 on), none where 1 - n.y is
// over `maxSlope` (57 degrees), but a cliff's boulders (the manifest's `cliff`) lie only there, from `cliffSlope` (55
// degrees) on, sunk into the face by `cliffBite` of their bounding sphere's radius. Others sit on the lowest of the
// ground at their place and the mean of the ground around it, sunk a little more with their footprint (3 cm and 3% of
// their reach from their axis, at most 35 cm or 16% of their bounding sphere's radius). A prop's turn about +y and its
// scale come from where it lies, as a plant's (gpu::PlantSeed).
//
// Millions of them lie on a square kilometre: they are layers of the forest (Forest::layers), made about the camera as
// it moves. A prop is drawn within its reach: its model's radius (how far it spans `pixels` pixels;
// ForestScatterRadius) times its class of ground's factor (the vegetation hides small things), times a scale that
// keeps them to a budget.
//
// Deterministic: every place's numbers come from a hash of the seed and the place, the arithmetic plain float and
// integer operations (square roots alone besides them, which IEEE 754 rounds exactly), so that every platform places
// the same props, and any part of the ground can be made alone.

#include "air/core/Types.h"
#include "air/renderer/Forest.h"
#include "air/renderer/ForestPack.h"
#include "air/renderer/ForestPlacement.h"
#include "air/renderer/SceneDesc.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

inline constexpr size_t kForestGroundClasses = size_t(ForestGround::Road) + 1;

// A model of the scatter: its file, whether it is foliage (cut out blades and leaves: the manifest's `foliage`) or a
// cliff's boulder (`cliff`), and the scale it is drawn at (`scale`).
struct ForestScatterModel
{
    std::filesystem::path file;
    bool foliage = false;
    bool cliff = false;
    float scale = 1.0f;
};

struct ForestScatterChoice
{
    u32 model = 0; // ForestScatter::models
    float weight = 0.0f;
};

struct ForestScatter
{
    std::vector<ForestScatterModel> models; // each (file, scale) once
    // Per class of ground (ForestGround's order: bare ground takes the manifest's `ground`, low, medium and high
    // vegetation its `lowVegetation`, `mediumVegetation` and `highVegetation`, rock its `rock`, road its `road`): what
    // lies on it, and its density's factor (`densityMultiplier`).
    std::array<std::vector<ForestScatterChoice>, kForestGroundClasses> classes;
    std::array<float, kForestGroundClasses> density{};
};

// Reads the pack's scatter manifest (its `default` variants; the folder the configuration's `scatter` names). nullopt
// with `error` when the pack has none or it is malformed.
std::optional<ForestScatter> ReadForestScatter(const ForestPack& pack, std::string* error = nullptr);

// A scatter model as made (AddForestScatterModels), its scale baked in: how far from the camera it is drawn (0: not
// made), how far it reaches from its axis and its bounding sphere's radius, metres.
struct ForestScatterExtent
{
    float radius = 0.0f;
    float reach = 0.0f;
    float bound = 0.0f;
};

struct ForestScatterSettings
{
    float cell = 0.5f;
    float spawn = 0.75f;
    float foliagePatch = 12.0f; // metres: the size of the foliage's clumps
    float propPatch = 30.0f;    // and of the other props'
    float patchShare = 0.6f;    // the share of the ground the patches cover
    float maxSlope = 0.45f;     // 1 - n.y
    float cliffSlope = 0.42f;   // 1 - n.y
    float cliffBite = 0.35f;
    u32 seed = 1337;
};

// How far from the camera a prop of `size` metres (its bounds' largest side, drawn at scale 1) is drawn: while it spans
// `pixels` pixels of a view whose rows are `pixelAngle` radians apart, at least 12 metres (or `limit`), at most
// `limit`.
float ForestScatterRadius(float size, float pixels, float pixelAngle, float limit);

// What a prop of a scatter model becomes (ForestPlant::model), per class of the ground it lies on; none of it is made
// where that is kNoScatterTarget.
inline constexpr u32 kNoScatterTarget = ~0u;
using ForestScatterTargets = std::array<u32, kForestGroundClasses>;

// The scatter over a terrain, any part of it on demand.
class ForestScatterPlacer
{
public:
    // `extents`: per scatter model, as made; `height`: the ground's height at scene point (x, z), from any thread.
    ForestScatterPlacer(const ForestMaps& maps, const ForestScatter& scatter, std::vector<ForestScatterExtent> extents,
                        std::function<float(float, float)> height, const ForestScatterSettings& settings);

    // The props at the grid's places (x, z), x0 <= x < x1 and z0 <= z < z1 (place (x, z) lies in the square of `cell`
    // metres from (x, z) * cell on), appended; y: the height its model's frame stands at (on the ground, less its
    // bite). `targets`: per scatter model. Any thread.
    void Place(i32 x0, i32 z0, i32 x1, i32 z1, std::span<const ForestScatterTargets> targets,
               std::vector<ForestPlant>& props) const;
    // About how many props of `targets` those places hold (by their ground's classes, slopes aside).
    float Expected(i32 x0, i32 z0, i32 x1, i32 z1, std::span<const ForestScatterTargets> targets) const;

    // Whether props of the scatter model lie on a class of ground.
    bool Lists(size_t ground, u32 model) const
    {
        return std::any_of(mChoices[ground].begin(), mChoices[ground].end(),
                           [&](const Choice& c) { return c.model == model; });
    }
    const ForestScatterSettings& Settings() const { return mSettings; }
    float TerrainSize() const { return mMaps.terrainSize; }

private:
    struct Choice
    {
        u32 model = 0;
        float upTo = 0.0f; // the weights up to and with its own
    };

    ForestScatterSettings mSettings;
    ForestMaps mMaps; // the ground's classes alone
    std::vector<ForestScatterModel> mModels;
    std::vector<ForestScatterExtent> mExtents;
    std::function<float(float, float)> mHeight;
    std::array<std::vector<Choice>, kForestGroundClasses> mChoices;
    std::array<float, kForestGroundClasses> mDensity{};
};

// How the scatter's models are made and drawn: each while it spans `pixels` pixels of a view whose rows are
// `pixelAngle` radians apart, never beyond `limit` metres (ForestScatterRadius); its meshes simplified while that moves
// them by at most `error` metres (0: as they are); every texture's side at most `maxTextureSize`; foliage materials
// (cut out) look as `leaves` says.
struct ForestScatterDrawing
{
    float pixels = 3.0f;
    float pixelAngle = 1.0472f / 1080.0f;
    float limit = 600.0f;
    float error = 0.0005f;
    u32 maxTextureSize = 1024;
    PlantLeafLook leaves;
};

// The scatter's models in a scene's forest: each file read once (in parallel), its meshes merged per material into
// meshes of the model's frame (y up, metres, scaled by its scale), resting on the ground with 15% of its height below
// it, its textures shared with the other models' where they are the same. Appends to `forest` a model per scatter
// model it could read, drawn rigid at one level from any distance within its radius of the camera (its first level, a
// plant's full detail, the same parts, never drawn), and returns per scatter model its forest model (~0u: none) and
// extent.
struct ForestScatterModels
{
    std::vector<u32> forestModel;             // per scatter model
    std::vector<ForestScatterExtent> extents; // per scatter model
    u64 triangles = 0;                        // of the meshes made
    u64 trianglesRead = 0;                    // of the files' meshes, before simplifying
};
ForestScatterModels AddForestScatterModels(SceneDesc& scene, Forest& forest, const ForestScatter& scatter,
                                           const ForestScatterDrawing& drawing);

// The scatter as layers of the forest (Forest::layers): a prop is drawn within its reach, its model's radius times its
// class of ground's factor times `scale`. Appends to the forest's models those of each reach (of the same levels as
// AddForestScatterModels').
struct ForestScatterReach
{
    // Per class of ground, ForestGround's order: the vegetation hides small things, the large plants' the most.
    std::array<float, kForestGroundClasses> classes = {1.0f, 0.7f, 0.7f, 0.6f, 1.0f, 1.0f};
    float scale = 1.0f;
};
void AddForestScatterLayers(Forest& forest, const std::shared_ptr<const ForestScatterPlacer>& placer,
                            const ForestScatterModels& made, const ForestScatterReach& reach);

} // namespace air::renderer
