// The forest pack's scenes (docs/architecture.md §8.42; python3 tools/air.py fetch-scenes forest_pack):
//   woods          the pack's valley from its configured view: its terrain (MakeForestPackTerrain) under the sun of
//                  its time of day, its plants placed by its maps (ForestPlacement.h) as a forest (Scene.h) at the
//                  levels of detail the view takes (AddPackForest); woods_full with every plant within 60 m at
//                  full detail, to compare; woods_bare without them; woods_vista from a slope across the valley to
//                  the southern ridge
//   woods_gallery  a plant model of each of the pack's seven species at full detail in a row on a meadow under the
//                  morning sun: their branches by bone and their twigs as instances of the templates (ForestPack.h)
//   woods_lods     a tree of the pack at each of its levels of detail (PlantLod.h) at the distance it is drawn from,
//                  beside the full tree at half the first one's, seen at 60 degrees on 1440 rows, as the levels' errors
//                  are measured; woods_lods_full has the full tree everywhere, to compare

#include "air/core/Log.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/ForestNear.h"
#include "air/renderer/ForestPack.h"
#include "air/renderer/ForestPlacement.h"
#include "air/renderer/ForestScatter.h"
#include "air/renderer/PlantLod.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/detail/SceneBuilders.h"
#include "air/renderer/shader/ForestShared.h"

#include "BuiltinScenes.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <set>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;
namespace
{

Mesh MakeGroundPlane(float half)
{
    Mesh mesh;
    mesh.name = "GalleryGround";
    const float3 up{0.0f, 1.0f, 0.0f};
    const float tiles = half / 2.0f;
    mesh.vertices = {{{-half, 0.0f, -half}, 0.0f, up, 0.0f},
                     {{half, 0.0f, -half}, tiles, up, 0.0f},
                     {{half, 0.0f, half}, tiles, up, tiles},
                     {{-half, 0.0f, half}, 0.0f, up, tiles}};
    mesh.indices = {0, 2, 1, 0, 3, 2};
    return mesh;
}

SceneDesc MakeGallery(const char* name)
{
    SceneDesc scene;
    scene.name = name;
    const u32 meadow = AddMaterial(scene, {.name = "Meadow", .baseColor = {0.09f, 0.11f, 0.05f}, .roughness = 0.9f});
    AddInstance(scene, "GalleryGround", AddMesh(scene, MakeGroundPlane(400.0f)), meadow);
    scene.sky = {.physical = true, .sunElevation = 32.0f, .sunAzimuth = -40.0f};
    scene.camera.ev100 = 14.0f;
    LookAt(scene.camera, {0.0f, 8.0f, 40.0f}, {0.0f, 8.0f, 0.0f});
    scene.camera.verticalFov = 0.9f;

    std::string problem;
    const std::optional<ForestPack> pack = OpenForestPack(ForestPackDirectory(), &problem);
    if (!pack)
    {
        AIR_LOG(Warning, "Scene", "{}: no plants, only the meadow: {}", name, problem);
        return scene;
    }
    std::vector<const ForestPackPlant*> chosen;
    std::set<std::string> species;
    for (const ForestPackPlant& plant : pack->plants)
    {
        if (species.insert(plant.species).second)
        {
            chosen.push_back(&plant);
        }
    }
    // The models are read in parallel (a large one's XML is some 100 MB), then added in order.
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::optional<PlantModel>> models(chosen.size());
    std::vector<std::string> errors(chosen.size());
    TaskSystem& tasks = TaskSystem::Current();
    tasks.ParallelFor(u32(chosen.size()), [&](u32 i) { models[i] = LoadPlantModel(chosen[i]->file, &errors[i]); });
    PlantTextureCache textures;
    float x = 0.0f;
    std::vector<std::pair<float, float>> extents; // per model, its row position's left and right
    u64 triangles = 0;
    u32 instances = 0;
    for (size_t i = 0; i < chosen.size(); ++i)
    {
        const std::optional<PlantModel>& read = models[i];
        if (!read)
        {
            AIR_LOG(Warning, "Scene", "{}: {}", name, errors[i]);
            continue;
        }
        const PlantModel& model = *read;
        PlantMeshes meshes;
        if (!AddPlantMeshes(scene, model, chosen[i]->file.parent_path(), textures, 2048, meshes, &problem, true,
                            pack->leaves))
        {
            AIR_LOG(Warning, "Scene", "{}: {}", name, problem);
            continue;
        }
        const float width = std::max(model.boundsMax.x - model.boundsMin.x, 1.0f);
        const float center = x + 0.5f * width + 1.5f;
        x += width + 3.0f;
        const float midX = 0.5f * (model.boundsMin.x + model.boundsMax.x);
        const float midZ = 0.5f * (model.boundsMin.z + model.boundsMax.z);
        const float transform[3][4] = {{1, 0, 0, center - midX}, {0, 1, 0, 0}, {0, 0, 1, -midZ}};
        instances += AddPlantInstances(scene, model, meshes, transform);
        triangles += meshes.triangles;
        AIR_LOG(Info, "Scene", "{}: {} ({}, {} bones, {} twigs, {:.1f} m tall)", name, model.name,
                ToString(chosen[i]->category), model.bones.size(), model.twigs.size(),
                model.boundsMax.y - model.boundsMin.y);
    }
    // Centre the row on the camera's axis.
    for (Instance& instance : scene.instances)
    {
        if (instance.name != "GalleryGround")
        {
            instance.transform[0][3] -= 0.5f * x;
        }
    }
    const float seconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
    AIR_LOG(Info, "Scene", "{}: {} plants, {} instances, {:.1f} M triangles of meshes, {} texture sets, {:.1f} s", name,
            chosen.size(), instances, double(triangles) * 1e-6, textures.size(), seconds);
    LookAt(scene.camera, {0.0f, 9.0f, 0.55f * x + 10.0f}, {0.0f, 7.0f, 0.0f});
    return scene;
}

// The tree of the level lineups: the pack's first plant of a large tree.
const ForestPackPlant* LineupTree(const ForestPack& pack)
{
    for (const ForestPackPlant& plant : pack.plants)
    {
        if (plant.category == PlantCategory::Large)
        {
            return &plant;
        }
    }
    return pack.plants.empty() ? nullptr : &pack.plants[0];
}

SceneDesc MakeLodLineup(const char* name, bool levels)
{
    SceneDesc scene;
    scene.name = name;
    const u32 meadow = AddMaterial(scene, {.name = "Meadow", .baseColor = {0.09f, 0.11f, 0.05f}, .roughness = 0.9f});
    AddInstance(scene, "GalleryGround", AddMesh(scene, MakeGroundPlane(4000.0f)), meadow);
    scene.sky = {.physical = true, .sunElevation = 32.0f, .sunAzimuth = -40.0f};
    scene.camera.ev100 = 14.0f;
    scene.camera.verticalFov = PlantLodErrors{}.verticalFov;
    LookAt(scene.camera, {0.0f, 1.7f, 0.0f}, {0.0f, 7.0f, -100.0f});

    std::string problem;
    const std::optional<ForestPack> pack = OpenForestPack(ForestPackDirectory(), &problem);
    const ForestPackPlant* plant = pack ? LineupTree(*pack) : nullptr;
    const std::optional<PlantModel> model = plant ? LoadPlantModel(plant->file, &problem) : std::nullopt;
    if (!pack || !model)
    {
        AIR_LOG(Warning, "Scene", "{}: no tree, only the meadow: {}", name, problem);
        return scene;
    }
    const auto start = std::chrono::steady_clock::now();
    const PlantLods lods = MakePlantLods(*model);
    const float lodSeconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
    PlantTextureCache textures;
    PlantMeshes meshes;
    if (!AddPlantMeshes(scene, *model, plant->file.parent_path(), textures, 2048, meshes, &problem, true, pack->leaves))
    {
        AIR_LOG(Warning, "Scene", "{}: {}", name, problem);
        return scene;
    }
    const PlantLodMeshes lodMeshes = levels ? AddPlantLodMeshes(scene, lods, meshes) : PlantLodMeshes{};
    // The full tree at half the first level's distance, then each level at its own, spread across the view's width
    // (about 90 degrees) from left to right, nearer ones further out.
    const float midX = 0.5f * (model->boundsMin.x + model->boundsMax.x);
    const float midZ = 0.5f * (model->boundsMin.z + model->boundsMax.z);
    const u32 places = u32(lods.levels.size()) + 1;
    u32 instances = 0;
    for (u32 k = 0; k < places; ++k)
    {
        const float distance = k == 0 ? 0.5f * lods.levels[0].distance : lods.levels[k - 1].distance;
        const float angle = -0.6f + 1.2f * float(k) / float(places - 1); // radians from the view's axis
        const float x = distance * std::sin(angle);
        const float z = -distance * std::cos(angle);
        const float transform[3][4] = {{1, 0, 0, x - midX}, {0, 1, 0, 0}, {0, 0, 1, z - midZ}};
        instances += k == 0 || !levels ? AddPlantInstances(scene, *model, meshes, transform)
                                       : AddPlantLodInstances(scene, lodMeshes, k - 1, transform);
    }
    for (size_t k = 0; k < lods.levels.size(); ++k)
    {
        const PlantLodLevel& level = lods.levels[k];
        AIR_LOG(Info, "Scene", "{}: level {} from {:.0f} m: error {:.3f} m, {} groups, {} triangles ({} of cards)",
                name, k + 1, level.distance, level.error, level.groupRoots.size(), level.Triangles(),
                level.CardTriangles());
    }
    AIR_LOG(Info, "Scene",
            "{}: {} ({:.1f} m, {} bones, {} triangles), its levels made in {:.1f} s, {} card triangles, "
            "{} records, {} instances",
            name, model->name, lods.height, model->bones.size(), model->BranchTriangles() + model->TwigTriangles(),
            lodSeconds, lods.cards.Triangles(), lods.cards.records.size(), instances);
    return scene;
}

// The sun of the pack's time of day (solar hours) and day of the year as its own viewer places it: at 45 degrees north,
// north along +z and east along +x (the sky's azimuth runs from +z towards +x). Degrees: elevation, azimuth.
std::pair<float, float> PackSun(const ForestPack& pack)
{
    constexpr double kPi = std::numbers::pi;
    constexpr double kLatitude = 45.0 * kPi / 180.0;
    const double dayAngle = 2.0 * kPi * (double(pack.dayOfYear) - 1.0) / 365.0;
    const double declination = 0.409 * std::sin(dayAngle - 1.39);
    const double hour = (double(pack.timeOfDay) - 12.0) / 12.0 * kPi;
    const double sinElevation =
        std::sin(kLatitude) * std::sin(declination) + std::cos(kLatitude) * std::cos(declination) * std::cos(hour);
    const double elevation = std::asin(std::clamp(sinElevation, -1.0, 1.0));
    const double cosAzimuth = (std::sin(declination) - std::sin(kLatitude) * sinElevation) /
                              std::max(std::cos(kLatitude) * std::cos(elevation), 1e-9);
    double azimuth = std::acos(std::clamp(cosAzimuth, -1.0, 1.0)); // the morning's, east of north
    if (hour > 0.0)
    {
        azimuth = 2.0 * kPi - azimuth;
    }
    return {float(elevation * 180.0 / kPi), float(azimuth * 180.0 / kPi)};
}

float SecondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
}

// How the pack's forest is drawn: its plants within each class's radius of the camera, each at the level of detail its
// distance takes (the levels' distances times its scale; ChooseForestLevel), at full detail (every twig an instance)
// only within `fullDetail` metres (beyond, the first level's error is 2 pixels or less on 1440 rows) unless its first
// level is its bounds cards. The wind moves a class's levels drawn from within its `motion` distance: the plant itself
// bone by bone, its levels a mesh per motion group and material (PlantLod.h); the others are drawn rigid, at rest, a
// mesh per material. The reference keeps only the large plants near the camera moving; here the shrubs and the ground
// cover nearby sway too: their levels start further away than their motion distances, so that only their full detail
// moves (within `fullDetail`, every twig an instance written every frame: in woods, 157 000 instances posed in place of
// 34 000, 0.7 ms more a frame for a still camera in the wind, 0.1 ms for a moving one). Every class but the ground
// cover is placed on the whole terrain. The ground cover, 98 million plants, and the pack's scatter (ForestScatter.h),
// more props still, are layers (Forest::layers), made around the camera wherever it goes. A prop is drawn while it
// spans `scatterPixels` pixels of 1080 rows (0: no scatter), its meshes simplified within `scatterError` metres; at
// most `scatterBudget` props about the scene's camera (their reach scaled down until they fit, as the pack's viewer
// does). Within the radii, whose last fifth the plants thin out over (gpu::PlantRadius), are drawn as many as all of
// those within 120, 400 and 1000 m.
struct PackForestSettings
{
    std::array<float, kPlantCategories> radius = {128.0f, 428.0f, 1070.0f, std::numeric_limits<float>::infinity()};
    std::array<float, kPlantCategories> motion = {15.0f, 30.0f, 60.0f, 150.0f};
    float fullDetail = 15.0f;
    u32 maxTextureSize = 1024;
    float scatterPixels = 3.0f;
    float scatterError = 0.0005f;
    u32 scatterBudget = 100000;
};

// The pack's scatter as layers of the forest, its models after the plants'; the budget kept to about a camera at `eye`.
void AddPackScatter(SceneDesc& scene, Forest& forest, const ForestPack& pack,
                    const std::function<float(float, float)>& ground, const ForestMaps& maps, float3 eye,
                    const PackForestSettings& settings)
{
    auto start = std::chrono::steady_clock::now();
    std::string problem;
    const std::optional<ForestScatter> scatter = ReadForestScatter(pack, &problem);
    if (!scatter)
    {
        AIR_LOG(Warning, "Scene", "{}: no scatter: {}", scene.name, problem);
        return;
    }
    const ForestScatterModels made = AddForestScatterModels(scene, forest, *scatter,
                                                            {.pixels = settings.scatterPixels,
                                                             .pixelAngle = scene.camera.verticalFov / 1080.0f,
                                                             .limit = pack.scatterRadius,
                                                             .error = settings.scatterError,
                                                             .maxTextureSize = settings.maxTextureSize,
                                                             .leaves = pack.leaves});
    const float loadSeconds = SecondsSince(start);
    start = std::chrono::steady_clock::now();
    const auto placer =
        std::make_shared<const ForestScatterPlacer>(maps, *scatter, made.extents, ground, ForestScatterSettings{});
    // Over the budget, their reach scaled to bring them to 85% of it (their count goes as its square).
    Forest whole;
    whole.models = forest.models;
    whole.levels = forest.levels;
    AddForestScatterLayers(whole, placer, made, {});
    const size_t unbounded = ForestLayerPlants(whole, eye).size();
    ForestScatterReach reach;
    if (unbounded > settings.scatterBudget)
    {
        reach.scale = std::sqrt(0.85f * float(settings.scatterBudget) / float(unbounded));
    }
    const size_t layers = forest.layers.size();
    AddForestScatterLayers(forest, placer, made, reach);
    AIR_LOG(Info, "Scene",
            "{}: scatter: {} models ({} triangles read, {} kept) in {:.1f} s; {} props within their reach of the "
            "camera, scaled by {:.2f}, in {} layers, in {:.2f} s",
            scene.name, scatter->models.size(), made.trianglesRead, made.triangles, loadSeconds, unbounded, reach.scale,
            forest.layers.size() - layers, SecondsSince(start));
}

// A model's bones as the forest's (ForestBone), with their motion (PlantLods::motion).
void AddForestBones(Forest& forest, ForestModel& entry, const PlantModel& model, const PlantLods& lods)
{
    entry.firstBone = u32(forest.bones.size());
    entry.boneCount = u32(model.bones.size());
    for (size_t b = 0; b < model.bones.size(); ++b)
    {
        const PlantBone& bone = model.bones[b];
        ForestBone& out = forest.bones.emplace_back();
        out.parent = bone.parent == kNoBone ? ~0u : bone.parent;
        out.joint = bone.start;
        const float3 axis = bone.end - bone.start;
        const float length = hlsl::length(axis);
        out.direction = length > 1e-6f ? axis / length : float3(0.0f, 1.0f, 0.0f);
        out.maxAngle = lods.motion[b].maxAngle;
        out.frequency = lods.motion[b].frequency;
        out.limb = lods.motion[b].limb;
    }
}

// A level's moving parents (ForestLevel::firstParent): per bone, the root of its parent's motion group at the level.
u32 AddForestBoneParents(Forest& forest, const PlantModel& model, const PlantLods& lods, const PlantLodLevel& level)
{
    const u32 first = u32(forest.boneParents.size());
    const std::vector<u32> roots = lods.schedule.GroupRoots(model, level.arc);
    for (const PlantBone& bone : model.bones)
    {
        forest.boneParents.push_back(bone.parent == kNoBone ? ~0u : roots[bone.parent]);
    }
    return first;
}

// The pack's plants as the scene's forest, placed on its terrain by the pack's maps (ReadForestMaps; `mapProblem` where
// they could not be read), for a camera that starts at `eye`.
void AddPackForest(SceneDesc& scene, const ForestPack& pack, float3 eye, const PackForestSettings& settings,
                   std::optional<ForestMaps> maps, const std::string& mapProblem)
{
    if (!maps)
    {
        AIR_LOG(Warning, "Scene", "{}: no plants: {}", scene.name, mapProblem);
        return;
    }
    // Every model and its levels of detail at once.
    auto start = std::chrono::steady_clock::now();
    const size_t count = pack.plants.size();
    std::vector<std::optional<PlantModel>> models(count);
    std::vector<PlantLods> lods(count);
    std::vector<std::string> problems(count);
    TaskSystem::Current().ParallelFor(u32(count),
                                      [&](u32 i)
                                      {
                                          models[i] = LoadPlantModel(pack.plants[i].file, &problems[i]);
                                          if (models[i])
                                          {
                                              lods[i] = MakePlantLods(*models[i]);
                                          }
                                      });
    const float loadSeconds = SecondsSince(start);
    std::vector<u32> packOf; // per model of the forest, the pack's plant
    std::array<std::vector<u32>, kPlantCategories> byClass;
    for (size_t i = 0; i < count; ++i)
    {
        if (!models[i])
        {
            AIR_LOG(Warning, "Scene", "{}: {}", scene.name, problems[i]);
            continue;
        }
        byClass[size_t(pack.plants[i].category)].push_back(u32(packOf.size()));
        packOf.push_back(u32(i));
    }

    start = std::chrono::steady_clock::now();
    const std::function<float(float, float)> ground = [terrain = scene.terrain](float x, float z)
    { return terrain->HeightAt(x, z); };
    const auto placer = std::make_shared<const ForestPlacer>(
        *maps, byClass, ground, ForestPlacementSettings{.plantsPerHectare = pack.plantsPerHectare});
    constexpr std::array kKept = {PlantCategory::Small, PlantCategory::Medium, PlantCategory::Large};
    ForestPlacement placement = PlaceForestPlants(*placer, kKept);
    const float placeSeconds = SecondsSince(start);

    start = std::chrono::steady_clock::now();
    // The models' meshes: every level of every model (the camera decides which it draws).
    auto forest = std::make_shared<Forest>();
    forest->fullDetail = settings.fullDetail;
    PlantTextureCache textures;
    u64 triangles = 0;
    std::string problem;
    for (u32 m = 0; m < packOf.size(); ++m)
    {
        const ForestPackPlant& source = pack.plants[packOf[m]];
        const PlantModel& model = *models[packOf[m]];
        const PlantLods& l = lods[packOf[m]];
        ForestModel& entry = forest->models.emplace_back();
        entry.name = model.name;
        entry.firstLevel = u32(forest->levels.size());
        entry.levelCount = u32(l.levels.size() + 1);
        entry.radius = settings.radius[size_t(source.category)];
        entry.height = l.height;
        const float reachX = std::max(-model.boundsMin.x, model.boundsMax.x);
        const float reachZ = std::max(-model.boundsMin.z, model.boundsMax.z);
        entry.reach = std::sqrt(reachX * reachX + reachZ * reachZ);
        AddForestBones(*forest, entry, model, l);
        // The levels the wind moves: the plant itself and those drawn from within the class's motion distance.
        const float motion = settings.motion[size_t(source.category)];
        const bool moves = motion > 0.0f;
        u32 firstRigid = 0;
        while (moves && firstRigid < l.levels.size() && !l.levels[firstRigid].bounds &&
               l.levels[firstRigid].distance < motion)
        {
            ++firstRigid;
        }
        for (u32 k = 0; k < entry.levelCount; ++k)
        {
            ForestLevel& level = forest->levels.emplace_back();
            level.firstPart = u32(forest->parts.size());
            level.distance = k == 0 ? 0.0f : l.levels[k - 1].distance;
            level.bounds = k > 0 && l.levels[k - 1].bounds;
        }
        PlantMeshes meshes;
        if (!AddPlantMeshes(scene, model, source.file.parent_path(), textures, settings.maxTextureSize, meshes,
                            &problem, true, pack.leaves))
        {
            AIR_LOG(Warning, "Scene", "{}: {}", scene.name, problem);
            continue;
        }
        triangles += meshes.triangles;
        constexpr float kIdentity[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
        ForestLevel& full = forest->levels[entry.firstLevel];
        full.firstPart = u32(forest->parts.size());
        for (const PlantMeshes::Part& branch : meshes.branches)
        {
            ForestPart& part = forest->parts.emplace_back(ForestPart{.mesh = branch.mesh, .material = branch.material});
            std::memcpy(part.rest, kIdentity, sizeof(kIdentity));
            part.bone = moves ? branch.bone : ~0u;
        }
        for (const PlantTwig& twig : model.twigs)
        {
            const PlantMeshes::Part& templ = meshes.templates[twig.templ];
            ForestPart& part = forest->parts.emplace_back(ForestPart{.mesh = templ.mesh, .material = templ.material});
            PlantTwigTransform(twig, part.rest);
            part.bone = moves ? twig.bone : ~0u;
        }
        full.partCount = u32(forest->parts.size()) - full.firstPart;
        if (full.partCount > kForestMaxLevelParts)
        {
            AIR_LOG(Warning, "Scene", "{}: '{}' has {} parts at full detail: drawn from its first level on", scene.name,
                    model.name, full.partCount);
            forest->parts.resize(full.firstPart);
            full.partCount = 0;
        }
        const PlantLodMeshes levels = AddPlantLodMeshes(scene, l, meshes, nullptr, firstRigid);
        triangles += levels.triangles;
        for (size_t k = 0; k < levels.levels.size(); ++k)
        {
            ForestLevel& level = forest->levels[entry.firstLevel + 1 + k];
            level.firstPart = u32(forest->parts.size());
            const bool grouped = k < firstRigid;
            if (grouped)
            {
                level.firstParent = AddForestBoneParents(*forest, model, l, l.levels[k]);
            }
            for (const PlantLodMeshes::Part& p : levels.levels[k])
            {
                forest->parts.push_back(
                    {.mesh = p.mesh, .material = p.material, .bone = grouped ? l.levels[k].groupRoots[p.group] : ~0u});
            }
            level.partCount = u32(forest->parts.size()) - level.firstPart;
        }
    }

    std::array<u64, kPlantCategories> plantsPerClass{};
    for (size_t k = 0; k < kPlantCategories; ++k)
    {
        plantsPerClass[k] = placement.classStart[k + 1] - placement.classStart[k];
    }
    forest->plants = std::move(placement.plants);
    const float meshSeconds = SecondsSince(start);
    if (!byClass[size_t(PlantCategory::GroundCover)].empty())
    {
        const float corner = -0.5f * maps->terrainSize;
        forest->layers.push_back({.models = byClass[size_t(PlantCategory::GroundCover)],
                                  .x = corner,
                                  .z = corner,
                                  .cellSize = placer->CellSize(),
                                  .side = placer->Side(),
                                  .cellPlants = placer->Expected(PlantCategory::GroundCover),
                                  .place = [placer](u32 x, u32 z, std::vector<ForestPlant>& plants)
                                  { placer->Place(PlantCategory::GroundCover, x, z, plants); }});
    }
    plantsPerClass[size_t(PlantCategory::GroundCover)] = placer->Total(PlantCategory::GroundCover);
    if (settings.scatterPixels > 0.0f)
    {
        AddPackScatter(scene, *forest, pack, ground, *maps, eye, settings);
    }
    maps.reset();
    // The layers' plants about the scene's camera.
    const std::vector<ForestPlant> near = ForestLayerPlants(*forest, eye);
    forest->layerPlants = u32(near.size());
    const size_t kept = forest->plants.size();
    forest->plants.insert(forest->plants.end(), near.begin(), near.end());
    // What the scene's camera draws: plants per level (the last counts the rest), instances.
    std::vector<u32> chosen(forest->plants.size());
    TaskSystem::Current().ParallelFor(
        u32(chosen.size()), [&](u32 p) { chosen[p] = ChooseForestLevel(*forest, forest->plants[p], eye); }, 4096);
    std::array<u64, 6> plantsPerLevel{};
    u64 instances = 0;
    u64 moving = 0; // of a level the wind moves
    std::vector<u8> moves(forest->levels.size(), 0);
    for (size_t l = 0; l < forest->levels.size(); ++l)
    {
        const ForestLevel& level = forest->levels[l];
        for (u32 i = 0; i < level.partCount; ++i)
        {
            moves[l] = moves[l] || forest->parts[level.firstPart + i].bone != ~0u;
        }
    }
    for (u32 p = 0; p < chosen.size(); ++p)
    {
        if (chosen[p] != kForestNoLevel)
        {
            const u32 k = chosen[p] - forest->models[forest->plants[p].model].firstLevel;
            plantsPerLevel[std::min<size_t>(k, plantsPerLevel.size() - 1)] += 1;
            instances += forest->levels[chosen[p]].partCount;
            moving += moves[chosen[p]] ? forest->levels[chosen[p]].partCount : 0;
        }
    }
    AIR_LOG(Info, "Scene",
            "{}: {} models and their levels in {:.1f} s; {} plants (small {}, medium {}, large {}) placed in {:.1f} s, "
            "{} of the ground cover to place about the camera; {} parts, {} triangles, meshes made in {:.1f} s; the "
            "scene's camera sees {} plants of the layers, plants per level {} {} {} {} {} {}, {} instances ({} of "
            "levels the wind moves)",
            scene.name, packOf.size(), loadSeconds, kept, plantsPerClass[1], plantsPerClass[2], plantsPerClass[3],
            placeSeconds, plantsPerClass[0], forest->parts.size(), triangles, meshSeconds, near.size(),
            plantsPerLevel[0], plantsPerLevel[1], plantsPerLevel[2], plantsPerLevel[3], plantsPerLevel[4],
            plantsPerLevel[5], instances, moving);
    scene.forest = std::move(forest);
}

// A view of the pack's valley: its configured camera, or one `lift` metres above the ground at `eye` (x, z) looking at
// `target`; its plants (unless `plants` is off) placed and drawn for that camera.
struct PackView
{
    const char* name = "woods";
    bool plants = true;
    PackForestSettings forest;
    std::optional<hlsl::float2> eye;
    float lift = 0.0f;
    float3 target{};
};

SceneDesc MakePackValley(const PackView& view)
{
    SceneDesc scene;
    scene.name = view.name;
    std::string problem;
    const std::optional<ForestPack> pack = OpenForestPack(ForestPackDirectory(), &problem);
    // The placement's maps, which also cover the terrain (MakeForestPackTerrain).
    std::string mapProblem;
    std::optional<ForestMaps> maps = pack ? ReadForestMaps(*pack, &mapProblem) : std::nullopt;
    std::shared_ptr<const Terrain> terrain =
        pack ? MakeForestPackTerrain(*pack, maps ? &*maps : nullptr, &problem) : nullptr;
    if (!terrain)
    {
        AIR_LOG(Warning, "Scene", "{}: the procedural world in the pack's place: {}", view.name, problem);
        terrain = MakeProceduralTerrain({});
    }
    scene.terrain = terrain;
    const TerrainLook& look = terrain->Look();
    scene.terrainMaterial =
        AddMaterial(scene, {.name = "Ground", .baseColor = look.plainAlbedo, .roughness = look.plainRoughness});
    float3 eye = pack ? pack->eye : terrain->Drop({-522.0f, 0.0f, -102.0f}, 20.0f);
    float3 target = pack ? pack->target : eye + float3(0.92f, -0.09f, -0.42f);
    if (view.eye)
    {
        eye = terrain->Drop({view.eye->x, 0.0f, view.eye->y}, view.lift);
        target = view.target;
    }
    const auto [elevation, azimuth] = pack ? PackSun(*pack) : std::pair<float, float>(20.0f, 100.0f);
    scene.sky = {.physical = true, .sunElevation = elevation, .sunAzimuth = azimuth, .altitude = std::max(eye.y, 1.0f)};
    // The pack's haze: its viewer blends surfaces by the haze's strength (0.4) towards a Rayleigh haze of optical depth
    // 0.6 in green over 3 km, about 0.2 - 0.4 across its valley in all; aerosols of half the strength's optical depth
    // (0.2, a hazy summer day) veil the valley's far side as much (0.37 in green over 3 km at its altitude).
    scene.sky.aerosolDepth = pack ? 0.5f * pack->haze : 0.2f;
    LookAt(scene.camera, eye, target);
    scene.camera.verticalFov = (pack ? pack->verticalFovDegrees : 60.0f) * std::numbers::pi_v<float> / 180.0f;
    scene.camera.ev100 = 13.0f;
    // The pack's wind (its strength as the mean speed, m/s), in gusts the size of a stand of trees.
    scene.dynamics.wind = {.speed = pack ? pack->windStrength : 5.0f, .heading = 30.0f, .gustSize = 60.0f};
    // The pack's cloud layer as cumulus of its cover between its base and its top, without towers, drifting with the
    // wind (at their height, twice its speed at the ground).
    if (pack && pack->cloudCover > 0.0f)
    {
        scene.clouds.enabled = true;
        scene.clouds.coverage = pack->cloudCover;
        scene.clouds.bottom = pack->cloudBase;
        scene.clouds.top = pack->cloudBase + std::max(pack->cloudThickness, 100.0f);
        scene.clouds.towering = 0.0f;
        scene.clouds.windSpeed = 2.0f * scene.dynamics.wind.speed;
        scene.clouds.windHeading = scene.dynamics.wind.heading;
    }
    if (pack && view.plants)
    {
        AddPackForest(scene, *pack, eye, view.forest, std::move(maps), mapProblem);
    }
    return scene;
}

} // namespace

SceneDesc MakeWoods()
{
    return MakePackValley({});
}

SceneDesc MakeWoodsFull()
{
    PackView view{.name = "woods_full"};
    view.forest.fullDetail = 60.0f;
    return MakePackValley(view);
}

SceneDesc MakeWoodsBare()
{
    return MakePackValley({.name = "woods_bare", .plants = false});
}

SceneDesc MakeWoodsVista()
{
    // From a slope north of the valley, 30 m up, across it to the southern ridge (3 km), the morning sun from the left;
    // medium plants within 2 km.
    PackView view{.name = "woods_vista",
                  .eye = hlsl::float2(-200.0f, -1200.0f),
                  .lift = 30.0f,
                  .target = {-350.0f, 600.0f, 1900.0f}};
    view.forest.radius[size_t(PlantCategory::Medium)] = 2140.0f;
    return MakePackValley(view);
}

SceneDesc MakeWoodsGallery()
{
    return MakeGallery("woods_gallery");
}

SceneDesc MakeWoodsLods()
{
    return MakeLodLineup("woods_lods", true);
}

SceneDesc MakeWoodsLodsFull()
{
    return MakeLodLineup("woods_lods_full", false);
}

} // namespace air::scenes
