// The forest test scenes (docs/architecture.md §8.31): a meadow among oaks and hazels placed by PlaceCell on rolling
// ground under the afternoon sun, their trees clustered meshes (forest) or meshes (forest_mesh); and a forest over the
// terrain's valleys and lower slopes (terrain_forest, terrain_forest_edge, terrain_forest_vista), its plants made
// cell by cell as the camera comes near (a world of cells, World.h) on the terrain's ground.

#include "air/core/Log.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/Vegetation.h"
#include "air/renderer/World.h"

#include "PortableMath.h"
#include "SceneBuilders.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>

namespace air::renderer::detail
{
namespace
{

constexpr float kHalf = 320.0f; // the ground's half-width, metres
constexpr float kStep = 2.0f;   // its grid
constexpr u64 kForestSeed = 2026u;

float SmoothStep(float lo, float hi, float x)
{
    const float t = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float Sin(float x)
{
    return float(detail::PortableSin(double(x)));
}

float Cos(float x)
{
    return float(detail::PortableCos(double(x)));
}

// Rolling ground, level round the meadow at the origin, and a steep knoll to the north-east whose flanks are too
// steep for oaks (SpeciesRule::maxSlope). PortableMath's functions: the same ground on every platform.
float GroundHeight(float x, float z)
{
    const float rolling = 4.5f * Sin(0.011f * x + 0.6f) * Cos(0.009f * z - 0.3f) +
                          2.2f * Sin(0.023f * x - 0.017f * z + 1.1f) + 0.7f * Sin(0.061f * x + 0.043f * z);
    const float r = std::sqrt(x * x + z * z);
    const float dx = x - 150.0f;
    const float dz = z + 170.0f;
    const float knoll =
        26.0f * float(detail::PortableExp2(-double(dx * dx + dz * dz) / (2.0 * 38.0 * 38.0) * std::numbers::log2e));
    const float origin = 4.5f * Sin(0.6f) * Cos(-0.3f) + 2.2f * Sin(1.1f);
    // Level again towards the grid's edge, where the far plain (MakeFarGround) meets it without a crack.
    const float edge = 1.0f - SmoothStep(250.0f, 310.0f, std::max(std::abs(x), std::abs(z)));
    return ((rolling - origin) * SmoothStep(25.0f, 110.0f, r) + knoll) * edge;
}

Mesh MakeGround(float textureExtent)
{
    Mesh mesh;
    mesh.name = "ForestGround";
    const u32 n = u32(2.0f * kHalf / kStep);
    for (u32 j = 0; j <= n; ++j)
    {
        for (u32 i = 0; i <= n; ++i)
        {
            const float x = -kHalf + float(i) * kStep;
            const float z = -kHalf + float(j) * kStep;
            const float e = 0.5f;
            const float3 normal = hlsl::normalize(float3(GroundHeight(x - e, z) - GroundHeight(x + e, z), 2.0f * e,
                                                         GroundHeight(x, z - e) - GroundHeight(x, z + e)));
            mesh.vertices.push_back({{x, GroundHeight(x, z), z}, x / textureExtent, normal, z / textureExtent});
        }
    }
    for (u32 j = 0; j < n; ++j)
    {
        for (u32 i = 0; i < n; ++i)
        {
            const u32 a = j * (n + 1u) + i;
            const u32 b = a + 1u;
            const u32 c = a + n + 1u;
            const u32 d = c + 1u;
            mesh.indices.insert(mesh.indices.end(), {a, c, b, b, c, d}); // facing +y
        }
    }
    return mesh;
}

// The plain beyond the grid out to the horizon, level: a square ring of eight triangles.
Mesh MakeFarGround(float textureExtent)
{
    Mesh mesh;
    mesh.name = "ForestFar";
    constexpr float kFar = 4000.0f;
    const float corners[2] = {kHalf, kFar};
    const float signs[4][2] = {{-1.0f, -1.0f}, {1.0f, -1.0f}, {1.0f, 1.0f}, {-1.0f, 1.0f}};
    for (const float r : corners)
    {
        for (const auto& c : signs)
        {
            const float x = c[0] * r;
            const float z = c[1] * r;
            mesh.vertices.push_back({{x, 0.0f, z}, x / textureExtent, {0.0f, 1.0f, 0.0f}, z / textureExtent});
        }
    }
    for (u32 i = 0; i < 4; ++i)
    {
        const u32 a = i;                                                         // inner
        const u32 b = (i + 1) % 4;                                               // inner, next
        mesh.indices.insert(mesh.indices.end(), {a, b + 4, a + 4, a, b, b + 4}); // facing +y
    }
    return mesh;
}

// The forest's biome: oaks in groves, hazels in their own patches keeping off the oaks' trunks, both off steep
// ground; a clearing round the meadow's middle, where the camera stands.
BiomeRules ForestRules()
{
    BiomeRules rules;
    rules.species.push_back({.name = "Oak",
                             .forms = 3,
                             .density = 0.012f,
                             .spacing = 10.0f,
                             .cover = 0.55f,
                             .patchSize = 140.0f,
                             .patchiness = 0.85f,
                             .maxSlope = 22.0f,
                             .minScale = 0.85f,
                             .maxScale = 1.2f,
                             .sink = 0.15f});
    rules.species.push_back({.name = "Hazel",
                             .forms = 2,
                             .density = 0.035f,
                             .spacing = 3.2f,
                             .clearance = 4.0f,
                             .cover = 0.45f,
                             .patchSize = 60.0f,
                             .patchiness = 0.9f,
                             .maxSlope = 30.0f,
                             .minScale = 0.8f,
                             .maxScale = 1.2f,
                             .sink = 0.05f});
    rules.density = [](u32, double x, double z) { return SmoothStep(16.0f, 30.0f, float(std::sqrt(x * x + z * z))); };
    return rules;
}

// The forest meadow, its trees and shrubs clustered meshes (`clustered`: their levels of detail aggregate the leaf
// cards) or meshes.
SceneDesc MakeForestScene(const char* name, bool clustered)
{
    SceneDesc scene;
    scene.name = name;
    VegetationLibrary library;
    std::string problem;
    const bool assets = LoadVegetation(scene, library, &problem);
    if (!assets)
    {
        AIR_LOG(Warning, "Scene", "{}: no trees or shrubs, only the meadow: {}", name, problem);
    }
    const u32 meadow =
        assets && library.groundMaterial != ~0u
            ? library.groundMaterial
            : AddMaterial(scene, {.name = "Meadow", .baseColor = {0.1f, 0.15f, 0.05f}, .roughness = 0.85f});
    scene.materials[meadow].grass = 1.0f; // raster grass grows on it (pathtracer.grass)
    const float extent = assets ? library.groundExtent : 1.0f;
    AddInstance(scene, "ForestGround", AddMesh(scene, MakeGround(extent)), meadow);
    AddInstance(scene, "ForestFar", AddMesh(scene, MakeFarGround(extent)), meadow);
    if (assets)
    {
        const BiomeRules rules = ForestRules();
        const MeshGround terrain(scene, [](const Instance& in) { return in.name == "ForestGround"; });
        std::vector<PlantInstance> plants;
        for (const CellKey cell : CellsCovering(-kHalf, -kHalf, kHalf, kHalf, rules.cellSize))
        {
            const std::vector<PlantInstance> placed = PlaceCell(cell, kForestSeed, rules, terrain);
            plants.insert(plants.end(), placed.begin(), placed.end());
        }
        // The close view's own oak and hazels at the clearing's edge, in front of the camera.
        plants.push_back({.species = 0, .form = 0, .position = {-7.0, -0.15, -19.0}, .yaw = 0.7f, .scale = 1.0f});
        plants.push_back({.species = 1, .form = 0, .position = {3.5, -0.05, -9.5}, .yaw = 2.1f, .scale = 0.9f});
        plants.push_back({.species = 1, .form = 1, .position = {-2.8, -0.05, -12.0}, .yaw = 4.0f, .scale = 1.1f});
        bool asClusters = clustered;
        if (clustered && !ClusterVegetation(scene, library, VegetationClusterCache(), &problem))
        {
            AIR_LOG(Warning, "Scene", "{}: its plants stay meshes: {}", name, problem);
            asClusters = false;
        }
        const u32 placed =
            asClusters ? AddClusteredPlants(scene, library, rules, plants) : AddPlants(scene, library, rules, plants);
        AIR_LOG(Info, "Scene", "{}: {} plants of {} species ({} triangles{}) on {} ground triangles", name, placed,
                library.species.size(), library.triangles, asClusters ? ", clustered" : "", terrain.TriangleCount());
    }
    scene.sky = {.physical = true, .sunElevation = 38.0f, .sunAzimuth = -30.0f};
    LookAt(scene.camera, {1.5f, 1.65f, 4.0f}, {-2.0f, 2.6f, -14.0f});
    scene.camera.verticalFov = 0.95f;
    scene.camera.ev100 = 14.0f;
    return scene;
}

// --- The forest on the terrain ---

constexpr u64 kTerrainForestSeed = 8031u;

// Oaks in woods over the valleys and lower slopes, in large stands with meadows between; hazels in their understorey
// and along their edges, keeping off the trunks; none on ground steeper than the terrain's scree and rock begin
// (TerrainBake.hlsl), and thinning out over the 140 m below the tree line's approach. `terrain` stays alive with the
// rules (their density function asks it for heights).
// `shore`: the lowest ground they grow on (above a sea's beaches).
BiomeRules TerrainForestRules(std::shared_ptr<const Terrain> terrain, float shore)
{
    const float treeLine = terrain->Look().treeLine;
    BiomeRules rules;
    rules.species.push_back({.name = "Oak",
                             .forms = 3,
                             .density = 0.016f,
                             .spacing = 9.0f,
                             .cover = 0.62f,
                             .patchSize = 420.0f,
                             .patchiness = 0.95f,
                             .maxSlope = 24.0f,
                             .maxAltitude = treeLine - 200.0f,
                             .minScale = 0.8f,
                             .maxScale = 1.25f,
                             .sink = 0.25f});
    rules.species.push_back({.name = "Hazel",
                             .forms = 2,
                             .density = 0.02f,
                             .spacing = 3.5f,
                             .clearance = 3.5f,
                             .cover = 0.5f,
                             .patchSize = 90.0f,
                             .patchiness = 0.85f,
                             .maxSlope = 28.0f,
                             .maxAltitude = treeLine - 170.0f,
                             .minScale = 0.8f,
                             .maxScale = 1.25f,
                             .sink = 0.05f});
    rules.density = [terrain = std::move(terrain), treeLine, shore](u32 species, double x, double z)
    {
        const float top = treeLine - (species == 0 ? 200.0f : 170.0f);
        const float height = terrain->HeightAt(float(x), float(z));
        const float above = shore > -1e8f ? SmoothStep(shore, shore + 6.0f, height) : 1.0f;
        return SmoothStep(top, top - 140.0f, height) * above;
    };
    return rules;
}

// The plants as a world of cells over the terrain: level 0's cells (256 m) hold the hazels, loaded within 600 m, level
// 1's (512 m) the oaks, within 2.4 km. Nothing is placed before a cell is made.
std::shared_ptr<WorldDesc> TerrainForestWorld(const SceneDesc& scene, const Terrain& terrain,
                                              std::shared_ptr<const VegetationLibrary> library, float shore)
{
    auto world = std::make_shared<WorldDesc>();
    world->name = scene.name;
    world->cellSize = 256.0;
    world->levels = {{.loadDistance = 600.0f, .maxInstancesPerCell = 1024},
                     {.loadDistance = 2400.0f, .maxInstancesPerCell = 1024}};
    const Terrain::Desc& d = terrain.GetDesc();
    world->minCellX = i32(std::floor(double(d.originX) / world->cellSize));
    world->minCellZ = i32(std::floor(double(d.originZ) / world->cellSize));
    world->maxCellX = i32(std::ceil((double(d.originX) + double(terrain.Size())) / world->cellSize));
    world->maxCellZ = i32(std::ceil((double(d.originZ) + double(terrain.Size())) / world->cellSize));
    world->materialBase.assign(scene.clusterGeometry->meshes.size(), library->clusterMaterialBase);
    world->instanceCapacity = 96 * 1024; // the cells' average fill, not their most (far cells wait for room)
    world->source = std::make_shared<VegetationCellSource>(
        library, TerrainForestRules(scene.terrain, shore), kTerrainForestSeed,
        std::make_shared<TerrainGround>(scene.terrain), std::vector<std::vector<u32>>{{1u}, {0u}}, world->cellSize);
    return world;
}

// The terrain world (TerrainScenes.cpp's) with the forest, its camera at `eye` (`lift` metres above the ground under
// it) looking at `target` (`targetLift` metres above the ground under it). Without the vegetation assets the terrain
// alone.
SceneDesc MakeTerrainForestScene(const char* name, float3 eye, float lift, float3 target, float targetLift, float fov)
{
    SceneDesc scene;
    scene.name = name;
    const std::shared_ptr<const Terrain> terrain = MakeProceduralTerrain({});
    const TerrainLook& look = terrain->Look();
    scene.terrain = terrain;
    // Raster grass (pathtracer.grass) grows where the terrain's own grass shows (GrassMaps.hlsl).
    scene.terrainMaterial = AddMaterial(
        scene, {.name = "Ground", .baseColor = look.plainAlbedo, .roughness = look.plainRoughness, .grass = 1.0f});
    const float3 from = terrain->Drop(eye, lift);
    scene.sky = {.physical = true, .sunElevation = 27.0f, .sunAzimuth = 215.0f, .altitude = std::max(from.y, 1.0f)};
    LookAt(scene.camera, from, terrain->Drop(target, targetLift));
    scene.camera.verticalFov = fov;
    scene.camera.ev100 = 14.0f;

    AddTerrainForest(scene, -1e9f);
    return scene;
}

} // namespace

void AddTerrainForest(SceneDesc& scene, float shore)
{
    auto library = std::make_shared<VegetationLibrary>();
    std::string problem;
    if (!LoadVegetation(scene, *library, &problem) ||
        !ClusterVegetation(scene, *library, VegetationClusterCache(), &problem))
    {
        AIR_LOG(Warning, "Scene", "{}: the terrain without its forest: {}", scene.name, problem);
        return;
    }
    scene.world = TerrainForestWorld(scene, *scene.terrain, std::move(library), shore);
}

SceneDesc MakeForest()
{
    return MakeForestScene("forest", true);
}

SceneDesc MakeForestMesh()
{
    return MakeForestScene("forest_mesh", false);
}

SceneDesc MakeTerrainForest()
{
    // In the oak wood on the valley's floor, hazels among the oaks, the range's snowy shoulder beyond.
    return MakeTerrainForestScene("terrain_forest", {-938.0f, 0.0f, -188.0f}, 1.7f, {-700.0f, 0.0f, -100.0f}, 4.0f,
                                  1.0472f);
}

SceneDesc MakeTerrainForestEdge()
{
    // On the meadow at the foot of a slope where the wood begins: hazels in the grass, the wood filling the valley
    // below, forested ridges beyond.
    return MakeTerrainForestScene("terrain_forest_edge", {-800.0f, 0.0f, 500.0f}, 1.7f, {-700.0f, 0.0f, 0.0f}, 0.0f,
                                  1.0472f);
}

SceneDesc MakeTerrainForestVista()
{
    // From high on the range's slope over the forested valleys and the ridges between them.
    return MakeTerrainForestScene("terrain_forest_vista", {-450.0f, 0.0f, 1350.0f}, 3.1f, {400.0f, 0.0f, -800.0f}, 0.1f,
                                  1.0472f);
}

} // namespace air::renderer::detail
