// Vegetation (docs/architecture.md §8.31): placement is a pure function of its cell, seed, rules and ground; plants
// keep their spacing across cells' borders and their clearance from larger species; the density map, slope and
// altitude rules hold; the mesh ground finds the highest triangle under a point and the terrain's ground is the
// terrain's; a world's cells hold what one placement holds, split by level; the forest scenes render, and a forest
// on a terrain streams with its cells and keeps its grass through a move of the render origin on the Null backend.

#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/Vegetation.h"
#include "air/renderer/World.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

using namespace air;
using namespace airtest;

namespace
{

renderer::BiomeRules TestRules()
{
    renderer::BiomeRules rules;
    rules.cellSize = 64.0;
    rules.species.push_back({.name = "Oak", .forms = 3, .density = 0.02f, .spacing = 8.0f, .maxSlope = 25.0f});
    rules.species.push_back(
        {.name = "Hazel", .forms = 2, .density = 0.08f, .spacing = 2.5f, .clearance = 3.0f, .maxSlope = 35.0f});
    return rules;
}

std::vector<renderer::PlantInstance> PlaceBlock(const renderer::BiomeRules& rules, const renderer::GroundQuery& ground,
                                                u64 seed, i32 cells)
{
    std::vector<renderer::PlantInstance> all;
    for (i32 z = 0; z < cells; ++z)
    {
        for (i32 x = 0; x < cells; ++x)
        {
            const auto plants = renderer::PlaceCell({x, z}, seed, rules, ground);
            all.insert(all.end(), plants.begin(), plants.end());
        }
    }
    return all;
}

double Distance2(const renderer::PlantInstance& a, const renderer::PlantInstance& b)
{
    const double dx = a.position.x - b.position.x;
    const double dz = a.position.z - b.position.z;
    return dx * dx + dz * dz;
}

// A ground of two triangles from (x0, z0) to (x1, z1), rising along x by `slope` (tan), at height `base` at x0.
renderer::SceneDesc RampScene(float x0, float z0, float x1, float z1, float base, float slope)
{
    renderer::SceneDesc scene;
    renderer::Mesh mesh;
    mesh.name = "Ramp";
    auto vertex = [&](float x, float z)
    { return gpu::Vertex{{x, base + slope * (x - x0), z}, 0.0f, {0.0f, 1.0f, 0.0f}, 0.0f}; };
    mesh.vertices = {vertex(x0, z0), vertex(x1, z0), vertex(x1, z1), vertex(x0, z1)};
    mesh.indices = {0, 2, 1, 0, 3, 2};
    scene.meshes.push_back(mesh);
    scene.materials.push_back({.name = "Ground"});
    scene.instances.push_back({.name = "Ramp", .mesh = 0, .material = 0});
    return scene;
}

// Stand-in forms: species Oak (3 forms) and Hazel (2), each form clustered mesh 0 .. 4 in order, no meshes.
std::shared_ptr<renderer::VegetationLibrary> StandInLibrary(u32 materialBase)
{
    auto library = std::make_shared<renderer::VegetationLibrary>();
    u32 mesh = 0;
    for (const auto& [name, forms] : {std::pair{"Oak", 3u}, std::pair{"Hazel", 2u}})
    {
        renderer::VegetationLibrary::Species& species = library->species.emplace_back();
        species.name = name;
        for (u32 f = 0; f < forms; ++f)
        {
            species.forms.push_back({.name = std::format("{}_{:c}", name, char('A' + f)), .clusterMesh = mesh++});
        }
    }
    library->clusterMaterialBase = materialBase;
    return library;
}

// 512 m of the terrain scenes' world (Terrain.h) round the terrain_forest camera's wood: x 0 .. 512, z -960 .. -448.
std::shared_ptr<const renderer::Terrain> TestTerrain(u32 textureSize = 0)
{
    return renderer::MakeProceduralTerrain(
        {.windowX = 4096, .windowZ = 3136, .windowQuads = 512, .textureSize = textureSize});
}

bool SameInstances(const std::vector<renderer::ClusterInstance>& a, const std::vector<renderer::ClusterInstance>& b)
{
    return std::ranges::equal(a, b,
                              [](const renderer::ClusterInstance& x, const renderer::ClusterInstance& y)
                              {
                                  return x.name == y.name && x.mesh == y.mesh && x.materialBase == y.materialBase &&
                                         SameBits(x.transform, y.transform);
                              });
}

// Whether the graph's text (RenderGraph::DumpText) has a live pass of that name.
bool HasPass(const std::string& graph, std::string_view name)
{
    size_t at = 0;
    const std::string needle = "] " + std::string(name) + " (";
    while ((at = graph.find(needle, at)) != std::string::npos)
    {
        const size_t end = graph.find('\n', at);
        if (graph.substr(at, end - at).find("CULLED") == std::string::npos)
        {
            return true;
        }
        at = end;
    }
    return false;
}

} // namespace

TEST(Vegetation_PlacementIsAPureFunctionOfItsInputs)
{
    const renderer::BiomeRules rules = TestRules();
    const renderer::PlaneGround ground(2.0f);
    const auto a = renderer::PlaceCell({1, -2}, 7u, rules, ground);
    const auto b = renderer::PlaceCell({1, -2}, 7u, rules, ground);
    EXPECT(!a.empty() && a == b);
    // A cell placed after others, or alone, holds the same plants.
    (void)renderer::PlaceCell({0, 0}, 7u, rules, ground);
    EXPECT(renderer::PlaceCell({1, -2}, 7u, rules, ground) == a);
    // Another seed, other plants.
    EXPECT(renderer::PlaceCell({1, -2}, 8u, rules, ground) != a);
    for (const renderer::PlantInstance& p : a)
    {
        const float x0 = 64.0f;
        const float z0 = -128.0f;
        EXPECT(p.position.x >= x0 && p.position.x < x0 + 64.0f && p.position.z >= z0 && p.position.z < z0 + 64.0f);
        EXPECT(p.form < rules.species[p.species].forms);
        EXPECT(std::abs(p.position.y - (2.0f - rules.species[p.species].sink)) < 1e-5f);
        EXPECT(p.scale >= rules.species[p.species].minScale && p.scale <= rules.species[p.species].maxScale);
    }
}

TEST(Vegetation_SpacingAndClearanceHoldAcrossCells)
{
    const renderer::BiomeRules rules = TestRules();
    const renderer::PlaneGround ground;
    const auto plants = PlaceBlock(rules, ground, 11u, 3);
    u32 counts[2] = {0, 0};
    for (size_t i = 0; i < plants.size(); ++i)
    {
        ++counts[plants[i].species];
        for (size_t j = i + 1; j < plants.size(); ++j)
        {
            const renderer::PlantInstance& a = plants[i];
            const renderer::PlantInstance& b = plants[j];
            EXPECT(a.key != b.key); // no plant twice, though cells overlap in what they look at
            if (a.species == b.species)
            {
                const float spacing = rules.species[a.species].spacing;
                EXPECT(Distance2(a, b) >= spacing * spacing);
            }
            else
            {
                const float clearance = rules.species[1].clearance;
                EXPECT(Distance2(a, b) >= clearance * clearance);
            }
        }
    }
    // Thinned, but not to nothing: about the density Matern's process leaves (oaks: 1 - exp(-0.02 pi 64) over
    // pi 64 per square metre, some 0.0036; 3 x 3 cells of 64 m hold some 130).
    EXPECT(counts[0] > 80 && counts[0] < 200);
    EXPECT(counts[1] > 300);
}

TEST(Vegetation_DensitySlopeAndAltitudeRules)
{
    renderer::BiomeRules rules = TestRules();
    const renderer::PlaneGround ground;
    // A density map of 0 on the left half of the world.
    rules.density = [](u32, double x, double) { return x < 0.0 ? 0.0f : 1.0f; };
    for (const renderer::PlantInstance& p : PlaceBlock(rules, ground, 3u, 2))
    {
        EXPECT(p.position.x >= 0.0f);
    }
    const auto left = renderer::PlaceCell({-1, 0}, 3u, rules, ground);
    EXPECT(left.empty());
    // Patches: the land the map covers shrinks with `cover`.
    renderer::BiomeRules patchy = TestRules();
    patchy.species.resize(1);
    patchy.species[0].patchiness = 1.0f;
    patchy.species[0].patchSize = 40.0f;
    patchy.species[0].cover = 0.8f;
    const size_t wide = PlaceBlock(patchy, ground, 5u, 3).size();
    patchy.species[0].cover = 0.2f;
    const size_t narrow = PlaceBlock(patchy, ground, 5u, 3).size();
    EXPECT(narrow < wide);
    // A slope of 30 degrees: hazels (35) grow, oaks (25) do not.
    const renderer::SceneDesc ramp = RampScene(0.0f, 0.0f, 128.0f, 128.0f, 0.0f, std::tan(0.5236f));
    const renderer::MeshGround steep(ramp);
    const auto onRamp = PlaceBlock(TestRules(), steep, 9u, 2);
    EXPECT(!onRamp.empty());
    for (const renderer::PlantInstance& p : onRamp)
    {
        EXPECT(p.species == 1);
    }
    // Altitude: only below 20 m on a gentle ramp rising 0.1 per metre.
    renderer::BiomeRules low = TestRules();
    low.species[1].maxAltitude = 20.0f;
    const renderer::SceneDesc gentle = RampScene(0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 0.1f);
    const renderer::MeshGround rising(gentle);
    u32 hazels = 0;
    for (const renderer::PlantInstance& p : PlaceBlock(low, rising, 9u, 2))
    {
        hazels += p.species == 1 ? 1u : 0u;
        EXPECT(p.species != 1 || p.position.y + low.species[1].sink <= 20.0f + 1e-3f);
        EXPECT(p.species != 1 || p.position.x <= 200.0f + 1e-3f);
    }
    EXPECT(hazels > 0);
    // No ground (beyond the ramp's edge): nothing.
    EXPECT(renderer::PlaceCell({5, 5}, 9u, TestRules(), rising).empty());
}

TEST(Vegetation_MeshGroundFindsTheHighestTriangle)
{
    renderer::SceneDesc scene = RampScene(-10.0f, -10.0f, 10.0f, 10.0f, 1.0f, 0.5f);
    // A second, level floor below the ramp and a wall seen edge on from above.
    renderer::SceneDesc floor = RampScene(-20.0f, -20.0f, 20.0f, 20.0f, -3.0f, 0.0f);
    scene.meshes.push_back(floor.meshes[0]);
    scene.instances.push_back({.name = "Floor", .mesh = 1, .material = 0});
    renderer::Mesh wall;
    wall.vertices = {{{0.0f, -5.0f, -5.0f}, 0, {1, 0, 0}, 0},
                     {{0.0f, 9.0f, -5.0f}, 0, {1, 0, 0}, 0},
                     {{0.0f, 9.0f, 5.0f}, 0, {1, 0, 0}, 0}};
    wall.indices = {0, 1, 2};
    scene.meshes.push_back(wall);
    scene.instances.push_back({.name = "Wall", .mesh = 2, .material = 0});
    // Moved by its instance's transform: the ramp 2 m up.
    scene.instances[0].transform[1][3] = 2.0f;
    const renderer::MeshGround ground(scene);
    EXPECT(ground.TriangleCount() == 5);
    float height = 0.0f;
    renderer::float3 normal;
    EXPECT(ground.Sample(0.0f, 0.0f, height, normal));
    EXPECT(std::abs(height - (2.0f + 1.0f + 0.5f * 10.0f)) < 1e-4f); // the ramp at x = 0, raised
    const renderer::float3 expected = hlsl::normalize(renderer::float3(-0.5f, 1.0f, 0.0f));
    EXPECT(std::abs(normal.x - expected.x) < 1e-4f && std::abs(normal.y - expected.y) < 1e-4f);
    EXPECT(ground.Sample(15.0f, -15.0f, height, normal)); // beyond the ramp: the floor
    EXPECT(std::abs(height + 3.0f) < 1e-5f && normal.y > 0.999f);
    EXPECT(!ground.Sample(25.0f, 0.0f, height, normal));
    // Only the instances it is told to use.
    const renderer::MeshGround floorOnly(scene, [](const renderer::Instance& in) { return in.name == "Floor"; });
    EXPECT(floorOnly.Sample(0.0f, 0.0f, height, normal) && std::abs(height + 3.0f) < 1e-5f);
}

// The terrain's ground (TerrainGround): the terrain's own height and normal where it holds the point, none beyond.
TEST(Vegetation_TerrainGroundIsTheTerrains)
{
    const std::shared_ptr<const renderer::Terrain> terrain = TestTerrain();
    const renderer::TerrainGround ground(terrain);
    const double x0 = terrain->GetDesc().originX;
    const double z0 = terrain->GetDesc().originZ;
    const double size = terrain->Size();
    float height = 0.0f;
    renderer::float3 normal;
    for (const auto& [u, v] : {std::pair{0.1, 0.2}, std::pair{0.5, 0.5}, std::pair{0.93, 0.71}})
    {
        const double x = x0 + u * size;
        const double z = z0 + v * size;
        EXPECT(ground.Sample(x, z, height, normal));
        const renderer::float3 n = terrain->NormalAt(float(x), float(z));
        EXPECT(height == terrain->HeightAt(float(x), float(z)) && normal.x == n.x && normal.y == n.y &&
               normal.z == n.z);
    }
    EXPECT(!ground.Sample(x0 - 5.0, z0 + 10.0, height, normal));
    EXPECT(!ground.Sample(x0 + 10.0, z0 + size + 5.0, height, normal));
}

// Placement makes the same bits on every platform (positions in doubles, PortableMath's functions, one random draw a
// statement): a change shows as a new hash here (check that it is meant, then take it), and a platform that computes
// another one places other plants. On level ground (the draws, the patches' noise, the hard-core thinning), on the
// terrain (its heights and normals too), and the plants' clustered instances (their rotations).
TEST(Vegetation_PlacementIsTheSameEverywhere)
{
    renderer::BiomeRules rules = TestRules();
    for (renderer::SpeciesRule& species : rules.species)
    {
        species.patchSize = 40.0f;
        species.patchiness = 0.7f;
    }
    const auto hash = [](u64 h, const void* data, size_t bytes)
    {
        const u8* p = static_cast<const u8*>(data);
        for (size_t i = 0; i < bytes; ++i)
        {
            h = (h ^ p[i]) * 0x100000001b3ull;
        }
        return h;
    };
    const auto hashPlants = [&](u64 h, const std::vector<renderer::PlantInstance>& plants)
    {
        for (const renderer::PlantInstance& plant : plants)
        {
            const double position[3] = {plant.position.x, plant.position.y, plant.position.z};
            const u32 words[2] = {plant.species, plant.form};
            const float values[2] = {plant.yaw, plant.scale};
            h = hash(h, position, sizeof(position));
            h = hash(h, words, sizeof(words));
            h = hash(h, values, sizeof(values));
            h = hash(h, &plant.key, sizeof(plant.key));
        }
        return h;
    };
    const renderer::PlaneGround plane(2.0f);
    u64 level = 0xcbf29ce484222325ull;
    for (i32 z = -1; z <= 1; ++z)
    {
        for (i32 x = -1; x <= 1; ++x)
        {
            level = hashPlants(level, renderer::PlaceCell({x, z}, 11u, rules, plane));
        }
    }
    const std::shared_ptr<const renderer::Terrain> terrain = TestTerrain();
    const renderer::TerrainGround ground(terrain);
    const std::shared_ptr<renderer::VegetationLibrary> library = StandInLibrary(3);
    u64 onTerrain = 0xcbf29ce484222325ull;
    u64 instances = 0xcbf29ce484222325ull;
    size_t count = 0;
    for (i32 z = -13; z <= -11; ++z)
    {
        for (i32 x = 2; x <= 4; ++x)
        {
            const std::vector<renderer::PlantInstance> plants = renderer::PlaceCell({x, z}, 11u, rules, ground);
            onTerrain = hashPlants(onTerrain, plants);
            count += plants.size();
            for (const renderer::PlantInstance& plant : plants)
            {
                const std::optional<renderer::ClusterInstance> instance =
                    renderer::ClusteredPlant(*library, rules, plant, {256.0, 0.0, -768.0});
                EXPECT(instance.has_value());
                if (instance)
                {
                    instances = hash(instances, &instance->transform, sizeof(instance->transform));
                }
            }
        }
    }
    std::fprintf(stderr, "  placement: level %016llx, terrain %016llx, instances %016llx (%zu plants)\n",
                 static_cast<unsigned long long>(level), static_cast<unsigned long long>(onTerrain),
                 static_cast<unsigned long long>(instances), count);
    EXPECT(count > 100);
    EXPECT(level == 0x4c1a001cafb87c2eull);
    EXPECT(onTerrain == 0x50dea61a7810fa0dull);
    EXPECT(instances == 0xa27b580034ad44c2ull);
}

// A world's plants (VegetationCellSource) are a pure function of their cell: made again, the same instances. Each
// level's cells hold what one placement of every species over the same land holds of their species (hazels in level
// 0's cells of 64 m, oaks in level 1's of 128 m), as clustered instances of their forms relative to the cell's corner.
TEST(Vegetation_CellSourceSplitsThePlacementByLevel)
{
    const std::shared_ptr<const renderer::Terrain> terrain = TestTerrain();
    const auto ground = std::make_shared<renderer::TerrainGround>(terrain);
    const renderer::BiomeRules rules = TestRules();
    const renderer::VegetationCellSource source(StandInLibrary(7), rules, 5u, ground, {{1u}, {0u}}, 64.0);
    // 256 m in the terrain's middle: 4 x 4 cells of level 0, 2 x 2 of level 1.
    const i32 x0 = i32(std::floor((double(terrain->GetDesc().originX) + 128.0) / 128.0));
    const i32 z0 = i32(std::floor((double(terrain->GetDesc().originZ) + 128.0) / 128.0));
    std::vector<renderer::PlantInstance> split;
    u32 counts[2] = {0, 0};
    for (u32 level = 0; level < 2; ++level)
    {
        const i32 n = 4 >> level;
        const double size = std::ldexp(64.0, int(level));
        for (i32 z = 0; z < n; ++z)
        {
            for (i32 x = 0; x < n; ++x)
            {
                const renderer::WorldCell cell{level, (x0 << (1 - level)) + x, (z0 << (1 - level)) + z};
                const std::vector<renderer::PlantInstance> plants = source.Plants(cell);
                std::vector<renderer::ClusterInstance> a;
                std::vector<renderer::ClusterInstance> b;
                source.MakeCell(cell, a);
                source.MakeCell(cell, b);
                EXPECT(a.size() == plants.size() && SameInstances(a, b));
                for (size_t i = 0; i < std::min(a.size(), plants.size()); ++i)
                {
                    const renderer::PlantInstance& p = plants[i];
                    ++counts[p.species];
                    EXPECT(p.species == 1u - level);
                    EXPECT(a[i].mesh == (p.species == 0 ? 0u : 3u) + p.form && a[i].materialBase == 7u);
                    EXPECT(std::abs(double(a[i].transform[0][3]) - (p.position.x - double(cell.x) * size)) < 1e-4 &&
                           std::abs(double(a[i].transform[1][3]) - p.position.y) < 1e-4 &&
                           std::abs(double(a[i].transform[2][3]) - (p.position.z - double(cell.z) * size)) < 1e-4);
                }
                split.insert(split.end(), plants.begin(), plants.end());
            }
        }
    }
    EXPECT(counts[0] > 10 && counts[1] > 100);
    if (counts[0] <= 10 || counts[1] <= 100)
    {
        std::fprintf(stderr, "  %u oaks, %u hazels\n", counts[0], counts[1]);
    }
    std::vector<renderer::PlantInstance> whole;
    for (i32 z = 0; z < 4; ++z)
    {
        for (i32 x = 0; x < 4; ++x)
        {
            const std::vector<renderer::PlantInstance> plants =
                renderer::PlaceCell({2 * x0 + x, 2 * z0 + z}, 5u, rules, *ground);
            whole.insert(whole.end(), plants.begin(), plants.end());
        }
    }
    const auto byKey = [](const renderer::PlantInstance& a, const renderer::PlantInstance& b) { return a.key < b.key; };
    std::ranges::sort(split, byKey);
    std::ranges::sort(whole, byKey);
    EXPECT(split.size() == whole.size() && split == whole);
}

TEST(Vegetation_ForestSceneRenders)
{
    const std::optional<renderer::SceneDesc> forest = scenes::MakeBuiltinScene("forest");
    EXPECT(forest && renderer::Validate(*forest).empty());
    EXPECT(forest->sky.physical && forest->sky.sunElevation > 0.0f);
    // The forest and the one on the terrain are listed (Scene.h); its plain-instance twin is a test scene.
    for (const char* name : {"forest", "terrain_forest"})
    {
        EXPECT(!scenes::IsTestScene(name));
    }
    EXPECT(scenes::IsTestScene("forest_mesh"));
    // With the assets (fetch-scenes vegetation) every plant is a clustered instance of its form (forest_mesh: its
    // parts instances of the forms' meshes); without them, the meadow alone.
    renderer::VegetationLibrary library;
    renderer::SceneDesc probe;
    if (renderer::LoadVegetation(probe, library))
    {
        EXPECT(forest->clusterInstances.size() > 100 && forest->clusterGeometry);
        EXPECT(library.Find("Oak") && library.Find("Oak")->forms.size() == 3);
        EXPECT(library.Find("Hazel") && library.Find("Hazel")->forms.size() == 2);
        EXPECT(library.groundMaterial != ~0u && library.groundExtent > 0.1f);
        const std::optional<renderer::SceneDesc> meshes = scenes::MakeBuiltinScene("forest_mesh");
        EXPECT(meshes && renderer::Validate(*meshes).empty() && meshes->instances.size() > 100 &&
               meshes->clusterInstances.empty());
    }
    else
    {
        EXPECT(forest->instances.size() == 2 && forest->clusterInstances.empty()); // the ground and the plain beyond
    }
}

// A forest on a terrain (the terrain_forest scenes' make, with stand-in forms: a box each): its cells stream around
// the camera on the Null backend, the raster grass grows on the terrain's grass, and both go on through moves of the
// render origin, without validation errors.
TEST(Vegetation_TerrainForestStreamsHeadless)
{
    const std::shared_ptr<const renderer::Terrain> terrain = TestTerrain(64);
    renderer::SceneDesc desc;
    desc.name = "forest_on_terrain";
    desc.terrain = terrain;
    desc.materials.push_back({.name = "Ground", .baseColor = {0.1f, 0.15f, 0.05f}, .grass = 1.0f});
    desc.terrainMaterial = 0;
    desc.materials.push_back({.name = "Bark", .baseColor = {0.2f, 0.15f, 0.1f}});
    desc.sky = {.physical = true, .sunElevation = 30.0f, .sunAzimuth = 20.0f};
    const double size = terrain->Size();
    const renderer::float3 centre(float(double(terrain->GetDesc().originX) + 0.5 * size), 0.0f,
                                  float(double(terrain->GetDesc().originZ) + 0.5 * size));
    desc.camera.position = terrain->Drop(centre, 1.7f);
    desc.camera.pitch = -0.1f;
    std::vector<renderer::float3> positions;
    for (u32 i = 0; i < 8; ++i)
    {
        positions.push_back(renderer::float3((i & 1) ? 0.3f : -0.3f, (i & 2) ? 6.0f : 0.0f, (i & 4) ? 0.3f : -0.3f));
    }
    const std::vector<u32> indices = {0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5, 0, 1, 5, 0, 5, 4,
                                      2, 6, 7, 2, 7, 3, 0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6};
    desc.clusterGeometry =
        renderer::BuildClusterGeometry(5,
                                       [&](u32 i, std::vector<renderer::ClusterMeshPart>& parts)
                                       {
                                           parts.push_back({.positions = positions, .indices = indices, .material = 0});
                                           return std::format("Form{}", i);
                                       });
    auto world = std::make_shared<renderer::WorldDesc>();
    world->name = "forest";
    world->cellSize = 64.0;
    world->levels = {{.loadDistance = 64.0f, .maxInstancesPerCell = 512},
                     {.loadDistance = 128.0f, .maxInstancesPerCell = 512}};
    world->minCellX = i32(std::floor(double(terrain->GetDesc().originX) / 64.0));
    world->minCellZ = i32(std::floor(double(terrain->GetDesc().originZ) / 64.0));
    world->maxCellX = world->minCellX + i32(size / 64.0) + 1;
    world->maxCellZ = world->minCellZ + i32(size / 64.0) + 1;
    world->materialBase = std::vector<u32>(5, 1u);
    world->source = std::make_shared<renderer::VegetationCellSource>(StandInLibrary(1), TestRules(), 5u,
                                                                     std::make_shared<renderer::TerrainGround>(terrain),
                                                                     std::vector<std::vector<u32>>{{1u}, {0u}}, 64.0);
    desc.world = std::move(world);
    EXPECT(renderer::ValidateWorld(*desc.world, desc).empty() && renderer::Validate(desc).empty());

    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(
        *h.device, desc, renderer::ClusterSettings{.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    u32 moves = 0;
    const auto frame = [&]
    {
        moves += h.scene->FollowCamera(h.camera) ? 1u : 0u;
        const renderer::FrameResult r = h.Frame();
        EXPECT(r.validationErrors.empty());
        for (const std::string& e : r.validationErrors)
        {
            std::fprintf(stderr, "  %s\n", e.c_str());
        }
        return r;
    };
    for (int i = 0; i < 64 && (i < 4 || h.scene->IsStreamingClusters()); ++i)
    {
        frame();
    }
    renderer::FrameResult last = frame();
    const renderer::WorldStats s = h.scene->GetWorldStats();
    EXPECT(s.instances > 100 && s.cellsLoaded > 4 && !s.poolFull);
    if (s.instances <= 100 || s.cellsLoaded <= 4 || s.poolFull)
    {
        std::fprintf(stderr, "  %u instances in %u cells (%u pending, %u making), pool full %d\n", s.instances,
                     s.cellsLoaded, s.cellsPending, s.cellsMaking, s.poolFull ? 1 : 0);
    }
    EXPECT(HasPass(last.graphText, "Grass.Ground") && HasPass(last.graphText, "Grass.Blades"));
    // Through moves of the render origin (onto the world's grid at once, then to the world's zero, 750 m away, and back
    // to the grid): the cells stay, and the grass goes on.
    const renderer::WorldPosition eye = h.scene->RenderOrigin() + h.camera.position;
    const gpu::Collider wheel{.a = h.camera.position, .radius = 0.4f, .b = h.camera.position};
    h.scene->SetGroundPressers({&wheel, 1}); // it stands where it is until set again
    for (const double reach : {0.0, 600.0})
    {
        const u32 before = moves;
        h.scene->SetOriginReach(reach);
        last = frame();
        EXPECT(moves == before + 1);
        const renderer::WorldPosition now = h.scene->RenderOrigin() + h.camera.position;
        EXPECT(std::abs(now.x - eye.x) < 1e-3 && std::abs(now.z - eye.z) < 1e-3);
        const std::vector<gpu::Collider>& pressers = h.scene->Get().pressers;
        EXPECT(pressers.size() == 1 && hlsl::length(pressers[0].a - h.camera.position) < 1e-2f &&
               hlsl::length(pressers[0].b - h.camera.position) < 1e-2f);
        EXPECT(h.scene->GetWorldStats().instancesRemoved == 0);
        EXPECT(HasPass(last.graphText, "Grass.Blades"));
    }
    // Walking on: cells come in ahead.
    const u64 made = h.scene->GetWorldStats().totalCellsMade;
    for (int i = 0; i < 24; ++i)
    {
        h.camera.position.x += 4.0f;
        frame();
    }
    EXPECT(h.scene->GetWorldStats().totalCellsMade > made);
}

// The raster grass (pathtracer.grass) on the Null backend: its maps, culling and blades follow the rasterized first
// surface on a scene whose ground grows grass, validate, and stay away from scenes and settings without it. A walker
// keeps the dynamics stepping, so the trample map reads their colliders.
TEST(Vegetation_RasterGrassHeadless)
{
    renderer::SceneDesc desc = RampScene(-60.0f, -60.0f, 60.0f, 60.0f, 0.0f, 0.05f);
    desc.name = "meadow";
    desc.materials[0].baseColor = {0.1f, 0.15f, 0.05f};
    desc.materials[0].grass = 1.0f;
    desc.sky = {.physical = true, .sunElevation = 30.0f, .sunAzimuth = 20.0f};
    desc.camera.position = {0.0f, 1.7f, 0.0f};
    renderer::AddBalls(desc, 1);
    desc.dynamics.walker = true;
    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    const char* passes[] = {"Grass.Ground", "Grass.Wind",   "Grass.Trample", "Grass.Cull",
                            "Grass.Args",   "Grass.Blades", "Grass.Surfaces"};
    for (int i = 0; i < 2; ++i)
    {
        renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        for (const char* pass : passes)
        {
            EXPECT(HasPass(frame.graphText, pass));
        }
        EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'Grass.Blades'"));
        EXPECT(frame.graphText.find("read  Dynamics.Colliders") != std::string::npos);
        // The blades' groups load the group count through an SRV of the buffer their dispatch's arguments come from:
        // both states, or the debug layer reports a resource state mismatch.
        EXPECT(frame.graphText.find("read  Grass.Args as SRVGraphics|IndirectArgs") != std::string::npos);
        h.camera.position.x += 3.0f; // the maps scroll
    }
    EXPECT(h.runner->SetParameter("pathtracer.grass", "0"));
    renderer::FrameResult off = h.Frame();
    EXPECT(off.validationErrors.empty() && !HasPass(off.graphText, "Grass.Blades"));
    EXPECT(h.runner->SetParameter("pathtracer.grass", "1"));
    // A ground that grows none.
    desc.materials[0].grass = 0.0f;
    h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
    renderer::FrameResult bare = h.Frame();
    EXPECT(bare.validationErrors.empty() && !HasPass(bare.graphText, "Grass.Ground"));
    // Nor does the first surface's depth need anyone else to read it for the grass to: no occlusion culling, no
    // virtual shadow maps.
    desc.materials[0].grass = 1.0f;
    h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
    EXPECT(h.runner->SetParameter("pathtracer.rasterOcclusion", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.virtualShadows", "0"));
    renderer::FrameResult alone = h.Frame();
    EXPECT(alone.validationErrors.empty() && HasPass(alone.graphText, "Grass.Surfaces"));
}
