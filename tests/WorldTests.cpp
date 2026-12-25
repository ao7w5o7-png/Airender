// Worlds of cells (World.h, docs/architecture.md §8.29): the cells near a point and the instance pool's bound, the
// checks of a description, the prop world made the same every time, and a world streaming around the camera on the
// Null backend: cells come and go with the camera, a slot given back waits before another instance takes it, the
// render origin follows the camera (and the histories, the dynamics' bodies and the volumes follow it), the cells'
// HLODs (built, cached, shown in their instances' place far away) and small instances out of the TLAS, and no frame has
// validation errors.

#include "RefusedPipelines.h"
#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/World.h"
#include "air/scenes/PropWorld.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>

using namespace air;
using namespace airtest;

namespace
{

using float3 = hlsl::float3;

struct BoxMesh
{
    std::vector<float3> positions;
    std::vector<u32> indices;
};

// A closed box, `half` metres from its centre to its faces.
BoxMesh MakeBox(float half)
{
    BoxMesh m;
    for (u32 i = 0; i < 8; ++i)
    {
        m.positions.push_back(float3((i & 1) ? half : -half, (i & 2) ? half : -half, (i & 4) ? half : -half));
    }
    static constexpr u32 kFaces[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4},
                                         {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    for (const auto& q : kFaces)
    {
        m.indices.insert(m.indices.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
    }
    return m;
}

// A test world's cells: `perCell` boxes in a row across each cell (level 0 the small box, coarser levels the large).
class RowSource final : public renderer::WorldCellSource
{
public:
    RowSource(double cellSize, u32 perCell, float give = 0.0f) : mCellSize(cellSize), mPerCell(perCell), mGive(give) {}

    void MakeCell(const renderer::WorldCell& cell, std::vector<renderer::ClusterInstance>& instances) const override
    {
        const double size = std::ldexp(mCellSize, int(cell.level));
        for (u32 i = 0; i < mPerCell; ++i)
        {
            renderer::ClusterInstance instance;
            instance.mesh = cell.level == 0 ? 0 : 1;
            instance.transform[0][3] = float(size * (double(i) + 0.5) / double(mPerCell));
            instance.transform[1][3] = 0.1f;
            instance.transform[2][3] = float(size * 0.5);
            instance.sway = {.height = mGive > 0.0f ? 0.2f : 0.0f, .give = mGive};
            instances.push_back(instance);
        }
    }

private:
    double mCellSize;
    u32 mPerCell;
    float mGive; // how far the boxes yield to the wind
};

// The Cornell box in a world of boxes: cells of `cellSize` metres on two levels, loaded within `load0` and `load1`
// metres, `perCell` boxes each; `capacity` slots (0: the bound).
renderer::SceneDesc BoxWorld(double cellSize, float load0, float load1, u32 perCell, u32 capacity = 0)
{
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    const BoxMesh small = MakeBox(0.05f);
    const BoxMesh large = MakeBox(0.1f);
    desc.clusterGeometry = renderer::BuildClusterGeometry(
        2,
        [&](u32 i, std::vector<renderer::ClusterMeshPart>& parts)
        {
            const BoxMesh& m = i == 0 ? small : large;
            parts.push_back({.positions = m.positions, .indices = m.indices, .material = 0});
            return std::format("Box{}", i);
        });
    const u32 base = u32(desc.materials.size());
    desc.materials.push_back({.name = "Boxes"});
    auto world = std::make_shared<renderer::WorldDesc>();
    world->name = "boxes";
    world->cellSize = cellSize;
    world->levels = {{.loadDistance = load0, .maxInstancesPerCell = perCell},
                     {.loadDistance = load1, .maxInstancesPerCell = perCell}};
    world->minCellX = world->minCellZ = -64;
    world->maxCellX = world->maxCellZ = 64;
    world->materialBase = {base, base};
    world->instanceCapacity = capacity;
    world->source = std::make_shared<RowSource>(cellSize, perCell);
    desc.world = std::move(world);
    return desc;
}

// A sphere of `radius` metres: an octahedron's faces split `levels` times (8 x 4^levels triangles), so that its
// clusters have levels of detail.
BoxMesh MakeSphere(float radius, u32 levels)
{
    BoxMesh m;
    m.positions = {float3(1, 0, 0),  float3(-1, 0, 0), float3(0, 1, 0),
                   float3(0, -1, 0), float3(0, 0, 1),  float3(0, 0, -1)};
    m.indices = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
    for (u32 level = 0; level < levels; ++level)
    {
        std::vector<u32> split;
        std::map<std::pair<u32, u32>, u32> middles; // per edge its middle's vertex
        auto middle = [&](u32 a, u32 b)
        {
            const auto [at, added] = middles.try_emplace({std::min(a, b), std::max(a, b)}, u32(m.positions.size()));
            if (added)
            {
                m.positions.push_back(hlsl::normalize(m.positions[a] + m.positions[b]));
            }
            return at->second;
        };
        for (size_t t = 0; t < m.indices.size(); t += 3)
        {
            const u32 a = m.indices[t];
            const u32 b = m.indices[t + 1];
            const u32 c = m.indices[t + 2];
            const u32 ab = middle(a, b);
            const u32 bc = middle(b, c);
            const u32 ca = middle(c, a);
            split.insert(split.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
        }
        m.indices = std::move(split);
    }
    for (float3& p : m.positions)
    {
        p = p * radius;
    }
    return m;
}

// A world of spheres: level 1's cells (64 m) hold `perCell` spheres of 1 m (8192 triangles) with HLODs at `hlodError`
// metres (cached in `cache`; empty: not cached), level 0's (32 m) the small boxes; 4 x 4 level-1 cells.
renderer::SceneDesc SphereWorld(float hlodError, const std::filesystem::path& cache, float dropPixels = 1.0f,
                                u32 perCell = 6)
{
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    const BoxMesh box = MakeBox(0.05f);
    const BoxMesh sphere = MakeSphere(1.0f, 5);
    auto geometry = renderer::BuildClusterGeometry(
        2,
        [&](u32 i, std::vector<renderer::ClusterMeshPart>& parts)
        {
            const BoxMesh& m = i == 0 ? box : sphere;
            parts.push_back({.positions = m.positions, .indices = m.indices, .material = 0});
            return i == 0 ? std::string("Box") : std::string("Sphere");
        });
    const u32 base = u32(desc.materials.size());
    desc.materials.push_back({.name = "Spheres"});
    auto world = std::make_shared<renderer::WorldDesc>();
    world->name = "spheres";
    world->cellSize = 32.0;
    world->levels = {{.loadDistance = 40.0f, .maxInstancesPerCell = perCell},
                     {.loadDistance = 400.0f, .maxInstancesPerCell = perCell, .hlodError = hlodError}};
    world->minCellX = world->minCellZ = -4;
    world->maxCellX = world->maxCellZ = 4;
    world->materialBase = {base, base};
    world->dropPixels = dropPixels;
    world->source = std::make_shared<RowSource>(32.0, perCell);
    if (hlodError > 0.0f)
    {
        EXPECT(renderer::AddWorldHlods(*world, *geometry, cache, nullptr));
    }
    desc.clusterGeometry = std::move(geometry);
    desc.world = std::move(world);
    return desc;
}

// The triangles of a mesh's cut at an object-space error (ClusterSharedLevel's rule).
u64 CutTriangles(const renderer::ClusteredMesh& mesh, float error)
{
    u64 triangles = 0;
    for (const renderer::ClusterGroup& g : mesh.groups)
    {
        if (!(error < g.simplified.error))
        {
            continue;
        }
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const renderer::ClusterRecord& r = mesh.clusters[c];
            const float own = r.refined == gpu::kInvalidIndex ? 0.0f : mesh.groups[r.refined].simplified.error;
            triangles += own <= error ? r.triangleCount : 0u;
        }
    }
    return triangles;
}

renderer::WorldPosition At(const renderer::Camera& camera)
{
    return {camera.position.x, camera.position.y, camera.position.z};
}

// The cells of every level within its load distance of `p`.
u32 CellsWithinReach(const renderer::WorldDesc& world, const renderer::WorldPosition& p)
{
    u32 count = 0;
    std::vector<renderer::WorldCell> cells;
    for (u32 level = 0; level < world.levels.size(); ++level)
    {
        renderer::WorldCellsNear(world, level, p, double(world.levels[level].loadDistance), cells);
        count += u32(cells.size());
    }
    return count;
}

// A scene of a world on the Null device, rendered by the path tracer (in a partitioned TLAS: `partitionedTlas`; else
// refit `tlasRefits` times in a row at most).
struct WorldHarness
{
    explicit WorldHarness(renderer::SceneDesc desc, std::vector<std::string> features = {"raytracing"},
                          bool partitionedTlas = false, u32 tlasRefits = 0)
        : device(rhi::CreateDevice({.backend = rhi::Backend::Null}))
    {
        world = desc.world;
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        scene = std::make_unique<renderer::Scene>(*device, std::move(desc),
                                                  renderer::ClusterSettings{.geometryBytes = 8u << 20,
                                                                            .clasBytes = 8u << 20,
                                                                            .partitionedTlas = partitionedTlas,
                                                                            .tlasRefits = tlasRefits});
        runner = std::make_unique<renderer::FrameRunner>(
            *device, tasks,
            renderer::FrameRunnerDesc{.width = 32, .height = 18, .captureCommands = true, .captureGraph = true});
        for (const std::string& name : features)
        {
            EXPECT(runner->AddFeature(name, registry.Create(name)));
        }
        camera = scene->Desc().camera;
    }
    ~WorldHarness()
    {
        runner.reset();
        scene.reset();
        device->WaitIdle();
    }

    // A frame (the render origin following the camera, as aircli and the editor do); true when its graph updated
    // instance slots.
    bool Frame()
    {
        moved = scene->FollowCamera(camera);
        scene->Update();
        result = runner->RenderFrame(scene->Get(), camera);
        EXPECT(result.validationErrors.empty());
        for (const std::string& e : result.validationErrors)
        {
            std::fprintf(stderr, "  %s\n", e.c_str());
        }
        return result.graphText.find("] Clusters.UpdateInstances (") != std::string::npos;
    }

    // Frames until nothing streams any more; whether any updated instance slots.
    bool Settle(u32 most = 256)
    {
        bool updated = false;
        for (u32 frame = 0; frame < most && (frame < 4 || scene->IsStreamingClusters()); ++frame)
        {
            updated = Frame() || updated;
        }
        EXPECT(!scene->IsStreamingClusters());
        return updated;
    }

    std::unique_ptr<rhi::Device> device;
    TaskSystem tasks{2};
    std::shared_ptr<const renderer::WorldDesc> world;
    std::unique_ptr<renderer::Scene> scene;
    std::unique_ptr<renderer::FrameRunner> runner;
    renderer::Camera camera;
    renderer::FrameResult result; // the last frame's
    bool moved = false;           // the last frame moved the render origin
};

// Where the camera is in the description's coordinates.
renderer::WorldPosition Eye(const WorldHarness& h)
{
    return h.scene->RenderOrigin() + h.camera.position;
}

double ProbeGiStatus(const renderer::FrameRunner& runner, const char* key)
{
    const renderer::RenderFeature* feature = runner.FindFeature("probegi");
    const json::Value status = feature ? feature->GetStatus() : json::Value();
    const json::Value* value = status.Find(key);
    return value ? value->AsNumber(-1.0) : -1.0;
}

} // namespace

TEST(World_CellsNearAPointAndThePoolsBound)
{
    renderer::WorldDesc world;
    world.cellSize = 10.0;
    world.levels = {{.loadDistance = 15.0f, .maxInstancesPerCell = 4},
                    {.loadDistance = 40.0f, .maxInstancesPerCell = 2}};
    world.minCellX = world.minCellZ = -8;
    world.maxCellX = world.maxCellZ = 8;
    world.hysteresis = 1.25f;
    std::vector<renderer::WorldCell> cells;
    for (const renderer::WorldPosition p :
         {renderer::WorldPosition{5.0, 0.0, 5.0}, renderer::WorldPosition{-63.0, 0.0, 71.5},
          renderer::WorldPosition{-80.0, 3.0, -80.0}})
    {
        for (u32 level = 0; level < 2; ++level)
        {
            const double distance = world.levels[level].loadDistance;
            renderer::WorldCellsNear(world, level, p, distance, cells);
            // Brute force over the level's cells in the extent (level 1's cells are twice the size: [-4, 4)).
            const i32 lo = level == 0 ? -8 : -4;
            u32 expected = 0;
            for (i32 z = lo; z < -lo; ++z)
            {
                for (i32 x = lo; x < -lo; ++x)
                {
                    const renderer::WorldCell cell{level, x, z};
                    const bool near = renderer::WorldCellDistance(world, cell, p) <= distance;
                    expected += near ? 1 : 0;
                    EXPECT(near == (std::find(cells.begin(), cells.end(), cell) != cells.end()));
                }
            }
            EXPECT(cells.size() == expected);
            for (size_t i = 1; i < cells.size(); ++i) // nearest first
            {
                EXPECT(renderer::WorldCellDistance(world, cells[i - 1], p) <=
                       renderer::WorldCellDistance(world, cells[i], p));
            }
        }
    }
    renderer::WorldCellsNear(world, 0, {1000.0, 0.0, 0.0}, 15.0, cells);
    EXPECT(cells.empty());
    // Within the unload distance (load x 1.25) of any point lie at most (floor(2 x 18.75 / 10) + 2)^2 = 25 cells of
    // level 0 (4 instances each) and (floor(2 x 50 / 20) + 2)^2 = 49 of level 1 (2 each): 198 slots.
    EXPECT(world.InstanceCapacity() == 198);
    for (double x = -90.0; x <= 90.0; x += 3.7)
    {
        for (double z = -90.0; z <= 90.0; z += 4.3)
        {
            u32 slots = 0;
            for (u32 level = 0; level < 2; ++level)
            {
                renderer::WorldCellsNear(world, level, {x, 0.0, z}, world.levels[level].loadDistance * 1.25, cells);
                slots += u32(cells.size()) * world.levels[level].maxInstancesPerCell;
            }
            EXPECT(slots <= world.InstanceCapacity());
        }
    }
    world.instanceCapacity = 99;
    EXPECT(world.InstanceCapacity() == 99);
}

TEST(World_ValidateNamesTheProblem)
{
    const renderer::SceneDesc good = BoxWorld(1.0, 1.5f, 3.0f, 4);
    EXPECT(renderer::Validate(good).empty() && renderer::ValidateWorld(*good.world, good).empty());
    auto broken = [&](auto change)
    {
        renderer::WorldDesc world = *good.world;
        change(world);
        return renderer::ValidateWorld(world, good);
    };
    EXPECT(!broken([](renderer::WorldDesc& w) { w.source.reset(); }).empty());
    EXPECT(!broken([](renderer::WorldDesc& w) { w.levels.clear(); }).empty());
    EXPECT(!broken([](renderer::WorldDesc& w) { w.maxCellX = w.minCellX; }).empty());
    EXPECT(!broken([](renderer::WorldDesc& w) { w.hysteresis = 0.5f; }).empty());
    EXPECT(!broken([](renderer::WorldDesc& w) { w.materialBase.pop_back(); }).empty());
    EXPECT(!broken([&](renderer::WorldDesc& w) { w.materialBase[1] = u32(good.materials.size()); }).empty());
    EXPECT(!broken([](renderer::WorldDesc& w) { w.materialBase = {gpu::kInvalidIndex, gpu::kInvalidIndex}; }).empty());
}

// The prop world's meshes and cells come out the same every time (the cells on any thread, in any order), within
// their levels' bounds, and the village the camera looks over is there. (Its HLODs:
// World_HlodsMergeTheCellsCoarseLevels on a world of spheres, Scene_BuiltinScenesValidateAndRender on the prop world.)
TEST(World_PropWorldIsTheSameEveryTime)
{
    const scenes::PropWorldOptions options{.sizeKm = 2.0f, .detail = 0.2f, .hlod = false};
    const renderer::SceneDesc a = scenes::MakePropWorld(options);
    const renderer::SceneDesc b = scenes::MakePropWorld(options);
    EXPECT(renderer::Validate(a).empty());
    EXPECT(a.world && renderer::ValidateWorld(*a.world, a).empty());
    EXPECT(a.clusterGeometry->meshes.size() == b.clusterGeometry->meshes.size());
    for (size_t m = 0; m < a.clusterGeometry->meshes.size(); ++m)
    {
        EXPECT(a.clusterGeometry->meshes[m].originalTriangles == b.clusterGeometry->meshes[m].originalTriangles);
        EXPECT(a.clusterGeometry->meshes[m].originalTriangles > 0);
    }
    const renderer::WorldDesc& world = *a.world;
    const renderer::WorldPosition camera = At(a.camera);
    std::vector<renderer::WorldCell> cells;
    std::vector<renderer::ClusterInstance> first;
    std::vector<renderer::ClusterInstance> second;
    u32 instances = 0;
    for (u32 level = 0; level < world.levels.size(); ++level)
    {
        renderer::WorldCellsNear(world, level, camera, world.levels[level].loadDistance, cells);
        EXPECT(!cells.empty());
        for (const renderer::WorldCell& cell : cells)
        {
            first.clear();
            second.clear();
            world.source->MakeCell(cell, first);
            b.world->source->MakeCell(cell, second);
            EXPECT(first.size() == second.size() && first.size() <= world.levels[level].maxInstancesPerCell);
            for (size_t i = 0; i < std::min(first.size(), second.size()); ++i)
            {
                EXPECT(first[i].mesh == second[i].mesh && SameBits(first[i].transform, second[i].transform));
                EXPECT(first[i].mesh < world.materialBase.size());
            }
            instances += u32(first.size());
        }
    }
    EXPECT(instances > 100);
    // The camera stands in a village: houses within 60 m of it.
    renderer::SceneDesc flat = scenes::MakePropWorld(options);
    renderer::FlattenWorld(flat, camera);
    EXPECT(!flat.world && renderer::Validate(flat).empty());
    EXPECT(flat.clusterInstances.size() == instances);
    u32 houses = 0;
    for (const renderer::ClusterInstance& instance : flat.clusterInstances)
    {
        const float dx = instance.transform[0][3] - a.camera.position.x;
        const float dz = instance.transform[2][3] - a.camera.position.z;
        const bool house = a.clusterGeometry->meshes[instance.mesh].name.starts_with("House");
        houses += house && dx * dx + dz * dz < 60.0f * 60.0f ? 1 : 0;
    }
    EXPECT(houses >= 5);
}

// A world streams around the camera: every cell within reach comes in (on background tasks, its instances in slots
// of the clustered instance tables), a still camera changes nothing, and a camera gone elsewhere drops what it left.
TEST(World_StreamsAroundTheCameraHeadless)
{
    WorldHarness h(BoxWorld(1.0, 1.5f, 3.0f, 4));
    EXPECT(h.Settle());
    renderer::WorldStats s = h.scene->GetWorldStats();
    EXPECT(s.cellsLoaded == CellsWithinReach(*h.world, At(h.camera)) && s.cellsPending == 0 && s.cellsMaking == 0);
    EXPECT(s.instances == s.cellsLoaded * 4 && s.instances <= s.instanceCapacity && !s.poolFull);
    EXPECT(s.totalCellsMade == s.cellsLoaded && s.totalCellsDropped == 0);
    // Still: no slot changes hands.
    EXPECT(!h.Frame() && !h.Frame());
    EXPECT(h.scene->GetWorldStats().instancesAdded == 0 && h.scene->GetWorldStats().instancesRemoved == 0);
    // 20 m on: every cell it held is past the unload distance.
    const u32 before = s.instances;
    h.camera.position.x += 20.0f;
    EXPECT(h.Frame());
    s = h.scene->GetWorldStats();
    EXPECT(s.instancesRemoved == before && s.cellsDropped > 0);
    h.Settle();
    s = h.scene->GetWorldStats();
    EXPECT(s.cellsLoaded == CellsWithinReach(*h.world, At(h.camera)) && s.instances == s.cellsLoaded * 4);
    EXPECT(s.totalCellsDropped > 0);
    // A step within the hysteresis keeps what it has: cells come in ahead, none go behind.
    const u64 dropped = s.totalCellsDropped;
    h.camera.position.x += 0.3f;
    h.Settle();
    s = h.scene->GetWorldStats();
    EXPECT(s.totalCellsDropped == dropped && s.cellsLoaded >= CellsWithinReach(*h.world, At(h.camera)));
}

// Plants that sway may come with a world's cells alone: the wind's map is there once the first of them is.
TEST(World_PlantsOfTheCellsSwayHeadless)
{
    for (const float give : {0.0f, 0.02f})
    {
        renderer::SceneDesc desc = BoxWorld(1.0, 1.5f, 3.0f, 4);
        auto world = std::make_shared<renderer::WorldDesc>(*desc.world);
        world->source = std::make_shared<RowSource>(1.0, 4, give);
        desc.world = std::move(world);
        WorldHarness h(std::move(desc));
        EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
        EXPECT(h.runner->SetParameter("raytracing.hybrid", "1"));
        h.Settle();
        h.Frame();
        EXPECT(h.scene->Get().streamedPlantsSway == (give > 0.0f));
        EXPECT((h.result.graphText.find("] Grass.Wind (") != std::string::npos) == (give > 0.0f));
    }
}

// A refit keeps which TLAS instances are inactive (rhi::CommandList::BuildTlasFromBuffer): with refits
// (ClusterSettings::tlasRefits), a frame whose instances came, went or were hidden (it updates instance slots) builds
// the TLAS anew, and the frames between that only moved the camera refit it.
TEST(World_InstancesThatComeOrGoBuildTheTlasAnewHeadless)
{
    WorldHarness h(BoxWorld(1.0, 1.5f, 3.0f, 4), {"raytracing"}, false, 8);
    EXPECT(h.Settle());
    u32 updates = 0;
    u32 refits = 0;
    for (u32 frame = 0; frame < 96; ++frame)
    {
        h.camera.position.x += 0.05f;
        const bool updated = h.Frame();
        const std::string builds = airtest::TlasBuilds(h.result.commands);
        EXPECT(builds.size() <= 1);
        EXPECT(!updated || builds == "B");
        EXPECT((builds == "R") == h.scene->GetClusterStats().tlasRefit);
        updates += updated ? 1u : 0u;
        refits += builds == "R" ? 1u : 0u;
    }
    EXPECT(updates > 0 && refits > 0);
}

// A slot an instance gave back is kept from others for ClusterScene::kSlotQuarantine frames (the histories that name
// instances by index, ReSTIR's, must not find another instance there): with slots for one place only, the cells of
// the next wait until the quarantine is over.
TEST(World_SlotsGivenBackWaitBeforeReuseHeadless)
{
    renderer::SceneDesc probe = BoxWorld(1.0, 1.5f, 3.0f, 4);
    const u32 needed = CellsWithinReach(*probe.world, At(probe.camera)) * 4;
    WorldHarness h(BoxWorld(1.0, 1.5f, 3.0f, 4, needed));
    h.Settle();
    EXPECT(h.scene->GetWorldStats().instances == needed);
    h.camera.position.x += 20.0f; // as many cells there: the same position within a cell
    EXPECT(CellsWithinReach(*h.world, At(h.camera)) * 4 == needed);
    h.Frame(); // gives every slot back
    EXPECT(h.scene->GetWorldStats().instances == 0);
    u32 waited = 1;
    for (u32 frame = 0; frame < 64 && h.scene->GetWorldStats().instances == 0; ++frame)
    {
        h.Frame();
        waited += h.scene->GetWorldStats().instances == 0 ? 1 : 0;
        EXPECT(h.scene->GetWorldStats().instances == 0 || h.scene->GetWorldStats().instancesAdded > 0);
    }
    EXPECT(waited == 32); // ClusterScene::kSlotQuarantine frames
    h.Settle();
    EXPECT(h.scene->GetWorldStats().instances == needed);
}

// The render origin (docs/architecture.md §8.29): a world 50 km from the world's zero is seen from the point of the
// world's 1024 m grid nearest the camera, which follows the camera once it is farther than the reach; the camera stays
// where it was in the world, the cells stay in, and a scene without a world keeps its origin.
TEST(World_RenderOriginFollowsTheCameraHeadless)
{
    renderer::SceneDesc desc = BoxWorld(32.0, 48.0f, 96.0f, 4); // 4 km across
    desc.origin = {50000.3, 0.0, -20000.7};
    WorldHarness h(std::move(desc));
    const renderer::WorldPosition start = Eye(h);
    EXPECT(h.scene->FollowCamera(h.camera)); // onto the grid
    const renderer::WorldPosition origin = h.scene->Get().origin;
    EXPECT(std::fmod(origin.x, renderer::Scene::kOriginStep) == 0.0 && origin.y == 0.0 &&
           std::fmod(origin.z, renderer::Scene::kOriginStep) == 0.0);
    EXPECT(std::abs(origin.x - (50000.3 + start.x)) <= 512.0 && std::abs(origin.z - (-20000.7 + start.z)) <= 512.0);
    EXPECT(std::abs(Eye(h).x - start.x) < 1e-3 && std::abs(Eye(h).y - start.y) < 1e-3 &&
           std::abs(Eye(h).z - start.z) < 1e-3);
    EXPECT(!h.scene->FollowCamera(h.camera));
    h.Settle();
    renderer::WorldStats s = h.scene->GetWorldStats();
    EXPECT(s.cellsLoaded == CellsWithinReach(*h.world, Eye(h)) && s.instances == s.cellsLoaded * 4);

    // Just short of the reach and just past it: the origin moves by a step of the grid, the camera back by as much,
    // and no cell comes or goes (the move only writes the instances' transforms again).
    const double z = h.camera.position.z;
    h.camera.position.x = float(std::sqrt(1023.99 * 1023.99 - z * z));
    h.Settle();
    EXPECT(!h.moved);
    const renderer::WorldPosition before = Eye(h);
    const u32 instances = h.scene->GetWorldStats().instances;
    h.camera.position.x += 0.02f;
    EXPECT(h.Frame() && h.moved);
    // The step is no motion of the camera's to the streaming's requests (ClusterSettings::motionLod): 2 cm, times
    // 0.125.
    EXPECT(std::abs(h.scene->GetClusterStats().motionError - 0.02f * 0.125f) < 1e-3f);
    const renderer::WorldPosition step = h.scene->Get().origin - origin;
    EXPECT(step.x == renderer::Scene::kOriginStep && step.y == 0.0 && step.z == 0.0);
    EXPECT(std::abs(Eye(h).x - (before.x + 0.02)) < 1e-3 && std::abs(Eye(h).z - before.z) < 1e-3 &&
           std::hypot(h.camera.position.x, h.camera.position.z) < 724.0f);
    s = h.scene->GetWorldStats();
    EXPECT(s.instancesAdded == 0 && s.instancesRemoved == 0 && s.instances == instances);
    EXPECT(!h.Frame() && !h.moved); // and then nothing changes
    // Reach 0: the GPU sees the world's coordinates (50 km off: what a float keeps there, for comparison), the camera
    // where it was.
    const renderer::WorldPosition kept = Eye(h);
    h.scene->SetOriginReach(0.0);
    EXPECT(h.Frame() && h.moved);
    EXPECT(h.scene->Get().origin == renderer::WorldPosition{});
    EXPECT(std::abs(Eye(h).x - kept.x) < 0.01 && std::abs(Eye(h).z - kept.z) < 0.01);
    EXPECT(std::abs(double(h.camera.position.x) - (50000.3 + kept.x)) < 0.01 &&
           std::abs(double(h.camera.position.z) - (-20000.7 + kept.z)) < 0.01);

    // A scene without a world keeps its origin.
    Headless plain({"raytracing"});
    renderer::Camera far = plain.camera;
    far.position.x += 5000.0f;
    EXPECT(!plain.scene->FollowCamera(far) && far.position.x == plain.camera.position.x + 5000.0f);
}

// A partitioned TLAS (docs/architecture.md §8.29): a partition for every cell a world may hold at once, which a cell
// takes with its first instance and gives back as it goes; the frames that change instances (cells in or out, the
// render origin's move) change the TLAS in place, and a still camera keeps it.
TEST(World_CellsTakePartitionsHeadless)
{
    renderer::SceneDesc desc = BoxWorld(32.0, 48.0f, 96.0f, 4);
    desc.origin = {50000.3, 0.0, -20000.7};
    const u32 cells = desc.world->CellCapacity();
    EXPECT(cells > 0 && cells <= desc.world->InstanceCapacity());
    WorldHarness h(std::move(desc), {"raytracing"}, true);
    EXPECT(h.scene->GetClusterStats().tlasPartitions >= cells);
    const auto has = [&](const char* pass) { return h.result.graphText.find(pass) != std::string::npos; };
    bool updated = false; // the first frame whose cells came in (they are made in the background)
    for (u32 frame = 0; frame < 64 && !updated; ++frame)
    {
        updated = h.Frame();
    }
    EXPECT(updated && has("] Clusters.TlasOps (") && has("] Clusters.BuildTlas (") && !has("] Clusters.Instances ("));
    h.Settle();
    renderer::WorldStats s = h.scene->GetWorldStats();
    EXPECT(s.cellsLoaded == CellsWithinReach(*h.world, Eye(h)) && s.cellsLoaded <= cells && !s.poolFull);
    EXPECT(!h.Frame() && !has("] Clusters.BuildTlas (")); // still: the TLAS is kept
    // 400 m on, twice: every cell goes, others come and take the partitions given back.
    for (int k = 0; k < 2; ++k)
    {
        h.camera.position.z += 400.0f;
        EXPECT(h.Frame() && has("] Clusters.BuildTlas ("));
        EXPECT(h.scene->GetWorldStats().cellsDropped > 0);
        h.Settle();
        s = h.scene->GetWorldStats();
        EXPECT(s.cellsLoaded == CellsWithinReach(*h.world, Eye(h)) && s.instances == s.cellsLoaded * 4);
    }
    // Past the reach: the render origin's move writes every instance again (the camera is within 724 m of the origin
    // after a move, within 1024 m without).
    const float z = h.camera.position.z;
    h.camera.position.x = std::sqrt(1024.5f * 1024.5f - z * z);
    EXPECT(h.Frame() && h.moved && has("] Clusters.TlasOps ("));
    h.Settle();
    s = h.scene->GetWorldStats();
    EXPECT(s.cellsLoaded == CellsWithinReach(*h.world, Eye(h)) && s.instances == s.cellsLoaded * 4);
}

// The histories follow a moving render origin: the probe GI's voxel cascades keep their voxels (1024 m is a whole
// number of every cascade's 128 voxels of 5 cm and more), and start again where the step is none of their voxels.
TEST(World_RenderOriginKeepsTheHistoriesHeadless)
{
    for (const char* voxelSize : {"0.05", "0.07"})
    {
        renderer::SceneDesc desc = BoxWorld(32.0, 48.0f, 96.0f, 4);
        desc.camera.position = {-500.0f, 1.0f, 0.0f}; // the origin at the world's zero, the grid point nearest
        WorldHarness h(std::move(desc), {"raytracing", "probegi"});
        EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
        EXPECT(h.runner->SetParameter("probegi.voxelSize", voxelSize));
        h.Settle();
        // Just short of the reach, where every cascade is centred on the camera to a fifth of its voxels (a step's
        // own motion moves none of them).
        h.camera.position.x = -1023.99f;
        h.Settle();
        for (u32 frame = 0; frame < 8; ++frame) // the coarser cascades built, one a frame
        {
            h.Frame();
        }
        EXPECT(!h.moved && !ContainsLine(h.result.commands, "ProbeGi.Voxelize["));
        const double rebuilds = ProbeGiStatus(*h.runner, "rebuilds");
        EXPECT(rebuilds >= 6.0);
        h.camera.position.x -= 0.02f;
        h.Frame();
        EXPECT(h.moved && h.result.validationErrors.empty());
        const bool kept = voxelSize[3] == '5';
        EXPECT(ContainsLine(h.result.commands, "ProbeGi.Voxelize[") != kept);
        EXPECT((ProbeGiStatus(*h.runner, "rebuilds") == rebuilds) == kept);
    }
}

// The virtual shadow maps (docs/architecture.md §8.32) in a world: the render origin's move keeps their pages (the
// anchors they were rendered from shifted, VirtualShadow.Shift; nothing starts again), the cells' instances
// that begin or stop casting make the pages under them dirty (VirtualShadow.Casting), and a still camera's
// frames come to add no passes again after either.
TEST(World_VirtualShadowsFollowTheOriginAndTheCellsHeadless)
{
    renderer::SceneDesc desc = BoxWorld(32.0, 48.0f, 96.0f, 4);
    desc.camera.position = {-500.0f, 1.0f, 0.0f};
    desc.sky.physical = true; // a sun
    desc.sky.sunElevation = 50.0f;
    WorldHarness h(std::move(desc));
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
    EXPECT(h.runner->SetParameter("raytracing.virtualShadows", "1"));
    auto has = [&](std::string_view pass)
    {
        const size_t at = h.result.graphText.find("] " + std::string(pass) + " (");
        return at != std::string::npos &&
               h.result.graphText.substr(at, h.result.graphText.find('\n', at) - at).find("CULLED") ==
                   std::string::npos;
    };
    auto settleIdle = [&]
    {
        for (u32 frame = 0; frame < 32 && has("VirtualShadow.Mark"); ++frame)
        {
            h.Frame();
            EXPECT(!has("VirtualShadow.Reset"));
        }
        EXPECT(!has("VirtualShadow.Mark"));
    };
    h.Settle(); // the origin at the world's zero, the grid point nearest
    h.camera.position.x = -1023.99f;
    h.Settle();
    settleIdle();
    // Across the reach: the origin moves, the pages stay.
    h.camera.position.x -= 0.02f;
    h.Frame();
    EXPECT(h.moved);
    EXPECT(has("VirtualShadow.Shift"));
    EXPECT(!has("VirtualShadow.Reset"));
    settleIdle();
    EXPECT(!has("VirtualShadow.Shift"));
    // A walk through the cells: those it reaches and leaves change what casts.
    bool casting = false;
    for (u32 frame = 0; frame < 24; ++frame)
    {
        h.camera.position.z += 4.0f;
        h.Frame();
        casting = casting || has("VirtualShadow.Casting");
        EXPECT(!has("VirtualShadow.Reset"));
    }
    EXPECT(casting);
    h.Settle();
    settleIdle();
    EXPECT(!has("VirtualShadow.Casting"));
}

// The cells' HLODs (docs/architecture.md §8.29): every instance's cut at the level's error merged into one clustered
// mesh per cell, whose errors are raised by that error, its switch bounds around the instances' finer groups; cached in
// a file of their own and read back the same.
TEST(World_HlodsMergeTheCellsCoarseLevels)
{
    const std::filesystem::path cache = std::filesystem::temp_directory_path() / "air_world_hlod_test.hlod";
    std::filesystem::remove(cache);
    const float error = 0.05f;
    const renderer::SceneDesc a = SphereWorld(error, cache);
    const renderer::WorldDesc& world = *a.world;
    EXPECT(renderer::ValidateWorld(world, a).empty());
    EXPECT(world.hlodSummary.built && world.hlodSummary.meshes == 16 && world.hlods.size() == 16);
    EXPECT(world.hlodSummary.instances == 16 * 6 && std::filesystem::exists(cache));
    const renderer::ClusterGeometry& geometry = *a.clusterGeometry;
    EXPECT(geometry.meshes.size() == 2 + 16 && world.materialBase.size() == geometry.meshes.size());
    // A sphere's cut at the error: coarser than the sphere.
    const u64 cut = CutTriangles(geometry.meshes[1], error);
    EXPECT(cut > 0 && cut < 8192);
    for (const renderer::WorldHlod& h : world.hlods)
    {
        EXPECT(h.cell.level == 1 && h.mesh >= 2 && h.error == error && world.materialBase[h.mesh] == 0);
        const renderer::ClusteredMesh& m = geometry.meshes[h.mesh];
        EXPECT(m.originalTriangles == 6 * cut); // the six spheres' cuts
        EXPECT(m.partMaterials.size() == 1 && m.partMaterials[0] == a.materials.size() - 1);
        for (const renderer::ClusterGroup& g : m.groups)
        {
            EXPECT(g.IsCoarsest() || g.simplified.error >= error);
        }
        // Around the spheres (a row along x at y 0.1, half way along z, in the cell's coordinates).
        EXPECT(h.boundsMin.x < 64.0f / 12.0f - 0.99f && h.boundsMax.x > 64.0f * 11.0f / 12.0f + 0.99f);
        EXPECT(h.boundsMin.y < -0.89f && h.boundsMax.y > 1.09f && h.boundsMin.z < 31.01f && h.boundsMax.z > 32.99f);
    }
    // Read back: the same meshes and geometry, not built again.
    const renderer::SceneDesc b = SphereWorld(error, cache);
    EXPECT(!b.world->hlodSummary.built && b.world->hlods.size() == world.hlods.size());
    for (size_t i = 0; i < std::min(world.hlods.size(), b.world->hlods.size()); ++i)
    {
        const renderer::WorldHlod& x = world.hlods[i];
        const renderer::WorldHlod& y = b.world->hlods[i];
        EXPECT(x.cell == y.cell && x.mesh == y.mesh && x.error == y.error);
        const renderer::ClusteredMesh& m = geometry.meshes[x.mesh];
        const renderer::ClusteredMesh& n = b.clusterGeometry->meshes[y.mesh];
        EXPECT(m.name == n.name && m.partMaterials == n.partMaterials && m.groups == n.groups &&
               m.clusters == n.clusters && m.parents == n.parents && m.nodes == n.nodes && m.roots == n.roots &&
               m.fine == n.fine && m.originalTriangles == n.originalTriangles);
        for (size_t g = 0; g < std::min(m.groups.size(), n.groups.size()); ++g)
        {
            EXPECT(
                std::ranges::equal(geometry.GroupGeometry(m.groups[g]), b.clusterGeometry->GroupGeometry(n.groups[g])));
        }
    }
    // Made from other instances (another error): built again.
    EXPECT(SphereWorld(0.1f, cache).world->hlodSummary.built);
    std::filesystem::remove(cache);
}

// A cell shows its HLOD in its instances' place where every one of them would pick a cut at least as coarse as the
// HLOD's finest (at 18 lines a pixel is 2.3 degrees: 0.05 m is fine enough from some 1.4 m on), and its instances near
// them; in a TLAS built anew and in a partitioned one.
TEST(World_HlodsTakeTheirCellsPlaceHeadless)
{
    for (const bool partitioned : {false, true})
    {
        WorldHarness h(SphereWorld(0.05f, {}, 0.0f), {"raytracing"}, partitioned);
        // Among the spheres of the level-1 cell (0, 0): the 15 other cells show their HLODs.
        h.camera.position = {32.0f, 0.5f, 31.0f};
        h.Settle();
        renderer::WorldStats s = h.scene->GetWorldStats();
        EXPECT(s.hlods == 15 && s.instancesHidden == 15 * 6 && s.instancesDropped == 0 && !s.poolFull);
        EXPECT(s.instancesTraced == s.instances - s.instancesHidden); // (the HLODs' own instances among them)
        // From 300 m up, all 16.
        h.camera.position.y = 300.0f;
        h.Settle();
        s = h.scene->GetWorldStats();
        EXPECT(s.hlods == 16 && s.instancesHidden == 16 * 6);
        // Back among the spheres: theirs again.
        h.camera.position.y = 0.5f;
        h.Settle();
        EXPECT(h.scene->GetWorldStats().hlods == 15);
    }
}

// Instances smaller than dropPixels (each against its own threshold up to twice that) leave the TLAS: at 4 pixels of 18
// lines a sphere (1.7 m bounding radius) leaves from 11 - 22 m on, a box (9 cm) from about 1 m on.
TEST(World_SmallInstancesLeaveTheTlasHeadless)
{
    WorldHarness h(SphereWorld(0.0f, {}, 4.0f));
    h.camera.position = {32.0f, 0.5f, 31.0f};
    h.Settle();
    renderer::WorldStats s = h.scene->GetWorldStats();
    EXPECT(s.hlods == 0 && s.instancesDropped > 0 && s.instancesDropped < s.instances);
    EXPECT(s.instancesTraced == s.instances - s.instancesDropped);
    // From 300 m up every one is out; back down, the near ones are in again.
    h.camera.position.y = 300.0f;
    h.Settle();
    s = h.scene->GetWorldStats();
    EXPECT(s.instances > 0 && s.instancesDropped == s.instances && s.instancesTraced == 0);
    h.camera.position.y = 0.5f;
    h.Settle();
    EXPECT(h.scene->GetWorldStats().instancesTraced > 0);
    // dropPixels 0: none leaves.
    WorldHarness all(SphereWorld(0.0f, {}, 0.0f));
    all.camera.position = {32.0f, 300.0f, 31.0f};
    all.Settle();
    s = all.scene->GetWorldStats();
    EXPECT(s.instances > 0 && s.instancesDropped == 0);
}

// The render origin moves before the scene the leaves lie on is there (a camera that starts far out): that frame moves
// them with it and does nothing else, and they are put down once the ground has come, all of them.
TEST(World_RenderOriginMovesBodiesBeforeTheirGroundIsThere)
{
    renderer::SceneDesc desc = BoxWorld(32.0, 48.0f, 96.0f, 4);
    renderer::ScatterLeaves(desc, renderer::MakeLeafKinds(desc), {0.0f, 1.5f, 0.0f}, 0.8f, 50, 3);
    desc.camera.position.x = 1100.0f;
    WorldHarness h(std::move(desc));
    h.Frame();
    EXPECT(h.moved && airtest::CountLines(h.result.commands, "SetPipeline pipeline 'Dynamics.Shift'") == 1);
    EXPECT(airtest::CountLines(h.result.commands, "SetPipeline pipeline 'Dynamics.ShiftBodies'") == 1);
    EXPECT(airtest::CountLines(h.result.commands, "SetPipeline pipeline 'Particles.Bodies'") == 0);
    EXPECT(h.scene->GetParticleStats().stepped == 0);
    u32 stepped = 0;
    for (u32 frame = 0; frame < 300 && stepped == 0; ++frame)
    {
        h.Frame();
        stepped = h.scene->GetParticleStats().stepped;
        EXPECT(airtest::CountLines(h.result.commands, "SetPipeline pipeline 'Dynamics.ShiftBodies'") == 0);
    }
    EXPECT(stepped == 50);
}

// A pipeline the driver refuses in a world whose render origin moves in its first frame: the bodies lie where the CPU
// places them, or the scene stays as it was loaded.
TEST(World_RefusedPipelinesHeadless)
{
    const std::vector<const char*> scene = {"ClusterOperation", "BuildTlasFromBuffer"};
    airtest::refused::Check({.scene =
                                 []
                             {
                                 renderer::SceneDesc desc = BoxWorld(32.0, 48.0f, 96.0f, 4);
                                 renderer::ScatterLeaves(desc, renderer::MakeLeafKinds(desc), {0.0f, 1.5f, 0.0f}, 0.8f,
                                                         50, 3);
                                 desc.camera.position.x = 1100.0f;
                                 return desc;
                             },
                             .settings = airtest::refused::kHybrid,
                             .refusals = {{"Clusters.Instances", scene},
                                          {"Dynamics.Shift", {"BeginEvent 'Dynamics.Shift"}, scene},
                                          {"Dynamics.ShiftBodies", {"BeginEvent 'Dynamics.ShiftBodies'"}, scene}}});
}

// An emitter comes with a warm-up in the very frame the render origin moves: what is there already goes along with the
// origin first, in a step of no time, and takes no part in those of the warm-up.
TEST(World_RenderOriginMovesAsParticlesWarmUp)
{
    renderer::SceneDesc desc = BoxWorld(32.0, 48.0f, 96.0f, 4);
    renderer::ScatterLeaves(desc, renderer::MakeLeafKinds(desc), {0.0f, 1.5f, 0.0f}, 0.8f, 50, 3);
    renderer::ParticleEmitter sparks;
    sparks.rate = 500.0f;
    desc.particles.emitters.push_back(sparks);
    WorldHarness h(std::move(desc));
    const auto passes = [&](std::string_view name)
    { return airtest::CountLines(h.result.commands, std::format("SetPipeline pipeline 'Particles.{}'", name)); };
    h.Settle();
    for (u32 frame = 0; frame < 300 && passes("Bodies") == 0; ++frame)
    {
        h.Frame();
    }
    EXPECT(passes("Bodies") == 1 && passes("Update") == 1);
    sparks.warmUp = 1.0f; // thirty steps
    for (const bool moves : {false, true})
    {
        renderer::Particles more = h.scene->Desc().particles;
        more.emitters.push_back(sparks);
        h.scene->SetParticles(more);
        h.camera.position.x += moves ? 1100.0f : 0.0f;
        h.Frame();
        EXPECT(h.moved == moves);
        EXPECT(passes("Update") == (moves ? 32 : 31));
        EXPECT(passes("Bodies") == (moves ? 2 : 1));
        for (u32 frame = 0; frame < 4; ++frame)
        {
            h.Frame();
            EXPECT(passes("Update") == 1);
        }
    }
}

// The render origin moves with dynamics and volumes (docs/architecture.md §8.29): the bodies move on the GPU in the
// frame after the move only (Dynamics.Shift), the volumes' places in their tables, and no frame has validation errors.
TEST(World_RenderOriginMovesBodiesAndVolumesHeadless)
{
    renderer::SceneDesc desc = BoxWorld(32.0, 48.0f, 96.0f, 4);
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.5f, 0.0f}, 0.8f, 50, 3);
    renderer::AddBalls(desc, 2);
    desc.dynamics.wind.speed = 3.0f;
    desc.volumes.push_back({.enabled = true, .position = {0.0f, 0.0f, -1.0f}, .size = 0.5f, .maxResolution = 16});
    EXPECT(renderer::Validate(desc).empty());
    WorldHarness h(std::move(desc));
    h.Settle();
    EXPECT(airtest::CountLines(h.result.commands, "Dynamics.Shift") == 0);
    EXPECT(h.scene->Get().volumes.size() == 1 && h.scene->Get().volumeMarch.size() == 1);
    const float3 volume = h.scene->Get().volumes[0].origin;
    const float3 bounds = h.scene->Get().volumeMarch[0].boundsMin;
    // The balls the stats read back (frames late, from before the move) keep their places in the world.
    const auto ballsInWorld = [&]
    {
        std::vector<renderer::WorldPosition> places;
        for (const gpu::BallState& b : h.scene->GetDynamicsStats().balls)
        {
            places.push_back(h.scene->Get().origin + b.position);
        }
        return places;
    };
    const auto samePlaces =
        [](const std::vector<renderer::WorldPosition>& a, const std::vector<renderer::WorldPosition>& b)
    {
        bool same = a.size() == b.size();
        for (size_t i = 0; same && i < a.size(); ++i)
        {
            same = std::abs(a[i].x - b[i].x) < 1e-3 && std::abs(a[i].y - b[i].y) < 1e-3 &&
                   std::abs(a[i].z - b[i].z) < 1e-3;
        }
        return same;
    };
    for (u32 frame = 0; frame < 16 && h.scene->GetDynamicsStats().balls.empty(); ++frame)
    {
        h.Frame(); // (the bodies start once streaming has settled, and are read back frames later)
    }
    const std::vector<renderer::WorldPosition> balls = ballsInWorld();
    EXPECT(balls.size() == 2);
    const double z = h.camera.position.z;
    h.camera.position.x = float(std::sqrt(1024.01 * 1024.01 - z * z));
    h.Frame();
    EXPECT(h.moved && airtest::CountLines(h.result.commands, "Dynamics.Shift") > 0);
    const renderer::WorldPosition step = h.scene->Get().origin;
    EXPECT(step.x == renderer::Scene::kOriginStep && step.y == 0.0 && step.z == 0.0);
    const float3 moved = h.scene->Get().volumes[0].origin;
    const float3 movedBounds = h.scene->Get().volumeMarch[0].boundsMin;
    EXPECT(moved.x == volume.x - 1024.0f && moved.y == volume.y && moved.z == volume.z);
    EXPECT(movedBounds.x == bounds.x - 1024.0f && movedBounds.y == bounds.y && movedBounds.z == bounds.z);
    EXPECT(samePlaces(ballsInWorld(), balls));
    h.Frame();
    EXPECT(!h.moved && airtest::CountLines(h.result.commands, "Dynamics.Shift") == 0);
    EXPECT(samePlaces(ballsInWorld(), balls));
}
