// Built-in scenes: every one is valid and renders on the Null backend; the test scenes contain what
// they exist to test; the light list holds emitters only and follows material edits; clouds stay
// above the geometry and their resources follow edits.

#include "TestHelpers.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <optional>
#include <set>
#include <thread>

using namespace air;
using namespace airtest;

namespace
{

u32 EmissiveInstances(const renderer::SceneDesc& desc)
{
    u32 count = 0;
    for (const renderer::Instance& instance : desc.instances)
    {
        count += desc.materials[instance.material].emissionNits > 0.0f ? 1u : 0u;
    }
    return count;
}

} // namespace

TEST_CASES(Scene_BuiltinScenesValidateAndRender, scenes::BuiltinSceneNames())
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        // The forest pack's scenes take minutes each where it is fetched (they plant its whole valley): here as
        // without it, on the procedural world. docs/playbooks/forest.md renders the pack's.
        std::optional<ScopedEnv> withoutPack;
        if (testCase.starts_with("woods"))
        {
            withoutPack.emplace("AIR_SCENE_ASSETS", "no-scene-assets");
        }
        renderer::SceneDesc desc = BuiltinScene(testCase);
        EXPECT(renderer::Validate(desc).empty());
        renderer::Scene scene(*device, std::move(desc));
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
        EXPECT(result.validationErrors.empty());
        // Every scene but the furnace has light: emitters, or the physical sky's sun.
        const renderer::float3 sun = scene.Get().sky.sunRadiance;
        EXPECT(scene.Get().lightCount > 0 || sun.x + sun.y + sun.z > 0.0f || testCase == "furnace");
    }
    device->WaitIdle();
    EXPECT(device->GetMemoryStats().liveBuffers == 0);
}

TEST(Scene_TestScenesContainWhatTheyTest)
{
    EXPECT(EmissiveInstances(*scenes::MakeBuiltinScene("veach_mis")) == 5); // 4 lights + the fill
    const renderer::SceneDesc hall = *scenes::MakeBuiltinScene("many_lights");
    EXPECT(EmissiveInstances(hall) >= 360);
    for (const char* name : {"sunset", "cumulus"})
    {
        const renderer::SceneDesc day = *scenes::MakeBuiltinScene(name);
        EXPECT(day.sky.physical && day.sky.sunElevation > 0.0f); // daylight from the physical sky
    }
    const renderer::SceneDesc cumulus = *scenes::MakeBuiltinScene("cumulus");
    EXPECT(cumulus.clouds.enabled);
    const auto golden = *scenes::MakeBuiltinScene("cumulus_golden");
    EXPECT(golden.sky.physical && golden.clouds.enabled && golden.clouds.towering > 0.0f);
    EXPECT(golden.camera.position.y < golden.clouds.bottom);
    const renderer::SceneDesc braziers = *scenes::MakeBuiltinScene("braziers");
    EXPECT(braziers.volumes.size() == 3 && EmissiveInstances(braziers) == 4); // 3 embers and the lantern
    // Generated with a fixed seed: building twice gives the same scene (the last LED's random place).
    const renderer::SceneDesc again = *scenes::MakeBuiltinScene("many_lights");
    EXPECT(again.instances.size() == hall.instances.size());
    const auto& a = again.instances.back().transform;
    const auto& b = hall.instances.back().transform;
    EXPECT(std::equal(&a[0][0], &a[0][0] + 12, &b[0][0]));
    // Only the Cornell box and the world, cloud, sea and particle showcases appear in the scene browser.
    const std::set<std::string> listed = {"cornell_box", "prop_world",     "terrain_vista",  "forest",
                                          "grassland",   "ocean",          "terrain_forest", "coast",
                                          "particles",   "cumulus_golden", "particles_blast"};
    for (const std::string& name : scenes::BuiltinSceneNames())
    {
        EXPECT(scenes::IsTestScene(name) == !listed.contains(name));
    }
}

// Only emissive instances are in the light list, and FirstLightIndices() indexes it consistently;
// making a material emissive at runtime adds its triangles.
TEST(Scene_LightListHoldsOnlyEmitters)
{
    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("cornell_box");
    const std::vector<u32> first = renderer::FirstLightIndices(desc);
    const std::vector<gpu::LightTriangle> lights = renderer::BuildLightTriangles(desc);
    EXPECT(lights.size() == 2); // the ceiling panel: one quad
    for (size_t i = 0; i < desc.instances.size(); ++i)
    {
        const bool emits = desc.materials[desc.instances[i].material].emissionNits > 0.0f;
        EXPECT(emits == (first[i] != gpu::kInvalidIndex));
    }

    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        renderer::Scene scene(*device, std::move(desc));
        EXPECT(scene.Get().lightCount == 2);
        renderer::Material gold = scene.Desc().materials.back(); // the sphere
        gold.emissionNits = 100.0f;
        scene.SetMaterial(u32(scene.Desc().materials.size() - 1), gold);
        scene.Update();
        EXPECT(scene.Get().lightCount > 2);
    }
    device->WaitIdle();
}

// Every emissive instance is one light group over its consecutive triangles: the Cornell box's panel
// (0.5 x 0.4 m at 3000 nits, facing down), and in the many-light hall one group per emitter whose
// triangles all name it.
TEST(Scene_LightGroupsGatherEachEmitter)
{
    const renderer::SceneDesc cornell = *scenes::MakeBuiltinScene("cornell_box");
    const std::vector<gpu::LightTriangle> lights = renderer::BuildLightTriangles(cornell);
    const std::vector<gpu::LightGroup> groups = renderer::BuildLightGroups(lights, cornell);
    EXPECT(groups.size() == 1);
    const gpu::LightGroup& panel = groups[0];
    EXPECT(panel.firstLight == 0 && panel.lightCount == 2);
    EXPECT(std::abs(panel.area - 0.2f) < 1e-5f);
    EXPECT(std::abs(panel.centre.x) < 1e-5f && std::abs(panel.centre.y - 1.995f) < 1e-5f &&
           std::abs(panel.centre.z) < 1e-5f);
    EXPECT(std::abs(panel.normalArea.y + 0.2f) < 1e-5f && std::abs(panel.normalArea.x) < 1e-6f);
    EXPECT(std::abs(panel.radius - std::sqrt(0.25f * 0.25f + 0.2f * 0.2f)) < 1e-5f);
    EXPECT(std::abs(panel.power - 3000.0f * 0.2f * 3.14159265f) < 0.1f);
    EXPECT(cornell.instances[panel.instance].name == "Light");

    const renderer::SceneDesc hall = *scenes::MakeBuiltinScene("many_lights");
    const std::vector<gpu::LightTriangle> hallLights = renderer::BuildLightTriangles(hall);
    const std::vector<gpu::LightGroup> hallGroups = renderer::BuildLightGroups(hallLights, hall);
    EXPECT(hallGroups.size() == EmissiveInstances(hall));
    double area = 0.0;
    for (u32 g = 0; g < hallGroups.size(); ++g)
    {
        const gpu::LightGroup& group = hallGroups[g];
        area += group.area;
        for (u32 i = group.firstLight; i < group.firstLight + group.lightCount; ++i)
        {
            EXPECT(hallLights[i].group == g);
        }
    }
    double lightArea = 0.0;
    for (const gpu::LightTriangle& light : hallLights)
    {
        lightArea += light.area;
    }
    EXPECT(std::abs(area / lightArea - 1.0) < 1e-6);
}

// The light list's alias table selects every light with exactly its probability: entry i is drawn
// with 1/N and kept with aliasThreshold, otherwise it hands the draw to its alias.
TEST(Scene_LightAliasTableReproducesProbabilities)
{
    const renderer::SceneDesc desc = *scenes::MakeBuiltinScene("many_lights");
    const std::vector<gpu::LightTriangle> lights = renderer::BuildLightTriangles(desc);
    EXPECT(lights.size() > 10000);
    const double n = double(lights.size());
    std::vector<double> selected(lights.size(), 0.0);
    double total = 0.0;
    for (const gpu::LightTriangle& light : lights)
    {
        EXPECT(light.aliasThreshold >= 0.0f && light.aliasThreshold <= 1.0f && light.alias < lights.size());
        total += light.probability;
    }
    for (size_t i = 0; i < lights.size(); ++i)
    {
        selected[i] += double(lights[i].aliasThreshold) / n;
        selected[lights[i].alias] += (1.0 - double(lights[i].aliasThreshold)) / n;
    }
    double worst = 0.0;
    for (size_t i = 0; i < lights.size(); ++i)
    {
        worst = std::max(worst, std::abs(selected[i] - double(lights[i].probability)) / (1.0 / n));
    }
    EXPECT(std::abs(total - 1.0) < 1e-4);
    EXPECT(worst < 1e-5); // relative to the mean probability 1/N
}

// Geometry may reach into the clouds (the paths meet them before such surfaces); a layer must be at least
// 100 m thick. The default clouds open above the scene around its camera, not above a far backdrop.
TEST(Scene_CloudsMayReachDownToTheGeometry)
{
    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("cumulus");
    EXPECT(renderer::Validate(desc).empty());
    desc.clouds.bottom = 5.0f; // below the roofs
    EXPECT(renderer::Validate(desc).empty());
    desc.clouds.bottom = 1500.0f;
    desc.clouds.top = 1550.0f; // too thin
    EXPECT(!renderer::Validate(desc).empty());
    const renderer::float3 camera = desc.camera.position;
    const float highest = renderer::HighestPoint(desc);
    EXPECT(renderer::HighestPointNear(desc, camera, 1e6f) == std::max(highest, camera.y));
    EXPECT(renderer::HighestPointNear(desc, camera + renderer::float3(1e5f, 0.0f, 0.0f), 100.0f) == camera.y);
}

// Clouds are baked and uploaded when they change and released when they go.
TEST(Scene_CloudResourcesFollowEdits)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        renderer::Scene scene(*device, *scenes::MakeBuiltinScene("sunset"));
        EXPECT(scene.Get().clouds.enabled == 0 && !scene.Get().cloudBase.IsValid());
        renderer::Clouds clouds{.enabled = true};
        scene.SetClouds(clouds);
        scene.Update();
        EXPECT(scene.Get().clouds.enabled == 1 && scene.Get().cloudBase.IsValid() &&
               scene.Get().cloudDetail.IsValid() && scene.Get().cloudMajorants.IsValid());
        const u64 version = scene.Get().version;
        scene.SetClouds(clouds); // unchanged
        scene.Update();
        EXPECT(scene.Get().version == version);
        const auto base = scene.Get().cloudBase;
        const auto detail = scene.Get().cloudDetail;
        clouds.profile = renderer::CloudProfile::Maritime;
        scene.SetClouds(clouds);
        scene.Update();
        EXPECT(scene.Get().cloudBase != base && scene.Get().cloudDetail == detail);
        ++clouds.seed;
        scene.SetClouds(clouds);
        scene.Update();
        EXPECT(scene.Get().cloudDetail.IsValid() && scene.Get().cloudDetail != detail);
        clouds.enabled = false;
        scene.SetClouds(clouds);
        scene.Update();
        EXPECT(scene.Get().clouds.enabled == 0 && !scene.Get().cloudBase.IsValid());
    }
    device->WaitIdle();
    EXPECT(device->GetMemoryStats().liveBuffers == 0 && device->GetMemoryStats().liveTextures == 0);
}

// With async rebuilds the frame thread never bakes: Update() hands the sky, the clouds and the volumes
// to Background tasks and keeps the previous ones until they finished, then swaps them in. The scene
// ends where synchronous rebuilds end.
TEST(Scene_AsyncRebuildsSwapInWhatFinishedAndEndLikeSynchronousOnes)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        renderer::Scene sync(*device, *scenes::MakeBuiltinScene("smoke"));
        renderer::Scene async(*device, *scenes::MakeBuiltinScene("smoke"));
        async.SetAsyncRebuilds(true);
        renderer::Sky sky = sync.Desc().sky;
        sky.physical = true;
        sky.sunElevation = 25.0f;
        const renderer::Clouds clouds{.enabled = true};
        renderer::Volume volume = sync.Desc().volumes[0];
        volume.albedo = 0.5f;
        for (renderer::Scene* scene : {&sync, &async})
        {
            scene->SetSky(sky);
            scene->SetClouds(clouds);
            scene->SetVolume(0, volume);
            scene->Update();
        }
        const u32 oldDensity = async.Get().volumes.empty() ? 0u : async.Get().volumes[0].density;
        EXPECT(async.Get().clouds.enabled == 0); // drawing what it had until Update() swaps the bake in
        while (async.IsRebuilding())
        {
            std::this_thread::yield();
        }
        async.Update(); // swaps in what finished
        EXPECT(!async.IsRebuilding());
        const renderer::GpuScene& a = async.Get();
        const renderer::GpuScene& s = sync.Get();
        EXPECT(a.clouds.enabled == 1 && a.cloudBase.IsValid() && a.cloudDetail.IsValid());
        // The same bake, made on another thread: identical bits.
        const auto bits = [](const auto& value) { return std::bit_cast<std::array<u8, sizeof(value)>>(value); };
        EXPECT(bits(a.clouds) == bits(s.clouds));
        EXPECT(bits(a.sky) == bits(s.sky));
        EXPECT(a.volumes.size() == 1 && s.volumes.size() == 1 && a.volumes[0].density != oldDensity);
        EXPECT(a.volumes[0].albedo == 0.5f && a.volumes[0].albedo == s.volumes[0].albedo &&
               a.volumes[0].sizeX == s.volumes[0].sizeX && a.volumes[0].extinction == s.volumes[0].extinction);
        // Nothing left to do: the next Update() changes nothing.
        const u64 version = a.version;
        async.Update();
        EXPECT(a.version == version && !async.IsRebuilding());
    }
    device->WaitIdle();
    EXPECT(device->GetMemoryStats().liveBuffers == 0 && device->GetMemoryStats().liveTextures == 0);
}

// A scene may lie in memory where the last one did, with as many instances (the next one in the editor, a game's after
// its scripts change it): it is not taken for that one.
TEST(Scene_IsNotTakenForTheLastInItsPlace)
{
    Headless h({"raytracing", "probegi", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
    EXPECT(h.runner->SetParameter("raytracing.rasterMeshlets", "0")); // a mesh's indices are in its draw
    std::optional<renderer::Scene> scene;
    for (const renderer::Mesh& mesh :
         {renderer::MakeBox("Box", {0.5f, 0.5f, 0.5f}), renderer::MakeSphere("Ball", 0.5f, 16)})
    {
        renderer::SceneDesc desc;
        desc.materials.push_back({.name = "Paint"});
        desc.meshes.push_back(mesh);
        desc.instances.push_back({.name = "Thing"});
        desc.camera.position = {0.0f, 0.0f, 5.0f};
        h.device->WaitIdle();
        scene.emplace(*h.device, std::move(desc));
        scene->Update();
        const renderer::FrameResult frame = h.runner->RenderFrame(scene->Get(), scene->Desc().camera);
        EXPECT(frame.validationErrors.empty());
        EXPECT(ContainsLine(frame.commands, std::format("Draw {} vertices", mesh.indices.size())));
        EXPECT(ContainsLine(frame.commands, "ProbeGi.Voxelize["));
    }
}

TEST(Scene_IsNotTakenForTheLastByWhatWasSeen)
{
    Headless h({"raytracing", "probegi", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("probegi.source", "1"));
    std::optional<renderer::Scene> scene;
    for (int i = 0; i < 2; ++i)
    {
        renderer::SceneDesc desc;
        desc.materials.push_back({.name = "Paint"});
        desc.meshes.push_back(renderer::MakeBox("Box", {0.5f, 0.5f, 0.5f}));
        desc.instances.push_back({.name = "Thing"});
        desc.camera.position = {0.0f, 0.0f, 5.0f};
        h.device->WaitIdle();
        scene.emplace(*h.device, std::move(desc));
        for (const bool first : {true, false, false})
        {
            scene->Update();
            const renderer::FrameResult frame = h.runner->RenderFrame(scene->Get(), scene->Desc().camera);
            EXPECT(frame.validationErrors.empty());
            EXPECT(ContainsLine(frame.commands, "ProbeGi.Cache[0].Reset") == first);
        }
    }
}

// Volumes are built and uploaded when they change and released when they go, each on its own: one
// that did not change keeps its resources. A file that cannot be read leaves none and says why; the
// GPU's table holds the volumes that loaded, with their bindless indices.
TEST(Scene_VolumeResourcesFollowEdits)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        renderer::Scene scene(*device, *scenes::MakeBuiltinScene("smoke"));
        scene.Update();
        const renderer::GpuScene& gpu = scene.Get();
        EXPECT(gpu.volumes.size() == 1 && gpu.volumes[0].enabled == 1 && gpu.volumeTable.IsValid() &&
               scene.VolumeError(0).empty());
        EXPECT(gpu.volumes[0].density != gpu.volumes[0].majorants); // bindless indices of two resources
        renderer::Volume volume = scene.Desc().volumes[0];
        const u64 version = gpu.version;
        const u32 density = gpu.volumes[0].density;
        scene.SetVolume(0, volume); // unchanged
        scene.Update();
        EXPECT(gpu.version == version);
        // A second plume beside the first: the first keeps its resources.
        renderer::Volume second = volume;
        second.position.x += 1.0f;
        second.seed = 7;
        scene.SetVolumes({volume, second});
        scene.Update();
        EXPECT(gpu.version != version && gpu.volumes.size() == 2 && gpu.volumes[0].density == density);
        EXPECT(std::abs(gpu.volumes[1].origin.x - gpu.volumes[0].origin.x - 1.0f) < 1e-5f);
        const u64 twoVolumes = gpu.version;
        second.file = "does/not/exist.vdb";
        scene.SetVolume(1, second);
        scene.Update();
        EXPECT(gpu.version != twoVolumes && gpu.volumes.size() == 1 && gpu.volumes[0].density == density);
        EXPECT(scene.VolumeError(0).empty() && scene.VolumeError(1).find("does/not/exist.vdb") != std::string::npos);
        volume.enabled = false;
        scene.SetVolumes({volume});
        scene.Update();
        EXPECT(gpu.volumes.empty() && !gpu.volumeTable.IsValid() && scene.VolumeError(0).empty() &&
               scene.VolumeError(1).empty());
    }
    device->WaitIdle();
    EXPECT(device->GetMemoryStats().liveBuffers == 0 && device->GetMemoryStats().liveTextures == 0);

    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("smoke");
    EXPECT(renderer::Validate(desc).empty());
    desc.volumes[0].albedo = 1.5f;
    EXPECT(renderer::Validate(desc).find("volume 0") != std::string::npos);
    desc.volumes[0].albedo = 0.9f;
    desc.volumes[0].maxResolution = 4096; // beyond a 3D texture's 2048
    EXPECT(!renderer::Validate(desc).empty());
    desc.volumes[0].maxResolution = 256;
    desc.volumes.resize(gpu::kMaxVolumes + 1, desc.volumes[0]);
    EXPECT(renderer::Validate(desc).find("at most") != std::string::npos);
}
