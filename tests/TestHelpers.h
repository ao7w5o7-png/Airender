#pragma once

// Shared helpers for renderer and feature tests: a headless (Null backend) environment that runs
// features through the same FrameRunner the app uses, plus golden-file comparison.

#include "TestFramework.h"

#include "air/core/Assert.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Forest.h"
#include "air/renderer/FrameRunner.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Scene.h"
#include "air/renderer/Water.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace airtest
{

// The fallen leaves of a description (renderer::FindLeaves): how many.
inline air::u32 LeafCount(const air::renderer::SceneDesc& desc)
{
    const air::renderer::ParticleEmitter* leaves = air::renderer::FindLeaves(desc);
    return leaves ? leaves->instanceCount : 0u;
}

inline bool ContainsLine(const std::vector<std::string>& lines, std::string_view needle)
{
    return std::any_of(lines.begin(), lines.end(),
                       [&](const std::string& l) { return l.find(needle) != std::string::npos; });
}

// Whether the pass reads a resource whose name starts with `resource` (RenderGraph::DumpText's access lines).
inline bool PassReads(const std::string& graph, std::string_view pass, std::string_view resource)
{
    const size_t at = graph.find("] " + std::string(pass) + " (");
    if (at == std::string::npos)
    {
        return false;
    }
    const size_t end = graph.find("\n  [", at);
    return graph.substr(at, end - at).find("read  " + std::string(resource)) != std::string::npos;
}

// The arguments ("buffer+offset") of the first indirect mesh dispatch after the pipeline's first SetPipeline in a
// command stream (empty: none).
inline std::string DispatchMeshAfter(const std::vector<std::string>& commands, std::string_view pipeline)
{
    const std::string set = "SetPipeline pipeline '" + std::string(pipeline) + "'";
    bool found = false;
    for (const std::string& line : commands)
    {
        found = found || line.find(set) != std::string::npos;
        const size_t at = line.find("DispatchMeshIndirect ");
        if (found && at != std::string::npos)
        {
            return line.substr(at + 21);
        }
    }
    return {};
}

// An environment variable with another value while this lives (empty: unset), then with its own again.
class ScopedEnv
{
public:
    ScopedEnv(const char* name, const std::string& value) : mName(name)
    {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): tests run one after another
        const char* own = std::getenv(name);
        mOwn = own ? own : "";
        Set(value);
    }
    ~ScopedEnv() { Set(mOwn); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    void Set(const std::string& value) const
    {
#ifdef _WIN32
        _putenv_s(mName, value.c_str());
#else
        // NOLINTBEGIN(concurrency-mt-unsafe): tests run one after another
        if (value.empty())
        {
            unsetenv(mName);
        }
        else
        {
            setenv(mName, value.c_str(), 1);
        }
        // NOLINTEND(concurrency-mt-unsafe)
#endif
    }

    const char* mName;
    std::string mOwn;
};

// A built-in scene the test names: it must exist.
inline air::renderer::SceneDesc BuiltinScene(std::string_view name)
{
    std::optional<air::renderer::SceneDesc> scene = air::scenes::MakeBuiltinScene(name);
    AIR_CHECK(scene.has_value(), "no built-in scene '{}'", name);
    return std::move(*scene);
}

// Level clear water 4 m deep over a grey floor in daylight, its surface at y = 0 and its camera above it.
inline air::renderer::SceneDesc ClearWaterScene()
{
    using namespace air::renderer;
    SceneDesc desc;
    desc.name = "clear_water_test";
    desc.materials.push_back(MakeWaterMaterial("Water", MakeWaterMedium(WaterKind::Clear), 0.02f));
    desc.materials.push_back({.name = "Floor", .baseColor = {0.5f, 0.5f, 0.5f}, .roughness = 0.3f});
    for (const float y : {0.0f, -4.0f})
    {
        Instance instance;
        instance.name = y < 0.0f ? "Floor" : "Water";
        instance.mesh = instance.material = air::u32(desc.meshes.size() == 0 ? 0 : 1);
        desc.meshes.push_back(MakeQuad(instance.name, {-20.0f, y, 20.0f}, {20.0f, y, 20.0f}, {20.0f, y, -20.0f},
                                       {-20.0f, y, -20.0f}, {0.0f, 1.0f, 0.0f}));
        desc.instances.push_back(instance);
    }
    desc.sky = {.physical = true, .sunElevation = 55.0f, .sunAzimuth = 30.0f};
    desc.camera = {.position = {0.0f, 1.9f, 2.6f}, .pitch = -0.35f};
    return desc;
}

// A forest of two models on a ground quad: a box of bark, and the box with a cross of two quads of foliage; the second
// model's quads only the forest draws. Six plants, their parts all drawn (a level each, everywhere).
inline air::renderer::SceneDesc ForestScene()
{
    air::renderer::SceneDesc desc;
    desc.name = "forest_test";
    desc.materials.push_back({.name = "Ground", .baseColor = {0.2f, 0.3f, 0.1f}});
    desc.materials.push_back({.name = "Bark", .baseColor = {0.3f, 0.2f, 0.1f}});
    desc.materials.push_back({.name = "Leaves", .baseColor = {0.1f, 0.4f, 0.1f}, .foliage = true});
    desc.meshes.push_back(air::renderer::MakeQuad("Ground", {-20.0f, 0.0f, -20.0f}, {20.0f, 0.0f, -20.0f},
                                                  {20.0f, 0.0f, 20.0f}, {-20.0f, 0.0f, 20.0f}, {0.0f, 1.0f, 0.0f}));
    desc.meshes.push_back(air::renderer::MakeBox("Trunk", {0.2f, 1.5f, 0.2f}));
    desc.meshes.push_back(air::renderer::MakeQuad("Crown", {-1.0f, 2.0f, 0.0f}, {1.0f, 2.0f, 0.0f}, {1.0f, 4.0f, 0.0f},
                                                  {-1.0f, 4.0f, 0.0f}, {0.0f, 0.0f, 1.0f}));
    desc.instances.push_back({.name = "Ground", .mesh = 0, .material = 0});
    auto forest = std::make_shared<air::renderer::Forest>();
    const float lift[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 1.5f}, {0, 0, 1, 0}};
    const float turn[3][4] = {{0, 0, 1, 0}, {0, 1, 0, 0}, {-1, 0, 0, 0}};
    air::renderer::ForestPart trunk{.mesh = 1, .material = 1};
    std::memcpy(trunk.rest, lift, sizeof(lift));
    air::renderer::ForestPart crown{.mesh = 2, .material = 2};
    air::renderer::ForestPart crossed{.mesh = 2, .material = 2};
    std::memcpy(crossed.rest, turn, sizeof(turn));
    forest->parts = {trunk, trunk, crown, crossed};
    forest->levels = {{.firstPart = 0, .partCount = 1}, {.firstPart = 1, .partCount = 3}};
    forest->models = {{.name = "Box", .firstLevel = 0, .levelCount = 1},
                      {.name = "Tree", .firstLevel = 1, .levelCount = 1}};
    for (air::u32 p = 0; p < 6; ++p)
    {
        forest->plants.push_back({-6.0f + 2.5f * float(p), 0.0f, -4.0f - float(p % 2), p % 2});
    }
    desc.forest = std::move(forest);
    desc.camera.position = {0.0f, 2.0f, 6.0f};
    return desc;
}

inline size_t CountLines(const std::vector<std::string>& lines, std::string_view needle)
{
    return size_t(std::count_if(lines.begin(), lines.end(),
                                [&](const std::string& l) { return l.find(needle) != std::string::npos; }));
}

// A command stream's TLAS builds from instance buffers, in order: 'B' a build anew, 'R' a refit.
inline std::string TlasBuilds(const std::vector<std::string>& lines)
{
    std::string builds;
    for (const std::string& l : lines)
    {
        if (l.find("BuildTlasFromBuffer") != std::string::npos && l.find("VALIDATION") == std::string::npos)
        {
            builds += l.ends_with(" refit") ? 'R' : 'B';
        }
    }
    return builds;
}

// Null device + task system + the Cornell box scene + FrameRunner with the named features.
class Headless
{
public:
    explicit Headless(const std::vector<std::string>& features, air::u32 width = 64, air::u32 height = 32,
                      bool captureGraph = true, std::string refusedPipeline = {})
        : device(air::rhi::CreateDevice(
              {.backend = air::rhi::Backend::Null, .refusedPipeline = std::move(refusedPipeline)})),
          tasks(2)
    {
        air::renderer::FeatureRegistry registry;
        air::renderer::RegisterBuiltinFeatures(registry);
        scene = std::make_unique<air::renderer::Scene>(*device, air::scenes::MakeCornellBox());
        camera = scene->Desc().camera;
        runner = std::make_unique<air::renderer::FrameRunner>(
            *device, tasks,
            air::renderer::FrameRunnerDesc{
                .width = width, .height = height, .captureCommands = true, .captureGraph = captureGraph});
        for (const std::string& name : features)
        {
            auto feature = registry.Create(name);
            EXPECT(feature != nullptr);
            if (feature)
            {
                EXPECT(runner->AddFeature(name, std::move(feature)));
            }
        }
    }

    ~Headless()
    {
        runner.reset();
        scene.reset();
        device->WaitIdle();
    }

    air::renderer::FrameResult Frame()
    {
        scene->Update();
        return runner->RenderFrame(scene->Get(), camera);
    }

    std::unique_ptr<air::rhi::Device> device;
    air::TaskSystem tasks;
    std::unique_ptr<air::renderer::Scene> scene;
    air::renderer::Camera camera;
    std::unique_ptr<air::renderer::FrameRunner> runner;
};

// Compares `actual` against tests/golden/<name>. Set AIR_UPDATE_GOLDEN=1 to (re)write the files,
// then review the diff with git like any other code change.
inline bool CheckGolden(const std::string& name, const std::string& actual)
{
    const std::filesystem::path path = std::filesystem::path(AIR_SOURCE_DIR) / "tests" / "golden" / name;
    const char* update = std::getenv("AIR_UPDATE_GOLDEN"); // NOLINT(concurrency-mt-unsafe): test thread only
    if (update && std::string(update) == "1")
    {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary) << actual;
        std::printf("  updated golden %s\n", path.string().c_str());
        return true;
    }
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        std::fprintf(stderr, "  missing golden %s (run with AIR_UPDATE_GOLDEN=1 to create it)\n",
                     path.string().c_str());
        return false;
    }
    std::stringstream expected;
    expected << file.rdbuf();
    if (expected.str() == actual)
    {
        return true;
    }
    // Report the first differing line so the failure is actionable without a diff tool.
    std::istringstream a(expected.str()), b(actual);
    std::string la, lb;
    int line = 1;
    while (true)
    {
        const bool ha = bool(std::getline(a, la));
        const bool hb = bool(std::getline(b, lb));
        if (!ha && !hb)
        {
            break;
        }
        if (!ha || !hb || la != lb)
        {
            std::fprintf(stderr, "  golden %s differs at line %d\n    expected: %s\n    actual:   %s\n", name.c_str(),
                         line, ha ? la.c_str() : "<end of file>", hb ? lb.c_str() : "<end of file>");
            break;
        }
        ++line;
    }
    std::fprintf(stderr, "  if the change is intended: AIR_UPDATE_GOLDEN=1 ./air_tests Golden\n");
    return false;
}

} // namespace airtest
