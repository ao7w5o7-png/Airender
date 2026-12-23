// Opt-in real-device fixture: air_coastcheck <shader root> <output directory> [--check-origin].
// The same executable can read frozen shaders to compare the enabled surface.
#include "CoastFixture.h"
#include "air/core/Log.h"
#include "air/renderer/CoastalState.h"
#include "air/renderer/FrameRunner.h"
#include "air/renderer/Scene.h"
#include "air/renderer/Transfer.h"
#include "air/scenes/Scenes.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string_view>
#include <utility>

namespace
{
using namespace air;

std::optional<Image> Capture(rhi::Device& device, TaskSystem& tasks, const std::filesystem::path& shaders,
                             const std::filesystem::path& output, u32 view, bool enabled, bool moved)
{
    auto desc = scenes::MakeBuiltinScene("ocean");
    if (!desc)
        return {};
    desc->name = "CoastFixture";
    desc->sea.level = -.85f;
    desc->coast = CoastFixture();
    desc->coast.enabled = enabled ? 1.f : 0.f;
    desc->camera.position = {535.f, 3.f, -320.f};
    desc->camera.yaw = -1.57079632679f;
    desc->camera.pitch = -.12f;
    if (moved)
    {
        const float dx = 4096.f, dz = -8192.f;
        desc->origin = {dx, 0., dz};
        auto& model = desc->coast;
        model.shoreX += dx;
        model.shoreZ += dz;
        model.waveOriginX += dx;
        model.waveOriginZ += dz;
        model.offshoreStart += dx;
        model.shelterAlongStart += dx;
        model.shelterCentreZ += dz;
        model.exposureStartX += dx;
        model.exposureStartZ += dz;
        model.crossingStart += dx;
        model.strikeX += dx;
        model.strikeZ += dz;
        model.spoutX += dx;
        model.spoutZ += dz;
    }
    renderer::Scene scene(device, std::move(*desc));
    scene.SetTimeStep(0.f);
    scene.SetCoast({.time = 3.f, .air = {.5f, .2f, .7f, .1f}, .storm = {.2f, 0.f, 0.f, 1.f}});
    auto camera = scene.Desc().camera;
    scene.FollowCamera(camera);
    renderer::FrameRunner runner(
        device, tasks, {.width = 320, .height = 180, .shaderRoot = shaders, .captureGraph = true, .profile = true});
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    if (!runner.AddFeature("pathtracer", registry.Create("pathtracer")))
        return {};
    if (view == 0 && !runner.AddFeature("mirrorSea", registry.Create("mirrorSea")))
        return {};
    for (const auto& [key, value] : {std::pair{"pathtracer.accumulate", "0"},
                                     {"pathtracer.raster", "0"},
                                     {"pathtracer.hybrid", "0"},
                                     {"pathtracer.textureFilter", "0"},
                                     {"pathtracer.ser", "0"},
                                     {"pathtracer.waterBranchPass", "0"},
                                     {"pathtracer.debugScale", "1000"}})
    {
        if (!runner.SetParameter(key, value))
            return {};
    }
    if (!runner.SetParameter("pathtracer.debugView", std::to_string(view)))
        return {};
    auto frames = json::Value::MakeArray();
    for (int frame = 0; frame < 8; ++frame)
    {
        scene.Update();
        const auto result = runner.RenderFrame(scene.Get(), camera);
        if (!result.validationErrors.empty())
            return {};
        frames.Push(result.ToJson());
        const bool composite = result.graphText.find("PathTracer.CoastComposite") != std::string::npos;
        if (composite != (view == 0 && enabled))
            return {};
        if (frame == 7)
            std::ofstream(output.string() + ".graph.txt") << result.graphText;
    }
    std::ofstream(output.string() + ".frames.json") << frames.Dump();
    auto image = renderer::ReadbackTexture(device, runner.GetOutput(), rhi::Access::SRVCompute);
    if (!image || !WritePfm(output, *image))
        return {};
    for (float value : image->rgba)
        if (!std::isfinite(value))
            return {};
    return image;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "--check-origin"))
        return 2;
    const std::filesystem::path output = argv[2];
    std::filesystem::create_directories(output);
    auto device = rhi::CreateDevice({.backend = rhi::Backend::D3D12, .enableValidation = true});
    if (!device || !device->GetCapabilities().clusteredGeometry)
        return 2;
    TaskSystem tasks(2);
    for (u32 view : {1u, 5u, 0u})
    {
        const auto name = "view-" + std::to_string(view);
        auto active = Capture(*device, tasks, argv[1], output / (name + "-enabled.pfm"), view, true, false);
        auto repeat = Capture(*device, tasks, argv[1], output / (name + "-repeat.pfm"), view, true, false);
        auto inactive = Capture(*device, tasks, argv[1], output / (name + "-disabled.pfm"), view, false, false);
        if (!active || !repeat || !inactive)
            return 1;
        const auto same = CompareImages(*active, *repeat, {.pixelThreshold = 0.f, .maxRmse = 0.f});
        const auto different = CompareImages(*active, *inactive);
        std::printf("view %u repeat: %s; enabled/disabled: %s\n", view, same.Summary().c_str(),
                    different.Summary().c_str());
        if (!same.passed || different.maxAbsDiff == 0.)
            return 1;
        if (argc == 4 && view != 0)
        {
            auto moved = Capture(*device, tasks, argv[1], output / (name + "-moved.pfm"), view, true, true);
            if (!moved)
                return 1;
            const auto translation = CompareImages(*active, *moved);
            std::printf("view %u translated: %s\n", view, translation.Summary().c_str());
            if (!translation.passed)
                return 1;
        }
        if (argc == 4 && view == 0 &&
            !Capture(*device, tasks, argv[1], output / (name + "-moved.pfm"), view, true, true))
            return 1;
    }
    return device->GetDeviceLost().lost ? 1 : 0;
}
