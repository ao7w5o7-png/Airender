// Frames whose driver refuses a pipeline (DeviceDesc::refusedPipeline), against those that have it: what the GPU acts
// on by itself is gone, the rest goes on, and nothing is said against either.
#pragma once

#include "TestHelpers.h"

#include <cstdio>
#include <format>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace airtest::refused
{

using namespace air;

using Settings = std::vector<std::pair<const char*, const char*>>;
inline const Settings kHybrid = {{"raytracing.accumulate", "0"}, {"raytracing.spp", "1"}, {"raytracing.hybrid", "1"}};

struct Refusal
{
    const char* pipeline;
    std::vector<const char*> commands;  // of the frames that have it, and of none without
    std::vector<const char*> kept = {}; // of the frames without it too
};

struct Subject
{
    std::function<renderer::SceneDesc()> scene;
    Settings settings;
    std::vector<Refusal> refusals;
    std::string feature; // after the raytracer
    bool partitionedTlas = false;
};

// The commands of a scene's first frames, and what the validation says against them and its loading.
struct Run
{
    std::vector<std::string> commands;
    std::vector<std::string> errors;
};

inline Run RunFrames(const Subject& subject, const renderer::SceneDesc& scene, std::string refused)
{
    Headless h({"raytracing"}, 64, 32, false, std::move(refused));
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, scene,
                                                renderer::ClusterSettings{.geometryBytes = 8u << 20,
                                                                          .clasBytes = 8u << 20,
                                                                          .partitionedTlas = subject.partitionedTlas});
    h.camera = h.scene->Desc().camera;
    h.scene->SetTimeStep(1.0f / 60.0f);
    if (!subject.feature.empty())
    {
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        EXPECT(h.runner->AddFeature(subject.feature, registry.Create(subject.feature)));
    }
    for (const auto& [name, value] : subject.settings)
    {
        EXPECT(h.runner->SetParameter(name, value));
    }
    Run run;
    for (std::string& line : h.device->TakeCapturedCommands()) // the loading's
    {
        if (line.find("VALIDATION") != std::string::npos)
        {
            run.errors.push_back(std::move(line));
        }
    }
    for (int frame = 0; frame < 2; ++frame)
    {
        h.camera.position.y += 0.01f;
        h.scene->FollowCamera(h.camera);
        const renderer::FrameResult result = h.Frame();
        run.commands.insert(run.commands.end(), result.commands.begin(), result.commands.end());
        run.errors.insert(run.errors.end(), result.validationErrors.begin(), result.validationErrors.end());
    }
    return run;
}

inline void Check(const Subject& subject)
{
    const renderer::SceneDesc scene = subject.scene();
    const Run whole = RunFrames(subject, scene, {});
    EXPECT(whole.errors.empty());
    for (const Refusal& refusal : subject.refusals)
    {
        const Run without = RunFrames(subject, scene, refusal.pipeline);
        const auto check = [&](bool good, const char* what, std::string_view line)
        {
            if (!good)
            {
                std::printf("  %s: %s %.*s\n", refusal.pipeline, what, int(line.size()), line.data());
            }
            EXPECT(good);
        };
        check(ContainsLine(whole.commands, std::format("SetPipeline pipeline '{}'", refusal.pipeline)), "never bound",
              {});
        check(without.errors.empty(), "refused:", without.errors.empty() ? "" : without.errors.front());
        for (const char* command : refusal.commands)
        {
            check(ContainsLine(whole.commands, command), "the frames have no", command);
            check(!ContainsLine(without.commands, command), "refused, the frames still have", command);
        }
        for (const char* command : refusal.kept)
        {
            check(ContainsLine(whole.commands, command), "the frames have no", command);
            check(ContainsLine(without.commands, command), "refused, the frames have no more", command);
        }
    }
}

} // namespace airtest::refused
