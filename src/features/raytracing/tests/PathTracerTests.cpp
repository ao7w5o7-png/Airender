#include "TestHelpers.h"

#include "air/core/Log.h"
#include "air/features/raytracing/Raytracer.h"
#include "air/renderer/Particles.h"
#include "air/renderer/detail/SceneBuilders.h"
#include "air/renderer/shader/HlslCompat.h"

#include "air/renderer/shader/CloudMarchShared.h" // the moving layer's history (CloudReconstruct.hlsl)
#include "air/renderer/shader/RaytracerShared.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace airtest;

namespace cloudmotion
{
using namespace air::hlsl;
using air::pt::gpu::CameraData;
#include "air/renderer/shader/Camera.hlsli"
} // namespace cloudmotion

TEST(PathTracer_AccumulatesAcrossFrames)
{
    Headless h({"raytracing"});
    EXPECT(h.runner->SetParameter("raytracing.spp", "2"));
    EXPECT(h.runner->SetParameter("raytracing.targetSamples", "6"));

    std::vector<std::string> commands;
    for (int frame = 0; frame < 3; ++frame)
    {
        auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        commands.insert(commands.end(), result.commands.begin(), result.commands.end());
    }
    EXPECT(CountLines(commands, "DispatchRays 64x32x1") == 3);
    EXPECT(CountLines(commands, "Dispatch 8x4x1") == 3);

    const auto status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"accumulatedSamples\":6") != std::string::npos);
    EXPECT(status.find("\"converged\":true") != std::string::npos);
}

// The driver compiles the largest kernels for the better part of a minute where no cache has them: each is created by
// the first frame that runs it, and a frame creates nothing that it does not run.
TEST(PathTracer_FramesCreateOnlyThePipelinesTheyRun)
{
    struct Case
    {
        const char* scene; // a built-in one, or none: clear water
        std::vector<std::pair<const char*, const char*>> settings;
        std::vector<const char*> kernels; // the trace kernels the frame runs
        const char* others;               // further pipelines of it, by the beginning of their names
    };
    using Settings = std::vector<std::pair<const char*, const char*>>;
    const Settings hybrid = {{"accumulate", "0"}, {"spp", "1"}, {"hybrid", "1"}};
    const Case cases[] = {
        {"cornell_box", {}, {"PathTracer.Trace"}, "Frame.Resolve"},
        {"cornell_box", hybrid, {}, "Hybrid.Surfaces"},
        {"coated", hybrid, {}, "Hybrid.SurfacesLayered"},
        {"cornell_box", {{"accumulate", "0"}, {"restirDi", "0"}}, {"PathTracer.TraceGi"}, "ReSTIRGI."},
        {"coated", {{"accumulate", "0"}}, {"PathTracer.TraceGiLayered"}, "ReSTIRGI.SpatialLayered"},
        {nullptr, hybrid, {"PathTracer.TraceWaterDefer"}, "PathTracer.WaterBranch"},
        {nullptr, {}, {"PathTracer.TraceWater"}, "Water.Camera"},
    };
    for (const Case& c : cases)
    {
        Headless h({"raytracing"});
        h.device->WaitIdle();
        h.scene =
            std::make_unique<air::renderer::Scene>(*h.device, c.scene ? BuiltinScene(c.scene) : ClearWaterScene());
        h.camera = h.scene->Desc().camera;
        for (const auto& [name, value] : c.settings)
        {
            EXPECT(h.runner->SetParameter(std::string("raytracing.") + name, value));
        }
        const auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        std::set<std::string> bound;
        for (const std::string& line : frame.commands)
        {
            constexpr std::string_view kSet = "SetPipeline pipeline '";
            if (const size_t at = line.find(kSet); at != std::string::npos)
            {
                bound.insert(line.substr(at + kSet.size(), line.find('\'', at + kSet.size()) - at - kSet.size()));
            }
        }
        std::vector<std::string> kernels;
        for (const std::string& name : bound)
        {
            if (name.starts_with("PathTracer.Trace"))
            {
                kernels.push_back(name);
            }
        }
        EXPECT(std::ranges::equal(kernels, c.kernels));
        EXPECT(std::ranges::any_of(bound, [&](const std::string& name) { return name.starts_with(c.others); }));
        // The instances' small raster pipeline is there before the camera meets the first of them.
        const bool spare = bound.contains("Raster.Cull") && !bound.contains("Raster.VisibilityInstances");
        EXPECT(h.device->GetMemoryStats().livePipelines == bound.size() + (spare ? 1 : 0));
    }
}

namespace
{

// A box in the sun under smoke that casts `shadow`.
air::renderer::SceneDesc SmokyBox(float shadow)
{
    air::renderer::SceneDesc desc = air::scenes::MakeCornellBox();
    air::renderer::detail::SetSun(desc, 40.0f, 30.0f);
    desc.particles.emitters.resize(1);
    desc.particles.emitters[0].rate = 500.0f;
    desc.particles.emitters[0].look = air::renderer::ParticleLook::Smoke;
    desc.particles.emitters[0].shadow = shadow;
    return desc;
}

} // namespace

// The driver's word on a kernel comes after its handle: a frame that runs a refused one says so and traces nothing by
// it. The next does with another kernel, and the first one's samples count for nothing: neither towards convergence nor
// in the image, which begins again.
TEST(PathTracer_ARefusedKernelIsDoneWithout)
{
    struct Refused
    {
        const char* kernel;
        air::renderer::SceneDesc scene;
        bool accumulate;
        const char* instead;
    };
    const Refused cases[] = {
        {"PathTracer.TraceGi", BuiltinScene("cornell_box"), false, "PathTracer.Trace"},
        {"PathTracer.TraceGiLayered", BuiltinScene("coated"), false, "PathTracer.TraceLayered"},
        {"PathTracer.TraceLayered", BuiltinScene("coated"), true, "PathTracer.Trace"},
        {"PathTracer.TraceParticles", SmokyBox(1.0f), true, "PathTracer.Trace"},
        {"PathTracer.TraceVolumeShadows", BuiltinScene("smoke"), false, "PathTracer.TraceVolume"},
        {"PathTracer.TraceVolume", BuiltinScene("smoke"), true, "PathTracer.Trace"},
        {"PathTracer.TraceWater", ClearWaterScene(), true, "PathTracer.Trace"},
    };
    for (const Refused& c : cases)
    {
        Headless h({"raytracing"}, 64, 32, true, c.kernel);
        h.device->WaitIdle();
        h.scene = std::make_unique<air::renderer::Scene>(*h.device, c.scene);
        h.camera = h.scene->Desc().camera;
        EXPECT(h.runner->SetParameter("raytracing.accumulate", c.accumulate ? "1" : "0"));
        EXPECT(h.runner->SetParameter("raytracing.spp", "2"));
        EXPECT(h.runner->SetParameter("raytracing.targetSamples", "2"));
        EXPECT(h.runner->SetParameter("raytracing.volumeMarch", c.accumulate ? "0" : "1"));
        const auto converged = [&] { return h.runner->FindFeature("raytracing")->GetStatus()["converged"].AsBool(); };
        const auto samples = [&]
        { return h.runner->FindFeature("raytracing")->GetStatus()["accumulatedSamples"].AsNumber(); };
        const auto first = h.Frame();
        EXPECT(first.validationErrors.size() == 1);
        EXPECT(ContainsLine(first.validationErrors, std::format("the driver refused pipeline '{}'", c.kernel)));
        EXPECT(!ContainsLine(first.commands, "DispatchRays"));
        EXPECT(ContainsLine(first.commands, "SetPipeline pipeline 'Frame.Resolve'"));
        EXPECT(samples() == 0.0 && !converged());
        const auto second = h.Frame();
        EXPECT(second.validationErrors.empty());
        EXPECT(ContainsLine(second.commands, std::format("SetPipeline pipeline '{}'", c.instead)));
        EXPECT(ContainsLine(second.commands, "DispatchRays"));
        EXPECT(!ContainsLine(second.commands, "ReSTIRGI."));
        EXPECT(samples() == 2.0 && converged() == c.accumulate);
    }
}

// Without PathTracer.Trace, which every other kernel falls back to, the raytracer steps out of the chain, and says so
// once. A pipeline it is refused at the start keeps it out from there on.
TEST(PathTracer_WithoutItsPlainKernelItStepsAside)
{
    std::mutex mutex;
    int said = 0;
    air::SetLogSink(
        [&](air::LogLevel, std::string_view, std::string_view message)
        {
            const std::lock_guard lock(mutex);
            said += message.find("nothing is traced") != std::string_view::npos ? 1 : 0;
        });
    Headless h({"raytracing", "tonemap"}, 64, 32, true, "PathTracer.Trace");
    EXPECT(h.Frame().validationErrors.size() == 1);
    for (int frame = 0; frame < 3; ++frame)
    {
        const auto later = h.Frame();
        EXPECT(later.validationErrors.empty());
        EXPECT(!ContainsLine(later.commands, "DispatchRays") && !ContainsLine(later.commands, "'Frame.Resolve'"));
        EXPECT(ContainsLine(later.commands, "Tonemap"));
    }
    air::SetLogSink({});
    EXPECT(said == 1);

    const auto device =
        air::rhi::CreateDevice({.backend = air::rhi::Backend::Null, .refusedPipeline = "Frame.Resolve"});
    air::renderer::FeatureRegistry registry;
    air::renderer::RegisterBuiltinFeatures(registry);
    air::renderer::FrameRunner runner(*device, h.tasks, {.width = 64, .height = 32});
    EXPECT(!runner.AddFeature("raytracing", registry.Create("raytracing")));
    EXPECT(runner.FindFeature("raytracing") == nullptr);
}

// ReSTIR's set for coats is loaded once: refused, it stays so, and the plain one takes its place.
TEST(PathTracer_ARefusedReservoirPassFallsBackToThePlainOnes)
{
    for (const char* refused : {"ReSTIRDI.InitialLayered", "ReSTIRGI.SpatialLayered"})
    {
        Headless h({"raytracing"}, 64, 32, true, refused);
        h.device->WaitIdle();
        air::renderer::SceneDesc desc = BuiltinScene("cornell_box");
        desc.materials.front().coat = true;
        h.scene = std::make_unique<air::renderer::Scene>(*h.device, std::move(desc));
        h.camera = h.scene->Desc().camera;
        EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
        EXPECT(ContainsLine(h.Frame().validationErrors, std::format("the driver refused pipeline '{}'", refused)));
        h.Frame(); // hears of it, if the first has not
        for (int frame = 0; frame < 3; ++frame)
        {
            const auto later = h.Frame();
            EXPECT(later.validationErrors.empty());
            EXPECT(ContainsLine(later.commands, "SetPipeline pipeline 'ReSTIRGI.Spatial'"));
            EXPECT(!ContainsLine(later.commands, "ReSTIRGI.SpatialLayered"));
        }
    }
}

TEST(PathTracer_ParameterChangeRestartsAccumulation)
{
    Headless h({"raytracing"});
    h.Frame();
    h.Frame();
    EXPECT(h.runner->SetParameter("raytracing.maxBounces", "2"));
    h.Frame();
    const auto status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"accumulatedSamples\":4") != std::string::npos); // one frame at default spp=4
}

TEST(PathTracer_RejectsInvalidParameters)
{
    Headless h({"raytracing"});
    std::string error;
    EXPECT(!h.runner->SetParameter("raytracing.maxBounces", "1000", &error));
    EXPECT(error.find("must be in") != std::string::npos);
    EXPECT(!h.runner->SetParameter("raytracing.nope", "1", &error));
    EXPECT(!h.runner->SetParameter("missing.spp", "1", &error));
}

TEST(PathTracer_CameraMoveRestartsAccumulation)
{
    Headless h({"raytracing"});
    h.Frame();
    h.Frame();
    h.camera.yaw += 0.1f;
    h.Frame();
    const auto status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"accumulatedSamples\":4") != std::string::npos);
}

TEST(PathTracer_StopsTracingWhenConverged)
{
    Headless h({"raytracing"});
    EXPECT(h.runner->SetParameter("raytracing.spp", "4"));
    EXPECT(h.runner->SetParameter("raytracing.targetSamples", "6"));
    EXPECT(CountLines(h.Frame().commands, "DispatchRays") == 1);
    EXPECT(CountLines(h.Frame().commands, "DispatchRays") == 1); // the last 2 samples
    const auto converged = h.Frame();
    EXPECT(CountLines(converged.commands, "DispatchRays") == 0);
    EXPECT(CountLines(converged.commands, "BeginEvent 'Frame.Resolve'") == 1);
    EXPECT(converged.validationErrors.empty());
}

TEST(PathTracer_CaptureSamplingIgnoresWarmup)
{
    // Different warm-ups, including one that has already converged, choose the same capture state.
    for (const int warmup : {0, 9, 14})
    {
        Headless h({"raytracing"});
        EXPECT(h.runner->SetParameter("raytracing.targetSamples", "12"));
        for (int frame = 0; frame < warmup; ++frame)
        {
            EXPECT(h.Frame().validationErrors.empty());
        }
        EXPECT(h.runner->SetParameter("raytracing.captureFrame", "37"));
        EXPECT(h.runner->SetParameter("raytracing.captureReset", "1"));
        for (int frame = 0; frame < 3; ++frame)
        {
            h.scene->Update();
            double reset = -1;
            const auto result = h.runner->RenderFrame(
                h.scene->Get(), h.camera, [&](air::renderer::FrameContext& context)
                { reset = context.blackboard.GetValue(air::renderer::slots::kHistoryReset, -1); });
            EXPECT(result.validationErrors.empty());
            EXPECT(reset == (frame == 0 ? 1.0 : 0.0));
            EXPECT(CountLines(result.commands, "DispatchRays") == 1);
            auto status = h.runner->FindFeature("raytracing")->GetStatus();
            EXPECT(status["accumulatedSamples"].AsNumber() == (frame + 1) * 4);
            EXPECT(status["nextSamplingFrameIndex"].AsNumber() == 38 + frame);
        }
        EXPECT(CountLines(h.Frame().commands, "DispatchRays") == 0);
        // The request is consumed; asking again at the same index still restarts a converged image.
        EXPECT(h.runner->SetParameter("raytracing.captureReset", "1"));
        EXPECT(CountLines(h.Frame().commands, "DispatchRays") == 1);
        auto status = h.runner->FindFeature("raytracing")->GetStatus();
        EXPECT(status["accumulatedSamples"].AsNumber() == 4);
        EXPECT(status["nextSamplingFrameIndex"].AsNumber() == 38);
    }
}

TEST(PathTracer_ACameraThatCutsStartsTheHistoriesAnew)
{
    Headless h({"raytracing"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    const auto reset = [&]
    {
        h.scene->Update();
        double value = -1.0;
        const auto result =
            h.runner->RenderFrame(h.scene->Get(), h.camera, [&](air::renderer::FrameContext& context)
                                  { value = context.blackboard.GetValue(air::renderer::slots::kHistoryReset, -1.0); });
        EXPECT(result.validationErrors.empty());
        return value;
    };
    EXPECT(reset() == 1.0 && reset() == 0.0);
    h.camera.position.x += 5.0f; // however far it moves
    EXPECT(reset() == 0.0);
    h.camera.position.x -= 5.0f;
    ++h.camera.cuts;
    EXPECT(reset() == 1.0 && reset() == 0.0);
}

TEST(PathTracer_CaptureRestartsRealtimeJitter)
{
    double firstX = 0, firstY = 0;
    for (const int warmup : {0, 9, 14})
    {
        Headless h({"raytracing"});
        EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
        for (int frame = 0; frame < warmup; ++frame)
        {
            EXPECT(h.Frame().validationErrors.empty());
        }
        EXPECT(h.runner->SetParameter("raytracing.captureReset", "1"));
        for (int frame = 0; frame < 2; ++frame)
        {
            h.scene->Update();
            double x = 0, y = 0;
            const auto result =
                h.runner->RenderFrame(h.scene->Get(), h.camera,
                                      [&](air::renderer::FrameContext& context)
                                      {
                                          x = context.blackboard.GetValue(air::renderer::slots::kJitterX);
                                          y = context.blackboard.GetValue(air::renderer::slots::kJitterY);
                                      });
            EXPECT(result.validationErrors.empty());
            if (warmup == 0 && frame == 0)
            {
                firstX = x;
                firstY = y;
            }
            EXPECT(frame == 0 ? x == firstX && y == firstY : x != firstX || y != firstY);
        }
    }
}

TEST(PathTracer_AccumulationResetPreservesSamplingSequence)
{
    Headless h({});
    air::pt::Raytracer tracer(*h.device, {.width = 64, .height = 32});
    EXPECT(tracer.Initialize(std::filesystem::path(AIR_BUILD_SHADER_DIR) / "raytracing"));
    auto render = [&]
    {
        return h.runner->RenderFrame(h.scene->Get(), h.camera,
                                     [&](air::renderer::FrameContext& context) {
                                         tracer.AddPasses(context.graph, context.scene, context.camera,
                                                          context.blackboard, context.sceneColor);
                                     });
    };
    EXPECT(render().validationErrors.empty());
    EXPECT(tracer.GetNextSamplingFrameIndex() == 1);
    tracer.ResetAccumulation();
    EXPECT(render().validationErrors.empty());
    EXPECT(tracer.GetNextSamplingFrameIndex() == 2);
    EXPECT(tracer.GetAccumulatedSamples() == 4);
    tracer.ResetSampling(100);
    EXPECT(tracer.GetAccumulatedSamples() == 0);
    EXPECT(render().validationErrors.empty());
    EXPECT(tracer.GetNextSamplingFrameIndex() == 101);
    h.device->WaitIdle();
}

namespace
{

// Stands in for a denoiser: declares the guides as consumed and reads them, and, as one of the whole
// frame (DLSS RR) or of the surfaces alone (NRD), the frame without its transparent media or the
// surfaces' light split by lobe.
class GuideReader final : public air::renderer::RenderFeature
{
public:
    enum class Kind
    {
        Guides,
        WholeFrame,
        Surfaces
    };
    explicit GuideReader(Kind kind = Kind::Guides) : mKind(kind) {}
    bool Initialize(const air::renderer::FeatureInitContext&) override { return true; }
    void AddPasses(air::renderer::FrameContext&) override {}
    std::vector<std::string_view> ConsumedSlots() const override
    {
        namespace slots = air::renderer::slots;
        std::vector<std::string_view> consumed = {slots::kDiffuseAlbedo, slots::kSpecularAlbedo,
                                                  slots::kNormalRoughness, slots::kViewDepth, slots::kMotionVectors};
        if (mKind == Kind::WholeFrame)
        {
            consumed.push_back(slots::kColorBeforeTransparency);
        }
        if (mKind == Kind::Surfaces)
        {
            consumed.insert(consumed.end(),
                            {slots::kDiffuseSignal, slots::kSpecularSignal, slots::kSurfaceTransmittance});
        }
        return consumed;
    }

private:
    Kind mKind;
};

} // namespace

// Guides cost about a tenth of the trace, so they are written only when a feature consumes them.
TEST(PathTracer_WritesGuidesForDenoisers)
{
    Headless h({"raytracing"});
    EXPECT(h.Frame().graphText.find("Frame.DiffuseAlbedo") == std::string::npos); // nobody reads them
    EXPECT(h.runner->AddFeature("denoiser", std::make_unique<GuideReader>()));
    const auto result = h.Frame();
    for (const char* name : {"Frame.DiffuseAlbedo", "Frame.SpecularAlbedo", "Frame.NormalRoughness", "Frame.ViewDepth",
                             "Frame.MotionVectors"})
    {
        EXPECT(result.graphText.find(name) != std::string::npos);
    }
    EXPECT(h.runner->SetParameter("raytracing.guides", "false"));
    EXPECT(h.Frame().graphText.find("Frame.ViewDepth") == std::string::npos);
}

TEST(PathTracer_DebugViewsAndFurnaceRun)
{
    Headless h({"raytracing", "tonemap"});
    // Every view: clustered meshes' 18 - 20, shadow pages 21, alpha tests 22, the hybrid's 23 - 25, the traced
    // indirect light's 26 - 28, water's 29 - 30 (black without water), the sea's 31 - 32.
    for (int view = 0; view < 33; ++view)
    {
        EXPECT(h.runner->SetParameter("raytracing.debugView", std::to_string(view)));
        EXPECT(h.Frame().validationErrors.empty());
    }
    EXPECT(!h.runner->SetParameter("raytracing.debugView", "33")); // past the sea's views (31 - 32)
    EXPECT(h.runner->SetParameter("raytracing.furnace", "true"));
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "false"));
    EXPECT(h.Frame().validationErrors.empty());
}

// The GI's irradiance and specular views are the paths' own estimate: in real time too, without ReSTIR or
// the radiance cache, which do not split their light by the first surface's lobes.
TEST(PathTracer_GiLobeViewsTraceThePathsAlone)
{
    Headless h({"raytracing", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "false"));
    EXPECT(h.Frame().graphText.find("ReSTIR") != std::string::npos);
    for (const char* view : {"16", "17"})
    {
        EXPECT(h.runner->SetParameter("raytracing.debugView", view));
        const auto result = h.Frame();
        EXPECT(result.graphText.find("ReSTIR") == std::string::npos);
        EXPECT(result.validationErrors.empty());
    }
}

// ReSTIR DI adds its three passes after the trace; from the second frame on the temporal pass reads
// the previous frame's primary hits and reservoirs, which swap with this frame's every frame.
TEST(PathTracer_ReSTIRResamplesAcrossFrames)
{
    Headless h({"raytracing", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.restirGi", "0"));
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    for (int frame = 0; frame < 4; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        for (const char* pass : {"ReSTIRDI.Initial", "ReSTIRDI.Temporal", "ReSTIRDI.Spatial"})
        {
            EXPECT(CountLines(result.commands, std::string("BeginEvent '") + pass + "'") == 1);
        }
        // This frame writes one set of buffers; from the second frame on it also reads the other.
        const bool history = frame > 0;
        const char* current = frame % 2 == 0 ? "PrimaryHits[0]" : "PrimaryHits[1]";
        const char* previous = frame % 2 == 0 ? "PrimaryHits[1]" : "PrimaryHits[0]";
        EXPECT(result.graphText.find(current) != std::string::npos);
        EXPECT((result.graphText.find(previous) != std::string::npos) == history);
    }
    const auto status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"restirDi\":true") != std::string::npos);
    EXPECT(status.find("\"restirGi\":false") != std::string::npos);
}

// ReSTIR runs by default only in real time (no accumulation), and DI only replaces NEE where there
// is one: not for BSDF-only paths, the furnace or the views that show no light.
TEST(PathTracer_ReSTIROnlyRunsForLitViews)
{
    Headless h({"raytracing", "tonemap"});
    auto restirPasses = [&] { return CountLines(h.Frame().commands, "BeginEvent 'ReSTIR"); };
    EXPECT(restirPasses() == 0); // accumulating
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(restirPasses() == 5); // DI and GI
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "1"));
    EXPECT(h.runner->SetParameter("raytracing.restirGi", "0"));
    EXPECT(h.runner->SetParameter("raytracing.restirDi", "2")); // also when accumulating
    EXPECT(restirPasses() == 3);
    EXPECT(h.runner->SetParameter("raytracing.debugView", "1")); // normals
    EXPECT(restirPasses() == 0);
    EXPECT(h.runner->SetParameter("raytracing.debugView", "8")); // direct light
    EXPECT(restirPasses() == 3);
    EXPECT(h.runner->SetParameter("raytracing.debugView", "0"));
    EXPECT(h.runner->SetParameter("raytracing.nee", "0"));
    EXPECT(restirPasses() == 0);
    EXPECT(h.runner->SetParameter("raytracing.nee", "1"));
    EXPECT(h.runner->SetParameter("raytracing.furnace", "1"));
    EXPECT(restirPasses() == 0);
    EXPECT(h.Frame().validationErrors.empty());
}

// ReSTIR GI: the trace writes the initial reservoirs, two passes reuse them; it runs with or
// without ReSTIR DI, and also without lights (the furnace), where all light is indirect or sky.
TEST(PathTracer_ReSTIRGIResamplesTheIndirectLight)
{
    Headless h({"raytracing", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.restirDi", "0"));
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    for (int frame = 0; frame < 3; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(CountLines(result.commands, "BeginEvent 'ReSTIRGI.Temporal'") == 1);
        EXPECT(CountLines(result.commands, "BeginEvent 'ReSTIRGI.Spatial'") == 1);
        EXPECT(CountLines(result.commands, "BeginEvent 'ReSTIRDI.") == 0);
        EXPECT(result.graphText.find("ReSTIRGI.InitialReservoirs") != std::string::npos);
        // History from the second frame on.
        EXPECT((result.graphText.find(frame % 2 == 0 ? "ReSTIRGI.History[1]" : "ReSTIRGI.History[0]") !=
                std::string::npos) == (frame > 0));
    }
    EXPECT(h.runner->SetParameter("raytracing.restirDi", "1"));
    const auto both = h.Frame();
    EXPECT(both.validationErrors.empty());
    EXPECT(CountLines(both.commands, "BeginEvent 'ReSTIR") == 5);
    EXPECT(h.runner->SetParameter("raytracing.furnace", "1"));
    const auto furnace = h.Frame();
    EXPECT(furnace.validationErrors.empty());
    EXPECT(CountLines(furnace.commands, "BeginEvent 'ReSTIRGI.") == 2);
    EXPECT(CountLines(furnace.commands, "BeginEvent 'ReSTIRDI.") == 0);
    const auto status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"restirGi\":true") != std::string::npos);
}

// A volume (smoke in the Cornell box): the plain kernel traces it, while ReSTIR,
// which does not model media, steps aside until it is gone.
TEST(PathTracer_VolumeTurnsReSTIROff)
{
    Headless h({"raytracing", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    h.scene->SetVolumes({{.enabled = true, .position = {0.0f, 0.0f, 0.0f}, .size = 1.2f}});
    for (int frame = 0; frame < 2; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(CountLines(result.commands, "BeginEvent 'ReSTIR") == 0);
        EXPECT(CountLines(result.commands, "DispatchRays 64x32x1") == 1);
    }
    EXPECT(h.scene->Get().volumes.size() == 1 && h.scene->Get().volumes[0].enabled == 1);
    EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"restirDi\":false") != std::string::npos);

    h.scene->SetVolumes({});
    const auto without = h.Frame();
    EXPECT(without.validationErrors.empty());
    EXPECT(CountLines(without.commands, "BeginEvent 'ReSTIRDI.") == 3);
}

// Particles that shade the sun (docs/architecture.md §8.44) have a kernel of their own, for the lookup slows every
// kernel it is compiled into: the paths, and the views they trace for the probe GI, run it while there are such shadows
// and the first one before and after.
TEST(PathTracer_ParticlesShadeInAKernelOfTheirOwn)
{
    air::renderer::SceneDesc desc = SmokyBox(0.0f);
    // How many traces of the next frame run a kernel, which has to be all of them.
    const auto traces = [](Headless& h, const std::string& kernel)
    {
        const air::renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const auto count = CountLines(result.commands, "SetPipeline pipeline 'PathTracer." + kernel + "'");
        EXPECT(CountLines(result.commands, "SetPipeline pipeline 'PathTracer.Trace") == count);
        return count;
    };
    Headless h({"raytracing", "tonemap"});
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, desc);
    h.scene->SetTimeStep(1.0f / 60.0f);
    EXPECT(traces(h, "Trace") == 1);
    desc.particles.emitters[0].shadow = 1.0f;
    h.scene->SetParticles(desc.particles);
    EXPECT(traces(h, "TraceParticles") == 1);
    desc.particles.emitters[0].shadow = 0.0f;
    h.scene->SetParticles(desc.particles);
    EXPECT(traces(h, "Trace") == 1);

    desc.particles.emitters[0].shadow = 1.0f;
    Headless probes({"raytracing", "probegi"});
    probes.scene = std::make_unique<air::renderer::Scene>(*probes.device, desc);
    EXPECT(probes.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(probes.runner->SetParameter("probegi.source", "1"));
    EXPECT(traces(probes, "TraceParticles") == 2);
}

// Real-time volumes (raytracing.volumeMarch, docs/architecture.md §8.13): not accumulating, the volume
// is ray marched over the trace's samples. The trace runs the kernel that lights the surfaces through
// the moment shadow maps, the maps render on the compute queue when the scene changes (not every
// frame), the probes run there beside the trace every frame (they wait for nothing on the graphics
// queue but the frame's start), and the march adds to the accumulation. Its debug views run.
// Accumulating, the volume is tracked again.
TEST(PathTracer_RealTimeVolumesAreMarched)
{
    Headless h({"raytracing", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    h.scene->SetVolumes({{.enabled = true, .position = {0.0f, 0.0f, 0.0f}, .size = 1.2f}});
    const auto first = h.Frame();
    EXPECT(first.validationErrors.empty());
    EXPECT(CountLines(first.commands, "SetPipeline pipeline 'PathTracer.TraceVolumeShadows'") == 1);
    EXPECT(CountLines(first.commands, "[Compute] BeginEvent 'VolumeMarch.Shadows'") == 1);
    EXPECT(CountLines(first.commands, "[Compute] BeginEvent 'VolumeMarch.Probes'") == 1);
    EXPECT(CountLines(first.commands, "BeginEvent 'VolumeMarch.March'") == 1);
    const auto second = h.Frame();
    EXPECT(second.validationErrors.empty());
    EXPECT(CountLines(second.commands, "BeginEvent 'VolumeMarch.Shadows'") == 0);
    EXPECT(CountLines(second.commands, "[Compute] BeginEvent 'VolumeMarch.Probes'") == 1);
    EXPECT(second.graphText.find("Compute: [1], waits for (0)\n") != std::string::npos);
    const std::string status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"volumeMarch\":true") != std::string::npos);
    EXPECT(status.find("\"volumeMarchLights\":1") != std::string::npos); // the ceiling panel
    for (const char* view : {"11", "12", "13", "8", "9", "1"})
    {
        EXPECT(h.runner->SetParameter("raytracing.debugView", view));
        EXPECT(h.Frame().validationErrors.empty());
    }
    EXPECT(h.runner->SetParameter("raytracing.debugView", "0"));
    // Another volume: the maps render again.
    h.scene->SetVolumes({{.enabled = true, .position = {0.0f, 0.0f, 0.0f}, .size = 1.2f},
                         {.enabled = true, .position = {0.3f, 0.2f, 0.0f}, .size = 0.8f, .seed = 4}});
    EXPECT(CountLines(h.Frame().commands, "BeginEvent 'VolumeMarch.Shadows'") == 1);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "1"));
    const auto tracked = h.Frame();
    EXPECT(tracked.validationErrors.empty());
    EXPECT(CountLines(tracked.commands, "BeginEvent 'VolumeMarch.") == 0);
    EXPECT(h.runner->SetParameter("raytracing.volumeMarch", "2"));
    EXPECT(CountLines(h.Frame().commands, "BeginEvent 'VolumeMarch.March'") == 1);
}

// Under a denoiser of the whole frame the real-time volumes keep it from reprojecting them with what
// lies behind them: the march describes them in its guides where they hide the surfaces, and the
// resolve also writes the frame without them (slots::kColorBeforeTransparency); the denoiser filters
// their light over frames. Accumulating there is no such frame.
TEST(PathTracer_RealTimeVolumesGuideDenoisers)
{
    Headless h({"raytracing", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    h.scene->SetVolumes({{.enabled = true, .position = {0.0f, 0.0f, 0.0f}, .size = 1.2f}});
    EXPECT(h.Frame().graphText.find("Frame.ColorBeforeVolumes") == std::string::npos); // nobody reads it
    EXPECT(h.runner->AddFeature("denoiser", std::make_unique<GuideReader>(GuideReader::Kind::WholeFrame)));
    const auto result = h.Frame();
    EXPECT(CountLines(result.commands, "BeginEvent 'VolumeMarch.Temporal'") == 0);
    EXPECT(result.validationErrors.empty());
    // The graph's passes in order, each with its accesses.
    const std::string& graph = result.graphText;
    const size_t march = graph.find("VolumeMarch.March (Compute)");
    const size_t resolve = graph.find("Frame.Resolve (Compute)");
    EXPECT(march != std::string::npos && resolve != std::string::npos && march < resolve);
    for (const char* guide : {"DiffuseAlbedo", "SpecularAlbedo", "NormalRoughness", "ViewDepth", "MotionVectors"})
    {
        const size_t write = graph.find(std::string("write Frame.") + guide + " as UAVCompute", march);
        EXPECT(write != std::string::npos && write < resolve);
    }
    EXPECT(graph.find("read  Frame.Samples as SRVCompute", resolve) != std::string::npos);
    EXPECT(graph.find("write Frame.ColorBeforeVolumes as UAVCompute", resolve) != std::string::npos);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "1"));
    EXPECT(h.runner->SetParameter("raytracing.volumeMarch", "2"));
    const auto accumulating = h.Frame();
    EXPECT(accumulating.validationErrors.empty());
    EXPECT(CountLines(accumulating.commands, "BeginEvent 'VolumeMarch.March'") == 1);
    EXPECT(accumulating.graphText.find("Frame.ColorBeforeVolumes") == std::string::npos);
}

// Under a denoiser of the surfaces alone (NRD) the path tracer writes their indirect light split by lobe
// (the trace, then ReSTIR GI adds its own) and, with denoiseDirect, the area lights' diffuse direct light
// (ReSTIR DI's shading too; without, the direct light passes the denoiser), the guides keep describing
// the surfaces, and the volumes' layer is filtered over frames by VolumeMarch.Temporal, which also
// writes what it lets through of the surfaces' light.
TEST(PathTracer_SignalsForDenoisersOfSurfaces)
{
    Headless h({"raytracing", "tonemap"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->AddFeature("denoiser", std::make_unique<GuideReader>(GuideReader::Kind::Surfaces)));
    for (const char* direct : {"false", "true"})
    {
        EXPECT(h.runner->SetParameter("raytracing.denoiseDirect", direct));
        const auto plain = h.Frame();
        EXPECT(plain.validationErrors.empty());
        for (const char* pass :
             {"PathTracer.Trace (RayTracing)", "ReSTIRDI.Spatial (Compute)", "ReSTIRGI.Spatial (Compute)"})
        {
            const bool restirDi = std::string(pass).find("ReSTIRDI") != std::string::npos;
            const size_t at = plain.graphText.find(pass);
            EXPECT(at != std::string::npos);
            const size_t next = plain.graphText.find("\n  [", at);
            for (const char* signal :
                 {"write Frame.DiffuseSignal as UAVCompute", "write Frame.SpecularSignal as UAVCompute"})
            {
                // ReSTIR DI writes both signals' textures (the specular one untouched) when it adds to them.
                const bool writes = !restirDi || std::string(direct) == "true";
                const size_t write = plain.graphText.find(signal, at);
                EXPECT((write != std::string::npos && write < next) == writes);
            }
        }
    }
    h.scene->SetVolumes({{.enabled = true, .position = {0.0f, 0.0f, 0.0f}, .size = 1.2f}});
    for (int frame = 0; frame < 2; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const std::string& graph = result.graphText;
        const size_t march = graph.find("VolumeMarch.March (Compute)");
        const size_t temporal = graph.find("VolumeMarch.Temporal (Compute)");
        EXPECT(march != std::string::npos && temporal != std::string::npos && march < temporal);
        EXPECT(graph.find("write Frame.MotionVectors as UAVCompute", march) == std::string::npos);
        EXPECT(graph.find("write Frame.SurfaceTransmittance as UAVCompute", temporal) != std::string::npos);
        EXPECT(graph.find("Frame.ColorBeforeVolumes") == std::string::npos);
        // The second frame continues the first's filtered layer.
        const std::string past =
            "read  VolumeMarch.FilteredLayer[" + std::to_string((frame + 1) % 2) + "] as SRVCompute";
        EXPECT((graph.find(past) != std::string::npos) == (frame > 0));
    }
}

// The real-time clouds (CloudMarcher.h): in real time their maps are made before the trace, which reads
// them; the shadow map only when the clouds change, the layer from its history from the second frame on.
// While accumulating (cloudMarch=1) paths walk through the clouds and no map is made.
TEST(PathTracer_RealTimeCloudsMarchIntoMaps)
{
    Headless h({"raytracing", "tonemap"});
    air::renderer::Clouds clouds;
    clouds.enabled = true;
    clouds.bottom = 1500.0f;
    clouds.top = 2500.0f;
    h.scene->SetClouds(clouds);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    for (int frame = 0; frame < 3; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const std::string& graph = result.graphText;
        EXPECT((graph.find("Clouds.Shadow (Compute)") != std::string::npos) == (frame == 0));
        const size_t light = graph.find("Clouds.Light (Compute)");
        EXPECT((light != std::string::npos) == (frame == 0));
        const size_t sky = graph.find("Clouds.Sky (Compute)");
        const size_t march = graph.find("Clouds.March (Compute)");
        const size_t reconstruct = graph.find("Clouds.Reconstruct (Compute)");
        const size_t trace = graph.find("PathTracer.Trace");
        EXPECT((sky != std::string::npos) == (frame == 0));
        EXPECT(march != std::string::npos && reconstruct != std::string::npos);
        EXPECT(reconstruct < trace && march < reconstruct);
        EXPECT(frame > 0 || light < sky);
        for (const char* volume : {"Clouds.LightVolume", "Clouds.LightBounce"})
        {
            const std::string read = std::string("read  ") + volume + " as SRVCompute";
            if (sky != std::string::npos)
            {
                EXPECT(graph.find(read, sky) < march);
            }
            EXPECT(graph.find(read, march) < reconstruct);
            EXPECT(graph.find(read, reconstruct) >= trace);
        }
        EXPECT(graph.find("read  Clouds.SkyMap", trace) != std::string::npos);
        EXPECT(graph.find("read  Clouds.Layer[" + std::to_string(frame % 2) + "] as SRVCompute", trace) !=
               std::string::npos);
        const std::string past = "read  Clouds.Layer[" + std::to_string((frame + 1) % 2) + "] as SRVCompute";
        EXPECT((graph.find(past, reconstruct) < trace) == (frame > 0));
    }
    EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"cloudMarch\":true") != std::string::npos);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "1"));
    const auto accumulated = h.Frame();
    EXPECT(accumulated.validationErrors.empty());
    EXPECT(accumulated.graphText.find("Clouds.") == std::string::npos);
    // The wind moving the detail over the base (67 m in a 10 s step) renders the shadow map again;
    // stilled, it stays.
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.cloudWindStep", "10"));
    for (int frame = 0; frame < 2; ++frame)
    {
        const auto moving = h.Frame();
        EXPECT(moving.graphText.find("Clouds.Shadow (Compute)") != std::string::npos);
        EXPECT(moving.graphText.find("Clouds.Sky (Compute)") != std::string::npos);
        EXPECT(moving.graphText.find("Clouds.Light (Compute)") == std::string::npos);
    }
    EXPECT(h.runner->SetParameter("raytracing.cloudWindStep", "0"));
    EXPECT(h.Frame().graphText.find("Clouds.Shadow (Compute)") == std::string::npos);
}

TEST(PathTracer_CloudMarchTracksMotionStrideAndDropsHistoryOnCuts)
{
    Headless h({"raytracing"});
    h.camera.verticalFov = 0.36f;
    air::renderer::Clouds clouds;
    clouds.enabled = true;
    h.scene->SetClouds(clouds);
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    // At 64 x 32 stationary frames need 2 x 1 groups. At 2.5 pixels the moving grid
    // has ceil(64/2.5) x ceil(32/2.5) rays and needs 4 x 2 workgroups.
    EXPECT(h.runner->SetParameter("raytracing.cloudWindStep", "0"));
    auto check = [&](bool history, bool updateSky, bool neural = true, bool fineGrid = false, bool segments = false)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const auto& commands = result.commands;
        const auto pass = std::find_if(commands.begin(), commands.end(), [](const std::string& command)
                                       { return command.find("BeginEvent 'Clouds.March'") != std::string::npos; });
        const auto dispatch = std::find_if(pass, commands.end(), [](const std::string& command)
                                           { return command.find("Dispatch ") != std::string::npos; });
        const char* groups = fineGrid ? "Dispatch 4x2x1" : "Dispatch 2x1x1";
        EXPECT(dispatch != commands.end() && dispatch->find(groups) != std::string::npos);
        EXPECT(CountLines(commands, "SetPipeline pipeline 'Clouds.March.Neural") == (neural ? 1u : 0u));
        EXPECT(CountLines(commands, "SetPipeline pipeline 'Clouds.March.NeuralSegment") == (segments ? 1u : 0u));
        const auto& graph = result.graphText;
        EXPECT((graph.find("Clouds.Sky (Compute)") != std::string::npos) == updateSky);
        const auto start = graph.find("Clouds.Reconstruct (Compute)");
        const auto end = graph.find("PathTracer.Trace", start);
        EXPECT(start != std::string::npos && end != std::string::npos);
        EXPECT((graph.find("read  Clouds.Layer[", start) < end) == history);
        EXPECT((graph.find("read  Clouds.LayerDepth[", start) < end) == history);
    };
    check(false, true);
    check(true, false);
    // Switching the lighting model must not blend the previous model's output.
    EXPECT(h.runner->SetParameter("raytracing.cloudNeuralSegments", "1"));
    check(false, true, true, false, true);
    check(true, false, true, false, true);
    EXPECT(h.runner->SetParameter("raytracing.cloudLightSamples", "9"));
    check(false, true, false);
    EXPECT(h.runner->SetParameter("raytracing.cloudLightSamples", "8"));
    check(false, true, true, false, true);
    EXPECT(h.runner->SetParameter("raytracing.cloudNeuralLight", "0"));
    check(false, true, false);
    check(true, false, false);
    EXPECT(h.runner->SetParameter("raytracing.cloudNeuralSegments", "0"));
    EXPECT(h.runner->SetParameter("raytracing.cloudNeuralLight", "1"));
    check(false, true);
    check(true, false);
    // At this FOV a turn by 0.08 rad moves the image more than five pixels,
    // but does not introduce any parallax. Both histories should survive.
    h.camera.yaw += 0.08f;
    check(true, false, true, true);
    check(true, false, true, true);
    EXPECT(h.runner->SetParameter("raytracing.cloudMotionStride", "2.25"));
    check(false, true);
    h.camera.yaw += 0.08f;
    check(true, false, true, true);
    EXPECT(h.runner->SetParameter("raytracing.cloudMotionStride", "4"));
    check(false, true);
    h.camera.yaw += 0.08f;
    check(true, false);
    check(true, false);
    h.camera.yaw += 0.6f;
    check(false, false);
    check(true, false);
    h.camera.position.y = clouds.bottom + 100.0f;
    check(false, true);
    check(true, false);
    clouds.profile = air::renderer::CloudProfile::Maritime;
    h.scene->SetClouds(clouds);
    check(false, true);
    check(true, false);
    h.camera.position.x += 500.0f;
    check(false, true);
    EXPECT(h.runner->SetParameter("raytracing.cloudLightSamples", "10"));
    check(false, true, false);
    EXPECT(h.runner->SetParameter("raytracing.cloudLightSamples", "8"));
    clouds.extinction = 0.005f;
    h.scene->SetClouds(clouds);
    check(false, true, false);
    clouds.extinction = 0.05f;
    clouds.profile = air::renderer::CloudProfile::Stratocumulus;
    h.scene->SetClouds(clouds);
    check(false, true, false);
    check(true, true, false);
    // A deck needs the moving grid and the depth history too. A fast cut
    // must not carry the departing bank into the newly visible sky.
    EXPECT(h.runner->SetParameter("raytracing.cloudMotionStride", "2.5"));
    check(false, true, false);
    h.camera.position.x += 40.0f;
    check(true, true, false, true);
    h.camera.position.x += 150.0f;
    check(false, true, false, true);
    for (int i = 0; i < 7; ++i)
        check(true, true, false, true);
    check(true, true, false);
    h.camera.yaw += 0.6f;
    check(false, true, false, true);
}

TEST(PathTracer_CloudLightingFollowsDensityAndSun)
{
    Headless h({"raytracing"});
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    air::renderer::Clouds clouds;
    clouds.enabled = true;
    clouds.top = clouds.bottom + 800.0f;
    clouds.profile = air::renderer::CloudProfile::Maritime;
    h.scene->SetClouds(clouds);
    auto check = [&](bool bake, bool read)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT((result.graphText.find("Clouds.Light (Compute)") != std::string::npos) == bake);
        EXPECT((result.graphText.find("read  Clouds.LightVolume") != std::string::npos) == read);
    };
    check(true, true);
    h.camera.position.x += 130.0f;
    check(false, true);
    auto sky = h.scene->Desc().sky;
    sky.physical = true;
    sky.sunElevation = 13.0f;
    h.scene->SetSky(sky);
    check(true, true);
    check(false, true);
    ++clouds.seed;
    h.scene->SetClouds(clouds);
    check(true, true);
    clouds.profile = air::renderer::CloudProfile::Stratocumulus;
    h.scene->SetClouds(clouds);
    check(false, false);
    clouds.profile = air::renderer::CloudProfile::Cumulus;
    h.scene->SetClouds(clouds);
    check(true, true);
}

TEST(PathTracer_CloudMarchReachesPastTheSoftenedNearField)
{
    using namespace air::pt::gpu;
    // A camera inside a translucent bank spends a lighting sample at every probe. The original fine grid
    // ended while extinction was still reduced, exposing clear sky even with another bank at 1.2 km.
    const air::u32 budget = air::pt::CloudMarchSettings{}.steps;
    const float first = 3.5f * 0.67f;
    const float growth = 0.022f * 0.67f * 0.67f;
    float t = 0.0f;
    bool reachedBank = false;
    for (air::u32 i = 0; i < budget; ++i)
    {
        if (i == 3 * budget / 4)
        {
            EXPECT(t >= kCloudNearReach);
        }
        reachedBank |= t >= 1200.0f && t < 1400.0f;
        const float fine = std::sqrt(first * first + 4.0f * growth * t) + growth;
        const float step = CloudNearStep(fine, t, i, budget);
        EXPECT(step >= fine && step <= 250.0f);
        if (i < budget / 4)
        {
            EXPECT(step == fine);
        }
        t += step;
    }
    EXPECT(reachedBank);
    EXPECT(CloudNearStep(8.0f, 2500.0f, budget - 1, budget) == 8.0f);
    EXPECT(CloudNearStep(3.0f, 100.0f, 95, 512) == 3.0f);
    EXPECT(CloudNearStep(3.0f, 100.0f, 7, 8) <= 250.0f);
}

// The moving layer's history (CloudMarchShared.h, docs/clouds/history.md): a thin edge that moved by a fraction of a
// pixel keeps its history, however much the opacity it shows changed; newly exposed sky, a stale layer behind and an
// invalid depth take this frame's march.
TEST(PathTracer_CloudHistoryKeepsTheSameLayerAndDropsAStaleOne)
{
    using namespace air::pt::gpu;
    // Transmittance now and in the history, the range of the nine rays around the pixel, the history's luminance and
    // the luminance range of those rays (nits), and the depth mismatch.
    struct Case
    {
        const char* name;
        float now, then, lo, hi, luma, lumaLo, lumaHi, mismatch;
    };
    const Case thinEdge{"subpixel move of a thin edge", 0.55f, 0.25f, 0.08f, 0.96f, 900.0f, 40.0f, 2600.0f, 0.02f};
    const Case uncertain{"translucent edge, uncertain depth", 0.82f, 0.88f, 0.30f, 0.98f, 400.0f, 30.0f, 900.0f, 0.6f};
    const Case revealed{"newly exposed sky", 0.98f, 0.10f, 0.95f, 1.0f, 2400.0f, 30.0f, 80.0f, 0.02f};
    const Case behind{"a layer behind the old one", 0.04f, 0.06f, 0.0f, 0.2f, 1500.0f, 1100.0f, 2000.0f, 0.55f};
    const Case brighter{"light the rays no longer see", 0.05f, 0.05f, 0.0f, 0.1f, 5200.0f, 900.0f, 1400.0f, 0.01f};
    auto conflict = [](const Case& c, float mismatch)
    { return CloudHistoryConflict(c.now, c.then, c.lo, c.hi, c.luma, c.lumaLo, c.lumaHi, mismatch); };
    // The test before: the change of opacity against the interpolated march rejected the thin edge outright.
    EXPECT(CloudRamp(0.085f, 0.32f, std::abs(thinEdge.now - thinEdge.then)) > 0.9f);
    EXPECT(conflict(thinEdge, thinEdge.mismatch) < 0.01f);
    EXPECT(conflict(uncertain, uncertain.mismatch) < 0.01f);
    for (const Case& c : {revealed, behind, brighter})
    {
        EXPECT(conflict(c, c.mismatch) > 0.99f);
        EXPECT(CloudMovingRefresh(conflict(c, c.mismatch), 3.0f, 0.0f) > 0.99f);
    }
    // A depth never written or not finite matches nothing, even where the opacity agrees.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (float invalid : {0.0f, -1.0f, nan, inf})
    {
        EXPECT(CloudDepthMismatch(invalid, 3000.0f) >= 1e30f);
        EXPECT(conflict(uncertain, CloudDepthMismatch(invalid, 3000.0f)) == 1.0f);
    }
    EXPECT(std::abs(CloudDepthMismatch(3100.0f, 3000.0f) - 100.0f / 3040.0f) < 1e-6f);
    // The same layer keeps a share of its history under large projected motion, more of it between the rays
    // than on them; parallax across many blocks takes the march.
    float last = 0.0f;
    for (float parallax : {0.5f, 1.5f, 3.0f, 5.0f, 8.0f, 16.0f, 32.0f})
    {
        const float between = CloudMovingRefresh(conflict(thinEdge, thinEdge.mismatch), parallax, 0.0f);
        const float onRay = CloudMovingRefresh(conflict(thinEdge, thinEdge.mismatch), parallax, 1.0f);
        EXPECT(between >= last && between < onRay + 1e-6f);
        EXPECT(parallax > 10.0f || between <= 0.41f);
        last = between;
    }
    EXPECT(last == 1.0f);
    EXPECT(CloudMovingRefresh(0.0f, 8.0f, 0.0f) < 0.45f);
}

// Where a near cloud moved on, the pixel sees past it to a depth near the horizon, without parallax, while its
// history still holds the cloud (CloudMovingReplace): that history conflicts with the clear rays around it and takes
// the march, or it trails behind the cloud as specks. The same layer keeps the still camera's share below a tenth of
// a pixel of parallax and the moving refresh from half a pixel; a turn's interleaved rays keep the stationary tests.
TEST(PathTracer_CloudConflictTakesTheMarchWithoutParallax)
{
    using namespace air::pt::gpu;
    // The fringe of the near cloud in the history; clear rays around the pixel now, at the same depth.
    const float movedOn = CloudHistoryConflict(0.99f, 0.55f, 0.97f, 1.0f, 900.0f, 0.0f, 40.0f, 0.02f);
    EXPECT(movedOn > 0.99f);
    const float stationary = 0.18f; // what a still camera's tests take of the march for that change of opacity
    for (float parallax : {0.0f, 0.02f, 0.1f, 0.3f, 0.5f, 3.0f})
    {
        EXPECT(CloudMovingReplace(stationary, movedOn, parallax, 0.0f, 0.0f) > 0.99f);
        const float same = CloudMovingReplace(stationary, 0.0f, parallax, 0.0f, 0.0f);
        EXPECT(parallax > 0.1f || std::abs(same - stationary) < 1e-6f);
        EXPECT(parallax < 0.5f || std::abs(same - CloudMovingRefresh(0.0f, parallax, 0.0f)) < 1e-6f);
    }
    EXPECT(std::abs(CloudMovingReplace(stationary, movedOn, 0.0f, 0.0f, 1.0f) - stationary) < 1e-6f);
}

// A moving pixel's light comes from the distances its rays cross (CloudMarchShared.h): from one distance it has no
// spread and the layer follows it there; from two, translation moves the parts apart by the difference of their
// parallaxes, and the layer follows the nearer part, which it carries furthest.
TEST(PathTracer_CloudDepthSpreadFollowsTheNearerLight)
{
    using namespace air::pt::gpu;
    // The opacity-weighted means of 1 / distance and 1 / distance^2 the march writes (Clouds.MarchedDepth), of light
    // from the distances `t` with the weights `w`.
    struct Moments
    {
        float m1 = 0.0f;
        float m2 = 0.0f;
    };
    auto moments = [](std::initializer_list<std::pair<float, float>> parts)
    {
        Moments m;
        float weights = 0.0f;
        for (const auto& [t, w] : parts)
        {
            weights += w;
            m.m1 += w / t;
            m.m2 += w / (t * t);
        }
        m.m1 /= weights;
        m.m2 /= weights;
        return m;
    };
    for (float t : {300.0f, 3000.0f, 30000.0f})
    {
        const Moments one = moments({{t, 0.7f}});
        EXPECT(CloudDepthSpread(one.m1, one.m2) < 1e-3f);
        EXPECT(std::abs(CloudFrontDepth(one.m1, one.m2) - t) < 1e-3f * t);
    }
    // Light from 2 and 6 km in equal parts: a harmonic mean of 3 km, whose parallax the parts' parallaxes (1.5 and
    // 0.5 times it) leave by half on either side. The layer follows the nearer part.
    const Moments two = moments({{2000.0f, 0.5f}, {6000.0f, 0.5f}});
    EXPECT(std::abs(1.0f / two.m1 - 3000.0f) < 1.0f);
    EXPECT(std::abs(CloudDepthSpread(two.m1, two.m2) - 0.5f) < 1e-3f);
    EXPECT(std::abs(CloudFrontDepth(two.m1, two.m2) - 2000.0f) < 2.0f);
    // The further apart the parts, the more the light spreads and the nearer the layer lies to the camera.
    float spread = 0.0f;
    float front = 1e30f;
    for (float far : {2500.0f, 4000.0f, 8000.0f, 20000.0f})
    {
        const Moments m = moments({{2000.0f, 0.6f}, {far, 0.4f}});
        EXPECT(CloudDepthSpread(m.m1, m.m2) > spread);
        EXPECT(CloudFrontDepth(m.m1, m.m2) < 1.0f / m.m1 && CloudFrontDepth(m.m1, m.m2) < front);
        spread = CloudDepthSpread(m.m1, m.m2);
        front = CloudFrontDepth(m.m1, m.m2);
    }
    // The wind carries the detail half its step past the base the history follows, and lifts it a quarter of it.
    const air::hlsl::float3 slip = CloudDetailSlip(air::hlsl::float3(6.0f, 0.0f, -8.0f));
    EXPECT(std::abs(slip.x - 3.0f) < 1e-6f && std::abs(slip.y - 2.5f) < 1e-6f && std::abs(slip.z + 4.0f) < 1e-6f);
}

// A history that drifts from its light each frame trails it (CloudDriftRefresh): the share of the march it takes
// keeps that trail at kCloudDriftBound pixels however fast the drift, from translation across a spread of depths
// and from the wind's slip alike; a breeze's slip of a twentieth of a pixel or less keeps the history whole.
TEST(PathTracer_CloudDriftRefreshBoundsTheTrail)
{
    using namespace air::pt::gpu;
    EXPECT(CloudDriftRefresh(0.0f, 0.0f) == 0.0f);
    EXPECT(CloudDriftRefresh(0.0f, 0.05f) == 0.0f);
    EXPECT(std::abs(CloudDriftRefresh(kCloudDriftBound, 0.0f) - 0.5f) < 1e-6f);
    EXPECT(std::abs(CloudDriftRefresh(0.0f, kCloudDriftBound + 0.05f) - 0.5f) < 1e-6f);
    EXPECT(std::abs(CloudDriftRefresh(0.3f, 0.45f) - CloudDriftRefresh(0.5f, 0.05f)) < 1e-6f);
    float last = 0.0f;
    for (float drift : {0.02f, 0.1f, 0.3f, 1.0f, 4.0f, 20.0f})
    {
        const float refresh = CloudDriftRefresh(drift, 0.0f);
        EXPECT(refresh > last && CloudDriftRefresh(drift, 0.3f) > refresh);
        last = refresh;
        // The trail of a history taking that share of a march without it, frame after frame.
        float trail = 0.0f;
        for (int frame = 0; frame < 400; ++frame)
        {
            trail = (1.0f - refresh) * (trail + drift);
        }
        EXPECT(std::abs(trail - kCloudDriftBound) < 1e-3f);
    }
    EXPECT(last > 0.99f);
}

// The clouds' motion vectors follow the layer back along the camera's motion and the wind's step, as the
// reconstruction finds their history (CloudPreviousPixel in Integrator.hlsli, Clouds.Reconstruct): flying,
// strafing and panning, a point of the layer projects where it was in the frame before.
TEST(PathTracer_CloudMotionFollowsTheWindAndTheCamera)
{
    using cloudmotion::CameraProject;
    using cloudmotion::CameraRayDirection;
    using namespace air::hlsl;
    auto camera = [](float3 eye, float3 forward)
    {
        forward = normalize(forward);
        const float3 right = normalize(cross(forward, float3(0.0f, 1.0f, 0.0f)));
        const float3 up = cross(right, forward);
        air::pt::gpu::CameraData c{};
        c.position = float4(eye.x, eye.y, eye.z, std::tan(0.5f * 1.0472f));
        c.forward = float4(forward.x, forward.y, forward.z, 1280.0f / 720.0f);
        c.right = float4(right.x, right.y, right.z, 0.0f);
        c.up = float4(up.x, up.y, up.z, 0.0f);
        return c;
    };
    const float2 size(1280.0f, 720.0f);
    const float3 eye(0.0f, 2000.0f, 0.0f);
    const float3 view(0.0f, 0.02f, -1.0f);
    struct Motion
    {
        const char* name;
        float3 eye;
        float3 forward;
        float3 wind;
    };
    const Motion motions[] = {
        {"fly", eye + float3(0.0f, 0.0f, -8.0f), view, float3(0.0f, 0.0f, 0.0f)},
        {"strafe", eye + float3(8.0f, 0.0f, 0.0f), view, float3(0.0f, 0.0f, 0.0f)},
        {"pan", eye, float3(0.035f, 0.02f, -1.0f), float3(0.0f, 0.0f, 0.0f)},
        {"wind", eye, view, float3(20.0f, 0.0f, -6.0f)},
        {"fly in the wind", eye + float3(0.0f, 0.0f, -8.0f), view, float3(20.0f, 0.0f, -6.0f)},
    };
    const auto before = camera(eye, view);
    for (const Motion& m : motions)
    {
        const auto now = camera(m.eye, m.forward);
        for (float2 pixel : {float2(640.5f, 360.5f), float2(1100.5f, 500.5f), float2(150.5f, 120.5f)})
        {
            // A point of the layer 4 km away along this pixel's ray, and where the wind had it a frame before.
            const float3 d = CameraRayDirection(now, pixel, size);
            const float depth = 4000.0f;
            const float3 point = m.eye + d * depth;
            const float2 truth = CameraProject(before, point - m.wind, 1.0f, size);
            const float3 p = cloudmotion::Xyz(now.position) + d * depth - float3(m.wind.x, 0.0f, m.wind.z);
            const float2 previous = CameraProject(before, p, 1.0f, size);
            EXPECT(length(previous - truth) < 2e-3f);
            // Without the wind's step the vector misses the history by the step's projection.
            const float2 still = CameraProject(before, point, 1.0f, size);
            EXPECT(length(m.wind) == 0.0f || length(still - truth) > 1.0f);
        }
    }
}

// The layer's history through a flight (Null backend): it survives a turn, translation, its start and stop, and
// wind steps that wrap the clouds' tile; a cut, a reset of the scene and a change of its stride drop it.
TEST(PathTracer_CloudHistoryFollowsMotionAndWindAndDropsOnCuts)
{
    Headless h({"raytracing", "tonemap"});
    air::renderer::Clouds clouds;
    clouds.enabled = true;
    h.scene->SetClouds(clouds);
    h.camera.position = {0.0f, 2000.0f, 0.0f};
    h.camera.pitch = 0.02f;
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.cloudWindStep", "0"));
    // history: the reconstruction reads the layer and depth of the frame before; moving: the march runs on the moving
    // grid (ceil(64 / 2.5) x ceil(32 / 2.5) rays, 4 x 2 groups) instead of one ray per 4 x 4 block (2 x 1 groups).
    auto check = [&](bool history, bool moving)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const auto& commands = result.commands;
        const auto pass = std::find_if(commands.begin(), commands.end(), [](const std::string& command)
                                       { return command.find("BeginEvent 'Clouds.March'") != std::string::npos; });
        const auto dispatch = std::find_if(pass, commands.end(), [](const std::string& command)
                                           { return command.find("Dispatch ") != std::string::npos; });
        EXPECT(dispatch != commands.end() &&
               dispatch->find(moving ? "Dispatch 4x2x1" : "Dispatch 2x1x1") != std::string::npos);
        const auto& graph = result.graphText;
        const auto start = graph.find("Clouds.Reconstruct (Compute)");
        const auto end = graph.find("PathTracer.Trace", start);
        EXPECT(start != std::string::npos && end != std::string::npos);
        EXPECT((graph.find("read  Clouds.Layer[", start) < end) == history);
        EXPECT((graph.find("read  Clouds.LayerDepth[", start) < end) == history);
    };
    check(false, false); // start
    check(true, false);  // still
    // Flying forward 8 m a frame below the layer, and strafing: translation keeps the history on the moving grid.
    for (int frame = 0; frame < 4; ++frame)
    {
        h.camera.position.z -= 8.0f;
        check(true, true);
    }
    h.camera.position.x += 8.0f;
    check(true, true);
    // A fast pan, more than five pixels a frame at this size.
    h.camera.yaw += 0.08f;
    check(true, true);
    // The stop: the grid stays in motion through seven still frames, then returns to the Bayer pattern.
    for (int frame = 0; frame < 7; ++frame)
    {
        check(true, true);
    }
    check(true, false);
    // Wind steps across the wrap of the clouds' tile keep the history: at 12 m/s the base offset reaches half the
    // 25.6 km tile after 1066.7 s, and a step of 10 s carries it 120 m, not a tile.
    EXPECT(h.runner->SetParameter("raytracing.cloudTime", "1060"));
    check(true, false);
    EXPECT(h.runner->SetParameter("raytracing.cloudWindStep", "10"));
    for (int frame = 0; frame < 3; ++frame)
    {
        check(true, false);
    }
    EXPECT(h.runner->SetParameter("raytracing.cloudWindStep", "0"));
    check(true, false);
    // A cut: a jump of 400 m.
    h.camera.position.x += 400.0f;
    check(false, true);
    check(true, true);
    // A reset of the scene also restarts the grid.
    ++clouds.seed;
    h.scene->SetClouds(clouds);
    check(false, false);
    check(true, false);
}
