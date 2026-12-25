#include "TestHelpers.h"

#include "air/renderer/Parameters.h"
#include "air/scenes/Scenes.h"

using namespace air;
using namespace airtest;

// Parameters added after Group() belong to it (the editor folds them under it; reports list it); those added
// before any are the main ones.
TEST(Parameters_Groups)
{
    renderer::ParameterSet params;
    u32 a = 0;
    u32 b = 0;
    bool c = false;
    params.Add("main", &a, "a main parameter");
    params.Group("Advanced");
    params.Add("tuning", &b, "a tuning");
    params.Add("check", &c, "a check");
    const auto& entries = params.Entries();
    EXPECT(entries.size() == 3 && entries[0].group.empty());
    EXPECT(entries[1].group == "Advanced" && entries[2].group == "Advanced");
    const json::Value out = params.ToJson();
    EXPECT(out.Find("main")->Find("group") == nullptr);
    EXPECT(out.Find("tuning")->Find("group")->AsString() == "Advanced");
}

TEST(Parameters_ParseValidateAndVersion)
{
    renderer::ParameterSet params;
    u32 count = 1;
    float scale = 1.0f;
    bool enabled = false;
    params.Add("count", &count, "a count", 1, 10);
    params.Add("scale", &scale, "a scale", 0.0f, 2.0f);
    params.Add("enabled", &enabled, "a switch");

    std::string error;
    EXPECT(params.Set("count", "7") && count == 7);
    EXPECT(params.Set("scale", "1.5") && scale == 1.5f);
    EXPECT(params.Set("enabled", "true") && enabled);
    EXPECT(params.GetVersion() == 3);

    EXPECT(!params.Set("count", "11", &error) && count == 7);
    EXPECT(!params.Set("count", "x", &error));
    EXPECT(!params.Set("scale", "3", &error));
    EXPECT(!params.Set("enabled", "maybe", &error));
    EXPECT(!params.Set("unknown", "1", &error) && error.find("unknown") != std::string::npos);
    EXPECT(params.GetVersion() == 3);
    EXPECT(params.ToJson().Dump(0).find(
               "\"count\":{\"description\":\"a count\",\"max\":10,\"min\":1,\"type\":\"u32\",\"value\":7}") !=
           std::string::npos);
}

TEST(FeatureRegistry_BuiltinFeaturesAreRegistered)
{
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    EXPECT(registry.Find("raytracing") != nullptr);
    EXPECT(registry.Find("example") != nullptr);
    EXPECT(registry.Create("does-not-exist") == nullptr);
    for (const auto& info : registry.List())
    {
        EXPECT(!info.description.empty());
    }
}

TEST(FrameRunner_NoFeaturesStillValid)
{
    Headless h({});
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(result.graphStats.passCount == 0);
}

// Command lines, saved settings and scripts from before a feature was renamed.
TEST(FrameRunner_TakesTheNameAFeatureOnceHad)
{
    Headless h({"pathtracer", "tonemap"});
    renderer::RenderFeature* feature = h.runner->FindFeature("raytracing");
    EXPECT(feature != nullptr);
    EXPECT(h.runner->FindFeature("pathtracer") == feature);
    std::string error;
    EXPECT(h.runner->SetParameter("pathtracer.spp", "3", &error));
    EXPECT(h.runner->GetParameter("raytracing.spp") == "3");
    EXPECT(h.runner->SetParameter("raytracing.spp", "2", &error));
    EXPECT(h.runner->GetParameter("pathtracer.spp") == "2");
    EXPECT(!h.runner->SetParameter("pathtracers.spp", "1", &error));
    EXPECT(h.Frame().validationErrors.empty());
}

TEST(FrameRunner_MultipleFramesKeepStateConsistent)
{
    Headless h({"raytracing", "example"});
    for (int i = 0; i < 5; ++i)
    {
        auto result = h.Frame();
        EXPECT(result.frameIndex == u64(i));
        EXPECT(result.validationErrors.empty());
    }
}

// FrameRunner keeps transient memory in a pool: after the first frame, frames like it create no heap
// and no resource, and the reused resources' states stay consistent (no validation errors).
TEST(FrameRunner_PoolsTransientsAcrossFrames)
{
    Headless h({"raytracing", "example"});
    for (int i = 0; i < 4; ++i)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(result.graphStats.transientResourceCount > 0);
        if (i > 0)
        {
            EXPECT(result.graphStats.transientHeapsCreated == 0 && result.graphStats.transientResourcesCreated == 0);
            EXPECT(result.graphStats.transientResourcesReused == result.graphStats.transientResourceCount);
        }
        EXPECT(result.transientPool.heaps == 1);
    }
}

TEST(FrameRunner_ReleasesAllMemoryOnShutdown)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, scenes::MakeCornellBox());
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 32});
        runner.AddFeature("raytracing", registry.Create("raytracing"));
        runner.AddFeature("example", registry.Create("example"));
        runner.RenderFrame(scene.Get(), scene.Desc().camera);
        runner.RenderFrame(scene.Get(), scene.Desc().camera);
    }
    device->WaitIdle();
    const auto stats = device->GetMemoryStats();
    EXPECT(stats.liveBuffers == 0 && stats.liveTextures == 0);
    for (const auto& location : stats.perLocation)
    {
        EXPECT(location.allocationCount == 0);
    }
}

// Rendering below the output size: the Scene stage gets its own smaller target, and without an
// Upscale feature FrameRunner fills the output with its bilinear upscale before the Post stage.
TEST(FrameRunner_RenderScaleUpscalesBeforePostFeatures)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, scenes::MakeCornellBox());
        renderer::FrameRunner runner(*device, tasks,
                                     {.width = 64, .height = 36, .renderScale = 0.5f, .captureGraph = true});
        EXPECT(runner.GetRenderWidth() == 32 && runner.GetRenderHeight() == 18);
        // Added out of order on purpose: stages decide the order, not the call order.
        EXPECT(runner.AddFeature("tonemap", registry.Create("tonemap")));
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
        EXPECT(result.validationErrors.empty());
        const size_t trace = result.graphText.find("PathTracer.Trace");
        const size_t upscale = result.graphText.find("FrameRunner.Upscale");
        const size_t tonemap = result.graphText.find("Tonemap");
        EXPECT(trace != std::string::npos && upscale != std::string::npos && tonemap != std::string::npos);
        EXPECT(trace < upscale && upscale < tonemap);
        EXPECT(result.graphText.find("FrameRunner.SceneColor") != std::string::npos);
    }
    device->WaitIdle();
    EXPECT(device->GetMemoryStats().liveTextures == 0);
}

// At native resolution the Scene stage renders straight into the output: no extra pass or texture.
TEST(FrameRunner_NativeResolutionHasNoUpscale)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    renderer::Scene scene(*device, scenes::MakeCornellBox());
    renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 32, .captureGraph = true});
    EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
    const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
    EXPECT(result.validationErrors.empty());
    EXPECT(result.graphText.find("FrameRunner.Upscale") == std::string::npos);
    EXPECT(result.graphText.find("FrameRunner.SceneColor") == std::string::npos);
}

namespace
{

// Reads the diffuse albedo guide, like a denoiser would.
class GuideConsumer final : public renderer::RenderFeature
{
public:
    bool Initialize(const renderer::FeatureInitContext&) override { return true; }
    void AddPasses(renderer::FrameContext& context) override
    {
        found = context.blackboard.FindTexture(renderer::slots::kDiffuseAlbedo).has_value();
    }
    std::vector<std::string_view> ConsumedSlots() const override { return {renderer::slots::kDiffuseAlbedo}; }
    bool found = false;
};

// Reads the specular rays' lengths, like Ray Reconstruction would.
class HitDistanceConsumer final : public renderer::RenderFeature
{
public:
    bool Initialize(const renderer::FeatureInitContext&) override { return true; }
    void AddPasses(renderer::FrameContext& context) override
    {
        found = context.blackboard.FindTexture(renderer::slots::kSpecularHitDistance).has_value();
    }
    std::vector<std::string_view> ConsumedSlots() const override { return {renderer::slots::kSpecularHitDistance}; }
    bool found = false;
};

} // namespace

// The path tracer writes its denoiser guides only when an active feature consumes them.
TEST(FrameRunner_GuidesOnlyForConsumers)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    renderer::Scene scene(*device, scenes::MakeCornellBox());
    {
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
        EXPECT(result.graphText.find("Frame.DiffuseAlbedo") == std::string::npos);
    }
    {
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        auto consumer = std::make_unique<GuideConsumer>();
        GuideConsumer* view = consumer.get();
        EXPECT(runner.AddFeature("consumer", std::move(consumer)));
        const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
        EXPECT(view->found && result.graphText.find("Frame.DiffuseAlbedo") != std::string::npos);
        EXPECT(result.validationErrors.empty());
    }
    device->WaitIdle();
}

// The specular rays' lengths (a denoiser's specular hit distance) are written by the resolve from the specular signal,
// only for a consumer, in real time and in the hybrid frame alike.
TEST(FrameRunner_SpecularHitDistanceOnlyForConsumers)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    renderer::Scene scene(*device, scenes::MakeCornellBox());
    {
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        auto consumer = std::make_unique<GuideConsumer>();
        EXPECT(runner.AddFeature("consumer", std::move(consumer)));
        const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
        EXPECT(result.graphText.find("Frame.SpecularHitDistance") == std::string::npos);
    }
    for (const bool hybrid : {false, true})
    {
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        EXPECT(runner.SetParameter("raytracing.accumulate", "0"));
        EXPECT(runner.SetParameter("raytracing.hybrid", hybrid ? "1" : "0"));
        auto consumer = std::make_unique<HitDistanceConsumer>();
        HitDistanceConsumer* view = consumer.get();
        EXPECT(runner.AddFeature("consumer", std::move(consumer)));
        const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
        EXPECT(view->found);
        EXPECT(result.graphText.find("Frame.SpecularHitDistance") != std::string::npos);
        EXPECT(result.validationErrors.empty());
    }
    device->WaitIdle();
}
