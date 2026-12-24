#include "TestHelpers.h"

using namespace airtest;

namespace
{

double StatusNumber(const air::renderer::FrameRunner& runner, const char* key)
{
    const air::renderer::RenderFeature* feature = runner.FindFeature("probe_gi");
    if (!feature)
    {
        return -1.0;
    }
    const air::json::Value status = feature->GetStatus();
    const air::json::Value* value = status.Find(key);
    return value ? value->AsNumber(-1.0) : -1.0;
}

// Stands in for a denoiser of the surfaces' signals (nrd, which needs D3D12).
class SignalReader final : public air::renderer::RenderFeature
{
public:
    bool Initialize(const air::renderer::FeatureInitContext&) override { return true; }
    void AddPasses(air::renderer::FrameContext&) override {}
    std::vector<std::string_view> ConsumedSlots() const override
    {
        namespace slots = air::renderer::slots;
        return {slots::kDiffuseAlbedo, slots::kSpecularAlbedo, slots::kNormalRoughness, slots::kViewDepth,
                slots::kMotionVectors, slots::kDiffuseSignal,  slots::kSpecularSignal,  slots::kSurfaceTransmittance};
    }
};

// The barriers and accesses of one pass in RenderGraph::DumpText(): the lines indented under its own.
std::string PassAccesses(const std::string& graphText, const std::string& pass)
{
    size_t end = graphText.find("] " + pass + " (");
    if (end == std::string::npos)
    {
        return {};
    }
    const size_t begin = end;
    while ((end = graphText.find('\n', end)) != std::string::npos && graphText.compare(end + 1, 6, "      ") == 0)
    {
        ++end;
    }
    return graphText.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
}

} // namespace

// The path tracer leaves the indirect light to probe_gi, which builds its voxels, lights them, updates its
// cache, traces its probes and adds the result: all without validation errors.
TEST(ProbeGi_AddsTheIndirectLight)
{
    Headless h({"pathtracer", "probe_gi"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.spp", "1"));
    auto first = h.Frame();
    EXPECT(first.validationErrors.empty());
    // The first frame builds every cascade.
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Voxelize[0].Distance'"));
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Voxelize[5].BricksZ'"));
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Probes.Trace'"));
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Probes.Adapt'"));
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Probes.RayFilter'"));
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Reflections.Trace'"));
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Reflections.Resolve'"));
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Composite'"));
    // The harmonics' own spatial filter is off by default (the rays' filter replaces it).
    EXPECT(!ContainsLine(first.commands, "BeginEvent 'ProbeGi.Probes.Filter'"));
    // The path tracer stops at the first surface's BSDF sample: no ReSTIR GI.
    EXPECT(!ContainsLine(first.commands, "ReSTIRGI"));
    auto second = h.Frame();
    EXPECT(second.validationErrors.empty());
    // Nothing moved: no cascade is built again; the voxels of every cascade are lit and the cache updated in
    // one dispatch each, and the counters copied for the pools' growth.
    EXPECT(!ContainsLine(second.commands, "ProbeGi.Voxelize["));
    EXPECT(ContainsLine(second.commands, "BeginEvent 'ProbeGi.VoxelLight'"));
    EXPECT(ContainsLine(second.commands, "BeginEvent 'ProbeGi.Cache.Trace'"));
    EXPECT(ContainsLine(second.commands, "BeginEvent 'ProbeGi.Counters'"));
    EXPECT(ContainsLine(second.commands, "BeginEvent 'ProbeGi.Temporal'"));
    // No cascade moved lately: no voxels are new.
    EXPECT(!ContainsLine(second.commands, "BeginEvent 'ProbeGi.VoxelLight.Args'"));
}

// The screen probes keep their harmonics over frames: the first frame starts the histories, the next ones
// read last frame's probes and harmonics; a new probe tile (another count of probes) starts over.
TEST(ProbeGi_ProbesAccumulateOverFrames)
{
    Headless h({"pathtracer", "probe_gi"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    auto first = h.Frame();
    EXPECT(first.validationErrors.empty());
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Probes.Temporal'"));
    EXPECT(first.graphText.find("ProbeGi.ProbeShHistory[1]") == std::string::npos);
    auto second = h.Frame();
    EXPECT(second.validationErrors.empty());
    EXPECT(second.graphText.find("ProbeGi.ProbeShHistory[0]") != std::string::npos);
    EXPECT(second.graphText.find("ProbeGi.ProbeShHistory[1]") != std::string::npos);
    EXPECT(second.graphText.find("ProbeGi.Probes[1]") != std::string::npos);
    EXPECT(h.runner->SetParameter("probe_gi.probeTile", "8"));
    auto retiled = h.Frame();
    EXPECT(retiled.validationErrors.empty());
    EXPECT(retiled.graphText.find("ProbeGi.ProbeShHistory[1]") == std::string::npos);
    EXPECT(h.runner->SetParameter("probe_gi.probeBlend", "1"));
    EXPECT(h.Frame().validationErrors.empty());
}

// A camera that moves past a cascade's slack moves that cascade: it voxelizes only the bricks it did not
// cover before (scroll), or all of them again (scroll off).
TEST(ProbeGi_CascadesFollowTheCamera)
{
    for (const char* scroll : {"1", "0"})
    {
        Headless h({"pathtracer", "probe_gi"});
        EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
        EXPECT(h.runner->SetParameter("probe_gi.scroll", scroll));
        h.Frame();
        EXPECT(StatusNumber(*h.runner, "fullRebuilds") == 6.0);
        h.camera.position.x += 2.0f; // 40 voxels of the finest cascade
        auto moved = h.Frame();
        EXPECT(moved.validationErrors.empty());
        EXPECT(ContainsLine(moved.commands, "BeginEvent 'ProbeGi.Voxelize[0].Clear'"));
        EXPECT(ContainsLine(moved.commands, "BeginEvent 'ProbeGi.Voxelize[0].Resolve'"));
        EXPECT(ContainsLine(moved.commands, "BeginEvent 'ProbeGi.Cache[0].Reset'"));
        EXPECT(StatusNumber(*h.runner, "rebuilds") == 7.0);
        EXPECT(StatusNumber(*h.runner, "fullRebuilds") == (scroll[0] == '1' ? 6.0 : 7.0));
        // The voxels new where it scrolled are lit every frame while they are young (an indirect dispatch as wide as
        // they need); a whole rebuild lights all.
        EXPECT(ContainsLine(moved.commands, "BeginEvent 'ProbeGi.VoxelLight.Args'") == (scroll[0] == '1'));
        // The coarser cascades the move took past their slack follow, one a frame, and then nothing moves.
        auto still = h.Frame();
        for (int i = 0; i < 6 && ContainsLine(still.commands, "ProbeGi.Voxelize["); ++i)
        {
            EXPECT(still.validationErrors.empty());
            still = h.Frame();
        }
        EXPECT(still.validationErrors.empty());
        EXPECT(!ContainsLine(still.commands, "ProbeGi.Voxelize["));
        EXPECT(scroll[0] == '1' ? StatusNumber(*h.runner, "fullRebuilds") == 6.0
                                : StatusNumber(*h.runner, "fullRebuilds") >= 7.0);
    }
}

// A jump further than a cascade is wide leaves nothing to keep: everything is voxelized again.
TEST(ProbeGi_FarJumpRebuildsWhole)
{
    Headless h({"pathtracer", "probe_gi"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.cascades", "1"));
    h.Frame();
    h.camera.position.z += 20.0f; // 400 voxels: past the cascade's 128
    auto moved = h.Frame();
    EXPECT(moved.validationErrors.empty());
    EXPECT(StatusNumber(*h.runner, "rebuilds") == 2.0);
    EXPECT(StatusNumber(*h.runner, "fullRebuilds") == 2.0);
}

// The views of the voxel scene replace the frame and mark it as display-referred where they show values.
TEST(ProbeGi_ViewsOfTheVoxels)
{
    Headless h({"pathtracer", "probe_gi", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    for (const char* view : {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"})
    {
        EXPECT(h.runner->SetParameter("probe_gi.view", view));
        auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
    }
    EXPECT(h.runner->SetParameter("probe_gi.view", "4"));
    auto voxels = h.Frame();
    EXPECT(ContainsLine(voxels.commands, "BeginEvent 'ProbeGi.VoxelView'"));
    EXPECT(!ContainsLine(voxels.commands, "BeginEvent 'ProbeGi.Composite'"));
}

// The radiance cache as the far field of the probes' and the voxels' rays, and the single bounce check.
TEST(ProbeGi_CacheAndOneBounce)
{
    Headless h({"pathtracer", "probe_gi"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.cacheDistance", "8"));
    EXPECT(h.runner->SetParameter("probe_gi.radiosityDistance", "16"));
    auto cached = h.Frame();
    EXPECT(cached.validationErrors.empty());
    EXPECT(h.runner->SetParameter("probe_gi.multiBounce", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.radiosityRays", "0"));
    auto single = h.Frame();
    EXPECT(single.validationErrors.empty());
}

// Without probe_gi the path tracer keeps its indirect light; its reference view of what probe_gi adds runs.
TEST(ProbeGi_PathTracerReferenceView)
{
    Headless h({"pathtracer"});
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "15"));
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
}

// The probes' rays filtered per direction, the harmonics' filter, the traced reflections, the adaptive probes: each
// can be switched,
// without validation errors.
TEST(ProbeGi_FiltersAndReflections)
{
    Headless h({"pathtracer", "probe_gi"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.filterRadius", "1"));
    EXPECT(h.runner->SetParameter("probe_gi.rayFilterRadius", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.reflections", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.adaptiveProbes", "0"));
    auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(ContainsLine(result.commands, "BeginEvent 'ProbeGi.Probes.Filter'"));
    EXPECT(!ContainsLine(result.commands, "ProbeGi.Probes.Adapt"));
    EXPECT(!ContainsLine(result.commands, "ProbeGi.Reflections"));
    EXPECT(h.runner->SetParameter("probe_gi.reflections", "1"));
    auto traced = h.Frame();
    EXPECT(traced.validationErrors.empty());
    EXPECT(ContainsLine(traced.commands, "BeginEvent 'ProbeGi.Reflections.Trace'"));
}

// Under a denoiser of the surfaces' signals the GI joins them (else the denoiser leaves it noisy); without one
// the path tracer writes no signals, and a view of the GI keeps out of them.
TEST(ProbeGi_AddsToTheDenoisersSignals)
{
    Headless h({"pathtracer", "probe_gi"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    auto alone = h.Frame();
    EXPECT(alone.validationErrors.empty());
    EXPECT(alone.graphText.find("PathTracer.DiffuseSignal") == std::string::npos);
    EXPECT(h.runner->AddFeature("denoiser", std::make_unique<SignalReader>()));
    auto denoised = h.Frame();
    EXPECT(denoised.validationErrors.empty());
    const std::string composite = PassAccesses(denoised.graphText, "ProbeGi.Composite");
    EXPECT(composite.find("write PathTracer.DiffuseSignal") != std::string::npos);
    EXPECT(composite.find("write PathTracer.SpecularSignal") != std::string::npos);
    EXPECT(h.runner->SetParameter("probe_gi.view", "1"));
    auto view = h.Frame();
    EXPECT(view.validationErrors.empty());
    EXPECT(PassAccesses(view.graphText, "ProbeGi.Composite").find("Signal") == std::string::npos);
}

// The voxels hold what stands still: a mover on its way does not have them all made again in every frame.
TEST(ProbeGi_MoversLeaveTheVoxelsAsTheyAre)
{
    Headless h({"pathtracer", "probe_gi"});
    air::renderer::SceneDesc desc = h.scene->Desc();
    desc.firstMover = air::u32(desc.instances.size());
    desc.moverCount = 1;
    desc.instances.push_back({.name = "Mover", .mesh = desc.instances[0].mesh, .material = 0});
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, std::move(desc));
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(ContainsLine(h.Frame().commands, "ProbeGi.Voxelize["));
    air::renderer::Instance pose;
    for (int i = 1; i <= 3; ++i)
    {
        pose.transform[1][3] = float(i);
        EXPECT(h.scene->SetMoverTransform(h.scene->Desc().firstMover, pose.transform));
        const auto moved = h.Frame();
        EXPECT(moved.validationErrors.empty() && !ContainsLine(moved.commands, "ProbeGi.Voxelize["));
    }
}

// A change of the lights (here the sky's radiance) lights every voxel and cache probe again at once.
TEST(ProbeGi_RelightsWhenTheLightsChange)
{
    Headless h({"pathtracer", "probe_gi"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    h.Frame();
    h.Frame();
    EXPECT(StatusNumber(*h.runner, "relights") == 0.0);
    h.scene->SetEnvironment(air::renderer::float3(0.5f, 0.6f, 0.8f));
    auto relit = h.Frame();
    EXPECT(relit.validationErrors.empty());
    EXPECT(StatusNumber(*h.runner, "relights") == 1.0);
}
// The voxels from what the camera sees (probe_gi.source=1): no voxelization; every cascade observes the frame and
// the path tracer's auxiliary view (a cube face, or the view from the sun, a frame), every frame, without validation
// errors, also with a rasterized first surface; a camera that moves keeps observing; the views of the voxels work.
TEST(ProbeGi_DepthSourceObservesTheFrameAndTheAuxiliaryViews)
{
    for (const char* raster : {"0", "1"})
    {
        Headless h({"pathtracer", "probe_gi"});
        EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
        EXPECT(h.runner->SetParameter("pathtracer.spp", "1"));
        EXPECT(h.runner->SetParameter("pathtracer.raster", raster));
        EXPECT(h.runner->SetParameter("probe_gi.source", "1"));
        EXPECT(h.runner->SetParameter("probe_gi.mobile", "0")); // the full preset: every pass every frame
        auto first = h.Frame();
        EXPECT(first.validationErrors.empty());
        EXPECT(!ContainsLine(first.commands, "ProbeGi.Voxelize["));
        // The views' depth tiles, then per pass one dispatch for every cascade observed (the first frame all six):
        // the bricks the views may show, the observation over those alone, the surfaces, the bricks' distances.
        EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Observe.Tiles'"));
        EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Observe.Select'"));
        EXPECT(ContainsLine(first.commands, "Dispatch 8x8x48"));
        EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Observe.Update'"));
        EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Observe.Surface'"));
        EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Observe.BricksZ'"));
        EXPECT(!ContainsLine(first.commands, "ProbeGi.Observe["));
        EXPECT(ContainsLine(first.commands, "BeginEvent 'PathTracer.AuxView'"));
        EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Composite'"));
        h.camera.position.x += 2.0f; // the cascades scroll
        for (int i = 0; i < 7; ++i)  // every auxiliary view in turn
        {
            auto frame = h.Frame();
            EXPECT(frame.validationErrors.empty());
            EXPECT(ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Observe.Update'"));
            EXPECT(ContainsLine(frame.commands, "BeginEvent 'ProbeGi.VoxelLight.Args'"));
        }
        EXPECT(StatusNumber(*h.runner, "builtCascades") == 6.0);
    }
    // Without a consumer of the auxiliary view the path tracer renders none.
    Headless h({"pathtracer", "probe_gi"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.source", "1"));
    EXPECT(h.runner->SetParameter("probe_gi.auxView", "0"));
    auto frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(!ContainsLine(frame.commands, "PathTracer.AuxView"));
    for (const char* view : {"4", "5", "7"})
    {
        EXPECT(h.runner->SetParameter("probe_gi.view", view));
        EXPECT(h.Frame().validationErrors.empty());
    }
}

// Under a physical sky the path tracer counts the air's light where the air is lit (pathtracer.airShadows) and gives
// that light (slots::kAirLight): probe_gi takes it, not the tables', out of the frame for the surfaces' light, in its
// composite and where it observes the frame (source 1). Off, the tables' light.
TEST(ProbeGi_TakesTheLitAirOutOfTheFrame)
{
    for (const char* source : {"0", "1"})
    {
        Headless h({"pathtracer", "probe_gi"});
        h.device->WaitIdle();
        h.scene = std::make_unique<air::renderer::Scene>(*h.device, BuiltinScene("sunset"));
        h.camera = h.scene->Desc().camera;
        EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
        EXPECT(h.runner->SetParameter("pathtracer.spp", "1"));
        EXPECT(h.runner->SetParameter("probe_gi.source", source));
        EXPECT(h.runner->SetParameter("probe_gi.mobile", "0"));
        auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(PassAccesses(frame.graphText, "ProbeGi.Composite").find("read  PathTracer.AirLight") !=
               std::string::npos);
        if (source[0] == '1')
        {
            EXPECT(PassAccesses(frame.graphText, "ProbeGi.Observe.Surface").find("read  PathTracer.AirLight") !=
                   std::string::npos);
        }
        EXPECT(h.runner->SetParameter("pathtracer.airShadows", "0"));
        frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(frame.graphText.find("PathTracer.AirLight") == std::string::npos);
    }
}

// halfRes: the pixels' light is gathered and kept over frames at half the size each way (a texel per 2 x 2 pixels,
// brought back to every pixel by the composite); switching it makes the histories again and starts them over.
TEST(ProbeGi_HalfResolutionLight)
{
    auto dispatchOf = [](const std::vector<std::string>& commands, std::string_view pass)
    {
        const std::string begin = std::format("BeginEvent '{}'", pass);
        for (size_t i = 0; i < commands.size(); ++i)
        {
            if (commands[i].find(begin) == std::string::npos)
            {
                continue;
            }
            for (size_t j = i + 1; j < commands.size() && commands[j].find("EndEvent") == std::string::npos; ++j)
            {
                if (commands[j].find("Dispatch ") != std::string::npos)
                {
                    return commands[j].substr(commands[j].find("Dispatch "));
                }
            }
        }
        return std::string();
    };
    Headless h({"pathtracer", "probe_gi"}); // 64 x 32
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    for (int i = 0; i < 2; ++i)
    {
        auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(dispatchOf(frame.commands, "ProbeGi.Gather") == "Dispatch 4x2x1");
        EXPECT(dispatchOf(frame.commands, "ProbeGi.Temporal") == "Dispatch 4x2x1");
        EXPECT(dispatchOf(frame.commands, "ProbeGi.Composite") == "Dispatch 8x4x1");
    }
    EXPECT(h.runner->SetParameter("probe_gi.halfRes", "0"));
    for (int i = 0; i < 2; ++i)
    {
        auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(dispatchOf(frame.commands, "ProbeGi.Gather") == "Dispatch 8x4x1");
        EXPECT(dispatchOf(frame.commands, "ProbeGi.Temporal") == "Dispatch 8x4x1");
    }
    EXPECT(h.runner->SetParameter("probe_gi.halfRes", "1"));
    EXPECT(h.Frame().validationErrors.empty());
}

// mobile: the lighter preset spreads the world-space work over frames (the observation, the voxels' lighting, the
// cache and the screen probes in turns: the probes only when ssr adds the specular light), after a start whose
// frames do all of it, and switching it off restores the parameters it set.
TEST(ProbeGi_MobilePresetSpreadsTheWork)
{
    Headless h({"pathtracer", "probe_gi", "ssr"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.source", "1"));
    EXPECT(h.runner->SetParameter("probe_gi.mobile", "0"));
    for (int i = 0; i < 3; ++i) // built whole: everything runs
    {
        EXPECT(h.Frame().validationErrors.empty());
    }
    EXPECT(h.runner->SetParameter("probe_gi.mobile", "1"));
    // The cascades are rebuilt for the preset (5 of them): a start. On that frame and the eight after it every
    // cascade observes (each auxiliary view once) and everything is lit whole; then the schedule's turns begin.
    for (int i = 0; i < 12; ++i)
    {
        auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        const bool all = ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Observe.Update'") &&
                         ContainsLine(frame.commands, "BeginEvent 'ProbeGi.VoxelLight'") &&
                         ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Cache.Trace'") &&
                         ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Probes.Trace'");
        EXPECT(all == (i < 9));
    }
    int observed = 0;
    int lit = 0;
    int cached = 0;
    int probed = 0;
    bool probedLast = true;
    // schedule 6 (the preset's; 4 is checked below): the probes every second frame.
    EXPECT(h.runner->SetParameter("probe_gi.schedule", "6"));
    for (int i = 0; i < 12; ++i) // two of the schedule's cycles
    {
        auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        const bool observe = ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Observe.Update'");
        const bool light = ContainsLine(frame.commands, "BeginEvent 'ProbeGi.VoxelLight'");
        const bool cache = ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Cache.Trace'");
        const bool probes = ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Probes.Trace'");
        EXPECT(int(observe) + int(light) + int(cache) + int(probes) <= 1);
        EXPECT(ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Composite'"));
        // The probes every second frame: what a moving camera shows.
        EXPECT(i == 0 || probes != probedLast);
        probedLast = probes;
        observed += observe ? 1 : 0;
        lit += light ? 1 : 0;
        cached += cache ? 1 : 0;
        probed += probes ? 1 : 0;
    }
    EXPECT(lit == 2 && cached == 2 && probed == 6);
    EXPECT(observed >= 1 && observed <= 2);
    // The schedule of four frames, a turn each.
    EXPECT(h.runner->SetParameter("probe_gi.schedule", "4"));
    probed = 0;
    for (int i = 0; i < 8; ++i)
    {
        auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        probed += ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Probes.Trace'") ? 1 : 0;
    }
    EXPECT(probed == 2);
    EXPECT(h.runner->SetParameter("probe_gi.mobile", "0"));
    for (int i = 0; i < 3; ++i)
    {
        auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Probes.Trace'"));
        EXPECT(ContainsLine(frame.commands, "BeginEvent 'ProbeGi.Cache.Trace'"));
    }
    const air::renderer::RenderFeature* gi = h.runner->FindFeature("probe_gi");
    EXPECT(gi != nullptr);
    for (const auto& entry : gi->Parameters().Entries())
    {
        if (entry.name == "cascades")
        {
            EXPECT(*std::get<air::u32*>(entry.value) == 6u);
        }
    }
}

// The pixels' short-range occlusion: a slice per 2 x 2 pixels over the depth buffer, after the probes' trace (ahead
// of it, it slowed the trace) and before their harmonics, which are divided by it, read again when the light is
// composed; the light is kept with its gradient over the normal, for the pixels' own normals. Each can be switched
// off; with ssr the composite hands it the pixels' irradiance as composed.
TEST(ProbeGi_OcclusionAndNormalDetail)
{
    Headless h({"pathtracer", "probe_gi"}); // 64 x 32
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    auto first = h.Frame();
    EXPECT(first.validationErrors.empty());
    EXPECT(ContainsLine(first.commands, "BeginEvent 'ProbeGi.Occlusion'"));
    const std::string occlusion = PassAccesses(first.graphText, "ProbeGi.Occlusion");
    EXPECT(occlusion.find("write ProbeGi.Occlusion") != std::string::npos);
    EXPECT(PassAccesses(first.graphText, "ProbeGi.Probes.Sh").find("read  ProbeGi.Occlusion") != std::string::npos);
    EXPECT(PassAccesses(first.graphText, "ProbeGi.Probes.Place").find("ProbeGi.Occlusion") == std::string::npos);
    const std::string composite = PassAccesses(first.graphText, "ProbeGi.Composite");
    EXPECT(composite.find("read  ProbeGi.Occlusion") != std::string::npos);
    EXPECT(composite.find("read  ProbeGi.Gradient[") != std::string::npos);
    EXPECT(composite.find("ProbeGi.PixelIrradiance") == std::string::npos);
    // The composite and the probes read the occlusion filtered over its texels, made right after it.
    const std::string filter = PassAccesses(first.graphText, "ProbeGi.Occlusion.Filter");
    EXPECT(filter.find("read  ProbeGi.Occlusion[") != std::string::npos);
    EXPECT(filter.find("write ProbeGi.OcclusionFiltered") != std::string::npos);
    EXPECT(composite.find("read  ProbeGi.OcclusionFiltered") != std::string::npos);
    EXPECT(PassAccesses(first.graphText, "ProbeGi.Probes.Sh").find("read  ProbeGi.OcclusionFiltered") !=
           std::string::npos);
    // The occlusion's pass comes between the probes' trace and their harmonics.
    size_t occlusionAt = 0;
    size_t traceAt = 0;
    size_t harmonicsAt = 0;
    for (size_t i = 0; i < first.commands.size(); ++i)
    {
        occlusionAt = first.commands[i].find("BeginEvent 'ProbeGi.Occlusion'") != std::string::npos ? i : occlusionAt;
        traceAt = first.commands[i].find("BeginEvent 'ProbeGi.Probes.Trace'") != std::string::npos ? i : traceAt;
        harmonicsAt = first.commands[i].find("BeginEvent 'ProbeGi.Probes.Sh'") != std::string::npos ? i : harmonicsAt;
    }
    EXPECT(traceAt < occlusionAt && occlusionAt < harmonicsAt);
    // The occlusion keeps its texels' visibility over frames: none to read on the first.
    EXPECT(occlusion.find("read  ProbeGi.Occlusion[") == std::string::npos);
    auto second = h.Frame(); // the gradient's history, and the occlusion's
    EXPECT(second.validationErrors.empty());
    EXPECT(PassAccesses(second.graphText, "ProbeGi.Temporal").find("read  ProbeGi.Gradient[") != std::string::npos);
    const std::string kept = PassAccesses(second.graphText, "ProbeGi.Occlusion");
    EXPECT(kept.find("read  ProbeGi.Occlusion[") != std::string::npos);
    EXPECT(kept.find("write ProbeGi.Occlusion[") != std::string::npos);
    EXPECT(h.runner->SetParameter("probe_gi.occlusion", "0"));
    auto open = h.Frame();
    EXPECT(open.validationErrors.empty());
    EXPECT(!ContainsLine(open.commands, "BeginEvent 'ProbeGi.Occlusion'"));
    EXPECT(PassAccesses(open.graphText, "ProbeGi.Composite").find("ProbeGi.Occlusion") == std::string::npos);
    EXPECT(h.runner->SetParameter("probe_gi.normalDetail", "0"));
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(h.runner->SetParameter("probe_gi.occlusion", "1"));
    EXPECT(h.runner->SetParameter("probe_gi.occlusionRadius", "12"));
    EXPECT(h.runner->SetParameter("probe_gi.halfRes", "0")); // the light at the full size
    EXPECT(h.Frame().validationErrors.empty());

    Headless reflections({"pathtracer", "probe_gi", "ssr"});
    EXPECT(reflections.runner->SetParameter("pathtracer.accumulate", "0"));
    auto frame = reflections.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(PassAccesses(frame.graphText, "ProbeGi.Composite").find("write ProbeGi.PixelIrradiance") !=
           std::string::npos);
    EXPECT(PassAccesses(frame.graphText, "Ssr.Trace").find("read  ProbeGi.PixelIrradiance") != std::string::npos);
}

// mobile applies on the frame, after the parameters were set: one set on purpose (no longer at its default) keeps its
// value, the others take the preset's.
TEST(ProbeGi_MobilePresetKeepsParametersSet)
{
    Headless h({"pathtracer", "probe_gi", "ssr"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("probe_gi.source", "1"));
    EXPECT(h.runner->SetParameter("probe_gi.probeTile", "24"));
    EXPECT(h.Frame().validationErrors.empty());
    const air::renderer::RenderFeature* gi = h.runner->FindFeature("probe_gi");
    EXPECT(gi != nullptr);
    for (const auto& entry : gi->Parameters().Entries())
    {
        if (entry.name == "probeTile")
        {
            EXPECT(*std::get<air::u32*>(entry.value) == 24u);
        }
        if (entry.name == "cascades")
        {
            EXPECT(*std::get<air::u32*>(entry.value) == 5u);
        }
        if (entry.name == "staticBlend")
        {
            EXPECT(*std::get<float*>(entry.value) == 0.0025f);
        }
        if (entry.name == "quarterRes") // the light at half the size (a quarter's texels jumped under a moving camera)
        {
            EXPECT(!*std::get<bool*>(entry.value));
        }
        if (entry.name == "schedule") // the probes every second frame
        {
            EXPECT(*std::get<air::u32*>(entry.value) == 6u);
        }
    }
}
