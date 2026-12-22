// The hybrid's ray-traced GI and reflections (pathtracer.hybridIndirect, docs/architecture.md §8.35) on the Null
// backend: which passes run when, what they read and write, and that every frame validates.

#include "TestHelpers.h"

#include "air/renderer/shader/HlslCompat.h"

#include "../shaders/HybridIndirectShared.h"
#include "../shaders/PathTracerShared.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace airtest;

namespace
{

namespace motion
{
using namespace air::hlsl;
using air::pt::gpu::CameraData;
#include "../shaders/Camera.hlsli"
#include "../shaders/IndirectMotion.hlsli"
} // namespace motion

// The world radiance cache's keys as the passes make them (WorldCacheKey.hlsli).
namespace cache
{
using namespace air::hlsl;
using namespace air::pt::gpu;
// NOLINTBEGIN(readability-identifier-naming)
#include "../shaders/Sampling.hlsli"
#include "../shaders/WorldCacheKey.hlsli"
// NOLINTEND(readability-identifier-naming)
} // namespace cache

size_t Passes(const air::renderer::FrameResult& result, std::string_view pass)
{
    return CountLines(result.commands, std::string("BeginEvent '") + std::string(pass) + "'");
}

// The first command line that holds `needle` (commands.size(): none).
size_t FirstLine(const std::vector<std::string>& lines, std::string_view needle)
{
    for (size_t i = 0; i < lines.size(); ++i)
    {
        if (lines[i].find(needle) != std::string::npos)
        {
            return i;
        }
    }
    return lines.size();
}

// Whether the graph's listing of `pass` has the access `line` (e.g. "write X as UAVCompute").
bool PassHas(const std::string& graph, std::string_view pass, std::string_view line)
{
    const size_t at = graph.find(std::string(" ") + std::string(pass) + " (");
    if (at == std::string::npos)
    {
        return false;
    }
    const size_t next = graph.find("\n  [", at);
    const size_t found = graph.find(line, at);
    return found != std::string::npos && found < next;
}

// At the default rate (a GI ray per pixel) there is nothing to upsample.
constexpr std::string_view kEveryFramePasses[] = {"PathTracer.Indirect.Gi", "PathTracer.Indirect.Reflect",
                                                  "PathTracer.Indirect.CacheUpdate", "PathTracer.Indirect.Composite"};

// A denoiser of the surfaces: it consumes the guides and the light split by lobe.
class SignalReader final : public air::renderer::RenderFeature
{
public:
    bool Initialize(const air::renderer::FeatureInitContext&) override { return true; }
    void AddPasses(air::renderer::FrameContext& context) override
    {
        sampleRate = context.blackboard.GetValue(air::renderer::slots::kSignalSampleRate, 1.0);
    }
    std::vector<std::string_view> ConsumedSlots() const override
    {
        namespace slots = air::renderer::slots;
        return {slots::kDiffuseAlbedo, slots::kSpecularAlbedo, slots::kNormalRoughness, slots::kViewDepth,
                slots::kMotionVectors, slots::kDiffuseSignal,  slots::kSpecularSignal};
    }

    double sampleRate = 0.0; // slots::kSignalSampleRate in the last frame
};

// DLSS Ray Reconstruction as the path tracer sees it: a denoiser of the whole frame that consumes the guides and wants
// independent samples.
class RayReconstruction final : public air::renderer::RenderFeature
{
public:
    bool Initialize(const air::renderer::FeatureInitContext&) override { return true; }
    void AddPasses(air::renderer::FrameContext&) override {}
    std::vector<std::string_view> ConsumedSlots() const override
    {
        namespace slots = air::renderer::slots;
        return {slots::kDiffuseAlbedo, slots::kSpecularAlbedo,          slots::kNormalRoughness,  slots::kViewDepth,
                slots::kMotionVectors, slots::kColorBeforeTransparency, slots::kRayReconstruction};
    }
};

// The reservoir buffer (A or B) `pass` writes, or reads; 0: none.
char Reservoirs(const std::string& graph, std::string_view pass, std::string_view access)
{
    for (char parity : {'A', 'B'})
    {
        if (PassHas(graph, pass, std::string(access) + " PathTracer.Indirect.Reservoirs." + parity))
        {
            return parity;
        }
    }
    return 0;
}

} // namespace

TEST(HybridIndirect_ReprojectsMovingReceiversInThePreviousView)
{
    using namespace motion;
    const float2 size(1286.0f, 724.0f);
    const CameraData previous{{12, 3, -9, 0.5f}, {0, 0, 1, size.x / size.y}, {1, 0, 0, 0}, {0, 1, 0, 0}};

    // The camera and hull have both travelled three metres. Testing the current point
    // against the old camera would reject the correct nine-metre reservoir as twelve.
    const float2 centre = size * 0.5f;
    const float4 hull = IndirectPreviousPoint(previous, size, centre, 9, float4(0, 0, 0, 1));
    EXPECT(std::abs(hull.w - 9.0f) < 1e-5f);
    EXPECT(length(Xyz(hull) - float3(12, 3, 0)) < 1e-5f);

    // An off-axis sample moved across the image and changed depth. Its previous ray
    // distance is longer than its previous view depth. Use a non-centred jitter.
    const float2 samplePixel = float2(780.5f, 274.5f) + float2(-0.3125f, 0.25f);
    const float3 oldPoint(16, 4, -1);
    const float2 xy = CameraProject(previous, oldPoint, 1.0f, size) - samplePixel;
    for (const float currentZ : {6.0f, 11.0f})
    {
        const float4 guide(xy.x, xy.y, 8.0f - currentZ, 1);
        const float4 prior = IndirectPreviousPoint(previous, size, samplePixel, currentZ, guide);
        EXPECT(length(Xyz(prior) - oldPoint) < 1e-5f);
        EXPECT(std::abs(prior.w - 9.0f) < 1e-5f);
    }
    EXPECT(IndirectPreviousPoint(previous, size, centre, 8, float4(0, 0, -8, 1)).w == 0.0f);
    EXPECT(IndirectPreviousPoint(previous, size, centre, 8, float4(0, 0, -9, 1)).w == 0.0f);
}

// In real time the kernel computes the first surface's direct light alone (no ReSTIR GI, no paths beyond the first
// surface's BSDF sample), and the passes add the GI (a ray per pixel), the reflections, the cache's update and the
// composite, all before the resolve. The cache is emptied on the first frame only.
TEST(HybridIndirect_AddsGiAndReflectionsInRealTime)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    for (int frame = 0; frame < 3; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        for (std::string_view pass : kEveryFramePasses)
        {
            EXPECT(Passes(result, pass) == 1);
        }
        EXPECT(Passes(result, "PathTracer.Indirect.CacheClear") == (frame == 0 ? 1u : 0u));
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == 0);
        EXPECT(CountLines(result.commands, "BeginEvent 'PathTracer.ReSTIRGI.") == 0);
        EXPECT(Passes(result, "PathTracer.ReSTIRDI.Spatial") == 1);
        EXPECT(ContainsLine(result.commands, "DispatchIndirect")); // the update: as many groups as cells trained
        const size_t composite = FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Composite'");
        EXPECT(composite < FirstLine(result.commands, "BeginEvent 'PathTracer.Resolve'"));
        EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.ReSTIRDI.Spatial'") <
               FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Reflect'"));
        // The reflections read the frame's light on screen; the composite adds to it.
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Reflect", "read  PathTracer.Accumulation"));
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Composite", "write PathTracer.Accumulation"));
    }
    const auto status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"hybridIndirect\":true") != std::string::npos);
    EXPECT(status.find("\"restirGi\":false") != std::string::npos);
}

// With an external GI and nothing emitting, the first surfaces take the sun alone (FrameData::sunAlone: their BSDF
// samples, which would look only for its disc, are not traced); an emitter, sunAlone=0 or the kernel's own paths keep
// them.
TEST(HybridIndirect_SunAloneWithoutEmitters)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    auto sunAlone = [&h]
    {
        EXPECT(h.Frame().validationErrors.empty());
        return h.runner->DescribeFeatures().Dump(0).find("\"sunAlone\":true") != std::string::npos;
    };
    EXPECT(!sunAlone()); // the Cornell box's light
    for (air::u32 m = 0; m < air::u32(h.scene->Desc().materials.size()); ++m)
    {
        air::renderer::Material material = h.scene->Desc().materials[m];
        material.emissionNits = 0.0f;
        h.scene->SetMaterial(m, material);
    }
    EXPECT(sunAlone());
    EXPECT(h.runner->SetParameter("pathtracer.sunAlone", "0"));
    EXPECT(!sunAlone());
    EXPECT(h.runner->SetParameter("pathtracer.sunAlone", "1"));
    EXPECT(sunAlone());
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "0"));
    EXPECT(!sunAlone());
}

// Off by default; while accumulating only with hybridIndirect=2 (to measure it against the references).
TEST(HybridIndirect_RunsWhileAccumulatingOnlyWhenAsked)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.Gi") == 0);
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.Gi") == 0); // accumulating
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "2"));
    for (int frame = 0; frame < 2; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        for (std::string_view pass : kEveryFramePasses)
        {
            EXPECT(Passes(result, pass) == 1);
        }
    }
    const auto status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"hybridIndirect\":true") != std::string::npos);
}

// Every rate (1: no upsample), every cache mode, rough surfaces' specular light from the cache, and the passes on
// the compute queue; without sample reuse (which upsamples nothing).
TEST(HybridIndirect_RatesAndCacheModes)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuse", "0"));
    for (const char* rate : {"1", "2", "4"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.indirectRate", rate));
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Gi") == 1);
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == (std::string(rate) == "1" ? 0u : 1u));
        // The upsample takes each lobe from the traced pixels that have it: the diffuse one where their albedo is.
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Upsample", "read  PathTracer.DiffuseAlbedo") ==
               (std::string(rate) != "1"));
    }
    for (const char* cache : {"0", "2", "1"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.indirectCache", cache));
        EXPECT(h.Frame().validationErrors.empty());
    }
    EXPECT(h.runner->SetParameter("pathtracer.indirectRoughFromCache", "1"));
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(h.runner->SetParameter("pathtracer.indirectRoughFromCache", "0"));
    // The running means' blend changes how the update folds, not what the cache holds.
    EXPECT(h.runner->SetParameter("pathtracer.indirectCacheSamples", "64"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectCacheBlend", "0.1"));
    const auto blend = h.Frame();
    EXPECT(blend.validationErrors.empty());
    EXPECT(Passes(blend, "PathTracer.Indirect.CacheClear") == 0);
    EXPECT(h.runner->SetParameter("pathtracer.indirectCacheSamples", "512"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectCacheBlend", "0.03"));
    // A new size empties the cache.
    EXPECT(h.runner->SetParameter("pathtracer.indirectCacheSize", "14"));
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.CacheClear") == 1);
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.CacheClear") == 0);
    // GI rays and the cache's update on the graphics queue, or on the compute queue (with the upsample at rate 4).
    const auto graphics = h.Frame();
    EXPECT(graphics.graphText.find("PathTracer.Indirect.Gi (Compute)") != std::string::npos);
    EXPECT(graphics.graphText.find("PathTracer.Indirect.CacheUpdate (Compute)") != std::string::npos);
    EXPECT(h.runner->SetParameter("pathtracer.indirectAsync", "1"));
    const auto async = h.Frame();
    EXPECT(async.validationErrors.empty());
    EXPECT(async.graphText.find("PathTracer.Indirect.Gi (Compute|AsyncCompute)") != std::string::npos);
    EXPECT(async.graphText.find("PathTracer.Indirect.Upsample (Compute|AsyncCompute)") != std::string::npos);
    EXPECT(async.graphText.find("PathTracer.Indirect.CacheUpdate (Compute|AsyncCompute)") != std::string::npos);
}

// A new scene (GpuScene::version) empties the cache; nothing else does.
TEST(HybridIndirect_CacheStartsAfreshWithANewScene)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.CacheClear") == 1);
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.CacheClear") == 0);
    h.camera.position.x += 0.1f; // a moving camera keeps it
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.CacheClear") == 0);
    h.scene->SetEnvironment({0.2f, 0.3f, 0.4f});
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.CacheClear") == 1);
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.CacheClear") == 0);
}

// Under a denoiser of the surfaces the composite adds both lobes to its signals.
TEST(HybridIndirect_AddsItsLobesToTheSignals)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->AddFeature("denoiser", std::make_unique<SignalReader>()));
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    const auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    for (const char* signal :
         {"write PathTracer.DiffuseSignal as UAVCompute", "write PathTracer.SpecularSignal as UAVCompute"})
    {
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Composite", signal));
    }
}

// Debug views 26 - 28: the GI alone, the reflections alone, where the specular light came from; accumulated while the
// path tracer accumulates. Without hybridIndirect the passes do not run (the views show the path tracer's frame).
TEST(HybridIndirect_DebugViewsShowItsLight)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "2"));
    for (const char* view : {"26", "27", "28"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.debugView", view));
        for (int frame = 0; frame < 2; ++frame)
        {
            const auto result = h.Frame();
            EXPECT(result.validationErrors.empty());
            EXPECT(Passes(result, "PathTracer.Indirect.Composite") == 1);
            EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Composite", "write PathTracer.Indirect.Views"));
            EXPECT(Passes(result, "PathTracer.ReSTIRDI.Spatial") == 0); // accumulating: plain NEE
        }
    }
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "0"));
    const auto off = h.Frame();
    EXPECT(off.validationErrors.empty());
    EXPECT(Passes(off, "PathTracer.Indirect.Composite") == 0);
}

// It stands aside where its light would be wrong or counted twice: volumes (the rays do not know media), another GI
// (probe_gi adds the first surface's indirect light), no next event estimation; the status says why.
TEST(HybridIndirect_StandsAsideWhereItCannotWork)
{
    {
        Headless h({"pathtracer", "tonemap"});
        EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
        EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
        EXPECT(h.runner->SetParameter("pathtracer.nee", "0"));
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Gi") == 0);
        const auto status = h.runner->DescribeFeatures().Dump(0);
        EXPECT(status.find("\"hybridIndirect\":false") != std::string::npos);
        EXPECT(status.find("\"hybridIndirectReason\":\"nee=0\"") != std::string::npos);
        EXPECT(h.runner->SetParameter("pathtracer.nee", "1"));
        h.scene->SetVolumes({{.enabled = true, .position = {0.0f, 0.0f, 0.0f}, .size = 1.2f}});
        const auto volume = h.Frame();
        EXPECT(volume.validationErrors.empty());
        EXPECT(Passes(volume, "PathTracer.Indirect.Gi") == 0);
        EXPECT(h.runner->DescribeFeatures().Dump(0).find("\"hybridIndirectReason\":\"volumes\"") != std::string::npos);
    }
    {
        Headless h({"pathtracer", "probe_gi", "tonemap"});
        EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
        EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Gi") == 0);
        const auto status = h.runner->DescribeFeatures().Dump(0);
        EXPECT(status.find("\"hybridIndirectReason\":\"probe_gi\"") != std::string::npos);
    }
}

// Under the real-time clouds (CloudMarcher.h) the rays' misses read their maps, and the composite their layer in
// front of the surfaces, as the kernel's camera rays do.
TEST(HybridIndirect_ReadsTheRealTimeClouds)
{
    Headless h({"pathtracer", "tonemap"});
    air::renderer::Clouds clouds;
    clouds.enabled = true;
    clouds.bottom = 1500.0f;
    clouds.top = 2500.0f;
    h.scene->SetClouds(clouds);
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    for (int frame = 0; frame < 2; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const std::string layer = "read  Clouds.Layer[" + std::to_string(frame % 2) + "] as SRVCompute";
        for (std::string_view pass :
             {"PathTracer.Indirect.Gi", "PathTracer.Indirect.Reflect", "PathTracer.Indirect.Composite"})
        {
            EXPECT(PassHas(result.graphText, pass, layer));
        }
    }
}

// Mode B (docs/architecture.md §8.35): with the hybrid's direct light (§8.34) the frame is the hybrid's own, no kernel
// for the first surface. The passes run between the hybrid's direct light, which the reflections read on screen, and
// its composition, which adds their parts (and their lobes to the signals); each part of the light comes once. At every
// rate; in the passes' views the composite shows the view and leaves nothing to compose. Emissive triangles' light is
// ReSTIR DI's (without a sun too), or without it the passes' light sample, before the direct light that takes it in,
// whose reflections then add the emitters they reach to the frame's samples (not the signals).
TEST(HybridIndirect_ModeBIsAFrameOfTheHybridsOwn)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->AddFeature("denoiser", std::make_unique<SignalReader>()));
    h.device->WaitIdle();
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, BuiltinScene("sunset"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuse", "0"));
    for (const char* rate : {"1", "2", "4"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.indirectRate", rate));
        for (int frame = 0; frame < 2; ++frame)
        {
            const auto result = h.Frame();
            EXPECT(result.validationErrors.empty());
            for (std::string_view pass : kEveryFramePasses)
            {
                EXPECT(Passes(result, pass) == 1);
            }
            EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == (rate[0] == '1' ? 0u : 1u));
            EXPECT(Passes(result, "PathTracer.Trace") == 0);
            EXPECT(Passes(result, "PathTracer.HybridSurfaces") == 1);
            EXPECT(Passes(result, "PathTracer.HybridCompose") == 1);
            EXPECT(Passes(result, "PathTracer.Indirect.Light") == 0); // no emissive triangles
            const size_t gi = FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Gi'");
            EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.HybridDirectLight'") < gi);
            EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Composite'") <
                   FirstLine(result.commands, "BeginEvent 'PathTracer.HybridCompose'"));
            const std::string& graph = result.graphText;
            EXPECT(PassHas(graph, "PathTracer.Indirect.Reflect", "read  PathTracer.DirectLight"));
            EXPECT(!PassHas(graph, "PathTracer.Indirect.Reflect", "write PathTracer.Accumulation"));
            EXPECT(PassHas(graph, "PathTracer.Indirect.Composite", "write PathTracer.Indirect.DiffusePart"));
            EXPECT(PassHas(graph, "PathTracer.Indirect.Composite", "write PathTracer.Indirect.SpecularPart"));
            EXPECT(!PassHas(graph, "PathTracer.Indirect.Composite", "write PathTracer.Accumulation"));
            EXPECT(!PassHas(graph, "PathTracer.Indirect.Composite", "PathTracer.DiffuseSignal"));
            EXPECT(PassHas(graph, "PathTracer.HybridCompose", "read  PathTracer.Indirect.DiffusePart"));
            EXPECT(PassHas(graph, "PathTracer.HybridCompose", "write PathTracer.DiffuseSignal"));
        }
    }
    air::json::Value status = h.runner->FindFeature("pathtracer")->GetStatus();
    EXPECT(status.Dump(0).find("\"hybridIndirect\":true") != std::string::npos);
    EXPECT(status["hybrid"]["direct"].AsString() == "on");
    EXPECT(status["hybrid"]["ownFrame"].AsBool());
    // The passes' views: the composite writes the view into the frame, the composition has nothing to add.
    EXPECT(h.runner->SetParameter("pathtracer.indirectRate", "1"));
    air::renderer::FrameResult result;
    for (const char* view : {"26", "27", "28"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.debugView", view));
        result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Trace") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Composite") == 1);
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Composite", "write PathTracer.Accumulation"));
        EXPECT(Passes(result, "PathTracer.HybridCompose") == 0);
    }
    // The hybrid's own views leave the passes out.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "25"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(Passes(result, "PathTracer.Indirect.Gi") == 0 && Passes(result, "PathTracer.Trace") == 0);
    // Emissive triangles without a sun: ReSTIR DI's light in mode B, or the passes' light sample.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "0"));
    h.device->WaitIdle();
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, BuiltinScene("cornell_box"));
    h.camera = h.scene->Desc().camera;
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(Passes(result, "PathTracer.Trace") == 0 && Passes(result, "PathTracer.Indirect.Gi") == 1);
    EXPECT(Passes(result, "PathTracer.ReSTIRDI.Spatial") == 1);
    EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.ReSTIRDI.Spatial'") <
           FirstLine(result.commands, "BeginEvent 'PathTracer.HybridDirectLight'"));
    status = h.runner->FindFeature("pathtracer")->GetStatus();
    EXPECT(status["hybrid"]["ownFrame"].AsBool());
    EXPECT(!status["hybrid"]["lightSample"].AsBool()); // one light sample: ReSTIR DI's, not the hybrid's too
    EXPECT(Passes(result, "PathTracer.Indirect.Light") == 0);
    EXPECT(h.runner->SetParameter("pathtracer.restirDi", "0"));
    for (const char* signals : {"0", "1"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.denoiseDirect", signals));
        result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Trace") == 0 && Passes(result, "PathTracer.Indirect.Gi") == 1);
        EXPECT(Passes(result, "PathTracer.ReSTIRDI.Spatial") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Light") == 1);
        const size_t light = FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Light'");
        EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.HybridSurfaces'") < light);
        EXPECT(light < FirstLine(result.commands, "BeginEvent 'PathTracer.HybridDirectLight'"));
        const std::string& graph = result.graphText;
        EXPECT(PassHas(graph, "PathTracer.Indirect.Light", "write PathTracer.Accumulation"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Light", "write PathTracer.DiffuseSignal"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Reflect", "write PathTracer.Accumulation"));
        EXPECT(!PassHas(graph, "PathTracer.Indirect.Reflect", "PathTracer.SpecularSignal"));
        status = h.runner->FindFeature("pathtracer")->GetStatus();
        EXPECT(status["hybrid"]["ownFrame"].AsBool());
        EXPECT(!status["hybrid"]["lightSample"].AsBool()); // the passes' light sample alone
    }
    // In the passes' views the frame shows no direct light: no light sample of theirs.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "27"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(Passes(result, "PathTracer.Indirect.Light") == 0);
    EXPECT(!PassHas(result.graphText, "PathTracer.Indirect.Reflect", "write PathTracer.Accumulation"));
    // The hybrid's own view of the direct light (no passes): its surface pass draws the light sample.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "25"));
    result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(Passes(result, "PathTracer.Indirect.Light") == 0 && Passes(result, "PathTracer.Indirect.Gi") == 0);
    EXPECT(h.runner->FindFeature("pathtracer")->GetStatus()["hybrid"]["lightSample"].AsBool());
}

// Mode A: where the hybrid's direct light falls back (no rasterized first surface; accumulating) the kernel traces the
// first surface and the passes add to its samples; where the passes stand aside (a debug view of the paths), the
// hybrid's direct light runs over the kernel's frame.
TEST(HybridIndirect_ModeAWhereEitherPartFallsBack)
{
    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, BuiltinScene("sunset"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "2"));
    auto check = [&](bool indirect, bool direct)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Trace") == 1);
        EXPECT(Passes(result, "PathTracer.Indirect.Gi") == (indirect ? 1u : 0u));
        EXPECT(Passes(result, "PathTracer.HybridDirectLight") == (direct ? 1u : 0u));
        EXPECT(Passes(result, "PathTracer.HybridCompose") == 0);
        if (indirect)
        {
            EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Composite", "write PathTracer.Accumulation"));
        }
        air::json::Value status = h.runner->FindFeature("pathtracer")->GetStatus();
        EXPECT(!status["hybrid"]["ownFrame"].AsBool());
    };
    check(true, false); // no rasterized first surface
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    check(true, false); // accumulating (hybridIndirect=2 runs there)
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "8")); // the direct light alone: the hybrid's, not theirs
    check(false, true);
}

// Mode B with water (docs/architecture.md §8.37): the water kernel alone traces the pixels whose camera ray meets water
// (kFlagWaterPixels; their first surfaces invalid, so the passes leave them to it), its reflection paths in their pass,
// after the hybrid's surfaces and before the direct light: no plain kernel. Above the water and in it. With the water
// kernel for every pixel (water=2) the frame is mode A.
TEST(HybridIndirect_ModeBLeavesWaterToTheWaterKernel)
{
    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<air::renderer::Scene>(*h.device, BuiltinScene("pool"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.spp", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    const air::renderer::Camera under{.position = {0.0f, -2.0f, -9.0f}, .pitch = 0.3f}; // over the fifth step
    for (const air::renderer::Camera& camera : {h.camera, under})
    {
        h.camera = camera;
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Trace") == 1);
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.TraceWaterDefer'"));
        EXPECT(!ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.Trace'"));
        EXPECT(!ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.TraceSer'"));
        EXPECT(Passes(result, "PathTracer.WaterBranch") == 1);
        EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.HybridSurfaces'") <
               FirstLine(result.commands, "BeginEvent 'PathTracer.Trace'"));
        EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.WaterBranch'") <
               FirstLine(result.commands, "BeginEvent 'PathTracer.HybridDirectLight'"));
        for (std::string_view pass : kEveryFramePasses)
        {
            EXPECT(Passes(result, pass) == 1);
        }
        EXPECT(Passes(result, "PathTracer.HybridCompose") == 1);
        EXPECT(h.runner->FindFeature("pathtracer")->GetStatus()["hybrid"]["ownFrame"].AsBool());
    }
    EXPECT(h.runner->SetParameter("pathtracer.water", "2"));
    h.camera = h.scene->Desc().camera;
    const auto result = h.Frame();
    EXPECT(result.validationErrors.empty());
    EXPECT(Passes(result, "PathTracer.Indirect.Gi") == 1);
    EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Composite", "write PathTracer.Accumulation"));
    EXPECT(Passes(result, "PathTracer.HybridCompose") == 0);
    EXPECT(!h.runner->FindFeature("pathtracer")->GetStatus()["hybrid"]["ownFrame"].AsBool());
}

// The cache's keys tell its cells apart: no two of a million cells (four levels, the six directions, on both sides of
// the origin) share a bucket and a fingerprint, where a lookup of one would take the other's light. (A fingerprint
// made from the bucket's own hash had 72 such pairs here.)
TEST(HybridIndirect_CacheKeysTellCellsApart)
{
    constexpr air::u32 kBuckets = 1u << 16; // the default 2^19 slots
    std::vector<std::uint64_t> keys;
    keys.reserve(4 * 6 * 50 * 20 * 44);
    bool valid = true;
    for (int level : {air::pt::gpu::kCacheMinLevel, -1, 4, air::pt::gpu::kCacheMaxLevel})
    {
        for (air::u32 direction = 0; direction < 6; ++direction)
        {
            for (int z = -25; z < 25; ++z)
            {
                for (int y = -10; y < 10; ++y)
                {
                    for (int x = -22; x < 22; ++x)
                    {
                        const cache::CacheKey k = cache::CacheKeyOf(level, direction, x, y, z, kBuckets);
                        valid = valid && k.bucket < kBuckets && k.fingerprint != 0u;
                        keys.push_back((std::uint64_t(k.bucket) << 32) | k.fingerprint);
                    }
                }
            }
        }
    }
    EXPECT(valid);
    std::sort(keys.begin(), keys.end());
    EXPECT(std::adjacent_find(keys.begin(), keys.end()) == keys.end());
}

// The white furnace: the passes run (no light sampling, the environment through the cache), the frame validates; with
// the hybrid's direct light in mode B (the hybrid's surfaces give the sky, the passes the rest, though there is no
// sun).
TEST(HybridIndirect_RunsInTheFurnace)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.furnace", "1"));
    for (int frame = 0; frame < 4; ++frame)
    {
        if (frame == 2)
        {
            EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
            EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "1"));
        }
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Gi") == 1);
        EXPECT(Passes(result, "PathTracer.Trace") == (frame < 2 ? 1u : 0u));
        EXPECT(Passes(result, "PathTracer.HybridCompose") == (frame < 2 ? 0u : 1u));
    }
}

// The GI's continuations queued and traced together by a pass of their own (indirectDefer, on by default), after the
// GI and before whatever reads its light, at every rate and on either queue; off, the GI continues its hits inline. The
// two-state micromaps and the coarser cells' fallback change what the passes do, not which run.
TEST(HybridIndirect_DefersContinuationsAndTakesItsOptions)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuse", "0"));
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.Continue") == 1);
    EXPECT(h.runner->SetParameter("pathtracer.indirectDefer", "0"));
    const auto inlined = h.Frame();
    EXPECT(inlined.validationErrors.empty());
    EXPECT(Passes(inlined, "PathTracer.Indirect.Continue") == 0);
    EXPECT(h.runner->SetParameter("pathtracer.indirectDefer", "1"));
    for (const char* rate : {"1", "2", "4"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.indirectRate", rate));
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Continue") == 1);
        const size_t gi = FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Gi'");
        const size_t next = FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Continue'");
        EXPECT(gi < next);
        EXPECT(next < FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Reflect'"));
        if (std::string(rate) != "1")
        {
            EXPECT(next < FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Upsample'"));
        }
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Gi", "write PathTracer.Indirect.Continuations"));
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Continue", "read  PathTracer.Indirect.Continuations"));
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Continue", "write PathTracer.Indirect.TracedDiffuse"));
    }
    EXPECT(h.runner->SetParameter("pathtracer.indirectTwoState", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectFallback", "1"));
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(h.runner->SetParameter("pathtracer.indirectAsync", "1"));
    const auto async = h.Frame();
    EXPECT(async.validationErrors.empty());
    EXPECT(async.graphText.find("PathTracer.Indirect.Continue (Compute|AsyncCompute)") != std::string::npos);
}

// The interleaved history at rates 2 and 4 (indirectInterleave), under DLSS Ray Reconstruction (no sample reuse): the
// GI writes into textures kept across frames, the upsample keeps its traced pixels' surfaces and, from the second frame
// on, reads the last frame's light and surfaces through the motion vectors; at rate 1 there is none, and its textures
// go.
TEST(HybridIndirect_InterleavesAShortHistoryAtReducedRates)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->AddFeature("dlss", std::make_unique<RayReconstruction>()));
    h.device->WaitIdle();
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectInterleave", "1"));
    auto reads = [](const air::renderer::FrameResult& result)
    {
        return PassHas(result.graphText, "PathTracer.Indirect.Upsample", "read  PathTracer.Indirect.TracedSurface.") &&
               PassHas(result.graphText, "PathTracer.Indirect.Upsample", "read  PathTracer.MotionVectors");
    };
    for (const char* rate : {"2", "4"})
    {
        // The first frame at a rate (a new traced size) starts the history; the next ones read it, also while the
        // camera moves.
        EXPECT(h.runner->SetParameter("pathtracer.indirectRate", rate));
        const auto first = h.Frame();
        EXPECT(first.validationErrors.empty());
        EXPECT(PassHas(first.graphText, "PathTracer.Indirect.Gi", "write PathTracer.Indirect.TracedDiffuse."));
        EXPECT(PassHas(first.graphText, "PathTracer.Indirect.Upsample", "write PathTracer.Indirect.TracedSurface."));
        EXPECT(!reads(first));
        for (int frame = 0; frame < 2; ++frame)
        {
            h.camera.position.x += 0.05f;
            const auto next = h.Frame();
            EXPECT(next.validationErrors.empty());
            EXPECT(reads(next));
        }
    }
    EXPECT(h.runner->SetParameter("pathtracer.indirectRate", "1"));
    const auto full = h.Frame();
    EXPECT(full.validationErrors.empty());
    EXPECT(full.graphText.find("PathTracer.Indirect.TracedSurface") == std::string::npos);
}

// The automatic rate (indirectRate 0, the default): a ray per pixel while the camera stands still. A camera that turns
// or moves more than indirectMotionPixels in a frame moves: its first frame stays at rate 1 and keeps the rays rate 2
// would have traced (PathTracer.Indirect.Keep), the next ones trace at rate 2 and read that history. It stands still
// again after 8 frames under half the threshold (a motion between half and the whole keeps it moving, and does not
// start it). A still camera's frames are rate 1's, and a fixed rate ignores the camera. Under DLSS Ray Reconstruction
// (no sample reuse, which keeps no interleaved history).
TEST(HybridIndirect_AutomaticRateFollowsTheCamera)
{
    constexpr air::u32 kHeight = 32;
    Headless h({"pathtracer", "tonemap"}, 64, kHeight);
    Headless fixed({"pathtracer", "tonemap"}, 64, kHeight);
    for (Headless* run : {&h, &fixed})
    {
        EXPECT(run->runner->AddFeature("dlss", std::make_unique<RayReconstruction>()));
        run->device->WaitIdle();
        EXPECT(run->runner->SetParameter("pathtracer.accumulate", "0"));
        EXPECT(run->runner->SetParameter("pathtracer.hybridIndirect", "1"));
        EXPECT(run->runner->SetParameter("pathtracer.indirectMotionPixels", "1"));
    }
    EXPECT(fixed.runner->SetParameter("pathtracer.indirectRate", "1"));
    // A turn of so many pixels of the render height.
    auto turn = [&](Headless& run, float pixels)
    { run.camera.yaw += pixels * 2.0f * std::tan(0.5f * run.camera.verticalFov) / float(kHeight); };
    auto rate = [&]() { return h.runner->FindFeature("pathtracer")->GetStatus()["hybridIndirectRate"].AsNumber(); };
    auto reads = [](const air::renderer::FrameResult& result)
    {
        return PassHas(result.graphText, "PathTracer.Indirect.Upsample", "read  PathTracer.Indirect.TracedSurface.") &&
               PassHas(result.graphText, "PathTracer.Indirect.Upsample", "read  PathTracer.MotionVectors");
    };
    // Still: the same frames as at rate 1.
    for (int frame = 0; frame < 3; ++frame)
    {
        const auto result = h.Frame();
        const auto reference = fixed.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Keep") == 0);
        EXPECT(result.graphText == reference.graphText);
        EXPECT(rate() == 1.0);
    }
    // Under the threshold (a turn of 0.8 pixels; a step of 4 cm, 0.36 pixels seen 5 m away): still.
    turn(h, 0.8f);
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.Keep") == 0);
    h.camera.position.x += 0.04f;
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.Keep") == 0);
    EXPECT(rate() == 1.0);
    // A turn of 3 pixels: the first frame keeps its rays at rate 1, the next one reads them at rate 2.
    turn(h, 3.0f);
    const auto start = h.Frame();
    EXPECT(start.validationErrors.empty());
    EXPECT(Passes(start, "PathTracer.Indirect.Keep") == 1);
    EXPECT(Passes(start, "PathTracer.Indirect.Upsample") == 0);
    EXPECT(PassHas(start.graphText, "PathTracer.Indirect.Keep", "read  PathTracer.Indirect.TracedDiffuse"));
    EXPECT(PassHas(start.graphText, "PathTracer.Indirect.Keep", "write PathTracer.Indirect.TracedSurface."));
    EXPECT(PassHas(start.graphText, "PathTracer.Indirect.Keep", "write PathTracer.Indirect.TracedDiffuse."));
    EXPECT(rate() == 1.0);
    // A step of 50 cm (4.4 pixels seen 5 m away) moves it as well.
    h.camera.position.x += 0.5f;
    const auto moving = h.Frame();
    EXPECT(moving.validationErrors.empty());
    EXPECT(Passes(moving, "PathTracer.Indirect.Upsample") == 1);
    EXPECT(Passes(moving, "PathTracer.Indirect.Keep") == 0);
    EXPECT(reads(moving));
    EXPECT(rate() == 2.0);
    // Slowing to 0.8 pixels a frame keeps it moving; then 7 still frames at rate 2, and rate 1 from the 8th.
    turn(h, 0.8f);
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.Upsample") == 1);
    for (int frame = 1; frame <= 8; ++frame)
    {
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == (frame < 8 ? 1u : 0u));
        EXPECT(reads(result) == (frame < 8));
        EXPECT(Passes(result, "PathTracer.Indirect.Keep") == 0);
    }
    EXPECT(rate() == 1.0);
    // At rest the history's textures stay (nothing to allocate when it moves again); a fixed rate ignores the camera.
    turn(h, 3.0f);
    EXPECT(Passes(h.Frame(), "PathTracer.Indirect.Keep") == 1);
    for (int frame = 0; frame < 2; ++frame)
    {
        turn(fixed, 3.0f);
        const auto result = fixed.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Keep") == 0);
        EXPECT(result.graphText.find("PathTracer.Indirect.TracedSurface") == std::string::npos);
    }
    // While accumulating (hybridIndirect 2): rate 1 whatever the camera does.
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "2"));
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    for (int frame = 0; frame < 2; ++frame)
    {
        turn(h, 3.0f);
        const auto result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Keep") == 0);
    }
}

// Without DLSS Ray Reconstruction (indirectReuse 1, the default) the GI writes its samples
// (PathTracer.Indirect.Samples, its continuations too) and PathTracer.Indirect.Reuse resamples them into every pixel's
// GI before the reflections read it, in frames at rate 1 (no upsampling, no interleaved history): at a fixed rate 1 and
// at rest under the automatic rate, whose moving camera (rate 2) and the fixed rates 2 and 4 trace and upsample as
// without it. Its final reservoirs alternate between two buffers, the previous frame's read through the motion vectors
// from the second frame on, and not across a reset (a new scene) or a frame without reuse. While accumulating only
// indirectReuse 2 reuses. Mode B (a frame of the hybrid's own) reuses alike; every round count validates. At the full
// resolution (indirectReuseHalf 0; the half resolution: HybridIndirect_ReusesAtHalfTheResolution).
TEST(HybridIndirect_ReusesItsSamplesWithoutRayReconstruction)
{
    Headless h({"pathtracer", "tonemap"});
    EXPECT(h.runner->AddFeature("denoiser", std::make_unique<SignalReader>()));
    h.device->WaitIdle();
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuseHalf", "0"));
    auto reuses = [](const air::renderer::FrameResult& result, bool previous)
    {
        const std::string& graph = result.graphText;
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Reuse") == 1);
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Keep") == 0);
        EXPECT(PassHas(graph, "PathTracer.Indirect.Gi", "write PathTracer.Indirect.Samples"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Continue", "write PathTracer.Indirect.Samples"));
        // The GI and its continuations in their permutations that write samples (IndirectGiSamples.hlsl).
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.Indirect.GiSamples'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.Indirect.ContinueSamples'"));
        EXPECT(!ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.Indirect.Gi'"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Reuse", "read  PathTracer.Indirect.Samples"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Reuse", "write PathTracer.Indirect.Diffuse"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Reuse", "write PathTracer.Indirect.GiSpecular"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Reflect", "read  PathTracer.Indirect.Diffuse"));
        EXPECT(graph.find("PathTracer.Indirect.Traced") == std::string::npos);
        EXPECT(PassHas(graph, "PathTracer.Indirect.Reuse", "read  PathTracer.MotionVectors") == previous);
        const char written = Reservoirs(graph, "PathTracer.Indirect.Reuse", "write");
        const char read = Reservoirs(graph, "PathTracer.Indirect.Reuse", "read ");
        EXPECT(written != 0);
        EXPECT(previous ? read != 0 && read != written : read == 0);
        const size_t reuse = FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Reuse'");
        EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Continue'") < reuse);
        EXPECT(reuse < FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Reflect'"));
        return written;
    };
    char last = 0;
    for (int frame = 0; frame < 3; ++frame)
    {
        const char written = reuses(h.Frame(), frame > 0);
        EXPECT(written != last);
        last = written;
    }
    auto reused = [&]() { return h.runner->FindFeature("pathtracer")->GetStatus()["hybridIndirectReuse"].AsBool(); };
    auto rate = [&]() { return h.runner->FindFeature("pathtracer")->GetStatus()["hybridIndirectRate"].AsNumber(); };
    auto upsamples = [](const air::renderer::FrameResult& result)
    {
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Reuse") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == 1);
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.Indirect.Gi'"));
        EXPECT(result.graphText.find("PathTracer.Indirect.Samples") == std::string::npos);
        EXPECT(result.graphText.find("PathTracer.Indirect.Reservoirs") == std::string::npos);
    };
    EXPECT(reused());
    // The fixed rates 2 and 4 upsample without it; a fixed rate 1 and the automatic one (0) at rest reuse.
    for (const char* fixed : {"2", "4"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.indirectRate", fixed));
        upsamples(h.Frame());
        upsamples(h.Frame());
        EXPECT(!reused());
        EXPECT(rate() == double(fixed[0] - '0'));
    }
    for (const char* setting : {"1", "0"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.indirectRate", setting));
        reuses(h.Frame(), false); // a new setting resets the history
        reuses(h.Frame(), true);
        EXPECT(reused());
        EXPECT(rate() == 1.0);
    }
    // Every round count.
    for (const char* rounds : {"0", "2", "4", "1"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.indirectReuseRounds", rounds));
        reuses(h.Frame(), false);
    }
    // A new scene starts afresh; so does a frame after one without reuse.
    h.scene->SetEnvironment({0.2f, 0.3f, 0.4f});
    reuses(h.Frame(), false);
    reuses(h.Frame(), true);
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuse", "0"));
    const auto off = h.Frame();
    EXPECT(off.validationErrors.empty());
    EXPECT(Passes(off, "PathTracer.Indirect.Reuse") == 0);
    EXPECT(off.graphText.find("PathTracer.Indirect.Reservoirs") == std::string::npos);
    EXPECT(!h.runner->FindFeature("pathtracer")->GetStatus()["hybridIndirectReuse"].AsBool());
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuse", "1"));
    reuses(h.Frame(), false);
    reuses(h.Frame(), true);
    // The automatic rate's moving camera pauses it: the first frame keeps its rays at rate 1, the next ones trace at
    // rate 2 and upsample, also the 7 still frames before it stands still again; then the reuse starts afresh.
    h.camera.yaw += 0.05f;
    const auto start = h.Frame();
    EXPECT(start.validationErrors.empty());
    EXPECT(Passes(start, "PathTracer.Indirect.Reuse") == 0);
    EXPECT(Passes(start, "PathTracer.Indirect.Keep") == 1);
    EXPECT(!reused());
    for (int frame = 0; frame < 3; ++frame)
    {
        h.camera.yaw += 0.05f;
        upsamples(h.Frame());
        EXPECT(rate() == 2.0);
    }
    for (int frame = 1; frame < 8; ++frame)
    {
        upsamples(h.Frame());
    }
    reuses(h.Frame(), false);
    reuses(h.Frame(), true);
    EXPECT(rate() == 1.0);
    // Accumulating: only indirectReuse 2.
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "2"));
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    const auto accumulating = h.Frame();
    EXPECT(accumulating.validationErrors.empty());
    EXPECT(Passes(accumulating, "PathTracer.Indirect.Gi") == 1);
    EXPECT(Passes(accumulating, "PathTracer.Indirect.Reuse") == 0);
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuse", "2"));
    reuses(h.Frame(), false);
    reuses(h.Frame(), true);

    // Mode B: the reuse's light goes into the parts the hybrid composes.
    Headless b({"pathtracer", "tonemap"});
    EXPECT(b.runner->AddFeature("denoiser", std::make_unique<SignalReader>()));
    b.device->WaitIdle();
    b.scene = std::make_unique<air::renderer::Scene>(*b.device, BuiltinScene("sunset"));
    b.camera = b.scene->Desc().camera;
    EXPECT(b.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(b.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(b.runner->SetParameter("pathtracer.hybridDirect", "1"));
    EXPECT(b.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    EXPECT(b.runner->SetParameter("pathtracer.indirectReuseHalf", "0"));
    for (int frame = 0; frame < 2; ++frame)
    {
        const auto result = b.Frame();
        reuses(result, frame > 0);
        EXPECT(Passes(result, "PathTracer.HybridCompose") == 1);
        EXPECT(PassHas(result.graphText, "PathTracer.Indirect.Composite", "write PathTracer.Indirect.DiffusePart"));
    }
}

// At half the resolution (indirectReuseHalf 1, the default) the GI traces one pixel of each 2 x 2 (rate 4) at rest and
// moving alike, PathTracer.Indirect.Reuse resamples the traced texels' samples into their final reservoirs (writing no
// pixels' light) and PathTracer.Indirect.Resolve shades every pixel from them, before the reflections read it. Every
// visibility test validates; mode B too.
TEST(HybridIndirect_ReusesAtHalfTheResolution)
{
    auto halves = [](const air::renderer::FrameResult& result, bool previous)
    {
        const std::string& graph = result.graphText;
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Reuse") == 1);
        EXPECT(Passes(result, "PathTracer.Indirect.Resolve") == 1);
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Keep") == 0);
        EXPECT(PassHas(graph, "PathTracer.Indirect.Gi", "write PathTracer.Indirect.Samples"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Reuse", "read  PathTracer.Indirect.Samples"));
        EXPECT(!PassHas(graph, "PathTracer.Indirect.Reuse", "write PathTracer.Indirect.Diffuse"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Resolve", "write PathTracer.Indirect.Diffuse"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Resolve", "write PathTracer.Indirect.GiSpecular"));
        EXPECT(PassHas(graph, "PathTracer.Indirect.Reuse", "read  PathTracer.MotionVectors") == previous);
        const char written = Reservoirs(graph, "PathTracer.Indirect.Reuse", "write");
        EXPECT(written != 0 && Reservoirs(graph, "PathTracer.Indirect.Resolve", "read ") == written);
        const size_t resolve = FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Resolve'");
        EXPECT(FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Reuse'") < resolve);
        EXPECT(resolve < FirstLine(result.commands, "BeginEvent 'PathTracer.Indirect.Reflect'"));
    };
    Headless h({"pathtracer", "tonemap"});
    auto readerOwned = std::make_unique<SignalReader>();
    const SignalReader* reader = readerOwned.get();
    EXPECT(h.runner->AddFeature("denoiser", std::move(readerOwned)));
    h.device->WaitIdle();
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    auto rate = [&]() { return h.runner->FindFeature("pathtracer")->GetStatus()["hybridIndirectRate"].AsNumber(); };
    for (int frame = 0; frame < 3; ++frame)
    {
        halves(h.Frame(), frame > 0);
        EXPECT(rate() == 4.0);
        EXPECT(reader->sampleRate == 0.25); // a ray per 2 x 2 pixels: the denoisers accumulate longer
    }
    // Without the outlier filter too.
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuseOutliers", "0"));
    halves(h.Frame(), false);
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuseOutliers", "40"));
    halves(h.Frame(), false);
    // Moving: still at half the resolution, the history kept.
    for (int frame = 0; frame < 3; ++frame)
    {
        h.camera.yaw += 0.05f;
        halves(h.Frame(), true);
        EXPECT(rate() == 4.0);
    }
    for (const char* visibility : {"0", "2", "1"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.indirectReuseVisibility", visibility));
        halves(h.Frame(), false); // a new setting resets the history
        halves(h.Frame(), true);
    }
    // Back to the full resolution: rate 1 at rest (once the camera has stood still for indirectMotionHold frames, 8),
    // reused there.
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuseHalf", "0"));
    for (int frame = 0; frame < 8; ++frame)
    {
        h.Frame();
    }
    const auto full = h.Frame();
    EXPECT(full.validationErrors.empty());
    EXPECT(Passes(full, "PathTracer.Indirect.Resolve") == 0);
    EXPECT(Passes(full, "PathTracer.Indirect.Reuse") == 1);
    EXPECT(rate() == 1.0);
    EXPECT(reader->sampleRate == 1.0);

    Headless b({"pathtracer", "tonemap"});
    EXPECT(b.runner->AddFeature("denoiser", std::make_unique<SignalReader>()));
    b.device->WaitIdle();
    b.scene = std::make_unique<air::renderer::Scene>(*b.device, BuiltinScene("sunset"));
    b.camera = b.scene->Desc().camera;
    EXPECT(b.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(b.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(b.runner->SetParameter("pathtracer.hybridDirect", "1"));
    EXPECT(b.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    for (int frame = 0; frame < 2; ++frame)
    {
        const auto result = b.Frame();
        halves(result, frame > 0);
        EXPECT(Passes(result, "PathTracer.HybridCompose") == 1);
    }
}

// Under DLSS Ray Reconstruction (slots::kRayReconstruction) the automatic reuse stands aside: the graph is the one
// without reuse, frame for frame, at rest and moving (rate 2 upsampled with its interleaved history). indirectReuse 2
// reuses under it too, once the camera stands still.
TEST(HybridIndirect_KeepsItsSamplesIndependentUnderRayReconstruction)
{
    Headless h({"pathtracer", "tonemap"});
    Headless off({"pathtracer", "tonemap"});
    for (Headless* run : {&h, &off})
    {
        EXPECT(run->runner->AddFeature("dlss", std::make_unique<RayReconstruction>()));
        run->device->WaitIdle();
        EXPECT(run->runner->SetParameter("pathtracer.accumulate", "0"));
        EXPECT(run->runner->SetParameter("pathtracer.hybridIndirect", "1"));
    }
    EXPECT(off.runner->SetParameter("pathtracer.indirectReuse", "0"));
    for (int frame = 0; frame < 6; ++frame)
    {
        if (frame >= 3)
        {
            h.camera.yaw += 0.05f;
            off.camera.yaw += 0.05f;
        }
        const auto result = h.Frame();
        const auto reference = off.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(Passes(result, "PathTracer.Indirect.Reuse") == 0);
        EXPECT(Passes(result, "PathTracer.Indirect.Upsample") == (frame >= 4 ? 1u : 0u));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.Indirect.Gi'"));
        EXPECT(result.graphText == reference.graphText);
        EXPECT(result.commands == reference.commands);
    }
    EXPECT(!h.runner->FindFeature("pathtracer")->GetStatus()["hybridIndirectReuse"].AsBool());
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuse", "2"));
    EXPECT(h.runner->SetParameter("pathtracer.indirectReuseHalf", "0")); // half the resolution reuses at once
    for (int frame = 1; frame < 8; ++frame)
    {
        EXPECT(Passes(h.Frame(), "PathTracer.Indirect.Reuse") == 0);
    }
    const auto always = h.Frame();
    EXPECT(always.validationErrors.empty());
    EXPECT(Passes(always, "PathTracer.Indirect.Reuse") == 1);
    EXPECT(Passes(always, "PathTracer.Indirect.Upsample") == 0);
}
