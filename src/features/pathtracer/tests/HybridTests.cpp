// The hybrid frame's direct light (pathtracer.hybridDirect, docs/architecture.md §8.34) on the Null backend: its passes
// and their validation over the paths' frame and in frames of its own (the kernel does not run), their order, the
// fallbacks and the reasons the status gives, the preset, the variants of its surface pass, grass, and its history
// across frames, settings and render-origin moves; and the statistics of its visibility's staleness test.

#include "TestHelpers.h"

#include "../shaders/HybridShared.h" // shared with HybridShadowTemporal.hlsl (the feature's shaders are private)
#include "air/renderer/Transfer.h"   // HalfToFloat, FloatToHalf: the history texture's rounding

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>

using namespace air;
using namespace airtest;

namespace
{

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

// Whether the graph's text has both passes, the first before the second.
bool PassBefore(const std::string& graph, std::string_view first, std::string_view second)
{
    const size_t a = graph.find("] " + std::string(first) + " (");
    const size_t b = graph.find("] " + std::string(second) + " (");
    return a != std::string::npos && b != std::string::npos && a < b;
}

// The pass's line in the graph's text ("[N] Name (Flags)"), empty without it.
std::string PassLine(const std::string& graph, std::string_view pass)
{
    const size_t at = graph.find("] " + std::string(pass) + " (");
    if (at == std::string::npos)
    {
        return {};
    }
    const size_t begin = graph.rfind('[', at);
    return graph.substr(begin, graph.find('\n', at) - begin);
}

const char* const kHybridPasses[] = {"PathTracer.HybridSurfaces", "PathTracer.HybridSunRays",
                                     "PathTracer.HybridShadowTemporal", "PathTracer.HybridShadowFilter",
                                     "PathTracer.HybridDirectLight"};

bool HasHybridPasses(const renderer::FrameResult& frame)
{
    for (const char* pass : kHybridPasses)
    {
        if (!HasPass(frame.graphText, pass))
        {
            return false;
        }
    }
    return true;
}

bool HasNoHybridPass(const renderer::FrameResult& frame)
{
    for (const char* pass : kHybridPasses)
    {
        if (HasPass(frame.graphText, pass))
        {
            return false;
        }
    }
    return true;
}

bool Valid(const renderer::FrameResult& frame)
{
    for (const std::string& e : frame.validationErrors)
    {
        std::fprintf(stderr, "  %s\n", e.c_str());
    }
    return frame.validationErrors.empty();
}

json::Value HybridStatus(Headless& h)
{
    return h.runner->FindFeature("pathtracer")->GetStatus()["hybrid"];
}

bool DirectIsOn(Headless& h)
{
    return HybridStatus(h)["direct"].AsString() == "on";
}

// Whether the status gives this reason for not using the hybrid's direct light.
bool FallsBack(Headless& h, std::string_view reason)
{
    const std::string direct = HybridStatus(h)["direct"].AsString();
    return direct.starts_with("off: ") && direct.find(reason) != std::string::npos;
}

u32 HistoryResets(Headless& h)
{
    return u32(HybridStatus(h)["historyResets"].AsNumber());
}

// The sunset under the hybrid's direct light, in real time over the rasterized first surface.
void UseScene(Headless& h, renderer::SceneDesc desc)
{
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "1"));
}

// The Cornell box's emissive ceiling light and the sun of a physical sky.
renderer::SceneDesc SunAndTriangleLights()
{
    renderer::SceneDesc desc = BuiltinScene("cornell_box");
    desc.sky.physical = true;
    desc.sky.sunElevation = 40.0f;
    return desc;
}

// A meadow: a flat ground that grows grass (§8.31) under a low sun.
renderer::SceneDesc Meadow()
{
    renderer::SceneDesc desc;
    renderer::Mesh mesh;
    mesh.name = "Ground";
    auto vertex = [](float x, float z) { return gpu::Vertex{{x, 0.0f, z}, 0.0f, {0.0f, 1.0f, 0.0f}, 0.0f}; };
    mesh.vertices = {vertex(-60.0f, -60.0f), vertex(60.0f, -60.0f), vertex(60.0f, 60.0f), vertex(-60.0f, 60.0f)};
    mesh.indices = {0, 2, 1, 0, 3, 2};
    desc.meshes.push_back(mesh);
    desc.materials.push_back({.name = "Ground", .baseColor = {0.1f, 0.15f, 0.05f}, .grass = 1.0f});
    desc.instances.push_back({.name = "Ground", .mesh = 0, .material = 0});
    desc.sky = {.physical = true, .sunElevation = 25.0f, .sunAzimuth = 20.0f};
    desc.camera.position = {0.0f, 1.7f, 0.0f};
    return desc;
}

} // namespace

TEST(Hybrid_GlassOnlyOverTheLitFrameHeadless)
{
    Headless h({"pathtracer", "taa", "tonemap"});
    UseScene(h, BuiltinScene("glass"));
    EXPECT(h.runner->SetParameter("pathtracer.hybrid", "1"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(HasPass(frame.graphText, "PathTracer.GlassLayer"));
    EXPECT(PassBefore(frame.graphText, "PathTracer.HybridCompose", "PathTracer.GlassLayer"));
    EXPECT(PassBefore(frame.graphText, "PathTracer.GlassLayer", "PathTracer.Resolve"));
    // The layer filters the sun through its panes: in the sun's maps they would be boards.
    const auto casters = [&]
    { return h.runner->FindFeature("pathtracer")->GetStatus()["virtualShadows"]["meshCasters"].AsNumber(); };
    const double withLayer = casters();
    EXPECT(withLayer > 0);
    frame = h.Frame();
    EXPECT(Valid(frame) && !HasPass(frame.graphText, "VirtualShadow.Reset"));

    EXPECT(h.runner->SetParameter("pathtracer.guides", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(!HasPass(frame.graphText, "PathTracer.GlassLayer"));
    // Without it they stop the sun as they stop its rays, and no page rendered without them is kept.
    EXPECT(casters() > withLayer);
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Reset"));
    EXPECT(h.runner->SetParameter("pathtracer.guides", "1"));
    frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(HasPass(frame.graphText, "PathTracer.GlassLayer"));
    EXPECT(casters() == withLayer);
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Reset"));

    UseScene(h, BuiltinScene("glass_opaque"));
    frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(!HasPass(frame.graphText, "PathTracer.GlassLayer"));
}

TEST(Hybrid_SunLightOverThePathsFrameHeadless)
{
    Headless h({"pathtracer", "taa", "tonemap"});
    UseScene(h, BuiltinScene("sunset"));

    // The paths still run for everything but the sun's light at the first surface, which the hybrid's passes add, its
    // shadows from the virtual shadow maps: rays only where those do not know.
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(HasHybridPasses(frame));
    EXPECT(HasPass(frame.graphText, "PathTracer.Trace"));
    EXPECT(HasPass(frame.graphText, "Raster.Visibility"));
    EXPECT(!HasPass(frame.graphText, "ShadowCascades.Render"));
    EXPECT(PassBefore(frame.graphText, "VirtualShadow.Mark", "VirtualShadow.Light"));
    EXPECT(PassReads(frame.graphText, "PathTracer.HybridSunRays", "VirtualShadow.Light"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'VirtualShadow.Light'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.HybridSurfaces'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.HybridSunRays'"));
    EXPECT(DirectIsOn(h));
    EXPECT(!HybridStatus(h)["ownFrame"].AsBool());
    EXPECT(HistoryResets(h) == 1);
    // All on the graphics queue (on the compute queue, beside the trace, they saved nothing: §8.34).
    for (const char* pass : kHybridPasses)
    {
        EXPECT(PassLine(frame.graphText, pass).find("AsyncCompute") == std::string::npos);
    }

    // The visibility's history goes on from frame to frame, and a moving camera keeps it (the reprojection decides
    // pixel by pixel).
    frame = h.Frame();
    EXPECT(Valid(frame));
    h.camera.position.x += 0.25f;
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(HistoryResets(h) == 1);

    // A setting that changes the image starts it again; its own settings run the same passes.
    EXPECT(h.runner->SetParameter("pathtracer.hybridShadowFilter", "0.5"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(HistoryResets(h) == 2);
    EXPECT(h.runner->SetParameter("pathtracer.hybridSunRays", "4"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridShadowRate", "2"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridShadowHistory", "8"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridShadowFilter", "0"));
    for (int i = 0; i < 3; ++i)
    {
        frame = h.Frame();
        EXPECT(Valid(frame) && HasHybridPasses(frame));
    }

    // Without the maps the rays find all of it.
    for (const char* maps : {"pathtracer.rasterShadows", "pathtracer.virtualShadows"})
    {
        EXPECT(h.runner->SetParameter(maps, "0"));
        frame = h.Frame();
        EXPECT(Valid(frame) && HasHybridPasses(frame));
        EXPECT(!HasPass(frame.graphText, "VirtualShadow.Mark") && !HasPass(frame.graphText, "VirtualShadow.Light"));
        EXPECT(!HasPass(frame.graphText, "ShadowCascades.Render"));
        EXPECT(h.runner->SetParameter(maps, "1"));
    }

    // Off: the paths take the sun again, through its maps.
    EXPECT(h.runner->SetParameter("pathtracer.hybridDirect", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasNoHybridPass(frame));
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Mark"));
}

TEST(Hybrid_FramesOfItsOwnRunWithoutTheKernelHeadless)
{
    Headless h({"pathtracer", "taa", "tonemap"});
    UseScene(h, SunAndTriangleLights());

    // Its view of the direct light alone: the surface pass writes what the kernel's first vertex does (the guides, the
    // primary hits ReSTIR DI reads, the samples), ReSTIR DI lights the triangles and no path is traced.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "25"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(HasHybridPasses(frame));
    EXPECT(!HasPass(frame.graphText, "PathTracer.Trace"));
    EXPECT(HasPass(frame.graphText, "PathTracer.ReSTIRDI.Initial"));
    EXPECT(HasPass(frame.graphText, "PathTracer.ReSTIRDI.Spatial"));
    EXPECT(!HasPass(frame.graphText, "PathTracer.ReSTIRGI.Spatial"));
    EXPECT(DirectIsOn(h) && HybridStatus(h)["ownFrame"].AsBool());
    // Its direct light is whole (ReSTIR DI's triangles in it) before the indirect light's passes, which read it; this
    // view shows that texture as they read it, decoded into the samples by the composition.
    EXPECT(PassBefore(frame.graphText, "PathTracer.ReSTIRDI.Spatial", "PathTracer.HybridDirectLight"));
    EXPECT(PassBefore(frame.graphText, "PathTracer.HybridDirectLight", "PathTracer.HybridCompose"));
    EXPECT(frame.graphText.find("read  PathTracer.DirectLight as SRVCompute") != std::string::npos);
    frame = h.Frame();
    EXPECT(Valid(frame));

    // Without ReSTIR DI the surface pass samples the triangles itself.
    EXPECT(h.runner->SetParameter("pathtracer.restirDi", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(!HasPass(frame.graphText, "PathTracer.Trace"));
    EXPECT(!HasPass(frame.graphText, "PathTracer.ReSTIRDI.Initial"));

    // The views of the sun's visibility replace the samples: neither paths nor ReSTIR run.
    EXPECT(h.runner->SetParameter("pathtracer.restirDi", "1"));
    for (const char* view : {"23", "24"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.debugView", view));
        frame = h.Frame();
        EXPECT(Valid(frame) && HasHybridPasses(frame));
        EXPECT(!HasPass(frame.graphText, "PathTracer.Trace"));
        EXPECT(!HasPass(frame.graphText, "PathTracer.ReSTIRDI.Initial"));
    }

    // The lit view: the paths run, ReSTIR DI too, the hybrid adds the sun's light into the paths' samples first.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(HasPass(frame.graphText, "PathTracer.Trace"));
    EXPECT(HasPass(frame.graphText, "PathTracer.ReSTIRDI.Initial"));
    EXPECT(PassBefore(frame.graphText, "PathTracer.Trace", "PathTracer.HybridDirectLight"));
    EXPECT(PassBefore(frame.graphText, "PathTracer.HybridDirectLight", "PathTracer.ReSTIRDI.Initial"));
    EXPECT(!HybridStatus(h)["ownFrame"].AsBool());
}

// Under airShadows (docs/architecture.md §8.9) a frame of the hybrid's own counts the air's light where the air is lit:
// a pixel of each cell traces the air's two rays (PathTracer.HybridAirRays), the cells keep them over frames
// (PathTracer.HybridAirTemporal), and PathTracer.HybridDirectLight adds the air, writing the light it added for the
// reflections (PathTracer.AirLight), which take it out of the surfaces' light. Off, no pass runs; over the paths' frame
// (mode A) the kernel weighs the air itself and writes that texture.
TEST(Hybrid_AirIsLitInFramesOfItsOwnHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    UseScene(h, SunAndTriangleLights());
    EXPECT(h.runner->SetParameter("pathtracer.hybridIndirect", "1"));
    for (const char* cell : {"2", "1", "4"})
    {
        EXPECT(h.runner->SetParameter("pathtracer.hybridAirCell", cell));
        for (int i = 0; i < 2; ++i)
        {
            const renderer::FrameResult frame = h.Frame();
            EXPECT(Valid(frame) && HasHybridPasses(frame));
            EXPECT(HybridStatus(h)["ownFrame"].AsBool());
            EXPECT(PassBefore(frame.graphText, "PathTracer.HybridSurfaces", "PathTracer.HybridAirRays"));
            EXPECT(PassBefore(frame.graphText, "PathTracer.HybridAirRays", "PathTracer.HybridAirTemporal"));
            EXPECT(PassBefore(frame.graphText, "PathTracer.HybridAirTemporal", "PathTracer.HybridDirectLight"));
            EXPECT(PassReads(frame.graphText, "PathTracer.HybridDirectLight", "PathTracer.HybridAirHistory"));
            EXPECT(PassReads(frame.graphText, "PathTracer.Indirect.Reflect", "PathTracer.AirLight"));
            EXPECT(!HasPass(frame.graphText, "PathTracer.Trace"));
        }
    }
    EXPECT(h.runner->SetParameter("pathtracer.airShadows", "0"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(!HasPass(frame.graphText, "PathTracer.HybridAirRays"));
    EXPECT(!HasPass(frame.graphText, "PathTracer.HybridAirTemporal"));
    EXPECT(!PassReads(frame.graphText, "PathTracer.Indirect.Reflect", "PathTracer.AirLight"));
    EXPECT(h.runner->SetParameter("pathtracer.airShadows", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && !HybridStatus(h)["ownFrame"].AsBool());
    EXPECT(!HasPass(frame.graphText, "PathTracer.HybridAirRays"));
    EXPECT(PassBefore(frame.graphText, "PathTracer.Trace", "PathTracer.Indirect.Reflect"));
    EXPECT(PassReads(frame.graphText, "PathTracer.Indirect.Reflect", "PathTracer.AirLight"));
}

TEST(Hybrid_FallsBackAndSaysWhyHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    UseScene(h, BuiltinScene("sunset"));

    // Accumulating, the paths are the reference.
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame) && HasNoHybridPass(frame));
    EXPECT(HasPass(frame.graphText, "PathTracer.Trace"));
    EXPECT(FallsBack(h, "accumulating"));

    // Without a rasterized first surface there are no surfaces to compute it over.
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasNoHybridPass(frame));
    EXPECT(FallsBack(h, "rasterized first surface"));

    // A debug view of the paths' (the normals) shows the paths' frame.
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "1"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasNoHybridPass(frame));
    EXPECT(FallsBack(h, "debug view"));

    // Back in the lit view it runs, its history started again.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(DirectIsOn(h));
}

TEST(Hybrid_PresetTurnsItsPartsOnHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, BuiltinScene("sunset"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    renderer::RenderFeature* tracer = h.runner->FindFeature("pathtracer");
    // The switches the preset turns on keep what they are set to: off.
    const auto keptOff = [&]
    {
        bool off = true;
        for (const auto& entry : tracer->Parameters().Entries())
        {
            if (entry.name == "raster" || entry.name == "hybridDirect")
            {
                off = off && !**std::get_if<bool*>(&entry.value);
            }
            else if (entry.name == "hybridIndirect")
            {
                off = off && **std::get_if<u32*>(&entry.value) == 0;
            }
        }
        return off;
    };

    // The preset alone makes a frame of the hybrid's own (§8.35's mode B): the first surface rasterized, its direct
    // light computed over it, its GI and reflections traced; neither the kernel nor ReSTIR GI runs.
    EXPECT(tracer->GetStatus()["hybridSupport"].AsString() == "yes");
    EXPECT(h.runner->SetParameter("pathtracer.hybrid", "1"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame));
    EXPECT(HasPass(frame.graphText, "Raster.Visibility"));
    EXPECT(HasHybridPasses(frame));
    EXPECT(HasPass(frame.graphText, "PathTracer.Indirect.Gi") &&
           HasPass(frame.graphText, "PathTracer.Indirect.Reflect"));
    EXPECT(!HasPass(frame.graphText, "PathTracer.Trace"));
    EXPECT(DirectIsOn(h) && HybridStatus(h)["ownFrame"].AsBool());
    EXPECT(tracer->GetStatus()["hybridIndirect"].AsBool() && !tracer->GetStatus()["restirGi"].AsBool());
    EXPECT(keptOff());

    // Accumulating, the path tracer is the reference: its camera rays, its paths the indirect light too.
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasNoHybridPass(frame));
    EXPECT(HasPass(frame.graphText, "PathTracer.Trace") && !HasPass(frame.graphText, "PathTracer.Indirect.Gi"));
    EXPECT(FallsBack(h, "accumulating") && !tracer->GetStatus()["hybridIndirect"].AsBool());

    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybrid", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasNoHybridPass(frame));
    EXPECT(!HasPass(frame.graphText, "Raster.Visibility") && !HasPass(frame.graphText, "PathTracer.Indirect.Gi"));
    EXPECT(keptOff());
}

TEST(Hybrid_HistoryFollowsTheRenderOriginHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    UseScene(h, BuiltinScene("prop_world"));
    h.scene->FollowCamera(h.camera);
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    frame = h.Frame();
    EXPECT(Valid(frame));
    const u32 resets = HistoryResets(h);
    const u64 version = h.scene->Get().version;

    // Past the reach the render origin moves by a step and the camera back by as much: the previous camera moves
    // with it (renderer::FollowOrigin), so the visibility's history is reprojected as on any other frame (the cells
    // that stream in and out change the geometry, GpuScene::geometryVersion, not the scene's version).
    h.camera.position.x += 1500.0f;
    EXPECT(h.scene->FollowCamera(h.camera));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(h.scene->Get().version == version);
    EXPECT(HistoryResets(h) == resets);

    // A change of the scene's (GpuScene::version: here the material of an instance) starts it again.
    renderer::Material material = h.scene->Desc().materials[0];
    material.roughness = material.roughness < 0.5f ? 0.75f : 0.25f;
    h.scene->SetMaterial(0, material);
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(HistoryResets(h) == resets + 1);
}

// Clear coats and subsurface scattering: the layered variant (AIR_PT_LAYERED), as the paths' kernels.
TEST(Hybrid_CoatedSurfacesHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    renderer::SceneDesc desc = BuiltinScene("coated");
    desc.sky.physical = true;
    desc.sky.sunElevation = 35.0f;
    UseScene(h, std::move(desc));
    const renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.HybridSurfacesLayered'"));
}

// Real-time volumes: the sun reaches the surfaces through their shadow maps (AIR_PT_VOLUME_SHADOWS), and the
// samples carry their first hit's distance to the march.
TEST(Hybrid_VolumesHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    UseScene(h, BuiltinScene("smoke"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.HybridSurfacesVolume'"));
    EXPECT(HasPass(frame.graphText, "VolumeMarch.March"));
    EXPECT(PassBefore(frame.graphText, "PathTracer.HybridDirectLight", "VolumeMarch.March"));
    // In a frame of its own too, the surfaces' light is whole before the march lays the volumes over it.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "25"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(!HasPass(frame.graphText, "PathTracer.Trace"));
    EXPECT(PassBefore(frame.graphText, "PathTracer.HybridDirectLight", "VolumeMarch.March"));
}

// Real-time clouds: the sun's light through their shadow and the layer in front of the surfaces.
TEST(Hybrid_CloudsHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    UseScene(h, BuiltinScene("cumulus"));
    for (int i = 0; i < 2; ++i)
    {
        const renderer::FrameResult frame = h.Frame();
        EXPECT(Valid(frame) && HasHybridPasses(frame));
    }
}

TEST(Hybrid_GrassHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    UseScene(h, Meadow());

    // The blades are lit as the kernel lights them (the surface pass reads what they are from the grass's records), and
    // their contact shadows are marched through the frame's depth and visibility buffer (they are in no TLAS).
    for (int i = 0; i < 2; ++i)
    {
        const renderer::FrameResult frame = h.Frame();
        EXPECT(Valid(frame) && HasHybridPasses(frame));
        EXPECT(HasPass(frame.graphText, "Grass.Blades"));
        EXPECT(PassReads(frame.graphText, "PathTracer.HybridSurfaces", "Grass.Surfaces"));
        EXPECT(PassReads(frame.graphText, "PathTracer.HybridSunRays", "Raster.Visibility as"));
        EXPECT(PassReads(frame.graphText, "PathTracer.HybridSunRays", "PathTracer.HybridDepth"));
        h.camera.position.x += 3.0f; // the grass's maps scroll
    }

    // In a frame of its own too.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "25"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(!HasPass(frame.graphText, "PathTracer.Trace"));
    EXPECT(PassReads(frame.graphText, "PathTracer.HybridSunRays", "Raster.Visibility as"));

    // Without the contact shadows the rays read neither.
    EXPECT(h.runner->SetParameter("pathtracer.debugView", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.hybridGrassShadows", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(!PassReads(frame.graphText, "PathTracer.HybridSunRays", "Raster.Visibility as"));
    EXPECT(!PassReads(frame.graphText, "PathTracer.HybridSunRays", "PathTracer.HybridDepth"));
}

// The grass's raster light: its sun comes through shadow maps and, in a frame of the hybrid's own with its GI, its
// indirect light from the world radiance cache.
TEST(Hybrid_GrassRasterLightHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    UseScene(h, Meadow());
    const char* sunMaps[] = {"VirtualShadow.Mark", "VirtualShadow.Render"};
    const auto maps = [](const renderer::FrameResult& frame, const auto& passes)
    { return std::ranges::all_of(passes, [&](const char* pass) { return HasPass(frame.graphText, pass); }); };

    // Under the kernel's frame the hybrid has the sun alone.
    renderer::FrameResult frame = h.Frame();
    EXPECT(Valid(frame) && HasHybridPasses(frame));
    EXPECT(maps(frame, sunMaps) && !HasPass(frame.graphText, "Grass.Indirect"));
    EXPECT(PassReads(frame.graphText, "VirtualShadow.Mark", "Grass.Surfaces"));
    EXPECT(PassReads(frame.graphText, "VirtualShadow.Light", "Grass.Light"));

    // The whole hybrid frame: the indirect light too, from the cache's cells, whose own rays run after the grass asked
    // for them and before it looks them up (a cell new this frame shows no stand-in), and all of it before the
    // reflections read the first surfaces' light.
    EXPECT(h.runner->SetParameter("pathtracer.hybrid", "1"));
    for (int i = 0; i < 3; ++i)
    {
        frame = h.Frame();
        EXPECT(Valid(frame) && HasHybridPasses(frame) && !HasPass(frame.graphText, "PathTracer.Trace"));
        EXPECT(maps(frame, sunMaps));
        EXPECT(PassBefore(frame.graphText, "Grass.Blades", "VirtualShadow.Mark"));
        EXPECT(PassReads(frame.graphText, "Grass.Indirect", "Grass.Light"));
        EXPECT(PassReads(frame.graphText, "Grass.Indirect", "Grass.Sky"));
        EXPECT(PassBefore(frame.graphText, "PathTracer.HybridDirectLight", "Grass.Indirect"));
        EXPECT(PassBefore(frame.graphText, "Grass.Indirect", "PathTracer.Indirect.Reflect"));
        const char* order[] = {"PathTracer.Indirect.Gi",          "Grass.Ask",      "PathTracer.Indirect.AskedTrace",
                               "PathTracer.Indirect.AskedUpdate", "Grass.Indirect", "PathTracer.Indirect.CacheUpdate"};
        for (size_t k = 0; k + 1 < std::size(order); ++k)
        {
            EXPECT(PassBefore(frame.graphText, order[k], order[k + 1]));
        }
        EXPECT(PassReads(frame.graphText, "VirtualShadow.Light", "Grass.Light"));
        h.camera.position.x += 3.0f;
    }

    // With the other surfaces' sun traced the grass keeps maps, for its pixels alone.
    EXPECT(h.runner->SetParameter("pathtracer.rasterShadows", "0"));
    frame = h.Frame();
    EXPECT(Valid(frame) && maps(frame, sunMaps) && !HasPass(frame.graphText, "VirtualShadow.Light"));
    EXPECT(PassReads(frame.graphText, "PathTracer.HybridSunRays", "Grass.Light"));

    // The debug views show the rays' light, and so does the frame with the switch off.
    const char* own[] = {"Grass.Light", "Grass.Sky", "Grass.Indirect", "VirtualShadow.Mark"};
    for (const auto& [name, value] : {std::pair("pathtracer.debugView", "25"), std::pair("pathtracer.debugView", "0"),
                                      std::pair("pathtracer.grassRasterLight", "0")})
    {
        EXPECT(h.runner->SetParameter(name, value));
        frame = h.Frame();
        EXPECT(Valid(frame) && HasHybridPasses(frame) && HasPass(frame.graphText, "Grass.Surfaces"));
        const bool lit = value[0] == '0' && std::string_view(name) == "pathtracer.debugView";
        for (const char* pass : own)
        {
            EXPECT(HasPass(frame.graphText, pass) == lit);
        }
        // The other surfaces' maps leave the grass to the rays then.
        EXPECT(h.runner->SetParameter("pathtracer.rasterShadows", "1"));
        frame = h.Frame();
        EXPECT(Valid(frame) && HasPass(frame.graphText, "VirtualShadow.Light"));
        EXPECT(PassReads(frame.graphText, "VirtualShadow.Light", "Grass.Surfaces"));
        EXPECT(PassReads(frame.graphText, "VirtualShadow.Light", "Grass.Light") == lit);
        EXPECT(h.runner->SetParameter("pathtracer.rasterShadows", "0"));
    }
}

// What moves (a character, a ball) casts into the hybrid frame's maps: its pages are drawn again while it does, and no
// frame leaves the maps as they were.
TEST(Hybrid_GrassTakesTheShadowsOfWhatMovesHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    renderer::SceneDesc desc = Meadow();
    desc.meshes.push_back(renderer::MakeBox("Walker", {0.3f, 0.9f, 0.3f}));
    desc.materials.push_back({.name = "Walker"});
    desc.instances.push_back({.name = "Walker", .mesh = 1, .material = 1});
    renderer::SetTransform(desc.instances.back(), {0.0f, 0.9f, -4.0f});
    desc.firstMover = 1;
    desc.moverCount = 1;
    UseScene(h, std::move(desc));
    EXPECT(h.runner->SetParameter("pathtracer.hybrid", "1"));
    for (int i = 0; i < 12; ++i)
    {
        renderer::Instance at;
        renderer::SetTransform(at, {0.1f * float(i), 0.9f, -4.0f});
        h.scene->SetMoverTransform(1, at.transform);
        const renderer::FrameResult frame = h.Frame();
        EXPECT(Valid(frame) && HasPass(frame.graphText, "VirtualShadow.Render"));
        EXPECT(HasPass(frame.graphText, "VirtualShadow.Moving")); // (the first keeps where it stands)
        EXPECT(PassBefore(frame.graphText, "VirtualShadow.Moving", "VirtualShadow.Update"));
    }
    // It stands: nothing looks for what moved, and once the pages are drawn a still camera's frames add no passes.
    renderer::FrameResult still = h.Frame();
    for (int i = 0; i < 32 && HasPass(still.graphText, "VirtualShadow.Mark"); ++i)
    {
        EXPECT(Valid(still) && !HasPass(still.graphText, "VirtualShadow.Moving"));
        still = h.Frame();
    }
    EXPECT(Valid(still) && !HasPass(still.graphText, "VirtualShadow.Mark"));
    // It goes on, after frames that saw it stand.
    h.scene->SetMoverTransform(1, renderer::Instance{}.transform);
    still = h.Frame();
    EXPECT(Valid(still) && HasPass(still.graphText, "VirtualShadow.Moving"));
    EXPECT(HasPass(still.graphText, "VirtualShadow.Render"));
}

// Leaves the wind blows cast into no map, nor do balls nobody has thrown: the maps rest under a still camera.
// A thrown ball wakes them.
TEST(Hybrid_GrassShadowsRestWhileOnlyLeavesMoveHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    renderer::SceneDesc desc = Meadow();
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.5f, -4.0f}, 0.8f, 50, 3);
    renderer::AddBalls(desc, 2);
    desc.dynamics.wind.speed = 5.0f;
    UseScene(h, std::move(desc));
    EXPECT(h.runner->SetParameter("pathtracer.hybrid", "1"));
    const auto render = [&]
    {
        h.scene->Update();
        const renderer::FrameResult frame = h.Frame();
        EXPECT(Valid(frame));
        return frame;
    };
    renderer::FrameResult frame = render();
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Mark"));
    for (int i = 0; i < 32 && HasPass(frame.graphText, "VirtualShadow.Mark"); ++i)
    {
        frame = render();
    }
    EXPECT(!HasPass(frame.graphText, "VirtualShadow.Mark"));
    EXPECT(h.scene->Throw({0.0f, 1.0f, -2.0f}, {0.0f, 1.0f, -3.0f}, 0.11f));
    frame = render();
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Moving"));
}

// The staleness test (HybridDepartureVariance, HybridIsStale): a history is stale when the 3 x 3 rays around a pixel
// depart from their histories by more than 3 deviations, and never for one pixel's flip alone, whatever the rays.
TEST(Hybrid_StalenessNeedsMoreThanOnePixelsFlip)
{
    using pt::gpu::HybridDepartureVariance;
    using pt::gpu::HybridIsStale;
    // A settled window: 9 pixels whose 32-frame histories saw the sun every frame. The rays of one pixel all stopped
    // are not enough (with 4 rays the tolerance used to shrink to a third of a pixel's visibility); two pixels' are.
    const float sunlit = (32.0f + 0.5f) / 33.0f; // the shaders' estimate from 32 frames that all saw it
    for (u32 rays : {1u, 4u, 16u})
    {
        const float variance = 9.0f * HybridDepartureVariance(sunlit, 0.0f, 32.0f, rays);
        EXPECT(!HybridIsStale(-1.0f, variance));
        EXPECT(HybridIsStale(-2.0f, variance));
    }

    // Half lit: 4 rays narrow the rays' spread to a quarter of one ray's, so a departure of 3 pixels' visibility over
    // the window (2 of its deviations under a binary visibility) shows a change. Where the visibility itself flipped
    // between 0 and 1 over the history's frames (the grass's contact march decides a pixel's rays at once) its spread
    // stays a binary one, and the same departure does not.
    const float half = (0.5f * 32.0f + 0.5f) / 33.0f;
    const float binomial4 = 0.25f / 4.0f; // the spread of 4 independent rays' mean
    EXPECT(HybridIsStale(3.0f, 9.0f * HybridDepartureVariance(half, binomial4, 32.0f, 4u)));
    EXPECT(!HybridIsStale(3.0f, 9.0f * HybridDepartureVariance(half, 0.25f, 32.0f, 4u)));
    EXPECT(!HybridIsStale(3.0f, 9.0f * HybridDepartureVariance(half, 0.25f, 32.0f, 1u)));

    // A short history is a rough estimate: its departures count less.
    EXPECT(HybridDepartureVariance(half, 0.0f, 1.0f, 4u) > HybridDepartureVariance(half, 0.0f, 32.0f, 4u));
}

// A pixel at rest holds the mean over its footprint (HybridShadowTemporal), and its rays count by their samples' sun
// light (HybridRayWeight): the visibility times each sample's light is then on average the mean of their products.
// Here half the samples hit a sunlit blade (light 4, visible) and half the ground in its shade (light 1, not), at
// random: the plain mean of the rays (about 0.5) multiplied the blades' light by the ground's visibility too, and
// gave 64% of the light.
TEST(Hybrid_RaysCountByTheirSunLight)
{
    using pt::gpu::HybridRayWeight;
    const float light[2] = {4.0f, 1.0f};
    const float visible[2] = {1.0f, 0.0f};
    const float history = 32.0f;
    float frames = 0.0f;
    float sunMean = 0.0f;
    float weighed = 0.0f;
    float plain = 0.0f;
    double truth = 0.0;
    double withWeights = 0.0;
    double withoutWeights = 0.0;
    u32 random = 12345u;
    for (u32 i = 0; i < 20000u; ++i)
    {
        random = random * 1664525u + 1013904223u;
        const u32 k = random >> 31;
        frames = std::min(frames + 1.0f, history);
        sunMean += (light[k] - sunMean) / frames;
        weighed += (visible[k] - weighed) * HybridRayWeight(light[k], sunMean, frames);
        plain += (visible[k] - plain) / frames;
        if (i >= 1000u) // settled
        {
            truth += light[k] * visible[k];
            withWeights += light[k] * weighed;
            withoutWeights += light[k] * plain;
        }
    }
    EXPECT(std::abs(withWeights / truth - 1.0) < 0.03);
    EXPECT(withoutWeights / truth < 0.7);
    // A history of one ray is that ray, and samples of the same light count alike.
    EXPECT(HybridRayWeight(3.0f, 3.0f, 1.0f) == 1.0f);
    EXPECT(std::abs(HybridRayWeight(2.0f, 2.0f, 32.0f) - 1.0f / 32.0f) < 1e-7f);
}

// The staleness test over a still footprint of two surfaces (HybridShadowTemporal at rest): the 9 rays around a pixel,
// each of either surface, against settled light-weighted histories. Counted by their share of the light, they depart
// from them by nothing on average and rarely call them stale; plain, they depart by the light's covariance with the
// visibility and called a quarter of the frames stale (each a clamp towards one surface's rays).
TEST(Hybrid_StalenessCountsRaysByTheirLight)
{
    using pt::gpu::HybridDepartureVariance;
    using pt::gpu::HybridIsStale;
    using pt::gpu::HybridLightShare;
    const float light[2] = {4.0f, 1.0f};
    const float visible[2] = {1.0f, 0.0f};
    const float sunMean = 0.5f * (light[0] + light[1]);
    const float history = (light[0] * visible[0] + light[1] * visible[1]) / (light[0] + light[1]);
    const float frames = 32.0f;
    const float likely = (history * frames + 0.5f) / (frames + 1.0f);
    const float spread = history - history * history; // binary rays: the second moment is the mean
    const float variance = HybridDepartureVariance(likely, spread, frames, 1u);
    u32 random = 777u;
    u32 staleWeighed = 0u;
    u32 stalePlain = 0u;
    double departureWeighed = 0.0;
    double departurePlain = 0.0;
    const u32 trials = 20000u;
    for (u32 i = 0; i < trials; ++i)
    {
        float weighed = 0.0f;
        float weighedVariance = 0.0f;
        float plain = 0.0f;
        for (u32 j = 0; j < 9u; ++j)
        {
            random = random * 1664525u + 1013904223u;
            const u32 k = random >> 31;
            const float share = HybridLightShare(light[k], sunMean);
            weighed += share * visible[k] - history;
            weighedVariance += std::max(share * share, 1.0f) * variance;
            plain += visible[k] - history;
        }
        staleWeighed += HybridIsStale(weighed, weighedVariance) ? 1u : 0u;
        stalePlain += HybridIsStale(plain, 9.0f * variance) ? 1u : 0u;
        departureWeighed += weighed;
        departurePlain += plain;
    }
    EXPECT(std::abs(departureWeighed / trials) < 0.1);
    EXPECT(departurePlain / trials < -2.0);
    EXPECT(staleWeighed < trials / 25u);
    EXPECT(stalePlain > trials / 6u);
    EXPECT(HybridLightShare(2.0f, 0.0f) == 1.0f); // no light known: a plain ray
}

// A stale history at rest is clamped within its own rays' spread too: nine rays of one frame that all landed on the
// ground between the blades (mean 0, no spread) leave a footprint's history of sunlit blades and shaded ground where
// it was, while a history whose rays agreed (lit) still takes the new rays (a shadow came) at once. It starts again
// only where the clamp moved it or the rays departed far.
TEST(Hybrid_RestingClampKeepsTheFootprint)
{
    using pt::gpu::HybridClampDeviation;
    using pt::gpu::HybridRestarts;
    const float sigma = 1.5f; // HybridDirect's clamp, in deviations
    const float raysMean = 0.0f;
    const float raysDeviation = 0.0f;
    auto clampTo = [&](float history, float width)
    { return std::clamp(history, raysMean - sigma * width, raysMean + sigma * width); };
    // Light 4 : 1, the blades a third and a half of the footprint: binary rays, so the moment is the mean.
    for (const float footprint : {0.63f, 0.8f})
    {
        const float spread = footprint - footprint * footprint;
        EXPECT(clampTo(footprint, HybridClampDeviation(raysDeviation, spread, true)) == footprint);
        EXPECT(clampTo(footprint, HybridClampDeviation(raysDeviation, spread, false)) == 0.0f); // moving: one surface's
    }
    EXPECT(clampTo(1.0f, HybridClampDeviation(raysDeviation, 0.0f, true)) == 0.0f);
    EXPECT(HybridClampDeviation(0.3f, 0.01f, true) == 0.3f); // the rays' spread where it is the larger
    const float variance = 1.5f; // nine rays' (HybridDepartureVariance), the test's threshold 3 sqrt(1.75) = 3.97
    EXPECT(HybridRestarts(0.0f, -5.0f, variance, false)); // moving: a stale history always starts again
    EXPECT(!HybridRestarts(0.0f, -5.0f, variance, true)); // at rest: not on rays that agreed by chance
    EXPECT(HybridRestarts(0.3f, -5.0f, variance, true));  // the clamp moved it: what casts the shadow moved
    EXPECT(HybridRestarts(0.0f, -8.5f, variance, true));  // the rays departed twice as far as the test asks
}

// The history's half floats (HybridRoundToHalf): a value goes to one of the two halves around it, with the
// probabilities that make their mean the value, and a half stays as it is. Stored every frame, a 32-frame history of
// rays that reach the sun 995 times in 1000 settled 0.6% below them rounded to the nearest half (its steps
// towards a ray of 1 were lost once it came within 2^-12 * 32 of 1); rounded at random it keeps their mean.
TEST(Hybrid_HistoryKeepsItsMeanInHalfFloats)
{
    using pt::gpu::HybridRoundToHalf;
    auto half = [](float x) { return renderer::HalfToFloat(renderer::FloatToHalf(x)); };
    for (const float x : {0.0f, 1.0f, 0.5f, 2047.0f / 2048.0f, 0.25f, 0x1p-14f, 0x1p-24f, 3.0f})
    {
        EXPECT(HybridRoundToHalf(x, 0.0f) == x && HybridRoundToHalf(x, 0.999f) == x);
    }
    EXPECT(HybridRoundToHalf(0.9997f, 0.2f) == 1.0f); // between 2047 / 2048 and 1, 0.39 of the way
    EXPECT(HybridRoundToHalf(0.9997f, 0.6f) == 2047.0f / 2048.0f);
    for (const float x : {0.9997f, 0.3f, 0.0123f, 1.7f, 7e-5f})
    {
        double sum = 0.0;
        bool halves = true;
        for (u32 k = 0; k < 1024u; ++k)
        {
            const float rounded = HybridRoundToHalf(x, (float(k) + 0.5f) / 1024.0f);
            halves = halves && half(rounded) == rounded;
            sum += rounded;
        }
        EXPECT(halves);
        EXPECT(std::abs(sum / 1024.0 - x) < 1e-6 * x);
    }
    u32 random = 4242u;
    auto next = [&]
    {
        random = random * 1664525u + 1013904223u;
        return float(random >> 8) / 16777216.0f;
    };
    float nearest = 1.0f;
    float atRandom = 1.0f;
    double rays = 0.0;
    double nearestSum = 0.0;
    double randomSum = 0.0;
    const u32 steps = 400000u;
    for (u32 i = 0; i < steps; ++i)
    {
        const float ray = next() < 0.995f ? 1.0f : 0.0f;
        nearest = half(nearest + (ray - nearest) / 32.0f);
        atRandom = HybridRoundToHalf(atRandom + (ray - atRandom) / 32.0f, next());
        rays += ray;
        nearestSum += nearest;
        randomSum += atRandom;
    }
    EXPECT(nearestSum / rays < 0.997); // 0.6% below
    EXPECT(std::abs(randomSum / rays - 1.0) < 0.001);
}

// A pixel at rest over two surfaces at view depths 10 and 18 (a canopy before a farther one), its samples on either at
// random, binary rays that see the sun 3 and 9 times in 10 there, light alike: its history goes on where the depth test
// holds and starts again from the ray where it fails. Measured against the frame's sample's depth alone, a far sample
// went on with a near one's history while a near one after a far one started again, so the far samples showed some of
// the near ones' visibility and the pixel settled darker than its rays; tested both ways (HybridSameFootprint) the
// history is the footprint's mean.
TEST(Hybrid_FootprintDepthTestKeepsTheMean)
{
    using pt::gpu::HybridSameFootprint;
    for (const float far : {11.0f, 15.0f, 19.9f, 20.1f, 40.0f})
    {
        EXPECT(HybridSameFootprint(10.0f, far) == HybridSameFootprint(far, 10.0f));
    }
    EXPECT(HybridSameFootprint(10.0f, 19.9f) && !HybridSameFootprint(10.0f, 20.1f));
    const float depths[2] = {10.0f, 18.0f};
    const float visible[2] = {0.3f, 0.9f};
    auto settle = [&](auto same)
    {
        u32 random = 99u;
        auto next = [&]
        {
            random = random * 1664525u + 1013904223u;
            return float(random >> 8) / 16777216.0f;
        };
        float history = 0.0f;
        float frames = 0.0f;
        float last = 0.0f;
        double shown = 0.0;
        double rays = 0.0;
        for (u32 i = 0; i < 200000u; ++i)
        {
            const u32 k = next() < 0.5f ? 0u : 1u;
            const float ray = next() < visible[k] ? 1.0f : 0.0f;
            frames = frames > 0.0f && same(last, depths[k]) ? std::min(frames + 1.0f, 32.0f) : 1.0f;
            history += (ray - history) / frames;
            last = depths[k];
            shown += history;
            rays += ray;
        }
        return shown / rays;
    };
    const double bothWays = settle([](float previous, float now) { return HybridSameFootprint(previous, now); });
    const double oneWay = settle([](float previous, float now) { return std::abs(previous - now) <= 0.5f * now; });
    EXPECT(std::abs(bothWays - 1.0) < 0.01);
    EXPECT(oneWay < 0.95);
}
