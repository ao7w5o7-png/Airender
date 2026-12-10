// The path tracer's rasterized first surface (pathtracer.raster, docs/architecture.md §8.23) on the Null
// backend: its passes, their validation and the sun's shadow maps' cache. The clustered meshes' two passes
// are tested with the clusters (ClusterTests.cpp).

#include "TestHelpers.h"

#include "air/renderer/Dynamics.h"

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

} // namespace

TEST(Raster_MeshesDrawWithTheSunsShadowMapsHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, BuiltinScene("sunset"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.virtualShadows", "0")); // the cascades (VirtualShadowTests.cpp: pages)
    // By vertex pulling, culled on the CPU (Raster_MeshInstancesDrawAsMeshletsHeadless: with mesh shaders).
    EXPECT(h.runner->SetParameter("pathtracer.rasterMeshlets", "0"));

    renderer::FrameResult frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "PathTracer.Visibility"));
    EXPECT(HasPass(frame.graphText, "PathTracer.SunShadows"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityInstances'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.SunShadowsInstances'"));
    // Without clusters there is nothing to cull on the GPU, nor a second pass.
    EXPECT(!HasPass(frame.graphText, "PathTracer.RasterCull"));
    EXPECT(!HasPass(frame.graphText, "PathTracer.VisibilityLate"));

    // The maps are kept while what they show stays; a camera that moves renders them again.
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "PathTracer.Visibility"));
    EXPECT(!HasPass(frame.graphText, "PathTracer.SunShadows"));
    h.camera.position.x += 0.5f;
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "PathTracer.SunShadows"));

    // Whether the edges are traced is part of the maps' data (their cascades' scale): switching it is a
    // change the cache sees.
    EXPECT(h.runner->SetParameter("pathtracer.shadowEdges", "0"));
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "PathTracer.SunShadows"));
    EXPECT(h.runner->SetParameter("pathtracer.shadowEdges", "1"));

    // Traced sun shadows: no maps.
    EXPECT(h.runner->SetParameter("pathtracer.rasterShadows", "0"));
    h.camera.position.x -= 0.5f;
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "PathTracer.Visibility"));
    EXPECT(!HasPass(frame.graphText, "PathTracer.SunShadows"));

    // Accumulating renders the same passes (the frame's jitter moves the visibility's pixels).
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.rasterShadows", "1"));
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "PathTracer.Visibility"));
    EXPECT(HasPass(frame.graphText, "PathTracer.SunShadows"));

    // Off: the first surface is traced again.
    EXPECT(h.runner->SetParameter("pathtracer.raster", "0"));
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(!HasPass(frame.graphText, "PathTracer.Visibility"));
}

// With mesh shaders the mesh instances are meshlets (RasterMeshlets.h), culled on the GPU like the clusters (their
// frustum, then the depth pyramid's two passes) into lists of their own, which a mesh shader draws: the opaque ones,
// then those of cutout materials with the alpha test. A hidden instance (a ball not thrown) is culled; the cascades
// still draw the instances culled on the CPU.
TEST(Raster_MeshInstancesDrawAsMeshletsHeadless)
{
    Headless h({"pathtracer", "tonemap"});
    h.device->WaitIdle();
    renderer::SceneDesc desc = BuiltinScene("textured");
    for (renderer::Material& m : desc.materials)
    {
        if (m.textures != renderer::kNoTextures) // the first textured material a cutout, the others opaque
        {
            m.alphaCutoff = 0.5f;
            break;
        }
    }
    renderer::AddBalls(desc, 2);
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.virtualShadows", "0"));

    renderer::FrameResult frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "PathTracer.RasterCull"));
    EXPECT(HasPass(frame.graphText, "PathTracer.VisibilityLate"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityMeshlets'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityMeshletsCutout'"));
    EXPECT(!ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityInstances'"));
    // The cutouts in their own half of the list, their own groups launched from their own arguments.
    const std::string opaqueDraw = DispatchMeshAfter(frame.commands, "PathTracer.VisibilityMeshlets");
    const std::string cutoutDraw = DispatchMeshAfter(frame.commands, "PathTracer.VisibilityMeshletsCutout");
    EXPECT(!opaqueDraw.empty() && !cutoutDraw.empty() && opaqueDraw != cutoutDraw);
    EXPECT(!ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityClusters'"));
    EXPECT(!ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityHalves'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.SunShadowsInstances'"));
    frame = h.Frame(); // the early pass culls by the last frame's pyramid
    EXPECT(frame.validationErrors.empty());
    EXPECT(h.runner->SetParameter("pathtracer.virtualShadows", "1"));
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(h.runner->SetParameter("pathtracer.rasterOcclusion", "0")); // one pass, the frustum only
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityMeshlets'"));
    EXPECT(!HasPass(frame.graphText, "PathTracer.VisibilityLate"));

    // Off: by vertex pulling again.
    EXPECT(h.runner->SetParameter("pathtracer.rasterMeshlets", "0"));
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityInstances'"));
    EXPECT(!ContainsLine(frame.commands, "SetPipeline pipeline 'PathTracer.VisibilityMeshlets'"));
}
