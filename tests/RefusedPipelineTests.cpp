// What the GPU acts on by itself (TLAS instances, a BLAS's vertices, the arguments of indirect dispatches) never comes
// from a pipeline that the driver refused: the frame leaves out the pass and what follows from it, and says nothing
// against the rest.

#include "RefusedPipelines.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/ShaderLoader.h"

#include <atomic>
#include <string>
#include <vector>

using namespace air;
using namespace airtest;
using namespace airtest::refused;

namespace
{

renderer::SceneDesc SunlitBox()
{
    renderer::SceneDesc desc = BuiltinScene("cornell_box");
    desc.sky.physical = true;
    desc.sky.sunElevation = 40.0f;
    return desc;
}

// A box with a clustered plate in it.
renderer::SceneDesc ClusteredBox()
{
    constexpr u32 kQuads = 24;
    std::vector<hlsl::float3> positions;
    std::vector<u32> indices;
    for (u32 z = 0; z <= kQuads; ++z)
    {
        for (u32 x = 0; x <= kQuads; ++x)
        {
            positions.push_back(
                {float(x) / kQuads - 0.5f, 0.01f * float((x * 7 + z * 3) % 5), float(z) / kQuads - 0.5f});
        }
    }
    for (u32 z = 0; z < kQuads; ++z)
    {
        for (u32 x = 0; x < kQuads; ++x)
        {
            const u32 a = z * (kQuads + 1) + x;
            const u32 b = a + kQuads + 1;
            indices.insert(indices.end(), {a, b, a + 1, a + 1, b, b + 1});
        }
    }
    renderer::SceneDesc desc = SunlitBox();
    desc.clusterGeometry =
        renderer::BuildClusterGeometry(1,
                                       [&](u32, std::vector<renderer::ClusterMeshPart>& parts)
                                       {
                                           parts.push_back({.positions = positions, .indices = indices, .material = 0});
                                           return std::string("Plate");
                                       });
    renderer::ClusterInstance instance{.name = "Plate", .mesh = 0, .materialBase = 0};
    instance.transform[1][3] = 1.0f;
    desc.clusterInstances.push_back(instance);
    return desc;
}

renderer::SceneDesc LeafyBox()
{
    renderer::SceneDesc desc = SunlitBox();
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.5f, 0.2f}, 0.5f, 20, 1);
    return desc;
}

// Sprites that meet the scene and cast shadows, others that do not, and smoke.
renderer::Particles SparksAndSmoke()
{
    renderer::ParticleGas gas;
    gas.size = {2.0f, 2.0f, 2.0f};
    gas.resolution = 16;
    renderer::ParticleEmitter flying;
    flying.position = {0.0f, 1.5f, 0.0f};
    flying.rate = 600.0f;
    renderer::ParticleEmitter colliding = flying;
    colliding.collide = true;
    colliding.shadow = 1.0f;
    return {.emitters = {flying, colliding,
                         renderer::MakeGasSource(gas, 0, {0.0f, 0.5f, 0.0f}, 0.3f, 2.0f, 1.0f, {0.0f, 1.0f, 0.0f})},
            .gases = {gas}};
}

renderer::SceneDesc SparksOverThePlate()
{
    renderer::SceneDesc desc = ClusteredBox();
    desc.particles = SparksAndSmoke();
    return desc;
}

renderer::SceneDesc SmallSea()
{
    renderer::SceneDesc desc = BuiltinScene("ocean");
    desc.sea.cascades.resolution = 32;
    return desc;
}

renderer::SceneDesc Meadow()
{
    renderer::SceneDesc desc;
    desc.meshes.push_back(renderer::MakeQuad("Ground", {-60.0f, 0.0f, 60.0f}, {60.0f, 0.0f, 60.0f},
                                             {60.0f, 0.0f, -60.0f}, {-60.0f, 0.0f, -60.0f}, {0.0f, 1.0f, 0.0f}));
    desc.materials.push_back({.name = "Ground", .baseColor = {0.1f, 0.15f, 0.05f}, .grass = 1.0f});
    desc.instances.push_back({.name = "Ground", .mesh = 0, .material = 0});
    desc.sky = {.physical = true, .sunElevation = 25.0f};
    desc.camera.position = {0.0f, 1.7f, 0.0f};
    return desc;
}

} // namespace

TEST(Refused_NoInstancesOfClusters)
{
    const std::vector<const char*> gone = {"ClusterOperation", "BuildTlasFromBuffer",
                                           "DispatchIndirect buf 'Clusters."};
    Check({.scene = ClusteredBox,
           .settings = kHybrid,
           .refusals = {{"Clusters.Instances", gone}, {"Clusters.Fill", gone}}});
    Check({.scene = ClusteredBox,
           .settings = kHybrid,
           .refusals = {{"Clusters.TlasOps", {"ClusterOperation", "BuildPartitionedTlas"}}},
           .partitionedTlas = true});
}

TEST(Refused_NoInstancesOfWhatMoves)
{
    Check({.scene = LeafyBox,
           .settings = kHybrid,
           .refusals = {{"Dynamics.Bodies", {"BuildTlasFromBuffer"}},
                        {"Particles.Bodies", {"BeginEvent 'Particles."}, {"BeginEvent 'Dynamics.Bodies'"}}}});
}

TEST(Refused_NoVerticesOfSurfaces)
{
    const std::vector<const char*> gone = {"ClusterOperation", "BuildTlasFromBuffer"};
    Check({.scene = [] { return BuiltinScene("terrain_patch"); },
           .settings = kHybrid,
           .refusals = {{"Terrain.Vertices", gone}}});
    Check({.scene = SmallSea, .settings = kHybrid, .refusals = {{"Ocean.Fft", gone}, {"Ocean.Vertices", gone}}});
}

TEST(Refused_NoArgumentsOfRasterPasses)
{
    const std::vector<const char*> raster = {"DispatchIndirect buf 'Raster.Args'",
                                             "DispatchMeshIndirect buf 'Raster.Args'"};
    Check({.scene = ClusteredBox, .settings = kHybrid, .refusals = {{"Raster.Args", raster}, {"Raster.Cull", raster}}});
    const std::vector<const char*> pages = {"DispatchIndirect buf 'VirtualShadow.Args'",
                                            "DispatchMeshIndirect buf 'VirtualShadow.Args'"};
    Check({.scene = SunlitBox,
           .settings = kHybrid,
           .refusals = {{"VirtualShadow.Pages", pages}, {"VirtualShadow.Mark", pages}}});
    Check({.scene = Meadow,
           .settings = kHybrid,
           .refusals = {{"Grass.Cull", {"DispatchMeshIndirect buf 'Grass.Args'"}}}});
}

TEST(Refused_NoArgumentsOfDispatches)
{
    Check({.scene = ClearWaterScene,
           .settings = kHybrid,
           .refusals = {{"Water.Camera", {"DispatchIndirect buf 'PathTracer.WaterBranches'"}}}});
    Check({.scene = SunlitBox,
           .settings = {{"raytracing.accumulate", "0"}, {"probegi.source", "1"}},
           .refusals = {{"ProbeGi.Observe.Select", {"DispatchIndirect buf 'ProbeGi.Observe.BrickArgs'"}}},
           .feature = "probegi"});
}

TEST(Refused_SpritesAreDrawnWholeOrNotAtAll)
{
    const std::vector<const char*> drawn = {"DispatchIndirect buf 'Particles.DrawCounters'",
                                            "DispatchIndirect buf 'Particles.Stages'"};
    Check({.scene = SparksOverThePlate,
           .settings = {{"raytracing.accumulate", "0"}},
           .refusals = {{"Particles.Clear", drawn, {"BeginEvent 'Particles.Update'"}},
                        {"Particles.Project", drawn},
                        {"Particles.Lists", drawn},
                        {"Particles.Sort", drawn},
                        {"Particles.Rich", drawn}},
           .feature = "particles"});
}

// What is steps of its own, over the scene as it was loaded where that is without pipelines.
TEST(Refused_ParticlesGoOnWithoutTheRest)
{
    const std::vector<const char*> particles = {"BeginEvent 'Particles."};
    const std::vector<const char*> gases = {"BeginEvent 'Gas."};
    Check({.scene = SparksOverThePlate,
           .settings = kHybrid,
           .refusals = {{"Particles.Spawn", particles, {"BuildTlasFromBuffer"}},
                        {"Particles.Update", particles, {"BuildTlasFromBuffer"}},
                        {"Particles.Collide", {}, {"BeginEvent 'Particles.Collide'"}},
                        {"Particles.Transmit", {"BeginEvent 'Particles.Deposit'"}, {"BeginEvent 'Particles.Update'"}},
                        {"Particles.Deposit", {"BeginEvent 'Particles.Transmit'"}, {"BeginEvent 'Particles.Update'"}},
                        {"Gas.Advect", gases, {"BeginEvent 'Particles.Update'"}},
                        {"Gas.Step", gases, {"BeginEvent 'Particles.Update'"}},
                        {"Gas.Feed", gases, {"BeginEvent 'Particles.Update'"}},
                        {"Clusters.Instances",
                         {"ClusterOperation", "BuildTlasFromBuffer", "DispatchIndirect buf 'Clusters."},
                         {"BeginEvent 'Particles.Collide'", "BeginEvent 'Gas.Advect'"}}}});
}

// A gas that begins full is the fog's where its first step fills it; without one its memory holds anything.
TEST(Refused_NoFogThatNoStepFilled)
{
    renderer::SceneDesc scene = SunlitBox();
    scene.particles = SparksAndSmoke();
    scene.particles.gases[0].initialDensity = 0.5f;
    for (const std::string refused : {"", "Gas.Step", "Particles.Update"})
    {
        Headless h({"raytracing"}, 64, 32, false, refused);
        h.device->WaitIdle();
        h.scene = std::make_unique<renderer::Scene>(*h.device, scene);
        EXPECT(h.Frame().validationErrors.empty());
        EXPECT(h.scene->Get().fog.empty() == !refused.empty());
    }
}

// Particles set into a running scene may call for pipelines that it did without before: here there was a gas alone.
TEST(Refused_ParticlesSetIntoARunningScene)
{
    renderer::SceneDesc scene = SunlitBox();
    scene.particles = SparksAndSmoke();
    scene.particles.emitters.clear();
    for (const std::string refused : {"", "Particles.Update"})
    {
        Headless h({"raytracing"}, 64, 32, false, refused);
        h.device->WaitIdle();
        h.scene = std::make_unique<renderer::Scene>(*h.device, scene);
        EXPECT(h.Frame().validationErrors.empty());
        h.scene->SetParticles(SparksAndSmoke());
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(ContainsLine(frame.commands, "BeginEvent 'Particles.Update'") == refused.empty());
    }
}

// Create() is the driver's word, also where Get() has asked for the pipeline before and nobody has begun with it.
TEST(Refused_CreateWaitsForWhatGetAskedFor)
{
    TaskSystem one(1);
    std::atomic<bool> done{false};
    one.Launch("Body", // the only worker: the creations' tasks come after it
               [&]
               {
                   const auto device = rhi::CreateDevice({.backend = rhi::Backend::Null, .refusedPipeline = "Refused"});
                   for (const char* name : {"Refused", "Taken"})
                   {
                       const bool taken = name == std::string_view("Taken");
                       renderer::LazyComputePipeline compute;
                       compute.Load(*device, "none", "None.cs", name, 16);
                       renderer::LazyGraphicsPipeline draw;
                       draw.Load(*device, "none", {.colorFormats = {rhi::Format::RGBA8_UNORM}, .debugName = name},
                                 "None.vs", "None.ps");
                       EXPECT(compute.Get(*device).IsValid() && draw.Get(*device).IsValid());
                       EXPECT(device->GetPendingPipelineCount() == 2 && compute.IsAvailable() && draw.IsAvailable());
                       EXPECT(compute.Create(*device) == taken && draw.Create(*device) == taken);
                       EXPECT(device->GetPendingPipelineCount() == 0);
                       EXPECT(compute.IsAvailable() == taken && draw.IsAvailable() == taken);
                       EXPECT(compute.Create(*device) == taken); // and stays so

                       renderer::LazyComputePipeline a, b;
                       a.Load(*device, "none", "None.cs", "Taken", 16);
                       b.Load(*device, "none", "None.cs", name, 16);
                       EXPECT(renderer::CreatePipelines(*device, a, b) == taken);
                       for (renderer::LazyComputePipeline* pipeline : {&compute, &a, &b})
                       {
                           pipeline->Destroy(*device);
                       }
                       draw.Destroy(*device);
                   }
                   done.store(true);
                   done.notify_all();
               });
    done.wait(false);
}
