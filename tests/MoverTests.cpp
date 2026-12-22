#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Ocean.h"

#include <limits>

namespace
{
using namespace air;

renderer::SceneDesc Movers()
{
    renderer::SceneDesc scene;
    scene.name = "movers";
    scene.materials.push_back({.name = "Paint"});
    scene.meshes.push_back(renderer::MakeBox("Part", {0.3f, 0.5f, 1.0f}));
    scene.instances.resize(4); // Static instances either side of the pair.
    scene.firstMover = 1;
    scene.moverCount = 2;
    return scene;
}
} // namespace

TEST(Mover_RejectsInvalidRangesPosesAndMaterials)
{
    renderer::SceneDesc desc = Movers();
    EXPECT(renderer::Validate(desc).empty());
    desc.firstMover = ~0u;
    EXPECT(!renderer::Validate(desc).empty());
    desc.firstMover = 1;
    desc.instances[1].transform[1][1] = 0.0f;
    EXPECT(!renderer::Validate(desc).empty());
    desc.instances[1].transform[1][1] = 1.0f;
    desc.materials.front().emissionNits = 5.0f;
    EXPECT(!renderer::Validate(desc).empty());
    desc.materials.front().emissionNits = 0.0f;
    renderer::AddBalls(desc, 2);
    EXPECT(renderer::Validate(desc).empty());
    desc.firstMover = desc.dynamics.firstBall - 1;
    EXPECT(!renderer::Validate(desc).empty());
}

// Two updates before a frame must submit one batch. Only motion changes (no BLAS or scene history reset),
// and one last pose upload clears the previous frame's velocity when motion stops.
TEST(Mover_BatchesRefitsAndSettlesOnNull)
{
    airtest::Headless h({"pathtracer"});
    h.scene = std::make_unique<renderer::Scene>(*h.device, Movers());
    const renderer::GpuScene& gpu = h.scene->Get();
    const u64 version = gpu.version;
    const u64 motion = gpu.motionVersion;
    EXPECT(gpu.movers && h.Frame().validationErrors.empty());
    renderer::Instance pose;
    EXPECT(!h.scene->SetMoverTransform(0, pose.transform));
    EXPECT(!h.scene->SetMoverTransform(3, pose.transform));
    pose.transform[1][1] = 0.0f;
    EXPECT(!h.scene->SetMoverTransform(1, pose.transform));
    pose.transform[1][1] = 1.0f;
    pose.transform[2][3] = std::numeric_limits<float>::infinity();
    EXPECT(!h.scene->SetMoverTransform(1, pose.transform));
    EXPECT(airtest::TlasBuilds(h.Frame().commands).empty());
    for (int i = 0; i < 3; ++i)
    {
        renderer::SetTransform(pose, {float(i + 1), 2.0f, 3.0f}, 0.4f);
        EXPECT(h.scene->SetMoverTransform(1, pose.transform));
        pose.transform[0][3] += 0.5f;
        EXPECT(h.scene->SetMoverTransform(1, pose.transform));
        EXPECT(h.scene->SetMoverTransform(2, pose.transform));
        const auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(frame.graphText.find("Dynamics.Bodies") == std::string::npos);
        EXPECT(airtest::TlasBuilds(frame.commands) == (i == 0 ? "B" : "R"));
        EXPECT(airtest::CountLines(frame.commands, "CopyBuffer buf 'movers.Instances'") == 1);
        EXPECT(h.scene->Desc().instances[1].transform[0][3] == pose.transform[0][3]);
    }
    EXPECT(h.scene->SetMoverTransform(1, pose.transform));
    const auto settle = h.Frame();
    EXPECT(settle.validationErrors.empty());
    EXPECT(settle.graphText.find("Upload movers.Instances") != std::string::npos);
    const auto still = h.Frame();
    EXPECT(still.validationErrors.empty());
    EXPECT(still.graphText.find("Upload movers.Instances") == std::string::npos);
    EXPECT(airtest::TlasBuilds(still.commands).empty());
    EXPECT(gpu.version == version && gpu.motionVersion == motion + 3);
}

// The TLAS owner changes with streamed geometry. Both paths must see the CPU poses and the surface in the
// same build, even if the origin changes between setting a pose and recording the frame.
TEST(Mover_OceanAndOriginOnNull)
{
    for (const bool clustered : {false, true})
    {
        airtest::Headless h({"pathtracer"});
        renderer::SceneDesc desc = Movers();
        renderer::OceanDesc sea;
        sea.cascades.resolution = 32;
        renderer::AddSea(desc, sea);
        desc.firstMoverWake = true;
        desc.origin = {3000.0, 0.0, -2500.0};
        if (clustered)
        {
            desc.clusterGeometry = renderer::BuildClusterGeometry(
                1,
                [](u32, std::vector<renderer::ClusterMeshPart>& parts)
                {
                    static constexpr renderer::float3 kPositions[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
                    static constexpr u32 kIndices[] = {0, 1, 2};
                    parts.push_back({.positions = kPositions, .indices = kIndices});
                    return std::string("Triangle");
                });
            desc.clusterInstances.push_back({.name = "Triangle"});
        }
        h.scene = std::make_unique<renderer::Scene>(
            *h.device, std::move(desc), renderer::ClusterSettings{.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
        h.camera = h.scene->Desc().camera;
        for (const double reach : {1024.0, 0.0, 1024.0})
        {
            h.scene->SetOriginReach(reach);
            renderer::Instance pose;
            pose.transform[0][3] = reach > 0.0 ? 2.0f : 3.0f;
            pose.transform[2][3] = reach > 0.0 ? 0.1f : 0.2f;
            h.scene->SetTimeStep(1.0f / 60.0f);
            EXPECT(h.scene->SetMoverTransform(1, pose.transform));
            EXPECT(h.scene->SetMoverTransform(2, pose.transform));
            EXPECT(h.scene->FollowCamera(h.camera));
            const auto frame = h.Frame();
            EXPECT(frame.validationErrors.empty());
            EXPECT(frame.graphText.find(clustered ? "Clusters.BuildTlas" : "Dynamics.BuildTlas") != std::string::npos);
            EXPECT(frame.graphText.find("Upload movers.Instances") != std::string::npos);
            EXPECT(h.scene->Desc().instances[2].transform[0][3] == pose.transform[0][3]);
        }
    }
}
