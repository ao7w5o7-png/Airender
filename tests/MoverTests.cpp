#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Ocean.h"
#include "air/renderer/shader/SceneShared.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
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

std::shared_ptr<renderer::ClusterGeometry> Triangle()
{
    return renderer::BuildClusterGeometry(1,
                                          [](u32, std::vector<renderer::ClusterMeshPart>& parts)
                                          {
                                              static constexpr renderer::float3 kPositions[] = {
                                                  {0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
                                              static constexpr u32 kIndices[] = {0, 1, 2};
                                              parts.push_back({.positions = kPositions, .indices = kIndices});
                                              return std::string("Triangle");
                                          });
}

// A frame, and what it wrote of the movers.
struct Written
{
    renderer::FrameResult frame;
    std::string tlas;                       // airtest::TlasBuilds
    std::vector<std::pair<u32, u32>> runs;  // first instance and count of each copy
    std::vector<gpu::InstanceData> records; // of all of them
};

Written Write(airtest::Headless& h)
{
    // The frame's upload memory is one block of the Null device's, which the copies name offsets in.
    const u8* block = nullptr;
    h.scene->Update();
    Written written;
    written.frame = h.runner->RenderFrame(h.scene->Get(), h.camera,
                                          [&](renderer::FrameContext& context)
                                          {
                                              const auto memory = context.graph.AllocateUpload(16, 16);
                                              block = static_cast<const u8*>(memory.cpu) - memory.offset;
                                          });
    EXPECT(written.frame.validationErrors.empty());
    written.tlas = airtest::TlasBuilds(written.frame.commands);
    for (const std::string& line : written.frame.commands)
    {
        const size_t copy = line.find("CopyBuffer buf 'movers.Instances'+");
        const size_t source = line.find(" <- ");
        unsigned long long to = 0, from = 0, bytes = 0;
        if (copy == std::string::npos ||
            std::sscanf(line.c_str() + copy, "CopyBuffer buf 'movers.Instances'+%llu", &to) != 1 ||
            std::sscanf(line.c_str() + line.find('+', source), "+%llu (%llu bytes)", &from, &bytes) != 2)
        {
            continue;
        }
        constexpr size_t kStride = sizeof(gpu::InstanceData);
        written.runs.emplace_back(u32(to / kStride), u32(bytes / kStride));
        const size_t first = written.records.size();
        written.records.resize(first + bytes / kStride);
        std::memcpy(written.records.data() + first, block + from, bytes);
    }
    return written;
}

bool IsStill(const gpu::InstanceData& d)
{
    return SameBits(d.objectToWorld0, d.previousToWorld0) && SameBits(d.objectToWorld1, d.previousToWorld1) &&
           SameBits(d.objectToWorld2, d.previousToWorld2);
}

// Whether movers came as far as that box, in the description's coordinates.
bool Came(const renderer::Scene& scene, const renderer::float3& lo, const renderer::float3& hi)
{
    const renderer::WorldPosition origin = scene.RenderOrigin();
    const renderer::float3 min = (origin + scene.Get().moversMin).ToFloat();
    const renderer::float3 max = (origin + scene.Get().moversMax).ToFloat();
    return hlsl::length(min - lo) < 1e-3f && hlsl::length(max - hi) < 1e-3f;
}

bool IsHidden(const gpu::InstanceData& d)
{
    return (d.flags & gpu::kInstanceHidden) != 0;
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
    desc.instances[3].transform[0][0] = 0.0f; // one that never moves needs a volume as well
    EXPECT(!renderer::Validate(desc).empty());
    desc.instances[3].transform[0][0] = 1.0f;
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
    airtest::Headless h({"raytracing"});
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
    EXPECT(settle.graphText.find("Dynamics.Movers") != std::string::npos);
    const auto still = h.Frame();
    EXPECT(still.validationErrors.empty());
    EXPECT(still.graphText.find("Dynamics.Movers") == std::string::npos);
    EXPECT(airtest::TlasBuilds(still.commands).empty());
    EXPECT(gpu.version == version && gpu.motionVersion == motion + 3);
}

// Thousands of movers may wait: a frame writes those that changed, and once more those whose motion ended.
TEST(Mover_FramesWriteOnlyWhatChanged)
{
    airtest::Headless h({"raytracing"});
    renderer::SceneDesc desc = Movers();
    desc.instances.resize(3000);
    desc.moverCount = 2998;
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    Write(h); // with what loading uploads
    EXPECT(Write(h).runs.empty());
    using Runs = std::vector<std::pair<u32, u32>>;
    renderer::Instance pose;
    pose.transform[0][3] = 2.0f;
    for (const u32 instance : {5u, 6u, 9u, 2000u}) // near ones go with the one between them
    {
        EXPECT(h.scene->SetMoverTransform(instance, pose.transform));
    }
    const Written moved = Write(h);
    EXPECT((moved.runs == Runs{{5, 5}, {2000, 1}}) && moved.records.size() == 6);
    EXPECT(airtest::CountLines(moved.frame.commands, "CopyBuffer buf 'Dynamics.RegularInstances'") == 2);
    for (const u32 i : {0u, 1u, 4u, 5u})
    {
        EXPECT(moved.records[i].objectToWorld0.w == 2.0f && moved.records[i].previousToWorld0.w == 0.0f);
    }
    EXPECT(moved.records[2].objectToWorld0.w == 0.0f && IsStill(moved.records[2]));
    const Written settled = Write(h);
    EXPECT(settled.runs == moved.runs && IsStill(settled.records[0]) && IsStill(settled.records[5]));
    EXPECT(airtest::CountLines(settled.frame.commands, "CopyBuffer buf 'Dynamics.RegularInstances'") == 0);
    EXPECT(Write(h).runs.empty());
    // All of them, on several threads.
    for (u32 i = 1; i <= 2998; ++i)
    {
        pose.transform[0][3] = float(i);
        EXPECT(h.scene->SetMoverTransform(i, pose.transform));
    }
    const Written all = Write(h);
    EXPECT((all.runs == Runs{{1, 2998}}));
    for (u32 i = 0; i < 2998; ++i)
    {
        EXPECT(all.records[i].objectToWorld0.w == float(i + 1));
    }
    EXPECT(Came(*h.scene, {-0.3f, -0.5f, -1.0f}, {2998.3f, 0.5f, 1.0f}));
}

// What comes into sight, goes or jumps has no motion, and the TLAS is built anew: a refit keeps the instances it was
// built of, and boxes that stretch from one place to the other.
TEST(Mover_ComesGoesAndJumpsWithoutMotion)
{
    airtest::Headless h({"raytracing"});
    renderer::SceneDesc desc = Movers();
    desc.instances[2].hidden = true;
    desc.instances[2].transform[1][3] = 500.0f;
    EXPECT(renderer::Validate(desc).empty());
    EXPECT(renderer::HighestPoint(desc) == 0.5f); // where it waits does not count
    renderer::SceneDesc wrong = desc;
    wrong.instances[3].hidden = true;
    EXPECT(!renderer::Validate(wrong).empty());
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    const Written first = Write(h); // with what loading uploads
    EXPECT(first.tlas == "B" && first.runs.back() == std::pair(2u, 1u) && IsHidden(first.records.back()));
    Write(h);
    EXPECT(Write(h).tlas.empty());
    const auto at = [&](float x)
    {
        renderer::Instance pose;
        pose.transform[0][3] = x;
        return pose;
    };
    EXPECT(h.scene->SetMoverTransform(2, at(1.0f).transform)); // out of the dark
    const Written shown = Write(h);
    EXPECT(shown.tlas == "B" && !IsHidden(shown.records[0]) && IsStill(shown.records[0]));
    EXPECT(h.scene->SetMoverTransform(2, at(2.0f).transform));
    const Written moved = Write(h);
    EXPECT(moved.tlas == "R" && moved.records[0].previousToWorld0.w == 1.0f);
    EXPECT(h.scene->PlaceMover(2, at(9.0f).transform));
    const Written jumped = Write(h);
    EXPECT(jumped.tlas == "B" && jumped.records[0].objectToWorld0.w == 9.0f && IsStill(jumped.records[0]));
    EXPECT(h.scene->HideMover(2) && !h.scene->HideMover(3));
    const Written gone = Write(h);
    EXPECT(gone.tlas == "B" && IsHidden(gone.records[0]));
    // Gone and back between two frames, at another place.
    EXPECT(h.scene->SetMoverTransform(2, at(3.0f).transform));
    Write(h);
    EXPECT(h.scene->HideMover(2) && h.scene->SetMoverTransform(2, at(4.0f).transform));
    const Written back = Write(h);
    EXPECT(back.tlas == "B" && !IsHidden(back.records[0]) && IsStill(back.records[0]));
    // Moved to a place, then said to be there at once.
    EXPECT(h.scene->SetMoverTransform(2, at(5.0f).transform) && h.scene->PlaceMover(2, at(5.0f).transform));
    const Written placed = Write(h);
    EXPECT(placed.records[0].objectToWorld0.w == 5.0f && IsStill(placed.records[0]));
}

// The box of the places movers came to, over which the sun's pages spread their depths: not of those where they wait,
// and not after what falls out of the world. The scene's own stays as it is.
TEST(Mover_TheirBoxGoesWhereTheyCome)
{
    airtest::Headless h({"raytracing"});
    renderer::SceneDesc desc = Movers();
    desc.instances[1].hidden = desc.instances[2].hidden = true;
    desc.instances[2].transform[1][3] = 500.0f;
    renderer::SceneDesc nothing = desc; // but movers, as a game without a level begins
    nothing.instances.resize(2);
    nothing.instances[0].hidden = true;
    nothing.firstMover = 0;
    const auto came = [&](const renderer::float3& lo, const renderer::float3& hi)
    {
        EXPECT(h.Frame().validationErrors.empty());
        return Came(*h.scene, lo, hi);
    };
    const auto nowhere = [&]
    {
        EXPECT(h.Frame().validationErrors.empty());
        return h.scene->Get().moversMin.x > h.scene->Get().moversMax.x;
    };
    renderer::Instance pose;
    const auto at = [&](float x, float y) -> const float(&)[3][4]
    {
        pose.transform[0][3] = x;
        pose.transform[1][3] = y;
        return pose.transform;
    };
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    EXPECT(nowhere());
    EXPECT(h.scene->SetMoverTransform(1, at(20.0f, 3.0f)));
    EXPECT(came({19.7f, 2.5f, -1.0f}, {20.3f, 3.5f, 1.0f}));
    EXPECT(h.scene->HideMover(1) && h.scene->SetMoverTransform(2, at(5.0f, -8000.0f)));
    EXPECT(came({4.7f, -8000.5f, -1.0f}, {20.3f, 3.5f, 1.0f}));
    for (const float height : {-8200.0f, -1e6f})
    {
        EXPECT(h.scene->SetMoverTransform(2, at(5.0f, height)));
        EXPECT(came({4.7f, -8000.5f, -1.0f}, {20.3f, 3.5f, 1.0f}));
    }
    const renderer::float3 half(0.3f, 0.5f, 1.0f); // of what stands at the origin
    EXPECT(hlsl::length(h.scene->Get().boundsMin + half) < 1e-3f);
    EXPECT(hlsl::length(h.scene->Get().boundsMax - half) < 1e-3f);
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(nothing));
    EXPECT(nowhere());
    EXPECT(h.scene->SetMoverTransform(1, at(300.0f, 0.0f)));
    EXPECT(came({299.7f, -0.5f, -1.0f}, {300.3f, 0.5f, 1.0f}));
}

// What stands still does not widen it when the render origin moves: around a turned sphere it is the same from the
// start. Far from the world's zero, where the description's floats are coarse, it is as exact as what the GPU has.
TEST(Mover_TheirBoxStaysWhenTheOriginMoves)
{
    airtest::Headless h({"raytracing"});
    renderer::SceneDesc desc = Movers();
    renderer::OceanDesc sea; // its scenes move the origin
    sea.cascades.resolution = 32;
    renderer::AddSea(desc, sea);
    desc.meshes.push_back(renderer::MakeSphere("Buoy", 4.0f, 32));
    desc.instances[1].mesh = u32(desc.meshes.size() - 1);
    renderer::SetTransform(desc.instances[1], {2048.0f, 0.0f, 0.0f}, 0.785398f);
    renderer::SetTransform(desc.instances[2], {65600.0f, 0.0f, 0.0f}); // too far away at first
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    const renderer::float3 lo = h.scene->Get().moversMin;
    const renderer::float3 hi = h.scene->Get().moversMax;
    EXPECT(lo.x > 2042.0f && lo.x < 2043.0f && hi.x > 2053.0f && hi.x < 2054.0f);
    const auto swim = [&](float x)
    {
        h.camera.position = {float(x - h.scene->RenderOrigin().x), 2.0f, 0.0f};
        EXPECT(h.scene->FollowCamera(h.camera) && h.scene->RenderOrigin().x == x);
        EXPECT(h.Frame().validationErrors.empty());
    };
    swim(2048.0f);
    EXPECT(Came(*h.scene, lo, hi));
    swim(65536.0f);
    EXPECT(std::abs(h.scene->Get().moversMax.x - 64.3f) < 1e-4f);
}

// With clustered meshes their scene builds the TLAS, and refits it as well where movers only moved.
TEST(Mover_ComesGoesAndJumpsAmongClusters)
{
    airtest::Headless h({"raytracing"});
    renderer::SceneDesc desc = Movers();
    desc.clusterGeometry = Triangle();
    desc.clusterInstances.push_back({.name = "Triangle"});
    h.scene = std::make_unique<renderer::Scene>(
        *h.device, std::move(desc),
        renderer::ClusterSettings{.geometryBytes = 8u << 20, .clasBytes = 8u << 20, .tlasRefits = 100});
    renderer::Instance pose;
    const auto build = [&](bool changed)
    {
        EXPECT(changed);
        const auto frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        return airtest::TlasBuilds(frame.commands);
    };
    const auto move = [&](float x)
    {
        pose.transform[0][3] = x;
        return h.scene->SetMoverTransform(1, pose.transform);
    };
    // Built anew until the triangle has a BLAS.
    for (int i = 0; i < 100 && !h.scene->GetClusterStats().coarseReady; ++i)
    {
        build(move(float(i)));
    }
    build(move(-1.0f));
    EXPECT(build(move(5.0f)) == "R");
    pose.transform[0][3] = 50.0f;
    EXPECT(build(h.scene->PlaceMover(1, pose.transform)) == "B");
    EXPECT(build(move(51.0f)) == "R");
    EXPECT(build(h.scene->HideMover(1)) == "B");
    EXPECT(build(h.scene->HideMover(2)) == "B");
    EXPECT(build(move(52.0f)) == "B");
}

// A figure of two parts with a sword in its hand, beside a mover of its own: they go, jump and hide together, by the
// figure's first instance, and the frames write nothing else.
TEST(Mover_FiguresGoWhole)
{
    airtest::Headless h({"raytracing"});
    renderer::SceneDesc desc = Movers();
    desc.skeletons.push_back({.jointNames = {"Hips"}, .parents = {renderer::kNoJoint}, .rest = {{}}});
    desc.skins.push_back({0, {0}, {renderer::IdentityMatrix()}});
    renderer::Mesh skinned = desc.meshes[0];
    skinned.skin = 0;
    skinned.influences.assign(skinned.vertices.size(), {0, 0, 65535, 0});
    desc.meshes.push_back(skinned);
    constexpr u32 kBody = 1, kHead = 2, kSword = 3;
    desc.instances.resize(100);
    desc.moverCount = 99; // the last one is far enough to be written by itself
    desc.instances[kBody].mesh = desc.instances[kHead].mesh = 1;
    desc.figures.push_back({.levels = {{kBody, 2, 0.0f}}, .attachments = {{.instance = kSword}}});
    desc.figures[0].attachments[0].transform[1][3] = 2.0f;
    EXPECT(renderer::Validate(desc).empty());
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    const std::vector<renderer::Instance>& instances = h.scene->Desc().instances;
    for (int i = 0; i < 3; ++i) // what loading uploads, and the first pose
    {
        Write(h);
    }
    renderer::Instance pose;
    const auto at = [&](float x) -> const float(&)[3][4]
    {
        pose.transform[0][3] = x;
        return pose.transform;
    };
    const auto written = [&](bool changed)
    {
        EXPECT(changed);
        Written frame = Write(h);
        EXPECT((frame.runs == std::vector<std::pair<u32, u32>>{{kBody, 3}}));
        frame.records.resize(3);
        return frame;
    };
    const Written moved = written(h.scene->SetMoverTransform(kBody, at(1.0f)));
    for (const gpu::InstanceData& part : moved.records)
    {
        EXPECT(part.objectToWorld0.w == 1.0f && part.previousToWorld0.w == 0.0f);
    }
    EXPECT(moved.records[2].objectToWorld1.w == 2.0f && moved.tlas == "R");
    const Written jumped = written(h.scene->PlaceMover(kBody, at(30.0f)));
    for (const gpu::InstanceData& part : jumped.records)
    {
        EXPECT(part.objectToWorld0.w == 30.0f && IsStill(part));
    }
    const Written gone = written(h.scene->HideMover(kBody));
    EXPECT(std::ranges::all_of(gone.records, IsHidden) && instances[kSword].hidden && !instances[99].hidden);
    const Written back = written(h.scene->SetMoverTransform(kBody, at(40.0f)));
    EXPECT(std::ranges::none_of(back.records, IsHidden) && std::ranges::all_of(back.records, IsStill));
    // What it carries can be out of sight by itself, and stays so while the figure walks.
    EXPECT(h.scene->HideMover(kSword) && h.scene->SetMoverTransform(kBody, at(41.0f)));
    EXPECT(instances[kSword].hidden && !instances[kHead].hidden && instances[kHead].transform[0][3] == 41.0f);
    Write(h);
    Write(h);
    EXPECT(Write(h).runs.empty());
    // Another pose writes the figure and what it carries, and no other mover. The movers' box is around it as posed.
    gpu::JointMatrix joint = renderer::IdentityMatrix();
    joint.row0.w = 9.0f;
    written(h.scene->SetFigurePose(0, {&joint, 1}));
    const float reach = h.scene->Get().moversMax.x;
    EXPECT(reach >= 50.3f && reach < 50.0f + 2.0f * hlsl::length(renderer::float3(0.3f, 0.5f, 1.0f)));
}

// The TLAS owner changes with streamed geometry. Both paths must see the CPU poses and the surface in the
// same build, even if the origin changes between setting a pose and recording the frame.
TEST(Mover_OceanAndOriginOnNull)
{
    for (const bool clustered : {false, true})
    {
        airtest::Headless h({"raytracing"});
        renderer::SceneDesc desc = Movers();
        renderer::OceanDesc sea;
        sea.cascades.resolution = 32;
        renderer::AddSea(desc, sea);
        desc.firstMoverWake = true;
        desc.origin = {3000.0, 0.0, -2500.0};
        if (clustered)
        {
            desc.clusterGeometry = Triangle();
            desc.clusterInstances.push_back({.name = "Triangle"});
        }
        h.scene = std::make_unique<renderer::Scene>(
            *h.device, std::move(desc), renderer::ClusterSettings{.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
        h.camera = h.scene->Desc().camera;
        bool swam = false; // further than the first time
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
            EXPECT(frame.graphText.find("Dynamics.Movers") != std::string::npos);
            EXPECT(h.scene->Desc().instances[2].transform[0][3] == pose.transform[0][3]);
            EXPECT(
                Came(*h.scene, {-0.3f, -0.5f, -1.0f},
                     reach > 0.0 && !swam ? renderer::float3(2.3f, 0.5f, 1.1f) : renderer::float3(3.3f, 0.5f, 1.2f)));
            swam = true;
        }
    }
}
