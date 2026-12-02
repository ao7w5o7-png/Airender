// The clustered meshes' level of detail (docs/architecture.md §8.22): the traversal's test on the CPU
// (shader/ClusterLod.hlsli), coarser only out of the view's cone and never so that a cut opens, and the
// memory-driven scale (renderer::NextClusterLodScale) that coarsens every cut alike until it fits the pools, and the
// errors' units (renderer::ClusterErrorAngles).

#include "TestFramework.h"

#include "air/renderer/Scene.h"
#include "air/renderer/shader/ClusterShared.h"

#include <cmath>
#include <cstdio>

using namespace air;
using namespace air::hlsl;
using namespace air::gpu;

namespace
{

// ClusterLod.hlsli on the CPU.
struct ClusterLod
{
// NOLINTBEGIN(readability-identifier-naming)
#include "air/renderer/shader/ClusterLod.hlsli"
    // NOLINTEND(readability-identifier-naming)
};

u32 Hash(u32 v)
{
    u32 state = v * 747796405u + 2891336453u;
    u32 word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float Uniform(u32& seed)
{
    seed = Hash(seed);
    return float(seed >> 8) * (1.0f / 16777216.0f);
}

// A camera at the origin looking down -z through a cone of half angle 0.8 radians; an error of 1 at a
// distance of 1000 is fine enough in view, 2 out of it.
ClusterTraversalConstants MakeView()
{
    ClusterTraversalConstants view{};
    view.cameraPosition = float3(0.0f, 0.0f, 0.0f);
    view.errorScale = 1000.0f;
    view.viewForward = float3(0.0f, 0.0f, -1.0f);
    view.offscreenScale = 2.0f;
    view.viewCos = std::cos(0.8f);
    view.viewSin = std::sin(0.8f);
    view.zNear = 0.01f;
    return view;
}

ClusterInstanceData Identity()
{
    ClusterInstanceData instance{};
    instance.objectToWorld0 = float4(1.0f, 0.0f, 0.0f, 0.0f);
    instance.objectToWorld1 = float4(0.0f, 1.0f, 0.0f, 0.0f);
    instance.objectToWorld2 = float4(0.0f, 0.0f, 1.0f, 0.0f);
    instance.scale = 1.0f;
    return instance;
}

} // namespace

TEST(Cluster_LevelOfDetailIsCoarserOnlyOutOfView)
{
    ClusterLod lod;
    const ClusterTraversalConstants view = MakeView();
    const ClusterInstanceData instance = Identity();
    // Ten metres ahead (a sphere of 0.1: 9.9 m away), the threshold is an error of 9.9 mm; behind, twice that.
    EXPECT(lod.ClusterFineEnough(view, instance, float3(0.0f, 0.0f, -10.0f), 0.1f, 0.0098f));
    EXPECT(!lod.ClusterFineEnough(view, instance, float3(0.0f, 0.0f, -10.0f), 0.1f, 0.0100f));
    EXPECT(lod.ClusterFineEnough(view, instance, float3(0.0f, 0.0f, 10.0f), 0.1f, 0.0196f));
    EXPECT(!lod.ClusterFineEnough(view, instance, float3(0.0f, 0.0f, 10.0f), 0.1f, 0.0200f));
    // At right angles to the view (out of a cone of 0.8 radians) it is out of view, unless the sphere
    // reaches into the cone: a sphere of radius 9 at 10 m spans 64 degrees.
    EXPECT(lod.ClusterFineEnough(view, instance, float3(10.0f, 0.0f, 0.0f), 0.1f, 0.0196f));
    EXPECT(!lod.ClusterFineEnough(view, instance, float3(10.0f, 0.0f, 0.0f), 9.0f, 0.0015f));
    EXPECT(lod.ClusterFineEnough(view, instance, float3(10.0f, 0.0f, 0.0f), 9.0f, 0.00095f));
    // Around the camera nothing is out of view.
    EXPECT(!lod.ClusterFineEnough(view, instance, float3(0.0f, 0.0f, 1.0f), 2.0f, 1e-4f));
    // The coarsest groups never are fine enough.
    EXPECT(!lod.ClusterFineEnough(view, instance, float3(0.0f, 0.0f, 100.0f), 1.0f, 3.4e38f));

    // A cut stays closed when a sphere holding another, with an error at least as large, is fine enough
    // only where that one is: random pairs around the cone's edge, in and out of view.
    ClusterTraversalConstants everyWay = view;
    everyWay.offscreenScale = 1.0f;
    u32 seed = 7u;
    u32 violations = 0;
    u32 relaxed = 0; // children fine enough only for being out of view
    for (u32 i = 0; i < 20000; ++i)
    {
        const float angle = Uniform(seed) * 6.2831853f;
        const float distance = 0.5f + Uniform(seed) * 30.0f;
        const float3 axis = float3(std::sin(angle), (Uniform(seed) - 0.5f) * 0.6f, -std::cos(angle));
        const float3 child = axis * (distance / length(axis));
        const float childRadius = Uniform(seed) * 2.0f;
        const float3 offset = float3(Uniform(seed) - 0.5f, Uniform(seed) - 0.5f, Uniform(seed) - 0.5f);
        const float3 parent = child + offset * (Uniform(seed) * 2.0f);
        const float parentRadius = childRadius + length(parent - child) + 1e-3f + Uniform(seed) * 2.0f;
        const float childError = Uniform(seed) * 0.05f;
        const float parentError = childError * (1.0f + Uniform(seed) * 3.0f);
        const bool parentFine = lod.ClusterFineEnough(view, instance, parent, parentRadius, parentError);
        const bool childFine = lod.ClusterFineEnough(view, instance, child, childRadius, childError);
        violations += parentFine && !childFine ? 1u : 0u;
        relaxed += childFine && !lod.ClusterFineEnough(everyWay, instance, child, childRadius, childError) ? 1u : 0u;
    }
    EXPECT(violations == 0);
    EXPECT(relaxed > 100);
    if (violations != 0 || relaxed <= 100)
    {
        std::fprintf(stderr, "  %u pairs with the coarser sphere fine enough alone, %u relaxed\n", violations, relaxed);
    }
}

TEST(Cluster_LevelOfDetailCoarsensToFitThePools)
{
    // A cut needing 2.9 pools at the set level of detail: the scale filling 0.8 of one is sqrt(2.9 / 0.8)
    // = 1.904, reached at most 1.1 times a frame (7 frames), and feedback still from scale 1 asks for no more.
    u64 hold = 0;
    float scale = renderer::NextClusterLodScale(1.0f, 1.0f, 2.9, 10, hold);
    EXPECT(std::abs(scale - 1.1f) < 1e-4f && hold == 70);
    const float fits = std::sqrt(2.9f / 0.8f);
    u64 frame = 11;
    for (; frame < 30 && std::abs(scale - fits) > 1e-3f; ++frame)
    {
        const float next = renderer::NextClusterLodScale(scale, 1.0f, 2.9, frame, hold);
        EXPECT(next > scale && next <= scale * 1.1f + 1e-5f);
        scale = next;
    }
    EXPECT(std::abs(scale - fits) < 1e-3f && frame == 17);
    scale = renderer::NextClusterLodScale(scale, 1.0f, 2.9, 17, hold);
    EXPECT(std::abs(scale - fits) < 1e-3f && hold == 77);
    // Its own feedback, within the band: unchanged.
    scale = renderer::NextClusterLodScale(scale, fits, 0.8, 14, hold);
    EXPECT(std::abs(scale - fits) < 1e-3f);
    // Room again (the camera moved): nothing finer for 60 frames after the last growth, then at most 2%
    // finer a frame, down to the scale that would fill 0.8 and never below 1.
    scale = renderer::NextClusterLodScale(scale, fits, 0.3, 40, hold);
    EXPECT(std::abs(scale - fits) < 1e-3f);
    scale = renderer::NextClusterLodScale(scale, fits, 0.3, 77, hold);
    EXPECT(std::abs(scale - fits * 0.98f) < 1e-3f);
    for (u64 f = 78; f < 200; ++f)
    {
        scale = renderer::NextClusterLodScale(scale, fits, 0.3, f, hold);
    }
    EXPECT(std::abs(scale - fits * std::sqrt(0.3f / 0.8f)) < 1e-3f);
    for (u64 f = 200; f < 400; ++f)
    {
        scale = renderer::NextClusterLodScale(scale, scale, 0.01, f, hold);
    }
    EXPECT(scale == 1.0f);

    // The pools: as set, or from the budget (45%, evenly, 2 - 6 GiB in all), or the old sizes without one.
    renderer::ClusterSettings set;
    set.geometryBytes = 100ull << 20;
    set.clasBytes = 200ull << 20;
    EXPECT(renderer::ClusterPoolBytes(set, 12ull << 30).geometryBytes == (100ull << 20));
    const renderer::ClusterPoolSizes twelve = renderer::ClusterPoolBytes({}, 11717836800ull);
    EXPECT(twelve.geometryBytes == twelve.clasBytes && twelve.geometryBytes > (2500ull << 20) &&
           twelve.geometryBytes < (2700ull << 20));
    EXPECT(renderer::ClusterPoolBytes({}, 64ull << 30).geometryBytes == (3ull << 30));
    EXPECT(renderer::ClusterPoolBytes({}, 2ull << 30).clasBytes == (1ull << 30));
    EXPECT(renderer::ClusterPoolBytes({}, 0).geometryBytes == (1792ull << 20));
}

TEST(Cluster_LevelOfDetailErrorIsInRenderPixels)
{
    // The camera's cut in pixels of the render height (DLSS Performance at 2576 x 1683 renders 842 lines: twice
    // the angle of the output's pixel), the shadow maps' in pixels of the output height but never finer than the
    // camera's, the memory-driven scale on both.
    auto same = [](float a, float b) { return std::abs(a / b - 1.0f) < 1e-5f; };
    const float fov = 1.04719755f; // 60 degrees
    const float pixel = 2.0f * std::tan(fov * 0.5f) / 1683.0f;
    renderer::ClusterSettings settings; // 1 and 4 pixels
    const renderer::ClusterLodAngles native = renderer::ClusterErrorAngles(settings, 1.0f, fov, 1683, 1683);
    EXPECT(same(native.view, pixel) && same(native.shadow, 4.0f * pixel));
    const renderer::ClusterLodAngles performance = renderer::ClusterErrorAngles(settings, 1.0f, fov, 842, 1683);
    EXPECT(same(performance.view, pixel * 1683.0f / 842.0f) && same(performance.shadow, 4.0f * pixel));
    const renderer::ClusterLodAngles scaled = renderer::ClusterErrorAngles(settings, 1.5f, fov, 842, 1683);
    EXPECT(same(scaled.view, 1.5f * performance.view) && same(scaled.shadow, 1.5f * performance.shadow));
    settings.lodPixels = 4.0f;
    settings.shadowLodPixels = 2.0f;
    const renderer::ClusterLodAngles coarse = renderer::ClusterErrorAngles(settings, 1.0f, fov, 842, 1683);
    EXPECT(same(coarse.view, 4.0f * pixel * 1683.0f / 842.0f) && coarse.shadow == coarse.view);
}
