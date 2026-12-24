// The clustered meshes' level of detail (docs/architecture.md §8.22): the traversal's test on the CPU
// (shader/ClusterLod.hlsli), coarser only out of the view's cone, finer where bodies rest (the detail grid,
// renderer::BuildDetailGrid), and never so that a cut opens, and the memory-driven scale
// (renderer::NextClusterLodScale) that coarsens every cut alike until it fits the pools, and the errors' units
// (renderer::ClusterErrorAngles); what a moving camera leaves unrequested (ClusterMotionHides).

#include "TestFramework.h"

#include "air/renderer/ClusterSettings.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/shader/ClusterShared.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace air;
using namespace air::hlsl;
using namespace air::gpu;

namespace
{

// ClusterLod.hlsli on the CPU, reading its detail grid from `detail`.
struct ClusterLod
{
    std::vector<u32> detail;

    // NOLINTBEGIN(readability-identifier-naming)
    u32 DetailGridWord(u32 /*grid*/, u32 index) const { return detail[index]; }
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

TEST(Cluster_LevelOfDetailIsFineWhereBodiesRest)
{
    // A camera that takes an error of 1 at 10 m, and leaves at two places: within a cell or two of them, no world
    // error above 5 cm whatever the camera takes; elsewhere, and on foliage, the camera's.
    ClusterLod lod;
    const float3 leaves[] = {float3(5.0f, 0.0f, -3.0f), float3(-4.0f, 1.0f, 6.0f)};
    lod.detail = renderer::BuildDetailGrid(leaves, 0.25f, float3(24.0f, 6.0f, 24.0f));
    ClusterTraversalConstants view = MakeView();
    view.errorScale = 10.0f;
    view.detailGrid = 0;
    view.detailError = 0.05f;
    ClusterTraversalConstants noGrid = view;
    noGrid.detailError = 0.0f;
    ClusterInstanceData instance = Identity();
    // Fine enough for the camera alone, not with the grid.
    auto refines = [&](float3 c, float r, float e)
    { return lod.ClusterFineEnough(noGrid, instance, c, r, e) && !lod.ClusterFineEnough(view, instance, c, r, e); };
    auto keeps = [&](float3 c, float r, float e)
    { return lod.ClusterFineEnough(noGrid, instance, c, r, e) && lod.ClusterFineEnough(view, instance, c, r, e); };
    EXPECT(refines(leaves[0], 0.1f, 0.08f));
    EXPECT(keeps(leaves[0], 0.1f, 0.04f));
    EXPECT(refines(leaves[1] + float3(0.3f, 0.0f, 0.0f), 0.05f, 0.08f)); // the next cell
    EXPECT(keeps(leaves[0] + float3(2.0f, 0.0f, 0.0f), 0.1f, 0.08f));
    EXPECT(keeps(float3(0.0f, -10.0f, 0.0f), 0.1f, 0.08f)); // outside the grid
    // A sphere holding a leaf's cell, however large, at its level of the grid.
    EXPECT(refines(leaves[0] + float3(12.0f, 0.0f, 0.0f), 15.0f, 0.1f));
    // Scaled instances: the world's error counts.
    instance.objectToWorld0.x = 2.0f;
    instance.objectToWorld1.y = 2.0f;
    instance.objectToWorld2.z = 2.0f;
    instance.scale = 2.0f;
    EXPECT(refines(leaves[0] * 0.5f, 0.05f, 0.03f));
    EXPECT(keeps(leaves[0] * 0.5f, 0.05f, 0.02f));
    // Foliage takes the camera's.
    instance = Identity();
    instance.flags = kClusterInstanceFoliage;
    EXPECT(keeps(leaves[0], 0.1f, 0.08f));
    instance.flags = 0;

    // A cut stays closed: random spheres around the leaves, each held by a coarser one.
    u32 seed = 11u;
    u32 violations = 0;
    u32 refined = 0; // children the grid kept fine
    for (u32 i = 0; i < 40000; ++i)
    {
        const float3 around = leaves[i & 1u];
        const float3 child =
            around + float3(Uniform(seed) - 0.5f, Uniform(seed) - 0.5f, Uniform(seed) - 0.5f) * (Uniform(seed) * 6.0f);
        const float childRadius = Uniform(seed) * Uniform(seed) * 1.5f;
        const float3 offset = float3(Uniform(seed) - 0.5f, Uniform(seed) - 0.5f, Uniform(seed) - 0.5f);
        const float3 parent = child + offset * (Uniform(seed) * 3.0f);
        const float parentRadius = childRadius + length(parent - child) + 1e-3f + Uniform(seed) * Uniform(seed) * 4.0f;
        const float childError = Uniform(seed) * 0.12f;
        const float parentError = childError * (1.0f + Uniform(seed) * 2.0f);
        const bool parentFine = lod.ClusterFineEnough(view, instance, parent, parentRadius, parentError);
        const bool childFine = lod.ClusterFineEnough(view, instance, child, childRadius, childError);
        violations += parentFine && !childFine ? 1u : 0u;
        refined += !childFine && lod.ClusterFineEnough(noGrid, instance, child, childRadius, childError) ? 1u : 0u;
    }
    EXPECT(violations == 0);
    EXPECT(refined > 1000);
    if (violations != 0 || refined <= 1000)
    {
        std::fprintf(stderr, "  %u pairs with the coarser sphere fine enough alone, %u refined\n", violations, refined);
    }
}

TEST(Cluster_MovingCameraLeavesDetailItCannotSeeUnrequested)
{
    // ClusterMotionHides: a group too coarse for the view is not requested where its error is below what the camera's
    // motion of a frame (times ClusterSettings::motionLod) carries its surface across the view: the translation's part
    // across the directions to it, the rotation times its distance.
    ClusterLod lod;
    const ClusterTraversalConstants view = MakeView(); // at the origin, looking down -z
    const ClusterInstanceData instance = Identity();
    // The half floats of ClusterTraverseConstants::motionXY / motionZR.
    auto motion = [&lod](float3 translation, float rotation)
    {
        const u32 xy = u32(renderer::FloatToHalf(translation.x)) | u32(renderer::FloatToHalf(translation.y)) << 16;
        const u32 zr = u32(renderer::FloatToHalf(translation.z)) | u32(renderer::FloatToHalf(rotation)) << 16;
        return lod.ClusterUnpackMotion(xy, zr);
    };
    const float4 unpacked = motion(float3(0.25f, -0.5f, 0.125f), 0.0625f);
    EXPECT(unpacked.x == 0.25f && unpacked.y == -0.5f && unpacked.z == 0.125f && unpacked.w == 0.0625f);
    // A still camera requests everything.
    const float4 still = motion(float3(0.0f, 0.0f, 0.0f), 0.0f);
    EXPECT(!lod.ClusterMotionHides(view, still, instance, float3(10.0f, 0.0f, 0.0f), 0.1f, 1e-3f));
    EXPECT(!lod.ClusterMotionHides(view, still, instance, float3(0.0f, 0.0f, -10.0f), 0.1f, 1e-6f));
    // 8 cm forward: nothing where it heads (ahead, and behind as it recedes), up to 8 cm at right angles to it, and
    // 8 cm times the sine of 45 degrees (less the sphere's angular radius) half way.
    const float4 forward = motion(float3(0.0f, 0.0f, -0.08f), 0.0f);
    EXPECT(!lod.ClusterMotionHides(view, forward, instance, float3(0.0f, 0.0f, -10.0f), 0.1f, 0.01f));
    EXPECT(!lod.ClusterMotionHides(view, forward, instance, float3(0.0f, 0.0f, 10.0f), 0.1f, 0.01f));
    EXPECT(lod.ClusterMotionHides(view, forward, instance, float3(10.0f, 0.0f, 0.0f), 0.1f, 0.079f));
    EXPECT(!lod.ClusterMotionHides(view, forward, instance, float3(10.0f, 0.0f, 0.0f), 0.1f, 0.081f));
    EXPECT(lod.ClusterMotionHides(view, forward, instance, float3(7.0710678f, 0.0f, -7.0710678f), 0.1f, 0.055f));
    EXPECT(!lod.ClusterMotionHides(view, forward, instance, float3(7.0710678f, 0.0f, -7.0710678f), 0.1f, 0.057f));
    // A sphere reaching the camera's heading (a radius of 8 at 10 m spans 53 degrees), or holding the camera: nothing.
    EXPECT(!lod.ClusterMotionHides(view, forward, instance, float3(7.0710678f, 0.0f, -7.0710678f), 8.0f, 1e-3f));
    EXPECT(!lod.ClusterMotionHides(view, forward, instance, float3(0.0f, 0.0f, -1.0f), 2.0f, 1e-3f));
    // Turning 0.01 radians a frame: 0.01 of the distance, alike in every direction.
    const float4 turning = motion(float3(0.0f, 0.0f, 0.0f), 0.01f);
    EXPECT(lod.ClusterMotionHides(view, turning, instance, float3(0.0f, 0.0f, -10.0f), 0.1f, 0.098f));
    EXPECT(!lod.ClusterMotionHides(view, turning, instance, float3(0.0f, 0.0f, -10.0f), 0.1f, 0.1f));
    EXPECT(lod.ClusterMotionHides(view, turning, instance, float3(0.0f, 20.0f, 0.0f), 0.1f, 0.198f));
    // Scaled instances: the world's error counts.
    ClusterInstanceData scaled = instance;
    scaled.objectToWorld0.x = 2.0f;
    scaled.objectToWorld1.y = 2.0f;
    scaled.objectToWorld2.z = 2.0f;
    scaled.scale = 2.0f;
    EXPECT(lod.ClusterMotionHides(view, turning, scaled, float3(0.0f, 0.0f, -5.0f), 0.05f, 0.049f));
    EXPECT(!lod.ClusterMotionHides(view, turning, scaled, float3(0.0f, 0.0f, -5.0f), 0.05f, 0.05f));
    // Where bodies rest (the detail grid) groups coarser than its error are requested all the same.
    ClusterLod grid;
    const float3 leaf = float3(10.0f, 0.0f, 0.0f);
    grid.detail = renderer::BuildDetailGrid(std::span<const float3>(&leaf, 1), 0.25f, float3(24.0f, 6.0f, 24.0f));
    ClusterTraversalConstants rest = view;
    rest.detailGrid = 0;
    rest.detailError = 0.05f;
    EXPECT(!grid.ClusterMotionHides(rest, forward, instance, leaf, 0.1f, 0.07f));
    EXPECT(grid.ClusterMotionHides(rest, forward, instance, leaf, 0.1f, 0.04f));
    EXPECT(grid.ClusterMotionHides(rest, forward, instance, float3(-10.0f, 0.0f, 0.0f), 0.1f, 0.07f));

    // Requests stay closed upwards: where a sphere holding another, of an error at least as large, is left out, so is
    // that one. Random pairs and motions.
    u32 seed = 13u;
    u32 violations = 0;
    u32 hidden = 0;
    for (u32 i = 0; i < 40000; ++i)
    {
        const float3 heading = float3(Uniform(seed) - 0.5f, Uniform(seed) - 0.5f, Uniform(seed) - 0.5f);
        const float4 m = motion(heading * (Uniform(seed) * 0.4f), Uniform(seed) < 0.5f ? 0.0f : Uniform(seed) * 0.01f);
        const float3 child = float3(Uniform(seed) - 0.5f, Uniform(seed) - 0.5f, Uniform(seed) - 0.5f) * 40.0f;
        const float childRadius = Uniform(seed) * Uniform(seed) * 2.0f;
        const float3 offset = float3(Uniform(seed) - 0.5f, Uniform(seed) - 0.5f, Uniform(seed) - 0.5f);
        const float3 parent = child + offset * (Uniform(seed) * 3.0f);
        const float parentRadius = childRadius + length(parent - child) + 1e-3f + Uniform(seed) * Uniform(seed) * 4.0f;
        const float childError = Uniform(seed) * 0.1f;
        const float parentError = childError * (1.0f + Uniform(seed) * 2.0f);
        const bool parentHidden = lod.ClusterMotionHides(view, m, instance, parent, parentRadius, parentError);
        const bool childHidden = lod.ClusterMotionHides(view, m, instance, child, childRadius, childError);
        violations += parentHidden && !childHidden ? 1u : 0u;
        hidden += childHidden ? 1u : 0u;
    }
    EXPECT(violations == 0);
    EXPECT(hidden > 4000);
    if (violations != 0 || hidden <= 4000)
    {
        std::fprintf(stderr, "  %u pairs with the coarser sphere left out alone, %u left out\n", violations, hidden);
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

    // The pools: as set, or from the budget (45%, evenly, less of a small one, 1.5 - 6 GiB in all), or the old sizes
    // without one.
    renderer::ClusterSettings set;
    set.geometryBytes = 100ull << 20;
    set.clasBytes = 200ull << 20;
    EXPECT(renderer::ClusterPoolBytes(set, 12ull << 30).geometryBytes == (100ull << 20));
    const renderer::ClusterPoolSizes twelve = renderer::ClusterPoolBytes({}, 11717836800ull);
    EXPECT(twelve.geometryBytes == twelve.clasBytes && twelve.geometryBytes > (2500ull << 20) &&
           twelve.geometryBytes < (2700ull << 20));
    EXPECT(renderer::ClusterPoolBytes({}, 64ull << 30).geometryBytes == (3ull << 30));
    EXPECT(renderer::ClusterPoolBytes({}, 2ull << 30).clasBytes == (3ull << 28));
    const renderer::ClusterPoolSizes six = renderer::ClusterPoolBytes({}, 6ull << 30);
    EXPECT(six.geometryBytes > (1000ull << 20) && six.geometryBytes < (1100ull << 20)); // where 45% would be 1382 MiB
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
