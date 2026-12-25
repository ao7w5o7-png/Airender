// Running water (River.h, docs/architecture.md §8.43): the flow against what is known of channels, still water, the
// mesh and the map, and the waves of its shading (shader/FlowWaves.hlsli).

#include "TestFramework.h"

#include "air/renderer/River.h"
#include "air/renderer/Water.h"
#include "air/renderer/shader/FlowShared.h"
#include "air/renderer/shader/HlslCompat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace air::hlsl;

namespace flowing
{
#include "air/renderer/shader/FlowWaves.hlsli"
} // namespace flowing

namespace air
{
namespace
{

using flowing::FlowFoam;
using flowing::FlowSample;
using flowing::FlowSlope;
using flowing::FlowStandingNumber;
using hlsl::float2;
using hlsl::float3;
using renderer::RiverDesc;
using renderer::RiverFlow;

bool Near(double value, double expected, double tolerance)
{
    const bool near = std::abs(value - expected) <= tolerance;
    if (!near)
    {
        std::fprintf(stderr, "  %g, not %g within %g\n", value, expected, tolerance);
    }
    return near;
}

// A straight channel along x of width `width` and slope `slope`, walls beside it: 40 x 6 m on cells of 25 cm.
RiverDesc Channel(float slope, float width, float discharge, float outletLevel)
{
    RiverDesc desc;
    desc.bed.cell = 0.25f;
    desc.bed.width = 160;
    desc.bed.height = 24;
    desc.bed.origin = {0.125f, 0.125f};
    desc.bed.values.resize(size_t(desc.bed.width) * desc.bed.height);
    for (u32 z = 0; z < desc.bed.height; ++z)
    {
        for (u32 x = 0; x < desc.bed.width; ++x)
        {
            const float at = desc.bed.origin.x + float(x) * desc.bed.cell;
            const float across = desc.bed.origin.y + float(z) * desc.bed.cell - 3.0f;
            desc.bed.values[desc.bed.Index(x, z)] =
                std::abs(across) < 0.5f * width ? -slope * at : renderer::kRiverWall;
        }
    }
    desc.sources = {{.position = {1.5f, 3.0f}, .radius = 1.0f, .discharge = discharge}};
    desc.outlets = {{.position = {38.5f, 3.0f}, .radius = 1.2f, .level = outletLevel}};
    desc.level = -1000.0f;
    desc.seconds = 120.0f;
    return desc;
}

TEST(River_ChannelRunsAtItsNormalDepth)
{
    // A wide channel of slope S carries q = h^(5/3) sqrt(S) / n a metre of its width (Manning).
    const float slope = 0.004f;
    const float width = 4.0f;
    const float depth = 0.3f;
    const float n = 0.035f;
    const float q = std::pow(depth, 5.0f / 3.0f) * std::sqrt(slope) / n;
    RiverDesc desc = Channel(slope, width, q * width, -slope * 38.5f + depth);
    desc.manning = n;
    const RiverFlow flow = renderer::SolveRiver(desc);
    EXPECT(Near(flow.outflow, flow.inflow, 0.02f * flow.inflow));
    // The middle of the channel, away from its ends.
    double meanDepth = 0.0;
    double meanSpeed = 0.0;
    u32 count = 0;
    for (u32 x = 60; x < 110; ++x)
    {
        const size_t c = desc.bed.Index(x, 12);
        meanDepth += flow.depth[c];
        meanSpeed += flow.velocity[c].x;
        ++count;
        EXPECT(std::abs(flow.velocity[c].y) < 0.05f);
    }
    meanDepth /= count;
    meanSpeed /= count;
    // The walls hold the water beside them a little (their faces stand still in what the current carries).
    EXPECT(Near(float(meanDepth), depth, 0.12f * depth));
    EXPECT(Near(float(meanSpeed), q / depth, 0.15f * q / depth));
}

// Water still on its way down a dry bed far below zero when the flow is taken: what it reached only then lies no higher
// than what follows it, not drawn towards a level of 0.
TEST(River_AFrontOnItsWayFallsForward)
{
    RiverDesc desc = Channel(0.004f, 4.0f, 0.5f, -50.5f);
    for (float& h : desc.bed.values)
    {
        h -= h < renderer::kRiverWall ? 50.0f : 0.0f;
    }
    desc.seconds = 12.0f;
    const RiverFlow flow = renderer::SolveRiver(desc);
    float rise = 0.0f;
    u32 wet = 0;
    u32 dry = 0;
    for (u32 x = 8; x < 140; ++x)
    {
        const size_t at = desc.bed.Index(x, 12);
        if (flow.depth[at] <= 0.0f)
        {
            ++dry;
            continue;
        }
        ++wet;
        rise = std::max(rise, flow.level.values[at] - flow.level.values[at - 1]);
        EXPECT(std::abs(flow.level.values[at] - desc.bed.values[at] - flow.depth[at]) < 1e-4f);
    }
    EXPECT(wet > 10 && dry > 10);
    EXPECT(rise < 0.02f);
}

TEST(River_StillWaterStaysStill)
{
    // A basin without a source, its outlet at the level it is filled to.
    RiverDesc desc = Channel(0.0f, 4.0f, 0.0f, 0.5f);
    desc.level = 0.5f;
    desc.seconds = 20.0f;
    for (u32 z = 0; z < desc.bed.height; ++z) // an uneven bed
    {
        for (u32 x = 0; x < desc.bed.width; ++x)
        {
            float& h = desc.bed.values[desc.bed.Index(x, z)];
            h += h < renderer::kRiverWall ? 0.2f * std::sin(0.3f * float(x)) * std::cos(0.5f * float(z)) : 0.0f;
        }
    }
    const RiverFlow flow = renderer::SolveRiver(desc);
    float fastest = 0.0f;
    float off = 0.0f;
    for (size_t c = 0; c < flow.depth.size(); ++c)
    {
        fastest = std::max(fastest, std::hypot(flow.velocity[c].x, flow.velocity[c].y));
        off = std::max(off, flow.depth[c] > 0.0f ? std::abs(flow.level.values[c] - 0.5f) : 0.0f);
    }
    EXPECT(fastest < 2e-3f);
    EXPECT(off < 1e-3f);
}

TEST(River_WaterGoesRoundAStoneAndOverASill)
{
    RiverDesc desc = Channel(0.004f, 4.0f, 0.5f, -0.004f * 38.5f + 0.25f);
    // A stone in the middle at 15 m, a sill across the channel at 28 m.
    for (u32 z = 0; z < desc.bed.height; ++z)
    {
        for (u32 x = 0; x < desc.bed.width; ++x)
        {
            const float2 p(desc.bed.origin.x + float(x) * 0.25f - 15.0f, desc.bed.origin.y + float(z) * 0.25f - 3.0f);
            float& h = desc.bed.values[desc.bed.Index(x, z)];
            h = h < renderer::kRiverWall && p.x * p.x + p.y * p.y < 0.36f ? 1.0f : h;
            h += h < renderer::kRiverWall && std::abs(p.x - 13.0f) < 0.3f ? 0.35f : 0.0f;
        }
    }
    const RiverFlow flow = renderer::SolveRiver(desc);
    EXPECT(Near(flow.outflow, flow.inflow, 0.03f * flow.inflow));
    const auto at = [&](float x, float z)
    { return desc.bed.Index(u32(std::lround(x / 0.25f - 0.5f)), u32(std::lround(z / 0.25f - 0.5f))); };
    EXPECT(flow.depth[at(15.0f, 3.0f)] == 0.0f); // the stone stands out of it
    const auto speed = [&](size_t c) { return std::hypot(flow.velocity[c].x, flow.velocity[c].y); };
    EXPECT(speed(at(15.0f, 1.6f)) > 1.2f * speed(at(10.0f, 1.6f)));                          // faster beside the stone
    EXPECT(speed(at(16.2f, 3.0f)) < 0.6f * speed(at(10.0f, 3.0f)));                          // and slow in its lee
    EXPECT(flow.level.values[at(24.0f, 3.0f)] > flow.level.values[at(32.0f, 3.0f)] + 0.05f); // dammed by the sill
    EXPECT(speed(at(28.5f, 3.0f)) > 1.4f * speed(at(24.0f, 3.0f)));                          // and fast over it
}

// A hollow in the bank behind a dam a cell thick, which the coarser grids the flow starts on do not see: the water they
// leave there is none of the stream's.
TEST(River_LeavesNoPuddlesBesideIt)
{
    RiverDesc desc = Channel(0.0f, 2.0f, 0.3f, -0.004f * 38.5f + 0.2f);
    desc.level = 0.3f;
    desc.bed.height = 64; // wide enough for both coarser grids
    desc.bed.values.resize(size_t(desc.bed.width) * desc.bed.height);
    for (u32 z = 0; z < desc.bed.height; ++z)
    {
        for (u32 x = 0; x < desc.bed.width; ++x)
        {
            const float2 p(desc.bed.origin.x + float(x) * 0.25f, desc.bed.origin.y + float(z) * 0.25f - 3.0f);
            const bool hollow = std::abs(p.x - 13.0f) < 3.0f && std::abs(p.y - 1.75f) < 0.5f; // from 1.25 m on
            desc.bed.values[desc.bed.Index(x, z)] = (std::abs(p.y) < 1.0f || hollow ? 0.0f : 0.6f) - 0.004f * p.x;
        }
    }
    const RiverFlow flow = renderer::SolveRiver(desc);
    const auto depth = [&](float x, float z)
    { return flow.depth[desc.bed.Index(u32(std::lround(x / 0.25f - 0.5f)), u32(std::lround(z / 0.25f - 0.5f)))]; };
    EXPECT(depth(13.125f, 4.875f) == 0.0f);
    EXPECT(depth(13.125f, 3.125f) > 0.1f && depth(30.125f, 3.125f) > 0.1f);
}

TEST(River_MeshCoversTheWaterAndFacesUp)
{
    RiverDesc desc = Channel(0.004f, 4.0f, 0.5f, -0.004f * 38.5f + 0.25f);
    desc.seconds = 30.0f;
    const RiverFlow flow = renderer::SolveRiver(desc);
    const renderer::Mesh mesh = renderer::MakeRiverMesh("River", flow);
    EXPECT(!mesh.indices.empty());
    double area = 0.0;
    bool up = true;
    for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
    {
        const float3 a = mesh.vertices[mesh.indices[t]].position;
        const float3 b = mesh.vertices[mesh.indices[t + 1]].position;
        const float3 c = mesh.vertices[mesh.indices[t + 2]].position;
        const float3 n = hlsl::cross(b - a, c - a);
        up = up && n.y > 0.0f;
        area += 0.5 * n.y;
    }
    EXPECT(up);
    double wet = 0.0;
    for (float d : flow.depth)
    {
        wet += d > 0.0f ? 0.0625 : 0.0;
    }
    EXPECT(area > 1.0 * wet && area < 1.6 * wet); // it reaches a little into the banks

    renderer::SceneDesc scene;
    const renderer::Material water =
        renderer::MakeWaterMaterial("Water", renderer::MakeWaterMedium(renderer::WaterKind::Clear));
    const u32 instance = renderer::AddRiver(scene, "River", flow, water);
    EXPECT(scene.flows.size() == 1);
    EXPECT(scene.materials[scene.instances[instance].material].flow == 0);
    EXPECT(renderer::Validate(scene).empty());
    scene.materials[scene.instances[instance].material].flow = 1;
    EXPECT(!renderer::Validate(scene).empty());
}

TEST(River_StandingWavesStandAndKeepTheirSlope)
{
    // The wave number: c(k) = the current's speed, in deep water and in shallow.
    for (const float speed : {0.35f, 0.5f, 0.8f})
    {
        for (const float depth : {0.1f, 0.3f, 2.0f})
        {
            const float froude2 = speed * speed / (9.81f * depth);
            if (froude2 < 0.7f)
            {
                const float k = FlowStandingNumber(speed, depth);
                const float c = std::sqrt(9.81f / k * std::tanh(k * depth));
                EXPECT(Near(c, speed, 0.12f * speed));
            }
        }
    }
    // Their slopes' root mean square is the map's, whichever lattices the wave's length mixes.
    for (const float speed : {0.35f, 0.5f, 0.65f})
    {
        const FlowSample flow{.velocity = {0.8f * speed, 0.6f * speed}, .depth = 0.4f, .waves = 0.1f, .foam = 0.0f};
        double sum = 0.0;
        double moved = 0.0;
        const int side = 160;
        for (int i = 0; i < side * side; ++i)
        {
            const int row = i / side;
            const float2 p(0.13f * float(i % side), 0.13f * float(row));
            float unresolved = 0.0f;
            const float2 s = FlowSlope(flow, p, {0.0f, 0.0f}, 3.0f, 0.0f, unresolved);
            sum += double(s.x) * s.x + double(s.y) * s.y;
            EXPECT(Near(unresolved, 0.0f, 1e-6f));
            float rest = 0.0f;
            const float2 later = FlowSlope(flow, p, {0.0f, 0.0f}, 3.05f, 0.0f, rest);
            moved += double(later.x - s.x) * (later.x - s.x) + double(later.y - s.y) * (later.y - s.y);
        }
        const double rms = std::sqrt(sum / (side * side));
        const double carried = 0.012 + 0.45 * 0.1;
        EXPECT(Near(float(rms), float(std::sqrt(0.01 + carried * carried)), 0.02f));
        // A twentieth of a second later most of the pattern stands where it stood.
        EXPECT(std::sqrt(moved / (side * side)) < 0.6 * rms);
    }
    // A wide footprint gives them all to the lobe.
    const FlowSample flow{.velocity = {0.5f, 0.0f}, .depth = 0.4f, .waves = 0.1f, .foam = 0.0f};
    float unresolved = 0.0f;
    const float2 s = FlowSlope(flow, {3.0f, 4.0f}, {0.0f, 0.0f}, 1.0f, 3.0f, unresolved);
    EXPECT(std::hypot(s.x, s.y) < 1e-3f);
    EXPECT(Near(unresolved, 0.01f + (0.012f + 0.045f) * (0.012f + 0.045f), 5e-4f));
}

TEST(River_FoamCoversItsShare)
{
    for (const float foam : {0.1f, 0.3f, 0.6f, 0.9f})
    {
        const FlowSample flow{.velocity = {0.5f, 0.0f}, .depth = 0.2f, .waves = 0.1f, .foam = foam};
        double near = 0.0;
        const int side = 200;
        for (int i = 0; i < side * side; ++i)
        {
            const int row = i / side;
            near += FlowFoam(flow, {0.07f * float(i % side), 0.07f * float(row)}, 5.0f, 0.0f);
        }
        near /= side * side;
        const float far = FlowFoam(flow, {1.0f, 2.0f}, 5.0f, 10.0f);
        EXPECT(Near(float(near), foam, 0.12f));
        EXPECT(Near(far, float(near), 0.15f));
    }
    const FlowSample clear{.velocity = {0.5f, 0.0f}, .depth = 0.2f, .waves = 0.0f, .foam = 0.0f};
    EXPECT(FlowFoam(clear, {1.0f, 1.0f}, 1.0f, 0.0f) == 0.0f);
}

} // namespace
} // namespace air
