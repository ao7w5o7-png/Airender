// A scene's dynamics (docs/architecture.md §8.28): shader/DynamicsStep.hlsli stepped on the CPU over analytic shapes
// (as the GPU steps it over the TLAS): leaves fall, flutter and settle flat, stir only once the wind beats their
// friction, slide off what is too steep to rest on, come to rest on a grate in still air, get kicked aside by a passing
// foot, and are lost once they fall into the void; balls bounce, roll and stop. On the sea (§8.36) leaves and balls
// float, drift with the water and ride its waves.
// The wind field is divergence-free and blows at the speed asked for. The passes record on the Null device, and the
// scenes' descriptions are validated.

#include "TestFramework.h"
#include "TestHelpers.h"

#include "air/renderer/Dynamics.h"
#include "air/renderer/Scene.h"
#include "air/renderer/Wind.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numbers>
#include <vector>

using namespace air;
using namespace air::hlsl;
using namespace air::gpu;

namespace dynamics_cpu
{

// What the steps trace: rectangles (a centre, two half axes), spheres and boxes turned about +y, each opaque from both
// sides, and the frame's colliders.
struct World
{
    struct Rect
    {
        float3 centre, u, v; // u, v: half axes (perpendicular)
    };
    struct Box
    {
        float3 centre, half;
        float yaw = 0.0f;
    };
    std::vector<Rect> rects;
    std::vector<float4> spheres; // centre, radius
    std::vector<Box> boxes;
    std::array<Collider, kMaxColliders> colliders{};
    // The sea (DynamicsWater): its surface's height, velocity and normal at a point `back` seconds before the frame's
    // end; none by default.
    std::function<bool(float3 p, float back, float& surface, float3& flow, float3& normal)> water;
};

World* gWorld = nullptr;

bool DynamicsTrace(float3 origin, float3 direction, float tMax, float& t, float3& normal)
{
    bool hit = false;
    t = tMax;
    normal = float3(0.0f, 1.0f, 0.0f);
    for (const World::Rect& r : gWorld->rects)
    {
        const float3 n = normalize(cross(r.u, r.v));
        const float denominator = dot(n, direction);
        if (std::abs(denominator) < 1e-9f)
        {
            continue;
        }
        const float at = dot(r.centre - origin, n) / denominator;
        if (at < 0.0f || at >= t)
        {
            continue;
        }
        const float3 p = origin + direction * at - r.centre;
        if (std::abs(dot(p, r.u)) <= dot(r.u, r.u) && std::abs(dot(p, r.v)) <= dot(r.v, r.v))
        {
            hit = true;
            t = at;
            normal = n;
        }
    }
    for (const float4& s : gWorld->spheres)
    {
        const float3 c(s.x, s.y, s.z);
        const float3 oc = origin - c;
        const float b = dot(oc, direction);
        const float k = dot(oc, oc) - s.w * s.w;
        const float disc = b * b - k;
        if (disc < 0.0f)
        {
            continue;
        }
        const float root = std::sqrt(disc);
        float at = -b - root;
        if (at < 0.0f)
        {
            at = -b + root; // from inside
        }
        if (at < 0.0f || at >= t)
        {
            continue;
        }
        hit = true;
        t = at;
        normal = normalize(origin + direction * at - c);
    }
    for (const World::Box& box : gWorld->boxes)
    {
        // Into the box's frame: turned back about +y.
        const float c = std::cos(box.yaw);
        const float s = std::sin(box.yaw);
        auto toBox = [&](float3 v) { return float3(c * v.x - s * v.z, v.y, s * v.x + c * v.z); };
        auto toWorld = [&](float3 v) { return float3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z); };
        const float3 o = toBox(origin - box.centre);
        const float3 d = toBox(direction);
        float nearT = -1e30f;
        float farT = 1e30f;
        int nearAxis = 0;
        int farAxis = 0;
        bool miss = false;
        for (int axis = 0; axis < 3; ++axis)
        {
            const float oa = axis == 0 ? o.x : axis == 1 ? o.y : o.z;
            const float da = axis == 0 ? d.x : axis == 1 ? d.y : d.z;
            const float ha = axis == 0 ? box.half.x : axis == 1 ? box.half.y : box.half.z;
            if (std::abs(da) < 1e-12f)
            {
                miss = miss || std::abs(oa) > ha;
                continue;
            }
            float t0 = (-ha - oa) / da;
            float t1 = (ha - oa) / da;
            if (t0 > t1)
            {
                std::swap(t0, t1);
            }
            if (t0 > nearT)
            {
                nearT = t0;
                nearAxis = axis;
            }
            if (t1 < farT)
            {
                farT = t1;
                farAxis = axis;
            }
        }
        if (miss || nearT > farT)
        {
            continue;
        }
        const float at = nearT >= 0.0f ? nearT : farT;
        const int axis = nearT >= 0.0f ? nearAxis : farAxis;
        if (at < 0.0f || at >= t)
        {
            continue;
        }
        hit = true;
        t = at;
        normal = toWorld(axis == 0   ? float3(1.0f, 0.0f, 0.0f)
                         : axis == 1 ? float3(0.0f, 1.0f, 0.0f)
                                     : float3(0.0f, 0.0f, 1.0f));
    }
    return hit;
}

Collider LoadCollider(uint index)
{
    return gWorld->colliders[index];
}

bool DynamicsWater(float3 p, float back, float& surface, float3& flow, float3& normal)
{
    surface = 0.0f;
    flow = float3(0.0f);
    normal = float3(0.0f, 1.0f, 0.0f);
    return gWorld->water && gWorld->water(p, back, surface, flow, normal);
}

#include "air/renderer/shader/DynamicsStep.hlsli"
#include "air/scenes/Scenes.h"

} // namespace dynamics_cpu

namespace
{

using dynamics_cpu::World;

// A floor of 2 x 2 m at y = 0 and nothing else.
World Floor(float size = 1.0f)
{
    World w;
    w.rects.push_back({float3(0.0f), float3(size, 0.0f, 0.0f), float3(0.0f, 0.0f, -size)});
    return w;
}

// The Cornell box's floor, walls and ceiling, its tall box and its sphere (scenes::MakeCornellBox).
World CornellWorld()
{
    World w = Floor();
    w.rects.push_back({float3(-1.0f, 1.0f, 0.0f), float3(0.0f, 1.0f, 0.0f), float3(0.0f, 0.0f, 1.0f)});
    w.rects.push_back({float3(1.0f, 1.0f, 0.0f), float3(0.0f, 1.0f, 0.0f), float3(0.0f, 0.0f, 1.0f)});
    w.rects.push_back({float3(0.0f, 1.0f, -1.0f), float3(1.0f, 0.0f, 0.0f), float3(0.0f, 1.0f, 0.0f)});
    w.rects.push_back({float3(0.0f, 2.0f, 0.0f), float3(1.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 1.0f)});
    w.boxes.push_back({float3(-0.35f, 0.6f, -0.3f), float3(0.3f, 0.6f, 0.3f), 0.3f});
    w.spheres.push_back(float4(0.4f, 0.35f, 0.3f, 0.35f));
    return w;
}

// The procedural leaves' shapes (MakeLeafKinds), one per kind.
std::vector<LeafShape> LeafShapes()
{
    renderer::SceneDesc desc;
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    std::vector<LeafShape> shapes;
    for (const u32 mesh : kinds.meshes)
    {
        shapes.push_back(renderer::LeafShapeOf(desc.meshes[mesh]));
    }
    return shapes;
}

// A leaf of two layers (the templates from photos: its upper side and its underside, 0.25 mm apart) has the shape and
// the area of one: its mass and the air's forces on it are a single sheet's.
TEST(Dynamics_LeafOfTwoLayersHasTheAreaOfOne)
{
    renderer::SceneDesc desc;
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    for (const u32 mesh : kinds.meshes)
    {
        const renderer::Mesh& one = desc.meshes[mesh];
        renderer::Mesh two = one;
        const u32 count = u32(one.vertices.size());
        for (gpu::Vertex v : one.vertices)
        {
            v.position.y -= 0.00025f;
            two.vertices.push_back(v);
        }
        for (size_t t = 0; t + 2 < one.indices.size(); t += 3)
        {
            two.indices.insert(two.indices.end(),
                               {one.indices[t] + count, one.indices[t + 2] + count, one.indices[t + 1] + count});
        }
        const LeafShape a = renderer::LeafShapeOf(one);
        const LeafShape b = renderer::LeafShapeOf(two);
        EXPECT(a.area > 0.001f);
        EXPECT(std::abs(b.area - a.area) < 1e-4f * a.area);
        EXPECT(b.halfLength == a.halfLength && b.halfWidth == a.halfWidth);
        EXPECT(std::abs(b.curl - a.curl) < 0.0003f);
    }
}

// A mesh of many leaves (a model's fallen leaves) splits into them: a pose per piece at its middle, along its length,
// corners in one place joined (a seam); the second of two pieces on top of each other (a leaf's sides modelled apart)
// and slivers left out.
TEST(Dynamics_LeafPosesOfAMeshOfLeaves)
{
    std::vector<float3> positions;
    std::vector<u32> indices;
    // A leaf as a quad: its middle, the angle of its length over the ground, half its length and width.
    auto quad = [&](float3 middle, float angle, float halfLength, float halfWidth)
    {
        const float2 along(std::cos(angle), std::sin(angle));
        const float2 across(-along.y, along.x);
        const u32 base = u32(positions.size());
        for (const float2 k : {float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f), float2(-1.0f, 1.0f)})
        {
            const float2 p = along * (k.x * halfLength) + across * (k.y * halfWidth);
            positions.push_back(float3(middle.x + p.x, middle.y, middle.z + p.y));
        }
        indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    };
    quad(float3(1.0f, 0.0f, 2.0f), 0.3f, 0.05f, 0.02f);
    quad(float3(-1.0f, 0.5f, 0.0f), 1.2f, 0.04f, 0.025f);
    quad(float3(-1.0f, 0.5003f, 0.0f), 1.2f, 0.04f, 0.025f); // its underside
    quad(float3(3.0f, 0.0f, 3.0f), 0.0f, 0.004f, 0.002f);    // a sliver
    {
        // Two triangles that share their corners' places, not their vertices.
        const u32 base = u32(positions.size());
        positions.insert(positions.end(),
                         {float3(5.0f, 0.0f, 5.0f), float3(5.1f, 0.0f, 5.0f), float3(5.1f, 0.0f, 5.04f),
                          float3(5.0f, 0.0f, 5.0f), float3(5.1f, 0.0f, 5.04f), float3(5.0f, 0.0f, 5.04f)});
        indices.insert(indices.end(), {base, base + 1, base + 2, base + 3, base + 4, base + 5});
    }
    const float moved[3][4] = {{1.0f, 0.0f, 0.0f, 10.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, -2.0f}};
    const std::vector<renderer::LeafPose> poses = renderer::LeafPosesOf(positions, indices, moved);
    EXPECT(poses.size() == 3);
    auto expectPose = [&](float3 middle, float angle, float longest, float widest)
    {
        const float3 at = middle + float3(10.0f, 0.0f, -2.0f);
        const auto found =
            std::ranges::find_if(poses, [&](const renderer::LeafPose& p) { return length(p.position - at) < 0.002f; });
        EXPECT(found != poses.end());
        if (found != poses.end())
        {
            EXPECT(std::abs(dot(found->axis, float2(std::cos(angle), std::sin(angle)))) > 0.999f);
            EXPECT(std::abs(found->length - longest) < 1e-3f);
            EXPECT(std::abs(found->width - widest) < 1e-3f);
        }
    };
    expectPose(float3(1.0f, 0.0f, 2.0f), 0.3f, 0.1f, 0.04f);
    expectPose(float3(-1.0f, 0.5f, 0.0f), 1.2f, 0.08f, 0.05f);
    expectPose(float3(5.05f, 0.0f, 5.02f), 0.0f, 0.1f, 0.04f);
}

// Leaves placed at poses (PlaceLeaves) lie along them, as long as them, of kinds about as wide for their length,
// dropped from just above.
TEST(Dynamics_PlacedLeavesTakeTheirPoses)
{
    renderer::SceneDesc desc;
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    std::vector<float2> sizes;
    for (const u32 mesh : kinds.meshes)
    {
        const LeafShape s = renderer::LeafShapeOf(desc.meshes[mesh]);
        sizes.push_back(float2(2.0f * s.halfLength, 2.0f * s.halfWidth));
    }
    std::vector<renderer::LeafPose> poses;
    for (u32 i = 0; i < 60; ++i)
    {
        const float angle = 0.37f * float(i);
        renderer::LeafPose p;
        p.position = float3(0.5f * float(i), 1.0f, -0.25f * float(i));
        p.axis = float2(std::cos(angle), std::sin(angle));
        p.length = 0.06f + 0.001f * float(i);
        p.width = p.length * (0.3f + 0.01f * float(i));
        poses.push_back(p);
    }
    renderer::PlaceLeaves(desc, kinds, poses, 0.3f, 7u);
    const renderer::Dynamics& d = desc.dynamics;
    EXPECT(d.leafCount == poses.size() && d.dropped.size() == poses.size());
    EXPECT(std::ranges::all_of(d.reach, [](float r) { return r == 0.3f; }));
    for (u32 i = 0; i < d.leafCount; ++i)
    {
        const renderer::Instance& in = desc.instances[d.firstLeaf + i];
        const float3 at(in.transform[0][3], in.transform[1][3], in.transform[2][3]);
        const auto pose = std::ranges::find_if(poses, [&](const renderer::LeafPose& p)
                                               { return length(p.position + float3(0.0f, 0.05f, 0.0f) - at) < 1e-4f; });
        EXPECT(pose != poses.end());
        if (pose == poses.end())
        {
            continue;
        }
        const u32 kind = u32(std::ranges::find(kinds.meshes, in.mesh) - kinds.meshes.begin());
        const float3 x(in.transform[0][0], in.transform[1][0], in.transform[2][0]);
        const float scale = length(x);
        EXPECT(std::abs(dot(float2(x.x, x.z) / scale, pose->axis)) > 0.999f);
        EXPECT(std::abs(scale * sizes[kind].x - pose->length) < 1e-4f);
        float closest = 1e30f;
        for (const float2 s : sizes)
        {
            closest = std::min(closest, std::abs(std::log(s.y / s.x * pose->length / pose->width)));
        }
        const float apart = std::abs(std::log(sizes[kind].y / sizes[kind].x * pose->length / pose->width));
        EXPECT(apart < 0.2f || apart <= closest + 1e-5f);
    }
}

// Leaves stepped as DynamicsLeaves.hlsl steps them: `substeps` of the frame's `frameSeconds` each frame.
struct LeafRun
{
    World world;
    std::vector<LeafShape> shapes;
    std::vector<LeafState> leaves;
    renderer::Wind wind;
    renderer::WindClock clock;
    float density = 0.08f;
    float frameSeconds = 1.0f / 60.0f;
    u32 substeps = 4;
    u32 frame = 0;
    double time = 0.0;

    dynamics_cpu::LeafBody Body(u32 i) const
    {
        const LeafState& s = leaves[i];
        return dynamics_cpu::MakeLeafBody(shapes[s.flags >> kLeafShapeShift], s.scale, density, i);
    }

    // Colliders where they stand at the end of a frame (their velocities carry them through it), none by default.
    std::function<void(double, std::array<Collider, kMaxColliders>&)> colliders;

    void Step(u32 frames)
    {
        dynamics_cpu::gWorld = &world;
        for (u32 f = 0; f < frames; ++f)
        {
            ++frame;
            clock.Advance(wind, frameSeconds);
            time += frameSeconds;
            if (colliders)
            {
                colliders(time, world.colliders);
            }
            const WindData data = renderer::MakeWindData(wind, clock);
            for (u32 i = 0; i < u32(leaves.size()); ++i)
            {
                LeafState& s = leaves[i];
                const dynamics_cpu::LeafBody b = Body(i);
                if ((s.flags & kLeafPlace) != 0u)
                {
                    dynamics_cpu::LeafPlace(s, b);
                    continue;
                }
                dynamics_cpu::LeafFrameStep(s, b, data, substeps, frameSeconds / float(substeps), float(time), -10.0f);
                if ((s.flags & (kBodyAsleep | kBodyLost)) == kBodyAsleep && ((i + frame) & 31u) == 0u)
                {
                    dynamics_cpu::LeafReseat(s, b);
                }
            }
        }
        dynamics_cpu::gWorld = nullptr;
    }
};

// A leaf in the air at `p`, its upper side turned `tilt` radians about +x.
LeafState LeafAt(float3 p, float tilt, u32 shape)
{
    LeafState s{};
    s.position = p;
    s.scale = 1.0f;
    s.orientation = float4(std::sin(0.5f * tilt), 0.0f, 0.0f, std::cos(0.5f * tilt));
    s.flags = shape << kLeafShapeShift;
    return s;
}

float3 LeafNormal(const LeafState& s)
{
    return dynamics_cpu::QuatRotate(s.orientation, float3(0.0f, 1.0f, 0.0f));
}

} // namespace

TEST(Dynamics_LeafFallsGlidingAndSettlesFlat)
{
    LeafRun run;
    run.world = Floor(3.0f);
    run.shapes = LeafShapes();
    for (u32 i = 0; i < 16; ++i)
    {
        run.leaves.push_back(LeafAt(float3(0.0f, 1.5f, 0.0f), 0.3f + 0.17f * float(i), i));
    }
    // Free fall from 1.5 m takes 0.55 s: the air holds them up twice as long, and they glide from side to side.
    std::vector<float> landed(run.leaves.size(), 0.0f);
    float landedSum = 0.0f;
    float farthest = 0.0f;
    for (u32 f = 0; f < 600; ++f)
    {
        run.Step(1);
        for (size_t i = 0; i < run.leaves.size(); ++i)
        {
            const LeafState& s = run.leaves[i];
            if (landed[i] == 0.0f && s.position.y < 0.05f)
            {
                landed[i] = float(f + 1) / 60.0f;
                landedSum += landed[i];
                farthest = std::max(farthest, std::sqrt(s.position.x * s.position.x + s.position.z * s.position.z));
            }
        }
    }
    for (const float t : landed)
    {
        EXPECT(t > 0.85f);
    }
    EXPECT(landedSum / float(landed.size()) > 1.0f);
    EXPECT(farthest > 0.2f);
    run.Step(60 * 10);
    for (const LeafState& s : run.leaves)
    {
        const float3 n = LeafNormal(s);
        EXPECT((s.flags & kBodyAsleep) != 0u);
        EXPECT((s.flags & kBodyContact) != 0u);
        EXPECT(s.position.y > 0.0f && s.position.y < 0.04f);
        EXPECT(std::abs(n.y) > 0.9f); // flat, on either side
    }
}

TEST(Dynamics_DroppedLeavesComeToRestOnWhatTheyMeet)
{
    // Dropped onto the Cornell box's floor, its tall box and its sphere: those on the sphere's flanks slide off, and
    // after a few seconds every leaf sleeps on something (none hovers under the sphere's overhang).
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.5f, 0.2f}, 0.85f, 150, 1);
    LeafRun run;
    run.world = CornellWorld();
    std::vector<u32> shapeOfMesh(desc.meshes.size(), ~0u);
    for (u32 i = 0; i < desc.dynamics.leafCount; ++i)
    {
        const renderer::Instance& in = desc.instances[desc.dynamics.firstLeaf + i];
        if (shapeOfMesh[in.mesh] == ~0u)
        {
            shapeOfMesh[in.mesh] = u32(run.shapes.size());
            run.shapes.push_back(renderer::LeafShapeOf(desc.meshes[in.mesh]));
        }
        run.leaves.push_back(renderer::MakeLeafState(in.transform, shapeOfMesh[in.mesh], true));
    }
    run.Step(1);
    u32 onSphereFlanks = 0;
    for (const LeafState& s : run.leaves)
    {
        const float3 d = s.position - float3(0.4f, 0.35f, 0.3f);
        onSphereFlanks += dot(d, d) < 0.42f * 0.42f && d.y < 0.3f && (s.flags & kBodyAsleep) == 0u ? 1u : 0u;
    }
    EXPECT(onSphereFlanks > 0);
    run.Step(240);
    u32 awake = 0;
    u32 lost = 0;
    for (const LeafState& s : run.leaves)
    {
        awake += (s.flags & (kBodyAsleep | kBodyLost)) == 0u ? 1u : 0u;
        lost += (s.flags & kBodyLost) != 0u ? 1u : 0u;
        const float3 d = s.position - float3(0.4f, 0.35f, 0.3f);
        if ((s.flags & kBodyLost) == 0u && dot(d, d) < 0.45f * 0.45f)
        {
            // On the sphere only near its top.
            EXPECT(d.y > 0.25f || s.position.y < 0.05f);
        }
    }
    EXPECT(awake == 0);
    EXPECT(lost < 15); // those dropped beyond the floor's front edge
}

TEST(Dynamics_WindStirsLeavesOnlyAboveTheirThreshold)
{
    // A leaf lying on the ground stirs where the drag along it beats friction (LeafStirSpeed2), at the speed the wind
    // has where it lies (the profile's least, near the ground).
    LeafRun calm;
    calm.world = Floor(50.0f);
    calm.shapes = LeafShapes();
    float4 flat = float4(0.0f, 0.0f, 0.0f, 1.0f);
    for (u32 i = 0; i < 8; ++i)
    {
        LeafState s = LeafAt(float3(-20.0f + float(i), 0.0f, 0.0f), 0.0f, i);
        s.orientation = flat;
        s.flags |= kLeafPlace;
        calm.leaves.push_back(s);
    }
    calm.Step(1);
    float lowest = 1e9f;
    float highest = 0.0f;
    for (u32 i = 0; i < 8; ++i)
    {
        const float threshold = std::sqrt(dynamics_cpu::LeafStirSpeed2(calm.Body(i)));
        lowest = std::min(lowest, threshold);
        highest = std::max(highest, threshold);
    }
    const float atTheGround = 0.22f; // WindProfile's minimum
    LeafRun windy = calm;
    calm.wind.speed = 0.7f * lowest / atTheGround;
    calm.wind.gustiness = 0.0f;
    calm.wind.turbulence = 0.0f;
    windy.wind = calm.wind;
    windy.wind.speed = 2.5f * highest / atTheGround;
    const std::vector<LeafState> start = calm.leaves;
    calm.Step(180);
    windy.Step(180);
    for (size_t i = 0; i < start.size(); ++i)
    {
        const float3 still = calm.leaves[i].position - start[i].position;
        const float3 blown = windy.leaves[i].position - start[i].position;
        EXPECT(dot(still, still) < 1e-6f);
        EXPECT(blown.x > 0.3f); // downwind (heading 0: +x)
    }
}

TEST(Dynamics_FootKicksLeavesAsideAndLeavesTheRest)
{
    // A foot (a capsule) sweeping along z = 0 at a walk moves the leaves in its way and none half a metre aside.
    LeafRun run;
    run.world = Floor(5.0f);
    run.shapes = LeafShapes();
    for (u32 i = 0; i < 20; ++i)
    {
        for (const float z : {0.0f, 0.6f})
        {
            LeafState s = LeafAt(float3(-0.5f + 0.05f * float(i), 0.0f, z), 0.0f, i % 16u);
            s.flags |= kLeafPlace;
            run.leaves.push_back(s);
        }
    }
    run.Step(1);
    const std::vector<LeafState> start = run.leaves;
    const double startTime = run.time;
    run.colliders = [&](double time, std::array<Collider, kMaxColliders>& c)
    {
        const float x = -1.5f + 1.4f * float(time - startTime);
        c[0].a = float3(x - 0.09f, 0.045f, 0.0f);
        c[0].b = float3(x + 0.07f, 0.045f, 0.0f);
        c[0].radius = 0.045f;
        c[0].velocity = float3(1.4f, 0.0f, 0.0f);
    };
    run.Step(150);
    u32 kicked = 0;
    for (size_t i = 0; i < start.size(); ++i)
    {
        const float3 d = run.leaves[i].position - start[i].position;
        if (start[i].position.z == 0.0f)
        {
            kicked += dot(d, d) > 0.02f * 0.02f ? 1u : 0u;
        }
        else
        {
            EXPECT(dot(d, d) < 1e-6f);
        }
    }
    EXPECT(kicked >= 18);
}

TEST(Dynamics_BallBouncesRollsAndStops)
{
    World world = Floor(20.0f);
    dynamics_cpu::gWorld = &world;
    BallState s{};
    s.position = float3(0.0f, 1.0f, 0.0f);
    s.radius = 0.11f;
    s.velocity = float3(1.5f, 0.0f, 0.0f);
    s.orientation = float4(0.0f, 0.0f, 0.0f, 1.0f);
    const WindData calm = renderer::MakeWindData({}, {});
    float highest = 0.0f;
    bool bounced = false;
    bool rolled = false;
    u32 frames = 0;
    for (; frames < 60 * 20 && (s.flags & kBodyAsleep) == 0u; ++frames)
    {
        const float before = s.velocity.y;
        dynamics_cpu::BallFrameStep(s, 0.45f, calm, 4, 1.0f / 240.0f, -10.0f);
        bounced = bounced || (before < 0.0f && s.velocity.y > 0.0f);
        if (bounced && frames < 90)
        {
            highest = std::max(highest, s.position.y - s.radius);
        }
        // Rolling without slipping: the spin carries the contact point along with the ground.
        const float slip = std::abs(std::sqrt(s.velocity.x * s.velocity.x + s.velocity.z * s.velocity.z) -
                                    std::sqrt(s.spin.x * s.spin.x + s.spin.z * s.spin.z) * s.radius);
        rolled = rolled || ((s.flags & kBodyContact) != 0u && std::abs(s.velocity.x) > 0.3f && slip < 0.05f);
    }
    dynamics_cpu::gWorld = nullptr;
    // A drop from 0.89 m (its bottom) bounces back to about restitution^2 of it.
    EXPECT(highest > 0.15f && highest < 0.45f);
    EXPECT(rolled);
    EXPECT((s.flags & kBodyAsleep) != 0u);
    EXPECT(std::abs(s.position.y - s.radius) < 0.01f);
    EXPECT(s.position.x > 1.0f);
}

namespace
{

// A still sea at y = 0, flowing at `flow`, over a seabed 3 m down.
World Sea(float3 flow)
{
    World w;
    w.rects.push_back({float3(0.0f, -3.0f, 0.0f), float3(50.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, -50.0f)});
    w.water = [flow](float3, float, float& surface, float3& velocity, float3& normal)
    {
        surface = 0.0f;
        velocity = flow;
        normal = float3(0.0f, 1.0f, 0.0f);
        return true;
    };
    return w;
}

} // namespace

TEST(Dynamics_BallFloatsAtItsBuoyancyDepthAndDriftsWithTheWater)
{
    // A football (0.45 kg, 0.11 m) floats where the water it displaces weighs as much as it: a cap 3.8 cm deep.
    World world = Sea(float3(0.3f, 0.0f, -0.1f));
    dynamics_cpu::gWorld = &world;
    BallState s{};
    s.position = float3(0.0f, 1.0f, 0.0f);
    s.radius = 0.11f;
    s.orientation = float4(0.0f, 0.0f, 0.0f, 1.0f);
    const WindData calm = renderer::MakeWindData({}, {});
    float lowest = 1.0f;
    for (u32 frame = 0; frame < 60 * 20; ++frame)
    {
        dynamics_cpu::BallFrameStep(s, 0.45f, calm, 4, 1.0f / 240.0f, -10.0f);
        lowest = std::min(lowest, s.position.y);
    }
    dynamics_cpu::gWorld = nullptr;
    std::fprintf(stderr, "  centre %.4f m above the water (lowest %.3f), drifting at (%.4f, %.4f, %.4f) m/s\n",
                 s.position.y, lowest, s.velocity.x, s.velocity.y, s.velocity.z);
    EXPECT((s.flags & kBodyAfloat) != 0u);
    EXPECT((s.flags & (kBodyAsleep | kBodyLost)) == 0u);
    EXPECT(std::abs(s.position.y - (0.11f - 0.038f)) < 0.004f); // its centre above the water
    EXPECT(lowest > -0.25f);                                    // the fall from 1 m dips it under, not to the seabed
    // It drifts with the water, held back a little by the still air: the air's drag on the whole ball against the
    // water's on its wet cap, (1 - k) / k = sqrt(1.2 * 0.47 * pi r^2 / (1025 * 0.5 * pi h (2r - h))), k = 0.958.
    const float3 drift = float3(0.3f, 0.0f, -0.1f) * 0.958f;
    EXPECT(std::abs(s.velocity.x - drift.x) < 0.004f && std::abs(s.velocity.z - drift.z) < 0.004f);
    EXPECT(std::abs(s.velocity.y) < 0.01f);
}

TEST(Dynamics_BallImmersionFollowsTheWavesTangentPlane)
{
    World world = Sea(float3(0.f));
    dynamics_cpu::gWorld = &world;
    auto dropped = [&](float y, float3 up)
    {
        world.water = [up](float3, float, float& surface, float3& velocity, float3& normal)
        {
            surface = 0.f;
            velocity = float3(0.f);
            normal = up;
            return true;
        };
        BallState ball{};
        ball.position = float3(0.f, y, 0.f);
        ball.radius = 0.10f;
        ball.orientation = float4(0.f, 0.f, 0.f, 1.f);
        dynamics_cpu::BallSubstep(ball, 0.45f, renderer::MakeWindData({}, {}), 0.f, 1.f / 240.f);
        return ball;
    };
    // At 11 cm the bottom clears a horizontal surface. On a slope the plane is only 8.8 cm away.
    const float3 vertical(0.f, 1.f, 0.f);
    const auto dry = dropped(0.11f, vertical);
    const auto slope = dropped(0.11f, float3(0.6f, 0.8f, 0.f));
    const auto sameCap = dropped(0.088f, vertical);
    const auto folded = dropped(0.3f, float3(1.f, 0.f, 0.f));
    dynamics_cpu::gWorld = nullptr;
    EXPECT((dry.flags & kBodyAfloat) == 0u && (folded.flags & kBodyAfloat) == 0u);
    EXPECT((slope.flags & kBodyAfloat) != 0u && slope.velocity.y > dry.velocity.y);
    EXPECT(std::abs(slope.velocity.y - sameCap.velocity.y) < 1e-6f);
}

TEST(Dynamics_ReturningWaterLiftsAStrandedLeafInStillAir)
{
    LeafRun run;
    run.shapes = LeafShapes();
    run.world = Floor(8.f);
    u32 queries = 0;
    bool wet = true;
    run.world.water = [&](float3 p, float, float& surface, float3& flow, float3& normal)
    {
        ++queries;
        surface = 0.15f;
        flow = float3(0.3f, 0.f, 0.f);
        normal = float3(0.f, 1.f, 0.f);
        return wet && p.z < 0.f;
    };
    for (float z : {-1.f, 1.f})
    {
        LeafState s = LeafAt(float3(0.f, 1.f, z), 0.f, 0);
        s.flags |= kLeafPlace;
        run.leaves.push_back(s);
    }
    run.Step(1);
    EXPECT((run.leaves[0].flags & kBodyAfloat) != 0u);
    wet = false;
    run.Step(180);
    for (const auto& s : run.leaves)
        EXPECT((s.flags & (kBodyAsleep | kBodyContact | kBodyAfloat | kBodyLost)) == (kBodyAsleep | kBodyContact));
    const float x = run.leaves[0].position.x;
    const float3 dry = run.leaves[1].position;
    wet = true;
    queries = 0;
    run.Step(1);
    EXPECT(queries == run.substeps + 1u); // One per wet substep and one for the dry sleeper.
    run.Step(29);
    const auto& leaf = run.leaves[0];
    EXPECT((leaf.flags & (kBodyAsleep | kBodyContact | kBodyAfloat | kBodyLost)) == kBodyAfloat);
    EXPECT(leaf.position.y >= 0.15f && leaf.position.x > x + 0.05f && leaf.velocity.x > 0.1f);
    EXPECT((run.leaves[1].flags & kBodyAsleep) != 0u && run.leaves[1].position == dry);
}

TEST(Dynamics_ReturningWaterWakesAGroundedBall)
{
    World world = Floor(8.f);
    dynamics_cpu::gWorld = &world;
    BallState s{};
    s.radius = 0.11f;
    s.position = float3(0.f, s.radius, 0.f);
    s.orientation = float4(0.f, 0.f, 0.f, 1.f);
    const WindData calm = renderer::MakeWindData({}, {});
    auto step = [&] { dynamics_cpu::BallFrameStep(s, 0.45f, calm, 4, 1.f / 240.f, -10.f); };
    s.flags = kBodyAsleep | kBodyContact;
    s.still = dynamics_cpu::kBallSleepSeconds;
    u32 queries = 0;
    float level = -1.f;
    world.water = [&](float3, float, float& surface, float3& flow, float3& normal)
    {
        ++queries;
        surface = level;
        flow = float3(0.3f, 0.f, 0.f);
        normal = float3(0.f, 1.f, 0.f);
        return true;
    };
    step();
    EXPECT((s.flags & kBodyAsleep) != 0u);
    EXPECT(queries == 1u);
    queries = 0;
    level = 0.20f;
    step();
    EXPECT(queries == 4u); // The wake check is the first substep's query.
    EXPECT((s.flags & (kBodyAsleep | kBodyLost | kBodyAfloat)) == kBodyAfloat);
    EXPECT(s.velocity.y > 0.f && s.velocity.x > 0.f);
    dynamics_cpu::gWorld = nullptr;
}

TEST(Dynamics_LeavesFloatFlatAndDriftWithTheWaterAndTheWind)
{
    LeafRun run;
    run.world = Sea(float3(0.4f, 0.0f, 0.0f));
    run.shapes = LeafShapes();
    for (u32 i = 0; i < 16; ++i)
    {
        run.leaves.push_back(LeafAt(float3(0.0f, 1.0f, 0.1f * float(i)), 0.3f + 0.17f * float(i), i));
    }
    run.Step(60 * 8);
    for (u32 i = 0; i < u32(run.leaves.size()); ++i)
    {
        const LeafState& s = run.leaves[i];
        EXPECT((s.flags & kBodyAfloat) != 0u);
        EXPECT((s.flags & (kBodyAsleep | kBodyLost | kBodyContact)) == 0u);
        EXPECT(std::abs(s.position.y - 0.5f * run.Body(i).layer) < 1e-3f);
        EXPECT(std::abs(LeafNormal(s).y) > 0.98f);
        EXPECT(std::abs(s.velocity.x - 0.4f) < 0.01f && std::abs(s.velocity.z) < 0.01f);
    }
    // A wind of 8 m/s along +z adds kWindDrift of it (the air's speed a centimetre above the water, a little less).
    LeafRun windy = run;
    windy.wind = {.speed = 8.0f, .heading = 90.0f, .gustiness = 0.0f, .turbulence = 0.0f};
    windy.Step(60 * 4);
    for (const LeafState& s : windy.leaves)
    {
        EXPECT((s.flags & kBodyAfloat) != 0u);
        EXPECT(s.velocity.z > 0.05f && s.velocity.z < 0.03f * 8.0f + 0.01f);
        EXPECT(std::abs(s.velocity.x - 0.4f) < 0.02f);
    }
}

TEST(Dynamics_LeavesRideTheWaves)
{
    // A deep-water wave 20 m long and 0.3 m high (its amplitude): the leaves stay on its surface, tilt with it and
    // circle with the water at its crests and troughs, going nowhere on the whole.
    LeafRun run;
    run.world.rects.push_back({float3(0.0f, -30.0f, 0.0f), float3(80.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, -80.0f)});
    const float amplitude = 0.3f;
    const float k = 2.0f * std::numbers::pi_v<float> / 20.0f;
    const float omega = std::sqrt(9.81f * k);
    const double* now = &run.time;
    auto wave = [=](float3 p, double t, float& surface, float3& velocity, float3& normal)
    {
        const float phase = k * p.x - omega * float(t);
        surface = amplitude * std::cos(phase);
        velocity = float3(amplitude * omega * std::cos(phase), amplitude * omega * std::sin(phase), 0.0f);
        normal = normalize(float3(amplitude * k * std::sin(phase), 1.0f, 0.0f));
    };
    run.world.water = [=](float3 p, float back, float& surface, float3& velocity, float3& normal)
    {
        wave(p, *now - double(back), surface, velocity, normal);
        return true;
    };
    run.shapes = LeafShapes();
    for (u32 i = 0; i < 8; ++i)
    {
        run.leaves.push_back(LeafAt(float3(2.5f * float(i), 0.5f, 0.0f), 0.2f * float(i), i));
    }
    run.Step(60 * 3);
    std::vector<float3> start;
    for (const LeafState& s : run.leaves)
    {
        start.push_back(s.position);
    }
    float worst = 0.0f;
    float tilt = 1.0f;
    for (u32 f = 0; f < 60 * 12; ++f)
    {
        run.Step(1);
        for (u32 i = 0; i < u32(run.leaves.size()); ++i)
        {
            const LeafState& s = run.leaves[i];
            EXPECT((s.flags & kBodyAfloat) != 0u);
            float surface = 0.0f;
            float3 velocity;
            float3 normal;
            wave(s.position, run.time, surface, velocity, normal);
            worst = std::max(worst, std::abs(s.position.y - surface - 0.5f * run.Body(i).layer));
            tilt = std::min(tilt, std::abs(dot(LeafNormal(s), normal)));
        }
    }
    EXPECT(worst < 0.01f);
    EXPECT(tilt > 0.98f);
    for (u32 i = 0; i < u32(run.leaves.size()); ++i)
    {
        EXPECT(length(run.leaves[i].position - start[i]) < 1.0f);
    }
}

TEST(Wind_IsDivergenceFreeAndBlowsAtItsSpeed)
{
    renderer::Wind wind;
    wind.speed = 6.0f;
    wind.heading = 30.0f;
    renderer::WindClock clock;
    clock.Advance(wind, 12.5);
    const WindData w = renderer::MakeWindData(wind, clock);
    u32 seed = 12345u;
    auto random = [&]
    {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) * (1.0f / 16777216.0f);
    };
    // The eddies: no divergence (each mode's amplitude is across its wave).
    double divergence = 0.0;
    double gradient = 0.0;
    const float h = 1e-3f;
    for (u32 i = 0; i < 2000; ++i)
    {
        const float3 p(random() * 200.0f - 100.0f, random() * 10.0f, random() * 200.0f - 100.0f);
        const float3 dx =
            (dynamics_cpu::WindEddies(w, p + float3(h, 0, 0)) - dynamics_cpu::WindEddies(w, p - float3(h, 0, 0))) /
            (2.0f * h);
        const float3 dy =
            (dynamics_cpu::WindEddies(w, p + float3(0, h, 0)) - dynamics_cpu::WindEddies(w, p - float3(0, h, 0))) /
            (2.0f * h);
        const float3 dz =
            (dynamics_cpu::WindEddies(w, p + float3(0, 0, h)) - dynamics_cpu::WindEddies(w, p - float3(0, 0, h))) /
            (2.0f * h);
        divergence += double(dx.x + dy.y + dz.z) * double(dx.x + dy.y + dz.z);
        gradient += double(dot(dx, dx) + dot(dy, dy) + dot(dz, dz)) / 3.0;
    }
    EXPECT(std::sqrt(divergence / gradient) < 0.02);
    // At 2 m the mean blows along the heading at the speed asked for.
    float3 mean(0.0f);
    for (u32 i = 0; i < 4000; ++i)
    {
        const float3 p(random() * 400.0f - 200.0f, 2.0f, random() * 400.0f - 200.0f);
        mean += dynamics_cpu::WindVelocity(w, p, 2.0f) * (1.0f / 4000.0f);
    }
    const float heading = 30.0f * std::numbers::pi_v<float> / 180.0f;
    EXPECT(std::abs(std::sqrt(dot(mean, mean)) - 6.0f) < 0.9f);
    EXPECT(dot(normalize(mean), float3(std::cos(heading), 0.0f, std::sin(heading))) > 0.97f);
    EXPECT(std::abs(mean.y) < 0.3f);
    // It changes continuously: within a millisecond little (its smallest eddies pass a point some 15 times a second).
    renderer::WindClock later = clock;
    later.Advance(wind, 1e-3);
    const WindData next = renderer::MakeWindData(wind, later);
    for (u32 i = 0; i < 200; ++i)
    {
        const float3 p(random() * 100.0f, 1.0f, random() * 100.0f);
        const float3 change = dynamics_cpu::WindVelocity(next, p, 1.0f) - dynamics_cpu::WindVelocity(w, p, 1.0f);
        EXPECT(dot(change, change) < 0.15f * 0.15f);
    }
}

TEST(Dynamics_DetailGridMarksAroundBodies)
{
    // A box round the points and its margin, in cells of 0.25 m, and levels halving down to a single cell; a point
    // sets its cell and the 26 around it at every level, and nothing beyond.
    const float3 points[] = {float3(1.0f, 0.0f, 2.0f), float3(3.0f, 0.5f, -1.0f)};
    std::vector<u32> grid = renderer::BuildDetailGrid(points, 0.25f, float3(2.0f, 1.0f, 2.0f));
    const float3 origin(asfloat(grid[0]), asfloat(grid[1]), asfloat(grid[2]));
    const float cell = asfloat(grid[3]);
    const u32 n[3] = {grid[4], grid[5], grid[6]};
    const u32 levels = grid[7];
    EXPECT(std::abs(origin.x + 1.0f) < 1e-5f && std::abs(origin.y + 1.0f) < 1e-5f && std::abs(origin.z + 3.0f) < 1e-5f);
    EXPECT(cell == 0.25f && n[0] == 25 && n[1] == 11 && n[2] == 29);
    EXPECT(levels == 6); // 29, 15, 8, 4, 2, 1 along z
    EXPECT(grid.size() == grid[8 + levels - 1] + 1);
    auto bit = [&](u32 level, float3 p)
    {
        const float scale = 1.0f / (cell * float(1u << level));
        const u32 nx = (n[0] + (1u << level) - 1) >> level;
        const u32 ny = (n[1] + (1u << level) - 1) >> level;
        const u32 index =
            u32((p.x - origin.x) * scale) + nx * (u32((p.y - origin.y) * scale) + ny * u32((p.z - origin.z) * scale));
        return (grid[grid[8 + level] + (index >> 5)] >> (index & 31u)) & 1u;
    };
    for (u32 level = 0; level < levels; ++level)
    {
        EXPECT(bit(level, points[0]) == 1u && bit(level, points[1]) == 1u);
    }
    const float3 p = points[0] + float3(0.1f, 0.1f, 0.1f); // within its cell, 0.1 m from the corner
    EXPECT(bit(0, p + float3(0.25f, 0.0f, -0.25f)) == 1u);
    EXPECT(bit(0, p + float3(0.0f, -0.25f, 0.0f)) == 1u);
    EXPECT(bit(0, p + float3(0.5f, 0.0f, 0.0f)) == 0u);
    EXPECT(bit(0, p + float3(0.0f, 0.0f, -0.5f)) == 0u);
    u32 set = 0;
    for (u32 i = grid[8]; i < grid[9]; ++i)
    {
        set += u32(std::popcount(grid[i]));
    }
    EXPECT(set == 2 * 27);

    // Marking again sets nothing new; a new place sets its cells; outside the grid, nothing.
    EXPECT(renderer::MarkDetailGrid(grid, points[0]) == 0);
    EXPECT(renderer::MarkDetailGrid(grid, points[0] + float3(1.0f, 0.0f, 0.0f)) > 27);
    EXPECT(bit(0, points[0] + float3(1.0f, 0.0f, 0.0f)) == 1u);
    EXPECT(renderer::MarkDetailGrid(grid, float3(0.0f, 5.0f, 0.0f)) == 0);
}

TEST(Dynamics_DroppedLeavesLandOnlyWithinTheirReach)
{
    // Dropped 1 m over a floor, a leaf looking down 2 m lands on it; one looking down half a metre is lost (scattered
    // past a ledge, it would have fallen to whatever lies below).
    LeafRun run;
    run.world = Floor(3.0f);
    run.shapes = LeafShapes();
    const float transform[3][4] = {{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f, 0.0f}};
    run.leaves.push_back(renderer::MakeLeafState(transform, 0, true, 2.0f));
    run.leaves.push_back(renderer::MakeLeafState(transform, 1, true, 0.5f));
    run.leaves.push_back(renderer::MakeLeafState(transform, 2, true));
    run.Step(1);
    EXPECT((run.leaves[0].flags & (kLeafPlace | kBodyLost)) == 0u);
    EXPECT(run.leaves[0].position.y < 0.05f);
    EXPECT((run.leaves[1].flags & kBodyLost) != 0u);
    EXPECT((run.leaves[2].flags & (kLeafPlace | kBodyLost)) == 0u); // the default reach: 200 m
    run.Step(240);
    EXPECT((run.leaves[0].flags & kBodyAsleep) != 0u && run.leaves[0].position.y < 0.04f);
}

// In still air leaves dropped on a grate come to rest on its bars or under it, none lost in its openings. (Leaves
// jolting on the spot in still air, as on Zorah's drains: Dynamics_LeavesComeToRestInAGrooveInStillAir.)
TEST(Dynamics_LeavesSettleOnAGrateInStillAir)
{
    LeafRun run;
    run.world = Floor(3.0f);
    // Bars 8 mm wide, 25 mm apart (17 mm openings), their tops 8 cm over the floor.
    for (int k = -8; k <= 8; ++k)
    {
        run.world.boxes.push_back({float3(0.025f * float(k), 0.07f, 0.0f), float3(0.004f, 0.01f, 0.25f), 0.0f});
    }
    run.shapes = LeafShapes();
    for (u32 i = 0; i < 48; ++i)
    {
        const float a = 2.399963f * float(i); // a golden-angle spiral over the grate
        const float r = 0.15f * std::sqrt(float(i) / 48.0f);
        run.leaves.push_back(LeafAt(float3(r * std::cos(a), 0.4f + 0.01f * float(i), r * std::sin(a)), 0.4f * float(i),
                                    i % u32(run.shapes.size())));
    }
    run.Step(60 * 10);
    u32 onBars = 0;
    for (const LeafState& s : run.leaves)
    {
        EXPECT((s.flags & kBodyAsleep) != 0u);
        EXPECT((s.flags & kBodyLost) == 0u);
        onBars += s.position.y > 0.075f ? 1u : 0u;
    }
    // Half of them bridge the openings; the others came down turned along a slot, where the rays from their middle
    // and two points either side of it passed between the bars (docs/architecture.md §8.28, Limits).
    EXPECT(onBars >= run.leaves.size() / 3);
}

// In still air leaves dropped into a steep, narrow groove (faces leaning 69 degrees, 1 cm apart at the bottom) come to
// rest: wedged across it, they jolted from face to face, never slow for half a second (three of sixteen, before a
// jolt that slow stopped ending their rest).
TEST(Dynamics_LeavesComeToRestInAGrooveInStillAir)
{
    LeafRun run;
    const float angle = 1.2f;
    const float width = 0.01f;
    const float height = 0.1f;
    const float run2 = 0.5f * height / std::tan(angle); // half the faces' horizontal run
    run.world.rects.push_back({float3(-0.5f * width - run2, 0.5f * height, 0.0f), float3(-run2, 0.5f * height, 0.0f),
                               float3(0.0f, 0.0f, 0.5f)});
    run.world.rects.push_back({float3(0.5f * width + run2, 0.5f * height, 0.0f), float3(run2, 0.5f * height, 0.0f),
                               float3(0.0f, 0.0f, 0.5f)});
    run.world.rects.push_back({float3(0.0f), float3(0.5f * width, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.5f)});
    run.shapes = LeafShapes();
    for (u32 i = 0; i < 16; ++i)
    {
        run.leaves.push_back(
            LeafAt(float3(0.002f * float(i) - 0.015f, 0.3f, -0.3f + 0.04f * float(i)), 0.4f * float(i), i));
    }
    run.Step(60 * 10);
    for (const LeafState& s : run.leaves)
    {
        EXPECT((s.flags & (kBodyAsleep | kBodyLost)) == kBodyAsleep);
        // In it, or across its mouth (a cupped leaf upside down: its middle some centimetres over its rim).
        EXPECT(s.position.y > 0.0f && s.position.y < height + 0.06f);
    }
}

// A leaf falling into what the scene leaves empty (through a gap, off its edge) is lost once it has been in the air for
// a few seconds with no ground within 30 m below it; one falling from high over the ground lands.
TEST(Dynamics_LeafFallingIntoTheVoidIsLost)
{
    LeafRun run;
    run.world = Floor(3.0f);
    run.world.rects[0].centre = float3(0.0f, -8.0f, 0.0f); // above the scene's bottom, -10 m (LeafRun)
    run.shapes = LeafShapes();
    run.leaves.push_back(LeafAt(float3(0.0f, 0.0f, 0.0f), 0.3f, 0));  // 8 m over the floor: some 7 s in the air
    run.leaves.push_back(LeafAt(float3(10.0f, 0.0f, 0.0f), 0.3f, 1)); // over nothing
    run.Step(60 * 5);
    EXPECT((run.leaves[0].flags & kBodyLost) == 0u);
    EXPECT((run.leaves[1].flags & kBodyLost) != 0u);
    EXPECT(run.leaves[1].position.y > -10.0f); // lost before the scene's bottom
    run.Step(60 * 20);
    EXPECT((run.leaves[0].flags & (kBodyAsleep | kBodyLost)) == kBodyAsleep);
    EXPECT(run.leaves[0].position.y < -7.9f);
}

TEST(Dynamics_PassesRecordOnTheNullDevice)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.5f, 0.0f}, 0.8f, 100, 3);
    renderer::AddBalls(desc, 2);
    desc.dynamics.wind.speed = 5.0f;
    desc.dynamics.walker = true;
    EXPECT(renderer::Validate(desc).empty());
    {
        renderer::Scene scene(*device, std::move(desc));
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::FrameRunner runner(*device, tasks, {.width = 64, .height = 32, .captureCommands = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        const renderer::Camera camera = scene.Desc().camera;
        const u64 motion = scene.Get().motionVersion;
        EXPECT(scene.Throw(float3(0.0f, 1.0f, 2.0f), float3(0.0f, 1.0f, -3.0f), 0.11f));
        // The Null device's readbacks hold zeros, as if everything had come to rest: once they arrive, the wind
        // still steps the leaves every frame, but nothing builds the TLAS again or restarts an accumulation.
        u64 settled = 0;
        for (u32 frame = 0; frame < 10; ++frame)
        {
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
            EXPECT(airtest::CountLines(result.commands, "Dynamics.Bodies") > 0);
            EXPECT(airtest::CountLines(result.commands, "Dynamics.Leaves") > 0);
            if (frame == 0)
            {
                EXPECT(airtest::CountLines(result.commands, "Dynamics.BuildTlas") > 0);
                EXPECT(scene.Get().motionVersion > motion);
            }
            if (frame == 6)
            {
                settled = scene.Get().motionVersion;
            }
            if (frame > 6)
            {
                EXPECT(airtest::CountLines(result.commands, "Dynamics.BuildTlas") == 0);
                EXPECT(scene.Get().motionVersion == settled);
            }
        }
        EXPECT(scene.GetDynamicsStats().simulated);
        EXPECT(scene.GetDynamicsStats().leaves == 100);
    }
    device->WaitIdle();
}

// Frames that move bodies change transforms, never which instances the TLAS holds (a hidden body keeps its BLAS, its
// mask 0): they refit the TLAS between builds anew (ClusterSettings::tlasRefits), at most that many in a row, each of
// as many instances as the build before it (which the Null device checks).
TEST(Dynamics_MovingBodiesRefitTheTlasOnNull)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.5f, 0.0f}, 0.8f, 100, 3);
    renderer::AddBalls(desc, 2);
    desc.dynamics.wind.speed = 5.0f;
    EXPECT(renderer::Validate(desc).empty());
    for (const u32 refits : {0u, 2u})
    {
        renderer::Scene scene(*device, desc, renderer::ClusterSettings{.tlasRefits = refits});
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::FrameRunner runner(*device, tasks, {.width = 64, .height = 32, .captureCommands = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        EXPECT(scene.Throw(float3(0.0f, 1.0f, 2.0f), float3(0.0f, 1.0f, -3.0f), 0.11f));
        std::string builds;
        for (u32 frame = 0; frame < 8; ++frame)
        {
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
            EXPECT(result.validationErrors.empty());
            builds += airtest::TlasBuilds(result.commands);
        }
        EXPECT(builds.size() >= 4 && builds[0] == 'B');
        if (refits == 0)
        {
            EXPECT(builds.find('R') == std::string::npos);
        }
        else
        {
            EXPECT(builds.starts_with("BRRB") && builds.find("RRR") == std::string::npos);
        }
    }
    device->WaitIdle();
}

TEST(Scene_ValidatesItsDynamics)
{
    renderer::SceneDesc good = scenes::MakeCornellBox();
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(good);
    renderer::ScatterLeaves(good, kinds, {0.0f, 1.0f, 0.0f}, 0.5f, 10, 1);
    renderer::AddBalls(good, 1);
    EXPECT(renderer::Validate(good).empty());

    renderer::SceneDesc overlap = good;
    overlap.dynamics.firstBall = overlap.dynamics.firstLeaf + 3;
    EXPECT(!renderer::Validate(overlap).empty());

    renderer::SceneDesc beyond = good;
    beyond.dynamics.leafCount += 50;
    EXPECT(!renderer::Validate(beyond).empty());

    renderer::SceneDesc unsorted = good;
    std::swap(unsorted.dynamics.dropped[0], unsorted.dynamics.dropped[1]);
    EXPECT(!renderer::Validate(unsorted).empty());

    renderer::SceneDesc stretched = good;
    stretched.instances[stretched.dynamics.firstLeaf + 2].transform[1][1] *= 2.0f;
    EXPECT(!renderer::Validate(stretched).empty());

    renderer::SceneDesc tooManyBalls = good;
    tooManyBalls.dynamics.ballCount = kMaxBalls + 1;
    EXPECT(!renderer::Validate(tooManyBalls).empty());

    renderer::SceneDesc storm = good;
    storm.dynamics.wind.speed = 100.0f;
    EXPECT(!renderer::Validate(storm).empty());

    renderer::SceneDesc reached = good;
    reached.dynamics.reach.assign(reached.dynamics.dropped.size(), 1.0f);
    EXPECT(renderer::Validate(reached).empty());
    reached.dynamics.reach[1] = 0.0f;
    EXPECT(!renderer::Validate(reached).empty());
    reached.dynamics.reach.assign(reached.dynamics.dropped.size() + 1, 1.0f);
    EXPECT(!renderer::Validate(reached).empty());

    // The balls hidden until thrown do not count in the bounds.
    float3 lo;
    float3 hi;
    renderer::SceneBounds(good, lo, hi);
    EXPECT(lo.y > -0.5f);
}
