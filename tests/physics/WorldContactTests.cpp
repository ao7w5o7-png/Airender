#include "TestFramework.h"

#include "air/core/TaskSystem.h"
#include "air/physics/World.h"

#include <cmath>
#include <vector>

using namespace air;
using namespace air::physics;

namespace
{
bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}

BodyId AddSlab(World& world, Vec3 centre, Vec3 halfExtents, Quat orientation = {}, Surface surface = Surface::Concrete,
               float friction = -1.0f, float restitution = -1.0f)
{
    BodyDesc desc;
    desc.shape = MakeBox(halfExtents, surface);
    desc.pose = {centre, orientation};
    desc.motion = Motion::Static;
    desc.layer = Layer::Static;
    desc.friction = friction;
    desc.restitution = restitution;
    return world.CreateBody(desc);
}

// A square sheet of two triangles in the plane y = height, solid from above.
ShapeRef MakeFloorMesh(float halfSize, float height, Surface surface)
{
    const Vec3 vertices[4] = {{-halfSize, height, -halfSize},
                              {halfSize, height, -halfSize},
                              {halfSize, height, halfSize},
                              {-halfSize, height, halfSize}};
    // Cross(v1 - v0, v2 - v0) points up: (0, 0, 1) x (1, 0, 0) = (0, 1, 0).
    const u32 indices[6] = {0, 3, 2, 0, 2, 1};
    MeshDesc desc;
    desc.vertices = vertices;
    desc.indices = indices;
    desc.surface = surface;
    return MakeMesh(desc);
}
} // namespace

TEST(World_AStackOfTenBoxesStaysPutAndSleeps)
{
    World world;
    AddSlab(world, {0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f});
    const ShapeRef crate = MakeBox({0.5f, 0.5f, 0.5f}, Surface::Wood);
    std::vector<BodyId> boxes;
    for (int i = 0; i < 10; ++i)
    {
        BodyDesc desc;
        desc.shape = crate; // one shape, ten bodies
        desc.pose.position = {0.0f, 0.5f + float(i) * 1.0f, 0.0f};
        desc.density = 500.0f;
        boxes.push_back(world.CreateBody(desc));
    }
    float highest = 0.0f; // how far any box strays sideways while the stack settles
    for (int i = 0; i < 600; ++i)
    {
        world.Step();
        for (const BodyId box : boxes)
        {
            const Vec3 p = world.BodyPose(box).position;
            highest = std::max(highest, std::sqrt(p.x * p.x + p.z * p.z));
        }
    }
    EXPECT(highest < 0.005f);
    for (int i = 0; i < 10; ++i)
    {
        const Pose pose = world.BodyPose(boxes[size_t(i)]);
        EXPECT(Near(pose.position.y, 0.5f + float(i), 0.01f));
        EXPECT(Rotate(pose.orientation, kUp).y > 0.9999f);
        EXPECT(world.IsAsleep(boxes[size_t(i)]));
    }
    EXPECT(world.AwakeCount() == 0);
}

TEST(World_FrictionHoldsBelowItsAngleAndSlidesAbove)
{
    // Friction 0.5 between the two: the box holds on a slope up to atan(0.5) = 26.6 degrees.
    for (const float degrees : {20.0f, 33.0f})
    {
        World world;
        const float angle = degrees * 3.14159265f / 180.0f;
        const Quat tilt = FromAxisAngle(kForward, angle); // about z: the slab's top falls towards -x
        AddSlab(world, {0.0f, 0.0f, 0.0f}, {30.0f, 0.5f, 5.0f}, tilt, Surface::Concrete, 0.5f, 0.0f);
        BodyDesc desc;
        desc.shape = MakeBox({0.5f, 0.25f, 0.5f});
        // Resting on the slab's top: its centre 0.75 m along the slab's normal.
        desc.pose = {Rotate(tilt, {0.0f, 0.75f, 0.0f}), tilt};
        desc.friction = 0.5f;
        desc.restitution = 0.0f;
        desc.mass = 50.0f;
        const BodyId box = world.CreateBody(desc);
        const Vec3 start = world.BodyPose(box).position;
        for (int i = 0; i < 120; ++i)
        {
            world.Step();
        }
        const float moved = Length(world.BodyPose(box).position - start);
        if (degrees < 26.0f)
        {
            EXPECT(moved < 0.005f);
            EXPECT(world.IsAsleep(box));
        }
        else
        {
            // Down the slope at g (sin a - mu cos a) = 1.23 m/s^2: 2.46 m in two seconds.
            const float expected = 0.5f * 9.80665f * (std::sin(angle) - 0.5f * std::cos(angle)) * 4.0f;
            EXPECT(Near(moved, expected, 0.05f * expected));
        }
    }
}

TEST(World_ASlidingBoxStopsWhereFrictionSays)
{
    // Surfaces give the friction: wood (0.5) on tarmac (0.8) is 0.632, on snow (0.1) 0.224.
    for (const Surface ground : {Surface::Tarmac, Surface::Snow})
    {
        World world;
        AddSlab(world, {0.0f, -0.5f, 0.0f}, {60.0f, 0.5f, 5.0f}, {}, ground);
        BodyDesc desc;
        desc.shape = MakeBox({0.5f, 0.25f, 0.5f}, Surface::Wood);
        desc.pose.position = {-50.0f, 0.25f, 0.0f};
        desc.velocity = {6.0f, 0.0f, 0.0f};
        desc.mass = 40.0f;
        const BodyId box = world.CreateBody(desc);
        for (int i = 0; i < 600 && !world.IsAsleep(box); ++i)
        {
            world.Step();
        }
        EXPECT(world.IsAsleep(box));
        const float mu = std::sqrt(0.5f * ContactOf(ground).friction);
        const float expected = 36.0f / (2.0f * mu * 9.80665f); // v^2 / (2 mu g): 2.90 m and 8.21 m
        const float slid = world.BodyPose(box).position.x + 50.0f;
        EXPECT(Near(slid, expected, 0.03f * expected));
    }
}

TEST(World_RestitutionGivesBackItsShareOfTheSpeed)
{
    World world;
    AddSlab(world, {0.0f, -0.5f, 0.0f}, {5.0f, 0.5f, 5.0f}, {}, Surface::Concrete, 0.5f, 0.0f);
    BodyDesc desc;
    desc.shape = MakeSphere(0.25f);
    desc.pose.position = {0.0f, 2.25f, 0.0f}; // its lowest point 2 m up
    desc.restitution = 0.6f;                  // the larger of the two counts
    desc.mass = 2.0f;
    const BodyId ball = world.CreateBody(desc);
    bool touched = false;
    float apex = 0.0f;
    for (int i = 0; i < 120; ++i)
    {
        world.Step();
        const float bottom = world.BodyPose(ball).position.y - 0.25f;
        touched = touched || !world.Contacts().empty();
        if (touched)
        {
            apex = std::max(apex, bottom);
        }
    }
    // It leaves at 0.6 of the speed it came with: 0.36 of the height.
    EXPECT(touched);
    EXPECT(Near(apex, 0.36f * 2.0f, 0.05f));
}

TEST(World_NothingTunnelsAtAHundredMetresASecond)
{
    // A ball 0.2 m across covers 0.42 m in a substep at 100 m/s; the ground has no thickness at all.
    constexpr u32 kSize = 33;
    std::vector<float> heights(kSize * kSize);
    for (u32 j = 0; j < kSize; ++j)
    {
        for (u32 i = 0; i < kSize; ++i)
        {
            heights[j * kSize + i] = 0.5f * std::sin(0.4f * float(i)) + 0.3f * std::cos(0.3f * float(j));
        }
    }
    HeightFieldDesc field;
    field.size = kSize;
    field.spacing = 1.0f;
    field.heights = heights;
    const ShapeRef terrain = MakeHeightField(field);
    EXPECT(bool(terrain));
    for (int kind = 0; kind < 2; ++kind)
    {
        World world;
        BodyDesc ground;
        ground.motion = Motion::Static;
        ground.layer = Layer::Static;
        if (kind == 0)
        {
            ground.shape = terrain;
            ground.pose.position = {-16.0f, 0.0f, -16.0f};
        }
        else
        {
            ground.shape = MakeFloorMesh(16.0f, 0.0f, Surface::Tarmac);
        }
        world.CreateBody(ground);
        // Straight down, at a slant, and a crate-sized box for good measure.
        std::vector<BodyId> bodies;
        const Vec3 velocities[3] = {{0.0f, -100.0f, 0.0f}, {30.0f, -95.4f, 0.0f}, {0.0f, -100.0f, 0.0f}};
        for (int i = 0; i < 3; ++i)
        {
            BodyDesc desc;
            desc.shape = i < 2 ? MakeSphere(0.1f, Surface::Metal) : MakeBox({0.4f, 0.4f, 0.4f}, Surface::Wood);
            desc.pose.position = {-8.0f + 4.0f * float(i), 30.0f, 2.5f * float(i)};
            desc.velocity = velocities[i];
            desc.density = 800.0f;
            bodies.push_back(world.CreateBody(desc));
        }
        // Over the ground's footprint nothing gets below its lowest point (-0.8 m for the field, 0 for the
        // sheet), and the ground stays under each body: a ray down from it finds the ground.
        float lowest = 1e9f;
        int under = 0;
        for (int i = 0; i < 120; ++i)
        {
            world.Step();
            for (const BodyId body : bodies)
            {
                const Vec3 position = world.BodyPose(body).position;
                if (std::abs(position.x) < 15.0f && std::abs(position.z) < 15.0f)
                {
                    Hit hit;
                    lowest = std::min(lowest, position.y);
                    under += world.CastRay(position, -kUp, 100.0f, {MaskOf(Layer::Static), {}}, hit) ? 0 : 1;
                }
            }
        }
        EXPECT(lowest > (kind == 0 ? -0.8f : 0.0f));
        EXPECT(under == 0);
    }
}

TEST(World_WithoutTheSweepTheSameBallGoesThrough)
{
    // The control of the test above: what Sweep::Auto is for.
    World world;
    BodyDesc ground;
    ground.shape = MakeFloorMesh(16.0f, 0.0f, Surface::Tarmac);
    ground.motion = Motion::Static;
    ground.layer = Layer::Static;
    world.CreateBody(ground);
    BodyDesc desc;
    desc.shape = MakeSphere(0.1f, Surface::Metal);
    desc.pose.position = {0.0f, 30.0f, 0.0f};
    desc.velocity = {0.0f, -100.0f, 0.0f};
    desc.sweep = Sweep::Never;
    const BodyId ball = world.CreateBody(desc);
    for (int i = 0; i < 60; ++i)
    {
        world.Step();
    }
    EXPECT(world.BodyPose(ball).position.y < -10.0f);
}

TEST(World_TwoRunsAgreeInEveryBit)
{
    const auto run = [](std::vector<u64>& hashes, TaskSystem* tasks)
    {
        World world({.tasks = tasks});
        AddSlab(world, {0.0f, -0.5f, 0.0f}, {30.0f, 0.5f, 30.0f}, {}, Surface::Tarmac);
        const ShapeRef shapes[3] = {MakeBox({0.3f, 0.2f, 0.4f}, Surface::Wood), MakeSphere(0.25f, Surface::Metal),
                                    MakeCapsule(0.3f, 0.15f, Surface::Wood)};
        u32 seed = 12345u;
        const auto random = [&]()
        {
            seed = seed * 1664525u + 1013904223u;
            return float(seed >> 8) / float(1u << 24);
        };
        std::vector<BodyId> bodies;
        for (int i = 0; i < 60; ++i)
        {
            BodyDesc desc;
            desc.shape = shapes[i % 3];
            desc.pose.position = {4.0f * random() - 2.0f, 1.0f + 0.7f * float(i), 4.0f * random() - 2.0f};
            desc.pose.orientation = Normalize(Quat{random() - 0.5f, random() - 0.5f, random() - 0.5f, 1.0f});
            desc.velocity = {2.0f * random() - 1.0f, 0.0f, 2.0f * random() - 1.0f};
            bodies.push_back(world.CreateBody(desc));
        }
        for (int i = 0; i < 240; ++i)
        {
            if (i == 100)
            {
                world.AddImpulse(bodies[7], {300.0f, 200.0f, -100.0f}, world.BodyPose(bodies[7]).position + kUp * 0.1f);
                world.DestroyBody(bodies[11]);
            }
            if (i >= 120 && i < 150)
            {
                world.AddForce(bodies[20], {0.0f, 900.0f, 0.0f});
            }
            world.Step();
            hashes.push_back(world.StateHash());
        }
    };
    TaskSystem workers(3);
    std::vector<u64> first, second, parallel;
    run(first, nullptr);
    run(second, nullptr);
    run(parallel, &workers);
    EXPECT(first.size() == 240 && first == second && first == parallel);
    // And the hash does tell runs apart: the pile moves from step to step.
    EXPECT(first[10] != first[11] && first[100] != first[101]);
}
