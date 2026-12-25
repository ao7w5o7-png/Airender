// The particles that are bodies (docs/architecture.md §8.44): the step of a chunk (shader/ChunkStep.hlsli, on the CPU),
// their slots and births (ParticleSchedule), the instances a scene gives them (Bodies.h), and their passes (Null
// backend). The leaves' step has its tests in DynamicsTests.cpp.

#include "../src/renderer/src/Bodies.h"
#include "../src/renderer/src/DynamicScene.h"
#include "../src/renderer/src/ParticleSchedule.h"
#include "BodyWorld.h"
#include "TestHelpers.h"

#include "air/renderer/Glass.h"
#include "air/renderer/SceneFiles.h"

#include <algorithm>
#include <cmath>
#include <numbers>

using namespace air;

namespace
{

using namespace air::hlsl;
using namespace dynamics_cpu;
using renderer::ParticleBody;
using renderer::ParticleEmitter;
using renderer::ParticleLook;
using renderer::Particles;
using renderer::ParticleSchedule;
using renderer::ParticleTables;

constexpr float kFrame = 1.0f / 60.0f;

// An emitter of chunks that meet the scene, in still air.
ParticleEmitter Chunks()
{
    ParticleEmitter e;
    e.name = "Chunks";
    e.look = ParticleLook::Mesh;
    e.body = ParticleBody::Chunk;
    e.meshes = {{.mesh = 0, .material = 0}};
    e.collide = true;
    e.lifetime = 0.0f;
    e.capacity = 8;
    e.size = 1.0f;
    e.drag = 0.0f;
    e.dragSquared = 0.0f;
    e.bounce = 0.3f;
    e.friction = 0.6f;
    return e;
}

// An emitter as the GPU has it.
ParticleEmitterData DataOf(const ParticleEmitter& e)
{
    ParticleSchedule schedule;
    schedule.Set({.emitters = {e}});
    schedule.Step(kFrame);
    ParticleTables tables;
    schedule.MakeTables({}, {}, false, tables);
    return tables.emitters.at(0);
}

// One chunk in a world.
struct Fall
{
    World world;
    ParticleEmitterData e;
    ChunkBody body;
    BodyState s{};
    WindData wind{};
    float age = 0.0f;
    float struck = 0.0f; // the last frame's fastest strike
    float3 against{};
    u32 frame = 0;

    Fall(const ParticleEmitter& emitter, float3 halves) : e(DataOf(emitter))
    {
        BodyShape shape{};
        shape.halfExtent = halves;
        body = MakeChunkBody(shape, 1.0f, 600.0f);
        s.scale = 1.0f;
        s.orientation = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    void AddFloor(float y = 0.0f, float half = 50.0f)
    {
        world.rects.push_back({float3(0.0f, y, 0.0f), float3(half, 0.0f, 0.0f), float3(0.0f, 0.0f, half)});
    }
    void Turn(float3 axis, float angle)
    {
        const float3 n = normalize(axis) * std::sin(0.5f * angle);
        s.orientation = float4(n.x, n.y, n.z, std::cos(0.5f * angle));
    }
    void Step(float dt = kFrame)
    {
        gWorld = &world;
        age += dt;
        ChunkFrameStep(s, body, e, wind, age, dt, -100.0f, ++frame, struck, against);
    }
    bool Asleep() const { return (s.flags & kBodyAsleep) != 0u; }
    // Over its mass: of its height, its motion and its spin.
    float Energy() const
    {
        const ChunkAxes a = MakeChunkAxes(s.orientation);
        const float3 own(dot(a.x, s.spin), dot(a.y, s.spin), dot(a.z, s.spin));
        return e.gravity * s.position.y + 0.5f * dot(s.velocity, s.velocity) +
               0.5f * dot(own * own, float3(1.0f) / body.turns);
    }
    // How far its lowest corner is above y = 0.
    float Clearance() const
    {
        return s.position.y - ChunkExtent(body, MakeChunkAxes(s.orientation), float3(0.0f, 1.0f, 0.0f));
    }
};

// Dropped turned from a metre, a chunk strikes the ground, leaves it again slower, and lies down on a side: asleep, its
// middle as high as that side is thick by half, and from then on not a bit of it changes. It never gains energy and
// never sinks into the ground.
TEST(Bodies_AChunkFallsBouncesAndComesToRest)
{
    const float3 halves(0.12f, 0.05f, 0.08f);
    for (u32 n = 0; n < 24; ++n)
    {
        Fall fall(Chunks(), halves);
        fall.AddFloor();
        fall.s.position = float3(0.0f, 1.0f, 0.0f);
        fall.Turn(float3(std::sin(1.7f * float(n)), std::cos(2.3f * float(n)), 0.4f), 0.5f * float(n));
        fall.s.spin = float3(std::cos(float(n)), 0.5f, std::sin(float(n))) * 4.0f;
        float energy = fall.Energy();
        float lowest = 1e30f;
        u32 rose = 0;
        u32 frames = 0;
        for (; frames < 600 && !fall.Asleep(); ++frames)
        {
            fall.Step();
            const float now = fall.Energy();
            EXPECT(now < energy + 2e-3f);
            energy = std::min(energy, now);
            lowest = std::min(lowest, fall.Clearance());
            rose += fall.struck > 0.5f && fall.s.velocity.y > 0.0f ? 1u : 0u;
        }
        EXPECT(rose > 0);
        EXPECT(fall.Asleep() && frames < 300);
        EXPECT(lowest > -1e-3f);
        const float y = fall.s.position.y;
        EXPECT(std::min({std::abs(y - halves.x), std::abs(y - halves.y), std::abs(y - halves.z)}) < 2e-3f);
        const BodyState rest = fall.s;
        fall.world.rays = 0;
        for (u32 i = 0; i < 320; ++i)
        {
            fall.Step();
        }
        EXPECT(SameBits(fall.s, rest));
        EXPECT(fall.world.rays <= 10); // asleep, it looks for its ground now and then, no more
    }
}

// Struck flat from a metre, it rises to the share of the height its bounce squared says; without bounce it stays down.
TEST(Bodies_BounceIsWhatItSays)
{
    for (const float bounce : {0.0f, 0.3f, 0.6f, 0.9f})
    {
        ParticleEmitter e = Chunks();
        e.bounce = bounce;
        Fall fall(e, float3(0.1f, 0.1f, 0.1f));
        fall.AddFloor();
        fall.s.position = float3(0.0f, 1.1f, 0.0f);
        bool struck = false;
        float peak = 0.0f;
        for (u32 i = 0; i < 90; ++i)
        {
            fall.Step();
            if (struck && fall.struck > 0.0f)
            {
                break; // the second strike
            }
            struck = struck || fall.struck > 0.0f;
            peak = struck ? std::max(peak, fall.s.position.y - 0.1f) : peak;
        }
        EXPECT(struck);
        EXPECT(std::abs(peak - bounce * bounce) < 0.05f);
    }
}

// A gas carries the bodies that name it (BodyFlow): in the hot column over a fire a light piece rises, beside it the
// same one falls; one asleep in the column's foot is woken, heavy ones stay.
TEST(Bodies_RideOnAGas)
{
    const auto column = [](float3 p) // rising at 5 m/s within a metre of the axis
    { return std::hypot(p.x, p.z) < 1.0f ? float4(0.0f, 5.0f, 0.0f, 1.0f) : float4{}; };
    ParticleEmitter e = Chunks();
    e.gas = 0;
    e.drag = 4.0f; // falls at 2.5 m/s in still air
    for (const float x : {0.0f, 3.0f})
    {
        Fall fall(e, float3(0.02f, 0.001f, 0.02f));
        fall.world.flow = column;
        fall.AddFloor();
        fall.s.position = float3(x, 1.0f, 0.0f);
        for (u32 i = 0; i < 30; ++i)
        {
            fall.Step();
        }
        EXPECT(x == 0.0f ? fall.s.position.y > 1.5f : fall.s.position.y < 0.5f);
    }
    for (const float drag : {4.0f, 0.2f})
    {
        e.drag = drag;
        Fall fall(e, float3(0.02f, 0.01f, 0.02f));
        fall.AddFloor();
        fall.s.position = float3(0.0f, 0.0101f, 0.0f);
        for (u32 i = 0; i < 200 && !fall.Asleep(); ++i)
        {
            fall.Step();
        }
        EXPECT(fall.Asleep());
        fall.world.flow = column;
        for (u32 i = 0; i < 90; ++i)
        {
            fall.Step();
        }
        EXPECT(drag > 1.0f ? fall.s.position.y > 1.0f : fall.s.position.y < 0.1f);
    }
}

// Sliding along the ground it stops after v^2 / (2 mu g); without friction it does not.
TEST(Bodies_FrictionStopsASlide)
{
    for (const float friction : {0.0f, 0.2f, 0.5f})
    {
        ParticleEmitter e = Chunks();
        e.friction = friction;
        Fall fall(e, float3(0.2f, 0.04f, 0.2f)); // flat: it slides, it does not tip over
        fall.AddFloor();
        fall.s.position = float3(0.0f, 0.04f, 0.0f);
        fall.s.velocity = float3(3.0f, 0.0f, 0.0f);
        for (u32 i = 0; i < 300; ++i)
        {
            fall.Step();
        }
        if (friction > 0.0f)
        {
            const float ideal = 9.0f / (2.0f * friction * fall.e.gravity);
            EXPECT(fall.Asleep());
            EXPECT(std::abs(fall.s.position.x - ideal) < 0.03f * ideal);
        }
        else
        {
            EXPECT(std::abs(fall.s.position.x - 15.0f) < 0.1f && !fall.Asleep());
        }
    }
    // On a slope it holds where the friction is above its steepness, and slides down where it is below.
    for (const float degrees : {20.0f, 35.0f})
    {
        const float angle = degrees * std::numbers::pi_v<float> / 180.0f;
        const float3 up(std::sin(angle), std::cos(angle), 0.0f);
        ParticleEmitter e = Chunks();
        e.friction = 0.5f; // holds up to 26.6 degrees
        Fall fall(e, float3(0.2f, 0.04f, 0.2f));
        fall.world.rects.push_back(
            {float3(0.0f), float3(std::cos(angle), -std::sin(angle), 0.0f) * 50.0f, float3(0.0f, 0.0f, 50.0f)});
        fall.s.position = up * 0.04f;
        fall.Turn(float3(0.0f, 0.0f, -1.0f), angle);
        for (u32 i = 0; i < 120; ++i)
        {
            fall.Step();
        }
        const float slid = length(fall.s.position - up * 0.04f);
        const float ideal = 0.5f * fall.e.gravity * (std::sin(angle) - 0.5f * std::cos(angle)) * 4.0f;
        EXPECT(degrees < 26.0f ? slid < 0.01f && fall.Asleep() : std::abs(slid - ideal) < 0.05f * ideal);
    }
}

// At 30 m/s and 60 frames a second a chunk goes half a metre a frame: through no sheet without thickness, however it
// comes, nor out of a closed room.
TEST(Bodies_NothingIsPassedThrough)
{
    for (u32 n = 0; n < 200; ++n)
    {
        Fall fall(Chunks(), float3(0.06f, 0.03f, 0.04f));
        fall.world.boxes.push_back({float3(0.0f, 2.0f, 0.0f), float3(3.0f, 2.0f, 3.0f), 0.3f}); // a room, from inside
        const float a = 2.399963f * float(n);
        const float y = 1.0f - 2.0f * (float(n) + 0.5f) / 200.0f;
        const float r = std::sqrt(1.0f - y * y);
        fall.s.position = float3(0.0f, 2.0f, 0.0f);
        fall.s.velocity = float3(r * std::cos(a), y, r * std::sin(a)) * 30.0f;
        fall.s.spin = float3(3.0f, -7.0f, 5.0f);
        fall.Turn(float3(1.0f, float(n % 7), 0.5f), float(n));
        bool inside = true;
        for (u32 i = 0; i < 600 && inside; ++i)
        {
            fall.Step();
            const float3 p = fall.s.position;
            inside = length(float2(p.x, p.z)) < 4.25f && p.y > 0.0f && p.y < 4.0f;
        }
        EXPECT(inside);
        EXPECT(fall.Asleep());
    }
    // Between two sheets close together, thrown at them.
    Fall fall(Chunks(), float3(0.05f, 0.05f, 0.05f));
    fall.AddFloor(0.0f);
    fall.AddFloor(-0.5f);
    fall.s.position = float3(0.0f, 3.0f, 0.0f);
    fall.s.velocity = float3(4.0f, -30.0f, 0.0f);
    for (u32 i = 0; i < 300; ++i)
    {
        fall.Step();
        EXPECT(fall.s.position.y > 0.0f);
    }
}

// What lies asleep wakes for what could move it: a gale, a force field, a ball coming near, its ground gone.
TEST(Bodies_WhatWakesOneAsleep)
{
    ParticleEmitter e = Chunks();
    e.drag = 1.0f;
    e.wind = 1.0f;
    e.forces = true;
    e.bodies = true;
    const auto asleep = [&]
    {
        Fall fall(e, float3(0.1f, 0.05f, 0.1f));
        fall.AddFloor();
        fall.s.position = float3(0.0f, 0.05f, 0.0f);
        for (u32 i = 0; i < 60; ++i)
        {
            fall.Step();
        }
        EXPECT(fall.Asleep());
        return fall;
    };
    for (const float friction : {0.6f, 0.0f})
    {
        e.friction = friction;
        Fall fall = asleep();
        fall.world.forces = [](float3, float3&, float3& push) { push = push + float3(0.0f, 12.0f, 0.0f); };
        fall.Step();
        EXPECT(!fall.Asleep());
        for (u32 i = 0; i < 30; ++i)
        {
            fall.Step();
        }
        EXPECT(fall.s.position.y > 0.1f); // lifted
    }
    e.friction = 0.6f;
    {
        Fall fall = asleep();
        Collider& c = fall.world.colliders[0];
        c.a = c.b = float3(-0.25f, 0.1f, 0.0f);
        c.radius = 0.15f;
        c.velocity = float3(5.0f, 0.0f, 0.0f);
        fall.Step();
        EXPECT(!fall.Asleep());
        for (u32 i = 0; i < 3; ++i)
        {
            c.a.x = c.b.x = c.a.x + 5.0f * kFrame; // it comes on
            fall.Step();
        }
        EXPECT(fall.s.position.x > 0.05f && fall.s.position.y > 0.03f); // pushed on, not into the ground
    }
    {
        Fall fall = asleep();
        fall.world.rects.clear();
        fall.AddFloor(-1.0f);
        for (u32 i = 0; i < 180; ++i)
        {
            fall.Step();
        }
        EXPECT(fall.Asleep() && std::abs(fall.s.position.y + 0.95f) < 2e-3f); // on the ground below
    }
}

// A size curve that goes to nothing and comes back: the chunk lies on the ground all the while, and nothing of it, its
// transform's inverse neither, is ever infinite.
TEST(Bodies_ShrinksToNothingWhereItLies)
{
    BodyShape shape{};
    shape.halfExtent = float3(0.1f, 0.05f, 0.08f);
    Fall fall(Chunks(), shape.halfExtent);
    fall.AddFloor();
    fall.s.position = float3(0.0f, 0.05f, 0.0f);
    for (u32 i = 0; i < 60; ++i)
    {
        fall.Step();
    }
    EXPECT(fall.Asleep());
    const auto size = [](u32 i) // 1 down to 0, half a second of nothing, and up to 1.5
    {
        return i < 30 ? 1.0f - float(i) / 30.0f : i < 60 ? 0.0f : float(i - 60) / 20.0f;
    };
    for (u32 i = 1; i <= 90; ++i)
    {
        const float before = BodyScale(1.0f, size(i - 1));
        fall.s.scale = BodyScale(1.0f, size(i));
        fall.body = MakeChunkBody(shape, fall.s.scale, 600.0f);
        if ((fall.s.flags & kBodyContact) != 0u && fall.s.scale != before)
        {
            ChunkGrow(fall.s, shape, before);
        }
        fall.Step();
        EXPECT(std::isfinite(fall.s.position.y) && std::isfinite(length(fall.s.velocity)) &&
               std::isfinite(length(fall.s.spin)));
        EXPECT(fall.s.scale > 0.0f && std::isfinite(1.0f / fall.s.scale));
        EXPECT(std::abs(fall.Clearance()) < 3e-3f);
    }
    EXPECT(std::abs(fall.s.position.y - 0.075f) < 3e-3f);
}

// Paving 6 cm thick over a bed far below: slabs 40 cm wide with joints between them; and a grate of bars.
void AddPaving(World& world, float slab, float joint, bool bars)
{
    const float step = slab + joint;
    const int count = bars ? 30 : 4;
    for (int x = -count; x <= count; ++x)
    {
        for (int z = bars ? 0 : -count; z <= (bars ? 0 : count); ++z)
        {
            world.boxes.push_back({float3((float(x) + 0.5f) * step, -0.03f, bars ? 0.0f : (float(z) + 0.5f) * step),
                                   float3(0.5f * slab, 0.03f, bars ? 5.0f : 0.5f * slab)});
        }
    }
    world.rects.push_back({float3(0.0f, -0.8f, 0.0f), float3(50.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 50.0f)});
}

// A chunk lies across a gap narrower than itself where its middle comes down over that: over a joint of paving, over
// the crossing of two, on a grate, dropped or thrown; and stays there, asleep. All but a few in a hundred: with a ray
// under one side a frame, now and then one comes to a gap unseen. One smaller than the gap falls through it, and one
// whose middle is past an edge tips off that.
TEST(Bodies_LiesAcrossGaps)
{
    const float3 halves(0.1f, 0.05f, 0.08f);
    for (const u32 kind : {0u, 1u, 2u, 3u})
    {
        const bool bars = (kind & 1u) != 0u;
        const bool thrown = kind >= 2u;
        u32 fell = 0;
        constexpr u32 kChunks = 120;
        for (u32 n = 0; n < kChunks; ++n)
        {
            Fall fall(Chunks(), halves);
            bars ? AddPaving(fall.world, 0.02f, 0.03f, true) : AddPaving(fall.world, 0.4f, 0.03f, false);
            // The middles of a third come down over a joint, those of another over a crossing.
            const float x = 0.012f * std::sin(1.3f * float(n));
            const float z = n % 3 == 0 ? 0.012f * std::cos(2.1f * float(n)) : n % 3 == 1 ? 0.2f : 0.05f * float(n % 17);
            fall.s.position = float3(x, 0.4f + 0.007f * float(n), z);
            fall.s.velocity = thrown ? float3(1.5f * std::cos(float(n)), 0.0f, 0.8f * std::sin(float(n))) : float3{};
            fall.Turn(float3(0.0f, 1.0f, 0.0f), 0.77f * float(n));
            fall.frame = 11 * n;
            for (u32 i = 0; i < 400; ++i)
            {
                fall.Step();
            }
            const bool lies = fall.Asleep() && fall.Clearance() > -5e-3f && fall.Clearance() < 0.01f;
            fell += lies ? 0 : 1;
        }
        EXPECT(fell <= kChunks / 30);
    }
    {
        Fall small(Chunks(), float3(0.008f, 0.008f, 0.008f));
        AddPaving(small.world, 0.4f, 0.03f, false);
        small.s.position = float3(0.0f, 0.3f, 0.2f);
        for (u32 i = 0; i < 200; ++i)
        {
            small.Step();
        }
        EXPECT(small.s.position.y < -0.7f);
    }
    {
        Fall edge(Chunks(), halves);
        edge.world.boxes.push_back({float3(-1.0f, -0.5f, 0.0f), float3(1.0f, 0.5f, 1.0f)});
        edge.AddFloor(-1.0f);
        edge.s.position = float3(0.04f, 0.3f, 0.0f);
        for (u32 i = 0; i < 300; ++i)
        {
            edge.Step();
        }
        EXPECT(edge.s.position.y < -0.85f);
    }
}

// Looking for gaps costs one that flies no ray it did not cast without: two a frame. One that lies on level ground,
// still awake, casts one: its way is straight down, and so is what it looks for below.
TEST(Bodies_LooksForGapsWithTheRaysItHas)
{
    for (const float speed : {0.0f, 3.0f})
    {
        Fall fall(Chunks(), float3(0.1f, 0.05f, 0.08f));
        fall.AddFloor();
        fall.s.position = float3(0.0f, 500.0f, 0.0f);
        fall.s.velocity = float3(speed, 0.0f, 0.0f);
        for (u32 i = 0; i < 100; ++i)
        {
            fall.Step();
        }
        EXPECT(fall.world.rays == 200);
    }
    Fall fall(Chunks(), float3(0.1f, 0.05f, 0.08f));
    fall.AddFloor();
    fall.s.position = float3(0.0f, 0.06f, 0.0f);
    u32 before = 0;
    for (u32 i = 0; i < 18; ++i)
    {
        before = i == 8 ? fall.world.rays : before; // (it has struck the ground and lain down)
        EXPECT(!fall.Asleep());
        fall.Step();
    }
    EXPECT(fall.world.rays - before == 10);
}

// One that sticks where it hits stays there, on a wall with no ground under it, as a sprite does.
TEST(Bodies_SticksWhereItHits)
{
    ParticleEmitter e = Chunks();
    e.stick = true;
    Fall fall(e, float3(0.05f, 0.05f, 0.05f));
    fall.world.rects.push_back({float3(1.0f, 0.0f, 0.0f), float3(0.0f, 50.0f, 0.0f), float3(0.0f, 0.0f, 50.0f)});
    fall.s.position = float3(0.0f, 0.0f, 0.0f);
    fall.s.velocity = float3(6.0f, 1.0f, 0.0f);
    for (u32 i = 0; i < 30; ++i)
    {
        fall.Step();
    }
    EXPECT(fall.Asleep() && fall.s.position.x > 0.9f);
    const BodyState stuck = fall.s;
    for (u32 i = 0; i < 200; ++i)
    {
        fall.Step();
    }
    EXPECT(SameBits(fall.s, stuck));
}

// A ray that runs out of instances to pass before it gets to the ground (a heap of shards of glass lies over it) has
// not seen that gone: what sleeps sleeps on. The ground gone in sight wakes it.
TEST(Bodies_SleepsOverGroundOutOfSight)
{
    for (const float sight : {0.03f, 1e30f})
    {
        Fall fall(Chunks(), float3(0.1f, 0.05f, 0.1f));
        fall.AddFloor();
        fall.s.position = float3(0.0f, 0.05f, 0.0f);
        for (u32 i = 0; i < 60; ++i)
        {
            fall.Step();
        }
        EXPECT(fall.Asleep());
        fall.world.rects.clear();
        fall.world.sight = sight;
        for (u32 i = 0; i < 40; ++i)
        {
            fall.Step();
        }
        EXPECT(fall.Asleep() == (sight < 1.0f));
    }
}

// In water at rest what sank sleeps on the bed and what floats sleeps at the surface; a current or the surface's rise
// and fall wakes them as far as it moves them, and in waves they stay awake.
TEST(Bodies_SleepInStillWater)
{
    for (const float density : {500.0f, 2400.0f})
    {
        const bool floats = density < kWaterDensity;
        float level = 0.0f;
        float3 stream(0.0f);
        Fall fall(Chunks(), float3(0.1f, 0.1f, 0.1f));
        BodyShape shape{};
        shape.halfExtent = float3(0.1f, 0.1f, 0.1f);
        fall.body = MakeChunkBody(shape, 1.0f, density);
        fall.AddFloor(-2.0f);
        fall.world.water = [&](float3, float, float& surface, float3& flow, float3&)
        {
            surface = level;
            flow = stream;
            return true;
        };
        fall.s.position = float3(0.0f, 0.3f, 0.0f);
        for (u32 i = 0; i < 1200; ++i)
        {
            fall.Step();
        }
        EXPECT(fall.Asleep());
        EXPECT(((fall.s.flags & kBodyAfloat) != 0u) == floats);
        const BodyState rest = fall.s;
        fall.world.rays = 0;
        for (u32 i = 0; i < 320; ++i)
        {
            fall.Step();
        }
        EXPECT(SameBits(fall.s, rest) && fall.world.rays <= 10);
        // The surface rises by a hand: the wood goes with it and sleeps there, the stone does not care.
        level = 0.1f;
        fall.Step();
        EXPECT(fall.Asleep() == !floats);
        for (u32 i = 0; i < 900; ++i)
        {
            fall.Step();
        }
        EXPECT(fall.Asleep());
        EXPECT(std::abs(fall.s.position.y - rest.position.y - (floats ? 0.1f : 0.0f)) < 2e-3f);
        // A slow current carries the wood off, a torrent the stone too.
        stream = float3(0.3f, 0.0f, 0.0f);
        for (u32 i = 0; i < 300; ++i)
        {
            fall.Step();
        }
        EXPECT(floats ? !fall.Asleep() && fall.s.position.x > 0.5f : fall.Asleep());
        stream = float3(5.0f, 0.0f, 0.0f);
        fall.Step();
        EXPECT(!fall.Asleep());
        // Waves 20 cm high: the wood rides on them and never sleeps.
        stream = float3(0.0f);
        u32 slept = 0;
        for (u32 i = 0; i < 600 && floats; ++i)
        {
            const float phase = 2.0f * std::numbers::pi_v<float> * float(i) * kFrame / 4.0f;
            level = 0.1f + 0.1f * std::sin(phase);
            stream.y = 0.1f * 2.0f * std::numbers::pi_v<float> / 4.0f * std::cos(phase);
            fall.Step();
            slept += i > 120 && fall.Asleep() ? 1 : 0;
        }
        EXPECT(slept == 0);
    }
}

// Wood floats, stone sinks.
TEST(Bodies_FloatAsTheirDensitySays)
{
    for (const float density : {500.0f, 2400.0f})
    {
        Fall fall(Chunks(), float3(0.1f, 0.1f, 0.1f));
        BodyShape shape{};
        shape.halfExtent = float3(0.1f, 0.1f, 0.1f);
        fall.body = MakeChunkBody(shape, 1.0f, density);
        fall.AddFloor(-2.0f);
        fall.world.water = [](float3, float, float& surface, float3&, float3&)
        {
            surface = 0.0f;
            return true;
        };
        fall.s.position = float3(0.0f, 0.5f, 0.0f);
        for (u32 i = 0; i < 600; ++i)
        {
            fall.Step();
        }
        const float ideal = density < 1000.0f ? 0.1f - 0.2f * density / kWaterDensity : -1.9f;
        EXPECT(std::abs(fall.s.position.y - ideal) < 0.03f);
        EXPECT(length(fall.s.velocity) < 0.05f);
    }
}

// The bodies' slots lie behind the sprites' in one pool; their births are a section of their own, they step in stages
// of their own, and those a description placed are all born in the first step and stay.
TEST(Bodies_TheirSlotsAndBirths)
{
    ParticleEmitter chunks = Chunks();
    chunks.lifetime = 1.0f;
    chunks.rate = 60.0f;
    chunks.capacity = 0;
    ParticleEmitter smoke;
    smoke.name = "Smoke";
    smoke.parent = 0;
    smoke.rate = 10.0f;
    smoke.lifetime = 0.5f;
    ParticleEmitter leaves = Chunks();
    leaves.name = "leaves";
    leaves.body = ParticleBody::Plate;
    leaves.firstInstance = 3;
    leaves.instanceCount = 40;
    const Particles particles{.emitters = {chunks, smoke, leaves}};
    EXPECT(renderer::ValidateParticles(particles, 1, 1).empty());

    ParticleSchedule schedule;
    const u32 capacities[] = {100, 40};
    EXPECT(schedule.Set(particles, capacities));
    EXPECT(schedule.BodySlots() == 140);
    EXPECT(schedule.SlotsOf(0).first == schedule.Slots() && schedule.SlotsOf(0).second == 100);
    EXPECT(schedule.SlotsOf(2).first == schedule.Slots() + 100 && schedule.SlotsOf(2).second == 40);
    ParticleTables t;
    const auto bodies = [&]
    {
        u32 n = 0;
        for (const renderer::ParticleStage& s : t.stages)
        {
            n += s.bodies.particles;
        }
        return n;
    };
    // Held: no body is born, nor ages.
    schedule.HoldBodies(true);
    for (u32 i = 0; i < 5; ++i)
    {
        schedule.Step(kFrame);
        EXPECT(!schedule.Bodies().changes);
    }
    schedule.HoldBodies(false);
    schedule.Step(kFrame);
    EXPECT(schedule.Bodies().changes && schedule.Bodies().ages);
    schedule.MakeTables({}, {}, true, t);
    EXPECT(bodies() == 140); // every slot, once
    schedule.MakeTables({}, {}, false, t);
    EXPECT(bodies() >= 41 && bodies() < 140);
    for (const renderer::ParticleStage& s : t.stages)
    {
        for (u32 n = s.bodies.first; n < s.bodies.first + s.bodies.count; ++n)
        {
            EXPECT(t.runs[n].first >= schedule.Slots());
        }
    }
    // Emitted out: the leaves alone are left, which nothing ages.
    Particles stopped = particles;
    stopped.emitters[0].enabled = false;
    EXPECT(!schedule.Set(stopped, capacities));
    for (u32 i = 0; i < 90; ++i)
    {
        schedule.Step(kFrame);
    }
    schedule.MakeTables({}, {}, false, t);
    EXPECT(bodies() == 40);
    EXPECT(!schedule.Bodies().changes && !schedule.Bodies().ages);
}

// The Cornell box with chunks of two meshes that burst out of its middle, smoke behind each and chips where they
// strike.
renderer::SceneDesc DebrisScene(u32 count = 60)
{
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    desc.meshes.push_back(renderer::MakeBox("ChunkA", {0.04f, 0.02f, 0.03f}));
    desc.meshes.push_back(renderer::MakeBox("ChunkB", {0.02f, 0.02f, 0.05f}));
    ParticleEmitter chunks = Chunks();
    chunks.position = {0.0f, 1.0f, 0.0f};
    chunks.meshes = {{.mesh = u32(desc.meshes.size()) - 2, .material = 0},
                     {.mesh = u32(desc.meshes.size()) - 1, .material = 0}};
    chunks.capacity = 0;
    chunks.lifetime = 0.5f;
    chunks.bursts = {{.at = 0.0f, .count = count}};
    chunks.speed = {1.0f, 3.0f};
    chunks.spread = 60.0f;
    chunks.hits = 1;
    chunks.hitEmitter = 2;
    ParticleEmitter smoke;
    smoke.name = "Smoke";
    smoke.parent = 0;
    smoke.rate = 30.0f;
    smoke.lifetime = 0.5f;
    ParticleEmitter chips;
    chips.name = "Chips";
    chips.lifetime = 0.3f;
    desc.particles = {.emitters = {chunks, smoke, chips}};
    return desc;
}

u32 LineOf(const std::vector<std::string>& lines, std::string_view needle)
{
    return u32(std::ranges::find_if(lines, [&](const std::string& l) { return l.find(needle) != std::string::npos; }) -
               lines.begin());
}

// What moves wears another TLAS mask than what stands still, panes among either: the rays that look for ground under a
// body meet a window and none of the splinters of a broken one, hundreds of which lie in the way in a heap.
TEST(Bodies_PanesThatMoveHaveAMaskOfTheirOwn)
{
    const renderer::Material solid{.name = "Solid"};
    renderer::Material glass{.name = "Glass"};
    EXPECT(renderer::SetThinGlass(glass) && renderer::IsLayerPane(glass));
    EXPECT((renderer::StillMask(solid) & kRayMaskStatic) != 0 && (renderer::StillMask(glass) & kRayMaskStatic) != 0);
    EXPECT((renderer::MoverMask(solid) & kRayMaskStatic) == 0 && (renderer::MoverMask(glass) & kRayMaskStatic) == 0);
    // The views' rays leave out either kind of pane by one mask, and nothing else by it.
    for (const auto mask : {renderer::StillMask, renderer::MoverMask})
    {
        EXPECT(mask(glass) != 0 && (mask(glass) & ~kInstanceMaskPane) == 0 && (mask(solid) & kInstanceMaskPane) == 0);
    }
    // A body wears it from its birth on: its shape says it to the step.
    const renderer::Mesh mesh = DebrisScene().meshes.back();
    EXPECT(renderer::BodyShapeOf(mesh, solid).mask == renderer::MoverMask(solid));
    EXPECT(renderer::BodyShapeOf(mesh, glass).mask == renderer::MoverMask(glass));
}

// Many that lay take off at once, a few frames after a blast: that is noted once for each time their number doubles;
// births, landings and a wind that keeps as many in the air as ever are none.
TEST(Bodies_ManyTakeOffAtOnce)
{
    renderer::TakeOffs blast;
    for (u32 i = 0; i < 100; ++i)
    {
        EXPECT(!blast.Note(0, 5000)); // asleep, all of them
    }
    EXPECT(!blast.Note(3, 5000));
    EXPECT(blast.Note(3000, 5000));
    EXPECT(!blast.Note(3100, 5000)); // the same ones
    EXPECT(!blast.Note(3050, 5000));
    EXPECT(!blast.Note(200, 5000)); // down again
    EXPECT(blast.Note(4000, 5000));
    renderer::TakeOffs stream;
    for (u32 i = 1; i < 600; ++i)
    {
        EXPECT(!stream.Note(std::min(20u * i, 1000u), 20u * i));
    }
    renderer::TakeOffs wind;
    u32 noted = 0;
    for (u32 i = 0; i < 2000; ++i)
    {
        noted += wind.Note(u32(1000.0f + 150.0f * std::sin(0.7f * float(i)) + 90.0f * std::sin(0.13f * float(i))), 0);
    }
    EXPECT(noted == 0);
}

// A scene appends an instance for each slot of an emitter's bodies, those of a mesh side by side, out of sight until
// born; made again from its own description it has as many, not twice.
TEST(Bodies_AScenesInstances)
{
    renderer::SceneDesc desc = DebrisScene();
    EXPECT(renderer::Validate(desc).empty());
    const u32 own = u32(desc.instances.size());
    const u32 capacity = renderer::ParticleCapacity(desc.particles, 0);
    const std::vector<renderer::BodyBlock> blocks = renderer::AppendBodies(desc);
    EXPECT(blocks.size() == 1 && blocks[0].first == own && blocks[0].count == capacity && blocks[0].meshes == 2);
    EXPECT(desc.instances.size() == own + capacity && desc.bodyCount == capacity);
    for (u32 i = own; i < desc.instances.size(); ++i)
    {
        EXPECT(desc.IsBody(i) && desc.IsDynamic(i) && renderer::StartsHidden(desc, i));
        EXPECT(desc.instances[i].mesh == desc.particles.emitters[0].meshes[i - own < (capacity + 1) / 2 ? 0 : 1].mesh);
    }
    EXPECT(!desc.IsBody(own - 1));
    EXPECT(renderer::AppendBodies(desc) == blocks && desc.instances.size() == own + capacity);
    // The bounds do not count what is not there yet.
    float3 lo;
    float3 hi;
    float3 plainLo;
    float3 plainHi;
    renderer::SceneBounds(desc, lo, hi);
    renderer::SceneBounds(scenes::MakeCornellBox(), plainLo, plainHi);
    EXPECT(length(lo - plainLo) < 1e-5f && length(hi - plainHi) < 1e-5f);

    // Which edits a scene takes without being made again.
    const Particles made = desc.particles;
    Particles edited = made;
    edited.emitters[0].bounce = 0.8f;
    edited.emitters[0].bursts[0].count = 5000;
    edited.emitters.pop_back();
    edited.emitters[0].hitEmitter = -1;
    EXPECT(renderer::FitsBodies(edited, made, blocks));
    edited.emitters[0].meshes.pop_back();
    EXPECT(!renderer::FitsBodies(edited, made, blocks));
    edited = made;
    edited.emitters.push_back(Chunks());
    EXPECT(!renderer::FitsBodies(edited, made, blocks));
    EXPECT(!renderer::FitsBodies({}, made, blocks));
}

// Clustering a scene's meshes leaves the bodies' alone, and what the emitters say of them stays true.
TEST(Bodies_AClusteredScenesInstances)
{
    renderer::SceneDesc desc = DebrisScene();
    const std::string worn = desc.meshes[desc.particles.emitters[0].meshes[1].mesh].name;
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.0f, 0.0f}, 0.5f, 10, 1);
    const u32 before = renderer::FindLeaves(desc)->firstInstance;
    std::string error;
    EXPECT(renderer::ClusterSceneMeshes(desc, {}, &error).has_value());
    EXPECT(renderer::Validate(desc).empty());
    const ParticleEmitter* leaves = renderer::FindLeaves(desc);
    EXPECT(leaves && leaves->instanceCount == 10 && leaves->firstInstance < before);
    EXPECT(desc.instances[leaves->firstInstance].name == "Leaf0");
    EXPECT(desc.meshes[desc.particles.emitters[0].meshes[1].mesh].name == worn);
}

// What a description may not say of its bodies.
TEST(Bodies_Validate)
{
    const renderer::SceneDesc good = DebrisScene();
    EXPECT(renderer::Validate(good).empty());
    renderer::SceneDesc glowing = good;
    glowing.materials.push_back({.name = "Glowing", .emissionNits = 100.0f});
    glowing.particles.emitters[0].meshes[0].material = u32(glowing.materials.size()) - 1;
    EXPECT(!renderer::Validate(glowing).empty());
    renderer::SceneDesc upright = good; // a plate has to lie in the x-z plane
    upright.meshes.push_back(renderer::MakeQuad("Upright", {0.0f, -0.1f, -0.1f}, {0.0f, -0.1f, 0.1f},
                                                {0.0f, 0.1f, 0.1f}, {0.0f, 0.1f, -0.1f}, {1.0f, 0.0f, 0.0f}));
    upright.particles.emitters[0].body = ParticleBody::Plate;
    upright.particles.emitters[0].meshes = {{.mesh = u32(upright.meshes.size()) - 1, .material = 0}};
    EXPECT(!renderer::Validate(upright).empty());
    renderer::SceneDesc many = good;
    many.particles.emitters[0].bursts[0].count = 1u << 19;
    EXPECT(!renderer::Validate(many).empty());
    renderer::SceneDesc weightless = good;
    weightless.particles.emitters[0].bodyDensity = 0.0f;
    EXPECT(!renderer::Validate(weightless).empty());
}

// An edit that lays the pool out anew (a sprite emitter comes or goes, or needs a larger ring) leaves the bodies where
// they are: their states and poses go over into the new buffers, and nothing is laid down or born a second time.
TEST(Bodies_GoOnAcrossANewLayout)
{
    renderer::SceneDesc desc = DebrisScene();
    renderer::ScatterLeaves(desc, renderer::MakeLeafKinds(desc), {0.0f, 1.5f, 0.0f}, 0.8f, 100, 3);
    airtest::Headless h({"raytracing"});
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(kFrame);
    size_t updates = 0; // of the sprites, in a frame
    for (u32 i = 0; i < 10; ++i)
    {
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        updates = airtest::CountLines(frame.commands, "SetPipeline pipeline 'Particles.Update'");
    }
    const u32 bodies = 100 + u32(h.scene->ReadBodies(0).size());
    Particles edited = h.scene->Desc().particles;
    ParticleEmitter dust;
    dust.name = "Dust";
    dust.rate = 400.0f;
    dust.lifetime = 1.0f;
    dust.warmUp = 0.5f;
    edited.emitters.push_back(dust);
    for (const u32 round : {0u, 1u, 2u})
    {
        if (round == 1)
        {
            edited.emitters.back().rate = 4000.0f;
        }
        if (round == 2)
        {
            edited.emitters.pop_back();
        }
        h.scene->SetParticles(edited);
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        const auto copied = [&](std::string_view buffer, size_t stride)
        {
            size_t bytes = 0;
            const std::string into = std::format("CopyBuffer buf '{}'", buffer);
            const std::string from = std::format("<- buf '{}'", buffer);
            for (const std::string& l : frame.commands)
            {
                const size_t size = l.rfind('(');
                if (l.find(into) != std::string::npos && l.find(from) != std::string::npos)
                {
                    bytes += std::strtoull(l.c_str() + size + 1, nullptr, 10);
                }
            }
            return bytes / stride;
        };
        EXPECT(copied("Particles.States", sizeof(ParticleState)) >= bodies);
        EXPECT(copied("Particles.Poses", sizeof(BodyPose)) == bodies);
        // The warm-up of the new emitter is its alone: the bodies take one step, the frame's.
        EXPECT(airtest::CountLines(frame.commands, "SetPipeline pipeline 'Particles.Bodies'") == 1);
        EXPECT(airtest::CountLines(frame.commands, "SetPipeline pipeline 'Particles.Update'") ==
               updates + (round == 0 ? 15 : 0));
        for (u32 i = 0; i < 4; ++i)
        {
            EXPECT(h.Frame().validationErrors.empty());
        }
    }
}

// The bodies' passes: born and stepped before the TLAS of the frame is built, their children after them; no validation
// error in any frame, through their deaths, a pause and an edit.
TEST(Bodies_Passes)
{
    airtest::Headless h({"raytracing"});
    renderer::SceneDesc desc = DebrisScene();
    desc.particles.emitters[0].lifetime = 0.15f;
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(kFrame);
    const u32 capacity = renderer::ParticleCapacity(h.scene->Desc().particles, 0);
    EXPECT(h.scene->Desc().bodyCount == capacity && h.scene->Get().movers);
    constexpr std::string_view kBodies = "SetPipeline pipeline 'Particles.Bodies'";
    constexpr std::string_view kSpawn = "SetPipeline pipeline 'Particles.Spawn'";
    constexpr std::string_view kTlas = "BuildTlasFromBuffer";
    for (u32 i = 0; i < 20; ++i)
    {
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        if (i == 0)
        {
            const u32 bodies = LineOf(frame.commands, kBodies);
            EXPECT(bodies < frame.commands.size() && bodies < LineOf(frame.commands, kTlas));
            EXPECT(LineOf(frame.commands, kSpawn) < bodies);          // the bodies' births
            EXPECT(airtest::CountLines(frame.commands, kSpawn) == 2); // and the smoke's, after them
            EXPECT(h.scene->GetParticleStats().births >= 60);
        }
        if (i == 5)
        {
            Particles edited = h.scene->Desc().particles;
            edited.emitters[0].friction = 0.1f;
            EXPECT(h.scene->TakesParticles(edited));
            h.scene->SetParticles(edited);
        }
    }
    // Every one of them is dead: nothing steps them, nothing builds the TLAS.
    const renderer::FrameResult still = h.Frame();
    EXPECT(still.validationErrors.empty());
    EXPECT(!airtest::ContainsLine(still.commands, kBodies) && !airtest::ContainsLine(still.commands, kTlas));
    // A burst brings them back; in a pause they hold still.
    h.scene->EmitParticles({.emitter = 0, .count = 10, .position = {0.0f, 1.0f, 0.0f}});
    EXPECT(airtest::ContainsLine(h.Frame().commands, kBodies));
    h.scene->SetTimeStep(0.0f);
    for (u32 i = 0; i < 3; ++i)
    {
        EXPECT(h.Frame().validationErrors.empty());
    }
    EXPECT(h.scene->ReadBodies(0).size() == capacity && h.scene->ReadBodies(1).empty());
}

// A refit of the TLAS stretches its boxes from where a slot's last body ended to where the next one is born, and slows
// every ray down until the tree is built anew: that happens in the frame of a burst, after every eighth body of a
// stream, and while they fly apart after ever longer times. In a scene with clustered meshes, whose TLAS ClusterScene
// builds, too.
TEST(Bodies_BirthsBuildTheTlasAnew)
{
    for (const bool clustered : {false, true})
    {
        airtest::Headless h({"raytracing"});
        renderer::SceneDesc desc = DebrisScene();
        ParticleEmitter& chunks = desc.particles.emitters[0];
        chunks.bursts.clear();
        chunks.rate = 1.0f / kFrame;
        chunks.lifetime = 20.0f;
        chunks.capacity = 400;
        std::string error;
        EXPECT(!clustered || renderer::ClusterSceneMeshes(desc, {}, &error).has_value());
        h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
        h.scene->SetTimeStep(kFrame);
        const auto run = [&](u32 frames)
        {
            std::string builds;
            for (u32 i = 0; i < frames; ++i)
            {
                const renderer::FrameResult frame = h.Frame();
                EXPECT(frame.validationErrors.empty());
                builds += airtest::TlasBuilds(frame.commands);
            }
            return builds;
        };
        run(40); // until the clusters are there
        const std::string stream = run(33);
        EXPECT(stream.size() == 33 && stream.find("BRRRBRRRBRRRRRRRB") != std::string::npos);
        h.scene->EmitParticles({.emitter = 0, .count = 100, .position = {0.0f, 1.0f, 0.0f}});
        EXPECT(run(1) == "B");
        EXPECT(run(2) == "RR");
    }
}

// Leaves and chunks in one scene, blown about and walked through, with a warm-up: each keeps its own.
TEST(Bodies_LeavesAndChunksTogether)
{
    renderer::SceneDesc desc = DebrisScene();
    desc.particles.emitters[0].warmUp = 0.2f;
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.5f, 0.0f}, 0.8f, 100, 3);
    renderer::AddBalls(desc, 2);
    desc.dynamics.wind.speed = 5.0f;
    desc.dynamics.walker = true;
    EXPECT(renderer::Validate(desc).empty());
    airtest::Headless h({"raytracing"});
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.scene->SetTimeStep(kFrame);
    EXPECT(h.scene->Throw(float3(0.0f, 1.0f, 2.0f), float3(0.0f, 1.0f, -3.0f), 0.11f));
    for (u32 i = 0; i < 8; ++i)
    {
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(airtest::ContainsLine(frame.commands, "SetPipeline pipeline 'Particles.Bodies'"));
    }
    const u32 leaves = u32(renderer::FindLeaves(h.scene->Desc()) - h.scene->Desc().particles.emitters.data());
    EXPECT(h.scene->ReadBodies(leaves).size() == 100);
    EXPECT(h.scene->Desc().dynamics.ballCount == 2);
}

} // namespace
