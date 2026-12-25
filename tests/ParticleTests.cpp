// The particles (docs/architecture.md §8.44): what one does (shader/ParticleStep.hlsli, stepped on the CPU), which are
// born when and which slots may hold living ones (ParticleSchedule), and the passes a scene's take (Null backend).

#include "../src/renderer/src/ParticleSchedule.h"
#include "TestHelpers.h"
#include "air/renderer/detail/SceneBuilders.h"

#include <cmath>
#include <numeric>

using namespace air;

namespace air::particle_test
{
using namespace air::gpu;
#include "air/renderer/shader/ParticleStep.hlsli"

// The shadows' texture, as the sampler reads it: trilinear, clamped.
thread_local const std::vector<float>* gShadeDepths = nullptr;
float2 ParticleShadeSample(const ParticleShadeData& /*s*/, float3 uvw)
{
    const auto axis = [](float u, u32 size, u32(&at)[2]) // NOLINT(cppcoreguidelines-avoid-c-arrays)
    {
        const float x = std::clamp(u * float(size) - 0.5f, 0.0f, float(size - 1));
        at[0] = u32(x);
        at[1] = std::min(at[0] + 1, size - 1);
        return x - float(at[0]);
    };
    u32 x[2];
    u32 y[2];
    u32 z[2];
    const float fx = axis(uvw.x, kParticleShadeCells, x);
    const float fy = axis(uvw.y, kParticleShadeCells, y);
    const float fz = axis(uvw.z, kParticleShadeSlices * kParticleShadeLevels, z);
    float sum = 0.0f;
    for (u32 i = 0; i < 8; ++i)
    {
        const float w = ((i & 1) ? fx : 1.0f - fx) * ((i & 2) ? fy : 1.0f - fy) * ((i & 4) ? fz : 1.0f - fz);
        sum += w * (*gShadeDepths)[ParticleShadeIndex(0, x[i & 1], y[(i >> 1) & 1], z[i >> 2])];
    }
    return {sum, 0.0f};
}
#include "air/renderer/shader/ParticleShade.hlsli"
#include "air/renderer/shader/ParticleShadeDeposit.hlsli"
} // namespace air::particle_test

namespace
{

using namespace air::hlsl;
using renderer::ParticleEmitter;
using renderer::Particles;
using renderer::ParticleSchedule;
using renderer::ParticleSection;
using renderer::ParticleTables;
namespace cpu = particle_test;

bool Near(float a, float b, float tolerance)
{
    return std::abs(a - b) <= tolerance;
}

bool Near(float3 a, float3 b, float tolerance)
{
    return length(a - b) <= tolerance;
}

// The pool of a schedule's sprites stepped on the CPU as the GPU's passes step it, with nothing to collide with.
struct Pool
{
    std::vector<gpu::ParticleState> states;
    std::vector<u32> alive;
    std::vector<u32> ended; // of each emitter: whose lives came to an end in a step
    u32 twice = 0;          // slots that two births of a step were written into

    void Step(const ParticleTables& t, float dt)
    {
        alive.assign(t.emitters.size(), 0);
        ended.resize(t.emitters.size(), 0);
        std::vector<u8> written(states.size(), 0);
        for (u32 n = t.births.first; n < t.births.first + t.births.count; ++n)
        {
            const gpu::ParticleBatch& b = t.batches[n];
            const gpu::ParticleEmitterData& e = t.emitters[b.emitter];
            for (u32 i = 0; i < b.count; ++i)
            {
                const u32 seed = cpu::ParticleSeed(b.seed, i) | b.scale;
                float age = cpu::ParticleBirthAge(b, i, seed);
                float3 at = lerp(b.position, b.from, dt > 0.0f ? saturate(age / dt) : 0.0f);
                float3 carrier = b.velocity;
                if (b.parent != gpu::kParticleNone)
                {
                    const gpu::ParticleEmitterData& p = t.emitters[b.parent];
                    const gpu::ParticleState& parent =
                        states[p.firstSlot + (b.parentFirst + (b.parentNext + i) % b.parentCount) % p.capacity];
                    const float since = dt - age;
                    const float parentAge = parent.age + since;
                    const float ends = std::min(cpu::ParticleLifetime(p, parent.seed), b.parentAge);
                    age = parentAge >= 0.0f && parentAge < ends ? age : gpu::kParticleGone;
                    at = parent.position + parent.velocity * since;
                    carrier = parent.velocity;
                }
                const u32 slot = e.firstSlot + (b.first + i) % e.capacity;
                twice += written[slot]++ == 1 ? 1 : 0;
                states[slot] = cpu::ParticleBirth(e, seed, b.turn, at, carrier, b.strength, age, dt);
            }
        }
        for (const renderer::ParticleStage& stage : t.stages)
        {
            for (const ParticleSection& section : {stage.flying, stage.colliding})
            {
                for (u32 n = section.first; n < section.first + section.count; ++n)
                {
                    const gpu::ParticleRun& run = t.runs[n];
                    const gpu::ParticleEmitterData& e = t.emitters[run.emitter];
                    for (u32 i = run.first; i < run.first + run.count; ++i)
                    {
                        gpu::ParticleState& s = states[i];
                        const float life = cpu::ParticleLifetime(e, s.seed);
                        if (s.age >= life)
                        {
                            continue;
                        }
                        const float step = cpu::ParticleStepTime(s.age, dt);
                        s.age += dt;
                        cpu::ParticleMove(e, s.position, s.velocity, cpu::ParticleAir(e, {}, s.position, {}),
                                          cpu::ParticleWeight(e, s.age - 0.5f * step), step);
                        ended[run.emitter] += s.age < life ? 0 : 1;
                        s.age = s.age < life ? s.age : gpu::kParticleGone;
                        alive[run.emitter] += s.age < life ? 1 : 0;
                    }
                }
            }
        }
    }
};

// Every slot that holds a living particle of emitter `emitter` lies in a run of the tables, once.
bool RunsHoldTheLiving(const Pool& pool, const ParticleTables& t, u32 emitter)
{
    std::vector<u32> covered(pool.states.size(), 0);
    for (const renderer::ParticleStage& stage : t.stages)
    {
        for (const ParticleSection& section : {stage.flying, stage.colliding})
        {
            for (u32 n = section.first; n < section.first + section.count; ++n)
            {
                for (u32 i = 0; i < t.runs[n].count; ++i)
                {
                    ++covered[t.runs[n].first + i];
                }
            }
        }
    }
    const gpu::ParticleEmitterData& e = t.emitters[emitter];
    for (u32 i = e.firstSlot; i < e.firstSlot + e.capacity; ++i)
    {
        const gpu::ParticleState& s = pool.states[i];
        if (covered[i] > 1 || (covered[i] == 0 && s.age < cpu::ParticleLifetime(e, s.seed)))
        {
            return false;
        }
    }
    return true;
}

struct Run
{
    ParticleSchedule schedule;
    ParticleTables tables;
    Pool pool;

    explicit Run(const Particles& particles)
    {
        schedule.Set(particles);
        pool.states.assign(schedule.Slots(), {.age = gpu::kParticleGone});
    }
    void Step(double dt)
    {
        schedule.Step(dt);
        schedule.MakeTables({}, {}, false, tables);
        pool.Step(tables, float(dt));
    }
};

// A particle falls at the speed its drag allows: weight = drag, linear and quadratic, whatever the step.
TEST(Particles_FallAtTheirTerminalSpeed)
{
    for (const float dt : {1.0f / 240.0f, 1.0f / 30.0f, 0.1f})
    {
        gpu::ParticleEmitterData e{};
        e.gravity = 9.81f;
        e.drag = 4.0f;
        float3 p{};
        float3 v{};
        for (float t = 0.0f; t < 10.0f; t += dt)
        {
            cpu::ParticleMove(e, p, v, {}, cpu::ParticleWeight(e, 0.0f), dt);
        }
        EXPECT(Near(v.y, -9.81f / 4.0f, 1e-3f));

        e.drag = 0.0f;
        e.dragSquared = 9.81f / (9.0f * 9.0f); // a raindrop's 9 m/s
        v = {};
        for (float t = 0.0f; t < 10.0f; t += dt)
        {
            cpu::ParticleMove(e, p, v, {}, cpu::ParticleWeight(e, 0.0f), dt);
        }
        EXPECT(Near(v.y, -9.0f, 0.01f));
    }
}

// With linear drag the step is exact: one of half a second ends where a hundred short ones do, in a wind, under
// gravity, from a speed of its own; and without drag it is a parabola.
TEST(Particles_AStepIsExactHoweverLong)
{
    for (const float drag : {0.0f, 0.3f, 6.0f, 80.0f})
    {
        gpu::ParticleEmitterData e{};
        e.drag = drag;
        const float3 wind{3.0f, 0.5f, -1.0f};
        const float3 push{0.0f, -9.81f, 0.0f};
        float3 p{};
        float3 v{1.0f, 12.0f, 2.0f};
        cpu::ParticleMove(e, p, v, wind, push, 0.5f);
        float3 q{};
        float3 w{1.0f, 12.0f, 2.0f};
        for (int i = 0; i < 100; ++i)
        {
            cpu::ParticleMove(e, q, w, wind, push, 0.005f);
        }
        EXPECT(Near(p, q, 2e-3f));
        EXPECT(Near(v, w, 2e-3f));
        if (drag == 0.0f)
        {
            EXPECT(Near(p, float3(0.5f, 6.0f - 0.5f * 9.81f * 0.25f, 1.0f), 1e-4f));
        }
    }
}

// The eddies carry smoke about without gathering it: no divergence, and the spread they are asked for.
TEST(Particles_EddiesHaveNoSources)
{
    gpu::ParticleEmitterData e{};
    e.eddies = 0.7f;
    e.eddyWave = 1.0f / 0.8f;
    e.seed = 77;
    e.eddyChurn = 3.0f;
    double square = 0.0;
    double divergence = 0.0;
    double gradient = 0.0;
    const int samples = 4000;
    const float h = 1e-2f;
    for (int i = 0; i < samples; ++i)
    {
        const auto r = [i](u32 k) { return cpu::ParticleRandom(u32(i) * 31u + 5u, k) * 40.0f; };
        const float3 p{r(0), r(1), r(2)};
        const float3 v = cpu::ParticleEddies(e, p);
        square += double(dot(v, v));
        const float3 x = (cpu::ParticleEddies(e, p + float3(h, 0, 0)) - cpu::ParticleEddies(e, p - float3(h, 0, 0)));
        const float3 y = (cpu::ParticleEddies(e, p + float3(0, h, 0)) - cpu::ParticleEddies(e, p - float3(0, h, 0)));
        const float3 z = (cpu::ParticleEddies(e, p + float3(0, 0, h)) - cpu::ParticleEddies(e, p - float3(0, 0, h)));
        divergence += std::abs(double(x.x + y.y + z.z));
        gradient += double(length(x) + length(y) + length(z));
    }
    EXPECT(std::abs(std::sqrt(square / samples) - 0.7) < 0.07);
    EXPECT(divergence < 0.01 * gradient);
}

// Births fill their shape and their cone, and no more.
TEST(Particles_AreBornInTheirShape)
{
    for (const renderer::ParticleShape shape :
         {renderer::ParticleShape::Point, renderer::ParticleShape::Sphere, renderer::ParticleShape::Box,
          renderer::ParticleShape::Disc, renderer::ParticleShape::Ring})
    {
        ParticleEmitter emitter;
        emitter.shape = shape;
        emitter.extent = {2.0f, 0.5f, 1.0f};
        emitter.speed = {3.0f, 5.0f};
        emitter.spread = 20.0f;
        emitter.lifetime = {1.0f, 2.0f};
        const gpu::ParticleEmitterData e = renderer::MakeParticleEmitterData(emitter, 0);
        const float4 turn = renderer::ParticleTurn({1.0f, 0.0f, 0.0f}, 30.0f);
        float3 sum{};
        for (u32 i = 0; i < 2000; ++i)
        {
            const u32 seed = cpu::ParticleSeed(9, i);
            float3 offset;
            float3 outward;
            cpu::ParticlePlace(e, seed, offset, outward);
            sum = sum + offset;
            EXPECT(std::abs(length(outward) - 1.0f) < 1e-3f);
            const float reach = shape == renderer::ParticleShape::Ring ? 2.5f : 2.0f;
            const float height = 0.5f;
            EXPECT(std::abs(offset.x) <= reach + 1e-4f && std::abs(offset.y) <= height + 1e-4f);
            const gpu::ParticleState s =
                cpu::ParticleBirth(e, seed, turn, {5.0f, 0.0f, 0.0f}, {}, 1.0f, 0.004f, 0.016f);
            const float speed = length(s.velocity);
            EXPECT(speed > 2.999f && speed < 5.001f);
            EXPECT(s.velocity.x / speed > std::cos(20.5f * 3.14159265f / 180.0f)); // the cone turned from +y to +x
            EXPECT(Near(s.age, -0.012f, 1e-6f));
            EXPECT(Near(cpu::ParticleStepTime(s.age, 0.016f), 0.004f, 1e-6f)); // its first step: since its birth
            const float life = cpu::ParticleLifetime(e, seed);
            EXPECT(life >= 1.0f && life <= 2.0f);
        }
        EXPECT(length(sum / 2000.0f) < 0.1f);
    }
}

// The turn from +y to a direction, and about it.
TEST(Particles_TurnToADirection)
{
    for (const float3 to : {float3(0.0f, 1.0f, 0.0f), float3(0.0f, -1.0f, 0.0f), float3(1.0f, 0.0f, 0.0f),
                            float3(0.3f, -0.5f, 0.8f), float3(-2.0f, 0.1f, 0.0f)})
    {
        for (const float degrees : {0.0f, 75.0f, 180.0f})
        {
            const float4 q = renderer::ParticleTurn(to, degrees);
            EXPECT(Near(cpu::QuatRotate(q, {0.0f, 1.0f, 0.0f}), normalize(to), 1e-5f));
            const float3 side = cpu::QuatRotate(q, {1.0f, 0.0f, 0.0f});
            const float3 unturned = cpu::QuatRotate(renderer::ParticleTurn(to, 0.0f), {1.0f, 0.0f, 0.0f});
            EXPECT(Near(dot(side, unturned), std::cos(degrees * 3.14159265f / 180.0f), 1e-5f));
        }
    }
}

// A box around the camera: its particles are born all over it, what leaves it on one side comes back on the other, and
// what is inside stays put.
TEST(Particles_WrapAroundTheCamera)
{
    {
        const gpu::ParticleEmitterData rain =
            renderer::MakeParticleEmitterData({.speed = 0.0f, .around = {10.0f, 4.0f, 10.0f}}, 0);
        u32 eighths[8] = {};
        for (u32 i = 0; i < 800; ++i)
        {
            const float3 p =
                cpu::ParticleBirth(rain, cpu::ParticleSeed(1, i), {0.0f, 0.0f, 0.0f, 1.0f}, {}, {}, 1.0f, 0.0f, 0.0f)
                    .position;
            EXPECT(std::abs(p.x) <= 10.0f && std::abs(p.y) <= 4.0f && std::abs(p.z) <= 10.0f);
            ++eighths[(p.x > 0.0f ? 1 : 0) + (p.y > 0.0f ? 2 : 0) + (p.z > 0.0f ? 4 : 0)];
        }
        EXPECT(*std::min_element(std::begin(eighths), std::end(eighths)) > 60);
    }
    gpu::ParticleEmitterData e{};
    e.centre = {100.0f, 5.0f, -3.0f};
    e.wrap = {10.0f, 4.0f, 10.0f};
    EXPECT(Near(cpu::ParticleWrapped(e, {104.0f, 3.0f, -9.0f}), {104.0f, 3.0f, -9.0f}, 1e-4f));
    EXPECT(Near(cpu::ParticleWrapped(e, {110.5f, 0.5f, -3.0f}), {90.5f, 8.5f, -3.0f}, 1e-4f));
    // From several boxes away too.
    EXPECT(Near(cpu::ParticleWrapped(e, {147.0f, -10.0f, -3.0f}), {107.0f, 6.0f, -3.0f}, 1e-4f));
}

// A steady snowfall stays one: the wind that blows particles has no places its flow runs together in, though its gusts
// are waves of speed (which sweep the leaves of a field, whose wind has them).
TEST(Particles_GustsDoNotSweepThemTogether)
{
    const renderer::Wind wind{.speed = 4.5f, .heading = 75.0f, .gustiness = 0.5f, .turbulence = 0.0f};
    renderer::WindClock clock;
    clock.Advance(wind, 7.0);
    const gpu::WindData w = renderer::MakeWindData(wind, clock);
    gpu::ParticleEmitterData e = renderer::MakeParticleEmitterData({.around = {14.0f, 7.0f, 14.0f}}, 0);
    e.centre = {3.0f, 2.0f, -5.0f};
    e.ground = -2.0f;
    const auto sources = [](auto&& air, float3 p) // the divergence of a flow, per second
    {
        constexpr float kStep = 0.05f;
        return (air(p + float3(kStep, 0.0f, 0.0f)).x - air(p - float3(kStep, 0.0f, 0.0f)).x +
                air(p + float3(0.0f, kStep, 0.0f)).y - air(p - float3(0.0f, kStep, 0.0f)).y +
                air(p + float3(0.0f, 0.0f, kStep)).z - air(p - float3(0.0f, 0.0f, kStep)).z) /
               (2.0f * kStep);
    };
    float ours = 0.0f;
    float open = 0.0f;
    float slowest = 1e9f;
    float fastest = 0.0f;
    for (u32 i = 0; i < 400; ++i)
    {
        const float3 p = e.centre + float3(28.0f * cpu::ParticleRandom(i, 0) - 14.0f, 10.0f * cpu::ParticleRandom(i, 1),
                                           28.0f * cpu::ParticleRandom(i, 2) - 14.0f);
        ours = std::max(ours, std::abs(sources([&](float3 at) { return cpu::ParticleAir(e, w, at, {}); }, p)));
        open = std::max(open, std::abs(sources([&](float3 at) { return cpu::WindVelocity(w, at, at.y + 2.0f); }, p)));
        const float speed = length(cpu::ParticleAir(e, w, float3(p.x, 2.0f, p.z), {}));
        slowest = std::min(slowest, speed);
        fastest = std::max(fastest, speed);
    }
    EXPECT(ours < 0.01f);
    EXPECT(open > 0.5f);               // (what it is spared)
    EXPECT(fastest > 1.05f * slowest); // its speed still varies across the wind,
    float before = 0.0f;               // and in time
    float swing = 0.0f;
    for (u32 i = 0; i < 20; ++i)
    {
        clock.Advance(wind, 0.5);
        const float speed = length(cpu::ParticleAir(e, renderer::MakeWindData(wind, clock), e.centre, {}));
        swing = std::max(swing, i > 0 ? std::abs(speed - before) : 0.0f);
        before = speed;
    }
    EXPECT(swing > 0.2f);
}

// A particle's own swaying: as strong as asked for, smooth, and none of its neighbours'.
TEST(Particles_Flutter)
{
    double square = 0.0;
    double shared = 0.0;
    float jump = 0.0f;
    constexpr u32 kCount = 4000;
    for (u32 i = 0; i < kCount; ++i)
    {
        const u32 seed = cpu::ParticleSeed(9, i);
        const float age = 0.01f * float(i);
        const float3 v = cpu::ParticleFlutter(seed, age);
        square += double(hlsl::dot(v, v));
        shared += double(hlsl::dot(v, cpu::ParticleFlutter(cpu::ParticleSeed(9, i + 1), age)));
        jump = std::max(jump, length(cpu::ParticleFlutter(seed, age + 1.0f / 60.0f) - v));
        // (the bits of its scale and its rest are not part of it)
        EXPECT(length(cpu::ParticleFlutter(seed | gpu::kParticleResting, age) - v) == 0.0f);
    }
    EXPECT(Near(float(std::sqrt(square / kCount)), 1.0f, 0.03f));
    EXPECT(std::abs(shared / kCount) < 0.05);
    EXPECT(jump < 0.2f);
}

// The force fields: nothing at their edge, a vortex turns the air about its axis, an attractor pulls towards itself.
TEST(Particles_ForceFields)
{
    gpu::ParticleForceData f{};
    f.position = {1.0f, 0.0f, 0.0f};
    f.radius = 10.0f;
    f.axis = {0.0f, 1.0f, 0.0f};
    f.strength = 4.0f;
    f.core = 1.0f;
    for (const u32 type : {gpu::kParticleAttract, gpu::kParticleVortex, gpu::kParticleFan, gpu::kParticleBlast})
    {
        f.type = type;
        float3 air{};
        float3 push{};
        cpu::ParticleForceAt(f, {1.0f, 0.0f, 10.0f}, air, push);
        EXPECT(length(air) == 0.0f && length(push) == 0.0f);
        cpu::ParticleForceAt(f, {2.0f, 0.0f, 0.0f}, air, push);
        EXPECT(length(air) + length(push) > 3.5f);
    }
    f.type = gpu::kParticleVortex;
    float3 air{};
    float3 push{};
    cpu::ParticleForceAt(f, {2.0f, 0.0f, 0.0f}, air, push);
    EXPECT(Near(air.x, 0.0f, 1e-5f) && air.z < -3.5f && Near(length(push), 0.0f, 1e-6f)); // the right hand's turn
    f.type = gpu::kParticleAttract;
    air = {};
    cpu::ParticleForceAt(f, {2.0f, 0.0f, 0.0f}, air, push);
    EXPECT(push.x < -3.5f && length(air) == 0.0f);
}

// A particle in still air over a floor at y = 0 (or a wall at z = 0), as Particles.Collide steps it.
struct Falling
{
    gpu::ParticleEmitterData e{};
    float reach = 0.02f;
    float3 normal{0.0f, 1.0f, 0.0f};
    float3 position{0.0f, 1.0f, 0.0f};
    float3 velocity{};
    u32 strikes = 0;
    bool rests = false;

    void Step(float dt)
    {
        if (rests)
        {
            return;
        }
        const float3 push{0.0f, -9.81f, 0.0f};
        const float3 from = position;
        const float3 before = velocity;
        cpu::ParticleMove(e, position, velocity, {}, push, dt);
        const float3 ray = cpu::ParticleFeeler(position - from, push, reach);
        if (dot(from, normal) < 0.0f || dot(from + ray, normal) > 0.0f) // (what the ray query finds)
        {
            return;
        }
        float left = 0.0f;
        const u32 met = cpu::ParticleMeet(e, from, before, position, velocity, {}, normal, reach, dt, left);
        strikes += (met & cpu::kParticleStruck) != 0 ? 1 : 0;
        rests = (met & cpu::kParticleRested) != 0;
        if (met != 0 && !rests)
        {
            cpu::ParticleGoOn(e, position, velocity, {}, normal, reach, {}, push, left);
        }
    }
};

// A hit gives back a part of the speed into the surface and keeps most of that along it; a slow one from above rests,
// on a wall nothing does.
TEST(Particles_Bounce)
{
    Falling p;
    p.e.bounce = 0.5f;
    p.e.friction = 0.25f;
    p.position = {0.0f, 0.02f + 1e-4f, 0.0f};
    p.velocity = {4.0f, -2.0f, 0.0f};
    p.Step(1e-3f);
    EXPECT(p.strikes == 1 && !p.rests && Near(p.velocity, {3.0f, 1.0f, 0.0f}, 0.02f));
    p.position = {0.0f, 0.02f + 1e-5f, 0.0f};
    p.velocity = {0.01f, -0.1f, 0.0f};
    p.Step(1e-3f);
    EXPECT(p.rests && p.strikes == 1);
    Falling wall;
    wall.normal = {0.0f, 0.0f, 1.0f};
    wall.position = {0.0f, 1.0f, 0.02f + 1e-5f};
    wall.velocity = {0.01f, 0.0f, -0.1f};
    wall.Step(1e-3f);
    EXPECT(!wall.rests && wall.position.z >= 0.02f - 2e-4f);
}

// However long the frames are, what gives back all of its speed comes up to where it fell from, no higher, and what
// gives back a part comes as far as that says.
TEST(Particles_BouncesWinNothing)
{
    for (const float bounce : {1.0f, 0.6f})
    {
        for (const float rate : {24.0f, 30.0f, 60.0f, 144.0f})
        {
            Falling p;
            p.e.bounce = bounce;
            float highest = 0.0f; // after the last bounce so far
            std::vector<float> peaks;
            for (u32 i = 0; i < u32(20.0f * rate) && peaks.size() < 6; ++i)
            {
                const u32 before = p.strikes;
                p.Step(1.0f / rate);
                if (p.strikes != before)
                {
                    peaks.push_back(highest);
                    highest = 0.0f;
                }
                // (Between the frames it may have been higher than at their ends.)
                highest = std::max(highest, p.position.y + 0.5f * p.velocity.y * p.velocity.y / 9.81f);
            }
            float expected = 0.98f; // over the floor's reach
            for (size_t k = 0; k < std::min<size_t>(peaks.size(), 4); ++k)
            {
                EXPECT(Near(peaks[k] - p.reach, expected, 0.02f + 0.03f * expected));
                expected *= bounce * bounce;
            }
            EXPECT(peaks.size() >= 4);
        }
    }
}

// What slides over a floor stays as far over it as it keeps from it, frame by frame, and comes to rest.
TEST(Particles_GlideAlongAFloor)
{
    for (const float rate : {30.0f, 60.0f, 144.0f})
    {
        Falling p;
        p.e.bounce = 0.2f;
        p.e.friction = 0.2f;
        p.position = {0.0f, 0.05f, 0.0f};
        p.velocity = {3.0f, 0.0f, 0.0f};
        bool lies = false;
        float before = 0.0f;
        for (u32 i = 0; i < u32(10.0f * rate) && !p.rests; ++i)
        {
            before = p.position.x;
            p.Step(1.0f / rate);
            lies = lies || Near(p.position.y, p.reach, 1e-4f);
            EXPECT(p.position.y >= p.reach - 1e-5f);
            EXPECT(!lies || p.position.y < p.reach + 0.004f); // no more than its last small bounces
            EXPECT(p.position.x >= before - 1e-6f);
        }
        EXPECT(p.rests && p.position.x > 0.5f && p.position.x < 3.0f);
    }
}

// Of two surfaces in a step's way the first counts, and a step that leads away from one meets it not at all.
TEST(Particles_MeetTheNearerSurface)
{
    const float3 from{0.0f, 1.0f, 0.0f};
    const float3 to{0.0f, -1.0f, 0.0f};
    const float3 up{0.0f, 1.0f, 0.0f};
    EXPECT(Near(cpu::ParticleShareTo(from, to, {5.0f, 0.5f, 0.0f}, up, 0.0f), 0.25f, 1e-6f));
    EXPECT(Near(cpu::ParticleShareTo(from, to, {}, up, 0.2f), 0.4f, 1e-6f));
    EXPECT(cpu::ParticleShareTo(from, to, {0.0f, 2.0f, 0.0f}, up, 0.0f) == 0.0f); // nearer already, and goes on in
    EXPECT(cpu::ParticleShareTo(to, from, {}, up, 0.0f) > 1.0f);
    EXPECT(cpu::ParticleShareTo(from, to, {0.0f, -1.5f, 0.0f}, up, 0.0f) > 1.0f);
}

// A particle over a sea of one wave that runs along x, whose water goes round in circles, as Particles.Collide steps it
// where the scene has a sea (ParticleUpdate.hlsli).
struct OverTheSea
{
    gpu::ParticleEmitterData e{};
    float height = 0.5f; // the wave's
    float length = 8.0f;
    float period = 2.5f;
    float chop = 1.0f;    // 0: its water goes up and down
    float current = 0.0f; // m/s along x
    float reach = 0.02f;
    float gravity = 9.81f;
    float3 wind{};
    float3 position{};
    float3 velocity{};
    double time = 0.0;
    u32 strikes = 0;
    bool ends = false;

    struct Water
    {
        float3 p;
        float3 n;
        float rest = 0.0f; // where it is without the wave
    };

    float Phase(float rest, double at) const { return float(6.283185307 * (double(rest) / length - at / period)); }
    float3 Displacement(float rest, double at) const
    {
        const float phase = Phase(rest, at);
        return {chop * height * std::cos(phase) + current * float(at), height * std::sin(phase), 0.0f};
    }
    Water At(float x, double at) const
    {
        Water w;
        for (u32 i = 0; i < 40; ++i)
        {
            w.rest = x - Displacement(w.rest, at).x;
        }
        const float steep = height * 6.2831853f / length;
        const float phase = Phase(w.rest, at);
        w.p = {x, Displacement(w.rest, at).y, 0.0f};
        w.n = normalize(float3(-steep * std::cos(phase), 1.0f - chop * steep * std::sin(phase), 0.0f));
        return w;
    }
    float Over() const { return position.y - At(position.x, time).p.y; }
    float OnIt() const // its height as near to the water as it comes
    {
        const Water w = At(position.x, time);
        return w.p.y + reach / w.n.y;
    }
    void Step(float dt) { Step(dt, dt); }
    void Step(float dt, float seaStep) // (a long frame's particles do not go all of it)
    {
        const float3 push{0.0f, -gravity, 0.0f};
        float3 from = position;
        float3 before = velocity;
        float3 air = wind;
        cpu::ParticleMove(e, position, velocity, air, push, dt);
        const double start = time;
        time += seaStep;
        const Water water = At(position.x, time);
        if (dot(position - water.p, water.n) >= reach)
        {
            return;
        }
        const float over = from.y - At(from.x, start).p.y;
        const float3 moved = Displacement(water.rest, time) - Displacement(water.rest, start);
        float3 drift;
        if (!cpu::ParticleMeetsSea(over, water.p, water.n, moved, reach, dt, 2.0f, position, from, before, velocity,
                                   air, drift))
        {
            return;
        }
        float left = 0.0f;
        const u32 met = cpu::ParticleMeet(e, from, before, position, velocity, water.p, water.n, reach, dt, left);
        strikes += (met & cpu::kParticleStruck) != 0 ? 1 : 0;
        ends = (met & cpu::kParticleRested) != 0;
        position.y = OnIt();
        if (!ends)
        {
            cpu::ParticleGoOn(e, position, velocity, water.p, water.n, reach, air, push, left);
            position.y = std::max(position.y, OnIt());
        }
        velocity += drift;
    }
};

// Drops, flakes and what hovers meet a wave, long or short, wherever and whenever it takes them, at any frame rate, in
// a storm that takes them past a crest in one step, and in a frame that is too long for them but not for the sea; and
// they stay on it or end: never under water.
TEST(Particles_MeetTheWaves)
{
    for (const float rate : {10.0f, 24.0f, 60.0f, 144.0f})
    {
        for (const float fall : {9.0f, 1.0f, 0.0f}) // the speed they come to in still air
        {
            for (u32 i = 0; i < 80; ++i)
            {
                OverTheSea p;
                if (i % 8 >= 4)
                {
                    p.height = 0.07f;
                    p.length = 1.2f;
                    p.period = 0.88f;
                }
                p.gravity = fall > 0.0f ? 9.81f : 0.0f;
                p.e.drag = fall > 0.0f ? p.gravity / fall : 0.0f;
                p.e.friction = i % 4 < 2 ? 0.3f : 1.0f; // (1: it stays with the water it hits)
                p.e.bounce = 0.3f;
                p.wind = {i % 2 == 0 ? 13.0f : 0.0f, 0.0f, 0.0f};
                p.position = {0.37f * float(i), fall > 0.0f ? 0.6f : 0.4f * p.height, 0.0f};
                p.time = 0.61 * i;
                if (p.Over() < 0.0f)
                {
                    continue; // begins in the wave
                }
                float lowest = p.Over();
                for (u32 k = 0; k < u32(8.0f * rate) && !p.ends; ++k)
                {
                    p.Step(1.0f / rate, (k % 7 == 6 ? 2.0f : 1.0f) / rate);
                    lowest = std::min(lowest, p.Over());
                }
                EXPECT(lowest > -1e-3f);
                EXPECT(p.strikes > 0 || p.ends || p.position.y > p.height);
            }
        }
    }
}

// The water throws back what it meets as fast as that came towards it, itself moving. What is under it already sinks or
// rises through it, and what rose above it meets it when it comes down.
TEST(Particles_TheSeaMovesUnderThem)
{
    OverTheSea ball;
    ball.gravity = 0.0f;
    ball.e.bounce = 0.5f;
    ball.position = {0.0f, 0.03f, 0.0f};
    ball.velocity = {0.0f, -3.0f, 0.0f};
    ball.length = 1e6f; // all of it goes up, at 2 pi 0.5 / 2.5 m/s
    ball.chop = 0.0f;
    ball.time = 0.5 * ball.period;
    ball.Step(1.0f / 60.0f);
    const float rise = 6.2831853f * 0.5f / 2.5f;
    EXPECT(ball.strikes == 1 && Near(ball.velocity.y, rise + 0.5f * (3.0f + rise), 0.03f));

    OverTheSea stone; // two centimetres under calm water
    stone.height = 0.0f;
    stone.position = {0.0f, -0.02f, 0.0f};
    OverTheSea bubble; // faster than any wave
    bubble.gravity = 0.0f;
    bubble.position = {0.0f, -0.7f, 0.0f};
    bubble.velocity = {0.0f, 2.0f, 0.0f};
    for (u32 k = 0; k < 120; ++k)
    {
        stone.Step(1.0f / 60.0f);
        bubble.Step(1.0f / 60.0f);
    }
    EXPECT(stone.strikes == 0 && !stone.ends && stone.position.y < -15.0f);
    EXPECT(bubble.strikes == 0 && !bubble.ends && Near(bubble.position.y, 3.3f, 1e-3f));
    bubble.gravity = 9.81f;
    for (u32 k = 0; k < 240 && bubble.strikes == 0; ++k)
    {
        bubble.Step(1.0f / 60.0f);
    }
    EXPECT(bubble.strikes == 1 && bubble.Over() > 0.0f);
}

// Water that flows takes along what drags on it and nothing else: a ball without friction bounces on one place, a leaf
// comes to the current's speed, on a way as long as its speed says.
TEST(Particles_TheSeaTakesThemAlong)
{
    OverTheSea ball;
    ball.height = 0.0f;
    ball.current = 2.0f;
    ball.e.bounce = 0.9f;
    ball.position = {0.0f, 1.0f, 0.0f};
    OverTheSea leaf = ball;
    leaf.e.bounce = 0.0f;
    leaf.e.friction = 0.3f;
    float way = 0.0f;
    for (u32 k = 0; k < 240; ++k)
    {
        ball.Step(1.0f / 60.0f);
        if (!leaf.ends)
        {
            leaf.Step(1.0f / 60.0f);
            way += leaf.velocity.x / 60.0f;
        }
    }
    EXPECT(ball.strikes > 3 && Near(ball.position.x, 0.0f, 1e-3f) && Near(ball.velocity.x, 0.0f, 1e-3f));
    EXPECT(leaf.ends && leaf.velocity.x > 1.8f && leaf.position.x > 0.2f && Near(leaf.position.x, way, 0.05f));
}

Particles Stream(float rate, renderer::ParticleRange lifetime, u32 capacity = 0)
{
    ParticleEmitter e;
    e.name = "Stream";
    e.rate = rate;
    e.lifetime = lifetime;
    e.speed = 1.0f;
    e.capacity = capacity;
    return {.emitters = {e}};
}

// A stream's births fall on its clock, not on the frames: as many after ten seconds at 24 frames a second as at 144,
// and the same particles at the same places but for the rounding.
TEST(Particles_BirthsDoNotDependOnTheFrameRate)
{
    const Particles particles = Stream(37.0f, {0.8f, 1.5f});
    std::vector<std::vector<gpu::ParticleState>> pools;
    std::vector<u32> alive;
    for (const u32 rate : {24u, 144u})
    {
        Run run(particles);
        for (u32 i = 0; i < 10 * rate; ++i)
        {
            run.Step(1.0 / rate);
        }
        alive.push_back(run.pool.alive[0]);
        pools.push_back(run.pool.states);
    }
    EXPECT(alive[0] > 37 && std::abs(int(alive[0]) - int(alive[1])) <= 1);
    u32 same = 0;
    u32 apart = 0;
    for (size_t i = 0; i < pools[0].size(); ++i)
    {
        const gpu::ParticleState& a = pools[0][i];
        const gpu::ParticleState& b = pools[1][i];
        const bool both = a.age < 10.0f && a.seed == b.seed;
        same += both ? 1 : 0;
        apart += both && b.age < 10.0f && !(Near(a.age, b.age, 1e-3f) && Near(a.position, b.position, 0.01f)) ? 1 : 0;
    }
    EXPECT(same + 1 >= alive[0]);
    EXPECT(apart == 0);
}

// Every life's end falls into a step the GPU takes, whatever the frames: what is born at it, and what it leaves behind,
// would be missing.
TEST(Particles_EveryEndIsSeen)
{
    ParticleEmitter burst;
    burst.lifetime = 1.0f;
    burst.bursts = {{.count = 100}};
    ParticleEmitter stream;
    stream.rate = 300.0f;
    stream.duration = 1.0f;
    stream.lifetime = {0.3f, 0.5f};
    for (const double rate :
         {10.5, 24.0, 30.0, 60.0, 144.0}) // (a tenth of a second is the longest frame there is room for)
    {
        Run run({.emitters = {burst, stream}});
        u32 births = 0;
        for (u32 i = 0; i < u32(3.0 * rate); ++i)
        {
            run.Step(1.0 / rate);
            births += run.schedule.Births();
        }
        EXPECT(births == 400);
        EXPECT(run.pool.ended[0] == 100);
        EXPECT(run.pool.ended[1] == 300);
        EXPECT(run.tables.runs.empty());
    }
}

// More births in a step than an emitter has slots: the last ones have them, one each. And what is born at its particles
// chooses among those that are left.
TEST(Particles_ShotsBeyondTheRing)
{
    ParticleEmitter sparks;
    sparks.capacity = 150;
    sparks.lifetime = 2.0f;
    ParticleEmitter smoke;
    smoke.parent = 0;
    smoke.rate = 50.0f;
    smoke.lifetime = 0.5f;
    Run run({.emitters = {sparks, smoke}});
    for (u32 i = 0; i < 60; ++i)
    {
        if (i == 10 || i == 20)
        {
            run.schedule.Emit({.emitter = 0, .count = 100, .position = {1.0f, 0.0f, 0.0f}});
            run.schedule.Emit({.emitter = 0, .count = 100, .position = {5.0f, 0.0f, 0.0f}});
        }
        if (i == 30)
        {
            run.schedule.Emit({.emitter = 0, .count = 1000, .position = {9.0f, 0.0f, 0.0f}});
        }
        run.Step(1.0 / 60.0);
        EXPECT(run.pool.twice == 0);
        EXPECT(RunsHoldTheLiving(run.pool, run.tables, 0) && RunsHoldTheLiving(run.pool, run.tables, 1));
        EXPECT(run.pool.alive[0] == (i < 10 ? 0u : 150u));
        if (i == 10 || i == 20)
        {
            u32 last = 0;
            for (u32 k = 0; k < 150; ++k)
            {
                last += run.pool.states[k].position.x > 3.0f ? 1 : 0;
            }
            EXPECT(last == 100 && run.schedule.Births() >= 150);
        }
        // No parent that this step writes over.
        for (const gpu::ParticleBatch& b : run.tables.batches)
        {
            if (b.parent == gpu::kParticleNone)
            {
                continue;
            }
            for (const gpu::ParticleBatch& a : run.tables.batches)
            {
                for (u32 k = 0; a.emitter == b.parent && k < a.count; ++k)
                {
                    const u32 slot = (a.first + k) % 150;
                    EXPECT((slot + 150 - b.parentFirst) % 150 >= b.parentCount);
                }
            }
        }
    }
}

// An emitter that is born where others hit: a slot for every hit of all of theirs, none while it is switched off, and
// its own particles are parents only once its slots are cleared.
TEST(Particles_BornAtHits)
{
    ParticleEmitter sparks;
    sparks.rate = 1000.0f;
    sparks.lifetime = 1.0f;
    sparks.collide = true;
    sparks.hits = 2;
    sparks.hitEmitter = 1;
    ParticleEmitter chips;
    chips.lifetime = 0.2f;
    chips.capacity = 16; // (less than the hits need)
    ParticleEmitter smoke;
    smoke.parent = 1;
    smoke.rate = 10.0f;
    smoke.lifetime = 0.2f;
    Particles particles{.emitters = {sparks, chips, smoke}};
    ParticleSchedule schedule;
    schedule.Set(particles);
    ParticleTables t;
    for (u32 i = 0; i < 4; ++i)
    {
        schedule.Step(1.0 / 60.0);
        schedule.MakeTables({}, {}, false, t);
        const gpu::ParticleEmitterData& s = t.emitters[0];
        const gpu::ParticleEmitterData& c = t.emitters[1];
        EXPECT(c.capacity >= 2 * s.capacity && s.hitSlot + 2 * s.capacity <= c.capacity);
        EXPECT((s.hits & 0xFFu) == 2);
        bool clears = false;
        for (const gpu::ParticleBatch& b : t.batches)
        {
            clears = clears || (b.emitter == 1 && b.count == c.capacity);
            EXPECT(b.parent != 1 || i >= 1); // the slots were cleared in a step before
        }
        EXPECT(clears == (i == 0));
    }
    particles.emitters[1].enabled = false;
    EXPECT(!schedule.Set(particles));
    schedule.Step(1.0 / 60.0);
    schedule.MakeTables({}, {}, false, t);
    EXPECT((t.emitters[0].hits & 0xFFu) == 0);
}

// An emitter's eddies are a field of the world: a render origin that moves takes none of the air away.
TEST(Particles_EddiesStayInTheWorld)
{
    ParticleEmitter e;
    e.rate = 10.0f;
    e.eddies = 1.0f;
    e.eddySize = 0.7f;
    ParticleSchedule schedule;
    schedule.Set({.emitters = {e}});
    schedule.Step(0.4);
    ParticleTables t;
    const renderer::WorldPosition place{12345.25, 80.5, -54321.75};
    std::vector<float3> found;
    for (const renderer::WorldPosition& origin :
         {renderer::WorldPosition{12344.0, 80.0, -54320.0}, renderer::WorldPosition{12000.0, 0.0, -54000.0},
          renderer::WorldPosition{12345.0, 512.0, -54300.0}})
    {
        schedule.MakeTables(origin, {}, false, t);
        found.push_back(cpu::ParticleEddies(t.emitters[0], (place - origin).ToFloat()));
    }
    EXPECT(length(found[0]) > 0.05f);
    EXPECT(Near(found[0], found[1], 0.02f) && Near(found[0], found[2], 0.02f));
}

// A step that bears more than the emitter has slots for, as those of a long warm-up do, still brings its gas the smoke
// of all of them.
TEST(Particles_LongStepsBringAllTheSmoke)
{
    ParticleEmitter e;
    e.look = renderer::ParticleLook::Gas;
    e.gas = 0;
    e.rate = 100.0f;
    e.lifetime = 0.5f;
    e.gasDensity = 2.0f;
    Particles particles{.emitters = {e}, .gases = {{}}};
    std::vector<double> brought;
    for (const double step : {1.0 / 60.0, 2.0})
    {
        ParticleSchedule schedule;
        schedule.Set(particles);
        ParticleTables t;
        double sum = 0.0;
        for (u32 i = 0; i < u32(std::round(20.0 / step)); ++i)
        {
            schedule.Step(step);
            schedule.MakeTables({}, {}, false, t);
            for (const gpu::ParticleBatch& b : t.batches)
            {
                sum += double(b.count) * double(t.emitters[0].gasDensity);
            }
        }
        brought.push_back(sum);
    }
    EXPECT(std::abs(brought[1] / brought[0] - 1.0) < 0.01);
}

// What lives always lies in the runs the GPU steps, each slot once, while the ring goes round and lifetimes differ,
// with room to spare and with too little.
TEST(Particles_RunsHoldEveryLivingParticle)
{
    for (const u32 capacity : {0u, 100u, 7u, 64u})
    {
        Run run(Stream(211.0f, {0.2f, 1.1f}, capacity));
        const u32 slots = run.schedule.Slots();
        EXPECT(capacity == 0 ? slots >= 232 && slots < 330 : slots == capacity);
        u32 most = 0;
        for (u32 i = 0; i < 600; ++i)
        {
            run.Step(i % 97 == 0 ? 0.09 : 1.0 / 60.0);
            EXPECT(RunsHoldTheLiving(run.pool, run.tables, 0));
            most = std::max(most, run.pool.alive[0]);
        }
        const float expected = 211.0f * 0.65f;
        EXPECT(capacity == 0 ? float(most) > 0.8f * expected : most <= capacity);
        // Switched off, it empties: no runs once the last has died.
        Particles off = run.schedule.Get();
        off.emitters[0].enabled = false;
        EXPECT(!run.schedule.Set(off));
        for (u32 i = 0; i < 80; ++i)
        {
            run.Step(1.0 / 60.0);
        }
        EXPECT(run.pool.alive[0] == 0 && run.tables.runs.empty());
    }
}

// Bursts at their moments, again and again, and an emitter that stops and starts.
TEST(Particles_BurstsAndRounds)
{
    ParticleEmitter e;
    e.lifetime = 0.05f;
    e.bursts = {{.at = 0.25f, .count = 100}, {.at = 0.5f, .count = 10, .every = 0.1f}};
    e.duration = 0.75f; // at 0.25, 0.5, 0.6 and 0.7
    e.repeat = 0.25f;
    e.delay = 1.0f;
    ParticleSchedule schedule;
    schedule.Set({.emitters = {e}});
    std::vector<u32> births;
    for (u32 i = 0; i < 40; ++i) // four seconds, a tenth of a second at a time
    {
        schedule.Step(0.1);
        births.push_back(schedule.Births());
    }
    EXPECT(std::accumulate(births.begin(), births.begin() + 10, 0u) == 0);
    for (u32 round = 0; round < 3; ++round)
    {
        const auto first = births.begin() + 10 + round * 10;
        EXPECT(std::accumulate(first, first + 10, 0u) == 130);
    }
}

// Births per metre of the emitter's way lie on it, evenly, whatever its speed.
TEST(Particles_ATrailLiesAlongTheWay)
{
    ParticleEmitter e;
    e.perMetre = 10.0f;
    e.lifetime = 5.0f;
    e.gravity = 0.0f;
    Run run({.emitters = {e}});
    run.Step(1.0 / 60.0);
    float x = 0.0f;
    for (u32 i = 0; i < 60; ++i)
    {
        x += i < 30 ? 0.05f : 0.15f; // 3 m/s, then 9
        run.schedule.Place(0, {x, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.0f, false);
        run.Step(1.0 / 60.0);
    }
    std::vector<float> places;
    for (const gpu::ParticleState& s : run.pool.states)
    {
        if (s.age < 5.0f)
        {
            places.push_back(s.position.x);
        }
    }
    std::sort(places.begin(), places.end());
    EXPECT(places.size() >= 59 && places.size() <= 61); // 6 metres
    for (size_t i = 1; i < places.size(); ++i)
    {
        EXPECT(places[i] - places[i - 1] < 0.21f);
    }
    // A jump leaves no trail.
    run.schedule.Place(0, {500.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.0f, true);
    run.schedule.Step(1.0 / 60.0);
    EXPECT(run.schedule.Births() == 0);
}

// Born at another's particles: at the place of one that lives, none without one, and each parent has its share.
TEST(Particles_ATrailBehindEveryParticle)
{
    ParticleEmitter chunk;
    chunk.name = "Chunk";
    chunk.bursts = {{.at = 0.0f, .count = 20}};
    chunk.lifetime = 1.0f;
    chunk.speed = {5.0f, 6.0f};
    chunk.spread = 60.0f;
    ParticleEmitter smoke;
    smoke.name = "Smoke";
    smoke.parent = 0;
    smoke.rate = 30.0f; // of each
    smoke.lifetime = 0.5f;
    smoke.gravity = 0.0f;
    smoke.drag = 5.0f;
    Run run({.emitters = {chunk, smoke}});
    for (u32 i = 0; i < 45; ++i)
    {
        run.Step(1.0 / 60.0);
        const gpu::ParticleEmitterData& c = run.tables.emitters[0];
        const gpu::ParticleEmitterData& s = run.tables.emitters[1];
        for (u32 k = s.firstSlot; k < s.firstSlot + s.capacity; ++k)
        {
            const gpu::ParticleState& p = run.pool.states[k];
            if (p.age > 1.0f / 60.0f)
            {
                continue;
            }
            float nearest = 1e9f;
            for (u32 j = c.firstSlot; j < c.firstSlot + c.capacity; ++j)
            {
                nearest = std::min(nearest, length(run.pool.states[j].position - p.position));
            }
            EXPECT(nearest < 0.12f); // no farther than its parent went in a frame
        }
    }
    EXPECT(run.pool.alive[0] == 20);
    EXPECT(run.pool.alive[1] > 280 && run.pool.alive[1] <= 300 + 20); // 20 chunks x 30 a second x half a second
    for (u32 i = 0; i < 60; ++i)
    {
        run.Step(1.0 / 60.0);
    }
    EXPECT(run.pool.alive[0] == 0 && run.pool.alive[1] == 0);
}

// With `parentAge` only at the young ones: chunks that stay draw a trail while they fly, and the births do not grow
// with those that lie about from before.
TEST(Particles_ATrailOfTheYoungOnes)
{
    ParticleEmitter chunk;
    chunk.name = "Chunk";
    chunk.bursts = {{.count = 20}};
    chunk.duration = 0.5f;
    chunk.repeat = 1.5f;
    chunk.lifetime = 0.0f;
    chunk.capacity = 100;
    ParticleEmitter smoke;
    smoke.name = "Smoke";
    smoke.parent = 0;
    smoke.parentAge = 0.5f;
    smoke.rate = 30.0f;
    smoke.lifetime = 0.25f;
    const Particles particles{.emitters = {chunk, smoke}};
    EXPECT(renderer::ParticleCapacity(particles, 1) < 400); // 20 x 30 x a quarter of a second, and a frame's more
    Run run(particles);
    u32 births = 0;
    for (u32 i = 1; i <= 60 * 9; ++i)
    {
        run.Step(1.0 / 60.0);
        births += run.schedule.Births();
        const float since = std::fmod(float(i) / 60.0f, 2.0f); // the last twenty
        if (since > 0.3f && since < 0.45f)
        {
            EXPECT(run.pool.alive[1] >= 130 && run.pool.alive[1] <= 170);
        }
        else if (since > 0.85f)
        {
            EXPECT(run.pool.alive[1] == 0);
        }
    }
    EXPECT(run.pool.alive[0] == 100);
    EXPECT(births > 100 + 5 * 280 && births < 100 + 5 * 340); // five times twenty, for half a second each
}

// The warm-up: what lives in the first frame is what would live had the emitter been going all the while.
TEST(Particles_WarmUp)
{
    Particles particles = Stream(100.0f, 2.0f);
    particles.emitters[0].warmUp = 3.0f;
    ParticleEmitter late;
    late.rate = 100.0f;
    late.lifetime = 2.0f;
    late.warmUp = 0.5f;
    particles.emitters.push_back(late);
    Run run(particles);
    EXPECT(run.schedule.WarmUp() == 3.0f);
    for (u32 i = 0; i < 90; ++i)
    {
        run.schedule.Step(3.0 / 90.0, 3.0 * (90 - i) / 90.0);
        run.schedule.MakeTables({}, {}, false, run.tables);
        run.pool.Step(run.tables, 3.0f / 90.0f);
    }
    EXPECT(run.pool.alive[0] >= 198 && run.pool.alive[0] <= 202);
    EXPECT(run.pool.alive[1] >= 48 && run.pool.alive[1] <= 52);
}

// A value edited at runtime leaves the living alone; a ring that became too small starts again.
TEST(Particles_EditsKeepTheLiving)
{
    Run run(Stream(100.0f, 1.0f));
    for (u32 i = 0; i < 60; ++i)
    {
        run.Step(1.0 / 60.0);
    }
    const u32 alive = run.pool.alive[0];
    Particles edited = run.schedule.Get();
    edited.emitters[0].rate = 90.0f;
    edited.emitters[0].wind = 0.2f;
    edited.emitters[0].size = 0.5f;
    EXPECT(!run.schedule.Set(edited));
    run.Step(1.0 / 60.0);
    EXPECT(run.pool.alive[0] + 3 >= alive);
    edited.emitters[0].rate = 2000.0f;
    EXPECT(run.schedule.Set(edited));
}

// Takes an edit that lays the pool out anew, as ParticleScene does: what the schedule keeps is copied, the warm-up of
// what is new stepped.
void TakeLayout(Run& run, const Particles& edited)
{
    EXPECT(run.schedule.Set(edited));
    std::vector<gpu::ParticleState> states(run.schedule.Slots(), {.age = gpu::kParticleGone});
    for (const renderer::ParticleSlotCopy& c : run.schedule.Kept())
    {
        EXPECT(c.to + c.count <= states.size() && c.from + c.count <= run.pool.states.size());
        std::copy_n(run.pool.states.begin() + c.from, c.count, states.begin() + c.to);
    }
    run.pool.states = std::move(states);
    const float warmUp = run.schedule.WarmUp();
    for (u32 i = 0; warmUp > 0.0f && i < 30; ++i)
    {
        run.schedule.Step(warmUp / 30.0, double(warmUp) * (30 - i) / 30.0);
        run.schedule.MakeTables({}, {}, false, run.tables);
        run.pool.Step(run.tables, warmUp / 30.0f);
    }
}

// A pool laid out anew takes over what lives: emitters added and taken away beside one, one edited beyond its ring or
// down to a smaller one. Every particle is there afterwards, once, its births go on where they were, and what the
// others need of a warm-up passes it by.
TEST(Particles_LiveOnInANewLayout)
{
    Particles particles = Stream(100.0f, {0.5f, 1.0f});
    particles.emitters.push_back(Stream(300.0f, 0.4f).emitters[0]);
    particles.emitters[1].name = "Other";
    Run run(particles);
    const auto living = [&](u32 emitter)
    {
        std::vector<u32> seeds;
        const gpu::ParticleEmitterData& e = run.tables.emitters[emitter];
        for (u32 i = e.firstSlot; i < e.firstSlot + e.capacity; ++i)
        {
            const gpu::ParticleState& s = run.pool.states[i];
            if (s.age >= 0.0f && s.age < cpu::ParticleLifetime(e, s.seed))
            {
                seeds.push_back(s.seed);
            }
        }
        std::ranges::sort(seeds);
        return seeds;
    };
    for (u32 i = 0; i < 137; ++i)
    {
        run.Step(1.0 / 60.0);
    }
    // One before it with a warm-up, then that away again; its rate beyond its ring, and far down.
    ParticleEmitter late = Stream(500.0f, 0.5f).emitters[0];
    late.name = "Late";
    late.warmUp = 2.0f;
    Particles more = particles;
    more.emitters.insert(more.emitters.begin(), late);
    Particles faster = particles;
    faster.emitters[0].rate = 1000.0f;
    Particles slower = particles;
    slower.emitters[0].rate = 60.0f;
    struct Edit
    {
        const Particles& particles;
        u32 was, is; // the stream's number before and after
    };
    for (const Edit& edit : {Edit{more, 0, 1}, Edit{particles, 1, 0}, Edit{faster, 0, 0}, Edit{slower, 0, 0}})
    {
        run.schedule.MakeTables({}, {}, false, run.tables);
        const std::vector<u32> before = living(edit.was);
        TakeLayout(run, edit.particles);
        run.schedule.MakeTables({}, {}, false, run.tables);
        const std::vector<u32> after = living(edit.is);
        EXPECT(before.size() > 30);
        if (&edit.particles == &slower) // (more of them than the ring now holds)
        {
            EXPECT(after.size() <= run.tables.emitters[0].capacity && !after.empty());
            EXPECT(std::ranges::includes(before, after));
        }
        else
        {
            EXPECT(after == before);
        }
        for (u32 i = 0; i < 90; ++i)
        {
            run.Step(1.0 / 60.0);
            for (u32 k = 0; k < u32(edit.particles.emitters.size()); ++k)
            {
                EXPECT(RunsHoldTheLiving(run.pool, run.tables, k));
            }
        }
    }
}

// Whichever emitters come and go in one edit, the others stay themselves: between those there were, one gone and
// another come in the same edit, the first of several alike gone, one that is carried and the description says is still
// where it began, one whose parent is edited. What comes in the place of another is itself: a blast in another place,
// and with another seed also in the same one.
TEST(Particles_EveryEmitterFindsItself)
{
    const auto emitter = [](std::string name, float x, float rate = 50.0f)
    {
        ParticleEmitter e = Stream(rate, 1.0f).emitters[0];
        e.name = std::move(name);
        e.position = {x, 0.0f, 0.0f};
        return e;
    };
    const auto with = [](ParticleEmitter e, const auto& change)
    {
        change(e);
        return e;
    };
    const ParticleEmitter a = emitter("A", 1.0f);
    const ParticleEmitter b = emitter("B", 2.0f);
    const ParticleEmitter c = emitter("C", 3.0f);
    const ParticleEmitter x = emitter("X", 4.0f);
    const ParticleEmitter c2 = emitter("C", 5.0f);
    const ParticleEmitter c3 = emitter("C", 6.0f);
    const ParticleEmitter a2000 = emitter("A", 1.0f, 2000.0f);
    const ParticleEmitter bSeed = with(b, [](ParticleEmitter& e) { e.seed = 7; });
    const ParticleEmitter bNamed = with(b, [](ParticleEmitter& e) { e.name = "Bee"; });
    const auto smoke = [&](i32 parent)
    { return with(emitter("Smoke", 0.0f, 1.0f), [&](ParticleEmitter& e) { e.parent = parent; }); };
    const auto unnamed = [&](renderer::ParticleLook look, float rate, i32 parent = -1)
    {
        return with(emitter("", 0.0f, rate),
                    [&](ParticleEmitter& e)
                    {
                        e.look = look;
                        e.parent = parent;
                    });
    };
    constexpr auto kSoft = renderer::ParticleLook::Soft;
    constexpr auto kStreak = renderer::ParticleLook::Streak;
    constexpr u32 kNew = ~0u;
    struct Edit
    {
        std::vector<ParticleEmitter> before, now;
        std::vector<u32> was; // for each now
        u32 carried = kNew;   // of those before
        bool anew = true;     // the pool is laid out anew
    };
    const std::vector<Edit> edits = {
        {{a, b, c}, {a, x, b, x, c}, {0, kNew, 1, kNew, 2}},
        {{a, b, c}, {a, c, x}, {0, 2, kNew}},
        {{a, c, c2, b}, {a, c2, b}, {0, 2, 3}},
        {{c, c2}, {c2, c3}, {1, kNew}},
        {{a, b, c}, {c, a}, {2, 0}, 2},
        {{a, b, c}, {a, c2, b}, {0, kNew, 1}},
        {{a, smoke(0), b, smoke(2)}, {b, smoke(0)}, {2, 3}},
        {{a, smoke(0)}, {x, a2000, smoke(1)}, {kNew, 0, 1}},
        {{a, b}, {a, x, x}, {0, kNew, kNew}},
        {{a, b}, {a, bSeed}, {0, kNew}},
        {{a, b}, {a, bNamed}, {0, 1}, kNew, false},
        {{a, c}, {a, c2}, {0, 1}, kNew, false},
        {{a, unnamed(kSoft, 1.0f, 0), unnamed(kStreak, 1.0f, 0)},
         {a2000, unnamed(kStreak, 1.0f, 0), unnamed(kSoft, 1.0f, 0)},
         {0, 2, 1}},
        {{unnamed(kSoft, 50.0f), b}, {unnamed(kSoft, 70.0f), b, x}, {0, 1, kNew}},
        {{unnamed(kSoft, 50.0f), unnamed(kStreak, 50.0f)}, {unnamed(kStreak, 70.0f)}, {kNew}},
    };
    for (const Edit& edit : edits)
    {
        Particles particles;
        particles.emitters = edit.before;
        Run run(particles);
        for (u32 i = 0; i < 60; ++i)
        {
            if (edit.carried != kNew)
            {
                run.schedule.Place(edit.carried, {0.0f, 0.1f * float(i), 0.0f}, {0.0f, 1.0f, 0.0f}, 0.0f, false);
            }
            run.Step(1.0 / 60.0);
        }
        std::vector<u32> first;
        first.reserve(edit.before.size());
        for (u32 i = 0; i < u32(edit.before.size()); ++i)
        {
            first.push_back(run.schedule.SlotsOf(i).first);
        }
        particles.emitters = edit.now;
        EXPECT(run.schedule.Set(particles) == edit.anew);
        for (u32 i = 0; i < u32(edit.now.size()) && edit.anew; ++i)
        {
            const auto [slot, count] = run.schedule.SlotsOf(i);
            u32 was = kNew;
            for (const renderer::ParticleSlotCopy& kept : run.schedule.Kept())
            {
                if (kept.to >= slot && kept.to < slot + count)
                {
                    was = u32(std::ranges::upper_bound(first, kept.from) - first.begin()) - 1;
                }
            }
            EXPECT(was == edit.was[i]);
            EXPECT(run.schedule.GoesOn(i) == (edit.was[i] != kNew));
        }
    }
}

// Another seed is another emitter, of sprites and of bodies: nothing that lived goes on, and its burst goes off again.
TEST(Particles_AnotherSeedBeginsAnew)
{
    for (const renderer::ParticleLook look : {renderer::ParticleLook::Soft, renderer::ParticleLook::Mesh})
    {
        Particles particles = Stream(0.0f, 5.0f, 50);
        particles.emitters[0].bursts = {{.count = 20}};
        particles.emitters[0].look = look;
        ParticleSchedule schedule;
        ParticleTables tables;
        const auto births = [&]
        {
            schedule.Step(1.0 / 60.0);
            schedule.MakeTables({}, {}, false, tables);
            return tables.births.particles + tables.bodyBirths.particles;
        };
        schedule.Set(particles);
        EXPECT(births() == 20);
        EXPECT(births() == 0);
        particles.emitters[0].seed = 7;
        EXPECT(schedule.Set(particles));
        EXPECT(!schedule.GoesOn(0) && schedule.Kept().empty());
        EXPECT(births() == 20);
        EXPECT(births() == 0);
    }
}

// A ring that grew after it had gone round holds what was copied into it, no slot of which nothing is known.
TEST(Particles_AGrownRingHoldsWhatWasKept)
{
    Run run(Stream(8.0f, 0.0f, 8));
    for (u32 i = 0; i < 120; ++i)
    {
        run.Step(1.0 / 60.0);
    }
    EXPECT(run.tables.stages[0].flying.particles == 8);
    TakeLayout(run, Stream(8.0f, 0.0f, 16));
    run.schedule.Hold();
    run.schedule.MakeTables({}, {}, false, run.tables);
    EXPECT(run.tables.stages[0].flying.particles == 8);
    for (u32 i = 0; i < 120; ++i)
    {
        run.Step(1.0 / 60.0);
        EXPECT(run.tables.stages[0].flying.particles == run.pool.alive[0]);
    }
    EXPECT(run.pool.alive[0] == 16);
}

// A new lifetime is that of the living too: those that live longer now stay in the runs, whether their ring stays or
// grows, and those older than it are gone, and out of the runs once none can be younger.
TEST(Particles_ANewLifetimeIsForTheLivingToo)
{
    for (const bool grows : {false, true})
    {
        Particles particles = Stream(0.0f, 1.0f, 100);
        particles.emitters[0].bursts = {{.count = 80}};
        Run run(particles);
        for (u32 i = 0; i < 30; ++i)
        {
            run.Step(1.0 / 60.0);
        }
        particles.emitters[0].lifetime = 3.0f;
        particles.emitters[0].capacity = grows ? 200 : 100;
        if (grows)
        {
            TakeLayout(run, particles);
        }
        else
        {
            EXPECT(!run.schedule.Set(particles));
        }
        for (u32 i = 0; i < 120; ++i)
        {
            run.Step(1.0 / 60.0);
            EXPECT(run.pool.alive[0] == 80);
        }
        // To forever and back again, then shorter than they are old.
        for (const float life : {0.0f, 3.0f, 0.5f})
        {
            EXPECT(run.pool.alive[0] == 80);
            particles.emitters[0].lifetime = life;
            EXPECT(!run.schedule.Set(particles));
            run.Step(1.0 / 60.0);
        }
        EXPECT(run.pool.alive[0] == 0);
        for (u32 i = 0; i < 40; ++i)
        {
            run.Step(1.0 / 60.0);
        }
        EXPECT(run.tables.stages[0].flying.particles == 0);
    }
}

// Shots wait for their emitter through an edit that lays the pool out anew, also those of one that has yet to begin:
// bodies whose ground is still streaming in.
TEST(Particles_ShotsSurviveANewLayout)
{
    Particles particles = Stream(10.0f, 1.0f);
    ParticleEmitter chunks = Stream(0.0f, 5.0f, 50).emitters[0];
    chunks.look = renderer::ParticleLook::Mesh;
    chunks.name = "Chunks";
    particles.emitters.push_back(chunks);
    ParticleSchedule schedule;
    ParticleTables tables;
    schedule.Set(particles);
    schedule.HoldBodies(true);
    schedule.Step(1.0 / 60.0);
    schedule.Emit({.emitter = 1, .count = 7});
    schedule.Emit({.emitter = 0, .count = 5});
    particles.emitters.insert(particles.emitters.begin(), Stream(10.0f, 1.0f).emitters[0]);
    particles.emitters[0].name = "New";
    EXPECT(schedule.Set(particles));
    schedule.Step(1.0 / 60.0);
    schedule.MakeTables({}, {}, false, tables);
    EXPECT(tables.births.particles >= 5 && tables.births.particles <= 7 && tables.bodyBirths.particles == 0);
    schedule.HoldBodies(false);
    schedule.Step(1.0 / 60.0);
    schedule.MakeTables({}, {}, false, tables);
    EXPECT(tables.births.particles <= 2 && tables.bodyBirths.particles == 7);
    // One whose emitter is taken away is none.
    schedule.Emit({.emitter = 0, .count = 5});
    particles.emitters.erase(particles.emitters.begin());
    EXPECT(schedule.Set(particles));
    schedule.Step(1.0 / 60.0);
    schedule.MakeTables({}, {}, false, tables);
    EXPECT(tables.births.particles <= 1 && tables.bodyBirths.particles == 0);
}

// What a description may not say.
TEST(Particles_Validate)
{
    const auto problem = [](const Particles& p) { return renderer::ValidateParticles(p, 1, 1); };
    EXPECT(problem(Stream(10.0f, 1.0f)).empty());
    EXPECT(!problem(Stream(10.0f, 0.0f)).empty());     // a stream of what never dies, without a capacity
    EXPECT(problem(Stream(10.0f, 0.0f, 100)).empty()); // with one, the oldest give way
    EXPECT(!problem(Stream(-1.0f, 1.0f)).empty());
    EXPECT(!problem(Stream(1.0f, {2.0f, 1.0f})).empty());
    Particles p = Stream(10.0f, 1.0f);
    p.emitters[0].look = renderer::ParticleLook::Mesh;
    EXPECT(!problem(p).empty());
    p.emitters[0].meshes = {{.mesh = 0, .material = 0}};
    EXPECT(problem(p).empty());
    p.emitters[0].meshes = {{.mesh = 1, .material = 0}};
    EXPECT(!problem(p).empty());
    // No circles of births.
    p = Stream(10.0f, 1.0f);
    p.emitters.push_back(p.emitters[0]);
    p.emitters[0].hits = 2;
    p.emitters[0].hitEmitter = 1;
    p.emitters[1].rate = 0.0f;
    EXPECT(problem(p).empty());
    EXPECT(renderer::ParticleCapacity(p, 1) >= 2 * renderer::ParticleCapacity(p, 0));
    p.emitters[0].hits = 0;
    p.emitters[0].hitEmitter = -1;
    p.emitters[1].parent = 0;
    EXPECT(problem(p).empty());
    p.emitters[0].parent = 1;
    EXPECT(problem(p).find("circle") != std::string::npos);
}

// What is not finite is refused by its name, wherever it stands: in an emitter, a range, a curve, a force, a gas.
TEST(Particles_ValidateNamesWhatIsNotFinite)
{
    constexpr float kNever = std::numeric_limits<float>::infinity();
    const float nothing = std::nanf("");
    Particles good = Stream(10.0f, 1.0f);
    good.forces.resize(1);
    good.gases.resize(1);
    EXPECT(renderer::ValidateParticles(good, 1, 1).empty());
    const auto names = [&](const char* key, auto&& spoil)
    {
        for (const float value : {kNever, -kNever, nothing})
        {
            Particles p = good;
            spoil(p, value);
            const std::string problem = renderer::ValidateParticles(p, 1, 1);
            if (problem.find(std::format("'{}'", key)) == std::string::npos)
            {
                std::fprintf(stderr, "  %s = %f: '%s'\n", key, double(value), problem.c_str());
                return false;
            }
        }
        return true;
    };
    EXPECT(names("position", [](Particles& p, float v) { p.emitters[0].position.z = v; }));
    EXPECT(names("gravity", [](Particles& p, float v) { p.emitters[0].gravity = v; }));
    EXPECT(names("buoyancy", [](Particles& p, float v) { p.emitters[0].buoyancy = v; }));
    EXPECT(names("cooling", [](Particles& p, float v) { p.emitters[0].cooling = v; }));
    EXPECT(names("drag", [](Particles& p, float v) { p.emitters[0].drag = v; }));
    EXPECT(names("speed", [](Particles& p, float v) { p.emitters[0].speed.min = v; }));
    EXPECT(names("speed", [](Particles& p, float v) { p.emitters[0].speed.max = v; }));
    EXPECT(names("opacity", [](Particles& p, float v) { p.emitters[0].opacity = v; }));
    EXPECT(names("sizeCurve", [](Particles& p, float v) { p.emitters[0].sizeCurve.keys = {{0.0f, v}}; }));
    EXPECT(names("emission", [](Particles& p, float v) { p.emitters[0].emission.keys = {{0.0f, {1.0f, v, 1.0f}}}; }));
    EXPECT(names("bursts", [](Particles& p, float v) { p.emitters[0].bursts = {{v, 1, 0.0f}}; }));
    EXPECT(names("strength", [](Particles& p, float v) { p.forces[0].strength = v; }));
    EXPECT(names("axis", [](Particles& p, float v) { p.forces[0].axis.x = v; }));
    EXPECT(names("windDrag", [](Particles& p, float v) { p.gases[0].windDrag = v; }));
    EXPECT(names("buoyancy", [](Particles& p, float v) { p.gases[0].buoyancy = v; }));
}

// The slots of a long chain of trails, each born at the young ones of the one before, are counted link by link: worked
// out anew from every link they would take 2^40 steps.
TEST(Particles_CountsTheSlotsOfALongChain)
{
    Particles chain = Stream(20.0f, 0.5f);
    for (i32 i = 1; i < 40; ++i)
    {
        ParticleEmitter e;
        e.parent = i - 1;
        e.parentAge = 1.0f;
        e.rate = 0.1f;
        chain.emitters.push_back(e);
    }
    // 20 in 0.6 s of the first (and what the rounding adds); then for each living parent 0.1 x 1.1, at least one.
    EXPECT(renderer::ValidateParticles(chain, 0, 0).empty());
    const std::vector<u32> slots = renderer::ParticleCapacities(chain);
    EXPECT(slots.size() == 40 && slots[0] == 13 && slots[1] == 2 && slots[39] == 1);
    EXPECT(renderer::ParticleCapacity(chain, 1) == slots[1]);
    // The most there may be, all of them behind each other and each named before its parent.
    Particles longest = Stream(1.0f, 1.0f, 1);
    longest.emitters.resize(gpu::kMaxParticleEmitters);
    for (u32 i = 0; i + 1 < u32(longest.emitters.size()); ++i)
    {
        longest.emitters[i] = ParticleEmitter{};
        longest.emitters[i].rate = 1.0f;
        longest.emitters[i].capacity = 1;
        longest.emitters[i].parent = i32(i) + 1;
    }
    longest.emitters.back() = Stream(1.0f, 1.0f, 1).emitters[0];
    EXPECT(renderer::ValidateParticles(longest, 0, 0).empty());
}

// Slots, bodies and their meshes are bounded over all emitters: what a scene could not hold would stop it.
TEST(Particles_ValidateBoundsAllTogether)
{
    Particles p;
    p.emitters.assign(16, Stream(1.0f, 1.0f, renderer::kMaxParticleCapacity).emitters[0]);
    EXPECT(renderer::ValidateParticles(p, 1, 1).empty());
    p.emitters.push_back(Stream(1.0f, 1.0f, 1).emitters[0]);
    EXPECT(renderer::ValidateParticles(p, 1, 1).find("slots together") != std::string::npos);
    ParticleEmitter chips = Stream(1.0f, 1.0f, 1u << 18).emitters[0];
    chips.look = renderer::ParticleLook::Mesh;
    chips.meshes = {{}};
    p.emitters.assign(4, chips);
    EXPECT(renderer::ValidateParticles(p, 1, 1).empty());
    p.emitters.push_back(chips);
    EXPECT(renderer::ValidateParticles(p, 1, 1).find("bodies") != std::string::npos);
    chips.capacity = 1;
    chips.meshes.assign(renderer::kMaxParticleMeshes + 1, {});
    p.emitters = {chips};
    EXPECT(renderer::ValidateParticles(p, 1, 1).find("meshes together") != std::string::npos);
}

// An emitter that gives the births at another's hits gives no others: what it says of them is refused, not ignored.
TEST(Particles_ValidateBirthsAtHits)
{
    Particles good = Stream(10.0f, 1.0f);
    good.emitters.resize(3);
    good.emitters[0].name = "Drops";
    good.emitters[0].hitEmitter = 1;
    good.emitters[0].hits = 2;
    good.emitters[1].name = "Splash";
    good.emitters[2].rate = 1.0f;
    EXPECT(renderer::ValidateParticles(good, 0, 0).empty());
    const auto refused = [&](auto&& change)
    {
        Particles p = good;
        change(p.emitters[1]);
        const std::string problem = renderer::ValidateParticles(p, 0, 0);
        const bool named =
            problem.find("'Splash'") != std::string::npos && problem.find("'Drops'") != std::string::npos;
        p.emitters[0].hits = 0; // nothing is born there: it may have births of its own
        return named && renderer::ValidateParticles(p, 0, 0).empty();
    };
    EXPECT(refused([](ParticleEmitter& e) { e.rate = 1.0f; }));
    EXPECT(refused([](ParticleEmitter& e) { e.perMetre = 1.0f; }));
    EXPECT(refused([](ParticleEmitter& e) { e.bursts = {{.count = 5}}; }));
    EXPECT(refused([](ParticleEmitter& e) { e.parent = 2; }));
}

// An emitter born at others' hits has a slot for each birth at each of their particles: its own capacity can only add
// to that. Where so many are not to be had it is refused.
TEST(Particles_HitsHaveRoomWhateverTheCapacity)
{
    Particles particles = Stream(10.0f, 1.0f, 100);
    particles.emitters.push_back(Stream(10.0f, 1.0f, 20).emitters[0]);
    particles.emitters.resize(3);
    particles.emitters[0].hitEmitter = 2;
    particles.emitters[0].hits = 3;
    particles.emitters[1].hitEmitter = 2;
    particles.emitters[1].hits = 1;
    for (const u32 capacity : {0u, 1u, 319u, 320u, 500u})
    {
        particles.emitters[2].capacity = capacity;
        const u32 slots = std::max(capacity, 3u * 100u + 20u);
        EXPECT(renderer::ParticleCapacity(particles, 2) == slots);
        EXPECT(renderer::ValidateParticles(particles, 0, 0).empty());
        EXPECT(Run(particles).schedule.Slots() == 100 + 20 + slots); // the schedule gives it as many
    }
    Particles placed = particles; // bodies of the scene: there are as many as it placed
    placed.emitters[2].look = renderer::ParticleLook::Mesh;
    placed.emitters[2].instanceCount = 319;
    EXPECT(renderer::ValidateParticles(placed, 1, 1).find("need 320 slots") != std::string::npos);
    placed.emitters[2].instanceCount = 320;
    EXPECT(renderer::ValidateParticles(placed, 1, 1).empty());
    particles.emitters[0].capacity = renderer::kMaxParticleCapacity;
    for (const u32 capacity : {0u, 500u})
    {
        particles.emitters[2].capacity = capacity;
        EXPECT(renderer::ValidateParticles(particles, 0, 0).find("others' hits need") != std::string::npos);
    }
}

// An emitter that only gives shots has room for them; so has what is born at their particles.
TEST(Particles_ShotsFindRoom)
{
    Particles particles;
    particles.emitters.resize(2);
    particles.emitters[0].lifetime = 1.0f;
    particles.emitters[0].gravity = 0.0f;
    particles.emitters[1].parent = 0;
    particles.emitters[1].parentAge = 0.5f;
    particles.emitters[1].rate = 10.0f;
    particles.emitters[1].lifetime = 0.4f;
    EXPECT(renderer::ParticleCapacity(particles, 0) == renderer::kParticleShotSlots);
    EXPECT(renderer::ParticleCapacity(particles, 1) >= 5 * renderer::kParticleShotSlots);
    particles.emitters[1] = {};
    Run run(particles);
    run.schedule.Emit({.emitter = 0, .count = 300});
    run.Step(1.0 / 60.0);
    EXPECT(run.pool.alive[0] == 300);
    particles.emitters[0].capacity = 100; // where it says how many, that counts
    EXPECT(renderer::ParticleCapacity(particles, 0) == 100);
}

// A scene keeps the instances it was made with: it takes particles with fewer bodies, not with more.
TEST(Particles_ASceneTakesNoMoreBodiesThanItHolds)
{
    airtest::Headless h({});
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    ParticleEmitter chips;
    chips.look = renderer::ParticleLook::Mesh;
    chips.meshes = {{}};
    chips.bursts = {{.count = 20}};
    desc.particles.emitters = {chips};
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    EXPECT(h.scene->Desc().bodyCount == 20);
    Particles edited = h.scene->Desc().particles;
    edited.emitters[0].bursts[0].count = 10;
    EXPECT(h.scene->TakesParticles(edited));
    edited.emitters[0].bursts[0].count = 21;
    EXPECT(!h.scene->TakesParticles(edited));
    edited.emitters[0].bursts[0].count = 20;
    edited.emitters[0].capacity = 21;
    EXPECT(!h.scene->TakesParticles(edited));
}

Particles Everything()
{
    ParticleEmitter sparks;
    sparks.name = "Sparks";
    sparks.position = {0.0f, 1.0f, 0.0f};
    sparks.rate = 5000.0f;
    sparks.lifetime = {0.5f, 1.0f};
    sparks.speed = {2.0f, 4.0f};
    sparks.spread = 40.0f;
    sparks.look = renderer::ParticleLook::Streak;
    sparks.collide = true;
    sparks.hitEmitter = 1;
    sparks.hits = 2;
    ParticleEmitter chips;
    chips.name = "Chips";
    chips.lifetime = 0.2f;
    chips.speed = 1.0f;
    chips.collide = true;
    ParticleEmitter smoke;
    smoke.name = "Smoke";
    smoke.rate = 200.0f;
    smoke.lifetime = 3.0f;
    smoke.gravity = 0.0f;
    smoke.drag = 2.0f;
    smoke.eddies = 0.4f;
    smoke.look = renderer::ParticleLook::Smoke;
    smoke.warmUp = 1.0f;
    return {.emitters = {sparks, chips, smoke}, .forces = {{.type = renderer::ParticleForceType::Vortex}}};
}

// The shadows' cells on the CPU, filled and summed as Particles.Deposit and Particles.Transmit do.
struct Shade
{
    gpu::ParticleShadeData data;
    std::vector<float> depths;

    Shade(const renderer::WorldPosition& origin, float3 camera, float3 forward, float3 sun)
        : data(renderer::MakeParticleShade(origin, camera, forward, sun, 0)),
          depths(gpu::ParticleShadeIndex(gpu::kParticleShadeLevels, 0, 0, 0), 0.0f)
    {
    }
    void Deposit(float3 p, float radius, float amount)
    {
        const float3 axes = gpu::ParticleShadeAxes(data, p);
        const float fineness = cpu::ParticleShadeFineness(data, radius);
        float rest = 1.0f;
        for (u32 level = u32(fineness); level < gpu::kParticleShadeLevels && rest > 0.0f; ++level)
        {
            const float share =
                cpu::ParticleShadeShare(level, fineness, cpu::ParticleShadeInside(data, level, axes), rest);
            rest -= share;
            const float cell = gpu::ParticleShadeCell(data, level);
            const float3 at = gpu::ParticleShadeAt(data, level, axes);
            const float2 reach = cpu::ParticleShadeReach(data, level, radius);
            const cpu::ParticleShadeSpan x = cpu::ParticleShadeSpanOf(at.x, reach.x);
            const cpu::ParticleShadeSpan y = cpu::ParticleShadeSpanOf(at.y, reach.x);
            const cpu::ParticleShadeSpan z = cpu::ParticleShadeSpanOf(at.z, reach.y);
            for (u32 i = 0; share > 0.0f && i < 343; ++i)
            {
                const u32 a = i % 7;
                const u32 b = i / 7 % 7;
                const u32 c = i / 49;
                const float there = amount * share / (cell * cell) * x.share[a] * y.share[b] * z.share[c];
                if (there > 0.0f)
                {
                    depths[gpu::ParticleShadeIndex(level, u32(x.first) + a, u32(y.first) + b, u32(z.first) + c)] +=
                        there;
                }
            }
        }
    }
    void Transmit()
    {
        for (u32 level = 0; level < gpu::kParticleShadeLevels; ++level)
        {
            for (u32 column = 0; column < gpu::kParticleShadeCells * gpu::kParticleShadeCells; ++column)
            {
                float above = 0.0f;
                for (u32 z = gpu::kParticleShadeSlices; z-- > 0;)
                {
                    float& cell = depths[gpu::ParticleShadeIndex(level, column, 0, z)];
                    const float here = cell;
                    cell = above + 0.5f * here;
                    above += here;
                }
            }
        }
    }
    float Depth(float3 p) const
    {
        cpu::gShadeDepths = &depths;
        return cpu::ParticleShadeDepth(data, gpu::ParticleShadeAxes(data, p));
    }
    // All that is taken of the light that comes down on a plane `below` metres under p, summed over it.
    float Taken(float3 p, float below, float reach, float step) const
    {
        double sum = 0.0;
        const int steps = int(std::ceil(reach / step));
        for (int y = -steps; y <= steps; ++y)
        {
            for (int x = -steps; x <= steps; ++x)
            {
                sum += Depth(p - data.sun * below + data.right * (float(x) * step) + data.up * (float(y) * step));
            }
        }
        return float(sum * step * step);
    }
};

const float3 kAfternoon = normalize(float3(0.6f, 0.5f, -0.4f));
const float3 kAhead(0.0f, 0.0f, -1.0f);

// What a particle takes of the sun's light is missing below it, all of it and no more, however large it is and wherever
// it is, at half of its size's depth as well as far below; nothing is missing above it.
TEST(Particles_ShadowsHoldWhatIsTaken)
{
    for (const float radius : {0.01f, 0.1f, 0.35f, 1.3f, 6.0f, 20.0f})
    {
        for (const float3 at : {float3(0.0f, 0.0f, 0.0f), float3(3.17f, 1.4f, -2.2f), float3(-31.3f, 4.0f, 12.6f)})
        {
            Shade shade({}, {0.3f, 1.7f, 0.2f}, kAhead, kAfternoon);
            shade.Deposit(at, radius, 0.8f);
            shade.Transmit();
            const float reach = 4.0f * std::max(radius, 0.5f) + 8.0f;
            const float step = std::max(radius, 0.125f) * 0.25f;
            const float below = shade.Taken(at, 3.0f * radius + 10.0f, reach, std::max(step, reach / 160.0f));
            EXPECT(Near(below, 0.8f, 0.03f));
            EXPECT(shade.Depth(at + kAfternoon * (4.0f * radius + 16.0f)) == 0.0f);
            // At its own middle about half of it stands before the sun, which it leaves out for itself.
            const float own = cpu::ParticleShadeOwn(shade.data, gpu::ParticleShadeAxes(shade.data, at), radius, 0.8f);
            EXPECT(Near(shade.Depth(at) / own, 1.0f, 0.002f));
        }
    }
}

// Nothing jumps as a particle drifts and grows and as the camera flies past at 9 m/s: the depth below it goes from
// frame to frame by a small part of the deepest it gets.
TEST(Particles_ShadowsDoNotJump)
{
    float before = 0.0f;
    float3 eye(-20.0f, 1.7f, 3.0f);
    float3 p(0.0f, 1.0f, 0.0f);
    float radius = 0.05f;
    float most = 0.0f;
    float deepest = 0.0f;
    for (u32 i = 0; i < 300; ++i)
    {
        eye = eye + float3(0.15f, 0.01f, -0.02f);
        p = p + float3(0.011f, 0.007f, -0.004f);
        radius *= 1.01f;
        Shade shade({}, eye, kAhead, kAfternoon);
        // As deep a puff whatever its size: what it takes grows with its cross section.
        const float wide = std::max(radius, 0.125f);
        shade.Deposit(p, radius, wide * wide);
        shade.Transmit();
        const float depth = shade.Depth(p - kAfternoon * (2.0f * radius + 1.0f));
        most = i > 0 ? std::max(most, std::abs(depth - before)) : 0.0f;
        deepest = std::max(deepest, depth);
        before = depth;
    }
    EXPECT(deepest > 0.2f);
    EXPECT(most < 0.06f * deepest);
}

// The cells are the world's: where the camera turns, steps or the render origin follows it, a place is as shaded as it
// was.
TEST(Particles_ShadowsStayInTheWorld)
{
    const float3 puffs[] = {{0.2f, 1.0f, 0.3f}, {0.5f, 1.3f, 0.1f}, {-0.4f, 2.0f, -0.2f}};
    const auto depth = [&](const renderer::WorldPosition& origin, float3 eye, float3 forward)
    {
        const float3 shift = origin.ToFloat();
        Shade shade(origin, eye - shift, forward, kAfternoon);
        for (const float3 p : puffs)
        {
            shade.Deposit(p - shift, 0.3f, 0.5f);
        }
        shade.Transmit();
        return shade.Depth(float3(-0.35f, 0.2f, 0.45f) - shift);
    };
    const float still = depth({}, {0.0f, 1.7f, 5.0f}, kAhead);
    EXPECT(still > 0.1f);
    for (const float3 eye : {float3(0.04f, 1.7f, 5.0f), float3(0.9f, 1.2f, 4.0f), float3(-1.7f, 1.7f, 3.0f)})
    {
        EXPECT(Near(depth({}, eye, kAhead), still, 0.004f * still));
        EXPECT(Near(depth({512.0, 0.0, -256.0}, eye, kAhead), still, 0.01f * still));
        EXPECT(Near(depth({}, eye, normalize(float3(0.5f, -0.1f, -1.0f))), still, 0.004f * still));
    }
}

// A scene's particles take their passes in the frames they step: births, then what flies and what collides, the hits'
// children before those that hit; the pool goes to what draws it. A scene without particles has none of it.
TEST(Particles_Passes)
{
    airtest::Headless h({});
    renderer::FrameResult before = h.Frame();
    EXPECT(before.validationErrors.empty());
    EXPECT(!airtest::ContainsLine(before.commands, "Particles."));

    renderer::SceneDesc desc = scenes::MakeCornellBox();
    desc.particles = Everything();
    EXPECT(renderer::Validate(desc).empty());
    h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
    h.scene->SetTimeStep(1.0f / 60.0f);
    renderer::FrameResult first = h.Frame();
    EXPECT(first.validationErrors.empty());
    EXPECT(airtest::CountLines(first.commands, "SetPipeline pipeline 'Particles.Update'") == 31); // the warm-up's too
    for (u32 i = 0; i < 6; ++i)
    {
        if (i == 3)
        {
            h.scene->EmitParticles({.emitter = 0, .count = 100, .position = {0.5f, 0.5f, 0.0f}});
        }
        renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(airtest::CountLines(frame.commands, "SetPipeline pipeline 'Particles.Spawn'") == 1);
        EXPECT(airtest::CountLines(frame.commands, "SetPipeline pipeline 'Particles.Update'") == 1);
        EXPECT(airtest::CountLines(frame.commands, "SetPipeline pipeline 'Particles.Collide'") == 2);
        const renderer::GpuScene& gpu = h.scene->Get();
        EXPECT(gpu.particles.runCount > 0 && gpu.particles.slots == h.scene->GetParticleStats().capacity);
        EXPECT(h.scene->GetParticleStats().births >= (i == 3 ? 100u : 1u));
        EXPECT(gpu.particles.shade == gpu::kInvalidIndex); // (no sun, and none of them shades)
    }
    // Paused: nothing steps, all of it is still there to draw.
    h.scene->SetTimeStep(0.0f);
    renderer::FrameResult paused = h.Frame();
    EXPECT(paused.validationErrors.empty());
    EXPECT(!airtest::ContainsLine(paused.commands, "SetPipeline pipeline 'Particles."));
    EXPECT(h.scene->Get().particles.particles > 0);
    EXPECT(h.scene->GetParticleStats().stepped == 0);
    // Taken away: nothing left.
    h.scene->SetParticles({});
    h.scene->SetTimeStep(1.0f / 60.0f);
    renderer::FrameResult none = h.Frame();
    EXPECT(none.validationErrors.empty());
    EXPECT(!airtest::ContainsLine(none.commands, "Particles."));
}

// Those that cast shadows sum them up in every frame with a sun, stepping or not, and say where they are; the first
// frame empties their cells too.
TEST(Particles_ShadowPasses)
{
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    renderer::detail::SetSun(desc, 40.0f, 30.0f);
    desc.particles.emitters.resize(2);
    desc.particles.emitters[0].rate = 500.0f;
    desc.particles.emitters[0].look = renderer::ParticleLook::Smoke;
    desc.particles.emitters[0].shadow = 1.0f;
    desc.particles.emitters[1].rate = 500.0f;
    airtest::Headless h({});
    h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
    h.scene->SetTimeStep(1.0f / 60.0f);
    for (u32 i = 0; i < 5; ++i)
    {
        if (i == 3)
        {
            h.scene->SetTimeStep(0.0f);
        }
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(airtest::CountLines(frame.commands, "SetPipeline pipeline 'Particles.Deposit'") == 1);
        EXPECT(airtest::CountLines(frame.commands, "SetPipeline pipeline 'Particles.Transmit'") == (i == 0 ? 2 : 1));
        EXPECT(h.scene->Get().particles.shade != gpu::kInvalidIndex);
    }
    desc.particles.emitters[0].shadow = 0.0f;
    h.scene->SetParticles(desc.particles);
    EXPECT(!airtest::ContainsLine(h.Frame().commands, "SetPipeline pipeline 'Particles.Deposit'"));
    EXPECT(h.scene->Get().particles.shade == gpu::kInvalidIndex);
}

} // namespace
