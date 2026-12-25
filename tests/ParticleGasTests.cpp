// The particles' gas volumes (docs/architecture.md §8.39): what particles bring into a grid
// (shader/ParticleGasFeed.hlsli, run on the CPU), how it carries them, the pieces of its step the CPU can run, and the
// passes and the sleep of a scene's gases (Null backend).

#include "../src/renderer/src/ParticleGasScene.h"
#include "../src/renderer/src/ParticleSchedule.h"
#include "TestHelpers.h"
#include "air/renderer/detail/SceneBuilders.h"
#include "air/renderer/shader/ParticleGasShared.h"

#include <bit>
#include <cmath>
#include <numeric>

using namespace air;

namespace air::gas_test
{
using namespace air::gpu;
#include "air/renderer/shader/ParticleStep.hlsli"

// The grid the shared code below feeds.
struct Grid
{
    ParticleGasData gas{};
    std::vector<float> ground; // per column, cells
    std::vector<int> fed;      // kGasFed a cell
};
Grid* gGrid = nullptr;

bool GasGround(int x, int y, int z)
{
    const ParticleGasData& g = gGrid->gas;
    if (y < 0 || x < 0 || z < 0 || x >= int(g.cellsX) || z >= int(g.cellsZ))
    {
        return y < 0;
    }
    return float(y) + 0.5f < gGrid->ground[size_t(x) + size_t(z) * g.cellsX];
}

void GasFeed(uint cell, uint channel, int amount)
{
    gGrid->fed[size_t(cell) * kGasFed + channel] += amount;
}
#include "air/renderer/shader/ParticleGasFeed.hlsli"
} // namespace air::gas_test

namespace
{

using namespace air::hlsl;
using renderer::ParticleEmitter;
using renderer::ParticleGas;
using renderer::Particles;
namespace cpu = gas_test;

bool Near(double a, double b, double tolerance)
{
    return std::abs(a - b) <= tolerance;
}

cpu::Grid MakeGrid(const ParticleGas& gas, float groundCells = 0.0f)
{
    cpu::Grid grid;
    gpu::ParticleGasData& d = grid.gas;
    renderer::ParticleGasCells(gas, d.cellsX, d.cellsY, d.cellsZ, d.cell);
    d.corner = {gas.position.x - 0.5f * float(d.cellsX) * d.cell, gas.position.y,
                gas.position.z - 0.5f * float(d.cellsZ) * d.cell};
    d.perExtinction = 1.0f / gas.density;
    grid.ground.assign(size_t(d.cellsX) * d.cellsZ, groundCells);
    grid.fed.assign(size_t(d.cellsX) * d.cellsY * d.cellsZ * gpu::kGasFed, 0);
    return grid;
}

// A description's particles born, moved in still air and feeding a grid, as the GPU's passes do it.
struct Feeding
{
    renderer::ParticleSchedule schedule;
    renderer::ParticleTables tables;
    std::vector<gpu::ParticleState> states;
    cpu::Grid grid;
    u32 frame = 0;
    u32 births = 0;
    double lives = 0.0; // the seconds those born will live, in all

    Feeding(const Particles& particles, cpu::Grid into) : grid(std::move(into))
    {
        schedule.Set(particles);
        states.assign(schedule.Slots(), {.age = gpu::kParticleGone});
    }

    void Step(float dt, bool backwards = false)
    {
        schedule.Step(dt);
        schedule.MakeTables({}, {}, false, tables);
        for (u32 n = 0; n < tables.births.count; ++n)
        {
            const gpu::ParticleBatch& b = tables.batches[tables.births.first + n];
            const gpu::ParticleEmitterData& e = tables.emitters[b.emitter];
            for (u32 i = 0; i < b.count; ++i)
            {
                const u32 seed = cpu::ParticleSeed(b.seed, i) | b.scale;
                states[e.firstSlot + (b.first + i) % e.capacity] = cpu::ParticleBirth(
                    e, seed, b.turn, b.position, b.velocity, b.strength, cpu::ParticleBirthAge(b, i, seed), dt);
                ++births;
                lives += double(cpu::ParticleLifetime(e, seed));
            }
        }
        for (const renderer::ParticleStage& stage : tables.stages)
        {
            for (u32 n = 0; n < stage.flying.count; ++n)
            {
                Move(tables.runs[stage.flying.first + n], dt);
            }
        }
        cpu::gGrid = &grid;
        std::vector<std::pair<u32, u32>> feeding; // emitter, slot
        for (u32 n = 0; n < tables.smoking.count; ++n)
        {
            const gpu::ParticleRun& run = tables.runs[tables.smoking.first + n];
            for (u32 i = 0; i < run.count; ++i)
            {
                feeding.emplace_back(run.emitter, run.first + i);
            }
        }
        if (backwards)
        {
            std::reverse(feeding.begin(), feeding.end());
        }
        for (const auto& [emitter, slot] : feeding)
        {
            const gpu::ParticleEmitterData& e = tables.emitters[emitter];
            const gpu::ParticleState& s = states[slot];
            const float life = cpu::ParticleLifetime(e, s.seed);
            const float seconds = cpu::GasSeconds(s.age, dt, life);
            if (seconds > 0.0f)
            {
                const cpu::GasGift gift = cpu::MakeGasGift(e, grid.gas, s.position, s.velocity,
                                                           cpu::ParticleBirthSize(e, s.seed), life, seconds);
                const cpu::GasReach reach = cpu::MakeGasReach(grid.gas, gift);
                float open = 0.0f;
                for (u32 part = 0; part < gpu::kGasParts; ++part)
                {
                    open += cpu::GasOpen(gift, reach, part);
                }
                for (u32 part = 0; part < gpu::kGasParts; ++part)
                {
                    cpu::FeedGas(grid.gas, gift, reach, part, open,
                                 cpu::ParticleRandom(s.seed ^ frame, cpu::kParticleRandomLook));
                }
            }
        }
        ++frame;
    }

    // All of a channel, over cubic metres (density: as extinction).
    double Sum(u32 channel) const
    {
        double sum = 0.0;
        for (size_t i = channel; i < grid.fed.size(); i += gpu::kGasFed)
        {
            sum += double(grid.fed[i]);
        }
        const double cell = double(grid.gas.cell);
        return sum / double(channel < 3 ? gpu::kGasFedUnits : gpu::kGasFedMotionUnits) * cell * cell * cell /
               (channel == 0 ? double(grid.gas.perExtinction) : 1.0);
    }

private:
    void Move(const gpu::ParticleRun& run, float dt)
    {
        const gpu::ParticleEmitterData& e = tables.emitters[run.emitter];
        for (u32 i = run.first; i < run.first + run.count; ++i)
        {
            gpu::ParticleState& s = states[i];
            if (s.age >= cpu::ParticleLifetime(e, s.seed))
            {
                s.age = gpu::kParticleGone;
                continue;
            }
            const float step = cpu::ParticleStepTime(s.age, dt);
            s.age += dt;
            cpu::ParticleMove(e, s.position, s.velocity, cpu::ParticleAir(e, {}, s.position, {}),
                              cpu::ParticleWeight(e, s.age - 0.5f * step), step);
        }
    }
};

ParticleGas Box(u32 resolution)
{
    ParticleGas gas;
    gas.position = {2.0f, 0.0f, -1.0f};
    gas.size = {8.0f, 6.0f, 8.0f};
    gas.resolution = resolution;
    gas.density = 0.5f;
    return gas;
}

// Smoke, heat and motion of all sizes, from specks to puffs, for a second.
ParticleEmitter Smoker()
{
    ParticleEmitter e;
    e.name = "Smoker";
    e.look = renderer::ParticleLook::Gas;
    e.position = {2.0f, 2.0f, -1.0f};
    e.rate = 30.0f;
    e.duration = 1.0f;
    e.lifetime = {0.15f, 0.8f};
    e.speed = {0.5f, 3.0f};
    e.spread = 60.0f;
    e.size = {0.005f, 0.7f};
    e.gravity = 0.0f;
    e.gas = 0;
    e.gasDensity = 0.02f;
    e.gasHeat = 0.5f;
    e.gasPush = 0.3f;
    return e;
}

// What particles give arrives, all of it: in large cells as in small ones, at any frame rate, also what they give in
// the frame they are born and end in, and whatever order they come in.
TEST(Gas_WhatParticlesGiveArrivesWhole)
{
    for (const u32 resolution : {12u, 40u})
    {
        for (const u32 rate : {11u, 48u})
        {
            const ParticleGas gas = Box(resolution);
            const Particles particles{.emitters = {Smoker()}, .gases = {gas}};
            Feeding forwards(particles, MakeGrid(gas));
            Feeding backwards(particles, MakeGrid(gas));
            for (u32 i = 0; i < 2 * rate; ++i)
            {
                forwards.Step(1.0f / float(rate));
                backwards.Step(1.0f / float(rate), true);
            }
            EXPECT(forwards.births >= 29 && forwards.births <= 31);
            EXPECT(forwards.grid.fed == backwards.grid.fed);
            const double smoke = 0.02 * forwards.births;
            const double heat = 0.5 * forwards.lives;
            const double push = 0.3 * forwards.lives;
            EXPECT(Near(forwards.Sum(0), smoke, 2e-3 * smoke));
            EXPECT(Near(forwards.Sum(1), heat, 2e-3 * heat));
            EXPECT(Near(forwards.Sum(2), push, 2e-3 * push));
            EXPECT(forwards.Sum(4) > 0.5 * push); // upwards, as they fly
        }
    }
}

// Where the ground cuts a particle's kernel off, the open cells get what the buried ones would have; none gets lost. A
// particle at the box's open side gives it only what is inside.
TEST(Gas_TheGroundTakesNothing)
{
    const ParticleGas gas = Box(32);
    ParticleEmitter e = Smoker();
    e.speed = 0.0f;
    e.size = 0.8f;
    e.position = {2.0f, 1.1f, -1.0f};
    Feeding buried({.emitters = {e}, .gases = {gas}}, MakeGrid(gas, 4.0f)); // a metre of ground
    e.position = {6.0f, 3.0f, -1.0f};
    Feeding aside({.emitters = {e}, .gases = {gas}}, MakeGrid(gas));
    for (u32 i = 0; i < 120; ++i)
    {
        buried.Step(1.0f / 60.0f);
        aside.Step(1.0f / 60.0f);
    }
    const double smoke = 0.02 * buried.births;
    EXPECT(Near(buried.Sum(0), smoke, 2e-3 * smoke));
    const gpu::ParticleGasData& g = buried.grid.gas;
    for (u32 cell = 0; cell < g.cellsX * g.cellsY * g.cellsZ; ++cell)
    {
        EXPECT(cell / g.cellsX % g.cellsY >= 4 || buried.grid.fed[size_t(cell) * gpu::kGasFed] == 0);
    }
    EXPECT(Near(aside.Sum(0), 0.5 * smoke, 0.03 * smoke));
}

// The emitter that stands for a steady source fills the box as a sphere does that adds `rate` (1 - d^2)^2 per second to
// the density at d radii from its middle, heat likewise, and drives the gas at its velocity 8 times a second.
TEST(Gas_ASourceIsASteadySphere)
{
    const ParticleGas gas = Box(40);
    const float radius = 0.6f;
    const float rate = 0.3f;
    const float heat = 2.0f;
    const float3 middle{2.1f, 2.0f, -0.8f};
    const float3 velocity{0.0f, 0.8f, 0.3f};
    Feeding source(
        {.emitters = {renderer::MakeGasSource(gas, 0, middle, radius, rate, heat, velocity)}, .gases = {gas}},
        MakeGrid(gas));
    for (u32 i = 0; i < 20; ++i)
    {
        source.Step(1.0f / 60.0f); // until as many live as ever do
    }
    std::fill(source.grid.fed.begin(), source.grid.fed.end(), 0);
    for (u32 i = 0; i < 120; ++i)
    {
        source.Step(1.0f / 60.0f);
    }
    const float seconds = 2.0f;
    const gpu::ParticleGasData& g = source.grid.gas;
    double wanted = 0.0;
    double off = 0.0;
    for (u32 cell = 0; cell < g.cellsX * g.cellsY * g.cellsZ; ++cell)
    {
        const u32 row = cell / g.cellsX;
        const u32 layer = row / g.cellsY;
        const float3 at =
            g.corner +
            float3(float(cell % g.cellsX) + 0.5f, float(row % g.cellsY) + 0.5f, float(layer) + 0.5f) * g.cell;
        const float d = length(at - middle) / radius;
        const float w = d < 1.0f ? (1.0f - d * d) * (1.0f - d * d) : 0.0f;
        const int* fed = &source.grid.fed[size_t(cell) * gpu::kGasFed];
        const double density = double(fed[0]) / double(gpu::kGasFedUnits);
        wanted += double(rate * w * seconds);
        off += std::abs(density - double(rate * w * seconds));
        if (w > 0.3f)
        {
            EXPECT(Near(double(fed[1]) / double(gpu::kGasFedUnits), double(heat * w * seconds),
                        0.12 * double(heat * seconds)));
            EXPECT(Near(double(fed[2]) / double(gpu::kGasFedUnits), double(8.0f * w * seconds),
                        0.12 * double(8.0f * seconds)));
            EXPECT(Near(double(fed[4]) / double(gpu::kGasFedMotionUnits) * double(gpu::kGasFedUnits) / double(fed[2]),
                        double(velocity.y), 0.01));
        }
    }
    EXPECT(off < 0.08 * wanted);
    EXPECT(Near(source.Sum(0), double(rate * gas.density * seconds) * 32.0 * 3.14159265 / 105.0 * 0.216, 2e-3));
}

// A cell takes its share, its density saturates at 1, and a push takes its flow to the particles' velocity.
TEST(Gas_ACellTakesIn)
{
    float2 s{0.2f, 0.0f};
    float3 v{0.0f, 0.0f, 0.0f};
    gpu::TakeInGas(0.4f, 3.0f, 2.0f, float3(2.0f, 4.0f, 0.0f), 0.5f, s, v);
    EXPECT(Near(s.x, 0.4, 1e-6) && Near(s.y, 1.5, 1e-6));
    EXPECT(Near(v.x, 1.0 - std::exp(-1.0), 1e-6) && Near(v.y, 2.0 * v.x, 1e-6));
    gpu::TakeInGas(9.0f, -4.0f, 1000.0f, float3(1000.0f, 0.0f, 0.0f), 1.0f, s, v);
    EXPECT(s.x == 1.0f && Near(s.y, -2.5, 1e-6)); // cold is heat below 0
    EXPECT(Near(v.x, 1.0, 1e-5) && Near(v.y, 0.0, 1e-5));
}

// What is stored in 16 bits a step is right on average, also what is too faint to lose a whole unit, and of either
// sign.
TEST(Gas_KeepsWhatItHolds)
{
    u32 bits = 1;
    const auto random = [&]
    {
        bits = bits * 1664525u + 1013904223u;
        return float(bits >> 8) / 16777216.0f;
    };
    for (const float start : {0.9f, 0.0123f, -2.7f, 3e-5f})
    {
        double sum = 0.0;
        double exact = double(start);
        std::vector<float> cells(4096, start);
        for (u32 step = 0; step < 144; ++step)
        {
            exact *= double(std::exp(-0.05f / 144.0f));
            for (float& cell : cells)
            {
                cell = gpu::GasKept(cell * std::exp(-0.05f / 144.0f), random());
                // A 16-bit float holds it exactly: the store changes nothing.
                EXPECT(std::abs(cell) < 6.2e-5f ? std::fmod(cell, 0x1p-24f) == 0.0f
                                                : (std::bit_cast<u32>(cell) & 0x1fffu) == 0u);
            }
        }
        for (const float cell : cells)
        {
            sum += double(cell);
        }
        EXPECT(Near(sum / 4096.0 / exact, 1.0, 1e-3));
    }
    EXPECT(gpu::GasKept(0.0f, 0.999f) == 0.0f); // nothing stays nothing
}

// A particle rides on the gas's flow within its box, on the wind outside, and its own eddies stir it in both.
TEST(Gas_CarriesParticles)
{
    const cpu::Grid grid = MakeGrid(Box(32)); // cells of 0.25 m
    float3 at;
    EXPECT(cpu::ParticleGasShare(grid.gas, {2.0f, 3.0f, -1.0f}, at) == 1.0f);
    EXPECT(Near(at.x, 0.5, 1e-6) && Near(at.y, 0.5, 1e-6) && Near(at.z, 0.5, 1e-6));
    EXPECT(Near(cpu::ParticleGasShare(grid.gas, {2.0f, 5.5f, -1.0f}, at), 0.5, 1e-5)); // two cells from its top
    EXPECT(cpu::ParticleGasShare(grid.gas, {2.0f, 6.1f, -1.0f}, at) == 0.0f);
    EXPECT(cpu::ParticleGasShare(grid.gas, {-3.0f, 3.0f, -1.0f}, at) == 0.0f);

    ParticleEmitter ember;
    ember.gravity = 0.0f;
    ember.drag = 20.0f;
    gpu::ParticleEmitterData e = renderer::MakeParticleEmitterData(ember, 0);
    gpu::WindData wind = renderer::MakeWindData({.speed = 5.0f, .gustiness = 0.0f, .turbulence = 0.0f}, {});
    const float4 flow{0.5f, 2.0f, 0.0f, 1.0f};
    float3 p{2.0f, 3.0f, -1.0f};
    float3 v{};
    for (u32 i = 0; i < 60; ++i)
    {
        cpu::ParticleMove(e, p, v, cpu::ParticleAir(e, wind, p, flow), cpu::ParticleWeight(e, 0.0f), 1.0f / 60.0f);
    }
    EXPECT(length(v - float3(0.5f, 2.0f, 0.0f)) < 1e-3f);
    EXPECT(p.y > 4.8f);
    EXPECT(cpu::ParticleAir(e, wind, p, {}).x > 3.0f); // no gas: the wind
    EXPECT(length(cpu::ParticleAir(e, wind, p, float4(9.0f, 9.0f, 9.0f, 0.0f)) - cpu::ParticleAir(e, wind, p, {})) ==
           0.0f);
    ember.eddies = 1.0f;
    e = renderer::MakeParticleEmitterData(ember, 0);
    EXPECT(length(cpu::ParticleAir(e, wind, p, flow) - float3(0.5f, 2.0f, 0.0f) - cpu::ParticleEddies(e, p)) < 1e-5f);
}

TEST(Gas_SweptBodiesAndPressure)
{
    // A ball passing four cells in a tick must touch the middle pair too.
    const float3 travel{1, 0, 0};
    EXPECT(length(gpu::GasSweep({0.5f, 0.1f, 0}, travel, 0)) < 0.101f);
    EXPECT(length(gpu::GasSweep({1.3f, 0, 0}, travel, 0)) > 0.29f);
    EXPECT(length(gpu::GasSweep({0.6f, 0.7f, 0}, travel, gpu::kGasLegLength)) < 1e-6f);
    EXPECT(length(gpu::GasSweep({0, 0.9f, 0}, {0, 0.2f, 0}, gpu::kGasLegLength)) < 1e-6f);
    EXPECT(length(gpu::GasSweep({0, 0.5f, 0}, {}, gpu::kGasLegLength)) < 1e-6f);
    // A constant pressure is a fixed point against a wall. A solid cell remains zero.
    EXPECT(gpu::GasRelax(2, 10, 0, 0.2f) == 2);
    EXPECT(gpu::GasRelax(0, 10, 0, 0) == 0);
}

TEST(Gas_PressureRelaxesADipoleAgainstTheFloor)
{
    // A horizontal shove in the first layer. One layer of zero pressure pads the open
    // boundaries, and the missing floor neighbour comes out of the diagonal.
    const int n = 11;
    const int layer = n * n;
    const int a = 5 * layer + n + 5;
    std::vector<float> pressure(n * layer);
    float residual = 0.0f;
    for (int pass = 0; pass <= 12; ++pass)
        for (int z = 1; z < n - 1; ++z)
            for (int y = 1; y < n - 1; ++y)
                for (int x = 1; x < n - 1; ++x)
                {
                    const int i = z * layer + y * n + x;
                    const float rhs = i == a ? 1.f : i == a + 1 ? -1.f : 0.f;
                    const float sum = pressure[i - 1] + pressure[i + 1] + pressure[i - n] + pressure[i + n] +
                                      pressure[i - layer] + pressure[i + layer];
                    const float diagonal = y == 1 ? 5.f : 6.f;
                    if (pass == 12)
                    {
                        const float error = sum - diagonal * pressure[i] - rhs;
                        residual += error * error;
                    }
                    else if (((x ^ y ^ z ^ pass) & 1) == 0)
                        pressure[i] = gpu::GasRelax(pressure[i], sum, rhs, 1.f / diagonal);
                }
    EXPECT(residual < 0.002f); // initially 2
}

// What a description of gases may not say.
TEST(Gas_Validate)
{
    const auto problem = [](const Particles& p) { return renderer::ValidateParticles(p, 0, 0); };
    Particles p{.emitters = {Smoker()}, .gases = {Box(32)}};
    EXPECT(problem(p).empty());
    p.emitters[0].gas = 1;
    EXPECT(!problem(p).empty());
    p.emitters[0].gas = 0;
    p.emitters[0].gasDensity = -1.0f;
    EXPECT(!problem(p).empty());
    p.emitters[0].gasDensity = 0.0f;
    p.emitters[0].gasHeat = -1.0f; // cold
    EXPECT(problem(p).empty());
    p.gases[0].size.y = 0.0f;
    EXPECT(!problem(p).empty());
    p.gases.assign(gpu::kMaxParticleGases + 1, Box(32));
    EXPECT(!problem(p).empty());
}

size_t Count(const std::string& graph, std::string_view name)
{
    const std::string needle = "] " + std::string(name) + " (";
    size_t count = 0;
    for (size_t at = graph.find(needle); at != std::string::npos; at = graph.find(needle, at + 1))
    {
        count += graph.substr(at, graph.find('\n', at) - at).find("CULLED") == std::string::npos ? 1 : 0;
    }
    return count;
}

struct GasScene
{
    airtest::Headless h{{}};

    explicit GasScene(const Particles& particles)
    {
        renderer::SceneDesc desc = scenes::MakeCornellBox();
        desc.particles = particles;
        EXPECT(renderer::Validate(desc).empty());
        h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
        h.scene->SetTimeStep(1.0f / 60.0f);
    }
    std::string Frame()
    {
        const renderer::FrameResult frame = h.Frame();
        for (const std::string& e : frame.validationErrors)
        {
            std::fprintf(stderr, "  %s\n", e.c_str());
        }
        EXPECT(frame.validationErrors.empty());
        return frame.graphText;
    }
    renderer::ParticleGasStats Stats(size_t i = 0) const { return h.scene->GetParticleStats().gases.at(i); }
};

ParticleGas SmallBox()
{
    ParticleGas gas;
    gas.size = {2.0f, 2.0f, 2.0f};
    gas.resolution = 16;
    return gas;
}

ParticleEmitter SmallSource(const ParticleGas& gas, u32 index = 0)
{
    return renderer::MakeGasSource(gas, index, {0.0f, 0.5f, 0.0f}, 0.3f, 2.0f, 1.0f, {0.0f, 1.0f, 0.0f});
}

// The particles step, carried by the flow the last step left, then they feed the gas, then it steps.
TEST(Gas_Passes)
{
    const ParticleGas gas = SmallBox();
    GasScene s({.emitters = {SmallSource(gas)}, .gases = {gas}});
    std::string graph = s.Frame();
    EXPECT(Count(graph, "Gas.Init") == 1 && Count(graph, "Gas.Feed") == 1 && Count(graph, "Gas.Advect") == 1);
    for (u32 i = 0; i < 4; ++i)
    {
        graph = s.Frame();
        for (const char* pass : {"Particles.Update", "Gas.Clear", "Gas.Feed", "Gas.Advect", "Gas.Curl", "Gas.Confine",
                                 "Gas.Divergence", "Gas.Project", "Gas.Ready", "Particles.Readback"})
        {
            EXPECT(Count(graph, pass) == 1);
        }
        EXPECT(Count(graph, "Gas.Pressure") == 12 && Count(graph, "Gas.Init") == 0);
        EXPECT(graph.find("Particles.Update") < graph.find("Gas.Feed"));
        EXPECT(graph.find("Gas.Feed") < graph.find("Gas.Advect"));
        EXPECT(s.Stats().steps == 1 && s.Stats().cells == 16 * 16 * 16);
    }
    // A long frame is cut into steps, fed once.
    s.h.scene->SetTimeStep(0.08f);
    graph = s.Frame();
    EXPECT(s.Stats().steps == 3 && Count(graph, "Gas.Advect") == 3 && Count(graph, "Gas.Feed") == 1);
    // Its parameters change on the way.
    Particles edited = s.h.scene->Desc().particles;
    edited.gases[0].vorticity = 0.0f;
    s.h.scene->SetParticles(edited);
    s.h.scene->SetTimeStep(1.0f / 60.0f);
    graph = s.Frame();
    EXPECT(Count(graph, "Gas.Init") == 0 && Count(graph, "Gas.Advect") == 1);
    EXPECT(Count(graph, "Gas.Curl") == 0 && Count(graph, "Gas.Confine") == 0);
    // Another box starts again; also while time stands still, for the fog reads it.
    s.h.scene->SetTimeStep(0.0f);
    EXPECT(Count(s.Frame(), "Gas.Advect") == 0);
    const u64 version = s.h.scene->Get().gasVersion;
    s.Frame();
    EXPECT(s.h.scene->Get().gasVersion == version);
    edited.gases[0].size = {1.0f, 2.0f, 1.0f};
    s.h.scene->SetParticles(edited);
    graph = s.Frame();
    EXPECT(Count(graph, "Gas.Init") == 1 && Count(graph, "Gas.Advect") == 0);
    EXPECT(s.h.scene->Get().gasVersion > version);
}

// Without a gas there is nothing of it, and a gas with nothing in it and nothing coming sleeps until something comes,
// and again when the last of it is gone.
TEST(Gas_Sleeps)
{
    const ParticleGas gas = SmallBox();
    ParticleEmitter dust;
    dust.rate = 100.0f;
    {
        GasScene none({.emitters = {dust}});
        EXPECT(none.Frame().find("Gas.") == std::string::npos);
        EXPECT(none.Frame().find("Gas.") == std::string::npos);
    }
    GasScene s({.gases = {gas}}); // no emitter at all
    EXPECT(Count(s.Frame(), "Gas.Init") == 1);
    const u64 version = s.h.scene->Get().gasVersion;
    for (u32 i = 0; i < 3; ++i)
    {
        EXPECT(s.Frame().find("] Gas.") == std::string::npos);
        EXPECT(s.Stats().steps == 0);
    }
    EXPECT(s.h.scene->Get().gasVersion == version);
    // An empty one carries nothing, but what comes wakes it.
    dust.gas = 0;
    dust.drag = 2.0f;
    Particles fed{.emitters = {dust, SmallSource(gas)}, .gases = {gas}};
    fed.emitters[1].enabled = false;
    s.h.scene->SetParticles(fed);
    EXPECT(s.Frame().find("] Gas.") == std::string::npos);
    fed.emitters[1].enabled = true;
    s.h.scene->SetParticles(fed);
    std::string graph = s.Frame();
    EXPECT(Count(graph, "Gas.Feed") == 1 && Count(graph, "Gas.Advect") == 1 && Count(graph, "Gas.Init") == 0);
    // The source stops: it goes on until the counts say that it is empty (the Null backend's always do).
    fed.emitters[1].enabled = false;
    s.h.scene->SetParticles(fed);
    u32 steps = 0;
    u32 emptied = 0;
    for (u32 i = 0; i < 20; ++i)
    {
        graph = s.Frame();
        steps += Count(graph, "Gas.Advect") == 1 ? 1 : 0;
        emptied += Count(graph, "Gas.Init") == 1 ? 1 : 0;
    }
    EXPECT(steps >= 3 && steps < 15);
    EXPECT(emptied == 1);
    EXPECT(graph.find("] Gas.") == std::string::npos);
    EXPECT(Count(graph, "Particles.Update") == 1); // the dust flies on
}

// The fog, and with it all it costs, is there while there is something in a gas: from the frame something comes into it
// until it sleeps again; and so is its shadow, where there is a sun.
TEST(Gas_IsFogWhileThereIsSmoke)
{
    const ParticleGas gas = SmallBox();
    Particles particles{.emitters = {SmallSource(gas)}, .gases = {gas}};
    particles.emitters[0].enabled = false;
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    renderer::detail::SetSun(desc, 40.0f, 30.0f);
    desc.particles = particles;
    airtest::Headless h({});
    h.scene = std::make_unique<renderer::Scene>(*h.device, desc);
    h.scene->SetTimeStep(1.0f / 60.0f);
    const auto frame = [&](size_t media)
    {
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        const renderer::GpuScene& gpu = h.scene->Get();
        EXPECT(gpu.fog.size() == media && gpu.fogTable.IsValid() == (media > 0));
        EXPECT((gpu.particles.shade != gpu::kInvalidIndex) == (media > 0));
        EXPECT((Count(result.graphText, "Particles.Transmit") > 0) == (media > 0));
        EXPECT(Count(result.graphText, "Particles.Deposit") == 0); // no sprite casts any
    };
    frame(0);
    frame(0);
    particles.emitters[0].enabled = true;
    h.scene->SetParticles(particles);
    frame(1);
    // Time stands still: it is still there.
    h.scene->SetTimeStep(0.0f);
    frame(1);
    h.scene->SetTimeStep(1.0f / 60.0f);
    frame(1);
    particles.emitters[0].enabled = false;
    h.scene->SetParticles(particles);
    for (u32 i = 0; i < 20; ++i)
    {
        EXPECT(h.Frame().validationErrors.empty());
    }
    frame(0);
    // One that starts with a layer has it from its first frame.
    particles.gases.push_back(SmallBox());
    particles.gases[1].initialDensity = 0.5f;
    h.scene->SetParticles(particles);
    frame(1);
}

// Bodies that lie still in a gas feel it as soon as something comes into it, and are left alone again once it is empty.
TEST(Gas_StirsSleepingBodies)
{
    const ParticleGas gas = SmallBox();
    ParticleEmitter chunk;
    chunk.name = "Chunk";
    chunk.look = renderer::ParticleLook::Mesh;
    chunk.meshes = {{.mesh = 0, .material = 0}};
    chunk.bursts = {{.count = 10}};
    chunk.lifetime = 0.0f;
    chunk.capacity = 10;
    chunk.collide = true;
    chunk.drag = 1.0f;
    chunk.gas = 0;
    Particles particles{.emitters = {chunk, SmallSource(gas)}, .gases = {gas}};
    particles.emitters[1].enabled = false;
    GasScene s(particles);
    const auto steps = [&]
    { return airtest::ContainsLine(s.h.Frame().commands, "SetPipeline pipeline 'Particles.Bodies'"); };
    EXPECT(steps());
    for (u32 i = 0; i < 20; ++i) // (the Null backend counts none awake)
    {
        s.Frame();
    }
    EXPECT(!steps());
    particles.emitters[1].enabled = true;
    s.h.scene->SetParticles(particles);
    EXPECT(steps());
    particles.emitters[1].enabled = false;
    s.h.scene->SetParticles(particles);
    EXPECT(steps()); // what came still moves
    for (u32 i = 0; i < 20; ++i)
    {
        s.Frame();
    }
    EXPECT(!steps());
}

// A step is cut into no more than four, however long: a warm-up of an hour does not hang the GPU.
TEST(Gas_LongStepsStayAffordable)
{
    const ParticleGas gas = SmallBox();
    ParticleEmitter source = SmallSource(gas);
    source.warmUp = 3600.0f;
    GasScene s({.emitters = {source}, .gases = {gas}});
    const std::string graph = s.Frame();
    EXPECT(Count(graph, "Gas.Feed") == 129);
    EXPECT(Count(graph, "Gas.Advect") == 4 * 128 + 1);
}

// What a frame's shaders read of the gases when it does not step them: nothing of the last step's graph.
TEST(Gas_APausedFrameReadsNoFlow)
{
    const ParticleGas gas = SmallBox();
    GasScene s({.emitters = {SmallSource(gas)}, .gases = {gas}});
    s.Frame();
    s.Frame();
    renderer::ParticleGasScene gases(*s.h.device, nullptr, nullptr);
    std::vector<gpu::ParticleGasData> table;
    gases.SetGases({gas, gas});
    gases.Describe(table);
    EXPECT(table.size() == 2);
    for (const gpu::ParticleGasData& d : table)
    {
        EXPECT(d.velocity == gpu::kParticleNone && d.fed == gpu::kParticleNone && d.density == gpu::kParticleNone);
        EXPECT(d.cellsX == 16 && d.shade > 0.0f && d.shade <= gas.density);
    }
}

// A source that has been going when the scene appears has filled its gas; the other gas begins with the first frame.
TEST(Gas_WarmsUp)
{
    ParticleGas gas = SmallBox();
    ParticleEmitter source = SmallSource(gas);
    source.warmUp = 1.0f;
    gas.initialDensity = 0.5f;
    GasScene s({.emitters = {source}, .gases = {SmallBox(), gas}});
    const std::string graph = s.Frame();
    EXPECT(Count(graph, "Gas.Feed") == 31 && Count(graph, "Gas.Advect") == 32);
    EXPECT(Count(graph, "Gas.Init") == 2 && Count(graph, "Gas.Ready") == 1);
    EXPECT(s.Stats(0).steps == 31 && s.Stats(1).steps == 1);
}

} // namespace
