#include "TestHelpers.h"

#include "air/renderer/GpuParticles.h"

#include <limits>

namespace
{
using namespace air;

gpu::ParticleEmitter TestBurst()
{
    gpu::ParticleEmitter e{};
    e.velocity = {2.f, 4.f, -1.f};
    e.gravity = 10.f;
    e.age = .25f;
    e.lifetime = 1.f;
    e.density = 1.f;
    e.fadeIn = e.fadeOut = 10.f;
    e.radiusMin = e.radiusMax = .04f;
    e.count = gpu::kParticleLanes;
    e.radiance = {1.f, .7f, .3f};
    return e;
}

TEST(GpuParticles_BallisticAndWind)
{
    auto e = TestBurst();
    e.wind = {9.f, 0.f, 0.f};
    const auto p = gpu::SampleParticle(e, 0);
    EXPECT(p.position.x == .5f && p.position.z == -.25f && p.position.y == .6875f);
    EXPECT(p.velocity.x == 2.f && p.velocity.y == 1.5f && p.density == 1.f);
    EXPECT(gpu::SampleParticle(e, e.count).density == 0);
    e.drag = 3.f;
    const auto q = gpu::SampleParticle(e, 0);
    EXPECT(q.position.x > p.position.x && q.position.x < e.wind.x * e.age);
    EXPECT(q.position.y == p.position.y && q.velocity.x > p.velocity.x && q.velocity.x < e.wind.x);
    e.age = e.lifetime;
    EXPECT(gpu::SampleParticle(e, 0).density == 0);
}

TEST(GpuParticles_FilamentBreakup)
{
    auto e = TestBurst();
    e.strandSize = 4;
    e.taper = 1.f;
    e.initialWidth = 1.f;
    e.breakupRate = 10.f;
    e.velocitySpread = {1.f, 1.f, 1.f};
    e.extent = {.1f, .1f, .1f};
    e.age = .01f;
    const auto a = gpu::SampleParticle(e, 0);
    const auto b = gpu::SampleParticle(e, 1);
    EXPECT(a.radius > 1.85f * e.radiusMax && length(a.position - b.position) < .035f);
    e.age = .45f;
    const auto c = gpu::SampleParticle(e, 0);
    EXPECT(c.radius >= e.radiusMax && c.radius < e.radiusMax * 1.02f);
    EXPECT(a.cohesion > c.cohesion && length(c.velocity - gpu::SampleParticle(e, 1).velocity) > 0.f);
    e.strandSize = 0;
    EXPECT(gpu::SampleParticle(e, 0).radius == e.radiusMax);
}

TEST(GpuParticles_CapacityAndBounds)
{
    renderer::ParticleBatch batch;
    auto e = TestBurst();
    ++e.count;
    EXPECT(!batch.Add(e));
    e = TestBurst();
    e.age = e.lifetime;
    EXPECT(!batch.Add(e));
    e = TestBurst();
    for (u32 i = 0; i < gpu::kParticleEmitters; ++i)
        EXPECT(batch.Add(e));
    EXPECT(!batch.Add(e) && batch.Emitters().size() == gpu::kParticleEmitters);
    batch.Reset();
    EXPECT(batch.Emitters().empty());
    e.origin.x = std::numeric_limits<float>::quiet_NaN();
    EXPECT(!batch.Add(e));

    // At 8K an indirect dispatch can require more than one row of groups.
    constexpr u32 tiles = (7680 / gpu::kParticleTile) * (4320 / gpu::kParticleTile);
    constexpr u32 capacity = gpu::kParticleEmitters * gpu::kParticleLanes;
    const u64 nodes = u64(capacity) * gpu::kParticleLinks;
    EXPECT(tiles > 65535 &&
           gpu::ParticleBytes(tiles, capacity) == 16 + tiles * 8 + capacity * sizeof(gpu::ParticleSplat) + nodes * 4);
}

TEST(GpuParticles_IndirectAndIdle)
{
    airtest::Headless h({"pathtracer"}, 93, 71);
    bool active = false;
    auto particles = renderer::MakeGpuParticles(
        [&](const renderer::FrameContext&, renderer::ParticleBatch& batch)
        {
            if (active)
                EXPECT(batch.Add(TestBurst()));
        });
    EXPECT(h.runner->AddFeature("particles", std::move(particles)));
    for (bool emit : {false, true, true, false})
    {
        active = emit;
        const auto f = h.Frame();
        EXPECT(f.validationErrors.empty());
        EXPECT(airtest::ContainsLine(f.commands, "SetPipeline pipeline 'Particles.Reset'") == active);
        EXPECT(airtest::ContainsLine(f.commands, "SetPipeline pipeline 'Particles.Simulate'") == active);
        EXPECT(airtest::ContainsLine(f.commands, "SetPipeline pipeline 'Particles.Composite'") == active);
        EXPECT(airtest::ContainsLine(f.commands, "DispatchIndirect buf 'Particles.Arena'") == active);
    }
}
} // namespace
