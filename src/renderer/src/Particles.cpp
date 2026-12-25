#include "air/renderer/Particles.h"

#include "air/renderer/ParticleFiles.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <tuple>

namespace air::renderer
{

namespace
{

constexpr float kDegrees = std::numbers::pi_v<float> / 180.0f;
constexpr float kLongestFrame = 0.1f; // seconds: the births of so long a frame still find slots
constexpr float kTrailSpeed = 20.0f;  // m/s: a trail (perMetre) has room for what it leaves at this speed

// A gas source's particles (MakeGasSource): so many live at once that the stream is even,
constexpr float kSourceRate = 160.0f;
constexpr float kSourceLife = 0.1f; // seconds: and so briefly that they stay where they were born.
constexpr float kSourcePush = 8.0f; // per second, at its centre

// The emitter a link (ParticleEmitter::parent, hitEmitter) of emitter `index` leads to, -1 where to none but itself.
i32 LinkOf(const Particles& particles, u32 index, i32 link)
{
    return link >= 0 && link < i32(particles.emitters.size()) && link != i32(index) ? link : -1;
}

// The emitters in an order in which each comes after its parent and after those that hit for it. Those whose births
// lead round in a circle, and whoever is born of these, are left out.
std::vector<u32> BirthOrder(const Particles& particles)
{
    const u32 count = u32(particles.emitters.size());
    std::vector<u32> waits(count, 0);  // for how many others
    std::vector<i32> child(count, -1); // the last emitter born at this one's particles,
    std::vector<i32> next(count, -1);  // and the one before it that has the same parent
    for (u32 i = 0; i < count; ++i)
    {
        const ParticleEmitter& e = particles.emitters[i];
        if (const i32 parent = LinkOf(particles, i, e.parent); parent >= 0)
        {
            ++waits[i];
            next[i] = child[size_t(parent)];
            child[size_t(parent)] = i32(i);
        }
        if (const i32 hit = LinkOf(particles, i, e.hitEmitter); hit >= 0)
        {
            ++waits[size_t(hit)];
        }
    }
    std::vector<u32> order;
    order.reserve(count);
    for (u32 i = 0; i < count; ++i)
    {
        if (waits[i] == 0)
        {
            order.push_back(i);
        }
    }
    const auto done = [&](i32 other)
    {
        if (--waits[size_t(other)] == 0)
        {
            order.push_back(u32(other));
        }
    };
    for (size_t at = 0; at < order.size(); ++at)
    {
        const u32 i = order[at];
        for (i32 c = child[i]; c >= 0; c = next[size_t(c)])
        {
            done(c);
        }
        if (const i32 hit = LinkOf(particles, i, particles.emitters[i].hitEmitter); hit >= 0)
        {
            done(hit);
        }
    }
    return order;
}

// How many particles an emitter gives birth to in `life` seconds, at most (one with a parent: for each that lives).
double BirthsIn(const ParticleEmitter& e, double life)
{
    double births = (double(e.rate) + double(e.perMetre) * kTrailSpeed) * life;
    const double period = e.duration > 0.0f && e.repeat >= 0.0f ? double(e.duration) + double(e.repeat) : 0.0;
    for (const ParticleBurst& b : e.bursts)
    {
        const double times = b.every > 0.0f ? std::ceil(life / double(b.every)) : 1.0;
        births += double(b.count) * times * (period > 0.0 ? std::ceil(life / period) : 1.0);
    }
    return births;
}

// The keys around `life` and how far between them it lies.
template <class Key> std::tuple<size_t, size_t, float> Between(const std::vector<Key>& keys, float life)
{
    size_t next = 0;
    while (next < keys.size() && keys[next].at < life)
    {
        ++next;
    }
    if (next == 0 || next == keys.size())
    {
        const size_t i = next == 0 ? 0 : keys.size() - 1;
        return {i, i, 0.0f};
    }
    const float span = keys[next].at - keys[next - 1].at;
    return {next - 1, next, span > 0.0f ? (life - keys[next - 1].at) / span : 1.0f};
}

template <class Key> bool Ascending(const std::vector<Key>& keys)
{
    return std::is_sorted(keys.begin(), keys.end(), [](const Key& a, const Key& b) { return a.at < b.at; });
}

// The first field of a struct that holds something else than finite numbers.
class Unbounded final : public ParticleFieldVisitor
{
public:
    // Its key, null when every number is finite.
    template <class T> static const char* Of(T value)
    {
        Unbounded visitor;
        VisitParticleFields(value, visitor);
        return visitor.mKey;
    }

    void Field(const char* key, float& value, ParticleUnit) override { Look(key, value); }
    void Field(const char* key, float3& value, ParticleUnit) override { Look(key, value); }
    void Field(const char* key, ParticleRange& value, ParticleUnit) override
    {
        Look(key, value.min);
        Look(key, value.max);
    }
    void Field(const char* key, ParticleCurve& value) override
    {
        for (const ParticleCurve::Key& k : value.keys)
        {
            Look(key, k.at);
            Look(key, k.value);
        }
    }
    void Field(const char* key, ParticleColors& value) override
    {
        for (const ParticleColors::Key& k : value.keys)
        {
            Look(key, k.at);
            Look(key, k.color);
        }
    }
    void Field(const char* key, std::vector<ParticleBurst>& value) override
    {
        for (const ParticleBurst& b : value)
        {
            Look(key, b.at);
            Look(key, b.every);
        }
    }
    void Field(const char* key, std::vector<float>& value, ParticleUnit) override
    {
        for (const float v : value)
        {
            Look(key, v);
        }
    }
    void Field(const char*, bool&) override {}
    void Field(const char*, u32&) override {}
    void Field(const char*, std::string&) override {}
    void Field(const char*, std::vector<ParticleMesh>&) override {}
    void Field(const char*, std::vector<u32>&) override {}
    void Choice(const char*, u8&, std::span<const char* const>) override {}
    void Emitter(const char*, i32&) override {}
    void Gas(const char*, i32&) override {}
    void Index(const char*, i32&) override {}

private:
    void Look(const char* key, float value) { mKey = mKey || std::isfinite(value) ? mKey : key; }
    void Look(const char* key, float3 value)
    {
        Look(key, value.x);
        Look(key, value.y);
        Look(key, value.z);
    }
    const char* mKey = nullptr;
};

} // namespace

float ParticleCurve::At(float life) const
{
    if (keys.empty())
    {
        return 1.0f;
    }
    const auto [a, b, t] = Between(keys, life);
    return keys[a].value + (keys[b].value - keys[a].value) * t;
}

float3 ParticleColors::At(float life) const
{
    if (keys.empty())
    {
        return {1.0f, 1.0f, 1.0f};
    }
    const auto [a, b, t] = Between(keys, life);
    return keys[a].color + (keys[b].color - keys[a].color) * t;
}

u32 ParticleStats::Alive() const
{
    u32 sum = 0;
    for (u32 n : alive)
    {
        sum += n;
    }
    return sum;
}

std::vector<u32> ParticleCapacities(const Particles& particles)
{
    const size_t count = particles.emitters.size();
    std::vector<u32> capacities(count, 1);
    std::vector<double> parents(count, 1.0); // at how many living ones each gives birth at once
    std::vector<double> hits(count, 0.0); // its births where others hit: one for each hit of all that may hit at once
    // How many of an emitter's particles are younger than `life` seconds at one time, at most.
    const auto younger = [&](size_t i, double life)
    {
        const double births = BirthsIn(particles.emitters[i], life) * parents[i] + hits[i];
        return births > 0.0 ? births : double(kParticleShotSlots);
    };
    for (const u32 i : BirthOrder(particles))
    {
        const ParticleEmitter& e = particles.emitters[i];
        if (const i32 parent = LinkOf(particles, i, e.parent); parent >= 0)
        {
            const double living = double(capacities[size_t(parent)]);
            parents[i] = e.parentAge > 0.0f
                             ? std::min(living, younger(size_t(parent), double(e.parentAge) + kLongestFrame))
                             : living;
        }
        // What the hits of others need it gets, whatever it says itself: each has slots of its own there.
        const double needed = e.capacity > 0 ? std::max(double(e.capacity), hits[i])
                                             : std::ceil(younger(i, double(e.lifetime.max) + kLongestFrame));
        const double most =
            e.instanceCount > 0 ? double(e.instanceCount) : std::clamp(needed, 1.0, double(kMaxParticleCapacity));
        capacities[i] = u32(most);
        if (const i32 hit = LinkOf(particles, i, e.hitEmitter); hit >= 0)
        {
            hits[size_t(hit)] += most * double(e.hits);
        }
    }
    return capacities;
}

u32 ParticleCapacity(const Particles& particles, u32 index)
{
    return ParticleCapacities(particles)[index];
}

std::string ValidateParticles(const Particles& particles, u32 meshes, u32 materials)
{
    const u32 count = u32(particles.emitters.size());
    if (count > gpu::kMaxParticleEmitters)
    {
        return std::format("{} particle emitters, at most {}", count, gpu::kMaxParticleEmitters);
    }
    if (particles.forces.size() > gpu::kMaxParticleForces)
    {
        return std::format("{} particle forces, at most {}", particles.forces.size(), gpu::kMaxParticleForces);
    }
    if (particles.gases.size() > gpu::kMaxParticleGases)
    {
        return std::format("{} gas volumes, at most {}", particles.gases.size(), gpu::kMaxParticleGases);
    }
    for (size_t i = 0; i < particles.gases.size(); ++i)
    {
        const ParticleGas& g = particles.gases[i];
        if (const char* key = Unbounded::Of(g))
        {
            return std::format("gas volume {} ('{}'): '{}' must be finite", i, g.name, key);
        }
        if (!(std::min({g.size.x, g.size.y, g.size.z}) > 0.0f))
        {
            return std::format("gas volume {} ('{}'): its box must not be empty", i, g.name);
        }
        if (!(g.density >= 0.0f) || !(g.initialDensity >= 0.0f) || !(g.dissipation >= 0.0f) || !(g.cooling >= 0.0f) ||
            !(g.windDrag >= 0.0f) || !(g.vorticity >= 0.0f))
        {
            return std::format("gas volume {} ('{}'): its densities and rates must not be negative", i, g.name);
        }
    }
    for (size_t i = 0; i < particles.forces.size(); ++i)
    {
        if (const char* key = Unbounded::Of(particles.forces[i]))
        {
            return std::format("particle force {}: '{}' must be finite", i, key);
        }
    }
    const auto wrong = [&](u32 i, std::string_view what)
    { return std::format("particle emitter {} ('{}'): {}", i, particles.emitters[i].name, what); };
    // Who is born at whose particles and hits comes first: the capacities below follow those links.
    for (u32 i = 0; i < count; ++i)
    {
        const ParticleEmitter& e = particles.emitters[i];
        if (const char* key = Unbounded::Of(e))
        {
            return wrong(i, std::format("'{}' must be finite", key));
        }
        for (const i32 other : {e.parent, e.hitEmitter})
        {
            if (other >= i32(count) || other == i32(i))
            {
                return wrong(i, "it names an emitter that is not there, or itself");
            }
        }
        if (e.hits > gpu::kMaxParticleHits)
        {
            return wrong(i, std::format("{} particles a hit, at most {}", e.hits, gpu::kMaxParticleHits));
        }
        if (e.hits > 0 && e.hitEmitter < 0)
        {
            return wrong(i, "its hits name no emitter");
        }
    }
    // An emitter's slots depend on its parent's and on those of whoever hits for it: no circles among them.
    const std::vector<u32> order = BirthOrder(particles);
    if (order.size() < count)
    {
        std::vector<u8> ordered(count, 0);
        for (const u32 i : order)
        {
            ordered[i] = 1;
        }
        return wrong(u32(std::find(ordered.begin(), ordered.end(), u8(0)) - ordered.begin()),
                     "its births lead round in a circle (parents and hits)");
    }
    for (u32 i = 0; i < count; ++i)
    {
        const ParticleEmitter& hitting = particles.emitters[i];
        if (hitting.hits == 0)
        {
            continue;
        }
        const u32 born = u32(hitting.hitEmitter);
        const ParticleEmitter& e = particles.emitters[born];
        if (e.rate > 0.0f || e.perMetre > 0.0f || !e.bursts.empty() || e.parent >= 0)
        {
            return wrong(born,
                         std::format("it gives the births at the hits of '{}' and no others: it must have no rate, "
                                     "perMetre, bursts or parent",
                                     hitting.name));
        }
    }
    const std::vector<u32> capacities = ParticleCapacities(particles);
    std::vector<u64> atHits(count, 0); // the slots that the hits of others need
    for (u32 i = 0; i < count; ++i)
    {
        if (const ParticleEmitter& e = particles.emitters[i]; e.hits > 0)
        {
            atHits[size_t(e.hitEmitter)] += u64(capacities[i]) * e.hits;
        }
    }
    u64 slots = 0;  // of all emitters
    u64 bodies = 0; // of those whose bodies the description does not place
    u64 worn = 0;   // their meshes
    for (u32 i = 0; i < count; ++i)
    {
        const ParticleEmitter& e = particles.emitters[i];
        if (!(hlsl::dot(e.direction, e.direction) > 1e-12f))
        {
            return wrong(i, "its direction must not be zero");
        }
        if (!(e.rate >= 0.0f) || !(e.perMetre >= 0.0f) || !(e.warmUp >= 0.0f) || !(e.delay >= 0.0f) ||
            !(e.parentAge >= 0.0f))
        {
            return wrong(i, "its rates and times must not be negative");
        }
        for (const ParticleRange& r : {e.lifetime, e.size})
        {
            if (!(r.min >= 0.0f) || !(r.max >= r.min))
            {
                return wrong(i, "its lifetimes and sizes must be ranges that ascend from 0 or more");
            }
        }
        if (!(e.drag >= 0.0f) || !(e.dragSquared >= 0.0f) || !(e.cooling >= 0.0f) || !(e.eddies >= 0.0f) ||
            !(e.eddySize > 0.0f))
        {
            return wrong(i, "its drag, cooling and eddies must not be negative");
        }
        if (!Ascending(e.opacityCurve.keys) || !Ascending(e.sizeCurve.keys) || !Ascending(e.emissionCurve.keys) ||
            !Ascending(e.color.keys) || !Ascending(e.emission.keys))
        {
            return wrong(i, "a curve's keys must ascend");
        }
        if (e.lifetime.max <= 0.0f && e.rate + e.perMetre > 0.0f && e.capacity == 0 && e.instanceCount == 0)
        {
            return wrong(i, "a stream of particles that stay needs a capacity");
        }
        if (e.look == ParticleLook::Image && (e.material < 0 || u32(e.material) >= materials))
        {
            return wrong(i, "its look needs a material of the scene");
        }
        if (e.gas >= i32(particles.gases.size()))
        {
            return wrong(i, "its gas volume is not there");
        }
        if (!(e.gasDensity >= 0.0f) || !(e.gasPush >= 0.0f))
        {
            return wrong(i, "the smoke and the push it brings into its gas must not be negative");
        }
        if (e.columns == 0 || e.rows == 0)
        {
            return wrong(i, "a flipbook has at least one frame");
        }
        if (e.look == ParticleLook::Mesh)
        {
            if (e.meshes.empty() && e.instanceCount == 0)
            {
                return wrong(i, "its look needs a mesh of the scene");
            }
            if (!(e.bodyDensity > 0.0f))
            {
                return wrong(i, "its bodies need a density above 0");
            }
            for (const ParticleMesh& m : e.meshes)
            {
                if (m.mesh >= meshes || m.material >= materials)
                {
                    return wrong(i, "a mesh or a material of it is not in the scene");
                }
            }
        }
        if (atHits[i] > capacities[i])
        {
            return wrong(i,
                         std::format("the births at others' hits need {} slots and it can have {}: let fewer be born "
                                     "a hit, or give those that hit smaller capacities",
                                     atHits[i], capacities[i]));
        }
        if (e.capacity == 0 && capacities[i] == kMaxParticleCapacity)
        {
            return wrong(i, "its births would need more slots than an emitter can have: give it a capacity");
        }
        slots += capacities[i];
        if (e.look == ParticleLook::Mesh && e.instanceCount == 0)
        {
            bodies += capacities[i];
            worn += e.meshes.size();
        }
    }
    if (slots > kMaxParticleSlots)
    {
        return std::format("the particle emitters need {} slots together, at most {}: give them smaller capacities",
                           slots, kMaxParticleSlots);
    }
    if (bodies > kMaxParticleBodies || worn > kMaxParticleMeshes)
    {
        return std::format("the particle emitters have {} bodies of {} meshes together, at most {} of {}", bodies, worn,
                           kMaxParticleBodies, kMaxParticleMeshes);
    }
    return {};
}

void ParticleGasCells(const ParticleGas& gas, u32& x, u32& y, u32& z, float& cellSize)
{
    const float longest = std::max({gas.size.x, gas.size.y, gas.size.z, 0.01f});
    const u32 resolution = std::clamp(gas.resolution, 8u, 256u);
    cellSize = longest / float(resolution);
    const auto cells = [&](float extent) { return std::clamp(u32(std::ceil(extent / cellSize - 1e-3f)), 4u, 256u); };
    x = cells(gas.size.x);
    y = cells(gas.size.y);
    z = cells(gas.size.z);
}

ParticleEmitter MakeGasSource(const ParticleGas& gas, u32 index, float3 position, float radius, float rate, float heat,
                              float3 velocity)
{
    // The kernel the particles' amounts go into the cells under (ParticleGasFeed.hlsli) is 1 at its middle; this is its
    // integral, cubic metres: what the source gives in all.
    const float volume = 32.0f * std::numbers::pi_v<float> / 105.0f * radius * radius * radius;
    const float speed = hlsl::length(velocity);
    ParticleEmitter e;
    e.name = "Gas source";
    e.look = ParticleLook::Gas;
    e.position = position - velocity * (0.5f * kSourceLife); // they are at `position` halfway through their lives
    e.direction = speed > 0.0f ? velocity : e.direction;
    e.speed = speed;
    e.size = radius;
    e.rate = kSourceRate;
    e.lifetime = kSourceLife;
    e.gravity = 0.0f; // nothing moves them but their speed
    e.wind = 0.0f;
    e.forces = false;
    e.bodies = false;
    e.gas = i32(index);
    e.gasDensity = rate * gas.density * volume / kSourceRate;
    e.gasHeat = heat * volume / (kSourceRate * kSourceLife);
    e.gasPush = kSourcePush * volume / (kSourceRate * kSourceLife);
    return e;
}

float4 ParticleTurn(float3 direction, float degrees)
{
    const float3 d = hlsl::normalize(direction);
    // The shortest turn from +y to d; straight down, half a turn about x.
    float4 to{d.z, 0.0f, -d.x, 1.0f + d.y};
    if (to.w < 1e-6f)
    {
        to = {1.0f, 0.0f, 0.0f, 0.0f};
    }
    to = to * (1.0f / std::sqrt(hlsl::dot(to, to)));
    const float half = 0.5f * degrees * kDegrees;
    const float s = std::sin(half);
    const float c = std::cos(half);
    // to * (0, s, 0, c): first the turn about its own +y.
    return {to.x * c - to.z * s, to.w * s + to.y * c, to.z * c + to.x * s, to.w * c - to.y * s};
}

gpu::ParticleEmitterData MakeParticleEmitterData(const ParticleEmitter& e, u32 index)
{
    gpu::ParticleEmitterData d{};
    d.seed = e.seed != 0 ? e.seed : index + 1;
    const bool wraps = e.FollowsCamera();
    d.flags = (e.collide ? gpu::kParticleCollide : 0u) | (e.collide && e.stick ? gpu::kParticleStick : 0u) |
              (e.collide && e.dieOnHit ? gpu::kParticleDie : 0u) | (e.forces ? gpu::kParticleForces : 0u) |
              (wraps ? gpu::kParticleWrap : 0u) | (e.bodies ? gpu::kParticleBodies : 0u) |
              (e.hitAtEnd ? gpu::kParticleEnds : 0u) | (e.look == ParticleLook::Mesh ? gpu::kParticleBody : 0u);
    // Around the camera they are born all over the box unless a shape says where.
    const bool anywhere = wraps && e.shape == ParticleShape::Point;
    d.extent = anywhere ? e.around : e.extent;
    d.shape = u32(anywhere ? ParticleShape::Box : e.shape);
    d.shell = std::clamp(e.shell, 0.0f, 1.0f);
    d.spread = std::cos(std::clamp(e.spread, 0.0f, 180.0f) * kDegrees);
    d.radial = e.radial;
    d.inherit = e.inherit;
    const bool stays = e.lifetime.max <= 0.0f || (e.look == ParticleLook::Mesh && e.instanceCount > 0);
    d.lifetime = stays ? hlsl::float2{gpu::kParticleForever, gpu::kParticleForever}
                       : hlsl::float2{std::max(e.lifetime.min, 1e-3f), e.lifetime.max};
    d.speed = {e.speed.min, e.speed.max};
    d.size = {e.size.min, e.size.max};
    d.buoyancy = e.buoyancy;
    d.cooling = e.cooling;
    d.gravity = 9.81f * e.gravity;
    d.drag = e.drag;
    d.dragSquared = e.dragSquared;
    d.wind = e.wind;
    d.eddies = e.eddies;
    d.eddyWave = 1.0f / std::max(e.eddySize, 1e-3f);
    d.flutter = e.flutter;
    d.bounce = std::clamp(e.bounce, 0.0f, 1.0f);
    d.friction = std::clamp(e.friction, 0.0f, 1.0f);
    d.contact = std::max(e.contact, 0.0f);
    d.gas = gpu::kParticleNone;
    d.wrap = e.around;
    d.hits = (e.collide || e.hitAtEnd) && e.hitEmitter >= 0 && e.hits > 0
                 ? std::min(e.hits, gpu::kMaxParticleHits) | (u32(e.hitEmitter) << 8)
                 : 0u;
    d.gasDensity = e.gasDensity;
    d.gasHeat = e.gasHeat;
    d.gasPush = e.gasPush;
    return d;
}

gpu::ParticleLookData MakeParticleLookData(const ParticleEmitter& e)
{
    gpu::ParticleLookData d{};
    d.look = u32(e.look);
    d.lit = e.lit ? 1u : 0u;
    d.material = e.material >= 0 ? u32(e.material) : gpu::kParticleNone;
    d.frames = std::min(e.columns, 0xFFFFu) | (std::min(e.rows, 0xFFFFu) << 16);
    d.rotation = {e.rotation.min * kDegrees, e.rotation.max * kDegrees};
    d.spin = {e.spin.min * kDegrees, e.spin.max * kDegrees};
    d.framesPerSecond = std::max(e.framesPerSecond, 0.0f);
    d.stretch = std::max(e.stretch, 0.0f);
    d.anisotropy = std::clamp(e.anisotropy, -0.95f, 0.95f);
    d.detail = std::max(e.detail, 0.0f);
    d.softness = std::max(e.softness, 0.0f);
    d.shadow = std::clamp(e.shadow, 0.0f, 1.0f);
    d.distance = std::max(e.distance, 0.0f);
    d.forever = std::max(e.forever, 1e-3f);
    return d;
}

void MakeParticleCurve(const ParticleEmitter& e, std::span<gpu::ParticleCurveSample> samples)
{
    const float born = std::max(e.sizeCurve.At(0.0f), 1e-3f);
    for (size_t i = 0; i < samples.size(); ++i)
    {
        const float life = samples.size() > 1 ? float(i) / float(samples.size() - 1) : 0.0f;
        gpu::ParticleCurveSample& s = samples[i];
        s.color = e.color.At(life);
        s.size = std::max(e.sizeCurve.At(life), 0.0f);
        s.opacity = std::max(e.opacityCurve.At(life), 0.0f) * e.opacity;
        if (e.look == ParticleLook::Smoke) // the same smoke in a larger puff
        {
            const float grown = std::max(s.size / born, 1e-3f);
            s.opacity /= grown * grown;
        }
        s.emission = e.emission.At(life) * (e.emissionNits * std::max(e.emissionCurve.At(life), 0.0f));
    }
}

} // namespace air::renderer
