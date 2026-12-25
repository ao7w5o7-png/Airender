// A frame's step of the particles (ParticleStep.hlsli, docs/architecture.md §8.44): every slot of the dispatch's runs
// that holds a living one ages and moves. The including shader defines AIR_PARTICLE_COLLIDE to 1 for those that meet
// the scene's surfaces, a ray along each one's way, and AIR_PARTICLE_SEA to 1 where the scene has a sea: they meet its
// waves by its fields, as it is in the TLAS in some frames only (§8.36), and those rays go on past it.
#include "ParticleCommon.hlsli"
#include "air/renderer/shader/ColliderAir.hlsli"
#if AIR_PARTICLE_COLLIDE
#include "air/renderer/shader/SceneTrace.hlsli"
#endif
#if AIR_PARTICLE_SEA
#include "air/renderer/shader/OceanSample.hlsli"
SamplerState gLinearWrap : register(s2);
static const uint kPast = kInstanceOcean; // whose surfaces the rays go on past

// The height of the sea's surface where p is, its unit normal n there, and what way that water came in the frame:
// as the frame ends, or (`began`) as it began (the normal is a frame ahead then). The waves are sampled at a footprint
// of 5 cm, as for what floats on them.
float ParticleSeaHeight(ParticleFrame f, float3 p, bool began, out float3 n, out float3 moved)
{
    ByteAddressBuffer info = ResourceDescriptorHeap[f.sea];
    OceanHeader h = OceanLoadHeader(info);
    h.displacement = began ? f.seaBegin : f.seaEnd;
    h.previousDisplacement = f.seaBegin;
    float height = OceanSurfaceAt(h, gLinearWrap, p.xz - f.seaTranslation.xz, 0.05f, moved, n);
    n = n.y > 0.2f ? n : float3(0.0f, 1.0f, 0.0f); // (where a crest folds it has none)
    return f.seaTranslation.y + height;
}

// How high p was above it `share` of the frame before that ends.
float ParticleOverSea(ParticleFrame f, float3 p, float share)
{
    float3 n;
    float3 moved;
    float height = ParticleSeaHeight(f, p, true, n, moved);
    [branch]
    if (share < 1.0f)
    {
        height = lerp(ParticleSeaHeight(f, p, false, n, moved), height, share);
    }
    return p.y - height;
}

// The place over or under p as far from its surface as `reach`.
float3 ParticleOntoSea(ParticleFrame f, float3 p, float reach)
{
    float3 n;
    float3 moved;
    float height = ParticleSeaHeight(f, p, false, n, moved);
    return float3(p.x, height + reach / n.y, p.z);
}
#else
static const uint kPast = 0u;
#endif

[numthreads(kParticleGroup, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint group = ParticleGroupIndex(groupId);
    if (group >= g.groups)
    {
        return;
    }
    ParticleTableData t = Tables();
    ParticleFrame f = ParticleLoadFrame(t);
    uint entry = ParticleFindEntry(t, f.runOffset, sizeof(ParticleRun), g.first, g.count, group);
    ParticleRun run = ParticleLoadRun(t, f, entry);
    uint i = (group - run.firstGroup) * kParticleGroup + thread;
    bool alive = false;
    if (i < run.count)
    {
        ParticleEmitterData e = ParticleLoadEmitter(t, f, run.emitter);
        RWStructuredBuffer<ParticleState> states = ResourceDescriptorHeap[f.states];
        uint slot = run.first + i;
        ParticleState s = states[slot];
        float lifetime = ParticleLifetime(e, s.seed);
        if (s.age < lifetime)
        {
            float dt = f.timeStep;
            float step = ParticleStepTime(s.age, dt);
            s.position -= f.shift;
            s.age += dt;
            alive = s.age < lifetime;
            bool ends = !alive;
            bool gave = false; // its births of this step
            if ((s.seed & kParticleResting) == 0u && step > 0.0f)
            {
                float4 flow = float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (e.gas != kParticleNone)
                {
                    flow = ParticleGasFlow(ParticleLoadGas(t, f, e.gas), s.position);
                }
                float3 air = ParticleAir(e, f.wind, s.position, flow);
                if (e.flutter > 0.0f)
                {
                    air += ParticleFlutter(s.seed, s.age) * e.flutter;
                }
                float3 push = ParticleWeight(e, s.age - 0.5f * step);
                if ((e.flags & kParticleForces) != 0u)
                {
                    for (uint k = 0u; k < f.forceCount; ++k)
                    {
                        ParticleForceAt(ParticleLoadForce(t, f, k), s.position, air, push);
                    }
                }
                if ((e.flags & kParticleBodies) != 0u && f.colliderCount > 0u)
                {
                    StructuredBuffer<Collider> colliders = ResourceDescriptorHeap[g.colliders];
                    for (uint k = 0u; k < f.colliderCount; ++k)
                    {
                        air += ColliderAir(colliders[k], s.position);
                    }
                }
                float3 from = s.position;
                float3 before = s.velocity;
                ParticleMove(e, s.position, s.velocity, air, push, step);
#if AIR_PARTICLE_COLLIDE
                float3 way = s.position - from;
                bool moves = dot(way, way) > 1e-12f;
                if (moves || AIR_PARTICLE_SEA != 0) // (a wave comes to what does not move)
                {
                    float reach = e.contact * ParticleBirthSize(e, s.seed);
                    bool stands = false; // something is in its way: the plane through `at` with the unit normal n
                    float3 at = from;
                    float3 n = float3(0.0f, 1.0f, 0.0f);
                    if (moves)
                    {
                        float3 feeler = ParticleFeeler(way, push, reach);
                        float distance = length(feeler);
                        float3 direction = feeler / distance;
                        float hit;
                        stands = SceneTrace(f.tlas, f.instances, kRayMaskStatic, kPast, from + f.traceShift, direction,
                                            distance, hit, n);
                        n = dot(n, direction) > 0.0f ? -n : n;
                        at = from + direction * hit;
                    }
                    bool sea = false; // it is the water, whose velocity is `drift`
                    float3 drift = float3(0.0f, 0.0f, 0.0f);
#if AIR_PARTICLE_SEA
                    // Looked at only by what ends the step lower than the highest wave and began it above the lowest;
                    // where the step began only by what ends it in the water or too near to it.
                    float3 began = from;
                    bool above = false; // it began above the water, and may end in it
                    [branch]
                    if (s.position.y - reach < f.seaTop && from.y > f.seaBottom - kParticleSunk)
                    {
                        float3 up;
                        float3 moved;
                        float3 water = s.position;
                        water.y = ParticleSeaHeight(f, water, false, up, moved);
                        [branch]
                        if (dot(s.position - water, up) < reach)
                        {
                            float share = step / f.timeStep; // (what was born in the frame has less)
                            float over = ParticleOverSea(f, from, share);
                            above = over >= -kParticleSunk;
                            sea = ParticleMeetsSea(over, water, up, moved * share, reach, step,
                                                   stands ? ParticleShareTo(from, s.position, at, n, reach) : 2.0f,
                                                   s.position, from, before, s.velocity, air, drift);
                            stands = stands || sea;
                            at = sea ? water : at;
                            n = sea ? up : n;
                        }
                    }
#endif
                    if (stands)
                    {
                        float left;
                        uint met = ParticleMeet(e, from, before, s.position, s.velocity, at, n, reach, step, left);
#if AIR_PARTICLE_SEA
                        if (sea) // away from where the step ends the waves are not that plane
                        {
                            s.position = ParticleOntoSea(f, s.position, reach);
                        }
#endif
                        if ((met & kParticleStruck) != 0u && (e.hits & 0xFFu) != 0u &&
                            (e.flags & kParticleCollide) != 0u)
                        {
                            // (births begin at the frame's end: from the water as it is then)
                            ParticleHit(f, e, states, slot, s, s.position, n, s.velocity + drift);
                            gave = true;
                        }
                        bool rests = (met & kParticleRested) != 0u || (met != 0u && (e.flags & kParticleStick) != 0u);
                        if ((met != 0u && (e.flags & kParticleDie) != 0u) || (rests && sea))
                        {
                            alive = false;
                            ends = ends || (rests && sea); // the water bears nothing: that is its life's end
                            s.age = max(s.age, lifetime);
                        }
                        else if (rests)
                        {
                            s.velocity = float3(0.0f, 0.0f, 0.0f);
                            s.seed |= kParticleResting;
                        }
                        else if (met != 0u)
                        {
                            ParticleGoOn(e, s.position, s.velocity, at, n, reach, air, push, left);
#if AIR_PARTICLE_SEA
                            [branch]
                            if (s.position.y - reach < f.seaTop && began.y > f.seaBottom - kParticleSunk)
                            {
                                // The waves are another plane there, or what it met has thrown it into them.
                                float3 on = ParticleOntoSea(f, s.position, reach);
                                bool under = on.y > s.position.y;
                                [branch]
                                if (under && !above)
                                {
                                    above = ParticleOverSea(f, began, step / f.timeStep) >= -kParticleSunk;
                                }
                                s.position = under && above ? on : s.position;
                            }
#endif
                        }
                        s.velocity += drift;
                    }
                }
#endif
            }
            if ((e.flags & kParticleWrap) != 0u)
            {
                float3 at = ParticleWrapped(e, s.position);
                if (any(abs(at - s.position) > e.wrap))
                {
                    s.position = at; // on the other side, where it does not lie on anything any more
                    s.seed &= ~kParticleResting;
                }
            }
            if (ends && !gave && (e.flags & kParticleEnds) != 0u && (e.hits & 0xFFu) != 0u)
            {
                float speed = length(s.velocity);
                ParticleHit(f, e, states, slot, s, s.position,
                            speed > 1e-4f ? s.velocity / speed : float3(0.0f, 1.0f, 0.0f), s.velocity);
            }
            states[slot] = s;
        }
        else if (s.age < kParticleGone)
        {
            states[slot].age = kParticleGone; // it ended in the step before, whose last share its gas has got
        }
    }
    uint living = WaveActiveCountBits(alive); // the group's threads are all of one emitter
    if (WaveIsFirstLane() && living > 0u)
    {
        RWByteAddressBuffer counters = ResourceDescriptorHeap[f.counters];
        counters.InterlockedAdd(run.emitter * 4u, living);
    }
}
