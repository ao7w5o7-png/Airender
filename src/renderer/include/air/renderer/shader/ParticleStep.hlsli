// What a particle does (ParticleShared.h, docs/architecture.md §8.44): how it is born, how the air, gravity and the
// scene's force fields move it, and how it meets a surface. Shared by C++ and HLSL (the tests step it on the CPU; the
// including code chooses the namespace).
//
// The motion is one of drag towards the air: a particle's velocity goes to the air's (the wind, its own eddies, a gas
// that carries it, the force fields, the bodies going by) at the rate drag + dragSquared x its speed against it, while
// gravity, its buoyancy and what attracts it push it on. Over a step the rate and the pushes are held, and the
// equation solved exactly for them: smoke, which has next to no inertia, and shot, which has little else, are the same
// code, and no step is too long to be stable.
#ifndef AIR_RENDERER_PARTICLE_STEP_HLSLI
#define AIR_RENDERER_PARTICLE_STEP_HLSLI

#include "air/renderer/shader/ParticleShared.h"
#include "air/renderer/shader/Quaternions.hlsli"
#include "air/renderer/shader/WindField.hlsli"

AIR_CONST float kParticleTau = 6.28318531f;
AIR_CONST float kParticleRestSpeed = 0.12f; // m/s: slower than this after a hit from above, it lies still
AIR_CONST float kParticleGlide = 10.0f;     // what glides along a surface loses of its speed as if it hit it so often a second

AIR_INLINE uint ParticleHash(uint h)
{
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    return h ^ (h >> 16u);
}

// The seed of the i-th birth after one whose number gave `first` (ParticleFirstSeed): the same however births are
// batched.
AIR_INLINE uint ParticleSeed(uint first, uint i)
{
    return ParticleHash(first + i) & kParticleRandomBits;
}
AIR_INLINE uint ParticleFirstSeed(uint emitterSeed, uint number)
{
    return ParticleHash(emitterSeed * 0x9E3779B9u + 0x64E6D1B5u) + number;
}

// A particle's random number of a channel: the same whenever it is asked for (nothing drawn at birth is kept).
AIR_CONST uint kParticleRandomAge = 0u;
AIR_CONST uint kParticleRandomPlace = 1u;     // three
AIR_CONST uint kParticleRandomDirection = 4u; // two
AIR_CONST uint kParticleRandomSpeed = 6u;
AIR_CONST uint kParticleRandomLifetime = 7u;
AIR_CONST uint kParticleRandomSize = 8u;
AIR_CONST uint kParticleRandomLook = 9u;     // and on: the renderers'
AIR_CONST uint kParticleRandomFlutter = 64u; // three
AIR_INLINE float ParticleRandom(uint seed, uint channel)
{
    return float(ParticleHash((seed & ~kParticleResting) ^ (channel * 0x9E3779B9u)) >> 8u) * (1.0f / 16777216.0f);
}

AIR_INLINE float ParticleLifetime(ParticleEmitterData e, uint seed)
{
    return lerp(e.lifetime.x, e.lifetime.y, ParticleRandom(seed, kParticleRandomLifetime));
}

// Its radius at birth, metres (its curves scale it from there).
AIR_INLINE float ParticleBirthSize(ParticleEmitterData e, uint seed)
{
    float steps = float((seed >> kParticleScaleShift) & 31u) - float(kParticleScaleOne);
    return lerp(e.size.x, e.size.y, ParticleRandom(seed, kParticleRandomSize)) * exp(steps * 0.173286795f); // ln 2 / 4
}

// Where in the emitter's shape a particle is born, in the emitter's axes, and which way is out of it from there.
AIR_INLINE void ParticlePlace(ParticleEmitterData e, uint seed, AIR_OUT(float3) offset, AIR_OUT(float3) outward)
{
    float a = ParticleRandom(seed, kParticleRandomPlace);
    float b = ParticleRandom(seed, kParticleRandomPlace + 1u);
    float c = ParticleRandom(seed, kParticleRandomPlace + 2u);
    float turn = kParticleTau * a;
    offset = float3(0.0f, 0.0f, 0.0f);
    outward = float3(0.0f, 1.0f, 0.0f);
    if (e.shape == kParticleSphere)
    {
        float y = 1.0f - 2.0f * b;
        float r = sqrt(max(1.0f - y * y, 0.0f));
        outward = float3(r * cos(turn), y, r * sin(turn));
        offset = outward * e.extent * lerp(pow(c, 1.0f / 3.0f), 1.0f, e.shell);
    }
    else if (e.shape == kParticleBox)
    {
        offset = float3(2.0f * a - 1.0f, 2.0f * b - 1.0f, 2.0f * c - 1.0f);
        float reach = max(max(abs(offset.x), abs(offset.y)), max(abs(offset.z), 1e-6f));
        offset = offset * lerp(1.0f, 1.0f / reach, e.shell);
        outward = offset * rsqrt(max(dot(offset, offset), 1e-12f));
        offset = offset * e.extent;
    }
    else if (e.shape == kParticleDisc)
    {
        outward = float3(cos(turn), 0.0f, sin(turn));
        offset = outward * e.extent * lerp(sqrt(b), 1.0f, e.shell);
        offset.y = (2.0f * c - 1.0f) * e.extent.y;
    }
    else if (e.shape == kParticleRing)
    {
        float3 middle = float3(cos(turn), 0.0f, sin(turn));
        float around = kParticleTau * b;
        outward = middle * cos(around) + float3(0.0f, sin(around), 0.0f);
        offset = middle * e.extent.x + outward * (e.extent.y * lerp(sqrt(c), 1.0f, e.shell));
    }
}

// How old birth i of a batch is at the end of the frame: a stream's births each fall somewhere in their own share of it
// (drops, not a grille), the same place whatever the frames (ParticleSchedule::Stream).
AIR_INLINE float ParticleBirthAge(ParticleBatch b, uint i, uint seed)
{
    float share = (float(i) + ParticleRandom(seed, kParticleRandomAge)) / float(max(b.count, 1u));
    return max(lerp(b.oldest, b.youngest, share), 0.0f);
}

// A birth at `at` (the emitter's place when it happened) of an emitter that moves at `carrier`. `age`: at the end of
// the frame; the state's is that at its start (below zero), so that the frame's step takes it from its birth on.
AIR_INLINE ParticleState ParticleBirth(ParticleEmitterData e, uint seed, float4 turn, float3 at, float3 carrier,
                                       float strength, float age, float dt)
{
    float3 offset;
    float3 outward;
    ParticlePlace(e, seed, offset, outward);
    // A direction within the cone around +y, evenly over its solid angle.
    float y = lerp(e.spread, 1.0f, ParticleRandom(seed, kParticleRandomDirection));
    float r = sqrt(max(1.0f - y * y, 0.0f));
    float around = kParticleTau * ParticleRandom(seed, kParticleRandomDirection + 1u);
    float speed = lerp(e.speed.x, e.speed.y, ParticleRandom(seed, kParticleRandomSpeed));
    float3 v = float3(r * cos(around), y, r * sin(around)) * speed + outward * e.radial;
    ParticleState s;
    s.position = at + QuatRotate(turn, offset);
    s.age = age - dt;
    s.velocity = QuatRotate(turn, v) * strength + carrier * e.inherit;
    s.seed = seed;
    return s;
}

// A frame's step moves a particle for this long: a birth of the frame only since then.
AIR_INLINE float ParticleStepTime(float age, float dt)
{
    return clamp(age + dt, 0.0f, dt);
}

// An emitter's own eddies in the air at p: eight waves of velocity from its eddies' size down to a sixth of it, each
// perpendicular to its wave vector (so the flow has no sources), their speeds falling as Kolmogorov's, of spread 1 in
// all; they churn at their turnover rates. The wave vectors are multiples of 1 / 8: the field repeats after
// kParticleEddyPeriod sizes along each axis, so that eddyShift, however far the render origin went, is a small number.
AIR_CONST float kParticleEddyPeriod = 50.2654825f; // 8 x 2 pi
AIR_INLINE float3 ParticleEddies(ParticleEmitterData e, float3 p)
{
    float3 q = p * e.eddyWave + e.eddyShift;
    q.x += float(e.seed & 255u) * 1.37f;
    q.z += float((e.seed >> 8u) & 255u) * 1.91f;
    float t = e.eddyChurn;
    float3 v = float3(-0.0863f, -0.0162f, 0.6247f) * cos(dot(float3(3.375f, 6.125f, 0.625f), q) + 0.7391f + 3.3851f * t);
    v = v + float3(0.0824f, 0.4513f, -0.3636f) * cos(dot(float3(7.875f, -3.25f, -2.25f), q) + 4.4477f + 3.9302f * t);
    v = v + float3(-0.3783f, 0.3804f, 0.0860f) * cos(dot(float3(1.875f, 4.125f, -10.0f), q) + 5.8308f + 4.5631f * t);
    v = v + float3(-0.2532f, -0.1828f, 0.3959f) * cos(dot(float3(-1.5f, -12.0f, -6.5f), q) + 2.1536f + 5.2980f * t);
    v = v + float3(0.0305f, -0.4482f, 0.1309f) * cos(dot(float3(-16.75f, -2.125f, -3.375f), q) + 3.2388f + 6.1512f * t);
    v = v + float3(-0.3458f, -0.2404f, -0.1059f) * cos(dot(float3(-12.75f, 13.5f, 11.0f), q) + 0.4783f + 7.1417f * t);
    v = v + float3(0.0818f, 0.2797f, 0.2785f) * cos(dot(float3(-8.25f, -16.875f, 19.375f), q) + 5.0224f + 8.2918f * t);
    v = v + float3(0.0722f, -0.3666f, 0.0180f) * cos(dot(float3(14.0f, 4.25f, 30.375f), q) + 0.1350f + 9.6271f * t);
    return v * e.eddies;
}

// A particle's own swaying at an age (ParticleEmitter::flutter): a smooth random motion of root mean square 1 that its
// neighbours do not share.
AIR_INLINE float3 ParticleFlutter(uint seed, float age)
{
    float rate = 1.6f + 1.8f * ParticleRandom(seed, kParticleRandomFlutter); // radians per second
    float3 v = float3(0.0f, 0.0f, 0.0f);
    AIR_UNROLL
    for (uint i = 0u; i < 2u; ++i)
    {
        uint h = ParticleHash((seed & kParticleRandomBits) ^ ((kParticleRandomFlutter + 1u + i) * 0x9E3779B9u));
        float3 phase = float3(float(h & 1023u), float((h >> 10u) & 1023u), float(h >> 22u)) * (kParticleTau / 1024.0f);
        float turned = age * rate * (1.0f + 0.7f * float(i));
        v = v + float3(sin(phase.x + turned), sin(phase.y + turned * 0.83f), sin(phase.z + turned * 1.19f));
    }
    return v * 0.57735027f;
}

// The wind at p as particles feel it. Its gusts are those that cross their emitter's middle, the same all along the
// wind: as waves of speed (WindGust) they press the air together wherever a faster part catches up with a slower one.
// Leaves do not mind; a snowfall shows it within seconds, its flakes swept into sheets. A flow whose speed varies only
// across its way has no such places.
AIR_INLINE float3 ParticleWind(ParticleEmitterData e, WindData w, float3 p)
{
    float3 way = w.mean * (1.0f / w.speed);
    float3 abeam = p - way * dot(p - e.centre, way);
    return WindInGust(w, p, max(p.y - e.ground, 0.0f), WindGust(w, abeam));
}

// How far the flow of a gas (its velocity w = 1) stands for the wind at p: wholly in its box, going over into the open
// air's within four cells of its sides, not at all outside. `at`: p over the box, 0 - 1.
AIR_INLINE float ParticleGasShare(ParticleGasData gas, float3 p, AIR_OUT(float3) at)
{
    float3 cells = float3(float(gas.cellsX), float(gas.cellsY), float(gas.cellsZ));
    float3 inside = (p - gas.corner) * (1.0f / gas.cell); // cells
    at = inside / cells;
    float3 beyond = cells - inside;
    float nearest = min(min(min(inside.x, inside.y), inside.z), min(min(beyond.x, beyond.y), beyond.z));
    return saturate(nearest * 0.25f);
}

// The air's motion at p: the wind, where a gas carries the particle its `flow` in the wind's place (w: how far,
// ParticleGasShare), and the emitter's own eddies in either.
AIR_INLINE float3 ParticleAir(ParticleEmitterData e, WindData wind, float3 p, float4 flow)
{
    float3 air = float3(0.0f, 0.0f, 0.0f);
    if (e.wind != 0.0f && wind.speed > 0.0f && flow.w < 1.0f)
    {
        air = ParticleWind(e, wind, p) * e.wind;
    }
    air = lerp(air, float3(flow.x, flow.y, flow.z), flow.w);
    if (e.eddies > 0.0f)
    {
        air = air + ParticleEddies(e, p);
    }
    return air;
}

// A force field at p: what it adds to the air's motion and to the particle's acceleration.
AIR_INLINE void ParticleForceAt(ParticleForceData f, float3 p, AIR_INOUT(float3) air, AIR_INOUT(float3) push)
{
    float3 d = p - f.position;
    float distance = length(d);
    float inside = saturate(1.0f - distance / f.radius);
    if (inside <= 0.0f)
    {
        return;
    }
    float fade = inside * inside * (3.0f - 2.0f * inside); // still at the edge
    float3 outward = d * (1.0f / max(distance, 1e-4f));
    if (f.type == kParticleAttract)
    {
        push = push - outward * (f.strength * fade);
    }
    else if (f.type == kParticleVortex)
    {
        // Turning as a body within its core, falling off as 1 / r around it.
        float3 side = d - f.axis * dot(d, f.axis);
        float r = length(side);
        float3 radial = side * (1.0f / max(r, 1e-4f));
        float core2 = f.core * f.core;
        float turn = 2.0f * f.core * r / (core2 + r * r);
        float middle = core2 / (core2 + r * r);
        air = air + (cross(f.axis, radial) * turn + f.axis * (f.lift * middle) - radial * (f.pull * turn)) *
                        (f.strength * fade);
    }
    else if (f.type == kParticleFan)
    {
        air = air + f.axis * (f.strength * fade);
    }
    else
    {
        air = air + outward * (f.strength * fade);
    }
}

// Moves a particle for dt seconds through air of velocity `air`, `push` its other accelerations.
AIR_INLINE void ParticleMove(ParticleEmitterData e, AIR_INOUT(float3) position, AIR_INOUT(float3) velocity, float3 air,
                             float3 push, float dt)
{
    // slip = velocity - air:  slip' = push - k slip, so slip(t) = slip e^(-kt) + push (1 - e^(-kt)) / k.
    float3 slip = velocity - air;
    float x = (e.drag + e.dragSquared * length(slip)) * dt;
    float left = exp(-x);
    float mean = x > 1e-3f ? (1.0f - left) / x : 1.0f - 0.5f * x;             // e^(-kt) averaged over the step
    float gain = x > 2e-2f ? (1.0f - mean) / x : 0.5f - x * (1.0f / 6.0f); // and what it took of a constant push
    position = position + (air + slip * mean) * dt + push * (gain * dt * dt);
    velocity = air + slip * left + push * (mean * dt);
}

// The accelerations of its own weight and warmth at an age.
AIR_INLINE float3 ParticleWeight(ParticleEmitterData e, float age)
{
    return float3(0.0f, e.buoyancy * exp(-e.cooling * max(age, 0.0f)) - e.gravity, 0.0f);
}

// Where a step's way ends for the ray that looks for the surfaces in it: by `reach`, how far the particle keeps from
// them, beyond its own end, both along the way and to where the particle is pushed. A ray along the way alone would find
// the ground a particle glides over only once it had sunk into it.
AIR_INLINE float3 ParticleFeeler(float3 way, float3 push, float reach)
{
    float force2 = dot(push, push);
    float3 press = force2 > 1e-6f ? push * rsqrt(force2) : float3(0.0f, -1.0f, 0.0f);
    return way + (way * rsqrt(max(dot(way, way), 1e-12f)) + press) * reach;
}

// The share of a step's way from `from` to `to` after which a particle is as near as `reach` to the plane through p
// with the unit normal n. 0: it was nearer already; 2: it does not come that near, or moves away from it.
AIR_INLINE float ParticleShareTo(float3 from, float3 to, float3 p, float3 n, float reach)
{
    float start = dot(from - p, n) - reach;
    float end = dot(to - p, n) - reach;
    return end >= min(start, 0.0f) ? 2.0f : start > 0.0f ? start / (start - end) : 0.0f;
}

// What became of a step where a surface stood in its way (ParticleMeet): flags.
AIR_CONST uint kParticleMet = 1u;    // it touched it,
AIR_CONST uint kParticleStruck = 2u; // hard enough for a hit
AIR_CONST uint kParticleRested = 4u; // and comes to rest there

// A step that began at `from` with the velocity `before` and led to `position` and `velocity`, and a surface: the plane
// through p with the unit normal n, on whose side the particle came. If it came as near to it as `reach` in that step, it
// is where and as fast as it then is, thrown back or gliding, with `left` seconds of the step's `dt` to go
// (ParticleGoOn); 0: it did not.
AIR_INLINE uint ParticleMeet(ParticleEmitterData e, float3 from, float3 before, AIR_INOUT(float3) position,
                             AIR_INOUT(float3) velocity, float3 p, float3 n, float reach, float dt, AIR_OUT(float) left)
{
    left = 0.0f;
    float share = ParticleShareTo(from, position, p, n, reach);
    if (share > 1.0f)
    {
        return 0u;
    }
    position = lerp(from, position, share) + n * max(reach - dot(from - p, n), 0.0f);
    // Its speed towards the surface there: the square grows evenly over the way, as the work of what pushes it does. (With
    // the speed at the step's end every bounce would win what the rest of the step added.)
    float a = dot(before, n);
    float b = dot(velocity, n);
    float into = sqrt(lerp(a * a, b * b, share));
    float3 along = lerp(before, velocity, share);
    along = along - n * dot(along, n);
    left = dt * (1.0f - share);
    bool strikes = into > kParticleRestSpeed || (e.flags & (kParticleStick | kParticleDie)) != 0u;
    float kept = max(1.0f - e.friction, 1e-3f);
    velocity = strikes ? along * (1.0f - e.friction) + n * (into * e.bounce)
                       : along * exp(log(kept) * kParticleGlide * left);
    bool rests = n.y > 0.5f && dot(velocity, velocity) < kParticleRestSpeed * kParticleRestSpeed;
    return kParticleMet | (strikes ? kParticleStruck : 0u) | (rests ? kParticleRested : 0u);
}

// The rest of that step, `left` seconds: away from the surface, or along it.
AIR_INLINE void ParticleGoOn(ParticleEmitterData e, AIR_INOUT(float3) position, AIR_INOUT(float3) velocity, float3 p,
                             float3 n, float reach, float3 air, float3 push, float left)
{
    ParticleMove(e, position, velocity, air, push, left);
    float height = dot(position - p, n) - reach;
    if (height < 0.0f)
    {
        position = position - n * height;
        velocity = velocity - n * min(dot(velocity, n), 0.0f);
    }
}

// The sea moves and curves under a particle's step. What was farther than this under water when the step began does not
// meet its surface: it sinks or rises freely. (Nearer it may be by rounding alone.)
AIR_CONST float kParticleSunk = 0.01f; // m

// A step's end in the water, or nearer to it than `reach`. The water there is the plane through p with the unit normal n
// and came `moved` in the step's `dt` seconds; `over`: how high above the water the step began (less than 0: under it).
// True: the particle meets it before `share` of its way, and from here on everything is as that water sees it at the
// step's end: where the step began, and the velocities, less its own, `drift`.
AIR_INLINE bool ParticleMeetsSea(float over, float3 p, float3 n, float3 moved, float reach, float dt, float share,
                                 float3 to, AIR_INOUT(float3) from, AIR_INOUT(float3) before,
                                 AIR_INOUT(float3) velocity, AIR_INOUT(float3) air, AIR_OUT(float3) drift)
{
    drift = float3(0.0f, 0.0f, 0.0f);
    float3 start = from + moved;
    start = start + n * (over * n.y - dot(start - p, n));
    if (over < -kParticleSunk || ParticleShareTo(start, to, p, n, reach) >= share)
    {
        return false;
    }
    drift = moved / dt;
    from = start;
    before = before - drift;
    velocity = velocity - drift;
    air = air - drift;
    return true;
}

// Back into the box around `centre` on the other side of where it left it.
AIR_INLINE float ParticleWrapAxis(float x, float centre, float halfSide)
{
    float u = (x - centre) / (2.0f * halfSide) + 0.5f;
    return centre + (u - floor(u) - 0.5f) * 2.0f * halfSide;
}

AIR_INLINE float3 ParticleWrapped(ParticleEmitterData e, float3 p)
{
    return float3(ParticleWrapAxis(p.x, e.centre.x, e.wrap.x), ParticleWrapAxis(p.y, e.centre.y, e.wrap.y),
                  ParticleWrapAxis(p.z, e.centre.z, e.wrap.z));
}

#endif
