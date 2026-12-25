// The step of a chunk (BodyShared.h, docs/architecture.md §8.44): a rigid box of its mesh's size that flies as a sprite
// does (ParticleStep.hlsli), tumbles, bounces off its corners, slides and rolls to rest on a side and sleeps there.
// Shared by C++ and HLSL (the tests step it on the CPU); besides what DynamicsStep.hlsli asks for, the including code
// defines before this file:
//   void BodyForces(float3 p, inout float3 air, inout float3 push)
//       the scene's force fields at p (ParticleForceAt)
//   float4 BodyFlow(float3 p)
//       the flow of the gas that carries it at p, and how much of it is there (ParticleAir)
//
// Surfaces. Two rays a frame find the planes it may meet in it: one from its middle along the frame's way and its own
// reach beyond (so nothing is passed through, however fast it goes), one straight down. Against those planes the frame
// is taken in short steps: a corner that strikes one does so where it meets it, and an impulse at every corner that
// would pass a plane by the step's end turns it back (sequential impulses, four rounds). A side lying flat so keeps
// its place exactly, with nothing to push out again: it does not jitter. Where no plane is near, one step takes the
// whole frame. Chunks do not meet each other, nor what else moves but for the dynamics' bodies.
//
// Gaps. The rays from its middle see nothing of a gap's rims. Whether it lies across one that is narrower than itself is
// found out by rays that go from its middle down to where its sides end (ChunkFooting): two opposite sides have to find
// ground (ChunkBridge). They are cast where such a gap may be, not in every frame: by one that lay on something when its
// middle has lost it; by one that falls, under a side a frame in the place of the second ray, which there sees what the
// first does, and under all once a side had higher ground than its middle; and by a thrown one whose two rays differ so.
// So few rays miss a gap now and then, and its chunk falls through. In walls and ceilings only the middle's rays count.
//
// Water carries it by the share of it that is under (ChunkWaterAt). Afloat or on the bed it sleeps as it does on land,
// for as long as neither the surface nor the flow would move it.
//
// Energy. Spinning freely it keeps its angular momentum, never gaining energy by the length of the step; a bounce gives
// back `bounce` of the speed at most, and a slow one nothing.
#ifndef AIR_RENDERER_CHUNK_STEP_HLSLI
#define AIR_RENDERER_CHUNK_STEP_HLSLI

#include "air/renderer/shader/BodyShared.h"
#include "air/renderer/shader/DynamicsStep.hlsli"
#include "air/renderer/shader/ParticleStep.hlsli"

AIR_CONST uint kChunkRounds = 4u;            // of impulses over the corners, a step
AIR_CONST float kChunkStepsPerSecond = 240.0f; // where it meets a surface, at most kMaxDynamicsSubsteps a frame
AIR_CONST float kChunkBounceSpeed = 0.25f;   // m/s: a corner that strikes slower does not bounce
AIR_CONST float kChunkSkin = 0.002f;         // metres: a corner this near a plane touches it
AIR_CONST float kChunkRestSpeed = 0.06f;     // m/s, of its middle and its corners about it: slower, it lies still
AIR_CONST float kChunkRockSpeed = 0.25f;     // rocking in place this slowly counts too, a quarter as much
AIR_CONST float kChunkSleepSeconds = 0.25f;  // of lying still
AIR_CONST float kChunkRolling = 1.0f;        // the share of its spin lost per second where it touches a surface
AIR_CONST float kChunkWaterDrag = 0.8f;      // a box's drag coefficient in water
AIR_CONST float kChunkDriftSpeed = 0.02f;    // m/s: carried by the water, only one slower than this lies still
AIR_CONST float kChunkSteep = 0.8f;          // it falls: the share of its way that is down
AIR_CONST float kChunkLookAhead = 2.2f;      // falling it looks for gaps as far as it gets in two frames
AIR_CONST uint kChunkGapFrames = 5u;         // so long it looks under its sides once one had higher ground
AIR_CONST float kChunkGapDepth = 0.25f;      // of its shortest half side: ground this much lower is another

// A chunk as its step sees it.
struct ChunkBody
{
    float3 halves; // its box's half sides, metres
    float reach;   // its corners' distance from its middle
    float3 turns;  // the inverse of its moments of inertia about its own axes, times its mass
    float inner;   // its shortest half side
    float density; // kg per cubic metre
};

AIR_INLINE ChunkBody MakeChunkBody(BodyShape shape, float scale, float density)
{
    ChunkBody b;
    b.halves = max(shape.halfExtent * scale, float3(1e-3f, 1e-3f, 1e-3f));
    b.reach = length(b.halves);
    b.inner = min(b.halves.x, min(b.halves.y, b.halves.z));
    float3 h2 = b.halves * b.halves;
    b.turns = float3(3.0f, 3.0f, 3.0f) / float3(h2.y + h2.z, h2.x + h2.z, h2.x + h2.y);
    b.density = max(density, 1.0f);
    return b;
}

// Its axes in the world.
struct ChunkAxes
{
    float3 x;
    float3 y;
    float3 z;
};

AIR_INLINE ChunkAxes MakeChunkAxes(float4 q)
{
    ChunkAxes a;
    a.x = QuatRotate(q, float3(1.0f, 0.0f, 0.0f));
    a.y = QuatRotate(q, float3(0.0f, 1.0f, 0.0f));
    a.z = QuatRotate(q, float3(0.0f, 0.0f, 1.0f));
    return a;
}

// A body's scale: its scale at birth by what its size curve says, never nothing.
AIR_INLINE float BodyScale(float birth, float size)
{
    return max(birth * size, kBodyLeastScale);
}

// The spin an angular impulse (over its mass) gives it.
AIR_INLINE float3 ChunkTurn(ChunkBody b, ChunkAxes a, float3 impulse)
{
    return a.x * (dot(a.x, impulse) * b.turns.x) + a.y * (dot(a.y, impulse) * b.turns.y) +
           a.z * (dot(a.z, impulse) * b.turns.z);
}

// Corner i of eight, from its middle.
AIR_INLINE float3 ChunkCorner(ChunkBody b, ChunkAxes a, uint i)
{
    return a.x * ((i & 1u) != 0u ? b.halves.x : -b.halves.x) + a.y * ((i & 2u) != 0u ? b.halves.y : -b.halves.y) +
           a.z * ((i & 4u) != 0u ? b.halves.z : -b.halves.z);
}

// How far it reaches from its middle along the unit vector n.
AIR_INLINE float ChunkExtent(ChunkBody b, ChunkAxes a, float3 n)
{
    return abs(dot(a.x, n)) * b.halves.x + abs(dot(a.y, n)) * b.halves.y + abs(dot(a.z, n)) * b.halves.z;
}

// A chunk that lies on something goes on lying on it as its scale changes from `before` to its present one.
AIR_INLINE void ChunkGrow(AIR_INOUT(BodyState) s, BodyShape shape, float before)
{
    float3 up = float3(0.0f, 1.0f, 0.0f);
    ChunkAxes a = MakeChunkAxes(s.orientation);
    s.position.y += ChunkExtent(MakeChunkBody(shape, s.scale, 1.0f), a, up) -
                    ChunkExtent(MakeChunkBody(shape, before, 1.0f), a, up);
}

// Turns it for dt seconds with nothing acting on it: its angular momentum stays, its energy does not grow (the spin of
// a long box about no axis of its own changes as it turns).
AIR_INLINE void ChunkSpin(AIR_INOUT(BodyState) s, ChunkBody b, float dt)
{
    ChunkAxes before = MakeChunkAxes(s.orientation);
    float3 momentum = before.x * (dot(before.x, s.spin) / b.turns.x) + before.y * (dot(before.y, s.spin) / b.turns.y) +
                      before.z * (dot(before.z, s.spin) / b.turns.z);
    float energy = dot(s.spin, momentum);
    if (energy <= 1e-12f)
    {
        return;
    }
    s.orientation = QuatIntegrate(s.orientation, s.spin, dt);
    s.spin = ChunkTurn(b, MakeChunkAxes(s.orientation), momentum);
    float now = dot(s.spin, momentum);
    s.spin = now > energy ? s.spin * sqrt(energy / now) : s.spin;
}

// A plane it may meet: points p outside have dot(normal, p) >= offset.
struct ChunkPlane
{
    float3 normal;
    float offset;
    bool there;
};

// The planes' impulses on it, over its mass, in a step of `dt` seconds that ends with its present velocity: no corner
// passes the plane by its end, one that strikes it now bounces, and friction holds it up to `friction` times the
// normal ones. Returns the corners that press on the plane.
AIR_INLINE uint ChunkMeet(AIR_INOUT(BodyState) s, ChunkBody b, ChunkAxes a, ChunkPlane plane, float bounce,
                          float friction, float dt, AIR_INOUT(float) struck)
{
    float3 n = plane.normal;
    float wanted[8]; // the speeds away from the plane the corners must have at least
    float pressed[8];
    float above = dot(n, s.position) - plane.offset;
    AIR_UNROLL
    for (uint i = 0u; i < 8u; ++i)
    {
        float3 arm = ChunkCorner(b, a, i);
        float gap = above + dot(n, arm);
        float speed = dot(n, s.velocity + cross(s.spin, arm));
        bool strikes = gap < kChunkSkin && speed < -kChunkBounceSpeed;
        wanted[i] = strikes ? -bounce * speed : -max(gap, 0.0f) / dt;
        pressed[i] = 0.0f;
        struck = strikes ? max(struck, -speed) : struck;
    }
    float3 held = float3(0.0f, 0.0f, 0.0f); // friction's impulse
    for (uint pass = 0u; pass < kChunkRounds; ++pass)
    {
        float normal = 0.0f;
        float3 middle = float3(0.0f, 0.0f, 0.0f);
        AIR_UNROLL
        for (uint i = 0u; i < 8u; ++i)
        {
            float3 arm = ChunkCorner(b, a, i);
            float3 lever = cross(arm, n);
            float3 turn = ChunkTurn(b, a, lever);
            float speed = dot(n, s.velocity) + dot(lever, s.spin);
            float push = max(pressed[i] + (wanted[i] - speed) / (1.0f + dot(lever, turn)), 0.0f);
            float more = push - pressed[i];
            pressed[i] = push;
            s.velocity = s.velocity + n * more;
            s.spin = s.spin + turn * more;
            normal += push;
            middle = middle + arm * push;
        }
        if (normal <= 0.0f)
        {
            continue;
        }
        // Friction where the pressure's middle is, and about the normal as far out as the pressure is spread.
        middle = middle / normal;
        float3 slide = s.velocity + cross(s.spin, middle);
        slide = slide - n * dot(slide, n);
        float slideSpeed = length(slide);
        if (slideSpeed > 1e-6f)
        {
            float3 lever = cross(middle, slide / slideSpeed);
            float3 pull = LimitLength(held - slide / (1.0f + dot(lever, ChunkTurn(b, a, lever))), friction * normal);
            float3 more = pull - held;
            held = pull;
            s.velocity = s.velocity + more;
            s.spin = s.spin + ChunkTurn(b, a, cross(middle, more));
        }
        float spread = 0.0f;
        AIR_UNROLL
        for (uint k = 0u; k < 8u; ++k)
        {
            spread += pressed[k] * length(ChunkCorner(b, a, k) - middle);
        }
        float3 about = ChunkTurn(b, a, n);
        float most = friction * spread; // (the normal impulse times how far out it acts)
        s.spin = s.spin + about * clamp(-dot(s.spin, n) / dot(n, about), -most, most);
    }
    uint pressing = 0u;
    AIR_UNROLL
    for (uint c = 0u; c < 8u; ++c)
    {
        pressing += pressed[c] > 0.0f ? 1u : 0u;
    }
    return pressing;
}

// The time until the first corner strikes one of the planes fast enough to bounce, at most dt; 0 where one touches it.
AIR_INLINE float ChunkUntilStrike(BodyState s, ChunkBody b, ChunkAxes a, ChunkPlane plane, float dt)
{
    float first = dt;
    bool touches = false;
    float above = dot(plane.normal, s.position) - plane.offset;
    AIR_UNROLL
    for (uint i = 0u; i < 8u; ++i)
    {
        float3 arm = ChunkCorner(b, a, i);
        float gap = above + dot(plane.normal, arm);
        float speed = dot(plane.normal, s.velocity + cross(s.spin, arm));
        touches = touches || (gap < kChunkSkin && speed < 0.0f);
        if (gap > 0.0f && speed < -kChunkBounceSpeed)
        {
            first = min(first, gap / -speed);
        }
    }
    return touches ? 0.0f : first;
}

// A step of dt seconds near the planes. Returns the corners pressing on them, `struck` the fastest strike (m/s).
AIR_INLINE uint ChunkSubstep(AIR_INOUT(BodyState) s, ChunkBody b, ParticleEmitterData e, ChunkPlane first,
                             ChunkPlane second, float3 air, float3 push, float dt, AIR_INOUT(float) struck)
{
    float3 unused = float3(0.0f, 0.0f, 0.0f);
    ParticleMove(e, unused, s.velocity, air, push, dt);
    ChunkAxes a = MakeChunkAxes(s.orientation);
    float wait = dt;
    if (first.there)
    {
        wait = min(wait, ChunkUntilStrike(s, b, a, first, dt));
    }
    if (second.there)
    {
        wait = min(wait, ChunkUntilStrike(s, b, a, second, dt));
    }
    if (wait > 0.0f)
    {
        s.position = s.position + s.velocity * wait;
        ChunkSpin(s, b, wait);
        a = MakeChunkAxes(s.orientation);
    }
    float left = dt - wait;
    uint pressing = 0u;
    if (left > 1e-3f * dt)
    {
        // Twice over the two, for one's impulses to answer the other's.
        if (first.there)
        {
            pressing = ChunkMeet(s, b, a, first, e.bounce, e.friction, left, struck);
        }
        if (second.there)
        {
            pressing += ChunkMeet(s, b, a, second, e.bounce, e.friction, left, struck);
            if (first.there)
            {
                ChunkMeet(s, b, a, first, 0.0f, e.friction, left, struck);
            }
        }
        s.spin = s.spin / (1.0f + (pressing > 0u ? kChunkRolling * left : 0.0f));
        s.position = s.position + s.velocity * left;
        ChunkSpin(s, b, left);
        a = MakeChunkAxes(s.orientation);
    }
    // What turning took a corner into a plane by comes out again.
    if (first.there)
    {
        float depth = first.offset - dot(first.normal, s.position) + ChunkExtent(b, a, first.normal);
        s.position = s.position + first.normal * max(depth, 0.0f);
    }
    if (second.there)
    {
        float depth = second.offset - dot(second.normal, s.position) + ChunkExtent(b, a, second.normal);
        s.position = s.position + second.normal * max(depth, 0.0f);
    }
    return pressing;
}

// The plane of the first surface from `from` along the unit vector `direction`, within `reach` metres.
AIR_INLINE ChunkPlane ChunkSurface(float3 from, float3 direction, float reach)
{
    ChunkPlane plane;
    float t = 0.0f;
    float3 n = float3(0.0f, 1.0f, 0.0f);
    plane.there = DynamicsTrace(from, direction, reach, t, n);
    plane.normal = dot(n, direction) > 0.0f ? -n : n;
    plane.offset = dot(plane.normal, from + direction * t);
    return plane;
}

// Where one of its sides ends, level from its middle: pair i of two pairs of opposite ones, across its two flattest axes
// and half a right angle apart, for a crossing of two gaps not to lie under both.
AIR_INLINE float3 ChunkFoot(ChunkBody b, ChunkAxes a, uint i)
{
    float3 x = a.x * b.halves.x;
    float3 y = a.y * b.halves.y;
    float3 z = a.z * b.halves.z;
    float3 steep = float3(abs(a.x.y), abs(a.y.y), abs(a.z.y));
    float3 u = steep.x >= max(steep.y, steep.z) ? y : x;
    float3 v = steep.z > max(steep.x, steep.y) ? y : z;
    float3 foot = i == 0u ? u * 0.95f + v * 0.4f : u * 0.4f + v * 0.95f;
    float size = length(float3(foot.x, 0.0f, foot.z));
    return size > 1e-4f ? float3(foot.x, 0.0f, foot.z) : float3(0.7f * b.inner, 0.0f, 0.0f);
}

// The ground under one side of it, `foot` from its middle, between `high` (how far it reaches down) and `depth` metres
// below that: a point of it and its normal. The ray slants from under its middle to under the side's end, and so meets
// the first bar of a grate wherever that lies; where it meets a flank, a second one from above finds the top.
AIR_INLINE bool ChunkFooting(BodyState s, float3 foot, float high, float depth, AIR_OUT(float3) at, AIR_OUT(float3) up)
{
    float3 down = float3(0.0f, -1.0f, 0.0f);
    float3 from = s.position + down * (0.7f * high);
    float3 way = foot + down * (depth - 0.7f * high);
    float size = length(way);
    float t = 0.0f;
    up = -down;
    bool there = DynamicsTrace(from, way / size, size, t, up);
    up = up.y < 0.0f ? -up : up;
    at = from + way * (t / size);
    if (there && up.y < 0.7f)
    {
        from = float3(at.x, s.position.y, at.z) + foot * (0.003f / length(foot));
        there = DynamicsTrace(from, down, depth, t, up);
        up = up.y < 0.0f ? -up : up;
        there = there && up.y >= 0.7f;
        at = from + down * t;
    }
    return there;
}

// Whether p is higher than the ground under its middle, `ground`, says.
AIR_INLINE bool ChunkHigher(ChunkBody b, ChunkPlane ground, float3 p)
{
    return !ground.there || dot(ground.normal, p) - ground.offset > kChunkGapDepth * b.inner;
}

// What a chunk lies across where its middle's ground is lower: the plane through the ground under two opposite sides of
// it, at most `depth` metres below its middle. Both must have some, at much the same height, as the ends of a board do;
// one whose middle is over an edge still tips off it. `uneven`: a side has higher ground than the middle.
AIR_INLINE ChunkPlane ChunkBridge(BodyState s, ChunkBody b, ChunkAxes a, ChunkPlane ground, float depth,
                                  AIR_OUT(bool) uneven)
{
    ChunkPlane plane;
    plane.normal = float3(0.0f, 1.0f, 0.0f);
    plane.offset = 0.0f;
    plane.there = false;
    uneven = false;
    float high = ChunkExtent(b, a, plane.normal);
    for (uint i = 0u; i < 2u && !plane.there; ++i)
    {
        float3 foot = ChunkFoot(b, a, i);
        float3 p;
        float3 q;
        float3 n0;
        float3 n1;
        bool one = ChunkFooting(s, foot, high, depth, p, n0);
        one = one && ChunkHigher(b, ground, p);
        uneven = uneven || one;
        if (!one)
        {
            continue;
        }
        bool other = ChunkFooting(s, foot * -1.0f, high, depth, q, n1);
        other = other && ChunkHigher(b, ground, q);
        float3 across = p - q;
        if (other && abs(across.y) < length(float3(across.x, 0.0f, across.z)))
        {
            float3 n = n0 + n1;
            n = n - across * (dot(n, across) / dot(across, across));
            float size = length(n);
            if (n.y > 0.5f * size && size > 1e-3f)
            {
                plane.normal = n / size;
                plane.offset = dot(plane.normal, p);
                // (one that has sunk half into the gap is past it)
                float extent = ChunkExtent(b, a, plane.normal);
                plane.there = plane.offset - dot(plane.normal, s.position) + extent < 0.5f * extent;
            }
        }
    }
    return plane;
}

// The sea on it at the end of a frame.
struct ChunkWater
{
    float under; // the share of it that is, 0: it is out of the water
    float lift;  // what the water takes of its weight, m/s^2
    float drag;  // of the square of its speed through the water, per metre; besides 2 `under` of the speed itself
    float3 flow; // the water's motion
};

AIR_INLINE ChunkWater ChunkWaterAt(BodyState s, ChunkBody b, ParticleEmitterData e, float frame)
{
    ChunkWater w;
    w.under = 0.0f;
    w.lift = 0.0f;
    w.drag = 0.0f;
    float surface;
    float3 up;
    if (DynamicsWater(s.position, frame, surface, w.flow, up))
    {
        // Where it will be: a light one is so held at the surface without swinging about it.
        float high = ChunkExtent(b, MakeChunkAxes(s.orientation), float3(0.0f, 1.0f, 0.0f));
        w.under = saturate(0.5f + 0.5f * (surface + w.flow.y * frame - s.position.y - s.velocity.y * frame) / high);
        w.lift = e.gravity * w.under * kWaterDensity / b.density;
        w.drag = 0.25f * kWaterDensity / b.density * kChunkWaterDrag / b.inner * w.under;
    }
    return w;
}

// What the water gives it, or would take of it, at a speed through it: m/s^2.
AIR_INLINE float ChunkWaterDragAt(ChunkWater w, float speed)
{
    return (w.drag * speed + 2.0f * w.under) * speed;
}

// Whether it is the water that holds it up, not what it lies on.
AIR_INLINE bool ChunkCarried(ChunkWater w, ParticleEmitterData e)
{
    return w.under > 0.0f && w.under < 1.0f && w.lift >= 0.9f * e.gravity;
}

// What would move one lying still: the air, a force field or the water against its friction, a collider coming near,
// a surface that rises or sinks under one afloat, its ground gone (looked for now and then: `look`; a ray that did not
// get to the end of its way has not seen it gone). One that sticks where it hit (kParticleStick) stays there, as a
// sprite does.
AIR_INLINE bool ChunkStirred(BodyState s, ChunkBody b, ParticleEmitterData e, WindData wind, float frame, bool look)
{
    if ((e.flags & kParticleStick) != 0u && (s.flags & kBodyContact) != 0u)
    {
        return false;
    }
    for (uint i = 0u; i < kMaxColliders; ++i)
    {
        Collider c = LoadCollider(i);
        if (c.radius > 0.0f)
        {
            float3 d = s.position - ClosestOnSegment(c.a, c.b, s.position);
            float reach = c.radius + b.reach + length(c.velocity) * frame + 0.02f;
            if (dot(d, d) < reach * reach)
            {
                return true;
            }
        }
    }
    float3 air = float3(0.0f, 0.0f, 0.0f);
    float3 push = float3(0.0f, 0.0f, 0.0f);
    if ((e.flags & kParticleForces) != 0u)
    {
        BodyForces(s.position, air, push);
    }
    // (its own eddies and the wind only where they could be enough: three times their mean speed)
    float hold = e.friction * e.gravity;
    float most = 3.0f * (e.wind * wind.speed + e.eddies);
    if (e.gas != kParticleNone || (e.drag + e.dragSquared * most) * most > hold)
    {
        air = air + ParticleAir(e, wind, s.position, BodyFlow(s.position));
    }
    push = push + air * (e.drag + e.dragSquared * length(air));
    ChunkWater water = ChunkWaterAt(s, b, e, 0.0f);
    float slack = 0.0f; // what would not move it faster than one that lies still
    if (water.under > 0.0f)
    {
        push = push + water.flow * (water.drag * length(water.flow) + 2.0f * water.under);
        push.y += water.lift;
        slack = 2.0f * ChunkWaterDragAt(water, kChunkDriftSpeed);
    }
    if ((s.flags & kBodyAfloat) != 0u)
    {
        return length(push - float3(0.0f, e.gravity, 0.0f)) > slack;
    }
    // (along the ground against its friction, which a push upwards lessens; upwards against its weight)
    if (length(float3(push.x, 0.0f, push.z)) + e.friction * push.y > hold + slack || push.y > e.gravity + slack)
    {
        return true;
    }
    if (!look || (e.flags & kParticleCollide) == 0u)
    {
        return false;
    }
    float reach = 1.5f * b.reach + 0.02f;
    float t;
    ChunkPlane ground;
    ground.offset = 0.0f;
    ground.there = DynamicsTrace(s.position, float3(0.0f, -1.0f, 0.0f), reach, t, ground.normal);
    if (ground.there || t < reach)
    {
        return false;
    }
    ChunkAxes a = MakeChunkAxes(s.orientation);
    // (as deep as one that is awake looks from there)
    float depth = ChunkExtent(b, a, float3(0.0f, 1.0f, 0.0f)) + kChunkSkin + kChunkGapDepth * b.inner +
                  0.5f * e.gravity * frame * frame;
    bool uneven = false;
    return !ChunkBridge(s, b, a, ground, depth, uneven).there;
}

// The colliders' push, never down into what it lies on nor through a wall.
AIR_INLINE void ChunkColliders(AIR_INOUT(BodyState) s, ChunkBody b, bool touching)
{
    float3 from = s.position;
    BodyColliders(s, b.inner, b.reach, 0.5f, 0.0f);
    s.position.y = touching ? max(s.position.y, from.y) : s.position.y;
    float3 way = s.position - from;
    float distance = length(way);
    float t;
    float3 n;
    if (distance > 1e-5f && DynamicsTrace(from, way / distance, distance + b.inner, t, n))
    {
        s.position = from + way * (max(t - b.inner, 0.0f) / distance);
    }
}

// A chunk's frame of `frame` seconds that ends at the age `age`. `struck`: how fast a corner hit a surface in it (0:
// none did), against the normal `against`. `turn`: counts the frames, from another one for others: in every 32nd one that
// sleeps looks for its ground, and one that falls looks under another side in every one.
AIR_INLINE void ChunkFrameStep(AIR_INOUT(BodyState) s, ChunkBody b, ParticleEmitterData e, WindData wind, float age,
                               float frame, float bottom, uint turn, AIR_OUT(float) struck, AIR_OUT(float3) against)
{
    struck = 0.0f;
    against = float3(0.0f, 1.0f, 0.0f);
    if ((s.flags & kBodyLost) != 0u || frame <= 0.0f)
    {
        return;
    }
    if ((s.flags & kBodyAsleep) != 0u)
    {
        if (!ChunkStirred(s, b, e, wind, frame, (turn & 31u) == 0u))
        {
            return;
        }
        s.flags &= ~kBodyAsleep;
        s.still = 0.0f;
    }

    // What acts on it, held over the frame as on a sprite.
    float3 air = ParticleAir(e, wind, s.position, BodyFlow(s.position));
    float3 push = ParticleWeight(e, age - 0.5f * frame);
    if ((e.flags & kParticleForces) != 0u)
    {
        BodyForces(s.position, air, push);
    }
    if ((e.flags & kParticleBodies) != 0u)
    {
        for (uint i = 0u; i < kMaxColliders; ++i)
        {
            air = air + ColliderAir(LoadCollider(i), s.position); // (nothing of one that is not there)
        }
    }
    ChunkWater water = ChunkWaterAt(s, b, e, frame);
    if (water.under > 0.0f)
    {
        // Its drag towards the water's motion is solved for the end of the frame.
        push.y += water.lift;
        float3 through = s.velocity - water.flow;
        s.velocity = water.flow + through / (1.0f + (water.drag * length(through) + 2.0f * water.under) * frame);
        s.spin = s.spin / (1.0f + 3.0f * water.under * frame);
    }
    s.spin = s.spin / (1.0f + (e.drag + e.dragSquared * b.reach * length(s.spin)) * frame);

    float3 from = s.position;
    float3 ahead = s.position;
    float3 velocity = s.velocity;
    ParticleMove(e, ahead, velocity, air, push, frame);
    ChunkPlane first;
    first.normal = float3(0.0f, 1.0f, 0.0f);
    first.offset = 0.0f;
    first.there = false;
    ChunkPlane second = first;
    if ((e.flags & kParticleCollide) != 0u)
    {
        float3 way = ahead - from;
        float distance = length(way);
        float3 direction = distance > 1e-6f ? way / distance : float3(0.0f, -1.0f, 0.0f);
        float3 down = float3(0.0f, -1.0f, 0.0f);
        float near = distance + b.reach + kChunkSkin; // of what it may meet in this frame
        bool contact = (s.flags & kBodyContact) != 0u;
        bool falls = !contact && direction.y < -kChunkSteep;
        float further = falls ? kChunkLookAhead : 1.0f;
        // (falling it finds the ground with the first alone, however it slants; straight down there is one to find)
        first = ChunkSurface(from, direction,
                             falls ? further * distance - b.reach / direction.y + kChunkSkin : near);
        if (direction.y < -0.99999f)
        {
            second = first;
        }
        else if (!falls || (first.there && first.normal.y < 0.5f))
        {
            second = ChunkSurface(from, down, max(from.y - ahead.y, 0.0f) + b.reach + kChunkSkin);
        }
        // What its middle lies on, or would. Across a gap in that two opposite sides may hold it up.
        ChunkPlane ground = second;
        if (!second.there && first.normal.y >= 0.5f)
        {
            ground = first;
        }
        ChunkAxes a = MakeChunkAxes(s.orientation);
        float high = ChunkExtent(b, a, down);
        float slack = kChunkSkin + kChunkGapDepth * b.inner;
        float drop = max(from.y - ahead.y, 0.0f);
        uint seen = (s.flags & kBodyUnevenMask) / kBodyUneven;
        bool look = !contact && seen > 0u;
        bool uneven = false;
        if (contact)
        {
            look = !(ground.there && dot(ground.normal, from) - ground.offset <
                                         ChunkExtent(b, a, ground.normal) + slack);
        }
        else if (falls)
        {
            float3 at;
            float3 up;
            float3 foot = ChunkFoot(b, a, turn & 1u) * ((turn & 2u) != 0u ? -1.0f : 1.0f);
            uneven = ChunkFooting(s, foot, high, high + slack + further * drop, at, up) && ChunkHigher(b, ground, at);
        }
        else if (first.there)
        {
            // (thrown: its way meets a rim that is not under its middle)
            float t = (first.offset - dot(first.normal, from)) / min(dot(first.normal, direction), -1e-3f);
            uneven = first.normal.y < 0.5f || ChunkHigher(b, second, from + direction * t);
        }
        if (look || uneven)
        {
            bool side = false;
            ChunkPlane bridge = ChunkBridge(s, b, a, ground, high + slack + drop, side);
            uneven = uneven || side || contact;
            if (bridge.there && first.there && first.normal.y >= 0.5f)
            {
                first = bridge;
            }
            else if (bridge.there)
            {
                second = bridge;
            }
        }
        seen = uneven ? kChunkGapFrames : max(seen, 1u) - 1u;
        s.flags = (s.flags & ~kBodyUnevenMask) | (seen * kBodyUneven);
        // What is further than this frame goes is not met in it, and the same surface found twice counts once.
        first.there = first.there && dot(first.normal, from) - first.offset <= near;
        second.there = second.there && dot(second.normal, from) - second.offset <= near &&
                       !(first.there && dot(first.normal, second.normal) > 0.9999f &&
                         abs(first.offset - second.offset) < 0.5f * kChunkSkin);
    }

    uint pressing = 0u;
    bool touched = false;
    if (!first.there && !second.there)
    {
        s.position = ahead;
        s.velocity = velocity;
        ChunkSpin(s, b, frame);
    }
    else
    {
        uint steps = uint(clamp(ceil(frame * kChunkStepsPerSecond - 1e-3f), 1.0f, float(kMaxDynamicsSubsteps)));
        for (uint k = 0u; k < steps; ++k)
        {
            float before = struck;
            pressing = ChunkSubstep(s, b, e, first, second, air, push, frame / float(steps), struck);
            touched = touched || pressing > 0u;
            if (struck > before)
            {
                // (of the plane it is nearer to)
                float a = first.there ? dot(first.normal, s.position) - first.offset : 1e30f;
                float c = second.there ? dot(second.normal, s.position) - second.offset : 1e30f;
                against = a <= c ? first.normal : second.normal;
            }
        }
        // Turned back by one plane it may have gone through something else since.
        float3 way = s.position - from;
        float distance = length(way);
        float t;
        float3 n;
        if (distance > 1e-5f && DynamicsTrace(from, way / distance, distance, t, n))
        {
            n = dot(n, way) > 0.0f ? -n : n;
            s.position = from + way * (max(t - 0.5f * b.inner, 0.0f) / distance);
            s.velocity = s.velocity - n * min(dot(s.velocity, n), 0.0f);
        }
    }
    s.spin = LimitLength(s.spin, kMaxBodySpin);
    ChunkColliders(s, b, touched);

    // Slow, on a side or in a corner, it lies still, and after a while sleeps; one left rocking (across the edge of two
    // triangles, on a tip it cannot leave) does so later, and one the water carries where that hardly moves.
    float turning = length(s.spin) * b.reach;
    float speed = sqrt(dot(s.velocity, s.velocity) + turning * turning);
    s.flags = touched ? (s.flags | kBodyContact) : (s.flags & ~kBodyContact);
    bool afloat = ChunkCarried(water, e);
    s.flags = afloat ? (s.flags | kBodyAfloat) : (s.flags & ~kBodyAfloat);
    if (afloat ? speed < kChunkDriftSpeed : touched && speed < kChunkRockSpeed)
    {
        s.still += !afloat && speed < kChunkRestSpeed && pressing >= 3u ? frame : 0.25f * frame;
    }
    else
    {
        s.still = 0.0f;
    }
    if (s.still >= kChunkSleepSeconds || (touched && (e.flags & kParticleStick) != 0u))
    {
        s.flags |= kBodyAsleep;
        s.velocity = float3(0.0f, 0.0f, 0.0f);
        s.spin = float3(0.0f, 0.0f, 0.0f);
    }
    if (s.position.y < bottom)
    {
        s.flags |= kBodyLost | kBodyAsleep;
    }
}

// How a chunk is turned and spins at its birth: about axes of its own, by angles and at speeds (radians) between the
// two of its emitter.
AIR_INLINE void ChunkBirth(AIR_INOUT(BodyState) s, uint seed, float2 rotation, float2 spin)
{
    float3 axes[2];
    AIR_UNROLL
    for (uint i = 0u; i < 2u; ++i)
    {
        float y = 2.0f * ParticleRandom(seed, kParticleRandomLook + 3u * i) - 1.0f;
        float around = kParticleTau * ParticleRandom(seed, kParticleRandomLook + 3u * i + 1u);
        float r = sqrt(max(1.0f - y * y, 0.0f));
        axes[i] = float3(r * cos(around), y, r * sin(around));
    }
    float halfTurn = 0.5f * lerp(rotation.x, rotation.y, ParticleRandom(seed, kParticleRandomLook + 2u));
    s.orientation = QuatMul(float4(axes[0] * sin(halfTurn), cos(halfTurn)), s.orientation);
    s.spin = axes[1] * lerp(spin.x, spin.y, ParticleRandom(seed, kParticleRandomLook + 5u));
}

#endif
