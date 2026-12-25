// The step of a leaf (BodyShared.h, docs/architecture.md §8.28, §8.44): a thin rigid plate in the air, on the ground and
// on the water. Shared by C++ and HLSL (the tests step it on the CPU); besides what DynamicsStep.hlsli asks for, the
// including code defines before this file:
//   void BodyForces(float3 p, inout float3 air, inout float3 push)
//       what the scene's force fields add at p to the air's motion and to an acceleration
//   float4 BodyFlow(float3 p)
//       the flow of the gas that carries it at p, and how much of it is there (ParticleAir)
//
// The air acts on a leaf as on a thin plate (quasi-steady): a normal force growing with the angle of attack, acting at
// a centre of pressure a quarter chord upstream of the middle at grazing incidence and at the middle face-on (which
// turns a falling leaf broadside and makes it flutter and glide from side to side), skin friction along it, the form
// drag of its curl, the rotational drag of its spin and the eddies' flutter. Near the ground the air speeding over its
// raised rim lifts it and turns it over. On the ground it rests on its middle and four points of its rim, settles flat
// on whichever side is down, and slides against Coulomb friction: it stirs once the air's drag beats friction, which
// takes a stronger wind for a flat leaf than for a curled one. A leaf lying still sleeps (no step, no ray) until the
// air, a collider or returning water could move it again.
//
// A leaf that comes down on the sea floats (its buoyancy and the surface's tension hold it up): it lies flat on the
// waves, the water carries it along (the viscous drag under it) and the wind pushes it at a few percent of its speed;
// it never sleeps there, and strands where the ground under it rises out of the water.
#ifndef AIR_RENDERER_LEAF_STEP_HLSLI
#define AIR_RENDERER_LEAF_STEP_HLSLI

#include "air/renderer/shader/BodyShared.h"
#include "air/renderer/shader/DynamicsStep.hlsli"

AIR_CONST float kLeafNormalDrag = 1.2f;  // a flat plate's normal force coefficient, face-on
AIR_CONST float kLeafLift = 0.25f;       // more lift at a slant (x sin 2 alpha), with the normal force's ~1.1 in all
AIR_CONST float kLeafSkinDrag = 0.08f;   // along it
AIR_CONST float kLeafFormDrag = 0.3f;    // a deeply curled leaf's, every way
AIR_CONST float kLeafSpinDrag = 0.6f;    // of its spin
AIR_CONST float kLeafFlutter = 0.05f;    // the eddies' torque, relative to the dynamic pressure x area x half-length
AIR_CONST float kLeafGroundLift = 0.3f;  // the lift of a curled rim near the ground
AIR_CONST float kLeafGroundFlip = 0.12f; // and the torque turning it over
AIR_CONST float kLeafFriction = 0.6f;
AIR_CONST float kLeafRestitution = 0.05f;
AIR_CONST float kLeafSleepSeconds = 0.5f;
AIR_CONST float kLeafSettleSpeed = 0.5f; // m/s: where nothing stirs it, a leaf touching the ground slower lies still
AIR_CONST float kLeafVoidSeconds = 3.0f; // in the air this long over no ground within kLeafVoidDepth: lost
AIR_CONST float kLeafVoidDepth = 30.0f;
AIR_CONST float kLeafWaterDrag = 4.0f;    // per second: how fast a floating leaf takes the water's motion

// A leaf as its step sees it: its shape at its scale, its mass and moments of inertia, and what of it varies from leaf
// to leaf.
struct LeafBody
{
    float halfLength;
    float halfWidth;
    float curl;
    float area;
    float mass;
    float3 inertia; // about its own x, y (its normal) and z
    float extent;   // bounds its points' distance from its middle
    float cupped;   // 0: flat .. 1: deeply curled
    float layer;    // how far above the ground it rests: leaves rest at slightly different heights, as in a pile,
                    // rather than cutting through each other
    float friction; // its own Coulomb coefficient against the ground
    float chance;   // 0 .. 1, its own
};

AIR_INLINE LeafBody MakeLeafBody(LeafShape shape, float scale, float density, uint index)
{
    LeafBody b;
    b.halfLength = max(shape.halfLength * scale, 1e-3f);
    b.halfWidth = max(shape.halfWidth * scale, 1e-3f);
    b.curl = shape.curl * scale;
    b.area = max(shape.area * scale * scale, 1e-6f);
    b.mass = b.area * density;
    float l2 = b.halfLength * b.halfLength;
    float w2 = b.halfWidth * b.halfWidth;
    b.inertia = float3(w2, l2 + w2, l2) * (b.mass / 3.0f);
    b.extent = max(b.halfLength, b.halfWidth) + abs(b.curl);
    b.cupped = saturate(abs(b.curl) / b.halfLength * 3.0f);
    b.chance = DynamicsRandom(index * 747796405u + 2891336453u);
    b.layer = 0.0015f + 0.006f * DynamicsRandom(index * 1664525u + 1013904223u);
    b.friction = kLeafFriction * (0.75f + 0.5f * b.chance);
    return b;
}

// The square of the air speed that stirs a leaf lying on the ground: where the drag along it beats friction.
AIR_INLINE float LeafStirSpeed2(LeafBody b)
{
    float drag = 0.5f * kAirDensity * (kLeafSkinDrag + kLeafFormDrag * b.cupped);
    return b.friction * kGravity * (b.mass / b.area) / drag;
}

// A smooth random vector of spread about 1 that changes a few times a second: the eddies around a leaf.
AIR_INLINE float3 LeafFlutter(float chance, float time)
{
    float a = time * (5.0f + 4.0f * chance) + chance * 40.0f;
    return float3(sin(a * 1.13f) + 0.5f * sin(a * 2.71f + 1.0f), sin(a * 0.87f + 2.0f) + 0.5f * sin(a * 3.31f),
                  sin(a * 1.61f + 4.0f) + 0.5f * sin(a * 3.07f + 3.0f)) *
           0.8f;
}

struct LeafLoad
{
    float3 force;
    float3 torque;
};

// The air's force and torque on a leaf at orientation q moving at `velocity` in air moving at `air`; `up` the
// ground's normal and `height` how far above it the leaf's middle lies. (The drag of its spin is the step's: implicit.)
AIR_INLINE LeafLoad LeafAir(LeafBody b, float4 q, float3 velocity, float3 air, float3 flutter, float3 up, float height)
{
    LeafLoad load;
    float3 ex = QuatRotate(q, float3(1.0f, 0.0f, 0.0f));
    float3 n = QuatRotate(q, float3(0.0f, 1.0f, 0.0f));
    float3 ez = QuatRotate(q, float3(0.0f, 0.0f, 1.0f));
    float3 vr = air - velocity;
    float speed = length(vr);
    float pressure = 0.5f * kAirDensity * b.area; // x a speed squared: a force
    float vn = dot(vr, n);
    float3 vt = vr - n * vn;
    float3 normalForce = n * (pressure * kLeafNormalDrag * speed * vn);
    // The lift of a slanted plate beyond its normal force's (across the flow, the way the flow pushes it): what makes a
    // falling leaf glide from side to side.
    float3 lift = speed > 1e-4f ? (n * speed - vr * (vn / speed)) * (2.0f * pressure * kLeafLift * vn)
                                : float3(0.0f, 0.0f, 0.0f);
    load.force = normalForce + lift + vt * (pressure * kLeafSkinDrag * speed) +
                 vr * (pressure * kLeafFormDrag * b.cupped * speed);
    load.torque = flutter * (pressure * speed * speed * b.halfLength * kLeafFlutter);
    float vtLength = length(vt);
    if (vtLength > 1e-4f)
    {
        float3 upstream = vt * (-1.0f / vtLength);
        float along = dot(upstream, ex) * b.halfLength;
        float across = dot(upstream, ez) * b.halfWidth;
        float halfChord = sqrt(along * along + across * across);
        float face = abs(vn) / max(speed, 1e-4f);
        load.torque = load.torque + cross(upstream * (0.5f * halfChord * (1.0f - face)), normalForce);
    }
    // Near the ground the air over its raised rim lifts it and turns it over, the rim upstream rising.
    float nearGround = saturate(1.0f - height / (2.0f * b.extent + 0.02f));
    if (nearGround > 0.0f)
    {
        float3 flow = vr - up * dot(vr, up);
        float flowSpeed = length(flow);
        float rim = (0.25f + 0.75f * b.cupped) * nearGround;
        load.force = load.force + up * (pressure * kLeafGroundLift * rim * flowSpeed * flowSpeed);
        load.torque = load.torque + cross(up, flow) * (pressure * kLeafGroundFlip * rim * flowSpeed * b.halfLength);
    }
    return load;
}

// The deepest of a leaf's middle and four rim points below the plane through `ground` with normal `up` (metres, its
// rest layer included; negative: above it), and the arm from the middle to that point.
AIR_INLINE float LeafDepth(LeafBody b, float3 position, float4 q, float3 ground, float3 up, AIR_OUT(float3) arm)
{
    float deepest = -1e9f;
    arm = float3(0.0f, 0.0f, 0.0f);
    AIR_UNROLL
    for (uint i = 0u; i < 5u; ++i)
    {
        float3 local = float3(0.0f, 0.0f, 0.0f);
        if (i == 1u)
        {
            local = float3(b.halfLength, b.curl, 0.0f);
        }
        else if (i == 2u)
        {
            local = float3(-b.halfLength, b.curl, 0.0f);
        }
        else if (i == 3u)
        {
            local = float3(0.0f, b.curl, b.halfWidth);
        }
        else if (i == 4u)
        {
            local = float3(0.0f, b.curl, -b.halfWidth);
        }
        float3 r = QuatRotate(q, local);
        float depth = dot(ground - (position + r), up) + b.layer;
        if (depth > deepest)
        {
            deepest = depth;
            arm = r;
        }
    }
    return deepest;
}

// The ground under a leaf: a ray down from `above` metres over its middle (low enough to pass under what overhangs
// it, a ball's underside or a bench, high enough to find ground it sank into). Returns whether there is ground within
// `below` metres under its middle; `ground` a point of it, `up` its normal (facing up), `height` the middle's height
// above it.
AIR_INLINE bool LeafGround(float3 position, float above, float below, AIR_OUT(float3) ground, AIR_OUT(float3) up,
                           AIR_OUT(float) height)
{
    float t = 0.0f;
    float3 n = float3(0.0f, 1.0f, 0.0f);
    bool hit = DynamicsTrace(position + float3(0.0f, above, 0.0f), float3(0.0f, -1.0f, 0.0f), above + below, t, n);
    up = n.y < 0.0f ? -n : n;
    ground = position + float3(0.0f, above - t, 0.0f);
    height = hit ? t - above : below;
    if (!hit)
    {
        up = float3(0.0f, 1.0f, 0.0f);
    }
    return hit;
}

// What a leaf near the ground rests on: the ground under its middle (`hit`, `ground`, `up`, `height` as LeafGround
// found them) or, where that lies lower, the ground under two points of its outline on either side of its middle
// (along either of its axes, level) when both find it at much the same height: it bridges a gap narrower than itself
// (the joints of paving, a grate's openings) that a ray from its middle fell through. Ground on one side only is a
// ledge, which it tips off.
AIR_INLINE bool LeafSupport(BodyState s, LeafBody b, float above, float below, bool hit, AIR_INOUT(float3) ground,
                            AIR_INOUT(float3) up, AIR_INOUT(float) height)
{
    float3 ex = QuatRotate(s.orientation, float3(1.0f, 0.0f, 0.0f));
    float3 ez = QuatRotate(s.orientation, float3(0.0f, 0.0f, 1.0f));
    ex.y = 0.0f;
    ez.y = 0.0f;
    float lx = length(ex);
    float lz = length(ez);
    ex = lx > 1e-3f ? ex * (0.7f * b.halfLength / lx) : float3(0.7f * b.halfLength, 0.0f, 0.0f);
    ez = lz > 1e-3f ? ez * (0.7f * b.halfWidth / lz) : float3(0.0f, 0.0f, 0.7f * b.halfWidth);
    AIR_UNROLL
    for (uint i = 0u; i < 2u; ++i)
    {
        float3 offset = i == 0u ? ex : ez;
        float3 ga;
        float3 gb;
        float3 ua;
        float3 ub;
        float ha;
        float hb;
        if (LeafGround(s.position + offset, above, below, ga, ua, ha) &&
            LeafGround(s.position - offset, above, below, gb, ub, hb) && abs(ga.y - gb.y) < length(offset))
        {
            float3 g = (ga + gb) * 0.5f;
            if (!hit || g.y > ground.y + 0.002f)
            {
                hit = true;
                ground = g;
                up = normalize(ua + ub);
            }
        }
    }
    height = hit ? s.position.y - ground.y : below;
    return hit;
}

// A substep of a leaf afloat on the sea, whose surface at it lies at `surface` (moving at `flow`, its normal `up`): it
// takes the water's motion at kLeafWaterDrag a second and drifts at kWindDrift of the wind, lies on the surface, and
// turns flat on the waves as on the ground (critically damped), its spin about the normal slowed.
AIR_INLINE void LeafFloat(AIR_INOUT(BodyState) s, LeafBody b, WindData wind, float3 breeze, float back, float dt,
                          float surface, float3 flow, float3 up)
{
    float3 air = DynamicsAir(wind, s.position, b.layer + 0.01f, back) + breeze;
    float3 target = flow + float3(air.x, 0.0f, air.z) * kWindDrift;
    float k = kLeafWaterDrag * dt / (1.0f + kLeafWaterDrag * dt);
    s.velocity = float3(s.velocity.x + (target.x - s.velocity.x) * k, flow.y,
                        s.velocity.z + (target.z - s.velocity.z) * k);
    s.position = s.position + s.velocity * dt;
    s.position.y = surface + flow.y * dt + 0.5f * b.layer;
    float3 ex = QuatRotate(s.orientation, float3(1.0f, 0.0f, 0.0f));
    float3 n = QuatRotate(s.orientation, float3(0.0f, 1.0f, 0.0f));
    float3 ez = QuatRotate(s.orientation, float3(0.0f, 0.0f, 1.0f));
    float3 w = float3(dot(s.spin, ex), dot(s.spin, n), dot(s.spin, ez));
    float3 away = dot(n, up) >= 0.0f ? n : -n;
    float3 axis = cross(away, up);
    float pull = b.mass * kGravity * 0.5f;
    float3 omega2 = float3(pull * b.halfWidth, 0.0f, pull * b.halfLength) / b.inertia;
    w.x = (w.x + omega2.x * dot(axis, ex) * dt) / (1.0f + 2.0f * sqrt(omega2.x) * dt);
    w.z = (w.z + omega2.z * dot(axis, ez) * dt) / (1.0f + 2.0f * sqrt(omega2.z) * dt);
    w.y = w.y / (1.0f + 4.0f * dt);
    s.spin = LimitLength(ex * w.x + n * w.y + ez * w.z, kMaxBodySpin);
    s.orientation = QuatIntegrate(s.orientation, s.spin, dt);
}

// One substep of a leaf: `back` seconds before the frame's end, for `dt` seconds; `near`: it ended the last one
// on the ground; `breeze` and `push`: what the force fields add to the air and to its acceleration. Returns whether it
// ended this one on the ground; afloat (kBodyAfloat) it is not.
AIR_INLINE bool LeafSubstep(AIR_INOUT(BodyState) s, LeafBody b, WindData wind, float3 breeze, float3 push, float time,
                            float back, float dt, bool near)
{
    float3 ground;
    float3 up;
    float height;
    // A sleeping leaf shares the first sample of the step. If it stays dry, skip the ground rays.
    float surface;
    float3 flow;
    float3 waterUp;
    bool wet = DynamicsWater(s.position, back, surface, flow, waterUp) && s.position.y <= surface + b.layer + 0.002f;
    if ((s.flags & kBodyAsleep) != 0u)
    {
        if (!wet)
            return near;
        s.flags &= ~kBodyAsleep;
        s.still = 0.0f;
    }
    float above = 0.3f * b.extent + 0.01f;
    bool hasGround = LeafGround(s.position, above, 0.6f, ground, up, height);
    if (near || !hasGround || height < 2.0f * b.extent)
    {
        hasGround = LeafSupport(s, b, above, 0.6f, hasGround, ground, up, height);
    }
    // On or under the sea where the ground lies below it: afloat.
    if (wet && (!hasGround || ground.y < surface - 0.25f * b.layer))
    {
        LeafFloat(s, b, wind, breeze, back, dt, surface, flow, waterUp);
        BodyColliders(s, 0.25f * b.extent, b.extent, b.chance, back - dt);
        s.flags |= kBodyAfloat;
        return false;
    }
    s.flags &= ~kBodyAfloat;
    float3 arm;
    bool touching = hasGround && LeafDepth(b, s.position, s.orientation, ground, up, arm) > -0.002f;

    float3 air = DynamicsAir(wind, s.position, max(height, 0.0f), back) + breeze;
    LeafLoad load = LeafAir(b, s.orientation, s.velocity, air, LeafFlutter(b.chance, time), up, height);
    s.velocity =
        LimitLength(s.velocity + (load.force / b.mass + float3(0.0f, -kGravity, 0.0f) + push) * dt, kMaxBodySpeed);

    // Its spin about its own axes: Euler's equations explicitly, then the drag of the spin and, on the ground,
    // settling flat on whichever side is down (gravity's torque about the rim it leans on, critically damped)
    // implicitly, which stays stable for the narrowest leaves.
    float3 ex = QuatRotate(s.orientation, float3(1.0f, 0.0f, 0.0f));
    float3 n = QuatRotate(s.orientation, float3(0.0f, 1.0f, 0.0f));
    float3 ez = QuatRotate(s.orientation, float3(0.0f, 0.0f, 1.0f));
    float3 w = float3(dot(s.spin, ex), dot(s.spin, n), dot(s.spin, ez));
    float3 tau = float3(dot(load.torque, ex), dot(load.torque, n), dot(load.torque, ez));
    w = w + (tau - cross(w, b.inertia * w)) / b.inertia * dt;
    float hl3 = b.halfLength * b.halfLength * b.halfLength;
    float hw3 = b.halfWidth * b.halfWidth * b.halfWidth;
    float3 lever3 = float3(hw3, 0.3f * (hl3 + hw3), hl3);
    float3 rate = lever3 * abs(w) * (0.5f * kAirDensity * kLeafSpinDrag * b.area) / b.inertia;
    w = w / (1.0f + rate * dt);
    if (touching)
    {
        float3 away = dot(n, up) >= 0.0f ? n : -n;
        float3 axis = cross(away, up); // turns `away` towards `up`; its length the sine of the tilt
        float pull = b.mass * kGravity * 0.5f;
        float3 omega2 = float3(pull * b.halfWidth, 0.0f, pull * b.halfLength) / b.inertia;
        float3 target = float3(dot(axis, ex), 0.0f, dot(axis, ez));
        w.x = (w.x + omega2.x * target.x * dt) / (1.0f + 2.0f * sqrt(omega2.x) * dt);
        w.z = (w.z + omega2.z * target.z * dt) / (1.0f + 2.0f * sqrt(omega2.z) * dt);
    }
    s.spin = LimitLength(ex * w.x + n * w.y + ez * w.z, kMaxBodySpin);

    float3 from = s.position;
    s.position = s.position + s.velocity * dt;
    s.orientation = QuatIntegrate(s.orientation, s.spin, dt);

    // The scene along the way: walls, steps, the ground when it falls fast. It stops short of a surface by less than
    // the height it rests at (its layer), which the ground's contact below then takes it to. A surface facing up that
    // lies above the ground found under its middle is the ground: one the probe passed through a gap of (between the
    // leaves of a pile, a grate's bars), where it would hover, falling at it frame after frame, never at rest.
    float3 move = s.position - from;
    float moved = length(move);
    if (moved > 1e-5f)
    {
        float3 direction = move / moved;
        float skin = 0.0005f + 0.25f * b.layer;
        float t = 0.0f;
        float3 wall = float3(0.0f, 1.0f, 0.0f);
        if (DynamicsTrace(from, direction, moved + skin, t, wall))
        {
            wall = dot(wall, direction) > 0.0f ? -wall : wall;
            s.position = from + direction * max(t - skin, 0.0f);
            float vn = dot(s.velocity, wall);
            if (vn < 0.0f)
            {
                s.velocity = s.velocity - wall * (vn * (1.0f + kLeafRestitution));
            }
            float3 hit = from + direction * t;
            if (wall.y > 0.5f && (!hasGround || hit.y > ground.y + 0.002f))
            {
                hasGround = true;
                ground = hit;
                up = wall;
            }
        }
    }

    // The ground: out of it, without falling further, sliding against friction, its spin about the normal slowing.
    bool contact = false;
    if (hasGround)
    {
        float depth = LeafDepth(b, s.position, s.orientation, ground, up, arm);
        if (depth > 0.0f)
        {
            contact = true;
            s.position = s.position + up * depth;
            float vn = dot(s.velocity, up);
            if (vn < 0.0f)
            {
                s.velocity = s.velocity - up * (vn * (1.0f + kLeafRestitution));
            }
            float3 slide = s.velocity - up * dot(s.velocity, up);
            float slideSpeed = length(slide);
            float slow = b.friction * kGravity * max(up.y, 0.0f) * dt;
            s.velocity = s.velocity - (slideSpeed > slow ? slide * (slow / slideSpeed) : slide);
            float wn = dot(s.spin, up);
            s.spin = s.spin - up * (wn * min(1.0f, 10.0f * dt));
        }
    }

    // The colliders: pushed off their surfaces and dragged along, tumbling.
    BodyColliders(s, 0.25f * b.extent, b.extent, b.chance, back - dt);
    return contact;
}

// Whether the air at a leaf lying on the ground or a collider coming near it within the frame could move it.
AIR_INLINE bool LeafStirred(BodyState s, LeafBody b, WindData wind, float3 breeze, float3 push, float frame)
{
    // The air at it, near the ground (where it lies), as the step would feel it.
    float3 air = DynamicsAir(wind, s.position, b.layer + 0.01f, 0.0f) + breeze;
    bool stirred = dot(air, air) > 0.8f * LeafStirSpeed2(b) ||
                   length(float3(push.x, 0.0f, push.z)) + b.friction * push.y > 0.8f * b.friction * kGravity;
    for (uint i = 0u; i < kMaxColliders; ++i)
    {
        Collider c = LoadCollider(i);
        if (c.radius > 0.0f)
        {
            float3 centre = ClosestOnSegment(c.a, c.b, s.position);
            float3 d = s.position - centre;
            float reach = c.radius + b.extent + length(c.velocity) * frame + 0.05f;
            stirred = stirred || dot(d, d) < reach * reach;
        }
    }
    return stirred;
}

// A leaf's frame: asleep, whether air, water or a collider wakes it; awake, `substeps` steps of `dt`, then whether it lies
// still long enough to sleep, or has fallen into the void. `frameTime` the time at the frame's end (for the flutter).
AIR_INLINE void LeafFrameStep(AIR_INOUT(BodyState) s, LeafBody b, WindData wind, uint substeps, float dt,
                              float frameTime, float bottom)
{
    if ((s.flags & kBodyLost) != 0u || dt <= 0.0f || substeps == 0u)
    {
        return;
    }
    float frame = dt * float(substeps);
    float3 breeze = float3(0.0f, 0.0f, 0.0f);
    float3 push = float3(0.0f, 0.0f, 0.0f);
    BodyForces(s.position, breeze, push);
    float4 flow = BodyFlow(s.position); // where there is gas, it flows in the wind's place
    wind.mean = wind.mean * (1.0f - flow.w);
    wind.speed *= 1.0f - flow.w;
    breeze = breeze + float3(flow.x, flow.y, flow.z) * flow.w;
    bool stirred = LeafStirred(s, b, wind, breeze, push, frame);
    if (stirred && (s.flags & kBodyAsleep) != 0u)
    {
        s.flags &= ~kBodyAsleep;
        s.still = 0.0f;
    }
    bool contact = (s.flags & kBodyContact) != 0u;
    bool touched = false;
    float3 start = s.position;
    for (uint k = 0u; k < substeps; ++k)
    {
        float back = frame - dt * float(k + 1u);
        contact = LeafSubstep(s, b, wind, breeze, push, frameTime - back, back + dt, dt, contact);
        if ((s.flags & kBodyAsleep) != 0u)
            return;
        touched = touched || contact || (s.flags & kBodyAfloat) != 0u;
    }
    bool afloat = (s.flags & kBodyAfloat) != 0u;
    s.flags = contact ? (s.flags | kBodyContact) : (s.flags & ~kBodyContact);
    // Lying still: on the ground, slow and hardly spinning; or, where nothing stirs it, touching the ground slower than
    // kLeafSettleSpeed or not moving at all, whatever its velocity; and there a jolt or a hop up to twice as fast
    // neither counts nor ends it. What moves it then is a slope it slides down (soon faster than that) or its own
    // contacts: on a grate's bars a leaf bridged an opening in one step and fell into it in the next, hopping for ever
    // in still air, and two wedged in a drain's bars jolted about the same place.
    float3 moved = s.position - start;
    float speed2 = dot(s.velocity, s.velocity);
    float settle2 = kLeafSettleSpeed * kLeafSettleSpeed;
    bool resting = !afloat && ((contact && speed2 < 0.04f * 0.04f && dot(s.spin, s.spin) < 0.8f * 0.8f) ||
                               (!stirred && ((touched && speed2 < settle2) || dot(moved, moved) < 1e-6f)));
    bool jolting = !afloat && !stirred && s.still > 0.0f && speed2 < 4.0f * settle2 &&
                   dot(moved, moved) < 4.0f * settle2 * frame * frame;
    // `still` counts the seconds it has lain still, and those it has been in the air below zero.
    if (resting)
    {
        s.still = max(s.still, 0.0f) + frame;
    }
    else if (!jolting)
    {
        s.still = touched ? 0.0f : min(s.still, 0.0f) - frame;
    }
    if (s.still >= kLeafSleepSeconds)
    {
        s.flags |= kBodyAsleep | kBodyContact;
        s.velocity = float3(0.0f, 0.0f, 0.0f);
        s.spin = float3(0.0f, 0.0f, 0.0f);
    }
    // In the air for kLeafVoidSeconds and no ground within kLeafVoidDepth below: it fell through a gap or off the
    // scene's edge into what the scene leaves empty (under Zorah's courtyard, 1.7 km to its bounds' bottom). Checked
    // again every second.
    if (s.still <= -kLeafVoidSeconds)
    {
        float t = 0.0f;
        float3 n = float3(0.0f, 1.0f, 0.0f);
        if (!DynamicsTrace(s.position, float3(0.0f, -1.0f, 0.0f), kLeafVoidDepth, t, n))
        {
            s.flags |= kBodyLost | kBodyAsleep;
        }
        s.still = 1.0f - kLeafVoidSeconds;
    }
    if (s.position.y < bottom)
    {
        s.flags |= kBodyLost | kBodyAsleep;
    }
}

// The rotation that turns unit vector a onto unit vector b (the shortest), as a quaternion.
AIR_INLINE float4 QuatBetween(float3 a, float3 b)
{
    float3 axis = cross(a, b);
    float w = 1.0f + dot(a, b);
    if (w < 1e-6f) // opposite: half a turn about any axis across a
    {
        axis = abs(a.x) > 0.9f ? cross(a, float3(0.0f, 1.0f, 0.0f)) : cross(a, float3(1.0f, 0.0f, 0.0f));
        w = 0.0f;
    }
    float4 q = float4(axis.x, axis.y, axis.z, w);
    return q * rsqrt(max(dot(q, q), 1e-20f));
}

// A dropped leaf (kBodyPlace) put on the first surface below it (LeafSupport), lying flat on it on the side it was:
// asleep where its friction holds it, else awake to slide off; lost without one within its reach (`still` until then:
// a leaf scattered past an edge, which a ray from it would find on a valley floor 80 m down). Over the sea it is put on
// the water, afloat (awake).
AIR_INLINE void LeafPlace(AIR_INOUT(BodyState) s, LeafBody b)
{
    float reach = s.still > 0.0f ? s.still : 200.0f;
    s.flags &= ~kBodyPlace;
    s.velocity = float3(0.0f, 0.0f, 0.0f);
    s.spin = float3(0.0f, 0.0f, 0.0f);
    // A ray from its middle alone passes through a joint it bridges, down to whatever lies below (a valley 80 m down).
    float3 ground;
    float3 up;
    float height;
    bool supported =
        LeafSupport(s, b, 0.0f, reach, LeafGround(s.position, 0.0f, reach, ground, up, height), ground, up, height);
    float surface = 0.0f;
    float3 flow = float3(0.0f, 0.0f, 0.0f);
    float3 waterUp = float3(0.0f, 1.0f, 0.0f);
    if (DynamicsWater(s.position, 0.0f, surface, flow, waterUp) && surface < s.position.y &&
        (!supported || ground.y < surface))
    {
        float3 normal = QuatRotate(s.orientation, float3(0.0f, 1.0f, 0.0f));
        float3 away = dot(normal, waterUp) >= 0.0f ? normal : -normal;
        s.orientation = QuatMul(QuatBetween(away, waterUp), s.orientation);
        s.position.y = surface + 0.5f * b.layer;
        s.velocity = flow;
        s.flags = (s.flags | kBodyAfloat) & ~(kBodyContact | kBodyAsleep);
        s.still = 0.0f;
        return;
    }
    if (!supported)
    {
        s.flags |= kBodyLost | kBodyAsleep;
        return;
    }
    float3 normal = QuatRotate(s.orientation, float3(0.0f, 1.0f, 0.0f));
    float3 away = dot(normal, up) >= 0.0f ? normal : -normal;
    s.orientation = QuatMul(QuatBetween(away, up), s.orientation);
    s.position = ground;
    float3 arm;
    s.position = s.position + up * max(LeafDepth(b, s.position, s.orientation, ground, up, arm), 0.0f);
    s.flags |= kBodyContact;
    // Where its friction holds it, it lies still; on a steeper surface it stays awake and slides off.
    if (sqrt(max(1.0f - up.y * up.y, 0.0f)) <= b.friction * up.y)
    {
        s.flags |= kBodyAsleep;
        s.still = kLeafSleepSeconds;
    }
    else
    {
        s.still = 0.0f;
    }
}

// A sleeping leaf the ground has come up through (a clustered mesh's level of detail changed under it) lifted back
// onto it. Leaves above the ground stay: they lie on others. Returns whether it moved.
AIR_INLINE bool LeafReseat(AIR_INOUT(BodyState) s, LeafBody b)
{
    float3 ground;
    float3 up;
    float height;
    float above = 0.6f * b.extent + 0.03f;
    if (!LeafSupport(s, b, above, 0.05f, LeafGround(s.position, above, 0.05f, ground, up, height), ground, up, height))
    {
        return false;
    }
    float3 arm;
    float depth = LeafDepth(b, s.position, s.orientation, ground, up, arm);
    if (depth < 0.003f || depth > 0.1f)
    {
        return false;
    }
    s.position = s.position + up * depth;
    return true;
}

#endif
