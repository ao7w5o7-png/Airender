// The steps of what moves in a scene (DynamicsShared.h, docs/architecture.md §8.28): balls rolling and bouncing, and
// the walker's feet, with what the particles that are bodies share with them (LeafStep.hlsli, ChunkStep.hlsli). Shared by
// C++ and HLSL (the tests step it on the CPU); the including code defines, before including this file:
//   bool DynamicsTrace(float3 origin, float3 direction, float tMax, out float t, out float3 normal)
//       the first surface of the scene's static instances along the ray within tMax: its distance and its unit
//       normal (either side); without one, how far the way is known to be free
//   Collider LoadCollider(uint index)  the frame's colliders, kMaxColliders of them (radius 0: none)
//   bool DynamicsWater(float3 p, float back, out float surface, out float3 flow, out float3 normal)
//       the sea over p `back` seconds before the frame's end: its surface's height and unit normal, the velocity
//       in the water at p (m/s, at the surface above it); false where there is no sea
//
// A ball floats as deep as its weight needs (the buoyancy of its part under the surface), the water's drag on that part
// taking it along. The leaves' step is LeafStep.hlsli.
#ifndef AIR_RENDERER_DYNAMICS_STEP_HLSLI
#define AIR_RENDERER_DYNAMICS_STEP_HLSLI

#include "air/renderer/shader/ColliderAir.hlsli"
#include "air/renderer/shader/BodyShared.h"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/Quaternions.hlsli"
#include "air/renderer/shader/WindField.hlsli"

AIR_CONST float kAirDensity = 1.2f; // kg per cubic metre
AIR_CONST float kGravity = 9.81f;
AIR_CONST float kBallFriction = 0.5f;
AIR_CONST float kBallRestitution = 0.55f;
AIR_CONST float kBallRolling = 0.35f; // rolling resistance: speed lost per second, relative
AIR_CONST float kBallSleepSeconds = 1.0f;
AIR_CONST float kMaxBodySpeed = 30.0f; // m/s
AIR_CONST float kMaxBodySpin = 80.0f;  // radians per second
AIR_CONST float kWalkerReach = 2.5f;   // the camera at most this far above the ground has feet under it
AIR_CONST float kWalkerStride = 1.4f;  // metres per cycle: each foot steps 0.7 m ahead of the other
AIR_CONST float kWalkerFootRadius = 0.045f;
AIR_CONST float kWalkerFootLift = 0.08f;
AIR_CONST float kWalkerFeetApart = 0.11f; // either side of the hips
AIR_CONST float kWaterDensity = 1025.0f;  // sea water, kg per cubic metre
AIR_CONST float kWindDrift = 0.03f;       // a floating body drifts at this share of the wind's speed
AIR_CONST float kBallWaterDrag = 0.5f;    // a sphere's drag coefficient in water

AIR_INLINE uint DynamicsHash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

AIR_INLINE float DynamicsRandom(uint x)
{
    return float(DynamicsHash(x) >> 8u) * (1.0f / 16777216.0f);
}

AIR_INLINE float3 LimitLength(float3 v, float limit)
{
    float l2 = dot(v, v);
    return l2 > limit * limit ? v * (limit * rsqrt(l2)) : v;
}

// The air at p: the wind and what every collider pushes aside, as they stand `back` seconds before the frame's end.
AIR_INLINE float3 DynamicsAir(WindData wind, float3 p, float height, float back)
{
    float3 air = WindVelocity(wind, p, height);
    for (uint i = 0u; i < kMaxColliders; ++i)
    {
        Collider c = LoadCollider(i);
        if (c.radius > 0.0f)
        {
            air = air + ColliderAir(ColliderAt(c, back), p);
        }
    }
    return air;
}

// The colliders' push on a body that comes nearer to them than `margin`: off their surfaces and dragged along, tumbling
// (`extent`: its size, `chance`: 0 .. 1, its own), as they stand `back` seconds before the frame's end.
AIR_INLINE void BodyColliders(AIR_INOUT(BodyState) s, float margin, float extent, float chance, float back)
{
    for (uint i = 0u; i < kMaxColliders; ++i)
    {
        Collider c = LoadCollider(i);
        if (c.radius <= 0.0f)
        {
            continue;
        }
        c = ColliderAt(c, back);
        float3 centre = ClosestOnSegment(c.a, c.b, s.position);
        float3 d = s.position - centre;
        float distance = length(d);
        float reach = c.radius + margin;
        if (distance < reach)
        {
            float3 outward = distance > 1e-5f ? d / distance : float3(0.0f, 1.0f, 0.0f);
            s.position = centre + outward * reach;
            float3 relative = s.velocity - c.velocity;
            float vn = dot(relative, outward);
            if (vn < 0.0f)
            {
                relative = relative - outward * (1.3f * vn);
                relative = relative - (relative - outward * dot(relative, outward)) * 0.3f;
                s.velocity = LimitLength(c.velocity + relative, kMaxBodySpeed);
                float3 push = cross(outward, c.velocity - relative);
                s.spin = LimitLength(s.spin + push * ((1.0f + 2.0f * chance) / extent), kMaxBodySpin);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Balls
// ---------------------------------------------------------------------------------------------------------------

// A sphere cuts a cap perpendicular to the local wave. Limit the tangent plane's reach to two radii where
// the crest folds and its nearly horizontal normal would otherwise wet a ball far above the surface.
AIR_INLINE float BallWaterCap(BallState s, float back, AIR_OUT(float3) flow)
{
    float surface;
    float3 waterUp;
    if (!DynamicsWater(s.position, back, surface, flow, waterUp))
        return 0.0f;
    return clamp(s.radius + (surface - s.position.y) * max(waterUp.y, 0.5f), 0.0f, 2.0f * s.radius);
}

// One substep of a ball of mass m, `back` seconds before the frame's end: gravity and the air's drag, on the sea the
// buoyancy of its part under the surface and the water's drag on it (implicit: a light ball takes the water's motion
// at once), its motion, then the scene around it (probed along the axes and its motion), bouncing, sliding and rolling.
AIR_INLINE void BallSubstep(AIR_INOUT(BallState) s, float mass, WindData wind, float back, float dt)
{
    float3 flow;
    float h = BallWaterCap(s, back, flow);
    if ((s.flags & kBodyAsleep) != 0u)
    {
        if (h <= 0.0f)
            return;
        s.flags &= ~kBodyAsleep;
        s.still = 0.0f;
    }
    float r = s.radius;
    float3 air = WindVelocity(wind, s.position, r);
    float3 relative = air - s.velocity;
    float3 drag = relative * (0.5f * kAirDensity * 0.47f * 3.14159265f * r * r * length(relative));
    s.velocity = LimitLength(s.velocity + (drag / mass + float3(0.0f, -kGravity, 0.0f)) * dt, kMaxBodySpeed);
    s.flags &= ~kBodyAfloat;
    if (h > 0.0f)
    {
        float volume = 3.14159265f * h * h * (3.0f * r - h) / 3.0f;
        float wet = 3.14159265f * (h < r ? h * (2.0f * r - h) : r * r); // its wetted cross-section
        s.velocity.y += kWaterDensity * kGravity * volume / mass * dt;
        float3 inWater = s.velocity - flow - float3(air.x, 0.0f, air.z) * kWindDrift;
        float c = 0.5f * kWaterDensity * kBallWaterDrag * wet / mass;
        s.velocity = s.velocity - inWater + inWater / (1.0f + c * length(inWater) * dt);
        s.spin = s.spin / (1.0f + 3.0f * dt * h / r);
        s.flags |= kBodyAfloat;
    }
    float3 from = s.position;
    s.position = s.position + s.velocity * dt;
    s.orientation = QuatIntegrate(s.orientation, s.spin, dt);

    // Moving fast it could pass through a thin wall: along its motion first.
    float3 move = s.position - from;
    float moved = length(move);
    if (moved > 1e-5f)
    {
        float3 direction = move / moved;
        float t = 0.0f;
        float3 n = float3(0.0f, 1.0f, 0.0f);
        if (DynamicsTrace(from, direction, moved + r, t, n) && t < moved + r)
        {
            s.position = from + direction * max(t - r, 0.0f);
        }
    }
    bool contact = false;
    AIR_UNROLL
    for (uint i = 0u; i < 6u; ++i)
    {
        float3 direction = float3(i == 0u ? 1.0f : (i == 1u ? -1.0f : 0.0f), i == 2u ? 1.0f : (i == 3u ? -1.0f : 0.0f),
                                  i == 4u ? 1.0f : (i == 5u ? -1.0f : 0.0f));
        float t = 0.0f;
        float3 n = float3(0.0f, 1.0f, 0.0f);
        if (!DynamicsTrace(s.position, direction, r, t, n))
        {
            continue;
        }
        n = dot(n, direction) > 0.0f ? -n : n;
        float depth = r - t * dot(-direction, n); // how far the sphere passes the surface's plane
        if (depth <= 0.0f)
        {
            continue;
        }
        contact = true;
        s.position = s.position + n * depth;
        float vn = dot(s.velocity, n);
        float impulse = 0.0f; // of the normal reaction, per mass
        if (vn < 0.0f)
        {
            float bounce = vn < -0.5f ? kBallRestitution : 0.0f; // slow contacts settle instead of jittering
            impulse = -vn * (1.0f + bounce);
            s.velocity = s.velocity + n * impulse;
        }
        // Slip at the contact point; the impulse that stops it is 2/7 of it per mass for a solid sphere, up to
        // friction's bound.
        float3 arm = n * (-r);
        float3 slip = s.velocity + cross(s.spin, arm);
        slip = slip - n * dot(slip, n);
        float slipSpeed = length(slip);
        if (slipSpeed > 1e-5f)
        {
            float limit = kBallFriction * (impulse + kGravity * max(n.y, 0.0f) * dt);
            float3 j = slip * (-min(2.0f / 7.0f, limit / slipSpeed));
            s.velocity = s.velocity + j;
            s.spin = s.spin + cross(arm, j) * (2.5f / (r * r));
        }
    }
    if (contact)
    {
        float keep = max(0.0f, 1.0f - kBallRolling * dt);
        s.velocity = s.velocity * keep;
        s.spin = s.spin * keep;
    }
    s.flags = contact ? (s.flags | kBodyContact) : (s.flags & ~kBodyContact);
}

AIR_INLINE void BallFrameStep(AIR_INOUT(BallState) s, float mass, WindData wind, uint substeps, float dt, float bottom)
{
    if (s.radius <= 0.0f || (s.flags & kBodyLost) != 0u || dt <= 0.0f || substeps == 0u)
    {
        return;
    }
    for (uint k = 0u; k < substeps; ++k)
    {
        BallSubstep(s, mass, wind, dt * float(substeps - 1u - k), dt);
        if ((s.flags & kBodyAsleep) != 0u)
            return;
    }
    bool resting = (s.flags & (kBodyContact | kBodyAfloat)) == kBodyContact &&
                   dot(s.velocity, s.velocity) < 0.03f * 0.03f;
    s.still = resting ? s.still + dt * float(substeps) : 0.0f;
    if (s.still >= kBallSleepSeconds)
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

// ---------------------------------------------------------------------------------------------------------------
// The walker
// ---------------------------------------------------------------------------------------------------------------

// The walker's frame of `frame` seconds: its hips follow the camera over the ground below it (within kWalkerReach);
// its feet step in turn, each planted while the other swings ahead at twice the walking speed, lifted on the way.
// Writes the feet's colliders (radius 0: no walker), which move through the frame at their velocities.
AIR_INLINE void WalkerFrameStep(AIR_INOUT(WalkerState) w, float3 camera, float frame, bool on, AIR_OUT(Collider) left,
                                AIR_OUT(Collider) right)
{
    left.a = float3(0.0f, 0.0f, 0.0f);
    left.b = left.a;
    left.radius = 0.0f;
    left.velocity = left.a;
    left.pad0 = 0.0f;
    left.pad1 = 0.0f;
    right = left;
    float t = 0.0f;
    float3 n = float3(0.0f, 1.0f, 0.0f);
    if (!on || frame <= 0.0f || !DynamicsTrace(camera, float3(0.0f, -1.0f, 0.0f), kWalkerReach, t, n))
    {
        w.valid = 0.0f;
        return;
    }
    float3 hip = camera - float3(0.0f, t, 0.0f);
    float3 move = hip - w.hip;
    move.y = 0.0f;
    float walked = length(move);
    if (w.valid < 0.5f || walked > 2.0f) // a new walker, or the camera jumped
    {
        w.valid = 1.0f;
        w.feet[0].w = 0.0f;
        w.feet[1].w = 0.0f;
        walked = 0.0f;
        if (dot(w.heading, w.heading) < 0.5f)
        {
            w.heading = float3(1.0f, 0.0f, 0.0f);
        }
    }
    if (walked > 1e-4f)
    {
        float3 heading = w.heading + (move / walked - w.heading) * min(1.0f, walked * 8.0f);
        heading.y = 0.0f;
        w.heading = dot(heading, heading) > 1e-6f ? normalize(heading) : w.heading;
    }
    w.phase = frac(w.phase + walked / kWalkerStride);
    w.hip = hip;
    float3 side = normalize(cross(float3(0.0f, 1.0f, 0.0f), w.heading));
    AIR_UNROLL
    for (uint i = 0u; i < 2u; ++i)
    {
        float s = frac(w.phase + 0.5f * float(i));
        float quarter = 0.25f * kWalkerStride;
        float along = s < 0.5f ? quarter * (1.0f - 4.0f * s) : quarter * (4.0f * s - 3.0f);
        float lift = s < 0.5f ? 0.0f : kWalkerFootLift * sin(6.2831853f * (s - 0.5f));
        float3 middle = hip + w.heading * along + side * (i == 0u ? kWalkerFeetApart : -kWalkerFeetApart) +
                        float3(0.0f, kWalkerFootRadius + lift, 0.0f);
        Collider foot;
        foot.a = middle - w.heading * 0.09f;
        foot.b = middle + w.heading * 0.07f;
        foot.radius = kWalkerFootRadius;
        float4 before = w.feet[i];
        foot.velocity = before.w > 0.5f ? (middle - float3(before.x, before.y, before.z)) / frame
                                        : float3(0.0f, 0.0f, 0.0f);
        foot.velocity = LimitLength(foot.velocity, 6.0f);
        foot.pad0 = 0.0f;
        foot.pad1 = 0.0f;
        w.feet[i] = float4(middle, 1.0f);
        if (i == 0u)
        {
            left = foot;
        }
        else
        {
            right = foot;
        }
    }
}

#endif
