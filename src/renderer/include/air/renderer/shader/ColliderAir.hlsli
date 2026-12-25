// The air around the dynamics' bodies (Collider, DynamicsShared.h; docs/architecture.md §8.28): what leaves, particles
// and gas feel of a foot or a ball going by. Shared by C++ and HLSL (the including code chooses the namespace).
#ifndef AIR_RENDERER_COLLIDER_AIR_HLSLI
#define AIR_RENDERER_COLLIDER_AIR_HLSLI

#include "air/renderer/shader/DynamicsShared.h"

AIR_INLINE float3 ClosestOnSegment(float3 a, float3 b, float3 p)
{
    float3 ab = b - a;
    float length2 = dot(ab, ab);
    float t = length2 > 1e-12f ? saturate(dot(p - a, ab) / length2) : 0.0f;
    return a + ab * t;
}

// A collider where it was `back` seconds before the end of the frame (it moves at its velocity through the frame's
// substeps, rather than jumping a frame's way at once through the leaves).
AIR_INLINE Collider ColliderAt(Collider c, float back)
{
    Collider r = c;
    r.a = c.a - c.velocity * back;
    r.b = c.b - c.velocity * back;
    return r;
}

// The air a collider pushes aside at p (m/s): about the capsule's nearest point, the flow around a sphere moving
// through still air (a dipole: ahead of and behind it the air moves its way, beside it the other way, falling off with
// the cube of the distance), and the wake it drags along behind it.
AIR_INLINE float3 ColliderAir(Collider c, float3 p)
{
    if (c.radius <= 0.0f)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 centre = ClosestOnSegment(c.a, c.b, p);
    float3 d = p - centre;
    float distance = length(d);
    float3 n = distance > 1e-5f ? d / distance : float3(0.0f, 1.0f, 0.0f);
    float k = c.radius / max(distance, c.radius);
    float3 flow = (n * (3.0f * dot(c.velocity, n)) - c.velocity) * (0.5f * k * k * k);
    float speed = length(c.velocity);
    if (speed > 1e-3f)
    {
        float3 heading = c.velocity / speed;
        float behind = -dot(d, heading);
        if (behind > 0.0f)
        {
            float3 aside = d + heading * behind;
            float spread = dot(aside, aside) / (2.25f * c.radius * c.radius);
            flow = flow + c.velocity * (0.35f * exp(-spread - behind / (6.0f * c.radius)));
        }
    }
    return flow;
}

#endif
