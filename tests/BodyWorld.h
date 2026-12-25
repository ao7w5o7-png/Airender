// The world the bodies' steps (shader/DynamicsStep.hlsli, LeafStep.hlsli, ChunkStep.hlsli) are stepped in on the CPU,
// by the tests of the dynamics and of the particles that are bodies: analytic shapes to trace, colliders, a sea and
// force fields.
#pragma once

#include "air/renderer/Dynamics.h"
#include "air/renderer/Wind.h"
#include "air/renderer/shader/BodyShared.h"

#include <array>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

namespace dynamics_cpu
{

using namespace air;
using namespace air::hlsl;
using namespace air::gpu;

// What the steps trace: rectangles (a centre, two half axes), spheres and boxes turned about +y, each opaque from both
// sides, and the frame's colliders.
struct World
{
    struct Rect
    {
        float3 centre, u, v; // u, v: half axes (perpendicular)
    };
    struct Box
    {
        float3 centre, half;
        float yaw = 0.0f;
    };
    std::vector<Rect> rects;
    std::vector<float4> spheres; // centre, radius
    std::vector<Box> boxes;
    std::array<Collider, kMaxColliders> colliders{};
    // The sea (DynamicsWater): its surface's height, velocity and normal at a point `back` seconds before the frame's
    // end; none by default.
    std::function<bool(float3 p, float back, float& surface, float3& flow, float3& normal)> water;
    // The force fields (BodyForces): what they add at a point to the air's motion and to an acceleration.
    std::function<void(float3 p, float3& air, float3& push)> forces;
    // The gas that carries them (BodyFlow): its flow at a point and how much of it is there.
    std::function<float4(float3 p)> flow;
    // How far a ray gets before it runs out of instances to pass (SceneTrace): beyond, it knows of nothing.
    float sight = 1e30f;
    u32 rays = 0; // traced so far
};

inline World* gWorld = nullptr;

inline bool DynamicsTrace(float3 origin, float3 direction, float tMax, float& t, float3& normal)
{
    bool hit = false;
    ++gWorld->rays;
    t = std::min(tMax, gWorld->sight);
    normal = float3(0.0f, 1.0f, 0.0f);
    for (const World::Rect& r : gWorld->rects)
    {
        const float3 n = normalize(cross(r.u, r.v));
        const float denominator = dot(n, direction);
        if (std::abs(denominator) < 1e-9f)
        {
            continue;
        }
        const float at = dot(r.centre - origin, n) / denominator;
        if (at < 0.0f || at >= t)
        {
            continue;
        }
        const float3 p = origin + direction * at - r.centre;
        if (std::abs(dot(p, r.u)) <= dot(r.u, r.u) && std::abs(dot(p, r.v)) <= dot(r.v, r.v))
        {
            hit = true;
            t = at;
            normal = n;
        }
    }
    for (const float4& s : gWorld->spheres)
    {
        const float3 c(s.x, s.y, s.z);
        const float3 oc = origin - c;
        const float b = dot(oc, direction);
        const float k = dot(oc, oc) - s.w * s.w;
        const float disc = b * b - k;
        if (disc < 0.0f)
        {
            continue;
        }
        const float root = std::sqrt(disc);
        float at = -b - root;
        if (at < 0.0f)
        {
            at = -b + root; // from inside
        }
        if (at < 0.0f || at >= t)
        {
            continue;
        }
        hit = true;
        t = at;
        normal = normalize(origin + direction * at - c);
    }
    for (const World::Box& box : gWorld->boxes)
    {
        // Into the box's frame: turned back about +y.
        const float c = std::cos(box.yaw);
        const float s = std::sin(box.yaw);
        auto toBox = [&](float3 v) { return float3(c * v.x - s * v.z, v.y, s * v.x + c * v.z); };
        auto toWorld = [&](float3 v) { return float3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z); };
        const float3 o = toBox(origin - box.centre);
        const float3 d = toBox(direction);
        float nearT = -1e30f;
        float farT = 1e30f;
        int nearAxis = 0;
        int farAxis = 0;
        bool miss = false;
        for (int axis = 0; axis < 3; ++axis)
        {
            const float oa = axis == 0 ? o.x : axis == 1 ? o.y : o.z;
            const float da = axis == 0 ? d.x : axis == 1 ? d.y : d.z;
            const float ha = axis == 0 ? box.half.x : axis == 1 ? box.half.y : box.half.z;
            if (std::abs(da) < 1e-12f)
            {
                miss = miss || std::abs(oa) > ha;
                continue;
            }
            float t0 = (-ha - oa) / da;
            float t1 = (ha - oa) / da;
            if (t0 > t1)
            {
                std::swap(t0, t1);
            }
            if (t0 > nearT)
            {
                nearT = t0;
                nearAxis = axis;
            }
            if (t1 < farT)
            {
                farT = t1;
                farAxis = axis;
            }
        }
        if (miss || nearT > farT)
        {
            continue;
        }
        const float at = nearT >= 0.0f ? nearT : farT;
        const int axis = nearT >= 0.0f ? nearAxis : farAxis;
        if (at < 0.0f || at >= t)
        {
            continue;
        }
        hit = true;
        t = at;
        normal = toWorld(axis == 0   ? float3(1.0f, 0.0f, 0.0f)
                         : axis == 1 ? float3(0.0f, 1.0f, 0.0f)
                                     : float3(0.0f, 0.0f, 1.0f));
    }
    return hit;
}

inline Collider LoadCollider(uint index)
{
    return gWorld->colliders[index];
}

inline bool DynamicsWater(float3 p, float back, float& surface, float3& flow, float3& normal)
{
    surface = 0.0f;
    flow = float3(0.0f);
    normal = float3(0.0f, 1.0f, 0.0f);
    return gWorld->water && gWorld->water(p, back, surface, flow, normal);
}

inline void BodyForces(float3 p, float3& air, float3& push)
{
    if (gWorld->forces)
    {
        gWorld->forces(p, air, push);
    }
}

inline float4 BodyFlow(float3 p)
{
    return gWorld->flow ? gWorld->flow(p) : float4{};
}

#include "air/renderer/shader/ChunkStep.hlsli"
#include "air/renderer/shader/LeafStep.hlsli"

} // namespace dynamics_cpu
