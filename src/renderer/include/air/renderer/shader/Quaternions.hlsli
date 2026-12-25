// Rotations as unit quaternions (x, y, z, w). Shared by C++ and HLSL (the including code chooses the namespace).
#ifndef AIR_RENDERER_QUATERNIONS_HLSLI
#define AIR_RENDERER_QUATERNIONS_HLSLI

#include "air/renderer/shader/HlslCompat.h"

AIR_INLINE float3 QuatRotate(float4 q, float3 v)
{
    float3 u = float3(q.x, q.y, q.z);
    float3 t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}

AIR_INLINE float4 QuatMul(float4 a, float4 b)
{
    return float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

// q turned by the angular velocity w (world space) for dt seconds.
AIR_INLINE float4 QuatIntegrate(float4 q, float3 w, float dt)
{
    float4 r = q + QuatMul(float4(w.x, w.y, w.z, 0.0f), q) * (0.5f * dt);
    return r * rsqrt(max(dot(r, r), 1e-20f));
}

#endif
