#include "air/renderer/shader/PaneOptics.hlsli"

PaneOptics ThinPane(Surface s, float3 direction)
{
    return PaneCoefficients(-s.waterIor, abs(dot(direction, s.geometricNormal)), s.material.baseColor);
}

// Walk the straight segment to a sampled emitter. A fifth sheet blocks the shadow ray.
float3 PaneShadow(float3 origin, float3 direction, float distance, IntegratorParams params)
{
    float3 pass = float3(1.0f, 1.0f, 1.0f);
    for (uint count = 0u; count <= 4u; ++count)
    {
        HitInfo hit = TraceClosestMasked(origin, direction, distance, 0xFFu);
        if (!hit.hit)
        {
            return pass;
        }
        Surface s = LoadSurface(hit, direction, params, kSurfaceCoarse);
        if (s.waterIor >= 0.0f || count == 4u)
        {
            break;
        }
        pass *= ThinPane(s, direction).transmission * s.paneShare;
        float3 next = OffsetRayOrigin(s.position, -s.geometricNormal);
        distance -= dot(next - origin, direction);
        if (distance <= 0.0f)
        {
            return pass;
        }
        origin = next;
    }
    return float3(0.0f, 0.0f, 0.0f);
}
