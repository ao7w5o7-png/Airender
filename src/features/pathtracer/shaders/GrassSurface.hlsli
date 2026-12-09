// A grass blade's hit as the integrator's Surface (Integrator.hlsli LoadSurface, with AIR_PT_GRASS): the blade's
// triangle made again from its ids (GrassBlade.hlsli), two-sided, coloured along the blade, letting the sun through
// (Surface::translucency). The including shader's `g` has the frame's FrameData (frameData, frameSlot).
#ifndef AIR_PT_GRASS_SURFACE_HLSLI
#define AIR_PT_GRASS_SURFACE_HLSLI

#include "GrassBlade.hlsli"

GrassData LoadGrassData()
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    return frames[g.frameSlot].grass;
}

Surface LoadGrassSurface(HitInfo hit, float3 rayDirection)
{
    GrassData d = LoadGrassData();
    float3 p[3];
    float3 n[3];
    float2 uv[3];
    GrassBlade blade;
    GrassTriangle(d, hit.instance, hit.primitive, false, p, n, uv, blade);
    float b1 = hit.barycentrics.x;
    float b2 = hit.barycentrics.y;
    float b0 = 1.0f - b1 - b2;

    Surface s = (Surface)0;
    s.position = p[0] * b0 + p[1] * b1 + p[2] * b2;
    float2 at = uv[0] * b0 + uv[1] * b1 + uv[2] * b2;
    // The blade's face where the hit lies along its curve, smooth over its triangles, is the geometric normal too
    // (rays never meet blades, so no ray leaves one into its own triangles): with the triangles' planes, the sun's
    // side flipped from one triangle to the next where a blade arches, lighting one from the front and the next from
    // behind. Seen from behind, the face turns; the shading normal leans out towards the nearer edge on either side.
    float t = saturate(at.y);
    float3 along = 2.0f * (1.0f - t) * (blade.control - blade.root) + 2.0f * t * (blade.tip - blade.control);
    float3 ng = cross(blade.side, along);
    ng = dot(ng, ng) > 1e-20f ? normalize(ng) : float3(0.0f, 1.0f, 0.0f);
    ng = dot(ng, rayDirection) > 0.0f ? -ng : ng;
    float3 ns = normalize(ng + blade.side * (0.3f * (2.0f * saturate(at.x) - 1.0f)));
    s.geometricNormal = ng;
    s.shadingNormal = ns;
    s.emission = float3(0.0f, 0.0f, 0.0f);
    s.lightIndex = kInvalidIndex;
    s.material.baseColor = GrassBladeColor(blade, at);
    s.material.roughness = blade.roughness;
    s.material.metallic = 0.0f;
    s.material.coat = kCoatNone;
    s.translucency = d.translucency;
    return s;
}

// Where a hit point of a blade was the frame before (motion vectors).
float3 GrassPreviousPosition(uint instance, uint primitive, float2 barycentrics)
{
    GrassData d = LoadGrassData();
    float3 p[3];
    float3 n[3];
    float2 uv[3];
    GrassBlade blade;
    GrassTriangle(d, instance, primitive, true, p, n, uv, blade);
    return p[0] * (1.0f - barycentrics.x - barycentrics.y) + p[1] * barycentrics.x + p[2] * barycentrics.y;
}

#endif
