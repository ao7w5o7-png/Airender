// Full-coverage, single-material sheet instances have an exclusive mask. Keep cutouts, decals,
// columns and moving opaque geometry in the normal visibility path. Query sheets in depth order.
#include "air/renderer/shader/PaneOptics.hlsli"

struct PaneStack
{
    float3 transmission;
    float3 reflection;
    float3 normal;
    float roughness;
    float distance;
    uint instance;
    uint primitive;
    float2 barycentrics;
};

PaneStack TracePanes(float3 origin, float3 direction, float distance, uint flags)
{
    PaneStack panes = (PaneStack)0;
    panes.transmission = 1.0f;
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = distance;
    [loop]
    for (uint i = 0u; i < 4u && ray.TMin < distance; ++i)
    {
        AIR_RAYQUERY(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
        query.TraceRayInline(scene, RAY_FLAG_NONE, kInstanceMaskPane, ray);
        while (query.Proceed())
        {
        }
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        {
            break;
        }
        uint id = query.CommittedInstanceID();
        InstanceData inst = LoadInstance(id);
        Vertex a, b, c;
        uint material;
        uint primitive = ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex());
        LoadTriangle(inst, primitive, a, b, c, material);
        MaterialData m = LoadMaterial(material);
        float3 ng = cross(b.position - a.position, c.position - a.position);
        float3 n = normalize(TransformRow3(inst.normalToWorld0, inst.normalToWorld1, inst.normalToWorld2, ng, 0.0f));
        float2 uv = query.CommittedTriangleBarycentrics();
        float3 tint = m.baseColor;
        if (m.textureSet != kInvalidIndex)
        {
            float2 st = float2(a.u, a.v) * (1.0f - uv.x - uv.y) + float2(b.u, b.v) * uv.x + float2(c.u, c.v) * uv.y;
            TextureSetData set = LoadTextureSet(gTextureSets, m.textureSet);
            tint *= MaterialTextureSample(set.color, st * m.uvScale).rgb;
        }
        if ((flags & kFlagFurnace) != 0u)
        {
            tint = 1.0f;
        }
        PaneOptics layer = PaneCoefficients(-m.waterIor, abs(dot(n, direction)), tint);
        panes.transmission *= layer.transmission;
        float t = query.CommittedRayT();
        if (i == 0u)
        {
            // A curved windscreen reflects with its interpolated normal. Attenuation uses the face
            // normal just as on the accumulated path.
            panes.primitive = primitive;
            panes.barycentrics = uv;
            float3 ns = a.normal * (1.0f - uv.x - uv.y) + b.normal * uv.x + c.normal * uv.y;
            ns = TransformRow3(inst.normalToWorld0, inst.normalToWorld1, inst.normalToWorld2, ns, 0.0f);
            ns = dot(ns, ns) > 1e-12f ? normalize(ns) : n;
            panes.normal = dot(direction, ns) > 0.0f ? -ns : ns;
            panes.reflection = layer.reflection;
            panes.roughness = m.roughness;
            panes.distance = t;
            panes.instance = id;
        }
        ray.TMin = t + max(2e-4f, t * 1e-6f);
    }
    return panes;
}

float3 PaneFilter(uint flags, float3 origin, float3 direction, float distance)
{
    if ((flags & kFlagGlassLayer) != 0u)
    {
        return TracePanes(origin, direction, distance, flags).transmission;
    }
    return float3(1.0f, 1.0f, 1.0f);
}
