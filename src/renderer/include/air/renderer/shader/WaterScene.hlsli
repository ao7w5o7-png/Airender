// The water among the scene's surfaces (docs/architecture.md §8.37): which surface a ray met, whether it is water and
// from which side, and which water a point is in. Shared by the path tracer's water kernels (Integrator.hlsli,
// WaterTransport.hlsli), the pass that finds the camera's water (WaterCamera.hlsl) and the CPU reference. The
// including code supplies the integrator's hooks LoadInstance, LoadHitTriangle, LoadMaterial, LoadTextureSet,
// MaterialTextureSample and TraceClosest(origin, direction, bounce), with bounce > 0 a traced ray (never the
// rasterized first surface).
//
// A water surface (MaterialData::waterIor > 0) winds its triangles towards the air: its water lies behind it, and a ray
// through it from the front enters that water, from the back leaves it. A water body may be closed (a pool's water
// as a box, the triangles outwards) or only its surface (a pond's quad over its bed, the sea's waves): below such a
// surface the water reaches as far as the geometry under it lets it.
#ifndef AIR_PT_WATER_SCENE_HLSLI
#define AIR_PT_WATER_SCENE_HLSLI

#include "air/renderer/shader/Flow.hlsli"
#include "air/renderer/shader/Water.hlsli"

struct WaterHit
{
    uint material; // the water's MaterialData index; kInvalidIndex: not water
    bool front;    // the ray came from the side the triangle winds towards (the air)
    float3 normal; // the triangle's unit normal towards that side
    float ior;
    float foam; // the foam's coverage there (with textureSets: its texture's too, the sea's or the current's)
};

// What a ray along `direction` met at `hit`: its triangle's normal and whether it is water. The geometry (no shading
// normal) and the foam's coverage, with its texture, the sea's foam (docs/architecture.md §8.36) or a current's mean
// (§8.43) where textureSets is a table (kInvalidIndex: the material's alone): what shadow rays and the camera's water
// need. `seaFootprint`: the metres the sea's foam is averaged over (0: its finest detail).
WaterHit LoadWaterHit(HitInfo hit, float3 direction, uint textureSets, float seaFootprint)
{
    InstanceData instance = LoadInstance(hit.instance);
    Vertex v0;
    Vertex v1;
    Vertex v2;
    uint material;
    float2 barycentrics;
    LoadHitTriangle(instance, hit, direction, v0, v1, v2, material, barycentrics);
    float3 p[3] = {v0.position, v1.position, v2.position};
    AIR_UNROLL
    for (uint k = 0u; k < 3u; ++k)
    {
        float4 q = float4(p[k].x, p[k].y, p[k].z, 1.0f);
        p[k] = float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q),
                      dot(instance.objectToWorld2, q));
    }
    float3 n = cross(p[1] - p[0], p[2] - p[0]);
    float length2 = dot(n, n);
    MaterialData m = LoadMaterial(material);
    WaterHit w;
    w.material = m.waterIor > 0.0f ? material : kInvalidIndex;
    w.normal = length2 > 0.0f ? n / sqrt(length2) : float3(0.0f, 1.0f, 0.0f);
    w.front = dot(w.normal, direction) < 0.0f;
    w.ior = m.waterIor;
    w.foam = m.foam;
    if (m.waterIor > 0.0f && (instance.flags & kInstanceOcean) != 0u && textureSets != kInvalidIndex)
    {
        // The sea's foam at the hit's rest point, as its surface's vertex has it (LoadSurface).
        float b1 = barycentrics.x;
        float b2 = barycentrics.y;
        float2 rest = float2(v0.u, v0.v) * (1.0f - b1 - b2) + float2(v1.u, v1.v) * b1 + float2(v2.u, v2.v) * b2;
        float3 normal;
        float slopes;
        float foam;
        float3 albedo;
        float3 displaced = v0.position * (1.0f - b1 - b2) + v1.position * b1 + v2.position * b2;
        OceanMaterialSample(instance, rest, displaced, seaFootprint, normal, slopes, foam, m.waterAbsorption, albedo);
        w.foam = saturate(w.foam + foam);
    }
    else if (m.waterIor > 0.0f && m.flow != kInvalidIndex && textureSets != kInvalidIndex)
    {
        float b1 = barycentrics.x;
        float b2 = barycentrics.y;
        float3 at = p[0] * (1.0f - b1 - b2) + p[1] * b1 + p[2] * b2;
        w.foam *= SampleFlow(m.flow, float2(at.x - instance.objectToWorld0.w, at.z - instance.objectToWorld2.w)).foam;
    }
    else if (m.waterIor > 0.0f && m.foam > 0.0f && m.textureSet != kInvalidIndex && textureSets != kInvalidIndex)
    {
        TextureSetData set = LoadTextureSet(textureSets, m.textureSet);
        float b1 = barycentrics.x;
        float b2 = barycentrics.y;
        float2 uv =
            (float2(v0.u, v0.v) * (1.0f - b1 - b2) + float2(v1.u, v1.v) * b1 + float2(v2.u, v2.v) * b2) * m.uvScale;
        w.foam *= MaterialTextureSample(set.color, uv).w;
    }
    return w;
}

// The water a point is in: that of the first water surface straight above it (kInstanceMaskWater: past floating leaves,
// boats and rocks), when it sees that surface from behind; kInvalidIndex: the air. (Beneath a water body that is only
// its surface, a sheet over its bed, a point in a cave below the bed counts as in the water.)
uint WaterMediumAt(float3 p)
{
    float3 up = float3(0.0f, 1.0f, 0.0f);
#ifndef __cplusplus
    gSeaExact = true;
#endif
    HitInfo hit = TraceClosestMasked(p, up, 1e30f, kInstanceMaskWater);
#ifndef __cplusplus
    gSeaExact = false;
#endif
    if (!hit.hit)
    {
        return kInvalidIndex;
    }
    WaterHit w = LoadWaterHit(hit, up, kInvalidIndex, 0.0f);
    return w.front ? kInvalidIndex : w.material;
}

// The medium of a water material; in the white furnace (kFlagFurnace) it scatters without absorbing, alike in every
// channel (its channels' mean): coloured, its flights would be drawn by its least coefficient (WaterMajorant) and the
// other channels carried by weights above 1 (1.5 for the sea's blue), whose products over a deep sea's long walks
// spread beyond what any sample keeps (under the open sea the furnace lost 12% of its green and 30% of its blue in 512
// frames, unbiased as it was). Water that absorbs ends its walks sooner, and the presets' weights stay below 1.05.
WaterMedium LoadWaterMedium(uint material, bool furnace)
{
    MaterialData m = LoadMaterial(material);
    WaterMedium medium;
    medium.absorption = furnace ? float3(0.0f, 0.0f, 0.0f) : m.waterAbsorption;
    float white = (m.waterScattering.x + m.waterScattering.y + m.waterScattering.z) / 3.0f;
    medium.scattering = furnace ? float3(white, white, white) : m.waterScattering;
    medium.anisotropy = m.waterAnisotropy;
    return medium;
}

#endif
