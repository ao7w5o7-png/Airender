// The terrain's material at a hit (docs/architecture.md §8.30): its virtual texture (TerrainBake.hlsl), a clipmap of
// levels around the camera, read at the level the hit's footprint asks for (blended with the next coarser one), the
// finest level whose window holds the point where that one does not. Deeper path vertices read kTerrainCoarseLevel or
// coarser: a resident, low-resolution level, as their footprints are wide. Where bodies pressed the ground
// (TerrainDeform.hlsl), the deformation map bends the normal by its slope and darkens what it pressed: snow packed,
// soil wet.
#ifndef AIR_RENDERER_TERRAIN_SAMPLE_HLSLI
#define AIR_RENDERER_TERRAIN_SAMPLE_HLSLI

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/TerrainShared.h"

AIR_CONST uint kTerrainCoarseLevel = 7u; // texels 128 times level 0's (half a metre at the default 1/256 m)

// A position relative to the render origin (a hit's, a raster view's) in the terrain's own coordinates: its instance
// moves it by the origin's negation alone (TerrainScene), its rows' translations.
float3 TerrainLocal(float4 objectToWorld0, float4 objectToWorld1, float4 objectToWorld2, float3 position)
{
    return position - float3(objectToWorld0.w, objectToWorld1.w, objectToWorld2.w);
}

// Whether level k's window holds the texel coordinate t (with a texel to spare for the bilinear filter).
bool TerrainLevelHolds(TerrainHeader h, uint k, float2 t)
{
    int2 w = int2(h.vtWindow[2u * k], h.vtWindow[2u * k + 1u]);
    return w.x != kTerrainNoWindow && all(t >= float2(w) + 1.0f) && all(t <= float2(w) + float(h.vtResolution) - 2.0f);
}

// The deformation at `position` (the terrain's coordinates): metres pressed below the heightfield (bilinear between fine
// units) and the slope of that depth along x and z; false outside the deformation's window (or without one).
bool TerrainDeformation(ByteAddressBuffer info, SamplerState linearWrap, float3 position, out float depth,
                        out float2 slope)
{
    depth = 0.0f;
    slope = float2(0.0f, 0.0f);
    TerrainDeformHeader d = info.Load<TerrainDeformHeader>(kTerrainDeformOffset);
    if ((d.flags & kTerrainDeformOn) == 0u)
    {
        return false;
    }
    float2 origin = asfloat(info.Load2(kTerrainOriginField));
    float2 t = (position.xz - origin) / d.texel;
    if (any(t < float2(d.windowX, d.windowZ) + 1.0f) ||
        any(t > float2(d.windowX, d.windowZ) + float(d.resolution) - 2.0f))
    {
        return false;
    }
    Texture2D<float> map = ResourceDescriptorHeap[NonUniformResourceIndex(d.map)];
    float inverse = 1.0f / float(d.resolution);
    float2 uv = (t + 0.5f) * inverse;
    depth = map.SampleLevel(linearWrap, uv, 0.0f);
    // Central differences a fine unit either side: a slope continuous across the fine units.
    float east = map.SampleLevel(linearWrap, uv + float2(inverse, 0.0f), 0.0f);
    float west = map.SampleLevel(linearWrap, uv - float2(inverse, 0.0f), 0.0f);
    float north = map.SampleLevel(linearWrap, uv + float2(0.0f, inverse), 0.0f);
    float south = map.SampleLevel(linearWrap, uv - float2(0.0f, inverse), 0.0f);
    slope = float2(east - west, north - south) / (2.0f * d.texel);
    return true;
}

// How deep the ground at `position` gives way (metres, TerrainBake.hlsl's kTerrainDeformMax share in the normal
// texture's fourth channel), read where the virtual texture's texels are as fine as the deformation's; 0 where no
// level holds the point.
float TerrainDeformCapacity(ByteAddressBuffer info, SamplerState linearWrap, float3 position, float texel)
{
    TerrainHeader h = info.Load<TerrainHeader>(0);
    if ((h.flags & kTerrainPlainMaterial) != 0u || h.vtLevels == 0u)
    {
        return 0.0f;
    }
    uint k = uint(clamp(log2(max(texel / h.vtTexel, 1.0f)), 0.0f, float(h.vtLevels - 1u)));
    float2 t = (position.xz - float2(h.originX, h.originZ)) / (h.vtTexel * float(1u << k)) - 0.5f;
    while (k < h.vtLevels && !TerrainLevelHolds(h, k, t))
    {
        ++k;
        t = t * 0.5f - 0.25f;
    }
    if (k >= h.vtLevels)
    {
        return 0.0f;
    }
    Texture2DArray<float4> normals = ResourceDescriptorHeap[NonUniformResourceIndex(h.vtNormal)];
    float3 uv = float3((t + 0.5f) / float(h.vtResolution), float(k));
    return normals.SampleLevel(linearWrap, uv, 0.0f).w * kTerrainDeformMax;
}

// The virtual texture at `position` (in the terrain's coordinates, the description's: a hit's position less its
// instance's translation, TerrainLocal) for a footprint `footprint` metres wide (0: the finest level there):
// albedo, roughness, the normal (from the full-resolution heightfield and the layers' normal maps), and where bodies
// pressed the ground, the deformation (not for `coarse` reads: deeper path vertices), and the grass layer's share of
// the ground there (where grass stands: GrassMaps.hlsl). False where the terrain has none (kTerrainPlainMaterial) or no
// level holds the point.
bool TerrainVirtualTexture(ByteAddressBuffer info, SamplerState linearWrap, float3 position, float footprint,
                           bool coarse, out float3 albedo, out float roughness, out float3 normal, out float grass)
{
    albedo = float3(0.0f, 0.0f, 0.0f);
    roughness = 1.0f;
    normal = float3(0.0f, 1.0f, 0.0f);
    grass = 0.0f;
    TerrainHeader h = info.Load<TerrainHeader>(0);
    if ((h.flags & kTerrainPlainMaterial) != 0u || h.vtLevels == 0u)
    {
        return false;
    }
    float lod = footprint > 0.0f ? log2(footprint / h.vtTexel) : 0.0f;
    lod = clamp(coarse ? max(lod, float(kTerrainCoarseLevel)) : lod, 0.0f, float(h.vtLevels - 1u));
    uint k = uint(lod);
    float blend = lod - float(k);
    float2 origin = float2(h.originX, h.originZ);
    float2 t = (position.xz - origin) / (h.vtTexel * float(1u << k)) - 0.5f;
    while (k < h.vtLevels && !TerrainLevelHolds(h, k, t))
    {
        ++k;
        t = t * 0.5f - 0.25f; // the texel centres of the next level
        blend = 0.0f;
    }
    if (k >= h.vtLevels)
    {
        return false;
    }
    Texture2DArray<float4> colors = ResourceDescriptorHeap[NonUniformResourceIndex(h.vtColor)];
    Texture2DArray<float4> normals = ResourceDescriptorHeap[NonUniformResourceIndex(h.vtNormal)];
    float inverse = 1.0f / float(h.vtResolution);
    float3 uv = float3((t + 0.5f) * inverse, float(k));
    float4 c = colors.SampleLevel(linearWrap, uv, 0.0f);
    float4 n = normals.SampleLevel(linearWrap, uv, 0.0f);
    float2 next = t * 0.5f - 0.25f;
    if (blend > 0.0f && k + 1u < h.vtLevels && TerrainLevelHolds(h, k + 1u, next))
    {
        float3 uv1 = float3((next + 0.5f) * inverse, float(k + 1u));
        c = lerp(c, colors.SampleLevel(linearWrap, uv1, 0.0f), blend);
        n = lerp(n, normals.SampleLevel(linearWrap, uv1, 0.0f), blend);
    }
    albedo = c.rgb * c.rgb;
    roughness = c.a;
    grass = n.z;
    float2 xz = n.xy * 2.0f - 1.0f;
    normal = normalize(float3(xz.x, sqrt(saturate(1.0f - dot(xz, xz))), xz.y));
    float depth;
    float2 slope;
    if (!coarse && TerrainDeformation(info, linearWrap, position, depth, slope))
    {
        // The surface is the heightfield less the depth: its slope adds the depth's (normal ~ (-dy/dx, 1, -dy/dz)).
        normal = normalize(normal / max(normal.y, 0.05f) + float3(slope.x, 0.0f, slope.y));
        // Pressed ground: snow packed (a little greyer, smoother); soil, mud and sand darker where they were pressed,
        // water pooling on the print's floor (not its walls); how snowy by how deep the ground gives (snow 0.16 m, mud
        // 0.09 m, soil 0.05 m).
        float capacity = n.w * kTerrainDeformMax;
        float pressed = depth > 0.0f ? saturate(depth / max(capacity, 0.005f)) : 0.0f;
        float snow = saturate((capacity - 0.06f) / 0.06f);
        float pooled = pressed * saturate(1.0f - 1.5f * length(slope));
        albedo *= lerp(1.0f, lerp(0.62f, 0.88f, snow), pressed);
        roughness = lerp(roughness, lerp(0.1f, roughness * 0.85f, snow), lerp(pooled, pressed, snow));
    }
    return true;
}

#endif
