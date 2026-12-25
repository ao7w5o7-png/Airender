// The camera ray's hit from a rasterized first surface (PrimaryRaster, docs/architecture.md §8.23), shared by the
// trace kernel (kFlagRaster) and the hybrid frame's surface pass (§8.34). The includer defines, before including this
// file, push constants `g` with `rasterVisibility` (the visibility buffer's bindless index) and `grassRecords` (what
// its pixels show of the raster grass: Texture2D<uint4>, kInvalidIndex: no grass this frame), `frameData` and
// `frameSlot`, SceneAccess.hlsli's hooks, and `static uint2 gPixel` (the pixel whose texel is read).
#ifndef AIR_PT_RASTER_HIT_HLSLI
#define AIR_PT_RASTER_HIT_HLSLI

#include "air/renderer/shader/GrassRecord.hlsli"
#include "air/renderer/shader/PlantSway.hlsli"

static GrassRecord gGrass = (GrassRecord)0; // the pixel's, once RasterHit read it
// A hit on a plant that sways (kInstanceSways): where its point was the frame before, from where it rests (LoadSurface's
// position).
static float3 gPlantBefore = float3(0.0f, 0.0f, 0.0f);

// The camera ray's hit from the visibility buffer: the rasterized triangle (the raster took the ray's
// jitter), intersected with the ray for its distance and barycentrics. False where the ray runs along
// the triangle's plane: the caller traces it.
bool RasterHit(float3 origin, float3 direction, out HitInfo hit)
{
    hit.hit = false;
    hit.t = -1.0f;
    hit.instance = 0u;
    hit.primitive = 0u;
    hit.barycentrics = float2(0.0f, 0.0f);
    if (g.grassRecords != kInvalidIndex)
    {
        Texture2D<uint4> records = ResourceDescriptorHeap[g.grassRecords];
        gGrass = GrassUnpackRecord(records[gPixel]);
        if (gGrass.plant)
        {
            // A blade or a plant: no scene instance, and its point as its offset from the eye (GrassHitOffset).
            float3 offset = direction * gGrass.distance;
            hit.hit = true;
            hit.t = gGrass.distance;
            hit.instance = kGrassHitBit;
            hit.primitive = asuint(offset.x);
            hit.barycentrics = offset.yz;
            return true;
        }
    }
    Texture2D<uint2> visibility = ResourceDescriptorHeap[g.rasterVisibility];
    uint2 v = visibility[gPixel];
    if (v.x == 0u)
    {
        return true; // nothing: the ray leaves the scene
    }
    InstanceData instance = LoadInstance(v.x - 1u);
    Vertex v0;
    Vertex v1;
    Vertex v2;
    uint material;
    LoadTriangle(instance, v.y, v0, v1, v2, material);
    float3 p[3] = {v0.position, v1.position, v2.position};
    for (uint k = 0u; k < 3u; ++k)
    {
        float4 q = float4(p[k], 1.0f);
        p[k] = float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q),
                      dot(instance.objectToWorld2, q));
    }
    float3 before[3] = {float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f)};
    [branch]
    if ((instance.flags & kInstanceSways) != 0u)
    {
        StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
        GrassData grass = frames[g.frameSlot].grass;
        if (grass.sway != kInvalidIndex)
        {
            PlantSwayFrame d = LoadPlantSway(grass.sway, grass.swayOffset);
            PlantStand s = PlantStandOf(d, instance);
            for (uint c = 0u; c < 3u; ++c)
            {
                float3 now;
                PlantOffsets(d, s, p[c], now, before[c]);
                p[c] += now;
            }
        }
    }
    float3 e1 = p[1] - p[0];
    float3 e2 = p[2] - p[0];
    float3 pv = cross(direction, e2);
    float det = dot(e1, pv);
    if (det == 0.0f)
    {
        return false;
    }
    float inv = 1.0f / det;
    float3 tv = origin - p[0];
    float b1 = dot(tv, pv) * inv;
    float3 qv = cross(tv, e1);
    float b2 = dot(direction, qv) * inv;
    float t = dot(e2, qv) * inv;
    if (!(t > 0.0f))
    {
        return false;
    }
    // The pixel centre on the triangle's edge: the ray may pass just beside it. Keep the hit on it.
    b1 = saturate(b1);
    b2 = saturate(b2);
    if (b1 + b2 > 1.0f)
    {
        float s = 1.0f / (b1 + b2);
        b1 *= s;
        b2 *= s;
    }
    hit.hit = true;
    hit.t = t;
    hit.instance = v.x - 1u;
    hit.primitive = v.y;
    hit.barycentrics = float2(b1, b2);
    gPlantBefore = before[0] * (1.0f - b1 - b2) + before[1] * b1 + before[2] * b2;
    return true;
}

#endif
