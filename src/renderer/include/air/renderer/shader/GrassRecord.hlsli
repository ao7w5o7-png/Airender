// What a pixel shows of the raster grass (GrassSurfaces.hlsl writes it, docs/architecture.md §8.31), in 16 bytes: a
// blade's or a plant's surface at the camera ray's hit, or, where the pixel shows the ground under the sward, how the
// sward changes that ground's look. The passes after the grass's own read these records and nothing else of it. The
// including shader's `g` has `grassRecords` (Texture2D<uint4>, kInvalidIndex: no grass this frame).
#ifndef AIR_PT_GRASS_RECORD_HLSLI
#define AIR_PT_GRASS_RECORD_HLSLI

#include "air/renderer/shader/GrassLeaves.hlsli"
#include "air/renderer/shader/GrassShared.h"

// Whether a hit's instance (as the visibility buffer and PrimaryHit keep it) is the grass's.
bool IsGrassHit(uint instance)
{
    return (instance & kGrassHitBit) != 0u && instance != 0xFFFFFFFFu;
}

// A hit of the grass has kGrassHitBit alone as its instance, and in HitInfo's and PrimaryHit's `primitive` and
// `barycentrics` its offset from the eye: the passes that start from a PrimaryHit need nothing else to find its point
// again, also a frame later and wherever the render origin went since.
float3 GrassHitOffset(uint primitive, float2 barycentrics)
{
    return float3(asfloat(primitive), barycentrics.x, barycentrics.y);
}

struct GrassRecord
{
    bool plant;     // a blade or a plant
    bool ground;    // the ground under the sward
    float distance; // a plant: metres along the camera ray
    float3 normal;  // facing the camera; the ground: the sward's (its top's)
    float canopy;   // how far it is lit as leaves too small to tell apart (GrassLeaves; the ground: GrassCanopy) rather
                    // than as a surface of its own
    float3 color;   // albedo, for the sky's light: what of it reaches the point counted in
    float roughness;
    float translucency;
    float sunlit;   // what the sun's light on it is scaled by, 0 - 4: the plants' shade over the sky's in `color`
    float3 moved;   // a plant: where the point was the frame before less where it is
    float open;     // how much of the sky's light reaches it between the blades: the ground's; a plant's `color` holds it,
                    // so for its skin's mirror light alone
    float mirror;   // how much mirror light its skin shows, 0 (matt) - 1: the ground's sward's; a plant's follows from
                    // its roughness (GrassMirror)
};

// The roughness of leaves that mirror nothing, and how much of a skin's mirror light shows at one below it.
AIR_CONST float kGrassMatt = 0.9f;

float GrassMirror(float roughness)
{
    return saturate(4.0f * (kGrassMatt - roughness));
}

AIR_CONST uint kGrassRecordGround = 0x80000000u; // of a ground's w
AIR_CONST float kGrassRecordSunlit = 4.0f;
AIR_CONST float kGrassRecordMoved = 0.08f; // metres of `moved` per metre of distance, at most

uint GrassUnorm(float v, uint bits)
{
    // NOLINTNEXTLINE(bugprone-incorrect-roundings): never negative, and HLSL has no lround
    return uint(saturate(v) * float((1u << bits) - 1u) + 0.5f);
}

float GrassFromUnorm(uint v, uint bits)
{
    return float(v & ((1u << bits) - 1u)) / float((1u << bits) - 1u);
}

uint GrassPackNormal(float3 n)
{
    float2 o = float2(n.x, n.z) * (1.0f / (abs(n.x) + abs(n.y) + abs(n.z)));
    if (n.y < 0.0f)
    {
        o = float2((1.0f - abs(o.y)) * (o.x >= 0.0f ? 1.0f : -1.0f), (1.0f - abs(o.x)) * (o.y >= 0.0f ? 1.0f : -1.0f));
    }
    return GrassUnorm(0.5f * o.x + 0.5f, 12u) | (GrassUnorm(0.5f * o.y + 0.5f, 12u) << 12u);
}

float3 GrassUnpackNormal(uint v)
{
    float2 o = float2(GrassFromUnorm(v, 12u) * 2.0f - 1.0f, GrassFromUnorm(v >> 12u, 12u) * 2.0f - 1.0f);
    float3 n = float3(o.x, 1.0f - abs(o.x) - abs(o.y), o.y);
    if (n.y < 0.0f)
    {
        n = float3((1.0f - abs(o.y)) * (o.x >= 0.0f ? 1.0f : -1.0f), n.y,
                   (1.0f - abs(o.x)) * (o.y >= 0.0f ? 1.0f : -1.0f));
    }
    return normalize(n);
}

uint4 GrassPackRecord(GrassRecord r)
{
    if (!r.plant && !r.ground)
    {
        return uint4(0u, 0u, 0u, 0u);
    }
    uint4 v;
    v.x = GrassUnorm(r.sunlit / kGrassRecordSunlit, 8u);
    v.y = GrassPackNormal(r.normal);
    float3 root = sqrt(saturate(r.color));
    v.z = GrassUnorm(root.x, 8u) | (GrassUnorm(root.y, 8u) << 8u) | (GrassUnorm(root.z, 8u) << 16u) |
          (GrassUnorm(r.roughness, 4u) << 24u) | (GrassUnorm(r.translucency, 4u) << 28u);
    if (r.ground)
    {
        v.y |= GrassUnorm(r.canopy, 8u) << 24u;
        v.w = kGrassRecordGround | GrassUnorm(r.open, 8u) | (GrassUnorm(r.mirror, 8u) << 8u);
    }
    else
    {
        v.y |= (GrassUnorm(r.canopy, 4u) << 24u) | (GrassUnorm(r.open, 4u) << 28u);
        v.x |= asuint(max(r.distance, 1e-3f)) & 0xFFFFFF00u;
        float most = kGrassRecordMoved * max(r.distance, 0.25f);
        v.w = uint(int(round(clamp(r.moved.x / most, -1.0f, 1.0f) * 1023.0f)) & 0x7FF) |
              (uint(int(round(clamp(r.moved.y / most, -1.0f, 1.0f) * 511.0f)) & 0x3FF) << 11u) |
              (uint(int(round(clamp(r.moved.z / most, -1.0f, 1.0f) * 1023.0f)) & 0x7FF) << 21u);
    }
    return v;
}

GrassRecord GrassUnpackRecord(uint4 v)
{
    GrassRecord r;
    r.plant = v.x >= 0x100u;
    r.ground = !r.plant && (v.w & kGrassRecordGround) != 0u;
    r.distance = asfloat(v.x & 0xFFFFFF00u);
    r.sunlit = GrassFromUnorm(v.x, 8u) * kGrassRecordSunlit;
    r.normal = GrassUnpackNormal(v.y);
    r.canopy = r.plant ? GrassFromUnorm(v.y >> 24u, 4u) : GrassFromUnorm(v.y >> 24u, 8u);
    float3 root = float3(GrassFromUnorm(v.z, 8u), GrassFromUnorm(v.z >> 8u, 8u), GrassFromUnorm(v.z >> 16u, 8u));
    r.color = root * root;
    r.roughness = GrassFromUnorm(v.z >> 24u, 4u);
    r.translucency = GrassFromUnorm(v.z >> 28u, 4u);
    r.moved = float3(0.0f, 0.0f, 0.0f);
    r.open = 1.0f;
    r.mirror = GrassMirror(r.roughness);
    if (r.plant)
    {
        r.open = GrassFromUnorm(v.y >> 28u, 4u);
        r.moved = float3(float(int(v.w << 21u) >> 21) / 1023.0f, float(int(v.w << 11u) >> 22) / 511.0f,
                         float(int(v.w) >> 21) / 1023.0f) * (kGrassRecordMoved * max(r.distance, 0.25f));
    }
    else if (r.ground)
    {
        r.open = GrassFromUnorm(v.w, 8u);
        r.mirror = GrassFromUnorm(v.w >> 8u, 8u);
    }
    return r;
}

#endif
