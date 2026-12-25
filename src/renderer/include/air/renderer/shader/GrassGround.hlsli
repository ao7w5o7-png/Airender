// The ground the raster grass stands on (GrassFrameShared.h, docs/architecture.md §8.31): its maps around the camera,
// the wind over it, what pressed the plants down, and what the sward is like from place to place. The including shader
// declares the sampler gLinearWrap (register s2).
#ifndef AIR_PT_GRASS_GROUND_HLSLI
#define AIR_PT_GRASS_GROUND_HLSLI

#include "air/renderer/shader/GrassFrameShared.h"
#include "air/renderer/shader/GrassThin.hlsli"
#include "air/renderer/shader/PlantMaps.hlsli"

static const float kGrassLeastWidth = 0.6f; // pixels: how wide a blade is drawn at least
// All of the plants among the blades stand within so many times the distance their every quad is drawn to: they first
// lose quads, then some of them.
static const float kGrassPlantsStand = 2.5f;
// Most of a sward's leaves are too many to draw, short ones and last year's at its foot: what shades a point in it is
// so many times the area of the blades above.
static const float kGrassUndrawn = 1.6f;

// One draw a statement: the order of a call's arguments is the compiler's to choose.
float GrassRandom(inout uint state)
{
    state = GrassHash(state + 0x9e3779b9u);
    return float(state >> 8u) * (1.0f / 16777216.0f);
}

// Value noise over a lattice of unit spacing, 0 - 1. `lattice`: what the lattice's cells add to be the world's (the
// render origin's, GrassFrame::originX / Z, in the noise's cells: a whole number, the origin moving by kilometres).
float GrassNoise(float2 p, int2 lattice)
{
    float2 i = floor(p);
    float2 f = p - i;
    f = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    uint x = uint(int(i.x) + lattice.x);
    uint z = uint(int(i.y) + lattice.y);
    float c[4];
    AIR_UNROLL
    for (uint k = 0u; k < 4u; ++k)
    {
        uint h = GrassHash((x + (k & 1u)) * 0x8da6b343u ^ GrassHash((z + (k >> 1u)) * 0xd8163841u + 0x632be5abu));
        c[k] = float(h >> 8u) * (1.0f / 16777216.0f);
    }
    return lerp(lerp(c[0], c[1], f.x), lerp(c[2], c[3], f.x), f.y);
}

GrassFrame LoadGrassFrame(uint buffer, uint offset)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[buffer];
    return data.Load<GrassFrame>(offset);
}

// The camera's clip coordinates of a point.
float4 GrassClip(GrassFrame d, float3 p)
{
    float4 q = float4(p, 1.0f);
    return float4(dot(d.clip[0], q), dot(d.clip[1], q), dot(d.clip[2], q), dot(d.clip[3], q));
}

// The level of the ground's maps that holds xz (PlantMapLevelAt); kGrassMapLevels: none does.
uint GrassMapLevelAt(GrassFrame d, float2 xz)
{
    return PlantMapLevelAt(d.eye, xz, kGrassMapSize, kGrassMapTexel, kGrassMapLevels);
}

// Where a level of the ground's maps holds xz, to sample: the maps wrap, and keep their texels' places where the render
// origin moved (GrassFrame::groundPhase).
float3 GrassMapAt(GrassFrame d, float2 xz, uint level)
{
    float extent = kGrassMapTexel * float(1u << level) * float(kGrassMapSize);
    float2 phase = float2(int2(d.groundPhase[2u * level], d.groundPhase[2u * level + 1u])) / float(kGrassMapSize);
    return float3(xz / extent + phase, float(level));
}

struct GrassGround
{
    float height;  // metres
    float tall;    // how tall the sward grows: 1 as its mean
    float3 normal;
    float density; // 0: no grass; no ground either
    float sunlit;  // the sun's share past the shrubs around
};

// The ground's maps at a point, bilinear, wrapping as they do, except across a step (a table's or a rock's edge), where
// the texel the point lies in holds: a blend would stand plants in the air between the two levels.
GrassGround GrassGroundAt(GrassFrame d, float2 xz)
{
    GrassGround g;
    g.height = d.eye.y - 1000.0f;
    g.tall = 1.0f;
    g.normal = float3(0.0f, 1.0f, 0.0f);
    g.density = 0.0f;
    g.sunlit = 1.0f;
    uint level = GrassMapLevelAt(d, xz);
    if (level >= kGrassMapLevels)
    {
        return g;
    }
    Texture2DArray<float2> heights = ResourceDescriptorHeap[d.groundHeight];
    Texture2DArray<float4> covers = ResourceDescriptorHeap[d.groundCover];
    float texel = kGrassMapTexel * float(1u << level);
    float3 at = GrassMapAt(d, xz, level);
    float4 around = heights.GatherRed(gLinearWrap, at);
    float highest = max(max(around.x, around.y), max(around.z, around.w));
    float lowest = min(min(around.x, around.y), min(around.z, around.w));
    float2 h;
    float4 c;
    if (highest - lowest > 1.5f * texel)
    {
        int2 phase = int2(d.groundPhase[2u * level], d.groundPhase[2u * level + 1u]);
        int4 texelAt = int4((int2(floor(xz / texel)) + phase) & int(kGrassMapSize - 1u), int(level), 0);
        h = heights.Load(texelAt);
        c = covers.Load(texelAt);
    }
    else
    {
        h = heights.SampleLevel(gLinearWrap, at, 0.0f);
        c = covers.SampleLevel(gLinearWrap, at, 0.0f);
    }
    g.height = h.x;
    g.tall = h.y;
    float2 n = c.xy * 2.0f - 1.0f;
    g.normal = float3(n.x, sqrt(saturate(1.0f - dot(n, n))), n.y);
    g.density = c.z;
    g.sunlit = c.w;
    return g;
}

// The fresh leaves' albedo there and the share of dry ones; false beyond the maps.
bool GrassColorAt(GrassFrame d, float2 xz, out float3 fresh, out float dry)
{
    uint level = GrassMapLevelAt(d, xz);
    if (level >= kGrassMapLevels)
    {
        fresh = d.fresh;
        dry = d.dryness;
        return false;
    }
    Texture2DArray<float4> colors = ResourceDescriptorHeap[d.groundColor];
    float4 c = colors.SampleLevel(gLinearWrap, GrassMapAt(d, xz, level), 0.0f);
    fresh = c.xyz * c.xyz;
    dry = c.w;
    return true;
}

// What stands above the sward there: its albedo (xyz) and its area per square metre of ground (w).
float4 GrassHeadsAt(GrassFrame d, float2 xz)
{
    uint level = GrassMapLevelAt(d, xz);
    if (level >= kGrassMapLevels)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    Texture2DArray<float4> heads = ResourceDescriptorHeap[d.groundHeads];
    float4 h = heads.SampleLevel(gLinearWrap, GrassMapAt(d, xz, level), 0.0f);
    return h * h * float4(1.0f, 1.0f, 1.0f, kGrassMostHeads);
}

// How much of the distance plants are drawn to at most they are drawn to where the camera looks at the ground by
// `facing` (GrassFacing): over a flat look those nearer hide them.
float GrassPlantsReach(float facing)
{
    return lerp(0.5f, 1.0f, smoothstep(0.08f, 0.3f, facing));
}

// The share of it whose plants are not drawn `distance` metres away: blades and the ground's look stand for them.
float GrassHeadsMissing(GrassFrame d, float distance, float facing)
{
    float r = max(distance / (kGrassPlantsStand * d.headsFull), 1.0f);
    float reach = d.headsRadius * GrassPlantsReach(facing);
    return 1.0f - pow(r, -d.headsThinning) * saturate((reach - distance) / (0.2f * reach));
}

// The leaf area over a point `height` metres above the ground in a sward `sward` metres tall whose blades have `area`
// per square metre and over which stand plants of `heads` (GrassHeadsAt's w).
float GrassAreaAbove(GrassFrame d, float height, float sward, float area, float heads)
{
    float up = saturate(height / max(sward, 0.02f));
    float blades = kGrassUndrawn * area * (1.0f - up) * (1.0f - 0.5f * up); // most leaves stand low
    float top = max(d.headsHeight, 1.2f * sward);
    return blades + heads * saturate((top - height) / (top - 0.8f * sward));
}

// The wind the plants feel there, metres per second along x and z, this frame and the frame before.
void GrassWindAt(GrassFrame d, float2 xz, out float2 now, out float2 before)
{
    now = float2(0.0f, 0.0f);
    before = float2(0.0f, 0.0f);
    if (d.wind.speed > 0.0f)
    {
        PlantWindAt(d.windMap, d.eye, xz, now, before);
    }
}

// Where the plants there are pressed to (horizontal, length 0 - 1), this frame and the frame before.
void GrassPressedAt(GrassFrame d, float2 xz, out float2 now, out float2 before)
{
    PlantPressedAt(d.trampleMap, d.eye, xz, now, before);
}

float GrassLuminance(float3 c)
{
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

// What the sward is like at a place whose ground has the albedo `soil`: patches of taller and shorter, fresher and
// drier, yellower and bluer grass, over fields from some hundred metres across down to clumps of one (as far as
// texels of `texel` metres show those).
struct GrassSward
{
    float3 fresh; // its fresh leaves' albedo
    float dry;    // the share of dry ones
    float tall;   // 1: as the sward's mean
    float closed; // the share of its blades that stand there
};

GrassSward GrassSwardAt(GrassFrame d, float2 xz, float3 soil, float texel)
{
    // Lattices of powers of two metres, which divide the origin's steps: arithmetic shifts floor them. The fields are
    // bent by one another, so that no lattice shows.
    int2 origin = int2(d.originX, d.originZ);
    float2 bend = float2(GrassNoise(xz / 8.0f + 5.3f, origin >> 3), GrassNoise(xz / 8.0f + 71.9f, origin >> 3)) - 0.5f;
    float2 p = xz + 7.0f * bend;
    float2 wide = xz + 30.0f * (float2(GrassNoise(xz / 32.0f + 9.1f, origin >> 5),
                                       GrassNoise(xz / 32.0f + 57.7f, origin >> 5)) - 0.5f);
    float broad = 0.65f * GrassNoise(wide / 64.0f + 23.5f, origin >> 6) +
                  0.35f * GrassNoise(p / 32.0f + 3.7f, origin >> 5);
    float patches = 0.6f * GrassNoise(p / 16.0f + 41.3f, origin >> 4) +
                    0.4f * GrassNoise(p / 8.0f + 13.9f, origin >> 3);
    float other = 0.55f * GrassNoise(p / 16.0f + 83.1f, origin >> 4) +
                  0.45f * GrassNoise(wide / 64.0f + 61.7f, origin >> 6);
    float small = GrassNoise(xz / 4.0f + 17.0f, origin >> 2);
    float clumps = lerp(GrassNoise(xz + 1.5f * bend + 29.0f, origin), 0.5f, saturate((texel - 0.4f) / 0.8f)) - 0.5f;
    // What grows side by side: one kind's stand ends within a hand's breadth of the next one's, a step or two on.
    float beside = GrassNoise(xz / 2.0f + bend + 101.0f, origin >> 1);
    float quilt = smoothstep(0.36f, 0.64f, 0.7f * beside + 0.3f * GrassNoise(xz + bend + 131.0f, origin)) - 0.5f;
    float kinds = smoothstep(0.36f, 0.64f, GrassNoise(xz / 2.0f + 1.5f * bend + 151.0f, origin >> 1)) - 0.5f;
    GrassSward s;
    s.tall = clamp(1.0f + d.variety * (1.1f * (patches - 0.5f) + 0.6f * (broad - 0.5f) + 0.5f * (small - 0.5f) +
                                       0.9f * clumps), 0.3f, 1.9f);
    // Gaps between its clumps, over a fifth of the ground.
    float open = 0.5f * GrassNoise(xz + 1.5f * bend + 29.0f, origin) +
                 0.5f * GrassNoise(xz / 2.0f + bend + 47.0f, origin >> 1);
    float ragged = 0.08f + 0.15f * saturate(texel - 0.4f);
    s.closed = 1.0f - d.gaps * (1.0f - smoothstep(0.36f - ragged, 0.36f + ragged, open));
    // The dry share spreads about its mean, never past none or all.
    float spread = 4.0f * d.dryness * (1.0f - d.dryness) * d.variety;
    s.dry = saturate(d.dryness + spread * (0.9f * (broad - 0.5f) + 1.3f * (other - 0.5f) + 0.35f * (small - 0.5f) -
                                           0.9f * clumps)); // the lusher the greener
    // The hue of the ground's own colour (a turf's photograph) at the leaves' lightness.
    float light = GrassLuminance(d.fresh);
    float luminance = GrassLuminance(soil);
    float3 hue = luminance > 1e-4f ? min(soil / luminance, float3(3.0f, 3.0f, 3.0f)) : float3(0.6f, 1.2f, 0.3f);
    s.fresh = lerp(d.fresh, hue * light, d.groundTint);
    // Yellower or bluer, lighter or darker over the patches.
    float warm = d.variety * (0.9f * (other - 0.5f) - 0.5f * (patches - 0.5f) - 0.5f * clumps + 0.35f * kinds);
    float shade = 1.0f + d.variety * (0.5f * (small - 0.5f) + 0.45f * (patches - 0.5f) - 0.5f * clumps + 0.7f * quilt);
    s.fresh *= shade * float3(1.0f + 0.7f * warm, 1.0f, 1.0f - 0.9f * warm);
    return s;
}

// The mean albedo of the sward's leaves.
float3 GrassMeanColor(GrassFrame d, float3 fresh, float dry)
{
    return lerp(fresh, d.dry, dry);
}

// How wide a blade of width `width` is drawn `distance` metres away: never less than most of a pixel.
float GrassWiden(GrassFrame d, float width, float distance)
{
    float pixel = kGrassLeastWidth * d.pixelAngle * distance;
    return sqrt(width * width + pixel * pixel);
}

// How squarely the camera looks at the ground at p: the cosine from its normal. A flat look passes many blades, one from
// above few: it takes more of them to hide the ground.
float GrassFacing(GrassFrame d, float3 normal, float3 p)
{
    float3 to = d.eye - p;
    return saturate(dot(normal, to) / max(length(to), 1e-3f));
}

// The share of the sward's blades that are drawn `distance` metres away where the camera looks at it by `facing`: as
// many fewer as they are drawn wider, so that together they cover what the sward does and the gaps between them stay
// open; further off fewer yet, by the square of the distance, but as many as hide the ground while they are more than
// specks.
float GrassBladesKept(GrassFrame d, float distance, float facing)
{
    float r = max(distance, 0.01f);
    return GrassKept(d.fullDistance / r, d.width / GrassWiden(d, d.width, r), d.height / (d.pixelAngle * r), facing,
                     kGrassFacingReach);
}

// How far they make up the sward: 1 near the camera, 0 beyond them. What is missing the ground's own shading stands
// for (GrassSurfaces.hlsl).
float GrassBladesShare(GrassFrame d, float distance, float facing)
{
    float r = max(distance, 0.01f);
    return saturate(1.1f * GrassBladesKept(d, r, facing) * GrassWiden(d, d.width, r) / d.width) *
           saturate((d.radius - r) / (0.25f * d.radius));
}

#endif
