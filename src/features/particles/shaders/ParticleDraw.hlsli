// What the particles' drawing passes share (ParticleDrawShared.h): the frame's data, packed colours, a splat's tiles.
#ifndef AIR_PARTICLES_DRAW_HLSLI
#define AIR_PARTICLES_DRAW_HLSLI

#include "ParticleCrowd.hlsli"
#include "ParticleDrawShared.h"
#include "air/renderer/shader/ParticleAccess.hlsli"
#include "air/renderer/shader/ParticleStep.hlsli"
#include "air/renderer/shader/SceneShared.h"

[[vk::push_constant]] ConstantBuffer<ParticleDrawConstants> g : register(b0);

ParticleDrawFrame LoadDrawFrame()
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.frameData];
    return data.Load<ParticleDrawFrame>(0u);
}

ParticleTableData SceneTables(ParticleDrawFrame d)
{
    ParticleTableData t;
    t.buffer = d.tables;
    t.offset = d.tablesOffset;
    return t;
}

uint PackHalf2(float x, float y)
{
    return f32tof16(x) | (f32tof16(y) << 16u);
}

float2 UnpackHalf2(uint v)
{
    return float2(f16tof32(v), f16tof32(v >> 16u));
}

// Colours as three mantissas of nine bits and an exponent they share: up to 65408.
uint PackColour(float3 c)
{
    c = clamp(c, 0.0f, 65408.0f);
    float largest = max(max(c.r, c.g), max(c.b, 1.52587891e-5f));
    int exponent = clamp(int(floor(log2(largest))) + 1, -15, 16);
    float scale = exp2(float(9 - exponent));
    if (floor(largest * scale + 0.5f) >= 512.0f)
    {
        exponent += 1;
        scale *= 0.5f;
    }
    uint3 m = uint3(floor(c * scale + 0.5f));
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(exponent + 15) << 27u);
}

float3 UnpackColour(uint v)
{
    return float3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(int(v >> 27u) - 24));
}

// A vector no longer than 1, ten bits a component.
uint PackDirection(float3 v)
{
    uint3 c = uint3(round(saturate(v * 0.5f + 0.5f) * 1023.0f));
    return c.x | (c.y << 10u) | (c.z << 20u);
}

float3 UnpackDirection(uint v)
{
    return float3(v & 1023u, (v >> 10u) & 1023u, (v >> 20u) & 1023u) * (2.0f / 1023.0f) - 1.0f;
}

// The tiles a splat goes to: [low, high] of a level, high < low: none.
struct SplatTiles
{
    uint level;
    int2 low;
    int2 high;
};

// Those of a level it touches,
SplatTiles TilesAt(ParticleDrawFrame d, uint level, float2 centre, float2 axis, float radius)
{
    float2 reach = abs(axis) + radius;
    float side = float(kSplatTile << (2u * level));
    SplatTiles t;
    t.level = level;
    t.low = max(int2(floor((centre - reach) / side)), int2(0, 0));
    t.high = min(int2(floor((centre + reach) / side)), int2(d.tilesX[level], d.tilesY[level]) - 1);
    return t;
}

// and of the level that suits its size.
SplatTiles TilesOf(ParticleDrawFrame d, float2 centre, float2 axis, float radius)
{
    float extent = 2.0f * (max(abs(axis.x), abs(axis.y)) + radius);
    uint level = extent <= 2.0f * float(kSplatTile) ? 0u : extent <= 8.0f * float(kSplatTile) ? 1u : 2u;
    return TilesAt(d, level, centre, axis, radius);
}

uint TileIndex(ParticleDrawFrame d, uint level, uint2 tile)
{
    return d.firstTile[level] + tile.y * d.tilesX[level] + tile.x;
}

// Whether Particles.Soft looks through a splat, from the nodes (as Particles.Light leaves it: a small puff is a disc).
bool IsSoft(uint look, float radius)
{
    return (look == kParticleSmoke && radius >= kPuffFrom) || (look == kParticleSoft && radius >= kDiscFrom);
}

// The optical depth a disc through whose middle there is as much as through a puff's needs to hide as much on the whole:
// so many times the puff's, whose creases are carved out of it. (Measured: 1.10 of it without folds, 0.91 with half as
// deep ones as usual, 0.53, 0.26 and 0.10 with those of 1, 1.5 and 2.)
float PuffAsDisc(uint kind)
{
    float detail = min(f16tof32(kind >> 16u), 4.0f);
    return (kind & 0xFFu) == kParticleSmoke ? 1.1f * exp(-0.72f * detail * detail) : 1.0f;
}

static const float kNearest = 0.05f; // metres: nothing nearer is drawn, and what is around the eye begins before it

// What it costs to draw a splat (ParticleCrowd.hlsli), wherever it lies among the smallest tiles: as many as its box
// touches on average, of those on the screen. `each`: what an entry of it costs.
float SplatCost(ParticleDrawFrame d, ParticleSplat s, float2 axis, out float each)
{
    float2 reach = abs(axis) + s.radius;
    float2 low = max(s.centre - reach, float2(0.0f, 0.0f));
    float2 high = min(s.centre + reach, float2(d.width, d.height));
    float2 across = max(high - low, 0.0f) / float(kSplatTile);
    float hides = IsSoft(s.kind & 0xFFu, s.radius) ? Hidden(s.front - kNearest, s.thickness) : 0.0f;
    each = CostOfEntry(s.opacity, hides, 2.0f * max(reach.x, reach.y) / float(kSplatTile));
    return (across.x + 1.0f) * (across.y + 1.0f) * each;
}

// A particle's random numbers: whether it is drawn for others (SeenShare; MostCost and FaintShare), its place among
// those that begin where it does (kSplatSpread), and how its cost is rounded.
AIR_CONST uint kRandomSeen = kParticleRandomLook + 15u;
AIR_CONST uint kRandomDrawn = kParticleRandomLook + 16u;
AIR_CONST uint kRandomSpread = kParticleRandomLook + 17u;
AIR_CONST uint kRandomCost = kParticleRandomLook + 18u;

// The first two: of its emitter too, so that of an effect that is placed many times each copy keeps others.
float CrowdRandom(ParticleSplat s, uint channel)
{
    return ParticleRandom(s.seed ^ (s.emitter * 0x9E3779B1u), channel);
}

#endif
