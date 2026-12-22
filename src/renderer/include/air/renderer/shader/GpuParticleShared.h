#ifndef AIR_GPU_PARTICLE_SHARED_H
#define AIR_GPU_PARTICLE_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kParticleTile = 16;
AIR_CONST uint kParticleLanes = 128;
AIR_CONST uint kParticleEmitters = 256;
AIR_CONST uint kParticleRadiusTiles = 4;
AIR_CONST uint kParticleSpan = 2 * kParticleRadiusTiles + 1;
AIR_CONST uint kParticleLinks = kParticleSpan * kParticleSpan;

// One moving source over a short interval, in metres and seconds. Positions
// follow the renderer's frame origin. Radiance is linear, before exposure.
struct ParticleEmitter
{
    float3 origin;
    float age;
    float3 sourceVelocity;
    float duration;
    float3 velocity;
    float lifetime; // measured from the beginning of the batch, including emission
    float3 velocitySpread;
    float drag;
    float3 wind;
    float gravity;
    float3 extent;
    uint seed;
    float3 radiance;
    uint count;
    float radiusMin;
    float radiusMax;
    float growth;
    float density;
    float dragSpread;
    float decay;
    float fadeIn;
    float fadeOut;
    // Optional liquid filaments. Adjacent emissions share a launch path
    // before their individual speeds and drag separate the droplets.
    uint strandSize;
    float breakupRate;
    float initialWidth;
    float taper;
    // A velocity gradient across a strand opens it into a sheet. The outer
    // edge is thinner, so it tears away sooner than the wet root.
    float3 sheetShear;
    float sheetTaper;
};

struct ParticleSample
{
    float3 position;
    float3 velocity;
    float radius;
    float density;
    float cohesion;
};

AIR_INLINE float ParticleRandom(uint seed, uint channel)
{
    uint h = seed ^ (channel * 0x9e3779b9u);
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    return float((h ^ (h >> 16)) >> 8) * (1.f / 16777216.f);
}

// The same identity is evaluated at absolute age on every frame. Closed-form
// motion keeps pause, replay, camera cuts and missed frames independent of dt.
AIR_INLINE ParticleSample SampleParticle(ParticleEmitter e, uint lane)
{
    ParticleSample p;
    p.position = e.origin;
    p.velocity = e.velocity;
    p.radius = 0.f;
    p.density = 0.f;
    p.cohesion = 0.f;
    if (lane >= e.count || e.age >= e.lifetime || e.age < 0.f)
        return p;
    uint seed = e.seed * kParticleLanes + lane;
    // A sheet row leaves the hull at a single instant and has one initial
    // thickness. Randomize between rows, not across the root-to-tip taper.
    uint row = lane;
    uint span = 1u;
    float strip = 0.f;
    if (e.strandSize > 1u && e.sheetTaper > 0.f)
    {
        row -= lane % e.strandSize;
        span = min(e.strandSize, e.count - row);
        strip = (float(lane - row) + .5f) / float(span);
    }
    uint rowSeed = e.seed * kParticleLanes + row;
    float delay = e.duration * (float(row) + float(span) * ParticleRandom(rowSeed, 1)) / float(e.count);
    float t = e.age - delay;
    if (t <= 0.f)
        return p;
    float size = ParticleRandom(rowSeed, 2);
    float3 randomVelocity = float3(ParticleRandom(seed, 3), ParticleRandom(seed, 4), ParticleRandom(seed, 5));
    float3 randomOffset = float3(ParticleRandom(seed, 6), ParticleRandom(seed, 7), ParticleRandom(seed, 8));
    if (e.strandSize > 1u)
    {
        uint strand = seed - lane % e.strandSize;
        float3 velocity = float3(ParticleRandom(strand, 9), ParticleRandom(strand, 10), ParticleRandom(strand, 11));
        float3 origin = float3(ParticleRandom(strand, 12), ParticleRandom(strand, 13), ParticleRandom(strand, 14));
        randomVelocity = lerp(velocity, randomVelocity, .23f);
        randomOffset = lerp(origin, randomOffset, .065f);
        p.cohesion = exp(-e.breakupRate * t);
    }
    float3 v = e.velocity + (2.f * randomVelocity - 1.f) * e.velocitySpread;
    if (strip > 0.f)
        v += (2.f * strip - 1.f) * e.sheetShear;
    float drag = e.drag * (1.f + e.dragSpread * (1.f - 2.f * size));
    // Integral of linear horizontal drag, with a stable zero-drag limit.
    float damp = exp(-drag * t);
    float travel = drag * t < .001f ? t * (1.f - .5f * drag * t) : (1.f - damp) / drag;
    float3 offset = e.wind * (t - travel) + v * travel;
    offset.y = t * (v.y - .5f * e.gravity * t);
    p.velocity = lerp(e.wind, v, damp);
    p.velocity.y = v.y - e.gravity * t;
    p.position = e.origin + e.sourceVelocity * delay + (2.f * randomOffset - 1.f) * e.extent + offset;
    float fade = saturate(t * e.fadeIn) * saturate((e.lifetime - e.age) * e.fadeOut);
    p.radius = lerp(e.radiusMin, e.radiusMax, size * size) + e.growth * t;
    p.radius *= (1.f + p.cohesion * e.initialWidth) * (1.f - strip * e.sheetTaper);
    p.density = e.density * fade * exp(-e.decay * t);
    return p;
}

struct ParticleSplat
{
    float2 pixel;
    float depth;
    float density;
    float2 major; // shutter direction divided by projected length
    float aspect;
    float softness;
    float3 radiance;
    uint shape; // 16-bit taper and two 8-bit variations, stable over the flight
};

struct ParticleConstants
{
    uint upload;
    uint emitters;
    uint arena;
    uint depth;
    uint output;
    uint width;
    uint height;
    uint capacity;
    float2 scale;
    float2 jitter;
    float3 eye;
    float focal;
    float3 forward;
    float shutter;
    float3 right;
    float farLimit;
    float3 up;
    float exposure;
    float3 cameraVelocity;
    uint tiles;
};

// Byte-addressed arena: dispatch xyz, active count, tile heads, active tile IDs,
// projected particles and their private links (one per overlapped tile).
AIR_INLINE uint ParticleHeads()
{
    return 16u;
}
AIR_INLINE uint ParticleActive(uint tiles)
{
    return ParticleHeads() + tiles * 4u;
}
AIR_INLINE uint ParticleSplats(uint tiles)
{
    return ParticleActive(tiles) + tiles * 4u;
}
AIR_INLINE uint ParticleNodes(uint tiles, uint capacity)
{
    return ParticleSplats(tiles) + capacity * uint(sizeof(ParticleSplat));
}
AIR_INLINE uint ParticleBytes(uint tiles, uint capacity)
{
    return ParticleNodes(tiles, capacity) + capacity * kParticleLinks * 4u;
}

#ifdef __cplusplus
static_assert(sizeof(ParticleConstants) == 128 && sizeof(ParticleEmitter) == 176 && sizeof(ParticleSplat) == 48);
} // namespace air::gpu
#endif
#endif
