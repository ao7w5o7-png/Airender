// The shadows particles and gas volumes cast (docs/architecture.md §8.44), shared by C++ and HLSL (see HlslCompat.h):
// the cells they are summed in. ParticleShadeDeposit.hlsli puts them there, ParticleShade.hlsli looks them up. Every
// kernel that takes the sun's light includes this and the lookup, and is compiled again when they change: the rest is
// kept apart from them.
#ifndef AIR_RENDERER_PARTICLE_SHADE_SHARED_H
#define AIR_RENDERER_PARTICLE_SHADE_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

// The cells stand along the sun's direction, in levels before the camera, each with cells 4 times as wide as the one
// before. What lies between a cell's middle and the sun is a texel of ParticleShadeData::depths, the levels one after
// the other along z.
AIR_CONST uint kParticleShadeLevels = 4u;
AIR_CONST uint kParticleShadeCells = 96u;  // of a level across the sun's direction, each way,
AIR_CONST uint kParticleShadeSlices = 48u; // and along it,
AIR_CONST float kParticleShadeDeep = 2.0f; // where they are so many times as long as they are wide

struct ParticleShadeData
{
    float3 right; // unit, across the sun's direction, as `up`
    float cell;   // metres: the finest level's
    float3 up;
    uint depths; // Texture3D<float2>: the particles' (x) and the gases' (y)
    float3 sun;  // unit, towards it
    float gases; // 0: the gases' depths do not count, for what tracks them as media itself; else 1
    float4 eye;  // the camera along right, up and sun, relative to the render origin
    float4 centre[kParticleShadeLevels]; // the levels' middles likewise, on corners of their cells
    float4 ahead;                        // from the camera to a level's middle likewise, in cells
};

// A place relative to the render origin in the sun's axes: across its direction (x, y) and towards it (z).
AIR_INLINE float3 ParticleShadeAxes(ParticleShadeData s, float3 p)
{
    return float3(dot(p, s.right), dot(p, s.up), dot(p, s.sun));
}

// A level's cells' width in metres.
AIR_INLINE float ParticleShadeCell(ParticleShadeData s, uint level)
{
    return s.cell * float(1u << (2u * level));
}

// Where in a level a place (ParticleShadeAxes) lies: its cells, from its corner.
AIR_INLINE float3 ParticleShadeAt(ParticleShadeData s, uint level, float3 axes)
{
    float cell = ParticleShadeCell(s, level);
    float4 c = s.centre[level];
    return float3((axes.x - c.x) / cell + 0.5f * float(kParticleShadeCells),
                  (axes.y - c.y) / cell + 0.5f * float(kParticleShadeCells),
                  (axes.z - c.z) / (cell * kParticleShadeDeep) + 0.5f * float(kParticleShadeSlices));
}

// The cell of the deposit's buffer.
AIR_INLINE uint ParticleShadeIndex(uint level, uint x, uint y, uint z)
{
    return ((level * kParticleShadeSlices + z) * kParticleShadeCells + y) * kParticleShadeCells + x;
}

#ifdef __cplusplus
static_assert(sizeof(ParticleShadeData) == 144);
} // namespace air::gpu
#endif

#endif
