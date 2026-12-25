// How much smoke stands between a place and the sun: the lookup of the shadows particles cast (ParticleShadeShared.h,
// docs/architecture.md §8.44), shared by C++ and HLSL (see HlslCompat.h; the including code chooses the namespace), for the
// surfaces, the fog and the particles alike.
//
// The including code defines
//   float2 ParticleShadeSample(ParticleShadeData s, float3 uvw)   its texture, trilinear, clamped
// before it.
#ifndef AIR_PARTICLE_SHADE_HLSLI
#define AIR_PARTICLE_SHADE_HLSLI

#include "air/renderer/shader/ParticleShadeShared.h"

// The optical depth of the particles and the gases between a place (ParticleShadeAxes) and the sun: the sum over the
// levels, each particle being in one or shared among them.
AIR_INLINE float ParticleShadeDepth(ParticleShadeData s, float3 axes)
{
    float cells = float(kParticleShadeCells);
    float slices = float(kParticleShadeSlices);
    float depth = 0.0f;
    AIR_UNROLL for (uint level = 0u; level < kParticleShadeLevels; ++level)
    {
        float3 at = ParticleShadeAt(s, level, axes);
        // Beside a level's cells none of its particles stands before the sun, nor beyond their end on its side; below
        // the other end all of them do.
        if (min(at.x, at.y) > 0.5f && max(at.x, at.y) < cells - 0.5f && at.z < slices)
        {
            float z = clamp(at.z, 0.5f, slices - 0.5f);
            float3 uvw = float3(at.x / cells, at.y / cells,
                                (float(level) + z / slices) * (1.0f / float(kParticleShadeLevels)));
            float2 there = ParticleShadeSample(s, uvw);
            depth = depth + there.x + there.y * s.gases;
        }
    }
    return depth;
}

#endif
