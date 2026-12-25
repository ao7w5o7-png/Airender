// How a particle goes into the cells of the shadows (ParticleShadeShared.h, docs/architecture.md §8.44), shared by C++
// and HLSL (see HlslCompat.h; the including code chooses the namespace). Particles whose emitters shade
// (ParticleEmitter::shadow) add what they take of the sun's light into the cells around them (Particles.Deposit), which
// are then summed up from the sun's side (Particles.Transmit).
//
// A particle is in the level whose cells suit its size where that reaches so far, else in the next that does, shared
// between two on the way from one to the other, so that nothing jumps as it grows or the camera moves.
#ifndef AIR_PARTICLE_SHADE_DEPOSIT_HLSLI
#define AIR_PARTICLE_SHADE_DEPOSIT_HLSLI

#include "air/renderer/shader/ParticleShadeShared.h"

// The level a particle of `radius` belongs to (its whole part) and how far it is on to the next: 0.75 to 3 cells.
AIR_INLINE float ParticleShadeFineness(ParticleShadeData s, float radius)
{
    float steps = 0.5f * log2(max(radius / (0.75f * s.cell), 1.0f));
    return min(steps, float(kParticleShadeLevels - 1u));
}

// Whether a level reaches a place (ParticleShadeAxes): 1, fading to 0 towards its border.
AIR_INLINE float ParticleShadeInside(ParticleShadeData s, uint level, float3 axes)
{
    float cell = ParticleShadeCell(s, level);
    float across = 0.5f * float(kParticleShadeCells) * cell; // metres
    float along = 0.5f * float(kParticleShadeSlices) * cell * kParticleShadeDeep;
    float3 off = float3(axes.x - s.eye.x - s.ahead.x * cell, axes.y - s.eye.y - s.ahead.y * cell,
                        axes.z - s.eye.z - s.ahead.z * cell);
    float beside = max(max(abs(off.x), abs(off.y)) / across, abs(off.z) / along);
    return saturate((0.88f - beside) * 3.0f);
}

// The share of a particle the level takes, of the `rest` that the finer ones left.
AIR_INLINE float ParticleShadeShare(uint level, float fineness, float inside, float rest)
{
    uint first = uint(fineness);
    float wanted = level == first ? 1.0f - (fineness - float(first)) : 1.0f;
    return rest * wanted * inside;
}

// How far a particle reaches in a level's cells, across the sun's direction (x) and along it (y): never less than lets
// its shadow stay as deep while it moves from one to the next.
AIR_INLINE float2 ParticleShadeReach(ParticleShadeData s, uint level, float radius)
{
    float cells = radius / ParticleShadeCell(s, level);
    return float2(clamp(cells, 1.5f, 3.0f), clamp(cells / kParticleShadeDeep, 1.0f, 3.0f));
}

// How much of it a cell gets along an axis whose middle is `offset` cells away, before all of them are made to come
// to 1.
AIR_INLINE float ParticleShadeKernel(float offset, float reach)
{
    float x = saturate(1.0f - (offset * offset) / (reach * reach));
    return x * x;
}

// The cells a particle at `at` (in cells) reaches along an axis: the first and the shares from there on, which come
// to 1.
AIR_CONST uint kParticleShadeWidest = 7u;
struct ParticleShadeSpan
{
    int first;
    float share[kParticleShadeWidest];
};

AIR_INLINE ParticleShadeSpan ParticleShadeSpanOf(float at, float reach)
{
    ParticleShadeSpan span;
    span.first = int(ceil(at - 0.5f - reach));
    float sum = 0.0f;
    AIR_UNROLL for (uint i = 0u; i < kParticleShadeWidest; ++i)
    {
        span.share[i] = ParticleShadeKernel(float(span.first + int(i)) + 0.5f - at, reach);
        sum = sum + span.share[i];
    }
    AIR_UNROLL for (uint k = 0u; k < kParticleShadeWidest; ++k)
    {
        span.share[k] = span.share[k] / sum;
    }
    return span;
}

// What the lookup finds of it along such an axis at its own middle, between the two nearest cells' shares.
AIR_INLINE float ParticleShadePeak(float at, float reach)
{
    float between = at - 0.5f - floor(at - 0.5f);
    float sum = 0.0f;
    AIR_UNROLL for (uint i = 0u; i < kParticleShadeWidest - 1u; ++i)
    {
        sum = sum + ParticleShadeKernel(float(i) - 2.0f - between, reach);
    }
    return (ParticleShadeKernel(between, reach) * (1.0f - between) +
            ParticleShadeKernel(1.0f - between, reach) * between) /
           sum;
}

// And along the sun's direction: the share of it that lies on the sun's side of its own middle, about a half, as the
// sums over the cells give it between the two nearest.
AIR_INLINE float ParticleShadeAbove(float at, float reach)
{
    float between = at - 0.5f - floor(at - 0.5f);
    float sum = 0.0f;
    float above = 0.0f;
    AIR_UNROLL for (uint i = 0u; i < kParticleShadeWidest - 1u; ++i)
    {
        float share = ParticleShadeKernel(float(i) - 2.0f - between, reach);
        sum = sum + share;
        if (i > 3u)
        {
            above = above + share;
        }
        else if (i > 1u)
        {
            // (The two nearest: half a cell's own share, and all of the farther one's before the nearer.)
            above = above + share * (i == 2u ? 0.5f - 0.5f * between : 1.0f - 0.5f * between);
        }
    }
    return above / sum;
}

// Of ParticleShadeDepth at a particle's own middle, what is its own.
AIR_INLINE float ParticleShadeOwn(ParticleShadeData s, float3 axes, float radius, float amount)
{
    float fineness = ParticleShadeFineness(s, radius);
    float rest = 1.0f;
    float own = 0.0f;
    AIR_UNROLL for (uint level = 0u; level < kParticleShadeLevels; ++level)
    {
        if (level >= uint(fineness) && rest > 0.0f)
        {
            float share = ParticleShadeShare(level, fineness, ParticleShadeInside(s, level, axes), rest);
            rest = rest - share;
            float cell = ParticleShadeCell(s, level);
            float3 at = ParticleShadeAt(s, level, axes);
            float2 reach = ParticleShadeReach(s, level, radius);
            own = own + amount * share * ParticleShadePeak(at.x, reach.x) * ParticleShadePeak(at.y, reach.x) *
                            ParticleShadeAbove(at.z, reach.y) / (cell * cell);
        }
    }
    return own;
}

#endif
