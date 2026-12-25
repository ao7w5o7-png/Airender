// What a pixel sees of the particles in front of it, whatever order they come and go in (docs/architecture.md §8.44).
// Shared by C++ and HLSL (the tests check it against numbers; the including code chooses the namespace).
//
// A particle is no sheet at one depth but fills a range of depths evenly, with its extinction and the light it gives
// off. Where ranges overlap, both are there at once, and what the eye gets is the integral over depth: going from front
// to back through the places where a range begins or ends, with the sums of what is there in between. It needs the
// ranges by where they begin, and does not care how those that begin together are ordered: two particles that pass each
// other blend over into the new order instead of popping, and one that sinks into a surface loses what is behind it bit
// by bit.
//
// A pixel is inside at most kBlendSlabs ranges at once here, which is exact. One more, and it becomes one with that
// which ends nearest to where it does, and ends where the two do on average: their light and their opacity are kept,
// only where along the view they lie is not quite (of 64 at once a mean error of half a percent, and no step a crossing
// particle takes above one).
#ifndef AIR_PARTICLE_BLEND_HLSLI
#define AIR_PARTICLE_BLEND_HLSLI

#include "air/renderer/shader/HlslCompat.h"

AIR_CONST uint kBlendSlabs = 5u;

struct ParticleBlend
{
    float3 light;             // what reaches the eye from in front of `depth`
    float transmittance;      // the share of the light from behind it that still does
    float depth;              // metres along the view: how far it has come
    float ends[kBlendSlabs];  // of the ranges it is in, in no order; not beyond `depth`: none is there
    float4 fill[kBlendSlabs]; // the light the range gives off per metre (rgb), its extinction per metre (a)
};

AIR_INLINE ParticleBlend ParticleBlendBegin()
{
    ParticleBlend b;
    b.light = float3(0.0f, 0.0f, 0.0f);
    b.transmittance = 1.0f;
    b.depth = 0.0f;
    AIR_UNROLL for (uint k = 0u; k < kBlendSlabs; ++k)
    {
        b.ends[k] = 0.0f;
        b.fill[k] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return b;
}

// On to `depth`, through the ranges it is in: to the next end of one each step.
AIR_INLINE void ParticleBlendTo(AIR_INOUT(ParticleBlend) b, float depth)
{
    for (uint step = 0u; step <= kBlendSlabs && b.depth < depth; ++step)
    {
        float end = depth;
        float4 fill = float4(0.0f, 0.0f, 0.0f, 0.0f);
        AIR_UNROLL for (uint k = 0u; k < kBlendSlabs; ++k)
        {
            if (b.ends[k] > b.depth)
            {
                end = min(end, b.ends[k]);
                fill = fill + b.fill[k];
            }
        }
        float way = end - b.depth;
        float tau = fill.w * way;
        float left = exp(-tau);
        float mean = tau > 1e-3f ? (1.0f - left) / tau : 1.0f - 0.5f * tau; // of the transmittance along it
        b.light = b.light + float3(fill.x, fill.y, fill.z) * (way * mean * b.transmittance);
        b.transmittance = b.transmittance * left;
        b.depth = end;
    }
}

// A particle that begins where the pixel has come to (ParticleBlendTo) and ends at `end`: `tau` its optical depth,
// `glow` the light it would give off in all if nothing dimmed it.
AIR_INLINE void ParticleBlendAdd(AIR_INOUT(ParticleBlend) b, float end, float tau, float3 glow)
{
    float way = max(end - b.depth, 1e-4f * (1.0f + b.depth));
    float4 fill = float4(glow, tau) * (1.0f / way);
    // The place of one that has ended, else of the one that ends nearest to where it does.
    uint place = 0u;
    float apart = 1e38f;
    float other = 0.0f; // that one's way from here,
    float4 its = fill;  // and what it holds
    AIR_UNROLL for (uint k = 0u; k < kBlendSlabs; ++k)
    {
        float left = b.ends[k] - b.depth;
        float far = left > 0.0f ? abs(left - way) : -1.0f;
        if (far < apart)
        {
            apart = far;
            place = k;
            other = left;
            its = b.fill[k];
        }
    }
    if (apart >= 0.0f)
    {
        // By how much there is of each, light and extinction.
        float mine = (fill.w + 0.333f * (fill.x + fill.y + fill.z)) * way + 1e-5f;
        float theirs = (its.w + 0.333f * (its.x + its.y + its.z)) * other + 1e-5f;
        float mean = (way * mine + other * theirs) / (mine + theirs);
        fill = (fill * way + its * other) * (1.0f / mean);
        way = mean;
    }
    AIR_UNROLL for (uint n = 0u; n < kBlendSlabs; ++n)
    {
        if (n == place)
        {
            b.ends[n] = b.depth + way;
            b.fill[n] = fill;
        }
    }
}

#endif
