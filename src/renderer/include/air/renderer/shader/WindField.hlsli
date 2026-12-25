// The wind at a point (WindShared.h, docs/architecture.md §8.28): a mean wind whose speed grows with the height
// above the ground (a logarithmic profile, never below a share of it among the leaves), gusts (long waves of
// speed) and eddies (a sum of Fourier modes whose velocities are perpendicular to their wave vectors: a
// divergence-free flow). The modes' phases drift with the mean wind and churn over time, which the CPU
// accumulates (renderer::WindClock), so that their patterns move with the air and a change of the wind never
// makes them jump. Shared by C++ and HLSL.
#ifndef AIR_RENDERER_WIND_FIELD_HLSLI
#define AIR_RENDERER_WIND_FIELD_HLSLI

#include "air/renderer/shader/WindShared.h"

// The share of the mean speed at `height` metres above the ground.
AIR_INLINE float WindProfile(WindData w, float height)
{
    float h = max(height, w.roughness * 1.5f);
    float profile = log(h / w.roughness) / log(w.referenceHeight / w.roughness);
    return clamp(profile, w.minimumProfile, 1.8f);
}

// The gusts' factor of the speed at p: 1 + gustiness x a sum of travelling waves of spread 1, never below 0.1.
AIR_INLINE float WindGust(WindData w, float3 p)
{
    float g = 0.0f;
    AIR_UNROLL
    for (uint i = 0u; i < kWindGustModes; ++i)
    {
        float4 m = w.gusts[i];
        g += m.w * cos(m.x * p.x + m.y * p.z + m.z);
    }
    return max(1.0f + w.gustiness * g, 0.1f);
}

// The eddies at p, before their scale: a field of spread 1.
AIR_INLINE float3 WindEddies(WindData w, float3 p)
{
    float3 eddy = float3(0.0f, 0.0f, 0.0f);
    AIR_UNROLL
    for (uint i = 0u; i < kWindEddyModes; ++i)
    {
        WindMode m = w.eddies[i];
        eddy = eddy + m.amplitude * cos(dot(m.wave, p) + m.phase);
    }
    return eddy;
}

// The air's velocity at p, `height` metres above the ground below it, in a gust of this factor (m/s). Near the ground
// the eddies move up and down half as fast as along it (as measured over open ground), and they cannot blow through it:
// their vertical part fades within half a metre of it.
AIR_INLINE float3 WindInGust(WindData w, float3 p, float height, float gust)
{
    float3 eddy = WindEddies(w, p);
    eddy.y *= 0.5f * saturate(height * 2.0f);
    return (w.mean + eddy * (w.speed * w.turbulence)) * (gust * WindProfile(w, height));
}

AIR_INLINE float3 WindVelocity(WindData w, float3 p, float height)
{
    if (w.speed <= 0.0f)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return WindInGust(w, p, height, WindGust(w, p));
}

#endif
