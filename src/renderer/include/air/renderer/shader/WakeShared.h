// Local dispersive wake on top of the spectral sea, shared with the CPU tests.
#ifndef AIR_RENDERER_WAKE_SHARED_H
#define AIR_RENDERER_WAKE_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kWakeSize = 384u;
AIR_CONST uint kWakeDetailSize = 512u;
AIR_CONST uint kWakeGroup = 16u;
AIR_CONST uint kWakeRadius = 7u;
AIR_CONST float kWakeMaxCourant = 0.55f;
AIR_CONST uint kWakeBake = 2u;

struct WakeConstants
{
    uint history;
    uint outputField;
    uint reset;
    uint floats;
    float2 scroll;  // new centre minus old centre in whole cells
    float2 source;  // hull centre relative to the grid centre in metres
    float2 bow;
    float2 drift;
    float cell;
    float hull;
    float speed;
    float advance;  // signed along the bow
    float dt;
    float courant;  // wave speed * dt / cell
    float drag;
    float drain;
    float phase;
    float impact;
    float slip;
    uint airHistory;
    uint airOutput;
    float2 trim; // vertical components of the hull's forward and starboard axes
    uint substep;
};

// A layer of entrained air lifts the broken surface. Compress the extremes in
// the two propeller cores, where the linear wave approximation stops applying.
AIR_INLINE float WakeHeight(float4 state)
{
    float agitation = saturate(0.5f * (state.x * state.x + state.y * state.y) + abs(state.z));
    float lift = 0.24f * state.z + (0.014f + 0.063f * agitation) * state.w;
    return lift / sqrt(1.0f + 9.0f * lift * lift);
}

// Two separable tent filters approximate the fall in phase speed with increasing
// wavenumber. Each tent is the autocorrelation of a box, so the response stays
// non-negative. The weights sum to one for a flat surface. No extra frame of lag.
AIR_INLINE float2 WakeWeight(uint radius)
{
    return float2(max(4.f - float(radius), 0.f) / 16.f, max(8.f - float(radius), 0.f) / 64.f);
}

AIR_INLINE float WakePressure(float height, float2 bands)
{
    return 0.095f * height + 0.24f * bands.x + 0.665f * bands.y;
}

// Pressure drives the staggered face velocities. Substitute their differences
// into continuity, retaining the unfiltered height for short-wave damping.
// Neighbour pressures are ordered left, right, down, up.
AIR_INLINE float3 WakeWave(float4 s, float4 left, float4 right, float4 down, float4 up, float pressure,
                           float4 neighbours, float k, float drag)
{
    float u = drag * s.x - k * (neighbours.y - pressure);
    float v = drag * s.y - k * (neighbours.w - pressure);
    float div = s.x - left.x + s.y - down.y;
    float lapP = neighbours.x + neighbours.y + neighbours.z + neighbours.w - 4.0f * pressure;
    float lap = left.z + right.z + down.z + up.z - 4.0f * s.z;
    float height = s.z - k * drag * div + k * k * lapP + 0.052f * k * lap;
    return float3(u, v, height * drag);
}

#ifdef __cplusplus
static_assert(sizeof(WakeConstants) == 112);
static_assert(kWakeSize % kWakeGroup == 0 && kWakeDetailSize % kWakeGroup == 0);
} // namespace air::gpu
#endif
#endif
