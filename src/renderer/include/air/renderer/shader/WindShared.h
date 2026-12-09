// The wind near the ground (renderer::Wind, docs/architecture.md §8.28) as WindField.hlsli evaluates it, on the
// GPU and the CPU alike. Shared by C++ and HLSL.
#ifndef AIR_RENDERER_WIND_SHARED_H
#define AIR_RENDERER_WIND_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kWindEddyModes = 12u;
AIR_CONST uint kWindGustModes = 4u;

// One Fourier mode of the eddies: a plane wave of velocity whose amplitude is perpendicular to its wave vector,
// so that their sum is divergence-free, as air at these speeds is.
struct WindMode
{
    float3 wave;      // wave vector, radians per metre
    float phase;      // radians, this frame's (the wave drifts with the mean wind and churns)
    float3 amplitude; // perpendicular to `wave`, relative to the gusting mean speed times WindData::turbulence
    float pad0;
};

struct WindData
{
    float3 mean;           // m/s at referenceHeight above the ground, horizontal
    float speed;           // |mean|; 0: calm (no gusts, no eddies)
    float referenceHeight; // metres
    float roughness;       // metres: the length of the logarithmic profile's roughness
    float minimumProfile;  // the profile's least factor of the mean speed, in the air among the leaves
    float gustiness;       // the gusts' spread of the speed, relative to the mean
    float turbulence;      // the eddies' speeds relative to the gusting mean
    float pad0;
    float pad1;
    float pad2;
    WindMode eddies[kWindEddyModes];
    // Long waves of speed: per mode its wave vector along x and z (radians per metre), this frame's phase and
    // its weight (the weights' squares add up to 2, so the sum's spread is 1).
    float4 gusts[kWindGustModes];
};

#ifdef __cplusplus
static_assert(sizeof(WindMode) == 32);
static_assert(sizeof(WindData) == 48 + 32 * kWindEddyModes + 16 * kWindGustModes);
} // namespace air::gpu
#endif

#endif
