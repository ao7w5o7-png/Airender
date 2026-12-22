// Evolution of the breaking film, shared by OceanFoam.hlsl and the CPU fields.
#ifndef AIR_RENDERER_OCEAN_WHITE_CAP_H
#define AIR_RENDERER_OCEAN_WHITE_CAP_H

#include "air/renderer/shader/OceanShared.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_INLINE float OceanWhitecap(float previous, float jacobian, float decay, float threshold, float rate, float dt)
{
    // A dense breaking crest keeps its calibrated lifetime. As the residual
    // thins, horizontal expansion tears openings in the film. Blend towards
    // twice the drainage rate, using the same time step even under a hitch.
    float thin = saturate(1.0f - 2.0f * previous);
    float stretch = saturate((jacobian - 1.0f) * 5.0f);
    float retention = decay * (1.0f - thin * stretch * (1.0f - decay));
    return OceanFoam(previous, jacobian, retention, threshold, rate, dt);
}

#ifdef __cplusplus
} // namespace air::gpu
#endif
#endif
