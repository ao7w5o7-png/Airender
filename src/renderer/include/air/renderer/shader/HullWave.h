#ifndef AIR_RENDERER_HULL_WAVE_H
#define AIR_RENDERER_HULL_WAVE_H
#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

// A crest with a drawdown on each face. The derivative of x*(1-x*x)^3
// integrates to zero, so translating the footprint cannot leave a raised shelf.
AIR_INLINE float HullSection(float x)
{
    float t = saturate(1.f - x * x);
    return t * t * (7.f * t - 6.f);
}

// Emit outward travelling packets. Match the normal velocity to the surface
// displacement in solver units. A pressure release at the stern leaves a
// second, wider front whose phase separates from the shoulder in a turn.
AIR_INLINE float HullPacket(float front, float across, float entry, float planing, float load)
{
    float x = abs(across);
    float shoulder = saturate(1.f - (front - entry) * (front - entry) / 2.56f);
    float transom = saturate(1.f - (front + 2.32f) * (front + 2.32f) / 1.69f);
    float bow = HullSection((x - (1.48f - .24f * (front - entry))) / 1.14f);
    float aft = HullSection((x - (1.64f - .17f * (front + 2.32f))) / 1.36f);
    return load * ((.69f - .16f * planing) * shoulder * shoulder * bow +
                   (.26f + .22f * planing) * transom * transom * aft);
}
#ifdef __cplusplus
} // namespace air::gpu
#endif
#endif
