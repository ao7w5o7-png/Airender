// The currents of running water as the GPU reads them (renderer::FlowMap, docs/architecture.md §8.43), shared by C++
// and HLSL: a raw buffer of a FlowHeader and the FlowTexels after it, x fastest.
#ifndef AIR_RENDERER_FLOW_SHARED_H
#define AIR_RENDERER_FLOW_SHARED_H

#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace hlsl;
#endif

struct FlowHeader
{
    float2 origin; // texel (0, 0)'s centre along x and z
    float cell;
    uint width;
    uint height;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct FlowTexel
{
    uint velocity; // half floats: m/s along x, along z in the high half
    uint state;    // the depth as a half float; bits 16 - 23 the waves' slope (kFlowMaxWaves at 255), 24 - 31 the foam
};

AIR_CONST uint kFlowHeaderBytes = 32u;
AIR_CONST uint kFlowTexelBytes = 8u;
AIR_CONST float kFlowMaxWaves = 0.5f;

#ifdef __cplusplus
static_assert(sizeof(FlowHeader) == kFlowHeaderBytes);
static_assert(sizeof(FlowTexel) == kFlowTexelBytes);
inline bool operator==(const FlowTexel& a, const FlowTexel& b)
{
    return a.velocity == b.velocity && a.state == b.state;
}
} // namespace air::gpu
#endif

#endif
