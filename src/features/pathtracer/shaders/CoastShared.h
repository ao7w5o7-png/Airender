#pragma once

#include "air/renderer/shader/CoastParameters.h"
#include "air/renderer/shader/HlslCompat.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
using air::coast::CoastParameters;
#endif
struct CoastFrame
{
    uint width, height;
    float ambient, direct;
    uint depth, layer, output, mirror;
    float4 eyeTime, forward, right, up, air, storm;
    CoastParameters model;
};

struct CoastPush
{
    uint buffer, offset;
};
#ifdef __cplusplus
static_assert(sizeof(CoastFrame) == 308);
static_assert(sizeof(CoastPush) == 8);
} // namespace air::pt::gpu
#endif
