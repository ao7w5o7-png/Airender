// air-shader-target: ps_6_6
// The visibility buffer of the raster grass (GrassBlades.hlsl, GrassPlants.hlsl): the ids they gave the triangle.
// Not RasterClusterIds.hlsl, though it would do the same: a driver's pipeline library (seen with NVIDIA's 621.47) keeps
// one compiled variant of a pixel shader for all pipelines that use it, laid out for one mesh shader's outputs. Loaded
// from there, the ids of a mesh shader with other outputs read 0.
#include "air/renderer/shader/GrassShared.h"

struct GrassIdsInput
{
    float4 position : SV_Position;
    nointerpolation uint instance : INSTANCE;
    nointerpolation uint primitive : PRIMITIVE;
};

uint2 Main(GrassIdsInput input) : SV_Target0
{
    return uint2(kGrassHitBit | input.instance, input.primitive);
}
