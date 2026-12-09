// air-shader-target: ps_6_6
// The visibility buffer of clustered instances' clusters of cutout materials (PrimaryRaster): the ids
// RasterClusters.hlsl gave the triangle, where the cutout test (Cutout.hlsli) leaves it solid, as the camera ray
// would see it.

#include "RasterAccess.hlsli"

// RasterClusters.hlsl's outputs, in their order: the triangle's texture coordinates and material, so that the test
// reads no cluster data (the geometry pool is not in a pixel shader's state).
struct RasterClusterCutoutInput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint instance : INSTANCE;
    nointerpolation uint primitive : PRIMITIVE;
    nointerpolation uint material : MATERIAL;
};

uint2 Main(RasterClusterCutoutInput input) : SV_Target0
{
    if (MaterialCutsOut(g.textureSets, input.material, input.uv))
    {
        discard;
    }
    return uint2(input.instance, input.primitive);
}
