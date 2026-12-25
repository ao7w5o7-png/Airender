// air-shader-target: ps_6_6
// The sun's shadow maps of clustered instances' clusters of cutout materials (PrimaryRaster): depth only, holes where
// the cutout test (Cutout.hlsli) opens them, as the shadow rays see them.

#include "RasterAccess.hlsli"

// RasterClusters.hlsli's outputs, in their order: the triangle's texture coordinates and material, so that the test
// reads no cluster data (the geometry pool is not in a pixel shader's state).
struct RasterClusterCutoutInput
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint instance : INSTANCE;
    nointerpolation uint primitive : PRIMITIVE;
    nointerpolation uint material : MATERIAL;
    float3 barycentrics : SV_Barycentrics; // a plant card's micromap's (the mesh's corner order)
};

void Main(RasterClusterCutoutInput input)
{
    if (MaterialCutsOut(g.textureSets, input.material, input.uv, input.barycentrics.yz))
    {
        discard;
    }
}
