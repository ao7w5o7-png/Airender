// air-shader-target: ps_6_6
// The visibility buffer of clustered instances' clusters (PrimaryRaster) where the scene has cutouts, and of cutout
// meshlets: the ids RasterClusters.hlsli gave the triangle, where the cutout test (Cutout.hlsli) leaves a cutout's
// solid, as the camera ray would see it. (The camera's draws take clusters of every material: the others' triangles
// carry no material, kInvalidIndex.)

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

uint2 Main(RasterClusterCutoutInput input) : SV_Target0
{
    if (input.material != kInvalidIndex && MaterialCutsOut(g.textureSets, input.material, input.uv, input.barycentrics.yz))
    {
        discard;
    }
    return uint2(input.instance, input.primitive);
}
