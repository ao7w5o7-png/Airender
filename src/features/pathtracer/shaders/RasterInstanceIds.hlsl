// air-shader-target: ps_6_6
// The visibility buffer of mesh instances (PrimaryRaster): which triangle covers the pixel centre, where the
// cutout test (Cutout.hlsli) leaves it solid, as the camera ray would see it.

#include "RasterAccess.hlsli"

uint2 Main(float4 position : SV_Position, nointerpolation uint instance : INSTANCE, uint primitive : SV_PrimitiveID,
           float3 barycentrics : SV_Barycentrics) : SV_Target0
{
    if (AlphaCutsOut(g.textureSets, instance - 1u, primitive, barycentrics.yz))
    {
        discard;
    }
    return uint2(instance, primitive);
}
