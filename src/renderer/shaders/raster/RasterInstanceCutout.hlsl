// air-shader-target: ps_6_6
// The sun's shadow maps of mesh instances with cutout materials (PrimaryRaster): depth only, holes where the
// cutout test (Cutout.hlsli) opens them, as the shadow rays see them.

#include "RasterAccess.hlsli"

void Main(float4 position : SV_Position, nointerpolation uint instance : INSTANCE, uint primitive : SV_PrimitiveID,
          float3 barycentrics : SV_Barycentrics)
{
    if (AlphaCutsOut(g.textureSets, instance - 1u, primitive, barycentrics.yz))
    {
        discard;
    }
}
