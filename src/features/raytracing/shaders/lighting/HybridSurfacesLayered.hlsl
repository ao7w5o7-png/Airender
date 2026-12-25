// First surfaces for hybrid scenes with clear coats or subsurface scattering.

#define AIR_PT_LAYERED 1
#include "HybridSurfaces.hlsli"

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    SurfacePass(pixel);
}
