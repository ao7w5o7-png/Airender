// The hybrid frame's first surfaces (HybridSurfaces.hlsli): the plain variant, as PathTracer.hlsl shades.

#include "HybridSurfaces.hlsli"

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    SurfacePass(pixel);
}
