// The hybrid frame's first surfaces under real-time volumes (AIR_PT_VOLUME_SHADOWS): the sun reaches them through the
// volumes' moment shadow maps, as in PathTracerVolumeShadows.hlsl.

#define AIR_PT_VOLUME_SHADOWS 1
#include "HybridSurfaces.hlsli"

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    SurfacePass(pixel);
}
