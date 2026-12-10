// The hybrid frame's first surfaces with the neural parts (AIR_PT_NEURAL: neural texture sets decoded on sample, the
// clear coats' random walk and network, subsurface scattering), for the scenes the trace's neural kernels shade.

#define AIR_PT_NEURAL 1
#include "HybridSurfaces.hlsli"

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    SurfacePass(pixel);
}
