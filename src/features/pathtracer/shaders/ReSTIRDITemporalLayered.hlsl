// ReSTIR DI's temporal pass for scenes with coated materials: their coats evaluated as the trace's layered kernels
// evaluate them (AIR_PT_LAYERED, see PathTracerLayered.hlsl).

#define AIR_PT_LAYERED 1
#include "ReSTIRDI.hlsli"

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    TemporalPass(pixel);
}
