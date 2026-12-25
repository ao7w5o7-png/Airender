// air-shader-target: lib_6_6
// PathTracerGi.hlsl with coats and subsurface scattering (AIR_PT_LAYERED, see PathTracerLayered.hlsl).

#define AIR_PT_RESTIR_GI 1
#define AIR_PT_LAYERED 1
#include "PathTracerKernel.hlsli"
