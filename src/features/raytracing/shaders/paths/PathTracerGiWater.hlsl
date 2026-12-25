// air-shader-target: lib_6_6
// The water kernel recording ReSTIR GI's candidates (AIR_PT_WATER with AIR_PT_RESTIR_GI, docs/architecture.md §8.37,
// §8.8): RaytracerPasses.cpp uses it when ReSTIR GI runs in a scene with water materials.

#define AIR_PT_RESTIR_GI 1
#define AIR_PT_WATER 1
#include "PathTracerKernel.hlsli"
