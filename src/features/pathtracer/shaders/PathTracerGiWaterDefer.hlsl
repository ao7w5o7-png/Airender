// air-shader-target: lib_6_6
// The water kernel recording ReSTIR GI's candidates that leaves its reflection paths to PathTracer.WaterBranch
// (AIR_PT_WATER, AIR_PT_RESTIR_GI and AIR_PT_WATER_DEFER, docs/architecture.md §8.37).

#define AIR_PT_RESTIR_GI 1
#define AIR_PT_WATER 1
#define AIR_PT_WATER_DEFER 1
#include "PathTracerKernel.hlsli"
