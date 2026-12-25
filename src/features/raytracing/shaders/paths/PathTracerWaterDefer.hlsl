// air-shader-target: lib_6_6
// The water kernel that leaves its reflection paths to PathTracer.WaterBranch (AIR_PT_WATER with AIR_PT_WATER_DEFER,
// docs/architecture.md §8.37): RaytracerPasses.cpp uses it with RaytracerSettings::waterBranchPass.

#define AIR_PT_WATER 1
#define AIR_PT_WATER_DEFER 1
#include "PathTracerKernel.hlsli"
