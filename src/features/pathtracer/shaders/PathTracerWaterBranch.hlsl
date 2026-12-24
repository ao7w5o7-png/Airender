// air-shader-target: cs_6_6
// PathTracer.WaterBranch (docs/architecture.md §8.37): the reflection paths the trace's water kernel left
// (AIR_PT_WATER_DEFER), one thread each, their light added to their pixels' samples. A compute shader: its count is
// on the GPU (DispatchIndirect), and the kernel's rays are inline queries anyway.

#define AIR_PT_WATER 1
#define AIR_PT_WATER_BRANCH 1
#define AIR_PT_COMPUTE 1
#define AIR_PT_GRASS 0 // its paths start at the water: no camera ray that shows the raster grass (0.6 ms of the sea's)
#include "PathTracerKernel.hlsli"
