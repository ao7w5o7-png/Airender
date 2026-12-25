// air-shader-target: lib_6_6
// The path tracer for scenes whose particles shade the sun (docs/architecture.md §8.44), with coats, subsurface
// scattering and panes of glass. A variant of its own because the lookup costs the plain kernel 7% even where there is
// nothing to find; RaytracerPasses.cpp uses it while there are such shadows.
#define AIR_PT_PARTICLE_SHADE 1
#define AIR_PT_LAYERED 1
#define AIR_PT_THIN_GLASS 1
#include "PathTracerKernel.hlsli"
