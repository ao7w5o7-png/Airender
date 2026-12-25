// air-shader-target: lib_6_6
// The trace variant for scenes with clear coats or subsurface scattering.
// Keeping these models separate reduces the cost of the plain kernel.

#define AIR_PT_LAYERED 1
#define AIR_PT_THIN_GLASS 1
#include "PathTracerKernel.hlsli"
