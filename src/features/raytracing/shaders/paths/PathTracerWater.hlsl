// air-shader-target: lib_6_6
// The path tracer for scenes with water materials (AIR_PT_WATER, docs/architecture.md §8.37): the plain kernel with
// water's interface and medium. A variant of its own so that scenes without water keep the plain kernel's registers;
// RaytracerPasses.cpp uses it whenever the scene has water. Real-time frames leave the reflection paths to a pass of
// their own (PathTracerWaterDefer.hlsl): this one traces the references, so it can afford the particles' shadows.

#define AIR_PT_WATER 1
#define AIR_PT_PARTICLE_SHADE 1
#include "PathTracerKernel.hlsli"
