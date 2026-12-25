// air-shader-target: lib_6_6
// The path tracer for every DXR 1.1 GPU. PathTracerSer.hlsl is the same kernel with shader
// execution reordering; RaytracerPasses.cpp chooses at runtime.

#define AIR_PT_THIN_GLASS 1
#include "PathTracerKernel.hlsli"
