// air-shader-target: cs_6_6
// Keep page translation out of the dense camera march's inner loop.
#define AIR_CLOUD_DIRECT_BASE 1
#include "CloudMarchKernel.hlsli"
