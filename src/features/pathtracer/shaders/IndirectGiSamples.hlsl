// air-shader-target: cs_6_6
// PathTracer.Indirect.Gi for the sample reuse (HybridIndirectSettings::reuse, docs/architecture.md §8.35): each traced
// pixel's sample instead of its light (IndirectGi.hlsli, AIR_PT_INDIRECT_SAMPLES).

#define AIR_PT_INDIRECT_SAMPLES 1
#include "IndirectGi.hlsli"
