// air-shader-target: cs_6_6
// PathTracer.Indirect.Continue for the sample reuse (HybridIndirectSettings::reuse, docs/architecture.md §8.35): the
// continuations' light into the samples IndirectGiSamples.hlsl wrote (IndirectContinue.hlsli, AIR_PT_INDIRECT_SAMPLES).

#define AIR_PT_INDIRECT_SAMPLES 1
#include "IndirectContinue.hlsli"
