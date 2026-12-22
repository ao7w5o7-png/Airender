// The ocean's foam and slope moments (docs/architecture.md §8.36): a thread per texel of a cascade's mip 0. The foam
// the texel held decays and the crests whose Jacobian falls below the cascade's threshold add to it (OceanFoam); the
// slopes' second moments go with it, so that the mips give their variance over a footprint. renderer::Ocean::StepFoam
// computes the same on the CPU.

#include "air/renderer/shader/OceanWhitecap.h"

[[vk::push_constant]] ConstantBuffer<OceanFoamConstants> g : register(b0);

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.resolution || id.y >= g.resolution)
    {
        return;
    }
    RWTexture2DArray<float4> displacement = ResourceDescriptorHeap[g.displacement];
    RWTexture2DArray<float4> derivatives = ResourceDescriptorHeap[g.derivatives];
    RWTexture2DArray<float4> shading = ResourceDescriptorHeap[g.shading];
    float4 s = derivatives[id];
    float jacobian = OceanJacobian(s.z, s.w, displacement[id].w);
    float previous = g.restart != 0u ? 0.0f : shading[id].w;
    float foam = OceanWhitecap(previous, jacobian, g.decay, g.threshold[id.z], g.rate[id.z], g.dt);
    shading[id] = float4(s.x * s.x, s.y * s.y, s.x * s.y, foam);
}
