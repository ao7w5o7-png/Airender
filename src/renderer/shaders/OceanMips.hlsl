// The mips of the ocean's fields (docs/architecture.md §8.36): mip level + 1 of the displacement, the derivatives and
// the shading from mip level, the mean of 2 x 2 texels (in the CPU's order: renderer::Ocean's mips are the same), a
// thread per texel of the smaller mip, z the cascade.

#include "air/renderer/shader/OceanShared.h"

[[vk::push_constant]] ConstantBuffer<OceanMipConstants> g : register(b0);

void Reduce(uint source, uint destination, uint3 id)
{
    RWTexture2DArray<float4> from = ResourceDescriptorHeap[source];
    RWTexture2DArray<float4> to = ResourceDescriptorHeap[destination];
    uint3 s = uint3(id.x * 2u, id.y * 2u, id.z);
    float4 a = from[s];
    float4 b = from[s + uint3(1u, 0u, 0u)];
    float4 c = from[s + uint3(0u, 1u, 0u)];
    float4 d = from[s + uint3(1u, 1u, 0u)];
    to[id] = (a + b + c + d) * 0.25f;
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.size || id.y >= g.size)
    {
        return;
    }
    Reduce(g.source0, g.destination0, id);
    Reduce(g.source1, g.destination1, id);
    Reduce(g.source2, g.destination2, id);
}
