// The sea's fields read back for the GPU check (renderer::CheckOcean, aircli ocean-check): every texel of one mip of
// every cascade, in the CPU twin's layout (Ocean::Displacement, Ocean::Derivatives).

#include "air/renderer/shader/OceanShared.h"

[[vk::push_constant]] ConstantBuffer<OceanCheckConstants> g : register(b0);

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    uint size = g.resolution >> g.mip;
    if (id.x >= size || id.y >= size)
    {
        return;
    }
    Texture2DArray<float4> field = ResourceDescriptorHeap[g.field];
    RWByteAddressBuffer output = ResourceDescriptorHeap[g.output];
    uint index = id.z * g.cascadeTexels + g.mipOffset + id.y * size + id.x;
    output.Store4(index * 16u, asuint(field.Load(int4(id.xy, id.z, g.mip))));
}
