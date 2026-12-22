#include "air/renderer/shader/GpuParticleShared.h"

[[vk::push_constant]] ConstantBuffer<ParticleConstants> g : register(b0);

[numthreads(128, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer arena = ResourceDescriptorHeap[g.arena];
    if (id.x == 0)
        arena.Store4(0, uint4(0, 1, 1, 0));
    if (id.x < g.tiles)
        arena.Store(ParticleHeads() + id.x * 4, 0);
}
