// Fills a buffer of uints (StructuredBuffer<uint>) with one value: the clustered geometry's per-frame
// counters and bits.

#include "air/renderer/shader/ClusterShared.h"

[[vk::push_constant]] ConstantBuffer<ClusterClearConstants> g : register(b0);

[numthreads(256, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g.words)
    {
        return;
    }
    RWStructuredBuffer<uint> buffer = ResourceDescriptorHeap[g.buffer];
    buffer[id.x] = g.value;
}
