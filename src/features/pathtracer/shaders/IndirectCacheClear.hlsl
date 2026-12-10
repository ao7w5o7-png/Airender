// Empties the world radiance cache (WorldCache.hlsli): every slot's key, light and sums. Only when it starts afresh
// (its first frame, a new scene: GpuScene::version, a new size). One thread per slot.
//   IndirectConstants: cacheKeys, cacheCells (RWStructuredBuffer<CacheCell>), cacheSums.

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"

[[vk::push_constant]] ConstantBuffer<IndirectConstants> g : register(b0);

[numthreads(kCacheUpdateGroup, 1, 1)]
void Main(uint slot : SV_DispatchThreadID)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.indirectData];
    IndirectFrame q = data.Load<IndirectFrame>(g.indirectOffset);
    if (slot >= q.buckets * kCacheBucketSlots)
    {
        return;
    }
    RWByteAddressBuffer keys = ResourceDescriptorHeap[g.cacheKeys];
    RWStructuredBuffer<CacheCell> cells = ResourceDescriptorHeap[g.cacheCells];
    RWByteAddressBuffer sums = ResourceDescriptorHeap[g.cacheSums];
    keys.Store2(slot * 8u, uint2(0u, 0u));
    cells[slot] = (CacheCell)0;
    for (uint part = 0u; part < kCacheSumBytes / 16u; ++part)
    {
        sums.Store4(slot * kCacheSumBytes + part * 16u, uint4(0u, 0u, 0u, 0u));
    }
}
