// The frame's start (ForestScene.h): the counters a frame counts afresh, and the WriteInstance arguments the CPU wrote
// for it (a terrain's in the frames that built its BLAS again), first in the arguments and reserved.

#include "ForestCommon.hlsli"

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ForestInfo info = LoadForestInfo();
    RWByteAddressBuffer writes = ResourceDescriptorHeap[info.writes];
    if (id.x < g.fixedCount)
    {
        ByteAddressBuffer fixed = ResourceDescriptorHeap[g.fixed];
        uint offset = id.x * kForestWriteBytes;
        for (uint word = 0u; word < kForestWriteBytes; word += 8u)
        {
            writes.Store2(offset + word, fixed.Load2(g.fixedOffset + offset + word));
        }
    }
    if (id.x == 0u)
    {
        RWByteAddressBuffer counters = ResourceDescriptorHeap[info.counters];
        RWByteAddressBuffer ops = ResourceDescriptorHeap[info.ops];
        bool overflow = false;
        for (uint c = 0u; c < kForestRequestClasses; ++c)
        {
            overflow = overflow || counters.Load((kForestCountRequests + c) * 4u) > info.maxRequests;
            counters.Store((kForestCountRequests + c) * 4u, 0u);
        }
        counters.Store(kForestCountShort * 4u, overflow || counters.Load(kForestCountFailed * 4u) != 0u ? 1u : 0u);
        counters.Store(kForestCountReserved * 4u, g.fixedCount);
        counters.Store(kForestCountFailed * 4u, 0u);
        counters.Store(kForestCountCells * 4u, 0u);
        counters.Store(kForestCountPosed * 4u, 0u);
        ops.Store(4u, g.fixedCount); // the WriteInstance entry's argument count
    }
}
