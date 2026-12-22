// The frame's end (ForestScene.h): the PTLAS's operation entry over the WriteInstance arguments the frame wrote (the
// changes' and the instances the wind moved), and the free list's limit for the next frame (the slots freed in this one
// may be taken from then on). One entry over all of them: DXR takes at most one of a type a build. With an entry each,
// the frames of a camera moving in the wind, whose both held arguments, lost instances (trees vanished) and hung the
// GPU.

#include "ForestCommon.hlsli"

[numthreads(1, 1, 1)]
void Main()
{
    ForestInfo info = LoadForestInfo();
    RWByteAddressBuffer counters = ResourceDescriptorHeap[info.counters];
    RWByteAddressBuffer ops = ResourceDescriptorHeap[info.ops];
    counters.Store(kForestCountLimit * 4u, counters.Load(kForestCountTail * 4u));
    ops.Store(0u, 0u); // WriteInstance (its argument count, word 1, as the passes counted them)
    ops.Store4(8u, uint4(info.writesLow, info.writesHigh, kForestWriteBytes, 0u));
    ops.Store(24u, 1u); // the entries
}
