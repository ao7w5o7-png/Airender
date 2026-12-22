// The chunks of the layers' plants that take others this frame, or give theirs up (ForestScene.h, ForestNear.h), a
// thread per place of theirs. The plants that came are written, and their cell is chosen this frame. Those of a chunk
// given up are to lose their levels as fast as the frames have room for it (Forest.Select asks for it): the chunk takes
// others once the CPU has read back that none of its plants has a level any more (ForestInfo::chunkLive), and no slot
// names them.

#include "ForestCommon.hlsli"

[numthreads(kForestThreads, 1, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint id = ForestThreadIndex(group, thread.x);
    uint at = id / kForestChunkPlants;
    uint k = id % kForestChunkPlants;
    if (at >= g.changeCount)
    {
        return;
    }
    ForestInfo info = LoadForestInfo();
    ByteAddressBuffer changes = ResourceDescriptorHeap[g.changes];
    uint4 change = changes.Load4(g.changesOffset + at * 16u); // ForestChunkChange
    uint first = info.nearPlants + change.x * kForestChunkPlants;
    if (k < change.y)
    {
        RWStructuredBuffer<PlantData> plants = ResourceDescriptorHeap[info.plantsWritten];
        uint4 words = changes.Load4(g.changesOffset + (g.changeCount + change.z + k) * 16u);
        PlantData plant;
        plant.x = asfloat(words.x);
        plant.y = asfloat(words.y);
        plant.z = asfloat(words.z);
        plant.model = words.w;
        plants[first + k] = plant;
    }
    if (k == 0u)
    {
        RWStructuredBuffer<uint2> ranges = ResourceDescriptorHeap[info.cellRanges];
        RWStructuredBuffer<float4> cells = ResourceDescriptorHeap[info.cells];
        uint cell = info.cellSide * info.cellSide + change.x;
        ranges[cell] = change.y > 0u ? uint2(first, change.y) : ranges[cell] | uint2(0u, kForestCellLeaving);
        cells[cell] = float4(g.eye, kForestCellNew);
    }
}
