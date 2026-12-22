// The cells whose plants this frame chooses again (ForestScene.h), one thread per cell: those from whose camera at
// their last choice the camera has since moved as far as their slack, the least distance of any of their plants from
// one at which its level changes (none of them can change nearer). Forest.Select takes them. While the camera moves a
// cell waits until it has moved a share of the cell's distance too (ForestConstants::lag), so that the changes of a
// partition come together in fewer frames (a PTLAS build costs per partition it builds again): its plants change level
// that much later. A still camera takes every cell whose slack it passed, and so does one that asked for more than a
// frame has room for (it jumped) until that is done. The cells after the grid's are the chunks of the layers' plants,
// some empty; one whose plants just came, or go, is taken at once (Forest.Stream).

#include "ForestCommon.hlsli"

[numthreads(kForestThreads, 1, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    ForestInfo info = LoadForestInfo();
    uint cell = ForestThreadIndex(group, thread.x);
    if (cell >= info.cellCount)
    {
        return;
    }
    RWStructuredBuffer<uint2> ranges = ResourceDescriptorHeap[info.cellRanges];
    uint2 range = ranges[cell];
    if ((range.y & ~kForestCellLeaving) == 0u)
    {
        return;
    }
    RWByteAddressBuffer counters = ResourceDescriptorHeap[info.counters];
    RWStructuredBuffer<float4> cells = ResourceDescriptorHeap[info.cells];
    float4 last = cells[cell];
    float wait = last.w;
    bool asked = last.w <= 0.0f && counters.Load(kForestCountShort * 4u) != 0u; // (it may have been turned down)
    if (g.lag > 0.0f && last.w != kForestCellNew && !asked)
    {
        float2 centre = float2(info.gridX, info.gridZ) +
                        (float2(float(cell % info.cellSide), float(cell / info.cellSide)) + 0.5f) * info.cellSize;
        if (cell >= info.cellSide * info.cellSide)
        {
            StructuredBuffer<PlantData> plants = ResourceDescriptorHeap[info.plants];
            PlantData plant = plants[range.x]; // (its plants stand close to one another)
            centre = float2(plant.x, plant.z);
        }
        float distance = max(length(centre - g.eye.xz) - 0.7072f * info.cellSize, 0.0f);
        wait = max(wait, min(g.lag * distance, kForestMaxLag));
    }
    if (length(g.eye - last.xyz) < wait - kForestSlackMargin)
    {
        return;
    }
    RWStructuredBuffer<uint> list = ResourceDescriptorHeap[info.cellList];
    uint at;
    counters.InterlockedAdd(kForestCountCells * 4u, 1u, at);
    list[at] = cell;
}
