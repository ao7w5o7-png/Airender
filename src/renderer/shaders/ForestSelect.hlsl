// Each plant's level for this frame's camera (ForestScene.h), for the plants of the cells Forest.Cells listed, a group
// a cell in turn: its model's last level whose distance (times the plant's scale) its centre lies beyond, the next one
// past the forest's full detail, none beyond its radius (renderer::ChooseForestLevel on the CPU). A plant whose
// level changed asks for it: a request, which the allocation grants or turns down (it asks again next frame), among
// those of its class (PlantRequestClass: the nearest are granted first); past the frame's requests it waits a frame.
// The plants of a chunk given up (Forest.Stream) ask for none. The cell keeps where the camera is and its slack: the
// least distance of its plants from one at which their level changes (none while one of them asks: it is chosen again
// next frame).

#include "ForestCommon.hlsli"

groupshared uint gSlack; // a float's bits (positive: they order as the floats)

[numthreads(kForestThreads, 1, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    ForestInfo info = LoadForestInfo();
    RWByteAddressBuffer counters = ResourceDescriptorHeap[info.counters];
    RWStructuredBuffer<uint> list = ResourceDescriptorHeap[info.cellList];
    RWStructuredBuffer<uint2> ranges = ResourceDescriptorHeap[info.cellRanges];
    RWStructuredBuffer<float4> cells = ResourceDescriptorHeap[info.cells];
    StructuredBuffer<PlantData> plants = ResourceDescriptorHeap[info.plants];
    StructuredBuffer<PlantModelData> models = ResourceDescriptorHeap[info.models];
    StructuredBuffer<PlantLevelData> levels = ResourceDescriptorHeap[info.levels];
    RWStructuredBuffer<uint> state = ResourceDescriptorHeap[info.state];
    RWStructuredBuffer<uint2> requests = ResourceDescriptorHeap[info.requests];
    uint count = counters.Load(kForestCountCells * 4u);
    for (uint i = group.x; i < count; i += kForestSelectGroups)
    {
        uint cell = list[i];
        uint2 range = ranges[cell];
        bool leaving = (range.y & kForestCellLeaving) != 0u;
        range.y &= ~kForestCellLeaving;
        if (thread.x == 0u)
        {
            gSlack = asuint(1.0e30f);
        }
        GroupMemoryBarrierWithGroupSync();
        float slack = 1.0e30f;
        for (uint k = thread.x; k < range.y; k += kForestThreads)
        {
            uint p = range.x + k;
            PlantData plant = plants[p];
            PlantModelData model = models[plant.model];
            uint seed = PlantSeed(plant.x, plant.z);
            float scale = PlantScale(seed);
            float radius = PlantRadius(model.radius, seed);
            float d2 = PlantCentreDistance2(plant, model.height, scale, g.eye);
            float d = sqrt(d2);
            uint level = kForestNone;
            float mine = abs(d - radius); // (infinite with an infinite radius)
            uint k0 = 0u;
            for (uint j = 1u; j < model.levelCount; ++j)
            {
                float t = levels[model.firstLevel + j].distance * scale;
                k0 = d2 >= t * t ? j : k0;
                mine = min(mine, abs(d - t));
            }
            bool forced = model.levelCount > 1u && (levels[model.firstLevel + 1u].flags & kForestLevelBounds) == 0u;
            if (forced)
            {
                mine = min(mine, abs(d - info.fullDetail));
            }
            if (!(d2 > radius * radius))
            {
                if (k0 == 0u && d2 > info.fullDetail * info.fullDetail && forced)
                {
                    k0 = 1u;
                }
                level = model.firstLevel + k0;
            }
            if (leaving)
            {
                level = kForestNone;
                mine = 1.0e30f;
            }
            if (state[p] != level)
            {
                mine = 0.0f;
                uint kind = level == kForestNone ? kForestRequestClasses - 1u : PlantRequestClass(d2);
                uint r;
                counters.InterlockedAdd((kForestCountRequests + kind) * 4u, 1u, r);
                if (r < info.maxRequests)
                {
                    requests[kind * info.maxRequests + r] = uint2(p, level);
                }
            }
            slack = min(slack, mine);
        }
        InterlockedMin(gSlack, asuint(max(slack, 0.0f)));
        GroupMemoryBarrierWithGroupSync();
        if (thread.x == 0u)
        {
            cells[cell] = float4(g.eye, asfloat(gSlack));
        }
        GroupMemoryBarrierWithGroupSync(); // (gSlack is set again for the next cell)
    }
}
