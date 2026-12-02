// Probe GI: the dispatch of VoxelLight.hlsl when it lights new surface voxels too (one thread a cascade): each
// cascade's budget, then its young new voxels (made within kFreshFrames frames, ProbeGiShared.h kFresh*), six faces
// each; the widest cascade sets x, the cascades y. The ring holds the new voxels in the order they were made, each
// with the frame it was made in: the young ones are its newest entries, found by a binary search. A fixed width for
// the whole window (kFreshWindow voxels) cost more than the lighting itself where voxels are made every frame
// (kSourceDepth) but few of them are new.
//   GiConstants: input0 the cascades, input3 ByteAddressBuffer at byte input4: kMaxCascades rings
//   (StructuredBuffer<uint2>; kInvalidIndex: none lit), then kMaxCascades capacities of the pools of surface voxels;
//   output RWByteAddressBuffer: the dispatch's arguments (3 uints).

#include "GiCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

[numthreads(kMaxCascades, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    uint cascade = id.x;
    uint voxels = 0u; // the budget's and the young ones
    if (cascade < f.cascadeCount && f.cascades[cascade].valid != 0u)
    {
        CascadeData c = f.cascades[cascade];
        ByteAddressBuffer counters = ResourceDescriptorHeap[c.counters];
        ByteAddressBuffer rings = ResourceDescriptorHeap[g.input3];
        uint ring = rings.Load(g.input4 + cascade * 4u);
        uint capacity = rings.Load(g.input4 + (kMaxCascades + cascade) * 4u);
        uint limit = min(counters.Load(kCounterVoxels), capacity);
        voxels = c.lightBudget == 0u ? limit : min(c.lightBudget, limit);
        if (ring != kInvalidIndex && c.lightBudget != 0u)
        {
            StructuredBuffer<uint2> entries = ResourceDescriptorHeap[ring];
            uint head = counters.Load(kCounterFreshHead);
            // The largest count whose entries (newest first) are all young: entry i is ring[head - 1 - i].
            uint lo = 0u;
            uint hi = min(head, kFreshWindow);
            while (lo < hi)
            {
                uint mid = (lo + hi + 1u) / 2u;
                if (f.frameIndex - entries[(head - mid) % kFreshCapacity].y < kFreshFrames)
                {
                    lo = mid;
                }
                else
                {
                    hi = mid - 1u;
                }
            }
            voxels += lo;
        }
    }
    uint widest = WaveActiveMax(voxels);
    if (WaveIsFirstLane())
    {
        RWByteAddressBuffer args = ResourceDescriptorHeap[g.output];
        args.Store3(0u, uint3((6u * widest + 63u) / 64u, g.input0, 1u));
    }
}
