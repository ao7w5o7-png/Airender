// The frame's requests granted (ForestScene.h), by one group a batch at a time: class by class, the nearest plants'
// first (PlantRequestClass), then those of the plants to be drawn no more. A request takes room for its new level's
// parts in the partition they go to (its cell's in the level's band, its chunk's for a plant of the layers, or a
// partition of its own at full detail), as many slots from the free list's head (slots the frames before freed: those
// freed this frame rest), and WriteInstance arguments for its new parts and the old ones Forest.Collect disables.
// Slots, arguments and partitions of its own are counted by a prefix sum over the batch, so that the granted requests
// take them in one run: the first request that finds too few turns down itself and every one after it, which ask again
// next frame. Those that only give back do not wait for the others' slots, but have their turn while arguments are
// left: after a camera's jump the slots come from the plants about the place it left. The group then writes the
// batch's new parts together (a plant at full detail has some 1200): a granted plant's slots name it and their part
// (the shading's table), and their instances are written (but, while the wind blows, those of a level that moves:
// Forest.Collect writes them, posed or at rest, as an instance takes one write a build: kForestSlotPending); its old
// ones Forest.Collect frees.

#include "ForestCommon.hlsli"

groupshared uint3 gScan[kForestAllocateThreads]; // inclusive prefix sums of slots, arguments, partitions of their own
groupshared uint gFirstFail;
groupshared uint gPlant[kForestAllocateThreads]; // per granted request of the batch: its plant, first part (bit 31:
groupshared uint gFirstPart[kForestAllocateThreads]; // Forest.Collect writes its parts), partition
groupshared uint gPartition[kForestAllocateThreads];

[numthreads(kForestAllocateThreads, 1, 1)]
void Main(uint3 thread : SV_GroupThreadID)
{
    uint tid = thread.x;
    ForestInfo info = LoadForestInfo();
    RWByteAddressBuffer counters = ResourceDescriptorHeap[info.counters];
    RWStructuredBuffer<uint2> requests = ResourceDescriptorHeap[info.requests];
    RWStructuredBuffer<uint> state = ResourceDescriptorHeap[info.state];
    StructuredBuffer<PlantData> plants = ResourceDescriptorHeap[info.plants];
    StructuredBuffer<PlantLevelData> levels = ResourceDescriptorHeap[info.levels];
    StructuredBuffer<PlantPartData> parts = ResourceDescriptorHeap[info.parts];
    StructuredBuffer<PlantPartTlas> partTlas = ResourceDescriptorHeap[info.partTlas];
    RWStructuredBuffer<PlantSlot> slots = ResourceDescriptorHeap[info.slots];
    RWStructuredBuffer<uint> slotPartitions = ResourceDescriptorHeap[info.slotPartitions];
    RWStructuredBuffer<uint> ring = ResourceDescriptorHeap[info.ring];
    RWByteAddressBuffer live = ResourceDescriptorHeap[info.live];
    RWStructuredBuffer<uint> l0Stack = ResourceDescriptorHeap[info.l0Stack];
    RWByteAddressBuffer writes = ResourceDescriptorHeap[info.writes];
    RWByteAddressBuffer ops = ResourceDescriptorHeap[info.ops];
    StructuredBuffer<uint> cellPartitions = ResourceDescriptorHeap[info.cellPartitions];

    uint ends[kForestRequestClasses]; // of the classes, one after another
    uint total = 0u;
    for (uint c = 0u; c < kForestRequestClasses; ++c)
    {
        total += min(counters.Load((kForestCountRequests + c) * 4u), info.maxRequests);
        ends[c] = total;
    }
    uint head = counters.Load(kForestCountHead * 4u);
    uint available = counters.Load(kForestCountLimit * 4u) - head;
    uint writesLeft = info.maxWrites - counters.Load(kForestCountReserved * 4u);
    uint l0Top = counters.Load(kForestCountL0Top * 4u);
    uint3 used = uint3(0u, 0u, 0u); // slots, arguments and partitions of their own the batches before took
    uint unseen = 0u;               // requests after a batch that found too little room
    uint first = 0u;
    uint last = ends[kForestRequestClasses - 2u]; // the requests for levels, then those that only give back
    while (first < total)
    {
        if (first == last)
        {
            last = total;
        }
        uint r = first + tid;
        bool valid = r < last;
        uint plant = 0u;
        uint level = kForestNone;
        uint nNew = 0u;
        uint nOld = 0u;
        uint band = 0u;
        uint partition = kForestNone;
        uint firstPart = 0u;
        bool pending = false; // its parts' instances are Forest.Collect's to write
        bool had = false;     // it has a level
        if (valid)
        {
            uint kind = 0u;
            while (r >= ends[kind])
            {
                ++kind;
            }
            uint2 request = requests[kind * info.maxRequests + r - (kind > 0u ? ends[kind - 1u] : 0u)];
            plant = request.x;
            level = request.y;
            uint old = state[plant];
            had = old != kForestNone;
            nOld = had ? levels[old].partCount : 0u;
            if (level != kForestNone)
            {
                PlantLevelData l = levels[level];
                nNew = l.partCount;
                firstPart = l.firstPart;
                band = l.flags & kForestLevelBand;
                pending = g.moving != 0u && (l.flags & kForestLevelMoves) != 0u;
            }
        }
        // Room in its cell's or its chunk's partition (taken now, given back below if the request is turned down).
        bool ok = valid;
        if (ok && nNew > 0u && band != 0u)
        {
            if (plant >= info.nearPlants)
            {
                partition = info.nearPartitions + (plant - info.nearPlants) / kForestChunkPlants;
            }
            else
            {
                PlantData p = plants[plant];
                float size = info.bandCell[band];
                uint cell = PlantGridCell(info.gridX, info.gridZ, size, info.bandSide[band], p.x, p.z);
                partition = PlantCellPartition(cellPartitions[info.bandFirst[band] + cell], info.gridX, size, p.x);
            }
            uint before;
            live.InterlockedAdd(partition * 4u, nNew, before);
            if (before + nNew > info.partitionMax)
            {
                live.InterlockedAdd(partition * 4u, 0u - nNew);
                ok = false;
            }
        }
        uint3 mine = uint3(0u, 0u, 0u);
        if (ok)
        {
            mine = uint3(nNew, nNew + nOld, nNew > 0u && band == 0u ? 1u : 0u);
        }
        gScan[tid] = mine;
        if (tid == 0u)
        {
            gFirstFail = kForestAllocateThreads;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint offset = 1u; offset < kForestAllocateThreads; offset <<= 1u)
        {
            uint3 add = tid >= offset ? gScan[tid - offset] : uint3(0u, 0u, 0u);
            GroupMemoryBarrierWithGroupSync();
            gScan[tid] += add;
            GroupMemoryBarrierWithGroupSync();
        }
        uint3 end = used + gScan[tid];
        bool fits = end.x <= available && end.y <= writesLeft && end.z <= l0Top;
        if (ok && !fits)
        {
            InterlockedMin(gFirstFail, tid);
        }
        GroupMemoryBarrierWithGroupSync();
        uint firstFail = gFirstFail;
        bool granted = ok && tid < firstFail;
        if (ok && !granted && nNew > 0u && band != 0u)
        {
            live.InterlockedAdd(partition * 4u, 0u - nNew);
        }
        if (valid && !granted)
        {
            counters.InterlockedAdd(kForestCountFailed * 4u, 1u);
        }
        if (granted)
        {
            uint3 start = end - mine;
            if (nNew > 0u && band == 0u)
            {
                partition = l0Stack[l0Top - 1u - start.z];
                live.Store(partition * 4u, nNew);
            }
            state[plant] = level;
            if (plant >= info.nearPlants && had != (level != kForestNone))
            {
                uint chunk = (plant - info.nearPlants) / kForestChunkPlants;
                live.InterlockedAdd((info.chunkLive + chunk) * 4u, had ? 0xFFFFFFFFu : 1u);
            }
        }
        gPlant[tid] = plant;
        gFirstPart[tid] = firstPart | (pending ? 0x80000000u : 0u);
        gPartition[tid] = partition;
        // The batch's new parts, the k-th of them in the slot at the head's k-th place after the batches before's: the
        // request whose run holds k found by a binary search of the prefix sums.
        uint3 batch = firstFail > 0u ? gScan[firstFail - 1u] : uint3(0u, 0u, 0u);
        GroupMemoryBarrierWithGroupSync();
        float3 origin = info.origin.xyz;
        for (uint k = tid; k < batch.x; k += kForestAllocateThreads)
        {
            uint lo = 0u;
            uint hi = firstFail - 1u;
            while (lo < hi)
            {
                uint mid = (lo + hi) >> 1u;
                if (gScan[mid].x > k)
                {
                    hi = mid;
                }
                else
                {
                    lo = mid + 1u;
                }
            }
            uint before = lo > 0u ? gScan[lo - 1u].x : 0u;
            uint firstOf = gFirstPart[lo];
            uint part = (firstOf & 0x7FFFFFFFu) + (k - before);
            uint owner = gPlant[lo];
            uint s = ring[(head + used.x + k) & info.ringMask];
            PlantSlot slot;
            slot.plant = owner;
            slot.part = part;
            slots[s] = slot;
            // Its argument: the wave's writes take theirs together.
            bool write = (firstOf & 0x80000000u) == 0u;
            slotPartitions[s] = gPartition[lo] | (write ? 0u : kForestSlotPending);
            uint count = WaveActiveCountBits(write);
            uint at = 0u;
            if (WaveIsFirstLane() && count > 0u)
            {
                ops.InterlockedAdd(4u, count, at); // the entry's argument count
            }
            at = WaveReadLaneFirst(at) + WavePrefixCountBits(write);
            if (write)
            {
                PlantRows rows = PlantInstanceRows(plants[owner], parts[part], origin);
                PlantPartTlas t = partTlas[part];
                ForestWriteInstance(writes, at, rows.object0, rows.object1, rows.object2, kInstancePlant | s,
                                    t.maskFlags, uint2(t.blasLow, t.blasHigh), info.slotBase + s, gPartition[lo],
                                    float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f));
            }
        }
        used += batch;
        GroupMemoryBarrierWithGroupSync(); // (the group's tables are written again by the next batch)
        uint next = min(first + kForestAllocateThreads, last);
        if (firstFail < kForestAllocateThreads)
        {
            unseen += last - next; // too little room: the rest ask again next frame
            next = last;
        }
        first = next;
    }
    if (tid == 0u)
    {
        counters.InterlockedAdd(kForestCountFailed * 4u, unseen);
        counters.Store(kForestCountHead * 4u, head + used.x);
        counters.InterlockedAdd(kForestCountReserved * 4u, used.y);
        counters.Store(kForestCountL0Top * 4u, l0Top - used.z);
    }
}
