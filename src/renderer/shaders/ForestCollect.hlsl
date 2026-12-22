// The slots whose plant changed level this frame given back (ForestScene.h), one thread per slot: a slot names a part
// of another level than its plant's. It joins the free list's tail and its instance is disabled (a null BLAS) in the
// graveyard partition of its place in the list (the list's order decides it: a graveyard changes where slots join and
// leave the list, a few a frame), at a point far below the world, out of every ray's way (ClusterTlasOps.hlsl: disabled
// instances keep their place by their bounds). Its partition loses an instance; a plant's own partition at full detail
// emptied goes back on the stack the allocation takes from. While the wind blows (ForestConstants::moving) the slots of
// a level that moves keep their part, and while their plant is in view their instance is written where the wind has
// moved it this frame, into the global partition (the top level, which every build makes again: no partition is built
// again for it), and the frame it left the view back into its own partition, at rest. The slot's word says where its
// instance lies (kForestSlotPosed), and that the frame's allocation left it to be written here (kForestSlotPending):
// posed, or at rest out of view and where the frame's room for posed instances is spent. The shading takes the poses
// from here (ForestShared.h PlantPosedRows: the part's in its plant this frame and the frame before, by the slot's index
// of them; PlantInstanceData), so that a hit walks no bones.

#include "ForestCommon.hlsli"
#include "air/renderer/shader/PlantInstances.hlsli"

[numthreads(kForestThreads, 1, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    ForestInfo info = LoadForestInfo();
    uint s = ForestThreadIndex(group, thread.x);
    if (s >= info.capacity)
    {
        return;
    }
    RWStructuredBuffer<PlantSlot> slots = ResourceDescriptorHeap[info.slots];
    PlantSlot slot = slots[s];
    if (slot.plant == kForestNone)
    {
        return;
    }
    StructuredBuffer<PlantPartTlas> partTlas = ResourceDescriptorHeap[info.partTlas];
    RWStructuredBuffer<uint> state = ResourceDescriptorHeap[info.state];
    PlantPartTlas t = partTlas[slot.part];
    if (state[slot.plant] == t.level)
    {
        if (g.moving == 0u)
        {
            return;
        }
        StructuredBuffer<PlantLevelData> levels = ResourceDescriptorHeap[info.levels];
        if ((levels[t.level].flags & kForestLevelMoves) == 0u)
        {
            return;
        }
        StructuredBuffer<PlantData> plants = ResourceDescriptorHeap[info.plants];
        StructuredBuffer<PlantPartData> parts = ResourceDescriptorHeap[info.parts];
        StructuredBuffer<PlantBoneData> bones = ResourceDescriptorHeap[info.bones];
        StructuredBuffer<uint> parents = ResourceDescriptorHeap[info.boneParents];
        StructuredBuffer<PlantWindFrame> winds = ResourceDescriptorHeap[info.wind];
        RWStructuredBuffer<uint> slotPartitions = ResourceDescriptorHeap[info.slotPartitions];
        RWByteAddressBuffer counters = ResourceDescriptorHeap[info.counters];
        RWByteAddressBuffer writes = ResourceDescriptorHeap[info.writes];
        RWStructuredBuffer<uint> posed = ResourceDescriptorHeap[info.posed];
        RWByteAddressBuffer ops = ResourceDescriptorHeap[info.ops];
        PlantData plant = plants[slot.plant];
        PlantPartData part = parts[slot.part];
        PlantWindFrame frame = winds[0];
        uint word = slotPartitions[s];
        uint home = word & kForestSlotPartition;
        bool pending = (word & kForestSlotPending) != 0u;
        bool lifted = (word & kForestSlotPosed) != 0u; // its instance lies in the global partition
        bool moves = PlantWindMoves(frame, plant, part.sphere, false);
        if (!pending && !lifted && !moves)
        {
            if (posed[s] != kForestNone)
            {
                posed[s] = kForestNone; // (it left the view a frame before: at rest)
            }
            return; // (out of view: its instance stays at rest)
        }
        // Whether the wind moved it the frame before: an instance made this frame, as its plant (which it shows at
        // another level).
        bool moved = pending ? PlantWindMoves(frame, plant, part.sphere, true) : lifted;
        // Its place among the frame's posed rows, where it moves now or did the frame before (its motion vectors); the
        // wave's take theirs together. Beyond the room for them it rests.
        bool rowed = moves || moved;
        uint rowCount = WaveActiveCountBits(rowed);
        uint row = 0u;
        if (WaveIsFirstLane() && rowCount > 0u)
        {
            counters.InterlockedAdd(kForestCountPosed * 4u, rowCount, row);
        }
        row = WaveReadLaneFirst(row) + WavePrefixCountBits(rowed);
        // (one the wind moved that finds no row any more goes back to rest: a change, which takes its room among the
        // frame's; without any it stays where it lies and asks again next frame)
        bool unrowed = rowed && row >= info.maxPosed;
        rowed = rowed && !unrowed;
        moves = moves && rowed;
        bool settles = unrowed && lifted;
        if (WaveActiveAnyTrue(settles))
        {
            uint reserved;
            counters.InterlockedAdd(kForestCountReserved * 4u, settles ? 1u : 0u, reserved);
            settles = settles && reserved < info.maxWrites;
        }
        // Its pose now and the frame before (each where the wind moved it then, else its rest), in one walk.
        PlantPose poseNow = PlantPoseIdentity();
        PlantPose poseBefore = PlantPoseIdentity();
        if (rowed)
        {
            PlantWind windNow = PlantWindAt(frame, plant, false);
            PlantWind windBefore = PlantWindAt(frame, plant, true);
            windNow.load = moves ? windNow.load : 0.0f;
            windBefore.load = moved ? windBefore.load : 0.0f;
            PlantPartPoses(bones, parents, part, windNow, windBefore, PlantSeed(plant.x, plant.z), poseNow, poseBefore);
        }
        PlantPartData now = PlantPosePart(part, poseNow);
        if (rowed)
        {
            // Its poses for the shading.
            PlantPartData before = PlantPosePart(part, poseBefore);
            RWStructuredBuffer<PlantPosedRows> table = ResourceDescriptorHeap[info.posedRows];
            PlantPosedRows r;
            r.rest0 = now.rest0;
            r.rest1 = now.rest1;
            r.rest2 = now.rest2;
            r.normal0 = now.normal0;
            r.normal1 = now.normal1;
            r.normal2 = now.normal2;
            r.previous0 = before.rest0;
            r.previous1 = before.rest1;
            r.previous2 = before.rest2;
            table[row] = r;
        }
        posed[s] = rowed ? row : kForestNone;
        // Its instance: where it moves, back at rest, or its first write; one that rests where it lay needs none.
        bool write = pending || (rowed && (lifted || moves)) || settles;
        uint count = WaveActiveCountBits(write);
        uint at = 0u;
        if (WaveIsFirstLane() && count > 0u)
        {
            ops.InterlockedAdd(4u, count, at); // the entry's argument count
        }
        at = WaveReadLaneFirst(at) + WavePrefixCountBits(write);
        if (write)
        {
            PlantRows place = PlantInstanceRows(plant, now, info.origin.xyz);
            ForestWriteInstance(writes, at, place.object0, place.object1, place.object2, kInstancePlant | s,
                                t.maskFlags, uint2(t.blasLow, t.blasHigh), info.slotBase + s,
                                moves ? kForestGlobalPartition : home, float3(0.0f, 0.0f, 0.0f),
                                float3(0.0f, 0.0f, 0.0f));
            uint written = home | (moves ? kForestSlotPosed : 0u);
            if (written != word)
            {
                slotPartitions[s] = written;
            }
        }
        return;
    }
    RWByteAddressBuffer counters = ResourceDescriptorHeap[info.counters];
    RWStructuredBuffer<uint> slotPartitions = ResourceDescriptorHeap[info.slotPartitions];
    RWStructuredBuffer<uint> ring = ResourceDescriptorHeap[info.ring];
    RWByteAddressBuffer live = ResourceDescriptorHeap[info.live];
    RWByteAddressBuffer writes = ResourceDescriptorHeap[info.writes];
    RWByteAddressBuffer ops = ResourceDescriptorHeap[info.ops];
    slot.plant = kForestNone;
    slots[s] = slot;
    RWStructuredBuffer<uint> posed = ResourceDescriptorHeap[info.posed];
    posed[s] = kForestNone;
    uint partition = slotPartitions[s] & kForestSlotPartition;
    slotPartitions[s] = kForestNone;
    uint before;
    live.InterlockedAdd(partition * 4u, 0u - 1u, before);
    if (before == 1u && partition >= info.l0Base && partition - info.l0Base < info.l0Count)
    {
        RWStructuredBuffer<uint> l0Stack = ResourceDescriptorHeap[info.l0Stack];
        uint top;
        counters.InterlockedAdd(kForestCountL0Top * 4u, 1u, top);
        l0Stack[top] = partition;
    }
    uint tail;
    counters.InterlockedAdd(kForestCountTail * 4u, 1u, tail);
    ring[tail & info.ringMask] = s;
    uint graveyard = info.graveBase + ((tail >> info.graveShift) & info.graveMask);
    uint at;
    ops.InterlockedAdd(4u, 1u, at); // the entry's argument count
    // (each at a point of its own: a partition's builder takes as many at one point badly)
    float3 parked = float3(float(tail & 1023u), -1.0e7f, float((tail >> 10u) & 1023u));
    ForestWriteInstance(writes, at, float4(1.0f, 0.0f, 0.0f, parked.x), float4(0.0f, 1.0f, 0.0f, parked.y),
                        float4(0.0f, 0.0f, 1.0f, parked.z), 0u, kForestExplicitBounds << 8u, uint2(0u, 0u),
                        info.slotBase + s, graveyard, parked, parked);
}
