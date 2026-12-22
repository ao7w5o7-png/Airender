// A forest's instances kept on the GPU (ForestScene.h, docs/architecture.md §8.42): the tables and counters its passes
// share, shared by C++ and HLSL. Only the forest's own passes include it (the shading reads ForestShared.h).
#ifndef AIR_RENDERER_FOREST_MANAGE_SHARED_H
#define AIR_RENDERER_FOREST_MANAGE_SHARED_H

#include "air/renderer/shader/ForestShared.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kForestNone = 0xFFFFFFFFu;      // no level, no plant (kPlantSlotFree), no partition
AIR_CONST uint kForestThreads = 256u;          // a group of the passes over plants, cells and slots
AIR_CONST uint kForestAllocateThreads = 1024u; // the allocation's one group
AIR_CONST uint kForestSelectGroups = 512u;     // the groups that take the cells to choose again in turn
AIR_CONST uint kForestMaxGroupsX = 65535u;     // wider dispatches go on along y
AIR_CONST float kForestSlackMargin = 0.01f;    // metres a cell's slack is short of (the distances' rounding)
AIR_CONST float kForestMaxLag = 8.0f;          // metres a moving camera's level changes lag at most (ForestConstants)
AIR_CONST uint kForestChunkPlants = 512u; // plants a chunk of the layers' has room for (renderer::ForestNearPlants)
AIR_CONST float kForestCellNew = -1.0f;   // a chunk's slack whose plants just came or go: Forest.Cells takes it
AIR_CONST uint kForestCellLeaving = 0x80000000u; // in a chunk's count of plants: they are to lose their levels
// A frame's requests by how near their plants are (PlantRequestClass), the nearest granted first where it has not room
// for all of them (a camera that jumps); the last class: the plants to be drawn no more.
AIR_CONST uint kForestRequestClasses = 5u;

// A model of the forest (renderer::ForestModel).
struct PlantModelData
{
    uint firstLevel;
    uint levelCount;
    float radius; // its plants are drawn within this distance of the camera (PlantRadius; infinite: everywhere)
    float height; // its bounds' at scale 1: a plant's centre lies half of it, times its scale, above its foot
};

// A level of a model (renderer::ForestLevel).
struct PlantLevelData
{
    uint firstPart;
    uint partCount;
    float distance; // drawn from this far (a plant of scale 1)
    uint flags;     // kForestLevel*
};
AIR_CONST uint kForestLevelBand = 3u;   // bits 0 - 1: the partitions its instances go to (ForestScene.h: bands)
AIR_CONST uint kForestLevelBounds = 4u; // the plant's bounds cards
AIR_CONST uint kForestLevelMoves = 8u;  // the wind moves its parts (PlantPartData::bone): Forest.Collect writes them

// A part's TLAS instance but its transform (PlantPartData has that).
struct PlantPartTlas
{
    uint blasLow;
    uint blasHigh;
    uint maskFlags; // the instance mask (bits 0 - 7) and its flags (rhi::kTlasInstanceFlag*, bits 8 - 15)
    uint level;     // the level it belongs to (renderer::Forest::levels)
};

// What every pass reads: StructuredBuffer<ForestInfo>, one element, written once.
struct ForestInfo
{
    uint plantCount; // the plants kept, and after them the chunks of the layers' (kForestChunkPlants each)
    uint capacity;   // slots
    uint ringMask;   // the free list's size less one (a power of two, at least the capacity)
    uint graveMask;  // graveyard partitions less one (the free list's size >> graveShift)

    uint graveBase; // the first graveyard partition
    uint l0Base;    // the first of the partitions a plant at full detail takes alone
    uint l0Count;
    uint slotBase; // the TLAS instance of slot 0 (the regular instances and a terrain's before it)

    uint maxRequests;  // of a class in a frame (kForestRequestClasses)
    uint maxWrites;    // WriteInstance arguments a frame
    uint partitionMax; // instances a partition takes (kForestNone: any plants' it has always fit: ForestLayout)
    float fullDetail;  // renderer::Forest::fullDetail

    float gridX; // the grids' corner (the scene's x and z): the partitions' cells and the cells plants are chosen by
    float gridZ;
    uint graveShift; // a graveyard partition holds the free slots of 1 << graveShift places of the free list
    uint cellSide;   // the cells plants are chosen by, along each side (their plants consecutive: ForestScene.h)

    float cellSize;   // metres
    uint cellCount;   // the grid's cells, and after them a cell per chunk
    uint bones;       // StructuredBuffer<PlantBoneData>
    uint boneParents; // StructuredBuffer<uint>: the levels' moving parents (PlantPartData::parents)

    uint bandSide[4];  // per band 1 - 3 (0 unused): its cells along each side
    uint bandFirst[4]; // its first cell in cellPartitions
    float bandCell[4]; // its cells' size, metres
    float4 origin; // the render origin in the scene's coordinates (w unused): the TLAS's instances lie relative to it

    // Bindless indices.
    uint plants; // StructuredBuffer<PlantData>
    uint models; // StructuredBuffer<PlantModelData>
    uint levels; // StructuredBuffer<PlantLevelData>
    uint parts;  // StructuredBuffer<PlantPartData>

    uint partTlas;       // StructuredBuffer<PlantPartTlas>
    uint state;          // RWStructuredBuffer<uint> per plant: its level (kForestNone: none)
    uint slots;          // RWStructuredBuffer<PlantSlot> (plant kForestNone: free)
    uint slotPartitions; // RWStructuredBuffer<uint> per slot: its plant's partition | kForestSlot*

    uint ring;     // RWStructuredBuffer<uint>: the free slots, from the head to the tail (kForestCount*)
    uint live;     // RWByteAddressBuffer: per partition, the instances in it, and from word chunkLive on per chunk of
                   // the layers' plants, how many of them have a level
    uint l0Stack;  // RWStructuredBuffer<uint>: the free partitions of plants at full detail, below kForestCountL0Top
    uint counters; // RWByteAddressBuffer (kForestCount*)

    uint requests;  // RWStructuredBuffer<uint2>: plant, level; maxRequests per class, one class after another
    uint writes;    // RWByteAddressBuffer: the frame's WriteInstance arguments (rhi::kPtlasWriteInstanceBytes), in the
                    // order the passes took their places: the changes' (at most maxWrites, reserved before they are
                    // written: kForestCountReserved) and those of the instances the wind moves (at most maxPosed)
    uint ops;       // RWByteAddressBuffer: the PtlasOp entry over them, its argument count in word 1, and the entries'
                    // count at byte 24: one, as DXR takes at most one entry of a type
    uint writesLow; // the arguments' GPU address, for the entry

    uint writesHigh;
    uint cells;      // RWStructuredBuffer<float4> per cell: where the camera was when its plants were last chosen, and
                     // its slack (the least distance of a plant of it from one at which its level changes)
    uint cellRanges; // RWStructuredBuffer<uint2> per cell: its first plant and their count (| kForestCellLeaving)
    uint cellList;   // RWStructuredBuffer<uint>: this frame's cells to choose again (kForestCountCells)
    uint wind;       // StructuredBuffer<PlantWindFrame>: this frame's
    uint maxPosed;   // instances the wind moves in a frame, and those it moved the frame before (kForestCountPosed)
    uint posed;     // RWStructuredBuffer<uint> per slot: the index of its PlantPosedRows this frame (kForestNone: none)
    uint posedRows; // RWStructuredBuffer<PlantPosedRows>: the instances the wind moves

    uint cellPartitions; // StructuredBuffer<uint> per cell of the bands' grids: PlantCellPartition's word
    uint nearPlants;     // the first plant of the layers' chunks
    uint nearPartitions; // the partition of the first chunk's plants (but those at full detail), the others' after it
    uint plantsWritten;  // the plants as RWStructuredBuffer<PlantData> (Forest.Stream)

    uint chunkLive; // word of `live`
    uint pad0;
    uint pad1;
    uint pad2;
};

// The counters (words of ForestInfo::counters). The free list's positions grow without end (its index: modulo its
// size): the head takes, the tail gives back.
AIR_CONST uint kForestCountShort = 0u; // whether the frame before turned requests down
AIR_CONST uint kForestCountHead = 1u;
AIR_CONST uint kForestCountTail = 2u;
AIR_CONST uint kForestCountLimit = 3u;    // the tail as this frame began: slots freed in it rest until the next one
AIR_CONST uint kForestCountL0Top = 4u;    // free partitions of plants at full detail
AIR_CONST uint kForestCountReserved = 5u; // WriteInstance arguments reserved this frame
AIR_CONST uint kForestCountFailed = 6u;   // requests that found no room
AIR_CONST uint kForestCountCells = 7u;    // this frame's cells to choose again
AIR_CONST uint kForestCountPosed = 8u;    // instances the wind moves this frame or moved the frame before
                                          // (Forest.Collect; those beyond maxPosed rest)
AIR_CONST uint kForestCountRequests = 9u; // this frame's requests, per class (beyond maxRequests: those overflowed)
AIR_CONST uint kForestCounters = kForestCountRequests + kForestRequestClasses;

// What a pass takes in its push constants.
struct ForestConstants
{
    float3 eye; // the camera, in the scene's coordinates (the plants')
    uint info;  // StructuredBuffer<ForestInfo>
    uint fixed; // ByteAddressBuffer: WriteInstance arguments the frame starts with (a terrain's), `fixedCount` of them
                // from byte `fixedOffset`
    uint fixedCount;
    uint fixedOffset;
    float lag;    // a moving camera's: a cell's plants change level once it has moved this much times their distance
    uint moving;  // the wind moves the plants this frame or moved them the frame before: Forest.Collect writes the
                  // instances of the levels that move (kForestLevelMoves), Forest.Allocate none of them
    uint changes; // ByteAddressBuffer: from byte `changesOffset` on the `changeCount` chunks whose plants came or went
                  // this frame, a ForestChunkChange each, then their plants (PlantData)
    uint changesOffset;
    uint changeCount;
};

// A chunk of the layers' plants that takes others, or gives its own up (Forest.Stream).
struct ForestChunkChange
{
    uint chunk;
    uint count; // its plants, at most kForestChunkPlants (0: those it has lose their levels)
    uint first; // the first of them among the frame's
    uint pad0;
};

// The PTLAS's operation entry and WriteInstance arguments (rhi::PartitionedTlasDesc).
AIR_CONST uint kForestWriteBytes = 104u;
AIR_CONST uint kForestGlobalPartition = 0xFFFFFFFFu;
AIR_CONST uint kForestExplicitBounds = 0x40u;

// A slot's word of ForestInfo::slotPartitions (kForestNone: free): the partition its instance lies in at rest, and
// where the instance is. Kept rather than worked out again from the view's planes: two passes, or a pass and the next
// frame's, could round a plant on a plane's edge apart, and write its instance twice or never.
AIR_CONST uint kForestSlotPending = 0x80000000u;   // not written yet: Forest.Allocate left it to Forest.Collect
AIR_CONST uint kForestSlotPosed = 0x40000000u;     // where the wind moved it, in the global partition
AIR_CONST uint kForestSlotPartition = 0x3FFFFFFFu; // the partition

// Whether the wind moves a plant of a level that moves this frame (its instances posed, in the global partition), and
// whether it moved it the frame before (`previous`: back in its own partition, at rest, unless it moves now too).
AIR_INLINE bool PlantWindMoves(PlantWindFrame w, PlantData plant, uint sphere, bool previous)
{
    return (previous ? w.previousStrength : w.strength) > 0.0f && PlantWindReaches(w, plant, sphere, previous);
}

// The class of a request for a level of a plant `distance2` square metres from the camera.
AIR_INLINE uint PlantRequestClass(float distance2)
{
    return distance2 < 40.0f * 40.0f ? 0u : distance2 < 120.0f * 120.0f ? 1u : distance2 < 360.0f * 360.0f ? 2u : 3u;
}

// How far from the camera a plant is drawn: its model's radius times a share from 0.8 to 1 of its own (`seed`:
// PlantSeed), so that over the last fifth of the radius fewer and fewer plants are (1 - t^2 of them at t of the way
// through it): they thin out where all of them ending at once would show as an edge that moves with the camera.
AIR_INLINE float PlantRadius(float radius, uint seed)
{
    return radius * (0.8f + 0.2f * sqrt(float(PlantHash(seed ^ 0x5bd1e995u) & 0xFFFFu) * (1.0f / 65536.0f)));
}

// A plant's centre's squared distance from `eye`: half its model's height (times its scale) above its foot.
AIR_INLINE float PlantCentreDistance2(PlantData plant, float height, float scale, float3 eye)
{
    float dx = plant.x - eye.x;
    float dy = plant.y + 0.5f * height * scale - eye.y;
    float dz = plant.z - eye.z;
    return dx * dx + dy * dy + dz * dz;
}

// The cell of a place in a grid of `side` cells of `cell` metres along each side from the corner (gridX, gridZ).
AIR_INLINE uint PlantGridCell(float gridX, float gridZ, float cell, uint side, float x, float z)
{
    float top = float(side) - 1.0f;
    uint cx = uint(clamp(floor((x - gridX) / cell), 0.0f, top));
    uint cz = uint(clamp(floor((z - gridZ) / cell), 0.0f, top));
    return cz * side + cx;
}

// The partition of a plant's instances at a level of band 1 - 3, of its cell's in that band's grid: `word` has the
// first of them and in bits 24 - 31 how many more the cell has, one for each strip of it along x
// (renderer::ForestLayout).
AIR_INLINE uint PlantCellPartition(uint word, float gridX, float cell, float x)
{
    uint strips = (word >> 24u) + 1u;
    float at = (x - gridX) / cell;
    uint strip = min(uint((at - floor(at)) * float(strips)), strips - 1u);
    return (word & 0xFFFFFFu) + strip;
}

#ifdef __cplusplus
static_assert(sizeof(PlantModelData) == 16);
static_assert(sizeof(PlantLevelData) == 16);
static_assert(sizeof(PlantPartTlas) == 16);
static_assert(sizeof(ForestInfo) == 272);
static_assert(offsetof(ForestInfo, bandSide) == 80 && offsetof(ForestInfo, plants) == 144);
static_assert(sizeof(ForestConstants) <= 128);
static_assert(sizeof(ForestChunkChange) == 16);
} // namespace air::gpu
#endif

#endif
