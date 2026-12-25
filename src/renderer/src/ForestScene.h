#pragma once

// A forest's plants on the GPU (SceneDesc::forest, docs/architecture.md §8.42). Internal to the renderer: Scene owns
// one when its description has a forest and the device a partitioned TLAS, which this keeps: every TLAS instance of the
// scene, the regular ones and a terrain's in its global partition, a plant's parts in partitions of their own.
//
// A slot is a TLAS instance a plant's part may take (InstanceID kInstancePlant | the slot): the slots' table names its
// plant and part, from which the shading makes its InstanceData (PlantInstances.hlsli). The plants lie in cells of 32
// metres (this keeps the plants' table, the plants of a cell consecutive); after them come those of the forest's layers
// about the camera (Forest::layers, ForestNear.h), in chunks of 512, each a cell of its own. Every frame, before the
// features (after a terrain's passes, which this runs):
//   1. Forest.Begin: the frame's counters; the terrain's TLAS instance where its BLAS was built again (or first).
//   2. Forest.Stream, where the layers' plants about the camera changed: the plants of the chunks that take others. The
//      plants of a chunk given up lose their levels first, as the frames have room for it; the CPU reads back when none
//      of them has one any more.
//   3. Forest.Cells, a thread per cell: the cells whose plants may change level, those from whose camera at their last
//      choice the camera has moved as far as their slack (the least distance of a plant of theirs from one where its
//      level changes).
//   4. Forest.Select, a group per cell of those: each plant's level for the camera (ChooseForestLevel); a plant whose
//      level changed asks for it (a request, with those of the plants as near as it). The cell keeps the camera and its
//      slack.
//   5. Forest.Allocate, one group: grants the requests while there is room, the nearest plants' first, the slots from
//      the free list's head, and writes their instances: the new level's parts. A plant to be drawn no more takes no
//      slots: its turn comes though the others found too few, so that a camera that jumped always gets those of the
//      place it left.
//   6. Forest.Collect, a thread per slot: a slot whose part is not of its plant's level any more is freed to the list's
//      tail, its instance disabled; while the wind blows, a slot of a level that moves of a plant in view has its
//      instance written where the wind moved it, in the global partition (Forest.Allocate leaves the levels that move
//      to it: an instance takes one write a build). A slot keeps where its instance is (kForestSlot*), so that the
//      passes and the frames agree on it.
//   7. Forest.Finish and Forest.BuildTlas: the operation entry over the frame's writes (one: DXR takes at most one of a
//      type a build), then the PTLAS changes in place, building again only the partitions whose instances changed and
//      its top level.
// The counts the CPU reads back come a few frames late: for the report, and to leave the passes out while the camera
// stands still once a frame since it stopped changed nothing.
//
// Partitions (ForestInfo): a plant's level goes to a band by the distance it is drawn from. Band 0, the plant itself at
// full detail (every twig an instance, hundreds of them), puts a plant's parts in a partition of its own; bands 1 - 3
// in the partition of their cell, in grids of 16, 64 and 128 metres (the grid near the camera, where a plant takes most
// instances, is the finest), a crowded cell's in strips, each with room for whatever its plants ask for; a chunk of the
// layers' plants has one for all its levels but the first. How many of them there are, and how many slots, follows
// from the forest alone (ForestLayout.h): a camera goes anywhere. Freed slots lie in graveyard partitions far below the
// world until taken again: which one, their place in the free list says (8192 a graveyard), so that a frame changes
// only those where slots join and leave the list. Slots taken are those freed longest ago: ReSTIR's reservoirs name
// surfaces by instance a few frames later (as the terrain's slots rest).
//
// The wind (ForestShared.h, "The wind") moves the parts of the levels that move of the plants in view: their bones'
// poses are a function of the time, the plant, the wind and the view (this keeps the wind's clock and writes the
// frame's wind, gpu::PlantWindFrame, for the passes and the shading), so that their instances are written every frame
// it blows, and with them their transforms for the shading, this frame's and the frame before's (motion vectors:
// gpu::PlantPosedRows, by the slot's index of them; a hit walks no bones). While they move they lie
// in the global partition: a PTLAS build makes its top level again whatever changed (some 0.4 ms on an RTX 5070), the
// partitions only whose instances changed (rebuilding the partitions near the camera with the posed instances' rest
// cost as much again). The plants stand where they grow, and the render origin with them (Scene::CanMoveOrigin).

#include "ScenePipelines.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/Forest.h"
#include "air/renderer/ForestNear.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/UploadQueue.h"
#include "air/renderer/Wind.h"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace air::renderer
{

class TerrainScene;

// The forest's motion tables (ForestShared.h): per bone of every model its PlantBoneData (its parent an index of the
// table), and per level that moves its moving parents (Forest::boneParents, as indices of the bones' table).
void MakeForestMotionTables(const Forest& forest, std::vector<gpu::PlantBoneData>& bones, std::vector<u32>& parents);
// The motion of every part (PlantPartData::bone, parents, boneBase), the tables' order.
void SetForestPartMotion(const Forest& forest, std::span<gpu::PlantPartData> parts);

class ForestScene final : public SceneFramePasses
{
public:
    // What the TLAS needs of a forest's part (Forest::parts) beyond its transform.
    struct PartTlas
    {
        u64 blas = 0;  // its mesh's BLAS's GPU address
        u32 mask = 0;  // the instance mask
        u32 flags = 0; // rhi::kTlasInstanceFlag*
    };
    // The shading's tables of the forest (ForestShared.h) that Scene makes: the parts, the bones, the levels' moving
    // parents, and the wind's (gpu::PlantWindFrame, written by this every frame).
    struct Tables
    {
        rhi::BufferHandle parts;
        rhi::BufferHandle bones;
        rhi::BufferHandle boneParents;
        rhi::BufferHandle wind;
    };
    // `parts`: per part of the description's forest. `regular`: the regular instances' TLAS instances
    // (rhi::kTlasInstanceBytes each), first in the TLAS. `terrainInstance`: a terrain's InstanceID (its TLAS instance
    // follows the regular ones), or ~0u. `tables`: the shading's (the plants' this makes). `origin`: the render origin
    // in the description's coordinates. The initial state is the levels chosen for the description's camera, at rest,
    // streamed through `uploads`; RecordInitialBuild builds the TLAS from it.
    // `geometryVersion`, `motionVersion`: GpuScene's, bumped in frames whose levels changed and in frames the wind
    // moved plants.
    ForestScene(rhi::Device& device, UploadQueue& uploads, const SceneDesc& desc, std::span<const PartTlas> parts,
                std::span<const u8> regular, u32 terrainInstance, const Tables& tables, const WorldPosition& origin,
                u64* geometryVersion, u64* motionVersion);
    ~ForestScene() override;
    ForestScene(const ForestScene&) = delete;
    ForestScene& operator=(const ForestScene&) = delete;

    rhi::AccelStructHandle Tlas() const { return mTlas; }
    // The plants' table (StructuredBuffer<gpu::PlantData>, the description's plants by cell) and the slots'
    // (StructuredBuffer<gpu::PlantSlot>), for the tables' header.
    rhi::BufferHandle Plants() const { return mPlants; }
    rhi::BufferHandle Slots() const { return mSlots; }
    // Where the wind has moved the instances (written every frame it blows): per slot the index of its transforms
    // (StructuredBuffer<uint>, kPlantNoBone: at rest), and theirs (StructuredBuffer<gpu::PlantPosedRows>).
    rhi::BufferHandle Posed() const { return mPosed; }
    rhi::BufferHandle PosedRows() const { return mPosedRows; }
    // The TLAS's first build, from the initial state, after the meshes' BLAS (whose bounds it reads) on `cmd`.
    void RecordInitialBuild(rhi::CommandList& cmd);
    // The terrain whose passes run first (its BLAS, built again in some frames, is an instance of the TLAS).
    void SetTerrain(TerrainScene* terrain) { mTerrain = terrain; }
    // The wind from the next frame on (SceneDesc::dynamics.wind), and the seconds each frame advances it.
    void SetWind(const Wind& wind) { mWind = wind; }
    void SetTimeStep(float seconds) { mStep = std::max(seconds, 0.0f); }

    void AskForPipelines(const std::filesystem::path& shaderRoot) override;
    bool WaitForPipelines() override;
    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;
    // As read back: the frame the counts describe is a few frames old (frame 0: none yet).
    const ForestStats& GetStats() const { return mStats; }
    u64 GeometryBytes() const { return mBytes; }

private:
    struct Pipelines
    {
        LazyComputePipeline begin;
        LazyComputePipeline stream;
        LazyComputePipeline cells;
        LazyComputePipeline select;
        LazyComputePipeline allocate;
        LazyComputePipeline collect;
        LazyComputePipeline finish;
        ScenePipelines needed; // for the geometry
        bool loaded = false;
    };
    void LoadPipelines(const std::filesystem::path& shaderRoot);
    void ReadStats(u64 frame);

    rhi::Device& mDevice;
    std::string mName;
    u64* mGeometryVersion = nullptr;
    u64* mMotionVersion = nullptr;
    TerrainScene* mTerrain = nullptr;
    u32 mTerrainInstance = ~0u;
    std::shared_ptr<const Forest> mDescription; // while it has layers
    std::unique_ptr<ForestNearPlants> mNear;    // theirs about the camera
    u32 mChunks = 0;
    u32 mChunkLive = 0; // the chunks' first word in mLive
    u32 mPlantCount = 0;
    u32 mCapacity = 0;
    u32 mSlotBase = 0;
    u32 mRegularCount = 0;
    u32 mL0Count = 0; // partitions for plants at full detail
    u32 mCellCount = 0;
    WorldPosition mOrigin;
    Pipelines mPipelines;

    rhi::AccelStructHandle mTlas; // the partitioned TLAS
    rhi::BufferHandle mInfo;      // StructuredBuffer<gpu::ForestInfo>
    rhi::BufferHandle mPlants;
    rhi::BufferHandle mCells;
    rhi::BufferHandle mCellRanges;
    rhi::BufferHandle mCellPartitions;
    rhi::BufferHandle mCellList;
    rhi::BufferHandle mModels;
    rhi::BufferHandle mLevels;
    rhi::BufferHandle mPartTlas;
    rhi::BufferHandle mState;
    rhi::BufferHandle mSlots;
    rhi::BufferHandle mSlotPartitions;
    rhi::BufferHandle mPosed;
    rhi::BufferHandle mPosedRows;
    rhi::BufferHandle mRing;
    rhi::BufferHandle mLive;
    rhi::BufferHandle mL0Stack;
    rhi::BufferHandle mCounters;
    rhi::BufferHandle mRequests;
    rhi::BufferHandle mWrites;
    rhi::BufferHandle mOps;
    rhi::BufferHandle mScratch;
    rhi::BufferHandle mToken;
    rhi::BufferHandle mInitialWrites; // the first build's arguments (gone after it)
    u32 mInitialCount = 0;
    std::vector<rhi::BufferHandle> mReadbacks; // a ring: per frame, the counters and the arguments' count
    std::vector<u64> mReadbackFrames;
    std::vector<u64> mReadbackMoves; // of mNear
    Tables mTables;                  // the shading's (Scene's)
    Wind mWind;
    WindClock mClock;
    double mTime = 0.0; // seconds the wind has blown
    float mStep = 0.0f;
    gpu::PlantWindFrame mWindFrame{}; // the last frame's
    bool mPosedWarned = false;
    bool mNearWarned = false;
    bool mRoomWarned = false;
    bool mMoves = false; // some level moves (kForestLevelMoves)
    u64 mFrame = 0;
    u64 mSince = 0;        // the first frame with the exact levels for the camera where it is, among the layers' plants
    bool mSettled = false; // a frame with the camera where it is changed nothing (read back): the passes stand aside
    hlsl::float3 mLastEye{};
    ForestStats mStats;
    u64 mBytes = 0;
};

} // namespace air::renderer
