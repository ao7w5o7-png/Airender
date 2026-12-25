#pragma once

// The GPU side of a scene's clustered meshes (docs/architecture.md §8.22). Internal to the renderer:
// Scene owns one when its description has clustered meshes.
//
// Every frame, before the features (GpuScene::framePasses):
//   1. Streaming. What the traversal of earlier frames needed (a bit per group, read back a few frames
//      later) decides which groups to read from the ClusterGeometry's source (Normal-priority tasks, or the
//      device's rhi::FileReader straight into the pool: ClusterSettings::fileReads), coarse before fine and
//      once their parents are loading or resident (a chain of levels streams in together);
//      read groups are copied into the geometry pool, their clusters' CLAS sizes measured on the GPU
//      (GetSizes), and once those are read back and its parents are resident (or built in the same frame)
//      the CLAS are built into the CLAS pool at places the CPU chose: the group is resident. When a pool is
//      full, groups nobody needed for longest (and no resident group depends on) make room; loads no
//      longer needed are dropped. When the needed groups would not fit the pools, the level of detail
//      coarsens everywhere alike until they do (UpdateLodScale), rather than stalling half refined.
//   2. Level of detail (ClusterSeed, ClusterTraverse.hlsl): per instance, its mesh's coarse BLAS when its
//      finer groups are all fine enough, a shared level's when one is, else a traversal of its trees picking clusters.
//   3. The cluster BLAS (ClusterScan, ClusterFill, BuildBlasFromClas): a traversed instance whose picks are what
//      its BLAS was built from (their count and hash, ClusterBlasBuilt) keeps it; the others are built from their
//      picked clusters' CLAS, in place into their blocks of the BLAS pool (explicit destinations; the CPU sizes the
//      blocks from the counts read back, ClusterBlasPool), or in the frame's arena while they have no block that
//      holds them (implicit destinations). Then the TLAS instances (ClusterInstances.hlsl) and the TLAS.
//      The picks' hash is ClusterHash's; a partitioned TLAS takes the frame's changes ClusterTlasOps writes. A frame
//      whose cut cannot have changed builds neither BLAS nor TLAS (keepBuild; moved regular instances still change
//      the TLAS).
//
// A resident cluster's slot is its CLAS's geometry index: the path tracer reads its triangle from the
// slot table and the geometry pool (InstanceData::flags & kInstanceClustered).

#include "ScenePipelines.h"
#include "TlasRefits.h"
#include "air/core/RangeAllocator.h"
#include "air/core/TaskSystem.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/ClusterBlasPool.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/ClusterSettings.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/TlasPartitions.h"
#include "air/rhi/RHIFileReads.h"

#include <array>
#include <chrono>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace air::renderer
{

// A clustered instance's world bounds over every level of detail of its mesh: the box of the source's vertices (every
// level's are the source's), a little wider. A partitioned TLAS takes them as the instance's explicit bounds.
InstanceBounds ClusterInstanceBounds(const ClusteredMesh& mesh, const ClusterInstance& instance);

// The regular instances' places after the render origin moved, kept until a frame's graph writes them (ClusterScene,
// DynamicScene and SurfaceTlas, the terrain's and the sea's, hold them for the TLAS each builds): writes the TLAS
// instances of `ranges` (first, count) from `moves` into `descs` and those of their InstanceData that `data` holds (the
// scene's first) into `instances`, then clears the three.
void UploadRegularMoves(rdg::RenderGraph& graph, rdg::BufferRef descs, rdg::BufferRef instances,
                        std::vector<gpu::InstanceData>& data, std::vector<u8>& moves,
                        std::vector<std::pair<u32, u32>>& ranges);

// Instances that come and go after the scene is made (a world's cells, docs/architecture.md §8.29): `capacity` slots
// after SceneDesc::clusterInstances, empty until AddInstance fills one; `materialBase` per mesh as WorldDesc's. With
// a partitioned TLAS, `partitions` of its partitions from `firstPartition` on are the cells' (AddPartition).
struct ClusterStreaming
{
    u32 capacity = 0;
    std::vector<u32> materialBase;
    u32 firstPartition = 0;
    u32 partitions = 0;
    // Per mesh, the most of its instances the slots hold at once (a world's HLODs: one); empty or 0: any number. Sizes
    // what its instances may need (shared levels, draw lists).
    std::vector<u32> meshInstances;
};

class ClusterScene final : public SceneFramePasses
{
public:
    // `firstTlasIndex`: the TLAS / InstanceData index of the first clustered instance (the regular
    // instances come first). `regularInstances`: theirs, in kTlasInstanceBytes each, written by the CPU.
    // `version`: GpuScene::geometryVersion, bumped in frames whose resident groups change.
    // `tlasPartitions` (per TLAS instance: the regular ones, then the clustered): `tlas` is a partitioned TLAS
    // (rhi::PartitionedTlasDesc) of these partitions, which every frame brings up to date in place; empty: a TLAS
    // built anew every frame the cut or the regular instances change. `micromaps`: the cut out clusters' opacity
    // micromaps (SceneDesc::clusterMicromaps), which the CLAS builds link; it outlives the scene.
    ClusterScene(rhi::Device& device, const SceneDesc& desc, const ClusterSettings& settings, u32 firstTlasIndex,
                 std::span<const u8> regularInstances, rhi::AccelStructHandle tlas, std::span<const u32> tlasPartitions,
                 u64* version, const ClusterStreaming& streaming = {},
                 const class ClusterOpacityMicromapSet* micromaps = nullptr);
    ~ClusterScene() override;
    ClusterScene(const ClusterScene&) = delete;
    ClusterScene& operator=(const ClusterScene&) = delete;

    // The InstanceData of clustered instance i.
    gpu::InstanceData MakeInstanceData(u32 instance) const;

    // Streamed instances (ClusterStreaming, ClusterSceneStreaming.cpp), between frames on the frame thread: an instance
    // takes a free slot (its clustered instance index; kInvalidIndex: none free) and gives it back. Both reach the GPU
    // with the next frame's passes (Clusters.UpdateInstances writes the instance's tables and its InstanceData into the
    // scene's, SetSceneInstances, at firstTlasIndex + slot); a slot given back is inactive in the TLAS from then on,
    // and taken again only kSlotQuarantine frames later (temporal reuse may still read the instance it held by its
    // index). With a partitioned TLAS an instance lies in `partition` (its cell's, from AddPartition), a slot given
    // back in the global partition, disabled.
    u32 AddInstance(const ClusterInstance& instance, u32 partition = rhi::kPtlasGlobalPartition);
    // `sways` is set when AddInstance takes a plant that sways (GpuScene::streamedPlantsSway).
    void ReportSway(bool* sways) { mStreamedSways = sways; }
    void RemoveInstance(u32 slot);
    u32 FreeSlots(); // free now (out of quarantine)
    // A cell's partition of a partitioned TLAS (kPtlasGlobalPartition: the TLAS has no partitions; false: none free),
    // given back once its instances are: taken again kPartitionQuarantine frames later, after the TLAS build that moved
    // them out.
    bool AddPartition(u32& partition);
    void RemovePartition(u32 partition);
    static constexpr u32 kPartitionQuarantine = 2;
    u32 StreamedCapacity() const { return mStreamedCapacity; }
    u32 StreamedInstances() const { return mStreamedActive; }
    void SetSceneInstances(rhi::BufferHandle sceneInstances) { mSceneInstances = sceneInstances; }
    static constexpr u32 kSlotQuarantine = 32;
    // The render origin moved (Scene::FollowCamera, docs/architecture.md §8.29): the fixed instances' transforms
    // relative to `origin` (in the description's coordinates), and the regular instances' InstanceData and TLAS
    // instances as the scene made them there, all written by the next frame's passes (those in `ranges` only, (first,
    // count) pairs: the dynamics move their bodies themselves). A streamed instance moves with MoveInstance. Their BLAS
    // stay (they are in object space).
    void MoveOrigin(const WorldPosition& origin, std::vector<gpu::InstanceData> regularData,
                    std::vector<u8> regularDescs, std::vector<std::pair<u32, u32>> ranges);
    void MoveInstance(u32 slot, const float transform[3][4]);
    // A streamed instance smaller than a pixel or two (WorldStreamer) leaves the TLAS and takes no cut, its slot kept
    // (kClusterInstanceDropped), and comes back; written by the next frame's passes like a move.
    void SetInstanceDropped(u32 slot, bool dropped);
    // The camera's cut angle (ClusterErrorAngles with the scale the pools allow): an object-space error e of an
    // instance of scale s is fine enough at distance d where e * s <= d * angle.
    float ViewErrorAngle(float verticalFov, u32 renderHeight, u32 outputHeight) const;

    void SetSettings(const ClusterSettings& settings);
    ClusterStats GetStats() const { return mStats; }
    bool IsStreaming() const;
    // The memory-driven scale's other user, a terrain (TerrainScene), which cuts at ClusterStats::lodScale: the share
    // of its fullest pool its last cut needed at the scale it used. The one scale grows when either side's pools fill
    // and comes down only as far as both have room (UpdateLodScale).
    void ReportLodFill(float usedScale, double fill)
    {
        mOtherLodScale = usedScale;
        mOtherLodFill = fill;
    }

    void AskForPipelines(const std::filesystem::path& shaderRoot) override;
    bool WaitForPipelines() override;
    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;

    // A scene's dynamics (DynamicScene) trace the TLAS an earlier frame built before this frame's passes change what it
    // is made of: they import those resources first, declare reading them, and hand the same imports on here, so that
    // this frame's uploads and builds wait for their reads. `regularDescs` the regular instances' TLAS instances they
    // rewrite.
    struct Traced
    {
        rdg::BufferRef slots;
        rdg::BufferRef pool;
        rdg::BufferRef clasPool;
        rdg::BufferRef blas;
        rdg::BufferRef blasPool;
        rdg::BufferRef coarseBlas;
        rdg::BufferRef sharedBlas;
        rdg::BufferRef regularDescs;
        rdg::BufferRef tlasToken;
    };
    Traced ImportTraced(rdg::RenderGraph& graph);
    // `moved`: the regular instances' TLAS instances changed, so the TLAS is built even where the cut is kept, and not
    // refit where some of them `came`, went or jumped; `instances` the scene's InstanceData they wrote, which the TLAS
    // build declares reading (back in SRVCompute for the features, which read it untracked). `detailGrid` (bindless SRV
    // `detailGridIndex`): the cells where the bodies rest on clustered geometry (BuildDetailGrid), whose cut is no
    // coarser there than ClusterSettings::detailError whatever the camera sees; `detailVersion` changes when cells were
    // set: the cut is built again. `terrainBlas`: the terrain's cluster BLAS, valid in frames that built it again
    // (TerrainScene), when the TLAS is built after it.
    struct DynamicInput
    {
        bool moved = false;
        bool came = false;
        rdg::BufferRef instances;
        rdg::BufferRef detailGrid;
        u32 detailGridIndex = 0;
        u64 detailVersion = 0;
        rdg::BufferRef terrainBlas;
        rdg::BufferRef oceanBlas;                // the sea's, as the terrain's (OceanScene)
        const class OceanScene* ocean = nullptr; // it came into the TLAS or left it (OceanScene::TracedChanged)
    };
    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot, const DynamicInput& dynamic);
    bool CoarseReady() const { return mStats.coarseReady; }
    rhi::BufferHandle RegularDescs() const { return mRegularDescs; } // raw, rhi::kTlasInstanceBytes each

private:
    enum class GroupState : u8
    {
        Absent,
        Reading,  // a task copies its geometry out of the source (a FileReader's: waits for room in the pool)
        Read,     // its geometry is in memory, waiting for its upload
        Arriving, // the FileReader reads its geometry into its place in the pool
        Sizing,   // uploaded, its CLAS sizes measured; waiting for the readback
        Resident, // CLAS built: drawn
    };
    struct GroupRuntime
    {
        GroupState state = GroupState::Absent;
        bool pinned = false;      // a coarsest group: always resident
        u16 residentChildren = 0; // groups that depend on it being resident (loading or resident)
        u32 mesh = 0;
        u32 local = 0; // in its mesh
        u32 firstSlot = ~0u;
        u64 geometryOffset = RangeAllocator::kFailed;
        u64 clasOffset = RangeAllocator::kFailed;
        u64 clasBytes = 0;        // its clusters' CLAS (mSlotClasSizes), once their sizes arrived
        u64 sizingFrame = 0;      // the frame whose readback holds its CLAS sizes
        u32 sizingIndex = 0;      // its first cluster's entry in them
        u32 lastNeeded = 0;       // frame
        u32 builtFrame = ~0u;     // the frame its CLAS build was taken into (resident at its end)
        u32 requestFrame = 0;     // the frame its load started (ClusterStats' latency)
        std::vector<u8> geometry; // Read: its vertices and triangles
    };
    struct ReadBatch // groups a Background task reads
    {
        std::vector<u32> groups;
        std::vector<std::vector<u8>> bytes;
        double milliseconds = 0.0; // the task's, once it completed
        TaskHandle task;
    };
    struct Readback // one frame's: feedback, needed bits, CLAS sizes
    {
        rhi::BufferHandle buffer;
        u64 frame = ~0ull;
        float lodScale = 1.0f; // the frame's mLodScale
        bool built = false;    // the frame built the cluster BLAS (its ClusterBlasCounts are its builds')
        u32 sizeCount = 0;
        std::vector<u32> sizingGroups; // the groups sized in that frame, in the order of their sizes
        // ClusterSettings::validate: the BLAS arguments and CLAS address arrays, and which CLAS address was
        // which mesh's then.
        rhi::BufferHandle validation;
        std::vector<std::pair<u64, u32>> clasMeshes; // sorted by address
        std::vector<gpu::ClusterBlasRecord> records; // the instances' BLAS records then
    };
    struct Pipelines
    {
        LazyComputePipeline clear, update, seed, traverse, hash, scan, fill, instances, tlasOps, drawList;
        ScenePipelines needed; // for the geometry
        bool loaded = false;
    };

    void CreateResources(std::span<const u8> regularInstances, std::span<const Material> materials,
                         std::span<const u32> tlasPartitions);
    void LoadPipelines(const std::filesystem::path& shaderRoot);
    u32 GlobalGroup(u32 mesh, u32 local) const { return mMeshGroupBase[mesh] + local; }
    const ClusterGroup& Group(u32 group) const;
    // Streaming steps, on the frame thread.
    void ReadFeedback(u64 frame);
    void CompleteReads();
    void PlanLoads(u64 frame);
    void StartLoad(u32 group); // Absent -> Reading: its parents count it as depending on them
    // The FileReader's steps (ClusterSettings::fileReads): the frame's start submits the reads the last frame
    // queued and takes what arrived; the uploads take what arrived since, size it, and queue reads into the pool. A
    // failed read drops the reader (TakeArrivedReads is then false): its groups are read again by tasks.
    void SubmitFileReads();
    void SubmitQueuedReads(bool afterGpuWork); // rhi::FileReader::Submit
    bool TakeArrivedReads();
    void ReadIntoPool(u64 frame, std::vector<u32>& sizing, u32& sizingClusters);
    void DropFileReader(const std::string& why);
    bool MakeRoom(u64 geometryBytes, u64 clasBytes, u32 slots, u64 frame);
    void Evict(u32 group);
    void ReleaseLoad(u32 group);
    // A group loading or resident has its parents loading or resident; one of them gone (no room, no longer
    // needed), it cannot become resident.
    bool ParentGone(u32 group) const;
    // A load in progress no traversal needed lately (its level of detail coarsened, the camera moved).
    bool Unneeded(u32 group, u64 frame) const
    {
        return !mGroups[group].pinned && u64(mGroups[group].lastNeeded) + 2 < frame;
    }
    void UpdateLodScale(u64 neededGeometry, u64 neededClusters, u64 selected, float usedScale, u64 frame);
    void SetUpSharedLevels(const std::string& sceneName); // mShared and the groups it pins
    // 32-byte table records for the ClusterUpdate pass.
    void QueueGroupRecord(u32 group);
    void QueueSlotRecord(u32 slot, const gpu::ClusterSlotData& data);
    void QueueBlasRecord(u32 instance); // its block as mBlasBlocks has it
    gpu::ClusterSlotData MakeSlot(u32 group, u32 cluster) const;
    u64 ClasAddress(u32 group, u32 cluster) const; // of a group with its CLAS placed
    void WriteClasArgs(u32 group, u8* out, u64 vertexBase) const;
    void UpdateStats();
    void Validate(const Readback& readback, u64 source);
    // Streamed instances (ClusterSceneStreaming.cpp): the slots' setup, the pass writing the frame's added and removed
    // instances (returns the scene's InstanceData it wrote, which the TLAS build reads; else invalid), and a readback's
    // counts without those of slots that changed hands since its frame.
    void SetUpStreaming(const ClusterStreaming& streaming, std::span<const Material> materials,
                        std::span<const u32> tlasPartitions);
    // The TLAS instances (a partitioned TLAS: what it holds), its partitions and the clustered instances' bounds, as
    // the frame imported them (the last two only with a partitioned TLAS).
    struct TlasRefs
    {
        rdg::BufferRef descs;
        rdg::BufferRef partitions;
        rdg::BufferRef bounds;
    };
    rdg::BufferRef AddInstanceUpdates(rdg::RenderGraph& graph, const std::filesystem::path& shaderRoot,
                                      rdg::BufferRef instanceTable, rdg::BufferRef regularDescs, const TlasRefs& tlas,
                                      const DynamicInput& dynamic);
    std::span<const u32> CurrentCounts(std::span<const u32> counts, u64 source);
    gpu::ClusterInstanceData MakeClusterInstanceData(u32 slot) const;

    rhi::Device& mDevice;
    std::shared_ptr<const ClusterGeometry> mGeometry;
    std::vector<ClusterInstance> mInstances;
    ClusterSettings mSettings;
    u32 mFirstTlasIndex = 0;
    u32 mRegularCount = 0;
    rhi::AccelStructHandle mTlas;
    u64* mVersion = nullptr;
    Pipelines mPipelines;

    // The scene's groups: per mesh its first global index; per group its runtime and global parents.
    std::vector<u32> mMeshGroupBase;
    std::vector<u32> mMeshNodeBase;
    std::vector<GroupRuntime> mGroups;
    std::vector<u32> mParentOffsets; // per group, into mParents (+1 at the end)
    std::vector<u32> mParents;
    std::vector<u32> mPinned; // the coarsest groups
    // The shared levels (ClusterSettings::sharedLevels), per mesh mMeshShared[mesh] .. mMeshShared[mesh + 1], their
    // clusters (scene group, cluster within it), and the groups they keep resident beyond the coarsest, coarse first.
    struct SharedLevel
    {
        u32 mesh = 0;
        float error = 0.0f;
        u32 firstCluster = 0; // mSharedClusters
        u32 clusterCount = 0;
        u32 triangles = 0;
    };
    std::vector<SharedLevel> mShared;
    std::vector<u32> mMeshShared;
    std::vector<std::pair<u32, u32>> mSharedClusters;
    std::vector<u32> mSharedPinned;
    u32 mTraverseIterations = 1;
    u32 mTotalRoots = 0;

    // Persistent GPU resources.
    rhi::BufferHandle mGroupTable;        // ClusterGroupData
    rhi::BufferHandle mNodeTable;         // ClusterNodeData
    rhi::BufferHandle mMeshTable;         // ClusterMeshData
    rhi::BufferHandle mRootTable;         // uint
    rhi::BufferHandle mInstanceTable;     // ClusterInstanceData
    rhi::BufferHandle mSlotTable;         // ClusterSlotData
    rhi::BufferHandle mSlotSpheres;       // float4 per slot: its cluster's sphere (slots::kClusterSlotSpheres)
    rhi::BufferHandle mGeometryPool;      // ByteAddressBuffer: ClusterVertex, uint8 triangles
    rhi::BufferHandle mClasPool;          // CLAS
    rhi::BufferHandle mBlas;              // the frame's arena: cluster BLAS of instances without a block that fits
    rhi::BufferHandle mBlasAddresses;     // the arena's, per argument
    rhi::BufferHandle mBlasPool;          // the instances' blocks (mBlasBlocks)
    rhi::BufferHandle mBlasRecords;       // per instance: ClusterBlasRecord, written by the CPU
    rhi::BufferHandle mBlasBuilt;         // per instance: ClusterBlasBuilt, written by ClusterScan
    rhi::BufferHandle mBlasHashes;        // per instance: its picks' 64-bit hash sum (ClusterHash), zeroed by the scan
    rhi::BufferHandle mBlasVerdicts;      // per instance: ClusterScan's, kept for frames that build nothing
    rhi::BufferHandle mBlasDestinations;  // the explicit build's blocks, per argument
    rhi::BufferHandle mBlasCounts;        // ClusterBlasCounts
    rhi::BufferHandle mBlasScratch;       // the explicit build's (the arena's is mScratch)
    rhi::BufferHandle mBlasSizes;         // ClusterSettings::validate: the explicit build's results' sizes
    rhi::BufferHandle mCoarseBlas;        // per mesh, built once
    rhi::BufferHandle mCoarseAddresses;   // per mesh (0 until built)
    rhi::BufferHandle mSharedTable;       // ClusterSharedData per shared level
    rhi::BufferHandle mSharedClusterList; // uint2 per shared level's cluster: (scene group, cluster within it)
    rhi::BufferHandle mSharedBlas;        // per shared level, built once
    rhi::BufferHandle mSharedAddresses;   // per shared level (0 until built)
    rhi::BufferHandle mScratch;
    rhi::BufferHandle mRegularDescs; // the regular instances' TLAS instances
    std::optional<Traced> mTraced;   // ImportTraced's, for this frame's graph
    const rdg::RenderGraph* mTracedGraph = nullptr;
    rhi::BufferHandle mTlasScratch;
    rhi::BufferHandle mTlasToken; // slots::kSceneTlasBuilt: written by the TLAS build, for the compute queue's tracers
    // Written by the GPU every frame and read by address by the cluster operations and the TLAS build: not
    // transients, whose aliased placements share addresses (the debug layer could not tell which resource
    // an address means, and would not check their states).
    // Raster views' draw list (ClusterDrawList.hlsl): per mesh its coarsest groups (uint2 ranges into a list
    // of scene group indices), and the list's capacity (the picks plus every instance's coarsest clusters).
    rhi::BufferHandle mMeshCoarse;
    rhi::BufferHandle mCoarseGroups;
    u32 mDrawCapacity = 0;
    rhi::BufferHandle mBlasArgs;  // BlasFromClasArgs: the explicit build's, then (from instance count) the arena's
    rhi::BufferHandle mTlasDescs; // the TLAS instances, regular and clustered (partitioned: what the TLAS holds)
    // A partitioned TLAS (ClusterTlasOps.hlsl): its partitions per TLAS instance, the clustered instances' bounds over
    // every level of detail (2 float4 each), the operations' arguments and entries (and their count, at byte 48).
    bool mPartitioned = false;
    bool mTlasBuilt = false; // its first (initial) build is done
    TlasRefits mTlasRefits;  // the TLAS built anew (not partitioned)
    rhi::BufferHandle mTlasPartitions;
    rhi::BufferHandle mTlasBounds;
    rhi::BufferHandle mTlasWrites;
    rhi::BufferHandle mTlasUpdates;
    rhi::BufferHandle mTlasOps;
    rhi::BufferHandle mClasSizes; // a frame's CLAS sizes (GetSizes), mMaxSizingPerFrame of them
    std::vector<Readback> mReadbacks;
    u64 mBlasResultBytes = 0;
    u64 mCoarseBlasBytes = 0;
    u64 mSharedBlasBytes = 0;
    u64 mScratchBytes = 0;
    u32 mMaxSizingPerFrame = 0; // clusters

    // Allocation of the pools and slots (CPU-owned: the GPU only reads where the CPU put things).
    RangeAllocator mGeometryAllocator;
    RangeAllocator mClasAllocator;
    RangeAllocator mSlotAllocator;
    // Per slot, its cluster's CLAS bytes (128-byte aligned) once its group's sizes arrived: a group's CLAS follow one
    // another from its clasOffset in its clusters' order (a vector per group sized was an allocation each, hundreds a
    // streaming frame). As long as the highest slot sized.
    std::vector<u32> mSlotClasSizes;
    std::unique_ptr<ClusterBlasPool> mBlasBlocks;
    std::vector<gpu::ClusterBlasRecord> mBlasRecordsCpu; // what mBlasRecords holds once the frame's records are written
    // ClusterSettings::validate: what each instance's block was last built from (its picks' slots, sorted, and their
    // CLAS), to check the instances whose BLAS was kept; the last frame validated.
    struct ValidatedBlas
    {
        bool valid = false;
        u32 generation = 0;
        std::vector<u32> slots;
        std::vector<u64> clas;
    };
    std::vector<ValidatedBlas> mValidatedBlas;
    u64 mValidatedFrame = ~0ull;
    std::vector<u32> mResident;      // resident groups, for eviction
    std::vector<u32> mEvictionOrder; // MakeRoom's candidates in frame mEvictionFrame, oldest first
    size_t mNextEviction = 0;
    u64 mEvictionFrame = ~0ull;
    std::vector<u32> mRequests;                            // needed and absent in the last feedback
    std::vector<u32> mMeshMaterialBase;                    // per mesh: its instances' ClusterInstance::materialBase
    const ClusterOpacityMicromapSet* mMicromaps = nullptr; // with micromaps: every CLAS operation allows them
    std::vector<u8> mCutoutMaterials;                      // per scene material: 1 for a cutout (gpu::kClusterCutout)
    std::vector<std::unique_ptr<ReadBatch>> mReads;        // stable: their tasks write into them
    std::vector<u32> mToUpload;                            // Read groups, oldest first
    // ClusterSettings::fileReads: the reader and the cache file it opened, the Reading groups waiting for room in the
    // pool, the Arriving ones with their reads' tickets (those queued in a frame that evicted get theirs when the next
    // one begins: their writes then wait for the frame's GPU work, whose dynamics may still trace the evicted groups),
    // the ticket of the reads that arrived, the groups to read again by tasks after a failure, and the last frame
    // that evicted a group (0: none), whose GPU work the reads' writes wait for until it is done.
    std::unique_ptr<rhi::FileReader> mReader;
    u32 mReaderFile = 0;
    std::vector<u32> mToRead;
    std::vector<std::pair<u32, u64>> mArriving;
    std::vector<u32> mQueuedReads;
    std::vector<rhi::FileReadRequest> mReadRequests;
    u64 mReadsArrived = 0;
    std::vector<u32> mReadAgain;
    u64 mLastEvictionFrame = 0;
    // The frames' start times (seconds since the scene was made), by frame modulo their count: the loads' latency.
    std::array<double, 4096> mFrameSeconds{};
    std::chrono::steady_clock::time_point mStartTime = std::chrono::steady_clock::now();
    std::vector<u32> mToBuild; // Sizing groups whose sizes arrived: their CLAS are built this frame
    // A frame's CLAS builds: the groups, their clusters' CLAS addresses in the groups' order, and the groups left for
    // a later frame; kept from frame to frame, as the requests, uploads and groups sized (a streaming frame built
    // hundreds of groups, each with a list of its own).
    struct ClasBuild
    {
        u32 group = 0;
        u32 firstAddress = 0; // in mClasBuildAddresses
        u32 addressCount = 0;
    };
    std::vector<ClasBuild> mClasBuilds;
    std::vector<u64> mClasBuildAddresses;
    std::vector<u32> mBuildsWaiting;
    std::vector<u32> mWanted;
    std::vector<u32> mSizing;
    std::vector<u8> mRecords; // this frame's table records
    u32 mRecordCount = 0;
    u32 mRequestedLastFeedback = 0;
    float mLodScale = 1.0f;      // ClusterStats::lodScale
    float mSceneLodScale = 1.0f; // SceneDesc::clusterLodScale
    u64 mLodHoldUntil = 0;       // no finer level of detail before this frame (the scale grew lately, the camera moved)
    // ReportLodFill's: the other user's fill (negative: none) at the scale it used.
    double mOtherLodFill = -1.0;
    float mOtherLodScale = 1.0f;
    float3 mLastCameraPosition{};
    float3 mLastCameraForward{};
    bool mCameraSeen = false;
    // The render origin mLastCameraPosition is relative to: MoveOrigin keeps the last camera where it was in the world,
    // so that the origin's step is no motion (the scale's hold, ClusterSettings::motionLod).
    WorldPosition mCameraOrigin;
    // The camera's motion in each of the last kMotionFrames frames (by frame modulo their count), and what the
    // traversal's requests take of them: the fastest translation and rotation, times ClusterSettings::motionLod.
    struct CameraMotion
    {
        float3 translation{};  // metres
        float rotation = 0.0f; // radians
    };
    static constexpr u32 kMotionFrames = 4;
    std::array<CameraMotion, kMotionFrames> mMotions{};
    CameraMotion mRequestMotion{};
    bool mCoarseBuilt = false;
    bool mSharedBuilt = false;
    bool mCoarseRequested = false;
    // The view and the detail grid's version (DynamicInput) the cluster BLAS and TLAS were last built for
    // (AddFramePasses keeps them while the cut cannot have changed), and whether there was a build.
    gpu::ClusterTraversalConstants mBuiltView{};
    u64 mBuiltDetailVersion = 0;
    u32 mFoliageInstances = 0; // cut out all over (kClusterInstanceFoliage)
    bool mBuilt = false;
    u64 mFrame = 0;
    ClusterStats mStats;

    // Streamed instances (ClusterStreaming): slots [mFixedInstances, mFixedInstances + mStreamedCapacity) of
    // mInstances; per mesh whether they may hold it and its foliage verdict; the free slots (taken lowest first) and
    // the ones in quarantine (with the frame they were given back); per slot whether it is held and the first frame of
    // its holder (a readback of an earlier frame counts another instance's picks there); the changes for the next
    // frame's passes, and the pass's pipeline (destroyed with the scene).
    struct OwnedPipeline
    {
        rhi::Device* device = nullptr;
        LazyComputePipeline pipeline;
        OwnedPipeline() = default;
        OwnedPipeline(const OwnedPipeline&) = delete;
        OwnedPipeline& operator=(const OwnedPipeline&) = delete;
        ~OwnedPipeline()
        {
            if (device)
            {
                pipeline.Destroy(*device);
            }
        }
    };
    u32 mFixedInstances = 0;
    u32 mStreamedCapacity = 0;
    u32 mStreamedActive = 0;
    bool* mStreamedSways = nullptr;
    std::vector<u8> mStreamedMeshes;
    std::vector<u32> mStreamedMost; // per mesh, the most streamed instances of it at once (ClusterStreaming)
    std::vector<u8> mMeshFoliage;
    std::vector<u8> mMeshCutout; // a part of a cutout material (kClusterInstanceCutout)
    std::vector<u32> mFreeSlots; // a min-heap
    std::deque<std::pair<u32, u64>> mQuarantine;
    std::vector<u8> mSlotActive;
    std::vector<u8> mSlotDropped;
    std::vector<u64> mSlotFrame;
    // A partitioned TLAS: each clustered instance's partition (the fixed ones' as made; a slot's its cell's), and the
    // cells' partitions free (taken lowest first) and in quarantine.
    std::vector<u32> mInstancePartitions;
    std::vector<u32> mFreePartitions; // a min-heap
    std::deque<std::pair<u32, u64>> mPartitionQuarantine;
    u32 mWorldPartitionEnd = 0;
    std::vector<u32> mInstanceUpdates;           // slots added or removed since the last frame's passes
    std::vector<u32> mInstanceMoves;             // instances whose transform alone changed (the render origin moved)
    std::vector<InstanceBounds> mCasterChanges;  // boxes of the instances that began or stopped casting since then
    std::vector<float3> mFixedTranslations;      // the fixed instances' as described, for the render origin
    std::vector<gpu::InstanceData> mRegularData; // the regular instances' after the render origin moved, until written
    std::vector<u8> mRegularMoves;               // and their TLAS instances
    std::vector<std::pair<u32, u32>> mRegularRanges; // of them, the ones to write
    std::vector<u32> mCountScratch;
    rhi::BufferHandle mSceneInstances;
    OwnedPipeline mInstanceUpdatePipeline;
};

} // namespace air::renderer
