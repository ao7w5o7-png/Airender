#pragma once

// The GPU side of a scene's clustered meshes (docs/architecture.md §8.22). Internal to the renderer:
// Scene owns one when its description has clustered meshes.
//
// Every frame, before the features (GpuScene::framePasses):
//   1. Streaming. What the traversal of earlier frames needed (a bit per group, read back a few frames
//      later) decides which groups to read from the ClusterGeometry's source (Normal-priority tasks), coarse
//      before fine and once their parents are loading or resident (a chain of levels streams in together);
//      read groups are copied into the geometry pool, their clusters' CLAS sizes measured on the GPU
//      (GetSizes), and once those are read back and its parents are resident (or built in the same frame)
//      the CLAS are built into the CLAS pool at places the CPU chose: the group is resident. When a pool is
//      full, groups nobody needed for longest (and no resident group depends on) make room; loads no
//      longer needed are dropped. When the needed groups would not fit the pools, the level of detail
//      coarsens everywhere alike until they do (UpdateLodScale), rather than stalling half refined.
//   2. Level of detail (ClusterSeed, ClusterTraverse.hlsl): per instance, its mesh's coarse BLAS when its
//      finer groups are all fine enough, else a traversal of its trees picking clusters.
//   3. A cluster BLAS per traversed instance from its picked clusters' CLAS (ClusterScan, ClusterFill,
//      BuildBlasFromClas), the TLAS instances (ClusterInstances.hlsl) and the TLAS.
//
// A resident cluster's slot is its CLAS's geometry index: the path tracer reads its triangle from the
// slot table and the geometry pool (InstanceData::flags & kInstanceClustered).

#include "air/core/RangeAllocator.h"
#include "air/core/TaskSystem.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Scene.h"
#include "air/renderer/ShaderLoader.h"

#include <filesystem>
#include <memory>
#include <vector>

namespace air::renderer
{

class ClusterScene final : public SceneFramePasses
{
public:
    // `firstTlasIndex`: the TLAS / InstanceData index of the first clustered instance (the regular
    // instances come first). `regularInstances`: theirs, in kTlasInstanceBytes each, written by the CPU.
    // `version`: GpuScene::geometryVersion, bumped in frames whose resident groups change.
    ClusterScene(rhi::Device& device, const SceneDesc& desc, const ClusterSettings& settings, u32 firstTlasIndex,
                 std::span<const u8> regularInstances, rhi::AccelStructHandle tlas, u64* version);
    ~ClusterScene() override;
    ClusterScene(const ClusterScene&) = delete;
    ClusterScene& operator=(const ClusterScene&) = delete;

    // The InstanceData of clustered instance i.
    gpu::InstanceData MakeInstanceData(u32 instance) const;

    void SetSettings(const ClusterSettings& settings);
    ClusterStats GetStats() const { return mStats; }
    bool IsStreaming() const;

    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;

private:
    enum class GroupState : u8
    {
        Absent,
        Reading,  // a task copies its geometry out of the source
        Read,     // its geometry is in memory, waiting for its upload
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
        u64 clasBytes = 0;
        u64 sizingFrame = 0;        // the frame whose readback holds its CLAS sizes
        u32 sizingIndex = 0;        // its first cluster's entry in them
        u32 lastNeeded = 0;         // frame
        u32 builtFrame = ~0u;       // the frame its CLAS build was taken into (resident at its end)
        std::vector<u8> geometry;   // Read: its vertices and triangles
        std::vector<u32> clasSizes; // per cluster, 128-byte aligned: its CLAS at clasOffset + the sum of those before
    };
    struct ReadBatch // groups a Background task reads
    {
        std::vector<u32> groups;
        std::vector<std::vector<u8>> bytes;
        TaskHandle task;
    };
    struct Readback // one frame's: feedback, needed bits, CLAS sizes
    {
        rhi::BufferHandle buffer;
        u64 frame = ~0ull;
        float lodScale = 1.0f; // the frame's mLodScale
        u32 sizeCount = 0;
        std::vector<u32> sizingGroups; // the groups sized in that frame, in the order of their sizes
        // ClusterSettings::validate: the BLAS arguments and CLAS address arrays, and which CLAS address was
        // which mesh's then.
        rhi::BufferHandle validation;
        std::vector<std::pair<u64, u32>> clasMeshes; // sorted by address
    };
    struct Pipelines
    {
        LazyComputePipeline clear, update, seed, traverse, scan, fill, instances, drawList;
        bool loaded = false;
    };

    void CreateResources(std::span<const u8> regularInstances);
    void LoadPipelines(const std::filesystem::path& shaderRoot);
    u32 GlobalGroup(u32 mesh, u32 local) const { return mMeshGroupBase[mesh] + local; }
    const ClusterGroup& Group(u32 group) const;
    // Streaming steps, on the frame thread.
    void ReadFeedback(u64 frame);
    void CompleteReads();
    void PlanLoads(u64 frame);
    void StartLoad(u32 group); // Absent -> Reading: its parents count it as depending on them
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
    void UpdateLodScale(u64 neededGeometry, u64 neededClusters, float usedScale, u64 frame);
    // 32-byte table records for the ClusterUpdate pass.
    void QueueGroupRecord(u32 group);
    void QueueSlotRecord(u32 slot, const gpu::ClusterSlotData& data);
    gpu::ClusterSlotData MakeSlot(u32 group, u32 cluster) const;
    u64 ClasAddress(u32 group, u32 cluster) const; // of a group with its CLAS placed
    void WriteClasArgs(u32 group, u8* out, u64 vertexBase) const;
    void UpdateStats();
    void Validate(const Readback& readback);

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
    u32 mTraverseIterations = 1;
    u32 mTotalRoots = 0;

    // Persistent GPU resources.
    rhi::BufferHandle mGroupTable;      // ClusterGroupData
    rhi::BufferHandle mNodeTable;       // ClusterNodeData
    rhi::BufferHandle mMeshTable;       // ClusterMeshData
    rhi::BufferHandle mRootTable;       // uint
    rhi::BufferHandle mInstanceTable;   // ClusterInstanceData
    rhi::BufferHandle mSlotTable;       // ClusterSlotData
    rhi::BufferHandle mGeometryPool;    // ByteAddressBuffer: ClusterVertex, uint8 triangles
    rhi::BufferHandle mClasPool;        // CLAS
    rhi::BufferHandle mBlas;            // this frame's cluster BLAS (implicit destinations)
    rhi::BufferHandle mBlasAddresses;   // per instance
    rhi::BufferHandle mCoarseBlas;      // per mesh, built once
    rhi::BufferHandle mCoarseAddresses; // per mesh (0 until built)
    rhi::BufferHandle mScratch;
    rhi::BufferHandle mRegularDescs; // the regular instances' TLAS instances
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
    rhi::BufferHandle mBlasArgs;  // per instance: BlasFromClasArgs
    rhi::BufferHandle mTlasDescs; // the TLAS instances, regular and clustered
    rhi::BufferHandle mClasSizes; // a frame's CLAS sizes (GetSizes), mMaxSizingPerFrame of them
    std::vector<Readback> mReadbacks;
    u64 mBlasResultBytes = 0;
    u64 mCoarseBlasBytes = 0;
    u64 mScratchBytes = 0;
    u32 mMaxSizingPerFrame = 0; // clusters

    // Allocation of the pools and slots (CPU-owned: the GPU only reads where the CPU put things).
    RangeAllocator mGeometryAllocator;
    RangeAllocator mClasAllocator;
    RangeAllocator mSlotAllocator;
    std::vector<u32> mResident;                     // resident groups, for eviction
    std::vector<u32> mRequests;                     // needed and absent in the last feedback
    std::vector<u32> mMeshMaterialBase;             // per mesh: its instances' ClusterInstance::materialBase
    std::vector<std::unique_ptr<ReadBatch>> mReads; // stable: their tasks write into them
    std::vector<u32> mToUpload;                     // Read groups, oldest first
    std::vector<u32> mToBuild; // Sizing groups whose sizes arrived: their CLAS are built this frame
    std::vector<u8> mRecords;  // this frame's table records
    u32 mRecordCount = 0;
    u32 mRequestedLastFeedback = 0;
    float mLodScale = 1.0f; // ClusterStats::lodScale
    u64 mLodHoldUntil = 0;  // no finer level of detail before this frame (the scale grew lately, the camera moved)
    float3 mLastCameraPosition{};
    float3 mLastCameraForward{};
    bool mCameraSeen = false;
    bool mCoarseBuilt = false;
    bool mCoarseRequested = false;
    u64 mFrame = 0;
    ClusterStats mStats;
};

} // namespace air::renderer
