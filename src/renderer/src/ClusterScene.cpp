// Clustered meshes on the GPU (ClusterScene.h): tables, streaming, level of detail, cluster BLAS and the
// frame's TLAS.

#include "ClusterScene.h"
#include "OceanScene.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/OpacityMicromaps.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/UploadQueue.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <iterator>
#include <limits>

namespace air::renderer
{

using rhi::Access;
using rhi::BufferUsage;

namespace
{

// D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS (rhi::kClusterBuildArgsBytes).
struct ClasBuildArgs
{
    u32 clusterId = 0;
    u32 clusterFlags = 0;
    u16 triangleCount = 0;
    u16 vertexCount = 0;
    u32 geometryIndexAndFlags = 0;
    u32 opacityMicromapBase = 0;
    u16 vertexStride = 0;
    u16 indexStride = 0;
    u16 opacityMicromapIndexStride = 0;
    u16 geometryIndexStride = 0;
    u16 positionTruncateBits = 0;
    u16 reserved = 0;
    u64 vertexBuffer = 0;
    u64 indexBuffer = 0;
    u64 geometryIndexArray = 0;
    u64 geometryIndexIndexBuffer = 0;
    u64 opacityMicromapArray = 0;
    u64 opacityMicromapIndexBuffer = 0;
};
static_assert(sizeof(ClasBuildArgs) == rhi::kClusterBuildArgsBytes);

// D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS.
struct BlasBuildArgs
{
    u32 clasCount = 0;
    u32 stride = 8;
    u64 addresses = 0;
};
static_assert(sizeof(BlasBuildArgs) == rhi::kBlasFromClasArgsBytes);

constexpr u32 kRecordBytes = 40;

// ClusterSettings::validate's readback of a frame (`n` instances): the cluster BLAS arguments (the explicit build's,
// then the arena's), each instance's pick count and verdict, the explicit build's destinations, the ClusterBlasCounts,
// the explicit build's results' sizes, the CLAS address array, the picks, the traversal's feedback and the fill's
// cursors.
struct ValidationLayout
{
    u64 args, counts, verdicts, destinations, blasCounts, sizes, clas, picks, state, cursors, total;
    ValidationLayout(u64 n, u64 maxSelected)
    {
        args = 0;
        counts = args + n * 2 * rhi::kBlasFromClasArgsBytes;
        verdicts = counts + n * 4;
        destinations = verdicts + n * 4;
        blasCounts = destinations + n * 8;
        sizes = blasCounts + sizeof(gpu::ClusterBlasCounts);
        clas = sizes + n * 8;
        picks = clas + maxSelected * 8;
        state = picks + maxSelected * 8;
        cursors = state + sizeof(gpu::ClusterFeedback);
        total = cursors + n * 4;
    }
};
constexpr u32 kMaxSizingPerFrame = 1u << 16; // clusters whose CLAS are sized or built in one frame
constexpr u64 kTlasOpsReadBytes = 32;        // a partitioned TLAS's operation entries (their counts: words 1 and 7)
constexpr u64 kNoOffset = RangeAllocator::kFailed;

float Length3(float x, float y, float z)
{
    return std::sqrt(x * x + y * y + z * z);
}

u32 Pack(float f)
{
    u32 u;
    std::memcpy(&u, &f, 4);
    return u;
}

// A conservative CLAS size where the device reported none (the Null backend).
u64 EstimateClasBytes(u32 triangles)
{
    return AlignUp(u64(triangles) * 64 + 256, rhi::kClasAlignment);
}

} // namespace

InstanceBounds ClusterInstanceBounds(const ClusteredMesh& mesh, const ClusterInstance& instance)
{
    // Room for rounding: positions stored or built with fewer mantissa bits than the source's.
    const float3 widen = hlsl::max(hlsl::abs(mesh.boundsMin), hlsl::abs(mesh.boundsMax)) * (1.0f / 4096.0f) + 1e-6f;
    return TransformBounds({mesh.boundsMin - widen, mesh.boundsMax + widen}, instance.transform);
}

ClusterScene::ClusterScene(rhi::Device& device, const SceneDesc& desc, const ClusterSettings& settings,
                           u32 firstTlasIndex, std::span<const u8> regularInstances, rhi::AccelStructHandle tlas,
                           std::span<const u32> tlasPartitions, u64* version, const ClusterStreaming& streaming,
                           const ClusterOpacityMicromapSet* micromaps)
    : mDevice(device), mGeometry(desc.clusterGeometry), mInstances(desc.clusterInstances), mSettings(settings),
      mFirstTlasIndex(firstTlasIndex), mRegularCount(u32(regularInstances.size() / rhi::kTlasInstanceBytes)),
      mTlas(tlas), mVersion(version), mTlasRefits(settings.tlasRefits)
{
    mMicromaps = micromaps != nullptr && micromaps->Any() ? micromaps : nullptr;
    AIR_CHECK(mGeometry, "ClusterScene without clustered meshes");
    AIR_CHECK(device.GetCapabilities().clusteredGeometry,
              "scene '{}' has clustered meshes, which need DeviceCaps::clusteredGeometry (D3D12: the preview "
              "Agility SDK, Developer Mode and a driver with DXR clustered geometry)",
              desc.name);
    // Every mesh's groups and nodes get scene-wide indices.
    u32 groups = 0;
    u32 nodes = 0;
    for (const ClusteredMesh& m : mGeometry->meshes)
    {
        mMeshGroupBase.push_back(groups);
        mMeshNodeBase.push_back(nodes);
        groups += u32(m.groups.size());
        nodes += u32(m.nodes.size());
        mTotalRoots += u32(m.roots.size());
    }
    mGroups.resize(groups);
    mParentOffsets.reserve(groups + 1);
    for (u32 mesh = 0; mesh < mGeometry->meshes.size(); ++mesh)
    {
        const ClusteredMesh& m = mGeometry->meshes[mesh];
        for (u32 g = 0; g < m.groups.size(); ++g)
        {
            GroupRuntime& r = mGroups[mMeshGroupBase[mesh] + g];
            r.mesh = mesh;
            r.local = g;
            r.pinned = m.groups[g].IsCoarsest();
            if (r.pinned)
            {
                mPinned.push_back(mMeshGroupBase[mesh] + g);
            }
            mParentOffsets.push_back(u32(mParents.size()));
            for (u32 p = 0; p < m.groups[g].parentCount; ++p)
            {
                mParents.push_back(mMeshGroupBase[mesh] + m.parents[m.groups[g].firstParent + p]);
            }
        }
        // The traversal takes one step per tree level: as many steps as the tallest tree.
        std::vector<std::pair<u32, u32>> stack;
        for (u32 root : m.roots)
        {
            stack.emplace_back(root, 1);
        }
        while (!stack.empty())
        {
            const auto [node, depth] = stack.back();
            stack.pop_back();
            mTraverseIterations = std::max(mTraverseIterations, depth);
            const ClusterNode& n = m.nodes[node];
            for (u32 c = 0; c < n.childCount; ++c)
            {
                stack.emplace_back(n.childOffset + c, depth + 1);
            }
        }
    }
    mParentOffsets.push_back(u32(mParents.size()));
    // A cluster's material comes with its mesh (its slot is shared by the mesh's instances): the instances
    // of a mesh share one material base.
    mMeshMaterialBase.assign(mGeometry->meshes.size(), ~0u);
    for (const ClusterInstance& in : mInstances)
    {
        u32& base = mMeshMaterialBase[in.mesh];
        if (base == ~0u)
        {
            base = in.materialBase;
        }
        else if (base != in.materialBase)
        {
            AIR_LOG(Warning, "Clusters", "instances of mesh {} use different materials: all take the first one's",
                    in.mesh);
        }
    }
    SetUpStreaming(streaming, desc.materials, // a world's slots after the fixed instances, its meshes' material bases
                   tlasPartitions);
    for (const Material& m : desc.materials)
    {
        mCutoutMaterials.push_back(m.IsCutout() ? 1 : 0);
    }
    mSceneLodScale = std::max(desc.clusterLodScale, 0.01f);
    const u64 budget = mDevice.GetVideoMemoryBudget().budgetBytes;
    ClusterPoolSizes pools = ClusterPoolBytes(mSettings, budget);
    // Pools sized by the budget need hold no more than every group at once, with room to spare (1.6 times: every group
    // resident fills them to 0.62, below the 0.65 under which the level of detail refines again): a scene of small
    // meshes many times instanced (the vegetation's forms, 77 MiB of geometry and 66 of CLAS) leaves the rest of the
    // budget to everything else instead of taking 45% of it, which pushed the terrain forest into paging.
    const u64 mib = 1ull << 20;
    const u64 whole = mGeometry->GeometryBytes() + u64(mGroups.size()) * 16;
    if (AlignUp(whole * 8 / 5 + 4 * mib, mib) < pools.geometryBytes) // a large scene (Zorah) streams as it was
    {
        u64 clasBytes = 0;
        for (const ClusteredMesh& m : mGeometry->meshes)
        {
            for (const ClusterRecord& c : m.clusters)
            {
                clasBytes += EstimateClasBytes(c.triangleCount); // above what the device builds (64 bytes a triangle)
            }
        }
        if (mSettings.geometryBytes == 0)
        {
            pools.geometryBytes = AlignUp(whole * 8 / 5 + 4 * mib, mib);
        }
        if (mSettings.clasBytes == 0)
        {
            pools.clasBytes = std::min(pools.clasBytes, AlignUp(std::max(clasBytes, whole * 2) * 8 / 5 + 4 * mib, mib));
        }
    }
    mSettings.geometryBytes = pools.geometryBytes;
    mSettings.clasBytes = pools.clasBytes;
    mGeometryAllocator.Reset(mSettings.geometryBytes);
    mClasAllocator.Reset(mSettings.clasBytes);
    mSlotAllocator.Reset(std::min(mSettings.maxSlots, gpu::kClusterMaxSlots));
    mMaxSizingPerFrame = kMaxSizingPerFrame;
    SetUpSharedLevels(desc.name);
    CreateResources(regularInstances, desc.materials, tlasPartitions); // (a mesh without a material base: ~0u)
    for (u32& base : mMeshMaterialBase) // then 0: its coarsest groups' slots (always resident) name a material
    {
        base = base == ~0u ? 0 : base;
    }
    // A cache file's groups straight into the pool, where the device has a reader (ClusterSettings::fileReads).
    mStats.reads = mGeometry->cachePath.empty() ? ClusterStats::Reads::Memory : ClusterStats::Reads::MappedFile;
    if (!mGeometry->cachePath.empty() && mSettings.fileReads != ClusterSettings::FileReads::Off)
    {
        mReader = mDevice.CreateFileReader();
        std::string problem;
        if (mReader && mReader->IsEmulated() && mSettings.fileReads != ClusterSettings::FileReads::On)
        {
            mReader.reset(); // the Null backend's reads nothing: tests ask for it
        }
        else if (mReader)
        {
            mReaderFile = mReader->OpenFile(mGeometry->cachePath, &problem);
            if (mReaderFile == ~0u)
            {
                AIR_LOG(Warning, "Clusters", "{}; tasks read the groups", problem);
                mReader.reset();
            }
        }
        if (mReader)
        {
            mStats.reads = ClusterStats::Reads::FileReader;
            AIR_LOG(Info, "Clusters", "'{}': groups read straight into the pool by {}", desc.name, mReader->Describe());
        }
    }
    UpdateStats();
    AIR_LOG(Info, "Clusters",
            "'{}': {} clustered instances ({} foliage) of {} meshes, {} groups ({} always resident), {} tree nodes, {} "
            "traversal steps; pools {} MiB geometry, {} MiB CLAS",
            desc.name, mInstances.size(), mFoliageInstances, mGeometry->meshes.size(), groups, mPinned.size(), nodes,
            mTraverseIterations, mSettings.geometryBytes >> 20, mSettings.clasBytes >> 20);
}

ClusterScene::~ClusterScene()
{
    mReader.reset(); // waits for its reads, which write the pool
    for (const std::unique_ptr<ReadBatch>& batch : mReads)
    {
        batch->task.Wait();
    }
    Pipelines& p = mPipelines;
    for (LazyComputePipeline* pipeline :
         {&p.clear, &p.update, &p.seed, &p.traverse, &p.hash, &p.scan, &p.fill, &p.instances, &p.tlasOps, &p.drawList})
    {
        pipeline->Destroy(mDevice);
    }
    for (rhi::BufferHandle b :
         {mGroupTable,        mNodeTable,        mMeshTable,      mRootTable,     mInstanceTable, mSlotTable,
          mGeometryPool,      mClasPool,         mBlas,           mBlasAddresses, mCoarseBlas,    mCoarseAddresses,
          mScratch,           mRegularDescs,     mTlasScratch,    mTlasToken,     mBlasArgs,      mTlasDescs,
          mClasSizes,         mMeshCoarse,       mCoarseGroups,   mBlasPool,      mBlasRecords,   mBlasBuilt,
          mBlasVerdicts,      mBlasDestinations, mBlasCounts,     mBlasScratch,   mBlasSizes,     mBlasHashes,
          mTlasPartitions,    mTlasBounds,       mTlasWrites,     mTlasUpdates,   mTlasOps,       mSharedTable,
          mSharedClusterList, mSharedBlas,       mSharedAddresses})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    if (mSlotSpheres.IsValid())
    {
        mDevice.DestroyBuffer(mSlotSpheres);
    }
    for (Readback& r : mReadbacks)
    {
        mDevice.DestroyBuffer(r.buffer);
        if (r.validation.IsValid())
        {
            mDevice.DestroyBuffer(r.validation);
        }
    }
}

const ClusterGroup& ClusterScene::Group(u32 group) const
{
    const GroupRuntime& r = mGroups[group];
    return mGeometry->meshes[r.mesh].groups[r.local];
}

void ClusterScene::SetUpSharedLevels(const std::string& sceneName)
{
    // The meshes of several instances share levels finer than their coarsest groups (ChooseSharedLevels). Their groups
    // stay resident, and so does every group that must be resident with them (their parents, up to the coarsest):
    // fewer levels where that would take more than an eighth of a pool.
    std::vector<u32> instancesOf(mGeometry->meshes.size(), 0);
    for (u32 i = 0; i < mFixedInstances; ++i)
    {
        ++instancesOf[mInstances[i].mesh];
    }
    for (u32 mesh = 0; mesh < mStreamedMost.size(); ++mesh) // any streamed slot may hold a world's mesh
    {
        instancesOf[mesh] += mStreamedMost[mesh];
    }
    u64 bytes = 0;
    u64 triangles = 0;
    for (u32 levels = mSettings.sharedLevels;; --levels)
    {
        mShared.clear();
        mMeshShared.clear();
        mSharedClusters.clear();
        mSharedPinned.clear();
        std::vector<u8> pin(mGroups.size(), 0);
        std::vector<u32> pending;
        triangles = 0;
        for (u32 mesh = 0; mesh < mGeometry->meshes.size(); ++mesh)
        {
            mMeshShared.push_back(u32(mShared.size()));
            if (instancesOf[mesh] < 2)
            {
                continue;
            }
            const u32 most = u32(std::min<u64>(mSettings.sharedTriangles,
                                               u64(mSettings.sharedTrianglesPerInstance) * instancesOf[mesh]));
            for (const ClusterSharedLevel& level : ChooseSharedLevels(mGeometry->meshes[mesh], levels, most))
            {
                mShared.push_back({.mesh = mesh,
                                   .error = level.error,
                                   .firstCluster = u32(mSharedClusters.size()),
                                   .clusterCount = u32(level.clusters.size()),
                                   .triangles = level.triangles});
                triangles += level.triangles;
                for (const auto& [local, cluster] : level.clusters)
                {
                    const u32 g = mMeshGroupBase[mesh] + local;
                    mSharedClusters.emplace_back(g, cluster);
                    if (pin[g] == 0)
                    {
                        pin[g] = 1;
                        pending.push_back(g);
                    }
                }
            }
        }
        mMeshShared.push_back(u32(mShared.size()));
        while (!pending.empty())
        {
            const u32 g = pending.back();
            pending.pop_back();
            for (u32 p = mParentOffsets[g]; p < mParentOffsets[g + 1]; ++p)
            {
                if (pin[mParents[p]] == 0)
                {
                    pin[mParents[p]] = 1;
                    pending.push_back(mParents[p]);
                }
            }
        }
        bytes = 0;
        for (u32 g = 0; g < mGroups.size(); ++g)
        {
            if (pin[g] != 0 && !mGroups[g].pinned)
            {
                mSharedPinned.push_back(g);
                bytes += Group(g).geometryBytes;
            }
        }
        if (bytes <= std::min(mSettings.geometryBytes, mSettings.clasBytes) / 8)
        {
            break; // (no levels pin nothing)
        }
    }
    for (const u32 g : mSharedPinned)
    {
        mGroups[g].pinned = true;
    }
    // Coarse first: PlanLoads reads them after the coarsest groups, parents before their children.
    std::stable_sort(mSharedPinned.begin(), mSharedPinned.end(),
                     [&](u32 a, u32 b) { return Group(a).depth > Group(b).depth; });
    AIR_CHECK(mShared.size() < gpu::kClusterBlasIndexMask, "{} shared levels", mShared.size());
    mStats.sharedLevels = u32(mShared.size());
    mStats.sharedGeometryBytes = bytes;
    if (!mShared.empty())
    {
        u32 meshes = 0;
        for (size_t m = 0; m + 1 < mMeshShared.size(); ++m)
        {
            meshes += mMeshShared[m + 1] > mMeshShared[m] ? 1 : 0;
        }
        AIR_LOG(Info, "Clusters",
                "'{}': {} shared levels of {} meshes ({} clusters, {} triangles), {} more groups always resident ({} "
                "MiB of geometry)",
                sceneName, mShared.size(), meshes, mSharedClusters.size(), triangles, mSharedPinned.size(),
                bytes >> 20);
    }
}

void ClusterScene::CreateResources(std::span<const u8> regularInstances, std::span<const Material> materials,
                                   std::span<const u32> tlasPartitions)
{
    UploadQueue uploads(mDevice);
    auto upload = [&](const void* data, u64 bytes, u32 stride, std::string name)
    {
        const rhi::BufferHandle b = mDevice.CreateBuffer(
            {.size = std::max<u64>(bytes, 16),
             .stride = stride,
             .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopyDst,
             .debugName = std::move(name)});
        AIR_CHECK(b.IsValid(), "out of video memory for the clustered meshes' tables");
        if (bytes > 0)
        {
            uploads.WriteBuffer(b, 0, {static_cast<const u8*>(data), size_t(bytes)});
        }
        return b;
    };

    // Groups (none resident), nodes, roots and meshes, scene-wide.
    std::vector<gpu::ClusterGroupData> groups(mGroups.size());
    std::vector<gpu::ClusterNodeData> nodes;
    std::vector<u32> roots;
    std::vector<gpu::ClusterMeshData> meshes;
    for (u32 mesh = 0; mesh < mGeometry->meshes.size(); ++mesh)
    {
        const ClusteredMesh& m = mGeometry->meshes[mesh];
        gpu::ClusterMeshData md{};
        md.firstRoot = u32(roots.size());
        md.rootCount = u32(m.roots.size());
        md.fineCenter = m.fine.center;
        md.fineRadius = m.fine.radius;
        md.fineError = m.fine.error;
        md.firstShared = mMeshShared[mesh];
        md.sharedCount = mMeshShared[mesh + 1] - mMeshShared[mesh];
        for (u32 g = 0; g < m.groups.size(); ++g)
        {
            const ClusterGroup& group = m.groups[g];
            gpu::ClusterGroupData& d = groups[mMeshGroupBase[mesh] + g];
            d.center = group.simplified.center;
            d.radius = group.simplified.radius;
            d.error = group.simplified.error;
            d.firstSlot = gpu::kClusterNotResident;
            d.clusterCount = group.clusterCount;
            if (group.IsCoarsest())
            {
                md.coarseClusters += group.clusterCount;
            }
        }
        for (const ClusterNode& n : m.nodes)
        {
            gpu::ClusterNodeData d{};
            d.center = n.bounds.center;
            d.radius = n.bounds.radius;
            d.error = n.bounds.error;
            d.group = n.group == gpu::kInvalidIndex ? gpu::kInvalidIndex : mMeshGroupBase[mesh] + n.group;
            d.childOffset = n.group == gpu::kInvalidIndex ? mMeshNodeBase[mesh] + n.childOffset : 0;
            d.childCount = n.childCount;
            nodes.push_back(d);
        }
        for (u32 r : m.roots)
        {
            roots.push_back(mMeshNodeBase[mesh] + r);
        }
        meshes.push_back(md);
    }
    // Per mesh (its instances share its material base): cut out all over (foliage), and with a part of a cutout
    // material, for the instances' flags here and wherever a slot is written again (MakeClusterInstanceData: streamed
    // instances, the render origin's moves), so that neither flag is lost there.
    mMeshFoliage.assign(mGeometry->meshes.size(), 0);
    mMeshCutout.assign(mGeometry->meshes.size(), 0);
    for (u32 mesh = 0; mesh < mGeometry->meshes.size(); ++mesh)
    {
        const u32 base = mMeshMaterialBase[mesh];
        const std::vector<u32>& parts = mGeometry->meshes[mesh].partMaterials;
        if (base != ~0u) // (~0u: no instance holds the mesh, nor may one stream in; its materials may not exist)
        {
            mMeshFoliage[mesh] =
                !parts.empty() && std::ranges::all_of(parts, [&](u32 p) { return materials[base + p].IsFoliage(); });
            mMeshCutout[mesh] = std::ranges::any_of(parts, [&](u32 p) { return materials[base + p].IsCutout(); });
        }
    }
    std::vector<gpu::ClusterInstanceData> instances;
    for (u32 i = 0; i < mInstances.size(); ++i)
    {
        const ClusterInstance& in = mInstances[i];
        gpu::ClusterInstanceData d{};
        d.objectToWorld0 = hlsl::float4(in.transform[0][0], in.transform[0][1], in.transform[0][2], in.transform[0][3]);
        d.objectToWorld1 = hlsl::float4(in.transform[1][0], in.transform[1][1], in.transform[1][2], in.transform[1][3]);
        d.objectToWorld2 = hlsl::float4(in.transform[2][0], in.transform[2][1], in.transform[2][2], in.transform[2][3]);
        d.mesh = in.mesh;
        d.tlasIndex = mFirstTlasIndex + i;
        const bool foliage = mMeshFoliage[in.mesh] != 0;
        const bool streamed = i >= mFixedInstances; // an empty slot until AddInstance fills it
        d.flags = (foliage ? gpu::kClusterInstanceFoliage : 0u) | (streamed ? gpu::kClusterInstanceInactive : 0u) |
                  (mMeshCutout[in.mesh] != 0 ? gpu::kClusterInstanceCutout : 0u) |
                  (in.sway.Moves() ? gpu::kClusterInstanceSways : 0u);
        mFoliageInstances += foliage && !streamed ? 1 : 0;
        d.scale = 0.0f;
        for (int c = 0; c < 3; ++c)
        {
            d.scale = std::max(d.scale, Length3(in.transform[0][c], in.transform[1][c], in.transform[2][c]));
        }
        instances.push_back(d);
    }
    mGroupTable = upload(groups.data(), groups.size() * sizeof(gpu::ClusterGroupData), sizeof(gpu::ClusterGroupData),
                         "Clusters.Groups");
    mNodeTable = upload(nodes.data(), nodes.size() * sizeof(gpu::ClusterNodeData), sizeof(gpu::ClusterNodeData),
                        "Clusters.Nodes");
    mRootTable = upload(roots.data(), roots.size() * sizeof(u32), sizeof(u32), "Clusters.Roots");
    mMeshTable = upload(meshes.data(), meshes.size() * sizeof(gpu::ClusterMeshData), sizeof(gpu::ClusterMeshData),
                        "Clusters.Meshes");
    mInstanceTable = upload(instances.data(), instances.size() * sizeof(gpu::ClusterInstanceData),
                            sizeof(gpu::ClusterInstanceData), "Clusters.Instances");
    std::vector<gpu::ClusterSlotData> noSlots(1);
    mSlotTable = mDevice.CreateBuffer({.size = u64(mSlotAllocator.Capacity()) * sizeof(gpu::ClusterSlotData),
                                       .stride = sizeof(gpu::ClusterSlotData),
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                       .debugName = "Clusters.Slots"});
    mSlotSpheres = mDevice.CreateBuffer({.size = u64(mSlotAllocator.Capacity()) * sizeof(hlsl::float4),
                                         .stride = sizeof(hlsl::float4),
                                         .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                         .debugName = "Clusters.SlotSpheres"});
    mRegularDescs = upload(regularInstances.data(), regularInstances.size(), 0, "Clusters.RegularInstances");
    std::vector<u64> zeros(mGeometry->meshes.size(), 0);
    mCoarseAddresses = upload(zeros.data(), zeros.size() * sizeof(u64), sizeof(u64), "Clusters.CoarseBlasAddresses");
    // The shared levels: their errors and clusters, and their BLAS (0 until built).
    {
        std::vector<gpu::ClusterSharedData> levels(std::max<size_t>(mShared.size(), 1), gpu::ClusterSharedData{});
        for (size_t s = 0; s < mShared.size(); ++s)
        {
            levels[s].error = mShared[s].error;
            levels[s].firstCluster = mShared[s].firstCluster;
            levels[s].clusterCount = mShared[s].clusterCount;
        }
        mSharedTable = upload(levels.data(), levels.size() * sizeof(gpu::ClusterSharedData),
                              sizeof(gpu::ClusterSharedData), "Clusters.SharedLevels");
        std::vector<u32> clusters;
        for (const auto& [group, cluster] : mSharedClusters)
        {
            clusters.push_back(group);
            clusters.push_back(cluster);
        }
        clusters.resize(std::max<size_t>(clusters.size(), 2), 0);
        mSharedClusterList =
            upload(clusters.data(), clusters.size() * sizeof(u32), 2 * sizeof(u32), "Clusters.SharedClusters");
        const std::vector<u64> unbuiltShared(levels.size(), 0);
        mSharedAddresses = upload(unbuiltShared.data(), unbuiltShared.size() * sizeof(u64), sizeof(u64),
                                  "Clusters.SharedBlasAddresses");
    }
    // No instance has a block or a BLAS built in one yet.
    mBlasRecordsCpu.assign(std::max<size_t>(mInstances.size(), 1), gpu::ClusterBlasRecord{});
    mBlasRecords = upload(mBlasRecordsCpu.data(), mBlasRecordsCpu.size() * sizeof(gpu::ClusterBlasRecord),
                          sizeof(gpu::ClusterBlasRecord), "Clusters.BlasRecords");
    const std::vector<gpu::ClusterBlasBuilt> unbuilt(mBlasRecordsCpu.size(), gpu::ClusterBlasBuilt{});
    mBlasBuilt = upload(unbuilt.data(), unbuilt.size() * sizeof(gpu::ClusterBlasBuilt), sizeof(gpu::ClusterBlasBuilt),
                        "Clusters.BlasBuilt");
    const std::vector<u64> noHashes(mBlasRecordsCpu.size(), 0);
    mBlasHashes = upload(noHashes.data(), noHashes.size() * sizeof(u64), 0, "Clusters.PickHashes");
    // Raster views' draw list: per mesh its coarsest groups; the list holds the picks and every instance's
    // coarsest or shared level's clusters.
    {
        std::vector<std::vector<u32>> coarseOf(mGeometry->meshes.size());
        std::vector<u64> coarseClusters(mGeometry->meshes.size(), 0);
        for (u32 g : mPinned)
        {
            coarseOf[mGroups[g].mesh].push_back(g);
            coarseClusters[mGroups[g].mesh] += Group(g).clusterCount;
        }
        std::vector<u32> meshCoarse;
        std::vector<u32> coarseGroups;
        for (const std::vector<u32>& groupsOfMesh : coarseOf)
        {
            meshCoarse.push_back(u32(coarseGroups.size()));
            meshCoarse.push_back(u32(groupsOfMesh.size()));
            coarseGroups.insert(coarseGroups.end(), groupsOfMesh.begin(), groupsOfMesh.end());
        }
        std::vector<u64> sharedClusters(mGeometry->meshes.size(), 0); // the most of any of its shared levels
        for (const SharedLevel& level : mShared)
        {
            sharedClusters[level.mesh] = std::max<u64>(sharedClusters[level.mesh], level.clusterCount);
        }
        u64 capacity = mSettings.maxSelected;
        for (u32 i = 0; i < mFixedInstances; ++i)
        {
            capacity += std::max(coarseClusters[mInstances[i].mesh], sharedClusters[mInstances[i].mesh]);
        }
        u64 streamedMost = 0; // a streamed slot may hold any of a world's meshes, but few slots its HLODs
        for (u32 mesh = 0; mesh < mStreamedMost.size(); ++mesh)
        {
            if (mStreamedMost[mesh] >= mStreamedCapacity)
            {
                streamedMost = std::max({streamedMost, coarseClusters[mesh], sharedClusters[mesh]});
            }
            else
            {
                capacity += u64(mStreamedMost[mesh]) * std::max(coarseClusters[mesh], sharedClusters[mesh]);
            }
        }
        capacity += u64(mStreamedCapacity) * streamedMost;
        mDrawCapacity = u32(std::min<u64>(capacity, 1u << 26));
        mMeshCoarse =
            upload(meshCoarse.data(), meshCoarse.size() * sizeof(u32), 2 * sizeof(u32), "Clusters.MeshCoarse");
        mCoarseGroups =
            upload(coarseGroups.data(), coarseGroups.size() * sizeof(u32), sizeof(u32), "Clusters.CoarseGroups");
    }
    // A partitioned TLAS: each instance's partition, and each clustered instance's bounds over every level of detail
    // (ClusterInstanceBounds), which its BLAS stays within whatever the cut.
    mPartitioned = !tlasPartitions.empty();
    if (mPartitioned)
    {
        AIR_CHECK(tlasPartitions.size() == mRegularCount + mInstances.size(),
                  "{} TLAS partitions for {} regular and {} clustered instances", tlasPartitions.size(), mRegularCount,
                  mInstances.size());
        mTlasPartitions = upload(tlasPartitions.data(), tlasPartitions.size_bytes(), 4, "Clusters.TlasPartitions");
        std::vector<hlsl::float4> bounds;
        bounds.reserve(mInstances.size() * 2);
        for (const ClusterInstance& in : mInstances)
        {
            const InstanceBounds world = ClusterInstanceBounds(mGeometry->meshes[in.mesh], in);
            bounds.emplace_back(world.min.x, world.min.y, world.min.z, 0.0f);
            bounds.emplace_back(world.max.x, world.max.y, world.max.z, 0.0f);
        }
        mTlasBounds =
            upload(bounds.data(), bounds.size() * sizeof(hlsl::float4), sizeof(hlsl::float4), "Clusters.TlasBounds");
        for (const u32 partition : tlasPartitions.first(mRegularCount + mFixedInstances)) // a world's: its cells'
        {
            if (partition == rhi::kPtlasGlobalPartition)
            {
                ++mStats.tlasGlobalInstances;
            }
            else
            {
                mStats.tlasPartitions = std::max(mStats.tlasPartitions, partition + 1);
            }
        }
        mStats.tlasPartitions = std::max(mStats.tlasPartitions, mWorldPartitionEnd);
    }
    uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
    uploads.WaitOnCpu(uploads.Submit());

    mGeometryPool = mDevice.CreateBuffer(
        {.size = mSettings.geometryBytes,
         .usage = BufferUsage::ShaderResource | BufferUsage::CopyDst | BufferUsage::AccelStructBuildInput,
         .debugName = "Clusters.GeometryPool"});
    mClasPool = mDevice.CreateBuffer(
        {.size = mSettings.clasBytes, .usage = BufferUsage::AccelStructStorage, .debugName = "Clusters.ClasPool"});
    AIR_CHECK(mSlotTable.IsValid() && mSlotSpheres.IsValid() && mGeometryPool.IsValid() && mClasPool.IsValid(),
              "out of video memory for the clustered meshes' pools ({} MiB geometry, {} MiB CLAS)",
              mSettings.geometryBytes >> 20, mSettings.clasBytes >> 20);

    // The cluster operations' worst cases: a frame's cluster BLAS (one per instance over the picked clusters, in the
    // arena or into blocks), the coarse BLAS (one per mesh), and a frame's CLAS sizes and builds.
    const u32 instanceCount = std::max<u32>(u32(mInstances.size()), 1);
    rhi::ClusterOpLimits blas{.type = rhi::ClusterOpType::BuildBlasFromClas,
                              .mode = rhi::ClusterOpMode::ImplicitDestinations,
                              .maxArgs = instanceCount,
                              .maxTotalClas = mSettings.maxSelected,
                              .maxClasPerBlas = mSettings.maxSelected,
                              .opacityMicromaps = mMicromaps != nullptr};
    const rhi::ClusterOpSizes blasSizes = mDevice.GetClusterOperationSizes(blas);
    u32 coarseTotal = 0;
    u32 coarseMax = 1;
    for (const gpu::ClusterMeshData& m : meshes)
    {
        coarseTotal += m.coarseClusters;
        coarseMax = std::max(coarseMax, m.coarseClusters);
    }
    rhi::ClusterOpLimits coarse = blas;
    coarse.maxArgs = std::max<u32>(u32(meshes.size()), 1);
    coarse.maxTotalClas = std::max<u32>(coarseTotal, 1);
    coarse.maxClasPerBlas = coarseMax;
    const rhi::ClusterOpSizes coarseSizes = mDevice.GetClusterOperationSizes(coarse);
    u32 sharedTotal = 0;
    u32 sharedMax = 1;
    for (const SharedLevel& level : mShared)
    {
        sharedTotal += level.clusterCount;
        sharedMax = std::max(sharedMax, level.clusterCount);
    }
    rhi::ClusterOpLimits sharedLimits = blas;
    sharedLimits.maxArgs = std::max<u32>(u32(mShared.size()), 1);
    sharedLimits.maxTotalClas = std::max<u32>(sharedTotal, 1);
    sharedLimits.maxClasPerBlas = sharedMax;
    const rhi::ClusterOpSizes sharedSizes = mDevice.GetClusterOperationSizes(sharedLimits);
    rhi::ClusterOpLimits clas{.type = rhi::ClusterOpType::BuildClas,
                              .mode = rhi::ClusterOpMode::GetSizes,
                              .maxArgs = mMaxSizingPerFrame,
                              .maxTrianglesPerCluster = gpu::kClusterMaxTriangles,
                              .maxVerticesPerCluster = gpu::kClusterMaxVertices,
                              .maxTotalTriangles = mMaxSizingPerFrame * gpu::kClusterMaxTriangles,
                              .maxTotalVertices = mMaxSizingPerFrame * gpu::kClusterMaxVertices,
                              .maxGeometryIndex = u32(mSlotAllocator.Capacity()) - 1,
                              .opacityMicromaps = mMicromaps != nullptr};
    const rhi::ClusterOpSizes sizing = mDevice.GetClusterOperationSizes(clas);
    clas.mode = rhi::ClusterOpMode::ExplicitDestinations;
    const rhi::ClusterOpSizes building = mDevice.GetClusterOperationSizes(clas);
    rhi::ClusterOpLimits blocks = blas;
    blocks.mode = rhi::ClusterOpMode::ExplicitDestinations;
    const rhi::ClusterOpSizes blockSizes = mDevice.GetClusterOperationSizes(blocks);
    blocks.mode = rhi::ClusterOpMode::GetSizes;
    const rhi::ClusterOpSizes blockSizing = mDevice.GetClusterOperationSizes(blocks);
    mBlasResultBytes = blasSizes.resultBytes;
    mCoarseBlasBytes = coarseSizes.resultBytes;
    mSharedBlasBytes = sharedSizes.resultBytes;
    mScratchBytes = std::max({blasSizes.scratchBytes, coarseSizes.scratchBytes, sharedSizes.scratchBytes,
                              sizing.scratchBytes, building.scratchBytes, u64(256)});
    mBlas = mDevice.CreateBuffer({.size = std::max<u64>(mBlasResultBytes, 256),
                                  .usage = BufferUsage::AccelStructStorage,
                                  .debugName = "Clusters.Blas"});
    mCoarseBlas = mDevice.CreateBuffer({.size = std::max<u64>(mCoarseBlasBytes, 256),
                                        .usage = BufferUsage::AccelStructStorage,
                                        .debugName = "Clusters.CoarseBlas"});
    mSharedBlas = mDevice.CreateBuffer({.size = std::max<u64>(mSharedBlasBytes, 256),
                                        .usage = BufferUsage::AccelStructStorage,
                                        .debugName = "Clusters.SharedBlas"});
    mBlasAddresses = mDevice.CreateBuffer({.size = u64(instanceCount) * 8,
                                           .stride = 8,
                                           .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                           .debugName = "Clusters.BlasAddresses"});
    // The blocks: as much room as the arena unless set (a block holds its instance's clusters and a quarter more).
    const u64 poolBytes =
        AlignUp(mSettings.blasBytes > 0 ? mSettings.blasBytes : std::max<u64>(mBlasResultBytes, 1u << 20),
                rhi::kClusterBlasAlignment);
    mBlasPool = mDevice.CreateBuffer(
        {.size = poolBytes, .usage = BufferUsage::AccelStructStorage, .debugName = "Clusters.BlasPool"});
    mBlasVerdicts = mDevice.CreateBuffer(
        {.size = u64(instanceCount) * 4,
         .stride = 4,
         .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
         .debugName = "Clusters.BlasVerdicts"});
    mBlasDestinations = mDevice.CreateBuffer(
        {.size = u64(instanceCount) * 8,
         .stride = 8,
         .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
         .debugName = "Clusters.BlasDestinations"});
    mBlasCounts = mDevice.CreateBuffer(
        {.size = sizeof(gpu::ClusterBlasCounts),
         .stride = 4,
         .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
         .debugName = "Clusters.BlasCounts"});
    mBlasScratch =
        mDevice.CreateBuffer({.size = std::max({blockSizes.scratchBytes, blockSizing.scratchBytes, u64(256)}),
                              .usage = BufferUsage::UnorderedAccess,
                              .debugName = "Clusters.BlasScratch"});
    mBlasBlocks = std::make_unique<ClusterBlasPool>(
        poolBytes, u32(mInstances.size()),
        [&device = mDevice, micromaps = mMicromaps != nullptr](u32 capacity)
        {
            return device
                .GetClusterOperationSizes({.type = rhi::ClusterOpType::BuildBlasFromClas,
                                           .mode = rhi::ClusterOpMode::ExplicitDestinations,
                                           .maxArgs = 1,
                                           .maxTotalClas = capacity,
                                           .maxClasPerBlas = capacity,
                                           .opacityMicromaps = micromaps})
                .resultBytes;
        },
        ClusterBlasPool::Policy{.reuseDelay = mDevice.GetFramesInFlight() + 1});
    mScratch = mDevice.CreateBuffer(
        {.size = mScratchBytes, .usage = BufferUsage::UnorderedAccess, .debugName = "Clusters.Scratch"});
    mTlasScratch = mDevice.CreateBuffer({.size = std::max<u64>(mDevice.GetAccelStructScratchSize(mTlas), 256),
                                         .usage = BufferUsage::UnorderedAccess,
                                         .debugName = "Clusters.TlasScratch"});
    mTlasToken = mDevice.CreateBuffer({.size = 256,
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                       .debugName = "Clusters.TlasBuilt"});
    mBlasArgs = mDevice.CreateBuffer(
        {.size = u64(instanceCount) * 2 * rhi::kBlasFromClasArgsBytes,
         .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
         .debugName = "Clusters.BlasArgs"});
    mTlasDescs = mDevice.CreateBuffer({.size = u64(mRegularCount + instanceCount) * rhi::kTlasInstanceBytes,
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                       .debugName = "Clusters.TlasInstances"});
    // A partitioned TLAS: room for an operation per instance (its partitions and bounds are uploaded with the tables).
    if (mPartitioned)
    {
        const BufferUsage arguments = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess;
        mTlasWrites = mDevice.CreateBuffer({.size = u64(mRegularCount + instanceCount) * rhi::kPtlasWriteInstanceBytes,
                                            .usage = arguments,
                                            .debugName = "Clusters.TlasWrites"});
        mTlasUpdates =
            mDevice.CreateBuffer({.size = std::max<u64>(u64(instanceCount) * rhi::kPtlasUpdateInstanceBytes, 16),
                                  .usage = arguments,
                                  .debugName = "Clusters.TlasUpdates"});
        mTlasOps = mDevice.CreateBuffer(
            {.size = 64, .usage = arguments | BufferUsage::CopySrc, .debugName = "Clusters.TlasOperations"});
        AIR_CHECK(mTlasWrites.IsValid() && mTlasUpdates.IsValid() && mTlasOps.IsValid(),
                  "out of video memory for the partitioned TLAS's operations");
    }
    mClasSizes = mDevice.CreateBuffer({.size = u64(mMaxSizingPerFrame) * 8,
                                       .stride = 8,
                                       .usage = BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
                                       .debugName = "Clusters.ClasSizes"});
    AIR_CHECK(mBlas.IsValid() && mCoarseBlas.IsValid() && mSharedBlas.IsValid() && mScratch.IsValid() &&
                  mBlasArgs.IsValid() && mTlasDescs.IsValid() && mClasSizes.IsValid() && mBlasPool.IsValid() &&
                  mBlasVerdicts.IsValid() && mBlasDestinations.IsValid() && mBlasCounts.IsValid() &&
                  mBlasScratch.IsValid(),
              "out of video memory for the clustered meshes' BLAS ({} MiB arena, {} MiB blocks)",
              mBlasResultBytes >> 20, poolBytes >> 20);

    // The persistent buffers start in the states every frame imports them in.
    {
        std::vector<rhi::Barrier> barriers = {
            rhi::Barrier::Buf(mSlotTable, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mSlotSpheres, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mGeometryPool, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mClasPool, Access::None, Access::AccelStructRead),
            rhi::Barrier::Buf(mBlas, Access::None, Access::AccelStructRead),
            rhi::Barrier::Buf(mCoarseBlas, Access::None, Access::AccelStructRead),
            rhi::Barrier::Buf(mSharedBlas, Access::None, Access::AccelStructRead),
            rhi::Barrier::Buf(mBlasAddresses, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mBlasPool, Access::None, Access::AccelStructRead),
            rhi::Barrier::Buf(mBlasVerdicts, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mBlasDestinations, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mBlasCounts, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mBlasScratch, Access::None, Access::UAVCompute),
            rhi::Barrier::Buf(mScratch, Access::None, Access::UAVCompute),
            rhi::Barrier::Buf(mTlasScratch, Access::None, Access::UAVCompute),
            rhi::Barrier::Buf(mTlasToken, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mBlasArgs, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mTlasDescs, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mClasSizes, Access::None, Access::UAVCompute),
        };
        if (mPartitioned)
        {
            for (const rhi::BufferHandle b : {mTlasWrites, mTlasUpdates, mTlasOps})
            {
                barriers.push_back(rhi::Barrier::Buf(b, Access::None, Access::SRVCompute));
            }
        }
        auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
        cmd->Begin();
        cmd->Barriers(barriers);
        cmd->End();
        rhi::CommandList* lists[] = {cmd.get()};
        mDevice.Submit(rhi::QueueType::Graphics, lists);
    }

    // A readback per frame in flight and then some: the feedback, the needed bits, the CLAS sizes, the cluster BLAS
    // builds and every instance's picks.
    const u64 neededWords = (mGroups.size() + 31) / 32;
    const u64 readbackBytes = sizeof(gpu::ClusterFeedback) + neededWords * 4 + u64(mMaxSizingPerFrame) * 8 +
                              sizeof(gpu::ClusterBlasCounts) + u64(instanceCount) * 4 + kTlasOpsReadBytes;
    for (u32 i = 0; i < mDevice.GetFramesInFlight() + 2; ++i)
    {
        Readback r;
        r.buffer = mDevice.CreateBuffer({.size = readbackBytes,
                                         .usage = BufferUsage::CopyDst,
                                         .memory = rhi::MemoryLocation::Readback,
                                         .debugName = std::format("Clusters.Readback[{}]", i)});
        AIR_CHECK(r.buffer.IsValid(), "out of memory for the clustered meshes' readback");
        mReadbacks.push_back(std::move(r));
    }
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    for (const Readback& r : mReadbacks)
    {
        const rhi::Barrier b = rhi::Barrier::Buf(r.buffer, Access::None, Access::CopyDst);
        cmd->Barriers({&b, 1});
    }
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
}

void ClusterScene::LoadPipelines(const std::filesystem::path& shaderRoot)
{
    if (mPipelines.loaded)
    {
        return;
    }
    const std::filesystem::path dir = shaderRoot / "renderer";
    Pipelines& p = mPipelines;
    p.clear.Load(mDevice, dir, "ClusterClear.cs", "Clusters.Clear", sizeof(gpu::ClusterClearConstants));
    p.update.Load(mDevice, dir, "ClusterUpdate.cs", "Clusters.Update", sizeof(gpu::ClusterUpdateConstants));
    p.seed.Load(mDevice, dir, "ClusterSeed.cs", "Clusters.Seed", sizeof(gpu::ClusterSeedConstants));
    p.traverse.Load(mDevice, dir, "ClusterTraverse.cs", "Clusters.Traverse", sizeof(gpu::ClusterTraverseConstants));
    p.hash.Load(mDevice, dir, "ClusterHash.cs", "Clusters.Hash", sizeof(gpu::ClusterHashConstants));
    p.scan.Load(mDevice, dir, "ClusterScan.cs", "Clusters.Scan", sizeof(gpu::ClusterScanConstants));
    p.fill.Load(mDevice, dir, "ClusterFill.cs", "Clusters.Fill", sizeof(gpu::ClusterFillConstants));
    p.instances.Load(mDevice, dir, "ClusterInstances.cs", "Clusters.Instances", sizeof(gpu::ClusterInstanceConstants));
    p.tlasOps.Load(mDevice, dir, "ClusterTlasOps.cs", "Clusters.TlasOps", sizeof(gpu::ClusterTlasOpsConstants));
    p.drawList.Load(mDevice, dir, "ClusterDrawList.cs", "Clusters.DrawList", sizeof(gpu::ClusterDrawListConstants));
    for (const LazyComputePipeline* pipeline :
         {&p.clear, &p.update, &p.seed, &p.traverse, &p.hash, &p.scan, &p.fill, &p.instances, &p.tlasOps, &p.drawList})
    {
        AIR_CHECK(pipeline->IsAvailable(),
                  "the clustered meshes' shaders are missing in {} (build the renderer's shaders)", dir.string());
    }
    p.loaded = true;
}

void ClusterScene::AskForPipelines(const std::filesystem::path& shaderRoot)
{
    if (mPipelines.loaded)
    {
        return;
    }
    LoadPipelines(shaderRoot);
    Pipelines& p = mPipelines;
    p.needed.Ask(mDevice, {&p.clear, &p.update, &p.seed, &p.traverse, &p.hash, &p.scan, &p.fill, &p.instances,
                           &p.tlasOps, &p.drawList});
}

bool ClusterScene::WaitForPipelines()
{
    return mPipelines.needed.Wait(mDevice, "the clustered meshes");
}

gpu::InstanceData ClusterScene::MakeInstanceData(u32 instance) const
{
    const ClusterInstance& in = mInstances[instance];
    Instance plain;
    std::memcpy(plain.transform, in.transform, sizeof(plain.transform));
    plain.material = in.materialBase;
    gpu::InstanceData data =
        renderer::MakeInstanceData(plain, mDevice.GetBindlessSRV(mSlotTable), mDevice.GetBindlessSRV(mGeometryPool));
    data.flags = gpu::kInstanceClustered;
    if (in.sway.Moves())
    {
        data.flags |= gpu::kInstanceSways;
        data.previousToWorld0 = {in.sway.foot[0], in.sway.foot[1], in.sway.foot[2], in.sway.height};
        data.previousToWorld1.x = in.sway.give;
    }
    return data;
}

void ClusterScene::SetSettings(const ClusterSettings& settings)
{
    // The pools are made once; the rest applies from the next frame.
    mSettings.lodPixels = settings.lodPixels;
    mSettings.offscreenLodScale = settings.offscreenLodScale;
    mSettings.shadowLodPixels = settings.shadowLodPixels;
    mSettings.motionLod = settings.motionLod;
    mSettings.detailError = settings.detailError;
    mSettings.streamBytesPerFrame = settings.streamBytesPerFrame;
    mSettings.readsPerFrame = settings.readsPerFrame;
    mSettings.validate = settings.validate;
}

bool ClusterScene::IsStreaming() const
{
    return !mReads.empty() || !mToUpload.empty() || !mToBuild.empty() || mStats.loading > 0 ||
           mRequestedLastFeedback > 0 || !mCoarseBuilt || (!mSharedBuilt && !mShared.empty()) || !mToRead.empty() ||
           !mArriving.empty() || !mQueuedReads.empty() || !mReadAgain.empty();
}

// --- Streaming -----------------------------------------------------------------------------------------

gpu::ClusterSlotData ClusterScene::MakeSlot(u32 group, u32 cluster) const
{
    const GroupRuntime& r = mGroups[group];
    const ClusteredMesh& mesh = mGeometry->meshes[r.mesh];
    const ClusterRecord& c = mesh.clusters[Group(group).firstCluster + cluster];
    gpu::ClusterSlotData s{};
    s.vertexOffset = u32((r.geometryOffset + c.vertexOffset) / sizeof(gpu::ClusterVertex));
    s.indexOffset = u32(r.geometryOffset + c.indexOffset);
    s.counts = gpu::ClusterPackCounts(c.triangleCount, c.vertexCount, Group(group).depth);
    s.material = mMeshMaterialBase[r.mesh] + (c.part < mesh.partMaterials.size() ? mesh.partMaterials[c.part] : 0);
    s.counts |= (c.HasUvs() ? gpu::kClusterUvs : 0u) |
                (s.material < mCutoutMaterials.size() && mCutoutMaterials[s.material] != 0 ? gpu::kClusterCutout : 0u);
    s.refinedGroup = c.refined == gpu::kInvalidIndex ? gpu::kInvalidIndex : GlobalGroup(r.mesh, c.refined);
    s.group = group;
    if (r.state == GroupState::Resident || r.clasBytes != 0)
    {
        const u64 clas = ClasAddress(group, cluster);
        s.clasLow = u32(clas);
        s.clasHigh = u32(clas >> 32);
    }
    return s;
}

u64 ClusterScene::ClasAddress(u32 group, u32 cluster) const
{
    const GroupRuntime& r = mGroups[group];
    u64 offset = r.clasOffset;
    for (u32 i = 0; i < cluster; ++i)
    {
        offset += mSlotClasSizes[r.firstSlot + i];
    }
    return mDevice.GetGpuAddress(mClasPool) + offset;
}

void ClusterScene::WriteClasArgs(u32 group, u8* out, u64 vertexBase) const
{
    const GroupRuntime& r = mGroups[group];
    const ClusterGroup& g = Group(group);
    const ClusteredMesh& mesh = mGeometry->meshes[r.mesh];
    for (u32 i = 0; i < g.clusterCount; ++i)
    {
        const ClusterRecord& c = mesh.clusters[g.firstCluster + i];
        ClasBuildArgs a;
        a.clusterId = r.firstSlot + i;
        a.triangleCount = c.triangleCount;
        a.vertexCount = c.vertexCount;
        // Opaque, but for a cutout's (kClusterCutout): its triangles come to the queries as candidates.
        const u32 material =
            mMeshMaterialBase[r.mesh] + (c.part < mesh.partMaterials.size() ? mesh.partMaterials[c.part] : 0);
        const bool cutout = material < mCutoutMaterials.size() && mCutoutMaterials[material] != 0;
        a.geometryIndexAndFlags = (r.firstSlot + i) | (cutout ? 0u : rhi::kClusterGeometryOpaque);
        // A cut out cluster's opacity micromaps: traversal takes its opaque micro-triangles and skips its transparent
        // ones without a candidate (OpacityMicromaps.h).
        if (cutout && mMicromaps != nullptr &&
            mMicromaps->Link(r.mesh, g.firstCluster + i, mMeshMaterialBase[r.mesh], a.opacityMicromapArray,
                             a.opacityMicromapIndexBuffer))
        {
            a.opacityMicromapIndexStride = u16(sizeof(i32));
        }
        a.vertexStride = sizeof(gpu::ClusterVertex);
        a.indexStride = 1;
        a.vertexBuffer = vertexBase + r.geometryOffset + c.vertexOffset;
        a.indexBuffer = vertexBase + r.geometryOffset + c.indexOffset;
        std::memcpy(out + u64(i) * sizeof(a), &a, sizeof(a));
    }
}

void ClusterScene::QueueGroupRecord(u32 group)
{
    const ClusterGroup& g = Group(group);
    const GroupRuntime& r = mGroups[group];
    const u32 words[10] = {0,
                           group,
                           Pack(g.simplified.center.x),
                           Pack(g.simplified.center.y),
                           Pack(g.simplified.center.z),
                           Pack(g.simplified.radius),
                           Pack(g.simplified.error),
                           r.state == GroupState::Resident ? r.firstSlot : gpu::kClusterNotResident,
                           g.clusterCount,
                           0};
    const u8* bytes = reinterpret_cast<const u8*>(words);
    mRecords.insert(mRecords.end(), bytes, bytes + kRecordBytes);
    ++mRecordCount;
}

void ClusterScene::QueueSlotRecord(u32 slot, const gpu::ClusterSlotData& s)
{
    const u32 words[10] = {1,          slot,           s.vertexOffset, s.indexOffset, s.counts,
                           s.material, s.refinedGroup, s.group,        s.clasLow,     s.clasHigh};
    const u8* bytes = reinterpret_cast<const u8*>(words);
    mRecords.insert(mRecords.end(), bytes, bytes + kRecordBytes);
    ++mRecordCount;
}

void ClusterScene::QueueBlasRecord(u32 instance)
{
    const ClusterBlasPool::Block& b = mBlasBlocks->Get(instance);
    const u64 address = b.capacity > 0 ? mDevice.GetGpuAddress(mBlasPool) + b.offset : 0;
    const gpu::ClusterBlasRecord record{u32(address), u32(address >> 32), b.capacity, b.generation};
    mBlasRecordsCpu[instance] = record;
    const u32 words[10] = {2, instance, record.addressLow, record.addressHigh, record.capacity, record.generation, 0, 0,
                           0, 0};
    const u8* bytes = reinterpret_cast<const u8*>(words);
    mRecords.insert(mRecords.end(), bytes, bytes + kRecordBytes);
    ++mRecordCount;
}

void ClusterScene::ReleaseLoad(u32 group)
{
    GroupRuntime& r = mGroups[group];
    const ClusterGroup& g = Group(group);
    if (r.geometryOffset != kNoOffset)
    {
        mGeometryAllocator.Free(r.geometryOffset, g.geometryBytes);
        r.geometryOffset = kNoOffset;
    }
    if (r.clasOffset != kNoOffset)
    {
        mClasAllocator.Free(r.clasOffset, r.clasBytes);
        r.clasOffset = kNoOffset;
        r.clasBytes = 0;
    }
    if (r.firstSlot != ~0u)
    {
        mSlotAllocator.Free(r.firstSlot, g.clusterCount);
        r.firstSlot = ~0u;
    }
    std::vector<u8>().swap(r.geometry);
    r.clasBytes = 0;
    if (r.state != GroupState::Absent)
    {
        for (u32 p = mParentOffsets[group]; p < mParentOffsets[group + 1]; ++p)
        {
            --mGroups[mParents[p]].residentChildren;
        }
    }
    r.state = GroupState::Absent;
}

void ClusterScene::Evict(u32 group)
{
    GroupRuntime& r = mGroups[group];
    AIR_DCHECK(r.state == GroupState::Resident && r.residentChildren == 0 && !r.pinned, "evicting group {}", group);
    r.state = GroupState::Absent; // the record says not resident...
    QueueGroupRecord(group);
    r.state = GroupState::Resident; // ...and ReleaseLoad releases it as loaded
    ReleaseLoad(group);
    ++mStats.evictedThisFrame;
    mLastEvictionFrame = mFrame;
}

// Room for a load: the groups no traversal needed for longest go, as long as nothing resident depends on
// them. False when not enough could go.
bool ClusterScene::MakeRoom(u64 geometryBytes, u64 clasBytes, u32 slots, u64 frame)
{
    auto fits = [&]
    {
        return (geometryBytes == 0 || mGeometryAllocator.LargestFree() >= geometryBytes + 16) &&
               (clasBytes == 0 || mClasAllocator.LargestFree() >= clasBytes + rhi::kClasAlignment) &&
               (slots == 0 || mSlotAllocator.LargestFree() >= slots);
    };
    // Candidates: resident, not pinned, not needed in the last two frames of feedback, nothing depending. Sorted once
    // a frame and taken in order by its calls (a full pool asks once per group it streams in, thousands of times:
    // sorting them each time took 276 ms of a frame on Zorah with small pools, 49 ms once a frame); collected again
    // when they run out, with the parents the evictions freed.
    auto candidate = [&](u32 g)
    {
        const GroupRuntime& r = mGroups[g];
        return r.state == GroupState::Resident && !r.pinned && r.residentChildren == 0 && r.lastNeeded + 2 < frame;
    };
    bool collected = false;
    while (!fits())
    {
        if (mEvictionFrame != frame || mNextEviction == mEvictionOrder.size())
        {
            if (collected)
            {
                return false; // nothing more can go
            }
            std::erase_if(mResident, [&](u32 g) { return mGroups[g].state != GroupState::Resident; });
            mEvictionOrder.clear();
            for (u32 g : mResident)
            {
                if (candidate(g))
                {
                    mEvictionOrder.push_back(g);
                }
            }
            std::sort(mEvictionOrder.begin(), mEvictionOrder.end(),
                      [&](u32 a, u32 b) { return mGroups[a].lastNeeded < mGroups[b].lastNeeded; });
            mEvictionFrame = frame;
            mNextEviction = 0;
            collected = true;
            continue;
        }
        const u32 g = mEvictionOrder[mNextEviction++];
        if (candidate(g)) // not evicted by an earlier call
        {
            Evict(g);
        }
    }
    return true;
}

ClusterPoolSizes ClusterPoolBytes(const ClusterSettings& settings, u64 budgetBytes)
{
    ClusterPoolSizes sizes{settings.geometryBytes, settings.clasBytes};
    if (sizes.geometryBytes != 0 && sizes.clasBytes != 0)
    {
        return sizes;
    }
    // A 12 GB GPU's process budget of 11.7 GB gives 2.6 GB each: Zorah close up at 2576 x 1683 needed 2.68 times
    // the error set with 1.75 and 2 GiB (its geometry and CLAS take about as much since every level's normals). The
    // budget is the OS's beside what the other processes hold (MemoryBudget::BesideOtherProcesses): beside a desktop
    // holding 3400 of the GPU's 11943 MiB it gives 1922 MiB each, where 2514 MiB each had the OS page Zorah's memory in
    // and out every frame (its ray traced passes 8 - 50 times slower; docs/architecture.md §4.5). Under 8 GiB what a
    // scene needs besides (its textures, the frame's targets, the BLAS' arenas) leaves a smaller share: with 45% of 5.8
    // GiB the landscape scene held more than there was, and the OS paged it every frame.
    const u64 besides = 3ull << 30;
    const u64 share = std::min(budgetBytes / 100 * 45, (budgetBytes - std::min(budgetBytes, besides)) / 100 * 70);
    const u64 total = budgetBytes > 0 ? std::clamp<u64>(share, 3ull << 29, 6ull << 30) : (1792ull + 2048ull) << 20;
    const u64 half = total / 2 / (1ull << 20) * (1ull << 20); // whole MiB
    sizes.geometryBytes = sizes.geometryBytes != 0 ? sizes.geometryBytes : (budgetBytes > 0 ? half : 1792ull << 20);
    sizes.clasBytes = sizes.clasBytes != 0 ? sizes.clasBytes : (budgetBytes > 0 ? half : 2048ull << 20);
    return sizes;
}

ClusterLodAngles ClusterErrorAngles(const ClusterSettings& settings, float lodScale, float verticalFov,
                                    u32 renderHeight, u32 outputHeight)
{
    // A pixel subtends 2 tan(fov / 2) / height at the camera (at the image's centre).
    const float pixels = 2.0f * std::tan(verticalFov * 0.5f) * lodScale;
    ClusterLodAngles angles;
    angles.view = std::max(settings.lodPixels, 0.01f) * pixels / float(std::max(renderHeight, 1u));
    angles.shadow =
        std::max(std::max(settings.shadowLodPixels, 0.01f) * pixels / float(std::max(outputHeight, 1u)), angles.view);
    return angles;
}

float NextClusterLodScale(float scale, float usedScale, double fill, u64 frame, u64& holdUntil)
{
    constexpr double kHighFill = 0.9;
    constexpr double kTargetFill = 0.8;
    constexpr double kLowFill = 0.65;
    constexpr double kMaxScale = 64.0;
    constexpr u64 kHoldFrames = 60;
    // Anchored to the scale the feedback's frame used: later frames' feedback, still from before a change,
    // asks for the same scale again rather than for more.
    const double wanted = std::clamp(double(usedScale) * std::sqrt(std::max(fill, 0.0) / kTargetFill), 1.0, kMaxScale);
    const double current = scale;
    if (fill > kHighFill)
    {
        // Coarser in steps of 10% at most: each changes the cut everywhere, and steps of 25% made a camera
        // closing in on dense ornaments jump from level to level (the image shook).
        holdUntil = frame + kHoldFrames;
        return float(std::max(current, std::min(wanted, current * 1.1)));
    }
    if (fill < kLowFill && frame >= holdUntil)
    {
        return float(std::max(std::min(current, std::max(wanted, current * 0.98)), 1.0));
    }
    return scale;
}

// The memory-driven level of detail. The traversal marks every group too coarse for the camera, resident
// or not, so a feedback's needed groups are what its cut needs in all (each group's parents included) at
// the scale that frame used; their bytes go about as the inverse square of the scale (a surface's
// triangles as 1 / error^2). When they would fill a pool the scale grows at once (a full pool stalls
// streaming, half refined); with room again it shrinks back slowly, and not for a while after it grew, so
// that the level of detail does not swing (NextClusterLodScale). The clusters the cut picked (`selected`, counted
// past maxSelected) fill the selection the same way: picks beyond it are dropped in whatever order the traversal's
// threads come, so that a forest of 43000 instances under a narrow field of view lost its oaks' leaves (the deeper
// groups) rather than drawing them coarser.
void ClusterScene::UpdateLodScale(u64 neededGeometry, u64 neededClusters, u64 selected, float usedScale, u64 frame)
{
    // CLAS bytes per byte of geometry as the resident groups measured them (about 1.1 - 1.2 on the GPU).
    const double geometryUsed = double(mGeometryAllocator.Used());
    const double clasPerGeometry = geometryUsed > 0.0 ? double(mClasAllocator.Used()) / geometryUsed : 1.25;
    const double fill =
        std::max({double(neededGeometry) / double(std::max<u64>(mGeometryAllocator.Capacity(), 1)),
                  double(neededGeometry) * clasPerGeometry / double(std::max<u64>(mClasAllocator.Capacity(), 1)),
                  double(neededClusters) / double(std::max<u64>(mSlotAllocator.Capacity(), 1)),
                  double(selected) / double(std::max<u32>(mSettings.maxSelected, 1u))});
    mStats.neededFill = float(fill);
    const float current = mLodScale;
    mLodScale = NextClusterLodScale(current, usedScale, fill, frame, mLodHoldUntil);
    if (mOtherLodFill >= 0.0)
    {
        // The terrain's step from the same scale and hold (ReportLodFill): the coarser of the two.
        mLodScale =
            std::max(mLodScale, NextClusterLodScale(current, mOtherLodScale, mOtherLodFill, frame, mLodHoldUntil));
    }
}

void ClusterScene::ReadFeedback(u64 frame)
{
    const u64 latency = mDevice.GetFramesInFlight() + 1;
    if (frame < latency)
    {
        return;
    }
    const u64 source = frame - latency;
    Readback& r = mReadbacks[source % mReadbacks.size()];
    if (r.frame != source)
    {
        return;
    }
    const u8* bytes = static_cast<const u8*>(mDevice.GetMappedPointer(r.buffer));
    AIR_CHECK(bytes, "the clustered meshes' readback is not mapped");
    gpu::ClusterFeedback feedback;
    std::memcpy(&feedback, bytes, sizeof(feedback));
    mStats.selectedClusters = std::min(feedback.selected, mSettings.maxSelected);
    mStats.traversedInstances = feedback.traversed;
    mStats.nodesVisited = feedback.nodesVisited;
    mStats.overflow = feedback.overflow != 0;
    // Needed groups: their last use, and the ones to stream in.
    const u32* needed = reinterpret_cast<const u32*>(bytes + sizeof(gpu::ClusterFeedback));
    const u32 words = u32((mGroups.size() + 31) / 32);
    mRequests.clear();
    u64 neededGeometry = 0;
    u64 neededClusters = 0;
    for (u32 w = 0; w < words; ++w)
    {
        u32 bits = needed[w];
        while (bits)
        {
            const u32 g = w * 32 + u32(std::countr_zero(bits));
            bits &= bits - 1;
            if (g >= mGroups.size())
            {
                break;
            }
            GroupRuntime& gr = mGroups[g];
            gr.lastNeeded = u32(frame);
            const ClusterGroup& group = Group(g);
            neededGeometry += group.geometryBytes;
            neededClusters += group.clusterCount;
            if (gr.state == GroupState::Absent)
            {
                mRequests.push_back(g);
            }
        }
    }
    mRequestedLastFeedback = u32(mRequests.size());
    UpdateLodScale(neededGeometry, neededClusters, feedback.selected, r.lodScale, frame);
    // CLAS sizes of the groups sized in that frame: they are built this frame.
    const u64* sizes = reinterpret_cast<const u64*>(bytes + sizeof(gpu::ClusterFeedback) + u64(words) * 4);
    for (u32 g : r.sizingGroups)
    {
        GroupRuntime& gr = mGroups[g];
        if (gr.state != GroupState::Sizing || gr.sizingFrame != source)
        {
            continue; // evicted meanwhile
        }
        const ClusterGroup& group = Group(g);
        const ClusteredMesh& mesh = mGeometry->meshes[gr.mesh];
        u64 total = 0;
        if (mSlotClasSizes.size() < size_t(gr.firstSlot) + group.clusterCount)
        {
            mSlotClasSizes.resize(size_t(gr.firstSlot) + group.clusterCount); // to the highest slot sized so far
        }
        for (u32 i = 0; i < group.clusterCount; ++i)
        {
            u64 size = sizes[gr.sizingIndex + i];
            if (size == 0 || size > EstimateClasBytes(gpu::kClusterMaxTriangles) * 4)
            {
                size = EstimateClasBytes(mesh.clusters[group.firstCluster + i].triangleCount); // the Null backend's
            }
            mSlotClasSizes[gr.firstSlot + i] = u32(AlignUp(size, rhi::kClasAlignment));
            total += mSlotClasSizes[gr.firstSlot + i];
        }
        gr.clasBytes = total;
        mToBuild.push_back(g);
    }
    // The frame's cluster BLAS builds, and every instance's picks: the blocks follow them (their records are written
    // with this frame's, so its builds use them).
    const u64 blasOffset = sizeof(gpu::ClusterFeedback) + u64(words) * 4 + u64(mMaxSizingPerFrame) * 8;
    gpu::ClusterBlasCounts built{};
    std::memcpy(&built, bytes + blasOffset, sizeof(built));
    if (r.built)
    {
        mStats.blasRebuilt = built.rebuilt + built.arena;
        mStats.blasArena = built.arena;
        mStats.blasKept = built.kept;
        mStats.blasRebuiltClusters = built.clusters;
        mStats.sharedInstances = built.sharedInstances;
    }
    else // the last build's BLAS were kept, all of them
    {
        mStats.blasRebuilt = mStats.blasArena = mStats.blasRebuiltClusters = 0;
        mStats.blasKept = feedback.traversed;
    }
    const std::span<const u32> counts(reinterpret_cast<const u32*>(bytes + blasOffset + sizeof(built)),
                                      mInstances.size());
    for (const u32 instance : mBlasBlocks->Update(CurrentCounts(counts, source), frame))
    {
        QueueBlasRecord(instance);
    }
    if (mPartitioned) // the partitioned TLAS's operations (0 in a frame that did not build it)
    {
        u32 entries[kTlasOpsReadBytes / 4] = {};
        std::memcpy(entries, bytes + blasOffset + sizeof(built) + mInstances.size() * 4, sizeof(entries));
        mStats.tlasWrites = entries[1];
        mStats.tlasUpdates = entries[7];
    }
    // The Null device runs the passes without their results (its read-backs hold no GPU data): nothing to check.
    if (r.validation.IsValid() && !r.clasMeshes.empty() && mDevice.GetBackend() != rhi::Backend::Null)
    {
        Validate(r, source);
    }
    r.frame = ~0ull;
    r.sizingGroups.clear();
}

void ClusterScene::Validate(const Readback& r, u64 source)
{
    const u8* bytes = static_cast<const u8*>(mDevice.GetMappedPointer(r.validation));
    const u32 instanceCount = u32(mInstances.size());
    const ValidationLayout at(std::max(instanceCount, 1u), mSettings.maxSelected);
    auto load32 = [&](u64 offset)
    {
        u32 v = 0;
        std::memcpy(&v, bytes + offset, 4);
        return v;
    };
    auto load64 = [&](u64 offset)
    {
        u64 v = 0;
        std::memcpy(&v, bytes + offset, 8);
        return v;
    };
    gpu::ClusterBlasCounts built{};
    std::memcpy(&built, bytes + at.blasCounts, sizeof(built));
    built.rebuilt = std::min(built.rebuilt, instanceCount);
    built.arena = std::min(built.arena, instanceCount);
    // An argument of the explicit build (into the blocks) or of the arena's: its count and its first CLAS address.
    auto argument = [&](bool arena, u32 k)
    {
        const u64 offset = at.args + (u64(arena ? std::max(instanceCount, 1u) : 0) + k) * rhi::kBlasFromClasArgsBytes;
        return std::make_pair(load32(offset), load64(offset + 8));
    };
    // The ranges come in any order: the address array starts at the lowest.
    u64 base = ~0ull;
    for (const bool arena : {false, true})
    {
        for (u32 k = 0; k < (arena ? built.arena : built.rebuilt); ++k)
        {
            const auto [count, address] = argument(arena, k);
            base = count > 0 ? std::min(base, address) : base;
        }
    }
    u32 errors = 0;
    auto report = [&](const std::string& problem)
    {
        if (errors++ < 8)
        {
            AIR_LOG(Error, "Clusters", "validation: {}", problem);
        }
    };
    // The picks: each (instance, slot) a slot of a resident group of the instance's mesh? And each instance's picked
    // slots, sorted, for the instances whose BLAS was kept.
    const u32 selectedCount = std::min(load32(at.state), mSettings.maxSelected);
    std::vector<u32> pickStart(size_t(instanceCount) + 1, 0);
    std::vector<u32> pickSlots(selectedCount);
    {
        std::vector<u32> slotMesh(mSlotAllocator.Capacity(), ~0u);
        for (u32 g : mResident)
        {
            if (mGroups[g].state == GroupState::Resident)
            {
                for (u32 i = 0; i < Group(g).clusterCount; ++i)
                {
                    slotMesh[mGroups[g].firstSlot + i] = mGroups[g].mesh;
                }
            }
        }
        u32 wrong = 0;
        for (u32 p = 0; p < selectedCount; ++p)
        {
            const u32 instance = load32(at.picks + u64(p) * 8);
            const u32 slot = load32(at.picks + u64(p) * 8 + 4);
            if (instance >= instanceCount || slot >= slotMesh.size() || slotMesh[slot] != mInstances[instance].mesh)
            {
                if (wrong++ < 4)
                {
                    report(std::format("pick {}: instance {} (mesh {}) slot {} (mesh {})", p, instance,
                                       instance < instanceCount ? mInstances[instance].mesh : ~0u, slot,
                                       slot < slotMesh.size() ? slotMesh[slot] : ~0u));
                }
                continue;
            }
            ++pickStart[instance + 1];
        }
        if (wrong > 0)
        {
            AIR_LOG(Error, "Clusters", "validation: {} of {} picks of the wrong mesh", wrong, selectedCount);
        }
        for (u32 i = 0; i < instanceCount; ++i)
        {
            pickStart[i + 1] += pickStart[i];
        }
        std::vector<u32> cursor(pickStart.begin(), pickStart.end() - 1);
        for (u32 p = 0; p < selectedCount; ++p)
        {
            const u32 instance = load32(at.picks + u64(p) * 8);
            const u32 slot = load32(at.picks + u64(p) * 8 + 4);
            if (instance < instanceCount && slot < slotMesh.size() && slotMesh[slot] == mInstances[instance].mesh)
            {
                pickSlots[cursor[instance]++] = slot;
            }
        }
        for (u32 i = 0; i < instanceCount; ++i)
        {
            std::sort(pickSlots.begin() + pickStart[i], pickSlots.begin() + pickStart[i + 1]);
        }
    }
    // What each instance's BLAS holds, by its verdict. A block's BLAS kept is checked against what this validation saw
    // it built from, as long as it saw every frame since.
    if (mValidatedBlas.size() != instanceCount || mValidatedFrame + 1 != source)
    {
        mValidatedBlas.assign(instanceCount, ValidatedBlas{});
    }
    mValidatedFrame = source;
    auto resident = [&](u64 clas, u32 mesh)
    {
        const auto it = std::lower_bound(r.clasMeshes.begin(), r.clasMeshes.end(), std::make_pair(clas, 0u));
        return it != r.clasMeshes.end() && it->first == clas ? (it->second == mesh ? 1 : -1) : 0;
    };
    gpu::ClusterBlasCounts counted{};
    std::vector<u64> clas;
    for (u32 i = 0; i < instanceCount; ++i)
    {
        const u32 count = std::min(load32(at.counts + u64(i) * 4), mSettings.maxSelected);
        const u32 verdict = load32(at.verdicts + u64(i) * 4);
        const u32 mesh = mInstances[i].mesh;
        ValidatedBlas& shadow = mValidatedBlas[i];
        // Without picks: its mesh's coarse BLAS or one of its shared levels'.
        const bool whole = (verdict & gpu::kClusterBlasShared) == gpu::kClusterBlasShared;
        if (whole || count == 0)
        {
            const u32 level = verdict & gpu::kClusterBlasIndexMask;
            const bool coarse = verdict == gpu::kClusterBlasCoarse;
            if (!whole || count != 0 || (!coarse && (level >= mShared.size() || mShared[level].mesh != mesh)))
            {
                report(std::format("instance {}: {} clusters picked, verdict 0x{:x}", i, count, verdict));
            }
            counted.sharedInstances += whole && !coarse ? 1 : 0;
            shadow.valid = false;
            continue;
        }
        const std::span<const u32> slots(pickSlots.data() + pickStart[i], pickStart[i + 1] - pickStart[i]);
        if (verdict == gpu::kClusterBlasKept)
        {
            ++counted.kept;
            if (shadow.valid)
            {
                if (shadow.generation != r.records[i].generation)
                {
                    report(std::format("instance {}: kept a BLAS built in block generation {}, its block is {}", i,
                                       shadow.generation, r.records[i].generation));
                }
                else if (!std::ranges::equal(slots, shadow.slots))
                {
                    std::vector<u32> both;
                    std::ranges::set_intersection(slots, shadow.slots, std::back_inserter(both));
                    report(std::format("instance {}: kept a BLAS of {} clusters, picked {} of which {} others", i,
                                       shadow.slots.size(), slots.size(), slots.size() - both.size()));
                }
                for (const u64 address : shadow.clas)
                {
                    if (resident(address, mesh) != 1)
                    {
                        report(
                            std::format("instance {}: kept a BLAS of a CLAS at 0x{:x} no longer resident", i, address));
                        break;
                    }
                }
            }
            continue;
        }
        const bool arena = (verdict & gpu::kClusterBlasArena) != 0;
        const u32 k = verdict & gpu::kClusterBlasIndexMask;
        if (k >= (arena ? built.arena : built.rebuilt))
        {
            report(std::format("instance {}: verdict 0x{:x} past the build's {} arguments", i, verdict,
                               arena ? built.arena : built.rebuilt));
            continue;
        }
        const auto [argCount, address] = argument(arena, k);
        const u64 first = (address - base) / 8;
        if (argCount != count)
        {
            report(std::format("instance {}: its BLAS takes {} clusters, the traversal picked {}", i, argCount, count));
        }
        if (address < base || first + argCount > mSettings.maxSelected)
        {
            report(std::format("instance {}: its clusters at {} are out of the array", i, first));
            continue;
        }
        // After the fill, the instance's cursor is past its range: its first entry + its count.
        const u32 cursor = load32(at.cursors + u64(i) * 4);
        if (cursor != first + argCount)
        {
            report(std::format("instance {}: cursor {} after the fill, its range {} + {}", i, cursor, first, argCount));
        }
        clas.clear();
        for (u32 c = 0; c < argCount; ++c)
        {
            const u64 a = load64(at.clas + (first + c) * 8);
            const int where = resident(a, mesh);
            if (where != 1)
            {
                report(where == 0 ? std::format("instance {} (mesh {}): cluster {} at 0x{:x} is no resident CLAS", i,
                                                mesh, c, a)
                                  : std::format("instance {} (mesh {}): cluster {} is another mesh's", i, mesh, c));
            }
            clas.push_back(a);
        }
        std::ranges::sort(clas);
        if (std::adjacent_find(clas.begin(), clas.end()) != clas.end())
        {
            report(std::format("instance {}: a cluster twice in its BLAS", i));
        }
        counted.clusters += argCount;
        if (arena)
        {
            ++counted.arena;
            shadow.valid = false;
            continue;
        }
        // Built into its block: the one its record names, which holds what the device built.
        ++counted.rebuilt;
        const gpu::ClusterBlasRecord& record = r.records[i];
        const u64 block = u64(record.addressLow) | u64(record.addressHigh) << 32;
        const u64 destination = load64(at.destinations + u64(k) * 8);
        if (destination != block || block == 0 || argCount > record.capacity)
        {
            report(std::format("instance {}: built {} clusters into 0x{:x}, its block 0x{:x} holds {}", i, argCount,
                               destination, block, record.capacity));
        }
        const u64 size = load64(at.sizes + u64(k) * 8);
        const u64 room = mBlasBlocks->BytesFor(record.capacity);
        if (size > room)
        {
            report(std::format("instance {}: its BLAS of {} clusters takes {} bytes, its block of {} holds {}", i,
                               argCount, size, record.capacity, room));
        }
        shadow.valid = true;
        shadow.generation = record.generation;
        shadow.slots.assign(slots.begin(), slots.end());
        shadow.clas = clas;
    }
    if (counted.rebuilt != built.rebuilt || counted.arena != built.arena || counted.kept != built.kept ||
        counted.clusters != built.clusters || counted.sharedInstances != built.sharedInstances)
    {
        report(std::format("the scan counted {} built in blocks, {} in the arena, {} kept, {} clusters, {} shared; the "
                           "verdicts say {}, {}, {}, {}, {}",
                           built.rebuilt, built.arena, built.kept, built.clusters, built.sharedInstances,
                           counted.rebuilt, counted.arena, counted.kept, counted.clusters, counted.sharedInstances));
    }
    if (errors > 0)
    {
        AIR_LOG(Error, "Clusters", "validation of frame {}: {} errors", r.frame, errors);
    }
    mStats.validationErrors += errors;
}

void ClusterScene::CompleteReads()
{
    for (auto it = mReads.begin(); it != mReads.end();)
    {
        ReadBatch& batch = **it;
        if (!batch.task.IsCompleted())
        {
            ++it;
            continue;
        }
        for (size_t i = 0; i < batch.groups.size(); ++i)
        {
            GroupRuntime& r = mGroups[batch.groups[i]];
            if (r.state == GroupState::Reading && batch.bytes[i].size() != Group(batch.groups[i]).geometryBytes)
            {
                ReleaseLoad(batch.groups[i]); // its task threw (out of memory): read again when needed again
            }
            else if (r.state == GroupState::Reading)
            {
                r.geometry = std::move(batch.bytes[i]);
                r.state = GroupState::Read;
                mToUpload.push_back(batch.groups[i]);
            }
        }
        mStats.streamCpuMilliseconds += float(batch.milliseconds);
        it = mReads.erase(it);
    }
}

void ClusterScene::StartLoad(u32 group)
{
    mGroups[group].state = GroupState::Reading;
    mGroups[group].requestFrame = u32(mFrame);
    for (u32 p = mParentOffsets[group]; p < mParentOffsets[group + 1]; ++p)
    {
        ++mGroups[mParents[p]].residentChildren;
    }
}

bool ClusterScene::ParentGone(u32 group) const
{
    for (u32 p = mParentOffsets[group]; p < mParentOffsets[group + 1]; ++p)
    {
        if (mGroups[mParents[p]].state == GroupState::Absent)
        {
            return true;
        }
    }
    return false;
}

void ClusterScene::PlanLoads(u64 frame)
{
    // What to read: the pinned groups first, then what the traversal needed, coarse before fine, each once its
    // parents are loading or resident. The feedback names every level a camera needs at once, so a chain of
    // them streams in together (one round trip of feedback and CLAS sizes, not one per level: a camera
    // closing in waited for each level in turn); each still becomes resident only with its parents.
    (void)frame;
    std::vector<u32>& wanted = mWanted;
    wanted.clear();
    if (!mCoarseRequested)
    {
        wanted = mPinned;
        wanted.insert(wanted.end(), mSharedPinned.begin(), mSharedPinned.end()); // coarse first: parents before
        mCoarseRequested = true;
        for (u32 g : wanted)
        {
            StartLoad(g);
        }
    }
    else
    {
        std::sort(mRequests.begin(), mRequests.end(), [&](u32 a, u32 b) { return Group(a).depth > Group(b).depth; });
        for (u32 g : mRequests)
        {
            if (wanted.size() >= mSettings.readsPerFrame)
            {
                break;
            }
            if (mGroups[g].state == GroupState::Absent && !ParentGone(g))
            {
                StartLoad(g); // its children later in the list see it loading
                wanted.push_back(g);
            }
        }
        mRequests.clear(); // each feedback's requests are started once
    }
    wanted.insert(wanted.end(), mReadAgain.begin(), mReadAgain.end()); // loading already: a FileReader failed
    mReadAgain.clear();
    if (mReader)
    {
        mToRead.insert(mToRead.end(), wanted.begin(), wanted.end()); // read into the pool once it has room for them
        return;
    }
    // One task per batch of groups copies their geometry out of the source (a mapped file: its reads may wait
    // for the disk). Normal priority, not Background: background workers run Background work at a lower OS
    // priority, which other processes keeping every core busy starve (a cold start then read one batch in 600
    // frames, not even the coarsest levels were all in); the copies are short, frame work still comes first,
    // and a worker waiting for the disk takes no processor time.
    constexpr size_t kBatch = 64;
    for (size_t begin = 0; begin < wanted.size(); begin += kBatch)
    {
        auto batch = std::make_unique<ReadBatch>();
        batch->groups.assign(wanted.begin() + std::ptrdiff_t(begin),
                             wanted.begin() + std::ptrdiff_t(std::min(wanted.size(), begin + kBatch)));
        batch->bytes.resize(batch->groups.size());
        std::vector<const ClusterGroup*> sources;
        for (u32 g : batch->groups)
        {
            sources.push_back(&Group(g));
            mStats.readBytesThisFrame += Group(g).StoredBytes();
        }
        std::vector<std::vector<u8>>* out = &batch->bytes;
        double* milliseconds = &batch->milliseconds;
        batch->task = TaskSystem::Current().Launch(
            "Clusters.Read",
            [geometry = mGeometry, sources = std::move(sources), out, milliseconds]
            {
                const auto start = std::chrono::steady_clock::now();
                for (size_t i = 0; i < sources.size(); ++i)
                {
                    // A compressed group decompresses straight into its vector.
                    std::vector<u8>& bytes = (*out)[i];
                    const std::span<const u8> geometryBytes = geometry->GroupGeometry(*sources[i], bytes);
                    if (geometryBytes.data() != bytes.data())
                    {
                        bytes.assign(geometryBytes.begin(), geometryBytes.end());
                    }
                }
                *milliseconds =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            },
            {}, TaskPriority::Normal);
        mReads.push_back(std::move(batch));
    }
}

void ClusterScene::SubmitQueuedReads(bool afterGpuWork)
{
    if (!mQueuedReads.empty())
    {
        const u64 ticket = mReader->Submit(afterGpuWork);
        for (const u32 g : mQueuedReads)
        {
            mArriving.emplace_back(g, ticket);
        }
        mQueuedReads.clear();
    }
}

bool ClusterScene::TakeArrivedReads()
{
    mReadsArrived = mReader->CompletedTicket(); // before the failures: a failed read shows before it arrives
    if (const std::optional<rhi::FileReadFailure> failure = mReader->TakeFailure())
    {
        DropFileReader(std::format("{} read(s) failed, the first group {}'s: {}", failure->failures, failure->tag,
                                   failure->error));
        return false;
    }
    return true;
}

void ClusterScene::SubmitFileReads()
{
    const auto start = std::chrono::steady_clock::now();
    SubmitQueuedReads(true); // queued in a frame that evicted: its GPU work is submitted now
    if (TakeArrivedReads())
    {
        mStats.streamCpuMilliseconds +=
            float(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
}

// The FileReader's part of the uploads: groups whose reads arrived are sized as uploaded ones (within the frame's
// sizing), and Reading groups take their places in the pool and their slots as uploads do (within the reader's
// capacity) and are read. Memory an eviction freed is read into once the GPU work that may still use
// it is done: that of the frame that evicted (whose dynamics trace the frame before's TLAS, the evicted groups with
// it, before its uploads: their Copy pass is ordered after those traces) and before. In a frame that evicted, the
// reads start when the next frame begins (SubmitFileReads), their writes waiting for the GPU work submitted then;
// within the frames in flight after it, at once, waiting for it; later (and before any eviction), at once.
void ClusterScene::ReadIntoPool(u64 frame, std::vector<u32>& sizing, u32& sizingClusters)
{
    const auto start = std::chrono::steady_clock::now();
    // Again: reads that took most of a frame arrive between its start and here (Zorah's cold start went from a read
    // of the reader's capacity every second frame to one a frame).
    if (!TakeArrivedReads())
    {
        return;
    }
    size_t kept = 0;
    size_t inFlight = 0; // reads the reader has not finished: its capacity bounds them
    for (const auto& [g, ticket] : mArriving)
    {
        const ClusterGroup& group = Group(g);
        if (ticket > mReadsArrived)
        {
            mArriving[kept++] = {g, ticket}; // still written into the pool: it stays, and its memory with it
            ++inFlight;
            continue;
        }
        if (Unneeded(g, frame) || ParentGone(g))
        {
            ReleaseLoad(g);
            continue;
        }
        if (sizingClusters + group.clusterCount > mMaxSizingPerFrame)
        {
            mArriving[kept++] = {g, ticket}; // sized in a later frame
            continue;
        }
        GroupRuntime& r = mGroups[g];
        r.state = GroupState::Sizing;
        r.sizingFrame = frame;
        r.sizingIndex = sizingClusters;
        sizing.push_back(g);
        sizingClusters += group.clusterCount;
    }
    mArriving.resize(kept);

    // Coarse first, as the uploads.
    std::stable_sort(mToRead.begin(), mToRead.end(), [&](u32 a, u32 b) { return Group(a).depth > Group(b).depth; });
    size_t consumed = 0;
    for (; consumed < mToRead.size(); ++consumed)
    {
        const u32 g = mToRead[consumed];
        GroupRuntime& r = mGroups[g];
        if (r.state != GroupState::Reading)
        {
            continue;
        }
        if (Unneeded(g, frame) || ParentGone(g))
        {
            ReleaseLoad(g);
            continue;
        }
        const ClusterGroup& group = Group(g);
        // No frame's budget of bytes (ClusterSettings::streamBytesPerFrame, the uploads' memory and copies): Zorah's
        // cold start settled in 1.07 s rather than 1.15 - 1.21 s with it.
        if (inFlight + mQueuedReads.size() >= mReader->Capacity() ||
            !MakeRoom(group.geometryBytes, 0, group.clusterCount, frame))
        {
            break;
        }
        r.geometryOffset = mGeometryAllocator.Allocate(group.geometryBytes, 16);
        const u64 slot = mSlotAllocator.Allocate(group.clusterCount);
        if (r.geometryOffset == kNoOffset || slot == RangeAllocator::kFailed)
        {
            if (r.geometryOffset != kNoOffset)
            {
                mGeometryAllocator.Free(r.geometryOffset, group.geometryBytes);
                r.geometryOffset = kNoOffset;
            }
            break;
        }
        r.firstSlot = u32(slot);
        mReadRequests.push_back({.file = mReaderFile,
                                 .offset = group.geometryOffset,
                                 .size = group.StoredBytes(),
                                 .gdeflate = group.IsCompressed(),
                                 .uncompressedSize = group.geometryBytes,
                                 .destination = mGeometryPool,
                                 .destinationOffset = r.geometryOffset,
                                 .tag = g});
        r.state = GroupState::Arriving;
        mQueuedReads.push_back(g);
        mStats.uploadedBytesThisFrame += group.geometryBytes;
        mStats.readBytesThisFrame += group.StoredBytes();
    }
    mToRead.erase(mToRead.begin(), mToRead.begin() + std::ptrdiff_t(consumed));
    if (!mReadRequests.empty())
    {
        mReader->Enqueue(mReadRequests);
        mReadRequests.clear();
    }
    if (mLastEvictionFrame != frame)
    {
        SubmitQueuedReads(mLastEvictionFrame != 0 && mLastEvictionFrame + mDevice.GetFramesInFlight() + 1 > frame);
    }
    mStats.streamCpuMilliseconds +=
        float(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
}

void ClusterScene::DropFileReader(const std::string& why)
{
    AIR_LOG(Error, "Clusters", "{}: {}; tasks read the groups from now on", mGeometry->cachePath.string(), why);
    mReader.reset(); // waits for the reads in flight
    for (const u32 g : mQueuedReads)
    {
        mArriving.emplace_back(g, 0);
    }
    mQueuedReads.clear();
    for (const auto& [g, ticket] : mArriving)
    {
        // Read again: its place in the pool and its slots, unused so far, go until its upload takes others.
        GroupRuntime& r = mGroups[g];
        const ClusterGroup& group = Group(g);
        mGeometryAllocator.Free(r.geometryOffset, group.geometryBytes);
        r.geometryOffset = kNoOffset;
        mSlotAllocator.Free(r.firstSlot, group.clusterCount);
        r.firstSlot = ~0u;
        r.state = GroupState::Reading;
        mReadAgain.push_back(g);
    }
    mArriving.clear();
    for (const u32 g : mToRead)
    {
        if (mGroups[g].state == GroupState::Reading)
        {
            mReadAgain.push_back(g);
        }
    }
    mToRead.clear();
    mStats.reads = ClusterStats::Reads::MappedFile;
}

void ClusterScene::UpdateStats()
{
    mStats.groups = u32(mGroups.size());
    mStats.geometryBytesUsed = mGeometryAllocator.Used();
    mStats.clasBytesUsed = mClasAllocator.Used();
    mStats.residentClusters = u32(mSlotAllocator.Used());
    mStats.coarseReady = mCoarseBuilt;
    mStats.sharedReady = mSharedBuilt;
    mStats.requested = mRequestedLastFeedback;
    mStats.lodScale = mLodScale;
    mStats.blasPoolBytes = mBlasBlocks ? mBlasBlocks->Bytes() : 0;
    mStats.blasPoolUsed = mBlasBlocks ? mBlasBlocks->UsedBytes() : 0;
}

// --- The frame -------------------------------------------------------------------------------------------

ClusterScene::Traced ClusterScene::ImportTraced(rdg::RenderGraph& graph)
{
    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    Traced t;
    t.slots = import(mSlotTable, Access::SRVCompute);
    t.pool = import(mGeometryPool, Access::SRVCompute);
    t.clasPool = import(mClasPool, Access::AccelStructRead);
    t.blas = import(mBlas, Access::AccelStructRead);
    t.blasPool = import(mBlasPool, Access::AccelStructRead);
    t.coarseBlas = import(mCoarseBlas, Access::AccelStructRead);
    t.sharedBlas = import(mSharedBlas, Access::AccelStructRead);
    t.regularDescs = import(mRegularDescs, Access::SRVCompute);
    t.tlasToken = import(mTlasToken, Access::SRVCompute);
    mTraced = t;
    mTracedGraph = &graph;
    return t;
}

void ClusterScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    AddFramePasses(context, shaderRoot, DynamicInput{});
}

void ClusterScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot,
                                  const DynamicInput& dynamic)
{
    AIR_PROFILE_SCOPE("Clusters.AddFramePasses");
    LoadPipelines(shaderRoot);
    // Resolved here, on the frame thread: the passes record on workers.
    const rhi::PipelineHandle clearPipeline = mPipelines.clear.Get(mDevice);
    const rhi::PipelineHandle updatePipeline = mPipelines.update.Get(mDevice);
    const rhi::PipelineHandle seedPipeline = mPipelines.seed.Get(mDevice);
    const rhi::PipelineHandle traversePipeline = mPipelines.traverse.Get(mDevice);
    const rhi::PipelineHandle hashPipeline = mPipelines.hash.Get(mDevice);
    const rhi::PipelineHandle tlasOpsPipeline = mPipelines.tlasOps.Get(mDevice);
    const rhi::PipelineHandle scanPipeline = mPipelines.scan.Get(mDevice);
    const rhi::PipelineHandle fillPipeline = mPipelines.fill.Get(mDevice);
    const rhi::PipelineHandle instancesPipeline = mPipelines.instances.Get(mDevice);
    const rhi::PipelineHandle drawListPipeline = mPipelines.drawList.Get(mDevice);
    rdg::RenderGraph& graph = context.graph;
    const u64 frame = ++mFrame;
    mStats.loadedThisFrame = 0;
    mStats.evictedThisFrame = 0;
    mStats.uploadedBytesThisFrame = 0;
    mStats.readBytesThisFrame = 0;
    mStats.streamCpuMilliseconds = 0.0f;
    mStats.latencyMilliseconds = mStats.latencyFrames = 0.0f;
    mFrameSeconds[frame % mFrameSeconds.size()] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - mStartTime).count();
    if (mReader)
    {
        SubmitFileReads();
    }
    mRecords.clear();
    mRecordCount = 0;

    // While the camera moves the level of detail grows no finer: its cut changes as it moves anyway, and the
    // scale stepping finer would change it everywhere at once, frame after frame (a camera closing in on a wall
    // saw the scale come down 2% a frame for 25 frames, the whole image shimmering). It does once the camera
    // has stood still for kStillFrames; coarser it still grows at once (a full pool stalls streaming).
    {
        constexpr u64 kStillFrames = 8;
        const float3 position = context.camera.position;
        const float3 forward = context.camera.Forward();
        const bool moved = mCameraSeen && (hlsl::length(position - mLastCameraPosition) > 1e-4f ||
                                           hlsl::dot(forward, mLastCameraForward) < 0.999999f);
        if (moved)
        {
            mLodHoldUntil = std::max(mLodHoldUntil, frame + kStillFrames);
        }
        // What the streaming's requests leave out while the camera moves (ClusterSettings::motionLod,
        // ClusterMotionHides): the fastest translation and rotation of the last kMotionFrames frames, so that a speed
        // changing from frame to frame (the editor's frame times) does not toggle requests; nothing once it stands
        // still, so that a stop requests its detail at once. The set error is never changed.
        CameraMotion motion;
        if (moved)
        {
            motion.translation = position - mLastCameraPosition;
            motion.rotation = std::acos(std::clamp(hlsl::dot(forward, mLastCameraForward), -1.0f, 1.0f));
        }
        mMotions[frame % kMotionFrames] = motion;
        CameraMotion held;
        for (const CameraMotion& m : mMotions)
        {
            held.translation =
                hlsl::length(m.translation) > hlsl::length(held.translation) ? m.translation : held.translation;
            held.rotation = std::max(held.rotation, m.rotation);
        }
        const float share = moved ? std::max(mSettings.motionLod, 0.0f) : 0.0f;
        mRequestMotion = {held.translation * share, held.rotation * share};
        mLastCameraPosition = position;
        mLastCameraForward = forward;
        mCameraSeen = true;
    }

    ReadFeedback(frame);
    CompleteReads();

    // Groups whose sizes arrived: their CLAS go where the CPU puts them, then they are resident.
    std::vector<ClasBuild>& builds = mClasBuilds;
    builds.clear();
    mClasBuildAddresses.clear();
    u32 buildClusters = 0;
    // Coarse first: a group is built once its parents are resident or built in this frame (the group table
    // turns them resident together, before the traversal); one whose parent went is released.
    std::stable_sort(mToBuild.begin(), mToBuild.end(), [&](u32 a, u32 b) { return Group(a).depth > Group(b).depth; });
    auto parentsReady = [&](u32 g)
    {
        for (u32 p = mParentOffsets[g]; p < mParentOffsets[g + 1]; ++p)
        {
            const GroupRuntime& parent = mGroups[mParents[p]];
            if (parent.state != GroupState::Resident && parent.builtFrame != u32(frame))
            {
                return false;
            }
        }
        return true;
    };
    std::vector<u32>& waiting = mBuildsWaiting;
    waiting.clear();
    for (const u32 g : mToBuild)
    {
        GroupRuntime& r = mGroups[g];
        if (r.state != GroupState::Sizing)
        {
            continue;
        }
        if (Unneeded(g, frame) || ParentGone(g))
        {
            ReleaseLoad(g);
            continue;
        }
        const ClusterGroup& group = Group(g);
        if (!parentsReady(g) || buildClusters + group.clusterCount > mMaxSizingPerFrame)
        {
            waiting.push_back(g); // a later frame
            continue;
        }
        r.clasOffset =
            MakeRoom(0, r.clasBytes, 0, frame) ? mClasAllocator.Allocate(r.clasBytes, rhi::kClasAlignment) : kNoOffset;
        if (r.clasOffset == kNoOffset)
        {
            ReleaseLoad(g); // no room: it streams in again when needed
            continue;
        }
        // Each cluster's CLAS at its 128-aligned share, in order: as the sizes were summed.
        builds.push_back({g, u32(mClasBuildAddresses.size()), group.clusterCount});
        for (u32 i = 0; i < group.clusterCount; ++i)
        {
            mClasBuildAddresses.push_back(ClasAddress(g, i));
        }
        r.builtFrame = u32(frame);
        buildClusters += group.clusterCount;
    }
    mToBuild.swap(waiting);

    // New loads, and uploads of what was read, within the frame's budget.
    PlanLoads(frame);
    struct Upload
    {
        u64 destination;
        rdg::UploadAllocator::Allocation memory;
    };
    std::vector<Upload> uploads;
    std::vector<u32>& sizing = mSizing;
    sizing.clear();
    u32 sizingClusters = 0;
    const u64 poolBase = mDevice.GetGpuAddress(mGeometryPool);
    if (mReader)
    {
        ReadIntoPool(frame, sizing, sizingClusters);
    }
    const auto uploadStart = std::chrono::steady_clock::now();
    // Coarse first: with the pools nearly full the parents of a chain take the room before its children.
    std::stable_sort(mToUpload.begin(), mToUpload.end(), [&](u32 a, u32 b) { return Group(a).depth > Group(b).depth; });
    size_t consumed = 0;
    for (; consumed < mToUpload.size(); ++consumed)
    {
        const u32 g = mToUpload[consumed];
        GroupRuntime& r = mGroups[g];
        if (r.state != GroupState::Read)
        {
            continue;
        }
        if (Unneeded(g, frame) || ParentGone(g))
        {
            ReleaseLoad(g);
            continue;
        }
        const ClusterGroup& group = Group(g);
        if ((mStats.uploadedBytesThisFrame + group.geometryBytes > mSettings.streamBytesPerFrame && !uploads.empty() &&
             mCoarseBuilt) ||
            sizingClusters + group.clusterCount > mMaxSizingPerFrame)
        {
            break;
        }
        if (!MakeRoom(group.geometryBytes, 0, group.clusterCount, frame))
        {
            break;
        }
        r.geometryOffset = mGeometryAllocator.Allocate(group.geometryBytes, 16);
        const u64 slot = mSlotAllocator.Allocate(group.clusterCount);
        if (r.geometryOffset == kNoOffset || slot == RangeAllocator::kFailed)
        {
            if (r.geometryOffset != kNoOffset)
            {
                mGeometryAllocator.Free(r.geometryOffset, group.geometryBytes);
                r.geometryOffset = kNoOffset;
            }
            break;
        }
        r.firstSlot = u32(slot);
        Upload u{r.geometryOffset, graph.AllocateUpload(group.geometryBytes, 16)};
        std::memcpy(u.memory.cpu, r.geometry.data(), group.geometryBytes);
        std::vector<u8>().swap(r.geometry);
        uploads.push_back(u);
        r.state = GroupState::Sizing;
        r.sizingFrame = frame;
        r.sizingIndex = sizingClusters;
        sizing.push_back(g);
        sizingClusters += group.clusterCount;
        mStats.uploadedBytesThisFrame += group.geometryBytes;
    }
    mToUpload.erase(mToUpload.begin(), mToUpload.begin() + std::ptrdiff_t(consumed));
    mStats.streamCpuMilliseconds +=
        float(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - uploadStart).count());

    // The resident groups' table entries: their slots (with their CLAS) and the groups.
    for (const ClasBuild& b : builds)
    {
        GroupRuntime& r = mGroups[b.group];
        // Never in the frame its slots were taken (when an eviction may have freed them): the instances' kept BLAS
        // tell clusters apart by their slots (ClusterPickHash), and an evicted group's must go unpicked for a frame.
        AIR_DCHECK(r.sizingFrame < frame, "group {} resident in the frame it took its slots", b.group);
        for (u32 i = 0; i < b.addressCount; ++i)
        {
            QueueSlotRecord(r.firstSlot + i, MakeSlot(b.group, i));
        }
        r.state = GroupState::Resident;
        QueueGroupRecord(b.group);
        mResident.push_back(b.group);
        ++mStats.loadedThisFrame;
        // Its latency: from the frame its load started (the frames' start times, while the ring holds that frame's).
        const u64 frames = frame - r.requestFrame;
        const double milliseconds =
            frames < mFrameSeconds.size()
                ? (mFrameSeconds[frame % mFrameSeconds.size()] - mFrameSeconds[r.requestFrame % mFrameSeconds.size()]) *
                      1000.0
                : 0.0;
        mStats.latencyFrames += float(frames);
        mStats.latencyMilliseconds += float(milliseconds);
        mStats.latencyFramesSum += double(frames);
        mStats.latencyMillisecondsSum += milliseconds;
        mStats.latencyMillisecondsMax = std::max(mStats.latencyMillisecondsMax, float(milliseconds));
        ++mStats.loads;
    }
    if (mStats.loadedThisFrame > 0)
    {
        mStats.latencyFrames /= float(mStats.loadedThisFrame);
        mStats.latencyMilliseconds /= float(mStats.loadedThisFrame);
    }

    // The coarse BLAS, once every coarsest group is resident.
    const bool buildCoarse = !mCoarseBuilt && std::all_of(mPinned.begin(), mPinned.end(), [&](u32 g)
                                                          { return mGroups[g].state == GroupState::Resident; });
    // The shared levels' BLAS, once their groups are resident too.
    const bool buildShared = !mSharedBuilt && !mShared.empty() && (mCoarseBuilt || buildCoarse) &&
                             std::all_of(mSharedPinned.begin(), mSharedPinned.end(),
                                         [&](u32 g) { return mGroups[g].state == GroupState::Resident; });

    // --- Passes ---
    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    // What the dynamics imported to trace before these passes (ImportTraced), else imported here.
    const std::optional<Traced> traced = mTracedGraph == &graph ? mTraced : std::nullopt;
    mTraced.reset();
    mTracedGraph = nullptr;
    const auto shared = [&](rdg::BufferRef Traced::*member, rhi::BufferHandle b, Access access)
    { return traced ? (*traced).*member : import(b, access); };
    const rdg::BufferRef groupTable = import(mGroupTable, Access::SRVCompute);
    const rdg::BufferRef slotTable = shared(&Traced::slots, mSlotTable, Access::SRVCompute);
    const rdg::BufferRef pool = shared(&Traced::pool, mGeometryPool, Access::SRVCompute);
    const rdg::BufferRef slotSpheres = import(mSlotSpheres, Access::SRVCompute);
    const rdg::BufferRef clasPool = shared(&Traced::clasPool, mClasPool, Access::AccelStructRead);
    const rdg::BufferRef scratch = import(mScratch, Access::UAVCompute);
    const rdg::BufferRef nodeTable = import(mNodeTable, Access::SRVCompute);
    const rdg::BufferRef meshTable = import(mMeshTable, Access::SRVCompute);
    const rdg::BufferRef rootTable = import(mRootTable, Access::SRVCompute);
    const rdg::BufferRef instanceTable = import(mInstanceTable, Access::SRVCompute);
    const rdg::BufferRef blas = shared(&Traced::blas, mBlas, Access::AccelStructRead);
    const rdg::BufferRef blasAddresses = import(mBlasAddresses, Access::SRVCompute);
    const rdg::BufferRef blasPool = shared(&Traced::blasPool, mBlasPool, Access::AccelStructRead);
    const rdg::BufferRef blasRecords = import(mBlasRecords, Access::SRVCompute);
    const rdg::BufferRef coarseBlas = shared(&Traced::coarseBlas, mCoarseBlas, Access::AccelStructRead);
    const rdg::BufferRef coarseAddresses = import(mCoarseAddresses, Access::SRVCompute);
    const rdg::BufferRef sharedBlas = shared(&Traced::sharedBlas, mSharedBlas, Access::AccelStructRead);
    const rdg::BufferRef sharedAddresses = import(mSharedAddresses, Access::SRVCompute);
    const rdg::BufferRef sharedTable = import(mSharedTable, Access::SRVCompute);
    const rdg::BufferRef sharedClusterList = import(mSharedClusterList, Access::SRVCompute);
    const rdg::BufferRef regularDescs = shared(&Traced::regularDescs, mRegularDescs, Access::SRVCompute);
    const rdg::BufferRef tlasScratch = import(mTlasScratch, Access::UAVCompute);
    Readback& readback = mReadbacks[frame % mReadbacks.size()];
    const rdg::BufferRef readbackRef = import(readback.buffer, Access::CopyDst);
    rhi::Device& device = mDevice;

    if (!uploads.empty())
    {
        graph.AddPass(
            "Clusters.Upload", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b) { b.Write(pool, Access::CopyDst); },
            [pool, uploads](rdg::PassContext& ctx)
            {
                const rhi::BufferHandle destination = ctx.Get(pool);
                for (const Upload& u : uploads)
                {
                    ctx.cmd.CopyBuffer(destination, u.destination, u.memory.buffer, u.memory.offset, u.memory.size);
                }
            });
    }
    // Streamed instances added or removed since the last frame: their tables and InstanceData (read by the TLAS build),
    // and the records of the blocks they gave back; a partitioned TLAS's instances to write again.
    const rdg::BufferRef descs = import(mTlasDescs, Access::SRVCompute);
    const TlasRefs tlasRefs{.descs = descs,
                            .partitions = mPartitioned ? import(mTlasPartitions, Access::SRVCompute) : rdg::BufferRef{},
                            .bounds = mPartitioned ? import(mTlasBounds, Access::SRVCompute) : rdg::BufferRef{}};
    const rdg::BufferRef sceneInstances =
        AddInstanceUpdates(graph, shaderRoot, instanceTable, regularDescs, tlasRefs, dynamic);
    const rdg::BufferRef instancesRead = sceneInstances.IsValid() ? sceneInstances : dynamic.instances;
    if (mRecordCount > 0)
    {
        const rdg::UploadAllocator::Allocation records = graph.AllocateUpload(mRecords.size(), 16);
        std::memcpy(records.cpu, mRecords.data(), mRecords.size());
        const gpu::ClusterUpdateConstants c{
            .records = records.srv, .offset = u32(records.offset), .count = mRecordCount};
        graph.AddPass(
            "Clusters.UpdateTables", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Write(groupTable, Access::UAVCompute);
                b.Write(slotTable, Access::UAVCompute);
                b.Write(blasRecords, Access::UAVCompute);
                b.Read(pool, Access::SRVCompute);
                b.Write(slotSpheres, Access::UAVCompute);
            },
            [c, groupTable, slotTable, blasRecords, pool, slotSpheres, updatePipeline](rdg::PassContext& ctx)
            {
                gpu::ClusterUpdateConstants k = c;
                k.groups = ctx.UAV(groupTable);
                k.slots = ctx.UAV(slotTable);
                k.blasRecords = ctx.UAV(blasRecords);
                k.pool = ctx.SRV(pool);
                k.spheres = ctx.UAV(slotSpheres);
                ctx.cmd.SetPipeline(updatePipeline);
                ctx.cmd.PushConstants(&k, sizeof(k));
                ctx.cmd.Dispatch(std::min(k.count, gpu::kClusterUpdateRowGroups),
                                 (k.count + gpu::kClusterUpdateRowGroups - 1) / gpu::kClusterUpdateRowGroups, 1);
            });
    }
    // CLAS: the new groups' sizes, the sized groups' builds (which read the cut out clusters' micromap indices).
    rdg::BufferRef sizes;
    rdg::BufferRef micromapIndices;
    if (mMicromaps != nullptr && (!sizing.empty() || !builds.empty()))
    {
        micromapIndices = import(mMicromaps->Indices(), Access::SRVCompute);
    }
    if (!sizing.empty())
    {
        const rdg::UploadAllocator::Allocation args =
            graph.AllocateUpload(u64(sizingClusters) * rhi::kClusterBuildArgsBytes, 16);
        u8* out = static_cast<u8*>(args.cpu);
        for (u32 g : sizing)
        {
            WriteClasArgs(g, out + u64(mGroups[g].sizingIndex) * rhi::kClusterBuildArgsBytes, poolBase);
        }
        sizes = import(mClasSizes, Access::UAVCompute);
        rhi::ClusterOperation op;
        op.limits = {.type = rhi::ClusterOpType::BuildClas,
                     .mode = rhi::ClusterOpMode::GetSizes,
                     .maxArgs = sizingClusters,
                     .maxTrianglesPerCluster = gpu::kClusterMaxTriangles,
                     .maxVerticesPerCluster = gpu::kClusterMaxVertices,
                     .maxTotalTriangles = sizingClusters * gpu::kClusterMaxTriangles,
                     .maxTotalVertices = sizingClusters * gpu::kClusterMaxVertices,
                     .maxGeometryIndex = u32(mSlotAllocator.Capacity()) - 1,
                     .opacityMicromaps = mMicromaps != nullptr};
        op.args = {args.buffer, args.offset, rhi::kClusterBuildArgsBytes};
        graph.AddPass(
            "Clusters.ClasSizes", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(pool, Access::SRVCompute);
                if (micromapIndices.IsValid())
                {
                    b.Read(micromapIndices, Access::SRVCompute);
                }
                b.Write(sizes, Access::UAVCompute);
                b.Write(scratch, Access::UAVCompute);
            },
            [op, sizes, scratch](rdg::PassContext& ctx)
            {
                rhi::ClusterOperation o = op;
                o.sizes = {ctx.Get(sizes), 0, 8};
                o.scratch = {ctx.Get(scratch)};
                ctx.cmd.ExecuteClusterOperations({&o, 1});
            });
        readback.sizingGroups = sizing;
        readback.sizeCount = sizingClusters;
    }
    if (!builds.empty())
    {
        const rdg::UploadAllocator::Allocation args =
            graph.AllocateUpload(u64(buildClusters) * rhi::kClusterBuildArgsBytes, 16);
        const rdg::UploadAllocator::Allocation addresses = graph.AllocateUpload(u64(buildClusters) * 8, 16);
        u8* out = static_cast<u8*>(args.cpu);
        u64* dst = static_cast<u64*>(addresses.cpu);
        u32 at = 0;
        for (const ClasBuild& b : builds)
        {
            WriteClasArgs(b.group, out + u64(at) * rhi::kClusterBuildArgsBytes, poolBase);
            std::memcpy(dst + at, mClasBuildAddresses.data() + b.firstAddress, u64(b.addressCount) * 8);
            at += b.addressCount;
        }
        rhi::ClusterOperation op;
        op.limits = {.type = rhi::ClusterOpType::BuildClas,
                     .mode = rhi::ClusterOpMode::ExplicitDestinations,
                     .maxArgs = buildClusters,
                     .maxTrianglesPerCluster = gpu::kClusterMaxTriangles,
                     .maxVerticesPerCluster = gpu::kClusterMaxVertices,
                     .maxTotalTriangles = buildClusters * gpu::kClusterMaxTriangles,
                     .maxTotalVertices = buildClusters * gpu::kClusterMaxVertices,
                     .maxGeometryIndex = u32(mSlotAllocator.Capacity()) - 1,
                     .opacityMicromaps = mMicromaps != nullptr};
        op.args = {args.buffer, args.offset, rhi::kClusterBuildArgsBytes};
        op.addresses = {addresses.buffer, addresses.offset, 8};
        graph.AddPass(
            "Clusters.BuildClas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(pool, Access::SRVCompute);
                if (micromapIndices.IsValid())
                {
                    b.Read(micromapIndices, Access::SRVCompute);
                }
                b.Write(clasPool, Access::AccelStructWrite);
                b.Write(scratch, Access::UAVCompute);
            },
            [op, scratch](rdg::PassContext& ctx)
            {
                rhi::ClusterOperation o = op;
                o.scratch = {ctx.Get(scratch)};
                ctx.cmd.ExecuteClusterOperations({&o, 1});
            });
    }
    if (buildCoarse)
    {
        // One BLAS per mesh over its coarsest groups' CLAS (the CPU knows where it put them).
        std::vector<BlasBuildArgs> args(mGeometry->meshes.size());
        std::vector<std::vector<u64>> perMesh(mGeometry->meshes.size());
        for (u32 g : mPinned)
        {
            for (u32 i = 0; i < Group(g).clusterCount; ++i)
            {
                perMesh[mGroups[g].mesh].push_back(ClasAddress(g, i));
            }
        }
        u32 total = 0;
        for (const auto& list : perMesh)
        {
            total += u32(list.size());
        }
        const rdg::UploadAllocator::Allocation lists = graph.AllocateUpload(std::max<u64>(u64(total) * 8, 8), 16);
        const u64 listBase = device.GetGpuAddress(lists.buffer) + lists.offset;
        u64* listOut = static_cast<u64*>(lists.cpu);
        u32 at = 0;
        for (size_t m = 0; m < perMesh.size(); ++m)
        {
            args[m].clasCount = u32(perMesh[m].size());
            args[m].addresses = listBase + u64(at) * 8;
            std::memcpy(listOut + at, perMesh[m].data(), perMesh[m].size() * 8);
            at += u32(perMesh[m].size());
        }
        const rdg::UploadAllocator::Allocation argMemory =
            graph.AllocateUpload(args.size() * sizeof(BlasBuildArgs), 16);
        std::memcpy(argMemory.cpu, args.data(), args.size() * sizeof(BlasBuildArgs));
        rhi::ClusterOperation op;
        u32 coarseMax = 1;
        for (const auto& list : perMesh)
        {
            coarseMax = std::max<u32>(coarseMax, u32(list.size()));
        }
        op.limits = {.type = rhi::ClusterOpType::BuildBlasFromClas,
                     .mode = rhi::ClusterOpMode::ImplicitDestinations,
                     .maxArgs = u32(args.size()),
                     .maxTotalClas = std::max<u32>(total, 1),
                     .maxClasPerBlas = coarseMax,
                     .opacityMicromaps = mMicromaps != nullptr};
        op.args = {argMemory.buffer, argMemory.offset, sizeof(BlasBuildArgs)};
        graph.AddPass(
            "Clusters.CoarseBlas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(clasPool, Access::AccelStructRead);
                b.Write(coarseBlas, Access::AccelStructWrite);
                b.Write(coarseAddresses, Access::UAVCompute);
                b.Write(scratch, Access::UAVCompute);
            },
            [op, coarseBlas, coarseAddresses, scratch](rdg::PassContext& ctx)
            {
                rhi::ClusterOperation o = op;
                o.result = {ctx.Get(coarseBlas)};
                o.addresses = {ctx.Get(coarseAddresses), 0, 8};
                o.scratch = {ctx.Get(scratch)};
                ctx.cmd.ExecuteClusterOperations({&o, 1});
            });
        mCoarseBuilt = true;
    }
    if (buildShared)
    {
        // One BLAS per shared level over its clusters' CLAS.
        std::vector<BlasBuildArgs> args(mShared.size());
        const rdg::UploadAllocator::Allocation lists =
            graph.AllocateUpload(std::max<u64>(u64(mSharedClusters.size()) * 8, 8), 16);
        const u64 listBase = device.GetGpuAddress(lists.buffer) + lists.offset;
        u64* listOut = static_cast<u64*>(lists.cpu);
        for (size_t c = 0; c < mSharedClusters.size(); ++c)
        {
            listOut[c] = ClasAddress(mSharedClusters[c].first, mSharedClusters[c].second);
        }
        u32 sharedMax = 1;
        for (size_t s = 0; s < mShared.size(); ++s)
        {
            args[s].clasCount = mShared[s].clusterCount;
            args[s].addresses = listBase + u64(mShared[s].firstCluster) * 8;
            sharedMax = std::max(sharedMax, mShared[s].clusterCount);
        }
        const rdg::UploadAllocator::Allocation argMemory =
            graph.AllocateUpload(args.size() * sizeof(BlasBuildArgs), 16);
        std::memcpy(argMemory.cpu, args.data(), args.size() * sizeof(BlasBuildArgs));
        rhi::ClusterOperation op;
        op.limits = {.type = rhi::ClusterOpType::BuildBlasFromClas,
                     .mode = rhi::ClusterOpMode::ImplicitDestinations,
                     .maxArgs = u32(args.size()),
                     .maxTotalClas = std::max<u32>(u32(mSharedClusters.size()), 1),
                     .maxClasPerBlas = sharedMax,
                     .opacityMicromaps = mMicromaps != nullptr};
        op.args = {argMemory.buffer, argMemory.offset, sizeof(BlasBuildArgs)};
        graph.AddPass(
            "Clusters.SharedBlas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(clasPool, Access::AccelStructRead);
                b.Write(sharedBlas, Access::AccelStructWrite);
                b.Write(sharedAddresses, Access::UAVCompute);
                b.Write(scratch, Access::UAVCompute);
            },
            [op, sharedBlas, sharedAddresses, scratch](rdg::PassContext& ctx)
            {
                rhi::ClusterOperation o = op;
                o.result = {ctx.Get(sharedBlas)};
                o.addresses = {ctx.Get(sharedAddresses), 0, 8};
                o.scratch = {ctx.Get(scratch)};
                ctx.cmd.ExecuteClusterOperations({&o, 1});
            });
        mSharedBuilt = true;
    }
    const bool sharedReady = mSharedBuilt; // the seeds may choose shared levels (built in this frame or before)

    // --- Level of detail ---
    const u32 instanceCount = u32(mInstances.size());
    const u32 tlasCount = mRegularCount + instanceCount;
    const u32 iterations = mTraverseIterations;
    gpu::ClusterTraversalConstants view{};
    view.cameraPosition = context.camera.position;
    // The cuts' errors (ClusterErrorAngles), times the memory-driven scale (UpdateLodScale) when the pools cannot
    // hold that much. The camera's in pixels of the render height: what a frame samples, so rendering below the
    // output (an upscaler) also draws and holds fewer triangles; in pixels of the output, DLSS Performance at
    // 2576 x 1683 drew triangles of a pixel or two over much of the image (half a render pixel), 2.9 times as
    // many for an image that hardly differed. The shadow maps' in pixels of the output height (their resolution does
    // not follow the render's; their bias is the sum of both errors), never finer than the camera's: they draw only
    // what the camera's cut keeps resident.
    const ClusterLodAngles lodAngles =
        ClusterErrorAngles(mSettings, mSceneLodScale * mLodScale, context.camera.verticalFov,
                           context.renderHeight > 0 ? context.renderHeight : context.height, context.height);
    view.errorScale = 1.0f / lodAngles.view;
    mStats.cutAngle = lodAngles.view;
    // The camera's motion for the requests (ClusterMotionHides), and its errors in the stats: the rotation's in pixels
    // of the render height.
    const u32 motionXY = u32(FloatToHalf(mRequestMotion.translation.x)) | u32(FloatToHalf(mRequestMotion.translation.y))
                                                                              << 16;
    const u32 motionZR = u32(FloatToHalf(mRequestMotion.translation.z)) | u32(FloatToHalf(mRequestMotion.rotation))
                                                                              << 16;
    mStats.motionError = hlsl::length(mRequestMotion.translation);
    mStats.motionPixels = mRequestMotion.rotation *
                          float(context.renderHeight > 0 ? context.renderHeight : context.height) /
                          (2.0f * std::tan(context.camera.verticalFov * 0.5f));
    // The view's cone: around the frustum's corners, 0.2 radians wider (what a turn brings into view has its
    // level about as long as streaming one level in takes at 45 degrees a second).
    {
        const float tanHalf = std::tan(context.camera.verticalFov * 0.5f);
        const float aspect = float(std::max(context.width, 1u)) / float(std::max(context.height, 1u));
        const float half = std::min(std::atan(tanHalf * std::sqrt(1.0f + aspect * aspect)) + 0.2f, 0.5f * 3.14159265f);
        view.viewForward = context.camera.Forward();
        view.viewCos = std::cos(half);
        view.viewSin = std::sin(half);
        view.offscreenScale = std::max(mSettings.offscreenLodScale, 1.0f);
    }
    view.zNear = 0.01f;
    view.instanceCount = instanceCount;
    view.maxSelected = mSettings.maxSelected;
    view.frame = u32(frame);
    // Where the dynamics' bodies rest on it, the geometry is no coarser than they need, whatever the camera sees (and
    // coarser alike when the pools are short).
    if (dynamic.detailGrid.IsValid() && mSettings.detailError > 0.0f)
    {
        view.detailGrid = dynamic.detailGridIndex;
        view.detailError = mSettings.detailError * mLodScale;
    }
    // The traversal state: the feedback, a queue per step (and one past the last), the selection's
    // dispatch; group counts y and z are 1.
    std::vector<gpu::ClusterQueueState> initial(iterations + 3);
    for (gpu::ClusterQueueState& s : initial)
    {
        s = {0, 0, 1, 1};
    }
    initial[0] = {0, 0, 0, 0};
    const rdg::BufferRef state =
        graph.UploadBuffer({.size = initial.size() * sizeof(gpu::ClusterQueueState),
                            .stride = sizeof(gpu::ClusterQueueState),
                            .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
                            .debugName = "Clusters.State"},
                           initial.data(), initial.size() * sizeof(gpu::ClusterQueueState));
    const rdg::BufferRef args = graph.CreateBuffer({.size = initial.size() * sizeof(gpu::ClusterQueueState),
                                                    .usage = BufferUsage::Indirect | BufferUsage::CopyDst,
                                                    .debugName = "Clusters.DispatchArgs"});
    const u32 neededWords = u32((mGroups.size() + 31) / 32);
    auto counter = [&](u64 elements, u32 stride, const char* name)
    {
        return graph.CreateBuffer(
            {.size = std::max<u64>(elements * stride, 16),
             .stride = stride,
             .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
             .debugName = name});
    };
    const rdg::BufferRef counts = counter(std::max(instanceCount, 1u), 4, "Clusters.Counts");
    const rdg::BufferRef traversedFlags = counter(std::max(instanceCount, 1u), 4, "Clusters.Traversed");
    const rdg::BufferRef cursors = counter(std::max(instanceCount, 1u), 4, "Clusters.Cursors");
    const rdg::BufferRef needed = counter(std::max(neededWords, 4u), 4, "Clusters.Needed");
    const rdg::BufferRef queueA = counter(mSettings.maxQueue, 8, "Clusters.QueueA");
    const rdg::BufferRef queueB = counter(mSettings.maxQueue, 8, "Clusters.QueueB");
    const rdg::BufferRef selected = counter(mSettings.maxSelected, 8, "Clusters.Selected");
    const rdg::BufferRef clasAddresses = counter(mSettings.maxSelected, 8, "Clusters.ClasAddresses");
    const rdg::BufferRef blasArgs = import(mBlasArgs, Access::SRVCompute);
    const rdg::BufferRef blasBuilt = import(mBlasBuilt, Access::SRVCompute);
    const rdg::BufferRef hashes = import(mBlasHashes, Access::SRVCompute);
    const rdg::BufferRef verdicts = import(mBlasVerdicts, Access::SRVCompute);
    const rdg::BufferRef destinations = import(mBlasDestinations, Access::SRVCompute);
    const rdg::BufferRef blasCounts = import(mBlasCounts, Access::SRVCompute);
    const rdg::BufferRef blasScratch = import(mBlasScratch, Access::UAVCompute);
    const rdg::BufferRef tlasOps = mPartitioned ? import(mTlasOps, Access::SRVCompute) : rdg::BufferRef{};

    graph.AddPass(
        "Clusters.Clear", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Write(counts, Access::UAVCompute);
            b.Write(needed, Access::UAVCompute);
            b.Write(blasCounts, Access::UAVCompute);
            if (tlasOps.IsValid())
            {
                b.Write(tlasOps, Access::UAVCompute); // the operations' counts
            }
        },
        [counts, needed, blasCounts, tlasOps, instanceCount, neededWords, clearPipeline](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(clearPipeline);
            for (const gpu::ClusterClearConstants& c :
                 {gpu::ClusterClearConstants{.buffer = ctx.UAV(counts), .words = std::max(instanceCount, 1u)},
                  gpu::ClusterClearConstants{.buffer = ctx.UAV(needed), .words = neededWords},
                  gpu::ClusterClearConstants{.buffer = ctx.UAV(blasCounts),
                                             .words = u32(sizeof(gpu::ClusterBlasCounts) / 4)},
                  gpu::ClusterClearConstants{.buffer = tlasOps.IsValid() ? ctx.UAV(tlasOps) : 0u,
                                             .words = tlasOps.IsValid() ? 13u : 0u}})
            {
                if (c.words > 0)
                {
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch((c.words + 255) / 256, 1, 1);
                }
            }
        });
    const u32 maxQueue = mSettings.maxQueue;
    // A cut of the DAG: the seed, then a step down the trees per level. The shadow maps' cut is coarser: the
    // camera's covers its needs (its own needed bits go to a buffer nobody reads), and it is culled with the
    // passes drawing it when no feature does.
    struct Cut
    {
        gpu::ClusterTraversalConstants view;
        rdg::BufferRef state, args, queueA, queueB, selected, counts, needed, traversed;
    };
    auto addCut = [&](const Cut& cut, bool shadow)
    {
        graph.AddPass(
            shadow ? "Clusters.ShadowSeed" : "Clusters.Seed", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(instanceTable, Access::SRVCompute);
                b.Read(meshTable, Access::SRVCompute);
                b.Read(rootTable, Access::SRVCompute);
                b.Write(cut.queueA, Access::UAVCompute);
                b.Write(cut.state, Access::UAVCompute);
                b.Write(cut.traversed, Access::UAVCompute);
                if (sharedReady)
                {
                    b.Read(sharedTable, Access::SRVCompute);
                }
                if (cut.view.detailError > 0.0f)
                {
                    b.Read(dynamic.detailGrid, Access::SRVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::ClusterSeedConstants c{};
                c.view = cut.view;
                c.instances = ctx.SRV(instanceTable);
                c.meshes = ctx.SRV(meshTable);
                c.roots = ctx.SRV(rootTable);
                c.queueOut = ctx.UAV(cut.queueA);
                c.state = ctx.UAV(cut.state);
                c.traversedFlags = ctx.UAV(cut.traversed);
                c.maxQueue = maxQueue;
                c.sharedLevels = sharedReady ? ctx.SRV(sharedTable) : 0u;
                ctx.cmd.SetPipeline(seedPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((std::max(instanceCount, 1u) + 63) / 64, 1, 1);
            });
        for (u32 k = 0; k < iterations; ++k)
        {
            const rdg::BufferRef in = k % 2 == 0 ? cut.queueA : cut.queueB;
            const rdg::BufferRef out = k % 2 == 0 ? cut.queueB : cut.queueA;
            const u64 argsOffset = u64(1 + k) * sizeof(gpu::ClusterQueueState) + 4; // groupsX, groupsY, groupsZ
            graph.AddPass(
                shadow ? "Clusters.ShadowTraverseArgs" : "Clusters.TraverseArgs", rdg::PassFlags::Copy,
                [&](rdg::PassBuilder& b)
                {
                    b.Read(cut.state, Access::CopySrc);
                    b.Write(cut.args, Access::CopyDst);
                },
                [state = cut.state, args = cut.args, argsOffset](rdg::PassContext& ctx)
                { ctx.cmd.CopyBuffer(ctx.Get(args), argsOffset - 4, ctx.Get(state), argsOffset - 4, 16); });
            graph.AddPass(
                shadow ? "Clusters.ShadowTraverse" : "Clusters.Traverse", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    b.Read(cut.args, Access::IndirectArgs);
                    b.Read(instanceTable, Access::SRVCompute);
                    b.Read(nodeTable, Access::SRVCompute);
                    b.Read(groupTable, Access::SRVCompute);
                    b.Read(slotTable, Access::SRVCompute);
                    b.Read(in, Access::SRVCompute);
                    b.Write(out, Access::UAVCompute);
                    b.Write(cut.state, Access::UAVCompute);
                    b.Write(cut.selected, Access::UAVCompute);
                    b.Write(cut.counts, Access::UAVCompute);
                    b.Write(cut.needed, Access::UAVCompute);
                    if (cut.view.detailError > 0.0f)
                    {
                        b.Read(dynamic.detailGrid, Access::SRVCompute);
                    }
                },
                [=](rdg::PassContext& ctx)
                {
                    gpu::ClusterTraverseConstants c{};
                    c.view = cut.view;
                    c.instances = ctx.SRV(instanceTable);
                    c.nodes = ctx.SRV(nodeTable);
                    c.groups = ctx.SRV(groupTable);
                    c.slots = ctx.SRV(slotTable);
                    c.queueIn = ctx.SRV(in);
                    c.queueOut = ctx.UAV(out);
                    c.state = ctx.UAV(cut.state);
                    c.iteration = k;
                    c.selected = ctx.UAV(cut.selected);
                    c.counts = ctx.UAV(cut.counts);
                    c.needed = ctx.UAV(cut.needed);
                    c.maxQueue = maxQueue;
                    c.iterations = iterations;
                    c.motionXY = motionXY;
                    c.motionZR = motionZR;
                    ctx.cmd.SetPipeline(traversePipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.DispatchIndirect(ctx.Get(cut.args), argsOffset);
                });
        }
    };
    addCut({view, state, args, queueA, queueB, selected, counts, needed, traversedFlags}, false);
    const u32 maxSelected = mSettings.maxSelected;
    // The cut follows from the view (its frame number aside), the group, slot and BLAS record tables (changed only
    // by a frame's records) and the instances (fixed): when none of them changed since the last build, the cluster
    // BLAS and the TLAS that build made are this frame's too, and are kept. A still camera builds neither once
    // streaming has settled: 1.8 ms a frame of Zorah at 2576 x 1683 (DLSS Performance). The traversal still runs,
    // for the streaming's feedback and the raster views' draw lists. (Where they changed, the scan still keeps the
    // BLAS of every instance whose picks did not.)
    gpu::ClusterTraversalConstants cutView = view;
    cutView.frame = 0;
    const bool keepBuild = mBuilt && mRecordCount == 0 && !sceneInstances.IsValid() && !buildCoarse && !buildShared &&
                           !mSettings.validate && SameBits(cutView, mBuiltView) &&
                           dynamic.detailVersion == mBuiltDetailVersion;
    mStats.builtThisFrame = !keepBuild;
    mStats.tlasRefit = false;
    if (!keepBuild)
    {
        mBuiltView = cutView;
        mBuiltDetailVersion = dynamic.detailVersion;
        mBuilt = true;
    }
    readback.built = !keepBuild;
    const u32 arenaArgs = std::max(instanceCount, 1u) * rhi::kBlasFromClasArgsBytes;
    // The selection's dispatch (one thread per pick): the hash, the fill and the camera's draw list.
    const u64 selectedArgsOffset = u64(iterations + 2) * sizeof(gpu::ClusterQueueState);
    graph.AddPass(
        "Clusters.FillArgs", rdg::PassFlags::Copy,
        [&](rdg::PassBuilder& b)
        {
            b.Read(state, Access::CopySrc);
            b.Write(args, Access::CopyDst);
        },
        [state, args, selectedArgsOffset](rdg::PassContext& ctx)
        { ctx.cmd.CopyBuffer(ctx.Get(args), selectedArgsOffset, ctx.Get(state), selectedArgsOffset, 16); });
    if (!keepBuild)
    {
        graph.AddPass(
            "Clusters.Hash", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(args, Access::IndirectArgs);
                b.Read(selected, Access::SRVCompute);
                b.Read(state, Access::SRVCompute);
                b.Write(hashes, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::ClusterHashConstants c{};
                c.selected = ctx.SRV(selected);
                c.state = ctx.SRV(state);
                c.hashes = ctx.UAV(hashes);
                c.maxSelected = maxSelected;
                ctx.cmd.SetPipeline(hashPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchIndirect(ctx.Get(args), selectedArgsOffset + 4);
            });
        graph.AddPass(
            "Clusters.Scan", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(counts, Access::SRVCompute);
                b.Write(hashes, Access::UAVCompute); // read, then zeroed
                b.Read(blasRecords, Access::SRVCompute);
                b.Write(blasBuilt, Access::UAVCompute);
                b.Write(verdicts, Access::UAVCompute);
                b.Write(cursors, Access::UAVCompute);
                b.Write(blasArgs, Access::UAVCompute);
                b.Write(destinations, Access::UAVCompute);
                b.Write(blasCounts, Access::UAVCompute);
                b.Write(state, Access::UAVCompute);
                b.Read(traversedFlags, Access::SRVCompute);
                // Only its address (the arguments point into it); written by the fill.
                b.Read(clasAddresses, Access::SRVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                const u64 base = ctx.device.GetGpuAddress(ctx.Get(clasAddresses));
                gpu::ClusterScanConstants c{};
                c.instanceCount = instanceCount;
                c.counts = ctx.SRV(counts);
                c.hashes = ctx.UAV(hashes);
                c.records = ctx.SRV(blasRecords);
                c.built = ctx.UAV(blasBuilt);
                c.verdicts = ctx.UAV(verdicts);
                c.cursors = ctx.UAV(cursors);
                c.blasArgs = ctx.UAV(blasArgs);
                c.arenaArgs = arenaArgs;
                c.destinations = ctx.UAV(destinations);
                c.blasCounts = ctx.UAV(blasCounts);
                c.clasArrayLow = u32(base);
                c.clasArrayHigh = u32(base >> 32);
                c.state = ctx.UAV(state);
                c.allocator = iterations + 2; // the selection's dispatch's free `count`
                c.traversedFlags = ctx.SRV(traversedFlags);
                ctx.cmd.SetPipeline(scanPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((std::max(instanceCount, 1u) + 63) / 64, 1, 1);
            });
    }
    rdg::BufferRef validationRef;
    rdg::BufferRef blasSizes; // the explicit build's results' sizes, checked against their blocks
    if (mSettings.validate)
    {
        const u64 bytes = ValidationLayout(std::max(instanceCount, 1u), mSettings.maxSelected).total;
        if (!mBlasSizes.IsValid())
        {
            mBlasSizes = mDevice.CreateBuffer({.size = u64(std::max(instanceCount, 1u)) * 8,
                                               .stride = 8,
                                               .usage = BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
                                               .debugName = "Clusters.BlasSizes"});
            auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
            cmd->Begin();
            const rhi::Barrier b = rhi::Barrier::Buf(mBlasSizes, Access::None, Access::UAVCompute);
            cmd->Barriers({&b, 1});
            cmd->End();
            rhi::CommandList* lists[] = {cmd.get()};
            mDevice.Submit(rhi::QueueType::Graphics, lists);
        }
        blasSizes = import(mBlasSizes, Access::UAVCompute);
        if (!readback.validation.IsValid())
        {
            readback.validation = mDevice.CreateBuffer({.size = bytes,
                                                        .usage = BufferUsage::CopyDst,
                                                        .memory = rhi::MemoryLocation::Readback,
                                                        .debugName = "Clusters.ValidationReadback"});
            auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
            cmd->Begin();
            const rhi::Barrier b = rhi::Barrier::Buf(readback.validation, Access::None, Access::CopyDst);
            cmd->Barriers({&b, 1});
            cmd->End();
            rhi::CommandList* lists[] = {cmd.get()};
            mDevice.Submit(rhi::QueueType::Graphics, lists);
        }
        validationRef = import(readback.validation, Access::CopyDst);
    }
    if (!keepBuild)
    {
        graph.AddPass(
            "Clusters.Fill", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(args, Access::IndirectArgs);
                b.Read(selected, Access::SRVCompute);
                b.Read(slotTable, Access::SRVCompute);
                b.Read(state, Access::SRVCompute);
                b.Write(cursors, Access::UAVCompute);
                b.Write(clasAddresses, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::ClusterFillConstants c{};
                c.selected = ctx.SRV(selected);
                c.slots = ctx.SRV(slotTable);
                c.cursors = ctx.UAV(cursors);
                c.clasAddresses = ctx.UAV(clasAddresses);
                c.state = ctx.SRV(state);
                c.maxSelected = maxSelected;
                ctx.cmd.SetPipeline(fillPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchIndirect(ctx.Get(args), selectedArgsOffset + 4);
            });
    }

    // The raster views' draw lists (slots::kClusterDrawList, kClusterShadowDrawList): a cut's clusters as
    // (scene instance, slot) pairs, the camera's being the TLAS's. Culled with the graph's other unused passes
    // when no feature reads them.
    {
        const rdg::BufferRef meshCoarse = import(mMeshCoarse, Access::SRVCompute);
        const rdg::BufferRef coarseGroups = import(mCoarseGroups, Access::SRVCompute);
        gpu::ClusterDrawListConstants d{};
        d.capacity = mDrawCapacity;
        d.maxSelected = maxSelected;
        d.firstInstance = mFirstTlasIndex;
        d.instanceCount = instanceCount;
        auto addDrawList = [&](const Cut& cut, bool shadow)
        {
            const rdg::BufferRef list =
                graph.CreateBuffer({.size = u64(std::max(mDrawCapacity, 1u)) * 8,
                                    .stride = 8,
                                    .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                    .debugName = shadow ? "Clusters.ShadowDrawList" : "Clusters.DrawList"});
            const u32 zeros[4] = {};
            const rdg::BufferRef count = graph.UploadBuffer(
                {.size = sizeof(zeros),
                 .stride = 4,
                 .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
                 .debugName = shadow ? "Clusters.ShadowDrawCount" : "Clusters.DrawCount"},
                zeros, sizeof(zeros));
            if (shadow) // the camera's cut copied its selection's dispatch (Clusters.FillArgs)
            {
                graph.AddPass(
                    "Clusters.ShadowFillArgs", rdg::PassFlags::Copy,
                    [&](rdg::PassBuilder& b)
                    {
                        b.Read(cut.state, Access::CopySrc);
                        b.Write(cut.args, Access::CopyDst);
                    },
                    [state = cut.state, args = cut.args, selectedArgsOffset](rdg::PassContext& ctx)
                    { ctx.cmd.CopyBuffer(ctx.Get(args), selectedArgsOffset, ctx.Get(state), selectedArgsOffset, 16); });
            }
            graph.AddPass(
                shadow ? "Clusters.ShadowDrawList" : "Clusters.DrawList", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    b.Read(cut.args, Access::IndirectArgs);
                    b.Read(cut.selected, Access::SRVCompute);
                    b.Read(cut.state, Access::SRVCompute);
                    b.Read(cut.traversed, Access::SRVCompute);
                    b.Read(instanceTable, Access::SRVCompute);
                    b.Read(meshCoarse, Access::SRVCompute);
                    b.Read(coarseGroups, Access::SRVCompute);
                    b.Read(groupTable, Access::SRVCompute);
                    b.Read(sharedTable, Access::SRVCompute);
                    b.Read(sharedClusterList, Access::SRVCompute);
                    b.Write(list, Access::UAVCompute);
                    b.Write(count, Access::UAVCompute);
                },
                [=](rdg::PassContext& ctx)
                {
                    gpu::ClusterDrawListConstants c = d;
                    c.list = ctx.UAV(list);
                    c.count = ctx.UAV(count);
                    c.state = ctx.SRV(cut.state);
                    c.selected = ctx.SRV(cut.selected);
                    c.instances = ctx.SRV(instanceTable);
                    c.traversedFlags = ctx.SRV(cut.traversed);
                    c.meshCoarse = ctx.SRV(meshCoarse);
                    c.coarseGroups = ctx.SRV(coarseGroups);
                    c.groups = ctx.SRV(groupTable);
                    c.sharedLevels = ctx.SRV(sharedTable);
                    c.sharedClusters = ctx.SRV(sharedClusterList);
                    ctx.cmd.SetPipeline(drawListPipeline);
                    c.mode = 0; // the picks: as many threads as the selection's fill
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.DispatchIndirect(ctx.Get(cut.args), selectedArgsOffset + 4);
                    c.mode = 1; // the instances not traversed (both append with atomics: no barrier between)
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch((std::max(c.instanceCount, 1u) + 63) / 64, 1, 1);
                });
            context.blackboard.SetBuffer(shadow ? slots::kClusterShadowDrawList : slots::kClusterDrawList, list);
            context.blackboard.SetBuffer(shadow ? slots::kClusterShadowDrawCount : slots::kClusterDrawCount, count);
        };
        addDrawList({view, state, args, queueA, queueB, selected, counts, needed, traversedFlags}, false);

        // The shadow maps' cut: coarser (lodAngles.shadow), its own buffers (the traversal state starts as the
        // camera's did).
        Cut shadowCut;
        shadowCut.view = view;
        shadowCut.view.errorScale = 1.0f / lodAngles.shadow;
        shadowCut.view.offscreenScale = 1.0f; // casters out of view shade it: as coarse as the camera has them
        shadowCut.view.detailGrid = 0;        // the bodies rest on what the camera's cut holds
        shadowCut.view.detailError = 0.0f;
        shadowCut.state = graph.UploadBuffer(
            {.size = initial.size() * sizeof(gpu::ClusterQueueState),
             .stride = sizeof(gpu::ClusterQueueState),
             .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
             .debugName = "Clusters.ShadowState"},
            initial.data(), initial.size() * sizeof(gpu::ClusterQueueState));
        shadowCut.args = graph.CreateBuffer({.size = initial.size() * sizeof(gpu::ClusterQueueState),
                                             .usage = BufferUsage::Indirect | BufferUsage::CopyDst,
                                             .debugName = "Clusters.ShadowDispatchArgs"});
        shadowCut.queueA = counter(mSettings.maxQueue, 8, "Clusters.ShadowQueueA");
        shadowCut.queueB = counter(mSettings.maxQueue, 8, "Clusters.ShadowQueueB");
        shadowCut.selected = counter(mSettings.maxSelected, 8, "Clusters.ShadowSelected");
        shadowCut.counts = counter(std::max(instanceCount, 1u), 4, "Clusters.ShadowCounts"); // unread
        shadowCut.needed = counter(std::max(neededWords, 4u), 4, "Clusters.ShadowNeeded");   // unread
        shadowCut.traversed = counter(std::max(instanceCount, 1u), 4, "Clusters.ShadowTraversed");
        addCut(shadowCut, true);
        addDrawList(shadowCut, true);
        // How far the shadow cut's casters and the camera cut's receivers may lie apart at a metre from the
        // camera, in metres: the sum of their errors.
        context.blackboard.SetValue(slots::kClusterShadowError, double(lodAngles.shadow) + double(lodAngles.view));
        context.blackboard.SetValue(slots::kClusterDrawCapacity, double(mDrawCapacity));
        context.blackboard.SetValue(slots::kClusterSlotCapacity, double(mSlotAllocator.Capacity()));
        context.blackboard.SetBuffer(slots::kClusterGroups, groupTable);
        context.blackboard.SetBuffer(slots::kClusterSlots, slotTable);
        context.blackboard.SetBuffer(slots::kClusterGeometry, pool);
        context.blackboard.SetBuffer(slots::kClusterSlotSpheres, slotSpheres);
        if (!mCasterChanges.empty())
        {
            std::vector<hlsl::float4> boxes;
            boxes.reserve(mCasterChanges.size() * 2);
            for (const InstanceBounds& b : mCasterChanges)
            {
                boxes.push_back(hlsl::float4(b.min.x, b.min.y, b.min.z, 0.0f));
                boxes.push_back(hlsl::float4(b.max.x, b.max.y, b.max.z, 0.0f));
            }
            const rdg::BufferRef changes = graph.UploadBuffer({.size = boxes.size() * sizeof(hlsl::float4),
                                                               .stride = sizeof(hlsl::float4),
                                                               .usage = BufferUsage::ShaderResource,
                                                               .debugName = "Clusters.CasterChanges"},
                                                              boxes.data(), boxes.size() * sizeof(hlsl::float4));
            context.blackboard.SetBuffer(slots::kClusterCasterChanges, changes);
            context.blackboard.SetValue(slots::kClusterCasterChangeCount, double(mCasterChanges.size()));
            mCasterChanges.clear();
        }
    }
    if (!keepBuild)
    {
        // The instances whose picks changed: into their blocks (explicit destinations) and, those without a block that
        // holds them, into the arena (implicit destinations); both batches at once (their scratch apart), as many
        // arguments as the scan counted.
        rhi::ClusterOperation arenaOp;
        arenaOp.limits = {.type = rhi::ClusterOpType::BuildBlasFromClas,
                          .mode = rhi::ClusterOpMode::ImplicitDestinations,
                          .maxArgs = std::max(instanceCount, 1u),
                          .maxTotalClas = mSettings.maxSelected,
                          .maxClasPerBlas = mSettings.maxSelected,
                          .opacityMicromaps = mMicromaps != nullptr};
        rhi::ClusterOperation blockOp = arenaOp;
        blockOp.limits.mode = rhi::ClusterOpMode::ExplicitDestinations;
        graph.AddPass(
            "Clusters.BuildBlas", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(blasArgs, Access::SRVCompute);
                b.Read(blasCounts, Access::SRVCompute);
                b.Read(destinations, Access::SRVCompute);
                b.Read(clasAddresses, Access::SRVCompute);
                b.Read(clasPool, Access::AccelStructRead);
                b.Write(blas, Access::AccelStructWrite);
                b.Write(blasPool, Access::AccelStructWrite);
                b.Write(blasAddresses, Access::UAVCompute);
                b.Write(scratch, Access::UAVCompute);
                b.Write(blasScratch, Access::UAVCompute);
                if (blasSizes.IsValid())
                {
                    b.Write(blasSizes, Access::UAVCompute);
                }
            },
            [blockOp, arenaOp, blasArgs, blasCounts, destinations, blas, blasAddresses, scratch, blasScratch, blasSizes,
             arenaArgs](rdg::PassContext& ctx)
            {
                rhi::ClusterOperation ops[2] = {blockOp, arenaOp};
                ops[0].args = {ctx.Get(blasArgs), 0, rhi::kBlasFromClasArgsBytes};
                ops[0].argCount = {ctx.Get(blasCounts), offsetof(gpu::ClusterBlasCounts, rebuilt)};
                ops[0].addresses = {ctx.Get(destinations), 0, 8};
                ops[0].scratch = {ctx.Get(blasScratch)};
                ops[1].args = {ctx.Get(blasArgs), arenaArgs, rhi::kBlasFromClasArgsBytes};
                ops[1].argCount = {ctx.Get(blasCounts), offsetof(gpu::ClusterBlasCounts, arena)};
                ops[1].result = {ctx.Get(blas)};
                ops[1].addresses = {ctx.Get(blasAddresses), 0, 8};
                ops[1].scratch = {ctx.Get(scratch)};
                ctx.cmd.ExecuteClusterOperations(ops);
                if (blasSizes.IsValid()) // ClusterSettings::validate: what the device built, against the blocks
                {
                    rhi::ClusterOperation measure = blockOp;
                    measure.limits.mode = rhi::ClusterOpMode::GetSizes;
                    measure.args = ops[0].args;
                    measure.argCount = ops[0].argCount;
                    measure.sizes = {ctx.Get(blasSizes), 0, 8};
                    measure.scratch = {ctx.Get(blasScratch)};
                    ctx.cmd.ExecuteClusterOperations({&measure, 1});
                }
            });
    }
    if (validationRef.IsValid())
    {
        // The BLAS arguments, the picks per instance and the address array, checked when read back.
        readback.clasMeshes.clear();
        for (u32 g : mResident)
        {
            if (mGroups[g].state == GroupState::Resident)
            {
                for (u32 i = 0; i < Group(g).clusterCount; ++i)
                {
                    readback.clasMeshes.emplace_back(ClasAddress(g, i), mGroups[g].mesh);
                }
            }
        }
        std::sort(readback.clasMeshes.begin(), readback.clasMeshes.end());
        readback.records = mBlasRecordsCpu;
        const rdg::BufferRef validation = validationRef;
        const ValidationLayout at(std::max(instanceCount, 1u), maxSelected);
        graph.AddPass(
            "Clusters.ValidationReadback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                for (const rdg::BufferRef& r : {blasArgs, counts, verdicts, destinations, blasCounts, blasSizes,
                                                clasAddresses, selected, state, cursors})
                {
                    b.Read(r, Access::CopySrc);
                }
                b.Write(validation, Access::CopyDst);
            },
            [=](rdg::PassContext& ctx)
            {
                const rhi::BufferHandle out = ctx.Get(validation);
                const u64 n = std::max(instanceCount, 1u);
                ctx.cmd.CopyBuffer(out, at.args, ctx.Get(blasArgs), 0, n * 2 * rhi::kBlasFromClasArgsBytes);
                ctx.cmd.CopyBuffer(out, at.counts, ctx.Get(counts), 0, n * 4);
                ctx.cmd.CopyBuffer(out, at.verdicts, ctx.Get(verdicts), 0, n * 4);
                ctx.cmd.CopyBuffer(out, at.destinations, ctx.Get(destinations), 0, n * 8);
                ctx.cmd.CopyBuffer(out, at.blasCounts, ctx.Get(blasCounts), 0, sizeof(gpu::ClusterBlasCounts));
                ctx.cmd.CopyBuffer(out, at.sizes, ctx.Get(blasSizes), 0, n * 8);
                ctx.cmd.CopyBuffer(out, at.clas, ctx.Get(clasAddresses), 0, u64(maxSelected) * 8);
                ctx.cmd.CopyBuffer(out, at.picks, ctx.Get(selected), 0, u64(maxSelected) * 8);
                ctx.cmd.CopyBuffer(out, at.state, ctx.Get(state), 0, sizeof(gpu::ClusterFeedback));
                ctx.cmd.CopyBuffer(out, at.cursors, ctx.Get(cursors), 0, n * 4);
            });
    }
    else
    {
        readback.clasMeshes.clear();
    }
    const u32 regularCount = mRegularCount;
    const rhi::AccelStructHandle tlas = mTlas;
    const rdg::BufferRef tlasToken = shared(&Traced::tlasToken, mTlasToken, Access::SRVCompute);
    // Kept (keepBuild): the compute queue's tracers find no build to wait for. They trace the one an earlier frame
    // built on the graphics queue, done before they start: the compute queue starts every frame after the graphics
    // queue's prologue, and every frame ends with the graphics queue waiting for the compute queue (RenderGraph),
    // so the next build cannot overtake them either.
    // Moved regular instances (leaves the wind blows, Dynamics.h) need a TLAS even where the cut is kept: the cluster
    // BLAS of the last build are this frame's, and so are this frame's picks it is made from.
    if ((!keepBuild || dynamic.moved) && mPartitioned)
    {
        // The partitioned TLAS changes in place: the instances whose TLAS instance or BLAS address changed, all of
        // them in its first build. A frame that kept the cluster BLAS changes regular instances only: the verdicts
        // are the last build's, whose instances built again would be updated again in every such frame. Streamed
        // instances that came, went, moved or left the TLAS never leave a frame kept (their records make it build:
        // AddInstanceUpdates), so the instances Clusters.UpdateInstances marked are always written or disabled here.
        const u32 clusterOps = keepBuild ? 0u : instanceCount;
        const rdg::BufferRef partitions = tlasRefs.partitions;
        const rdg::BufferRef bounds = tlasRefs.bounds;
        const rdg::BufferRef writes = import(mTlasWrites, Access::SRVCompute);
        const rdg::BufferRef updates = import(mTlasUpdates, Access::SRVCompute);
        const bool firstBuild = !mTlasBuilt;
        mTlasBuilt = true;
        const u64 writesAddress = mDevice.GetGpuAddress(mTlasWrites);
        const u64 updatesAddress = mDevice.GetGpuAddress(mTlasUpdates);
        graph.AddPass(
            "Clusters.TlasOps", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(instanceTable, Access::SRVCompute);
                b.Read(verdicts, Access::SRVCompute);
                b.Read(blasRecords, Access::SRVCompute);
                b.Read(blasAddresses, Access::SRVCompute);
                b.Read(coarseAddresses, Access::SRVCompute);
                b.Read(sharedAddresses, Access::SRVCompute);
                b.Read(regularDescs, Access::SRVCompute);
                b.Read(partitions, Access::SRVCompute);
                b.Read(bounds, Access::SRVCompute);
                b.Write(descs, Access::UAVCompute);
                b.Write(writes, Access::UAVCompute);
                b.Write(updates, Access::UAVCompute);
                b.Write(tlasOps, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::ClusterTlasOpsConstants c{};
                c.instances = ctx.SRV(instanceTable);
                c.verdicts = ctx.SRV(verdicts);
                c.records = ctx.SRV(blasRecords);
                c.arenaAddresses = ctx.SRV(blasAddresses);
                c.coarseAddresses = ctx.SRV(coarseAddresses);
                c.sharedAddresses = ctx.SRV(sharedAddresses);
                c.regularDescs = ctx.SRV(regularDescs);
                c.held = ctx.UAV(descs);
                c.partitions = ctx.SRV(partitions);
                c.bounds = ctx.SRV(bounds);
                c.writes = ctx.UAV(writes);
                c.updates = ctx.UAV(updates);
                c.ops = ctx.UAV(tlasOps);
                c.regularCount = regularCount;
                c.clusterCount = clusterOps;
                c.writeAll = firstBuild ? 1u : 0u;
                c.writesLow = u32(writesAddress);
                c.writesHigh = u32(writesAddress >> 32);
                c.updatesLow = u32(updatesAddress);
                c.updatesHigh = u32(updatesAddress >> 32);
                ctx.cmd.SetPipeline(tlasOpsPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((std::max(regularCount + clusterOps, 1u) + 63) / 64, 1, 1);
            });
        graph.AddPass(
            "Clusters.BuildTlas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(tlasOps, Access::SRVCompute);
                b.Read(writes, Access::SRVCompute);
                b.Read(updates, Access::SRVCompute);
                b.Read(blas, Access::AccelStructRead);
                b.Read(blasPool, Access::AccelStructRead);
                b.Read(coarseBlas, Access::AccelStructRead);
                b.Read(sharedBlas, Access::AccelStructRead);
                if (instancesRead.IsValid())
                {
                    b.Read(instancesRead, Access::SRVCompute);
                }
                b.Write(tlasScratch, Access::UAVCompute);
                b.Write(tlasToken, Access::UAVCompute); // what the compute queue's tracers wait for
            },
            [tlas, tlasOps, tlasScratch, firstBuild](rdg::PassContext& ctx)
            {
                const rhi::BufferHandle ops = ctx.Get(tlasOps);
                ctx.cmd.BuildPartitionedTlas(tlas, {ops, 0}, {ops, 48}, ctx.Get(tlasScratch), firstBuild);
            });
    }
    else if (!keepBuild || dynamic.moved || dynamic.terrainBlas.IsValid() || dynamic.oceanBlas.IsValid() ||
             dynamic.ocean)
    {
        if (dynamic.ocean)
        {
            dynamic.ocean->AddTlasInstance(graph, regularDescs, regularCount);
        }
        // A refit of the last build's tree (TlasRefits) where the instances are that build's: none came, went, was
        // hidden or moved by the CPU (the render origin: a frame of instance updates, sceneInstances), and each has had
        // a BLAS since (the coarse BLAS, which instances without picks take, built anew: before it they had none).
        const bool refit = mTlasRefits.Next(!sceneInstances.IsValid() && !dynamic.came && !dynamic.ocean &&
                                            mCoarseBuilt && !buildCoarse && !buildShared && !mSettings.validate);
        mStats.tlasRefit = refit;
        graph.AddPass(
            "Clusters.Instances", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(instanceTable, Access::SRVCompute);
                b.Read(verdicts, Access::SRVCompute);
                b.Read(blasRecords, Access::SRVCompute);
                b.Read(blasAddresses, Access::SRVCompute);
                b.Read(coarseAddresses, Access::SRVCompute);
                b.Read(sharedAddresses, Access::SRVCompute);
                b.Read(regularDescs, Access::SRVCompute);
                b.Write(descs, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::ClusterInstanceConstants c{};
                c.instances = ctx.SRV(instanceTable);
                c.verdicts = ctx.SRV(verdicts);
                c.records = ctx.SRV(blasRecords);
                c.arenaAddresses = ctx.SRV(blasAddresses);
                c.coarseAddresses = ctx.SRV(coarseAddresses);
                c.sharedAddresses = ctx.SRV(sharedAddresses);
                c.descs = ctx.UAV(descs);
                c.regularDescs = ctx.SRV(regularDescs);
                c.regularCount = regularCount;
                c.clusterCount = instanceCount;
                ctx.cmd.SetPipeline(instancesPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((std::max(tlasCount, 1u) + 63) / 64, 1, 1);
            });
        graph.AddPass(
            "Clusters.BuildTlas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(descs, Access::SRVCompute);
                b.Read(blas, Access::AccelStructRead);
                b.Read(blasPool, Access::AccelStructRead);
                b.Read(coarseBlas, Access::AccelStructRead);
                b.Read(sharedBlas, Access::AccelStructRead);
                if (instancesRead.IsValid())
                {
                    b.Read(instancesRead, Access::SRVCompute);
                }
                if (dynamic.terrainBlas.IsValid())
                {
                    b.Read(dynamic.terrainBlas, Access::AccelStructRead);
                }
                if (dynamic.oceanBlas.IsValid())
                {
                    b.Read(dynamic.oceanBlas, Access::AccelStructRead);
                }
                b.Write(tlasScratch, Access::UAVCompute);
                b.Write(tlasToken, Access::UAVCompute); // what the compute queue's tracers wait for
            },
            [tlas, descs, tlasScratch, tlasCount, refit](rdg::PassContext& ctx)
            { ctx.cmd.BuildTlasFromBuffer(tlas, ctx.Get(descs), 0, tlasCount, ctx.Get(tlasScratch), refit); });
    }
    context.blackboard.SetBuffer(slots::kSceneTlasBuilt, tlasToken);

    // What this frame needed and measured, read back a few frames later.
    const u64 neededOffset = sizeof(gpu::ClusterFeedback);
    const u64 sizesOffset = neededOffset + u64(neededWords) * 4;
    const u64 blasOffset = sizesOffset + u64(mMaxSizingPerFrame) * 8;
    const u32 sizeCount = sizing.empty() ? 0 : sizingClusters;
    graph.AddPass(
        "Clusters.Feedback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(state, Access::CopySrc);
            b.Read(needed, Access::CopySrc);
            b.Read(blasCounts, Access::CopySrc);
            b.Read(counts, Access::CopySrc);
            if (sizes.IsValid())
            {
                b.Read(sizes, Access::CopySrc);
            }
            if (tlasOps.IsValid())
            {
                b.Read(tlasOps, Access::CopySrc);
            }
            b.Write(readbackRef, Access::CopyDst);
        },
        [state, needed, sizes, blasCounts, counts, tlasOps, readbackRef, neededOffset, sizesOffset, blasOffset,
         neededWords, sizeCount, instanceCount](rdg::PassContext& ctx)
        {
            const rhi::BufferHandle rb = ctx.Get(readbackRef);
            ctx.cmd.CopyBuffer(rb, 0, ctx.Get(state), 0, sizeof(gpu::ClusterFeedback));
            ctx.cmd.CopyBuffer(rb, neededOffset, ctx.Get(needed), 0, u64(neededWords) * 4);
            ctx.cmd.CopyBuffer(rb, blasOffset, ctx.Get(blasCounts), 0, sizeof(gpu::ClusterBlasCounts));
            if (instanceCount > 0)
            {
                ctx.cmd.CopyBuffer(rb, blasOffset + sizeof(gpu::ClusterBlasCounts), ctx.Get(counts), 0,
                                   u64(instanceCount) * 4);
            }
            if (sizeCount > 0)
            {
                ctx.cmd.CopyBuffer(rb, sizesOffset, ctx.Get(sizes), 0, u64(sizeCount) * 8);
            }
            if (tlasOps.IsValid())
            {
                const u64 tlasOffset = blasOffset + sizeof(gpu::ClusterBlasCounts) + u64(instanceCount) * 4;
                ctx.cmd.CopyBuffer(rb, tlasOffset, ctx.Get(tlasOps), 0, kTlasOpsReadBytes);
            }
        });
    readback.frame = frame;
    readback.lodScale = mLodScale;
    if (sizing.empty())
    {
        readback.sizingGroups.clear();
        readback.sizeCount = 0;
    }

    mStats.reading = u32(mToRead.size() + mArriving.size() + mQueuedReads.size()); // a FileReader's
    for (const std::unique_ptr<ReadBatch>& b : mReads)
    {
        mStats.reading += u32(b->groups.size());
    }
    mStats.readBytes += mStats.readBytesThisFrame;
    mStats.streamedBytes += mStats.uploadedBytesThisFrame;
    mStats.streamCpuMillisecondsSum += mStats.streamCpuMilliseconds;
    mStats.uploading = u32(mToUpload.size());
    mStats.sizing = 0;
    for (const Readback& r : mReadbacks)
    {
        mStats.sizing += r.frame != ~0ull ? u32(r.sizingGroups.size()) : 0u;
    }
    mStats.building = u32(mToBuild.size());
    mStats.loading = mStats.reading + mStats.uploading + mStats.sizing + mStats.building;
    // Evicted groups leave the list every frame, not only when MakeRoom needs room: one evicted and made resident again
    // in between would be listed twice, evicted twice, and leave its parents counting one resident child too few.
    std::erase_if(mResident, [&](u32 g) { return mGroups[g].state != GroupState::Resident; });
    mStats.residentGroups = u32(mResident.size());
    u64 triangles = 0;
    for (u32 g : mResident)
    {
        triangles += Group(g).triangleCount;
    }
    mStats.residentTriangles = triangles;
    UpdateStats();
    if (mVersion && (mStats.loadedThisFrame > 0 || mStats.evictedThisFrame > 0))
    {
        ++*mVersion; // GpuScene::geometryVersion: accumulated images start again
    }
}

} // namespace air::renderer
