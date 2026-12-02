// Clustered meshes on the GPU (ClusterScene.h): tables, streaming, level of detail, cluster BLAS and the
// frame's TLAS.

#include "ClusterScene.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/UploadQueue.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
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
constexpr u32 kMaxSizingPerFrame = 1u << 16; // clusters whose CLAS are sized or built in one frame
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

ClusterScene::ClusterScene(rhi::Device& device, const SceneDesc& desc, const ClusterSettings& settings,
                           u32 firstTlasIndex, std::span<const u8> regularInstances, rhi::AccelStructHandle tlas,
                           u64* version)
    : mDevice(device), mGeometry(desc.clusterGeometry), mInstances(desc.clusterInstances), mSettings(settings),
      mFirstTlasIndex(firstTlasIndex), mRegularCount(u32(regularInstances.size() / rhi::kTlasInstanceBytes)),
      mTlas(tlas), mVersion(version)
{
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
    for (u32& base : mMeshMaterialBase)
    {
        base = base == ~0u ? 0 : base;
    }
    const ClusterPoolSizes pools = ClusterPoolBytes(mSettings, mDevice.GetVideoMemoryBudget().budgetBytes);
    mSettings.geometryBytes = pools.geometryBytes;
    mSettings.clasBytes = pools.clasBytes;
    mGeometryAllocator.Reset(mSettings.geometryBytes);
    mClasAllocator.Reset(mSettings.clasBytes);
    mSlotAllocator.Reset(std::min(mSettings.maxSlots, gpu::kClusterMaxSlots));
    mMaxSizingPerFrame = kMaxSizingPerFrame;
    CreateResources(regularInstances);
    UpdateStats();
    AIR_LOG(Info, "Clusters",
            "'{}': {} clustered instances of {} meshes, {} groups ({} always resident), {} tree nodes, {} traversal "
            "steps; pools {} MiB geometry, {} MiB CLAS",
            desc.name, mInstances.size(), mGeometry->meshes.size(), groups, mPinned.size(), nodes, mTraverseIterations,
            mSettings.geometryBytes >> 20, mSettings.clasBytes >> 20);
}

ClusterScene::~ClusterScene()
{
    for (const std::unique_ptr<ReadBatch>& batch : mReads)
    {
        batch->task.Wait();
    }
    Pipelines& p = mPipelines;
    for (LazyComputePipeline* pipeline :
         {&p.clear, &p.update, &p.seed, &p.traverse, &p.scan, &p.fill, &p.instances, &p.drawList})
    {
        pipeline->Destroy(mDevice);
    }
    for (rhi::BufferHandle b :
         {mGroupTable,  mNodeTable, mMeshTable,     mRootTable,  mInstanceTable,   mSlotTable,  mGeometryPool,
          mClasPool,    mBlas,      mBlasAddresses, mCoarseBlas, mCoarseAddresses, mScratch,    mRegularDescs,
          mTlasScratch, mTlasToken, mBlasArgs,      mTlasDescs,  mClasSizes,       mMeshCoarse, mCoarseGroups})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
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

void ClusterScene::CreateResources(std::span<const u8> regularInstances)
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
    mRegularDescs = upload(regularInstances.data(), regularInstances.size(), 0, "Clusters.RegularInstances");
    std::vector<u64> zeros(mGeometry->meshes.size(), 0);
    mCoarseAddresses = upload(zeros.data(), zeros.size() * sizeof(u64), sizeof(u64), "Clusters.CoarseBlasAddresses");
    // Raster views' draw list: per mesh its coarsest groups; the list holds the picks and every instance's
    // coarsest clusters.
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
        u64 capacity = mSettings.maxSelected;
        for (const ClusterInstance& instance : mInstances)
        {
            capacity += coarseClusters[instance.mesh];
        }
        mDrawCapacity = u32(std::min<u64>(capacity, 1u << 26));
        mMeshCoarse =
            upload(meshCoarse.data(), meshCoarse.size() * sizeof(u32), 2 * sizeof(u32), "Clusters.MeshCoarse");
        mCoarseGroups =
            upload(coarseGroups.data(), coarseGroups.size() * sizeof(u32), sizeof(u32), "Clusters.CoarseGroups");
    }
    uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
    uploads.WaitOnCpu(uploads.Submit());

    mGeometryPool = mDevice.CreateBuffer(
        {.size = mSettings.geometryBytes,
         .usage = BufferUsage::ShaderResource | BufferUsage::CopyDst | BufferUsage::AccelStructBuildInput,
         .debugName = "Clusters.GeometryPool"});
    mClasPool = mDevice.CreateBuffer(
        {.size = mSettings.clasBytes, .usage = BufferUsage::AccelStructStorage, .debugName = "Clusters.ClasPool"});
    AIR_CHECK(mSlotTable.IsValid() && mGeometryPool.IsValid() && mClasPool.IsValid(),
              "out of video memory for the clustered meshes' pools ({} MiB geometry, {} MiB CLAS)",
              mSettings.geometryBytes >> 20, mSettings.clasBytes >> 20);

    // The cluster operations' worst cases: this frame's BLAS (one per instance over the picked clusters),
    // the coarse BLAS (one per mesh), and a frame's CLAS sizes and builds.
    const u32 instanceCount = std::max<u32>(u32(mInstances.size()), 1);
    rhi::ClusterOpLimits blas{.type = rhi::ClusterOpType::BuildBlasFromClas,
                              .mode = rhi::ClusterOpMode::ImplicitDestinations,
                              .maxArgs = instanceCount,
                              .maxTotalClas = mSettings.maxSelected,
                              .maxClasPerBlas = mSettings.maxSelected};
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
    rhi::ClusterOpLimits clas{.type = rhi::ClusterOpType::BuildClas,
                              .mode = rhi::ClusterOpMode::GetSizes,
                              .maxArgs = mMaxSizingPerFrame,
                              .maxTrianglesPerCluster = gpu::kClusterMaxTriangles,
                              .maxVerticesPerCluster = gpu::kClusterMaxVertices,
                              .maxTotalTriangles = mMaxSizingPerFrame * gpu::kClusterMaxTriangles,
                              .maxTotalVertices = mMaxSizingPerFrame * gpu::kClusterMaxVertices,
                              .maxGeometryIndex = u32(mSlotAllocator.Capacity()) - 1};
    const rhi::ClusterOpSizes sizing = mDevice.GetClusterOperationSizes(clas);
    clas.mode = rhi::ClusterOpMode::ExplicitDestinations;
    const rhi::ClusterOpSizes building = mDevice.GetClusterOperationSizes(clas);
    mBlasResultBytes = blasSizes.resultBytes;
    mCoarseBlasBytes = coarseSizes.resultBytes;
    mScratchBytes = std::max(
        {blasSizes.scratchBytes, coarseSizes.scratchBytes, sizing.scratchBytes, building.scratchBytes, u64(256)});
    mBlas = mDevice.CreateBuffer({.size = std::max<u64>(mBlasResultBytes, 256),
                                  .usage = BufferUsage::AccelStructStorage,
                                  .debugName = "Clusters.Blas"});
    mCoarseBlas = mDevice.CreateBuffer({.size = std::max<u64>(mCoarseBlasBytes, 256),
                                        .usage = BufferUsage::AccelStructStorage,
                                        .debugName = "Clusters.CoarseBlas"});
    mBlasAddresses = mDevice.CreateBuffer({.size = u64(instanceCount) * 8,
                                           .stride = 8,
                                           .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                           .debugName = "Clusters.BlasAddresses"});
    mScratch = mDevice.CreateBuffer(
        {.size = mScratchBytes, .usage = BufferUsage::UnorderedAccess, .debugName = "Clusters.Scratch"});
    mTlasScratch = mDevice.CreateBuffer({.size = std::max<u64>(mDevice.GetAccelStructScratchSize(mTlas), 256),
                                         .usage = BufferUsage::UnorderedAccess,
                                         .debugName = "Clusters.TlasScratch"});
    mTlasToken = mDevice.CreateBuffer({.size = 256,
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                       .debugName = "Clusters.TlasBuilt"});
    mBlasArgs = mDevice.CreateBuffer(
        {.size = u64(instanceCount) * rhi::kBlasFromClasArgsBytes,
         .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
         .debugName = "Clusters.BlasArgs"});
    mTlasDescs = mDevice.CreateBuffer({.size = u64(mRegularCount + instanceCount) * rhi::kTlasInstanceBytes,
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                       .debugName = "Clusters.TlasInstances"});
    mClasSizes = mDevice.CreateBuffer({.size = u64(mMaxSizingPerFrame) * 8,
                                       .stride = 8,
                                       .usage = BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
                                       .debugName = "Clusters.ClasSizes"});
    AIR_CHECK(mBlas.IsValid() && mCoarseBlas.IsValid() && mScratch.IsValid() && mBlasArgs.IsValid() &&
                  mTlasDescs.IsValid() && mClasSizes.IsValid(),
              "out of video memory for the clustered meshes' BLAS ({} MiB)", mBlasResultBytes >> 20);

    // The persistent buffers start in the states every frame imports them in.
    {
        std::vector<rhi::Barrier> barriers = {
            rhi::Barrier::Buf(mSlotTable, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mGeometryPool, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mClasPool, Access::None, Access::AccelStructRead),
            rhi::Barrier::Buf(mBlas, Access::None, Access::AccelStructRead),
            rhi::Barrier::Buf(mCoarseBlas, Access::None, Access::AccelStructRead),
            rhi::Barrier::Buf(mBlasAddresses, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mScratch, Access::None, Access::UAVCompute),
            rhi::Barrier::Buf(mTlasScratch, Access::None, Access::UAVCompute),
            rhi::Barrier::Buf(mTlasToken, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mBlasArgs, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mTlasDescs, Access::None, Access::SRVCompute),
            rhi::Barrier::Buf(mClasSizes, Access::None, Access::UAVCompute),
        };
        auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
        cmd->Begin();
        cmd->Barriers(barriers);
        cmd->End();
        rhi::CommandList* lists[] = {cmd.get()};
        mDevice.Submit(rhi::QueueType::Graphics, lists);
    }

    // A readback per frame in flight and then some: the feedback, the needed bits, the CLAS sizes.
    const u64 neededWords = (mGroups.size() + 31) / 32;
    const u64 readbackBytes = sizeof(gpu::ClusterFeedback) + neededWords * 4 + u64(mMaxSizingPerFrame) * 8;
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
    p.scan.Load(mDevice, dir, "ClusterScan.cs", "Clusters.Scan", sizeof(gpu::ClusterScanConstants));
    p.fill.Load(mDevice, dir, "ClusterFill.cs", "Clusters.Fill", sizeof(gpu::ClusterFillConstants));
    p.instances.Load(mDevice, dir, "ClusterInstances.cs", "Clusters.Instances", sizeof(gpu::ClusterInstanceConstants));
    p.drawList.Load(mDevice, dir, "ClusterDrawList.cs", "Clusters.DrawList", sizeof(gpu::ClusterDrawListConstants));
    for (const LazyComputePipeline* pipeline :
         {&p.clear, &p.update, &p.seed, &p.traverse, &p.scan, &p.fill, &p.instances, &p.drawList})
    {
        AIR_CHECK(pipeline->IsAvailable(),
                  "the clustered meshes' shaders are missing in {} (build the renderer's shaders)", dir.string());
    }
    p.loaded = true;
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
    return data;
}

void ClusterScene::SetSettings(const ClusterSettings& settings)
{
    // The pools are made once; the rest applies from the next frame.
    mSettings.lodPixels = settings.lodPixels;
    mSettings.offscreenLodScale = settings.offscreenLodScale;
    mSettings.shadowLodPixels = settings.shadowLodPixels;
    mSettings.streamBytesPerFrame = settings.streamBytesPerFrame;
    mSettings.readsPerFrame = settings.readsPerFrame;
    mSettings.validate = settings.validate;
}

bool ClusterScene::IsStreaming() const
{
    return !mReads.empty() || !mToUpload.empty() || !mToBuild.empty() || mStats.loading > 0 ||
           mRequestedLastFeedback > 0 || !mCoarseBuilt;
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
    s.refinedGroup = c.refined == gpu::kInvalidIndex ? gpu::kInvalidIndex : GlobalGroup(r.mesh, c.refined);
    s.group = group;
    if (r.state == GroupState::Resident || !r.clasSizes.empty())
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
        offset += r.clasSizes[i];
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
        a.geometryIndexAndFlags = (r.firstSlot + i) | rhi::kClusterGeometryOpaque;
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
    std::vector<u32>().swap(r.clasSizes);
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
    if (fits())
    {
        return true;
    }
    // Candidates: resident, not pinned, not needed in the last two frames of feedback, nothing depending.
    std::erase_if(mResident, [&](u32 g) { return mGroups[g].state != GroupState::Resident; });
    std::vector<u32> candidates;
    for (u32 g : mResident)
    {
        const GroupRuntime& r = mGroups[g];
        if (!r.pinned && r.residentChildren == 0 && r.lastNeeded + 2 < frame)
        {
            candidates.push_back(g);
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [&](u32 a, u32 b) { return mGroups[a].lastNeeded < mGroups[b].lastNeeded; });
    for (u32 g : candidates)
    {
        if (fits())
        {
            break;
        }
        if (mGroups[g].residentChildren == 0) // evicting a child may have freed its parent: still in order
        {
            Evict(g);
        }
    }
    return fits();
}

ClusterPoolSizes ClusterPoolBytes(const ClusterSettings& settings, u64 budgetBytes)
{
    ClusterPoolSizes sizes{settings.geometryBytes, settings.clasBytes};
    if (sizes.geometryBytes != 0 && sizes.clasBytes != 0)
    {
        return sizes;
    }
    // A 12 GB GPU's process budget of 11.7 GB gives 2.6 GB each: Zorah close up at 2576 x 1683 needed 2.68 times
    // the error set with 1.75 and 2 GiB (its geometry and CLAS take about as much since every level's normals).
    const u64 total =
        budgetBytes > 0 ? std::clamp<u64>(budgetBytes / 100 * 45, 2ull << 30, 6ull << 30) : (1792ull + 2048ull) << 20;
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
// that the level of detail does not swing (NextClusterLodScale).
void ClusterScene::UpdateLodScale(u64 neededGeometry, u64 neededClusters, float usedScale, u64 frame)
{
    // CLAS bytes per byte of geometry as the resident groups measured them (about 1.1 - 1.2 on the GPU).
    const double geometryUsed = double(mGeometryAllocator.Used());
    const double clasPerGeometry = geometryUsed > 0.0 ? double(mClasAllocator.Used()) / geometryUsed : 1.25;
    const double fill =
        std::max({double(neededGeometry) / double(std::max<u64>(mGeometryAllocator.Capacity(), 1)),
                  double(neededGeometry) * clasPerGeometry / double(std::max<u64>(mClasAllocator.Capacity(), 1)),
                  double(neededClusters) / double(std::max<u64>(mSlotAllocator.Capacity(), 1))});
    mStats.neededFill = float(fill);
    mLodScale = NextClusterLodScale(mLodScale, usedScale, fill, frame, mLodHoldUntil);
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
    UpdateLodScale(neededGeometry, neededClusters, r.lodScale, frame);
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
        gr.clasSizes.resize(group.clusterCount);
        for (u32 i = 0; i < group.clusterCount; ++i)
        {
            u64 size = sizes[gr.sizingIndex + i];
            if (size == 0 || size > EstimateClasBytes(gpu::kClusterMaxTriangles) * 4)
            {
                size = EstimateClasBytes(mesh.clusters[group.firstCluster + i].triangleCount); // the Null backend's
            }
            gr.clasSizes[i] = u32(AlignUp(size, rhi::kClasAlignment));
            total += gr.clasSizes[i];
        }
        gr.clasBytes = total;
        mToBuild.push_back(g);
    }
    if (r.validation.IsValid() && !r.clasMeshes.empty())
    {
        Validate(r);
    }
    r.frame = ~0ull;
    r.sizingGroups.clear();
}

void ClusterScene::Validate(const Readback& r)
{
    const u8* bytes = static_cast<const u8*>(mDevice.GetMappedPointer(r.validation));
    const u32 instanceCount = u32(mInstances.size());
    const u8* args = bytes;
    const u32* counts = reinterpret_cast<const u32*>(bytes + u64(instanceCount) * 16);
    const u64* addresses = reinterpret_cast<const u64*>(bytes + u64(instanceCount) * 20);
    // The ranges come in any order: the array starts at the lowest.
    u64 base = ~0ull;
    for (u32 i = 0; i < instanceCount; ++i)
    {
        u32 count = 0;
        u64 address = 0;
        std::memcpy(&count, args + u64(i) * 16, 4);
        std::memcpy(&address, args + u64(i) * 16 + 8, 8);
        base = count > 0 ? std::min(base, address) : base;
    }
    u32 errors = 0;
    auto report = [&](const std::string& problem)
    {
        if (errors++ < 8)
        {
            AIR_LOG(Error, "Clusters", "validation: {}", problem);
        }
    };
    // The picks: each (instance, slot) a slot of a resident group of the instance's mesh?
    {
        const u32* picks =
            reinterpret_cast<const u32*>(bytes + u64(instanceCount) * 20 + u64(mSettings.maxSelected) * 8);
        u32 selectedCount = 0;
        std::memcpy(&selectedCount, bytes + u64(instanceCount) * 20 + u64(mSettings.maxSelected) * 16, 4);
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
        for (u32 p = 0; p < std::min(selectedCount, mSettings.maxSelected); ++p)
        {
            const u32 instance = picks[p * 2];
            const u32 slot = picks[p * 2 + 1];
            if (instance >= instanceCount || slot >= slotMesh.size() || slotMesh[slot] != mInstances[instance].mesh)
            {
                if (wrong++ < 4)
                {
                    report(std::format("pick {}: instance {} (mesh {}) slot {} (mesh {})", p, instance,
                                       instance < instanceCount ? mInstances[instance].mesh : ~0u, slot,
                                       slot < slotMesh.size() ? slotMesh[slot] : ~0u));
                }
            }
        }
        if (wrong > 0)
        {
            AIR_LOG(Error, "Clusters", "validation: {} of {} picks of the wrong mesh", wrong, selectedCount);
        }
        // After the fill, each instance's cursor is past its range: its first entry + its count.
        const u32* cursors =
            reinterpret_cast<const u32*>(bytes + u64(instanceCount) * 20 + u64(mSettings.maxSelected) * 16 + 16);
        for (u32 i = 0; i < instanceCount; ++i)
        {
            u32 count = 0;
            u64 address = 0;
            std::memcpy(&count, args + u64(i) * 16, 4);
            std::memcpy(&address, args + u64(i) * 16 + 8, 8);
            if (count > 0 && cursors[i] != (address - base) / 8 + count)
            {
                report(std::format("instance {}: cursor {} after the fill, its range {} + {}", i, cursors[i],
                                   (address - base) / 8, count));
            }
        }
    }
    std::vector<u64> seen;
    for (u32 i = 0; i < instanceCount; ++i)
    {
        u32 count = 0;
        u64 address = 0;
        std::memcpy(&count, args + u64(i) * 16, 4);
        std::memcpy(&address, args + u64(i) * 16 + 8, 8);
        if (count != std::min(counts[i], mSettings.maxSelected))
        {
            report(
                std::format("instance {}: its BLAS takes {} clusters, the traversal picked {}", i, count, counts[i]));
        }
        const u64 first = (address - base) / 8;
        if (count == 0)
        {
            continue;
        }
        if (address < base || first + count > mSettings.maxSelected)
        {
            report(std::format("instance {}: its clusters at {} are out of the array", i, first));
            continue;
        }
        seen.clear();
        for (u32 c = 0; c < count; ++c)
        {
            const u64 clas = addresses[first + c];
            const auto it = std::lower_bound(r.clasMeshes.begin(), r.clasMeshes.end(), std::make_pair(clas, 0u));
            if (it == r.clasMeshes.end() || it->first != clas)
            {
                report(std::format("instance {} (mesh {}): cluster {} at 0x{:x} is no resident CLAS", i,
                                   mInstances[i].mesh, c, clas));
            }
            else if (it->second != mInstances[i].mesh)
            {
                report(std::format("instance {} (mesh {}): cluster {} is mesh {}'s", i, mInstances[i].mesh, c,
                                   it->second));
            }
            seen.push_back(clas);
        }
        std::sort(seen.begin(), seen.end());
        if (std::adjacent_find(seen.begin(), seen.end()) != seen.end())
        {
            report(std::format("instance {}: a cluster twice in its BLAS", i));
        }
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
            if (r.state == GroupState::Reading)
            {
                r.geometry = std::move(batch.bytes[i]);
                r.state = GroupState::Read;
                mToUpload.push_back(batch.groups[i]);
            }
        }
        it = mReads.erase(it);
    }
}

void ClusterScene::StartLoad(u32 group)
{
    mGroups[group].state = GroupState::Reading;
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
    std::vector<u32> wanted;
    if (!mCoarseRequested)
    {
        wanted = mPinned;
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
        }
        std::vector<std::vector<u8>>* out = &batch->bytes;
        batch->task = TaskSystem::Current().Launch(
            "Clusters.Read",
            [geometry = mGeometry, sources = std::move(sources), out]
            {
                for (size_t i = 0; i < sources.size(); ++i)
                {
                    const std::span<const u8> bytes = geometry->GroupGeometry(*sources[i]);
                    (*out)[i].assign(bytes.begin(), bytes.end());
                }
            },
            {}, TaskPriority::Normal);
        mReads.push_back(std::move(batch));
    }
}

void ClusterScene::UpdateStats()
{
    mStats.groups = u32(mGroups.size());
    mStats.geometryBytesUsed = mGeometryAllocator.Used();
    mStats.clasBytesUsed = mClasAllocator.Used();
    mStats.residentClusters = u32(mSlotAllocator.Used());
    mStats.coarseReady = mCoarseBuilt;
    mStats.requested = mRequestedLastFeedback;
    mStats.lodScale = mLodScale;
}

// --- The frame -------------------------------------------------------------------------------------------

void ClusterScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    AIR_PROFILE_SCOPE("Clusters.AddFramePasses");
    LoadPipelines(shaderRoot);
    // Resolved here, on the frame thread: the passes record on workers.
    const rhi::PipelineHandle clearPipeline = mPipelines.clear.Get(mDevice);
    const rhi::PipelineHandle updatePipeline = mPipelines.update.Get(mDevice);
    const rhi::PipelineHandle seedPipeline = mPipelines.seed.Get(mDevice);
    const rhi::PipelineHandle traversePipeline = mPipelines.traverse.Get(mDevice);
    const rhi::PipelineHandle scanPipeline = mPipelines.scan.Get(mDevice);
    const rhi::PipelineHandle fillPipeline = mPipelines.fill.Get(mDevice);
    const rhi::PipelineHandle instancesPipeline = mPipelines.instances.Get(mDevice);
    const rhi::PipelineHandle drawListPipeline = mPipelines.drawList.Get(mDevice);
    rdg::RenderGraph& graph = context.graph;
    const u64 frame = ++mFrame;
    mStats.loadedThisFrame = 0;
    mStats.evictedThisFrame = 0;
    mStats.uploadedBytesThisFrame = 0;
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
        if (mCameraSeen && (hlsl::length(position - mLastCameraPosition) > 1e-4f ||
                            hlsl::dot(forward, mLastCameraForward) < 0.999999f))
        {
            mLodHoldUntil = std::max(mLodHoldUntil, frame + kStillFrames);
        }
        mLastCameraPosition = position;
        mLastCameraForward = forward;
        mCameraSeen = true;
    }

    ReadFeedback(frame);
    CompleteReads();

    // Groups whose sizes arrived: their CLAS go where the CPU puts them, then they are resident.
    struct Build
    {
        u32 group;
        std::vector<u64> addresses;
    };
    std::vector<Build> builds;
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
    std::vector<u32> waiting;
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
        if (!MakeRoom(0, r.clasBytes, 0, frame) ||
            (r.clasOffset = mClasAllocator.Allocate(r.clasBytes, rhi::kClasAlignment)) == kNoOffset)
        {
            ReleaseLoad(g); // no room: it streams in again when needed
            continue;
        }
        // Each cluster's CLAS at its 128-aligned share, in order: as the sizes were summed.
        Build b{g, {}};
        for (u32 i = 0; i < group.clusterCount; ++i)
        {
            b.addresses.push_back(ClasAddress(g, i));
        }
        builds.push_back(std::move(b));
        r.builtFrame = u32(frame);
        buildClusters += group.clusterCount;
    }
    mToBuild = std::move(waiting);

    // New loads, and uploads of what was read, within the frame's budget.
    PlanLoads(frame);
    struct Upload
    {
        u64 destination;
        rdg::UploadAllocator::Allocation memory;
    };
    std::vector<Upload> uploads;
    std::vector<u32> sizing;
    u32 sizingClusters = 0;
    const u64 poolBase = mDevice.GetGpuAddress(mGeometryPool);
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

    // The resident groups' table entries: their slots (with their CLAS) and the groups.
    for (const Build& b : builds)
    {
        GroupRuntime& r = mGroups[b.group];
        for (u32 i = 0; i < b.addresses.size(); ++i)
        {
            QueueSlotRecord(r.firstSlot + i, MakeSlot(b.group, i));
        }
        r.state = GroupState::Resident;
        QueueGroupRecord(b.group);
        mResident.push_back(b.group);
        ++mStats.loadedThisFrame;
    }

    // The coarse BLAS, once every coarsest group is resident.
    const bool buildCoarse = !mCoarseBuilt && std::all_of(mPinned.begin(), mPinned.end(), [&](u32 g)
                                                          { return mGroups[g].state == GroupState::Resident; });

    // --- Passes ---
    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    const rdg::BufferRef groupTable = import(mGroupTable, Access::SRVCompute);
    const rdg::BufferRef slotTable = import(mSlotTable, Access::SRVCompute);
    const rdg::BufferRef pool = import(mGeometryPool, Access::SRVCompute);
    const rdg::BufferRef clasPool = import(mClasPool, Access::AccelStructRead);
    const rdg::BufferRef scratch = import(mScratch, Access::UAVCompute);
    const rdg::BufferRef nodeTable = import(mNodeTable, Access::SRVCompute);
    const rdg::BufferRef meshTable = import(mMeshTable, Access::SRVCompute);
    const rdg::BufferRef rootTable = import(mRootTable, Access::SRVCompute);
    const rdg::BufferRef instanceTable = import(mInstanceTable, Access::SRVCompute);
    const rdg::BufferRef blas = import(mBlas, Access::AccelStructRead);
    const rdg::BufferRef blasAddresses = import(mBlasAddresses, Access::SRVCompute);
    const rdg::BufferRef coarseBlas = import(mCoarseBlas, Access::AccelStructRead);
    const rdg::BufferRef coarseAddresses = import(mCoarseAddresses, Access::SRVCompute);
    const rdg::BufferRef regularDescs = import(mRegularDescs, Access::SRVCompute);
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
            },
            [c, groupTable, slotTable, updatePipeline](rdg::PassContext& ctx)
            {
                gpu::ClusterUpdateConstants k = c;
                k.groups = ctx.UAV(groupTable);
                k.slots = ctx.UAV(slotTable);
                ctx.cmd.SetPipeline(updatePipeline);
                ctx.cmd.PushConstants(&k, sizeof(k));
                ctx.cmd.Dispatch((k.count + 63) / 64, 1, 1);
            });
    }
    // CLAS: the new groups' sizes, the sized groups' builds.
    rdg::BufferRef sizes;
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
                     .maxGeometryIndex = u32(mSlotAllocator.Capacity()) - 1};
        op.args = {args.buffer, args.offset, rhi::kClusterBuildArgsBytes};
        graph.AddPass(
            "Clusters.ClasSizes", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(pool, Access::SRVCompute);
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
        for (const Build& b : builds)
        {
            WriteClasArgs(b.group, out + u64(at) * rhi::kClusterBuildArgsBytes, poolBase);
            std::memcpy(dst + at, b.addresses.data(), b.addresses.size() * 8);
            at += u32(b.addresses.size());
        }
        rhi::ClusterOperation op;
        op.limits = {.type = rhi::ClusterOpType::BuildClas,
                     .mode = rhi::ClusterOpMode::ExplicitDestinations,
                     .maxArgs = buildClusters,
                     .maxTrianglesPerCluster = gpu::kClusterMaxTriangles,
                     .maxVerticesPerCluster = gpu::kClusterMaxVertices,
                     .maxTotalTriangles = buildClusters * gpu::kClusterMaxTriangles,
                     .maxTotalVertices = buildClusters * gpu::kClusterMaxVertices,
                     .maxGeometryIndex = u32(mSlotAllocator.Capacity()) - 1};
        op.args = {args.buffer, args.offset, rhi::kClusterBuildArgsBytes};
        op.addresses = {addresses.buffer, addresses.offset, 8};
        graph.AddPass(
            "Clusters.BuildClas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(pool, Access::SRVCompute);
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
                     .maxClasPerBlas = coarseMax};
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
        ClusterErrorAngles(mSettings, mLodScale, context.camera.verticalFov,
                           context.renderHeight > 0 ? context.renderHeight : context.height, context.height);
    view.errorScale = 1.0f / lodAngles.view;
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
    const rdg::BufferRef descs = import(mTlasDescs, Access::SRVCompute);

    graph.AddPass(
        "Clusters.Clear", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Write(counts, Access::UAVCompute);
            b.Write(needed, Access::UAVCompute);
        },
        [counts, needed, instanceCount, neededWords, clearPipeline](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(clearPipeline);
            const gpu::ClusterClearConstants a{.buffer = ctx.UAV(counts), .words = std::max(instanceCount, 1u)};
            ctx.cmd.PushConstants(&a, sizeof(a));
            ctx.cmd.Dispatch((a.words + 255) / 256, 1, 1);
            const gpu::ClusterClearConstants n{.buffer = ctx.UAV(needed), .words = neededWords};
            ctx.cmd.PushConstants(&n, sizeof(n));
            ctx.cmd.Dispatch((n.words + 255) / 256, 1, 1);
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
                    ctx.cmd.SetPipeline(traversePipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.DispatchIndirect(ctx.Get(cut.args), argsOffset);
                });
        }
    };
    addCut({view, state, args, queueA, queueB, selected, counts, needed, traversedFlags}, false);
    const u32 maxSelected = mSettings.maxSelected;
    graph.AddPass(
        "Clusters.Scan", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(counts, Access::SRVCompute);
            b.Write(cursors, Access::UAVCompute);
            b.Write(blasArgs, Access::UAVCompute);
            b.Write(state, Access::UAVCompute);
            // Only its address (the arguments point into it); written by the fill.
            b.Read(clasAddresses, Access::SRVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            const u64 base = ctx.device.GetGpuAddress(ctx.Get(clasAddresses));
            gpu::ClusterScanConstants c{};
            c.instanceCount = instanceCount;
            c.counts = ctx.SRV(counts);
            c.cursors = ctx.UAV(cursors);
            c.blasArgs = ctx.UAV(blasArgs);
            c.clasArrayLow = u32(base);
            c.clasArrayHigh = u32(base >> 32);
            c.state = ctx.UAV(state);
            c.maxSelected = maxSelected;
            c.allocator = iterations + 2; // the selection's dispatch's free `count`
            ctx.cmd.SetPipeline(scanPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((std::max(instanceCount, 1u) + 63) / 64, 1, 1);
        });
    rdg::BufferRef validationRef;
    if (mSettings.validate)
    {
        const u64 bytes = u64(std::max(instanceCount, 1u)) * 24 + u64(mSettings.maxSelected) * 16 + 16;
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
        context.blackboard.SetBuffer(slots::kClusterGroups, groupTable);
        context.blackboard.SetBuffer(slots::kClusterSlots, slotTable);
        context.blackboard.SetBuffer(slots::kClusterGeometry, pool);
    }
    rhi::ClusterOperation blasOp;
    blasOp.limits = {.type = rhi::ClusterOpType::BuildBlasFromClas,
                     .mode = rhi::ClusterOpMode::ImplicitDestinations,
                     .maxArgs = std::max(instanceCount, 1u),
                     .maxTotalClas = mSettings.maxSelected,
                     .maxClasPerBlas = mSettings.maxSelected};
    graph.AddPass(
        "Clusters.BuildBlas", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(blasArgs, Access::SRVCompute);
            b.Read(clasAddresses, Access::SRVCompute);
            b.Read(clasPool, Access::AccelStructRead);
            b.Write(blas, Access::AccelStructWrite);
            b.Write(blasAddresses, Access::UAVCompute);
            b.Write(scratch, Access::UAVCompute);
        },
        [blasOp, blasArgs, blas, blasAddresses, scratch](rdg::PassContext& ctx)
        {
            rhi::ClusterOperation o = blasOp;
            o.args = {ctx.Get(blasArgs), 0, rhi::kBlasFromClasArgsBytes};
            o.result = {ctx.Get(blas)};
            o.addresses = {ctx.Get(blasAddresses), 0, 8};
            o.scratch = {ctx.Get(scratch)};
            ctx.cmd.ExecuteClusterOperations({&o, 1});
        });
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
        const rdg::BufferRef validation = validationRef;
        graph.AddPass(
            "Clusters.ValidationReadback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(blasArgs, Access::CopySrc);
                b.Read(counts, Access::CopySrc);
                b.Read(clasAddresses, Access::CopySrc);
                b.Read(selected, Access::CopySrc);
                b.Read(state, Access::CopySrc);
                b.Read(cursors, Access::CopySrc);
                b.Write(validation, Access::CopyDst);
            },
            [=](rdg::PassContext& ctx)
            {
                const rhi::BufferHandle out = ctx.Get(validation);
                const u64 n = std::max(instanceCount, 1u);
                ctx.cmd.CopyBuffer(out, 0, ctx.Get(blasArgs), 0, n * 16);
                ctx.cmd.CopyBuffer(out, n * 16, ctx.Get(counts), 0, n * 4);
                ctx.cmd.CopyBuffer(out, n * 20, ctx.Get(clasAddresses), 0, u64(maxSelected) * 8);
                ctx.cmd.CopyBuffer(out, n * 20 + u64(maxSelected) * 8, ctx.Get(selected), 0, u64(maxSelected) * 8);
                ctx.cmd.CopyBuffer(out, n * 20 + u64(maxSelected) * 16, ctx.Get(state), 0, 16);
                ctx.cmd.CopyBuffer(out, n * 20 + u64(maxSelected) * 16 + 16, ctx.Get(cursors), 0, n * 4);
            });
    }
    else
    {
        readback.clasMeshes.clear();
    }
    const u32 regularCount = mRegularCount;
    graph.AddPass(
        "Clusters.Instances", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(instanceTable, Access::SRVCompute);
            b.Read(counts, Access::SRVCompute);
            b.Read(traversedFlags, Access::SRVCompute);
            b.Read(blasAddresses, Access::SRVCompute);
            b.Read(coarseAddresses, Access::SRVCompute);
            b.Read(regularDescs, Access::SRVCompute);
            b.Write(descs, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::ClusterInstanceConstants c{};
            c.instances = ctx.SRV(instanceTable);
            c.counts = ctx.SRV(counts);
            c.traversedFlags = ctx.SRV(traversedFlags);
            c.blasAddresses = ctx.SRV(blasAddresses);
            c.coarseAddresses = ctx.SRV(coarseAddresses);
            c.descs = ctx.UAV(descs);
            c.regularDescs = ctx.SRV(regularDescs);
            c.regularCount = regularCount;
            c.clusterCount = instanceCount;
            ctx.cmd.SetPipeline(instancesPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((std::max(tlasCount, 1u) + 63) / 64, 1, 1);
        });
    const rhi::AccelStructHandle tlas = mTlas;
    const rdg::BufferRef tlasToken = graph.ImportBuffer(mTlasToken, Access::SRVCompute, Access::SRVCompute);
    graph.AddPass(
        "Clusters.BuildTlas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(descs, Access::SRVCompute);
            b.Read(blas, Access::AccelStructRead);
            b.Read(coarseBlas, Access::AccelStructRead);
            b.Write(tlasScratch, Access::UAVCompute);
            b.Write(tlasToken, Access::UAVCompute); // what the compute queue's tracers wait for
        },
        [tlas, descs, tlasScratch, tlasCount](rdg::PassContext& ctx)
        { ctx.cmd.BuildTlasFromBuffer(tlas, ctx.Get(descs), 0, tlasCount, ctx.Get(tlasScratch)); });
    context.blackboard.SetBuffer(slots::kSceneTlasBuilt, tlasToken);

    // What this frame needed and measured, read back a few frames later.
    const u64 neededOffset = sizeof(gpu::ClusterFeedback);
    const u64 sizesOffset = neededOffset + u64(neededWords) * 4;
    const u32 sizeCount = sizing.empty() ? 0 : sizingClusters;
    graph.AddPass(
        "Clusters.Feedback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(state, Access::CopySrc);
            b.Read(needed, Access::CopySrc);
            if (sizes.IsValid())
            {
                b.Read(sizes, Access::CopySrc);
            }
            b.Write(readbackRef, Access::CopyDst);
        },
        [state, needed, sizes, readbackRef, neededOffset, sizesOffset, neededWords, sizeCount](rdg::PassContext& ctx)
        {
            const rhi::BufferHandle rb = ctx.Get(readbackRef);
            ctx.cmd.CopyBuffer(rb, 0, ctx.Get(state), 0, sizeof(gpu::ClusterFeedback));
            ctx.cmd.CopyBuffer(rb, neededOffset, ctx.Get(needed), 0, u64(neededWords) * 4);
            if (sizeCount > 0)
            {
                ctx.cmd.CopyBuffer(rb, sizesOffset, ctx.Get(sizes), 0, u64(sizeCount) * 8);
            }
        });
    readback.frame = frame;
    readback.lodScale = mLodScale;
    if (sizing.empty())
    {
        readback.sizingGroups.clear();
        readback.sizeCount = 0;
    }

    mStats.reading = 0;
    for (const std::unique_ptr<ReadBatch>& b : mReads)
    {
        mStats.reading += u32(b->groups.size());
    }
    mStats.uploading = u32(mToUpload.size());
    mStats.sizing = 0;
    for (const Readback& r : mReadbacks)
    {
        mStats.sizing += r.frame != ~0ull ? u32(r.sizingGroups.size()) : 0u;
    }
    mStats.building = u32(mToBuild.size());
    mStats.loading = mStats.reading + mStats.uploading + mStats.sizing + mStats.building;
    mStats.residentGroups = u32(std::count_if(mResident.begin(), mResident.end(),
                                              [&](u32 g) { return mGroups[g].state == GroupState::Resident; }));
    u64 triangles = 0;
    for (u32 g : mResident)
    {
        if (mGroups[g].state == GroupState::Resident)
        {
            triangles += Group(g).triangleCount;
        }
    }
    mStats.residentTriangles = triangles;
    UpdateStats();
    if (mVersion && (mStats.loadedThisFrame > 0 || mStats.evictedThisFrame > 0))
    {
        ++*mVersion; // GpuScene::geometryVersion: accumulated images start again
    }
}

} // namespace air::renderer
