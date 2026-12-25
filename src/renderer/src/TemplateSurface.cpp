#include "TemplateSurface.h"

#include "ClusterScene.h"
#include "OceanScene.h"

#include "air/core/Log.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/UploadQueue.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>

namespace air::renderer
{

using rhi::Access;
using rhi::BufferUsage;
using rhi::MemoryLocation;

namespace
{

constexpr u64 kEmptyKey = ~u64(0);
// Frames a slot rests while the pool has room: longer than ReSTIR GI's samples outlive their frame but for a few in a
// million (each frame keeps its history's sample with some 4 in 5 at most).
constexpr u64 kSlotRestFrames = 64;

u64 HashKey(u64 key)
{
    key ^= key >> 31;
    key *= 0x7fb5d329728ea185ull;
    key ^= key >> 27;
    return key;
}

} // namespace

TemplateSurface::TemplateSurface(rhi::Device& device, const std::string& debugName, const std::string& passPrefix,
                                 u32 maxNodes, bool fastTrace)
    : mDevice(device), mMaxNodes(maxNodes), mFastTrace(fastTrace), mTemplatesPass(passPrefix + ".Templates"),
      mClasPass(passPrefix + ".Clas"), mBlasPass(passPrefix + ".Blas")
{
    // A slot is its CLAS's geometry index (24 bits) and the upper bits of a hit's primitive (ClusterHitPrimitive).
    AIR_CHECK(maxNodes >= 64 && maxNodes <= (1u << 20), "{}: {} slots", debugName, maxNodes);
    mSlotNode.resize(maxNodes);
    mSlotWord.assign(maxNodes, 0);
    mSlotBounds.assign(maxNodes, {});
    mSlotFrame.assign(maxNodes, 0);
    mFreeSlots.resize(maxNodes);
    for (u32 i = 0; i < maxNodes; ++i)
    {
        mFreeSlots[i] = maxNodes - 1 - i; // the lowest first
    }
    mResting.resize(maxNodes);
    mKeys.assign(std::bit_ceil(size_t(maxNodes) * 2), kEmptyKey);
    mKeySlots.assign(mKeys.size(), kNone);

    // The templates' triangles: three uint8 vertex indices each, kTerrainTemplateBytes apart.
    mTemplateBytes.assign(size_t(gpu::kTerrainTemplates) * gpu::kTerrainTemplateBytes, 0);
    for (u32 k = 0; k < gpu::kTerrainTemplates; ++k)
    {
        const std::vector<u8> triangles = TerrainTemplateTriangles(k);
        AIR_CHECK(triangles.size() <= gpu::kTerrainTemplateBytes, "template {}: {} indices", k, triangles.size());
        std::memcpy(mTemplateBytes.data() + size_t(k) * gpu::kTerrainTemplateBytes, triangles.data(), triangles.size());
        bool used[gpu::kTerrainNodeVertices] = {};
        for (u8 index : triangles)
        {
            mTemplateVertices[k] += used[index] ? 0u : 1u;
            used[index] = true;
        }
        mTemplateTriangles[k] = u32(triangles.size() / 3);
    }

    // The cluster operations' worst cases: the templates (their instances' geometry indices reach the last slot), every
    // slot's CLAS instantiated in one frame, one BLAS over every slot.
    const rhi::ClusterOpLimits templateLimits{.type = rhi::ClusterOpType::BuildClusterTemplates,
                                              .mode = rhi::ClusterOpMode::ExplicitDestinations,
                                              .maxArgs = gpu::kTerrainTemplates,
                                              .maxTrianglesPerCluster = 128,
                                              .maxVerticesPerCluster = gpu::kTerrainNodeVertices,
                                              .maxTotalTriangles = gpu::kTerrainTemplates * 128,
                                              .maxTotalVertices = gpu::kTerrainTemplates * gpu::kTerrainNodeVertices,
                                              .maxGeometryIndex = maxNodes - 1};
    rhi::ClusterOpLimits clasLimits = templateLimits;
    clasLimits.type = rhi::ClusterOpType::InstantiateClusterTemplates;
    clasLimits.maxArgs = maxNodes;
    clasLimits.maxTotalTriangles = maxNodes * 128;
    clasLimits.maxTotalVertices = maxNodes * gpu::kTerrainNodeVertices;
    const rhi::ClusterOpLimits blasLimits{.type = rhi::ClusterOpType::BuildBlasFromClas,
                                          .mode = rhi::ClusterOpMode::ExplicitDestinations,
                                          .maxArgs = 1,
                                          .maxTotalClas = maxNodes,
                                          .maxClasPerBlas = maxNodes,
                                          .fastTrace = fastTrace};
    const rhi::ClusterOpSizes templateSizes = mDevice.GetClusterOperationSizes(templateLimits);
    const rhi::ClusterOpSizes clasSizes = mDevice.GetClusterOperationSizes(clasLimits);
    const rhi::ClusterOpSizes blasSizes = mDevice.GetClusterOperationSizes(blasLimits);
    mTemplateStride = AlignUp(std::max<u64>(templateSizes.resultBytes, 1), rhi::kClusterTemplateAlignment);
    mClasStride = AlignUp(std::max<u64>(clasSizes.resultBytes, 1), rhi::kClasAlignment);
    mBlasBytes = AlignUp(std::max<u64>(blasSizes.resultBytes, 1), rhi::kClusterBlasAlignment);
    const u64 scratchBytes =
        std::max({templateSizes.scratchBytes, clasSizes.scratchBytes, blasSizes.scratchBytes, u64(256)});

    auto create = [&](u64 size, u32 stride, BufferUsage usage, MemoryLocation memory, const char* what)
    {
        const rhi::BufferHandle b = mDevice.CreateBuffer({.size = std::max<u64>(size, 16),
                                                          .stride = stride,
                                                          .usage = usage,
                                                          .memory = memory,
                                                          .debugName = std::format("{}.{}", debugName, what)});
        AIR_CHECK(b.IsValid(), "out of video memory for {}'s {} ({} MiB)", debugName, what, size >> 20);
        return b;
    };
    const MemoryLocation local = MemoryLocation::DeviceLocal;
    // The info buffer: the header, the templates, a word per slot, then (aligned) a sphere per slot.
    mBoundsOffset = u32(AlignUp(gpu::kTerrainSlotOffset + u64(maxNodes) * 4, 16));
    mInfo = create(mBoundsOffset + u64(maxNodes) * 16, 0, BufferUsage::ShaderResource | BufferUsage::CopyDst, local,
                   "Info");
    // The cut for raster views: (instance, slot) pairs and their count.
    mDrawList = create(u64(maxNodes) * 8, 8, BufferUsage::ShaderResource | BufferUsage::CopyDst, local, "DrawList");
    mDrawCount = create(16, 4, BufferUsage::ShaderResource | BufferUsage::CopyDst, local, "DrawCount");
    mVertexPool =
        create(u64(maxNodes) * kVertexBytes, 0,
               BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::AccelStructBuildInput, local,
               "Vertices");
    mTemplateIndices =
        create(mTemplateBytes.size(), 0, BufferUsage::ShaderResource, MemoryLocation::Upload, "TemplateIndices");
    std::memcpy(mDevice.GetMappedPointer(mTemplateIndices), mTemplateBytes.data(), mTemplateBytes.size());
    mTemplates =
        create(gpu::kTerrainTemplates * mTemplateStride, 0, BufferUsage::AccelStructStorage, local, "Templates");
    mClasPool = create(u64(maxNodes) * mClasStride, 0, BufferUsage::AccelStructStorage, local, "Clas");
    mBlas = create(mBlasBytes, 0, BufferUsage::AccelStructStorage, local, "Blas");
    mScratch = create(scratchBytes, 0, BufferUsage::UnorderedAccess, local, "Scratch");
    // Their states between frames, in which the passes import them.
    const std::array barriers = {rhi::Barrier::Buf(mInfo, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mVertexPool, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mTemplates, Access::None, Access::AccelStructRead),
                                 rhi::Barrier::Buf(mClasPool, Access::None, Access::AccelStructRead),
                                 rhi::Barrier::Buf(mBlas, Access::None, Access::AccelStructRead),
                                 rhi::Barrier::Buf(mScratch, Access::None, Access::UAVCompute),
                                 rhi::Barrier::Buf(mDrawList, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mDrawCount, Access::None, Access::SRVCompute)};
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
}

TemplateSurface::~TemplateSurface()
{
    for (rhi::BufferHandle b :
         {mInfo, mVertexPool, mTemplateIndices, mTemplates, mClasPool, mBlas, mScratch, mDrawList, mDrawCount})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
}

// --- Slots -------------------------------------------------------------------------------------------------

size_t TemplateSurface::Find(u64 key) const
{
    const size_t mask = mKeys.size() - 1;
    size_t i = HashKey(key) & mask;
    while (mKeys[i] != key && mKeys[i] != kEmptyKey)
    {
        i = (i + 1) & mask;
    }
    return i;
}

void TemplateSurface::Erase(u64 key)
{
    size_t i = Find(key);
    if (mKeys[i] != key)
    {
        return;
    }
    // Backward shift: the entries after it that may move closer to their place do.
    const size_t mask = mKeys.size() - 1;
    for (size_t j = (i + 1) & mask; mKeys[j] != kEmptyKey; j = (j + 1) & mask)
    {
        const size_t home = HashKey(mKeys[j]) & mask;
        const bool stays = i <= j ? (i < home && home <= j) : (i < home || home <= j);
        if (!stays)
        {
            mKeys[i] = mKeys[j];
            mKeySlots[i] = mKeySlots[j];
            i = j;
        }
    }
    mKeys[i] = kEmptyKey;
    mKeySlots[i] = kNone;
}

u32 TemplateSurface::SlotOf(const QuadtreeNode& node) const
{
    const size_t i = Find(node.Key());
    return mKeys[i] == kEmptyKey ? kNone : mKeySlots[i];
}

void TemplateSurface::BeginFrame(u64 frame)
{
    mInstantiate.clear();
    mClasDestinations.clear();
    while (mRestingCount > 0 && mResting[mRestingHead].frame + kSlotRestFrames <= frame)
    {
        mFreeSlots.push_back(mResting[mRestingHead].slot);
        mRestingHead = (mRestingHead + 1) % u32(mResting.size());
        --mRestingCount;
    }
}

bool TemplateSurface::Keep(const QuadtreeNode& node, u64 frame)
{
    return KeepSlot(node, frame) != kNone;
}

u32 TemplateSurface::KeepSlot(const QuadtreeNode& node, u64 frame)
{
    const u32 slot = SlotOf(node);
    if (slot == kNone || gpu::TerrainSlotMask(mSlotWord[slot]) != node.mask)
    {
        return kNone;
    }
    mSlotFrame[slot] = frame;
    return slot;
}

u32 TemplateSurface::Leave(u64 frame)
{
    u32 left = 0;
    for (u32 slot : mCutSlots)
    {
        if (mSlotFrame[slot] != frame)
        {
            Erase(mSlotNode[slot].Key());
            mResting[(mRestingHead + mRestingCount) % u32(mResting.size())] = {slot, frame};
            ++mRestingCount;
            ++left;
        }
    }
    mCutSlots.clear();
    return left;
}

u32 TemplateSurface::Enter(const QuadtreeNode& node, u32 word, hlsl::float4 sphere, u64 frame)
{
    u32 slot = kNone;
    if (!mFreeSlots.empty())
    {
        slot = mFreeSlots.back();
        mFreeSlots.pop_back();
    }
    else
    {
        // The one resting longest: one freed in this frame only when the pool cannot hold both the cut and the nodes
        // leaving it (rather than never changing the cut again).
        AIR_CHECK(mRestingCount > 0, "no slot for a node entering the cut ({} slots)", mMaxNodes);
        slot = mResting[mRestingHead].slot;
        mRestingHead = (mRestingHead + 1) % u32(mResting.size());
        --mRestingCount;
    }
    const size_t at = Find(node.Key());
    mKeys[at] = node.Key();
    mKeySlots[at] = slot;
    mSlotNode[slot] = node;
    mSlotWord[slot] = word;
    mSlotBounds[slot] = sphere;
    mSlotFrame[slot] = frame;
    mSlotHigh = std::max(mSlotHigh, slot + 1);
    mSlotsDirty = true;
    return slot;
}

void TemplateSurface::Forget(u64 frame)
{
    for (u32 slot : mCutSlots)
    {
        mResting[(mRestingHead + mRestingCount) % u32(mResting.size())] = {slot, frame};
        ++mRestingCount;
    }
    mCutSlots.clear();
    std::fill(mKeys.begin(), mKeys.end(), kEmptyKey);
    std::fill(mKeySlots.begin(), mKeySlots.end(), kNone);
}

void TemplateSurface::Instantiate(u32 slot)
{
    const u32 mask = gpu::TerrainSlotMask(mSlotWord[slot]);
    mInstantiate.push_back({.geometryIndexOffset = i32(slot),
                            .clusterIdOffset = slot,
                            .clusterTemplate = mDevice.GetGpuAddress(mTemplates) + mask * mTemplateStride,
                            .vertexBuffer = mDevice.GetGpuAddress(mVertexPool) + u64(slot) * kVertexBytes,
                            .vertexStride = sizeof(gpu::TerrainVertex)});
    mClasDestinations.push_back(mDevice.GetGpuAddress(mClasPool) + u64(slot) * mClasStride);
}

// --- Passes ------------------------------------------------------------------------------------------------

TemplateSurface::Refs TemplateSurface::Import(rdg::RenderGraph& graph) const
{
    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    Refs refs;
    refs.info = import(mInfo, Access::SRVCompute);
    refs.vertices = import(mVertexPool, Access::SRVCompute);
    refs.templates = import(mTemplates, Access::AccelStructRead);
    refs.clas = import(mClasPool, Access::AccelStructRead);
    refs.blas = import(mBlas, Access::AccelStructRead);
    refs.scratch = import(mScratch, Access::UAVCompute);
    refs.drawList = import(mDrawList, Access::SRVCompute);
    refs.drawCount = import(mDrawCount, Access::SRVCompute);
    return refs;
}

bool TemplateSurface::AddUploads(rdg::RenderGraph& graph, const Refs& refs, std::span<const u8> header, bool cutChanged,
                                 u32 instance)
{
    bool written = false;
    if (!header.empty())
    {
        graph.UploadToBuffer(refs.info, 0, header.data(), header.size());
        written = true;
    }
    if (!mTemplatesBuilt)
    {
        // The templates, once: their triangles for the shaders (the info buffer) and for their build.
        graph.UploadToBuffer(refs.info, gpu::kTerrainTemplateOffset, mTemplateBytes.data(), mTemplateBytes.size());
        const rdg::UploadAllocator::Allocation args =
            graph.AllocateUpload(u64(gpu::kTerrainTemplates) * (rhi::kClusterTemplateArgsBytes + 8), 16);
        const u64 indices = mDevice.GetGpuAddress(mTemplateIndices);
        const u64 destination = mDevice.GetGpuAddress(mTemplates);
        for (u32 k = 0; k < gpu::kTerrainTemplates; ++k)
        {
            rhi::ClusterTemplateArgs a;
            a.triangleCount = u16(mTemplateTriangles[k]);
            a.vertexCount = u16(mTemplateVertices[k]);
            a.geometryIndexAndFlags = rhi::kClusterGeometryOpaque;
            a.indexStride = 1;
            a.indexBuffer = indices + u64(k) * gpu::kTerrainTemplateBytes;
            std::memcpy(static_cast<u8*>(args.cpu) + u64(k) * sizeof(a), &a, sizeof(a));
            const u64 at = destination + u64(k) * mTemplateStride;
            std::memcpy(static_cast<u8*>(args.cpu) + u64(gpu::kTerrainTemplates) * sizeof(a) + k * 8, &at, 8);
        }
        rhi::ClusterOperation op{};
        op.limits = {.type = rhi::ClusterOpType::BuildClusterTemplates,
                     .mode = rhi::ClusterOpMode::ExplicitDestinations,
                     .maxArgs = gpu::kTerrainTemplates,
                     .maxTrianglesPerCluster = 128,
                     .maxVerticesPerCluster = gpu::kTerrainNodeVertices,
                     .maxTotalTriangles = gpu::kTerrainTemplates * 128,
                     .maxTotalVertices = gpu::kTerrainTemplates * gpu::kTerrainNodeVertices,
                     .maxGeometryIndex = mMaxNodes - 1};
        op.args = {args.buffer, args.offset, 0};
        op.addresses = {args.buffer, args.offset + u64(gpu::kTerrainTemplates) * rhi::kClusterTemplateArgsBytes, 8};
        const rdg::BufferRef templates = refs.templates;
        const rdg::BufferRef scratch = refs.scratch;
        graph.AddPass(
            mTemplatesPass, rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Write(templates, Access::AccelStructWrite);
                b.Write(scratch, Access::UAVCompute);
            },
            [op, scratch](rdg::PassContext& ctx) mutable
            {
                op.scratch = {ctx.Get(scratch), 0, 0};
                ctx.cmd.ExecuteClusterOperations({&op, 1});
            });
        mTemplatesBuilt = true;
        written = true;
    }
    if (mSlotsDirty && mSlotHigh > 0)
    {
        graph.UploadToBuffer(refs.info, gpu::kTerrainSlotOffset, mSlotWord.data(), u64(mSlotHigh) * sizeof(u32));
        graph.UploadToBuffer(refs.info, mBoundsOffset, mSlotBounds.data(), u64(mSlotHigh) * sizeof(mSlotBounds[0]));
        mSlotsDirty = false;
        written = true;
    }
    // The raster views' list, when the cut changed: every slot of it.
    if (cutChanged)
    {
        mDrawEntries.resize(mCutSlots.size());
        for (size_t i = 0; i < mCutSlots.size(); ++i)
        {
            mDrawEntries[i] = {instance, mCutSlots[i]};
        }
        if (!mDrawEntries.empty())
        {
            graph.UploadToBuffer(refs.drawList, 0, mDrawEntries.data(), mDrawEntries.size() * sizeof(mDrawEntries[0]));
        }
        const u32 count[4] = {u32(mDrawEntries.size()), 0, 0, 0};
        graph.UploadToBuffer(refs.drawCount, 0, count, sizeof(count));
    }
    return written;
}

bool TemplateSurface::AddClas(rdg::RenderGraph& graph, const Refs& refs)
{
    if (mInstantiate.empty())
    {
        return false;
    }
    const u32 count = u32(mInstantiate.size());
    const rdg::UploadAllocator::Allocation args =
        graph.AllocateUpload(u64(count) * (rhi::kInstantiateTemplateArgsBytes + 8), 16);
    std::memcpy(args.cpu, mInstantiate.data(), u64(count) * rhi::kInstantiateTemplateArgsBytes);
    std::memcpy(static_cast<u8*>(args.cpu) + u64(count) * rhi::kInstantiateTemplateArgsBytes, mClasDestinations.data(),
                u64(count) * 8);
    rhi::ClusterOperation op{};
    op.limits = {.type = rhi::ClusterOpType::InstantiateClusterTemplates,
                 .mode = rhi::ClusterOpMode::ExplicitDestinations,
                 .maxArgs = count,
                 .maxTrianglesPerCluster = 128,
                 .maxVerticesPerCluster = gpu::kTerrainNodeVertices,
                 .maxTotalTriangles = count * 128,
                 .maxTotalVertices = count * gpu::kTerrainNodeVertices,
                 .maxGeometryIndex = mMaxNodes - 1};
    op.args = {args.buffer, args.offset, 0};
    op.addresses = {args.buffer, args.offset + u64(count) * rhi::kInstantiateTemplateArgsBytes, 8};
    const Refs r = refs;
    graph.AddPass(
        mClasPass, rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(r.vertices, Access::SRVCompute);
            b.Read(r.templates, Access::AccelStructRead);
            b.Write(r.clas, Access::AccelStructWrite);
            b.Write(r.scratch, Access::UAVCompute);
        },
        [op, scratch = r.scratch](rdg::PassContext& ctx) mutable
        {
            op.scratch = {ctx.Get(scratch), 0, 0};
            ctx.cmd.ExecuteClusterOperations({&op, 1});
        });
    return true;
}

void TemplateSurface::AddBlas(rdg::RenderGraph& graph, const Refs& refs)
{
    const u32 count = u32(mCutSlots.size());
    const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(u64(count) * 8 + 32, 16);
    u8* cpu = static_cast<u8*>(data.cpu);
    const u64 clas = mDevice.GetGpuAddress(mClasPool);
    mClasAddresses.resize(count);
    for (u32 i = 0; i < count; ++i)
    {
        mClasAddresses[i] = clas + u64(mCutSlots[i]) * mClasStride;
    }
    std::memcpy(cpu + 32, mClasAddresses.data(), u64(count) * 8);
    const u64 array = mDevice.GetGpuAddress(data.buffer) + data.offset + 32;
    const u32 header[4] = {count, 8, u32(array), u32(array >> 32)}; // D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS
    std::memcpy(cpu, header, sizeof(header));
    const u64 destination = mDevice.GetGpuAddress(mBlas);
    std::memcpy(cpu + 16, &destination, 8);
    rhi::ClusterOperation op{};
    op.limits = {.type = rhi::ClusterOpType::BuildBlasFromClas,
                 .mode = rhi::ClusterOpMode::ExplicitDestinations,
                 .maxArgs = 1,
                 .maxTotalClas = mMaxNodes,
                 .maxClasPerBlas = mMaxNodes,
                 .fastTrace = mFastTrace};
    op.args = {data.buffer, data.offset, 0};
    op.addresses = {data.buffer, data.offset + 16, 8};
    const Refs r = refs;
    graph.AddPass(
        mBlasPass, rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(r.clas, Access::AccelStructRead);
            b.Write(r.blas, Access::AccelStructWrite);
            b.Write(r.scratch, Access::UAVCompute);
        },
        [op, scratch = r.scratch](rdg::PassContext& ctx) mutable
        {
            op.scratch = {ctx.Get(scratch), 0, 0};
            ctx.cmd.ExecuteClusterOperations({&op, 1});
        });
}

void TemplateSurface::DeclareReady(rdg::PassBuilder& b, const Refs& refs)
{
    b.Read(refs.info, Access::SRVCompute);
    b.Read(refs.vertices, Access::SRVCompute);
    b.Read(refs.clas, Access::AccelStructRead);
    b.Read(refs.blas, Access::AccelStructRead);
}

// --- Building the TLAS -------------------------------------------------------------------------------------

SurfaceTlas::SurfaceTlas(rhi::Device& device, const std::string& debugName, rhi::AccelStructHandle tlas,
                         std::span<const u8> descs, u32 refits)
    : mDevice(device), mTlas(tlas), mCount(u32(descs.size() / rhi::kTlasInstanceBytes)), mRefits(refits)
{
    // The TLAS instances on the GPU, as the CPU wrote them (they change only when the render origin moves).
    mDescs = mDevice.CreateBuffer(
        {.size = std::max<u64>(descs.size(), 16),
         .usage = BufferUsage::ShaderResource | BufferUsage::CopyDst | BufferUsage::AccelStructBuildInput,
         .debugName = debugName + ".TlasInstances"});
    mScratch = mDevice.CreateBuffer({.size = std::max<u64>(mDevice.GetAccelStructScratchSize(tlas), 256),
                                     .usage = BufferUsage::UnorderedAccess,
                                     .debugName = debugName + ".TlasScratch"});
    mToken = mDevice.CreateBuffer({.size = 256,
                                   .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                   .debugName = debugName + ".TlasBuilt"});
    AIR_CHECK(mDescs.IsValid() && mScratch.IsValid() && mToken.IsValid(), "out of video memory for {}'s TLAS",
              debugName);
    UploadQueue uploads(mDevice);
    uploads.WriteBuffer(mDescs, 0, descs);
    uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
    const std::array barriers = {rhi::Barrier::Buf(mScratch, Access::None, Access::UAVCompute),
                                 rhi::Barrier::Buf(mToken, Access::None, Access::SRVCompute)};
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
}

SurfaceTlas::~SurfaceTlas()
{
    for (rhi::BufferHandle b : {mDescs, mScratch, mToken})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
}

void SurfaceTlas::MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                              std::vector<std::pair<u32, u32>> ranges)
{
    AIR_CHECK(descs.size() == u64(mCount) * rhi::kTlasInstanceBytes && data.size() < mCount,
              "the render origin moved {} TLAS instances of {}", descs.size() / rhi::kTlasInstanceBytes, mCount);
    mRegularData = std::move(data);
    mRegularMoves = std::move(descs);
    mRegularRanges = std::move(ranges);
}

rdg::BufferRef SurfaceTlas::ImportToken(rdg::RenderGraph& graph) const
{
    return graph.ImportBuffer(mToken, Access::SRVCompute, Access::SRVCompute);
}

void SurfaceTlas::AddPasses(FrameContext& context, rdg::BufferRef token, rdg::BufferRef& instances,
                            rhi::BufferHandle sceneInstances, std::span<const rdg::BufferRef> blas, bool moved,
                            std::string_view passName, const OceanScene* ocean)
{
    rdg::RenderGraph& graph = context.graph;
    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    const rdg::BufferRef descs = import(mDescs, Access::SRVCompute);
    moved = moved || !mRegularMoves.empty();
    if (!mRegularMoves.empty())
    {
        // The render origin moved: the regular instances' TLAS instances (the surfaces' last) and InstanceData.
        AIR_CHECK(sceneInstances.IsValid() || instances.IsValid(), "the surfaces' scene has no InstanceData to move");
        if (!instances.IsValid())
        {
            instances = import(sceneInstances, Access::SRVCompute);
        }
        UploadRegularMoves(graph, descs, instances, mRegularData, mRegularMoves, mRegularRanges);
    }
    bool built = false;
    for (const rdg::BufferRef& b : blas)
    {
        built = built || b.IsValid();
    }
    if (ocean)
    {
        ocean->AddTlasInstance(graph, descs, mCount);
    }
    if (!built && !moved && !ocean)
    {
        return; // the last TLAS holds
    }
    const rdg::BufferRef scratch = import(mScratch, Access::UAVCompute);
    const rdg::BufferRef moves = instances;
    const rhi::AccelStructHandle tlas = mTlas;
    const u32 count = mCount;
    const bool refit = mRefits.Next(!moved && !ocean); // (the render origin moved them all, else a BLAS changed)
    graph.AddPass(
        passName, rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(descs, Access::SRVCompute);
            for (const rdg::BufferRef& ref : blas)
            {
                if (ref.IsValid())
                {
                    b.Read(ref, Access::AccelStructRead);
                }
            }
            if (moves.IsValid())
            {
                b.Read(moves, Access::SRVCompute); // moved: back in SRVCompute for the features
            }
            b.Write(scratch, Access::UAVCompute);
            b.Write(token, Access::UAVCompute); // what the compute queue's tracers wait for
        },
        [tlas, descs, scratch, count, refit](rdg::PassContext& ctx)
        { ctx.cmd.BuildTlasFromBuffer(tlas, ctx.Get(descs), 0, count, ctx.Get(scratch), refit); });
    context.blackboard.SetBuffer(slots::kSceneTlasBuilt, token);
}

} // namespace air::renderer
