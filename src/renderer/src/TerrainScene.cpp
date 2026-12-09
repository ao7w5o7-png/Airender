#include "TerrainScene.h"

#include "ClusterScene.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/UploadQueue.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

namespace air::renderer
{

using rhi::Access;
using rhi::BufferUsage;
using rhi::MemoryLocation;

namespace
{

constexpr u32 kNone = ~0u;
constexpr u32 kNodesPerPage = gpu::kTerrainPageQuads / gpu::kTerrainGrid; // a side
constexpr u32 kVertexBytes = gpu::kTerrainNodeVertices * u32(sizeof(gpu::TerrainVertex));
constexpr u32 kMaxGroups = 65535; // a dispatch's groups along x
constexpr i32 kVtSnap = 64;       // the virtual texture's windows move in steps of this many texels
// Frames a slot rests while the pool has room (TerrainScene.h): longer than ReSTIR GI's samples outlive their frame
// but for a few in a million (each frame keeps its history's sample with some 4 in 5 at most).
constexpr u64 kSlotRestFrames = 64;
// The BLAS is built again whenever the cut changes (every frame of a moving camera): built fast (0.17 ms of 12000
// clusters with fast trace on the 5070).
constexpr bool kBlasFastTrace = false;

i32 FloorDiv(i32 a, i32 b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

} // namespace

TerrainScene::TerrainScene(rhi::Device& device, const SceneDesc& desc, const TerrainSettings& settings,
                           const ClusterSettings& lod, u32 instance, u64* geometryVersion)
    : mDevice(device), mTerrain(desc.terrain), mName(desc.name), mSettings(settings), mLod(lod), mInstance(instance),
      mMaterial(desc.terrainMaterial), mGeometryVersion(geometryVersion)
{
    AIR_CHECK(mTerrain, "scene '{}': no terrain", mName);
    const Terrain& t = *mTerrain;
    AIR_CHECK(t.Mips() <= gpu::kTerrainMaxMips, "scene '{}': a terrain of {} levels (at most {})", mName, t.Levels(),
              gpu::kTerrainMaxMips - 1);
    // A slot is its CLAS's geometry index (24 bits) and the upper bits of a hit's primitive (ClusterHitPrimitive).
    mSettings.maxNodes = std::clamp(mSettings.maxNodes, 64u, 1u << 20);
    const u32 maxNodes = mSettings.maxNodes;

    // Pages: per mip, PagesPerSide(m)^2 of them; the pool holds what pagePoolBytes allows, at most all of them.
    mPageBase.resize(t.Mips() + 1);
    u32 pages = 0;
    for (u32 m = 0; m < t.Mips(); ++m)
    {
        mPageBase[m] = pages;
        pages += t.PagesPerSide(m) * t.PagesPerSide(m);
    }
    mPageBase[t.Mips()] = pages;
    mPageSlot.assign(pages, gpu::kTerrainNoPage);
    const u32 capacity = u32(std::clamp<u64>(mSettings.pagePoolBytes / gpu::kTerrainPageBytes, 4, pages));
    mPoolPage.assign(capacity, kNone);
    mPoolUsed.assign(capacity, 0);
    mFreePool.resize(capacity);
    for (u32 i = 0; i < capacity; ++i)
    {
        mFreePool[i] = capacity - 1 - i; // the lowest first
    }

    // Slots.
    mSlotOf.resize(t.Levels() + 1);
    for (u32 l = 0; l <= t.Levels(); ++l)
    {
        mSlotOf[l].assign(size_t(t.NodesPerSide(l)) * t.NodesPerSide(l), kNone);
    }
    mSlotNode.resize(maxNodes);
    mSlotWord.assign(maxNodes, 0);
    mSlotBounds.assign(maxNodes, {});
    mSlotFrame.assign(maxNodes, 0);
    mFreeSlots.resize(maxNodes);
    for (u32 i = 0; i < maxNodes; ++i)
    {
        mFreeSlots[i] = maxNodes - 1 - i;
    }
    mResting.resize(maxNodes);

    // The templates' triangles: three uint8 vertex indices each, kTerrainTemplateBytes apart.
    mTemplateBytes.assign(size_t(gpu::kTerrainTemplates) * gpu::kTerrainTemplateBytes, 0);
    for (u32 k = 0; k < gpu::kTerrainTemplates; ++k)
    {
        const std::vector<u8> triangles = TerrainTemplateTriangles(k);
        AIR_CHECK(triangles.size() <= gpu::kTerrainTemplateBytes, "terrain template {}: {} indices", k,
                  triangles.size());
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
                                          .fastTrace = kBlasFastTrace};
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
                                                          .debugName = std::format("{}.Terrain.{}", mName, what)});
        AIR_CHECK(b.IsValid(), "out of video memory for the terrain's {} ({} MiB)", what, size >> 20);
        return b;
    };
    const MemoryLocation local = MemoryLocation::DeviceLocal;
    mPagePool = create(u64(capacity) * gpu::kTerrainPageBytes, 0, BufferUsage::ShaderResource | BufferUsage::CopyDst,
                       local, "Pages");
    mPageTable = create(u64(pages) * 4, 4, BufferUsage::ShaderResource | BufferUsage::CopyDst, local, "PageTable");
    // The info buffer: the header, the templates, a word per slot, then (aligned) a sphere per slot.
    mBoundsOffset = u32(AlignUp(gpu::kTerrainSlotOffset + u64(maxNodes) * 4, 16));
    mInfo = create(mBoundsOffset + u64(maxNodes) * 16, 0, BufferUsage::ShaderResource | BufferUsage::CopyDst, local,
                   "Info");
    // The cut for raster views (slots::kTerrainDrawList): (instance, slot) pairs and their count.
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
    const std::array barriers = {rhi::Barrier::Buf(mPagePool, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mPageTable, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mInfo, Access::None, Access::SRVCompute),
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

    // The header: how the shaders read the info buffer, the page table and (TerrainSample.hlsli) the virtual texture.
    const Terrain::Desc& d = t.GetDesc();
    mHeader.originX = d.originX;
    mHeader.originZ = d.originZ;
    mHeader.spacing = d.spacing;
    mHeader.plainMaterial = {t.Look().plainAlbedo.x, t.Look().plainAlbedo.y, t.Look().plainAlbedo.z,
                             t.Look().plainRoughness};
    mHeader.mips = t.Mips();
    mHeader.quads = t.Quads();
    mHeader.flags = gpu::kTerrainPlainMaterial;
    mHeader.boundsOffset = mBoundsOffset;
    for (u32 m = 0; m < gpu::kTerrainMaxMips; ++m)
    {
        mHeader.pageBase[m] = m < t.Mips() ? mPageBase[m] : pages;
    }
    for (int& w : mHeader.vtWindow)
    {
        w = gpu::kTerrainNoWindow;
    }
    CreateVirtualTexture(desc);

    mStats.pageCapacity = capacity;
    mStats.pagePoolBytes = u64(capacity) * gpu::kTerrainPageBytes;
    mStats.vertexPoolBytes = u64(maxNodes) * kVertexBytes;
    mStats.clasPoolBytes = u64(maxNodes) * mClasStride;
    mStats.blasBytes = mBlasBytes;
    AIR_LOG(Info, "Terrain",
            "'{}': {} x {} quads at {} m, {} levels; pools: {} pages ({} MiB), {} slots ({} MiB of vertices, {} MiB of "
            "CLAS at {} bytes each), BLAS {} MiB, virtual texture {} MiB",
            mName, t.Quads(), t.Quads(), d.spacing, t.Levels(), capacity, mStats.pagePoolBytes >> 20, maxNodes,
            mStats.vertexPoolBytes >> 20, mStats.clasPoolBytes >> 20, mClasStride, mBlasBytes >> 20,
            mStats.vtBytes >> 20);
}

void TerrainScene::CreateVirtualTexture(const SceneDesc& desc)
{
    const Terrain& t = *mTerrain;
    const std::vector<TerrainLayer>& layers = t.Layers();
    if (t.Look().plainOnly || layers.size() != gpu::kTerrainLayers || mSettings.vtLevels == 0)
    {
        return; // the plain material
    }
    const u32 size = layers[0].size;
    const u32 mips = u32(layers[0].color.size());
    for (const TerrainLayer& layer : layers)
    {
        AIR_CHECK(layer.size == size && layer.color.size() == mips && layer.surface.size() == mips && size > 0,
                  "scene '{}': the terrain's layers differ in size", desc.name);
    }
    const u32 levels = std::min(mSettings.vtLevels, gpu::kTerrainMaxVtLevels);
    const u32 resolution = std::bit_ceil(std::clamp(mSettings.vtResolution, 64u, 8192u));
    auto texture =
        [&](rhi::Format format, u32 side, u32 slices, u32 mipLevels, rhi::TextureUsage usage, const char* what)
    {
        const rhi::TextureHandle handle =
            mDevice.CreateTexture({.format = format,
                                   .width = side,
                                   .height = side,
                                   .depthOrArraySize = slices,
                                   .mipLevels = mipLevels,
                                   .usage = usage,
                                   .debugName = std::format("{}.Terrain.{}", mName, what)});
        AIR_CHECK(handle.IsValid(), "out of video memory for the terrain's {}", what);
        return handle;
    };
    using rhi::Format;
    using rhi::TextureUsage;
    const TextureUsage layerUsage = TextureUsage::ShaderResource | TextureUsage::CopyDst;
    mLayerColor = texture(Format::RGBA8_SRGB, size, gpu::kTerrainLayers, mips, layerUsage, "Layers");
    mLayerSurface = texture(Format::RGBA8_UNORM, size, gpu::kTerrainLayers, mips, layerUsage, "LayerSurfaces");
    UploadQueue uploads(mDevice);
    for (u32 l = 0; l < gpu::kTerrainLayers; ++l)
    {
        for (u32 m = 0; m < mips; ++m)
        {
            const auto bytes = [](const std::vector<u32>& texels)
            { return std::span(reinterpret_cast<const u8*>(texels.data()), texels.size() * sizeof(u32)); };
            uploads.WriteTexture(mLayerColor, m, l, bytes(layers[l].color[m]));
            uploads.WriteTexture(mLayerSurface, m, l, bytes(layers[l].surface[m]));
        }
    }
    uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
    const TextureUsage usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess;
    mVtColor = texture(Format::RGBA8_UNORM, resolution, levels, 1, usage, "VirtualTexture");
    mVtNormal = texture(Format::RGBA8_UNORM, resolution, levels, 1, usage, "VirtualTextureNormals");
    const std::array barriers = {rhi::Barrier::Tex(mVtColor, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Tex(mVtNormal, Access::None, Access::SRVCompute)};
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    mVtWindows.assign(levels, {gpu::kTerrainNoWindow, gpu::kTerrainNoWindow});
    mHeader.vtColor = mDevice.GetBindlessSRV(mVtColor);
    mHeader.vtNormal = mDevice.GetBindlessSRV(mVtNormal);
    mHeader.vtLevels = levels;
    mHeader.vtResolution = resolution;
    mHeader.vtTexel = mSettings.vtTexel;
    mHeader.flags &= ~gpu::kTerrainPlainMaterial;
    mStats.vtBytes = 2ull * resolution * resolution * 4 * levels;
}

void TerrainScene::PlanBake(const FrameContext& context, bool first)
{
    mBakeTiles.clear();
    mStats.bakedTiles = 0;
    mStats.pendingTiles = 0;
    if (mVtWindows.empty())
    {
        return;
    }
    const Terrain& t = *mTerrain;
    const Terrain::Desc& d = t.GetDesc();
    const i32 resolution = i32(mHeader.vtResolution);
    const i32 tilesPerSide = resolution / i32(gpu::kTerrainBakeTile);
    u32 budget = first ? kNone : mSettings.bakeTilesPerFrame;
    std::vector<std::array<u32, 2>>& level = mBakeLevel;
    // The coarse levels first: they move least, and the finer ones fall back to them.
    for (u32 k = u32(mVtWindows.size()); k-- > 0;)
    {
        const double texel = double(mHeader.vtTexel) * double(1u << k);
        // The window around the camera, in steps of kVtSnap texels; where the heightfield is narrower than it, the
        // window lies over the heightfield (and never moves).
        const i32 extent = i32(std::ceil(double(t.Size()) / texel));
        std::array<i32, 2> target{};
        const WorldPosition eye = CameraPosition(context); // the heightfield's coordinates, in double precision
        const double camera[2] = {eye.x - double(d.originX), eye.z - double(d.originZ)};
        for (u32 a = 0; a < 2; ++a)
        {
            if (extent <= resolution)
            {
                target[a] =
                    FloorDiv((extent - resolution) / 2, i32(gpu::kTerrainBakeTile)) * i32(gpu::kTerrainBakeTile);
            }
            else
            {
                const i32 c = i32(std::floor(camera[a] / texel));
                const i32 w = FloorDiv(c, kVtSnap) * kVtSnap + kVtSnap / 2 - resolution / 2;
                target[a] = std::clamp(w, -kVtSnap, FloorDiv(extent - resolution + 2 * kVtSnap - 1, kVtSnap) * kVtSnap);
            }
        }
        std::array<i32, 2>& current = mVtWindows[k];
        if (current == target)
        {
            continue;
        }
        // The tiles it uncovers over the heightfield (and a tile around it, for the filter at its edges).
        // The mip whose samples are as far apart as the texels (the full resolution where they are finer).
        const u32 mip =
            u32(std::clamp(i32(std::floor(std::log2(texel / double(d.spacing)) + 1e-6)), 0, i32(t.Mips()) - 1));
        const double step = double(d.spacing) * double(1u << mip);
        const u32 quads = std::max(t.Quads() >> mip, 1u);
        const u32 perSide = t.PagesPerSide(mip);
        const i32 tileLo = -1;
        const i32 tileHi = (extent + i32(gpu::kTerrainBakeTile) - 1) / i32(gpu::kTerrainBakeTile) + 1;
        level.clear();
        bool ok = true;
        u32 lastPage = kNone;
        u32 lastSlot = 0;
        for (i32 tz = target[1] / 8; tz < target[1] / 8 + tilesPerSide && ok; ++tz)
        {
            for (i32 tx = target[0] / 8; tx < target[0] / 8 + tilesPerSide; ++tx)
            {
                const bool held = current[0] != gpu::kTerrainNoWindow && tx >= current[0] / 8 &&
                                  tx < current[0] / 8 + tilesPerSide && tz >= current[1] / 8 &&
                                  tz < current[1] / 8 + tilesPerSide;
                if (held || tx < tileLo || tx >= tileHi || tz < tileLo || tz >= tileHi)
                {
                    continue;
                }
                // Its page: where its centre lies, clamped to the heightfield (TerrainBake.hlsl does the same).
                u32 page[2];
                const i32 tile[2] = {tx, tz};
                for (u32 a = 0; a < 2; ++a)
                {
                    const double centre =
                        (double(tile[a]) * gpu::kTerrainBakeTile + 0.5 * gpu::kTerrainBakeTile) * texel / step;
                    const double sample = std::clamp(centre, 0.0, double(quads) - 1e-3);
                    page[a] = std::min(u32(sample) / gpu::kTerrainPageQuads, perSide - 1);
                }
                const u32 id = mPageBase[mip] + page[1] * perSide + page[0];
                if (id != lastPage)
                {
                    if (!EnsurePage(id, true))
                    {
                        ok = false; // the pool is full of this frame's pages: the level waits
                        break;
                    }
                    lastPage = id;
                    lastSlot = mPageSlot[id];
                }
                const u32 sx = u32(tx & (tilesPerSide - 1));
                const u32 sz = u32(tz & (tilesPerSide - 1));
                level.push_back({gpu::TerrainBakeTile(k, sx, sz), lastSlot | mip << 24});
            }
        }
        if (!ok || level.size() > budget)
        {
            mStats.pendingTiles += u32(level.size());
            continue; // the level keeps its window until its tiles fit in a frame
        }
        budget -= budget == kNone ? 0u : u32(level.size());
        mBakeTiles.insert(mBakeTiles.end(), level.begin(), level.end());
        current = target;
        mHeader.vtWindow[2 * k] = target[0];
        mHeader.vtWindow[2 * k + 1] = target[1];
        mHeaderDirty = true;
    }
    mStats.bakedTiles = u32(mBakeTiles.size());
}

TerrainScene::~TerrainScene()
{
    for (rhi::BufferHandle b : {mPagePool, mPageTable, mInfo, mVertexPool, mTemplateIndices, mTemplates, mClasPool,
                                mBlas, mScratch, mRegularDescs, mTlasScratch, mTlasToken, mDrawList, mDrawCount})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    for (rhi::TextureHandle texture : {mVtColor, mVtNormal, mLayerColor, mLayerSurface})
    {
        if (texture.IsValid())
        {
            mDevice.DestroyTexture(texture);
        }
    }
    mPipelines.vertices.Destroy(mDevice);
    mPipelines.bake.Destroy(mDevice);
}

WorldPosition TerrainScene::CameraPosition(const FrameContext& context) const
{
    return mOrigin + context.camera.position;
}

gpu::InstanceData TerrainScene::MakeInstanceData() const
{
    // The vertices lie in the description's coordinates: moved to the render origin's.
    Instance placed;
    placed.material = mMaterial;
    placed.transform[0][3] = float(-mOrigin.x);
    placed.transform[1][3] = float(-mOrigin.y);
    placed.transform[2][3] = float(-mOrigin.z);
    gpu::InstanceData data =
        renderer::MakeInstanceData(placed, mDevice.GetBindlessSRV(mVertexPool), mDevice.GetBindlessSRV(mInfo));
    data.flags = gpu::kInstanceTerrain;
    return data;
}

void TerrainScene::WriteTlasInstance(u8* out) const
{
    u32 words[16] = {};
    const float placed[12] = {1, 0, 0, float(-mOrigin.x), 0, 1, 0, float(-mOrigin.y), 0, 0, 1, float(-mOrigin.z)};
    std::memcpy(words, placed, sizeof(placed));
    words[12] = (mInstance & 0xFFFFFFu) | gpu::kInstanceMaskStatic << 24;
    words[13] = (rhi::kTlasInstanceFlagCullDisable | rhi::kTlasInstanceFlagForceOpaque) << 24;
    const u64 address = mDevice.GetGpuAddress(mBlas);
    words[14] = u32(address);
    words[15] = u32(address >> 32);
    std::memcpy(out, words, sizeof(words));
}

void TerrainScene::SetTlasBuilder(bool dynamics, ClusterScene* clusters, rhi::AccelStructHandle tlas,
                                  std::span<const u8> regular)
{
    mDynamics = dynamics;
    mClusters = dynamics ? nullptr : clusters;
    mLodShare = clusters;
    mTlas = tlas;
    if (dynamics || clusters)
    {
        return;
    }
    // Built here: the TLAS instances on the GPU, as the CPU wrote them (they never change).
    mTlasCount = u32(regular.size() / rhi::kTlasInstanceBytes);
    mRegularDescs = mDevice.CreateBuffer(
        {.size = std::max<u64>(regular.size(), 16),
         .usage = BufferUsage::ShaderResource | BufferUsage::CopyDst | BufferUsage::AccelStructBuildInput,
         .debugName = mName + ".Terrain.TlasInstances"});
    mTlasScratch = mDevice.CreateBuffer({.size = std::max<u64>(mDevice.GetAccelStructScratchSize(tlas), 256),
                                         .usage = BufferUsage::UnorderedAccess,
                                         .debugName = mName + ".Terrain.TlasScratch"});
    mTlasToken = mDevice.CreateBuffer({.size = 256,
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                       .debugName = mName + ".Terrain.TlasBuilt"});
    AIR_CHECK(mRegularDescs.IsValid() && mTlasScratch.IsValid() && mTlasToken.IsValid(),
              "out of video memory for the terrain's TLAS");
    UploadQueue uploads(mDevice);
    uploads.WriteBuffer(mRegularDescs, 0, regular);
    uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
    const std::array barriers = {rhi::Barrier::Buf(mTlasScratch, Access::None, Access::UAVCompute),
                                 rhi::Barrier::Buf(mTlasToken, Access::None, Access::SRVCompute)};
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
}

void TerrainScene::MoveOrigin(const WorldPosition& origin)
{
    mOrigin = origin;
    mInstanceMoved = true;
}

void TerrainScene::MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                               std::vector<std::pair<u32, u32>> ranges)
{
    AIR_CHECK(descs.size() == u64(mTlasCount) * rhi::kTlasInstanceBytes && data.size() < mTlasCount,
              "the render origin moved {} TLAS instances of {}", descs.size() / rhi::kTlasInstanceBytes, mTlasCount);
    mRegularData = std::move(data);
    mRegularMoves = std::move(descs);
    mRegularRanges = std::move(ranges);
}

void TerrainScene::SetSettings(const TerrainSettings& settings, const ClusterSettings& lod)
{
    // The pools are made once; the rest applies from the next frame.
    mSettings.newNodesPerFrame = settings.newNodesPerFrame;
    mSettings.pagesPerFrame = settings.pagesPerFrame;
    mSettings.bakeTilesPerFrame = settings.bakeTilesPerFrame;
    mLod = lod;
}

void TerrainScene::LoadPipelines(const std::filesystem::path& shaderRoot)
{
    if (mPipelines.loaded)
    {
        return;
    }
    const std::filesystem::path dir = shaderRoot / "renderer";
    mPipelines.vertices.Load(mDevice, dir, "TerrainVertices.cs", "Terrain.Vertices",
                             sizeof(gpu::TerrainVertexConstants));
    mPipelines.bake.Load(mDevice, dir, "TerrainBake.cs", "Terrain.Bake", sizeof(gpu::TerrainBakeConstants));
    AIR_CHECK(mPipelines.vertices.IsAvailable() && mPipelines.bake.IsAvailable(),
              "the terrain's shaders are missing in {} (build the renderer's shaders)", dir.string());
    mPipelines.loaded = true;
}

gpu::ClusterTraversalConstants TerrainScene::MakeView(const FrameContext& context, float lodScale) const
{
    // As the clustered meshes' cut (ClusterScene): their pixel errors at the render height, offscreen coarser.
    gpu::ClusterTraversalConstants view{};
    view.cameraPosition = CameraPosition(context).ToFloat();
    const ClusterLodAngles angles =
        ClusterErrorAngles(mLod, lodScale, context.camera.verticalFov,
                           context.renderHeight > 0 ? context.renderHeight : context.height, context.height);
    view.errorScale = 1.0f / angles.view;
    const float tanHalf = std::tan(context.camera.verticalFov * 0.5f);
    const float aspect = float(std::max(context.width, 1u)) / float(std::max(context.height, 1u));
    const float half = std::min(std::atan(tanHalf * std::sqrt(1.0f + aspect * aspect)) + 0.2f, 0.5f * 3.14159265f);
    view.viewForward = context.camera.Forward();
    view.viewCos = std::cos(half);
    view.viewSin = std::sin(half);
    view.offscreenScale = std::max(mLod.offscreenLodScale, 1.0f);
    view.zNear = 0.01f;
    return view;
}

u32 TerrainScene::NodePage(u32 level, u32 x, u32 z) const
{
    return mPageBase[level] + (z / kNodesPerPage) * mTerrain->PagesPerSide(level) + x / kNodesPerPage;
}

bool TerrainScene::EnsurePage(u32 id, bool forced)
{
    u32 place = mPageSlot[id];
    if (place != gpu::kTerrainNoPage)
    {
        mPagesUsed += mPoolUsed[place] != mFrame ? 1u : 0u;
        mPoolUsed[place] = mFrame;
        return true;
    }
    if (!forced && mPageBudget == 0)
    {
        return false;
    }
    if (mFreePool.empty())
    {
        // A clock over the places: the first whose page no frame used for two frames, else this frame.
        const u32 n = u32(mPoolPage.size());
        u32 found = kNone;
        for (u32 pass = 0; pass < 2 && found == kNone; ++pass)
        {
            const u64 before = pass == 0 ? mFrame - std::min<u64>(mFrame, 1) : mFrame;
            for (u32 k = 0; k < n; ++k)
            {
                const u32 at = (mPoolHand + k) % n;
                if (mPoolUsed[at] < before)
                {
                    found = at;
                    break;
                }
            }
        }
        if (found == kNone)
        {
            return false; // every page in the pool serves this frame
        }
        mPoolHand = (found + 1) % n;
        mPageSlot[mPoolPage[found]] = gpu::kTerrainNoPage;
        mPoolPage[found] = kNone;
        mFreePool.push_back(found);
        ++mStats.pagesEvicted;
    }
    place = mFreePool.back();
    mFreePool.pop_back();
    mPageSlot[id] = place;
    mPoolPage[place] = id;
    mPoolUsed[place] = mFrame;
    ++mPagesUsed;
    mUploads.push_back(id);
    mPageTableDirty = true;
    mPageBudget -= mPageBudget > 0 && mPageBudget != kNone ? 1u : 0u;
    return true;
}

void TerrainScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    rdg::RenderGraph& graph = context.graph;
    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    Handover handover;
    if (mClusters)
    {
        // They build the TLAS: the token from their imports (ImportTraced, which their passes take over), and the
        // InstanceData the terrain wrote goes on to them.
        handover.tlasToken = mClusters->ImportTraced(graph).tlasToken;
        ClusterScene::DynamicInput input;
        input.terrainBlas = AddTerrainPasses(context, shaderRoot, handover);
        input.instances = handover.instances;
        mClusters->AddFramePasses(context, shaderRoot, input);
        return;
    }
    if (!mRegularDescs.IsValid())
    {
        return; // (the dynamics run the terrain's passes)
    }
    handover.tlasToken = import(mTlasToken, Access::SRVCompute);
    const rdg::BufferRef blas = AddTerrainPasses(context, shaderRoot, handover);
    const rdg::BufferRef descs = import(mRegularDescs, Access::SRVCompute);
    const bool moved = !mRegularMoves.empty() || Moved();
    if (!mRegularMoves.empty())
    {
        // The render origin moved: the regular instances' TLAS instances (the terrain's last) and InstanceData.
        AIR_CHECK(mSceneInstances.IsValid(), "the terrain's scene has no InstanceData to move");
        if (!handover.instances.IsValid())
        {
            handover.instances = import(mSceneInstances, Access::SRVCompute);
        }
        UploadRegularMoves(graph, descs, handover.instances, mRegularData, mRegularMoves, mRegularRanges);
    }
    if (!blas.IsValid() && !moved)
    {
        return; // the last TLAS holds
    }
    const rdg::BufferRef scratch = import(mTlasScratch, Access::UAVCompute);
    const rdg::BufferRef token = handover.tlasToken;
    const rdg::BufferRef instances = handover.instances;
    const rhi::AccelStructHandle tlas = mTlas;
    const u32 count = mTlasCount;
    graph.AddPass(
        "Terrain.BuildTlas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(descs, Access::SRVCompute);
            if (blas.IsValid())
            {
                b.Read(blas, Access::AccelStructRead);
            }
            if (instances.IsValid())
            {
                b.Read(instances, Access::SRVCompute); // moved: back in SRVCompute for the features
            }
            b.Write(scratch, Access::UAVCompute);
            b.Write(token, Access::UAVCompute); // what the compute queue's tracers wait for
        },
        [tlas, descs, scratch, count](rdg::PassContext& ctx)
        { ctx.cmd.BuildTlasFromBuffer(tlas, ctx.Get(descs), 0, count, ctx.Get(scratch)); });
    context.blackboard.SetBuffer(slots::kSceneTlasBuilt, token);
}

rdg::BufferRef TerrainScene::AddTerrainPasses(FrameContext& context, const std::filesystem::path& shaderRoot,
                                              Handover& handover)
{
    AIR_PROFILE_SCOPE("Terrain.AddPasses");
    const auto start = std::chrono::steady_clock::now();
    LoadPipelines(shaderRoot);
    const rhi::PipelineHandle verticesPipeline = mPipelines.vertices.Get(mDevice);
    const rhi::PipelineHandle bakePipeline = mPipelines.bake.Get(mDevice);
    rdg::RenderGraph& graph = context.graph;
    const Terrain& t = *mTerrain;
    const u64 frame = ++mFrame;
    const bool first = !mBuilt;
    mStats.pagesEvicted = 0;
    mPagesUsed = 0;

    // The memory-driven scale: one for the terrain and the clustered meshes, theirs where the scene has them (the
    // terrain's fill joins their feedback, ClusterScene::ReportLodFill, and the terrain follows their scale a frame
    // later: its passes come first), else the terrain's own; no finer while the camera moves (ClusterScene).
    {
        const float3 position = CameraPosition(context).ToFloat(); // (a move of the render origin is no motion)
        const float3 forward = context.camera.Forward();
        if (frame > 1 && (hlsl::length(position - mLastCameraPosition) > 1e-4f ||
                          hlsl::dot(forward, mLastCameraForward) < 0.999999f))
        {
            mLodHoldUntil = std::max(mLodHoldUntil, frame + 8);
        }
        mLastCameraPosition = position;
        mLastCameraForward = forward;
    }
    const float lodScale = mLodShare ? mLodShare->GetStats().lodScale : mLodScale;
    const gpu::ClusterTraversalConstants view = MakeView(context, lodScale);

    // --- The cut ---
    // The first frame takes everything it needs at once; later ones what their budgets allow (the rest comes in the
    // next frames, the nodes staying coarser meanwhile). An eighth of the slots stays for the restriction's splits.
    mUploads.clear();
    mPageBudget = first ? kNone : mSettings.pagesPerFrame;
    const u32 newBudget = first ? kNone : mSettings.newNodesPerFrame;
    const u32 nodeLimit = mSettings.maxNodes - mSettings.maxNodes / 8;
    u32 nodes = 1;
    u32 fresh = 0;
    u32 pagesWanted = 0;
    bool nodesWanted = false;
    bool nodeLimited = false;
    bool poolFull = false;
    const auto refine = [&](const TerrainNode& node, bool forced)
    {
        if (!EnsurePage(NodePage(node.level - 1, node.x * 2, node.z * 2), forced))
        {
            poolFull = poolFull || mPageBudget > 0;
            pagesWanted += mPageBudget == 0 ? 1u : 0u;
            return false;
        }
        // Children new to the cut: without clusters, and not split in the cut before either (a child split further
        // needs no slot of its own: counting those, a large cut's own inner nodes used up the budget every frame).
        u32 entering = 0;
        for (u32 c = 0; c < 4; ++c)
        {
            const TerrainNode child{node.level - 1, node.x * 2 + (c & 1u), node.z * 2 + (c >> 1u), 0};
            entering += SlotOf(child) == kNone && !mCut.WasSplit(child.level, child.x, child.z) ? 1u : 0u;
        }
        if (!forced && nodes + 3 > nodeLimit)
        {
            nodeLimited = true;
            return false;
        }
        if (!forced && fresh + entering > newBudget)
        {
            nodesWanted = true;
            return false;
        }
        nodes += 3;
        fresh += entering;
        return true;
    };
    mCut.Select(t, view, refine);

    // Slots that rested long enough are free again (TerrainScene.h).
    while (mRestingCount > 0 && mResting[mRestingHead].frame + kSlotRestFrames <= frame)
    {
        mFreeSlots.push_back(mResting[mRestingHead].slot);
        mRestingHead = (mRestingHead + 1) % u32(mResting.size());
        --mRestingCount;
    }

    // What stays with the same neighbours keeps its slot. What enters, or meets other coarser neighbours, takes another
    // (a free one, else the one resting longest) and needs its page (a parent merged back, whose page may have gone).
    // What an entering node replaces: the last cut's node it lies in (an ancestor split into it), else nodes no coarser
    // than its parent (children merged into it, itself with another template; the first cut).
    u32 restitched = 0;
    const auto coverLevel = [&](const TerrainNode& n)
    {
        for (u32 l = n.level + 1; l <= t.Levels(); ++l)
        {
            if (SlotOf({l, n.x >> (l - n.level), n.z >> (l - n.level), 0}) != kNone)
            {
                return l;
            }
        }
        return std::min(n.level + 1, t.Levels());
    };
    const auto classify = [&]
    {
        mEntering.clear();
        mEnteringCover.clear();
        restitched = 0;
        bool fits = mCut.Nodes().size() <= mSettings.maxNodes;
        for (const TerrainNode& n : mCut.Nodes())
        {
            const u32 slot = SlotOf(n);
            if (slot != kNone && gpu::TerrainSlotMask(mSlotWord[slot]) == n.mask)
            {
                mSlotFrame[slot] = frame;
            }
            else
            {
                restitched += slot != kNone ? 1u : 0u;
                mEntering.push_back(n);
                mEnteringCover.push_back(coverLevel(n));
                fits = fits && EnsurePage(NodePage(n.level, n.x, n.z), true);
            }
        }
        return fits;
    };
    bool complete = classify();
    if (!complete && !mBuilt)
    {
        // The first cut must be built (the TLAS refers to the BLAS from the start): the root alone, then.
        mCut.Select(t, view, [](const TerrainNode&, bool) { return false; });
        complete = classify();
    }
    const std::vector<TerrainNode>& cut = mCut.Nodes();
    u32 left = 0;
    mJobs.clear();
    mInstantiate.clear();
    mClasDestinations.clear();
    if (!complete)
    {
        // Not enough slots or pages for the cut: the last one holds (and the scale coarsens).
        poolFull = true;
        restitched = 0;
        AIR_LOG(Warning, "Terrain", "'{}': a cut of {} nodes does not fit (slots {}, pages {}); keeping the last",
                mName, cut.size(), mSettings.maxNodes, mPoolPage.size());
    }
    else
    {
        // The slots their nodes left (gone from the cut, or restitched) rest.
        for (u32 slot : mCutSlots)
        {
            if (mSlotFrame[slot] != frame)
            {
                SlotOf(mSlotNode[slot]) = kNone;
                mResting[(mRestingHead + mRestingCount) % u32(mResting.size())] = {slot, frame};
                ++mRestingCount;
                ++left;
            }
        }
        mCutSlots.clear();
        const u64 templates = mDevice.GetGpuAddress(mTemplates);
        const u64 vertices = mDevice.GetGpuAddress(mVertexPool);
        const u64 clas = mDevice.GetGpuAddress(mClasPool);
        u32 entered = 0;
        for (const TerrainNode& n : cut)
        {
            u32& slotOf = SlotOf(n);
            if (slotOf == kNone)
            {
                // The entering nodes in their order (classify), the slots they had gone: what the node replaced.
                AIR_DCHECK(entered < mEntering.size() && mEntering[entered].Key() == n.Key(),
                           "the terrain's entering nodes are out of step");
                const u32 cover = mEnteringCover[entered++];
                if (!mFreeSlots.empty())
                {
                    slotOf = mFreeSlots.back();
                    mFreeSlots.pop_back();
                }
                else
                {
                    // The one resting longest: one freed in this frame only when the pool cannot hold both the cut and
                    // the nodes leaving it (rather than never changing the cut again).
                    slotOf = mResting[mRestingHead].slot;
                    mRestingHead = (mRestingHead + 1) % u32(mResting.size());
                    --mRestingCount;
                }
                mSlotNode[slotOf] = n;
                // How far its surface may lie from what it replaced: both lie within their errors of the heights.
                const u32 up = cover - n.level;
                const float change = t.NodeError(n.level, n.x, n.z) + t.NodeError(cover, n.x >> up, n.z >> up);
                mSlotWord[slotOf] =
                    gpu::TerrainSlotWord(n.mask, n.level, FloatToHalf(change * (1.0f + 1.0f / 1024.0f)));
                const TerrainNodeBounds bounds = t.NodeBounds(n.level, n.x, n.z);
                mSlotBounds[slotOf] = {bounds.center.x, bounds.center.y, bounds.center.z, bounds.radius};
                mSlotFrame[slotOf] = frame;
                mSlotHigh = std::max(mSlotHigh, slotOf + 1);
                mSlotsDirty = true;
                const u32 page = mPageSlot[NodePage(n.level, n.x, n.z)];
                mJobs.push_back({.slot = slotOf,
                                 .page = page,
                                 .localX = (n.x % kNodesPerPage) * gpu::kTerrainGrid,
                                 .localZ = (n.z % kNodesPerPage) * gpu::kTerrainGrid,
                                 .sampleX = t.NodeSampleX(n, 0),
                                 .sampleZ = t.NodeSampleZ(n, 0),
                                 .step = 1u << n.level,
                                 .pad = 0});
                mInstantiate.push_back({.geometryIndexOffset = i32(slotOf),
                                        .clusterIdOffset = slotOf,
                                        .clusterTemplate = templates + n.mask * mTemplateStride,
                                        .vertexBuffer = vertices + u64(slotOf) * kVertexBytes,
                                        .vertexStride = sizeof(gpu::TerrainVertex)});
                mClasDestinations.push_back(clas + u64(slotOf) * mClasStride);
            }
            mCutSlots.push_back(slotOf);
        }
    }
    const bool changed = complete && (first || !mJobs.empty() || !mInstantiate.empty() || left > 0);
    PlanBake(context, first);

    // --- The passes ---
    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    const rdg::BufferRef pagePool = import(mPagePool, Access::SRVCompute);
    const rdg::BufferRef pageTable = import(mPageTable, Access::SRVCompute);
    const rdg::BufferRef info = import(mInfo, Access::SRVCompute);
    const rdg::BufferRef vertexPool = import(mVertexPool, Access::SRVCompute);
    const rdg::BufferRef templates = import(mTemplates, Access::AccelStructRead);
    const rdg::BufferRef clasPool = import(mClasPool, Access::AccelStructRead);
    const rdg::BufferRef blas = import(mBlas, Access::AccelStructRead);
    const rdg::BufferRef scratch = import(mScratch, Access::UAVCompute);
    rdg::TextureRef vtColor;
    rdg::TextureRef vtNormal;
    if (mVtColor.IsValid())
    {
        vtColor = graph.ImportTexture(mVtColor, Access::SRVCompute, Access::SRVCompute);
        vtNormal = graph.ImportTexture(mVtNormal, Access::SRVCompute, Access::SRVCompute);
    }
    bool written = false;

    // The render origin moved: the terrain's InstanceData (its transform), into the import of the part before it, else
    // its own (handed on). Its TLAS instance comes with the regular ones'.
    if (mInstanceMoved)
    {
        AIR_CHECK(mSceneInstances.IsValid() || handover.instances.IsValid(),
                  "the terrain's scene has no InstanceData to move");
        if (!handover.instances.IsValid())
        {
            handover.instances = import(mSceneInstances, Access::SRVCompute);
        }
        const gpu::InstanceData data = MakeInstanceData();
        graph.UploadToBuffer(handover.instances, u64(mInstance) * sizeof(data), &data, sizeof(data));
        mInstanceMoved = false;
        mMovedFrame = frame;
    }

    // Pages: filled on the CPU into the frame's upload memory (in parallel: 17 thousand samples each), then copied.
    if (!mUploads.empty())
    {
        const u32 count = u32(mUploads.size());
        const rdg::UploadAllocator::Allocation staging = graph.AllocateUpload(u64(count) * gpu::kTerrainPageBytes, 256);
        u8* base = static_cast<u8*>(staging.cpu);
        const std::vector<u32>& uploads = mUploads;
        const std::vector<u32>& pageBase = mPageBase;
        context.tasks.ParallelFor(
            count,
            [&](u32 i)
            {
                const u32 id = uploads[i];
                const u32 mip = u32(std::upper_bound(pageBase.begin(), pageBase.end(), id) - pageBase.begin()) - 1;
                const u32 perSide = t.PagesPerSide(mip);
                const u32 local = id - pageBase[mip];
                t.FillPage(mip, local % perSide, local / perSide,
                           reinterpret_cast<u16*>(base + u64(i) * gpu::kTerrainPageBytes));
            },
            4);
        std::vector<u32> places(count);
        for (u32 i = 0; i < count; ++i)
        {
            places[i] = mPageSlot[mUploads[i]];
        }
        graph.AddPass(
            "Terrain.Pages", rdg::PassFlags::Copy, [&](rdg::PassBuilder& b) { b.Write(pagePool, Access::CopyDst); },
            [staging, pagePool, places = std::move(places)](rdg::PassContext& ctx)
            {
                const rhi::BufferHandle pool = ctx.Get(pagePool);
                for (size_t i = 0; i < places.size(); ++i)
                {
                    ctx.cmd.CopyBuffer(pool, u64(places[i]) * gpu::kTerrainPageBytes, staging.buffer,
                                       staging.offset + u64(i) * gpu::kTerrainPageBytes, gpu::kTerrainPageBytes);
                }
            });
        written = true;
    }
    if (mPageTableDirty)
    {
        graph.UploadToBuffer(pageTable, 0, mPageSlot.data(), mPageSlot.size() * sizeof(u32));
        mPageTableDirty = false;
        written = true;
    }
    if (mHeaderDirty)
    {
        graph.UploadToBuffer(info, 0, &mHeader, sizeof(mHeader));
        mHeaderDirty = false;
        written = true;
    }
    if (!mTemplatesBuilt)
    {
        // The templates, once: their triangles for the shaders (the info buffer) and for their build.
        graph.UploadToBuffer(info, gpu::kTerrainTemplateOffset, mTemplateBytes.data(), mTemplateBytes.size());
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
                     .maxGeometryIndex = mSettings.maxNodes - 1};
        op.args = {args.buffer, args.offset, 0};
        op.addresses = {args.buffer, args.offset + u64(gpu::kTerrainTemplates) * rhi::kClusterTemplateArgsBytes, 8};
        graph.AddPass(
            "Terrain.Templates", rdg::PassFlags::Compute,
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
        graph.UploadToBuffer(info, gpu::kTerrainSlotOffset, mSlotWord.data(), u64(mSlotHigh) * sizeof(u32));
        graph.UploadToBuffer(info, mBoundsOffset, mSlotBounds.data(), u64(mSlotHigh) * sizeof(mSlotBounds[0]));
        mSlotsDirty = false;
        written = true;
    }
    // The raster views' list, when the cut changed: every slot of it.
    const rdg::BufferRef drawList = import(mDrawList, Access::SRVCompute);
    const rdg::BufferRef drawCount = import(mDrawCount, Access::SRVCompute);
    if (changed)
    {
        mDrawEntries.resize(mCutSlots.size());
        for (size_t i = 0; i < mCutSlots.size(); ++i)
        {
            mDrawEntries[i] = {mInstance, mCutSlots[i]};
        }
        if (!mDrawEntries.empty())
        {
            graph.UploadToBuffer(drawList, 0, mDrawEntries.data(), mDrawEntries.size() * sizeof(mDrawEntries[0]));
        }
        const u32 count[4] = {u32(mDrawEntries.size()), 0, 0, 0};
        graph.UploadToBuffer(drawCount, 0, count, sizeof(count));
    }
    context.blackboard.SetBuffer(slots::kTerrainDrawList, drawList);
    context.blackboard.SetBuffer(slots::kTerrainDrawCount, drawCount);
    context.blackboard.SetValue(slots::kTerrainDrawCapacity, double(mSettings.maxNodes));
    context.blackboard.SetBuffer(slots::kTerrainInfo, info);
    context.blackboard.SetBuffer(slots::kTerrainVertices, vertexPool);
    context.blackboard.SetValue(slots::kTerrainShadowError, 2.0 / double(view.errorScale));

    // The entering nodes' vertices, a group each.
    if (!mJobs.empty())
    {
        const u32 count = u32(mJobs.size());
        const rdg::UploadAllocator::Allocation jobs =
            graph.AllocateUpload(u64(count) * sizeof(gpu::TerrainVertexJob), 16);
        std::memcpy(jobs.cpu, mJobs.data(), u64(count) * sizeof(gpu::TerrainVertexJob));
        const Terrain::Desc& d = t.GetDesc();
        gpu::TerrainVertexConstants c{};
        c.jobs = jobs.srv;
        c.jobOffset = u32(jobs.offset);
        c.jobCount = count;
        c.quads = t.Quads();
        c.originX = d.originX;
        c.originZ = d.originZ;
        c.spacing = d.spacing;
        c.heightBase = d.heightBase;
        c.heightStep = d.heightStep;
        graph.AddPass(
            "Terrain.Vertices", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(pagePool, Access::SRVCompute);
                b.Write(vertexPool, Access::UAVCompute);
            },
            [c, verticesPipeline, pagePool, vertexPool](rdg::PassContext& ctx)
            {
                gpu::TerrainVertexConstants k = c;
                k.pages = ctx.SRV(pagePool);
                k.vertices = ctx.UAV(vertexPool);
                ctx.cmd.SetPipeline(verticesPipeline);
                ctx.cmd.PushConstants(&k, sizeof(k));
                ctx.cmd.Dispatch(std::min(k.jobCount, kMaxGroups), (k.jobCount + kMaxGroups - 1) / kMaxGroups, 1);
            });
        written = true;
    }

    // Their CLAS, and those of the nodes stitched to another set of sides: from the templates, at their slots.
    if (!mInstantiate.empty())
    {
        const u32 count = u32(mInstantiate.size());
        const rdg::UploadAllocator::Allocation args =
            graph.AllocateUpload(u64(count) * (rhi::kInstantiateTemplateArgsBytes + 8), 16);
        std::memcpy(args.cpu, mInstantiate.data(), u64(count) * rhi::kInstantiateTemplateArgsBytes);
        std::memcpy(static_cast<u8*>(args.cpu) + u64(count) * rhi::kInstantiateTemplateArgsBytes,
                    mClasDestinations.data(), u64(count) * 8);
        rhi::ClusterOperation op{};
        op.limits = {.type = rhi::ClusterOpType::InstantiateClusterTemplates,
                     .mode = rhi::ClusterOpMode::ExplicitDestinations,
                     .maxArgs = count,
                     .maxTrianglesPerCluster = 128,
                     .maxVerticesPerCluster = gpu::kTerrainNodeVertices,
                     .maxTotalTriangles = count * 128,
                     .maxTotalVertices = count * gpu::kTerrainNodeVertices,
                     .maxGeometryIndex = mSettings.maxNodes - 1};
        op.args = {args.buffer, args.offset, 0};
        op.addresses = {args.buffer, args.offset + u64(count) * rhi::kInstantiateTemplateArgsBytes, 8};
        graph.AddPass(
            "Terrain.Clas", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(vertexPool, Access::SRVCompute);
                b.Read(templates, Access::AccelStructRead);
                b.Write(clasPool, Access::AccelStructWrite);
                b.Write(scratch, Access::UAVCompute);
            },
            [op, scratch](rdg::PassContext& ctx) mutable
            {
                op.scratch = {ctx.Get(scratch), 0, 0};
                ctx.cmd.ExecuteClusterOperations({&op, 1});
            });
        written = true;
    }

    // The virtual texture's new tiles, a group each.
    if (!mBakeTiles.empty())
    {
        const u32 count = u32(mBakeTiles.size());
        const rdg::UploadAllocator::Allocation tiles = graph.AllocateUpload(u64(count) * 8, 16);
        std::memcpy(tiles.cpu, mBakeTiles.data(), u64(count) * 8);
        const std::vector<TerrainLayer>& layers = t.Layers();
        gpu::TerrainBakeConstants c{};
        c.tiles = tiles.srv;
        c.tileOffset = u32(tiles.offset);
        c.tileCount = count;
        c.layerColor = mDevice.GetBindlessSRV(mLayerColor);
        c.layerSurface = mDevice.GetBindlessSRV(mLayerSurface);
        c.heightBase = t.GetDesc().heightBase;
        c.heightStep = t.GetDesc().heightStep;
        c.snowLine = t.Look().snowLine;
        c.treeLine = t.Look().treeLine;
        c.seed = 0x5eed7e11u;
        c.layerSize = layers[0].size;
        float tile[8] = {};
        for (u32 l = 0; l < gpu::kTerrainLayers; ++l)
        {
            tile[l] = layers[l].tile;
        }
        c.layerTiles[0] = {tile[0], tile[1], tile[2], tile[3]};
        c.layerTiles[1] = {tile[4], tile[5], tile[6], tile[7]};
        graph.AddPass(
            "Terrain.Bake", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(info, Access::SRVCompute);
                b.Read(pagePool, Access::SRVCompute);
                b.Write(vtColor, Access::UAVCompute);
                b.Write(vtNormal, Access::UAVCompute);
            },
            [c, bakePipeline, info, pagePool, vtColor, vtNormal](rdg::PassContext& ctx)
            {
                gpu::TerrainBakeConstants k = c;
                k.info = ctx.SRV(info);
                k.pages = ctx.SRV(pagePool);
                k.vtColor = ctx.UAV(vtColor);
                k.vtNormal = ctx.UAV(vtNormal);
                ctx.cmd.SetPipeline(bakePipeline);
                ctx.cmd.PushConstants(&k, sizeof(k));
                ctx.cmd.Dispatch(std::min(k.tileCount, kMaxGroups), (k.tileCount + kMaxGroups - 1) / kMaxGroups, 1);
            });
        written = true;
    }

    // The cluster BLAS over the cut's CLAS, in place.
    if (changed)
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
        const u32 header[4] = {count, 8, u32(array),
                               u32(array >> 32)}; // D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS
        std::memcpy(cpu, header, sizeof(header));
        const u64 destination = mDevice.GetGpuAddress(mBlas);
        std::memcpy(cpu + 16, &destination, 8);
        rhi::ClusterOperation op{};
        op.limits = {.type = rhi::ClusterOpType::BuildBlasFromClas,
                     .mode = rhi::ClusterOpMode::ExplicitDestinations,
                     .maxArgs = 1,
                     .maxTotalClas = mSettings.maxNodes,
                     .maxClasPerBlas = mSettings.maxNodes,
                     .fastTrace = kBlasFastTrace};
        op.args = {data.buffer, data.offset, 0};
        op.addresses = {data.buffer, data.offset + 16, 8};
        graph.AddPass(
            "Terrain.Blas", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(clasPool, Access::AccelStructRead);
                b.Write(blas, Access::AccelStructWrite);
                b.Write(scratch, Access::UAVCompute);
            },
            [op, scratch](rdg::PassContext& ctx) mutable
            {
                op.scratch = {ctx.Get(scratch), 0, 0};
                ctx.cmd.ExecuteClusterOperations({&op, 1});
            });
        mBuilt = true;
        ++*mGeometryVersion;
        written = true;
    }
    if (written)
    {
        // The features read these untracked (the scene's instances name them): back in their states before them. The
        // compute queue's tracers read them too, waiting for the TLAS's token: written here as well (and again by a
        // TLAS build after these passes), also in frames that build no TLAS.
        const rdg::BufferRef token = handover.tlasToken;
        graph.AddPass(
            "Terrain.Ready", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(pagePool, Access::SRVCompute);
                b.Read(pageTable, Access::SRVCompute);
                b.Read(info, Access::SRVCompute);
                b.Read(vertexPool, Access::SRVCompute);
                b.Read(clasPool, Access::AccelStructRead);
                b.Read(blas, Access::AccelStructRead);
                if (vtColor.IsValid())
                {
                    b.Read(vtColor, Access::SRVCompute);
                    b.Read(vtNormal, Access::SRVCompute);
                }
                if (token.IsValid())
                {
                    b.Write(token, Access::UAVCompute);
                }
            },
            [](rdg::PassContext&) {});
        if (token.IsValid())
        {
            context.blackboard.SetBuffer(slots::kSceneTlasBuilt, token);
        }
    }

    // The memory-driven scale's feedback: the share of the fuller pool, slots or pages, the cut needed (all of it when
    // either ran out: coarser at once; finer slowly once the camera stands still, NextClusterLodScale). A pool that
    // holds every page never runs out.
    const double pageFill =
        mPoolPage.size() < mPageSlot.size() ? double(mPagesUsed) / double(std::max<size_t>(mPoolPage.size(), 1)) : 0.0;
    const double fill =
        nodeLimited || poolFull ? 1.0 : std::max(double(cut.size()) / double(mSettings.maxNodes), pageFill);
    if (mLodShare)
    {
        mLodShare->ReportLodFill(lodScale, fill);
    }
    else
    {
        mLodScale = NextClusterLodScale(mLodScale, lodScale, fill, frame, mLodHoldUntil);
    }
    mStats.neededFill = float(fill);

    mStats.nodes = u32(mCutSlots.size());
    std::fill(std::begin(mStats.levels), std::end(mStats.levels), 0u);
    mStats.triangles = 0;
    for (u32 slot : mCutSlots)
    {
        const u32 word = mSlotWord[slot];
        ++mStats.levels[std::min(gpu::TerrainSlotLevel(word), 15u)];
        mStats.triangles += mTemplateTriangles[gpu::TerrainSlotMask(word)];
    }
    mStats.madeThisFrame = u32(mJobs.size());
    mStats.restitched = restitched;
    mStats.leftThisFrame = left;
    mStats.restingSlots = mRestingCount;
    mStats.visited = mCut.Visited();
    mStats.forced = mCut.Forced();
    mStats.built = changed;
    mStats.residentPages = u32(mPoolPage.size() - mFreePool.size());
    mStats.pagesUploaded = u32(mUploads.size());
    mStats.pagesWanted = pagesWanted;
    mStats.lodScale = lodScale;
    mStats.slotFill = float(mCutSlots.size()) / float(mSettings.maxNodes);
    mStats.cpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    mNodesWanted = nodesWanted;
    return changed ? blas : rdg::BufferRef{};
}

} // namespace air::renderer
