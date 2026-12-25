#include "TerrainScene.h"

#include "ClusterScene.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/UploadQueue.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

namespace air::renderer
{

using rhi::Access;
using rhi::BufferUsage;
using rhi::MemoryLocation;

namespace
{

constexpr u32 kNone = ~0u;
constexpr u32 kNodesPerPage = gpu::kTerrainPageQuads / gpu::kTerrainGrid; // a side
constexpr u32 kMaxGroups = 65535;                                         // a dispatch's groups along x
constexpr i32 kVtSnap = 64; // the virtual texture's windows move in steps of this many texels
// The BLAS is built again whenever the cut changes (every frame of a moving camera): built fast (0.17 ms of 12000
// clusters with fast trace on the 5070).
constexpr bool kBlasFastTrace = false;

i32 FloorDiv(i32 a, i32 b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

// A cover's map and its mips, each texel the mean of the four below as stored.
void UploadCoverMips(UploadQueue& uploads, rhi::TextureHandle texture, u32 size, const std::vector<u32>& texels)
{
    std::vector<u32> level = texels;
    for (u32 m = 0, side = size;; ++m, side /= 2)
    {
        uploads.WriteTexture(texture, m, 0,
                             std::span(reinterpret_cast<const u8*>(level.data()), level.size() * sizeof(u32)));
        if (side == 1)
        {
            return;
        }
        const u32 half = side / 2;
        std::vector<u32> next(size_t(half) * half);
        for (u32 y = 0; y < half; ++y)
        {
            for (u32 x = 0; x < half; ++x)
            {
                u32 packed = 0;
                for (u32 c = 0; c < 4; ++c)
                {
                    u32 sum = 2; // (rounded)
                    for (u32 k = 0; k < 4; ++k)
                    {
                        sum += (level[size_t(y * 2 + (k >> 1)) * side + x * 2 + (k & 1)] >> (8 * c)) & 0xFFu;
                    }
                    packed |= (sum / 4) << (8 * c);
                }
                next[size_t(y) * half + x] = packed;
            }
        }
        level = std::move(next);
    }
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
    // The cut's clusters: slots, templates, CLAS, the cluster BLAS and the draw list (slots::kTerrainDrawList).
    mSurface = std::make_unique<TemplateSurface>(mDevice, mName + ".Terrain", "Terrain", maxNodes, kBlasFastTrace);
    // Their states between frames, in which the passes import them.
    const std::array barriers = {rhi::Barrier::Buf(mPagePool, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mPageTable, Access::None, Access::SRVCompute)};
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
    mHeader.boundsOffset = mSurface->BoundsOffset();
    for (u32 m = 0; m < gpu::kTerrainMaxMips; ++m)
    {
        mHeader.pageBase[m] = m < t.Mips() ? mPageBase[m] : pages;
    }
    for (int& w : mHeader.vtWindow)
    {
        w = gpu::kTerrainNoWindow;
    }
    CreateVirtualTexture(desc);
    // The detail levels below the samples and the deformation, with a virtual texture (which says how deep the ground
    // gives); the levels in all, the field's, at most 15 (the slots' words hold 4 bits of them).
    const bool deforms = mSettings.deformation && mVtColor.IsValid();
    const u32 detail =
        deforms ? std::min({mSettings.detailLevels, gpu::kTerrainMaxDetailLevels, 15u - std::min(t.Levels(), 15u)})
                : 0u;
    mField = std::make_unique<TerrainDetailField>(t, detail);
    mStats.detailLevels = detail;
    if (deforms)
    {
        CreateDeformation();
    }

    mStats.pageCapacity = capacity;
    mStats.pagePoolBytes = u64(capacity) * gpu::kTerrainPageBytes;
    mStats.vertexPoolBytes = mSurface->VertexPoolBytes();
    mStats.clasPoolBytes = mSurface->ClasPoolBytes();
    mStats.blasBytes = mSurface->BlasBytes();
    AIR_LOG(Info, "Terrain",
            "'{}': {} x {} quads at {} m, {} levels; pools: {} pages ({} MiB), {} slots ({} MiB of vertices, {} MiB of "
            "CLAS at {} bytes each), BLAS {} MiB, virtual texture {} MiB",
            mName, t.Quads(), t.Quads(), d.spacing, t.Levels(), capacity, mStats.pagePoolBytes >> 20, maxNodes,
            mStats.vertexPoolBytes >> 20, mStats.clasPoolBytes >> 20, mSurface->ClasStride(), mStats.blasBytes >> 20,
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
    // The cover's maps and their mips (each texel the mean of the four below as stored: shares average, and the colour
    // map is smooth enough that its sRGB values may).
    const TerrainCover& cover = t.Cover();
    if (cover.size > 0)
    {
        const u32 coverMips = u32(std::bit_width(cover.size));
        mCover = texture(Format::RGBA8_UNORM, cover.size, 1, coverMips, layerUsage, "Cover");
        if (!cover.color.empty())
        {
            mCoverColor = texture(Format::RGBA8_SRGB, cover.size, 1, coverMips, layerUsage, "CoverColor");
            UploadCoverMips(uploads, mCoverColor, cover.size, cover.color);
        }
        UploadCoverMips(uploads, mCover, cover.size, cover.texels);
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

void TerrainScene::CreateDeformation()
{
    const Terrain::Desc& d = mTerrain->GetDesc();
    mDeformResolution = std::bit_ceil(std::clamp(mSettings.deformationResolution, 256u, 8192u));
    mCellSide = mDeformResolution / gpu::kTerrainDeformCellUnits;
    mDeformMap = mDevice.CreateTexture({.format = rhi::Format::R32_FLOAT,
                                        .width = mDeformResolution,
                                        .height = mDeformResolution,
                                        .usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::UnorderedAccess,
                                        .debugName = std::format("{}.Terrain.Deformation", mName)});
    AIR_CHECK(mDeformMap.IsValid(), "out of video memory for the terrain's deformation");
    const u64 cellBytes = u64(mCellSide) * mCellSide * 4;
    mDeformCells = mDevice.CreateBuffer(
        {.size = cellBytes,
         .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
         .debugName = std::format("{}.Terrain.DeformedCells", mName)});
    AIR_CHECK(mDeformCells.IsValid(), "out of video memory for the terrain's deformation");
    mDeformReadbacks.resize(mDevice.GetFramesInFlight() + 1);
    for (size_t i = 0; i < mDeformReadbacks.size(); ++i)
    {
        mDeformReadbacks[i].buffer =
            mDevice.CreateBuffer({.size = cellBytes,
                                  .usage = BufferUsage::CopyDst,
                                  .memory = MemoryLocation::Readback,
                                  .debugName = std::format("{}.Terrain.DeformReadback[{}]", mName, i)});
        AIR_CHECK(mDeformReadbacks[i].buffer.IsValid(), "out of memory for the terrain's deformation readback");
    }
    const std::array barriers = {rhi::Barrier::Tex(mDeformMap, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mDeformCells, Access::None, Access::SRVCompute)};
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    const size_t cells = size_t(mCellSide) * mCellSide;
    mCellDepth.assign(cells, 0.0f);
    mCellPending.assign(cells, 0);
    mFieldCells.assign(TerrainDetailField::PyramidSize(mCellSide), 0.0f);
    mDeformHeader.map = mDevice.GetBindlessSRV(mDeformMap);
    mDeformHeader.resolution = mDeformResolution;
    mDeformHeader.texel = d.spacing / float(1u << gpu::kTerrainFineShift);
    mDeformHeader.detailLevels = mField->DetailLevels();
    mDeformHeader.flags = 0; // until the first window
    mStats.deformationBytes = u64(mDeformResolution) * mDeformResolution * 4 + cellBytes;
}

i64 TerrainScene::FineUnit(double x, double origin) const
{
    return i64(std::floor((x - origin) / double(mDeformHeader.texel)));
}

void TerrainScene::ReadDeformation()
{
    if (mDeformReadbacks.empty())
    {
        return;
    }
    // The slot this frame's copy reuses: its frame has completed (framesInFlight + 1 frames ago).
    DeformReadback& r = mDeformReadbacks[mFrame % mDeformReadbacks.size()];
    if (r.frame == ~0ull)
    {
        return;
    }
    const float* depths = static_cast<const float*>(mDevice.GetMappedPointer(r.buffer));
    AIR_CHECK(depths, "the terrain's deformation readback is not mapped");
    // Only the cells pressed then could have changed, where the window still holds them (it may have moved since:
    // cells it left are zero, and cleared on the GPU before they are pressed again).
    const i32 side = i32(mCellSide);
    const i32 cellX = mWindowX / i32(gpu::kTerrainDeformCellUnits);
    const i32 cellZ = mWindowZ / i32(gpu::kTerrainDeformCellUnits);
    for (const CellBox& b : r.boxes)
    {
        const CellBox kept = {std::max(b[0], cellX), std::max(b[1], cellZ), std::min(b[2], cellX + side - 1),
                              std::min(b[3], cellZ + side - 1)};
        if (kept[0] > kept[2] || kept[1] > kept[3])
        {
            continue;
        }
        for (i32 cz = kept[1]; cz <= kept[3]; ++cz)
        {
            for (i32 cx = kept[0]; cx <= kept[2]; ++cx)
            {
                const size_t at = size_t(cz & (side - 1)) * side + size_t(cx & (side - 1));
                const float depth = std::isfinite(depths[at]) ? depths[at] : 0.0f;
                mDeformedCells += (depth > 0.0f ? 1u : 0u) - (mCellDepth[at] > 0.0f ? 1u : 0u);
                mDeepest = std::max(mDeepest, depth);
                mCellDepth[at] = depth;
            }
        }
        mFieldChanged.push_back(kept);
    }
    r.frame = ~0ull;
    r.boxes.clear();
}

void TerrainScene::PlanDeformation(const FrameContext& context, const Handover& handover)
{
    mClearTiles.clear();
    mStampTiles.clear();
    mStampedCells.clear();
    if (!mRemadeCarry)
    {
        mRemadeBoxes.clear();
    }
    mDeformWritten = false;
    mFieldTouched = false;
    mStats.deformTiles = 0;
    mStats.clearedTiles = 0;
    if (mDeformResolution == 0)
    {
        return;
    }
    const Terrain::Desc& d = mTerrain->GetDesc();
    const i32 res = i32(mDeformResolution);
    const i32 cellUnits = i32(gpu::kTerrainDeformCellUnits);
    const i32 side = i32(mCellSide);
    const i32 tilesPerSide = res / i32(gpu::kTerrainBakeTile);
    const u64 latency = mDeformReadbacks.size() + 1;
    // The window: res fine units a side around the camera, in steps of 4 quads.
    constexpr i32 kSnap = 4 << gpu::kTerrainFineShift;
    const WorldPosition eye = CameraPosition(context);
    const i32 wx = i32(FloorDiv(i32(FineUnit(eye.x, d.originX)), kSnap) * kSnap + kSnap / 2 - res / 2);
    const i32 wz = i32(FloorDiv(i32(FineUnit(eye.z, d.originZ)), kSnap) * kSnap + kSnap / 2 - res / 2);
    const bool moved = !mWindowSet || wx != mWindowX || wz != mWindowZ;
    if (moved)
    {
        // The tiles it uncovers (every one the first time) back to zero; the deformed cells it leaves are made again
        // (their vertices sink no more).
        for (i32 tz = wz / 8; tz < wz / 8 + tilesPerSide; ++tz)
        {
            for (i32 tx = wx / 8; tx < wx / 8 + tilesPerSide; ++tx)
            {
                const bool held = mWindowSet && tx >= mWindowX / 8 && tx < mWindowX / 8 + tilesPerSide &&
                                  tz >= mWindowZ / 8 && tz < mWindowZ / 8 + tilesPerSide;
                if (!held)
                {
                    mClearTiles.push_back(u32(tx & (tilesPerSide - 1)) | u32(tz & (tilesPerSide - 1)) << 16);
                }
            }
        }
        if (mWindowSet)
        {
            const i32 cx0 = mWindowX / cellUnits;
            const i32 cz0 = mWindowZ / cellUnits;
            const i32 nx0 = wx / cellUnits;
            const i32 nz0 = wz / cellUnits;
            for (i32 cz = cz0; cz < cz0 + side; ++cz)
            {
                for (i32 cx = cx0; cx < cx0 + side; ++cx)
                {
                    const size_t at = size_t(cz & (side - 1)) * side + size_t(cx & (side - 1));
                    const bool kept = cx >= nx0 && cx < nx0 + side && cz >= nz0 && cz < nz0 + side;
                    if (kept)
                    {
                        continue;
                    }
                    if (mCellDepth[at] > 0.0f || mCellPending[at] >= mFrame)
                    {
                        mRemadeBoxes.push_back({i64(cx) * cellUnits, i64(cz) * cellUnits, i64(cx + 1) * cellUnits,
                                                i64(cz + 1) * cellUnits});
                    }
                    mDeformedCells -= mCellDepth[at] > 0.0f ? 1u : 0u;
                    mCellDepth[at] = 0.0f;
                    mCellPending[at] = 0;
                }
            }
        }
        mWindowX = wx;
        mWindowZ = wz;
        mWindowSet = true;
        mDeformHeader.windowX = wx;
        mDeformHeader.windowZ = wz;
        mDeformHeader.flags = gpu::kTerrainDeformOn;
        mDeformHeaderDirty = true;
    }

    // The regions the bodies may press this frame, within the window: their tiles, their cells deformed from now
    // until a readback holds what they pressed, and the nodes over them made again.
    if (handover.colliders.IsValid() && handover.balls.IsValid())
    {
        const i64 lo[2] = {mWindowX, mWindowZ};
        for (const hlsl::float4& region : handover.stampRegions)
        {
            // (Normals read the deformation a vertex spacing either side: half a quad around.)
            constexpr i64 kReach = i64(1) << (gpu::kTerrainFineShift - 1);
            i64 box[4] = {
                FineUnit(double(region.x) + mOrigin.x, d.originX), FineUnit(double(region.y) + mOrigin.z, d.originZ),
                FineUnit(double(region.z) + mOrigin.x, d.originX), FineUnit(double(region.w) + mOrigin.z, d.originZ)};
            for (u32 a = 0; a < 2; ++a)
            {
                box[a] = std::max(box[a], lo[a]);
                box[a + 2] = std::min(box[a + 2], lo[a] + res - 1);
            }
            if (box[0] > box[2] || box[1] > box[3])
            {
                continue;
            }
            for (i64 tz = box[1] >> 3; tz <= box[3] >> 3; ++tz)
            {
                for (i64 tx = box[0] >> 3; tx <= box[2] >> 3; ++tx)
                {
                    mStampTiles.push_back(u32(tx & (tilesPerSide - 1)) | u32(tz & (tilesPerSide - 1)) << 16);
                }
            }
            static_assert(gpu::kTerrainDeformCellUnits == 8); // (>> 3: floor division, also below zero)
            const CellBox cells = {i32(box[0] >> 3), i32(box[1] >> 3), i32(box[2] >> 3), i32(box[3] >> 3)};
            for (i32 cz = cells[1]; cz <= cells[3]; ++cz)
            {
                for (i32 cx = cells[0]; cx <= cells[2]; ++cx)
                {
                    mCellPending[size_t(cz & (side - 1)) * side + size_t(cx & (side - 1))] = mFrame + latency;
                }
            }
            mStampedCells.push_back(cells);
            mFieldChanged.push_back(cells);
            mPendingCells.push_back({mFrame + latency, cells});
            mRemadeBoxes.push_back({box[0] - kReach, box[1] - kReach, box[2] + kReach, box[3] + kReach});
        }
        // Regions overlap (a ball beside the walker): each tile once.
        std::sort(mStampTiles.begin(), mStampTiles.end());
        mStampTiles.erase(std::unique(mStampTiles.begin(), mStampTiles.end()), mStampTiles.end());
    }
    // Many boxes (a strip of deformed cells left behind): their union.
    if (mRemadeBoxes.size() > 64)
    {
        std::array<i64, 4> all = mRemadeBoxes[0];
        for (const std::array<i64, 4>& b : mRemadeBoxes)
        {
            all = {std::min(all[0], b[0]), std::min(all[1], b[1]), std::max(all[2], b[2]), std::max(all[3], b[3])};
        }
        mRemadeBoxes.assign(1, all);
    }

    // Cells pressed no longer: their depths read back from now on.
    for (size_t i = 0; i < mPendingCells.size();)
    {
        if (mPendingCells[i].until < mFrame)
        {
            mFieldChanged.push_back(mPendingCells[i].box);
            mPendingCells[i] = mPendingCells.back();
            mPendingCells.pop_back();
        }
        else
        {
            ++i;
        }
    }

    // What the cut's errors see: the depths read back, the cells being pressed at the deepest any ground gives, in
    // the window's order, and their pyramid of maxima. All of it when the window moved, else where cells changed.
    const i32 cx0 = mWindowX / cellUnits;
    const i32 cz0 = mWindowZ / cellUnits;
    const auto refresh = [&](i32 i0, i32 j0, i32 i1, i32 j1)
    {
        mFieldTouched = true;
        for (i32 j = j0; j <= j1; ++j)
        {
            const size_t row = size_t((cz0 + j) & (side - 1)) * side;
            for (i32 i = i0; i <= i1; ++i)
            {
                const size_t at = row + size_t((cx0 + i) & (side - 1));
                mFieldCells[size_t(j) * side + i] =
                    mCellPending[at] >= mFrame ? gpu::kTerrainDeformMax : mCellDepth[at];
            }
        }
        TerrainDetailField::BuildPyramid(mFieldCells, mCellSide, u32(i0), u32(j0), u32(i1), u32(j1));
    };
    if (moved)
    {
        refresh(0, 0, side - 1, side - 1);
        mDeepest = *std::max_element(mCellDepth.begin(), mCellDepth.end());
        mField->SetDeformation({.pyramid = mFieldCells, .x0 = cx0, .z0 = cz0, .side = mCellSide});
    }
    else
    {
        for (const CellBox& b : mFieldChanged)
        {
            const i32 i0 = std::max(b[0] - cx0, 0);
            const i32 j0 = std::max(b[1] - cz0, 0);
            const i32 i1 = std::min(b[2] - cx0, side - 1);
            const i32 j1 = std::min(b[3] - cz0, side - 1);
            if (i0 <= i1 && j0 <= j1)
            {
                refresh(i0, j0, i1, j1);
            }
        }
    }
    mFieldChanged.clear();
    mDeformWritten = !mClearTiles.empty() || !mStampTiles.empty();
    mStats.deformTiles = u32(mStampTiles.size());
    mStats.clearedTiles = u32(mClearTiles.size());
    mStats.deformedCells = mDeformedCells;
    mStats.deepest = mDeepest;
}

gpu::TerrainVertexJob TerrainScene::MakeJob(const TerrainNode& n, u32 slot) const
{
    const TerrainDetailField& f = *mField;
    const u32 detail = f.DetailLevels();
    // The node of the heightfield whose page it reads: itself, or its ancestor at level 0.
    const TerrainNode a = n.level >= detail ? TerrainNode{n.level - detail, n.x, n.z, 0} : f.Ancestor(n, detail);
    return {.slot = slot,
            .page = mPageSlot[mPageBase[a.level] + (a.z / kNodesPerPage) * mTerrain->PagesPerSide(a.level) +
                              a.x / kNodesPerPage],
            .pageX = (a.x / kNodesPerPage) * gpu::kTerrainPageQuads,
            .pageZ = (a.z / kNodesPerPage) * gpu::kTerrainPageQuads,
            .fineX = f.NodeFineX(n),
            .fineZ = f.NodeFineZ(n),
            .step = f.NodeStep(n.level),
            .mip = f.NodeMip(n.level)};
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
    for (rhi::BufferHandle b : {mPagePool, mPageTable, mDeformCells})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    for (const DeformReadback& r : mDeformReadbacks)
    {
        mDevice.DestroyBuffer(r.buffer);
    }
    for (rhi::TextureHandle texture :
         {mVtColor, mVtNormal, mLayerColor, mLayerSurface, mCover, mCoverColor, mDeformMap})
    {
        if (texture.IsValid())
        {
            mDevice.DestroyTexture(texture);
        }
    }
    mPipelines.vertices.Destroy(mDevice);
    mPipelines.bake.Destroy(mDevice);
    mPipelines.deform.Destroy(mDevice);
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
    gpu::InstanceData data = renderer::MakeInstanceData(placed, mDevice.GetBindlessSRV(mSurface->VertexPool()),
                                                        mDevice.GetBindlessSRV(mSurface->Info()));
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
    const u64 address = mDevice.GetGpuAddress(mSurface->Blas());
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
    if (!dynamics && !clusters)
    {
        // Built here: the TLAS instances on the GPU, as the CPU wrote them (they change when the render origin moves).
        mOwnTlas = std::make_unique<SurfaceTlas>(mDevice, mName + ".Terrain", tlas, regular, mLod.tlasRefits);
    }
}

void TerrainScene::MoveOrigin(const WorldPosition& origin)
{
    mOrigin = origin;
    mInstanceMoved = true;
}

void TerrainScene::MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                               std::vector<std::pair<u32, u32>> ranges)
{
    AIR_CHECK(mOwnTlas != nullptr, "the terrain of '{}' does not build its TLAS", mName);
    mOwnTlas->MoveRegular(std::move(data), std::move(descs), std::move(ranges));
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
    mPipelines.deform.Load(mDevice, dir, "TerrainDeform.cs", "Terrain.Deform", sizeof(gpu::TerrainDeformConstants));
    AIR_CHECK(mPipelines.vertices.IsAvailable() && mPipelines.bake.IsAvailable() && mPipelines.deform.IsAvailable(),
              "the terrain's shaders are missing in {} (build the renderer's shaders)", dir.string());
    mPipelines.loaded = true;
}

void TerrainScene::AskForPipelines(const std::filesystem::path& shaderRoot)
{
    if (mPipelines.loaded)
    {
        return;
    }
    LoadPipelines(shaderRoot);
    std::vector<LazyComputePipeline*> needed = {&mPipelines.vertices};
    if (mDeformMap.IsValid())
    {
        needed.push_back(&mPipelines.deform); // the vertices sink by its map
    }
    mPipelines.needed.Ask(mDevice, std::move(needed));
    if (mClusters)
    {
        mClusters->AskForPipelines(shaderRoot);
    }
}

bool TerrainScene::WaitForPipelines()
{
    return mPipelines.needed.Wait(mDevice, "the terrain") && (!mClusters || mClusters->WaitForPipelines());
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
    const u32 detail = mField->DetailLevels();
    if (level < detail)
    {
        const u32 up = detail - level;
        x >>= up;
        z >>= up;
        level = 0;
    }
    else
    {
        level -= detail;
    }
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
    if (!mOwnTlas)
    {
        return; // (the dynamics, or a sea, run the terrain's passes)
    }
    handover.tlasToken = mOwnTlas->ImportToken(graph);
    const rdg::BufferRef blas = AddTerrainPasses(context, shaderRoot, handover);
    mOwnTlas->AddPasses(context, handover.tlasToken, handover.instances, mSceneInstances, {&blas, 1}, Moved(),
                        "Terrain.BuildTlas");
}

rdg::BufferRef TerrainScene::AddTerrainPasses(FrameContext& context, const std::filesystem::path& shaderRoot,
                                              Handover& handover)
{
    AIR_PROFILE_SCOPE("Terrain.AddPasses");
    const auto start = std::chrono::steady_clock::now();
    LoadPipelines(shaderRoot);
    const bool remake = mPipelines.vertices.Refresh(mDevice);
    const bool rebake = mPipelines.bake.Refresh(mDevice);
    if (rebake)
    {
        mVtWindows.assign(mVtWindows.size(), {gpu::kTerrainNoWindow, gpu::kTerrainNoWindow});
    }
    const rhi::PipelineHandle verticesPipeline = mPipelines.vertices.Get(mDevice);
    const rhi::PipelineHandle bakePipeline = mPipelines.bake.Get(mDevice);
    rdg::RenderGraph& graph = context.graph;
    const Terrain& t = *mTerrain;
    const u64 frame = ++mFrame;
    const bool first = !mBuilt;
    mStats.pagesEvicted = 0;
    mPagesUsed = 0;
    // The deformation's depths read back, its window, the regions the bodies press: before the cut, whose errors see
    // them.
    {
        AIR_PROFILE_SCOPE("Terrain.PlanDeformation");
        ReadDeformation();
        PlanDeformation(context, handover);
    }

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
    // The cut depends on the view and the field alone where the last selection was granted every split it asked for:
    // the same view over the same field selects the same cut, which is kept with its slots and pages.
    gpu::ClusterTraversalConstants cutView = view;
    cutView.frame = 0;
    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): equal floats of other bits only select once more
    const bool sameView = std::memcmp(&cutView, &mCutView, sizeof(cutView)) == 0;
    const bool keepCut = sameView && !first && !remake && mCutSettled && !mFieldTouched && mRemadeBoxes.empty();
    mCutView = cutView;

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
        // needs no slot of its own: counting those, a large cut's own inner nodes used up the budget every frame). A
        // node the last cut split, where that cut was made, had each child in it (with its slot) or split: none.
        u32 entering = 0;
        if (!mCutMade || !mCut.WasSplit(node.level, node.x, node.z))
        {
            for (u32 c = 0; c < 4; ++c)
            {
                const TerrainNode child{node.level - 1, node.x * 2 + (c & 1u), node.z * 2 + (c >> 1u), 0};
                entering += mSurface->SlotOf(child) == kNone && !mCut.WasSplit(child.level, child.x, child.z) ? 1u : 0u;
            }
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
    const TerrainDetailField& field = *mField;
    {
        AIR_PROFILE_SCOPE("Terrain.Select");
        if (keepCut)
        {
            // Its pages stay in use (the pool's clock takes the places no frame used for two frames).
            for (u64& used : mPoolUsed)
            {
                if (used + 1 == frame)
                {
                    used = frame;
                    ++mPagesUsed;
                }
            }
        }
        else
        {
            mCut.Select(field, view, refine);
        }
    }

    // Slots that rested long enough are free again (TerrainScene.h).
    TemplateSurface& surface = *mSurface;
    surface.BeginFrame(frame);

    // What stays with the same neighbours keeps its slot. What enters, or meets other coarser neighbours, takes another
    // (a free one, else the one resting longest) and needs its page (a parent merged back, whose page may have gone).
    // What an entering node replaces: the last cut's node it lies in (an ancestor split into it), else nodes no coarser
    // than its parent (children merged into it, itself with another template; the first cut).
    u32 restitched = 0;
    const auto coverLevel = [&](const TerrainNode& n)
    {
        for (u32 l = n.level + 1; l <= field.Levels(); ++l)
        {
            if (surface.SlotOf({l, n.x >> (l - n.level), n.z >> (l - n.level), 0}) != kNone)
            {
                return l;
            }
        }
        return std::min(n.level + 1, field.Levels());
    };
    if (remake)
    {
        // Carry the request across a frame whose cut cannot fit the page pool.
        mRemadeBoxes.push_back({0, 0, std::numeric_limits<i64>::max(), std::numeric_limits<i64>::max()});
    }
    // A node over a changed part of the deformation map: its fine units' box against the regions'.
    const auto overRemade = [&](const TerrainNode& n)
    {
        const i64 x0 = field.NodeFineX(n);
        const i64 z0 = field.NodeFineZ(n);
        const i64 span = i64(gpu::kTerrainGrid) * field.NodeStep(n.level);
        for (const std::array<i64, 4>& b : mRemadeBoxes)
        {
            if (x0 <= b[2] && x0 + span >= b[0] && z0 <= b[3] && z0 + span >= b[1])
            {
                return true;
            }
        }
        return false;
    };
    const auto classify = [&]
    {
        mEntering.clear();
        mEnteringCover.clear();
        restitched = 0;
        const std::vector<TerrainNode>& nodes = mCut.Nodes();
        bool fits = nodes.size() <= mSettings.maxNodes;
        // Which nodes keep their slots, on tasks (each kept node marks its own slot), then the others in order.
        mKeptSlots.resize(nodes.size());
        TaskSystem::Current().ParallelFor(
            u32(nodes.size()), [&](u32 i) { mKeptSlots[i] = surface.KeepSlot(nodes[i], frame); }, 512);
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            const TerrainNode& n = nodes[i];
            if (mKeptSlots[i] == kNone)
            {
                restitched += surface.SlotOf(n) != kNone ? 1u : 0u;
                mEntering.push_back(n);
                mEnteringCover.push_back(coverLevel(n));
                fits = fits && EnsurePage(NodePage(n.level, n.x, n.z), true);
            }
            else if (!mRemadeBoxes.empty() && overRemade(n))
            {
                fits = fits && EnsurePage(NodePage(n.level, n.x, n.z), true);
            }
        }
        return fits;
    };
    bool complete = keepCut || classify(); // (a kept cut keeps every node's slot)
    if (!complete && !mBuilt)
    {
        // The first cut must be built (the TLAS refers to the BLAS from the start): the root alone, then.
        mCut.Select(field, view, [](const TerrainNode&, bool) { return false; });
        complete = classify();
    }
    const std::vector<TerrainNode>& cut = mCut.Nodes();
    u32 left = 0;
    u32 remade = 0;
    mJobs.clear();
    if (!complete)
    {
        // Not enough slots or pages for the cut: the last one holds (and the scale coarsens).
        poolFull = true;
        restitched = 0;
        AIR_LOG(Warning, "Terrain", "'{}': a cut of {} nodes does not fit (slots {}, pages {}); keeping the last",
                mName, cut.size(), mSettings.maxNodes, mPoolPage.size());
        // Nothing is pressed while the nodes cannot be made again; what the window left waits for the next cut.
        mStampTiles.clear();
        mStampedCells.clear();
        mStats.deformTiles = 0;
        mDeformWritten = !mClearTiles.empty();
    }
    else if (!keepCut)
    {
        // The slots their nodes left (gone from the cut, or restitched) rest.
        left = surface.Leave(frame);
        u32 entered = 0;
        for (size_t i = 0; i < cut.size(); ++i)
        {
            // A kept node's slot (Leave let go only of the nodes that left the cut or were restitched).
            const TerrainNode& n = cut[i];
            u32 slot = mKeptSlots[i];
            if (slot == kNone)
            {
                // The entering nodes in their order (classify): what the node replaced.
                AIR_DCHECK(entered < mEntering.size() && mEntering[entered].Key() == n.Key(),
                           "the terrain's entering nodes are out of step");
                const u32 cover = mEnteringCover[entered++];
                // How far its surface may lie from what it replaced: both lie within their errors of the heights.
                const u32 up = cover - n.level;
                const float change = field.NodeError(n.level, n.x, n.z) + field.NodeError(cover, n.x >> up, n.z >> up);
                const TerrainNodeBounds bounds = field.NodeBounds(n.level, n.x, n.z);
                slot = surface.Enter(
                    n, gpu::TerrainSlotWord(n.mask, n.level, FloatToHalf(change * (1.0f + 1.0f / 1024.0f))),
                    {bounds.center.x, bounds.center.y, bounds.center.z, bounds.radius}, frame);
                mJobs.push_back(MakeJob(n, slot));
                surface.Instantiate(slot);
            }
            else if (!mRemadeBoxes.empty() && overRemade(n))
            {
                // Kept, but the deformation under it changed: its vertices and CLAS again, in place, and its word's
                // lowest bit flipped so that the virtual shadow maps' pages under it see the change.
                mJobs.push_back(MakeJob(n, slot));
                surface.Instantiate(slot);
                surface.SetWord(slot, surface.Word(slot) ^ (1u << 16));
                ++remade;
            }
            surface.AddToCut(slot);
        }
    }
    const bool changed = complete && (first || !mJobs.empty() || surface.InstantiateCount() > 0 || left > 0);
    mRemadeCarry = !complete && !mRemadeBoxes.empty();
    PlanBake(context, first || rebake);

    // --- The passes ---
    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    const rdg::BufferRef pagePool = import(mPagePool, Access::SRVCompute);
    const rdg::BufferRef pageTable = import(mPageTable, Access::SRVCompute);
    const TemplateSurface::Refs refs = surface.Import(graph);
    const rdg::BufferRef info = refs.info;
    const rdg::BufferRef vertexPool = refs.vertices;
    rdg::TextureRef vtColor;
    rdg::TextureRef vtNormal;
    if (mVtColor.IsValid())
    {
        vtColor = graph.ImportTexture(mVtColor, Access::SRVCompute, Access::SRVCompute);
        vtNormal = graph.ImportTexture(mVtNormal, Access::SRVCompute, Access::SRVCompute);
    }
    rdg::TextureRef deformMap;
    rdg::BufferRef deformCells;
    if (mDeformMap.IsValid())
    {
        deformMap = graph.ImportTexture(mDeformMap, Access::SRVCompute, Access::SRVCompute);
        deformCells = import(mDeformCells, Access::SRVCompute);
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
        ++mPagesVersion;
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
    // The header when it changed, the templates (the first frame), the slots' words and spheres, the draw list.
    const std::span<const u8> header =
        mHeaderDirty ? std::span(reinterpret_cast<const u8*>(&mHeader), sizeof(mHeader)) : std::span<const u8>{};
    written = surface.AddUploads(graph, refs, header, changed, mInstance) || written;
    mHeaderDirty = false;
    const rdg::BufferRef drawList = refs.drawList;
    const rdg::BufferRef drawCount = refs.drawCount;
    context.blackboard.SetBuffer(slots::kTerrainDrawList, drawList);
    context.blackboard.SetBuffer(slots::kTerrainDrawCount, drawCount);
    context.blackboard.SetValue(slots::kTerrainDrawCapacity, double(mSettings.maxNodes));
    context.blackboard.SetBuffer(slots::kTerrainInfo, info);
    context.blackboard.SetBuffer(slots::kTerrainVertices, vertexPool);
    context.blackboard.SetValue(slots::kTerrainShadowError, 2.0 / double(view.errorScale));
    context.blackboard.SetBuffer(slots::kTerrainPagePool, pagePool);
    context.blackboard.SetBuffer(slots::kTerrainPageTable, pageTable);

    // The deformation: its header (where the shaders find the map and its window), the tiles the window uncovered
    // cleared, the regions the bodies stand on pressed; before the vertices, which sink by it.
    if (first || mDeformHeaderDirty)
    {
        graph.UploadToBuffer(info, gpu::kTerrainDeformOffset, &mDeformHeader, sizeof(mDeformHeader));
        mDeformHeaderDirty = false;
        written = true;
    }
    if (deformMap.IsValid() && mDeformWritten)
    {
        const Terrain::Desc& d = t.GetDesc();
        const rhi::PipelineHandle deformPipeline = mPipelines.deform.Get(mDevice);
        gpu::TerrainDeformConstants c{};
        c.windowX = mWindowX;
        c.windowZ = mWindowZ;
        c.resolution = mDeformResolution;
        c.texel = mDeformHeader.texel;
        c.originX = d.originX;
        c.originZ = d.originZ;
        c.shift = {float(mOrigin.x), float(mOrigin.y), float(mOrigin.z)};
        c.heightBase = d.heightBase;
        c.heightStep = d.heightStep;
        const auto addDeform = [&](const char* name, u32 mode, const std::vector<u32>& list)
        {
            const u32 count = u32(list.size());
            const rdg::UploadAllocator::Allocation tiles = graph.AllocateUpload(u64(count) * 4, 16);
            std::memcpy(tiles.cpu, list.data(), u64(count) * 4);
            gpu::TerrainDeformConstants k = c;
            k.tiles = tiles.srv;
            k.tileOffset = u32(tiles.offset);
            k.tileCount = count;
            k.mode = mode;
            const bool stamp = mode == gpu::kTerrainDeformStamp;
            const rdg::BufferRef colliders = stamp ? handover.colliders : rdg::BufferRef{};
            const rdg::BufferRef balls = stamp ? handover.balls : rdg::BufferRef{};
            k.walkerFeet = stamp ? handover.walkerFeet : 0u;
            k.ballCount = stamp ? handover.ballCount : 0u;
            graph.AddPass(
                name, rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    b.Write(deformMap, Access::UAVCompute);
                    b.Write(deformCells, Access::UAVCompute);
                    if (stamp)
                    {
                        b.Read(info, Access::SRVCompute);
                        b.Read(vtNormal, Access::SRVCompute);
                        b.Read(pagePool, Access::SRVCompute);
                        b.Read(pageTable, Access::SRVCompute);
                        b.Read(colliders, Access::SRVCompute);
                        b.Read(balls, Access::SRVCompute);
                    }
                },
                [k, deformPipeline, deformMap, deformCells, info, pagePool, pageTable, colliders, balls,
                 stamp](rdg::PassContext& ctx)
                {
                    gpu::TerrainDeformConstants e = k;
                    e.map = ctx.UAV(deformMap);
                    e.cells = ctx.UAV(deformCells);
                    if (stamp)
                    {
                        e.info = ctx.SRV(info);
                        e.pages = ctx.SRV(pagePool);
                        e.pageTable = ctx.SRV(pageTable);
                        e.colliders = ctx.SRV(colliders);
                        e.balls = ctx.SRV(balls);
                    }
                    ctx.cmd.SetPipeline(deformPipeline);
                    ctx.cmd.PushConstants(&e, sizeof(e));
                    ctx.cmd.Dispatch(std::min(e.tileCount, kMaxGroups), (e.tileCount + kMaxGroups - 1) / kMaxGroups, 1);
                });
        };
        if (!mClearTiles.empty())
        {
            addDeform("Terrain.DeformClear", gpu::kTerrainDeformClear, mClearTiles);
        }
        if (!mStampTiles.empty())
        {
            addDeform("Terrain.Deform", gpu::kTerrainDeformStamp, mStampTiles);
        }
        written = true;
    }

    // The entering nodes' vertices (and those the deformation changed under), a group each.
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
        c.deform = mDeformHeader;
        graph.AddPass(
            "Terrain.Vertices", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(pagePool, Access::SRVCompute);
                if (deformMap.IsValid())
                {
                    b.Read(deformMap, Access::SRVCompute);
                }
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
    written = surface.AddClas(graph, refs) || written;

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
        c.shoreLine = t.Look().shoreLine;
        c.seaLevel = t.Look().seaLevel;
        c.mud = t.Look().mud;
        c.cover = gpu::kTerrainNoCover;
        c.coverColor = gpu::kTerrainNoCover;
        if (mCover.IsValid())
        {
            const TerrainCover& cover = t.Cover();
            c.cover = mDevice.GetBindlessSRV(mCover);
            c.coverColor = mCoverColor.IsValid() ? mDevice.GetBindlessSRV(mCoverColor) : gpu::kTerrainNoCover;
            c.coverOriginX = cover.originX;
            c.coverOriginZ = cover.originZ;
            c.coverScale = 1.0f / cover.extent;
        }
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
        surface.AddBlas(graph, refs);
        mBuilt = true;
        ++*mGeometryVersion;
        written = true;
    }
    // The cells' depths back to the CPU, a few frames later (ReadDeformation), in frames that pressed some.
    if (deformCells.IsValid() && mDeformWritten && !mStampedCells.empty())
    {
        DeformReadback& r = mDeformReadbacks[frame % mDeformReadbacks.size()];
        const rdg::BufferRef readback = import(r.buffer, Access::CopyDst);
        const u64 bytes = u64(mCellSide) * mCellSide * 4;
        graph.AddPass(
            "Terrain.DeformReadback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(deformCells, Access::CopySrc);
                b.Write(readback, Access::CopyDst);
            },
            [readback, deformCells, bytes](rdg::PassContext& ctx)
            { ctx.cmd.CopyBuffer(ctx.Get(readback), 0, ctx.Get(deformCells), 0, bytes); });
        r.frame = frame;
        r.boxes = mStampedCells;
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
                TemplateSurface::DeclareReady(b, refs);
                if (vtColor.IsValid())
                {
                    b.Read(vtColor, Access::SRVCompute);
                    b.Read(vtNormal, Access::SRVCompute);
                }
                if (deformMap.IsValid())
                {
                    b.Read(deformMap, Access::SRVCompute);
                    b.Read(deformCells, Access::SRVCompute);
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

    const std::vector<u32>& cutSlots = surface.CutSlots();
    mStats.nodes = u32(cutSlots.size());
    std::fill(std::begin(mStats.levels), std::end(mStats.levels), 0u);
    mStats.triangles = 0;
    mStats.detailNodes = 0;
    const u32 detail = field.DetailLevels();
    for (u32 slot : cutSlots)
    {
        // Per level of the heightfield; the detail levels' nodes apart.
        const u32 word = surface.Word(slot);
        const u32 level = gpu::TerrainSlotLevel(word);
        if (level < detail)
        {
            ++mStats.detailNodes;
        }
        else
        {
            ++mStats.levels[std::min(level - detail, 15u)];
        }
        mStats.triangles += surface.TemplateTriangles(gpu::TerrainSlotMask(word));
    }
    mStats.remade = remade;
    mStats.madeThisFrame = u32(mJobs.size());
    mStats.restitched = restitched;
    mStats.leftThisFrame = left;
    mStats.restingSlots = surface.RestingCount();
    mStats.visited = keepCut ? 0u : mCut.Visited();
    mStats.forced = keepCut ? 0u : mCut.Forced();
    mStats.built = changed;
    mStats.residentPages = u32(mPoolPage.size() - mFreePool.size());
    mStats.pagesUploaded = u32(mUploads.size());
    mStats.pagesWanted = pagesWanted;
    mStats.lodScale = lodScale;
    mStats.slotFill = float(cutSlots.size()) / float(mSettings.maxNodes);
    mStats.cpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    mNodesWanted = nodesWanted;
    mCutSettled = complete && !nodesWanted && pagesWanted == 0 && !nodeLimited && !poolFull;
    mCutMade = complete;
    return changed ? refs.blas : rdg::BufferRef{};
}

} // namespace air::renderer
