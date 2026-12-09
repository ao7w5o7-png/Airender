#include "VirtualShadowMaps.h"

#include "air/core/Assert.h"
#include "air/core/Profiler.h"

#include "VirtualShadowPages.hlsli"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>

namespace air::pt
{

namespace
{

using hlsl::float3;
using hlsl::float4;
using rhi::Access;
using rhi::BufferUsage;

constexpr float kNearPlane = 0.005f; // metres: the visibility depth's (PrimaryRaster)
// (caster, page) pairs a frame may draw: 32 MiB of them. The cutout ones take the last eighth.
constexpr u32 kPairCapacity = 1u << 22;
constexpr u32 kGroupSize = 64; // the compute passes' threads per group

float3 Xyz(float4 v)
{
    return float3(v.x, v.y, v.z);
}

double Dot(float3 a, float3 b)
{
    return double(a.x) * double(b.x) + double(a.y) * double(b.y) + double(a.z) * double(b.z);
}

double Dot(const renderer::WorldPosition& a, float3 b)
{
    return a.x * double(b.x) + a.y * double(b.y) + a.z * double(b.z);
}

// A dispatch of one thread per index: rows of kVsmGroupsX groups.
void DispatchThreads(rhi::CommandList& cmd, u64 threads)
{
    const u32 groups = u32((threads + kGroupSize - 1) / kGroupSize);
    if (groups == 0)
    {
        return;
    }
    cmd.Dispatch(std::min(groups, gpu::kVsmGroupsX), (groups + gpu::kVsmGroupsX - 1) / gpu::kVsmGroupsX, 1);
}

// A cache key's words: floats by their bits (a NaN still equals itself), 64-bit values in halves.
void AddKey(std::vector<u32>& key, std::initializer_list<float> values)
{
    for (float v : values)
    {
        key.push_back(std::bit_cast<u32>(v));
    }
}

void AddKey(std::vector<u32>& key, u64 value)
{
    key.push_back(u32(value));
    key.push_back(u32(value >> 32));
}

} // namespace

VirtualShadowLayout VirtualShadowLayout::Make(u32 levels, u32 poolPages, u32 budget, u32 bloomWords)
{
    VirtualShadowLayout l;
    l.levels = levels;
    l.poolPages = poolPages;
    l.budget = budget;
    l.bloomWords = bloomWords;
    u64 at = gpu::kVsmHeaderBytes;
    auto take = [&](u64 bytes)
    {
        const u32 offset = u32(at);
        at += (bytes + 15) & ~u64(15);
        return offset;
    };
    l.table = take(u64(levels) * gpu::kVsmLevelEntries * 8);
    l.physical = take(u64(poolPages) * sizeof(gpu::VirtualShadowPhysical));
    l.free = take(u64(poolPages) * 4);
    l.needed = take(u64(levels) * gpu::kVsmLevelEntries / 8);
    l.requests = take(u64(levels) * gpu::kVsmLevelEntries * 4);
    l.render = take(u64(budget) * 4);
    l.bloom[0] = take(u64(bloomWords) * 4);
    l.bloom[1] = take(u64(bloomWords) * 4);
    l.bytes = at;
    return l;
}

void VirtualShadowLayout::Describe(gpu::VirtualShadowData& data, u32 parity) const
{
    data.levels = levels;
    data.poolPages = poolPages;
    data.budget = budget;
    data.tableOffset = table;
    data.physicalOffset = physical;
    data.freeOffset = free;
    data.neededOffset = needed;
    data.requestsOffset = requests;
    data.renderOffset = render;
    data.bloomOffset = bloom[parity & 1];
    data.bloomPrevOffset = bloom[(parity & 1) ^ 1];
    data.bloomMask = bloomWords * 32 - 1;
}

void ReadVirtualShadowCounters(const u32* c, const VirtualShadowLayout& layout, VirtualShadowStats& s)
{
    s.needed = c[gpu::kVsmCounterNeeded];
    s.cached = c[gpu::kVsmCounterCached];
    s.pairOverflow = c[gpu::kVsmCounterPairOverflow] != 0;
    s.rendered = s.pairOverflow ? 0u : std::min(c[gpu::kVsmCounterRenders], layout.budget);
    s.deferred = c[gpu::kVsmCounterDeferred];
    s.allocated = c[gpu::kVsmCounterAllocated];
    s.evicted = c[gpu::kVsmCounterEvicted];
    s.released = c[gpu::kVsmCounterReleased];
    s.overflow = c[gpu::kVsmCounterOverflow];
    s.invalidated = c[gpu::kVsmCounterInvalidated];
    s.changedClusters = c[gpu::kVsmCounterChanged];
    s.pairs = c[gpu::kVsmCounterPairs] + c[gpu::kVsmCounterCutoutPairs];
    s.wide = c[gpu::kVsmCounterWide];
    s.budget = c[gpu::kVsmCounterBudget];
    s.renderedTotal = u64(c[gpu::kVsmCounterRenderedLow]) | (u64(c[gpu::kVsmCounterRenderedHigh]) << 32);
    s.poolUsed = layout.poolPages - std::min(c[gpu::kVsmCounterFree], layout.poolPages);
}

void VirtualShadowBasis(float3 toSun, float3& right, float3& up)
{
    // x level where the sun is not overhead (world y is up), else along world x.
    const float3 reference = std::abs(toSun.y) < 0.999f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    right = hlsl::normalize(hlsl::cross(reference, toSun));
    up = hlsl::cross(toSun, right);
}

void PlaceVirtualShadowLevels(double x, double y, u32 levels, gpu::VirtualShadowLevel* out)
{
    for (u32 k = 0; k < levels; ++k)
    {
        const double page = double(gpu::kVsmFinestTexel) * double(1u << k) * gpu::kVsmPageTexels;
        const double half = gpu::kVsmLevelPages / 2;
        gpu::VirtualShadowLevel& level = out[k];
        level.originX = int(std::floor(x / page) - half);
        level.originY = int(std::floor(y / page) - half);
        level.anchorX = float(x - double(level.originX) * page);
        level.anchorY = float(y - double(level.originY) * page);
    }
}

VirtualShadowMaps::VirtualShadowMaps(rhi::Device& device) : mDevice(device) {}

VirtualShadowMaps::~VirtualShadowMaps()
{
    Release();
    for (rhi::BufferHandle b : {mChunkBuffer, mBounds})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    for (const Readback& r : mReadbacks)
    {
        mDevice.DestroyBuffer(r.buffer);
    }
    for (renderer::LazyComputePipeline* p : {&mPages, &mMark, &mChanges, &mCull})
    {
        p->Destroy(mDevice);
    }
    for (renderer::LazyGraphicsPipeline* p : {&mClear, &mDraw, &mDrawCutout})
    {
        p->Destroy(mDevice);
    }
}

void VirtualShadowMaps::Release()
{
    for (rhi::BufferHandle b : {mState, mPairs, mArgs})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    if (mAtlas.IsValid())
    {
        mDevice.DestroyTexture(mAtlas);
    }
    mState = {};
    mPairs = {};
    mArgs = {};
    mAtlas = {};
    mLayout = {};
}

void VirtualShadowMaps::SetInactive()
{
    mStats.active = false;
    mStats.idle = false;
    if (mState.IsValid())
    {
        Release();
    }
    if (mBounds.IsValid())
    {
        mDevice.DestroyBuffer(mBounds);
        mBounds = {};
        mBoundsCapacity = 0;
    }
}

void VirtualShadowMaps::Initialize(const std::filesystem::path& shaderDir)
{
    constexpr u32 kPush = sizeof(gpu::VirtualShadowConstants);
    mPages.Load(mDevice, shaderDir, "VirtualShadowPages.cs", "PathTracer.VirtualShadowPages", kPush);
    mMark.Load(mDevice, shaderDir, "VirtualShadowMark.cs", "PathTracer.VirtualShadowMark", kPush);
    mChanges.Load(mDevice, shaderDir, "VirtualShadowChanges.cs", "PathTracer.VirtualShadowChanges", kPush);
    mCull.Load(mDevice, shaderDir, "VirtualShadowCull.cs", "PathTracer.VirtualShadowCull", kPush);
    rhi::GraphicsPipelineDesc tiles;
    tiles.depthFormat = rhi::Format::D32_FLOAT;
    tiles.depthClip = false; // casters beyond the scene's depth range are clamped onto its ends and still cast
    tiles.pushConstantBytes = kPush;
    tiles.debugName = "PathTracer.VirtualShadowDraw";
    mDraw.Load(mDevice, shaderDir, tiles, "VirtualShadowDraw.ms", "");
    tiles.debugName = "PathTracer.VirtualShadowDrawCutout";
    mDrawCutout.Load(mDevice, shaderDir, tiles, "VirtualShadowDrawCutout.ms", "VirtualShadowCutout.ps");
    // The tiles to render cleared to the farthest depth: every texel written, whatever it held.
    tiles.depthCompare = rhi::CompareOp::Always;
    tiles.debugName = "PathTracer.VirtualShadowClear";
    mClear.Load(mDevice, shaderDir, tiles, "VirtualShadowClear.ms", "");
}

bool VirtualShadowMaps::IsAvailable() const
{
    return mDevice.GetCapabilities().meshShaders && mPages.IsAvailable() && mMark.IsAvailable() &&
           mChanges.IsAvailable() && mCull.IsAvailable() && mClear.IsAvailable() && mDraw.IsAvailable() &&
           mDrawCutout.IsAvailable();
}

void VirtualShadowMaps::UpdateChunks(const renderer::SceneDesc& desc, u64 version)
{
    if (&desc == mChunksDesc && version == mChunksVersion)
    {
        return;
    }
    AIR_PROFILE_SCOPE("VirtualShadows.Chunks");
    mChunksDesc = &desc;
    mChunksVersion = version;
    mChunksUploaded = false;
    mChunks.clear();
    const renderer::Dynamics& d = desc.dynamics;
    for (u32 i = 0; i < u32(desc.instances.size()); ++i)
    {
        // What the dynamics move casts no pages (PrimaryRaster traces the sun's rays against it): pages under
        // blowing leaves would be rendered again every frame.
        const bool dynamic =
            (i >= d.firstLeaf && i - d.firstLeaf < d.leafCount) || (i >= d.firstBall && i - d.firstBall < d.ballCount);
        const renderer::Instance& instance = desc.instances[i];
        const renderer::Mesh& mesh = desc.meshes[instance.mesh];
        const u32 triangles = u32(mesh.indices.size() / 3);
        if (dynamic || triangles == 0)
        {
            continue;
        }
        const bool cutout = desc.materials[instance.material].IsCutout();
        const float(&t)[3][4] = instance.transform;
        for (u32 first = 0; first < triangles; first += gpu::kVsmChunkTriangles)
        {
            const u32 count = std::min(gpu::kVsmChunkTriangles, triangles - first);
            float3 lo(1e30f);
            float3 hi(-1e30f);
            for (u32 k = first * 3; k < (first + count) * 3; ++k)
            {
                const float3 p = mesh.vertices[mesh.indices[k]].position;
                const float3 w(t[0][0] * p.x + t[0][1] * p.y + t[0][2] * p.z + t[0][3],
                               t[1][0] * p.x + t[1][1] * p.y + t[1][2] * p.z + t[1][3],
                               t[2][0] * p.x + t[2][1] * p.y + t[2][2] * p.z + t[2][3]);
                lo = hlsl::min(lo, w);
                hi = hlsl::max(hi, w);
            }
            gpu::VirtualShadowChunk c{};
            c.centre = (lo + hi) * 0.5f;
            c.extent = (hi - lo) * 0.5f;
            c.instance = i | (cutout ? gpu::kVsmChunkCutout : 0u);
            c.triangles = (first << 7) | count;
            mChunks.push_back(c);
        }
    }
}

void VirtualShadowMaps::ReadStats()
{
    const u64 latency = mDevice.GetFramesInFlight() + 1;
    if (mReadbacks.empty() || mSubmitted < latency)
    {
        return;
    }
    const u64 serial = mSubmitted - latency;
    const Readback& r = mReadbacks[serial % mReadbacks.size()];
    if (r.frame == 0)
    {
        return;
    }
    const u32* c = static_cast<const u32*>(mDevice.GetMappedPointer(r.buffer));
    AIR_CHECK(c, "the virtual shadow maps' readback is not mapped");
    mStats.frame = r.frame;
    mStats.resets = r.resets;
    ReadVirtualShadowCounters(c, mLayout, mStats);
}

VirtualShadowMaps::Output VirtualShadowMaps::AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene,
                                                       const renderer::Blackboard& blackboard,
                                                       const gpu::CameraData& camera, u32 width, u32 height,
                                                       rdg::TextureRef depth, const air::gpu::SkyData& sky,
                                                       const RasterSettings& settings, bool clusterCutouts)
{
    namespace slots = renderer::slots;
    AIR_PROFILE_SCOPE("VirtualShadows.AddPasses");
    AIR_CHECK(scene.desc, "VirtualShadowMaps: the scene has no description");
    ReadStats();

    // The clusters' shadow cut (the coarser one PrimaryRaster's cascades draw).
    const std::optional<rdg::BufferRef> shadowList = blackboard.FindBuffer(slots::kClusterShadowDrawList);
    const std::optional<rdg::BufferRef> shadowCount = blackboard.FindBuffer(slots::kClusterShadowDrawCount);
    const std::optional<rdg::BufferRef> clusterGroups = blackboard.FindBuffer(slots::kClusterGroups);
    const std::optional<rdg::BufferRef> clusterSlots = blackboard.FindBuffer(slots::kClusterSlots);
    const std::optional<rdg::BufferRef> clusterGeometry = blackboard.FindBuffer(slots::kClusterGeometry);
    const u32 capacity = u32(blackboard.GetValue(slots::kClusterDrawCapacity, 0.0));
    const bool clusters = shadowList && shadowCount && clusterGroups && clusterSlots && clusterGeometry && capacity > 0;
    // The clusters' own spheres, per slot of their slot table (VirtualShadowShared.h): a cluster's group's sphere
    // is several times wider than the cluster, and took it into as many more pages to draw and to make dirty.
    const u32 slotCapacity = clusters ? u32(blackboard.GetValue(slots::kClusterSlotCapacity, 0.0)) : 0u;
    // The streamed instances that began or stopped casting this frame (slots::kClusterCasterChanges): the pages
    // under them become dirty (what vanished leaves no new cluster in the cut behind), and the cut is compared.
    const std::optional<rdg::BufferRef> casterChanges = blackboard.FindBuffer(slots::kClusterCasterChanges);
    const u32 casterChangeCount =
        clusters && casterChanges ? u32(blackboard.GetValue(slots::kClusterCasterChangeCount, 0.0)) : 0u;
    // The terrain's cut (docs/architecture.md §8.30, its camera cut, the cascades' too): a caster per slot, its node's
    // sphere, vertices and template read through its instance.
    const std::optional<rdg::BufferRef> terrainList = blackboard.FindBuffer(slots::kTerrainDrawList);
    const std::optional<rdg::BufferRef> terrainCount = blackboard.FindBuffer(slots::kTerrainDrawCount);
    const std::optional<rdg::BufferRef> terrainInfo = blackboard.FindBuffer(slots::kTerrainInfo);
    const std::optional<rdg::BufferRef> terrainVertices = blackboard.FindBuffer(slots::kTerrainVertices);
    const u32 terrainCapacity = u32(blackboard.GetValue(slots::kTerrainDrawCapacity, 0.0));
    const bool terrain = terrainList && terrainCount && terrainInfo && terrainVertices && terrainCapacity > 0;
    const u32 cutCapacity = (clusters ? capacity : 0u) + (terrain ? terrainCapacity : 0u); // both cuts' room

    // The cache's layout: its levels, pool, budget, and cluster bits (16 per cluster of the cut's room: a new
    // cluster whose two bits were both set last frame goes unseen, 0.3% of them).
    const u32 levels = gpu::kVsmMaxLevels;
    const u32 maxPages = gpu::kVsmTilesPerRow * (16384 / gpu::kVsmTileTexels);
    const u32 poolPages = std::clamp(settings.virtualShadowPages, 64u, maxPages);
    const u32 budget = std::clamp(settings.virtualShadowBudget, 16u, poolPages);
    const u32 bloomWords =
        cutCapacity > 0 ? u32(std::clamp<u64>(std::bit_ceil(u64(cutCapacity) * 16) / 32, 1u << 15, 1u << 22)) : 32u;
    const VirtualShadowLayout layout = VirtualShadowLayout::Make(levels, poolPages, budget, bloomWords);
    bool reset = false;
    bool clearAtlas = false;
    if (!mState.IsValid() || !(layout == mLayout))
    {
        Release();
        mLayout = layout;
        mState = mDevice.CreateBuffer(
            {.size = layout.bytes,
             .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopySrc,
             .debugName = "PathTracer.VirtualShadowState"});
        mAtlasWidth = gpu::kVsmTilesPerRow * gpu::kVsmTileTexels;
        mAtlasHeight = (poolPages + gpu::kVsmTilesPerRow - 1) / gpu::kVsmTilesPerRow * gpu::kVsmTileTexels;
        mAtlas = mDevice.CreateTexture({.format = rhi::Format::D32_FLOAT,
                                        .width = mAtlasWidth,
                                        .height = mAtlasHeight,
                                        .usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::ShaderResource,
                                        .debugName = "PathTracer.VirtualShadowAtlas"});
        mPairCapacity = kPairCapacity;
        mPairs = mDevice.CreateBuffer({.size = u64(mPairCapacity) * 8,
                                       .stride = 8,
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                       .debugName = "PathTracer.VirtualShadowPairs"});
        mArgs = mDevice.CreateBuffer({.size = gpu::kVsmArgsBytes,
                                      .usage = BufferUsage::UnorderedAccess | BufferUsage::Indirect,
                                      .debugName = "PathTracer.VirtualShadowArgs"});
        AIR_CHECK(mState.IsValid() && mAtlas.IsValid() && mPairs.IsValid() && mArgs.IsValid(),
                  "PathTracer: out of video memory for the virtual shadow maps");
        mStateAccess = Access::None;
        mAtlasAccess = Access::None;
        mPairsAccess = Access::None;
        mArgsAccess = Access::None;
        reset = true;
        clearAtlas = true;
    }
    if (slotCapacity != mBoundsCapacity)
    {
        if (mBounds.IsValid())
        {
            mDevice.DestroyBuffer(mBounds);
            mBounds = {};
        }
        mBoundsCapacity = slotCapacity;
        mBoundsAccess = Access::None;
        if (slotCapacity > 0)
        {
            mBounds = mDevice.CreateBuffer({.size = u64(slotCapacity) * 16,
                                            .stride = 16,
                                            .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                            .debugName = "PathTracer.VirtualShadowBounds"});
            AIR_CHECK(mBounds.IsValid(), "PathTracer: out of video memory for the virtual shadow maps' bounds");
        }
        reset = true; // clears them
    }
    if (mReadbacks.empty())
    {
        for (u32 i = 0; i < mDevice.GetFramesInFlight() + 2; ++i)
        {
            Readback r;
            r.buffer = mDevice.CreateBuffer({.size = gpu::kVsmCounterStats * 4,
                                             .usage = BufferUsage::CopyDst,
                                             .memory = rhi::MemoryLocation::Readback,
                                             .debugName = std::format("PathTracer.VirtualShadowReadback[{}]", i)});
            AIR_CHECK(r.buffer.IsValid(), "out of memory for the virtual shadow maps' readback");
            mReadbacks.push_back(r);
        }
    }

    UpdateChunks(*scene.desc, scene.version);
    // The chunks' boxes are in the description's coordinates, the GPU's positions relative to the render origin
    // (docs/architecture.md §8.29): uploaded again whenever the two part.
    const float3 chunkOffset = scene.DescriptionToGpu();
    if (!(chunkOffset == mChunkOffset))
    {
        mChunkOffset = chunkOffset;
        mChunksUploaded = false;
    }
    const u32 chunkCount = u32(mChunks.size());
    const u64 chunkBytes = std::max<u64>(u64(chunkCount) * sizeof(gpu::VirtualShadowChunk), 32);
    if (!mChunkBuffer.IsValid() || mChunkBytes < chunkBytes)
    {
        if (mChunkBuffer.IsValid())
        {
            mDevice.DestroyBuffer(mChunkBuffer);
        }
        mChunkBytes = chunkBytes;
        mChunkBuffer = mDevice.CreateBuffer({.size = chunkBytes,
                                             .stride = sizeof(gpu::VirtualShadowChunk),
                                             .usage = BufferUsage::ShaderResource | BufferUsage::CopyDst,
                                             .debugName = "PathTracer.VirtualShadowChunks"});
        AIR_CHECK(mChunkBuffer.IsValid(), "PathTracer: out of video memory for the virtual shadow maps' casters");
        mChunkAccess = Access::None;
        mChunksUploaded = false;
    }
    const bool cutouts =
        (clusters && clusterCutouts) || std::any_of(mChunks.begin(), mChunks.end(), [](const gpu::VirtualShadowChunk& c)
                                                    { return (c.instance & gpu::kVsmChunkCutout) != 0; });

    // Light space: across the sun, depth along it over the scene's extent (a metre more each way). Both are the
    // world's: the render origin (docs/architecture.md §8.29) moves the GPU's positions by whole steps, which are no
    // whole number of pages in every level, so the levels' grids are placed in the world's light space (double)
    // and the depths measured from the world's zero; a move leaves every page valid. The scene's box comes relative
    // to the render origin in floats, rounded again at each move: the range is kept while the box stays within it.
    const float3 toSun = hlsl::normalize(sky.sunDirection);
    float3 right;
    float3 up;
    VirtualShadowBasis(toSun, right, up);
    const renderer::WorldPosition& origin = scene.origin;
    const double originDepth = Dot(origin, toSun);
    double depthLo = 1e300;
    double depthHi = -1e300;
    for (u32 k = 0; k < 8; ++k)
    {
        const float3 corner((k & 1) ? scene.boundsMax.x : scene.boundsMin.x,
                            (k & 2) ? scene.boundsMax.y : scene.boundsMin.y,
                            (k & 4) ? scene.boundsMax.z : scene.boundsMin.z);
        depthLo = std::min(depthLo, Dot(corner, toSun) + originDepth);
        depthHi = std::max(depthHi, Dot(corner, toSun) + originDepth);
    }
    if (!(toSun == mDepthSun) || scene.version != mDepthVersion || scene.desc != mDepthDesc || depthLo < mDepthLo ||
        depthHi > mDepthHi || depthHi - depthLo + 2.0 < 0.5 * (mDepthHi - mDepthLo))
    {
        mDepthSun = toSun;
        mDepthVersion = scene.version;
        mDepthDesc = scene.desc;
        mDepthLo = depthLo - 1.0;
        mDepthHi = depthHi + 1.0;
    }
    const double depthRange = std::max(mDepthHi - mDepthLo, 1.0);

    // Every page starts again with another sun, scene or depth range, or after frames without the cache (its
    // pages missed what changed meanwhile, its cluster bits are not last frame's).
    std::vector<u32> key;
    AddKey(key, {toSun.x, toSun.y, toSun.z});
    AddKey(key, std::bit_cast<u64>(mDepthLo));
    AddKey(key, std::bit_cast<u64>(mDepthHi));
    AddKey(key, scene.version);
    AddKey(key, u64(reinterpret_cast<uintptr_t>(scene.desc)));
    const u64 deviceFrame = mDevice.GetFrameIndex();
    if (key != mKey || deviceFrame != mLastDeviceFrame + 1)
    {
        reset = true;
    }
    mKey = std::move(key);
    mLastDeviceFrame = deviceFrame;
    if (reset)
    {
        mFrame = 0;
        mPassFrames = 0;
        mCutKey.clear();
        mBloomParity = 0;
        ++mResets;
    }
    ++mFrame;
    // Where the camera was when each page was rendered (VirtualShadowPhysical::rendered: how far its casters' level
    // of detail may lie from a receiver) is relative to the render origin: it follows a move (kVsmModeShift).
    float3 shift(0.0f);
    if (!reset && !(origin == mPagesOrigin))
    {
        shift = (mPagesOrigin - origin).ToFloat();
    }
    mPagesOrigin = origin;
    const bool shifted = shift.x != 0.0f || shift.y != 0.0f || shift.z != 0.0f;

    // The shadow cut is compared with the last compared one where it may differ: the camera moved or turned, the
    // cut's errors (its scale under memory pressure) or the clusters' residency changed.
    const float3 eye = Xyz(camera.position);
    // How far casters and receivers may lie apart at a metre from the camera: the clusters' shadow cut and camera cut,
    // the terrain's cut in a kept page and its cut now.
    const float casterError = std::max(clusters ? float(blackboard.GetValue(slots::kClusterShadowError, 0.0)) : 0.0f,
                                       terrain ? float(blackboard.GetValue(slots::kTerrainShadowError, 0.0)) : 0.0f);
    bool compare = false;
    if (clusters || terrain)
    {
        std::vector<u32> cut;
        AddKey(cut, {eye.x, eye.y, eye.z, camera.forward.x, camera.forward.y, camera.forward.z, casterError});
        AddKey(cut, scene.geometryVersion);
        compare = reset || cut != mCutKey || casterChangeCount > 0;
        mCutKey = std::move(cut);
    }
    if (compare)
    {
        mBloomParity ^= 1;
    }

    // A frame that reads what a frame which found nothing to do read (counted from its first frame, read back a few
    // frames late) would find nothing either: it adds no passes, and the pages stay as they are. Only the camera's
    // jitter moves its depth meanwhile, by less than a pixel, which the marks' margin (kVsmMarkTexels) covers. The
    // dynamics' movers (leaves, balls) are no casters (their shadows are traced), so no page they could change is
    // kept; they only hide and uncover receivers, which read the pages their neighbours marked (the marks reach 19
    // texels, 9.5 - 19 pixels' footprints at the receiver's level and twice that at the next) and where those miss
    // one, a coarser level's or the sun's rays (kSunShadowUncovered): never a wrong page, at most a coarser one.
    std::vector<u32> frameKey;
    AddKey(frameKey, {camera.position.x, camera.position.y, camera.position.z, camera.position.w, camera.forward.x,
                      camera.forward.y, camera.forward.z, camera.forward.w, camera.right.x, camera.right.y,
                      camera.right.z, camera.up.x, camera.up.y, camera.up.z, casterError, sky.sunCosRadius,
                      settings.shadowFilterRadius, settings.virtualShadowLodBias, settings.virtualShadowCutTolerance});
    AddKey(frameKey, u64(width) | (u64(height) << 32));
    AddKey(frameKey, scene.geometryVersion);
    AddKey(frameKey, u64(settings.traceShadowEdges ? 1u : 0u) | (u64(budget) << 32));
    if (reset || frameKey != mFrameKey)
    {
        mFrameKey = std::move(frameKey);
        mSteadyFrom = mFrame;
    }
    const VirtualShadowStats& last = mStats;
    const bool idle = !reset && !compare && !shifted && casterChangeCount == 0 && last.frame >= mSteadyFrom &&
                      last.resets == mResets && last.rendered == 0 && last.deferred == 0 && last.invalidated == 0 &&
                      last.overflow == 0 && last.allocated == 0 && !last.pairOverflow;

    // The frame's data.
    const float tanHalf = camera.position.w;
    const float aspect = camera.forward.w;
    gpu::VirtualShadowData data{};
    data.right = float4(right, gpu::kVsmFinestTexel);
    data.up = float4(up, float(1.0 / depthRange));
    data.toSun = float4(toSun, float((Dot(eye, toSun) + originDepth - mDepthLo) / depthRange));
    data.anchor = float4(eye, 2.0f * tanHalf / float(height));
    data.cameraForward = float4(Xyz(camera.forward), kNearPlane);
    data.cameraRight = float4(Xyz(camera.right) * (tanHalf * aspect), settings.virtualShadowLodBias);
    data.cameraUp = float4(Xyz(camera.up) * tanHalf, 0.0f);
    layout.Describe(data, mBloomParity);
    data.state = mDevice.GetBindlessSRV(mState);
    data.atlas = mDevice.GetBindlessSRV(mAtlas);
    data.atlasTexelX = 1.0f / float(mAtlasWidth);
    data.atlasTexelY = 1.0f / float(mAtlasHeight);
    data.sunTanRadius = std::tan(std::acos(std::clamp(sky.sunCosRadius, -1.0f, 1.0f)));
    data.searchRadius = data.sunTanRadius * std::max(settings.shadowFilterRadius, 0.0f);
    data.casterError = casterError;
    data.searchLevel = gpu::VsmKernelLevel(data.searchRadius, gpu::kVsmFinestTexel, levels);
    data.traceEdges = settings.traceShadowEdges ? 1u : 0u;
    data.cutTolerance = std::max(settings.virtualShadowCutTolerance, 0.0f);
    data.frame = idle ? mPassFrames : mPassFrames + 1; // the passes' frame (VsmUpdate)
    gpu::VirtualShadowLevel windows[gpu::kVsmMaxLevels] = {};
    PlaceVirtualShadowLevels(Dot(eye, right) + Dot(origin, right), Dot(eye, up) + Dot(origin, up), levels, windows);
    const rdg::UploadAllocator::Allocation upload = graph.AllocateUpload(sizeof(data) + sizeof(windows), 16);
    std::memcpy(upload.cpu, &data, sizeof(data));
    std::memcpy(static_cast<u8*>(upload.cpu) + sizeof(data), windows, sizeof(windows));

    const rdg::BufferRef state = graph.ImportBuffer(mState, mStateAccess, Access::SRVCompute);
    mStateAccess = Access::SRVCompute;
    const rdg::TextureRef atlas = graph.ImportTexture(mAtlas, mAtlasAccess, Access::SRVCompute);
    mAtlasAccess = Access::SRVCompute;
    const rdg::BufferRef pairs = graph.ImportBuffer(mPairs, mPairsAccess, Access::SRVCompute);
    mPairsAccess = Access::SRVCompute;
    const rdg::BufferRef args = graph.ImportBuffer(mArgs, mArgsAccess, Access::IndirectArgs);
    mArgsAccess = Access::IndirectArgs;
    const rdg::BufferRef chunks = graph.ImportBuffer(mChunkBuffer, mChunkAccess, Access::SRVCompute);
    mChunkAccess = Access::SRVCompute;
    const bool tightBounds = mBounds.IsValid();
    const rdg::BufferRef bounds =
        tightBounds ? graph.ImportBuffer(mBounds, mBoundsAccess, Access::SRVCompute) : rdg::BufferRef{};
    mBoundsAccess = tightBounds ? Access::SRVCompute : Access::None;
    if (!mChunksUploaded && chunkCount > 0)
    {
        std::vector<gpu::VirtualShadowChunk> placed(mChunks);
        for (gpu::VirtualShadowChunk& c : placed)
        {
            c.centre = c.centre + chunkOffset;
        }
        graph.UploadToBuffer(chunks, 0, placed.data(), u64(chunkCount) * sizeof(gpu::VirtualShadowChunk));
    }
    mChunksUploaded = true;

    mStats.active = true;
    mStats.idle = idle;
    mStats.levels = levels;
    mStats.poolPages = poolPages;
    mStats.memoryBytes = layout.bytes + u64(mAtlasWidth) * mAtlasHeight * 4 + u64(mPairCapacity) * 8 + mChunkBytes +
                         u64(mBoundsCapacity) * 16;
    Output out;
    out.atlas = atlas;
    out.state = state;
    out.data = upload.srv;
    out.dataOffset = u32(upload.offset);
    if (idle)
    {
        return out;
    }

    gpu::VirtualShadowConstants base{};
    base.data = upload.srv;
    base.dataOffset = u32(upload.offset);
    base.pairs = air::gpu::kInvalidIndex;
    base.args = air::gpu::kInvalidIndex;
    ++mPassFrames;
    base.flags = compare ? gpu::kVsmFlagChanges : 0u;
    base.depth = air::gpu::kInvalidIndex;
    base.width = width;
    base.height = height;
    base.list = air::gpu::kInvalidIndex;
    base.listCount = air::gpu::kInvalidIndex;
    base.listCapacity = clusters ? capacity : 0u;
    base.instances = mDevice.GetBindlessSRV(scene.instances);
    base.slots = air::gpu::kInvalidIndex;
    base.groups = air::gpu::kInvalidIndex;
    base.chunks = air::gpu::kInvalidIndex;
    base.chunkCount = chunkCount;
    base.materials = mDevice.GetBindlessSRV(scene.materials);
    base.textureSets = mDevice.GetBindlessSRV(scene.textureSetTable);
    base.pairCapacity = mPairCapacity;
    base.casting = air::gpu::kInvalidIndex;
    base.bounds = air::gpu::kInvalidIndex;
    base.slotCapacity = mBoundsCapacity;
    base.shift = shift;
    base.terrain = air::gpu::kInvalidIndex;
    base.terrainCount = air::gpu::kInvalidIndex;
    base.terrainCapacity = terrain ? terrainCapacity : 0u;
    const rdg::BufferRef list = clusters ? *shadowList : rdg::BufferRef{};
    const rdg::BufferRef listCount = clusters ? *shadowCount : rdg::BufferRef{};
    const rdg::BufferRef groups = clusters ? *clusterGroups : rdg::BufferRef{};
    const rdg::BufferRef slotTable = clusters ? *clusterSlots : rdg::BufferRef{};
    const rdg::BufferRef geometry = clusters ? *clusterGeometry : rdg::BufferRef{};
    const rdg::BufferRef ground = terrain ? *terrainList : rdg::BufferRef{};
    const rdg::BufferRef groundCount = terrain ? *terrainCount : rdg::BufferRef{};
    const rdg::BufferRef groundInfo = terrain ? *terrainInfo : rdg::BufferRef{};
    const rdg::BufferRef groundVertices = terrain ? *terrainVertices : rdg::BufferRef{};
    // The cuts: the clusters' and the terrain's (whose info and vertices the shaders read through its instance).
    auto declareClusters = [=](rdg::PassBuilder& b)
    {
        if (clusters)
        {
            b.Read(list, Access::SRVCompute);
            b.Read(listCount, Access::SRVCompute);
            b.Read(groups, Access::SRVCompute);
            b.Read(slotTable, Access::SRVCompute);
        }
        if (terrain)
        {
            b.Read(ground, Access::SRVCompute);
            b.Read(groundCount, Access::SRVCompute);
            b.Read(groundInfo, Access::SRVCompute);
            b.Read(groundVertices, Access::SRVCompute);
        }
    };
    auto bindClusters = [=](rdg::PassContext& ctx, gpu::VirtualShadowConstants& c)
    {
        if (clusters)
        {
            c.list = ctx.SRV(list);
            c.listCount = ctx.SRV(listCount);
            c.groups = ctx.SRV(groups);
            c.slots = ctx.SRV(slotTable);
        }
        if (terrain)
        {
            c.terrain = ctx.SRV(ground);
            c.terrainCount = ctx.SRV(groundCount);
        }
    };
    // The clusters' bounds as the culling and the invalidation read them.
    auto declareBounds = [=](rdg::PassBuilder& b)
    {
        if (tightBounds)
        {
            b.Read(bounds, Access::SRVCompute);
        }
    };
    auto bindBounds = [=](rdg::PassContext& ctx, gpu::VirtualShadowConstants& c)
    {
        if (tightBounds)
        {
            c.bounds = ctx.SRV(bounds);
        }
    };
    const rhi::PipelineHandle pagesPipeline = mPages.Get(mDevice);
    // A pass of VirtualShadowPages.hlsl over `threads` indices.
    auto pagesPass = [&](const char* name, u32 mode, u64 threads, bool writesArgs, bool readsClusters)
    {
        graph.AddPass(
            name, rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Write(state, Access::UAVCompute);
                if (writesArgs)
                {
                    b.Write(args, Access::UAVCompute);
                }
                if (readsClusters)
                {
                    declareClusters(b);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.mode = mode;
                c.state = ctx.UAV(state);
                if (writesArgs)
                {
                    c.args = ctx.UAV(args);
                }
                if (readsClusters)
                {
                    bindClusters(ctx, c);
                }
                ctx.cmd.SetPipeline(pagesPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                DispatchThreads(ctx.cmd, threads);
            });
    };
    const u64 entries = u64(levels) * gpu::kVsmLevelEntries;
    const u64 neededWords = entries / 32;

    if (reset)
    {
        const rhi::PipelineHandle pipeline = pagesPipeline;
        const u64 threads = std::max<u64>({entries, poolPages, u64(bloomWords) * 2, mBoundsCapacity,
                                           gpu::kVsmCounterWords + gpu::kVsmHistogramWords});
        graph.AddPass(
            "PathTracer.VirtualShadowReset", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Write(state, Access::UAVCompute);
                if (tightBounds)
                {
                    b.Write(bounds, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.mode = gpu::kVsmModeReset;
                c.state = ctx.UAV(state);
                c.bounds = tightBounds ? ctx.UAV(bounds) : air::gpu::kInvalidIndex;
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                DispatchThreads(ctx.cmd, threads);
            });
    }
    if (shifted)
    {
        pagesPass("PathTracer.VirtualShadowShift", gpu::kVsmModeShift, poolPages, false, false);
    }
    // The pages the receivers need (and the frame's counters cleared, by its first group).
    {
        const rhi::PipelineHandle pipeline = mMark.Get(mDevice);
        graph.AddPass(
            "PathTracer.VirtualShadowMark", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(depth, Access::SRVCompute);
                b.Write(state, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.state = ctx.UAV(state);
                c.depth = ctx.SRV(depth);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });
    }
    // The cut's clusters' own spheres where their slots hold others (the cut and the slots change only in frames
    // that compare it), then its new clusters make the pages under them dirty.
    if (compare && tightBounds)
    {
        const rhi::PipelineHandle pipeline = mChanges.Get(mDevice);
        graph.AddPass(
            "PathTracer.VirtualShadowBounds", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                declareClusters(b);
                b.Read(geometry, Access::SRVCompute);
                b.Write(bounds, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.mode = gpu::kVsmChangesBounds;
                c.bounds = ctx.UAV(bounds);
                bindClusters(ctx, c);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                DispatchThreads(ctx.cmd, capacity);
            });
    }
    if (compare)
    {
        const rhi::PipelineHandle pipeline = mChanges.Get(mDevice);
        graph.AddPass(
            "PathTracer.VirtualShadowChanges", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                declareClusters(b);
                declareBounds(b);
                b.Write(state, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.mode = reset ? gpu::kVsmChangesFill : gpu::kVsmChangesCompare;
                c.state = ctx.UAV(state);
                bindClusters(ctx, c);
                bindBounds(ctx, c);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                DispatchThreads(ctx.cmd, cutCapacity); // the clusters' threads, then the terrain's
            });
    }
    if (casterChangeCount > 0 && !reset)
    {
        const rhi::PipelineHandle pipeline = mChanges.Get(mDevice);
        const rdg::BufferRef boxes = *casterChanges;
        graph.AddPass(
            "PathTracer.VirtualShadowCasting", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(boxes, Access::SRVCompute);
                b.Write(state, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.mode = gpu::kVsmChangesCasting;
                c.state = ctx.UAV(state);
                c.casting = ctx.SRV(boxes);
                c.castingCount = casterChangeCount;
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                DispatchThreads(ctx.cmd, casterChangeCount);
            });
    }
    pagesPass("PathTracer.VirtualShadowUpdate", gpu::kVsmModeUpdate, entries, false, false);
    pagesPass("PathTracer.VirtualShadowEvict", gpu::kVsmModeEvict, poolPages, false, false);
    pagesPass("PathTracer.VirtualShadowAllocate", gpu::kVsmModeAllocate, entries, false, false);
    pagesPass("PathTracer.VirtualShadowArgs", gpu::kVsmModeArgs, 1, true, true);

    // The casters into pairs with the pages to render they cover.
    {
        const rhi::PipelineHandle pipeline = mCull.Get(mDevice);
        graph.AddPass(
            "PathTracer.VirtualShadowCull", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                declareClusters(b);
                declareBounds(b);
                b.Read(chunks, Access::SRVCompute);
                b.Read(args, Access::IndirectArgs);
                b.Write(state, Access::UAVCompute);
                b.Write(pairs, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.state = ctx.UAV(state);
                c.pairs = ctx.UAV(pairs);
                c.chunks = ctx.SRV(chunks);
                bindClusters(ctx, c);
                bindBounds(ctx, c);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchIndirect(ctx.Get(args), gpu::kVsmArgsCull);
            });
    }
    pagesPass("PathTracer.VirtualShadowDrawArgs", gpu::kVsmModeDrawArgs, 1, true, false);

    // The tiles to render cleared, then the pairs drawn into them.
    {
        const rhi::PipelineHandle clearPipeline = mClear.Get(mDevice);
        const rhi::PipelineHandle drawPipeline = mDraw.Get(mDevice);
        const rhi::PipelineHandle cutoutPipeline = mDrawCutout.Get(mDevice);
        graph.AddPass(
            "PathTracer.VirtualShadowRender", rdg::PassFlags::Raster,
            [&](rdg::PassBuilder& b)
            {
                b.Write(atlas, Access::DepthWrite);
                b.Read(state, Access::SRVCompute);
                b.Read(pairs, Access::SRVCompute);
                b.Read(args, Access::IndirectArgs);
                b.Read(chunks, Access::SRVCompute);
                if (clusters)
                {
                    // Only the mesh shaders read the slots and the geometry pool (the cutout test takes what they hand
                    // it): the compute state, which DirectStorage's writes into the pool do not race with (§8.33).
                    b.Read(list, Access::SRVCompute);
                    b.Read(listCount, Access::SRVCompute);
                    b.Read(groups, Access::SRVCompute);
                    b.Read(slotTable, Access::SRVCompute);
                    b.Read(geometry, Access::SRVCompute);
                }
                if (terrain)
                {
                    b.Read(ground, Access::SRVCompute);
                    b.Read(groundCount, Access::SRVCompute);
                    b.Read(groundInfo, Access::SRVCompute);
                    b.Read(groundVertices, Access::SRVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                rhi::RenderingDesc targets;
                targets.depth = ctx.Get(atlas);
                targets.clearDepth = clearAtlas; // a new atlas: every texel defined once
                targets.depthClear = 0.0f;
                ctx.cmd.BeginRendering(targets);
                gpu::VirtualShadowConstants c = base;
                c.state = ctx.SRV(state);
                c.pairs = ctx.SRV(pairs);
                c.chunks = ctx.SRV(chunks);
                bindClusters(ctx, c);
                const rhi::BufferHandle argsBuffer = ctx.Get(args);
                ctx.cmd.SetPipeline(clearPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchMeshIndirect(argsBuffer, gpu::kVsmArgsClear);
                ctx.cmd.SetPipeline(drawPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchMeshIndirect(argsBuffer, gpu::kVsmArgsDraw);
                if (cutouts)
                {
                    ctx.cmd.SetPipeline(cutoutPipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.DispatchMeshIndirect(argsBuffer, gpu::kVsmArgsDrawCutout);
                }
                ctx.cmd.EndRendering();
            });
    }
    pagesPass("PathTracer.VirtualShadowFinish", gpu::kVsmModeFinish,
              std::max<u64>({budget, neededWords, compare ? bloomWords : 0u}), false, false);

    // The counters, read back a few frames later (ReadStats).
    {
        Readback& r = mReadbacks[mSubmitted % mReadbacks.size()];
        const rdg::BufferRef readback = graph.ImportBuffer(r.buffer, r.access, Access::CopyDst);
        r.access = Access::CopyDst;
        graph.AddPass(
            "PathTracer.VirtualShadowReadback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(state, Access::CopySrc);
                b.Write(readback, Access::CopyDst);
            },
            [state, readback](rdg::PassContext& ctx)
            { ctx.cmd.CopyBuffer(ctx.Get(readback), 0, ctx.Get(state), 0, gpu::kVsmCounterStats * 4); });
        r.frame = mFrame;
        r.resets = mResets;
        ++mSubmitted;
    }

    return out;
}

VirtualShadowStats VirtualShadowMaps::GetStats() const
{
    VirtualShadowStats s = mStats;
    s.active = s.active && mLastDeviceFrame + 1 >= mDevice.GetFrameIndex();
    return s;
}

void VirtualShadowMaps::DeclareReads(rdg::PassBuilder& builder, const Output& output)
{
    builder.Read(output.atlas, Access::SRVCompute);
    builder.Read(output.state, Access::SRVCompute);
}

} // namespace air::pt
