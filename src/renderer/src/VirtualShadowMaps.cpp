#include "air/renderer/VirtualShadowMaps.h"

#include "air/core/Assert.h"
#include "air/core/Profiler.h"
#include "air/renderer/Glass.h"

#include "air/renderer/shader/VirtualShadowReceivers.hlsli"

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
// Groups of particles that ask for pages in a frame at most (VirtualShadow.MarkParticles), 65,536 of them, and how
// often they do under a camera that stands while nothing else asks: every so many frames.
constexpr u32 kParticleGroups = 1024;
constexpr u32 kParticleFrames = 4;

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

// A cache key's words: floats by their bits (a NaN still equals itself), 64-bit values in halves. Room for the longest
// key (the frame's, 25 words) in every vector the keys are made in.
constexpr size_t kKeyWords = 32;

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
        const double half = 0.5 * gpu::kVsmLevelPages;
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
    for (rhi::BufferHandle b : {mChunkBuffer, mPlaces})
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
    for (renderer::LazyComputePipeline* p : {&mPages, &mMark, &mMarkParticles, &mChanges, &mCull})
    {
        p->Destroy(mDevice);
    }
    for (auto* p : GraphicsPipelines())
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
}

void VirtualShadowMaps::Initialize(const std::filesystem::path& shaderDir)
{
    constexpr u32 kPush = sizeof(gpu::VirtualShadowConstants);
    mPages.Load(mDevice, shaderDir, "VirtualShadowPages.cs", "VirtualShadow.Pages", kPush);
    mMark.Load(mDevice, shaderDir, "VirtualShadowMark.cs", "VirtualShadow.Mark", kPush);
    mMarkParticles.Load(mDevice, shaderDir, "VirtualShadowMarkParticles.cs", "VirtualShadow.MarkParticles", kPush);
    mChanges.Load(mDevice, shaderDir, "VirtualShadowChanges.cs", "VirtualShadow.Changes", kPush);
    mCull.Load(mDevice, shaderDir, "VirtualShadowCull.cs", "VirtualShadow.Cull", kPush);
    rhi::GraphicsPipelineDesc tiles;
    tiles.depthFormat = rhi::Format::D32_FLOAT;
    tiles.depthClip = false; // casters beyond the scene's depth range are clamped onto its ends and still cast
    tiles.pushConstantBytes = kPush;
    tiles.debugName = "VirtualShadow.Draw";
    mDraw.Load(mDevice, shaderDir, tiles, "VirtualShadowDraw.ms", "");
    tiles.debugName = "VirtualShadow.DrawCutout";
    mDrawCutout.Load(mDevice, shaderDir, tiles, "VirtualShadowDrawCutout.ms", "VirtualShadowCutout.ps");
    // The tiles to render cleared to the farthest depth: every texel written, whatever it held.
    tiles.depthCompare = rhi::CompareOp::Always;
    tiles.debugName = "VirtualShadow.Clear";
    mClear.Load(mDevice, shaderDir, tiles, "VirtualShadowClear.ms", "");
}

u32 VirtualShadowMaps::PrewarmGraphics()
{
    const auto pipelines = GraphicsPipelines();
    const auto prepare = [this](renderer::LazyGraphicsPipeline* p) { return p->Create(mDevice); };
    return std::ranges::all_of(pipelines, prepare) ? u32(pipelines.size()) : 0;
}

bool VirtualShadowMaps::IsAvailable() const
{
    return mDevice.GetCapabilities().meshShaders && mPages.IsAvailable() && mMark.IsAvailable() &&
           mMarkParticles.IsAvailable() && mChanges.IsAvailable() && mCull.IsAvailable() && mClear.IsAvailable() &&
           mDraw.IsAvailable() && mDrawCutout.IsAvailable();
}

bool VirtualShadowMaps::Create()
{
    // What the GPU goes by: the lists and arguments, and the counters, which the first group of mMark clears. The
    // others only mark pages, or draw into them.
    return IsAvailable() && renderer::CreatePipelines(mDevice, mPages, mMark, mCull);
}

void VirtualShadowDepths::Follow(double boxLo, double boxHi, bool begin)
{
    const double size = boxHi - boxLo;
    if (begin || size + 2.0 < 0.5 * (box + 2.0))
    {
        lo = boxLo - 1.0;
        hi = boxHi + 1.0;
        box = size;
    }
    else if (boxLo < lo || boxHi > hi)
    {
        const double room = std::max(64.0, 0.5 * size);
        lo = boxLo < lo ? boxLo - room : lo;
        hi = boxHi > hi ? boxHi + room : hi;
        box = size;
    }
}

namespace
{

// Whether an instance is worn by a particle that flutters (a leaf).
bool IsPlate(const renderer::SceneDesc& desc, u32 instance)
{
    if (!desc.IsBody(instance))
    {
        return false;
    }
    return std::ranges::any_of(
        desc.particles.emitters,
        [&](const renderer::ParticleEmitter& e)
        {
            if (e.look != renderer::ParticleLook::Mesh || e.body != renderer::ParticleBody::Plate)
            {
                return false;
            }
            if (e.instanceCount > 0) // which the description placed
            {
                return instance >= e.firstInstance && instance - e.firstInstance < e.instanceCount;
            }
            return std::ranges::any_of(e.meshes, [&](const renderer::ParticleMesh& m)
                                       { return m.mesh == desc.instances[instance].mesh; });
        });
}

} // namespace

bool CastsVirtualShadow(const renderer::SceneDesc& desc, u32 instance, bool movers, bool omitPanes)
{
    if (desc.IsDynamic(instance) && (!movers || IsPlate(desc, instance)))
    {
        return false;
    }
    return !omitPanes || !renderer::IsLayerPane(desc.materials[desc.instances[instance].material]);
}

void VirtualShadowMaps::UpdateChunks(const renderer::GpuScene& scene, const Use& use)
{
    const renderer::SceneDesc& desc = *scene.desc;
    if (scene.serial == mChunksScene && scene.version == mChunksVersion && use.movers == mChunksMovers &&
        use.omitPanes == mChunksOmitPanes)
    {
        return;
    }
    AIR_PROFILE_SCOPE("VirtualShadows.Chunks");
    mChunksScene = scene.serial;
    mChunksVersion = scene.version;
    mChunksMovers = use.movers;
    mChunksOmitPanes = use.omitPanes;
    mChunksUploaded = false;
    mChunks.clear();
    mChunksMove = false;
    for (u32 i = 0; i < u32(desc.instances.size()); ++i)
    {
        const renderer::Instance& instance = desc.instances[i];
        const renderer::Mesh& mesh = desc.meshes[instance.mesh];
        const u32 triangles = u32(mesh.indices.size() / 3);
        const bool moving = desc.IsDynamic(i);
        if (triangles == 0 || !CastsVirtualShadow(desc, i, use.movers, use.omitPanes))
        {
            continue;
        }
        mChunksMove = mChunksMove || moving;
        // A skinned mesh's triangles go where its joints take them: the frame's data bounds them (VsmPlaceOf).
        const auto posed =
            moving ? std::ranges::find(scene.posedInstances, i, &renderer::GpuScene::PosedInstance::instance)
                   : scene.posedInstances.end();
        const bool skinned = posed != scene.posedInstances.end();
        const bool cutout = desc.materials[instance.material].IsCutout() ||
                            desc.materials[instance.material].plantCards != renderer::kNoPlantCards;
        const float(&t)[3][4] = instance.transform;
        for (u32 first = 0; first < triangles; first += gpu::kVsmChunkTriangles)
        {
            const u32 count = std::min(gpu::kVsmChunkTriangles, triangles - first);
            float3 lo(1e30f);
            float3 hi(-1e30f);
            for (u32 k = first * 3; k < (first + count) * 3; ++k)
            {
                const float3 p = mesh.vertices[mesh.indices[k]].position;
                if (moving) // placed on the GPU, which knows where it is
                {
                    lo = hlsl::min(lo, p);
                    hi = hlsl::max(hi, p);
                    continue;
                }
                const float3 w(t[0][0] * p.x + t[0][1] * p.y + t[0][2] * p.z + t[0][3],
                               t[1][0] * p.x + t[1][1] * p.y + t[1][2] * p.z + t[1][3],
                               t[2][0] * p.x + t[2][1] * p.y + t[2][2] * p.z + t[2][3]);
                lo = hlsl::min(lo, w);
                hi = hlsl::max(hi, w);
            }
            gpu::VirtualShadowChunk c{};
            c.centre = skinned ? float3(float(posed - scene.posedInstances.begin()), 0.0f, 0.0f) : (lo + hi) * 0.5f;
            c.extent = (hi - lo) * 0.5f;
            c.instance = i | (cutout ? gpu::kVsmChunkCutout : 0u) | (moving ? gpu::kVsmChunkMoving : 0u) |
                         (skinned ? gpu::kVsmChunkSkinned : 0u);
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
                                                       const VirtualShadowSettings& settings, bool clusterCutouts,
                                                       const Use& use)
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
    // The clusters' own spheres, per slot of their slot table (slots::kClusterSlotSpheres, written with the slot): a
    // cluster's group's sphere is several times wider than the cluster, and took it into as many more pages to draw and
    // to make dirty.
    const std::optional<rdg::BufferRef> clusterSpheres =
        clusters ? blackboard.FindBuffer(slots::kClusterSlotSpheres) : std::nullopt;
    const u32 slotCapacity = clusterSpheres ? u32(blackboard.GetValue(slots::kClusterSlotCapacity, 0.0)) : 0u;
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
    const u32 poolPages = std::clamp(settings.pages, 64u, maxPages);
    const u32 budget = std::clamp(settings.budget, 16u, poolPages);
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
             .debugName = "VirtualShadow.State"});
        mAtlasWidth = gpu::kVsmTilesPerRow * gpu::kVsmTileTexels;
        mAtlasHeight = (poolPages + gpu::kVsmTilesPerRow - 1) / gpu::kVsmTilesPerRow * gpu::kVsmTileTexels;
        mAtlas = mDevice.CreateTexture({.format = rhi::Format::D32_FLOAT,
                                        .width = mAtlasWidth,
                                        .height = mAtlasHeight,
                                        .usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::ShaderResource,
                                        .debugName = "VirtualShadow.Atlas"});
        mPairCapacity = kPairCapacity;
        mPairs = mDevice.CreateBuffer({.size = u64(mPairCapacity) * 8,
                                       .stride = 8,
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                       .debugName = "VirtualShadow.Pairs"});
        mArgs = mDevice.CreateBuffer({.size = gpu::kVsmArgsBytes,
                                      .usage = BufferUsage::UnorderedAccess | BufferUsage::Indirect,
                                      .debugName = "VirtualShadow.Args"});
        AIR_CHECK(mState.IsValid() && mAtlas.IsValid() && mPairs.IsValid() && mArgs.IsValid(),
                  "VirtualShadowMaps: out of video memory for the virtual shadow maps");
        mStateAccess = Access::None;
        mAtlasAccess = Access::None;
        mPairsAccess = Access::None;
        mArgsAccess = Access::None;
        reset = true;
        clearAtlas = true;
    }
    if (mReadbacks.empty())
    {
        for (u32 i = 0; i < mDevice.GetFramesInFlight() + 2; ++i)
        {
            Readback r;
            r.buffer = mDevice.CreateBuffer({.size = gpu::kVsmCounterStats * 4,
                                             .usage = BufferUsage::CopyDst,
                                             .memory = rhi::MemoryLocation::Readback,
                                             .debugName = std::format("VirtualShadow.Readback[{}]", i)});
            AIR_CHECK(r.buffer.IsValid(), "out of memory for the virtual shadow maps' readback");
            mReadbacks.push_back(r);
        }
    }

    UpdateChunks(scene, use);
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
                                             .debugName = "VirtualShadow.Chunks"});
        AIR_CHECK(mChunkBuffer.IsValid(),
                  "VirtualShadowMaps: out of video memory for the virtual shadow maps' casters");
        mChunkAccess = Access::None;
        mChunksUploaded = false;
    }
    const bool cutouts =
        (clusters && clusterCutouts) || std::any_of(mChunks.begin(), mChunks.end(), [](const gpu::VirtualShadowChunk& c)
                                                    { return (c.instance & gpu::kVsmChunkCutout) != 0; });

    // Light space: across the sun, depth along it over the scene's extent (VirtualShadowDepths). Both are the
    // world's: the render origin (docs/architecture.md §8.29) moves the GPU's positions by whole steps, which are no
    // whole number of pages in every level, so the levels' grids are placed in the world's light space (double)
    // and the depths measured from the world's zero; a move leaves every page valid. The boxes of the scene and of
    // where its movers came are relative to the render origin in floats, rounded again at each move: the range is kept
    // while they stay within it.
    const float3 toSun = hlsl::normalize(sky.sunDirection);
    float3 right;
    float3 up;
    VirtualShadowBasis(toSun, right, up);
    const renderer::WorldPosition& origin = scene.origin;
    const double originDepth = Dot(origin, toSun);
    double depthLo = 1e300;
    double depthHi = -1e300;
    const std::pair<float3, float3> boxes[] = {{scene.boundsMin, scene.boundsMax}, {scene.moversMin, scene.moversMax}};
    for (const auto& [lo, hi] : boxes)
    {
        for (u32 k = 0; k < 8 && lo.x <= hi.x; ++k)
        {
            const float3 corner((k & 1) ? hi.x : lo.x, (k & 2) ? hi.y : lo.y, (k & 4) ? hi.z : lo.z);
            depthLo = std::min(depthLo, Dot(corner, toSun) + originDepth);
            depthHi = std::max(depthHi, Dot(corner, toSun) + originDepth);
        }
    }
    mDepths.Follow(depthLo, depthHi,
                   !(toSun == mDepthSun) || scene.version != mDepthVersion || scene.serial != mDepthScene);
    mDepthSun = toSun;
    mDepthVersion = scene.version;
    mDepthScene = scene.serial;
    const double depthRange = std::max(mDepths.hi - mDepths.lo, 1.0);

    // Every page starts again with another sun, scene, depth range or kind of casters, or after frames without the
    // cache (its pages missed what changed meanwhile, its cluster bits are not last frame's).
    std::vector<u32>& key = mScratchKey;
    key.clear();
    key.reserve(kKeyWords);
    AddKey(key, {toSun.x, toSun.y, toSun.z});
    AddKey(key, std::bit_cast<u64>(mDepths.lo));
    AddKey(key, std::bit_cast<u64>(mDepths.hi));
    AddKey(key, scene.version);
    AddKey(key, scene.serial); // (not its description's address: the next scene may have it)
    AddKey(key, u64((use.movers ? 1u : 0u) | (use.omitPanes ? 2u : 0u)));
    const u64 deviceFrame = mDevice.GetFrameIndex();
    if (key != mKey || deviceFrame != mLastDeviceFrame + 1)
    {
        reset = true;
    }
    mKey.swap(key);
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
    // Whether what moves and casts may stand elsewhere than the pages show it (VirtualShadow.Moving finds out).
    const bool moving = mChunksMove && (reset || shifted || scene.castersVersion != mCastersVersion);
    mCastersVersion = scene.castersVersion;
    const u64 placesBytes = u64(chunkCount) * sizeof(gpu::VirtualShadowPlace);
    if (mChunksMove && (!mPlaces.IsValid() || mPlacesBytes < placesBytes)) // (other chunks: the pages began again)
    {
        if (mPlaces.IsValid())
        {
            mDevice.DestroyBuffer(mPlaces);
        }
        mPlacesBytes = placesBytes;
        mPlaces = mDevice.CreateBuffer({.size = placesBytes,
                                        .stride = sizeof(gpu::VirtualShadowPlace),
                                        .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                        .debugName = "VirtualShadow.Places"});
        AIR_CHECK(mPlaces.IsValid(),
                  "VirtualShadowMaps: out of video memory for the virtual shadow maps' moving casters");
        mPlacesAccess = Access::None;
    }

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
        std::vector<u32>& cut = mScratchKey;
        cut.clear();
        cut.reserve(kKeyWords);
        AddKey(cut, {eye.x, eye.y, eye.z, camera.forward.x, camera.forward.y, camera.forward.z, casterError});
        AddKey(cut, scene.geometryVersion);
        compare = reset || cut != mCutKey || casterChangeCount > 0;
        mCutKey.swap(cut);
    }
    if (compare)
    {
        mBloomParity ^= 1;
    }

    // A frame that reads what a frame which found nothing to do read (counted from its first frame, read back a few
    // frames late) would find nothing either: it adds no passes, and the pages stay as they are. Only the camera's
    // jitter moves its depth meanwhile, by less than a pixel, which the marks' margin (kVsmMarkTexels) covers. Where
    // movers cast (Use::movers) the frames in which they stand are idle too. Without, they are no casters (their
    // shadows are traced), so no page they could change is kept; they only hide and uncover receivers, which read the
    // pages their neighbours marked (the marks reach 19 texels, 9.5 - 19 pixels' footprints at the receiver's level and
    // twice that at the next) and where those miss one, a coarser level's or the sun's rays (kSunShadowUncovered):
    // never a wrong page, at most a coarser one.
    const u32 receivers =
        (use.grassReads ? 0u : gpu::kVsmFlagSkipGrass) | (use.othersRead ? 0u : gpu::kVsmFlagSkipOthers);
    std::vector<u32>& frameKey = mScratchKey;
    frameKey.clear();
    frameKey.reserve(kKeyWords);
    AddKey(frameKey, {camera.position.x, camera.position.y, camera.position.z, camera.position.w, camera.forward.x,
                      camera.forward.y, camera.forward.z, camera.forward.w, camera.right.x, camera.right.y,
                      camera.right.z, camera.up.x, camera.up.y, camera.up.z, casterError, sky.sunCosRadius,
                      settings.filterRadius, settings.lodBias, settings.cutTolerance});
    AddKey(frameKey, u64(width) | (u64(height) << 32));
    AddKey(frameKey, scene.geometryVersion);
    AddKey(frameKey, mChunksMove ? scene.castersVersion : 0);
    AddKey(frameKey,
           u64((settings.traceEdges ? 1u : 0u) | receivers | (use.grass.IsValid() ? 8u : 0u)) | (u64(budget) << 32));
    if (reset || frameKey != mFrameKey)
    {
        mFrameKey.swap(frameKey);
        mSteadyFrom = mFrame;
    }
    // What particles read changes as they fly, also under a camera that stands: now and then they ask again (they cross
    // a page, 128 texels a quarter of their size or more, in many frames).
    const std::optional<rdg::BufferRef> particles =
        use.particles && scene.particles.runCount > 0 ? blackboard.FindBuffer(slots::kParticleStates) : std::nullopt;
    const bool asked = particles && mFrame % kParticleFrames == 0;
    const VirtualShadowStats& last = mStats;
    const bool idle = !reset && !compare && !moving && !shifted && !asked && casterChangeCount == 0 &&
                      last.frame >= mSteadyFrom && last.resets == mResets && last.rendered == 0 && last.deferred == 0 &&
                      last.invalidated == 0 && last.overflow == 0 && last.allocated == 0 && !last.pairOverflow;

    // The frame's data.
    const float tanHalf = camera.position.w;
    const float aspect = camera.forward.w;
    gpu::VirtualShadowData data{};
    data.right = float4(right, gpu::kVsmFinestTexel);
    data.up = float4(up, float(1.0 / depthRange));
    data.toSun = float4(toSun, float((Dot(eye, toSun) + originDepth - mDepths.lo) / depthRange));
    data.anchor = float4(eye, 2.0f * tanHalf / float(height));
    data.cameraForward = float4(Xyz(camera.forward), kNearPlane);
    data.cameraRight = float4(Xyz(camera.right) * (tanHalf * aspect), settings.lodBias);
    data.cameraUp = float4(Xyz(camera.up) * tanHalf, 0.0f);
    layout.Describe(data, mBloomParity);
    data.state = mDevice.GetBindlessSRV(mState);
    data.atlas = mDevice.GetBindlessSRV(mAtlas);
    data.atlasTexelX = 1.0f / float(mAtlasWidth);
    data.atlasTexelY = 1.0f / float(mAtlasHeight);
    data.sunTanRadius = std::tan(std::acos(std::clamp(sky.sunCosRadius, -1.0f, 1.0f)));
    data.searchRadius = data.sunTanRadius * std::max(settings.filterRadius, 0.0f);
    data.casterError = casterError;
    data.searchLevel = gpu::VsmKernelLevel(data.searchRadius, gpu::kVsmFinestTexel, levels);
    data.traceEdges = settings.traceEdges ? 1u : 0u;
    data.cutTolerance = std::max(settings.cutTolerance, 0.0f);
    data.frame = idle ? mPassFrames : mPassFrames + 1; // the passes' frame (VsmUpdate)
    gpu::VirtualShadowLevel windows[gpu::kVsmMaxLevels] = {};
    PlaceVirtualShadowLevels(Dot(eye, right) + Dot(origin, right), Dot(eye, up) + Dot(origin, up), levels, windows);
    static_assert(gpu::kVsmPosesOffset == sizeof(data) + sizeof(windows));
    const size_t poses = mChunksMove ? scene.posedInstances.size() : 0;
    const rdg::UploadAllocator::Allocation upload =
        graph.AllocateUpload(gpu::kVsmPosesOffset + poses * sizeof(gpu::VirtualShadowPlace), 16);
    std::memcpy(upload.cpu, &data, sizeof(data));
    std::memcpy(static_cast<u8*>(upload.cpu) + sizeof(data), windows, sizeof(windows));
    for (size_t i = 0; i < poses; ++i)
    {
        const renderer::GpuScene::PosedInstance& posed = scene.posedInstances[i];
        const gpu::VirtualShadowPlace place{
            .centre = Xyz(posed.sphere), .radius = posed.sphere.w, .turn = posed.pose, .pad0 = 0, .pad1 = 0, .pad2 = 0};
        std::memcpy(static_cast<u8*>(upload.cpu) + gpu::kVsmPosesOffset + i * sizeof(place), &place, sizeof(place));
    }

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
    const bool tightBounds = slotCapacity > 0;
    const rdg::BufferRef bounds = tightBounds ? *clusterSpheres : rdg::BufferRef{};
    if (!mChunksUploaded && chunkCount > 0)
    {
        std::vector<gpu::VirtualShadowChunk> placed(mChunks);
        for (gpu::VirtualShadowChunk& c : placed)
        {
            // (An instance that moves is placed by its transform, relative to the render origin already.)
            c.centre = (c.instance & gpu::kVsmChunkMoving) != 0 ? c.centre : c.centre + chunkOffset;
        }
        graph.UploadToBuffer(chunks, 0, placed.data(), u64(chunkCount) * sizeof(gpu::VirtualShadowChunk));
    }
    mChunksUploaded = true;

    mStats.active = true;
    mStats.idle = idle;
    mStats.levels = levels;
    mStats.poolPages = poolPages;
    mStats.meshCasters = chunkCount;
    mStats.memoryBytes =
        layout.bytes + u64(mAtlasWidth) * mAtlasHeight * 4 + u64(mPairCapacity) * 8 + mChunkBytes + mPlacesBytes;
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
    base.flags = (compare ? gpu::kVsmFlagChanges : 0u) | receivers;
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
    base.slotCapacity = slotCapacity;
    base.shift = shift;
    base.terrain = air::gpu::kInvalidIndex;
    base.terrainCount = air::gpu::kInvalidIndex;
    base.terrainCapacity = terrain ? terrainCapacity : 0u;
    base.receivers = air::gpu::kInvalidIndex;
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
        const u64 threads =
            std::max<u64>({entries, poolPages, u64(bloomWords) * 2, gpu::kVsmCounterWords + gpu::kVsmHistogramWords});
        graph.AddPass(
            "VirtualShadow.Reset", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b) { b.Write(state, Access::UAVCompute); },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.mode = gpu::kVsmModeReset;
                c.state = ctx.UAV(state);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                DispatchThreads(ctx.cmd, threads);
            });
    }
    if (shifted)
    {
        pagesPass("VirtualShadow.Shift", gpu::kVsmModeShift, poolPages, false, false);
    }
    // The pages the receivers need (and the frame's counters cleared, by its first group).
    {
        const rhi::PipelineHandle pipeline = mMark.Get(mDevice);
        const rdg::TextureRef records = use.grass;
        graph.AddPass(
            "VirtualShadow.Mark", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(depth, Access::SRVCompute);
                if (records.IsValid())
                {
                    b.Read(records, Access::SRVCompute);
                }
                b.Write(state, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.state = ctx.UAV(state);
                c.depth = ctx.SRV(depth);
                c.receivers = records.IsValid() ? ctx.SRV(records) : air::gpu::kInvalidIndex;
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });
    }
    if (particles)
    {
        const std::optional<rdg::BufferRef> curves = blackboard.FindBuffer(slots::kParticleCurves);
        AIR_CHECK(curves, "VirtualShadow.MarkParticles: the frame's particles came without their curves");
        const rhi::PipelineHandle pipeline = mMarkParticles.Get(mDevice);
        const renderer::ParticleView view = scene.particles;
        const u32 turns = (view.groups + kParticleGroups - 1) / kParticleGroups;
        const u32 asking = (view.groups + turns - 1) / turns;
        graph.AddPass(
            "VirtualShadow.MarkParticles", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(*particles, Access::SRVCompute);
                b.Read(*curves, Access::SRVCompute);
                b.Write(state, Access::UAVCompute);
            },
            [=, states = *particles](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.state = ctx.UAV(state);
                c.list = ctx.SRV(states);
                c.listCount = view.frameData;
                c.listCapacity = view.frameOffset;
                c.chunks = view.firstRun;
                c.chunkCount = view.runCount;
                c.width = view.groups;
                c.height = turns;
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(std::min(asking, air::gpu::kParticleGroupsWide),
                                 (asking + air::gpu::kParticleGroupsWide - 1) / air::gpu::kParticleGroupsWide, 1);
            });
    }
    // The cut's new clusters make the pages under them dirty.
    if (compare)
    {
        const rhi::PipelineHandle pipeline = mChanges.Get(mDevice);
        graph.AddPass(
            "VirtualShadow.Changes", rdg::PassFlags::Compute,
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
            "VirtualShadow.Casting", rdg::PassFlags::Compute,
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
    if (moving)
    {
        const rhi::PipelineHandle pipeline = mChanges.Get(mDevice);
        const rdg::BufferRef places = graph.ImportBuffer(mPlaces, mPlacesAccess, Access::UAVCompute);
        mPlacesAccess = Access::UAVCompute;
        graph.AddPass(
            "VirtualShadow.Moving", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(chunks, Access::SRVCompute);
                b.Write(places, Access::UAVCompute);
                b.Write(state, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::VirtualShadowConstants c = base;
                c.mode = reset ? gpu::kVsmChangesPlace : gpu::kVsmChangesMoving;
                c.state = ctx.UAV(state);
                c.chunks = ctx.SRV(chunks);
                c.casting = ctx.UAV(places);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                DispatchThreads(ctx.cmd, chunkCount);
            });
    }
    pagesPass("VirtualShadow.Update", gpu::kVsmModeUpdate, entries, false, false);
    pagesPass("VirtualShadow.Evict", gpu::kVsmModeEvict, poolPages, false, false);
    pagesPass("VirtualShadow.Allocate", gpu::kVsmModeAllocate, entries, false, false);
    pagesPass("VirtualShadow.Args", gpu::kVsmModeArgs, 1, true, true);

    // The casters into pairs with the pages to render they cover.
    {
        const rhi::PipelineHandle pipeline = mCull.Get(mDevice);
        graph.AddPass(
            "VirtualShadow.Cull", rdg::PassFlags::Compute,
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
    pagesPass("VirtualShadow.DrawArgs", gpu::kVsmModeDrawArgs, 1, true, false);

    // The tiles to render cleared, then the pairs drawn into them.
    {
        const rhi::PipelineHandle clearPipeline = mClear.Get(mDevice);
        const rhi::PipelineHandle drawPipeline = mDraw.Get(mDevice);
        const rhi::PipelineHandle cutoutPipeline = cutouts ? mDrawCutout.Get(mDevice) : rhi::PipelineHandle{};
        graph.AddPass(
            "VirtualShadow.Render", rdg::PassFlags::Raster,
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
    pagesPass("VirtualShadow.Finish", gpu::kVsmModeFinish,
              std::max<u64>({budget, neededWords, compare ? bloomWords : 0u}), false, false);

    // The counters, read back a few frames later (ReadStats).
    {
        Readback& r = mReadbacks[mSubmitted % mReadbacks.size()];
        const rdg::BufferRef readback = graph.ImportBuffer(r.buffer, r.access, Access::CopyDst);
        r.access = Access::CopyDst;
        graph.AddPass(
            "VirtualShadow.Readback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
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
