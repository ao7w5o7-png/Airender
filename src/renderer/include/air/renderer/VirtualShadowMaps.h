#pragma once

// Virtual shadow maps of the sun for the rasterized first surface (raytracing.virtualShadows, docs/architecture.md
// §8.32): clipmap levels of a virtual shadow map around the camera, a page table and a pool of physical pages
// (VirtualShadowShared.h). Pages are marked as needed from the visibility buffer's depth, rendered only when new
// or invalidated (a cluster new in the shadow cut where its change shows), cached across frames otherwise, and
// evicted least recently used when the pool runs out. Each frame, after the visibility buffer:
//   VirtualShadow.Reset     Compute: every page free (the first frame, another sun, scene or pool)
//   VirtualShadow.Moving    Compute, a thread per chunk (with `movers`, frames in which some may have moved): the
//                           pages under what moved dirty
//   VirtualShadow.Shift     Compute, a thread per physical page (frames the render origin moved): where
//                           the camera was when each was rendered follows the GPU's positions
//   VirtualShadow.Mark      Compute, a thread per pixel: the pages its lookup reads, from its footprint's
//                           level to the blocker search's
//   VirtualShadow.Changes   Compute, a thread per cluster of the shadow cut: the new ones make the pages
//                           under them dirty (only in frames whose cut can differ from the last's)
//   VirtualShadow.Casting   Compute, a thread per streamed instance that began or stopped casting: the
//                           pages under it dirty (frames with such instances)
//   VirtualShadow.Update    Compute, a thread per table entry: pages that scrolled out freed, needed ones
//                           touched, the new and dirty into the render list, the others requested
//   VirtualShadow.Evict     Compute, a thread per physical page: the least recently used freed for the
//                           requests the free list lacks
//   VirtualShadow.Allocate  Compute, a thread per request: a physical page, into the render list
//   VirtualShadow.Args      Compute: the culling's dispatch (none without pages to render)
//   VirtualShadow.Cull      Compute, a thread per caster (cluster or chunk of a mesh instance): a pair
//                           for each page to render it covers
//   VirtualShadow.DrawArgs  Compute: the draws' dispatches
//   VirtualShadow.Render    Raster: the tiles to render cleared, then the pairs drawn into them (mesh
//                           shaders; cutouts with their test)
//   VirtualShadow.Finish    Compute: the pages rendered, the frame's bits cleared
//   VirtualShadow.Readback  Copy: the counters, read back for the statistics

#include "air/rdg/RenderGraph.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/VirtualShadows.h"

#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/VirtualShadowShared.h"

#include <array>
#include <filesystem>
#include <vector>

namespace air::pt
{

// Where the parts of the cache's state lie in its buffer (VirtualShadowShared.h).
struct VirtualShadowLayout
{
    u32 levels = 0;
    u32 poolPages = 0;
    u32 budget = 0;
    u32 bloomWords = 0;
    u32 table = 0; // byte offsets
    u32 physical = 0;
    u32 free = 0;
    u32 needed = 0;
    u32 requests = 0;
    u32 render = 0;
    u32 bloom[2] = {};
    u64 bytes = 0;

    static VirtualShadowLayout Make(u32 levels, u32 poolPages, u32 budget, u32 bloomWords);
    // The frame's data's levels, pool, budget and offsets; this frame's cluster bits in bloom[parity].
    void Describe(gpu::VirtualShadowData& data, u32 parity) const;
    bool operator==(const VirtualShadowLayout&) const = default;
};

// A frame's statistics from the state's counters (its first kVsmCounterStats words, after the frame's passes).
void ReadVirtualShadowCounters(const u32* counters, const VirtualShadowLayout& layout, VirtualShadowStats& stats);

// Light space's axes across the sun's direction: the same for the same direction, so that pages stay valid.
void VirtualShadowBasis(hlsl::float3 toSun, hlsl::float3& right, hlsl::float3& up);
// The levels' windows around an anchor at light space coordinates (x, y) (double: the windows' corners may lie
// far from the origin, their offsets from the anchor stay small).
void PlaceVirtualShadowLevels(double x, double y, u32 levels, gpu::VirtualShadowLevel* out);

class VirtualShadowMaps
{
public:
    explicit VirtualShadowMaps(rhi::Device& device);
    ~VirtualShadowMaps();

    VirtualShadowMaps(const VirtualShadowMaps&) = delete;
    VirtualShadowMaps& operator=(const VirtualShadowMaps&) = delete;

    // shaderDir: the renderer's compiled shaders.
    void Initialize(const std::filesystem::path& shaderDir);
    u32 PrewarmGraphics();
    // The shaders exist and the device has mesh shaders (the casters are drawn by them).
    bool IsAvailable() const;
    // The same, asked by a frame that is to add its passes: what pages are rendered by, indirectly, is there too
    // (renderer::CreatePipelines).
    bool Create();

    struct Output
    {
        rdg::TextureRef atlas;  // D32_FLOAT: the physical pages' tiles
        rdg::BufferRef state;   // the counters, page table and physical pages
        u32 data = 0xFFFFFFFFu; // ByteAddressBuffer: the frame's VirtualShadowData at dataOffset (TraceConstants)
        u32 dataOffset = 0;
        bool IsValid() const { return atlas.IsValid(); }
    };
    // Who reads the maps, and what casts into them.
    struct Use
    {
        // The raster grass's records (RGBA32_UINT, GrassRecord.hlsli: not 0 where a pixel shows it), whose pixels read
        // the maps with another footprint (VsmReceiverDepth); invalid: none.
        rdg::TextureRef grass;
        bool grassReads = true; // off: its pixels need no pages (rays find their sun)
        bool othersRead = true; // off: only its pixels do
        // What the dynamics and the animation move casts too, blown leaves aside, and the pages under it are rendered
        // again while it moves; off, the caller traces it (kSunShadowUncovered's rays, kInstanceMaskMovers).
        bool movers = false;
        bool omitPanes = false; // panes of the glass layer (renderer::IsLayerPane) cast nothing: it takes their share
        // The scene's particles read them too (VirtualShadowBall.hlsli), those the camera may see of
        // GpuScene::particles.
        bool particles = false;
    };
    // The frame's passes for the camera's visibility depth (its reversed infinite depth, `width` x `height`), under
    // a sun (sky.sunRadiance > 0); clusterCutouts: some clustered mesh has clusters of cutout materials.
    Output AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Blackboard& blackboard,
                     const gpu::CameraData& camera, u32 width, u32 height, rdg::TextureRef depth,
                     const air::gpu::SkyData& sky, const VirtualShadowSettings& settings, bool clusterCutouts,
                     const Use& use);
    // What the trace declares reading.
    static void DeclareReads(rdg::PassBuilder& builder, const Output& output);

    // The latest statistics read back; active while the frames use the cache (the last frame did).
    VirtualShadowStats GetStats() const;
    // A frame with the cascades or traced shadows: the cache's memory goes (after such frames it starts again).
    void SetInactive();

private:
    auto GraphicsPipelines() { return std::array{&mClear, &mDraw, &mDrawCutout}; }
    void UpdateChunks(const renderer::GpuScene& scene, const Use& use);
    void ReadStats();
    void Release();

    rhi::Device& mDevice;
    renderer::LazyComputePipeline mPages;
    renderer::LazyComputePipeline mMark;
    renderer::LazyComputePipeline mMarkParticles;
    renderer::LazyComputePipeline mChanges;
    renderer::LazyComputePipeline mCull;
    renderer::LazyGraphicsPipeline mClear;
    renderer::LazyGraphicsPipeline mDraw;
    renderer::LazyGraphicsPipeline mDrawCutout;

    // The cache: its state, the atlas of its physical pages, the culled pairs and the indirect arguments.
    VirtualShadowLayout mLayout;
    rhi::BufferHandle mState;
    rhi::Access mStateAccess = rhi::Access::None;
    rhi::TextureHandle mAtlas;
    rhi::Access mAtlasAccess = rhi::Access::None;
    u32 mAtlasWidth = 0;
    u32 mAtlasHeight = 0;
    rhi::BufferHandle mPairs;
    rhi::Access mPairsAccess = rhi::Access::None;
    u32 mPairCapacity = 0;
    rhi::BufferHandle mArgs;
    rhi::Access mArgsAccess = rhi::Access::None;

    // The mesh instances' chunks (their casters), made again when the scene's instances change.
    std::vector<gpu::VirtualShadowChunk> mChunks;
    rhi::BufferHandle mChunkBuffer;
    rhi::Access mChunkAccess = rhi::Access::None;
    u64 mChunkBytes = 0;
    u64 mChunksVersion = ~0ull;
    bool mChunksMovers = false; // Use::movers and omitPanes when they were made
    bool mChunksOmitPanes = false;
    bool mChunksMove = false; // some are an instance's that moves (kVsmChunkMoving)
    // Where the pages show those chunks (gpu::VirtualShadowPlace each), as of GpuScene::castersVersion.
    rhi::BufferHandle mPlaces;
    rhi::Access mPlacesAccess = rhi::Access::None;
    u64 mPlacesBytes = 0;
    u64 mCastersVersion = 0;
    u64 mChunksScene = ~0ull; // GpuScene::serial
    bool mChunksUploaded = false;
    hlsl::float3 mChunkOffset{}; // GpuScene::DescriptionToGpu when uploaded: the chunks' boxes are the description's

    VirtualShadowDepths mDepths; // for this sun and scene
    hlsl::float3 mDepthSun{};
    u64 mDepthVersion = ~0ull;
    u64 mDepthScene = ~0ull;
    // The render origin the pages' rendered anchors are relative to (VirtualShadowPhysical::rendered).
    renderer::WorldPosition mPagesOrigin;

    // What the cache's pages show depends on: the sun, the scene, the depth range, the layout. A change of any, or
    // a frame without the cache (its cluster bits no longer last frame's), starts it again.
    std::vector<u32> mKey;
    u64 mLastDeviceFrame = ~0ull;
    u32 mFrame = 0;      // the cache's frames since it began
    u32 mPassFrames = 0; // of them, those that ran the passes: the pages' last use (idle frames age none)
    // The shadow cut differs from the last compared one only if the camera, the cut's errors or the clusters'
    // residency changed: then it is compared again (and the cluster bits swap).
    std::vector<u32> mCutKey;
    u32 mBloomParity = 0;
    // What the frame's marking and rendering read (the camera, the image, the casters and the settings): a frame
    // with the same as a frame whose counters found nothing to do adds no passes (VirtualShadowStats::idle).
    std::vector<u32> mFrameKey;
    u32 mSteadyFrom = 0; // the first of the cache's frames with that key
    // A frame's keys are made here, then swapped with the kept ones: their storage goes round, no allocation a frame.
    std::vector<u32> mScratchKey;

    // The counters, read back a few frames late.
    struct Readback
    {
        rhi::BufferHandle buffer;
        u64 frame = 0; // the cache's frame they were copied in (0: none)
        u32 resets = 0;
        rhi::Access access = rhi::Access::None;
    };
    std::vector<Readback> mReadbacks;
    u64 mSubmitted = 0; // frames that copied counters
    VirtualShadowStats mStats;
    u32 mResets = 0;
};

} // namespace air::pt
