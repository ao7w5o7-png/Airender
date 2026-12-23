#pragma once

// The scene as probe GI traces it (docs/architecture.md §8.21, shaders/ProbeGiShared.h): cascades of voxels
// around the camera with a distance field, sparse surface voxels and their light, and over each cascade a
// level of the radiance cache. Owns their GPU resources; adds the passes that build a cascade (all of it when
// the scene changed, the bricks it did not cover before when the camera moved it), light the surface voxels
// and update the cache.

#include "air/rdg/RenderGraph.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/rhi/RHIDevice.h"

#include "ProbeGiShared.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <vector>

namespace air::pgi
{

// Where the voxels come from (VoxelSettings::source).
inline constexpr u32 kSourceTriangles = 0; // the scene's mesh instances voxelized (not clustered meshes)
// What the camera sees: every frame the voxels in view compare themselves with the depth buffer and take the
// surfaces' albedo, normal and direct light from the frame (any geometry the first surface shows, rasterized or
// traced, clustered meshes too, and what moves); what it never saw is fog.
inline constexpr u32 kSourceDepth = 1;

struct VoxelSettings
{
    u32 source = kSourceTriangles;
    u32 cascades = 6;             // cascades of kVoxelResolution^3 voxels, each voxel twice the last's
    float voxelSize = 0.05f;      // metres, the finest cascade's
    u32 voxelCapacity = 1u << 18; // surface voxels a cascade holds at first (doubled when they do not fit)
    u32 workCapacity = 1u << 22;  // (triangle, brick) work items of a voxelization at first (doubled likewise)
    u32 rebuildsPerFrame = 1;     // cascades rebuilt in one frame when several need it (all in the first)
    bool scroll = true;           // a cascade that moves voxelizes only the bricks it did not cover
    u32 lightingBudget = 2048;    // surface voxels of a cascade lit per frame (cycling through them all)
    float lightingBlend = 0.2f;   // weight of a new estimate in a surface voxel's light
    // Rays per face and lighting that gather a surface voxel's indirect light (radiosity); 0: the radiance
    // cache's irradiance instead (cheaper, coarse: its probes are 8 voxels apart).
    u32 radiosityRays = 1;
    // Voxels (of the face's cascade) a radiosity ray is traced before the radiance cache gives the rest (0: to
    // the end: the cache's probes converge slowly and darken the voxels' light, measured on door and many_lights).
    u32 radiosityDistance = 0;
    // The same for voxels from what the views saw (kSourceDepth): there a ray traced on mostly ends in fog (space no
    // view saw: dark), and the cache, which knows where its rays met fog, is nearer the truth past a few voxels
    // (sponza: the GI's mean 0.877 -> 0.894 of the reference, its error 0.491 -> 0.482; with triangles 4 darkened
    // door 0.80 -> 0.72 and many_lights 0.92 -> 0.80).
    u32 observedRadiosityDistance = 4;
    u32 cacheProbesPerFrame = 128; // cache probes traced per level and frame (of kCacheProbes)
    // Frames the world-space work is spread over (a lighter preset): 1 all every frame; 2 the observation and the
    // cache's update on one, the voxels' lighting and the screen probes on the next; 3 the observation, then the
    // lighting and the cache, then the probes; 4 the observation, the lighting, the cache, the probes (a cascade lit
    // whole does everything at once); 5 the observation, the probes, the lighting, the probes, the cache; 6 the
    // probes after the cache too (every second frame). The probes are what a moving camera shows: the light of
    // every pixel steps with them (sponza moving 1 cm a frame, the second difference of the frame's 16 x 16 blocks
    // with 4 / 5 / 6: 0.032 / 0.031 / 0.029 of 255, a ray traced frame's 0.028), while the voxels' and the cache's
    // light, many bounces behind them, change slowly.
    u32 schedule = 1;
    u32 observeEvery = 2;     // kSourceDepth: frames between the observations of the cascades from the third on
    u32 fineObserveEvery = 1; // and of the finest two
    float cacheBlend = 0.15f; // weight of a new trace in a cache probe
    // kSourceDepth:
    bool fog = true;           // what the camera never saw stops rays (off: they pass it, and light leaks in)
    float thickness = 1.0f;    // voxels behind a surface the camera sees that are taken as solid
    float observeBlend = 0.2f; // weight of a frame in a face's albedo and normal
    float directBlend = 0.25f; // in its direct light

    bool operator==(const VoxelSettings&) const = default;
};

class VoxelScene
{
public:
    explicit VoxelScene(rhi::Device& device);
    ~VoxelScene();
    VoxelScene(const VoxelScene&) = delete;
    VoxelScene& operator=(const VoxelScene&) = delete;

    bool Initialize(const std::filesystem::path& shaderDir);

    // Moves the cascades with the camera (and with the render origin, GpuScene::origin), notices scene changes, and
    // fills the cascades of `frame` (origins, bindless indices, which are built). Call before AddPasses, every frame.
    void BeginFrame(const renderer::GpuScene& scene, const renderer::Camera& camera, const VoxelSettings& settings,
                    bool furnace, gpu::GiFrame& frame);
    // What kSourceDepth observes: views of the scene (the camera's first), each with its guides and the light it
    // shows before the GI (gpu::ObserveView).
    struct View
    {
        gpu::GiCamera camera{};
        float jitterX = 0.0f;
        float jitterY = 0.0f;
        u32 width = 0;
        u32 height = 0;
        rdg::TextureRef depth;
        rdg::TextureRef normal;
        rdg::TextureRef diffuse;
        rdg::TextureRef specular;
        rdg::TextureRef color;
        rdg::TextureRef emission;      // invalid: none
        rdg::TextureRef transmittance; // invalid: none
        rdg::TextureRef airLight;      // slots::kAirLight (invalid: the tables' air)
        float exposure = 1.0f;         // color = radiance * exposure
        rdg::TextureRef depthTiles;    // the farthest depth per gpu::kDepthTile pixels (AddPasses makes it)
    };
    static constexpr u32 kMaxViews = 2;
    struct Frame
    {
        std::array<View, kMaxViews> views{};
        u32 viewCount = 0;
    };
    // Rebuilds the cascades BeginFrame chose (kSourceDepth: observes `observed` in every cascade), lights the surface
    // voxels and updates the radiance cache. frameData / frameOffset: the GiFrame BeginFrame filled, in the frame's
    // upload memory (ByteAddressBuffer).
    void AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, u32 frameData, u32 frameOffset,
                   u64 frameIndex, const Frame& observed);
    // Every cascade's resources, imported into `graph` (the frame's other passes read them).
    struct Imported
    {
        std::vector<rdg::TextureRef> sdf;
        std::vector<rdg::TextureRef> bricks;
        std::vector<rdg::TextureRef> voxelIndex;
        std::vector<rdg::BufferRef> voxels;
        std::vector<rdg::BufferRef> counters;
        std::vector<rdg::BufferRef> freeSlots;
        std::vector<rdg::TextureRef> cacheRadiance;
        std::vector<rdg::TextureRef> cacheDistance;
        std::vector<rdg::BufferRef> cacheIrradiance;
        std::vector<rdg::BufferRef> fresh;

        // Empties the lists for the next frame, keeping their memory.
        void Clear()
        {
            for (std::vector<rdg::TextureRef>* list : {&sdf, &bricks, &voxelIndex, &cacheRadiance, &cacheDistance})
            {
                list->clear();
            }
            for (std::vector<rdg::BufferRef>* list : {&voxels, &counters, &freeSlots, &cacheIrradiance, &fresh})
            {
                list->clear();
            }
        }
    };
    const Imported& GetImported() const { return mImported; }
    // Declares reads of everything a trace through the voxels and the cache touches.
    void DeclareTraceReads(rdg::PassBuilder& builder) const;

    u32 GetCascadeCount() const { return u32(mCascades.size()); }
    // Whether this frame updates the screen probes (VoxelSettings::schedule; valid after AddPasses).
    bool ProbesNow() const { return mWhole || Turn(Work::Probes); }
    // Per cascade its counters (gpu::kCounter*: work items, slots, what overflowed, the free ring's head and
    // tail), read back from the GPU (waits for it: reports only).
    std::vector<std::array<u32, gpu::kCounterBytes / 4>> ReadCounters() const;
    u32 GetBuiltCascades() const;
    u32 GetRebuilds() const { return mRebuilds; } // cascade updates so far (whole or where they moved)
    u32 GetFullRebuilds() const { return mFullRebuilds; }
    u32 GetLastRebuilt() const { return mLastRebuilt; }
    u32 GetRelights() const { return mRelights; } // frames that lit everything again because the lights changed
    // Whether this frame is one of a start's (kSourceDepth: cascades were built whole; every cascade observes and
    // everything is lit whole for a few frames). Valid after BeginFrame.
    bool IsStarting() const { return mStarting; }

private:
    struct Cascade
    {
        rhi::TextureHandle sdf;
        rhi::TextureHandle bricks;
        rhi::TextureHandle voxelIndex;
        rhi::BufferHandle voxels;
        rhi::BufferHandle counters;
        rhi::BufferHandle freeSlots; // the ring of free slots of `voxels`
        rhi::TextureHandle cacheRadiance;
        rhi::TextureHandle cacheDistance;
        rhi::BufferHandle cacheIrradiance;
        rhi::BufferHandle fresh;      // ring of the surface voxels new in moves (gpu::kCounterFreshHead)
        rhi::TextureHandle geometry;  // kSourceDepth: per voxel its state and check point (Observe.hlsli)
        rhi::TextureHandle occupancy; // kSourceDepth: per brick 1 where rays must look at its voxels (kept between
                                      // frames: the observation passes over the bricks no view shows)
        std::array<rhi::Access, 12> access{};
        std::array<int, 3> origin{};
        std::array<int, 3> builtOrigin{}; // where its voxels were built (valid when built)
        bool built = false;
        bool rebuild = false;
        bool full = true;         // the next update voxelizes everything (the scene changed, or never built)
        bool incremental = false; // this frame's update keeps the voxels of builtOrigin's box
        u32 capacity = 0;         // slots of `voxels`
        u64 checkFrom = 0;        // counters read back from updates of this frame on tell whether it fits
        bool cacheValid = false;  // its cache level has data for builtOrigin
        u64 freshUntil = 0;       // the frame (mFrames) until which it lights the voxels new where it moved
        float voxelSize = 0.0f;
    };

    // VoxelSettings::schedule: the frames of its cycle, and whether this frame's turn (mPhase) is a kind of work's.
    enum class Work
    {
        Observe,
        Light,
        Cache,
        Probes
    };
    u32 ScheduleCycle() const { return std::max(mSettings.schedule, 1u); }
    bool Turn(Work work) const
    {
        const u32 s = mSettings.schedule;
        if (s <= 1)
        {
            return true;
        }
        if (s >= 5) // 5: observation, probes, lighting, probes, cache; 6: the probes after the cache too
        {
            return work == Work::Probes ? (mPhase & 1u) != 0u : mPhase == 2u * u32(work);
        }
        switch (work)
        {
        case Work::Observe: return mPhase == 0;
        case Work::Light: return mPhase == 1;
        case Work::Cache: return mPhase == (s == 2 ? 0u : (s == 3 ? 1u : 2u));
        default: return mPhase == s - 1;
        }
    }

    void CreateResources(u32 count, u32 voxelCapacity);
    void CreatePool(Cascade& c, u32 capacity);
    void DestroyResources();
    // Grows the pools and work buffers that overflowed, from counters read back a few frames late.
    void GrowFromReadback();
    void FollowOrigin(const renderer::WorldPosition& origin);
    void UpdateSceneData(const renderer::GpuScene& scene);
    void AddRebuild(rdg::RenderGraph& graph, const renderer::GpuScene& scene, u32 index, u32 frameData,
                    u32 frameOffset);
    // A cascade observed this frame: the views it takes (Frame::views' subset) and its constants as BeginFrame left it.
    struct Observed
    {
        u32 index = 0;
        Frame views;
        gpu::ObserveConstants constants{};
    };
    // Every cascade observed this frame in one dispatch per pass (kSourceDepth); `all` the frame's views.
    void AddObserve(rdg::RenderGraph& graph, u32 frameData, u32 frameOffset, const Frame& all,
                    const std::vector<Observed>& jobs);

    rhi::Device& mDevice;
    VoxelSettings mSettings;
    std::vector<Cascade> mCascades;
    Imported mImported;
    u32 mVoxelCapacity = 0; // the setting the pools were created with
    u32 mWorkCapacity = 0;
    bool mFurnace = false;
    // Every cascade's counters, copied each frame into a ring of kReadbackSlots readback slots.
    rhi::BufferHandle mCounterReadback;
    u32 mReadbackSlots = 0;
    u64 mFrames = 0; // frames AddPasses has run

    // Pipelines
    renderer::LazyComputePipeline mClear;
    renderer::LazyComputePipeline mBin;
    renderer::LazyComputePipeline mDistance;
    renderer::LazyComputePipeline mAllocate;
    renderer::LazyComputePipeline mAttributes;
    renderer::LazyComputePipeline mResolve;
    renderer::LazyComputePipeline mFinalize;
    renderer::LazyComputePipeline mBricks;
    renderer::LazyComputePipeline mLight;
    renderer::LazyComputePipeline mFreshArgs;
    renderer::LazyComputePipeline mCacheReset;
    renderer::LazyComputePipeline mCacheTrace;
    renderer::LazyComputePipeline mCacheIntegrate;
    renderer::LazyComputePipeline mObserveTiles;
    renderer::LazyComputePipeline mObserveBricks;
    renderer::LazyComputePipeline mObserveSelect;
    renderer::LazyComputePipeline mObserveUpdate;
    renderer::LazyComputePipeline mObserveSurface;
    u32 mSource = kSourceTriangles;          // the resources'
    std::vector<rdg::TextureRef> mGeometry;  // this frame's imports (kSourceDepth)
    std::vector<rdg::TextureRef> mOccupancy; // likewise

    // The scene as last seen: instance boxes and triangle counts (in the description's coordinates), the materials' GI
    // textures, and the render origin the cascades' origins are relative to (GpuScene::origin).
    const renderer::SceneDesc* mDesc = nullptr;
    renderer::WorldPosition mOrigin;
    u64 mGeometryKey = 0; // instances, meshes, materials, textures: what the voxels hold
    struct InstanceBox
    {
        float lo[3];
        float hi[3];
        u32 triangles;
    };
    std::vector<InstanceBox> mInstanceBoxes;
    std::vector<rhi::TextureHandle> mGiTextures;
    rhi::BufferHandle mGiTextureTable; // StructuredBuffer<uint>

    std::vector<int> mRebuildOrder;                   // this frame's cascades to rebuild
    std::vector<std::array<int, 3>> mPreviousOrigins; // of the cascades rebuilt this frame (cache reset)
    u32 mRebuilds = 0;
    u32 mFullRebuilds = 0;
    u32 mLastRebuilt = ~0u;
    u64 mLightKey = 0;       // the sun, the sky and the emitters as last seen
    bool mRelight = false;   // this frame lights everything whole (the lights changed, or a start's frame)
    u32 mStartFrames = 0;    // frames left of a start (kSourceDepth, after cascades were built whole)
    bool mStarting = false;  // this frame is one of them
    u32 mWarmFrames = 0;     // frames left of the larger lighting budget (BeginFrame)
    u32 mLightings = 0;      // the voxels' lightings so far (where the budgets' cycle is)
    u32 mCacheUpdates = 0;   // the cache's updates so far
    u32 mPhase = 0;          // this frame's in VoxelSettings::schedule
    bool mWhole = false;     // this frame lights a cascade whole (everything runs)
    u32 mLightingBudget = 0; // this frame's, per cascade
    u32 mRelights = 0;
    u64 mFrame = 0;
};

} // namespace air::pgi
