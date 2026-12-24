#pragma once

// The GPU side of a scene's dynamics (Dynamics.h, docs/architecture.md §8.28). Internal to the renderer: Scene owns
// one when its description has simulated bodies or CPU movers and makes it its frame passes (GpuScene::framePasses).
// Every frame:
//   1. Dynamics.Bodies (one group): the balls thrown since the last frame start, every ball takes its steps, the
//      walker's feet step under the camera, and the colliders the leaves meet are written.
//   2. Dynamics.Leaves (a thread per leaf): dropped leaves put on the ground, sleeping ones stirred by the air or a
//      collider, awake ones stepped; the moved ones' InstanceData (the transform before kept for motion vectors) and
//      TLAS instances written into the scene's buffers.
//   3. Dynamics.Movers: the CPU-driven poses that changed, with motion from the last rendered poses.
//   4. The TLAS, from the regular instances so rewritten: built here for a scene without clustered meshes, else by
//      the ClusterScene, which takes them from here and builds its TLAS even in frames its cut is kept. A terrain's
//      passes (TerrainScene) come between the steps and the TLAS, which is built again when they built its BLAS.
//   5. Dynamics.Readback: the counters and the balls, read a few frames later (DynamicsStats).
// In a frame after the render origin moved, Dynamics.Shift first moves every body by the move (MoveOrigin).
// The steps trace the scene (the ground, walls) as the frame before built it. Without ray tracing, or before a
// clustered scene's coarsest geometry is in, nothing moves.

#include "TlasRefits.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/TlasPartitions.h"
#include "air/renderer/UploadQueue.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace air::renderer
{

class ClusterScene;
class OceanScene;
class TerrainScene;

// The TLAS mask of a mover in sight. Same visibility as thrown rigid bodies: present in traced shadows, absent from
// static collision rays.
u32 MoverMask(const Material& material);

class DynamicScene final : public SceneFramePasses
{
public:
    // `regularDescs`: the regular instances' TLAS instances as the CPU wrote them (rhi::kTlasInstanceBytes each);
    // `instances`: the scene's InstanceData (UnorderedAccess), which the steps rewrite for the leaves and balls;
    // `clusters`: the scene's clustered meshes, whose frame passes build the TLAS (none: built here, refit at most
    // `tlasRefits` times in a row, TlasRefits); `shown`: the scene as features see it, whose motionVersion and
    // castersVersion are bumped in frames things may have moved, and whose moversMin and moversMax follow the movers.
    DynamicScene(rhi::Device& device, const SceneDesc& desc, std::span<const u8> regularDescs,
                 std::span<const gpu::InstanceData> initial, rhi::BufferHandle instances, rhi::AccelStructHandle tlas,
                 ClusterScene* clusters, GpuScene& shown, u32 tlasRefits);
    ~DynamicScene() override;
    DynamicScene(const DynamicScene&) = delete;
    DynamicScene& operator=(const DynamicScene&) = delete;

    void SetWind(const Wind& wind) { mWind = wind; }
    void SetWalker(bool on, std::optional<float3> eyes)
    {
        mWalker = on;
        mWalkerEyes = eyes;
    }
    void SetTimeStep(float seconds) { mTimeStep = seconds; }
    // A mover (counted from SceneDesc::firstMover) changed in the description. `atOnce`: it came into sight, went or
    // jumped, and has no motion.
    void ChangeMover(u32 mover, bool atOnce);
    bool Throw(float3 position, float3 velocity, float radius);
    // The render origin moved by `shift` (Scene::MoveOrigin): the next frame moves every body, collider, the walker and
    // the detail grid by -shift on the GPU (Dynamics.Shift, whether or not the bodies step), and what waits here
    // (throws, the walker's eyes, the balls read back) now.
    void MoveOrigin(float3 shift);
    // Without clustered meshes (which take them otherwise): the regular instances' InstanceData and TLAS instances
    // after the render origin moved, as ClusterScene::MoveOrigin takes them, written by the next frame (a terrain's
    // TLAS instance the last of descs).
    void MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                     std::vector<std::pair<u32, u32>> ranges);
    DynamicsStats GetStats() const { return mStats; }
    // Every leaf's state as the GPU holds it now: waits for the device (aircli --leaf-dump).
    std::vector<gpu::LeafState> ReadLeaves();
    // The simulation can run here (ray tracing and its shaders).
    bool IsSimulated() const { return mSimulated; }

    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;
    // The scene's terrain, whose passes run here after the steps (they trace the TLAS of the frame before, made of its
    // clusters as they were).
    void SetFigures(class FigureScene* figures) { mFigures = figures; }
    void SetTerrain(TerrainScene* terrain) { mTerrain = terrain; }
    // The scene's sea, whose passes run here after the terrain's; the bodies float on the surface it made in the last
    // frame.
    void SetOcean(OceanScene* ocean) { mOcean = ocean; }

private:
    void CreateBuffers(const SceneDesc& desc, std::span<const u8> regularDescs, UploadQueue& uploads,
                       std::vector<rhi::Barrier>& barriers);
    void UploadMovers(FrameContext& context, rdg::BufferRef descs, rdg::BufferRef instances);
    // A box in the world, around nothing (lo > hi) until something is added. A cache line each: the threads that write
    // movers add to one of their own.
    struct alignas(64) WorldBox
    {
        WorldPosition lo{1e30, 1e30, 1e30};
        WorldPosition hi{-1e30, -1e30, -1e30};
        double unused[2] = {}; // the rest of the line

        void Add(const WorldBox& other)
        {
            lo = {std::min(lo.x, other.lo.x), std::min(lo.y, other.lo.y), std::min(lo.z, other.lo.z)};
            hi = {std::max(hi.x, other.hi.x), std::max(hi.y, other.hi.y), std::max(hi.z, other.hi.z)};
        }
    };
    void WriteMover(const SceneDesc& scene, u32 mover, const WorldPosition& origin, WorldBox& box);
    void AddPlace(const SceneDesc& scene, u32 mover, const float (&local)[3][4], const WorldPosition& origin,
                  WorldBox& box) const;
    void ShowPlaces();
    void ReadStats(u64 frame);

    rhi::Device& mDevice;
    ClusterScene* mClusters = nullptr;
    class FigureScene* mFigures = nullptr;
    TerrainScene* mTerrain = nullptr;
    OceanScene* mOcean = nullptr;
    GpuScene& mShown;
    rhi::BufferHandle mInstances; // the scene's
    rhi::AccelStructHandle mTlas; // the scene's
    u32 mRegularCount = 0;
    rhi::BufferHandle mRegularDescs; // own without clustered meshes, else the ClusterScene's
    rhi::BufferHandle mTlasScratch;  // without clustered meshes
    rhi::BufferHandle mTlasToken;    // without clustered meshes: slots::kSceneTlasBuilt
    TlasRefits mTlasRefits;          // without clustered meshes
    rhi::BufferHandle mLeaves;
    rhi::BufferHandle mShapes;
    rhi::BufferHandle mBalls;
    rhi::BufferHandle mColliders;
    rhi::BufferHandle mWalkerState;
    rhi::BufferHandle mCounters;
    // With clustered meshes: the cells around the leaves where the cut keeps their geometry fine (BuildDetailGrid), and
    // a version that changes when the leaves set cells (so the cut is built again), at most every kDetailFrames frames
    // (leaves blown about set cells every frame; each version builds every clustered instance's BLAS again).
    rhi::BufferHandle mDetailGrid;
    u64 mDetailVersion = 1;
    u64 mDetailVersionFrame = 0;
    bool mDetailMarked = false; // cells were set since the version changed
    struct Readback
    {
        rhi::BufferHandle buffer;
        u64 frame = ~0ull;
        float simulatedSeconds = 0.0f;
        WorldPosition movedFrom; // mMovedFrom when it was recorded: the coordinates of its balls
    };
    std::vector<Readback> mReadbacks;
    LazyComputePipeline mBodiesPipeline;
    LazyComputePipeline mLeavesPipeline;
    LazyComputePipeline mShiftPipeline;
    float3 mShift{};                             // the render origin's moves since the last frame
    std::vector<gpu::InstanceData> mRegularData; // MoveRegular's, until written
    std::vector<u8> mRegularMoves;
    std::vector<std::pair<u32, u32>> mRegularRanges;
    // The CPU movers' last rendered records. Reuse their buffer indices.
    std::vector<gpu::InstanceData> mMoverData;
    std::vector<u8> mMoverDescs;
    std::vector<u64> mMoverBlas;                 // their addresses, which the TLAS has of those in sight only
    std::vector<InstanceBounds> mMeshBounds;     // of the meshes that movers have
    std::vector<WorldBox> mMoverBoxes;           // where those are that a thread wrote for this frame
    WorldBox mMoverPlaces;                       // where any of them ever was in sight
    std::vector<u8> mMoverChanges;               // kMover*: why the next frame writes one
    std::vector<std::pair<u32, u32>> mMoverRuns; // [first, end) of what this frame writes
    WorldPosition mMoverOrigin;
    bool mMoversDirty = false;
    bool mMoversMovedLast = false;
    bool mMoversCame = false; // or went, or jumped: the TLAS is built anew
    WorldPosition mMovedFrom; // and since the scene was made: the wind's field stays where it is in the world
    bool mPipelinesLoaded = false;
    bool mSimulated = false;

    u32 mFirstLeaf = 0;
    u32 mLeafCount = 0;
    u32 mFirstBall = 0;
    u32 mBallCount = 0;
    float mLeafDensity = 0.08f;
    float mBallMass = 0.45f;
    float mBottom = -1e30f;
    Wind mWind;
    bool mWalker = false;
    std::optional<float3> mWalkerEyes; // none: the camera's position
    float mTimeStep = 1.0f / 60.0f;
    WindClock mClock;
    double mSimulatedSeconds = 0.0;
    std::vector<gpu::BallThrow> mThrows;
    u32 mNextBall = 0;
    u64 mFrame = 0;
    bool mStarted = false;   // the first frame that could trace the scene ran (it places the dropped leaves)
    u32 mCoarseFrames = 0;   // frames since a clustered scene's coarsest groups came in
    u32 mSettledFrames = 0;  // of them, the last ones in a row with nothing streaming
    bool mMovedLast = false; // the last frame stepped: this one settles the motion vectors even when paused
    u64 mBallsMoveUntil = 0; // the frames up to this one may move balls (castersVersion)
    u64 mMovingUntil = 0;    // the frames up to this one move instances: they build the TLAS and bump motionVersion
    DynamicsStats mStats;
    // Where the bodies may press a terrain this frame (TerrainScene::Handover), and the walker's last eyes.
    std::vector<hlsl::float4> mStampRegions;
    float3 mLastEyes = {0.0f, 0.0f, 0.0f};
    u64 mWalkerActiveUntil = 0;
};

} // namespace air::renderer
