#pragma once

// A world's cells streaming around the camera (World.h, docs/architecture.md §8.29). Internal to the renderer: Scene
// owns one when its description has a world.
//
// Every frame, on the frame thread, before the clustered meshes' passes (GpuScene::framePasses):
//   1. The cells whose instances the source finished making (background tasks) are ready.
//   2. Once the camera moved some metres since the last plan: the cells of each level within its load distance that
//      are not in start being made (nearest first, a bounded number of tasks at once), and the cells beyond the
//      unload distance (the load distance times the hysteresis) give their instances' slots back.
//   3. The ready cells' instances take slots (ClusterScene::AddInstance), nearest cells first, at most
//      WorldDesc::instancesPerFrame a frame: what reaches the GPU is the change.
//   4. A cell with an HLOD (WorldHlod) shows it in its instances' place, which leave the TLAS but keep their slots,
//      where every instance would pick a cut at least as coarse as the HLOD's finest level, and while its instances are
//      not all in; elsewhere an instance smaller than WorldDesc::dropPixels or so leaves the TLAS
//      (ClusterScene::SetInstanceDropped).
// Its work follows the cells near the camera (their count is bounded by the load distances), never the world's size.

#include "air/core/TaskSystem.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/World.h"

#include <memory>
#include <unordered_map>
#include <vector>

namespace air::renderer
{

class ClusterScene;

class WorldStreamer final : public SceneFramePasses
{
public:
    WorldStreamer(std::shared_ptr<const WorldDesc> world, const ClusterGeometry& geometry);
    ~WorldStreamer() override; // waits for its cells being made
    WorldStreamer(const WorldStreamer&) = delete;
    WorldStreamer& operator=(const WorldStreamer&) = delete;

    const WorldDesc& Desc() const { return *mWorld; }
    // Slots for instances: what the clustered instance tables keep room for.
    u32 Capacity() const { return mCapacity; }
    // The clustered meshes whose streamed slots it fills, and the frame passes it runs before (theirs, or the
    // dynamics', which run theirs).
    void Attach(ClusterScene* clusters, SceneFramePasses* next);

    void AskForPipelines(const std::filesystem::path& shaderRoot) override;
    bool WaitForPipelines() override;
    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;
    // The render origin moved (Scene::FollowCamera; in the description's coordinates): the loaded instances move
    // with it, placed again from their cells' corners in double precision, and later ones are placed relative to it.
    void MoveOrigin(const WorldPosition& origin);
    // Cells within reach of the camera whose instances are not all in yet (or not planned yet).
    bool IsStreaming() const;
    WorldStats GetStats() const { return mStats; }

private:
    struct Sphere
    {
        float3 centre{};
        float radius = 0.0f;
    };
    enum class CellState : u8
    {
        Making, // a task of the source makes its instances
        Made,   // made: its instances take slots as the frames' budgets allow
        Loaded, // all its instances are in
    };
    struct Cell
    {
        WorldCell cell;
        CellState state = CellState::Making;
        bool dropped = false; // out of reach while its task ran: goes once that completes
        double distance = 0.0;
        TaskHandle task;
        std::unique_ptr<std::vector<ClusterInstance>> made; // the source's (relative to the cell), while it is in
        u32 next = 0;                                       // the first of `made` not in yet
        std::vector<u32> slots;                             // slots[k] holds made[k] (a clustered instance index)
        bool placed = false; // took a partition (ClusterScene::AddPartition) for its first instance
        u32 partition = rhi::kPtlasGlobalPartition;
        u32 hlod = gpu::kInvalidIndex;     // WorldDesc::hlods
        u32 hlodSlot = gpu::kInvalidIndex; // its HLOD's instance, while it shows it
        // Per slot: its instance's bounding sphere relative to the cell's origin, whether it is out for its size, and
        // whether ClusterScene has it out of the TLAS (for its size or the HLOD).
        std::vector<Sphere> spheres;
        std::vector<u8> small;
        std::vector<u8> out;
        float3 centresMin{1e30f, 1e30f, 1e30f}; // its spheres' centres' bounds and their radii's range
        float3 centresMax{-1e30f, -1e30f, -1e30f};
        float radiusMin = 1e30f;
        float radiusMax = 0.0f;
        u32 smallCount = 0;
    };
    static u64 Key(const WorldCell& cell);
    void Complete();
    void Plan(const WorldPosition& camera);
    void HandOver();
    bool Place(Cell& cell);
    void Detail(const FrameContext& context, const WorldPosition& camera);
    void Sizes(Cell& cell, float3 eye, double pixels, u64 key);
    void Drop(Cell& cell);

    std::shared_ptr<const WorldDesc> mWorld;
    std::vector<Sphere> mMeshSpheres;    // per clustered mesh, around its bounds (object space)
    std::unordered_map<u64, u32> mHlods; // a cell's (Key) HLOD in WorldDesc::hlods
    u32 mCapacity = 0;
    ClusterScene* mClusters = nullptr;
    SceneFramePasses* mNext = nullptr;
    std::unordered_map<u64, Cell> mCells;
    std::vector<WorldCell> mNear; // scratch
    std::vector<Cell*> mReady;    // scratch
    WorldPosition mPlannedAt;
    WorldPosition mOrigin;        // the render origin, in the description's coordinates
    double mReplanDistance = 0.0; // the camera's move that plans again
    bool mPlanned = false;
    bool mPlanPending = true; // cells within reach wait for a task
    u32 mMaking = 0;
    WorldStats mStats;
};

} // namespace air::renderer
