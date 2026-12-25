#pragma once

// The GPU side of a scene's terrain (Terrain.h, docs/architecture.md §8.30). Internal to the renderer: Scene owns one
// when its description has a terrain.
//
// Every frame, before the TLAS is built:
//   1. The cut (TerrainCut, on the frame thread): the coarsest quadtree nodes whose error the camera cannot see, at the
//      clustered meshes' pixel error and memory-driven scale (ClusterLod.hlsli; one scale for both: the terrain's fill
//      joins theirs, ClusterScene::ReportLodFill), restricted and stitched. Splitting a node needs its children's
//      height page: a page not resident is filled on the CPU (Terrain::FillPage) and copied into the page pool, up to
//      TerrainSettings::pagesPerFrame a frame (the node stays coarser until its page comes); when the pool is full, the
//      pages used least recently make room.
//   2. A node entering the cut takes a slot: TerrainVertices.hlsl makes its 81 vertices from its page into the vertex
//      pool, and its CLAS is instantiated from the template of its stitched sides into the slot's place in the CLAS
//      pool (explicit destinations; the slot is its geometry index). A node that stays but meets another set of
//      coarser neighbours takes another slot like a node entering (its template numbers its triangles otherwise). The
//      slot a node leaves rests, its vertices and word kept, before another node takes it: kSlotRestFrames while the
//      pool has room, else until the slots resting longer are taken, and into the next frame unless the pool cannot
//      hold both the cut and the nodes leaving it (ReSTIR rebuilds the surfaces of earlier frames' hits and of its
//      samples' secondary vertices from slot and triangle, LoadSurface).
//   3. When the cut changed, its cluster BLAS is built again (BuildBlasFromClas, in place), and the TLAS after it: by
//      the clustered meshes (ClusterScene) or the dynamics (DynamicScene) where the scene has them, else here.
//   4. The virtual texture: each clipmap level's window follows the camera (in steps of kVtSnap texels), and
//      TerrainBake.hlsl bakes the tiles it uncovers from the material layers, a level at a time and only whole (its
//      window moves in the frame its tiles are baked), up to TerrainSettings::bakeTilesPerFrame a frame.
//   5. Deformation (with a virtual texture and the dynamics' bodies): the deformation map's window follows the camera
//      (Terrain.DeformClear zeroes what it uncovers), Terrain.Deform presses the ground the bodies stand on within the
//      regions the dynamics name (TerrainStampRegion: around the walker and the balls), before the vertices, and the
//      cut's nodes over those regions (or over deformed cells the window left) are made again in place: their
//      vertices, their CLAS, the BLAS (every node over a changed fine unit, so that neighbours still share their
//      edges). The cells' depths come back a few frames later (Terrain.DeformReadback) for the cut's errors
//      (TerrainDetailField), the regions counting as deformed until then.
//   6. Terrain.Ready, in frames that wrote anything: the resources back in the states the features read them in, and
//      the TLAS's token (slots::kSceneTlasBuilt) written, so that the compute queue's tracers (which read the terrain
//      untracked, through its instance) wait for these passes also in frames that build no TLAS.
//
// All of it lies in the description's coordinates (the heightfield's), never moved: the render origin
// (docs/architecture.md §8.29) is the terrain instance's transform alone, the origin's negation (MoveOrigin). A move
// writes that instance's InstanceData and TLAS instance in the next frame and builds no vertex, CLAS or BLAS again;
// the shaders that read the terrain's own coordinates (its slots' spheres, the virtual texture) go through the
// instance's translation. The cut and the virtual texture's windows follow the camera there (in double precision).
//
// Nothing traces the slots' old CLAS once this frame's passes start: the TLAS of the frame before is traced by the
// dynamics' steps alone (DynamicScene runs these passes after them), and every frame ends with the graphics queue
// waiting for the compute queue (RenderGraph).

#include "ScenePipelines.h"
#include "TemplateSurface.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/ClusterSettings.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Terrain.h"

#include <array>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace air::renderer
{

class ClusterScene;

class TerrainScene final : public SceneFramePasses
{
public:
    // `instance`: its InstanceData index and TLAS InstanceID (after the regular and the clustered instances).
    // `lod`: the clustered meshes' settings, whose pixel errors the terrain shares. `geometryVersion`:
    // GpuScene::geometryVersion, bumped in frames whose cut changes.
    TerrainScene(rhi::Device& device, const SceneDesc& desc, const TerrainSettings& settings,
                 const ClusterSettings& lod, u32 instance, u64* geometryVersion);
    ~TerrainScene() override;
    TerrainScene(const TerrainScene&) = delete;
    TerrainScene& operator=(const TerrainScene&) = delete;

    // Its InstanceData and TLAS instance (rhi::kTlasInstanceBytes, laid out as Scene writes the regular ones'): its
    // cluster BLAS, moved by the render origin's negation.
    gpu::InstanceData MakeInstanceData() const;
    void WriteTlasInstance(u8* out) const;
    // The scene's InstanceData (Scene's instances buffer), whose entry of the terrain it writes after a move.
    void SetSceneInstances(rhi::BufferHandle instances) { mSceneInstances = instances; }
    // The render origin moved (Scene::MoveOrigin: in the description's coordinates): the next frame writes the
    // terrain's InstanceData; its TLAS instance comes with the regular ones', which the TLAS's builder writes.
    void MoveOrigin(const WorldPosition& origin);
    // Building the TLAS itself: the regular instances' InstanceData and TLAS instances after a move, as
    // ClusterScene::MoveOrigin takes them (`descs` the TLAS's first ones, this terrain's last; `data` the scene's first
    // InstanceData, the regular instances'; `ranges` of descs, the ones to write), written by the next frame.
    void MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                     std::vector<std::pair<u32, u32>> ranges);
    // Who builds the TLAS: a DynamicScene (`dynamics`: it runs AddTerrainPasses itself, after its steps); else the
    // clustered meshes (`clusters`: AddFramePasses runs their passes after its own); else this, from `regular`: every
    // TLAS instance, its own last. With clustered meshes the terrain shares their memory-driven scale either way.
    void SetTlasBuilder(bool dynamics, ClusterScene* clusters, rhi::AccelStructHandle tlas,
                        std::span<const u8> regular);

    // SceneFramePasses: the terrain's passes, then the clustered meshes' (which build the TLAS) or its TLAS build.
    void AskForPipelines(const std::filesystem::path& shaderRoot) override;
    bool WaitForPipelines() override;
    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;
    // What the terrain's passes share with the part that builds the TLAS after them, each imported once in a frame's
    // graph: the scene's InstanceData (the import of the part that ran before, else the terrain's own where it writes
    // its entry, to hand on) and the TLAS's token (slots::kSceneTlasBuilt, the builder's), which Terrain.Ready writes.
    struct Handover
    {
        rdg::BufferRef instances;
        rdg::BufferRef tlasToken;
        // The dynamics' bodies after this frame's steps (none: no deformation this frame): the colliders (the walker's
        // feet first, `walkerFeet` of them), the balls, and where they may press the ground (x, z boxes: min x, min z,
        // max x, max z, relative to the render origin): the deformation stays within them.
        rdg::BufferRef colliders;
        rdg::BufferRef balls;
        u32 walkerFeet = 0;
        u32 ballCount = 0;
        std::span<const hlsl::float4> stampRegions;
    };
    // The terrain's passes alone: its cluster BLAS when this frame built it again (a TLAS built after them must
    // declare reading it, Access::AccelStructRead), else an invalid ref. A TLAS must be built after them also when
    // `handover.instances` comes back valid with Moved() (the render origin moved).
    rdg::BufferRef AddTerrainPasses(FrameContext& context, const std::filesystem::path& shaderRoot, Handover& handover);
    // This frame's passes wrote the terrain's InstanceData (the render origin moved).
    bool Moved() const { return mMovedFrame == mFrame && mFrame > 0; }

    void SetSettings(const TerrainSettings& settings, const ClusterSettings& lod);
    const TerrainStats& GetStats() const { return mStats; }
    // Pages or nodes the cut wanted and did not get yet (the next frames bring them).
    bool IsStreaming() const { return mStats.pagesWanted > 0 || mNodesWanted; }
    // Bumped in every frame that brings height pages into the pool (the sea's depth map is baked from them,
    // slots::kTerrainPagePool).
    u64 PagesVersion() const { return mPagesVersion; }
    const Terrain& GetTerrain() const { return *mTerrain; }

private:
    struct Pipelines
    {
        LazyComputePipeline vertices;
        LazyComputePipeline bake;
        LazyComputePipeline deform;
        ScenePipelines needed; // for the geometry
        bool loaded = false;
    };
    // The deformation (none without a virtual texture: nothing says how deep the ground gives).
    void CreateDeformation();
    // Its window for this camera (the tiles it uncovers to clear, the deformed cells it leaves to make again), the
    // depths read back, the regions to press (their tiles, their cells counted as deformed until a readback holds them)
    // and the cells' depths the cut's errors see.
    void PlanDeformation(const FrameContext& context, const Handover& handover);
    void ReadDeformation();
    // The fine units of the heightfield at x (description's coordinates), rounded down.
    i64 FineUnit(double x, double origin) const;
    void LoadPipelines(const std::filesystem::path& shaderRoot);
    gpu::ClusterTraversalConstants MakeView(const FrameContext& context, float lodScale) const;
    // The camera in the description's coordinates (the terrain's), from the GPU's relative to the render origin.
    WorldPosition CameraPosition(const FrameContext& context) const;
    // The page holding node (level, x, z)'s samples (mip `level`), and the node's first sample in it.
    // (Levels of the detail field: the detail levels read their level-0 ancestor's page.)
    u32 NodePage(u32 level, u32 x, u32 z) const;
    // The node's job for TerrainVertices.hlsl.
    gpu::TerrainVertexJob MakeJob(const TerrainNode& n, u32 slot) const;
    // Makes page `id` resident for this frame: already, or uploaded now when this frame's budget allows (or
    // `forced`) and the pool has room (a page no node used this frame makes way). False when it could not.
    bool EnsurePage(u32 id, bool forced);
    // The virtual texture's windows for this camera and the tiles to bake (mBakeTiles), their pages made resident.
    void PlanBake(const FrameContext& context, bool first);
    void CreateVirtualTexture(const SceneDesc& desc);

    rhi::Device& mDevice;
    std::shared_ptr<const Terrain> mTerrain;
    std::string mName;
    TerrainSettings mSettings;
    ClusterSettings mLod;
    u32 mInstance = 0;
    u32 mMaterial = 0;
    u64* mGeometryVersion = nullptr;
    Pipelines mPipelines;

    // Who builds the TLAS.
    bool mDynamics = false;
    ClusterScene* mClusters = nullptr;
    // The clustered meshes, whose memory-driven scale the terrain cuts at and reports its fill to (none: its own).
    ClusterScene* mLodShare = nullptr;
    std::unique_ptr<SurfaceTlas> mOwnTlas; // building the TLAS itself
    // The render origin in the description's coordinates (the instance's transform is its negation), and the
    // InstanceData to write after it moved.
    WorldPosition mOrigin;
    rhi::BufferHandle mSceneInstances;
    bool mInstanceMoved = false;
    u64 mMovedFrame = 0;

    // GPU resources: the pages, and the cut's clusters (TemplateSurface: the info buffer, the vertex pool, the
    // templates, the CLAS, the cluster BLAS and the raster views' draw list).
    rhi::BufferHandle mPagePool;  // ByteAddressBuffer: pages of kTerrainPageBytes
    rhi::BufferHandle mPageTable; // StructuredBuffer<uint>: per page, its place in the pool or kTerrainNoPage
    std::unique_ptr<TemplateSurface> mSurface;
    // The virtual texture (none: the plain material): its levels, and the layers it is baked from.
    rhi::TextureHandle mVtColor;
    rhi::TextureHandle mVtNormal;
    rhi::TextureHandle mLayerColor;
    rhi::TextureHandle mLayerSurface;
    rhi::TextureHandle mCover; // TerrainCover's maps with their mips (none without a cover)
    rhi::TextureHandle mCoverColor;
    std::vector<std::array<i32, 2>> mVtWindows; // per level, its window's first texel (kTerrainNoWindow: none yet)
    std::vector<std::array<u32, 2>> mBakeTiles; // this frame's
    std::vector<std::array<u32, 2>> mBakeLevel; // PlanBake's, of one level
    // Pages: per mip its first page, per page its place in the pool, per place its page and the frame it was used.
    std::vector<u32> mPageBase;
    std::vector<u32> mPageSlot;
    std::vector<u32> mPoolPage;
    std::vector<u64> mPoolUsed;
    std::vector<u32> mFreePool;
    u32 mPoolHand = 0; // the clock's hand looking for a place to evict
    u32 mPageBudget = 0;
    u32 mPagesUsed = 0; // places this frame's cut used
    u64 mPagesVersion = 0;

    TerrainCut mCut;
    // The heightfield's quadtree with its detail levels (what the cut selects from).
    std::unique_ptr<TerrainDetailField> mField;

    // The deformation: the map (fine units, wrapping) and its cells' record of depths on the GPU, read back a few
    // frames later; on the CPU, per cell of the window (wrapping) its depth read back and the frame until which a
    // region counts it as deformed, and what the cut's errors see (TerrainDetailField::Deformation: in the window's
    // order, with its pyramid).
    rhi::TextureHandle mDeformMap;
    rhi::BufferHandle mDeformCells;
    using CellBox = std::array<i32, 4>; // cells (fine units / kTerrainDeformCellUnits), inclusive: x0, z0, x1, z1
    struct DeformReadback
    {
        rhi::BufferHandle buffer;
        u64 frame = ~0ull;
        std::vector<CellBox> boxes; // the cells pressed that frame: all that may have changed in it
    };
    struct PendingCells
    {
        u64 until = 0; // the last frame they count as pressed to the deepest
        CellBox box;
    };
    std::vector<DeformReadback> mDeformReadbacks;
    u32 mDeformResolution = 0; // fine units a side (0: no deformation)
    u32 mCellSide = 0;
    i32 mWindowX = 0; // fine units
    i32 mWindowZ = 0;
    bool mWindowSet = false;
    std::vector<float> mCellDepth;
    std::vector<u64> mCellPending;
    std::vector<float> mFieldCells;          // the cells as the cut sees them, in the window's order, and their pyramid
    std::vector<CellBox> mFieldChanged;      // this frame: the cells whose value there may have changed
    std::vector<CellBox> mStampedCells;      // this frame's regions' cells
    std::vector<PendingCells> mPendingCells; // the regions' cells until a readback holds them
    u32 mDeformedCells = 0;
    float mDeepest = 0.0f;
    gpu::TerrainDeformHeader mDeformHeader{};
    bool mDeformHeaderDirty = false;
    bool mDeformWritten = false; // this frame's passes change the map: its cells are read back
    std::vector<u32> mClearTiles;
    std::vector<u32> mStampTiles;
    std::vector<std::array<i64, 4>> mRemadeBoxes; // fine units, inclusive: the cut's nodes over them are made again
    bool mRemadeCarry = false;                    // a cut that did not fit left them to the next

    // A frame's work, kept from frame to frame (cleared, never freed).
    std::vector<u32> mUploads; // pages
    std::vector<TerrainNode> mEntering;
    std::vector<u32> mEnteringCover; // per entering node, the level of what it replaces (TerrainSlotWord's change)
    std::vector<u32> mKeptSlots;     // per node of the cut, the slot it kept (classify), else kNone
    std::vector<gpu::TerrainVertexJob> mJobs;
    std::vector<u32> mRemade; // slots made again in place
    u32 mNewNodesAllowed = 0;
    u32 mNodesAllowed = 0;
    bool mNodesWanted = false;
    // The view the last cut was selected for (its frame left 0), whether that selection was granted every split it
    // asked for, and whether this frame's PlanDeformation changed what the cut's errors see: the same view over the
    // same field then selects the same cut, which is kept (AddTerrainPasses; a still camera selects nothing).
    gpu::ClusterTraversalConstants mCutView{};
    bool mCutSettled = false;
    bool mFieldTouched = true;
    bool mCutMade = false; // the last cut selected was made (its nodes have their slots)

    gpu::TerrainHeader mHeader{};
    bool mHeaderDirty = true;
    bool mPageTableDirty = true;
    bool mBuilt = false; // the BLAS
    u64 mFrame = 0;
    float mLodScale = 1.0f;
    u64 mLodHoldUntil = 0;
    float3 mLastCameraPosition{};
    float3 mLastCameraForward{};
    TerrainStats mStats;
};

} // namespace air::renderer
