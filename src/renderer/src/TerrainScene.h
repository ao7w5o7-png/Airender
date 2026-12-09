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
//   5. Terrain.Ready, in frames that wrote anything: the resources back in the states the features read them in, and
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

#include "air/rdg/RenderGraph.h"
#include "air/renderer/Scene.h"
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
    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;
    // What the terrain's passes share with the part that builds the TLAS after them, each imported once in a frame's
    // graph: the scene's InstanceData (the import of the part that ran before, else the terrain's own where it writes
    // its entry, to hand on) and the TLAS's token (slots::kSceneTlasBuilt, the builder's), which Terrain.Ready writes.
    struct Handover
    {
        rdg::BufferRef instances;
        rdg::BufferRef tlasToken;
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

private:
    struct Pipelines
    {
        LazyComputePipeline vertices;
        LazyComputePipeline bake;
        bool loaded = false;
    };
    void LoadPipelines(const std::filesystem::path& shaderRoot);
    gpu::ClusterTraversalConstants MakeView(const FrameContext& context, float lodScale) const;
    // The camera in the description's coordinates (the terrain's), from the GPU's relative to the render origin.
    WorldPosition CameraPosition(const FrameContext& context) const;
    // The page holding node (level, x, z)'s samples (mip `level`), and the node's first sample in it.
    u32 NodePage(u32 level, u32 x, u32 z) const;
    // Makes page `id` resident for this frame: already, or uploaded now when this frame's budget allows (or
    // `forced`) and the pool has room (a page no node used this frame makes way). False when it could not.
    bool EnsurePage(u32 id, bool forced);
    // The virtual texture's windows for this camera and the tiles to bake (mBakeTiles), their pages made resident.
    void PlanBake(const FrameContext& context, bool first);
    void CreateVirtualTexture(const SceneDesc& desc);
    u32& SlotOf(const TerrainNode& node)
    {
        return mSlotOf[node.level][size_t(node.z) * mTerrain->NodesPerSide(node.level) + node.x];
    }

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
    rhi::AccelStructHandle mTlas;
    u32 mTlasCount = 0;
    // The render origin in the description's coordinates (the instance's transform is its negation), and the
    // InstanceData to write after it moved; building the TLAS, the regular instances' moves to write too.
    WorldPosition mOrigin;
    rhi::BufferHandle mSceneInstances;
    bool mInstanceMoved = false;
    u64 mMovedFrame = 0;
    std::vector<gpu::InstanceData> mRegularData;
    std::vector<u8> mRegularMoves;
    std::vector<std::pair<u32, u32>> mRegularRanges;

    // GPU resources.
    rhi::BufferHandle mPagePool;        // ByteAddressBuffer: pages of kTerrainPageBytes
    rhi::BufferHandle mPageTable;       // StructuredBuffer<uint>: per page, its place in the pool or kTerrainNoPage
    rhi::BufferHandle mInfo;            // ByteAddressBuffer: TerrainHeader, the templates' triangles, a word per slot
    rhi::BufferHandle mVertexPool;      // ByteAddressBuffer: kTerrainNodeVertices TerrainVertex per slot
    rhi::BufferHandle mTemplateIndices; // host-visible: the templates' triangles, which their build reads
    rhi::BufferHandle mTemplates;       // the cluster templates, mTemplateStride apart
    rhi::BufferHandle mClasPool;        // a CLAS per slot, mClasStride apart
    rhi::BufferHandle mBlas;            // the cluster BLAS
    rhi::BufferHandle mScratch;         // the cluster operations'
    rhi::BufferHandle mRegularDescs;    // building the TLAS itself: every TLAS instance
    rhi::BufferHandle mTlasScratch;
    rhi::BufferHandle mTlasToken;
    rhi::BufferHandle mDrawList;  // StructuredBuffer<uint2>: the cut's (instance, slot) for raster views
    rhi::BufferHandle mDrawCount; // StructuredBuffer<uint>: [0]
    u32 mBoundsOffset = 0;        // the slots' spheres in the info buffer
    // The virtual texture (none: the plain material): its levels, and the layers it is baked from.
    rhi::TextureHandle mVtColor;
    rhi::TextureHandle mVtNormal;
    rhi::TextureHandle mLayerColor;
    rhi::TextureHandle mLayerSurface;
    std::vector<std::array<i32, 2>> mVtWindows; // per level, its window's first texel (kTerrainNoWindow: none yet)
    std::vector<std::array<u32, 2>> mBakeTiles; // this frame's
    std::vector<std::array<u32, 2>> mBakeLevel; // PlanBake's, of one level
    u64 mTemplateStride = 0;
    u64 mClasStride = 0;
    u64 mBlasBytes = 0;
    std::array<u32, gpu::kTerrainTemplates> mTemplateTriangles{};
    std::array<u32, gpu::kTerrainTemplates> mTemplateVertices{};
    std::vector<u8> mTemplateBytes; // kTerrainTemplates * kTerrainTemplateBytes, the info buffer's

    // Pages: per mip its first page, per page its place in the pool, per place its page and the frame it was used.
    std::vector<u32> mPageBase;
    std::vector<u32> mPageSlot;
    std::vector<u32> mPoolPage;
    std::vector<u64> mPoolUsed;
    std::vector<u32> mFreePool;
    u32 mPoolHand = 0; // the clock's hand looking for a place to evict
    u32 mPageBudget = 0;
    u32 mPagesUsed = 0; // places this frame's cut used

    // Slots: per level, per node, its slot (~0u: none); per slot its node, word and the frame it was in the cut.
    std::vector<std::vector<u32>> mSlotOf;
    std::vector<TerrainNode> mSlotNode;
    std::vector<u32> mSlotWord;
    std::vector<hlsl::float4> mSlotBounds;
    std::vector<u64> mSlotFrame;
    std::vector<u32> mFreeSlots;
    // The slots resting (TerrainScene.h's top), in the order they were freed: a ring of maxNodes from mRestingHead.
    struct RestingSlot
    {
        u32 slot = 0;
        u64 frame = 0; // freed in
    };
    std::vector<RestingSlot> mResting;
    u32 mRestingHead = 0;
    u32 mRestingCount = 0;
    std::vector<u32> mCutSlots; // the cut's
    u32 mSlotHigh = 0;          // slots below this have been used
    TerrainCut mCut;

    // A frame's work, kept from frame to frame (cleared, never freed).
    std::vector<u32> mUploads; // pages
    std::vector<TerrainNode> mEntering;
    std::vector<u32> mEnteringCover; // per entering node, the level of what it replaces (TerrainSlotWord's change)
    std::vector<gpu::TerrainVertexJob> mJobs;
    std::vector<rhi::InstantiateTemplateArgs> mInstantiate;
    std::vector<u64> mClasDestinations;
    std::vector<u64> mClasAddresses;
    std::vector<std::array<u32, 2>> mDrawEntries;
    u32 mNewNodesAllowed = 0;
    u32 mNodesAllowed = 0;
    bool mNodesWanted = false;

    gpu::TerrainHeader mHeader{};
    bool mHeaderDirty = true;
    bool mPageTableDirty = true;
    bool mSlotsDirty = true; // words and bounds
    bool mTemplatesBuilt = false;
    bool mBuilt = false; // the BLAS
    u64 mFrame = 0;
    float mLodScale = 1.0f;
    u64 mLodHoldUntil = 0;
    float3 mLastCameraPosition{};
    float3 mLastCameraForward{};
    TerrainStats mStats;
};

} // namespace air::renderer
