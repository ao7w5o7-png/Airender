#pragma once

// The clusters of a surface cut from a quadtree (QuadtreeCut; docs/architecture.md §8.30, §8.36). Internal to the
// renderer: the terrain (TerrainScene: vertices from height pages, made when a node enters the cut) and the sea
// (OceanScene: vertices from the cascades, made every frame where waves move them) each own one, and make the vertices;
// this makes the rest.
//
// A node of the cut is one cluster of kTerrainNodeVertices vertices in its slot of the vertex pool, its CLAS
// instantiated from the template of its stitched sides (TerrainTemplateTriangles) at the slot's place in the CLAS pool
// (explicit destinations; the slot is its geometry index), and the cluster BLAS is built over the cut's CLAS. The info
// buffer holds the owner's header, the templates' triangles, a word and a sphere per slot (TerrainShared.h's layout,
// which the shaders read through the instance: LoadTriangle, the raster views' culling); the draw list holds the cut's
// (instance, slot) pairs for raster views.
//
// Slots: a node keeps its slot while it stays in the cut with the same template; one entering, or meeting another set
// of coarser neighbours, takes another. The slot a node leaves rests, its vertices and word kept, before another node
// takes it: kSlotRestFrames while the pool has room, else until the slots resting longer are taken, and into the next
// frame unless the pool cannot hold both the cut and the nodes leaving it (ReSTIR rebuilds the surfaces of earlier
// frames' hits from slot and triangle, LoadSurface).

#include "TlasRefits.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/QuadtreeCut.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/TerrainShared.h"
#include "air/rhi/RHIDevice.h"

#include <array>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace air::renderer
{

class TemplateSurface
{
public:
    static constexpr u32 kNone = ~0u;
    static constexpr u32 kVertexBytes = gpu::kTerrainNodeVertices * u32(sizeof(gpu::TerrainVertex));

    // `debugName`: the buffers' (e.g. "scene.Terrain"); `passPrefix`: the passes' ("Terrain": Terrain.Clas, ...).
    // `fastTrace`: the BLAS's build preference (it is built again whenever the cut or a CLAS changes).
    TemplateSurface(rhi::Device& device, const std::string& debugName, const std::string& passPrefix, u32 maxNodes,
                    bool fastTrace);
    ~TemplateSurface();
    TemplateSurface(const TemplateSurface&) = delete;
    TemplateSurface& operator=(const TemplateSurface&) = delete;

    u32 MaxNodes() const { return mMaxNodes; }
    rhi::BufferHandle Info() const { return mInfo; }
    rhi::BufferHandle VertexPool() const { return mVertexPool; }
    rhi::BufferHandle Blas() const { return mBlas; }
    u32 BoundsOffset() const { return mBoundsOffset; }
    u32 TemplateTriangles(u32 mask) const { return mTemplateTriangles[mask]; }
    u64 ClasStride() const { return mClasStride; }
    u64 BlasBytes() const { return mBlasBytes; }
    u64 VertexPoolBytes() const { return u64(mMaxNodes) * kVertexBytes; }
    u64 ClasPoolBytes() const { return u64(mMaxNodes) * mClasStride; }

    // --- Slots, on the frame thread ---
    // A frame starts: slots that rested long enough are free again, and no CLAS is to be instantiated yet.
    void BeginFrame(u64 frame);
    // A node's slot (kNone: none).
    u32 SlotOf(const QuadtreeNode& node) const;
    // A node of the new cut keeps its slot when it has one with its template: true, and it stays in the cut this frame.
    bool Keep(const QuadtreeNode& node, u64 frame);
    // Keep's answer as the node's slot (kNone where it keeps none). A kept node marks only its own slot: calls for
    // different nodes may run at once.
    u32 KeepSlot(const QuadtreeNode& node, u64 frame);
    // The new cut is complete (every node kept or able to enter): the slots of the nodes that left it (gone, or with
    // another template) rest. Their number.
    u32 Leave(u64 frame);
    // A node entering the cut takes a slot (a free one, else the one resting longest) with its word (TerrainSlotWord)
    // and sphere (centre, radius) in the owner's coordinates.
    u32 Enter(const QuadtreeNode& node, u32 word, hlsl::float4 sphere, u64 frame);
    // The cut's slots in its order: each node's after Keep or Enter.
    void AddToCut(u32 slot) { mCutSlots.push_back(slot); }
    const std::vector<u32>& CutSlots() const { return mCutSlots; }
    u32 Word(u32 slot) const { return mSlotWord[slot]; }
    // A slot's word changes in place (its template kept: TerrainSlotMask must stay), uploaded with the others.
    void SetWord(u32 slot, u32 word)
    {
        mSlotWord[slot] = word;
        mSlotsDirty = true;
    }
    const QuadtreeNode& Node(u32 slot) const { return mSlotNode[slot]; }
    u32 RestingCount() const { return mRestingCount; }
    // The owner's coordinates changed (its nodes' keys name other places now): no node keeps its slot, the cut's slots
    // rest (what refers to them still finds their vertices) and every node of the next cut enters again.
    void Forget(u64 frame);

    // The slot's CLAS is instantiated this frame (it entered, or its vertices change).
    void Instantiate(u32 slot);
    u32 InstantiateCount() const { return u32(mInstantiate.size()); }

    // --- Passes ---
    struct Refs
    {
        rdg::BufferRef info;
        rdg::BufferRef vertices;
        rdg::BufferRef templates;
        rdg::BufferRef clas;
        rdg::BufferRef blas;
        rdg::BufferRef scratch;
        rdg::BufferRef drawList;
        rdg::BufferRef drawCount;
    };
    // The buffers imported into a frame's graph (once a frame), in their states between frames.
    Refs Import(rdg::RenderGraph& graph) const;
    // Before the owner's vertex pass: the templates (the first frame), the owner's header when given, the slots' words
    // and spheres when they changed, the draw list of `instance` when the cut changed. Whether it added anything.
    bool AddUploads(rdg::RenderGraph& graph, const Refs& refs, std::span<const u8> header, bool cutChanged,
                    u32 instance);
    // After it: the CLAS of the slots to instantiate (none: nothing), then the BLAS over the cut.
    bool AddClas(rdg::RenderGraph& graph, const Refs& refs);
    void AddBlas(rdg::RenderGraph& graph, const Refs& refs);
    // What a pass returning the buffers to their states between frames reads (the owner's Ready pass).
    static void DeclareReady(rdg::PassBuilder& b, const Refs& refs);

private:
    // Open addressing over node keys: a node's slot.
    size_t Find(u64 key) const;
    void Erase(u64 key);

    rhi::Device& mDevice;
    u32 mMaxNodes = 0;
    bool mFastTrace = false;
    std::string mTemplatesPass;
    std::string mClasPass;
    std::string mBlasPass;

    rhi::BufferHandle mInfo;            // ByteAddressBuffer: the owner's header, the templates' triangles, slot words
    rhi::BufferHandle mVertexPool;      // ByteAddressBuffer: kTerrainNodeVertices TerrainVertex per slot
    rhi::BufferHandle mTemplateIndices; // host-visible: the templates' triangles, which their build reads
    rhi::BufferHandle mTemplates;       // the cluster templates, mTemplateStride apart
    rhi::BufferHandle mClasPool;        // a CLAS per slot, mClasStride apart
    rhi::BufferHandle mBlas;            // the cluster BLAS
    rhi::BufferHandle mScratch;         // the cluster operations'
    rhi::BufferHandle mDrawList;        // StructuredBuffer<uint2>: the cut's (instance, slot) for raster views
    rhi::BufferHandle mDrawCount;       // StructuredBuffer<uint>: [0]
    u32 mBoundsOffset = 0;              // the slots' spheres in the info buffer
    u64 mTemplateStride = 0;
    u64 mClasStride = 0;
    u64 mBlasBytes = 0;
    std::array<u32, gpu::kTerrainTemplates> mTemplateTriangles{};
    std::array<u32, gpu::kTerrainTemplates> mTemplateVertices{};
    std::vector<u8> mTemplateBytes; // kTerrainTemplates * kTerrainTemplateBytes, the info buffer's
    bool mTemplatesBuilt = false;

    // Per slot its node, word, sphere and the frame it was in the cut; the free ones; per node key its slot.
    std::vector<QuadtreeNode> mSlotNode;
    std::vector<u32> mSlotWord;
    std::vector<hlsl::float4> mSlotBounds;
    std::vector<u64> mSlotFrame;
    std::vector<u32> mFreeSlots;
    std::vector<u64> mKeys; // the table: kEmptyKey where free
    std::vector<u32> mKeySlots;
    // The slots resting, in the order they were freed: a ring of maxNodes from mRestingHead.
    struct RestingSlot
    {
        u32 slot = 0;
        u64 frame = 0; // freed in
    };
    std::vector<RestingSlot> mResting;
    u32 mRestingHead = 0;
    u32 mRestingCount = 0;
    std::vector<u32> mCutSlots;
    u32 mSlotHigh = 0; // slots below this have been used
    bool mSlotsDirty = true;

    // A frame's work, kept from frame to frame (cleared, never freed).
    std::vector<rhi::InstantiateTemplateArgs> mInstantiate;
    std::vector<u64> mClasDestinations;
    std::vector<u64> mClasAddresses;
    std::vector<std::array<u32, 2>> mDrawEntries;
};

class OceanScene;

// Building the TLAS where no other part of the scene does (no clustered meshes, no dynamics): from every TLAS instance
// as the CPU wrote them (the regular ones, then the terrain's and the sea's), on the GPU in the frames a surface built
// its BLAS again or the render origin moved: a refit of the last build's tree where only a BLAS changed (TlasRefits).
// Owned by the surface whose passes run last (TerrainScene, OceanScene).
class SurfaceTlas
{
public:
    // `descs`: every TLAS instance (rhi::kTlasInstanceBytes each). `refits`: ClusterSettings::tlasRefits (the TLAS
    // made with allowUpdate when > 0).
    SurfaceTlas(rhi::Device& device, const std::string& debugName, rhi::AccelStructHandle tlas,
                std::span<const u8> descs, u32 refits);
    ~SurfaceTlas();
    SurfaceTlas(const SurfaceTlas&) = delete;
    SurfaceTlas& operator=(const SurfaceTlas&) = delete;

    u32 Count() const { return mCount; }
    // The regular instances' InstanceData and TLAS instances after the render origin moved, as ClusterScene::MoveOrigin
    // takes them (`descs` all of them, `data` the scene's first InstanceData, `ranges` of descs, the ones to write),
    // written by the next frame.
    void MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                     std::vector<std::pair<u32, u32>> ranges);
    // The TLAS's token (slots::kSceneTlasBuilt), imported once a frame before the surfaces' passes, which write it.
    rdg::BufferRef ImportToken(rdg::RenderGraph& graph) const;
    // After the surfaces' passes: the regular instances' moves (into `instances`, imported from `sceneInstances` when
    // invalid), then the TLAS when a surface built its BLAS again (`blas`, valid ones read), `moved`, or with `ocean`:
    // the sea came into the TLAS or left it (OceanScene::TracedChanged).
    void AddPasses(FrameContext& context, rdg::BufferRef token, rdg::BufferRef& instances,
                   rhi::BufferHandle sceneInstances, std::span<const rdg::BufferRef> blas, bool moved,
                   std::string_view passName, const OceanScene* ocean = nullptr);

private:
    rhi::Device& mDevice;
    rhi::AccelStructHandle mTlas;
    u32 mCount = 0;
    rhi::BufferHandle mDescs;
    rhi::BufferHandle mScratch;
    rhi::BufferHandle mToken;
    std::vector<gpu::InstanceData> mRegularData;
    std::vector<u8> mRegularMoves;
    std::vector<std::pair<u32, u32>> mRegularRanges;
    TlasRefits mRefits;
};

} // namespace air::renderer
