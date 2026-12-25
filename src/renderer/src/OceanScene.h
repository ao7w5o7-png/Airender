#pragma once

#include "air/renderer/CoastalState.h"

// The GPU side of a scene's sea (Ocean.h, OceanSurface.h, docs/architecture.md §8.36). Internal to the renderer: Scene
// owns one when its description has a sea (SceneDesc::sea).
//
// A frame, before the TLAS is built:
//   1. The cascades at the frame's time (the sea moves by OceanSettings::timeStep a frame): Ocean.Spectrum (the modes'
//      heights and the spectra of the eight fields), Ocean.FftRows and Ocean.FftColumns (the inverse FFTs, into the
//      displacement's and derivatives' mip 0), Ocean.Foam (folding crests add foam, the foam fades; the slopes'
//      moments), Ocean.Mips. Ocean is their CPU twin. The displacement alternates between two textures, so that the
//      shading finds the frame before's (motion vectors).
//   2. The cut, on the frame thread (QuadtreeCut over the OceanSurface): the coarsest nodes whose error the camera
//      cannot see at the clustered meshes' pixel error, restricted and stitched, its nodes in slots as the terrain's
//      (TemplateSurface).
//   3. Over a terrain, Ocean.Depth: the depth map's levels (OceanShared.h's shallow water) where the camera moved them
//      or the terrain's height pages changed, from those pages.
//   4. Ocean.Vertices: the vertices of the nodes entering the cut and, in frames the sea moves, of every node with
//      waves (below OceanSurface::FlatLevel), from the cascades at each vertex's filter level and the shallow water's
//      factors (OceanSurface.hlsli). Flat nodes are made once. In frames whose rays ask for the sea's triangles
//      (slots::kSeaRays) their CLAS are instantiated (Ocean.Clas) and the cluster BLAS is built over the cut
//      (Ocean.Blas); in the others the sea is not in the TLAS.
//   5. Ocean.Ready: the resources back in the states the features read them in, and the TLAS's token written.
// A sea standing still (timeStep 0) under a camera that does not move makes nothing.
//
// Positions: the vertices are relative to the surface's anchor (x and z) and the description's zero (y). The anchor is
// a point of a 4096 m grid near the render origin (docs/architecture.md §8.29), in the description's coordinates, and
// the sea's instance is placed at the anchor less the render origin (Translation). A move of the render origin changes
// that translation alone; only one more than a grid step away from the anchor moves the anchor too, and every node is
// made again relative to the new one (the cascades' phases come from the anchor in double precision: the same sea
// anywhere in the scene, and wherever SceneDesc::origin puts the scene). What samples the sea at a point in the GPU's
// coordinates takes the translation off first (DynamicsCommon.hlsli's DynamicsWater).
//
// Who builds the TLAS (the sea's instance after the terrain's, the last regular one): a DynamicScene (it runs
// AddOceanPasses after its steps), else this, which runs a terrain's passes first and then hands over to the clustered
// meshes (ClusterScene) or builds the TLAS itself (SurfaceTlas).

#include "ScenePipelines.h"
#include "TemplateSurface.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/ClusterSettings.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/Ocean.h"
#include "air/renderer/OceanSurface.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace air::renderer
{

class ClusterScene;
class TerrainScene;

class OceanScene final : public SceneFramePasses
{
public:
    // `instance`: its InstanceData index and TLAS InstanceID (after every other one). `lod`: the clustered meshes'
    // settings, whose pixel errors the sea's cut takes. `geometryVersion`, `motionVersion`: GpuScene's, bumped in
    // frames whose cut changes (the sea standing still) or whose sea moves.
    OceanScene(rhi::Device& device, const SceneDesc& desc, const OceanSettings& settings, const ClusterSettings& lod,
               u32 instance, u64* geometryVersion, u64* motionVersion);
    ~OceanScene() override;
    OceanScene(const OceanScene&) = delete;
    OceanScene& operator=(const OceanScene&) = delete;

    // Its InstanceData and TLAS instance (rhi::kTlasInstanceBytes, laid out as Scene writes the regular ones').
    // The TLAS instance has no BLAS while no ray asks for the sea's triangles (slots::kSeaRays).
    gpu::InstanceData MakeInstanceData() const;
    void WriteTlasInstance(u8* out) const;
    // This frame's passes put the sea into the TLAS or took it out, or are the first: whoever builds it writes the
    // instance (the last of the regular ones, `count` in `descs`), after the moves of the render origin, and builds it
    // anew.
    bool TracedChanged() const { return mTracedChanged; }
    void AddTlasInstance(rdg::RenderGraph& graph, rdg::BufferRef descs, u32 count) const;
    void SetSceneInstances(rhi::BufferHandle instances) { mSceneInstances = instances; }
    // The render origin moved (Scene::MoveOrigin, in the description's coordinates): the anchor follows it, the next
    // frame makes every node again and writes the sea's InstanceData; its TLAS instance comes with the regular ones'.
    void MoveOrigin(const WorldPosition& origin);
    // Building the TLAS itself: the regular instances' InstanceData and TLAS instances after a move (SurfaceTlas).
    void MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                     std::vector<std::pair<u32, u32>> ranges);
    // Who builds the TLAS: a DynamicScene (`dynamics`: it runs AddOceanPasses itself, after a terrain's); else this,
    // after `terrain`'s passes (none: no terrain; it was told the dynamics build it), then the clustered meshes'
    // (`clusters`: they build it), else from `regular`: every TLAS instance, the sea's last.
    void SetTlasBuilder(bool dynamics, TerrainScene* terrain, ClusterScene* clusters, rhi::AccelStructHandle tlas,
                        std::span<const u8> regular);
    // The terrain under the sea (its passes run before the sea's in every frame): the depth map's heights.
    void SetSeabed(const TerrainScene* terrain);

    // SceneFramePasses: a terrain's passes, the sea's, then the clustered meshes' (which build the TLAS) or its build.
    void AskForPipelines(const std::filesystem::path& shaderRoot) override;
    bool WaitForPipelines() override;
    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;
    // What the passes share with the part that builds the TLAS after them (TerrainScene::Handover's).
    struct Handover
    {
        rdg::BufferRef instances;
        rdg::BufferRef tlasToken;
    };
    // The sea's passes alone: its cluster BLAS when this frame built it again (a TLAS built after them reads it), else
    // an invalid ref. A TLAS must be built after them also when Moved().
    rdg::BufferRef AddOceanPasses(FrameContext& context, const std::filesystem::path& shaderRoot, Handover& handover);
    // This frame's passes wrote the sea's InstanceData (the render origin moved).
    bool Moved() const { return mMovedFrame == mFrame && mFrame > 0; }
    // A frame made the sea (its info buffer holds a header).
    bool Built() const { return mBuilt; }
    // Its triangles were in the TLAS in the last frame.
    bool Traced() const { return mTraced; }
    // The waves' fields are the whole of its surface: an analytic coast's swell and a mover's wake are its vertices'
    // alone. (A sea that has these is in the TLAS in every frame.)
    bool InFields() const { return mInFields; }
    // The sea's buffers and fields in a frame's graph, imported once a frame (by the first to ask: the dynamics' steps,
    // which read the last frame's fields, else its passes). The displacement of the frame before is [mParity ^ 1].
    struct Fields
    {
        TemplateSurface::Refs refs;
        rdg::TextureRef displacement[2];
        rdg::TextureRef derivatives;
        rdg::TextureRef shading;
        rdg::TextureRef depth; // over a terrain
    };
    const Fields& ImportFields(rdg::RenderGraph& graph);
    // The last frame's fields in its graph (valid until that graph is executed) and which displacement it made.
    const Fields& LastFields() const { return mFields; }
    u32 Parity() const { return mParity; }
    // The cut's slots, and per slot its node and the corners its vertices were made with (OceanSurface::Job).
    const TemplateSurface& Clusters() const { return *mClusters; }
    u32 SlotCorners(u32 slot) const { return mSlotCorners[slot]; }
    // What a pass reading the surface's fields through the info buffer reads (the dynamics' steps).
    static void DeclareFieldReads(rdg::PassBuilder& b, const Fields& fields);

    // The settings apply from the next frame (maxNodes: the pools are made once; startTime before the first).
    void SetSettings(const OceanSettings& settings, const ClusterSettings& lod);
    // The seconds the sea moves on in a frame (Scene::SetTimeStep; 0: it stands still, and nothing is made again).
    void SetTimeStep(float seconds) { mTimeStep = std::max(seconds, 0.0f); }
    // Where its surface lay relative to the render origin, and the seconds it moved, in the last frame (what the
    // dynamics' bodies float on: they step before the sea's passes, on the fields the last frame made).
    hlsl::float3 LastTranslation() const { return mLastTranslation; }
    // The geomorph the nodes of the last frame's cut were made with.
    const gpu::OceanMorph& LastMorph() const { return mMorph; }
    float LastTimeStep() const { return mLastTimeStep; }
    // The waves follow the scene's wind (SceneDesc::dynamics.wind) from the next frame.
    void SetWind(const Wind& wind);
    const OceanStats& GetStats() const { return mStats; }
    const OceanWaves& Waves() const { return mWaves; }
    const OceanDesc& Desc() const { return mDesc; }
    // The sea's time at the last frame (seconds), and the surface that frame made (its anchor and constants).
    double Time() const { return mTime; }
    void SetCoast(const CoastalState& state) { mCoast = state; }
    const OceanSurface& Surface() const { return *mSurface; }
    // The header of the sea's info buffer as the last frame wrote it (OceanShared.h: the fields' bindless indices).
    const gpu::OceanHeader& Header() const { return mHeader.ocean; }
    rhi::BufferHandle Info() const { return mClusters->Info(); }

private:
    struct Pipelines
    {
        LazyComputePipeline spectrum;
        LazyComputePipeline fft;
        LazyComputePipeline foam;
        LazyComputePipeline mips;
        LazyComputePipeline vertices;
        LazyComputePipeline depth;
        LazyComputePipeline wake;
        ScenePipelines needed; // for the geometry
        bool loaded = false;
    };
    void LoadPipelines(const std::filesystem::path& shaderRoot);
    // The CPU side of the waves (the spectrum's modes and the surface's levels) from mWaves.
    void MakeWaves();
    // Where the sea's instance lies relative to the render origin.
    hlsl::float3 Translation() const;
    gpu::ClusterTraversalConstants MakeView(const FrameContext& context, hlsl::float3 camera, float lodScale) const;
    void AddSimulationPasses(FrameContext& context, float dt, bool restart, rdg::TextureRef displacement,
                             rdg::TextureRef derivatives, rdg::TextureRef shading);
    // The depth map's levels this frame bakes again (bits), for a camera at `camera` (the sea's coordinates).
    u32 PlanDepth(hlsl::float3 camera);
    void AddDepthPass(FrameContext& context, u32 levels, rdg::TextureRef depth);
    void WriteHeader();
    struct WakeRefs
    {
        rdg::TextureRef field, air, detail;
        float meshWeight = 0.f;
    };
    WakeRefs AddWake(FrameContext& context, float dt, hlsl::float3 camera);

    rhi::Device& mDevice;
    std::string mName;
    OceanDesc mDesc;
    Wind mWind;
    OceanWaves mWaves; // the description's, with the scene's wind
    OceanSettings mSettings;
    ClusterSettings mLod;
    float mTimeStep = 1.0f / 60.0f;
    hlsl::float3 mLastTranslation{};
    float mLastTimeStep = 0.0f;
    u32 mInstance = 0;
    u64* mGeometryVersion = nullptr;
    u64* mMotionVersion = nullptr;
    Pipelines mPipelines;
    std::unique_ptr<Ocean> mOcean;
    CoastalState mCoast;
    coast::CoastParameters mCoastParameters{};
    WorldPosition mCoastWorldOrigin;
    std::unique_ptr<OceanSurface> mSurface;
    QuadtreeCut mCut;
    std::unique_ptr<TemplateSurface> mClusters;
    std::vector<u32> mSlotCorners; // per slot, the corners its vertices were made with (OceanSurface::Corners)
    gpu::OceanMorph mMorph{};      // the geomorph they were made with

    // The depth map (OceanShared.h's shallow water): its levels' texel (0, 0) corners in the description's coordinates
    // (x, z), and the terrain's pages they were baked from (TerrainScene::PagesVersion).
    const TerrainScene* mSeabed = nullptr;
    float mHeightBase = 0.0f; // the terrain's samples' height base and step
    float mHeightStep = 1.0f;
    rhi::TextureHandle mDepth; // R32F, kOceanDepthResolution^2, a slice per level
    double mDepthOrigin[2][2] = {};
    bool mDepthBaked[2] = {false, false};
    u64 mDepthPages = ~0ull;
    u64 mDepthVersion = 0; // bumped by every bake: the nodes with waves are made again

    // Who builds the TLAS.
    TerrainScene* mTerrain = nullptr;
    ClusterScene* mClusterScene = nullptr;
    std::unique_ptr<SurfaceTlas> mOwnTlas;
    WorldPosition mOrigin; // the render origin in the description's coordinates
    rhi::BufferHandle mSceneInstances;
    bool mInstanceMoved = false;
    bool mAnchorMoved = false;
    u64 mMovedFrame = 0;

    // The cascades: the modes (h0 and conj(h0(-k)) per point, then the frequencies), the twiddles, the spectra the
    // FFTs transform in place, and the fields (Texture2DArray, a slice per cascade, every mip).
    rhi::BufferHandle mModes;
    rhi::BufferHandle mTwiddles;
    rhi::BufferHandle mSpectra;
    rhi::TextureHandle mDisplacement[2]; // RGBA32F: Dx, Dy, Dz, Jxz, this frame's in [mParity]
    rhi::TextureHandle mDerivatives;     // RGBA32F: hx, hz, Jxx, Jzz
    rhi::TextureHandle mShading;         // RGBA16F: hx^2, hz^2, hx hz, foam
    u32 mParity = 0;
    bool mHavePrevious = false; // the other displacement texture holds the frame before's
    bool mModesDirty = true;    // the modes are to be uploaded
    bool mWavesChanged = false;
    u64 mTextureBytes = 0;
    float mSignificantHeight = 0.0f;

    gpu::OceanSceneHeader mHeader{};
    // A non-periodic patch in description space. Only the addressing of its history moves with the hull.
    std::array<rhi::TextureHandle, 2> mWakeFields;
    std::array<rhi::TextureHandle, 2> mWakeAir;
    rhi::TextureHandle mWakeDetail;
    bool mWakeDetailReady = false;
    u32 mWakeIndex = 0;
    u32 mWakeMover = ~0u;
    hlsl::float2 mWakePosition{};
    hlsl::float2 mWakeCentre{};
    hlsl::float2 mWakeVelocity{};
    float mWakeHeight = 0.0f;
    float mWakeHull = 0.0f;
    float mWakeRemaining = 0.0f;
    Fields mFields;
    bool mFieldsImported = false; // this frame (until its passes end)
    double mTime = 0.0;
    u64 mFrame = 0;
    bool mBuilt = false;
    bool mTraced = false; // its cluster BLAS is this frame's, and in the TLAS
    bool mInFields = true;
    bool mTracedChanged = false;
    float mLodScale = 1.0f; // the memory-driven scale (NextClusterLodScale over the slots' fill)
    u64 mLodHoldUntil = 0;
    hlsl::float3 mLastCamera{};
    hlsl::float3 mLastForward{};
    std::vector<gpu::OceanVertexJob> mJobs; // a frame's, kept (cleared, never freed)
    OceanStats mStats;
};

} // namespace air::renderer
