#pragma once

// The rasterized first surface (docs/architecture.md §8.23, raytracing.raster): the path tracer takes the
// camera rays' first hits from a visibility buffer instead of tracing them, and the sun lights those
// surfaces through cascaded shadow maps (soft: a blocker search and a filter over the penumbra the sun's
// disc casts, PCSS). Shading stays the path tracer's: the trace kernel continues from the rasterized hit
// (kFlagRaster, PathTracerKernel.hlsli), so a frame differs from a traced one only by its sun shadows.
// Each frame, before PathTracer.Trace:
//   Raster.Cull      Compute: the camera's cut of the clusters (slots::kClusterDrawList, the same as
//                              the TLAS's) into its view, those behind last frame's depth pyramid deferred; the
//                              shadow cut (kClusterShadowDrawList) into the cascades it touches
//   Raster.Args      Compute: the views' mesh dispatches
//   Raster.Visibility      Raster: the mesh instances (meshlets culled as the clusters, RasterMeshlets.h; without
//                              mesh shaders by vertex pulling, culled on the CPU) and the clusters (mesh shaders)
//                              into ids (RG32_UINT) and depth, with the rays' jitter
//   Raster.Hzb       Compute, a pass per mip: the depth's pyramid (rasterOcclusion; so are the next 3)
//   Raster.CullLate  Compute: the deferred clusters it does not hide into the late list
//   Raster.ArgsLate  Compute: its mesh dispatch
//   Raster.VisibilityLate  Raster: those clusters, into the same targets
//   ShadowCascades.Render      Raster: the instances and clusters, depth only, into one layer per cascade (only
//                              when the maps change)
// or, with RasterSettings::virtualShadows, the virtual shadow maps' passes instead (VirtualShadowMaps.h).

#include "air/rdg/RenderGraph.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/RasterMeshlets.h"
#include "air/renderer/RasterSettings.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"

#include "air/renderer/VirtualShadowMaps.h"
#include "air/renderer/shader/RasterShared.h"
#include "air/renderer/shader/RaytracerShared.h"

#include <array>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace air::pt
{

class PrimaryRaster
{
public:
    explicit PrimaryRaster(rhi::Device& device);
    ~PrimaryRaster();

    PrimaryRaster(const PrimaryRaster&) = delete;
    PrimaryRaster& operator=(const PrimaryRaster&) = delete;

    void Initialize(const std::filesystem::path& shaderDir);
    u32 PrewarmGraphics();
    // The device rasterizes the scene: its meshes, and its clustered meshes, terrain and sea with mesh shaders.
    bool IsAvailable(const renderer::GpuScene& scene) const;
    // The same, asked by a frame that is to rasterize it: what clusters are drawn by, indirectly, is there too
    // (renderer::CreatePipelines).
    bool Create(const renderer::GpuScene& scene);
    // The device rasterizes any scene's (IsAvailable for a scene with clustered meshes).
    bool IsAvailable() const;

    struct Output
    {
        rdg::TextureRef visibility; // RG32_UINT: scene instance + 1 (0: nothing), HitInfo::primitive
        rdg::TextureRef shadowMaps; // D32_FLOAT array, a layer per cascade; invalid: the sun's shadows traced
        VirtualShadowMaps::Output virtualShadows; // valid instead of shadowMaps with RasterSettings::virtualShadows
        // The visibility buffer's depth and its view's world -> clip rows (with the jitter), for what is drawn into
        // the visibility buffer afterwards (the grass, Grass.h).
        rdg::TextureRef depth;
        hlsl::float4 clip[4] = {};
        float nearPlane = 0.0f; // metres: a depth is this over its view depth
        // The depth pyramid of what the early pass drew (with occlusion culling; else invalid): mip m's texels the
        // farthest depth of 2^(m + 1) x 2^(m + 1) pixels.
        rdg::TextureRef hzb;
        u32 hzbSrv = 0;
        u32 hzbMips = 0;
        bool clusterCutouts = false; // some of the clusters and the terrain drawn are of cutout materials
    };
    // What the scene's clustered plants sway by this frame (PlantSway.hlsli; Grass::BeginFrame makes it): the
    // GrassFrame in a buffer and the maps it names.
    struct Sway
    {
        u32 frame = air::gpu::kInvalidIndex; // kInvalidIndex: they rest
        u32 offset = 0;
        rdg::TextureRef windMap;
        rdg::TextureRef trampleMap;
        bool IsValid() const { return frame != air::gpu::kInvalidIndex; }
    };
    // This frame's passes for the trace's camera (with its jitter, in pixels from the centre, and its size)
    // under the frame's sky (no sun: no shadow maps); fills `raster` (FrameData::raster). `depthRead`: a pass after
    // these reads the depth as a texture (the grass's surfaces).
    Output AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Blackboard& blackboard,
                     const gpu::CameraData& camera, hlsl::float2 jitter, u32 width, u32 height,
                     const air::gpu::SkyData& sky, const RasterSettings& settings, gpu::RasterData& raster,
                     bool omitPanes, const Sway& sway, bool depthRead);
    // What PathTracer.Trace declares reading.
    static void DeclareReads(rdg::PassBuilder& builder, const Output& output);

private:
    auto VertexPipelines() { return std::array{&mVisibilityInstances, &mShadowInstances, &mShadowInstancesCutout}; }
    auto MeshPipelines()
    {
        return std::array{&mVisibilityClusters,     &mVisibilityClustersCutout, &mVisibilityHalves,
                          &mVisibilityHalvesCutout, &mVisibilityMeshlets,       &mVisibilityMeshletsCutout,
                          &mShadowClusters,         &mShadowClustersCutout};
    }
    bool MeshesAvailable() const;
    bool ClustersAvailable() const; // with mesh shaders

    struct InstanceInfo
    {
        hlsl::float3 lo; // world box, in the description's coordinates (mDescriptionToGpu moves it to the GPU's)
        hlsl::float3 hi;
        u32 indexCount = 0;
        bool cutout = false;
        bool dynamic = false; // moved by the scene's dynamics on the GPU (SceneDesc::dynamics): its box is unknown here
    };
    // Instances of one mesh the dynamics move, next to each other: drawn at once (SV_InstanceID after `first`), in the
    // camera's view only (they cast no shadow maps, which then stay cached while leaves blow about).
    struct DynamicRun
    {
        u32 first = 0;
        u32 count = 0;
        u32 indexCount = 0;
    };
    void UpdateInstances(const renderer::SceneDesc& desc, u64 version, bool omitPanes);
    // The mesh instances' meshlets (RasterMeshlets.h) on the GPU, made again with the instances.
    void UpdateMeshlets(const renderer::SceneDesc& desc);
    // RasterArgs.hlsl over lists firstList .. + listCount - 1.
    static void AddArgs(rdg::RenderGraph& graph, std::string_view name, const gpu::RasterCullConstants& cull,
                        rhi::PipelineHandle pipeline, rdg::BufferRef counts, rdg::BufferRef args, u32 firstList,
                        u32 listCount);
    // The mesh instances whose box a view's frustum touches.
    void CullInstances(const gpu::RasterView& view, std::vector<u32>& out) const;

    rhi::Device& mDevice;
    std::unique_ptr<VirtualShadowMaps> mVirtualShadows;
    renderer::LazyComputePipeline mCull;
    renderer::LazyComputePipeline mArgs;
    renderer::LazyComputePipeline mHzbBuild;
    renderer::LazyGraphicsPipeline mVisibilityInstances;
    renderer::LazyGraphicsPipeline mVisibilityClusters;
    renderer::LazyGraphicsPipeline mShadowInstances;
    renderer::LazyGraphicsPipeline mShadowInstancesCutout;
    renderer::LazyGraphicsPipeline mShadowClusters;
    // The camera's clusters through the pixel shader with the alpha test, where the scene has cutouts
    // (mClusterCutouts).
    renderer::LazyGraphicsPipeline mVisibilityClustersCutout;
    // The camera's clusters that split in halves (kClusterHalves, RasterClusterHalves.hlsl): two thread groups each.
    renderer::LazyGraphicsPipeline mVisibilityHalves;
    renderer::LazyGraphicsPipeline mVisibilityHalvesCutout;
    // The mesh instances' meshlets (RasterMeshlets.hlsl): opaque, and cutouts with the alpha test.
    renderer::LazyGraphicsPipeline mVisibilityMeshlets;
    renderer::LazyGraphicsPipeline mVisibilityMeshletsCutout;
    renderer::LazyGraphicsPipeline mShadowClustersCutout;
    bool mClusterCutouts = false;
    std::vector<InstanceInfo> mInstances;
    std::vector<DynamicRun> mDynamicRuns;
    // With mesh shaders (RasterSettings::meshlets) the mesh instances are drawn as meshlets, culled with the clusters
    // on the GPU: the meshes' meshlets, their vertices and triangles, every instance's (scene instance, meshlet)
    // entries and their count.
    struct MeshletBuffers
    {
        rhi::BufferHandle meshlets;
        rhi::BufferHandle vertices;
        rhi::BufferHandle triangles;
        rhi::BufferHandle entries;
        rhi::BufferHandle count;
        u32 entryCount = 0;
        bool cutouts = false; // an instance of a cutout material
    };
    MeshletBuffers mMeshlets;
    u64 mMeshletsBuilt = 0;           // the mInstancesBuilt they were made for
    hlsl::float3 mDescriptionToGpu{}; // this frame's GpuScene::DescriptionToGpu (the render origin)
    bool mOmitPanes = false;
    u64 mInstancesVersion = ~0ull;
    u64 mInstancesBuilt = 0; // how many times mInstances was made
    // The shadow maps persist: rendered again only when what they show changed (the camera's position, which
    // places the cascades and picks the clusters, the sun, the scene, the settings).
    rhi::TextureHandle mShadowMaps;
    rhi::Access mShadowAccess = rhi::Access::None;
    u32 mShadowSize = 0;
    u32 mShadowLayers = 0;
    std::vector<float> mShadowKey;
    u32 mShadowRenders = 0;
    // The depth pyramid of the camera's early pass (occlusion culling): it culls this frame's late pass and,
    // as the camera then saw it (mHzbView), next frame's early pass.
    rhi::TextureHandle mHzb;
    rhi::Access mHzbAccess = rhi::Access::None;
    u32 mHzbWidth = 0; // the depth's size it is built from
    u32 mHzbHeight = 0;
    u32 mHzbMips = 0;
    bool mHzbValid = false;
    gpu::RasterView mHzbView{};
    renderer::WorldPosition mHzbOrigin; // the render origin mHzbView's positions are relative to

public:
    u32 GetShadowRenders() const { return mShadowRenders; } // times the shadow maps were rendered
    VirtualShadowStats GetVirtualShadowStats() const { return mVirtualShadows->GetStats(); }
};

} // namespace air::pt
