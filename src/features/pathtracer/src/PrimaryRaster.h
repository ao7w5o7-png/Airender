#pragma once

// The rasterized first surface (docs/architecture.md §8.23, pathtracer.raster): the path tracer takes the
// camera rays' first hits from a visibility buffer instead of tracing them, and the sun lights those
// surfaces through cascaded shadow maps (soft: a blocker search and a filter over the penumbra the sun's
// disc casts, PCSS). Shading stays the path tracer's: the trace kernel continues from the rasterized hit
// (kFlagRaster, PathTracerKernel.hlsli), so a frame differs from a traced one only by its sun shadows.
// Each frame, before PathTracer.Trace:
//   PathTracer.RasterCull      Compute: the camera's cut of the clusters (slots::kClusterDrawList, the same as
//                              the TLAS's) into its view, those behind last frame's depth pyramid deferred; the
//                              shadow cut (kClusterShadowDrawList) into the cascades it touches
//   PathTracer.RasterArgs      Compute: the views' mesh dispatches
//   PathTracer.Visibility      Raster: the mesh instances (vertex pulling, culled on the CPU) and the clusters
//                              (mesh shaders) into ids (RG32_UINT) and depth, with the rays' jitter
//   PathTracer.RasterHzb       Compute, a pass per mip: the depth's pyramid (rasterOcclusion; so are the next 3)
//   PathTracer.RasterCullLate  Compute: the deferred clusters it does not hide into the late list
//   PathTracer.RasterArgsLate  Compute: its mesh dispatch
//   PathTracer.VisibilityLate  Raster: those clusters, into the same targets
//   PathTracer.SunShadows      Raster: the instances and clusters, depth only, into one layer per cascade (only
//                              when the maps change)

#include "air/features/pathtracer/PathTracer.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Scene.h"
#include "air/renderer/ShaderLoader.h"

#include "PathTracerShared.h"
#include "RasterShared.h"

#include <filesystem>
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
    // The device rasterizes the scene: its meshes, and its clustered meshes with mesh shaders.
    bool IsAvailable(const renderer::GpuScene& scene) const;

    struct Output
    {
        rdg::TextureRef visibility; // RG32_UINT: scene instance + 1 (0: nothing), HitInfo::primitive
        rdg::TextureRef shadowMaps; // D32_FLOAT array, a layer per cascade; invalid: the sun's shadows traced
    };
    // This frame's passes for the trace's camera (with its jitter, in pixels from the centre, and its size)
    // under the frame's sky (no sun: no shadow maps); fills `raster` (FrameData::raster).
    Output AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Blackboard& blackboard,
                     const gpu::CameraData& camera, hlsl::float2 jitter, u32 width, u32 height,
                     const air::gpu::SkyData& sky, const RasterSettings& settings, gpu::RasterData& raster);
    // What PathTracer.Trace declares reading.
    static void DeclareReads(rdg::PassBuilder& builder, const Output& output);

private:
    struct InstanceInfo
    {
        hlsl::float3 lo; // world box
        hlsl::float3 hi;
        u32 indexCount = 0;
        bool cutout = false;
    };
    void UpdateInstances(const renderer::SceneDesc& desc, u64 version);
    // RasterArgs.hlsl over lists firstList .. + listCount - 1.
    static void AddArgs(rdg::RenderGraph& graph, std::string_view name, const gpu::RasterCullConstants& cull,
                        rhi::PipelineHandle pipeline, rdg::BufferRef counts, rdg::BufferRef args, u32 firstList,
                        u32 listCount);
    // The mesh instances whose box a view's frustum touches.
    void CullInstances(const gpu::RasterView& view, std::vector<u32>& out) const;

    rhi::Device& mDevice;
    renderer::LazyComputePipeline mCull;
    renderer::LazyComputePipeline mArgs;
    renderer::LazyComputePipeline mHzbBuild;
    renderer::LazyGraphicsPipeline mVisibilityInstances;
    renderer::LazyGraphicsPipeline mVisibilityClusters;
    renderer::LazyGraphicsPipeline mShadowInstances;
    renderer::LazyGraphicsPipeline mShadowInstancesCutout;
    renderer::LazyGraphicsPipeline mShadowClusters;
    std::vector<InstanceInfo> mInstances;
    u64 mInstancesVersion = ~0ull;
    const renderer::SceneDesc* mInstancesDesc = nullptr;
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

public:
    u32 GetShadowRenders() const { return mShadowRenders; } // times the shadow maps were rendered
};

} // namespace air::pt
