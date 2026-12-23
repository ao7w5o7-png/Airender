#pragma once

// The raster grass (docs/architecture.md §8.31, pathtracer.grass): blades made every frame around the camera by mesh
// shaders into the rasterized first surface's visibility buffer (PrimaryRaster), on the materials that grow it
// (renderer::Material::grass). Nothing is stored but two maps that scroll with the camera, and the blades are not in
// the TLAS: rays see the ground under them. The trace kernel and the ReSTIR passes make a hit blade again from its ids
// (GrassBlade.hlsli). Each frame, after PrimaryRaster's passes:
//   PathTracer.GrassGround   Compute: the ground map's texels the camera moved over (all of them when the scene
//                            changed) from rays straight down: height, normal, albedo, the material's grass density
//   PathTracer.GrassTrample  Compute: what pressed the blades rises again; the dynamics' colliders (walker's legs,
//                            balls: slots::kDynamicsColliders) press them away
//   PathTracer.GrassCull     Compute: the patches around the camera in its frustum into mesh shader groups, by
//                            their level of detail
//   PathTracer.GrassArgs     Compute: their dispatch
//   PathTracer.GrassBlades   Raster: the blades into the visibility buffer and its depth

#include "air/features/pathtracer/PathTracer.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Wind.h"

#include "PathTracerShared.h"

#include <filesystem>

namespace air::pt
{

class Grass
{
public:
    explicit Grass(rhi::Device& device);
    ~Grass();

    Grass(const Grass&) = delete;
    Grass& operator=(const Grass&) = delete;

    void Initialize(const std::filesystem::path& shaderDir);
    bool PrewarmGraphics() { return mBlades.Get(mDevice).IsValid(); }
    // The device has mesh shaders and inline ray tracing, and the shaders are there.
    bool IsAvailable() const;
    // Some material of the scene grows grass.
    static bool Grows(const renderer::SceneDesc& desc);

    struct Output
    {
        rdg::TextureRef groundMap; // invalid: no grass this frame
        rdg::TextureRef groundColor;
        rdg::TextureRef trampleMap;
    };
    // The frame's passes for the camera whose visibility buffer and depth (with `clip`, the jittered world -> clip
    // rows PrimaryRaster drew them with) the blades are drawn into; fills `data` (FrameData::grass, which the passes
    // read from the frame ring's slot `frameSlot` of the StructuredBuffer `frameData`).
    Output AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Blackboard& blackboard,
                     const GrassSettings& settings, hlsl::float3 eye, const hlsl::float4 clip[4],
                     rdg::TextureRef visibility, rdg::TextureRef depth, u32 frameData, u32 frameSlot,
                     gpu::GrassData& data);
    // What the passes that load hits (PathTracer.Trace) declare reading. (The ReSTIR passes read the maps too, as
    // they read the scene's buffers: they stay in SRVCompute after the trace's reads.)
    static void DeclareReads(rdg::PassBuilder& builder, const Output& output);

private:
    void CreateMaps();

    rhi::Device& mDevice;
    renderer::LazyComputePipeline mMaps;
    renderer::LazyComputePipeline mCull;
    renderer::LazyGraphicsPipeline mBlades;
    rhi::TextureHandle mGroundMap;
    rhi::TextureHandle mGroundColor;
    rhi::TextureHandle mTrampleMap;
    rhi::Access mGroundAccess = rhi::Access::None;
    rhi::Access mTrampleAccess = rhi::Access::None;
    bool mStarted = false;
    i32 mGroundOrigin[2] = {0, 0};
    i32 mTrampleOrigin[2] = {0, 0};
    renderer::WorldPosition mOrigin; // the render origin mGroundOrigin, mTrampleOrigin and mWind are relative to
    u64 mSceneVersion = 0;
    u64 mGeometryVersion = 0;
    renderer::WindClock mClock;
    air::gpu::WindData mWind{};
};

} // namespace air::pt
