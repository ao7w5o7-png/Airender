#pragma once

// The raster grass (docs/architecture.md §8.31, raytracing.grass): blades, and plants among them, made every frame
// around the camera by mesh shaders into the rasterized first surface's visibility buffer (PrimaryRaster), on the
// materials that grow it (renderer::Material::grass) as the scene's renderer::GroundCover says. Nothing is stored but
// maps that scroll with the camera and the plants' templates, and nothing of it is in the TLAS: rays see the ground
// under it. The scene's own clustered plants sway by the same wind and trample maps (renderer::PlantSway,
// PlantSway.hlsli). Each frame, before PrimaryRaster's passes (BeginFrame):
//   Grass.Ground      Compute: the ground maps' texels the camera moved over, and a share of the others in
//                     turn (all of them for a new scene), from rays straight down: height, normal, how much
//                     grows there, its colours, what stands above it, the shrubs' shade
//   Grass.Wind        Compute: the wind over the sward, its gusts in fronts
//   Grass.Trample     Compute: what is pressed down rises again; the dynamics' colliders (walker's legs, balls:
//                     slots::kDynamicsColliders) and GpuScene::pressers (characters) press it
// and after them (AddPasses):
//   Grass.Cull,       Compute: the blades' patches and the plants' cells around the camera, in its frustum and
//   Grass.CullPlants  not hidden, into mesh shader groups by their level of detail
//   Grass.Args        Compute: their dispatches
//   Grass.Plants,     Raster: into the visibility buffer and its depth
//   Grass.Blades
//   Grass.Surfaces    Compute: what each pixel shows of it into a record (GrassRecord.hlsli), all that the
//                     trace kernel, the hybrid's surfaces and the passes after them read of the grass
// and under its raster light (GrassSettings::rasterLight, AddLight):
//   VirtualShadow.*  The sun's virtual shadow maps where its pixels need them (VirtualShadowMaps)
//   Grass.Light       Compute: the sun's share that reaches each of its pixels
// Its indirect light is the caller's: the feature that keeps a radiance cache asks it (docs/architecture.md §8.31).

#include "air/rdg/RenderGraph.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/GrassSettings.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Wind.h"

#include "air/renderer/GrassPlants.h"
#include "air/renderer/GrassWindows.h"
#include "air/renderer/PrimaryRaster.h"
#include "air/renderer/VirtualShadowMaps.h"
#include "air/renderer/shader/GrassFrameShared.h"
#include "air/renderer/shader/RaytracerShared.h"

#include <array>
#include <filesystem>
#include <optional>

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
    bool PrewarmGraphics() { return mBlades.Get(mDevice).IsValid() && mPlants.Get(mDevice).IsValid(); }
    // The device has mesh shaders and inline ray tracing, and the shaders are there.
    bool IsAvailable() const;
    // Some material of the scene grows grass.
    static bool Grows(const renderer::SceneDesc& desc);
    // Some clustered plant of the scene gives way to the wind (renderer::PlantSway).
    bool HasSwayingPlants(const renderer::GpuScene& scene);

    struct Output
    {
        // RGBA32_UINT, GrassRecord.hlsli: what each pixel shows of the grass; invalid: no grass this frame.
        rdg::TextureRef records;
        PrimaryRaster::Sway sway; // BeginFrame's
        // R16_FLOAT (GrassLight.hlsl): the sun's share that reaches the records' surfaces, less than 0 where rays must
        // find it (no map knows, or no grass); invalid: rays find it everywhere.
        rdg::TextureRef light;
        std::array<rdg::TextureRef, 2> ground; // what GrassGroundAt reads (GrassGround.hlsli)
    };
    // The frame's data and maps for `frame`'s camera, where grass grows or clustered plants sway; fills `frame.grass`.
    PrimaryRaster::Sway BeginFrame(rdg::RenderGraph& graph, const renderer::GpuScene& scene,
                                   const renderer::Blackboard& blackboard, const GrassSettings& settings,
                                   gpu::FrameData& frame);
    // The grass itself, into the visibility buffer and depth of `raster`. The passes read the frame from the slot
    // `frameSlot` of the StructuredBuffer `frameData`.
    Output AddPasses(rdg::RenderGraph& graph, const PrimaryRaster::Output& raster, u32 frameData, u32 frameSlot,
                     const gpu::FrameData& frame);
    // Adds the grass's raster light to `out` (AddPasses') from the sun's shadow maps (made for its pixels too:
    // VirtualShadowMaps::Grass; invalid: no sun).
    void AddLight(rdg::RenderGraph& graph, const PrimaryRaster::Output& raster, const VirtualShadowMaps::Output& sun,
                  const gpu::FrameData& frame, u32 frameData, u32 frameSlot, Output& out);
    // What the passes that load the camera's hits declare reading.
    static void DeclareReads(rdg::PassBuilder& builder, const Output& output);

private:
    void CreateMaps();
    // The plants' templates of the scene's ground cover (made again when it changed), their quads on the GPU.
    rdg::BufferRef PreparePlants(rdg::RenderGraph& graph, const renderer::GroundCover& cover);

    // What BeginFrame leaves AddPasses: the data they share (written again with what the raster adds) and the maps.
    struct Pending
    {
        bool grows = false; // blades and plants to draw
        gpu::GrassFrame data{};
        rdg::UploadAllocator::Allocation upload;
        PrimaryRaster::Sway sway;
        rdg::TextureRef groundHeight;
        rdg::TextureRef groundCover;
        rdg::TextureRef groundColor;
        rdg::TextureRef groundHeads;
        rdg::TextureRef windMap;
        rdg::TextureRef trampleMap;
        rdg::BufferRef plantQuads;
        u32 instances = 0;
    };

    rhi::Device& mDevice;
    renderer::LazyComputePipeline mMaps;
    renderer::LazyComputePipeline mCull;
    renderer::LazyComputePipeline mSurfaces;
    renderer::LazyComputePipeline mLight;
    renderer::LazyGraphicsPipeline mBlades;
    renderer::LazyGraphicsPipeline mPlants;
    rhi::TextureHandle mGroundHeight;
    rhi::TextureHandle mGroundCover;
    rhi::TextureHandle mGroundColor;
    rhi::TextureHandle mGroundHeads;
    rhi::TextureHandle mWindMap;
    rhi::TextureHandle mTrampleMap;
    rhi::TextureHandle mSettledMap;
    rhi::Access mGroundAccess = rhi::Access::None;
    rhi::Access mWindAccess = rhi::Access::None;
    rhi::Access mTrampleAccess = rhi::Access::None;
    rhi::Access mSettledAccess = rhi::Access::None;
    bool mStarted = false;
    GrassWindows mGroundWindows;
    bool mGroundTraced = false; // the ground's maps hold the windows' ground: nothing else reads them while none grows
    i32 mTrampleWindow[2] = {0, 0};
    renderer::WorldPosition mOrigin; // the render origin the windows and mWind are relative to
    u64 mSceneVersion = 0;
    u64 mGeometryVersion = 0;
    u32 mFrame = 0;
    u32 mSettling = 0;     // frames for which the ground's maps are traced again faster: its geometry just changed
    bool mTrodden = false; // something pressed plants down since the maps started
    u64 mScene = 0;        // the scene of the frame before (GpuScene::serial)
    u64 mSwaysScene = 0;   // whether this scene had clustered plants that sway at this version
    u64 mSwaysVersion = ~0ull;
    bool mSways = false;
    Pending mPending;
    renderer::WindClock mClock;
    renderer::WindClock mPreviousClock;
    double mTime = 0.0;
    air::gpu::WindData mWind{};
    std::optional<renderer::GroundCover> mCover; // what mPlantSet was made of
    GrassPlantSet mPlantSet;
    rhi::BufferHandle mPlantQuads;
    rhi::Access mPlantQuadsAccess = rhi::Access::None;
};

} // namespace air::pt
