#pragma once

// A scene as features read it on the GPU: the acceleration structure, the tables and textures Scene (Scene.h) keeps
// current. The description behind it is GpuScene::desc: a feature that reads it includes SceneDesc.h.

#include "air/renderer/Camera.h"
#include "air/renderer/shader/CloudShared.h"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/FogShared.h"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/SkyShared.h"
#include "air/renderer/shader/VolumeBricksShared.h"
#include "air/renderer/shader/VolumeShared.h"
#include "air/rhi/RHITypes.h"

#include <filesystem>
#include <vector>

namespace air::gpu
{
struct ParticleRun; // shader/ParticleShared.h
}

namespace air::renderer
{

struct FrameContext; // RenderFeature.h
struct SceneDesc;    // SceneDesc.h

// Work a scene does on the GPU every frame before the features: clustered meshes stream, pick their
// level of detail and build this frame's TLAS (ClusterScene). FrameRunner calls it.
class SceneFramePasses
{
public:
    virtual ~SceneFramePasses() = default;
    // Before AddFramePasses, every frame: has the pipelines created that build the scene's geometry, then waits for
    // them (at the first frame; in two steps, so that all of a scene's are compiled side by side). False where the
    // driver refused one: the frame goes on without AddFramePasses, and the TLAS stays the one the scene was loaded
    // with. The GPU acts on what these pipelines write, and must not on what a refused one left unwritten.
    virtual void AskForPipelines(const std::filesystem::path& shaderRoot) { (void)shaderRoot; }
    virtual bool WaitForPipelines() { return true; }
    virtual void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) = 0;
};

// The scene's particles this frame as the passes that draw them find them (ParticleScene, docs/architecture.md §8.44):
// the frame's tables in upload memory (gpu::ParticleFrame) and which of its runs hold sprites; the pool itself is
// slots::kParticleStates.
struct ParticleView
{
    u32 frameData = 0; // ByteAddressBuffer
    u32 frameOffset = 0;
    u32 firstRun = 0;
    u32 runCount = 0;                       // 0: nothing to draw
    const gpu::ParticleRun* runs = nullptr; // these, as long as the frame is put together
    u32 groups = 0;                         // of gpu::kParticleGroup of their slots
    u32 particles = 0;                      // the slots: at most so many live
    u32 slots = 0;                          // of the pool
    // ByteAddressBuffer: gpu::ParticleShadeData, the shadows they and the gases cast (shader/ParticleShade.hlsli);
    // gpu::kInvalidIndex: none do. The same without the gases', for what tracks these as media of the fog.
    u32 shade = gpu::kInvalidIndex;
    u32 shadeTracked = gpu::kInvalidIndex;
    float shadeShare =
        1.0f; // of the particles that cast them so many stand for all (gpu::ParticleShadeConstants::share)
};

struct GpuScene
{
    // Set by a scene whose TLAS is built on the GPU: anew every frame with clustered meshes (`clustered`), in the
    // frames things move with dynamics (SceneDesc::dynamics).
    SceneFramePasses* framePasses = nullptr;
    bool clustered = false;
    bool streamedPlantsSway = false; // a world's cells have brought clustered plants that do (ClusterInstance::sway)
    rhi::AccelStructHandle tlas;
    rhi::BufferHandle instances; // StructuredBuffer<gpu::InstanceData>, indexed by InstanceID()
    rhi::BufferHandle materials; // StructuredBuffer<gpu::MaterialData>
    // StructuredBuffer<gpu::TextureSetData> of bindless colour, surface and normal spread indices.
    // One per SceneDesc::textureSets entry, at least one element.
    rhi::BufferHandle textureSetTable;
    bool coatedMaterials = false;     // some material wears a clear coat (Material::coat)
    bool mirrorMaterials = false;     // some material is a mirror (Material::mirror)
    bool subsurfaceMaterials = false; // some material scatters beneath its surface (Material::subsurfaceRadius)
    bool waterMaterials = false;      // some material is water (Material::water)
    bool emissiveMaterials = false;   // some material emits (Material::emissionNits), in the light list or not
    // The description the scene was made from, kept current by its edits: for features that need the
    // materials on the CPU.
    const SceneDesc* desc = nullptr;
    u64 serial = 0; // no other scene of the process has it: another scene may lie where the last one did
    // Seconds the frame advances the scene's motion (Scene::SetTimeStep): its dynamics, the raster grass's wind.
    float timeStep = 0.0f;
    // What presses the plants on the ground down besides the dynamics' bodies (Scene::SetGroundPressers and the scene's
    // figures' limbs): this frame's capsules, relative to the render origin.
    std::vector<gpu::Collider> pressers;
    rhi::BufferHandle lights;    // StructuredBuffer<gpu::LightTriangle>, at least one element
    rhi::BufferHandle lightTree; // StructuredBuffer<gpu::LightTreeNode> over `lights`, at least one node
    // StructuredBuffer<uint> per instance: its first entry in `lights`, gpu::kInvalidIndex if it does
    // not emit. Written together with `materials` and `lights`, so the three always agree.
    rhi::BufferHandle instanceLights;
    u32 lightCount = 0;
    float lightPower = 0.0f; // total emitted power of lightCount triangles (watts-like, luminance * area * pi)
    // StructuredBuffer<gpu::LightGroup>, one per emissive instance (at least one element), written with
    // `lights`; `lightGroups` is the same on the CPU (empty without emitters), and `lightTriangles`
    // the triangles of `lights`.
    rhi::BufferHandle lightGroupTable;
    std::vector<gpu::LightGroup> lightGroups;
    std::vector<gpu::LightTriangle> lightTriangles;
    float3 boundsMin{}; // the box around the geometry (SceneBounds)
    float3 boundsMax{};
    // The box around every place where movers were in sight, as far as 8 km from the render origin: it only grows.
    // moversMin > moversMax while there was none.
    float3 moversMin = float3(1e30f);
    float3 moversMax = float3(-1e30f);
    gpu::SkyData sky{};         // the sun and how to read skyTable (uniform radiance when width == 0)
    rhi::BufferHandle skyTable; // StructuredBuffer<float>: 3 per texel, at least 3
    // The aerial perspective tables (RGBA16F Texture3D, SkyShared.h; none without a physical sky).
    // Their bindless indices in `sky` are left to the features.
    rhi::TextureHandle aerialInscatter;
    rhi::TextureHandle aerialTransmittance;
    rhi::TextureHandle aerialMultiple;
    // The cloud layer (enabled == 0: none, and no resources). Its bindless indices are left to the
    // features: they read the base and detail textures (R8_UNORM Texture3D) and the majorants
    // (StructuredBuffer<float>) laid out as CloudShared.h describes.
    gpu::CloudData clouds{};
    rhi::TextureHandle cloudBase;
    rhi::TextureHandle cloudDetail;
    rhi::BufferHandle cloudMajorants;
    // The volumes that are enabled and loaded, in the order of SceneDesc::volumes, with the bindless
    // indices of their density (R16_FLOAT Texture3D) and majorants (StructuredBuffer<float>) filled
    // in, as VolumeShared.h lays them out; `volumeTable` holds the same on the GPU
    // (StructuredBuffer<gpu::VolumeData>; none without volumes).
    std::vector<gpu::VolumeData> volumes;
    rhi::BufferHandle volumeTable;
    // Their real-time view (VolumeBricksShared.h), in the same order and with the bindless indices of
    // the bricks and the occlusion texture filled in: a gpu::VolumeMarchData per volume in
    // `volumeMarchTable` and its kVolumeLevels gpu::VolumeBrickLevel in `volumeLevelTable`
    // (StructuredBuffers; none without volumes).
    std::vector<gpu::VolumeMarchData> volumeMarch;
    std::vector<gpu::VolumeBrickLevel> volumeLevels;
    rhi::BufferHandle volumeMarchTable;
    rhi::BufferHandle volumeLevelTable;
    // The fog's media (SceneDesc::fog; shader/FogShared.h, docs/architecture.md §8.38), relative to the render origin:
    // the layer, the fog volumes, the particles' gases (whose densities ParticleScene moves on the GPU: kFogGrid, their
    // textures' bindless indices filled in), and the same on the GPU (StructuredBuffer<gpu::FogMedium>; none without
    // fog). Their noise drifts at `fogWind` (m/s: the dynamics' wind times Fog::drift).
    std::vector<gpu::FogMedium> fog;
    rhi::BufferHandle fogTable;
    float3 fogWind{};
    ParticleView particles; // of the frame whose framePasses ran last
    u64 version = 0;        // bumped whenever anything that changes the image changes; no two scenes share one
    // Bumped when clustered meshes' groups stream in or out (their level of detail changed): what is
    // rendered from the geometry itself starts again (accumulated images, shadow maps), but not the reuse
    // of earlier frames (ReSTIR, denoisers, radiance caches), whose per-pixel checks take a level of detail
    // changing under them like any other motion. (As part of `version` it reset all of them in every frame a
    // moving camera streamed: no temporal reuse at all, the image shimmering and a frame 14 ms slower.)
    u64 geometryVersion = 0;
    // Bumped in frames the scene's dynamics (Dynamics.h) may have moved instances (InstanceData::flags &
    // kInstanceMoving, whose previousToWorld give their motion): an accumulated image starts again, while the reuse of
    // earlier frames follows them through their motion vectors.
    u64 motionVersion = 0;
    // Bumped in frames a gas volume stepped (ParticleGasScene): an accumulated image starts again (nothing else depends
    // on it).
    u64 gasVersion = 0;
    // Instances that move are in view: movers, leaves, sea or thrown balls (a rasterized first surface's shadow maps
    // leave them out and trace them instead; kFlagRasterMovers).
    bool movers = false;
    // Bumped in frames in which something that moves and casts a shadow may have moved: movers, figures' poses, thrown
    // balls, particles' chunks; not blown leaves and the sea. Shadow maps that hold such casters keep their pages while
    // it stands.
    u64 castersVersion = 0;
    // The instances an animated figure's joints deform (SceneDesc::figures), as this frame poses them: a sphere (the
    // instance's coordinates) around their triangles, and a number that changes with every pose.
    struct PosedInstance
    {
        u32 instance = 0;
        u32 pose = 0;
        hlsl::float4 sphere;
    };
    std::vector<PosedInstance> posedInstances;
    // The render origin (docs/architecture.md §8.29): the world position of the GPU's (0, 0, 0). Every position the
    // GPU sees, the camera's included, is relative to it; a scene with a world moves it after the camera in steps
    // (Scene::FollowCamera). Features that keep positions from frame to frame (a previous camera) move them by the old
    // origin minus the new one (FollowOrigin).
    WorldPosition origin;
    // What a position of the description (`desc`: its instances' transforms, its bounds) adds to be the GPU's.
    float3 DescriptionToGpu() const;
};

} // namespace air::renderer
