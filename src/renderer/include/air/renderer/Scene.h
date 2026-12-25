#pragma once

// Scene: a description (SceneDesc.h) on the GPU, as features read it (GpuScene.h).
//
// Scene uploads the description once (device-local geometry, one BLAS per mesh, one TLAS) and keeps the small editable
// parts (materials, emissive triangle list) in per-frame upload rings so an editor can change them between frames
// without stalling the GPU.
//
// This header reaches far: include it to own or edit a Scene. What describes a scene needs SceneDesc.h alone, a feature
// GpuScene.h, and what only looks through a camera Camera.h (`air.py impact` shows whom a header reaches).

#include "air/core/TaskSystem.h"
#include "air/renderer/ClusterSettings.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/TerrainSettings.h"
#include "air/renderer/UploadQueue.h"
#include "air/rhi/RHIDevice.h"

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

struct ForestInstance; // Forest.h
struct ForestStats;    // Forest.h
struct WorldStats;     // World.h

class Scene
{
public:
    // Streams geometry and textures to the GPU on the copy queue and builds the acceleration structures on
    // the graphics queue, which waits for the copies on the GPU: the CPU does not wait, and graphics work
    // submitted afterwards sees the whole scene. Update() streams what it rebuilds the same way.
    // `clusters`: how its clustered meshes (if any) stream; their pools are made with these sizes. `terrain` the same
    // for its terrain.
    Scene(rhi::Device& device, SceneDesc desc, const ClusterSettings& clusters = {},
          const TerrainSettings& terrain = {});
    ~Scene();
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    const GpuScene& Get() const { return mGpu; }
    const SceneDesc& Desc() const { return mDesc; }

    // Editing, on the frame thread between frames. Changes reach the GPU at the next Update().
    void SetMaterial(u32 index, const Material& material);
    void SetEnvironment(float3 radiance);
    void SetSky(const Sky& sky);          // rebuilds the sky table at the next Update() (about 0.1 s)
    void SetClouds(const Clouds& clouds); // rebakes them at the next Update() (about 0.2 s)
    // Rebuilds the volumes that changed at the next Update(): one whose source (file, grid, resolution,
    // seed) changed reads it again, one whose optics or placement changed reuses its voxels.
    void SetVolumes(std::vector<Volume> volumes);
    void SetVolume(u32 index, const Volume& volume);
    // The fog (Fog.h): its media from the next Update().
    void SetFog(const Fog& fog);
    // Why SceneDesc::volumes[index]'s file gave no volume at the last Update() (empty when it loaded,
    // or is disabled).
    std::string_view VolumeError(size_t index) const;
    void Update();

    // The sky table, the clouds and the volumes take 0.1 s to seconds of CPU work to rebuild. By default
    // Update() rebuilds them before it returns (aircli and the tests see every edit in the next frame).
    // With async rebuilds (the editor), Update() rebuilds them as Background tasks, off the frame thread,
    // and the scene keeps the previous ones until a rebuild finished: each Update() swaps in what
    // finished since the last one (uploading it on the copy queue as an edit does) and starts what still
    // differs from the description. The first build of each is always made before Update() returns.
    void SetAsyncRebuilds(bool async) { mAsyncRebuilds = async; }
    // Something is being rebuilt off the frame thread.
    bool IsRebuilding() const;

    u64 GetGeometryBytes() const { return mGeometryBytes; }
    u32 GetTriangleCount() const { return mTriangleCount; }

    // Clustered meshes (SceneDesc::clusterGeometry): their level of detail and streaming. Settings take
    // effect at the next frame (pool sizes only before the first).
    void SetClusterSettings(const ClusterSettings& settings);
    const ClusterSettings& GetClusterSettings() const { return mClusterSettings; }
    ClusterStats GetClusterStats() const;
    // Groups still being read, uploaded or built, or needed and waiting for them: the clustered meshes'
    // detail is still coming in (an offline render waits for this to end before it accumulates). With a world, also
    // its cells near the camera that are not all in yet.
    bool IsStreamingClusters() const;
    // A world's cells (SceneDesc::world): what is loaded, and this frame's changes (zero without a world).
    WorldStats GetWorldStats() const;
    // The render origin follows the camera (docs/architecture.md §8.29), called before a frame with the camera it
    // renders: once the camera is farther than the reach (metres, horizontally) from the origin, the origin moves to
    // the camera's position rounded to kOriginStep and the camera moves back by as much (it stays where it was in the
    // world), and the next frame sees everything relative to the new origin: instances, lights, volumes, and the
    // dynamics' bodies (moved on the GPU, with no reset). True when it moved. Call it before Update (which writes the
    // moved lights). Only a scene with a world of clustered meshes or a terrain moves it. Reach 0: the origin at the
    // world's zero, to measure what precision a float keeps there.
    bool FollowCamera(Camera& camera);
    void SetOriginReach(double metres) { mOriginReach = metres; }
    // The render origin in the description's coordinates: a camera of the GPU's is there plus its position.
    WorldPosition RenderOrigin() const { return mOrigin; }
    static constexpr double kOriginStep = 1024.0;

    // The terrain (SceneDesc::terrain): its streaming, as for the clustered meshes. Its settings are the ones the
    // scene was made with.
    TerrainStats GetTerrainStats() const;
    bool IsStreamingTerrain() const;

    // The sea (SceneDesc::sea): how it is made from frame to frame, from the next frame (maxNodes only before the
    // first), and what the last frame made. It moves on by SetTimeStep's seconds a frame.
    void SetCoast(const struct CoastalState& state);
    void SetOceanSettings(const OceanSettings& settings);
    const OceanSettings& GetOceanSettings() const { return mOceanSettings; }
    OceanStats GetOceanStats() const;

    // A mover's object-to-world transform in the description's coordinates, before FollowCamera / Update. Only
    // the last pose set between rendered frames contributes to motion. False for a bad index or invalid transform.
    // One that was hidden comes into sight there, and frames only pay for the movers that changed. The first instance
    // of a figure takes the others and what the figure carries with it, also out of sight and back.
    bool SetMoverTransform(u32 instance, const float (&transform)[3][4]);
    // The same for a mover nobody saw on its way (it jumped, or something else stands in its place now): it has no
    // motion in this frame, however far it came.
    bool PlaceMover(u32 instance, const float (&transform)[3][4]);
    // Takes a mover out of the camera's sight and of every ray's way, until it is given a transform again.
    bool HideMover(u32 instance);

    // Absolute clip time, or an explicit set of model-space joint matrices. Like movers, only
    // the last pose submitted before rendering contributes to motion. SetFigureTime resumes clip playback.
    void SetFigureTime(u32 figure, float seconds);
    bool SetFigurePose(u32 figure, std::span<const gpu::JointMatrix> model);
    // Rebuild after a joint has travelled this fraction of the figure extent. A zero
    // triangle budget always refits. A zero distance asks for a rebuild on every pose.
    void SetFigureRebuildPolicy(float distance, u32 triangles);
    const FigureStats& GetFigureStats() const;

    // The dynamics (SceneDesc::dynamics, docs/architecture.md §8.28), from the next frame on: the wind, the walker
    // under the camera (or under `eyes`, where its eyes are: a scripted walk), how many seconds the next frames advance
    // the simulation (0: it holds still; aircli steps a fixed time per frame, the editor the time between its frames,
    // at most 50 ms), a ball thrown (the next of Dynamics::ballCount, round robin; false without balls or with too many
    // throws this frame). Positions are relative to the render origin, like the camera's.
    void SetWind(const Wind& wind);
    void SetWalker(bool on, std::optional<float3> eyes = std::nullopt);
    void SetTimeStep(float seconds);
    bool Throw(float3 position, float3 velocity, float radius);
    // What presses the grass and the plants on the ground down (docs/architecture.md §8.31) besides the dynamics'
    // bodies and the limbs of the scene's figures, which the scene adds itself: capsules (a wheel, an animal's legs, a
    // blast), from the next frame until set again. Relative to the render origin, like the camera.
    void SetGroundPressers(std::span<const gpu::Collider> pressers);
    DynamicsStats GetDynamicsStats() const;
    // The particles (SceneDesc::particles, Particles.h), from the next frame on. New ones: an emitter that was there
    // goes on from where it was, and with it what lives: the same one in the same place, or carried by PlaceEmitter,
    // whatever its number is now, and an edited one that kept its number, or its name and its place. One with another
    // `seed` begins anew: a blast in the place of the last. Emitters with meshes must be those the scene was made with
    // and need no more slots than they had then (their instances are made with it): TakesParticles says whether that
    // holds, else make the scene anew. Births now, wherever they are wanted: `shot` names an emitter of the
    // description, which need not have any of its own. An emitter's place (positions of the description): what it gives
    // birth to in the next frame is born along the way there, unless it `jumps`.
    bool TakesParticles(const Particles& particles) const;
    void SetParticles(const Particles& particles);
    void EmitParticles(const ParticleShot& shot);
    void PlaceEmitter(u32 emitter, float3 position, float3 direction, float turn = 0.0f, bool jumps = false);
    ParticleStats GetParticleStats() const;
    // Every slot of their pool as the GPU holds it now (waits for the device).
    std::vector<gpu::ParticleState> ReadParticles();
    // The forest's instances as the GPU last reported them (none without a forest managed on the GPU).
    std::optional<ForestStats> GetForestStats() const;
    // The bodies of an emitter of particles with meshes (the leaves', FindLeaves), one for each of its slots, relative
    // to the render origin (waits for the device; none of an emitter without). A slot without a living one: kBodyLost.
    std::vector<gpu::BodyState> ReadBodies(u32 emitter);

private:
    friend class FigureScene;
    bool MoveMover(u32 instance, const float (&transform)[3][4], bool atOnce);
    void ChangeMover(u32 instance, bool hidden, bool atOnce);
    void Upload();
    // Instance i of the description as the GPU holds it, relative to the render origin.
    void MakeRegularInstance(size_t i, gpu::InstanceData& data, rhi::TlasInstance& tlas) const;
    // A forest's part of a plant (SceneDesc::forest) as the TLAS holds it in `slot`, relative to the render origin.
    void MakeForestInstance(const ForestInstance& in, u32 slot, rhi::TlasInstance& tlas) const;
    // The forest's tables (ForestShared.h): its parts, and unless `onGpu` (a ForestScene keeps them) its plants and the
    // slots of mForestInstances.
    void MakeForestTables(bool onGpu);
    // The header of the forest's tables, the scene's last InstanceData.
    gpu::InstanceData ForestHeader() const;
    bool CanMoveOrigin() const;
    void MoveOrigin(const WorldPosition& origin);
    void UploadTextures();
    void WriteDynamicData();
    // Device-local resources filled through mUploads, in SRVCompute for the graphics queue's work submitted
    // after the next mUploads->MakeAvailable(). Invalid (and logged) when out of memory.
    rhi::BufferHandle UploadBuffer(rhi::BufferDesc desc, const void* data, u64 size);
    // One mip; mip 0 of a 2D texture or every slice of a 3D one, tightly packed.
    rhi::TextureHandle UploadTexture(rhi::TextureDesc desc, const void* texels);
    // Every layer's mips, layer by layer (subresources[layer * desc.mipLevels + mip]), tightly packed.
    rhi::TextureHandle UploadTexture(rhi::TextureDesc desc, std::span<const std::span<const u8>> subresources);

    struct GpuMesh
    {
        rhi::BufferHandle vertices;
        rhi::BufferHandle indices;
        rhi::AccelStructHandle blas;
    };

    rhi::Device& mDevice;
    std::unique_ptr<UploadQueue> mUploads;
    SceneDesc mDesc;
    GpuScene mGpu;
    std::vector<gpu::Collider> mGroundPressers; // SetGroundPressers
    std::vector<GpuMesh> mMeshes;
    std::vector<rhi::TextureHandle> mTextures;  // colour, surface and normal spread per set
    std::vector<rhi::BufferHandle> mPlantCards; // per SceneDesc::plantCards entry: its table (PlantCardTableWords)
    std::vector<rhi::BufferHandle> mFlows;      // per SceneDesc::flows entry: its table (FlowMapWords)
    rhi::BufferHandle mForestPlants;            // the forest's tables (ForestShared.h)
    rhi::BufferHandle mForestParts;
    rhi::BufferHandle mForestBones;
    rhi::BufferHandle mForestBoneParents;
    rhi::BufferHandle mForestWind;  // gpu::PlantWindFrame: calm without a ForestScene, which writes it every frame
    rhi::BufferHandle mForestSlots; // without a ForestScene: the slots of the instances chosen for the camera
    std::vector<ForestInstance> mForestInstances; // ...those instances
    rhi::BufferHandle mInstances;
    // Host-visible rings, one slot per frame in flight + 1, so writing a slot never races the GPU.
    std::vector<rhi::BufferHandle> mMaterialRing;
    std::vector<rhi::BufferHandle> mLightRing;
    std::vector<u32> mLightRingCapacity;
    std::vector<rhi::BufferHandle> mLightTreeRing;
    std::vector<u32> mLightTreeRingCapacity;
    std::vector<rhi::BufferHandle> mInstanceLightRing;
    std::vector<rhi::BufferHandle> mLightGroupRing;
    std::vector<u32> mLightGroupRingCapacity;
    std::vector<rhi::BufferHandle> mSkyRing;
    std::vector<u32> mSkyRingCapacity;
    std::vector<rhi::BufferHandle> mFogRing;
    void WriteFog();
    SkyTable mSkyTable; // of mSkyTableFor
    Sky mSkyTableFor;
    bool mSkyTableBuilt = false;
    // The cloud and aerial perspective resources never change once written: new clouds or a new sky
    // get new ones.
    void DestroyClouds(bool keepDetail = false);
    void DestroyAerial();
    void UpdateVolumes();
    Clouds mCloudsFor;
    bool mCloudsBuilt = false;
    // One per SceneDesc::volumes entry, built from `desc`; they too never change once uploaded.
    struct LoadedVolume
    {
        Volume desc;
        gpu::VolumeData data{}; // enabled == 0: none (disabled, or its file could not be read)
        rhi::TextureHandle density;
        rhi::BufferHandle majorants;
        // The bricks: per level its indirection, distances, bricks and ranges, and the occlusion
        // texture; `march` and `levels` with their bindless indices (march.levels is set with the table).
        std::vector<rhi::BufferHandle> brickBuffers;
        rhi::TextureHandle ao;
        gpu::VolumeMarchData march{};
        gpu::VolumeBrickLevel levels[gpu::kVolumeLevels]{};
        std::string error;
        // The voxels its file or plume gave, kept (up to 512 MiB over all volumes) for edits of the
        // optics or the placement, which then need no new read of the file; shared by the volumes
        // with the same source.
        std::shared_ptr<const VolumeGrid> grid;
    };
    void DestroyVolume(LoadedVolume& volume);
    std::vector<LoadedVolume> mVolumes;
    bool mVolumesBuilt = false;

    // Rebuilding is split into pure CPU work, which may run on any thread (the Build* functions), and
    // the uploads and the swap, which stay on the frame thread (Apply*). A rebuild's task writes only its
    // result; the frame thread reads it once the task completed (the hand-over, no lock).
    struct SkyBuild
    {
        Sky sky;
        float3 environment{};
        SkyTable table;
    };
    struct CloudBuild
    {
        Clouds clouds;
        CloudVolume volume;
    };
    struct VolumeJob // one volume to build from its source
    {
        size_t index = 0; // in the description's volumes
        Volume desc;
        std::shared_ptr<const VolumeGrid> grid; // the voxels of a kept volume with the same source, if any
        size_t gridFrom = ~size_t(0);           // else the job whose grid to share (same source), if any
        std::optional<VolumeResources> built;   // none: disabled, or its source could not be read
        std::string error;
    };
    struct VolumeBuild
    {
        std::vector<Volume> descs;
        std::vector<VolumeJob> jobs;
    };
    template <typename T> struct Rebuild
    {
        TaskHandle task;
        std::unique_ptr<T> result;
        bool IsDone() const { return task.IsValid() && task.IsCompleted(); }
    };
    void ApplySky(SkyTable table, const Sky& sky);
    void ApplyClouds(const CloudVolume& volume, const Clouds& clouds);
    std::vector<VolumeJob> PlanVolumes(const std::vector<Volume>& descs) const;
    static void BuildVolumeJobs(std::vector<VolumeJob>& jobs); // any thread: reads files, builds bricks
    void ApplyVolumes(const std::vector<Volume>& descs, std::vector<VolumeJob>& jobs);
    // The volume tables the GPU reads, from the loaded volumes placed relative to the render origin.
    void UploadVolumeTables();
    void WaitForRebuilds();
    bool mAsyncRebuilds = false;
    Rebuild<SkyBuild> mSkyRebuild;
    Rebuild<CloudBuild> mCloudRebuild;
    Rebuild<VolumeBuild> mVolumeRebuild;
    u32 mRingSlot = 0;
    bool mDirty = true;
    // The render origin moved: the next Update writes the lights again and hands the volume tables written again to the
    // graphics queue (no version bump).
    bool mOriginMoved = false;
    u32 mGasesInFog = 0;         // which of the particles' gases the fog's table holds: those there is something in
    u32 mFogSlot = 0;            // of mFogRing, the last written
    bool mTimeStepGiven = false; // SetTimeStep was called
    u64 mGeometryBytes = 0;
    u32 mTriangleCount = 0;
    ClusterSettings mClusterSettings;
    std::unique_ptr<class ClusterOpacityMicromapSet> mClusterMicromaps; // outlives mClusters, whose CLAS link it
    std::unique_ptr<class ClusterScene> mClusters;                      // with clustered meshes
    std::unique_ptr<class FigureScene> mFigures;                        // with live skeletal animation
    std::unique_ptr<class DynamicScene> mDynamics;                      // with GPU dynamics or CPU movers
    std::unique_ptr<class OpacityMicromapSet> mMicromaps; // with cut out meshes, where the device has them
    std::unique_ptr<class WorldStreamer> mWorld;          // with a world of cells
    WorldPosition mOrigin; // the render origin in the description's coordinates (GpuScene::origin - desc.origin)
    double mOriginReach = 1024.0;
    bool mOriginPlaced = false; // FollowCamera put it on the world's grid
    float3 mBoundsMin;          // the description's bounds (GpuScene's are relative to the render origin)
    float3 mBoundsMax;
    // The InstanceData entries: the regular instances, the clustered ones, a world's slots, the terrain.
    size_t InstanceCount() const;
    TerrainSettings mTerrainSettings;
    std::unique_ptr<class TerrainScene> mTerrain; // with a terrain
    OceanSettings mOceanSettings;
    std::unique_ptr<class OceanScene> mOcean;        // with a sea
    std::unique_ptr<class ParticleScene> mParticles; // with particles
    std::vector<struct BodyBlock> mBodyBlocks;       // the instances those with meshes wear
    std::unique_ptr<class ForestScene> mForest;      // with a forest, where the device has a partitioned TLAS
};

} // namespace air::renderer
