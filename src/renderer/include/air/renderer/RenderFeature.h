#pragma once

// RenderFeature: the extension point of the renderer.
//
// A feature is one self-contained rendering technique (path tracer, a denoiser, a new GI
// experiment, ...). It lives in src/features/<name>/ with its own C++, shaders and tests, depends
// only on core / rhi / rdg / renderer, and never on another feature. It is registered by name and
// created by the app at runtime, so adding an algorithm never touches the renderer core:
//
//   1. copy src/features/example/ to src/features/<name>/
//   2. implement Initialize() + AddPasses()
//   3. expose tunables through Parameters()
//   4. CMake picks it up automatically (air_add_feature)
//
// Features run by stage (FeatureStage), and within a stage in the order they were added to the
// FrameRunner, so a later feature can post-process an earlier one. Features never call each other:
// what one produces for another (denoiser guides, flags) goes through the frame's Blackboard
// under the names in namespace `slots`.
//
// Resolutions: the Scene stage renders at the render resolution into FrameContext::sceneColor;
// the output (and the Post stage) is at the output resolution. They are equal unless the
// FrameRunner was created with a render scale below 1, in which case an Upscale feature (dlss)
// reconstructs the output, or FrameRunner falls back to a bilinear upscale.

#include "air/core/Json.h"
#include "air/core/TaskSystem.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/Parameters.h"

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace air::renderer
{

// Where a feature runs in the frame. Stages run in this order:
//   Scene    renders the scene at the render resolution into FrameContext::sceneColor
//   Upscale  reconstructs FrameContext::output from sceneColor and sets outputWritten (dlss)
//   Post     works on the output at the output resolution (tonemap, overlays)
// When sceneColor is smaller than the output and no Upscale feature wrote the output, FrameRunner
// adds a bilinear upscale between the Upscale and Post stages.
enum class FeatureStage : u8
{
    Scene,
    Upscale,
    Post,
};

struct FeatureInitContext
{
    rhi::Device& device;
    TaskSystem& tasks;
    std::filesystem::path shaderDir; // <shader root>/<feature name>
    u32 width = 0;                   // output resolution
    u32 height = 0;
    u32 renderWidth = 0; // Scene stage resolution; equals width/height without upscaling
    u32 renderHeight = 0;
};

// Well-known blackboard names. Producers document the format next to each name.
namespace slots
{
// Textures (all at the render resolution).
// RGBA16F, rgb. Alpha is normally 1. A resolved sea tags its surface with -1 minus foam coverage,
// its refracted bed with 0.5 and the separate mirror layer with -3. Water shown as a mirror image and
// the raster grass under its own light have -2.75: their light is in the colour alone, and a denoiser leaves it as it
// is (raytracing.waterMirror, raytracing.grassRasterLight).
inline constexpr std::string_view kDiffuseAlbedo = "guide.diffuseAlbedo";
inline constexpr std::string_view kSpecularAlbedo = "guide.specularAlbedo";   // RGBA16F, rgb
inline constexpr std::string_view kNormalRoughness = "guide.normalRoughness"; // RGBA16F, world normal, a = roughness
inline constexpr std::string_view kViewDepth = "guide.viewDepth";             // R32F, metres along the view axis
inline constexpr std::string_view kMotionVectors = "guide.motionVectors";     // xy: previous - current, pixels
// 1: RGBA16F with z = previous - current view depth in metres and w = 1 on moving instances, 2 on geometry finer than
// the pixels (raster grass and the ground under it, leaves that sway), whose depth changes with every jitter.
// In [-1,0), w is the negated grazing mirror weight. Other surfaces have w = 0 except as below.
// 0 or absent: RG16F, including the Ray Reconstruction input and auxiliary cameras.
inline constexpr std::string_view kMotionDepth = "guide.motionDepth";
// 1 with kMotionDepth when w also distinguishes rough sea (-2) and a bed seen through it (-3).
inline constexpr std::string_view kSeaMotion = "guide.seaMotion";
// 1 with kMotionDepth in frames that may hold such geometry (w = 2): the others need not look for it.
inline constexpr std::string_view kThinMotion = "guide.thinMotion";
// RGBA16F, like sceneColor: the frame before transparent media (real-time volumes) were laid over it.
// Consumed by a denoiser of the whole frame, which also wants the guides to describe those media where
// they hide the surfaces.
inline constexpr std::string_view kColorBeforeTransparency = "guide.colorBeforeTransparency";
// Noisy signals for denoisers that work on the surfaces' light alone (RGBA16F, scene-linear like
// sceneColor): the light the first surface reflects through its diffuse base and through its specular
// lobes (not divided by the albedos), a = the length of its reflected ray (0: none). Its own emission,
// the sky, and media in front of it are in neither.
inline constexpr std::string_view kDiffuseSignal = "signal.diffuse";
inline constexpr std::string_view kSpecularSignal = "signal.specular";
// R16F, metres: the length of the first surface's specular ray (kSpecularSignal's a: to what its reflection shows, 1000
// where the ray left the scene; 0: no ray). A denoiser of the whole frame moves the reflections' history by it, as the
// mirror images move, not as the surfaces do (DLSS Ray Reconstruction's specular hit distance).
inline constexpr std::string_view kSpecularHitDistance = "guide.specularHitDistance";
// R16F: how much of the surface's light reaches the camera through media in front of it (real-time
// volumes); absent means 1. sceneColor = what lies in front + this * (emission + diffuse + specular).
inline constexpr std::string_view kSurfaceTransmittance = "signal.surfaceTransmittance";
// The fog's froxels, in frames that light them (docs/architecture.md §8.38): RGBA16F Texture3D, per slice the light the
// fog in front of its far boundary sends to the camera (exposed) and, a, the transmittance to there. Of what is drawn
// after the frame was resolved, it dims what lies at a depth and stands before it. Slice boundary s lies at view depth
// near * ((far / near + 1)^(s / slices) - 1); the frame covers kFogWidth x kFogHeight of the texture.
inline constexpr std::string_view kFogVolume = "fog.volume";
inline constexpr std::string_view kFogSlices = "fog.slices"; // values
inline constexpr std::string_view kFogNear = "fog.near";     // metres
inline constexpr std::string_view kFogFar = "fog.far";
inline constexpr std::string_view kFogWidth = "fog.width";
inline constexpr std::string_view kFogHeight = "fog.height";
// How many new samples a pixel the signals' noisiest part carries this frame, relative to one (absent: 1): the hybrid's
// GI at half the resolution traces a ray per 2 x 2 pixels, 0.25. A denoiser that accumulates frames keeps them longer
// (NRD: 1 / sqrt of it, at most twice as long).
inline constexpr std::string_view kSignalSampleRate = "signal.sampleRate";
// RGBA16F, exposed and dimmed by the air like sceneColor: the light the first surface emits towards the
// camera (0 where the camera ray meets nothing).
inline constexpr std::string_view kEmission = "guide.emission";
// RGBA16F, exposed: the air's light sceneColor holds in front of the first surface where the producer counts it only
// where the air is lit (the path tracer's airShadows, docs/architecture.md §8.9), a 1; a pixel whose a is 0, or all of
// them when it is absent, holds the aerial perspective's tables' light (SkyLookup.hlsli). A consumer that takes the
// air out of sceneColor takes this.
inline constexpr std::string_view kAirLight = "guide.airLight";
// Consumed by a feature that adds the first surface's indirect light itself (probegi, docs/architecture.md
// §8.21): the light of the sky and the light other surfaces reflect, but not what they emit. The producer
// of sceneColor then leaves it out and sets this value to 1: sceneColor holds the emission and the direct
// light of the emitters and the sun (next event estimation, and what the BSDF's sample reaches of them).
inline constexpr std::string_view kExternalGi = "gi.external";
// Consumed by a feature that adds the first surface's specular indirect light itself (ssr, docs/architecture.md
// §8.24) where an external GI adds the rest: the GI then leaves its specular lobe out and sets this value to 1, and
// kIndirectIrradiance to its diffuse irradiance (RGBA16F, rgb not exposed, times the value
// kIndirectIrradianceScale; possibly at a fraction of the render size, a texel per pixels in proportion), a stand-in
// for the light where nothing better is known.
inline constexpr std::string_view kExternalSpecular = "gi.externalSpecular";
// Consumed by a feature that draws the reflections of mirrors (renderer::Material::mirror) after the denoiser (mirror,
// docs/architecture.md §8.26): the producer of sceneColor then leaves the first surface's specular lobes out where it
// is a mirror (its diffuse base stays), and its specular albedo guide there is 0.
inline constexpr std::string_view kMirrorSurfaces = "mirror.surfaces";

// Current frame's exposed mirror sea, at render resolution. Alpha is one on visible sea,
// zero elsewhere. Restore after denoising and upscaling, before exposure and tonemapping.
inline constexpr std::string_view kMirrorSea = "water.mirrorSea";
// Consumed by DLSS Ray Reconstruction, a denoiser of the whole frame that tells noise from detail best on samples drawn
// independently from pixel to pixel and from frame to frame: a producer that would reuse its samples across pixels and
// frames (the hybrid's GI, docs/architecture.md §8.35) leaves them independent, as correlated noise flickered through
// it. Without it, the producer reuses them (NRD, TAA or no denoiser show the independent samples' noise).
inline constexpr std::string_view kRayReconstruction = "denoiser.rayReconstruction";
inline constexpr std::string_view kIndirectIrradiance = "gi.irradiance";
inline constexpr std::string_view kIndirectIrradianceScale = "gi.irradianceScale";
// An auxiliary view (docs/architecture.md §8.21, probegi's depth source): consumed by a feature that wants to see
// more of the scene than the camera does. The producer of the guides renders one view a frame like the frame, at a
// low resolution, square and unjittered: in turn the faces of a cube around the camera (renderer::AuxViewCamera) and,
// under a sun, a view from far towards the sun back at the camera (what the sun lights, nearly orthographic). It sets
// this value to 1 + the view's number (0: none this frame), kAuxPositionX.. kAuxFov to its camera (as
// renderer::Camera) and kAuxResolution to its side. Textures as the frame's guides of the same names (view depth along
// the view's axis), and kAuxColor: the light the view shows (RGBA32F, rgb nits, not exposed: the emission and the
// direct light, as sceneColor under kExternalGi); kAuxEmission not exposed either.
inline constexpr std::string_view kAuxView = "aux.view";
inline constexpr std::string_view kAuxPositionX = "aux.positionX";
inline constexpr std::string_view kAuxPositionY = "aux.positionY";
inline constexpr std::string_view kAuxPositionZ = "aux.positionZ";
inline constexpr std::string_view kAuxYaw = "aux.yaw";
inline constexpr std::string_view kAuxPitch = "aux.pitch";
inline constexpr std::string_view kAuxFov = "aux.fov"; // vertical, radians
inline constexpr std::string_view kAuxResolution = "aux.resolution";
inline constexpr std::string_view kAuxColor = "aux.color";
inline constexpr std::string_view kAuxViewDepth = "aux.viewDepth";
inline constexpr std::string_view kAuxNormalRoughness = "aux.normalRoughness";
inline constexpr std::string_view kAuxDiffuseAlbedo = "aux.diffuseAlbedo";
inline constexpr std::string_view kAuxSpecularAlbedo = "aux.specularAlbedo";
inline constexpr std::string_view kAuxEmission = "aux.emission";
// Values.
inline constexpr std::string_view kJitterX = "camera.jitterX"; // sub-pixel offset of the frame's samples, pixels
inline constexpr std::string_view kJitterY = "camera.jitterY";
// Radiance (nits) times this is sceneColor (renderer::ExposureScale, or the furnace's own).
inline constexpr std::string_view kExposure = "camera.exposure";
// 1 in the white furnace: white materials, no emitters and no sun under a uniform sky (the scene's uniform
// environment, white for a physical sky), exposed to 0.18.
inline constexpr std::string_view kFurnace = "frame.furnace";
// 1 when temporal history is meaningless (first frame, scene or render settings changed); camera
// motion alone does not reset it.
inline constexpr std::string_view kHistoryReset = "history.reset";
// 1 when sceneColor holds this frame's samples alone (at the jitter above), for temporal filters; 0
// when the producer averages frames itself (accumulation).
inline constexpr std::string_view kRealTime = "frame.realTime";
// 1 when the output is already display-referred (debug views): no tone curve.
inline constexpr std::string_view kOutputIsDisplay = "output.isDisplay";
// 1 when sceneColor holds a feature's view of its own light instead of the frame (probegi's irradiance, its GI
// alone: still radiance, unlike kOutputIsDisplay, and denoised as the frame would be): later features that add
// light to the frame (ssr) add none, their own views aside.
inline constexpr std::string_view kFrameIsView = "frame.isView";
// Set by the producer of kDiffuseSignal / kSpecularSignal for a view of one of them: a denoiser of the
// signals then shows that signal alone, denoised and divided by its albedo (as if the surfaces were white,
// exposed like sceneColor) instead of the frame: 1 the diffuse, 2 the specular; absent or 0 the frame.
inline constexpr std::string_view kSignalView = "signal.view";
// Buffers.
// A scene that builds its TLAS on the GPU in a frame (clustered meshes every frame, dynamics in the frames things
// move; GpuScene::framePasses) sets this: a token its building pass writes. Passes that trace the scene on the compute
// queue (PassFlags::AsyncCompute) declare reading it (Access::SRVCompute), so that the graph makes them wait for this
// frame's TLAS; the graphics queue's passes come after the build anyway.
inline constexpr std::string_view kSceneTlasBuilt = "scene.tlasBuilt";
// Buffer, set by a scene's dynamics in the frames they step (docs/architecture.md §8.28): StructuredBuffer<
// gpu::Collider> of gpu::kMaxColliders, the walker's feet then the balls (radius 0: none), as this frame left them.
// The raster grass bends away from them (§8.31).
inline constexpr std::string_view kDynamicsColliders = "dynamics.colliders";
inline constexpr std::string_view kDynamicsColliderCount = "dynamics.colliderCount";
// Buffer, of a scene with particles (docs/architecture.md §8.44): the pool the frame's tables speak of
// (StructuredBuffer<gpu::ParticleState>, GpuScene::particles), stepped. Set in frames that have some to draw; with a
// consumer (particles) the producer of such a frame gives it kViewDepth.
inline constexpr std::string_view kParticleStates = "particles.states";
// Buffer, set with it: the emitters' curves (StructuredBuffer<gpu::ParticleCurveSample>). Who looks a particle's size
// or colour up in them (shader/ParticleAccess.hlsli) finds them through the tables, and declares reading them here.
inline constexpr std::string_view kParticleCurves = "particles.curves";
// The sun's shadow maps, in frames whose own light reads them (the hybrid's, docs/architecture.md §8.34): the atlas
// (D32_FLOAT) and the state (raw buffer) of VirtualShadowMaps::Output, and as values its data's bindless index and
// offset. With a consumer of kParticleStates they hold the pages the particles' light reads (VirtualShadowBall.hlsli).
inline constexpr std::string_view kSunShadowAtlas = "sunShadow.atlas";
inline constexpr std::string_view kSunShadowState = "sunShadow.state";
inline constexpr std::string_view kSunShadowData = "sunShadow.data";
inline constexpr std::string_view kSunShadowDataOffset = "sunShadow.dataOffset";
// The real-time clouds' maps (shader/CloudMaps.hlsli, docs/architecture.md §8.19), in frames that march them: what they
// leave of the sun, and what they add to and leave of the sky; as values the bindless index and the offset of their
// gpu::CloudData.
inline constexpr std::string_view kCloudShadowMap = "clouds.shadowMap";
inline constexpr std::string_view kCloudSkyMap = "clouds.skyMap";
inline constexpr std::string_view kCloudData = "clouds.data";
inline constexpr std::string_view kCloudDataOffset = "clouds.dataOffset";
// Buffers, of a scene with clustered meshes (docs/architecture.md §8.22): the frame's clusters, the same
// as its TLAS's, for raster views (StructuredBuffer<uint2>: scene instance, slot of the instance's slot
// table, InstanceData::vertexBuffer), and their count (StructuredBuffer<uint>: [0], clamp it to the list's
// elements); without a reader they are not made. Readers of the clusters' data declare the tables the
// scene updates this frame: the groups (StructuredBuffer<gpu::ClusterGroupData>, indexed by
// ClusterSlotData::group; their spheres bound their clusters in object space), the slots
// (StructuredBuffer<gpu::ClusterSlotData>) and the geometry pool (ByteAddressBuffer of ClusterVertex, texture
// coordinates and 8-bit triangles, ClusterShared.h), all read as Access::SRVCompute (mesh and compute shaders;
// Access::SRVGraphics where a pixel shader reads them too, as the raster's alpha test of cutouts does).
inline constexpr std::string_view kClusterDrawList = "clusters.drawList";
inline constexpr std::string_view kClusterDrawCount = "clusters.drawCount";
inline constexpr std::string_view kClusterDrawCapacity = "clusters.drawCapacity"; // value: the list's elements
// The same for shadow maps: the cut at ClusterSettings::shadowLodPixels (coarser), with as many elements; and
// how far its casters and the camera cut's receivers may lie apart per metre of distance from the camera
// (value, metres: the sum of the cuts' errors), for the maps' bias.
inline constexpr std::string_view kClusterShadowDrawList = "clusters.shadowDrawList";
inline constexpr std::string_view kClusterShadowDrawCount = "clusters.shadowDrawCount";
inline constexpr std::string_view kClusterShadowError = "clusters.shadowError";
inline constexpr std::string_view kClusterGroups = "clusters.groups";
inline constexpr std::string_view kClusterSlots = "clusters.slots";
inline constexpr std::string_view kClusterGeometry = "clusters.geometry";
inline constexpr std::string_view kClusterSlotCapacity = "clusters.slotCapacity"; // value: the slot table's elements
// Per slot, the sphere around its cluster's vertices in object space (StructuredBuffer<float4>: centre, radius),
// written with the slot (ClusterUpdate.hlsl) and declared like the tables above: a group's sphere bounds all of its
// clusters, several times wider than one.
inline constexpr std::string_view kClusterSlotSpheres = "clusters.slotSpheres";
// The streamed clustered instances (docs/architecture.md §8.29) that began or stopped casting this frame: given a slot
// or giving it back, dropped or shown again (a cell's instances coming and going, an HLOD taking their place or
// leaving it), for caches of what the geometry casts (shadow pages) to make the places they covered dirty: a box each
// (StructuredBuffer<float4>: its lowest corner, then its highest, relative to the render origin, over every level of
// detail; Access::SRVCompute), and their count (value). Only set in frames with such instances.
inline constexpr std::string_view kClusterCasterChanges = "clusters.casterChanges";
inline constexpr std::string_view kClusterCasterChangeCount = "clusters.casterChangeCount";
// Buffers, of a scene with a terrain (docs/architecture.md §8.30): its cut's clusters for raster views, as the
// clustered meshes' (StructuredBuffer<uint2>: the terrain's instance, slot; StructuredBuffer<uint>: [0] the count, at
// most the capacity value), and what they read, as Access::SRVCompute: the info buffer (InstanceData::indexBuffer:
// TerrainHeader, templates, slot words, the slots' spheres from TerrainHeader::boundsOffset) and the vertex pool
// (InstanceData::vertexBuffer). The same cut serves the shadow maps.
inline constexpr std::string_view kTerrainDrawList = "terrain.drawList";
inline constexpr std::string_view kTerrainDrawCount = "terrain.drawCount";
inline constexpr std::string_view kTerrainDrawCapacity = "terrain.drawCapacity"; // value: the list's elements
inline constexpr std::string_view kTerrainInfo = "terrain.info";
inline constexpr std::string_view kTerrainVertices = "terrain.vertices";
// Value: how far the terrain's surface in a page drawn from an earlier cut and this cut's receivers may lie apart at a
// metre from the camera, in metres (the sum of both cuts' errors; the shadow maps' bias, as kClusterShadowError).
inline constexpr std::string_view kTerrainShadowError = "terrain.shadowError";
// Buffers, of a scene with a terrain: its height pages (ByteAddressBuffer of kTerrainPageBytes pages) and their table
// (StructuredBuffer<uint>), Access::SRVCompute, set by the terrain's passes (the sea's depth map is baked from them).
inline constexpr std::string_view kTerrainPagePool = "terrain.pagePool";
inline constexpr std::string_view kTerrainPageTable = "terrain.pageTable";
// Buffers, of a scene with a sea (docs/architecture.md §8.36), as the terrain's: its cut's clusters for raster views
// (StructuredBuffer<uint2>: the sea's instance, slot; StructuredBuffer<uint>: [0] the count, at most the capacity
// value), its info buffer (InstanceData::indexBuffer: OceanHeader in TerrainHeader's place, templates, slot words, the
// slots' spheres) and its vertex pool (InstanceData::vertexBuffer), Access::SRVCompute. The sea moves: raster views
// draw it into the visibility buffer, never into cached shadow pages (it is a mover, kInstanceMaskMovers).
inline constexpr std::string_view kOceanDrawList = "ocean.drawList";
inline constexpr std::string_view kOceanDrawCount = "ocean.drawCount";
inline constexpr std::string_view kOceanDrawCapacity = "ocean.drawCapacity"; // value: the list's elements
inline constexpr std::string_view kOceanInfo = "ocean.info";
inline constexpr std::string_view kOceanVertices = "ocean.vertices";
// Consumed (ConsumedSlots) by the features whose rays must meet the sea's triangles in the scene's TLAS. Only then, and
// where its waves' fields are not the whole surface (an analytic coast's swell, a mover's wake), are their cluster BLAS
// built, every frame the waves move, and its instance there.
inline constexpr std::string_view kSeaRays = "ocean.rays";
// Values, only in frames whose TLAS leaves the sea out: its InstanceData's index, its mean surface's height relative to
// the render origin and how far its waves reach from it at most (metres). Rays find it in its waves' fields
// (OceanField.hlsli).
inline constexpr std::string_view kSeaInstance = "ocean.instance";
inline constexpr std::string_view kSeaLevel = "ocean.level";
inline constexpr std::string_view kSeaReach = "ocean.reach";
} // namespace slots

// Per-frame named exchange between features: what is set holds for one RenderFrame(). FrameRunner keeps
// one and clears it between frames; a slot keeps its entry (and its name's memory) from frame to frame,
// so a steady frame sets its slots without allocating.
class Blackboard
{
public:
    void SetTexture(std::string_view name, rdg::TextureRef texture)
    {
        Entry& entry = Slot(name);
        entry.texture = texture;
        entry.hasTexture = true;
    }
    std::optional<rdg::TextureRef> FindTexture(std::string_view name) const
    {
        const Entry* entry = Find(name);
        return entry && entry->hasTexture ? std::optional(entry->texture) : std::nullopt;
    }
    void SetBuffer(std::string_view name, rdg::BufferRef buffer)
    {
        Entry& entry = Slot(name);
        entry.buffer = buffer;
        entry.hasBuffer = true;
    }
    std::optional<rdg::BufferRef> FindBuffer(std::string_view name) const
    {
        const Entry* entry = Find(name);
        return entry && entry->hasBuffer ? std::optional(entry->buffer) : std::nullopt;
    }
    void SetValue(std::string_view name, double value)
    {
        Entry& entry = Slot(name);
        entry.value = value;
        entry.hasValue = true;
    }
    double GetValue(std::string_view name, double fallback = 0.0) const
    {
        const Entry* entry = Find(name);
        return entry && entry->hasValue ? entry->value : fallback;
    }
    // Unsets every slot (the next frame starts empty); the entries stay for the slots to come back.
    void Clear()
    {
        for (Entry& entry : mEntries)
        {
            entry.hasTexture = entry.hasValue = entry.hasBuffer = false;
        }
    }

private:
    struct Entry
    {
        std::string name;
        rdg::TextureRef texture;
        rdg::BufferRef buffer;
        double value = 0.0;
        bool hasTexture = false;
        bool hasValue = false;
        bool hasBuffer = false;
    };
    // A frame uses a few dozen slots: a linear search beats a tree.
    const Entry* Find(std::string_view name) const
    {
        for (const Entry& entry : mEntries)
        {
            if (entry.name == name)
            {
                return &entry;
            }
        }
        return nullptr;
    }
    Entry& Slot(std::string_view name)
    {
        if (const Entry* entry = Find(name))
        {
            return const_cast<Entry&>(*entry);
        }
        return mEntries.emplace_back(Entry{std::string(name)});
    }

    std::vector<Entry> mEntries;
};

struct FrameContext
{
    rhi::Device& device;
    TaskSystem& tasks;
    rdg::RenderGraph& graph;
    const GpuScene& scene;
    const Camera& camera;
    Blackboard& blackboard;
    rdg::TextureRef output; // RGBA16F linear, UnorderedAccess | ShaderResource, output resolution
    u32 width = 0;          // output resolution
    u32 height = 0;
    u64 frameIndex = 0;
    // Scene stage target: RGBA16F at the render resolution, UnorderedAccess | ShaderResource. The
    // same texture as `output` when the render and output resolutions match.
    rdg::TextureRef sceneColor;
    u32 renderWidth = 0;
    u32 renderHeight = 0;
    // Set by an Upscale feature that writes `output` from `sceneColor` this frame.
    bool outputWritten = false;
    // Blackboard slots some active feature reads (RenderFeature::ConsumedSlots()). Producers skip
    // work nobody consumes, e.g. the path tracer's denoiser guides without a denoiser.
    const std::set<std::string, std::less<>>* consumedSlots = nullptr;
    bool Consumes(std::string_view slot) const { return consumedSlots && consumedSlots->contains(slot); }
};

class RenderFeature
{
public:
    virtual ~RenderFeature() = default;

    // Create pipelines and persistent resources. Return false (and log why) to refuse to run.
    virtual bool Initialize(const FeatureInitContext& context) = 0;
    // Add this frame's passes to context.graph. Called once per frame on the frame thread.
    virtual void AddPasses(FrameContext& context) = 0;
    // Feature specific state for reports (e.g. accumulated samples). Optional.
    virtual json::Value GetStatus() const { return {}; }
    // Fixed for the feature's lifetime. Post is right for anything that works on the output.
    virtual FeatureStage GetStage() const { return FeatureStage::Post; }
    // Blackboard slots this feature reads, so their producers know someone needs them. Asked every
    // frame: a feature that a parameter switched off returns none.
    virtual std::vector<std::string_view> ConsumedSlots() const { return {}; }

    ParameterSet& Parameters() { return mParameters; }
    const ParameterSet& Parameters() const { return mParameters; }

protected:
    ParameterSet mParameters;
};

// The name a feature has today for one it once had, else `name` itself: command lines and saved settings keep working
// when a feature is renamed (`pathtracer` became `raytracing`). FeatureRegistry and FrameRunner take either.
std::string_view CurrentFeatureName(std::string_view name);
// The same for a setting, <feature>.<parameter>: for who compares settings by name.
std::string CurrentSettingName(std::string_view qualifiedName);

struct FeatureInfo
{
    std::string name;        // identifier used on the command line, e.g. "raytracing"
    std::string description; // one line
    std::function<std::unique_ptr<RenderFeature>()> create;
};

class FeatureRegistry
{
public:
    void Register(FeatureInfo info);
    std::unique_ptr<RenderFeature> Create(std::string_view name) const;
    const FeatureInfo* Find(std::string_view name) const;
    const std::vector<FeatureInfo>& List() const { return mFeatures; }

private:
    std::vector<FeatureInfo> mFeatures;
};

// Registers every feature compiled into the binary. Generated by CMake from air_add_feature().
void RegisterBuiltinFeatures(FeatureRegistry& registry);

} // namespace air::renderer
