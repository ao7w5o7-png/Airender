// Path tracer data shared by C++ and HLSL (see air/renderer/shader/HlslCompat.h).
#ifndef AIR_PATH_TRACER_SHARED_H
#define AIR_PATH_TRACER_SHARED_H

#include "air/renderer/shader/CloudShared.h"
#include "air/renderer/shader/FogShared.h"
#include "air/renderer/shader/GrassShared.h"
#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/SkyShared.h"
#include "air/renderer/shader/VolumeShadowsShared.h"
#include "air/renderer/shader/VolumeShared.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
using air::gpu::CloudData;
using air::gpu::FogMedium;
using air::gpu::SkyData;
using air::gpu::VolumeData;
#endif

// Debug views (raytracing.debugView). Everything but kDebugNone replaces the radiance.
AIR_CONST uint kDebugNone = 0;
AIR_CONST uint kDebugNormals = 1;   // first-hit shading normal, n * 0.5 + 0.5
AIR_CONST uint kDebugBaseColor = 2; // first-hit base color
AIR_CONST uint kDebugRoughness = 3;
AIR_CONST uint kDebugMetallic = 4;
AIR_CONST uint kDebugDepth = 5;         // first-hit distance / debugScale
AIR_CONST uint kDebugIntersections = 6; // heatmap: triangles intersected by the camera ray / debugScale
AIR_CONST uint kDebugBounces = 7;       // heatmap: path length / maxBounces (Russian roulette shows here)
AIR_CONST uint kDebugDirect = 8;        // radiance of paths with at most one bounce (emission + direct light)
AIR_CONST uint kDebugIndirect = 9;      // radiance of the remaining paths: the global illumination
// The real-time volumes' ray march (VolumeMarch.hlsl, raytracing.volumeMarch), over the surfaces:
AIR_CONST uint kDebugVolumeSteps = 11;    // heatmap: lit steps / debugScale
AIR_CONST uint kDebugVolumeRate = 12;     // lighting rate: blue every pixel, green shared by 2 x 2, red by 4 x 4
AIR_CONST uint kDebugVolumeSegments = 13; // heatmap: volumes the camera ray crosses (of kMarchMaxVolumes)
// Where the clear coats' network shades the first surface (blue) and how much it corrects the analytic
// approximation towards the mirror direction (green brighter, red darker; full at 2x / 0.5x); other
// coat models purple, the rest grey.
// The light a GI feature that consumes slots::kExternalGi adds (kFlagExternalGi): the first surface's
// reflection of the sky and of the light other surfaces reflect (not of their emission), as traced paths
// find it. kDebugIndirect counts the sky the first surface reflects as direct light.
AIR_CONST uint kDebugExternalGi = 15;
// kDebugExternalGi by the first surface's lobes, without the air in front, as if they were white: the light
// of its diffuse lobe divided by its diffuse albedo (the irradiance / pi; 0 without a diffuse lobe, e.g.
// metals), and of its specular lobes divided by their albedo (the guides' split sum). probegi.view=2 / 3's
// references.
AIR_CONST uint kDebugGiIrradiance = 16;
AIR_CONST uint kDebugGiSpecular = 17;
// Clustered meshes (docs/architecture.md §8.22) at the first hit, lit by a fixed light so their shapes read: each
// cluster in its own colour, the level of detail it comes from (its group's depth: 0 the original triangles,
// blue, to red at 8 and beyond), each triangle in its own colour. Other meshes are grey (by triangle in the last).
AIR_CONST uint kDebugClusters = 18;
AIR_CONST uint kDebugClusterLevels = 19;
AIR_CONST uint kDebugTriangles = 20;
// The sun's virtual shadow maps at the first surface (raytracing.virtualShadows): the level its footprint reads, its
// page's edges, pages rendered this frame bright, missing ones magenta.
AIR_CONST uint kDebugVirtualShadows = 21;
// The alpha tests (Cutout.hlsli) the camera ray and a ray from its first hit towards the sun ask for, / debugScale,
// raw: what opacity micromaps leave to the shaders (docs/architecture.md §8.31).
AIR_CONST uint kDebugAlphaTests = 22;
// The hybrid frame's direct light (raytracing.hybridDirect, docs/architecture.md §8.34): the sun's visibility the
// frame takes (denoised), this frame's rays across the sun's disc before denoising (raw, black where a pixel traced
// none), and the first surface's direct light alone with emission and the sky (as kDebugDirect, radiance).
AIR_CONST uint kDebugHybridVisibility = 23;
AIR_CONST uint kDebugHybridRays = 24;
AIR_CONST uint kDebugHybridDirect = 25;
// The hybrid's GI and reflections (raytracing.hybridIndirect, docs/architecture.md §8.35; the lit frame without them):
// its GI alone as diffuse irradiance / pi (kDebugGiIrradiance is its reference), its specular light over the specular
// albedo (kDebugGiSpecular's), and where the specular light came from (green the screen, blue a traced hit, red the
// sky, yellow the GI's ray, magenta the cache).
AIR_CONST uint kDebugHybridGi = 26;
AIR_CONST uint kDebugHybridSpecular = 27;
AIR_CONST uint kDebugHybridSources = 28;
// Water (docs/architecture.md §8.37; the water kernels, else black): the water's transmittance from the camera to the
// first surface behind its surface (or from a camera in water to the first surface), Beer-Lambert's law; and which
// layer the denoisers' guides describe where the camera sees water: green the surface behind it, blue the water's
// surface, brighter where more of the light comes through (the share they switch at, 0.5), the rest grey.
AIR_CONST uint kDebugWaterTransmittance = 29;
AIR_CONST uint kDebugWaterGuides = 30;
// The sea (docs/architecture.md §8.36) at the first hit, lit by a fixed light so its shapes read, other surfaces grey:
// its cascades' heights at the hit's rest point (red the longest waves', green the next, blue the two shortest; middle
// grey the mean level) and its foam (white); the levels of the cut's nodes (blue the finest, to red 12 levels coarser;
// the flat ones, made once, dark grey).
AIR_CONST uint kDebugOceanCascades = 31;
AIR_CONST uint kDebugOceanLevels = 32;
AIR_CONST uint kDebugViewCount = 33;

AIR_CONST uint kFlagFurnace = 1u;      // every material white, emitters off: an energy-conserving image is uniform
AIR_CONST uint kFlagReset = 2u;        // discard the accumulated samples
AIR_CONST uint kFlagGlobalJitter = 4u; // every sample uses FrameData.jitter (for temporal denoisers)
AIR_CONST uint kFlagGuides = 8u;       // write the denoiser guide textures
AIR_CONST uint kFlagNoNee = 16u;       // BSDF sampling only (reference for the MIS tests)
// The direct light at the first surface comes from ReSTIR DI (ReSTIRDI.hlsli): no NEE there, no
// emission found by its BSDF sample; the first sample's hit goes to TraceConstants::primaryHits.
AIR_CONST uint kFlagReSTIR = 32u;
// The light of paths with two or more bounces comes from ReSTIR GI (ReSTIRGI.hlsli); the first
// sample's candidate goes to TraceConstants::giReservoirs.
AIR_CONST uint kFlagReSTIRGI = 64u;
AIR_CONST uint kFlagRecordGi = 128u; // set by the kernel on the sample that records the GI candidate
// The volumes are rendered by the ray march (VolumeMarch.hlsli): the trace kernel's paths light the
// surfaces through their moment shadow maps, and the kernel writes this frame's samples (rgb) and
// their first hit's distance (a) instead of adding to the accumulation.
AIR_CONST uint kFlagVolumeMarch = 2048u;
AIR_CONST uint kFlagProbe = 4096u; // a probe's path for the march's ambient light (VolumeProbes.hlsl)
// Write the first surface's reflected indirect light split by lobe for a denoiser
// (TraceConstants::diffuseSignal, specularSignal; ReSTIR GI adds its own). Its direct light passes the
// denoiser: filtered by it, the shadows spread and the frame lost 2-10% of its light.
AIR_CONST uint kFlagSignals = 8192u;
// The clouds come from the real-time clouds' maps (CloudMaps.hlsli, CloudMarcher.h): the camera's
// rays from FrameData::cloudLayer, other rays that leave the scene from CloudData::skyMap, the sun's
// light through them from CloudData::shadowMap. No walks through them.
AIR_CONST uint kFlagCloudMaps = 16384u;
// With kFlagSignals: the first surface's direct light from emissive triangles goes to the signals too
// (split by lobe), so that the denoiser filters it with the rest (RaytracerSettings::denoiseDirect).
AIR_CONST uint kFlagDirectSignals = 32768u;
// Another feature adds the first surface's indirect light (slots::kExternalGi): paths end at the hit of
// the first surface's BSDF sample, keeping only what it reaches of the emitters and the sun's disc
// (weighed against NEE as always), not the sky.
AIR_CONST uint kFlagExternalGi = 65536u;
// The first surface is rasterized (PrimaryRaster, docs/architecture.md §8.23): TraceClosest takes the
// camera ray's hit from TraceConstants::rasterVisibility, and the sun lights that surface through the
// cascaded shadow maps of FrameData::raster where they cover it.
AIR_CONST uint kFlagRaster = 131072u;
// Real time: the camera's first surface reads its textures filtered over the pixel's footprint (a ray cone), the
// normal map's spread within it as roughness (Integrator.hlsli LoadSurface); else level 0, the samples filter.
AIR_CONST uint kFlagTextureFilter = 262144u;
// A feature after the denoiser draws the mirrors' reflections (slots::kMirrorSurfaces): the first surface of a mirror
// material (MaterialData::mirror) keeps its diffuse base alone (BsdfMaterial::mirror).
AIR_CONST uint kFlagMirrorElsewhere = 524288u;
// With kFlagRaster: the scene's dynamics move instances (leaves, balls; SceneDesc::dynamics), or its sea's waves, which
// the shadow maps leave out (they stay cached while the leaves blow about): where the maps light the first surface, a
// shadow ray against those alone (kInstanceMaskMovers) decides whether one of them hides the sun.
AIR_CONST uint kFlagRasterMovers = 1048576u;
// Water (Integrator.hlsli AIR_PT_WATER): the camera's water surface sends the path across and leaves its reflection
// to a second path, which the kernel runs (PathSample::branch*); set by the kernel on the camera's samples in real
// time (raytracing.waterSplit).
AIR_CONST uint kFlagWaterSplit = 2097152u;
// Water surfaces block the shadow rays of vertices in water: their light from above comes by the paths the BSDFs
// sample through the surface (unbiased, caustics; raytracing.waterShadows=0), not in straight lines.
AIR_CONST uint kFlagWaterBlocked = 4194304u;
// Real time with water (raytracing.water=1): the plain kernel and then the water kernel trace the frame, sharing its
// pixels by what the first sample's camera ray meets: the water kernel takes those that meet a water surface (every
// pixel while the camera is under water), the plain one the rest, at its own cost (it sees water further along its
// paths as still water). Their writes never meet: no barrier between them.
AIR_CONST uint kFlagWaterPixels = 8388608u;
// The hybrid frame's direct light (docs/architecture.md §8.34) holds the sun's at the first surface, over its whole
// disc: its paths take no sun sample there and do not count the disc their BSDF sample reaches from it (unless the
// vertex is where the light beneath a subsurface material leaves, which stays theirs).
AIR_CONST uint kFlagHybridDirect = 16777216u;
// Real time with water and the hybrid's traced indirect light (raytracing.waterRefract, docs/architecture.md §8.37): a
// camera's path ends at its first vertex in clear water (a surface, or a point of the medium where it scattered;
// Integrator.hlsli's WaterRefracts), which the water kernel that defers its reflection paths appends after them for
// Water.Refract to shade with the world radiance cache (WaterRefract.hlsl).
AIR_CONST uint kFlagWaterRefract = 33554432u; // 1 << 25
// Real time with water (raytracing.waterSunOnce, docs/architecture.md §8.37): a walk's scattering events in water take
// the sun in straight lines at one of them, chosen by weight, not each its own (Integrator.hlsli's TracePathFrom).
AIR_CONST uint kFlagWaterSunOnce = 67108864u; // 1 << 26
// The air's light in front of a camera ray's surface counted where the air is lit (raytracing.airShadows,
// docs/architecture.md §8.9): its sun's part times the sun's visibility, its sky's part times the sky's, at a point
// drawn along the ray (Integrator.hlsli's LitAerialPerspective). Without it the air glows as if nothing shaded it.
AIR_CONST uint kFlagAirShadows = 134217728u; // 1 << 27
// Negative diffuse albedo alpha selects ocean pixels. Rough sea stores -1 - foam coverage
// for its one-sample spatial resolve. Mirror sea uses -3 for the isolated current-frame layer.
AIR_CONST uint kFlagSeaResolve = 268435456u; // 1 << 28
// Accumulated paths and their direct lighting can cross thin glass.
AIR_CONST uint kFlagThinGlass = 536870912u; // 1 << 29
// Clear water, for kFlagWaterRefract: its light scatters little within this distance (metres): the scattering
// coefficient's largest channel times it under 1 (pools, mountain lakes; not the sea, coastal or murky waters).
AIR_CONST float kWaterRefractFreePath = 25.0f;
// The kernel writes each pixel's first surface (PrimaryHit) for the hybrid's GI and reflections (TracedIndirect.h).
AIR_CONST uint kFlagPrimaryHits = 1073741824u;     // 1 << 30
AIR_CONST float kMissReflectionDistance = 1000.0f; // a reflected ray that leaves the scene, metres

// FrameData::waterMirror (raytracing.waterMirror, docs/architecture.md §8.37): the water surfaces the camera sees from
// the air that are shown without a random choice, for a frame whose denoiser leaves them alone: the mirror image one
// ray finds and the light one refracted ray finds under the surface, each with its share. Bits: the sea's surface,
// the other bodies of water, that Water.Mirror lights the bodies and what the mirror rays meet with the
// world radiance cache (else the sun and the open sky's mean light do), and the water of plain
// materials (MaterialData::ripples on a base smoother than kPlainWaterRoughness, opaque), whose mirror image
// IndirectReflectWater.hlsl adds in a frame of the hybrid's own.
AIR_CONST uint kWaterMirrorSea = 1u;
AIR_CONST uint kWaterMirrorBodies = 2u;
AIR_CONST uint kWaterMirrorCache = 4u;
AIR_CONST uint kWaterMirrorPlain = 8u;
AIR_CONST float kPlainWaterRoughness = 0.05f;
// The guides' mark of a pixel without noise (the diffuse albedo's alpha), which NRD leaves alone: water shown so,
// raster grass under its raster light. The separate mirror layer's sea has -3 (slots::kMirrorSea), the sea ResolveSea
// filters -1 less its foam.
AIR_CONST float kNoiselessGuide = -2.75f;

AIR_CONST uint kRasterMaxCascades = 4u;

// The sun's cascaded shadow maps (kFlagRaster): orthographic views along the sun, each over a slice of the
// camera's view distance, rendered with reversed depth (1 towards the sun).
struct RasterData
{
    uint cascadeCount;  // 0: the sun's shadows are traced
    float sunTanRadius; // tan of the sun disc's angular radius: a penumbra is this x 2 x the blocker distance
    float filterRadius; // the largest penumbra searched for, in metres from receiver to blocker
    // How far casters (a clustered mesh's coarser cut, slots::kClusterShadowError) and receivers may lie apart
    // per metre of view distance, in metres: part of the bias.
    float casterError;
    float4 cascadeEnd; // the camera's view distance (along its forward axis) where each cascade ends
    // World -> (u, v, depth) of cascade c: rows 3c, 3c + 1, 3c + 2 (dot with float4(p, 1)).
    float4 cascadeRows[12];
    // Per cascade: x metres per texel, y metres per unit of depth, z the map's size in texels, w 1 where the points
    // its filter finds partly lit are traced (RasterSettings::traceShadowEdges), else 0.
    float4 cascadeScale[4];
};

// Result of TraceClosest() in the integrator (not stored in buffers).
struct HitInfo
{
    bool hit;
    float t;
    uint instance;  // InstanceID()
    uint primitive; // PrimitiveIndex()
    float2 barycentrics;
};

struct CameraData
{
    float4 position; // xyz, w = tan(verticalFov / 2)
    float4 forward;  // xyz, w = aspect (width / height)
    float4 right;
    float4 up;
};

// Everything a frame needs that does not fit in push constants. One element per frame in an
// upload ring; TraceConstants::frameSlot selects it.
struct FrameData
{
    CameraData camera;
    CameraData previousCamera; // for motion vectors
    SkyData sky;               // sky radiance (a table or uniform) and the sun; uniform in the furnace
    CloudData clouds;          // the cloud layer and its resources; enabled == 0: none
    float2 jitter;             // sub-pixel offset in [-0.5, 0.5) for kFlagGlobalJitter
    uint frameIndex;
    uint flags;
    uint width;
    uint height;
    uint samplesPerPixel;
    uint maxBounces;
    uint lightCount;
    uint debugView;
    float debugScale;      // normalizes depth / intersection debug views
    uint lightTreeBounces; // NEE uses the light tree at path vertices below this, power beyond
    float exposure;        // radiance -> scene-linear, applied by Resolve
    uint cloudEvents;      // scattering events a walk through the clouds may take
    uint volumeEvents;     // scattering events a path may take in the volumes, besides its bounces
    uint coatModel;        // kCoat*: how coated materials evaluate their coat (IntegratorParams::coatModel)
    uint volumeCount;      // the scene's volumes (GpuScene::volumes)
    uint volumeTable;      // StructuredBuffer<VolumeData> (GpuScene::volumeTable)
    uint textureSets;      // StructuredBuffer<TextureSetData> (GpuScene::textureSetTable)
    uint particleShade;    // the shadows particles cast on the sun's light (ParticleView::shade), kInvalidIndex: none
    VolumeShadowsData volumeShadows; // their moment shadow maps, with kFlagVolumeMarch
    // With kFlagCloudMaps: the clouds over the camera's rays at half the render size (Texture2D<float4>:
    // rgb what they add, nits, a what they leave of what lies behind) and the distance to their front
    // (Texture2D<float>), CloudMarcher's reconstruction.
    uint cloudLayer;
    uint cloudDepth;
    // Metres the wind carried the clouds' base since the frame before (CloudMarcher::BeginFrame): their motion
    // vectors follow the layer back along it, as Clouds.Reconstruct does.
    float cloudWindX;
    float cloudWindZ;
    // 1: the view depth guide carries the clouds' depth where they cover the sky, for a denoiser that reprojects its
    // history by the depth (DLSS Ray Reconstruction); 0: the sky's.
    uint cloudDepthGuide;
    // 1: under kFlagExternalGi in a scene where nothing emits (raytracing.sunAlone) the first surface's BSDF sample,
    // which looks only for emitters and the sun's disc, is not traced where the surface's lobes are broader than the
    // disc (they find it with a negligible MIS weight); the sun's next event estimation takes the whole disc there, and
    // the path ends at its first vertex (Integrator.hlsli's SunAlone): a ray a pixel less, the same estimate.
    uint sunAlone;
    uint subsurfaceModel; // kSubsurface*: how light beneath subsurface materials finds where it leaves
    // Real time: a sample's indirect light (paths of two bounces or more, ReSTIR GI's) is scaled down to this
    // exposed luminance at most (fireflies a denoiser without history cannot spread); 0: no limit.
    float fireflyClamp;
    // Path regularization (IntegratorParams::regularization); 0: none. Then water's roulette and body term and the
    // sea's lobe (IntegratorParams::waterRoulette, waterBody, seaLobe), which keep RasterData 16-byte aligned.
    float regularization;
    float waterRoulette;
    float waterBody;
    float seaLobe;
    // The ripples of rippled materials (IntegratorParams::rippleHeading ..., Ripples.hlsli).
    float2 rippleHeading;
    float rippleTime;
    float rippleWind;
    float2 rippleDrift;
    float rippleGusts;
    float rippleScale;
    // The fog (docs/architecture.md §8.38): its media the volume kernels track (FogShared.h; 0: none, or the froxels
    // light it), their table (StructuredBuffer<FogMedium>, GpuScene::fogTable), whether the other kernels dim the sun's
    // light by the share of it the layer lets through and light the rays that leave the scene through it as the
    // froxels light the fog (1: the table's first medium is the layer; the froxels' real time) and the media's noise's
    // drift (metres).
    uint fogCount;
    uint fogTable;
    uint fogSunLayer;
    uint waterMirror; // kWaterMirror*: the water the camera sees shown without a random choice
    float3 fogDrift;
    uint motionDepth; // motion guide carries view-depth deltas (slots::kMotionDepth)
    // The sea where the TLAS leaves it out (slots::kSeaInstance; kInvalidIndex: none, or its triangles are there): its
    // InstanceData, its mean height relative to the render origin and how far its waves reach from it (metres). The
    // rays find it in its waves' fields (OceanField.hlsli).
    uint seaInstance;
    float seaLevel;
    float seaReach;
    uint pad1;
    RasterData raster; // with kFlagRaster
    GrassData grass;   // the raster grass (GrassShared.h)
};

// Root constants of PathTracer.Trace: bindless indices only.
struct TraceConstants
{
    uint frameData; // StructuredBuffer<FrameData>
    uint frameSlot;
    uint tlas;
    uint instances;       // StructuredBuffer<InstanceData>
    uint materials;       // StructuredBuffer<MaterialData>
    uint lights;          // StructuredBuffer<LightTriangle>
    uint bsdfLut;         // StructuredBuffer<float>
    uint accumulation;    // RWTexture2D<float4>: rgb = sum, a = sample count
    uint diffuseAlbedo;   // RWTexture2D<float4>, written with kFlagGuides
    uint specularAlbedo;  // RWTexture2D<float4>
    uint normalRoughness; // RWTexture2D<float4>
    uint viewDepth;       // RWTexture2D<float>
    uint motionVectors;   // RWTexture2D<float2>, or <float4> with motionDepth
    uint instanceLights;  // StructuredBuffer<uint>: first light-list entry per instance
    uint lightTree;       // StructuredBuffer<LightTreeNode>
    uint primaryHits;     // RWStructuredBuffer<PrimaryHit>, written with kFlagReSTIR, kFlagReSTIRGI or kFlagPrimaryHits
    uint giReservoirs;    // RWStructuredBuffer<GiReservoir>, written with kFlagReSTIRGI
    uint skyTable;        // StructuredBuffer<float>: the sky radiance table (SkyShared.h)
    // With kFlagSignals (RWTexture2D<float4>): the first surface's reflected indirect light per sample
    // through its diffuse base and its specular lobes, a = the reflected ray's length.
    uint diffuseSignal;
    uint specularSignal;
    // RWTexture2D<float4>, with kFlagGuides when someone reads it (else kInvalidIndex): the first
    // sample's emission at its first hit, exposed and through the air (slots::kEmission).
    uint emission;
    // With kFlagRaster: the visibility buffer (Texture2D<uint2>: scene instance + 1, 0 for nothing; the
    // primitive as HitInfo::primitive) and the sun's shadow maps (Texture2DArray<float>, kInvalidIndex:
    // none).
    uint rasterVisibility;
    uint rasterShadows;
    // With kFlagRaster and virtual shadow maps instead of the cascades: the frame's VirtualShadowData
    // (ByteAddressBuffer, kInvalidIndex: none) at byte virtualShadowOffset.
    uint virtualShadows;
    uint virtualShadowOffset;
    // The water the camera is in (StructuredBuffer<uint>, [0] its material, kInvalidIndex the air; written by
    // Water.Camera, WaterCamera.hlsl); kInvalidIndex: the air (no water in the scene). The water kernels
    // that leave their reflection paths to PathTracer.WaterBranch, and that pass, bind the reflection paths' buffer
    // here instead (a RWByteAddressBuffer / ByteAddressBuffer whose header holds the camera's water, WaterShared.h).
    uint waterCamera;
    // RWTexture2D<float4> (kInvalidIndex: not wanted): the air's light the pixel's samples took in front of their first
    // surfaces (their mean, exposed, a 1; kFlagAirShadows: where the air is lit), which the reflections' hits and
    // probegi take out of the frame's light again (TracedIndirect::Frame::airLight, slots::kAirLight). In a frame of
    // the hybrid's own Hybrid.DirectLight writes it instead.
    uint airLight;
    // With kFlagRaster: what the pixels show of the raster grass (Texture2D<uint4>, GrassRecord.hlsli); kInvalidIndex:
    // no grass this frame.
    uint grassRecords;
};

struct ResolveConstants
{
    uint frameData;
    uint frameSlot;
    uint accumulation; // Texture2D<float4>
    uint output;       // RWTexture2D<float4>
    // Under real-time volumes, for a denoiser (kInvalidIndex: none): the frame's surfaces alone
    // (Texture2D<float4>, the march's input) resolved into `before` (RWTexture2D<float4>, like output).
    // In the mutually exclusive sea resolve, surface holds the normal and roughness guide instead.
    uint surface;
    uint before;
    // For a denoiser that takes them (kInvalidIndex: none): the specular signal (Texture2D<float4>), whose a, the
    // specular rays' lengths, goes into specularHitDistance (RWTexture2D<float>, slots::kSpecularHitDistance).
    uint specularSignal;
    uint specularHitDistance;
    // The fog's froxels laid over the lit view (FroxelFogShared.h; kInvalidIndex: none): their light and transmittance
    // in front of each slice's far boundary (Texture3D<float4>), the light beyond (Texture2D<float4>), their
    // FroxelFrame (ByteAddressBuffer at fogOffset) and the guides' view depth (Texture2D<float>). The transmittance
    // (RWTexture2D<float>, slots::kSurfaceTransmittance; kInvalidIndex: none) is written, or with
    // fogTransmittanceScale multiplied by the fog's.
    uint fog;
    uint fogFar;
    uint fogData;
    uint fogOffset;
    uint fogDepth;
    uint fogTransmittance;
    uint fogTransmittanceScale;
    uint seaGuide;   // kFlagSeaResolve: the diffuse albedo's alpha, otherwise kInvalidIndex
    uint mirrorSea;  // Optional RGBA16F UAV. Receives the current sea sample before reconstruction.
    uint terrainSea; // Keep more fine detail close to a beach. Wakes retain their wider filter.
};

struct MirrorSeaConstants
{
    uint layer;
    uint output;
    uint width;
    uint height;
    uint renderWidth;
    uint renderHeight;
    float jitterX;
    float jitterY;
};

#ifdef __cplusplus
static_assert(sizeof(CameraData) == 64);
static_assert(sizeof(RasterData) == 288);
static_assert(sizeof(FrameData) == 832 + sizeof(SkyData) + sizeof(GrassData));
static_assert(sizeof(FrameData) <= 2048, "a structured buffer's stride is at most 2048 bytes");
static_assert(sizeof(TraceConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(ResolveConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#endif

#endif
