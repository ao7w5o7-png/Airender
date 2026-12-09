// Path tracer data shared by C++ and HLSL (see air/renderer/shader/HlslCompat.h).
#ifndef AIR_PATH_TRACER_SHARED_H
#define AIR_PATH_TRACER_SHARED_H

#include "GrassShared.h"
#include "NrcShared.h"
#include "VolumeMarchShared.h"
#include "air/renderer/shader/CloudShared.h"
#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/SkyShared.h"
#include "air/renderer/shader/VolumeShared.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
using namespace air::hlsl;
using air::gpu::CloudData;
using air::gpu::SkyData;
using air::gpu::VolumeData;
#endif

// Debug views (pathtracer.debugView). Everything but kDebugNone replaces the radiance.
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
AIR_CONST uint kDebugNrcCache = 10;     // the neural radiance cache's prediction at the first hit (pathtracer.nrc)
// The real-time volumes' ray march (VolumeMarch.hlsl, pathtracer.volumeMarch), over the surfaces:
AIR_CONST uint kDebugVolumeSteps = 11;    // heatmap: lit steps / debugScale
AIR_CONST uint kDebugVolumeRate = 12;     // lighting rate: blue every pixel, green shared by 2 x 2, red by 4 x 4
AIR_CONST uint kDebugVolumeSegments = 13; // heatmap: volumes the camera ray crosses (of kMarchMaxVolumes)
// Where the clear coats' network shades the first surface (blue) and how much it corrects the analytic
// approximation towards the mirror direction (green brighter, red darker; full at 2x / 0.5x); other
// coat models purple, the rest grey.
AIR_CONST uint kDebugNeuralCoat = 14;
// The light a GI feature that consumes slots::kExternalGi adds (kFlagExternalGi): the first surface's
// reflection of the sky and of the light other surfaces reflect (not of their emission), as traced paths
// find it. kDebugIndirect counts the sky the first surface reflects as direct light.
AIR_CONST uint kDebugExternalGi = 15;
// kDebugExternalGi by the first surface's lobes, without the air in front, as if they were white: the light
// of its diffuse lobe divided by its diffuse albedo (the irradiance / pi; 0 without a diffuse lobe, e.g.
// metals), and of its specular lobes divided by their albedo (the guides' split sum). probe_gi.view=2 / 3's
// references.
AIR_CONST uint kDebugGiIrradiance = 16;
AIR_CONST uint kDebugGiSpecular = 17;
// Clustered meshes (docs/architecture.md §8.22) at the first hit, lit by a fixed light so their shapes read: each
// cluster in its own colour, the level of detail it comes from (its group's depth: 0 the original triangles,
// blue, to red at 8 and beyond), each triangle in its own colour. Other meshes are grey (by triangle in the last).
AIR_CONST uint kDebugClusters = 18;
AIR_CONST uint kDebugClusterLevels = 19;
AIR_CONST uint kDebugTriangles = 20;
// The sun's virtual shadow maps at the first surface (pathtracer.virtualShadows): the level its footprint reads, its
// page's edges, pages rendered this frame bright, missing ones magenta.
AIR_CONST uint kDebugVirtualShadows = 21;
// The alpha tests (Cutout.hlsli) the camera ray and a ray from its first hit towards the sun ask for, / debugScale,
// raw: what opacity micromaps leave to the shaders (docs/architecture.md §8.31).
AIR_CONST uint kDebugAlphaTests = 22;
AIR_CONST uint kDebugViewCount = 23;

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
// Paths end in the neural radiance cache (NrcShared.h) where their footprint has spread enough.
AIR_CONST uint kFlagNrc = 256u;
AIR_CONST uint kFlagNrcTrain = 512u;     // set by the kernel on its pixel's training path
AIR_CONST uint kFlagNrcUnbiased = 1024u; // that training path is never ended by the cache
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
// (split by lobe), so that the denoiser filters it with the rest (PathTracerSettings::denoiseDirect).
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
// With kFlagRaster: the scene's dynamics move instances (leaves, balls; SceneDesc::dynamics) the shadow maps leave out
// (they stay cached while the leaves blow about): where the maps light the first surface, a shadow ray against those
// alone (kInstanceMaskMovers) decides whether one of them hides the sun.
AIR_CONST uint kFlagRasterMovers = 1048576u;
AIR_CONST float kMissReflectionDistance = 1000.0f; // a reflected ray that leaves the scene, metres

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

// The neural coat's parameters as float4s (NeuralCoat.hlsli kNeuralCoatParameters / 4), the size of its
// constant buffer before padding to 256 bytes (FrameData::neuralCoat).
AIR_CONST uint kNeuralCoatParameterVectors = 245u;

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
    float debugScale;                // normalizes depth / intersection debug views
    uint lightTreeBounces;           // NEE uses the light tree at path vertices below this, power beyond
    float exposure;                  // radiance -> scene-linear, applied by Resolve
    uint cloudEvents;                // scattering events a walk through the clouds may take
    uint volumeEvents;               // scattering events a path may take in the volumes, besides its bounces
    uint coatModel;                  // kCoat*: how coated materials evaluate their coat (IntegratorParams::coatModel)
    NrcData nrc;                     // the neural radiance cache, with kFlagNrc
    uint volumeCount;                // the scene's volumes (GpuScene::volumes)
    uint volumeTable;                // StructuredBuffer<VolumeData> (GpuScene::volumeTable)
    uint textureSets;                // StructuredBuffer<TextureSetData> (GpuScene::textureSetTable)
    uint neuralCoat;                 // ByteAddressBuffer: the neural coat's parameters (NeuralCoat.hlsli)
    VolumeShadowsData volumeShadows; // their moment shadow maps, with kFlagVolumeMarch
    // With kFlagCloudMaps: the clouds over the camera's rays at half the render size (Texture2D<float4>:
    // rgb what they add, nits, a what they leave of what lies behind) and the distance to their front
    // (Texture2D<float>), CloudMarcher's reconstruction.
    uint cloudLayer;
    uint cloudDepth;
    uint subsurfaceModel; // kSubsurface*: how light beneath subsurface materials finds where it leaves
    // Real time: a sample's indirect light (paths of two bounces or more, ReSTIR GI's) is scaled down to this
    // exposed luminance at most (fireflies a denoiser without history cannot spread); 0: no limit.
    float fireflyClamp;
    // Path regularization (IntegratorParams::regularization); 0: none. Then padding that keeps RasterData
    // 16-byte aligned.
    float regularization;
    float regularizationPad0;
    float regularizationPad1;
    float regularizationPad2;
    RasterData raster; // with kFlagRaster
    GrassData grass;   // the rasterized first surface's grass (GrassShared.h)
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
    uint motionVectors;   // RWTexture2D<float2>
    uint instanceLights;  // StructuredBuffer<uint>: first light-list entry per instance
    uint lightTree;       // StructuredBuffer<LightTreeNode>
    uint primaryHits;     // RWStructuredBuffer<PrimaryHit>, written with kFlagReSTIR or kFlagReSTIRGI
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
};

struct ResolveConstants
{
    uint frameData;
    uint frameSlot;
    uint accumulation; // Texture2D<float4>
    uint output;       // RWTexture2D<float4>
    // Under real-time volumes, for a denoiser (kInvalidIndex: none): the frame's surfaces alone
    // (Texture2D<float4>, the march's input) resolved into `before` (RWTexture2D<float4>, like output).
    uint surface;
    uint before;
};

#ifdef __cplusplus
static_assert(sizeof(CameraData) == 64);
static_assert(sizeof(RasterData) == 288);
static_assert(sizeof(FrameData) == 976 + sizeof(GrassData));
static_assert(sizeof(FrameData) <= 2048, "a structured buffer's stride is at most 2048 bytes");
static_assert(sizeof(TraceConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(ResolveConstants) <= 128, "push constants are limited to 128 bytes");
} // namespace air::pt::gpu
#endif

#endif
