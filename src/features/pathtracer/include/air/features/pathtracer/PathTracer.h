#pragma once

// Progressive GPU path tracer (offline / film quality, and interactive preview).
//
// Each frame AddPasses() appends these render graph passes:
//   PathTracer.Trace    DispatchRays: N samples per pixel into a persistent RGBA32F accumulation
//                       buffer, plus first-hit guide textures for denoisers
//   PathTracer.ReSTIR*  Compute, with restir.di / restir.gi: the direct / indirect light at the
//                       first surface by ReSTIR DI / GI (src/ReSTIR.h), added to the accumulation
//   NRC.*               Compute, with nrc: the neural radiance cache's training (src/RadianceCache.h)
//   VolumeMarch.*       Compute, with volumeMarch: the volumes ray marched over the surfaces
//                       (src/VolumeMarcher.h)
//   PathTracer.Resolve  Compute: average * exposure (or a debug view) into the frame output
// The estimator (shaders/Integrator.hlsli: NEE + MIS over emissive triangles, energy-conserving
// GGX) is shared with the CPU ReferenceRenderer. The output is scene-linear and exposed
// (radiance * ExposureScale(EV100)); the `tonemap` feature turns it into a display image.

#include "air/features/pathtracer/HybridIndirectSettings.h"
#include "air/features/pathtracer/VirtualShadows.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Scene.h"
#include "air/renderer/ShaderLoader.h"
#include "air/rhi/RHIDevice.h"

#include <filesystem>
#include <memory>
#include <optional>

namespace air::pt
{

// ReSTIR (docs/architecture.md §8.7, §8.8): the light at each pixel's first surface, resampled
// across pixels and frames instead of estimated by each path alone.
// When ReSTIR DI / GI run. Reuse pays off in single frames (real-time, under a denoiser); when
// frames accumulate, plain paths converge about as fast for the same time.
inline constexpr u32 kReSTIROff = 0;
inline constexpr u32 kReSTIRRealTime = 1; // only with accumulate=false
inline constexpr u32 kReSTIRAlways = 2;   // also when accumulating (e.g. to check it is unbiased)

struct ReSTIRSettings
{
    u32 di = kReSTIRRealTime;    // direct light (shaders/ReSTIRDI.hlsli) instead of one NEE sample
    u32 gi = kReSTIRRealTime;    // indirect light, all paths of two or more bounces (shaders/ReSTIRGI.hlsli)
    u32 lightCandidates = 8;     // initial candidates: light points chosen by power
    u32 bsdfCandidates = 1;      // initial candidates: BSDF rays that may reach an emitter
    u32 spatialSamples = 2;      // neighbours reused per pixel
    u32 disocclusionSamples = 8; // neighbours reused where a pixel has no temporal history
    float spatialRadius = 30.0f; // pixels
    u32 maxConfidence = 20;      // DI: cap of the temporal history, in frames' worth of candidates
    // GI: the same, shorter. A sample stays correlated with itself for as long as it is kept, and a
    // denoiser (DLSS Ray Reconstruction) takes such noise for detail: 20 frames left a mottled pattern
    // that crawled while the camera moved, 8 a bright dot held for frames in a stair's shaded corner; 4
    // denoised best on every view measured, at more noise per raw frame (docs/architecture.md §8.8).
    u32 giMaxConfidence = 4;
    // Trace the visibility the MIS weights need (one shadow ray per reused reservoir). Off: fewer
    // rays, but penumbrae come out darker (the classic biased visibility reuse).
    bool unbiased = true;

    bool operator==(const ReSTIRSettings&) const = default;
};

// Neural radiance cache (docs/architecture.md §8.11; Mueller et al. 2021): paths end where their
// footprint has spread enough, usually at the first diffuse bounce, and take the light reflected
// there from a small network trained every frame on a few longer paths. Far less noise and fewer
// rays per pixel than following the path, at some bias; it replaces ReSTIR GI while on.
inline constexpr u32 kNrcOff = 0;
inline constexpr u32 kNrcRealTime = 1; // only with accumulate=false
inline constexpr u32 kNrcAlways = 2;   // also when accumulating (e.g. to measure its bias)

struct RadianceCacheSettings
{
    u32 mode = kNrcOff;
    // A path ends where its footprint's spread exceeds this times the primary vertex's (paper: 0.01).
    float spread = 0.01f;
    u32 trainingPaths = 1u << 15; // per frame, one per tile of pixels
    u32 steps = 4;                // optimizer steps per frame, over the training paths
    float learningRate = 1e-2f;
    u32 unbiasedPeriod = 16; // 1 in this many training paths is never ended by the cache
    u32 tableLog2 = 16;      // hash grid entries per level, log2 (a change starts a new network)
    // On the GPU's matrix units (Shader Model 6.10 linear algebra) where the device has them; off:
    // the float32 kernels everywhere.
    bool linearAlgebra = true;

    bool operator==(const RadianceCacheSettings&) const = default;
};

// Real-time volumes (docs/architecture.md §8.13): the scene's volumes ray marched over the surfaces
// and lit through moment shadow maps, instead of tracked by every path. Light is scattered once on its
// way to the camera and the shadows are approximations: biased, but free of noise and a fraction of
// the cost of tracking.
inline constexpr u32 kVolumeMarchOff = 0;
inline constexpr u32 kVolumeMarchRealTime = 1; // only with accumulate=false
inline constexpr u32 kVolumeMarchAlways = 2;   // also when accumulating (e.g. to measure its bias)
inline constexpr u32 kMaxVolumeLights = 8;     // light groups with moment shadow maps (VolumeMarchShared.h)
inline constexpr u32 kMaxLightOrigins = 4;     // maps of one of them (VolumeMarchShared.h)

struct VolumeMarchSettings
{
    u32 mode = kVolumeMarchRealTime;
    float step = 1.0f;             // the march's step, in voxels of `level`
    u32 level = 0;                 // the level of detail of the bricks it reads (0 the finest, 2 the coarsest)
    u32 shadowSize = 256;          // texels per side of every moment shadow map
    u32 shadowLevel = 1;           // the level their marches read
    float shadowStep = 1.0f;       // their step, in voxels of that level
    u32 lights = kMaxVolumeLights; // light groups that light the volumes (those that matter most to them)
    // Shadow maps of a large emitter close to the volumes, from points spread over it (1: its centre).
    u32 lightOrigins = kMaxLightOrigins;
    bool air = true; // the aerial perspective dims the volumes at the depth their light comes from
    // Adaptive sampling groups: a wave of pixels whose transmittance is below shareBelow2 lights each
    // step once per 2 x 2 pixels, below shareBelow4 once per 4 x 4 (VolumeMarch.hlsl); so does one
    // whose steps lie where a voxel covers shareFootprint2 (shareFootprint4) pixels or more.
    bool adaptive = true;
    float shareBelow2 = 0.3f;
    float shareBelow4 = 0.1f;
    float shareFootprint2 = 2.0f;
    float shareFootprint4 = 4.0f;
    // Render the shadow maps every frame (to measure them) instead of when what they show changed.
    bool everyFrame = false;
    // In real time without a denoiser of the whole frame: filter the volumes' layer over frames
    // (VolumeTemporal.hlsl), this frame's weight temporalBlend.
    bool temporal = true;
    float temporalBlend = 0.1f;

    bool operator==(const VolumeMarchSettings&) const = default;
};

// The real-time clouds (docs/architecture.md §8.19, src/CloudMarcher.h): instead of every path's walk
// through them, a ray march of the clouds over the camera's rays at a sixteenth of the render's pixels
// per frame (reprojected for the rest, at the render's size), a map of the sky through them for the other rays that
// leave the scene and a shadow map of them for the sun.
struct CloudMarchSettings
{
    u32 mode = 1;         // kReSTIROff, kReSTIRRealTime (with accumulate=false), kReSTIRAlways
    u32 steps = 96;       // samples a camera ray may take in the clouds
    u32 lightSamples = 8; // jittered samples towards the sun, before the cached far shadow in cumulus
    u32 skySteps = 48;    // the same for the sky map
    u32 skyLightSamples = 4;
    // The clouds' clock: seconds of wind so far (they drift with it, Clouds::windSpeed). Real-time frames
    // advance it by windStep (0 stills them); accumulation holds it.
    float time = 0.0f;
    float windStep = 1.0f / 60.0f;
    bool neuralLight = true;     // learned in-scattering at the default cumulus budget
    bool neuralSegments = false; // integrate longer camera intervals with the learned light model
    float motionStride = 2.5f;   // pixels between moving cumulus rays, 4 keeps the stationary resolution

    bool operator==(const CloudMarchSettings&) const = default;
};

// The fog (docs/architecture.md §8.38, renderer/Fog.h): how the scene's fog media are rendered. Tracked, they are media
// the volume kernel's paths scatter in (the reference: every order, every light); in froxels (src/FroxelFog.h) their
// single scattering is lit per froxel (the sun through traced visibility: god rays; the sky through traced openness;
// the brightest light groups through shadow rays), kept over frames, and laid over the frame by PathTracer.Resolve.
inline constexpr u32 kFogOff = 0;
inline constexpr u32 kFogAuto = 1;    // tracked when accumulating, froxels in real time
inline constexpr u32 kFogFroxels = 2; // froxels always
inline constexpr u32 kFogTracked = 3; // tracked always (the volume kernel also in real time)
struct FogSettings
{
    u32 mode = kFogAuto;
    u32 tile = 8;            // pixels of the render size on a froxel's side
    u32 slices = 128;        // froxels along a column, growing with the depth
    float nearDepth = 1.0f;  // metres: the slices' scale near the camera (slice s ends at near (ratio^(s / n) - 1))
    float distance = 200.0f; // metres of view depth the froxels reach; beyond, the layer in closed form
    // A froxel traces its rays (the sun's visibility, the sky's openness, a light group's shadow) every rate-th frame,
    // in turn, and keeps them over at most `history` traced frames (accumulating: every frame, a running mean).
    u32 rate = 4;
    u32 history = 16;
    u32 lights = 8;            // light groups the froxels weigh (the brightest at the camera), at most 16
    float groundAlbedo = 0.2f; // the ground's albedo, for the light it sends up into the fog
    // The higher orders of scattering, as a share of the single scattering's light times the albedo and how dense the
    // fog is around a froxel (its optical depth over 10 m): measured against the tracked fog (docs/architecture.md
    // §8.38).
    float multiple = 0.5f;

    bool operator==(const FogSettings&) const = default;
};

// Clear coats (docs/architecture.md §8.17): how coated materials evaluate the light their coat lets in
// and out again.
inline constexpr u32 kCoatModelNeural = 0;      // an MLP trained for the scene's coated materials
inline constexpr u32 kCoatModelRandomWalk = 1;  // the reference: a random walk per evaluation (noisy)
inline constexpr u32 kCoatModelApproximate = 2; // one bounce through a smooth coat, analytic

// The first surface rasterized (docs/architecture.md §8.23, pathtracer.raster): the camera rays' first hits
// from a visibility buffer (mesh instances by vertex pulling, clustered meshes by mesh shaders at the frame's
// level of detail), and the sun's light on that surface through cascaded shadow maps whose penumbrae are as
// wide as the sun's disc makes them. The rest of each path is traced as before.
struct RasterSettings
{
    bool enabled = false;
    // The clusters hidden behind the depth of the clusters drawn first are not drawn (two passes against a
    // depth pyramid: last frame's guess, then this frame's for what it missed); the image does not change.
    bool occlusionCulling = true;
    // With mesh shaders: the mesh instances drawn as meshlets, culled with the clusters on the GPU (frustum and depth
    // pyramid; RasterMeshlets.h); the image does not change. Off: by vertex pulling, culled on the CPU by their boxes.
    bool meshlets = true;
    bool sunShadowMaps = true; // false: the sun's shadows at the first surface are traced
    u32 cascades = 4;          // 1 .. gpu::kRasterMaxCascades
    u32 shadowResolution = 2048;
    float shadowDistance = 150.0f;    // metres of view distance the maps cover; beyond, the shadows are traced
    float shadowFilterRadius = 30.0f; // metres: the farthest blocker a penumbra is searched for
    // The points the maps' filter finds partly lit (a shadow's edge) are traced: the maps' texels, several
    // pixels wide near the camera, otherwise show as steps along every shadow. Off: the filter's value.
    bool traceShadowEdges = true;
    // The sun's maps as virtual shadow maps (docs/architecture.md §8.32): clipmap levels of pages around the
    // camera, rendered where the receivers need them and the casters changed, cached otherwise. Off: the cascades.
    bool virtualShadows = true;
    u32 virtualShadowPages = 2048;          // the pool's physical pages (128 x 128 texels each)
    u32 virtualShadowBudget = 384;          // pages a frame renders at most; the others in the next frames
    float virtualShadowLodBias = 0.0f;      // log2 of the texels per pixel footprint: positive is coarser
    float virtualShadowCutTolerance = 6.0f; // texels of a level a changed cluster must move to make its pages dirty
    bool operator==(const RasterSettings&) const = default;
};

// Raster grass (docs/architecture.md §8.31): blades made every frame around the camera into the rasterized first
// surface (RasterSettings) on the materials that grow it (renderer::Material::grass); rays see the ground under them.
struct GrassSettings
{
    bool enabled = true;
    float density = 600.0f;    // blades per square metre, all within fullDistance (at most 1020)
    float height = 0.3f;       // metres: the mean blade's
    float width = 0.006f;      // metres: the mean blade's at its base
    float radius = 45.0f;      // metres around the camera (at most the ground map's reach, some 49 m)
    float fullDistance = 7.0f; // metres: beyond, fewer blades by the square of the distance, each wider
    float translucency = 0.8f; // the sun's light through a blade from behind (a leaf's: near what it reflects)
    float stiffness = 0.04f;   // metres of tip per metre of blade per m/s of wind
    bool operator==(const GrassSettings&) const = default;
};

// The hybrid frame (docs/architecture.md §8.34), in real time over the rasterized first surface. Its direct light: the
// sun's light at the first surface computed over the rasterized surfaces with the kernel's BSDF over the sun's whole
// disc (no noise), times the sun's visibility, which rays across the disc measure and filters denoise as visibility;
// the emissive triangles' from ReSTIR DI as before.
struct HybridSettings
{
    bool preset = false;      // pathtracer.hybrid: raster and every part of the hybrid frame on (an OR, not a change)
    bool direct = false;      // pathtracer.hybridDirect: the hybrid's direct light
    u32 sunRays = 1;          // rays across the sun's disc per pixel and frame
    u32 rate = 1;             // 1: every pixel traces every frame; 2: one pixel of each 2 x 2, in turn
    u32 history = 32;         // frames the visibility's history spans at most
    float filter = 1.0f;      // the visibility filter's radius as a share of the penumbra's width; 0: none
    bool grassShadows = true; // the grass blades' contact shadows, marched through the frame (they are in no TLAS)
    // Under pathtracer.airShadows in a frame of the hybrid's own: the air's two rays are traced by one pixel of each
    // cell of airCell x airCell pixels a frame, in turn (1, 2 or 4), and kept over frames per cell. 4: terrain_forest's
    // rays took 0.15 ms at 1280 x 720 (0.32 ms at 2, their history converging four times sooner).
    u32 airCell = 4;
    bool operator==(const HybridSettings&) const = default;
};

// What the last frame made of the hybrid's direct light (PathTracer::GetHybridStatus).
struct HybridStatus
{
    bool direct = false;   // the first surface's sun light was the hybrid's
    bool ownFrame = false; // the kernel did not run for the first surface (the hybrid's passes wrote what it writes)
    // Its surface pass drew the emissive triangles' light sample (a frame of its own where neither ReSTIR DI nor
    // PathTracer.Indirect.Light draws it).
    bool lightSample = false;
    // Why the direct light asked for is not the hybrid's (a literal; empty: it is, or it was not asked for).
    const char* fallback = "";
    u32 historyResets = 0; // times the visibility's history started again
};

struct PathTracerSettings
{
    u32 width = 1920;
    u32 height = 1080;
    u32 samplesPerPixelPerFrame = 4; // raise for offline throughput, lower for interactive preview
    // A cap only: Russian roulette ends paths without bias long before it. 8 kept 87% of the indirect
    // light of `door` (a room lit through a door ajar); 32 costs 1-7% of a real-time frame.
    u32 maxBounces = 32;
    u32 targetSamples = 1024; // IsConverged() once reached; tracing stops there
    // false: every frame shows only its own samples (input for a real-time denoiser such as DLSS RR,
    // which needs the frame's jitter from the blackboard).
    bool accumulate = true;
    u32 glassView = 0;  // hybrid pane diagnostics: RGB transmission, guide layer, depth behind
    bool guides = true; // write the denoiser guide textures (blackboard slots::kDiffuseAlbedo ...)
    // Set by the feature from what other features consume (not parameters): the first surface's light
    // split by lobe (slots::kDiffuseSignal ...), and, under real-time volumes, guides that describe the
    // volumes where they hide the surfaces with the frame without them (slots::kColorBeforeTransparency).
    bool signals = false;
    // Set by the feature (not a parameter): a denoiser takes the specular rays' lengths (slots::kSpecularHitDistance),
    // which the resolve copies from the specular signal (on with it).
    bool specularHitDistance = false;
    // The first surface's direct light from emissive triangles in the signals too (its NEE and ReSTIR
    // DI's shading, split by lobe), so that the denoiser filters it with the indirect light; the sun's
    // stays out (its sharp shadows washed out). Off: it passes the denoiser, TAA alone smooths it
    // (docs/architecture.md §8.14).
    bool denoiseDirect = true;
    // Real time: a sample's indirect light is scaled down to this exposed luminance at most (fireflies where a
    // denoiser has no history yet: uncovered by a moving camera); 0: no limit. Accumulating it is never limited.
    float fireflyClamp = 0.0f;
    // Path regularization (IntegratorParams::regularization): a vertex after the first is at least
    // regularizeShare times as rough as the roughest before it (the low sun mirrored by water onto walls spreads
    // instead of sparkling; biased, the energy stays). kReSTIR* values: off, when not accumulating, always.
    u32 regularize = kReSTIRRealTime;
    // The camera's first surface reads its textures filtered over the pixel's footprint, the normal map's spread
    // within it as roughness (kFlagTextureFilter); kReSTIR* values. Accumulating, the samples filter them.
    u32 textureFilter = kReSTIRRealTime;
    float regularizeShare = 0.25f; // 0.5 lost 6% of the light on harbor's water, 0.25 none measurable
    bool transparencyGuides = false;
    // Set by the feature from what other features consume (not parameters): another feature adds the
    // first surface's indirect light (slots::kExternalGi), so paths end at the first surface's BSDF sample
    // with what it reached of the emitters and the sun (kFlagExternalGi); and the guides include the
    // first hit's emission (slots::kEmission).
    bool externalGi = false;
    // Set by the feature when another draws the mirrors' reflections after the denoiser (slots::kMirrorSurfaces): the
    // first surface of a mirror material keeps its diffuse base alone (kFlagMirrorElsewhere).
    bool mirrorElsewhere = false;
    bool separateMirrorSea = false; // A post feature consumes the raw, current-frame sea layer.
    bool emissionGuide = false;
    // Set by the feature (not a parameter): another feature takes the air out of the frame (slots::kAirLight).
    bool airLightGuide = false;
    // Set by the feature (not a parameter): another feature consumes slots::kAuxView, a face a frame of a cube of
    // low-resolution views around the camera, traced like the frame (its first surface's emission and direct light,
    // the guides), auxResolution texels on a side.
    bool auxView = false;
    // Set by the feature (not a parameter): DLSS Ray Reconstruction denoises the frame (slots::kRayReconstruction), so
    // that the hybrid's GI keeps its samples independent (HybridIndirectSettings::reuse).
    bool rayReconstruction = false;
    bool motionDepth = false; // a temporal filter requested previous view depth (slots::kMotionDepth)
    u32 auxResolution = 128;
    float auxSunExtent = 48.0f; // metres around the camera the view from the sun covers (half its side)
    bool nextEventEstimation = true;
    // The air's light in front of a camera ray's surface counted where the air is lit (kFlagAirShadows,
    // docs/architecture.md §8.9): two rays a pixel from a point along the ray, to the sun and to the sky. Off: the
    // physical sky's tables as they are, as if nothing in the scene shaded the air (a sealed room glows).
    bool airShadows = true;
    // Real time with an external GI (the hybrid's, probe_gi's) in a scene where nothing emits: the first surface's
    // BSDF sample, which would look only for the sun's disc there, is not traced where the surface's lobes are broader
    // than the disc; the sun's next event estimation takes the whole disc (FrameData::sunAlone). Off: traced, to
    // compare.
    bool sunAlone = true;
    // NEE at the first lightTreeBounces path vertices chooses lights with the light tree (power,
    // distance and orientation from the vertex), deeper ones by power alone (O(1)). 0: by power only.
    // At every vertex the tree halves the noise of many_lights per sample but costs ~3x the trace
    // time (a walk of ~log2(lights) dependent loads per sample): off by default, worth it for
    // offline references of many-light scenes (docs/architecture.md §8.6).
    u32 lightTreeBounces = 0;
    // Scattering events a path's walk through the clouds may take before it is given up (its light
    // lost). Thick clouds scatter light hundreds of times before it leaves them.
    u32 cloudEvents = 256;
    // Scattering events a path may take in the scene's volume, on top of its maxBounces surfaces,
    // before its light is given up. A bright medium (albedo near 1) needs hundreds.
    u32 volumeEvents = 256;
    ReSTIRSettings restir;
    RadianceCacheSettings nrc;
    HybridIndirectSettings hybridIndirect; // the hybrid's GI and reflections (HybridIndirectSettings.h)
    VolumeMarchSettings volumeMarch;
    CloudMarchSettings cloudMarch;
    FogSettings fog;
    RasterSettings raster;
    GrassSettings grass;
    HybridSettings hybrid;
    bool furnace = false;     // white materials, emitters off, auto exposure on the environment
    u32 debugView = 0;        // gpu::kDebug*
    float debugScale = 10.0f; // metres for the depth view, intersections for the heatmap
    // Length of the Halton(2, 3) jitter sequence used with accumulate=false. Fixed after Initialize().
    u32 jitterPhases = 32;
    // DXR 1.2 shader execution reordering when the device actually reorders. Off by default: with
    // this kernel's cheap shading the reorder costs more than it saves (docs/architecture.md §8.2).
    bool shaderExecutionReordering = false;
    u32 coatModel = kCoatModelNeural;
    // Subsurface scattering (docs/architecture.md §8.20): how the light beneath a subsurface material
    // finds where it leaves (Subsurface.hlsli kSubsurface*: 0 the neural profile, 1 the random walk,
    // 2 Burley's profile). The walk is exact for any shape and cost about as much as the profiles.
    u32 subsurfaceModel = 1;
    // Water (docs/architecture.md §8.37): the camera's water surface seen from the air leaves its reflection to a
    // second path and the first goes across it (kFlagWaterSplit; kReSTIR* values: off, when not accumulating, always),
    // which takes away the noise of choosing one by the Fresnel reflectance; and how vertices in water see the light
    // above it: in straight lines through the surface (true: smooth, no caustics) or only by the paths the BSDFs sample
    // through it (false, kFlagWaterBlocked: unbiased, noisy). water: 0 the plain kernels draw water materials as their
    // still water (MaterialData::baseColor under a smooth surface), to compare looks and cost; 1 the water kernels, in
    // real time only for the pixels whose camera ray meets water (kFlagWaterPixels: the plain kernels take the others,
    // at their cost); 2 the water kernels for every pixel.
    u32 waterSplit = kReSTIRRealTime;
    bool waterShadows = true;
    u32 water = 1;
    // waterSunOnce: in real time a path's walk in water takes the sun in straight lines (waterShadows) at one of its
    // scattering events, chosen among them by what each would take unshadowed, instead of at every one
    // (kFlagWaterSunOnce; unbiased, one shadow test of three rays a walk: 4.3 ms less under coast's sea in mode B;
    // docs/architecture.md §8.37).
    bool waterSunOnce = true;
    // waterRoulette: in real time, after a scattering event in water a path goes on with probability min(1, this times
    // its throughput's largest component): unbiased, lower ends deep water's long walks sooner but is noisier
    // (accumulating and with the camera under water: 4). 1 rather than 4 took 0.32 ms off coast's frame in mode B
    // and 1.4 ms off coast_vista's, and its frames under DLSS flickered within 6% as much. waterBody (metres, real
    // time; 0: off; accumulating: off): where the camera's ray meets water farther than this, the light the water sends
    // back up is the body's term instead of the paths through it, the sea's biased term (coast's sea beyond 25 m 0.5 -
    // 1.3% darker by rows, for 0.82 ms less; docs/architecture.md §8.37).
    float waterRoulette = 1.0f;
    float waterBody = 25.0f;
    // In real time, reflect the camera's ray about the wave normal on split water surfaces. Foam stays diffuse.
    bool waterMirror = false;
    // seaLobe: the share of the sea's slope variance under a pixel's footprint (the waves it averages away) that its
    // GGX lobe takes as alpha^2 (docs/architecture.md §8.36): GGX's tails see steeper facets at grazing views than the
    // waves' Gaussian slopes do, so that the whole variance darkens the far sea, and a small share narrows the sun's
    // glitter, which flickers under DLSS. 0.42 of it, without the facet weight (real time leaves it out): every band
    // within 4% of the reference, the open sea's flickering pixels 1.62 times the whole variance's.
    float seaLobe = 0.42f;
    // ripples: a scale of every material's ripples (renderer::Material::ripples, Ripples.hlsli); 0: still water.
    float ripples = 1.0f;
    // waterBranchPass: at one sample a pixel without a debug view the water kernel leaves the reflection paths it
    // splits off to a pass of their own (PathTracer.WaterBranch, one thread a path) instead of tracing them after the
    // paths across: a kernel without a second path inlined, faster (docs/architecture.md §8.37), the same estimator.
    bool waterBranchPass = true;
    // waterRefract: in real time with the traced indirect light (hybridIndirect), the reflection paths' pass and the
    // straight lines under water (waterShadows), the camera's paths end at their first vertex in clear water (behind
    // the camera's water surface, or the first of a camera in water), which PathTracer.WaterRefract shades with the
    // world radiance cache (kFlagWaterRefract, docs/architecture.md §8.37): its next event estimation as the water
    // kernel's, the light beyond it the cache's. In waters that scatter more the kernel keeps them.
    bool waterRefract = true;
};

class ReSTIR;
class RadianceCache;
class TracedIndirect;
class VolumeMarcher;
class WaterRefract;
class CloudMarcher;
class PrimaryRaster;
class Grass;
class HybridDirect;
class FroxelFog;

// All path tracing libraries share these entry points and limits. The caller sets library and debugName.
rhi::RayTracingPipelineDesc TracePipelineDesc();

// Prepare the supported raster pipelines from the pathtracer shader directory without rendering a frame.
// Returns the pipeline count, or zero if any required shader or pipeline failed to load.
u32 PrewarmGraphicsPipelines(rhi::Device& device, const std::filesystem::path& directory);

class PathTracer
{
public:
    PathTracer(rhi::Device& device, const PathTracerSettings& settings);
    ~PathTracer();

    PathTracer(const PathTracer&) = delete;
    PathTracer& operator=(const PathTracer&) = delete;

    // Loads compiled shaders from shaderDir (PathTracer.lib.dxil|spv, Resolve.cs.dxil|spv) and
    // uploads the BSDF tables. Settings that size resources (width/height) are fixed after this.
    bool Initialize(const std::filesystem::path& shaderDir);

    void ResetAccumulation();
    // Starts a sampling sequence and invalidates temporal histories on the next frame. Call on the
    // frame thread between frames. Simulation time and scene contents are not rewound.
    // Unlike ResetAccumulation(), this selects the random seed and real-time jitter sequence.
    void ResetSampling(u32 firstFrameIndex = 0);
    u32 GetNextSamplingFrameIndex() const { return mSamplingFrameIndex; }
    // Where the neural coat trains (TrainNeuralCoat) when a scene's coated materials change; null: on
    // the frame thread alone.
    void SetTaskSystem(TaskSystem* tasks) { mTasks = tasks; }
    // The neural coat of the scene's coated materials: its training loss (0: none), and whether it came
    // from the cache.
    float GetNeuralCoatLoss() const { return mNeuralCoatLoss; }

    // Adds this frame's passes. `output` must allow UnorderedAccess and be RGBA16F/RGBA32F.
    // Restarts accumulation by itself when the camera, scene or an image-affecting setting changed.
    void AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Camera& camera,
                   renderer::Blackboard& blackboard, rdg::TextureRef output);

    u32 GetAccumulatedSamples() const { return mAccumulatedSamples; }
    // True when this frame's trace uses the shader execution reordering pipeline (not with ReSTIR GI,
    // which has a kernel of its own).
    bool UsesShaderExecutionReordering() const
    {
        return mSettings.shaderExecutionReordering && mTracePipelineSer.IsValid() && !mUsedReSTIRGI &&
               !mUsedNeuralKernels && !mUsedWaterKernels;
    }
    bool IsConverged() const { return mSettings.accumulate && mAccumulatedSamples >= mSettings.targetSamples; }
    // Whether the last traced frame's direct / indirect light came from ReSTIR DI / GI.
    bool UsesReSTIRDI() const { return mUsedReSTIRDI; }
    bool UsesReSTIRGI() const { return mUsedReSTIRGI; }
    // Whether the last traced frame used the kernels for coats and subsurface scattering.
    bool UsesNeuralKernels() const { return mUsedNeuralKernels; }
    // Whether the last traced frame ran the water kernels (AIR_PT_WATER: the scene has water materials).
    bool UsesWaterKernels() const { return mUsedWaterKernels; }
    // Whether the last traced frame's first vertices in clear water were PathTracer.WaterRefract's
    // (PathTracerSettings::waterRefract).
    bool UsesWaterRefract() const { return mUsedWaterRefract; }
    // Whether the last traced frame's first vertices took the sun alone (PathTracerSettings::sunAlone: an external GI,
    // nothing emitting).
    bool UsesSunAlone() const { return mUsedSunAlone; }
    // Whether the last traced frame's paths ended in the neural radiance cache, and whether it ran
    // on the matrix units (Shader Model 6.10 linear algebra).
    bool UsesRadianceCache() const { return mUsedNrc; }
    // Whether the last traced frame's volumes were ray marched (not tracked), and with how many light
    // groups besides the sun.
    bool UsesVolumeMarch() const { return mUsedVolumeMarch; }
    bool UsesCloudMarch() const { return mUsedCloudMarch; }
    bool UsesCloudNeuralSegments() const;
    bool UsesMirrorSea() const { return mUsedMirrorSea; }
    // How the last traced frame rendered the scene's fog: "froxels", "tracked", "" (none), or "off: " and why.
    const char* GetFogMode() const { return mFogMode; }
    // Its froxels (zero: none) and the light groups they weighed.
    u32 GetFogFroxels(u32 axis) const;
    u32 GetFogLights() const;
    // Whether the last traced frame's indirect light came from the hybrid's passes (HybridIndirectSettings.h), and
    // why not where they were asked for ("" where they ran or were not asked for).
    bool UsesHybridIndirect() const { return mUsedHybridIndirect; }
    const char* GetHybridIndirectReason() const { return mHybridIndirectReason; }
    // The hybrid GI's rate in its last frame (HybridIndirectSettings::rate as kIndirectRateAuto chose it; 0: none yet).
    u32 GetHybridIndirectRate() const;
    // Whether the hybrid GI's last frame resampled its samples (HybridIndirectSettings::reuse as kIndirectReuseAuto
    // chose).
    bool UsesHybridIndirectReuse() const;
    u32 GetVolumeMarchLights() const;
    // The sun's virtual shadow maps' pages (VirtualShadowStats::active: the last frame used them).
    VirtualShadowStats GetVirtualShadowStats() const;
    bool RadianceCacheUsesLinearAlgebra() const;
    u32 GetRadianceCacheSteps() const;
    const HybridStatus& GetHybridStatus() const { return mHybridStatus; }
    // Why this device cannot run the hybrid frame (pathtracer.hybrid: the first surface rasterized, clustered meshes,
    // terrain and the sea with mesh shaders, its direct light and the traced GI and reflections; docs/architecture.md
    // §8.34, §8.35), "" where it can. The scene and the settings decide the rest frame by frame (GetHybridStatus).
    const char* GetHybridUnsupportedReason() const;
    const PathTracerSettings& GetSettings() const { return mSettings; }
    // Settings other than width/height may change between frames.
    PathTracerSettings& MutableSettings() { return mSettings; }

private:
    // Trains (or finds) the neural coat when the scene's coated materials changed.
    void UpdateNeuralCoat(const renderer::GpuScene& scene);
    // Moves the ripples' clock and the gusts' patches on by the scene's time step (in real time; accumulating, the
    // water holds still).
    void AdvanceRipples(float timeStep, double heading, float speed);

    rhi::Device& mDevice;
    PathTracerSettings mSettings;
    PathTracerSettings mLastSettings;
    std::optional<renderer::Camera> mLastCamera;
    renderer::WorldPosition mLastOrigin; // the render origin mLastCamera is relative to (renderer::FollowOrigin)
    u64 mLastSceneVersion = ~0ull;
    u64 mLastGeometryVersion = ~0ull;
    u64 mLastMotionVersion = ~0ull;
    u64 mLastFluidVersion = ~0ull;

    rhi::PipelineHandle mTracePipeline;
    rhi::PipelineHandle mTracePipelineSer; // PathTracerSer.lib (SM 6.9), when the device reorders
    rhi::PipelineHandle mTracePipelineGi;  // PathTracerGi.lib: records ReSTIR GI's candidates
    // The kernel with the scene's volume (AIR_PT_VOLUME), created the first time a scene has one.
    rhi::RayTracingPipelineDesc mTraceVolumeDesc;
    rhi::PipelineHandle mTracePipelineVolume;
    // The kernel under real-time volumes (AIR_PT_VOLUME_SHADOWS), created the first time they run.
    rhi::RayTracingPipelineDesc mTraceVolumeShadowsDesc;
    rhi::PipelineHandle mTracePipelineVolumeShadows;
    // Create the trace variants for coats and subsurface scattering on first use.
    rhi::RayTracingPipelineDesc mTraceNeuralDesc;
    rhi::RayTracingPipelineDesc mTraceGiNeuralDesc;
    rhi::PipelineHandle mTracePipelineNeural;
    rhi::PipelineHandle mTracePipelineGiNeural;
    // PathTracerNrc.cs (paths end in the cache, linear algebra) and PathTracerNrcPortable.cs (float32),
    // created the first time the cache runs.
    renderer::LazyComputePipeline mTraceNrc;
    renderer::LazyComputePipeline mTraceNrcPortable;
    // The water kernels (AIR_PT_WATER: PathTracerWater.lib, PathTracerGiWater.lib), created the first time a scene
    // has water materials, and the pass that finds the water the camera is in for them (WaterCamera.cs).
    rhi::RayTracingPipelineDesc mTraceWaterDesc;
    rhi::RayTracingPipelineDesc mTraceGiWaterDesc;
    rhi::PipelineHandle mTracePipelineWater;
    rhi::PipelineHandle mTracePipelineGiWater;
    renderer::LazyComputePipeline mGlassLayer;
    renderer::LazyComputePipeline mWaterCamera;
    // PathTracerSettings::waterBranchPass: the water kernels that leave their reflection paths to
    // PathTracer.WaterBranch (AIR_PT_WATER_DEFER: PathTracerWaterDefer.lib, PathTracerGiWaterDefer.lib), and that pass
    // (PathTracerWaterBranch.cs).
    rhi::RayTracingPipelineDesc mTraceWaterDeferDesc;
    rhi::RayTracingPipelineDesc mTraceGiWaterDeferDesc;
    rhi::PipelineHandle mTracePipelineWaterDefer;
    rhi::PipelineHandle mTracePipelineGiWaterDefer;
    renderer::LazyComputePipeline mWaterBranch;
    rhi::PipelineHandle mResolvePipeline;
    // The neural coat: its parameters (ByteAddressBuffer) for the coated materials it was trained on.
    TaskSystem* mTasks = nullptr;
    rhi::BufferHandle mNeuralCoat;
    u64 mNeuralCoatKey = 0;
    float mNeuralCoatLoss = 0.0f;
    static constexpr u32 kNeuralCoatSettleFrames = 30; // unchanged frames before a new network trains
    bool mNeuralCoatPending = true;
    u32 mNeuralCoatStableFrames = 0;
    rhi::TextureHandle mAccumulation;
    rhi::Access mAccumulationAccess = rhi::Access::None;
    rhi::BufferHandle mBsdfLut;
    rhi::BufferHandle mFrameRing; // StructuredBuffer<FrameData>, framesInFlight + 1 elements
    u32 mFrameRingSize = 0;
    std::unique_ptr<ReSTIR> mReSTIR;
    std::unique_ptr<RadianceCache> mRadianceCache;
    std::unique_ptr<TracedIndirect> mTracedIndirect;
    std::unique_ptr<WaterRefract> mWaterRefract;
    std::unique_ptr<VolumeMarcher> mVolumeMarcher;
    std::unique_ptr<CloudMarcher> mCloudMarcher;
    std::unique_ptr<FroxelFog> mFroxelFog;
    const char* mFogMode = "";
    // How far the wind has carried the fog's noise (metres; real-time frames advance it, accumulation holds it).
    double mFogTravelX = 0.0;
    double mFogTravelZ = 0.0;
    std::unique_ptr<PrimaryRaster> mRaster;
    std::unique_ptr<Grass> mGrass;
    std::unique_ptr<HybridDirect> mHybrid;
    HybridStatus mHybridStatus;
    bool mUsedVolumeMarch = false;
    bool mUsedCloudMarch = false;
    bool mUsedMirrorSea = false;
    bool mUsedReSTIRDI = false;
    bool mUsedReSTIRGI = false;
    bool mUsedNeuralKernels = false;
    bool mUsedWaterKernels = false;
    bool mUsedWaterRefract = false;
    bool mUsedSunAlone = false;
    bool mUsedNrc = false;
    bool mUsedHybridIndirect = false;
    const char* mHybridIndirectReason = "";

    u32 mAccumulatedSamples = 0;
    u32 mFrameIndex = 0; // upload ring sequence: never rewound by a sampling reset
    u32 mSamplingFrameIndex = 0;
    // The ripples' clock (seconds, within their period) and how far the wind has blown (metres, within the drift's
    // wrap, kRippleDriftWrap): Ripples.hlsli.
    double mRippleTime = 0.0;
    double mRippleDriftX = 0.0;
    double mRippleDriftZ = 0.0;
    bool mResetPending = true;
};

} // namespace air::pt
