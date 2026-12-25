#pragma once

// Draws the frame with hardware ray tracing: in real time as a hybrid (direct light and the sun's shadows from the
// rasterized first surface, GI and reflections traced), or path traced, one frame at a time or accumulated (the
// reference). What a frame does is decided in src/frame/RaytracerPlan.cpp (docs/architecture.md §8).
//
// Its render graph passes are named after what they do:
//   Hybrid.*, Indirect.*      the first surface's direct light; the traced GI and reflections
//   PathTracer.*              the paths' kernels: N samples per pixel into Frame.Samples or the accumulation, with the
//                             first hit's guides for denoisers
//   ReSTIRDI.*, ReSTIRGI.*    with restirDi / restirGi: the first surface's light by reservoirs (src/lighting/ReSTIR.h)
//   Water.*, Coast.Composite  the light on water and through it, the coast's foam and spray
//   Glass.Layer               the panes in front of the surfaces
//   Fog.*, VolumeMarch.*      the air, the fog and the volumes in front of them
//   Frame.Resolve             the average times the exposure (or a debug view) into the frame's output
// The paths' estimator (air/renderer/shader/Integrator.hlsli: NEE + MIS over emissive triangles, energy-conserving
// GGX) is shared with the CPU ReferenceRenderer. The output is scene-linear and exposed
// (radiance * ExposureScale(EV100)); the `tonemap` feature turns it into a display image.

#include "air/features/raytracing/HybridIndirectSettings.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/AtmosphereSettings.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/GrassSettings.h"
#include "air/renderer/RasterSettings.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/VirtualShadows.h"
#include "air/rhi/RHIDevice.h"

#include <filesystem>
#include <memory>
#include <optional>

namespace air::renderer
{
struct CoastalState;
}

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
    u32 di = kReSTIRRealTime;    // direct light (shaders/lighting/ReSTIRDI.hlsli) instead of one NEE sample
    u32 gi = kReSTIRRealTime;    // indirect light, all paths of two or more bounces (shaders/lighting/ReSTIRGI.hlsli)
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

// Clear coats (docs/architecture.md §8.17): how coated materials evaluate the light their coat lets in
// and out again.
inline constexpr u32 kCoatModelRandomWalk = 1;  // the reference: a random walk per evaluation (noisy)
inline constexpr u32 kCoatModelApproximate = 2; // one bounce through a smooth coat, analytic

// Which water surfaces the camera sees from the air show their mirror image and what lies under them without a random
// choice, in real time (raytracing.waterMirror, docs/architecture.md §8.37).
inline constexpr u32 kWaterMirrorOff = 0;
// Every water in every frame. Without the traced indirect light (hybridIndirect), whose cache knows better, the open
// sky lights what the image shows, under a roof too.
inline constexpr u32 kWaterMirrorAll = 1;
// Under a denoiser of the surfaces' light by lobe (NRD), which leaves their pixels alone: every water but the sea
// over a terrain, whose own resolve filters it (ResolveSea), and without the traced indirect light the sea alone.
inline constexpr u32 kWaterMirrorDenoised = 2;

// The hybrid frame (docs/architecture.md §8.34), in real time over the rasterized first surface. Its direct light: the
// sun's light at the first surface computed over the rasterized surfaces with the kernel's BSDF over the sun's whole
// disc (no noise), times the sun's visibility, which rays across the disc measure and filters denoise as visibility;
// the emissive triangles' from ReSTIR DI as before.
struct HybridSettings
{
    bool preset = false;      // raytracing.hybrid: raster and every part of the hybrid frame on (an OR, not a change)
    bool direct = false;      // raytracing.hybridDirect: the hybrid's direct light
    u32 sunRays = 1;          // rays across the sun's disc per pixel and frame
    u32 rate = 1;             // 1: every pixel traces every frame; 2: one pixel of each 2 x 2, in turn
    u32 history = 32;         // frames the visibility's history spans at most
    float filter = 1.0f;      // the visibility filter's radius as a share of the penumbra's width; 0: none
    bool grassShadows = true; // the grass blades' contact shadows, marched through the frame (they are in no TLAS)
    // Under raytracing.airShadows in a frame of the hybrid's own: the air's two rays are traced by one pixel of each
    // cell of airCell x airCell pixels a frame, in turn (1, 2 or 4), and kept over frames per cell. 4: terrain_forest's
    // rays took 0.15 ms at 1280 x 720 (0.32 ms at 2, their history converging four times sooner).
    u32 airCell = 4;
    bool operator==(const HybridSettings&) const = default;
};

// What the last frame made of the hybrid's direct light (Raytracer::GetHybridStatus).
struct HybridStatus
{
    bool direct = false;   // the first surface's sun light was the hybrid's
    bool ownFrame = false; // the kernel did not run for the first surface (the hybrid's passes wrote what it writes)
    // Its surface pass drew the emissive triangles' light sample (a frame of its own where neither ReSTIR DI nor
    // Indirect.Light draws it).
    bool lightSample = false;
    // Why the direct light asked for is not the hybrid's (a literal; empty: it is, or it was not asked for).
    const char* fallback = "";
    u32 historyResets = 0; // times the visibility's history started again
};

struct RaytracerSettings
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
    // Set by the feature (not a parameter): a denoiser takes that light by lobe and shows it (the signals can be there
    // for the specular rays' lengths alone, and a denoiser of the whole frame, slots::kColorBeforeTransparency, takes a
    // surface denoiser's place).
    bool lobeDenoiser = false;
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
    float regularizeShare = 0.25f; // 0.5 lost 6% of a calm water's light, 0.25 none measurable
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
    // Another feature draws the scene's particles (slots::kParticleStates) over the frame: the hybrid's shadow maps
    // serve them, and a complete image that gave no view depth for them starts again.
    bool particles = false;
    u32 auxResolution = 128;
    float auxSunExtent = 48.0f; // metres around the camera the view from the sun covers (half its side)
    bool nextEventEstimation = true;
    // The air's light in front of a camera ray's surface counted where the air is lit (kFlagAirShadows,
    // docs/architecture.md §8.9): two rays a pixel from a point along the ray, to the sun and to the sky. Off: the
    // physical sky's tables as they are, as if nothing in the scene shaded the air (a sealed room glows).
    bool airShadows = true;
    // Real time with an external GI (the hybrid's, probegi's) in a scene where nothing emits: the first surface's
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
    u32 coatModel = kCoatModelApproximate;
    // Subsurface scattering (docs/architecture.md §8.20): how the light beneath a subsurface material
    // finds where it leaves (Subsurface.hlsli kSubsurface*: 1 the random walk, 2 Burley's
    // profile). The walk is exact for any shape and cost about as much as the profile.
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
    // and 1.4 ms off a view from 250 m above it, whose frames under DLSS flickered within 6% as much. waterBody
    // (metres, real time; 0: off; accumulating: off): where the camera's ray meets water farther than this, the light
    // the water sends back up is the body's term instead of the paths through it, the sea's biased term (coast's sea
    // beyond 25 m 0.5 - 1.3% darker by rows, for 0.82 ms less; docs/architecture.md §8.37).
    float waterRoulette = 1.0f;
    float waterBody = 25.0f;
    // waterMirror (kWaterMirror*): in real time the camera's water surface seen from the air is one mirror ray about
    // the waves' normal and one refracted ray to what lies under it, each with its share, the water's own light
    // between them in closed form and the foam diffuse: no random choice, so nothing for a denoiser to do.
    u32 waterMirror = kWaterMirrorDenoised;
    // seaLobe: the share of the sea's slope variance under a pixel's footprint (the waves it averages away) that its
    // GGX lobe takes as alpha^2 (docs/architecture.md §8.36): GGX's tails see steeper facets at grazing views than the
    // waves' Gaussian slopes do, so that the whole variance darkens the far sea, and a small share narrows the sun's
    // glitter, which flickers under DLSS. 0.42 of it, without the facet weight (real time leaves it out): every band
    // within 4% of the reference, the open sea's flickering pixels 1.62 times the whole variance's.
    float seaLobe = 0.42f;
    // seaField: in the hybrid's own frames the rays find the sea in its waves' fields (OceanField.hlsli) and the scene
    // leaves its triangles out of the TLAS (slots::kSeaRays); false, and in every other frame: they meet the triangles.
    bool seaField = true;
    // ripples: a scale of every material's ripples (renderer::Material::ripples, Ripples.hlsli); 0: still water.
    float ripples = 1.0f;
    // waterBranchPass: at one sample a pixel without a debug view the water kernel leaves the reflection paths it
    // splits off to a pass of their own (PathTracer.WaterBranch, one thread a path) instead of tracing them after the
    // paths across: a kernel without a second path inlined, faster (docs/architecture.md §8.37), the same estimator.
    bool waterBranchPass = true;
    // waterRefract: in real time with the traced indirect light (hybridIndirect), the reflection paths' pass and the
    // straight lines under water (waterShadows), the camera's paths end at their first vertex in clear water (behind
    // the camera's water surface, or the first of a camera in water), which Water.Refract shades with the
    // world radiance cache (kFlagWaterRefract, docs/architecture.md §8.37): its next event estimation as the water
    // kernel's, the light beyond it the cache's. In waters that scatter more the kernel keeps them.
    bool waterRefract = true;
};

class ReSTIR;
class TracedIndirect;
class VolumeMarcher;
class WaterRefract;
class MirrorFilter;
class CloudMarcher;
class PrimaryRaster;
class Grass;
class VirtualShadowMaps;
class GrassIndirect;
class HybridDirect;
struct HybridIndirect;
class FroxelFog;

// All path tracing libraries share these entry points and limits. The caller sets library and debugName.
rhi::RayTracingPipelineDesc TracePipelineDesc();

// Prepare the supported raster pipelines from the raytracing shader directory without rendering a frame.
// Returns the pipeline count, or zero if any required shader or pipeline failed to load.
u32 PrewarmGraphicsPipelines(rhi::Device& device, const std::filesystem::path& directory);

class Raytracer
{
public:
    Raytracer(rhi::Device& device, const RaytracerSettings& settings);
    ~Raytracer();

    Raytracer(const Raytracer&) = delete;
    Raytracer& operator=(const Raytracer&) = delete;

    // Loads compiled shaders from shaderDir (PathTracer.lib.dxil|spv, Resolve.cs.dxil|spv) and
    // uploads the BSDF tables. Settings that size resources (width/height) are fixed after this.
    bool Initialize(const std::filesystem::path& shaderDir);

    void ResetAccumulation();
    // Starts a sampling sequence and invalidates temporal histories on the next frame. Call on the
    // frame thread between frames. Simulation time and scene contents are not rewound.
    // Unlike ResetAccumulation(), this selects the random seed and real-time jitter sequence.
    void ResetSampling(u32 firstFrameIndex = 0);
    u32 GetNextSamplingFrameIndex() const { return mSamplingFrameIndex; }

    // Adds this frame's passes. `output` must allow UnorderedAccess and be RGBA16F/RGBA32F.
    // Restarts accumulation by itself when the camera, scene or an image-affecting setting changed.
    void AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Camera& camera,
                   renderer::Blackboard& blackboard, rdg::TextureRef output);

    u32 GetAccumulatedSamples() const { return mAccumulatedSamples; }
    // Whether the last traced frame ran the shader execution reordering pipeline (not with ReSTIR GI, volumes, coats,
    // water or particles that shade the sun, which have kernels of their own).
    bool UsesShaderExecutionReordering() const { return mUsedReordering; }
    bool IsConverged() const { return mSettings.accumulate && mAccumulatedSamples >= mSettings.targetSamples; }
    // Whether the last traced frame's direct / indirect light came from ReSTIR DI / GI.
    bool UsesReSTIRDI() const { return mUsedReSTIRDI; }
    bool UsesReSTIRGI() const { return mUsedReSTIRGI; }
    // Whether the last traced frame used the kernels for coats and subsurface scattering.
    bool UsesLayeredKernels() const { return mUsedLayeredKernels; }
    // Whether the last traced frame ran the water kernels (AIR_PT_WATER: the scene has water materials).
    bool UsesWaterKernels() const { return mUsedWaterKernels; }
    // Whether the last traced frame's first vertices in clear water were Water.Refract's
    // (RaytracerSettings::waterRefract).
    bool UsesWaterRefract() const { return mUsedWaterRefract; }
    // Whether the last frame showed water without a random choice (RaytracerSettings::waterMirror).
    bool UsesWaterMirror() const { return mUsedWaterMirror; }
    // The last frame's rays found the sea in its waves' fields (RaytracerSettings::seaField); could have, had the scene
    // left its triangles out of the TLAS: a frame of the hybrid's own, whose water kernel looks for them
    // (AIR_SEA_RAYS).
    bool UsesSeaField() const { return mUsedSeaField; }
    bool CouldUseSeaField() const { return mSeaFieldFits; }
    // Whether the last traced frame's first vertices took the sun alone (RaytracerSettings::sunAlone: an external GI,
    // nothing emitting).
    bool UsesSunAlone() const { return mUsedSunAlone; }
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
    // The frames' worth of samples it could take from the frame before (HybridIndirectSettings::reuseHistory as
    // kIndirectReuseHistoryAuto chose; 0: no reuse).
    u32 GetHybridIndirectReuseHistory() const;
    u32 GetVolumeMarchLights() const;
    // The sun's virtual shadow maps' pages (VirtualShadowStats::active: the last frame used them).
    VirtualShadowStats GetVirtualShadowStats() const;
    const HybridStatus& GetHybridStatus() const { return mHybridStatus; }
    // Why this device cannot run the hybrid frame (raytracing.hybrid: the first surface rasterized, clustered meshes,
    // terrain and the sea with mesh shaders, its direct light and the traced GI and reflections; docs/architecture.md
    // §8.34, §8.35), "" where it can. The scene and the settings decide the rest frame by frame (GetHybridStatus).
    const char* GetHybridUnsupportedReason() const;
    const RaytracerSettings& GetSettings() const { return mSettings; }
    // Settings other than width/height may change between frames.
    RaytracerSettings& MutableSettings() { return mSettings; }

private:
    // One frame of AddPasses: what its functions hand to each other (src/frame/RaytracerFrame.h).
    struct Frame;

    // AddPasses' and AddLightPasses' steps; their order is in Raytracer.cpp.
    void BeginFrame(Frame& frame);
    void AddLightPasses(Frame& frame);
    // What the frame does (RaytracerPlan.cpp).
    void PlanFrame(Frame& frame);
    void PlanMedia(Frame& frame);
    void PlanLight(Frame& frame);
    void PlanWater(Frame& frame);
    void PlanGlass(Frame& frame);
    // Whether a setting of kReSTIROff, kReSTIRRealTime or kReSTIRAlways is on this frame.
    bool IsOn(u32 mode) const;
    // A DXR state object can take many seconds to build: a frame chooses its kernel by whether its library is there,
    // and creates the one it runs. The Null backend records the same dispatches without reading the libraries.
    bool HasKernel(const rhi::RayTracingPipelineDesc& desc) const;
    rhi::PipelineHandle GetKernel(rhi::PipelineHandle& pipeline, const rhi::RayTracingPipelineDesc& desc);

    // What its shaders are told (RaytracerFrameData.cpp).
    void FillFrameData(Frame& frame);
    void FillSky(Frame& frame);
    void FillClouds(Frame& frame, const renderer::CoastalState& coast);
    void FillFog(Frame& frame);
    void FillJitter(Frame& frame);
    void FillFlags(Frame& frame);
    void FillRipples(Frame& frame, const renderer::CoastalState& coast);
    void UploadFrameData(Frame& frame);

    // Its passes: the paths', and those every frame has (RaytracerPasses.cpp),
    void CreateTargets(Frame& frame);
    void CreateGuides(Frame& frame);
    void CreateSignals(Frame& frame);
    rhi::PipelineHandle PathKernel(const Frame& frame);
    void ChooseKernel(Frame& frame);
    void AddWaterCameraPass(Frame& frame);
    void ChooseSamples(Frame& frame);
    void AddTracePass(Frame& frame);
    void AddWaterBranchPass(Frame& frame);
    void AddAuxView(Frame& frame);
    void AddVolumeMarch(Frame& frame);
    void AddReSTIR(Frame& frame);
    void AddFog(Frame& frame);
    void PublishFog(Frame& frame);
    void PublishClouds(Frame& frame);
    void AddResolvePass(Frame& frame);
    // and the hybrid's (HybridPasses.cpp).
    void AddRasterPasses(Frame& frame);
    void AddHybridDirect(Frame& frame);
    void FillIndirect(Frame& frame, rdg::TextureRef surfaceLight, bool parts);
    HybridIndirect AddIndirect(Frame& frame, rdg::TextureRef surfaceLight, bool parts);
    void AddHybridOwnLight(Frame& frame);
    void AddGlassLayer(Frame& frame);

    // Moves the ripples' clock and the gusts' patches on by the scene's time step (in real time; accumulating, the
    // water holds still).
    void AdvanceRipples(float timeStep, double heading, float speed);

    rhi::Device& mDevice;
    RaytracerSettings mSettings;
    RaytracerSettings mLastSettings;
    std::optional<renderer::Camera> mLastCamera;
    renderer::WorldPosition mLastOrigin; // the render origin mLastCamera is relative to (renderer::FollowOrigin)
    u64 mLastSceneVersion = ~0ull;
    u64 mLastGeometryVersion = ~0ull;
    u64 mLastMotionVersion = ~0ull;
    u64 mLastGasVersion = ~0ull;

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
    rhi::RayTracingPipelineDesc mTraceLayeredDesc;
    rhi::RayTracingPipelineDesc mTraceGiLayeredDesc;
    rhi::PipelineHandle mTracePipelineLayered;
    rhi::PipelineHandle mTracePipelineGiLayered;
    // The kernel under the shadows of the scene's particles (AIR_PT_PARTICLE_SHADE), created the first time there are
    // any in a frame it traces.
    rhi::RayTracingPipelineDesc mTraceParticlesDesc;
    rhi::PipelineHandle mTracePipelineParticles;
    // The water kernels (AIR_PT_WATER: PathTracerWater.lib, PathTracerGiWater.lib), created the first time a scene
    // has water materials, and the pass that finds the water the camera is in for them (WaterCamera.cs).
    rhi::RayTracingPipelineDesc mTraceWaterDesc;
    rhi::RayTracingPipelineDesc mTraceGiWaterDesc;
    rhi::PipelineHandle mTracePipelineWater;
    rhi::PipelineHandle mTracePipelineGiWater;
    renderer::LazyComputePipeline mGlassLayer;
    renderer::LazyComputePipeline mWaterCamera;
    // RaytracerSettings::waterBranchPass: the water kernels that leave their reflection paths to
    // PathTracer.WaterBranch (AIR_PT_WATER_DEFER: PathTracerWaterDefer.lib, PathTracerGiWaterDefer.lib), and that pass
    // (PathTracerWaterBranch.cs).
    rhi::RayTracingPipelineDesc mTraceWaterDeferDesc;
    rhi::RayTracingPipelineDesc mTraceGiWaterDeferDesc;
    rhi::PipelineHandle mTracePipelineWaterDefer;
    rhi::PipelineHandle mTracePipelineGiWaterDefer;
    renderer::LazyComputePipeline mWaterBranch;
    rhi::PipelineHandle mResolvePipeline;
    rhi::TextureHandle mAccumulation;
    rhi::Access mAccumulationAccess = rhi::Access::None;
    rhi::BufferHandle mBsdfLut;
    rhi::BufferHandle mFrameRing; // StructuredBuffer<FrameData>, framesInFlight + 1 elements
    u32 mFrameRingSize = 0;
    std::unique_ptr<ReSTIR> mReSTIR;
    std::unique_ptr<TracedIndirect> mTracedIndirect;
    std::unique_ptr<WaterRefract> mWaterRefract;
    std::unique_ptr<GrassIndirect> mGrassIndirect;
    std::unique_ptr<MirrorFilter> mMirrorFilter;
    std::unique_ptr<VolumeMarcher> mVolumeMarcher;
    std::unique_ptr<CloudMarcher> mCloudMarcher;
    std::unique_ptr<FroxelFog> mFroxelFog;
    const char* mFogMode = "";
    // How far the wind has carried the fog's noise (metres; real-time frames advance it, accumulation holds it).
    double mFogTravelX = 0.0;
    double mFogTravelZ = 0.0;
    std::unique_ptr<PrimaryRaster> mRaster;
    std::unique_ptr<Grass> mGrass;
    // The hybrid frame's sun shadows: of every first surface, or (its other surfaces' traced) of the raster grass.
    std::unique_ptr<VirtualShadowMaps> mSunShadows;
    std::unique_ptr<HybridDirect> mHybrid;
    HybridStatus mHybridStatus;
    bool mUsedVolumeMarch = false;
    bool mUsedCloudMarch = false;
    bool mUsedMirrorSea = false;
    bool mUsedReSTIRDI = false;
    bool mUsedReSTIRGI = false;
    bool mUsedLayeredKernels = false;
    bool mUsedReordering = false;
    bool mUsedWaterKernels = false;
    bool mUsedWaterRefract = false;
    bool mUsedWaterMirror = false;
    bool mUsedSeaField = false;
    bool mSeaFieldFits = false;
    bool mUsedSunAlone = false;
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
    bool mParticlesServed = false; // the accumulated image has given what draws the particles its view depth
};

} // namespace air::pt
