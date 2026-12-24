#pragma once

// The hybrid frame's direct light (pathtracer.hybridDirect, docs/architecture.md §8.34): the first surface's light from
// the sun computed over the rasterized surfaces, not by the trace kernel's next event estimation. The sun's light is
// analytic over its disc (no noise) and multiplied by its visibility, which rays across the disc measure and filters
// denoise as visibility (the textures and normal detail of the light stay sharp). Each frame:
//   PathTracer.HybridSurfaces        Compute: every pixel's surface from the visibility buffer, rebuilt with the
//                                    kernel's functions: the sun's light were nothing in its way, where its shadow rays
//                                    start, the filters' guides; in a frame of the hybrid's own also what the kernel's
//                                    first vertex writes (guides, primary hits, signals) and the frame's samples
//   VirtualShadow.Light              Compute: with Frame::sunMaps, how much of the sun's disc every pixel sees by the
//                                    sun's virtual shadow maps, soft over its penumbra
//   PathTracer.HybridSunRays         Compute: rays across the sun's disc (every pixel, or one of each 2 x 2 in turn),
//                                    none where the maps know
//   PathTracer.HybridShadowTemporal  Compute: the visibility accumulated along the surfaces' motion
//   PathTracer.HybridShadowFilter    Compute x 2: filtered over the surface as far as the penumbra reaches
//   PathTracer.HybridAirRays         Compute: in a frame of the hybrid's own under pathtracer.airShadows, where the air
//                                    in front of the surfaces is lit: from a point along one pixel's camera ray of each
//                                    cell (Frame::airCell pixels on a side, in turn), a ray to the sun and one to the
//                                    sky
//   PathTracer.HybridAirTemporal     Compute: those rays over frames, per cell, along the surfaces' motion
//   PathTracer.HybridDirectLight     Compute: the sun's light times its visibility into the frame's samples; in a frame
//                                    of the hybrid's own also the first surface's direct light whole, as a texture, and
//                                    the air's light where it is lit
//   PathTracer.HybridCompose         Compute: in a frame of the hybrid's own, the indirect light's parts, last
// The first four run before PathTracer.Trace (on the compute queue, beside it). Over the kernel's samples the sun's
// light goes in after the trace, before ReSTIR's passes, the volumes' march and the resolve. A frame of the hybrid's
// own takes its direct light whole first (after ReSTIR DI's triangles), then the indirect light's passes, which read
// it (the reflections take their hits' light from it), then their parts.

#include "air/features/pathtracer/PathTracer.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/ShaderLoader.h"

#include "Grass.h"
#include "PathTracerShared.h"
#include "VirtualShadowMaps.h"
#include "VolumeMarcher.h"

#include <array>
#include <filesystem>

namespace air::pt
{

class CloudMarcher;

// The indirect light's parts a frame of the hybrid's own composes: render-size textures, rgb the light the first
// surface reflects towards the camera through its diffuse base / its specular lobes (exposed: times
// FrameData::exposure, as the direct light's texture and the signals are, half floats' range around what is shown;
// through the air and the cloud layer in front, as ReSTIR's passes add theirs), a the length of the lobe's ray (0:
// none, the signal keeps its own). The ray-traced GI and reflections fill them in mode B (docs/architecture.md §8.35);
// invalid: none.
struct HybridIndirect
{
    rdg::TextureRef diffuse;
    rdg::TextureRef specular;
};

class HybridDirect
{
public:
    explicit HybridDirect(rhi::Device& device);
    ~HybridDirect();

    HybridDirect(const HybridDirect&) = delete;
    HybridDirect& operator=(const HybridDirect&) = delete;

    // Loads HybridGrassSky.cs, HybridSurfaces*.cs, VirtualShadowLight.cs, HybridSunRays.cs, HybridShadowTemporal.cs,
    // HybridShadowFilter.cs, HybridAirRays.cs, HybridAirTemporal.cs and HybridCompose.cs.
    void Initialize(const std::filesystem::path& shaderDir);
    bool IsAvailable() const;

    struct Frame
    {
        u32 width = 0;
        u32 height = 0;
        bool ownFrame = false;      // the kernel does not run: the surface pass writes what its first vertex does
        bool lightSample = false;   // with ownFrame and without ReSTIR DI: a light sample for the emissive triangles
        bool march = false;         // with ownFrame under real-time volumes: the samples carry the hit distance
        bool layered = false;       // the surfaces need coats or subsurface scattering
        bool volumeShadows = false; // the sun reaches the surfaces through the real-time volumes' shadow maps
        bool historyValid = false;  // last frame's visibility may be reused (not after a reset)
        bool cameraStill = false;   // the camera stands where it stood last frame, and no cut of the scene changed
        u32 rays = 1;               // per pixel
        u32 rate = 1;               // 1: every pixel every frame, 2: one of each 2 x 2 in turn
        u32 maxHistory = 32;        // frames the visibility's history spans
        float filter = 1.0f;        // the spatial filter's radius as a share of the penumbra; 0: none
        float sunTanRadius = 0.0f;  // tan of the sun disc's angular radius
        float pixelScale = 0.0f;    // pixels per metre at 1 m of view depth
        bool grassShadows = true;   // under grass: the blades' contact shadows
        // The sun's virtual shadow maps for every first surface; invalid: rays find what it sees.
        VirtualShadowMaps::Output sunMaps;
        bool grassCache = false; // with ownFrame and Grass::Output::light: Grass.Indirect lights the grass
        bool showDirect = false; // debug view kDebugHybridDirect: the direct light's texture replaces the samples
        // With ownFrame: the air's light in front of the surfaces where the air is lit (kFlagAirShadows), measured by
        // the hybrid's passes over cells of airCell pixels on a side (1, 2 or 4), kept over airFrames frames while the
        // camera stands still and airMovingFrames while it moves; false: the tables' light whole, as the surfaces take.
        bool air = false;
        u32 airCell = 4;
        u32 airFrames = 64;
        u32 airMovingFrames = 8;
        // The water kernels' camera medium (PathTracer.WaterCamera): their pixels' sun is theirs. Invalid: they do not
        // run, and a water surface's sun is the frame's.
        rdg::BufferRef waterCamera;
    };

    // What a frame of the hybrid's own writes besides the samples (invalid: not wanted).
    struct OwnTargets
    {
        rdg::TextureRef frame; // the frame's samples (the accumulation, or the march's input)
        DenoiserGuides guides;
        rdg::TextureRef emission;
        rdg::BufferRef primaryHits;
        rdg::TextureRef diffuseSignal;
        rdg::TextureRef specularSignal;
    };

    // Adds the surface pass, the rays and the visibility's filters. `scene` carries the frame's and the scene's
    // bindless indices (as PathTracer.Trace's); `grass` the blades' maps (the visibility buffer's blades are made
    // again from them); `clouds` and `volumes` the maps the sun's light reads (null: none).
    void AddPasses(rdg::RenderGraph& graph, const gpu::TraceConstants& scene, rdg::TextureRef visibility,
                   const Grass::Output& grass, const Frame& frame, const OwnTargets& own, const CloudMarcher* clouds,
                   const VolumeMarcher* volumes);
    // Adds the sun's light times its visibility into `samples`: after the trace when the kernel runs; in a frame of the
    // hybrid's own after ReSTIR DI, returning the first surface's direct light (RGBA16F, render size: rgb the samples'
    // mean, nits) for the indirect light's passes. Invalid when the kernel runs. With Frame::air it adds the air's
    // light where the air is lit too, into both, and (`airLight` given) writes it there alone (RGBA16F, render size,
    // rgb exposed: what the reflections' hits take out of the direct light again).
    rdg::TextureRef AddDirectLightPass(rdg::RenderGraph& graph, const gpu::TraceConstants& scene,
                                       rdg::TextureRef samples, const Frame& frame,
                                       rdg::TextureRef airLight = rdg::TextureRef{});
    // In a frame of the hybrid's own, adds the indirect light's parts into `samples`, and their lobes into the
    // denoiser's signals (valid: wanted); with Frame::showDirect, `direct` (AddDirectLightPass's) replaces the samples
    // instead. Nothing without either.
    void AddComposePass(rdg::RenderGraph& graph, const gpu::TraceConstants& scene, rdg::TextureRef samples,
                        rdg::TextureRef direct, const HybridIndirect& indirect, rdg::TextureRef diffuseSignal,
                        rdg::TextureRef specularSignal, const Frame& frame);

    // The open sky's light on the raster grass (gpu::GrassSkyLight), from AddPasses; invalid without Frame::grassCache
    // or grass.
    rdg::BufferRef GetGrassSky() const { return mGrassSky; }

    // A frame without the hybrid's direct light: its history is let go, and the next one starts it again.
    void Invalidate() { ReleaseHistory(); }
    u32 GetHistoryResets() const { return mHistoryResets; }

private:
    void AllocateHistory(u32 width, u32 height);
    void ReleaseHistory();
    void ReleaseAirHistory();
    // The air's passes (Frame::air), after the surfaces: their history at [mCurrent] (the cells' history) is this
    // frame's.
    void AddAirPasses(rdg::RenderGraph& graph, const gpu::TraceConstants& scene, rdg::TextureRef depth,
                      rdg::TextureRef sunLight, rdg::TextureRef motion, const Frame& frame, bool history,
                      const CloudMarcher* clouds);

    rhi::Device& mDevice;
    renderer::LazyComputePipeline mGrassSkyPipeline;
    renderer::LazyComputePipeline mSurfacePipeline;
    renderer::LazyComputePipeline mSurfaceLayeredPipeline;
    renderer::LazyComputePipeline mSurfaceVolumePipeline;
    renderer::LazyComputePipeline mMapPipeline;
    renderer::LazyComputePipeline mRayPipeline;
    renderer::LazyComputePipeline mTemporalPipeline;
    renderer::LazyComputePipeline mFilterPipeline;
    renderer::LazyComputePipeline mAirRayPipeline;
    renderer::LazyComputePipeline mAirTemporalPipeline;
    renderer::LazyComputePipeline mComposePipeline;

    // Kept from frame to frame, two of each: this frame writes [mCurrent], last frame's is [mCurrent ^ 1].
    struct HistoryTextures
    {
        rhi::TextureHandle depth;   // R32F view depth
        rhi::TextureHandle normal;  // RG16F octahedral geometric normal
        rhi::TextureHandle history; // RGBA16F visibility, its second moment, blocker distance, frames
        rhi::TextureHandle sunMean; // R16F the mean sun light of the history's rays (luminance, exposed)
        rhi::Access depthAccess = rhi::Access::None;
        rhi::Access normalAccess = rhi::Access::None;
        rhi::Access historyAccess = rhi::Access::None;
        rhi::Access sunMeanAccess = rhi::Access::None;
    };
    std::array<HistoryTextures, 2> mHistory;
    u32 mWidth = 0;
    u32 mHeight = 0;
    u32 mCurrent = 0;
    bool mHistoryValid = false; // [mCurrent ^ 1] holds last frame's
    u32 mHistoryResets = 0;
    u32 mStillFrames = 0; // frames the camera has stood still with a history (HybridTemporalConstants::stillFrames)
    // The air's cells' histories (RGBA32F, HybridAirTemporal), two as the others, for cells of mAirCell pixels; valid
    // while every frame since the last reset had Frame::air.
    std::array<rhi::TextureHandle, 2> mAirHistory;
    std::array<rhi::Access, 2> mAirHistoryAccess{rhi::Access::None, rhi::Access::None};
    u32 mAirCell = 0;
    bool mAirValid = false;

    // This frame's, from AddPasses.
    rdg::TextureRef mSunLight;
    rdg::TextureRef mRays;
    rdg::TextureRef mVisibility;
    rdg::TextureRef mDepth;
    rdg::BufferRef mGrassSky;
    rdg::TextureRef mAirCells; // HybridAirTemporal's history (Frame::air)
};

} // namespace air::pt
