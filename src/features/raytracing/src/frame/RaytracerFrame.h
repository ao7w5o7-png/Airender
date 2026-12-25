#pragma once

#include "air/features/raytracing/Raytracer.h"
#include "air/renderer/CloudMarcher.h"
#include "air/renderer/FroxelFog.h"
#include "air/renderer/Grass.h"
#include "air/renderer/PrimaryRaster.h"
#include "air/renderer/VirtualShadowMaps.h"
#include "air/renderer/VolumeMarcher.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "indirect/TracedIndirect.h"
#include "lighting/HybridDirect.h"

#include <optional>

// One frame of Raytracer::AddPasses, for the files its functions are in: Raytracer.cpp (their order),
// RaytracerPlan.cpp (what the frame does), RaytracerFrameData.cpp (what its shaders are told), RaytracerPasses.cpp
// (the paths' passes, and those every frame has) and HybridPasses.cpp (the rasterized first surface, its direct light,
// the traced GI and reflections).

namespace air::pt
{

// What a frame does, decided once from the settings, the scene and what the device can: what more than one pass must
// agree on. (Which kernel variants run is Raytracer::mUsedWaterKernels and mUsedLayeredKernels, which a frame that
// traces nothing keeps from the last one that did.)
struct FramePlan
{
    u32 spp = 0;  // samples per pixel this frame; 0: the image is complete, and nothing is traced
    u32 view = 0; // gpu::kDebug*

    // Another feature adds the first surface's indirect light: the paths stop at the first surface's BSDF sample, and
    // ReSTIR GI does not run.
    bool externalGi = false;

    // Media.
    bool gridVolumes = false; // the scene has volumes of voxels
    bool march = false;       // they are ray marched over the surfaces (else a kernel of its own tracks them)
    bool fogTracked = false;  // the fog is that kernel's too
    bool fogFroxels = false;  // or lit in froxels, over the guides' view depth
    bool volume = false;      // the kernel has media to track, or would without the march
    bool cloudMarch = false;  // the clouds come from their maps instead of walks through them

    // The first surface and its light.
    bool raster = false;            // the first surface is rasterized
    bool layered = false;           // coats or subsurface scattering
    bool hybrid = false;            // its direct light is HybridDirect's
    bool hybridOwn = false;         // a frame of the hybrid's own: no kernel runs for it, but for water (waterOnly)
    bool hybridIndirect = false;    // its GI and reflections are TracedIndirect's
    bool hybridLightSample = false; // the emissive triangles' light sample is the hybrid's surface pass's
    bool indirectLight = false;     // or the indirect light's (TracedIndirect::AddLightSamplePass)
    bool restirDi = false;
    bool restirGi = false;

    // The lobes' light apart, for a denoiser of the surfaces.
    bool lobeView = false; // a view of one lobe's light
    bool signals = false;
    bool lobesDenoised = false;

    // Water.
    bool waterSplit = false;
    bool waterOnly = false;    // the water kernel runs alone, for the water's pixels
    bool deferWater = false;   // the water kernel leaves its reflection paths to PathTracer.WaterBranch
    bool waterRefract = false; // its vertices in clear water are Water.Refract's
    bool cachedMirror = false; // what the mirror rays meet is shaded with the world radiance cache
    u32 waterMirror = 0;       // gpu::kWaterMirror*
    bool terrainSea = false;
    bool seaResolve = false;  // the sea's one sample is filtered in the resolve
    bool separateSea = false; // the sea is a layer of its own for the reconstruction (slots::kMirrorSea)

    // Thin glass.
    bool panes = false;                // the paths go through panes without a random choice
    rhi::PipelineHandle glassPipeline; // valid: Glass.Layer lays them over the hybrid's frame
};

// What the passes of a frame hand to each other. The targets are invalid where the frame has none.
struct Raytracer::Frame
{
    rdg::RenderGraph& graph;
    const renderer::GpuScene& scene;
    const renderer::Camera& camera;
    renderer::Blackboard& blackboard;
    rdg::TextureRef output;

    // Against the frame before (BeginFrame).
    renderer::Camera previousCamera{};
    bool historyInvalid = false;
    bool cutChanged = false; // clustered meshes streamed: another level of detail

    FramePlan plan{};

    // The shaders' frame, and where it lies in the upload ring.
    gpu::FrameData data{};
    gpu::FrameData* ring = nullptr;
    u32 slot = 0;
    gpu::TraceConstants constants{}; // the frame's and the scene's bindless indices

    // The rasterized first surface.
    PrimaryRaster::Output raster{};
    Grass::Output grass{};
    VirtualShadowMaps::Output sunMaps{}; // the hybrid's
    bool hybridMaps = false;             // they are for every surface, not the grass alone

    rdg::TextureRef accumulation;
    rdg::TextureRef samples; // the trace's target: the accumulation, or the volumes' march's input
    DenoiserGuides guides{};
    rdg::TextureRef emission;
    rdg::TextureRef diffuseSignal;
    rdg::TextureRef specularSignal;
    rdg::BufferRef primaryHits;
    rdg::BufferRef giReservoirs;
    bool airShadows = false;
    rdg::TextureRef airLight; // the air's light the samples took where the air is lit

    // What PathTracer.Trace runs, created where that pass is added: many frames have a kernel and trace nothing by it.
    renderer::LazyRayTracingPipeline* kernel = nullptr;
    renderer::LazyRayTracingPipeline* plainKernel = nullptr; // before a water kernel: for the pixels that see no water
    rdg::BufferRef waterCamera;                              // the water the camera is in (Water.Camera)
    rdg::BufferRef waterBranches; // the reflection paths the water kernel leaves (WaterShared.h)

    VolumeMarcher* marcher = nullptr; // whose shadow maps the light reads
    CloudMarcher* clouds = nullptr;
    HybridDirect::Frame hybrid{};
    TracedIndirect::Frame indirect{};

    // What Frame.Resolve reads and writes besides the accumulation and the output.
    struct Resolve
    {
        // The frame before the volumes and the fog, for a denoiser of the whole frame
        // (slots::kColorBeforeTransparency).
        rdg::TextureRef samples;
        rdg::TextureRef before;
        // The fog's froxels, and the transmittance it writes them into (scaled: the march's).
        FroxelFog::Output fog{};
        rdg::TextureRef fogTransmittance;
        bool scalesTransmittance = false;
        rdg::TextureRef depth; // feeds the fog and the mirror's footprint
        // For a denoiser that takes them (slots::kSpecularHitDistance): the specular rays' lengths, copied from the
        // specular signal.
        rdg::TextureRef hitSignal;
        rdg::TextureRef specularHitDistance;
        rdg::TextureRef seaGuide;
        rdg::TextureRef seaNormal;
        rdg::TextureRef mirrorSea;
    } resolve{};
};

// The frame's and the scene's bindless indices, for the passes whose constants name them alike.
template <typename Constants> void SetScene(Constants& to, const gpu::TraceConstants& from)
{
    to.frameData = from.frameData;
    to.frameSlot = from.frameSlot;
    to.tlas = from.tlas;
    to.instances = from.instances;
    to.materials = from.materials;
    to.lights = from.lights;
    to.instanceLights = from.instanceLights;
    to.lightTree = from.lightTree;
    to.bsdfLut = from.bsdfLut;
    to.skyTable = from.skyTable;
}

// A texture the frame's compute passes write and read.
inline rdg::TextureRef CreateTarget(rdg::RenderGraph& graph, rhi::Format format, u32 width, u32 height,
                                    const char* name)
{
    return graph.CreateTexture({.format = format,
                                .width = width,
                                .height = height,
                                .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                .debugName = name});
}

gpu::CameraData ToGpu(const renderer::Camera& camera, float aspect);

// Whether a debug view shows a value rather than light: it is neither exposed nor filtered.
bool IsDisplayDebugView(u32 view);

} // namespace air::pt
