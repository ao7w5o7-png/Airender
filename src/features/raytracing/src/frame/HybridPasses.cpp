#include "RaytracerFrame.h"
#include "indirect/GlassLayerShared.h"
#include "indirect/GrassIndirect.h"
#include "indirect/MirrorFilter.h"
#include "indirect/TracedIndirect.h"
#include "water/WaterRefract.h"

#include <algorithm>
#include <cmath>

namespace air::pt
{

using rhi::Access;

// The rasterized first surface with its grass, and the sun's virtual shadow maps for both.
void Raytracer::AddRasterPasses(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    rdg::RenderGraph& graph = frame.graph;
    const renderer::GpuScene& scene = frame.scene;
    renderer::Blackboard& blackboard = frame.blackboard;
    PrimaryRaster::Output& rasterOutput = frame.raster;
    Grass::Output& grassOutput = frame.grass;
    VirtualShadowMaps::Output& sunMaps = frame.sunMaps;
    const bool sunShines = hlsl::dot(frame.data.sky.sunRadiance, hlsl::float3(1.0f)) > 0.0f;
    frame.hybridMaps = plan.hybrid && plan.raster && sunShines && mSettings.raster.sunShadowMaps &&
                       mSettings.raster.virtualShadows && mSunShadows->Create();
    // Sampling may restart while earlier GPU frames are still using the upload ring.
    frame.slot = mFrameIndex++ % mFrameRingSize;
    frame.data.grass = {};
    frame.data.grass.sway = air::gpu::kInvalidIndex;
    if (plan.raster)
    {
        // The hybrid's direct light has maps of its own (below), which what moves by itself casts into too.
        RasterSettings rasterSettings = mSettings.raster;
        rasterSettings.sunShadowMaps = rasterSettings.sunShadowMaps && !plan.hybrid;
        const PrimaryRaster::Sway sway = mGrass->BeginFrame(graph, scene, blackboard, mSettings.grass, frame.data);
        rasterOutput =
            mRaster->AddPasses(graph, scene, blackboard, frame.data.camera, frame.data.jitter, mSettings.width,
                               mSettings.height, frame.data.sky, rasterSettings, frame.data.raster,
                               plan.glassPipeline.IsValid(), sway, frame.data.grass.enabled != 0 || frame.hybridMaps);
        grassOutput =
            mGrass->AddPasses(graph, rasterOutput, mDevice.GetBindlessSRV(mFrameRing), frame.slot, frame.data);
        // The debug views show the rays' light.
        const bool grassLight =
            plan.hybrid && mSettings.grass.rasterLight && grassOutput.records.IsValid() && plan.view == gpu::kDebugNone;
        if (frame.hybridMaps || (grassLight && sunShines && mSunShadows->Create()))
        {
            VirtualShadowSettings maps = mSettings.raster.VirtualShadows();
            maps.traceEdges = false;
            maps.pages = frame.hybridMaps ? maps.pages : std::max(maps.pages / 2, 64u);
            sunMaps =
                mSunShadows->AddPasses(graph, scene, blackboard, frame.data.camera, mSettings.width, mSettings.height,
                                       rasterOutput.depth, frame.data.sky, maps, rasterOutput.clusterCutouts,
                                       {.grass = grassOutput.records,
                                        .grassReads = grassLight,
                                        .othersRead = frame.hybridMaps,
                                        .movers = true,
                                        .omitPanes = plan.glassPipeline.IsValid(),
                                        .particles = frame.hybridMaps && mSettings.particles});
        }
        if (frame.hybridMaps && sunMaps.IsValid())
        {
            blackboard.SetTexture(renderer::slots::kSunShadowAtlas, sunMaps.atlas);
            blackboard.SetBuffer(renderer::slots::kSunShadowState, sunMaps.state);
            blackboard.SetValue(renderer::slots::kSunShadowData, sunMaps.data);
            blackboard.SetValue(renderer::slots::kSunShadowDataOffset, sunMaps.dataOffset);
        }
        if (grassLight)
        {
            mGrass->AddLight(graph, rasterOutput, sunMaps, frame.data, mDevice.GetBindlessSRV(mFrameRing), frame.slot,
                             grassOutput);
        }
    }
    if (!sunMaps.IsValid())
    {
        mSunShadows->SetInactive();
    }
}

// The hybrid's direct light (docs/architecture.md §8.34): the surfaces, the sun's rays and their filters before the
// trace; in a frame of its own they write what the kernel's first vertex does, and the kernel does not run.
void Raytracer::AddHybridDirect(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    const gpu::FrameData& data = frame.data;
    HybridDirect::Frame& hybridFrame = frame.hybrid;
    hybridFrame.width = mSettings.width;
    hybridFrame.height = mSettings.height;
    hybridFrame.ownFrame = plan.hybridOwn;
    hybridFrame.lightSample = plan.hybridLightSample;
    hybridFrame.march = plan.march;
    hybridFrame.layered = plan.layered;
    hybridFrame.volumeShadows = plan.march;
    hybridFrame.historyValid = !frame.historyInvalid;
    // A cut that streamed in (geometryVersion) ends the rest as a move would: a still camera's histories kept
    // the first frames' coarse canopies, which let six times the light through to the meadow, for over 100
    // frames (terrain_forest's shade under its trees 1.8 times its rays' light after the warm-up).
    hybridFrame.cameraStill = data.camera.position.x == data.previousCamera.position.x &&
                              data.camera.position.y == data.previousCamera.position.y &&
                              data.camera.position.z == data.previousCamera.position.z && !frame.cutChanged;
    hybridFrame.rays = std::clamp(mSettings.hybrid.sunRays, 1u, 16u);
    hybridFrame.rate = mSettings.hybrid.rate == 2 ? 2u : 1u;
    hybridFrame.maxHistory = std::max(mSettings.hybrid.history, 1u);
    hybridFrame.filter = std::max(mSettings.hybrid.filter, 0.0f);
    hybridFrame.grassShadows = mSettings.hybrid.grassShadows;
    hybridFrame.sunMaps = frame.hybridMaps ? frame.sunMaps : VirtualShadowMaps::Output{};
    hybridFrame.grassCache = plan.hybridOwn && plan.hybridIndirect;
    hybridFrame.waterCamera = frame.waterCamera; // (Water.Camera runs before Hybrid.Surfaces)
    hybridFrame.showDirect = plan.view == gpu::kDebugHybridDirect;
    hybridFrame.air = frame.airShadows;
    hybridFrame.airCell = mSettings.hybrid.airCell;
    const float cosRadius = std::clamp(data.sky.sunCosRadius, 1e-4f, 1.0f);
    hybridFrame.sunTanRadius = std::sqrt(std::max(1.0f - cosRadius * cosRadius, 0.0f)) / cosRadius;
    hybridFrame.pixelScale = float(mSettings.height) / (2.0f * std::max(data.camera.position.w, 1e-6f));
    HybridDirect::OwnTargets own;
    if (plan.hybridOwn)
    {
        own.frame = frame.samples;
        own.guides = frame.guides;
        own.emission = frame.emission;
        own.primaryHits = frame.primaryHits;
        own.diffuseSignal = frame.diffuseSignal;
        own.specularSignal = frame.specularSignal;
    }
    mHybrid->AddPasses(frame.graph, frame.constants, frame.raster.visibility, frame.grass, hybridFrame, own,
                       frame.clouds, frame.marcher);
    mHybridStatus.historyResets = mHybrid->GetHistoryResets();
}

// The ray-traced GI and reflections (docs/architecture.md §8.35), their screen hits' light from `surfaceLight` (rgb /
// a: its mean): mode A over the kernel's samples after ReSTIR DI, adding to them and to the signals; mode B (`parts`)
// over the hybrid's direct light, returning the parts its composition adds.
void Raytracer::FillIndirect(Frame& frame, rdg::TextureRef surfaceLight, bool parts)
{
    const FramePlan& plan = frame.plan;
    const u32 view = plan.view;
    const gpu::FrameData& data = frame.data;
    TracedIndirect::Frame& indirect = frame.indirect;
    indirect = {};
    indirect.width = mSettings.width;
    indirect.height = mSettings.height;
    indirect.verticalFov = frame.camera.verticalFov;
    SetScene(indirect.scene, frame.constants);
    indirect.primaryHits = frame.primaryHits;
    indirect.accumulation = frame.accumulation;
    indirect.surfaceLight = surfaceLight;
    indirect.airLight = frame.airLight;
    indirect.viewDepth = frame.guides.viewDepth;
    indirect.normalRoughness = frame.guides.normalRoughness;
    indirect.diffuseAlbedo = frame.guides.diffuseAlbedo;
    indirect.specularAlbedo = frame.guides.specularAlbedo;
    indirect.emission = frame.emission;
    indirect.diffuseSignal = parts ? rdg::TextureRef{} : frame.diffuseSignal;
    indirect.specularSignal = parts ? rdg::TextureRef{} : frame.specularSignal;
    indirect.denoised = plan.lobesDenoised;
    indirect.exportParts = parts;
    indirect.emitterMis = plan.indirectLight;
    indirect.waterMirror =
        parts && (plan.waterMirror & gpu::kWaterMirrorPlain) != 0u ? frame.samples : rdg::TextureRef{};
    indirect.mirrorFilter = mMirrorFilter.get();
    indirect.clouds = plan.cloudMarch ? mCloudMarcher.get() : nullptr;
    indirect.view = view == gpu::kDebugHybridGi         ? gpu::kIndirectViewGi
                    : view == gpu::kDebugHybridSpecular ? gpu::kIndirectViewSpecular
                    : view == gpu::kDebugHybridSources  ? gpu::kIndirectViewSources
                                                        : gpu::kIndirectViewLit;
    indirect.accumulating = mSettings.accumulate;
    indirect.resetViews = (data.flags & gpu::kFlagReset) != 0u;
    indirect.sceneVersion = frame.scene.version;
    indirect.origin = frame.scene.origin;
    indirect.motionVectors = frame.guides.motionVectors;
    indirect.exposure = data.exposure;
    indirect.cameraMotion = CameraMotionPixels(frame.previousCamera, frame.camera, mSettings.height);
    indirect.rayReconstruction = mSettings.rayReconstruction;
    indirect.historyValid = !frame.historyInvalid;
}

HybridIndirect Raytracer::AddIndirect(Frame& frame, rdg::TextureRef surfaceLight, bool parts)
{
    namespace slots = renderer::slots;
    const FramePlan& plan = frame.plan;
    const gpu::FrameData& data = frame.data;
    FillIndirect(frame, surfaceLight, parts);
    TracedIndirect::Frame& indirect = frame.indirect;
    mMirrorFilter->SetFrame(data.samplesPerPixel, data.exposure, data.camera, data.jitter);
    if (plan.waterRefract || plan.cachedMirror)
    {
        // The mirror rays of the water shown so, and the camera's paths at their first vertex in clear water,
        // shaded with the cache (WaterRefract.h): their light where the water kernel wrote the pixel's (in mode
        // B the frame the hybrid composes, and the direct light the reflections' screen hits read), the paths'
        // lobes into the denoisers' signals in either mode.
        mWaterRefract->SetFrame({.mirrors = plan.cachedMirror ? mMirrorFilter.get() : nullptr,
                                 .refracts = plan.waterRefract,
                                 .width = mSettings.width,
                                 .height = mSettings.height,
                                 .paths = frame.waterBranches,
                                 .accumulation = parts ? frame.samples : frame.accumulation,
                                 .surfaceLight = parts ? surfaceLight : rdg::TextureRef{},
                                 .diffuseSignal = frame.diffuseSignal,
                                 .specularSignal = frame.specularSignal,
                                 .clouds = indirect.clouds});
        indirect.cacheUsers[0] = mWaterRefract.get();
    }
    if (const rdg::BufferRef grassSky = mHybrid->GetGrassSky(); parts && grassSky.IsValid())
    {
        mGrassIndirect->SetFrame({.width = mSettings.width,
                                  .height = mSettings.height,
                                  .primaryHits = frame.primaryHits,
                                  .diffuseAlbedo = frame.guides.diffuseAlbedo,
                                  .specularAlbedo = frame.guides.specularAlbedo,
                                  .ground = frame.grass.ground,
                                  .sunShare = frame.grass.light,
                                  .sky = grassSky,
                                  .samples = frame.samples,
                                  .surfaceLight = surfaceLight});
        indirect.cacheUsers[1] = mGrassIndirect.get();
        indirect.asksCache = true;
    }
    TracedIndirect::Output output = mTracedIndirect->AddPasses(frame.graph, mSettings.hybridIndirect, indirect);
    // The reuse's rays per pixel: a quarter at half the resolution (rate 4). Without the reuse, the rates 2
    // and 4 keep an interleaved history of their own.
    const u32 rate = mTracedIndirect->GetRate();
    frame.blackboard.SetValue(slots::kSignalSampleRate,
                              mTracedIndirect->Reuses() && rate > 1u ? 1.0 / double(rate) : 1.0);
    return {output.diffuse, output.specular};
}

// The light of a frame of the hybrid's own (docs/architecture.md §8.34): its first surface's direct light whole first,
// with ReSTIR DI's triangles in it, as a texture the indirect light's passes read, and their parts last.
void Raytracer::AddHybridOwnLight(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    rdg::RenderGraph& graph = frame.graph;
    const gpu::TraceConstants& constants = frame.constants;
    const rdg::TextureRef target = frame.samples;
    if (plan.indirectLight)
    {
        FillIndirect(frame, rdg::TextureRef{}, true);
        TracedIndirect::Frame& light = frame.indirect;
        light.accumulation = target;
        light.diffuseSignal = frame.diffuseSignal;
        mTracedIndirect->AddLightSamplePass(graph, mSettings.hybridIndirect, light);
    }
    const rdg::TextureRef directLight =
        mHybrid->AddDirectLightPass(graph, constants, target, frame.hybrid, frame.airLight);
    // Mode B: the ray-traced GI and reflections between the two, their screen hits' light from directLight; the
    // hybrid's own debug views leave them out (and their own views return no parts).
    HybridIndirect indirect{};
    if (plan.hybridIndirect)
    {
        indirect = AddIndirect(frame, directLight, true);
    }
    mHybrid->AddComposePass(graph, constants, target, directLight, indirect, frame.diffuseSignal, frame.specularSignal,
                            frame.hybrid);
}

// The panes over the hybrid's frame, in front of what they show.
void Raytracer::AddGlassLayer(Frame& frame)
{
    const u32 width = mSettings.width;
    const u32 height = mSettings.height;
    const rhi::PipelineHandle glassPipeline = frame.plan.glassPipeline;
    const rdg::TextureRef accumulation = frame.accumulation;
    const DenoiserGuides guides = frame.guides;
    const rdg::TextureRef diffuseSignal = frame.diffuseSignal;
    const rdg::TextureRef specularSignal = frame.specularSignal;
    const rdg::TextureRef emissionGuide = frame.emission;
    gpu::GlassConstants glass{};
    SetScene(glass, frame.constants);
    glass.glassView = mSettings.glassView;
    frame.graph.AddPass(
        "Glass.Layer", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            if (frame.clouds)
            {
                frame.clouds->DeclareReads(b);
            }
            for (auto texture : {accumulation, guides.diffuseAlbedo, guides.specularAlbedo, guides.normalRoughness,
                                 guides.viewDepth, guides.motionVectors, diffuseSignal, specularSignal, emissionGuide})
            {
                if (texture.IsValid())
                {
                    b.Write(texture, Access::UAVCompute);
                }
            }
        },
        [=](rdg::PassContext& ctx) mutable
        {
            glass.accumulation = ctx.UAV(accumulation);
            glass.diffuseAlbedo = ctx.UAV(guides.diffuseAlbedo);
            glass.specularAlbedo = ctx.UAV(guides.specularAlbedo);
            glass.normalRoughness = ctx.UAV(guides.normalRoughness);
            glass.viewDepth = ctx.UAV(guides.viewDepth);
            glass.motionVectors = ctx.UAV(guides.motionVectors);
            glass.diffuseSignal = diffuseSignal.IsValid() ? ctx.UAV(diffuseSignal) : air::gpu::kInvalidIndex;
            glass.specularSignal = specularSignal.IsValid() ? ctx.UAV(specularSignal) : air::gpu::kInvalidIndex;
            glass.emission = emissionGuide.IsValid() ? ctx.UAV(emissionGuide) : air::gpu::kInvalidIndex;
            ctx.cmd.SetPipeline(glassPipeline);
            ctx.cmd.PushConstants(&glass, sizeof(glass));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });
}

} // namespace air::pt
