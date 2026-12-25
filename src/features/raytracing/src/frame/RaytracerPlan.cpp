#include "RaytracerFrame.h"
#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/Glass.h"
#include "indirect/MirrorFilter.h"
#include "indirect/TracedIndirect.h"
#include "lighting/ReSTIR.h"
#include "lighting/ReSTIRShared.h"
#include "water/WaterRefract.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace air::pt
{

namespace
{

// Whether some water of the scene is clear enough for Water.Refract (Integrator.hlsli's WaterRefracts: its
// scattering coefficient's largest channel times kWaterRefractFreePath under 1); in others the kernel keeps its paths.
bool HasClearWater(const renderer::GpuScene& scene)
{
    return scene.desc != nullptr &&
           std::ranges::any_of(scene.desc->materials,
                               [](const renderer::Material& m)
                               {
                                   const hlsl::float3 s = m.waterScattering;
                                   return m.water && std::max({s.x, s.y, s.z}) * gpu::kWaterRefractFreePath < 1.0f;
                               });
}

// Whether some material of the scene is plain water (LoadSurface's Surface::plainWater), which the water kernels leave
// to the hybrid.
bool HasPlainWater(const renderer::GpuScene& scene)
{
    return scene.desc != nullptr &&
           std::ranges::any_of(scene.desc->materials, [](const renderer::Material& m)
                               { return !m.water && m.ripples > 0.0f && m.roughness < gpu::kPlainWaterRoughness; });
}

// Whether the scene has water besides its sea.
bool HasWaterBodies(const renderer::GpuScene& scene)
{
    const renderer::SceneDesc* desc = scene.desc;
    for (size_t i = 0; desc != nullptr && i < desc->materials.size(); ++i)
    {
        if (desc->materials[i].water && !(desc->sea.enabled && i == size_t(desc->sea.material)))
        {
            return true;
        }
    }
    return false;
}

// The views of the traced GI and reflections (TracedIndirect.h).
bool IsIndirectView(u32 view)
{
    return view >= gpu::kDebugHybridGi && view <= gpu::kDebugHybridSources;
}

// The views of the light, lit or in parts: ReSTIR replaces the path's own estimate of the direct (DI) and indirect (GI)
// light at the first surface there.
bool IsLightView(u32 view)
{
    return view == gpu::kDebugNone || view == gpu::kDebugDirect || view == gpu::kDebugIndirect ||
           view == gpu::kDebugExternalGi || IsIndirectView(view);
}

} // namespace

bool Raytracer::IsOn(u32 mode) const
{
    return mode == kReSTIRAlways || (mode == kReSTIRRealTime && !mSettings.accumulate);
}

bool Raytracer::HasKernel(const rhi::RayTracingPipelineDesc& desc) const
{
    return !desc.library.bytecode.empty() || mDevice.GetBackend() == rhi::Backend::Null;
}

rhi::PipelineHandle Raytracer::GetKernel(rhi::PipelineHandle& pipeline, const rhi::RayTracingPipelineDesc& desc)
{
    if (!pipeline.IsValid())
    {
        const auto start = std::chrono::steady_clock::now();
        pipeline = mDevice.CreateRayTracingPipeline(desc);
        AIR_CHECK(pipeline.IsValid(), "Raytracer: {} did not compile", desc.debugName);
        AIR_LOG(Info, "Raytracer", "{} ready in {:.2f} s", desc.debugName,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    return pipeline;
}

void Raytracer::PlanFrame(Frame& frame)
{
    FramePlan& plan = frame.plan;
    // Converged: keep showing the result without tracing more samples.
    if (!IsConverged())
    {
        plan.spp = std::min(mSettings.samplesPerPixelPerFrame,
                            mSettings.accumulate ? mSettings.targetSamples - mAccumulatedSamples : ~0u);
    }
    plan.view = mSettings.debugView;
    plan.externalGi = mSettings.externalGi;

    PlanMedia(frame);
    PlanLight(frame);
    PlanWater(frame);
    PlanGlass(frame);
}

// Volumes and fog, ray marched over the surfaces or tracked by a kernel of their own (then paths do all the work:
// ReSTIR's first surface does not know media), and the clouds.
void Raytracer::PlanMedia(Frame& frame)
{
    FramePlan& plan = frame.plan;
    const renderer::GpuScene& scene = frame.scene;
    plan.gridVolumes = !scene.volumes.empty();
    plan.march = plan.gridVolumes && IsOn(mSettings.volumeMarch.mode) && mVolumeMarcher->IsAvailable();
    // The fog (docs/architecture.md §8.38): tracked by the volume kernel (accumulating, the reference; not beside the
    // real-time volumes' march, whose kernel does not track), else lit in froxels (over the guides' view depth).
    const u32 fogMode = mSettings.fog.mode;
    const bool fogScene = !scene.fog.empty() && fogMode != kFogOff;
    plan.fogTracked = fogScene && !plan.march &&
                      (fogMode == kFogTracked || (fogMode == kFogAuto && mSettings.accumulate)) &&
                      !mTraceVolumeDesc.library.bytecode.empty();
    mFogMode = !fogScene                      ? ""
               : plan.fogTracked              ? "tracked"
               : mSettings.furnace            ? "off: the white furnace"
               : !mFroxelFog->IsAvailable()   ? "off: its shaders, or ray queries"
               : !mSettings.guides            ? "off: guides=0"
               : plan.view != gpu::kDebugNone ? "off: a debug view"
                                              : "froxels";
    plan.fogFroxels = std::strcmp(mFogMode, "froxels") == 0 && plan.spp > 0;
    plan.volume = plan.gridVolumes || plan.fogTracked;
    if (plan.march && !mTracePipelineVolumeShadows.IsValid())
    {
        mTracePipelineVolumeShadows = mDevice.CreateRayTracingPipeline(mTraceVolumeShadowsDesc);
        AIR_CHECK(mTracePipelineVolumeShadows.IsValid(), "Raytracer: the real-time volumes' kernel did not compile");
    }
    if (plan.volume && !plan.march && !mTracePipelineVolume.IsValid() && !mTraceVolumeDesc.library.bytecode.empty())
    {
        mTracePipelineVolume = mDevice.CreateRayTracingPipeline(mTraceVolumeDesc);
        AIR_CHECK(mTracePipelineVolume.IsValid(), "Raytracer: the volume kernel did not compile");
    }
    // The real-time clouds: their maps instead of walks through them (not in the furnace, where the walks check that
    // the clouds conserve energy, nor with real-time volumes, whose shadow maps do not know the clouds).
    plan.cloudMarch = scene.clouds.enabled != 0 && IsOn(mSettings.cloudMarch.mode) && !mSettings.furnace &&
                      !plan.march && mCloudMarcher->IsAvailable();
}

// Which passes light the first surface: the kernel, ReSTIR, the hybrid's direct light, the traced GI and reflections.
void Raytracer::PlanLight(Frame& frame)
{
    FramePlan& plan = frame.plan;
    const renderer::GpuScene& scene = frame.scene;
    const u32 view = plan.view;
    const bool indirectView = IsIndirectView(view);
    plan.raster = mSettings.raster.enabled && plan.spp > 0 && mRaster->IsAvailable(scene);
    plan.layered = (scene.coatedMaterials || scene.subsurfaceMaterials) && !plan.volume;
    // The hybrid's GI and reflections (TracedIndirect.h): the kernel computes the first surface's emission and direct
    // light alone (as under another feature's GI), the passes add the rest; in the lit view and their own views. They
    // stand aside where their light would be wrong (volumes, no next event estimation) or counted twice (probegi).
    mHybridIndirectReason = !IsOn(mSettings.hybridIndirect.mode)       ? ""
                            : !mTracedIndirect->IsAvailable()          ? "shaders"
                            : !mDevice.GetCapabilities().rayTracing    ? "ray queries"
                            : plan.externalGi                          ? "probegi"
                            : plan.volume                              ? "volumes"
                            : !mSettings.nextEventEstimation           ? "nee=0"
                            : !mSettings.guides                        ? "guides=0"
                            : view != gpu::kDebugNone && !indirectView ? "debugView"
                                                                       : nullptr;
    plan.hybridIndirect = mHybridIndirectReason == nullptr && plan.spp > 0;
    if (mHybridIndirectReason == nullptr)
    {
        mHybridIndirectReason = "";
    }
    // Water uses approximate coats. Hybrid surfaces still evaluate the full material models.
    // Missing water libraries leave the ordinary paths in place.
    const bool waterWanted = scene.waterMaterials && !plan.volume && mSettings.water != 0;
    // The hybrid frame's direct light (docs/architecture.md §8.34): in real time over the rasterized first surface, in
    // the lit views and its own. In its views the kernel does not run for the first surface (a frame of the hybrid's
    // own: its passes write what the kernel's first vertex does).
    const bool hybridOwnView =
        view == gpu::kDebugHybridVisibility || view == gpu::kDebugHybridRays || view == gpu::kDebugHybridDirect;
    // Mode B (docs/architecture.md §8.35): with the ray-traced GI and reflections, the lit view and theirs are a frame
    // of the hybrid's own as well, their passes between its direct light and its composition. Water stays the water
    // kernel's, which then runs for the pixels whose camera ray meets water alone (water=1: kFlagWaterPixels). Else
    // mode A: the kernel traces the first surface for both.
    const bool hybridIndirectFrame =
        plan.hybridIndirect && (view == gpu::kDebugNone || indirectView) &&
        (!scene.waterMaterials || (waterWanted && mSettings.water == 1 && HasKernel(mTraceWaterDesc)));
    const bool hybridView =
        view == gpu::kDebugNone || view == gpu::kDebugDirect || hybridOwnView || hybridIndirectFrame;
    // Over the paths' frame it computes the sun's light alone: as the kernel's next event estimation, a sun outside
    // the furnace.
    const bool hybridSun = !mSettings.furnace && mSettings.nextEventEstimation &&
                           hlsl::dot(scene.sky.sunRadiance, hlsl::float3(1.0f)) > 0.0f;
    const char* hybridFallback = "";
    if (mSettings.hybrid.direct)
    {
        hybridFallback = mSettings.accumulate ? "accumulating: the path tracer is the reference"
                         : !mSettings.raster.enabled || !mRaster->IsAvailable(scene)
                             ? "no rasterized first surface (raytracing.raster, D3D12)"
                         : !mHybrid->IsAvailable()    ? "its shaders are missing"
                         : plan.volume && !plan.march ? "volumes tracked by the paths (raytracing.volumeMarch=0)"
                         : !hybridView                ? "a debug view of the paths"
                         : !hybridSun && !hybridOwnView && !hybridIndirectFrame
                             ? "no sun (the emissive triangles' light is ReSTIR DI's or the paths' either way)"
                             : "";
    }
    plan.hybrid = mSettings.hybrid.direct && hybridFallback[0] == 0 && plan.spp > 0;
    plan.hybridOwn = plan.hybrid && (hybridOwnView || hybridIndirectFrame);
    const bool diWanted = IsOn(mSettings.restir.di) && mSettings.nextEventEstimation && !mSettings.furnace &&
                          scene.lightCount > 0 &&
                          (IsLightView(view) || (plan.hybridOwn && view == gpu::kDebugHybridDirect)) && !plan.volume &&
                          mReSTIR->IsDiAvailable();
    const bool giWanted = IsOn(mSettings.restir.gi) && IsLightView(view) && !plan.volume && !plan.externalGi &&
                          !plan.hybridOwn && !plan.hybridIndirect && mReSTIR->IsGiAvailable() &&
                          mTracePipelineGi.IsValid();
    plan.restirDi = diWanted && plan.spp > 0;
    // Mode B's lit frame without ReSTIR DI: the emissive triangles' light sample is the indirect light's
    // (TracedIndirect::AddLightSamplePass), whose reflections share the emitters in smooth lobes with it by MIS (the
    // hybrid's light sample alone would leave mirrors without them; ReSTIR DI's BSDF candidates carry them).
    plan.indirectLight = plan.hybridOwn && plan.hybridIndirect && view == gpu::kDebugNone && !plan.restirDi &&
                         mSettings.nextEventEstimation && !mSettings.furnace && scene.lightCount > 0;
    // Else, in a frame of the hybrid's own without ReSTIR DI, its surface pass draws the light sample.
    plan.hybridLightSample = plan.hybridOwn && !plan.restirDi && !plan.indirectLight && mSettings.nextEventEstimation &&
                             !mSettings.furnace && scene.lightCount > 0;
    plan.restirGi = giWanted && plan.spp > 0;
    AIR_CHECK(!plan.restirDi || scene.lightCount <= gpu::kReSTIRMaxLight,
              "ReSTIR DI: {} lights exceed the reservoirs' 24 bits", scene.lightCount);
    if (!diWanted && !giWanted)
    {
        mReSTIR->Invalidate();
    }
    if (plan.spp > 0)
    {
        mUsedCloudMarch = plan.cloudMarch;
        mUsedReSTIRDI = plan.restirDi;
        mUsedReSTIRGI = plan.restirGi;
        mUsedHybridIndirect = plan.hybridIndirect;
        mUsedVolumeMarch = plan.march;
        mUsedWaterKernels = waterWanted && HasKernel(plan.restirGi ? mTraceGiWaterDesc : mTraceWaterDesc);
        mUsedLayeredKernels = plan.layered && !mUsedWaterKernels;
        if (mUsedLayeredKernels)
        {
            // The auxiliary view always traces without GI.
            GetKernel(mTracePipelineLayered, mTraceLayeredDesc);
            if (plan.restirGi)
            {
                GetKernel(mTracePipelineGiLayered, mTraceGiLayeredDesc);
            }
        }
        mHybridStatus.direct = plan.hybrid;
        mHybridStatus.ownFrame = plan.hybridOwn;
        mHybridStatus.lightSample = plan.hybridLightSample;
        mHybridStatus.fallback = hybridFallback;
    }
    // The first surface's light split by lobe, for a denoiser of the surfaces (real time): in the lit view, and
    // in the views of the GI's lobes, whose light the signals then carry for the denoiser to show it denoised
    // (slots::kSignalView; accumulating, the views converge themselves).
    plan.lobeView = view == gpu::kDebugGiIrradiance || view == gpu::kDebugGiSpecular;
    plan.signals =
        mSettings.signals && mSettings.guides && !mSettings.accumulate && (view == gpu::kDebugNone || plan.lobeView);
    plan.lobesDenoised = plan.signals && mSettings.lobeDenoiser;
}

void Raytracer::PlanWater(Frame& frame)
{
    FramePlan& plan = frame.plan;
    const u32 view = plan.view;
    const renderer::GpuScene& scene = frame.scene;
    // The water's refraction through the cache (RaytracerSettings::waterRefract, WaterRefract.h): with the traced
    // indirect light, the water kernel that leaves its reflection paths to their pass (whose buffer takes the vertices,
    // AddWaterCameraPass), and the straight lines under water (the vertices' next event estimation); in scenes with
    // clear water (in the others the flag cost the still sea's frame 0.17 ms under water, and the pass would have
    // nothing to do).
    plan.waterSplit = IsOn(mSettings.waterSplit);
    plan.deferWater = mUsedWaterKernels && plan.spp == 1 && view == gpu::kDebugNone && plan.waterSplit &&
                      mSettings.waterBranchPass && mWaterBranch.IsAvailable() &&
                      HasKernel(plan.restirGi ? mTraceGiWaterDeferDesc : mTraceWaterDeferDesc);
    plan.waterRefract = plan.deferWater && mSettings.waterRefract && plan.hybridIndirect && HasClearWater(scene) &&
                        mSettings.waterShadows && mWaterRefract->IsAvailable();
    if (plan.spp > 0)
    {
        mUsedWaterRefract = plan.waterRefract;
    }
    // The one-sample sea uses its spatial resolve only under a surface denoiser.
    // A mirror uses an independent current-frame layer even with whole-frame reconstruction.
    const bool litWater = mUsedWaterKernels && plan.waterSplit && !mSettings.accumulate && mSettings.guides &&
                          plan.spp > 0 && view == gpu::kDebugNone && !mSettings.furnace;
    plan.terrainSea = scene.desc && scene.desc->sea.enabled && scene.desc->terrain && !scene.desc->firstMoverWake;
    const bool mirrorAll = mSettings.waterMirror == kWaterMirrorAll;
    plan.seaResolve = litWater && !mirrorAll && scene.desc && (scene.desc->firstMoverWake || plan.terrainSea) &&
                      !mSettings.transparencyGuides && !plan.march && plan.spp == 1;
    plan.separateSea = litWater && mirrorAll && mSettings.separateMirrorSea && scene.desc && scene.desc->sea.enabled;
    mUsedMirrorSea = plan.separateSea;
    // The water shown without a random choice (RaytracerSettings::waterMirror); what its mirror rays meet shaded with
    // the world radiance cache where the reflection paths go to their own pass and the traced indirect light runs.
    const bool mirrorDenoised = mSettings.waterMirror == kWaterMirrorDenoised && plan.lobesDenoised && !plan.lobeView;
    if (!mSettings.accumulate && !mSettings.furnace && (mirrorAll || mirrorDenoised))
    {
        const bool filters = plan.hybridIndirect && mMirrorFilter->IsAvailable();
        if (mUsedWaterKernels && plan.waterSplit)
        {
            // Without the cache the open sky would light a body and what it mirrors, under a roof too: its light stays
            // the paths' there, unless the setting asks for every frame.
            const bool cached = plan.deferWater && filters && mWaterRefract->IsMirrorAvailable();
            const bool bodies = (cached || mirrorAll) && HasWaterBodies(scene);
            const bool sea = !plan.seaResolve && scene.desc && scene.desc->sea.enabled;
            plan.waterMirror = (bodies ? gpu::kWaterMirrorBodies : 0u) | (sea ? gpu::kWaterMirrorSea : 0u);
            plan.waterMirror |= cached && plan.waterMirror != 0u ? gpu::kWaterMirrorCache : 0u;
        }
        // Plain water's reflections are the hybrid's, in a frame of its own.
        if (plan.hybridOwn && filters && view == gpu::kDebugNone && HasPlainWater(scene))
        {
            plan.waterMirror |= gpu::kWaterMirrorPlain;
        }
    }
    plan.cachedMirror = (plan.waterMirror & gpu::kWaterMirrorCache) != 0u;
    if (plan.spp > 0)
    {
        mUsedWaterMirror = plan.waterMirror != 0u;
    }
    // In mode B the hybrid's passes take the pixels whose camera ray meets no water, and the water kernel runs alone
    // (after its surfaces, before ReSTIR DI).
    plan.waterOnly = plan.hybridOwn && plan.hybridIndirect && mUsedWaterKernels;
    mSeaFieldFits = plan.hybridOwn && (!mUsedWaterKernels || (plan.deferWater && !plan.restirGi));
}

void Raytracer::PlanGlass(Frame& frame)
{
    FramePlan& plan = frame.plan;
    const u32 view = plan.view;
    const renderer::GpuScene& scene = frame.scene;
    plan.panes = mSettings.accumulate && scene.desc && !mUsedWaterKernels && !plan.volume && !plan.march &&
                 !plan.raster && !plan.restirGi && !plan.restirDi && !plan.hybrid && !plan.externalGi &&
                 !plan.hybridIndirect && std::ranges::any_of(scene.desc->materials, renderer::IsThinGlass);
    const bool glassWanted = plan.hybridOwn && plan.hybridIndirect && view == gpu::kDebugNone && mSettings.guides &&
                             !plan.march && !plan.volume && scene.desc && mGlassLayer.IsAvailable() &&
                             std::ranges::any_of(scene.desc->materials, renderer::IsLayerPane);
    plan.glassPipeline = glassWanted ? mGlassLayer.Get(mDevice) : rhi::PipelineHandle{};
}

} // namespace air::pt
