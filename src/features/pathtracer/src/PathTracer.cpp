#include "air/features/pathtracer/PathTracer.h"
#include "air/renderer/CoastalState.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/features/pathtracer/Bsdf.h"
#include "air/renderer/Glass.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/shader/GlassShared.h"

#include "CloudMarcher.h"
#include "FroxelFog.h"
#include "GlassLayerShared.h"
#include "Grass.h"
#include "GrassIndirect.h"
#include "HybridDirect.h"
#include "PathTracerShared.h"
#include "PrimaryRaster.h"
#include "ReSTIR.h"
#include "ReSTIRShared.h"
#include "TracedIndirect.h"
#include "VolumeMarcher.h"
#include "WaterRefract.h"
#include "WaterShared.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numbers>
#include <utility>

namespace air::pt
{
namespace gpu
{
// The ripples' periods (Ripples.hlsli, shared with the shaders).
struct RippleConstants
{
    // NOLINTBEGIN(readability-identifier-naming)
#include "air/renderer/shader/Ripples.hlsli"
    // NOLINTEND(readability-identifier-naming)
};
} // namespace gpu

using rhi::Access;

namespace
{

// Adds a pass unless `skip` (PathTracer.Trace in a frame of the hybrid's own, docs/architecture.md §8.34).
template <typename SetupFn, typename ExecuteFn>
void AddPassUnless(bool skip, rdg::RenderGraph& graph, std::string_view name, rdg::PassFlags flags, SetupFn&& setup,
                   ExecuteFn&& execute)
{
    if (!skip)
    {
        graph.AddPass(name, flags, std::forward<SetupFn>(setup), std::forward<ExecuteFn>(execute));
    }
}

// Settings whose change invalidates the accumulated image.
bool SameImage(const PathTracerSettings& a, const PathTracerSettings& b)
{
    // The wind's step only sets how far the clouds drift between real-time frames (an app may follow
    // its frame time with it), and real-time frames advance their clock themselves.
    CloudMarchSettings cloudMarch = a.cloudMarch;
    cloudMarch.windStep = b.cloudMarch.windStep;
    if (!a.accumulate && !b.accumulate)
    {
        cloudMarch.time = b.cloudMarch.time;
    }
    return a.maxBounces == b.maxBounces && a.accumulate == b.accumulate &&
           a.nextEventEstimation == b.nextEventEstimation && a.lightTreeBounces == b.lightTreeBounces &&
           a.cloudEvents == b.cloudEvents && a.volumeEvents == b.volumeEvents && a.restir == b.restir &&
           a.volumeMarch == b.volumeMarch && cloudMarch == b.cloudMarch && a.furnace == b.furnace &&
           a.debugView == b.debugView && a.debugScale == b.debugScale && a.coatModel == b.coatModel &&
           a.subsurfaceModel == b.subsurfaceModel && a.denoiseDirect == b.denoiseDirect &&
           a.externalGi == b.externalGi && a.fireflyClamp == b.fireflyClamp && a.raster == b.raster &&
           a.regularize == b.regularize && a.regularizeShare == b.regularizeShare &&
           a.textureFilter == b.textureFilter && a.mirrorElsewhere == b.mirrorElsewhere &&
           a.separateMirrorSea == b.separateMirrorSea && a.waterSplit == b.waterSplit &&
           a.waterShadows == b.waterShadows && a.waterSunOnce == b.waterSunOnce && a.sunAlone == b.sunAlone &&
           a.water == b.water && a.waterRoulette == b.waterRoulette && a.waterBody == b.waterBody &&
           a.waterMirror == b.waterMirror && a.seaLobe == b.seaLobe && a.ripples == b.ripples && a.hybrid == b.hybrid &&
           a.hybridIndirect == b.hybridIndirect && a.fog == b.fog;
}

gpu::CameraData ToGpu(const renderer::Camera& camera, float aspect)
{
    gpu::CameraData out{};
    out.position = {camera.position, std::tan(camera.verticalFov * 0.5f)};
    out.forward = {camera.Forward(), aspect};
    out.right = {camera.Right(), 0.0f};
    out.up = {camera.Up(), 0.0f};
    return out;
}

// Halton(2, 3) sub-pixel offsets in [-0.5, 0.5).
float Halton(u32 index, u32 base)
{
    float f = 1.0f;
    float r = 0.0f;
    for (u32 i = index; i > 0; i /= base)
    {
        f /= float(base);
        r += f * float(i % base);
    }
    return r;
}

// Whether some water of the scene is clear enough for PathTracer.WaterRefract (Integrator.hlsli's WaterRefracts: its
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

bool IsDisplayDebugView(u32 view)
{
    return view != gpu::kDebugNone && view != gpu::kDebugDirect && view != gpu::kDebugIndirect &&
           view != gpu::kDebugExternalGi && view != gpu::kDebugGiIrradiance && view != gpu::kDebugGiSpecular &&
           view != gpu::kDebugHybridDirect && view != gpu::kDebugHybridGi && view != gpu::kDebugHybridSpecular;
}

} // namespace

PathTracer::PathTracer(rhi::Device& device, const PathTracerSettings& settings)
    : mDevice(device), mSettings(settings), mLastSettings(settings)
{
}

PathTracer::~PathTracer()
{
    for (rhi::TextureHandle texture : {mAccumulation})
    {
        if (texture.IsValid())
        {
            mDevice.DestroyTexture(texture);
        }
    }
    for (rhi::BufferHandle buffer : {mBsdfLut, mFrameRing})
    {
        if (buffer.IsValid())
        {
            mDevice.DestroyBuffer(buffer);
        }
    }
    mGlassLayer.Destroy(mDevice);
    mWaterCamera.Destroy(mDevice);
    mWaterBranch.Destroy(mDevice);
    for (rhi::PipelineHandle pipeline :
         {mTracePipeline, mTracePipelineSer, mTracePipelineGi, mTracePipelineVolume, mTracePipelineVolumeShadows,
          mTracePipelineLayered, mTracePipelineGiLayered, mTracePipelineWater, mTracePipelineGiWater,
          mTracePipelineWaterDefer, mTracePipelineGiWaterDefer, mResolvePipeline})
    {
        if (pipeline.IsValid())
        {
            mDevice.DestroyPipeline(pipeline);
        }
    }
}

rhi::RayTracingPipelineDesc TracePipelineDesc()
{
    rhi::RayTracingPipelineDesc trace;
    trace.rayGen = "RayGen";
    trace.missShaders = {"Miss"};
    trace.hitGroups = {{"HitGroup", "ClosestHit", ""}};
    trace.maxPayloadBytes = 20;
    trace.maxRecursionDepth = 1;
    trace.pushConstantBytes = sizeof(gpu::TraceConstants);
    return trace;
}

u32 PrewarmGraphicsPipelines(rhi::Device& device, const std::filesystem::path& directory)
{
    PrimaryRaster raster(device);
    raster.Initialize(directory);
    const u32 count = raster.PrewarmGraphics();
    if (!count)
    {
        AIR_LOG(Error, "PathTracer", "failed to prepare visibility or shadow pipelines from {}", directory.string());
        return 0;
    }
    if (!device.GetCapabilities().meshShaders)
    {
        return count;
    }
    Grass grass(device);
    grass.Initialize(directory);
    if (!grass.PrewarmGraphics())
    {
        AIR_LOG(Error, "PathTracer", "failed to prepare the grass pipeline from {}", directory.string());
        return 0;
    }
    return count + 1;
}

bool PathTracer::Initialize(const std::filesystem::path& shaderDir)
{
    if (!mDevice.GetCapabilities().rayTracing)
    {
        AIR_LOG(Error, "PathTracer", "device '{}' does not support hardware ray tracing",
                mDevice.GetCapabilities().adapterName);
        return false;
    }
    auto trace = TracePipelineDesc();
    trace.library = renderer::LoadShader(mDevice, shaderDir, "PathTracer.lib", "");
    trace.debugName = "PathTracer.Trace";
    mTracePipeline = mDevice.CreateRayTracingPipeline(trace);
    if (mDevice.GetCapabilities().shaderExecutionReordering)
    {
        // Same entry points, built from the same kernel with AIR_PT_SER.
        trace.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerSer.lib", "");
        trace.debugName = "PathTracer.TraceSer";
        if (!trace.library.bytecode.empty())
        {
            mTracePipelineSer = mDevice.CreateRayTracingPipeline(trace);
        }
        AIR_LOG(Info, "PathTracer", "shader execution reordering {}",
                mTracePipelineSer.IsValid() ? "available" : "unavailable (PathTracerSer.lib missing)");
    }
    // The plain kernel with coats and subsurface scattering (AIR_PT_LAYERED), created the first time a scene needs
    // them.
    mTraceLayeredDesc = trace;
    mTraceLayeredDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerLayered.lib", "");
    mTraceLayeredDesc.debugName = "PathTracer.TraceLayered";
    // The kernel that records ReSTIR GI's candidates (AIR_PT_RESTIR_GI), and its twin with AIR_PT_LAYERED.
    trace.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerGi.lib", "");
    trace.debugName = "PathTracer.TraceGi";
    mTracePipelineGi = mDevice.CreateRayTracingPipeline(trace);
    mTraceGiLayeredDesc = trace;
    mTraceGiLayeredDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerGiLayered.lib", "");
    mTraceGiLayeredDesc.debugName = "PathTracer.TraceGiLayered";
    // The kernel that tracks the scene's volume (AIR_PT_VOLUME), created the first time a scene has one.
    mTraceVolumeDesc = trace;
    mTraceVolumeDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerVolume.lib", "");
    mTraceVolumeDesc.debugName = "PathTracer.TraceVolume";
    // The kernel under real-time volumes (AIR_PT_VOLUME_SHADOWS), likewise.
    mTraceVolumeShadowsDesc = trace;
    mTraceVolumeShadowsDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerVolumeShadows.lib", "");
    mTraceVolumeShadowsDesc.debugName = "PathTracer.TraceVolumeShadows";
    // The water kernels (AIR_PT_WATER), likewise, and the pass that finds the camera's water for them.
    mTraceWaterDesc = trace;
    mTraceWaterDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerWater.lib", "");
    mTraceWaterDesc.debugName = "PathTracer.TraceWater";
    mTraceGiWaterDesc = trace;
    mTraceGiWaterDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerGiWater.lib", "");
    mTraceGiWaterDesc.debugName = "PathTracer.TraceGiWater";
    mGlassLayer.Load(mDevice, shaderDir, "GlassLayer.cs", "PathTracer.GlassLayer", sizeof(gpu::GlassConstants));
    mWaterCamera.Load(mDevice, shaderDir, "WaterCamera.cs", "PathTracer.WaterCamera",
                      sizeof(gpu::WaterCameraConstants));
    // With waterBranchPass: the water kernels that leave their reflection paths to a pass of their own, and that pass.
    mTraceWaterDeferDesc = trace;
    mTraceWaterDeferDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerWaterDefer.lib", "");
    mTraceWaterDeferDesc.debugName = "PathTracer.TraceWaterDefer";
    mTraceGiWaterDeferDesc = trace;
    mTraceGiWaterDeferDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerGiWaterDefer.lib", "");
    mTraceGiWaterDeferDesc.debugName = "PathTracer.TraceGiWaterDefer";
    mWaterBranch.Load(mDevice, shaderDir, "PathTracerWaterBranch.cs", "PathTracer.WaterBranch",
                      sizeof(gpu::TraceConstants));

    rhi::ComputePipelineDesc resolve;
    resolve.shader = renderer::LoadShader(mDevice, shaderDir, "Resolve.cs", "Main");
    resolve.pushConstantBytes = sizeof(gpu::ResolveConstants);
    resolve.debugName = "PathTracer.Resolve";
    mResolvePipeline = mDevice.CreateComputePipeline(resolve);

    mAccumulation =
        mDevice.CreateTexture({.format = rhi::Format::RGBA32_FLOAT,
                               .width = mSettings.width,
                               .height = mSettings.height,
                               .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                               .debugName = "PathTracer.Accumulation"});
    mAccumulationAccess = Access::None;

    const std::span<const float> lut = GetBsdfLut();
    mBsdfLut = renderer::CreateBufferWithData(
        mDevice,
        {.stride = sizeof(float), .usage = rhi::BufferUsage::ShaderResource, .debugName = "PathTracer.BsdfLut"},
        lut.data(), lut.size_bytes());

    // Optional: without their shaders the path tracer estimates all the light itself.
    mReSTIR = std::make_unique<ReSTIR>(mDevice);
    mReSTIR->Initialize(shaderDir);
    mVolumeMarcher = std::make_unique<VolumeMarcher>(mDevice);
    mVolumeMarcher->Initialize(shaderDir);
    mCloudMarcher = std::make_unique<CloudMarcher>(mDevice);
    mCloudMarcher->Initialize(shaderDir);
    mFroxelFog = std::make_unique<FroxelFog>(mDevice);
    mFroxelFog->Initialize(shaderDir);
    mTracedIndirect = std::make_unique<TracedIndirect>(mDevice);
    mTracedIndirect->Initialize(shaderDir);
    mWaterRefract = std::make_unique<WaterRefract>(mDevice);
    mWaterRefract->Initialize(shaderDir);
    mGrassIndirect = std::make_unique<GrassIndirect>(mDevice);
    mGrassIndirect->Initialize(shaderDir);
    mMirrorFilter = std::make_unique<MirrorFilter>(mDevice);
    mMirrorFilter->Initialize(shaderDir);
    mRaster = std::make_unique<PrimaryRaster>(mDevice);
    mRaster->Initialize(shaderDir);
    mGrass = std::make_unique<Grass>(mDevice);
    mGrass->Initialize(shaderDir);
    mSunShadows = std::make_unique<VirtualShadowMaps>(mDevice);
    mSunShadows->Initialize(shaderDir);
    mHybrid = std::make_unique<HybridDirect>(mDevice);
    mHybrid->Initialize(shaderDir);

    mFrameRingSize = mDevice.GetFramesInFlight() + 1;
    // Per frame in flight the frame's data, then the auxiliary view's (slots::kAuxView).
    mFrameRing = mDevice.CreateBuffer({.size = 2 * mFrameRingSize * sizeof(gpu::FrameData),
                                       .stride = sizeof(gpu::FrameData),
                                       .usage = rhi::BufferUsage::ShaderResource,
                                       .memory = rhi::MemoryLocation::DeviceLocalHost,
                                       .debugName = "PathTracer.FrameData"});

    return mTracePipeline.IsValid() && mResolvePipeline.IsValid() && mAccumulation.IsValid() && mBsdfLut.IsValid() &&
           mFrameRing.IsValid();
}

void PathTracer::AdvanceRipples(float timeStep, double heading, float speed)
{
    if (mSettings.accumulate)
    {
        return;
    }
    // How far the wind has blown (the gusts' patches drift by eighths of it, RipplePatch): the clock wraps where the
    // waves repeat (whole cycles), the drift where every share of it is whole tiles.
    const double step = std::clamp(double(timeStep), 0.0, 0.05);
    const double carried = step * double(speed);
    mRippleTime = std::fmod(mRippleTime + step, double(gpu::RippleConstants::kRipplePeriod));
    mRippleDriftX =
        std::fmod(mRippleDriftX + carried * std::cos(heading), double(gpu::RippleConstants::kRippleDriftWrap));
    mRippleDriftZ =
        std::fmod(mRippleDriftZ + carried * std::sin(heading), double(gpu::RippleConstants::kRippleDriftWrap));
}

u32 PathTracer::GetHybridIndirectRate() const
{
    return mTracedIndirect ? mTracedIndirect->GetRate() : 0u;
}

bool PathTracer::UsesHybridIndirectReuse() const
{
    return mTracedIndirect && mTracedIndirect->Reuses();
}

u32 PathTracer::GetHybridIndirectReuseHistory() const
{
    return mTracedIndirect ? mTracedIndirect->GetReuseHistory() : 0u;
}

u32 PathTracer::GetFogFroxels(u32 axis) const
{
    if (!mFroxelFog || std::strcmp(mFogMode, "froxels") != 0)
    {
        return 0;
    }
    const FroxelFog::Stats& s = mFroxelFog->GetStats();
    return axis == 0 ? s.gridX : axis == 1 ? s.gridY : s.gridZ;
}

u32 PathTracer::GetFogLights() const
{
    return mFroxelFog && std::strcmp(mFogMode, "froxels") == 0 ? mFroxelFog->GetStats().lights : 0u;
}

u32 PathTracer::GetVolumeMarchLights() const
{
    return mVolumeMarcher ? mVolumeMarcher->GetLightCount() : 0u;
}

VirtualShadowStats PathTracer::GetVirtualShadowStats() const
{
    const VirtualShadowStats hybrid = mSunShadows ? mSunShadows->GetStats() : VirtualShadowStats{};
    return hybrid.active || !mRaster ? hybrid : mRaster->GetVirtualShadowStats();
}

const char* PathTracer::GetHybridUnsupportedReason() const
{
    const rhi::DeviceCaps& caps = mDevice.GetCapabilities();
    return !caps.rayTracing                                      ? "no ray queries"
           : !caps.meshShaders                                   ? "no mesh shaders"
           : !mRaster || !mRaster->IsAvailable()                 ? "the rasterized first surface's shaders are missing"
           : !mHybrid || !mHybrid->IsAvailable()                 ? "the direct light's shaders are missing"
           : !mTracedIndirect || !mTracedIndirect->IsAvailable() ? "the traced GI's shaders are missing"
                                                                 : "";
}

void PathTracer::ResetAccumulation()
{
    mResetPending = true;
    mAccumulatedSamples = 0;
}

void PathTracer::ResetSampling(u32 firstFrameIndex)
{
    ResetAccumulation();
    mSamplingFrameIndex = firstFrameIndex;
    mLastCamera.reset(); // the next frame publishes a history reset to temporal consumers
}

bool PathTracer::UsesCloudNeuralSegments() const
{
    return mUsedCloudMarch && mCloudMarcher && mCloudMarcher->UsedNeuralSegments();
}

void PathTracer::AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Camera& camera,
                           renderer::Blackboard& blackboard, rdg::TextureRef output)
{
    AIR_CHECK(mAccumulation.IsValid(), "PathTracer::AddPasses before Initialize()");
    namespace slots = renderer::slots;

    if (mLastCamera)
    {
        renderer::FollowOrigin(*mLastCamera, mLastOrigin, scene.origin);
    }
    mLastOrigin = scene.origin;
    const bool cameraChanged = !mLastCamera || !(*mLastCamera == camera);
    const bool historyInvalid = !mLastCamera || mLastCamera->cuts != camera.cuts ||
                                scene.version != mLastSceneVersion || !SameImage(mSettings, mLastSettings);
    // Clustered meshes streaming (their level of detail) and the dynamics moving instances restart an accumulated
    // image, not the reuse of earlier frames (GpuScene::geometryVersion, motionVersion: motion vectors follow them).
    const bool cutChanged = scene.geometryVersion != mLastGeometryVersion;
    // (and the fluids stepping, GpuScene::fluidVersion: the fog they make moved)
    const bool geometryChanged =
        cutChanged || scene.motionVersion != mLastMotionVersion || scene.fluidVersion != mLastFluidVersion;
    mLastGeometryVersion = scene.geometryVersion;
    mLastMotionVersion = scene.motionVersion;
    mLastFluidVersion = scene.fluidVersion;
    if (cameraChanged || historyInvalid || geometryChanged || !mSettings.accumulate)
    {
        ResetAccumulation();
    }
    const renderer::Camera previousCamera = mLastCamera.value_or(camera);
    mLastCamera = camera;
    mLastSceneVersion = scene.version;
    mLastSettings = mSettings;
    blackboard.SetValue(slots::kHistoryReset, historyInvalid ? 1.0 : 0.0);
    blackboard.SetValue(slots::kOutputIsDisplay, IsDisplayDebugView(mSettings.debugView) ? 1.0 : 0.0);
    blackboard.SetValue(slots::kRealTime, mSettings.accumulate ? 0.0 : 1.0);
    blackboard.SetValue(slots::kSignalSampleRate, 1.0); // the traced GI's passes say otherwise (below)

    // Converged: keep showing the result without tracing more samples.
    const bool trace = !IsConverged();
    const u32 spp = trace ? std::min(mSettings.samplesPerPixelPerFrame,
                                     mSettings.accumulate ? mSettings.targetSamples - mAccumulatedSamples : ~0u)
                          : 0u;

    // ReSTIR replaces the path's own estimate of the direct (DI) and indirect (GI) light at the first
    // surface, for the lit and direct / indirect views.
    const u32 view = mSettings.debugView;
    const bool indirectView = view >= gpu::kDebugHybridGi && view <= gpu::kDebugHybridSources;
    const bool lightView = view == gpu::kDebugNone || view == gpu::kDebugDirect || view == gpu::kDebugIndirect ||
                           view == gpu::kDebugExternalGi || indirectView;
    // Another feature adds the first surface's indirect light: the paths stop at the first surface's
    // BSDF sample, and ReSTIR GI does not run.
    const bool externalGi = mSettings.externalGi;
    blackboard.SetValue(slots::kExternalGi, externalGi ? 1.0 : 0.0);
    // Volumes in the scene: ray marched over the surfaces (real-time volumes), or tracked by a kernel of
    // their own. Either way paths do all the work (ReSTIR's first surface does not know media).
    auto on = [&](u32 mode) { return mode == kReSTIRAlways || (mode == kReSTIRRealTime && !mSettings.accumulate); };
    const bool gridVolumes = !scene.volumes.empty();
    const bool marchOn = gridVolumes && on(mSettings.volumeMarch.mode) && mVolumeMarcher->IsAvailable();
    // The fog (docs/architecture.md §8.38): tracked by the volume kernel (accumulating, the reference; not beside the
    // real-time volumes' march, whose kernel does not track), else lit in froxels (over the guides' view depth).
    const u32 fogMode = mSettings.fog.mode;
    const bool fogScene = !scene.fog.empty() && fogMode != kFogOff;
    const bool fogTracked = fogScene && !marchOn &&
                            (fogMode == kFogTracked || (fogMode == kFogAuto && mSettings.accumulate)) &&
                            !mTraceVolumeDesc.library.bytecode.empty();
    mFogMode = !fogScene                    ? ""
               : fogTracked                 ? "tracked"
               : mSettings.furnace          ? "off: the white furnace"
               : !mFroxelFog->IsAvailable() ? "off: its shaders, or ray queries"
               : !mSettings.guides          ? "off: guides=0"
               : view != gpu::kDebugNone    ? "off: a debug view"
                                            : "froxels";
    const bool fogFroxels = std::strcmp(mFogMode, "froxels") == 0 && spp > 0;
    const bool volume = gridVolumes || fogTracked;
    // The hybrid's GI and reflections (TracedIndirect.h): the kernel computes the first surface's emission and direct
    // light alone (as under another feature's GI), the passes add the rest; in the lit view and their own views. They
    // stand aside where their light would be wrong (volumes, no next event estimation) or counted twice (probe_gi).
    mHybridIndirectReason = !on(mSettings.hybridIndirect.mode)         ? ""
                            : !mTracedIndirect->IsAvailable()          ? "shaders"
                            : !mDevice.GetCapabilities().rayTracing    ? "ray queries"
                            : externalGi                               ? "probe_gi"
                            : volume                                   ? "volumes"
                            : !mSettings.nextEventEstimation           ? "nee=0"
                            : !mSettings.guides                        ? "guides=0"
                            : view != gpu::kDebugNone && !indirectView ? "debugView"
                                                                       : nullptr;
    const bool hybridIndirect = mHybridIndirectReason == nullptr && spp > 0;
    if (mHybridIndirectReason == nullptr)
    {
        mHybridIndirectReason = "";
    }
    const bool marchWanted = marchOn;
    if (marchWanted && !mTracePipelineVolumeShadows.IsValid())
    {
        mTracePipelineVolumeShadows = mDevice.CreateRayTracingPipeline(mTraceVolumeShadowsDesc);
        AIR_CHECK(mTracePipelineVolumeShadows.IsValid(), "PathTracer: the real-time volumes' kernel did not compile");
    }
    const bool march = marchWanted && mTracePipelineVolumeShadows.IsValid();
    if (volume && !march && !mTracePipelineVolume.IsValid() && !mTraceVolumeDesc.library.bytecode.empty())
    {
        mTracePipelineVolume = mDevice.CreateRayTracingPipeline(mTraceVolumeDesc);
        AIR_CHECK(mTracePipelineVolume.IsValid(), "PathTracer: the volume kernel did not compile");
    }
    const bool layered = (scene.coatedMaterials || scene.subsurfaceMaterials) && !volume;
    // A DXR state object can take many seconds to build. Choose the kernel by library availability before
    // creating anything. Null records the same dispatches without reading the shader libraries.
    const auto available = [&](const rhi::RayTracingPipelineDesc& desc)
    { return !desc.library.bytecode.empty() || mDevice.GetBackend() == rhi::Backend::Null; };
    const auto traceKernel = [&](rhi::PipelineHandle& pipeline, const rhi::RayTracingPipelineDesc& desc)
    {
        if (!pipeline.IsValid())
        {
            const auto start = std::chrono::steady_clock::now();
            pipeline = mDevice.CreateRayTracingPipeline(desc);
            AIR_CHECK(pipeline.IsValid(), "PathTracer: {} did not compile", desc.debugName);
            AIR_LOG(Info, "PathTracer", "{} ready in {:.2f} s", desc.debugName,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        return pipeline;
    };
    // Water uses approximate coats. Hybrid surfaces still evaluate the full material models.
    // Missing water libraries leave the ordinary paths in place.
    const bool waterWanted = scene.waterMaterials && !volume && mSettings.water != 0;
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
        hybridIndirect && (view == gpu::kDebugNone || indirectView) &&
        (!scene.waterMaterials || (waterWanted && mSettings.water == 1 && available(mTraceWaterDesc)));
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
                             ? "no rasterized first surface (pathtracer.raster, D3D12)"
                         : !mHybrid->IsAvailable() ? "its shaders are missing"
                         : volume && !march        ? "volumes tracked by the paths (pathtracer.volumeMarch=0)"
                         : !hybridView             ? "a debug view of the paths"
                         : !hybridSun && !hybridOwnView && !hybridIndirectFrame
                             ? "no sun (the emissive triangles' light is ReSTIR DI's or the paths' either way)"
                             : "";
    }
    const bool hybrid = mSettings.hybrid.direct && hybridFallback[0] == 0 && spp > 0;
    const bool hybridOwn = hybrid && (hybridOwnView || hybridIndirectFrame);
    const bool diWanted = on(mSettings.restir.di) && mSettings.nextEventEstimation && !mSettings.furnace &&
                          scene.lightCount > 0 && (lightView || (hybridOwn && view == gpu::kDebugHybridDirect)) &&
                          !volume && mReSTIR->IsDiAvailable();
    const bool giWanted = on(mSettings.restir.gi) && lightView && !volume && !externalGi && !hybridOwn &&
                          !hybridIndirect && mReSTIR->IsGiAvailable() && mTracePipelineGi.IsValid();
    const bool restirDi = diWanted && spp > 0;
    // Mode B's lit frame without ReSTIR DI: the emissive triangles' light sample is the indirect light's
    // (TracedIndirect::AddLightSamplePass), whose reflections share the emitters in smooth lobes with it by MIS (the
    // hybrid's light sample alone would leave mirrors without them; ReSTIR DI's BSDF candidates carry them).
    const bool indirectLight = hybridOwn && hybridIndirect && view == gpu::kDebugNone && !restirDi &&
                               mSettings.nextEventEstimation && !mSettings.furnace && scene.lightCount > 0;
    // Else, in a frame of the hybrid's own without ReSTIR DI, its surface pass draws the light sample.
    const bool hybridLightSample = hybridOwn && !restirDi && !indirectLight && mSettings.nextEventEstimation &&
                                   !mSettings.furnace && scene.lightCount > 0;
    const bool restirGi = giWanted && spp > 0;
    AIR_CHECK(!restirDi || scene.lightCount <= gpu::kReSTIRMaxLight,
              "ReSTIR DI: {} lights exceed the reservoirs' 24 bits", scene.lightCount);
    if (!diWanted && !giWanted)
    {
        mReSTIR->Invalidate();
    }
    // The real-time clouds: their maps instead of walks through them (not in the furnace, where the
    // walks check that the clouds conserve energy, nor with real-time volumes, whose shadow maps do not
    // know the clouds).
    const bool cloudMarch = scene.clouds.enabled != 0 && on(mSettings.cloudMarch.mode) && !mSettings.furnace &&
                            !march && mCloudMarcher->IsAvailable();
    if (spp > 0)
    {
        mUsedCloudMarch = cloudMarch;
        mUsedReSTIRDI = restirDi;
        mUsedReSTIRGI = restirGi;
        mUsedHybridIndirect = hybridIndirect;
        mUsedVolumeMarch = march;
        mUsedWaterKernels = waterWanted && available(restirGi ? mTraceGiWaterDesc : mTraceWaterDesc);
        mUsedLayeredKernels = layered && !mUsedWaterKernels;
        if (mUsedLayeredKernels)
        {
            // The auxiliary view always traces without GI.
            traceKernel(mTracePipelineLayered, mTraceLayeredDesc);
            if (restirGi)
            {
                traceKernel(mTracePipelineGiLayered, mTraceGiLayeredDesc);
            }
        }
        mHybridStatus.direct = hybrid;
        mHybridStatus.ownFrame = hybridOwn;
        mHybridStatus.lightSample = hybridLightSample;
        mHybridStatus.fallback = hybridFallback;
    }

    // The water's refraction through the cache (PathTracerSettings::waterRefract, WaterRefract.h): with the traced
    // indirect light, the water kernel that leaves its reflection paths to their pass (whose buffer takes the vertices,
    // below), and the straight lines under water (the vertices' next event estimation); in scenes with clear water (in
    // the others the flag cost the still sea's frame 0.17 ms under water, and the pass would have nothing to do).
    const bool waterSplit =
        mSettings.waterSplit == kReSTIRAlways || (mSettings.waterSplit == kReSTIRRealTime && !mSettings.accumulate);
    const bool deferWater = mUsedWaterKernels && spp == 1 && view == gpu::kDebugNone && waterSplit &&
                            mSettings.waterBranchPass && mWaterBranch.IsAvailable() &&
                            available(restirGi ? mTraceGiWaterDeferDesc : mTraceWaterDeferDesc);
    const bool waterRefract = deferWater && mSettings.waterRefract && hybridIndirect && HasClearWater(scene) &&
                              mSettings.waterShadows && mWaterRefract->IsAvailable();
    if (spp > 0)
    {
        mUsedWaterRefract = waterRefract;
    }

    const float aspect = float(mSettings.width) / float(mSettings.height);
    gpu::FrameData frame{};
    frame.camera = ToGpu(camera, aspect);
    frame.previousCamera = ToGpu(previousCamera, aspect);
    frame.motionDepth = mSettings.motionDepth ? 1u : 0u;
    float exposure = renderer::ExposureScale(camera.ev100);
    frame.sky = scene.sky;
    if (scene.aerialInscatter.IsValid())
    {
        frame.sky.aerialInscatter = mDevice.GetBindlessSRV(scene.aerialInscatter);
        frame.sky.aerialTransmittance = mDevice.GetBindlessSRV(scene.aerialTransmittance);
        frame.sky.aerialMultiple = mDevice.GetBindlessSRV(scene.aerialMultiple);
    }
    else
    {
        frame.sky.aerialDistance = 0.0f;
    }
    if (mSettings.furnace)
    {
        // A uniform sky (white for a physical one) mapped to middle grey and no sun: a correct
        // furnace image is a flat 0.18.
        const hlsl::float3 uniform = scene.sky.width == 0 ? scene.sky.uniformRadiance : hlsl::float3(1.0f);
        const float luminance = std::max(hlsl::dot(uniform, hlsl::float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
        frame.sky.width = 0;
        frame.sky.height = 0;
        frame.sky.uniformRadiance = luminance > 0.0f ? uniform : hlsl::float3(1.0f);
        frame.sky.meanRadiance = frame.sky.uniformRadiance;
        frame.sky.sunRadiance = hlsl::float3(0.0f);
        frame.sky.aerialDistance = 0.0f;
        exposure = luminance > 0.0f ? 0.18f / luminance : 0.18f;
    }
    frame.exposure = exposure;
    blackboard.SetValue(slots::kExposure, exposure);
    blackboard.SetValue(slots::kFurnace, mSettings.furnace ? 1.0 : 0.0);
    frame.clouds = scene.clouds;
    const auto coast = renderer::CoastalState::Read(blackboard);
    if (coast.time >= 0 && scene.desc && scene.desc->coast.enabled > 0.f)
    {
        // One maritime volume drives the sky, its shadow and its reflection.
        // As humid air arrives, lower the cloud base and close small gaps in
        // the field. Keep layer thickness fixed and stay inside the baked
        // extinction bound so the existing volume majorants remain valid.
        const float cover = std::min(1.f, coast.air[0] / .33f);
        const float t = std::clamp((coast.air[0] - .33f) / .67f, 0.f, 1.f);
        const float low = t * t * (3.f - 2.f * t);
        frame.clouds.extinction *= cover * cover * (.70f + .30f * low);
        frame.clouds.cirrusDepth *= cover * (.68f + 2.15f * low);
        frame.clouds.cirrusThreshold -= .51f * low;
        frame.clouds.detailStrength *= 1.32f - .76f * low;
        const float aboveSea = frame.clouds.bottom - scene.desc->coast.seaLevel;
        const float descent = low * std::min(740.f, std::max(0.f, aboveSea - 310.f));
        frame.clouds.bottom -= descent;
        frame.clouds.top -= descent;
        const float below =
            std::clamp((frame.clouds.bottom + 260.f - float(scene.origin.y) - camera.position.y) / 300.f, 0.f, 1.f);
        frame.sky.sunRadiance *= 1.f - .68f * low * below;
    }
    if (scene.clouds.enabled != 0)
    {
        frame.clouds.baseTexture = mDevice.GetBindlessSRV(scene.cloudBase);
        frame.clouds.detailTexture = mDevice.GetBindlessSRV(scene.cloudDetail);
        frame.clouds.majorants = mDevice.GetBindlessSRV(scene.cloudMajorants);
        // The wind: real-time frames advance the clouds' clock, accumulation holds it. The detail
        // drifts half again as fast as the base and rises, so the fringes billow (Schneider). Offsets wrap
        // to their periods (the tile holds a whole number of detail periods).
        if (!mSettings.accumulate && spp > 0)
        {
            mSettings.cloudMarch.time += mSettings.cloudMarch.windStep;
        }
        const double time = double(mSettings.cloudMarch.time);
        auto wrap = [](double x, float period) { return float(x - double(period) * std::round(x / double(period))); };
        const float speed = std::hypot(frame.clouds.windX, frame.clouds.windZ);
        // The clouds lie where they are in the world: the render origin (GpuScene::origin) is part of their offsets.
        const double ox = scene.origin.x;
        const double oz = scene.origin.z;
        frame.clouds.baseOffsetX = wrap(double(frame.clouds.windX) * time - ox, frame.clouds.tileSize);
        frame.clouds.baseOffsetZ = wrap(double(frame.clouds.windZ) * time - oz, frame.clouds.tileSize);
        frame.clouds.detailOffsetX = wrap(1.5 * double(frame.clouds.windX) * time - ox, frame.clouds.detailPeriod);
        frame.clouds.detailOffsetY = wrap(0.25 * double(speed) * time, frame.clouds.detailPeriod);
        frame.clouds.detailOffsetZ = wrap(1.5 * double(frame.clouds.windZ) * time - oz, frame.clouds.detailPeriod);
        frame.clouds.flowPhase =
            float(time / double(frame.clouds.flowPeriod) - std::floor(time / double(frame.clouds.flowPeriod)));
        // The cirrus is not periodic: its offsets wrap every 1000 km (once in 11 hours at 24 m/s).
        frame.clouds.cirrusOffsetX = wrap(2.0 * double(frame.clouds.windX) * time - ox, 1.0e6f);
        frame.clouds.cirrusOffsetZ = wrap(2.0 * double(frame.clouds.windZ) * time - oz, 1.0e6f);
    }
    frame.cloudEvents = mSettings.cloudEvents;
    frame.volumeEvents = mSettings.volumeEvents;
    frame.volumeCount = u32(scene.volumes.size());
    frame.volumeTable = gridVolumes ? mDevice.GetBindlessSRV(scene.volumeTable) : 0u;
    // The fog: its media tracked, or the layer's mean transmittance on the sun's light under the froxels; its noise
    // drifts with the wind in real time (accumulation holds it) and lies where it is in the world (the render origin
    // is part of the drift; it wraps every 65 km, where the noise jumps once).
    if (!mSettings.accumulate && spp > 0)
    {
        mFogTravelX += double(scene.fogWind.x) * double(scene.timeStep);
        mFogTravelZ += double(scene.fogWind.z) * double(scene.timeStep);
    }
    {
        auto wrap = [](double x) { return float(x - 65536.0 * std::round(x / 65536.0)); };
        frame.fogCount = fogTracked ? u32(scene.fog.size()) : 0u;
        frame.fogSunLayer = fogFroxels && scene.fog[0].type == air::gpu::kFogLayer ? 1u : 0u;
        frame.fogTable = frame.fogCount > 0 || frame.fogSunLayer != 0u ? mDevice.GetBindlessSRV(scene.fogTable) : 0u;
        frame.fogDrift = {wrap(scene.origin.x - mFogTravelX), wrap(scene.origin.y), wrap(scene.origin.z - mFogTravelZ)};
    }
    frame.textureSets = mDevice.GetBindlessSRV(scene.textureSetTable);
    frame.coatModel = std::clamp(mSettings.coatModel, kCoatModelRandomWalk, kCoatModelApproximate); // Bsdf.hlsli kCoat*
    frame.subsurfaceModel = std::clamp(mSettings.subsurfaceModel, 1u, 2u);
    // The rasterized first surface (pathtracer.raster): where the device and the scene allow it.
    const bool raster = mSettings.raster.enabled && spp > 0 && mRaster->IsAvailable(scene);
    if (!mSettings.accumulate && IsDisplayDebugView(mSettings.debugView))
    {
        // A debug view of the surfaces is shown as it is (DLSS and TAA let display views pass): unjittered, or
        // its edges shake by the jitter's sub-pixel steps (the clusters' and triangles' views changed 8-14% of
        // their pixels from frame to frame with the camera still).
        frame.jitter = {0.0f, 0.0f};
    }
    else if (!mSettings.accumulate)
    {
        const u32 phase = u32(mSamplingFrameIndex % std::max(mSettings.jitterPhases, 1u)) + 1;
        frame.jitter = {Halton(phase, 2) - 0.5f, Halton(phase, 3) - 0.5f};
    }
    else if (march || raster)
    {
        // The march and the raster follow the trace's camera rays: all of a frame's samples take the frame's
        // jitter, which runs through the Halton sequence as samples accumulate.
        frame.jitter = {Halton(mAccumulatedSamples + 1, 2) - 0.5f, Halton(mAccumulatedSamples + 1, 3) - 0.5f};
    }
    blackboard.SetValue(slots::kJitterX, frame.jitter.x);
    blackboard.SetValue(slots::kJitterY, frame.jitter.y);
    frame.frameIndex = mSamplingFrameIndex++;
    // The first surface's light split by lobe, for a denoiser of the surfaces (real time): in the lit view, and
    // in the views of the GI's lobes, whose light the signals then carry for the denoiser to show it denoised
    // (slots::kSignalView; accumulating, the views converge themselves).
    const bool lobeView = view == gpu::kDebugGiIrradiance || view == gpu::kDebugGiSpecular;
    const bool signals =
        mSettings.signals && mSettings.guides && !mSettings.accumulate && (view == gpu::kDebugNone || lobeView);
    // The one-sample sea uses its spatial resolve only under a surface denoiser.
    // A mirror uses an independent current-frame layer even with whole-frame reconstruction.
    const bool litWater = mUsedWaterKernels && waterSplit && !mSettings.accumulate && mSettings.guides && spp > 0 &&
                          view == gpu::kDebugNone && !mSettings.furnace;
    const bool terrainSea = scene.desc && scene.desc->sea.enabled && scene.desc->terrain && !scene.desc->firstMoverWake;
    const bool mirrorAll = mSettings.waterMirror == kWaterMirrorAll;
    const bool seaResolve = litWater && !mirrorAll && scene.desc && (scene.desc->firstMoverWake || terrainSea) &&
                            !mSettings.transparencyGuides && !march && spp == 1;
    const bool separateSea =
        litWater && mirrorAll && mSettings.separateMirrorSea && scene.desc && scene.desc->sea.enabled;
    mUsedMirrorSea = separateSea;
    // The water shown without a random choice (PathTracerSettings::waterMirror); what its mirror rays meet shaded with
    // the world radiance cache where the reflection paths go to their own pass and the traced indirect light runs.
    const bool lobesDenoised = signals && mSettings.lobeDenoiser;
    const bool mirrorDenoised = mSettings.waterMirror == kWaterMirrorDenoised && lobesDenoised && !lobeView;
    u32 waterMirror = 0;
    if (!mSettings.accumulate && !mSettings.furnace && (mirrorAll || mirrorDenoised))
    {
        const bool filters = hybridIndirect && mMirrorFilter->IsAvailable();
        if (mUsedWaterKernels && waterSplit)
        {
            // Without the cache the open sky would light a body and what it mirrors, under a roof too: its light stays
            // the paths' there, unless the setting asks for every frame.
            const bool cached = deferWater && filters && mWaterRefract->IsMirrorAvailable();
            const bool bodies = (cached || mirrorAll) && HasWaterBodies(scene);
            const bool sea = !seaResolve && scene.desc && scene.desc->sea.enabled;
            waterMirror = (bodies ? gpu::kWaterMirrorBodies : 0u) | (sea ? gpu::kWaterMirrorSea : 0u);
            waterMirror |= cached && waterMirror != 0u ? gpu::kWaterMirrorCache : 0u;
        }
        // Plain water's reflections are the hybrid's, in a frame of its own.
        if (hybridOwn && filters && view == gpu::kDebugNone && HasPlainWater(scene))
        {
            waterMirror |= gpu::kWaterMirrorPlain;
        }
    }
    const bool cachedMirror = (waterMirror & gpu::kWaterMirrorCache) != 0u;
    if (spp > 0)
    {
        mUsedWaterMirror = waterMirror != 0u;
    }
    blackboard.SetValue(slots::kSignalView, signals && lobeView ? (view == gpu::kDebugGiIrradiance ? 1.0 : 2.0) : 0.0);
    frame.flags =
        (mResetPending ? gpu::kFlagReset : 0u) | (mSettings.furnace ? gpu::kFlagFurnace : 0u) |
        (mSettings.accumulate ? 0u : gpu::kFlagGlobalJitter) | (mSettings.guides ? gpu::kFlagGuides : 0u) |
        (mSettings.nextEventEstimation ? 0u : gpu::kFlagNoNee) | (restirDi ? gpu::kFlagReSTIR : 0u) |
        (restirGi ? gpu::kFlagReSTIRGI : 0u) | (march ? gpu::kFlagVolumeMarch | gpu::kFlagGlobalJitter : 0u) |
        (signals ? gpu::kFlagSignals : 0u) |
        (signals && mSettings.denoiseDirect && !lobeView ? gpu::kFlagDirectSignals : 0u) |
        (cloudMarch ? gpu::kFlagCloudMaps : 0u) | (externalGi || hybridIndirect ? gpu::kFlagExternalGi : 0u) |
        (hybridIndirect ? gpu::kFlagPrimaryHits : 0u) | (mSettings.mirrorElsewhere ? gpu::kFlagMirrorElsewhere : 0u) |
        (hybrid ? gpu::kFlagHybridDirect : 0u) | (raster ? gpu::kFlagRaster | gpu::kFlagGlobalJitter : 0u) |
        (raster && scene.movers ? gpu::kFlagRasterMovers : 0u) |
        (mSettings.textureFilter == kReSTIRAlways ||
                 (mSettings.textureFilter == kReSTIRRealTime && !mSettings.accumulate)
             ? gpu::kFlagTextureFilter
             : 0u) |
        (waterSplit ? gpu::kFlagWaterSplit : 0u) | (waterRefract ? gpu::kFlagWaterRefract : 0u) |
        (mSettings.waterShadows ? 0u : gpu::kFlagWaterBlocked) | (mSettings.airShadows ? gpu::kFlagAirShadows : 0u) |
        (mSettings.waterSunOnce && !mSettings.accumulate ? gpu::kFlagWaterSunOnce : 0u) |
        (mUsedWaterKernels && mSettings.water == 1 && !mSettings.accumulate ? gpu::kFlagWaterPixels : 0u);
    if (seaResolve || separateSea)
    {
        frame.flags |= gpu::kFlagSeaResolve;
    }
    const bool panes = mSettings.accumulate && scene.desc && !mUsedWaterKernels && !volume && !march && !raster &&
                       !restirGi && !restirDi && !hybrid && !externalGi && !hybridIndirect &&
                       std::ranges::any_of(scene.desc->materials, renderer::IsThinGlass);
    const bool glassWanted = hybridOwn && hybridIndirect && view == gpu::kDebugNone && mSettings.guides && !march &&
                             !volume && scene.desc && mGlassLayer.IsAvailable() &&
                             std::ranges::any_of(scene.desc->materials, renderer::IsLayerPane);
    const auto glassPipeline = glassWanted ? mGlassLayer.Get(mDevice) : rhi::PipelineHandle{};
    if (glassPipeline.IsValid())
    {
        frame.flags |= air::gpu::kFlagGlassLayer;
    }
    if (panes)
    {
        frame.flags |= gpu::kFlagThinGlass;
    }
    frame.sunAlone = mSettings.sunAlone && (externalGi || hybridIndirect) && !scene.emissiveMaterials ? 1u : 0u;
    if (spp > 0)
    {
        mUsedSunAlone = frame.sunAlone != 0u;
    }
    frame.lightTreeBounces = mSettings.lightTreeBounces;
    frame.width = mSettings.width;
    frame.height = mSettings.height;
    frame.samplesPerPixel = spp;
    frame.maxBounces = mSettings.maxBounces;
    frame.lightCount = scene.lightCount;
    frame.debugView = mSettings.debugView;
    frame.debugScale = std::max(mSettings.debugScale, 1e-6f);
    frame.fireflyClamp = mSettings.accumulate ? 0.0f : mSettings.fireflyClamp;
    const bool regularize =
        mSettings.regularize == kReSTIRAlways || (mSettings.regularize == kReSTIRRealTime && !mSettings.accumulate);
    frame.regularization = regularize ? mSettings.regularizeShare : 0.0f;
    frame.waterRoulette = mSettings.accumulate ? 4.0f : mSettings.waterRoulette;
    frame.waterBody = mSettings.accumulate ? 0.0f : mSettings.waterBody;
    frame.waterMirror = waterMirror;
    frame.seaLobe = mSettings.seaLobe;
    renderer::Wind wind = scene.desc ? scene.desc->dynamics.wind : renderer::Wind{};
    if (coast.time >= 0 && scene.desc && scene.desc->coast.enabled > 0.f && scene.desc->sea.enabled &&
        scene.desc->coast.rippleWindReference > 0.f)
    {
        // With coastal state active, derive ripple wind from the offshore
        // spectrum's heading and scale the breeze with the weather blend.
        // Integrate speed to keep gusts continuous through a wind change.
        const auto& sea = scene.desc->sea.waves;
        wind.heading = sea.windHeading;
        wind.speed = sea.windSpeed * std::clamp(coast.air[2], 0.f, 1.f) / scene.desc->coast.rippleWindReference;
    }
    const double heading = double(wind.heading) * (std::numbers::pi / 180.0);
    frame.rippleWind = std::max(wind.speed, 0.0f);
    AdvanceRipples(scene.timeStep, heading, frame.rippleWind);
    frame.rippleHeading = {float(std::cos(heading)), float(std::sin(heading))};
    frame.rippleTime = float(mRippleTime);
    frame.rippleDrift = {float(mRippleDriftX), float(mRippleDriftZ)};
    frame.rippleGusts = std::clamp(wind.gustiness, 0.0f, 1.0f);
    frame.rippleScale = std::max(mSettings.ripples, 0.0f);
    if (march && spp > 0)
    {
        mVolumeMarcher->SetTlasBuilt(blackboard.FindBuffer(slots::kSceneTlasBuilt));
        mVolumeMarcher->BeginFrame(graph, scene, mSettings.volumeMarch, frame.volumeShadows);
    }
    frame.cloudLayer = air::gpu::kInvalidIndex;
    frame.cloudDepth = air::gpu::kInvalidIndex;
    // With the sky's depth in its guide, Ray Reconstruction's history of the clouds trailed in flight as if they lay
    // at infinity, whatever their motion vectors said (measured: docs/clouds/history.md). Give it the clouds' depth
    // where they cover the sky; the other denoisers keep the sky's.
    frame.cloudDepthGuide = cloudMarch && mSettings.rayReconstruction ? 1u : 0u;
    if (cloudMarch && spp > 0)
    {
        mCloudMarcher->BeginFrame(scene, mSettings.width, mSettings.height, !historyInvalid, frame);
    }

    PrimaryRaster::Output rasterOutput;
    Grass::Output grassOutput;
    VirtualShadowMaps::Output sunMaps; // the hybrid's
    const bool sunShines = hlsl::dot(frame.sky.sunRadiance, hlsl::float3(1.0f)) > 0.0f;
    const bool hybridMaps = hybrid && raster && sunShines && mSettings.raster.sunShadowMaps &&
                            mSettings.raster.virtualShadows && mSunShadows->IsAvailable();
    // Sampling may restart while earlier GPU frames are still using the upload ring.
    const u32 slot = mFrameIndex++ % mFrameRingSize;
    frame.grass = {};
    frame.grass.sway = air::gpu::kInvalidIndex;
    if (raster)
    {
        // The hybrid's direct light has maps of its own (below), which what moves by itself casts into too.
        RasterSettings rasterSettings = mSettings.raster;
        rasterSettings.sunShadowMaps = rasterSettings.sunShadowMaps && !hybrid;
        const PrimaryRaster::Sway sway = mGrass->BeginFrame(graph, scene, blackboard, mSettings.grass, frame);
        rasterOutput = mRaster->AddPasses(graph, scene, blackboard, frame.camera, frame.jitter, mSettings.width,
                                          mSettings.height, frame.sky, rasterSettings, frame.raster,
                                          glassPipeline.IsValid(), sway, frame.grass.enabled != 0 || hybridMaps);
        grassOutput = mGrass->AddPasses(graph, rasterOutput, mDevice.GetBindlessSRV(mFrameRing), slot, frame);
        // The debug views show the rays' light.
        const bool grassLight =
            hybrid && mSettings.grass.rasterLight && grassOutput.records.IsValid() && view == gpu::kDebugNone;
        if (hybridMaps || (grassLight && sunShines))
        {
            RasterSettings maps = mSettings.raster;
            maps.traceShadowEdges = false;
            maps.virtualShadowPages = hybridMaps ? maps.virtualShadowPages : std::max(maps.virtualShadowPages / 2, 64u);
            sunMaps = mSunShadows->AddPasses(graph, scene, blackboard, frame.camera, mSettings.width, mSettings.height,
                                             rasterOutput.depth, frame.sky, maps, rasterOutput.clusterCutouts,
                                             {.grass = grassOutput.records,
                                              .grassReads = grassLight,
                                              .othersRead = hybridMaps,
                                              .movers = true,
                                              .omitPanes = glassPipeline.IsValid()});
        }
        if (grassLight)
        {
            mGrass->AddLight(graph, rasterOutput, sunMaps, frame, mDevice.GetBindlessSRV(mFrameRing), slot,
                             grassOutput);
        }
    }
    if (!sunMaps.IsValid())
    {
        mSunShadows->SetInactive();
    }

    auto* ring = static_cast<gpu::FrameData*>(mDevice.GetMappedPointer(mFrameRing));
    AIR_CHECK(ring, "PathTracer.FrameData is not host visible");
    std::memcpy(&ring[slot], &frame, sizeof(frame));

    // The accumulation buffer persists across frames: import it and remember the state it ends in.
    const Access endAccess = Access::SRVCompute;
    rdg::TextureRef accumulation = graph.ImportTexture(mAccumulation, mAccumulationAccess, endAccess);
    mAccumulationAccess = endAccess;

    const u32 width = mSettings.width;
    const u32 height = mSettings.height;
    gpu::TraceConstants constants{};
    constants.frameData = mDevice.GetBindlessSRV(mFrameRing);
    constants.frameSlot = slot;
    constants.tlas = mDevice.GetBindlessSRV(scene.tlas);
    constants.instances = mDevice.GetBindlessSRV(scene.instances);
    constants.materials = mDevice.GetBindlessSRV(scene.materials);
    constants.lights = mDevice.GetBindlessSRV(scene.lights);
    constants.instanceLights = mDevice.GetBindlessSRV(scene.instanceLights);
    constants.lightTree = mDevice.GetBindlessSRV(scene.lightTree);
    constants.bsdfLut = mDevice.GetBindlessSRV(mBsdfLut);
    constants.skyTable = mDevice.GetBindlessSRV(scene.skyTable);
    constants.emission = air::gpu::kInvalidIndex;
    constants.rasterVisibility = air::gpu::kInvalidIndex;
    constants.rasterShadows = air::gpu::kInvalidIndex;
    constants.virtualShadows =
        rasterOutput.virtualShadows.IsValid() ? rasterOutput.virtualShadows.data : air::gpu::kInvalidIndex;
    constants.virtualShadowOffset = rasterOutput.virtualShadows.dataOffset;
    constants.waterCamera = air::gpu::kInvalidIndex;
    constants.airLight = air::gpu::kInvalidIndex;
    constants.grassRecords = air::gpu::kInvalidIndex;

    // Under real-time volumes with a denoiser: the trace's samples and the frame resolved without the
    // volumes (slots::kColorBeforeTransparency).
    rdg::TextureRef frameSamples;
    rdg::TextureRef colorBefore;
    // The fog's froxels for the resolve (FroxelFog.h), and the transmittance it writes them into (scaled: the march's).
    FroxelFog::Output fogOut;
    // The same linear depth guide feeds both fog and the mirror footprint in Resolve.
    rdg::TextureRef resolveDepth;
    rdg::TextureRef fogTransmittance;
    bool fogTransmittanceScale = false;
    // For a denoiser that takes them (slots::kSpecularHitDistance): the specular rays' lengths, which the resolve
    // copies from the specular signal.
    rdg::TextureRef hitSignal;
    rdg::TextureRef specularHitDistance;
    rdg::TextureRef seaGuide;
    rdg::TextureRef seaNormal, mirrorSea;
    if (spp > 0)
    {
        mResetPending = false;
        mAccumulatedSamples += spp;

        DenoiserGuides guides;
        rdg::TextureRef emissionGuide;
        if (mSettings.guides)
        {
            auto make = [&](rhi::Format format, const char* name)
            {
                return graph.CreateTexture(
                    {.format = format,
                     .width = width,
                     .height = height,
                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                     .debugName = name});
            };
            guides.diffuseAlbedo = make(rhi::Format::RGBA16_FLOAT, "PathTracer.DiffuseAlbedo");
            guides.specularAlbedo = make(rhi::Format::RGBA16_FLOAT, "PathTracer.SpecularAlbedo");
            guides.normalRoughness = make(rhi::Format::RGBA16_FLOAT, "PathTracer.NormalRoughness");
            guides.viewDepth = make(rhi::Format::R32_FLOAT, "PathTracer.ViewDepth");
            const auto motionFormat = mSettings.motionDepth ? rhi::Format::RGBA16_FLOAT : rhi::Format::RG16_FLOAT;
            guides.motionVectors = make(motionFormat, "PathTracer.MotionVectors");
            blackboard.SetValue(slots::kMotionDepth, mSettings.motionDepth ? 1.0 : 0.0);
            blackboard.SetValue(slots::kSeaMotion, mSettings.motionDepth && seaResolve ? 1.0 : 0.0);
            const bool thin = frame.grass.enabled != 0 || mGrass->HasSwayingPlants(scene);
            blackboard.SetValue(slots::kThinMotion, mSettings.motionDepth && thin ? 1.0 : 0.0);
            blackboard.SetTexture(slots::kDiffuseAlbedo, guides.diffuseAlbedo);
            blackboard.SetTexture(slots::kSpecularAlbedo, guides.specularAlbedo);
            blackboard.SetTexture(slots::kNormalRoughness, guides.normalRoughness);
            blackboard.SetTexture(slots::kViewDepth, guides.viewDepth);
            blackboard.SetTexture(slots::kMotionVectors, guides.motionVectors);
            if (seaResolve || separateSea)
                seaGuide = guides.diffuseAlbedo;
            if (seaResolve)
                seaNormal = guides.normalRoughness;
            if (separateSea)
            {
                resolveDepth = guides.viewDepth;
                mirrorSea = make(rhi::Format::RGBA16_FLOAT, "PathTracer.MirrorSeaLayer");
                blackboard.SetTexture(slots::kMirrorSea, mirrorSea);
            }
            if (mSettings.emissionGuide)
            {
                emissionGuide = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Emission");
                blackboard.SetTexture(slots::kEmission, emissionGuide);
            }
        }
        rdg::TextureRef diffuseSignal;
        rdg::TextureRef specularSignal;
        if (signals)
        {
            auto make = [&](const char* name)
            {
                return graph.CreateTexture(
                    {.format = rhi::Format::RGBA16_FLOAT,
                     .width = width,
                     .height = height,
                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                     .debugName = name});
            };
            diffuseSignal = make("PathTracer.DiffuseSignal");
            specularSignal = make("PathTracer.SpecularSignal");
            blackboard.SetTexture(slots::kDiffuseSignal, diffuseSignal);
            blackboard.SetTexture(slots::kSpecularSignal, specularSignal);
            if (mSettings.specularHitDistance && view == gpu::kDebugNone)
            {
                hitSignal = specularSignal;
                specularHitDistance = graph.CreateTexture(
                    {.format = rhi::Format::R16_FLOAT,
                     .width = width,
                     .height = height,
                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                     .debugName = "PathTracer.SpecularHitDistance"});
                blackboard.SetTexture(slots::kSpecularHitDistance, specularHitDistance);
            }
        }

        ReSTIR::TraceOutputs restirOutputs;
        if (restirDi || restirGi)
        {
            restirOutputs = mReSTIR->BeginFrame(graph, width, height, !historyInvalid, restirDi, restirGi);
        }
        rdg::BufferRef primaryHits = restirOutputs.primaryHits;
        if (hybridIndirect && !primaryHits.IsValid())
        {
            primaryHits =
                graph.CreateBuffer({.size = u64(width) * height * sizeof(gpu::PrimaryHit),
                                    .stride = sizeof(gpu::PrimaryHit),
                                    .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                    .debugName = "PathTracer.Indirect.PrimaryHits"});
        }
        const rdg::BufferRef giReservoirs = restirOutputs.giReservoirs;
        // The air's light the samples take where the air is lit, for the reflections' hits, which take it out of the
        // frame's light again (pathtracer.airShadows, docs/architecture.md §8.9).
        const bool airShadows = (frame.flags & gpu::kFlagAirShadows) != 0u && frame.sky.aerialDistance > 0.0f;
        rdg::TextureRef airLight;
        if (airShadows && (hybridIndirect || mSettings.airLightGuide) && view == gpu::kDebugNone)
        {
            airLight =
                graph.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                     .width = width,
                                     .height = height,
                                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                     .debugName = "PathTracer.AirLight"});
            if (mSettings.airLightGuide)
            {
                blackboard.SetTexture(slots::kAirLight, airLight);
            }
        }
        // In a frame of the hybrid's own PathTracer.HybridDirectLight writes it, every pixel (the water kernel's: from
        // the tables).
        const rdg::TextureRef kernelAirLight = hybridOwn ? rdg::TextureRef{} : airLight;

        rhi::PipelineHandle pipeline = panes      ? (mUsedLayeredKernels ? mTracePipelineLayered : mTracePipeline)
                                       : restirGi ? (mUsedLayeredKernels ? mTracePipelineGiLayered : mTracePipelineGi)
                                       : march    ? mTracePipelineVolumeShadows
                                       : volume && mTracePipelineVolume.IsValid()
                                           ? mTracePipelineVolume
                                           : (mUsedLayeredKernels               ? mTracePipelineLayered
                                              : UsesShaderExecutionReordering() ? mTracePipelineSer
                                                                                : mTracePipeline);
        // The water kernels, and the water the camera is in for them: one thread before the trace (WaterCamera.hlsl).
        rdg::BufferRef waterCamera;
        // waterBranchPass: the reflection paths the water kernel leaves to PathTracer.WaterBranch (WaterShared.h).
        rdg::BufferRef waterBranches;
        // kFlagWaterPixels: the plain kernel first, for the pixels whose camera ray meets no water; in mode B the
        // hybrid's passes take those, and the water kernel runs alone (after its surfaces, before ReSTIR DI).
        const bool waterOnly = hybridOwn && hybridIndirect && mUsedWaterKernels;
        rhi::PipelineHandle plainPipeline;
        if (mUsedWaterKernels)
        {
            plainPipeline =
                (frame.flags & gpu::kFlagWaterPixels) != 0u && !waterOnly ? pipeline : rhi::PipelineHandle{};
            if (!deferWater)
            {
                pipeline = restirGi ? traceKernel(mTracePipelineGiWater, mTraceGiWaterDesc)
                                    : traceKernel(mTracePipelineWater, mTraceWaterDesc);
            }
            else
            {
                pipeline = restirGi ? traceKernel(mTracePipelineGiWaterDefer, mTraceGiWaterDeferDesc)
                                    : traceKernel(mTracePipelineWaterDefer, mTraceWaterDeferDesc);
                // With kFlagWaterRefract the vertices in the water follow the reflection paths.
                const u64 pixels = u64(width) * height;
                waterBranches =
                    graph.CreateBuffer({.size = gpu::kWaterBranchesOffset + pixels * gpu::kWaterBranchSize +
                                                (waterRefract ? pixels * gpu::kWaterRefractSize : 0),
                                        .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource |
                                                 rhi::BufferUsage::Indirect,
                                        .debugName = "PathTracer.WaterBranches"});
            }
            AIR_CHECK(!waterRefract || waterBranches.IsValid(),
                      "PathTracer: kFlagWaterRefract without the water kernel that appends its vertices");
            waterCamera =
                graph.CreateBuffer({.size = 16,
                                    .stride = sizeof(u32),
                                    .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                    .debugName = "PathTracer.WaterCamera"});
            gpu::WaterCameraConstants water{};
            water.frameData = constants.frameData;
            water.frameSlot = constants.frameSlot;
            water.tlas = constants.tlas;
            water.instances = constants.instances;
            water.materials = constants.materials;
            water.lights = constants.lights;
            water.bsdfLut = constants.bsdfLut;
            water.instanceLights = constants.instanceLights;
            water.lightTree = constants.lightTree;
            water.skyTable = constants.skyTable;
            water.textureSets = frame.textureSets;
            water.branches = air::gpu::kInvalidIndex;
            const rhi::PipelineHandle waterPipeline = mWaterCamera.Get(mDevice);
            AIR_CHECK(waterPipeline.IsValid(), "PathTracer: WaterCamera.cs did not compile");
            graph.AddPass(
                "PathTracer.WaterCamera", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    b.Write(waterCamera, Access::UAVCompute);
                    if (waterBranches.IsValid())
                    {
                        b.Write(waterBranches, Access::UAVCompute);
                    }
                },
                [=](rdg::PassContext& ctx) mutable
                {
                    water.result = ctx.UAV(waterCamera);
                    if (waterBranches.IsValid())
                    {
                        water.branches = ctx.UAV(waterBranches);
                    }
                    ctx.cmd.SetPipeline(waterPipeline);
                    ctx.cmd.PushConstants(&water, sizeof(water));
                    ctx.cmd.Dispatch(1, 1, 1);
                });
        }
        // Under real-time volumes the trace writes the frame's samples here, and the march accumulates.
        rdg::TextureRef target = accumulation;
        if (march)
        {
            target =
                graph.CreateTexture({.format = rhi::Format::RGBA32_FLOAT,
                                     .width = width,
                                     .height = height,
                                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                     .debugName = "PathTracer.FrameSamples"});
            if (mSettings.transparencyGuides && !mSettings.accumulate)
            {
                frameSamples = target;
                colorBefore = graph.CreateTexture(
                    {.format = rhi::Format::RGBA16_FLOAT, // as sceneColor: the denoiser compares the two
                     .width = width,
                     .height = height,
                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                     .debugName = "PathTracer.ColorBeforeVolumes"});
                blackboard.SetTexture(slots::kColorBeforeTransparency, colorBefore);
            }
        }
        VolumeMarcher* marcher = march ? mVolumeMarcher.get() : nullptr;
        CloudMarcher* clouds = cloudMarch ? mCloudMarcher.get() : nullptr;
        if (clouds)
        {
            clouds->AddPasses(graph, scene, mSettings.cloudMarch, constants.frameData, constants.frameSlot,
                              constants.skyTable, frame.frameIndex);
        }
        // The hybrid's direct light (docs/architecture.md §8.34): the surfaces, the sun's rays and their filters before
        // the trace; in a frame of its own they write what the kernel's first vertex does, and the kernel does not run.
        HybridDirect::Frame hybridFrame;
        if (hybrid)
        {
            hybridFrame.width = width;
            hybridFrame.height = height;
            hybridFrame.ownFrame = hybridOwn;
            hybridFrame.lightSample = hybridLightSample;
            hybridFrame.march = march;
            hybridFrame.layered = layered;
            hybridFrame.volumeShadows = march;
            hybridFrame.historyValid = !historyInvalid;
            // A cut that streamed in (geometryVersion) ends the rest as a move would: a still camera's histories kept
            // the first frames' coarse canopies, which let six times the light through to the meadow, for over 100
            // frames (terrain_forest's shade under its trees 1.8 times its rays' light after the warm-up).
            hybridFrame.cameraStill = frame.camera.position.x == frame.previousCamera.position.x &&
                                      frame.camera.position.y == frame.previousCamera.position.y &&
                                      frame.camera.position.z == frame.previousCamera.position.z && !cutChanged;
            hybridFrame.rays = std::clamp(mSettings.hybrid.sunRays, 1u, 16u);
            hybridFrame.rate = mSettings.hybrid.rate == 2 ? 2u : 1u;
            hybridFrame.maxHistory = std::max(mSettings.hybrid.history, 1u);
            hybridFrame.filter = std::max(mSettings.hybrid.filter, 0.0f);
            hybridFrame.grassShadows = mSettings.hybrid.grassShadows;
            hybridFrame.sunMaps = hybridMaps ? sunMaps : VirtualShadowMaps::Output{};
            hybridFrame.grassCache = hybridOwn && hybridIndirect;
            hybridFrame.waterCamera = waterCamera; // (PathTracer.WaterCamera runs before HybridSurfaces)
            hybridFrame.showDirect = view == gpu::kDebugHybridDirect;
            hybridFrame.air = airShadows;
            hybridFrame.airCell = mSettings.hybrid.airCell;
            const float cosRadius = std::clamp(frame.sky.sunCosRadius, 1e-4f, 1.0f);
            hybridFrame.sunTanRadius = std::sqrt(std::max(1.0f - cosRadius * cosRadius, 0.0f)) / cosRadius;
            hybridFrame.pixelScale = float(height) / (2.0f * std::max(frame.camera.position.w, 1e-6f));
            HybridDirect::OwnTargets own;
            if (hybridOwn)
            {
                own.frame = target;
                own.guides = guides;
                own.emission = emissionGuide;
                own.primaryHits = primaryHits;
                own.diffuseSignal = diffuseSignal;
                own.specularSignal = specularSignal;
            }
            mHybrid->AddPasses(graph, constants, rasterOutput.visibility, grassOutput, hybridFrame, own, clouds,
                               marcher);
            mHybridStatus.historyResets = mHybrid->GetHistoryResets();
        }
        else
        {
            mHybrid->Invalidate();
        }
        // In a frame of the hybrid's own its passes wrote what the kernel's first vertex writes: no path is traced but
        // the water pixels' in mode B (whose light, guides and first surfaces, invalid, the water kernel writes over
        // the hybrid's: theirs is the paths' alone).
        AddPassUnless(
            hybridOwn && !waterOnly, graph, "PathTracer.Trace", rdg::PassFlags::RayTracing,
            [&](rdg::PassBuilder& b)
            {
                b.Write(target, Access::UAVCompute);
                if (marcher)
                {
                    marcher->DeclareShadowReads(b);
                }
                if (clouds)
                {
                    clouds->DeclareReads(b);
                }
                for (rdg::BufferRef buffer : {primaryHits, giReservoirs})
                {
                    if (buffer.IsValid())
                    {
                        b.Write(buffer, Access::UAVCompute);
                    }
                }
                for (rdg::TextureRef t :
                     {guides.diffuseAlbedo, guides.specularAlbedo, guides.normalRoughness, guides.viewDepth,
                      guides.motionVectors, emissionGuide, diffuseSignal, specularSignal, kernelAirLight})
                {
                    if (t.IsValid())
                    {
                        b.Write(t, Access::UAVCompute);
                    }
                }
                if (raster)
                {
                    PrimaryRaster::DeclareReads(b, rasterOutput);
                    Grass::DeclareReads(b, grassOutput);
                }
                if (waterCamera.IsValid())
                {
                    b.Read(waterCamera, Access::SRVCompute);
                }
                if (waterBranches.IsValid())
                {
                    b.Write(waterBranches, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx) mutable
            {
                constants.accumulation = ctx.UAV(target);
                if (waterCamera.IsValid())
                {
                    constants.waterCamera = ctx.SRV(waterCamera);
                }
                if (raster)
                {
                    constants.rasterVisibility = ctx.SRV(rasterOutput.visibility);
                    if (grassOutput.records.IsValid())
                    {
                        constants.grassRecords = ctx.SRV(grassOutput.records);
                    }
                    if (rasterOutput.shadowMaps.IsValid())
                    {
                        constants.rasterShadows = ctx.SRV(rasterOutput.shadowMaps);
                    }
                }
                if (guides.diffuseAlbedo.IsValid())
                {
                    constants.diffuseAlbedo = ctx.UAV(guides.diffuseAlbedo);
                    constants.specularAlbedo = ctx.UAV(guides.specularAlbedo);
                    constants.normalRoughness = ctx.UAV(guides.normalRoughness);
                    constants.viewDepth = ctx.UAV(guides.viewDepth);
                    constants.motionVectors = ctx.UAV(guides.motionVectors);
                }
                if (emissionGuide.IsValid())
                {
                    constants.emission = ctx.UAV(emissionGuide);
                }
                if (kernelAirLight.IsValid())
                {
                    constants.airLight = ctx.UAV(kernelAirLight);
                }
                if (diffuseSignal.IsValid())
                {
                    constants.diffuseSignal = ctx.UAV(diffuseSignal);
                    constants.specularSignal = ctx.UAV(specularSignal);
                }
                if (primaryHits.IsValid())
                {
                    constants.primaryHits = ctx.UAV(primaryHits);
                }
                if (giReservoirs.IsValid())
                {
                    constants.giReservoirs = ctx.UAV(giReservoirs);
                }
                if (plainPipeline.IsValid())
                {
                    ctx.cmd.SetPipeline(plainPipeline);
                    ctx.cmd.PushConstants(&constants, sizeof(constants));
                    ctx.cmd.DispatchRays(width, height, 1);
                }
                if (waterBranches.IsValid())
                {
                    constants.waterCamera = ctx.UAV(waterBranches); // the deferring kernel reads the camera's there
                }
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&constants, sizeof(constants));
                ctx.cmd.DispatchRays(width, height, 1);
            });
        // (Mirror rays alone, which PathTracer.WaterMirror shades: none for this pass.)
        const bool mirrorsOnly = cachedMirror && !seaResolve;
        if (waterBranches.IsValid() && !mirrorsOnly)
        {
            // The reflection paths the water kernel left, one thread each (as many as it appended), their light added
            // to their pixels' samples before ReSTIR's passes add the direct light.
            const rhi::PipelineHandle branchPipeline = mWaterBranch.Get(mDevice);
            AIR_CHECK(branchPipeline.IsValid(), "PathTracer: PathTracerWaterBranch.cs did not compile");
            graph.AddPass(
                "PathTracer.WaterBranch", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    b.Write(target, Access::UAVCompute);
                    b.Read(waterBranches, Access::IndirectArgs | Access::SRVCompute);
                    if (clouds)
                    {
                        clouds->DeclareReads(b);
                    }
                },
                [=](rdg::PassContext& ctx) mutable
                {
                    gpu::TraceConstants branch = constants;
                    branch.accumulation = ctx.UAV(target);
                    branch.waterCamera = ctx.SRV(waterBranches);
                    // Its paths start beyond the camera's surface: neither the visibility buffer nor the sun's maps.
                    branch.virtualShadows = air::gpu::kInvalidIndex;
                    ctx.cmd.SetPipeline(branchPipeline);
                    ctx.cmd.PushConstants(&branch, sizeof(branch));
                    ctx.cmd.DispatchIndirect(ctx.Get(waterBranches), gpu::kWaterBranchArgsOffset);
                });
        }
        // The hybrid's light into the frame's samples (docs/architecture.md §8.34). Over the kernel's samples the sun's
        // alone, here: before the volumes' march and ReSTIR's passes. A frame of the hybrid's own takes its first
        // surface's direct light whole first, with ReSTIR DI's triangles in it (after ReSTIR's passes below, or before
        // the march, which leaves ReSTIR off), as a texture the indirect light's passes read, and their parts last.
        // The ray-traced GI and reflections (docs/architecture.md §8.35), their screen hits' light from `surfaceLight`
        // (rgb / a: its mean): mode A over the kernel's samples after ReSTIR DI, adding to them and to the signals;
        // mode B over the hybrid's direct light, returning the parts its composition adds.
        const auto indirectFrame = [&](rdg::TextureRef surfaceLight, bool parts)
        {
            TracedIndirect::Frame indirect;
            indirect.width = width;
            indirect.height = height;
            indirect.verticalFov = camera.verticalFov;
            indirect.scene.frameData = constants.frameData;
            indirect.scene.frameSlot = constants.frameSlot;
            indirect.scene.tlas = constants.tlas;
            indirect.scene.instances = constants.instances;
            indirect.scene.materials = constants.materials;
            indirect.scene.lights = constants.lights;
            indirect.scene.instanceLights = constants.instanceLights;
            indirect.scene.lightTree = constants.lightTree;
            indirect.scene.bsdfLut = constants.bsdfLut;
            indirect.scene.skyTable = constants.skyTable;
            indirect.primaryHits = primaryHits;
            indirect.accumulation = accumulation;
            indirect.surfaceLight = surfaceLight;
            indirect.airLight = airLight;
            indirect.viewDepth = guides.viewDepth;
            indirect.normalRoughness = guides.normalRoughness;
            indirect.diffuseAlbedo = guides.diffuseAlbedo;
            indirect.specularAlbedo = guides.specularAlbedo;
            indirect.emission = emissionGuide;
            indirect.diffuseSignal = parts ? rdg::TextureRef{} : diffuseSignal;
            indirect.specularSignal = parts ? rdg::TextureRef{} : specularSignal;
            indirect.denoised = lobesDenoised;
            indirect.exportParts = parts;
            indirect.emitterMis = indirectLight;
            indirect.waterMirror = parts && (waterMirror & gpu::kWaterMirrorPlain) != 0u ? target : rdg::TextureRef{};
            indirect.mirrorFilter = mMirrorFilter.get();
            indirect.clouds = cloudMarch ? mCloudMarcher.get() : nullptr;
            indirect.view = view == gpu::kDebugHybridGi         ? gpu::kIndirectViewGi
                            : view == gpu::kDebugHybridSpecular ? gpu::kIndirectViewSpecular
                            : view == gpu::kDebugHybridSources  ? gpu::kIndirectViewSources
                                                                : gpu::kIndirectViewLit;
            indirect.accumulating = mSettings.accumulate;
            indirect.resetViews = (frame.flags & gpu::kFlagReset) != 0u;
            indirect.sceneVersion = scene.version;
            indirect.origin = scene.origin;
            indirect.motionVectors = guides.motionVectors;
            indirect.exposure = frame.exposure;
            indirect.cameraMotion = CameraMotionPixels(previousCamera, camera, height);
            indirect.rayReconstruction = mSettings.rayReconstruction;
            indirect.historyValid = !historyInvalid;
            return indirect;
        };
        const auto addIndirect = [&](rdg::TextureRef surfaceLight, bool parts)
        {
            TracedIndirect::Frame indirect = indirectFrame(surfaceLight, parts);
            mMirrorFilter->SetFrame(frame.samplesPerPixel, frame.exposure, frame.camera, frame.jitter);
            if (waterRefract || cachedMirror)
            {
                // The mirror rays of the water shown so, and the camera's paths at their first vertex in clear water,
                // shaded with the cache (WaterRefract.h): their light where the water kernel wrote the pixel's (in mode
                // B the frame the hybrid composes, and the direct light the reflections' screen hits read), the paths'
                // lobes into the denoisers' signals in either mode.
                mWaterRefract->SetFrame({.mirrors = cachedMirror ? mMirrorFilter.get() : nullptr,
                                         .refracts = waterRefract,
                                         .width = width,
                                         .height = height,
                                         .paths = waterBranches,
                                         .accumulation = parts ? target : accumulation,
                                         .surfaceLight = parts ? surfaceLight : rdg::TextureRef{},
                                         .diffuseSignal = diffuseSignal,
                                         .specularSignal = specularSignal,
                                         .clouds = indirect.clouds});
                indirect.cacheUsers[0] = mWaterRefract.get();
            }
            if (const rdg::BufferRef grassSky = mHybrid->GetGrassSky(); parts && grassSky.IsValid())
            {
                mGrassIndirect->SetFrame({.width = width,
                                          .height = height,
                                          .primaryHits = primaryHits,
                                          .diffuseAlbedo = guides.diffuseAlbedo,
                                          .specularAlbedo = guides.specularAlbedo,
                                          .ground = grassOutput.ground,
                                          .sunShare = grassOutput.light,
                                          .sky = grassSky,
                                          .samples = target,
                                          .surfaceLight = surfaceLight});
                indirect.cacheUsers[1] = mGrassIndirect.get();
                indirect.asksCache = true;
            }
            TracedIndirect::Output output = mTracedIndirect->AddPasses(graph, mSettings.hybridIndirect, indirect);
            // The reuse's rays per pixel: a quarter at half the resolution (rate 4). Without the reuse, the rates 2
            // and 4 keep an interleaved history of their own.
            const u32 rate = mTracedIndirect->GetRate();
            blackboard.SetValue(slots::kSignalSampleRate,
                                mTracedIndirect->Reuses() && rate > 1u ? 1.0 / double(rate) : 1.0);
            return output;
        };
        const auto addHybridOwnLight = [&]()
        {
            if (indirectLight)
            {
                TracedIndirect::Frame light = indirectFrame(rdg::TextureRef{}, true);
                light.accumulation = target;
                light.diffuseSignal = diffuseSignal;
                mTracedIndirect->AddLightSamplePass(graph, mSettings.hybridIndirect, light);
            }
            const rdg::TextureRef directLight =
                mHybrid->AddDirectLightPass(graph, constants, target, hybridFrame, airLight);
            // Mode B: the ray-traced GI and reflections between the two, their screen hits' light from directLight; the
            // hybrid's own debug views leave them out (and their own views return no parts).
            HybridIndirect indirect{};
            if (hybridIndirect)
            {
                const TracedIndirect::Output parts = addIndirect(directLight, true);
                indirect = {parts.diffuse, parts.specular};
            }
            mHybrid->AddComposePass(graph, constants, target, directLight, indirect, diffuseSignal, specularSignal,
                                    hybridFrame);
        };
        if (hybrid && !hybridOwn)
        {
            mHybrid->AddDirectLightPass(graph, constants, target, hybridFrame);
        }
        else if (hybridOwn && march)
        {
            addHybridOwnLight();
        }

        // An auxiliary view for another feature (slots::kAuxView): a face of a cube around the camera a frame, traced
        // like the frame's first surface (its emission and direct light, the guides), at a low resolution, unjittered
        // and not exposed.
        if (mSettings.auxView && externalGi)
        {
            // The cube's six faces, then (under a sun) the view from the sun: from kAuxSunDistance away towards it,
            // narrow enough to be nearly orthographic, over auxSunExtent metres around the camera.
            const hlsl::float3 sun = frame.sky.sunDirection;
            const bool sunView = (frame.flags & gpu::kFlagFurnace) == 0u &&
                                 frame.sky.sunRadiance.x + frame.sky.sunRadiance.y + frame.sky.sunRadiance.z > 0.0f;
            const u32 face = u32(frame.frameIndex % (sunView ? 7 : 6));
            const u32 side = std::max(mSettings.auxResolution, 1u);
            renderer::Camera auxCamera = renderer::AuxViewCamera(camera.position, face);
            if (face == 6)
            {
                constexpr float kAuxSunDistance = 2000.0f;
                auxCamera.pitch = std::asin(std::clamp(-sun.y, -1.0f, 1.0f));
                auxCamera.yaw = std::atan2(sun.x, sun.z); // Forward() = -sun
                auxCamera.verticalFov = 2.0f * std::atan(mSettings.auxSunExtent / kAuxSunDistance);
                // Centred on the camera to a whole texel across the view, so that its samples stay where they were as
                // the camera moves: a reader that keeps what the views show (probe_gi's check points) took a new set of
                // the view's coarse samples every frame of a move, and the surfaces they stood for beside edges piled
                // up (docs/architecture.md §8.21).
                const float texel = 2.0f * mSettings.auxSunExtent / float(side);
                const hlsl::float3 right = auxCamera.Right();
                const hlsl::float3 up = auxCamera.Up();
                // Whole texels of the world, not of the GPU's coordinates (the render origin's steps are no whole
                // number of texels).
                const renderer::WorldPosition eye = scene.origin + camera.position;
                const double r = eye.x * double(right.x) + eye.y * double(right.y) + eye.z * double(right.z);
                const double u = eye.x * double(up.x) + eye.y * double(up.y) + eye.z * double(up.z);
                const hlsl::float3 centre = camera.position + right * float(std::round(r / texel) * texel - r) +
                                            up * float(std::round(u / texel) * texel - u);
                auxCamera.position = centre + sun * kAuxSunDistance;
            }
            gpu::FrameData aux = frame;
            aux.motionDepth = 0u; // the auxiliary cameras use a separate RG16F target
            aux.camera = ToGpu(auxCamera, 1.0f);
            aux.previousCamera = aux.camera;
            aux.jitter = {0.0f, 0.0f};
            aux.exposure = 1.0f;
            aux.flags = (frame.flags & (gpu::kFlagFurnace | gpu::kFlagNoNee | gpu::kFlagExternalGi)) | gpu::kFlagReset |
                        gpu::kFlagGuides | gpu::kFlagGlobalJitter;
            aux.width = side;
            aux.height = side;
            aux.samplesPerPixel = 1;
            aux.debugView = gpu::kDebugNone;
            aux.fireflyClamp = 0.0f;
            aux.cloudLayer = air::gpu::kInvalidIndex;
            aux.cloudDepth = air::gpu::kInvalidIndex;
            const u32 auxSlot = mFrameRingSize + slot;
            std::memcpy(&ring[auxSlot], &aux, sizeof(aux));
            auto make = [&](rhi::Format format, const char* name)
            {
                return graph.CreateTexture(
                    {.format = format,
                     .width = side,
                     .height = side,
                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                     .debugName = name});
            };
            const rdg::TextureRef auxColor = make(rhi::Format::RGBA32_FLOAT, "PathTracer.Aux.Color");
            const rdg::TextureRef auxDepth = make(rhi::Format::R32_FLOAT, "PathTracer.Aux.ViewDepth");
            const rdg::TextureRef auxNormal = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Aux.NormalRoughness");
            const rdg::TextureRef auxDiffuse = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Aux.DiffuseAlbedo");
            const rdg::TextureRef auxSpecular = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Aux.SpecularAlbedo");
            const rdg::TextureRef auxEmission = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Aux.Emission");
            const rdg::TextureRef auxMotion = make(rhi::Format::RG16_FLOAT, "PathTracer.Aux.MotionVectors");
            gpu::TraceConstants auxConstants = constants;
            auxConstants.frameSlot = auxSlot;
            const rhi::PipelineHandle auxPipeline = mUsedLayeredKernels ? mTracePipelineLayered : mTracePipeline;
            graph.AddPass(
                "PathTracer.AuxView", rdg::PassFlags::RayTracing,
                [&](rdg::PassBuilder& b)
                {
                    for (rdg::TextureRef t :
                         {auxColor, auxDepth, auxNormal, auxDiffuse, auxSpecular, auxEmission, auxMotion})
                    {
                        b.Write(t, Access::UAVCompute);
                    }
                },
                [=](rdg::PassContext& ctx) mutable
                {
                    auxConstants.accumulation = ctx.UAV(auxColor);
                    auxConstants.viewDepth = ctx.UAV(auxDepth);
                    auxConstants.normalRoughness = ctx.UAV(auxNormal);
                    auxConstants.diffuseAlbedo = ctx.UAV(auxDiffuse);
                    auxConstants.specularAlbedo = ctx.UAV(auxSpecular);
                    auxConstants.emission = ctx.UAV(auxEmission);
                    auxConstants.motionVectors = ctx.UAV(auxMotion);
                    ctx.cmd.SetPipeline(auxPipeline);
                    ctx.cmd.PushConstants(&auxConstants, sizeof(auxConstants));
                    ctx.cmd.DispatchRays(side, side, 1);
                });
            blackboard.SetValue(slots::kAuxView, double(face + 1));
            blackboard.SetValue(slots::kAuxPositionX, auxCamera.position.x);
            blackboard.SetValue(slots::kAuxPositionY, auxCamera.position.y);
            blackboard.SetValue(slots::kAuxPositionZ, auxCamera.position.z);
            blackboard.SetValue(slots::kAuxYaw, auxCamera.yaw);
            blackboard.SetValue(slots::kAuxPitch, auxCamera.pitch);
            blackboard.SetValue(slots::kAuxFov, auxCamera.verticalFov);
            blackboard.SetValue(slots::kAuxResolution, double(side));
            blackboard.SetTexture(slots::kAuxColor, auxColor);
            blackboard.SetTexture(slots::kAuxViewDepth, auxDepth);
            blackboard.SetTexture(slots::kAuxNormalRoughness, auxNormal);
            blackboard.SetTexture(slots::kAuxDiffuseAlbedo, auxDiffuse);
            blackboard.SetTexture(slots::kAuxSpecularAlbedo, auxSpecular);
            blackboard.SetTexture(slots::kAuxEmission, auxEmission);
        }

        if (march)
        {
            // What the volumes leave of the surfaces' light, for a denoiser of the surfaces.
            rdg::TextureRef surfaceTransmittance;
            if (signals)
            {
                surfaceTransmittance = graph.CreateTexture(
                    {.format = rhi::Format::R16_FLOAT,
                     .width = width,
                     .height = height,
                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                     .debugName = "PathTracer.SurfaceTransmittance"});
                blackboard.SetTexture(slots::kSurfaceTransmittance, surfaceTransmittance);
            }
            // A denoiser of the whole frame wants the guides to describe the volumes where they hide the
            // surfaces; one of the surfaces alone wants them as they are.
            const DenoiserGuides marchGuides = mSettings.transparencyGuides ? guides : DenoiserGuides{};
            VolumeMarcher::Frame marchFrame;
            marchFrame.width = width;
            marchFrame.height = height;
            marchFrame.samplesPerPixel = spp;
            marchFrame.debugView = view;
            marchFrame.reset = (frame.flags & gpu::kFlagReset) != 0u;
            marchFrame.accumulating = mSettings.accumulate;
            marchFrame.furnace = mSettings.furnace;
            // In real time the volumes' layer changes from frame to frame; a denoiser of the whole frame
            // filters it, otherwise the march does (the lit views).
            marchFrame.temporal = mSettings.volumeMarch.temporal && !mSettings.accumulate &&
                                  !mSettings.transparencyGuides &&
                                  (view == gpu::kDebugNone || view == gpu::kDebugDirect || view == gpu::kDebugIndirect);
            marchFrame.historyValid = !historyInvalid;
            mVolumeMarcher->AddPasses(graph, scene, constants, target, accumulation, marchGuides, surfaceTransmittance,
                                      marchFrame);
        }

        if (restirDi || restirGi)
        {
            gpu::ReSTIRConstants restirScene{};
            restirScene.frameData = constants.frameData;
            restirScene.frameSlot = constants.frameSlot;
            restirScene.tlas = constants.tlas;
            restirScene.instances = constants.instances;
            restirScene.materials = constants.materials;
            restirScene.lights = constants.lights;
            restirScene.instanceLights = constants.instanceLights;
            restirScene.lightTree = constants.lightTree;
            restirScene.bsdfLut = constants.bsdfLut;
            restirScene.skyTable = constants.skyTable;
            mReSTIR->AddPasses(graph, mSettings.restir, restirScene, accumulation, diffuseSignal, specularSignal,
                               view != gpu::kDebugIndirect && view != gpu::kDebugExternalGi, view != gpu::kDebugDirect,
                               layered, signals && mSettings.denoiseDirect);
        }
        if (hybridIndirect && !hybridOwn)
        {
            addIndirect(accumulation, false); // mode A: the kernel's direct light, after ReSTIR DI
        }
        if (hybridOwn && !march)
        {
            addHybridOwnLight();
        }
        if (glassPipeline.IsValid())
        {
            gpu::GlassConstants glass{};
            glass.frameData = constants.frameData;
            glass.frameSlot = constants.frameSlot;
            glass.tlas = constants.tlas;
            glass.instances = constants.instances;
            glass.materials = constants.materials;
            glass.lights = constants.lights;
            glass.instanceLights = constants.instanceLights;
            glass.lightTree = constants.lightTree;
            glass.skyTable = constants.skyTable;
            glass.bsdfLut = constants.bsdfLut;
            glass.glassView = mSettings.glassView;
            graph.AddPass(
                "PathTracer.GlassLayer", rdg::PassFlags::Compute,
                [&](rdg::PassBuilder& b)
                {
                    if (clouds)
                    {
                        clouds->DeclareReads(b);
                    }
                    for (auto texture :
                         {accumulation, guides.diffuseAlbedo, guides.specularAlbedo, guides.normalRoughness,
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
        if (fogFroxels)
        {
            FroxelFog::Frame fogFrame;
            fogFrame.width = width;
            fogFrame.height = height;
            fogFrame.scene = {.frameData = constants.frameData,
                              .frameSlot = constants.frameSlot,
                              .tlas = constants.tlas,
                              .instances = constants.instances,
                              .materials = constants.materials,
                              .lights = constants.lights,
                              .instanceLights = constants.instanceLights,
                              .lightTree = constants.lightTree,
                              .bsdfLut = constants.bsdfLut,
                              .skyTable = constants.skyTable};
            fogFrame.viewDepth = guides.viewDepth;
            fogFrame.cameraPosition = camera.position;
            fogFrame.drift = frame.fogDrift;
            fogFrame.frameIndex = frame.frameIndex;
            fogFrame.historyValid = !historyInvalid;
            fogFrame.accumulating = mSettings.accumulate;
            fogOut = mFroxelFog->AddPasses(graph, scene, mSettings.fog, fogFrame);
            resolveDepth = guides.viewDepth;
            // A denoiser of the whole frame takes the frame before the fog (as before the volumes), one of the
            // surfaces alone how much of their light comes through it.
            if (mSettings.transparencyGuides && !mSettings.accumulate && !colorBefore.IsValid())
            {
                frameSamples = accumulation;
                colorBefore = graph.CreateTexture(
                    {.format = rhi::Format::RGBA16_FLOAT,
                     .width = width,
                     .height = height,
                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                     .debugName = "PathTracer.ColorBeforeFog"});
                blackboard.SetTexture(slots::kColorBeforeTransparency, colorBefore);
            }
            if (signals)
            {
                const std::optional<rdg::TextureRef> marched = blackboard.FindTexture(slots::kSurfaceTransmittance);
                fogTransmittanceScale = marched.has_value();
                fogTransmittance = marched ? *marched
                                           : graph.CreateTexture({.format = rhi::Format::R16_FLOAT,
                                                                  .width = width,
                                                                  .height = height,
                                                                  .usage = rhi::TextureUsage::UnorderedAccess |
                                                                           rhi::TextureUsage::ShaderResource,
                                                                  .debugName = "PathTracer.SurfaceTransmittance"});
                blackboard.SetTexture(slots::kSurfaceTransmittance, fogTransmittance);
            }
        }
    }

    if (spp == 0 && mSettings.accumulate && std::strcmp(mFogMode, "froxels") == 0)
    {
        // The accumulation is complete and nothing is traced: the last traced frame's froxels over it again.
        const FroxelFog::Kept kept = mFroxelFog->AddKept(graph, width, height);
        fogOut = kept.output;
        resolveDepth = kept.viewDepth;
    }

    const rhi::PipelineHandle resolvePipeline = mResolvePipeline;
    const u32 frameData = constants.frameData;
    graph.AddPass(
        "PathTracer.Resolve", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(accumulation, Access::SRVCompute);
            b.Write(output, Access::UAVCompute);
            if (seaGuide.IsValid())
                b.Read(seaGuide, Access::SRVCompute);
            if (seaResolve)
                b.Read(seaNormal, Access::SRVCompute);
            if (mirrorSea.IsValid())
                b.Write(mirrorSea, Access::UAVCompute);
            if (resolveDepth.IsValid())
                b.Read(resolveDepth, Access::SRVCompute);
            if (colorBefore.IsValid())
            {
                b.Read(frameSamples, Access::SRVCompute);
                b.Write(colorBefore, Access::UAVCompute);
            }
            if (specularHitDistance.IsValid())
            {
                b.Read(hitSignal, Access::SRVCompute);
                b.Write(specularHitDistance, Access::UAVCompute);
            }
            if (fogOut.fog.IsValid())
            {
                b.Read(fogOut.fog, Access::SRVCompute);
                b.Read(fogOut.far, Access::SRVCompute);
                if (cloudMarch && frame.fogSunLayer != 0u && (frame.flags & gpu::kFlagGlobalJitter) != 0u)
                {
                    mCloudMarcher->DeclareReads(b);
                }
                if (fogTransmittance.IsValid())
                {
                    b.Write(fogTransmittance, Access::UAVCompute);
                }
            }
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::ResolveConstants resolve{};
            resolve.frameData = frameData;
            resolve.frameSlot = slot;
            resolve.accumulation = ctx.SRV(accumulation);
            resolve.output = ctx.UAV(output);
            resolve.terrainSea = terrainSea ? 1u : 0u;
            resolve.seaGuide = seaGuide.IsValid() ? ctx.SRV(seaGuide) : air::gpu::kInvalidIndex;
            resolve.mirrorSea = mirrorSea.IsValid() ? ctx.UAV(mirrorSea) : air::gpu::kInvalidIndex;
            resolve.surface = seaResolve              ? ctx.SRV(seaNormal)
                              : colorBefore.IsValid() ? ctx.SRV(frameSamples)
                                                      : air::gpu::kInvalidIndex;
            resolve.before = colorBefore.IsValid() ? ctx.UAV(colorBefore) : air::gpu::kInvalidIndex;
            resolve.specularSignal = specularHitDistance.IsValid() ? ctx.SRV(hitSignal) : air::gpu::kInvalidIndex;
            resolve.specularHitDistance =
                specularHitDistance.IsValid() ? ctx.UAV(specularHitDistance) : air::gpu::kInvalidIndex;
            resolve.fog = fogOut.fog.IsValid() ? ctx.SRV(fogOut.fog) : air::gpu::kInvalidIndex;
            resolve.fogFar = fogOut.fog.IsValid() ? ctx.SRV(fogOut.far) : air::gpu::kInvalidIndex;
            resolve.fogData = fogOut.data;
            resolve.fogOffset = fogOut.offset;
            resolve.fogDepth = resolveDepth.IsValid() ? ctx.SRV(resolveDepth) : air::gpu::kInvalidIndex;
            resolve.fogTransmittance = fogTransmittance.IsValid() ? ctx.UAV(fogTransmittance) : air::gpu::kInvalidIndex;
            resolve.fogTransmittanceScale = fogTransmittanceScale ? 1u : 0u;
            ctx.cmd.SetPipeline(resolvePipeline);
            ctx.cmd.PushConstants(&resolve, sizeof(resolve));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });
}

} // namespace air::pt
