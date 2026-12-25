#include "air/features/raytracing/Raytracer.h"

#include "RaytracerFrame.h"
#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/features/raytracing/Bsdf.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Transfer.h"
#include "indirect/GlassLayerShared.h"
#include "indirect/GrassIndirect.h"
#include "indirect/MirrorFilter.h"
#include "lighting/ReSTIR.h"
#include "water/WaterRefract.h"
#include "water/WaterShared.h"

#include <cstring>
#include <utility>

namespace air::pt
{

using rhi::Access;

namespace
{

// Settings whose change invalidates the accumulated image.
bool SameImage(const RaytracerSettings& a, const RaytracerSettings& b)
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
           a.waterMirror == b.waterMirror && a.seaField == b.seaField && a.seaLobe == b.seaLobe &&
           a.ripples == b.ripples && a.hybrid == b.hybrid && a.hybridIndirect == b.hybridIndirect && a.fog == b.fog;
}

} // namespace

Raytracer::Raytracer(rhi::Device& device, const RaytracerSettings& settings)
    : mDevice(device), mSettings(settings), mLastSettings(settings)
{
}

Raytracer::~Raytracer()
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
          mTracePipelineLayered, mTracePipelineGiLayered, mTracePipelineParticles, mTracePipelineWater,
          mTracePipelineGiWater, mTracePipelineWaterDefer, mTracePipelineGiWaterDefer, mResolvePipeline})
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
    raster.Initialize(directory.parent_path() / "renderer");
    const u32 count = raster.PrewarmGraphics();
    if (!count)
    {
        AIR_LOG(Error, "Raytracer", "failed to prepare visibility or shadow pipelines from {}", directory.string());
        return 0;
    }
    if (!device.GetCapabilities().meshShaders)
    {
        return count;
    }
    Grass grass(device);
    grass.Initialize(directory.parent_path() / "renderer");
    if (!grass.PrewarmGraphics())
    {
        AIR_LOG(Error, "Raytracer", "failed to prepare the grass pipeline from {}", directory.string());
        return 0;
    }
    return count + 1;
}

bool Raytracer::Initialize(const std::filesystem::path& shaderDir)
{
    if (!mDevice.GetCapabilities().rayTracing)
    {
        AIR_LOG(Error, "Raytracer", "device '{}' does not support hardware ray tracing",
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
        AIR_LOG(Info, "Raytracer", "shader execution reordering {}",
                mTracePipelineSer.IsValid() ? "available" : "unavailable (PathTracerSer.lib missing)");
    }
    // The plain kernel with coats and subsurface scattering (AIR_PT_LAYERED), created the first time a scene needs
    // them.
    mTraceLayeredDesc = trace;
    mTraceLayeredDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerLayered.lib", "");
    mTraceLayeredDesc.debugName = "PathTracer.TraceLayered";
    // The same under the shadows of the scene's particles (AIR_PT_PARTICLE_SHADE), likewise.
    mTraceParticlesDesc = trace;
    mTraceParticlesDesc.library = renderer::LoadShader(mDevice, shaderDir, "PathTracerParticles.lib", "");
    mTraceParticlesDesc.debugName = "PathTracer.TraceParticles";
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
    mGlassLayer.Load(mDevice, shaderDir, "GlassLayer.cs", "Glass.Layer", sizeof(gpu::GlassConstants));
    mWaterCamera.Load(mDevice, shaderDir, "WaterCamera.cs", "Water.Camera", sizeof(gpu::WaterCameraConstants));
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
    resolve.debugName = "Frame.Resolve";
    mResolvePipeline = mDevice.CreateComputePipeline(resolve);

    mAccumulation =
        mDevice.CreateTexture({.format = rhi::Format::RGBA32_FLOAT,
                               .width = mSettings.width,
                               .height = mSettings.height,
                               .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                               .debugName = "Frame.Accumulation"});
    mAccumulationAccess = Access::None;

    const std::span<const float> lut = GetBsdfLut();
    mBsdfLut = renderer::CreateBufferWithData(
        mDevice, {.stride = sizeof(float), .usage = rhi::BufferUsage::ShaderResource, .debugName = "Frame.BsdfLut"},
        lut.data(), lut.size_bytes());

    // Optional: without their shaders the path tracer estimates all the light itself.
    mReSTIR = std::make_unique<ReSTIR>(mDevice);
    mReSTIR->Initialize(shaderDir);
    mVolumeMarcher = std::make_unique<VolumeMarcher>(mDevice);
    mVolumeMarcher->Initialize(shaderDir.parent_path() / "renderer");
    mCloudMarcher = std::make_unique<CloudMarcher>(mDevice);
    mCloudMarcher->Initialize(shaderDir.parent_path() / "renderer");
    mFroxelFog = std::make_unique<FroxelFog>(mDevice);
    mFroxelFog->Initialize(shaderDir.parent_path() / "renderer");
    mTracedIndirect = std::make_unique<TracedIndirect>(mDevice);
    mTracedIndirect->Initialize(shaderDir);
    mWaterRefract = std::make_unique<WaterRefract>(mDevice);
    mWaterRefract->Initialize(shaderDir);
    mGrassIndirect = std::make_unique<GrassIndirect>(mDevice);
    mGrassIndirect->Initialize(shaderDir);
    mMirrorFilter = std::make_unique<MirrorFilter>(mDevice);
    mMirrorFilter->Initialize(shaderDir);
    mRaster = std::make_unique<PrimaryRaster>(mDevice);
    mRaster->Initialize(shaderDir.parent_path() / "renderer");
    mGrass = std::make_unique<Grass>(mDevice);
    mGrass->Initialize(shaderDir.parent_path() / "renderer");
    mSunShadows = std::make_unique<VirtualShadowMaps>(mDevice);
    mSunShadows->Initialize(shaderDir.parent_path() / "renderer");
    mHybrid = std::make_unique<HybridDirect>(mDevice);
    mHybrid->Initialize(shaderDir);

    mFrameRingSize = mDevice.GetFramesInFlight() + 1;
    // Per frame in flight the frame's data, then the auxiliary view's (slots::kAuxView).
    mFrameRing = mDevice.CreateBuffer({.size = 2 * mFrameRingSize * sizeof(gpu::FrameData),
                                       .stride = sizeof(gpu::FrameData),
                                       .usage = rhi::BufferUsage::ShaderResource,
                                       .memory = rhi::MemoryLocation::DeviceLocalHost,
                                       .debugName = "Frame.Data"});

    return mTracePipeline.IsValid() && mResolvePipeline.IsValid() && mAccumulation.IsValid() && mBsdfLut.IsValid() &&
           mFrameRing.IsValid();
}

u32 Raytracer::GetHybridIndirectRate() const
{
    return mTracedIndirect ? mTracedIndirect->GetRate() : 0u;
}

bool Raytracer::UsesHybridIndirectReuse() const
{
    return mTracedIndirect && mTracedIndirect->Reuses();
}

u32 Raytracer::GetHybridIndirectReuseHistory() const
{
    return mTracedIndirect ? mTracedIndirect->GetReuseHistory() : 0u;
}

u32 Raytracer::GetFogFroxels(u32 axis) const
{
    if (!mFroxelFog || std::strcmp(mFogMode, "froxels") != 0)
    {
        return 0;
    }
    const FroxelFog::Stats& s = mFroxelFog->GetStats();
    return axis == 0 ? s.gridX : axis == 1 ? s.gridY : s.gridZ;
}

u32 Raytracer::GetFogLights() const
{
    return mFroxelFog && std::strcmp(mFogMode, "froxels") == 0 ? mFroxelFog->GetStats().lights : 0u;
}

u32 Raytracer::GetVolumeMarchLights() const
{
    return mVolumeMarcher ? mVolumeMarcher->GetLightCount() : 0u;
}

VirtualShadowStats Raytracer::GetVirtualShadowStats() const
{
    const VirtualShadowStats hybrid = mSunShadows ? mSunShadows->GetStats() : VirtualShadowStats{};
    return hybrid.active || !mRaster ? hybrid : mRaster->GetVirtualShadowStats();
}

const char* Raytracer::GetHybridUnsupportedReason() const
{
    const rhi::DeviceCaps& caps = mDevice.GetCapabilities();
    return !caps.rayTracing                                      ? "no ray queries"
           : !caps.meshShaders                                   ? "no mesh shaders"
           : !mRaster || !mRaster->IsAvailable()                 ? "the rasterized first surface's shaders are missing"
           : !mHybrid || !mHybrid->IsAvailable()                 ? "the direct light's shaders are missing"
           : !mTracedIndirect || !mTracedIndirect->IsAvailable() ? "the traced GI's shaders are missing"
                                                                 : "";
}

void Raytracer::ResetAccumulation()
{
    mResetPending = true;
    mAccumulatedSamples = 0;
    mParticlesServed = false;
}

void Raytracer::ResetSampling(u32 firstFrameIndex)
{
    ResetAccumulation();
    mSamplingFrameIndex = firstFrameIndex;
    mLastCamera.reset(); // the next frame publishes a history reset to temporal consumers
}

bool Raytracer::UsesCloudNeuralSegments() const
{
    return mUsedCloudMarch && mCloudMarcher && mCloudMarcher->UsedNeuralSegments();
}

void Raytracer::AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Camera& camera,
                          renderer::Blackboard& blackboard, rdg::TextureRef output)
{
    AIR_CHECK(mAccumulation.IsValid(), "Raytracer::AddPasses before Initialize()");
    Frame frame{.graph = graph, .scene = scene, .camera = camera, .blackboard = blackboard, .output = output};
    const FramePlan& plan = frame.plan;

    BeginFrame(frame);
    PlanFrame(frame);
    FillFrameData(frame);
    AddRasterPasses(frame);
    UploadFrameData(frame);

    // The accumulation buffer persists across frames: import it and remember the state it ends in.
    const Access endAccess = Access::SRVCompute;
    frame.accumulation = graph.ImportTexture(mAccumulation, mAccumulationAccess, endAccess);
    mAccumulationAccess = endAccess;

    if (plan.spp > 0)
    {
        mResetPending = false;
        mAccumulatedSamples += plan.spp;
        mParticlesServed = mParticlesServed || (mSettings.particles && mSettings.guides);
        AddLightPasses(frame);
    }
    else
    {
        // The accumulation is complete and nothing is traced: the last traced frame's froxels over it again, and its
        // clouds' maps for what is drawn over it.
        if (std::strcmp(mFogMode, "froxels") == 0)
        {
            const FroxelFog::Kept kept = mFroxelFog->AddKept(graph, mSettings.width, mSettings.height);
            frame.resolve.fog = kept.output;
            frame.resolve.depth = kept.viewDepth;
        }
        if (plan.cloudMarch && mSettings.particles && mCloudMarcher->AddKept(graph, frame.data.clouds))
        {
            PublishClouds(frame);
        }
    }
    if (frame.resolve.fog.fog.IsValid())
    {
        PublishFog(frame);
    }
    AddResolvePass(frame);
}

// The fog's froxels and the clouds' maps, for what other features draw over the frame.
void Raytracer::PublishFog(Frame& frame)
{
    namespace slots = renderer::slots;
    const FroxelFog::Output& fog = frame.resolve.fog;
    frame.blackboard.SetTexture(slots::kFogVolume, fog.fog);
    frame.blackboard.SetValue(slots::kFogSlices, double(fog.slices));
    frame.blackboard.SetValue(slots::kFogNear, fog.nearDepth);
    frame.blackboard.SetValue(slots::kFogFar, fog.farDepth);
    frame.blackboard.SetValue(slots::kFogWidth, fog.width);
    frame.blackboard.SetValue(slots::kFogHeight, fog.height);
}

void Raytracer::PublishClouds(Frame& frame)
{
    namespace slots = renderer::slots;
    const rdg::UploadAllocator::Allocation data = frame.graph.AllocateUpload(sizeof(frame.data.clouds), 16);
    std::memcpy(data.cpu, &frame.data.clouds, sizeof(frame.data.clouds));
    frame.blackboard.SetTexture(slots::kCloudShadowMap, mCloudMarcher->ShadowMap());
    frame.blackboard.SetTexture(slots::kCloudSkyMap, mCloudMarcher->SkyMap());
    frame.blackboard.SetValue(slots::kCloudData, data.srv);
    frame.blackboard.SetValue(slots::kCloudDataOffset, double(data.offset));
}

// What changed since the frame before: which histories hold, and whether the accumulated image does.
void Raytracer::BeginFrame(Frame& frame)
{
    namespace slots = renderer::slots;
    const renderer::GpuScene& scene = frame.scene;
    const renderer::Camera& camera = frame.camera;
    renderer::Blackboard& blackboard = frame.blackboard;
    if (mLastCamera)
    {
        renderer::FollowOrigin(*mLastCamera, mLastOrigin, scene.origin);
    }
    mLastOrigin = scene.origin;
    const bool cameraChanged = !mLastCamera || !(*mLastCamera == camera);
    frame.historyInvalid = !mLastCamera || mLastCamera->cuts != camera.cuts || scene.version != mLastSceneVersion ||
                           !SameImage(mSettings, mLastSettings);
    // Clustered meshes streaming (their level of detail) and the dynamics moving instances restart an accumulated
    // image, not the reuse of earlier frames (GpuScene::geometryVersion, motionVersion: motion vectors follow them).
    frame.cutChanged = scene.geometryVersion != mLastGeometryVersion;
    // (and the gas volumes stepping, GpuScene::gasVersion: the fog they make moved)
    const bool geometryChanged =
        frame.cutChanged || scene.motionVersion != mLastMotionVersion || scene.gasVersion != mLastGasVersion;
    mLastGeometryVersion = scene.geometryVersion;
    mLastMotionVersion = scene.motionVersion;
    mLastGasVersion = scene.gasVersion;
    // Once complete the image gives no view depth any more: particles drawn over it from then on have none.
    const bool depthMissing = mSettings.particles && mSettings.guides && !mParticlesServed && IsConverged();
    if (cameraChanged || frame.historyInvalid || geometryChanged || !mSettings.accumulate || depthMissing)
    {
        ResetAccumulation();
    }
    frame.previousCamera = mLastCamera.value_or(camera);
    mLastCamera = camera;
    mLastSceneVersion = scene.version;
    mLastSettings = mSettings;
    blackboard.SetValue(slots::kHistoryReset, frame.historyInvalid ? 1.0 : 0.0);
    blackboard.SetValue(slots::kOutputIsDisplay, IsDisplayDebugView(mSettings.debugView) ? 1.0 : 0.0);
    blackboard.SetValue(slots::kRealTime, mSettings.accumulate ? 0.0 : 1.0);
    blackboard.SetValue(slots::kSignalSampleRate, 1.0); // AddIndirect says otherwise
    blackboard.SetValue(slots::kExternalGi, mSettings.externalGi ? 1.0 : 0.0);
}

// The passes of a frame that traces, in the order they light it.
void Raytracer::AddLightPasses(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    rdg::RenderGraph& graph = frame.graph;

    CreateTargets(frame);
    ChooseKernel(frame);
    if (mUsedWaterKernels)
    {
        AddWaterCameraPass(frame);
    }
    ChooseSamples(frame);

    // What the light on its way to the surfaces reads: the volumes' shadow maps, the clouds' maps.
    frame.marcher = plan.march ? mVolumeMarcher.get() : nullptr;
    frame.clouds = plan.cloudMarch ? mCloudMarcher.get() : nullptr;
    if (frame.clouds)
    {
        frame.clouds->AddPasses(graph, frame.scene, mSettings.cloudMarch, frame.constants.frameData,
                                frame.constants.frameSlot, frame.constants.skyTable, frame.data.frameIndex);
        if (mSettings.particles)
        {
            PublishClouds(frame);
        }
    }

    // The first surface: the hybrid's passes, the kernel, or (its water) both.
    if (plan.hybrid)
    {
        AddHybridDirect(frame);
    }
    else
    {
        mHybrid->Invalidate();
    }
    if (!plan.hybridOwn || plan.waterOnly)
    {
        AddTracePass(frame);
    }
    // (Mirror rays alone, which Water.Mirror shades: none for this pass.)
    const bool mirrorsOnly = plan.cachedMirror && !plan.seaResolve;
    if (frame.waterBranches.IsValid() && !mirrorsOnly)
    {
        AddWaterBranchPass(frame);
    }
    // The hybrid's light into the frame's samples (docs/architecture.md §8.34): over the kernel's samples the sun's
    // alone, before the volumes' march and ReSTIR's passes; in a frame of its own all of it, after ReSTIR's passes or
    // before the march (which leaves ReSTIR off).
    if (plan.hybrid && !plan.hybridOwn)
    {
        mHybrid->AddDirectLightPass(graph, frame.constants, frame.samples, frame.hybrid);
    }
    else if (plan.hybridOwn && plan.march)
    {
        AddHybridOwnLight(frame);
    }

    if (mSettings.auxView && plan.externalGi)
    {
        AddAuxView(frame);
    }
    if (plan.march)
    {
        AddVolumeMarch(frame);
    }
    if (plan.restirDi || plan.restirGi)
    {
        AddReSTIR(frame);
    }
    if (plan.hybridIndirect && !plan.hybridOwn)
    {
        AddIndirect(frame, frame.accumulation, false); // mode A: the kernel's direct light, after ReSTIR DI
    }
    if (plan.hybridOwn && !plan.march)
    {
        AddHybridOwnLight(frame);
    }
    if (plan.glassPipeline.IsValid())
    {
        AddGlassLayer(frame);
    }
    if (plan.fogFroxels)
    {
        AddFog(frame);
    }
}

} // namespace air::pt
