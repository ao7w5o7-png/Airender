#include "RaytracerFrame.h"
#include "air/core/Assert.h"
#include "lighting/ReSTIR.h"
#include "lighting/ReSTIRShared.h"
#include "water/WaterShared.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace air::pt
{

using rhi::Access;

namespace
{

// A pass's kernel, asked for by the first frame that has the pass.
rhi::PipelineHandle Created(rhi::Device& device, renderer::LazyRayTracingPipeline& kernel)
{
    const rhi::PipelineHandle pipeline = kernel.Get(device);
    AIR_CHECK(pipeline.IsValid(), "Raytracer: a trace kernel's library is missing (see the log)");
    return pipeline;
}

} // namespace

// The targets the first surface is written into: the guides, the lobes' signals, and what the passes after it read.
void Raytracer::CreateTargets(Frame& frame)
{
    if (mSettings.guides)
    {
        CreateGuides(frame);
    }
    if (frame.plan.signals)
    {
        CreateSignals(frame);
    }

    namespace slots = renderer::slots;
    const FramePlan& plan = frame.plan;
    rdg::RenderGraph& graph = frame.graph;
    if (plan.restirDi || plan.restirGi)
    {
        const ReSTIR::TraceOutputs restir = mReSTIR->BeginFrame(graph, mSettings.width, mSettings.height,
                                                                !frame.historyInvalid, plan.restirDi, plan.restirGi);
        frame.primaryHits = restir.primaryHits;
        frame.giReservoirs = restir.giReservoirs;
    }
    if (plan.hybridIndirect && !frame.primaryHits.IsValid())
    {
        frame.primaryHits =
            graph.CreateBuffer({.size = u64(mSettings.width) * mSettings.height * sizeof(gpu::PrimaryHit),
                                .stride = sizeof(gpu::PrimaryHit),
                                .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                .debugName = "Indirect.PrimaryHits"});
    }
    // The air's light the samples take where the air is lit, for the reflections' hits, which take it out of the
    // frame's light again (raytracing.airShadows, docs/architecture.md §8.9).
    frame.airShadows = (frame.data.flags & gpu::kFlagAirShadows) != 0u && frame.data.sky.aerialDistance > 0.0f;
    if (frame.airShadows && (plan.hybridIndirect || mSettings.airLightGuide) && plan.view == gpu::kDebugNone)
    {
        frame.airLight =
            CreateTarget(graph, rhi::Format::RGBA16_FLOAT, mSettings.width, mSettings.height, "Frame.AirLight");
        if (mSettings.airLightGuide)
        {
            frame.blackboard.SetTexture(slots::kAirLight, frame.airLight);
        }
    }
}

void Raytracer::CreateGuides(Frame& frame)
{
    namespace slots = renderer::slots;
    const FramePlan& plan = frame.plan;
    renderer::Blackboard& blackboard = frame.blackboard;
    DenoiserGuides& guides = frame.guides;
    const auto make = [&](rhi::Format format, const char* name)
    { return CreateTarget(frame.graph, format, mSettings.width, mSettings.height, name); };
    guides.diffuseAlbedo = make(rhi::Format::RGBA16_FLOAT, "Frame.DiffuseAlbedo");
    guides.specularAlbedo = make(rhi::Format::RGBA16_FLOAT, "Frame.SpecularAlbedo");
    guides.normalRoughness = make(rhi::Format::RGBA16_FLOAT, "Frame.NormalRoughness");
    // (copied by what draws over an accumulated image, whose later frames trace no guides)
    guides.viewDepth = frame.graph.CreateTexture(
        {.format = rhi::Format::R32_FLOAT,
         .width = mSettings.width,
         .height = mSettings.height,
         .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource | rhi::TextureUsage::CopySrc,
         .debugName = "Frame.ViewDepth"});
    const auto motionFormat = mSettings.motionDepth ? rhi::Format::RGBA16_FLOAT : rhi::Format::RG16_FLOAT;
    guides.motionVectors = make(motionFormat, "Frame.MotionVectors");
    blackboard.SetValue(slots::kMotionDepth, mSettings.motionDepth ? 1.0 : 0.0);
    blackboard.SetValue(slots::kSeaMotion, mSettings.motionDepth && plan.seaResolve ? 1.0 : 0.0);
    const bool thin = frame.data.grass.enabled != 0 || mGrass->HasSwayingPlants(frame.scene);
    blackboard.SetValue(slots::kThinMotion, mSettings.motionDepth && thin ? 1.0 : 0.0);
    blackboard.SetTexture(slots::kDiffuseAlbedo, guides.diffuseAlbedo);
    blackboard.SetTexture(slots::kSpecularAlbedo, guides.specularAlbedo);
    blackboard.SetTexture(slots::kNormalRoughness, guides.normalRoughness);
    blackboard.SetTexture(slots::kViewDepth, guides.viewDepth);
    blackboard.SetTexture(slots::kMotionVectors, guides.motionVectors);
    if (plan.seaResolve || plan.separateSea)
        frame.resolve.seaGuide = guides.diffuseAlbedo;
    if (plan.seaResolve)
        frame.resolve.seaNormal = guides.normalRoughness;
    if (plan.separateSea)
    {
        frame.resolve.depth = guides.viewDepth;
        frame.resolve.mirrorSea = make(rhi::Format::RGBA16_FLOAT, "Water.MirrorSeaLayer");
        blackboard.SetTexture(slots::kMirrorSea, frame.resolve.mirrorSea);
    }
    if (mSettings.emissionGuide)
    {
        frame.emission = make(rhi::Format::RGBA16_FLOAT, "Frame.Emission");
        blackboard.SetTexture(slots::kEmission, frame.emission);
    }
}

void Raytracer::CreateSignals(Frame& frame)
{
    namespace slots = renderer::slots;
    renderer::Blackboard& blackboard = frame.blackboard;
    const auto make = [&](rhi::Format format, const char* name)
    { return CreateTarget(frame.graph, format, mSettings.width, mSettings.height, name); };
    frame.diffuseSignal = make(rhi::Format::RGBA16_FLOAT, "Frame.DiffuseSignal");
    frame.specularSignal = make(rhi::Format::RGBA16_FLOAT, "Frame.SpecularSignal");
    blackboard.SetTexture(slots::kDiffuseSignal, frame.diffuseSignal);
    blackboard.SetTexture(slots::kSpecularSignal, frame.specularSignal);
    if (mSettings.specularHitDistance && frame.plan.view == gpu::kDebugNone)
    {
        frame.resolve.hitSignal = frame.specularSignal;
        frame.resolve.specularHitDistance = make(rhi::Format::R16_FLOAT, "Frame.SpecularHitDistance");
        blackboard.SetTexture(slots::kSpecularHitDistance, frame.resolve.specularHitDistance);
    }
}

// The kernel for paths without volumes, water and ReSTIR GI: the one that asks for the shadows of the scene's particles
// while there are any. (Of the others those for volumes ask too, and PathTracerWater.hlsl.)
Raytracer::Kernel& Raytracer::PathKernel(const Frame& frame)
{
    if (frame.data.particleShade != air::gpu::kInvalidIndex && mTraceParticles.IsAvailable())
    {
        return mTraceParticles;
    }
    return mUsedLayeredKernels ? mTraceLayered : mTrace;
}

// The kernel that traces this frame's paths. A frame of the hybrid's own traces none but the water's.
void Raytracer::ChooseKernel(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    const bool reorder = mSettings.shaderExecutionReordering && mTraceSer.IsAvailable() && !mUsedLayeredKernels &&
                         !mUsedWaterKernels && frame.data.particleShade == air::gpu::kInvalidIndex;
    if (!plan.hybridOwn)
    {
        frame.kernel = plan.panes      ? &PathKernel(frame)
                       : plan.restirGi ? (mUsedLayeredKernels ? &mTraceGiLayered : &mTraceGi)
                       : plan.march    ? &mTraceVolumeShadows
                       : plan.volume && mTraceVolume.IsAvailable() ? &mTraceVolume
                       : reorder                                   ? &mTraceSer
                                                                   : &PathKernel(frame);
    }
    mUsedReordering = reorder && frame.kernel == &mTraceSer;
    if (!mUsedWaterKernels)
    {
        return;
    }
    // kFlagWaterPixels: the plain kernel first, for the pixels whose camera ray meets no water.
    if ((frame.data.flags & gpu::kFlagWaterPixels) != 0u && !plan.waterOnly)
    {
        frame.plainKernel = frame.kernel;
    }
    if (plan.deferWater)
    {
        frame.kernel = plan.restirGi ? &mTraceGiWaterDefer : &mTraceWaterDefer;
    }
    else
    {
        frame.kernel = plan.restirGi ? &mTraceGiWater : &mTraceWater;
    }
}

// The water the camera is in for the water kernels: one thread before the trace (WaterCamera.hlsl).
void Raytracer::AddWaterCameraPass(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    rdg::RenderGraph& graph = frame.graph;
    rdg::BufferRef waterBranches;
    if (plan.deferWater)
    {
        // With kFlagWaterRefract the vertices in the water follow the reflection paths.
        const u64 pixels = u64(mSettings.width) * mSettings.height;
        waterBranches = graph.CreateBuffer(
            {.size = gpu::kWaterBranchesOffset + pixels * gpu::kWaterBranchSize +
                     (plan.waterRefract ? pixels * gpu::kWaterRefractSize : 0),
             .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource | rhi::BufferUsage::Indirect,
             .debugName = "PathTracer.WaterBranches"});
    }
    AIR_CHECK(!plan.waterRefract || waterBranches.IsValid(),
              "Raytracer: kFlagWaterRefract without the water kernel that appends its vertices");
    const rdg::BufferRef waterCamera =
        graph.CreateBuffer({.size = 16,
                            .stride = sizeof(u32),
                            .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                            .debugName = "Water.Camera"});
    gpu::WaterCameraConstants water{};
    SetScene(water, frame.constants);
    water.textureSets = frame.data.textureSets;
    water.branches = air::gpu::kInvalidIndex;
    const rhi::PipelineHandle waterPipeline = mWaterCamera.Get(mDevice);
    AIR_CHECK(waterPipeline.IsValid(), "Raytracer: WaterCamera.cs did not compile");
    graph.AddPass(
        "Water.Camera", rdg::PassFlags::Compute,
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
    frame.waterCamera = waterCamera;
    frame.waterBranches = waterBranches;
}

// Under real-time volumes the trace writes the frame's samples into a texture of its own, and the march accumulates.
void Raytracer::ChooseSamples(Frame& frame)
{
    namespace slots = renderer::slots;
    frame.samples = frame.accumulation;
    if (!frame.plan.march)
    {
        return;
    }
    frame.samples =
        CreateTarget(frame.graph, rhi::Format::RGBA32_FLOAT, mSettings.width, mSettings.height, "Frame.Samples");
    if (mSettings.transparencyGuides && !mSettings.accumulate)
    {
        // (The format is sceneColor's: the denoiser compares the two.)
        frame.resolve.samples = frame.samples;
        frame.resolve.before = CreateTarget(frame.graph, rhi::Format::RGBA16_FLOAT, mSettings.width, mSettings.height,
                                            "Frame.ColorBeforeVolumes");
        frame.blackboard.SetTexture(slots::kColorBeforeTransparency, frame.resolve.before);
    }
}

// The kernel's dispatch. In a frame of the hybrid's own its passes wrote what the kernel's first vertex writes: no path
// is traced but the water pixels' in mode B (whose light, guides and first surfaces, invalid, the water kernel writes
// over the hybrid's: theirs is the paths' alone).
void Raytracer::AddTracePass(Frame& frame)
{
    const u32 width = mSettings.width;
    const u32 height = mSettings.height;
    const bool raster = frame.plan.raster;
    const PrimaryRaster::Output rasterOutput = frame.raster;
    const Grass::Output grassOutput = frame.grass;
    const rdg::TextureRef target = frame.samples;
    const DenoiserGuides guides = frame.guides;
    const rdg::TextureRef emissionGuide = frame.emission;
    const rdg::TextureRef diffuseSignal = frame.diffuseSignal;
    const rdg::TextureRef specularSignal = frame.specularSignal;
    const rdg::BufferRef primaryHits = frame.primaryHits;
    const rdg::BufferRef giReservoirs = frame.giReservoirs;
    const rdg::BufferRef waterCamera = frame.waterCamera;
    const rdg::BufferRef waterBranches = frame.waterBranches;
    const rhi::PipelineHandle pipeline = Created(mDevice, *frame.kernel);
    const rhi::PipelineHandle plainPipeline =
        frame.plainKernel ? Created(mDevice, *frame.plainKernel) : rhi::PipelineHandle{};
    mLastKernels = {frame.kernel, frame.plainKernel};
    // In a frame of the hybrid's own Hybrid.DirectLight writes it, every pixel (the water kernel's: from the
    // tables).
    const rdg::TextureRef kernelAirLight = frame.plan.hybridOwn ? rdg::TextureRef{} : frame.airLight;
    frame.graph.AddPass(
        "PathTracer.Trace", rdg::PassFlags::RayTracing,
        [&](rdg::PassBuilder& b)
        {
            b.Write(target, Access::UAVCompute);
            if (frame.marcher)
            {
                frame.marcher->DeclareShadowReads(b);
            }
            if (frame.clouds)
            {
                frame.clouds->DeclareReads(b);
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
        [=, constants = frame.constants](rdg::PassContext& ctx) mutable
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
}

// The reflection paths the water kernel left, one thread each (as many as it appended), their light added to their
// pixels' samples before ReSTIR's passes add the direct light.
void Raytracer::AddWaterBranchPass(Frame& frame)
{
    const rdg::TextureRef target = frame.samples;
    const rdg::BufferRef waterBranches = frame.waterBranches;
    const CloudMarcher* clouds = frame.clouds;
    const rhi::PipelineHandle branchPipeline = mWaterBranch.Get(mDevice);
    AIR_CHECK(branchPipeline.IsValid(), "Raytracer: PathTracerWaterBranch.cs did not compile");
    frame.graph.AddPass(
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
        [=, branch = frame.constants](rdg::PassContext& ctx) mutable
        {
            branch.accumulation = ctx.UAV(target);
            branch.waterCamera = ctx.SRV(waterBranches);
            // Its paths start beyond the camera's surface: neither the visibility buffer nor the sun's maps.
            branch.virtualShadows = air::gpu::kInvalidIndex;
            ctx.cmd.SetPipeline(branchPipeline);
            ctx.cmd.PushConstants(&branch, sizeof(branch));
            ctx.cmd.DispatchIndirect(ctx.Get(waterBranches), gpu::kWaterBranchArgsOffset);
        });
}

// An auxiliary view for another feature (slots::kAuxView): a face of a cube around the camera a frame, traced like the
// frame's first surface (its emission and direct light, the guides), at a low resolution, unjittered and not exposed.
void Raytracer::AddAuxView(Frame& frame)
{
    namespace slots = renderer::slots;
    const renderer::GpuScene& scene = frame.scene;
    const renderer::Camera& camera = frame.camera;
    renderer::Blackboard& blackboard = frame.blackboard;
    // The cube's six faces, then (under a sun) the view from the sun: from kAuxSunDistance away towards it,
    // narrow enough to be nearly orthographic, over auxSunExtent metres around the camera.
    const hlsl::float3 sun = frame.data.sky.sunDirection;
    const bool sunView =
        (frame.data.flags & gpu::kFlagFurnace) == 0u &&
        frame.data.sky.sunRadiance.x + frame.data.sky.sunRadiance.y + frame.data.sky.sunRadiance.z > 0.0f;
    const u32 face = u32(frame.data.frameIndex % (sunView ? 7 : 6));
    const u32 side = std::max(mSettings.auxResolution, 1u);
    renderer::Camera auxCamera = renderer::AuxViewCamera(camera.position, face);
    if (face == 6)
    {
        constexpr float kAuxSunDistance = 2000.0f;
        auxCamera.pitch = std::asin(std::clamp(-sun.y, -1.0f, 1.0f));
        auxCamera.yaw = std::atan2(sun.x, sun.z); // Forward() = -sun
        auxCamera.verticalFov = 2.0f * std::atan(mSettings.auxSunExtent / kAuxSunDistance);
        // Centred on the camera to a whole texel across the view, so that its samples stay where they were as
        // the camera moves: a reader that keeps what the views show (probegi's check points) took a new set of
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
    gpu::FrameData aux = frame.data;
    aux.motionDepth = 0u; // the auxiliary cameras use a separate RG16F target
    aux.camera = ToGpu(auxCamera, 1.0f);
    aux.previousCamera = aux.camera;
    aux.jitter = {0.0f, 0.0f};
    aux.exposure = 1.0f;
    aux.flags = (frame.data.flags & (gpu::kFlagFurnace | gpu::kFlagNoNee | gpu::kFlagExternalGi)) | gpu::kFlagReset |
                gpu::kFlagGuides | gpu::kFlagGlobalJitter;
    aux.width = side;
    aux.height = side;
    aux.samplesPerPixel = 1;
    aux.debugView = gpu::kDebugNone;
    aux.fireflyClamp = 0.0f;
    aux.cloudLayer = air::gpu::kInvalidIndex;
    aux.cloudDepth = air::gpu::kInvalidIndex;
    const u32 auxSlot = mFrameRingSize + frame.slot;
    std::memcpy(&frame.ring[auxSlot], &aux, sizeof(aux));
    const auto make = [&](rhi::Format format, const char* name)
    { return CreateTarget(frame.graph, format, side, side, name); };
    const rdg::TextureRef auxColor = make(rhi::Format::RGBA32_FLOAT, "PathTracer.Aux.Color");
    const rdg::TextureRef auxDepth = make(rhi::Format::R32_FLOAT, "PathTracer.Aux.ViewDepth");
    const rdg::TextureRef auxNormal = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Aux.NormalRoughness");
    const rdg::TextureRef auxDiffuse = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Aux.DiffuseAlbedo");
    const rdg::TextureRef auxSpecular = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Aux.SpecularAlbedo");
    const rdg::TextureRef auxEmission = make(rhi::Format::RGBA16_FLOAT, "PathTracer.Aux.Emission");
    const rdg::TextureRef auxMotion = make(rhi::Format::RG16_FLOAT, "PathTracer.Aux.MotionVectors");
    gpu::TraceConstants auxConstants = frame.constants;
    auxConstants.frameSlot = auxSlot;
    Kernel& auxKernel = PathKernel(frame);
    const rhi::PipelineHandle auxPipeline = Created(mDevice, auxKernel.IsAvailable() ? auxKernel : mTrace);
    frame.graph.AddPass(
        "PathTracer.AuxView", rdg::PassFlags::RayTracing,
        [&](rdg::PassBuilder& b)
        {
            for (rdg::TextureRef t : {auxColor, auxDepth, auxNormal, auxDiffuse, auxSpecular, auxEmission, auxMotion})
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

// The volumes' march over the frame's samples, which accumulates.
void Raytracer::AddVolumeMarch(Frame& frame)
{
    namespace slots = renderer::slots;
    const FramePlan& plan = frame.plan;
    // What the volumes leave of the surfaces' light, for a denoiser of the surfaces.
    rdg::TextureRef surfaceTransmittance;
    if (plan.signals)
    {
        surfaceTransmittance = CreateTarget(frame.graph, rhi::Format::R16_FLOAT, mSettings.width, mSettings.height,
                                            "Frame.SurfaceTransmittance");
        frame.blackboard.SetTexture(slots::kSurfaceTransmittance, surfaceTransmittance);
    }
    // A denoiser of the whole frame wants the guides to describe the volumes where they hide the
    // surfaces; one of the surfaces alone wants them as they are.
    const DenoiserGuides marchGuides = mSettings.transparencyGuides ? frame.guides : DenoiserGuides{};
    VolumeMarcher::Frame marchFrame;
    marchFrame.width = mSettings.width;
    marchFrame.height = mSettings.height;
    marchFrame.samplesPerPixel = plan.spp;
    marchFrame.debugView = plan.view;
    marchFrame.reset = (frame.data.flags & gpu::kFlagReset) != 0u;
    marchFrame.accumulating = mSettings.accumulate;
    marchFrame.furnace = mSettings.furnace;
    // In real time the volumes' layer changes from frame to frame; a denoiser of the whole frame
    // filters it, otherwise the march does (the lit views).
    marchFrame.temporal =
        mSettings.volumeMarch.temporal && !mSettings.accumulate && !mSettings.transparencyGuides &&
        (plan.view == gpu::kDebugNone || plan.view == gpu::kDebugDirect || plan.view == gpu::kDebugIndirect);
    marchFrame.historyValid = !frame.historyInvalid;
    mVolumeMarcher->AddPasses(frame.graph, frame.scene, frame.constants, frame.samples, frame.accumulation, marchGuides,
                              surfaceTransmittance, marchFrame);
}

void Raytracer::AddReSTIR(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    gpu::ReSTIRConstants restirScene{};
    SetScene(restirScene, frame.constants);
    mReSTIR->AddPasses(frame.graph, mSettings.restir, restirScene, frame.accumulation, frame.diffuseSignal,
                       frame.specularSignal, plan.view != gpu::kDebugIndirect && plan.view != gpu::kDebugExternalGi,
                       plan.view != gpu::kDebugDirect, plan.layered, plan.signals && mSettings.denoiseDirect);
}

// The fog's froxels, which Frame.Resolve lays over the frame.
void Raytracer::AddFog(Frame& frame)
{
    namespace slots = renderer::slots;
    renderer::Blackboard& blackboard = frame.blackboard;
    FroxelFog::Frame fogFrame;
    fogFrame.width = mSettings.width;
    fogFrame.height = mSettings.height;
    SetScene(fogFrame.scene, frame.constants);
    fogFrame.viewDepth = frame.guides.viewDepth;
    fogFrame.cameraPosition = frame.camera.position;
    fogFrame.drift = frame.data.fogDrift;
    fogFrame.frameIndex = frame.data.frameIndex;
    fogFrame.historyValid = !frame.historyInvalid;
    fogFrame.accumulating = mSettings.accumulate;
    frame.resolve.fog = mFroxelFog->AddPasses(frame.graph, frame.scene, mSettings.fog, fogFrame);
    frame.resolve.depth = frame.guides.viewDepth;
    // A denoiser of the whole frame takes the frame before the fog (as before the volumes), one of the
    // surfaces alone how much of their light comes through it.
    if (mSettings.transparencyGuides && !mSettings.accumulate && !frame.resolve.before.IsValid())
    {
        frame.resolve.samples = frame.accumulation;
        frame.resolve.before = CreateTarget(frame.graph, rhi::Format::RGBA16_FLOAT, mSettings.width, mSettings.height,
                                            "Frame.ColorBeforeFog");
        blackboard.SetTexture(slots::kColorBeforeTransparency, frame.resolve.before);
    }
    if (frame.plan.signals)
    {
        const std::optional<rdg::TextureRef> marched = blackboard.FindTexture(slots::kSurfaceTransmittance);
        frame.resolve.scalesTransmittance = marched.has_value();
        frame.resolve.fogTransmittance = marched ? *marched
                                                 : CreateTarget(frame.graph, rhi::Format::R16_FLOAT, mSettings.width,
                                                                mSettings.height, "Frame.SurfaceTransmittance");
        blackboard.SetTexture(slots::kSurfaceTransmittance, frame.resolve.fogTransmittance);
    }
}

// The accumulation into the output: exposed, with the sea's filter and the fog's froxels.
void Raytracer::AddResolvePass(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    const Frame::Resolve in = frame.resolve;
    const rdg::TextureRef accumulation = frame.accumulation;
    const rdg::TextureRef output = frame.output;
    const bool seaResolve = plan.seaResolve;
    const bool terrainSea = plan.terrainSea;
    const rhi::PipelineHandle resolvePipeline = mResolvePipeline;
    const u32 frameData = frame.constants.frameData;
    const u32 slot = frame.slot;
    const u32 width = mSettings.width;
    const u32 height = mSettings.height;
    frame.graph.AddPass(
        "Frame.Resolve", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(accumulation, Access::SRVCompute);
            b.Write(output, Access::UAVCompute);
            if (in.seaGuide.IsValid())
                b.Read(in.seaGuide, Access::SRVCompute);
            if (seaResolve)
                b.Read(in.seaNormal, Access::SRVCompute);
            if (in.mirrorSea.IsValid())
                b.Write(in.mirrorSea, Access::UAVCompute);
            if (in.depth.IsValid())
                b.Read(in.depth, Access::SRVCompute);
            if (in.before.IsValid())
            {
                b.Read(in.samples, Access::SRVCompute);
                b.Write(in.before, Access::UAVCompute);
            }
            if (in.specularHitDistance.IsValid())
            {
                b.Read(in.hitSignal, Access::SRVCompute);
                b.Write(in.specularHitDistance, Access::UAVCompute);
            }
            if (in.fog.fog.IsValid())
            {
                b.Read(in.fog.fog, Access::SRVCompute);
                b.Read(in.fog.far, Access::SRVCompute);
                if (plan.cloudMarch && frame.data.fogSunLayer != 0u &&
                    (frame.data.flags & gpu::kFlagGlobalJitter) != 0u)
                {
                    mCloudMarcher->DeclareReads(b);
                }
                if (in.fogTransmittance.IsValid())
                {
                    b.Write(in.fogTransmittance, Access::UAVCompute);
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
            resolve.seaGuide = in.seaGuide.IsValid() ? ctx.SRV(in.seaGuide) : air::gpu::kInvalidIndex;
            resolve.mirrorSea = in.mirrorSea.IsValid() ? ctx.UAV(in.mirrorSea) : air::gpu::kInvalidIndex;
            resolve.surface = seaResolve            ? ctx.SRV(in.seaNormal)
                              : in.before.IsValid() ? ctx.SRV(in.samples)
                                                    : air::gpu::kInvalidIndex;
            resolve.before = in.before.IsValid() ? ctx.UAV(in.before) : air::gpu::kInvalidIndex;
            resolve.specularSignal = in.specularHitDistance.IsValid() ? ctx.SRV(in.hitSignal) : air::gpu::kInvalidIndex;
            resolve.specularHitDistance =
                in.specularHitDistance.IsValid() ? ctx.UAV(in.specularHitDistance) : air::gpu::kInvalidIndex;
            resolve.fog = in.fog.fog.IsValid() ? ctx.SRV(in.fog.fog) : air::gpu::kInvalidIndex;
            resolve.fogFar = in.fog.fog.IsValid() ? ctx.SRV(in.fog.far) : air::gpu::kInvalidIndex;
            resolve.fogData = in.fog.data;
            resolve.fogOffset = in.fog.offset;
            resolve.fogDepth = in.depth.IsValid() ? ctx.SRV(in.depth) : air::gpu::kInvalidIndex;
            resolve.fogTransmittance =
                in.fogTransmittance.IsValid() ? ctx.UAV(in.fogTransmittance) : air::gpu::kInvalidIndex;
            resolve.fogTransmittanceScale = in.scalesTransmittance ? 1u : 0u;
            ctx.cmd.SetPipeline(resolvePipeline);
            ctx.cmd.PushConstants(&resolve, sizeof(resolve));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });
}

} // namespace air::pt
