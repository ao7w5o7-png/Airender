#include "RaytracerFrame.h"
#include "air/core/Assert.h"
#include "air/features/raytracing/Bsdf.h"
#include "air/renderer/CoastalState.h"
#include "air/renderer/shader/GlassShared.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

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

namespace
{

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

hlsl::float2 HaltonJitter(u32 index)
{
    return {Halton(index, 2) - 0.5f, Halton(index, 3) - 0.5f};
}

// The coast's weather over a scene that has one (renderer::CoastalState).
bool HasCoast(const renderer::GpuScene& scene, const renderer::CoastalState& coast)
{
    return coast.time >= 0 && scene.desc && scene.desc->coast.enabled > 0.f;
}

} // namespace

gpu::CameraData ToGpu(const renderer::Camera& camera, float aspect)
{
    gpu::CameraData out{};
    out.position = {camera.position, std::tan(camera.verticalFov * 0.5f)};
    out.forward = {camera.Forward(), aspect};
    out.right = {camera.Right(), 0.0f};
    out.up = {camera.Up(), 0.0f};
    return out;
}

bool IsDisplayDebugView(u32 view)
{
    return view != gpu::kDebugNone && view != gpu::kDebugDirect && view != gpu::kDebugIndirect &&
           view != gpu::kDebugExternalGi && view != gpu::kDebugGiIrradiance && view != gpu::kDebugGiSpecular &&
           view != gpu::kDebugHybridDirect && view != gpu::kDebugHybridGi && view != gpu::kDebugHybridSpecular;
}

void Raytracer::FillFrameData(Frame& frame)
{
    namespace slots = renderer::slots;
    const FramePlan& plan = frame.plan;
    const renderer::GpuScene& scene = frame.scene;
    renderer::Blackboard& blackboard = frame.blackboard;
    const auto coast = renderer::CoastalState::Read(blackboard);

    gpu::FrameData& data = frame.data;
    const float aspect = float(mSettings.width) / float(mSettings.height);
    data.camera = ToGpu(frame.camera, aspect);
    data.previousCamera = ToGpu(frame.previousCamera, aspect);
    data.motionDepth = mSettings.motionDepth ? 1u : 0u;
    FillSky(frame);
    FillClouds(frame, coast);
    data.cloudEvents = mSettings.cloudEvents;
    data.volumeEvents = mSettings.volumeEvents;
    data.volumeCount = u32(scene.volumes.size());
    data.volumeTable = plan.gridVolumes ? mDevice.GetBindlessSRV(scene.volumeTable) : 0u;
    FillFog(frame);
    data.textureSets = mDevice.GetBindlessSRV(scene.textureSetTable);
    data.coatModel = std::clamp(mSettings.coatModel, kCoatModelRandomWalk, kCoatModelApproximate); // Bsdf.hlsli kCoat*
    data.subsurfaceModel = std::clamp(mSettings.subsurfaceModel, 1u, 2u);
    FillJitter(frame);
    data.frameIndex = mSamplingFrameIndex++;
    blackboard.SetValue(slots::kSignalView,
                        plan.signals && plan.lobeView ? (plan.view == gpu::kDebugGiIrradiance ? 1.0 : 2.0) : 0.0);
    FillFlags(frame);
    data.sunAlone =
        mSettings.sunAlone && (plan.externalGi || plan.hybridIndirect) && !scene.emissiveMaterials ? 1u : 0u;
    if (plan.spp > 0)
    {
        mUsedSunAlone = data.sunAlone != 0u;
    }
    data.lightTreeBounces = mSettings.lightTreeBounces;
    data.width = mSettings.width;
    data.height = mSettings.height;
    data.samplesPerPixel = plan.spp;
    data.maxBounces = mSettings.maxBounces;
    data.lightCount = scene.lightCount;
    data.debugView = mSettings.debugView;
    data.debugScale = std::max(mSettings.debugScale, 1e-6f);
    data.fireflyClamp = mSettings.accumulate ? 0.0f : mSettings.fireflyClamp;
    data.regularization = IsOn(mSettings.regularize) ? mSettings.regularizeShare : 0.0f;
    data.waterRoulette = mSettings.accumulate ? 4.0f : mSettings.waterRoulette;
    data.waterBody = mSettings.accumulate ? 0.0f : mSettings.waterBody;
    data.waterMirror = plan.waterMirror;
    data.seaLobe = mSettings.seaLobe;
    // The sea where the scene left it out of the TLAS (slots::kSeaRays).
    const double sea = blackboard.GetValue(slots::kSeaInstance, -1.0);
    mUsedSeaField = sea >= 0.0;
    data.seaInstance = mUsedSeaField ? u32(sea) : air::gpu::kInvalidIndex;
    data.seaLevel = float(blackboard.GetValue(slots::kSeaLevel));
    data.seaReach = float(blackboard.GetValue(slots::kSeaReach));
    FillRipples(frame, coast);
    if (plan.march && plan.spp > 0)
    {
        mVolumeMarcher->SetTlasBuilt(blackboard.FindBuffer(slots::kSceneTlasBuilt));
        mVolumeMarcher->BeginFrame(frame.graph, scene, mSettings.volumeMarch, data.volumeShadows);
    }
    data.cloudLayer = air::gpu::kInvalidIndex;
    data.cloudDepth = air::gpu::kInvalidIndex;
    // With the sky's depth in its guide, Ray Reconstruction's history of the clouds trailed in flight as if they lay
    // at infinity, whatever their motion vectors said (measured: docs/clouds/history.md). Give it the clouds' depth
    // where they cover the sky; the other denoisers keep the sky's.
    data.cloudDepthGuide = plan.cloudMarch && mSettings.rayReconstruction ? 1u : 0u;
    if (plan.cloudMarch && plan.spp > 0)
    {
        mCloudMarcher->BeginFrame(scene, mSettings.width, mSettings.height, !frame.historyInvalid, data);
    }
}

void Raytracer::FillSky(Frame& frame)
{
    namespace slots = renderer::slots;
    const renderer::GpuScene& scene = frame.scene;
    gpu::FrameData& data = frame.data;
    float exposure = renderer::ExposureScale(frame.camera.ev100);
    data.sky = scene.sky;
    if (scene.aerialInscatter.IsValid())
    {
        data.sky.aerialInscatter = mDevice.GetBindlessSRV(scene.aerialInscatter);
        data.sky.aerialTransmittance = mDevice.GetBindlessSRV(scene.aerialTransmittance);
        data.sky.aerialMultiple = mDevice.GetBindlessSRV(scene.aerialMultiple);
    }
    else
    {
        data.sky.aerialDistance = 0.0f;
    }
    if (mSettings.furnace)
    {
        // A uniform sky (white for a physical one) mapped to middle grey and no sun: a correct
        // furnace image is a flat 0.18.
        const hlsl::float3 uniform = scene.sky.width == 0 ? scene.sky.uniformRadiance : hlsl::float3(1.0f);
        const float luminance = std::max(hlsl::dot(uniform, hlsl::float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
        data.sky.width = 0;
        data.sky.height = 0;
        data.sky.uniformRadiance = luminance > 0.0f ? uniform : hlsl::float3(1.0f);
        data.sky.meanRadiance = data.sky.uniformRadiance;
        data.sky.sunRadiance = hlsl::float3(0.0f);
        data.sky.aerialDistance = 0.0f;
        exposure = luminance > 0.0f ? 0.18f / luminance : 0.18f;
    }
    data.exposure = exposure;
    frame.blackboard.SetValue(slots::kExposure, exposure);
    frame.blackboard.SetValue(slots::kFurnace, mSettings.furnace ? 1.0 : 0.0);
}

void Raytracer::FillClouds(Frame& frame, const renderer::CoastalState& coast)
{
    const FramePlan& plan = frame.plan;
    const renderer::GpuScene& scene = frame.scene;
    gpu::FrameData& data = frame.data;
    data.clouds = scene.clouds;
    if (HasCoast(scene, coast))
    {
        // One maritime volume drives the sky, its shadow and its reflection.
        // As humid air arrives, lower the cloud base and close small gaps in
        // the field. Keep layer thickness fixed and stay inside the baked
        // extinction bound so the existing volume majorants remain valid.
        const float cover = std::min(1.f, coast.air[0] / .33f);
        const float t = std::clamp((coast.air[0] - .33f) / .67f, 0.f, 1.f);
        const float low = t * t * (3.f - 2.f * t);
        data.clouds.extinction *= cover * cover * (.70f + .30f * low);
        data.clouds.cirrusDepth *= cover * (.68f + 2.15f * low);
        data.clouds.cirrusThreshold -= .51f * low;
        data.clouds.detailStrength *= 1.32f - .76f * low;
        const float aboveSea = data.clouds.bottom - scene.desc->coast.seaLevel;
        const float descent = low * std::min(740.f, std::max(0.f, aboveSea - 310.f));
        data.clouds.bottom -= descent;
        data.clouds.top -= descent;
        const float below = std::clamp(
            (data.clouds.bottom + 260.f - float(scene.origin.y) - frame.camera.position.y) / 300.f, 0.f, 1.f);
        data.sky.sunRadiance *= 1.f - .68f * low * below;
    }
    if (scene.clouds.enabled != 0)
    {
        data.clouds.baseTexture = mDevice.GetBindlessSRV(scene.cloudBase);
        data.clouds.detailTexture = mDevice.GetBindlessSRV(scene.cloudDetail);
        data.clouds.majorants = mDevice.GetBindlessSRV(scene.cloudMajorants);
        // The wind: real-time frames advance the clouds' clock, accumulation holds it. The detail
        // drifts half again as fast as the base and rises, so the fringes billow (Schneider). Offsets wrap
        // to their periods (the tile holds a whole number of detail periods).
        if (!mSettings.accumulate && plan.spp > 0)
        {
            mSettings.cloudMarch.time += mSettings.cloudMarch.windStep;
        }
        const double time = double(mSettings.cloudMarch.time);
        auto wrap = [](double x, float period) { return float(x - double(period) * std::round(x / double(period))); };
        const float speed = std::hypot(data.clouds.windX, data.clouds.windZ);
        // The clouds lie where they are in the world: the render origin (GpuScene::origin) is part of their offsets.
        const double ox = scene.origin.x;
        const double oz = scene.origin.z;
        data.clouds.baseOffsetX = wrap(double(data.clouds.windX) * time - ox, data.clouds.tileSize);
        data.clouds.baseOffsetZ = wrap(double(data.clouds.windZ) * time - oz, data.clouds.tileSize);
        data.clouds.detailOffsetX = wrap(1.5 * double(data.clouds.windX) * time - ox, data.clouds.detailPeriod);
        data.clouds.detailOffsetY = wrap(0.25 * double(speed) * time, data.clouds.detailPeriod);
        data.clouds.detailOffsetZ = wrap(1.5 * double(data.clouds.windZ) * time - oz, data.clouds.detailPeriod);
        data.clouds.flowPhase =
            float(time / double(data.clouds.flowPeriod) - std::floor(time / double(data.clouds.flowPeriod)));
        // The cirrus is not periodic: its offsets wrap every 1000 km (once in 11 hours at 24 m/s).
        data.clouds.cirrusOffsetX = wrap(2.0 * double(data.clouds.windX) * time - ox, 1.0e6f);
        data.clouds.cirrusOffsetZ = wrap(2.0 * double(data.clouds.windZ) * time - oz, 1.0e6f);
    }
}

// The fog: its media tracked, or the layer's mean transmittance on the sun's light under the froxels; its noise drifts
// with the wind in real time (accumulation holds it) and lies where it is in the world (the render origin is part of
// the drift; it wraps every 65 km, where the noise jumps once).
void Raytracer::FillFog(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    const renderer::GpuScene& scene = frame.scene;
    gpu::FrameData& data = frame.data;
    if (!mSettings.accumulate && plan.spp > 0)
    {
        mFogTravelX += double(scene.fogWind.x) * double(scene.timeStep);
        mFogTravelZ += double(scene.fogWind.z) * double(scene.timeStep);
    }
    auto wrap = [](double x) { return float(x - 65536.0 * std::round(x / 65536.0)); };
    data.fogCount = plan.fogTracked ? u32(scene.fog.size()) : 0u;
    data.fogSunLayer = plan.fogFroxels && scene.fog[0].type == air::gpu::kFogLayer ? 1u : 0u;
    data.fogTable = data.fogCount > 0 || data.fogSunLayer != 0u ? mDevice.GetBindlessSRV(scene.fogTable) : 0u;
    data.fogDrift = {wrap(scene.origin.x - mFogTravelX), wrap(scene.origin.y), wrap(scene.origin.z - mFogTravelZ)};
    // (The gases stand in the sun's light where the froxels show them; tracked, they are media in its rays' way.)
    data.particleShade = plan.fogFroxels ? scene.particles.shade : scene.particles.shadeTracked;
}

void Raytracer::FillJitter(Frame& frame)
{
    namespace slots = renderer::slots;
    const FramePlan& plan = frame.plan;
    gpu::FrameData& data = frame.data;
    if (!mSettings.accumulate && IsDisplayDebugView(mSettings.debugView))
    {
        // A debug view of the surfaces is shown as it is (DLSS and TAA let display views pass): unjittered, or
        // its edges shake by the jitter's sub-pixel steps (the clusters' and triangles' views changed 8-14% of
        // their pixels from frame to frame with the camera still).
        data.jitter = {0.0f, 0.0f};
    }
    else if (!mSettings.accumulate)
    {
        const u32 phase = u32(mSamplingFrameIndex % std::max(mSettings.jitterPhases, 1u)) + 1;
        data.jitter = HaltonJitter(phase);
    }
    else if (plan.march || plan.raster)
    {
        // The march and the raster follow the trace's camera rays: all of a frame's samples take the frame's
        // jitter, which runs through the Halton sequence as samples accumulate.
        data.jitter = HaltonJitter(mAccumulatedSamples + 1);
    }
    frame.blackboard.SetValue(slots::kJitterX, data.jitter.x);
    frame.blackboard.SetValue(slots::kJitterY, data.jitter.y);
}

void Raytracer::FillFlags(Frame& frame)
{
    const FramePlan& plan = frame.plan;
    const renderer::GpuScene& scene = frame.scene;
    gpu::FrameData& data = frame.data;
    data.flags =
        (mResetPending ? gpu::kFlagReset : 0u) | (mSettings.furnace ? gpu::kFlagFurnace : 0u) |
        (mSettings.accumulate ? 0u : gpu::kFlagGlobalJitter) | (mSettings.guides ? gpu::kFlagGuides : 0u) |
        (mSettings.nextEventEstimation ? 0u : gpu::kFlagNoNee) | (plan.restirDi ? gpu::kFlagReSTIR : 0u) |
        (plan.restirGi ? gpu::kFlagReSTIRGI : 0u) | (plan.march ? gpu::kFlagVolumeMarch | gpu::kFlagGlobalJitter : 0u) |
        (plan.signals ? gpu::kFlagSignals : 0u) |
        (plan.signals && mSettings.denoiseDirect && !plan.lobeView ? gpu::kFlagDirectSignals : 0u) |
        (plan.cloudMarch ? gpu::kFlagCloudMaps : 0u) |
        (plan.externalGi || plan.hybridIndirect ? gpu::kFlagExternalGi : 0u) |
        (plan.hybridIndirect ? gpu::kFlagPrimaryHits : 0u) |
        (mSettings.mirrorElsewhere ? gpu::kFlagMirrorElsewhere : 0u) | (plan.hybrid ? gpu::kFlagHybridDirect : 0u) |
        (plan.raster ? gpu::kFlagRaster | gpu::kFlagGlobalJitter : 0u) |
        (plan.raster && scene.movers ? gpu::kFlagRasterMovers : 0u) |
        (IsOn(mSettings.textureFilter) ? gpu::kFlagTextureFilter : 0u) | (plan.waterSplit ? gpu::kFlagWaterSplit : 0u) |
        (plan.waterRefract ? gpu::kFlagWaterRefract : 0u) | (mSettings.waterShadows ? 0u : gpu::kFlagWaterBlocked) |
        (mSettings.airShadows ? gpu::kFlagAirShadows : 0u) |
        (mSettings.waterSunOnce && !mSettings.accumulate ? gpu::kFlagWaterSunOnce : 0u) |
        (mUsedWaterKernels && mSettings.water == 1 && !mSettings.accumulate ? gpu::kFlagWaterPixels : 0u);
    if (plan.seaResolve || plan.separateSea)
    {
        data.flags |= gpu::kFlagSeaResolve;
    }
    if (plan.glassPipeline.IsValid())
    {
        data.flags |= air::gpu::kFlagGlassLayer;
    }
    if (plan.panes)
    {
        data.flags |= gpu::kFlagThinGlass;
    }
}

// The ripples on the water: the wind that makes them, and how far their clock and the gusts have come.
void Raytracer::FillRipples(Frame& frame, const renderer::CoastalState& coast)
{
    const renderer::GpuScene& scene = frame.scene;
    gpu::FrameData& data = frame.data;
    renderer::Wind wind = scene.desc ? scene.desc->dynamics.wind : renderer::Wind{};
    if (HasCoast(scene, coast) && scene.desc->sea.enabled && scene.desc->coast.rippleWindReference > 0.f)
    {
        // With coastal state active, derive ripple wind from the offshore
        // spectrum's heading and scale the breeze with the weather blend.
        // Integrate speed to keep gusts continuous through a wind change.
        const auto& sea = scene.desc->sea.waves;
        wind.heading = sea.windHeading;
        wind.speed = sea.windSpeed * std::clamp(coast.air[2], 0.f, 1.f) / scene.desc->coast.rippleWindReference;
    }
    const double heading = double(wind.heading) * (std::numbers::pi / 180.0);
    data.rippleWind = std::max(wind.speed, 0.0f);
    AdvanceRipples(scene.timeStep, heading, data.rippleWind);
    data.rippleHeading = {float(std::cos(heading)), float(std::sin(heading))};
    data.rippleTime = float(mRippleTime);
    data.rippleDrift = {float(mRippleDriftX), float(mRippleDriftZ)};
    data.rippleGusts = std::clamp(wind.gustiness, 0.0f, 1.0f);
    data.rippleScale = std::max(mSettings.ripples, 0.0f);
}

void Raytracer::AdvanceRipples(float timeStep, double heading, float speed)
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

void Raytracer::UploadFrameData(Frame& frame)
{
    const renderer::GpuScene& scene = frame.scene;
    const u32 slot = frame.slot;
    frame.ring = static_cast<gpu::FrameData*>(mDevice.GetMappedPointer(mFrameRing));
    AIR_CHECK(frame.ring, "Frame.Data is not host visible");
    std::memcpy(&frame.ring[slot], &frame.data, sizeof(frame.data));

    gpu::TraceConstants& constants = frame.constants;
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
        frame.raster.virtualShadows.IsValid() ? frame.raster.virtualShadows.data : air::gpu::kInvalidIndex;
    constants.virtualShadowOffset = frame.raster.virtualShadows.dataOffset;
    constants.waterCamera = air::gpu::kInvalidIndex;
    constants.airLight = air::gpu::kInvalidIndex;
    constants.grassRecords = air::gpu::kInvalidIndex;
}

} // namespace air::pt
