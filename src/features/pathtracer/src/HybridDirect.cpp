#include "HybridDirect.h"

#include "air/core/Assert.h"

#include "CloudMarcher.h"
#include "HybridShared.h"

namespace air::pt
{

using rhi::Access;

namespace
{

constexpr Access kRest = Access::SRVCompute;
// The passes run on the graphics queue. On the compute queue before the trace (docs/architecture.md §5.4) the trace
// waited for them (a submission waits for the other queue at its start) and for two handovers between the queues
// (0.2 - 0.4 ms each on a 5070, several ms under CPU load); with the rays and filters beside the trace (the surface
// pass on the graphics queue, the filter's second pass after the trace) the two traces slowed each other: sponza's
// frames took as long as on one queue, forest's 0.18 ms longer.
constexpr rdg::PassFlags kPassFlags = rdg::PassFlags::Compute;
// The history is clamped to this frame's rays' mean +- this many deviations around each pixel.
constexpr float kClampSigma = 1.5f;
// Taps of the spatial filter's passes.
constexpr u32 kFilterTaps[2] = {12, 8};

void Destroy(rhi::Device& device, rhi::TextureHandle& texture)
{
    if (texture.IsValid())
    {
        device.DestroyTexture(texture);
    }
    texture = {};
}

// HybridCompose's constants with every texture none (kInvalidIndex; zero is a valid index, and the shader takes what
// it is given): each of its passes then sets the ones it uses.
gpu::HybridComposeConstants ComposeConstants(const gpu::TraceConstants& scene, u32 rate, u32 flags)
{
    gpu::HybridComposeConstants c{};
    c.frameData = scene.frameData;
    c.frameSlot = scene.frameSlot;
    c.frame = air::gpu::kInvalidIndex;
    c.sunLight = air::gpu::kInvalidIndex;
    c.visibility = air::gpu::kInvalidIndex;
    c.rays = air::gpu::kInvalidIndex;
    c.rate = rate == 2 ? 2u : 1u;
    c.flags = flags;
    c.direct = air::gpu::kInvalidIndex;
    c.directIn = air::gpu::kInvalidIndex;
    c.indirectDiffuse = air::gpu::kInvalidIndex;
    c.indirectSpecular = air::gpu::kInvalidIndex;
    c.diffuseSignal = air::gpu::kInvalidIndex;
    c.specularSignal = air::gpu::kInvalidIndex;
    c.depth = air::gpu::kInvalidIndex;
    c.airHistory = air::gpu::kInvalidIndex;
    c.airCell = 1;
    c.airLight = air::gpu::kInvalidIndex;
    return c;
}

// Frame::airCell as the shaders take it: 1, 2 or 4 pixels on a cell's side.
u32 AirCell(u32 cell)
{
    return cell >= 4 ? 4u : (cell >= 2 ? 2u : 1u);
}

} // namespace

HybridDirect::HybridDirect(rhi::Device& device) : mDevice(device) {}

HybridDirect::~HybridDirect()
{
    ReleaseHistory();
    for (renderer::LazyComputePipeline* pipeline :
         {&mGrassSkyPipeline, &mSurfacePipeline, &mSurfaceLayeredPipeline, &mSurfaceVolumePipeline, &mMapPipeline,
          &mRayPipeline, &mTemporalPipeline, &mFilterPipeline, &mAirRayPipeline, &mAirTemporalPipeline,
          &mComposePipeline})
    {
        pipeline->Destroy(mDevice);
    }
}

void HybridDirect::Initialize(const std::filesystem::path& shaderDir)
{
    mGrassSkyPipeline.Load(mDevice, shaderDir, "HybridGrassSky.cs", "Grass.Sky", sizeof(gpu::HybridSurfaceConstants));
    mSurfacePipeline.Load(mDevice, shaderDir, "HybridSurfaces.cs", "PathTracer.HybridSurfaces",
                          sizeof(gpu::HybridSurfaceConstants));
    mSurfaceLayeredPipeline.Load(mDevice, shaderDir, "HybridSurfacesLayered.cs", "PathTracer.HybridSurfacesLayered",
                                 sizeof(gpu::HybridSurfaceConstants));
    mSurfaceVolumePipeline.Load(mDevice, shaderDir, "HybridSurfacesVolume.cs", "PathTracer.HybridSurfacesVolume",
                                sizeof(gpu::HybridSurfaceConstants));
    mMapPipeline.Load(mDevice, shaderDir, "VirtualShadowLight.cs", "VirtualShadow.Light",
                      sizeof(gpu::VirtualShadowLightConstants));
    mRayPipeline.Load(mDevice, shaderDir, "HybridSunRays.cs", "PathTracer.HybridSunRays",
                      sizeof(gpu::HybridRayConstants));
    mTemporalPipeline.Load(mDevice, shaderDir, "HybridShadowTemporal.cs", "PathTracer.HybridShadowTemporal",
                           sizeof(gpu::HybridTemporalConstants));
    mFilterPipeline.Load(mDevice, shaderDir, "HybridShadowFilter.cs", "PathTracer.HybridShadowFilter",
                         sizeof(gpu::HybridFilterConstants));
    mAirRayPipeline.Load(mDevice, shaderDir, "HybridAirRays.cs", "PathTracer.HybridAirRays",
                         sizeof(gpu::HybridAirConstants));
    mAirTemporalPipeline.Load(mDevice, shaderDir, "HybridAirTemporal.cs", "PathTracer.HybridAirTemporal",
                              sizeof(gpu::HybridAirConstants));
    mComposePipeline.Load(mDevice, shaderDir, "HybridCompose.cs", "PathTracer.HybridCompose",
                          sizeof(gpu::HybridComposeConstants));
}

bool HybridDirect::IsAvailable() const
{
    return mGrassSkyPipeline.IsAvailable() && mSurfacePipeline.IsAvailable() && mSurfaceLayeredPipeline.IsAvailable() &&
           mSurfaceVolumePipeline.IsAvailable() && mMapPipeline.IsAvailable() && mRayPipeline.IsAvailable() &&
           mTemporalPipeline.IsAvailable() && mFilterPipeline.IsAvailable() && mAirRayPipeline.IsAvailable() &&
           mAirTemporalPipeline.IsAvailable() && mComposePipeline.IsAvailable();
}

void HybridDirect::ReleaseHistory()
{
    for (HistoryTextures& h : mHistory)
    {
        Destroy(mDevice, h.depth);
        Destroy(mDevice, h.normal);
        Destroy(mDevice, h.history);
        Destroy(mDevice, h.sunMean);
        h.depthAccess = Access::None;
        h.normalAccess = Access::None;
        h.historyAccess = Access::None;
        h.sunMeanAccess = Access::None;
    }
    mWidth = 0;
    mHeight = 0;
    mHistoryValid = false;
    ReleaseAirHistory();
}

void HybridDirect::ReleaseAirHistory()
{
    for (u32 i = 0; i < 2; ++i)
    {
        Destroy(mDevice, mAirHistory[i]);
        mAirHistoryAccess[i] = Access::None;
    }
    mAirCell = 0;
    mAirValid = false;
}

void HybridDirect::AllocateHistory(u32 width, u32 height)
{
    if (width == mWidth && height == mHeight && mHistory[0].depth.IsValid())
    {
        return;
    }
    ReleaseHistory();
    auto make = [&](rhi::Format format, const char* name)
    {
        return mDevice.CreateTexture({.format = format,
                                      .width = width,
                                      .height = height,
                                      .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                      .debugName = name});
    };
    mHistory[0].depth = make(rhi::Format::R32_FLOAT, "PathTracer.HybridDepth[0]");
    mHistory[1].depth = make(rhi::Format::R32_FLOAT, "PathTracer.HybridDepth[1]");
    mHistory[0].normal = make(rhi::Format::RG16_FLOAT, "PathTracer.HybridNormal[0]");
    mHistory[1].normal = make(rhi::Format::RG16_FLOAT, "PathTracer.HybridNormal[1]");
    mHistory[0].history = make(rhi::Format::RGBA16_FLOAT, "PathTracer.HybridShadowHistory[0]");
    mHistory[1].history = make(rhi::Format::RGBA16_FLOAT, "PathTracer.HybridShadowHistory[1]");
    mHistory[0].sunMean = make(rhi::Format::R16_FLOAT, "PathTracer.HybridSunMean[0]");
    mHistory[1].sunMean = make(rhi::Format::R16_FLOAT, "PathTracer.HybridSunMean[1]");
    mWidth = width;
    mHeight = height;
}

void HybridDirect::AddPasses(rdg::RenderGraph& graph, const gpu::TraceConstants& scene, rdg::TextureRef visibility,
                             const Grass::Output& grass, const Frame& frame, const OwnTargets& own,
                             const CloudMarcher* clouds, const VolumeMarcher* volumes)
{
    AIR_CHECK(frame.width > 0 && frame.height > 0, "PathTracer.HybridSurfaces: no frame size");
    AllocateHistory(frame.width, frame.height);
    const bool history = mHistoryValid && frame.historyValid;
    if (!history)
    {
        ++mHistoryResets;
    }
    mStillFrames = history && frame.cameraStill ? std::min(mStillFrames + 1u, 1u << 20) : 0u;
    const u32 current = mCurrent;
    const u32 previous = current ^ 1u;
    mCurrent = previous;
    mHistoryValid = true;
    HistoryTextures& now = mHistory[current];
    HistoryTextures& past = mHistory[previous];
    const rdg::TextureRef depth = graph.ImportTexture(now.depth, now.depthAccess, kRest);
    const rdg::TextureRef normal = graph.ImportTexture(now.normal, now.normalAccess, kRest);
    const rdg::TextureRef shadowHistory = graph.ImportTexture(now.history, now.historyAccess, kRest);
    const rdg::TextureRef sunMean = graph.ImportTexture(now.sunMean, now.sunMeanAccess, kRest);
    now.depthAccess = kRest;
    now.normalAccess = kRest;
    now.historyAccess = kRest;
    now.sunMeanAccess = kRest;
    rdg::TextureRef pastDepth;
    rdg::TextureRef pastNormal;
    rdg::TextureRef pastHistory;
    rdg::TextureRef pastSunMean;
    if (history)
    {
        pastDepth = graph.ImportTexture(past.depth, past.depthAccess, kRest);
        pastNormal = graph.ImportTexture(past.normal, past.normalAccess, kRest);
        pastHistory = graph.ImportTexture(past.history, past.historyAccess, kRest);
        pastSunMean = graph.ImportTexture(past.sunMean, past.sunMeanAccess, kRest);
        past.depthAccess = kRest;
        past.normalAccess = kRest;
        past.historyAccess = kRest;
        past.sunMeanAccess = kRest;
    }

    const u32 width = frame.width;
    const u32 height = frame.height;
    auto make = [&](rhi::Format format, u32 w, u32 h, const char* name)
    {
        return graph.CreateTexture({.format = format,
                                    .width = w,
                                    .height = h,
                                    .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                    .debugName = name});
    };
    const rdg::TextureRef sunLight = make(rhi::Format::RGBA32_FLOAT, width, height, "PathTracer.HybridSunLight");
    const rdg::TextureRef rayOrigins = make(rhi::Format::RGBA32_FLOAT, width, height, "PathTracer.HybridRayOrigins");
    const rdg::TextureRef motion = make(rhi::Format::RGBA16_FLOAT, width, height, "PathTracer.HybridMotion");
    const u32 rayWidth = frame.rate == 2 ? (width + 1) / 2 : width;
    const u32 rayHeight = frame.rate == 2 ? (height + 1) / 2 : height;
    const rdg::TextureRef rays = make(rhi::Format::RG16_FLOAT, rayWidth, rayHeight, "PathTracer.HybridSunRays");
    const rdg::TextureRef filtered = make(rhi::Format::RG16_FLOAT, width, height, "PathTracer.HybridShadowFiltered");
    const rdg::TextureRef shadow = make(rhi::Format::R16_FLOAT, width, height, "PathTracer.HybridShadow");
    mSunLight = sunLight;
    mRays = rays;
    mVisibility = shadow;
    mDepth = depth;
    mAirCells = {};

    // The surfaces.
    renderer::LazyComputePipeline& surfaces = frame.volumeShadows ? mSurfaceVolumePipeline
                                              : frame.layered     ? mSurfaceLayeredPipeline
                                                                  : mSurfacePipeline;
    const rhi::PipelineHandle surfacePipeline = surfaces.Get(mDevice);
    AIR_CHECK(surfacePipeline.IsValid(), "PathTracer.HybridSurfaces did not compile");
    gpu::HybridSurfaceConstants s{};
    s.frameData = scene.frameData;
    s.frameSlot = scene.frameSlot;
    s.tlas = scene.tlas;
    s.instances = scene.instances;
    s.materials = scene.materials;
    s.lights = scene.lights;
    s.instanceLights = scene.instanceLights;
    s.lightTree = scene.lightTree;
    s.bsdfLut = scene.bsdfLut;
    s.skyTable = scene.skyTable;
    const bool airLater = frame.ownFrame && frame.air;
    // Under its raster light the grass takes its indirect light from the world radiance cache (GrassIndirect.h).
    const bool grassCache = frame.ownFrame && frame.grassCache && grass.light.IsValid();
    s.flags = (frame.ownFrame ? gpu::kHybridOwnFrame : 0u) | (grassCache ? gpu::kHybridGrassCache : 0u) |
              (frame.ownFrame && frame.lightSample ? gpu::kHybridLightSample : 0u) |
              (frame.ownFrame && frame.march ? gpu::kHybridMarch : 0u) | (airLater ? gpu::kHybridAirLater : 0u);
    s.frame = air::gpu::kInvalidIndex;
    s.diffuseAlbedo = air::gpu::kInvalidIndex;
    s.specularAlbedo = air::gpu::kInvalidIndex;
    s.normalRoughness = air::gpu::kInvalidIndex;
    s.viewDepth = air::gpu::kInvalidIndex;
    s.motionVectors = air::gpu::kInvalidIndex;
    s.emission = air::gpu::kInvalidIndex;
    s.primaryHits = air::gpu::kInvalidIndex;
    s.diffuseSignal = air::gpu::kInvalidIndex;
    s.specularSignal = air::gpu::kInvalidIndex;
    s.waterCamera = air::gpu::kInvalidIndex;
    s.grassRecords = air::gpu::kInvalidIndex;
    s.grassSky = air::gpu::kInvalidIndex;
    mGrassSky = {};
    if (grassCache)
    {
        mGrassSky = graph.CreateBuffer({.size = sizeof(gpu::GrassSkyLight),
                                        .stride = sizeof(gpu::GrassSkyLight),
                                        .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                        .debugName = "Grass.Sky"});
        const rdg::BufferRef grassSky = mGrassSky;
        const rhi::PipelineHandle skyPipeline = mGrassSkyPipeline.Get(mDevice);
        AIR_CHECK(skyPipeline.IsValid(), "Grass.Sky did not compile");
        graph.AddPass(
            "Grass.Sky", kPassFlags,
            [&](rdg::PassBuilder& b)
            {
                if (clouds)
                {
                    clouds->DeclareReads(b);
                }
                b.Write(grassSky, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::HybridSurfaceConstants c = s;
                c.grassSky = ctx.UAV(grassSky);
                ctx.cmd.SetPipeline(skyPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(1, 1, 1);
            });
    }
    const OwnTargets targets = frame.ownFrame ? own : OwnTargets{};
    AIR_CHECK(!frame.ownFrame || targets.frame.IsValid(),
              "PathTracer.HybridSurfaces: a frame of its own needs the frame's samples");
    graph.AddPass(
        "PathTracer.HybridSurfaces", kPassFlags,
        [&](rdg::PassBuilder& b)
        {
            b.Read(visibility, Access::SRVCompute);
            if (frame.waterCamera.IsValid())
            {
                b.Read(frame.waterCamera, Access::SRVCompute);
            }
            Grass::DeclareReads(b, grass);
            if (clouds)
            {
                clouds->DeclareReads(b);
            }
            if (volumes && frame.volumeShadows)
            {
                volumes->DeclareShadowReads(b);
            }
            for (rdg::TextureRef t :
                 {sunLight, rayOrigins, depth, normal, motion, targets.frame, targets.guides.diffuseAlbedo,
                  targets.guides.specularAlbedo, targets.guides.normalRoughness, targets.guides.viewDepth,
                  targets.guides.motionVectors, targets.emission, targets.diffuseSignal, targets.specularSignal})
            {
                if (t.IsValid())
                {
                    b.Write(t, Access::UAVCompute);
                }
            }
            if (targets.primaryHits.IsValid())
            {
                b.Write(targets.primaryHits, Access::UAVCompute);
            }
        },
        [=](rdg::PassContext& ctx) mutable
        {
            s.rasterVisibility = ctx.SRV(visibility);
            if (grass.records.IsValid())
            {
                s.grassRecords = ctx.SRV(grass.records);
            }
            if (frame.waterCamera.IsValid())
            {
                s.waterCamera = ctx.SRV(frame.waterCamera);
            }
            s.sunLight = ctx.UAV(sunLight);
            s.rayOrigins = ctx.UAV(rayOrigins);
            s.depth = ctx.UAV(depth);
            s.normal = ctx.UAV(normal);
            s.motion = ctx.UAV(motion);
            if (targets.frame.IsValid())
            {
                s.frame = ctx.UAV(targets.frame);
            }
            if (targets.guides.diffuseAlbedo.IsValid())
            {
                s.diffuseAlbedo = ctx.UAV(targets.guides.diffuseAlbedo);
                s.specularAlbedo = ctx.UAV(targets.guides.specularAlbedo);
                s.normalRoughness = ctx.UAV(targets.guides.normalRoughness);
                s.viewDepth = ctx.UAV(targets.guides.viewDepth);
                s.motionVectors = ctx.UAV(targets.guides.motionVectors);
            }
            if (targets.emission.IsValid())
            {
                s.emission = ctx.UAV(targets.emission);
            }
            if (targets.primaryHits.IsValid())
            {
                s.primaryHits = ctx.UAV(targets.primaryHits);
            }
            if (targets.diffuseSignal.IsValid())
            {
                s.diffuseSignal = ctx.UAV(targets.diffuseSignal);
                s.specularSignal = ctx.UAV(targets.specularSignal);
            }
            ctx.cmd.SetPipeline(surfacePipeline);
            ctx.cmd.PushConstants(&s, sizeof(s));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });

    // The air in front of the surfaces, where it is lit.
    if (airLater)
    {
        AddAirPasses(graph, scene, depth, sunLight, motion, frame, history, clouds);
    }
    else
    {
        ReleaseAirHistory();
    }

    // What the sun's shadow maps know of its visibility: every surface's share, else the grass's alone.
    rdg::TextureRef shares = grass.light;
    if (frame.sunMaps.IsValid())
    {
        shares = make(rhi::Format::R16_FLOAT, width, height, "VirtualShadow.Light");
        const rhi::PipelineHandle mapPipeline = mMapPipeline.Get(mDevice);
        AIR_CHECK(mapPipeline.IsValid(), "VirtualShadow.Light did not compile");
        gpu::VirtualShadowLightConstants m{};
        m.frameData = scene.frameData;
        m.frameSlot = scene.frameSlot;
        m.sunShadows = frame.sunMaps.data;
        m.sunShadowOffset = frame.sunMaps.dataOffset;
        m.grassRecords = air::gpu::kInvalidIndex;
        m.grassLight = air::gpu::kInvalidIndex;
        graph.AddPass(
            "VirtualShadow.Light", kPassFlags,
            [&](rdg::PassBuilder& b)
            {
                VirtualShadowMaps::DeclareReads(b, frame.sunMaps);
                for (rdg::TextureRef in : {rayOrigins, depth, normal})
                {
                    b.Read(in, Access::SRVCompute);
                }
                for (rdg::TextureRef in : {grass.records, grass.light})
                {
                    if (in.IsValid())
                    {
                        b.Read(in, Access::SRVCompute);
                    }
                }
                b.Write(shares, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                m.rayOrigins = ctx.SRV(rayOrigins);
                m.depth = ctx.SRV(depth);
                m.normal = ctx.SRV(normal);
                if (grass.records.IsValid())
                {
                    m.grassRecords = ctx.SRV(grass.records);
                }
                if (grass.light.IsValid())
                {
                    m.grassLight = ctx.SRV(grass.light);
                }
                m.shares = ctx.UAV(shares);
                ctx.cmd.SetPipeline(mapPipeline);
                ctx.cmd.PushConstants(&m, sizeof(m));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });
    }

    // The rays.
    const rhi::PipelineHandle rayPipeline = mRayPipeline.Get(mDevice);
    AIR_CHECK(rayPipeline.IsValid(), "PathTracer.HybridSunRays did not compile");
    gpu::HybridRayConstants r{};
    r.frameData = scene.frameData;
    r.frameSlot = scene.frameSlot;
    r.tlas = scene.tlas;
    r.instances = scene.instances;
    r.materials = scene.materials;
    r.lights = scene.lights;
    r.instanceLights = scene.instanceLights;
    r.lightTree = scene.lightTree;
    r.bsdfLut = scene.bsdfLut;
    r.skyTable = scene.skyTable;
    r.rays = std::max(frame.rays, 1u);
    r.rate = frame.rate == 2 ? 2u : 1u;
    r.depth = air::gpu::kInvalidIndex;
    r.rasterVisibility = air::gpu::kInvalidIndex;
    r.shares = air::gpu::kInvalidIndex;
    // Under grass the blades' contact shadows march through the frame's depth and visibility buffer.
    const bool contact = frame.grassShadows && grass.records.IsValid();
    graph.AddPass(
        "PathTracer.HybridSunRays", kPassFlags,
        [&](rdg::PassBuilder& b)
        {
            b.Read(rayOrigins, Access::SRVCompute);
            if (contact)
            {
                b.Read(depth, Access::SRVCompute);
                b.Read(visibility, Access::SRVCompute);
            }
            if (shares.IsValid())
            {
                b.Read(shares, Access::SRVCompute);
            }
            b.Write(rays, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx) mutable
        {
            r.rayOrigins = ctx.SRV(rayOrigins);
            r.visibility = ctx.UAV(rays);
            if (contact)
            {
                r.depth = ctx.SRV(depth);
                r.rasterVisibility = ctx.SRV(visibility);
            }
            if (shares.IsValid())
            {
                r.shares = ctx.SRV(shares);
            }
            ctx.cmd.SetPipeline(rayPipeline);
            ctx.cmd.PushConstants(&r, sizeof(r));
            ctx.cmd.Dispatch((rayWidth + 7) / 8, (rayHeight + 7) / 8, 1);
        });

    // The visibility over frames.
    const rhi::PipelineHandle temporalPipeline = mTemporalPipeline.Get(mDevice);
    AIR_CHECK(temporalPipeline.IsValid(), "PathTracer.HybridShadowTemporal did not compile");
    gpu::HybridTemporalConstants t{};
    t.frameData = scene.frameData;
    t.frameSlot = scene.frameSlot;
    t.previousDepth = air::gpu::kInvalidIndex;
    t.previousNormal = air::gpu::kInvalidIndex;
    t.previousHistory = air::gpu::kInvalidIndex;
    t.previousSunMean = air::gpu::kInvalidIndex;
    t.rate = r.rate;
    // A history of so many frames; at rate 2 a pixel takes a ray every 4th.
    t.maxHistory = std::max(r.rate == 2u ? frame.maxHistory / 4u : frame.maxHistory, 1u);
    t.clampSigma = kClampSigma;
    t.sunRays = r.rays;
    t.stillFrames = mStillFrames;
    graph.AddPass(
        "PathTracer.HybridShadowTemporal", kPassFlags,
        [&](rdg::PassBuilder& b)
        {
            for (rdg::TextureRef in : {rays, depth, normal, motion, pastDepth, pastNormal, pastHistory, pastSunMean})
            {
                if (in.IsValid())
                {
                    b.Read(in, Access::SRVCompute);
                }
            }
            b.Write(shadowHistory, Access::UAVCompute);
            b.Write(sunMean, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx) mutable
        {
            t.rays = ctx.SRV(rays);
            t.depth = ctx.SRV(depth);
            t.normal = ctx.SRV(normal);
            t.motion = ctx.SRV(motion);
            if (pastHistory.IsValid())
            {
                t.previousDepth = ctx.SRV(pastDepth);
                t.previousNormal = ctx.SRV(pastNormal);
                t.previousHistory = ctx.SRV(pastHistory);
                t.previousSunMean = ctx.SRV(pastSunMean);
            }
            t.history = ctx.UAV(shadowHistory);
            t.sunMean = ctx.UAV(sunMean);
            ctx.cmd.SetPipeline(temporalPipeline);
            ctx.cmd.PushConstants(&t, sizeof(t));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });

    // The visibility over the surface, in two passes.
    const rhi::PipelineHandle filterPipeline = mFilterPipeline.Get(mDevice);
    AIR_CHECK(filterPipeline.IsValid(), "PathTracer.HybridShadowFilter did not compile");
    for (u32 pass = 0; pass < 2; ++pass)
    {
        const rdg::TextureRef input = pass == 0 ? shadowHistory : filtered;
        const rdg::TextureRef output = pass == 0 ? filtered : shadow;
        gpu::HybridFilterConstants c{};
        c.frameData = scene.frameData;
        c.frameSlot = scene.frameSlot;
        c.pass = pass;
        c.taps = kFilterTaps[pass];
        c.strength = std::max(frame.filter, 0.0f);
        c.sunTanRadius = frame.sunTanRadius;
        c.pixelScale = frame.pixelScale;
        graph.AddPass(
            "PathTracer.HybridShadowFilter", kPassFlags,
            [&](rdg::PassBuilder& b)
            {
                b.Read(input, Access::SRVCompute);
                if (pass != 0)
                {
                    b.Read(shadowHistory, Access::SRVCompute);
                }
                b.Read(depth, Access::SRVCompute);
                b.Read(normal, Access::SRVCompute);
                b.Write(output, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                c.input = ctx.SRV(input);
                c.output = ctx.UAV(output);
                c.history = ctx.SRV(shadowHistory);
                c.depth = ctx.SRV(depth);
                c.normal = ctx.SRV(normal);
                ctx.cmd.SetPipeline(filterPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });
    }
}

void HybridDirect::AddAirPasses(rdg::RenderGraph& graph, const gpu::TraceConstants& scene, rdg::TextureRef depth,
                                rdg::TextureRef sunLight, rdg::TextureRef motion, const Frame& frame, bool history,
                                const CloudMarcher* clouds)
{
    const u32 cell = AirCell(frame.airCell);
    const u32 cellsX = (frame.width + cell - 1) / cell;
    const u32 cellsY = (frame.height + cell - 1) / cell;
    if (mAirCell != cell || !mAirHistory[0].IsValid())
    {
        ReleaseAirHistory();
        for (u32 i = 0; i < 2; ++i)
        {
            mAirHistory[i] = mDevice.CreateTexture(
                {.format = rhi::Format::RGBA32_FLOAT,
                 .width = cellsX,
                 .height = cellsY,
                 .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                 .debugName = i == 0 ? "PathTracer.HybridAirHistory[0]" : "PathTracer.HybridAirHistory[1]"});
        }
        mAirCell = cell;
    }
    // The other textures' [mCurrent] flipped in AddPasses: this frame writes the one last frame did not.
    const u32 now = mCurrent ^ 1u;
    const rdg::TextureRef cells = graph.ImportTexture(mAirHistory[now], mAirHistoryAccess[now], kRest);
    mAirHistoryAccess[now] = kRest;
    rdg::TextureRef past;
    if (history && mAirValid)
    {
        past = graph.ImportTexture(mAirHistory[now ^ 1u], mAirHistoryAccess[now ^ 1u], kRest);
        mAirHistoryAccess[now ^ 1u] = kRest;
    }
    mAirValid = true;
    mAirCells = cells;
    const rdg::TextureRef rays =
        graph.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                             .width = cellsX,
                             .height = cellsY,
                             .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                             .debugName = "PathTracer.HybridAirRays"});
    gpu::HybridAirConstants a{};
    a.frameData = scene.frameData;
    a.frameSlot = scene.frameSlot;
    a.tlas = scene.tlas;
    a.instances = scene.instances;
    a.materials = scene.materials;
    a.lights = scene.lights;
    a.instanceLights = scene.instanceLights;
    a.lightTree = scene.lightTree;
    a.bsdfLut = scene.bsdfLut;
    a.skyTable = scene.skyTable;
    a.cell = cell;
    a.motion = air::gpu::kInvalidIndex;
    a.previousHistory = air::gpu::kInvalidIndex;
    a.history = air::gpu::kInvalidIndex;
    a.maxFrames = std::max(frame.airFrames, 1u);
    a.movingFrames = std::max(frame.airMovingFrames, 1u);
    a.stillFrames = mStillFrames;

    const rhi::PipelineHandle rayPipeline = mAirRayPipeline.Get(mDevice);
    AIR_CHECK(rayPipeline.IsValid(), "PathTracer.HybridAirRays did not compile");
    graph.AddPass(
        "PathTracer.HybridAirRays", kPassFlags,
        [&](rdg::PassBuilder& b)
        {
            b.Read(depth, Access::SRVCompute);
            b.Read(sunLight, Access::SRVCompute);
            if (clouds)
            {
                clouds->DeclareReads(b);
            }
            b.Write(rays, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx) mutable
        {
            a.depth = ctx.SRV(depth);
            a.sunLight = ctx.SRV(sunLight);
            a.rays = ctx.UAV(rays);
            ctx.cmd.SetPipeline(rayPipeline);
            ctx.cmd.PushConstants(&a, sizeof(a));
            ctx.cmd.Dispatch((cellsX + 7) / 8, (cellsY + 7) / 8, 1);
        });

    const rhi::PipelineHandle temporalPipeline = mAirTemporalPipeline.Get(mDevice);
    AIR_CHECK(temporalPipeline.IsValid(), "PathTracer.HybridAirTemporal did not compile");
    graph.AddPass(
        "PathTracer.HybridAirTemporal", kPassFlags,
        [&](rdg::PassBuilder& b)
        {
            for (rdg::TextureRef in : {rays, depth, sunLight, motion, past})
            {
                if (in.IsValid())
                {
                    b.Read(in, Access::SRVCompute);
                }
            }
            b.Write(cells, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx) mutable
        {
            a.rays = ctx.SRV(rays);
            a.depth = ctx.SRV(depth);
            a.sunLight = ctx.SRV(sunLight);
            a.motion = ctx.SRV(motion);
            if (past.IsValid())
            {
                a.previousHistory = ctx.SRV(past);
            }
            a.history = ctx.UAV(cells);
            ctx.cmd.SetPipeline(temporalPipeline);
            ctx.cmd.PushConstants(&a, sizeof(a));
            ctx.cmd.Dispatch((cellsX + 7) / 8, (cellsY + 7) / 8, 1);
        });
}

rdg::TextureRef HybridDirect::AddDirectLightPass(rdg::RenderGraph& graph, const gpu::TraceConstants& scene,
                                                 rdg::TextureRef samples, const Frame& frame, rdg::TextureRef airLight)
{
    AIR_CHECK(mSunLight.IsValid(), "PathTracer.HybridDirectLight before the hybrid's passes");
    const rhi::PipelineHandle pipeline = mComposePipeline.Get(mDevice);
    AIR_CHECK(pipeline.IsValid(), "PathTracer.HybridCompose did not compile");
    const rdg::TextureRef sunLight = mSunLight;
    const rdg::TextureRef rays = mRays;
    const rdg::TextureRef visibility = mVisibility;
    const rdg::TextureRef depth = mDepth;
    const rdg::TextureRef airCells = frame.ownFrame && frame.air ? mAirCells : rdg::TextureRef{};
    const rdg::TextureRef airOut = airCells.IsValid() ? airLight : rdg::TextureRef{};
    const u32 width = frame.width;
    const u32 height = frame.height;
    rdg::TextureRef direct;
    if (frame.ownFrame)
    {
        direct = graph.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                      .width = width,
                                      .height = height,
                                      .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                      .debugName = "PathTracer.DirectLight"});
    }
    gpu::HybridComposeConstants c = ComposeConstants(
        scene, frame.rate, gpu::kHybridComposeSun | (airCells.IsValid() ? gpu::kHybridComposeAir : 0u));
    c.airCell = mAirCell;
    graph.AddPass(
        "PathTracer.HybridDirectLight", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(sunLight, Access::SRVCompute);
            b.Read(rays, Access::SRVCompute);
            b.Read(visibility, Access::SRVCompute);
            if (airCells.IsValid())
            {
                b.Read(depth, Access::SRVCompute);
                b.Read(airCells, Access::SRVCompute);
            }
            b.Write(samples, Access::UAVCompute);
            for (rdg::TextureRef out : {direct, airOut})
            {
                if (out.IsValid())
                {
                    b.Write(out, Access::UAVCompute);
                }
            }
        },
        [=](rdg::PassContext& ctx) mutable
        {
            c.frame = ctx.UAV(samples);
            c.sunLight = ctx.SRV(sunLight);
            c.visibility = ctx.SRV(visibility);
            c.rays = ctx.SRV(rays);
            if (direct.IsValid())
            {
                c.direct = ctx.UAV(direct);
            }
            if (airCells.IsValid())
            {
                c.depth = ctx.SRV(depth);
                c.airHistory = ctx.SRV(airCells);
            }
            if (airOut.IsValid())
            {
                c.airLight = ctx.UAV(airOut);
            }
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });
    mSunLight = {};
    mRays = {};
    mVisibility = {};
    mDepth = {};
    mAirCells = {};
    return direct;
}

void HybridDirect::AddComposePass(rdg::RenderGraph& graph, const gpu::TraceConstants& scene, rdg::TextureRef samples,
                                  rdg::TextureRef direct, const HybridIndirect& indirect, rdg::TextureRef diffuseSignal,
                                  rdg::TextureRef specularSignal, const Frame& frame)
{
    const bool show = frame.ownFrame && frame.showDirect && direct.IsValid();
    const HybridIndirect parts = frame.ownFrame && !show ? indirect : HybridIndirect{};
    if (!parts.diffuse.IsValid() && !parts.specular.IsValid() && !show)
    {
        return;
    }
    const rhi::PipelineHandle pipeline = mComposePipeline.Get(mDevice);
    AIR_CHECK(pipeline.IsValid(), "PathTracer.HybridCompose did not compile");
    const bool signals = diffuseSignal.IsValid() && specularSignal.IsValid();
    gpu::HybridComposeConstants c = ComposeConstants(scene, frame.rate, signals ? gpu::kHybridComposeSignals : 0u);
    const u32 width = frame.width;
    const u32 height = frame.height;
    const rdg::TextureRef shown = show ? direct : rdg::TextureRef{};
    graph.AddPass(
        "PathTracer.HybridCompose", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            for (rdg::TextureRef in : {parts.diffuse, parts.specular, shown})
            {
                if (in.IsValid())
                {
                    b.Read(in, Access::SRVCompute);
                }
            }
            b.Write(samples, Access::UAVCompute);
            if (signals)
            {
                b.Write(diffuseSignal, Access::UAVCompute);
                b.Write(specularSignal, Access::UAVCompute);
            }
        },
        [=](rdg::PassContext& ctx) mutable
        {
            c.frame = ctx.UAV(samples);
            if (shown.IsValid())
            {
                c.directIn = ctx.SRV(shown);
            }
            if (parts.diffuse.IsValid())
            {
                c.indirectDiffuse = ctx.SRV(parts.diffuse);
            }
            if (parts.specular.IsValid())
            {
                c.indirectSpecular = ctx.SRV(parts.specular);
            }
            if (signals)
            {
                c.diffuseSignal = ctx.UAV(diffuseSignal);
                c.specularSignal = ctx.UAV(specularSignal);
            }
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });
}

} // namespace air::pt
