#include "Grass.h"

#include "air/core/Assert.h"
#include "air/renderer/shader/DynamicsShared.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace air::pt
{

using rhi::Access;

namespace
{

// Where the window of `size` texels of `texel` metres starts that centres on x.
i32 WindowOrigin(float x, float texel, u32 size)
{
    return i32(std::floor(x / texel)) - i32(size / 2);
}

// The wind as the blades follow it: its slow changes, not its fast ones. A blade is a damped spring of some 1.2 Hz
// that keeps no state here (the blades are made again every frame), so each wave of the field is weakened by how fast
// it changes at a point (its drift with the mean wind and its churn, as renderer::MakeWindData advances its phase),
// as such a spring's response falls above its own frequency. Unfiltered, the small eddies shook the blades at 7 Hz
// and more: a different pose every frame, which the denoiser smeared.
air::gpu::WindData BladeWind(const air::gpu::WindData& wind)
{
    constexpr float kResponse = 2.0f * 3.14159265f * 1.2f; // radians per second
    air::gpu::WindData out = wind;
    const auto weaken = [](float rate) { return 1.0f / (1.0f + (rate / kResponse) * (rate / kResponse)); };
    for (air::gpu::WindMode& m : out.eddies)
    {
        const float k = hlsl::length(m.wave);
        const float drift = m.wave.x * wind.mean.x + m.wave.z * wind.mean.z;
        m.amplitude = m.amplitude * weaken(std::abs(0.5f * k * wind.turbulence * wind.speed - drift));
    }
    for (hlsl::float4& g : out.gusts)
    {
        const float k = std::sqrt(g.x * g.x + g.y * g.y);
        const float drift = g.x * wind.mean.x + g.y * wind.mean.z;
        g.w *= weaken(std::abs(0.15f * k * wind.speed - drift));
    }
    return out;
}

} // namespace

Grass::Grass(rhi::Device& device) : mDevice(device) {}

Grass::~Grass()
{
    for (rhi::TextureHandle t : {mGroundMap, mGroundColor, mTrampleMap})
    {
        if (t.IsValid())
        {
            mDevice.DestroyTexture(t);
        }
    }
    mMaps.Destroy(mDevice);
    mCull.Destroy(mDevice);
    mBlades.Destroy(mDevice);
}

void Grass::Initialize(const std::filesystem::path& shaderDir)
{
    mMaps.Load(mDevice, shaderDir, "GrassMaps.cs", "PathTracer.GrassMaps", sizeof(gpu::GrassMapConstants));
    mCull.Load(mDevice, shaderDir, "GrassCull.cs", "PathTracer.GrassCull", sizeof(gpu::GrassCullConstants));
    rhi::GraphicsPipelineDesc blades;
    blades.colorFormats = {rhi::Format::RG32_UINT};
    blades.depthFormat = rhi::Format::D32_FLOAT;
    blades.pushConstantBytes = sizeof(gpu::GrassDrawConstants);
    blades.debugName = "PathTracer.GrassBlades";
    mBlades.Load(mDevice, shaderDir, blades, "GrassBlades.ms", "RasterClusterIds.ps");
}

bool Grass::IsAvailable() const
{
    const rhi::DeviceCaps& caps = mDevice.GetCapabilities();
    return caps.meshShaders && caps.rayTracing && mMaps.IsAvailable() && mCull.IsAvailable() && mBlades.IsAvailable();
}

bool Grass::Grows(const renderer::SceneDesc& desc)
{
    return std::any_of(desc.materials.begin(), desc.materials.end(),
                       [](const renderer::Material& m) { return m.grass > 0.0f; });
}

void Grass::CreateMaps()
{
    const auto texture = [&](rhi::Format format, u32 size, const char* name)
    {
        return mDevice.CreateTexture({.format = format,
                                      .width = size,
                                      .height = size,
                                      .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                      .debugName = name});
    };
    mGroundMap = texture(rhi::Format::RGBA32_FLOAT, gpu::kGrassMapSize, "PathTracer.GrassGround");
    mGroundColor = texture(rhi::Format::RGBA16_FLOAT, gpu::kGrassMapSize, "PathTracer.GrassGroundColor");
    mTrampleMap = texture(rhi::Format::RGBA16_FLOAT, gpu::kTrampleMapSize, "PathTracer.GrassTrample");
    mGroundAccess = Access::None;
    mTrampleAccess = Access::None;
}

Grass::Output Grass::AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene,
                               const renderer::Blackboard& blackboard, const GrassSettings& settings, hlsl::float3 eye,
                               const hlsl::float4 clip[4], rdg::TextureRef visibility, rdg::TextureRef depth,
                               u32 frameData, u32 frameSlot, gpu::GrassData& data)
{
    Output out;
    data = {};
    data.groundMap = air::gpu::kInvalidIndex;
    data.groundColor = air::gpu::kInvalidIndex;
    data.trampleMap = air::gpu::kInvalidIndex;
    if (!settings.enabled || !scene.desc || !IsAvailable() || !Grows(*scene.desc) || !scene.tlas.IsValid())
    {
        mStarted = false;
        return out;
    }
    if (!mGroundMap.IsValid())
    {
        CreateMaps();
    }

    // The render origin moved (docs/architecture.md §8.29): what the frame before left is moved with it, by whole
    // texels (the origin's steps are kilometres), so that only texels new to the maps' windows start again, the trample
    // map keeps what it holds where it was in the world, and the wind blows on as it did (renderer::PlaceWind).
    air::gpu::WindData before = mWind;
    if (mStarted && !(scene.origin == mOrigin))
    {
        const renderer::WorldPosition step = scene.origin - mOrigin;
        mGroundOrigin[0] -= i32(std::llround(step.x / double(gpu::kGrassMapTexel)));
        mGroundOrigin[1] -= i32(std::llround(step.z / double(gpu::kGrassMapTexel)));
        mTrampleOrigin[0] -= i32(std::llround(step.x / double(gpu::kTrampleMapTexel)));
        mTrampleOrigin[1] -= i32(std::llround(step.z / double(gpu::kTrampleMapTexel)));
        renderer::PlaceWind(before, step.x, step.y, step.z);
    }
    mOrigin = scene.origin;

    // The wind's field this frame (the scene's wind, on the scene's clock: the dynamics' time steps, placed like the
    // dynamics' where the render origin moved since the scene was made: the same air), and the phases of the frame
    // before for the blades' motion vectors.
    mClock.Advance(scene.desc->dynamics.wind, std::clamp(double(scene.timeStep), 0.0, 0.05));
    mWind = renderer::MakeWindData(scene.desc->dynamics.wind, mClock);
    const renderer::WorldPosition moved = scene.origin - scene.desc->origin;
    renderer::PlaceWind(mWind, moved.x, moved.y, moved.z);
    const air::gpu::WindData& previous = mStarted ? before : mWind;
    float phases[16] = {};
    for (u32 i = 0; i < air::gpu::kWindEddyModes; ++i)
    {
        phases[i] = previous.eddies[i].phase;
    }
    for (u32 i = 0; i < air::gpu::kWindGustModes; ++i)
    {
        phases[12 + i] = previous.gusts[i].z;
    }
    std::memcpy(data.previousPhases, phases, sizeof(phases));
    data.wind = BladeWind(mWind);

    const i32 groundOrigin[2] = {WindowOrigin(eye.x, gpu::kGrassMapTexel, gpu::kGrassMapSize),
                                 WindowOrigin(eye.z, gpu::kGrassMapTexel, gpu::kGrassMapSize)};
    const i32 trampleOrigin[2] = {WindowOrigin(eye.x, gpu::kTrampleMapTexel, gpu::kTrampleMapSize),
                                  WindowOrigin(eye.z, gpu::kTrampleMapTexel, gpu::kTrampleMapSize)};
    // The ground everywhere again after a scene change (its version: what the image depends on, its geometry's:
    // streaming); the trample map only for another scene (what pressed the blades is not the geometry's).
    const bool restart = !mStarted || scene.version != mSceneVersion;
    const bool all = restart || scene.geometryVersion != mGeometryVersion;
    mSceneVersion = scene.version;
    mGeometryVersion = scene.geometryVersion;

    data.enabled = 1;
    data.groundOriginX = groundOrigin[0];
    data.groundOriginZ = groundOrigin[1];
    data.trampleOriginX = trampleOrigin[0];
    data.trampleOriginZ = trampleOrigin[1];
    data.density = std::max(settings.density, 0.0f);
    data.height = std::max(settings.height, 0.01f);
    data.width = std::max(settings.width, 0.0005f);
    // Within the ground map, whose texels the patches' boxes and blades read (a patch's width and a blade's lean).
    const float mapReach = 0.5f * float(gpu::kGrassMapSize) * gpu::kGrassMapTexel - 2.0f;
    data.radius = std::clamp(settings.radius, 1.0f, mapReach);
    data.fullDistance = std::clamp(settings.fullDistance, 0.5f, data.radius);
    data.sink = 0.02f;
    data.translucency = std::clamp(settings.translucency, 0.0f, 1.0f);
    data.stiffness = std::max(settings.stiffness, 0.0f);
    data.originX = i32(std::floor(scene.origin.x));
    data.originZ = i32(std::floor(scene.origin.z));
    data.camera = {eye.x, eye.y, eye.z, 0.0f};

    // Per material its grass density, for the ground map's rays.
    const std::vector<renderer::Material>& materials = scene.desc->materials;
    const rdg::UploadAllocator::Allocation table = graph.AllocateUpload(std::max<u64>(materials.size(), 1) * 4, 16);
    for (size_t i = 0; i < materials.size(); ++i)
    {
        const float density = std::max(materials[i].grass, 0.0f);
        std::memcpy(static_cast<u8*>(table.cpu) + i * 4, &density, 4);
    }

    out.groundMap = graph.ImportTexture(mGroundMap, mGroundAccess, Access::SRVCompute);
    out.groundColor = graph.ImportTexture(mGroundColor, mGroundAccess, Access::SRVCompute);
    out.trampleMap = graph.ImportTexture(mTrampleMap, mTrampleAccess, Access::SRVCompute);
    mGroundAccess = Access::SRVCompute;
    mTrampleAccess = Access::SRVCompute;
    data.groundMap = mDevice.GetBindlessSRV(mGroundMap);
    data.groundColor = mDevice.GetBindlessSRV(mGroundColor);
    data.trampleMap = mDevice.GetBindlessSRV(mTrampleMap);

    gpu::GrassMapConstants maps{};
    maps.frameData = frameData;
    maps.frameSlot = frameSlot;
    maps.tlas = mDevice.GetBindlessSRV(scene.tlas);
    maps.instances = mDevice.GetBindlessSRV(scene.instances);
    maps.materials = mDevice.GetBindlessSRV(scene.materials);
    maps.textureSets = mDevice.GetBindlessSRV(scene.textureSetTable);
    maps.grassTable = table.srv;
    maps.grassTableOffset = u32(table.offset);
    maps.materialCount = u32(materials.size());
    maps.colliders = air::gpu::kInvalidIndex;
    maps.colliderCount = air::gpu::kMaxColliders;
    maps.flags = all ? gpu::kGrassMapAll : 0u;
    maps.timeStep = std::clamp(scene.timeStep, 0.0f, 0.05f);
    maps.previousGroundOriginX = mGroundOrigin[0];
    maps.previousGroundOriginZ = mGroundOrigin[1];
    maps.previousTrampleOriginX = mTrampleOrigin[0];
    maps.previousTrampleOriginZ = mTrampleOrigin[1];
    maps.top = eye.y + 500.0f;
    mGroundOrigin[0] = groundOrigin[0];
    mGroundOrigin[1] = groundOrigin[1];
    mTrampleOrigin[0] = trampleOrigin[0];
    mTrampleOrigin[1] = trampleOrigin[1];
    mStarted = true;

    const std::optional<rdg::BufferRef> tlasBuilt = blackboard.FindBuffer(renderer::slots::kSceneTlasBuilt);
    const std::optional<rdg::BufferRef> colliders = blackboard.FindBuffer(renderer::slots::kDynamicsColliders);
    const rhi::PipelineHandle mapsPipeline = mMaps.Get(mDevice);
    const rdg::TextureRef groundMap = out.groundMap;
    const rdg::TextureRef groundColor = out.groundColor;
    const rdg::TextureRef trampleMap = out.trampleMap;
    graph.AddPass(
        "PathTracer.GrassGround", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            if (tlasBuilt)
            {
                b.Read(*tlasBuilt, Access::SRVCompute);
            }
            b.Write(groundMap, Access::UAVCompute);
            b.Write(groundColor, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassMapConstants c = maps;
            c.mode = 0;
            c.groundMap = ctx.UAV(groundMap);
            c.groundColor = ctx.UAV(groundColor);
            ctx.cmd.SetPipeline(mapsPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(gpu::kGrassMapSize / 8, gpu::kGrassMapSize / 8, 1);
        });
    graph.AddPass(
        "PathTracer.GrassTrample", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(groundMap, Access::SRVCompute);
            if (colliders)
            {
                b.Read(*colliders, Access::SRVCompute);
            }
            b.Write(trampleMap, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassMapConstants c = maps;
            c.mode = 1;
            c.flags = restart ? gpu::kGrassMapAll : 0u;
            c.trampleMap = ctx.UAV(trampleMap);
            c.colliders = colliders ? ctx.SRV(*colliders) : air::gpu::kInvalidIndex;
            ctx.cmd.SetPipeline(mapsPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(gpu::kTrampleMapSize / 8, gpu::kTrampleMapSize / 8, 1);
        });

    // The patches around the camera into mesh shader groups, then their dispatch.
    const u32 patches = 2u * u32(std::ceil(data.radius / gpu::kGrassPatchSize)) + 1u;
    gpu::GrassCullConstants cull{};
    cull.frameData = frameData;
    cull.frameSlot = frameSlot;
    std::memcpy(cull.clip, clip, sizeof(cull.clip));
    cull.patches = patches;
    cull.firstPatchX = i32(std::floor(eye.x / gpu::kGrassPatchSize)) - i32(patches / 2);
    cull.firstPatchZ = i32(std::floor(eye.z / gpu::kGrassPatchSize)) - i32(patches / 2);
    const u32 zeros[8] = {};
    const rdg::BufferRef args = graph.UploadBuffer(
        {.size = sizeof(zeros),
         .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource | rhi::BufferUsage::Indirect,
         .debugName = "PathTracer.GrassArgs"},
        zeros, sizeof(zeros));
    const rdg::BufferRef records =
        graph.CreateBuffer({.size = u64(gpu::kGrassMaxGroups) * 8,
                            .stride = 8,
                            .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                            .debugName = "PathTracer.GrassRecords"});
    const rhi::PipelineHandle cullPipeline = mCull.Get(mDevice);
    graph.AddPass(
        "PathTracer.GrassCull", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(groundMap, Access::SRVCompute);
            b.Read(trampleMap, Access::SRVCompute);
            b.Write(records, Access::UAVCompute);
            b.Write(args, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassCullConstants c = cull;
            c.records = ctx.UAV(records);
            c.args = ctx.UAV(args);
            ctx.cmd.SetPipeline(cullPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((patches * patches + 63) / 64, 1, 1);
        });
    graph.AddPass(
        "PathTracer.GrassArgs", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b) { b.Write(args, Access::UAVCompute); },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassCullConstants c = cull;
            c.mode = gpu::kGrassCullArgs;
            c.args = ctx.UAV(args);
            ctx.cmd.SetPipeline(cullPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(1, 1, 1);
        });

    // The blades into the visibility buffer, after everything PrimaryRaster drew.
    gpu::GrassDrawConstants draw{};
    std::memcpy(draw.clip, clip, sizeof(draw.clip));
    draw.frameData = frameData;
    draw.frameSlot = frameSlot;
    const rhi::PipelineHandle bladesPipeline = mBlades.Get(mDevice);
    graph.AddPass(
        "PathTracer.GrassBlades", rdg::PassFlags::Raster,
        [&](rdg::PassBuilder& b)
        {
            b.Read(groundMap, Access::SRVGraphics);
            b.Read(groundColor, Access::SRVGraphics);
            b.Read(trampleMap, Access::SRVGraphics);
            b.Read(records, Access::SRVGraphics);
            b.Read(args, Access::IndirectArgs | Access::SRVGraphics); // the groups read the count through an SRV
            b.Write(visibility, Access::RenderTarget);
            b.Write(depth, Access::DepthWrite);
        },
        [=](rdg::PassContext& ctx)
        {
            rhi::RenderingDesc targets;
            targets.colors[0] = ctx.Get(visibility);
            targets.colorCount = 1;
            targets.depth = ctx.Get(depth);
            ctx.cmd.BeginRendering(targets);
            gpu::GrassDrawConstants c = draw;
            c.records = ctx.SRV(records);
            c.args = ctx.SRV(args);
            ctx.cmd.SetPipeline(bladesPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.DispatchMeshIndirect(ctx.Get(args), 16);
            ctx.cmd.EndRendering();
        });
    return out;
}

void Grass::DeclareReads(rdg::PassBuilder& builder, const Output& output)
{
    if (output.groundMap.IsValid())
    {
        builder.Read(output.groundMap, Access::SRVCompute);
        builder.Read(output.groundColor, Access::SRVCompute);
        builder.Read(output.trampleMap, Access::SRVCompute);
    }
}

} // namespace air::pt
