#include "Grass.h"

#include "air/core/Assert.h"
#include "air/renderer/shader/DynamicsShared.h"

#include <algorithm>
#include <array>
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

float LevelTexel(float texel, u32 level)
{
    return texel * float(1u << level);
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

// Where the gust fronts' lattices lie for the air that `clock` says has passed: per octave and axis what a coordinate
// over the octave's size adds, whole cells and the rest (GrassMaps.hlsl's GustFronts).
void PlaceGusts(const renderer::WindClock& clock, const renderer::WorldPosition& origin, i32 cells[4], float rest[4])
{
    const double sizes[2] = {gpu::kGrassGustSize0, gpu::kGrassGustSize1};
    // The narrow ones overtake the broad: the pattern changes as it goes.
    const double speeds[2] = {1.0, 1.25};
    for (u32 octave = 0; octave < 2; ++octave)
    {
        const double at[2] = {(std::floor(origin.x) - clock.driftX * speeds[octave]) / sizes[octave],
                              (std::floor(origin.z) - clock.driftZ * speeds[octave]) / sizes[octave]};
        for (u32 axis = 0; axis < 2; ++axis)
        {
            const double cell = std::floor(at[axis]);
            // The lattice is hashed: only its low bits count, hours of wind keep within them.
            cells[2 * octave + axis] = i32(i64(cell) & 0x3FFFFFFF);
            rest[2 * octave + axis] = float(at[axis] - cell);
        }
    }
}

} // namespace

Grass::Grass(rhi::Device& device) : mDevice(device), mSunShadows(device) {}

Grass::~Grass()
{
    for (rhi::TextureHandle t :
         {mGroundHeight, mGroundCover, mGroundColor, mGroundHeads, mWindMap, mTrampleMap, mSettledMap})
    {
        if (t.IsValid())
        {
            mDevice.DestroyTexture(t);
        }
    }
    if (mPlantQuads.IsValid())
    {
        mDevice.DestroyBuffer(mPlantQuads);
    }
    mMaps.Destroy(mDevice);
    mCull.Destroy(mDevice);
    mSurfaces.Destroy(mDevice);
    mLight.Destroy(mDevice);
    mBlades.Destroy(mDevice);
    mPlants.Destroy(mDevice);
}

void Grass::Initialize(const std::filesystem::path& shaderDir)
{
    mMaps.Load(mDevice, shaderDir, "GrassMaps.cs", "Grass.Maps", sizeof(gpu::GrassMapConstants));
    mCull.Load(mDevice, shaderDir, "GrassCull.cs", "Grass.Cull", sizeof(gpu::GrassCullConstants));
    mSurfaces.Load(mDevice, shaderDir, "GrassSurfaces.cs", "Grass.Surfaces", sizeof(gpu::GrassSurfaceConstants));
    mLight.Load(mDevice, shaderDir, "GrassLight.cs", "Grass.Light", sizeof(gpu::GrassLightConstants));
    mSunShadows.Initialize(shaderDir);
    rhi::GraphicsPipelineDesc desc;
    desc.colorFormats = {rhi::Format::RG32_UINT};
    desc.depthFormat = rhi::Format::D32_FLOAT;
    desc.pushConstantBytes = sizeof(gpu::GrassDrawConstants);
    desc.debugName = "Grass.Blades";
    mBlades.Load(mDevice, shaderDir, desc, "GrassBlades.ms", "GrassIds.ps");
    desc.debugName = "Grass.Plants";
    mPlants.Load(mDevice, shaderDir, desc, "GrassPlants.ms", "GrassIds.ps");
}

bool Grass::IsAvailable() const
{
    const rhi::DeviceCaps& caps = mDevice.GetCapabilities();
    return caps.meshShaders && caps.rayTracing && mMaps.IsAvailable() && mCull.IsAvailable() &&
           mSurfaces.IsAvailable() && mLight.IsAvailable() && mBlades.IsAvailable() && mPlants.IsAvailable();
}

bool Grass::Grows(const renderer::SceneDesc& desc)
{
    return std::any_of(desc.materials.begin(), desc.materials.end(),
                       [](const renderer::Material& m) { return m.grass > 0.0f; });
}

void Grass::CreateMaps()
{
    const auto texture = [&](rhi::Format format, u32 size, u32 levels, const char* name)
    {
        const rhi::TextureHandle map =
            mDevice.CreateTexture({.format = format,
                                   .width = size,
                                   .height = size,
                                   .depthOrArraySize = levels,
                                   .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                   .debugName = name});
        AIR_CHECK(map.IsValid(), "PathTracer: out of video memory for the grass's maps");
        return map;
    };
    mGroundHeight = texture(rhi::Format::RG32_FLOAT, gpu::kGrassMapSize, gpu::kGrassMapLevels, "Grass.Ground");
    mGroundCover = texture(rhi::Format::RGBA8_UNORM, gpu::kGrassMapSize, gpu::kGrassMapLevels, "Grass.GroundCover");
    mGroundColor = texture(rhi::Format::RGBA8_UNORM, gpu::kGrassMapSize, gpu::kGrassMapLevels, "Grass.GroundColor");
    mGroundHeads = texture(rhi::Format::RGBA8_UNORM, gpu::kGrassMapSize, gpu::kGrassMapLevels, "Grass.GroundHeads");
    mWindMap = texture(rhi::Format::RGBA16_FLOAT, gpu::kGrassWindSize, gpu::kGrassWindLevels, "Grass.Wind");
    mTrampleMap = texture(rhi::Format::RGBA16_FLOAT, gpu::kTrampleMapSize, 1, "Grass.Trample");
    mSettledMap = texture(rhi::Format::R16_FLOAT, gpu::kTrampleMapSize, 1, "Grass.Settled");
    mGroundAccess = Access::None;
    mWindAccess = Access::None;
    mTrampleAccess = Access::None;
    mSettledAccess = Access::None;
}

rdg::BufferRef Grass::PreparePlants(rdg::RenderGraph& graph, const renderer::GroundCover& cover)
{
    if (!mCover || !(*mCover == cover)) // the plants take the sward's colours, and its height hides their feet
    {
        mPlantSet = MakeGrassPlants(cover);
        if (mPlantQuads.IsValid())
        {
            mDevice.DestroyBuffer(mPlantQuads);
            mPlantQuads = {};
        }
        if (!mPlantSet.quads.empty())
        {
            const u64 bytes = mPlantSet.quads.size() * sizeof(gpu::GrassPlantQuad);
            mPlantQuads = mDevice.CreateBuffer({.size = bytes,
                                                .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::CopyDst,
                                                .debugName = "Grass.PlantQuads"});
            AIR_CHECK(mPlantQuads.IsValid(), "PathTracer: out of video memory for the grass's plants");
            mPlantQuadsAccess = Access::None;
        }
        mCover = cover;
    }
    if (!mPlantQuads.IsValid())
    {
        return {};
    }
    const bool fresh = mPlantQuadsAccess == Access::None;
    const rdg::BufferRef quads = graph.ImportBuffer(mPlantQuads, mPlantQuadsAccess, Access::SRVCompute);
    mPlantQuadsAccess = Access::SRVCompute;
    if (fresh)
    {
        graph.UploadToBuffer(quads, 0, mPlantSet.quads.data(), mPlantSet.quads.size() * sizeof(gpu::GrassPlantQuad));
    }
    return quads;
}

bool Grass::HasSwayingPlants(const renderer::GpuScene& scene)
{
    if (scene.desc && (scene.serial != mSwaysScene || scene.version != mSwaysVersion))
    {
        mSwaysScene = scene.serial;
        mSwaysVersion = scene.version;
        mSways = std::ranges::any_of(scene.desc->clusterInstances,
                                     [](const renderer::ClusterInstance& in) { return in.sway.Moves(); });
    }
    return scene.desc && (mSways || scene.streamedPlantsSway);
}

PrimaryRaster::Sway Grass::BeginFrame(rdg::RenderGraph& graph, const renderer::GpuScene& scene,
                                      const renderer::Blackboard& blackboard, const GrassSettings& settings,
                                      gpu::FrameData& frame)
{
    mPending = {};
    frame.grass = {};
    frame.grass.sway = air::gpu::kInvalidIndex;
    const bool other = scene.serial != mScene; // (every scene's versions count from 1)
    mScene = scene.serial;
    const bool grows = settings.enabled && scene.desc && Grows(*scene.desc);
    const bool sways = settings.sway && HasSwayingPlants(scene);
    if ((!grows && !sways) || !IsAvailable() || !scene.tlas.IsValid())
    {
        mStarted = false;
        return {};
    }
    if (!mGroundHeight.IsValid())
    {
        CreateMaps();
    }
    const renderer::GroundCover& cover = scene.desc->groundCover;
    const hlsl::float3 eye = {frame.camera.position.x, frame.camera.position.y, frame.camera.position.z};

    // The render origin moved (docs/architecture.md §8.29): what the frame before left is moved with it, by whole
    // texels (the origin's steps are kilometres), so that only texels new to the maps' windows start again, the trample
    // map keeps what it holds where it was in the world, and the wind blows on as it did (renderer::PlaceWind).
    air::gpu::WindData before = mWind;
    if (mStarted && !(scene.origin == mOrigin))
    {
        const renderer::WorldPosition step = scene.origin - mOrigin;
        mGroundWindows.MoveOrigin(step.x, step.z);
        mTrampleWindow[0] -= i32(std::llround(step.x / double(gpu::kTrampleMapTexel)));
        mTrampleWindow[1] -= i32(std::llround(step.z / double(gpu::kTrampleMapTexel)));
        renderer::PlaceWind(before, step.x, step.y, step.z);
    }
    mOrigin = scene.origin;

    // The wind's field this frame (the scene's wind, on the scene's clock: the dynamics' time steps, placed like the
    // dynamics' where the render origin moved since the scene was made: the same air), and the phases of the frame
    // before for the plants' motion vectors.
    const double seconds = std::clamp(double(scene.timeStep), 0.0, 0.05);
    mPreviousClock = mStarted ? mClock : renderer::WindClock{};
    mClock.Advance(scene.desc->dynamics.wind, seconds);
    if (!mStarted)
    {
        mPreviousClock = mClock;
    }
    mTime = std::fmod(mTime + seconds, double(gpu::kGrassTimeWrap));
    mWind = renderer::MakeWindData(scene.desc->dynamics.wind, mClock);
    const renderer::WorldPosition moved = scene.origin - scene.desc->origin;
    renderer::PlaceWind(mWind, moved.x, moved.y, moved.z);
    const air::gpu::WindData& previous = mStarted ? before : mWind;

    // Another scene starts all maps again. Where this one changes (its version: what the image depends on, a sun that
    // moves as well) or its geometry streams and the ground's levels of detail change under the maps, their rows' turns
    // follow: in a tenth of a second near the camera while it does. What is pressed down stays so.
    const bool restart = !mStarted || other;
    if (restart || scene.version != mSceneVersion || scene.geometryVersion != mGeometryVersion)
    {
        mSettling = 16;
    }
    mSettling = mSettling > 0 ? mSettling - 1 : 0;
    mSceneVersion = scene.version;
    mGeometryVersion = scene.geometryVersion;

    // What the parameters leave open (0) the scene's cover says.
    const auto choose = [](float parameter, float own) { return parameter > 0.0f ? parameter : own; };
    const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(gpu::GrassFrame), 16);
    gpu::GrassFrame& d = mPending.data;
    d.eye = eye;
    d.pixelAngle = 2.0f * frame.camera.position.w / float(std::max(frame.height, 1u));
    d.forward = {frame.camera.forward.x, frame.camera.forward.y, frame.camera.forward.z};
    const hlsl::float3 sunRadiance = frame.sky.sunRadiance;
    const bool hasSun = sunRadiance.x + sunRadiance.y + sunRadiance.z > 0.0f;
    d.sun = hasSun ? frame.sky.sunDirection : hlsl::float3(0.0f, 1.0f, 0.0f);
    d.flags = hasSun ? gpu::kGrassHasSun : 0u;
    d.density = std::max(choose(settings.density, cover.density), 0.0f);
    d.height = std::max(choose(settings.height, cover.height), 0.01f);
    d.width = std::max(choose(settings.width, cover.width), 0.0005f);
    // Within the ground's coarsest map, whose texels the patches' boxes and blades read.
    const float mapReach =
        (0.5f * float(gpu::kGrassMapSize) - 4.0f) * LevelTexel(gpu::kGrassMapTexel, gpu::kGrassMapLevels - 1);
    d.radius = std::clamp(settings.radius, 1.0f, mapReach);
    // Finer pixels, a longer lens' or a larger picture's, show the plants further away.
    constexpr float kPixel = 0.0012f; // radians: 60 degrees across 720 rows
    const float zoom = std::clamp(kPixel / std::max(d.pixelAngle, 1e-6f), 1.0f, 2.0f);
    d.fullDistance = std::clamp(settings.fullDistance * zoom, 0.5f, d.radius);
    d.sink = 0.02f;
    d.translucency = std::clamp(settings.translucency, 0.0f, 1.0f);
    d.stiffness = std::max(settings.stiffness, 0.0f);
    d.fresh = cover.fresh;
    d.groundTint = std::clamp(cover.groundTint, 0.0f, 1.0f);
    d.dry = cover.dry;
    d.dryness = std::clamp(cover.dryness, 0.0f, 1.0f);
    d.tussock = std::clamp(cover.tussock, 0.0f, 1.0f);
    d.arch = std::clamp(cover.arch, 0.0f, 1.5f);
    d.gloss = std::clamp(cover.gloss, 0.0f, 1.0f);
    d.variety = std::clamp(cover.variety, 0.0f, 1.0f);
    d.gaps = std::clamp(cover.gaps, 0.0f, 1.0f);
    d.levels = std::clamp(u32(std::ceil(std::log2(d.radius / d.fullDistance))), 1u, gpu::kGrassMaxLevels);
    // A mean blade's area: its width falls from its base to its tip, and a third of them are short (MakeGrassBlade).
    d.leafArea = std::min(d.density, float(gpu::kGrassMaxBlades) / (gpu::kGrassPatchSize * gpu::kGrassPatchSize)) *
                 d.width * d.height * 0.74f * 0.86f;
    d.contact = std::clamp(100.0f * d.height, 12.0f, 40.0f);
    d.originX = i32(std::floor(scene.origin.x));
    d.originZ = i32(std::floor(scene.origin.z));
    std::memcpy(d.previousGroundWindow, mGroundWindows.at, sizeof(d.previousGroundWindow));
    std::memcpy(d.previousTrampleWindow, mTrampleWindow, sizeof(d.previousTrampleWindow));
    for (u32 level = 0; level < gpu::kGrassMapLevels; ++level)
    {
        const float texel = LevelTexel(gpu::kGrassMapTexel, level);
        mGroundWindows.at[2 * level] = WindowOrigin(eye.x, texel, gpu::kGrassMapSize);
        mGroundWindows.at[2 * level + 1] = WindowOrigin(eye.z, texel, gpu::kGrassMapSize);
        const float windTexel = LevelTexel(gpu::kGrassWindTexel, level);
        d.windWindow[2 * level] = WindowOrigin(eye.x, windTexel, gpu::kGrassWindSize);
        d.windWindow[2 * level + 1] = WindowOrigin(eye.z, windTexel, gpu::kGrassWindSize);
    }
    mTrampleWindow[0] = WindowOrigin(eye.x, gpu::kTrampleMapTexel, gpu::kTrampleMapSize);
    mTrampleWindow[1] = WindowOrigin(eye.z, gpu::kTrampleMapTexel, gpu::kTrampleMapSize);
    std::memcpy(d.groundWindow, mGroundWindows.at, sizeof(d.groundWindow));
    std::memcpy(d.groundPhase, mGroundWindows.phase, sizeof(d.groundPhase));
    std::memcpy(d.trampleWindow, mTrampleWindow, sizeof(d.trampleWindow));
    d.groundHeight = mDevice.GetBindlessSRV(mGroundHeight);
    d.groundCover = mDevice.GetBindlessSRV(mGroundCover);
    d.groundColor = mDevice.GetBindlessSRV(mGroundColor);
    d.groundHeads = mDevice.GetBindlessSRV(mGroundHeads);
    d.windMap = mDevice.GetBindlessSRV(mWindMap);
    d.trampleMap = mDevice.GetBindlessSRV(mTrampleMap);
    d.hzb = air::gpu::kInvalidIndex;
    d.time = float(mTime);
    d.previousTime = float(mTime - (mStarted ? seconds : 0.0));
    d.timeStep = float(seconds);
    PlaceGusts(mClock, scene.origin, d.gustCells, d.gustOffset);
    PlaceGusts(mPreviousClock, scene.origin, d.previousGustCells, d.previousGustOffset);
    float phases[16] = {};
    for (u32 i = 0; i < air::gpu::kWindEddyModes; ++i)
    {
        phases[i] = previous.eddies[i].phase;
    }
    for (u32 i = 0; i < air::gpu::kWindGustModes; ++i)
    {
        phases[12 + i] = previous.gusts[i].z;
    }
    std::memcpy(d.previousPhases, phases, sizeof(phases));
    d.wind = BladeWind(mWind);

    // Per material its grass density, for the ground maps' rays.
    const std::vector<renderer::Material>& materials = scene.desc->materials;
    const rdg::UploadAllocator::Allocation table = graph.AllocateUpload(std::max<u64>(materials.size(), 1) * 4, 16);
    for (size_t i = 0; i < materials.size(); ++i)
    {
        const float density = std::max(materials[i].grass, 0.0f);
        std::memcpy(static_cast<u8*>(table.cpu) + i * 4, &density, 4);
    }
    d.grassTable = table.srv;
    d.grassTableOffset = u32(table.offset);
    d.materialCount = u32(materials.size());

    // The plants: their layers and templates with the frame's data, their quads in a buffer of their own.
    d.headsFull = 1.0f;
    d.headsRadius = 1.0f;
    const rdg::BufferRef plantQuads = grows && settings.plants ? PreparePlants(graph, cover) : rdg::BufferRef{};
    if (plantQuads.IsValid())
    {
        std::vector<gpu::GrassPlantLayer> layers = mPlantSet.layers;
        d.plantCells = 0;
        for (gpu::GrassPlantLayer& l : layers)
        {
            l.fullDistance *= zoom;
            l.radius = std::min(l.radius * zoom, std::max(d.radius, l.radius));
            l.side = 2u * u32(std::ceil(l.radius / l.cell)) + 1u;
            l.firstCell = d.plantCells;
            d.plantCells += l.side * l.side;
        }
        const u64 layerBytes = layers.size() * sizeof(gpu::GrassPlantLayer);
        const u64 templateBytes = mPlantSet.templates.size() * sizeof(gpu::GrassPlantTemplate);
        const rdg::UploadAllocator::Allocation tables = graph.AllocateUpload(layerBytes + templateBytes, 16);
        std::memcpy(tables.cpu, layers.data(), layerBytes);
        std::memcpy(static_cast<u8*>(tables.cpu) + layerBytes, mPlantSet.templates.data(), templateBytes);
        d.plantLayers = u32(layers.size());
        d.plants = tables.srv;
        d.plantsOffset = u32(tables.offset);
        d.templatesOffset = u32(tables.offset + layerBytes);
        d.plantQuads = mDevice.GetBindlessSRV(mPlantQuads);
        d.headsFull = std::max(mPlantSet.headsFull * zoom, 0.1f);
        d.headsThinning = mPlantSet.headsThinning;
        d.headsRadius = std::max(mPlantSet.headsRadius * zoom, 0.1f);
        d.headsHeight = mPlantSet.headsHeight;
    }
    // What presses the plants down: the dynamics' colliders and the characters' capsules, as many of these as the
    // shader loops over at most.
    const std::optional<rdg::BufferRef> colliders = blackboard.FindBuffer(renderer::slots::kDynamicsColliders);
    const u32 pressers = u32(std::min<size_t>(scene.pressers.size(), 64));
    const bool pressing = colliders.has_value() || pressers > 0;
    mTrodden = (mTrodden && !restart) || pressing;
    d.flags |= mTrodden ? gpu::kGrassTrodden : 0u;
    std::memcpy(data.cpu, &d, sizeof(d));

    if (grows)
    {
        frame.grass.enabled = 1;
        frame.grass.height = d.height;
        frame.grass.width = d.width;
        frame.grass.contact = d.contact;
        frame.grass.sward = hlsl::lerp(d.fresh, d.dry, d.dryness);
    }

    // The ground is looked for where grass stands on it or something is pressed down to it; else its maps lie idle.
    const bool ground = grows || pressing;
    rdg::TextureRef groundHeight;
    rdg::TextureRef groundCover;
    rdg::TextureRef groundColor;
    rdg::TextureRef groundHeads;
    if (ground)
    {
        groundHeight = graph.ImportTexture(mGroundHeight, mGroundAccess, Access::SRVCompute);
        groundCover = graph.ImportTexture(mGroundCover, mGroundAccess, Access::SRVCompute);
        groundColor = graph.ImportTexture(mGroundColor, mGroundAccess, Access::SRVCompute);
        groundHeads = graph.ImportTexture(mGroundHeads, mGroundAccess, Access::SRVCompute);
        mGroundAccess = Access::SRVCompute;
    }
    const rdg::TextureRef windMap = graph.ImportTexture(mWindMap, mWindAccess, Access::SRVCompute);
    const rdg::TextureRef trampleMap = graph.ImportTexture(mTrampleMap, mTrampleAccess, Access::SRVCompute);
    const rdg::TextureRef settledMap = graph.ImportTexture(mSettledMap, mSettledAccess, Access::SRVCompute);
    mWindAccess = Access::SRVCompute;
    mTrampleAccess = Access::SRVCompute;
    mSettledAccess = Access::SRVCompute;

    gpu::GrassMapConstants maps{};
    maps.grass = data.srv;
    maps.grassOffset = u32(data.offset);
    maps.tlas = mDevice.GetBindlessSRV(scene.tlas);
    maps.instances = mDevice.GetBindlessSRV(scene.instances);
    maps.materials = mDevice.GetBindlessSRV(scene.materials);
    maps.textureSets = mDevice.GetBindlessSRV(scene.textureSetTable);
    maps.colliders = air::gpu::kInvalidIndex;
    maps.pressers = air::gpu::kInvalidIndex;
    maps.flags = restart ? gpu::kGrassMapAll : 0u;
    maps.top = eye.y + 500.0f;
    const u32 turn = mFrame++;
    const bool settling = mSettling > 0;
    const bool traceAll = restart || !mGroundTraced;
    mGroundTraced = ground;
    mStarted = true;

    const std::optional<rdg::BufferRef> tlasBuilt = blackboard.FindBuffer(renderer::slots::kSceneTlasBuilt);
    const rhi::PipelineHandle mapsPipeline = mMaps.Get(mDevice);
    if (ground)
    {
        graph.AddPass(
            "Grass.Ground", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                if (tlasBuilt)
                {
                    b.Read(*tlasBuilt, Access::SRVCompute);
                }
                b.Write(groundHeight, Access::UAVCompute);
                b.Write(groundCover, Access::UAVCompute);
                b.Write(groundColor, Access::UAVCompute);
                b.Write(groundHeads, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::GrassMapConstants c = maps;
                c.mode = gpu::kGrassMapGround;
                c.flags = traceAll ? gpu::kGrassMapAll : 0u;
                c.output0 = ctx.UAV(groundHeight);
                c.output1 = ctx.UAV(groundCover);
                c.output2 = ctx.UAV(groundColor);
                c.output3 = ctx.UAV(groundHeads);
                ctx.cmd.SetPipeline(mapsPipeline);
                for (u32 level = 0; level < gpu::kGrassMapLevels; ++level)
                {
                    c.level = level;
                    c.refresh = settling ? (level == 0 ? 6u : 12u) : 32u;
                    c.row = turn % c.refresh;
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(gpu::kGrassMapSize / 8, gpu::kGrassMapSize / 8, 1);
                }
            });
    }
    graph.AddPass(
        "Grass.Wind", rdg::PassFlags::Compute, [&](rdg::PassBuilder& b) { b.Write(windMap, Access::UAVCompute); },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassMapConstants c = maps;
            c.mode = gpu::kGrassMapWind;
            c.output0 = ctx.UAV(windMap);
            ctx.cmd.SetPipeline(mapsPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(gpu::kGrassWindSize / 8, gpu::kGrassWindSize / 8, gpu::kGrassWindLevels);
        });

    gpu::GrassMapConstants press = maps;
    press.presserCount = pressers;
    if (pressers > 0)
    {
        const u64 bytes = pressers * sizeof(air::gpu::Collider);
        const rdg::UploadAllocator::Allocation capsules = graph.AllocateUpload(bytes, 16);
        std::memcpy(capsules.cpu, scene.pressers.data(), bytes);
        press.pressers = capsules.srv;
        press.pressersOffset = u32(capsules.offset);
    }
    graph.AddPass(
        "Grass.Trample", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            if (ground)
            {
                b.Read(groundHeight, Access::SRVCompute);
                b.Read(groundCover, Access::SRVCompute);
            }
            if (colliders)
            {
                b.Read(*colliders, Access::SRVCompute);
            }
            b.Write(trampleMap, Access::UAVCompute);
            b.Write(settledMap, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassMapConstants c = press;
            c.mode = gpu::kGrassMapTrample;
            c.output0 = ctx.UAV(trampleMap);
            c.settled = ctx.UAV(settledMap);
            c.colliders = colliders ? ctx.SRV(*colliders) : air::gpu::kInvalidIndex;
            c.colliderCount = colliders ? air::gpu::kMaxColliders : 0u;
            ctx.cmd.SetPipeline(mapsPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(gpu::kTrampleMapSize / 8, gpu::kTrampleMapSize / 8, 1);
        });

    frame.grass.frame = data.srv;
    frame.grass.frameOffset = u32(data.offset);
    mPending.grows = grows;
    mPending.upload = data;
    mPending.groundHeight = groundHeight;
    mPending.groundCover = groundCover;
    mPending.groundColor = groundColor;
    mPending.groundHeads = groundHeads;
    mPending.windMap = windMap;
    mPending.trampleMap = trampleMap;
    mPending.plantQuads = plantQuads;
    mPending.instances = maps.instances;
    if (sways)
    {
        gpu::PlantSwayFrame sway{};
        sway.eye = d.eye;
        sway.windMost = 2.2f * mWind.speed; // what gusts reach among the plants, where the mean wind is some 0.6 of it
        sway.originX = d.originX;
        sway.originZ = d.originZ;
        sway.windMap = d.windMap;
        sway.trampleMap = d.trampleMap;
        sway.time = d.time;
        sway.previousTime = d.previousTime;
        sway.trodden = mTrodden ? 1u : 0u;
        const rdg::UploadAllocator::Allocation upload = graph.AllocateUpload(sizeof(sway), 16);
        std::memcpy(upload.cpu, &sway, sizeof(sway));
        mPending.sway = {
            .frame = upload.srv, .offset = u32(upload.offset), .windMap = windMap, .trampleMap = trampleMap};
        frame.grass.sway = upload.srv;
        frame.grass.swayOffset = u32(upload.offset);
    }
    return mPending.sway;
}

Grass::Output Grass::AddPasses(rdg::RenderGraph& graph, const PrimaryRaster::Output& raster, u32 frameData,
                               u32 frameSlot, const gpu::FrameData& frame)
{
    Output out;
    out.sway = mPending.sway;
    if (!mPending.grows)
    {
        return out;
    }
    // What the raster adds to the frame's data: its view and the depth pyramid of what it drew.
    gpu::GrassFrame& d = mPending.data;
    const rdg::UploadAllocator::Allocation& data = mPending.upload;
    std::memcpy(d.clip, raster.clip, sizeof(d.clip));
    d.nearPlane = raster.nearPlane;
    if (raster.hzb.IsValid())
    {
        d.hzb = raster.hzbSrv;
        d.hzbWidth = frame.width;
        d.hzbHeight = frame.height;
        d.hzbMips = raster.hzbMips;
    }
    std::memcpy(data.cpu, &d, sizeof(d));
    const rdg::BufferRef plantQuads = mPending.plantQuads;

    // The patches and cells around the camera into mesh shader groups, then their dispatches.
    const float reach = 2.0f * gpu::kGrassFacingReach * d.fullDistance;
    const u32 patches = 2u * u32(std::ceil(reach / gpu::kGrassPatchSize)) + 3u;
    gpu::GrassCullConstants cull{};
    cull.grass = data.srv;
    cull.grassOffset = u32(data.offset);
    cull.patches = patches;
    const u32 zeros[gpu::kGrassArgsBytes / 4] = {};
    const rdg::BufferRef args = graph.UploadBuffer(
        {.size = sizeof(zeros),
         .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource | rhi::BufferUsage::Indirect,
         .debugName = "Grass.Args"},
        zeros, sizeof(zeros));
    const auto makeRecords = [&](u32 stride, const char* name)
    {
        return graph.CreateBuffer({.size = u64(gpu::kGrassMaxGroups) * stride,
                                   .stride = stride,
                                   .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                                   .debugName = name});
    };
    const auto declareMaps =
        [=, maps = std::array{mPending.groundHeight, mPending.groundCover, mPending.groundColor, mPending.groundHeads,
                              mPending.windMap, mPending.trampleMap}](rdg::PassBuilder& b, Access access)
    {
        for (rdg::TextureRef map : maps)
        {
            b.Read(map, access);
        }
        if (plantQuads.IsValid())
        {
            b.Read(plantQuads, access);
        }
    };
    const rhi::PipelineHandle cullPipeline = mCull.Get(mDevice);
    const auto addCull = [&](const char* name, u32 mode, rdg::BufferRef records, u32 threads)
    {
        graph.AddPass(
            name, rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                declareMaps(b, Access::SRVCompute);
                if (raster.hzb.IsValid())
                {
                    b.Read(raster.hzb, Access::SRVCompute);
                }
                b.Write(records, Access::UAVCompute);
                b.Write(args, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::GrassCullConstants c = cull;
                c.mode = mode;
                c.records = ctx.UAV(records);
                c.args = ctx.UAV(args);
                ctx.cmd.SetPipeline(cullPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                // Rows of 1024 groups (GrassCull.hlsl): their threads past the last cell end at once.
                const u32 groups = (threads + 63) / 64;
                ctx.cmd.Dispatch(std::min(groups, 1024u), (groups + 1023) / 1024, 1);
            });
    };
    const rdg::BufferRef bladeGroups = makeRecords(8, "Grass.Records");
    addCull("Grass.Cull", gpu::kGrassCullBlades, bladeGroups, patches * patches * d.levels);
    rdg::BufferRef plantGroups;
    if (plantQuads.IsValid())
    {
        plantGroups = makeRecords(16, "Grass.PlantRecords");
        addCull("Grass.CullPlants", gpu::kGrassCullPlants, plantGroups, d.plantCells);
    }
    graph.AddPass(
        "Grass.Args", rdg::PassFlags::Compute, [&](rdg::PassBuilder& b) { b.Write(args, Access::UAVCompute); },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassCullConstants c = cull;
            c.mode = gpu::kGrassCullArgs;
            c.args = ctx.UAV(args);
            ctx.cmd.SetPipeline(cullPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(1, 1, 1);
        });

    // Into the visibility buffer, after everything PrimaryRaster drew.
    const rdg::TextureRef visibility = raster.visibility;
    const rdg::TextureRef depth = raster.depth;
    const auto addDraw = [&](const char* name, rhi::PipelineHandle pipeline, rdg::BufferRef records, u32 argsOffset)
    {
        graph.AddPass(
            name, rdg::PassFlags::Raster,
            [&](rdg::PassBuilder& b)
            {
                declareMaps(b, Access::SRVGraphics);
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
                gpu::GrassDrawConstants c{};
                c.grass = cull.grass;
                c.grassOffset = cull.grassOffset;
                c.records = ctx.SRV(records);
                c.args = ctx.SRV(args);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchMeshIndirect(ctx.Get(args), argsOffset);
                ctx.cmd.EndRendering();
            });
    };
    if (plantGroups.IsValid())
    {
        // First: a shrub hides more blades than they hide of it.
        addDraw("Grass.Plants", mPlants.Get(mDevice), plantGroups, gpu::kGrassArgsPlants);
    }
    addDraw("Grass.Blades", mBlades.Get(mDevice), bladeGroups, gpu::kGrassArgsBlades);

    // What the pixels show of it.
    out.records = graph.CreateTexture({.format = rhi::Format::RGBA32_UINT,
                                       .width = frame.width,
                                       .height = frame.height,
                                       .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                       .debugName = "Grass.Surfaces"});
    out.ground = {mPending.groundHeight, mPending.groundCover};
    const rdg::TextureRef surfaces = out.records;
    const rhi::PipelineHandle surfacesPipeline = mSurfaces.Get(mDevice);
    const u32 instances = mPending.instances;
    const u32 width = frame.width;
    const u32 height = frame.height;
    graph.AddPass(
        "Grass.Surfaces", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            declareMaps(b, Access::SRVCompute);
            b.Read(visibility, Access::SRVCompute);
            b.Read(depth, Access::SRVCompute);
            b.Write(surfaces, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassSurfaceConstants c{};
            c.grass = cull.grass;
            c.grassOffset = cull.grassOffset;
            c.frameData = frameData;
            c.frameSlot = frameSlot;
            c.visibility = ctx.SRV(visibility);
            c.depth = ctx.SRV(depth);
            c.records = ctx.UAV(surfaces);
            c.instances = instances;
            ctx.cmd.SetPipeline(surfacesPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });
    return out;
}

void Grass::AddLight(rdg::RenderGraph& graph, const renderer::GpuScene& scene, const renderer::Blackboard& blackboard,
                     const PrimaryRaster::Output& raster, const RasterSettings& settings, const gpu::FrameData& frame,
                     u32 frameData, u32 frameSlot, Output& out)
{
    AIR_CHECK(out.records.IsValid() && raster.depth.IsValid(), "Grass.Light: no grass was drawn");
    const u32 width = frame.width;
    const u32 height = frame.height;
    // Shadows of trees on grass are soft, and the grass breaks up their edges: texels twice as wide as the pixels'
    // footprints do (four times fewer pages), and no rays along them.
    RasterSettings soft = settings;
    soft.traceShadowEdges = false;
    VirtualShadowMaps::Output sun;
    const hlsl::float3& radiance = frame.sky.sunRadiance;
    if (radiance.x + radiance.y + radiance.z > 0.0f)
    {
        soft.virtualShadowPages = std::max(settings.virtualShadowPages / 2, 64u);
        soft.virtualShadowLodBias = settings.virtualShadowLodBias + 1.0f;
        sun = mSunShadows.AddPasses(graph, scene, blackboard, frame.camera, width, height, raster.depth, frame.sky,
                                    soft, raster.clusterCutouts, out.records, true);
    }
    else
    {
        mSunShadows.SetInactive();
    }
    out.light = graph.CreateTexture({.format = rhi::Format::R16_FLOAT,
                                     .width = width,
                                     .height = height,
                                     .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                     .debugName = "Grass.Light"});
    gpu::GrassLightConstants base{};
    base.grass = mPending.upload.srv;
    base.grassOffset = u32(mPending.upload.offset);
    base.frameData = frameData;
    base.frameSlot = frameSlot;
    base.sunShadows = sun.IsValid() ? sun.data : air::gpu::kInvalidIndex;
    base.sunShadowOffset = sun.dataOffset;
    const rhi::PipelineHandle pipeline = mLight.Get(mDevice);
    const rdg::TextureRef light = out.light;
    const rdg::TextureRef records = out.records;
    const rdg::TextureRef depth = raster.depth;
    const std::array ground = out.ground;
    graph.AddPass(
        "Grass.Light", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            for (rdg::TextureRef map : ground)
            {
                b.Read(map, Access::SRVCompute);
            }
            if (sun.IsValid())
            {
                VirtualShadowMaps::DeclareReads(b, sun);
            }
            b.Read(records, Access::SRVCompute);
            b.Read(depth, Access::SRVCompute);
            b.Write(light, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::GrassLightConstants c = base;
            c.records = ctx.SRV(records);
            c.depth = ctx.SRV(depth);
            c.light = ctx.UAV(light);
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
        });
}

void Grass::ReleaseLight()
{
    mSunShadows.SetInactive();
}

void Grass::DeclareReads(rdg::PassBuilder& builder, const Output& output)
{
    if (output.records.IsValid())
    {
        builder.Read(output.records, Access::SRVCompute);
    }
    if (output.light.IsValid())
    {
        builder.Read(output.light, Access::SRVCompute);
    }
    if (output.sway.IsValid())
    {
        builder.Read(output.sway.windMap, Access::SRVCompute);
        builder.Read(output.sway.trampleMap, Access::SRVCompute);
    }
}

} // namespace air::pt
