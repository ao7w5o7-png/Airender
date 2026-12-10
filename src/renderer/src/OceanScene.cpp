#include "OceanScene.h"

#include "ClusterScene.h"
#include "TerrainScene.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Transfer.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>

namespace air::renderer
{

using hlsl::float3;
using hlsl::float4;
using rhi::Access;
using rhi::BufferUsage;
using rhi::MemoryLocation;

namespace
{

constexpr u32 kMaxGroups = 65535; // a dispatch's groups along x
// The cluster BLAS is built again in every frame the sea moves: built fast.
constexpr bool kBlasFastTrace = false;
// Foam (bubbles in a film of sea water): its albedo, and its share of a texel the foam covers fully.
constexpr float4 kFoam = {0.80f, 0.82f, 0.83f, 1.0f};
// The depth map: level 0's texel (metres, a power of two), and the steps its levels' windows move in (texels).
constexpr double kDepthTexel = 2.0;
constexpr double kDepthStep = 64.0;
// The highest significant wave height per metre of depth (the surf zone's).
constexpr float kBreaking = 0.5f;

} // namespace

OceanScene::OceanScene(rhi::Device& device, const SceneDesc& desc, const OceanSettings& settings,
                       const ClusterSettings& lod, u32 instance, u64* geometryVersion, u64* motionVersion)
    : mDevice(device), mName(desc.name), mDesc(desc.sea), mWind(desc.dynamics.wind), mSettings(settings), mLod(lod),
      mInstance(instance), mGeometryVersion(geometryVersion), mMotionVersion(motionVersion), mTime(settings.startTime)
{
    AIR_CHECK(mDesc.enabled, "scene '{}' has no sea", mName);
    if (desc.terrain)
    {
        mHeightBase = desc.terrain->GetDesc().heightBase;
        mHeightStep = desc.terrain->GetDesc().heightStep;
    }
    MakeWaves();
    mClusters =
        std::make_unique<TemplateSurface>(mDevice, mName + ".Ocean", "Ocean", settings.maxNodes, kBlasFastTrace);
    mSlotCorners.assign(settings.maxNodes, ~0u);

    // The cascades' fields: a slice per cascade, every mip.
    const u32 n = mOcean->Resolution();
    const u32 cascades = mOcean->CascadeCount();
    const u32 mips = mOcean->Mips();
    const auto texture = [&](rhi::Format format, const char* what)
    {
        const rhi::TextureHandle t =
            mDevice.CreateTexture({.format = format,
                                   .width = n,
                                   .height = n,
                                   .depthOrArraySize = cascades,
                                   .mipLevels = mips,
                                   .usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::UnorderedAccess,
                                   .debugName = std::format("{}.Ocean.{}", mName, what)});
        AIR_CHECK(t.IsValid(), "out of video memory for the sea's {}", what);
        return t;
    };
    mDisplacement[0] = texture(rhi::Format::RGBA32_FLOAT, "Displacement0");
    mDisplacement[1] = texture(rhi::Format::RGBA32_FLOAT, "Displacement1");
    mDerivatives = texture(rhi::Format::RGBA32_FLOAT, "Derivatives");
    mShading = texture(rhi::Format::RGBA16_FLOAT, "Shading");
    const u64 texels = u64(n) * n * cascades * 4 / 3;
    mTextureBytes = texels * (16 + 16 + 16 + 8);

    const auto buffer = [&](u64 size, BufferUsage usage, const char* what)
    {
        const rhi::BufferHandle b = mDevice.CreateBuffer({.size = std::max<u64>(size, 16),
                                                          .usage = usage,
                                                          .memory = MemoryLocation::DeviceLocal,
                                                          .debugName = std::format("{}.Ocean.{}", mName, what)});
        AIR_CHECK(b.IsValid(), "out of video memory for the sea's {}", what);
        return b;
    };
    const u64 modes = u64(n) * n * cascades;
    mModes =
        buffer(modes * (sizeof(float4) + sizeof(float)), BufferUsage::ShaderResource | BufferUsage::CopyDst, "Modes");
    mTwiddles =
        buffer(u64(n / 2) * sizeof(hlsl::float2), BufferUsage::ShaderResource | BufferUsage::CopyDst, "Twiddles");
    mSpectra = buffer(modes * gpu::kOceanPairs * sizeof(hlsl::float2),
                      BufferUsage::ShaderResource | BufferUsage::UnorderedAccess, "Spectra");
    const std::array barriers = {rhi::Barrier::Tex(mDisplacement[0], Access::None, Access::SRVCompute),
                                 rhi::Barrier::Tex(mDisplacement[1], Access::None, Access::SRVCompute),
                                 rhi::Barrier::Tex(mDerivatives, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Tex(mShading, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mModes, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mTwiddles, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mSpectra, Access::None, Access::UAVCompute)};
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    WriteHeader();
}

OceanScene::~OceanScene()
{
    for (rhi::BufferHandle b : {mModes, mTwiddles, mSpectra})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    for (rhi::TextureHandle t : {mDisplacement[0], mDisplacement[1], mDerivatives, mShading, mDepth})
    {
        if (t.IsValid())
        {
            mDevice.DestroyTexture(t);
        }
    }
    mPipelines.spectrum.Destroy(mDevice);
    mPipelines.fft.Destroy(mDevice);
    mPipelines.foam.Destroy(mDevice);
    mPipelines.mips.Destroy(mDevice);
    mPipelines.vertices.Destroy(mDevice);
    mPipelines.depth.Destroy(mDevice);
}

void OceanScene::SetSeabed(const TerrainScene* terrain)
{
    mSeabed = terrain;
    mSurface->SetSeabed(terrain != nullptr);
    if (!terrain || mDepth.IsValid())
    {
        return;
    }
    mDepth = mDevice.CreateTexture({.format = rhi::Format::R32_FLOAT,
                                    .width = gpu::kOceanDepthResolution,
                                    .height = gpu::kOceanDepthResolution,
                                    .depthOrArraySize = 2,
                                    .mipLevels = 1,
                                    .usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::UnorderedAccess,
                                    .debugName = std::format("{}.Ocean.Depth", mName)});
    AIR_CHECK(mDepth.IsValid(), "out of video memory for the sea's depth map");
    mTextureBytes += u64(gpu::kOceanDepthResolution) * gpu::kOceanDepthResolution * 2 * 4;
    const std::array barriers = {rhi::Barrier::Tex(mDepth, Access::None, Access::SRVCompute)};
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
}

void OceanScene::MakeWaves()
{
    // The scene's wind where it blows (at 2 m: the waves' at 10 m), else the description's.
    mWaves = mDesc.waves;
    if (mWind.speed > 0.0f)
    {
        mWaves.windSpeed = OceanWindAt10m(mWind.speed);
        mWaves.windHeading = mWind.heading;
    }
    // The anchor stays (at first the grid point nearest the render origin; MoveOrigin moves it). It is in the
    // description's coordinates, and so are the waves' phases: SceneDesc::origin moves the sea with the scene.
    const double step = OceanSurface::kAnchorStep;
    const double anchorX = mSurface ? mSurface->AnchorX() : std::round(mOrigin.x / step) * step;
    const double anchorZ = mSurface ? mSurface->AnchorZ() : std::round(mOrigin.z / step) * step;
    mOcean = std::make_unique<Ocean>(mWaves, mDesc.cascades);
    mSurface = std::make_unique<OceanSurface>(*mOcean, mDesc.spacing, mDesc.level);
    mSurface->SetAnchor(anchorX, anchorZ);
    mSurface->SetSeabed(mSeabed != nullptr);
    mSignificantHeight = float(4.0 * std::sqrt(mOcean->DrawnVariance()));
    mModesDirty = true;
}

float3 OceanScene::Translation() const
{
    // The anchor (x, z) and the description's zero (y), relative to the render origin.
    return {float(mSurface->AnchorX() - mOrigin.x), float(-mOrigin.y), float(mSurface->AnchorZ() - mOrigin.z)};
}

gpu::InstanceData OceanScene::MakeInstanceData() const
{
    Instance placed;
    placed.material = mDesc.material;
    const float3 t = Translation();
    placed.transform[0][3] = t.x;
    placed.transform[1][3] = t.y;
    placed.transform[2][3] = t.z;
    gpu::InstanceData data = renderer::MakeInstanceData(placed, mDevice.GetBindlessSRV(mClusters->VertexPool()),
                                                        mDevice.GetBindlessSRV(mClusters->Info()));
    data.flags = gpu::kInstanceTerrain | gpu::kInstanceOcean;
    return data;
}

void OceanScene::WriteTlasInstance(u8* out) const
{
    u32 words[16] = {};
    const float3 t = Translation();
    const float placed[12] = {1, 0, 0, t.x, 0, 1, 0, t.y, 0, 0, 1, t.z};
    std::memcpy(words, placed, sizeof(placed));
    // A water surface (docs/architecture.md §8.37): the dynamics' bodies float on it, their rays going on past it
    // (DynamicsTrace), and the raster's first surface traces the sun against it (kInstanceMaskMovers).
    words[12] = (mInstance & 0xFFFFFFu) | gpu::kInstanceMaskWater << 24;
    words[13] = (rhi::kTlasInstanceFlagCullDisable | rhi::kTlasInstanceFlagForceOpaque) << 24;
    const u64 address = mDevice.GetGpuAddress(mClusters->Blas());
    words[14] = u32(address);
    words[15] = u32(address >> 32);
    std::memcpy(out, words, sizeof(words));
}

void OceanScene::SetTlasBuilder(bool dynamics, TerrainScene* terrain, ClusterScene* clusters,
                                rhi::AccelStructHandle tlas, std::span<const u8> regular)
{
    mTerrain = dynamics ? nullptr : terrain;
    mClusterScene = dynamics ? nullptr : clusters;
    if (dynamics || clusters)
    {
        return;
    }
    mOwnTlas = std::make_unique<SurfaceTlas>(mDevice, mName + ".Ocean", tlas, regular, mLod.tlasRefits);
}

void OceanScene::MoveOrigin(const WorldPosition& origin)
{
    // The anchor stays while the render origin lies within a step of it: the move changes the instance's translation
    // alone (the anchor less the origin), and nothing is made again. Beyond, the anchor moves to the grid point nearest
    // the origin and every node is made again: the same waves where they were (their phases are the scene's), its
    // vertices near the camera kept within a few kilometres of their zero.
    mOrigin = origin;
    double x = 0.0;
    double z = 0.0;
    mSurface->AnchorFor(origin.x, origin.z, x, z);
    if (x != mSurface->AnchorX() || z != mSurface->AnchorZ())
    {
        mSurface->SetAnchor(x, z);
        mAnchorMoved = true;
    }
    mInstanceMoved = true;
}

void OceanScene::MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                             std::vector<std::pair<u32, u32>> ranges)
{
    AIR_CHECK(mOwnTlas != nullptr, "the sea of '{}' does not build its TLAS", mName);
    mOwnTlas->MoveRegular(std::move(data), std::move(descs), std::move(ranges));
}

void OceanScene::SetSettings(const OceanSettings& settings, const ClusterSettings& lod)
{
    const u32 maxNodes = mSettings.maxNodes; // the pools are made once
    mSettings = settings;
    mSettings.maxNodes = maxNodes;
    if (mFrame == 0)
    {
        mTime = settings.startTime;
    }
    mLod = lod;
}

void OceanScene::SetWind(const Wind& wind)
{
    const OceanWaves before = mWaves;
    mWind = wind;
    OceanWaves waves = mDesc.waves;
    if (wind.speed > 0.0f)
    {
        waves.windSpeed = OceanWindAt10m(wind.speed);
        waves.windHeading = wind.heading;
    }
    if (!(waves == before))
    {
        MakeWaves();
        mWavesChanged = true;
    }
}

void OceanScene::LoadPipelines(const std::filesystem::path& shaderRoot)
{
    if (mPipelines.loaded)
    {
        return;
    }
    const std::filesystem::path dir = shaderRoot / "renderer";
    mPipelines.spectrum.Load(mDevice, dir, "OceanSpectrum.cs", "Ocean.Spectrum", sizeof(gpu::OceanSpectrumConstants));
    mPipelines.fft.Load(mDevice, dir, "OceanFft.cs", "Ocean.Fft", sizeof(gpu::OceanFftConstants));
    mPipelines.foam.Load(mDevice, dir, "OceanFoam.cs", "Ocean.Foam", sizeof(gpu::OceanFoamConstants));
    mPipelines.mips.Load(mDevice, dir, "OceanMips.cs", "Ocean.Mips", sizeof(gpu::OceanMipConstants));
    mPipelines.vertices.Load(mDevice, dir, "OceanVertices.cs", "Ocean.Vertices", sizeof(gpu::OceanVertexConstants));
    mPipelines.depth.Load(mDevice, dir, "OceanDepth.cs", "Ocean.Depth", sizeof(gpu::OceanDepthConstants));
    AIR_CHECK(mPipelines.spectrum.IsAvailable() && mPipelines.fft.IsAvailable() && mPipelines.foam.IsAvailable() &&
                  mPipelines.mips.IsAvailable() && mPipelines.vertices.IsAvailable() && mPipelines.depth.IsAvailable(),
              "the sea's shaders are missing in {} (build the renderer's shaders)", dir.string());
    mPipelines.loaded = true;
}

gpu::ClusterTraversalConstants OceanScene::MakeView(const FrameContext& context, float3 camera, float lodScale) const
{
    // As the clustered meshes' cut (ClusterScene) and the terrain's: their pixel errors at the render height, offscreen
    // coarser; the camera in the sea's coordinates.
    gpu::ClusterTraversalConstants view{};
    view.cameraPosition = camera;
    const ClusterLodAngles angles =
        ClusterErrorAngles(mLod, lodScale * std::max(mSettings.lodScale, 1e-3f), context.camera.verticalFov,
                           context.renderHeight > 0 ? context.renderHeight : context.height, context.height);
    view.errorScale = 1.0f / angles.view;
    const float tanHalf = std::tan(context.camera.verticalFov * 0.5f);
    const float aspect = float(std::max(context.width, 1u)) / float(std::max(context.height, 1u));
    const float half = std::min(std::atan(tanHalf * std::sqrt(1.0f + aspect * aspect)) + 0.2f, 0.5f * 3.14159265f);
    view.viewForward = context.camera.Forward();
    view.viewCos = std::cos(half);
    view.viewSin = std::sin(half);
    view.offscreenScale = std::max(mLod.offscreenLodScale, 1.0f);
    view.zNear = 0.01f;
    return view;
}

void OceanScene::WriteHeader()
{
    gpu::OceanHeader h{};
    h.plainMaterial = {0.0f, 0.0f, 0.0f, 0.0f}; // (kTerrainPlainMaterial: the instance's material)
    h.mips = mOcean->Mips();
    h.flags = gpu::kTerrainPlainMaterial;
    h.boundsOffset = mClusters ? mClusters->BoundsOffset() : 0u;
    h.surface = mSurface->Constants();
    h.displacement = mDevice.GetBindlessSRV(mDisplacement[mParity]);
    h.derivatives = mDevice.GetBindlessSRV(mDerivatives);
    h.shading = mDevice.GetBindlessSRV(mShading);
    // The frame before's displacement where this frame's moved the sea from it, else this frame's (no motion).
    h.previousDisplacement = mDevice.GetBindlessSRV(mDisplacement[mHavePrevious ? mParity ^ 1u : mParity]);
    h.foam = kFoam;
    h.shallow = mSurface->Shallow();
    h.shallow.breaking = kBreaking;
    if (mDepth.IsValid() && mDepthBaked[0] && mDepthBaked[1])
    {
        // Its levels' corners relative to the anchor (both in the description's coordinates).
        const double ax = mSurface->AnchorX();
        const double az = mSurface->AnchorZ();
        h.shallow.depthMap = mDevice.GetBindlessSRV(mDepth);
        h.shallow.depthTexel = float(kDepthTexel);
        h.shallow.depthOrigin = {float(mDepthOrigin[0][0] - ax), float(mDepthOrigin[0][1] - az),
                                 float(mDepthOrigin[1][0] - ax), float(mDepthOrigin[1][1] - az)};
    }
    mHeader = h;
}

u32 OceanScene::PlanDepth(float3 camera)
{
    if (!mSeabed || !mDepth.IsValid())
    {
        return 0;
    }
    // The levels' windows around the camera (the description's coordinates), in steps of kDepthStep texels; all of
    // them again where the terrain's pages changed (it streams finer ones in).
    const double x = mSurface->AnchorX() + double(camera.x);
    const double z = mSurface->AnchorZ() + double(camera.z);
    const u64 pages = mSeabed->PagesVersion();
    u32 levels = 0;
    for (u32 l = 0; l < 2; ++l)
    {
        const double texel = kDepthTexel * (l == 0 ? 1.0 : double(gpu::kOceanDepthRatio));
        const double step = kDepthStep * texel;
        const double half = 0.5 * double(gpu::kOceanDepthResolution) * texel;
        const double ox = std::round((x - half) / step) * step;
        const double oz = std::round((z - half) / step) * step;
        if (!mDepthBaked[l] || ox != mDepthOrigin[l][0] || oz != mDepthOrigin[l][1] || pages != mDepthPages)
        {
            mDepthOrigin[l][0] = ox;
            mDepthOrigin[l][1] = oz;
            mDepthBaked[l] = true;
            levels |= 1u << l;
        }
    }
    mDepthPages = pages;
    mDepthVersion += levels != 0 ? 1u : 0u;
    return levels;
}

void OceanScene::AddDepthPass(FrameContext& context, u32 levels, rdg::TextureRef depth)
{
    const std::optional<rdg::BufferRef> info = context.blackboard.FindBuffer(slots::kTerrainInfo);
    const std::optional<rdg::BufferRef> pages = context.blackboard.FindBuffer(slots::kTerrainPagePool);
    const std::optional<rdg::BufferRef> table = context.blackboard.FindBuffer(slots::kTerrainPageTable);
    AIR_CHECK(info && pages && table, "the sea of '{}' found no terrain's pages (its passes run first)", mName);
    gpu::OceanDepthConstants c{};
    c.origin = {float(mDepthOrigin[0][0]), float(mDepthOrigin[0][1]), float(mDepthOrigin[1][0]),
                float(mDepthOrigin[1][1])};
    c.texel = float(kDepthTexel);
    c.heightBase = mHeightBase;
    c.heightStep = mHeightStep;
    c.seaLevel = mDesc.level;
    c.levels = levels;
    // Where no page is resident: the cascades' own depth (their factors 1), else deep water.
    c.unknown = mWaves.depth > 0.0f ? mWaves.depth : 1e4f;
    const rhi::PipelineHandle pipeline = mPipelines.depth.Get(mDevice);
    const rdg::BufferRef infoRef = *info;
    const rdg::BufferRef pageRef = *pages;
    const rdg::BufferRef tableRef = *table;
    context.graph.AddPass(
        "Ocean.Depth", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(infoRef, Access::SRVCompute);
            b.Read(pageRef, Access::SRVCompute);
            b.Read(tableRef, Access::SRVCompute);
            b.Write(depth, Access::UAVCompute);
        },
        [c, pipeline, infoRef, pageRef, tableRef, depth](rdg::PassContext& ctx)
        {
            gpu::OceanDepthConstants k = c;
            k.depth = ctx.UAV(depth);
            k.info = ctx.SRV(infoRef);
            k.pages = ctx.SRV(pageRef);
            k.pageTable = ctx.SRV(tableRef);
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&k, sizeof(k));
            ctx.cmd.Dispatch(gpu::kOceanDepthResolution / 8, gpu::kOceanDepthResolution / 8, 2);
        });
}

void OceanScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    rdg::RenderGraph& graph = context.graph;
    Handover handover;
    if (mClusterScene)
    {
        // They build the TLAS: the token from their imports (ImportTraced, which their passes take over), and the
        // InstanceData the terrain and the sea wrote goes on to them.
        handover.tlasToken = mClusterScene->ImportTraced(graph).tlasToken;
        ClusterScene::DynamicInput input;
        if (mTerrain)
        {
            TerrainScene::Handover terrain{.instances = {}, .tlasToken = handover.tlasToken};
            input.terrainBlas = mTerrain->AddTerrainPasses(context, shaderRoot, terrain);
            handover.instances = terrain.instances;
        }
        input.oceanBlas = AddOceanPasses(context, shaderRoot, handover);
        input.instances = handover.instances;
        mClusterScene->AddFramePasses(context, shaderRoot, input);
        return;
    }
    if (!mOwnTlas)
    {
        return; // (the dynamics run the sea's passes)
    }
    handover.tlasToken = mOwnTlas->ImportToken(graph);
    rdg::BufferRef blas[2];
    bool moved = false;
    if (mTerrain)
    {
        TerrainScene::Handover terrain{.instances = {}, .tlasToken = handover.tlasToken};
        blas[0] = mTerrain->AddTerrainPasses(context, shaderRoot, terrain);
        handover.instances = terrain.instances;
        moved = mTerrain->Moved();
    }
    blas[1] = AddOceanPasses(context, shaderRoot, handover);
    mOwnTlas->AddPasses(context, handover.tlasToken, handover.instances, mSceneInstances, blas, moved || Moved(),
                        "Ocean.BuildTlas");
}

const OceanScene::Fields& OceanScene::ImportFields(rdg::RenderGraph& graph)
{
    if (!mFieldsImported)
    {
        const auto texture = [&](rhi::TextureHandle t)
        { return t.IsValid() ? graph.ImportTexture(t, Access::SRVCompute, Access::SRVCompute) : rdg::TextureRef{}; };
        mFields.refs = mClusters->Import(graph);
        mFields.displacement[0] = texture(mDisplacement[0]);
        mFields.displacement[1] = texture(mDisplacement[1]);
        mFields.derivatives = texture(mDerivatives);
        mFields.shading = texture(mShading);
        mFields.depth = texture(mDepth);
        mFieldsImported = true;
    }
    return mFields;
}

void OceanScene::DeclareFieldReads(rdg::PassBuilder& b, const Fields& fields)
{
    b.Read(fields.refs.info, Access::SRVCompute);
    b.Read(fields.displacement[0], Access::SRVCompute);
    b.Read(fields.displacement[1], Access::SRVCompute);
    b.Read(fields.derivatives, Access::SRVCompute);
    if (fields.depth.IsValid())
    {
        b.Read(fields.depth, Access::SRVCompute);
    }
}

void OceanScene::AddSimulationPasses(FrameContext& context, float dt, bool restart, rdg::TextureRef displacement,
                                     rdg::TextureRef derivatives, rdg::TextureRef shading)
{
    rdg::RenderGraph& graph = context.graph;
    const Ocean& o = *mOcean;
    const u32 n = o.Resolution();
    const u32 cascades = o.CascadeCount();
    const u32 mips = o.Mips();
    const auto importBuffer = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    const rdg::BufferRef modes = importBuffer(mModes, Access::SRVCompute);
    const rdg::BufferRef twiddles = importBuffer(mTwiddles, Access::SRVCompute);
    const rdg::BufferRef spectra = importBuffer(mSpectra, Access::UAVCompute);
    if (mModesDirty)
    {
        // The modes of the waves (again when they change): amplitudes, then frequencies; the FFT's twiddles.
        const std::vector<float4>& amplitudes = o.Amplitudes();
        const std::vector<float>& frequencies = o.Frequencies();
        graph.UploadToBuffer(modes, 0, amplitudes.data(), amplitudes.size() * sizeof(float4));
        graph.UploadToBuffer(modes, amplitudes.size() * sizeof(float4), frequencies.data(),
                             frequencies.size() * sizeof(float));
        graph.UploadToBuffer(twiddles, 0, o.Twiddles().data(), o.Twiddles().size() * sizeof(hlsl::float2));
        mModesDirty = false;
    }

    // The spectra at the frame's time, a thread per mode.
    gpu::OceanSpectrumConstants spectrum{};
    spectrum.resolution = n;
    spectrum.frequencyOffset = u32(o.Amplitudes().size() * sizeof(float4));
    spectrum.dk = {o.WaveStep(0), cascades > 1 ? o.WaveStep(1) : 0.0f, cascades > 2 ? o.WaveStep(2) : 0.0f,
                   cascades > 3 ? o.WaveStep(3) : 0.0f};
    Ocean::TimeParts(mTime, spectrum.timeHigh, spectrum.timeLow);
    spectrum.choppiness = mWaves.choppiness;
    spectrum.cascades = cascades;
    const rhi::PipelineHandle spectrumPipeline = mPipelines.spectrum.Get(mDevice);
    graph.AddPass(
        "Ocean.Spectrum", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(modes, Access::SRVCompute);
            b.Write(spectra, Access::UAVCompute);
        },
        [spectrum, spectrumPipeline, modes, spectra](rdg::PassContext& ctx)
        {
            gpu::OceanSpectrumConstants k = spectrum;
            k.modes = ctx.SRV(modes);
            k.spectra = ctx.UAV(spectra);
            ctx.cmd.SetPipeline(spectrumPipeline);
            ctx.cmd.PushConstants(&k, sizeof(k));
            ctx.cmd.Dispatch((k.resolution + 7) / 8, (k.resolution + 7) / 8, k.cascades);
        });

    // The inverse FFTs: rows in place, then columns into the fields' mip 0, a group per line of every cascade.
    gpu::OceanFftConstants fft{};
    fft.resolution = n;
    fft.log2Resolution = u32(std::countr_zero(n));
    const rhi::PipelineHandle fftPipeline = mPipelines.fft.Get(mDevice);
    graph.AddPass(
        "Ocean.FftRows", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(twiddles, Access::SRVCompute);
            b.Write(spectra, Access::UAVCompute);
        },
        [fft, fftPipeline, twiddles, spectra, cascades](rdg::PassContext& ctx)
        {
            gpu::OceanFftConstants k = fft;
            k.spectra = ctx.UAV(spectra);
            k.twiddles = ctx.SRV(twiddles);
            ctx.cmd.SetPipeline(fftPipeline);
            ctx.cmd.PushConstants(&k, sizeof(k));
            ctx.cmd.Dispatch(k.resolution, cascades, 1);
        });
    graph.AddPass(
        "Ocean.FftColumns", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(twiddles, Access::SRVCompute);
            b.Write(spectra, Access::UAVCompute);
            b.Write(displacement, Access::UAVCompute);
            b.Write(derivatives, Access::UAVCompute);
        },
        [fft, fftPipeline, twiddles, spectra, displacement, derivatives, cascades](rdg::PassContext& ctx)
        {
            gpu::OceanFftConstants k = fft;
            k.spectra = ctx.UAV(spectra);
            k.twiddles = ctx.SRV(twiddles);
            k.columns = 1;
            k.displacement = ctx.device.GetBindlessUAV(ctx.Get(displacement), 0);
            k.derivatives = ctx.device.GetBindlessUAV(ctx.Get(derivatives), 0);
            ctx.cmd.SetPipeline(fftPipeline);
            ctx.cmd.PushConstants(&k, sizeof(k));
            ctx.cmd.Dispatch(k.resolution >> gpu::OceanFftColumnShift(k.log2Resolution), cascades, 1);
        });

    // The foam and the slopes' moments in mip 0.
    gpu::OceanFoamConstants foam{};
    foam.resolution = n;
    float thresholds[gpu::kOceanMaxCascades] = {};
    float rates[gpu::kOceanMaxCascades] = {};
    for (u32 c = 0; c < cascades; ++c)
    {
        thresholds[c] = o.FoamThreshold(c);
        rates[c] = mSettings.foamRate * o.FoamGain(c);
    }
    foam.threshold = {thresholds[0], thresholds[1], thresholds[2], thresholds[3]};
    foam.rate = {rates[0], rates[1], rates[2], rates[3]};
    foam.dt = dt;
    foam.decay = Ocean::FoamDecay(dt, mSettings.foamLifetime);
    foam.restart = restart ? 1u : 0u;
    const rhi::PipelineHandle foamPipeline = mPipelines.foam.Get(mDevice);
    graph.AddPass(
        "Ocean.Foam", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Write(displacement, Access::UAVCompute);
            b.Write(derivatives, Access::UAVCompute);
            b.Write(shading, Access::UAVCompute);
        },
        [foam, foamPipeline, displacement, derivatives, shading, cascades](rdg::PassContext& ctx)
        {
            gpu::OceanFoamConstants k = foam;
            k.displacement = ctx.device.GetBindlessUAV(ctx.Get(displacement), 0);
            k.derivatives = ctx.device.GetBindlessUAV(ctx.Get(derivatives), 0);
            k.shading = ctx.device.GetBindlessUAV(ctx.Get(shading), 0);
            ctx.cmd.SetPipeline(foamPipeline);
            ctx.cmd.PushConstants(&k, sizeof(k));
            ctx.cmd.Dispatch((k.resolution + 7) / 8, (k.resolution + 7) / 8, cascades);
        });

    // The mips, one after another.
    const rhi::PipelineHandle mipsPipeline = mPipelines.mips.Get(mDevice);
    for (u32 level = 0; level + 1 < mips; ++level)
    {
        graph.AddPass(
            "Ocean.Mips", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Write(displacement, Access::UAVCompute);
                b.Write(derivatives, Access::UAVCompute);
                b.Write(shading, Access::UAVCompute);
            },
            [mipsPipeline, displacement, derivatives, shading, level, n, cascades](rdg::PassContext& ctx)
            {
                const rhi::TextureHandle textures[3] = {ctx.Get(displacement), ctx.Get(derivatives), ctx.Get(shading)};
                gpu::OceanMipConstants k{};
                k.source0 = ctx.device.GetBindlessUAV(textures[0], level);
                k.source1 = ctx.device.GetBindlessUAV(textures[1], level);
                k.source2 = ctx.device.GetBindlessUAV(textures[2], level);
                k.destination0 = ctx.device.GetBindlessUAV(textures[0], level + 1);
                k.destination1 = ctx.device.GetBindlessUAV(textures[1], level + 1);
                k.destination2 = ctx.device.GetBindlessUAV(textures[2], level + 1);
                k.size = n >> (level + 1);
                ctx.cmd.SetPipeline(mipsPipeline);
                ctx.cmd.PushConstants(&k, sizeof(k));
                ctx.cmd.Dispatch((k.size + 7) / 8, (k.size + 7) / 8, cascades);
            });
    }
}

rdg::BufferRef OceanScene::AddOceanPasses(FrameContext& context, const std::filesystem::path& shaderRoot,
                                          Handover& handover)
{
    AIR_PROFILE_SCOPE("Ocean.AddPasses");
    const auto start = std::chrono::steady_clock::now();
    LoadPipelines(shaderRoot);
    rdg::RenderGraph& graph = context.graph;
    const u64 frame = ++mFrame;
    const bool first = !mBuilt;

    // --- Time: the sea moves by timeStep a frame after its first. The first frame, and other waves, make the cascades
    // and the foam from nothing; a sea standing still makes them once.
    const float dt = first ? 0.0f : mTimeStep;
    mTime += double(dt);
    const bool restart = first || mWavesChanged;
    const bool simulate = restart || dt > 0.0f;
    if (mAnchorMoved || mWavesChanged)
    {
        // The nodes' keys name other places (another anchor) or their levels other waves: every node enters again.
        mClusters->Forget(frame);
    }
    const bool anchorMoved = mAnchorMoved;
    mAnchorMoved = false;
    mWavesChanged = false;

    // --- The memory-driven scale: no finer while the camera moves (ClusterScene, TerrainScene).
    const float3 translation = Translation();
    const float3 camera = context.camera.position - translation;
    const float3 forward = context.camera.Forward();
    if (frame > 1 && (hlsl::length(camera - mLastCamera) > 1e-4f || hlsl::dot(forward, mLastForward) < 0.999999f) &&
        !anchorMoved)
    {
        mLodHoldUntil = std::max(mLodHoldUntil, frame + 8);
    }
    mLastCamera = camera;
    mLastForward = forward;
    const float lodScale = mLodScale;
    const gpu::ClusterTraversalConstants view = MakeView(context, camera, lodScale);
    // The geomorph follows the camera: when it moves, every node with waves is made again (as when the sea moves).
    const gpu::OceanMorph morph = mSurface->Morph(camera, view.errorScale);
    const bool morphMoved = std::memcmp(&morph, &mMorph, sizeof(morph)) != 0;
    mMorph = morph;

    // --- The cut: as many nodes as the slots hold, an eighth of them kept for the restriction's splits.
    mClusters->BeginFrame(frame);
    const u32 maxNodes = mClusters->MaxNodes();
    const u32 nodeLimit = maxNodes - maxNodes / 8;
    u32 nodes = 1;
    bool nodeLimited = false;
    mCut.Select(*mSurface, view,
                [&](const QuadtreeNode&, bool forced)
                {
                    if (!forced && nodes + 3 > nodeLimit)
                    {
                        nodeLimited = true;
                        return false;
                    }
                    nodes += 3;
                    return true;
                });
    if (mCut.Nodes().size() > maxNodes)
    {
        // The restriction's splits overflowed the slots: the root alone this frame (and the scale coarsens).
        AIR_LOG(Warning, "Ocean", "'{}': a cut of {} nodes does not fit {} slots", mName, mCut.Nodes().size(),
                maxNodes);
        mCut.Select(*mSurface, view, [](const QuadtreeNode&, bool) { return false; });
        nodeLimited = true;
    }

    // What stays with the same neighbours keeps its slot; what enters, or meets other coarser neighbours, takes
    // another. Nodes with waves are made again in frames the sea or the camera moves, and where the cut's levels at
    // their corners changed.
    const std::vector<QuadtreeNode>& cut = mCut.Nodes();
    for (const QuadtreeNode& n : cut)
    {
        mClusters->Keep(n, frame);
    }
    const u32 left = mClusters->Leave(frame);
    const u32 flat = mSurface->FlatLevel();
    const u32 depthLevels = PlanDepth(camera);
    const u32 change = FloatToHalf(2.0f * mSurface->Reach());
    mJobs.clear();
    u32 entered = 0;
    for (const QuadtreeNode& n : cut)
    {
        const bool waves = n.level < flat;
        const u32 corners = waves ? OceanSurface::Corners(mCut, n) : 0u;
        u32 slot = mClusters->SlotOf(n);
        bool make = slot == TemplateSurface::kNone;
        if (make)
        {
            slot = mClusters->Enter(n, gpu::TerrainSlotWord(n.mask, n.level, change),
                                    mSurface->CullSphere(n.level, n.x, n.z), frame);
            ++entered;
        }
        else
        {
            make = waves && (simulate || morphMoved || depthLevels != 0 || mSlotCorners[slot] != corners);
        }
        mClusters->AddToCut(slot);
        if (make)
        {
            mSlotCorners[slot] = corners;
            mJobs.push_back(mSurface->Job(n, slot, corners));
            mClusters->Instantiate(slot);
        }
    }
    const bool cutChanged = first || entered > 0 || left > 0;
    const bool build = cutChanged || !mJobs.empty();

    // --- The passes ---
    const Fields& fields = ImportFields(graph);
    const TemplateSurface::Refs refs = fields.refs;
    bool written = false;
    // The render origin moved: the sea's InstanceData (its place), into the import of the part before it, else its own
    // (handed on). Its TLAS instance comes with the regular ones'.
    if (mInstanceMoved)
    {
        AIR_CHECK(mSceneInstances.IsValid() || handover.instances.IsValid(),
                  "the sea's scene has no InstanceData to move");
        if (!handover.instances.IsValid())
        {
            handover.instances = graph.ImportBuffer(mSceneInstances, Access::SRVCompute, Access::SRVCompute);
        }
        const gpu::InstanceData data = MakeInstanceData();
        graph.UploadToBuffer(handover.instances, u64(mInstance) * sizeof(data), &data, sizeof(data));
        mInstanceMoved = false;
        mMovedFrame = frame;
    }
    // This frame's displacement goes into the other texture: the last one's stays for the motion vectors.
    mHavePrevious = simulate && !restart;
    mParity ^= simulate ? 1u : 0u;
    const rdg::TextureRef displacement = fields.displacement[mParity];
    const rdg::TextureRef derivatives = fields.derivatives;
    const rdg::TextureRef shading = fields.shading;
    const rdg::TextureRef depth = fields.depth;
    if (simulate)
    {
        AddSimulationPasses(context, dt, restart, displacement, derivatives, shading);
        written = true;
    }
    if (depthLevels != 0)
    {
        AddDepthPass(context, depthLevels, depth);
        written = true;
    }
    const gpu::OceanHeader before = mHeader;
    WriteHeader();
    const bool headerChanged = first || std::memcmp(&before, &mHeader, sizeof(mHeader)) != 0;
    written = mClusters->AddUploads(graph, refs,
                                    headerChanged
                                        ? std::span<const u8>(reinterpret_cast<const u8*>(&mHeader), sizeof(mHeader))
                                        : std::span<const u8>(),
                                    cutChanged, mInstance) ||
              written;
    context.blackboard.SetBuffer(slots::kOceanDrawList, refs.drawList);
    context.blackboard.SetBuffer(slots::kOceanDrawCount, refs.drawCount);
    context.blackboard.SetValue(slots::kOceanDrawCapacity, double(maxNodes));
    context.blackboard.SetBuffer(slots::kOceanInfo, refs.info);
    context.blackboard.SetBuffer(slots::kOceanVertices, refs.vertices);

    // The nodes' vertices, a group each, from this frame's fields.
    if (!mJobs.empty())
    {
        const u32 count = u32(mJobs.size());
        const rdg::UploadAllocator::Allocation jobs =
            graph.AllocateUpload(sizeof(gpu::OceanMorph) + u64(count) * sizeof(gpu::OceanVertexJob), 16);
        std::memcpy(jobs.cpu, &mMorph, sizeof(gpu::OceanMorph));
        std::memcpy(static_cast<u8*>(jobs.cpu) + sizeof(gpu::OceanMorph), mJobs.data(),
                    u64(count) * sizeof(gpu::OceanVertexJob));
        gpu::OceanVertexConstants c{};
        c.jobs = jobs.srv;
        c.morphOffset = u32(jobs.offset);
        c.jobOffset = u32(jobs.offset + sizeof(gpu::OceanMorph));
        c.jobCount = count;
        c.depth = gpu::kOceanNoDepth;
        const bool seabed = mHeader.shallow.depthMap != gpu::kOceanNoDepth;
        const rhi::PipelineHandle pipeline = mPipelines.vertices.Get(mDevice);
        const rdg::BufferRef vertices = refs.vertices;
        const rdg::BufferRef info = refs.info;
        graph.AddPass(
            "Ocean.Vertices", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(info, Access::SRVCompute);
                b.Read(displacement, Access::SRVCompute);
                b.Read(derivatives, Access::SRVCompute);
                if (seabed)
                {
                    b.Read(depth, Access::SRVCompute);
                }
                b.Write(vertices, Access::UAVCompute);
            },
            [c, pipeline, info, displacement, derivatives, depth, seabed, vertices](rdg::PassContext& ctx)
            {
                gpu::OceanVertexConstants k = c;
                k.info = ctx.SRV(info);
                k.vertices = ctx.UAV(vertices);
                k.displacement = ctx.SRV(displacement);
                k.derivatives = ctx.SRV(derivatives);
                k.depth = seabed ? ctx.SRV(depth) : gpu::kOceanNoDepth;
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&k, sizeof(k));
                ctx.cmd.Dispatch(std::min(k.jobCount, kMaxGroups), (k.jobCount + kMaxGroups - 1) / kMaxGroups, 1);
            });
        written = true;
    }
    // Their CLAS, then the cluster BLAS over the cut.
    written = mClusters->AddClas(graph, refs) || written;
    if (build)
    {
        mClusters->AddBlas(graph, refs);
        mBuilt = true;
        if (dt > 0.0f)
        {
            ++*mMotionVersion;
        }
        else
        {
            ++*mGeometryVersion;
        }
        written = true;
    }
    if (written)
    {
        // The features read these untracked (the scene's instance names them): back in their states before them. The
        // compute queue's tracers read them too, waiting for the TLAS's token: written here as well (and again by a
        // TLAS build after these passes), also in frames that build no TLAS.
        const rdg::BufferRef token = handover.tlasToken;
        graph.AddPass(
            "Ocean.Ready", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                TemplateSurface::DeclareReady(b, refs);
                b.Read(displacement, Access::SRVCompute);
                b.Read(derivatives, Access::SRVCompute);
                b.Read(shading, Access::SRVCompute);
                if (depth.IsValid())
                {
                    b.Read(depth, Access::SRVCompute);
                }
                if (token.IsValid())
                {
                    b.Write(token, Access::UAVCompute);
                }
            },
            [](rdg::PassContext&) {});
        if (token.IsValid())
        {
            context.blackboard.SetBuffer(slots::kSceneTlasBuilt, token);
        }
    }

    // The memory-driven scale's feedback: the share of the slots the cut needed (all of them when it ran out).
    const double fill = nodeLimited ? 1.0 : double(cut.size()) / double(maxNodes);
    mLodScale = NextClusterLodScale(mLodScale, lodScale, fill, frame, mLodHoldUntil);

    mStats.nodes = u32(cut.size());
    std::fill(std::begin(mStats.levels), std::end(mStats.levels), 0u);
    mStats.triangles = 0;
    for (u32 slot : mClusters->CutSlots())
    {
        const u32 word = mClusters->Word(slot);
        ++mStats.levels[std::min<u32>(mClusters->Node(slot).level, OceanSurface::kLevels)];
        mStats.triangles += mClusters->TemplateTriangles(gpu::TerrainSlotMask(word));
    }
    mStats.flatLevel = flat;
    mStats.madeThisFrame = u32(mJobs.size());
    mStats.depthBaked = u32(std::popcount(depthLevels));
    mStats.seabed = mHeader.shallow.depthMap != gpu::kOceanNoDepth;
    mStats.entered = entered;
    mStats.leftThisFrame = left;
    mStats.restingSlots = mClusters->RestingCount();
    mStats.visited = mCut.Visited();
    mStats.forced = mCut.Forced();
    mStats.simulated = simulate;
    mStats.built = build;
    mStats.anchorMoved = anchorMoved;
    mStats.time = mTime;
    mStats.anchorX = mSurface->AnchorX();
    mStats.anchorZ = mSurface->AnchorZ();
    mStats.windSpeed = mWaves.windSpeed;
    mStats.significantHeight = mSignificantHeight;
    mStats.lodScale = lodScale;
    mStats.vertexPoolBytes = mClusters->VertexPoolBytes();
    mStats.clasPoolBytes = mClusters->ClasPoolBytes();
    mStats.blasBytes = mClusters->BlasBytes();
    mStats.textureBytes = mTextureBytes;
    mStats.cpuMs = float(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    mLastTranslation = translation;
    mLastTimeStep = dt;
    mFieldsImported = false;
    return build ? refs.blas : rdg::BufferRef{};
}

} // namespace air::renderer
