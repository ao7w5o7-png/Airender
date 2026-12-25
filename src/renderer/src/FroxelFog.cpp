#include "air/renderer/FroxelFog.h"

#include "air/core/Assert.h"
#include "air/core/Profiler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace air::pt
{

namespace
{

// The froxels and where they lie, for those that look the fog up.
FroxelFog::Output MakeOutput(const gpu::FroxelFrame& f, u32 width, u32 height, rdg::TextureRef fog, rdg::TextureRef far,
                             const rdg::UploadAllocator::Allocation& data)
{
    return {.fog = fog,
            .far = far,
            .data = data.srv,
            .offset = u32(data.offset),
            .slices = f.gridZ,
            .nearDepth = f.nearDepth,
            .farDepth = f.farDepth,
            .width = float(width) / float(f.gridX * f.tile),
            .height = float(height) / float(f.gridY * f.tile)};
}

} // namespace

using rhi::Access;

FroxelFog::FroxelFog(rhi::Device& device) : mDevice(device) {}

FroxelFog::~FroxelFog()
{
    Release();
    mTileDepth.Destroy(mDevice);
    mInject.Destroy(mDevice);
    mIntegrate.Destroy(mDevice);
}

void FroxelFog::Initialize(const std::filesystem::path& shaderDir)
{
    mTileDepth.Load(mDevice, shaderDir, "FogTileDepth.cs", "Fog.TileDepth", sizeof(gpu::FroxelConstants));
    mInject.Load(mDevice, shaderDir, "FogInject.cs", "Fog.Inject", sizeof(gpu::FroxelConstants));
    mIntegrate.Load(mDevice, shaderDir, "FogIntegrate.cs", "Fog.Integrate", sizeof(gpu::FroxelConstants));
}

bool FroxelFog::IsAvailable() const
{
    return mTileDepth.IsAvailable() && mInject.IsAvailable() && mIntegrate.IsAvailable() &&
           mDevice.GetCapabilities().rayTracing;
}

void FroxelFog::Release()
{
    for (u32 i = 0; i < 2; ++i)
    {
        if (mHistory[i].IsValid())
        {
            mDevice.DestroyTexture(mHistory[i]);
            mDevice.DestroyTexture(mVisibility[i]);
        }
        mHistory[i] = {};
        mVisibility[i] = {};
    }
    mStats.gridX = mStats.gridY = mStats.gridZ = 0;
    ReleaseKept();
}

void FroxelFog::ReleaseKept()
{
    for (rhi::TextureHandle* t : {&mKept.fog, &mKept.far, &mKept.depth})
    {
        if (t->IsValid())
        {
            mDevice.DestroyTexture(*t);
        }
        *t = {};
    }
    mKept.valid = false;
    mKept.width = mKept.height = mKept.gridX = mKept.gridY = mKept.gridZ = 0;
}

void FroxelFog::MakeKept(u32 width, u32 height)
{
    if (mKept.fog.IsValid() && mKept.width == width && mKept.height == height && mKept.gridX == mStats.gridX &&
        mKept.gridY == mStats.gridY && mKept.gridZ == mStats.gridZ)
    {
        return;
    }
    ReleaseKept();
    auto make = [&](rhi::TextureDimension dimension, rhi::Format format, u32 w, u32 h, u32 d, const char* name)
    {
        rhi::TextureHandle t =
            mDevice.CreateTexture({.dimension = dimension,
                                   .format = format,
                                   .width = w,
                                   .height = h,
                                   .depthOrArraySize = d,
                                   .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                   .debugName = name});
        AIR_CHECK(t.IsValid(), "FroxelFog: out of video memory for the fog's {}", name);
        return t;
    };
    mKept.fog = make(rhi::TextureDimension::Tex3D, rhi::Format::RGBA16_FLOAT, mStats.gridX, mStats.gridY, mStats.gridZ,
                     "Fog.Kept");
    mKept.far =
        make(rhi::TextureDimension::Tex2D, rhi::Format::RGBA16_FLOAT, mStats.gridX, mStats.gridY, 1, "Fog.FarKept");
    mKept.depth = make(rhi::TextureDimension::Tex2D, rhi::Format::R32_FLOAT, width, height, 1, "Fog.DepthKept");
    const rhi::Barrier barriers[] = {rhi::Barrier::Tex(mKept.fog, Access::None, Access::SRVCompute),
                                     rhi::Barrier::Tex(mKept.far, Access::None, Access::SRVCompute),
                                     rhi::Barrier::Tex(mKept.depth, Access::None, Access::SRVCompute)};
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    mKept.width = width;
    mKept.height = height;
    mKept.gridX = mStats.gridX;
    mKept.gridY = mStats.gridY;
    mKept.gridZ = mStats.gridZ;
}

FroxelFog::Kept FroxelFog::AddKept(rdg::RenderGraph& graph, u32 width, u32 height)
{
    if (!mKept.valid || mKept.width != width || mKept.height != height)
    {
        return {};
    }
    const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(mKept.frame), 16);
    std::memcpy(data.cpu, &mKept.frame, sizeof(mKept.frame));
    Kept kept;
    kept.output =
        MakeOutput(mKept.frame, width, height, graph.ImportTexture(mKept.fog, Access::SRVCompute, Access::SRVCompute),
                   graph.ImportTexture(mKept.far, Access::SRVCompute, Access::SRVCompute), data);
    kept.viewDepth = graph.ImportTexture(mKept.depth, Access::SRVCompute, Access::SRVCompute);
    return kept;
}

void FroxelFog::Resize(u32 gridX, u32 gridY, u32 gridZ)
{
    if (mHistory[0].IsValid() && mStats.gridX == gridX && mStats.gridY == gridY && mStats.gridZ == gridZ)
    {
        return;
    }
    Release();
    auto make = [&](rhi::Format format, const std::string& name)
    {
        rhi::TextureHandle t =
            mDevice.CreateTexture({.dimension = rhi::TextureDimension::Tex3D,
                                   .format = format,
                                   .width = gridX,
                                   .height = gridY,
                                   .depthOrArraySize = gridZ,
                                   .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                   .debugName = name});
        AIR_CHECK(t.IsValid(), "FroxelFog: out of video memory for the fog's {} ({} x {} x {} froxels)", name, gridX,
                  gridY, gridZ);
        return t;
    };
    std::vector<rhi::Barrier> barriers;
    for (u32 i = 0; i < 2; ++i)
    {
        mHistory[i] = make(rhi::Format::RGBA16_FLOAT, std::format("Fog.History{}", i));
        mVisibility[i] = make(rhi::Format::RG16_FLOAT, std::format("Fog.Visibility{}", i));
        barriers.push_back(rhi::Barrier::Tex(mHistory[i], Access::None, Access::SRVCompute));
        barriers.push_back(rhi::Barrier::Tex(mVisibility[i], Access::None, Access::SRVCompute));
    }
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    mStats.gridX = gridX;
    mStats.gridY = gridY;
    mStats.gridZ = gridZ;
    mFresh = true;
}

FroxelFog::Output FroxelFog::AddPasses(rdg::RenderGraph& graph, const renderer::GpuScene& scene,
                                       const FogSettings& settings, const Frame& frame)
{
    AIR_PROFILE_SCOPE("Fog.Light");
    const u32 tile = std::clamp(settings.tile, 2u, 32u);
    const u32 gridX = (frame.width + tile - 1) / tile;
    const u32 gridY = (frame.height + tile - 1) / tile;
    const u32 gridZ = std::clamp(settings.slices, 16u, 256u);
    Resize(gridX, gridY, gridZ);
    if (frame.accumulating)
    {
        MakeKept(frame.width, frame.height);
    }
    else if (mKept.fog.IsValid())
    {
        ReleaseKept();
    }

    // The brightest light groups at the camera, by power over the squared distance.
    mLightOrder.clear();
    for (u32 i = 0; i < u32(scene.lightGroups.size()); ++i)
    {
        const air::gpu::LightGroup& l = scene.lightGroups[i];
        const hlsl::float3 d = l.centre - frame.cameraPosition;
        const float score = l.power / std::max(hlsl::dot(d, d), std::max(l.radius * l.radius, 0.01f));
        if (score > 0.0f)
        {
            mLightOrder.emplace_back(score, i);
        }
    }
    const u32 lightCount = std::min({u32(mLightOrder.size()), settings.lights, gpu::kFroxelMaxLights});
    std::partial_sort(mLightOrder.begin(), mLightOrder.begin() + lightCount, mLightOrder.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    mStats.lights = lightCount;

    gpu::FroxelFrame fr{};
    fr.gridX = gridX;
    fr.gridY = gridY;
    fr.gridZ = gridZ;
    fr.tile = tile;
    fr.nearDepth = std::max(settings.nearDepth, 0.05f);
    fr.farDepth = std::max(settings.distance, fr.nearDepth * 2.0f);
    fr.depthRatio = fr.farDepth / fr.nearDepth + 1.0f;
    fr.mediaCount = u32(scene.fog.size());
    fr.mediaTable = mDevice.GetBindlessSRV(scene.fogTable);
    fr.lightCount = lightCount;
    fr.frame = frame.frameIndex;
    fr.rate = frame.accumulating ? 1u : std::max(settings.rate, 1u);
    fr.maxFrames = frame.accumulating ? 65000u : std::max(settings.history, 1u);
    const bool history = frame.historyValid && !mFresh;
    fr.flags = (history ? gpu::kFroxelHistory : 0u) |
               (!scene.fog.empty() && scene.fog[0].type == air::gpu::kFogLayer ? gpu::kFroxelLayer : 0u);
    fr.groundAlbedo = std::clamp(settings.groundAlbedo, 0.0f, 1.0f);
    fr.multiple = std::max(settings.multiple, 0.0f);
    fr.drift = frame.drift;
    const u64 bytes = sizeof(fr) + u64(lightCount) * sizeof(air::gpu::LightGroup);
    const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(bytes, 16);
    std::memcpy(data.cpu, &fr, sizeof(fr));
    for (u32 i = 0; i < lightCount; ++i)
    {
        std::memcpy(static_cast<u8*>(data.cpu) + sizeof(fr) + i * sizeof(air::gpu::LightGroup),
                    &scene.lightGroups[mLightOrder[i].second], sizeof(air::gpu::LightGroup));
    }

    const u32 previous = mCurrent;
    mCurrent = 1 - mCurrent;
    mFresh = false;
    const rdg::TextureRef historyIn = graph.ImportTexture(mHistory[previous], Access::SRVCompute, Access::SRVCompute);
    const rdg::TextureRef historyOut = graph.ImportTexture(mHistory[mCurrent], Access::SRVCompute, Access::SRVCompute);
    const rdg::TextureRef visibilityIn =
        graph.ImportTexture(mVisibility[previous], Access::SRVCompute, Access::SRVCompute);
    const rdg::TextureRef visibilityOut =
        graph.ImportTexture(mVisibility[mCurrent], Access::SRVCompute, Access::SRVCompute);
    const rdg::TextureRef tileDepth =
        graph.CreateTexture({.format = rhi::Format::R32_FLOAT,
                             .width = gridX,
                             .height = gridY,
                             .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                             .debugName = "Fog.TileDepth"});
    const bool keep = frame.accumulating;
    const rdg::TextureRef depthKeep =
        keep ? graph.ImportTexture(mKept.depth, Access::SRVCompute, Access::SRVCompute) : rdg::TextureRef{};
    const rdg::TextureRef scatter =
        keep ? graph.ImportTexture(mKept.fog, Access::SRVCompute, Access::SRVCompute)
             : graph.CreateTexture({.dimension = rhi::TextureDimension::Tex3D,
                                    .format = rhi::Format::RGBA16_FLOAT,
                                    .width = gridX,
                                    .height = gridY,
                                    .depthOrArraySize = gridZ,
                                    .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                    .debugName = "Fog.Light"});
    const rdg::TextureRef far =
        keep ? graph.ImportTexture(mKept.far, Access::SRVCompute, Access::SRVCompute)
             : graph.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                    .width = gridX,
                                    .height = gridY,
                                    .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                    .debugName = "Fog.Far"});
    if (keep)
    {
        mKept.frame = fr;
        mKept.frame.lightCount = 0;
        mKept.valid = true;
    }
    gpu::FroxelConstants base = frame.scene;
    base.depthKeep = air::gpu::kInvalidIndex;
    base.froxelData = data.srv;
    base.froxelOffset = u32(data.offset);

    const rhi::PipelineHandle tilePipeline = mTileDepth.Get(mDevice);
    const rhi::PipelineHandle injectPipeline = mInject.Get(mDevice);
    const rhi::PipelineHandle integratePipeline = mIntegrate.Get(mDevice);
    AIR_CHECK(tilePipeline.IsValid() && injectPipeline.IsValid() && integratePipeline.IsValid(),
              "FroxelFog: the fog's shaders did not compile");
    const rdg::TextureRef viewDepth = frame.viewDepth;
    graph.AddPass(
        "Fog.TileDepth", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(viewDepth, Access::SRVCompute);
            b.Write(tileDepth, Access::UAVCompute);
            if (depthKeep.IsValid())
            {
                b.Write(depthKeep, Access::UAVCompute);
            }
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::FroxelConstants c = base;
            c.viewDepth = ctx.SRV(viewDepth);
            c.tileDepth = ctx.UAV(tileDepth);
            c.depthKeep = depthKeep.IsValid() ? ctx.UAV(depthKeep) : air::gpu::kInvalidIndex;
            ctx.cmd.SetPipeline(tilePipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((gridX + 7) / 8, (gridY + 7) / 8, 1);
        });
    graph.AddPass(
        "Fog.Inject", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(tileDepth, Access::SRVCompute);
            b.Read(historyIn, Access::SRVCompute);
            b.Read(visibilityIn, Access::SRVCompute);
            b.Write(historyOut, Access::UAVCompute);
            b.Write(visibilityOut, Access::UAVCompute);
            b.Write(scatter, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::FroxelConstants c = base;
            c.tileDepth = ctx.SRV(tileDepth);
            c.scatter = ctx.UAV(scatter);
            c.historyIn = ctx.SRV(historyIn);
            c.historyOut = ctx.UAV(historyOut);
            c.visibilityIn = ctx.SRV(visibilityIn);
            c.visibilityOut = ctx.UAV(visibilityOut);
            ctx.cmd.SetPipeline(injectPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((gridX + 3) / 4, (gridY + 3) / 4, (gridZ + 3) / 4);
        });
    graph.AddPass(
        "Fog.Integrate", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Write(scatter, Access::UAVCompute);
            b.Write(far, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::FroxelConstants c = base;
            c.scatter = ctx.UAV(scatter);
            c.far = ctx.UAV(far);
            ctx.cmd.SetPipeline(integratePipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((gridX + 7) / 8, (gridY + 7) / 8, 1);
        });
    return MakeOutput(fr, frame.width, frame.height, scatter, far, data);
}

} // namespace air::pt
