#include "MirrorFilter.h"

#include "WaterShared.h"

#include "air/core/Assert.h"
#include "air/renderer/shader/SceneShared.h"

#include <algorithm>

namespace air::pt
{

using hlsl::float2;
using hlsl::float3;
using rhi::Access;

namespace
{

constexpr u32 kGroupSize = 8; // WaterMirrorFilter.hlsl's

rdg::TextureRef CreateTexture(rdg::RenderGraph& graph, const char* name, u32 width, u32 height,
                              rhi::Format format = rhi::Format::RGBA16_FLOAT)
{
    return graph.CreateTexture({.format = format,
                                .width = width,
                                .height = height,
                                .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                .debugName = name});
}

void Dispatch(rdg::PassContext& ctx, rhi::PipelineHandle pipeline, const gpu::WaterMirrorFilterConstants& constants)
{
    ctx.cmd.SetPipeline(pipeline);
    ctx.cmd.PushConstants(&constants, sizeof(constants));
    ctx.cmd.Dispatch((constants.width + kGroupSize - 1) / kGroupSize, (constants.height + kGroupSize - 1) / kGroupSize,
                     1);
}

} // namespace

MirrorFilter::MirrorFilter(rhi::Device& device) : mDevice(device) {}

MirrorFilter::~MirrorFilter()
{
    mFilter.Destroy(mDevice);
}

void MirrorFilter::Initialize(const std::filesystem::path& shaderDir)
{
    mFilter.Load(mDevice, shaderDir, "WaterMirrorFilter.cs", "PathTracer.WaterMirror.Filter",
                 sizeof(gpu::WaterMirrorFilterConstants));
}

void MirrorFilter::SetFrame(u32 samplesPerPixel, float exposure, const gpu::CameraData& camera, float2 jitter)
{
    mToSamples = float(samplesPerPixel) / std::max(exposure, 1e-30f);
    mCamera = camera;
    mJitter = jitter;
}

MirrorFilter::Image MirrorFilter::CreateImage(rdg::RenderGraph& graph, u32 width, u32 height, bool cleared)
{
    const Image image{.light = CreateTexture(graph, "PathTracer.WaterMirror.Light", width, height),
                      .lobes =
                          CreateTexture(graph, "PathTracer.WaterMirror.Lobes", width, height, rhi::Format::RGBA32_UINT),
                      .width = width,
                      .height = height};
    if (cleared)
    {
        const rhi::PipelineHandle pipeline = mFilter.Get(mDevice);
        AIR_CHECK(pipeline.IsValid(), "PathTracer: WaterMirrorFilter.cs did not compile");
        graph.AddPass(
            "PathTracer.WaterMirror.Clear", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b) { b.Write(image.light, Access::UAVCompute); },
            [=](rdg::PassContext& ctx)
            {
                gpu::WaterMirrorFilterConstants c{};
                c.image = ctx.UAV(image.light);
                c.width = image.width;
                c.height = image.height;
                c.step = gpu::kMirrorStepClear;
                Dispatch(ctx, pipeline, c);
            });
    }
    return image;
}

void MirrorFilter::AddPasses(rdg::RenderGraph& graph, const Image& image, rdg::TextureRef samples,
                             rdg::TextureRef surfaceLight)
{
    const rhi::PipelineHandle pipeline = mFilter.Get(mDevice);
    AIR_CHECK(pipeline.IsValid(), "PathTracer: WaterMirrorFilter.cs did not compile");
    // Camera.hlsli's CameraRayDirection through a pixel's jittered sample, in steps of a pixel.
    const auto axis = [](const hlsl::float4& v, float scale) { return float3(v.x, v.y, v.z) * scale; };
    const float tanHalf = mCamera.position.w;
    const float3 right = axis(mCamera.right, 2.0f * tanHalf * mCamera.forward.w / float(image.width));
    const float3 down = axis(mCamera.up, -2.0f * tanHalf / float(image.height));
    const float3 corner = axis(mCamera.forward, 1.0f) + right * (0.5f + mJitter.x - 0.5f * float(image.width)) +
                          down * (0.5f + mJitter.y - 0.5f * float(image.height));
    const auto constants = [=](u32 step)
    {
        gpu::WaterMirrorFilterConstants c{};
        c.corner = corner;
        c.width = image.width;
        c.right = right;
        c.height = image.height;
        c.down = down;
        c.step = step;
        return c;
    };
    const rdg::TextureRef means = CreateTexture(graph, "PathTracer.WaterMirror.Means", image.width, image.height);
    graph.AddPass(
        "PathTracer.WaterMirror.Means", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(image.light, Access::SRVCompute);
            b.Read(image.lobes, Access::SRVCompute);
            b.Write(means, Access::UAVCompute);
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::WaterMirrorFilterConstants c = constants(gpu::kMirrorStepMeans);
            c.image = ctx.SRV(image.light);
            c.lobes = ctx.SRV(image.lobes);
            c.means = ctx.UAV(means);
            Dispatch(ctx, pipeline, c);
        });
    const float toSamples = mToSamples;
    graph.AddPass(
        "PathTracer.WaterMirror.Filter", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(image.light, Access::SRVCompute);
            b.Read(image.lobes, Access::SRVCompute);
            b.Read(means, Access::SRVCompute);
            b.Write(samples, Access::UAVCompute);
            if (surfaceLight.IsValid())
            {
                b.Write(surfaceLight, Access::UAVCompute);
            }
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::WaterMirrorFilterConstants c = constants(gpu::kMirrorStepSpread);
            c.image = ctx.SRV(image.light);
            c.lobes = ctx.SRV(image.lobes);
            c.means = ctx.SRV(means);
            c.samples = ctx.UAV(samples);
            c.surfaceLight = surfaceLight.IsValid() ? ctx.UAV(surfaceLight) : air::gpu::kInvalidIndex;
            c.toSamples = toSamples;
            Dispatch(ctx, pipeline, c);
        });
}

} // namespace air::pt
