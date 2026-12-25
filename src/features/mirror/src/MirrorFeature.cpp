// Mirror feature: the reflections of mirror materials (renderer::Material::mirror) drawn after the denoiser and the
// upscaler, at the output resolution, from the denoised frame itself (MirrorShared.h, docs/architecture.md §8.26).
// Put it after the denoiser / upscaler and before the tone curve: raytracing,dlss,mirror,tonemap.

#include "air/renderer/RenderFeature.h"
#include "air/renderer/ShaderLoader.h"

#include "MirrorShared.h"

#include <cmath>
#include <cstring>

namespace air::mirror
{
namespace
{

using rhi::Access;

class MirrorFeature final : public renderer::RenderFeature
{
public:
    MirrorFeature()
    {
        mParameters.Add("enabled", &mEnabled,
                        "Draw the mirrors' reflections after the denoiser (off: the path tracer reflects them, "
                        "denoised with the rest)");
        mParameters.Add("view", &mView,
                        "0 lit; 1 the mirrors' reflected light (before the Fresnel); 2 where it came from: green the "
                        "frame, blue the sky in the frame, light blue the sky model, red the stand-in",
                        0, gpu::kMirrorViewSource);
    }

    ~MirrorFeature() override
    {
        if (mDevice)
        {
            mDevice->DestroyPipeline(mReflect);
        }
    }

    bool Initialize(const renderer::FeatureInitContext& context) override
    {
        mDevice = &context.device;
        mReflect = mDevice->CreateComputePipeline(
            {.shader = renderer::LoadShader(*mDevice, context.shaderDir, "Reflect.cs", "Main"),
             .pushConstantBytes = sizeof(gpu::MirrorConstants),
             .debugName = "Mirror.Reflect"});
        return mReflect.IsValid();
    }

    // The path tracer leaves the mirrors' specular lobes out while this draws them.
    std::vector<std::string_view> ConsumedSlots() const override
    {
        return mEnabled ? std::vector<std::string_view>{renderer::slots::kMirrorSurfaces, renderer::slots::kSeaRays}
                        : std::vector<std::string_view>{};
    }

    void AddPasses(renderer::FrameContext& context) override
    {
        const renderer::GpuScene& scene = context.scene;
        renderer::Blackboard& bb = context.blackboard;
        if (!mEnabled || !scene.mirrorMaterials || !scene.tlas.IsValid() ||
            bb.GetValue(renderer::slots::kOutputIsDisplay) != 0.0 || bb.GetValue(renderer::slots::kFurnace) != 0.0)
        {
            return;
        }
        rdg::RenderGraph& graph = context.graph;
        const renderer::Camera& camera = context.camera;
        gpu::MirrorFrame frame{};
        const float aspect = float(context.width) / float(context.height);
        frame.position = {camera.position, std::tan(camera.verticalFov * 0.5f)};
        frame.forward = {camera.Forward(), aspect};
        frame.right = {camera.Right(), 0.0f};
        frame.up = {camera.Up(), 0.0f};
        frame.sky = scene.sky;
        frame.width = context.width;
        frame.height = context.height;
        frame.exposure = float(bb.GetValue(renderer::slots::kExposure, renderer::ExposureScale(camera.ev100)));
        frame.view = mView;
        frame.tlas = mDevice->GetBindlessSRV(scene.tlas);
        frame.instances = mDevice->GetBindlessSRV(scene.instances);
        frame.materials = mDevice->GetBindlessSRV(scene.materials);
        frame.textureSets = mDevice->GetBindlessSRV(scene.textureSetTable);
        frame.skyTable = mDevice->GetBindlessSRV(scene.skyTable);
        const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(frame), 16);
        std::memcpy(data.cpu, &frame, sizeof(frame));

        // The frame as it came: the reflections read it while the output gets them.
        const rdg::TextureRef output = context.output;
        const rdg::TextureRef copy =
            graph.CreateTexture({.format = rhi::Format::RGBA16_FLOAT,
                                 .width = context.width,
                                 .height = context.height,
                                 .usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::CopyDst,
                                 .debugName = "Mirror.Frame"});
        graph.AddPass(
            "Mirror.Copy", rdg::PassFlags::Copy,
            [&](rdg::PassBuilder& b)
            {
                b.Read(output, Access::CopySrc);
                b.Write(copy, Access::CopyDst);
            },
            [=](rdg::PassContext& ctx) { ctx.cmd.CopyTexture(ctx.Get(copy), ctx.Get(output)); });

        gpu::MirrorConstants constants{};
        constants.frameData = data.srv;
        constants.frameOffset = u32(data.offset);
        const u32 width = context.width;
        const u32 height = context.height;
        const rhi::PipelineHandle pipeline = mReflect;
        graph.AddPass(
            "Mirror.Reflect", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(copy, Access::SRVCompute);
                b.Write(output, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                constants.frame = ctx.SRV(copy);
                constants.output = ctx.UAV(output);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&constants, sizeof(constants));
                ctx.cmd.Dispatch((width + 7) / 8, (height + 7) / 8, 1);
            });
    }

private:
    rhi::Device* mDevice = nullptr;
    rhi::PipelineHandle mReflect;
    bool mEnabled = true;
    u32 mView = gpu::kMirrorViewLit;
};

} // namespace
} // namespace air::mirror

namespace air::features
{

void Register_mirror(renderer::FeatureRegistry& registry)
{
    registry.Register({"mirror",
                       "Reflections of mirror materials after the denoiser, from the denoised frame (§8.26): put it "
                       "before the tone curve",
                       [] { return std::make_unique<mirror::MirrorFeature>(); }});
}

} // namespace air::features
