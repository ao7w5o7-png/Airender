#include "WaterRefract.h"

#include "CloudMarcher.h"
#include "WaterShared.h"

#include "air/core/Assert.h"

namespace air::pt
{

using rhi::Access;

WaterRefract::WaterRefract(rhi::Device& device) : mDevice(device) {}

WaterRefract::~WaterRefract()
{
    mRefract.Destroy(mDevice);
    mMirror.Destroy(mDevice);
}

void WaterRefract::Initialize(const std::filesystem::path& shaderDir)
{
    const u32 bytes = sizeof(gpu::IndirectConstants);
    mRefract.Load(mDevice, shaderDir, "WaterRefract.cs", "PathTracer.WaterRefract", bytes);
    mMirror.Load(mDevice, shaderDir, "WaterMirror.cs", "PathTracer.WaterMirror", bytes);
}

void WaterRefract::SetFrame(const Frame& frame)
{
    mFrame = frame;
    mFrameRefract = frame.refracts ? mRefract.Get(mDevice) : rhi::PipelineHandle{};
    mFrameMirror = frame.mirrors != nullptr ? mMirror.Get(mDevice) : rhi::PipelineHandle{};
    AIR_CHECK(!frame.refracts || mFrameRefract.IsValid(), "PathTracer: WaterRefract.cs did not compile");
    AIR_CHECK(frame.mirrors == nullptr || mFrameMirror.IsValid(), "PathTracer: WaterMirror.cs did not compile");
}

void WaterRefract::AddPasses(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const
{
    const Frame frame = mFrame;
    AIR_CHECK(frame.paths.IsValid() && frame.accumulation.IsValid(),
              "PathTracer.WaterRefract: the frame's paths and samples are not set");
    // As many threads as the kernel appended entries (DispatchIndirect at `argsOffset` of the paths' buffer).
    // Their light goes to the frame's samples and the surfaces' light, and to the mirrors' image or the signals.
    const auto add =
        [&](const char* name, rhi::PipelineHandle pipeline, u64 argsOffset, const MirrorFilter::Image& image)
    {
        const bool mirrors = image.light.IsValid();
        const rdg::TextureRef diffuseSignal = mirrors ? rdg::TextureRef{} : frame.diffuseSignal;
        const rdg::TextureRef specularSignal = mirrors ? rdg::TextureRef{} : frame.specularSignal;
        const rdg::TextureRef surfaceLight = frame.surfaceLight;
        graph.AddPass(
            name, rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(frame.paths, Access::IndirectArgs | Access::SRVCompute);
                b.Read(cache.cells, Access::SRVCompute);
                b.Write(cache.keys, Access::UAVCompute);
                b.Write(cache.sums, Access::UAVCompute);
                b.Write(cache.list, Access::UAVCompute);
                b.Write(cache.args, Access::UAVCompute);
                if (mirrors)
                {
                    b.Write(image.light, Access::UAVCompute);
                    b.Write(image.lobes, Access::UAVCompute);
                }
                b.Write(frame.accumulation, Access::UAVCompute);
                if (surfaceLight.IsValid())
                {
                    b.Write(surfaceLight, Access::UAVCompute);
                }
                if (diffuseSignal.IsValid())
                {
                    b.Write(diffuseSignal, Access::UAVCompute);
                    b.Write(specularSignal, Access::UAVCompute);
                }
                if (frame.clouds)
                {
                    frame.clouds->DeclareReads(b);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                gpu::IndirectConstants c = cache.base;
                c.cacheKeys = ctx.UAV(cache.keys);
                c.cacheCells = ctx.SRV(cache.cells);
                c.cacheSums = ctx.UAV(cache.sums);
                c.cacheList = ctx.UAV(cache.list);
                c.cacheArgs = ctx.UAV(cache.args);
                c.input0 = ctx.SRV(frame.paths);
                c.light = ctx.UAV(frame.accumulation);
                const u32 shown = surfaceLight.IsValid() ? ctx.UAV(surfaceLight) : air::gpu::kInvalidIndex;
                if (mirrors)
                {
                    c.output0 = ctx.UAV(image.light);
                    c.output1 = ctx.UAV(image.lobes);
                    c.input1 = shown;
                }
                else
                {
                    c.output0 = shown;
                }
                c.diffuseSignal = diffuseSignal.IsValid() ? ctx.UAV(diffuseSignal) : air::gpu::kInvalidIndex;
                c.specularSignal = diffuseSignal.IsValid() ? ctx.UAV(specularSignal) : air::gpu::kInvalidIndex;
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.DispatchIndirect(ctx.Get(frame.paths), argsOffset);
            });
    };
    if (frame.mirrors != nullptr)
    {
        const MirrorFilter::Image image = frame.mirrors->CreateImage(graph, frame.width, frame.height, true);
        add("PathTracer.WaterMirror", mFrameMirror, gpu::kWaterBranchArgsOffset, image);
        frame.mirrors->AddPasses(graph, image, frame.accumulation, frame.surfaceLight);
    }
    if (frame.refracts)
    {
        add("PathTracer.WaterRefract", mFrameRefract, gpu::kWaterRefractArgsOffset, {});
    }
}

} // namespace air::pt
