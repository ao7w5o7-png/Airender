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
    mPipeline.Destroy(mDevice);
}

void WaterRefract::Initialize(const std::filesystem::path& shaderDir)
{
    mPipeline.Load(mDevice, shaderDir, "WaterRefract.cs", "PathTracer.WaterRefract", sizeof(gpu::IndirectConstants));
}

void WaterRefract::SetFrame(const Frame& frame)
{
    mFrame = frame;
    mFramePipeline = mPipeline.Get(mDevice);
    AIR_CHECK(mFramePipeline.IsValid(), "PathTracer: WaterRefract.cs did not compile");
}

void WaterRefract::AddPasses(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const
{
    const Frame frame = mFrame;
    const rhi::PipelineHandle pipeline = mFramePipeline;
    AIR_CHECK(frame.paths.IsValid() && frame.accumulation.IsValid(),
              "PathTracer.WaterRefract: the frame's paths and samples are not set");
    // As many threads as the kernel appended vertices (DispatchIndirect at kWaterRefractArgsOffset).
    graph.AddPass(
        "PathTracer.WaterRefract", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(frame.paths, Access::IndirectArgs | Access::SRVCompute);
            b.Read(cache.cells, Access::SRVCompute);
            b.Write(cache.keys, Access::UAVCompute);
            b.Write(cache.sums, Access::UAVCompute);
            b.Write(cache.list, Access::UAVCompute);
            b.Write(cache.args, Access::UAVCompute);
            b.Write(frame.accumulation, Access::UAVCompute);
            if (frame.surfaceLight.IsValid())
            {
                b.Write(frame.surfaceLight, Access::UAVCompute);
            }
            if (frame.diffuseSignal.IsValid())
            {
                b.Write(frame.diffuseSignal, Access::UAVCompute);
                b.Write(frame.specularSignal, Access::UAVCompute);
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
            c.output0 = frame.surfaceLight.IsValid() ? ctx.UAV(frame.surfaceLight) : air::gpu::kInvalidIndex;
            c.diffuseSignal = frame.diffuseSignal.IsValid() ? ctx.UAV(frame.diffuseSignal) : air::gpu::kInvalidIndex;
            c.specularSignal = frame.diffuseSignal.IsValid() ? ctx.UAV(frame.specularSignal) : air::gpu::kInvalidIndex;
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.DispatchIndirect(ctx.Get(frame.paths), gpu::kWaterRefractArgsOffset);
        });
}

} // namespace air::pt
