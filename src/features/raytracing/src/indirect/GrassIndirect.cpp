#include "GrassIndirect.h"

#include "air/core/Assert.h"
#include "air/renderer/shader/SceneShared.h"

namespace air::pt
{

using rhi::Access;

GrassIndirect::~GrassIndirect()
{
    mPipeline.Destroy(mDevice);
    mAsk.Destroy(mDevice);
}

void GrassIndirect::Initialize(const std::filesystem::path& shaderDir)
{
    mAsk.Load(mDevice, shaderDir, "GrassAsk.cs", "Grass.Ask", sizeof(gpu::IndirectConstants));
    mPipeline.Load(mDevice, shaderDir, "GrassIndirect.cs", "Grass.Indirect", sizeof(gpu::IndirectConstants));
}

void GrassIndirect::SetFrame(const Frame& frame)
{
    mFrame = frame;
    mFramePipeline = mPipeline.Get(mDevice);
    mFrameAsk = mAsk.Get(mDevice);
    AIR_CHECK(mFramePipeline.IsValid() && mFrameAsk.IsValid(), "Grass.Indirect did not compile");
}

void GrassIndirect::AddAsks(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const
{
    const Frame frame = mFrame;
    const rhi::PipelineHandle pipeline = mFrameAsk;
    graph.AddPass(
        "Grass.Ask", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(frame.primaryHits, Access::SRVCompute);
            b.Read(frame.ground[0], Access::SRVCompute);
            b.Read(frame.ground[1], Access::SRVCompute);
            for (rdg::BufferRef buffer : {cache.keys, cache.sums, cache.list, cache.args})
            {
                b.Write(buffer, Access::UAVCompute);
            }
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::IndirectConstants c = cache.base;
            c.cacheKeys = ctx.UAV(cache.keys);
            c.cacheSums = ctx.UAV(cache.sums);
            c.cacheList = ctx.UAV(cache.list);
            c.cacheArgs = ctx.UAV(cache.args);
            c.primaryHits = ctx.SRV(frame.primaryHits);
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((frame.width + 7) / 8, (frame.height + 7) / 8, 1);
        });
}

void GrassIndirect::AddPasses(rdg::RenderGraph& graph, const IndirectCacheBinding& cache) const
{
    const Frame frame = mFrame;
    AIR_CHECK(frame.sky.IsValid() && frame.sunShare.IsValid() && frame.samples.IsValid(),
              "Grass.Indirect: the frame's light is not set");
    const rhi::PipelineHandle pipeline = mFramePipeline;
    graph.AddPass(
        "Grass.Indirect", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(frame.primaryHits, Access::SRVCompute);
            b.Read(frame.sky, Access::SRVCompute);
            for (rdg::TextureRef t :
                 {frame.diffuseAlbedo, frame.specularAlbedo, frame.sunShare, frame.ground[0], frame.ground[1]})
            {
                b.Read(t, Access::SRVCompute);
            }
            b.Read(cache.cells, Access::SRVCompute);
            b.Write(cache.keys, Access::UAVCompute); // (only read)
            b.Write(frame.samples, Access::UAVCompute);
            if (frame.surfaceLight.IsValid())
            {
                b.Write(frame.surfaceLight, Access::UAVCompute);
            }
        },
        [=](rdg::PassContext& ctx)
        {
            gpu::IndirectConstants c = cache.base;
            c.cacheKeys = ctx.UAV(cache.keys);
            c.cacheCells = ctx.SRV(cache.cells);
            c.primaryHits = ctx.SRV(frame.primaryHits);
            c.diffuseAlbedo = ctx.SRV(frame.diffuseAlbedo);
            c.specularAlbedo = ctx.SRV(frame.specularAlbedo);
            c.input0 = ctx.SRV(frame.sky);
            c.input1 = ctx.SRV(frame.sunShare);
            c.light = ctx.UAV(frame.samples);
            c.output0 = frame.surfaceLight.IsValid() ? ctx.UAV(frame.surfaceLight) : air::gpu::kInvalidIndex;
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch((frame.width + 7) / 8, (frame.height + 7) / 8, 1);
        });
}

} // namespace air::pt
