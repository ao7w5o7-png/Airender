#include "air/renderer/GpuParticles.h"

#include "air/renderer/ShaderLoader.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <utility>

namespace air::renderer
{
bool ParticleBatch::Add(const gpu::ParticleEmitter& e)
{
    const auto finite = [](hlsl::float3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
    if (mEmitters.size() >= gpu::kParticleEmitters || !e.count || e.count > gpu::kParticleLanes ||
        !finite(e.sheetShear) || !(e.sheetTaper >= 0 && e.sheetTaper <= 1) || e.strandSize > e.count ||
        !(e.taper >= 0 && e.taper <= 1 && e.breakupRate >= 0 && e.initialWidth >= 0) ||
        !std::isfinite(e.breakupRate + e.initialWidth) ||
        !(e.age >= 0 && e.age < e.lifetime && e.duration >= 0 && e.duration < e.lifetime) ||
        !(e.density > 0 && e.radiusMin >= 0 && e.radiusMax >= e.radiusMin && e.growth >= 0) ||
        !(e.drag >= 0 && e.dragSpread >= 0 && e.dragSpread <= 1 && e.decay >= 0 && e.fadeIn > 0 && e.fadeOut > 0) ||
        !std::isfinite(e.lifetime + e.density + e.radiusMax + e.growth + e.drag + e.decay + e.fadeIn + e.fadeOut) ||
        !std::isfinite(e.gravity) || !finite(e.origin) || !finite(e.sourceVelocity) || !finite(e.velocity) ||
        !finite(e.velocitySpread) || !finite(e.wind) || !finite(e.extent) || !finite(e.radiance))
        return false;
    mEmitters.push_back(e);
    return true;
}

void ParticleBatch::Reset()
{
    mEmitters.clear();
    cameraVelocity = {};
    shutter = ParticleBatch{}.shutter;
    farLimit = ParticleBatch{}.farLimit;
}

namespace
{
class GpuParticles final : public RenderFeature
{
public:
    explicit GpuParticles(ParticleSource source) : mSource(std::move(source)) {}
    ~GpuParticles() override
    {
        if (mDevice)
        {
            mReset.Destroy(*mDevice);
            mSimulate.Destroy(*mDevice);
            mComposite.Destroy(*mDevice);
        }
    }

    bool Initialize(const FeatureInitContext& context) override
    {
        mDevice = &context.device;
        const auto dir = context.shaderDir.parent_path() / "renderer";
        constexpr auto bytes = sizeof(gpu::ParticleConstants);
        mReset.Load(*mDevice, dir, "ParticleReset.cs", "Particles.Reset", bytes);
        mSimulate.Load(*mDevice, dir, "ParticleSimulate.cs", "Particles.Simulate", bytes);
        mComposite.Load(*mDevice, dir, "ParticleComposite.cs", "Particles.Composite", bytes);
        return mSource && mReset.IsAvailable() && mSimulate.IsAvailable() && mComposite.IsAvailable();
    }

    std::vector<std::string_view> ConsumedSlots() const override { return {slots::kViewDepth}; }

    void AddPasses(FrameContext& context) override
    {
        using rhi::Access;
        using rhi::BufferUsage;
        const auto depth = context.blackboard.FindTexture(slots::kViewDepth);
        if (!depth || context.blackboard.GetValue(slots::kOutputIsDisplay) != 0)
            return;
        auto& batch = mBatch;
        batch.Reset();
        mSource(context, batch);
        const auto& emitters = batch.Emitters();
        if (emitters.empty())
            return;

        const auto reset = mReset.Get(*mDevice);
        const auto simulate = mSimulate.Get(*mDevice);
        const auto composite = mComposite.Get(*mDevice);
        if (!reset.IsValid() || !simulate.IsValid() || !composite.IsValid())
            return;

        const auto groups = u32(emitters.size());
        auto& graph = context.graph;
        const auto bytes = groups * sizeof(gpu::ParticleEmitter);
        const auto upload = graph.AllocateUpload(bytes, 16);
        std::memcpy(upload.cpu, emitters.data(), bytes);

        gpu::ParticleConstants g{};
        g.upload = upload.srv;
        g.emitters = u32(upload.offset);
        g.width = context.width;
        g.height = context.height;
        g.scale = {float(context.renderWidth) / g.width, float(context.renderHeight) / g.height};
        g.jitter = {float(context.blackboard.GetValue(slots::kJitterX)),
                    float(context.blackboard.GetValue(slots::kJitterY))};
        const auto& camera = context.camera;
        g.eye = camera.position;
        g.focal = .5f * float(g.height) / std::tan(.5f * camera.verticalFov);
        g.forward = camera.Forward();
        g.right = camera.Right();
        g.up = camera.Up();
        g.shutter = batch.shutter;
        g.farLimit = batch.farLimit;
        g.cameraVelocity = batch.cameraVelocity;
        g.exposure = float(context.blackboard.GetValue(slots::kExposure, 1.0));
        constexpr u32 tile = gpu::kParticleTile;
        g.tiles = ((g.width + tile - 1) / tile) * ((g.height + tile - 1) / tile);
        // Bucket the buffer so changing source counts reuse the transient pool.
        g.capacity = std::bit_ceil(groups) * gpu::kParticleLanes;
        const auto arena = graph.CreateBuffer(
            {.size = gpu::ParticleBytes(g.tiles, g.capacity),
             .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::Indirect,
             .debugName = "Particles.Arena"});
        graph.AddPass(
            "Particles.Reset", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b) { b.Write(arena, Access::UAVCompute); },
            [=](rdg::PassContext& ctx) mutable
            {
                g.arena = ctx.UAV(arena);
                ctx.cmd.SetPipeline(reset);
                ctx.cmd.PushConstants(&g, sizeof(g));
                ctx.cmd.Dispatch((g.tiles + 127) / 128, 1, 1);
            });
        graph.AddPass(
            "Particles.Simulate", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b) { b.Write(arena, Access::UAVCompute); },
            [=](rdg::PassContext& ctx) mutable
            {
                g.arena = ctx.UAV(arena);
                ctx.cmd.SetPipeline(simulate);
                ctx.cmd.PushConstants(&g, sizeof(g));
                ctx.cmd.Dispatch(groups, 1, 1);
            });
        const auto output = context.output;
        graph.AddPass(
            "Particles.Composite", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(arena, Access::IndirectArgs | Access::SRVCompute);
                b.Read(*depth, Access::SRVCompute);
                b.Write(output, Access::UAVCompute);
            },
            [=](rdg::PassContext& ctx) mutable
            {
                g.arena = ctx.SRV(arena);
                g.depth = ctx.SRV(*depth);
                g.output = ctx.UAV(output);
                ctx.cmd.SetPipeline(composite);
                ctx.cmd.PushConstants(&g, sizeof(g));
                ctx.cmd.DispatchIndirect(ctx.Get(arena), 0);
            });
    }

private:
    ParticleSource mSource;
    ParticleBatch mBatch;
    rhi::Device* mDevice = nullptr;
    LazyComputePipeline mReset, mSimulate, mComposite;
};
} // namespace

std::unique_ptr<RenderFeature> MakeGpuParticles(ParticleSource source)
{
    return std::make_unique<GpuParticles>(std::move(source));
}
} // namespace air::renderer
