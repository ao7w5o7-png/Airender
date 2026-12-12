#include "FluidScene.h"

#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/SceneShared.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>

namespace air::renderer
{

using rhi::Access;

namespace
{

constexpr float kMaxStep = 1.0f / 30.0f; // seconds a step advances at most (longer frames take several)
constexpr u32 kMaxSteps = 4;

bool SameBox(const Fluid& a, const Fluid& b)
{
    return a.position == b.position && a.size == b.size && a.resolution == b.resolution;
}

} // namespace

FluidScene::FluidScene(rhi::Device& device, std::shared_ptr<const Terrain> terrain, u64* version)
    : mDevice(device), mTerrain(std::move(terrain)), mVersion(version)
{
}

FluidScene::~FluidScene()
{
    for (std::unique_ptr<Sim>& sim : mSims)
    {
        if (sim)
        {
            Release(*sim);
        }
    }
    mPipeline.Destroy(mDevice);
}

void FluidScene::SetFluids(const std::vector<Fluid>& fluids)
{
    for (size_t i = fluids.size(); i < mSims.size(); ++i)
    {
        if (mSims[i])
        {
            Release(*mSims[i]);
        }
    }
    mSims.resize(fluids.size());
    for (size_t i = 0; i < fluids.size(); ++i)
    {
        const Fluid& f = fluids[i];
        std::unique_ptr<Sim>& sim = mSims[i];
        if (!f.enabled)
        {
            if (sim)
            {
                Release(*sim);
                sim.reset();
            }
            continue;
        }
        if (sim && SameBox(sim->desc, f))
        {
            sim->desc = f; // its parameters, from the next step
            continue;
        }
        if (sim)
        {
            Release(*sim);
        }
        sim = std::make_unique<Sim>();
        sim->desc = f;
        Make(*sim);
    }
}

void FluidScene::Make(Sim& sim)
{
    FluidCells(sim.desc, sim.cells[0], sim.cells[1], sim.cells[2], sim.cellSize);
    const u32 nx = sim.cells[0];
    const u32 ny = sim.cells[1];
    const u32 nz = sim.cells[2];
    auto make = [&](rhi::Format format, const char* name)
    {
        rhi::TextureHandle t =
            mDevice.CreateTexture({.dimension = rhi::TextureDimension::Tex3D,
                                   .format = format,
                                   .width = nx,
                                   .height = ny,
                                   .depthOrArraySize = nz,
                                   .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                   .debugName = std::format("Fluid.{}", name)});
        AIR_CHECK(t.IsValid(), "out of memory for a fluid's {} ({} x {} x {} cells)", name, nx, ny, nz);
        return t;
    };
    for (u32 i = 0; i < 2; ++i)
    {
        sim.velocity[i] = make(rhi::Format::RGBA16_FLOAT, i == 0 ? "Velocity0" : "Velocity1");
        sim.scalars[i] = make(rhi::Format::RG16_FLOAT, i == 0 ? "Scalars0" : "Scalars1");
        sim.pressure[i] = make(rhi::Format::R32_FLOAT, i == 0 ? "Pressure0" : "Pressure1");
    }
    sim.divergence = make(rhi::Format::R32_FLOAT, "Divergence");
    sim.curl = make(rhi::Format::RGBA16_FLOAT, "Curl");
    sim.density = make(rhi::Format::R16_FLOAT, "Density");
    // Every texture in the state the frames import it in (FluidInit writes them in the first frame).
    std::vector<rhi::Barrier> barriers;
    for (rhi::TextureHandle t : {sim.velocity[0], sim.velocity[1], sim.scalars[0], sim.scalars[1], sim.pressure[0],
                                 sim.pressure[1], sim.divergence, sim.curl, sim.density})
    {
        barriers.push_back(rhi::Barrier::Tex(t, Access::None, Access::SRVCompute));
    }
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    // The ground under the box, per column, from the terrain's heights at the cells' centres.
    sim.floor.assign(size_t(nx) * nz, 0.0f);
    if (mTerrain)
    {
        const float x0 = sim.desc.position.x - 0.5f * float(nx) * sim.cellSize;
        const float z0 = sim.desc.position.z - 0.5f * float(nz) * sim.cellSize;
        for (u32 z = 0; z < nz; ++z)
        {
            for (u32 x = 0; x < nx; ++x)
            {
                const float ground =
                    mTerrain->HeightAt(x0 + (float(x) + 0.5f) * sim.cellSize, z0 + (float(z) + 0.5f) * sim.cellSize);
                sim.floor[size_t(z) * nx + x] = std::max((ground - sim.desc.position.y) / sim.cellSize, 0.0f);
            }
        }
    }
    sim.current = 0;
    sim.started = false;
}

void FluidScene::Release(Sim& sim)
{
    for (u32 i = 0; i < 2; ++i)
    {
        mDevice.DestroyTexture(sim.velocity[i]);
        mDevice.DestroyTexture(sim.scalars[i]);
        mDevice.DestroyTexture(sim.pressure[i]);
    }
    mDevice.DestroyTexture(sim.divergence);
    mDevice.DestroyTexture(sim.curl);
    mDevice.DestroyTexture(sim.density);
}

FluidScene::Grid FluidScene::GetGrid(size_t i) const
{
    if (i >= mSims.size() || !mSims[i])
    {
        return {};
    }
    const Sim& s = *mSims[i];
    return {.density = s.density, .cellsX = s.cells[0], .cellsY = s.cells[1], .cellsZ = s.cells[2]};
}

void FluidScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    if (mNext)
    {
        mNext->AddFramePasses(context, shaderRoot); // the dynamics' colliders of this frame
    }
    AIR_PROFILE_SCOPE("Fluid.AddFramePasses");
    if (!mPipelineLoaded)
    {
        mPipeline.Load(mDevice, shaderRoot / "renderer", "FluidStep.cs", "Fluid.Step", sizeof(gpu::FluidConstants));
        mPipelineLoaded = true;
        if (!mPipeline.IsAvailable())
        {
            AIR_LOG(Warning, "Fluid",
                    "FluidStep's shader is missing in {} (build the renderer's shaders): no fluid moves",
                    (shaderRoot / "renderer").string());
        }
    }
    mStats = {};
    mStats.iterations = kIterations;
    mStats.simulated = mPipeline.IsAvailable();
    if (!mPipeline.IsAvailable())
    {
        return;
    }
    rdg::RenderGraph& graph = context.graph;
    const rhi::PipelineHandle pipeline = mPipeline.Get(mDevice);
    const std::optional<rdg::BufferRef> colliders = context.blackboard.FindBuffer(slots::kDynamicsColliders);
    const float headingRadians = mWind.heading * std::numbers::pi_v<float> / 180.0f;
    const float3 wind{mWind.speed * std::cos(headingRadians), 0.0f, mWind.speed * std::sin(headingRadians)};
    const u32 steps = mTimeStep > 0.0f ? std::min(kMaxSteps, u32(std::ceil(mTimeStep / kMaxStep - 1e-4f))) : 0u;
    const float dt = steps > 0 ? mTimeStep / float(steps) : 0.0f;

    for (std::unique_ptr<Sim>& simPtr : mSims)
    {
        if (!simPtr)
        {
            continue;
        }
        Sim& sim = *simPtr;
        const Fluid& d = sim.desc;
        ++mStats.fluids;
        mStats.cells += sim.cells[0] * sim.cells[1] * sim.cells[2];
        const u32 simSteps = sim.started ? steps : 1u; // a fluid made this frame starts
        if (simSteps == 0)
        {
            continue;
        }
        gpu::FluidFrame f{};
        f.cellsX = sim.cells[0];
        f.cellsY = sim.cells[1];
        f.cellsZ = sim.cells[2];
        f.cellSize = sim.cellSize;
        const float3 corner{d.position.x - 0.5f * float(sim.cells[0]) * sim.cellSize, d.position.y,
                            d.position.z - 0.5f * float(sim.cells[2]) * sim.cellSize};
        f.corner = (WorldPosition{} + corner - mOrigin).ToFloat();
        f.dt = dt;
        f.wind = wind;
        f.windDrag = d.windDrag;
        f.buoyancy = d.buoyancy;
        f.weight = d.weight;
        f.vorticity = d.vorticity;
        f.dissipation = d.dissipation;
        f.cooling = d.cooling;
        f.colliderCount = d.bodies && colliders ? gpu::kMaxColliders : 0u;
        f.initialDensity = d.initialDensity;
        f.sourceCount = u32(std::min<size_t>(d.sources.size(), gpu::kMaxFluidSources));
        for (u32 i = 0; i < f.sourceCount; ++i)
        {
            const FluidSource& s = d.sources[i];
            f.sources[i] = {.position = (s.position - corner) / sim.cellSize,
                            .radius = s.radius / sim.cellSize,
                            .velocity = s.velocity,
                            .rate = s.rate,
                            .temperature = s.temperature};
        }
        const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(f), 16);
        std::memcpy(data.cpu, &f, sizeof(f));

        const auto import = [&](rhi::TextureHandle t)
        { return graph.ImportTexture(t, Access::SRVCompute, Access::SRVCompute); };
        rdg::TextureRef velocity[2] = {import(sim.velocity[0]), import(sim.velocity[1])};
        rdg::TextureRef scalars[2] = {import(sim.scalars[0]), import(sim.scalars[1])};
        rdg::TextureRef pressure[2] = {import(sim.pressure[0]), import(sim.pressure[1])};
        const rdg::TextureRef divergence = import(sim.divergence);
        const rdg::TextureRef curl = import(sim.curl);
        const rdg::TextureRef density = import(sim.density);
        const rdg::TextureRef floor = graph.UploadTexture({.format = rhi::Format::R32_FLOAT,
                                                           .width = sim.cells[0],
                                                           .height = sim.cells[2],
                                                           .usage = rhi::TextureUsage::ShaderResource,
                                                           .debugName = "Fluid.Floor"},
                                                          sim.floor.data());
        const u32 groups[3] = {(sim.cells[0] + gpu::kFluidGroup - 1) / gpu::kFluidGroup,
                               (sim.cells[1] + gpu::kFluidGroup - 1) / gpu::kFluidGroup,
                               (sim.cells[2] + gpu::kFluidGroup - 1) / gpu::kFluidGroup};
        // One pass: `reads` and `writes` by role, the constants' indices from them.
        struct Bind
        {
            rdg::TextureRef velocityIn, velocityOut, scalarIn, scalarOut, pressureIn, pressureOut;
            bool divergenceOut = false, divergenceIn = false, curlOut = false, curlIn = false, densityOut = false;
        };
        const auto pass = [&](const char* name, u32 mode, const Bind& bind)
        {
            const bool withColliders = mode == gpu::kFluidAdvect && f.colliderCount > 0;
            graph.AddPass(
                name, rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
                [&](rdg::PassBuilder& b)
                {
                    b.Read(floor, Access::SRVCompute);
                    for (rdg::TextureRef t : {bind.velocityIn, bind.scalarIn, bind.pressureIn})
                    {
                        if (t.IsValid())
                        {
                            b.Read(t, Access::SRVCompute);
                        }
                    }
                    for (rdg::TextureRef t : {bind.velocityOut, bind.scalarOut, bind.pressureOut})
                    {
                        if (t.IsValid())
                        {
                            b.Write(t, Access::UAVCompute);
                        }
                    }
                    if (bind.divergenceOut)
                    {
                        b.Write(divergence, Access::UAVCompute);
                    }
                    if (bind.divergenceIn)
                    {
                        b.Read(divergence, Access::SRVCompute);
                    }
                    if (bind.curlOut)
                    {
                        b.Write(curl, Access::UAVCompute);
                    }
                    if (bind.curlIn)
                    {
                        b.Read(curl, Access::SRVCompute);
                    }
                    if (bind.densityOut)
                    {
                        b.Write(density, Access::UAVCompute);
                    }
                    if (withColliders)
                    {
                        b.Read(*colliders, Access::SRVCompute);
                    }
                },
                [=](rdg::PassContext& ctx)
                {
                    const auto srv = [&](rdg::TextureRef t) { return t.IsValid() ? ctx.SRV(t) : gpu::kInvalidIndex; };
                    const auto uav = [&](rdg::TextureRef t) { return t.IsValid() ? ctx.UAV(t) : gpu::kInvalidIndex; };
                    gpu::FluidConstants c{};
                    c.frameData = data.srv;
                    c.frameOffset = u32(data.offset);
                    c.mode = mode;
                    c.colliders = withColliders ? ctx.SRV(*colliders) : gpu::kInvalidIndex;
                    c.velocityIn = srv(bind.velocityIn);
                    c.velocityOut = uav(bind.velocityOut);
                    c.scalarIn = srv(bind.scalarIn);
                    c.scalarOut = uav(bind.scalarOut);
                    c.pressureIn = srv(bind.pressureIn);
                    c.pressureOut = uav(bind.pressureOut);
                    c.divergence = bind.divergenceOut  ? ctx.UAV(divergence)
                                   : bind.divergenceIn ? ctx.SRV(divergence)
                                                       : gpu::kInvalidIndex;
                    c.curl = bind.curlOut ? ctx.UAV(curl) : bind.curlIn ? ctx.SRV(curl) : gpu::kInvalidIndex;
                    c.floor = ctx.SRV(floor);
                    c.densityOut = bind.densityOut ? ctx.UAV(density) : gpu::kInvalidIndex;
                    ctx.cmd.SetPipeline(pipeline);
                    ctx.cmd.PushConstants(&c, sizeof(c));
                    ctx.cmd.Dispatch(groups[0], groups[1], groups[2]);
                });
        };

        if (!sim.started)
        {
            u32 c = 0;
            pass("Fluid.Init", gpu::kFluidInit,
                 {.velocityOut = velocity[c], .scalarOut = scalars[c], .pressureOut = pressure[0], .densityOut = true});
            sim.started = true;
            sim.current = c;
            ++*mVersion;
            continue;
        }
        for (u32 step = 0; step < simSteps; ++step)
        {
            const u32 c = sim.current;
            const u32 n = 1 - c;
            pass("Fluid.Advect", gpu::kFluidAdvect,
                 {.velocityIn = velocity[c],
                  .velocityOut = velocity[n],
                  .scalarIn = scalars[c],
                  .scalarOut = scalars[n]});
            pass("Fluid.Curl", gpu::kFluidCurl, {.velocityIn = velocity[n], .curlOut = true});
            pass("Fluid.Confine", gpu::kFluidConfine,
                 {.velocityIn = velocity[n], .velocityOut = velocity[c], .curlIn = true});
            pass("Fluid.Divergence", gpu::kFluidDivergence, {.velocityIn = velocity[c], .divergenceOut = true});
            for (u32 i = 0; i < kIterations; ++i) // an even number: the pressure ends in pressure[0]
            {
                pass("Fluid.Pressure", gpu::kFluidJacobi,
                     {.pressureIn = pressure[i & 1], .pressureOut = pressure[1 - (i & 1)], .divergenceIn = true});
            }
            pass("Fluid.Project", gpu::kFluidProject,
                 {.velocityIn = velocity[c], .velocityOut = velocity[n], .pressureIn = pressure[0]});
            sim.current = n;
        }
        pass("Fluid.Output", gpu::kFluidOutput, {.scalarIn = scalars[sim.current], .densityOut = true});
        mStats.steps = std::max(mStats.steps, simSteps);
        ++*mVersion;
    }
}

} // namespace air::renderer
