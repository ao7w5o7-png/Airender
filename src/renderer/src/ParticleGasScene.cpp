#include "ParticleGasScene.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/Transfer.h"
#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/SceneShared.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>

namespace air::renderer
{

using rhi::Access;

namespace
{

constexpr float kMaxStep = 1.0f / 30.0f; // seconds a step advances at most (longer frames take several,
constexpr u32 kMaxSteps = 4;             // up to so many: beyond that they are longer, a warm-up's for one)
constexpr float kSeen = 1.0f / 255.0f;   // optical depth through a gas: with less in it there is nothing to see,
constexpr float kStill = 0.05f;          // m/s: and what it carries does not tell its flow from the wind

bool SameBox(const ParticleGas& a, const ParticleGas& b)
{
    return a.position == b.position && a.size == b.size && a.resolution == b.resolution;
}

u32 CellCount(const u32 (&cells)[3])
{
    return cells[0] * cells[1] * cells[2];
}

// How finely the densities are summed up (gpu::GasFrame::countUnits): full cells everywhere fill 31 bits.
float CountUnits(u32 cells)
{
    return std::min(2147483648.0f / float(cells), 65536.0f);
}

} // namespace

ParticleGasScene::ParticleGasScene(rhi::Device& device, std::shared_ptr<const Terrain> terrain, u64* version)
    : mDevice(device), mTerrain(std::move(terrain)), mVersion(version)
{
}

ParticleGasScene::~ParticleGasScene()
{
    for (std::unique_ptr<Sim>& sim : mSims)
    {
        if (sim)
        {
            Release(*sim);
        }
    }
    mAdvectPipeline.Destroy(mDevice);
    mStepPipeline.Destroy(mDevice);
    mFeedPipeline.Destroy(mDevice);
}

void ParticleGasScene::SetGases(const std::vector<ParticleGas>& gases)
{
    for (size_t i = gases.size(); i < mSims.size(); ++i)
    {
        if (mSims[i])
        {
            Release(*mSims[i]);
        }
    }
    mSims.resize(gases.size());
    for (size_t i = 0; i < gases.size(); ++i)
    {
        const ParticleGas& gas = gases[i];
        std::unique_ptr<Sim>& sim = mSims[i];
        if (!gas.enabled)
        {
            if (sim)
            {
                Release(*sim);
                sim.reset();
            }
            continue;
        }
        if (sim && SameBox(sim->desc, gas))
        {
            sim->desc = gas; // its parameters, from the next step
            continue;
        }
        if (sim)
        {
            Release(*sim);
        }
        sim = std::make_unique<Sim>();
        sim->desc = gas;
        Make(*sim);
    }
}

void ParticleGasScene::Make(Sim& sim)
{
    ParticleGasCells(sim.desc, sim.cells[0], sim.cells[1], sim.cells[2], sim.cellSize);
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
                                   .debugName = std::format("Gas.{}", name)});
        AIR_CHECK(t.IsValid(), "out of memory for a gas's {} ({} x {} x {} cells)", name, nx, ny, nz);
        return t;
    };
    for (u32 i = 0; i < 2; ++i)
    {
        sim.velocity[i] = make(rhi::Format::RGBA16_FLOAT, i == 0 ? "Velocity0" : "Velocity1");
        sim.scalars[i] = make(rhi::Format::RG16_FLOAT, i == 0 ? "Scalars0" : "Scalars1");
    }
    sim.pressure = make(rhi::Format::R32_FLOAT, "Pressure");
    sim.density = make(rhi::Format::R16_FLOAT, "Density");
    // Every texture in the state the frames import it in (kGasInit writes them in the first frame).
    std::vector<rhi::Barrier> barriers;
    for (rhi::TextureHandle t :
         {sim.velocity[0], sim.velocity[1], sim.scalars[0], sim.scalars[1], sim.pressure, sim.density})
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
    std::vector<float> ground(size_t(nx) * nz, 0.0f);
    if (mTerrain)
    {
        const float x0 = sim.desc.position.x - 0.5f * float(nx) * sim.cellSize;
        const float z0 = sim.desc.position.z - 0.5f * float(nz) * sim.cellSize;
        for (u32 z = 0; z < nz; ++z)
        {
            for (u32 x = 0; x < nx; ++x)
            {
                const float height =
                    mTerrain->HeightAt(x0 + (float(x) + 0.5f) * sim.cellSize, z0 + (float(z) + 0.5f) * sim.cellSize);
                ground[size_t(z) * nx + x] = std::max((height - sim.desc.position.y) / sim.cellSize, 0.0f);
            }
        }
    }
    const std::span<const u8> texels(reinterpret_cast<const u8*>(ground.data()), ground.size() * sizeof(float));
    sim.ground = CreateTextureWithSubresources(
        mDevice, {.format = rhi::Format::R32_FLOAT, .width = nx, .height = nz, .debugName = "Gas.Ground"},
        {&texels, 1});
    AIR_CHECK(sim.ground.IsValid(), "out of memory for the ground under a gas");
}

void ParticleGasScene::Release(Sim& sim)
{
    for (u32 i = 0; i < 2; ++i)
    {
        mDevice.DestroyTexture(sim.velocity[i]);
        mDevice.DestroyTexture(sim.scalars[i]);
    }
    mDevice.DestroyTexture(sim.pressure);
    mDevice.DestroyTexture(sim.density);
    mDevice.DestroyTexture(sim.ground);
}

bool ParticleGasScene::Any() const
{
    return std::any_of(mSims.begin(), mSims.end(), [](const std::unique_ptr<Sim>& sim) { return sim != nullptr; });
}

bool ParticleGasScene::Starts() const
{
    return std::any_of(mSims.begin(), mSims.end(),
                       [](const std::unique_ptr<Sim>& sim) { return sim && !sim->started; });
}

bool ParticleGasScene::Filled(const Sim& sim) const
{
    return sim.started ? sim.filledAt > 0 && !sim.asleep : sim.desc.initialDensity > 0.0f && mBegins;
}

rhi::TextureHandle ParticleGasScene::GetDensity(size_t i) const
{
    return i < mSims.size() && mSims[i] && Filled(*mSims[i]) ? mSims[i]->density : rhi::TextureHandle{};
}

u32 ParticleGasScene::Filled() const
{
    u32 filled = 0;
    for (size_t i = 0; i < mSims.size(); ++i)
    {
        filled |= mSims[i] && Filled(*mSims[i]) ? 1u << i : 0u;
    }
    return filled;
}

bool ParticleGasScene::Shades() const
{
    return std::any_of(mSims.begin(), mSims.end(), [this](const std::unique_ptr<Sim>& sim)
                       { return sim && sim->started && Filled(*sim) && sim->desc.density > 0.0f; });
}

float3 ParticleGasScene::Corner(const Sim& sim) const
{
    const ParticleGas& d = sim.desc;
    const float3 corner{d.position.x - 0.5f * float(sim.cells[0]) * sim.cellSize, d.position.y,
                        d.position.z - 0.5f * float(sim.cells[2]) * sim.cellSize};
    return (WorldPosition{} + corner - mOrigin).ToFloat();
}

void ParticleGasScene::AskForPipelines(const std::filesystem::path& shaderRoot)
{
    if (!mPipelinesLoaded && Any())
    {
        mPipelinesLoaded = true;
        const std::filesystem::path directory = shaderRoot / "renderer";
        mAdvectPipeline.Load(mDevice, directory, "ParticleGasAdvect.cs", "Gas.Advect", sizeof(gpu::GasConstants));
        mStepPipeline.Load(mDevice, directory, "ParticleGasStep.cs", "Gas.Step", sizeof(gpu::GasConstants));
        mFeedPipeline.Load(mDevice, directory, "ParticleGasFeed.cs", "Gas.Feed", sizeof(gpu::GasFeedConstants));
        for (LazyComputePipeline* pipeline : {&mAdvectPipeline, &mStepPipeline, &mFeedPipeline})
        {
            pipeline->Get(mDevice);
        }
    }
}

void ParticleGasScene::WaitForPipelines(bool steps)
{
    if (mPipelinesLoaded && !mPipelinesKnown)
    {
        mPipelinesKnown = true;
        mTaken = CreatePipelines(mDevice, mAdvectPipeline, mStepPipeline, mFeedPipeline);
        if (!mTaken)
        {
            AIR_LOG(Warning, "Particles",
                    "the gas volumes' shaders are missing (build the renderer's shaders) or refused by the driver: "
                    "no gas moves");
        }
    }
    mBegins = steps && mTaken;
}

void ParticleGasScene::Begin(u64 frame, const WorldPosition& origin)
{
    mFrame = frame;
    mOrigin = origin;
    for (std::unique_ptr<Sim>& sim : mSims)
    {
        if (sim)
        {
            // (A frame that does not step them plans nothing: what the last one did holds textures of its graph.)
            sim->steps = 0;
            sim->init = sim->runs = false;
            sim->fedOffset = gpu::kParticleNone;
        }
    }
}

void ParticleGasScene::TakeCounts(u64 frame, std::span<const u32> counts)
{
    for (size_t i = 0; i < mSims.size() && (i + 1) * gpu::kGasCounts <= counts.size(); ++i)
    {
        Sim* sim = mSims[i].get();
        if (!sim || frame <= sim->countedAt)
        {
            continue;
        }
        const std::span<const u32> c = counts.subspan(i * gpu::kGasCounts, gpu::kGasCounts);
        const float units = CountUnits(CellCount(sim->cells));
        sim->countedAt = frame;
        sim->smoke = float(c[0]) / units;
        sim->heat = float(i32(c[1])) * gpu::kGasHeatUnits / units;
        sim->densest = std::bit_cast<float>(c[2]);
        sim->fastest = std::bit_cast<float>(c[3]);
    }
}

bool ParticleGasScene::Wakes(const Sim& sim, bool carried) const
{
    // Until the counts of a frame after the last that filled it are back, it holds what it was given.
    const bool counted = sim.countedAt > sim.filledAt;
    const float longest = sim.cellSize * float(std::max({sim.cells[0], sim.cells[1], sim.cells[2]}));
    if (counted ? sim.densest * sim.desc.density * longest > kSeen : sim.filledAt > 0)
    {
        return true;
    }
    return carried && (sim.fastest > kStill || (sim.desc.bodies && mStep.colliderCount > 0));
}

void ParticleGasScene::Import(rdg::RenderGraph& graph, Sim& sim) const
{
    if (sim.importedAt == mFrame)
    {
        return;
    }
    sim.importedAt = mFrame;
    const auto import = [&](rhi::TextureHandle t)
    { return graph.ImportTexture(t, Access::SRVCompute, Access::SRVCompute); };
    for (u32 i = 0; i < 2; ++i)
    {
        sim.velocityRefs[i] = import(sim.velocity[i]);
        sim.scalarRefs[i] = import(sim.scalars[i]);
    }
    sim.pressureRef = import(sim.pressure);
    sim.densityRef = import(sim.density);
}

void ParticleGasScene::Describe(std::vector<gpu::ParticleGasData>& table) const
{
    table.assign(mSims.size(), {});
    for (size_t i = 0; i < mSims.size(); ++i)
    {
        gpu::ParticleGasData& d = table[i];
        d.velocity = d.fed = d.density = gpu::kParticleNone;
        if (!mSims[i])
        {
            continue;
        }
        const Sim& sim = *mSims[i];
        const ParticleGas& gas = sim.desc;
        d.corner = Corner(sim);
        d.cell = sim.cellSize;
        d.cellsX = sim.cells[0];
        d.cellsY = sim.cells[1];
        d.cellsZ = sim.cells[2];
        d.ground = mDevice.GetBindlessSRV(sim.ground);
        d.perExtinction = gas.density > 0.0f ? 1.0f / gas.density : 0.0f;
        d.density = sim.started && Filled(sim) ? mDevice.GetBindlessSRV(sim.density) : gpu::kParticleNone;
        // (What it scatters on ahead still arrives.)
        d.shade = gas.density * std::max(1.0f - gas.albedo * std::max(gas.anisotropy, 0.0f), 0.0f);
    }
}

void ParticleGasScene::Plan(rdg::RenderGraph& graph, const Step& step, std::vector<gpu::ParticleGasData>& table)
{
    mStep = step;
    mSubsteps = step.seconds > 0.0f ? std::clamp(u32(std::ceil(step.seconds / kMaxStep - 1e-3f)), 1u, kMaxSteps) : 0u;
    mFedBytes = 0;
    Describe(table);
    if (!mAdvectPipeline.IsAvailable() || !mStepPipeline.IsAvailable() || !mFeedPipeline.IsAvailable())
    {
        return;
    }
    for (u32 i = 0; i < u32(mSims.size()); ++i)
    {
        if (!mSims[i])
        {
            continue;
        }
        Sim& sim = *mSims[i];
        const bool fed = mSubsteps > 0 && (step.fed >> i & 1u) != 0;
        sim.init = sim.runs = false;
        sim.fedOffset = gpu::kParticleNone;
        if (step.last || fed || sim.steps > 0)
        {
            if (fed || (!sim.started && sim.desc.initialDensity > 0.0f))
            {
                sim.filledAt = mFrame;
            }
            sim.runs = mSubsteps > 0 && Wakes(sim, (step.carried >> i & 1u) != 0);
            // One that has nothing left in it is emptied before it falls asleep.
            const bool empties = mSubsteps > 0 && !sim.runs && !sim.asleep;
            sim.init = !sim.started || empties;
            sim.asleep = mSubsteps > 0 ? !sim.runs : sim.asleep;
        }
        if (fed)
        {
            sim.fedOffset = mFedBytes;
            mFedBytes += CellCount(sim.cells) * gpu::kGasFed * u32(sizeof(i32));
        }
        if (sim.init || sim.runs)
        {
            Import(graph, sim);
        }
        gpu::ParticleGasData& d = table[i];
        d.velocity =
            sim.runs && !sim.init ? mDevice.GetBindlessSRV(sim.velocity[sim.velocityIndex]) : gpu::kParticleNone;
        d.fed = sim.fedOffset;
        const bool filled = sim.filledAt > 0 && !sim.asleep; // (once it took the step)
        d.density = filled ? mDevice.GetBindlessSRV(sim.density) : gpu::kParticleNone;
    }
}

void ParticleGasScene::ReadFlows(rdg::PassBuilder& builder) const
{
    for (const std::unique_ptr<Sim>& sim : mSims)
    {
        if (sim && sim->runs && !sim->init)
        {
            builder.Read(sim->velocityRefs[sim->velocityIndex], Access::SRVCompute);
        }
    }
}

void ParticleGasScene::WriteFrame(rdg::RenderGraph& graph, const Particles& particles, Sim& sim, u32 index) const
{
    const ParticleGas& d = sim.desc;
    const float heading = mWind.heading * std::numbers::pi_v<float> / 180.0f;
    const float3 wind{mWind.speed * std::cos(heading), 0.0f, mWind.speed * std::sin(heading)};
    gpu::GasFrame f{};
    f.cellsX = sim.cells[0];
    f.cellsY = sim.cells[1];
    f.cellsZ = sim.cells[2];
    f.cellSize = sim.cellSize;
    f.corner = Corner(sim);
    f.dt = mSubsteps > 0 ? mStep.seconds / float(mSubsteps) : 0.0f;
    f.wind = wind;
    f.windDrag = d.windDrag;
    f.buoyancy = d.buoyancy;
    f.weight = d.weight;
    f.vorticity = d.vorticity;
    f.dissipation = d.dissipation;
    f.cooling = d.cooling;
    f.colliderCount = d.bodies && mStep.colliders ? mStep.colliderCount : 0u;
    f.initialDensity = sim.started ? 0.0f : d.initialDensity;
    // What starts at once starts still; what waits for its first smoke waits in the open air.
    f.initialWind = sim.runs || d.windDrag <= 0.0f ? 0.0f : 1.0f;
    f.fedShare = mSubsteps > 0 ? 1.0f / float(mSubsteps) : 0.0f;
    f.fedOffset = sim.fedOffset;
    f.countOffset = particles.countOffset + index * gpu::kGasCounts * u32(sizeof(u32));
    f.countUnits = CountUnits(CellCount(sim.cells));
    f.seed = ++sim.seed;
    sim.frame = graph.AllocateUpload(sizeof(f), 16);
    std::memcpy(sim.frame.cpu, &f, sizeof(f));
}

void ParticleGasScene::AddFeeding(rdg::RenderGraph& graph, const Particles& particles)
{
    mFed = graph.CreateBuffer({.size = mFedBytes,
                               .usage = rhi::BufferUsage::UnorderedAccess | rhi::BufferUsage::ShaderResource,
                               .debugName = "Gas.Fed"}); // raw
    struct Cleared
    {
        rdg::UploadAllocator::Allocation frame;
        u32 groups[3] = {0, 0, 0};
    };
    std::array<Cleared, gpu::kMaxParticleGases> cleared; // (the sims move on before the pass records: a copy)
    u32 count = 0;
    for (const std::unique_ptr<Sim>& sim : mSims)
    {
        if (sim && sim->fedOffset != gpu::kParticleNone)
        {
            Cleared& c = cleared[count++];
            c.frame = sim->frame;
            for (u32 k = 0; k < 3; ++k)
            {
                c.groups[k] = (sim->cells[k] + gpu::kGasGroup - 1) / gpu::kGasGroup;
            }
        }
    }
    graph.AddPass(
        "Gas.Clear", rdg::PassFlags::Compute, [&](rdg::PassBuilder& b) { b.Write(mFed, Access::UAVCompute); },
        [cleared, count, fed = mFed, pipeline = mStepPipeline.Get(mDevice)](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(pipeline);
            for (u32 i = 0; i < count; ++i)
            {
                gpu::GasConstants c{};
                c.frameData = cleared[i].frame.srv;
                c.frameOffset = u32(cleared[i].frame.offset);
                c.mode = gpu::kGasClear;
                c.fed = ctx.UAV(fed);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(cleared[i].groups[0], cleared[i].groups[1], cleared[i].groups[2]);
            }
        });
    const gpu::GasFeedConstants constants{.frameData = particles.constants.frameData,
                                          .frameOffset = particles.constants.frameOffset,
                                          .first = particles.smoking.first,
                                          .count = particles.smoking.count,
                                          .groups = particles.smoking.groups,
                                          .states = particles.statesSrv,
                                          .fed = gpu::kInvalidIndex,
                                          .pad0 = 0};
    graph.AddPass(
        "Gas.Feed", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(particles.states, Access::SRVCompute);
            b.Read(particles.curves, Access::SRVCompute);
            b.Write(mFed, Access::UAVCompute);
        },
        [constants, fed = mFed, pipeline = mFeedPipeline.Get(mDevice)](rdg::PassContext& ctx)
        {
            gpu::GasFeedConstants c = constants;
            c.fed = ctx.UAV(fed);
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(std::min(c.groups, gpu::kParticleGroupsWide),
                             (c.groups + gpu::kParticleGroupsWide - 1) / gpu::kParticleGroupsWide,
                             gpu::kParticleGroup); // a group per slot
        });
}

void ParticleGasScene::AddPasses(rdg::RenderGraph& graph, const Particles& particles)
{
    bool any = false;
    for (u32 i = 0; i < u32(mSims.size()); ++i)
    {
        if (mSims[i] && (mSims[i]->init || mSims[i]->runs))
        {
            WriteFrame(graph, particles, *mSims[i], i);
            any = true;
        }
    }
    mFed = {};
    if (mFedBytes > 0)
    {
        AddFeeding(graph, particles);
    }
    for (std::unique_ptr<Sim>& sim : mSims)
    {
        if (sim && (sim->init || sim->runs))
        {
            AddSteps(graph, particles, *sim);
        }
    }
    // The fog's table names the densities through bindless indices: their transitions come before those untracked
    // reads, also in the frame that starts a paused gas.
    const auto written = [&](const std::unique_ptr<Sim>& sim) { return sim && sim->writtenAt == mFrame; };
    if (mStep.last && std::any_of(mSims.begin(), mSims.end(), written))
    {
        graph.AddPass(
            "Gas.Ready", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                for (const std::unique_ptr<Sim>& sim : mSims)
                {
                    if (written(sim))
                    {
                        b.Read(sim->densityRef, Access::SRVCompute);
                    }
                }
            },
            [](rdg::PassContext&) {});
    }
    *mVersion += any ? 1u : 0u;
}

void ParticleGasScene::AddSteps(rdg::RenderGraph& graph, const Particles& particles, Sim& sim)
{
    const rdg::UploadAllocator::Allocation data = sim.frame;
    const rdg::TextureRef* velocity = sim.velocityRefs;
    const rdg::TextureRef* scalars = sim.scalarRefs;
    const rdg::TextureRef pressure = sim.pressureRef;
    const rdg::TextureRef density = sim.densityRef;
    const rhi::BindlessIndex ground = mDevice.GetBindlessSRV(sim.ground); // never written after it was made
    const std::optional<rdg::BufferRef> colliders =
        sim.desc.bodies && mStep.colliderCount > 0 ? mStep.colliders : std::nullopt;
    const rdg::BufferRef fed = sim.fedOffset != gpu::kParticleNone ? mFed : rdg::BufferRef{};
    // The two scratch fields have disjoint lifetimes even across substeps.
    const auto scratch = [&](rhi::Format format, const char* name)
    {
        return graph.CreateTexture({.dimension = rhi::TextureDimension::Tex3D,
                                    .format = format,
                                    .width = sim.cells[0],
                                    .height = sim.cells[1],
                                    .depthOrArraySize = sim.cells[2],
                                    .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                    .debugName = name});
    };
    rdg::TextureRef divergence;
    rdg::TextureRef curl;
    const u32 groups[3] = {(sim.cells[0] + gpu::kGasGroup - 1) / gpu::kGasGroup,
                           (sim.cells[1] + gpu::kGasGroup - 1) / gpu::kGasGroup,
                           (sim.cells[2] + gpu::kGasGroup - 1) / gpu::kGasGroup};
    // One pass: `reads` and `writes` by role, the constants' indices from them.
    struct Bind
    {
        rdg::TextureRef velocityIn, velocityOut, scalarIn, scalarOut;
        bool divergenceOut = false, divergenceIn = false, curlOut = false, curlIn = false, densityOut = false;
        bool counts = false;
        u32 colour = 0;
        float secondsAgo = 0;
    };
    const auto pass = [&](const char* name, u32 mode, const Bind& bind)
    {
        const bool advects = mode == gpu::kGasAdvect;
        const rhi::PipelineHandle pipeline = (advects ? mAdvectPipeline : mStepPipeline).Get(mDevice);
        const rdg::BufferRef counts = bind.counts ? particles.counters : rdg::BufferRef{};
        graph.AddPass(
            name, rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                if (mode == gpu::kGasPressure || mode == gpu::kGasInit)
                {
                    b.Write(pressure, Access::UAVCompute);
                }
                if (mode == gpu::kGasProject)
                {
                    b.Read(pressure, Access::SRVCompute);
                }
                for (rdg::TextureRef t : {bind.velocityIn, bind.scalarIn})
                {
                    if (t.IsValid())
                    {
                        b.Read(t, Access::SRVCompute);
                    }
                }
                for (rdg::TextureRef t : {bind.velocityOut, bind.scalarOut})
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
                if (advects && colliders)
                {
                    b.Read(*colliders, Access::SRVCompute);
                }
                if (advects && fed.IsValid())
                {
                    b.Read(fed, Access::SRVCompute);
                }
                if (counts.IsValid())
                {
                    b.Write(counts, Access::UAVCompute);
                }
            },
            [=](rdg::PassContext& ctx)
            {
                const auto srv = [&](auto t) { return t.IsValid() ? ctx.SRV(t) : gpu::kInvalidIndex; };
                const auto uav = [&](auto t) { return t.IsValid() ? ctx.UAV(t) : gpu::kInvalidIndex; };
                gpu::GasConstants c{};
                c.frameData = data.srv;
                c.frameOffset = u32(data.offset);
                c.mode = mode;
                c.colliders = advects && colliders ? ctx.SRV(*colliders) : gpu::kInvalidIndex;
                c.velocityIn = srv(bind.velocityIn);
                c.velocityOut = uav(bind.velocityOut);
                c.scalarIn = srv(bind.scalarIn);
                c.scalarOut = uav(bind.scalarOut);
                if (mode == gpu::kGasPressure || mode == gpu::kGasInit)
                {
                    c.pressure = ctx.UAV(pressure);
                }
                if (mode == gpu::kGasProject)
                {
                    c.pressure = ctx.SRV(pressure);
                }
                c.colour = bind.colour;
                c.secondsAgo = bind.secondsAgo;
                c.divergence = bind.divergenceOut  ? ctx.UAV(divergence)
                               : bind.divergenceIn ? ctx.SRV(divergence)
                                                   : gpu::kInvalidIndex;
                c.curl = bind.curlOut ? ctx.UAV(curl) : bind.curlIn ? ctx.SRV(curl) : gpu::kInvalidIndex;
                c.ground = ground;
                c.densityOut = bind.densityOut ? ctx.UAV(density) : gpu::kInvalidIndex;
                c.fed = advects ? srv(fed) : gpu::kInvalidIndex;
                c.counts = uav(counts);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(mode == gpu::kGasPressure ? (groups[0] + 1) / 2 : groups[0], groups[1], groups[2]);
            });
    };

    sim.writtenAt = mFrame;
    if (sim.init)
    {
        sim.velocityIndex = sim.scalarIndex = 0;
        pass("Gas.Init", gpu::kGasInit, {.velocityOut = velocity[0], .scalarOut = scalars[0], .densityOut = true});
        sim.started = true;
        // Empty, unless it began with a layer (filledAt); counts of earlier frames are none of its own.
        sim.countedAt = sim.runs ? mFrame - 1 : mFrame;
        sim.smoke = sim.heat = sim.densest = sim.fastest = 0.0f;
    }
    const float dt = mSubsteps > 0 ? mStep.seconds / float(mSubsteps) : 0.0f;
    for (u32 step = 0; sim.runs && step < mSubsteps; ++step)
    {
        const u32 v = sim.velocityIndex;
        const u32 s = sim.scalarIndex;
        const bool ends = step + 1 == mSubsteps;
        pass("Gas.Advect", gpu::kGasAdvect,
             {.velocityIn = velocity[v],
              .velocityOut = velocity[1 - v],
              .scalarIn = scalars[s],
              .scalarOut = scalars[1 - s],
              .densityOut = ends,
              .counts = ends && mStep.last,
              .secondsAgo = dt * float(mSubsteps - step - 1)});
        sim.scalarIndex = 1 - s;
        u32 advected = 1 - v;
        if (sim.desc.vorticity > 0.0f)
        {
            curl = scratch(rhi::Format::RGBA16_FLOAT, "Gas.Curl");
            pass("Gas.Curl", gpu::kGasCurl, {.velocityIn = velocity[advected], .curlOut = true});
            pass("Gas.Confine", gpu::kGasConfine,
                 {.velocityIn = velocity[advected], .velocityOut = velocity[v], .curlIn = true});
            advected = v;
        }
        divergence = scratch(rhi::Format::RG32_FLOAT, "Gas.Divergence");
        pass("Gas.Divergence", gpu::kGasDivergence, {.velocityIn = velocity[advected], .divergenceOut = true});
        for (u32 i = 0; i < kIterations * 2; ++i)
        {
            pass("Gas.Pressure", gpu::kGasPressure, {.divergenceIn = true, .colour = i & 1u});
        }
        sim.velocityIndex = 1 - advected;
        pass("Gas.Project", gpu::kGasProject,
             {.velocityIn = velocity[advected], .velocityOut = velocity[sim.velocityIndex]});
    }
    sim.steps += sim.runs ? mSubsteps : 0;
}

void ParticleGasScene::AddStats(ParticleStats& stats) const
{
    stats.gases.assign(mSims.size(), {});
    for (size_t i = 0; i < mSims.size(); ++i)
    {
        if (const Sim* sim = mSims[i].get())
        {
            const float cell = sim->cellSize * sim->cellSize * sim->cellSize;
            stats.gases[i] = {.cells = CellCount(sim->cells),
                              .steps = sim->steps,
                              .smoke = sim->smoke * cell * sim->desc.density,
                              .heat = sim->heat * cell};
        }
    }
}

} // namespace air::renderer
