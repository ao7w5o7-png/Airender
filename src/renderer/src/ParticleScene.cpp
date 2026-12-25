#include "ParticleScene.h"

#include "OceanScene.h"
#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/UploadQueue.h"
#include "air/renderer/shader/DynamicsShared.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <utility>

namespace air::renderer
{

using rhi::Access;
using rhi::BufferUsage;

namespace
{

constexpr float kLongestStep = 0.1f;        // seconds a frame advances at most
constexpr float kWarmUpStep = 1.0f / 30.0f; // seconds a step of the warm-up takes, more where that were more than
constexpr u32 kWarmUpSteps = 128;           // so many
// When the TLAS is built anew for the bodies, as a refit (TlasRefits) stretches its tree's boxes and every ray pays for
// it (path traced at 720p, RTX 5070, where building 50,000 instances takes 0.2 ms):
// - after so many births, each somewhere else than its slot's last body: 100 born a frame made every frame until the
//   next build 2 ms slower than the one before;
constexpr u32 kBirthsPerBuild = kScatteredBodies;
// - while what was born together flies apart (10,000 thrown out of one place: 147 ms a frame instead of 10): the first
//   time after so many seconds, then whenever it has flown so many times as long as at the last build, as what spreads
//   evenly keeps its order. After the last time it has spread: leaves in the wind trace as fast on refits.
constexpr float kFirstFlight = 0.06f;
constexpr float kFlightPerBuild = 1.9f;
constexpr float kLastFlight = 1.0f;
constexpr u32 kShadeCells =
    gpu::kParticleShadeLevels * gpu::kParticleShadeSlices * gpu::kParticleShadeCells * gpu::kParticleShadeCells;

// The counters: how many live, per emitter; gpu::BodyCounters; the gases' (for as many as there may be).
constexpr u32 kGasCountWords = gpu::kMaxParticleGases * gpu::kGasCounts;

u32 GasCountOffset(u32 emitters)
{
    return emitters * u32(sizeof(u32)) + u32(sizeof(gpu::BodyCounters));
}

u64 CounterBytes(u32 emitters)
{
    return GasCountOffset(emitters) + u64(kGasCountWords) * sizeof(u32);
}

// The elements that live on: from the buffer there was to the one made anew.
void CopyKept(rhi::CommandList& cmd, rhi::BufferHandle now, rhi::BufferHandle before, u64 stride,
              std::span<const ParticleSlotCopy> kept)
{
    if (kept.empty())
    {
        return;
    }
    const rhi::Barrier open[] = {rhi::Barrier::Buf(before, Access::SRVCompute, Access::CopySrc),
                                 rhi::Barrier::Buf(now, Access::SRVCompute, Access::CopyDst)};
    cmd.Barriers(open);
    for (const ParticleSlotCopy& c : kept)
    {
        cmd.CopyBuffer(now, c.to * stride, before, c.from * stride, c.count * stride);
    }
    const rhi::Barrier close[] = {rhi::Barrier::Buf(now, Access::CopyDst, Access::SRVCompute)};
    cmd.Barriers(close);
}

} // namespace

ParticleScene::ParticleScene(rhi::Device& device, ParticleView* view, std::unique_ptr<BodyScene> bodies,
                             std::shared_ptr<const Terrain> terrain, u64* gasVersion)
    : mDevice(device), mBodies(std::move(bodies)), mView(view), mGas(device, std::move(terrain), gasVersion)
{
}

ParticleScene::~ParticleScene()
{
    ReleaseBuffers();
    mSpawnPipeline.Destroy(mDevice);
    mUpdatePipeline.Destroy(mDevice);
    mCollidePipeline.Destroy(mDevice);
    mCollideSeaPipeline.Destroy(mDevice);
    mDepositPipeline.Destroy(mDevice);
    mTransmitPipeline.Destroy(mDevice);
    for (const rhi::BufferHandle b : {mShade, mShadeTracked, mShadeCells})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    if (mShadeDepths.IsValid())
    {
        mDevice.DestroyTexture(mShadeDepths);
    }
}

void ParticleScene::ReleaseBuffers()
{
    for (rhi::BufferHandle* b : {&mStates, &mCounters, &mCurves})
    {
        if (b->IsValid())
        {
            mDevice.DestroyBuffer(*b); // once the frames in flight are done with it
            *b = {};
        }
    }
    for (const Readback& r : mReadbacks)
    {
        mDevice.DestroyBuffer(r.buffer);
    }
    mReadbacks.clear();
}

void ParticleScene::MakeBuffers()
{
    // What lives on (ParticleSchedule::Kept) is copied out of the buffers there were before they are given back.
    rhi::BufferHandle before[] = {std::exchange(mStates, {}), {}}; // of the states and the poses
    const auto release = [&]
    {
        for (const rhi::BufferHandle b : before)
        {
            if (b.IsValid())
            {
                mDevice.DestroyBuffer(b); // once the frames in flight are done with it
            }
        }
    };
    ReleaseBuffers();
    mSlots = mSchedule.Slots() + mSchedule.BodySlots();
    mEmitters = u32(mSchedule.Get().emitters.size());
    if (mSlots == 0 && mSchedule.Get().gases.empty())
    {
        release();
        return; // a scene without particles holds nothing
    }
    std::vector<rhi::Barrier> barriers;
    const auto make = [&](u64 bytes, u32 stride, const char* name)
    {
        const rhi::BufferHandle b =
            mDevice.CreateBuffer({.size = std::max<u64>(bytes, std::max<u64>(stride, 16)),
                                  .stride = stride,
                                  .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess |
                                           BufferUsage::CopyDst | BufferUsage::CopySrc,
                                  .debugName = name});
        AIR_CHECK(b.IsValid(), "out of video memory for the scene's particles ({}: {} KB)", name, bytes / 1024);
        return b;
    };
    mStates = make(u64(mSlots) * sizeof(gpu::ParticleState), sizeof(gpu::ParticleState), "Particles.States");
    mCounters = make(CounterBytes(mEmitters), 0, "Particles.Counters"); // raw
    mCurves = make(u64(mEmitters) * gpu::kParticleCurveSamples * sizeof(gpu::ParticleCurveSample),
                   sizeof(gpu::ParticleCurveSample), "Particles.Curves");
    for (const rhi::BufferHandle b : {mStates, mCounters, mCurves})
    {
        if (!mBodies || b != mStates) // (else the upload's)
        {
            barriers.push_back(rhi::Barrier::Buf(b, Access::None, Access::SRVCompute));
        }
    }
    std::vector<ParticleSlotCopy> poses; // (a body's pose stays where it is: BodyScene's blocks are fixed)
    if (mBodies)
    {
        // The bodies' slots, behind the sprites': the placed ones' from the start, the rest without one. In the last
        // frame's coordinates: the next one moves them with those that live on.
        UploadQueue uploads(mDevice);
        const std::vector<gpu::ParticleState> states =
            mBodies->Restart(mSchedule.Get(), mOriginBefore, uploads, before[1]);
        AIR_CHECK(states.size() == mSchedule.BodySlots(), "{} bodies for {} slots", states.size(),
                  mSchedule.BodySlots());
        uploads.WriteBuffer(mStates, u64(mSchedule.Slots()) * sizeof(gpu::ParticleState),
                            {reinterpret_cast<const u8*>(states.data()), states.size() * sizeof(gpu::ParticleState)});
        uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
        for (const ParticleSlotCopy& c : mSchedule.Kept())
        {
            if (c.to >= mSchedule.Slots())
            {
                poses.push_back({.from = c.to - mSchedule.Slots(), .to = c.to - mSchedule.Slots(), .count = c.count});
            }
        }
        for (u32 i = 0; i < mEmitters; ++i)
        {
            const bool starts = mSchedule.Get().emitters[i].look == ParticleLook::Mesh && !mSchedule.GoesOn(i);
            mScattered = starts ? kBirthsPerBuild : mScattered; // (its bodies are somewhere else at once)
        }
    }
    else if (mSchedule.Kept().empty())
    {
        mOriginBefore = mOrigin;
    }
    for (u32 i = 0; i < mDevice.GetFramesInFlight() + 2; ++i)
    {
        Readback r;
        r.buffer = mDevice.CreateBuffer({.size = CounterBytes(mEmitters),
                                         .usage = BufferUsage::CopyDst,
                                         .memory = rhi::MemoryLocation::Readback,
                                         .debugName = std::format("Particles.Readback[{}]", i)});
        AIR_CHECK(r.buffer.IsValid(), "out of memory for the particles' readback");
        barriers.push_back(rhi::Barrier::Buf(r.buffer, Access::None, Access::CopyDst));
        mReadbacks.push_back(r);
    }
    mTakeOffs = {};
    mNoted = 0;
    mBornBy.assign(mReadbacks.size(), mBorn);
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    CopyKept(*cmd, mStates, before[0], sizeof(gpu::ParticleState), mSchedule.Kept());
    if (mBodies)
    {
        CopyKept(*cmd, mBodies->Poses(), before[1], sizeof(gpu::BodyPose), poses);
    }
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    release();
}

void ParticleScene::SetParticles(const Particles& particles)
{
    const bool anew = mSchedule.Set(particles, mBodies ? mBodies->Capacities() : std::span<const u32>{});
    if (mBodies)
    {
        mBodies->SetEmitters(particles);
    }
    mPipelinesKnown = false; // (these may call for others)
    if (anew || mEmitters != particles.emitters.size())
    {
        MakeBuffers();
        mStarted = false;
        mStats = {};
    }
    mGas.SetGases(particles.gases);
    const u32 count = u32(particles.emitters.size());
    mCurveSamples.resize(size_t(count) * gpu::kParticleCurveSamples);
    for (u32 i = 0; i < count; ++i)
    {
        MakeParticleCurve(
            particles.emitters[i],
            std::span(mCurveSamples).subspan(size_t(i) * gpu::kParticleCurveSamples, gpu::kParticleCurveSamples));
    }
}

void ParticleScene::SetOrigin(const WorldPosition& origin)
{
    if (mFrame == 0)
    {
        mFirstOrigin = origin;
        if (!mStates.IsValid()) // (else the bodies lie relative to that they were made for)
        {
            mOriginBefore = origin;
        }
    }
    mOrigin = origin;
}

void ParticleScene::Emit(const ParticleShot& shot)
{
    if (!mSchedule.BornAtHits(shot.emitter))
    {
        mSchedule.Emit(shot);
    }
    else if (!mToldOfShots)
    {
        mToldOfShots = true;
        AIR_LOG(Warning, "Particles",
                "'{}' is born where others hit, which have a slot of it for each of their hits: "
                "nothing else can bear any",
                mSchedule.Get().emitters[shot.emitter].name);
    }
}

std::vector<u8> ParticleScene::ReadBuffer(rhi::BufferHandle buffer, u64 offset, u64 bytes)
{
    std::vector<u8> data(bytes);
    const rhi::BufferHandle readback = mDevice.CreateBuffer({.size = bytes,
                                                             .usage = BufferUsage::CopyDst,
                                                             .memory = rhi::MemoryLocation::Readback,
                                                             .debugName = "Particles.Dump"});
    AIR_CHECK(readback.IsValid(), "out of memory to read {} bytes of the particles back", bytes);
    mDevice.WaitIdle();
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    const rhi::Barrier before[] = {rhi::Barrier::Buf(buffer, Access::SRVCompute, Access::CopySrc),
                                   rhi::Barrier::Buf(readback, Access::None, Access::CopyDst)};
    cmd->Barriers(before);
    cmd->CopyBuffer(readback, 0, buffer, offset, bytes);
    const rhi::Barrier after[] = {rhi::Barrier::Buf(buffer, Access::CopySrc, Access::SRVCompute)};
    cmd->Barriers(after);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    mDevice.WaitIdle();
    if (const void* mapped = mDevice.GetMappedPointer(readback))
    {
        std::memcpy(data.data(), mapped, bytes);
    }
    mDevice.DestroyBuffer(readback);
    return data;
}

std::vector<gpu::ParticleState> ParticleScene::ReadStates()
{
    std::vector<gpu::ParticleState> states(mSlots);
    if (mSlots > 0)
    {
        const std::vector<u8> bytes = ReadBuffer(mStates, 0, u64(mSlots) * sizeof(gpu::ParticleState));
        std::memcpy(states.data(), bytes.data(), bytes.size());
    }
    return states;
}

std::vector<gpu::BodyState> ParticleScene::ReadBodies(u32 emitter)
{
    if (!mBodies || emitter >= mSchedule.Get().emitters.size() ||
        mSchedule.Get().emitters[emitter].look != ParticleLook::Mesh)
    {
        return {};
    }
    const auto [first, count] = mSchedule.SlotsOf(emitter);
    const u32 firstBody = first - mSchedule.Slots();
    const std::vector<u8> stateBytes =
        ReadBuffer(mStates, u64(first) * sizeof(gpu::ParticleState), u64(count) * sizeof(gpu::ParticleState));
    const std::vector<u8> poseBytes =
        ReadBuffer(mBodies->Poses(), u64(firstBody) * sizeof(gpu::BodyPose), u64(count) * sizeof(gpu::BodyPose));
    std::vector<gpu::BodyState> bodies(count);
    for (u32 i = 0; i < count; ++i)
    {
        gpu::ParticleState s;
        gpu::BodyPose p;
        std::memcpy(&s, stateBytes.data() + i * sizeof(s), sizeof(s));
        std::memcpy(&p, poseBytes.data() + i * sizeof(p), sizeof(p));
        bodies[i] = {.position = s.position,
                     .scale = p.scale,
                     .orientation = p.orientation,
                     .velocity = s.velocity,
                     .still = p.still,
                     .spin = p.spin,
                     .flags = p.flags | (s.age >= gpu::kParticleGone ? gpu::kBodyLost : 0u)};
    }
    return bodies;
}

void ParticleScene::ReadStats(u64 frame)
{
    const u64 latency = mDevice.GetFramesInFlight() + 1;
    if (frame <= latency)
    {
        return;
    }
    const Readback& r = mReadbacks[(frame - latency) % mReadbacks.size()];
    if (r.frame != frame - latency)
    {
        return;
    }
    const void* bytes = mDevice.GetMappedPointer(r.buffer);
    AIR_CHECK(bytes, "the particles' readback is not mapped");
    mStats.alive.resize(r.emitters);
    std::memcpy(mStats.alive.data(), bytes, r.emitters * sizeof(u32));
    if (r.bodies)
    {
        gpu::BodyCounters c;
        std::memcpy(&c, static_cast<const u8*>(bytes) + r.emitters * sizeof(u32), sizeof(c));
        mStats.bodiesFrame = r.frame;
        mStats.awakeBodies = c.awake;
        mStats.airborneBodies = c.airborne;
        mStats.movedBodies = c.moved;
        std::memcpy(&mStats.fastestBody, &c.fastestBits, sizeof(float));
        mStats.fastestBody = std::isfinite(mStats.fastestBody) ? mStats.fastestBody : 0.0f;
        mBodies->NoteMarks(c.detailMarks);
    }
    if (r.gases)
    {
        const u8* counts = static_cast<const u8*>(bytes) + GasCountOffset(r.emitters);
        mGas.TakeCounts(r.frame, {reinterpret_cast<const u32*>(counts), kGasCountWords});
    }
}

void ParticleScene::AskForPipelines(const std::filesystem::path& shaderRoot)
{
    if (!mPipelinesLoaded)
    {
        mPipelinesLoaded = true;
        Load(shaderRoot / "renderer");
    }
    if (!mPipelinesKnown)
    {
        const std::vector<ParticleEmitter>& emitters = mSchedule.Get().emitters;
        const auto any = [&](auto&& does)
        {
            return std::ranges::any_of(emitters, [&](const ParticleEmitter& e)
                                       { return e.look != ParticleLook::Mesh && does(e); });
        };
        if (mSlots > 0)
        {
            mSpawnPipeline.Get(mDevice);
        }
        if (mSchedule.Slots() > 0)
        {
            mUpdatePipeline.Get(mDevice);
        }
        mCollides = mDevice.GetCapabilities().rayTracing && any([](const ParticleEmitter& e) { return e.collide; });
        if (mCollides)
        {
            mCollidePipeline.Get(mDevice);
            mCollideSeaPipeline.Get(mDevice); // (without a sea there is none; which of the two is for the sea to say)
        }
        const bool sprites =
            any([](const ParticleEmitter& e) { return e.look != ParticleLook::Gas && e.shadow > 0.0f; });
        if (sprites || mGas.Any())
        {
            mTransmitPipeline.Get(mDevice);
        }
        if (sprites)
        {
            mDepositPipeline.Get(mDevice);
        }
    }
    mGas.AskForPipelines(shaderRoot);
    if (mNext)
    {
        mNext->AskForPipelines(shaderRoot);
    }
}

bool ParticleScene::WaitForPipelines()
{
    if (!mPipelinesKnown)
    {
        // The bodies' write TLAS instances, and the pool holds anything where nothing was born: without one of these
        // there are no particles, and the bodies lie where the scene was loaded with them. (Without the rays the
        // sprites fly on through what they should meet: Traces. The shadows' are waited for where they start:
        // AddShade.)
        mPipelinesKnown = true;
        const bool did = std::exchange(
            mAvailable, (mSlots == 0 || mSpawnPipeline.Create(mDevice)) &&
                            (mSchedule.Slots() == 0 || mUpdatePipeline.Create(mDevice)) &&
                            (!mBodies || !mDevice.GetCapabilities().rayTracing || mBodies->WaitForPipelines()));
        if (mCollides)
        {
            mCollidePipeline.Create(mDevice);
            mCollideSeaPipeline.Create(mDevice);
        }
        if (did && !mAvailable)
        {
            AIR_LOG(Warning, "Particles",
                    "the particles' shaders are missing (build the renderer's shaders) or refused by the driver: "
                    "there are none");
        }
    }
    mGas.WaitForPipelines(mAvailable);
    if (!mAvailable && mTellFilled)
    {
        mTellFilled(); // (without steps nobody else does)
    }
    mNextBuilds = !mNext || mNext->WaitForPipelines();
    return true;
}

void ParticleScene::Load(const std::filesystem::path& directory)
{
    mSpawnPipeline.Load(mDevice, directory, "ParticleSpawn.cs", "Particles.Spawn", sizeof(gpu::ParticleConstants));
    mUpdatePipeline.Load(mDevice, directory, "ParticleUpdate.cs", "Particles.Update", sizeof(gpu::ParticleConstants));
    mCollidePipeline.Load(mDevice, directory, "ParticleCollide.cs", "Particles.Collide",
                          sizeof(gpu::ParticleConstants));
    if (mSea)
    {
        mCollideSeaPipeline.Load(mDevice, directory, "ParticleCollideSea.cs", "Particles.CollideSea",
                                 sizeof(gpu::ParticleConstants));
    }
    mDepositPipeline.Load(mDevice, directory, "ParticleDeposit.cs", "Particles.Deposit",
                          sizeof(gpu::ParticleShadeConstants));
    mTransmitPipeline.Load(mDevice, directory, "ParticleTransmit.cs", "Particles.Transmit",
                           sizeof(gpu::ParticleShadeConstants));
    if (mBodies && mDevice.GetCapabilities().rayTracing)
    {
        mBodies->AskForPipelines(directory);
    }
}

void ParticleScene::Prepare(FrameContext& context, float seconds, float3 shift, bool everyBody, bool last)
{
    ParticleTables& t = mTables;
    const bool moved = hlsl::dot(shift, shift) > 0.0f;
    mSchedule.MakeTables(mOrigin, context.camera.position, everyBody, t);
    if (mStepCount == mSteps.size())
    {
        mSteps.emplace_back();
    }
    Step& step = mSteps[mStepCount++];
    step.seconds = seconds;
    step.moves = seconds > 0.0f || moved || mGas.Starts();
    step.last = last;
    step.births = t.births;
    step.bodyBirths = t.bodyBirths;
    step.stages = t.stages;
    step.smoking = t.smoking;
    step.gasesFed = t.gasesFed;
    step.gasesCarry = t.gasesCarry;
    step.gasesPlanned = false;
    mGas.Describe(t.gases); // (as they are; PlanGases says what becomes of them in the step)

    gpu::ParticleFrame f{};
    f.states = mDevice.GetBindlessUAV(mStates);
    f.counters = mDevice.GetBindlessUAV(mCounters);
    f.curves = mDevice.GetBindlessSRV(mCurves);
    f.emitterCount = u32(t.emitters.size());
    f.tlas = Traces(context) ? mDevice.GetBindlessSRV(context.scene.tlas) : gpu::kInvalidIndex;
    f.instances = mDevice.GetBindlessSRV(context.scene.instances);
    f.sea = gpu::kInvalidIndex;
    f.timeStep = seconds;
    f.shift = shift;
    f.frame = u32(context.frameIndex);
    f.wind = MakeWindData(mWind, mClock);
    const WorldPosition blown = mOrigin - mFirstOrigin;
    PlaceWind(f.wind, blown.x, blown.y, blown.z);

    // The tables behind the frame, each at a multiple of 16 bytes.
    u64 size = sizeof(gpu::ParticleFrame);
    const auto place = [&size](const auto& table)
    {
        size = (size + 15) & ~u64(15);
        const u64 at = size;
        size += table.size() * sizeof(table[0]);
        return u32(at);
    };
    f.emitterOffset = place(t.emitters);
    f.lookOffset = place(t.looks);
    f.batchOffset = place(t.batches);
    f.runOffset = place(t.runs);
    f.forceOffset = place(t.forces);
    f.forceCount = u32(t.forces.size());
    f.gasOffset = place(t.gases);
    f.gasCount = u32(t.gases.size());
    const rdg::UploadAllocator::Allocation data = context.graph.AllocateUpload(size, 16);
    u8* bytes = static_cast<u8*>(data.cpu);
    std::memcpy(bytes, &f, sizeof(f));
    const auto write = [bytes](u32 offset, const auto& table)
    {
        if (!table.empty())
        {
            std::memcpy(bytes + offset, table.data(), table.size() * sizeof(table[0]));
        }
    };
    write(f.emitterOffset, t.emitters);
    write(f.lookOffset, t.looks);
    write(f.batchOffset, t.batches);
    write(f.runOffset, t.runs);
    write(f.forceOffset, t.forces);
    write(f.gasOffset, t.gases);
    step.frame = reinterpret_cast<gpu::ParticleFrame*>(bytes);
    step.gases = reinterpret_cast<gpu::ParticleGasData*>(bytes + f.gasOffset);
    step.constants = {.frameData = data.srv, .frameOffset = u32(data.offset)};
}

bool ParticleScene::Traces(const FrameContext& context) const
{
    return mDevice.GetCapabilities().rayTracing && context.scene.tlas.IsValid() && mCollidePipeline.IsAvailable();
}

bool ParticleScene::MeetsSea() const
{
    return mSea && mSea->Built() && mSea->InFields() && mCollideSeaPipeline.IsAvailable();
}

void ParticleScene::DescribeSea(Step& step) const
{
    // A warm-up's sea stands still, as this frame found it. Beside the bodies it comes before the sea's passes: what
    // these left is the last frame's, in the coordinates of that TLAS.
    const bool early = mBodiesStep && !step.last;
    const float3 translation = mSea->LastTranslation() - (early ? mShift : float3{});
    const float level = translation.y + mSea->Surface().SeaLevel();
    const gpu::OceanHeader& waves = mSea->Header();
    gpu::ParticleFrame& f = *step.frame;
    f.sea = mDevice.GetBindlessSRV(mSea->Info());
    f.seaTranslation = translation;
    f.seaBegin = early ? waves.displacement : waves.previousDisplacement;
    f.seaEnd = step.last ? waves.displacement : f.seaBegin;
    f.seaTop = level + mSea->Surface().Reach();
    f.seaBottom = level - mSea->Surface().Reach();
}

void ParticleScene::PlanGases(FrameContext& context, Step& step)
{
    if (step.gasesPlanned || !step.moves)
    {
        return;
    }
    step.gasesPlanned = true;
    // (the dynamics' bodies are where the frame leaves them)
    const std::optional<rdg::BufferRef> colliders =
        step.last ? context.blackboard.FindBuffer(slots::kDynamicsColliders) : std::nullopt;
    mGas.Plan(context.graph,
              {.seconds = step.seconds,
               .fed = step.gasesFed,
               .carried = step.gasesCarry,
               .colliders = colliders,
               .colliderCount = colliders ? u32(context.blackboard.GetValue(slots::kDynamicsColliderCount)) : 0u,
               .last = step.last},
              mTables.gases);
    if (!mTables.gases.empty())
    {
        std::memcpy(step.gases, mTables.gases.data(), mTables.gases.size() * sizeof(gpu::ParticleGasData));
    }
}

void ParticleScene::AddPass(FrameContext& context, const Step& step, const char* name, const ParticleSection& section,
                            LazyComputePipeline& lazy, const std::function<void(rdg::PassBuilder&)>& reads)
{
    if (section.groups == 0)
    {
        return;
    }
    gpu::ParticleConstants c = step.constants;
    c.first = section.first;
    c.count = section.count;
    c.groups = section.groups;
    // (the dynamics' bodies are where the frame leaves them)
    const std::optional<rdg::BufferRef> colliders =
        step.last ? context.blackboard.FindBuffer(slots::kDynamicsColliders) : std::nullopt;
    const bool pushed = colliders && context.blackboard.GetValue(slots::kDynamicsColliderCount) > 0;
    const rhi::PipelineHandle pipeline = lazy.Get(mDevice);
    context.graph.AddPass(
        name, rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(mImports.curves, Access::SRVCompute);
            b.Write(mImports.states, Access::UAVCompute);
            b.Write(mImports.counters, Access::UAVCompute);
            mGas.ReadFlows(b);
            if (pushed)
            {
                b.Read(*colliders, Access::SRVCompute);
            }
            if (reads)
            {
                reads(b);
            }
        },
        [c, pipeline, colliders, pushed](rdg::PassContext& ctx)
        {
            gpu::ParticleConstants constants = c;
            constants.colliders = pushed ? ctx.SRV(*colliders) : gpu::kInvalidIndex;
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&constants, sizeof(constants));
            ctx.cmd.Dispatch(std::min(c.groups, gpu::kParticleGroupsWide),
                             (c.groups + gpu::kParticleGroupsWide - 1) / gpu::kParticleGroupsWide, 1);
        });
}

void ParticleScene::AddSprites(FrameContext& context, Step& step, const std::function<void(rdg::PassBuilder&)>& traces)
{
    if (step.last && context.blackboard.FindBuffer(slots::kDynamicsColliders))
    {
        step.frame->colliderCount = u32(context.blackboard.GetValue(slots::kDynamicsColliderCount));
    }
    if (!step.moves)
    {
        return;
    }
    PlanGases(context, step);
    const bool meets = Traces(context);
    const bool sea = meets && MeetsSea();
    if (sea)
    {
        DescribeSea(step);
    }
    LazyComputePipeline& collide = !meets ? mUpdatePipeline : sea ? mCollideSeaPipeline : mCollidePipeline;
    AddPass(context, step, "Particles.Spawn", step.births, mSpawnPipeline, nullptr);
    for (const ParticleStage& stage : step.stages)
    {
        AddPass(context, step, "Particles.Update", stage.flying, mUpdatePipeline, nullptr);
        AddPass(context, step, "Particles.Collide", stage.colliding, collide, meets ? traces : nullptr);
    }
    mGas.AddPasses(context.graph, {.constants = step.constants,
                                   .smoking = step.smoking,
                                   .states = mImports.states,
                                   .curves = mImports.curves,
                                   .counters = mImports.counters,
                                   .statesSrv = mDevice.GetBindlessSRV(mStates),
                                   .countOffset = GasCountOffset(mEmitters)});
}

void ParticleScene::ClearCounters(rdg::RenderGraph& graph, bool bodies)
{
    mZeros.assign(CounterBytes(mEmitters) / sizeof(u32), 0);
    for (u32 i = 0; i < mEmitters && !bodies; ++i)
    {
        // Bodies nothing stirs are not stepped, nor counted: as many live as did.
        const bool body = mSchedule.Get().emitters[i].look == ParticleLook::Mesh;
        mZeros[i] = body && i < mStats.alive.size() ? mStats.alive[i] : 0;
    }
    graph.UploadToBuffer(mImports.counters, 0, mZeros.data(), mZeros.size() * sizeof(u32));
}

BodyActivity ParticleScene::Begin(FrameContext& context, bool ready)
{
    AIR_PROFILE_SCOPE("Particles.Begin");
    mBegun = true;
    mBodiesStep = false;
    mStepCount = 0;
    *mView = {};
    mStats.simulated = mAvailable;
    mStats.capacity = mSlots;
    mStats.births = mStats.stepped = 0;
    mStats.gases.clear();
    if (!mStats.simulated || (mSlots == 0 && !mGas.Any()))
    {
        return {};
    }
    ReadStats(++mFrame);
    mGas.Begin(mFrame, mOrigin);
    rdg::RenderGraph& graph = context.graph;
    const auto import = [&](rhi::BufferHandle b)
    { return graph.ImportBuffer(b, Access::SRVCompute, Access::SRVCompute); };
    mImports = {.states = import(mStates), .counters = import(mCounters), .curves = import(mCurves)};
    if (mBodies)
    {
        mBodies->Import(graph);
    }
    if (!mCurveSamples.empty())
    {
        graph.UploadToBuffer(mImports.curves, 0, mCurveSamples.data(),
                             mCurveSamples.size() * sizeof(gpu::ParticleCurveSample));
        mCurveSamples.clear();
    }

    mSchedule.HoldBodies(!ready);
    mShift = (mOrigin - mOriginBefore).ToFloat();
    mOriginBefore = mOrigin;
    float3 shift = mShift;
    const bool moved = hlsl::dot(shift, shift) > 0.0f;
    bool everyBody = moved || (mBodies && !mBodies->Swept());
    if (!mStarted)
    {
        mStarted = true;
        const float warmUp = mSchedule.WarmUp();
        const u32 steps = std::min(u32(std::ceil(warmUp / kWarmUpStep)), kWarmUpSteps);
        const float seconds = steps > 0 ? warmUp / float(steps) : 0.0f;
        if (steps > 0 && moved)
        {
            // What is there already goes along with the render origin first, in a step of no time: those of the warm-up
            // are for what warms up.
            mSchedule.Hold();
            Prepare(context, 0.0f, shift, true, false);
            shift = {};
            everyBody = false;
        }
        for (u32 i = 0; i < steps; ++i)
        {
            mClock.Advance(mWind, seconds);
            mSchedule.Step(seconds, double(steps - i) * seconds);
            mScattered += mSchedule.Bodies().births;
            Prepare(context, seconds, {}, false, false);
        }
    }
    const float seconds = std::clamp(mTimeStep, 0.0f, kLongestStep);
    if (seconds > 0.0f)
    {
        mClock.Advance(mWind, seconds);
        mSchedule.Step(seconds);
    }
    else
    {
        mSchedule.Hold();
    }
    Prepare(context, seconds, shift, everyBody, true);
    mStats.births = mSchedule.Births();

    BodyActivity activity;
    if (mBodies && ready)
    {
        const BodyEvents events = mSchedule.Bodies();
        activity.moves = events.changes || !mBodies->Swept() || mStats.bodiesFrame == 0 || mStats.awakeBodies > 0 ||
                         mStats.movedBodies > 0;
        activity.stirs = activity.moves || events.ages;
        for (const ParticleEmitter& e : mSchedule.Get().emitters)
        {
            activity.casts =
                activity.casts || (activity.moves && e.look == ParticleLook::Mesh && e.body == ParticleBody::Chunk);
            const bool flows = e.gas >= 0 && ((mTables.gasesFed >> u32(e.gas) & 1u) != 0 || mGas.Flows(size_t(e.gas)));
            activity.stirs = activity.stirs || (e.look == ParticleLook::Mesh &&
                                                (e.eddies > 0.0f || (e.forces && !mTables.forces.empty()) || flows));
        }
        mScattered += events.births;
        mFlight += seconds;
        const bool born = mScattered >= kBirthsPerBuild || (events.atHits && mStats.awakeBodies > 0);
        const bool flown = mNextFlight > 0.0f && mFlight >= mNextFlight;
        if (born || flown)
        {
            activity.scattered = true;
            mScattered = 0;
            mFlight = born ? 0.0f : mFlight;
            mNextFlight = born ? kFirstFlight : mFlight < kLastFlight ? mFlight * kFlightPerBuild : 0.0f;
        }
    }
    return activity;
}

void ParticleScene::AddBodyPasses(FrameContext& context, const BodyInput& input)
{
    if (!mBodies || mStepCount == 0)
    {
        return;
    }
    if (!input.steps)
    {
        mBodies->AddShift(context.graph, input, mImports.states, mStates, mSchedule.Slots());
        return;
    }
    mBodiesStep = true;
    // Many that lay have taken off since the TLAS was built anew (as of the last readback): the next frame's is again.
    if (mStats.bodiesFrame > mNoted)
    {
        mNoted = mStats.bodiesFrame;
        const bool off = mTakeOffs.Note(mStats.airborneBodies, mBornBy[mNoted % mBornBy.size()]);
        mScattered = off ? kBirthsPerBuild : mScattered;
    }
    mBorn += mSchedule.Bodies().births;
    mBornBy[mFrame % mBornBy.size()] = mBorn;
    BodyInput bodies = input;
    bodies.traces = [&](rdg::PassBuilder& b)
    {
        input.traces(b);
        mGas.ReadFlows(b);
    };
    for (u32 i = 0; i < mStepCount; ++i)
    {
        Step& step = mSteps[i];
        if (step.last)
        {
            ClearCounters(context.graph, true);
        }
        else
        {
            step.frame->traceShift = mShift; // (its sprites trace the TLAS of the frame before)
        }
        PlanGases(context, step);
        const gpu::BodyConstants constants =
            mBodies->MakeConstants(context.graph, input, step.constants, mSchedule.Slots(), step.seconds, step.last);
        AddPass(context, step, "Particles.Spawn", step.bodyBirths, mSpawnPipeline, nullptr);
        for (const ParticleStage& stage : step.stages)
        {
            mBodies->AddPass(context.graph, bodies, constants, stage.bodies, mImports.states, mImports.counters,
                             mImports.curves);
            mStats.stepped += step.last ? stage.bodies.particles : 0;
        }
        if (!step.last)
        {
            AddSprites(context, step, input.traces);
        }
    }
}

void ParticleScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    mBegun = false;
    if (mNext && mNextBuilds)
    {
        mNext->AddFramePasses(context, shaderRoot);
    }
    AIR_PROFILE_SCOPE("Particles.AddFramePasses");
    if (!mBegun)
    {
        Begin(context, false);
    }
    if (mStepCount == 0)
    {
        return;
    }
    rdg::RenderGraph& graph = context.graph;
    const Step& last = mSteps[mStepCount - 1];
    const std::optional<rdg::BufferRef> tlasBuilt = context.blackboard.FindBuffer(slots::kSceneTlasBuilt);
    const std::function<void(rdg::PassBuilder&)> traces = [this, tlasBuilt](rdg::PassBuilder& b)
    {
        if (tlasBuilt)
        {
            b.Read(*tlasBuilt, Access::SRVCompute);
        }
        if (MeetsSea())
        {
            OceanScene::DeclareFieldReads(b, mSea->LastFields());
        }
    };
    for (u32 i = mBodiesStep ? mStepCount - 1 : 0; i < mStepCount; ++i) // (the warm-up went with the bodies)
    {
        if (mSteps[i].last && last.moves && !mBodiesStep)
        {
            ClearCounters(graph, false);
        }
        AddSprites(context, mSteps[i], traces);
    }
    for (const ParticleStage& stage : last.stages)
    {
        mStats.stepped += last.moves ? stage.flying.particles + stage.colliding.particles : 0;
    }
    if (last.moves || mBodiesStep)
    {
        Readback& r = mReadbacks[mFrame % mReadbacks.size()];
        r.frame = mFrame;
        r.emitters = mEmitters;
        r.bodies = mBodiesStep;
        r.gases = last.seconds > 0.0f;
        const rdg::BufferRef readback = graph.ImportBuffer(r.buffer, Access::CopyDst, Access::CopyDst);
        graph.AddPass(
            "Particles.Readback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(mImports.counters, Access::CopySrc);
                b.Write(readback, Access::CopyDst);
            },
            [readback, counters = mImports.counters, bytes = CounterBytes(mEmitters)](rdg::PassContext& ctx)
            { ctx.cmd.CopyBuffer(ctx.Get(readback), 0, ctx.Get(counters), 0, bytes); });
    }

    mGas.AddStats(mStats);
    if (mTellFilled)
    {
        mTellFilled();
    }
    if (mTables.drawn.particles > 0)
    {
        *mView = {.frameData = last.constants.frameData,
                  .frameOffset = last.constants.frameOffset,
                  .firstRun = mTables.drawn.first,
                  .runCount = mTables.drawn.count,
                  .runs = mTables.runs.data() + mTables.drawn.first,
                  .groups = mTables.drawn.groups,
                  .particles = mTables.drawn.particles,
                  .slots = mSlots};
        context.blackboard.SetBuffer(slots::kParticleStates, mImports.states);
        context.blackboard.SetBuffer(slots::kParticleCurves, mImports.curves);
    }
    if (AddShade(context, last.constants))
    {
        mView->shade = mDevice.GetBindlessSRV(mShade);
        mView->shadeTracked = mDevice.GetBindlessSRV(mShadeTracked);
    }
}

bool ParticleScene::AddShade(FrameContext& context, const gpu::ParticleConstants& tables)
{
    const ParticleSection& section = mTables.shading;
    const gpu::SkyData& sky = context.scene.sky;
    const bool sun = std::max({sky.sunRadiance.x, sky.sunRadiance.y, sky.sunRadiance.z}) > 0.0f;
    if ((section.particles == 0 && !mGas.Shades()) || !sun || !mTransmitPipeline.Create(mDevice) ||
        (section.particles > 0 && !mDepositPipeline.Create(mDevice)))
    {
        return false;
    }
    rdg::RenderGraph& graph = context.graph;
    constexpr u32 kDepths = gpu::kParticleShadeLevels * gpu::kParticleShadeSlices;
    if (!mShade.IsValid())
    {
        for (rhi::BufferHandle* b : {&mShade, &mShadeTracked})
        {
            *b = mDevice.CreateBuffer({.size = sizeof(gpu::ParticleShadeData),
                                       .usage = BufferUsage::ShaderResource | BufferUsage::CopyDst,
                                       .debugName = b == &mShade ? "Particles.Shade" : "Particles.ShadeTracked"});
        }
        mShadeCells = mDevice.CreateBuffer({.size = u64(kShadeCells) * sizeof(u32),
                                            .stride = sizeof(u32),
                                            .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                            .debugName = "Particles.ShadeCells"});
        mShadeDepths =
            mDevice.CreateTexture({.dimension = rhi::TextureDimension::Tex3D,
                                   .format = rhi::Format::RG16_FLOAT,
                                   .width = gpu::kParticleShadeCells,
                                   .height = gpu::kParticleShadeCells,
                                   .depthOrArraySize = kDepths,
                                   .usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource,
                                   .debugName = "Particles.ShadeDepths"});
        AIR_CHECK(mShade.IsValid() && mShadeTracked.IsValid() && mShadeCells.IsValid() && mShadeDepths.IsValid(),
                  "out of video memory for the particles' shadows");
    }
    const Access before = mShadeStarted ? Access::SRVCompute : Access::None;
    const rdg::BufferRef shade = graph.ImportBuffer(mShade, before, Access::SRVCompute);
    const rdg::BufferRef tracked = graph.ImportBuffer(mShadeTracked, before, Access::SRVCompute);
    const rdg::TextureRef depths = graph.ImportTexture(mShadeDepths, before, Access::SRVCompute);
    const rdg::BufferRef cells =
        graph.ImportBuffer(mShadeCells, mShadeStarted ? Access::UAVCompute : Access::None, Access::UAVCompute);
    gpu::ParticleShadeData data = MakeParticleShade(mOrigin, context.camera.position, context.camera.Forward(),
                                                    sky.sunDirection, mDevice.GetBindlessSRV(mShadeDepths));
    graph.UploadToBuffer(shade, 0, &data, sizeof(data));
    data.gases = 0.0f;
    graph.UploadToBuffer(tracked, 0, &data, sizeof(data));

    const float share = std::min(float(gpu::kParticleShadeMost) / float(std::max(section.particles, 1u)), 1.0f);
    mView->shadeShare = share;
    const gpu::ParticleShadeConstants constants{.frameData = tables.frameData,
                                                .frameOffset = tables.frameOffset,
                                                .first = section.first,
                                                .count = section.count,
                                                .groups = section.groups,
                                                .share = share};
    const auto transmit = [&]
    {
        const rhi::PipelineHandle pipeline = mTransmitPipeline.Get(mDevice);
        graph.AddPass(
            "Particles.Transmit", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(shade, Access::SRVCompute); // (and the gases' densities, which stay ready for it: Gas.Ready)
                b.Write(cells, Access::UAVCompute);
                b.Write(depths, Access::UAVCompute);
            },
            [c = constants, pipeline, shade, cells, depths](rdg::PassContext& ctx)
            {
                gpu::ParticleShadeConstants constants = c;
                constants.shade = ctx.SRV(shade);
                constants.cells = ctx.UAV(cells);
                constants.depths = ctx.UAV(depths);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&constants, sizeof(constants));
                ctx.cmd.Dispatch(gpu::kParticleShadeCells / 8, gpu::kParticleShadeCells / 8, gpu::kParticleShadeLevels);
            });
    };
    if (!mShadeStarted)
    {
        transmit(); // it leaves the cells empty, whatever they held
        mShadeStarted = true;
    }
    if (section.particles > 0)
    {
        const rhi::PipelineHandle pipeline = mDepositPipeline.Get(mDevice);
        graph.AddPass(
            "Particles.Deposit", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(mImports.states, Access::SRVCompute);
                b.Read(mImports.curves, Access::SRVCompute);
                b.Read(shade, Access::SRVCompute);
                b.Write(cells, Access::UAVCompute);
            },
            [c = constants, pipeline, states = mImports.states, shade, cells](rdg::PassContext& ctx)
            {
                gpu::ParticleShadeConstants constants = c;
                constants.states = ctx.SRV(states);
                constants.shade = ctx.SRV(shade);
                constants.cells = ctx.UAV(cells);
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&constants, sizeof(constants));
                ctx.cmd.Dispatch(std::min(c.groups, gpu::kParticleGroupsWide),
                                 (c.groups + gpu::kParticleGroupsWide - 1) / gpu::kParticleGroupsWide, 1);
            });
    }
    transmit();
    // Everything that takes the sun's light reads them by their indices, untracked: they are ready for it from here on.
    graph.AddPass(
        "Particles.ShadeReady", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(shade, Access::SRVCompute);
            b.Read(tracked, Access::SRVCompute);
            b.Read(depths, Access::SRVCompute);
        },
        [](rdg::PassContext&) {});
    return true;
}

} // namespace air::renderer
