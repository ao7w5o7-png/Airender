#pragma once

// The scene's particles on the GPU (Particles.h, docs/architecture.md §8.44). Internal to the renderer: Scene owns one
// when its description has particles and makes it the outermost of its frame passes. After the others (the dynamics,
// whose bodies push the air, and the TLAS, which particles collide with) it steps them:
//   1. Particles.Spawn: the births ParticleSchedule counted for this frame, each into its slot.
//   2. Particles.Update: every slot that may hold a living particle ages and moves.
//   3. Particles.Collide: the same for those that meet the scene's surfaces, with a ray along each one's way.
//   4. Gas.*: what they bring into the gas volumes, and those volumes' step (ParticleGasScene).
//   5. Particles.Readback: how many live, per emitter, and what the gases hold, read a few frames later
//   (ParticleStats).
//   6. Particles.Deposit, Particles.Transmit: how much of those that cast shadows lies between a place and the sun
//      (shader/ParticleShadeShared.h), for everything that takes the sun's light.
// Those that are bodies with meshes (BodyScene) are instances of the scene: they are born and stepped before the TLAS
// is built, amid the dynamics' passes, which call Begin and AddBodyPasses for it. The sprites are born after them, at
// the bodies as they then are.
// What draws them finds the pool in slots::kParticleStates and the frame's tables in GpuScene::particles.

#include "BodyScene.h"
#include "ParticleGasScene.h"
#include "ParticleSchedule.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Wind.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace air::renderer
{

class OceanScene;

// What the bodies do in a frame (ParticleScene::Begin).
struct BodyActivity
{
    bool moves = false;     // instances of the scene may change,
    bool casts = false;     // such that cast into shadow maps among them (chunks; GpuScene::castersVersion)
    bool stirs = false;     // they have to be stepped (moves, or something may wake one, age it or end it)
    bool scattered = false; // so many are where the last TLAS built anew had them not that this frame's has to be, too
};

class ParticleScene final : public SceneFramePasses
{
public:
    // `view`: GpuScene::particles, written anew every frame. `bodies`: the scene's, with emitters of them (else null).
    // `terrain` (may be null): the ground under the gases; `gasVersion`: GpuScene::gasVersion.
    ParticleScene(rhi::Device& device, ParticleView* view, std::unique_ptr<BodyScene> bodies,
                  std::shared_ptr<const Terrain> terrain, u64* gasVersion);
    ~ParticleScene() override;
    ParticleScene(const ParticleScene&) = delete;
    ParticleScene& operator=(const ParticleScene&) = delete;

    // The particles of the description (its coordinates). The emitters there were go on (ParticleSchedule::Set).
    void SetParticles(const Particles& particles);
    // The scene's other frame passes, which run first.
    void SetNext(SceneFramePasses* next) { mNext = next; }
    // The scene's sea (may be null), whose passes are among those: the sprites meet its waves.
    void SetSea(const OceanScene* sea) { mSea = sea; }
    void SetWind(const Wind& wind)
    {
        mWind = wind;
        mGas.SetWind(wind);
    }
    // Gas i's densities for the fog, and which of the gases have any (ParticleGasScene). `told` hears of it in every
    // frame, once its steps are planned and before anything draws.
    rhi::TextureHandle GetGasDensity(size_t i) const { return mGas.GetDensity(i); }
    u32 FilledGases() const { return mGas.Filled(); }
    void TellFilledGases(std::function<void()> told) { mTellFilled = std::move(told); }
    void SetTimeStep(float seconds) { mTimeStep = seconds; }
    // The render origin in the description's coordinates: the next frame moves every particle by the difference.
    void SetOrigin(const WorldPosition& origin);
    void Place(u32 emitter, float3 position, float3 direction, float turn, bool jumps)
    {
        mSchedule.Place(emitter, position, direction, turn, jumps);
    }
    void Emit(const ParticleShot& shot);
    const ParticleStats& GetStats() const { return mStats; }
    // Every slot of the pool as the GPU holds it now: waits for the device (tests, dumps).
    std::vector<gpu::ParticleState> ReadStates();
    // The bodies of one emitter, one for each of its slots (a slot without a living one: kBodyLost); none: not bodies'.
    std::vector<gpu::BodyState> ReadBodies(u32 emitter);

    void AskForPipelines(const std::filesystem::path& shaderRoot) override;
    // Always true: without its own there are no particles, without those of the scene's other passes the particles go
    // on over the scene as it was loaded.
    bool WaitForPipelines() override;
    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;

    // For the dynamics (DynamicScene), where there are bodies.
    BodyScene* Bodies() { return mBodies.get(); }
    // The bodies are the GPU's to move; false: there are no pipelines for it, they lie where the scene placed them.
    bool MovesBodies() const { return mAvailable; }
    // Starts the frame: the births are counted, the tables made. `ready`: the scene's ground is there, the bodies step
    // (else they wait). Called before AddBodyPasses, by AddFramePasses where nobody else did.
    BodyActivity Begin(FrameContext& context, bool ready);
    // The bodies' births and step, and what goes before the first frame (warmUp), sprites and all. A frame in which
    // nothing stirs them goes without.
    void AddBodyPasses(FrameContext& context, const BodyInput& input);

private:
    // The buffers one graph's passes work on.
    struct Imports
    {
        rdg::BufferRef states;
        rdg::BufferRef counters;
        rdg::BufferRef curves;
    };
    // A step of the schedule, its tables in the frame's upload memory: what its passes need.
    struct Step
    {
        gpu::ParticleConstants constants;
        gpu::ParticleFrame* frame = nullptr;   // in that memory
        gpu::ParticleGasData* gases = nullptr; // and its gases' table
        float seconds = 0.0f;
        bool moves = false; // time passes in it, the render origin moved or a gas begins
        bool last = false;  // the frame's own, not one of the warm-up
        ParticleSection births;
        ParticleSection bodyBirths;
        std::vector<ParticleStage> stages;
        ParticleSection smoking;
        u32 gasesFed = 0; // ParticleTables::gasesFed
        u32 gasesCarry = 0;
        bool gasesPlanned = false;
    };
    void MakeBuffers();
    void ReleaseBuffers();
    void ReadStats(u64 frame);
    void Load(const std::filesystem::path& directory);
    // Appends to mSteps. `everyBody`: ParticleSchedule::MakeTables'.
    void Prepare(FrameContext& context, float seconds, float3 shift, bool everyBody, bool last);
    // Which gases take the step and what of them its passes read: before the first of these.
    void PlanGases(FrameContext& context, Step& step);
    void AddPass(FrameContext& context, const Step& step, const char* name, const ParticleSection& section,
                 LazyComputePipeline& pipeline, const std::function<void(rdg::PassBuilder&)>& reads);
    // The sprites meet the sea by its fields (else there is none, or it is in the TLAS: OceanScene::InFields).
    bool MeetsSea() const;
    void DescribeSea(Step& step) const;
    // A step's sprites, and the gases after them. `traces`: declares what a pass reads that traces the scene.
    void AddSprites(FrameContext& context, Step& step, const std::function<void(rdg::PassBuilder&)>& traces);
    bool Traces(const FrameContext& context) const; // the sprites meet the scene's surfaces
    // `bodies`: the frame steps them.
    void ClearCounters(rdg::RenderGraph& graph, bool bodies);
    std::vector<u8> ReadBuffer(rhi::BufferHandle buffer, u64 offset, u64 bytes);
    // The shadows of the last step's sprites, and of the gases: true when there are any.
    bool AddShade(FrameContext& context, const gpu::ParticleConstants& tables);

    rhi::Device& mDevice;
    std::unique_ptr<BodyScene> mBodies;
    ParticleView* mView = nullptr;
    SceneFramePasses* mNext = nullptr;
    const OceanScene* mSea = nullptr;
    ParticleSchedule mSchedule;
    ParticleGasScene mGas;
    ParticleTables mTables;
    std::vector<gpu::ParticleCurveSample> mCurveSamples; // to be uploaded by the next frame (empty: nothing new)
    rhi::BufferHandle mStates;
    rhi::BufferHandle mCounters;
    rhi::BufferHandle mCurves;
    // The shadows' (made when something first casts one): gpu::ParticleShadeData twice, with the gases' and without
    // them; the depths; the deposit's cells.
    rhi::BufferHandle mShade;
    rhi::BufferHandle mShadeTracked;
    rhi::TextureHandle mShadeDepths;
    rhi::BufferHandle mShadeCells;
    bool mShadeStarted = false; // the cells hold what the passes left there
    u32 mEmitters = 0;          // what mCounters and mCurves hold
    u32 mSlots = 0;             // what mStates holds
    struct Readback
    {
        rhi::BufferHandle buffer;
        u64 frame = 0;
        u32 emitters = 0;
        bool bodies = false; // that frame stepped them
        bool gases = false;  // time passed: the gases that did not sleep were counted
    };
    std::vector<Readback> mReadbacks;
    std::vector<u32> mZeros;
    LazyComputePipeline mSpawnPipeline;
    LazyComputePipeline mUpdatePipeline;
    LazyComputePipeline mCollidePipeline;
    LazyComputePipeline mCollideSeaPipeline;
    LazyComputePipeline mDepositPipeline;
    LazyComputePipeline mTransmitPipeline;
    bool mPipelinesLoaded = false;
    bool mPipelinesKnown = false; // whether the driver took what the emitters call for:
    bool mAvailable = true;       // it did (or will: until then)
    bool mNextBuilds = false;     // and what mNext needs
    bool mCollides = false;       // there are sprites that meet the scene's surfaces
    Wind mWind;
    WindClock mClock;
    // For BodyActivity::scattered: the bodies born since it was last set, the seconds since births set it, and after
    // how many of those it is set again (0: it is not).
    u32 mScattered = 0;
    float mFlight = 0.0f;
    float mNextFlight = 0.0f;
    // Those that take off set it too: up to which frame's readback mTakeOffs has counted, how many bodies were born,
    // and how many by the end of each of the last frames.
    TakeOffs mTakeOffs;
    u64 mNoted = 0;
    u64 mBorn = 0;
    std::vector<u64> mBornBy;
    float mTimeStep = 1.0f / 60.0f;
    WorldPosition mOrigin;
    std::function<void()> mTellFilled;
    bool mToldOfShots = false;
    WorldPosition mOriginBefore; // of the last frame's positions
    float3 mShift{};             // and from it to this frame's
    WorldPosition mFirstOrigin;  // where the wind's field is anchored
    bool mStarted = false;
    u64 mFrame = 0;
    // The frame being made.
    bool mBegun = false;
    bool mBodiesStep = false; // its bodies' passes are in
    Imports mImports;
    std::vector<Step> mSteps; // the first mStepCount of them (the rest keep their memory)
    u32 mStepCount = 0;
    ParticleStats mStats;
};

} // namespace air::renderer
