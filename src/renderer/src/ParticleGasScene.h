#pragma once

// The simulation of the particles' gas volumes (renderer/Particles.h ParticleGas, docs/architecture.md §8.39): per gas
// a box of cells on the GPU whose velocity, density and heat ParticleGasStep.hlsl steps, fed by the particles in it
// (ParticleGasFeed.hlsl), pushed by the dynamics' bodies. Its velocity carries particles, its density, copied into a
// texture that stays, is a medium of the fog (gpu::kFogGrid). ParticleScene owns it and calls it in every step of its
// own: Plan() before its tables go to the GPU, AddPasses() after the particles took their step.
//
// A gas sleeps, and costs nothing, while no particle feeds it and nothing can be seen of it: its counts on the GPU,
// read back a few frames later, tell when the last of it is gone.

#include "ParticleSchedule.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Wind.h"
#include "air/renderer/shader/ParticleGasShared.h"

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace air::renderer
{

class Terrain;

class ParticleGasScene
{
public:
    // `terrain` (may be null): the ground under the boxes, whose cells are walls. `version` is bumped in frames a gas
    // steps (GpuScene::gasVersion).
    ParticleGasScene(rhi::Device& device, std::shared_ptr<const Terrain> terrain, u64* version);
    ~ParticleGasScene();
    ParticleGasScene(const ParticleGasScene&) = delete;
    ParticleGasScene& operator=(const ParticleGasScene&) = delete;

    // The gases as the description holds them (its coordinates). One whose box or resolution changed is made again,
    // empty; the others keep their state and take the new parameters.
    void SetGases(const std::vector<ParticleGas>& gases);
    void SetWind(const Wind& wind) { mWind = wind; }
    bool Any() const;    // one is there (enabled)
    bool Starts() const; // one has not begun yet: it needs a step, if one of no seconds
    // Gas i's densities for the fog (R16_FLOAT Texture3D in SRVCompute between frames; invalid: there is nothing in
    // it).
    rhi::TextureHandle GetDensity(size_t i) const;
    u32 Filled() const; // bit i: gas i has some
    // Something moves in it that particles on their way through it have to feel.
    bool Flows(size_t i) const { return i < mSims.size() && mSims[i] && mSims[i]->started && !mSims[i]->asleep; }
    bool Shades() const; // there is something in one of them that stands in the sun's light

    // Before Begin, every frame: with a gas its pipelines are asked for, then waited for. What a refused one should
    // have written into a gas's textures is whatever their memory held: without one of them no gas moves (Plan), and
    // one that has not begun has nothing in it (Filled). So too where the particles do not step (`steps`).
    void AskForPipelines(const std::filesystem::path& shaderRoot);
    void WaitForPipelines(bool steps);
    // A frame begins (its number, ascending). The render origin in the description's coordinates.
    void Begin(u64 frame, const WorldPosition& origin);
    // What the gases held at the end of an earlier frame, one that took a step of some seconds: gpu::kGasCounts words
    // for each.
    void TakeCounts(u64 frame, std::span<const u32> counts);

    struct Step
    {
        float seconds = 0.0f;
        u32 fed = 0;     // bit i: particles bring something into gas i,
        u32 carried = 0; // living ones ride on it
        std::optional<rdg::BufferRef> colliders;
        u32 colliderCount = 0;
        bool last = true; // the frame's own step (false: one of a warm-up, which only gases that are fed take part in)
    };
    // All of them as the particles' shaders read them in a frame that does not step them.
    void Describe(std::vector<gpu::ParticleGasData>& table) const;
    // Which gases take this step, and all of them as the particles' shaders read them in it.
    void Plan(rdg::RenderGraph& graph, const Step& step, std::vector<gpu::ParticleGasData>& table);
    // Declares the flows of the table a pass reads.
    void ReadFlows(rdg::PassBuilder& builder) const;

    struct Particles
    {
        gpu::ParticleConstants constants; // the step's tables
        ParticleSection smoking;          // the runs that bring something
        rdg::BufferRef states;
        rdg::BufferRef curves;
        rdg::BufferRef counters;
        rhi::BindlessIndex statesSrv = rhi::kInvalidBindless;
        u32 countOffset = 0; // bytes: where the gases' counts are in `counters`, zeros before the frame's last step
    };
    // What the particles bring, then the gases' steps.
    void AddPasses(rdg::RenderGraph& graph, const Particles& particles);

    void AddStats(ParticleStats& stats) const;
    static constexpr u32 kIterations = 6; // red-black sweeps per step

private:
    struct Sim
    {
        ParticleGas desc;
        u32 cells[3] = {0, 0, 0};
        float cellSize = 1.0f;
        std::array<rhi::TextureHandle, 2> velocity;
        std::array<rhi::TextureHandle, 2> scalars;
        rhi::TextureHandle pressure;
        rhi::TextureHandle density;
        rhi::TextureHandle ground; // per column (x fastest): the ground's height above the box's floor, in cells
        u32 velocityIndex = 0;
        u32 scalarIndex = 0;
        bool started = false; // made with kGasInit
        u32 seed = 0;         // another every step
        bool asleep = false;  // empty (kGasInit again) and not stepped
        u64 filledAt = 0;     // the last frame something came into it (0: nothing ever has)
        u64 countedAt = 0;    // the frame its counts are of (or that emptied it)
        float smoke = 0.0f;   // they say: the sum of its densities,
        float heat = 0.0f;    // of its heat,
        float densest = 0.0f; // its largest density,
        float fastest = 0.0f; // and its largest difference from the wind, m/s
        u32 steps = 0;        // this frame's so far
        u64 importedAt = 0;   // the frame its textures' places in the graph are of,
        u64 writtenAt = 0;    // and the last that wrote its density
        rdg::TextureRef velocityRefs[2];
        rdg::TextureRef scalarRefs[2];
        rdg::TextureRef pressureRef;
        rdg::TextureRef densityRef;
        // Of the step planned last:
        bool init = false;
        bool runs = false;
        u32 fedOffset = gpu::kParticleNone;     // bytes: its cells' in the fed buffer
        rdg::UploadAllocator::Allocation frame; // gpu::GasFrame
    };
    void Make(Sim& sim);
    void Release(Sim& sim);
    void Import(rdg::RenderGraph& graph, Sim& sim) const;
    // There is something in it to simulate in the step being planned (`carried`: for particles that ride on it).
    bool Wakes(const Sim& sim, bool carried) const;
    bool Filled(const Sim& sim) const;   // something came into it and may be there still
    float3 Corner(const Sim& sim) const; // of its box, the lowest, relative to the render origin
    void WriteFrame(rdg::RenderGraph& graph, const Particles& particles, Sim& sim, u32 index) const;
    void AddFeeding(rdg::RenderGraph& graph, const Particles& particles);
    void AddSteps(rdg::RenderGraph& graph, const Particles& particles, Sim& sim);

    rhi::Device& mDevice;
    std::shared_ptr<const Terrain> mTerrain;
    u64* mVersion;
    std::vector<std::unique_ptr<Sim>> mSims; // one per ParticleGas of the description (null: disabled)
    Wind mWind;
    WorldPosition mOrigin;
    u64 mFrame = 0;
    Step mStep;          // the one planned last,
    u32 mSubsteps = 0;   // what it is cut into,
    u32 mFedBytes = 0;   // and the size of its fed buffer
    rdg::BufferRef mFed; // (invalid: nothing is fed)
    LazyComputePipeline mAdvectPipeline;
    LazyComputePipeline mStepPipeline;
    LazyComputePipeline mFeedPipeline;
    bool mPipelinesLoaded = false;
    bool mPipelinesKnown = false; // whether the driver took them:
    bool mTaken = true;           // it did (or will: until then)
    bool mBegins = true;          // and a gas that has not begun will
};

} // namespace air::renderer
