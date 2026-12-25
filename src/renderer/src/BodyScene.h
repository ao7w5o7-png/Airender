#pragma once

// The GPU's data and passes of the particles that are bodies (docs/architecture.md §8.44): what a body has besides its
// ParticleState (gpu::BodyPose), the shapes of what they wear, and the step that moves them and writes their instances
// (Particles.Bodies, ParticleBodies.hlsl). ParticleScene owns one when the scene was made with emitters of bodies;
// DynamicScene has it run the step where its own bodies have taken theirs, before the frame's TLAS is built. Internal
// to the renderer.

#include "Bodies.h"
#include "ParticleSchedule.h"
#include "air/rdg/RenderGraph.h"
#include "air/renderer/GpuScene.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/UploadQueue.h"

#include <filesystem>
#include <functional>
#include <span>
#include <vector>

namespace air::renderer
{

// The steps a frame's motion of `seconds` is taken in, of at most 1/240 s each.
u32 DynamicsSubsteps(float seconds);

// What the frame's dynamics hand the bodies' step.
struct BodyInput
{
    rdg::BufferRef instances; // the scene's InstanceData
    rdg::BufferRef descs;     // and regular TLAS instances
    rdg::BufferRef colliders; // the feet and balls after their step
    rdg::BufferRef detailGrid;
    u32 dynamicsData = 0; // the frame's gpu::DynamicsFrame
    u32 dynamicsOffset = 0;
    // Whether they step. Else the frame has nothing for them but the render origin's move by `shift`: the scene they
    // lie on may not be there yet.
    bool steps = true;
    float3 shift{};
    float seconds = 0.0f; // of motion (0: they hold still)
    u32 substeps = 0;     // of a leaf
    float time = 0.0f;
    float bottom = 0.0f;
    u32 frame = 0;
    // Declares what a pass reads that traces the TLAS the frame before built, and the sea.
    std::function<void(rdg::PassBuilder&)> traces;
};

class BodyScene
{
public:
    // `desc`: the scene's, which outlives this; `blocks`: its bodies' instances (AppendBodies). `clustered`: the
    // geometry they rest on has levels of detail.
    BodyScene(rhi::Device& device, const SceneDesc& desc, std::vector<BodyBlock> blocks, bool clustered);
    ~BodyScene();
    BodyScene(const BodyScene&) = delete;
    BodyScene& operator=(const BodyScene&) = delete;

    const std::vector<BodyBlock>& Blocks() const { return mBlocks; }
    std::span<const u32> Capacities() const { return mCapacities; } // of the blocks
    u32 Slots() const { return mSlots; }

    // Every body where it starts: the placed ones where the description put them, the rest unborn. Returns their
    // ParticleStates, in the order of their slots, and has their poses uploaded, into a buffer made anew. `origin`: the
    // render origin, which the GPU's coordinates are relative to. `before`: the poses there were, the caller's to give
    // back.
    std::vector<gpu::ParticleState> Restart(const Particles& particles, const WorldPosition& origin,
                                            UploadQueue& uploads, rhi::BufferHandle& before);
    // The emitters as they are now.
    void SetEmitters(const Particles& particles);

    // Its pipelines, asked for and waited for (they write TLAS instances): false where the driver has not taken both.
    void AskForPipelines(const std::filesystem::path& directory);
    bool WaitForPipelines();
    // Whether every slot has been stepped since the last Restart (which hides what is not born): until then a step
    // takes them all.
    bool Swept() const { return mSwept; }
    // The step of one section of runs. `constants`: the ParticleFrame's; `firstSlot`: of the bodies in the pool;
    // `seconds`: the time that passes in it (BodyInput::seconds: how much of it they move for).
    void AddPass(rdg::RenderGraph& graph, const BodyInput& input, const gpu::BodyConstants& constants,
                 const ParticleSection& section, rdg::BufferRef states, rdg::BufferRef counters, rdg::BufferRef curves);
    // Instead of a step: every body moves with the render origin (BodyInput::shift). `states`: the pool.
    void AddShift(rdg::RenderGraph& graph, const BodyInput& input, rdg::BufferRef states, rhi::BufferHandle pool,
                  u32 firstSlot);
    // Uploads a step's data, for the passes of its sections.
    gpu::BodyConstants MakeConstants(rdg::RenderGraph& graph, const BodyInput& input,
                                     const gpu::ParticleConstants& particles, u32 firstSlot, float seconds, bool last);
    void Import(rdg::RenderGraph& graph); // once a frame, before the passes

    // The clustered geometry the bodies rest on stays fine out of the camera's sight too (BuildDetailGrid): in the
    // cells they set. Its version changes when they set some, so that the cut is made again (none: not valid).
    rhi::BufferHandle DetailGrid() const { return mDetailGrid; }
    void NoteMarks(u32 marks) { mDetailMarked = mDetailMarked || marks > 0; }
    u64 DetailVersion(u64 frame);

    rhi::BufferHandle Poses() const { return mPoses; } // (between frames in SRVCompute)

private:
    rhi::Device& mDevice;
    const SceneDesc& mDesc;
    std::vector<BodyBlock> mBlocks;
    std::vector<u32> mCapacities;
    std::vector<u32> mFirstShapes; // of the blocks
    std::vector<u32> mShapeOf;     // of the placed bodies, block after block: the index of its mesh's shape
    std::vector<gpu::BodyEmitterData> mEmitters;
    u32 mSlots = 0;
    rhi::BufferHandle mPoses;
    rhi::BufferHandle mShapes;
    rhi::BufferHandle mDetailGrid;
    rdg::BufferRef mPosesRef;
    rdg::BufferRef mShapesRef;
    LazyComputePipeline mPipeline;
    LazyComputePipeline mShiftPipeline;
    bool mSwept = false;
    // At most every kDetailFrames frames a new version: each builds every clustered instance's BLAS again.
    u64 mDetailVersion = 1;
    u64 mDetailVersionFrame = 0;
    bool mDetailMarked = false; // cells were set since the version changed
};

} // namespace air::renderer
