#pragma once

#include "air/rdg/RenderGraph.h"
#include "air/renderer/Scene.h"
#include "air/renderer/ShaderLoader.h"

namespace air::renderer
{

// Scene owns the buffers. DynamicScene records the passes between tracing last frame's TLAS
// (for the simulation) and publishing the new one.
class FigureScene
{
public:
    explicit FigureScene(Scene& owner);
    ~FigureScene();
    void BuildInitial(rhi::CommandList& cmd);
    void Bind(u32 instance, gpu::InstanceData& data, rhi::TlasInstance& tlas) const;
    void SetRebuildPolicy(float distance, u32 triangles)
    {
        mSettings.rebuildDistance = distance;
        mSettings.rebuildTriangles = triangles;
    }
    // Moves the other parts of a figure and what it carries to where its first instance is now: that figure, or null
    // for any other instance.
    const Figure* Move(u32 instance, bool atOnce = false); // `atOnce`: nobody saw it on the way
    void SetTime(u32 figure, float seconds);
    bool SetPose(u32 figure, std::span<const gpu::JointMatrix> model);
    bool Prepare(FrameContext& context, const std::filesystem::path& shaderRoot);
    std::span<const u32> Posed() const { return mUpdates; } // the figures that Prepare gave another pose
    void AddPasses(FrameContext& context, rdg::BufferRef token);
    float PreviousIndex(u32 instance) const;
    // Around a skinned instance's triangles as it is posed, in its coordinates (GpuScene::posedInstances).
    const hlsl::float4& PosedSphere(u32 instance) const;
    const FigureStats& Stats() const { return mStats; }

private:
    // A character's material parts can all share one skin. Keep one history and one
    // pair of frame uploads per distinct skin, independent of the number of draws.
    struct Palette
    {
        u32 skin;
        std::vector<gpu::JointMatrix> matrices;
        u32 srv = 0;
        u32 previousOffset = 0;
        u32 currentOffset = 0;
    };
    // A length of a leg, from a joint to the next: what presses the plants on the ground (GpuScene::pressers).
    struct Limb
    {
        u32 from = 0;
        u32 to = 0;
        float radius = 0.0f;
    };
    struct Rig
    {
        FigurePose pose;
        gpu::JointMatrix base;
        std::vector<gpu::JointMatrix> model;
        std::vector<gpu::JointMatrix> built;
        std::vector<Palette> palettes;
        u32 firstPart = 0;
        u32 triangles = 0;
        float extent = 0.0f;
        float distance = 0.0f;
        std::vector<Limb> limbs;
        std::vector<float3> limbsBefore; // the lower end of each, the frame before (the description's coordinates)
        bool supplied = false;
        bool dirty = true;
        bool changed = false;
        bool rebuild = false;
    };
    struct Part
    {
        u32 rig;
        u32 mesh;
        rhi::BufferHandle vertices;
        rhi::BufferHandle previous;
        rhi::BlasBuild build;
        u32 palette = 0;
        std::vector<float> reach; // JointReach: what bounds its poses (GpuScene::posedInstances)
        gpu::SkinningConstants constants{};
        rdg::BufferRef output;
        rdg::BufferRef history;
    };
    struct Source
    {
        rhi::BufferHandle influences;
        rdg::BufferRef rest;
        rdg::BufferRef weights;
        rdg::BufferRef indices;
    };
    void Evaluate(u32 figure);
    void FindLimbs(u32 figure);
    void AddPressers(const FrameContext& context);
    void BoundParts(u32 figure);
    void CreatePart(u32 figure, u32 instance, u64& scratchSize);

    Scene& mOwner;
    rhi::Device& mDevice;
    std::vector<Rig> mRigs;
    std::vector<Part> mParts;
    std::vector<Source> mSources;
    std::vector<u32> mSkinnedMeshes;
    std::vector<u32> mByInstance;
    std::vector<u32> mUpdates;
    std::vector<rhi::BlasBuild> mBuilds;
    rhi::BufferHandle mScratch;
    LazyComputePipeline mSkin;
    bool mLoaded = false;
    FigureStats mStats;
    FigureSettings mSettings;
};
} // namespace air::renderer
