#pragma once

// The fluids' simulation (renderer/Fog.h Fluid, docs/architecture.md §8.39): per fluid a box of cells on the GPU whose
// velocity, density and heat FluidStep.hlsl steps every frame the scene advances (Scene::SetTimeStep), pushed by the
// dynamics' bodies (slots::kDynamicsColliders, in the frames they step); its density, copied into a texture that
// stays, is a medium of the fog (gpu::kFogGrid). It runs among the scene's frame passes, after the others (the
// dynamics', whose colliders it reads).

#include "air/renderer/Fog.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/Scene.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/Wind.h"
#include "air/renderer/shader/FluidShared.h"

#include <array>
#include <memory>
#include <vector>

namespace air::renderer
{

class Terrain;

class FluidScene final : public SceneFramePasses
{
public:
    // `terrain` (may be null): the ground under the boxes, whose cells are walls. `version` is bumped in frames a fluid
    // steps (GpuScene::fluidVersion).
    FluidScene(rhi::Device& device, std::shared_ptr<const Terrain> terrain, u64* version);
    ~FluidScene() override;
    FluidScene(const FluidScene&) = delete;
    FluidScene& operator=(const FluidScene&) = delete;

    // The fluids as the description holds them (its coordinates). One whose box or resolution changed is made again,
    // empty; the others keep their state and take the new parameters.
    void SetFluids(const std::vector<Fluid>& fluids);
    // The scene's other frame passes, which run first.
    void SetNext(SceneFramePasses* next) { mNext = next; }
    void SetWind(const Wind& wind) { mWind = wind; }
    void SetTimeStep(float seconds) { mTimeStep = seconds; }
    // The render origin in the description's coordinates (the colliders are relative to it).
    void SetOrigin(const WorldPosition& origin) { mOrigin = origin; }

    // Fluid i's densities for the fog (R16_FLOAT Texture3D in SRVCompute between frames; invalid: none) and its cells.
    struct Grid
    {
        rhi::TextureHandle density;
        u32 cellsX = 0;
        u32 cellsY = 0;
        u32 cellsZ = 0;
    };
    Grid GetGrid(size_t i) const;
    FluidStats GetStats() const { return mStats; }
    static constexpr u32 kIterations = 24; // Jacobi iterations of the pressure a step

    void AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot) override;

private:
    struct Sim
    {
        Fluid desc;
        u32 cells[3] = {0, 0, 0};
        float cellSize = 1.0f;
        std::array<rhi::TextureHandle, 2> velocity;
        std::array<rhi::TextureHandle, 2> scalars;
        std::array<rhi::TextureHandle, 2> pressure;
        rhi::TextureHandle divergence;
        rhi::TextureHandle curl;
        rhi::TextureHandle density;
        std::vector<float> floor; // per column (x fastest): the ground's height above the box's floor, in cells
        u32 current = 0;          // the velocity and scalars of the last step
        bool started = false;     // made with kFluidInit
    };
    void Make(Sim& sim);
    void Release(Sim& sim);

    rhi::Device& mDevice;
    std::shared_ptr<const Terrain> mTerrain;
    u64* mVersion;
    SceneFramePasses* mNext = nullptr;
    std::vector<std::unique_ptr<Sim>> mSims; // one per SceneDesc::fog.fluids entry (null: disabled)
    Wind mWind;
    float mTimeStep = 0.0f;
    WorldPosition mOrigin;
    LazyComputePipeline mPipeline;
    bool mPipelineLoaded = false;
    FluidStats mStats;
};

} // namespace air::renderer
