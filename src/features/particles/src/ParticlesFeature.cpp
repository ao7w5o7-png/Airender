// Particles feature: the scene's particles (renderer::Particles) that are drawn as sprites, after the denoiser and the
// upscaler, at the output resolution (ParticleDrawShared.h, docs/architecture.md §8.44). They are lit by the sun, the
// sky and the scene's lights, and blended by the depths they fill, whatever order they come in.
// Put it after the denoiser / upscaler and before the exposure: raytracing,dlss,particles,exposure,tonemap.

#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/ShaderLoader.h"
#include "air/renderer/shader/ParticleShared.h"

#include "ParticleDrawShared.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace air::particles::gpu
{
#include "ParticleCrowd.hlsli"
} // namespace air::particles::gpu

namespace air::particles
{
namespace
{

using rhi::Access;
using rhi::BufferUsage;
using rhi::TextureUsage;
namespace slots = renderer::slots;

// Splats at most: a dispatch is no more than 65,535 groups of 64 wide.
constexpr u32 kMostSplats = 65535 * 64;
// Entries of the smallest tiles a splat may take, on average, on top of what the tiles have room for: however many
// small ones there are, all are drawn.
constexpr u32 kSplatEntries = 4;
static_assert(gpu::kCrowdWords * 32 == air::gpu::kMaxParticleEmitters);
constexpr u64 kMostWords = 1ull << 28; // of a list

// What a pass finds under one of its constants.
struct Binding
{
    hlsl::uint gpu::ParticleDrawConstants::*index = nullptr;
    rdg::BufferRef buffer;
    rdg::TextureRef texture;
    bool write = false;
};

Binding Reads(hlsl::uint gpu::ParticleDrawConstants::*index, rdg::BufferRef buffer)
{
    return {.index = index, .buffer = buffer};
}

Binding Reads(hlsl::uint gpu::ParticleDrawConstants::*index, rdg::TextureRef texture)
{
    return {.index = index, .texture = texture};
}

Binding Writes(hlsl::uint gpu::ParticleDrawConstants::*index, rdg::BufferRef buffer)
{
    return {.index = index, .buffer = buffer, .write = true};
}

Binding Writes(hlsl::uint gpu::ParticleDrawConstants::*index, rdg::TextureRef texture)
{
    return {.index = index, .texture = texture, .write = true};
}

// The thread groups of a pass: so many, or as many as `args` says at `offset`.
struct Groups
{
    u32 x = 0;
    u32 y = 1;
    u32 z = 1;
    rdg::BufferRef args;
    u64 offset = 0;
};

class ParticlesFeature final : public renderer::RenderFeature
{
public:
    ParticlesFeature()
    {
        mParameters.Add("enabled", &mEnabled, "Draw the scene's particles");
        mParameters.Add("maxSplats", &mMaxSplats,
                        "Particles drawn at once at most: of more that the camera sees, as many are drawn for all",
                        1024u, kMostSplats);
        mParameters.Add("tileSplats", &mTileSplats,
                        "Particles drawn before a pixel at most, on average over the frame, those that hide each other "
                        "not counted: of more, as many are drawn for all, the fewer the larger they are",
                        16u, 1u << 14);
        mParameters.Add("lightBudget", &mLightBudget,
                        "Particles whose light is looked for with new rays in a frame; more of them take turns", 256u,
                        1u << 22);
        mParameters.Add("groundAlbedo", &mGroundAlbedo, "Albedo of the ground beyond the scene, which lights them",
                        0.0f, 1.0f);
        mParameters.Add(
            "view", &mView,
            "0 the particles; 1 how many of them a pixel goes through (red: 128); 2 how many its tiles hold", 0u, 2u);
    }

    ~ParticlesFeature() override
    {
        if (!mDevice)
        {
            return;
        }
        for (renderer::LazyComputePipeline* p : Pipelines())
        {
            p->Destroy(*mDevice);
        }
        if (mLight.IsValid())
        {
            mDevice->DestroyBuffer(mLight);
        }
        for (rhi::TextureHandle t : {mNoise, mFolds, mKeptDepth, mEdges[0], mEdges[1]})
        {
            if (t.IsValid())
            {
                mDevice->DestroyTexture(t);
            }
        }
    }

    bool Initialize(const renderer::FeatureInitContext& context) override
    {
        mDevice = &context.device;
        static constexpr const char* kStems[] = {"Noise.cs", "Clear.cs", "TileDepth.cs", "Project.cs",
                                                 "Lists.cs", "Light.cs", "Bin.cs",       "Sort.cs",
                                                 "Soft.cs",  "Plain.cs", "Rich.cs"};
        const auto pipelines = Pipelines();
        for (size_t i = 0; i < pipelines.size(); ++i)
        {
            const std::string stem = kStems[i];
            pipelines[i]->Load(*mDevice, context.shaderDir, stem, "Particles." + stem.substr(0, stem.find('.')),
                               sizeof(gpu::ParticleDrawConstants));
            if (!pipelines[i]->IsAvailable())
            {
                AIR_LOG(Error, "Particles", "the compiled shader {} is missing from {}", stem,
                        context.shaderDir.string());
                return false;
            }
        }
        const auto volume = [this](const char* name)
        {
            return mDevice->CreateTexture({.dimension = rhi::TextureDimension::Tex3D,
                                           .format = rhi::Format::RGBA8_UNORM,
                                           .width = gpu::kPuffNoise,
                                           .height = gpu::kPuffNoise,
                                           .depthOrArraySize = gpu::kPuffNoise,
                                           .mipLevels = gpu::kPuffNoiseMips,
                                           .usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess,
                                           .debugName = name});
        };
        mNoise = volume("Particles.Noise");
        mFolds = volume("Particles.Folds");
        return mNoise.IsValid() && mFolds.IsValid();
    }

    // (Of a scene without particles nothing is asked for: RaytracingFeature.)
    std::vector<std::string_view> ConsumedSlots() const override
    {
        return mEnabled ? std::vector<std::string_view>{slots::kParticleStates, slots::kFogVolume}
                        : std::vector<std::string_view>{};
    }

    json::Value GetStatus() const override
    {
        json::Value status = json::Value::MakeObject();
        status["drawn"] = mDrawn; // the slots of its pool that may hold a living one
        status["splatCapacity"] = mSplatCapacity;
        status["crowds"] = mCrowdCount; // emitters that are thinned out for that
        return status;
    }

    void AddPasses(renderer::FrameContext& context) override
    {
        AIR_PROFILE_SCOPE("Particles.Draw");
        const renderer::GpuScene& scene = context.scene;
        const renderer::Blackboard& bb = context.blackboard;
        mDrawn = 0;
        mSplatCapacity = 0;
        mCrowdCount = 0;
        const bool last = std::exchange(mDrewLast, false); // the frame before this one has edges to go on from
        const std::optional<rdg::BufferRef> states = bb.FindBuffer(slots::kParticleStates);
        if (!mEnabled || bb.GetValue(slots::kOutputIsDisplay) != 0.0 || bb.GetValue(slots::kFrameIsView) != 0.0 ||
            bb.GetValue(slots::kFurnace) != 0.0)
        {
            return;
        }
        // (An accumulated image's is kept before there is anything to draw, too: what is born once it is complete finds
        // no other.)
        const bool draws = scene.particles.runCount > 0 && states;
        const bool may = bb.GetValue(slots::kRealTime) == 0.0 && !scene.desc->particles.emitters.empty();
        const std::optional<rdg::TextureRef> viewDepth = draws || may ? SceneDepth(context) : std::nullopt;
        if (!draws || !viewDepth || !CreatePipelines())
        {
            return;
        }
        rdg::RenderGraph& graph = context.graph;
        mDrawn = scene.particles.particles;

        const renderer::Camera& camera = context.camera;
        const std::optional<rdg::TextureRef> motion = bb.FindTexture(slots::kMotionVectors);
        // (Without motion vectors the last frame's edges are where they were only if the camera stood still.)
        const bool still = camera == mPreviousCamera && scene.origin == mPreviousOrigin;
        const bool edgesKept = last && bb.GetValue(slots::kHistoryReset) == 0.0 && (motion || still);
        gpu::ParticleDrawFrame frame = MakeFrame(context);
        // (Up to maxSplats the room grows with them: only near that some are left out.)
        PickCrowds(scene, u32(gpu::MostSeen(mMaxSplats)));
        frame.edgeSamples = bb.GetValue(slots::kRealTime) != 0.0 ? 8.0f : 32.0f;
        frame.flags |= bb.FindTexture(slots::kViewDepth) ? 0u : gpu::kDrawKept;
        PickLights(context, camera);
        const u64 lightBytes = mLights.size() * sizeof(air::gpu::LightGroup);
        mFrameBytes.resize(sizeof(frame) + sizeof(mCrowds) + lightBytes);
        std::memcpy(mFrameBytes.data(), &frame, sizeof(frame));
        std::memcpy(mFrameBytes.data() + sizeof(frame), mCrowds.data(), sizeof(mCrowds));
        reinterpret_cast<gpu::ParticleDrawFrame*>(mFrameBytes.data())->lightCount = u32(mLights.size());
        if (lightBytes > 0)
        {
            std::memcpy(mFrameBytes.data() + sizeof(frame) + sizeof(mCrowds), mLights.data(), lightBytes);
        }
        const rdg::BufferRef data = graph.UploadBuffer(
            {.size = mFrameBytes.size(), .usage = BufferUsage::ShaderResource, .debugName = "Particles.Frame"},
            mFrameBytes.data(), mFrameBytes.size());

        const auto make = [&](u64 count, u32 stride, const char* name, BufferUsage more = BufferUsage::None)
        {
            return graph.CreateBuffer({.size = count * std::max(stride, 4u),
                                       .stride = stride,
                                       .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | more,
                                       .debugName = name});
        };
        const u32 smallTiles = frame.tilesX[0] * frame.tilesY[0];
        const rdg::BufferRef splats = make(frame.splatCapacity, sizeof(gpu::ParticleSplat), "Particles.Splats");
        const rdg::BufferRef tiles = make(frame.tileCount + 1, sizeof(gpu::ParticleTile), "Particles.Tiles");
        const rdg::BufferRef list = make(frame.listCapacity, sizeof(u32), "Particles.List");
        const rdg::BufferRef occupied = make(smallTiles, sizeof(u32), "Particles.Occupied");
        const rdg::BufferRef counters =
            make(gpu::kCounterWords, 0, "Particles.DrawCounters", BufferUsage::Indirect); // raw
        const rdg::BufferRef stages =
            make(gpu::kStages * (gpu::kStageWords + smallTiles), 0, "Particles.Stages", BufferUsage::Indirect); // raw
        const u32 emitters = u32(scene.desc->particles.emitters.size());
        const rdg::BufferRef pictures = make(emitters, sizeof(gpu::SplatPicture), "Particles.Pictures");
        const rdg::BufferRef light = graph.ImportBuffer(mLight, mLightAccess, Access::UAVCompute);
        mLightAccess = Access::UAVCompute;
        const rdg::TextureRef noise = graph.ImportTexture(mNoise, mNoiseAccess, Access::SRVCompute);
        const rdg::TextureRef folds = graph.ImportTexture(mFolds, mNoiseAccess, Access::SRVCompute);
        const rdg::TextureRef output = context.output;
        MakeEdges(context.width, context.height);
        const u32 now = mFrame & 1u;
        const rdg::TextureRef edges = graph.ImportTexture(mEdges[now], mEdgesAccess[now], Access::UAVCompute);
        mEdgesAccess[now] = Access::UAVCompute;
        rdg::TextureRef edgesBefore;
        if (edgesKept)
        {
            edgesBefore = graph.ImportTexture(mEdges[now ^ 1u], mEdgesAccess[now ^ 1u], Access::SRVCompute);
            mEdgesAccess[now ^ 1u] = Access::SRVCompute;
        }
        if (!mNoiseMade)
        {
            AddNoise(graph, noise, folds);
        }
        mNoiseAccess = Access::SRVCompute;

        using C = gpu::ParticleDrawConstants;
        const u32 clears = std::max({frame.tileCount + 1, gpu::kCounterWords, emitters});
        Pass(graph, mClear, "Particles.Clear", {.x = (clears + 63) / 64},
             {Reads(&C::frameData, data), Writes(&C::tiles, tiles), Writes(&C::counters, counters),
              Writes(&C::pictures, pictures), Writes(&C::stages, stages)});
        Pass(graph, mTileDepth, "Particles.TileDepth", {.x = (frame.tilesX[0] + 7) / 8, .y = (frame.tilesY[0] + 7) / 8},
             {Reads(&C::frameData, data), Reads(&C::viewDepth, *viewDepth), Writes(&C::tiles, tiles),
              Writes(&C::edges, edges)});
        const Groups perSlot{.x = std::min(frame.groups, air::gpu::kParticleGroupsWide),
                             .y = (frame.groups + air::gpu::kParticleGroupsWide - 1) / air::gpu::kParticleGroupsWide};
        const rdg::BufferRef curves = bb.FindBuffer(slots::kParticleCurves).value_or(rdg::BufferRef{});
        const auto project = [&](const char* name, u32 counts)
        {
            Pass(graph, mProject, name, perSlot,
                 {Reads(&C::frameData, data), Reads(&C::states, *states), Writes(&C::tiles, tiles),
                  Writes(&C::counters, counters), Writes(&C::splats, splats), Reads(nullptr, curves)},
                 counts);
        };
        if (mCrowdCount > 0)
        {
            project("Particles.Count", 1);
        }
        project("Particles.Project", 0);
        const Groups perSplat{.args = counters, .offset = gpu::kCounterSplatArgs * 4};
        const std::optional<rdg::BufferRef> tlasBuilt = bb.FindBuffer(slots::kSceneTlasBuilt);
        const std::optional<rdg::TextureRef> fog = bb.FindTexture(slots::kFogVolume);
        const std::optional<rdg::TextureRef> sunAtlas = bb.FindTexture(slots::kSunShadowAtlas);
        const std::optional<rdg::BufferRef> sunState = bb.FindBuffer(slots::kSunShadowState);
        const std::optional<rdg::TextureRef> cloudShadow = bb.FindTexture(slots::kCloudShadowMap);
        const std::optional<rdg::TextureRef> cloudSky = bb.FindTexture(slots::kCloudSkyMap);
        Pass(graph, mLighting, "Particles.Light", perSplat,
             {Reads(&C::frameData, data), Reads(&C::states, *states), Writes(&C::splats, splats),
              Reads(&C::counters, counters), Writes(&C::tiles, tiles), Writes(&C::light, light),
              Reads(&C::viewDepth, *viewDepth), Reads(&C::output, output),
              Reads(&C::fogVolume, fog.value_or(rdg::TextureRef{})),
              Reads(nullptr, tlasBuilt.value_or(rdg::BufferRef{})),
              Reads(nullptr, sunAtlas.value_or(rdg::TextureRef{})), Reads(nullptr, sunState.value_or(rdg::BufferRef{})),
              Reads(nullptr, cloudShadow.value_or(rdg::TextureRef{})),
              Reads(nullptr, cloudSky.value_or(rdg::TextureRef{}))});
        Pass(graph, mLists, "Particles.Lists", {.x = (frame.tileCount + 63) / 64},
             {Reads(&C::frameData, data), Writes(&C::tiles, tiles), Writes(&C::counters, counters),
              Writes(&C::occupied, occupied)});
        Pass(graph, mBin, "Particles.Bin", perSplat,
             {Reads(&C::frameData, data), Reads(&C::splats, splats), Reads(&C::counters, counters),
              Writes(&C::tiles, tiles), Writes(&C::list, list)});
        const rdg::BufferRef sorted = make(frame.sortedCapacity, sizeof(u32), "Particles.Sorted");
        const rdg::BufferRef sortedTiles = make(smallTiles, sizeof(gpu::SortedTile), "Particles.SortedTiles");
        const rdg::BufferRef notes =
            make(smallTiles * (gpu::kNodes + gpu::kDepthNotes), 2 * sizeof(u32), "Particles.Notes");
        const Groups perTile{.args = counters, .offset = gpu::kCounterTileArgs * 4};
        Pass(graph, mSort, "Particles.Sort", perTile,
             {Reads(&C::frameData, data), Reads(&C::counters, counters), Reads(&C::occupied, occupied),
              Writes(&C::tiles, tiles), Reads(&C::splats, splats), Reads(&C::list, list),
              Reads(&C::viewDepth, *viewDepth), Writes(&C::sorted, sorted), Writes(&C::sortedTiles, sortedTiles),
              Writes(&C::stages, stages)});
        const auto ofStage = [&](u32 stage)
        { return Groups{.args = stages, .offset = u64(stage) * gpu::kStageWords * 4}; };
        Pass(graph, mSoft, "Particles.Soft", ofStage(gpu::kStageSoft),
             {Reads(&C::frameData, data), Reads(&C::stages, stages), Reads(&C::occupied, occupied),
              Reads(&C::splats, splats), Reads(&C::folds, folds), Reads(&C::sorted, sorted),
              Reads(&C::sortedTiles, sortedTiles), Writes(&C::notes, notes)});
        Pass(graph, mPlain, "Particles.Plain", ofStage(gpu::kStagePlain),
             {Reads(&C::frameData, data), Reads(&C::stages, stages), Reads(&C::occupied, occupied),
              Reads(&C::splats, splats), Reads(&C::viewDepth, *viewDepth), Reads(&C::sorted, sorted),
              Reads(&C::sortedTiles, sortedTiles), Reads(&C::notes, notes), Writes(&C::output, output),
              Writes(&C::edges, edges), Reads(&C::edgesBefore, edgesBefore),
              Reads(&C::motion, motion.value_or(rdg::TextureRef{}))});
        Pass(graph, mRich, "Particles.Rich", ofStage(gpu::kStageRich),
             {Reads(&C::frameData, data), Reads(&C::stages, stages), Reads(&C::occupied, occupied),
              Reads(&C::splats, splats), Reads(&C::pictures, pictures), Reads(&C::viewDepth, *viewDepth),
              Reads(&C::noise, noise), Reads(&C::sorted, sorted), Reads(&C::sortedTiles, sortedTiles),
              Reads(&C::notes, notes), Writes(&C::output, output), Writes(&C::edges, edges),
              Reads(&C::edgesBefore, edgesBefore), Reads(&C::motion, motion.value_or(rdg::TextureRef{}))});
        ++mFrame;
        mDrewLast = true;
    }

private:
    std::array<renderer::LazyComputePipeline*, 11> Pipelines()
    {
        return {&mNoiseMaker, &mClear, &mTileDepth, &mProject, &mLists, &mLighting,
                &mBin,        &mSort,  &mSoft,      &mPlain,   &mRich};
    }

    // Asks for all of them side by side, then waits: the passes run as many groups as those before them counted, in
    // memory of the graph that holds anything until Particles.Clear has run. Without one of them nothing is drawn.
    bool CreatePipelines()
    {
        if (!mTaken)
        {
            const auto pipelines = Pipelines();
            std::ranges::for_each(pipelines, [this](renderer::LazyComputePipeline* p) { p->Get(*mDevice); });
            mTaken = std::ranges::all_of(pipelines,
                                         [this](renderer::LazyComputePipeline* p) { return p->Create(*mDevice); });
            if (!*mTaken)
            {
                AIR_LOG(Error, "Particles", "the driver refused a pipeline that draws the particles: none are drawn");
            }
        }
        return *mTaken;
    }

    static constexpr size_t kBindings = 14;

    // A compute pass whose constants hold what it reads and writes, and `mip`.
    void Pass(rdg::RenderGraph& graph, renderer::LazyComputePipeline& lazy, const char* name, const Groups& groups,
              std::initializer_list<Binding> bindings, u32 mip = 0)
    {
        const rhi::PipelineHandle pipeline = lazy.Get(*mDevice);
        std::array<Binding, kBindings> bound{};
        u32 count = 0;
        for (const Binding& b : bindings)
        {
            if (b.buffer.IsValid() || b.texture.IsValid())
            {
                AIR_CHECK(count < kBindings, "{} binds more than {} resources", name, kBindings);
                bound[count++] = b;
            }
        }
        graph.AddPass(
            name, rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                for (u32 i = 0; i < count; ++i)
                {
                    const Binding& use = bound[i];
                    const auto declare = [&](auto resource)
                    {
                        if (use.write)
                        {
                            b.Write(resource, Access::UAVCompute);
                        }
                        else
                        {
                            b.Read(resource, Access::SRVCompute);
                        }
                    };
                    use.buffer.IsValid() ? declare(use.buffer) : declare(use.texture);
                }
                if (groups.args.IsValid())
                {
                    b.Read(groups.args, Access::IndirectArgs);
                }
            },
            [pipeline, bound, count, groups, mip](rdg::PassContext& ctx)
            {
                gpu::ParticleDrawConstants constants{};
                constants.mip = mip;
                constants.motion = air::gpu::kInvalidIndex;
                constants.edgesBefore = air::gpu::kInvalidIndex;
                for (u32 i = 0; i < count; ++i)
                {
                    const Binding& use = bound[i];
                    if (use.index)
                    {
                        const auto index = [&](auto resource)
                        { return use.write ? ctx.UAV(resource) : ctx.SRV(resource); };
                        constants.*use.index = use.buffer.IsValid() ? index(use.buffer) : index(use.texture);
                    }
                }
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&constants, sizeof(constants));
                if (groups.args.IsValid())
                {
                    ctx.cmd.DispatchIndirect(ctx.Get(groups.args), groups.offset);
                }
                else
                {
                    ctx.cmd.Dispatch(groups.x, groups.y, groups.z);
                }
            });
    }

    // The flames' and the puffs' noise, all its levels, once.
    void AddNoise(rdg::RenderGraph& graph, rdg::TextureRef noise, rdg::TextureRef folds)
    {
        mNoiseMade = true;
        graph.AddPass(
            "Particles.Noise", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Write(noise, Access::UAVCompute);
                b.Write(folds, Access::UAVCompute);
            },
            [noise, folds, pipeline = mNoiseMaker.Get(*mDevice)](rdg::PassContext& ctx)
            {
                ctx.cmd.SetPipeline(pipeline);
                for (u32 mip = 0; mip < gpu::kPuffNoiseMips; ++mip)
                {
                    gpu::ParticleDrawConstants constants{};
                    constants.mip = mip;
                    constants.noise = ctx.device.GetBindlessUAV(ctx.Get(noise), mip);
                    constants.folds = ctx.device.GetBindlessUAV(ctx.Get(folds), mip);
                    ctx.cmd.PushConstants(&constants, sizeof(constants));
                    const u32 groups = (gpu::kPuffNoise >> mip) / 4;
                    ctx.cmd.Dispatch(groups, groups, groups);
                }
            });
    }

    void MakeEdges(u32 width, u32 height)
    {
        for (u32 i = 0; i < 2 && !mEdges[i].IsValid(); ++i)
        {
            mEdges[i] = mDevice->CreateTexture({.format = rhi::Format::RG8_UNORM,
                                                .width = width,
                                                .height = height,
                                                .usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess,
                                                .debugName = i == 0 ? "Particles.Edges[0]" : "Particles.Edges[1]"});
            AIR_CHECK(mEdges[i].IsValid(), "out of video memory for the edges the particles are drawn behind");
        }
    }

    // How far the scene is in every pixel. A path traced image that is complete traces nothing any more and gives no
    // guides: the last ones it gave are kept for it, as long as the camera and what it sees stay where they are.
    std::optional<rdg::TextureRef> SceneDepth(renderer::FrameContext& context)
    {
        rdg::RenderGraph& graph = context.graph;
        const renderer::Blackboard& bb = context.blackboard;
        const std::optional<rdg::TextureRef> depth = bb.FindTexture(slots::kViewDepth);
        const KeptFor now{.camera = context.camera,
                          .origin = context.scene.origin,
                          .geometry = context.scene.geometryVersion,
                          .motion = context.scene.motionVersion};
        if (bb.GetValue(slots::kRealTime) != 0.0)
        {
            if (mKeptDepth.IsValid())
            {
                mDevice->DestroyTexture(mKeptDepth);
                mKeptDepth = {};
            }
            return depth;
        }
        if (!depth)
        {
            if (!mKeptDepth.IsValid() || !(mKeptFor == now))
            {
                return {};
            }
            const rdg::TextureRef kept = graph.ImportTexture(mKeptDepth, mKeptAccess, Access::SRVCompute);
            mKeptAccess = Access::SRVCompute;
            return kept;
        }
        const u32 width = context.renderWidth;
        const u32 height = context.renderHeight;
        if (mKeptDepth.IsValid() && (mKeptWidth != width || mKeptHeight != height))
        {
            mDevice->DestroyTexture(mKeptDepth);
            mKeptDepth = {};
        }
        if (!mKeptDepth.IsValid())
        {
            mKeptDepth = mDevice->CreateTexture({.format = rhi::Format::R32_FLOAT,
                                                 .width = width,
                                                 .height = height,
                                                 .usage = TextureUsage::ShaderResource | TextureUsage::CopyDst,
                                                 .debugName = "Particles.SceneDepth"});
            AIR_CHECK(mKeptDepth.IsValid(), "out of video memory for the particles' view depth");
            mKeptAccess = Access::None;
            mKeptWidth = width;
            mKeptHeight = height;
        }
        mKeptFor = now;
        const rdg::TextureRef kept = graph.ImportTexture(mKeptDepth, mKeptAccess, Access::SRVCompute);
        mKeptAccess = Access::SRVCompute;
        graph.AddPass(
            "Particles.KeepDepth", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(*depth, Access::CopySrc);
                b.Write(kept, Access::CopyDst);
            },
            [kept, from = *depth](rdg::PassContext& ctx) { ctx.cmd.CopyTexture(ctx.Get(kept), ctx.Get(from)); });
        return kept;
    }

    gpu::ParticleDrawFrame MakeFrame(const renderer::FrameContext& context)
    {
        const renderer::GpuScene& scene = context.scene;
        const renderer::Blackboard& bb = context.blackboard;
        const renderer::Camera& camera = context.camera;
        const u32 width = context.width;
        const u32 height = context.height;
        const float halfHeight = std::tan(camera.verticalFov * 0.5f);
        gpu::ParticleDrawFrame f{};
        f.position = {camera.position, halfHeight};
        f.forward = {camera.Forward(), float(width) / float(height)};
        f.right = {camera.Right(), 0.5f * float(height) / halfHeight};
        f.up = {camera.Up(), 0.0f};
        const float seconds = scene.timeStep;
        renderer::FollowOrigin(mPreviousCamera, mPreviousOrigin, scene.origin);
        const bool cut = mFrame == 0 || bb.GetValue(slots::kHistoryReset) != 0.0;
        const hlsl::float3 moved = cut ? hlsl::float3(0.0f) : camera.position - mPreviousCamera.position;
        f.cameraVelocity = {seconds > 0.0f ? moved / seconds : hlsl::float3(0.0f), seconds};
        mPreviousCamera = camera;
        f.width = width;
        f.height = height;
        f.depthWidth = context.renderWidth;
        f.depthHeight = context.renderHeight;
        f.jitter = {float(bb.GetValue(slots::kJitterX)), float(bb.GetValue(slots::kJitterY))};
        f.exposure = float(bb.GetValue(slots::kExposure, renderer::ExposureScale(camera.ev100)));

        for (u32 level = 0; level < gpu::kSplatLevels; ++level)
        {
            const u32 side = gpu::kSplatTile << (2 * level);
            f.tilesX[level] = (width + side - 1) / side;
            f.tilesY[level] = (height + side - 1) / side;
            f.firstTile[level] = f.tileCount;
            f.tileCount += f.tilesX[level] * f.tilesY[level];
        }
        // (By powers of two, so that the frame's memory stays what it was as they come and go.)
        mSplatCapacity = std::min(std::bit_ceil(std::max(scene.particles.particles, 1024u)), mMaxSplats);
        f.splatCapacity = mSplatCapacity;
        // What the splats may cost, and the entries that comes to at most (ParticleCrowd.hlsli). Few splats do not
        // reach that: one is in nine tiles' lists at most, or in the largest ones'.
        const u32 smallTiles = f.tilesX[0] * f.tilesY[0];
        const u64 budget = u64(smallTiles) * mTileSplats + u64(mSplatCapacity) * kSplatEntries;
        const u64 faint = u64(smallTiles) * mTileSplats / 2;
        const u64 entries = u64(gpu::RoomFor(float(budget + faint)));
        const u32 largest = f.tilesX[gpu::kSplatLevels - 1] * f.tilesY[gpu::kSplatLevels - 1];
        f.entryBudget = float(budget);
        f.faintBudget = float(faint);
        f.costShift = u32(std::bit_width((u64(mSplatCapacity) * smallTiles) >> 31));
        f.listCapacity = u32(std::min({entries, u64(mSplatCapacity) * std::max(largest, 9u), kMostWords}));
        // The tiles' sorted splats and their bits. (And what each keeps for itself, for where there are more still.)
        f.sortedCapacity = u32(std::min(smallTiles * (2 * gpu::kChunkKept + 36) + entries * 3 / 2, kMostWords));

        f.tables = scene.particles.frameData;
        f.tablesOffset = scene.particles.frameOffset;
        f.firstRun = scene.particles.firstRun;
        f.runCount = scene.particles.runCount;
        f.groups = scene.particles.groups;
        f.frame = mFrame;
        const bool traces = mDevice->GetCapabilities().rayTracing && scene.tlas.IsValid();
        f.tlas = traces ? mDevice->GetBindlessSRV(scene.tlas) : air::gpu::kInvalidIndex;
        f.instances = mDevice->GetBindlessSRV(scene.instances);
        f.materials = mDevice->GetBindlessSRV(scene.materials);
        f.textureSets = mDevice->GetBindlessSRV(scene.textureSetTable);
        f.skyTable = mDevice->GetBindlessSRV(scene.skyTable);
        f.lightBudget = mLightBudget;
        f.groundAlbedo = mGroundAlbedo;
        f.view = mView;
        f.shade = context.scene.particles.shade;
        f.shadeShare = context.scene.particles.shadeShare;
        f.sunShadows = u32(bb.GetValue(slots::kSunShadowData, double(air::gpu::kInvalidIndex)));
        f.sunShadowOffset = u32(bb.GetValue(slots::kSunShadowDataOffset));
        f.clouds = u32(bb.GetValue(slots::kCloudData, double(air::gpu::kInvalidIndex)));
        f.cloudOffset = u32(bb.GetValue(slots::kCloudDataOffset));

        const bool fog = bb.FindTexture(slots::kFogVolume).has_value();
        if (fog)
        {
            f.fogSlices = u32(bb.GetValue(slots::kFogSlices));
            f.fogNear = float(bb.GetValue(slots::kFogNear));
            f.fogFar = float(bb.GetValue(slots::kFogFar));
            f.fogRatio = f.fogFar / f.fogNear + 1.0f;
            f.fogScale = {float(bb.GetValue(slots::kFogWidth)) / float(width),
                          float(bb.GetValue(slots::kFogHeight)) / float(height)};
        }

        f.sky = scene.sky;
        if (scene.aerialInscatter.IsValid())
        {
            f.sky.aerialInscatter = mDevice->GetBindlessSRV(scene.aerialInscatter);
            f.sky.aerialTransmittance = mDevice->GetBindlessSRV(scene.aerialTransmittance);
        }
        else
        {
            f.sky.aerialDistance = 0.0f;
        }

        // What each slot's rays have found, from frame to frame.
        if (mLightSlots != scene.particles.slots)
        {
            if (mLight.IsValid())
            {
                mDevice->DestroyBuffer(mLight);
            }
            mLightSlots = scene.particles.slots;
            mLight = mDevice->CreateBuffer({.size = u64(mLightSlots) * sizeof(gpu::SplatLight),
                                            .stride = sizeof(gpu::SplatLight),
                                            .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                            .debugName = "Particles.Light"});
            AIR_CHECK(mLight.IsValid(), "out of video memory for the light of {} particles", mLightSlots);
            mLightAccess = Access::None;
            mLightKept = false;
        }
        f.flags = (mLightKept ? gpu::kDrawHistory : 0u) | (traces ? gpu::kDrawTrace : 0u) | (fog ? gpu::kDrawFog : 0u);
        mLightKept = true;
        return f;
    }

    // Where there may be more particles than are drawn at once (`room`): whose are thinned out. Those of the emitters
    // with the most, down to where the others, which are all drawn, take no more than their part of the room.
    void PickCrowds(const renderer::GpuScene& scene, u32 room)
    {
        mCrowds.fill(0);
        mCrowdCount = 0;
        if (mDrawn <= room)
        {
            return;
        }
        mCounts.assign(scene.desc->particles.emitters.size(), {});
        for (const air::gpu::ParticleRun& run : std::span(scene.particles.runs, scene.particles.runCount))
        {
            mCounts[run.emitter].first += run.count;
            mCounts[run.emitter].second = run.emitter;
        }
        std::sort(mCounts.begin(), mCounts.end());
        for (size_t i = 0; i < mCounts.size(); ++i)
        {
            const auto [count, emitter] = mCounts[i];
            if (mCrowdCount == 0 && count > room / u32(mCounts.size() - i))
            {
                mCrowdCount = u32(mCounts.size() - i);
            }
            if (mCrowdCount == 0)
            {
                room -= count;
            }
            else
            {
                mCrowds[emitter / 32] |= 1u << (emitter % 32);
            }
        }
    }

    // The scene's lights the particles weigh: the brightest where they are, near the camera or an emitter.
    void PickLights(const renderer::FrameContext& context, const renderer::Camera& camera)
    {
        const renderer::GpuScene& scene = context.scene;
        const hlsl::float3 toGpu = scene.DescriptionToGpu();
        mLights.clear();
        mLightOrder.clear();
        for (u32 i = 0; i < u32(scene.lightGroups.size()); ++i)
        {
            const air::gpu::LightGroup& l = scene.lightGroups[i];
            const auto away = [&l](hlsl::float3 p)
            {
                const hlsl::float3 d = l.centre - p;
                return hlsl::dot(d, d);
            };
            float nearest = away(camera.position);
            for (const renderer::ParticleEmitter& e : scene.desc->particles.emitters)
            {
                nearest = std::min(nearest, away(e.position + toGpu));
            }
            const float score = l.power / std::max(nearest, std::max(l.radius * l.radius, 0.01f));
            if (score > 0.0f)
            {
                mLightOrder.emplace_back(score, i);
            }
        }
        const size_t count = std::min<size_t>(mLightOrder.size(), gpu::kSplatLights);
        std::partial_sort(mLightOrder.begin(), mLightOrder.begin() + ptrdiff_t(count), mLightOrder.end(),
                          [](const auto& a, const auto& b)
                          { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        for (size_t i = 0; i < count; ++i)
        {
            mLights.push_back(scene.lightGroups[mLightOrder[i].second]);
        }
    }

    rhi::Device* mDevice = nullptr;
    renderer::LazyComputePipeline mNoiseMaker;
    renderer::LazyComputePipeline mClear;
    renderer::LazyComputePipeline mTileDepth;
    renderer::LazyComputePipeline mProject;
    renderer::LazyComputePipeline mLists;
    renderer::LazyComputePipeline mLighting;
    renderer::LazyComputePipeline mBin;
    renderer::LazyComputePipeline mSort;
    renderer::LazyComputePipeline mSoft;
    renderer::LazyComputePipeline mPlain;
    renderer::LazyComputePipeline mRich;
    std::optional<bool> mTaken; // the driver took them all
    rhi::TextureHandle mNoise;  // of the flames
    rhi::TextureHandle mFolds;  // of the puffs
    Access mNoiseAccess = Access::None;
    bool mNoiseMade = false;
    rhi::BufferHandle mLight; // gpu::SplatLight per slot of the pool
    Access mLightAccess = Access::None;
    u32 mLightSlots = 0;
    bool mLightKept = false;
    struct KeptFor // whom a kept depth is true for
    {
        renderer::Camera camera;
        renderer::WorldPosition origin;
        u64 geometry = 0;
        u64 motion = 0;
        bool operator==(const KeptFor&) const = default;
    };
    rhi::TextureHandle mKeptDepth;
    KeptFor mKeptFor;
    Access mKeptAccess = Access::None;
    u32 mKeptWidth = 0;
    u32 mKeptHeight = 0;
    rhi::TextureHandle mEdges[2]; // of this frame and the last (Composite.hlsli)
    Access mEdgesAccess[2] = {Access::None, Access::None};
    bool mDrewLast = false;
    renderer::Camera mPreviousCamera;
    renderer::WorldPosition mPreviousOrigin;
    std::vector<u8> mFrameBytes;
    std::vector<air::gpu::LightGroup> mLights;
    std::vector<std::pair<float, u32>> mLightOrder;
    std::array<u32, gpu::kCrowdWords> mCrowds{}; // a bit per emitter
    std::vector<std::pair<u32, u32>> mCounts;    // particles, emitter
    u32 mCrowdCount = 0;
    u32 mFrame = 0;
    u32 mDrawn = 0;
    u32 mSplatCapacity = 0;

    bool mEnabled = true;
    u32 mMaxSplats = 1u << 20;
    u32 mTileSplats = 256;
    u32 mLightBudget = 1u << 16;
    float mGroundAlbedo = 0.2f;
    u32 mView = 0;
};

} // namespace
} // namespace air::particles

namespace air::features
{
void Register_particles(renderer::FeatureRegistry& registry)
{
    registry.Register({"particles",
                       "The scene's particles drawn as sprites, lit and blended in the order of their depth",
                       [] { return std::make_unique<particles::ParticlesFeature>(); }});
}
} // namespace air::features
