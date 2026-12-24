#include "FigureScene.h"

#include "air/core/Assert.h"
#include "air/core/Profiler.h"
#include "air/renderer/RenderFeature.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

namespace air::renderer
{
using rhi::Access;
using rhi::BufferUsage;

namespace
{
float Distance(float3 a, float3 b)
{
    const float3 d = a - b;
    return std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
}
} // namespace

FigureScene::FigureScene(Scene& owner)
    : mOwner(owner), mDevice(owner.mDevice), mSources(owner.mMeshes.size()),
      mByInstance(owner.mDesc.instances.size(), ~0u)
{
    auto& scene = mOwner.mDesc;
    mStats.figures = u32(scene.figures.size());
    mStats.visible = mStats.levels[0] = mStats.rates[0] = mStats.figures;
    mRigs.reserve(mStats.figures);
    mUpdates.reserve(mStats.figures);
    u64 scratchSize = 0;
    for (u32 i = 0; i < mStats.figures; ++i)
    {
        const auto& f = scene.figures[i];
        auto& rig = mRigs.emplace_back(
            Rig{.pose = FigurePose(scene, f.skeleton), .base = ToMatrix(scene.instances[f.FirstInstance()].transform)});
        rig.firstPart = u32(mParts.size());
        // The part lookup is installed below. Establish only the skeleton for the initial upload.
        rig.pose.Evaluate(scene, f);
        rig.model.assign(rig.pose.Model().begin(), rig.pose.Model().end());
        FromMatrix(rig.pose.Transform(), scene.instances[f.FirstInstance()].transform);
        rig.built = rig.model;
        FindLimbs(i);
        mStats.joints += u32(rig.model.size());
        for (u32 j = 0; j < f.InstanceCount(); ++j)
        {
            CreatePart(i, f.FirstInstance() + j, scratchSize);
        }
        BoundParts(i);
        Move(f.FirstInstance());
    }
    mScratch = mDevice.CreateBuffer({.size = std::max<u64>(scratchSize, 256),
                                     .usage = BufferUsage::UnorderedAccess,
                                     .debugName = "Figures.Scratch"});
    AIR_CHECK(mScratch.IsValid(), "could not allocate figure scratch");
}

void FigureScene::FindLimbs(u32 figure)
{
    // The lengths between joints that hang below half the hips' height, wherever the skeleton names them: shins and
    // feet, an animal's legs. As thick as such legs are for their length.
    const auto& scene = mOwner.mDesc;
    auto& rig = mRigs[figure];
    const Skeleton& skeleton = scene.skeletons[scene.figures[figure].skeleton];
    const auto world = ToMatrix(scene.instances[scene.figures[figure].FirstInstance()].transform);
    std::vector<float> heights(rig.model.size());
    for (size_t j = 0; j < rig.model.size(); ++j)
    {
        heights[j] = Translation(Mul(world, rig.model[j])).y;
    }
    if (heights.empty())
    {
        return;
    }
    const float ground = *std::ranges::min_element(heights);
    const float hips = skeleton.hips != kNoJoint ? heights[skeleton.hips] : *std::ranges::max_element(heights);
    for (u32 j = 0; j < u32(heights.size()); ++j)
    {
        const u32 parent = skeleton.parents[j];
        if (parent != kNoJoint && heights[j] - ground < 0.3f * (hips - ground) &&
            heights[parent] - ground < 0.65f * (hips - ground))
        {
            rig.limbs.push_back({parent, j, 0.08f * (hips - ground)});
        }
    }
}

void FigureScene::BoundParts(u32 figure)
{
    const auto& scene = mOwner.mDesc;
    const auto& rig = mRigs[figure];
    for (u32 j = 0; j < scene.figures[figure].InstanceCount(); ++j)
    {
        const Part& part = mParts[rig.firstPart + j];
        auto& posed = mOwner.mGpu.posedInstances[rig.firstPart + j];
        posed.sphere = PosedBounds(scene.skins[scene.meshes[part.mesh].skin], part.reach, rig.model);
        ++posed.pose;
    }
}

void FigureScene::AddPressers(const FrameContext& context)
{
    constexpr float kReach = 40.0f; // metres around the camera: about what the grass's map of them covers
    constexpr size_t kMost = 64;
    auto& out = mOwner.mGpu.pressers;
    out = mOwner.mGroundPressers;
    const auto& scene = mOwner.mDesc;
    const float3 toGpu = (scene.origin - context.scene.origin).ToFloat();
    const float seconds = context.scene.timeStep;
    for (u32 i = 0; i < mRigs.size(); ++i)
    {
        auto& rig = mRigs[i];
        const Instance& first = scene.instances[scene.figures[i].FirstInstance()];
        const auto world = ToMatrix(first.transform);
        if (rig.limbs.empty() || first.hidden || Distance(Translation(world) + toGpu, context.camera.position) > kReach)
        {
            rig.limbsBefore.clear();
            continue;
        }
        const bool moved = rig.limbsBefore.size() == rig.limbs.size() && seconds > 0.0f;
        rig.limbsBefore.resize(rig.limbs.size());
        for (size_t l = 0; l < rig.limbs.size(); ++l)
        {
            const Limb& limb = rig.limbs[l];
            const float3 end = Translation(Mul(world, rig.model[limb.to]));
            const float3 before = std::exchange(rig.limbsBefore[l], end); // one too many now may press the next time
            if (out.size() < kMost)
            {
                gpu::Collider c{};
                c.a = Translation(Mul(world, rig.model[limb.from])) + toGpu;
                c.b = end + toGpu;
                c.radius = limb.radius;
                c.velocity = moved ? (end - before) * (1.0f / seconds) : float3(0.0f);
                out.push_back(c);
            }
        }
    }
}

void FigureScene::CreatePart(u32 figure, u32 instance, u64& scratchSize)
{
    const auto& scene = mOwner.mDesc;
    auto& rig = mRigs[figure];
    const u32 id = scene.instances[instance].mesh;
    const auto& mesh = scene.meshes[id];
    auto& src = mSources[id];
    if (!src.influences.IsValid())
    {
        const u64 size = mesh.influences.size() * sizeof(gpu::SkinVertex);
        src.influences = mOwner.UploadBuffer(
            {.stride = sizeof(gpu::SkinVertex), .usage = BufferUsage::ShaderResource, .debugName = mesh.name + ".Skin"},
            mesh.influences.data(), size);
        AIR_CHECK(src.influences.IsValid(), "failed to upload skin '{}'", mesh.name);
        mStats.sharedBytes += size;
        mSkinnedMeshes.push_back(id);
    }

    mByInstance[instance] = u32(mParts.size());
    auto& part = mParts.emplace_back(Part{.rig = figure, .mesh = id});
    const Skin& skin = scene.skins[mesh.skin];
    part.reach = JointReach(mesh.vertices, mesh.influences, skin);
    mOwner.mGpu.posedInstances.push_back({.instance = instance});
    const auto found = std::ranges::find(rig.palettes, mesh.skin, &Palette::skin);
    part.palette = u32(found - rig.palettes.begin());
    if (found == rig.palettes.end())
    {
        auto& palette = rig.palettes.emplace_back(Palette{.skin = mesh.skin});
        palette.matrices.resize(skin.joints.size());
        SkinningMatrices(skin, rig.model, palette.matrices);
    }
    // Scene's first TLAS can be queried before the first frame graph, including by GPU dynamics.
    std::vector<gpu::Vertex> initial(mesh.vertices.size());
    SkinVertices(mesh.vertices, mesh.influences, rig.palettes[part.palette].matrices, initial);
    std::vector<float3> previous(initial.size());
    float3 low = initial.front().position, high = low;
    for (size_t v = 0; v < initial.size(); ++v)
    {
        const float3 p = initial[v].position;
        previous[v] = p;
        low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
        high = {std::max(high.x, p.x), std::max(high.y, p.y), std::max(high.z, p.z)};
    }
    rig.extent = std::max(rig.extent, Distance(low, high));
    rig.triangles += u32(mesh.indices.size() / 3);
    auto upload = [&](auto& data, BufferUsage usage, const char* suffix)
    {
        const u64 size = data.size() * sizeof(data.front());
        const auto buffer = mDevice.CreateBuffer(
            {.size = size,
             .stride = sizeof(data.front()),
             .usage = usage | BufferUsage::CopyDst | BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
             .debugName = mesh.name + suffix});
        AIR_CHECK(buffer.IsValid(), "failed to allocate figure vertices '{}'", mesh.name);
        mOwner.mUploads->WriteBuffer(buffer, 0, {reinterpret_cast<const u8*>(data.data()), size});
        mStats.vertexBytes += size;
        return buffer;
    };
    part.vertices = upload(initial, BufferUsage::AccelStructBuildInput, ".Deformed");
    part.previous = upload(previous, BufferUsage::ShaderResource, ".Previous");
    const auto& rest = mOwner.mMeshes[id];
    part.constants = {.restVertices = mDevice.GetBindlessSRV(rest.vertices),
                      .influences = mDevice.GetBindlessSRV(src.influences),
                      .skinnedVertices = mDevice.GetBindlessUAV(part.vertices),
                      .previousPositions = mDevice.GetBindlessUAV(part.previous),
                      .vertexCount = u32(initial.size())};
    rhi::BlasDesc blas;
    blas.allowUpdate = true;
    blas.preferFastTrace = mSettings.fastTrace;
    blas.debugName = mesh.name + ".AnimatedBLAS";
    blas.geometries.push_back({.vertexBuffer = part.vertices,
                               .vertexCount = u32(initial.size()),
                               .vertexStride = sizeof(gpu::Vertex),
                               .indexBuffer = rest.indices,
                               .indexCount = u32(mesh.indices.size())});
    part.build = {.blas = mDevice.CreateBlas(blas), .scratchOffset = scratchSize};
    AIR_CHECK(part.build.blas.IsValid(), "failed to build figure '{}'", mesh.name);
    mStats.blasBytes += mDevice.GetAccelStructSize(part.build.blas);
    const u64 mask = rhi::kBlasScratchAlignment - 1;
    scratchSize += (mDevice.GetAccelStructScratchSize(part.build.blas) + mask) & ~mask;
    mBuilds.push_back(part.build);
}

void FigureScene::BuildInitial(rhi::CommandList& cmd)
{
    cmd.Barriers(std::array{rhi::Barrier::Buf(mScratch, Access::None, Access::UAVCompute)});
    cmd.BuildBlasBatch(mBuilds, mScratch);
}

FigureScene::~FigureScene()
{
    mSkin.Destroy(mDevice);
    for (const auto& p : mParts)
    {
        mDevice.DestroyAccelStruct(p.build.blas);
        mDevice.DestroyBuffer(p.vertices);
        mDevice.DestroyBuffer(p.previous);
    }
    mDevice.DestroyBuffer(mScratch);
    for (const auto& src : mSources)
    {
        if (src.influences.IsValid())
        {
            mDevice.DestroyBuffer(src.influences);
        }
    }
}

void FigureScene::Bind(u32 instance, gpu::InstanceData& data, rhi::TlasInstance& tlas) const
{
    const u32 id = mByInstance[instance];
    if (id != ~0u)
    {
        const auto& part = mParts[id];
        data.vertexBuffer = mDevice.GetBindlessSRV(part.vertices);
        data.flags |= gpu::kInstanceSkinned;
        data.normalToWorld0.w = -1.0f;
        tlas.blas = part.build.blas;
        tlas.forceNonOpaque = true; // no rest-mesh opacity micromap on a deforming surface
    }
}

float FigureScene::PreviousIndex(u32 instance) const
{
    const auto& part = mParts[mByInstance[instance]];
    return mRigs[part.rig].changed ? float(mDevice.GetBindlessSRV(part.previous)) : -1.0f;
}

const hlsl::float4& FigureScene::PosedSphere(u32 instance) const
{
    return mOwner.mGpu.posedInstances[mByInstance[instance]].sphere;
}

const Figure* FigureScene::Move(u32 instance, bool atOnce)
{
    // A rigid change still needs to carry the other parts and sockets. Their joints do not change.
    const u32 index = mByInstance[instance];
    if (index == ~0u)
        return nullptr;
    const auto& part = mParts[index];
    auto& scene = mOwner.mDesc;
    const auto& f = scene.figures[part.rig];
    if (instance != f.FirstInstance())
        return nullptr;
    auto& rig = mRigs[part.rig];
    if (atOnce)
    {
        rig.limbsBefore.clear();
    }
    const auto world = ToMatrix(scene.instances[instance].transform);
    for (u32 i = 1; i < f.InstanceCount(); ++i)
        FromMatrix(world, scene.instances[instance + i].transform);
    for (const auto& a : f.attachments)
        FromMatrix(Mul(Mul(world, rig.model[a.joint]), ToMatrix(a.transform)), scene.instances[a.instance].transform);
    return &f;
}

void FigureScene::SetTime(u32 figure, float seconds)
{
    if (figure < mRigs.size() && std::isfinite(seconds))
    {
        auto& f = mOwner.mDesc.figures[figure];
        auto& rig = mRigs[figure];
        rig.dirty |= rig.supplied || f.time != seconds;
        rig.supplied = false;
        f.time = seconds;
    }
}

bool FigureScene::SetPose(u32 figure, std::span<const gpu::JointMatrix> model)
{
    if (figure >= mRigs.size() || mRigs[figure].model.size() != model.size())
        return false;
    auto& rig = mRigs[figure];
    for (const auto& joint : model)
    {
        for (const auto& row : {joint.row0, joint.row1, joint.row2})
        {
            if (!std::isfinite(row.x) || !std::isfinite(row.y) || !std::isfinite(row.z) || !std::isfinite(row.w))
                return false;
        }
    }
    if (!rig.supplied || std::memcmp(rig.model.data(), model.data(), model.size_bytes()) != 0)
    {
        rig.model.assign(model.begin(), model.end());
        rig.dirty = true;
        rig.supplied = true;
    }
    return true;
}

void FigureScene::Evaluate(u32 figure)
{
    auto& rig = mRigs[figure];
    auto& scene = mOwner.mDesc;
    const auto& f = scene.figures[figure];
    auto& first = scene.instances[f.FirstInstance()].transform;
    if (!rig.supplied)
    {
        // Root motion is an absolute displacement from the spawn transform, even on a seek.
        if (f.rootMotion)
            FromMatrix(rig.base, first);
        rig.pose.Evaluate(scene, f);
        const auto model = rig.pose.Model();
        rig.model.assign(model.begin(), model.end());
        if (f.rootMotion)
            FromMatrix(rig.pose.Transform(), first);
    }
    Move(f.FirstInstance());
}

bool FigureScene::Prepare(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    AIR_PROFILE_SCOPE("Figures.Prepare");
    if (!mLoaded)
    {
        mSkin.Load(mDevice, shaderRoot / "renderer", "Skinning.cs", "Figures.Skin", sizeof(gpu::SkinningConstants));
        mLoaded = true;
    }
    const auto start = std::chrono::steady_clock::now();
    auto& s = mStats;
    s.skinnedVertices = s.refits = s.rebuilds = s.refitTriangles = s.rebuildTriangles = 0;
    mUpdates.clear();
    mBuilds.clear();
    const bool reskin = mSkin.Refresh(mDevice);
    for (u32 i = 0; i < mRigs.size(); ++i)
    {
        auto& rig = mRigs[i];
        rig.changed = (rig.dirty || reskin) && mSkin.IsAvailable() && mSkin.Get(mDevice).IsValid();
        if (rig.changed)
            mUpdates.push_back(i);
    }
    s.posed = u32(mUpdates.size());
    const auto evaluate = [&](u32 index)
    {
        const u32 i = mUpdates[index];
        auto& rig = mRigs[i];
        Evaluate(i);
        BoundParts(i);
        rig.dirty = false;
        const auto& scene = mOwner.mDesc;
        const auto& f = scene.figures[i];
        const auto world = Translation(ToMatrix(scene.instances[f.FirstInstance()].transform));
        rig.distance = Distance((scene.origin + world - context.scene.origin).ToFloat(), context.camera.position);
        rig.rebuild = false;
        for (size_t j = 0; j < rig.model.size(); ++j)
        {
            if (Distance(Translation(rig.model[j]), Translation(rig.built[j])) >=
                rig.extent * mSettings.rebuildDistance)
            {
                rig.rebuild = true;
                break;
            }
        }
    };
    if (s.posed > 1)
        context.tasks.ParallelFor(s.posed, evaluate, 0);
    else if (s.posed)
        evaluate(0);
    std::ranges::sort(mUpdates, [&](u32 a, u32 b) { return mRigs[a].distance < mRigs[b].distance; });
    for (u32 i : mUpdates)
    {
        auto& rig = mRigs[i];
        const auto& scene = mOwner.mDesc;
        const auto& f = scene.figures[i];
        const bool rebuild = rig.rebuild && rig.triangles <= mSettings.rebuildTriangles - s.rebuildTriangles;
        if (rebuild)
        {
            rig.built = rig.model;
            s.rebuilds += f.InstanceCount();
            s.rebuildTriangles += rig.triangles;
        }
        else
        {
            s.refits += f.InstanceCount();
            s.refitTriangles += rig.triangles;
        }
        for (auto& palette : rig.palettes)
        {
            const u64 bytes = palette.matrices.size() * sizeof(gpu::JointMatrix);
            const auto upload = context.graph.AllocateUpload(2 * bytes, 16);
            std::memcpy(upload.cpu, palette.matrices.data(), bytes);
            SkinningMatrices(scene.skins[palette.skin], rig.model, palette.matrices);
            std::memcpy(static_cast<u8*>(upload.cpu) + bytes, palette.matrices.data(), bytes);
            palette.srv = upload.srv;
            palette.previousOffset = u32(upload.offset);
            palette.currentOffset = u32(upload.offset + bytes);
        }
        for (u32 j = 0; j < f.InstanceCount(); ++j)
        {
            auto& p = mParts[rig.firstPart + j];
            p.build.refit = !rebuild;
            const auto& palette = rig.palettes[p.palette];
            p.constants.palettes = palette.srv;
            p.constants.previousOffset = palette.previousOffset;
            p.constants.paletteOffset = palette.currentOffset;
            s.skinnedVertices += p.constants.vertexCount;
        }
    }
    // Camera order decides which rigs can rebuild, but the batch addresses must ascend in scratch.
    for (const auto& part : mParts)
    {
        if (mRigs[part.rig].changed)
            mBuilds.push_back(part.build);
    }
    AddPressers(context);
    s.cpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return !mBuilds.empty();
}

void FigureScene::AddPasses(FrameContext& context, rdg::BufferRef token)
{
    if (mBuilds.empty())
        return;
    auto& graph = context.graph;
    const auto pipeline = mSkin.Get(mDevice);
    const auto scratch = graph.ImportBuffer(mScratch, Access::UAVCompute, Access::UAVCompute);
    const auto input = [&](rhi::BufferHandle buffer)
    { return graph.ImportBuffer(buffer, Access::SRVCompute, Access::SRVCompute); };
    for (u32 id : mSkinnedMeshes)
        mSources[id].rest = {};
    for (auto& part : mParts)
    {
        if (!mRigs[part.rig].changed)
            continue;
        auto& src = mSources[part.mesh];
        if (!src.rest.IsValid())
        {
            const auto& mesh = mOwner.mMeshes[part.mesh];
            src.rest = input(mesh.vertices);
            src.weights = input(src.influences);
            src.indices = input(mesh.indices);
        }
        part.output = input(part.vertices);
        part.history = input(part.previous);
    }
    // The token orders the writes after any rays into last frame's geometry, including on async compute.
    const auto flags = rdg::PassFlags::Compute | rdg::PassFlags::NeverCull;
    graph.AddPass(
        "Figures.Skin", flags,
        [&](rdg::PassBuilder& b)
        {
            b.Write(token, Access::UAVCompute);
            for (u32 id : mSkinnedMeshes)
            {
                const auto& src = mSources[id];
                if (src.rest.IsValid())
                {
                    b.Read(src.rest, Access::SRVCompute);
                    b.Read(src.weights, Access::SRVCompute);
                }
            }
            for (const auto& p : mParts)
            {
                if (mRigs[p.rig].changed)
                {
                    b.Write(p.output, Access::UAVCompute);
                    b.Write(p.history, Access::UAVCompute);
                }
            }
        },
        [this, pipeline](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(pipeline);
            for (const auto& p : mParts)
            {
                if (mRigs[p.rig].changed)
                {
                    ctx.cmd.PushConstants(&p.constants, sizeof(p.constants));
                    ctx.cmd.Dispatch((p.constants.vertexCount + 63) / 64, 1, 1);
                }
            }
        });
    graph.AddPass(
        "Figures.Blas", flags,
        [&](rdg::PassBuilder& b)
        {
            for (u32 id : mSkinnedMeshes)
            {
                const auto& src = mSources[id];
                if (src.rest.IsValid())
                    b.Read(src.indices, Access::SRVCompute);
            }
            for (const auto& p : mParts)
            {
                if (mRigs[p.rig].changed)
                {
                    b.Read(p.output, Access::SRVCompute);
                    b.Read(p.history, Access::SRVCompute);
                }
            }
            b.Write(scratch, Access::UAVCompute);
            b.Write(token, Access::UAVCompute);
        },
        [this, scratch](rdg::PassContext& ctx) { ctx.cmd.BuildBlasBatch(mBuilds, ctx.Get(scratch)); });
}
} // namespace air::renderer
