#include "BodyScene.h"

#include "DynamicScene.h"
#include "air/core/Assert.h"
#include "air/renderer/Dynamics.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <utility>

namespace air::renderer
{

using rhi::Access;
using rhi::BufferUsage;

namespace
{

// The detail grid's cells are 25 cm wide, over the box of the bodies and emitters grown by 24 m across and 6 m up and
// down (blown further, they rest on what the camera's cut holds). Cells of 1 m held 3500 cubic metres of Zorah.
constexpr float kDetailCell = 0.25f;
constexpr u64 kDetailFrames = 16;
constexpr float3 kDetailMargin{24.0f, 6.0f, 24.0f};

} // namespace

u32 DynamicsSubsteps(float seconds)
{
    return seconds > 0.0f ? std::clamp(u32(std::ceil(seconds * 240.0f - 1e-3f)), 1u, gpu::kMaxDynamicsSubsteps) : 0u;
}

BodyScene::BodyScene(rhi::Device& device, const SceneDesc& desc, std::vector<BodyBlock> blocks, bool clustered)
    : mDevice(device), mDesc(desc), mBlocks(std::move(blocks))
{
    std::vector<gpu::BodyShape> shapes;
    std::unordered_map<u64, u32> shapeOf; // of the placed ones: of a mesh and a mask
    std::vector<float3> points;           // where the clustered geometry has to be fine from the start
    size_t block = 0;
    for (const ParticleEmitter& e : desc.particles.emitters)
    {
        if (e.look != ParticleLook::Mesh)
        {
            continue;
        }
        const BodyBlock& b = mBlocks[block++];
        mSlots += b.count;
        mCapacities.push_back(b.count);
        mFirstShapes.push_back(b.placed ? 0u : u32(shapes.size()));
        if (!b.placed)
        {
            for (const ParticleMesh& m : e.meshes)
            {
                shapes.push_back(BodyShapeOf(desc.meshes[m.mesh], desc.materials[m.material]));
            }
            points.push_back(e.position);
            continue;
        }
        for (u32 i = b.first; i < b.first + b.count; ++i)
        {
            const Instance& in = desc.instances[i];
            const Material& material = desc.materials[in.material];
            const u64 worn = u64(MoverMask(material)) << 32 | in.mesh;
            const auto [it, added] = shapeOf.try_emplace(worn, u32(shapes.size()));
            if (added)
            {
                shapes.push_back(BodyShapeOf(desc.meshes[in.mesh], material));
            }
            mShapeOf.push_back(it->second);
            points.push_back({in.transform[0][3], in.transform[1][3], in.transform[2][3]});
        }
    }
    AIR_CHECK(block == mBlocks.size() && !shapes.empty(), "scene '{}': its bodies' instances do not match its emitters",
              desc.name);
    AIR_CHECK(shapes.size() <= 0xFFFF, "scene '{}': {} meshes of bodies, at most 65535", desc.name, shapes.size());
    UploadQueue uploads(mDevice);
    const auto make = [&](const void* data, u64 bytes, u32 stride, const char* name)
    {
        const rhi::BufferHandle b = mDevice.CreateBuffer(
            {.size = bytes,
             .stride = stride,
             .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopyDst,
             .debugName = name});
        AIR_CHECK(b.IsValid(), "out of video memory for the scene's bodies ({})", name);
        uploads.WriteBuffer(b, 0, {static_cast<const u8*>(data), size_t(bytes)});
        return b;
    };
    mShapes = make(shapes.data(), shapes.size() * sizeof(gpu::BodyShape), sizeof(gpu::BodyShape), "Particles.Shapes");
    if (clustered)
    {
        const std::vector<u32> grid = BuildDetailGrid(points, kDetailCell, kDetailMargin);
        mDetailGrid = make(grid.data(), grid.size() * sizeof(u32), 0, "Particles.DetailGrid"); // raw
    }
    uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
}

BodyScene::~BodyScene()
{
    for (const rhi::BufferHandle b : {mPoses, mShapes, mDetailGrid})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    mPipeline.Destroy(mDevice);
    mShiftPipeline.Destroy(mDevice);
}

std::vector<gpu::ParticleState> BodyScene::Restart(const Particles& particles, const WorldPosition& origin,
                                                   UploadQueue& uploads, rhi::BufferHandle& before)
{
    before = std::exchange(mPoses, {});
    std::vector<gpu::ParticleState> states;
    std::vector<gpu::BodyPose> poses;
    states.reserve(mSlots);
    poses.reserve(mSlots);
    const bool again = before.IsValid();
    size_t block = 0;
    size_t placed = 0;
    for (const ParticleEmitter& e : particles.emitters)
    {
        if (e.look != ParticleLook::Mesh)
        {
            continue;
        }
        const BodyBlock& b = mBlocks[block++];
        size_t drop = 0;
        for (u32 i = 0; i < b.count; ++i)
        {
            gpu::ParticleState s{};
            gpu::BodyPose p{};
            if (b.placed)
            {
                Instance in;
                std::memcpy(in.transform, mDesc.instances[b.first + i].transform, sizeof(in.transform));
                const float3 at(in.transform[0][3], in.transform[1][3], in.transform[2][3]);
                const float3 local = (WorldPosition{} + at - origin).ToFloat();
                in.transform[0][3] = local.x;
                in.transform[1][3] = local.y;
                in.transform[2][3] = local.z;
                const bool dropped = drop < e.dropped.size() && e.dropped[drop] == i;
                const float reach = dropped && drop < e.reach.size() ? e.reach[drop] : 200.0f;
                drop += dropped ? 1 : 0;
                const gpu::BodyState body = MakeLeafState(in.transform, mShapeOf[placed++], dropped, reach);
                s.position = body.position;
                s.seed = i;
                p = {.orientation = body.orientation,
                     .spin = body.spin,
                     .still = body.still,
                     .scale = body.scale,
                     .flags = body.flags | (again ? gpu::kBodyMoved : 0u), // (its instance is where it had got to)
                     .seed = i};
            }
            else
            {
                s.position = (WorldPosition{} + e.position - origin).ToFloat();
                s.age = gpu::kParticleGone;
                p.orientation = {0.0f, 0.0f, 0.0f, 1.0f};
                p.scale = 1.0f;
                p.seed = gpu::kParticleNone;
            }
            // In sight as far as this knows: the first step takes every slot and hides the unborn, whatever the slots
            // of a scene that starts again showed.
            p.flags |= gpu::kBodyShown;
            states.push_back(s);
            poses.push_back(p);
        }
    }
    const u64 bytes = poses.size() * sizeof(gpu::BodyPose);
    mPoses = mDevice.CreateBuffer({.size = bytes,
                                   .stride = sizeof(gpu::BodyPose),
                                   .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess |
                                            BufferUsage::CopyDst | BufferUsage::CopySrc,
                                   .debugName = "Particles.Poses"});
    AIR_CHECK(mPoses.IsValid(), "out of video memory for {} bodies", poses.size());
    uploads.WriteBuffer(mPoses, 0, {reinterpret_cast<const u8*>(poses.data()), size_t(bytes)});
    mSwept = false;
    return states;
}

void BodyScene::SetEmitters(const Particles& particles)
{
    mEmitters.assign(particles.emitters.size(), {});
    size_t block = 0;
    for (size_t i = 0; i < particles.emitters.size(); ++i)
    {
        const ParticleEmitter& e = particles.emitters[i];
        if (e.look != ParticleLook::Mesh)
        {
            continue;
        }
        const BodyBlock& b = mBlocks[block];
        mEmitters[i] = {.firstInstance = b.first,
                        .meshes = b.meshes,
                        .perMesh = b.count / b.meshes,
                        .more = b.count % b.meshes,
                        .firstShape = mFirstShapes[block],
                        .model = u32(e.body),
                        .density = e.bodyDensity,
                        .flags =
                            (e.sizeCurve.keys.empty() ? 0u : gpu::kBodiesGrow) | (b.placed ? gpu::kBodiesNamed : 0u)};
        ++block;
    }
}

void BodyScene::AskForPipelines(const std::filesystem::path& directory)
{
    mPipeline.Load(mDevice, directory, "ParticleBodies.cs", "Particles.Bodies", sizeof(gpu::BodyConstants));
    mShiftPipeline.Load(mDevice, directory, "DynamicsShiftBodies.cs", "Dynamics.ShiftBodies",
                        sizeof(gpu::BodyShiftConstants));
    mPipeline.Get(mDevice);
    mShiftPipeline.Get(mDevice);
}

bool BodyScene::WaitForPipelines()
{
    return CreatePipelines(mDevice, mPipeline, mShiftPipeline);
}

void BodyScene::Import(rdg::RenderGraph& graph)
{
    mPosesRef = graph.ImportBuffer(mPoses, Access::SRVCompute, Access::SRVCompute);
    mShapesRef = graph.ImportBuffer(mShapes, Access::SRVCompute, Access::SRVCompute);
}

gpu::BodyConstants BodyScene::MakeConstants(rdg::RenderGraph& graph, const BodyInput& input,
                                            const gpu::ParticleConstants& particles, u32 firstSlot, float seconds,
                                            bool last)
{
    gpu::BodyFrame f{};
    f.poses = mDevice.GetBindlessUAV(mPoses);
    f.shapes = mDevice.GetBindlessSRV(mShapes);
    f.emitterOffset = sizeof(gpu::BodyFrame);
    f.firstSlot = firstSlot;
    f.seconds = last ? input.seconds : seconds; // (a step of a warm-up is short enough to move for all of it)
    f.pace = seconds > 0.0f ? f.seconds / seconds : 0.0f;
    f.substeps = last ? input.substeps : DynamicsSubsteps(f.seconds);
    f.substep = f.substeps > 0 ? f.seconds / float(f.substeps) : 0.0f;
    f.time = input.time;
    f.bottom = input.bottom;
    f.frame = input.frame;
    const u64 table = mEmitters.size() * sizeof(gpu::BodyEmitterData);
    const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(f) + table, 16);
    std::memcpy(data.cpu, &f, sizeof(f));
    std::memcpy(static_cast<u8*>(data.cpu) + sizeof(f), mEmitters.data(), table);
    return {.frameData = particles.frameData,
            .frameOffset = particles.frameOffset,
            .dynamicsData = input.dynamicsData,
            .dynamicsOffset = input.dynamicsOffset,
            .bodyData = data.srv,
            .bodyOffset = u32(data.offset)};
}

void BodyScene::AddPass(rdg::RenderGraph& graph, const BodyInput& input, const gpu::BodyConstants& constants,
                        const ParticleSection& section, rdg::BufferRef states, rdg::BufferRef counters,
                        rdg::BufferRef curves)
{
    if (section.groups == 0)
    {
        return;
    }
    gpu::BodyConstants c = constants;
    c.first = section.first;
    c.count = section.count;
    c.groups = section.groups;
    const rhi::PipelineHandle pipeline = mPipeline.Get(mDevice);
    graph.AddPass(
        "Particles.Bodies", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            input.traces(b);
            b.Read(curves, Access::SRVCompute);
            b.Read(mShapesRef, Access::SRVCompute);
            b.Read(input.colliders, Access::SRVCompute);
            b.Write(states, Access::UAVCompute);
            b.Write(counters, Access::UAVCompute);
            b.Write(mPosesRef, Access::UAVCompute);
            b.Write(input.instances, Access::UAVCompute);
            b.Write(input.descs, Access::UAVCompute);
            if (input.detailGrid.IsValid())
            {
                b.Write(input.detailGrid, Access::UAVCompute);
            }
        },
        [c, pipeline, colliders = input.colliders](rdg::PassContext& ctx)
        {
            gpu::BodyConstants constants = c;
            constants.colliders = ctx.SRV(colliders);
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&constants, sizeof(constants));
            ctx.cmd.Dispatch(std::min(c.groups, gpu::kParticleGroupsWide),
                             (c.groups + gpu::kParticleGroupsWide - 1) / gpu::kParticleGroupsWide, 1);
        });
    mSwept = true;
}

void BodyScene::AddShift(rdg::RenderGraph& graph, const BodyInput& input, rdg::BufferRef states, rhi::BufferHandle pool,
                         u32 firstSlot)
{
    const gpu::BodyShiftConstants shared{
        .shift = input.shift, .states = mDevice.GetBindlessUAV(pool), .firstSlot = firstSlot};
    const rhi::PipelineHandle pipeline = mShiftPipeline.Get(mDevice);
    graph.AddPass(
        "Dynamics.ShiftBodies", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Write(states, Access::UAVCompute);
            b.Write(input.instances, Access::UAVCompute);
            b.Write(input.descs, Access::UAVCompute);
        },
        [shared, pipeline, blocks = &mBlocks, instances = input.instances, descs = input.descs](rdg::PassContext& ctx)
        {
            gpu::BodyShiftConstants c = shared;
            c.instances = ctx.UAV(instances);
            c.descs = ctx.UAV(descs);
            ctx.cmd.SetPipeline(pipeline);
            for (const BodyBlock& block : *blocks) // (each writes slots and instances of its own)
            {
                c.firstInstance = block.first;
                c.count = block.count;
                const u32 groups = (c.count + gpu::kParticleGroup - 1) / gpu::kParticleGroup;
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(std::min(groups, gpu::kParticleGroupsWide),
                                 (groups + gpu::kParticleGroupsWide - 1) / gpu::kParticleGroupsWide, 1);
                c.firstSlot += block.count;
            }
        });
}

u64 BodyScene::DetailVersion(u64 frame)
{
    if (mDetailMarked && frame >= mDetailVersionFrame + kDetailFrames)
    {
        ++mDetailVersion;
        mDetailVersionFrame = frame;
        mDetailMarked = false;
    }
    return mDetailVersion;
}

} // namespace air::renderer
