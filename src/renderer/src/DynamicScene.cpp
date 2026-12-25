#include "DynamicScene.h"
#include "FigureScene.h"

#include "ClusterScene.h"
#include "OceanScene.h"
#include "TerrainScene.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/Glass.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/UploadQueue.h"
#include "air/renderer/shader/GlassShared.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <optional>
#include <unordered_map>
#include <utility>

namespace air::renderer
{

using rhi::Access;
using rhi::BufferUsage;

namespace
{

// The clustered geometry the leaves rest on stays fine out of the camera's sight too (ClusterSettings::detailError) in
// cells of 25 cm around them, over their box grown by 24 m across and 6 m up and down (blown further, they rest on what
// the camera's cut holds). Cells of 1 m held 3500 cubic metres of Zorah.
constexpr float kDetailCell = 0.25f;
constexpr u64 kDetailFrames = 16;
constexpr hlsl::float3 kDetailMargin{24.0f, 6.0f, 24.0f};

// Where a TLAS instance (rhi::kTlasInstanceBytes) holds its ID and mask, and the address of its BLAS.
constexpr u32 kIdInDesc = 48;
constexpr u32 kBlasInDesc = 56;

// DynamicScene::mMoverChanges.
constexpr u8 kMoverMoved = 1;   // since the last frame
constexpr u8 kMoverAtOnce = 2;  // and nobody saw it on the way
constexpr u8 kMoverSettles = 4; // it moved in the last frame: its motion is over

// Movers that stay as they are between two that changed are copied with them up to this many: a copy command of its own
// costs more.
constexpr u32 kMoverGap = 32;
// From this many on they are written on several threads.
constexpr u32 kParallelMovers = 1024;
// Metres from the render origin along each axis to which GpuScene::moversMin and moversMax follow movers. What falls
// out of the world goes on for ever, and shadow maps whose depths reached after it would lose the shadows near the
// camera.
constexpr float kMoverReach = 8192.0f;

} // namespace

u32 MoverMask(const Material& material)
{
    return IsLayerPane(material) ? gpu::kInstanceMaskPane : gpu::kInstanceMaskBall;
}

DynamicScene::DynamicScene(rhi::Device& device, const SceneDesc& desc, std::span<const u8> regularDescs,
                           std::span<const gpu::InstanceData> initial, rhi::BufferHandle instances,
                           rhi::AccelStructHandle tlas, ClusterScene* clusters, GpuScene& shown, u32 tlasRefits)
    : mDevice(device), mClusters(clusters), mShown(shown), mInstances(instances), mTlas(tlas),
      mRegularCount(u32(regularDescs.size() / rhi::kTlasInstanceBytes)), mTlasRefits(tlasRefits)
{
    if (desc.moverCount > 0)
    {
        mMoverOrigin = desc.origin;
        const auto data = initial.subspan(desc.firstMover, desc.moverCount);
        const auto descs = regularDescs.subspan(u64(desc.firstMover) * rhi::kTlasInstanceBytes,
                                                u64(desc.moverCount) * rhi::kTlasInstanceBytes);
        mMoverData.assign(data.begin(), data.end());
        mMoverDescs.assign(descs.begin(), descs.end());
        mMoverBlas.resize(desc.moverCount);
        mMoverChanges.resize(desc.moverCount);
        mMeshBounds.resize(desc.meshes.size());
        std::vector<u8> bounded(desc.meshes.size());
        for (u32 i = 0; i < desc.moverCount; ++i)
        {
            const Instance& mover = desc.instances[desc.firstMover + i];
            if (std::exchange(bounded[mover.mesh], u8(1)) == 0)
            {
                mMeshBounds[mover.mesh] = VertexBounds(desc.meshes[mover.mesh].vertices);
            }
            std::memcpy(&mMoverBlas[i], descs.data() + u64(i) * rhi::kTlasInstanceBytes + kBlasInDesc, sizeof(u64));
            if (mover.hidden)
            {
                ChangeMover(i, true); // out of the TLAS
            }
            else if (!(mMoverData[i].flags & gpu::kInstanceSkinned)) // (a figure's come with its first pose)
            {
                AddPlace(desc, i, mover.transform, desc.origin, mMoverPlaces);
            }
        }
        ShowPlaces();
    }
    if (mClusters && !desc.dynamics.Any()) // The cluster scene already owns both buffers.
    {
        return;
    }
    std::vector<rhi::Barrier> barriers;
    UploadQueue uploads(mDevice);
    CreateBuffers(desc, regularDescs, uploads, barriers);
    uploads.MakeAvailable(rhi::QueueType::Graphics, Access::SRVCompute);
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    cmd->Barriers(barriers);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    mStats.simulated = mSimulated;
    mStats.leaves = mLeafCount;
}

void DynamicScene::CreateBuffers(const SceneDesc& desc, std::span<const u8> regularDescs, UploadQueue& uploads,
                                 std::vector<rhi::Barrier>& barriers)
{
    auto make = [&](const void* data, u64 bytes, u32 stride, const char* name)
    {
        const rhi::BufferHandle b = mDevice.CreateBuffer(
            {.size = std::max<u64>(bytes, std::max<u64>(stride, 16)), // an element at least, where there are none
             .stride = stride,
             .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopyDst |
                      BufferUsage::CopySrc,
             .debugName = name});
        AIR_CHECK(b.IsValid(), "out of video memory for the scene's dynamics ({})", name);
        uploads.WriteBuffer(b, 0, {static_cast<const u8*>(data), size_t(bytes)});
        return b;
    };
    if (!mClusters)
    {
        // The regular instances' TLAS instances, raw: the steps rewrite theirs, the TLAS is built from them.
        mRegularDescs = make(regularDescs.data(), regularDescs.size(), 0, "Dynamics.RegularInstances");
        mTlasScratch = mDevice.CreateBuffer({.size = std::max<u64>(mDevice.GetAccelStructScratchSize(mTlas), 256),
                                             .usage = BufferUsage::UnorderedAccess,
                                             .debugName = "Dynamics.TlasScratch"});
        mTlasToken = mDevice.CreateBuffer({.size = 256,
                                           .usage = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess,
                                           .debugName = "Dynamics.TlasBuilt"});
        AIR_CHECK(mTlasScratch.IsValid() && mTlasToken.IsValid(), "out of video memory for the scene's TLAS builds");
        barriers.push_back(rhi::Barrier::Buf(mTlasScratch, Access::None, Access::UAVCompute));
        barriers.push_back(rhi::Barrier::Buf(mTlasToken, Access::None, Access::SRVCompute));
    }
    if (!desc.dynamics.Any()) // CPU movers only: no simulation, shaders or readbacks.
    {
        return;
    }
    const Dynamics& d = desc.dynamics;
    mFirstLeaf = d.firstLeaf;
    mLeafCount = d.leafCount;
    mFirstBall = d.firstBall;
    mBallCount = std::min(d.ballCount, gpu::kMaxBalls);
    mLeafDensity = d.leafDensity;
    mBallMass = d.ballMass;
    mWind = d.wind;
    mWalker = d.walker;
    float3 lo;
    float3 hi;
    SceneBounds(desc, lo, hi);
    mBottom = lo.y <= hi.y ? lo.y - 20.0f : -1000.0f;
    if (desc.sea.enabled) // what falls on it floats
    {
        mBottom = std::min(mBottom, desc.sea.level - 20.0f);
    }
    mSimulated = mDevice.GetCapabilities().rayTracing;

    // A shape per leaf mesh, and every leaf where its instance lies.
    std::vector<gpu::LeafShape> shapes;
    std::unordered_map<u32, u32> shapeOfMesh;
    std::vector<gpu::LeafState> leaves(std::max(mLeafCount, 1u));
    size_t drop = 0;
    for (u32 i = 0; i < mLeafCount; ++i)
    {
        const Instance& in = desc.instances[mFirstLeaf + i];
        const auto [it, added] = shapeOfMesh.try_emplace(in.mesh, u32(shapes.size()));
        if (added)
        {
            shapes.push_back(LeafShapeOf(desc.meshes[in.mesh]));
        }
        const bool dropped = drop < d.dropped.size() && d.dropped[drop] == i;
        const float reach = dropped && drop < d.reach.size() ? d.reach[drop] : 200.0f;
        drop += dropped ? 1 : 0;
        leaves[i] = MakeLeafState(in.transform, it->second, dropped, reach);
    }
    AIR_CHECK(shapes.size() <= 0xFFFF, "scene '{}': {} leaf meshes, at most 65535", desc.name, shapes.size());
    if (shapes.empty())
    {
        shapes.push_back({});
    }
    std::vector<gpu::BallState> balls(gpu::kMaxBalls);
    for (gpu::BallState& b : balls)
    {
        b.orientation = {0.0f, 0.0f, 0.0f, 1.0f};
    }
    const std::vector<gpu::Collider> colliders(gpu::kMaxColliders);
    gpu::WalkerState walker{};
    walker.heading = {1.0f, 0.0f, 0.0f};
    const gpu::DynamicsCounters counters{};

    mLeaves = make(leaves.data(), leaves.size() * sizeof(gpu::LeafState), sizeof(gpu::LeafState), "Dynamics.Leaves");
    mShapes = make(shapes.data(), shapes.size() * sizeof(gpu::LeafShape), sizeof(gpu::LeafShape), "Dynamics.Shapes");
    mBalls = make(balls.data(), balls.size() * sizeof(gpu::BallState), sizeof(gpu::BallState), "Dynamics.Balls");
    mColliders =
        make(colliders.data(), colliders.size() * sizeof(gpu::Collider), sizeof(gpu::Collider), "Dynamics.Colliders");
    mWalkerState = make(&walker, sizeof(walker), sizeof(walker), "Dynamics.Walker");
    mCounters = make(&counters, sizeof(counters), 0, "Dynamics.Counters"); // raw
    if (mClusters && mLeafCount > 0)
    {
        std::vector<float3> points(mLeafCount);
        for (u32 i = 0; i < mLeafCount; ++i)
        {
            points[i] = leaves[i].position;
        }
        const std::vector<u32> grid = BuildDetailGrid(points, kDetailCell, kDetailMargin);
        mDetailGrid = make(grid.data(), grid.size() * sizeof(u32), 0, "Dynamics.DetailGrid"); // raw
    }
    // The counters and the balls, read back a few frames later.
    for (u32 i = 0; i < mDevice.GetFramesInFlight() + 2; ++i)
    {
        Readback r;
        r.buffer =
            mDevice.CreateBuffer({.size = sizeof(gpu::DynamicsCounters) + gpu::kMaxBalls * sizeof(gpu::BallState),
                                  .usage = BufferUsage::CopyDst,
                                  .memory = rhi::MemoryLocation::Readback,
                                  .debugName = std::format("Dynamics.Readback[{}]", i)});
        AIR_CHECK(r.buffer.IsValid(), "out of memory for the dynamics' readback");
        barriers.push_back(rhi::Barrier::Buf(r.buffer, Access::None, Access::CopyDst));
        mReadbacks.push_back(r);
    }
}

DynamicScene::~DynamicScene()
{
    // The TLAS's own buffers exist without clustered meshes only (theirs build it), the bodies' where there are some.
    for (rhi::BufferHandle b : {mLeaves, mShapes, mBalls, mColliders, mWalkerState, mCounters, mDetailGrid,
                                mTlasScratch, mTlasToken, mRegularDescs})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    for (const Readback& r : mReadbacks)
    {
        mDevice.DestroyBuffer(r.buffer);
    }
    mBodiesPipeline.Destroy(mDevice);
    mLeavesPipeline.Destroy(mDevice);
    mShiftPipeline.Destroy(mDevice);
}

void DynamicScene::MoveRegular(std::vector<gpu::InstanceData> data, std::vector<u8> descs,
                               std::vector<std::pair<u32, u32>> ranges)
{
    AIR_CHECK(!mClusters && descs.size() == u64(mRegularCount) * rhi::kTlasInstanceBytes &&
                  data.size() <= mRegularCount,
              "the render origin moved {} TLAS instances of {}", descs.size() / rhi::kTlasInstanceBytes, mRegularCount);
    mRegularData = std::move(data);
    mRegularMoves = std::move(descs);
    mRegularRanges = std::move(ranges);
}

void DynamicScene::MoveOrigin(float3 shift)
{
    mShift = mShift + shift;
    mMovedFrom = mMovedFrom + shift;
    for (gpu::BallThrow& t : mThrows)
    {
        t.position = t.position - shift;
    }
    if (mWalkerEyes)
    {
        mWalkerEyes = *mWalkerEyes - shift;
    }
    for (gpu::BallState& b : mStats.balls)
    {
        b.position = b.position - shift;
    }
}

std::vector<gpu::LeafState> DynamicScene::ReadLeaves()
{
    std::vector<gpu::LeafState> leaves(mLeafCount);
    if (mLeafCount == 0)
    {
        return leaves;
    }
    const u64 bytes = u64(mLeafCount) * sizeof(gpu::LeafState);
    const rhi::BufferHandle readback = mDevice.CreateBuffer({.size = bytes,
                                                             .usage = BufferUsage::CopyDst,
                                                             .memory = rhi::MemoryLocation::Readback,
                                                             .debugName = "Dynamics.LeafDump"});
    AIR_CHECK(readback.IsValid(), "out of memory for the leaves' readback");
    mDevice.WaitIdle();
    auto cmd = mDevice.CreateCommandList(rhi::QueueType::Graphics);
    cmd->Begin();
    const rhi::Barrier before[] = {rhi::Barrier::Buf(mLeaves, Access::SRVCompute, Access::CopySrc),
                                   rhi::Barrier::Buf(readback, Access::None, Access::CopyDst)};
    cmd->Barriers(before);
    cmd->CopyBuffer(readback, 0, mLeaves, 0, bytes);
    const rhi::Barrier after[] = {rhi::Barrier::Buf(mLeaves, Access::CopySrc, Access::SRVCompute)};
    cmd->Barriers(after);
    cmd->End();
    rhi::CommandList* lists[] = {cmd.get()};
    mDevice.Submit(rhi::QueueType::Graphics, lists);
    mDevice.WaitIdle();
    if (const void* mapped = mDevice.GetMappedPointer(readback))
    {
        std::memcpy(leaves.data(), mapped, bytes);
    }
    mDevice.DestroyBuffer(readback);
    return leaves;
}

bool DynamicScene::Throw(float3 position, float3 velocity, float radius)
{
    if (mBallCount == 0 || mThrows.size() >= gpu::kMaxThrows)
    {
        return false;
    }
    gpu::BallThrow t{};
    t.position = position;
    t.radius = std::max(radius, 0.01f);
    t.velocity = velocity;
    t.ball = mNextBall;
    mNextBall = (mNextBall + 1) % mBallCount;
    mThrows.push_back(t);
    return true;
}

void DynamicScene::ReadStats(u64 frame)
{
    const u64 latency = mDevice.GetFramesInFlight() + 1;
    if (frame <= latency)
    {
        return;
    }
    const u64 source = frame - latency;
    const Readback& r = mReadbacks[source % mReadbacks.size()];
    if (r.frame != source)
    {
        return;
    }
    const u8* bytes = static_cast<const u8*>(mDevice.GetMappedPointer(r.buffer));
    AIR_CHECK(bytes, "the dynamics' readback is not mapped");
    gpu::DynamicsCounters counters;
    std::memcpy(&counters, bytes, sizeof(counters));
    mStats.frame = source;
    mStats.awakeLeaves = std::min(counters.awakeLeaves, mLeafCount);
    mStats.airborneLeaves = std::min(counters.airborneLeaves, mLeafCount);
    mStats.movedLeaves = std::min(counters.movedLeaves, mLeafCount);
    std::memcpy(&mStats.fastestLeaf, &counters.fastestBits, sizeof(float));
    mStats.fastestLeaf = std::isfinite(mStats.fastestLeaf) ? mStats.fastestLeaf : 0.0f;
    mStats.simulatedSeconds = r.simulatedSeconds;
    mDetailMarked = mDetailMarked || counters.detailMarks > 0;
    mStats.balls.resize(mBallCount);
    if (mBallCount > 0)
    {
        std::memcpy(mStats.balls.data(), bytes + sizeof(counters), mBallCount * sizeof(gpu::BallState));
        // In the coordinates of now: the render origin may have moved since that frame (MoveOrigin moves the balls
        // read before).
        const float3 moved = (mMovedFrom - r.movedFrom).ToFloat();
        for (gpu::BallState& b : mStats.balls)
        {
            b.position = b.position - moved;
        }
    }
}

void DynamicScene::ChangeMover(u32 mover, bool atOnce)
{
    mMoverChanges[mover] |= u8(kMoverMoved | (atOnce ? kMoverAtOnce : 0u));
    mMoversDirty = true;
    mMoversCame = mMoversCame || atOnce;
}

// Adds where a mover in sight is, `local` its transform as the GPU has it: relative to the render origin.
void DynamicScene::AddPlace(const SceneDesc& scene, u32 mover, const float (&local)[3][4], const WorldPosition& origin,
                            WorldBox& box) const
{
    const u32 instance = scene.firstMover + mover;
    InstanceBounds at = mMeshBounds[scene.instances[instance].mesh];
    if (mMoverData[mover].flags & gpu::kInstanceSkinned)
    {
        const hlsl::float4 sphere = mFigures->PosedSphere(instance);
        const float3 centre(sphere.x, sphere.y, sphere.z);
        at = {centre - sphere.w, centre + sphere.w};
    }
    at = TransformBounds(at, local);
    at = {hlsl::max(at.min, float3(-kMoverReach)), hlsl::min(at.max, float3(kMoverReach))};
    if (at.min.x <= at.max.x && at.min.y <= at.max.y && at.min.z <= at.max.z)
    {
        box.Add({origin + at.min, origin + at.max});
    }
}

// GpuScene::moversMin and moversMax, relative to the render origin the movers were written for.
void DynamicScene::ShowPlaces()
{
    mShown.moversMin = (mMoverPlaces.lo - mMoverOrigin).ToFloat();
    mShown.moversMax = (mMoverPlaces.hi - mMoverOrigin).ToFloat();
}

void DynamicScene::WriteMover(const SceneDesc& scene, u32 mover, const WorldPosition& origin, WorldBox& box)
{
    const u32 instance = scene.firstMover + mover;
    const Instance& source = scene.instances[instance];
    // Only the transform and material enter MakeInstanceData. Copying the name could allocate every frame.
    Instance pose;
    pose.material = source.material;
    std::memcpy(pose.transform, source.transform, sizeof(pose.transform));
    const float3 point(pose.transform[0][3], pose.transform[1][3], pose.transform[2][3]);
    const float3 local = (scene.origin + point - origin).ToFloat();
    pose.transform[0][3] = local.x;
    pose.transform[1][3] = local.y;
    pose.transform[2][3] = local.z;

    // Out of sight it has no BLAS: the TLAS leaves such an instance out, wherever it lies.
    u8* const desc = mMoverDescs.data() + u64(mover) * rhi::kTlasInstanceBytes;
    const u32 id = instance | (source.hidden ? 0u : MoverMask(scene.materials[source.material])) << 24;
    const u64 blas = source.hidden ? 0u : mMoverBlas[mover];
    std::memcpy(desc, pose.transform, sizeof(pose.transform));
    std::memcpy(desc + kIdInDesc, &id, sizeof(id));
    std::memcpy(desc + kBlasInDesc, &blas, sizeof(blas));

    gpu::InstanceData& last = mMoverData[mover];
    gpu::InstanceData next = MakeInstanceData(pose, last.vertexBuffer, last.indexBuffer);
    next.flags = (last.flags & ~gpu::kInstanceHidden) | (source.hidden ? gpu::kInstanceHidden : 0u);
    if (next.flags & gpu::kInstanceSkinned)
    {
        next.normalToWorld0.w = mFigures->PreviousIndex(instance);
    }
    if (!source.hidden)
    {
        AddPlace(scene, mover, pose.transform, origin, box);
    }
    u8& changes = mMoverChanges[mover];
    if ((changes & (kMoverMoved | kMoverAtOnce)) == kMoverMoved)
    {
        // The previous camera has already been rebased to this origin. Apply the same change to the previous pose.
        const float3 previous(last.objectToWorld0.w, last.objectToWorld1.w, last.objectToWorld2.w);
        const float3 rebased = (mMoverOrigin + previous - origin).ToFloat();
        next.previousToWorld0 = last.objectToWorld0;
        next.previousToWorld1 = last.objectToWorld1;
        next.previousToWorld2 = last.objectToWorld2;
        next.previousToWorld0.w = rebased.x;
        next.previousToWorld1.w = rebased.y;
        next.previousToWorld2.w = rebased.z;
    }
    changes = changes & kMoverMoved ? kMoverSettles : u8(0);
    last = next;
}

void DynamicScene::UploadMovers(FrameContext& context, rdg::BufferRef descs, rdg::BufferRef instances)
{
    AIR_PROFILE_SCOPE("Dynamics.UploadMovers");
    const SceneDesc& scene = *context.scene.desc;
    const WorldPosition origin = context.scene.origin;
    const u32 count = u32(mMoverData.size());
    const bool all = mMoverOrigin != origin;
    const bool moved = mMoversDirty || all; // else motion ends, and the TLAS is as it was
    mMoverRuns.clear();
    u32 changed = 0;
    for (u32 i = 0; i < count; ++i)
    {
        if (!all && mMoverChanges[i] == 0)
        {
            continue;
        }
        ++changed;
        if (mMoverRuns.empty() || i - mMoverRuns.back().second > kMoverGap)
        {
            mMoverRuns.emplace_back(i, i + 1);
        }
        mMoverRuns.back().second = i + 1;
    }
    const auto write = [&](WorldBox& box, u32 i)
    {
        if (all || mMoverChanges[i] != 0)
        {
            WriteMover(scene, i, origin, box);
        }
    };
    if (changed >= kParallelMovers)
    {
        context.tasks.ParallelForWithContext(count, mMoverBoxes, write, 256);
    }
    else
    {
        mMoverBoxes.assign(1, {});
        for (const auto& [first, end] : mMoverRuns)
        {
            for (u32 i = first; i < end; ++i)
            {
                write(mMoverBoxes.front(), i);
            }
        }
    }
    u32 total = 0;
    for (const auto& [first, end] : mMoverRuns)
    {
        total += end - first;
    }
    const auto upload = [&](const void* data, u64 stride)
    {
        const rdg::UploadAllocator::Allocation memory = context.graph.AllocateUpload(total * stride, 16);
        u8* out = static_cast<u8*>(memory.cpu);
        for (const auto& [first, end] : mMoverRuns)
        {
            std::memcpy(out, static_cast<const u8*>(data) + first * stride, (end - first) * stride);
            out += (end - first) * stride;
        }
        return memory;
    };
    const rdg::UploadAllocator::Allocation data = upload(mMoverData.data(), sizeof(gpu::InstanceData));
    const rdg::UploadAllocator::Allocation tlas =
        moved ? upload(mMoverDescs.data(), rhi::kTlasInstanceBytes) : rdg::UploadAllocator::Allocation{};
    context.graph.AddPass(
        "Dynamics.Movers", rdg::PassFlags::Copy,
        [&](rdg::PassBuilder& b)
        {
            b.Write(instances, Access::CopyDst);
            if (moved)
            {
                b.Write(descs, Access::CopyDst);
            }
        },
        [data, tlas, descs, instances, moved, firstMover = u64(scene.firstMover),
         runs = std::span<const std::pair<u32, u32>>(mMoverRuns)](rdg::PassContext& ctx)
        {
            const auto copy = [&](rdg::BufferRef buffer, const rdg::UploadAllocator::Allocation& from, u64 stride)
            {
                u64 at = from.offset;
                for (const auto& [first, end] : runs)
                {
                    const u64 bytes = (end - first) * stride;
                    ctx.cmd.CopyBuffer(ctx.Get(buffer), (firstMover + first) * stride, from.buffer, at, bytes);
                    at += bytes;
                }
            };
            copy(instances, data, sizeof(gpu::InstanceData));
            if (moved)
            {
                copy(descs, tlas, rhi::kTlasInstanceBytes);
            }
        });
    mMoverOrigin = origin;
    for (const WorldBox& box : mMoverBoxes)
    {
        mMoverPlaces.Add(box);
    }
    ShowPlaces();
    mMoversMovedLast = mMoversDirty;
    mMoversDirty = false;
}

void DynamicScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    AIR_PROFILE_SCOPE("Dynamics.AddFramePasses");
    rdg::RenderGraph& graph = context.graph;
    const u64 frame = ++mFrame;
    if (!mReadbacks.empty())
    {
        ReadStats(frame);
    }
    if (mSimulated && !mPipelinesLoaded)
    {
        const std::filesystem::path dir = shaderRoot / "renderer";
        mBodiesPipeline.Load(mDevice, dir, "DynamicsBodies.cs", "Dynamics.Bodies", sizeof(gpu::DynamicsConstants));
        mLeavesPipeline.Load(mDevice, dir, "DynamicsLeaves.cs", "Dynamics.Leaves", sizeof(gpu::DynamicsConstants));
        mShiftPipeline.Load(mDevice, dir, "DynamicsShift.cs", "Dynamics.Shift", sizeof(gpu::DynamicsShiftConstants));
        mPipelinesLoaded = true;
        if (mSimulated &&
            !(mBodiesPipeline.IsAvailable() && mLeavesPipeline.IsAvailable() && mShiftPipeline.IsAvailable()))
        {
            AIR_LOG(Warning, "Dynamics",
                    "the dynamics' shaders are missing in {} (build the renderer's shaders): "
                    "nothing moves",
                    dir.string());
            mSimulated = false;
            mStats.simulated = false;
        }
    }

    // A clustered scene's ground is there once its coarsest groups are: nothing steps before. The dropped leaves are
    // put on the ground once streaming has settled (or after kStartFrames), from a TLAS built since: until then the cut
    // under the leaves out of the camera's sight is still the coarse one (the detail grid's groups are coming in), with
    // gaps between its meshes that leaves fell through to the valley.
    constexpr u32 kStartFrames = 240;
    bool ready = mSimulated;
    if (mClusters && !mStarted)
    {
        const bool coarse = mClusters->CoarseReady();
        mCoarseFrames = coarse ? mCoarseFrames + 1 : 0;
        mSettledFrames = coarse && !mClusters->IsStreaming() ? mSettledFrames + 1 : 0;
        ready = ready && coarse && (mSettledFrames > 2 || mCoarseFrames > kStartFrames);
    }
    else if (mClusters)
    {
        ready = ready && mClusters->CoarseReady();
    }
    // The bodies float on the sea the frame before made (its passes run after the steps): nothing steps until it has
    // made one, or a leaf dropped then would find no water (lost over the open sea, laid on the seabed over a terrain).
    ready = ready && (!mOcean || mOcean->Built());
    const float frameSeconds = ready ? std::clamp(mTimeStep, 0.0f, 0.05f) : 0.0f;
    const u32 substeps = frameSeconds > 0.0f
                             ? std::clamp(u32(std::ceil(frameSeconds * 240.0f - 1e-3f)), 1u, gpu::kMaxDynamicsSubsteps)
                             : 0u;
    // Quiet: nothing awake as of the last readback and nothing to stir it (no wind, waves, feet or throw), so a frame's
    // steps would change nothing (and an accumulating render goes on accumulating).
    bool ballsAwake = false;
    bool ballPresent = false;
    for (const gpu::BallState& b : mStats.balls)
    {
        // A sleeping ball can refloat. An unused slot or a lost ball cannot.
        if (b.radius > 0.0f && (b.flags & gpu::kBodyLost) == 0u)
        {
            ballPresent = true;
            ballsAwake = ballsAwake || (b.flags & gpu::kBodyAsleep) == 0u;
        }
    }
    const bool waves = mOcean && mOcean->LastTimeStep() > 0.0f && (mLeafCount > 0 || ballPresent);
    const bool quiet = mStats.frame > 0 && mStats.awakeLeaves == 0 && mStats.movedLeaves == 0 && !ballsAwake &&
                       mWind.speed <= 0.0f && !mWalker && mThrows.empty() && !waves;
    const bool start = ready && !mStarted;
    const bool steps = ready && (start || !mThrows.empty() || (substeps > 0 && !quiet));
    // Moving: as of the last readback something was awake or had moved, or a ball is thrown, or nothing was read back
    // yet; held for a readback's latency (a ball thrown shows in the readback of its frame). Its steps move instances:
    // the TLAS is built again and an accumulated image starts again. Otherwise the wind and the feet still step every
    // frame, to wake what they stir: what wakes has moved a few millimetres when the next readback brings it into the
    // TLAS and restarts the accumulation, which goes on while the wind blows over leaves it cannot lift.
    if (start || !mThrows.empty() || mStats.frame == 0 || mStats.awakeLeaves > 0 || mStats.movedLeaves > 0 ||
        ballsAwake)
    {
        mMovingUntil = frame + mDevice.GetFramesInFlight() + 1;
    }
    if (!mThrows.empty() || ballsAwake)
    {
        mBallsMoveUntil = frame + mDevice.GetFramesInFlight() + 1;
    }
    const bool moving = steps && frame <= mMovingUntil;
    const bool run = steps || (ready && mMovedLast);
    mStarted = mStarted || ready;
    mMovedLast = steps;

    gpu::DynamicsFrame f{};
    if (run)
    {
        mClock.Advance(mWind, substeps > 0 ? frameSeconds : 0.0);
        mSimulatedSeconds += substeps > 0 ? frameSeconds : 0.0;
        f.tlas = mDevice.GetBindlessSRV(mTlas);
        f.instances = mDevice.GetBindlessUAV(mInstances);
        f.descs = mDevice.GetBindlessUAV(mClusters ? mClusters->RegularDescs() : mRegularDescs);
        f.leaves = mDevice.GetBindlessUAV(mLeaves);
        f.shapes = mDevice.GetBindlessSRV(mShapes);
        f.balls = mDevice.GetBindlessUAV(mBalls);
        f.colliders = mDevice.GetBindlessUAV(mColliders);
        f.walker = mDevice.GetBindlessUAV(mWalkerState);
        f.counters = mDevice.GetBindlessUAV(mCounters);
        f.firstLeaf = mFirstLeaf;
        f.leafCount = mLeafCount;
        f.firstBall = mFirstBall;
        f.ballCount = mBallCount;
        f.throwCount = u32(std::min<size_t>(mThrows.size(), gpu::kMaxThrows));
        for (u32 i = 0; i < f.throwCount; ++i)
        {
            f.throws[i] = mThrows[i];
        }
        mThrows.erase(mThrows.begin(), mThrows.begin() + f.throwCount);
        f.walkerOn = mWalker ? 1u : 0u;
        f.substeps = steps ? substeps : 0u;
        f.timeStep = steps && substeps > 0 ? frameSeconds / float(substeps) : 0.0f;
        f.leafDensity = mLeafDensity;
        f.ballMass = mBallMass;
        f.bottom = float(double(mBottom) - mMovedFrom.y); // (the description's: the GPU's heights are the origin's)
        f.walkerEyes = mWalkerEyes.value_or(
            float3(context.camera.position.x, context.camera.position.y, context.camera.position.z));
        f.frame = u32(frame);
        f.time = float(std::fmod(mSimulatedSeconds, 3600.0));
        f.detailGrid = mDetailGrid.IsValid() ? mDevice.GetBindlessUAV(mDetailGrid) : gpu::kNoDetailGrid;
        f.traceShift = mSimulated ? mShift : float3(0.0f, 0.0f, 0.0f); // (Dynamics.Shift runs first)
        // The sea as the last frame made it (its passes run after the steps; none before its first frame).
        f.sea = mOcean && mOcean->Built() ? mDevice.GetBindlessSRV(mOcean->Info()) : gpu::kNoSea;
        f.seaStep = mOcean ? mOcean->LastTimeStep() : 0.0f;
        f.seaTranslation = mOcean ? mOcean->LastTranslation() : float3(0.0f, 0.0f, 0.0f);
        f.wind = MakeWindData(mWind, mClock);
        PlaceWind(f.wind, mMovedFrom.x, mMovedFrom.y, mMovedFrom.z);
    }

    const auto import = [&](rhi::BufferHandle b, Access access) { return graph.ImportBuffer(b, access, access); };
    // A terrain's passes, after the steps (TerrainScene): its BLAS when they built it again, which the TLAS reads. They
    // write the TLAS's token too, and their InstanceData where the render origin moved (into `sceneInstances`, else an
    // import of their own handed back), which a TLAS built after them reads.
    rdg::BufferRef descs, instances, leaves, balls, colliders, walker; // (imported below, in frames that step)
    // In frames that step, the bodies press the ground (TerrainScene's deformation) within regions around those that
    // may touch it: the walker's feet while it walks (and a second after: its last steps settle), the balls awake as
    // of the last readback, as far as they may have gone since; none far above the terrain (its nodes there would be
    // made again for nothing).
    const auto terrainPasses = [&](rdg::BufferRef token, rdg::BufferRef& sceneInstances, bool bodies)
    {
        if (!mTerrain)
        {
            return rdg::BufferRef{};
        }
        TerrainScene::Handover handover{.instances = sceneInstances, .tlasToken = token};
        mStampRegions.clear();
        if (bodies && balls.IsValid() && colliders.IsValid())
        {
            // How high a point (the render origin's coordinates) lies above the terrain's heightfield.
            const Terrain& ground = mTerrain->GetTerrain();
            const auto above = [&](float3 p)
            {
                const double x = double(p.x) + mMovedFrom.x;
                const double z = double(p.z) + mMovedFrom.z;
                if (!ground.Contains(float(x), float(z)))
                {
                    return 1e30f;
                }
                return float(double(p.y) + mMovedFrom.y - double(ground.HeightAt(float(x), float(z))));
            };
            if (mWalker)
            {
                const float3 eyes = mWalkerEyes.value_or(context.camera.position);
                if (hlsl::length(eyes - mLastEyes) > 1e-4f || mWalkerActiveUntil == 0)
                {
                    mWalkerActiveUntil = frame + 60;
                }
                mLastEyes = eyes;
                constexpr float kStands = 2.6f; // the walker stands where its eyes are within 2.5 m of the ground
                if (frame <= mWalkerActiveUntil && above(eyes) < kStands)
                {
                    constexpr float kReach =
                        0.8f; // metres from the eyes to a foot (a quarter stride, the heel), and more
                    mStampRegions.push_back({eyes.x - kReach, eyes.z - kReach, eyes.x + kReach, eyes.z + kReach});
                }
            }
            const float latency = float(mDevice.GetFramesInFlight() + 2) * std::clamp(mTimeStep, 0.0f, 0.05f);
            for (const gpu::BallState& b : mStats.balls)
            {
                const float reach = b.radius + hlsl::length(b.velocity) * latency + 0.25f;
                if (b.radius > 0.0f && (b.flags & (gpu::kBodyAsleep | gpu::kBodyLost)) == 0u &&
                    above(b.position) < reach + 0.5f)
                {
                    mStampRegions.push_back(
                        {b.position.x - reach, b.position.z - reach, b.position.x + reach, b.position.z + reach});
                }
            }
            handover.colliders = colliders;
            handover.balls = balls;
            handover.walkerFeet = mWalker ? gpu::kWalkerFeet : 0u;
            handover.ballCount = mBallCount;
            handover.stampRegions = mStampRegions;
        }
        const rdg::BufferRef blas = mTerrain->AddTerrainPasses(context, shaderRoot, handover);
        sceneInstances = handover.instances;
        return blas;
    };
    const auto terrainMoved = [&] { return mTerrain && mTerrain->Moved(); };
    // The sea's passes, after the terrain's, as theirs (OceanScene).
    const auto oceanPasses = [&](rdg::BufferRef token, rdg::BufferRef& sceneInstances)
    {
        if (!mOcean)
        {
            return rdg::BufferRef{};
        }
        OceanScene::Handover handover{.instances = sceneInstances, .tlasToken = token};
        const rdg::BufferRef blas = mOcean->AddOceanPasses(context, shaderRoot, handover);
        sceneInstances = handover.instances;
        return blas;
    };
    const auto oceanMoved = [&] { return mOcean && mOcean->Moved(); };
    // Without clustered meshes: the regular instances' TLAS instances and InstanceData after the render origin moved
    // (MoveRegular), before the TLAS is built from them. True when it wrote them.
    const auto placeRegular = [&](rdg::BufferRef& regularDescs, rdg::BufferRef& sceneInstances)
    {
        if (mRegularMoves.empty())
        {
            return false;
        }
        if (!regularDescs.IsValid())
        {
            regularDescs = import(mRegularDescs, Access::SRVCompute);
        }
        if (!sceneInstances.IsValid())
        {
            sceneInstances = import(mInstances, Access::SRVCompute);
        }
        UploadRegularMoves(graph, regularDescs, sceneInstances, mRegularData, mRegularMoves, mRegularRanges);
        return true;
    };
    // The TLAS from the regular instances (without clustered meshes): a refit (TlasRefits) unless its instances are
    // `others` than the last build's: the render origin moved them all, or movers came, went or jumped (the bodies hide
    // with a mask of 0, keeping their BLAS).
    const auto buildTlas = [&](rdg::BufferRef descs, rdg::BufferRef token, rdg::BufferRef instances,
                               rdg::BufferRef terrainBlas, rdg::BufferRef oceanBlas, bool others)
    {
        const rdg::BufferRef scratch = import(mTlasScratch, Access::UAVCompute);
        const rhi::AccelStructHandle tlas = mTlas;
        const u32 count = mRegularCount;
        const bool refit = mTlasRefits.Next(!others);
        graph.AddPass(
            "Dynamics.BuildTlas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(descs, Access::SRVCompute);
                if (instances.IsValid())
                {
                    b.Read(instances, Access::SRVCompute);
                }
                if (terrainBlas.IsValid())
                {
                    b.Read(terrainBlas, Access::AccelStructRead);
                }
                if (oceanBlas.IsValid())
                {
                    b.Read(oceanBlas, Access::AccelStructRead);
                }
                b.Write(scratch, Access::UAVCompute);
                b.Write(token, Access::UAVCompute); // what the compute queue's tracers wait for
            },
            [tlas, descs, scratch, count, refit](rdg::PassContext& ctx)
            { ctx.cmd.BuildTlasFromBuffer(tlas, ctx.Get(descs), 0, count, ctx.Get(scratch), refit); });
        context.blackboard.SetBuffer(slots::kSceneTlasBuilt, token);
    };
    std::optional<ClusterScene::Traced> traced;
    ClusterScene::DynamicInput clusterInput;
    if (mClusters)
    {
        traced = mClusters->ImportTraced(graph);
        if (mDetailGrid.IsValid())
        {
            if (mDetailMarked && frame >= mDetailVersionFrame + kDetailFrames)
            {
                ++mDetailVersion;
                mDetailVersionFrame = frame;
                mDetailMarked = false;
            }
            clusterInput.detailGrid = import(mDetailGrid, Access::SRVCompute);
            clusterInput.detailGridIndex = mDevice.GetBindlessSRV(mDetailGrid);
            clusterInput.detailVersion = mDetailVersion;
        }
    }
    // The render origin moved: every body moves by it first, whether or not the bodies step this frame (they were made,
    // and some may have moved, in the coordinates before; the CPU left their instances to this pass).
    const bool shift = mSimulated && (mShift.x != 0.0f || mShift.y != 0.0f || mShift.z != 0.0f);
    if (mFigures && mFigures->Prepare(context, shaderRoot))
    {
        const SceneDesc& scene = *context.scene.desc;
        for (const u32 posed : mFigures->Posed())
        {
            const Figure& figure = scene.figures[posed];
            for (u32 i = 0; i < figure.InstanceCount(); ++i)
            {
                ChangeMover(figure.FirstInstance() + i - scene.firstMover, false);
            }
            for (const FigureAttachment& attachment : figure.attachments)
            {
                ChangeMover(attachment.instance - scene.firstMover, false);
            }
        }
    }
    const bool uploadMovers =
        !mMoverData.empty() && (mMoversDirty || mMoversMovedLast || mMoverOrigin != context.scene.origin);
    if (run || shift || uploadMovers)
    {
        descs = traced ? traced->regularDescs : import(mRegularDescs, Access::SRVCompute);
        instances = import(mInstances, Access::SRVCompute);
    }
    if (run || shift)
    {
        leaves = import(mLeaves, Access::SRVCompute);
        balls = import(mBalls, Access::SRVCompute);
        colliders = import(mColliders, Access::SRVCompute);
        walker = import(mWalkerState, Access::SRVCompute);
    }
    if (shift)
    {
        const gpu::DynamicsShiftConstants c{
            .instances = mDevice.GetBindlessUAV(mInstances),
            .descs = mDevice.GetBindlessUAV(mClusters ? mClusters->RegularDescs() : mRegularDescs),
            .leaves = mDevice.GetBindlessUAV(mLeaves),
            .balls = mDevice.GetBindlessUAV(mBalls),
            .colliders = mDevice.GetBindlessUAV(mColliders),
            .walker = mDevice.GetBindlessUAV(mWalkerState),
            .detailGrid = mDetailGrid.IsValid() ? mDevice.GetBindlessUAV(mDetailGrid) : gpu::kNoDetailGrid,
            .firstLeaf = mFirstLeaf,
            .leafCount = mLeafCount,
            .firstBall = mFirstBall,
            .ballCount = mBallCount,
            .shift = mShift};
        const rhi::PipelineHandle pipeline = mShiftPipeline.Get(mDevice);
        const u32 groups = (std::max({mLeafCount, mBallCount, gpu::kMaxColliders}) + 63) / 64;
        graph.AddPass(
            "Dynamics.Shift", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Write(instances, Access::UAVCompute);
                b.Write(descs, Access::UAVCompute);
                b.Write(leaves, Access::UAVCompute);
                b.Write(balls, Access::UAVCompute);
                b.Write(colliders, Access::UAVCompute);
                b.Write(walker, Access::UAVCompute);
                if (clusterInput.detailGrid.IsValid())
                {
                    b.Write(clusterInput.detailGrid, Access::UAVCompute);
                }
            },
            [c, pipeline, groups](rdg::PassContext& ctx)
            {
                ctx.cmd.SetPipeline(pipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(groups, 1, 1);
            });
        mShift = {};
        // Every body moved in the TLAS: the clustered meshes' frame passes build it again from the instances so moved.
        clusterInput.moved = true;
        clusterInput.instances = instances;
    }
    const rdg::BufferRef token = traced ? traced->tlasToken : import(mTlasToken, Access::SRVCompute);
    if (run)
    {
        const rdg::BufferRef shapes = import(mShapes, Access::SRVCompute);
        context.blackboard.SetBuffer(slots::kDynamicsColliders, colliders);
        context.blackboard.SetValue(slots::kDynamicsColliderCount,
                                    mWalker || mBallCount ? gpu::kWalkerFeet + mBallCount : 0u);
        const rdg::BufferRef counters = import(mCounters, Access::SRVCompute);
        const rdg::UploadAllocator::Allocation data = graph.AllocateUpload(sizeof(f), 16);
        std::memcpy(data.cpu, &f, sizeof(f));
        const gpu::DynamicsConstants constants{.frameData = data.srv, .frameOffset = u32(data.offset)};
        const rhi::PipelineHandle bodiesPipeline = mBodiesPipeline.Get(mDevice);
        const rhi::PipelineHandle leavesPipeline = mLeavesPipeline.Get(mDevice);
        // The sea's fields the steps read (the last frame's), before its passes make this frame's.
        const OceanScene::Fields* sea = f.sea != gpu::kNoSea ? &mOcean->ImportFields(graph) : nullptr;
        // The steps trace the TLAS an earlier frame built: what it is made of is read before this frame changes it.
        auto traces = [&](rdg::PassBuilder& b)
        {
            if (sea)
            {
                OceanScene::DeclareFieldReads(b, *sea);
            }
            if (traced)
            {
                b.Read(traced->slots, Access::SRVCompute);
                b.Read(traced->pool, Access::SRVCompute);
                b.Read(traced->clasPool, Access::AccelStructRead);
                b.Read(traced->blas, Access::AccelStructRead);
                b.Read(traced->blasPool, Access::AccelStructRead);
                b.Read(traced->coarseBlas, Access::AccelStructRead);
                b.Read(traced->sharedBlas, Access::AccelStructRead);
            }
            b.Read(token, Access::SRVCompute);
            b.Write(instances, Access::UAVCompute);
            b.Write(descs, Access::UAVCompute);
            b.Write(colliders, Access::UAVCompute);
            b.Write(counters, Access::UAVCompute);
        };
        graph.AddPass(
            "Dynamics.Bodies", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                traces(b);
                b.Write(balls, Access::UAVCompute);
                b.Write(walker, Access::UAVCompute);
            },
            [constants, bodiesPipeline](rdg::PassContext& ctx)
            {
                ctx.cmd.SetPipeline(bodiesPipeline);
                ctx.cmd.PushConstants(&constants, sizeof(constants));
                ctx.cmd.Dispatch(1, 1, 1);
            });
        if (mLeafCount > 0)
        {
            const u32 groups = (mLeafCount + 63) / 64;
            graph.AddPass(
                "Dynamics.Leaves", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
                [&](rdg::PassBuilder& b)
                {
                    traces(b);
                    b.Write(leaves, Access::UAVCompute);
                    b.Read(shapes, Access::SRVCompute);
                    if (clusterInput.detailGrid.IsValid())
                    {
                        b.Write(clusterInput.detailGrid, Access::UAVCompute);
                    }
                },
                [constants, leavesPipeline, groups](rdg::PassContext& ctx)
                {
                    ctx.cmd.SetPipeline(leavesPipeline);
                    ctx.cmd.PushConstants(&constants, sizeof(constants));
                    ctx.cmd.Dispatch(groups, 1, 1);
                });
        }
        Readback& r = mReadbacks[frame % mReadbacks.size()];
        const rdg::BufferRef readback = import(r.buffer, Access::CopyDst);
        const u32 ballBytes = mBallCount * u32(sizeof(gpu::BallState));
        graph.AddPass(
            "Dynamics.Readback", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
            [&](rdg::PassBuilder& b)
            {
                b.Read(counters, Access::CopySrc);
                b.Read(balls, Access::CopySrc);
                b.Write(readback, Access::CopyDst);
            },
            [readback, counters, balls, ballBytes](rdg::PassContext& ctx)
            {
                ctx.cmd.CopyBuffer(ctx.Get(readback), 0, ctx.Get(counters), 0, sizeof(gpu::DynamicsCounters));
                if (ballBytes > 0)
                {
                    ctx.cmd.CopyBuffer(ctx.Get(readback), sizeof(gpu::DynamicsCounters), ctx.Get(balls), 0, ballBytes);
                }
            });
        r.frame = frame;
        r.simulatedSeconds = float(mSimulatedSeconds);
        r.movedFrom = mMovedFrom;
    }

    if (mFigures)
    {
        mFigures->AddPasses(context, token);
    }
    if (moving || mMoversDirty)
    {
        ++mShown.motionVersion;
    }
    if (mMoversDirty || (steps && frame <= mBallsMoveUntil))
    {
        ++mShown.castersVersion;
    }
    const bool moversCame = std::exchange(mMoversCame, false);
    if (uploadMovers)
    {
        // After the simulation has traced the previous frame. The first still frame also writes the poses, to
        // clear their motion vectors. The TLAS pass brings InstanceData back into SRVCompute before shading.
        UploadMovers(context, descs, instances);
    }
    const rdg::BufferRef terrainBlas = terrainPasses(token, instances, steps);
    const rdg::BufferRef oceanBlas = oceanPasses(token, instances);
    const bool oceanChanged = mOcean && mOcean->TracedChanged(); // it came into the TLAS or left it
    if (mClusters)
    {
        clusterInput.moved = clusterInput.moved || moving || uploadMovers;
        clusterInput.came = moversCame;
        clusterInput.instances = instances;
        clusterInput.terrainBlas = terrainBlas;
        clusterInput.oceanBlas = oceanBlas;
        clusterInput.ocean = oceanChanged ? mOcean : nullptr;
        mClusters->AddFramePasses(context, shaderRoot, clusterInput);
    }
    else if (const bool originMoved = placeRegular(descs, instances) || shift || terrainMoved() || oceanMoved();
             originMoved || moving || uploadMovers || terrainBlas.IsValid() || oceanBlas.IsValid() || oceanChanged)
    {
        if (!descs.IsValid())
        {
            descs = import(mRegularDescs, Access::SRVCompute);
        }
        if (oceanChanged)
        {
            mOcean->AddTlasInstance(graph, descs, mRegularCount);
        }
        buildTlas(descs, token, instances, terrainBlas, oceanBlas, originMoved || moversCame || oceanChanged);
    }
}

} // namespace air::renderer
