// Streamed clustered instances (ClusterScene.h, ClusterStreaming; docs/architecture.md §8.29): slots after the fixed
// instances, which a world's cells take and give back between frames. Every table indexed by clustered instance has
// room for them from the start (the instance table, the BLAS records, blocks, pick hashes, verdicts, the TLAS
// instances, the scene's InstanceData and light offsets): an empty slot is an inactive instance (no cut, inactive in
// the TLAS), and a frame writes only the slots that changed hands. A partitioned TLAS gives each cell a partition of
// its own: the cell's instances are written into it as they come and into the global partition, disabled, as they go,
// and only the partitions that changed are built again.

#include "ClusterScene.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/shader/WorldShared.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>

namespace air::renderer
{

using rhi::Access;

void ClusterScene::SetUpStreaming(const ClusterStreaming& streaming, std::span<const Material> materials,
                                  std::span<const u32> tlasPartitions)
{
    mFixedInstances = u32(mInstances.size());
    mFixedTranslations.resize(mFixedInstances);
    for (u32 i = 0; i < mFixedInstances; ++i)
    {
        const ClusterInstance& in = mInstances[i];
        mFixedTranslations[i] = {in.transform[0][3], in.transform[1][3], in.transform[2][3]};
    }
    if (!tlasPartitions.empty()) // the clustered instances' (CreateResources checks the count)
    {
        AIR_CHECK(tlasPartitions.size() >= mRegularCount, "{} TLAS partitions for {} regular instances",
                  tlasPartitions.size(), mRegularCount);
        mInstancePartitions.assign(tlasPartitions.begin() + mRegularCount, tlasPartitions.end());
        mFreePartitions.resize(streaming.partitions);
        std::iota(mFreePartitions.begin(), mFreePartitions.end(), streaming.firstPartition); // a min-heap already
        mWorldPartitionEnd = streaming.firstPartition + streaming.partitions;
    }
    mStreamedCapacity = streaming.capacity;
    if (mStreamedCapacity == 0)
    {
        return;
    }
    const u32 meshCount = u32(mGeometry->meshes.size());
    AIR_CHECK(streaming.materialBase.size() == meshCount, "{} streamed material bases for {} clustered meshes",
              streaming.materialBase.size(), meshCount);
    AIR_CHECK(u64(mFirstTlasIndex) + mFixedInstances + mStreamedCapacity <= (1u << 24),
              "{} streamed instance slots after {} instances: TLAS instance IDs have 24 bits", mStreamedCapacity,
              mFirstTlasIndex + mFixedInstances);
    // A mesh's instances share its material base (its clusters' slots carry it): the fixed instances' if they have one.
    mStreamedMeshes.assign(meshCount, 0);
    mStreamedMost.assign(meshCount, 0);
    u32 first = gpu::kInvalidIndex;
    for (u32 mesh = 0; mesh < meshCount; ++mesh)
    {
        const u32 base = streaming.materialBase[mesh];
        if (base == gpu::kInvalidIndex)
        {
            continue;
        }
        u32& shared = mMeshMaterialBase[mesh];
        if (shared == ~0u)
        {
            shared = base;
        }
        else if (shared != base)
        {
            AIR_LOG(Warning, "Clusters",
                    "mesh {}'s streamed instances use other materials than its fixed ones: all "
                    "take the fixed ones'",
                    mesh);
        }
        const ClusteredMesh& m = mGeometry->meshes[mesh];
        for (const u32 part : m.partMaterials)
        {
            AIR_CHECK(u64(shared) + part < materials.size(), "mesh {}'s part material {} is past the {} materials",
                      mesh, shared + part, materials.size());
        }
        mStreamedMeshes[mesh] = 1;
        const u32 most = mesh < streaming.meshInstances.size() ? streaming.meshInstances[mesh] : 0;
        mStreamedMost[mesh] = most > 0 ? std::min(most, mStreamedCapacity) : mStreamedCapacity;
        first = std::min(first, mesh); // (its flags: CreateResources, mMeshFoliage and mMeshCutout)
    }
    AIR_CHECK(first != gpu::kInvalidIndex, "streamed instance slots without a mesh they may hold");
    // The empty slots hold an instance of a streamed mesh at the origin (never drawn: kClusterInstanceInactive).
    ClusterInstance empty;
    empty.mesh = first;
    empty.materialBase = mMeshMaterialBase[first];
    mInstances.resize(size_t(mFixedInstances) + mStreamedCapacity, empty);
    mFreeSlots.resize(mStreamedCapacity);
    std::iota(mFreeSlots.begin(), mFreeSlots.end(), mFixedInstances); // ascending: a min-heap already
    mSlotActive.assign(mStreamedCapacity, 0);
    mSlotDropped.assign(mStreamedCapacity, 0);
    mSlotFrame.assign(mStreamedCapacity, 0);
}

u32 ClusterScene::FreeSlots()
{
    // Slots given back kSlotQuarantine frames ago are free again.
    while (!mQuarantine.empty() && mQuarantine.front().second + kSlotQuarantine <= mFrame + 1)
    {
        mFreeSlots.push_back(mQuarantine.front().first);
        std::push_heap(mFreeSlots.begin(), mFreeSlots.end(), std::greater<>{});
        mQuarantine.pop_front();
    }
    return u32(mFreeSlots.size());
}

bool ClusterScene::AddPartition(u32& partition)
{
    partition = rhi::kPtlasGlobalPartition;
    if (mInstancePartitions.empty())
    {
        return true;
    }
    while (!mPartitionQuarantine.empty() && mPartitionQuarantine.front().second + kPartitionQuarantine <= mFrame + 1)
    {
        mFreePartitions.push_back(mPartitionQuarantine.front().first);
        std::push_heap(mFreePartitions.begin(), mFreePartitions.end(), std::greater<>{});
        mPartitionQuarantine.pop_front();
    }
    if (mFreePartitions.empty())
    {
        return false;
    }
    std::pop_heap(mFreePartitions.begin(), mFreePartitions.end(), std::greater<>{});
    partition = mFreePartitions.back();
    mFreePartitions.pop_back();
    return true;
}

void ClusterScene::RemovePartition(u32 partition)
{
    if (!mInstancePartitions.empty() && partition != rhi::kPtlasGlobalPartition)
    {
        AIR_CHECK(partition < mWorldPartitionEnd, "TLAS partition {} is no cell's", partition);
        mPartitionQuarantine.emplace_back(partition, mFrame + 1);
    }
}

u32 ClusterScene::AddInstance(const ClusterInstance& instance, u32 partition)
{
    if (FreeSlots() == 0)
    {
        return gpu::kInvalidIndex;
    }
    AIR_CHECK(instance.mesh < mStreamedMeshes.size() && mStreamedMeshes[instance.mesh] != 0,
              "streamed instance '{}' of mesh {}, which no streamed slot may hold", instance.name, instance.mesh);
    std::pop_heap(mFreeSlots.begin(), mFreeSlots.end(), std::greater<>{});
    const u32 slot = mFreeSlots.back();
    mFreeSlots.pop_back();
    ClusterInstance& in = mInstances[slot];
    in = instance;
    in.materialBase = mMeshMaterialBase[instance.mesh];
    mSlotActive[slot - mFixedInstances] = 1;
    mSlotDropped[slot - mFixedInstances] = 0;
    mSlotFrame[slot - mFixedInstances] = mFrame + 1; // the first frame that draws it
    if (!mInstancePartitions.empty())
    {
        AIR_CHECK(partition < mWorldPartitionEnd, "streamed instance '{}' in TLAS partition {}, no cell's",
                  instance.name, partition);
        mInstancePartitions[slot] = partition;
    }
    mInstanceUpdates.push_back(slot);
    mCasterChanges.push_back(ClusterInstanceBounds(mGeometry->meshes[in.mesh], in));
    ++mStreamedActive;
    if (mStreamedSways && in.sway.Moves())
    {
        *mStreamedSways = true;
    }
    return slot;
}

void ClusterScene::RemoveInstance(u32 slot)
{
    AIR_CHECK(slot >= mFixedInstances && slot < mInstances.size() && mSlotActive[slot - mFixedInstances] != 0,
              "clustered instance {} is no streamed instance", slot);
    mSlotActive[slot - mFixedInstances] = 0;
    mSlotFrame[slot - mFixedInstances] = mFrame + 1; // the first frame without it
    if (!mInstancePartitions.empty())
    {
        mInstancePartitions[slot] = rhi::kPtlasGlobalPartition;
    }
    mQuarantine.emplace_back(slot, mFrame + 1);
    mInstanceUpdates.push_back(slot);
    if (mSlotDropped[slot - mFixedInstances] == 0) // a dropped one stopped casting when it dropped
    {
        mCasterChanges.push_back(ClusterInstanceBounds(mGeometry->meshes[mInstances[slot].mesh], mInstances[slot]));
    }
    --mStreamedActive;
}

void ClusterScene::MoveOrigin(const WorldPosition& origin, std::vector<gpu::InstanceData> regularData,
                              std::vector<u8> regularDescs, std::vector<std::pair<u32, u32>> ranges)
{
    mLastCameraPosition = (mCameraOrigin + mLastCameraPosition - origin).ToFloat();
    const float3 shift = (mCameraOrigin - origin).ToFloat();
    for (InstanceBounds& b : mCasterChanges) // recorded before the move, relative to the origin it left
    {
        b.min = b.min + shift;
        b.max = b.max + shift;
    }
    mCameraOrigin = origin;
    for (u32 i = 0; i < mFixedInstances; ++i)
    {
        const float3 t = mFixedTranslations[i];
        mInstances[i].transform[0][3] = float(double(t.x) - origin.x);
        mInstances[i].transform[1][3] = float(double(t.y) - origin.y);
        mInstances[i].transform[2][3] = float(double(t.z) - origin.z);
        mInstanceMoves.push_back(i);
    }
    // (A terrain's TLAS instance is the last regular one: its InstanceData lies after the clustered instances', and
    // TerrainScene writes it.)
    AIR_CHECK(regularDescs.size() == u64(mRegularCount) * rhi::kTlasInstanceBytes &&
                  regularData.size() <= mRegularCount,
              "the render origin moved {} regular instances of {}", regularData.size(), mRegularCount);
    mRegularData = std::move(regularData);
    mRegularMoves = std::move(regularDescs);
    mRegularRanges = std::move(ranges);
}

void ClusterScene::SetInstanceDropped(u32 slot, bool dropped)
{
    AIR_CHECK(slot >= mFixedInstances && slot < mInstances.size() && mSlotActive[slot - mFixedInstances] != 0,
              "clustered instance {} is no streamed instance", slot);
    if (mSlotDropped[slot - mFixedInstances] != u8(dropped))
    {
        mSlotDropped[slot - mFixedInstances] = u8(dropped);
        mInstanceMoves.push_back(slot);
        mCasterChanges.push_back(ClusterInstanceBounds(mGeometry->meshes[mInstances[slot].mesh], mInstances[slot]));
    }
}

float ClusterScene::ViewErrorAngle(float verticalFov, u32 renderHeight, u32 outputHeight) const
{
    return ClusterErrorAngles(mSettings, mSceneLodScale * mLodScale, verticalFov, renderHeight, outputHeight).view;
}

void ClusterScene::MoveInstance(u32 slot, const float transform[3][4])
{
    AIR_CHECK(slot >= mFixedInstances && slot < mInstances.size() && mSlotActive[slot - mFixedInstances] != 0,
              "clustered instance {} is no streamed instance", slot);
    std::memcpy(mInstances[slot].transform, transform, sizeof(mInstances[slot].transform));
    mInstanceMoves.push_back(slot);
}

std::span<const u32> ClusterScene::CurrentCounts(std::span<const u32> counts, u64 source)
{
    if (mStreamedCapacity == 0)
    {
        return counts;
    }
    // A slot that changed hands after the readback's frame: its count was the instance's before (or none's).
    mCountScratch.assign(counts.begin(), counts.end());
    for (u32 s = 0; s < mStreamedCapacity && mFixedInstances + s < mCountScratch.size(); ++s)
    {
        if (mSlotFrame[s] > source)
        {
            mCountScratch[mFixedInstances + s] = 0;
        }
    }
    return mCountScratch;
}

gpu::ClusterInstanceData ClusterScene::MakeClusterInstanceData(u32 slot) const
{
    const ClusterInstance& in = mInstances[slot];
    gpu::ClusterInstanceData d{};
    d.objectToWorld0 = hlsl::float4(in.transform[0][0], in.transform[0][1], in.transform[0][2], in.transform[0][3]);
    d.objectToWorld1 = hlsl::float4(in.transform[1][0], in.transform[1][1], in.transform[1][2], in.transform[1][3]);
    d.objectToWorld2 = hlsl::float4(in.transform[2][0], in.transform[2][1], in.transform[2][2], in.transform[2][3]);
    d.mesh = in.mesh;
    d.tlasIndex = mFirstTlasIndex + slot;
    const bool active = slot < mFixedInstances || mSlotActive[slot - mFixedInstances] != 0;
    const bool dropped = slot >= mFixedInstances && mSlotDropped[slot - mFixedInstances] != 0;
    d.flags = (mMeshFoliage[in.mesh] != 0 ? gpu::kClusterInstanceFoliage : 0u) |
              (mMeshCutout[in.mesh] != 0 ? gpu::kClusterInstanceCutout : 0u) |
              (in.sway.Moves() ? gpu::kClusterInstanceSways : 0u) | (active ? 0u : gpu::kClusterInstanceInactive) |
              (active && dropped ? gpu::kClusterInstanceDropped : 0u);
    for (int c = 0; c < 3; ++c)
    {
        const float x = in.transform[0][c];
        const float y = in.transform[1][c];
        const float z = in.transform[2][c];
        d.scale = std::max(d.scale, std::sqrt(x * x + y * y + z * z));
    }
    return d;
}

void UploadRegularMoves(rdg::RenderGraph& graph, rdg::BufferRef descs, rdg::BufferRef instances,
                        std::vector<gpu::InstanceData>& data, std::vector<u8>& moves,
                        std::vector<std::pair<u32, u32>>& ranges)
{
    for (const auto& [first, n] : ranges)
    {
        if (n == 0)
        {
            continue;
        }
        graph.UploadToBuffer(descs, u64(first) * rhi::kTlasInstanceBytes,
                             moves.data() + u64(first) * rhi::kTlasInstanceBytes, u64(n) * rhi::kTlasInstanceBytes);
        const u32 written = first < data.size() ? std::min(n, u32(data.size()) - first) : 0u;
        if (written > 0)
        {
            graph.UploadToBuffer(instances, u64(first) * sizeof(gpu::InstanceData), data.data() + first,
                                 u64(written) * sizeof(gpu::InstanceData));
        }
    }
    moves.clear();
    data.clear();
    ranges.clear();
}

rdg::BufferRef ClusterScene::AddInstanceUpdates(rdg::RenderGraph& graph, const std::filesystem::path& shaderRoot,
                                                rdg::BufferRef instanceTable, rdg::BufferRef regularDescs,
                                                const TlasRefs& tlas, const DynamicInput& dynamic)
{
    if (mInstanceUpdates.empty() && mInstanceMoves.empty() && mRegularMoves.empty())
    {
        return {};
    }
    AIR_PROFILE_SCOPE("Clusters.InstanceUpdates");
    std::sort(mInstanceUpdates.begin(), mInstanceUpdates.end());
    mInstanceUpdates.erase(std::unique(mInstanceUpdates.begin(), mInstanceUpdates.end()), mInstanceUpdates.end());
    // A slot that changed hands gives its block back: its BLAS was built for the instance before, and the new
    // generation keeps the GPU from keeping any of it (ClusterScan). Its record goes with this frame's.
    for (const u32 slot : mInstanceUpdates)
    {
        if (mBlasBlocks->Get(slot).capacity > 0)
        {
            mBlasBlocks->Free(slot, mFrame);
            QueueBlasRecord(slot);
        }
    }
    // Instances that only moved (the render origin) keep their BLAS: a record each, like the slots that changed hands.
    mInstanceUpdates.insert(mInstanceUpdates.end(), mInstanceMoves.begin(), mInstanceMoves.end());
    mInstanceMoves.clear();
    std::sort(mInstanceUpdates.begin(), mInstanceUpdates.end());
    mInstanceUpdates.erase(std::unique(mInstanceUpdates.begin(), mInstanceUpdates.end()), mInstanceUpdates.end());
    const u32 count = u32(mInstanceUpdates.size());
    const rdg::UploadAllocator::Allocation records =
        graph.AllocateUpload(std::max<u64>(u64(count) * gpu::kClusterInstanceRecordBytes, 16), 16);
    u8* out = static_cast<u8*>(records.cpu);
    for (u32 k = 0; k < count; ++k)
    {
        const u32 slot = mInstanceUpdates[k];
        gpu::ClusterInstanceRecord r{};
        r.cluster = MakeClusterInstanceData(slot);
        r.scene = MakeInstanceData(slot);
        if ((r.cluster.flags & gpu::kClusterInstanceHidden) != 0u) // (raster views skip it too)
        {
            r.scene.flags |= gpu::kInstanceHidden;
        }
        if (!mInstancePartitions.empty())
        {
            const ClusterInstance& in = mInstances[slot];
            const InstanceBounds bounds = ClusterInstanceBounds(mGeometry->meshes[in.mesh], in);
            r.boundsMin =
                hlsl::float4(bounds.min.x, bounds.min.y, bounds.min.z, std::bit_cast<float>(mInstancePartitions[slot]));
            r.boundsMax = hlsl::float4(bounds.max.x, bounds.max.y, bounds.max.z, 0.0f);
        }
        r.slot = slot;
        std::memcpy(out + u64(k) * gpu::kClusterInstanceRecordBytes, &r, sizeof(r));
    }
    mInstanceUpdates.clear();
    if (mInstanceUpdatePipeline.device == nullptr)
    {
        mInstanceUpdatePipeline.device = &mDevice;
        mInstanceUpdatePipeline.pipeline.Load(mDevice, shaderRoot / "renderer", "ClusterInstanceUpdate.cs",
                                              "Clusters.UpdateInstances", sizeof(gpu::ClusterInstanceUpdateConstants));
        AIR_CHECK(mInstanceUpdatePipeline.pipeline.IsAvailable(),
                  "the clustered meshes' shaders are missing in {} (build the renderer's shaders)",
                  (shaderRoot / "renderer").string());
    }
    const rhi::PipelineHandle pipeline = mInstanceUpdatePipeline.pipeline.Get(mDevice);
    // The scene's InstanceData: the dynamics' import where they run this frame, else one of its own.
    rdg::BufferRef sceneInstances = dynamic.instances;
    if (!sceneInstances.IsValid())
    {
        AIR_CHECK(mSceneInstances.IsValid(), "streamed clustered instances without the scene's InstanceData");
        sceneInstances = graph.ImportBuffer(mSceneInstances, Access::SRVCompute, Access::SRVCompute);
    }
    if (!mRegularMoves.empty())
    {
        // The render origin moved: the regular instances' TLAS instances and InstanceData (the first of the scene's).
        UploadRegularMoves(graph, regularDescs, sceneInstances, mRegularData, mRegularMoves, mRegularRanges);
    }
    if (count == 0)
    {
        ++*mVersion;
        return sceneInstances;
    }
    const gpu::ClusterInstanceUpdateConstants c{.records = records.srv,
                                                .offset = u32(records.offset),
                                                .count = count,
                                                .firstScene = mFirstTlasIndex,
                                                .firstTlas = mRegularCount};
    const bool partitioned = !mInstancePartitions.empty();
    AIR_CHECK(!partitioned || (tlas.descs.IsValid() && tlas.partitions.IsValid() && tlas.bounds.IsValid()),
              "streamed instances in a partitioned TLAS without its buffers");
    graph.AddPass(
        "Clusters.UpdateInstances", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Write(instanceTable, Access::UAVCompute);
            b.Write(sceneInstances, Access::UAVCompute);
            if (partitioned)
            {
                b.Write(tlas.descs, Access::UAVCompute);
                b.Write(tlas.partitions, Access::UAVCompute);
                b.Write(tlas.bounds, Access::UAVCompute);
            }
        },
        [c, instanceTable, sceneInstances, pipeline, partitioned, tlas](rdg::PassContext& ctx)
        {
            gpu::ClusterInstanceUpdateConstants k = c;
            k.instances = ctx.UAV(instanceTable);
            k.sceneInstances = ctx.UAV(sceneInstances);
            if (partitioned)
            {
                k.held = ctx.UAV(tlas.descs);
                k.partitions = ctx.UAV(tlas.partitions);
                k.bounds = ctx.UAV(tlas.bounds);
            }
            ctx.cmd.SetPipeline(pipeline);
            ctx.cmd.PushConstants(&k, sizeof(k));
            ctx.cmd.Dispatch((k.count + 63) / 64, 1, 1);
        });
    // The geometry changed: an accumulated image starts again (the histories follow, GpuScene::geometryVersion).
    ++*mVersion;
    return sceneInstances;
}

} // namespace air::renderer
