#include "ForestScene.h"

#include "../shaders/ForestManageShared.h"
#include "TerrainScene.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/ForestLayout.h"
#include "air/renderer/ForestNear.h"
#include "air/renderer/RenderFeature.h"
#include "air/renderer/UploadQueue.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <numbers>

namespace air::renderer
{

using rhi::Access;
using rhi::BufferUsage;

namespace
{

constexpr u32 kPartitionMax = kForestMaxLevelParts; // instances a partition holds
constexpr u32 kGraveyardShift = 13;                 // a graveyard holds the free slots of 8192 places of the free list
static_assert((1u << kGraveyardShift) <= kPartitionMax);
// While the camera moves a cell's plants change level once it has moved 2% of their distance (Forest.Cells): the PTLAS
// build costs per partition it builds again more than per instance, so that changes that come together cost less (on
// woods at 0.5 m a frame 0.68 ms against 0.98 ms every frame), and a level changes 2% nearer or further (8 m at most).
constexpr float kLag = 0.02f;
constexpr u32 kMaxRequests = 262144;    // plants of a class (PlantRequestClass) whose level may change in a frame
constexpr u32 kMaxWrites = 262144;      // instances written in a frame for the changes
constexpr u32 kMaxPosed = 393216;       // instances the wind moves in a frame (beyond, they rest)
constexpr u32 kMinFullDetail = 16384;   // partitions for plants at full detail
constexpr float kWindViewMargin = 0.2f; // radians the view the wind moves plants in is wider on every side
constexpr u32 kReadbackWords = gpu::kForestCounters + 2; // the counters, the operations' first words; then the chunks'

// A TLAS instance as Scene packs them (rhi::kTlasInstanceBytes) as WriteInstance arguments (kForestWriteBytes).
void PackWrite(const u8* desc, u32 index, u32 partition, u8* out)
{
    u32 words[16];
    std::memcpy(words, desc, sizeof(words));
    u32 write[26] = {};
    std::memcpy(write, words, 48); // the transform
    write[12] = words[12] & 0xFFFFFFu;
    write[13] = words[12] >> 24;
    write[14] = words[13] & 0xFFFFFFu;
    write[15] = words[13] >> 24;
    write[16] = words[14];
    write[17] = words[15];
    write[18] = index;
    write[19] = partition;
    std::memcpy(out, write, sizeof(write));
}

// A part's instance in `slot` (the GPU's Forest.Allocate writes the same).
void PackPlantWrite(const gpu::PlantData& plant, const gpu::PlantPartData& part, const gpu::PlantPartTlas& tlas,
                    float3 origin, u32 slot, u32 slotBase, u32 partition, u8* out)
{
    const gpu::PlantRows rows = gpu::PlantInstanceRows(plant, part, origin);
    u32 write[26] = {};
    const hlsl::float4 r[3] = {rows.object0, rows.object1, rows.object2};
    std::memcpy(write, r, sizeof(r));
    write[12] = (gpu::kInstancePlant | slot) & 0xFFFFFFu;
    write[13] = tlas.maskFlags & 0xFFu;
    write[15] = tlas.maskFlags >> 8;
    write[16] = tlas.blasLow;
    write[17] = tlas.blasHigh;
    write[18] = slotBase + slot;
    write[19] = partition;
    std::memcpy(out, write, sizeof(write));
}

// A bone as the GPU's table holds it, its parent `parent` (an index of the table): its sway's frequencies multiples of
// 1 / kPlantWindPeriod (across the wind 1.37 times along it), so that the wind's time wraps without a jump.
gpu::PlantBoneData PlantBoneDataOf(const ForestBone& bone, u32 index, u32 parent)
{
    const auto periodic = [](float hz)
    { return std::max(std::round(hz * gpu::kPlantWindPeriod), 1.0f) / gpu::kPlantWindPeriod; };
    gpu::PlantBoneData d{};
    d.joint = bone.joint;
    d.parent = parent;
    d.direction = bone.direction;
    d.maxAngle = bone.maxAngle;
    d.frequency = periodic(bone.frequency);
    d.sideFrequency = periodic(1.37f * bone.frequency);
    d.phase = bone.limb == ~0u ? index : bone.limb;
    return d;
}

} // namespace

void MakeForestMotionTables(const Forest& forest, std::vector<gpu::PlantBoneData>& bones, std::vector<u32>& parents)
{
    bones.assign(std::max<size_t>(forest.bones.size(), 1), gpu::PlantBoneData{});
    parents.assign(std::max<size_t>(forest.boneParents.size(), 1), gpu::kPlantNoBone);
    for (const ForestModel& model : forest.models)
    {
        const auto absolute = [&](u32 bone) { return bone == ~0u ? gpu::kPlantNoBone : model.firstBone + bone; };
        for (u32 b = 0; b < model.boneCount; ++b)
        {
            const ForestBone& bone = forest.bones[model.firstBone + b];
            bones[model.firstBone + b] = PlantBoneDataOf(bone, b, absolute(bone.parent));
        }
        for (u32 k = 0; k < model.levelCount; ++k)
        {
            const ForestLevel& level = forest.levels[model.firstLevel + k];
            if (level.firstParent == ~0u)
            {
                continue;
            }
            for (u32 b = 0; b < model.boneCount; ++b)
            {
                parents[level.firstParent + b] = absolute(forest.boneParents[level.firstParent + b]);
            }
        }
    }
}

void SetForestPartMotion(const Forest& forest, std::span<gpu::PlantPartData> parts)
{
    for (gpu::PlantPartData& part : parts)
    {
        part.bone = gpu::kPlantNoBone;
        part.parents = gpu::kPlantNoBone;
        part.boneBase = 0;
        part.sphere = 0;
    }
    for (const ForestModel& model : forest.models)
    {
        const u32 sphere = ForestPlantSphere(model);
        for (u32 k = 0; k < model.levelCount; ++k)
        {
            const ForestLevel& level = forest.levels[model.firstLevel + k];
            for (u32 i = level.firstPart; i < level.firstPart + level.partCount; ++i)
            {
                const u32 bone = forest.parts[i].bone;
                parts[i].bone = bone == ~0u ? gpu::kPlantNoBone : model.firstBone + bone;
                parts[i].parents = level.firstParent == ~0u ? gpu::kPlantNoBone : level.firstParent;
                parts[i].boneBase = model.firstBone;
                parts[i].sphere = sphere;
            }
        }
    }
}

u32 ForestPlantSphere(const ForestModel& model)
{
    // About the middle of its height; a model without a reach given as wide as it is tall. The sway adds a tenth of its
    // height (a bone's largest angles move its tips less).
    const float half = 0.5f * std::max(model.height, 0.0f);
    const float reach = model.reach > 0.0f ? model.reach : model.height;
    const float radius = std::sqrt(half * half + reach * reach) + 0.1f * model.height;
    const auto centimetres = [](float metres, bool up)
    { return u32(std::clamp(up ? std::ceil(metres * 100.0f) : std::round(metres * 100.0f), 0.0f, 65535.0f)); };
    return centimetres(half, false) | centimetres(radius, true) << 16;
}

std::array<hlsl::float4, 4> MakePlantWindView(const Camera& camera, float aspect, float3 offset, float margin)
{
    // Planes through the eye, each a normal into the view: the vertical half-angle's (and the horizontal one's, from
    // the aspect) widened by the margin, at most a half-turn's (beyond, a plane would turn away from the view).
    const float3 forward = camera.Forward();
    const float3 right = camera.Right();
    const float3 up = camera.Up();
    const float vertical = 0.5f * camera.verticalFov;
    const float horizontal = std::atan(std::tan(vertical) * std::max(aspect, 1e-3f));
    const float limit = 0.5f * std::numbers::pi_v<float>;
    const float v = std::min(vertical + margin, limit);
    const float h = std::min(horizontal + margin, limit);
    const float3 eye = camera.position + offset;
    const std::array<float3, 4> normals = {
        std::sin(h) * forward + std::cos(h) * right, std::sin(h) * forward - std::cos(h) * right,
        std::sin(v) * forward + std::cos(v) * up, std::sin(v) * forward - std::cos(v) * up};
    std::array<hlsl::float4, 4> planes{};
    for (size_t i = 0; i < planes.size(); ++i)
    {
        planes[i] = hlsl::float4(normals[i].x, normals[i].y, normals[i].z, -hlsl::dot(normals[i], eye));
    }
    return planes;
}

gpu::PlantWindFrame MakePlantWindFrame(const Wind& wind, const WindClock& clock, double time,
                                       const gpu::PlantWindFrame* previous, const std::array<hlsl::float4, 4>* view)
{
    const gpu::WindData data = MakeWindData(wind, clock);
    const float heading = wind.heading * (std::numbers::pi_v<float> / 180.0f);
    const double period = double(gpu::kPlantWindPeriod);
    gpu::PlantWindFrame f{};
    f.direction = {std::cos(heading), std::sin(heading)};
    f.strength = std::max(wind.speed, 0.0f) / gpu::kPlantDesignWind;
    f.gustiness = data.gustiness;
    f.time = float(time - period * std::floor(time / period));
    for (u32 i = 0; i < gpu::kWindGustModes; ++i)
    {
        f.gusts[i] = data.gusts[i];
    }
    for (u32 i = 0; view && i < 4; ++i)
    {
        f.view[i] = (*view)[i];
    }
    const gpu::PlantWindFrame& before = previous ? *previous : f;
    f.previousDirection = before.direction;
    f.previousStrength = before.strength;
    f.previousGustiness = before.gustiness;
    f.previousTime = before.time;
    for (u32 i = 0; i < gpu::kWindGustModes; ++i)
    {
        f.previousGusts[i] = before.gusts[i];
    }
    for (u32 i = 0; i < 4; ++i)
    {
        f.previousView[i] = before.view[i];
    }
    return f;
}

gpu::PlantPose ForestPartPose(const Forest& forest, const ForestPlant& plant, u32 part, const gpu::PlantWindFrame& wind,
                              bool previous)
{
    // As PlantPartPose (PlantInstances.hlsli) walks the GPU's tables.
    const u32 first = forest.parts[part].bone;
    if (first == ~0u || (wind.strength <= 0.0f && wind.previousStrength <= 0.0f))
    {
        return gpu::PlantPoseIdentity();
    }
    const ForestModel& model = forest.models[plant.model];
    if (!gpu::PlantWindReaches(wind, {plant.x, plant.y, plant.z, plant.model}, ForestPlantSphere(model), previous))
    {
        return gpu::PlantPoseIdentity();
    }
    u32 firstParent = ~0u;
    for (u32 k = 0; k < model.levelCount; ++k)
    {
        const ForestLevel& level = forest.levels[model.firstLevel + k];
        if (part >= level.firstPart && part < level.firstPart + level.partCount)
        {
            firstParent = level.firstParent;
        }
    }
    const gpu::PlantWind w = gpu::PlantWindAt(wind, {plant.x, plant.y, plant.z, plant.model}, previous);
    const u32 seed = gpu::PlantSeed(plant.x, plant.z);
    gpu::PlantPose pose = gpu::PlantPoseIdentity();
    u32 b = first;
    for (u32 i = 0; i < gpu::kPlantMaxChain && b != ~0u; ++i)
    {
        const ForestBone& bone = forest.bones[model.firstBone + b];
        const gpu::PlantBoneData data = PlantBoneDataOf(bone, b, 0);
        pose = gpu::PlantPoseCompose(gpu::PlantBonePose(data, data.phase, seed, w.direction, w.load, w.time), pose);
        b = firstParent == ~0u ? bone.parent : forest.boneParents[firstParent + b];
    }
    return pose;
}

u32 ChooseForestLevel(const Forest& forest, const ForestPlant& plant, float3 eye)
{
    const ForestModel& model = forest.models[plant.model];
    const u32 seed = gpu::PlantSeed(plant.x, plant.z);
    const float scale = gpu::PlantScale(seed);
    const float radius = gpu::PlantRadius(model.radius, seed);
    const float d2 = gpu::PlantCentreDistance2({plant.x, plant.y, plant.z, plant.model}, model.height, scale, eye);
    if (d2 > radius * radius)
    {
        return kForestNoLevel;
    }
    u32 k = 0;
    for (u32 j = 1; j < model.levelCount; ++j)
    {
        const float t = forest.levels[model.firstLevel + j].distance * scale;
        k = d2 >= t * t ? j : k;
    }
    if (k == 0 && d2 > forest.fullDetail * forest.fullDetail && model.levelCount > 1 &&
        !forest.levels[model.firstLevel + 1].bounds)
    {
        k = 1;
    }
    return model.firstLevel + k;
}

std::vector<ForestInstance> ChooseForestInstances(const Forest& forest, float3 eye)
{
    std::vector<u32> levels(forest.plants.size());
    TaskSystem::Current().ParallelFor(
        u32(levels.size()), [&](u32 p) { levels[p] = ChooseForestLevel(forest, forest.plants[p], eye); }, 4096);
    std::vector<ForestInstance> instances;
    for (u32 p = 0; p < levels.size(); ++p)
    {
        if (levels[p] == kForestNoLevel)
        {
            continue;
        }
        const ForestLevel& level = forest.levels[levels[p]];
        for (u32 i = 0; i < level.partCount; ++i)
        {
            instances.push_back({p, level.firstPart + i});
        }
    }
    return instances;
}

ForestScene::ForestScene(rhi::Device& device, UploadQueue& uploads, const SceneDesc& desc,
                         std::span<const PartTlas> parts, std::span<const u8> regular, u32 terrainInstance,
                         const Tables& tables, const WorldPosition& origin, u64* geometryVersion, u64* motionVersion)
    : mDevice(device), mName(desc.name), mGeometryVersion(geometryVersion), mMotionVersion(motionVersion),
      mTerrainInstance(terrainInstance), mOrigin(origin), mTables(tables), mWind(desc.dynamics.wind)
{
    const Forest& forest = *desc.forest;
    AIR_CHECK(parts.size() == forest.parts.size(), "the forest of '{}' has {} parts, {} given", mName,
              forest.parts.size(), parts.size());
    mRegularCount = u32(regular.size() / rhi::kTlasInstanceBytes);
    mSlotBase = mRegularCount + (terrainInstance != ~0u ? 1u : 0u);

    // The tables: models, levels (their bands), the parts' TLAS instances.
    std::vector<gpu::PlantModelData> models(std::max<size_t>(forest.models.size(), 1));
    std::vector<gpu::PlantLevelData> levels(std::max<size_t>(forest.levels.size(), 1));
    std::vector<gpu::PlantPartTlas> partTlas(std::max<size_t>(forest.parts.size(), 1));
    std::vector<u32> bandOf(forest.levels.size(), 0);
    for (size_t m = 0; m < forest.models.size(); ++m)
    {
        const ForestModel& model = forest.models[m];
        models[m] = {model.firstLevel, model.levelCount, model.radius, model.height};
        for (u32 k = 0; k < model.levelCount; ++k)
        {
            const u32 index = model.firstLevel + k;
            const ForestLevel& level = forest.levels[index];
            bandOf[index] = ForestLevelBand(level, k == 0);
            AIR_CHECK(level.partCount <= kPartitionMax,
                      "level {} of plant '{}' has {} parts, more than a partition holds", k, model.name,
                      level.partCount);
            bool moves = false;
            for (u32 i = 0; i < level.partCount; ++i)
            {
                moves = moves || forest.parts[level.firstPart + i].bone != ~0u;
            }
            mMoves = mMoves || moves;
            levels[index] = {level.firstPart, level.partCount, level.distance,
                             bandOf[index] | (level.bounds ? gpu::kForestLevelBounds : 0u) |
                                 (moves ? gpu::kForestLevelMoves : 0u)};
            for (u32 i = 0; i < level.partCount; ++i)
            {
                const PartTlas& t = parts[level.firstPart + i];
                partTlas[level.firstPart + i] = {u32(t.blas), u32(t.blas >> 32), t.mask | t.flags << 8, index};
            }
        }
    }

    // The cells plants are chosen by, the partitions and the instances to have room for, from the forest itself. The
    // plants' table: those kept, the plants of a cell consecutive (`order`: the description's plant at each place),
    // then the chunks of the layers', each a cell and a partition of its own.
    const ForestLayout layout = LayOutForest(forest);
    const std::vector<u32>& order = layout.order;
    const u32 kept = u32(order.size());
    const u32 chunks = layout.layerChunks;
    mPlantCount = kept + chunks * gpu::kForestChunkPlants;
    gpu::ForestInfo info{};
    info.nearPlants = kept;
    info.nearPartitions = layout.partitions;
    const u32 partitions = layout.partitions + chunks;
    info.gridX = layout.x;
    info.gridZ = layout.z;
    info.cellSize = layout.cellSize;
    info.cellSide = layout.cellSide;
    const u32 gridCells = layout.cellSide * layout.cellSide;
    info.cellCount = gridCells + chunks;
    mCellCount = info.cellCount;
    for (u32 b = 1; b < kForestBands; ++b)
    {
        info.bandSide[b] = layout.bandSide[b];
        info.bandFirst[b] = layout.bandFirst[b];
        info.bandCell[b] = layout.bandCell[b];
    }
    std::vector<gpu::PlantData> plantData(std::max<size_t>(mPlantCount, 1));
    std::vector<u32> ranges = layout.ranges;
    ranges.resize(u64(mCellCount) * 2, 0);
    TaskSystem::Current().ParallelFor(
        kept,
        [&](u32 i)
        {
            const ForestPlant& p = forest.plants[order[i]];
            plantData[i] = {p.x, p.y, p.z, p.model};
        },
        4096);

    // The initial state: the levels for the description's camera, their parts in slots in the table's order.
    const float3 eye = desc.camera.position;
    std::vector<u32> state(std::max<size_t>(mPlantCount, 1), gpu::kForestNone);
    const auto choose = [&](const ForestPlant& p, u32 at)
    {
        const u32 level = ChooseForestLevel(forest, p, eye);
        state[at] = level == kForestNoLevel ? gpu::kForestNone : level;
    };
    TaskSystem::Current().ParallelFor(kept, [&](u32 i) { choose(forest.plants[order[i]], i); }, 4096);
    if (chunks > 0)
    {
        mDescription = desc.forest;
        mNear = std::make_unique<ForestNearPlants>(*mDescription, chunks);
        for (const ForestNearPlants::Change& change : mNear->Move(eye))
        {
            const u32 first = kept + change.chunk * gpu::kForestChunkPlants;
            ranges[2 * (gridCells + change.chunk)] = first;
            ranges[2 * (gridCells + change.chunk) + 1] = u32(change.plants.size());
            for (u32 i = 0; i < change.plants.size(); ++i)
            {
                const ForestPlant& p = change.plants[i];
                plantData[first + i] = {p.x, p.y, p.z, p.model};
                choose(p, first + i);
            }
        }
    }
    u32 fullDetail = 0;
    for (u32 p = 0; p < mPlantCount; ++p)
    {
        fullDetail += state[p] != gpu::kForestNone && bandOf[state[p]] == 0 ? 1u : 0u;
    }
    // (twice what a camera takes where they are densest: one that jumps there leaves others behind)
    const u32 l0Count = std::max(kMinFullDetail, std::max(fullDetail, layout.mostFullDetail) * 2);
    mL0Count = l0Count;
    info.l0Base = partitions;
    info.l0Count = l0Count;

    // Each plant's partition and slots, in plant order: a plant at full detail a partition of its own, else its cell's
    // in its level's band, or its chunk's. Those hold whatever their plants ask for (ForestLayout), but where plants of
    // many parts stand closer than a strip is wide: there one that finds no room starts without its level and asks for
    // it every frame.
    std::vector<u32> live(partitions + l0Count, 0);
    std::vector<u32> firstSlot(mPlantCount, 0);
    std::vector<u32> partitionOf(mPlantCount, 0);
    u64 initial = 0;
    u32 l0Used = 0;
    u32 crowded = 0;
    for (u32 p = 0; p < mPlantCount; ++p)
    {
        firstSlot[p] = u32(std::min<u64>(initial, ~0u));
        if (state[p] == gpu::kForestNone)
        {
            continue;
        }
        const gpu::PlantData& plant = plantData[p];
        const u32 count = forest.levels[state[p]].partCount;
        const u32 band = bandOf[state[p]];
        const u32 partition = band == 0   ? info.l0Base + l0Used
                              : p >= kept ? info.nearPartitions + (p - kept) / gpu::kForestChunkPlants
                                          : layout.Partition(band, plant.x, plant.z);
        if (band != 0 && live[partition] + count > kPartitionMax)
        {
            state[p] = gpu::kForestNone;
            ++crowded;
            continue;
        }
        l0Used += band == 0 ? 1u : 0u;
        live[partition] += count;
        partitionOf[p] = partition;
        initial += count;
    }
    // Slots for the densest place a camera may go to (the estimates within some percent), and for the parts a frame
    // makes before the slots of those they replace are free again.
    const u64 most = std::max(layout.mostParts + layout.mostParts / 20 + layout.layerParts, initial);
    mCapacity = u32(std::min<u64>(most + kMaxWrites, gpu::kInstancePlant - 1));
    AIR_CHECK(initial <= mCapacity, "the forest of '{}' takes {} instances, more than {}", mName, initial, mCapacity);
    if (most + kMaxWrites > mCapacity)
    {
        AIR_LOG(
            Warning, "Scene",
            "{}: the forest may ask for {} instances, {} at most: where it is densest some plants keep the level they "
            "had",
            mName, most, mCapacity);
    }
    const u32 ringSize = std::bit_ceil(mCapacity);
    const u32 graveyards = std::max(ringSize >> kGraveyardShift, 1u);
    info.plantCount = mPlantCount;
    info.capacity = mCapacity;
    info.ringMask = ringSize - 1;
    info.graveMask = graveyards - 1;
    info.graveBase = partitions + l0Count;
    info.graveShift = kGraveyardShift;
    info.slotBase = mSlotBase;
    info.maxRequests = kMaxRequests;
    info.maxWrites = kMaxWrites;
    info.partitionMax = layout.fullest <= kPartitionMax ? gpu::kForestNone : kPartitionMax;
    info.fullDetail = forest.fullDetail;
    info.origin = {float(mOrigin.x), float(mOrigin.y), float(mOrigin.z), 0.0f};
    const u32 partitionCount = info.graveBase + graveyards;
    // (and after the partitions' instances the plants at a level of every chunk)
    info.chunkLive = partitionCount;
    live.resize(u64(partitionCount) + chunks, 0);
    for (u32 p = kept; p < mPlantCount; ++p)
    {
        live[partitionCount + (p - kept) / gpu::kForestChunkPlants] += state[p] != gpu::kForestNone ? 1u : 0u;
    }
    mChunkLive = partitionCount;
    mChunks = chunks;
    if (crowded > 0)
    {
        AIR_LOG(Warning, "Scene", "{}: {} plants found their partitions full: they ask for their levels later", mName,
                crowded);
    }
    if (layout.fullest > kPartitionMax)
    {
        AIR_LOG(Warning, "Scene",
                "{}: up to {} instances in a place that holds {}: some of its plants may not be drawn", mName,
                layout.fullest, kPartitionMax);
    }

    // The slots' table and the TLAS instances: the regular ones, then the plants' parts.
    std::vector<gpu::PlantSlot> slots(mCapacity, gpu::PlantSlot{gpu::kForestNone, 0});
    std::vector<u32> slotPartitions(mCapacity, gpu::kForestNone);
    std::vector<u8> writes((u64(mRegularCount) + initial) * gpu::kForestWriteBytes);
    for (u32 i = 0; i < mRegularCount; ++i)
    {
        PackWrite(regular.data() + u64(i) * rhi::kTlasInstanceBytes, i, rhi::kPtlasGlobalPartition,
                  writes.data() + u64(i) * gpu::kForestWriteBytes);
    }
    {
        // The parts' rest transforms as the GPU's table holds them (PlantInstanceRows).
        std::vector<gpu::PlantPartData> rests(forest.parts.size());
        for (size_t i = 0; i < forest.parts.size(); ++i)
        {
            const ForestPart& part = forest.parts[i];
            rests[i].rest0 = {part.rest[0][0], part.rest[0][1], part.rest[0][2], part.rest[0][3]};
            rests[i].rest1 = {part.rest[1][0], part.rest[1][1], part.rest[1][2], part.rest[1][3]};
            rests[i].rest2 = {part.rest[2][0], part.rest[2][1], part.rest[2][2], part.rest[2][3]};
        }
        const float3 originF = {float(mOrigin.x), float(mOrigin.y), float(mOrigin.z)};
        TaskSystem::Current().ParallelFor(
            mPlantCount,
            [&](u32 p)
            {
                if (state[p] == gpu::kForestNone)
                {
                    return;
                }
                const ForestLevel& level = forest.levels[state[p]];
                for (u32 i = 0; i < level.partCount; ++i)
                {
                    const u32 s = firstSlot[p] + i;
                    const u32 part = level.firstPart + i;
                    slots[s] = {p, part};
                    slotPartitions[s] = partitionOf[p];
                    PackPlantWrite(plantData[p], rests[part], partTlas[part], originF, s, mSlotBase, partitionOf[p],
                                   writes.data() + (u64(mRegularCount) + s) * gpu::kForestWriteBytes);
                }
            },
            1024);
    }
    mInitialCount = u32(mRegularCount + initial);
    std::vector<u32> ring(ringSize, 0);
    const u32 free = mCapacity - u32(initial);
    for (u32 i = 0; i < free; ++i)
    {
        ring[i] = u32(initial) + i;
    }
    std::vector<u32> l0Stack(l0Count, 0);
    const u32 l0Free = l0Count - fullDetail;
    for (u32 i = 0; i < l0Free; ++i)
    {
        l0Stack[i] = info.l0Base + l0Count - 1 - i;
    }
    u32 counters[gpu::kForestCounters] = {};
    counters[gpu::kForestCountHead] = 0;
    counters[gpu::kForestCountTail] = free;
    counters[gpu::kForestCountLimit] = free;
    counters[gpu::kForestCountL0Top] = l0Free;
    // Every cell's plants are chosen again in the first frame (as if the camera had moved past its slack).
    std::vector<hlsl::float4> cells(mCellCount, hlsl::float4{eye.x, eye.y, eye.z, -1.0f});

    // The buffers.
    const auto create = [&](u64 size, u32 stride, BufferUsage usage, const char* what)
    {
        const rhi::BufferHandle b = mDevice.CreateBuffer(
            {.size = std::max<u64>(size, 16), .stride = stride, .usage = usage, .debugName = mName + what});
        AIR_CHECK(b.IsValid(), "out of video memory for the forest of '{}' ({})", mName, what);
        mBytes += std::max<u64>(size, 16);
        return b;
    };
    const auto upload = [&](rhi::BufferHandle b, const void* data, u64 size)
    { uploads.WriteBuffer(b, 0, {static_cast<const u8*>(data), size_t(size)}); };
    const BufferUsage read = BufferUsage::ShaderResource | BufferUsage::CopyDst;
    const BufferUsage write = BufferUsage::ShaderResource | BufferUsage::UnorderedAccess | BufferUsage::CopyDst;
    mPlants = create(plantData.size() * sizeof(gpu::PlantData), sizeof(gpu::PlantData), write, ".ForestPlants");
    mCells = create(cells.size() * sizeof(hlsl::float4), sizeof(hlsl::float4), write, ".ForestCells");
    mCellRanges = create(ranges.size() * 4, 8, write, ".ForestCellRanges");
    mCellPartitions = create(layout.cellPartitions.size() * 4, 4, read, ".ForestCellPartitions");
    mCellList = create(u64(mCellCount) * 4, 4, write, ".ForestCellList");
    mModels = create(models.size() * sizeof(gpu::PlantModelData), sizeof(gpu::PlantModelData), read, ".ForestModels");
    mLevels = create(levels.size() * sizeof(gpu::PlantLevelData), sizeof(gpu::PlantLevelData), read, ".ForestLevels");
    mPartTlas =
        create(partTlas.size() * sizeof(gpu::PlantPartTlas), sizeof(gpu::PlantPartTlas), read, ".ForestPartTlas");
    mState = create(state.size() * 4, 4, write, ".ForestState");
    mSlots = create(slots.size() * sizeof(gpu::PlantSlot), sizeof(gpu::PlantSlot), write, ".ForestSlots");
    mSlotPartitions = create(slotPartitions.size() * 4, 4, write, ".ForestSlotPartitions");
    mPosed = create(slotPartitions.size() * 4, 4, write, ".ForestPosed");
    mPosedRows = create(u64(mMoves ? kMaxPosed : 1) * sizeof(gpu::PlantPosedRows), sizeof(gpu::PlantPosedRows), write,
                        ".ForestPosedRows");
    mRing = create(ring.size() * 4, 4, write, ".ForestFreeSlots");
    mLive = create(live.size() * 4, 0, write | BufferUsage::CopySrc, ".ForestPartitionInstances");
    mL0Stack = create(l0Stack.size() * 4, 4, write, ".ForestFullDetailPartitions");
    mCounters = create(sizeof(counters), 0, write | BufferUsage::CopySrc, ".ForestCounters");
    mRequests = create(u64(kMaxRequests) * gpu::kForestRequestClasses * 8, 8, write, ".ForestRequests");
    mWrites = create(u64(kMaxWrites + (mMoves ? kMaxPosed : 0)) * gpu::kForestWriteBytes, 0, write, ".ForestWrites");
    mOps = create(32, 0, write | BufferUsage::CopySrc, ".ForestTlasOps"); // an entry, the entries' count
    mToken = create(256, 0, BufferUsage::ShaderResource | BufferUsage::UnorderedAccess, ".ForestTlasBuilt");
    mInitialWrites = create(writes.size(), 0, read, ".ForestInitialWrites");
    info.plants = mDevice.GetBindlessSRV(mPlants);
    info.plantsWritten = mDevice.GetBindlessUAV(mPlants);
    info.cells = mDevice.GetBindlessUAV(mCells);
    info.cellRanges = mDevice.GetBindlessUAV(mCellRanges);
    info.cellPartitions = mDevice.GetBindlessSRV(mCellPartitions);
    info.cellList = mDevice.GetBindlessUAV(mCellList);
    info.models = mDevice.GetBindlessSRV(mModels);
    info.levels = mDevice.GetBindlessSRV(mLevels);
    info.parts = mDevice.GetBindlessSRV(mTables.parts);
    info.bones = mDevice.GetBindlessSRV(mTables.bones);
    info.boneParents = mDevice.GetBindlessSRV(mTables.boneParents);
    info.wind = mDevice.GetBindlessSRV(mTables.wind);
    info.partTlas = mDevice.GetBindlessSRV(mPartTlas);
    info.state = mDevice.GetBindlessUAV(mState);
    info.slots = mDevice.GetBindlessUAV(mSlots);
    info.slotPartitions = mDevice.GetBindlessUAV(mSlotPartitions);
    info.posed = mDevice.GetBindlessUAV(mPosed);
    info.posedRows = mDevice.GetBindlessUAV(mPosedRows);
    info.ring = mDevice.GetBindlessUAV(mRing);
    info.live = mDevice.GetBindlessUAV(mLive);
    info.l0Stack = mDevice.GetBindlessUAV(mL0Stack);
    info.counters = mDevice.GetBindlessUAV(mCounters);
    info.requests = mDevice.GetBindlessUAV(mRequests);
    info.writes = mDevice.GetBindlessUAV(mWrites);
    info.ops = mDevice.GetBindlessUAV(mOps);
    const u64 writesAddress = mDevice.GetGpuAddress(mWrites);
    info.writesLow = u32(writesAddress);
    info.writesHigh = u32(writesAddress >> 32);
    info.maxPosed = mMoves ? kMaxPosed : 0;
    mInfo = create(sizeof(info), sizeof(info), read, ".ForestInfo");
    upload(mInfo, &info, sizeof(info));
    upload(mPlants, plantData.data(), plantData.size() * sizeof(gpu::PlantData));
    upload(mCells, cells.data(), cells.size() * sizeof(hlsl::float4));
    upload(mCellRanges, ranges.data(), ranges.size() * 4);
    upload(mCellPartitions, layout.cellPartitions.data(), layout.cellPartitions.size() * 4);
    upload(mModels, models.data(), models.size() * sizeof(gpu::PlantModelData));
    upload(mLevels, levels.data(), levels.size() * sizeof(gpu::PlantLevelData));
    upload(mPartTlas, partTlas.data(), partTlas.size() * sizeof(gpu::PlantPartTlas));
    upload(mState, state.data(), state.size() * 4);
    upload(mSlots, slots.data(), slots.size() * sizeof(gpu::PlantSlot));
    upload(mSlotPartitions, slotPartitions.data(), slotPartitions.size() * 4);
    {
        const std::vector<u32> rest(mCapacity, gpu::kForestNone); // (every slot at rest)
        upload(mPosed, rest.data(), rest.size() * 4);
    }
    upload(mRing, ring.data(), ring.size() * 4);
    upload(mLive, live.data(), live.size() * 4);
    upload(mL0Stack, l0Stack.data(), l0Stack.size() * 4);
    upload(mCounters, counters, sizeof(counters));
    upload(mInitialWrites, writes.data(), writes.size());
    // The first build's operation entry: every instance at once.
    const u64 initialAddress = mDevice.GetGpuAddress(mInitialWrites);
    const u32 entry[8] = {
        0, mInitialCount, u32(initialAddress), u32(initialAddress >> 32), gpu::kForestWriteBytes, 0, 1, 0};
    upload(mOps, entry, sizeof(entry));

    mTlas = mDevice.CreatePartitionedTlas({.maxInstances = mSlotBase + mCapacity,
                                           .partitionCount = partitionCount,
                                           .maxInstancesPerPartition = kPartitionMax,
                                           .maxGlobalInstances = std::max(mSlotBase, 1u) + (mMoves ? kMaxPosed : 0u),
                                           .debugName = mName + ".TLAS"});
    AIR_CHECK(mTlas.IsValid(), "failed to create the partitioned TLAS of '{}'", mName);
    mScratch = create(mDevice.GetAccelStructScratchSize(mTlas), 0, BufferUsage::UnorderedAccess, ".ForestTlasScratch");
    mReadbacks.resize(mDevice.GetFramesInFlight() + 1);
    mReadbackFrames.assign(mReadbacks.size(), 0);
    mReadbackMoves.assign(mReadbacks.size(), 0);
    for (size_t i = 0; i < mReadbacks.size(); ++i)
    {
        mReadbacks[i] = mDevice.CreateBuffer({.size = (u64(kReadbackWords) + chunks) * 4,
                                              .usage = BufferUsage::CopyDst,
                                              .memory = rhi::MemoryLocation::Readback,
                                              .debugName = std::format("{}.ForestStats[{}]", mName, i)});
        AIR_CHECK(mReadbacks[i].IsValid(), "out of memory for the forest's readback");
    }
    mStats.plants = kept;
    mStats.capacity = mCapacity;
    mStats.live = u32(initial);
    mStats.fullDetail = fullDetail;
    mStats.nearPlants = mNear ? mNear->Plants() : 0;
    AIR_LOG(
        Info, "Scene",
        "{}: forest on the GPU: {} plants in {} cells and {} about the camera in {} of {} chunks, {} of their parts in "
        "{} slots ({} at full detail; some {} and {} of the layers' for a camera where they are densest), {} "
        "partitions ({} cells split; at most {} instances in one), {:.0f} MiB of tables",
        mName, kept, gridCells, mStats.nearPlants, chunks - (mNear ? mNear->FreeChunks() : 0), chunks, initial,
        mCapacity, fullDetail, layout.mostParts, layout.layerParts, partitionCount, layout.splitCells, layout.fullest,
        double(mBytes) / 1048576.0);
}

ForestScene::~ForestScene()
{
    for (LazyComputePipeline* p : {&mPipelines.begin, &mPipelines.stream, &mPipelines.cells, &mPipelines.select,
                                   &mPipelines.allocate, &mPipelines.collect, &mPipelines.finish})
    {
        p->Destroy(mDevice);
    }
    for (rhi::BufferHandle b :
         {mInfo,     mPlants,   mCells,  mCellRanges, mCellPartitions, mCellList, mModels,        mLevels,
          mPartTlas, mState,    mSlots,  mPosed,      mPosedRows,      mRing,     mLive,          mL0Stack,
          mCounters, mRequests, mWrites, mOps,        mScratch,        mToken,    mInitialWrites, mSlotPartitions})
    {
        if (b.IsValid())
        {
            mDevice.DestroyBuffer(b);
        }
    }
    for (rhi::BufferHandle b : mReadbacks)
    {
        mDevice.DestroyBuffer(b);
    }
    if (mTlas.IsValid())
    {
        mDevice.DestroyAccelStruct(mTlas);
    }
}

void ForestScene::RecordInitialBuild(rhi::CommandList& cmd)
{
    // The buffers no upload wrote, into the states the frames expect; then every instance at once.
    const std::array barriers = {rhi::Barrier::Buf(mCellList, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mPosedRows, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mRequests, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mWrites, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mToken, Access::None, Access::SRVCompute),
                                 rhi::Barrier::Buf(mScratch, Access::None, Access::UAVCompute)};
    cmd.Barriers(barriers);
    cmd.BuildPartitionedTlas(mTlas, {mOps, 0}, {mOps, 24}, mScratch, true);
    mDevice.DestroyBuffer(mInitialWrites); // once the GPU is done with the build
    mInitialWrites = {};
}

void ForestScene::LoadPipelines(const std::filesystem::path& shaderRoot)
{
    if (mPipelines.loaded)
    {
        return;
    }
    const std::filesystem::path dir = shaderRoot / "renderer";
    const u32 bytes = sizeof(gpu::ForestConstants);
    mPipelines.begin.Load(mDevice, dir, "ForestBegin.cs", "Forest.Begin", bytes);
    mPipelines.stream.Load(mDevice, dir, "ForestStream.cs", "Forest.Stream", bytes);
    mPipelines.cells.Load(mDevice, dir, "ForestCells.cs", "Forest.Cells", bytes);
    mPipelines.select.Load(mDevice, dir, "ForestSelect.cs", "Forest.Select", bytes);
    mPipelines.allocate.Load(mDevice, dir, "ForestAllocate.cs", "Forest.Allocate", bytes);
    mPipelines.collect.Load(mDevice, dir, "ForestCollect.cs", "Forest.Collect", bytes);
    mPipelines.finish.Load(mDevice, dir, "ForestFinish.cs", "Forest.Finish", bytes);
    AIR_CHECK(mPipelines.begin.IsAvailable() && mPipelines.stream.IsAvailable() && mPipelines.cells.IsAvailable() &&
                  mPipelines.select.IsAvailable() && mPipelines.allocate.IsAvailable() &&
                  mPipelines.collect.IsAvailable() && mPipelines.finish.IsAvailable(),
              "the forest's shaders are missing in {} (build the renderer's shaders)", dir.string());
    mPipelines.loaded = true;
}

void ForestScene::AskForPipelines(const std::filesystem::path& shaderRoot)
{
    if (mPipelines.loaded)
    {
        return;
    }
    LoadPipelines(shaderRoot);
    Pipelines& p = mPipelines;
    p.needed.Ask(mDevice, {&p.begin, &p.stream, &p.cells, &p.select, &p.allocate, &p.collect, &p.finish});
    if (mTerrain)
    {
        mTerrain->AskForPipelines(shaderRoot);
    }
}

bool ForestScene::WaitForPipelines()
{
    return mPipelines.needed.Wait(mDevice, "the forest") && (!mTerrain || mTerrain->WaitForPipelines());
}

void ForestScene::ReadStats(u64 frame)
{
    // The slot frame `frame`'s copy reuses: its frame has completed (framesInFlight + 1 frames before).
    const size_t at = size_t(frame % mReadbacks.size());
    const u64 written = mReadbackFrames[at];
    if (written == 0)
    {
        return;
    }
    const u32* words = static_cast<const u32*>(mDevice.GetMappedPointer(mReadbacks[at]));
    AIR_CHECK(words, "the forest's readback is not mapped");
    if (mNear)
    {
        mNear->TakeBack(mReadbackMoves[at], {words + kReadbackWords, mChunks});
    }
    ForestStats stats = mStats;
    stats.requests = 0;
    stats.overflow = 0;
    for (u32 c = 0; c < gpu::kForestRequestClasses; ++c)
    {
        const u32 requests = words[gpu::kForestCountRequests + c];
        stats.requests += std::min(requests, kMaxRequests);
        stats.overflow += requests - std::min(requests, kMaxRequests);
    }
    stats.failed = words[gpu::kForestCountFailed];
    stats.live = mCapacity - (words[gpu::kForestCountTail] - words[gpu::kForestCountHead]);
    stats.posed = words[gpu::kForestCountPosed];
    if (stats.posed > kMaxPosed && !mPosedWarned)
    {
        AIR_LOG(Warning, "Scene", "{}: the wind moves {} instances in a frame, {} at most: the others rest", mName,
                stats.posed, kMaxPosed);
        mPosedWarned = true;
    }
    stats.writes = words[gpu::kForestCounters + 1]; // the entry's argument count
    stats.fullDetail = mL0Count - words[gpu::kForestCountL0Top];
    stats.cells = words[gpu::kForestCountCells];
    stats.frame = written;
    mStats = stats;
    // A frame with this frame's camera and plants that granted nothing (asked nothing, or found no room for any): the
    // next ones grant nothing either while they stay.
    if (written >= mSince && stats.requests == stats.failed && stats.overflow == 0)
    {
        mSettled = true;
        if (stats.failed > 0 && !mRoomWarned)
        {
            AIR_LOG(Warning, "Scene", "{}: {} plants find no room at their level ({} of {} slots taken)", mName,
                    stats.failed, stats.live, mCapacity);
            mRoomWarned = true;
        }
    }
    // A frame that changed any instance changes the image: what is accumulated starts again.
    if (stats.requests > stats.failed && mGeometryVersion)
    {
        ++*mGeometryVersion;
    }
}

void ForestScene::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    AIR_PROFILE_SCOPE("Forest.AddPasses");
    LoadPipelines(shaderRoot);
    const u64 frame = ++mFrame;
    ReadStats(frame);
    // The camera in the scene's coordinates (the plants'): a move changes levels, and so the image.
    const float3 eye = context.camera.position + float3(float(mOrigin.x), float(mOrigin.y), float(mOrigin.z));
    const bool moved = frame == 1 || hlsl::length(eye - mLastEye) > 1e-4f;
    if (moved)
    {
        if (frame > 1 && mGeometryVersion)
        {
            ++*mGeometryVersion;
        }
        mLastEye = eye;
        // (a frame that moves changes levels late, kLag: one that granted nothing says nothing about the next)
        mSince = frame > 1 ? frame + 1 : frame;
        mSettled = false;
    }
    // The layers' plants about it: the chunks that take others.
    std::span<const ForestNearPlants::Change> changes;
    if (mNear)
    {
        AIR_PROFILE_SCOPE("Forest.NearPlants");
        changes = mNear->Move(eye);
        if (!changes.empty())
        {
            mSince = std::max(mSince, frame);
            mSettled = false;
        }
        mStats.nearPlants = mNear->Plants();
        mStats.nearChunks = u32(changes.size());
        mStats.nearWaiting = mNear->Waiting();
        if (mNear->Waiting() > 0 && !mNearWarned)
        {
            AIR_LOG(Warning, "Scene", "{}: {} cells of the forest's layers near the camera find no chunks", mName,
                    mNear->Waiting());
            mNearWarned = true;
        }
    }
    rdg::RenderGraph& graph = context.graph;
    const auto import = [&](rhi::BufferHandle b)
    { return graph.ImportBuffer(b, Access::SRVCompute, Access::SRVCompute); };
    const rdg::BufferRef token = import(mToken);

    // The wind of this frame and the frame before, for the passes and the shading. While it moves the plants their
    // instances are written every frame, and the image changes.
    if (frame > 1)
    {
        mClock.Advance(mWind, double(mStep));
        mTime += double(mStep);
    }
    // (in the camera's view, widened by a fifth of a radian: a turn of 2 degrees a frame shows no plant that starts)
    const std::array<hlsl::float4, 4> view =
        MakePlantWindView(context.camera, float(context.width) / float(std::max(context.height, 1u)),
                          float3(float(mOrigin.x), float(mOrigin.y), float(mOrigin.z)), kWindViewMargin);
    mWindFrame = MakePlantWindFrame(mWind, mClock, mTime, frame > 1 ? &mWindFrame : nullptr, &view);
    const bool moving = mMoves && (mWindFrame.strength > 0.0f || mWindFrame.previousStrength > 0.0f);
    const rdg::BufferRef wind = import(mTables.wind);
    graph.UploadToBuffer(wind, 0, &mWindFrame, sizeof(mWindFrame));
    if (moving && frame > 1 && mMotionVersion)
    {
        ++*mMotionVersion; // (an accumulated image starts again; the reuse of earlier frames follows the motion)
    }

    // A terrain's passes first: its BLAS when they built it again (in place: DXR asks for its instance written again,
    // ClusterTlasOps.hlsl), whose instance the frame writes. It is in no build before its first.
    rdg::BufferRef terrainBlas;
    std::vector<u8> fixed;
    if (mTerrain)
    {
        TerrainScene::Handover handover{.tlasToken = token};
        terrainBlas = mTerrain->AddTerrainPasses(context, shaderRoot, handover);
        if (terrainBlas.IsValid())
        {
            u8 desc[rhi::kTlasInstanceBytes];
            mTerrain->WriteTlasInstance(desc);
            fixed.resize(gpu::kForestWriteBytes);
            PackWrite(desc, mRegularCount, rhi::kPtlasGlobalPartition, fixed.data());
        }
    }

    // A still camera for which a frame since it stopped changed nothing, in calm air: nothing changes (the TLAS stays,
    // its token too, as a TLAS no frame builds).
    if (mSettled && !terrainBlas.IsValid() && !moving)
    {
        mReadbackFrames[size_t(frame % mReadbacks.size())] = 0;
        context.blackboard.SetBuffer(slots::kSceneTlasBuilt, token);
        return;
    }

    const rdg::BufferRef info = import(mInfo);
    const rdg::BufferRef models = import(mModels);
    const rdg::BufferRef levels = import(mLevels);
    const rdg::BufferRef partTlas = import(mPartTlas);
    const rdg::BufferRef plants = import(mPlants);
    const rdg::BufferRef cells = import(mCells);
    const rdg::BufferRef cellRanges = import(mCellRanges);
    const rdg::BufferRef cellPartitions = import(mCellPartitions);
    const rdg::BufferRef cellList = import(mCellList);
    const rdg::BufferRef partData = import(mTables.parts);
    const rdg::BufferRef bones = import(mTables.bones);
    const rdg::BufferRef boneParents = import(mTables.boneParents);
    const rdg::BufferRef state = import(mState);
    const rdg::BufferRef slots = import(mSlots);
    const rdg::BufferRef slotPartitions = import(mSlotPartitions);
    const rdg::BufferRef posed = import(mPosed);
    const rdg::BufferRef posedRows = import(mPosedRows);
    const rdg::BufferRef ring = import(mRing);
    const rdg::BufferRef live = import(mLive);
    const rdg::BufferRef l0Stack = import(mL0Stack);
    const rdg::BufferRef counters = import(mCounters);
    const rdg::BufferRef requests = import(mRequests);
    const rdg::BufferRef writes = import(mWrites);
    const rdg::BufferRef ops = import(mOps);
    const rdg::BufferRef scratch = graph.ImportBuffer(mScratch, Access::UAVCompute, Access::UAVCompute);

    gpu::ForestConstants c{};
    c.eye = eye;
    c.lag = moved && frame > 1 ? kLag : 0.0f; // (a still camera's levels are exact)
    c.moving = moving ? 1u : 0u;
    c.info = mDevice.GetBindlessSRV(mInfo);
    if (!fixed.empty())
    {
        const rdg::UploadAllocator::Allocation a = graph.AllocateUpload(fixed.size(), 16);
        std::memcpy(a.cpu, fixed.data(), fixed.size());
        c.fixed = a.srv;
        c.fixedOffset = u32(a.offset);
        c.fixedCount = u32(fixed.size() / gpu::kForestWriteBytes);
    }
    if (!changes.empty())
    {
        size_t count = 0;
        for (const ForestNearPlants::Change& change : changes)
        {
            count += change.plants.size();
        }
        const u64 bytes = changes.size() * sizeof(gpu::ForestChunkChange) + count * sizeof(gpu::PlantData);
        const rdg::UploadAllocator::Allocation a = graph.AllocateUpload(bytes, 16);
        auto* headers = static_cast<gpu::ForestChunkChange*>(a.cpu);
        auto* plant = reinterpret_cast<gpu::PlantData*>(headers + changes.size());
        u32 first = 0;
        for (const ForestNearPlants::Change& change : changes)
        {
            *headers++ = {change.chunk, u32(change.plants.size()), first, 0};
            first += u32(change.plants.size());
            for (const ForestPlant& p : change.plants)
            {
                *plant++ = {p.x, p.y, p.z, p.model};
            }
        }
        c.changes = a.srv;
        c.changesOffset = u32(a.offset);
        c.changeCount = u32(changes.size());
    }
    const auto groups = [](u32 threads)
    {
        const u32 n = std::max((threads + gpu::kForestThreads - 1) / gpu::kForestThreads, 1u);
        return std::array<u32, 2>{std::min(n, gpu::kForestMaxGroupsX),
                                  (n + gpu::kForestMaxGroupsX - 1) / gpu::kForestMaxGroupsX};
    };
    const rhi::PipelineHandle beginPipeline = mPipelines.begin.Get(mDevice);
    const rhi::PipelineHandle streamPipeline = mPipelines.stream.Get(mDevice);
    const rhi::PipelineHandle cellsPipeline = mPipelines.cells.Get(mDevice);
    const rhi::PipelineHandle selectPipeline = mPipelines.select.Get(mDevice);
    const rhi::PipelineHandle allocatePipeline = mPipelines.allocate.Get(mDevice);
    const rhi::PipelineHandle collectPipeline = mPipelines.collect.Get(mDevice);
    const rhi::PipelineHandle finishPipeline = mPipelines.finish.Get(mDevice);
    graph.AddPass(
        "Forest.Begin", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(info, Access::SRVCompute);
            b.Write(counters, Access::UAVCompute);
            b.Write(writes, Access::UAVCompute);
            b.Write(ops, Access::UAVCompute);
        },
        [c, beginPipeline](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(beginPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(std::max((c.fixedCount + 63) / 64, 1u), 1, 1);
        });
    if (c.changeCount > 0)
    {
        const std::array<u32, 2> streamGroups = groups(c.changeCount * gpu::kForestChunkPlants);
        graph.AddPass(
            "Forest.Stream", rdg::PassFlags::Compute,
            [&](rdg::PassBuilder& b)
            {
                b.Read(info, Access::SRVCompute);
                b.Write(plants, Access::UAVCompute);
                b.Write(cells, Access::UAVCompute);
                b.Write(cellRanges, Access::UAVCompute);
            },
            [c, streamPipeline, streamGroups](rdg::PassContext& ctx)
            {
                ctx.cmd.SetPipeline(streamPipeline);
                ctx.cmd.PushConstants(&c, sizeof(c));
                ctx.cmd.Dispatch(streamGroups[0], streamGroups[1], 1);
            });
    }
    const std::array<u32, 2> cellGroups = groups(mCellCount);
    graph.AddPass(
        "Forest.Cells", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(info, Access::SRVCompute);
            b.Read(plants, Access::SRVCompute);
            b.Write(cellRanges, Access::UAVCompute); // (read, through its UAV)
            b.Write(cells, Access::UAVCompute);      // (as well)
            b.Write(counters, Access::UAVCompute);
            b.Write(cellList, Access::UAVCompute);
        },
        [c, cellsPipeline, cellGroups](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(cellsPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(cellGroups[0], cellGroups[1], 1);
        });
    graph.AddPass(
        "Forest.Select", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(info, Access::SRVCompute);
            b.Read(plants, Access::SRVCompute);
            b.Read(models, Access::SRVCompute);
            b.Read(levels, Access::SRVCompute);
            b.Write(cellRanges, Access::UAVCompute); // (read, through its UAV)
            b.Write(cellList, Access::UAVCompute);   // (as well)
            b.Write(cells, Access::UAVCompute);
            b.Write(state, Access::UAVCompute); // (read, through its UAV)
            b.Write(counters, Access::UAVCompute);
            b.Write(requests, Access::UAVCompute);
        },
        [c, selectPipeline](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(selectPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(gpu::kForestSelectGroups, 1, 1);
        });
    graph.AddPass(
        "Forest.Allocate", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(info, Access::SRVCompute);
            b.Read(plants, Access::SRVCompute);
            b.Read(levels, Access::SRVCompute);
            b.Read(partData, Access::SRVCompute);
            b.Read(partTlas, Access::SRVCompute);
            b.Read(cellPartitions, Access::SRVCompute);
            b.Write(requests, Access::UAVCompute);
            b.Write(counters, Access::UAVCompute);
            b.Write(state, Access::UAVCompute);
            b.Write(slots, Access::UAVCompute);
            b.Write(slotPartitions, Access::UAVCompute);
            b.Write(ring, Access::UAVCompute);
            b.Write(live, Access::UAVCompute);
            b.Write(l0Stack, Access::UAVCompute);
            b.Write(writes, Access::UAVCompute);
            b.Write(ops, Access::UAVCompute);
        },
        [c, allocatePipeline](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(allocatePipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(1, 1, 1);
        });
    const std::array<u32, 2> slotGroups = groups(mCapacity);
    graph.AddPass(
        "Forest.Collect", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(info, Access::SRVCompute);
            b.Read(partTlas, Access::SRVCompute);
            b.Read(levels, Access::SRVCompute);
            b.Read(plants, Access::SRVCompute);
            b.Read(partData, Access::SRVCompute);
            b.Read(bones, Access::SRVCompute);
            b.Read(boneParents, Access::SRVCompute);
            b.Read(wind, Access::SRVCompute);
            b.Write(state, Access::UAVCompute);
            b.Write(slots, Access::UAVCompute);
            b.Write(slotPartitions, Access::UAVCompute);
            b.Write(posed, Access::UAVCompute);
            b.Write(posedRows, Access::UAVCompute);
            b.Write(ring, Access::UAVCompute);
            b.Write(live, Access::UAVCompute);
            b.Write(l0Stack, Access::UAVCompute);
            b.Write(counters, Access::UAVCompute);
            b.Write(writes, Access::UAVCompute);
            b.Write(ops, Access::UAVCompute);
        },
        [c, collectPipeline, slotGroups](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(collectPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(slotGroups[0], slotGroups[1], 1);
        });
    graph.AddPass(
        "Forest.Finish", rdg::PassFlags::Compute,
        [&](rdg::PassBuilder& b)
        {
            b.Read(info, Access::SRVCompute);
            b.Write(counters, Access::UAVCompute);
            b.Write(ops, Access::UAVCompute);
        },
        [c, finishPipeline](rdg::PassContext& ctx)
        {
            ctx.cmd.SetPipeline(finishPipeline);
            ctx.cmd.PushConstants(&c, sizeof(c));
            ctx.cmd.Dispatch(1, 1, 1);
        });
    const rhi::AccelStructHandle tlas = mTlas;
    graph.AddPass(
        "Forest.BuildTlas", rdg::PassFlags::Compute | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(ops, Access::SRVCompute);
            b.Read(writes, Access::SRVCompute);
            b.Read(plants, Access::SRVCompute); // the features read these through the scene's instances
            b.Read(slots, Access::SRVCompute);
            b.Read(posed, Access::SRVCompute);
            b.Read(posedRows, Access::SRVCompute);
            if (terrainBlas.IsValid())
            {
                b.Read(terrainBlas, Access::AccelStructRead);
            }
            b.Write(scratch, Access::UAVCompute);
            b.Write(token, Access::UAVCompute); // what the compute queue's tracers wait for
        },
        [tlas, ops, scratch](rdg::PassContext& ctx)
        {
            const rhi::BufferHandle o = ctx.Get(ops);
            ctx.cmd.BuildPartitionedTlas(tlas, {o, 0}, {o, 24}, ctx.Get(scratch), false);
        });
    // The counts, read back framesInFlight + 1 frames later (ReadStats).
    const size_t at = size_t(frame % mReadbacks.size());
    const rdg::BufferRef readback = graph.ImportBuffer(mReadbacks[at], Access::CopyDst, Access::CopyDst);
    mReadbackFrames[at] = frame;
    mReadbackMoves[at] = mNear ? mNear->Moves() : 0;
    graph.AddPass(
        "Forest.Stats", rdg::PassFlags::Copy | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(counters, Access::CopySrc);
            b.Read(ops, Access::CopySrc);
            b.Read(live, Access::CopySrc);
            b.Write(readback, Access::CopyDst);
        },
        [counters, ops, live, readback, chunkLive = mChunkLive, chunks = mChunks](rdg::PassContext& ctx)
        {
            const rhi::BufferHandle out = ctx.Get(readback);
            ctx.cmd.CopyBuffer(out, 0, ctx.Get(counters), 0, gpu::kForestCounters * 4);
            ctx.cmd.CopyBuffer(out, gpu::kForestCounters * 4, ctx.Get(ops), 0, 8);
            if (chunks > 0)
            {
                ctx.cmd.CopyBuffer(out, u64(kReadbackWords) * 4, ctx.Get(live), u64(chunkLive) * 4, u64(chunks) * 4);
            }
        });
    context.blackboard.SetBuffer(slots::kSceneTlasBuilt, token);
}

} // namespace air::renderer
