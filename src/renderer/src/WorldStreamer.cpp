// A world's cells streaming around the camera (WorldStreamer.h).

#include "WorldStreamer.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/RenderFeature.h"

#include "ClusterScene.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace air::renderer
{

namespace
{

constexpr u32 kMaxMaking = 16;                 // cells made at once (background tasks)
constexpr double kReplanFraction = 1.0 / 32.0; // the camera's move that plans again, of the shortest load distance
constexpr u32 kMaxLevels = 16;
// An HLOD comes once its error is fine enough this much nearer than the instances' nearest point, and goes once it no
// longer is at that point: small moves of the camera do not switch it back and forth.
constexpr double kHlodMargin = 1.15;
// An instance out for its size comes back once it is this much larger than the size that dropped it.
constexpr double kGrow = 1.25;

u64 Mix(u64 h, u64 v)
{
    u64 x = h ^ (v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2));
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

double Unit(u64 h)
{
    return double(h >> 11) * 0x1.0p-53;
} // [0, 1)

float3 Transform(const float (&t)[3][4], float3 p)
{
    return float3(t[0][0] * p.x + t[0][1] * p.y + t[0][2] * p.z + t[0][3],
                  t[1][0] * p.x + t[1][1] * p.y + t[1][2] * p.z + t[1][3],
                  t[2][0] * p.x + t[2][1] * p.y + t[2][2] * p.z + t[2][3]);
}

float Scale(const float (&t)[3][4])
{
    float scale = 0.0f;
    for (u32 c = 0; c < 3; ++c)
    {
        scale = std::max(scale, std::sqrt(t[0][c] * t[0][c] + t[1][c] * t[1][c] + t[2][c] * t[2][c]));
    }
    return scale;
}

// From `p` to the nearest point of the box (0 inside; far beyond anything for an empty box) and to its farthest.
double BoxDistance(float3 p, float3 lo, float3 hi)
{
    if (lo.x > hi.x || lo.y > hi.y || lo.z > hi.z)
    {
        return 1e30;
    }
    const double dx = std::max({double(lo.x) - p.x, 0.0, double(p.x) - hi.x});
    const double dy = std::max({double(lo.y) - p.y, 0.0, double(p.y) - hi.y});
    const double dz = std::max({double(lo.z) - p.z, 0.0, double(p.z) - hi.z});
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double FarthestDistance(float3 p, float3 lo, float3 hi)
{
    const double dx = std::max(std::abs(double(p.x) - lo.x), std::abs(double(p.x) - hi.x));
    const double dy = std::max(std::abs(double(p.y) - lo.y), std::abs(double(p.y) - hi.y));
    const double dz = std::max(std::abs(double(p.z) - lo.z), std::abs(double(p.z) - hi.z));
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

WorldStreamer::WorldStreamer(std::shared_ptr<const WorldDesc> world, const ClusterGeometry& geometry)
    : mWorld(std::move(world)), mCapacity(mWorld->InstanceCapacity())
{
    mMeshSpheres.reserve(geometry.meshes.size());
    for (const ClusteredMesh& mesh : geometry.meshes)
    {
        mMeshSpheres.push_back(
            {(mesh.boundsMin + mesh.boundsMax) * 0.5f, hlsl::length(mesh.boundsMax - mesh.boundsMin) * 0.5f});
    }
    for (u32 i = 0; i < mWorld->hlods.size(); ++i)
    {
        mHlods.emplace(Key(mWorld->hlods[i].cell), i);
    }
    AIR_CHECK(mWorld->levels.size() <= kMaxLevels, "world '{}' has {} levels", mWorld->name, mWorld->levels.size());
    mStats.instanceCapacity = mCapacity;
    double shortest = 1e30;
    for (const WorldLevel& level : mWorld->levels)
    {
        shortest = std::min(shortest, double(level.loadDistance));
    }
    mReplanDistance = shortest * kReplanFraction;
}

WorldStreamer::~WorldStreamer()
{
    for (const auto& [key, cell] : mCells)
    {
        if (cell.task.IsValid())
        {
            cell.task.Wait();
        }
    }
}

void WorldStreamer::Attach(ClusterScene* clusters, SceneFramePasses* next)
{
    mClusters = clusters;
    mNext = next;
}

u64 WorldStreamer::Key(const WorldCell& cell)
{
    return u64(cell.level) << 60 | (u64(u32(cell.x)) & 0x3FFFFFFFull) << 30 | (u64(u32(cell.z)) & 0x3FFFFFFFull);
}

void WorldStreamer::Complete()
{
    for (auto it = mCells.begin(); it != mCells.end();)
    {
        Cell& c = it->second;
        if (c.state == CellState::Making && c.task.IsCompleted())
        {
            c.task = {};
            --mMaking;
            if (c.dropped)
            {
                it = mCells.erase(it);
                continue;
            }
            c.state = CellState::Made;
            ++mStats.totalCellsMade;
            const u32 most = mWorld->levels[c.cell.level].maxInstancesPerCell;
            if (c.made->size() > most) // the pool is sized by it
            {
                AIR_LOG(Warning, "World", "world '{}': cell ({}, {}) of level {} has {} instances, past its level's {}",
                        mWorld->name, c.cell.x, c.cell.z, c.cell.level, c.made->size(), most);
                c.made->resize(most);
            }
        }
        ++it;
    }
}

void WorldStreamer::Drop(Cell& c)
{
    for (const u32 slot : c.slots)
    {
        mClusters->RemoveInstance(slot);
    }
    mStats.instancesRemoved += u32(c.slots.size());
    c.slots.clear();
    c.spheres.clear();
    c.small.clear();
    c.out.clear();
    c.smallCount = 0;
    if (c.hlodSlot != gpu::kInvalidIndex)
    {
        mClusters->RemoveInstance(c.hlodSlot);
        c.hlodSlot = gpu::kInvalidIndex;
    }
    if (c.placed)
    {
        mClusters->RemovePartition(c.partition);
        c.placed = false;
    }
    if (c.state != CellState::Making) // else its task still writes them
    {
        c.made.reset();
    }
    c.dropped = true;
    ++mStats.cellsDropped;
    ++mStats.totalCellsDropped;
}

void WorldStreamer::Plan(const WorldPosition& camera)
{
    // Out of reach: past the unload distance.
    for (auto it = mCells.begin(); it != mCells.end();)
    {
        Cell& c = it->second;
        c.distance = WorldCellDistance(*mWorld, c.cell, camera);
        const double unload = double(mWorld->levels[c.cell.level].loadDistance) * double(mWorld->hysteresis);
        if (!c.dropped && c.distance > unload)
        {
            Drop(c);
        }
        if (c.dropped && c.state != CellState::Making)
        {
            it = mCells.erase(it);
            continue;
        }
        ++it;
    }
    // Within reach: within the load distance, coarse levels first (their cells hold the larger things), nearest first.
    mPlanPending = false;
    const WorldCellSource* source = mWorld->source.get();
    for (u32 level = u32(mWorld->levels.size()); level-- > 0 && !mPlanPending;)
    {
        WorldCellsNear(*mWorld, level, camera, double(mWorld->levels[level].loadDistance), mNear);
        for (const WorldCell& cell : mNear)
        {
            const auto [it, inserted] = mCells.try_emplace(Key(cell));
            Cell& c = it->second;
            if (!inserted)
            {
                c.dropped = false; // back within reach before its task completed
                continue;
            }
            if (mMaking >= kMaxMaking)
            {
                mCells.erase(it);
                mPlanPending = true; // planned again once a task completes
                break;
            }
            c.cell = cell;
            c.distance = WorldCellDistance(*mWorld, cell, camera);
            const auto hlod = mHlods.find(Key(cell));
            c.hlod = hlod != mHlods.end() ? hlod->second : gpu::kInvalidIndex;
            c.made = std::make_unique<std::vector<ClusterInstance>>();
            // Normal priority, as the clustered meshes' reads (ClusterScene): Background work runs at a lower OS
            // priority, which other processes keeping every core busy starve, and the camera's cells would not come.
            c.task = TaskSystem::Global().Launch(
                "World.MakeCell", [source, cell, out = c.made.get()] { source->MakeCell(cell, *out); }, {},
                TaskPriority::Normal);
            ++mMaking;
            ++mStats.cellsStarted;
        }
    }
}

void WorldStreamer::HandOver()
{
    mReady.clear();
    for (auto& [key, c] : mCells)
    {
        if (c.state == CellState::Made && !c.dropped)
        {
            mReady.push_back(&c);
        }
    }
    std::sort(mReady.begin(), mReady.end(), [](const Cell* a, const Cell* b) { return a->distance < b->distance; });
    u32 budget = mWorld->instancesPerFrame;
    for (Cell* c : mReady)
    {
        // Its instances are relative to its corner; the GPU's, to the render origin.
        const WorldPosition corner = mWorld->CellOrigin(c->cell);
        const std::vector<ClusterInstance>& made = *c->made;
        if (c->next < made.size() && !Place(*c))
        {
            return; // room once cells go
        }
        while (c->next < made.size() && budget > 0)
        {
            const ClusterInstance& local = made[c->next];
            const u32 slot = mClusters->AddInstance(PlaceWorldInstance(local, corner, mOrigin), c->partition);
            if (slot == gpu::kInvalidIndex)
            {
                mStats.poolFull = true; // room once cells go
                return;
            }
            c->slots.push_back(slot);
            const Sphere& around = mMeshSpheres[local.mesh];
            const Sphere sphere{Transform(local.transform, around.centre), around.radius * Scale(local.transform)};
            c->spheres.push_back(sphere);
            c->centresMin = hlsl::min(c->centresMin, sphere.centre);
            c->centresMax = hlsl::max(c->centresMax, sphere.centre);
            c->radiusMin = std::min(c->radiusMin, sphere.radius);
            c->radiusMax = std::max(c->radiusMax, sphere.radius);
            ++c->next;
            --budget;
            ++mStats.instancesAdded;
        }
        if (c->next < made.size())
        {
            return; // the frame's budget is spent
        }
        c->state = CellState::Loaded; // `made` stays: an origin that moves places its instances again
    }
}

bool WorldStreamer::Place(Cell& c)
{
    if (!c.placed)
    {
        if (!mClusters->AddPartition(c.partition)) // a partitioned TLAS's
        {
            mStats.poolFull = true;
            return false;
        }
        c.placed = true;
    }
    return true;
}

void WorldStreamer::Detail(const FrameContext& context, const WorldPosition& camera)
{
    // In pixels of the render height (what the cut's errors are in, ClusterErrorAngles), at the image's centre.
    const u32 height = std::max(context.renderHeight > 0 ? context.renderHeight : context.height, 1u);
    const float fov = context.camera.verticalFov;
    const double pixels = double(height) / (2.0 * std::tan(double(fov) * 0.5)); // per radian
    const double angle = double(mClusters->ViewErrorAngle(fov, height, std::max(context.height, 1u)));
    mStats.hlods = mStats.instancesHidden = mStats.instancesDropped = 0;
    for (auto& [key, c] : mCells)
    {
        if (c.dropped)
        {
            continue;
        }
        const WorldPosition corner = mWorld->CellOrigin(c.cell);
        const float3 eye = (camera - corner).ToFloat(); // relative to the cell's origin
        // Its HLOD where every instance would pick a cut at least as coarse as its finest level (ClusterFineEnough at
        // the nearest point of their finer groups, so that the switch stays within the pixel error), and meanwhile
        // while its instances are not all in.
        bool hlod = false;
        if (c.hlod != gpu::kInvalidIndex)
        {
            const WorldHlod& h = mWorld->hlods[c.hlod];
            const double margin = c.hlodSlot != gpu::kInvalidIndex ? 1.0 : kHlodMargin;
            hlod = c.state != CellState::Loaded ||
                   BoxDistance(eye, h.boundsMin, h.boundsMax) * angle >= double(h.error) * margin;
        }
        if (hlod && c.hlodSlot == gpu::kInvalidIndex && Place(c))
        {
            ClusterInstance in;
            in.mesh = mWorld->hlods[c.hlod].mesh;
            c.hlodSlot = mClusters->AddInstance(PlaceWorldInstance(in, corner, mOrigin), c.partition);
            mStats.poolFull = mStats.poolFull || c.hlodSlot == gpu::kInvalidIndex;
        }
        else if (!hlod && c.hlodSlot != gpu::kInvalidIndex)
        {
            mClusters->RemoveInstance(c.hlodSlot);
            c.hlodSlot = gpu::kInvalidIndex;
        }
        // Its instances out of the TLAS in the HLOD's place, else each while it is small.
        const bool hidden = c.hlodSlot != gpu::kInvalidIndex;
        if (!hidden)
        {
            Sizes(c, eye, pixels, key);
        }
        const size_t n = c.slots.size();
        c.out.resize(n, 0);
        for (size_t k = 0; k < n; ++k)
        {
            const u8 out = hidden || c.small[k] != 0 ? 1 : 0;
            if (c.out[k] != out)
            {
                mClusters->SetInstanceDropped(c.slots[k], out != 0);
                c.out[k] = out;
            }
        }
        mStats.hlods += hidden ? 1 : 0;
        mStats.instancesHidden += hidden ? u32(n) : 0;
        mStats.instancesDropped += hidden ? 0 : c.smallCount;
    }
}

void WorldStreamer::Sizes(Cell& c, float3 eye, double pixels, u64 key)
{
    // An instance's bounding sphere across, in pixels, against its own threshold between dropPixels and twice it (so
    // that instances of one size thin out over a range of distances), a quarter larger to come back.
    const size_t n = c.slots.size();
    c.small.resize(n, 0);
    const double drop = double(mWorld->dropPixels);
    if (n == 0)
    {
        return;
    }
    // The whole cell at once where all its instances are larger than any threshold, or all smaller.
    const double nearest = BoxDistance(eye, c.centresMin, c.centresMax);
    const double farthest = std::max(FarthestDistance(eye, c.centresMin, c.centresMax), 1e-6);
    const double largest = nearest > double(c.radiusMax) ? 2.0 * c.radiusMax / nearest * pixels : 1e30;
    const double smallest = 2.0 * c.radiusMin / farthest * pixels;
    if (!(drop > 0.0) || smallest >= 2.0 * drop * kGrow)
    {
        if (c.smallCount > 0)
        {
            std::fill(c.small.begin(), c.small.end(), u8(0));
            c.smallCount = 0;
        }
        return;
    }
    if (largest < drop)
    {
        std::fill(c.small.begin(), c.small.end(), u8(1));
        c.smallCount = u32(n);
        return;
    }
    u32 count = 0;
    for (size_t k = 0; k < n; ++k)
    {
        const Sphere& s = c.spheres[k];
        const float3 d = s.centre - eye;
        const double distance = std::sqrt(double(hlsl::dot(d, d)));
        const double size = distance > double(s.radius) ? 2.0 * s.radius / distance * pixels : 1e30;
        const double threshold = drop * (1.0 + Unit(Mix(key, k)));
        const bool small = c.small[k] != 0 ? size < threshold * kGrow : size < threshold;
        c.small[k] = small ? 1 : 0;
        count += small ? 1 : 0;
    }
    c.smallCount = count;
}

void WorldStreamer::MoveOrigin(const WorldPosition& origin)
{
    mOrigin = origin;
    for (auto& [key, c] : mCells)
    {
        if (c.dropped)
        {
            continue;
        }
        const WorldPosition corner = mWorld->CellOrigin(c.cell);
        for (size_t k = 0; k < c.slots.size(); ++k)
        {
            mClusters->MoveInstance(c.slots[k], PlaceWorldInstance((*c.made)[k], corner, mOrigin).transform);
        }
        if (c.hlodSlot != gpu::kInvalidIndex)
        {
            mClusters->MoveInstance(c.hlodSlot, PlaceWorldInstance(ClusterInstance{}, corner, mOrigin).transform);
        }
    }
}

void WorldStreamer::AskForPipelines(const std::filesystem::path& shaderRoot)
{
    if (mNext)
    {
        mNext->AskForPipelines(shaderRoot);
    }
}

bool WorldStreamer::WaitForPipelines()
{
    return !mNext || mNext->WaitForPipelines();
}

void WorldStreamer::AddFramePasses(FrameContext& context, const std::filesystem::path& shaderRoot)
{
    AIR_CHECK(mClusters, "world '{}' streams without clustered meshes", mWorld->name);
    {
        AIR_PROFILE_SCOPE("World.Stream");
        const auto start = std::chrono::steady_clock::now();
        mStats.instancesAdded = mStats.instancesRemoved = mStats.cellsStarted = mStats.cellsDropped = 0;
        mStats.poolFull = false;
        Complete();
        const WorldPosition camera = mOrigin + context.camera.position; // in the description's coordinates
        const double moved = std::hypot(camera.x - mPlannedAt.x, camera.z - mPlannedAt.z);
        if (!mPlanned || mPlanPending || moved > mReplanDistance)
        {
            Plan(camera);
            mPlannedAt = camera;
            mPlanned = true;
        }
        HandOver();
        Detail(context, camera);
        mStats.cellsLoaded = mStats.cellsPending = mStats.cellsMaking = 0;
        for (const auto& [key, c] : mCells)
        {
            mStats.cellsLoaded += !c.dropped && c.state == CellState::Loaded ? 1 : 0;
            mStats.cellsPending += !c.dropped && c.state == CellState::Made ? 1 : 0;
            mStats.cellsMaking += !c.dropped && c.state == CellState::Making ? 1 : 0;
        }
        mStats.instances = mClusters->StreamedInstances();
        mStats.instancesTraced =
            mStats.instances - std::min(mStats.instances, mStats.instancesHidden + mStats.instancesDropped);
        mStats.cpuMilliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    if (mNext)
    {
        mNext->AddFramePasses(context, shaderRoot);
    }
}

bool WorldStreamer::IsStreaming() const
{
    return !mPlanned || mPlanPending || mStats.cellsPending > 0 || mStats.cellsMaking > 0;
}

} // namespace air::renderer
