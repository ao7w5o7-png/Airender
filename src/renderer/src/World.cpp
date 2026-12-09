// Worlds of cells (World.h, docs/architecture.md §8.29): the cells' geometry, and checks of a description.

#include "air/renderer/World.h"

#include "air/renderer/ClusterGeometry.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace air::renderer
{

namespace
{

// The range of `level`'s cells that overlap the world's extent: [lo, hi) along x and z.
void LevelExtent(const WorldDesc& world, u32 level, i32& loX, i32& loZ, i32& hiX, i32& hiZ)
{
    auto down = [&](i32 v) { return i32(std::floor(std::ldexp(double(v), -int(level)))); };
    auto up = [&](i32 v) { return i32(std::ceil(std::ldexp(double(v), -int(level)))); };
    loX = down(world.minCellX);
    loZ = down(world.minCellZ);
    hiX = up(world.maxCellX);
    hiZ = up(world.maxCellZ);
}

} // namespace

u64 WorldDesc::LevelCellCapacity(u32 level) const
{
    // The cells within the unload distance of a point lie in a square of this many a side.
    const double size = LevelCellSize(level);
    const double reach = double(levels[level].loadDistance) * double(std::max(hysteresis, 1.0f));
    i32 loX = 0, loZ = 0, hiX = 0, hiZ = 0;
    LevelExtent(*this, level, loX, loZ, hiX, hiZ);
    const u64 side = u64(std::floor(2.0 * reach / size)) + 2;
    return std::min(side, u64(std::max(hiX - loX, 0))) * std::min(side, u64(std::max(hiZ - loZ, 0)));
}

u32 WorldDesc::InstanceCapacity() const
{
    if (instanceCapacity > 0)
    {
        return instanceCapacity;
    }
    u64 total = 0;
    for (u32 level = 0; level < levels.size(); ++level)
    {
        // (and a slot per cell for its HLOD)
        total += LevelCellCapacity(level) * (u64(levels[level].maxInstancesPerCell) + (levels[level].hlodError > 0.0f));
    }
    return u32(std::min<u64>(total, 1u << 23));
}

u32 WorldDesc::CellCapacity() const
{
    u64 total = 0;
    for (u32 level = 0; level < levels.size(); ++level)
    {
        total += LevelCellCapacity(level);
    }
    return u32(std::min<u64>(total, 1u << 20));
}

double WorldCellDistance(const WorldDesc& world, const WorldCell& cell, const WorldPosition& p)
{
    const double size = world.LevelCellSize(cell.level);
    const double x0 = double(cell.x) * size;
    const double z0 = double(cell.z) * size;
    const double dx = std::max({x0 - p.x, 0.0, p.x - (x0 + size)});
    const double dz = std::max({z0 - p.z, 0.0, p.z - (z0 + size)});
    return std::sqrt(dx * dx + dz * dz);
}

void WorldCellsNear(const WorldDesc& world, u32 level, const WorldPosition& p, double distance,
                    std::vector<WorldCell>& cells)
{
    cells.clear();
    if (level >= world.levels.size() || distance < 0.0)
    {
        return;
    }
    const double size = world.LevelCellSize(level);
    i32 loX = 0, loZ = 0, hiX = 0, hiZ = 0;
    LevelExtent(world, level, loX, loZ, hiX, hiZ);
    // (A cell whose square ends exactly `distance` short of `p` is within it: the range starts one before.)
    const i32 x0 = std::max(loX, i32(std::ceil((p.x - distance) / size)) - 1);
    const i32 x1 = std::min(hiX - 1, i32(std::floor((p.x + distance) / size)));
    const i32 z0 = std::max(loZ, i32(std::ceil((p.z - distance) / size)) - 1);
    const i32 z1 = std::min(hiZ - 1, i32(std::floor((p.z + distance) / size)));
    for (i32 z = z0; z <= z1; ++z)
    {
        for (i32 x = x0; x <= x1; ++x)
        {
            const WorldCell cell{level, x, z};
            if (WorldCellDistance(world, cell, p) <= distance)
            {
                cells.push_back(cell);
            }
        }
    }
    std::sort(cells.begin(), cells.end(), [&](const WorldCell& a, const WorldCell& b)
              { return WorldCellDistance(world, a, p) < WorldCellDistance(world, b, p); });
}

std::string ValidateWorld(const WorldDesc& world, const SceneDesc& scene)
{
    if (!world.source)
    {
        return std::format("world '{}' has no cell source", world.name);
    }
    if (world.levels.empty() || world.levels.size() > 16)
    {
        return std::format("world '{}' has {} levels (1 - 16)", world.name, world.levels.size());
    }
    if (!(world.cellSize > 0.0) || world.minCellX >= world.maxCellX || world.minCellZ >= world.maxCellZ)
    {
        return std::format("world '{}' has no extent", world.name);
    }
    if (!(world.hysteresis >= 1.0f))
    {
        return std::format("world '{}': hysteresis {} under 1", world.name, world.hysteresis);
    }
    for (const WorldLevel& level : world.levels)
    {
        if (!(level.loadDistance >= 0.0f) || level.maxInstancesPerCell == 0)
        {
            return std::format("world '{}': a level loads nothing", world.name);
        }
    }
    if (!scene.clusterGeometry)
    {
        return std::format("world '{}' without clustered meshes", world.name);
    }
    if (world.materialBase.size() != scene.clusterGeometry->meshes.size())
    {
        return std::format("world '{}' has {} material bases for {} clustered meshes", world.name,
                           world.materialBase.size(), scene.clusterGeometry->meshes.size());
    }
    bool any = false;
    for (size_t mesh = 0; mesh < world.materialBase.size(); ++mesh)
    {
        const u32 base = world.materialBase[mesh];
        if (base == gpu::kInvalidIndex)
        {
            continue;
        }
        any = true;
        for (const u32 part : scene.clusterGeometry->meshes[mesh].partMaterials)
        {
            if (u64(base) + part >= scene.materials.size())
            {
                return std::format("world '{}': mesh {}'s material {} is past the {} materials", world.name, mesh,
                                   base + part, scene.materials.size());
            }
        }
    }
    if (!any)
    {
        return std::format("world '{}' uses none of the clustered meshes", world.name);
    }
    if (world.InstanceCapacity() == 0)
    {
        return std::format("world '{}' has room for no instance", world.name);
    }
    for (const WorldHlod& hlod : world.hlods)
    {
        if (hlod.cell.level >= world.levels.size() || hlod.mesh >= scene.clusterGeometry->meshes.size() ||
            world.materialBase[hlod.mesh] == gpu::kInvalidIndex || !(hlod.error >= 0.0f))
        {
            return std::format("world '{}': the HLOD of cell ({}, {}) of level {} names no mesh of its own", world.name,
                               hlod.cell.x, hlod.cell.z, hlod.cell.level);
        }
    }
    if (!(world.dropPixels >= 0.0f))
    {
        return std::format("world '{}': dropPixels {} under 0", world.name, world.dropPixels);
    }
    return {};
}

ClusterInstance PlaceWorldInstance(const ClusterInstance& local, const WorldPosition& cellOrigin,
                                   const WorldPosition& origin)
{
    ClusterInstance placed = local;
    const WorldPosition offset = cellOrigin - origin;
    placed.transform[0][3] = float(double(local.transform[0][3]) + offset.x);
    placed.transform[1][3] = float(double(local.transform[1][3]) + offset.y);
    placed.transform[2][3] = float(double(local.transform[2][3]) + offset.z);
    return placed;
}

void FlattenWorld(SceneDesc& scene, const WorldPosition& at)
{
    if (!scene.world)
    {
        return;
    }
    const std::shared_ptr<const WorldDesc> world = std::move(scene.world);
    std::vector<WorldCell> cells;
    std::vector<ClusterInstance> made;
    for (u32 level = 0; level < world->levels.size(); ++level)
    {
        WorldCellsNear(*world, level, at, double(world->levels[level].loadDistance), cells);
        for (const WorldCell& cell : cells)
        {
            made.clear();
            world->source->MakeCell(cell, made);
            const WorldPosition origin = world->CellOrigin(cell);
            for (const ClusterInstance& local : made)
            {
                ClusterInstance& instance = scene.clusterInstances.emplace_back(PlaceWorldInstance(local, origin));
                instance.materialBase = world->materialBase[instance.mesh];
            }
        }
    }
}

} // namespace air::renderer
