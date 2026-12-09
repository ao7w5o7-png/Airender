#pragma once

// Worlds larger than what is loaded at once (docs/architecture.md §8.29): a world's clustered instances are split into
// the cells of a quadtree's levels, made (generated or read) on background tasks when the camera comes near a cell and
// dropped again once it is far, so that what a frame holds, and what its CPU and GPU work cost, follow what is near
// the camera rather than the world's size. Positions in the world are kept in double precision on the CPU (a cell's
// origin, the render origin); the GPU sees them relative to the render origin, near the camera (Scene.h).

#include "air/core/Types.h"
#include "air/renderer/Scene.h"

#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace air::renderer
{

// A cell of a world's quadtree: level 0's cells are WorldDesc::cellSize a side, level l's 2^l times that, and cell
// (x, z) of level l covers [x, x + 1) x [z, z + 1) cells of its size along x and z, at every height.
struct WorldCell
{
    u32 level = 0;
    i32 x = 0;
    i32 z = 0;
    bool operator==(const WorldCell&) const = default;
};

// What makes a cell's instances: a generator, or a reader of files. Called on background tasks, several cells at once,
// so it is const and thread-safe, and a cell always gives the same instances (it is made again when it comes back).
class WorldCellSource
{
public:
    virtual ~WorldCellSource() = default;
    // The clustered instances of `cell`, their transforms relative to its origin (WorldDesc::CellOrigin), their meshes
    // and materials the scene's (SceneDesc::clusterGeometry, SceneDesc::materials).
    virtual void MakeCell(const WorldCell& cell, std::vector<ClusterInstance>& instances) const = 0;
};

struct WorldLevel
{
    // A cell loads when the camera comes this close to it (horizontally, metres to its square) and unloads once it is
    // WorldDesc::hysteresis times as far.
    float loadDistance = 512.0f;
    u32 maxInstancesPerCell = 1024; // the most a cell of this level holds: sizes the instance pool
    // Its cells' HLODs (AddWorldHlods): every instance's cut at this error, in metres, merged into one mesh per cell
    // and clustered again. 0: none.
    float hlodError = 0.0f;
};

// A cell's HLOD (docs/architecture.md §8.29): its instances' cuts at its level's hlodError merged by material into one
// clustered mesh (relative to the cell's origin, unscaled), every error of whose DAG is raised by `error`, so that
// each of its cuts is within its error of the instances themselves. The cell shows it in their place where `error` is
// fine enough everywhere within `boundsMin` .. `boundsMax` (relative to the cell's origin: every instance's finer
// groups' bounds), so where every instance would pick a cut at least that coarse.
struct WorldHlod
{
    WorldCell cell;
    u32 mesh = 0; // SceneDesc::clusterGeometry->meshes
    float error = 0.0f;
    float3 boundsMin{};
    float3 boundsMax{};
};

// What AddWorldHlods built or read.
struct WorldHlodSummary
{
    u32 meshes = 0;
    u64 instances = 0;     // the cells' instances merged
    u64 baseTriangles = 0; // their cuts' (the HLODs' finest levels)
    u64 triangles = 0;     // every level's
    u64 geometryBytes = 0;
    bool built = false; // false: read from the cache
    double seconds = 0.0;
};

struct WorldDesc
{
    std::string name;
    double cellSize = 256.0;        // level 0's cells, metres
    std::vector<WorldLevel> levels; // level 0 first: level l's cells are 2^l of level 0's a side
    // The world's extent in level 0's cells: [minCellX, maxCellX) x [minCellZ, maxCellZ); the cells of coarser levels
    // that overlap it hold its instances, none outside.
    i32 minCellX = 0;
    i32 minCellZ = 0;
    i32 maxCellX = 0;
    i32 maxCellZ = 0;
    float hysteresis = 1.25f;
    // Per clustered mesh (SceneDesc::clusterGeometry->meshes), the material base of its instances
    // (ClusterInstance::materialBase): a mesh's instances share one (ClusterScene), and its groups' slots take it when
    // they stream in, before any of its instances may be loaded. kInvalidIndex: a mesh the world does not use.
    std::vector<u32> materialBase;
    // Slots for instances in the GPU tables (ClusterScene): 0, InstanceCapacity's bound. A cell whose instances find no
    // room waits for cells to go.
    u32 instanceCapacity = 0;
    // Instances that enter the GPU tables per frame at most: what a frame uploads stays bounded however many cells come
    // in at once (the nearest cells first).
    u32 instancesPerFrame = 8192;
    std::shared_ptr<const WorldCellSource> source;
    // The cells' HLODs (AddWorldHlods), in any order: a cell without one shows its instances at every distance.
    std::vector<WorldHlod> hlods;
    WorldHlodSummary hlodSummary;
    // Instances whose bounding sphere covers fewer than about this many pixels of the render height across leave the
    // TLAS until they are larger again: each at its own size between this and twice it, so that they thin out over
    // distance rather than at one. 0: every instance stays.
    float dropPixels = 1.0f;

    double LevelCellSize(u32 level) const { return std::ldexp(cellSize, int(level)); }
    // The cell's corner of lowest x and z, at height 0: what its instances' transforms are relative to.
    WorldPosition CellOrigin(const WorldCell& cell) const
    {
        const double size = LevelCellSize(cell.level);
        return {double(cell.x) * size, 0.0, double(cell.z) * size};
    }
    // The most instances loaded at once: per level, the cells within reach of its unload distance from any point (a
    // square of them) times its cells' most (and one more for an HLOD); instanceCapacity when set.
    u32 InstanceCapacity() const;
    // The most cells loaded at once (each takes a partition of a partitioned TLAS, ClusterScene).
    u32 CellCapacity() const;
    u64 LevelCellCapacity(u32 level) const;
};

// The horizontal distance from `p` to the cell's square (0 inside).
double WorldCellDistance(const WorldDesc& world, const WorldCell& cell, const WorldPosition& p);
// The cells of `level` in the world whose square comes within `distance` of `p` (horizontally), nearest first. The work
// follows the cells near `p`, not the world's size.
void WorldCellsNear(const WorldDesc& world, u32 level, const WorldPosition& p, double distance,
                    std::vector<WorldCell>& cells);
// Checks the description against the scene's clustered meshes and materials: the first problem or an empty string.
std::string ValidateWorld(const WorldDesc& world, const SceneDesc& scene);
// A cell's instance (its translation relative to the cell's origin) placed relative to `origin`: the translation's
// sum taken in double precision, rounded once.
ClusterInstance PlaceWorldInstance(const ClusterInstance& local, const WorldPosition& cellOrigin,
                                   const WorldPosition& origin = {});
// Builds the HLODs of the cells of the world's levels with an hlodError (WorldHlod: every cell made, its instances'
// cuts merged and clustered, the cells in parallel), or reads them from `cacheFile` (a format of its own, written after
// a build; empty: none) when it holds them for the same cells, meshes and errors, and appends their meshes to
// `geometry` (its geometry in memory), material bases to world.materialBase, and entries to world.hlods. False with
// `error` when the cache could not be written; the HLODs are added all the same.
bool AddWorldHlods(WorldDesc& world, ClusterGeometry& geometry, const std::filesystem::path& cacheFile,
                   std::string* error);

// What a world holds once streaming settled with the camera at `at` (the cells within each level's load distance) as
// fixed clustered instances (SceneDesc::clusterInstances), and the scene without its world: the same instances
// without streaming, to compare with (tests, aircli --world-fixed). Makes the cells on the calling thread.
void FlattenWorld(SceneDesc& scene, const WorldPosition& at);

// A world's streaming (Scene::GetWorldStats): its cells and instances now, and this frame's changes.
struct WorldStats
{
    u32 cellsLoaded = 0;  // their instances in the GPU tables (all of them)
    u32 cellsPending = 0; // made, their instances (some of them) waiting for room or for the frame's budget
    u32 cellsMaking = 0;  // their source still making them (background tasks)
    u32 instances = 0;    // in the GPU tables
    u32 instanceCapacity = 0;
    u32 instancesAdded = 0; // this frame
    u32 instancesRemoved = 0;
    u32 hlods = 0;            // cells that show their HLOD (its instance in the GPU tables)
    u32 instancesHidden = 0;  // in the tables, but out of the TLAS in their cell's HLOD's place
    u32 instancesDropped = 0; // in the tables, but out of the TLAS for their size (WorldDesc::dropPixels)
    u32 instancesTraced = 0;  // the world's instances in the TLAS: its HLODs' and the rest
    u32 cellsStarted = 0;     // this frame
    u32 cellsDropped = 0;
    u64 totalCellsMade = 0; // since the scene was made
    u64 totalCellsDropped = 0;
    bool poolFull = false;        // some cell waited for room this frame
    double cpuMilliseconds = 0.0; // the frame thread's planning and hand-over this frame
};

// The procedural world of props (`prop_world`, docs/architecture.md §8.29): villages of houses round paved squares,
// colonnades and walls of ruins, fields of boulders and rings of standing stones spread over `sizeKm` x `sizeKm`
// kilometres in cells of 256 m on three levels (small props near the camera; villages, ruins, stone circles and
// boulders farther; towers, windmills and crags farthest), on a meadow. Deterministic, made from procedural clustered
// meshes (`detail` scales their triangles and the meadow's texels: 1 the full ones, less for tests), with no
// downloads.
struct PropWorldOptions
{
    float sizeKm = 4.0f;
    float detail = 1.0f;
    float density = 1.0f; // props per cell, relative
    u32 seed = 1;
    // The cells' HLODs (AddWorldHlods), cached in SceneAssetsDirectory()/prop_world_hlod in a file named by these
    // options unless `hlodCached` is false; none past 8 km (made at load for every cell, they are kept in memory). Off
    // by default: here they halve the TLAS but cost frame time and memory (docs/architecture.md §8.29).
    bool hlod = false;
    bool hlodCached = true;
    float dropPixels = 1.0f; // WorldDesc::dropPixels
};
SceneDesc MakePropWorld(const PropWorldOptions& options = {});

} // namespace air::renderer
