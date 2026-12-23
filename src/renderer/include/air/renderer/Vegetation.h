#pragma once

// Vegetation (docs/architecture.md §8.31): trees and shrubs placed procedurally, cell by cell, from a seed and biome
// rules on whatever ground a GroundQuery describes; nothing about them is stored. PlaceCell is a pure function of
// (cell, seed, rules, ground), so a world streamed in cells (any cell, in any order, on any thread) and a scene made
// at once place the same plants, and the same on every platform (positions in double precision, PortableMath's
// functions). The plants' forms come from the vegetation assets (python3 tools/air.py fetch-scenes vegetation: oaks
// and hazels made from photos in Blender, tools/blender/trees), as meshes or clustered meshes (ClusterVegetation).

#include "air/renderer/SceneDesc.h"
#include "air/renderer/World.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

class Terrain;

// The ground plants stand on: its height and upward normal under a point (x, z) of the world (y up). Thread-safe.
class GroundQuery
{
public:
    virtual ~GroundQuery() = default;
    // false where there is no ground under (x, z).
    virtual bool Sample(double x, double z, float& height, float3& normal) const = 0;
};

// Level ground at a height, everywhere.
class PlaneGround final : public GroundQuery
{
public:
    explicit PlaneGround(float height = 0.0f) : mHeight(height) {}
    bool Sample(double x, double z, float& height, float3& normal) const override;

private:
    float mHeight;
};

// The highest of a scene's triangles under a point: rays cast straight down on the CPU, through a grid over x and z
// of the triangles' footprints. Built from the instances `use` accepts (all when empty), as they stand in `scene`.
class MeshGround final : public GroundQuery
{
public:
    explicit MeshGround(const SceneDesc& scene, std::function<bool(const Instance&)> use = {}, float cellSize = 4.0f);
    bool Sample(double x, double z, float& height, float3& normal) const override;
    u32 TriangleCount() const { return u32(mTriangles.size() / 3); }

private:
    std::vector<float3> mTriangles; // world space, three corners each
    std::vector<u32> mCellStart;    // per grid cell, into mCellTriangles (one more than there are cells)
    std::vector<u32> mCellTriangles;
    float mCellSize = 4.0f;
    float mMinX = 0.0f, mMinZ = 0.0f;
    u32 mColumns = 0, mRows = 0;
};

// A terrain's ground (Terrain.h, docs/architecture.md §8.30): Terrain::HeightAt and NormalAt where it Contains the
// point (the scene's coordinates, the terrain's own), none beyond.
class TerrainGround final : public GroundQuery
{
public:
    explicit TerrainGround(std::shared_ptr<const Terrain> terrain) : mTerrain(std::move(terrain)) {}
    bool Sample(double x, double z, float& height, float3& normal) const override;

private:
    std::shared_ptr<const Terrain> mTerrain;
};

// What decides where one species grows. A species keeps its own plants `spacing` apart and stays `clearance` away
// from the plants of the species before it in BiomeRules::species (the larger ones: shrubs off tree trunks).
struct SpeciesRule
{
    std::string name;       // the asset's species ("Oak", "Hazel"): its forms (VegetationLibrary)
    u32 forms = 1;          // forms to pick from (PlantInstance::form)
    float density = 0.0f;   // candidates per square metre where the density map is 1, before spacing thins them
    float spacing = 1.0f;   // metres between two plants of the species at least
    float clearance = 0.0f; // metres from every plant of the species before it at least
    // The density map: patches of the species over `cover` of the land, about `patchSize` metres across, faded in by
    // `patchiness` (0: the map is 1 everywhere), times BiomeRules::density.
    float cover = 0.5f;
    float patchSize = 100.0f;
    float patchiness = 0.0f;
    float maxSlope = 35.0f; // degrees
    float minAltitude = -1e9f;
    float maxAltitude = 1e9f;
    float minScale = 0.85f;
    float maxScale = 1.15f;
    float sink = 0.1f; // metres the plant stands in the ground (its foot on a slope)
};

struct BiomeRules
{
    std::vector<SpeciesRule> species; // the larger ones first
    double cellSize = 256.0;          // metres
    // Optional: a further density factor in [0, 1] per species and point (a clearing, a road, the terrain's own
    // masks). Must be a pure, thread-safe function too, the same on every platform.
    std::function<float(u32 species, double x, double z)> density;
};

struct CellKey
{
    i32 x = 0; // the cell spans [x, x + 1) * cellSize along x, likewise z
    i32 z = 0;
    bool operator==(const CellKey&) const = default;
};

struct PlantInstance
{
    u32 species = 0;        // into BiomeRules::species
    u32 form = 0;           // < SpeciesRule::forms
    WorldPosition position; // its foot, on the ground (less SpeciesRule::sink)
    float yaw = 0.0f;       // radians about +y
    float scale = 1.0f;
    u64 key = 0; // the same plant's key in every placement that holds it (its candidate's hash)
    bool operator==(const PlantInstance&) const = default;
};

// The plants of a cell whose foot lies in it, ordered by species then key: a pure function of its arguments. Each
// species' candidates are scattered over a grid aligned to the world (a Poisson count per square, positions, sizes
// and forms from a hash of the seed, the species and the square), kept where the density map, the ground's slope and
// altitude allow, and thinned by priority to `spacing` (Matern's second hard-core process: a candidate stays unless a
// higher-priority one lies within reach) and `clearance`; candidates across the cell's border take part as well, so
// the plants of neighbouring cells keep their distances too.
std::vector<PlantInstance> PlaceCell(CellKey cell, u64 seed, const BiomeRules& rules, const GroundQuery& ground);

// The cells a rectangle of the world (x0, z0) - (x1, z1) touches.
std::vector<CellKey> CellsCovering(double x0, double z0, double x1, double z1, double cellSize);

// The vegetation assets' forms, added to a scene as meshes and materials (no instances): per species name, its forms
// in order (Oak_A, Oak_B, ...), each a mesh per material; and the meadow's ground material with the metres its
// textures span.
struct VegetationLibrary
{
    struct Part
    {
        u32 mesh = 0;
        u32 material = 0;
    };
    struct Form
    {
        std::string name;
        std::vector<Part> parts;
        float3 boundsMin, boundsMax;
        u32 clusterMesh = ~0u; // its clustered mesh (ClusterVegetation; ~0u: none)
    };
    struct Species
    {
        std::string name;
        std::vector<Form> forms;
    };
    std::vector<Species> species;
    u32 clusterMaterialBase = 0; // the forms' clustered instances' material base (ClusterVegetation)
    u32 groundMaterial = ~0u;    // ~0u: none
    float groundExtent = 1.0f;   // metres the ground material's textures span
    u32 triangles = 0;           // of all forms
    const Species* Find(std::string_view name) const;
};

// Reads <scene assets>/vegetation/vegetation.glb into `scene`'s meshes and materials; false with `error` when it is
// not built (python3 tools/air.py fetch-scenes vegetation) or holds no plants.
bool LoadVegetation(SceneDesc& scene, VegetationLibrary& library, std::string* error = nullptr);

// Instances of the plants (their species by name in `rules`; a species the library lacks is skipped). Returns how
// many plants it added.
u32 AddPlants(SceneDesc& scene, const VegetationLibrary& library, const BiomeRules& rules,
              std::span<const PlantInstance> plants);

// The library's forms as clustered meshes (docs/architecture.md §8.31): one per form, its parts (bark, leaves) the
// mesh's parts, their materials relative to the forms' first (VegetationLibrary::clusterMaterialBase: every plant's
// material base), the levels of its leaf cards (Mesh::leafCards) aggregating them, its cut out clusters marked for
// opacity micromaps (SceneDesc::clusterMicromaps). Sets scene.clusterGeometry and each form's clusterMesh: built in
// parallel, or read from `cache` (a file; empty: none) when it holds the same forms. False with `error` when the scene
// has clustered meshes already, or the cache cannot be written.
bool ClusterVegetation(SceneDesc& scene, VegetationLibrary& library, const std::filesystem::path& cache,
                       std::string* error = nullptr);
// Where ClusterVegetation keeps the assets' clusters: SceneAssetsDirectory()/vegetation_clusters/vegetation.clusters.
std::filesystem::path VegetationClusterCache();

// A plant as a clustered instance of its form (ClusterVegetation), its translation relative to `origin` (the
// difference taken in double precision, rounded once). nullopt for a species or form the library lacks.
std::optional<ClusterInstance> ClusteredPlant(const VegetationLibrary& library, const BiomeRules& rules,
                                              const PlantInstance& plant, const WorldPosition& origin = {});
// Clustered instances of the plants (scene.clusterInstances). Returns how many plants it added.
u32 AddClusteredPlants(SceneDesc& scene, const VegetationLibrary& library, const BiomeRules& rules,
                       std::span<const PlantInstance> plants);

// The plants of a world's cells (World.h, docs/architecture.md §8.31): a cell of level l places the species
// `levelSpecies[l]` names (PlaceCell over the cell's square with the rules' cells that size, the species before them
// placed too for their clearances) as clustered instances of their forms relative to the cell's corner. Like
// PlaceCell a pure function of the cell: cells are made in any order, on any thread, and again when they come back.
class VegetationCellSource final : public WorldCellSource
{
public:
    // `cellSize`: level 0's (WorldDesc::cellSize).
    VegetationCellSource(std::shared_ptr<const VegetationLibrary> library, const BiomeRules& rules, u64 seed,
                         std::shared_ptr<const GroundQuery> ground, std::vector<std::vector<u32>> levelSpecies,
                         double cellSize);
    void MakeCell(const WorldCell& cell, std::vector<ClusterInstance>& instances) const override;
    // The plants of the cell (what MakeCell makes its instances of).
    std::vector<PlantInstance> Plants(const WorldCell& cell) const;

private:
    std::shared_ptr<const VegetationLibrary> mLibrary;
    std::vector<BiomeRules> mRules; // per level: its species and those before them, its cells' size
    u64 mSeed = 0;
    std::shared_ptr<const GroundQuery> mGround;
    std::vector<std::vector<u32>> mLevelSpecies;
    double mCellSize = 256.0;
};

} // namespace air::renderer
