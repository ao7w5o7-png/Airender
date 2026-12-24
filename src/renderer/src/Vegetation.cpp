// Procedural placement of trees and shrubs, the ground it stands them on, and the vegetation assets
// (docs/architecture.md §8.31).

#include "air/renderer/Vegetation.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/detail/ParallelFor.h"
#include "air/renderer/detail/PortableMath.h"
#include "air/renderer/detail/SceneBuilders.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <numbers>
#include <optional>
#include <unordered_map>

namespace air::renderer
{
namespace
{

using hlsl::cross;
using hlsl::dot;
using hlsl::normalize;

constexpr float kPi = std::numbers::pi_v<float>;
// What the cut takes the trees' measured errors for (ClusterMeshPart::errorWeight, docs/architecture.md §8.31). The
// bark's silhouettes looked the same at two pixels as at one, and the wood's visibility pass fell from 11.5 to 9.1 ms
// at 1280 x 720 rendered. The leaves keep theirs: aggregated cards keep a canopy's area and colour but not its texture
// at the pixel's scale, where fewer, larger cards average less (weighed 0.7, a distant canopy's local contrast rose
// 8%, at 0.35 31%: it sparkled).
constexpr float kLeafCardErrorWeight = 1.0f;
constexpr float kBarkErrorWeight = 0.5f;

// SplitMix64's finaliser: every bit of the input moves every bit of the output.
u64 Mix(u64 x)
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

u64 Hash(u64 seed, u64 a, i64 b, i64 c)
{
    return Mix(Mix(Mix(seed ^ Mix(a)) ^ u64(b)) ^ (u64(c) * 0x632be59bd9b4e019ull));
}

// Value noise on an integer lattice, smoothly blended: [0, 1].
float LatticeValue(u64 seed, i32 x, i32 z)
{
    return float(Hash(seed, 0x5eedu, x, z) >> 40) * (1.0f / 16777216.0f);
}

float ValueNoise(u64 seed, float x, float z)
{
    const float fx = std::floor(x);
    const float fz = std::floor(z);
    const i32 ix = i32(fx);
    const i32 iz = i32(fz);
    float tx = x - fx;
    float tz = z - fz;
    tx = tx * tx * (3.0f - 2.0f * tx);
    tz = tz * tz * (3.0f - 2.0f * tz);
    const float a = LatticeValue(seed, ix, iz) + (LatticeValue(seed, ix + 1, iz) - LatticeValue(seed, ix, iz)) * tx;
    const float b =
        LatticeValue(seed, ix, iz + 1) + (LatticeValue(seed, ix + 1, iz + 1) - LatticeValue(seed, ix, iz + 1)) * tx;
    return a + (b - a) * tz;
}

// Three octaves of it.
float Fbm(u64 seed, float x, float z)
{
    return (ValueNoise(seed, x, z) + 0.5f * ValueNoise(seed + 1u, 2.03f * x + 17.0f, 2.03f * z - 9.0f) +
            0.25f * ValueNoise(seed + 2u, 4.01f * x - 31.0f, 4.01f * z + 5.0f)) /
           1.75f;
}

float SmoothStep(float lo, float hi, float x)
{
    const float t = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// A Poisson count of mean `mean` (Knuth's product of uniforms; a rounded normal for large means).
u32 Poisson(detail::Random& random, float mean)
{
    if (mean <= 0.0f)
    {
        return 0u;
    }
    if (mean > 40.0f)
    {
        // Box-Muller from two uniforms (always two, so that the sequence after it does not depend on the branch).
        const float u1 = std::max(random.Next(), 1e-7f);
        const float u2 = random.Next();
        const double normal = std::sqrt(-2.0 * detail::PortableLog(double(u1))) *
                              detail::PortableCos(2.0 * std::numbers::pi * double(u2));
        return u32(std::max(0.0, std::round(double(mean) + std::sqrt(double(mean)) * normal)));
    }
    const float limit = float(detail::PortableExp2(-double(mean) * std::numbers::log2e));
    u32 count = 0;
    float product = random.Next();
    while (product > limit && count < 200u)
    {
        ++count;
        product *= random.Next();
    }
    return count;
}

struct Rect
{
    double x0, z0, x1, z1;
    Rect Grown(double m) const { return {x0 - m, z0 - m, x1 + m, z1 + m}; }
    bool Contains(double x, double z) const { return x >= x0 && x < x1 && z >= z0 && z < z1; }
};

struct Candidate
{
    double x = 0.0;
    double z = 0.0;
    float height = 0.0f;
    u32 priority = 0;
    u32 form = 0;
    float yaw = 0.0f;
    float scale = 1.0f;
    u64 key = 0;
};

// Higher priority first; the key breaks ties.
bool Outranks(const Candidate& a, const Candidate& b)
{
    return a.priority != b.priority ? a.priority > b.priority : a.key > b.key;
}

// The squares candidates are scattered over: as wide as the spacing (so that the candidates within reach of one lie
// in its square's 3 x 3 neighbourhood), and not so small that there are too many of them.
double SquareSize(const SpeciesRule& rule)
{
    return std::max(double(rule.spacing), 2.0);
}

u64 SquareKey(i32 x, i32 z)
{
    return (u64(u32(x)) << 32) | u64(u32(z));
}

float DensityAt(u64 seed, u32 s, const SpeciesRule& rule, const BiomeRules& rules, double x, double z)
{
    float density = 1.0f;
    if (rule.patchiness > 0.0f)
    {
        const float n = Fbm(Hash(seed, 0xd3a5u, s, 0), float(x / rule.patchSize), float(z / rule.patchSize));
        // Value noise's sums gather round 0.5: a patch's edge about where `cover` of the land lies above it.
        const float edge = 0.5f + 0.32f * (0.5f - rule.cover);
        density = 1.0f + (SmoothStep(edge - 0.06f, edge + 0.06f, n) - 1.0f) * rule.patchiness;
    }
    if (rules.density)
    {
        density *= std::clamp(rules.density(s, x, z), 0.0f, 1.0f);
    }
    return density;
}

// The candidates of species `s` in `area` that the density map, the ground's slope and its altitude let grow.
std::vector<Candidate> Candidates(u64 seed, u32 s, const BiomeRules& rules, const GroundQuery& ground, Rect area)
{
    const SpeciesRule& rule = rules.species[s];
    const double size = SquareSize(rule);
    const float minUp =
        float(detail::PortableCos(std::clamp(double(rule.maxSlope), 0.0, 90.0) * (std::numbers::pi / 180.0)));
    std::vector<Candidate> out;
    const i32 sx0 = i32(std::floor(area.x0 / size));
    const i32 sx1 = i32(std::floor(area.x1 / size));
    const i32 sz0 = i32(std::floor(area.z0 / size));
    const i32 sz1 = i32(std::floor(area.z1 / size));
    for (i32 sz = sz0; sz <= sz1; ++sz)
    {
        for (i32 sx = sx0; sx <= sx1; ++sx)
        {
            // Every candidate of a square draws the same numbers whatever becomes of it, so that each one's
            // values depend on the square alone.
            const u64 square = Hash(seed, s + 1u, sx, sz);
            detail::Random random(square);
            const u32 count = Poisson(random, float(double(rule.density) * size * size));
            for (u32 i = 0; i < count; ++i)
            {
                // One draw a statement: the order of a call's arguments, or of an operator's operands, is the
                // compiler's to choose.
                Candidate c;
                c.x = (double(sx) + double(random.Next())) * size;
                c.z = (double(sz) + double(random.Next())) * size;
                c.priority = random.NextU32();
                c.form = rule.forms > 0u ? random.NextU32() % rule.forms : 0u;
                c.yaw = random.Next() * 2.0f * kPi;
                c.scale = rule.minScale + (rule.maxScale - rule.minScale) * random.Next();
                const float roll = random.Next();
                c.key = Mix(square + i);
                if (!area.Contains(c.x, c.z) || roll >= DensityAt(seed, s, rule, rules, c.x, c.z))
                {
                    continue;
                }
                float3 normal;
                if (!ground.Sample(c.x, c.z, c.height, normal) || normal.y < minUp || c.height < rule.minAltitude ||
                    c.height > rule.maxAltitude)
                {
                    continue;
                }
                out.push_back(c);
            }
        }
    }
    return out;
}

// Points bucketed by squares of `size`: those within `size` of a point lie in its square's 3 x 3 neighbourhood.
class PointGrid
{
public:
    explicit PointGrid(double size) : mSize(size) {}
    void Add(double x, double z, u32 index) { mCells[Key(x, z)].push_back(index); }
    template <typename F> void ForNear(double x, double z, F&& f) const
    {
        const i32 cx = i32(std::floor(x / mSize));
        const i32 cz = i32(std::floor(z / mSize));
        for (i32 dz = -1; dz <= 1; ++dz)
        {
            for (i32 dx = -1; dx <= 1; ++dx)
            {
                const auto it = mCells.find(SquareKey(cx + dx, cz + dz));
                if (it != mCells.end())
                {
                    for (u32 index : it->second)
                    {
                        f(index);
                    }
                }
            }
        }
    }

private:
    u64 Key(double x, double z) const { return SquareKey(i32(std::floor(x / mSize)), i32(std::floor(z / mSize))); }
    double mSize;
    std::unordered_map<u64, std::vector<u32>> mCells;
};

// A plant's transform: turned by its yaw about +y and scaled, its foot at `translation` (SetTransform's layout, with
// PortableMath's sine and cosine: the same bits everywhere).
void PlantTransform(const PlantInstance& plant, float3 translation, float out[3][4])
{
    double sine = 0.0;
    double cosine = 0.0;
    detail::PortableSinCos(double(plant.yaw), sine, cosine);
    const float c = float(cosine) * plant.scale;
    const float s = float(sine) * plant.scale;
    const float rows[3][4] = {
        {c, 0.0f, s, translation.x},
        {0.0f, plant.scale, 0.0f, translation.y},
        {-s, 0.0f, c, translation.z},
    };
    std::copy(&rows[0][0], &rows[0][0] + 12, &out[0][0]);
}

// A 64-bit hash of `bytes` mixed into `h`, eight bytes at a time.
u64 HashSpan(u64 h, const void* data, size_t bytes)
{
    const u8* p = static_cast<const u8*>(data);
    for (size_t i = 0; i < bytes; i += 8)
    {
        u64 word = 0;
        std::memcpy(&word, p + i, std::min<size_t>(8, bytes - i));
        h = Mix(h ^ word);
    }
    return Mix(h ^ u64(bytes));
}

Mesh Baked(const Mesh& source, const float transform[3][4], std::string name)
{
    Mesh mesh = source;
    mesh.name = std::move(name);
    for (gpu::Vertex& v : mesh.vertices)
    {
        v.position = TransformPoint(transform, v.position);
        const float3 n(dot(float3(transform[0][0], transform[0][1], transform[0][2]), v.normal),
                       dot(float3(transform[1][0], transform[1][1], transform[1][2]), v.normal),
                       dot(float3(transform[2][0], transform[2][1], transform[2][2]), v.normal));
        v.normal = dot(n, n) > 0.0f ? normalize(n) : v.normal; // the files' transforms are rotations and scales
    }
    return mesh;
}

} // namespace

bool PlaneGround::Sample(double, double, float& height, float3& normal) const
{
    height = mHeight;
    normal = float3(0.0f, 1.0f, 0.0f);
    return true;
}

MeshGround::MeshGround(const SceneDesc& scene, std::function<bool(const Instance&)> use, float cellSize)
    : mCellSize(std::max(cellSize, 0.01f))
{
    for (const Instance& instance : scene.instances)
    {
        if (use && !use(instance))
        {
            continue;
        }
        const Mesh& mesh = scene.meshes[instance.mesh];
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
        {
            for (u32 k = 0; k < 3u; ++k)
            {
                mTriangles.push_back(TransformPoint(instance.transform, mesh.vertices[mesh.indices[t + k]].position));
            }
        }
    }
    if (mTriangles.empty())
    {
        mCellStart.assign(1, 0u);
        return;
    }
    float maxX = -1e30f;
    float maxZ = -1e30f;
    mMinX = mMinZ = 1e30f;
    for (const float3& p : mTriangles)
    {
        mMinX = std::min(mMinX, p.x);
        mMinZ = std::min(mMinZ, p.z);
        maxX = std::max(maxX, p.x);
        maxZ = std::max(maxZ, p.z);
    }
    // At most 4096 x 4096 cells: a larger ground takes larger cells.
    mCellSize = std::max(mCellSize, std::max(maxX - mMinX, maxZ - mMinZ) / 4096.0f);
    mColumns = u32(std::floor((maxX - mMinX) / mCellSize)) + 1u;
    mRows = u32(std::floor((maxZ - mMinZ) / mCellSize)) + 1u;
    const u32 triangles = u32(mTriangles.size() / 3);
    auto footprint = [&](u32 t, u32& c0, u32& c1, u32& r0, u32& r1)
    {
        const float3& a = mTriangles[3 * t];
        const float3& b = mTriangles[3 * t + 1];
        const float3& c = mTriangles[3 * t + 2];
        c0 = u32((std::min({a.x, b.x, c.x}) - mMinX) / mCellSize);
        c1 = std::min(u32((std::max({a.x, b.x, c.x}) - mMinX) / mCellSize), mColumns - 1u);
        r0 = u32((std::min({a.z, b.z, c.z}) - mMinZ) / mCellSize);
        r1 = std::min(u32((std::max({a.z, b.z, c.z}) - mMinZ) / mCellSize), mRows - 1u);
    };
    mCellStart.assign(size_t(mColumns) * mRows + 1u, 0u);
    for (u32 t = 0; t < triangles; ++t)
    {
        u32 c0, c1, r0, r1;
        footprint(t, c0, c1, r0, r1);
        for (u32 r = r0; r <= r1; ++r)
        {
            for (u32 c = c0; c <= c1; ++c)
            {
                ++mCellStart[size_t(r) * mColumns + c + 1u];
            }
        }
    }
    for (size_t i = 1; i < mCellStart.size(); ++i)
    {
        mCellStart[i] += mCellStart[i - 1];
    }
    mCellTriangles.resize(mCellStart.back());
    std::vector<u32> fill(mCellStart.begin(), mCellStart.end() - 1);
    for (u32 t = 0; t < triangles; ++t)
    {
        u32 c0, c1, r0, r1;
        footprint(t, c0, c1, r0, r1);
        for (u32 r = r0; r <= r1; ++r)
        {
            for (u32 c = c0; c <= c1; ++c)
            {
                mCellTriangles[fill[size_t(r) * mColumns + c]++] = t;
            }
        }
    }
}

bool MeshGround::Sample(double worldX, double worldZ, float& height, float3& normal) const
{
    const float x = float(worldX); // the triangles' precision
    const float z = float(worldZ);
    if (mColumns == 0u || x < mMinX || z < mMinZ)
    {
        return false;
    }
    const u32 column = u32((x - mMinX) / mCellSize);
    const u32 row = u32((z - mMinZ) / mCellSize);
    if (column >= mColumns || row >= mRows)
    {
        return false;
    }
    const size_t cell = size_t(row) * mColumns + column;
    bool found = false;
    for (u32 i = mCellStart[cell]; i < mCellStart[cell + 1]; ++i)
    {
        const u32 t = mCellTriangles[i];
        const float3& a = mTriangles[3 * t];
        const float3& b = mTriangles[3 * t + 1];
        const float3& c = mTriangles[3 * t + 2];
        // The vertical line through (x, z) against the triangle's footprint: barycentrics in x and z.
        const float area = (b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z);
        if (std::abs(area) < 1e-12f)
        {
            continue; // seen edge on from above: a wall
        }
        const float u = ((x - a.x) * (c.z - a.z) - (c.x - a.x) * (z - a.z)) / area;
        const float v = ((b.x - a.x) * (z - a.z) - (x - a.x) * (b.z - a.z)) / area;
        constexpr float kEdge = -1e-5f; // points on a shared edge belong to both triangles
        if (u < kEdge || v < kEdge || u + v > 1.0f - kEdge)
        {
            continue;
        }
        const float y = a.y + u * (b.y - a.y) + v * (c.y - a.y);
        if (!found || y > height)
        {
            found = true;
            height = y;
            const float3 n = normalize(cross(b - a, c - a));
            normal = n.y < 0.0f ? -n : n;
        }
    }
    return found;
}

bool TerrainGround::Sample(double x, double z, float& height, float3& normal) const
{
    const float fx = float(x); // the terrain's coordinates: within its few kilometres a float keeps millimetres
    const float fz = float(z);
    if (!mTerrain || !mTerrain->Contains(fx, fz))
    {
        return false;
    }
    height = mTerrain->HeightAt(fx, fz);
    normal = mTerrain->NormalAt(fx, fz);
    return true;
}

std::vector<CellKey> CellsCovering(double x0, double z0, double x1, double z1, double cellSize)
{
    std::vector<CellKey> cells;
    for (i32 z = i32(std::floor(z0 / cellSize)); z <= i32(std::floor(z1 / cellSize)); ++z)
    {
        for (i32 x = i32(std::floor(x0 / cellSize)); x <= i32(std::floor(x1 / cellSize)); ++x)
        {
            cells.push_back({x, z});
        }
    }
    return cells;
}

std::vector<PlantInstance> PlaceCell(CellKey cell, u64 seed, const BiomeRules& rules, const GroundQuery& ground)
{
    AIR_CHECK(rules.cellSize > 0.0, "vegetation: cells must have a size");
    const Rect area{double(cell.x) * rules.cellSize, double(cell.z) * rules.cellSize,
                    double(cell.x + 1) * rules.cellSize, double(cell.z + 1) * rules.cellSize};
    const u32 count = u32(rules.species.size());
    // Species s decides its plants over the cell grown by the clearances of the species after it (they look back at
    // its plants up to there), and needs its candidates a spacing further out (they thin its own).
    std::vector<double> margin(count + 1u, 0.0);
    for (u32 s = count; s-- > 0u;)
    {
        margin[s] = margin[s + 1u] + (s + 1u < count ? std::max(double(rules.species[s + 1u].clearance), 0.0) : 0.0);
    }
    std::vector<std::vector<Candidate>> kept(count);
    for (u32 s = 0; s < count; ++s)
    {
        const SpeciesRule& rule = rules.species[s];
        const Rect decided = area.Grown(margin[s]);
        const double spacing = std::max(double(rule.spacing), 0.0);
        const std::vector<Candidate> candidates = Candidates(seed, s, rules, ground, decided.Grown(spacing));
        PointGrid near(SquareSize(rule));
        for (u32 i = 0; i < u32(candidates.size()); ++i)
        {
            near.Add(candidates[i].x, candidates[i].z, i);
        }
        // The plants of the species before it, near enough to matter.
        const double clearance = std::max(double(rule.clearance), 0.0);
        std::vector<std::pair<double, double>> earlier; // x, z
        PointGrid earlierNear(std::max(clearance, 1.0));
        if (clearance > 0.0)
        {
            for (u32 e = 0; e < s; ++e)
            {
                for (const Candidate& c : kept[e])
                {
                    earlierNear.Add(c.x, c.z, u32(earlier.size()));
                    earlier.emplace_back(c.x, c.z);
                }
            }
        }
        for (const Candidate& c : candidates)
        {
            if (!decided.Contains(c.x, c.z))
            {
                continue;
            }
            bool keep = true;
            near.ForNear(c.x, c.z,
                         [&](u32 j)
                         {
                             const Candidate& other = candidates[j];
                             const double dx = other.x - c.x;
                             const double dz = other.z - c.z;
                             keep = keep && !(other.key != c.key && dx * dx + dz * dz < spacing * spacing &&
                                              Outranks(other, c));
                         });
            if (keep && clearance > 0.0)
            {
                earlierNear.ForNear(c.x, c.z,
                                    [&](u32 j)
                                    {
                                        const double dx = earlier[j].first - c.x;
                                        const double dz = earlier[j].second - c.z;
                                        keep = keep && dx * dx + dz * dz >= clearance * clearance;
                                    });
            }
            if (keep)
            {
                kept[s].push_back(c);
            }
        }
    }
    std::vector<PlantInstance> plants;
    for (u32 s = 0; s < count; ++s)
    {
        const size_t first = plants.size();
        for (const Candidate& c : kept[s])
        {
            if (area.Contains(c.x, c.z))
            {
                plants.push_back({.species = s,
                                  .form = c.form,
                                  .position = {c.x, double(c.height - rules.species[s].sink), c.z},
                                  .yaw = c.yaw,
                                  .scale = c.scale,
                                  .key = c.key});
            }
        }
        std::sort(plants.begin() + std::ptrdiff_t(first), plants.end(),
                  [](const PlantInstance& a, const PlantInstance& b) { return a.key < b.key; });
    }
    return plants;
}

const VegetationLibrary::Species* VegetationLibrary::Find(std::string_view name) const
{
    const auto it = std::ranges::find(species, name, &Species::name);
    return it == species.end() ? nullptr : &*it;
}

bool LoadVegetation(SceneDesc& scene, VegetationLibrary& library, std::string* error)
{
    library = {};
    const std::filesystem::path file = SceneAssetsDirectory() / "vegetation" / "vegetation.glb";
    std::error_code missing;
    if (!std::filesystem::exists(file, missing))
    {
        if (error)
        {
            *error = std::format("{} is not built (python3 tools/air.py fetch-scenes vegetation)", file.string());
        }
        return false;
    }
    SceneDesc models;
    ImportOptions options;
    options.maxTextureSize = 2048; // a leaf atlas: 512 texels across a leaf
    if (!ImportModel(models, file, options, error))
    {
        return false;
    }
    std::vector<std::optional<u32>> materials(models.materials.size());
    auto adopt = [&](u32 m)
    {
        if (!materials[m])
        {
            Material copy = models.materials[m];
            if (copy.textures != kNoTextures)
            {
                scene.textureSets.push_back(models.textureSets[copy.textures]);
                copy.textures = u32(scene.textureSets.size() - 1);
            }
            materials[m] = detail::AddMaterial(scene, std::move(copy));
        }
        return *materials[m];
    };
    // Instances are "<node>.<primitive>": a plant form's node is <Species>_<Form>, its primitives a mesh per material.
    std::map<std::string, std::map<std::string, std::vector<u32>>> forms; // ordered: the same order everywhere
    for (u32 i = 0; i < u32(models.instances.size()); ++i)
    {
        const Instance& in = models.instances[i];
        const std::string node = in.name.substr(0, in.name.find('.'));
        if (node == "Ground_Meadow")
        {
            library.groundMaterial = adopt(in.material);
            const Mesh& quad = models.meshes[in.mesh];
            float lo = 1e30f;
            float hi = -1e30f;
            for (const gpu::Vertex& v : quad.vertices)
            {
                lo = std::min(lo, TransformPoint(in.transform, v.position).x);
                hi = std::max(hi, TransformPoint(in.transform, v.position).x);
            }
            library.groundExtent = hi > lo ? hi - lo : 1.0f;
            continue;
        }
        const size_t split = node.find('_');
        if (split == std::string::npos || split == 0)
        {
            continue;
        }
        forms[node.substr(0, split)][node].push_back(i);
    }
    for (const auto& [speciesName, byForm] : forms)
    {
        VegetationLibrary::Species& species = library.species.emplace_back();
        species.name = speciesName;
        for (const auto& [formName, instances] : byForm)
        {
            VegetationLibrary::Form& form = species.forms.emplace_back();
            form.name = formName;
            form.boundsMin = float3(1e30f);
            form.boundsMax = float3(-1e30f);
            for (u32 i : instances)
            {
                const Instance& in = models.instances[i];
                Mesh mesh = Baked(models.meshes[in.mesh], in.transform, in.name);
                for (const gpu::Vertex& v : mesh.vertices)
                {
                    form.boundsMin = hlsl::min(form.boundsMin, v.position);
                    form.boundsMax = hlsl::max(form.boundsMax, v.position);
                }
                library.triangles += u32(mesh.indices.size() / 3);
                form.parts.push_back({detail::AddMesh(scene, std::move(mesh)), adopt(in.material)});
            }
        }
    }
    if (library.species.empty())
    {
        if (error)
        {
            *error = std::format("{} holds no plants (nodes named <Species>_<Form>): build it again (python3 "
                                 "tools/air.py fetch-scenes vegetation)",
                                 file.string());
        }
        return false;
    }
    return true;
}

u32 AddPlants(SceneDesc& scene, const VegetationLibrary& library, const BiomeRules& rules,
              std::span<const PlantInstance> plants)
{
    u32 added = 0;
    for (const PlantInstance& plant : plants)
    {
        AIR_CHECK(plant.species < rules.species.size(), "vegetation: a plant of species {} of {}", plant.species,
                  rules.species.size());
        const VegetationLibrary::Species* species = library.Find(rules.species[plant.species].name);
        if (!species || species->forms.empty())
        {
            continue;
        }
        const VegetationLibrary::Form& form = species->forms[plant.form % species->forms.size()];
        bool any = false;
        for (u32 p = 0; p < u32(form.parts.size()); ++p)
        {
            if (form.parts[p].mesh == ~0u)
            {
                continue; // clustered only (ClusterVegetation)
            }
            Instance& instance = detail::AddInstance(scene, std::format("{}.{}", form.name, p), form.parts[p].mesh,
                                                     form.parts[p].material);
            PlantTransform(plant, plant.position.ToFloat(), instance.transform);
            any = true;
        }
        added += any ? 1u : 0u;
    }
    return added;
}

std::filesystem::path VegetationClusterCache()
{
    return SceneAssetsDirectory() / "vegetation_clusters" / "vegetation.clusters";
}

bool ClusterVegetation(SceneDesc& scene, VegetationLibrary& library, const std::filesystem::path& cache,
                       std::string* error)
{
    auto fail = [&](std::string problem)
    {
        if (error)
        {
            *error = std::move(problem);
        }
        return false;
    };
    if (scene.clusterGeometry)
    {
        return fail(
            std::format("scene '{}' has clustered meshes already (one clustered geometry per scene)", scene.name));
    }
    std::vector<VegetationLibrary::Form*> forms;
    u32 base = ~0u; // the forms' lowest material: the parts' materials are offsets from it
    for (VegetationLibrary::Species& species : library.species)
    {
        for (VegetationLibrary::Form& form : species.forms)
        {
            forms.push_back(&form);
            for (const VegetationLibrary::Part& part : form.parts)
            {
                AIR_CHECK(part.mesh < scene.meshes.size() && part.material < scene.materials.size(),
                          "vegetation: form '{}' is not the scene's (or clustered already)", form.name);
                base = std::min(base, part.material);
            }
        }
    }
    if (forms.empty() || base == ~0u)
    {
        return fail("the vegetation library has no forms");
    }

    // What the builder reads per part, and the fingerprint of a cache: the builder's version and every part (the
    // materials as offsets: the same cache serves any scene the library is loaded into).
    struct PartArrays
    {
        std::vector<float3> positions;
        std::vector<float3> normals;
        std::vector<hlsl::float2> uvs;
        bool leafCards = false;
    };
    std::vector<std::vector<PartArrays>> arrays(forms.size());
    u64 fingerprint = HashSpan(0x7e9e7a710c1u, &kClusterBuilderVersion, sizeof(kClusterBuilderVersion));
    const float weights[2] = {kLeafCardErrorWeight, kBarkErrorWeight};
    fingerprint = HashSpan(fingerprint, weights, sizeof(weights));
    for (size_t f = 0; f < forms.size(); ++f)
    {
        for (const VegetationLibrary::Part& part : forms[f]->parts)
        {
            const Mesh& mesh = scene.meshes[part.mesh];
            const Material& material = scene.materials[part.material];
            const bool textured = material.textures != kNoTextures;
            PartArrays& a = arrays[f].emplace_back();
            a.leafCards = mesh.leafCards && material.IsCutout();
            a.positions.reserve(mesh.vertices.size());
            a.normals.reserve(mesh.vertices.size());
            for (const gpu::Vertex& v : mesh.vertices)
            {
                a.positions.push_back(v.position);
                a.normals.push_back(v.normal);
                if (textured)
                {
                    a.uvs.emplace_back(std::isfinite(v.u) ? v.u : 0.0f, std::isfinite(v.v) ? v.v : 0.0f);
                }
            }
            const u32 header[4] = {u32(mesh.vertices.size()), part.material - base, textured ? 1u : 0u,
                                   a.leafCards ? 1u : 0u};
            fingerprint = HashSpan(fingerprint, header, sizeof(header));
            fingerprint = HashSpan(fingerprint, mesh.vertices.data(), mesh.vertices.size() * sizeof(gpu::Vertex));
            fingerprint = HashSpan(fingerprint, mesh.indices.data(), mesh.indices.size() * sizeof(u32));
            if (const u32 version = a.leafCards ? LeafLevelsVersion(a.positions, mesh.indices) : 0)
            {
                fingerprint = HashSpan(fingerprint, &version, sizeof(version));
            }
        }
    }

    std::shared_ptr<ClusterGeometry> geometry;
    std::string problem;
    if (!cache.empty())
    {
        geometry = LoadClusterCache(cache, fingerprint, &problem); // missing or stale: built below
    }
    if (!geometry)
    {
        const auto start = std::chrono::steady_clock::now();
        struct Built
        {
            ClusteredMesh mesh;
            std::vector<u8> geometry;
        };
        std::vector<Built> built(forms.size());
        detail::ParallelFor(int(forms.size()),
                            [&](int f)
                            {
                                std::vector<ClusterMeshPart> parts;
                                for (size_t p = 0; p < forms[size_t(f)]->parts.size(); ++p)
                                {
                                    const VegetationLibrary::Part& part = forms[size_t(f)]->parts[p];
                                    const PartArrays& a = arrays[size_t(f)][p];
                                    parts.push_back(
                                        {.positions = a.positions,
                                         .normals = a.normals,
                                         .uvs = a.uvs,
                                         .indices = scene.meshes[part.mesh].indices,
                                         .material = part.material - base,
                                         .leafCards = a.leafCards,
                                         .errorWeight = a.leafCards ? kLeafCardErrorWeight : kBarkErrorWeight});
                                }
                                Built& b = built[size_t(f)];
                                b.mesh = BuildClusteredMesh(forms[size_t(f)]->name, parts, b.geometry);
                                if (!cache.empty())
                                {
                                    StoreClusterGroups(b.mesh, b.geometry);
                                }
                            });
        u64 groups = 0;
        u64 triangles = 0;
        for (const Built& b : built)
        {
            groups += b.mesh.groups.size();
            triangles += b.mesh.originalTriangles;
        }
        AIR_LOG(Info, "Vegetation", "{} forms ({} triangles) clustered in {:.2f} s: {} groups", forms.size(), triangles,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), groups);
        if (!cache.empty())
        {
            std::error_code ignored;
            std::filesystem::create_directories(cache.parent_path(), ignored);
            ClusterCacheWriter writer;
            bool written = writer.Open(cache, u32(built.size()), &problem);
            for (u32 i = 0; written && i < built.size(); ++i)
            {
                written = writer.Add(i, std::move(built[i].mesh), built[i].geometry);
                std::vector<u8>().swap(built[i].geometry);
            }
            if (!written || !writer.Finish(fingerprint, &problem))
            {
                return fail(std::format("{}: cannot write it ({})", cache.string(), problem));
            }
            geometry = LoadClusterCache(cache, fingerprint, &problem);
            if (!geometry)
            {
                return fail(problem);
            }
        }
        else
        {
            geometry = std::make_shared<ClusterGeometry>();
            std::vector<u8> bytes;
            for (Built& b : built)
            {
                for (ClusterGroup& g : b.mesh.groups)
                {
                    g.geometryOffset += bytes.size();
                }
                bytes.insert(bytes.end(), b.geometry.begin(), b.geometry.end());
                geometry->meshes.push_back(std::move(b.mesh));
            }
            geometry->SetGeometry(std::move(bytes));
        }
    }
    if (geometry->meshes.size() != forms.size())
    {
        return fail(std::format("{}: {} meshes, the library has {} forms", cache.string(), geometry->meshes.size(),
                                forms.size()));
    }
    scene.clusterGeometry = std::move(geometry);
    library.clusterMaterialBase = base;
    for (size_t f = 0; f < forms.size(); ++f)
    {
        forms[f]->clusterMesh = u32(f);
        // Their leaves' cut out clusters take opacity micromaps (every plant draws its form with the one base).
        scene.clusterMicromaps.push_back({.mesh = u32(f), .materialBase = base});
    }
    // The forms' meshes no instance uses leave the scene (their parts' mesh becomes ~0u): the clusters replace them.
    std::vector<u32> remap(scene.meshes.size(), ~0u);
    for (const Instance& in : scene.instances)
    {
        remap[in.mesh] = 0u;
    }
    std::vector<Mesh> kept;
    for (u32 m = 0; m < scene.meshes.size(); ++m)
    {
        if (remap[m] == 0u)
        {
            remap[m] = u32(kept.size());
            kept.push_back(std::move(scene.meshes[m]));
        }
    }
    scene.meshes = std::move(kept);
    for (Instance& in : scene.instances)
    {
        in.mesh = remap[in.mesh];
    }
    for (VegetationLibrary::Form* form : forms)
    {
        for (VegetationLibrary::Part& part : form->parts)
        {
            part.mesh = remap[part.mesh];
        }
    }
    return true;
}

std::optional<ClusterInstance> ClusteredPlant(const VegetationLibrary& library, const BiomeRules& rules,
                                              const PlantInstance& plant, const WorldPosition& origin)
{
    if (plant.species >= rules.species.size())
    {
        return std::nullopt;
    }
    const VegetationLibrary::Species* species = library.Find(rules.species[plant.species].name);
    if (!species || species->forms.empty())
    {
        return std::nullopt;
    }
    const VegetationLibrary::Form& form = species->forms[plant.form % species->forms.size()];
    if (form.clusterMesh == ~0u)
    {
        return std::nullopt;
    }
    ClusterInstance instance;
    instance.name = form.name;
    instance.mesh = form.clusterMesh;
    instance.materialBase = library.clusterMaterialBase;
    PlantTransform(plant, (plant.position - origin).ToFloat(), instance.transform);
    return instance;
}

u32 AddClusteredPlants(SceneDesc& scene, const VegetationLibrary& library, const BiomeRules& rules,
                       std::span<const PlantInstance> plants)
{
    u32 added = 0;
    for (const PlantInstance& plant : plants)
    {
        if (std::optional<ClusterInstance> instance = ClusteredPlant(library, rules, plant))
        {
            scene.clusterInstances.push_back(std::move(*instance));
            ++added;
        }
    }
    return added;
}

VegetationCellSource::VegetationCellSource(std::shared_ptr<const VegetationLibrary> library, const BiomeRules& rules,
                                           u64 seed, std::shared_ptr<const GroundQuery> ground,
                                           std::vector<std::vector<u32>> levelSpecies, double cellSize)
    : mLibrary(std::move(library)), mSeed(seed), mGround(std::move(ground)), mLevelSpecies(std::move(levelSpecies)),
      mCellSize(cellSize)
{
    AIR_CHECK(mLibrary && mGround && cellSize > 0.0, "vegetation: a cell source needs a library, ground and cells");
    for (u32 level = 0; level < mLevelSpecies.size(); ++level)
    {
        // Its species and the ones before them (their clearances), in cells of the level's size.
        u32 count = 0;
        for (const u32 s : mLevelSpecies[level])
        {
            AIR_CHECK(s < rules.species.size(), "vegetation: level {} names species {} of {}", level, s,
                      rules.species.size());
            count = std::max(count, s + 1u);
        }
        BiomeRules r = rules;
        r.species.resize(count);
        r.cellSize = std::ldexp(cellSize, int(level));
        mRules.push_back(std::move(r));
    }
}

std::vector<PlantInstance> VegetationCellSource::Plants(const WorldCell& cell) const
{
    if (cell.level >= mRules.size() || mLevelSpecies[cell.level].empty())
    {
        return {};
    }
    std::vector<PlantInstance> plants = PlaceCell({cell.x, cell.z}, mSeed, mRules[cell.level], *mGround);
    const std::vector<u32>& wanted = mLevelSpecies[cell.level];
    std::erase_if(plants, [&](const PlantInstance& p) { return std::ranges::find(wanted, p.species) == wanted.end(); });
    return plants;
}

void VegetationCellSource::MakeCell(const WorldCell& cell, std::vector<ClusterInstance>& instances) const
{
    const double size = std::ldexp(mCellSize, int(cell.level));
    const WorldPosition corner{double(cell.x) * size, 0.0, double(cell.z) * size}; // WorldDesc::CellOrigin
    for (const PlantInstance& plant : Plants(cell))
    {
        if (std::optional<ClusterInstance> instance = ClusteredPlant(*mLibrary, mRules[cell.level], plant, corner))
        {
            instances.push_back(std::move(*instance));
        }
    }
}

} // namespace air::renderer
