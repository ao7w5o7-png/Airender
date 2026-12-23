// The HLODs of a world's cells (World.h, AddWorldHlods; docs/architecture.md §8.29): each cell's instances cut at its
// level's error, merged by material into one mesh, clustered again, and cached in a file of their own.

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/World.h"
#include "air/renderer/detail/ParallelFor.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <map>
#include <type_traits>
#include <unordered_map>

namespace air::renderer
{

namespace
{

// The cache file: a header, every HLOD's entry and mesh, its geometry, then the key again (a file cut short is stale).
// Raised whenever what the file holds, or how an HLOD is made, changes.
constexpr u32 kHlodFormatVersion = 1;
constexpr char kHlodMagic[8] = {'A', 'I', 'R', 'H', 'L', 'O', 'D', 0};

u64 Mix(u64 h, u64 v)
{
    u64 x = h ^ (v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2));
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

u64 MixFloat(u64 h, float f)
{
    u32 bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return Mix(h, bits);
}

u64 MixBounds(u64 h, const ClusterLodBounds& b)
{
    return MixFloat(MixFloat(MixFloat(MixFloat(MixFloat(h, b.center.x), b.center.y), b.center.z), b.radius), b.error);
}

float3 Transform(const float (&t)[3][4], float3 p)
{
    return float3(t[0][0] * p.x + t[0][1] * p.y + t[0][2] * p.z + t[0][3],
                  t[1][0] * p.x + t[1][1] * p.y + t[1][2] * p.z + t[1][3],
                  t[2][0] * p.x + t[2][1] * p.y + t[2][2] * p.z + t[2][3]);
}

// The largest of its axes' scales (ClusterInstanceData::scale).
float InstanceScale(const ClusterInstance& in)
{
    float scale = 0.0f;
    for (u32 c = 0; c < 3; ++c)
    {
        const float x = in.transform[0][c];
        const float y = in.transform[1][c];
        const float z = in.transform[2][c];
        scale = std::max(scale, std::sqrt(x * x + y * y + z * z));
    }
    return scale;
}

float Determinant(const float (&t)[3][4])
{
    return t[0][0] * (t[1][1] * t[2][2] - t[1][2] * t[2][1]) - t[0][1] * (t[1][0] * t[2][2] - t[1][2] * t[2][0]) +
           t[0][2] * (t[1][0] * t[2][1] - t[1][1] * t[2][0]);
}

struct PositionKey
{
    u32 x = 0;
    u32 y = 0;
    u32 z = 0;
    bool operator==(const PositionKey&) const = default;
};

struct PositionHash
{
    size_t operator()(const PositionKey& k) const { return size_t(Mix(Mix(k.x, k.y), k.z)); }
};

// One material's triangles of a cell's HLOD, their vertices welded where positions agree exactly (the clusters of a cut
// repeat the vertices on their borders), so that the clustering simplifies across them.
struct MergedPart
{
    std::vector<float3> positions;
    std::vector<u32> indices;
    std::unordered_map<PositionKey, u32, PositionHash> vertices;

    u32 Vertex(float3 p)
    {
        PositionKey key;
        std::memcpy(&key.x, &p.x, 4);
        std::memcpy(&key.y, &p.y, 4);
        std::memcpy(&key.z, &p.z, 4);
        const auto [it, inserted] = vertices.try_emplace(key, u32(positions.size()));
        if (inserted)
        {
            positions.push_back(p);
        }
        return it->second;
    }
};

// A cell's HLOD while it is built.
struct HlodBuild
{
    WorldHlod entry;
    std::vector<ClusterInstance> instances;
    ClusteredMesh mesh;
    std::vector<u8> geometry;
};

// A mesh's cut at the object-space `error` (ClusterSharedLevel's rule: the clusters whose own error is at most that
// while their group's simplified error exceeds it), placed by `transform` and merged into `parts` by material.
// `geometry`: the groups' (GroupGeometry: decompressed where a cache holds them so).
void AppendCut(const ClusteredMesh& mesh, const ClusterGeometry& geometry, const float (&transform)[3][4],
               u32 materialBase, float error, std::map<u32, MergedPart>& parts)
{
    const bool mirrored = Determinant(transform) < 0.0f; // keeps the faces' winding
    std::vector<u32> local;
    std::vector<u8> scratch;
    for (const ClusterGroup& group : mesh.groups)
    {
        if (!(error < group.simplified.error))
        {
            continue; // its simplified version is fine enough
        }
        const std::span<const u8> bytes = geometry.GroupGeometry(group, scratch);
        for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            const float own = r.refined == gpu::kInvalidIndex ? 0.0f : mesh.groups[r.refined].simplified.error;
            if (own > error)
            {
                continue; // too coarse: the group it was simplified from is in the cut
            }
            const u32 material = materialBase + (r.part < mesh.partMaterials.size() ? mesh.partMaterials[r.part] : 0);
            MergedPart& part = parts[material];
            local.resize(r.vertexCount);
            for (u32 v = 0; v < r.vertexCount; ++v)
            {
                gpu::ClusterVertex vertex;
                std::memcpy(&vertex, bytes.data() + r.vertexOffset + size_t(v) * sizeof(vertex), sizeof(vertex));
                local[v] = part.Vertex(Transform(transform, vertex.position));
            }
            for (u32 t = 0; t < r.triangleCount; ++t)
            {
                const u8* corner = bytes.data() + r.indexOffset + size_t(t) * 3;
                const u32 a = local[corner[0]];
                const u32 b = local[mirrored ? corner[2] : corner[1]];
                const u32 d = local[mirrored ? corner[1] : corner[2]];
                if (a != b && b != d && d != a)
                {
                    part.indices.insert(part.indices.end(), {a, b, d});
                }
            }
        }
    }
}

// Every error of the DAG raised by `error` (the coarsest groups' stay terminal): each of its cuts then bounds its
// distance from the instances it was made from, the cut's from the merged triangles plus theirs from the instances.
void RaiseErrors(ClusteredMesh& mesh, float error)
{
    for (ClusterGroup& group : mesh.groups)
    {
        if (!group.IsCoarsest())
        {
            group.simplified.error += error;
        }
    }
    for (ClusterNode& node : mesh.nodes)
    {
        if (node.bounds.error < kTerminalError)
        {
            node.bounds.error += error;
        }
    }
    if (mesh.fine.error > 0.0f)
    {
        mesh.fine.error += error;
    }
}

void BuildHlod(const WorldDesc& world, const ClusterGeometry& geometry, HlodBuild& b)
{
    // The instances' cuts at the error (their meshes' DAGs were measured), merged by material and clustered: a DAG
    // whose levels simplify across them, where an instance alone stops at its coarsest groups. (Cutting them finer and
    // taking the merged DAG's cut for the rest of the error kept more triangles: an instance's own simplification does
    // better.) Its errors raised by the cuts': each cut of the HLOD then bounds its distance from the instances.
    std::map<u32, MergedPart> parts; // by material: the mesh's parts in a fixed order
    float3 lo(FLT_MAX, FLT_MAX, FLT_MAX);
    float3 hi(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (const ClusterInstance& in : b.instances)
    {
        const ClusteredMesh& mesh = geometry.meshes[in.mesh];
        AppendCut(mesh, geometry, in.transform, world.materialBase[in.mesh],
                  b.entry.error / std::max(InstanceScale(in), 1e-12f), parts);
        if (mesh.fine.error > 0.0f) // (a mesh of one level is the same in the HLOD at every distance)
        {
            const float3 c = Transform(in.transform, mesh.fine.center);
            const float r = mesh.fine.radius * InstanceScale(in);
            lo = hlsl::min(lo, c - float3(r, r, r));
            hi = hlsl::max(hi, c + float3(r, r, r));
        }
    }
    const WorldCell& cell = b.entry.cell;
    std::vector<ClusterMeshPart> clusterParts;
    for (const auto& [material, part] : parts)
    {
        if (!part.indices.empty())
        {
            clusterParts.push_back({.positions = part.positions, .indices = part.indices, .material = material});
        }
    }
    b.mesh = BuildClusteredMesh(std::format("Hlod{}_{}_{}", cell.level, cell.x, cell.z), clusterParts, b.geometry);
    RaiseErrors(b.mesh, b.entry.error);
    b.entry.boundsMin = lo;
    b.entry.boundsMax = hi;
}

// What the HLODs are made from: the cells' instances, the meshes they use and the errors.
u64 HlodKey(const WorldDesc& world, const ClusterGeometry& geometry, const std::vector<HlodBuild>& builds)
{
    u64 h =
        Mix(Mix(Mix(0xCBF29CE484222325ull, kHlodFormatVersion), kClusterBuilderVersion), sizeof(gpu::ClusterVertex));
    h = Mix(Mix(Mix(h, sizeof(ClusterGroup)), sizeof(ClusterRecord)), sizeof(ClusterNode));
    std::vector<bool> used(geometry.meshes.size(), false);
    for (const HlodBuild& b : builds)
    {
        h = Mix(Mix(Mix(h, b.entry.cell.level), u32(b.entry.cell.x)), u32(b.entry.cell.z));
        h = MixFloat(h, b.entry.error);
        for (const ClusterInstance& in : b.instances)
        {
            h = Mix(Mix(h, in.mesh), world.materialBase[in.mesh]);
            for (const auto& row : in.transform)
            {
                for (const float v : row)
                {
                    h = MixFloat(h, v);
                }
            }
            used[in.mesh] = true;
        }
    }
    for (size_t m = 0; m < geometry.meshes.size(); ++m)
    {
        if (!used[m])
        {
            continue;
        }
        const ClusteredMesh& mesh = geometry.meshes[m];
        h = MixBounds(Mix(Mix(h, m), mesh.originalTriangles), mesh.fine);
        for (const u32 material : mesh.partMaterials)
        {
            h = Mix(h, material);
        }
        for (const ClusterGroup& g : mesh.groups)
        {
            h = Mix(Mix(Mix(MixBounds(h, g.simplified), g.clusterCount), g.triangleCount), g.geometryBytes);
        }
    }
    return h;
}

// --- The cache file ---

class Writer
{
public:
    explicit Writer(std::FILE* file) : mFile(file) {}
    template <typename T> void Pod(const T& v)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        Bytes(&v, sizeof(T));
    }
    template <typename T> void Array(const std::vector<T>& v)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        Pod(u64(v.size()));
        Bytes(v.data(), v.size() * sizeof(T));
    }
    void Bytes(const void* data, size_t size) { mOk = mOk && (size == 0 || std::fwrite(data, 1, size, mFile) == size); }
    bool Ok() const { return mOk; }

private:
    std::FILE* mFile;
    bool mOk = true;
};

class Reader
{
public:
    explicit Reader(std::span<const u8> bytes) : mBytes(bytes) {}
    template <typename T> T Pod()
    {
        static_assert(std::is_trivially_copyable_v<T>);
        T v{};
        Bytes(&v, sizeof(T));
        return v;
    }
    template <typename T> void Array(std::vector<T>& v)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        const u64 count = Pod<u64>();
        if (!mOk || count > (mBytes.size() - mAt) / sizeof(T))
        {
            mOk = false;
            return;
        }
        v.resize(size_t(count));
        Bytes(v.data(), v.size() * sizeof(T));
    }
    void Bytes(void* data, size_t size)
    {
        if (!mOk || size > mBytes.size() - mAt)
        {
            mOk = false;
            return;
        }
        if (size > 0)
        {
            std::memcpy(data, mBytes.data() + mAt, size);
        }
        mAt += size;
    }
    bool Ok() const { return mOk; }

private:
    std::span<const u8> mBytes;
    size_t mAt = 0;
    bool mOk = true;
};

struct HlodHeader
{
    char magic[8] = {};
    u32 version = 0;
    u32 vertexBytes = 0; // sizeof(gpu::ClusterVertex): the geometry's layout
    u64 key = 0;
    u32 meshCount = 0;
    u32 pad = 0;
    u64 geometryBytes = 0;
};

bool WriteHlodFile(const std::filesystem::path& path, u64 key, const std::vector<WorldHlod>& entries,
                   const std::vector<ClusteredMesh>& meshes, const std::vector<u8>& geometry, std::string* error)
{
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    // Written next to it, then renamed over it: a reader never sees half a file.
    const std::filesystem::path temporary = std::filesystem::path(path).concat(".part");
    std::FILE* file = nullptr;
#ifdef _WIN32
    file = _wfopen(temporary.c_str(), L"wb");
#else
    file = std::fopen(temporary.c_str(), "wb");
#endif
    if (!file)
    {
        *error = std::format("cannot write '{}'", temporary.string());
        return false;
    }
    Writer w(file);
    HlodHeader header;
    std::memcpy(header.magic, kHlodMagic, sizeof(kHlodMagic));
    header.version = kHlodFormatVersion;
    header.vertexBytes = u32(sizeof(gpu::ClusterVertex));
    header.key = key;
    header.meshCount = u32(meshes.size());
    header.geometryBytes = geometry.size();
    w.Pod(header);
    for (size_t i = 0; i < meshes.size(); ++i)
    {
        const ClusteredMesh& m = meshes[i];
        w.Pod(entries[i]);
        w.Pod(u64(m.name.size()));
        w.Bytes(m.name.data(), m.name.size());
        w.Array(m.partMaterials);
        w.Array(m.groups);
        w.Array(m.clusters);
        w.Array(m.parents);
        w.Array(m.nodes);
        w.Array(m.roots);
        w.Pod(m.fine);
        w.Pod(m.originalTriangles);
        w.Pod(m.boundsMin);
        w.Pod(m.boundsMax);
    }
    w.Bytes(geometry.data(), geometry.size());
    w.Pod(key);
    const bool written = w.Ok();
    const bool closed = std::fclose(file) == 0;
    if (!written || !closed)
    {
        std::filesystem::remove(temporary, ec);
        *error = std::format("cannot write '{}'", temporary.string());
        return false;
    }
    std::filesystem::rename(temporary, path, ec);
    if (ec)
    {
        std::filesystem::remove(temporary, ec);
        *error = std::format("cannot write '{}'", path.string());
        return false;
    }
    return true;
}

// False when the file is missing, unreadable or made from something else (its key differs).
bool ReadHlodFile(const std::filesystem::path& path, u64 key, std::vector<WorldHlod>& entries,
                  std::vector<ClusteredMesh>& meshes, std::vector<u8>& geometry)
{
    std::error_code ec;
    const u64 size = std::filesystem::file_size(path, ec);
    if (ec || size < sizeof(HlodHeader))
    {
        return false;
    }
    std::vector<u8> bytes(size_t(size), 0);
    std::FILE* file = nullptr;
#ifdef _WIN32
    file = _wfopen(path.c_str(), L"rb");
#else
    file = std::fopen(path.c_str(), "rb");
#endif
    if (!file)
    {
        return false;
    }
    const bool read = std::fread(bytes.data(), 1, bytes.size(), file) == bytes.size();
    std::fclose(file);
    if (!read)
    {
        return false;
    }
    Reader r(bytes);
    const HlodHeader header = r.Pod<HlodHeader>();
    if (std::memcmp(header.magic, kHlodMagic, sizeof(kHlodMagic)) != 0 || header.version != kHlodFormatVersion ||
        header.vertexBytes != sizeof(gpu::ClusterVertex) || header.key != key)
    {
        return false;
    }
    entries.resize(header.meshCount);
    meshes.resize(header.meshCount);
    for (u32 i = 0; i < header.meshCount && r.Ok(); ++i)
    {
        ClusteredMesh& m = meshes[i];
        entries[i] = r.Pod<WorldHlod>();
        const u64 nameSize = r.Pod<u64>();
        if (!r.Ok() || nameSize > 4096)
        {
            return false;
        }
        m.name.resize(size_t(nameSize));
        r.Bytes(m.name.data(), m.name.size());
        r.Array(m.partMaterials);
        r.Array(m.groups);
        r.Array(m.clusters);
        r.Array(m.parents);
        r.Array(m.nodes);
        r.Array(m.roots);
        m.fine = r.Pod<ClusterLodBounds>();
        m.originalTriangles = r.Pod<u64>();
        m.boundsMin = r.Pod<float3>();
        m.boundsMax = r.Pod<float3>();
    }
    if (!r.Ok() || header.geometryBytes > bytes.size())
    {
        return false;
    }
    geometry.resize(size_t(header.geometryBytes));
    r.Bytes(geometry.data(), geometry.size());
    if (r.Pod<u64>() != key || !r.Ok())
    {
        return false;
    }
    for (const ClusteredMesh& m : meshes) // within the geometry read
    {
        for (const ClusterGroup& g : m.groups)
        {
            if (g.geometryOffset + g.geometryBytes > geometry.size())
            {
                return false;
            }
        }
    }
    return true;
}

} // namespace

bool AddWorldHlods(WorldDesc& world, ClusterGeometry& geometry, const std::filesystem::path& cacheFile,
                   std::string* error)
{
    const auto start = std::chrono::steady_clock::now();
    AIR_CHECK(world.source, "world '{}' has no cell source", world.name);
    AIR_CHECK(world.materialBase.size() == geometry.meshes.size(), "world '{}': {} material bases for {} meshes",
              world.name, world.materialBase.size(), geometry.meshes.size());
    // Every cell of the levels with an HLOD error, made in parallel; the empty ones have none.
    std::vector<HlodBuild> builds;
    const double diagonal =
        double((world.maxCellX - world.minCellX) + (world.maxCellZ - world.minCellZ)) * world.cellSize;
    const WorldPosition centre{double(world.minCellX + world.maxCellX) * 0.5 * world.cellSize, 0.0,
                               double(world.minCellZ + world.maxCellZ) * 0.5 * world.cellSize};
    std::vector<WorldCell> cells;
    for (u32 level = 0; level < world.levels.size(); ++level)
    {
        const float hlodError = world.levels[level].hlodError;
        if (!(hlodError > 0.0f))
        {
            continue;
        }
        WorldCellsNear(world, level, centre, diagonal, cells);
        std::sort(cells.begin(), cells.end(),
                  [](const WorldCell& a, const WorldCell& b) { return a.z != b.z ? a.z < b.z : a.x < b.x; });
        for (const WorldCell& cell : cells)
        {
            HlodBuild& b = builds.emplace_back();
            b.entry.cell = cell;
            b.entry.error = hlodError;
        }
    }
    const WorldCellSource* source = world.source.get();
    detail::ParallelFor(int(builds.size()),
                        [&](int i) { source->MakeCell(builds[size_t(i)].entry.cell, builds[size_t(i)].instances); });
    std::erase_if(builds, [](const HlodBuild& b) { return b.instances.empty(); });
    const u64 key = HlodKey(world, geometry, builds);

    std::vector<WorldHlod> entries;
    std::vector<ClusteredMesh> meshes;
    std::vector<u8> bytes;
    WorldHlodSummary& summary = world.hlodSummary;
    summary = {};
    bool ok = true;
    if (cacheFile.empty() || !ReadHlodFile(cacheFile, key, entries, meshes, bytes))
    {
        entries.clear();
        meshes.clear();
        bytes.clear();
        detail::ParallelFor(int(builds.size()), [&](int i) { BuildHlod(world, geometry, builds[size_t(i)]); });
        for (HlodBuild& b : builds)
        {
            if (b.mesh.groups.empty())
            {
                continue;
            }
            for (ClusterGroup& g : b.mesh.groups)
            {
                g.geometryOffset += bytes.size();
            }
            bytes.insert(bytes.end(), b.geometry.begin(), b.geometry.end());
            entries.push_back(b.entry);
            meshes.push_back(std::move(b.mesh));
        }
        summary.built = true;
        std::string problem;
        if (!cacheFile.empty() && !WriteHlodFile(cacheFile, key, entries, meshes, bytes, &problem))
        {
            ok = false;
            AIR_LOG(Warning, "World", "world '{}': HLODs not cached: {}", world.name, problem);
            if (error)
            {
                *error = problem;
            }
        }
    }
    for (const HlodBuild& b : builds)
    {
        summary.instances += b.instances.size();
    }

    // Appended to the scene's meshes and geometry.
    const std::span<const u8> existing = geometry.GeometrySource();
    const u64 base = existing.size();
    std::vector<u8> all;
    all.reserve(existing.size() + bytes.size());
    all.assign(existing.begin(), existing.end());
    all.insert(all.end(), bytes.begin(), bytes.end());
    for (size_t i = 0; i < meshes.size(); ++i)
    {
        ClusteredMesh& m = meshes[i];
        for (ClusterGroup& g : m.groups)
        {
            g.geometryOffset += base;
            summary.triangles += g.triangleCount;
        }
        summary.baseTriangles += m.originalTriangles;
        entries[i].mesh = u32(geometry.meshes.size());
        geometry.meshes.push_back(std::move(m));
        world.materialBase.push_back(0); // its parts name the materials themselves
        world.hlods.push_back(entries[i]);
    }
    geometry.SetGeometry(std::move(all));
    summary.meshes = u32(meshes.size());
    summary.geometryBytes = bytes.size();
    summary.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    AIR_LOG(Info, "World", "world '{}': {} HLODs {} ({} instances, {} + {} triangles, {:.1f} MB) in {:.1f} s",
            world.name, summary.meshes, summary.built ? "built" : "read", summary.instances, summary.baseTriangles,
            summary.triangles - std::min(summary.triangles, summary.baseTriangles),
            double(summary.geometryBytes) / 1048576.0, summary.seconds);
    return ok;
}

} // namespace air::renderer
