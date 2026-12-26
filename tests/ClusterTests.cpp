// Clustered meshes (ClusterGeometry.h, ClusterScene): the builder's DAG and trees are consistent, every
// level of detail of a closed mesh is closed (no cracks between groups at different levels, nothing drawn
// twice), the cache file reads back what was written, the instances' BLAS blocks follow their cluster counts
// (ClusterBlasPool), and a scene of clustered instances streams its coarsest groups, builds its BLAS and TLAS
// on the Null backend without validation errors, also through the Null backend's FileReader, and takes the camera's
// motion into its requests.

#include "TestHelpers.h"

#include "air/core/Memory.h"
#include "air/core/RangeAllocator.h"
#include "air/renderer/ClusterBlasPool.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/TlasPartitions.h"
#include "air/rhi/RHIFileReads.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>

using namespace air;
using namespace airtest;
using renderer::ClusteredMesh;
using renderer::ClusterGroup;
using renderer::ClusterRecord;

namespace
{

using float3 = hlsl::float3;

struct TestMesh
{
    std::vector<float3> positions;
    std::vector<u32> indices;
};

// A bumpy height field of n x n quads over [-1, 1]^2.
TestMesh MakeGrid(u32 n, float phase = 0.0f)
{
    TestMesh mesh;
    for (u32 z = 0; z <= n; ++z)
    {
        for (u32 x = 0; x <= n; ++x)
        {
            const float u = float(x) / float(n) * 2.0f - 1.0f;
            const float v = float(z) / float(n) * 2.0f - 1.0f;
            const float h = 0.08f * std::sin(u * 7.0f + phase) * std::cos(v * 5.0f) + 0.03f * std::sin(u * 23.0f);
            mesh.positions.push_back(float3(u, h, v));
        }
    }
    for (u32 z = 0; z < n; ++z)
    {
        for (u32 x = 0; x < n; ++x)
        {
            const u32 a = z * (n + 1) + x;
            const u32 b = a + 1;
            const u32 c = a + n + 1;
            const u32 d = c + 1;
            mesh.indices.insert(mesh.indices.end(), {a, c, b, b, c, d});
        }
    }
    return mesh;
}

// A plane of n x n quads over [-1, 1]^2 with ripples of the given height and waves per unit, which its coarse
// levels of detail flatten.
TestMesh MakeRipples(u32 n, float height, float waves)
{
    TestMesh mesh = MakeGrid(n);
    for (float3& p : mesh.positions)
    {
        p.y = height * std::sin(p.x * waves * 6.2831853f) * std::sin(p.z * waves * 6.2831853f);
    }
    return mesh;
}

// A closed, bumpy sphere: an icosahedron subdivided `levels` times (20 * 4^levels triangles).
TestMesh MakeSphere(u32 levels)
{
    const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;
    TestMesh mesh;
    mesh.positions = {{-1, t, 0},  {1, t, 0},  {-1, -t, 0}, {1, -t, 0}, {0, -1, t},  {0, 1, t},
                      {0, -1, -t}, {0, 1, -t}, {t, 0, -1},  {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1}};
    mesh.indices = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4,  11, 10, 2,  10, 7, 6, 7, 1, 8,
                    3, 9,  4, 3, 4, 2, 3, 2, 6, 3, 6, 8,  3, 8,  9,  4, 9, 5, 2, 4,  11, 6,  2,  10, 8,  6, 7, 9, 8, 1};
    for (u32 level = 0; level < levels; ++level)
    {
        std::map<std::pair<u32, u32>, u32> midpoints;
        auto midpoint = [&](u32 a, u32 b)
        {
            const auto [it, inserted] =
                midpoints.try_emplace({std::min(a, b), std::max(a, b)}, u32(mesh.positions.size()));
            if (inserted)
            {
                const float3 m = (mesh.positions[a] + mesh.positions[b]) * 0.5f;
                mesh.positions.push_back(m);
            }
            return it->second;
        };
        std::vector<u32> next;
        for (size_t i = 0; i < mesh.indices.size(); i += 3)
        {
            const u32 a = mesh.indices[i];
            const u32 b = mesh.indices[i + 1];
            const u32 c = mesh.indices[i + 2];
            const u32 ab = midpoint(a, b);
            const u32 bc = midpoint(b, c);
            const u32 ca = midpoint(c, a);
            next.insert(next.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        mesh.indices = std::move(next);
    }
    for (float3& p : mesh.positions)
    {
        const float3 n = hlsl::normalize(p);
        p = n * (1.0f + 0.06f * std::sin(n.x * 9.0f) * std::sin(n.y * 7.0f + 1.0f) * std::sin(n.z * 8.0f + 2.0f));
    }
    return mesh;
}

// A bumpy ground with small leaves lying on it and thin posts standing on it: disconnected pieces and thin
// features, whose simplification a simplifier's own error estimate underrates (shards spanning the gaps
// between leaves, posts collapsing along their length).
TestMesh MakeLitteredGround(u32 n, u32 leaves, u32 posts)
{
    TestMesh mesh = MakeGrid(n);
    u32 seed = 12345;
    auto random = [&]
    {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / float(1u << 24);
    };
    for (u32 i = 0; i < leaves; ++i)
    {
        // One after the other: which argument of a call is worked out first is the compiler's choice, and so was the
        // mesh.
        const float z = random() * 1.8f - 0.9f;
        const float x = random() * 1.8f - 0.9f;
        const float3 c(x, 0.13f, z); // above the bumps
        const float angle = random() * 6.2832f;
        const float3 u(std::cos(angle) * 0.02f, 0.0f, std::sin(angle) * 0.02f);
        const float3 v(-u.z * 0.5f, 0.004f, u.x * 0.5f);
        const u32 b = u32(mesh.positions.size());
        mesh.positions.insert(mesh.positions.end(), {c - u - v, c + u - v, c + u + v, c - u + v});
        mesh.indices.insert(mesh.indices.end(), {b, b + 2, b + 1, b, b + 3, b + 2});
    }
    for (u32 i = 0; i < posts; ++i)
    {
        const float z = random() * 1.6f - 0.8f;
        const float x = random() * 1.6f - 0.8f;
        const float3 c(x, 0.0f, z);
        const float w = 0.006f;
        const u32 b = u32(mesh.positions.size());
        for (float y : {0.0f, 0.6f})
        {
            mesh.positions.insert(mesh.positions.end(), {c + float3(-w, y, -w), c + float3(w, y, -w),
                                                         c + float3(w, y, w), c + float3(-w, y, w)});
        }
        for (u32 s = 0; s < 4; ++s)
        {
            const u32 a = b + s;
            const u32 d = b + (s + 1) % 4;
            mesh.indices.insert(mesh.indices.end(), {a, d, d + 4, a, d + 4, a + 4});
        }
        mesh.indices.insert(mesh.indices.end(), {b + 4, b + 6, b + 5, b + 4, b + 7, b + 6});
    }
    return mesh;
}

std::shared_ptr<renderer::ClusterGeometry> Build(std::vector<std::vector<TestMesh>>& meshes)
{
    return renderer::BuildClusterGeometry(
        u32(meshes.size()),
        [&](u32 i, std::vector<renderer::ClusterMeshPart>& parts)
        {
            for (u32 p = 0; p < meshes[i].size(); ++p)
            {
                parts.push_back({.positions = meshes[i][p].positions, .indices = meshes[i][p].indices, .material = p});
            }
            return std::format("Mesh{}", i);
        });
}

float3 VertexPosition(std::span<const u8> geometry, const ClusterRecord& r, u32 v)
{
    gpu::ClusterVertex vertex;
    std::memcpy(&vertex, geometry.data() + r.vertexOffset + v * sizeof(vertex), sizeof(vertex));
    return vertex.position;
}

// A vertex by its exact bits: the builder copies positions and never moves them, so the clusters of
// neighbouring groups meet at the same ones.
using PositionKey = std::array<u32, 3>;
PositionKey KeyOf(float3 p)
{
    return {std::bit_cast<u32>(p.x), std::bit_cast<u32>(p.y), std::bit_cast<u32>(p.z)};
}

// A cube of 6 x n x n quads over [-1, 1]^3 whose faces share the vertices of its edges (one normal per vertex
// would be smoothed over the edges).
TestMesh MakeCube(u32 n)
{
    TestMesh mesh;
    std::map<PositionKey, u32> vertices;
    auto vertex = [&](float3 p)
    {
        const auto [it, inserted] = vertices.try_emplace(KeyOf(p), u32(mesh.positions.size()));
        if (inserted)
        {
            mesh.positions.push_back(p);
        }
        return it->second;
    };
    auto lattice = [&](u32 i) { return float(i) / float(n) * 2.0f - 1.0f; };
    for (u32 axis = 0; axis < 3; ++axis)
    {
        for (u32 side = 0; side < 2; ++side)
        {
            for (u32 a = 0; a < n; ++a)
            {
                for (u32 b = 0; b < n; ++b)
                {
                    auto corner = [&](u32 da, u32 db)
                    {
                        float c[3];
                        c[axis] = side != 0 ? 1.0f : -1.0f;
                        c[(axis + 1) % 3] = lattice(a + da);
                        c[(axis + 2) % 3] = lattice(b + db);
                        return vertex(float3(c[0], c[1], c[2]));
                    };
                    const u32 p00 = corner(0, 0);
                    const u32 p10 = corner(1, 0);
                    const u32 p01 = corner(0, 1);
                    const u32 p11 = corner(1, 1);
                    if (side != 0)
                    {
                        mesh.indices.insert(mesh.indices.end(), {p00, p10, p11, p00, p11, p01});
                    }
                    else
                    {
                        mesh.indices.insert(mesh.indices.end(), {p00, p11, p10, p00, p01, p11});
                    }
                }
            }
        }
    }
    return mesh;
}

// How far a level's (group depth's) corner normals lean from their triangles' faces, in degrees: the area
// weighted mean and the largest.
struct Lean
{
    double weighted = 0.0;
    double area = 0.0;
    float largest = 0.0f;
    double Mean() const { return area > 0.0 ? weighted / area : 0.0; }
};

std::vector<Lean> LeanByLevel(const renderer::ClusterGeometry& geometry, const ClusteredMesh& mesh)
{
    std::vector<Lean> levels;
    for (const ClusterGroup& g : mesh.groups)
    {
        if (levels.size() <= g.depth)
        {
            levels.resize(g.depth + 1);
        }
        Lean& lean = levels[g.depth];
        const std::span<const u8> bytes = geometry.GroupGeometry(g);
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            for (u32 t = 0; t < r.triangleCount; ++t)
            {
                gpu::ClusterVertex v[3];
                for (u32 k = 0; k < 3; ++k)
                {
                    std::memcpy(&v[k], bytes.data() + r.vertexOffset + bytes[r.indexOffset + t * 3 + k] * 16u, 16);
                }
                const float3 n = hlsl::cross(v[1].position - v[0].position, v[2].position - v[0].position);
                const float area = 0.5f * hlsl::length(n);
                if (!(area > 1e-12f))
                {
                    continue;
                }
                const float3 face = hlsl::normalize(n);
                const u8 flags = bytes[r.indexOffset + r.triangleCount * 3u + t]; // corners taking the face normal
                for (u32 k = 0; k < 3; ++k)
                {
                    const gpu::ClusterVertex& corner = v[k];
                    const float3 normal = (flags >> k) & 1u ? face : renderer::DecodeClusterNormal(corner.normal);
                    const float degrees = std::acos(std::clamp(hlsl::dot(normal, face), -1.0f, 1.0f)) * 57.29578f;
                    lean.weighted += double(area) * degrees;
                    lean.area += area;
                    lean.largest = std::max(lean.largest, degrees);
                }
            }
        }
    }
    return levels;
}

struct Cut
{
    u64 triangles = 0;
    u64 openEdges = 0;  // a directed edge without its reverse: a crack or a hole
    u64 extraEdges = 0; // a directed edge used more than once: a part drawn twice
};

// The triangles of the level of detail at object space error `threshold`, with every group resident: a
// group's clusters where its simplified version is too coarse and the cluster itself fine enough (the rule
// ClusterTraverse.hlsl applies with the camera's projection). 3 corners each.
std::vector<float3> CutTriangles(const renderer::ClusterGeometry& geometry, const ClusteredMesh& mesh, float threshold)
{
    std::vector<float3> corners;
    for (const ClusterGroup& g : mesh.groups)
    {
        if (g.simplified.error <= threshold)
        {
            continue; // its simplified version is drawn
        }
        const std::span<const u8> bytes = geometry.GroupGeometry(g);
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            if (r.refined != gpu::kInvalidIndex && mesh.groups[r.refined].simplified.error > threshold)
            {
                continue; // its finer version is drawn
            }
            for (u32 t = 0; t < r.triangleCount * 3u; ++t)
            {
                corners.push_back(VertexPosition(bytes, r, bytes[r.indexOffset + t]));
            }
        }
    }
    return corners;
}

// The triangles of clusters named as (mesh-local group, cluster within it): 3 corners each.
std::vector<float3> ClusterTriangles(const renderer::ClusterGeometry& geometry, const ClusteredMesh& mesh,
                                     std::span<const std::pair<u32, u32>> clusters)
{
    std::vector<float3> corners;
    for (const auto& [g, c] : clusters)
    {
        const ClusterGroup& group = mesh.groups[g];
        const std::span<const u8> bytes = geometry.GroupGeometry(group);
        const ClusterRecord& r = mesh.clusters[group.firstCluster + c];
        for (u32 t = 0; t < r.triangleCount * 3u; ++t)
        {
            corners.push_back(VertexPosition(bytes, r, bytes[r.indexOffset + t]));
        }
    }
    return corners;
}

// Of a closed mesh every level of detail must be closed: every directed edge matched by its reverse, once.
Cut EdgesOf(std::span<const float3> corners)
{
    Cut cut;
    std::map<std::pair<PositionKey, PositionKey>, u32> edges;
    for (size_t t = 0; t + 2 < corners.size(); t += 3)
    {
        const PositionKey k[3] = {KeyOf(corners[t]), KeyOf(corners[t + 1]), KeyOf(corners[t + 2])};
        for (u32 e = 0; e < 3; ++e)
        {
            ++edges[{k[e], k[(e + 1) % 3]}];
        }
    }
    cut.triangles = corners.size() / 3;
    for (const auto& [edge, count] : edges)
    {
        if (count > 1)
        {
            ++cut.extraEdges;
        }
        else if (!edges.contains({edge.second, edge.first}))
        {
            ++cut.openEdges;
        }
    }
    return cut;
}

Cut CutAt(const renderer::ClusterGeometry& geometry, const ClusteredMesh& mesh, float threshold)
{
    return EdgesOf(CutTriangles(geometry, mesh, threshold));
}

float SegmentDistance(float3 p, float3 a, float3 b)
{
    const float3 ab = b - a;
    const float length2 = hlsl::dot(ab, ab);
    const float t = length2 > 0.0f ? std::clamp(hlsl::dot(p - a, ab) / length2, 0.0f, 1.0f) : 0.0f;
    return hlsl::length(p - (a + ab * t));
}

// Brute force, independent of the builder's tree.
float TriangleDistance(float3 p, float3 a, float3 b, float3 c)
{
    const float3 n = hlsl::cross(b - a, c - a);
    const float n2 = hlsl::dot(n, n);
    if (n2 > 0.0f)
    {
        const float3 q = p - n * (hlsl::dot(p - a, n) / n2); // onto the plane
        if (hlsl::dot(hlsl::cross(b - a, q - a), n) >= 0.0f && hlsl::dot(hlsl::cross(c - b, q - b), n) >= 0.0f &&
            hlsl::dot(hlsl::cross(a - c, q - c), n) >= 0.0f)
        {
            return std::abs(hlsl::dot(p - a, n)) / std::sqrt(n2);
        }
    }
    return std::min({SegmentDistance(p, a, b), SegmentDistance(p, b, c), SegmentDistance(p, c, a)});
}

float NearestTriangle(float3 p, std::span<const float3> corners)
{
    float best = std::numeric_limits<float>::max();
    for (size_t t = 0; t + 2 < corners.size(); t += 3)
    {
        best = std::min(best, TriangleDistance(p, corners[t], corners[t + 1], corners[t + 2]));
    }
    return best;
}

// The Cornell box with six clustered instances in a row: grids and spheres.
renderer::SceneDesc ClusteredCornellBox(std::shared_ptr<const renderer::ClusterGeometry> geometry = nullptr)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeGrid(64)}, {MakeSphere(4)}};
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    desc.clusterGeometry = geometry ? std::move(geometry) : Build(meshes);
    const u32 materialBase = u32(desc.materials.size());
    desc.materials.push_back({.name = "Clustered"});
    for (u32 i = 0; i < 6; ++i)
    {
        renderer::ClusterInstance instance{
            .name = std::format("Clustered{}", i), .mesh = i % 2, .materialBase = materialBase};
        instance.transform[0][0] = instance.transform[1][1] = instance.transform[2][2] = 0.2f;
        instance.transform[0][3] = float(i) * 0.3f - 0.75f;
        instance.transform[1][3] = 0.2f;
        desc.clusterInstances.push_back(instance);
    }
    return desc;
}

// A temporary file of this test run: runs from several trees at once must not share one (a test damages its file).
std::filesystem::path TempFile(std::string_view name)
{
    static const u64 run = u64(std::chrono::steady_clock::now().time_since_epoch().count());
    return std::filesystem::temp_directory_path() / std::format("{}_{:x}", name, run);
}

} // namespace

TEST(Cluster_BuilderKeepsTheDagConsistent)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeSphere(5), MakeGrid(96)}}; // one mesh of two parts
    const auto geometry = Build(meshes);
    EXPECT(geometry->meshes.size() == 1);
    const ClusteredMesh& mesh = geometry->meshes[0];
    EXPECT(mesh.originalTriangles == 20u * 1024u + 96u * 96u * 2u);
    EXPECT(mesh.partMaterials == std::vector<u32>({0, 1}));
    std::array<u32, 2> levels{};
    u32 coarsest = 0;
    for (u32 g = 0; g < mesh.groups.size(); ++g)
    {
        const ClusterGroup& group = mesh.groups[g];
        EXPECT(group.clusterCount > 0 && group.firstCluster + group.clusterCount <= mesh.clusters.size());
        if (group.clusterCount == 0 || group.firstCluster + group.clusterCount > mesh.clusters.size())
        {
            continue;
        }
        const u32 part = mesh.clusters[group.firstCluster].part;
        EXPECT(part < 2);
        levels[part & 1] = std::max(levels[part & 1], group.depth + 1);
        coarsest += group.IsCoarsest() ? 1u : 0u;
        u32 triangles = 0;
        for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            triangles += r.triangleCount;
            EXPECT(r.part == part);
            EXPECT(r.triangleCount > 0 && r.triangleCount <= gpu::kClusterMaxTriangles);
            EXPECT(r.vertexCount > 0 && r.vertexCount <= gpu::kClusterMaxVertices);
            EXPECT(r.vertexOffset % 16 == 0 && r.indexOffset == r.vertexOffset + r.vertexCount * 16u);
            EXPECT(r.indexOffset + r.triangleCount * 4u <= group.geometryBytes); // indices, then the corners' flags
            if (r.refined == gpu::kInvalidIndex)
            {
                EXPECT(group.depth == 0); // the original triangles
                continue;
            }
            // The group it was simplified from is finer and lists this group among its parents.
            EXPECT(r.refined < mesh.groups.size());
            if (r.refined >= mesh.groups.size())
            {
                continue;
            }
            const ClusterGroup& refined = mesh.groups[r.refined];
            EXPECT(refined.depth < group.depth && !refined.IsCoarsest());
            const auto first = mesh.parents.begin() + refined.firstParent;
            EXPECT(std::find(first, first + refined.parentCount, g) != first + refined.parentCount);
            // Errors grow with coarseness: what replaces a group is never finer than it.
            EXPECT(group.simplified.error >= refined.simplified.error);
        }
        EXPECT(triangles == group.triangleCount);
    }
    EXPECT(coarsest >= 2 && levels[0] >= 3 && levels[1] >= 3);
    // A tree per part and level, roots first; every group is one leaf of them, and a node's error bounds
    // its children's.
    EXPECT(mesh.roots.size() == levels[0] + levels[1]);
    std::vector<u32> leaves(mesh.groups.size(), 0);
    std::vector<u32> stack(mesh.roots.begin(), mesh.roots.end());
    while (!stack.empty())
    {
        const renderer::ClusterNode node = mesh.nodes[stack.back()];
        stack.pop_back();
        if (node.group != gpu::kInvalidIndex)
        {
            EXPECT(node.group < mesh.groups.size());
            if (node.group < mesh.groups.size())
            {
                ++leaves[node.group];
                EXPECT(node.bounds.error == mesh.groups[node.group].simplified.error);
            }
            continue;
        }
        for (u32 c = node.childOffset; c < node.childOffset + node.childCount; ++c)
        {
            EXPECT(c < mesh.nodes.size());
            if (c < mesh.nodes.size())
            {
                EXPECT(mesh.nodes[c].bounds.error <= node.bounds.error);
                stack.push_back(c);
            }
        }
    }
    EXPECT(std::all_of(leaves.begin(), leaves.end(), [](u32 n) { return n == 1; }));
    EXPECT(mesh.fine.error > 0.0f && mesh.fine.error < renderer::kTerminalError);
}

TEST(Cluster_EveryLevelOfDetailOfAClosedMeshIsClosed)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeSphere(5)}};
    const auto geometry = Build(meshes);
    const ClusteredMesh& mesh = geometry->meshes[0];
    // The finest is the original triangles.
    const Cut finest = CutAt(*geometry, mesh, -1.0f);
    EXPECT(finest.triangles == mesh.originalTriangles && finest.openEdges == 0 && finest.extraEdges == 0);
    // Thresholds between the groups' errors, then past the largest: the coarsest groups alone.
    std::vector<float> errors;
    for (const ClusterGroup& g : mesh.groups)
    {
        if (!g.IsCoarsest())
        {
            errors.push_back(g.simplified.error);
        }
    }
    std::sort(errors.begin(), errors.end());
    errors.erase(std::unique(errors.begin(), errors.end()), errors.end());
    EXPECT(errors.size() > 8);
    u64 previous = finest.triangles;
    for (size_t i = 0; i < errors.size(); i += std::max<size_t>(errors.size() / 12, 1))
    {
        const Cut cut = CutAt(*geometry, mesh, errors[i]);
        EXPECT(cut.openEdges == 0 && cut.extraEdges == 0);
        EXPECT(cut.triangles <= previous && cut.triangles > 0);
        if (cut.openEdges != 0 || cut.extraEdges != 0)
        {
            std::fprintf(stderr, "  threshold %g: %llu triangles, %llu open edges, %llu edges used twice\n", errors[i],
                         static_cast<unsigned long long>(cut.triangles), static_cast<unsigned long long>(cut.openEdges),
                         static_cast<unsigned long long>(cut.extraEdges));
        }
        previous = cut.triangles;
    }
    const Cut coarsest = CutAt(*geometry, mesh, errors.empty() ? 0.0f : errors.back());
    EXPECT(coarsest.openEdges == 0 && coarsest.extraEdges == 0);
    EXPECT(coarsest.triangles < mesh.originalTriangles / 16);

    // The check itself: without one group of the original triangles the finest is open, and with a
    // simplified cluster drawn over them too (its `refined` forgotten) it is no longer closed once.
    ClusteredMesh holed = mesh;
    holed.groups[0].clusterCount = 0;
    EXPECT(CutAt(*geometry, holed, -1.0f).openEdges > 0);
    ClusteredMesh doubled = mesh;
    const auto simplified = std::find_if(doubled.clusters.begin(), doubled.clusters.end(),
                                         [](const ClusterRecord& r) { return r.refined != gpu::kInvalidIndex; });
    EXPECT(simplified != doubled.clusters.end());
    if (simplified != doubled.clusters.end())
    {
        simplified->refined = gpu::kInvalidIndex;
        const Cut cut = CutAt(*geometry, doubled, -1.0f);
        EXPECT(cut.openEdges + cut.extraEdges > 0);
    }
}

// A mesh's shared levels (renderer::ChooseSharedLevels): cuts of its DAG at one error each, coarse to fine, each
// closed and the traversal's cut at that error, at least twice the triangles of the one before, within the limits.
TEST(Cluster_SharedLevelsAreClosedCuts)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeSphere(5)}};
    const auto geometry = Build(meshes);
    const ClusteredMesh& mesh = geometry->meshes[0];
    const std::vector<renderer::ClusterSharedLevel> levels = renderer::ChooseSharedLevels(mesh, 4, 1u << 30);
    EXPECT(levels.size() >= 3);
    u64 previous = CutAt(*geometry, mesh, mesh.fine.error).triangles; // the coarsest groups
    float error = mesh.fine.error;
    for (const renderer::ClusterSharedLevel& level : levels)
    {
        const Cut cut = EdgesOf(ClusterTriangles(*geometry, mesh, level.clusters));
        EXPECT(cut.openEdges == 0 && cut.extraEdges == 0);
        EXPECT(cut.triangles == level.triangles && level.triangles >= 2 * previous);
        EXPECT(level.error < error);
        EXPECT(CutAt(*geometry, mesh, level.error).triangles == level.triangles);
        if (cut.openEdges != 0 || cut.extraEdges != 0 || level.triangles < 2 * previous)
        {
            std::fprintf(stderr, "  level at %g: %u triangles (%llu before), %llu open edges, %llu used twice\n",
                         level.error, level.triangles, static_cast<unsigned long long>(previous),
                         static_cast<unsigned long long>(cut.openEdges),
                         static_cast<unsigned long long>(cut.extraEdges));
        }
        previous = level.triangles;
        error = level.error;
    }
    // The limits: the coarsest of them, none over the triangles.
    const std::vector<renderer::ClusterSharedLevel> few = renderer::ChooseSharedLevels(mesh, 2, 1u << 30);
    EXPECT(few.size() == 2 && levels.size() >= 2 && few[0].triangles == levels[0].triangles &&
           few[1].triangles == levels[1].triangles);
    const u32 most = levels.size() >= 2 ? levels[1].triangles : 0;
    const std::vector<renderer::ClusterSharedLevel> small = renderer::ChooseSharedLevels(mesh, 8, most);
    EXPECT(small.size() == 2);
    for (const renderer::ClusterSharedLevel& level : small)
    {
        EXPECT(level.triangles <= most);
    }
    EXPECT(renderer::ChooseSharedLevels(mesh, 0, 1u << 30).empty());
}

TEST(Cluster_ErrorsBoundWhatTheLevelsOfDetailMove)
{
    // A level of detail chosen by its error must not move the surface much further than that error: else a
    // threshold of a pixel shows shards and floating parts over many (the simplifier's own estimate, before
    // the builder measured each simplification, let leaves merge into shards and posts sink).
    std::vector<std::vector<TestMesh>> meshes = {{MakeLitteredGround(40, 300, 12)}};
    const auto geometry = Build(meshes);
    const ClusteredMesh& mesh = geometry->meshes[0];
    const TestMesh& source = meshes[0][0];
    std::vector<float3> original;
    for (u32 i : source.indices)
    {
        original.push_back(source.positions[i]);
    }
    // The source's pieces: a vertex that went with its whole piece moved the surface by the piece's size.
    std::vector<u32> parent(source.positions.size());
    for (u32 v = 0; v < parent.size(); ++v)
    {
        parent[v] = v;
    }
    auto find = [&](u32 v)
    {
        while (parent[v] != v)
        {
            v = parent[v] = parent[parent[v]];
        }
        return v;
    };
    for (size_t i = 0; i + 2 < source.indices.size(); i += 3)
    {
        parent[find(source.indices[i + 1])] = find(source.indices[i]);
        parent[find(source.indices[i + 2])] = find(source.indices[i]);
    }
    std::vector<float3> lo(parent.size(), float3(1e30f));
    std::vector<float3> hi(parent.size(), float3(-1e30f));
    for (u32 v = 0; v < parent.size(); ++v)
    {
        lo[find(v)] = hlsl::min(lo[find(v)], source.positions[v]);
        hi[find(v)] = hlsl::max(hi[find(v)], source.positions[v]);
    }
    std::vector<float> errors;
    for (const ClusterGroup& g : mesh.groups)
    {
        if (!g.IsCoarsest())
        {
            errors.push_back(g.simplified.error);
        }
    }
    std::sort(errors.begin(), errors.end());
    errors.erase(std::unique(errors.begin(), errors.end()), errors.end());
    EXPECT(errors.size() >= 6);
    // Coarse thresholds, down to the coarsest groups alone (the finer ones keep the source nearly whole).
    for (const size_t k : {errors.size() / 2, errors.size() * 3 / 4, errors.size() - 1})
    {
        if (k >= errors.size())
        {
            continue;
        }
        const float t = errors[k];
        const std::vector<float3> cut = CutTriangles(*geometry, mesh, t);
        float deviation = 0.0f;
        for (size_t i = 0; i + 2 < cut.size(); i += 3)
        {
            const float3 a = cut[i];
            const float3 b = cut[i + 1];
            const float3 c = cut[i + 2];
            for (const float3 p : {(a + b + c) * (1.0f / 3.0f), (a + b) * 0.5f, (b + c) * 0.5f, (c + a) * 0.5f})
            {
                deviation = std::max(deviation, NearestTriangle(p, original));
            }
        }
        for (u32 v = 0; v < parent.size(); ++v)
        {
            const float pieceSize = 0.5f * hlsl::length(hi[find(v)] - lo[find(v)]);
            if (pieceSize > deviation)
            {
                deviation = std::max(deviation, std::min(NearestTriangle(source.positions[v], cut), pieceSize));
            }
        }
        // Errors are kept growing by the largest of the steps below, not their sum: some slack.
        EXPECT(deviation <= 2.0f * t);
        if (deviation > 2.0f * t)
        {
            std::fprintf(stderr, "  threshold %g: the surface moved %g (%u triangles)\n", t, deviation,
                         u32(cut.size() / 3));
        }
    }
}

#ifdef _WIN32
// A second build of the same cache (another process meeting it stale) cannot open the first one's temporary file:
// sharing it, the two would truncate and interleave their writes into a file whose checks pass.
TEST(Cluster_CacheWriterKeepsItsFileToItself)
{
    const std::filesystem::path path = TempFile("air_cluster_exclusive.clusters");
    std::filesystem::path partial = path;
    partial += ".partial";
    std::string error;
    {
        renderer::ClusterCacheWriter first;
        EXPECT(first.Open(path, 1, &error));
        renderer::ClusterCacheWriter second;
        EXPECT(!second.Open(path, 1, &error));
        EXPECT(std::filesystem::exists(partial));
    }
    EXPECT(!std::filesystem::exists(partial)); // the unfinished build removed its own
}
#endif

TEST(Cluster_CacheReadsBackWhatWasWritten)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeGrid(40)}, {MakeSphere(3), MakeGrid(24, 1.0f)}};
    const auto geometry = Build(meshes);
    const std::filesystem::path path = TempFile("air_cluster_test.clusters");
    std::string error;
    {
        renderer::ClusterCacheWriter writer;
        EXPECT(writer.Open(path, 2, &error));
        // In the other order, as a parallel build may finish them.
        for (u32 i : {1u, 0u})
        {
            ClusteredMesh mesh = geometry->meshes[i];
            std::vector<u8> bytes;
            for (ClusterGroup& g : mesh.groups)
            {
                const std::span<const u8> source = geometry->GroupGeometry(g);
                g.geometryOffset = bytes.size();
                bytes.insert(bytes.end(), source.begin(), source.end());
            }
            EXPECT(writer.Add(i, std::move(mesh), bytes));
        }
        EXPECT(writer.Finish(1234, &error));
    }
    EXPECT(renderer::LoadClusterCache(path, 4321, &error) == nullptr); // stale
    u32 compressed = 0;
    u64 storedBytes = 0;
    u64 geometryBytes = 0;
    {
        const auto loaded = renderer::LoadClusterCache(path, 1234, &error);
        EXPECT(loaded != nullptr && loaded->meshes.size() == 2);
        for (u32 i = 0; loaded && i < 2 && i < loaded->meshes.size(); ++i)
        {
            const ClusteredMesh& a = geometry->meshes[i];
            const ClusteredMesh& b = loaded->meshes[i];
            EXPECT(a.name == b.name && a.partMaterials == b.partMaterials && a.clusters == b.clusters &&
                   a.parents == b.parents && a.nodes == b.nodes && a.roots == b.roots && a.fine == b.fine &&
                   a.originalTriangles == b.originalTriangles && a.groups.size() == b.groups.size());
            for (size_t g = 0; g < a.groups.size() && g < b.groups.size(); ++g)
            {
                // Stored compressed with the codec (rhi::GDeflateAvailable), else as they are.
                const ClusterGroup& stored = b.groups[g];
                EXPECT(stored.IsCompressed() == rhi::GDeflateAvailable());
                EXPECT(stored.IsCompressed() ? stored.storedBytes > 0 : stored.storedBytes == stored.geometryBytes);
                compressed += stored.IsCompressed() ? 1 : 0;
                storedBytes += stored.StoredBytes();
                geometryBytes += stored.geometryBytes;
                ClusterGroup moved = a.groups[g];
                moved.geometryOffset = stored.geometryOffset;
                moved.storedBytes = stored.storedBytes;
                moved.compressed = stored.compressed;
                EXPECT(moved == stored);
                std::vector<u8> scratchX;
                std::vector<u8> scratchY;
                const std::span<const u8> x = geometry->GroupGeometry(a.groups[g], scratchX);
                const std::span<const u8> y = loaded->GroupGeometry(stored, scratchY);
                EXPECT(std::equal(x.begin(), x.end(), y.begin(), y.end()));
            }
        }
    } // unmapped before it is removed
    // The vertices' 16 bytes compress to about three quarters, the triangles' to about a half.
    EXPECT(!rhi::GDeflateAvailable() || (compressed > 0 && storedBytes < geometryBytes * 9 / 10));
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

TEST(Cluster_NormalsSurviveTheirEncoding)
{
    for (const float3 n : {float3(0, 1, 0), float3(0, -1, 0), float3(1, 0, 0), float3(0, 0, -1),
                           float3(0.3f, -0.4f, -0.866f), float3(-0.577f, -0.577f, -0.577f), float3(0.9f, 0.1f, -0.42f)})
    {
        const float3 expected = hlsl::normalize(n);
        const u32 encoded = renderer::EncodeClusterNormal(expected);
        EXPECT(hlsl::dot(renderer::DecodeClusterNormal(encoded), expected) > 0.9999f);
        EXPECT(hlsl::dot(gpu::ClusterDecodeNormal(encoded), expected) > 0.9999f); // the shaders' decoding
    }
}

TEST(Cluster_EveryLevelIsShadedByItsOwnFaces)
{
    // A coarse level's vertices are the source's, but the source's normals there describe what the level no longer
    // has: ripples it flattened, the far side of a thin plate whose two sides it merged (where they point away from
    // the faces, past 90 and up to 180 degrees). Every level's own normals keep close to its faces, and a cube's and
    // the plate's are their faces' (their edges creased, not smoothed over).
    TestMesh plate = MakeCube(32);
    for (float3& p : plate.positions)
    {
        p.y *= 0.01f;
    }
    std::vector<std::vector<TestMesh>> meshes = {{MakeRipples(160, 0.006f, 8.0f)}, {MakeCube(16)}, {plate}};
    const auto geometry = Build(meshes);
    for (u32 m = 0; m < 3; ++m)
    {
        const std::vector<Lean> levels = LeanByLevel(*geometry, geometry->meshes[m]);
        EXPECT(levels.size() >= 4);
        for (size_t level = 0; level < levels.size(); ++level)
        {
            const Lean& lean = levels[level];
            const bool ok = m == 0 ? lean.Mean() < 12.0 && lean.largest < 66.0f : lean.largest < 1.0f;
            EXPECT(ok);
            if (!ok)
            {
                std::fprintf(stderr, "  mesh %u level %zu: normals lean %.2f degrees from their faces, at most %.1f\n",
                             m, level, lean.Mean(), lean.largest);
            }
        }
    }

    // A source's own normals shade its original triangles.
    const TestMesh sphere = MakeSphere(4);
    std::vector<float3> outward;
    for (const float3& p : sphere.positions)
    {
        outward.push_back(hlsl::normalize(p));
    }
    const auto authored = renderer::BuildClusterGeometry(
        1,
        [&](u32, std::vector<renderer::ClusterMeshPart>& parts)
        {
            parts.push_back({.positions = sphere.positions, .normals = outward, .indices = sphere.indices});
            return std::string("Authored");
        });
    u32 checked = 0;
    for (const ClusterGroup& g : authored->meshes[0].groups)
    {
        if (g.depth != 0)
        {
            continue;
        }
        const std::span<const u8> bytes = authored->GroupGeometry(g);
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const ClusterRecord& r = authored->meshes[0].clusters[c];
            for (u32 v = 0; v < r.vertexCount; ++v)
            {
                gpu::ClusterVertex vertex;
                std::memcpy(&vertex, bytes.data() + r.vertexOffset + v * 16u, 16);
                const bool kept =
                    hlsl::dot(renderer::DecodeClusterNormal(vertex.normal), hlsl::normalize(vertex.position)) > 0.9999f;
                EXPECT(kept);
                ++checked;
            }
        }
    }
    EXPECT(checked > 0);
}

TEST(Cluster_RangeAllocatorReusesFreedRanges)
{
    RangeAllocator ranges(1000);
    const u64 a = ranges.Allocate(100);
    const u64 b = ranges.Allocate(200, 64);
    const u64 c = ranges.Allocate(300);
    EXPECT(a == 0 && b == 128 && c != RangeAllocator::kFailed && ranges.Used() == 600);
    EXPECT(ranges.Allocate(1000) == RangeAllocator::kFailed);
    ranges.Free(b, 200);
    ranges.Free(a, 100);
    // a's and b's ranges merged with the gap b's alignment left: 328 free at the start.
    EXPECT(ranges.Allocate(250) == 0);
    ranges.Free(0, 250);
    ranges.Free(c, 300);
    EXPECT(ranges.Used() == 0 && ranges.FreeRanges() == 1 && ranges.LargestFree() == 1000);
}

// A streaming frame allocates and frees hundreds of ranges: once the free ranges have been as many as they get, the map
// nodes of erased ranges hold the next ones, and the calls allocate nothing.
TEST(Cluster_RangeAllocatorReusesItsNodes)
{
    RangeAllocator ranges(1 << 20);
    std::vector<u64> offsets;
    offsets.reserve(64);
    const auto cycle = [&]
    {
        for (u64 i = 0; i < 64; ++i)
        {
            offsets.push_back(ranges.Allocate(100 + i * 7, 16));
        }
        for (size_t i = 0; i < offsets.size(); i += 2) // every other one first: free ranges between used ones
        {
            ranges.Free(offsets[i], 100 + i * 7);
        }
        for (size_t i = 1; i < offsets.size(); i += 2)
        {
            ranges.Free(offsets[i], 100 + i * 7);
        }
        offsets.clear();
    };
    cycle();
    const u64 before = memory::GetThreadStats().allocations;
    for (int i = 0; i < 4; ++i)
    {
        cycle();
    }
    EXPECT(memory::GetThreadStats().allocations == before);
    EXPECT(ranges.Used() == 0 && ranges.FreeRanges() == 1 && ranges.LargestFree() == 1 << 20);
}

// The blocks that keep the instances' cluster BLAS from frame to frame follow each instance's cluster count read back:
// a quarter over the count, grown when the count outgrew the block, shrunk once it needed under half of it for a while,
// gone once the instance was not traversed for a while; freed bytes wait out the frames in flight; a count the pool
// cannot hold leaves its instance in the arena and frees the blocks of the instances not traversed.
TEST(Cluster_BlasBlocksFollowTheCounts)
{
    using Pool = renderer::ClusterBlasPool;
    EXPECT(Pool::CapacityFor(0) == 16 && Pool::CapacityFor(13) == 16 && Pool::CapacityFor(14) == 20);
    EXPECT(Pool::CapacityFor(100) == 128 && Pool::CapacityFor(130) == 192 && Pool::CapacityFor(1000) == 1280);
    auto bytesFor = [](u32 capacity) { return u64(capacity) * 64 + 256; };
    Pool pool(64 << 10, 4, bytesFor, {.idleFrames = 10, .shrinkFrames = 5, .reuseDelay = 3});
    auto update = [&](u64 frame, std::array<u32, 4> counts)
    {
        const std::span<const u32> changed = pool.Update(counts, frame);
        return std::vector<u32>(changed.begin(), changed.end());
    };
    // Blocks for the traversed instances.
    EXPECT((update(1, {100, 0, 10, 0}) == std::vector<u32>{0, 2}));
    EXPECT(pool.Get(0).capacity == 128 && pool.Get(0).offset == 0 && pool.Get(0).generation == 1);
    EXPECT(pool.Get(1).capacity == 0 && pool.Get(2).capacity == 16);
    EXPECT(pool.BlockCount() == 2 && pool.UsedBytes() == bytesFor(128) + bytesFor(16));
    // Counts within their blocks change nothing; one that outgrew its block moves it.
    EXPECT(update(2, {120, 0, 10, 0}).empty());
    EXPECT((update(3, {130, 0, 10, 0}) == std::vector<u32>{0}));
    EXPECT(pool.Get(0).capacity == 192 && pool.Get(0).generation == 2 && pool.Get(0).offset != 0);
    // The old block's bytes wait out the reuse delay, then come back.
    EXPECT((update(4, {130, 100, 10, 0}) == std::vector<u32>{1}));
    EXPECT(pool.Get(1).capacity == 128 && pool.Get(1).offset != 0);
    EXPECT((update(6, {130, 100, 10, 100}) == std::vector<u32>{3}));
    EXPECT(pool.Get(3).capacity == 128 && pool.Get(3).offset == 0);
    // A block over twice what its count needs shrinks once that lasted shrinkFrames.
    EXPECT(update(7, {20, 100, 10, 100}).empty());
    EXPECT(update(11, {20, 100, 10, 100}).empty());
    EXPECT((update(12, {20, 100, 10, 100}) == std::vector<u32>{0}));
    EXPECT(pool.Get(0).capacity == 28 && pool.Get(0).generation == 3);
    // A block whose instance is not traversed for idleFrames goes.
    EXPECT(update(15, {20, 100, 0, 100}).empty());
    EXPECT((update(22, {20, 100, 0, 100}) == std::vector<u32>{2}));
    EXPECT(pool.Get(2).capacity == 0 && pool.Get(2).generation == 2 && pool.BlockCount() == 3);
    // A count the pool cannot hold: the instance keeps its block (built in the arena meanwhile), and the blocks of the
    // instances not traversed go to make room.
    EXPECT((update(23, {20, 0, 0, 2000}) == std::vector<u32>{1}));
    EXPECT(pool.Get(3).capacity == 128 && pool.Get(1).capacity == 0 && pool.BlockCount() == 2);
}

TEST(Cluster_SceneValidatesItsInstances)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeGrid(16)}};
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    desc.clusterGeometry = Build(meshes);
    desc.clusterInstances.push_back({.name = "Grid", .mesh = 0, .materialBase = 0});
    EXPECT(renderer::Validate(desc).empty());
    desc.clusterInstances[0].mesh = 1;
    EXPECT(!renderer::Validate(desc).empty());
    desc.clusterInstances[0].mesh = 0;
    desc.clusterInstances[0].materialBase = u32(desc.materials.size());
    EXPECT(!renderer::Validate(desc).empty());
}

TEST(Cluster_SceneStreamsAndBuildsItsTlasHeadless)
{
    renderer::SceneDesc desc = ClusteredCornellBox();
    EXPECT(renderer::Validate(desc).empty());
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, std::move(desc), {.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
        EXPECT(scene.Get().framePasses != nullptr);
        renderer::FrameRunner runner(*device, tasks,
                                     {.width = 32, .height = 18, .captureCommands = true, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        // The coarsest groups stream in (read on worker tasks, sized and built over the next frames) before
        // the coarse BLAS can be built.
        std::string graph;
        for (u32 frame = 0; frame < 64 && !(scene.GetClusterStats().coarseReady && frame >= 4); ++frame)
        {
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
            EXPECT(result.validationErrors.empty());
            for (const std::string& e : result.validationErrors)
            {
                std::fprintf(stderr, "  frame %u: %s\n", frame, e.c_str());
            }
            graph = result.graphText;
        }
        const renderer::ClusterStats stats = scene.GetClusterStats();
        EXPECT(stats.coarseReady && stats.residentGroups > 0 && stats.validationErrors == 0 && !stats.overflow);
        EXPECT(stats.residentClusters > 0 && stats.geometryBytesUsed > 0 && stats.clasBytesUsed > 0);
        // A still camera keeps the last build once nothing streams in or out: the traversal runs (its feedback
        // drives the streaming), but the cluster BLAS and the TLAS are not built again until the view moves.
        renderer::Camera camera = scene.Desc().camera;
        std::vector<std::string> commands;
        auto render = [&]
        {
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
            commands = result.commands;
            return result.graphText;
        };
        bool kept = false;
        for (u32 frame = 0; frame < 32 && !kept; ++frame)
        {
            const std::string still = render();
            kept = !scene.GetClusterStats().builtThisFrame;
            if (kept)
            {
                EXPECT(still.find("Clusters.Traverse") != std::string::npos);
                EXPECT(still.find("Clusters.Feedback") != std::string::npos);
                EXPECT(still.find("Clusters.BuildBlas") == std::string::npos);
                EXPECT(still.find("Clusters.BuildTlas") == std::string::npos);
            }
        }
        EXPECT(kept);
        camera.position.x += 0.05f;
        graph = render();
        EXPECT(scene.GetClusterStats().builtThisFrame);
        for (const char* pass :
             {"Clusters.Seed", "Clusters.Traverse", "Clusters.Hash", "Clusters.Scan", "Clusters.Fill",
              "Clusters.BuildBlas", "Clusters.Instances", "Clusters.BuildTlas", "Clusters.Feedback"})
        {
            EXPECT(graph.find(std::format("] {} (", pass)) != std::string::npos);
        }
        // Without ClusterSettings::partitionedTlas the TLAS is built anew.
        EXPECT(ContainsLine(commands, "BuildTlasFromBuffer") && !ContainsLine(commands, "BuildPartitionedTlas"));
        // The instances whose picks changed are built into their blocks and, without one that holds them, the arena:
        // one batch each, as many arguments as the scan counted on the GPU.
        EXPECT(ContainsLine(commands, "ClusterOperation BuildBlasFromClas explicit args 6"));
        EXPECT(ContainsLine(commands, "ClusterOperation BuildBlasFromClas implicit args 6"));
        const renderer::ClusterStats moved = scene.GetClusterStats();
        EXPECT(moved.blasPoolBytes > 0 && moved.blasPoolUsed <= moved.blasPoolBytes);
        // Validation builds every frame and measures what the explicit builds wrote (GetSizes after them).
        renderer::ClusterSettings validating = scene.GetClusterSettings();
        validating.validate = true;
        scene.SetClusterSettings(validating);
        graph = render();
        EXPECT(scene.GetClusterStats().builtThisFrame &&
               graph.find("Clusters.ValidationReadback") != std::string::npos);
        EXPECT(ContainsLine(commands, "ClusterOperation BuildBlasFromClas sizes args 6"));
    }
    device->WaitIdle();
}

// A scene may ask for coarser clustered meshes than others (SceneDesc::clusterLodScale), on top of what the user sets.
TEST(Cluster_SceneScalesItsLevelOfDetailHeadless)
{
    const auto cut = [](float scale, float pixels)
    {
        renderer::SceneDesc desc = ClusteredCornellBox();
        desc.clusterLodScale = scale;
        auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
        float angle = 0.0f;
        {
            TaskSystem tasks(2);
            renderer::FeatureRegistry registry;
            renderer::RegisterBuiltinFeatures(registry);
            renderer::Scene scene(*device, std::move(desc),
                                  {.lodPixels = pixels, .geometryBytes = 8u << 20, .clasBytes = 8u << 20});
            renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18});
            EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
            scene.Update();
            EXPECT(runner.RenderFrame(scene.Get(), scene.Desc().camera).validationErrors.empty());
            angle = scene.GetClusterStats().cutAngle;
        }
        device->WaitIdle();
        return angle;
    };
    const float plain = cut(1.0f, 1.0f);
    EXPECT(plain > 0.0f);
    EXPECT(std::abs(cut(2.0f, 1.0f) / plain - 2.0f) < 1e-4f);
    EXPECT(std::abs(cut(2.0f, 3.0f) / plain - 6.0f) < 1e-4f);
}

// A moving camera changes the instances' cluster BLAS, never which instances the TLAS holds: it refits the TLAS between
// builds anew (ClusterSettings::tlasRefits), at most that many in a row, but builds it anew until the coarse BLAS is
// built (instances without picks have no BLAS before it) and in a frame that builds it.
TEST(Cluster_MovingCameraRefitsTheTlasHeadless)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, ClusteredCornellBox(),
                              {.geometryBytes = 8u << 20, .clasBytes = 8u << 20, .tlasRefits = 2});
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18, .captureCommands = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        renderer::Camera camera = scene.Desc().camera;
        std::string builds;
        for (u32 frame = 0; frame < 32; ++frame)
        {
            const bool coarse = scene.GetClusterStats().coarseReady; // as of the frame before
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
            const std::string frameBuilds = airtest::TlasBuilds(result.commands);
            EXPECT(frameBuilds.size() <= 1);
            EXPECT((frameBuilds == "R") == scene.GetClusterStats().tlasRefit);
            EXPECT(frameBuilds != "R" || coarse);
            builds += frameBuilds;
            camera.position.x += 0.05f;
        }
        EXPECT(builds.find("RR") != std::string::npos && builds.find("RRR") == std::string::npos);
    }
    device->WaitIdle();
}

// Groups read by the device's FileReader straight into the pool (ClusterSettings::fileReads; the Null backend's reader
// checks every request: inside the file and the pool, clear of the reads queued and in flight, its GDeflate data
// whole) and, after a read failed (a damaged group), by tasks again; the damaged group reads as zeros.
TEST(Cluster_FileReadsStreamIntoThePoolHeadless)
{
    const std::filesystem::path path = TempFile("air_cluster_reads_test.clusters");
    std::string error;
    {
        std::vector<std::vector<TestMesh>> meshes = {{MakeGrid(64)}, {MakeSphere(4)}};
        const auto built = Build(meshes);
        renderer::ClusterCacheWriter writer;
        EXPECT(writer.Open(path, u32(built->meshes.size()), &error));
        for (u32 i = 0; i < built->meshes.size(); ++i)
        {
            ClusteredMesh mesh = built->meshes[i];
            std::vector<u8> bytes;
            for (ClusterGroup& g : mesh.groups)
            {
                const std::span<const u8> source = built->GroupGeometry(g);
                g.geometryOffset = bytes.size();
                bytes.insert(bytes.end(), source.begin(), source.end());
            }
            EXPECT(writer.Add(i, std::move(mesh), bytes));
        }
        EXPECT(writer.Finish(77, &error));
    }
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    // Streams the coarsest groups in; `uploaded`: a frame copied groups into the pool (tasks read them).
    const auto stream = [&](bool& uploaded)
    {
        renderer::ClusterStats stats;
        std::shared_ptr<const renderer::ClusterGeometry> geometry = renderer::LoadClusterCache(path, 77, &error);
        EXPECT(geometry != nullptr);
        if (!geometry)
        {
            return stats;
        }
        renderer::Scene scene(
            *device, ClusteredCornellBox(std::move(geometry)),
            {.geometryBytes = 8u << 20, .clasBytes = 8u << 20, .fileReads = renderer::ClusterSettings::FileReads::On});
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        for (u32 frame = 0; frame < 64 && !(scene.GetClusterStats().coarseReady && frame >= 4); ++frame)
        {
            scene.Update();
            const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
            EXPECT(result.validationErrors.empty());
            for (const std::string& e : result.validationErrors)
            {
                std::fprintf(stderr, "  frame %u: %s\n", frame, e.c_str());
            }
            uploaded = uploaded || result.graphText.find("Clusters.Upload") != std::string::npos;
        }
        stats = scene.GetClusterStats();
        device->WaitIdle();
        return stats;
    };
    bool uploaded = false;
    const renderer::ClusterStats read = stream(uploaded);
    EXPECT(read.reads == renderer::ClusterStats::Reads::FileReader && read.coarseReady && read.residentGroups > 0);
    EXPECT(!uploaded && read.loads == read.residentGroups && read.latencyFramesSum >= 3.0 * double(read.loads));
    EXPECT(read.readBytes > 0 && read.readBytes <= read.streamedBytes);
    EXPECT(!rhi::GDeflateAvailable() || read.readBytes < read.streamedBytes); // compressed reads

    // A coarsest group's compressed bytes zeroed: its read fails, the reader goes, tasks read every group again.
    if (rhi::GDeflateAvailable())
    {
        u64 offset = 0;
        u64 size = 0;
        {
            const auto geometry = renderer::LoadClusterCache(path, 77, &error);
            for (size_t g = 0; geometry && g < geometry->meshes[0].groups.size() && size == 0; ++g)
            {
                const ClusterGroup& group = geometry->meshes[0].groups[g];
                if (group.IsCoarsest() && group.IsCompressed())
                {
                    offset = group.geometryOffset;
                    size = group.storedBytes;
                }
            }
        }
        EXPECT(size > 0);
        {
            std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
            file.seekp(std::streamoff(offset));
            const std::vector<char> zeros(size, 0);
            file.write(zeros.data(), std::streamsize(zeros.size()));
            EXPECT(bool(file));
        }
        uploaded = false;
        const renderer::ClusterStats fallen = stream(uploaded);
        EXPECT(fallen.reads == renderer::ClusterStats::Reads::MappedFile && fallen.coarseReady && uploaded);
        EXPECT(fallen.residentGroups == read.residentGroups);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ClusterSettings::motionLod: while the camera moves the requests leave out detail its motion carries across the view
// too fast to see (ClusterMotionHides, Cluster_MovingCameraLeavesDetailItCannotSeeUnrequested). The scene takes the
// fastest translation and rotation of the last 4 frames, times motionLod, so a frame's jolt holds for 4 frames, and
// nothing once the camera stands still; the set error and the memory-driven scale stay as they were.
TEST(Cluster_MovingCameraRequestsByItsMotionHeadless)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    TaskSystem tasks(2);
    renderer::FeatureRegistry registry;
    renderer::RegisterBuiltinFeatures(registry);
    renderer::Scene scene(*device, ClusteredCornellBox(),
                          {.motionLod = 0.25f, .geometryBytes = 8u << 20, .clasBytes = 8u << 20});
    renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18});
    EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
    renderer::Camera camera = scene.Desc().camera;
    auto render = [&]
    {
        scene.Update();
        const renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
        EXPECT(result.validationErrors.empty());
        return scene.GetClusterStats();
    };
    auto near = [](float a, float b) { return std::abs(a - b) <= 1e-5f + 1e-4f * std::abs(b); };
    renderer::ClusterStats s = render();
    EXPECT(s.motionError == 0.0f && s.motionPixels == 0.0f);
    // 4 cm a frame; one frame of 8 cm holds for 4 frames.
    std::vector<float> errors;
    for (u32 frame = 0; frame < 10; ++frame)
    {
        camera.position.x += frame == 2 ? 0.08f : 0.04f;
        errors.push_back(render().motionError);
    }
    for (u32 frame = 0; frame < 10; ++frame)
    {
        EXPECT(near(errors[frame], frame >= 2 && frame < 6 ? 0.02f : 0.01f));
    }
    // A turn of 0.02 radians: pixels of the render height (18: no render scale).
    const float pixel = 2.0f * std::tan(camera.verticalFov * 0.5f) / 18.0f;
    const float3 before = camera.Forward();
    camera.yaw += 0.02f;
    const float turned = std::acos(std::clamp(hlsl::dot(before, camera.Forward()), -1.0f, 1.0f));
    s = render();
    EXPECT(turned > 0.015f && near(s.motionPixels, turned * 0.25f / pixel) && near(s.motionError, 0.01f));
    EXPECT(s.lodScale == 1.0f);
    // Standing still: nothing at once; moving again, the fastest of the last 4 frames (the turn and the still frame
    // among them).
    s = render();
    EXPECT(s.motionPixels == 0.0f && s.motionError == 0.0f);
    camera.position.x += 0.02f;
    s = render();
    EXPECT(near(s.motionPixels, turned * 0.25f / pixel) && near(s.motionError, 0.01f));
    // Off: nothing.
    renderer::ClusterSettings off = scene.GetClusterSettings();
    off.motionLod = 0.0f;
    scene.SetClusterSettings(off);
    camera.position.x += 0.04f;
    s = render();
    EXPECT(s.motionPixels == 0.0f && s.motionError == 0.0f);
}

// Shared levels of detail (ClusterSettings::sharedLevels): their BLAS built once, after their groups streamed in, one
// per level in one implicit build; none without them.
TEST(Cluster_SharedLevelsAreBuiltOnceHeadless)
{
    for (const u32 levels : {4u, 0u})
    {
        auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
        {
            TaskSystem tasks(2);
            renderer::FeatureRegistry registry;
            renderer::RegisterBuiltinFeatures(registry);
            renderer::Scene scene(*device, ClusteredCornellBox(),
                                  {.geometryBytes = 8u << 20, .clasBytes = 8u << 20, .sharedLevels = levels});
            renderer::FrameRunner runner(*device, tasks,
                                         {.width = 32, .height = 18, .captureCommands = true, .captureGraph = true});
            EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
            const u32 sharedLevels = scene.GetClusterStats().sharedLevels;
            u32 builds = 0;
            for (u32 frame = 0; frame < 48; ++frame)
            {
                scene.Update();
                const renderer::FrameResult result = runner.RenderFrame(scene.Get(), scene.Desc().camera);
                EXPECT(result.validationErrors.empty());
                if (result.graphText.find("] Clusters.SharedBlas (") == std::string::npos)
                {
                    continue;
                }
                ++builds;
                EXPECT(scene.GetClusterStats().coarseReady);
                // The pass's one operation: a BLAS per level.
                const auto begin =
                    std::find_if(result.commands.begin(), result.commands.end(), [](const std::string& l)
                                 { return l.find("BeginEvent 'Clusters.SharedBlas'") != std::string::npos; });
                const auto op = std::find_if(begin, result.commands.end(), [](const std::string& l)
                                             { return l.find("ClusterOperation") != std::string::npos; });
                EXPECT(op != result.commands.end() &&
                       op->find(std::format("BuildBlasFromClas implicit args {}", sharedLevels)) != std::string::npos);
            }
            const renderer::ClusterStats stats = scene.GetClusterStats();
            EXPECT(stats.validationErrors == 0 && !stats.overflow);
            if (levels > 0) // three instances of each mesh: both share levels
            {
                EXPECT(sharedLevels >= 2 && stats.sharedGeometryBytes > 0 && stats.sharedReady && builds == 1);
            }
            else
            {
                EXPECT(sharedLevels == 0 && stats.sharedGeometryBytes == 0 && !stats.sharedReady && builds == 0);
            }
        }
        device->WaitIdle();
    }
}

// A partitioned TLAS's partitions: every instance in one, none over the size, compact, what moves anywhere in the
// global partition; and an object box's world box under a transform.
TEST(Cluster_PartitionsHoldEveryInstance)
{
    std::vector<renderer::InstanceBounds> bounds;
    std::vector<u8> global;
    for (u32 i = 0; i < 1000; ++i) // a 40 x 25 grid of boxes half a metre wide
    {
        const u32 column = i % 40, row = i / 40;
        const float x = float(column);
        const float z = float(row);
        bounds.push_back({{x, 0.0f, z}, {x + 0.5f, 1.0f, z + 0.5f}});
        global.push_back(i % 100 == 7 ? 1 : 0);
    }
    const renderer::TlasPartitions split = renderer::PartitionInstances(bounds, global, 64);
    EXPECT(split.partitionOf.size() == bounds.size() && split.globalCount == 10);
    // 990 instances halved four times: 16 partitions of 61 or 62.
    EXPECT(split.partitionCount == 16 && split.maxPerPartition == 62);
    std::vector<u32> sizes(split.partitionCount, 0);
    std::vector<renderer::InstanceBounds> boxes(split.partitionCount, {{1e9f, 1e9f, 1e9f}, {-1e9f, -1e9f, -1e9f}});
    for (u32 i = 0; i < bounds.size(); ++i)
    {
        const u32 p = split.partitionOf[i];
        if (global[i] != 0)
        {
            EXPECT(p == rhi::kPtlasGlobalPartition);
            continue;
        }
        EXPECT(p < split.partitionCount);
        if (p < split.partitionCount)
        {
            ++sizes[p];
            boxes[p].min = hlsl::min(boxes[p].min, bounds[i].min);
            boxes[p].max = hlsl::max(boxes[p].max, bounds[i].max);
        }
    }
    for (u32 p = 0; p < split.partitionCount; ++p)
    {
        EXPECT(sizes[p] >= 61 && sizes[p] <= 62);
        // Compact: a quarter of the grid each way at most (10 x 6.25 metres, boxes' own width added).
        EXPECT(boxes[p].max.x - boxes[p].min.x <= 10.5f && boxes[p].max.z - boxes[p].min.z <= 7.5f);
    }
    // A unit box turned about y, scaled by 2 and moved: x from z, z from -x.
    const float m[3][4] = {{0.0f, 0.0f, 2.0f, 10.0f}, {0.0f, 2.0f, 0.0f, 20.0f}, {-2.0f, 0.0f, 0.0f, 30.0f}};
    const renderer::InstanceBounds world = renderer::TransformBounds({{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}}, m);
    EXPECT(world.min.x == 10.0f && world.max.x == 12.0f && world.min.y == 20.0f && world.max.y == 22.0f);
    EXPECT(world.min.z == 28.0f && world.max.z == 30.0f);
}

// With a partitioned TLAS the first build writes every instance and later ones change it in place: the operations
// ClusterTlasOps writes, applied by one BuildPartitionedTlas a frame.
TEST(Cluster_PartitionedTlasChangesInPlaceHeadless)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, ClusteredCornellBox(),
                              {.geometryBytes = 8u << 20, .clasBytes = 8u << 20, .partitionedTlas = true});
        renderer::FrameRunner runner(*device, tasks,
                                     {.width = 32, .height = 18, .captureCommands = true, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        renderer::Camera camera = scene.Desc().camera;
        renderer::FrameResult result;
        auto render = [&]
        {
            scene.Update();
            result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
            for (const std::string& e : result.validationErrors)
            {
                std::fprintf(stderr, "  %s\n", e.c_str());
            }
        };
        auto built = [&](std::string_view kind)
        {
            return std::any_of(result.commands.begin(), result.commands.end(),
                               [&](const std::string& line) {
                                   return line.find("BuildPartitionedTlas") != std::string::npos &&
                                          line.find(kind) != std::string::npos;
                               });
        };
        render();
        EXPECT(built(" initial ops ") && !built(" update ops "));
        for (u32 frame = 0; frame < 64 && !(scene.GetClusterStats().coarseReady && frame >= 4); ++frame)
        {
            render();
        }
        EXPECT(scene.GetClusterStats().coarseReady);
        camera.position.x += 0.05f;
        render();
        EXPECT(scene.GetClusterStats().builtThisFrame);
        EXPECT(result.graphText.find("] Clusters.TlasOps (") != std::string::npos &&
               result.graphText.find("] Clusters.Instances (") == std::string::npos);
        EXPECT(built(" update ops ") && !built(" initial ops ") &&
               !ContainsLine(result.commands, "BuildTlasFromBuffer"));
        // The Cornell box's instances and the six clustered ones fit one partition.
        const renderer::ClusterStats stats = scene.GetClusterStats();
        EXPECT(stats.tlasPartitions == 1 && stats.tlasGlobalInstances == 0);
    }
    device->WaitIdle();
}

// A frame that keeps the cluster BLAS (a still camera) changes the partitioned TLAS where regular instances moved (a
// thrown ball): ClusterTlasOps looks at the regular instances only. The clustered ones' verdicts are the last build's,
// whose instances built again were updated again in every such frame.
TEST(Cluster_KeptFrameChangesOnlyRegularInstancesHeadless)
{
    renderer::SceneDesc desc = ClusteredCornellBox();
    renderer::AddBalls(desc, 1);
    // Whole thread groups of regular instances (copies of the first): the clustered ones take a group of their own.
    for (u32 i = 0; desc.instances.size() % 64 != 0; ++i)
    {
        renderer::Instance copy = desc.instances[0];
        copy.name = std::format("Copy{}", i);
        desc.instances.push_back(copy);
    }
    const u32 regularGroups = u32(desc.instances.size() / 64);
    EXPECT(renderer::Validate(desc).empty());
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, std::move(desc),
                              {.geometryBytes = 8u << 20, .clasBytes = 8u << 20, .partitionedTlas = true});
        renderer::FrameRunner runner(*device, tasks,
                                     {.width = 32, .height = 18, .captureCommands = true, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        renderer::Camera camera = scene.Desc().camera;
        renderer::FrameResult result;
        auto render = [&]
        {
            scene.Update();
            result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
        };
        auto opsPass = [&] { return result.graphText.find("] Clusters.TlasOps (") != std::string::npos; };
        // The thread groups ClusterTlasOps dispatches, 64 TLAS instances each.
        auto opsGroups = [&]
        {
            const auto begin = std::find_if(result.commands.begin(), result.commands.end(), [](const std::string& l)
                                            { return l.find("BeginEvent 'Clusters.TlasOps'") != std::string::npos; });
            const auto dispatch = std::find_if(begin, result.commands.end(), [](const std::string& l)
                                               { return l.find("Dispatch ") != std::string::npos; });
            return dispatch == result.commands.end()
                       ? 0u
                       : u32(std::stoul(dispatch->substr(dispatch->find("Dispatch ") + 9)));
        };
        // Streaming settles, the dynamics start after it and come to rest (the Null device's readbacks hold zeros):
        // then neither the cluster BLAS nor the TLAS are built.
        bool kept = false;
        for (u32 frame = 0; frame < 128 && !kept; ++frame)
        {
            render();
            kept = scene.GetDynamicsStats().frame > 0 && !scene.GetClusterStats().builtThisFrame && !opsPass();
        }
        EXPECT(kept);
        EXPECT(scene.Throw(float3(0.0f, 1.0f, 2.0f), float3(0.0f, 1.0f, -3.0f), 0.11f));
        render();
        EXPECT(!scene.GetClusterStats().builtThisFrame && opsPass());
        EXPECT(opsGroups() == regularGroups);
        // A frame that builds the cluster BLAS looks at every instance.
        camera.position.x += 0.05f;
        render();
        EXPECT(scene.GetClusterStats().builtThisFrame && opsPass());
        EXPECT(opsGroups() == regularGroups + 1);
    }
    device->WaitIdle();
}

// A partitioned TLAS changes only by BuildPartitionedTlas: the Null device reports a TLAS built anew over one (which
// would leave its partitions behind), and a partitioned build of a regular TLAS.
TEST(NullDevice_PartitionedTlasTakesOnlyPartitionedBuilds)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    device->SetCommandCapture(true);
    const rhi::AccelStructHandle partitioned = device->CreatePartitionedTlas(
        {.maxInstances = 4, .partitionCount = 1, .maxInstancesPerPartition = 4, .debugName = "Partitioned"});
    const rhi::AccelStructHandle regular = device->CreateTlas({.maxInstances = 4, .debugName = "Regular"});
    const rhi::BufferHandle input =
        device->CreateBuffer({.size = 4 * rhi::kTlasInstanceBytes,
                              .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::AccelStructBuildInput,
                              .debugName = "Input"});
    const u64 scratchBytes =
        std::max(device->GetAccelStructScratchSize(partitioned), device->GetAccelStructScratchSize(regular));
    const rhi::BufferHandle scratch = device->CreateBuffer(
        {.size = std::max<u64>(scratchBytes, 256), .usage = rhi::BufferUsage::UnorderedAccess, .debugName = "Scratch"});
    bool first = true;
    const auto record = [&](const std::function<void(rhi::CommandList&)>& build)
    {
        auto cmd = device->CreateCommandList(rhi::QueueType::Compute);
        cmd->Begin();
        if (std::exchange(first, false))
        {
            const rhi::Barrier barriers[] = {rhi::Barrier::Buf(input, rhi::Access::None, rhi::Access::SRVCompute),
                                             rhi::Barrier::Buf(scratch, rhi::Access::None, rhi::Access::UAVCompute)};
            cmd->Barriers(barriers);
        }
        build(*cmd);
        cmd->End();
        rhi::CommandList* lists[] = {cmd.get()};
        device->Submit(rhi::QueueType::Compute, lists);
        return device->TakeCapturedCommands();
    };
    const char* report = "a partitioned TLAS (BuildPartitionedTlas)";
    EXPECT(ContainsLine(
        record([&](rhi::CommandList& c) { c.BuildTlasFromBuffer(partitioned, input, 0, 4, scratch, false); }), report));
    EXPECT(ContainsLine(record([&](rhi::CommandList& c) { c.BuildTlas(partitioned, {}, scratch); }), report));
    EXPECT(ContainsLine(
        record([&](rhi::CommandList& c) { c.BuildPartitionedTlas(regular, {input, 0}, {input, 64}, scratch, true); }),
        "is not a partitioned TLAS"));
    // Each build of its own kind: nothing to report.
    EXPECT(
        !ContainsLine(record([&](rhi::CommandList& c) { c.BuildTlasFromBuffer(regular, input, 0, 4, scratch, false); }),
                      "VALIDATION"));
    EXPECT(!ContainsLine(record([&](rhi::CommandList& c) { c.BuildTlas(regular, {}, scratch); }), "VALIDATION"));
    EXPECT(!ContainsLine(record([&](rhi::CommandList& c)
                                { c.BuildPartitionedTlas(partitioned, {input, 0}, {input, 64}, scratch, true); }),
                         "VALIDATION"));
    device->WaitIdle();
    device->DestroyBuffer(scratch);
    device->DestroyBuffer(input);
    device->DestroyAccelStruct(regular);
    device->DestroyAccelStruct(partitioned);
}

TEST(NullDevice_BlasBatchesValidateRefitsInputsAndScratch)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    device->SetCommandCapture(true);
    const auto input = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::AccelStructBuildInput;
    const auto vertices = device->CreateBuffer({.size = 36, .usage = input, .debugName = "Skinned"});
    const auto indices = device->CreateBuffer({.size = 12, .usage = input, .debugName = "Indices"});
    const rhi::RayTracingGeometryTriangles g = {
        .vertexBuffer = vertices, .vertexCount = 3, .indexBuffer = indices, .indexCount = 3};
    const auto a = device->CreateBlas({.geometries = {g}, .allowUpdate = true, .debugName = "A"});
    const auto b = device->CreateBlas({.geometries = {g}, .allowUpdate = true, .debugName = "B"});
    const auto fixed = device->CreateBlas({.geometries = {g}, .debugName = "Fixed"});
    const u64 bytes = device->GetAccelStructScratchSize(a);
    EXPECT(device->GetAccelStructSize(a) == 0);
    EXPECT(bytes > 0 && bytes % rhi::kBlasScratchAlignment == 0);
    const auto scratch =
        device->CreateBuffer({.size = 2 * bytes, .usage = rhi::BufferUsage::UnorderedAccess, .debugName = "Scratch"});
    auto cmd = device->CreateCommandList(rhi::QueueType::Compute);
    const auto submit = [&]
    {
        cmd->End();
        rhi::CommandList* lists[] = {cmd.get()};
        device->Submit(rhi::QueueType::Compute, lists);
        return device->TakeCapturedCommands();
    };
    const auto batch = [&](std::initializer_list<rhi::BlasBuild> builds)
    {
        cmd->Begin();
        cmd->BuildBlasBatch(builds, scratch);
        return submit();
    };
    EXPECT(!ContainsLine(batch({}), "BuildBlasBatch"));
    const auto missing = batch({{fixed}});
    EXPECT(ContainsLine(missing, "needs buf 'Skinned'") && ContainsLine(missing, "needs buf 'Indices'") &&
           ContainsLine(missing, "needs buf 'Scratch'"));
    cmd->Begin();
    const rhi::Barrier barriers[] = {rhi::Barrier::Buf(vertices, rhi::Access::None, rhi::Access::SRVCompute),
                                     rhi::Barrier::Buf(indices, rhi::Access::None, rhi::Access::SRVCompute),
                                     rhi::Barrier::Buf(scratch, rhi::Access::None, rhi::Access::UAVCompute)};
    cmd->Barriers(barriers);
    cmd->BuildBlas(a, scratch);
    EXPECT(!ContainsLine(submit(), "VALIDATION"));

    // Recording a build without submitting it leaves B unbuilt.
    auto pending = device->CreateCommandList(rhi::QueueType::Compute);
    pending->Begin();
    pending->BuildBlas(b, scratch);
    pending->End();
    EXPECT(ContainsLine(batch({{b, 0, true}}), "never built anew"));
    const auto mixed = batch({{a, 0, true}, {b, bytes}});
    EXPECT(ContainsLine(mixed, "BuildBlasBatch count 2 refits 1") && !ContainsLine(mixed, "VALIDATION"));
    const auto refits = batch({{a, 0, true}, {b, bytes, true}});
    EXPECT(ContainsLine(refits, "BuildBlasBatch count 2 refits 2") && !ContainsLine(refits, "VALIDATION"));
    EXPECT(!ContainsLine(batch({{fixed}, {b, bytes}}), "VALIDATION"));
    EXPECT(ContainsLine(batch({{fixed, 0, true}}), "BlasDesc::allowUpdate"));
    EXPECT(ContainsLine(batch({{a}, {a, bytes}}), "duplicate BLAS"));
    EXPECT(ContainsLine(batch({{a}, {b, 0}}), "invalid scratch range"));
    EXPECT(ContainsLine(batch({{a, 1}}), "invalid scratch range"));
    EXPECT(ContainsLine(batch({{a, 2 * bytes}}), "invalid scratch range"));
    EXPECT(ContainsLine(batch({{a, ~u64(0) - (rhi::kBlasScratchAlignment - 1)}}), "invalid scratch range"));
    device->WaitIdle();
    device->DestroyAccelStruct(fixed);
    device->DestroyAccelStruct(b);
    device->DestroyAccelStruct(a);
    device->DestroyBuffer(scratch);
    device->DestroyBuffer(vertices);
    device->DestroyBuffer(indices);
}

// A refit (BuildTlasFromBuffer's `refit`) changes the tree of the TLAS's last build anew: the Null device reports one
// of a TLAS that allows none (TlasDesc::allowUpdate), before any build anew, or of another number of instances.
TEST(NullDevice_TlasRefitsFollowABuildOfAsManyInstances)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    device->SetCommandCapture(true);
    const rhi::AccelStructHandle refitted = device->CreateTlas({.maxInstances = 4, .debugName = "Refitted"});
    const rhi::AccelStructHandle fixed =
        device->CreateTlas({.maxInstances = 4, .allowUpdate = false, .debugName = "Fixed"});
    const rhi::BufferHandle input =
        device->CreateBuffer({.size = 4 * rhi::kTlasInstanceBytes,
                              .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::AccelStructBuildInput,
                              .debugName = "Input"});
    const u64 scratchBytes =
        std::max(device->GetAccelStructScratchSize(refitted), device->GetAccelStructScratchSize(fixed));
    const rhi::BufferHandle scratch = device->CreateBuffer(
        {.size = std::max<u64>(scratchBytes, 256), .usage = rhi::BufferUsage::UnorderedAccess, .debugName = "Scratch"});
    bool first = true;
    const auto build = [&](rhi::AccelStructHandle tlas, u32 count, bool refit)
    {
        auto cmd = device->CreateCommandList(rhi::QueueType::Compute);
        cmd->Begin();
        if (std::exchange(first, false))
        {
            const rhi::Barrier barriers[] = {rhi::Barrier::Buf(input, rhi::Access::None, rhi::Access::SRVCompute),
                                             rhi::Barrier::Buf(scratch, rhi::Access::None, rhi::Access::UAVCompute)};
            cmd->Barriers(barriers);
        }
        cmd->BuildTlasFromBuffer(tlas, input, 0, count, scratch, refit);
        cmd->End();
        rhi::CommandList* lists[] = {cmd.get()};
        device->Submit(rhi::QueueType::Compute, lists);
        return device->TakeCapturedCommands();
    };
    EXPECT(ContainsLine(build(refitted, 4, true), "never built anew"));
    EXPECT(!ContainsLine(build(refitted, 4, false), "VALIDATION"));
    const std::vector<std::string> refit = build(refitted, 4, true);
    EXPECT(ContainsLine(refit, "BuildTlasFromBuffer tlas 'Refitted' instances 4") && ContainsLine(refit, " refit") &&
           !ContainsLine(refit, "VALIDATION"));
    EXPECT(ContainsLine(build(refitted, 3, true), "a refit of 3 instances of tlas 'Refitted', built anew with 4"));
    // A build anew of another number of instances, then refits of as many.
    EXPECT(!ContainsLine(build(refitted, 3, false), "VALIDATION"));
    EXPECT(!ContainsLine(build(refitted, 3, true), "VALIDATION"));
    EXPECT(!ContainsLine(build(fixed, 4, false), "VALIDATION"));
    EXPECT(ContainsLine(build(fixed, 4, true), "which allows none"));
    device->WaitIdle();
    device->DestroyBuffer(scratch);
    device->DestroyBuffer(input);
    device->DestroyAccelStruct(fixed);
    device->DestroyAccelStruct(refitted);
}

// The path tracer's rasterized first surface draws the clustered meshes' cut with mesh shaders: culled into
// the camera's view against last frame's depth pyramid, the rest tested against this frame's in a late
// pass; the shadow cut into the sun's cascades. Both passes cull by the clusters' own spheres, which the scene makes
// with their slots, a thread per entry their lists hold (dispatched from the counts: RasterCullArgs, RasterArgs).
TEST(Cluster_RasterDrawsTheCutInTwoPassesHeadless)
{
    // A pass's entry in a graph dump: from its line to the next pass's.
    const auto passText = [](const std::string& graph, std::string_view pass)
    {
        const size_t at = graph.find(pass);
        if (at == std::string::npos)
        {
            return std::string();
        }
        const size_t next = graph.find("\n  [", at);
        return graph.substr(at, next == std::string::npos ? std::string::npos : next - at);
    };
    renderer::SceneDesc desc = ClusteredCornellBox();
    desc.sky.physical = true; // a sun, for the shadow maps
    desc.sky.sunElevation = 60.0f;
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, std::move(desc), {.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
        renderer::Camera camera = scene.Desc().camera;
        renderer::FrameRunner runner(*device, tasks,
                                     {.width = 32, .height = 18, .captureCommands = true, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        EXPECT(runner.SetParameter("raytracing.accumulate", "0"));
        EXPECT(runner.SetParameter("raytracing.raster", "1"));
        EXPECT(runner.SetParameter("raytracing.virtualShadows", "0")); // the cascades (VirtualShadowTests.cpp: pages)
        auto render = [&]
        {
            scene.Update();
            renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
            for (const std::string& e : result.validationErrors)
            {
                std::fprintf(stderr, "  %s\n", e.c_str());
            }
            return result;
        };
        bool spheresWritten = false; // with the slots of the groups streamed in
        for (u32 frame = 0; frame < 64 && !(scene.GetClusterStats().coarseReady && frame >= 4); ++frame)
        {
            const renderer::FrameResult loading = render();
            spheresWritten =
                spheresWritten || passText(loading.graphText, "] Clusters.UpdateTables (")
                                          .find("write Clusters.SlotSpheres as UAVCompute") != std::string::npos;
        }
        EXPECT(scene.GetClusterStats().coarseReady);
        EXPECT(spheresWritten);
        camera.position.x += 0.1f; // the shadow maps follow the camera
        renderer::FrameResult result = render();
        for (const char* pass : {"] Raster.Cull (", "] Raster.CullLate ("})
        {
            EXPECT(passText(result.graphText, pass).find("read  Clusters.SlotSpheres as SRVCompute") !=
                   std::string::npos);
        }
        for (const char* pass :
             {"] Raster.CullArgs (", "] Raster.Cull (", "] Raster.Args (", "] Raster.Visibility (", "] Raster.Hzb (",
              "] Raster.CullLate (", "] Raster.ArgsLate (", "] Raster.VisibilityLate (", "] ShadowCascades.Render ("})
        {
            EXPECT(result.graphText.find(pass) != std::string::npos);
        }
        // The camera's clusters that split in halves, two thread groups each, and the others whole, from the list's two
        // ends (RasterShared.h, kRasterCounts): their own groups launched.
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'Raster.VisibilityHalves'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'Raster.VisibilityClusters'"));
        EXPECT(DispatchMeshAfter(result.commands, "Raster.VisibilityHalves") !=
               DispatchMeshAfter(result.commands, "Raster.VisibilityClusters"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'ShadowCascades.Clusters'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'Raster.Hzb'"));
        EXPECT(ContainsLine(result.commands, "DispatchMeshIndirect"));
        EXPECT(ContainsLine(result.commands, "DispatchIndirect buf 'Raster.Args'"));

        // Without occlusion culling one pass draws the camera's clusters.
        EXPECT(runner.SetParameter("raytracing.rasterOcclusion", "0"));
        result = render();
        EXPECT(result.graphText.find("] Raster.Visibility (") != std::string::npos);
        EXPECT(result.graphText.find("] Raster.Hzb (") == std::string::npos);
        EXPECT(result.graphText.find("] Raster.VisibilityLate (") == std::string::npos);
    }
    device->WaitIdle();
}
