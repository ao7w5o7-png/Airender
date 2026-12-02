// Clustered meshes (ClusterGeometry.h, ClusterScene): the builder's DAG and trees are consistent, every
// level of detail of a closed mesh is closed (no cracks between groups at different levels, nothing drawn
// twice), the cache file reads back what was written, and a scene of clustered instances streams its
// coarsest groups, builds its BLAS and TLAS on the Null backend without validation errors.

#include "TestHelpers.h"

#include "air/core/RangeAllocator.h"
#include "air/renderer/ClusterGeometry.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>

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
        const float3 c(random() * 1.8f - 0.9f, 0.13f, random() * 1.8f - 0.9f); // above the bumps
        const float angle = random() * 6.2832f;
        const float3 u(std::cos(angle) * 0.02f, 0.0f, std::sin(angle) * 0.02f);
        const float3 v(-u.z * 0.5f, 0.004f, u.x * 0.5f);
        const u32 b = u32(mesh.positions.size());
        mesh.positions.insert(mesh.positions.end(), {c - u - v, c + u - v, c + u + v, c - u + v});
        mesh.indices.insert(mesh.indices.end(), {b, b + 2, b + 1, b, b + 3, b + 2});
    }
    for (u32 i = 0; i < posts; ++i)
    {
        const float3 c(random() * 1.6f - 0.8f, 0.0f, random() * 1.6f - 0.8f);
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

// Of a closed mesh every level of detail must be closed: every directed edge matched by its reverse, once.
Cut CutAt(const renderer::ClusterGeometry& geometry, const ClusteredMesh& mesh, float threshold)
{
    Cut cut;
    std::map<std::pair<PositionKey, PositionKey>, u32> edges;
    const std::vector<float3> corners = CutTriangles(geometry, mesh, threshold);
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

TEST(Cluster_CacheReadsBackWhatWasWritten)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeGrid(40)}, {MakeSphere(3), MakeGrid(24, 1.0f)}};
    const auto geometry = Build(meshes);
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "air_cluster_test.clusters";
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
                ClusterGroup moved = a.groups[g];
                moved.geometryOffset = b.groups[g].geometryOffset;
                EXPECT(moved == b.groups[g]);
                const std::span<const u8> x = geometry->GroupGeometry(a.groups[g]);
                const std::span<const u8> y = loaded->GroupGeometry(b.groups[g]);
                EXPECT(std::equal(x.begin(), x.end(), y.begin(), y.end()));
            }
        }
    } // unmapped before it is removed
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

TEST(Cluster_SceneValidatesItsInstances)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeGrid(16)}};
    renderer::SceneDesc desc = renderer::MakeCornellBox();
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
    std::vector<std::vector<TestMesh>> meshes = {{MakeGrid(64)}, {MakeSphere(4)}};
    renderer::SceneDesc desc = renderer::MakeCornellBox();
    desc.clusterGeometry = Build(meshes);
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
    EXPECT(renderer::Validate(desc).empty());
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, std::move(desc), {.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
        EXPECT(scene.Get().framePasses != nullptr);
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18, .captureGraph = true});
        EXPECT(runner.AddFeature("pathtracer", registry.Create("pathtracer")));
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
        for (const char* pass : {"Clusters.Seed", "Clusters.Traverse", "Clusters.Scan", "Clusters.BuildBlas",
                                 "Clusters.Instances", "Clusters.BuildTlas", "Clusters.Feedback"})
        {
            EXPECT(graph.find(pass) != std::string::npos);
        }
    }
    device->WaitIdle();
}

// The path tracer's rasterized first surface draws the clustered meshes' cut with mesh shaders: culled into
// the camera's view against last frame's depth pyramid, the rest tested against this frame's in a late
// pass; the shadow cut into the sun's cascades.
TEST(Cluster_RasterDrawsTheCutInTwoPassesHeadless)
{
    std::vector<std::vector<TestMesh>> meshes = {{MakeGrid(64)}, {MakeSphere(4)}};
    renderer::SceneDesc desc = renderer::MakeCornellBox();
    desc.clusterGeometry = Build(meshes);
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
        EXPECT(runner.AddFeature("pathtracer", registry.Create("pathtracer")));
        EXPECT(runner.SetParameter("pathtracer.accumulate", "0"));
        EXPECT(runner.SetParameter("pathtracer.raster", "1"));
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
        for (u32 frame = 0; frame < 64 && !(scene.GetClusterStats().coarseReady && frame >= 4); ++frame)
        {
            render();
        }
        EXPECT(scene.GetClusterStats().coarseReady);
        camera.position.x += 0.1f; // the shadow maps follow the camera
        renderer::FrameResult result = render();
        for (const char* pass :
             {"] PathTracer.RasterCull (", "] PathTracer.RasterArgs (", "] PathTracer.Visibility (",
              "] PathTracer.RasterHzb (", "] PathTracer.RasterCullLate (", "] PathTracer.RasterArgsLate (",
              "] PathTracer.VisibilityLate (", "] PathTracer.SunShadows ("})
        {
            EXPECT(result.graphText.find(pass) != std::string::npos);
        }
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.VisibilityClusters'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.SunShadowsClusters'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.RasterHzb'"));
        EXPECT(ContainsLine(result.commands, "DispatchMeshIndirect"));

        // Without occlusion culling one pass draws the camera's clusters.
        EXPECT(runner.SetParameter("pathtracer.rasterOcclusion", "0"));
        result = render();
        EXPECT(result.graphText.find("] PathTracer.Visibility (") != std::string::npos);
        EXPECT(result.graphText.find("] PathTracer.RasterHzb (") == std::string::npos);
        EXPECT(result.graphText.find("] PathTracer.VisibilityLate (") == std::string::npos);
    }
    device->WaitIdle();
}
