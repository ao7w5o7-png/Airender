// Leaf cards' levels of detail (ClusterLeafCards.h, ClusterMeshPart::leafCards; docs/architecture.md §8.31): every
// cut of a foliage part keeps its cards' area, each level holds half the cards of the one below, the errors grow with
// coarseness and bound how far a cut lies from the cards, leaves of many triangles are thinned before they are paired,
// a closed part beside the cards keeps closed cuts, a part that is no cards is built as before, and a glTF mesh marked
// `airender.leafCards` has its cut out primitives aggregated, or every one with the import's option.

#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/SceneFiles.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>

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

// Calls `leaf` for `count` leaves 3 - 8 cm long, facing every way, in an ellipsoid of 2 x 1.5 x 2 m: a leaf's middle,
// its normal, the ways it is long and wide, its length.
template <typename Leaf> void PlaceLeaves(u32 count, u32 seed, const Leaf& leaf)
{
    auto random = [&]
    {
        seed = seed * 1664525u + 1013904223u;
        return float(seed >> 8) / float(1u << 24);
    };
    while (count > 0)
    {
        const float3 c(random() * 2.0f - 1.0f, random() * 2.0f - 1.0f, random() * 2.0f - 1.0f);
        if (hlsl::dot(c, c) > 1.0f)
        {
            continue;
        }
        float3 n(random() * 2.0f - 1.0f, random() * 2.0f - 1.0f, random() * 2.0f - 1.0f);
        if (hlsl::dot(n, n) < 0.01f || hlsl::dot(n, n) > 1.0f)
        {
            continue;
        }
        n = hlsl::normalize(n);
        const float3 u = hlsl::normalize(hlsl::cross(n, std::abs(n.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0)));
        const float length = 0.03f + 0.05f * random();
        leaf(float3(c.x * 2.0f, c.y * 1.5f + 2.0f, c.z * 2.0f), n, u, hlsl::cross(n, u), length);
        --count;
    }
}

// A crown of `count` leaf cards: quads of two triangles, half as wide as long; with a `taper`, their far ends that much
// narrower (quadrilaterals cut round their leaves, tools/blender/trees).
TestMesh MakeCrown(u32 count, u32 seed, float taper = 0.0f)
{
    TestMesh mesh;
    PlaceLeaves(count, seed,
                [&](float3 centre, float3 /*n*/, float3 u, float3 v, float length)
                {
                    const float3 du = u * (0.5f * length);
                    const float3 dv = v * (0.25f * length);
                    const float3 tip = dv * (1.0f - taper);
                    const u32 b = u32(mesh.positions.size());
                    mesh.positions.insert(mesh.positions.end(),
                                          {centre - du - dv, centre + du - tip, centre + du + tip, centre - du + dv});
                    mesh.indices.insert(mesh.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
                });
    return mesh;
}

// A crown of `count` leaves cut round their outlines: ten triangles from the stalk to the tip, arched a little.
TestMesh MakeLeaves(u32 count, u32 seed)
{
    TestMesh mesh;
    PlaceLeaves(count, seed,
                [&](float3 centre, float3 n, float3 u, float3 v, float length)
                {
                    const u32 b = u32(mesh.positions.size());
                    const auto at = [&](float along, float side)
                    {
                        const float arch = 0.08f * std::sin(3.14159265f * along);
                        const float width = 0.3f * std::sin(3.14159265f * std::pow(along, 0.8f)) * side;
                        mesh.positions.push_back(centre + (u * (along - 0.5f) + v * width + n * arch) * length);
                    };
                    at(0.0f, 0.0f);
                    for (u32 k = 1; k <= 5; ++k)
                    {
                        at(float(k) / 6.0f, -1.0f);
                        at(float(k) / 6.0f, 1.0f);
                    }
                    at(1.0f, 0.0f);
                    mesh.indices.insert(mesh.indices.end(), {b, b + 1, b + 2});
                    for (u32 k = 0; k < 4; ++k)
                    {
                        const u32 l = b + 1 + 2 * k;
                        mesh.indices.insert(mesh.indices.end(), {l, l + 2, l + 3, l, l + 3, l + 1});
                    }
                    mesh.indices.insert(mesh.indices.end(), {b + 9, b + 11, b + 10});
                });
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
        p = n * (0.3f + 0.02f * std::sin(n.x * 9.0f) * std::sin(n.y * 7.0f + 1.0f));
    }
    return mesh;
}

struct Part
{
    const TestMesh* mesh = nullptr;
    bool leafCards = false;
    float errorWeight = 1.0f;
};

std::shared_ptr<renderer::ClusterGeometry> Build(std::span<const Part> parts)
{
    return renderer::BuildClusterGeometry(1,
                                          [&](u32, std::vector<renderer::ClusterMeshPart>& out)
                                          {
                                              for (u32 p = 0; p < parts.size(); ++p)
                                              {
                                                  out.push_back({.positions = parts[p].mesh->positions,
                                                                 .indices = parts[p].mesh->indices,
                                                                 .material = p,
                                                                 .leafCards = parts[p].leafCards,
                                                                 .errorWeight = parts[p].errorWeight});
                                              }
                                              return std::string("Plant");
                                          });
}

float3 VertexPosition(std::span<const u8> geometry, const ClusterRecord& r, u32 v)
{
    gpu::ClusterVertex vertex;
    std::memcpy(&vertex, geometry.data() + r.vertexOffset + v * sizeof(vertex), sizeof(vertex));
    return vertex.position;
}

// The triangles of part `part` at object space error `threshold`, with every group resident (the rule
// ClusterTraverse.hlsl applies with the camera's projection): 3 corners each.
std::vector<float3> CutTriangles(const renderer::ClusterGeometry& geometry, const ClusteredMesh& mesh, float threshold,
                                 u32 part)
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
            if (r.part != part ||
                (r.refined != gpu::kInvalidIndex && mesh.groups[r.refined].simplified.error > threshold))
            {
                continue; // another part's, or its finer version is drawn
            }
            for (u32 t = 0; t < r.triangleCount * 3u; ++t)
            {
                corners.push_back(VertexPosition(bytes, r, bytes[r.indexOffset + t]));
            }
        }
    }
    return corners;
}

std::vector<float3> Corners(const TestMesh& mesh)
{
    std::vector<float3> corners;
    for (u32 i : mesh.indices)
    {
        corners.push_back(mesh.positions[i]);
    }
    return corners;
}

double Area(std::span<const float3> corners)
{
    double area = 0.0;
    for (size_t t = 0; t + 2 < corners.size(); t += 3)
    {
        area += 0.5 * double(hlsl::length(hlsl::cross(corners[t + 1] - corners[t], corners[t + 2] - corners[t])));
    }
    return area;
}

// Directed edges without their reverse (a crack or a hole) and used more than once (a part drawn twice).
std::pair<u64, u64> OpenAndExtraEdges(std::span<const float3> corners)
{
    using Key = std::array<u32, 3>;
    auto key = [](float3 p) { return Key{std::bit_cast<u32>(p.x), std::bit_cast<u32>(p.y), std::bit_cast<u32>(p.z)}; };
    std::map<std::pair<Key, Key>, u32> edges;
    for (size_t t = 0; t + 2 < corners.size(); t += 3)
    {
        for (u32 e = 0; e < 3; ++e)
        {
            ++edges[{key(corners[t + e]), key(corners[t + (e + 1) % 3])}];
        }
    }
    u64 open = 0;
    u64 extra = 0;
    for (const auto& [edge, count] : edges)
    {
        extra += count > 1 ? 1u : 0u;
        open += count == 1 && !edges.contains({edge.second, edge.first}) ? 1u : 0u;
    }
    return {open, extra};
}

float SegmentDistance(float3 p, float3 a, float3 b)
{
    const float3 ab = b - a;
    const float length2 = hlsl::dot(ab, ab);
    const float t = length2 > 0.0f ? std::clamp(hlsl::dot(p - a, ab) / length2, 0.0f, 1.0f) : 0.0f;
    return hlsl::length(p - (a + ab * t));
}

float TriangleDistance(float3 p, float3 a, float3 b, float3 c)
{
    const float3 n = hlsl::cross(b - a, c - a);
    const float n2 = hlsl::dot(n, n);
    if (n2 > 0.0f)
    {
        const float3 q = p - n * (hlsl::dot(p - a, n) / n2);
        if (hlsl::dot(hlsl::cross(b - a, q - a), n) >= 0.0f && hlsl::dot(hlsl::cross(c - b, q - b), n) >= 0.0f &&
            hlsl::dot(hlsl::cross(a - c, q - c), n) >= 0.0f)
        {
            return std::abs(hlsl::dot(p - a, n)) / std::sqrt(n2);
        }
    }
    return std::min({SegmentDistance(p, a, b), SegmentDistance(p, b, c), SegmentDistance(p, c, a)});
}

// Triangles binned by a grid of cells `reach` wide: the distance to the nearest within `reach`, else `reach`.
class TriangleGrid
{
public:
    TriangleGrid(std::span<const float3> corners, float reach) : mCorners(corners), mReach(reach)
    {
        for (u32 t = 0; size_t(t) * 3 + 2 < corners.size(); ++t)
        {
            const float3 lo = hlsl::min(hlsl::min(corners[t * 3], corners[t * 3 + 1]), corners[t * 3 + 2]);
            const float3 hi = hlsl::max(hlsl::max(corners[t * 3], corners[t * 3 + 1]), corners[t * 3 + 2]);
            const std::array<i64, 3> a = Cell(lo);
            const std::array<i64, 3> b = Cell(hi);
            for (i64 z = a[2]; z <= b[2]; ++z)
            {
                for (i64 y = a[1]; y <= b[1]; ++y)
                {
                    for (i64 x = a[0]; x <= b[0]; ++x)
                    {
                        mCells[Key({x, y, z})].push_back(t);
                    }
                }
            }
        }
    }

    float Nearest(float3 p) const
    {
        float best = mReach;
        const std::array<i64, 3> c = Cell(p);
        for (i64 z = c[2] - 1; z <= c[2] + 1; ++z)
        {
            for (i64 y = c[1] - 1; y <= c[1] + 1; ++y)
            {
                for (i64 x = c[0] - 1; x <= c[0] + 1; ++x)
                {
                    const auto it = mCells.find(Key({x, y, z}));
                    if (it == mCells.end())
                    {
                        continue;
                    }
                    for (u32 t : it->second)
                    {
                        best = std::min(best,
                                        TriangleDistance(p, mCorners[t * 3], mCorners[t * 3 + 1], mCorners[t * 3 + 2]));
                    }
                }
            }
        }
        return best;
    }

private:
    std::array<i64, 3> Cell(float3 p) const
    {
        return {i64(std::floor(p.x / mReach)), i64(std::floor(p.y / mReach)), i64(std::floor(p.z / mReach))};
    }
    static u64 Key(std::array<i64, 3> c)
    {
        return u64(c[0] + (1 << 20)) | u64(c[1] + (1 << 20)) << 21 | u64(c[2] + (1 << 20)) << 42;
    }
    std::span<const float3> mCorners;
    float mReach;
    std::unordered_map<u64, std::vector<u32>> mCells;
};

// The distinct errors of a part's groups that are not the coarsest, sorted.
std::vector<float> Errors(const ClusteredMesh& mesh, u32 part)
{
    std::vector<float> errors;
    for (const ClusterGroup& g : mesh.groups)
    {
        if (!g.IsCoarsest() && g.clusterCount > 0 && mesh.clusters[g.firstCluster].part == part)
        {
            errors.push_back(g.simplified.error);
        }
    }
    std::sort(errors.begin(), errors.end());
    errors.erase(std::unique(errors.begin(), errors.end()), errors.end());
    return errors;
}

// Every triangle of `cut` within `error` of the cards (`original` their corners) and every card within it of the cut
// (no slack but for rounding: an aggregate's error is measured against the cards it stands for).
void ExpectWithin(const TestMesh& cards, std::span<const float3> original, std::span<const float3> cut, float error)
{
    const float reach = error * 1.01f + 1e-5f;
    const float bound = error * 1.0001f + 1e-6f;
    const TriangleGrid toOriginal(original, reach);
    const TriangleGrid toCut(cut, reach);
    float deviation = 0.0f;
    for (size_t i = 0; i + 2 < cut.size(); i += 3)
    {
        const float3 a = cut[i];
        const float3 b = cut[i + 1];
        const float3 c = cut[i + 2];
        for (const float3& p : {a, b, c, (a + b + c) * (1.0f / 3.0f)})
        {
            deviation = std::max(deviation, toOriginal.Nearest(p));
        }
    }
    for (const float3& p : cards.positions)
    {
        deviation = std::max(deviation, toCut.Nearest(p));
    }
    EXPECT(deviation <= bound);
    if (deviation > bound)
    {
        std::fprintf(stderr, "  threshold %g: the cards moved %g (%u triangles)\n", error, deviation,
                     u32(cut.size() / 3));
    }
}

// How many pieces the triangles make, joined by corners at the same place.
u32 Pieces(std::span<const float3> corners)
{
    std::map<std::array<u32, 3>, u32> places;
    std::vector<u32> parent;
    const auto root = [&](u32 v)
    {
        while (parent[v] != v)
        {
            v = parent[v] = parent[parent[v]];
        }
        return v;
    };
    for (size_t t = 0; t + 2 < corners.size(); t += 3)
    {
        u32 first = 0;
        for (u32 k = 0; k < 3; ++k)
        {
            const float3 p = corners[t + k];
            const auto [at, added] = places.try_emplace(
                {std::bit_cast<u32>(p.x), std::bit_cast<u32>(p.y), std::bit_cast<u32>(p.z)}, u32(parent.size()));
            if (added)
            {
                parent.push_back(at->second);
            }
            first = k == 0 ? root(at->second) : first;
            parent[root(at->second)] = first;
        }
    }
    u32 pieces = 0;
    for (u32 v = 0; v < u32(parent.size()); ++v)
    {
        pieces += parent[v] == v ? 1u : 0u;
    }
    return pieces;
}

std::filesystem::path TempDir(const char* name)
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "airender-tests" / name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

} // namespace

TEST(Cluster_LeafCardsKeepTheirAreaAtEveryCut)
{
    const TestMesh crown = MakeCrown(3000, 7);
    const TestMesh trunk = MakeSphere(4);
    const std::array<Part, 2> parts = {Part{&crown, true}, Part{&trunk, false}};
    const auto geometry = Build(parts);
    EXPECT(geometry->meshes.size() == 1);
    const ClusteredMesh& mesh = geometry->meshes[0];
    EXPECT(mesh.originalTriangles == 6000u + 20u * 256u);

    // Each level holds about half the cards of the one below (an odd one out per group stays alone, and so do pairs
    // far apart beside the others).
    std::map<u32, u64> levelTriangles;
    for (const ClusterGroup& g : mesh.groups)
    {
        if (g.clusterCount > 0 && mesh.clusters[g.firstCluster].part == 0)
        {
            levelTriangles[g.depth] += g.triangleCount;
        }
    }
    EXPECT(levelTriangles.size() >= 6 && levelTriangles.begin()->second == 6000u);
    for (const auto& [depth, triangles] : levelTriangles)
    {
        if (depth > 0 && levelTriangles.at(depth - 1) >= 256u)
        {
            const double ratio = double(triangles) / double(levelTriangles.at(depth - 1));
            EXPECT(ratio >= 0.49 && ratio <= 0.6);
            if (ratio < 0.49 || ratio > 0.6)
            {
                std::fprintf(stderr, "  level %u: %g of the triangles below\n", depth, ratio);
            }
        }
    }

    // Every cut keeps the cards' area, with fewer of them the coarser; the trunk's stay closed.
    const double area = Area(Corners(crown));
    const std::vector<float> errors = Errors(mesh, 0);
    EXPECT(errors.size() >= 5);
    if (errors.size() < 5)
    {
        return;
    }
    u64 previous = ~0ull;
    for (const float t :
         {-1.0f, errors.front(), errors[errors.size() / 3], errors[errors.size() * 2 / 3], errors.back()})
    {
        const std::vector<float3> cards = CutTriangles(*geometry, mesh, t, 0);
        const double cut = Area(cards);
        EXPECT(std::abs(cut - area) <= 1e-4 * area);
        EXPECT(cards.size() / 3 <= previous);
        previous = cards.size() / 3;
        if (std::abs(cut - area) > 1e-4 * area)
        {
            std::fprintf(stderr, "  threshold %g: area %g of %g\n", t, cut, area);
        }
    }
    EXPECT(previous <= 6000u / 16u);
    for (const float t : Errors(mesh, 1))
    {
        const auto [open, extra] = OpenAndExtraEdges(CutTriangles(*geometry, mesh, t, 1));
        EXPECT(open == 0 && extra == 0);
    }
}

// Cards cut round their leaves, quadrilaterals narrower at one end (tools/blender/trees): aggregated as the rectangles
// are, every cut keeps their area, every card its two triangles and every cluster whole cards.
TEST(Cluster_LeafCardQuadsKeepTheirArea)
{
    const TestMesh crown = MakeCrown(3000, 11, 0.5f);
    const std::array<Part, 1> parts = {Part{&crown, true}};
    const auto geometry = Build(parts);
    EXPECT(geometry->meshes.size() == 1);
    const ClusteredMesh& mesh = geometry->meshes[0];
    EXPECT(mesh.originalTriangles == 6000u);
    for (const ClusterRecord& r : mesh.clusters)
    {
        EXPECT(r.triangleCount % 2 == 0);
    }
    const double area = Area(Corners(crown));
    const std::vector<float> errors = Errors(mesh, 0);
    EXPECT(errors.size() >= 5);
    if (errors.size() < 5)
    {
        return;
    }
    u64 previous = ~0ull;
    for (const float t :
         {-1.0f, errors.front(), errors[errors.size() / 3], errors[errors.size() * 2 / 3], errors.back()})
    {
        const std::vector<float3> cut = CutTriangles(*geometry, mesh, t, 0);
        const double cutArea = Area(cut);
        const u64 triangles = cut.size() / 3;
        EXPECT(std::abs(cutArea - area) <= 1e-4 * area);
        EXPECT(triangles % 2 == 0 && triangles <= previous);
        previous = triangles;
        if (std::abs(cutArea - area) > 1e-4 * area)
        {
            std::fprintf(stderr, "  threshold %g: area %g of %g\n", t, cutArea, area);
        }
    }
    EXPECT(previous <= 6000u / 16u);
}

// Leaf cards with texture coordinates (a textured, cut out part): every level's cards keep the coordinates of the cards
// they grew from, the leaf's texture moving and scaling with its card (a card of 16 x 16 tiles of an atlas each).
TEST(Cluster_LeafCardsKeepTheirTextureCoordinates)
{
    const TestMesh crown = MakeCrown(2000, 11);
    std::vector<hlsl::float2> uvs(crown.positions.size());
    for (u32 v = 0; v < u32(uvs.size()); ++v)
    {
        const u32 tile = (v / 4u) % 256u; // MakeCrown: four corners a card, counter-clockwise
        const u32 corner = v % 4u;
        const u32 column = tile % 16u + (corner == 1u || corner == 2u ? 1u : 0u);
        const u32 row = tile / 16u + (corner >= 2u ? 1u : 0u);
        uvs[v] = hlsl::float2(float(column) / 16.0f, float(row) / 16.0f);
    }
    const auto geometry = renderer::BuildClusterGeometry(
        1,
        [&](u32, std::vector<renderer::ClusterMeshPart>& out)
        {
            out.push_back({.positions = crown.positions, .uvs = uvs, .indices = crown.indices, .leafCards = true});
            return std::string("Crown");
        });
    const ClusteredMesh& mesh = geometry->meshes[0];
    u32 aggregated = 0;
    u32 strays = 0;
    for (const ClusterGroup& g : mesh.groups)
    {
        const std::span<const u8> bytes = geometry->GroupGeometry(g);
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            EXPECT(r.HasUvs());
            if (!r.HasUvs())
            {
                continue;
            }
            gpu::ClusterUvRange range;
            std::memcpy(&range, bytes.data() + r.UvOffset(), sizeof(range));
            for (u32 t = 0; t < r.triangleCount; ++t)
            {
                // Its corners lie on the corners of one tile.
                hlsl::float2 lo(1e9f, 1e9f);
                hlsl::float2 hi(-1e9f, -1e9f);
                bool onCorners = true;
                for (u32 k = 0; k < 3u; ++k)
                {
                    const u32 corner = bytes[r.indexOffset + t * 3u + k];
                    u32 packed = 0;
                    std::memcpy(&packed, bytes.data() + r.UvOffset() + sizeof(range) + corner * 4u, 4);
                    const hlsl::float2 uv = gpu::ClusterDecodeUv(range, packed) * 16.0f;
                    const hlsl::float2 nearest(std::round(uv.x), std::round(uv.y));
                    onCorners = onCorners && std::abs(uv.x - nearest.x) < 0.01f && std::abs(uv.y - nearest.y) < 0.01f;
                    lo = hlsl::float2(std::min(lo.x, nearest.x), std::min(lo.y, nearest.y));
                    hi = hlsl::float2(std::max(hi.x, nearest.x), std::max(hi.y, nearest.y));
                }
                const bool oneTile = hi.x - lo.x == 1.0f && hi.y - lo.y == 1.0f;
                strays += onCorners && oneTile ? 0u : 1u;
            }
            aggregated += g.depth > 0 ? r.triangleCount : 0u;
        }
    }
    EXPECT(aggregated > 0);
    EXPECT(strays == 0);
    if (strays != 0)
    {
        std::fprintf(stderr, "  %u corners off their card's tile\n", strays);
    }
}

TEST(Cluster_LeafCardErrorsBoundWhatTheAggregatesMove)
{
    const TestMesh crown = MakeCrown(3000, 11);
    const std::array<Part, 1> parts = {Part{&crown, true}};
    const auto geometry = Build(parts);
    const ClusteredMesh& mesh = geometry->meshes[0];

    // What replaces a group is never finer than it, and the trees bound their groups' errors.
    for (u32 g = 0; g < mesh.groups.size(); ++g)
    {
        const ClusterGroup& group = mesh.groups[g];
        for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            EXPECT(r.triangleCount > 0 && r.triangleCount <= gpu::kClusterMaxTriangles && r.triangleCount % 2 == 0);
            if (r.refined == gpu::kInvalidIndex)
            {
                EXPECT(group.depth == 0);
                continue;
            }
            const ClusterGroup& refined = mesh.groups[r.refined];
            EXPECT(refined.depth < group.depth && !refined.IsCoarsest());
            EXPECT(group.simplified.error >= refined.simplified.error);
            const auto first = mesh.parents.begin() + refined.firstParent;
            EXPECT(std::find(first, first + refined.parentCount, g) != first + refined.parentCount);
        }
    }
    for (const renderer::ClusterNode& node : mesh.nodes)
    {
        for (u32 c = node.childOffset; c < node.childOffset + node.childCount; ++c)
        {
            EXPECT(mesh.nodes[c].bounds.error <= node.bounds.error);
        }
    }

    // A cut at an error lies no further than it from the cards, both ways: every card is near an aggregate of the
    // cut and every aggregate near the cards (no slack: an aggregate's error is measured against the cards it stands
    // for, not against the level below).
    const std::vector<float3> original = Corners(crown);
    const std::vector<float> errors = Errors(mesh, 0);
    EXPECT(errors.size() >= 5);
    if (errors.size() < 5)
    {
        return;
    }
    for (const size_t k : {size_t(0), errors.size() / 2, errors.size() - 1})
    {
        ExpectWithin(crown, original, CutTriangles(*geometry, mesh, errors[k], 0), errors[k]);
    }
}

// Leaves cut round their outlines, ten triangles each: the first levels keep every leaf, each with about half its
// triangles and grown back to its area, as long as that moves less than pairing them does; then they pair. Every cut
// keeps their area and lies no further from them than its error.
TEST(Cluster_LeavesAreThinnedBeforeTheyPair)
{
    constexpr u32 kLeaves = 1500;
    const TestMesh crown = MakeLeaves(kLeaves, 21);
    const std::array<Part, 1> parts = {Part{&crown, true}};
    const auto geometry = Build(parts);
    const ClusteredMesh& mesh = geometry->meshes[0];
    EXPECT(mesh.originalTriangles == kLeaves * 10u);
    std::vector<float3> thinned; // what replaces the groups of the leaves themselves
    for (const ClusterGroup& g : mesh.groups)
    {
        const std::span<const u8> bytes = geometry->GroupGeometry(g);
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            if (r.refined == gpu::kInvalidIndex || mesh.groups[r.refined].depth != 0)
            {
                continue;
            }
            for (u32 t = 0; t < r.triangleCount * 3u; ++t)
            {
                thinned.push_back(VertexPosition(bytes, r, bytes[r.indexOffset + t]));
            }
        }
    }
    EXPECT(Pieces(thinned) == kLeaves);
    EXPECT(thinned.size() / 3 >= kLeaves * 4u && thinned.size() / 3 <= kLeaves * 7u);

    const std::vector<float3> original = Corners(crown);
    const double area = Area(original);
    const std::vector<float> errors = Errors(mesh, 0);
    EXPECT(errors.size() >= 5);
    if (errors.size() < 5)
    {
        return;
    }
    size_t previous = ~size_t(0);
    for (const size_t k : {size_t(0), errors.size() / 3, errors.size() * 2 / 3, errors.size() - 1})
    {
        const std::vector<float3> cut = CutTriangles(*geometry, mesh, errors[k], 0);
        EXPECT(std::abs(Area(cut) - area) <= 1e-3 * area);
        EXPECT(cut.size() <= previous);
        previous = cut.size();
        ExpectWithin(crown, original, cut, errors[k]);
    }
    EXPECT(Pieces(CutTriangles(*geometry, mesh, errors.back(), 0)) < kLeaves / 4u); // paired in the end
    EXPECT(previous / 3 <= kLeaves * 10u / 32u);
}

// Cards that are four vertices and two triangles each, in a row, have the levels they always had, and their caches the
// names; any others' caches say by which rules their levels were built.
TEST(Cluster_LeafLevelsVersionLeavesPlainQuadsAlone)
{
    std::vector<float3> positions;
    std::vector<u32> quads;
    for (u32 q = 0; q < 5; ++q)
    {
        const float x = 2.0f * float(q);
        positions.insert(positions.end(), {{x, 0, 0}, {x + 1, 0, 0}, {x + 1, 1, 0}, {x, 1, 0}});
        quads.insert(quads.end(), {4 * q, 4 * q + 1, 4 * q + 2, 4 * q, 4 * q + 2, 4 * q + 3});
    }
    EXPECT(renderer::LeafLevelsVersion(positions, quads) == 0);
    std::vector<u32> shared = quads; // the second card on the first one's edge
    shared[6] = 3;
    EXPECT(renderer::LeafLevelsVersion(positions, shared) == renderer::kLeafLevelsVersion);
    positions[4] = positions[1]; // or a vertex of its own in the same place
    EXPECT(renderer::LeafLevelsVersion(positions, quads) == renderer::kLeafLevelsVersion);
}

// A part marked as cards whose pieces are no cards (one closed surface) is built as if unmarked.
TEST(Cluster_LeafCardsOnlyWhereThePiecesAreCards)
{
    const TestMesh sphere = MakeSphere(4);
    const std::array<Part, 1> marked = {Part{&sphere, true}};
    const std::array<Part, 1> plain = {Part{&sphere, false}};
    const auto a = Build(marked);
    const auto b = Build(plain);
    const ClusteredMesh& ma = a->meshes[0];
    const ClusteredMesh& mb = b->meshes[0];
    EXPECT(ma.groups == mb.groups && ma.clusters == mb.clusters && ma.parents == mb.parents && ma.nodes == mb.nodes);
    bool same = ma.groups.size() == mb.groups.size();
    for (size_t g = 0; same && g < ma.groups.size(); ++g)
    {
        const std::span<const u8> ga = a->GroupGeometry(ma.groups[g]);
        const std::span<const u8> gb = b->GroupGeometry(mb.groups[g]);
        same = ga.size() == gb.size() && std::equal(ga.begin(), ga.end(), gb.begin());
    }
    EXPECT(same);
}

// The raster draws a cluster that splits in halves (gpu::kClusterHalves, which ClusterUpdate.hlsl sets) by two mesh
// shader thread groups of half the outputs (RasterClusterHalves.hlsl, docs/architecture.md §8.23): its first 64
// triangles within its first 128 vertices, the others within its last 128. Leaf cards split so at every level (a card's
// two triangles use its own four vertices, numbered in the order of their first use), as do a closed part's clusters
// of at most 128 vertices.
TEST(Cluster_LeafCardClustersSplitInHalves)
{
    EXPECT(gpu::ClusterTriangleInHalf(100, 0, 64, 127, 128));
    EXPECT(gpu::ClusterTriangleInHalf(63, 0, 1, 127, 256) && !gpu::ClusterTriangleInHalf(63, 0, 1, 128, 256));
    EXPECT(gpu::ClusterTriangleInHalf(64, 128, 200, 255, 256) && !gpu::ClusterTriangleInHalf(64, 127, 200, 255, 256));
    EXPECT(gpu::ClusterHalfFirstVertex(200, 0) == 0 && gpu::ClusterHalfFirstVertex(200, 1) == 72);
    EXPECT(gpu::ClusterTriangleInHalf(64, 72, 100, 199, 200) && !gpu::ClusterTriangleInHalf(64, 71, 100, 199, 200));

    const TestMesh crown = MakeCrown(3000, 7);
    const TestMesh sphere = MakeSphere(4);
    const std::array<Part, 2> parts = {Part{&crown, true}, Part{&sphere, false}};
    const auto geometry = Build(parts);
    const ClusteredMesh& mesh = geometry->meshes[0];
    std::array<u32, 2> clusters = {}; // per part
    std::array<u32, 2> halves = {};
    for (const ClusterGroup& g : mesh.groups)
    {
        const std::span<const u8> bytes = geometry->GroupGeometry(g);
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const ClusterRecord& r = mesh.clusters[c];
            bool split = true;
            for (u32 t = 0; t < r.triangleCount; ++t)
            {
                const u8* corners = bytes.data() + r.indexOffset + t * 3u;
                split = split && gpu::ClusterTriangleInHalf(t, corners[0], corners[1], corners[2], r.vertexCount);
            }
            clusters[r.part] += 1;
            halves[r.part] += split ? 1 : 0;
        }
    }
    std::fprintf(stderr, "  clusters that split in halves: cards %u of %u, closed part %u of %u\n", halves[0],
                 clusters[0], halves[1], clusters[1]);
    EXPECT(clusters[0] > 0 && halves[0] == clusters[0]);
    EXPECT(clusters[1] > 0 && halves[1] == clusters[1]);
}

// A part's error weight (ClusterMeshPart::errorWeight, the vegetation's leaves and bark) scales what its groups' cut
// takes their measured errors for, and nothing else: the same clusters, geometry and trees, every error but the
// coarsest groups' times the weight, so a group's error stays at least its sources' and the other parts keep theirs.
TEST(Cluster_PartErrorWeightsScaleTheirCut)
{
    const TestMesh crown = MakeCrown(6000, 3);
    const TestMesh sphere = MakeSphere(5);
    const std::array<Part, 2> plain = {Part{&crown, true}, Part{&sphere, false}};
    const std::array<Part, 2> weighed = {Part{&crown, true, 0.35f}, Part{&sphere, false, 0.5f}};
    const auto a = Build(plain);
    const auto b = Build(weighed);
    const ClusteredMesh& ma = a->meshes[0];
    const ClusteredMesh& mb = b->meshes[0];
    EXPECT(ma.groups.size() == mb.groups.size() && ma.clusters == mb.clusters && ma.parents == mb.parents);
    EXPECT(ma.nodes.size() == mb.nodes.size());
    if (ma.groups.size() != mb.groups.size() || ma.nodes.size() != mb.nodes.size())
    {
        return;
    }
    const float weights[2] = {0.35f, 0.5f};
    u32 scaled = 0;
    bool errorsScaled = true;
    bool sameGeometry = true;
    for (size_t g = 0; g < ma.groups.size(); ++g)
    {
        const ClusterGroup& ga = ma.groups[g];
        const ClusterGroup& gb = mb.groups[g];
        const float weight = ga.clusterCount > 0 ? weights[ma.clusters[ga.firstCluster].part] : 1.0f;
        const float expected =
            ga.simplified.error < renderer::kTerminalError ? ga.simplified.error * weight : ga.simplified.error;
        errorsScaled = errorsScaled && std::abs(gb.simplified.error - expected) <= 1e-6f * std::max(expected, 1e-3f);
        scaled += ga.simplified.error < renderer::kTerminalError && ga.simplified.error > 0.0f ? 1 : 0;
        const std::span<const u8> bytesA = a->GroupGeometry(ga);
        const std::span<const u8> bytesB = b->GroupGeometry(gb);
        sameGeometry = sameGeometry && bytesA.size() == bytesB.size() &&
                       std::equal(bytesA.begin(), bytesA.end(), bytesB.begin()) &&
                       ga.simplified.center == gb.simplified.center && ga.simplified.radius == gb.simplified.radius;
    }
    EXPECT(errorsScaled);
    EXPECT(sameGeometry);
    EXPECT(scaled > 20);
    // What replaces a group is never finer than it, weighed or not.
    bool monotonic = true;
    for (const ClusterGroup& g : mb.groups)
    {
        for (u32 c = g.firstCluster; c < g.firstCluster + g.clusterCount; ++c)
        {
            const u32 refined = mb.clusters[c].refined;
            monotonic = monotonic && (refined == air::gpu::kInvalidIndex ||
                                      g.simplified.error >= mb.groups[refined].simplified.error);
        }
    }
    EXPECT(monotonic);
    // The trees take the weighed errors: a leaf's is its group's, an internal node's the most of its children's.
    bool nodesWeighed = true;
    for (size_t n = 0; n < ma.nodes.size(); ++n)
    {
        const renderer::ClusterNode& na = ma.nodes[n];
        const renderer::ClusterNode& nb = mb.nodes[n];
        nodesWeighed = nodesWeighed && na.group == nb.group && na.childOffset == nb.childOffset &&
                       na.childCount == nb.childCount && nb.bounds.error <= na.bounds.error;
        float expected = 0.0f;
        if (nb.group != air::gpu::kInvalidIndex)
        {
            expected = mb.groups[nb.group].simplified.error;
        }
        for (u32 c = 0; c < nb.childCount; ++c)
        {
            expected = std::max(expected, mb.nodes[nb.childOffset + c].bounds.error);
        }
        nodesWeighed = nodesWeighed && nb.bounds.error == expected;
    }
    EXPECT(nodesWeighed);
    std::printf("  %u groups' errors weighed, %zu nodes\n", scaled, mb.nodes.size());
}

// A glTF mesh whose extras mark it (`airender.leafCards`) has its cut out primitives built as cards; an unmarked
// mesh's are simplified as other triangles, unless the import's option takes them all.
TEST(Cluster_LeafCardsFromGltfExtras)
{
    if (!renderer::ModelFilesAvailable())
    {
        return;
    }
    const TestMesh tree = MakeCrown(600, 3);
    const TestMesh bush = MakeCrown(600, 5);
    std::vector<u8> bin;
    auto put = [&](const void* data, size_t size)
    {
        const u8* p = static_cast<const u8*>(data);
        bin.insert(bin.end(), p, p + size);
    };
    std::string views;
    std::string accessors;
    for (const TestMesh* m : {&tree, &bush})
    {
        const size_t positions = bin.size();
        put(m->positions.data(), m->positions.size() * sizeof(float3));
        const size_t indices = bin.size();
        put(m->indices.data(), m->indices.size() * sizeof(u32));
        float3 lo(1e30f);
        float3 hi(-1e30f);
        for (const float3& p : m->positions)
        {
            lo = hlsl::min(lo, p);
            hi = hlsl::max(hi, p);
        }
        const size_t view = views.empty() ? 0 : 2;
        views += std::format(R"({}{{"buffer": 0, "byteOffset": {}, "byteLength": {}}}, )"
                             R"({{"buffer": 0, "byteOffset": {}, "byteLength": {}}})",
                             views.empty() ? "" : ", ", positions, indices - positions, indices, bin.size() - indices);
        accessors += std::format(R"({}{{"bufferView": {}, "componentType": 5126, "count": {}, "type": "VEC3", )"
                                 R"("min": [{}, {}, {}], "max": [{}, {}, {}]}}, )"
                                 R"({{"bufferView": {}, "componentType": 5125, "count": {}, "type": "SCALAR"}})",
                                 accessors.empty() ? "" : ", ", view, m->positions.size(), lo.x, lo.y, lo.z, hi.x, hi.y,
                                 hi.z, view + 1, m->indices.size());
    }
    const std::string json = std::format(R"({{
  "asset": {{"version": "2.0"}},
  "scene": 0,
  "scenes": [{{"nodes": [0, 1]}}],
  "nodes": [{{"mesh": 0}}, {{"mesh": 1, "translation": [5, 0, 0]}}],
  "meshes": [
    {{"name": "Tree", "extras": {{"airender": {{"leafCards": true}}}},
     "primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0}}]}},
    {{"name": "Bush", "primitives": [{{"attributes": {{"POSITION": 2}}, "indices": 3, "material": 0}}]}}],
  "materials": [{{"name": "Leaves", "alphaMode": "MASK", "alphaCutoff": 0.5}}],
  "accessors": [{}],
  "bufferViews": [{}],
  "buffers": [{{"byteLength": {}, "uri": "cards.bin"}}]
}})",
                                         accessors, views, bin.size());
    const std::filesystem::path dir = TempDir("leaf_cards");
    std::ofstream(dir / "cards.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    std::ofstream(dir / "cards.gltf") << json;
    renderer::SceneDesc scene;
    renderer::ClusterImportOptions options;
    options.cache = dir / "cards.clusters";
    std::string error;
    const std::optional<renderer::ImportedClusters> imported =
        renderer::ImportClusteredModel(scene, dir / "cards.gltf", options, &error);
    EXPECT(imported.has_value() && scene.clusterGeometry && scene.clusterGeometry->meshes.size() == 2);
    if (!imported || !scene.clusterGeometry || scene.clusterGeometry->meshes.size() != 2)
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
        return;
    }
    // Each as the builder makes it with and without the mark.
    const auto expectBuilt = [&](const renderer::ClusterGeometry& from, bool bushToo)
    {
        const std::array<std::pair<const TestMesh*, bool>, 2> expected = {{{&tree, true}, {&bush, bushToo}}};
        for (u32 m = 0; m < 2; ++m)
        {
            const std::array<Part, 1> parts = {Part{expected[m].first, expected[m].second}};
            const auto built = Build(parts);
            const ClusteredMesh& a = from.meshes[m];
            const ClusteredMesh& b = built->meshes[0];
            bool same = a.groups.size() == b.groups.size() && a.clusters.size() == b.clusters.size();
            for (size_t g = 0; same && g < a.groups.size(); ++g)
            {
                same = a.groups[g].depth == b.groups[g].depth &&
                       a.groups[g].triangleCount == b.groups[g].triangleCount &&
                       a.groups[g].simplified == b.groups[g].simplified;
            }
            EXPECT(same);
        }
    };
    expectBuilt(*scene.clusterGeometry, false);
    // The cards keep their area at the coarsest cut.
    const ClusteredMesh& cards = scene.clusterGeometry->meshes[0];
    const std::vector<float> errors = Errors(cards, 0);
    EXPECT(!errors.empty());
    if (!errors.empty())
    {
        const double area = Area(Corners(tree));
        EXPECT(std::abs(Area(CutTriangles(*scene.clusterGeometry, cards, errors.back(), 0)) - area) <= 1e-4 * area);
    }
    // With the option every cut out part is: the cache written without it does not do. (The scene that streams from it
    // is gone first: an open file is not replaced everywhere.)
    scene = {};
    renderer::SceneDesc all;
    options.leafCards = true;
    EXPECT(renderer::ImportClusteredModel(all, dir / "cards.gltf", options, &error).has_value());
    EXPECT(all.clusterGeometry && all.clusterGeometry->meshes.size() == 2);
    if (all.clusterGeometry && all.clusterGeometry->meshes.size() == 2)
    {
        expectBuilt(*all.clusterGeometry, true);
    }
    else
    {
        std::fprintf(stderr, "  %s\n", error.c_str());
    }
}
