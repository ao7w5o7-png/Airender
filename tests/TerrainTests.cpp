// Terrain from heightfields (docs/architecture.md §8.30): the templates tile a node and stitch to coarser neighbours,
// node errors bound what a node's triangles move and never shrink up the tree, every cut is restricted and closed
// (neighbouring clusters share their edges' vertices bit for bit, made from the pages as the GPU makes them), the
// procedural world is the same in any window of it and on every platform (hashes of its heights and layers), the
// erosion leaves no pits and keeps its bounds and slopes, the ground queries follow the surface, the template
// operations are validated on the Null device, and a terrain shares the clustered meshes' memory-driven scale.

#include "TestHelpers.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/TerrainErosion.h"
#include "air/rhi/RHIDevice.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace air;
using namespace air::hlsl;
using namespace airtest;

namespace
{

constexpr u32 kGrid = gpu::kTerrainGrid;

// A small piece of the procedural world: 8 << levels quads a side, without textures (by default on the range's north
// face: gullies and spurs).
std::shared_ptr<const renderer::Terrain> SmallTerrain(u32 levels, u32 x = 3072, u32 z = 5056)
{
    renderer::ProceduralTerrain desc;
    desc.windowX = x;
    desc.windowZ = z;
    desc.windowQuads = kGrid << levels;
    desc.textureSize = 0;
    return renderer::MakeProceduralTerrain(desc);
}

// A view from `eye` looking along `forward`: an error of a pixel of 1080 at a vertical field of view of 1 radian.
gpu::ClusterTraversalConstants View(float3 eye, float3 forward, float pixels = 1.0f)
{
    gpu::ClusterTraversalConstants view{};
    view.cameraPosition = eye;
    view.viewForward = normalize(forward);
    view.errorScale = 1080.0f / (2.0f * std::tan(0.5f) * pixels);
    view.offscreenScale = 4.0f;
    view.viewCos = std::cos(1.1f);
    view.viewSin = std::sin(1.1f);
    view.zNear = 0.01f;
    return view;
}

i64 Cross(i64 ax, i64 az, i64 bx, i64 bz)
{
    return ax * bz - az * bx;
}

// The vertices of a cut node as TerrainVertices.hlsl makes them: from its page of its level's mip.
std::vector<float3> NodeVertices(const renderer::Terrain& t, const renderer::TerrainNode& n,
                                 std::map<u64, std::vector<u16>>& pages)
{
    const u32 px = n.x / 16;
    const u32 pz = n.z / 16;
    const u64 key = u64(n.level) | u64(px) << 8 | u64(pz) << 32;
    std::vector<u16>& page = pages[key];
    if (page.empty())
    {
        page.resize(gpu::kTerrainPageBytes / 2);
        t.FillPage(n.level, px, pz, page.data());
    }
    const renderer::Terrain::Desc& d = t.GetDesc();
    std::vector<float3> out;
    for (u32 j = 0; j <= kGrid; ++j)
    {
        for (u32 i = 0; i <= kGrid; ++i)
        {
            const u32 lx = (n.x % 16) * kGrid + i;
            const u32 lz = (n.z % 16) * kGrid + j;
            const u32 value = page[size_t(lz + 1) * gpu::kTerrainPagePitch + lx + 1];
            out.push_back(gpu::TerrainSamplePosition(d.originX, d.originZ, d.spacing, d.heightBase, d.heightStep,
                                                     t.NodeSampleX(n, i), t.NodeSampleZ(n, j), value,
                                                     page[gpu::kTerrainPageSide]));
        }
    }
    return out;
}

// A segment's ends as bits, the lower end first.
using Segment = std::array<u32, 6>;
Segment MakeSegment(float3 a, float3 b)
{
    if (b.x < a.x || (b.x == a.x && b.z < a.z))
    {
        std::swap(a, b);
    }
    Segment s;
    const float v[6] = {a.x, a.y, a.z, b.x, b.y, b.z};
    std::memcpy(s.data(), v, sizeof(v));
    return s;
}

// The edges of a node's triangles on side `side` (0 west, 1 east, 2 south, 3 north).
std::set<Segment> SideEdges(const std::vector<float3>& vertices, u32 mask, u32 side)
{
    const auto on = [&](u32 v)
    {
        const u32 i = v % (kGrid + 1);
        const u32 j = v / (kGrid + 1);
        return side == 0 ? i == 0 : side == 1 ? i == kGrid : side == 2 ? j == 0 : j == kGrid;
    };
    static const std::vector<std::vector<u8>> templates = []
    {
        std::vector<std::vector<u8>> all;
        for (u32 m = 0; m < gpu::kTerrainTemplates; ++m)
        {
            all.push_back(renderer::TerrainTemplateTriangles(m));
        }
        return all;
    }();
    std::set<Segment> out;
    const std::vector<u8>& triangles = templates[mask];
    for (size_t t = 0; t < triangles.size(); t += 3)
    {
        for (u32 e = 0; e < 3; ++e)
        {
            const u8 a = triangles[t + e];
            const u8 b = triangles[t + (e + 1) % 3];
            if (on(a) && on(b))
            {
                out.insert(MakeSegment(vertices[a], vertices[b]));
            }
        }
    }
    return out;
}

} // namespace

TEST(Terrain_TemplatesTileTheNodeAndStitch)
{
    for (u32 mask = 0; mask < gpu::kTerrainTemplates; ++mask)
    {
        const std::vector<u8> triangles = renderer::TerrainTemplateTriangles(mask);
        EXPECT(triangles.size() == size_t(128 - 4 * std::popcount(mask)) * 3);
        EXPECT(triangles.size() <= size_t(gpu::kTerrainTemplateBytes));
        i64 area = 0;
        std::set<u8> used;
        std::map<std::pair<u8, u8>, int> edges;
        for (size_t t = 0; t < triangles.size(); t += 3)
        {
            const u8 a = triangles[t];
            const u8 b = triangles[t + 1];
            const u8 c = triangles[t + 2];
            // Counter-clockwise seen from above: cross(b - a, c - a).y > 0 with x = i and z = j.
            const i64 up = Cross(i64(c % 9) - a % 9, i64(c / 9) - a / 9, i64(b % 9) - a % 9, i64(b / 9) - a / 9);
            EXPECT(up > 0);
            area += up;
            used.insert({a, b, c});
            for (u32 e = 0; e < 3; ++e)
            {
                const u8 p = triangles[t + e];
                const u8 q = triangles[t + (e + 1) % 3];
                edges[{std::min(p, q), std::max(p, q)}] += 1;
            }
        }
        EXPECT(area == i64(kGrid * kGrid) * 2); // twice the 64 quads' area: they tile the node
        EXPECT(used.size() == size_t(81 - 4 * std::popcount(mask)));
        // A stitched side leaves out its odd vertices.
        for (u32 side = 0; side < 4; ++side)
        {
            for (u32 t = 1; t < kGrid; t += 2)
            {
                const u32 i = side < 2 ? (side == 0 ? 0 : kGrid) : t;
                const u32 j = side < 2 ? t : (side == 2 ? 0 : kGrid);
                EXPECT(used.contains(u8(i + 9 * j)) == !((mask >> side) & 1u));
            }
        }
        // Closed inside: every edge off the border is shared by two triangles, every border edge belongs to one.
        for (const auto& [edge, count] : edges)
        {
            const u32 ia = edge.first % 9;
            const u32 ja = edge.first / 9;
            const u32 ib = edge.second % 9;
            const u32 jb = edge.second / 9;
            const bool alongBorder = (ia == ib && (ia == 0 || ia == kGrid)) || (ja == jb && (ja == 0 || ja == kGrid));
            EXPECT(count == (alongBorder ? 1 : 2));
        }
    }
}

TEST(Terrain_NodeErrorsAreMonotoneAndBoundTheSurface)
{
    const std::shared_ptr<const renderer::Terrain> terrain = SmallTerrain(4);
    const renderer::Terrain& t = *terrain;
    EXPECT(t.MaxHeight() > t.MinHeight());
    for (u32 level = 1; level <= t.Levels(); ++level)
    {
        for (u32 z = 0; z < t.NodesPerSide(level); ++z)
        {
            for (u32 x = 0; x < t.NodesPerSide(level); ++x)
            {
                const float error = t.NodeError(level, x, z);
                const renderer::TerrainNodeBounds b = t.NodeBounds(level, x, z);
                for (u32 c = 0; c < 4; ++c)
                {
                    const u32 cx = x * 2 + (c & 1);
                    const u32 cz = z * 2 + (c >> 1);
                    EXPECT(t.NodeError(level - 1, cx, cz) <= error); // monotone up the tree
                    // The spheres nest.
                    const renderer::TerrainNodeBounds cb = t.NodeBounds(level - 1, cx, cz);
                    EXPECT(length(cb.center - b.center) + cb.radius <= b.radius * 1.0001f);
                }
                // The error bounds every template's distance from the full-resolution samples.
                for (u32 mask : {0u, 5u, 10u, 15u})
                {
                    const renderer::TerrainNode n{level, x, z, mask};
                    const std::vector<u8> triangles = renderer::TerrainTemplateTriangles(mask);
                    for (size_t k = 0; k < triangles.size(); k += 3)
                    {
                        double px[3];
                        double pz[3];
                        double ph[3];
                        for (u32 v = 0; v < 3; ++v)
                        {
                            const u32 sx = t.NodeSampleX(n, triangles[k + v] % 9);
                            const u32 sz = t.NodeSampleZ(n, triangles[k + v] / 9);
                            px[v] = sx;
                            pz[v] = sz;
                            ph[v] = t.SampleHeight(sx, sz);
                        }
                        const double area = (px[1] - px[0]) * (pz[2] - pz[0]) - (pz[1] - pz[0]) * (px[2] - px[0]);
                        const u32 x0 = u32(std::min({px[0], px[1], px[2]}));
                        const u32 x1 = u32(std::max({px[0], px[1], px[2]}));
                        const u32 z0 = u32(std::min({pz[0], pz[1], pz[2]}));
                        const u32 z1 = u32(std::max({pz[0], pz[1], pz[2]}));
                        for (u32 sz = z0; sz <= z1; ++sz)
                        {
                            for (u32 sx = x0; sx <= x1; ++sx)
                            {
                                const double w0 = ((px[1] - sx) * (pz[2] - sz) - (pz[1] - sz) * (px[2] - sx)) / area;
                                const double w1 = ((px[2] - sx) * (pz[0] - sz) - (pz[2] - sz) * (px[0] - sx)) / area;
                                const double w2 = 1.0 - w0 - w1;
                                if (w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9)
                                {
                                    continue;
                                }
                                const double surface = w0 * ph[0] + w1 * ph[1] + w2 * ph[2];
                                EXPECT(std::abs(t.SampleHeight(sx, sz) - surface) <= error + 1e-3);
                            }
                        }
                    }
                }
            }
        }
    }
    // Level 0 is the heightfield itself.
    EXPECT(t.NodeError(0, 3, 5) == 0.0f);
}

TEST(Terrain_CutsAreRestrictedAndWatertight)
{
    const std::shared_ptr<const renderer::Terrain> terrain = SmallTerrain(6);
    const renderer::Terrain& t = *terrain;
    const float size = t.Size();
    const float3 corner(t.GetDesc().originX, 0.0f, t.GetDesc().originZ);
    struct Eye
    {
        float3 at;
        float3 forward;
        float pixels;
    };
    const Eye eyes[] = {
        {corner + float3(0.3f * size, t.HeightAt(corner.x + 0.3f * size, corner.z + 0.4f * size) + 2.0f, 0.4f * size),
         float3(1.0f, -0.1f, 0.3f), 1.0f},
        {corner + float3(0.5f * size, t.MaxHeight() + 50.0f, 0.5f * size), float3(0.0f, -1.0f, 0.2f), 0.5f},
        {corner + float3(-0.2f * size, t.MaxHeight() + 5.0f, 0.9f * size), float3(1.0f, -0.2f, -1.0f), 2.0f},
        {corner + float3(0.02f * size, t.HeightAt(corner.x + 3.0f, corner.z + 3.0f) + 1.0f, 0.02f * size),
         float3(1.0f, 0.0f, 1.0f), 0.25f},
    };
    renderer::TerrainCut cut;
    u32 stitched = 0;
    u32 levelPairs = 0;
    for (const Eye& eye : eyes)
    {
        cut.Select(t, View(eye.at, eye.forward, eye.pixels), [](const renderer::TerrainNode&, bool) { return true; });
        const std::vector<renderer::TerrainNode>& nodes = cut.Nodes();
        EXPECT(!nodes.empty());
        // The nodes tile the heightfield once.
        const u32 finest = t.NodesPerSide(0);
        std::vector<i32> owner(size_t(finest) * finest, -1);
        for (size_t k = 0; k < nodes.size(); ++k)
        {
            const renderer::TerrainNode& n = nodes[k];
            for (u32 z = n.z << n.level; z < (n.z + 1) << n.level; ++z)
            {
                for (u32 x = n.x << n.level; x < (n.x + 1) << n.level; ++x)
                {
                    EXPECT(owner[size_t(z) * finest + x] == -1);
                    owner[size_t(z) * finest + x] = i32(k);
                }
            }
        }
        EXPECT(std::ranges::find(owner, -1) == owner.end());
        // Neighbours differ by a level at most, the finer one stitching its side; their shared edges are made of the
        // same vertices, bit for bit, from either's page.
        std::map<u64, std::vector<u16>> pages;
        std::vector<std::vector<float3>> vertices;
        std::vector<std::array<std::set<Segment>, 4>> sides(nodes.size());
        for (size_t k = 0; k < nodes.size(); ++k)
        {
            vertices.push_back(NodeVertices(t, nodes[k], pages));
            for (u32 side = 0; side < 4; ++side)
            {
                sides[k][side] = SideEdges(vertices[k], nodes[k].mask, side);
            }
        }
        for (size_t k = 0; k < nodes.size(); ++k)
        {
            const renderer::TerrainNode& n = nodes[k];
            for (u32 side = 0; side < 4; ++side)
            {
                // The finest cells just across this side.
                const u32 lo = (side < 2 ? n.z : n.x) << n.level;
                const u32 hi = ((side < 2 ? n.z : n.x) + 1) << n.level;
                const i64 across = side == 0 || side == 2 ? (i64((side < 2 ? n.x : n.z)) << n.level) - 1
                                                          : i64((side < 2 ? n.x : n.z) + 1) << n.level;
                if (across < 0 || across >= i64(finest))
                {
                    EXPECT(((n.mask >> side) & 1u) == 0u); // the heightfield's border: nothing to stitch to
                    continue;
                }
                std::set<size_t> neighbours;
                for (u32 c = lo; c < hi; ++c)
                {
                    const u32 x = side < 2 ? u32(across) : c;
                    const u32 z = side < 2 ? c : u32(across);
                    neighbours.insert(size_t(owner[size_t(z) * finest + x]));
                }
                const std::set<Segment>& mine = sides[k][side];
                std::set<Segment> theirs;
                bool coarser = false;
                for (size_t m : neighbours)
                {
                    const renderer::TerrainNode& o = nodes[m];
                    EXPECT(std::abs(i32(o.level) - i32(n.level)) <= 1);
                    coarser = coarser || o.level > n.level;
                    levelPairs += o.level != n.level ? 1u : 0u;
                    for (const Segment& s : sides[m][side ^ 1u])
                    {
                        // Within this node's side.
                        float a[6];
                        std::memcpy(a, s.data(), sizeof(a));
                        const float along0 = side < 2 ? a[2] : a[0];
                        const float along1 = side < 2 ? a[5] : a[3];
                        const float first = side < 2 ? vertices[k][0].z : vertices[k][0].x;
                        const float last = side < 2 ? vertices[k][80].z : vertices[k][80].x;
                        if (std::min(along0, along1) >= first && std::max(along0, along1) <= last)
                        {
                            theirs.insert(s);
                        }
                    }
                }
                EXPECT(((n.mask >> side) & 1u) == (coarser ? 1u : 0u));
                stitched += coarser ? 1u : 0u;
                EXPECT(mine == theirs);
            }
        }
    }
    EXPECT(stitched > 0 && levelPairs > 0); // the cuts mixed levels
}

TEST(Terrain_CutsKeepToWhatRefineAllows)
{
    const std::shared_ptr<const renderer::Terrain> terrain = SmallTerrain(5);
    const renderer::Terrain& t = *terrain;
    const float3 eye(t.GetDesc().originX + 10.0f, t.MaxHeight() + 2.0f, t.GetDesc().originZ + 10.0f);
    renderer::TerrainCut cut;
    // Nothing below level 3 unless the restriction forces it: the restriction's splits come with forced = true.
    u32 refused = 0;
    cut.Select(t, View(eye, float3(1.0f, -0.3f, 1.0f), 0.25f),
               [&](const renderer::TerrainNode& n, bool forced)
               {
                   EXPECT(!forced || n.level >= 1);
                   const bool allow = n.level > 3 || forced;
                   refused += allow ? 0u : 1u;
                   return allow;
               });
    EXPECT(refused > 0);
    for (const renderer::TerrainNode& n : cut.Nodes())
    {
        EXPECT(n.level >= 3);
    }
    EXPECT(cut.Visited() > 0);
}

TEST(Terrain_FineHeightBandPreservesRangeAndPages)
{
    const u32 focus = 865u;
    // Both ends of the 16-bit range and both joins of the piecewise scale.
    float last = -1.f;
    for (u32 code = 0; code <= 65535; ++code)
    {
        const float value = gpu::TerrainHeightValue(code, focus);
        EXPECT(value > last);
        EXPECT(gpu::TerrainHeightCode(value, focus) == float(code));
        EXPECT(gpu::TerrainHeightValue(code, 0) == float(code));
        last = value;
    }
    EXPECT(last == 65535.f);
    EXPECT(gpu::TerrainHeightValue(focus, focus) == 864.f + 1.f / 32.f);
    EXPECT(gpu::TerrainHeightValue(864u + 2048u, focus) == 928.f);
    EXPECT(gpu::TerrainHeightValue(864u + 2049u, focus) == 929.f);
    renderer::Terrain::Desc d;
    d.levels = 5;
    d.heightFocus = focus;
    const u32 n = (kGrid << d.levels) + 1;
    std::vector<u16> heights(n * n);
    // A tilted plane across a page boundary. Every sample lies exactly on the
    // fine lattice and all levels should reproduce it, including normals.
    for (u32 z = 0; z < n; ++z)
        for (u32 x = 0; x < n; ++x)
            heights[z * n + x] = u16(1024u + 4u * x + z);
    renderer::Terrain t(d, std::move(heights));
    std::vector<u16> page(gpu::kTerrainPageBytes / 2);
    for (u32 level = 0; level <= t.Levels(); ++level)
    {
        EXPECT(t.NodeError(level, 0, 0) == 0.f);
        for (u32 px = 0; px < t.PagesPerSide(level); ++px)
        {
            t.FillPage(level, px, 0, page.data());
            const u32 col = (128u >> level) - px * gpu::kTerrainPageQuads + 1;
            const u32 row = (64u >> level) + 1;
            const auto point =
                gpu::TerrainSamplePosition(d.originX, d.originZ, d.spacing, d.heightBase, d.heightStep, 128u, 64u,
                                           page[row * gpu::kTerrainPagePitch + col], page[gpu::kTerrainPageSide]);
            EXPECT(point == t.SamplePosition(128, 64));
            EXPECT(point.y == t.SampleHeight(128, 64));
            EXPECT(point.y == 27.f + (160.f + 4.f * 128.f + 64.f) / 1024.f);
        }
    }
    EXPECT(t.HeightAt(128.5f, 64.5f) == t.SampleHeight(128, 64) + 2.5f / 1024.f);
    EXPECT(t.SamplePosition(128, 64).y == t.HeightAt(128.f, 64.f));
    EXPECT(t.SampleNormal(0, 128, 64) == normalize(float3(-4.f / 1024.f, 1.f, -1.f / 1024.f)));
}

TEST(Terrain_ProceduralWindowsMatchTheWorld)
{
    // A window of a window: the same samples where they overlap, the same every time.
    const std::shared_ptr<const renderer::Terrain> big = SmallTerrain(5, 3072, 5056);
    const std::shared_ptr<const renderer::Terrain> part = SmallTerrain(3, 3072 + 64, 5056 + 128);
    for (u32 z = 0; z < part->Samples(); ++z)
    {
        for (u32 x = 0; x < part->Samples(); ++x)
        {
            EXPECT(part->Sample(x, z) == big->Sample(x + 64, z + 128));
        }
    }
    EXPECT(part->GetDesc().originX == big->GetDesc().originX + 64.0f);
    // Made once while it lives, and the same every time.
    std::vector<u16> before(big->Heights().begin(), big->Heights().end());
    const std::shared_ptr<const renderer::Terrain> again = SmallTerrain(5, 3072, 5056);
    EXPECT(again.get() == big.get()); // shared while it lives
    EXPECT(std::equal(before.begin(), before.end(), again->Heights().begin()));
}

TEST(Terrain_QueriesFollowTheSurface)
{
    const std::shared_ptr<const renderer::Terrain> terrain = SmallTerrain(3);
    const renderer::Terrain& t = *terrain;
    const renderer::Terrain::Desc& d = t.GetDesc();
    const renderer::Mesh mesh = renderer::MakeTerrainMesh(t, 0, 0, t.Quads());
    EXPECT(mesh.vertices.size() == size_t(t.Samples()) * t.Samples());
    EXPECT(mesh.indices.size() == size_t(t.Quads()) * t.Quads() * 6);
    // At the samples: their heights; between them, on the mesh's triangles (the finest level's).
    u32 seed = 7;
    for (u32 k = 0; k < 2000; ++k)
    {
        seed = seed * 1664525u + 1013904223u;
        const float u = float(seed >> 8) / 16777216.0f * float(t.Quads());
        seed = seed * 1664525u + 1013904223u;
        const float v = float(seed >> 8) / 16777216.0f * float(t.Quads());
        const float x = d.originX + u * d.spacing;
        const float z = d.originZ + v * d.spacing;
        const float h = t.HeightAt(x, z);
        // The mesh's triangle under (x, z).
        bool found = false;
        for (size_t i = 0; i < mesh.indices.size() && !found; i += 3)
        {
            const float3 a = mesh.vertices[mesh.indices[i]].position;
            const float3 b = mesh.vertices[mesh.indices[i + 1]].position;
            const float3 c = mesh.vertices[mesh.indices[i + 2]].position;
            if (std::max({a.x, b.x, c.x}) < x || std::min({a.x, b.x, c.x}) > x || std::max({a.z, b.z, c.z}) < z ||
                std::min({a.z, b.z, c.z}) > z)
            {
                continue;
            }
            const float area = (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
            const float w0 = ((b.x - x) * (c.z - z) - (b.z - z) * (c.x - x)) / area;
            const float w1 = ((c.x - x) * (a.z - z) - (c.z - z) * (a.x - x)) / area;
            const float w2 = 1.0f - w0 - w1;
            if (w0 >= -1e-5f && w1 >= -1e-5f && w2 >= -1e-5f)
            {
                found = true;
                EXPECT(std::abs(w0 * a.y + w1 * b.y + w2 * c.y - h) < 1e-3f);
            }
        }
        EXPECT(found);
        const float3 n = t.NormalAt(x, z);
        EXPECT(std::abs(length(n) - 1.0f) < 1e-4f && n.y > 0.0f);
        const float3 dropped = t.Drop(float3(x, 5000.0f, z), 0.5f);
        EXPECT(dropped.y == h + 0.5f && dropped.x == x);
        EXPECT(t.Contains(x, z));
    }
    EXPECT(!t.Contains(d.originX - 1.0f, d.originZ));
    EXPECT(t.HeightAt(d.originX, d.originZ) == t.SampleHeight(0, 0));
    EXPECT(t.HeightAt(d.originX + 3.0f * d.spacing, d.originZ + 5.0f * d.spacing) == t.SampleHeight(3, 5));
}

TEST(Terrain_NormalsSurviveTheirEncoding)
{
    u32 seed = 3;
    for (u32 k = 0; k < 1000; ++k)
    {
        seed = seed * 1664525u + 1013904223u;
        const float a = float(seed >> 8) / 16777216.0f * 6.2831853f;
        seed = seed * 1664525u + 1013904223u;
        const float y = float(seed >> 8) / 16777216.0f * 2.0f - 1.0f;
        const float r = std::sqrt(1.0f - y * y);
        const float3 n(r * std::cos(a), y, r * std::sin(a));
        const float3 back = gpu::TerrainDecodeNormal(gpu::TerrainEncodeNormal(n));
        EXPECT(dot(n, back) > 0.99999f);
    }
}

TEST(Terrain_TemplatesBuildAndInstantiateOnNull)
{
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    EXPECT(device->GetCapabilities().clusteredGeometry);
    device->SetCommandCapture(true);
    // Templates 0 and 15: their indices, then their arguments; 4 CLAS from them over a vertex buffer of 4 nodes.
    const std::vector<u8> plain = renderer::TerrainTemplateTriangles(0);
    const std::vector<u8> stitched = renderer::TerrainTemplateTriangles(15);
    const auto upload = [&](u64 size, rhi::BufferUsage usage, const char* name)
    {
        return device->CreateBuffer(
            {.size = size, .usage = usage, .memory = rhi::MemoryLocation::Upload, .debugName = name});
    };
    const rhi::BufferHandle indices = upload(1024, rhi::BufferUsage::ShaderResource, "TemplateIndices");
    std::memcpy(device->GetMappedPointer(indices), plain.data(), plain.size());
    std::memcpy(static_cast<u8*>(device->GetMappedPointer(indices)) + 512, stitched.data(), stitched.size());
    const rhi::BufferHandle vertices = upload(4 * 81 * 16, rhi::BufferUsage::ShaderResource, "TerrainVertices");
    const rhi::BufferHandle templateArgs =
        upload(2 * rhi::kClusterTemplateArgsBytes, rhi::BufferUsage::ShaderResource, "TemplateArgs");
    const rhi::BufferHandle instantiateArgs =
        upload(4 * rhi::kInstantiateTemplateArgsBytes, rhi::BufferUsage::ShaderResource, "InstantiateArgs");
    const rhi::BufferHandle addresses = upload(64, rhi::BufferUsage::ShaderResource, "Destinations");
    const rhi::BufferHandle clasAddresses = upload(64, rhi::BufferUsage::ShaderResource, "ClasDestinations");

    rhi::ClusterOpLimits templateLimits{.type = rhi::ClusterOpType::BuildClusterTemplates,
                                        .mode = rhi::ClusterOpMode::ExplicitDestinations,
                                        .maxArgs = 2,
                                        .maxTrianglesPerCluster = 128,
                                        .maxVerticesPerCluster = 81,
                                        .maxTotalTriangles = 256,
                                        .maxTotalVertices = 162,
                                        .maxGeometryIndex = 1000}; // what the instances' geometry indices may reach
    rhi::ClusterOpLimits instantiateLimits = templateLimits;
    instantiateLimits.type = rhi::ClusterOpType::InstantiateClusterTemplates;
    instantiateLimits.maxArgs = 4;
    instantiateLimits.maxTotalTriangles = 512;
    instantiateLimits.maxTotalVertices = 324;
    const rhi::ClusterOpSizes templateSizes = device->GetClusterOperationSizes(templateLimits);
    const rhi::ClusterOpSizes clasSizes = device->GetClusterOperationSizes(instantiateLimits);
    EXPECT(templateSizes.resultBytes > 0 && clasSizes.resultBytes > 0);
    const u64 templateStride = (templateSizes.resultBytes + 31) & ~u64(31);
    const u64 clasStride = (clasSizes.resultBytes + 127) & ~u64(127);
    const rhi::BufferHandle templates = device->CreateBuffer(
        {.size = 2 * templateStride, .usage = rhi::BufferUsage::AccelStructStorage, .debugName = "Templates"});
    const rhi::BufferHandle clas = device->CreateBuffer(
        {.size = 4 * clasStride, .usage = rhi::BufferUsage::AccelStructStorage, .debugName = "TerrainClas"});
    const rhi::BufferHandle scratch =
        device->CreateBuffer({.size = std::max(templateSizes.scratchBytes, clasSizes.scratchBytes) + 256,
                              .usage = rhi::BufferUsage::UnorderedAccess,
                              .debugName = "Scratch"});

    const auto write = [&](rhi::BufferHandle buffer, u64 offset, const void* data, size_t size)
    { std::memcpy(static_cast<u8*>(device->GetMappedPointer(buffer)) + offset, data, size); };
    for (u32 k = 0; k < 2; ++k)
    {
        rhi::ClusterTemplateArgs a;
        a.triangleCount = u16((k == 0 ? plain.size() : stitched.size()) / 3);
        a.vertexCount = u16(k == 0 ? 81 : 65);
        a.geometryIndexAndFlags = rhi::kClusterGeometryOpaque;
        a.indexStride = 1;
        a.indexBuffer = device->GetGpuAddress(indices) + 512 * k;
        write(templateArgs, k * sizeof(a), &a, sizeof(a));
        const u64 destination = device->GetGpuAddress(templates) + k * templateStride;
        write(addresses, k * 8, &destination, 8);
    }
    for (u32 k = 0; k < 4; ++k)
    {
        rhi::InstantiateTemplateArgs a;
        a.geometryIndexOffset = i32(10 + k);
        a.clusterIdOffset = k;
        a.clusterTemplate = device->GetGpuAddress(templates) + (k & 1) * templateStride;
        a.vertexBuffer = device->GetGpuAddress(vertices) + k * 81 * 16;
        a.vertexStride = 16;
        write(instantiateArgs, k * sizeof(a), &a, sizeof(a));
        const u64 destination = device->GetGpuAddress(clas) + k * clasStride;
        write(clasAddresses, k * 8, &destination, 8);
    }
    rhi::Access templatesState = rhi::Access::None;
    rhi::Access clasState = rhi::Access::None;
    rhi::Access scratchState = rhi::Access::None;
    const auto run = [&](const rhi::ClusterOperation& op, rhi::Access wanted)
    {
        auto list = device->CreateCommandList(rhi::QueueType::Graphics);
        list->Begin();
        std::vector<rhi::Barrier> barriers;
        const auto transition = [&](rhi::BufferHandle buffer, rhi::Access& state, rhi::Access after)
        {
            if (state != after)
            {
                barriers.push_back(
                    {.type = rhi::Barrier::Type::Buffer, .buffer = buffer, .before = state, .after = after});
                state = after;
            }
        };
        transition(templates, templatesState, wanted);
        transition(clas, clasState, rhi::Access::AccelStructWrite);
        transition(scratch, scratchState, rhi::Access::UAVCompute);
        list->Barriers(barriers);
        list->ExecuteClusterOperations(std::span(&op, 1));
        list->End();
        rhi::CommandList* lists[] = {list.get()};
        device->WaitForFence(rhi::QueueType::Graphics, device->Submit(rhi::QueueType::Graphics, lists));
        return device->TakeCapturedCommands();
    };
    const auto validation = [](const std::vector<std::string>& lines) { return CountLines(lines, "VALIDATION"); };

    rhi::ClusterOperation build{.limits = templateLimits,
                                .args = {templateArgs, 0, 0},
                                .addresses = {addresses, 0, 0},
                                .scratch = {scratch, 0, 0}};
    std::vector<std::string> lines = run(build, rhi::Access::AccelStructWrite);
    EXPECT(ContainsLine(lines, "ClusterOperation BuildClusterTemplates explicit args 2"));
    EXPECT(validation(lines) == 0);

    rhi::ClusterOperation instantiate{.limits = instantiateLimits,
                                      .args = {instantiateArgs, 0, 0},
                                      .addresses = {clasAddresses, 0, 0},
                                      .scratch = {scratch, 0, 0}};
    lines = run(instantiate, rhi::Access::AccelStructRead);
    EXPECT(ContainsLine(lines, "ClusterOperation InstantiateClusterTemplates explicit args 4"));
    EXPECT(validation(lines) == 0);

    // The validation catches what the GPU would not: a template never built, a geometry index over the limit, a
    // misaligned destination, vertices past their buffer.
    rhi::InstantiateTemplateArgs bad;
    std::memcpy(&bad, static_cast<u8*>(device->GetMappedPointer(instantiateArgs)), sizeof(bad));
    const rhi::InstantiateTemplateArgs good = bad;
    bad.clusterTemplate += 4096;
    write(instantiateArgs, 0, &bad, sizeof(bad));
    lines = run(instantiate, rhi::Access::AccelStructRead);
    EXPECT(ContainsLine(lines, "no template was built"));
    bad = good;
    bad.geometryIndexOffset = 5000;
    write(instantiateArgs, 0, &bad, sizeof(bad));
    lines = run(instantiate, rhi::Access::AccelStructRead);
    EXPECT(ContainsLine(lines, "geometry index 5000 outside"));
    bad = good;
    bad.vertexBuffer = device->GetGpuAddress(vertices) + 3 * 81 * 16 + 64;
    write(instantiateArgs, 0, &bad, sizeof(bad));
    lines = run(instantiate, rhi::Access::AccelStructRead);
    EXPECT(ContainsLine(lines, "vertex buffer"));
    write(instantiateArgs, 0, &good, sizeof(good));
    const u64 misaligned = device->GetGpuAddress(clas) + 64;
    write(clasAddresses, 0, &misaligned, 8);
    lines = run(instantiate, rhi::Access::AccelStructRead);
    EXPECT(ContainsLine(lines, "not aligned to 128"));

    for (rhi::BufferHandle b :
         {indices, vertices, templateArgs, instantiateArgs, addresses, clasAddresses, templates, clas, scratch})
    {
        device->DestroyBuffer(b);
    }
    device->WaitIdle();
}

// The terrain's passes (TerrainScene) on the Null device: the first frame builds a cut (its pages, vertices, CLAS, the
// cluster BLAS and the TLAS over it), a still camera keeps it, a moving one changes it; pools too small for the cut
// evict pages and coarsen it, and the dynamics (which run the terrain's passes after their steps) build the TLAS after
// them. No validation errors anywhere.
TEST(Terrain_ScenePassesOnNull)
{
    for (int variant = 0; variant < 3; ++variant)
    {
        Headless h({"pathtracer"}, 320, 180);
        renderer::SceneDesc desc = *scenes::MakeBuiltinScene("terrain_patch");
        renderer::TerrainSettings settings;
        if (variant == 1)
        {
            settings.maxNodes = 256;
            settings.pagePoolBytes = 6 * u64(gpu::kTerrainPageBytes);
            settings.pagesPerFrame = 2;
            settings.newNodesPerFrame = 64;
        }
        if (variant == 2)
        {
            renderer::AddBalls(desc, 2);
        }
        h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc), renderer::ClusterSettings{}, settings);
        h.camera = h.scene->Desc().camera;
        EXPECT(h.Frame().validationErrors.empty());
        const renderer::TerrainStats first = h.scene->GetTerrainStats();
        EXPECT(first.built && first.nodes > 0 && first.madeThisFrame == first.nodes && first.pagesUploaded > 0);
        EXPECT(first.nodes <= settings.maxNodes && first.residentPages <= first.pageCapacity);
        u64 evicted = 0;
        u32 kept = 0;
        for (int frame = 0; frame < 24; ++frame)
        {
            if (frame >= 12)
            {
                h.camera.position += h.camera.Forward() * 9.0f; // towards the slope: finer
            }
            if (variant == 1 && frame == 18)
            {
                // To the patch's other corner, looking back: other pages, which the pool makes room for.
                const renderer::Terrain& terrain = *h.scene->Desc().terrain;
                const float3 center(terrain.GetDesc().originX + 0.5f * terrain.Size(), 0.0f,
                                    terrain.GetDesc().originZ + 0.5f * terrain.Size());
                const float3 offset = h.camera.position - center;
                h.camera.position = terrain.Drop(center - float3(offset.x, 0.0f, offset.z), 40.0f);
                h.camera.yaw += 3.14159265f;
            }
            const renderer::FrameResult result = h.Frame();
            EXPECT(result.validationErrors.empty());
            const renderer::TerrainStats s = h.scene->GetTerrainStats();
            EXPECT(s.nodes > 0 && s.nodes <= settings.maxNodes && s.residentPages <= s.pageCapacity);
            evicted += s.pagesEvicted;
            kept += !s.built && frame < 12 ? 1u : 0u;
        }
        const renderer::TerrainStats last = h.scene->GetTerrainStats();
        if (variant == 1)
        {
            // The pools' fill coarsened the cut (which stayed within them) rather than letting them run out, and the
            // pool made room for the other corner's pages.
            EXPECT(last.lodScale > 1.0f && evicted > 0);
        }
        else
        {
            EXPECT(kept >= 8);                // a still camera keeps the cut once its pages are in
            EXPECT(last.nodes > first.nodes); // closer: finer
        }
    }
}

// A cut selected again from the same view over the same field is the cut before: once a still camera's cut has every
// split it asked for, later frames keep it without selecting (visited 0) and build nothing; a camera moved a millimetre
// selects again and finds the same cut (nothing made, the same nodes per level), and a camera that moves on changes it.
TEST(Terrain_StillCameraKeepsItsCut)
{
    Headless h({"pathtracer"}, 320, 180);
    h.scene = std::make_unique<renderer::Scene>(*h.device, *scenes::MakeBuiltinScene("terrain_patch"),
                                                renderer::ClusterSettings{}, renderer::TerrainSettings{});
    h.camera = h.scene->Desc().camera;
    renderer::TerrainStats still{};
    u32 keptFrames = 0;
    for (int frame = 0; frame < 8; ++frame)
    {
        EXPECT(h.Frame().validationErrors.empty());
        still = h.scene->GetTerrainStats();
        keptFrames += still.visited == 0 ? 1u : 0u;
    }
    EXPECT(keptFrames >= 4 && still.visited == 0 && !still.built && still.madeThisFrame == 0 && still.nodes > 0);
    h.camera.position.x += 1e-3f;
    EXPECT(h.Frame().validationErrors.empty());
    const renderer::TerrainStats nudged = h.scene->GetTerrainStats();
    EXPECT(nudged.visited > 0 && nudged.madeThisFrame == 0 && nudged.restitched == 0 && !nudged.built);
    EXPECT(nudged.nodes == still.nodes &&
           std::equal(std::begin(nudged.levels), std::end(nudged.levels), std::begin(still.levels)));
    EXPECT(h.Frame().validationErrors.empty());
    EXPECT(h.scene->GetTerrainStats().visited == 0);
    u32 made = 0;
    for (int frame = 0; frame < 4; ++frame)
    {
        h.camera.position += h.camera.Forward() * 9.0f;
        EXPECT(h.Frame().validationErrors.empty());
        const renderer::TerrainStats s = h.scene->GetTerrainStats();
        EXPECT(s.visited > 0);
        made += s.madeThisFrame;
    }
    EXPECT(made > 0);
}

// The slots a cut's nodes leave (gone from it, or restitched into another template) rest before another node takes one:
// ReSTIR rebuilds earlier frames' hits and its samples' secondary vertices from slot and triangle (TerrainScene.h), and
// a slot taken at once made them another node's triangles. With room in the pool, none is taken for 64 frames (every
// slot freed so far still rests); a pool without takes those resting longest, and its cut still changes (a cut that
// fits the pool is never refused for the slots resting).
TEST(Terrain_SlotsRestBeforeAnotherNodeTakesThem)
{
    for (const u32 maxNodes : {32768u, 160u})
    {
        Headless h({"pathtracer"}, 320, 180);
        renderer::TerrainSettings settings;
        settings.maxNodes = maxNodes;
        h.scene = std::make_unique<renderer::Scene>(*h.device, *scenes::MakeBuiltinScene("terrain_patch"),
                                                    renderer::ClusterSettings{}, settings);
        h.camera = h.scene->Desc().camera;
        u64 left = 0;
        u64 restitched = 0;
        u32 built = 0;
        for (int frame = 0; frame < 40; ++frame)
        {
            h.camera.position += h.camera.Forward() * 6.0f;
            h.camera.yaw += 0.02f;
            EXPECT(h.Frame().validationErrors.empty());
            const renderer::TerrainStats s = h.scene->GetTerrainStats();
            left += s.leftThisFrame;
            restitched += s.restitched;
            built += s.built ? 1u : 0u;
            EXPECT(s.restitched <= s.madeThisFrame && s.nodes + s.restingSlots <= maxNodes);
            if (maxNodes == 32768u)
            {
                EXPECT(s.restingSlots == left);
            }
        }
        std::fprintf(stderr, "  %u slots: %llu left, %llu restitched, %u cuts built\n", maxNodes,
                     static_cast<unsigned long long>(left), static_cast<unsigned long long>(restitched), built);
        EXPECT(left > 0 && restitched > 0 && built > 20);
    }
}

namespace
{

// Whether the graph's text (RenderGraph::DumpText) has a live pass of that name.
bool TerrainHasPass(const std::string& graph, std::string_view name)
{
    size_t at = 0;
    const std::string needle = "] " + std::string(name) + " (";
    while ((at = graph.find(needle, at)) != std::string::npos)
    {
        const size_t end = graph.find('\n', at);
        if (graph.substr(at, end - at).find("CULLED") == std::string::npos)
        {
            return true;
        }
        at = end;
    }
    return false;
}

// The validation patch with its materials: the same window of the world, its layers small (fast to make).
renderer::SceneDesc TexturedPatch()
{
    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("terrain_patch");
    renderer::ProceduralTerrain world;
    world.windowX = 3072;
    world.windowZ = 5056;
    world.windowQuads = 512;
    world.textureSize = 64;
    desc.terrain = renderer::MakeProceduralTerrain(world);
    return desc;
}

} // namespace

// The virtual texture's bake (Terrain.Bake): the first frame bakes every level's window, a still camera bakes nothing
// more, a moving one the tiles its windows enter.
TEST(Terrain_VirtualTextureBakesOnNull)
{
    Headless h({"pathtracer"}, 320, 180);
    renderer::TerrainSettings settings;
    settings.vtResolution = 256;
    settings.vtLevels = 6;
    settings.vtTexel = 1.0f / 16.0f;
    settings.bakeTilesPerFrame = 512;
    h.scene = std::make_unique<renderer::Scene>(*h.device, TexturedPatch(), renderer::ClusterSettings{}, settings);
    h.camera = h.scene->Desc().camera;
    renderer::FrameResult frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(TerrainHasPass(frame.graphText, "Terrain.Bake"));
    renderer::TerrainStats s = h.scene->GetTerrainStats();
    EXPECT(s.vtBytes == 2ull * 256 * 256 * 4 * 6);
    // Every level at once (its tiles over the heightfield): the finest ones whole, the coarse ones over the patch.
    EXPECT(s.bakedTiles > 3u * (256 / 8) * (256 / 8) && s.bakedTiles <= 6u * (256 / 8) * (256 / 8));
    EXPECT(s.pendingTiles == 0);
    for (int still = 0; still < 3; ++still)
    {
        frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        EXPECT(h.scene->GetTerrainStats().bakedTiles == 0);
        EXPECT(!TerrainHasPass(frame.graphText, "Terrain.Bake"));
    }
    u32 baked = 0;
    for (int moving = 0; moving < 8; ++moving)
    {
        h.camera.position += h.camera.Right() * 6.0f; // level 0's window: 16 m, a snap is 4 m
        frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        s = h.scene->GetTerrainStats();
        EXPECT(s.bakedTiles <= settings.bakeTilesPerFrame);
        baked += s.bakedTiles;
    }
    EXPECT(baked > 0);
}

// A layer made from textures (photographs: MakeTerrainLayer) gets every mip down to 1 x 1, its colour averaged in
// linear values and its normals as their mean direction.
TEST(Terrain_LayerFromTexturesHasItsMips)
{
    constexpr u32 kSize = 4;
    std::vector<u32> color(kSize * kSize);
    std::vector<u32> surface(kSize * kSize);
    for (u32 i = 0; i < kSize * kSize; ++i)
    {
        const bool white = ((i % kSize) + (i / kSize)) % 2 == 0;
        color[i] = white ? 0xFFFFFFFFu : 0xFF000000u;   // sRGB white or black, roughness 1
        surface[i] = white ? 0xFF80B080u : 0xFF805080u; // normals leaning +y and -y alike, heights 0.5
    }
    const renderer::TerrainLayer layer = renderer::MakeTerrainLayer("checks", 2.0f, kSize, color, surface);
    EXPECT(layer.name == "checks" && layer.tile == 2.0f && layer.size == kSize);
    EXPECT(layer.color.size() == 3 && layer.surface.size() == 3);
    EXPECT(layer.color[0] == color && layer.color[2].size() == 1);
    // Half white and half black in linear values: sRGB 188 (0.5 encoded).
    const u32 mean = layer.color[2][0];
    EXPECT((mean & 0xFFu) >= 187u && (mean & 0xFFu) <= 189u && (mean >> 24) == 255u);
    // The normals' mean direction stands upright.
    const u32 s = layer.surface[2][0];
    EXPECT(((s >> 8) & 0xFFu) >= 127u && ((s >> 8) & 0xFFu) <= 129u && ((s >> 16) & 0xFFu) == 0x80u);
}

// A terrain with a cover (TerrainCover: what maps say lies on its ground, and its colour) bakes its virtual texture
// with the cover's maps and its own layers: no validation errors, every level's window baked.
TEST(Terrain_CoverBakesOnNull)
{
    renderer::SceneDesc desc = TexturedPatch();
    const renderer::Terrain& plain = *desc.terrain;
    const renderer::Terrain::Desc& d = plain.GetDesc();
    const float extent = float(plain.Samples() - 1) * d.spacing;
    renderer::TerrainCover cover;
    cover.size = 64;
    cover.originX = d.originX;
    cover.originZ = d.originZ;
    cover.extent = extent;
    cover.texels.resize(64 * 64);
    for (u32 i = 0; i < 64 * 64; ++i)
    {
        // Bands of grass, rock, sand and the fourth layer.
        cover.texels[i] = 0xFFu << (8 * ((i % 64) / 16));
    }
    cover.color.assign(64 * 64, 0xFF406878u);
    std::vector<renderer::TerrainLayer> layers;
    for (u32 l = 0; l < gpu::kTerrainLayers; ++l)
    {
        layers.push_back(renderer::MakeTerrainLayer("flat", 2.0f, 8, std::vector<u32>(64, 0xC0406080u + l),
                                                    std::vector<u32>(64, 0xFF808080u)));
    }
    desc.terrain =
        std::make_shared<const renderer::Terrain>(d, std::vector<u16>(plain.Heights().begin(), plain.Heights().end()),
                                                  std::move(layers), plain.Look(), std::move(cover));
    Headless h({"pathtracer"}, 320, 180);
    renderer::TerrainSettings settings;
    settings.vtResolution = 256;
    settings.vtLevels = 6;
    settings.vtTexel = 1.0f / 16.0f;
    settings.bakeTilesPerFrame = 512;
    h.scene = std::make_unique<renderer::Scene>(*h.device, desc, renderer::ClusterSettings{}, settings);
    h.camera = h.scene->Desc().camera;
    const renderer::FrameResult frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(TerrainHasPass(frame.graphText, "Terrain.Bake"));
    EXPECT(h.scene->GetTerrainStats().bakedTiles > 3u * (256 / 8) * (256 / 8));
    EXPECT(h.scene->GetTerrainStats().pendingTiles == 0);
}

// The rasterized first surface draws the terrain's cut as clusters: culled against the camera (two passes, the second
// against this frame's pyramid) and the sun's cascades, drawn by the clusters' mesh shaders. (The virtual shadow maps:
// Terrain_VirtualShadowsDrawTheTerrainOnNull.)
TEST(Terrain_RasterDrawsTheCutOnNull)
{
    Headless h({"pathtracer", "tonemap"}, 320, 180);
    h.scene = std::make_unique<renderer::Scene>(*h.device, TexturedPatch());
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.virtualShadows", "0"));
    for (int frame = 0; frame < 4; ++frame)
    {
        if (frame == 3)
        {
            h.camera.position += h.camera.Forward() * 5.0f;
        }
        const renderer::FrameResult result = h.Frame();
        EXPECT(result.validationErrors.empty());
        EXPECT(TerrainHasPass(result.graphText, "PathTracer.Visibility"));
        EXPECT(TerrainHasPass(result.graphText, "PathTracer.RasterCull"));
        EXPECT(TerrainHasPass(result.graphText, "PathTracer.VisibilityLate"));
        // The terrain's clusters split in halves (81 vertices): two thread groups each.
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.VisibilityHalves'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.VisibilityClusters'"));
        if (frame == 0 || frame == 3)
        {
            EXPECT(TerrainHasPass(result.graphText, "PathTracer.SunShadows"));
            EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'PathTracer.SunShadowsClusters'"));
        }
    }
}

namespace
{

// FNV-1a over values' bytes.
template <typename T> u64 HashBits(std::span<const T> values, u64 hash = 0xcbf29ce484222325ull)
{
    const u8* bytes = reinterpret_cast<const u8*>(values.data());
    for (size_t i = 0; i < values.size_bytes(); ++i)
    {
        hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    }
    return hash;
}

// [0, 1) from an integer hash of a grid point.
float Jitter(u32 x, u32 z, u32 seed)
{
    u32 h = x * 0x8da6b343u ^ z * 0xd8163841u ^ (seed + 0x9e3779b9u) * 0xcb1ab31fu;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return float(h >> 8) / 16777216.0f;
}

// What the erosion tests start from: a rough dome on side x side points, a bowl sunk into its flank.
std::vector<float> ErosionStart(u32 side)
{
    std::vector<float> h(size_t(side) * side);
    const u32 middle = side / 2;
    const float bx = float(middle + 5);
    const float bz = float(middle - 7);
    for (u32 z = 0; z < side; ++z)
    {
        for (u32 x = 0; x < side; ++x)
        {
            const float u = float(x) / float(side - 1) * 2.0f - 1.0f;
            const float v = float(z) / float(side - 1) * 2.0f - 1.0f;
            const float d2 = ((float(x) - bx) * (float(x) - bx) + (float(z) - bz) * (float(z) - bz)) / 16.0f;
            h[size_t(z) * side + x] = 100.0f + 700.0f * std::max(0.0f, 1.0f - 0.8f * (u * u + v * v)) +
                                      30.0f * Jitter(x, z, 1) - 220.0f * std::max(0.0f, 1.0f - d2);
        }
    }
    return h;
}

bool OnBorder(u32 p, u32 side)
{
    const u32 x = p % side;
    const u32 z = p / side;
    return x == 0 || z == 0 || x == side - 1 || z == side - 1;
}

constexpr i32 kNeighbours[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};

// A bumpy plate of n x n quads over [-1, 1] in x and z: a clustered mesh.
void BumpyPlate(u32 n, std::vector<float3>& positions, std::vector<u32>& indices)
{
    for (u32 z = 0; z <= n; ++z)
    {
        for (u32 x = 0; x <= n; ++x)
        {
            const float u = float(x) / float(n) * 2.0f - 1.0f;
            const float v = float(z) / float(n) * 2.0f - 1.0f;
            positions.push_back(float3(u, 0.1f * Jitter(x, z, 2), v));
        }
    }
    for (u32 z = 0; z < n; ++z)
    {
        for (u32 x = 0; x < n; ++x)
        {
            const u32 a = z * (n + 1) + x;
            indices.insert(indices.end(), {a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2});
        }
    }
}

} // namespace

// The priority flood (FillTerrainDepressions): nothing lowered, the border untouched, the bowl filled, and an order in
// which every inner point has a lower neighbour and comes after each one (the erosion's routing needs its receiver
// first), a raised one exactly `lift` above the one it was reached from: no pits left.
TEST(Terrain_FloodLeavesNoPits)
{
    constexpr u32 kSide = 49;
    constexpr float kLift = 1e-3f;
    const std::vector<float> start = ErosionStart(kSide);
    std::vector<float> h = start;
    std::vector<u32> order;
    renderer::FillTerrainDepressions(h, kSide, kLift, order);
    EXPECT(order.size() == start.size());
    std::vector<u32> rank(start.size(), ~0u);
    for (u32 i = 0; i < order.size(); ++i)
    {
        EXPECT(order[i] < rank.size() && rank[order[i]] == ~0u);
        rank[order[i]] = i;
    }
    u32 raised = 0;
    for (u32 p = 0; p < start.size(); ++p)
    {
        EXPECT(h[p] >= start[p]);
        if (OnBorder(p, kSide))
        {
            EXPECT(h[p] == start[p]);
            continue;
        }
        bool lower = false;
        bool after = true;
        bool reached = false;
        for (const auto& o : kNeighbours)
        {
            const u32 n = u32(i32(p) + o[1] * i32(kSide) + o[0]);
            lower = lower || h[n] < h[p];
            after = after && (h[n] >= h[p] || rank[n] < rank[p]);
            reached = reached || (rank[n] < rank[p] && h[p] == h[n] + kLift);
        }
        EXPECT(lower && after);
        if (h[p] > start[p])
        {
            EXPECT(reached);
            ++raised;
        }
    }
    const u32 bowl = (kSide / 2 - 7) * kSide + kSide / 2 + 5;
    std::fprintf(stderr, "  flood: %u raised, the bowl by %.1f m\n", raised, h[bowl] - start[bowl]);
    EXPECT(raised > 20 && h[bowl] > start[bowl] + 50.0f);
}

// Flat ground (the plains and the valley's floor have no uplift; a filled depression is flat but for its steps of
// `lift`): the flood still orders every point after each lower neighbour, and the erosion's routing drains every point
// to the border. The flood's keys once rounded heights to 4 mm, which tied the 1 mm steps: points came before the
// receivers they drain to, and a 49 x 49 flat lost a third of its drained area.
TEST(Terrain_FlatsDrainToTheBorder)
{
    constexpr u32 kSide = 49;
    constexpr float kSpacing = 32.0f;
    for (const float height : {0.0f, 100.0f, 640.0f})
    {
        std::vector<float> h(size_t(kSide) * kSide, height);
        std::vector<u32> order;
        renderer::FillTerrainDepressions(h, kSide, 1e-3f, order);
        std::vector<u32> rank(h.size());
        for (u32 i = 0; i < order.size(); ++i)
        {
            rank[order[i]] = i;
        }
        u32 early = 0;
        for (u32 p = 0; p < h.size(); ++p)
        {
            for (const auto& o : kNeighbours)
            {
                const i32 x = i32(p % kSide) + o[0];
                const i32 z = i32(p / kSide) + o[1];
                if (!OnBorder(p, kSide) && x >= 0 && z >= 0 && x < i32(kSide) && z < i32(kSide))
                {
                    const u32 n = u32(z) * kSide + u32(x);
                    early += h[n] < h[p] && rank[n] > rank[p] ? 1u : 0u;
                }
            }
        }
        EXPECT(early == 0);
        renderer::TerrainErosion settings;
        settings.steps = 1;
        const std::vector<float> none(h.size(), 0.0f);
        const std::vector<float> talus(h.size(), 0.7f);
        const renderer::ErodedTerrain eroded =
            renderer::ErodeTerrain(std::vector<float>(h.size(), height), none, talus, kSide, kSpacing, settings);
        float borderArea = 0.0f;
        for (u32 p = 0; p < h.size(); ++p)
        {
            borderArea += OnBorder(p, kSide) ? eroded.area[p] : 0.0f;
        }
        EXPECT(borderArea == float(h.size()) * kSpacing * kSpacing);
    }
}

// The erosion (ErodeTerrain): the border stays, every height lies within what the start and the uplift allow, slopes
// towards each point's steepest lower neighbour stand no steeper than the talus angle lets them (a little over: the
// hillslopes move after the incision clamps them), the area drained adds up to the grid's, the same bits from one
// thread as from several, and a hash of a small run's heights shows any change to them (and a platform's rounding).
TEST(Terrain_ErosionKeepsItsBoundsAndSlopes)
{
    constexpr u32 kSide = 65;
    constexpr float kSpacing = 32.0f;
    const std::vector<float> start = ErosionStart(kSide);
    std::vector<float> uplift(start.size());
    std::vector<float> talus(start.size());
    for (u32 p = 0; p < start.size(); ++p)
    {
        uplift[p] = OnBorder(p, kSide) ? 0.0f : 6.0f * std::min(start[p] / 400.0f, 1.0f);
        talus[p] = 0.62f + 0.12f * Jitter(p % kSide, p / kSide, 3);
    }
    renderer::TerrainErosion settings;
    settings.steps = 24;
    renderer::ErodedTerrain eroded;
    renderer::ErodedTerrain alone;
    {
        TaskSystem many(4);
        many.Launch("Erode", [&] { eroded = renderer::ErodeTerrain(start, uplift, talus, kSide, kSpacing, settings); })
            .Wait();
        TaskSystem one(1);
        one.Launch("Erode", [&] { alone = renderer::ErodeTerrain(start, uplift, talus, kSide, kSpacing, settings); })
            .Wait();
    }
    EXPECT(eroded.heights.size() == start.size() && eroded.area.size() == start.size());
    EXPECT(eroded.heights == alone.heights && eroded.area == alone.area);
    const float lowest = *std::min_element(start.begin(), start.end());
    const float highest = *std::max_element(start.begin(), start.end()) + float(settings.steps) * 6.0f;
    float borderArea = 0.0f;
    float worst = 0.0f;
    u32 over = 0;
    for (u32 p = 0; p < start.size(); ++p)
    {
        const float hp = eroded.heights[p];
        EXPECT(std::isfinite(hp) && hp >= lowest && hp <= highest);
        if (OnBorder(p, kSide))
        {
            EXPECT(hp == start[p]);
            borderArea += eroded.area[p];
            continue;
        }
        float steepest = 0.0f;
        float limit = 1.0f;
        for (const auto& o : kNeighbours)
        {
            const u32 n = u32(i32(p) + o[1] * i32(kSide) + o[0]);
            const float distance = kSpacing * std::sqrt(float(o[0] * o[0] + o[1] * o[1]));
            const float slope = (hp - eroded.heights[n]) / distance;
            if (slope > steepest)
            {
                steepest = slope;
                limit = renderer::TerrainSteepestSlope(talus[p], eroded.heights[n], settings);
            }
        }
        worst = std::max(worst, steepest / limit);
        over += steepest > limit * 1.02f ? 1u : 0u;
    }
    EXPECT(borderArea == float(start.size()) * kSpacing * kSpacing);
    EXPECT(worst < 1.2f && over * 50 < start.size());
    // The same bits on every platform (TerrainErosion.h): a change shows here (check it, then take the new hash).
    const u64 hash = HashBits(std::span<const float>(eroded.heights));
    EXPECT(hash == 0xd6b6b2396fd3bcb2ull);
    std::fprintf(stderr, "  erosion: worst slope %.3f of the limit, %u over; hash %016llx\n", worst, over,
                 static_cast<unsigned long long>(hash));
}

// A small window of the procedural world (noise, erosion and the passes after it) and the layers' textures hash to the
// same bits on every platform: their generation uses no library function whose rounding differs between them
// (PortableMath.h). A change to either shows here: check it, then take the new hash.
TEST(Terrain_ProceduralWorldIsTheSameEverywhere)
{
    const std::shared_ptr<const renderer::Terrain> terrain = SmallTerrain(3);
    const u64 heights = HashBits(terrain->Heights());
    u64 layers = 0xcbf29ce484222325ull;
    for (const renderer::TerrainLayer& layer : renderer::MakeTerrainLayers(32, 7))
    {
        for (size_t mip = 0; mip < layer.color.size(); ++mip)
        {
            layers = HashBits(std::span<const u32>(layer.color[mip]), layers);
            layers = HashBits(std::span<const u32>(layer.surface[mip]), layers);
        }
    }
    std::fprintf(stderr, "  procedural world: heights %016llx, layers %016llx\n",
                 static_cast<unsigned long long>(heights), static_cast<unsigned long long>(layers));
    EXPECT(heights == 0x34e3dd84ada26781ull);
    EXPECT(layers == 0x6b3adee1d3ccf44dull);
}

// One memory-driven scale for a terrain and clustered meshes (ClusterScene::ReportLodFill): a terrain whose slots
// cannot hold its cut coarsens the clustered meshes too (on the Null device their own feedback asks for nothing), the
// terrain cutting at their scale of the frame before, and the scale holds once the cut fits.
namespace
{

// Four clustered plates lying on the terrain 40 m ahead of the camera.
void AddPlates(renderer::SceneDesc& desc)
{
    std::vector<float3> positions;
    std::vector<u32> indices;
    BumpyPlate(32, positions, indices);
    desc.clusterGeometry =
        renderer::BuildClusterGeometry(1,
                                       [&](u32, std::vector<renderer::ClusterMeshPart>& parts)
                                       {
                                           parts.push_back({.positions = positions, .indices = indices});
                                           return std::string("Plate");
                                       });
    const u32 material = u32(desc.materials.size());
    desc.materials.push_back({.name = "Plate"});
    const float3 target = desc.camera.position + desc.camera.Forward() * 40.0f;
    for (u32 i = 0; i < 4; ++i)
    {
        renderer::ClusterInstance instance{.name = "Plate" + std::to_string(i), .mesh = 0, .materialBase = material};
        instance.transform[0][0] = instance.transform[1][1] = instance.transform[2][2] = 3.0f;
        const float3 at = desc.terrain->Drop(target + float3(float(i) * 8.0f - 12.0f, 0.0f, 0.0f), 0.5f);
        instance.transform[0][3] = at.x;
        instance.transform[1][3] = at.y;
        instance.transform[2][3] = at.z;
        desc.clusterInstances.push_back(instance);
    }
}

} // namespace

TEST(Terrain_SharesTheMemoryScaleWithClusteredMeshes)
{
    Headless h({"pathtracer"}, 320, 180);
    renderer::SceneDesc desc = *scenes::MakeBuiltinScene("terrain_patch");
    AddPlates(desc);
    renderer::TerrainSettings settings;
    settings.maxNodes = 64; // fewer than the patch's cut needs
    h.scene = std::make_unique<renderer::Scene>(
        *h.device, std::move(desc), renderer::ClusterSettings{.geometryBytes = 8u << 20, .clasBytes = 8u << 20},
        settings);
    h.camera = h.scene->Desc().camera;
    float scale = 1.0f; // the clustered meshes', after the frame before
    u32 held = 0;
    bool limited = false;
    for (int frame = 0; frame < 100; ++frame)
    {
        EXPECT(h.Frame().validationErrors.empty());
        const renderer::TerrainStats t = h.scene->GetTerrainStats();
        const renderer::ClusterStats c = h.scene->GetClusterStats();
        EXPECT(t.lodScale == scale);
        limited = limited || t.neededFill >= 1.0f;
        held = c.lodScale == scale ? held + 1 : 0;
        scale = c.lodScale;
    }
    const renderer::TerrainStats t = h.scene->GetTerrainStats();
    EXPECT(limited && scale > 1.0f);           // the terrain's slots coarsened both
    EXPECT(t.neededFill < 0.9f && held >= 20); // and the scale held once the cut fit
    std::fprintf(stderr, "  shared scale %.3f, terrain fill %.3f, held %u frames\n", scale, t.neededFill, held);
}

// The frame's budget of new clusters (TerrainSettings::newNodesPerFrame) spreads a fine cut over frames and never
// truncates it: after the camera jumps from far above to close by, the cut comes in, stops streaming and ends as the
// one an unlimited budget takes.
TEST(Terrain_CutCompletesUnderItsFrameBudget)
{
    const auto run = [](u32 budget, bool& streaming)
    {
        Headless h({"pathtracer"}, 320, 180);
        renderer::TerrainSettings settings;
        settings.newNodesPerFrame = budget;
        renderer::ClusterSettings lod;
        lod.lodPixels = 0.04f;
        h.scene =
            std::make_unique<renderer::Scene>(*h.device, *scenes::MakeBuiltinScene("terrain_patch"), lod, settings);
        const renderer::Camera close = h.scene->Desc().camera;
        h.camera = close;
        h.camera.position.y += 3000.0f;
        EXPECT(h.Frame().validationErrors.empty());
        h.camera = close;
        for (int frame = 0; frame < 40; ++frame)
        {
            EXPECT(h.Frame().validationErrors.empty());
        }
        streaming = h.scene->IsStreamingTerrain();
        return h.scene->GetTerrainStats();
    };
    bool streaming = true;
    const renderer::TerrainStats whole = run(1u << 20, streaming);
    EXPECT(!streaming);
    const renderer::TerrainStats budgeted = run(256, streaming);
    EXPECT(!streaming && budgeted.nodes == whole.nodes && whole.nodes > 1500);
    std::fprintf(stderr, "  cut of %u nodes, %u with the budget\n", whole.nodes, budgeted.nodes);
}

namespace
{

// A pass's line and accesses in the graph's text (RenderGraph::DumpText), up to the next pass.
std::string PassBlock(const std::string& graph, std::string_view name)
{
    const size_t at = graph.find("] " + std::string(name) + " (");
    if (at == std::string::npos)
    {
        return {};
    }
    const size_t end = graph.find("\n  [", at);
    return graph.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

} // namespace

// The render origin (docs/architecture.md §8.29) moves the terrain's instance alone: a move writes its InstanceData and
// TLAS instance (with the regular ones', by whoever builds the TLAS: the terrain, the dynamics, the clustered meshes)
// and builds the TLAS, but no vertex, CLAS, BLAS, page or texel again: the cut and the virtual texture stay where they
// were in the description's coordinates, and so do the CPU's queries there. Terrain.Ready writes the TLAS's token in
// frames that wrote the terrain, which the compute queue's tracers wait for (they read it untracked).
TEST(Terrain_RenderOriginMovesOnlyItsInstanceOnNull)
{
    const char* builds[] = {"Terrain.BuildTlas", "Dynamics.BuildTlas", "Clusters.BuildTlas"};
    for (int variant = 0; variant < 3; ++variant)
    {
        Headless h({"pathtracer"}, 320, 180);
        renderer::SceneDesc desc = TexturedPatch();
        if (variant == 1)
        {
            renderer::AddBalls(desc, 2);
        }
        if (variant == 2)
        {
            AddPlates(desc);
        }
        renderer::TerrainSettings settings;
        settings.vtResolution = 256;
        settings.vtLevels = 6;
        settings.vtTexel = 1.0f / 16.0f;
        h.scene = std::make_unique<renderer::Scene>(
            *h.device, std::move(desc), renderer::ClusterSettings{.geometryBytes = 8u << 20, .clasBytes = 8u << 20},
            settings);
        h.camera = h.scene->Desc().camera;
        renderer::FrameResult r;
        bool moved = false;
        const auto frame = [&]
        {
            moved = h.scene->FollowCamera(h.camera);
            r = h.Frame();
            EXPECT(r.validationErrors.empty());
        };
        frame();
        EXPECT(moved); // onto the world's grid
        for (int settle = 0; settle < 40 && (h.scene->GetTerrainStats().built || h.scene->IsStreamingTerrain());
             ++settle)
        {
            frame();
        }
        const renderer::TerrainStats before = h.scene->GetTerrainStats();
        EXPECT(!before.built && !moved);
        const renderer::WorldPosition eye = h.scene->RenderOrigin() + h.camera.position;
        const renderer::Terrain& terrain = *h.scene->Desc().terrain;
        const float ground = terrain.HeightAt(float(eye.x), float(eye.z));
        const std::string instances = "Upload " + h.scene->Desc().name + ".Instances";
        // To the world's zero and back to the grid point: moves without motion.
        for (const double reach : {0.0, 1024.0})
        {
            h.scene->SetOriginReach(reach);
            frame();
            EXPECT(moved);
            const renderer::WorldPosition now = h.scene->RenderOrigin() + h.camera.position;
            EXPECT(std::abs(now.x - eye.x) < 1e-3 && std::abs(now.y - eye.y) < 1e-3 && std::abs(now.z - eye.z) < 1e-3);
            EXPECT(terrain.HeightAt(float(now.x), float(now.z)) == ground);
            const renderer::TerrainStats s = h.scene->GetTerrainStats();
            EXPECT(!s.built && s.madeThisFrame == 0 && s.bakedTiles == 0 && s.pagesUploaded == 0);
            EXPECT(s.nodes == before.nodes);
            EXPECT(TerrainHasPass(r.graphText, instances) && TerrainHasPass(r.graphText, builds[variant]));
            for (const char* pass :
                 {"Terrain.Vertices", "Terrain.Clas", "Terrain.Blas", "Terrain.Bake", "Terrain.Pages"})
            {
                EXPECT(!TerrainHasPass(r.graphText, pass));
            }
            frame();
            EXPECT(!moved && !h.scene->GetTerrainStats().built && !TerrainHasPass(r.graphText, instances));
        }
        // Closer: the cut and the texture change, and Terrain.Ready writes the TLAS's token.
        h.camera.position += h.camera.Forward() * 30.0f;
        frame();
        EXPECT(h.scene->GetTerrainStats().built);
        EXPECT(PassBlock(r.graphText, "Terrain.Ready").find("TlasBuilt as UAVCompute") != std::string::npos);
    }
}

// The virtual shadow maps (docs/architecture.md §8.32) draw the terrain's cut into their pages, culled per page like
// the clusters (PathTracer.VirtualShadowCull, VirtualShadowRender, the clusters' mesh shader); the slots new to its cut
// make the pages under them dirty (PathTracer.VirtualShadowChanges); a still camera's frames come to add no passes, and
// a move of the render origin keeps the pages (shifted: nothing starts again, nothing is dirty).
TEST(Terrain_VirtualShadowsDrawTheTerrainOnNull)
{
    Headless h({"pathtracer", "tonemap"}, 320, 180);
    h.scene = std::make_unique<renderer::Scene>(*h.device, TexturedPatch());
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("pathtracer.accumulate", "0"));
    EXPECT(h.runner->SetParameter("pathtracer.raster", "1"));
    EXPECT(h.runner->SetParameter("pathtracer.virtualShadows", "1"));
    renderer::FrameResult r;
    bool moved = false;
    const auto frame = [&]
    {
        moved = h.scene->FollowCamera(h.camera);
        r = h.Frame();
        EXPECT(r.validationErrors.empty());
    };
    const std::string name = h.scene->Desc().name;
    frame();
    EXPECT(!TerrainHasPass(r.graphText, "PathTracer.SunShadows"));
    EXPECT(TerrainHasPass(r.graphText, "PathTracer.VirtualShadowCull"));
    const std::string render = PassBlock(r.graphText, "PathTracer.VirtualShadowRender");
    EXPECT(render.find(name + ".Terrain.DrawList as") != std::string::npos);
    EXPECT(render.find(name + ".Terrain.Vertices as") != std::string::npos);
    EXPECT(ContainsLine(r.commands, "SetPipeline pipeline 'PathTracer.VirtualShadowDraw'"));
    const auto settleIdle = [&]
    {
        for (int f = 0; f < 48 && TerrainHasPass(r.graphText, "PathTracer.VirtualShadowMark"); ++f)
        {
            frame();
            EXPECT(!TerrainHasPass(r.graphText, "PathTracer.VirtualShadowReset"));
        }
        EXPECT(!TerrainHasPass(r.graphText, "PathTracer.VirtualShadowMark"));
    };
    settleIdle();
    // Closer: the terrain's cut changes, and its new slots are compared.
    h.camera.position += h.camera.Forward() * 30.0f;
    frame();
    EXPECT(h.scene->GetTerrainStats().built);
    EXPECT(PassBlock(r.graphText, "PathTracer.VirtualShadowChanges").find(name + ".Terrain.DrawList as") !=
           std::string::npos);
    settleIdle();
    // To the world's zero: the pages shift, nothing starts again.
    h.scene->SetOriginReach(0.0);
    frame();
    EXPECT(moved && TerrainHasPass(r.graphText, "PathTracer.VirtualShadowShift"));
    EXPECT(!TerrainHasPass(r.graphText, "PathTracer.VirtualShadowReset"));
    settleIdle();
}

// --- Detail levels and deformation
// ------------------------------------------------------------------------------------

namespace
{

constexpr u32 kDetail = 5;
constexpr u32 kCellUnits = gpu::kTerrainDeformCellUnits;

// A deformation for the detail tests: prints `depth` deep over a few cells of a window of 64 cells (16 m) from cell
// (x0, z0), and a rim beside them; per fine unit as TerrainDeform.hlsl would leave it (any values do: the vertices only
// need the same one from either side of an edge).
struct TestDeformation
{
    i32 x0 = 0;
    i32 z0 = 0;
    u32 side = 64;
    std::vector<float> pyramid;
    // The deformed fine units: cells [ci0, ci1] x [cj0, cj1] of the window.
    i32 ci0 = 20, ci1 = 23, cj0 = 30, cj1 = 31;

    float At(i64 fx, i64 fz) const
    {
        const i64 ci = fx / kCellUnits - x0;
        const i64 cj = fz / kCellUnits - z0;
        if (ci >= ci0 && ci <= ci1 && cj >= cj0 && cj <= cj1)
        {
            return 0.1f + 0.002f * float((fx * 7 + fz * 3) % 11);
        }
        return 0.0f;
    }
};

TestDeformation MakeTestDeformation(i32 x0, i32 z0)
{
    TestDeformation d;
    d.x0 = x0;
    d.z0 = z0;
    d.pyramid.assign(renderer::TerrainDetailField::PyramidSize(d.side), 0.0f);
    for (i32 j = d.cj0; j <= d.cj1; ++j)
    {
        for (i32 i = d.ci0; i <= d.ci1; ++i)
        {
            float deepest = 0.0f;
            for (u32 v = 0; v < kCellUnits; ++v)
            {
                for (u32 u = 0; u < kCellUnits; ++u)
                {
                    deepest = std::max(deepest, d.At(i64(x0 + i) * kCellUnits + u, i64(z0 + j) * kCellUnits + v));
                }
            }
            d.pyramid[size_t(j) * d.side + i] = deepest;
        }
    }
    renderer::TerrainDetailField::BuildPyramid(d.pyramid, d.side);
    return d;
}

// The deepest cell of level 0 under a node's vertices, by brute force.
float BruteDepth(const renderer::TerrainDetailField& field, const TestDeformation& d, const renderer::TerrainNode& n)
{
    const i64 span = i64(kGrid) * field.NodeStep(n.level);
    const i64 x0 = std::max<i64>(i64(field.NodeFineX(n)) / kCellUnits - d.x0, 0);
    const i64 z0 = std::max<i64>(i64(field.NodeFineZ(n)) / kCellUnits - d.z0, 0);
    const i64 x1 = std::min<i64>((i64(field.NodeFineX(n)) + span) / kCellUnits - d.x0, d.side - 1);
    const i64 z1 = std::min<i64>((i64(field.NodeFineZ(n)) + span) / kCellUnits - d.z0, d.side - 1);
    float depth = 0.0f;
    for (i64 z = z0; z <= z1; ++z)
    {
        for (i64 x = x0; x <= x1; ++x)
        {
            depth = std::max(depth, d.pyramid[size_t(z * d.side + x)]);
        }
    }
    return depth;
}

} // namespace

// The detail levels below the samples: without a deformation they have no error (the cut never enters them) and the
// heightfield's levels keep theirs; with one, the errors stay monotone up the tree, the pyramid's depths bound the
// cells' under every node, the spheres nest across every level (the detail levels' within their level-0 node's, the
// heightfield's grown to hold them) and hold every vertex as deep as the ground gives or as high as a rim rises.
TEST(Terrain_DetailLevelsNestAndFollowTheDeformation)
{
    const std::shared_ptr<const renderer::Terrain> terrain = SmallTerrain(4);
    const renderer::Terrain& t = *terrain;
    renderer::TerrainDetailField field(t, kDetail);
    EXPECT(field.DetailLevels() == kDetail && field.Levels() == t.Levels() + kDetail);
    EXPECT(field.NodesPerSide(kDetail) == t.NodesPerSide(0));
    EXPECT(field.NodeStep(kDetail) == 1u << gpu::kTerrainFineShift && field.NodeStep(0) == 1u);
    for (u32 level = 0; level <= field.Levels(); level += 3)
    {
        for (u32 k = 0; k < 16; ++k)
        {
            const u32 n = field.NodesPerSide(level);
            const u32 x = (k * 7919u) % n;
            const u32 z = (k * 104729u) % n;
            const float expected = level >= kDetail ? t.NodeError(level - kDetail, x, z) : 0.0f;
            EXPECT(field.NodeError(level, x, z) == expected);
        }
    }
    // The undeformed vertex is the sample's on every sample, bit for bit (what the coarser levels make).
    const renderer::Terrain::Desc& desc = t.GetDesc();
    for (u32 k = 0; k < 64; ++k)
    {
        const u32 sx = (k * 37u) % (t.Quads() + 1);
        const u32 sz = (k * 91u) % (t.Quads() + 1);
        const float3 a = renderer::TerrainFinePosition(t, sx << gpu::kTerrainFineShift, sz << gpu::kTerrainFineShift);
        const float3 b = gpu::TerrainSamplePosition(desc.originX, desc.originZ, desc.spacing, desc.heightBase,
                                                    desc.heightStep, sx, sz, t.Sample(sx, sz));
        EXPECT(SameBits(a, b));
    }

    const TestDeformation d = MakeTestDeformation(40, 52);
    field.SetDeformation({.pyramid = d.pyramid, .x0 = d.x0, .z0 = d.z0, .side = d.side});
    u32 deformedDetail = 0;
    u32 bruteDetail = 0;
    for (u32 level = 1; level <= field.Levels(); ++level)
    {
        const u32 n = field.NodesPerSide(level);
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const renderer::TerrainNode node{level, x, z, 0};
                const float error = field.NodeError(level, x, z);
                const renderer::TerrainNodeBounds b = field.NodeBounds(level, x, z);
                const float depth = field.DeformedDepth(level, x, z);
                EXPECT(depth >= BruteDepth(field, d, node));
                for (u32 c = 0; c < 4; ++c)
                {
                    const u32 cx = x * 2 + (c & 1);
                    const u32 cz = z * 2 + (c >> 1);
                    EXPECT(field.NodeError(level - 1, cx, cz) <= error);
                    EXPECT(field.DeformedDepth(level - 1, cx, cz) <= depth);
                    const renderer::TerrainNodeBounds cb = field.NodeBounds(level - 1, cx, cz);
                    EXPECT(length(cb.center - b.center) + cb.radius <= b.radius * 1.0001f + 1e-4f);
                }
            }
        }
    }
    // Level 0: the vertices of the deformed nodes (and their neighbours) within their spheres, sunk or raised.
    const u32 n0 = field.NodesPerSide(0);
    for (u32 z = 0; z < n0; ++z)
    {
        for (u32 x = 0; x < n0; ++x)
        {
            const renderer::TerrainNode node{0, x, z, 0};
            const float depth = field.DeformedDepth(0, x, z);
            const float brute = BruteDepth(field, d, node);
            deformedDetail += depth > 0.0f ? 1u : 0u;
            bruteDetail += brute > 0.0f ? 1u : 0u;
            EXPECT(depth >= brute);
            if (brute <= 0.0f && (x + z) % 97 != 0)
            {
                continue;
            }
            const renderer::TerrainNodeBounds b = field.NodeBounds(0, x, z);
            for (u32 v = 0; v < gpu::kTerrainNodeVertices; ++v)
            {
                const u32 fx = field.NodeFineX(node) + (v % (kGrid + 1)) * field.NodeStep(0);
                const u32 fz = field.NodeFineZ(node) + (v / (kGrid + 1)) * field.NodeStep(0);
                const float3 p = renderer::TerrainFinePosition(t, fx, fz);
                for (const float dy : {-gpu::kTerrainDeformMax, 0.25f * gpu::kTerrainDeformMax})
                {
                    EXPECT(length(p + float3(0.0f, dy, 0.0f) - b.center) <= b.radius * 1.0001f);
                }
            }
        }
    }
    std::fprintf(stderr, "  level 0: %u nodes deformed (%u by brute force)\n", deformedDetail, bruteDetail);
    EXPECT(bruteDetail > 0 && deformedDetail >= bruteDetail && deformedDetail <= 4 * bruteDetail);
}

// A cut through the detail levels around a deformation is restricted and closed as the heightfield's are: the nodes
// tile the heightfield once, neighbours differ by a level at most, and every shared edge is made of the same vertices,
// bit for bit, whichever level makes them (TerrainFinePosition less the deformation at the same fine unit). The detail
// levels appear only around the deformation, down to the finest there.
// The deformation's pyramid made again over the cells that changed equals the one made whole (TerrainScene keeps it
// so while bodies press the ground).
TEST(Terrain_DeformationPyramidUpdatesInPlace)
{
    constexpr u32 kSide = 64;
    std::vector<float> whole(renderer::TerrainDetailField::PyramidSize(kSide), 0.0f);
    std::vector<float> kept = whole;
    u32 seed = 12345u;
    const auto next = [&seed]()
    {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 8;
    };
    for (int round = 0; round < 40; ++round)
    {
        // A box of cells changes: some deeper, some back to zero (a window that left them).
        const u32 x0 = next() % kSide;
        const u32 z0 = next() % kSide;
        const u32 x1 = std::min(kSide - 1, x0 + next() % 9);
        const u32 z1 = std::min(kSide - 1, z0 + next() % 9);
        for (u32 z = z0; z <= z1; ++z)
        {
            for (u32 x = x0; x <= x1; ++x)
            {
                const float v = (next() % 3 == 0) ? 0.0f : float(next() % 1000) * 1e-4f;
                whole[size_t(z) * kSide + x] = v;
                kept[size_t(z) * kSide + x] = v;
            }
        }
        renderer::TerrainDetailField::BuildPyramid(whole, kSide);
        renderer::TerrainDetailField::BuildPyramid(kept, kSide, x0, z0, x1, z1);
        EXPECT(whole == kept);
    }
}

TEST(Terrain_DetailCutsAreRestrictedAndWatertight)
{
    const std::shared_ptr<const renderer::Terrain> terrain = SmallTerrain(4);
    const renderer::Terrain& t = *terrain;
    renderer::TerrainDetailField field(t, kDetail);
    const TestDeformation d = MakeTestDeformation(40, 52);
    field.SetDeformation({.pyramid = d.pyramid, .x0 = d.x0, .z0 = d.z0, .side = d.side});
    // A camera standing over the prints.
    const renderer::Terrain::Desc& desc = t.GetDesc();
    const float fine = desc.spacing / float(1u << gpu::kTerrainFineShift);
    const float px = desc.originX + float((d.x0 + d.ci0) * i32(kCellUnits)) * fine;
    const float pz = desc.originZ + float((d.z0 + d.cj0) * i32(kCellUnits)) * fine;
    const float3 eye(px - 1.0f, t.HeightAt(px - 1.0f, pz - 1.0f) + 1.7f, pz - 1.0f);
    renderer::TerrainCut cut;
    cut.Select(field, View(eye, float3(1.0f, -0.8f, 1.0f), 1.0f),
               [](const renderer::TerrainNode&, bool) { return true; });
    const std::vector<renderer::TerrainNode>& nodes = cut.Nodes();
    const u32 finest = field.NodesPerSide(0);
    std::vector<i32> owner(size_t(finest) * finest, -1);
    u32 detailNodes = 0;
    u32 finestNodes = 0;
    for (size_t k = 0; k < nodes.size(); ++k)
    {
        const renderer::TerrainNode& n = nodes[k];
        for (u32 z = n.z << n.level; z < (n.z + 1) << n.level; ++z)
        {
            for (u32 x = n.x << n.level; x < (n.x + 1) << n.level; ++x)
            {
                EXPECT(owner[size_t(z) * finest + x] == -1);
                owner[size_t(z) * finest + x] = i32(k);
            }
        }
        if (n.level < kDetail)
        {
            ++detailNodes;
            finestNodes += n.level == 0 ? 1u : 0u;
            // Within two nodes of the heightfield's level 0 of the prints.
            const renderer::TerrainNode a = field.Ancestor(n, kDetail);
            const i32 printX = (d.x0 + d.ci0) * i32(kCellUnits) / i32(kGrid << gpu::kTerrainFineShift);
            const i32 printZ = (d.z0 + d.cj0) * i32(kCellUnits) / i32(kGrid << gpu::kTerrainFineShift);
            EXPECT(std::abs(i32(a.x) - printX) <= 2 && std::abs(i32(a.z) - printZ) <= 2);
        }
    }
    EXPECT(std::ranges::find(owner, -1) == owner.end());
    std::fprintf(stderr, "  %zu nodes, %u of the detail levels, %u of the finest\n", nodes.size(), detailNodes,
                 finestNodes);
    EXPECT(finestNodes > 0 && detailNodes < 2000);

    // Every node's vertices, from fine units.
    std::vector<std::vector<float3>> vertices(nodes.size());
    std::vector<std::array<std::set<Segment>, 4>> sides(nodes.size());
    for (size_t k = 0; k < nodes.size(); ++k)
    {
        const renderer::TerrainNode& n = nodes[k];
        for (u32 v = 0; v < gpu::kTerrainNodeVertices; ++v)
        {
            const u32 fx = field.NodeFineX(n) + (v % (kGrid + 1)) * field.NodeStep(n.level);
            const u32 fz = field.NodeFineZ(n) + (v / (kGrid + 1)) * field.NodeStep(n.level);
            float3 p = renderer::TerrainFinePosition(t, fx, fz);
            p.y -= d.At(fx, fz);
            vertices[k].push_back(p);
        }
        for (u32 side = 0; side < 4; ++side)
        {
            sides[k][side] = SideEdges(vertices[k], n.mask, side);
        }
    }
    u32 stitched = 0;
    for (size_t k = 0; k < nodes.size(); ++k)
    {
        const renderer::TerrainNode& n = nodes[k];
        for (u32 side = 0; side < 4; ++side)
        {
            const u32 lo = (side < 2 ? n.z : n.x) << n.level;
            const u32 hi = ((side < 2 ? n.z : n.x) + 1) << n.level;
            const i64 across = side == 0 || side == 2 ? (i64((side < 2 ? n.x : n.z)) << n.level) - 1
                                                      : i64((side < 2 ? n.x : n.z) + 1) << n.level;
            if (across < 0 || across >= i64(finest))
            {
                EXPECT(((n.mask >> side) & 1u) == 0u);
                continue;
            }
            std::set<size_t> neighbours;
            for (u32 c = lo; c < hi; ++c)
            {
                const u32 x = side < 2 ? u32(across) : c;
                const u32 z = side < 2 ? c : u32(across);
                neighbours.insert(size_t(owner[size_t(z) * finest + x]));
            }
            std::set<Segment> theirs;
            bool coarser = false;
            for (size_t m : neighbours)
            {
                const renderer::TerrainNode& o = nodes[m];
                EXPECT(std::abs(i32(o.level) - i32(n.level)) <= 1);
                coarser = coarser || o.level > n.level;
                for (const Segment& s : sides[m][side ^ 1u])
                {
                    float a[6];
                    std::memcpy(a, s.data(), sizeof(a));
                    const float along0 = side < 2 ? a[2] : a[0];
                    const float along1 = side < 2 ? a[5] : a[3];
                    const float first = side < 2 ? vertices[k][0].z : vertices[k][0].x;
                    const float last = side < 2 ? vertices[k][80].z : vertices[k][80].x;
                    if (std::min(along0, along1) >= first && std::max(along0, along1) <= last)
                    {
                        theirs.insert(s);
                    }
                }
            }
            EXPECT(((n.mask >> side) & 1u) == (coarser ? 1u : 0u));
            stitched += coarser ? 1u : 0u;
            EXPECT(sides[k][side] == theirs);
        }
    }
    EXPECT(stitched > 0);
    // Without the deformation the same view stays on the heightfield's levels.
    field.SetDeformation({});
    cut.Select(field, View(eye, float3(1.0f, -0.8f, 1.0f), 1.0f),
               [](const renderer::TerrainNode&, bool) { return true; });
    for (const renderer::TerrainNode& n : cut.Nodes())
    {
        EXPECT(n.level >= kDetail);
    }
}

// The deformation's passes on the Null device: the first frame clears the whole map (Terrain.DeformClear), a still
// camera clears nothing more, a camera that moves its window (4 m steps) clears the strips it uncovers; the detail
// levels and the map exist with a virtual texture only, and not when switched off. High above the ground the walker
// presses nothing; on it, its region is pressed (Terrain.Deform), counts as deformed until a readback holds what it
// pressed (the detail levels enter there) and the nodes over it are made again in place every frame it walks.
TEST(Terrain_DeformationPassesOnNull)
{
    for (const bool on : {true, false})
    {
        Headless h({"pathtracer"}, 320, 180);
        renderer::SceneDesc desc = TexturedPatch();
        desc.dynamics.walker = true;
        renderer::AddBalls(desc, 2);
        renderer::TerrainSettings settings;
        settings.vtResolution = 256;
        settings.vtLevels = 6;
        settings.vtTexel = 1.0f / 16.0f;
        settings.deformation = on;
        h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc), renderer::ClusterSettings{}, settings);
        h.camera = h.scene->Desc().camera;
        renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        renderer::TerrainStats s = h.scene->GetTerrainStats();
        EXPECT(TerrainHasPass(frame.graphText, "Terrain.DeformClear") == on);
        EXPECT(!TerrainHasPass(frame.graphText, "Terrain.Deform"));
        EXPECT(s.detailLevels == (on ? kDetail : 0u));
        EXPECT(s.deformationBytes == (on ? 2048ull * 2048 * 4 + 256ull * 256 * 4 : 0ull));
        EXPECT(s.clearedTiles == (on ? 256u * 256u : 0u) && s.detailNodes == 0);
        for (int still = 0; still < 3; ++still)
        {
            frame = h.Frame();
            EXPECT(frame.validationErrors.empty());
            EXPECT(!TerrainHasPass(frame.graphText, "Terrain.DeformClear"));
            EXPECT(!TerrainHasPass(frame.graphText, "Terrain.Deform"));
        }
        h.camera.position += h.camera.Right() * 5.0f;
        frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        s = h.scene->GetTerrainStats();
        EXPECT(TerrainHasPass(frame.graphText, "Terrain.DeformClear") == on);
        // Strips of 4 m steps (128 fine units, 16 tiles) along the window's sides.
        EXPECT(!on || (s.clearedTiles >= 256u * 16u && s.clearedTiles < 256u * 256u));

        // Down on the ground: the walker's region.
        const renderer::Terrain& terrain = *h.scene->Desc().terrain;
        h.camera.position = terrain.Drop(h.camera.position + h.camera.Forward() * 60.0f, 1.7f);
        u32 remade = 0;
        for (int walk = 0; walk < 4; ++walk)
        {
            h.camera.position = terrain.Drop(h.camera.position + h.camera.Forward() * 0.3f, 1.7f);
            frame = h.Frame();
            EXPECT(frame.validationErrors.empty());
            s = h.scene->GetTerrainStats();
            EXPECT(TerrainHasPass(frame.graphText, "Terrain.Deform") == on);
            EXPECT(!on || (s.deformTiles > 0 && s.detailNodes > 0));
            EXPECT(on || s.detailNodes == 0);
            remade += s.remade;
        }
        std::fprintf(stderr, "  walking: %u detail nodes, %u nodes made again\n", s.detailNodes, remade);
        EXPECT(!on || remade > 0);
    }
}
