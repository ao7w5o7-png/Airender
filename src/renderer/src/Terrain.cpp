// Terrain from heightfields on the CPU (Terrain.h, docs/architecture.md §8.30): the quadtree's errors and bounds, the
// ground queries and the templates' triangles (a frame's cut: QuadtreeCut).

#include "air/renderer/Terrain.h"

#include "air/core/Assert.h"
#include "air/core/TaskSystem.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace air::renderer
{
namespace
{

using namespace air::hlsl;
using namespace air::gpu;

bool PowerOfTwo(float v)
{
    int exponent = 0;
    return v > 0.0f && std::frexp(v, &exponent) == 0.5f;
}

// A template's vertex on side `side` (0 west, 1 east, 2 south, 3 north: the bit of kTerrainStitch*), `t` along it,
// on its outer edge or on the inner one, one quad in.
u8 SideVertex(u32 side, u32 t, bool outer)
{
    const bool low = side == 0 || side == 2;
    const u32 across = outer ? (low ? 0u : kTerrainGrid) : (low ? 1u : kTerrainGrid - 1u);
    const u32 i = side < 2 ? across : t;
    const u32 j = side < 2 ? t : across;
    return u8(i + (kTerrainGrid + 1) * j);
}

void AddTriangle(std::vector<u8>& out, u8 a, u8 b, u8 c)
{
    const int ax = a % 9;
    const int az = a / 9;
    const int bx = b % 9;
    const int bz = b / 9;
    const int cx = c % 9;
    const int cz = c / 9;
    // cross(b - a, c - a).y, x and z as a vertex's i and j.
    const int up = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
    AIR_CHECK(up != 0, "terrain template: degenerate triangle {} {} {}", a, b, c);
    if (up < 0)
    {
        std::swap(b, c);
    }
    out.insert(out.end(), {a, b, c});
}

// The triangles any template has: template 0's and the stitched border strips of template 15's, as three vertex
// indices each. A node's error covers them all, so that it holds whichever sides the cut stitches.
const std::vector<u8>& ErrorTriangles()
{
    static const std::vector<u8> triangles = []
    {
        std::vector<u8> all = TerrainTemplateTriangles(0);
        const std::vector<u8> stitched = TerrainTemplateTriangles(15);
        constexpr size_t kInside = 6 * 6 * 2 * 3; // the inner quads come first in every template
        all.insert(all.end(), stitched.begin() + kInside, stitched.end());
        return all;
    }();
    return triangles;
}

} // namespace

// --- Templates -------------------------------------------------------------------------------------------------------

std::vector<u8> TerrainTemplateTriangles(u32 mask)
{
    AIR_CHECK(mask < kTerrainTemplates, "terrain template {} of {}", mask, kTerrainTemplates);
    std::vector<u8> out;
    out.reserve(size_t(kClusterMaxTriangles) * 3);
    // Inside: the quads one in from the border, split along x = z.
    for (u32 j = 1; j + 1 < kTerrainGrid; ++j)
    {
        for (u32 i = 1; i + 1 < kTerrainGrid; ++i)
        {
            const u8 v = u8(i + 9 * j);
            AddTriangle(out, v, u8(v + 1), u8(v + 10));
            AddTriangle(out, v, u8(v + 10), u8(v + 9));
        }
    }
    // The border strips, each from its outer edge (every vertex, or every second one where stitched) to the inner edge
    // (vertices 1 - 7), zipped by position along the side. On a tie the low sides (west, south) take the inner vertex
    // first and the high sides the outer one: unstitched, their quads then split along x = z like the inside's, but for
    // the corners', which split through the corner.
    for (u32 side = 0; side < 4; ++side)
    {
        const u32 step = (mask >> side) & 1u ? 2u : 1u;
        const bool outerFirst = side == 1 || side == 3;
        u32 o = 0;
        u32 in = 1;
        while (o < kTerrainGrid || in + 1 < kTerrainGrid)
        {
            const bool canOuter = o < kTerrainGrid;
            const bool canInner = in + 1 < kTerrainGrid;
            const u32 nextOuter = o + step;
            const u32 nextInner = in + 1;
            const bool outer =
                canOuter && (!canInner || nextOuter < nextInner || (nextOuter == nextInner && outerFirst));
            if (outer)
            {
                AddTriangle(out, SideVertex(side, o, true), SideVertex(side, nextOuter, true),
                            SideVertex(side, in, false));
                o = nextOuter;
            }
            else
            {
                AddTriangle(out, SideVertex(side, o, true), SideVertex(side, nextInner, false),
                            SideVertex(side, in, false));
                in = nextInner;
            }
        }
    }
    AIR_CHECK(out.size() == size_t(kClusterMaxTriangles - 4 * std::popcount(mask)) * 3,
              "terrain template {}: {} triangles", mask, out.size() / 3);
    return out;
}

// --- The heightfield
// ---------------------------------------------------------------------------------------------------

Terrain::Terrain(const Desc& desc, std::vector<u16> heights, std::vector<TerrainLayer> layers, TerrainLook look,
                 TerrainCover cover)
    : mDesc(desc), mLook(look), mQuads(kTerrainGrid << desc.levels), mHeights(std::move(heights)),
      mLayers(std::move(layers)), mCover(std::move(cover))
{
    AIR_CHECK(mCover.size == 0 || (mCover.texels.size() == size_t(mCover.size) * mCover.size && mCover.extent > 0.0f &&
                                   std::has_single_bit(mCover.size) &&
                                   (mCover.color.empty() || mCover.color.size() == mCover.texels.size())),
              "terrain: a cover of {} texels ({} of colour) for {} x {} (a power of two) and {} m",
              mCover.texels.size(), mCover.color.size(), mCover.size, mCover.size, mCover.extent);
    AIR_CHECK(desc.levels <= 13, "terrain: {} levels, at most 13", desc.levels);
    AIR_CHECK(PowerOfTwo(desc.spacing) && PowerOfTwo(desc.heightStep),
              "terrain: spacing {} and height step {} must be powers of two (vertices are exact)", desc.spacing,
              desc.heightStep);
    AIR_CHECK(mHeights.size() == size_t(Samples()) * Samples(), "terrain: {} heights for {} x {} samples",
              mHeights.size(), Samples(), Samples());
    for (const TerrainLayer& layer : mLayers)
    {
        AIR_CHECK(layer.size > 0 && std::has_single_bit(layer.size) && !layer.color.empty() &&
                      layer.color.size() == layer.surface.size() &&
                      layer.color[0].size() == size_t(layer.size) * layer.size,
                  "terrain layer '{}': a power-of-two square of colour and surface texels with their mips", layer.name);
    }
    AIR_CHECK(desc.heightFocus <= kTerrainCoarseStart - kTerrainFineRange + 1u, "invalid terrain height focus");
    u16 lo = 0xFFFF;
    u16 hi = 0;
    for (const u16* h = mHeights.data(); h != mHeights.data() + mHeights.size(); ++h)
    {
        lo = std::min(lo, *h);
        hi = std::max(hi, *h);
    }
    mMinHeight = desc.heightBase + TerrainHeightValue(lo, desc.heightFocus) * desc.heightStep;
    mMaxHeight = desc.heightBase + TerrainHeightValue(hi, desc.heightFocus) * desc.heightStep;
    ComputeNodes();
}

float3 Terrain::SamplePosition(u32 x, u32 z) const
{
    return TerrainSamplePosition(mDesc.originX, mDesc.originZ, mDesc.spacing, mDesc.heightBase, mDesc.heightStep, x, z,
                                 Sample(x, z), mDesc.heightFocus);
}

void Terrain::FillPage(u32 mip, u32 px, u32 pz, u16* out) const
{
    AIR_CHECK(mip < Mips() && px < PagesPerSide(mip) && pz < PagesPerSide(mip), "terrain page {} {} of mip {}", px, pz,
              mip);
    const i64 last = i64(mQuads >> mip); // the mip's last sample
    const i64 x0 = i64(px) * kTerrainPageQuads - 1;
    const i64 z0 = i64(pz) * kTerrainPageQuads - 1;
    for (u32 j = 0; j < kTerrainPageSide; ++j)
    {
        const i64 z = std::clamp(z0 + j, i64(0), last) << mip;
        const u16* row = mHeights.data() + size_t(z) * Samples();
        u16* line = out + size_t(j) * kTerrainPagePitch;
        u16 value = 0; // `out` may be write-combined upload memory: written once, never read
        for (u32 i = 0; i < kTerrainPageSide; ++i)
        {
            value = row[size_t(std::clamp(x0 + i, i64(0), last) << mip)];
            line[i] = value;
        }
        line[kTerrainPageSide] = j == 0 ? u16(mDesc.heightFocus) : value;
    }
}

float3 Terrain::SampleNormal(u32 mip, u32 x, u32 z) const
{
    const u32 step = 1u << mip;
    const u32 x0 = x >= step ? x - step : x;
    const u32 x1 = std::min(x + step, mQuads);
    const u32 z0 = z >= step ? z - step : z;
    const u32 z1 = std::min(z + step, mQuads);
    // Over two steps also where the heightfield ends (the pages' clamped apron): the GPU's formula.
    const float scale = mDesc.heightStep / (2.0f * float(step) * mDesc.spacing);
    const float dx = (SampleValue(x1, z) - SampleValue(x0, z)) * scale;
    const float dz = (SampleValue(x, z1) - SampleValue(x, z0)) * scale;
    return normalize(float3(-dx, 1.0f, -dz));
}

namespace
{

i64 FloorDivide(i64 a, i64 b)
{
    const i64 q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

i64 CeilDivide(i64 a, i64 b)
{
    return -FloorDivide(-a, b);
}

// The largest distance of the heightfield's samples within the triangle (integer sample coordinates px, pz) from its
// plane, in sample values: row by row, each row's samples within the triangle (its edges included) found exactly.
float TriangleError(const u16* heights, u32 samples, u32 focus, const i64* px, const i64* pz)
{
    const double h0 = TerrainHeightValue(heights[size_t(pz[0]) * samples + size_t(px[0])], focus);
    const double h1 = TerrainHeightValue(heights[size_t(pz[1]) * samples + size_t(px[1])], focus);
    const double h2 = TerrainHeightValue(heights[size_t(pz[2]) * samples + size_t(px[2])], focus);
    const double area = double((px[1] - px[0]) * (pz[2] - pz[0]) - (px[2] - px[0]) * (pz[1] - pz[0]));
    const double gx = ((h1 - h0) * double(pz[2] - pz[0]) - (h2 - h0) * double(pz[1] - pz[0])) / area;
    const double gz = ((h2 - h0) * double(px[1] - px[0]) - (h1 - h0) * double(px[2] - px[0])) / area;
    const i64 zLo = std::min({pz[0], pz[1], pz[2]});
    const i64 zHi = std::max({pz[0], pz[1], pz[2]});
    double error = 0.0;
    for (i64 z = zLo; z <= zHi; ++z)
    {
        // The row's span: where it crosses the edges (x = x_a + (x_b - x_a) (z - z_a) / (z_b - z_a)).
        i64 lo = std::numeric_limits<i64>::max();
        i64 hi = std::numeric_limits<i64>::min();
        for (int e = 0; e < 3; ++e)
        {
            const int f = (e + 1) % 3;
            const i64 za = pz[e];
            const i64 zb = pz[f];
            if (za == zb)
            {
                if (za == z)
                {
                    lo = std::min({lo, px[e], px[f]});
                    hi = std::max({hi, px[e], px[f]});
                }
                continue;
            }
            if (z < std::min(za, zb) || z > std::max(za, zb))
            {
                continue;
            }
            const i64 numerator = px[e] * (zb - za) + (px[f] - px[e]) * (z - za);
            const i64 denominator = zb - za;
            lo = std::min(lo, CeilDivide(numerator, denominator));
            hi = std::max(hi, FloorDivide(numerator, denominator));
        }
        const u16* row = heights + size_t(z) * samples;
        double plane = h0 + gx * double(lo - px[0]) + gz * double(z - pz[0]);
        for (i64 x = lo; x <= hi; ++x)
        {
            error = std::max(error, std::abs(double(TerrainHeightValue(row[x], focus)) - plane));
            plane += gx;
        }
    }
    return float(error);
}

} // namespace

void Terrain::ComputeNodes()
{
    const u32 levels = mDesc.levels;
    // Computed per level with x fastest, then reordered into the records (TerrainNodeIndex).
    std::vector<std::vector<float>> errorRows(levels + 1);
    std::vector<std::vector<float>> minRows(levels + 1);
    std::vector<std::vector<float>> maxRows(levels + 1);
    std::vector<std::vector<float>> radiusRows(levels + 1);
    TaskSystem& tasks = TaskSystem::Current();
    const std::vector<u8>& triangleList = ErrorTriangles();
    const u8* triangles = triangleList.data();
    const u32 triangleCount = u32(triangleList.size() / 3);
    const u32 samples = Samples();
    const u16* heights = mHeights.data();
    const float step = mDesc.heightStep;
    for (u32 level = 0; level <= levels; ++level)
    {
        const u32 n = NodesPerSide(level);
        const size_t count = size_t(n) * n;
        errorRows[level].assign(count, 0.0f);
        minRows[level].assign(count, 0.0f);
        maxRows[level].assign(count, 0.0f);
        radiusRows[level].assign(count, 0.0f);
        float* errors = errorRows[level].data();
        float* minY = minRows[level].data();
        float* maxY = maxRows[level].data();
        if (level == 0)
        {
            tasks.ParallelFor(
                n,
                [&](u32 row)
                {
                    for (u32 x = 0; x < n; ++x)
                    {
                        u16 lo = 0xFFFF;
                        u16 hi = 0;
                        for (u32 j = 0; j <= kTerrainGrid; ++j)
                        {
                            const u16* line = heights + size_t(row * kTerrainGrid + j) * samples + x * kTerrainGrid;
                            for (u32 k = 0; k <= kTerrainGrid; ++k)
                            {
                                lo = std::min(lo, line[k]);
                                hi = std::max(hi, line[k]);
                            }
                        }
                        minY[size_t(row) * n + x] = mDesc.heightBase + TerrainHeightValue(lo, mDesc.heightFocus) * step;
                        maxY[size_t(row) * n + x] = mDesc.heightBase + TerrainHeightValue(hi, mDesc.heightFocus) * step;
                    }
                },
                4);
        }
        else
        {
            // Every node's triangles in parallel, the few coarse nodes' split into chunks of triangles so that the
            // root does not take one thread through all the samples.
            const u32 chunks = u32(std::clamp<size_t>(8192 / count, 1, triangleCount));
            const u32 perChunk = (triangleCount + chunks - 1) / chunks;
            std::vector<float> partial(count * chunks, 0.0f);
            float* partials = partial.data();
            const i64 s = i64(1) << level;
            tasks.ParallelFor(
                u32(count * chunks),
                [&](u32 item)
                {
                    const u32 node = item / chunks;
                    const u32 chunk = item % chunks;
                    const i64 x0 = i64(node % n) * kTerrainGrid * s;
                    const i64 z0 = i64(node / n) * kTerrainGrid * s;
                    float error = 0.0f;
                    for (u32 t = chunk * perChunk; t < std::min(triangleCount, (chunk + 1) * perChunk); ++t)
                    {
                        i64 px[3];
                        i64 pz[3];
                        for (int c = 0; c < 3; ++c)
                        {
                            px[c] = x0 + i64(triangles[t * 3 + c] % 9) * s;
                            pz[c] = z0 + i64(triangles[t * 3 + c] / 9) * s;
                        }
                        error = std::max(error, TriangleError(heights, samples, mDesc.heightFocus, px, pz));
                    }
                    partials[item] = error;
                },
                level <= 2 ? 64 : 1);
            const float* childErrors = errorRows[level - 1].data();
            const float* childMin = minRows[level - 1].data();
            const float* childMax = maxRows[level - 1].data();
            for (size_t i = 0; i < count; ++i)
            {
                float error = 0.0f;
                for (u32 c = 0; c < chunks; ++c)
                {
                    error = std::max(error, partials[i * chunks + c]);
                }
                error *= step;
                // Never finer than the children: a node fine enough means its children are, so the cut is closed.
                // Their heights bound the node's.
                const size_t x = i % n;
                const size_t z = i / n;
                float lo = 3.4e38f;
                float hi = -3.4e38f;
                for (u32 c = 0; c < 4; ++c)
                {
                    const size_t ci = (z * 2 + (c >> 1)) * (n * 2) + x * 2 + (c & 1);
                    error = std::max(error, childErrors[ci]);
                    lo = std::min(lo, childMin[ci]);
                    hi = std::max(hi, childMax[ci]);
                }
                errors[i] = error;
                minY[i] = lo;
                maxY[i] = hi;
            }
        }
        // The sphere around the node's box, grown to hold its children's spheres: spheres nest, so a coarser node is
        // never farther from the camera than a finer one within it.
        const float side = float(kTerrainGrid << level) * mDesc.spacing;
        float* radius = radiusRows[level].data();
        const float* childRadius = level > 0 ? radiusRows[level - 1].data() : nullptr;
        const float* childMin = level > 0 ? minRows[level - 1].data() : nullptr;
        const float* childMax = level > 0 ? maxRows[level - 1].data() : nullptr;
        for (size_t i = 0; i < count; ++i)
        {
            const float halfY = 0.5f * (maxY[i] - minY[i]);
            float r = std::sqrt(0.5f * side * side + halfY * halfY);
            if (level > 0)
            {
                const size_t x = i % n;
                const size_t z = i / n;
                const float centerY = 0.5f * (minY[i] + maxY[i]);
                const float childSide = 0.5f * side;
                for (u32 c = 0; c < 4; ++c)
                {
                    const size_t ci = (z * 2 + (c >> 1)) * (n * 2) + x * 2 + (c & 1);
                    const float dx = (float(c & 1) - 0.5f) * childSide;
                    const float dz = (float(c >> 1) - 0.5f) * childSide;
                    const float dy = 0.5f * (childMin[ci] + childMax[ci]) - centerY;
                    r = std::max(r, std::sqrt(dx * dx + dy * dy + dz * dz) + childRadius[ci]);
                }
            }
            radius[i] = r;
        }
    }
    mNodes.assign(levels + 1, {});
    for (u32 level = 0; level <= levels; ++level)
    {
        const u32 n = NodesPerSide(level);
        std::vector<NodeRecord>& records = mNodes[level];
        records.resize(size_t(n) * n);
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const size_t i = size_t(z) * n + x;
                records[TerrainNodeIndex(x, z)] = {errorRows[level][i], minRows[level][i], maxRows[level][i],
                                                   radiusRows[level][i]};
            }
        }
    }
}

void Terrain::NodeSphere(u32 level, u32 x, u32 z, float3& center, float& radius) const
{
    const TerrainNodeBounds b = NodeBounds(level, x, z);
    center = b.center;
    radius = b.radius;
}

TerrainNodeBounds Terrain::NodeBounds(u32 level, u32 x, u32 z) const
{
    const NodeRecord& r = mNodes[level][TerrainNodeIndex(x, z)];
    const float side = float(kTerrainGrid << level) * mDesc.spacing;
    TerrainNodeBounds b;
    b.minY = r.minY;
    b.maxY = r.maxY;
    b.center = float3(mDesc.originX + (float(x) + 0.5f) * side, 0.5f * (b.minY + b.maxY),
                      mDesc.originZ + (float(z) + 0.5f) * side);
    b.radius = r.radius;
    return b;
}

// --- Queries ---------------------------------------------------------------------------------------------------------

bool Terrain::Contains(float x, float z) const
{
    const float u = (x - mDesc.originX) / mDesc.spacing;
    const float v = (z - mDesc.originZ) / mDesc.spacing;
    return u >= 0.0f && v >= 0.0f && u <= float(mQuads) && v <= float(mQuads);
}

float Terrain::HeightAt(float x, float z) const
{
    const float u = std::clamp((x - mDesc.originX) / mDesc.spacing, 0.0f, float(mQuads));
    const float v = std::clamp((z - mDesc.originZ) / mDesc.spacing, 0.0f, float(mQuads));
    const u32 qx = std::min(u32(u), mQuads - 1);
    const u32 qz = std::min(u32(v), mQuads - 1);
    const float fu = u - float(qx);
    const float fv = v - float(qz);
    const float h00 = SampleHeight(qx, qz);
    const float h10 = SampleHeight(qx + 1, qz);
    const float h01 = SampleHeight(qx, qz + 1);
    const float h11 = SampleHeight(qx + 1, qz + 1);
    // The finest level's split (TerrainTemplateTriangles(0)): along x = z, but in its nodes' corner quads at
    // (7, 0) and (0, 7), split through the node's corner.
    const u32 lx = qx % kTerrainGrid;
    const u32 lz = qz % kTerrainGrid;
    if ((lx == kTerrainGrid - 1 && lz == 0) || (lx == 0 && lz == kTerrainGrid - 1))
    {
        return fu + fv <= 1.0f ? h00 + fu * (h10 - h00) + fv * (h01 - h00)
                               : h11 + (1.0f - fu) * (h01 - h11) + (1.0f - fv) * (h10 - h11);
    }
    return fu >= fv ? h00 + fu * (h10 - h00) + fv * (h11 - h10) : h00 + fu * (h11 - h01) + fv * (h01 - h00);
}

float3 Terrain::NormalAt(float x, float z) const
{
    const float u = std::clamp((x - mDesc.originX) / mDesc.spacing, 0.0f, float(mQuads));
    const float v = std::clamp((z - mDesc.originZ) / mDesc.spacing, 0.0f, float(mQuads));
    const u32 qx = std::min(u32(u), mQuads - 1);
    const u32 qz = std::min(u32(v), mQuads - 1);
    const float fu = u - float(qx);
    const float fv = v - float(qz);
    const float3 n = SampleNormal(0, qx, qz) * ((1.0f - fu) * (1.0f - fv)) +
                     SampleNormal(0, qx + 1, qz) * (fu * (1.0f - fv)) +
                     SampleNormal(0, qx, qz + 1) * ((1.0f - fu) * fv) + SampleNormal(0, qx + 1, qz + 1) * (fu * fv);
    return normalize(n);
}

float3 Terrain::Drop(float3 p, float lift) const
{
    return float3(p.x, HeightAt(p.x, p.z) + lift, p.z);
}

// --- The plain mesh
// ----------------------------------------------------------------------------------------------------

Mesh MakeTerrainMesh(const Terrain& terrain, u32 x0, u32 z0, u32 quads, float uvTile)
{
    AIR_CHECK(x0 + quads <= terrain.Quads() && z0 + quads <= terrain.Quads(), "terrain mesh outside the heightfield");
    Mesh mesh;
    mesh.name = "TerrainMesh";
    const u32 side = quads + 1;
    mesh.vertices.reserve(size_t(side) * side);
    for (u32 j = 0; j < side; ++j)
    {
        for (u32 i = 0; i < side; ++i)
        {
            gpu::Vertex v{};
            v.position = terrain.SamplePosition(x0 + i, z0 + j);
            v.normal = terrain.SampleNormal(0, x0 + i, z0 + j);
            v.u = v.position.x / uvTile;
            v.v = v.position.z / uvTile;
            mesh.vertices.push_back(v);
        }
    }
    mesh.indices.reserve(size_t(quads) * quads * 6);
    const auto add = [&](u32 a, u32 b, u32 c)
    {
        const float3 pa = mesh.vertices[a].position;
        const float3 e1 = mesh.vertices[b].position - pa;
        const float3 e2 = mesh.vertices[c].position - pa;
        if (e1.z * e2.x - e1.x * e2.z < 0.0f)
        {
            std::swap(b, c);
        }
        mesh.indices.insert(mesh.indices.end(), {a, b, c});
    };
    for (u32 j = 0; j < quads; ++j)
    {
        for (u32 i = 0; i < quads; ++i)
        {
            const u32 v00 = j * side + i;
            const u32 v10 = v00 + 1;
            const u32 v01 = v00 + side;
            const u32 v11 = v01 + 1;
            const u32 lx = (x0 + i) % kTerrainGrid;
            const u32 lz = (z0 + j) % kTerrainGrid;
            if ((lx == kTerrainGrid - 1 && lz == 0) || (lx == 0 && lz == kTerrainGrid - 1))
            {
                add(v00, v10, v01);
                add(v10, v11, v01);
            }
            else
            {
                add(v00, v10, v11);
                add(v00, v11, v01);
            }
        }
    }
    return mesh;
}

// --- Detail levels ---------------------------------------------------------------------------------------------------

namespace
{

// How far a rim pushed up beside a print may rise (TerrainDeform.hlsl: a quarter of the depth at most).
constexpr float kDeformRise = 0.25f * kTerrainDeformMax;

// The radius of a detail level's sphere (its box's half diagonal, grown to hold its children's), its box `side` metres
// wide and `halfY` high: the detail levels within a node of the heightfield's level 0 share its heights' box (grown by
// the deformation's reach), so the children's centres lie a quarter of the side away across, none above.
float DetailRadius(u32 level, float side0, float halfY)
{
    float r = 0.0f;
    for (u32 l = 0; l <= level; ++l)
    {
        const float side = side0 * std::ldexp(1.0f, i32(l) - i32(level)); // level `level` is side0 wide
        const float box = std::sqrt(0.5f * side * side + halfY * halfY);
        r = l == 0 ? box : std::max(box, 0.25f * side * std::sqrt(2.0f) + r);
    }
    return r;
}

} // namespace

TerrainDetailField::TerrainDetailField(const Terrain& terrain, u32 detailLevels)
    : mTerrain(terrain), mDetail(std::min(detailLevels, kTerrainMaxDetailLevels))
{
    if (mDetail == 0)
    {
        return;
    }
    // A level-0 node's sphere grows by what it falls short of holding its detail children's; a coarser node's by the
    // most its children's grew (the spheres nested before: they still do).
    mMargin.resize(mTerrain.Levels() + 1);
    const float side0 = float(kTerrainGrid) * mTerrain.GetDesc().spacing;
    const float dy = 0.5f * (kDeformRise - kTerrainDeformMax); // the detail boxes' centre less the node's
    const float offset = std::sqrt(2.0f * 0.0625f * side0 * side0 + dy * dy);
    for (u32 level = 0; level <= mTerrain.Levels(); ++level)
    {
        const u32 n = mTerrain.NodesPerSide(level);
        std::vector<float>& margin = mMargin[level];
        margin.resize(size_t(n) * n);
        for (u32 z = 0; z < n; ++z)
        {
            for (u32 x = 0; x < n; ++x)
            {
                float m = 0.0f;
                if (level == 0)
                {
                    const TerrainNodeBounds b = mTerrain.NodeBounds(0, x, z);
                    const float halfY = 0.5f * (b.maxY - b.minY) + 0.5f * (kTerrainDeformMax + kDeformRise);
                    m = std::max(offset + DetailRadius(mDetail - 1, 0.5f * side0, halfY) - b.radius, 0.0f);
                }
                else
                {
                    const float* below = mMargin[level - 1].data() + TerrainNodeIndex(x * 2, z * 2); // its children
                    m = std::max({below[0], below[1], below[2], below[3]});
                }
                margin[TerrainNodeIndex(x, z)] = m;
            }
        }
    }
}

size_t TerrainDetailField::PyramidSize(u32 side)
{
    size_t size = 0;
    for (u32 s = side; s > 0; s /= 2)
    {
        size += size_t(s) * s;
    }
    return size;
}

void TerrainDetailField::BuildPyramid(std::span<float> pyramid, u32 side)
{
    BuildPyramid(pyramid, side, 0, 0, side - 1, side - 1);
}

void TerrainDetailField::BuildPyramid(std::span<float> pyramid, u32 side, u32 x0, u32 z0, u32 x1, u32 z1)
{
    AIR_CHECK(std::has_single_bit(side) && pyramid.size() >= PyramidSize(side), "a pyramid of {} values for {} cells",
              pyramid.size(), side);
    AIR_CHECK(x0 <= x1 && z0 <= z1 && x1 < side && z1 < side, "cells {} - {}, {} - {} of a pyramid of {}", x0, x1, z0,
              z1, side);
    size_t from = 0;
    for (u32 s = side; s > 1; s /= 2)
    {
        const size_t to = from + size_t(s) * s;
        const u32 h = s / 2;
        x0 /= 2;
        z0 /= 2;
        x1 /= 2;
        z1 /= 2;
        for (u32 z = z0; z <= z1; ++z)
        {
            for (u32 x = x0; x <= x1; ++x)
            {
                const size_t at = from + size_t(z) * 2 * s + size_t(x) * 2;
                pyramid[to + size_t(z) * h + x] =
                    std::max({pyramid[at], pyramid[at + 1], pyramid[at + s], pyramid[at + s + 1]});
            }
        }
        from = to;
    }
}

float TerrainDetailField::DeformedDepth(u32 level, u32 x, u32 z) const
{
    const Deformation& d = mDeformation;
    if (d.pyramid.empty() || d.side == 0)
    {
        return 0.0f;
    }
    // The cells under the node's vertices, its far edges' included (they read the next cell's fine units there),
    // relative to the window's first.
    const TerrainNode n{level, x, z, 0};
    const i64 span = i64(kTerrainGrid) * NodeStep(level);
    const i64 cell = kTerrainDeformCellUnits;
    i64 x0 = i64(NodeFineX(n)) / cell - d.x0;
    i64 z0 = i64(NodeFineZ(n)) / cell - d.z0;
    i64 x1 = (i64(NodeFineX(n)) + span) / cell - d.x0;
    i64 z1 = (i64(NodeFineZ(n)) + span) / cell - d.z0;
    const i64 side = d.side;
    x0 = std::max<i64>(x0, 0);
    z0 = std::max<i64>(z0, 0);
    x1 = std::min<i64>(x1, side - 1);
    z1 = std::min<i64>(z1, side - 1);
    if (x0 > x1 || z0 > z1)
    {
        return 0.0f;
    }
    // The pyramid's level where the box spans 2 - 3 of its cells a side.
    size_t from = 0;
    i64 s = side;
    while (s > 1 && std::max(x1 - x0, z1 - z0) >= 2)
    {
        from += size_t(s) * size_t(s);
        s /= 2;
        x0 >>= 1;
        z0 >>= 1;
        x1 >>= 1;
        z1 >>= 1;
    }
    float depth = 0.0f;
    for (i64 cz = z0; cz <= z1; ++cz)
    {
        for (i64 cx = x0; cx <= x1; ++cx)
        {
            depth = std::max(depth, d.pyramid[from + size_t(cz * s + cx)]);
        }
    }
    return depth;
}

float TerrainDetailField::NodeError(u32 level, u32 x, u32 z) const
{
    const float deformed = DeformedDepth(level, x, z);
    if (level >= mDetail)
    {
        return std::max(mTerrain.NodeError(level - mDetail, x, z), deformed);
    }
    // Halved at each finer level: the deformation's depth bounds what a level's vertices miss of it.
    return std::ldexp(deformed, i32(level) - i32(mDetail));
}

TerrainNodeBounds TerrainDetailField::NodeBounds(u32 level, u32 x, u32 z) const
{
    if (level >= mDetail)
    {
        TerrainNodeBounds b = mTerrain.NodeBounds(level - mDetail, x, z);
        if (mDetail > 0)
        {
            const u32 l = level - mDetail;
            b.radius += mMargin[l][TerrainNodeIndex(x, z)];
        }
        return b;
    }
    const TerrainNode a = Ancestor({level, x, z, 0}, mDetail);
    const TerrainNodeBounds parent = mTerrain.NodeBounds(0, a.x, a.z);
    const Terrain::Desc& d = mTerrain.GetDesc();
    const float side = std::ldexp(float(kTerrainGrid) * d.spacing, i32(level) - i32(mDetail));
    TerrainNodeBounds b;
    b.minY = parent.minY - kTerrainDeformMax;
    b.maxY = parent.maxY + kDeformRise;
    b.center =
        float3(d.originX + (float(x) + 0.5f) * side, 0.5f * (b.minY + b.maxY), d.originZ + (float(z) + 0.5f) * side);
    b.radius = DetailRadius(level, side, 0.5f * (b.maxY - b.minY));
    return b;
}

void TerrainDetailField::NodeSphere(u32 level, u32 x, u32 z, float3& center, float& radius) const
{
    const TerrainNodeBounds b = NodeBounds(level, x, z);
    center = b.center;
    radius = b.radius;
}

void TerrainDetailField::NodeLod(u32 level, u32 x, u32 z, float3& center, float& radius, float& error) const
{
    if (level < mDetail)
    {
        NodeSphere(level, x, z, center, radius);
        error = NodeError(level, x, z);
        return;
    }
    // The heightfield's node's (NodeBounds, NodeError), its sphere grown by its detail levels' margin.
    const u32 l = level - mDetail;
    mTerrain.NodeLod(l, x, z, center, radius, error);
    if (mDetail > 0)
    {
        radius += mMargin[l][TerrainNodeIndex(x, z)];
    }
    error = std::max(error, DeformedDepth(level, x, z));
}

float3 TerrainFinePosition(const Terrain& terrain, u32 fx, u32 fz)
{
    const Terrain::Desc& d = terrain.GetDesc();
    const u32 quads = terrain.Quads();
    u32 qx = fx >> kTerrainFineShift;
    u32 qz = fz >> kTerrainFineShift;
    float ux = float(fx & ((1u << kTerrainFineShift) - 1)) / float(1u << kTerrainFineShift);
    float uz = float(fz & ((1u << kTerrainFineShift) - 1)) / float(1u << kTerrainFineShift);
    // The heightfield's last samples: the last quad's far edge.
    if (qx >= quads)
    {
        qx = quads - 1;
        ux = 1.0f;
    }
    if (qz >= quads)
    {
        qz = quads - 1;
        uz = 1.0f;
    }
    const float value =
        TerrainFineValue(terrain.SampleValue(qx, qz), terrain.SampleValue(qx + 1, qz), terrain.SampleValue(qx, qz + 1),
                         terrain.SampleValue(qx + 1, qz + 1), ux, uz, qx, qz);
    const float fine = d.spacing / float(1u << kTerrainFineShift);
    return float3(d.originX + float(fx) * fine, d.heightBase + value * d.heightStep, d.originZ + float(fz) * fine);
}

} // namespace air::renderer
