#include "air/renderer/PlantCards.h"

#include "air/core/Assert.h"
#include "air/renderer/OpacityMicromaps.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <numeric>

namespace air::renderer
{
namespace
{

using hlsl::float2;
using hlsl::float3;

struct Box
{
    float3 center{};
    float3 axes[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}; // orthonormal, right-handed
    float3 half{};                                      // extents along them
};

// The eigenvectors of a symmetric 3 x 3 matrix (Jacobi rotations), as the columns of v.
void SymmetricEigenvectors(float a[3][3], float v[3][3])
{
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            v[i][j] = i == j ? 1.0f : 0.0f;
        }
    }
    for (int sweep = 0; sweep < 24; ++sweep)
    {
        const float off = std::abs(a[0][1]) + std::abs(a[0][2]) + std::abs(a[1][2]);
        if (off < 1e-12f)
        {
            break;
        }
        for (int p = 0; p < 2; ++p)
        {
            for (int q = p + 1; q < 3; ++q)
            {
                if (std::abs(a[p][q]) < 1e-20f)
                {
                    continue;
                }
                const float theta = (a[q][q] - a[p][p]) / (2.0f * a[p][q]);
                const float t = (theta >= 0.0f ? 1.0f : -1.0f) / (std::abs(theta) + std::sqrt(theta * theta + 1.0f));
                const float c = 1.0f / std::sqrt(t * t + 1.0f);
                const float s = t * c;
                for (int k = 0; k < 3; ++k)
                {
                    const float akp = a[k][p];
                    const float akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 3; ++k)
                {
                    const float apk = a[p][k];
                    const float aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 3; ++k)
                {
                    const float vkp = v[k][p];
                    const float vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
}

// The box of a set of triangles: its axes the principal axes of their vertices (by area), its extents theirs.
Box FitBox(const PlantCardSource& source, std::span<const u32> triangles)
{
    float3 mean{};
    float weight = 0.0f;
    auto corner = [&](u32 t, u32 k) { return source.positions[source.indices[t * 3 + k]]; };
    std::vector<float> areas(triangles.size());
    for (size_t i = 0; i < triangles.size(); ++i)
    {
        const u32 t = triangles[i];
        areas[i] = std::max(0.5f * hlsl::length(hlsl::cross(corner(t, 1) - corner(t, 0), corner(t, 2) - corner(t, 0))),
                            1e-12f);
        mean = mean + (corner(t, 0) + corner(t, 1) + corner(t, 2)) * (areas[i] / 3.0f);
        weight += areas[i];
    }
    mean = mean * (1.0f / weight);
    float c[3][3] = {};
    for (size_t i = 0; i < triangles.size(); ++i)
    {
        for (u32 k = 0; k < 3; ++k)
        {
            const float3 d = corner(triangles[i], k) - mean;
            const float w = areas[i] / 3.0f;
            const float e[3] = {d.x, d.y, d.z};
            for (int r = 0; r < 3; ++r)
            {
                for (int s = 0; s < 3; ++s)
                {
                    c[r][s] += w * e[r] * e[s];
                }
            }
        }
    }
    float v[3][3];
    SymmetricEigenvectors(c, v);
    Box box;
    for (int k = 0; k < 3; ++k)
    {
        box.axes[k] = hlsl::normalize(float3(v[0][k], v[1][k], v[2][k]));
    }
    if (hlsl::dot(hlsl::cross(box.axes[0], box.axes[1]), box.axes[2]) < 0.0f)
    {
        box.axes[2] = box.axes[2] * -1.0f;
    }
    float3 lo(1e30f, 1e30f, 1e30f);
    float3 hi(-1e30f, -1e30f, -1e30f);
    for (u32 t : triangles)
    {
        for (u32 k = 0; k < 3; ++k)
        {
            const float3 p = corner(t, k);
            const float3 q(hlsl::dot(p, box.axes[0]), hlsl::dot(p, box.axes[1]), hlsl::dot(p, box.axes[2]));
            lo = hlsl::min(lo, q);
            hi = hlsl::max(hi, q);
        }
    }
    const float3 mid = (lo + hi) * 0.5f;
    box.center = box.axes[0] * mid.x + box.axes[1] * mid.y + box.axes[2] * mid.z;
    box.half = (hi - lo) * 0.5f;
    return box;
}

float Component(float3 v, int k)
{
    return k == 0 ? v.x : (k == 1 ? v.y : v.z);
}

// Splits the triangles until each leaf box is small enough, or so few that they are kept.
void SplitBoxes(const PlantCardSource& source, std::vector<u32> triangles, const PlantCardSettings& settings,
                std::vector<std::pair<Box, std::vector<u32>>>& leaves, std::vector<u32>& kept, u32 depth)
{
    if (triangles.size() <= settings.keepTriangles)
    {
        kept.insert(kept.end(), triangles.begin(), triangles.end());
        return;
    }
    const Box box = FitBox(source, triangles);
    int longest = 0;
    for (int k = 1; k < 3; ++k)
    {
        longest = Component(box.half, k) > Component(box.half, longest) ? k : longest;
    }
    if (2.0f * Component(box.half, longest) <= settings.boxSize || depth >= 40)
    {
        leaves.emplace_back(box, std::move(triangles));
        return;
    }
    // At the middle of the longest axis, by the triangles' centroids; a split that leaves one side empty takes the
    // median instead.
    std::vector<float> key(triangles.size());
    for (size_t i = 0; i < triangles.size(); ++i)
    {
        const u32 t = triangles[i];
        const float3 centroid = (source.positions[source.indices[t * 3]] + source.positions[source.indices[t * 3 + 1]] +
                                 source.positions[source.indices[t * 3 + 2]]) *
                                (1.0f / 3.0f);
        key[i] = hlsl::dot(centroid - box.center, box.axes[longest]);
    }
    std::vector<u32> order(triangles.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](u32 a, u32 b) { return key[a] < key[b] || (key[a] == key[b] && a < b); });
    size_t split =
        size_t(std::lower_bound(order.begin(), order.end(), 0.0f, [&](u32 i, float value) { return key[i] < value; }) -
               order.begin());
    if (split == 0 || split == order.size())
    {
        split = order.size() / 2;
    }
    std::vector<u32> left;
    std::vector<u32> right;
    left.reserve(split);
    right.reserve(order.size() - split);
    for (size_t i = 0; i < order.size(); ++i)
    {
        (i < split ? left : right).push_back(triangles[order[i]]);
    }
    triangles = {};
    SplitBoxes(source, std::move(left), settings, leaves, kept, depth + 1);
    SplitBoxes(source, std::move(right), settings, leaves, kept, depth + 1);
}

// What a card sees of the geometry along its normal at a grid of points: per cell, the surface nearest its front (the
// side its normal points to) and nearest its back, interpolated there, and how much the triangles over it let through
// at their weights on the card (the product of 1 - weight).
class CardGrid
{
public:
    struct Side
    {
        float depth = 0.0f;
        float3 normal{}; // smooth, in the source's space
        float2 uv{};
        u32 material = 0;
        bool covered = false;
    };

    void Reset(u32 width, u32 height, float2 lo, float2 size)
    {
        mWidth = width;
        mHeight = height;
        mOrigin = lo;
        mCell = float2(size.x / float(width), size.y / float(height));
        mFront.assign(size_t(width) * height, {});
        mBack.assign(size_t(width) * height, {});
        mThrough.assign(size_t(width) * height, 1.0f);
    }
    u32 CellAt(float2 p) const
    {
        const u32 x = u32(std::clamp((p.x - mOrigin.x) / mCell.x, 0.0f, float(mWidth) - 0.5f));
        const u32 y = u32(std::clamp((p.y - mOrigin.y) / mCell.y, 0.0f, float(mHeight) - 0.5f));
        return y * mWidth + x;
    }
    const Side& Front(u32 cell) const { return mFront[cell]; }
    const Side& Back(u32 cell) const { return mBack[cell]; }
    float Coverage(u32 cell) const { return 1.0f - mThrough[cell]; }

    // A triangle given in card coordinates (u, v, depth along the normal), rasterized at the cells' centres, counting
    // with `weight` (0 - 1) on the card's coverage.
    void Draw(const float3 p[3], const float3 normals[3], const float2 uvs[3], u32 material, float weight)
    {
        const float area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y);
        if (std::abs(area) < 1e-16f)
        {
            return; // seen edge on
        }
        const float lo[2] = {std::min({p[0].x, p[1].x, p[2].x}), std::min({p[0].y, p[1].y, p[2].y})};
        const float hi[2] = {std::max({p[0].x, p[1].x, p[2].x}), std::max({p[0].y, p[1].y, p[2].y})};
        const i32 x0 = std::max(i32(std::ceil((lo[0] - mOrigin.x) / mCell.x - 0.5f)), 0);
        const i32 x1 = std::min(i32(std::floor((hi[0] - mOrigin.x) / mCell.x - 0.5f)), i32(mWidth) - 1);
        const i32 y0 = std::max(i32(std::ceil((lo[1] - mOrigin.y) / mCell.y - 0.5f)), 0);
        const i32 y1 = std::min(i32(std::floor((hi[1] - mOrigin.y) / mCell.y - 0.5f)), i32(mHeight) - 1);
        const float inverse = 1.0f / area;
        for (i32 y = y0; y <= y1; ++y)
        {
            const float cy = mOrigin.y + (float(y) + 0.5f) * mCell.y;
            for (i32 x = x0; x <= x1; ++x)
            {
                const float cx = mOrigin.x + (float(x) + 0.5f) * mCell.x;
                const float w1 = ((cx - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (cy - p[0].y)) * inverse;
                const float w2 = ((p[1].x - p[0].x) * (cy - p[0].y) - (cx - p[0].x) * (p[1].y - p[0].y)) * inverse;
                const float w0 = 1.0f - w1 - w2;
                if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f)
                {
                    continue;
                }
                const float depth = w0 * p[0].z + w1 * p[1].z + w2 * p[2].z;
                const size_t at = size_t(y) * mWidth + size_t(x);
                mThrough[at] *= 1.0f - weight;
                const bool front = !mFront[at].covered || depth > mFront[at].depth;
                const bool back = !mBack[at].covered || depth < mBack[at].depth;
                if (!front && !back)
                {
                    continue;
                }
                const Side side{depth, normals[0] * w0 + normals[1] * w1 + normals[2] * w2,
                                uvs[0] * w0 + uvs[1] * w1 + uvs[2] * w2, material, true};
                if (front)
                {
                    mFront[at] = side;
                }
                if (back)
                {
                    mBack[at] = side;
                }
            }
        }
    }

private:
    u32 mWidth = 0;
    u32 mHeight = 0;
    float2 mOrigin{}; // the first cell's corner, in card coordinates
    float2 mCell{};   // a cell's size
    std::vector<Side> mFront;
    std::vector<Side> mBack;
    std::vector<float> mThrough;
};

// Sample points of a micro-triangle, as barycentrics of its corners: its centre and six around it.
constexpr std::array<std::array<float, 3>, 7> kSamples = {{{1.0f / 3, 1.0f / 3, 1.0f / 3},
                                                           {0.6f, 0.2f, 0.2f},
                                                           {0.2f, 0.6f, 0.2f},
                                                           {0.2f, 0.2f, 0.6f},
                                                           {0.1f, 0.45f, 0.45f},
                                                           {0.45f, 0.1f, 0.45f},
                                                           {0.45f, 0.45f, 0.1f}}};

// The micro-triangles of a level along the curve, and its fragments'.
struct MicroLayout
{
    u32 level = 0;
    u32 fragmentLevel = 0;
    u32 micro = 0;         // micro-triangles a triangle
    u32 fragmentMicro = 0; // of them a fragment
    u32 fragments = 0;
    std::vector<std::array<float2, 3>> corners;
    std::vector<std::array<float2, 3>> fragmentCorners;

    MicroLayout(u32 l, u32 f) : level(l), fragmentLevel(f)
    {
        micro = 1u << (2u * level);
        fragmentMicro = 1u << (2u * (level - fragmentLevel));
        fragments = 1u << (2u * fragmentLevel);
        corners.resize(micro);
        for (u32 i = 0; i < micro; ++i)
        {
            corners[i] = OpacityMicroTriangle(i, level);
        }
        fragmentCorners.resize(fragments);
        for (u32 i = 0; i < fragments; ++i)
        {
            fragmentCorners[i] = OpacityMicroTriangle(i, fragmentLevel);
        }
    }
};

// A card's grid: some 8 cells a micro-triangle, the cells about square.
void ResetCardGrid(CardGrid& grid, const MicroLayout& layout, float hu, float hv)
{
    const float cellsWanted = 16.0f * float(layout.micro);
    const u32 width = std::clamp(u32(std::lround(std::sqrt(cellsWanted * hu / hv))), 4u, 4096u);
    const u32 height = std::clamp(u32(std::lround(cellsWanted / float(width))), 4u, 4096u);
    grid.Reset(width, height, float2(-hu, -hv), float2(2.0f * hu, 2.0f * hv));
}

// The card across `n` through `centre`, hu and hv to its sides along u and v (u x v = n), from what `grid` saw: its two
// triangles, their micromaps and records, appended to `cards`.
void EmitCard(const CardGrid& grid, const MicroLayout& layout, float3 centre, float3 u, float3 v, float3 n, float hu,
              float hv, PlantCards& cards)
{
    const float2 corner[4] = {{-hu, -hv}, {hu, -hv}, {hu, hv}, {-hu, hv}};
    const u32 cornerOf[2][3] = {{0, 1, 2}, {0, 2, 3}};
    for (u32 half = 0; half < 2; ++half)
    {
        const float2 a = corner[cornerOf[half][0]];
        const float2 b = corner[cornerOf[half][1]];
        const float2 c = corner[cornerOf[half][2]];
        float3 world[3];
        for (u32 i = 0; i < 3; ++i)
        {
            const float2 q = corner[cornerOf[half][i]];
            world[i] = centre + u * q.x + v * q.y;
            cards.positions.push_back(world[i]);
        }
        // The records' frame: t along the triangle's first edge, its winding's normal (n), b = n x t.
        const float3 frameT = hlsl::normalize(world[1] - world[0]);
        const float3 frameB = hlsl::cross(n, frameT);
        auto cardPoint = [&](float2 bary) { return a + (b - a) * bary.x + (c - a) * bary.y; };
        // Coverage of each micro-triangle by its samples; opaque by error diffusion along the curve, so that geometry
        // finer than a micro-triangle (needles) keeps its density, but never where it covers nothing.
        const u32 triangle = cards.Triangles() - 1;
        cards.levels.push_back(u8(layout.level));
        cards.fragmentLevels.push_back(u8(layout.fragmentLevel));
        cards.opacityOffsets.push_back(u32(cards.opacity.size()));
        cards.opacity.resize(cards.opacity.size() + (layout.micro + 31) / 32, 0u);
        float carried = 0.0f;
        for (u32 i = 0; i < layout.micro; ++i)
        {
            const std::array<float2, 3>& m = layout.corners[i];
            float coverage = 0.0f;
            for (const auto& w : kSamples)
            {
                coverage += grid.Coverage(grid.CellAt(cardPoint(m[0] * w[0] + m[1] * w[1] + m[2] * w[2])));
            }
            coverage /= float(kSamples.size());
            carried += coverage;
            if (coverage > 0.0f && carried >= 0.5f)
            {
                cards.opacity[cards.opacityOffsets[triangle] + i / 32] |= 1u << (i % 32);
                carried -= 1.0f;
            }
        }
        cards.maskOffsets.push_back(u32(cards.masks.size()));
        cards.masks.resize(cards.masks.size() + (layout.fragments + 31) / 32, 0u);
        cards.recordBase.push_back(u32(cards.records.size() / 2));
        for (u32 f = 0; f < layout.fragments; ++f)
        {
            // The fragment's normals averaged over what its opaque micro-triangles cover (each side's turned to face
            // that side), and the texture coordinates and material of the covered sample nearest its centre.
            const std::array<float2, 3>& fc = layout.fragmentCorners[f];
            const float2 centrePoint = cardPoint((fc[0] + fc[1] + fc[2]) * (1.0f / 3.0f));
            u32 best = ~0u;
            float bestDistance = 1e30f;
            float3 sum[2] = {};
            for (u32 i = f * layout.fragmentMicro; i < (f + 1) * layout.fragmentMicro; ++i)
            {
                if (!cards.Opaque(triangle, i))
                {
                    continue;
                }
                const std::array<float2, 3>& m = layout.corners[i];
                for (const auto& w : kSamples)
                {
                    const float2 p = cardPoint(m[0] * w[0] + m[1] * w[1] + m[2] * w[2]);
                    const u32 cell = grid.CellAt(p);
                    if (!grid.Front(cell).covered)
                    {
                        continue;
                    }
                    for (int side = 0; side < 2; ++side)
                    {
                        float3 nn = side == 0 ? grid.Front(cell).normal : grid.Back(cell).normal;
                        const float l = hlsl::length(nn);
                        nn = l > 0.0f ? nn * (1.0f / l) : n;
                        const float facing = side == 0 ? 1.0f : -1.0f;
                        sum[side] = sum[side] + (hlsl::dot(nn, n) * facing < 0.0f ? nn * -1.0f : nn);
                    }
                    const float d = hlsl::length(p - centrePoint);
                    if (d < bestDistance)
                    {
                        bestDistance = d;
                        best = cell;
                    }
                }
            }
            if (best == ~0u)
            {
                continue;
            }
            cards.masks[cards.maskOffsets[triangle] + f / 32] |= 1u << (f % 32);
            for (int side = 0; side < 2; ++side)
            {
                const CardGrid::Side& s = side == 0 ? grid.Front(best) : grid.Back(best);
                const float l = hlsl::length(sum[side]);
                const float3 nn = l > 0.0f ? sum[side] * (1.0f / l) : n * (side == 0 ? 1.0f : -1.0f);
                const float3 local(hlsl::dot(nn, frameT), hlsl::dot(nn, frameB), hlsl::dot(nn, n));
                cards.records.push_back(
                    {gpu::PlantEncodeCardRecordNormal(local, s.material, 1.0f), gpu::PlantEncodeCardRecordUv(s.uv)});
            }
        }
    }
}

// A triangle's weights on the cards of a box (axes `axes`, `present` the cards it has): |n.a| over the sum of n.a^2
// of the present cards, at most 1 (PlantCards.h).
std::array<float, 3> CardWeights(const float3 p[3], const float3 axes[3], const bool present[3])
{
    float3 n = hlsl::cross(p[1] - p[0], p[2] - p[0]);
    const float l = hlsl::length(n);
    std::array<float, 3> weights = {0.0f, 0.0f, 0.0f};
    if (!(l > 0.0f))
    {
        return weights;
    }
    n = n * (1.0f / l);
    float c[3];
    float sum = 0.0f;
    for (int k = 0; k < 3; ++k)
    {
        c[k] = std::abs(hlsl::dot(n, axes[k]));
        sum += present[k] ? c[k] * c[k] : 0.0f;
    }
    for (int k = 0; k < 3; ++k)
    {
        weights[k] = present[k] ? (sum > 1e-12f ? std::min(c[k] / sum, 1.0f) : 1.0f) : 0.0f;
    }
    return weights;
}

void CheckLevels(const PlantCardSettings& settings)
{
    AIR_CHECK(settings.fragmentLevel <= 6 && settings.fragmentLevel <= settings.level && settings.level <= 8,
              "plant cards: levels {} / {}", settings.level, settings.fragmentLevel);
}

} // namespace

PlantCards MakePlantCards(const PlantCardSource& source, const PlantCardSettings& settings)
{
    CheckLevels(settings);
    PlantCards cards;
    const u32 triangleCount = u32(source.indices.size() / 3);
    std::vector<u32> all(triangleCount);
    std::iota(all.begin(), all.end(), 0u);
    std::vector<std::pair<Box, std::vector<u32>>> leaves;
    SplitBoxes(source, std::move(all), settings, leaves, cards.keptTriangles, 0);

    const MicroLayout layout(settings.level, settings.fragmentLevel);
    CardGrid grid;
    for (const auto& [box, triangles] : leaves)
    {
        float areas[3];
        float largest = 0.0f;
        for (int k = 0; k < 3; ++k)
        {
            areas[k] = Component(box.half, (k + 1) % 3) * Component(box.half, (k + 2) % 3);
            largest = std::max(largest, areas[k]);
        }
        bool present[3];
        bool any = false;
        for (int k = 0; k < 3; ++k)
        {
            present[k] = areas[k] >= settings.flatCards * largest && areas[k] > 0.0f;
            any = any || present[k];
        }
        for (int k = 0; k < 3; ++k)
        {
            if (!present[k])
            {
                continue;
            }
            const float3 u = box.axes[(k + 1) % 3];
            const float3 v = box.axes[(k + 2) % 3];
            const float3 n = box.axes[k];
            const float hu = std::max(Component(box.half, (k + 1) % 3), 1e-5f);
            const float hv = std::max(Component(box.half, (k + 2) % 3), 1e-5f);
            ResetCardGrid(grid, layout, hu, hv);
            for (u32 t : triangles)
            {
                float3 world[3];
                float3 p[3];
                float3 normals[3];
                float2 uvs[3];
                for (u32 c = 0; c < 3; ++c)
                {
                    const u32 index = source.indices[t * 3 + c];
                    world[c] = source.positions[index];
                    const float3 d = world[c] - box.center;
                    p[c] = float3(hlsl::dot(d, u), hlsl::dot(d, v), hlsl::dot(d, n));
                    normals[c] = source.normals[index];
                    uvs[c] = source.uvs[index];
                }
                grid.Draw(p, normals, uvs, source.materials.empty() ? 0u : source.materials[t],
                          CardWeights(world, box.axes, present)[size_t(k)]);
            }
            EmitCard(grid, layout, box.center, u, v, n, hu, hv, cards);
        }
        if (any)
        {
            ++cards.boxes;
        }
        else
        {
            cards.keptTriangles.insert(cards.keptTriangles.end(), triangles.begin(), triangles.end());
        }
    }
    std::sort(cards.keptTriangles.begin(), cards.keptTriangles.end());
    return cards;
}

PlantCards MakePlantBoundsCards(hlsl::float3 lo, hlsl::float3 hi, const PlantCardSettings& settings,
                                const std::function<void(const PlantTriangleSink&)>& forEachTriangle,
                                PlantBoundsCards cardLayout)
{
    CheckLevels(settings);
    PlantCards cards;
    const MicroLayout layout(settings.level, settings.fragmentLevel);
    const float3 centre = (lo + hi) * 0.5f;
    const float3 half = hlsl::max((hi - lo) * 0.5f, float3(1e-4f, 1e-4f, 1e-4f));
    // Each card's normal, its u and v (u x v = n) and its extents along them: the box's along the axes, upright cards
    // as wide as the box seen along their normal.
    float3 axes[3];
    float3 us[3];
    float3 vs[3];
    float hus[3];
    float hvs[3];
    for (int k = 0; k < 3; ++k)
    {
        if (cardLayout == PlantBoundsCards::Axes)
        {
            const float3 frame[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            axes[k] = frame[k];
            us[k] = frame[(k + 1) % 3];
            vs[k] = frame[(k + 2) % 3];
            hus[k] = Component(half, (k + 1) % 3);
            hvs[k] = Component(half, (k + 2) % 3);
        }
        else
        {
            const float angle = float(k) * 1.0471976f;
            axes[k] = float3(std::cos(angle), 0.0f, std::sin(angle));
            us[k] = float3(std::sin(angle), 0.0f, -std::cos(angle));
            vs[k] = float3(0.0f, 1.0f, 0.0f);
            hus[k] = std::abs(us[k].x) * half.x + std::abs(us[k].z) * half.z;
            hvs[k] = half.y;
        }
    }
    CardGrid grids[3];
    for (int k = 0; k < 3; ++k)
    {
        ResetCardGrid(grids[k], layout, hus[k], hvs[k]);
    }
    forEachTriangle(
        [&](const float3* p, const float3* normals, const float2* uvs, u32 material)
        {
            constexpr bool kAll[3] = {true, true, true};
            const std::array<float, 3> weights = CardWeights(p, axes, kAll);
            for (int k = 0; k < 3; ++k)
            {
                const float3 u = us[k];
                const float3 v = vs[k];
                const float3 n = axes[k];
                float3 q[3];
                for (u32 c = 0; c < 3; ++c)
                {
                    const float3 d = p[c] - centre;
                    q[c] = float3(hlsl::dot(d, u), hlsl::dot(d, v), hlsl::dot(d, n));
                }
                grids[k].Draw(q, normals, uvs, material, weights[size_t(k)]);
            }
        });
    for (int k = 0; k < 3; ++k)
    {
        EmitCard(grids[k], layout, centre, us[k], vs[k], axes[k], hus[k], hvs[k], cards);
    }
    cards.boxes = 1;
    return cards;
}

void AppendPlantCards(PlantCards& to, const PlantCards& from)
{
    const u32 pairs = u32(to.records.size() / 2);
    const u32 opacityWords = u32(to.opacity.size());
    const u32 maskWords = u32(to.masks.size());
    to.positions.insert(to.positions.end(), from.positions.begin(), from.positions.end());
    to.levels.insert(to.levels.end(), from.levels.begin(), from.levels.end());
    to.fragmentLevels.insert(to.fragmentLevels.end(), from.fragmentLevels.begin(), from.fragmentLevels.end());
    for (u32 offset : from.opacityOffsets)
    {
        to.opacityOffsets.push_back(offset + opacityWords);
    }
    to.opacity.insert(to.opacity.end(), from.opacity.begin(), from.opacity.end());
    for (u32 offset : from.maskOffsets)
    {
        to.maskOffsets.push_back(offset + maskWords);
    }
    to.masks.insert(to.masks.end(), from.masks.begin(), from.masks.end());
    for (u32 base : from.recordBase)
    {
        to.recordBase.push_back(base + pairs);
    }
    to.records.insert(to.records.end(), from.records.begin(), from.records.end());
    to.boxes += from.boxes;
}

std::vector<u32> PlantCardTableWords(const PlantCards& cards)
{
    const u32 triangles = cards.Triangles();
    // Byte offsets: the masks (pairs of words), the records, the micromaps.
    const u32 masksOffset = gpu::kPlantCardTableHeader + 16u * triangles;
    const u32 recordsOffset = masksOffset + 8u * u32(cards.masks.size());
    const u32 opacityOffset = recordsOffset + 8u * u32(cards.records.size());
    std::vector<u32> words(opacityOffset / 4 + cards.opacity.size());
    words[0] = triangles;
    words[1] = recordsOffset;
    for (u32 t = 0; t < triangles; ++t)
    {
        u32* w = &words[(gpu::kPlantCardTableHeader + 16u * t) / 4];
        w[0] = masksOffset + 8u * cards.maskOffsets[t];
        w[1] = cards.recordBase[t];
        w[2] = opacityOffset + 4u * cards.opacityOffsets[t];
        w[3] = u32(cards.levels[t]) | u32(cards.fragmentLevels[t]) << 8;
        const u32 maskWords = ((1u << (2u * cards.fragmentLevels[t])) + 31u) / 32u;
        u32 prefix = 0;
        for (u32 i = 0; i < maskWords; ++i)
        {
            const u32 bits = cards.masks[cards.maskOffsets[t] + i];
            words[w[0] / 4 + 2 * i] = bits;
            words[w[0] / 4 + 2 * i + 1] = prefix;
            prefix += u32(std::popcount(bits));
        }
    }
    for (size_t r = 0; r < cards.records.size(); ++r)
    {
        words[recordsOffset / 4 + r * 2] = cards.records[r].normal;
        words[recordsOffset / 4 + r * 2 + 1] = cards.records[r].uv;
    }
    std::copy(cards.opacity.begin(), cards.opacity.end(), words.begin() + opacityOffset / 4);
    return words;
}

} // namespace air::renderer
