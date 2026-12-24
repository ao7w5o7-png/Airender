// Clustered meshes (ClusterGeometry.h): meshoptimizer's cluster LOD builder (clusterlod.h), the groups'
// geometry in the pool's layout, the parents and trees the streaming and the traversal need, and the cache
// file.

#include "air/renderer/ClusterGeometry.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/detail/ParallelFor.h"
#include "air/rhi/RHIFileReads.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>

#ifdef _WIN32
#include <share.h> // _SH_DENYRW
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

#if AIR_WITH_MESHOPTIMIZER
#include "ClusterLeafCards.h"
#include "clusterlod.h"
#include "meshoptimizer.h"
#endif

namespace air::renderer
{

namespace
{

float SignNotZero(float v)
{
    return v >= 0.0f ? 1.0f : -1.0f;
}

i32 ToSnorm16(float v)
{
    return i32(std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f));
}

#if AIR_WITH_MESHOPTIMIZER
// --- Shading normals, level by level --------------------------------------------------------------------
// A coarse level's vertices are a subset of the source's, but the source's normal at a vertex describes the fine
// surface around it (a bump's flank, the far side of a thin plate whose two sides the simplification merged):
// interpolated over a coarse triangle it leans far from it and shades it as a dark or bright wedge. (On a Zorah
// dome the levels a pixel's error picks close up leaned 27 to 46 degrees on average, a fifth of the area past
// 90.) So every level's corners get normals made from that level's own triangles: the faces around the corner's
// position (by position: across clusters, groups and the source's seams) within kCreaseCosine of its own face,
// weighted by their angle there. A crease stays sharp, and a corner's normal leans from its face by less than the
// crease (and the little kShareCosine allows).

// The weight of texture coordinates in the simplification (BuildClusteredMesh): 1 counts a texture moved by a source
// triangle's size as a surface moved that far. Of 0, 0.25, 0.5, 0.75, 1, 2 and 4, 0.5 gave about the smallest cuts at
// fixed errors (the measured ones, texture included) of sponza and the flight helmet: sponza's at 10 units 175k
// triangles against 186k with 1 and 225k with 0, the helmet's at 1 cm 55k against 53k with 1 and 63k with 0.
constexpr float kTextureWeight = 0.5f;

constexpr float kCreaseCosine = 0.70710678f;     // 45 degrees
constexpr float kHalfCreaseCosine = 0.92387953f; // 22.5 degrees
// The faces within the crease of each corner's differ where a fan turns further than the crease: corners at one
// position whose normals are this close share their mean, rather than each splitting the vertex.
constexpr float kShareCosine = 0.98480775f; // 10 degrees

// What LevelNormals needs: kept from level to level.
struct LevelNormalScratch
{
    static constexpr u32 kNone = ~0u;
    std::vector<u32> slot;      // per canonical vertex: its position in the level (kNone between levels)
    std::vector<u32> positions; // per position in the level: its canonical vertex
    std::vector<u32> vertex;    // per corner of the level: its position in the level
    std::vector<float3> faces;  // per triangle: unit normal (0: degenerate)
    std::vector<float> angles;  // per corner: the triangle's angle there
    std::vector<u32> offsets;   // per position in the level: its first entry of `incidence` (+1 at the end)
    std::vector<u32> incidence; // the level's corners by position
    std::vector<u32> shared;    // at one position, per own corner: its entry of `firsts` / `sums`
    std::vector<float3> firsts; // at one position: the normals shared, their first corner's and sum
    std::vector<float3> sums;
};

// Asks for the cache line at `p` ahead of its use.
void PrefetchLine(const void* p)
{
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p);
#else
    (void)p;
#endif
}

// atan2(y, x) for y >= 0 (the angle between two edges from the length of their cross product and their dot
// product) within 1e-5 radians.
float EdgeAngle(float y, float x)
{
    const float ax = std::abs(x);
    const float large = std::max(ax, y);
    if (!(large > 0.0f))
    {
        return 0.0f;
    }
    const float a = std::min(ax, y) / large;
    const float s = a * a;
    float r = ((-0.0464964749f * s + 0.15931422f) * s - 0.327622764f) * s * a + a;
    r = y > ax ? 1.57079637f - r : r;
    return x < 0.0f ? 3.14159274f - r : r;
}

// The encoded normals of one level's corners, `own` (its clusters' corners, cluster after cluster: source vertex
// indices), from the faces of those and of `context` (the coarsest clusters of earlier levels, which its border
// meets).
void LevelNormals(LevelNormalScratch& s, std::span<const float3> positions, std::span<const u32> canonical,
                  std::span<const u32> own, std::span<const u32> context, std::span<u32> normals)
{
    const size_t ownCorners = own.size();
    const size_t cornerCount = ownCorners + context.size();
    s.slot.resize(positions.size(), LevelNormalScratch::kNone); // kNone throughout: every level resets its own
    s.positions.clear();
    s.vertex.resize(cornerCount);
    s.angles.resize(cornerCount);
    s.faces.resize(cornerCount / 3);
    // A coarse level's corners name source vertices anywhere in the part (millions of them): nearly every lookup
    // would wait on memory, so the ones ahead are asked for first (position and canonical vertex, then its slot).
    constexpr size_t kAhead = 16;
    auto sourceOf = [&](size_t i) { return i < ownCorners ? own[i] : context[i - ownCorners]; };
    for (size_t i = 0; i < std::min(2 * kAhead, cornerCount); ++i)
    {
        PrefetchLine(&positions[sourceOf(i)]);
        PrefetchLine(&canonical[sourceOf(i)]);
    }
    for (size_t t = 0; t < cornerCount / 3; ++t)
    {
        float3 p[3];
        for (u32 k = 0; k < 3; ++k)
        {
            const size_t i = t * 3 + k;
            if (i + 2 * kAhead < cornerCount)
            {
                const u32 far = sourceOf(i + 2 * kAhead);
                PrefetchLine(&positions[far]);
                PrefetchLine(&canonical[far]);
            }
            if (i + kAhead < cornerCount)
            {
                PrefetchLine(&s.slot[canonical[sourceOf(i + kAhead)]]);
            }
            const u32 v = sourceOf(i);
            p[k] = positions[v];
            u32& slot = s.slot[canonical[v]];
            if (slot == LevelNormalScratch::kNone)
            {
                slot = u32(s.positions.size());
                s.positions.push_back(canonical[v]);
            }
            s.vertex[i] = slot;
        }
        const float3 n = hlsl::cross(p[1] - p[0], p[2] - p[0]);
        const float length = hlsl::length(n);
        s.faces[t] = length > 0.0f ? n / length : float3(0.0f);
        for (u32 k = 0; k < 3; ++k) // the angle at each corner (the edges' cross product is n at every one)
        {
            const float3 e1 = p[(k + 1) % 3] - p[k];
            const float3 e2 = p[(k + 2) % 3] - p[k];
            s.angles[t * 3 + k] = length > 0.0f ? EdgeAngle(length, hlsl::dot(e1, e2)) : 0.0f;
        }
    }
    for (const u32 v : s.positions)
    {
        s.slot[v] = LevelNormalScratch::kNone;
    }
    // The corners around each position (a counting sort).
    const size_t positionCount = s.positions.size();
    s.offsets.assign(positionCount + 1, 0);
    for (size_t i = 0; i < cornerCount; ++i)
    {
        ++s.offsets[s.vertex[i] + 1];
    }
    for (size_t v = 0; v < positionCount; ++v)
    {
        s.offsets[v + 1] += s.offsets[v];
    }
    s.incidence.resize(cornerCount);
    for (size_t i = 0; i < cornerCount; ++i)
    {
        s.incidence[s.offsets[s.vertex[i]]++] = u32(i);
    }
    for (size_t v = positionCount; v > 0; --v)
    {
        s.offsets[v] = s.offsets[v - 1];
    }
    s.offsets[0] = 0;
    // Per position: each own corner's normal from the faces there within the crease of its own, then those close
    // to each other shared.
    for (size_t v = 0; v < positionCount; ++v)
    {
        const u32 begin = s.offsets[v];
        const u32 end = s.offsets[v + 1];
        // Most positions are smooth: with every face within half the crease of their mean, every pair is within
        // the crease and every corner's faces are all of them.
        float3 all(0.0f);
        for (u32 j = begin; j < end; ++j)
        {
            const u32 corner = s.incidence[j];
            all += s.faces[corner / 3] * s.angles[corner];
        }
        if (hlsl::dot(all, all) > 0.0f)
        {
            const float3 mean = hlsl::normalize(all);
            u32 j = begin;
            while (j < end && hlsl::dot(s.faces[s.incidence[j] / 3], mean) >= kHalfCreaseCosine)
            {
                ++j;
            }
            if (j == end)
            {
                const u32 encoded = EncodeClusterNormal(mean);
                for (u32 k = begin; k < end; ++k)
                {
                    if (s.incidence[k] < ownCorners)
                    {
                        normals[s.incidence[k]] = encoded;
                    }
                }
                continue;
            }
        }
        s.firsts.clear();
        s.sums.clear();
        s.shared.clear();
        for (u32 j = begin; j < end; ++j)
        {
            const u32 corner = s.incidence[j];
            if (corner >= ownCorners)
            {
                continue;
            }
            const float3 face = s.faces[corner / 3];
            float3 sum(0.0f);
            for (u32 k = begin; k < end; ++k)
            {
                const u32 other = s.incidence[k];
                const float3 f = s.faces[other / 3];
                if (hlsl::dot(face, f) >= kCreaseCosine)
                {
                    sum += f * s.angles[other];
                }
            }
            // A degenerate triangle (no face of its own) takes every face around.
            float3 n = hlsl::dot(sum, sum) > 0.0f ? sum : (hlsl::dot(face, face) > 0.0f ? face : all);
            n = hlsl::dot(n, n) > 0.0f ? hlsl::normalize(n) : float3(0.0f, 0.0f, 1.0f);
            u32 k = 0;
            while (k < s.firsts.size() && hlsl::dot(s.firsts[k], n) < kShareCosine)
            {
                ++k;
            }
            if (k == s.firsts.size())
            {
                s.firsts.push_back(n);
                s.sums.push_back(float3(0.0f));
            }
            s.sums[k] += n;
            s.shared.push_back(k);
        }
        u32 next = 0;
        for (u32 j = begin; j < end; ++j)
        {
            const u32 corner = s.incidence[j];
            if (corner < ownCorners)
            {
                normals[corner] = EncodeClusterNormal(s.sums[s.shared[next++]]);
            }
        }
    }
}

// Writing a cluster: one vertex per source vertex, with the normal most of its corners in the cluster share (the
// side of a crease most of its triangles lie on); the corners on another side take their triangle's face normal
// instead, a bit each in a byte per triangle after the triangles. (Splitting such vertices instead, one per side,
// took the coarse levels from 0.9 to up to 2 vertices per triangle, and the memory-driven level of detail of a
// close-up at 2576 x 1683 from 1.9 to 2.7 times coarser.)
struct ClusterWriteScratch
{
    std::vector<u32> localVertices; // clodLocalIndices: source vertex per local vertex
    std::vector<u8> localTriangles; // and local vertex per corner
    std::vector<u32> vertexNormal;  // per local vertex, encoded
    std::vector<u32> candidates;    // per local vertex, its corners' distinct normals and how many share each
    std::vector<u32> counts;
    std::vector<u32>
        firstCandidate; // per local vertex: its first entry of `candidates` (a list through `nextCandidate`)
    std::vector<u32> nextCandidate;
};

// A cluster's texture coordinates (gpu::ClusterUvRange, then a uint per local vertex) at `out`: unorm16 over the
// cluster's own range. Returns the largest error the quantization made.
float WriteClusterUvs(std::span<const hlsl::float2> uvs, std::span<const u32> localVertices, u8* out)
{
    hlsl::float2 lo(std::numeric_limits<float>::max());
    hlsl::float2 hi(-std::numeric_limits<float>::max());
    for (const u32 v : localVertices)
    {
        lo = hlsl::float2(std::min(lo.x, uvs[v].x), std::min(lo.y, uvs[v].y));
        hi = hlsl::float2(std::max(hi.x, uvs[v].x), std::max(hi.y, uvs[v].y));
    }
    gpu::ClusterUvRange range;
    range.offset = lo;
    range.scale = (hi - lo) / 65535.0f;
    std::memcpy(out, &range, sizeof(range));
    auto quantize = [](float value, float low, float scale)
    { return scale > 0.0f ? u32(std::clamp(std::lround((value - low) / scale), 0l, 65535l)) : 0u; };
    float error = 0.0f;
    for (size_t i = 0; i < localVertices.size(); ++i)
    {
        const hlsl::float2 uv = uvs[localVertices[i]];
        const u32 packed = quantize(uv.x, lo.x, range.scale.x) | quantize(uv.y, lo.y, range.scale.y) << 16;
        std::memcpy(out + sizeof(range) + i * 4, &packed, 4);
        const hlsl::float2 decoded = gpu::ClusterDecodeUv(range, packed);
        error = std::max({error, std::abs(decoded.x - uv.x), std::abs(decoded.y - uv.y)});
    }
    return error;
}

void WriteCluster(ClusterWriteScratch& s, std::span<const float3> positions, std::span<const hlsl::float2> uvs,
                  std::span<const u32> corners, std::span<const u32> normals, std::vector<u8>& geometry,
                  size_t groupStart, ClusterRecord& record, float& uvError, const std::string& meshName)
{
    constexpr u32 kNone = ~0u;
    const size_t cornerCount = corners.size();
    const size_t triangleCount = cornerCount / 3;
    s.localVertices.resize(cornerCount);
    s.localTriangles.resize(cornerCount);
    const size_t localCount =
        clodLocalIndices(s.localVertices.data(), s.localTriangles.data(), corners.data(), cornerCount);
    AIR_CHECK(localCount <= gpu::kClusterMaxVertices && triangleCount <= gpu::kClusterMaxTriangles,
              "mesh '{}': a cluster of {} triangles and {} vertices", meshName, triangleCount, localCount);
    // Each local vertex's distinct corner normals, counted; the most common is the vertex's.
    s.candidates.clear();
    s.counts.clear();
    s.nextCandidate.clear();
    s.firstCandidate.assign(localCount, kNone);
    for (size_t i = 0; i < cornerCount; ++i)
    {
        const u32 local = s.localTriangles[i];
        u32 c = s.firstCandidate[local];
        while (c != kNone && s.candidates[c] != normals[i])
        {
            c = s.nextCandidate[c];
        }
        if (c == kNone)
        {
            c = u32(s.candidates.size());
            s.candidates.push_back(normals[i]);
            s.counts.push_back(0);
            s.nextCandidate.push_back(s.firstCandidate[local]);
            s.firstCandidate[local] = c;
        }
        ++s.counts[c];
    }
    s.vertexNormal.resize(localCount);
    for (size_t v = 0; v < localCount; ++v)
    {
        u32 best = s.firstCandidate[v];
        for (u32 c = s.nextCandidate[best]; c != kNone; c = s.nextCandidate[c])
        {
            best = s.counts[c] > s.counts[best] ? c : best;
        }
        s.vertexNormal[v] = s.candidates[best];
    }
    const size_t at = geometry.size();
    const size_t vertexBytes = localCount * sizeof(gpu::ClusterVertex);
    const size_t uvBytes = uvs.empty() ? 0 : sizeof(gpu::ClusterUvRange) + localCount * 4;
    record.vertexOffset = u32(at - groupStart);
    record.vertexCount = u16(localCount);
    record.triangleCount = u16(triangleCount);
    record.indexOffset = u32(at + vertexBytes + uvBytes - groupStart);
    geometry.resize(at + vertexBytes + uvBytes + cornerCount + triangleCount);
    u8* out = geometry.data() + at;
    for (size_t v = 0; v < localCount; ++v)
    {
        gpu::ClusterVertex vertex;
        vertex.position = positions[s.localVertices[v]];
        vertex.normal = s.vertexNormal[v];
        std::memcpy(out + v * sizeof(vertex), &vertex, sizeof(vertex));
    }
    if (!uvs.empty())
    {
        uvError = std::max(
            uvError, WriteClusterUvs(uvs, std::span<const u32>(s.localVertices).first(localCount), out + vertexBytes));
        out += uvBytes; // the triangles follow the texture coordinates
    }
    for (size_t i = 0; i < cornerCount; ++i)
    {
        out[vertexBytes + i] = s.localTriangles[i];
    }
    for (size_t t = 0; t < triangleCount; ++t) // the corners on another side (ClusterShared.h)
    {
        u8 flags = 0;
        for (u32 k = 0; k < 3; ++k)
        {
            const size_t i = t * 3 + k;
            flags |= normals[i] != s.vertexNormal[s.localTriangles[i]] ? u8(1u << k) : u8(0);
        }
        out[vertexBytes + cornerCount + t] = flags;
    }
    geometry.resize(groupStart + (geometry.size() - groupStart + 15) / 16 * 16, 0); // 16-byte vertices next
}
#endif

// The sphere around every sphere of `bounds` (centre of their box), with the largest error.
ClusterLodBounds MergeBounds(std::span<const ClusterLodBounds> bounds)
{
    ClusterLodBounds merged;
    if (bounds.empty())
    {
        return merged;
    }
    float3 lo(std::numeric_limits<float>::max());
    float3 hi(-std::numeric_limits<float>::max());
    for (const ClusterLodBounds& b : bounds)
    {
        lo = hlsl::min(lo, b.center - float3(b.radius));
        hi = hlsl::max(hi, b.center + float3(b.radius));
        merged.error = std::max(merged.error, b.error);
    }
    merged.center = (lo + hi) * 0.5f;
    for (const ClusterLodBounds& b : bounds)
    {
        merged.radius = std::max(merged.radius, hlsl::length(b.center - merged.center) + b.radius);
    }
    return merged;
}

// --- Measured simplification error ---------------------------------------------------------------------
// clusterlod records the simplifier's estimate of each simplification's error, which can be far too small:
// quadrics do not see a thin feature collapse along its length (a post, the neck under a lantern), and the
// sloppy fallback, taken where regular simplification gets stuck, merges disconnected pieces (leaves on a
// floor) into triangles spanning the gaps between them. A level of detail chosen by such an error shows what
// the simplification did over many pixels. So every group's error is raised to the deviation measured
// between its clusters and the clusters simplified from them, both ways.

float SegmentDistanceSquared(float3 p, float3 a, float3 b)
{
    const float3 ab = b - a;
    const float length2 = hlsl::dot(ab, ab);
    const float t = length2 > 0.0f ? std::clamp(hlsl::dot(p - a, ab) / length2, 0.0f, 1.0f) : 0.0f;
    const float3 d = p - (a + ab * t);
    return hlsl::dot(d, d);
}

// Ericson, Real-Time Collision Detection, 5.1.5; degenerate triangles by their edges.
float TriangleDistanceSquared(float3 p, float3 a, float3 b, float3 c)
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 n = hlsl::cross(ab, ac);
    if (hlsl::dot(n, n) <= 1e-30f)
    {
        return std::min(
            {SegmentDistanceSquared(p, a, b), SegmentDistanceSquared(p, b, c), SegmentDistanceSquared(p, c, a)});
    }
    float3 closest;
    const float3 ap = p - a;
    const float d1 = hlsl::dot(ab, ap);
    const float d2 = hlsl::dot(ac, ap);
    const float3 bp = p - b;
    const float d3 = hlsl::dot(ab, bp);
    const float d4 = hlsl::dot(ac, bp);
    const float3 cp = p - c;
    const float d5 = hlsl::dot(ab, cp);
    const float d6 = hlsl::dot(ac, cp);
    const float vc = d1 * d4 - d3 * d2;
    const float vb = d5 * d2 - d1 * d6;
    const float va = d3 * d6 - d5 * d4;
    if (d1 <= 0.0f && d2 <= 0.0f)
    {
        closest = a;
    }
    else if (d3 >= 0.0f && d4 <= d3)
    {
        closest = b;
    }
    else if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        closest = a + ab * (d1 / (d1 - d3));
    }
    else if (d6 >= 0.0f && d5 <= d6)
    {
        closest = c;
    }
    else if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        closest = a + ac * (d2 / (d2 - d6));
    }
    else if (va <= 0.0f && d4 - d3 >= 0.0f && d5 - d6 >= 0.0f)
    {
        closest = b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    else
    {
        const float scale = 1.0f / (va + vb + vc);
        closest = a + ab * (vb * scale) + ac * (vc * scale);
    }
    const float3 d = p - closest;
    return hlsl::dot(d, d);
}

// The point of triangle abc nearest p, as the barycentrics of b and c (as TriangleDistanceSquared; a degenerate
// triangle by its edges); returns its squared distance.
float TriangleClosest(float3 p, float3 a, float3 b, float3 c, hlsl::float2& bary)
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 n = hlsl::cross(ab, ac);
    auto onSegment = [&](float3 from, float3 to)
    {
        const float3 d = to - from;
        const float length2 = hlsl::dot(d, d);
        return length2 > 0.0f ? std::clamp(hlsl::dot(p - from, d) / length2, 0.0f, 1.0f) : 0.0f;
    };
    if (hlsl::dot(n, n) <= 1e-30f)
    {
        const float tab = onSegment(a, b);
        const float tbc = onSegment(b, c);
        const float tca = onSegment(c, a);
        const hlsl::float2 candidates[3] = {{tab, 0.0f}, {1.0f - tbc, tbc}, {0.0f, 1.0f - tca}};
        float best = std::numeric_limits<float>::max();
        for (const hlsl::float2& candidate : candidates)
        {
            const float3 d = p - (a + ab * candidate.x + ac * candidate.y);
            if (hlsl::dot(d, d) < best)
            {
                best = hlsl::dot(d, d);
                bary = candidate;
            }
        }
        return best;
    }
    const float3 ap = p - a;
    const float d1 = hlsl::dot(ab, ap);
    const float d2 = hlsl::dot(ac, ap);
    const float3 bp = p - b;
    const float d3 = hlsl::dot(ab, bp);
    const float d4 = hlsl::dot(ac, bp);
    const float3 cp = p - c;
    const float d5 = hlsl::dot(ab, cp);
    const float d6 = hlsl::dot(ac, cp);
    const float vc = d1 * d4 - d3 * d2;
    const float vb = d5 * d2 - d1 * d6;
    const float va = d3 * d6 - d5 * d4;
    if (d1 <= 0.0f && d2 <= 0.0f)
    {
        bary = {0.0f, 0.0f};
    }
    else if (d3 >= 0.0f && d4 <= d3)
    {
        bary = {1.0f, 0.0f};
    }
    else if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        bary = {d1 / (d1 - d3), 0.0f};
    }
    else if (d6 >= 0.0f && d5 <= d6)
    {
        bary = {0.0f, 1.0f};
    }
    else if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        bary = {0.0f, d2 / (d2 - d6)};
    }
    else if (va <= 0.0f && d4 - d3 >= 0.0f && d5 - d6 >= 0.0f)
    {
        const float t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        bary = {1.0f - t, t};
    }
    else
    {
        const float scale = 1.0f / (va + vb + vc);
        bary = {vb * scale, vc * scale};
    }
    const float3 d = p - (a + ab * bary.x + ac * bary.y);
    return hlsl::dot(d, d);
}

float BoxDistanceSquared(float3 p, float3 lo, float3 hi)
{
    const float3 d = hlsl::max(hlsl::max(lo - p, p - hi), float3(0.0f));
    return hlsl::dot(d, d);
}

float Axis(float3 v, int axis)
{
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

// A position by its bits: the clusters' positions are the source's, so a vertex shared by clusters is equal.
struct PositionKey
{
    u32 x, y, z;
    bool operator==(const PositionKey&) const = default;
};

// Vertices by position: open addressing in arrays kept from group to group (no allocation per vertex).
class VertexTable
{
public:
    void Reset(size_t count)
    {
        size_t size = 16;
        while (size < count * 2)
        {
            size *= 2;
        }
        mKeys.resize(size);
        mValues.assign(size, kEmpty);
        mMask = size - 1;
    }
    // The id of the vertex at `key`, `next` when it is new.
    u32 FindOrAdd(const PositionKey& key, u32 next)
    {
        for (size_t i = Hash(key) & mMask;; i = (i + 1) & mMask)
        {
            if (mValues[i] == kEmpty)
            {
                mKeys[i] = key;
                mValues[i] = next;
                return next;
            }
            if (mKeys[i] == key)
            {
                return mValues[i];
            }
        }
    }
    // The id of the vertex at `key`, kEmpty when there is none.
    u32 Find(const PositionKey& key) const
    {
        for (size_t i = Hash(key) & mMask;; i = (i + 1) & mMask)
        {
            if (mValues[i] == kEmpty || mKeys[i] == key)
            {
                return mValues[i];
            }
        }
    }
    static constexpr u32 kEmpty = ~0u;

private:
    static size_t Hash(const PositionKey& key)
    {
        u64 h = u64(key.x) * 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 31) ^ u64(key.y)) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 27) ^ u64(key.z)) * 0x94D049BB133111EBull;
        return size_t(h ^ (h >> 31));
    }
    std::vector<PositionKey> mKeys;
    std::vector<u32> mValues;
    size_t mMask = 0;
};

// Distances from points to a set of triangles (3 corners each): a binary tree of boxes split at the median.
class TriangleDistance
{
public:
    void Build(std::span<const float3> corners)
    {
        mCorners = corners;
        const u32 count = u32(corners.size() / 3);
        mOrder.resize(count);
        mCentres.resize(count);
        for (u32 t = 0; t < count; ++t)
        {
            mOrder[t] = t;
            mCentres[t] = (corners[t * 3] + corners[t * 3 + 1] + corners[t * 3 + 2]) * (1.0f / 3.0f);
        }
        mNodes.clear();
        mTodo.clear();
        if (count == 0)
        {
            return;
        }
        mNodes.push_back({});
        mTodo.push_back({0, 0, count});
        while (!mTodo.empty())
        {
            const Range r = mTodo.back();
            mTodo.pop_back();
            float3 lo(std::numeric_limits<float>::max());
            float3 hi(-std::numeric_limits<float>::max());
            float3 centreLo = lo;
            float3 centreHi = hi;
            for (u32 i = r.begin; i < r.end; ++i)
            {
                const u32 t = mOrder[i];
                for (u32 k = 0; k < 3; ++k)
                {
                    lo = hlsl::min(lo, corners[t * 3 + k]);
                    hi = hlsl::max(hi, corners[t * 3 + k]);
                }
                centreLo = hlsl::min(centreLo, mCentres[t]);
                centreHi = hlsl::max(centreHi, mCentres[t]);
            }
            mNodes[r.node].lo = lo;
            mNodes[r.node].hi = hi;
            if (r.end - r.begin <= kLeafTriangles)
            {
                mNodes[r.node].first = r.begin;
                mNodes[r.node].count = r.end - r.begin;
                continue;
            }
            const float3 extent = centreHi - centreLo;
            const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : (extent.y >= extent.z ? 1 : 2);
            const u32 mid = (r.begin + r.end) / 2;
            std::nth_element(mOrder.begin() + r.begin, mOrder.begin() + mid, mOrder.begin() + r.end,
                             [&](u32 x, u32 y) { return Axis(mCentres[x], axis) < Axis(mCentres[y], axis); });
            const u32 left = u32(mNodes.size());
            mNodes.push_back({});
            mNodes.push_back({});
            mNodes[r.node].first = left;
            mNodes[r.node].count = 0;
            mTodo.push_back({left, r.begin, mid});
            mTodo.push_back({left + 1, mid, r.end});
        }
    }

    // The distance from p to the nearest triangle; once some triangle is found within `enough`, a distance no
    // more than that (the caller only needs to know the point is no farther).
    float Query(float3 p, float enough) const
    {
        if (mNodes.empty())
        {
            return std::numeric_limits<float>::max();
        }
        const float enough2 = enough * enough;
        float best = std::numeric_limits<float>::max();
        u32 stack[64];
        u32 size = 0;
        stack[size++] = 0;
        while (size > 0)
        {
            const Node& node = mNodes[stack[--size]];
            if (BoxDistanceSquared(p, node.lo, node.hi) >= best)
            {
                continue;
            }
            if (node.count > 0)
            {
                for (u32 i = node.first; i < node.first + node.count; ++i)
                {
                    const u32 t = mOrder[i];
                    best = std::min(
                        best, TriangleDistanceSquared(p, mCorners[t * 3], mCorners[t * 3 + 1], mCorners[t * 3 + 2]));
                }
                if (best <= enough2)
                {
                    return std::sqrt(best);
                }
                continue;
            }
            const Node& l = mNodes[node.first];
            const Node& r = mNodes[node.first + 1];
            const bool leftNearer = BoxDistanceSquared(p, l.lo, l.hi) <= BoxDistanceSquared(p, r.lo, r.hi);
            AIR_DCHECK(size + 2 <= std::size(stack), "triangle tree deeper than its stack");
            stack[size++] = leftNearer ? node.first + 1 : node.first; // the nearer child is visited first
            stack[size++] = leftNearer ? node.first : node.first + 1;
        }
        return std::sqrt(best);
    }

    // Calls f(triangle) for the triangles whose boxes lie within `radius` of p, until f returns false.
    template <typename F> void Near(float3 p, float radius, const F& f) const
    {
        if (mNodes.empty())
        {
            return;
        }
        const float radius2 = radius * radius;
        u32 stack[64];
        u32 size = 0;
        stack[size++] = 0;
        while (size > 0)
        {
            const Node& node = mNodes[stack[--size]];
            if (BoxDistanceSquared(p, node.lo, node.hi) > radius2)
            {
                continue;
            }
            for (u32 i = node.first; node.count > 0 && i < node.first + node.count; ++i)
            {
                if (!f(mOrder[i]))
                {
                    return;
                }
            }
            if (node.count == 0)
            {
                AIR_DCHECK(size + 2 <= std::size(stack), "triangle tree deeper than its stack");
                stack[size++] = node.first;
                stack[size++] = node.first + 1;
            }
        }
    }

private:
    static constexpr u32 kLeafTriangles = 4;
    struct Node
    {
        float3 lo, hi;
        u32 first = 0; // a leaf's first entry of mOrder; an inner node's left child (the right one follows it)
        u32 count = 0; // a leaf's triangles; 0: an inner node
    };
    struct Range
    {
        u32 node, begin, end;
    };
    std::span<const float3> mCorners;
    std::vector<u32> mOrder;
    std::vector<float3> mCentres;
    std::vector<Node> mNodes;
    std::vector<Range> mTodo;
};

// What measuring a group needs: one per thread.
struct MeasureScratch
{
    std::vector<float3> aCorners;
    std::vector<u32> aVertexIds; // per corner of A, its vertex (by position)
    std::vector<float3> aVertices;
    std::vector<u32> parent; // union-find over A's vertices: its pieces
    std::vector<float3> pieceLo;
    std::vector<float3> pieceHi;
    VertexTable vertexIds;
    std::vector<u8> kept; // per vertex of A: one of B's too (no distance to measure)
    std::vector<float3> bCorners;
    std::vector<float3> bPoints;
    TriangleDistance toA;
    TriangleDistance toB;
    // The texture's displacement (textured parts): A's and B's corners' texture coordinates, B's points' (bPoints).
    std::vector<hlsl::float2> aUvs;
    std::vector<hlsl::float2> bUvs;
    std::vector<hlsl::float2> bPointUvs;
    bool textureRaised = false; // the last group's texture moved further than its surface

    u32 Find(u32 v)
    {
        while (parent[v] != v)
        {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    }
    float PieceSize(u32 v)
    {
        const u32 piece = Find(v);
        return 0.5f * hlsl::length(pieceHi[piece] - pieceLo[piece]);
    }
};

float3 ClusterPosition(const ClusterRecord& r, std::span<const u8> bytes, u32 v)
{
    gpu::ClusterVertex vertex;
    std::memcpy(&vertex, bytes.data() + r.vertexOffset + v * sizeof(vertex), sizeof(vertex));
    return vertex.position;
}

hlsl::float2 ClusterUv(const ClusterRecord& r, std::span<const u8> bytes, u32 v)
{
    gpu::ClusterUvRange range;
    std::memcpy(&range, bytes.data() + r.UvOffset(), sizeof(range));
    u32 packed = 0;
    std::memcpy(&packed, bytes.data() + r.UvOffset() + sizeof(range) + v * 4, 4);
    return gpu::ClusterDecodeUv(range, packed);
}

// Half a texel of a 4096-texel texture, in texture coordinates: closer coordinates show the same texel.
constexpr float kTexelCoordinate = 0.5f / 4096.0f;

// Where on triangle (corners p[3], texture coordinates t[3]) the texture coordinates `delta` away from those of a point
// of it lie, relative to that point (its texture mapping's Jacobian times delta); false for a triangle whose texture
// coordinates span next to no area, on which no texel lies alone.
bool TextureOffset(const float3* p, const hlsl::float2* t, hlsl::float2 delta, float3& offset)
{
    const hlsl::float2 d1 = t[1] - t[0];
    const hlsl::float2 d2 = t[2] - t[0];
    const float det = d1.x * d2.y - d1.y * d2.x;
    if (!(std::abs(det) > 1e-4f * (hlsl::dot(d1, d1) + hlsl::dot(d2, d2))))
    {
        return false;
    }
    const float alpha = (d2.y * delta.x - d2.x * delta.y) / det;
    const float beta = (d1.x * delta.y - d1.y * delta.x) / det;
    offset = (p[1] - p[0]) * alpha + (p[2] - p[0]) * beta;
    return true;
}

// The texture's displacement between a group's clusters (A) and the clusters simplified from them (B). At a corner of
// A, B shows the texture coordinates of its nearest point (of the triangles about as near, the closest coordinates:
// on a seam, the side that has them); the texel with those coordinates lies on A that far from the corner, along A's
// triangle there. The same from B's triangle centres and longest edges' midpoints to A, along B's triangle. The
// correspondence is the surfaces' own, so charts that share coordinates (mirrored or repeated parts) stay apart, and
// coordinates further apart than both triangles span are another chart's (what lies nearest changed, the surface's
// deviation: a detail sunk into the wall behind it shows the wall's texture), not a displacement. Coordinates within
// half a texel of a 4096-texel texture (kTexelCoordinate) count as the same: a part mapped to a few texels (a colour of
// an atlas) does not move. A displacement is at most the size of B's triangle there (whose corners' coordinates its
// texels interpolate) and, for A's corners, of their piece, as for the surface (MeasureGroup, whose scratch holds both
// surfaces' corners and trees). At least `measured`, which also ends most searches early.
template <typename BytesOf>
float MeasureTexture(MeasureScratch& s, const ClusteredMesh& mesh, const ClusterGroup& group, std::span<const u8> bytes,
                     std::span<const u32> simplified, const BytesOf& bytesOf, float measured)
{
    s.aUvs.clear();
    for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
    {
        const ClusterRecord& r = mesh.clusters[c];
        for (u32 t = 0; t < r.triangleCount * 3u; ++t)
        {
            s.aUvs.push_back(ClusterUv(r, bytes, bytes[r.indexOffset + t]));
        }
    }
    s.bUvs.clear();
    s.bPointUvs.clear();
    for (u32 c : simplified)
    {
        const ClusterRecord& r = mesh.clusters[c];
        const std::span<const u8> other = bytesOf(c);
        for (u32 t = 0; t < r.triangleCount; ++t)
        {
            const u8* i = other.data() + r.indexOffset + t * 3;
            const hlsl::float2 uv[3] = {ClusterUv(r, other, i[0]), ClusterUv(r, other, i[1]),
                                        ClusterUv(r, other, i[2])};
            s.bUvs.insert(s.bUvs.end(), {uv[0], uv[1], uv[2]});
            // As MeasureGroup's bPoints: the centre, then the longest edge's midpoint.
            const float3 a = ClusterPosition(r, other, i[0]);
            const float3 b = ClusterPosition(r, other, i[1]);
            const float3 c3 = ClusterPosition(r, other, i[2]);
            const float ab = hlsl::dot(b - a, b - a);
            const float bc = hlsl::dot(c3 - b, c3 - b);
            const float ca = hlsl::dot(a - c3, a - c3);
            const hlsl::float2 longest = ab >= bc && ab >= ca
                                             ? (uv[0] + uv[1]) * 0.5f
                                             : (bc >= ca ? (uv[1] + uv[2]) * 0.5f : (uv[2] + uv[0]) * 0.5f);
            s.bPointUvs.insert(s.bPointUvs.end(), {(uv[0] + uv[1] + uv[2]) * (1.0f / 3.0f), longest});
        }
    }
    // How far from point `at` (on triangle `own` of `ownCorners` / `ownUvs`, texture coordinates `uv`) the texel lies
    // that the other surface shows there: the other surface's triangles about as near as its nearest.
    auto displacement = [&](const TriangleDistance& other, std::span<const float3> otherCorners,
                            std::span<const hlsl::float2> otherUvs, float3 at, hlsl::float2 uv,
                            std::span<const float3> ownCorners, std::span<const hlsl::float2> ownUvs, u32 own)
    {
        const float3* p = ownCorners.data() + size_t(own) * 3;
        const hlsl::float2* t = ownUvs.data() + size_t(own) * 3;
        auto longest = [](const float3* c)
        { return std::max({hlsl::length(c[1] - c[0]), hlsl::length(c[2] - c[1]), hlsl::length(c[0] - c[2])}); };
        const float edge = longest(p);
        auto longestUv = [](const hlsl::float2* c)
        { return std::max({hlsl::length(c[1] - c[0]), hlsl::length(c[2] - c[1]), hlsl::length(c[0] - c[2])}); };
        const float uvEdge = longestUv(t);
        const float radius = other.Query(at, 0.0f) * 1.001f + 1e-3f * edge + 1e-9f;
        float best = std::numeric_limits<float>::max();
        other.Near(at, radius,
                   [&](u32 candidate)
                   {
                       const float3* q = otherCorners.data() + size_t(candidate) * 3;
                       hlsl::float2 bary;
                       if (TriangleClosest(at, q[0], q[1], q[2], bary) > radius * radius)
                       {
                           return true;
                       }
                       const hlsl::float2* u = otherUvs.data() + size_t(candidate) * 3;
                       const hlsl::float2 delta = u[0] * (1.0f - bary.x - bary.y) + u[1] * bary.x + u[2] * bary.y - uv;
                       float3 offset;
                       if (std::abs(delta.x) <= kTexelCoordinate && std::abs(delta.y) <= kTexelCoordinate)
                       {
                           best = 0.0f;
                       }
                       else if (hlsl::length(delta) <= uvEdge + longestUv(u) && TextureOffset(p, t, delta, offset))
                       {
                           best = std::min({best, hlsl::length(offset), std::max(edge, longest(q))});
                       }
                       return best > measured; // within what was measured: it cannot raise it
                   });
        return best;
    };
    for (size_t i = 0; i < s.aCorners.size(); ++i)
    {
        if (s.kept[s.aVertexIds[i]] != 0)
        {
            continue; // a vertex of B too, with the same coordinates on the same side of a seam
        }
        const float d =
            displacement(s.toB, s.bCorners, s.bUvs, s.aCorners[i], s.aUvs[i], s.aCorners, s.aUvs, u32(i / 3));
        if (d > measured && d != std::numeric_limits<float>::max())
        {
            measured = std::min(d, std::max(measured, s.PieceSize(s.aVertexIds[i])));
        }
    }
    for (size_t i = 0; i < s.bPoints.size(); ++i)
    {
        const float d =
            displacement(s.toA, s.aCorners, s.aUvs, s.bPoints[i], s.bPointUvs[i], s.bCorners, s.bUvs, u32(i / 2));
        if (d > measured && d != std::numeric_limits<float>::max())
        {
            measured = d;
        }
    }
    return measured;
}

// The deviation between a group's clusters (A, in `bytes`) and the clusters simplified from them (B, each in
// bytesOf(cluster)), and at least `estimate` (the simplifier's): a search stops at any distance within the largest
// found so far, so most stop at their first leaf. A's vertices are measured to B, but no farther than the size of
// the piece of A they belong to: a small piece removed whole (a leaf) is an error of its size, not of its distance
// to what remains. B's triangle centres and longest edges' midpoints (where a triangle spanning a gap is farthest
// from A) are measured to A; B's vertices are A's.
template <typename BytesOf>
float MeasureGroup(MeasureScratch& s, const ClusteredMesh& mesh, const ClusterGroup& group, std::span<const u8> bytes,
                   std::span<const u32> simplified, const BytesOf& bytesOf, float estimate)
{
    s.aCorners.clear();
    s.aVertexIds.clear();
    s.aVertices.clear();
    s.vertexIds.Reset(size_t(group.triangleCount) * 3);
    for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
    {
        const ClusterRecord& r = mesh.clusters[c];
        for (u32 t = 0; t < r.triangleCount * 3u; ++t)
        {
            const float3 p = ClusterPosition(r, bytes, bytes[r.indexOffset + t]);
            const PositionKey key{std::bit_cast<u32>(p.x), std::bit_cast<u32>(p.y), std::bit_cast<u32>(p.z)};
            const u32 id = s.vertexIds.FindOrAdd(key, u32(s.aVertices.size()));
            if (id == s.aVertices.size())
            {
                s.aVertices.push_back(p);
            }
            s.aVertexIds.push_back(id);
            s.aCorners.push_back(p);
        }
    }
    // The pieces of A: its vertices joined by its triangles, and each piece's box.
    s.parent.resize(s.aVertices.size());
    for (u32 v = 0; v < s.parent.size(); ++v)
    {
        s.parent[v] = v;
    }
    for (size_t t = 0; t + 2 < s.aVertexIds.size(); t += 3)
    {
        const u32 x = s.Find(s.aVertexIds[t]);
        s.parent[s.Find(s.aVertexIds[t + 1])] = x;
        s.parent[s.Find(s.aVertexIds[t + 2])] = x;
    }
    s.pieceLo.assign(s.aVertices.size(), float3(std::numeric_limits<float>::max()));
    s.pieceHi.assign(s.aVertices.size(), float3(-std::numeric_limits<float>::max()));
    for (u32 v = 0; v < s.aVertices.size(); ++v)
    {
        const u32 piece = s.Find(v);
        s.pieceLo[piece] = hlsl::min(s.pieceLo[piece], s.aVertices[v]);
        s.pieceHi[piece] = hlsl::max(s.pieceHi[piece], s.aVertices[v]);
    }

    s.bCorners.clear();
    s.bPoints.clear();
    s.kept.assign(s.aVertices.size(), 0);
    for (u32 c : simplified)
    {
        const ClusterRecord& r = mesh.clusters[c];
        const std::span<const u8> other = bytesOf(c);
        for (u32 v = 0; v < r.vertexCount; ++v)
        {
            const float3 p = ClusterPosition(r, other, v);
            const u32 id =
                s.vertexIds.Find({std::bit_cast<u32>(p.x), std::bit_cast<u32>(p.y), std::bit_cast<u32>(p.z)});
            if (id != VertexTable::kEmpty)
            {
                s.kept[id] = 1;
            }
        }
        for (u32 t = 0; t < r.triangleCount; ++t)
        {
            const u8* i = other.data() + r.indexOffset + t * 3;
            const float3 a = ClusterPosition(r, other, i[0]);
            const float3 b = ClusterPosition(r, other, i[1]);
            const float3 c3 = ClusterPosition(r, other, i[2]);
            s.bCorners.insert(s.bCorners.end(), {a, b, c3});
            const float ab = hlsl::dot(b - a, b - a);
            const float bc = hlsl::dot(c3 - b, c3 - b);
            const float ca = hlsl::dot(a - c3, a - c3);
            const float3 longest =
                ab >= bc && ab >= ca ? (a + b) * 0.5f : (bc >= ca ? (b + c3) * 0.5f : (c3 + a) * 0.5f);
            s.bPoints.insert(s.bPoints.end(), {(a + b + c3) * (1.0f / 3.0f), longest});
        }
    }
    s.toA.Build(s.aCorners);
    s.toB.Build(s.bCorners);
    float measured = estimate;
    for (u32 v = 0; v < s.aVertices.size(); ++v)
    {
        if (s.kept[v] != 0)
        {
            continue;
        }
        const float cap = s.PieceSize(v);
        if (cap > measured)
        {
            measured = std::max(measured, std::min(s.toB.Query(s.aVertices[v], measured), cap));
        }
    }
    for (const float3& p : s.bPoints)
    {
        measured = std::max(measured, s.toA.Query(p, measured));
    }
    if (mesh.clusters[group.firstCluster].HasUvs()) // a part's clusters all have texture coordinates or none
    {
        const float surface = measured;
        measured = MeasureTexture(s, mesh, group, bytes, simplified, bytesOf, measured);
        s.textureRaised = measured > surface;
    }
    return measured;
}

// Raises the errors of a part's groups ([groupBase, the mesh's last group]) to the deviation measured between
// each group's clusters and the clusters simplified from them (MeasureGroup, the groups in parallel), then keeps
// the errors growing with coarseness.
void MeasureSimplificationErrors(ClusteredMesh& mesh, u32 groupBase, std::span<const u8> geometry, u64 geometryBase)
{
    const u32 groupEnd = u32(mesh.groups.size());
    if (groupEnd <= groupBase)
    {
        return;
    }
    const u32 clusterBase = mesh.groups[groupBase].firstCluster;
    std::vector<u32> groupOf(mesh.clusters.size() - clusterBase);
    std::vector<std::vector<u32>> simplifiedFrom(groupEnd - groupBase);
    for (u32 g = groupBase; g < groupEnd; ++g)
    {
        const ClusterGroup& group = mesh.groups[g];
        for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
        {
            groupOf[c - clusterBase] = g;
            const u32 refined = mesh.clusters[c].refined;
            if (refined != gpu::kInvalidIndex)
            {
                simplifiedFrom[refined - groupBase].push_back(c);
            }
        }
    }
    auto groupBytes = [&](u32 g)
    {
        const ClusterGroup& group = mesh.groups[g];
        return geometry.subspan(size_t(group.geometryOffset - geometryBase), group.geometryBytes);
    };
    auto clusterBytes = [&](u32 c) { return groupBytes(groupOf[c - clusterBase]); };

    std::vector<float> measured(groupEnd - groupBase, 0.0f);
    std::vector<u8> textureRaised(groupEnd - groupBase, 0);
    std::vector<MeasureScratch> scratch;
    TaskSystem::Current().ParallelForWithContext(
        groupEnd - groupBase, scratch,
        [&](MeasureScratch& s, u32 i)
        {
            const ClusterGroup& group = mesh.groups[groupBase + i];
            s.textureRaised = false;
            measured[i] = group.IsCoarsest() || simplifiedFrom[i].empty()
                              ? group.simplified.error
                              : MeasureGroup(s, mesh, group, groupBytes(groupBase + i), simplifiedFrom[i], clusterBytes,
                                             group.simplified.error);
            textureRaised[i] = s.textureRaised ? 1 : 0;
        },
        4);
    for (u32 g = groupBase; g < groupEnd; ++g)
    {
        if (measured[g - groupBase] > mesh.groups[g].simplified.error)
        {
            mesh.groups[g].simplified.error = measured[g - groupBase];
            ++mesh.errorsRaised;
            mesh.textureErrorsRaised += textureRaised[g - groupBase];
        }
    }
    // What replaces a group is never finer than it: a group's clusters were simplified from groups before it.
    for (u32 g = groupBase; g < groupEnd; ++g)
    {
        ClusterGroup& group = mesh.groups[g];
        if (group.IsCoarsest())
        {
            continue;
        }
        for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
        {
            const u32 refined = mesh.clusters[c].refined;
            if (refined != gpu::kInvalidIndex)
            {
                group.simplified.error = std::max(group.simplified.error, mesh.groups[refined].simplified.error);
            }
        }
    }
}

constexpr u64 kCacheMagic = 0x3130554C43524941ull; // "AIRCLU01"

struct CacheFooter
{
    u64 metadataOffset = 0;
    u64 metadataBytes = 0;
    u64 fingerprint = 0;
    u32 version = 0;
    u32 meshCount = 0;
    u64 magic = kCacheMagic;
};

// Metadata serialisation: plain arrays with counts.
class Writer
{
public:
    std::vector<u8> bytes;
    template <typename T> void Pod(const T& v)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        const u8* p = reinterpret_cast<const u8*>(&v);
        bytes.insert(bytes.end(), p, p + sizeof(T));
    }
    template <typename T> void Array(const std::vector<T>& v)
    {
        Pod(u64(v.size()));
        const u8* p = reinterpret_cast<const u8*>(v.data());
        bytes.insert(bytes.end(), p, p + v.size() * sizeof(T));
    }
    void String(const std::string& s)
    {
        Pod(u64(s.size()));
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
};

class Reader
{
public:
    explicit Reader(std::span<const u8> bytes) : mBytes(bytes) {}
    bool ok = true;
    template <typename T> T Pod()
    {
        T v{};
        if (mOffset + sizeof(T) > mBytes.size())
        {
            ok = false;
            return v;
        }
        std::memcpy(&v, mBytes.data() + mOffset, sizeof(T));
        mOffset += sizeof(T);
        return v;
    }
    template <typename T> std::vector<T> Array()
    {
        const u64 count = Pod<u64>();
        std::vector<T> v;
        if (!ok || count > (mBytes.size() - mOffset) / std::max<size_t>(sizeof(T), 1))
        {
            ok = false;
            return v;
        }
        v.resize(count);
        std::memcpy(v.data(), mBytes.data() + mOffset, count * sizeof(T));
        mOffset += count * sizeof(T);
        return v;
    }
    std::string String()
    {
        const u64 count = Pod<u64>();
        if (!ok || count > mBytes.size() - mOffset)
        {
            ok = false;
            return {};
        }
        std::string s(reinterpret_cast<const char*>(mBytes.data() + mOffset), count);
        mOffset += count;
        return s;
    }

private:
    std::span<const u8> mBytes;
    u64 mOffset = 0;
};

void WriteMesh(Writer& w, const ClusteredMesh& m)
{
    w.String(m.name);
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

ClusteredMesh ReadMesh(Reader& r)
{
    ClusteredMesh m;
    m.name = r.String();
    m.partMaterials = r.Array<u32>();
    m.groups = r.Array<ClusterGroup>();
    m.clusters = r.Array<ClusterRecord>();
    m.parents = r.Array<u32>();
    m.nodes = r.Array<ClusterNode>();
    m.roots = r.Array<u32>();
    m.fine = r.Pod<ClusterLodBounds>();
    m.originalTriangles = r.Pod<u64>();
    m.boundsMin = r.Pod<float3>();
    m.boundsMax = r.Pod<float3>();
    return m;
}

} // namespace

u32 LeafLevelsVersion(std::span<const float3> positions, std::span<const u32> indices)
{
#if AIR_WITH_MESHOPTIMIZER
    // As LeafCardLevels finds the pieces: by shared positions.
    std::vector<u32> first(positions.size());
    if (!positions.empty())
    {
        meshopt_generatePositionRemap(first.data(), &positions[0].x, positions.size(), sizeof(float3));
    }
    for (size_t i = 0; i < indices.size(); ++i)
    {
        if (indices[i] / 4 != i / 6 || first[indices[i]] / 4 != i / 6)
        {
            return kLeafLevelsVersion;
        }
    }
#else
    (void)positions;
    (void)indices;
#endif
    return 0;
}

u32 EncodeClusterNormal(float3 n)
{
    const float len = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    if (len <= 0.0f)
    {
        n = float3(0.0f, 1.0f, 0.0f);
    }
    else
    {
        n = n / len;
    }
    float x = n.x;
    float y = n.y;
    if (n.z < 0.0f)
    {
        x = (1.0f - std::abs(n.y)) * SignNotZero(n.x);
        y = (1.0f - std::abs(n.x)) * SignNotZero(n.y);
    }
    return u32(ToSnorm16(x) & 0xFFFF) | u32(ToSnorm16(y) & 0xFFFF) << 16;
}

float3 DecodeClusterNormal(u32 encoded)
{
    const float x = std::max(float(std::int16_t(encoded & 0xFFFF)) / 32767.0f, -1.0f);
    const float y = std::max(float(std::int16_t(encoded >> 16)) / 32767.0f, -1.0f);
    float3 n(x, y, 1.0f - std::abs(x) - std::abs(y));
    const float t = std::max(-n.z, 0.0f);
    n.x += n.x >= 0.0f ? -t : t;
    n.y += n.y >= 0.0f ? -t : t;
    return hlsl::normalize(n);
}

ClusteredMesh BuildClusteredMesh(std::string name, std::span<const ClusterMeshPart> parts, std::vector<u8>& geometry,
                                 u64 geometryBase)
{
    ClusteredMesh mesh;
    mesh.name = std::move(name);
    mesh.boundsMin = float3(std::numeric_limits<float>::max());
    mesh.boundsMax = float3(-std::numeric_limits<float>::max());
#if AIR_WITH_MESHOPTIMIZER
    LevelNormalScratch levelScratch;
    ClusterWriteScratch writeScratch;
    // Room for the blocks of every level up front (Zorah's took 44 bytes per source triangle): a growing vector
    // would hold its old and new storage at once, the largest allocation of a large mesh's build.
    u64 sourceTriangles = 0;
    for (const ClusterMeshPart& part : parts)
    {
        sourceTriangles += part.indices.size() / 3;
    }
    geometry.reserve(geometry.size() + size_t(sourceTriangles * 48));
    for (u32 p = 0; p < parts.size(); ++p)
    {
        ClusterMeshPart part = parts[p];
        mesh.partMaterials.push_back(part.material);
        const size_t indexCount = part.indices.size() / 3 * 3;
        if (indexCount == 0 || part.positions.empty())
        {
            continue;
        }
        mesh.originalTriangles += indexCount / 3;
        // Leaf cards aggregate instead of simplifying (ClusterLeafCards.h): the part's vertices, then their levels'.
        LeafCardLevels cards;
        if (part.leafCards && cards.Build(part.positions, part.normals, part.uvs, part.indices.first(indexCount)))
        {
            part.positions = cards.Positions();
            part.normals = cards.Normals();
            part.uvs = cards.Uvs();
        }
        for (const float3& v : part.positions)
        {
            mesh.boundsMin = hlsl::min(mesh.boundsMin, v);
            mesh.boundsMax = hlsl::max(mesh.boundsMax, v);
        }

        // The builder emits the levels in order, each whole before the next: a level's clusters' corners (source
        // vertices) are kept until it is, then their normals made from all of them and the groups' geometry
        // written. The coarsest clusters' corners stay, for the faces the later levels' borders meet.
        const u32 groupBase = u32(mesh.groups.size());
        std::vector<clodGroup> partGroups; // for the hierarchy, part-local
        std::vector<u32> canonical(part.positions.size());
        meshopt_generatePositionRemap(canonical.data(), &part.positions[0].x, part.positions.size(), sizeof(float3));
        const bool authored = part.normals.size() == part.positions.size();
        const std::span<const hlsl::float2> uvs =
            part.uvs.size() == part.positions.size() ? part.uvs : std::span<const hlsl::float2>();
        std::vector<u32> levelCorners;   // the level's clusters' corners, cluster after cluster
        std::vector<u32> contextCorners; // the coarsest clusters' of the levels done
        std::vector<u32> normals;        // per corner of the level, encoded
        u32 levelDepth = 0;
        u32 levelGroup = groupBase; // the level's first group
        auto finishLevel = [&]
        {
            const auto levelStart = std::chrono::steady_clock::now();
            normals.resize(levelCorners.size());
            if ((levelDepth == 0 || cards.Built()) && authored) // an aggregate keeps its card's normals
            {
                for (size_t i = 0; i < levelCorners.size(); ++i)
                {
                    normals[i] = EncodeClusterNormal(part.normals[levelCorners[i]]);
                }
            }
            else
            {
                LevelNormals(levelScratch, part.positions, canonical, levelCorners, contextCorners, normals);
            }
            size_t corner = 0;
            for (u32 g = levelGroup; g < mesh.groups.size(); ++g)
            {
                ClusterGroup& group = mesh.groups[g];
                group.geometryOffset = geometryBase + geometry.size();
                const size_t groupStart = geometry.size();
                const size_t groupCorner = corner;
                for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
                {
                    const size_t count = size_t(mesh.clusters[c].triangleCount) * 3;
                    WriteCluster(writeScratch, part.positions, uvs,
                                 std::span<const u32>(levelCorners).subspan(corner, count),
                                 std::span<const u32>(normals).subspan(corner, count), geometry, groupStart,
                                 mesh.clusters[c], mesh.uvError, mesh.name);
                    corner += count;
                }
                group.geometryBytes = u32(geometry.size() - groupStart);
                if (group.IsCoarsest())
                {
                    contextCorners.insert(contextCorners.end(), levelCorners.begin() + std::ptrdiff_t(groupCorner),
                                          levelCorners.begin() + std::ptrdiff_t(corner));
                }
            }
            levelCorners.clear();
            levelGroup = u32(mesh.groups.size());
            mesh.normalSeconds += std::chrono::duration<float>(std::chrono::steady_clock::now() - levelStart).count();
        };
        clodConfig config = clodDefaultConfigRT(gpu::kClusterMaxTriangles);
        clodMesh input = {};
        input.indices = part.indices.data();
        input.index_count = indexCount;
        input.vertex_count = part.positions.size();
        input.vertex_positions = &part.positions[0].x;
        input.vertex_positions_stride = sizeof(float3);
        // Texture coordinates steer the simplification and keep their seams: permissive simplification (the default
        // here, which merges the sides of the source's seams) keeps those of the protected attributes, and their
        // quadrics make the collapses that move the texture dearer. They are given in metres along the surface (the
        // part's mean metres per texture unit), weighted by kTextureWeight. Strict seams (neither permissive nor
        // sloppy simplification) gave the same errors on sponza with a coarsest level three times as large: where
        // simplification gets stuck its fallbacks do move textures, and the error a group records is raised to the
        // texture's measured displacement (MeasureTexture), as to the surface's.
        std::vector<float> attributes;
        float attributeWeights[2] = {};
        if (!uvs.empty())
        {
            double area = 0.0;
            double uvArea = 0.0;
            for (size_t i = 0; i < indexCount; i += 3)
            {
                const u32 a = part.indices[i];
                const u32 b = part.indices[i + 1];
                const u32 c = part.indices[i + 2];
                area += 0.5 * double(hlsl::length(hlsl::cross(part.positions[b] - part.positions[a],
                                                              part.positions[c] - part.positions[a])));
                const hlsl::float2 d1 = uvs[b] - uvs[a];
                const hlsl::float2 d2 = uvs[c] - uvs[a];
                uvArea += 0.5 * std::abs(double(d1.x) * d2.y - double(d1.y) * d2.x);
            }
            const float metres = uvArea > 0.0 && area > 0.0 ? float(std::sqrt(area / uvArea)) : 1.0f;
            const size_t triangles = indexCount / 3;
            const float edge = area > 0.0 ? float(std::sqrt(area / double(triangles))) : 1.0f;
            attributes.resize(uvs.size() * 2);
            for (size_t v = 0; v < uvs.size(); ++v)
            {
                attributes[v * 2] = uvs[v].x * metres;
                attributes[v * 2 + 1] = uvs[v].y * metres;
            }
            attributeWeights[0] = attributeWeights[1] = kTextureWeight / edge;
            input.vertex_attributes = attributes.data();
            input.vertex_attributes_stride = 2 * sizeof(float);
            input.attribute_weights = attributeWeights;
            input.attribute_count = 2;
            input.attribute_protect_mask = 3; // both: a seam in either is a seam
        }
        BuildLods(cards, config, input,
                  [&](clodGroup group, const clodCluster* clusters, size_t clusterCount) -> int
                  {
                      if (u32(group.depth) != levelDepth)
                      {
                          finishLevel();
                          levelDepth = u32(group.depth);
                      }
                      ClusterGroup g;
                      g.simplified = {
                          float3(group.simplified.center[0], group.simplified.center[1], group.simplified.center[2]),
                          group.simplified.radius, group.simplified.error};
                      if (!(group.simplified.error < kTerminalError))
                      {
                          g.simplified.error = kTerminalError;
                      }
                      g.depth = u32(group.depth);
                      g.firstCluster = u32(mesh.clusters.size());
                      g.clusterCount = u32(clusterCount);
                      for (size_t c = 0; c < clusterCount; ++c)
                      {
                          const clodCluster& cluster = clusters[c];
                          ClusterRecord record;
                          record.triangleCount = u16(cluster.index_count / 3);
                          record.refined = cluster.refined < 0 ? gpu::kInvalidIndex : u32(cluster.refined);
                          record.part = p;
                          levelCorners.insert(levelCorners.end(), cluster.indices,
                                              cluster.indices + cluster.index_count / 3 * 3);
                          g.triangleCount += record.triangleCount;
                          mesh.clusters.push_back(record);
                      }
                      mesh.groups.push_back(g);
                      partGroups.push_back(group);
                      return int(partGroups.size() - 1);
                  });
        finishLevel();
        u32 levels = 0;
        for (const clodGroup& g : partGroups)
        {
            levels = std::max(levels, u32(g.depth) + 1);
        }
        // `refined` named the part-local group: make it mesh-local.
        for (u32 g = groupBase; g < mesh.groups.size(); ++g)
        {
            const ClusterGroup& group = mesh.groups[g];
            for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
            {
                if (mesh.clusters[c].refined != gpu::kInvalidIndex)
                {
                    mesh.clusters[c].refined += groupBase;
                }
            }
        }
        // Errors the eye can trust, before the trees take them over.
        const auto measureStart = std::chrono::steady_clock::now();
        MeasureSimplificationErrors(mesh, groupBase, geometry, geometryBase);
        mesh.measureSeconds += std::chrono::duration<float>(std::chrono::steady_clock::now() - measureStart).count();
        for (u32 g = groupBase; g < mesh.groups.size(); ++g)
        {
            // Weighed alike (ClusterMeshPart::errorWeight), a group's error stays at least its sources'.
            float& error = mesh.groups[g].simplified.error;
            if (part.errorWeight != 1.0f && error < kTerminalError)
            {
                error *= std::max(part.errorWeight, 0.0f);
            }
            partGroups[g - groupBase].simplified.error = error;
        }

        // The trees over the part's groups: one per level, roots first.
        constexpr size_t kNodeWidth = 8;
        std::vector<clodNode> nodes(clodBuildHierarchyBound(partGroups.size(), kNodeWidth, levels));
        nodes.resize(clodBuildHierarchy(nodes.data(), partGroups.data(), partGroups.size(), kNodeWidth, levels));
        const u32 nodeBase = u32(mesh.nodes.size());
        for (const clodNode& n : nodes)
        {
            ClusterNode node;
            node.bounds = {float3(n.bounds.center[0], n.bounds.center[1], n.bounds.center[2]), n.bounds.radius,
                           n.bounds.error < kTerminalError ? n.bounds.error : kTerminalError};
            node.group = n.group < 0 ? gpu::kInvalidIndex : groupBase + u32(n.group);
            node.childOffset = n.group < 0 ? nodeBase + n.child_offset : 0;
            node.childCount = n.group < 0 ? n.child_count : 0;
            mesh.nodes.push_back(node);
        }
        for (u32 level = 0; level < levels; ++level)
        {
            mesh.roots.push_back(nodeBase + level);
        }
    }

    // Parents: the groups holding the clusters simplified from each group.
    std::vector<std::vector<u32>> parents(mesh.groups.size());
    for (u32 g = 0; g < mesh.groups.size(); ++g)
    {
        const ClusterGroup& group = mesh.groups[g];
        for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
        {
            const u32 refined = mesh.clusters[c].refined;
            if (refined != gpu::kInvalidIndex && (parents[refined].empty() || parents[refined].back() != g))
            {
                parents[refined].push_back(g);
            }
        }
    }
    std::vector<ClusterLodBounds> fine;
    for (u32 g = 0; g < mesh.groups.size(); ++g)
    {
        std::sort(parents[g].begin(), parents[g].end());
        parents[g].erase(std::unique(parents[g].begin(), parents[g].end()), parents[g].end());
        mesh.groups[g].firstParent = u32(mesh.parents.size());
        mesh.groups[g].parentCount = u32(parents[g].size());
        mesh.parents.insert(mesh.parents.end(), parents[g].begin(), parents[g].end());
        if (!mesh.groups[g].IsCoarsest())
        {
            fine.push_back(mesh.groups[g].simplified);
        }
    }
    mesh.fine = MergeBounds(fine);
#else
    (void)parts;
    (void)geometry;
    (void)geometryBase;
    AIR_LOG(Error, "Clusters", "mesh '{}': built without meshoptimizer (AIR_WITH_MESHOPTIMIZER)", mesh.name);
#endif
    if (mesh.groups.empty())
    {
        mesh.boundsMin = mesh.boundsMax = float3(0.0f);
    }
    return mesh;
}

std::vector<ClusterSharedLevel> ChooseSharedLevels(const ClusteredMesh& mesh, u32 maxLevels, u32 maxTriangles)
{
    std::vector<ClusterSharedLevel> levels;
    if (maxLevels == 0 || !(mesh.fine.error > 0.0f))
    {
        return levels; // no finer groups: the coarsest are the original triangles
    }
    // The errors where the cut changes, largest first: every finer group's simplified error, and 0.
    std::vector<float> errors{0.0f};
    for (const ClusterGroup& g : mesh.groups)
    {
        if (!g.IsCoarsest())
        {
            errors.push_back(g.simplified.error);
        }
    }
    std::sort(errors.begin(), errors.end(), std::greater<>());
    errors.erase(std::unique(errors.begin(), errors.end()), errors.end());
    const auto ownError = [&](const ClusterRecord& c)
    { return c.refined == gpu::kInvalidIndex ? 0.0f : mesh.groups[c.refined].simplified.error; };
    // A cluster is in the cuts at the errors from its own (included) to its group's: indices [first, end) of `errors`.
    const auto range = [&](const ClusterGroup& g, const ClusterRecord& c)
    {
        const auto first = std::upper_bound(errors.begin(), errors.end(), g.simplified.error, std::greater<>());
        const auto end = std::upper_bound(errors.begin(), errors.end(), ownError(c), std::greater<>());
        return std::pair<size_t, size_t>(size_t(first - errors.begin()), size_t(end - errors.begin()));
    };
    std::vector<i64> steps(errors.size() + 1, 0); // the triangles' differences from one cut to the next
    for (const ClusterGroup& g : mesh.groups)
    {
        for (u32 c = 0; c < g.clusterCount; ++c)
        {
            const ClusterRecord& cluster = mesh.clusters[g.firstCluster + c];
            const auto [first, end] = range(g, cluster);
            if (first < end)
            {
                steps[first] += cluster.triangleCount;
                steps[end] -= cluster.triangleCount;
            }
        }
    }
    i64 triangles = steps[0]; // errors[0] is fine.error: the coarsest groups' cut
    i64 last = triangles;
    std::vector<size_t> chosen;
    for (size_t i = 1; i < errors.size() && chosen.size() < maxLevels; ++i)
    {
        triangles += steps[i];
        if (triangles > i64(maxTriangles))
        {
            break;
        }
        if (triangles >= 2 * last)
        {
            chosen.push_back(i);
            last = triangles;
        }
    }
    for (const size_t i : chosen)
    {
        ClusterSharedLevel& level = levels.emplace_back();
        level.error = errors[i];
        for (u32 g = 0; g < mesh.groups.size(); ++g)
        {
            const ClusterGroup& group = mesh.groups[g];
            for (u32 c = 0; c < group.clusterCount; ++c)
            {
                const ClusterRecord& cluster = mesh.clusters[group.firstCluster + c];
                const auto [first, end] = range(group, cluster);
                if (first <= i && i < end)
                {
                    level.clusters.emplace_back(g, c);
                    level.triangles += cluster.triangleCount;
                }
            }
        }
    }
    return levels;
}

std::span<const u8> ClusterGeometry::GroupGeometry(const ClusterGroup& group, std::vector<u8>& scratch) const
{
    const std::span<const u8> stored = StoredGeometry(group);
    if (!group.IsCompressed())
    {
        return stored;
    }
    scratch.resize(group.geometryBytes);
    if (!rhi::GDeflateDecompress(stored, scratch))
    {
        // A damaged file: the group reads as zeros (degenerate triangles: a hole), said in the log a few times.
        static std::atomic<u32> reported{0};
        if (reported.fetch_add(1, std::memory_order_relaxed) < 8)
        {
            AIR_LOG(Error, "Clusters",
                    "{}: the geometry of a group ({} bytes at {}) does not decompress: the cache is damaged (delete it "
                    "to build it again)",
                    cachePath.string(), group.storedBytes, group.geometryOffset);
        }
        std::fill(scratch.begin(), scratch.end(), u8(0));
    }
    return scratch;
}

std::span<const u8> ClusterGeometry::GroupGeometry(const ClusterGroup& group) const
{
    thread_local std::vector<u8> scratch;
    return GroupGeometry(group, scratch);
}

void StoreClusterGroups(ClusteredMesh& mesh, std::vector<u8>& geometry)
{
    std::vector<u8> stored;
    stored.reserve(geometry.size());
    for (ClusterGroup& g : mesh.groups)
    {
        AIR_CHECK(g.storedBytes == 0 && g.geometryOffset + g.geometryBytes <= geometry.size(),
                  "StoreClusterGroups: mesh '{}' has a group stored already or out of its geometry", mesh.name);
        const std::span<const u8> bytes(geometry.data() + g.geometryOffset, g.geometryBytes);
        const u64 offset = stored.size();
        g.compressed = rhi::GDeflateCompress(bytes, stored) ? 1 : 0;
        if (g.compressed == 0)
        {
            stored.insert(stored.end(), bytes.begin(), bytes.end()); // as it is: no codec
        }
        g.geometryOffset = offset;
        g.storedBytes = u32(stored.size() - offset);
    }
    geometry = std::move(stored);
}

u64 ClusterGeometry::GroupCount() const
{
    u64 n = 0;
    for (const ClusteredMesh& m : meshes)
    {
        n += m.groups.size();
    }
    return n;
}

u64 ClusterGeometry::ClusterCount() const
{
    u64 n = 0;
    for (const ClusteredMesh& m : meshes)
    {
        n += m.clusters.size();
    }
    return n;
}

u64 ClusterGeometry::GeometryBytes() const
{
    u64 n = 0;
    for (const ClusteredMesh& m : meshes)
    {
        for (const ClusterGroup& g : m.groups)
        {
            n += g.geometryBytes;
        }
    }
    return n;
}

std::shared_ptr<ClusterGeometry>
BuildClusterGeometry(u32 meshCount,
                     const std::function<std::string(u32 mesh, std::vector<ClusterMeshPart>& parts)>& make)
{
    struct Built
    {
        ClusteredMesh mesh;
        std::vector<u8> geometry;
    };
    std::vector<Built> built(meshCount);
    detail::ParallelFor(int(meshCount),
                        [&](int i)
                        {
                            std::vector<ClusterMeshPart> parts;
                            std::string name = make(u32(i), parts);
                            built[size_t(i)].mesh =
                                BuildClusteredMesh(std::move(name), parts, built[size_t(i)].geometry);
                        });
    auto result = std::make_shared<ClusterGeometry>();
    std::vector<u8> geometry;
    for (Built& b : built)
    {
        const u64 base = geometry.size();
        for (ClusterGroup& g : b.mesh.groups)
        {
            g.geometryOffset += base;
        }
        geometry.insert(geometry.end(), b.geometry.begin(), b.geometry.end());
        result->meshes.push_back(std::move(b.mesh));
    }
    result->SetGeometry(std::move(geometry));
    return result;
}

// --- Cache file --------------------------------------------------------------------------------------

ClusterCacheWriter::~ClusterCacheWriter()
{
    if (mFile)
    {
        std::fclose(mFile);
        std::error_code ec;
        std::filesystem::remove(mPath, ec); // unfinished: never looks complete
    }
}

bool ClusterCacheWriter::Open(const std::filesystem::path& path, u32 meshCount, std::string* error)
{
    mPath = path;
    std::filesystem::path partial = path;
    partial += ".partial";
    mPath = partial;
#ifdef _WIN32
    // Shared with nobody: a second build of the same cache (another process meeting it stale) fails here instead of
    // truncating this one's file and interleaving its writes, which the footer's checks would not notice.
    mFile = _wfsopen(partial.c_str(), L"wb", _SH_DENYRW);
#else
    mFile = std::fopen(partial.c_str(), "wb");
#endif
    if (!mFile)
    {
        if (error)
        {
            *error = std::format("{}: cannot write it (is another build of this cache running?)", partial.string());
        }
        return false;
    }
    mOffset = 0;
    mMeshes.assign(meshCount, {});
    mAdded.assign(meshCount, false);
    return true;
}

bool ClusterCacheWriter::Add(u32 index, ClusteredMesh mesh, std::span<const u8> geometry)
{
    AIR_CHECK(index < mMeshes.size() && !mAdded[index], "ClusterCacheWriter::Add: mesh {} twice or out of range",
              index);
    std::vector<u8> stored;
    if (std::any_of(mesh.groups.begin(), mesh.groups.end(), [](const ClusterGroup& g) { return g.storedBytes == 0; }))
    {
        stored.assign(geometry.begin(), geometry.end());
        StoreClusterGroups(mesh, stored);
        geometry = stored;
    }
    for (ClusterGroup& g : mesh.groups)
    {
        g.geometryOffset += mOffset;
    }
    if (!geometry.empty() && std::fwrite(geometry.data(), 1, geometry.size(), mFile) != geometry.size())
    {
        return false;
    }
    mOffset += geometry.size();
    mMeshes[index] = std::move(mesh);
    mAdded[index] = true;
    return true;
}

bool ClusterCacheWriter::Finish(u64 fingerprint, std::string* error)
{
    Writer w;
    for (const ClusteredMesh& m : mMeshes)
    {
        WriteMesh(w, m);
    }
    CacheFooter footer;
    footer.metadataOffset = mOffset;
    footer.metadataBytes = w.bytes.size();
    footer.fingerprint = fingerprint;
    footer.version = kClusterBuilderVersion;
    footer.meshCount = u32(mMeshes.size());
    const bool written = std::fwrite(w.bytes.data(), 1, w.bytes.size(), mFile) == w.bytes.size() &&
                         std::fwrite(&footer, sizeof(footer), 1, mFile) == 1;
    const bool closed = std::fclose(mFile) == 0;
    mFile = nullptr;
    std::filesystem::path final = mPath;
    final.replace_extension(); // drop ".partial"
    std::error_code ec;
    if (written && closed)
    {
        std::filesystem::rename(mPath, final, ec);
    }
    if (!written || !closed || ec)
    {
        if (error)
        {
            *error = std::format("{}: cannot write it", final.string());
        }
        std::filesystem::remove(mPath, ec);
        return false;
    }
    return true;
}

std::shared_ptr<ClusterGeometry> LoadClusterCache(const std::filesystem::path& path, u64 fingerprint,
                                                  std::string* error)
{
    auto fail = [&](const std::string& problem) -> std::shared_ptr<ClusterGeometry>
    {
        if (error)
        {
            *error = std::format("{}: {}", path.string(), problem);
        }
        return nullptr;
    };
    std::error_code ec;
    if (!std::filesystem::exists(path, ec))
    {
        return fail("no such file");
    }
    MappedFile file;
    std::string problem;
    if (!file.Open(path, &problem))
    {
        return fail(problem);
    }
    const std::span<const u8> bytes = file.Bytes();
    if (bytes.size() < sizeof(CacheFooter))
    {
        return fail("too short");
    }
    CacheFooter footer;
    std::memcpy(&footer, bytes.data() + bytes.size() - sizeof(footer), sizeof(footer));
    if (footer.magic != kCacheMagic || footer.version != kClusterBuilderVersion)
    {
        return fail("not a cache of this builder's version");
    }
    if (footer.fingerprint != fingerprint)
    {
        return fail("stale (its sources changed)");
    }
    if (footer.metadataOffset + footer.metadataBytes + sizeof(footer) != bytes.size())
    {
        return fail("damaged");
    }
    Reader r(bytes.subspan(footer.metadataOffset, footer.metadataBytes));
    auto geometry = std::make_shared<ClusterGeometry>();
    geometry->meshes.reserve(footer.meshCount);
    for (u32 i = 0; i < footer.meshCount && r.ok; ++i)
    {
        geometry->meshes.push_back(ReadMesh(r));
    }
    if (!r.ok)
    {
        return fail("damaged metadata");
    }
    bool compressed = false;
    for (const ClusteredMesh& m : geometry->meshes)
    {
        for (const ClusterGroup& g : m.groups)
        {
            if (g.storedBytes == 0 || g.compressed > 1 || (g.compressed == 0 && g.storedBytes != g.geometryBytes) ||
                g.geometryOffset + g.StoredBytes() > footer.metadataOffset)
            {
                return fail("damaged: a group's geometry is out of range");
            }
            compressed = compressed || g.IsCompressed();
        }
    }
    if (compressed && !rhi::GDeflateAvailable())
    {
        return fail("its groups are compressed (GDeflate) and DirectStorage's runtime, whose codec reads them, is "
                    "missing");
    }
    geometry->SetGeometry(std::move(file));
    geometry->cachePath = path;
    return geometry;
}

} // namespace air::renderer
