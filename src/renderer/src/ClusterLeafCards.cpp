// Leaf cards' levels of detail (ClusterLeafCards.h): the part's pieces as cards in a spatial order, then level after
// level groups of runs of the level's clusters whose cards are aggregated by pairs into the next level's clusters.

#if AIR_WITH_MESHOPTIMIZER

#include "ClusterLeafCards.h"

#include "meshoptimizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace air::renderer
{

namespace
{

// A group holds this many clusters at most (the cluster LOD builder's partition size); a piece of more than half a
// cluster is no card.
constexpr u32 kGroupClusters = 16;
constexpr u32 kCardMaxTriangles = gpu::kClusterMaxTriangles / 2;
constexpr u32 kCardMaxVertices = gpu::kClusterMaxVertices / 2;
constexpr u32 kNoPiece = ~0u;

float Axis(const float3& p, int axis)
{
    return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
}

// The axis along which the items' points spread the most.
template <typename Point> int LongestAxis(std::span<const u32> items, const Point& point)
{
    float3 lo(std::numeric_limits<float>::max());
    float3 hi(-std::numeric_limits<float>::max());
    for (u32 i : items)
    {
        lo = hlsl::min(lo, point(i));
        hi = hlsl::max(hi, point(i));
    }
    const float3 extent = hi - lo;
    return extent.x >= extent.y && extent.x >= extent.z ? 0 : (extent.y >= extent.z ? 1 : 2);
}

// Puts the first `mid` items below the others along `axis` (ties by index: the same order on every run).
template <typename Point> void SplitAt(std::span<u32> items, size_t mid, int axis, const Point& point)
{
    std::nth_element(items.begin(), items.begin() + std::ptrdiff_t(mid), items.end(),
                     [&](u32 a, u32 b)
                     {
                         const float pa = Axis(point(a), axis);
                         const float pb = Axis(point(b), axis);
                         return pa < pb || (pa == pb && a < b);
                     });
}

// The items along a k-d tree of their points: halved along their longest extent, each half again.
template <typename Point> void SpatialOrder(std::span<u32> items, const Point& point)
{
    if (items.size() <= 2)
    {
        return;
    }
    const size_t mid = items.size() / 2;
    SplitAt(items, mid, LongestAxis(items, point), point);
    SpatialOrder(items.first(mid), point);
    SpatialOrder(items.subspan(mid), point);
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
        const float3 q = p - n * (hlsl::dot(p - a, n) / n2); // onto the plane
        if (hlsl::dot(hlsl::cross(b - a, q - a), n) >= 0.0f && hlsl::dot(hlsl::cross(c - b, q - b), n) >= 0.0f &&
            hlsl::dot(hlsl::cross(a - c, q - c), n) >= 0.0f)
        {
            return std::abs(hlsl::dot(p - a, n)) / std::sqrt(n2);
        }
    }
    return std::min({SegmentDistance(p, a, b), SegmentDistance(p, b, c), SegmentDistance(p, c, a)});
}

// The distance from p to the nearest of the triangles (three corners each).
float TrianglesDistance(float3 p, std::span<const float3> corners)
{
    float best = std::numeric_limits<float>::max();
    for (size_t t = 0; t + 2 < corners.size(); t += 3)
    {
        best = std::min(best, TriangleDistance(p, corners[t], corners[t + 1], corners[t + 2]));
    }
    return best;
}

u32 Find(std::vector<u32>& parent, u32 v)
{
    while (parent[v] != v)
    {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    return v;
}

void Unite(std::vector<u32>& parent, u32 a, u32 b)
{
    a = Find(parent, a);
    b = Find(parent, b);
    if (a != b)
    {
        parent[std::max(a, b)] = std::min(a, b);
    }
}

clodBounds ToClod(const ClusterLodBounds& b)
{
    return {{b.center.x, b.center.y, b.center.z}, b.radius, b.error};
}

} // namespace

bool LeafCardLevels::Build(std::span<const float3> positions, std::span<const float3> normals,
                           std::span<const hlsl::float2> uvs, std::span<const u32> indices)
{
    *this = LeafCardLevels();
    const u32 triangleCount = u32(indices.size() / 3);
    if (triangleCount < 2 || positions.empty())
    {
        return false;
    }
    // The pieces: triangles joined through shared positions.
    std::vector<u32> canonical(positions.size());
    meshopt_generatePositionRemap(canonical.data(), &positions[0].x, positions.size(), sizeof(float3));
    std::vector<u32> parent(positions.size());
    std::iota(parent.begin(), parent.end(), 0u);
    for (u32 t = 0; t < triangleCount; ++t)
    {
        Unite(parent, canonical[indices[3 * t]], canonical[indices[3 * t + 1]]);
        Unite(parent, canonical[indices[3 * t]], canonical[indices[3 * t + 2]]);
    }
    std::vector<u32> pieceOfRoot(positions.size(), kNoPiece);
    std::vector<u32> pieceOf(triangleCount);
    u32 pieceCount = 0;
    for (u32 t = 0; t < triangleCount; ++t)
    {
        const u32 root = Find(parent, canonical[indices[3 * t]]);
        if (pieceOfRoot[root] == kNoPiece)
        {
            pieceOfRoot[root] = pieceCount++;
        }
        pieceOf[t] = pieceOfRoot[root];
    }
    if (pieceCount < 2)
    {
        return false;
    }
    // Each piece's triangles, in their order.
    std::vector<u32> start(pieceCount + 1, 0);
    for (u32 t = 0; t < triangleCount; ++t)
    {
        ++start[pieceOf[t] + 1];
    }
    for (u32 p = 0; p < pieceCount; ++p)
    {
        start[p + 1] += start[p];
    }
    std::vector<u32> triangles(triangleCount);
    {
        std::vector<u32> next(start.begin(), start.end() - 1);
        for (u32 t = 0; t < triangleCount; ++t)
        {
            triangles[next[pieceOf[t]]++] = t;
        }
    }
    std::vector<Card> pieces(pieceCount);
    std::vector<u32> seen(positions.size(), kNoPiece);
    for (u32 p = 0; p < pieceCount; ++p)
    {
        Card& card = pieces[p];
        float3 weighted(0.0f);
        float3 mean(0.0f);
        for (u32 i = start[p]; i < start[p + 1]; ++i)
        {
            const u32* corner = &indices[size_t(triangles[i]) * 3];
            const float3 a = positions[corner[0]];
            const float3 b = positions[corner[1]];
            const float3 c = positions[corner[2]];
            const float area = 0.5f * hlsl::length(hlsl::cross(b - a, c - a));
            card.area += area;
            weighted = weighted + (a + b + c) * (area / 3.0f);
            for (u32 k = 0; k < 3; ++k)
            {
                if (seen[corner[k]] != p)
                {
                    seen[corner[k]] = p;
                    ++card.vertexCount;
                    mean = mean + positions[corner[k]];
                }
            }
        }
        card.cornerCount = (start[p + 1] - start[p]) * 3;
        if (card.cornerCount / 3 > kCardMaxTriangles || card.vertexCount > kCardMaxVertices)
        {
            return false;
        }
        card.centre = card.area > 0.0f ? weighted / card.area : mean / float(card.vertexCount);
    }

    // The cards in a spatial order, their corners in the same order.
    std::vector<u32> order(pieceCount);
    std::iota(order.begin(), order.end(), 0u);
    SpatialOrder(std::span<u32>(order), [&](u32 i) { return pieces[i].centre; });
    mPositions.assign(positions.begin(), positions.end());
    if (normals.size() == positions.size())
    {
        mNormals.assign(normals.begin(), normals.end());
    }
    if (uvs.size() == positions.size())
    {
        mUvs.assign(uvs.begin(), uvs.end());
    }
    mCorners.reserve(size_t(triangleCount) * 6);
    mCards.reserve(size_t(pieceCount) * 2);
    for (u32 p : order)
    {
        Card card = pieces[p];
        card.firstCorner = u32(mCorners.size());
        card.firstOrigin = u32(mOrigins.size());
        card.originCount = 1;
        mOrigins.push_back(u32(mCards.size()));
        for (u32 i = start[p]; i < start[p + 1]; ++i)
        {
            const u32* corner = &indices[size_t(triangles[i]) * 3];
            mCorners.insert(mCorners.end(), corner, corner + 3);
        }
        mCards.push_back(card);
    }

    // Level after level: groups of runs of the level's clusters, each group's cards aggregated by pairs into clusters
    // of the next level, until a level is one cluster.
    Clusterize(0, u32(mCards.size()), kNone, nullptr);
    u32 levelBegin = 0;
    u32 levelEnd = u32(mClusters.size());
    u32 depth = 0;
    std::vector<u32> cards;
    std::vector<std::pair<u32, u32>> pairs;
    std::vector<float> pairErrors;
    std::vector<float> sortedErrors;
    std::vector<ClusterLodBounds> children;
    while (levelEnd - levelBegin > 1)
    {
        const u64 count = levelEnd - levelBegin;
        const u64 groupCount = (count + kGroupClusters - 1) / kGroupClusters;
        for (u64 g = 0; g < groupCount; ++g)
        {
            Group group;
            group.depth = depth;
            group.firstCluster = levelBegin + u32(count * g / groupCount);
            group.clusterCount = levelBegin + u32(count * (g + 1) / groupCount) - group.firstCluster;
            // A sphere around its clusters' (as the cluster LOD builder's: the error never below theirs).
            children.clear();
            float childError = 0.0f;
            for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
            {
                children.push_back(mClusters[c].bounds);
                childError = std::max(childError, mClusters[c].bounds.error);
            }
            const meshopt_Bounds sphere =
                meshopt_computeSphereBounds(&children[0].center.x, children.size(), sizeof(ClusterLodBounds),
                                            &children[0].radius, sizeof(ClusterLodBounds));
            group.simplified = {float3(sphere.center[0], sphere.center[1], sphere.center[2]), sphere.radius,
                                childError};
            const u32 firstCard = mClusters[group.firstCluster].firstCard;
            const u32 lastCluster = group.firstCluster + group.clusterCount - 1;
            const u32 endCard = mClusters[lastCluster].firstCard + mClusters[lastCluster].cardCount;
            const u32 groupIndex = u32(mGroups.size());
            if (endCard - firstCard < 2)
            {
                group.simplified.error = kTerminalError; // one card: nothing to aggregate
                mGroups.push_back(group);
                continue;
            }
            cards.resize(endCard - firstCard);
            std::iota(cards.begin(), cards.end(), firstCard);
            pairs.clear();
            Pair(cards, pairs);
            // A pair far apart beside the others (over twice their median error) stays apart as two cards: the group's
            // error is its farthest pair's, which a few isolated cards would set for all of them.
            pairErrors.clear();
            sortedErrors.clear();
            for (const auto& [a, b] : pairs)
            {
                pairErrors.push_back(b == kNone ? 0.0f : PairError(a, b));
                if (b != kNone)
                {
                    sortedErrors.push_back(pairErrors.back());
                }
            }
            const size_t median = sortedErrors.size() / 2;
            std::nth_element(sortedErrors.begin(), sortedErrors.begin() + std::ptrdiff_t(median), sortedErrors.end());
            const float limit = sortedErrors.empty() ? 0.0f : 2.0f * sortedErrors[median];
            const u32 aggregates = u32(mCards.size());
            const u32 vertices = u32(mPositions.size());
            float error = 0.0f;
            if (Thin(cards, 0.5f * limit, error))
            {
                for (size_t i = 0; i < cards.size(); ++i)
                {
                    const Thinned& t = mThinned[i];
                    if (t.cornerCount == 0)
                    {
                        Aggregate(cards[i], kNone);
                        continue;
                    }
                    Card thin = mCards[cards[i]];
                    thin.firstCorner = u32(mCorners.size());
                    thin.cornerCount = t.cornerCount;
                    thin.vertexCount =
                        AddCorners(mThinCorners, t.firstCorner, t.cornerCount, t.centre, t.scale, thin.centre);
                    mCards.push_back(thin);
                }
            }
            else
            {
                for (size_t i = 0; i < pairs.size(); ++i)
                {
                    const auto [a, b] = pairs[i];
                    if (b != kNone && pairErrors[i] > limit)
                    {
                        Aggregate(a, kNone);
                        Aggregate(b, kNone);
                        continue;
                    }
                    Aggregate(a, b);
                    error = std::max(error, pairErrors[i]);
                }
            }
            group.simplified.error = std::max(group.simplified.error, error);
            // The sphere holds the aggregates too, which reach past the cards they replace.
            for (u32 v = vertices; v < mPositions.size(); ++v)
            {
                group.simplified.radius =
                    std::max(group.simplified.radius, hlsl::length(mPositions[v] - group.simplified.center));
            }
            mGroups.push_back(group);
            Clusterize(aggregates, u32(mCards.size()), groupIndex, &group.simplified);
        }
        levelBegin = levelEnd;
        levelEnd = u32(mClusters.size());
        ++depth;
    }
    if (levelEnd - levelBegin == 1)
    {
        Group group;
        group.depth = depth;
        group.firstCluster = levelBegin;
        group.clusterCount = 1;
        group.simplified = mClusters[levelBegin].bounds;
        group.simplified.error = kTerminalError;
        mGroups.push_back(group);
    }
    mBuilt = true;
    return true;
}

void LeafCardLevels::Clusterize(u32 first, u32 end, u32 producer, const ClusterLodBounds* bounds)
{
    std::vector<float3> points;
    u32 card = first;
    while (card < end)
    {
        Cluster cluster;
        cluster.firstCard = card;
        cluster.producer = producer;
        u32 triangles = 0;
        u32 vertices = 0;
        while (card < end && triangles + mCards[card].cornerCount / 3 <= gpu::kClusterMaxTriangles &&
               vertices + mCards[card].vertexCount <= gpu::kClusterMaxVertices)
        {
            triangles += mCards[card].cornerCount / 3;
            vertices += mCards[card].vertexCount;
            ++card;
        }
        cluster.cardCount = card - cluster.firstCard;
        if (bounds)
        {
            cluster.bounds = *bounds;
        }
        else
        {
            points.clear();
            const u32 from = mCards[cluster.firstCard].firstCorner;
            const u32 to = mCards[card - 1].firstCorner + mCards[card - 1].cornerCount;
            for (u32 i = from; i < to; ++i)
            {
                points.push_back(mPositions[mCorners[i]]);
            }
            const meshopt_Bounds s =
                meshopt_computeSphereBounds(&points[0].x, points.size(), sizeof(float3), nullptr, 0);
            cluster.bounds = {float3(s.center[0], s.center[1], s.center[2]), s.radius, 0.0f};
        }
        mClusters.push_back(cluster);
    }
}

void LeafCardLevels::Pair(std::span<u32> cards, std::vector<std::pair<u32, u32>>& pairs) const
{
    if (cards.size() == 1)
    {
        pairs.emplace_back(cards[0], kNone);
        return;
    }
    if (cards.size() == 2)
    {
        pairs.emplace_back(cards[0], cards[1]);
        return;
    }
    if (cards.size() == 3)
    {
        auto distance2 = [&](u32 a, u32 b)
        {
            const float3 d = mCards[a].centre - mCards[b].centre;
            return hlsl::dot(d, d);
        };
        const float d01 = distance2(cards[0], cards[1]);
        const float d02 = distance2(cards[0], cards[2]);
        const float d12 = distance2(cards[1], cards[2]);
        const u32 alone = d01 <= d02 && d01 <= d12 ? 2u : (d02 <= d12 ? 1u : 0u);
        pairs.emplace_back(cards[alone == 0 ? 1 : 0], cards[alone == 2 ? 1 : 2]);
        pairs.emplace_back(cards[alone], kNone);
        return;
    }
    // An even half below the rest along the longest extent: only the last piece of a halving can be odd.
    const auto centre = [&](u32 i) { return mCards[i].centre; };
    const size_t mid = (cards.size() / 2 + 1) & ~size_t(1);
    SplitAt(cards, mid, LongestAxis(cards, centre), centre);
    Pair(cards.first(mid), pairs);
    Pair(cards.subspan(mid), pairs);
}

void LeafCardLevels::Combine(Card& a, Card& b, float& scale, float3& centre)
{
    if (b.area > a.area)
    {
        std::swap(a, b);
    }
    const float area = a.area + b.area;
    scale = a.area > 0.0f ? std::sqrt(area / a.area) : 1.0f;
    centre = area > 0.0f ? (a.centre * a.area + b.centre * b.area) / area : (a.centre + b.centre) * 0.5f;
}

float LeafCardLevels::PairError(u32 first, u32 second)
{
    Card a = mCards[first];
    Card b = mCards[second];
    float scale = 1.0f;
    float3 centre{};
    Combine(a, b, scale, centre);
    mScratch.clear();
    for (u32 i = 0; i < a.cornerCount; ++i)
    {
        mScratch.push_back(centre + (mPositions[mCorners[a.firstCorner + i]] - a.centre) * scale);
    }
    const Card* const both[] = {&a, &b};
    return Deviation(both);
}

float LeafCardLevels::Deviation(std::span<const Card* const> cards) const
{
    // The cards it stands for: their vertices from it.
    float error = 0.0f;
    for (const Card* card : cards)
    {
        for (u32 i = 0; i < card->originCount; ++i)
        {
            const Card& origin = mCards[mOrigins[card->firstOrigin + i]];
            for (u32 k = 0; k < origin.cornerCount; ++k)
            {
                error = std::max(error, TrianglesDistance(mPositions[mCorners[origin.firstCorner + k]], mScratch));
            }
        }
    }
    // Its vertices and the middles of its triangles and their edges from the nearest of them (where it reaches over a
    // gap between them).
    for (u32 t = 0; t + 2 < mScratch.size(); t += 3)
    {
        const float3 p0 = mScratch[t];
        const float3 p1 = mScratch[t + 1];
        const float3 p2 = mScratch[t + 2];
        for (const float3& q :
             {p0, p1, p2, (p0 + p1 + p2) * (1.0f / 3.0f), (p0 + p1) * 0.5f, (p1 + p2) * 0.5f, (p2 + p0) * 0.5f})
        {
            float nearest = std::numeric_limits<float>::max();
            for (const Card* card : cards)
            {
                for (u32 i = 0; i < card->originCount && nearest > error; ++i)
                {
                    nearest = std::min(nearest, Distance(q, mCards[mOrigins[card->firstOrigin + i]]));
                }
            }
            error = std::max(error, nearest);
        }
    }
    return error;
}

bool LeafCardLevels::Thin(std::span<const u32> cards, float pairError, float& error)
{
    mThinned.clear();
    mThinCorners.clear();
    mThinErrors.clear();
    u32 before = 0;
    u32 after = 0;
    for (const u32 card : cards)
    {
        mThinned.push_back(ThinCard(card));
        const Thinned& t = mThinned.back();
        before += mCards[card].cornerCount;
        after += t.cornerCount > 0 ? t.cornerCount : mCards[card].cornerCount;
        if (t.cornerCount > 0)
        {
            mThinErrors.push_back(t.error);
        }
    }
    if (mThinErrors.empty() || 4 * after > 3 * before)
    {
        return false;
    }
    const size_t median = mThinErrors.size() / 2;
    std::nth_element(mThinErrors.begin(), mThinErrors.begin() + std::ptrdiff_t(median), mThinErrors.end());
    const float typical = mThinErrors[median];
    if (typical > pairError)
    {
        return false;
    }
    // As with the pairs: one that would move far beside the others stays as it is.
    error = 0.0f;
    for (Thinned& t : mThinned)
    {
        if (t.error > 2.0f * typical)
        {
            t.cornerCount = 0;
        }
        else if (t.cornerCount > 0)
        {
            error = std::max(error, t.error);
        }
    }
    return true;
}

LeafCardLevels::Thinned LeafCardLevels::ThinCard(u32 index)
{
    const Card& card = mCards[index];
    Thinned out;
    if (card.cornerCount <= 6 || !(card.area > 0.0f))
    {
        return out;
    }
    std::array<u32, kCardMaxVertices> sources;
    std::array<float3, kCardMaxVertices> points;
    std::array<u32, 3 * kCardMaxTriangles> corners;
    std::array<u32, 3 * kCardMaxTriangles> kept;
    u32 vertices = 0;
    for (u32 i = 0; i < card.cornerCount; ++i)
    {
        const u32 source = mCorners[card.firstCorner + i];
        const u32 v = u32(std::find(sources.begin(), sources.begin() + vertices, source) - sources.begin());
        if (v == vertices)
        {
            sources[v] = source;
            points[v] = mPositions[source];
            ++vertices;
        }
        corners[i] = v;
    }
    const size_t target = std::max<size_t>(6, card.cornerCount / 6 * 3);
    const size_t count = meshopt_simplify(kept.data(), corners.data(), card.cornerCount, &points[0].x, vertices,
                                          sizeof(float3), target, std::numeric_limits<float>::max());
    float area = 0.0f;
    float3 weighted(0.0f);
    for (size_t t = 0; t + 2 < count; t += 3)
    {
        const float3 a = points[kept[t]];
        const float3 b = points[kept[t + 1]];
        const float3 c = points[kept[t + 2]];
        const float size = 0.5f * hlsl::length(hlsl::cross(b - a, c - a));
        area += size;
        weighted = weighted + (a + b + c) * (size / 3.0f);
    }
    if (count == 0 || count >= card.cornerCount || !(area > 0.25f * card.area))
    {
        return out; // it does not get smaller, or little of it would be left
    }
    out.firstCorner = u32(mThinCorners.size());
    out.cornerCount = u32(count);
    out.scale = std::sqrt(card.area / area);
    out.centre = weighted / area;
    mScratch.clear();
    for (size_t i = 0; i < count; ++i)
    {
        mThinCorners.push_back(sources[kept[i]]);
        mScratch.push_back(card.centre + (points[kept[i]] - out.centre) * out.scale);
    }
    const Card* const own[] = {&card};
    out.error = Deviation(own);
    return out;
}

u32 LeafCardLevels::AddCorners(const std::vector<u32>& source, u32 first, u32 count, float3 from, float scale,
                               float3 to)
{
    mVertexMap.clear();
    for (u32 i = 0; i < count; ++i)
    {
        const u32 old = source[first + i];
        u32 v = kNone;
        for (const auto& [before, after] : mVertexMap)
        {
            if (before == old)
            {
                v = after;
                break;
            }
        }
        if (v == kNone)
        {
            v = u32(mPositions.size());
            const float3 p = to + (mPositions[old] - from) * scale;
            mPositions.push_back(p);
            if (!mNormals.empty())
            {
                const float3 n = mNormals[old];
                mNormals.push_back(n);
            }
            if (!mUvs.empty())
            {
                const hlsl::float2 uv = mUvs[old];
                mUvs.push_back(uv);
            }
            mVertexMap.emplace_back(old, v);
        }
        mCorners.push_back(v);
    }
    return u32(mVertexMap.size());
}

void LeafCardLevels::Aggregate(u32 first, u32 second)
{
    if (second == kNone)
    {
        // Alone: the next level holds it as it is (as far from its own cards as before: within its clusters' error).
        Card copy = mCards[first];
        const u32 from = copy.firstCorner;
        copy.firstCorner = u32(mCorners.size());
        for (u32 i = 0; i < copy.cornerCount; ++i)
        {
            const u32 v = mCorners[from + i];
            mCorners.push_back(v);
        }
        mCards.push_back(copy);
        return;
    }
    Card a = mCards[first];
    Card b = mCards[second];
    float scale = 1.0f;
    float3 centre{};
    Combine(a, b, scale, centre);
    // a's corners on vertices of their own, scaled about its centre and moved to the pair's.
    Card c = a;
    c.firstCorner = u32(mCorners.size());
    c.firstOrigin = u32(mOrigins.size());
    c.originCount = a.originCount + b.originCount;
    c.area = a.area + b.area;
    c.centre = centre;
    for (const Card* card : {&a, &b})
    {
        for (u32 i = 0; i < card->originCount; ++i)
        {
            const u32 origin = mOrigins[card->firstOrigin + i];
            mOrigins.push_back(origin);
        }
    }
    AddCorners(mCorners, a.firstCorner, a.cornerCount, a.centre, scale, centre);
    mCards.push_back(c);
}

float LeafCardLevels::Distance(float3 p, const Card& card) const
{
    float best = std::numeric_limits<float>::max();
    for (u32 t = 0; t < card.cornerCount; t += 3)
    {
        const u32* corner = &mCorners[card.firstCorner + t];
        best = std::min(best, TriangleDistance(p, mPositions[corner[0]], mPositions[corner[1]], mPositions[corner[2]]));
    }
    return best;
}

void LeafCardLevels::Emit(const std::function<int(clodGroup, const clodCluster*, size_t)>& output) const
{
    std::vector<int> ids(mGroups.size(), -1);
    std::vector<clodCluster> clusters;
    for (u32 g = 0; g < mGroups.size(); ++g)
    {
        const Group& group = mGroups[g];
        clusters.clear();
        for (u32 c = group.firstCluster; c < group.firstCluster + group.clusterCount; ++c)
        {
            const Cluster& cluster = mClusters[c];
            const Card& firstCard = mCards[cluster.firstCard];
            const Card& lastCard = mCards[cluster.firstCard + cluster.cardCount - 1];
            clodCluster out = {};
            out.refined = cluster.producer == kNone ? -1 : ids[cluster.producer];
            out.bounds = ToClod(cluster.bounds);
            out.indices = mCorners.data() + firstCard.firstCorner;
            out.index_count = lastCard.firstCorner + lastCard.cornerCount - firstCard.firstCorner;
            for (u32 k = cluster.firstCard; k < cluster.firstCard + cluster.cardCount; ++k)
            {
                out.vertex_count += mCards[k].vertexCount;
            }
            clusters.push_back(out);
        }
        clodGroup out = {};
        out.depth = int(group.depth);
        out.simplified = ToClod(group.simplified);
        ids[g] = output(out, clusters.data(), clusters.size());
    }
}

} // namespace air::renderer

#endif // AIR_WITH_MESHOPTIMIZER
