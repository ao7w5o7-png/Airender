#pragma once

// Leaf cards' levels of detail (ClusterMeshPart::leafCards, docs/architecture.md §8.31). A simplifier cannot make a
// card of fewer than its two triangles: it drops whole cards or welds neighbours into shards. A foliage part's levels
// aggregate its cards instead: within each group a card is paired with a neighbour, and the larger of the two stays,
// scaled about its centre by the square root of the pair's area over its own (about sqrt(2)) and moved to the pair's
// area-weighted centre; a pair far apart beside the group's others stays apart. A level then holds about half the cards
// and the same area, so a canopy keeps its coverage from afar. Cards of more than two triangles (leaves cut round their
// outline) are thinned first, as long as that moves them less than pairing them would: each simplified to half its
// triangles and scaled about its centre back to the area it had. Clusters and groups are runs of the cards in a spatial
// order: cards share no edges, so no border needs locking. A group's error is the farthest an aggregate lies from the
// part's own cards it stands for (both ways: a cut at an error moves no card further), never less than the errors of
// the groups its clusters came from. The output is the cluster LOD builder's (clodBuild's callbacks):
// BuildClusteredMesh writes, measures and trees it as any other part's.
//
// Needs meshoptimizer (AIR_WITH_MESHOPTIMIZER): included only where clusterlod.h is.

#include "air/renderer/ClusterGeometry.h"

#include "clusterlod.h"

#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace air::renderer
{

class LeafCardLevels
{
public:
    // The levels of a part's leaf cards: its pieces, triangles joined by shared positions. False where they are no
    // cards (fewer than two pieces, or one larger than half a cluster): the part is then built as any other.
    bool Build(std::span<const float3> positions, std::span<const float3> normals, std::span<const hlsl::float2> uvs,
               std::span<const u32> indices);
    bool Built() const { return mBuilt; }
    // The vertices the levels use: the part's own, then the aggregates'. Normals and texture coordinates where the part
    // has its own: an aggregate's are its card's (it is only scaled and moved, its texture with it).
    std::span<const float3> Positions() const { return mPositions; }
    std::span<const float3> Normals() const { return mNormals; }
    std::span<const hlsl::float2> Uvs() const { return mUvs; }
    // clodBuild's callbacks: per group, level after level, its clusters (their corners index Positions()).
    void Emit(const std::function<int(clodGroup, const clodCluster*, size_t)>& output) const;

private:
    static constexpr u32 kNone = ~0u;
    struct Card
    {
        u32 firstCorner = 0; // mCorners, three per triangle
        u32 cornerCount = 0;
        u32 vertexCount = 0; // distinct
        u32 firstOrigin = 0; // mOrigins: the part's own cards it stands for
        u32 originCount = 0;
        float area = 0.0f;
        float3 centre{}; // area-weighted
    };
    struct Cluster
    {
        u32 firstCard = 0; // mCards
        u32 cardCount = 0;
        u32 producer = kNone; // the group (mGroups) it was aggregated in; kNone: the part's own cards
        ClusterLodBounds bounds;
    };
    struct Group
    {
        u32 depth = 0;
        u32 firstCluster = 0; // mClusters
        u32 clusterCount = 0;
        ClusterLodBounds simplified; // error kTerminalError: the coarsest
    };

    // Appends the clusters of cards [first, end), runs of them as large as a cluster takes. `bounds`: theirs (the
    // group's they were aggregated in), else a sphere around each one's vertices.
    void Clusterize(u32 first, u32 end, u32 producer, const ClusterLodBounds* bounds);
    // Pairs neighbouring cards (indices into mCards) by halving them along their centres' longest extent; an odd
    // one out stays alone (second kNone).
    void Pair(std::span<u32> cards, std::vector<std::pair<u32, u32>>& pairs) const;
    // How far the aggregate of cards a and b would lie from the part's own cards it stands for (both ways), which
    // bounds what a cut through it moves.
    float PairError(u32 a, u32 b);
    // Appends the aggregate of cards a and b (b kNone: a as it is).
    void Aggregate(u32 a, u32 b);
    // A card with half its triangles.
    struct Thinned
    {
        u32 firstCorner = 0; // mThinCorners
        u32 cornerCount = 0; // 0: the card stays as it is
        float scale = 1.0f;  // what brings its area back to the card's
        float3 centre{};     // of its triangles, which goes to the card's
        float error = 0.0f;  // how far it then lies from the part's own cards it stands for
    };
    // Makes them of a group's cards (mThinned) where that is the better step: it takes a quarter of their triangles or
    // more and moves the typical card no further than `pairError`, the typical pair's error. `error`: the largest.
    bool Thin(std::span<const u32> cards, float pairError, float& error);
    Thinned ThinCard(u32 card);
    // Appends corners on vertices of their own: the `count` in `source` from `first` on, scaled about `from` and moved
    // to `to`. Returns how many vertices.
    u32 AddCorners(const std::vector<u32>& source, u32 first, u32 count, float3 from, float scale, float3 to);
    // How far the triangles in mScratch lie from the part's own cards that `cards` stand for (both ways).
    float Deviation(std::span<const Card* const> cards) const;
    // The aggregate of cards a and b: a, the larger (swapped so), scaled about its centre and moved to theirs.
    static void Combine(Card& a, Card& b, float& scale, float3& centre);
    float Distance(float3 p, const Card& card) const;

    std::vector<float3> mPositions;
    std::vector<float3> mNormals;
    std::vector<hlsl::float2> mUvs;
    std::vector<u32> mCorners;
    std::vector<Card> mCards;                    // every level's, level after level
    std::vector<u32> mOrigins;                   // the first level's cards (indices into mCards) the cards stand for
    std::vector<Cluster> mClusters;              // every level's
    std::vector<Group> mGroups;                  // in the order Emit hands them out
    std::vector<std::pair<u32, u32>> mVertexMap; // Aggregate's: a card's vertices to its aggregate's
    std::vector<float3> mScratch;                // Deviation's: the new card's corners
    std::vector<Thinned> mThinned;               // Thin's, a group's
    std::vector<u32> mThinCorners;
    std::vector<float> mThinErrors;
    bool mBuilt = false;
};

// Builds a part's levels: its leaf cards' where `cards` holds them, else the cluster LOD builder's.
template <typename Output>
void BuildLods(const LeafCardLevels& cards, const clodConfig& config, const clodMesh& mesh, Output output)
{
    if (cards.Built())
    {
        cards.Emit(output);
    }
    else
    {
        clodBuild(config, mesh, output);
    }
}

} // namespace air::renderer
