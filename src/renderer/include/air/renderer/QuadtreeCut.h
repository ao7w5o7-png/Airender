#pragma once

// A restricted cut of a quadtree of clusters (docs/architecture.md §8.30, §8.36): the coarsest nodes whose error a view
// cannot see, split further until no two neighbours differ by more than a level, each with the sides it stitches to a
// coarser neighbour (the template it takes, TerrainTemplateTriangles). The terrain's heightfield and the ocean's
// surface are such quadtrees: QuadtreeField is what the cut asks of one.
//
// The split nodes are kept per level as a bit per node where the field is small enough (a terrain: tens of
// thousands of nodes at its finest level), else as a set of the split nodes' keys (an ocean to the horizon: 2^24 nodes
// a side at its finest level, a few thousand split): the cut's work follows the nodes it visits either way, never the
// field's extent, and a steady frame allocates nothing.

#include "air/core/Types.h"
#include "air/renderer/shader/ClusterShared.h"

#include <functional>
#include <vector>

namespace air::renderer
{

// A node of the quadtree: level 0 the finest, (x, z) its place among its level's nodes, `mask` its stitched sides
// (gpu::kTerrainStitch*) once it is in a cut.
struct QuadtreeNode
{
    u32 level = 0;
    u32 x = 0;
    u32 z = 0;
    u32 mask = 0;
    u64 Key() const { return u64(level) | u64(x) << 8 | u64(z) << 36; }
};

// What a cut asks of a quadtree: its root's level (NodesPerSide(level) = 2^(Levels() - level) nodes a side), and per
// node a sphere holding its surface at any level and its children's spheres, and its error (how far its triangles may
// lie from the finest surface; never less than its children's), in the coordinates of the view the cut is for.
class QuadtreeField
{
public:
    virtual u32 Levels() const = 0;
    virtual void NodeSphere(u32 level, u32 x, u32 z, hlsl::float3& center, float& radius) const = 0;
    virtual float NodeError(u32 level, u32 x, u32 z) const = 0;
    u32 NodesPerSide(u32 level) const { return 1u << (Levels() - level); }

protected:
    QuadtreeField() = default;
    QuadtreeField(const QuadtreeField&) = default;
    QuadtreeField& operator=(const QuadtreeField&) = default;
    ~QuadtreeField() = default;
};

// A frame's cut of a quadtree.
class QuadtreeCut
{
public:
    // Asked before a node is split: whether its four children may be in the cut (their data resident, room for their
    // clusters this frame). `forced`: the restriction splits it whatever the answer (the caller makes room anyway).
    using RefineFn = std::function<bool(const QuadtreeNode& node, bool forced)>;

    // The coarsest nodes fine enough for `view` (ClusterFineEnough of their spheres and errors) that `refine` let be
    // split down to, then split further until no two neighbours differ by more than a level, with their stitch masks.
    void Select(const QuadtreeField& field, const gpu::ClusterTraversalConstants& view, const RefineFn& refine);
    const std::vector<QuadtreeNode>& Nodes() const { return mNodes; }
    u32 Visited() const { return mVisited; } // nodes tested
    u32 Forced() const { return mForced; }   // splits the restriction added
    // Whether the cut before this one split the node (its children, or their descendants, were in that cut): during
    // Select, which of a node's children without clusters of their own were split anyway, not new to the cut.
    bool WasSplit(u32 level, u32 x, u32 z) const { return mWasSplit.Contains(level, x, z); }
    // Whether this cut splits the node (after Select).
    bool IsSplit(u32 level, u32 x, u32 z) const { return mSplit.Contains(level, x, z); }
    // The level of the cut's node holding node (level, x, z) if that is coarser than `level` (`level` where the node is
    // in the cut or split): the restriction keeps it within two levels of any node touching it.
    u32 HoldingLevel(u32 level, u32 x, u32 z) const;

private:
    // Split nodes: a bit per node per level, or a set of keys (open addressing, linear probing).
    // Per level a bit per node where the level has few enough nodes, else a hash set of the split nodes (the
    // terrain's detail levels below its samples: split only where it is deformed).
    class SplitSet
    {
    public:
        void Reset(u32 levels, const std::vector<u32>& sides);
        bool Contains(u32 level, u32 x, u32 z) const;
        void Insert(u32 level, u32 x, u32 z);
        u32 Levels() const { return mLevels; }

    private:
        static u64 Key(u32 level, u32 x, u32 z) { return u64(level) | u64(x) << 6 | u64(z) << 35; }
        void Grow();

        u32 mLevels = 0;
        std::vector<u32> mSides;             // nodes a side per level
        std::vector<std::vector<u64>> mBits; // per level: its bits, empty where the level is sparse
        std::vector<u64> mSet;               // the dense levels' set bits (level, word index), cleared on reset
        std::vector<u64> mKeys;              // the sparse levels' split nodes: kEmpty where free
        u32 mCount = 0;
    };

    void Split(const QuadtreeField& field, QuadtreeNode node, const RefineFn& refine);

    SplitSet mSplit;
    SplitSet mWasSplit;
    std::vector<u32> mSides;
    std::vector<QuadtreeNode> mNodes;
    std::vector<QuadtreeNode> mStack;
    std::vector<QuadtreeNode> mWork;
    u32 mVisited = 0;
    u32 mForced = 0;
};

} // namespace air::renderer
