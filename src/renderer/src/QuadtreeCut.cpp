// A restricted cut of a quadtree of clusters (QuadtreeCut.h, docs/architecture.md §8.30, §8.36).

#include "air/renderer/QuadtreeCut.h"

#include "air/core/Assert.h"
#include "air/core/TaskSystem.h"

#include <algorithm>
#include <array>
#include <bit>

namespace air::renderer
{
namespace
{

using namespace air::hlsl;
using namespace air::gpu;

// ClusterLod.hlsli on the CPU: the clustered meshes' level of detail test, here without a detail grid.
struct QuadtreeLod
{
    // NOLINTBEGIN(readability-identifier-naming)
    static u32 DetailGridWord(u32 /*grid*/, u32 /*index*/) { return 0u; }
#include "air/renderer/shader/ClusterLod.hlsli"
    // NOLINTEND(readability-identifier-naming)
};

constexpr u64 kEmpty = ~u64(0);
// The most nodes a level keeps as bits (2 MB); larger levels keep their split nodes in a hash set.
constexpr size_t kDenseNodes = size_t(1) << 24;

u64 HashKey(u64 key)
{
    key ^= key >> 31;
    key *= 0x7fb5d329728ea185ull;
    key ^= key >> 27;
    return key;
}

// Whether a node is too coarse for the view (ClusterLod.hlsli's test of its sphere and error); a leaf never is.
bool TooCoarse(const QuadtreeField& field, const ClusterTraversalConstants& view, const QuadtreeNode& n)
{
    if (n.level == 0)
    {
        return false;
    }
    float3 center;
    float radius = 0.0f;
    float error = 0.0f;
    field.NodeLod(n.level, n.x, n.z, center, radius, error);
    QuadtreeLod lod;
    return !lod.ClusterFineEnoughWorld(view, center, radius, error, false);
}

} // namespace

// --- The split nodes ----------------------------------------------------------------------------------------------

void QuadtreeCut::SplitSet::Reset(u32 levels, const std::vector<u32>& sides)
{
    if (mLevels != levels || mSides != sides)
    {
        mLevels = levels;
        mSides = sides;
        mBits.assign(levels + 1, {});
        mSet.clear();
        for (u32 level = 1; level <= levels; ++level)
        {
            const size_t nodes = size_t(sides[level]) * sides[level];
            if (nodes <= kDenseNodes)
            {
                mBits[level].assign((nodes + 63) / 64, 0);
            }
        }
        mKeys.assign(4096, kEmpty);
        mCount = 0;
        return;
    }
    // Only the words set: a cut splits a few thousand nodes of millions.
    for (const u64 word : mSet)
    {
        mBits[word & 63][word >> 6] = 0;
    }
    mSet.clear();
    if (mCount > 0)
    {
        std::fill(mKeys.begin(), mKeys.end(), kEmpty);
    }
    mCount = 0;
}

bool QuadtreeCut::SplitSet::Contains(u32 level, u32 x, u32 z) const
{
    if (level == 0 || level > mLevels)
    {
        return false;
    }
    if (!mBits[level].empty())
    {
        const size_t bit = size_t(z) * mSides[level] + x;
        return (mBits[level][bit >> 6] >> (bit & 63)) & 1u;
    }
    const u64 key = Key(level, x, z);
    const size_t mask = mKeys.size() - 1;
    for (size_t i = HashKey(key) & mask;; i = (i + 1) & mask)
    {
        if (mKeys[i] == key)
        {
            return true;
        }
        if (mKeys[i] == kEmpty)
        {
            return false;
        }
    }
}

void QuadtreeCut::SplitSet::Insert(u32 level, u32 x, u32 z)
{
    if (!mBits[level].empty())
    {
        const size_t bit = size_t(z) * mSides[level] + x;
        u64& word = mBits[level][bit >> 6];
        if (word == 0)
        {
            mSet.push_back(u64(level) | u64(bit >> 6) << 6);
        }
        word |= u64(1) << (bit & 63);
        return;
    }
    if ((mCount + 1) * 2 > mKeys.size())
    {
        Grow();
    }
    const u64 key = Key(level, x, z);
    const size_t mask = mKeys.size() - 1;
    for (size_t i = HashKey(key) & mask;; i = (i + 1) & mask)
    {
        if (mKeys[i] == key)
        {
            return;
        }
        if (mKeys[i] == kEmpty)
        {
            mKeys[i] = key;
            ++mCount;
            return;
        }
    }
}

void QuadtreeCut::SplitSet::Grow()
{
    std::vector<u64> keys(mKeys.size() * 2, kEmpty);
    keys.swap(mKeys);
    const size_t mask = mKeys.size() - 1;
    for (const u64 key : keys)
    {
        if (key == kEmpty)
        {
            continue;
        }
        size_t i = HashKey(key) & mask;
        while (mKeys[i] != kEmpty)
        {
            i = (i + 1) & mask;
        }
        mKeys[i] = key;
    }
}

// --- The cut ---------------------------------------------------------------------------------------------------------

u32 QuadtreeCut::HoldingLevel(u32 level, u32 x, u32 z) const
{
    // Coarser than the node: an ancestor that is not split. The restriction keeps the cut within two levels of any
    // node touching this one, which a caller asks about.
    u32 holding = level;
    for (u32 up = 1; up <= 2 && level + up <= mSplit.Levels(); ++up)
    {
        if (!mSplit.Contains(level + up, x >> up, z >> up))
        {
            holding = level + up;
        }
        else
        {
            break;
        }
    }
    return holding;
}

void QuadtreeCut::Split(const QuadtreeField& field, QuadtreeNode node, const RefineFn& refine)
{
    if (mSplit.Contains(node.level, node.x, node.z))
    {
        return;
    }
    if (node.level < field.Levels())
    {
        Split(field, {node.level + 1, node.x >> 1, node.z >> 1}, refine);
    }
    refine(node, true);
    mSplit.Insert(node.level, node.x, node.z);
    ++mForced;
    for (u32 c = 0; c < 4; ++c)
    {
        mWork.push_back({node.level - 1, node.x * 2 + (c & 1), node.z * 2 + (c >> 1)});
    }
}

void QuadtreeCut::Select(const QuadtreeField& field, const ClusterTraversalConstants& view, const RefineFn& refine)
{
    const u32 levels = field.Levels();
    AIR_CHECK(levels < 30, "quadtree of {} levels", levels);
    mSides.resize(levels + 1);
    for (u32 level = 0; level <= levels; ++level)
    {
        mSides[level] = field.NodesPerSide(level);
    }
    std::swap(mWasSplit, mSplit);
    mSplit.Reset(levels, mSides);
    mNodes.clear();
    mStack.clear();
    mWork.clear();
    mVisited = 0;
    mForced = 0;
    // The subtrees below kTaskDepth levels under the root are each a task's, in the two passes over the tree.
    const u32 taskLevel = levels > kTaskDepth ? levels - kTaskDepth : 0u;
    TaskSystem& tasks = TaskSystem::Current();

    // The coarsest nodes fine enough, top down, in the order one stack takes them (the last child first). Each node's
    // test in parallel first (the levels down to the tasks' on this thread, each task's subtree on a task), as if
    // `refine` let every node too coarse be split; then here in that order, `refine` asked for each such node, a node
    // it refuses ending its subtree (the nodes below it, which follow it, are passed over).
    mVisits.clear();
    mTaskRoots.clear();
    mStack.push_back({levels, 0, 0});
    while (!mStack.empty())
    {
        QuadtreeNode n = mStack.back();
        mStack.pop_back();
        if (n.level == taskLevel && taskLevel > 0)
        {
            n.mask = kVisitTask + u32(mTaskRoots.size());
            mTaskRoots.push_back({n.level, n.x, n.z, 0});
            mVisits.push_back(n);
            continue;
        }
        n.mask = TooCoarse(field, view, n) ? kVisitSplit : kVisitFine;
        mVisits.push_back(n);
        if (n.mask == kVisitSplit)
        {
            for (u32 c = 0; c < 4; ++c)
            {
                mStack.push_back({n.level - 1, n.x * 2 + (c & 1), n.z * 2 + (c >> 1), 0});
            }
        }
    }
    const u32 roots = u32(mTaskRoots.size());
    if (mTaskNodes.size() < roots)
    {
        mTaskNodes.resize(roots);
    }
    tasks.ParallelFor(
        roots,
        [&](u32 task)
        {
            std::vector<QuadtreeNode>& out = mTaskNodes[task];
            out.clear();
            std::array<QuadtreeNode, 3 * 30 + 1> stack; // 3 more a level down
            u32 top = 0;
            stack[top++] = mTaskRoots[task];
            while (top > 0)
            {
                QuadtreeNode n = stack[--top];
                n.mask = TooCoarse(field, view, n) ? kVisitSplit : kVisitFine;
                out.push_back(n);
                if (n.mask == kVisitSplit)
                {
                    for (u32 c = 0; c < 4; ++c)
                    {
                        stack[top++] = {n.level - 1, n.x * 2 + (c & 1), n.z * 2 + (c >> 1), 0};
                    }
                }
            }
        },
        kTaskBatch);
    u32 passBelow = 0; // the level of a node refine refused: the nodes below it are passed over
    const auto take = [&](QuadtreeNode n)
    {
        if (passBelow > 0)
        {
            if (n.level < passBelow)
            {
                return;
            }
            passBelow = 0;
        }
        ++mVisited;
        const bool coarse = n.mask == kVisitSplit;
        n.mask = 0;
        if (coarse && refine(n, false))
        {
            mSplit.Insert(n.level, n.x, n.z);
        }
        else
        {
            mWork.push_back(n);
            passBelow = coarse ? n.level : 0u;
        }
    };
    for (const QuadtreeNode& v : mVisits)
    {
        if (v.mask < kVisitTask)
        {
            take(v);
            continue;
        }
        for (const QuadtreeNode& n : mTaskNodes[v.mask - kVisitTask])
        {
            take(n);
        }
    }

    // The restriction: a node's neighbours at its level must lie in nodes at most a level coarser, so the node two
    // levels up over each of them must be split.
    while (!mWork.empty())
    {
        const QuadtreeNode n = mWork.back();
        mWork.pop_back();
        if (mSplit.Contains(n.level, n.x, n.z) || n.level + 2 > levels)
        {
            continue;
        }
        const u32 side = mSides[n.level];
        const int dx[4] = {-1, 1, 0, 0};
        const int dz[4] = {0, 0, -1, 1};
        // A neighbour in the same 4 x 4 nodes has the node's own grandparent over it, which is split (the node's parent
        // is): only the sides on the edge of that block need a look.
        const bool edge[4] = {(n.x & 3u) == 0u, (n.x & 3u) == 3u, (n.z & 3u) == 0u, (n.z & 3u) == 3u};
        for (u32 s = 0; s < 4; ++s)
        {
            const i64 mx = i64(n.x) + dx[s];
            const i64 mz = i64(n.z) + dz[s];
            if (!edge[s] || mx < 0 || mz < 0 || mx >= i64(side) || mz >= i64(side))
            {
                continue;
            }
            const QuadtreeNode above{n.level + 2, u32(mx) >> 2, u32(mz) >> 2};
            if (!mSplit.Contains(above.level, above.x, above.z))
            {
                Split(field, above, refine);
            }
        }
    }

    // The cut, and each node's sides next to a coarser neighbour: those whose neighbour's parent is not split. In the
    // order one stack takes them, the subtrees below the tasks' level each a task's (the split nodes only read): a
    // split node among the visits stands for its task's nodes (its mask the task), the others are nodes of the cut.
    mVisits.clear();
    mTaskRoots.clear();
    mStack.push_back({levels, 0, 0});
    while (!mStack.empty())
    {
        QuadtreeNode n = mStack.back();
        mStack.pop_back();
        const bool split = mSplit.Contains(n.level, n.x, n.z);
        if (split && n.level == taskLevel && taskLevel > 0)
        {
            n.mask = kVisitTask + u32(mTaskRoots.size());
            mTaskRoots.push_back({n.level, n.x, n.z, 0});
            mVisits.push_back(n);
            continue;
        }
        if (split)
        {
            for (u32 c = 0; c < 4; ++c)
            {
                mStack.push_back({n.level - 1, n.x * 2 + (c & 1), n.z * 2 + (c >> 1), 0});
            }
            continue;
        }
        n.mask = StitchMask(n, levels);
        mVisits.push_back(n);
    }
    const u32 parts = u32(mTaskRoots.size());
    if (mTaskNodes.size() < parts)
    {
        mTaskNodes.resize(parts);
    }
    tasks.ParallelFor(
        parts,
        [&](u32 task)
        {
            std::vector<QuadtreeNode>& out = mTaskNodes[task];
            out.clear();
            std::array<QuadtreeNode, 3 * 30 + 1> stack;
            u32 top = 0;
            stack[top++] = mTaskRoots[task];
            while (top > 0)
            {
                QuadtreeNode n = stack[--top];
                if (mSplit.Contains(n.level, n.x, n.z))
                {
                    for (u32 c = 0; c < 4; ++c)
                    {
                        stack[top++] = {n.level - 1, n.x * 2 + (c & 1), n.z * 2 + (c >> 1), 0};
                    }
                    continue;
                }
                n.mask = StitchMask(n, levels);
                out.push_back(n);
            }
        },
        kTaskBatch);
    for (const QuadtreeNode& v : mVisits)
    {
        if (v.mask >= kVisitTask && mSplit.Contains(v.level, v.x, v.z))
        {
            const std::vector<QuadtreeNode>& part = mTaskNodes[v.mask - kVisitTask];
            mNodes.insert(mNodes.end(), part.begin(), part.end());
        }
        else
        {
            mNodes.push_back(v);
        }
    }
}

u32 QuadtreeCut::StitchMask(const QuadtreeNode& n, u32 levels) const
{
    // A neighbour with the node's own parent (split) is at its level: only the sides away from its siblings.
    u32 mask = 0;
    if (n.level < levels)
    {
        const u32 side = mSides[n.level];
        const int dx[4] = {-1, 1, 0, 0};
        const int dz[4] = {0, 0, -1, 1};
        const bool outer[4] = {(n.x & 1u) == 0u, (n.x & 1u) == 1u, (n.z & 1u) == 0u, (n.z & 1u) == 1u};
        for (u32 s = 0; s < 4; ++s)
        {
            const i64 mx = i64(n.x) + dx[s];
            const i64 mz = i64(n.z) + dz[s];
            if (outer[s] && mx >= 0 && mz >= 0 && mx < i64(side) && mz < i64(side) &&
                !mSplit.Contains(n.level + 1, u32(mx) >> 1, u32(mz) >> 1))
            {
                mask |= 1u << s;
            }
        }
    }
    return mask;
}

} // namespace air::renderer
