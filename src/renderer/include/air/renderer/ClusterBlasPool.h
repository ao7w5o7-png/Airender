#pragma once

// Where each clustered instance's cluster BLAS stays between frames (docs/architecture.md §8.22): a block of one
// buffer per instance, holding the clusters its cut picks and a quarter more, so that a frame builds again only the
// instances whose cut changed, in place. The blocks follow each instance's cluster count as the traversal read back
// a few frames late: a block grows when the count outgrew it, shrinks once the count stayed under half of it for a
// while, and goes once its instance has not been traversed for a while (it draws its mesh's coarse BLAS); when the
// pool is full, the blocks of the instances idle longest make room. An instance without a block that holds its
// clusters is built in the frame's arena meanwhile. Not thread-safe: one owner, the frame thread.

#include "air/core/RangeAllocator.h"
#include "air/core/Types.h"

#include <functional>
#include <span>
#include <vector>

namespace air::renderer
{

class ClusterBlasPool
{
public:
    struct Block
    {
        u64 offset = RangeAllocator::kFailed; // in the pool's buffer, rhi::kClusterBlasAlignment aligned
        u64 bytes = 0;
        u32 capacity = 0;       // CLAS it holds (0: no block)
        u32 generation = 0;     // changes whenever the block does: the GPU builds the instance's BLAS again
        u64 lastUsed = 0;       // the last frame whose count was not 0
        u64 oversizedSince = 0; // the first frame of the current run of counts that need under half the block
    };
    struct Policy
    {
        u32 idleFrames = 240;  // a block whose instance is not traversed this long goes
        u32 shrinkFrames = 60; // a block over twice what its count needs this long shrinks
        u32 reuseDelay = 4;    // frames before a freed block's bytes are handed out again (frames in flight trace it)
    };

    // `bytesFor(capacity)`: the size of a cluster BLAS of up to `capacity` CLAS, as the device reports it.
    ClusterBlasPool(u64 bytes, u32 instanceCount, std::function<u64(u32)> bytesFor, Policy policy);

    // The capacity of a block for `clusters`: a quarter more, rounded up to one of four sizes per power of two
    // (16, 20, 24, 28, 32, 40, ...), so that a count growing a little at a time moves its block seldom.
    static u32 CapacityFor(u32 clusters);

    // One frame's cluster count per instance (0: not traversed), read back from an earlier frame; `frame` is the
    // current one, which takes the changes. Returns the instances whose block changed (moved, grew, shrank or went):
    // their GPU records need writing. Valid until the next call.
    std::span<const u32> Update(std::span<const u32> counts, u64 frame);

    const Block& Get(u32 instance) const { return mBlocks[instance]; }
    // Gives an instance's block back at once (the instance went: a streamed slot changed hands); its bytes are handed
    // out again after the reuse delay. The caller writes the instance's record.
    void Free(u32 instance, u64 frame) { Release(instance, frame); }
    // A block's bytes for `capacity` (one of CapacityFor's), 256-aligned.
    u64 BytesFor(u32 capacity);
    u64 Bytes() const { return mAllocator.Capacity(); }
    u64 UsedBytes() const { return mAllocator.Used(); } // freed blocks waiting for reuse included
    u32 BlockCount() const { return mBlockCount; }

private:
    bool Place(u32 instance, u32 capacity, std::span<const u32> counts, u64 frame);
    void Release(u32 instance, u64 frame);
    void Reclaim(u64 bytes, std::span<const u32> counts, u64 frame);

    RangeAllocator mAllocator;
    std::function<u64(u32)> mBytesFor;
    Policy mPolicy;
    std::vector<Block> mBlocks;
    std::vector<u64> mClassBytes; // BytesFor per capacity class (0: not asked yet)
    struct Pending
    {
        u64 offset;
        u64 bytes;
        u64 frame;
    };
    std::vector<Pending> mPending;
    std::vector<u32> mChanged;
    std::vector<u32> mIdle;
    u64 mReclaimedFrame = ~0ull;
    u32 mBlockCount = 0;
};

} // namespace air::renderer
