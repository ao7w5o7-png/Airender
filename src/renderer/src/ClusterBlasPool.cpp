#include "air/renderer/ClusterBlasPool.h"

#include <algorithm>
#include <bit>

namespace air::renderer
{

namespace
{

constexpr u64 kBlockAlignment = 256; // rhi::kClusterBlasAlignment
constexpr u32 kSmallestCapacity = 16;

// The capacity classes: 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, ... (four per power of two from 16).
u32 ClassIndex(u32 capacity)
{
    if (capacity <= kSmallestCapacity)
    {
        return 0;
    }
    const u32 p = u32(std::bit_width(capacity)) - 1; // 2^p <= capacity
    const u32 step = 1u << (p - 2);
    return (p - 4) * 4 + (capacity - (1u << p)) / step;
}

} // namespace

ClusterBlasPool::ClusterBlasPool(u64 bytes, u32 instanceCount, std::function<u64(u32)> bytesFor, Policy policy)
    : mAllocator(bytes), mBytesFor(std::move(bytesFor)), mPolicy(policy), mBlocks(instanceCount)
{
}

u32 ClusterBlasPool::CapacityFor(u32 clusters)
{
    const u64 wanted = u64(clusters) + clusters / 4;
    if (wanted <= kSmallestCapacity)
    {
        return kSmallestCapacity;
    }
    const u32 p = u32(std::bit_width(wanted)) - 1;
    const u64 step = 1ull << (p - 2);
    return u32(std::min<u64>((wanted + step - 1) / step * step, 0x80000000ull));
}

u64 ClusterBlasPool::BytesFor(u32 capacity)
{
    const u32 index = ClassIndex(capacity);
    if (index >= mClassBytes.size())
    {
        mClassBytes.resize(index + 1, 0);
    }
    if (mClassBytes[index] == 0)
    {
        mClassBytes[index] = AlignUp(std::max<u64>(mBytesFor(capacity), 1), kBlockAlignment);
    }
    return mClassBytes[index];
}

void ClusterBlasPool::Release(u32 instance, u64 frame)
{
    Block& b = mBlocks[instance];
    if (b.capacity == 0)
    {
        return;
    }
    mPending.push_back({b.offset, b.bytes, frame});
    b.offset = RangeAllocator::kFailed;
    b.bytes = 0;
    b.capacity = 0;
    b.oversizedSince = 0;
    ++b.generation;
    --mBlockCount;
    mChanged.push_back(instance);
}

// The pool is full: the blocks of instances the last counts did not traverse go, idle longest first, until `bytes`
// have gone (they come back after the reuse delay). Once a frame.
void ClusterBlasPool::Reclaim(u64 bytes, std::span<const u32> counts, u64 frame)
{
    if (mReclaimedFrame == frame)
    {
        return;
    }
    mReclaimedFrame = frame;
    mIdle.clear();
    for (u32 i = 0; i < mBlocks.size(); ++i)
    {
        if (mBlocks[i].capacity > 0 && (i >= counts.size() || counts[i] == 0))
        {
            mIdle.push_back(i);
        }
    }
    std::sort(mIdle.begin(), mIdle.end(), [&](u32 a, u32 b) { return mBlocks[a].lastUsed < mBlocks[b].lastUsed; });
    u64 freed = 0;
    for (u32 i : mIdle)
    {
        if (freed >= bytes)
        {
            break;
        }
        freed += mBlocks[i].bytes;
        Release(i, frame);
    }
}

bool ClusterBlasPool::Place(u32 instance, u32 capacity, std::span<const u32> counts, u64 frame)
{
    const u64 bytes = BytesFor(capacity);
    u64 offset = mAllocator.Allocate(bytes, kBlockAlignment);
    if (offset == RangeAllocator::kFailed)
    {
        Reclaim(bytes, counts, frame); // room in a few frames
        return false;
    }
    Block& b = mBlocks[instance];
    if (b.capacity > 0)
    {
        mPending.push_back({b.offset, b.bytes, frame});
        --mBlockCount;
    }
    b.offset = offset;
    b.bytes = bytes;
    b.capacity = capacity;
    ++b.generation;
    b.oversizedSince = 0;
    ++mBlockCount;
    mChanged.push_back(instance);
    return true;
}

std::span<const u32> ClusterBlasPool::Update(std::span<const u32> counts, u64 frame)
{
    mChanged.clear();
    // Freed blocks' bytes come back once no frame in flight can still trace them.
    std::erase_if(mPending,
                  [&](const Pending& p)
                  {
                      if (frame < p.frame + mPolicy.reuseDelay)
                      {
                          return false;
                      }
                      mAllocator.Free(p.offset, p.bytes);
                      return true;
                  });
    const u32 n = u32(std::min(counts.size(), mBlocks.size()));
    for (u32 i = 0; i < n; ++i)
    {
        Block& b = mBlocks[i];
        const u32 count = counts[i];
        if (count == 0)
        {
            b.oversizedSince = 0;
            if (b.capacity > 0 && frame >= b.lastUsed + mPolicy.idleFrames)
            {
                Release(i, frame);
            }
            continue;
        }
        b.lastUsed = frame;
        const u32 wanted = CapacityFor(count);
        if (count > b.capacity)
        {
            Place(i, wanted, counts, frame); // else built in the arena until there is room
        }
        else if (b.capacity >= 2 * wanted)
        {
            if (b.oversizedSince == 0)
            {
                b.oversizedSince = frame;
            }
            else if (frame >= b.oversizedSince + mPolicy.shrinkFrames)
            {
                Place(i, wanted, counts, frame);
            }
        }
        else
        {
            b.oversizedSince = 0;
        }
    }
    return mChanged;
}

} // namespace air::renderer
