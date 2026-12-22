#include "air/rhi/GpuMemoryAllocator.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"

#include <algorithm>
#include <bit>

namespace air::rhi
{

// ===========================================================================
// TlsfAllocator
// ===========================================================================

TlsfAllocator::TlsfAllocator(u64 capacity) : mCapacity(capacity & ~(kMinBlockSize - 1))
{
    AIR_CHECK(mCapacity >= kMinBlockSize, "TLSF capacity {} too small", capacity);
    for (auto& row : mHeads)
    {
        for (u32& head : row)
        {
            head = kNull;
        }
    }
    const u32 root = NewNode();
    mNodes[root].offset = 0;
    mNodes[root].size = mCapacity;
    InsertFree(root);
}

void TlsfAllocator::MapInsert(u64 size, u32& fl, u32& sl)
{
    const u32 log2 = u32(std::bit_width(size)) - 1;
    sl = u32(size >> (log2 - kSecondLevelLog2)) - kSecondLevelCount;
    fl = log2 - kFirstLevelShift;
}

void TlsfAllocator::MapSearch(u64 size, u32& fl, u32& sl)
{
    const u32 log2 = u32(std::bit_width(size)) - 1;
    // Round up to the next size class so every block in the found list is large enough.
    size += (1ull << (log2 - kSecondLevelLog2)) - 1;
    MapInsert(size, fl, sl);
}

u32 TlsfAllocator::FindSuitable(u32 fl, u32 sl) const
{
    if (fl >= kFirstLevelCount)
    {
        return kNull;
    }
    u32 slMap = mSecondLevelBitmap[fl] & (~0u << sl);
    if (slMap == 0)
    {
        const u64 flMap = fl + 1 < 64 ? mFirstLevelBitmap & (~0ull << (fl + 1)) : 0;
        if (flMap == 0)
        {
            return kNull;
        }
        fl = u32(std::countr_zero(flMap));
        slMap = mSecondLevelBitmap[fl];
    }
    sl = u32(std::countr_zero(slMap));
    return mHeads[fl][sl];
}

void TlsfAllocator::InsertFree(u32 index)
{
    Node& node = mNodes[index];
    u32 fl, sl;
    MapInsert(node.size, fl, sl);
    node.free = true;
    node.prevFree = kNull;
    node.nextFree = mHeads[fl][sl];
    if (node.nextFree != kNull)
    {
        mNodes[node.nextFree].prevFree = index;
    }
    mHeads[fl][sl] = index;
    mFirstLevelBitmap |= 1ull << fl;
    mSecondLevelBitmap[fl] |= 1u << sl;
}

void TlsfAllocator::RemoveFree(u32 index)
{
    Node& node = mNodes[index];
    u32 fl, sl;
    MapInsert(node.size, fl, sl);
    if (node.prevFree != kNull)
    {
        mNodes[node.prevFree].nextFree = node.nextFree;
    }
    if (node.nextFree != kNull)
    {
        mNodes[node.nextFree].prevFree = node.prevFree;
    }
    if (mHeads[fl][sl] == index)
    {
        mHeads[fl][sl] = node.nextFree;
        if (node.nextFree == kNull)
        {
            mSecondLevelBitmap[fl] &= ~(1u << sl);
            if (mSecondLevelBitmap[fl] == 0)
            {
                mFirstLevelBitmap &= ~(1ull << fl);
            }
        }
    }
    node.prevFree = node.nextFree = kNull;
    node.free = false;
}

u32 TlsfAllocator::NewNode()
{
    u32 index;
    if (!mFreeNodeSlots.empty())
    {
        index = mFreeNodeSlots.back();
        mFreeNodeSlots.pop_back();
        mNodes[index] = Node{};
    }
    else
    {
        index = u32(mNodes.size());
        mNodes.emplace_back();
    }
    mNodes[index].inUse = true;
    return index;
}

void TlsfAllocator::ReleaseNode(u32 index)
{
    mNodes[index] = Node{};
    mFreeNodeSlots.push_back(index);
}

std::optional<TlsfAllocator::Allocation> TlsfAllocator::Allocate(u64 size, u64 alignment)
{
    if (size == 0)
    {
        return std::nullopt;
    }
    alignment = alignment < kMinBlockSize ? kMinBlockSize : alignment;
    AIR_CHECK(IsPow2(alignment), "alignment {} is not a power of two", alignment);
    size = AlignUp(size, kMinBlockSize);

    u32 fl, sl;
    if (IsEmpty())
    {
        // One coalesced range at offset zero needs no padding. A heap sized
        // to the remaining budget can fall below the rounded-up search class.
        if (size > mCapacity)
            return std::nullopt;
        MapInsert(mCapacity, fl, sl);
    }
    else
    {
        // Offsets are multiples of kMinBlockSize, so worst-case front padding is alignment - kMinBlockSize.
        const u64 searchSize = size + alignment - kMinBlockSize;
        if (searchSize > mCapacity)
            return std::nullopt;
        MapSearch(searchSize, fl, sl);
    }
    const u32 index = FindSuitable(fl, sl);
    if (index == kNull)
    {
        return std::nullopt;
    }
    RemoveFree(index);

    // Split off front padding as its own free block. The previous physical block is never free
    // (free neighbours are always coalesced), so no merge is needed.
    const u64 alignedOffset = AlignUp(mNodes[index].offset, alignment);
    const u64 padding = alignedOffset - mNodes[index].offset;
    if (padding > 0)
    {
        const u32 front = NewNode();
        Node& node = mNodes[index];
        mNodes[front].offset = node.offset;
        mNodes[front].size = padding;
        mNodes[front].prevPhys = node.prevPhys;
        mNodes[front].nextPhys = index;
        if (node.prevPhys != kNull)
        {
            mNodes[node.prevPhys].nextPhys = front;
        }
        node.prevPhys = front;
        node.offset += padding;
        node.size -= padding;
        InsertFree(front);
    }

    // Split off the tail.
    if (mNodes[index].size - size >= kMinBlockSize)
    {
        const u32 tail = NewNode();
        Node& node = mNodes[index];
        mNodes[tail].offset = node.offset + size;
        mNodes[tail].size = node.size - size;
        mNodes[tail].prevPhys = index;
        mNodes[tail].nextPhys = node.nextPhys;
        if (node.nextPhys != kNull)
        {
            mNodes[node.nextPhys].prevPhys = tail;
        }
        node.nextPhys = tail;
        node.size = size;
        InsertFree(tail);
    }

    Node& node = mNodes[index];
    mUsed += node.size;
    ++mAllocationCount;
    return Allocation{node.offset, node.size, index};
}

void TlsfAllocator::Free(u32 index)
{
    AIR_CHECK(index < mNodes.size() && mNodes[index].inUse && !mNodes[index].free, "TLSF double free of node {}",
              index);
    mUsed -= mNodes[index].size;
    --mAllocationCount;

    const u32 prev = mNodes[index].prevPhys;
    if (prev != kNull && mNodes[prev].free)
    {
        RemoveFree(prev);
        Node& node = mNodes[index];
        node.offset = mNodes[prev].offset;
        node.size += mNodes[prev].size;
        node.prevPhys = mNodes[prev].prevPhys;
        if (node.prevPhys != kNull)
        {
            mNodes[node.prevPhys].nextPhys = index;
        }
        ReleaseNode(prev);
    }
    const u32 next = mNodes[index].nextPhys;
    if (next != kNull && mNodes[next].free)
    {
        RemoveFree(next);
        Node& node = mNodes[index];
        node.size += mNodes[next].size;
        node.nextPhys = mNodes[next].nextPhys;
        if (node.nextPhys != kNull)
        {
            mNodes[node.nextPhys].prevPhys = index;
        }
        ReleaseNode(next);
    }
    InsertFree(index);
}

u64 TlsfAllocator::GetLargestFreeBlock() const
{
    if (mFirstLevelBitmap == 0)
    {
        return 0;
    }
    // The highest non-empty size class holds the largest blocks; its list is unsorted.
    const u32 fl = u32(std::bit_width(mFirstLevelBitmap)) - 1;
    const u32 sl = u32(std::bit_width(mSecondLevelBitmap[fl])) - 1;
    u64 largest = 0;
    for (u32 i = mHeads[fl][sl]; i != kNull; i = mNodes[i].nextFree)
    {
        largest = std::max(largest, mNodes[i].size);
    }
    return largest;
}

bool TlsfAllocator::Validate() const
{
    u32 first = kNull;
    for (u32 i = 0; i < mNodes.size(); ++i)
    {
        if (mNodes[i].inUse && mNodes[i].prevPhys == kNull)
        {
            if (first != kNull)
            {
                return false; // two chain heads
            }
            first = i;
        }
    }
    if (first == kNull)
    {
        return false;
    }
    u64 expectedOffset = 0;
    u64 used = 0;
    u32 freeInChain = 0;
    bool prevFree = false;
    for (u32 i = first; i != kNull; i = mNodes[i].nextPhys)
    {
        const Node& node = mNodes[i];
        if (node.offset != expectedOffset || node.size == 0 || (node.free && prevFree))
        {
            return false;
        }
        if (node.nextPhys != kNull && mNodes[node.nextPhys].prevPhys != i)
        {
            return false;
        }
        expectedOffset += node.size;
        used += node.free ? 0 : node.size;
        freeInChain += node.free ? 1 : 0;
        prevFree = node.free;
    }
    u32 freeInLists = 0;
    for (u32 fl = 0; fl < kFirstLevelCount; ++fl)
    {
        for (u32 sl = 0; sl < kSecondLevelCount; ++sl)
        {
            const bool bit = (mSecondLevelBitmap[fl] >> sl) & 1u;
            if (bit != (mHeads[fl][sl] != kNull))
            {
                return false;
            }
            for (u32 i = mHeads[fl][sl]; i != kNull; i = mNodes[i].nextFree)
            {
                u32 nodeFl, nodeSl;
                MapInsert(mNodes[i].size, nodeFl, nodeSl);
                if (!mNodes[i].free || nodeFl != fl || nodeSl != sl)
                {
                    return false;
                }
                ++freeInLists;
            }
        }
    }
    return expectedOffset == mCapacity && used == mUsed && freeInChain == freeInLists;
}

// ===========================================================================
// Heap categories
// ===========================================================================

const char* ToString(HeapCategory category)
{
    switch (category)
    {
    case HeapCategory::Buffer: return "Buffers";
    case HeapCategory::RenderTargetTexture: return "RT/DS textures";
    case HeapCategory::Texture: return "Textures";
    case HeapCategory::All: return "Resources";
    case HeapCategory::Heap: return "Heaps (transient)";
    }
    return "?";
}

// ===========================================================================
// GpuMemoryAllocator
// ===========================================================================

namespace
{

// Heap sizes are multiples of D3D12's heap alignment (D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT).
constexpr u64 kHeapGranularity = 64 * 1024;

bool IsHostVisible(MemoryLocation location)
{
    return location != MemoryLocation::DeviceLocal;
}

} // namespace

GpuMemoryAllocator::GpuMemoryAllocator(IGpuHeapProvider& provider, Config config) : mProvider(provider), mConfig(config)
{
}

GpuMemoryAllocator::~GpuMemoryAllocator()
{
    for (auto& [key, pool] : mPools)
    {
        if (pool->allocationCount > 0)
        {
            AIR_LOG(Warning, "GpuMemory", "pool {}{} ({}) destroyed with {} live allocations ({} bytes)",
                    pool->memoryTypeKey, pool->small ? " (small)" : "", ToString(pool->location), pool->allocationCount,
                    pool->usedBytes);
        }
        for (Block& block : pool->blocks)
        {
            if (block.alive)
            {
                mProvider.DestroyHeap(pool->memoryTypeKey, block.heap);
            }
        }
    }
}

GpuMemoryAllocator::Pool& GpuMemoryAllocator::GetPool(u32 memoryTypeKey, bool small, MemoryLocation location)
{
    std::lock_guard lock(mPoolsMutex);
    auto& pool = mPools[PoolKey(memoryTypeKey, small)];
    if (!pool)
    {
        pool = std::make_unique<Pool>();
        pool->location = location;
        pool->memoryTypeKey = memoryTypeKey;
        pool->small = small;
    }
    AIR_CHECK(pool->location == location, "memory type key {} used with two memory locations", memoryTypeKey);
    return *pool;
}

GpuMemoryAllocator::Pool* GpuMemoryAllocator::FindPool(u32 memoryTypeKey, bool small) const
{
    std::lock_guard lock(mPoolsMutex);
    auto it = mPools.find(PoolKey(memoryTypeKey, small));
    return it == mPools.end() ? nullptr : it->second.get();
}

u32 GpuMemoryAllocator::AddBlock(Pool& pool, Block block)
{
    block.alive = true;
    ++pool.heapsCreated;
    mResidentBytes[size_t(pool.location)].fetch_add(block.heap.size, std::memory_order_relaxed);
    if (!pool.freeBlockSlots.empty())
    {
        const u32 index = pool.freeBlockSlots.back();
        pool.freeBlockSlots.pop_back();
        pool.blocks[index] = std::move(block);
        return index;
    }
    pool.blocks.push_back(std::move(block));
    return u32(pool.blocks.size() - 1);
}

void GpuMemoryAllocator::DestroyBlock(Pool& pool, u32 index)
{
    if (pool.blocks[index].resident)
    {
        mResidentBytes[size_t(pool.location)].fetch_sub(pool.blocks[index].heap.size, std::memory_order_relaxed);
    }
    mProvider.DestroyHeap(pool.memoryTypeKey, pool.blocks[index].heap);
    pool.blocks[index] = Block{};
    pool.freeBlockSlots.push_back(index);
    ++pool.heapsReleased;
}

bool GpuMemoryAllocator::IsDedicated(const Request& request) const
{
    const u64 threshold =
        IsHostVisible(request.location) ? mConfig.hostVisibleDedicatedThreshold : mConfig.dedicatedThreshold;
    return request.forceDedicated || request.size >= threshold;
}

u64 GpuMemoryAllocator::NewBlockSize(const Pool& pool, const Request& request) const
{
    const u64 preferred = pool.small                        ? mConfig.smallHeapSize
                          : IsHostVisible(request.location) ? mConfig.hostVisibleHeapSize
                                                            : mConfig.defaultHeapSize;
    u64 largest = 0;
    for (const Block& block : pool.blocks)
    {
        if (block.alive && block.tlsf)
        {
            largest = std::max(largest, block.heap.size);
        }
    }
    // What the request needs in the worst case: TLSF pads the front up to the alignment.
    const u64 alignment = std::max(request.alignment, TlsfAllocator::kMinBlockSize);
    const u64 needed = AlignUp(request.size, TlsfAllocator::kMinBlockSize) + alignment - TlsfAllocator::kMinBlockSize;
    // The smallest step that is larger than every block of the pool and twice the request: a pool grows
    // 32, 64, 128, 256 MiB (preferred 256 MiB) instead of reserving 256 MiB for its first few buffers.
    u64 size = preferred;
    for (u32 step = 0; step < mConfig.smallerBlockSteps; ++step)
    {
        const u64 smaller = size / 2;
        if (smaller <= largest || smaller < 2 * needed)
        {
            break;
        }
        size = smaller;
    }
    size = AlignUp(std::max(size, needed), kHeapGranularity);
    if (largest != 0 && size > largest && size > mProvider.GetBudgetRoom(request.location))
    {
        // It does not fit in what is left of the video memory budget: the pool stops growing its blocks
        // (a larger block would mostly be free memory the OS has to make room for). Smaller blocks than
        // the pool has would only leave more partly used ones.
        size = AlignUp(std::max(largest, needed), kHeapGranularity);
    }
    return size;
}

std::optional<GpuAllocation> GpuMemoryAllocator::Allocate(const Request& request)
{
    AIR_CHECK(request.size > 0, "zero sized GPU allocation");
    const bool dedicated = IsDedicated(request);
    const bool small = !dedicated && request.size < mConfig.smallAllocationThreshold;
    Pool& pool = GetPool(request.memoryTypeKey, small, request.location);

    GpuAllocation result;
    result.memoryTypeKey = request.memoryTypeKey;
    result.location = request.location;
    result.mSmall = small;

    std::lock_guard lock(pool.mutex);
    if (dedicated)
    {
        const u64 size = AlignUp(request.size, kHeapGranularity);
        auto heap = mProvider.CreateHeap(request.memoryTypeKey, request.location, size);
        if (!heap)
        {
            AIR_LOG(Error, "GpuMemory", "out of memory: dedicated {} bytes in {}", size, ToString(request.location));
            return std::nullopt;
        }
        result.mHeapIndex = AddBlock(pool, Block{*heap, nullptr});
        result.mDedicated = true;
        result.nativeHeap = heap->native;
        result.mapped = heap->mapped;
        result.offset = 0;
        result.size = size;
        pool.usedBytes += size;
        ++pool.allocationCount;
        ++pool.dedicatedCount;
        return result;
    }

    auto fill = [&](u32 blockIndex, const TlsfAllocator::Allocation& a)
    {
        Block& block = pool.blocks[blockIndex];
        TakeBlock(pool, block);
        result.mHeapIndex = blockIndex;
        result.mTlsfNode = a.node;
        result.nativeHeap = block.heap.native;
        result.mapped = block.heap.mapped ? block.heap.mapped + a.offset : nullptr;
        result.offset = a.offset;
        result.size = a.size;
        pool.usedBytes += a.size;
        ++pool.allocationCount;
    };

    // The fullest resident block first (the fewest free bytes; ties by index): dense blocks fill up and
    // sparse ones drain, so that blocks become empty and can go. Visited in that order without sorting.
    const u64 needed = AlignUp(request.size, TlsfAllocator::kMinBlockSize);
    u64 previousFree = 0;
    u32 previous = ~0u;
    for (;;)
    {
        u32 best = ~0u;
        u64 bestFree = ~0ull;
        for (u32 i = 0; i < pool.blocks.size(); ++i)
        {
            const Block& block = pool.blocks[i];
            if (!block.alive || !block.tlsf || !block.resident)
            {
                continue;
            }
            const u64 free = block.tlsf->GetFreeBytes();
            const bool tried = previous != ~0u && (free < previousFree || (free == previousFree && i <= previous));
            if (free < needed || tried)
            {
                continue;
            }
            if (free < bestFree || (free == bestFree && i < best))
            {
                best = i;
                bestFree = free;
            }
        }
        if (best == ~0u)
        {
            break;
        }
        if (auto a = pool.blocks[best].tlsf->Allocate(request.size, request.alignment))
        {
            fill(best, *a);
            return result;
        }
        previous = best;
        previousFree = bestFree;
    }
    // The spare empty block is paged back in only when the resident blocks are full.
    for (u32 i = 0; i < pool.blocks.size(); ++i)
    {
        Block& block = pool.blocks[i];
        if (!block.alive || !block.tlsf || block.resident)
        {
            continue;
        }
        if (auto a = block.tlsf->Allocate(request.size, request.alignment))
        {
            SetBlockResident(pool, block, true);
            fill(i, *a);
            return result;
        }
    }

    const u64 heapSize = NewBlockSize(pool, request);
    auto heap = mProvider.CreateHeap(request.memoryTypeKey, request.location, heapSize);
    if (!heap)
    {
        AIR_LOG(Error, "GpuMemory", "out of memory: heap of {} bytes in {}", heapSize, ToString(request.location));
        return std::nullopt;
    }
    const u32 blockIndex = AddBlock(pool, Block{*heap, std::make_unique<TlsfAllocator>(heap->size)});
    auto a = pool.blocks[blockIndex].tlsf->Allocate(request.size, request.alignment);
    AIR_CHECK(a.has_value(), "fresh heap could not satisfy allocation");
    fill(blockIndex, *a);
    return result;
}

void GpuMemoryAllocator::Free(const GpuAllocation& allocation)
{
    if (!allocation.IsValid())
    {
        return;
    }
    Pool* pool = FindPool(allocation.memoryTypeKey, allocation.mSmall);
    AIR_CHECK(pool, "freeing allocation from unknown memory type {}", allocation.memoryTypeKey);

    std::lock_guard lock(pool->mutex);
    AIR_CHECK(allocation.mHeapIndex < pool->blocks.size() && pool->blocks[allocation.mHeapIndex].alive,
              "freeing allocation from dead heap");
    Block& block = pool->blocks[allocation.mHeapIndex];
    pool->usedBytes -= allocation.size;
    --pool->allocationCount;

    if (allocation.mDedicated)
    {
        --pool->dedicatedCount;
        DestroyBlock(*pool, allocation.mHeapIndex);
        return;
    }

    block.tlsf->Free(allocation.mTlsfNode);
    if (!block.tlsf->IsEmpty() || !mConfig.freeEmptyHeaps)
    {
        return;
    }
    // Keep one empty block, to avoid create/destroy thrashing: a second one goes at once.
    for (u32 i = 0; i < pool->blocks.size(); ++i)
    {
        const Block& other = pool->blocks[i];
        if (i != allocation.mHeapIndex && other.alive && other.tlsf && other.tlsf->IsEmpty())
        {
            DestroyBlock(*pool, allocation.mHeapIndex);
            return;
        }
    }
    block.emptySince = mFrame.load(std::memory_order_relaxed);
    // While it waits, it is the first of the process's video memory the OS pages out; Tick() pages it
    // out itself unless the budget is relaxed, and releases it.
    if (pool->location == MemoryLocation::DeviceLocal && !block.idle)
    {
        mProvider.SetIdle(allocation.memoryTypeKey, block.heap, true);
        block.idle = true;
    }
}

void GpuMemoryAllocator::TakeBlock(Pool& pool, Block& block)
{
    if (block.idle)
    {
        mProvider.SetIdle(pool.memoryTypeKey, block.heap, false);
        block.idle = false;
    }
}

void GpuMemoryAllocator::SetBlockResident(Pool& pool, Block& block, bool resident)
{
    if (block.resident == resident)
    {
        return;
    }
    if (resident)
    {
        mProvider.MakeResident(pool.memoryTypeKey, block.heap);
        mResidentBytes[size_t(pool.location)].fetch_add(block.heap.size, std::memory_order_relaxed);
    }
    else
    {
        mProvider.Evict(pool.memoryTypeKey, block.heap);
        mResidentBytes[size_t(pool.location)].fetch_sub(block.heap.size, std::memory_order_relaxed);
    }
    block.resident = resident;
}

void GpuMemoryAllocator::Tick(MemoryPressure pressure)
{
    const u64 frame = mFrame.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!mConfig.freeEmptyHeaps)
    {
        return;
    }
    // Under pressure the empty blocks go sooner: at once over the budget.
    const u32 keepFrames = pressure.Scale(mConfig.emptyHeapFrames);
    std::lock_guard lock(mPoolsMutex);
    for (auto& [key, pool] : mPools)
    {
        std::lock_guard poolLock(pool->mutex);
        for (u32 i = 0; i < pool->blocks.size(); ++i)
        {
            Block& block = pool->blocks[i];
            if (!block.alive || !block.tlsf || !block.tlsf->IsEmpty())
            {
                continue;
            }
            if (mConfig.emptyHeapFrames != 0 && frame - block.emptySince >= keepFrames)
            {
                DestroyBlock(*pool, i);
                continue;
            }
            // Kept: out of video memory unless the budget is relaxed. The GPU is done with it (its last
            // allocation was released after its frames), and paging it back in when needed costs less
            // than creating a heap.
            if (!pressure.IsRelaxed() && pool->location == MemoryLocation::DeviceLocal)
            {
                SetBlockResident(*pool, block, false);
            }
        }
    }
}

u64 GpuMemoryAllocator::ReleaseEmptyBlocks()
{
    u64 released = 0;
    std::lock_guard lock(mPoolsMutex);
    for (auto& [key, pool] : mPools)
    {
        std::lock_guard poolLock(pool->mutex);
        for (u32 i = 0; i < pool->blocks.size(); ++i)
        {
            const Block& block = pool->blocks[i];
            if (block.alive && block.tlsf && block.tlsf->IsEmpty())
            {
                released += block.heap.size;
                DestroyBlock(*pool, i);
            }
        }
    }
    return released;
}

void GpuMemoryAllocator::SetResident(const GpuAllocation& allocation, bool resident)
{
    AIR_CHECK(allocation.IsValid() && allocation.mDedicated, "SetResident: only dedicated allocations page alone");
    Pool* pool = FindPool(allocation.memoryTypeKey, allocation.mSmall);
    AIR_CHECK(pool, "SetResident: unknown memory type {}", allocation.memoryTypeKey);
    std::lock_guard lock(pool->mutex);
    Block& block = pool->blocks[allocation.mHeapIndex];
    AIR_CHECK(block.alive, "SetResident on a dead heap");
    SetBlockResident(*pool, block, resident);
}

GpuMemoryAllocator::Stats GpuMemoryAllocator::GetStats(MemoryLocation location) const
{
    Stats stats;
    for (const PoolStats& pool : GetPoolStats())
    {
        if (pool.location != location)
        {
            continue;
        }
        stats.reservedBytes += pool.stats.reservedBytes;
        stats.usedBytes += pool.stats.usedBytes;
        stats.heapCount += pool.stats.heapCount;
        stats.allocationCount += pool.stats.allocationCount;
        stats.dedicatedCount += pool.stats.dedicatedCount;
        stats.evictedHeapCount += pool.stats.evictedHeapCount;
        stats.evictedBytes += pool.stats.evictedBytes;
        stats.largestFreeBytes = std::max(stats.largestFreeBytes, pool.stats.largestFreeBytes);
        stats.heapsCreated += pool.stats.heapsCreated;
        stats.heapsReleased += pool.stats.heapsReleased;
    }
    return stats;
}

std::vector<GpuMemoryAllocator::PoolStats> GpuMemoryAllocator::GetPoolStats() const
{
    std::vector<PoolStats> result;
    std::lock_guard lock(mPoolsMutex);
    result.reserve(mPools.size());
    for (const auto& [key, pool] : mPools)
    {
        PoolStats out;
        out.memoryTypeKey = pool->memoryTypeKey;
        out.location = pool->location;
        out.smallAllocations = pool->small;
        std::lock_guard poolLock(pool->mutex);
        for (const Block& block : pool->blocks)
        {
            if (!block.alive)
            {
                continue;
            }
            HeapUsage heap;
            heap.id = reinterpret_cast<u64>(block.heap.native);
            heap.size = block.heap.size;
            heap.dedicated = !block.tlsf;
            heap.usedBytes = block.tlsf ? block.tlsf->GetUsedBytes() : block.heap.size;
            heap.largestFreeBytes = block.tlsf ? block.tlsf->GetLargestFreeBlock() : 0;
            heap.allocationCount = block.tlsf ? block.tlsf->GetAllocationCount() : 1;
            heap.resident = block.resident;
            out.stats.reservedBytes += heap.size;
            out.stats.largestFreeBytes = std::max(out.stats.largestFreeBytes, heap.largestFreeBytes);
            ++out.stats.heapCount;
            if (!block.resident)
            {
                out.stats.evictedBytes += heap.size;
                ++out.stats.evictedHeapCount;
            }
            out.heaps.push_back(heap);
        }
        out.stats.usedBytes = pool->usedBytes;
        out.stats.allocationCount = pool->allocationCount;
        out.stats.dedicatedCount = pool->dedicatedCount;
        out.stats.heapsCreated = pool->heapsCreated;
        out.stats.heapsReleased = pool->heapsReleased;
        result.push_back(std::move(out));
    }
    std::sort(result.begin(), result.end(),
              [](const PoolStats& a, const PoolStats& b)
              {
                  return a.memoryTypeKey != b.memoryTypeKey ? a.memoryTypeKey < b.memoryTypeKey
                                                            : a.smallAllocations < b.smallAllocations;
              });
    return result;
}

GpuMemoryAllocator::Stats GpuMemoryAllocator::GetTotalStats() const
{
    Stats total;
    for (u32 i = 0; i < u32(MemoryLocation::Count); ++i)
    {
        const Stats s = GetStats(MemoryLocation(i));
        total.reservedBytes += s.reservedBytes;
        total.usedBytes += s.usedBytes;
        total.heapCount += s.heapCount;
        total.allocationCount += s.allocationCount;
        total.dedicatedCount += s.dedicatedCount;
        total.evictedHeapCount += s.evictedHeapCount;
        total.evictedBytes += s.evictedBytes;
        total.largestFreeBytes = std::max(total.largestFreeBytes, s.largestFreeBytes);
        total.heapsCreated += s.heapsCreated;
        total.heapsReleased += s.heapsReleased;
    }
    return total;
}

} // namespace air::rhi
