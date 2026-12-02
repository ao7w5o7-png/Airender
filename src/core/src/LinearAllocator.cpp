#include "air/core/LinearAllocator.h"

#include "air/core/Assert.h"
#include "air/core/Memory.h"

#include <algorithm>
#include <cstring>

namespace air
{

// ===================================================================================================
// PagePool
// ===================================================================================================

PagePool::PagePool(Config config) : mConfig(config), mBlocks(std::make_unique<void*[]>(kMaxBlocks))
{
    for (std::unique_ptr<IndexStack>& stack : mFree)
    {
        stack = std::make_unique<IndexStack>(kMaxBlocks);
    }
}

PagePool::~PagePool()
{
    Trim();
}

PagePool& PagePool::Global()
{
    static PagePool pool;
    return pool;
}

u32 PagePool::ClassOf(size_t bytes)
{
    u32 sizeClass = 0;
    while ((kPageBytes << sizeClass) < bytes)
    {
        ++sizeClass;
    }
    return sizeClass;
}

void* PagePool::Acquire(size_t bytes, size_t* blockBytes)
{
    AIR_CHECK(bytes <= kMaxBlockBytes, "PagePool: a block of {} bytes is larger than {}", bytes, kMaxBlockBytes);
    mAcquired.fetch_add(1, std::memory_order_relaxed);
    const u32 sizeClass = ClassOf(bytes);
    const size_t size = kPageBytes << sizeClass;
    if (blockBytes)
    {
        *blockBytes = size;
    }
    const u32 slot = mFree[sizeClass]->Pop();
    if (slot != IndexStack::kNone)
    {
        mFreeCount.fetch_sub(1, std::memory_order_relaxed);
        mFreeBytes.fetch_sub(size, std::memory_order_relaxed);
        return mBlocks[slot];
    }
    const u32 fresh = mSlots.Allocate();
    AIR_CHECK(fresh != IndexAllocator::kNone, "PagePool: more than {} blocks in use", kMaxBlocks);
    void* block = memory::Allocate(size, kBlockAlignment);
    AIR_CHECK(block, "PagePool: out of memory for a block of {} bytes", size);
    new (block) Header{fresh, sizeClass};
    mBlocks[fresh] = block;
    mCreated.fetch_add(1, std::memory_order_relaxed);
    return block;
}

void PagePool::Release(void* block)
{
    const Header header = *static_cast<const Header*>(block);
    AIR_DCHECK(header.slot < kMaxBlocks && mBlocks[header.slot] == block, "PagePool: block from another pool");
    const size_t size = kPageBytes << header.sizeClass;
    if (mFreeBytes.load(std::memory_order_relaxed) + size > mConfig.keepFreeBytes)
    {
        memory::Free(block, kBlockAlignment);
        mSlots.Free(header.slot);
        return;
    }
    mFreeBytes.fetch_add(size, std::memory_order_relaxed);
    mFreeCount.fetch_add(1, std::memory_order_relaxed);
    mFree[header.sizeClass]->Push(header.slot);
}

void PagePool::Trim()
{
    for (u32 sizeClass = 0; sizeClass < kClassCount; ++sizeClass)
    {
        for (u32 slot = mFree[sizeClass]->Pop(); slot != IndexStack::kNone; slot = mFree[sizeClass]->Pop())
        {
            mFreeCount.fetch_sub(1, std::memory_order_relaxed);
            mFreeBytes.fetch_sub(kPageBytes << sizeClass, std::memory_order_relaxed);
            memory::Free(mBlocks[slot], kBlockAlignment);
            mSlots.Free(slot);
        }
    }
}

PagePool::Stats PagePool::GetStats() const
{
    Stats stats;
    stats.blocks = mSlots.InUse();
    stats.freeBlocks = mFreeCount.load(std::memory_order_relaxed);
    stats.freeBytes = mFreeBytes.load(std::memory_order_relaxed);
    stats.created = mCreated.load(std::memory_order_relaxed);
    stats.acquired = mAcquired.load(std::memory_order_relaxed);
    return stats;
}

// ===================================================================================================
// LinearAllocator
// ===================================================================================================

namespace
{

// A block starts with the pool's header and this allocator's link; allocations come after.
constexpr size_t kBlockStart = 128;
static_assert(sizeof(PagePool::Header) + 16 <= kBlockStart);
constexpr size_t kMaxAlignment = 4096;
constexpr size_t kLargeRequest = (PagePool::kPageBytes - kBlockStart) / 2; // and above: a block of its own

} // namespace

void* LinearAllocator::AllocateSlow(size_t size, size_t alignment)
{
    AIR_DCHECK(IsPow2(alignment) && alignment <= kMaxAlignment, "LinearAllocator: alignment {}", alignment);
    if (size + alignment > kLargeRequest)
    {
        // A block of its own, so that no page is mostly wasted: from the pool up to its largest blocks
        // (a steady frame takes the same ones back every time), from the general allocator beyond.
        const size_t needed = kBlockStart + alignment + size;
        const bool pooled = needed <= PagePool::kMaxBlockBytes;
        u8* block = static_cast<u8*>(pooled ? mPool->Acquire(needed, nullptr)
                                            : memory::Allocate(needed, PagePool::kBlockAlignment));
        AIR_CHECK(block, "LinearAllocator: out of memory for {} bytes", size);
        mBlocks = new (block + sizeof(PagePool::Header)) Link{mBlocks, pooled};
        ++mLargeCount;
        mUsedBytes += size;
        u8* start = block + kBlockStart;
        return start + ((alignment - (reinterpret_cast<uintptr_t>(start) & (alignment - 1))) & (alignment - 1));
    }
    u8* page = static_cast<u8*>(mPool->AcquirePage());
    mBlocks = new (page + sizeof(PagePool::Header)) Link{mBlocks, true};
    ++mPageCount;
    mCursor = page + kBlockStart;
    mEnd = page + PagePool::kPageBytes;
    return Allocate(size, alignment);
}

void LinearAllocator::AddFinalizer(void* object, void (*destroy)(void*))
{
    auto* finalizer = static_cast<Finalizer*>(Allocate(sizeof(Finalizer), alignof(Finalizer)));
    finalizer->destroy = destroy;
    finalizer->object = object;
    finalizer->next = mFinalizers;
    mFinalizers = finalizer;
}

std::string_view LinearAllocator::CopyString(std::string_view text)
{
    if (text.empty())
    {
        return {};
    }
    char* copy = static_cast<char*>(Allocate(text.size(), 1));
    std::memcpy(copy, text.data(), text.size());
    return {copy, text.size()};
}

void LinearAllocator::Reset()
{
    for (Finalizer* f = mFinalizers; f;)
    {
        Finalizer* next = f->next; // the finalizer itself lives in a block released below
        f->destroy(f->object);
        f = next;
    }
    mFinalizers = nullptr;
    for (Link* link = mBlocks; link;)
    {
        Link* next = link->next;
        u8* block = reinterpret_cast<u8*>(link) - sizeof(PagePool::Header);
        if (link->pooled)
        {
            mPool->Release(block);
        }
        else
        {
            memory::Free(block, PagePool::kBlockAlignment);
        }
        link = next;
    }
    mBlocks = nullptr;
    mCursor = mEnd = nullptr;
    mUsedBytes = 0;
    mPageCount = 0;
    mLargeCount = 0;
}

} // namespace air
