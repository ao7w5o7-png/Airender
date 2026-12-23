#pragma once

// Memory for data that lives one frame (docs/architecture.md §4.7).
//
//   PagePool          blocks of 64 KiB (pages) up to 16 MiB in power-of-two size classes, recycled
//                     through one lock-free stack per class: taking and returning a block never touches
//                     the general allocator once the pool is warm. Thread-safe. Free blocks beyond
//                     Config::keepFreeBytes go back to the general allocator.
//   LinearAllocator   a bump allocator over pool pages: Allocate() moves a pointer, New<T>() also
//                     remembers T's destructor, Reset() runs the destructors (newest first) and hands
//                     every block back at once. One thread at a time. A request larger than half a page
//                     takes a pool block of its own (the general allocator's above 16 MiB).
//   ArenaAllocator<T> a standard allocator over a LinearAllocator, for containers that live as long as
//                     it does (ArenaVector<T>); deallocate() does nothing, Reset() frees everything.
//
// A render graph allocates its passes, resources, barriers and execute callables from one of these, so
// a steady frame builds and destroys its graph without one general allocation for it.

#include "air/core/LockFree.h"
#include "air/core/Types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace air
{

class PagePool
{
public:
    static constexpr size_t kPageBytes = 64 * 1024;
    static constexpr u32 kClassCount = 9;                                     // 64 KiB << 0 ... 8
    static constexpr size_t kMaxBlockBytes = kPageBytes << (kClassCount - 1); // 16 MiB
    static constexpr u32 kMaxBlocks = 1u << 14;                               // blocks in existence at once

    struct Config
    {
        u64 keepFreeBytes = 64ull << 20; // free blocks kept for the next frames, all classes together
    };
    struct Stats
    {
        u32 blocks = 0;     // blocks that exist (in use or free)
        u32 freeBlocks = 0; // of those, the free ones
        u64 freeBytes = 0;
        u64 created = 0;  // blocks taken from the general allocator, in total
        u64 acquired = 0; // Acquire() calls, in total
    };

    explicit PagePool(Config config);
    PagePool() : PagePool(Config{}) {}
    ~PagePool();
    PagePool(const PagePool&) = delete;
    PagePool& operator=(const PagePool&) = delete;

    // The pool the engine's allocators use.
    static PagePool& Global();

    // A block of at least `bytes` (at most kMaxBlockBytes), aligned to kBlockAlignment; *blockBytes receives
    // its size. The first sizeof(Header) bytes belong to the pool. Any thread.
    void* Acquire(size_t bytes, size_t* blockBytes);
    void* AcquirePage() { return Acquire(kPageBytes, nullptr); }
    // A block from Acquire() of this pool. Any thread.
    void Release(void* block);
    // Gives every free block back to the general allocator.
    void Trim();
    Stats GetStats() const;

    // Blocks are aligned to this. Their header fills the first cache line, so what follows starts on the
    // next one.
    static constexpr size_t kBlockAlignment = 64;
    struct Header // at the start of every block
    {
        u32 slot = 0;
        u32 sizeClass = 0;
        u8 padding[kBlockAlignment - 2 * sizeof(u32)] = {};
    };
    static_assert(sizeof(Header) == kBlockAlignment);

private:
    static u32 ClassOf(size_t bytes);

    Config mConfig;
    std::unique_ptr<void*[]> mBlocks; // slot -> block (owned by whoever holds the slot)
    IndexAllocator mSlots{kMaxBlocks};
    std::unique_ptr<IndexStack> mFree[kClassCount];
    std::atomic<u64> mFreeBytes{0};
    std::atomic<u32> mFreeCount{0};
    std::atomic<u64> mCreated{0};
    std::atomic<u64> mAcquired{0};
};

class LinearAllocator
{
public:
    explicit LinearAllocator(PagePool& pool = PagePool::Global()) noexcept : mPool(&pool) {}
    ~LinearAllocator() { Reset(); }
    LinearAllocator(const LinearAllocator&) = delete;
    LinearAllocator& operator=(const LinearAllocator&) = delete;

    // `alignment`: a power of two, at most 4096.
    void* Allocate(size_t size, size_t alignment = alignof(std::max_align_t))
    {
        if (mCursor)
        {
            const size_t padding =
                (alignment - (reinterpret_cast<uintptr_t>(mCursor) & (alignment - 1))) & (alignment - 1);
            if (padding + size <= size_t(mEnd - mCursor))
            {
                u8* at = mCursor + padding;
                mCursor = at + size;
                mUsedBytes += size;
                return at;
            }
        }
        return AllocateSlow(size, alignment);
    }

    // A T that lives until Reset(), destroyed there (newest first) unless trivially destructible.
    template <typename T, typename... Args> T* New(Args&&... args)
    {
        T* object = new (Allocate(sizeof(T), alignof(T))) T(std::forward<Args>(args)...);
        if constexpr (!std::is_trivially_destructible_v<T>)
        {
            AddFinalizer(object, [](void* p) { static_cast<T*>(p)->~T(); });
        }
        return object;
    }
    // Uninitialized storage for `count` trivially destructible T.
    template <typename T> T* AllocateArray(size_t count)
    {
        static_assert(std::is_trivially_destructible_v<T>, "AllocateArray: T must be trivially destructible");
        return static_cast<T*>(Allocate(sizeof(T) * count, alignof(T)));
    }
    // A copy that lives until Reset() (not null-terminated).
    std::string_view CopyString(std::string_view text);

    // Destroys what New() made, newest first, and hands the blocks back to the pool.
    void Reset();

    size_t GetUsedBytes() const { return mUsedBytes; } // since the last Reset()
    u32 GetPageCount() const { return mPageCount; }    // pool pages held
    u32 GetLargeCount() const { return mLargeCount; }  // blocks of their own held (pool or general)

private:
    struct Link // after a block's PagePool::Header: the blocks this allocator holds
    {
        Link* next = nullptr;
        bool pooled = true; // false: from the general allocator (larger than a pool block)
    };
    struct Finalizer
    {
        void (*destroy)(void*) = nullptr;
        void* object = nullptr;
        Finalizer* next = nullptr;
    };

    void* AllocateSlow(size_t size, size_t alignment);
    void AddFinalizer(void* object, void (*destroy)(void*));

    PagePool* mPool;
    Link* mBlocks = nullptr; // newest first
    u8* mCursor = nullptr;
    u8* mEnd = nullptr;
    Finalizer* mFinalizers = nullptr; // newest first
    size_t mUsedBytes = 0;
    u32 mPageCount = 0;
    u32 mLargeCount = 0;
};

template <typename T> class ArenaAllocator
{
public:
    using value_type = T;

    explicit ArenaAllocator(LinearAllocator& arena) noexcept : mArena(&arena) {}
    template <typename U> ArenaAllocator(const ArenaAllocator<U>& other) noexcept : mArena(other.mArena) {}

    // The standard's allocator interface names these.
    T* allocate(size_t count) // NOLINT(readability-identifier-naming)
    {
        // NOLINTNEXTLINE(bugprone-sizeof-expression): T may be a pointer, and that is the size meant
        return static_cast<T*>(mArena->Allocate(sizeof(T) * count, alignof(T)));
    }
    void deallocate(T*, size_t) noexcept {} // NOLINT(readability-identifier-naming): freed with the arena

    template <typename U> bool operator==(const ArenaAllocator<U>& other) const noexcept
    {
        return mArena == other.mArena;
    }

private:
    template <typename U> friend class ArenaAllocator;
    LinearAllocator* mArena;
};

template <typename T> using ArenaVector = std::vector<T, ArenaAllocator<T>>;

} // namespace air
