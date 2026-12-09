#pragma once

// Generational handle pool. Handles are plain values (cheap to copy, safe to log, compare and
// hash) and a stale handle is detected instead of dereferencing freed memory.
//
// Threading: every member function is thread-safe.
//   * Get() and Allocate() are lock-free: slots live in chunks that never move or go away while the
//     pool lives, a slot's generation and liveness are one atomic word (published with release once
//     the value is constructed), and free indices sit on a lock-free stack tagged against ABA. Command
//     recording looks handles up on every thread, so this is the path that must not serialise.
//   * Free(), Modify() and ForEach() take one structure lock: iteration must not see a value while it
//     is destroyed or half modified. They are the cold paths (destruction, diagnostics).
// Get() returns a pointer that stays valid until the handle is freed; the RHI only frees after the GPU
// is done (deferred deletion).

#include "air/core/Assert.h"
#include "air/core/Types.h"

#include <atomic>
#include <mutex>
#include <new>
#include <utility>

namespace air
{

template <typename Tag> struct Handle
{
    u32 index = 0;
    u32 generation = 0; // 0 == invalid

    bool IsValid() const { return generation != 0; }
    explicit operator bool() const { return IsValid(); }
    friend bool operator==(Handle, Handle) = default;
};

template <typename Tag, typename T> class HandlePool
{
public:
    using HandleType = Handle<Tag>;

    HandlePool() = default;
    HandlePool(const HandlePool&) = delete;
    HandlePool& operator=(const HandlePool&) = delete;
    ~HandlePool()
    {
        const u32 count = mNext.load(std::memory_order_acquire);
        for (u32 c = 0; c < kMaxChunks; ++c)
        {
            Slot* chunk = mChunks[c].load(std::memory_order_acquire);
            if (!chunk)
            {
                continue;
            }
            for (u32 i = 0; i < kChunkSize && c * kChunkSize + i < count; ++i)
            {
                if (IsLive(chunk[i].word.load(std::memory_order_acquire)))
                {
                    chunk[i].Value()->~T();
                }
            }
            delete[] chunk;
        }
    }

    template <typename... Args> HandleType Allocate(Args&&... args)
    {
        u32 index = PopFree();
        if (index == kNone)
        {
            index = mNext.fetch_add(1, std::memory_order_relaxed);
            AIR_CHECK(index < kMaxChunks * kChunkSize, "handle pool full ({} slots)", kMaxChunks * kChunkSize);
        }
        Slot& slot = SlotAt(index, true);
        ::new (static_cast<void*>(slot.storage)) T(std::forward<Args>(args)...);
        const u32 generation = slot.word.load(std::memory_order_relaxed) >> 1;
        slot.word.store((generation << 1) | 1u, std::memory_order_release); // live: Get() may see it now
        mLiveCount.fetch_add(1, std::memory_order_relaxed);
        return {index, generation};
    }

    void Free(HandleType handle)
    {
        std::lock_guard lock(mStructureMutex);
        Slot* slot = Lookup(handle);
        AIR_CHECK(slot, "freeing invalid or stale handle (index {}, gen {})", handle.index, handle.generation);
        const u32 next = handle.generation + 1 >= (1u << 31) ? 1u : handle.generation + 1;
        slot->word.store(next << 1, std::memory_order_release); // dead before the value goes
        slot->Value()->~T();
        mLiveCount.fetch_sub(1, std::memory_order_relaxed);
        PushFree(handle.index);
    }

    // Lock-free.
    T* Get(HandleType handle)
    {
        Slot* slot = Lookup(handle);
        return slot ? slot->Value() : nullptr;
    }

    // Calls fn(value) for a live element while holding the structure lock, so that ForEach sees the
    // change atomically. Returns false for an invalid or stale handle. fn must not call back into
    // this pool (other than Get).
    template <typename Fn> bool Modify(HandleType handle, Fn&& fn)
    {
        std::lock_guard lock(mStructureMutex);
        Slot* slot = Lookup(handle);
        if (!slot)
        {
            return false;
        }
        fn(*slot->Value());
        return true;
    }

    // Calls fn(handle, value) for every live element while holding the structure lock: fn must not
    // call back into this pool (other than Get).
    template <typename Fn> void ForEach(Fn&& fn) const
    {
        std::lock_guard lock(mStructureMutex);
        const u32 count = mNext.load(std::memory_order_acquire);
        for (u32 index = 0; index < count; ++index)
        {
            const Slot* chunk = mChunks[index / kChunkSize].load(std::memory_order_acquire);
            if (!chunk)
            {
                continue; // being created by an Allocate() that bumped the index first
            }
            const Slot& slot = chunk[index % kChunkSize];
            const u32 word = slot.word.load(std::memory_order_acquire);
            if (IsLive(word))
            {
                fn(HandleType{index, word >> 1}, *slot.Value());
            }
        }
    }

    u32 LiveCount() const { return mLiveCount.load(std::memory_order_relaxed); }

    // The live element's handle at `index`, invalid if there is none (a debug device resolving the made-up GPU
    // addresses it hands out). Lock-free.
    HandleType Find(u32 index) const
    {
        if (index >= mNext.load(std::memory_order_acquire))
        {
            return {};
        }
        const Slot* chunk = mChunks[index / kChunkSize].load(std::memory_order_acquire);
        const u32 word = chunk ? chunk[index % kChunkSize].word.load(std::memory_order_acquire) : 0u;
        return IsLive(word) ? HandleType{index, word >> 1} : HandleType{};
    }

private:
    static constexpr u32 kChunkSize = 1024;
    static constexpr u32 kMaxChunks = 4096;
    static constexpr u32 kNone = ~0u;

    struct Slot
    {
        // (generation << 1) | live. A slot starts free with generation 1.
        std::atomic<u32> word{1u << 1};
        std::atomic<u32> nextFree{kNone}; // on the free stack
        alignas(T) std::byte storage[sizeof(T)];

        T* Value() { return std::launder(reinterpret_cast<T*>(storage)); }
        const T* Value() const { return std::launder(reinterpret_cast<const T*>(storage)); }
    };

    static bool IsLive(u32 word) { return (word & 1u) != 0; }

    Slot& SlotAt(u32 index, bool create)
    {
        std::atomic<Slot*>& entry = mChunks[index / kChunkSize];
        Slot* chunk = entry.load(std::memory_order_acquire);
        if (!chunk && create)
        {
            Slot* fresh = new Slot[kChunkSize];
            if (entry.compare_exchange_strong(chunk, fresh, std::memory_order_acq_rel, std::memory_order_acquire))
            {
                chunk = fresh;
            }
            else
            {
                delete[] fresh; // another thread installed it first
            }
        }
        return chunk[index % kChunkSize];
    }

    Slot* Lookup(HandleType handle) const
    {
        if (!handle.IsValid() || handle.index >= kMaxChunks * kChunkSize)
        {
            return nullptr;
        }
        Slot* chunk = mChunks[handle.index / kChunkSize].load(std::memory_order_acquire);
        if (!chunk)
        {
            return nullptr;
        }
        Slot& slot = chunk[handle.index % kChunkSize];
        return slot.word.load(std::memory_order_acquire) == ((handle.generation << 1) | 1u) ? &slot : nullptr;
    }

    // The free stack's head: index in the low half, a tag counting its changes in the high half.
    u32 PopFree()
    {
        u64 head = mFreeHead.load(std::memory_order_acquire);
        for (;;)
        {
            const u32 index = u32(head);
            if (index == kNone)
            {
                return kNone;
            }
            const u32 next = SlotAt(index, false).nextFree.load(std::memory_order_relaxed);
            const u64 desired = (((head >> 32) + 1) << 32) | next;
            if (mFreeHead.compare_exchange_weak(head, desired, std::memory_order_acq_rel, std::memory_order_acquire))
            {
                return index;
            }
        }
    }

    void PushFree(u32 index)
    {
        Slot& slot = SlotAt(index, false);
        u64 head = mFreeHead.load(std::memory_order_relaxed);
        for (;;)
        {
            slot.nextFree.store(u32(head), std::memory_order_relaxed);
            const u64 desired = (((head >> 32) + 1) << 32) | index;
            if (mFreeHead.compare_exchange_weak(head, desired, std::memory_order_release, std::memory_order_relaxed))
            {
                return;
            }
        }
    }

    std::atomic<Slot*> mChunks[kMaxChunks] = {};
    std::atomic<u32> mNext{0};
    std::atomic<u64> mFreeHead{kNone};
    std::atomic<u32> mLiveCount{0};
    mutable std::mutex mStructureMutex; // guards destruction, Modify and ForEach of values
};

} // namespace air
