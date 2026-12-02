#pragma once

// Lock-free building blocks for state that many threads touch (docs/architecture.md §2.3).
//
//   IndexStack      indices in [0, capacity) on a stack any thread pushes to and pops from (objects
//                   kept in slots: a free list, recycled command allocators).
//   IndexAllocator  indices in [0, capacity) allocated and freed from any thread (descriptor slots):
//                   an IndexStack of freed ones plus a bump counter.
//   MpscStack<T>    an intrusive stack many threads push to and one consumer takes whole
//                   (deferred work handed to the thread that owns it).
//
// Lock-free: a thread that stalls in the middle of an operation never blocks the others.

#include "air/core/Types.h"

#include <atomic>
#include <memory>

namespace air
{

class IndexStack
{
public:
    static constexpr u32 kNone = ~0u;

    explicit IndexStack(u32 capacity) : mNext(std::make_unique<std::atomic<u32>[]>(capacity)) {}
    IndexStack(const IndexStack&) = delete;
    IndexStack& operator=(const IndexStack&) = delete;

    // `index` must not be on the stack already.
    void Push(u32 index)
    {
        u64 head = mHead.load(std::memory_order_relaxed);
        for (;;)
        {
            mNext[index].store(u32(head), std::memory_order_relaxed);
            if (mHead.compare_exchange_weak(head, Tagged(head, index), std::memory_order_release,
                                            std::memory_order_relaxed))
            {
                return;
            }
        }
    }

    // The newest index, or kNone when empty.
    u32 Pop()
    {
        u64 head = mHead.load(std::memory_order_acquire);
        for (;;)
        {
            const u32 index = u32(head);
            if (index == kNone)
            {
                return kNone;
            }
            // A stale `next` (the index was popped and pushed again meanwhile) fails the CAS: the tag
            // changed with every push and pop.
            const u32 next = mNext[index].load(std::memory_order_relaxed);
            if (mHead.compare_exchange_weak(head, Tagged(head, next), std::memory_order_acq_rel,
                                            std::memory_order_acquire))
            {
                return index;
            }
        }
    }

    // Empties the stack; returns its newest index (kNone: it was empty). Walk the rest with Next():
    // the caller owns them, and may push each back once it read its Next().
    u32 TakeAll()
    {
        u64 head = mHead.load(std::memory_order_acquire);
        while (!mHead.compare_exchange_weak(head, Tagged(head, kNone), std::memory_order_acq_rel,
                                            std::memory_order_acquire))
        {
        }
        return u32(head);
    }
    u32 Next(u32 index) const { return mNext[index].load(std::memory_order_relaxed); }

    bool IsEmpty() const { return u32(mHead.load(std::memory_order_acquire)) == kNone; }

private:
    // The head: index in the low half, a tag counting its changes in the high half (no ABA).
    static u64 Tagged(u64 head, u32 index) { return (((head >> 32) + 1) << 32) | index; }

    std::unique_ptr<std::atomic<u32>[]> mNext;
    std::atomic<u64> mHead{kNone};
};

class IndexAllocator
{
public:
    static constexpr u32 kNone = IndexStack::kNone;

    explicit IndexAllocator(u32 capacity) : mCapacity(capacity), mFree(capacity) {}
    IndexAllocator(const IndexAllocator&) = delete;
    IndexAllocator& operator=(const IndexAllocator&) = delete;

    // A free index, or kNone when all `capacity` are in use. Freed indices come back first.
    u32 Allocate()
    {
        u32 index = mFree.Pop();
        if (index == kNone)
        {
            index = mBump.load(std::memory_order_relaxed);
            do
            {
                if (index >= mCapacity)
                {
                    return kNone;
                }
            } while (!mBump.compare_exchange_weak(index, index + 1, std::memory_order_relaxed));
        }
        mInUse.fetch_add(1, std::memory_order_relaxed);
        return index;
    }

    void Free(u32 index)
    {
        mFree.Push(index);
        mInUse.fetch_sub(1, std::memory_order_relaxed);
    }

    u32 InUse() const { return mInUse.load(std::memory_order_relaxed); } // approximate while others allocate
    u32 Capacity() const { return mCapacity; }

private:
    const u32 mCapacity;
    IndexStack mFree;
    std::atomic<u32> mBump{0};
    std::atomic<u32> mInUse{0};
};

// `T` has a `T* next` member the stack links through.
template <typename T> class MpscStack
{
public:
    MpscStack() = default;
    MpscStack(const MpscStack&) = delete;
    MpscStack& operator=(const MpscStack&) = delete;

    void Push(T* node)
    {
        T* head = mHead.load(std::memory_order_relaxed);
        do
        {
            node->next = head;
        } while (!mHead.compare_exchange_weak(head, node, std::memory_order_release, std::memory_order_relaxed));
    }
    // Everything pushed so far, newest first (follow `next`); the stack is empty afterwards.
    T* TakeAll() { return mHead.exchange(nullptr, std::memory_order_acquire); }
    bool IsEmpty() const { return mHead.load(std::memory_order_acquire) == nullptr; }

private:
    std::atomic<T*> mHead{nullptr};
};

} // namespace air
