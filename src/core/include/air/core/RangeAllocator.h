#pragma once

// Ranges of a linear space (bytes of a GPU buffer, slots of a table) handed out and taken back in any
// order: best fit among the free ranges, neighbours merged when freed. O(log n) per call. Not
// thread-safe: one owner (the frame thread of whoever streams into the space). The free ranges' map nodes are
// used again: once the ranges have been as many as they get, calls allocate nothing (a streaming frame of Zorah
// allocated and freed hundreds of ranges, each a node in both maps).

#include "air/core/Types.h"

#include <iterator>
#include <map>
#include <utility>
#include <vector>

namespace air
{

class RangeAllocator
{
public:
    static constexpr u64 kFailed = ~0ull;

    explicit RangeAllocator(u64 capacity = 0) { Reset(capacity); }

    void Reset(u64 capacity)
    {
        mCapacity = capacity;
        mUsed = 0;
        mByOffset.clear();
        mBySize.clear();
        if (capacity > 0)
        {
            Insert(0, capacity);
        }
    }

    // The start of `size` units aligned to `alignment` (a power of two), kFailed when no free range holds them.
    u64 Allocate(u64 size, u64 alignment = 1)
    {
        if (size == 0)
        {
            size = 1;
        }
        for (auto it = mBySize.lower_bound(size); it != mBySize.end(); ++it)
        {
            const u64 offset = it->second;
            const u64 rangeSize = it->first;
            const u64 aligned = AlignUp(offset, alignment);
            if (aligned + size > offset + rangeSize)
            {
                continue; // alignment pushes it out: a larger range may hold it
            }
            Erase(offset, rangeSize);
            if (aligned > offset)
            {
                Insert(offset, aligned - offset);
            }
            if (aligned + size < offset + rangeSize)
            {
                Insert(aligned + size, offset + rangeSize - aligned - size);
            }
            mUsed += size;
            return aligned;
        }
        return kFailed;
    }

    // Returns [offset, offset + size) (as allocated) to the free ranges.
    void Free(u64 offset, u64 size)
    {
        if (size == 0)
        {
            size = 1;
        }
        mUsed -= size;
        u64 begin = offset;
        u64 end = offset + size;
        auto next = mByOffset.lower_bound(end);
        if (next != mByOffset.end() && next->first == end)
        {
            end += next->second;
            Erase(next->first, next->second);
        }
        auto after = mByOffset.lower_bound(begin);
        if (after != mByOffset.begin())
        {
            auto previous = std::prev(after);
            if (previous->first + previous->second == begin)
            {
                begin = previous->first;
                Erase(previous->first, previous->second);
            }
        }
        Insert(begin, end - begin);
    }

    u64 Capacity() const { return mCapacity; }
    u64 Used() const { return mUsed; }
    u64 Available() const { return mCapacity - mUsed; }
    u64 LargestFree() const { return mBySize.empty() ? 0 : mBySize.rbegin()->first; }
    size_t FreeRanges() const { return mByOffset.size(); }

private:
    void Insert(u64 offset, u64 size)
    {
        if (mSpareOffsets.empty())
        {
            mByOffset.emplace(offset, size);
        }
        else
        {
            std::map<u64, u64>::node_type node = std::move(mSpareOffsets.back());
            mSpareOffsets.pop_back();
            node.key() = offset;
            node.mapped() = size;
            mByOffset.insert(std::move(node));
        }
        if (mSpareSizes.empty())
        {
            mBySize.emplace(size, offset);
        }
        else
        {
            std::multimap<u64, u64>::node_type node = std::move(mSpareSizes.back());
            mSpareSizes.pop_back();
            node.key() = size;
            node.mapped() = offset;
            mBySize.insert(std::move(node));
        }
    }
    void Erase(u64 offset, u64 size)
    {
        if (std::map<u64, u64>::node_type node = mByOffset.extract(offset))
        {
            mSpareOffsets.push_back(std::move(node));
        }
        auto [first, last] = mBySize.equal_range(size);
        for (auto it = first; it != last; ++it)
        {
            if (it->second == offset)
            {
                mSpareSizes.push_back(mBySize.extract(it));
                break;
            }
        }
    }

    u64 mCapacity = 0;
    u64 mUsed = 0;
    std::map<u64, u64> mByOffset;    // free ranges: offset -> size
    std::multimap<u64, u64> mBySize; // the same: size -> offset
    // Nodes of erased ranges, for the next ranges inserted.
    std::vector<std::map<u64, u64>::node_type> mSpareOffsets;
    std::vector<std::multimap<u64, u64>::node_type> mSpareSizes;
};

} // namespace air
