#include "air/rdg/UploadAllocator.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <format>
#include <utility>

namespace air::rdg
{

UploadAllocator::UploadAllocator(rhi::Device& device, Config config)
    : mDevice(device), mConfig(config), mPages(std::make_unique<Page[]>(kMaxPages))
{
    AIR_CHECK(mConfig.pageBytes >= 64 * 1024, "UploadAllocator: pages of {} bytes are too small", mConfig.pageBytes);
    AIR_CHECK(mConfig.location != rhi::MemoryLocation::DeviceLocal && mConfig.location != rhi::MemoryLocation::Readback,
              "UploadAllocator: {} memory is not written by the CPU", rhi::ToString(mConfig.location));
}

UploadAllocator::~UploadAllocator()
{
    // Destroying is deferred by the device until the GPU is done with the pages.
    for (IndexStack* list : {&mFramePages, &mFree})
    {
        for (u32 index = list->TakeAll(); index != IndexStack::kNone; index = list->Next(index))
        {
            if (!mPages[index].pooled)
            {
                mDevice.DestroyBuffer(mPages[index].buffer);
            }
        }
    }
    for (const u32 index : mPooled)
    {
        mDevice.DestroyBuffer(mPages[index].buffer);
    }
}

u32 UploadAllocator::CreatePage(u64 bytes, bool dedicated)
{
    const u32 index = mSlots.Allocate();
    AIR_CHECK(index != IndexAllocator::kNone, "UploadAllocator: more than {} pages", kMaxPages);
    Page& page = mPages[index];
    page.size = bytes;
    page.dedicated = dedicated;
    page.pooled = false;
    page.fence = 0;
    page.lastUsed = 0;
    page.head.store(0, std::memory_order_relaxed);
    page.buffer =
        mDevice.CreateBuffer({.size = page.size,
                              .usage = rhi::BufferUsage::ShaderResource | rhi::BufferUsage::CopySrc,
                              .memory = mConfig.location,
                              .debugName = std::format("Upload{}[{}]", dedicated ? ".Dedicated" : "", index)});
    AIR_CHECK(page.buffer.IsValid(), "UploadAllocator: out of memory creating a page of {} bytes", page.size);
    page.cpu = static_cast<u8*>(mDevice.GetMappedPointer(page.buffer));
    AIR_CHECK(page.cpu, "UploadAllocator: {} memory is not mapped", rhi::ToString(mConfig.location));
    page.srv = mDevice.GetBindlessSRV(page.buffer);
    mPagesCreated.fetch_add(1, std::memory_order_relaxed);
    return index;
}

UploadAllocator::Allocation UploadAllocator::Allocate(u64 size, u64 alignment)
{
    AIR_CHECK(IsPow2(alignment), "UploadAllocator: alignment {} is not a power of two", alignment);
    size = std::max<u64>(size, 1);
    mAllocations.fetch_add(1, std::memory_order_relaxed);
    mBytes.fetch_add(size, std::memory_order_relaxed);
    if (size > mConfig.pageBytes)
    {
        const u32 index = CreatePage(AlignUp(size, 64 * 1024), true); // released after the frame
        mFramePages.Push(index);
        const Page& page = mPages[index];
        return {page.buffer, 0, size, page.cpu, page.srv};
    }
    for (;;)
    {
        u32 current = mCurrent.load(std::memory_order_acquire);
        if (current != ~0u)
        {
            Page& page = mPages[current];
            u64 head = page.head.load(std::memory_order_relaxed);
            for (u64 offset = AlignUp(head, alignment); offset + size <= page.size; offset = AlignUp(head, alignment))
            {
                if (page.head.compare_exchange_weak(head, offset + size, std::memory_order_relaxed))
                {
                    return {page.buffer, offset, size, page.cpu + offset, page.srv};
                }
            }
        }
        // The page is full (or the frame has none yet): swap in another one. Of the threads that find it
        // full at once, one installs its page; the others give theirs back and bump in the new one.
        u32 fresh = mFree.Pop();
        if (fresh == IndexStack::kNone)
        {
            fresh = CreatePage(mConfig.pageBytes, false);
        }
        mPages[fresh].head.store(0, std::memory_order_relaxed);
        if (mCurrent.compare_exchange_strong(current, fresh, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            mFramePages.Push(fresh);
        }
        else
        {
            mFree.Push(fresh); // unused: free as it was
        }
    }
}

void UploadAllocator::EndFrame(u64 graphicsFence)
{
    Stats stats;
    // The frame's pages wait for its fence; dedicated ones go (the device defers it past the GPU).
    for (u32 index = mFramePages.TakeAll(); index != IndexStack::kNone;)
    {
        const u32 next = mFramePages.Next(index);
        Page& page = mPages[index];
        page.fence = graphicsFence;
        page.lastUsed = mFrame;
        ++stats.pagesUsed;
        if (page.dedicated)
        {
            mDevice.DestroyBuffer(page.buffer);
            mSlots.Free(index);
            ++stats.pagesReleased;
        }
        else
        {
            if (!page.pooled)
            {
                page.pooled = true;
                mPooled.push_back(index);
            }
            mRetiring.push_back(index);
        }
        index = next;
    }
    mCurrent.store(~0u, std::memory_order_relaxed);
    // Written pages the GPU has finished are free again.
    std::erase_if(mRetiring,
                  [&](u32 index)
                  {
                      if (!mDevice.IsFenceComplete(rhi::QueueType::Graphics, mPages[index].fence))
                      {
                          return false;
                      }
                      mFree.Push(index);
                      return true;
                  });
    // Free pages unused for retireAfterFrames frames are released.
    for (u32 index = mFree.TakeAll(); index != IndexStack::kNone;)
    {
        const u32 next = mFree.Next(index);
        Page& page = mPages[index];
        if (!page.pooled) // created this frame by a thread that lost the race to install it
        {
            page.pooled = true;
            page.lastUsed = mFrame;
            mPooled.push_back(index);
        }
        if (mFrame - page.lastUsed >= mConfig.retireAfterFrames)
        {
            mDevice.DestroyBuffer(page.buffer);
            std::erase(mPooled, index);
            mSlots.Free(index);
            ++stats.pagesReleased;
        }
        else
        {
            mFree.Push(index);
        }
        index = next;
    }
    ++mFrame;

    stats.pages = u32(mPooled.size());
    for (const u32 index : mPooled)
    {
        stats.pageBytes += mPages[index].size;
    }
    stats.bytes = mBytes.exchange(0, std::memory_order_relaxed);
    stats.allocations = mAllocations.exchange(0, std::memory_order_relaxed);
    stats.pagesCreated = mPagesCreated.exchange(0, std::memory_order_relaxed);
    mStats = stats;
}

UploadAllocator::Stats UploadAllocator::GetStats() const
{
    return mStats;
}

} // namespace air::rdg
