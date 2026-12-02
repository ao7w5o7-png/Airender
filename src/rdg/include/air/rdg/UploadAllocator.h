#pragma once

// Linear allocator of memory the CPU writes and the GPU reads, for one frame's data: constants and
// tables shaders read in place, and the sources of the render graph's uploads (RenderGraph::UploadBuffer).
//
//   * Pages: buffers of Config::pageBytes in Config::location (default DeviceLocalHost: video memory
//     the CPU writes through ReBAR / D3D12 GPU_UPLOAD, plain upload memory where there is none), each
//     with one raw bindless view (ByteAddressBuffer) for the shaders that read their data in place.
//   * Allocate() bumps an offset in the frame's current page and takes another page when it is full.
//     An allocation larger than a page gets a page of its own, released after the frame.
//   * EndFrame(fence): the pages the frame wrote come back once the GPU has passed `fence`, the graphics
//     fence of the frame's last submission (the render graph joins the compute queue's work into it).
//     The frames in flight thus write different pages; the pool grows to what they need, and pages
//     unused for Config::retireAfterFrames frames are released.
//
// FrameRunner owns one and hands it to every frame's RenderGraph, which ends the frame in Execute().
//
// Threading: Allocate() may be called from any thread while passes record, without a lock: the
// current page is bumped with a compare-exchange, a full page is replaced by one thread (the others
// retry on the new one), and pages come from a lock-free stack of free ones or are created (the RHI
// device is thread-safe). EndFrame() and GetStats() belong to the frame thread, between frames: they
// alone recycle and release pages, so the pool needs no lock either.

#include "air/core/LockFree.h"
#include "air/rhi/RHIDevice.h"

#include <atomic>
#include <memory>
#include <vector>

namespace air::rdg
{

class UploadAllocator
{
public:
    struct Config
    {
        u64 pageBytes = 4ull << 20;
        rhi::MemoryLocation location = rhi::MemoryLocation::DeviceLocalHost;
        u32 retireAfterFrames = 120; // pages unused for this many frames are released
    };

    struct Allocation
    {
        rhi::BufferHandle buffer; // the page (BufferUsage::ShaderResource | CopySrc, stride 0)
        u64 offset = 0;
        u64 size = 0;
        // Mapped memory, write-combined: write it once, never read it back.
        void* cpu = nullptr;
        // The page's raw view: ByteAddressBuffer, the data at byte `offset`.
        rhi::BindlessIndex srv = rhi::kInvalidBindless;
    };

    struct Stats
    {
        u32 pages = 0;
        u64 pageBytes = 0;
        // The last frame ended with EndFrame():
        u64 bytes = 0; // allocated, without alignment padding
        u32 allocations = 0;
        u32 pagesUsed = 0;
        u32 pagesCreated = 0;
        u32 pagesReleased = 0;
    };

    // Page slots (4 GiB of default pages): a graph without an allocator of its own makes one per frame.
    static constexpr u32 kMaxPages = 1024;

    UploadAllocator(rhi::Device& device, Config config);
    explicit UploadAllocator(rhi::Device& device) : UploadAllocator(device, Config{}) {}
    ~UploadAllocator();
    UploadAllocator(const UploadAllocator&) = delete;
    UploadAllocator& operator=(const UploadAllocator&) = delete;

    // `alignment` is a power of two (256: constant buffers; 512: texture copy sources). Any thread.
    Allocation Allocate(u64 size, u64 alignment = 256);
    // Ends the frame, whose GPU work completes with `graphicsFence` on the graphics queue (0: nothing
    // was submitted, the pages are free at once). The frame thread, with no Allocate() running.
    void EndFrame(u64 graphicsFence);

    Stats GetStats() const; // the frame thread

private:
    struct Page
    {
        rhi::BufferHandle buffer;
        u8* cpu = nullptr;
        u64 size = 0;
        rhi::BindlessIndex srv = rhi::kInvalidBindless;
        std::atomic<u64> head{0}; // bump offset while it is the frame's current page
        u64 fence = 0;            // graphics fence of the last frame that wrote it (frame thread)
        u64 lastUsed = 0;         // allocator frame (frame thread)
        bool dedicated = false;   // larger than a page: released after its frame
        bool pooled = false;      // listed in mPooled (frame thread)
    };

    u32 CreatePage(u64 bytes, bool dedicated); // a slot index; any thread

    rhi::Device& mDevice;
    Config mConfig;
    std::unique_ptr<Page[]> mPages; // slots; a slot is owned by whoever holds its index
    IndexAllocator mSlots{kMaxPages};
    IndexStack mFree{kMaxPages};       // pooled pages the GPU is done with
    IndexStack mFramePages{kMaxPages}; // pages this frame writes
    std::atomic<u32> mCurrent{~0u};    // the page small allocations bump in
    std::vector<u32> mRetiring;        // written by earlier frames, maybe still read by the GPU (frame thread)
    std::vector<u32> mPooled;          // every pooled page (frame thread), for retirement and stats
    u64 mFrame = 1;
    // This frame's counters (any thread), published to mStats by EndFrame().
    std::atomic<u64> mBytes{0};
    std::atomic<u32> mAllocations{0};
    std::atomic<u32> mPagesCreated{0};
    Stats mStats;
};

} // namespace air::rdg
