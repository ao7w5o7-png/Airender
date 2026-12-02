#pragma once

// Memory and placed resources for render graph transients, kept from frame to frame.
//
//   * Heaps: a frame's transients are placed in a pooled heap instead of in a new heap every frame.
//     Consecutive frames share one heap: the most recently used heap that fits is taken at once, even
//     while the GPU still runs the frame before (one heap instead of one per frame in flight). That is
//     safe because a queue runs the frames in order and every transient's first barrier is an aliasing
//     barrier (D3D12: it waits for the earlier work on the queue that used the memory), and because a
//     frame's queues are joined at both ends: its compute queue starts after the frame's graphics
//     prologue (after all earlier graphics work) and its last graphics batch waits for its compute
//     work (RenderGraph::BuildBarriers). The Null device checks it (aliased memory reused on another
//     queue without a wait is a VALIDATION error).
//   * Placed resources: a transient described exactly like one an earlier frame placed at the same
//     offset of the same heap reuses that resource and its bindless descriptors. The pool remembers
//     the state the frame left it in; the graph's first barrier of the next frame starts there.
//   * Sizes: heap sizes are multiples of Config::heapGranularity. A frame that outgrows every heap gets
//     a new one with Config::growthPercent of headroom, and the idle heaps smaller than it go (they
//     could only hold frames the new one holds too); a heap that stays far too large for
//     Config::shrinkAfterFrames frames is replaced by one that fits.
//   * Heaps and resources unused for Config::retireAfterFrames frames are released (the device defers
//     the release until the GPU is done with them).
//   * The video memory budget (Device::GetVideoMemoryBudget, rhi::MemoryPressure; docs/architecture.md
//     §4.5): a heap no frame used is the first of the process's memory the OS pages out
//     (ResidencyPriority::Idle). While the budget is relaxed it stays resident until its release; above
//     that it is evicted after Config::evictAfterFrames frames, and idle heaps are released, oversized
//     ones shrunk and new ones given headroom, the less the closer the process gets to its budget: over
//     it, idle heaps go after the frames in flight, heaps get no headroom. A frame takes an evicted heap
//     back (MakeResident, the GPU waits for the page-in); frames prefer resident heaps.
//
// Within a frame, transients share memory when their lifetimes do not overlap: the render graph
// computes the offsets, this pool only keeps what outlives the frame. FrameRunner owns one and hands
// it to every frame's RenderGraph. Single threaded: used by the thread that builds the graphs.

#include "air/rhi/RHIDevice.h"

#include <unordered_map>
#include <vector>

namespace air::rdg
{

class TransientResourcePool
{
public:
    struct Config
    {
        // The delays and the headroom below are for a relaxed budget; under pressure they are scaled
        // down (rhi::MemoryPressure::Scale), the delays not below the frames in flight + 1.
        u64 heapGranularity = 16ull << 20; // heap sizes are rounded up to a multiple of this
        u32 growthPercent = 12;            // headroom of a heap made because a frame outgrew the others
        // Heaps and resources unused for this many frames are released (resources: always this many).
        u32 retireAfterFrames = 120;
        // Heaps unused for this many frames are evicted once the budget is not relaxed (0: never).
        u32 evictAfterFrames = 30;
        // A heap more than twice (and 64 MiB more than) what the frames need for this many frames in a
        // row is replaced by one that fits (0: never).
        u32 shrinkAfterFrames = 240;
    };

    struct Stats
    {
        u32 heaps = 0;
        u64 heapBytes = 0;
        u32 resources = 0;    // placed resources kept for later frames
        u64 evictedBytes = 0; // in evicted heaps (included in heapBytes)
        // The last frame ended with EndFrame():
        u32 heapsCreated = 0;
        u32 resourcesCreated = 0;
        u32 resourcesReused = 0;
        u32 heapsReleased = 0;
        u32 resourcesReleased = 0;
        u32 heapsEvicted = 0;
        u32 heapsMadeResident = 0;
    };

    // A placed resource handed to the frame.
    struct Placement
    {
        rhi::TextureHandle texture;
        rhi::BufferHandle buffer;
        rhi::Access state = rhi::Access::None; // the state it is in now: the frame's first barrier starts here
        u32 entry = 0;                         // for SetFinalState()
        bool reused = false;                   // placed by an earlier frame
    };

    TransientResourcePool(rhi::Device& device, Config config);
    explicit TransientResourcePool(rhi::Device& device) : TransientResourcePool(device, Config{}) {}
    ~TransientResourcePool();
    TransientResourcePool(const TransientResourcePool&) = delete;
    TransientResourcePool& operator=(const TransientResourcePool&) = delete;

    // A heap of at least `bytes` for this frame's transients; returns its slot for the calls below.
    // `created`: whether it is a new heap.
    u32 AcquireHeap(u64 bytes, bool* created = nullptr);
    rhi::HeapHandle GetHeap(u32 slot) const { return mHeaps[slot].heap; }
    // A resource placed at `offset` of the frame's heap. `firstQueue` runs its first barrier: a pooled
    // resource left in a state that queue cannot transition from is not reused.
    Placement AcquireTexture(u32 slot, u64 offset, const rhi::TextureDesc& desc, rhi::QueueType firstQueue);
    Placement AcquireBuffer(u32 slot, u64 offset, const rhi::BufferDesc& desc, rhi::QueueType firstQueue);
    // The state the frame leaves a placed resource in.
    void SetFinalState(u32 slot, u32 entry, rhi::Access state);
    // The size and alignment a transient needs in a heap: asked of the device once per description (a
    // driver call), then remembered while frames keep asking for it.
    rhi::AllocationInfo GetAllocationInfo(const rhi::TextureDesc& desc);
    rhi::AllocationInfo GetAllocationInfo(const rhi::BufferDesc& desc);
    // Ends the frame, whose GPU work completes with `graphicsFence` on the graphics queue. `slot` is
    // the frame's heap, ~0u for a frame without transients. Releases what has been unused for long.
    void EndFrame(u32 slot, u64 graphicsFence);
    // Releases now what has been unused for `unusedFrames` frames (frames in flight + 1 keeps what
    // the next frames need). Between frames only. EndFrame() does this by itself as the budget
    // requires.
    void Trim(u32 unusedFrames);

    const Stats& GetStats() const { return mStats; }

private:
    struct Entry
    {
        u64 offset = 0;
        bool isTexture = true;
        rhi::TextureDesc textureDesc;
        rhi::BufferDesc bufferDesc;
        rhi::TextureHandle texture;
        rhi::BufferHandle buffer;
        rhi::Access state = rhi::Access::None;
        u64 lastUsed = 0; // pool frame
        bool inUse = false;
    };
    struct Heap
    {
        rhi::HeapHandle heap;
        u64 size = 0;
        u64 fence = 0;           // graphics fence of the last frame that used it (diagnostics)
        u64 lastUsed = 0;        // pool frame
        u32 oversizedFrames = 0; // frames in a row it was far larger than the frame needed
        bool inUse = false;
        bool resident = true;
        bool idle = false; // no frame used it lately: ResidencyPriority::Idle
        std::vector<Entry> entries;
    };

    // What a resource's allocation info depends on (not its name).
    struct InfoKey
    {
        u64 size = 0; // buffers
        u32 fields[8] = {};
        bool operator==(const InfoKey&) const = default;
    };
    struct InfoKeyHash
    {
        size_t operator()(const InfoKey& key) const;
    };
    struct CachedInfo
    {
        rhi::AllocationInfo info;
        u64 lastUsed = 0; // pool frame
    };

    Placement Acquire(u32 slot, u64 offset, const rhi::TextureDesc* textureDesc, const rhi::BufferDesc* bufferDesc,
                      rhi::QueueType firstQueue);
    rhi::AllocationInfo CachedAllocationInfo(const InfoKey& key, const rhi::TextureDesc* textureDesc,
                                             const rhi::BufferDesc* bufferDesc);
    u32 CreateHeap(u64 size);
    void Release(Entry& entry);
    void ReleaseHeap(Heap& heap);
    // Releases the heaps unused for `heapFrames` frames and the resources unused for `entryFrames`.
    void ReleaseIdle(u32 heapFrames, u32 entryFrames);
    void MarkIdle();
    void EvictIdle();
    void UpdateTotals();
    // A delay for a relaxed budget, scaled by the pressure; not below what the frames in flight need.
    u32 Delay(u32 relaxedFrames) const;

    rhi::Device& mDevice;
    Config mConfig;
    std::vector<Heap> mHeaps;
    std::unordered_map<InfoKey, CachedInfo, InfoKeyHash> mInfos;
    rhi::MemoryPressure mPressure; // as of the last EndFrame()
    u64 mFrame = 1;
    Stats mStats;
    Stats mCounters; // this frame's counts, published to mStats by EndFrame()
};

} // namespace air::rdg
