#pragma once

// GPU memory management, backend independent.
//
//   TlsfAllocator       O(1) offset allocator (Two-Level Segregated Fit) over one address range.
//                       Knows nothing about GPUs; manages offsets only. Not thread-safe.
//   GpuMemoryAllocator  Pools of heaps ("blocks") per memory type, sub-allocated with TLSF. Large
//                       requests get a dedicated heap. Thread-safe (one mutex per pool).
//
// How it keeps memory dense (docs/architecture.md §4.2):
//   * Blocks grow with the pool: its first blocks are smaller than the preferred size (1/8, 1/4, 1/2),
//     so a pool holding a few MiB does not reserve a whole 256 MiB heap.
//   * An allocation goes into the fullest block it fits in: the dense blocks fill up, the sparse ones
//     drain and become empty.
//   * A pool keeps one empty block for a while, so that freeing and allocating again does not create
//     and destroy heaps; Tick() releases it after Config::emptyHeapFrames frames.
//
// How it follows the video memory budget (MemoryPressure, docs/architecture.md §4.5): the empty block
// stays resident while the budget is relaxed, is paged out above that and released sooner the closer
// the process gets to its budget, at once over it. While it waits, it is the first of the process's
// memory the OS pages out. A pool whose next, larger block would not fit in what is left of the budget
// stops growing its blocks (IGpuHeapProvider::GetBudgetRoom).
//
// The backend decides what a memory type key means (MemoryTypeKey below: the location and a heap
// category on D3D12, the memoryTypeIndex on Vulkan) and supplies IGpuHeapProvider, which creates the
// actual ID3D12Heap / VkDeviceMemory.

#include "air/core/Types.h"
#include "air/rhi/RHITypes.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace air::rhi
{

class TlsfAllocator
{
public:
    static constexpr u64 kMinBlockSize = 256; // allocation granularity (D3D12 CB alignment)

    struct Allocation
    {
        u64 offset = 0;
        u64 size = 0;
        u32 node = ~0u; // opaque id passed back to Free()
    };

    explicit TlsfAllocator(u64 capacity);

    std::optional<Allocation> Allocate(u64 size, u64 alignment);
    void Free(u32 node);

    u64 GetCapacity() const { return mCapacity; }
    u64 GetUsedBytes() const { return mUsed; }
    u64 GetFreeBytes() const { return mCapacity - mUsed; }
    // The largest free range: an allocation of up to this size (at kMinBlockSize alignment) fits.
    // With GetFreeBytes() it measures fragmentation: 1 - largest / free.
    u64 GetLargestFreeBlock() const;
    u32 GetAllocationCount() const { return mAllocationCount; }
    bool IsEmpty() const { return mAllocationCount == 0; }
    // Debug: verifies the physical block chain and free lists. Returns false on corruption.
    bool Validate() const;

private:
    static constexpr u32 kSecondLevelLog2 = 3;
    static constexpr u32 kSecondLevelCount = 1u << kSecondLevelLog2;
    static constexpr u32 kFirstLevelShift = 8; // log2(kMinBlockSize)
    static constexpr u32 kFirstLevelCount = 64 - kFirstLevelShift;
    static constexpr u32 kNull = ~0u;

    struct Node
    {
        u64 offset = 0;
        u64 size = 0;
        u32 prevPhys = kNull;
        u32 nextPhys = kNull;
        u32 prevFree = kNull;
        u32 nextFree = kNull;
        bool free = false;
        bool inUse = false; // slot holds a live block
    };

    static void MapInsert(u64 size, u32& fl, u32& sl);
    static void MapSearch(u64 size, u32& fl, u32& sl);
    u32 FindSuitable(u32 fl, u32 sl) const;
    void InsertFree(u32 node);
    void RemoveFree(u32 node);
    u32 NewNode();
    void ReleaseNode(u32 node);

    u64 mCapacity;
    u64 mUsed = 0;
    u32 mAllocationCount = 0;
    std::vector<Node> mNodes;
    std::vector<u32> mFreeNodeSlots;
    u64 mFirstLevelBitmap = 0;
    u32 mSecondLevelBitmap[kFirstLevelCount] = {};
    u32 mHeads[kFirstLevelCount][kSecondLevelCount];
};

// What a pool's heaps may hold. D3D12 needs resource heap tier 2 (D3D12Device), where one heap holds
// buffers and every kind of texture: placed resources share one pool per location (All). The tier-1
// categories remain for backends whose heaps are split by resource kind.
enum class HeapCategory : u32
{
    Buffer = 0,
    RenderTargetTexture = 1, // render targets and depth buffers
    Texture = 2,             // other textures
    All = 3,                 // buffers and textures: the placed resources of a tier-2 device
    Heap = 4,                // Device::CreateHeap() heaps (render graph transients), each its own block
};
inline constexpr u32 kHeapCategoryCount = 8; // the stride of the encoding below

// The memory type key the Null and D3D12 backends use: one pool per (location, category).
constexpr u32 MemoryTypeKey(MemoryLocation location, HeapCategory category)
{
    return u32(location) * kHeapCategoryCount + u32(category);
}
constexpr HeapCategory HeapCategoryOf(u32 memoryTypeKey)
{
    return HeapCategory(memoryTypeKey % kHeapCategoryCount);
}
const char* ToString(HeapCategory category);

// A heap created by the backend (ID3D12Heap, VkDeviceMemory, or CPU memory for the Null backend).
struct GpuHeap
{
    void* native = nullptr;
    u8* mapped = nullptr; // persistent CPU mapping for host visible memory
    u64 size = 0;
};

// How full the process's video memory budget is (usage over budget; 0 when the budget is not known),
// and what that means for memory kept for reuse: the empty block a pool keeps, the render graph's idle
// transient heaps (docs/architecture.md §4.5).
struct MemoryPressure
{
    // Below this, memory kept for reuse stays resident until its release: paging it out would only
    // cost a page-in when it is used again.
    static constexpr double kRelaxed = 0.7;

    double ratio = 0.0;

    static MemoryPressure Of(u64 usageBytes, u64 budgetBytes)
    {
        return {budgetBytes ? double(usageBytes) / double(budgetBytes) : 0.0};
    }
    bool IsRelaxed() const { return ratio < kRelaxed; }
    bool IsOverBudget() const { return ratio >= 1.0; }
    // A delay in frames (or an amount) meant for a relaxed budget, at this pressure: unchanged below
    // kRelaxed, falling linearly to 0 at the budget.
    u32 Scale(u32 relaxed) const
    {
        if (IsRelaxed())
        {
            return relaxed;
        }
        return IsOverBudget() ? 0u : u32(double(relaxed) * (1.0 - ratio) / (1.0 - kRelaxed));
    }
};

class IGpuHeapProvider
{
public:
    virtual ~IGpuHeapProvider() = default;
    virtual std::optional<GpuHeap> CreateHeap(u32 memoryTypeKey, MemoryLocation location, u64 size) = 0;
    virtual void DestroyHeap(u32 memoryTypeKey, const GpuHeap& heap) = 0;
    // Residency (ID3D12Device::Evict / EnqueueMakeResident). Evict() is called only once the GPU is
    // done with the heap; MakeResident() must order later GPU work after the page-in.
    virtual void Evict(u32 /*memoryTypeKey*/, const GpuHeap& /*heap*/) {}
    virtual void MakeResident(u32 /*memoryTypeKey*/, const GpuHeap& /*heap*/) {}
    // A heap kept for reuse (idle) goes before the others when the OS must page some of the process's
    // memory out (D3D12 residency priority).
    virtual void SetIdle(u32 /*memoryTypeKey*/, const GpuHeap& /*heap*/, bool /*idle*/) {}
    // The bytes the process may still add to `location` before it reaches its budget (0 over it, ~0
    // when no budget is known). Asked before a block is made; called with the pool's lock held.
    virtual u64 GetBudgetRoom(MemoryLocation /*location*/) { return ~0ull; }
};

struct GpuAllocation
{
    void* nativeHeap = nullptr;
    u8* mapped = nullptr; // already offset; nullptr for device-only memory
    u64 offset = 0;
    u64 size = 0;
    u32 memoryTypeKey = 0;
    MemoryLocation location = MemoryLocation::DeviceLocal;

    bool IsValid() const { return nativeHeap != nullptr; }

private:
    friend class GpuMemoryAllocator;
    u32 mHeapIndex = 0;
    u32 mTlsfNode = ~0u;
    bool mDedicated = false;
    bool mSmall = false; // in the memory type's pool of small allocations
};

class GpuMemoryAllocator
{
public:
    struct Config
    {
        // Video memory (DeviceLocal): the preferred block size (what a pool's blocks grow to), and the
        // request size from which a request gets a heap of its own (released whole when freed).
        u64 defaultHeapSize = 256ull << 20;
        u64 dedicatedThreshold = 64ull << 20;
        // The same for the host visible locations (Upload, Readback, DeviceLocalHost).
        u64 hostVisibleHeapSize = 64ull << 20;
        u64 hostVisibleDedicatedThreshold = 16ull << 20;
        // A pool's first blocks are up to 2^smallerBlockSteps times smaller than the preferred size: each
        // new block is the smallest of preferred / 2^steps ... preferred that is larger than every block
        // the pool has and at least twice the request (256 MiB: 32, 64, 128, 256, 256 MiB ...).
        u32 smallerBlockSteps = 3;
        // Requests below this size (small buffers, 4 KiB-aligned small textures) go to a pool of their own
        // per memory type, whose blocks grow to smallHeapSize: islands of small allocations then never
        // keep the large blocks from merging their free ranges (0: no small pools).
        u64 smallAllocationThreshold = 64ull << 10;
        u64 smallHeapSize = 8ull << 20;
        bool freeEmptyHeaps = true; // keep at most one empty block per pool (false: keep every block)
        // Tick()s the empty block is kept before it is released while the budget is relaxed; fewer
        // under pressure (MemoryPressure::Scale), none over the budget (0: kept).
        u32 emptyHeapFrames = 300;
    };

    struct Request
    {
        u32 memoryTypeKey = 0;
        MemoryLocation location = MemoryLocation::DeviceLocal;
        u64 size = 0;
        u64 alignment = 256;
        bool forceDedicated = false;
    };

    struct Stats
    {
        u64 reservedBytes = 0; // sum of heap sizes
        u64 usedBytes = 0;     // sum of live allocation sizes
        u32 heapCount = 0;
        u32 allocationCount = 0;
        u32 dedicatedCount = 0;
        u32 evictedHeapCount = 0; // heaps paged out of video memory (included in the counts above)
        u64 evictedBytes = 0;
        u64 largestFreeBytes = 0; // the largest free range of any block (fragmentation: see TlsfAllocator)
        // Since the allocator was created: heaps the provider made and released (how often memory
        // went to and came back from the OS).
        u32 heapsCreated = 0;
        u32 heapsReleased = 0;
    };

    GpuMemoryAllocator(IGpuHeapProvider& provider, Config config);
    explicit GpuMemoryAllocator(IGpuHeapProvider& provider) : GpuMemoryAllocator(provider, Config{}) {}
    ~GpuMemoryAllocator();

    std::optional<GpuAllocation> Allocate(const Request& request);
    void Free(const GpuAllocation& allocation);
    // Pages a dedicated allocation's heap out of video memory or back in, through the provider (only
    // once the GPU is done with it, for an eviction). The spare empty heap a DeviceLocal pool keeps
    // is paged out by the allocator itself (Tick), and back in when an allocation lands in it.
    void SetResident(const GpuAllocation& allocation, bool resident);
    // Once per frame (Device::EndFrame), with the video memory pressure after the frame: pages the
    // empty blocks out unless the budget is relaxed, and releases those kept long enough
    // (Config::emptyHeapFrames, scaled by the pressure).
    void Tick(MemoryPressure pressure = {});
    // Releases every empty block now (near the video memory budget). Returns the bytes released.
    u64 ReleaseEmptyBlocks();

    // Per heap block usage, for memory visualisation (fragmentation, dedicated heaps).
    struct HeapUsage
    {
        u64 id = 0; // the native heap's address: ResourceInfo::heapId of the resources in it
        u64 size = 0;
        u64 usedBytes = 0;
        u64 largestFreeBytes = 0;
        u32 allocationCount = 0;
        bool dedicated = false;
        bool resident = true;
    };
    struct PoolStats
    {
        u32 memoryTypeKey = 0;
        MemoryLocation location = MemoryLocation::DeviceLocal;
        bool smallAllocations = false; // the memory type's pool of small allocations (Config::smallAllocationThreshold)
        Stats stats;
        std::vector<HeapUsage> heaps;
    };

    Stats GetStats(MemoryLocation location) const;
    Stats GetTotalStats() const;
    // The bytes of the resident (not paged out) blocks of `location`. Lock-free.
    u64 GetResidentBytes(MemoryLocation location) const
    {
        return mResidentBytes[size_t(location)].load(std::memory_order_relaxed);
    }
    std::vector<PoolStats> GetPoolStats() const; // sorted by memory type key, the small pool after the other
    const Config& GetConfig() const { return mConfig; }

private:
    struct Block
    {
        GpuHeap heap;
        std::unique_ptr<TlsfAllocator> tlsf; // null for dedicated heaps
        bool alive = false;
        bool resident = true;
        bool idle = false;  // kept empty for reuse: its residency priority says so (IGpuHeapProvider::SetIdle)
        u64 emptySince = 0; // allocator frame the block became empty (only meaningful while empty)
    };
    struct Pool
    {
        mutable std::mutex mutex;
        MemoryLocation location = MemoryLocation::DeviceLocal;
        u32 memoryTypeKey = 0;
        bool small = false;
        std::vector<Block> blocks;
        std::vector<u32> freeBlockSlots;
        u64 usedBytes = 0;
        u32 allocationCount = 0;
        u32 dedicatedCount = 0;
        u32 heapsCreated = 0;
        u32 heapsReleased = 0;
    };

    // Pools by (memory type key, small).
    static u64 PoolKey(u32 memoryTypeKey, bool small) { return (u64(memoryTypeKey) << 1) | (small ? 1 : 0); }
    Pool& GetPool(u32 memoryTypeKey, bool small, MemoryLocation location);
    Pool* FindPool(u32 memoryTypeKey, bool small) const;
    u32 AddBlock(Pool& pool, Block block);
    void DestroyBlock(Pool& pool, u32 index);
    u64 NewBlockSize(const Pool& pool, const Request& request) const;
    bool IsDedicated(const Request& request) const;
    // Marks a block that holds allocations again as in use (its residency priority).
    void TakeBlock(Pool& pool, Block& block);
    // Pages a block out or back in through the provider, keeping mResidentBytes.
    void SetBlockResident(Pool& pool, Block& block, bool resident);

    IGpuHeapProvider& mProvider;
    Config mConfig;
    mutable std::mutex mPoolsMutex; // guards the map only; pools have their own locks
    std::unordered_map<u64, std::unique_ptr<Pool>> mPools;
    std::atomic<u64> mFrame{1}; // advanced by Tick()
    std::atomic<u64> mResidentBytes[size_t(MemoryLocation::Count)] = {};
};

} // namespace air::rhi
