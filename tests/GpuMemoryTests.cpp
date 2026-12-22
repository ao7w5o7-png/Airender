#include "TestFramework.h"

#include "air/rhi/GpuMemoryAllocator.h"
#include "air/rhi/RHIDevice.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <random>
#include <thread>

using namespace air;
using namespace air::rhi;

namespace
{

bool NoOverlap(std::vector<TlsfAllocator::Allocation> allocations)
{
    std::sort(allocations.begin(), allocations.end(), [](auto& a, auto& b) { return a.offset < b.offset; });
    for (size_t i = 1; i < allocations.size(); ++i)
    {
        if (allocations[i - 1].offset + allocations[i - 1].size > allocations[i].offset)
        {
            return false;
        }
    }
    return true;
}

class CountingProvider final : public IGpuHeapProvider
{
public:
    std::optional<GpuHeap> CreateHeap(u32, MemoryLocation location, u64 size) override
    {
        std::lock_guard lock(mutex);
        ++created;
        sizes.push_back(size);
        GpuHeap heap;
        heap.size = size;
        heap.mapped = location == MemoryLocation::DeviceLocal ? nullptr : new u8[size];
        heap.native = heap.mapped ? static_cast<void*>(heap.mapped) : new int(0);
        return heap;
    }
    void DestroyHeap(u32, const GpuHeap& heap) override
    {
        std::lock_guard lock(mutex);
        ++destroyed;
        if (heap.mapped)
        {
            delete[] heap.mapped;
        }
        else
        {
            delete static_cast<int*>(heap.native);
        }
    }
    void Evict(u32, const GpuHeap&) override
    {
        std::lock_guard lock(mutex);
        ++evicted;
    }
    void MakeResident(u32, const GpuHeap&) override
    {
        std::lock_guard lock(mutex);
        ++madeResident;
    }
    void SetIdle(u32, const GpuHeap&, bool idle) override
    {
        std::lock_guard lock(mutex);
        ++(idle ? idled : reused);
    }
    u64 GetBudgetRoom(MemoryLocation) override { return room; }
    u64 room = ~0ull; // what GetBudgetRoom() says
    std::mutex mutex;
    int created = 0;
    int destroyed = 0;
    int evicted = 0;
    int madeResident = 0;
    int idled = 0;          // SetIdle(true): a block kept empty for reuse
    int reused = 0;         // SetIdle(false): it holds allocations again
    std::vector<u64> sizes; // of every heap created, in order
};

constexpr u64 kKiB = 1024;
constexpr u64 kMiB = 1024 * 1024;

} // namespace

TEST(Tlsf_AlignedNonOverlappingAndCoalesces)
{
    TlsfAllocator tlsf(1 << 20);
    std::vector<TlsfAllocator::Allocation> allocations;
    const u64 alignments[] = {256, 4096, 65536};
    for (int i = 0; i < 12; ++i)
    {
        auto a = tlsf.Allocate(1000 + i * 3000, alignments[i % 3]);
        EXPECT(a.has_value());
        if (a)
        {
            EXPECT(a->offset % alignments[i % 3] == 0);
            allocations.push_back(*a);
        }
    }
    EXPECT(tlsf.Validate());
    EXPECT(NoOverlap(allocations));
    for (auto& a : allocations)
    {
        tlsf.Free(a.node);
    }
    EXPECT(tlsf.Validate());
    EXPECT(tlsf.IsEmpty());
    // Everything coalesced back: the whole range is allocatable again.
    auto all = tlsf.Allocate(1 << 20, 256);
    EXPECT(all.has_value() && all->offset == 0);
}

TEST(Tlsf_EmptyHeapBetweenSizeClasses)
{
    // A budget-limited heap can end between two 128 KiB size classes.
    constexpr u64 bytes = 17 * 64 * kKiB;
    TlsfAllocator tlsf(bytes);
    for (u64 alignment : {TlsfAllocator::kMinBlockSize, 64 * kKiB})
    {
        EXPECT(!tlsf.Allocate(bytes + 1, alignment));
        auto a = tlsf.Allocate(bytes, alignment);
        EXPECT(a && a->offset == 0 && a->size == bytes);
        if (a)
            tlsf.Free(a->node);
        EXPECT(tlsf.IsEmpty() && tlsf.Validate());
    }
}

TEST(Tlsf_FailsCleanlyWhenFull)
{
    TlsfAllocator tlsf(64 * 1024);
    auto a = tlsf.Allocate(60 * 1024, 256);
    EXPECT(a.has_value());
    EXPECT(!tlsf.Allocate(8 * 1024, 256).has_value());
    EXPECT(tlsf.Validate());
}

TEST(Tlsf_RandomStress)
{
    std::mt19937 rng(1234);
    TlsfAllocator tlsf(64ull << 20);
    std::vector<TlsfAllocator::Allocation> live;
    for (int step = 0; step < 20000; ++step)
    {
        if (live.empty() || rng() % 3 != 0)
        {
            const u64 size = 1 + rng() % (512 * 1024);
            const u64 align = 256ull << (rng() % 9);
            if (auto a = tlsf.Allocate(size, align))
            {
                EXPECT(a->offset % align == 0 && a->size >= size);
                live.push_back(*a);
            }
        }
        else
        {
            const size_t i = rng() % live.size();
            tlsf.Free(live[i].node);
            live[i] = live.back();
            live.pop_back();
        }
        if (step % 2000 == 0)
        {
            EXPECT(tlsf.Validate());
            EXPECT(NoOverlap(live));
        }
    }
    for (auto& a : live)
    {
        tlsf.Free(a.node);
    }
    EXPECT(tlsf.Validate() && tlsf.IsEmpty());
}

TEST(Tlsf_LargestFreeBlockMeasuresFragmentation)
{
    TlsfAllocator tlsf(1 * kMiB);
    EXPECT(tlsf.GetLargestFreeBlock() == 1 * kMiB && tlsf.GetFreeBytes() == 1 * kMiB);
    std::vector<TlsfAllocator::Allocation> blocks;
    for (int i = 0; i < 16; ++i)
    {
        blocks.push_back(*tlsf.Allocate(64 * kKiB, 256)); // fills it
    }
    EXPECT(tlsf.GetLargestFreeBlock() == 0 && tlsf.GetFreeBytes() == 0);
    for (int i = 0; i < 16; i += 2)
    {
        tlsf.Free(blocks[i].node); // every other one: 512 KiB free in 64 KiB pieces
    }
    EXPECT(tlsf.GetFreeBytes() == 512 * kKiB && tlsf.GetLargestFreeBlock() == 64 * kKiB);
    tlsf.Free(blocks[1].node); // joins blocks 0..2
    EXPECT(tlsf.GetLargestFreeBlock() == 192 * kKiB);
    EXPECT(tlsf.Validate());
}

// A pool starts with small blocks and grows them as it fills: 1/8, 1/4, 1/2 of the preferred size, then
// the preferred size; a request needs a block at least twice its size.
TEST(GpuAllocator_BlocksGrowWithThePool)
{
    CountingProvider provider;
    {
        GpuMemoryAllocator allocator(provider, {.defaultHeapSize = 1 * kMiB, .dedicatedThreshold = 512 * kKiB});
        std::vector<GpuAllocation> live;
        for (int i = 0; i < 15 * 2 + 4; ++i) // 64 KiB each: 2 + 4 + 8 + 16 fill four blocks, 4 go into a fifth
        {
            auto a = allocator.Allocate({.location = MemoryLocation::DeviceLocal, .size = 64 * kKiB});
            EXPECT(a.has_value());
            live.push_back(*a);
        }
        const std::vector<u64> expected = {128 * kKiB, 256 * kKiB, 512 * kKiB, 1 * kMiB, 1 * kMiB};
        EXPECT(provider.sizes == expected);
        // A large first request skips the small steps: a 200 KiB buffer needs at least 400 KiB.
        auto big =
            allocator.Allocate({.memoryTypeKey = 1, .location = MemoryLocation::DeviceLocal, .size = 200 * kKiB});
        EXPECT(big && provider.sizes.back() == 512 * kKiB);
        allocator.Free(*big);
        for (const GpuAllocation& a : live)
        {
            allocator.Free(a);
        }
    }
    EXPECT(provider.created == provider.destroyed);
}

// An allocation goes into the fullest block it fits in, so that sparse blocks drain.
TEST(GpuAllocator_FillsTheFullestBlockFirst)
{
    CountingProvider provider;
    GpuMemoryAllocator allocator(
        provider,
        {.defaultHeapSize = 1 * kMiB, .dedicatedThreshold = 1 * kMiB, .smallerBlockSteps = 0}); // every block 1 MiB
    const GpuMemoryAllocator::Request request{.location = MemoryLocation::DeviceLocal, .size = 256 * kKiB};
    auto a0 = allocator.Allocate(request);
    auto a1 = allocator.Allocate(request);
    auto a2 = allocator.Allocate(request);
    auto a3 = allocator.Allocate(request);
    auto b0 = allocator.Allocate(request); // the first block is full: a second one
    auto b1 = allocator.Allocate(request);
    EXPECT(a0 && a3 && b0 && b1 && provider.created == 2 && b0->nativeHeap != a0->nativeHeap);
    allocator.Free(*a1); // first block: 768 KiB used; second: 512 KiB used
    auto c = allocator.Allocate(request);
    EXPECT(c && c->nativeHeap == a0->nativeHeap); // the fuller one, although the other has more room
    allocator.Free(*a0);
    allocator.Free(*a2);
    allocator.Free(*a3);
    allocator.Free(*c); // the first block is empty and kept as the spare: idle, still resident
    EXPECT(provider.idled == 1 && provider.evicted == 0 && provider.destroyed == 0);
    auto d = allocator.Allocate(request);
    EXPECT(d && d->nativeHeap == b0->nativeHeap && provider.reused == 0); // the fuller block, not the spare
    allocator.Free(*b0);
    allocator.Free(*b1);
    allocator.Free(*d); // a second empty block goes at once
    EXPECT(provider.destroyed == 1);
}

// The empty block a pool keeps is released after Config::emptyHeapFrames frames (Tick()), unless an
// allocation took it meanwhile.
TEST(GpuAllocator_TickReleasesTheSpareBlock)
{
    CountingProvider provider;
    GpuMemoryAllocator allocator(provider, {.defaultHeapSize = 1 * kMiB, .emptyHeapFrames = 3});
    auto a = allocator.Allocate({.location = MemoryLocation::DeviceLocal, .size = 1000});
    auto up = allocator.Allocate({.memoryTypeKey = 4, .location = MemoryLocation::Upload, .size = 1000});
    allocator.Free(*a);
    allocator.Free(*up);
    allocator.Tick();
    allocator.Tick();
    EXPECT(provider.destroyed == 0 && allocator.GetTotalStats().heapCount == 2);
    auto again = allocator.Allocate({.location = MemoryLocation::DeviceLocal, .size = 1000}); // takes it back
    allocator.Tick();
    EXPECT(provider.destroyed == 1 && provider.created == 2); // the upload block went, the other is in use
    allocator.Free(*again);
    for (int i = 0; i < 3; ++i)
    {
        allocator.Tick();
    }
    const GpuMemoryAllocator::Stats total = allocator.GetTotalStats();
    EXPECT(provider.destroyed == 2 && total.heapCount == 0 && total.heapsCreated == 2 && total.heapsReleased == 2);
}

// The spare block follows the video memory budget: kept resident while it is relaxed, paged out and
// released sooner under pressure (80%: 10 Ticks -> 6), released at the next Tick() over the budget. A pool
// whose next, larger block would not fit in what is left of the budget stops growing its blocks.
TEST(GpuAllocator_EmptyBlocksFollowTheBudget)
{
    CountingProvider provider;
    GpuMemoryAllocator allocator(provider, {.defaultHeapSize = 1 * kMiB, .emptyHeapFrames = 10});
    const GpuMemoryAllocator::Request request{.location = MemoryLocation::DeviceLocal, .size = 64 * kKiB};
    auto a = allocator.Allocate(request);
    EXPECT(a && provider.sizes.back() == 128 * kKiB); // the first step: twice the request
    allocator.Free(*a);
    for (int i = 0; i < 3; ++i)
    {
        allocator.Tick(); // relaxed
    }
    EXPECT(provider.evicted == 0 && provider.destroyed == 0);
    const MemoryPressure pressure{.ratio = 0.8};
    EXPECT(pressure.Scale(10) == 6 && !pressure.IsRelaxed() && !pressure.IsOverBudget());
    allocator.Tick(pressure); // empty for 4 Ticks: paged out
    EXPECT(provider.evicted == 1 && provider.destroyed == 0);
    allocator.Tick(pressure);
    EXPECT(provider.destroyed == 0);
    allocator.Tick(pressure); // 6 Ticks
    EXPECT(provider.destroyed == 1 && allocator.GetTotalStats().heapCount == 0);

    // Three blocks: 128 KiB, then 256 KiB, then (with room) 512 KiB; without room for that, 256 KiB again.
    std::vector<GpuAllocation> live;
    for (int i = 0; i < 2 + 4; ++i)
    {
        live.push_back(*allocator.Allocate(request));
    }
    EXPECT(provider.sizes.size() == 3 && provider.sizes[1] == 128 * kKiB && provider.sizes[2] == 256 * kKiB);
    provider.room = 300 * kKiB;
    live.push_back(*allocator.Allocate(request));
    EXPECT(provider.sizes.size() == 4 && provider.sizes.back() == 256 * kKiB);
    provider.room = ~0ull;
    for (const GpuAllocation& allocation : live)
    {
        allocator.Free(allocation);
    }
    const MemoryPressure over{.ratio = 1.5};
    EXPECT(over.IsOverBudget() && over.Scale(10) == 0);
    allocator.Tick(over); // the empty block left goes at once
    EXPECT(provider.destroyed == provider.created && allocator.GetResidentBytes(MemoryLocation::DeviceLocal) == 0);
}

// The budget beside the other processes (D3D12, docs/architecture.md §4.5): the OS's, capped by the adapter's video
// memory less what the others hold resident in it; the process's own memory counts against the budget, not as theirs.
TEST(GpuMemory_BudgetBesideOtherProcesses)
{
    constexpr u64 kGiB = 1ull << 30;
    const MemoryBudget os{.budgetBytes = 11 * kGiB, .usageBytes = 2 * kGiB};
    const MemoryBudget alone = os.BesideOtherProcesses(12 * kGiB, 2 * kGiB + kGiB / 2); // others: 0.5 GiB
    EXPECT(alone.budgetBytes == 11 * kGiB && alone.usageBytes == 2 * kGiB);             // the OS's
    const MemoryBudget shared = os.BesideOtherProcesses(12 * kGiB, 6 * kGiB);           // others: 4 GiB
    EXPECT(shared.budgetBytes == 8 * kGiB && shared.usageBytes == 2 * kGiB);
    EXPECT(shared.Pressure().ratio == 0.25);
    EXPECT(os.BesideOtherProcesses(12 * kGiB, 15 * kGiB).budgetBytes == 0); // the others fill it
    EXPECT(os.BesideOtherProcesses(0, 6 * kGiB).budgetBytes == 11 * kGiB);  // not known: the OS's
    EXPECT(os.BesideOtherProcesses(12 * kGiB, 0).budgetBytes == 11 * kGiB);
    EXPECT(MemoryBudget{}.BesideOtherProcesses(12 * kGiB, 6 * kGiB).budgetBytes == 0); // no budget stays none
}

TEST(GpuAllocator_PoolsDedicatedAndMapping)
{
    CountingProvider provider;
    {
        GpuMemoryAllocator allocator(
            provider, {.defaultHeapSize = 1 << 20, .dedicatedThreshold = 512 << 10, .hostVisibleHeapSize = 1 << 20});
        auto a = allocator.Allocate({.memoryTypeKey = 0, .location = MemoryLocation::DeviceLocal, .size = 1000});
        auto b = allocator.Allocate({.memoryTypeKey = 0, .location = MemoryLocation::DeviceLocal, .size = 1000});
        EXPECT(a && b && a->nativeHeap == b->nativeHeap); // same block
        EXPECT(provider.created == 1);

        auto big = allocator.Allocate({.memoryTypeKey = 0, .location = MemoryLocation::DeviceLocal, .size = 600 << 10});
        EXPECT(big && big->nativeHeap != a->nativeHeap && big->offset == 0); // dedicated
        EXPECT(allocator.GetStats(MemoryLocation::DeviceLocal).dedicatedCount == 1);

        auto up =
            allocator.Allocate({.memoryTypeKey = 4, .location = MemoryLocation::Upload, .size = 300, .alignment = 256});
        auto up2 =
            allocator.Allocate({.memoryTypeKey = 4, .location = MemoryLocation::Upload, .size = 300, .alignment = 256});
        EXPECT(up && up2 && up->mapped && up2->mapped);
        EXPECT(up2->mapped - up->mapped == std::ptrdiff_t(up2->offset) - std::ptrdiff_t(up->offset));

        allocator.Free(*big);
        EXPECT(provider.destroyed == 1);
        allocator.Free(*a);
        allocator.Free(*b);
        allocator.Free(*up);
        allocator.Free(*up2);
        const auto total = allocator.GetTotalStats();
        EXPECT(total.allocationCount == 0 && total.usedBytes == 0);
    }
    EXPECT(provider.created == provider.destroyed);
}

// The spare empty heap a video memory pool keeps is paged out once the budget is not relaxed, and back
// in when an allocation lands in it; resident heaps are filled first. Host visible pools keep theirs
// mapped and resident.
TEST(GpuAllocator_SpareHeapIsEvictedUntilReused)
{
    CountingProvider provider;
    {
        GpuMemoryAllocator allocator(
            provider, {.defaultHeapSize = 1 << 20, .dedicatedThreshold = 512 << 10, .hostVisibleHeapSize = 1 << 20});
        const GpuMemoryAllocator::Request request{
            .memoryTypeKey = 0, .location = MemoryLocation::DeviceLocal, .size = 400 << 10};
        auto a = allocator.Allocate(request);
        auto b = allocator.Allocate(request);
        auto c = allocator.Allocate(request); // the first heap holds two: a second heap
        EXPECT(a && b && c && provider.created == 2 && c->nativeHeap != a->nativeHeap);
        allocator.Free(*c);
        allocator.Tick(); // a relaxed budget: it stays resident
        EXPECT(provider.evicted == 0 && provider.idled == 1);
        allocator.Tick({.ratio = 0.8}); // 80% of the budget: paged out
        EXPECT(provider.evicted == 1);
        auto stats = allocator.GetStats(MemoryLocation::DeviceLocal);
        EXPECT(stats.heapCount == 2 && stats.evictedHeapCount == 1 && stats.evictedBytes == (1u << 20));
        EXPECT(!allocator.GetPoolStats()[0].heaps[1].resident);

        allocator.Free(*b); // room in the resident heap: the evicted one stays out
        auto d = allocator.Allocate(request);
        EXPECT(d && d->nativeHeap == a->nativeHeap && provider.madeResident == 0);
        auto e = allocator.Allocate(request); // the resident heap is full again: page the spare in
        EXPECT(e && e->nativeHeap == c->nativeHeap && provider.madeResident == 1 && provider.created == 2);
        EXPECT(provider.reused == 1); // in use again
        EXPECT(allocator.GetStats(MemoryLocation::DeviceLocal).evictedHeapCount == 0);

        // A dedicated allocation pages alone.
        auto big = allocator.Allocate({.memoryTypeKey = 0, .location = MemoryLocation::DeviceLocal, .size = 600 << 10});
        allocator.SetResident(*big, false);
        allocator.SetResident(*big, false); // already out: no second call
        EXPECT(provider.evicted == 2 && allocator.GetStats(MemoryLocation::DeviceLocal).evictedHeapCount == 1);
        allocator.SetResident(*big, true);
        EXPECT(provider.madeResident == 2);
        allocator.Free(*big);

        auto up = allocator.Allocate({.memoryTypeKey = 4, .location = MemoryLocation::Upload, .size = 300});
        allocator.Free(*up);
        EXPECT(provider.evicted == 2 && allocator.GetStats(MemoryLocation::Upload).evictedHeapCount == 0);
        allocator.Free(*a);
        allocator.Free(*d);
        allocator.Free(*e);
    }
    EXPECT(provider.created == provider.destroyed);
}

TEST(GpuAllocator_ThreadSafeConcurrentUse)
{
    CountingProvider provider;
    GpuMemoryAllocator allocator(
        provider, {.defaultHeapSize = 4 << 20, .dedicatedThreshold = 1 << 20, .hostVisibleHeapSize = 1 << 20});
    std::vector<std::thread> threads;
    std::atomic<int> failures{0};
    for (int t = 0; t < 8; ++t)
    {
        threads.emplace_back(
            [&, t]
            {
                std::mt19937 rng(t);
                std::vector<GpuAllocation> live;
                for (int i = 0; i < 2000; ++i)
                {
                    if (live.size() < 32 && rng() % 2)
                    {
                        const u32 key = rng() % 3;
                        auto a = allocator.Allocate({.memoryTypeKey = key,
                                                     .location = MemoryLocation::DeviceLocal,
                                                     .size = 256 + rng() % (256 << 10)});
                        if (a)
                        {
                            live.push_back(*a);
                        }
                        else
                        {
                            ++failures;
                        }
                    }
                    else if (!live.empty())
                    {
                        allocator.Free(live.back());
                        live.pop_back();
                    }
                }
                for (auto& a : live)
                {
                    allocator.Free(a);
                }
            });
    }
    for (auto& t : threads)
    {
        t.join();
    }
    EXPECT(failures.load() == 0);
    EXPECT(allocator.GetTotalStats().allocationCount == 0);
}
