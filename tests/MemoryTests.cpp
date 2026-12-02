#include "TestFramework.h"

#include "air/core/LinearAllocator.h"
#include "air/core/Memory.h"

#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace air;

// The engine's operator new goes through memory::Allocate (air_use_engine_allocator): the calling
// thread's counters see every allocation and free.
TEST(Memory_CountsTheThreadsAllocations)
{
    const memory::Stats before = memory::GetThreadStats();
    auto* values = new std::vector<int>(1000);
    const memory::Stats during = memory::GetThreadStats();
    delete values;
    const memory::Stats after = memory::GetThreadStats();
    // The vector object and its elements (and, in a debug build, the iterator checks' proxy).
    const u64 made = during.allocations - before.allocations;
    EXPECT(made >= 2 && made <= 3);
    EXPECT(during.allocatedBytes >= before.allocatedBytes + 1000 * sizeof(int) + sizeof(std::vector<int>));
    EXPECT(after.frees == before.frees + made && after.LiveBytes() == before.LiveBytes());
    EXPECT(memory::GetStats().threads >= 1);
    const std::string backend = memory::GetBackendName();
    EXPECT(backend == "mimalloc" || backend == "system");
}

TEST(Memory_AlignedAllocationsKeepTheirAlignment)
{
    for (const size_t alignment : {size_t(8), size_t(16), size_t(64), size_t(256), size_t(4096)})
    {
        void* p = memory::Allocate(1000, alignment);
        EXPECT(p && reinterpret_cast<uintptr_t>(p) % alignment == 0 && memory::UsableSize(p, alignment) >= 1000);
        std::memset(p, 0xAB, 1000);
        memory::Free(p, alignment);
    }
    struct alignas(128) Wide
    {
        float values[32];
    };
    auto* wide = new Wide;
    EXPECT(reinterpret_cast<uintptr_t>(wide) % 128 == 0);
    delete wide;
}

// Other threads count in their own blocks, which the process totals add up.
TEST(Memory_CountsEveryThread)
{
    const memory::Stats before = memory::GetStats();
    std::thread worker(
        []
        {
            // Through a volatile pointer: an optimizer may drop a new-expression whose pointer goes nowhere.
            static int* volatile sink = nullptr;
            for (int i = 0; i < 100; ++i)
            {
                sink = new int(i);
                delete sink;
            }
        });
    worker.join();
    const memory::Stats after = memory::GetStats();
    EXPECT(after.allocations >= before.allocations + 100 && after.frees >= before.frees + 100);
    EXPECT(after.threads >= before.threads + 1);
}

TEST(LinearAllocator_BumpsAlignsAndHandsBlocksBack)
{
    PagePool pool;
    {
        LinearAllocator arena(pool);
        void* a = arena.Allocate(10, 1);
        void* b = arena.Allocate(16, 64);
        EXPECT(reinterpret_cast<uintptr_t>(b) % 64 == 0 && b > a);
        EXPECT(arena.GetPageCount() == 1);
        for (int i = 0; i < 100; ++i)
        {
            arena.Allocate(1024, 16); // 100 KiB: a second page
        }
        EXPECT(arena.GetPageCount() == 2);
        void* big = arena.Allocate(100000, 256); // larger than half a page: a pool block of its own
        EXPECT(big && reinterpret_cast<uintptr_t>(big) % 256 == 0 && arena.GetLargeCount() == 1);
        std::memset(big, 1, 100000);
        void* huge = arena.Allocate(20 << 20, 16); // beyond the pool's largest blocks: the general allocator
        EXPECT(huge && arena.GetLargeCount() == 2);
        const std::string_view copy = arena.CopyString("a name longer than a small string buffer");
        EXPECT(copy == "a name longer than a small string buffer");
        arena.Reset();
        EXPECT(arena.GetPageCount() == 0 && arena.GetLargeCount() == 0 && arena.GetUsedBytes() == 0);
    }
    const PagePool::Stats stats = pool.GetStats();
    EXPECT(stats.blocks == 3 && stats.freeBlocks == 3 && stats.created == 3); // two pages and the 128 KiB block
    pool.Trim();
    EXPECT(pool.GetStats().blocks == 0 && pool.GetStats().freeBytes == 0);
}

// New() runs destructors in Reset(), newest first; the destructor resets too.
TEST(LinearAllocator_DestroysWhatItMade)
{
    struct Tracked
    {
        std::vector<int>* order;
        int id;
        ~Tracked() { order->push_back(id); }
    };
    std::vector<int> order;
    {
        LinearAllocator arena;
        arena.New<Tracked>(&order, 1);
        arena.New<Tracked>(&order, 2);
        arena.New<std::string>("a string with memory of its own, freed by its destructor");
        arena.Reset();
        EXPECT((order == std::vector<int>{2, 1}));
        arena.New<Tracked>(&order, 3);
    }
    EXPECT((order == std::vector<int>{2, 1, 3}));
}

// A warm pool hands its blocks out again: a frame that builds containers in an arena, larger ones too,
// makes no general allocation.
TEST(LinearAllocator_SteadyFramesAllocateNothing)
{
    PagePool pool;
    auto frame = [&]
    {
        LinearAllocator arena(pool);
        ArenaVector<u64> values{ArenaAllocator<u64>(arena)};
        for (u64 i = 0; i < 20000; ++i)
        {
            values.push_back(i); // grows through pages and into blocks of its own (160 KiB at the end)
        }
        arena.New<std::pair<int, int>>(1, 2);
        EXPECT(values.back() == 19999);
    };
    frame(); // warms the pool
    const memory::Stats before = memory::GetThreadStats();
    frame();
    frame();
    const memory::Stats after = memory::GetThreadStats();
    EXPECT(after.allocations == before.allocations);
    EXPECT(pool.GetStats().created == pool.GetStats().blocks);
}

// Many threads take and return blocks at once (the stacks are lock-free).
TEST(PagePool_ThreadSafe)
{
    PagePool pool;
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t)
    {
        threads.emplace_back(
            [&pool, t]
            {
                for (int i = 0; i < 2000; ++i)
                {
                    size_t bytes = 0;
                    void* block = pool.Acquire(PagePool::kPageBytes << ((i + t) % 3), &bytes);
                    static_cast<u8*>(block)[bytes - 1] = u8(i); // the whole block is there
                    pool.Release(block);
                }
            });
    }
    for (std::thread& thread : threads)
    {
        thread.join();
    }
    const PagePool::Stats stats = pool.GetStats();
    EXPECT(stats.acquired == 16000 && stats.blocks == stats.freeBlocks && stats.blocks <= 24);
}
