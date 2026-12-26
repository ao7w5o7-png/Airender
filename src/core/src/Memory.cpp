#include "air/core/Memory.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <format>
#include <new>
#include <string_view>
#include <unordered_map>

#if AIR_MIMALLOC
#include <mimalloc.h>
#else
#include <malloc.h> // _msize / _aligned_msize, malloc_usable_size
#endif

#if defined(_WIN32)
#include <windows.h>
// After windows.h.
#include <dbghelp.h>
#else
#include <execinfo.h>
#endif

namespace air::memory
{

namespace
{

// ---------------------------------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------------------------------

void* BackendAllocate(size_t size, size_t alignment) noexcept
{
#if AIR_MIMALLOC
    return alignment <= kDefaultAlignment ? mi_malloc(size) : mi_malloc_aligned(size, alignment);
#elif defined(_WIN32)
    return alignment <= kDefaultAlignment ? std::malloc(size) : _aligned_malloc(size, alignment);
#else
    if (alignment <= kDefaultAlignment)
    {
        return std::malloc(size);
    }
    // aligned_alloc wants a multiple of the alignment.
    return std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
#endif
}

void BackendFree(void* pointer, size_t alignment) noexcept
{
#if AIR_MIMALLOC
    (void)alignment;
    mi_free(pointer);
#elif defined(_WIN32)
    if (alignment <= kDefaultAlignment)
    {
        std::free(pointer);
    }
    else
    {
        _aligned_free(pointer);
    }
#else
    (void)alignment;
    std::free(pointer);
#endif
}

size_t BackendUsableSize(const void* pointer, size_t alignment) noexcept
{
#if AIR_MIMALLOC
    (void)alignment;
    return mi_usable_size(pointer);
#elif defined(_WIN32)
    return alignment <= kDefaultAlignment ? _msize(const_cast<void*>(pointer))
                                          : _aligned_msize(const_cast<void*>(pointer), alignment, 0);
#else
    (void)alignment;
    return malloc_usable_size(const_cast<void*>(pointer));
#endif
}

// ---------------------------------------------------------------------------------------------------
// Per-thread counters
// ---------------------------------------------------------------------------------------------------

// One block per thread that allocates, on a cache line of its own (allocated at 64 bytes, padded to 64).
// Only its thread writes it (a load and a store, no read-modify-write); GetStats() reads every block.
// Blocks are never freed: a thread that exits leaves its totals behind.
constexpr size_t kCacheLine = 64;
struct ThreadCounters
{
    std::atomic<u64> allocations{0};
    std::atomic<u64> frees{0};
    std::atomic<u64> allocatedBytes{0};
    std::atomic<u64> freedBytes{0};
    ThreadCounters* next = nullptr;
    u8 padding[kCacheLine - 4 * sizeof(std::atomic<u64>) - sizeof(ThreadCounters*)] = {};
};
static_assert(sizeof(ThreadCounters) == kCacheLine);

std::atomic<ThreadCounters*> gThreads{nullptr};
thread_local ThreadCounters* tlCounters = nullptr;

ThreadCounters& Counters() noexcept
{
    ThreadCounters* counters = tlCounters;
    if (!counters) [[unlikely]]
    {
        // From the backend, not operator new: this runs inside it.
        void* block = BackendAllocate(sizeof(ThreadCounters), kCacheLine);
        if (!block)
        {
            std::abort();
        }
        counters = new (block) ThreadCounters;
        ThreadCounters* head = gThreads.load(std::memory_order_relaxed);
        do
        {
            counters->next = head;
        } while (!gThreads.compare_exchange_weak(head, counters, std::memory_order_release, std::memory_order_relaxed));
        tlCounters = counters;
    }
    return *counters;
}

void Add(std::atomic<u64>& counter, u64 value) noexcept
{
    counter.store(counter.load(std::memory_order_relaxed) + value, std::memory_order_relaxed);
}

Stats Read(const ThreadCounters& counters) noexcept
{
    Stats stats;
    stats.allocations = counters.allocations.load(std::memory_order_relaxed);
    stats.frees = counters.frees.load(std::memory_order_relaxed);
    stats.allocatedBytes = counters.allocatedBytes.load(std::memory_order_relaxed);
    stats.freedBytes = counters.freedBytes.load(std::memory_order_relaxed);
    stats.threads = 1;
    return stats;
}

// ---------------------------------------------------------------------------------------------------
// Call sites (diagnostics): per thread, an open-addressing table of call stacks. Only its thread
// inserts; TakeCallSites() reads all tables. Tables stay when their thread exits, like the counters.
// ---------------------------------------------------------------------------------------------------

constexpr u32 kSiteFrames = 24;     // deep enough to reach the caller through the standard library's frames
constexpr u32 kSiteCapacity = 2048; // per thread (a power of two)

struct Site
{
    std::atomic<u64> key{0}; // the stack's hash; 0: an empty slot (published after the frames)
    void* frames[kSiteFrames] = {};
    u32 depth = 0;
    std::atomic<u64> allocations{0};
    std::atomic<u64> bytes{0};
};

struct SiteTable
{
    Site sites[kSiteCapacity];
    SiteTable* next = nullptr;
};

std::atomic<bool> gTracking{false};
std::atomic<SiteTable*> gSiteTables{nullptr};
thread_local SiteTable* tlSites = nullptr;
thread_local bool tlInTracker = false; // the tracker's own allocations are not tracked

u32 CaptureFrames(void** frames) noexcept
{
#if defined(_WIN32)
    return RtlCaptureStackBackTrace(2, kSiteFrames, frames, nullptr); // without RecordSite and Allocate
#else
    void* raw[kSiteFrames + 2];
    const int count = backtrace(raw, int(kSiteFrames + 2));
    u32 depth = 0;
    for (int i = 2; i < count; ++i)
    {
        frames[depth++] = raw[i];
    }
    return depth;
#endif
}

void RecordSite(size_t bytes) noexcept
{
    if (tlInTracker)
    {
        return;
    }
    tlInTracker = true;
    SiteTable* table = tlSites;
    if (!table)
    {
        void* block = BackendAllocate(sizeof(SiteTable), alignof(SiteTable));
        if (!block)
        {
            tlInTracker = false;
            return;
        }
        table = new (block) SiteTable;
        SiteTable* head = gSiteTables.load(std::memory_order_relaxed);
        do
        {
            table->next = head;
        } while (!gSiteTables.compare_exchange_weak(head, table, std::memory_order_release, std::memory_order_relaxed));
        tlSites = table;
    }
    void* frames[kSiteFrames];
    const u32 depth = CaptureFrames(frames);
    u64 key = 1469598103934665603ull; // FNV-1a over the return addresses
    for (u32 i = 0; i < depth; ++i)
    {
        key = (key ^ u64(reinterpret_cast<uintptr_t>(frames[i]))) * 1099511628211ull;
    }
    key |= 1;
    for (u32 probe = 0; probe < kSiteCapacity; ++probe)
    {
        Site& site = table->sites[(key + probe) & (kSiteCapacity - 1)];
        const u64 current = site.key.load(std::memory_order_relaxed);
        if (current == 0)
        {
            std::copy(frames, frames + depth, site.frames);
            site.depth = depth;
            site.key.store(key, std::memory_order_release);
        }
        else if (current != key)
        {
            continue;
        }
        Add(site.allocations, 1);
        Add(site.bytes, bytes);
        break; // a full table drops the allocation from the statistics
    }
    tlInTracker = false;
}

// "Function (file:line)" of a return address.
std::string DescribeFrame(void* address)
{
#if defined(_WIN32)
    const HANDLE process = GetCurrentProcess();
    static const bool ready = []
    {
        SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
        return SymInitialize(GetCurrentProcess(), nullptr, TRUE) != FALSE;
    }();
    std::string out = std::format("{}", address);
    if (!ready)
    {
        return out;
    }
    alignas(SYMBOL_INFO) char buffer[sizeof(SYMBOL_INFO) + 512] = {};
    auto* symbol = reinterpret_cast<SYMBOL_INFO*>(buffer);
    symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
    symbol->MaxNameLen = 511;
    DWORD64 displacement = 0;
    if (SymFromAddr(process, DWORD64(address), &displacement, symbol))
    {
        out = symbol->Name;
    }
    IMAGEHLP_LINE64 line{};
    line.SizeOfStruct = sizeof(line);
    DWORD lineDisplacement = 0;
    if (SymGetLineFromAddr64(process, DWORD64(address), &lineDisplacement, &line) && line.FileName)
    {
        const std::string_view file(line.FileName);
        const size_t slash = file.find_last_of("\\/");
        out +=
            std::format(" ({}:{})", slash == std::string_view::npos ? file : file.substr(slash + 1), line.LineNumber);
    }
    return out;
#else
    char** symbols = backtrace_symbols(&address, 1);
    std::string out = symbols && symbols[0] ? symbols[0] : std::format("{}", address);
    std::free(reinterpret_cast<void*>(symbols));
    return out;
#endif
}

// The allocator's own frames and the standard library's are not where an allocation comes from.
bool IsAllocatorFrame(std::string_view name)
{
    for (const std::string_view prefix : {"air::memory::", "operator new", "std::", "`anonymous namespace'::Allocate"})
    {
        if (name.starts_with(prefix))
        {
            return true;
        }
    }
    return false;
}

} // namespace

void* Allocate(size_t size, size_t alignment) noexcept
{
    void* pointer = BackendAllocate(size == 0 ? 1 : size, alignment);
    if (pointer)
    {
        ThreadCounters& counters = Counters();
        const size_t usable = BackendUsableSize(pointer, alignment);
        Add(counters.allocations, 1);
        Add(counters.allocatedBytes, usable);
        if (gTracking.load(std::memory_order_relaxed)) [[unlikely]]
        {
            RecordSite(usable);
        }
    }
    return pointer;
}

void SetCallSiteTracking(bool enabled) noexcept
{
    gTracking.store(enabled, std::memory_order_relaxed);
}

std::vector<CallSite> TakeCallSites(size_t count)
{
    const bool wasInTracker = tlInTracker;
    tlInTracker = true; // what this function allocates is not counted
    struct Totals
    {
        u64 allocations = 0;
        u64 bytes = 0;
        const Site* site = nullptr;
    };
    std::unordered_map<u64, Totals> byStack; // the same stack on several threads counts once
    for (SiteTable* table = gSiteTables.load(std::memory_order_acquire); table; table = table->next)
    {
        for (Site& site : table->sites)
        {
            const u64 key = site.key.load(std::memory_order_acquire);
            if (key == 0)
            {
                continue;
            }
            const u64 allocations = site.allocations.exchange(0, std::memory_order_relaxed);
            const u64 bytes = site.bytes.exchange(0, std::memory_order_relaxed);
            if (allocations == 0)
            {
                continue;
            }
            Totals& totals = byStack[key];
            totals.allocations += allocations;
            totals.bytes += bytes;
            totals.site = &site;
        }
    }
    std::vector<Totals> sorted;
    sorted.reserve(byStack.size());
    for (const auto& [key, totals] : byStack)
    {
        sorted.push_back(totals);
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const Totals& a, const Totals& b) { return a.allocations > b.allocations; });
    sorted.resize(std::min(sorted.size(), count));
    std::vector<CallSite> sites;
    for (const Totals& totals : sorted)
    {
        CallSite site;
        site.allocations = totals.allocations;
        site.bytes = totals.bytes;
        for (u32 i = 0; i < totals.site->depth && site.frames.size() < 5; ++i)
        {
            std::string frame = DescribeFrame(totals.site->frames[i]);
            if (!IsAllocatorFrame(frame))
            {
                site.frames.push_back(std::move(frame));
            }
        }
        sites.push_back(std::move(site));
    }
    tlInTracker = wasInTracker;
    return sites;
}

void Free(void* pointer, size_t alignment) noexcept
{
    if (!pointer)
    {
        return;
    }
    ThreadCounters& counters = Counters();
    Add(counters.frees, 1);
    Add(counters.freedBytes, BackendUsableSize(pointer, alignment));
    BackendFree(pointer, alignment);
}

size_t UsableSize(const void* pointer, size_t alignment) noexcept
{
    return pointer ? BackendUsableSize(pointer, alignment) : 0;
}

Stats GetStats() noexcept
{
    Stats total;
    for (const ThreadCounters* counters = gThreads.load(std::memory_order_acquire); counters; counters = counters->next)
    {
        const Stats stats = Read(*counters);
        total.allocations += stats.allocations;
        total.frees += stats.frees;
        total.allocatedBytes += stats.allocatedBytes;
        total.freedBytes += stats.freedBytes;
        ++total.threads;
    }
    return total;
}

Stats GetThreadStats() noexcept
{
    return Read(Counters());
}

const char* GetBackendName() noexcept
{
#if AIR_MIMALLOC
    return "mimalloc";
#else
    return "system";
#endif
}

void ReleaseCachedMemory() noexcept
{
#if AIR_MIMALLOC
    mi_collect(true);
#endif
}

} // namespace air::memory
