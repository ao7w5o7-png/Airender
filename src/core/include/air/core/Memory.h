#pragma once

// The engine's general-purpose allocator (docs/architecture.md §4.7).
//
// Every C++ allocation of an executable that takes the engine's operator new / delete (CMake:
// air_use_engine_allocator(target); aircli, aireditor and air_tests do) goes through Allocate() / Free():
//
//   * Backend: mimalloc when built with AIR_MIMALLOC (the default; off under the sanitizers). It keeps
//     memory in size classes on pages owned by the allocating thread: no lock and no shared cache line
//     on the common path, frees from other threads are handed back to the owner lock-free, and pages
//     that empty are given back to the OS after a short delay, so a long session does not fragment the
//     process heap. Otherwise the C runtime's allocator.
//   * Statistics: every thread counts its allocations, frees and bytes in a block of its own (plain
//     stores, no atomic read-modify-write); GetStats() sums the blocks of all threads. FrameRunner reports
//     a frame's allocations (FrameResult::cpuMemory), the editor plots them.
//
// Frame data that lives one frame belongs in a LinearAllocator (air/core/LinearAllocator.h) instead: it
// recycles whole pages and frees everything at once.

#include "air/core/Types.h"

#include <cstddef>
#include <string>
#include <vector>

namespace air::memory
{

// Allocations up to this alignment need no special handling by the backend.
inline constexpr size_t kDefaultAlignment = alignof(std::max_align_t);

// nullptr when out of memory. `alignment` is a power of two.
void* Allocate(size_t size, size_t alignment = kDefaultAlignment) noexcept;
// `alignment` as passed to Allocate(). Null is ignored.
void Free(void* pointer, size_t alignment = kDefaultAlignment) noexcept;
// The bytes the allocation really holds (at least what was asked for).
size_t UsableSize(const void* pointer, size_t alignment = kDefaultAlignment) noexcept;

struct Stats
{
    u64 allocations = 0; // since the process started
    u64 frees = 0;
    u64 allocatedBytes = 0; // usable bytes of those allocations
    u64 freedBytes = 0;
    u32 threads = 0; // threads that have allocated (their counters stay after they exit)

    i64 LiveBytes() const { return i64(allocatedBytes) - i64(freedBytes); }
    u64 LiveAllocations() const { return allocations - frees; }
};

// The whole process: the sum of every thread's counters (each read on its own, so a total taken while
// other threads allocate is a moment's approximation).
Stats GetStats() noexcept;
// The calling thread's counters: what it allocated and freed (a free counts on the thread that frees).
Stats GetThreadStats() noexcept;
// "mimalloc" or "system".
const char* GetBackendName() noexcept;
// Gives free memory the backend keeps back to the OS now (mimalloc: mi_collect), e.g. after a scene loaded.
void ReleaseCachedMemory() noexcept;

// Diagnostics: where allocations come from (aircli render --alloc-sites N). While tracking is on, every
// allocation records its call stack (a few frames) in a table of the allocating thread: a stack walk
// per allocation, slow, for finding what allocates in a frame. TakeCallSites() returns the `count`
// busiest call sites counted since tracking was switched on or since the last TakeCallSites(), with
// their functions and source lines (the allocator's and the standard library's own frames left out),
// and counts from zero again. Call it on one thread at a time.
struct CallSite
{
    u64 allocations = 0;
    u64 bytes = 0;
    std::vector<std::string> frames; // innermost first: "Function (file:line)"
};
void SetCallSiteTracking(bool enabled) noexcept;
std::vector<CallSite> TakeCallSites(size_t count);

} // namespace air::memory
