// The global operator new / delete of an executable, routed to the engine's allocator (air/core/Memory.h).
// Not part of air_core: CMake's air_use_engine_allocator(target) adds this file to the executables, so
// that the replacement is linked for certain (a definition in a static library is only taken when the
// linker happens to look there first).

#include "air/core/Memory.h"

#include <new>

namespace
{

void* AllocateOrThrow(std::size_t size, std::size_t alignment)
{
    for (;;)
    {
        if (void* pointer = air::memory::Allocate(size, alignment))
        {
            return pointer;
        }
        // The standard's contract: call the new-handler until it gives up, then throw.
        std::new_handler handler = std::get_new_handler();
        if (!handler)
        {
            throw std::bad_alloc();
        }
        handler();
    }
}

void* AllocateNoThrow(std::size_t size, std::size_t alignment) noexcept
{
    try
    {
        return AllocateOrThrow(size, alignment);
    }
    catch (...)
    {
        return nullptr;
    }
}

constexpr std::size_t kDefault = air::memory::kDefaultAlignment;

} // namespace

// clang-format off
void* operator new(std::size_t size) { return AllocateOrThrow(size, kDefault); }
void* operator new[](std::size_t size) { return AllocateOrThrow(size, kDefault); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return AllocateNoThrow(size, kDefault); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return AllocateNoThrow(size, kDefault); }
void* operator new(std::size_t size, std::align_val_t alignment) { return AllocateOrThrow(size, std::size_t(alignment)); }
void* operator new[](std::size_t size, std::align_val_t alignment) { return AllocateOrThrow(size, std::size_t(alignment)); }
void* operator new(std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept { return AllocateNoThrow(size, std::size_t(alignment)); }
void* operator new[](std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept { return AllocateNoThrow(size, std::size_t(alignment)); }

void operator delete(void* pointer) noexcept { air::memory::Free(pointer, kDefault); }
void operator delete[](void* pointer) noexcept { air::memory::Free(pointer, kDefault); }
void operator delete(void* pointer, std::size_t) noexcept { air::memory::Free(pointer, kDefault); }
void operator delete[](void* pointer, std::size_t) noexcept { air::memory::Free(pointer, kDefault); }
void operator delete(void* pointer, const std::nothrow_t&) noexcept { air::memory::Free(pointer, kDefault); }
void operator delete[](void* pointer, const std::nothrow_t&) noexcept { air::memory::Free(pointer, kDefault); }
void operator delete(void* pointer, std::align_val_t alignment) noexcept { air::memory::Free(pointer, std::size_t(alignment)); }
void operator delete[](void* pointer, std::align_val_t alignment) noexcept { air::memory::Free(pointer, std::size_t(alignment)); }
void operator delete(void* pointer, std::size_t, std::align_val_t alignment) noexcept { air::memory::Free(pointer, std::size_t(alignment)); }
void operator delete[](void* pointer, std::size_t, std::align_val_t alignment) noexcept { air::memory::Free(pointer, std::size_t(alignment)); }
void operator delete(void* pointer, std::align_val_t alignment, const std::nothrow_t&) noexcept { air::memory::Free(pointer, std::size_t(alignment)); }
void operator delete[](void* pointer, std::align_val_t alignment, const std::nothrow_t&) noexcept { air::memory::Free(pointer, std::size_t(alignment)); }
// clang-format on
