#include "Library.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/Memory.h"

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/IssueReporting.h>
#include <Jolt/Core/Memory.h>
#include <Jolt/RegisterTypes.h>

#include <array>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace air::physics::detail
{
namespace
{

class SurfaceMaterial final : public JPH::PhysicsMaterial
{
public:
    explicit SurfaceMaterial(Surface surface) : mSurface(surface) {}

    const char* GetDebugName() const override { return "Surface"; }

    Surface mSurface;
};

void Trace(const char* format, ...)
{
    char text[1024];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(text, sizeof(text), format, arguments);
    va_end(arguments);
    AIR_LOG(Info, "Physics", "{}", text);
}

#ifdef JPH_ENABLE_ASSERTS
bool AssertFailed(const char* expression, const char* message, const char* file, JPH::uint line)
{
    AIR_LOG(Fatal, "Physics", "{}:{}: assert failed: {} {}", file, line, expression, message ? message : "");
    return true; // break into the debugger, which ends a process that has none
}
#endif

// The library's memory comes from the engine's allocator, so it shows in the engine's statistics. Aligned
// blocks all take one alignment, which their free then knows without being told.
constexpr size_t kAlignedBlocks = 64;

void* Allocate(size_t size)
{
    return memory::Allocate(size);
}
void* Reallocate(void* block, size_t oldSize, size_t newSize)
{
    void* fresh = memory::Allocate(newSize);
    if (block != nullptr)
    {
        std::memcpy(fresh, block, oldSize < newSize ? oldSize : newSize);
        memory::Free(block);
    }
    return fresh;
}
void Free(void* block)
{
    memory::Free(block);
}
void* AlignedAllocate(size_t size, [[maybe_unused]] size_t alignment)
{
    AIR_DCHECK(alignment <= kAlignedBlocks, "physics: alignment {} not provided for", alignment);
    return memory::Allocate(size, kAlignedBlocks);
}
void AlignedFree(void* block)
{
    memory::Free(block, kAlignedBlocks);
}

struct Library
{
    Library()
    {
        JPH::Allocate = &Allocate;
        JPH::Reallocate = &Reallocate;
        JPH::Free = &Free;
        JPH::AlignedAllocate = &AlignedAllocate;
        JPH::AlignedFree = &AlignedFree;
        JPH::Trace = &Trace;
#ifdef JPH_ENABLE_ASSERTS
        JPH::AssertFailed = &AssertFailed;
#endif
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
        for (u32 i = 0; i < u32(Surface::Count); ++i)
        {
            materials[i] = new SurfaceMaterial(Surface(i));
        }
    }

    std::array<JPH::RefConst<SurfaceMaterial>, size_t(Surface::Count)> materials;
};

Library& TheLibrary()
{
    // Never destroyed: shapes held by statics elsewhere may outlive any order of destruction.
    static Library* library = new Library();
    return *library;
}

} // namespace

void EnsureLibrary()
{
    TheLibrary();
}

const JPH::PhysicsMaterial* MaterialOf(Surface surface)
{
    AIR_CHECK(surface < Surface::Count, "physics: surface {} out of range", u32(surface));
    return TheLibrary().materials[size_t(surface)].GetPtr();
}

Surface SurfaceOf(const JPH::PhysicsMaterial* material)
{
    const Library& library = TheLibrary();
    for (const auto& ours : library.materials)
    {
        if (ours.GetPtr() == material)
        {
            return ours->mSurface;
        }
    }
    return Surface::Concrete;
}

ShapeRef ShapeAccess::Make(const JPH::Shape* shape)
{
    ShapeRef ref;
    if (shape != nullptr)
    {
        shape->AddRef();
        ref.mShape = shape;
    }
    return ref;
}

} // namespace air::physics::detail
