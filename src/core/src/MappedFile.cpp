// Read-only file mappings (MappedFile.h): MapViewOfFile on Windows, mmap elsewhere.

#include "air/core/MappedFile.h"

#include <algorithm>
#include <format>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#endif

namespace air
{

MappedFile::MappedFile(MappedFile&& other) noexcept
{
    *this = std::move(other);
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept
{
    if (this != &other)
    {
        Close();
        mData = std::exchange(other.mData, nullptr);
        mSize = std::exchange(other.mSize, 0);
        mOpen = std::exchange(other.mOpen, false);
#ifdef _WIN32
        mFile = std::exchange(other.mFile, nullptr);
        mMapping = std::exchange(other.mMapping, nullptr);
#else
        mFd = std::exchange(other.mFd, -1);
#endif
    }
    return *this;
}

bool MappedFile::Open(const std::filesystem::path& path, std::string* error)
{
    Close();
    auto fail = [&](const std::string& problem)
    {
        if (error)
        {
            *error = std::format("{}: {}", path.string(), problem);
        }
        Close();
        return false;
    };
#ifdef _WIN32
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (file == INVALID_HANDLE_VALUE)
    {
        return fail(std::format("cannot open it (error {})", GetLastError()));
    }
    mFile = file;
    LARGE_INTEGER size = {};
    if (!GetFileSizeEx(file, &size))
    {
        return fail(std::format("cannot read its size (error {})", GetLastError()));
    }
    mSize = u64(size.QuadPart);
    mOpen = true;
    if (mSize == 0)
    {
        return true;
    }
    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping)
    {
        return fail(std::format("cannot map it (error {})", GetLastError()));
    }
    mMapping = mapping;
    mData = static_cast<const u8*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
    if (!mData)
    {
        return fail(std::format("cannot map a view of it (error {})", GetLastError()));
    }
#else
    mFd = ::open(path.c_str(), O_RDONLY);
    if (mFd < 0)
    {
        return fail(std::format("cannot open it ({})", std::generic_category().message(errno)));
    }
    struct stat st = {};
    if (fstat(mFd, &st) != 0)
    {
        return fail(std::format("cannot read its size ({})", std::generic_category().message(errno)));
    }
    mSize = u64(st.st_size);
    mOpen = true;
    if (mSize == 0)
    {
        return true;
    }
    void* data = mmap(nullptr, mSize, PROT_READ, MAP_PRIVATE, mFd, 0);
    if (data == MAP_FAILED)
    {
        return fail(std::format("cannot map it ({})", std::generic_category().message(errno)));
    }
    mData = static_cast<const u8*>(data);
#endif
    return true;
}

void MappedFile::Close()
{
#ifdef _WIN32
    if (mData)
    {
        UnmapViewOfFile(mData);
    }
    if (mMapping)
    {
        CloseHandle(mMapping);
    }
    if (mFile)
    {
        CloseHandle(mFile);
    }
    mMapping = nullptr;
    mFile = nullptr;
#else
    if (mData)
    {
        munmap(const_cast<u8*>(mData), mSize);
    }
    if (mFd >= 0)
    {
        ::close(mFd);
    }
    mFd = -1;
#endif
    mData = nullptr;
    mSize = 0;
    mOpen = false;
}

void MappedFile::Prefetch(u64 offset, u64 size) const
{
    if (!mData || offset >= mSize)
    {
        return;
    }
    size = std::min(size, mSize - offset);
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY range = {const_cast<u8*>(mData + offset), SIZE_T(size)};
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
#else
    const u64 page = u64(sysconf(_SC_PAGESIZE));
    const u64 begin = offset / page * page;
    madvise(const_cast<u8*>(mData + begin), size + (offset - begin), MADV_WILLNEED);
#endif
}

} // namespace air
