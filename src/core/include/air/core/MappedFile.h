#pragma once

// A whole file mapped read-only into the address space: large files (a scene's 10 GB of geometry, the
// clustered meshes' cache) are read where they lie, the OS pages them in on first touch and evicts them
// under memory pressure, without a copy in the process's own memory.
//
//   MappedFile file;
//   std::string error;
//   if (!file.Open("scene.bin", &error)) { ... }
//   std::span<const u8> bytes = file.Bytes();
//
// Reading the bytes is thread-safe. Moving or closing the file invalidates every span taken from it.

#include "air/core/Types.h"

#include <filesystem>
#include <span>
#include <string>

namespace air
{

class MappedFile
{
public:
    MappedFile() = default;
    ~MappedFile() { Close(); }
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    // Maps `path` (an empty file maps to an empty span). false with `error` when it cannot.
    bool Open(const std::filesystem::path& path, std::string* error = nullptr);
    void Close();

    bool IsOpen() const { return mOpen; }
    std::span<const u8> Bytes() const { return {mData, mSize}; }
    u64 Size() const { return mSize; }

    // Tells the OS that `range` (bytes of this file) will be read soon: it starts reading them in.
    void Prefetch(u64 offset, u64 size) const;

private:
    const u8* mData = nullptr;
    u64 mSize = 0;
    bool mOpen = false;
#ifdef _WIN32
    void* mFile = nullptr;    // HANDLE
    void* mMapping = nullptr; // HANDLE
#else
    int mFd = -1;
#endif
};

} // namespace air
