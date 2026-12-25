#pragma once

// The driver's compiled pipelines on disk, one file each: a pipeline is kept the moment it is compiled (a crash loses
// none), processes share them without a lock, and the budget drops the ones used longest ago, never all of them.
// Portable: the blobs are bytes here (D3D12PipelineCache.cpp says whose).

#include "air/core/Types.h"

#include <array>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace air::rhi
{

// Every member function may be called from any thread.
class PipelineStore
{
public:
    using Key = std::array<u8, 32>;

    // Blobs live in <root>/<identity>/<key>.pso. `identity` names what they depend on besides their key: the adapter,
    // its driver, the runtime.
    PipelineStore(std::filesystem::path root, std::string_view identity);

    // The key's blob, empty where there is none or its file is damaged. Counts as a use of it.
    std::vector<u8> Load(const Key& key) const;
    // Publishes a blob to every process that shares the folder, whole or not at all.
    bool Save(const Key& key, std::span<const u8> blob) const;

    struct Usage
    {
        u32 files = 0;
        u64 bytes = 0;
    };
    // What the folder holds, of every identity.
    Usage GetUsage() const;
    // Where it holds more than `limit` bytes, deletes the blobs used longest ago until `target` are left. Touches
    // files of its own names only. Returns what is left.
    Usage Trim(u64 limit, u64 target) const;

    std::filesystem::path PathOf(const Key& key) const;

private:
    std::filesystem::path mRoot;
    std::filesystem::path mFolder;
};

} // namespace air::rhi
