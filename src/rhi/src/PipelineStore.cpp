#include "PipelineStore.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <system_error>

namespace air::rhi
{
namespace
{
namespace fs = std::filesystem;

struct Header
{
    u64 magic;
    u64 size;
    u64 checksum;
};
static_assert(sizeof(Header) == 24);
constexpr u64 kMagic = 0x324F5350524941ULL; // "AIRPSO2"
constexpr u64 kMaxBlobBytes = 256ull << 20;
constexpr size_t kKeyDigits = 64;
// A use is written down once a day: often enough to order the files by, and nothing on disk changes from run to run.
constexpr auto kUseInterval = std::chrono::hours(24);

// Finds a torn or damaged file; what a blob belongs to is the key's and the driver's matter.
u64 Checksum(std::span<const u8> bytes)
{
    u64 hash = 0xCBF29CE484222325ull ^ bytes.size();
    size_t at = 0;
    for (; at + sizeof(u64) <= bytes.size(); at += sizeof(u64))
    {
        u64 word;
        std::memcpy(&word, bytes.data() + at, sizeof(word));
        hash = (hash ^ word) * 0x9E3779B97F4A7C15ull;
        hash ^= hash >> 32;
    }
    for (; at < bytes.size(); ++at)
    {
        hash = (hash ^ bytes[at]) * 0x100000001B3ull;
    }
    return hash ^ (hash >> 29);
}

std::string Hex(const PipelineStore::Key& key)
{
    std::string text;
    text.reserve(kKeyDigits);
    for (const u8 byte : key)
    {
        text += std::format("{:02x}", byte);
    }
    return text;
}

// A blob, or what an interrupted write left of one: <key>.pso, <key>.<number>.tmp.
bool IsBlobFile(const fs::path& path)
{
    const std::string name = path.filename().string();
    return (name.ends_with(".pso") || name.ends_with(".tmp")) && name.size() > kKeyDigits && name[kKeyDigits] == '.' &&
           name.find_first_not_of("0123456789abcdef") == kKeyDigits;
}

struct StoredFile
{
    fs::path path;
    u64 bytes = 0;
    fs::file_time_type used;
};

// Every identity's blobs, and the single library file that earlier versions wrote beside the folders.
std::vector<StoredFile> ListFiles(const fs::path& root)
{
    std::vector<StoredFile> files;
    std::error_code error;
    const auto add = [&](const fs::directory_entry& entry)
    {
        std::error_code problem;
        StoredFile file{entry.path(), entry.file_size(problem), entry.last_write_time(problem)};
        if (!problem) // else another process deleted it just now
        {
            files.push_back(std::move(file));
        }
    };
    for (fs::directory_iterator it(root, error), end; !error && it != end; it.increment(error))
    {
        std::error_code problem;
        if (!it->is_directory(problem))
        {
            if (it->path().extension() == ".airpso")
            {
                add(*it);
            }
            continue;
        }
        for (fs::directory_iterator blob(it->path(), problem); !problem && blob != end; blob.increment(problem))
        {
            if (IsBlobFile(blob->path()))
            {
                add(*blob);
            }
        }
    }
    return files;
}

PipelineStore::Usage Sum(const std::vector<StoredFile>& files)
{
    PipelineStore::Usage usage;
    usage.files = u32(files.size());
    for (const StoredFile& file : files)
    {
        usage.bytes += file.bytes;
    }
    return usage;
}

} // namespace

PipelineStore::PipelineStore(fs::path root, std::string_view identity)
    : mRoot(std::move(root)), mFolder(mRoot / fs::path(identity))
{
}

fs::path PipelineStore::PathOf(const Key& key) const
{
    return mFolder / (Hex(key) + ".pso");
}

std::vector<u8> PipelineStore::Load(const Key& key) const
{
    const fs::path path = PathOf(key);
    std::vector<u8> blob;
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file)
        {
            return {};
        }
        const std::streamoff length = file.tellg();
        Header header{};
        if (length <= std::streamoff(sizeof(header)) || u64(length) > kMaxBlobBytes + sizeof(header))
        {
            return {};
        }
        file.seekg(0);
        file.read(reinterpret_cast<char*>(&header), sizeof(header));
        blob.resize(size_t(length) - sizeof(header));
        file.read(reinterpret_cast<char*>(blob.data()), std::streamsize(blob.size()));
        if (!file || header.magic != kMagic || header.size != blob.size() || header.checksum != Checksum(blob))
        {
            return {};
        }
    }
    std::error_code error;
    const auto now = fs::file_time_type::clock::now();
    if (const auto used = fs::last_write_time(path, error); !error && now - used > kUseInterval)
    {
        fs::last_write_time(path, now, error); // fails harmlessly while another process has the file open
    }
    return blob;
}

bool PipelineStore::Save(const Key& key, std::span<const u8> blob) const
{
    if (blob.empty() || blob.size() > kMaxBlobBytes)
    {
        return false;
    }
    std::error_code error;
    fs::create_directories(mFolder, error);
    // Written beside its place and moved there. The name is this process's and this write's own.
    static const u32 process = std::random_device{}();
    static std::atomic<u32> writes{0};
    const fs::path path = PathOf(key);
    fs::path temporary = path;
    temporary.replace_extension(std::format(".{:08x}{:08x}.tmp", process, writes.fetch_add(1)));
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        const Header header{kMagic, blob.size(), Checksum(blob)};
        file.write(reinterpret_cast<const char*>(&header), sizeof(header));
        file.write(reinterpret_cast<const char*>(blob.data()), std::streamsize(blob.size()));
        file.close();
        if (!file)
        {
            fs::remove(temporary, error);
            return false;
        }
    }
    fs::rename(temporary, path, error);
    if (error)
    {
        // Another process reads the same pipeline's file: it has what this one compiled.
        std::error_code ignored;
        fs::remove(temporary, ignored);
        return false;
    }
    return true;
}

PipelineStore::Usage PipelineStore::GetUsage() const
{
    return Sum(ListFiles(mRoot));
}

PipelineStore::Usage PipelineStore::Trim(u64 limit, u64 target) const
{
    std::vector<StoredFile> files = ListFiles(mRoot);
    Usage usage = Sum(files);
    if (usage.bytes <= limit)
    {
        return usage;
    }
    // The newest that fit into the target stay, whatever becomes of the others: processes that trim at once choose the
    // same files to go.
    std::ranges::sort(files, std::ranges::greater{}, &StoredFile::used);
    u64 newest = 0;
    for (const StoredFile& file : files)
    {
        newest += file.bytes;
        if (newest <= target)
        {
            continue;
        }
        std::error_code error;
        fs::remove(file.path, error);
        if (!error) // (one that is being read, or deleted by another process, counts as staying)
        {
            usage.bytes -= file.bytes;
            --usage.files;
            if (file.path.parent_path() != mRoot)
            {
                fs::remove(file.path.parent_path(), error); // an identity's folder goes with its last blob
            }
        }
    }
    return usage;
}

} // namespace air::rhi
