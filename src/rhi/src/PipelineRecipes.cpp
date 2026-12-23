#include "air/rhi/PipelineRecipes.h"

#include "air/core/Log.h"

#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string_view>
#include <type_traits>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace air::rhi
{
namespace
{
namespace fs = std::filesystem;

using Records = std::map<std::string, std::string>;
constexpr std::string_view kMagic = "AIRREC1";
constexpr size_t kMaxBytes = 8 * 1024 * 1024;
constexpr size_t kMaxRecipes = 16384;
constexpr size_t kMaxText = 1024;
enum class Kind : u8
{
    Compute,
    Graphics,
    RayTracing
};

std::mutex gCaptureMutex; // guards recorder registration, lifetime and pending recipes during pipeline creation
std::atomic<PipelineRecipes*> gCapture{nullptr}; // cheap inactive check, only dereferenced under gCaptureMutex

// A recipe key is the serialized pipeline state. Write fixed-width fields individually so no native
// structs, padding, bytecode or addresses can get into the file. Supported platforms are little endian.
static_assert(std::endian::native == std::endian::little);

struct Writer
{
    std::string bytes;

    template <typename T> bool Field(const T& value)
    {
        static_assert(std::is_arithmetic_v<T> || std::is_enum_v<T>);
        bytes.append(reinterpret_cast<const char*>(&value), sizeof(T));
        return true;
    }
    bool Field(bool value) { return Field(u8(value)); }
    bool Text(const std::string& text)
    {
        if (text.size() > kMaxText || text.find('\0') != std::string::npos)
        {
            return false;
        }
        Field(u16(text.size()));
        bytes.append(text);
        return true;
    }
    template <typename T, typename F> bool List(const std::vector<T>& values, size_t limit, F visit)
    {
        if (values.size() > limit)
        {
            return false;
        }
        Field(u16(values.size()));
        for (const auto& value : values)
        {
            if (!visit(value))
            {
                return false;
            }
        }
        return true;
    }
};

struct Reader
{
    std::string_view bytes;

    template <typename T> bool Field(T& value)
    {
        static_assert(std::is_arithmetic_v<T> || std::is_enum_v<T>);
        if (bytes.size() < sizeof(T))
        {
            return false;
        }
        const char* from = bytes.data(); // sizeof(T) of them, as checked
        std::memcpy(&value, from, sizeof(T));
        bytes.remove_prefix(sizeof(T));
        return true;
    }
    bool Field(bool& value)
    {
        u8 raw = 0;
        if (!Field(raw) || raw > 1)
        {
            return false;
        }
        value = raw != 0;
        return true;
    }
    bool Text(std::string& text)
    {
        u16 length = 0;
        if (!Field(length) || length > kMaxText || bytes.size() < length)
        {
            return false;
        }
        text.assign(bytes.substr(0, length));
        bytes.remove_prefix(length);
        return text.find('\0') == std::string::npos;
    }
    template <typename T, typename F> bool List(std::vector<T>& values, size_t limit, F visit)
    {
        u16 count = 0;
        if (!Field(count) || count > limit)
        {
            return false;
        }
        values.resize(count);
        for (auto& value : values)
        {
            if (!visit(value))
            {
                return false;
            }
        }
        return true;
    }
};

bool AssetKey(std::string_view key, std::string_view stage)
{
    // Only manifest names, never absolute paths, alternate streams or parent components.
    const size_t slash = key.find('/');
    if (!slash || slash == key.npos || key.find('/', slash + 1) != key.npos || key.front() == '.' ||
        key.find_first_of("\\:") != key.npos || key.find("..") != key.npos)
    {
        return false;
    }
    key.remove_prefix(slash + 1);
    if (key.ends_with(".dxil"))
    {
        key.remove_suffix(5);
    }
    else if (key.ends_with(".spv"))
    {
        key.remove_suffix(4);
    }
    else
    {
        return false;
    }
    return key.size() > stage.size() && key.ends_with(stage);
}

// The same fields and validation serve capture and replay. Missing optional stages have no data.
template <typename IO, typename Desc> bool Fields(IO& io, Desc& d)
{
    auto shader = [&](auto& s, std::string_view stage, bool optional = false)
    {
        return io.Text(s.assetKey) && io.Text(s.entryPoint) &&
               (s.assetKey.empty() ? optional && s.bytecode.empty() : AssetKey(s.assetKey, stage));
    };
    if (!io.Field(d.pushConstantBytes) || d.pushConstantBytes > 128)
    {
        return false;
    }
    using T = std::remove_const_t<Desc>;
    if constexpr (std::is_same_v<T, ComputePipelineDesc>)
    {
        return shader(d.shader, ".cs");
    }
    else if constexpr (std::is_same_v<T, GraphicsPipelineDesc>)
    {
        auto color = [&](auto& format) {
            return io.Field(format) && format > Format::Unknown && format <= Format::R16_UINT && !IsDepthFormat(format);
        };
        return shader(d.vertex, ".vs", true) && shader(d.amplification, ".as", true) && shader(d.mesh, ".ms", true) &&
               shader(d.pixel, ".ps", true) && d.vertex.assetKey.empty() != d.mesh.assetKey.empty() &&
               (d.amplification.assetKey.empty() || !d.mesh.assetKey.empty()) &&
               io.List(d.colorFormats, RenderingDesc::kMaxColors, color) && io.Field(d.depthFormat) &&
               (d.depthFormat == Format::Unknown || IsDepthFormat(d.depthFormat)) && io.Field(d.depthCompare) &&
               d.depthCompare <= CompareOp::Always && io.Field(d.depthWrite) && io.Field(d.cull) &&
               d.cull <= CullMode::Front && io.Field(d.frontCounterClockwise) && io.Field(d.depthClip) &&
               io.Field(d.depthBias) && io.Field(d.depthBiasSlope) && std::isfinite(d.depthBiasSlope) &&
               io.Field(d.depthBiasClamp) && std::isfinite(d.depthBiasClamp);
    }
    else
    {
        static_assert(std::is_same_v<T, RayTracingPipelineDesc>);
        auto miss = [&](auto& name) { return io.Text(name) && !name.empty(); };
        auto hit = [&](auto& group)
        { return io.Text(group.name) && !group.name.empty() && io.Text(group.closestHit) && io.Text(group.anyHit); };
        return shader(d.library, ".lib") && io.Text(d.rayGen) && !d.rayGen.empty() &&
               io.List(d.missShaders, 256, miss) && io.List(d.hitGroups, 256, hit) && io.Field(d.maxPayloadBytes) &&
               io.Field(d.maxAttributeBytes) && d.maxAttributeBytes <= 32 && io.Field(d.maxRecursionDepth) &&
               d.maxRecursionDepth <= 31;
    }
}

u64 Checksum(std::string_view bytes)
{
    u64 hash = 14695981039346656037ull;
    for (const unsigned char byte : bytes)
    {
        hash = (hash ^ byte) * 1099511628211ull;
    }
    return hash;
}

// An entry is the state key followed by a label. Retain the first label, independent of debug renames.
bool Decode(std::string_view bytes, Records& records, PipelineRecipeList* result)
{
    if (!bytes.starts_with(kMagic) || bytes.size() > kMaxBytes)
    {
        return false;
    }
    Reader in{bytes.substr(kMagic.size())};
    u64 checksum = 0;
    u32 count = 0;
    if (!in.Field(checksum) || checksum != Checksum(in.bytes) || !in.Field(count) || !count || count > kMaxRecipes)
    {
        return false;
    }
    for (u32 i = 0; i < count; ++i)
    {
        const auto start = in.bytes;
        Kind kind{};
        if (!in.Field(kind))
        {
            return false;
        }
        auto read = [&]<typename T>(std::vector<T> PipelineRecipeList::*member)
        {
            T desc;
            if (!Fields(in, desc))
            {
                return false;
            }
            const auto key = start.substr(0, start.size() - in.bytes.size());
            if (!in.Text(desc.debugName) || !records.emplace(key, desc.debugName).second)
            {
                return false;
            }
            if (result)
            {
                (result->*member).push_back(std::move(desc));
            }
            return true;
        };
        switch (kind)
        {
        case Kind::Compute:
            if (!read(&PipelineRecipeList::compute))
            {
                return false;
            }
            break;
        case Kind::Graphics:
            if (!read(&PipelineRecipeList::graphics))
            {
                return false;
            }
            break;
        case Kind::RayTracing:
            if (!read(&PipelineRecipeList::rayTracing))
            {
                return false;
            }
            break;
        default: return false;
        }
    }
    return in.bytes.empty();
}

// The writer locks a stable sidecar, not the file that gets atomically replaced. Process exit
// releases the lock, including after a crash. Readers can keep using the previous complete file.
class WriteLock
{
public:
    explicit WriteLock(const fs::path& path)
    {
#if defined(_WIN32)
        mHandle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                              OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        OVERLAPPED position{};
        if (mHandle != INVALID_HANDLE_VALUE && !LockFileEx(mHandle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &position))
        {
            CloseHandle(mHandle);
            mHandle = INVALID_HANDLE_VALUE;
        }
#else
        mFile = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (mFile >= 0 && flock(mFile, LOCK_EX) != 0)
        {
            close(mFile);
            mFile = -1;
        }
#endif
    }
    WriteLock(const WriteLock&) = delete;
    WriteLock& operator=(const WriteLock&) = delete;
    ~WriteLock()
    {
#if defined(_WIN32)
        if (IsValid())
        {
            OVERLAPPED position{};
            UnlockFileEx(mHandle, 0, 1, 0, &position);
            CloseHandle(mHandle);
        }
#else
        if (IsValid())
        {
            close(mFile);
        }
#endif
    }

#if defined(_WIN32)
    bool IsValid() const { return mHandle != INVALID_HANDLE_VALUE; }

private:
    HANDLE mHandle = INVALID_HANDLE_VALUE;
#else
    bool IsValid() const { return mFile >= 0; }

private:
    int mFile = -1;
#endif
};

bool ReadBytes(const fs::path& path, std::string& bytes)
{
#if defined(_WIN32)
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
    {
        return false;
    }
    LARGE_INTEGER length{};
    DWORD read = 0;
    bool ok = GetFileSizeEx(file, &length) && length.QuadPart > 0 && u64(length.QuadPart) <= kMaxBytes;
    if (ok)
    {
        bytes.resize(size_t(length.QuadPart));
        ok = ReadFile(file, bytes.data(), DWORD(bytes.size()), &read, nullptr) && read == bytes.size();
    }
    CloseHandle(file);
    return ok;
#else
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff length = file.tellg();
    if (length <= 0 || u64(length) > kMaxBytes)
    {
        return false;
    }
    bytes.resize(size_t(length));
    file.seekg(0);
    return bool(file.read(bytes.data(), length));
#endif
}

bool Merge(const fs::path& path, const Records& pending)
{
    std::error_code error;
    if (path.has_parent_path())
    {
        fs::create_directories(path.parent_path(), error);
        if (error)
        {
            return false;
        }
    }
    fs::path lockPath = path;
    lockPath += ".lock";
    const WriteLock lock(lockPath);
    if (!lock.IsValid())
    {
        return false;
    }
    Records merged;
    if (fs::exists(path, error))
    {
        std::string bytes;
        if (!ReadBytes(path, bytes) || !bytes.starts_with(kMagic))
        {
            return false; // never overwrite an unrelated file or a newer version
        }
        if (!Decode(bytes, merged, nullptr))
        {
            AIR_LOG(Warning, "PipelineRecipes", "rebuilding damaged recipe list");
            merged.clear();
        }
    }
    if (error)
    {
        return false;
    }
    const size_t previous = merged.size();
    merged.insert(pending.begin(), pending.end());
    if (merged.size() == previous)
    {
        return true;
    }
    if (merged.size() > kMaxRecipes)
    {
        return false;
    }

    Writer out;
    out.Field(u32(merged.size()));
    for (const auto& [key, name] : merged)
    {
        out.bytes.append(key);
        if (!out.Text(name) || out.bytes.size() > kMaxBytes - kMagic.size() - sizeof(u64))
        {
            return false;
        }
    }
    const auto checksum = Checksum(out.bytes);
    fs::path temp = path;
    temp += ".tmp";
    std::ofstream file(temp, std::ios::binary | std::ios::trunc);
    file.write(kMagic.data(), std::streamsize(kMagic.size()));
    file.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
    file.write(out.bytes.data(), std::streamsize(out.bytes.size()));
    file.close();
#if defined(_WIN32)
    const bool published =
        file && MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
#else
    if (file)
    {
        fs::rename(temp, path, error);
    }
    const bool published = file && !error;
#endif
    if (!published)
    {
        fs::remove(temp, error);
        return false;
    }
    AIR_LOG(Info, "PipelineRecipes", "added={} total={}", merged.size() - previous, merged.size());
    return true;
}
} // namespace

PipelineRecipes::PipelineRecipes(std::filesystem::path path) : mPath(std::move(path))
{
    std::lock_guard lock(gCaptureMutex);
    if (gCapture.load() || mPath.empty())
    {
        AIR_LOG(Warning, "PipelineRecipes", "skipping empty or nested capture");
        return;
    }
    gCapture.store(this);
}

PipelineRecipes::~PipelineRecipes()
{
    {
        std::lock_guard lock(gCaptureMutex);
        if (gCapture.load() == this)
        {
            gCapture.store(nullptr);
        }
    }
    Save();
}

template <typename T> void PipelineRecipes::Add(const T& desc)
{
    auto* recorder = gCapture.load();
    if (!recorder)
    {
        return;
    }
    std::lock_guard lock(gCaptureMutex);
    if (recorder != gCapture.load())
    {
        return;
    }
    const Kind kind = std::is_same_v<T, ComputePipelineDesc>    ? Kind::Compute
                      : std::is_same_v<T, GraphicsPipelineDesc> ? Kind::Graphics
                                                                : Kind::RayTracing;
    Writer state;
    state.Field(kind);
    if (Fields(state, desc) && desc.debugName.size() <= kMaxText && desc.debugName.find('\0') == std::string::npos &&
        recorder->mSeen.size() < kMaxRecipes && recorder->mSeen.insert(state.bytes).second)
    {
        recorder->mPending.try_emplace(std::move(state.bytes), desc.debugName);
    }
}

bool PipelineRecipes::SameLayout(const RayTracingPipelineDesc& a, const RayTracingPipelineDesc& b)
{
    Writer left, right;
    return Fields(left, a) && Fields(right, b) && left.bytes == right.bytes;
}

void PipelineRecipes::Record(const ComputePipelineDesc& desc)
{
    Add(desc);
}
void PipelineRecipes::Record(const GraphicsPipelineDesc& desc)
{
    Add(desc);
}
void PipelineRecipes::Record(const RayTracingPipelineDesc& desc)
{
    Add(desc);
}

bool PipelineRecipes::HasPending() const
{
    std::lock_guard lock(gCaptureMutex);
    return !mPending.empty();
}

bool PipelineRecipes::Save()
{
    Records pending;
    {
        std::lock_guard lock(gCaptureMutex);
        if (mPending.empty())
        {
            return true;
        }
        pending.swap(mPending);
    }
    if (Merge(mPath, pending))
    {
        return true;
    }
    {
        std::lock_guard lock(gCaptureMutex);
        mPending.merge(pending);
    }
    AIR_LOG(Warning, "PipelineRecipes", "could not publish recipe list");
    return false;
}

std::optional<PipelineRecipeList> PipelineRecipes::Load(const std::filesystem::path& path)
{
    std::string bytes;
    Records records;
    PipelineRecipeList list;
    if (!ReadBytes(path, bytes) || !Decode(bytes, records, &list))
    {
        return std::nullopt;
    }
    return list;
}

} // namespace air::rhi
