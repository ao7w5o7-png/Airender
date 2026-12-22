#include "D3D12PipelineCache.h"

#include "air/core/Log.h"
#include "air/rhi/D3D12Interop.h"

#include <bcrypt.h>

#include <cstring>
#include <fstream>
#include <limits>
#include <type_traits>

namespace air::rhi::d3d12
{
namespace
{

using Digest = std::array<u8, 32>;
constexpr u64 kFileVersion = 0x314F5350524941ULL; // AIRPSO1, bump for changes to fixed pipeline state
constexpr size_t kMaxBytes = 128 * 1024 * 1024;
constexpr size_t kMaxKeys = 1024;

class Hash
{
public:
    Hash() { mGood = BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &mHandle, nullptr, 0, nullptr, 0, 0) >= 0; }
    Hash(const Hash&) = delete;
    Hash& operator=(const Hash&) = delete;
    ~Hash()
    {
        if (mHandle)
        {
            BCryptDestroyHash(mHandle);
        }
    }

    // Scalar fields only. Pointers and structure padding are neither stable nor part of pipeline identity.
    template <typename T> void Add(T value)
    {
        static_assert(std::is_arithmetic_v<T> || std::is_enum_v<T>);
        Bytes(&value, sizeof(value));
    }
    void Blob(const void* bytes, size_t length)
    {
        Add(u64(length));
        if (length)
        {
            Bytes(bytes, length);
        }
    }
    void Add(const ShaderBlob& shader) { Blob(shader.bytecode.data(), shader.bytecode.size()); }
    void Add(const std::string& name) { Blob(name.data(), name.size()); }
    Digest Finish()
    {
        Digest digest{};
        if (!mGood || BCryptFinishHash(mHandle, digest.data(), ULONG(digest.size()), 0) < 0)
        {
            return {}; // no cache on hash failure
        }
        return digest;
    }

private:
    void Bytes(const void* data, size_t length)
    {
        auto* bytes = static_cast<PUCHAR>(const_cast<void*>(data));
        mGood = mGood && length <= std::numeric_limits<ULONG>::max() &&
                BCryptHashData(mHandle, bytes, ULONG(length), 0) >= 0;
    }
    BCRYPT_HASH_HANDLE mHandle = nullptr;
    bool mGood = false;
};

std::wstring LibraryName(const Digest& key)
{
    constexpr wchar_t kHex[] = L"0123456789abcdef";
    std::wstring name;
    name.reserve(2 * key.size());
    for (const u8 byte : key)
    {
        name.push_back(kHex[byte >> 4]);
        name.push_back(kHex[byte & 15]);
    }
    return name;
}

struct Header
{
    u64 version;
    u64 count;
    Digest identity;
    Digest checksum;
};
static_assert(sizeof(Header) == 80);

Digest Checksum(u64 count, const std::vector<u8>& bytes)
{
    Hash hash;
    hash.Add(count);
    hash.Blob(bytes.data() + sizeof(Header), bytes.size() - sizeof(Header));
    return hash.Finish();
}

std::wstring Environment(LPCWSTR name)
{
    const DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
    std::wstring value(size, L'\0');
    if (size)
    {
        const DWORD written = GetEnvironmentVariableW(name, value.data(), size);
        value.resize(written < size ? written : 0);
    }
    return value;
}

void NameObject(ID3D12Object& object, std::string_view name)
{
    object.SetName(std::wstring(name.begin(), name.end()).c_str());
}

} // namespace

D3D12PipelineCache::D3D12PipelineCache(ID3D12Device5& device, IDXGIAdapter1& adapter, ID3DBlob& root)
    : mDevice(device), mEnabled(Environment(L"AIR_PSO_CACHE") != L"0")
{
    if (!mEnabled)
    {
        return;
    }
    D3D12_FEATURE_DATA_SHADER_CACHE support{};
    DXGI_ADAPTER_DESC1 hardware{};
    LARGE_INTEGER driver{};
    if (FAILED(device.CheckFeatureSupport(D3D12_FEATURE_SHADER_CACHE, &support, sizeof(support))) ||
        !(support.SupportFlags & D3D12_SHADER_CACHE_SUPPORT_LIBRARY) || FAILED(adapter.GetDesc1(&hardware)) ||
        FAILED(adapter.CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver)))
    {
        AIR_LOG(Info, "PSOCache", "driver library unavailable, using device memory");
        return;
    }

    std::filesystem::path folder = Environment(L"AIR_PSO_CACHE_DIR");
    if (folder.empty())
    {
        folder = Environment(L"LOCALAPPDATA");
        if (folder.empty())
        {
            return;
        }
        folder /= L"Airender/PSO";
    }
    Hash hash;
    hash.Add(hardware.VendorId);
    hash.Add(hardware.DeviceId);
    hash.Add(hardware.SubSysId);
    hash.Add(hardware.Revision);
    hash.Add(driver.QuadPart);
#if AIR_D3D12_PREVIEW_SDK
    hash.Add(D3D12_PREVIEW_SDK_VERSION);
#else
    hash.Add(D3D12_SDK_VERSION);
#endif
    hash.Blob(root.GetBufferPointer(), root.GetBufferSize());
    mIdentity = hash.Finish();
    if (mIdentity == Digest{})
    {
        return;
    }

    // Stable filename across driver updates. The identity inside invalidates incompatible data.
    mFile =
        folder / std::format(L"{:04x}-{:04x}-{:08x}.airpso", hardware.VendorId, hardware.DeviceId, hardware.SubSysId);
    if (!Load())
    {
        AIR_LOG(Warning, "PSOCache", "discarding incompatible or corrupt library");
    }
    AIR_LOG(Info, "PSOCache", "loaded={} bytes={}", mKeys.size(), mDiskBytes);
}

D3D12PipelineCache::~D3D12PipelineCache()
{
    if (!mFile.empty() && mMisses.load() && SUCCEEDED(mDevice.GetDeviceRemovedReason()))
    {
        Save();
    }
    AIR_LOG(
        Info, "PSOCache",
        "memory_hits={} disk_hits={} misses={} dxr_hits={} dxr_creates={} stored={} rejected={} bytes={} enabled={}",
        mMemoryHits.load(), mDiskHits.load(), mMisses.load(), mTraceHits.load(), mTraceCreates.load(), mStored,
        mRejected.load(), mDiskBytes, int(mEnabled));
}

bool D3D12PipelineCache::Load()
{
    std::ifstream stream(mFile, std::ios::binary | std::ios::ate);
    if (!stream)
    {
        return true; // first run or no access
    }
    const std::streamoff length = stream.tellg();
    if (length <= std::streamoff(sizeof(Header)) || length > std::streamoff(kMaxBytes))
    {
        return false;
    }
    std::vector<u8> bytes(static_cast<size_t>(length));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), length))
    {
        return false;
    }

    Header header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (header.version != kFileVersion || header.identity != mIdentity || !header.count || header.count > kMaxKeys ||
        header.checksum == Digest{} || header.checksum != Checksum(header.count, bytes))
    {
        return false;
    }
    const size_t offset = sizeof(header) + size_t(header.count) * sizeof(Key);
    if (offset >= bytes.size() ||
        FAILED(mDevice.CreatePipelineLibrary(bytes.data() + offset, bytes.size() - offset, IID_PPV_ARGS(&mLibrary))))
    {
        return false;
    }
    mBacking = std::move(bytes);
    mDiskBytes = mBacking.size();
    for (size_t i = 0; i < header.count; ++i)
    {
        Key key;
        std::memcpy(key.data(), mBacking.data() + sizeof(header) + i * sizeof(Key), sizeof(Key));
        mKeys.insert(key);
    }
    return true;
}

void D3D12PipelineCache::Save()
{
    std::error_code error;
    std::filesystem::create_directories(mFile.parent_path(), error);
    if (error)
    {
        AIR_LOG(Warning, "PSOCache", "cache directory unavailable: {}", error.message());
        return;
    }

    // Only the writer takes a lease. A simultaneous reader still sees the previous complete file.
    struct Lease
    {
        HANDLE file;
        ~Lease()
        {
            if (file != INVALID_HANDLE_VALUE)
            {
                CloseHandle(file);
            }
        }
    };
    const Lease lease{CreateFileW((mFile.wstring() + L".lock").c_str(), GENERIC_WRITE | DELETE, 0, nullptr, OPEN_ALWAYS,
                                  FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr)};
    if (lease.file == INVALID_HANDLE_VALUE)
    {
        AIR_LOG(Warning, "PSOCache", "cannot acquire write lease, keeping existing file");
        return;
    }

    // Merge with any library written by another process while this device was running. Drop old hot-reload
    // permutations on compaction. The device's set alone fits comfortably in the normal case.
    mLibrary.Reset();
    std::vector<u8>().swap(mBacking);
    mKeys.clear();
    mDiskBytes = 0;
    if (!mRejected.load())
    {
        Load();
    }
    size_t missing = 0;
    for (const auto& [key, entry] : mPipelines)
    {
        missing += entry->object && !mKeys.contains(key);
    }
    if (!missing)
    {
        return; // the other writer has already published every addition
    }
    if (!mLibrary || mKeys.size() + missing > kMaxKeys || mDiskBytes > kMaxBytes * 3 / 4)
    {
        mLibrary.Reset();
        std::vector<u8>().swap(mBacking);
        mKeys.clear();
        if (FAILED(mDevice.CreatePipelineLibrary(nullptr, 0, IID_PPV_ARGS(&mLibrary))))
        {
            AIR_LOG(Warning, "PSOCache", "driver declined pipeline library");
            return;
        }
    }

    u32 added = 0, failed = 0;
    for (const auto& [key, entry] : mPipelines)
    {
        if (!entry->object || mKeys.contains(key))
        {
            continue;
        }
        if (SUCCEEDED(mLibrary->StorePipeline(LibraryName(key).c_str(), entry->object.Get())))
        {
            mKeys.insert(key);
            ++added;
        }
        else
        {
            ++failed;
        }
    }
    if (failed)
    {
        AIR_LOG(Warning, "PSOCache", "driver refused to store {} pipelines", failed);
    }
    if (!added)
    {
        return;
    }

    const size_t size = mLibrary->GetSerializedSize();
    const size_t offset = sizeof(Header) + mKeys.size() * sizeof(Key);
    if (!size || size > kMaxBytes - offset || mKeys.size() > kMaxKeys)
    {
        AIR_LOG(Warning, "PSOCache", "driver library size outside budget ({} bytes)", size);
        return;
    }
    std::vector<u8> bytes(offset + size);
    if (FAILED(mLibrary->Serialize(bytes.data() + offset, size)))
    {
        AIR_LOG(Warning, "PSOCache", "driver library serialization failed");
        return;
    }
    size_t cursor = sizeof(Header);
    for (const Key& key : mKeys)
    {
        std::memcpy(bytes.data() + cursor, key.data(), sizeof(key));
        cursor += sizeof(key);
    }
    const Header header{kFileVersion, mKeys.size(), mIdentity, Checksum(mKeys.size(), bytes)};
    if (header.checksum == Digest{})
    {
        return;
    }
    std::memcpy(bytes.data(), &header, sizeof(header));
    const std::filesystem::path temp = mFile.wstring() + L".tmp";
    std::ofstream file(temp, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    file.close();
    if (!file || !MoveFileExW(temp.c_str(), mFile.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    {
        std::filesystem::remove(temp, error);
        AIR_LOG(Warning, "PSOCache", "could not publish library, keeping existing file");
        return;
    }
    mStored = added;
    mDiskBytes = bytes.size();
}

template <typename T>
std::shared_ptr<D3D12PipelineCache::Entry<T>> D3D12PipelineCache::Lookup(Table<T>& table, const Key& key, size_t limit)
{
    std::lock_guard lock(mMutex);
    auto& slot = table[key];
    if (!slot)
    {
        slot = std::make_shared<Entry<T>>();
    }
    // A live handle has its own COM reference. Never evict a slot another caller is loading.
    while (table.size() > limit)
    {
        auto oldest = table.end();
        for (auto it = table.begin(); it != table.end(); ++it)
        {
            if (it->first != key && it->second.use_count() == 1 &&
                (oldest == table.end() || it->second->lastUse < oldest->second->lastUse))
            {
                oldest = it;
            }
        }
        if (oldest == table.end())
        {
            break; // temporarily over capacity until the concurrent creations finish
        }
        table.erase(oldest);
    }
    slot->lastUse = ++mClock;
    return slot;
}

HRESULT CreateNativeComputePipeline(Device& device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& state, ID3DBlob& signature,
                                    std::string_view name, ComPtr<ID3D12PipelineState>& out)
{
    if (device.GetBackend() != Backend::D3D12 || !state.pRootSignature || !state.CS.pShaderBytecode ||
        !state.CS.BytecodeLength || !signature.GetBufferSize())
    {
        return E_INVALIDARG;
    }
    return static_cast<D3D12Device&>(device).PipelineCache().Compute(state, name, out, &signature);
}

HRESULT D3D12PipelineCache::Compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& native, std::string_view name,
                                    ComPtr<ID3D12PipelineState>& out, ID3DBlob* customRoot)
{
    // RHI pipelines share one serialized root. The declared push size is only a bounds check.
    // External dispatches can have different layouts for the same bytecode.
    Key key{};
    if (mEnabled)
    {
        Hash hash;
        hash.Add(u8(customRoot ? 3 : 1));
        if (customRoot)
        {
            hash.Blob(customRoot->GetBufferPointer(), customRoot->GetBufferSize());
        }
        hash.Blob(native.CS.pShaderBytecode, native.CS.BytecodeLength);
        hash.Add(native.NodeMask);
        hash.Add(native.Flags);
        key = hash.Finish();
    }
    return Pipeline(key, name, &native, nullptr, out);
}

HRESULT D3D12PipelineCache::Graphics(const GraphicsPipelineDesc& desc, const D3D12_PIPELINE_STATE_STREAM_DESC& stream,
                                     ComPtr<ID3D12PipelineState>& out)
{
    Key key{};
    if (mEnabled)
    {
        Hash hash;
        hash.Add(u8(2));
        hash.Add(desc.vertex);
        hash.Add(desc.amplification);
        hash.Add(desc.mesh);
        hash.Add(desc.pixel);
        hash.Add(u32(desc.colorFormats.size()));
        for (const auto color : desc.colorFormats)
        {
            hash.Add(ToDxgi(color));
        }
        hash.Add(desc.depthFormat == Format::Unknown ? DXGI_FORMAT_UNKNOWN : ToDxgi(desc.depthFormat));
        hash.Add(desc.depthCompare);
        hash.Add(desc.depthWrite);
        hash.Add(desc.cull);
        hash.Add(desc.frontCounterClockwise);
        hash.Add(desc.depthClip);
        hash.Add(desc.depthBias);
        hash.Add(desc.depthBiasSlope);
        hash.Add(desc.depthBiasClamp);
        key = hash.Finish();
    }
    return Pipeline(key, desc.debugName, nullptr, &stream, out);
}

HRESULT D3D12PipelineCache::Pipeline(const Key& key, std::string_view name,
                                     const D3D12_COMPUTE_PIPELINE_STATE_DESC* compute,
                                     const D3D12_PIPELINE_STATE_STREAM_DESC* graphics, ComPtr<ID3D12PipelineState>& out)
{
    const auto entry = key != Key{} ? Lookup(mPipelines, key, 384) : std::make_shared<Entry<ID3D12PipelineState>>();
    std::lock_guard lock(entry->mutex);
    if (entry->object)
    {
        ++mMemoryHits;
        out = entry->object;
        return S_OK;
    }

    // Avoid speculative Load* calls: the debug layer diagnoses names absent from the library.
    if (mLibrary && key != Key{} && mKeys.contains(key))
    {
        const std::wstring label = LibraryName(key);
        const HRESULT load = compute ? mLibrary->LoadComputePipeline(label.c_str(), compute, IID_PPV_ARGS(&out))
                                     : mLibrary->LoadPipeline(label.c_str(), graphics, IID_PPV_ARGS(&out));
        if (SUCCEEDED(load))
        {
            ++mDiskHits;
            NameObject(*out.Get(), name);
            entry->object = out;
            return load;
        }
        if (mRejected.fetch_add(1) == 0)
        {
            AIR_LOG(Warning, "PSOCache", "driver rejected '{}' on reload: {}", name, HResultToString(load));
        }
        out.Reset();
    }
    ++mMisses;
    const HRESULT hr = compute ? mDevice.CreateComputePipelineState(compute, IID_PPV_ARGS(&out))
                               : mDevice.CreatePipelineState(graphics, IID_PPV_ARGS(&out));
    if (SUCCEEDED(hr))
    {
        NameObject(*out.Get(), name);
        entry->object = out;
    }
    return hr;
}

HRESULT D3D12PipelineCache::Trace(const RayTracingPipelineDesc& desc, const D3D12_STATE_OBJECT_DESC& native,
                                  D3D12_RAYTRACING_PIPELINE_FLAGS flags, D3D12_STATE_OBJECT_FLAGS stateFlags,
                                  ComPtr<ID3D12StateObject>& out)
{
    // Pipeline libraries store graphics and compute PSOs. DXR state objects belong to this device.
    // Sharing the object across runner rebuilds leaves each handle's shader table independent.
    Key key{};
    if (mEnabled)
    {
        Hash hash;
        hash.Add(desc.library);
        hash.Add(desc.rayGen);
        hash.Add(u32(desc.missShaders.size()));
        for (const auto& miss : desc.missShaders)
        {
            hash.Add(miss);
        }
        hash.Add(u32(desc.hitGroups.size()));
        for (const auto& group : desc.hitGroups)
        {
            hash.Add(group.name);
            hash.Add(group.closestHit);
            hash.Add(group.anyHit);
        }
        hash.Add(desc.maxPayloadBytes);
        hash.Add(desc.maxAttributeBytes);
        hash.Add(desc.maxRecursionDepth);
        hash.Add(flags);
        hash.Add(stateFlags);
        key = hash.Finish();
    }
    const auto entry = key != Key{} ? Lookup(mTraces, key, 12) : std::make_shared<Entry<ID3D12StateObject>>();
    std::lock_guard lock(entry->mutex);
    if (entry->object)
    {
        ++mTraceHits;
        out = entry->object;
        return S_OK;
    }
    ++mTraceCreates;
    const HRESULT hr = mDevice.CreateStateObject(&native, IID_PPV_ARGS(&out));
    if (SUCCEEDED(hr))
    {
        NameObject(*out.Get(), desc.debugName);
        entry->object = out;
    }
    return hr;
}

} // namespace air::rhi::d3d12
