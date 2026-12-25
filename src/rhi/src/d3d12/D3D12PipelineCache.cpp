#include "D3D12PipelineCache.h"

#include "air/core/Log.h"
#include "air/rhi/D3D12Interop.h"

#include <bcrypt.h>

#include <chrono>
#include <cstring>
#include <limits>
#include <type_traits>

namespace air::rhi::d3d12
{
namespace
{

using Digest = std::array<u8, 32>;
constexpr u32 kStateVersion = 2; // bump for changes to fixed pipeline state
// Of every adapter, driver and build that used the folder: about five edits' worth of all the engine's pipelines.
constexpr u64 kMaxStoreBytes = 512ull << 20;
constexpr double kSlowSeconds = 1.0; // logged by name: whoever waits for the driver reads what for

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

// How long a pipeline's part takes: the driver's, or reading its file.
class Stopwatch
{
public:
    double Seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - mStart).count(); }
    u64 Microseconds() const { return u64(Seconds() * 1e6); }
    void LogSlow(std::string_view what, std::string_view name) const
    {
        if (const double seconds = Seconds(); seconds >= kSlowSeconds)
        {
            AIR_LOG(Info, "PSOCache", "{} took {:.1f} s for '{}'", what, seconds, name);
        }
    }

private:
    std::chrono::steady_clock::time_point mStart = std::chrono::steady_clock::now();
};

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
        !(support.SupportFlags & D3D12_SHADER_CACHE_SUPPORT_SINGLE_PSO) || FAILED(adapter.GetDesc1(&hardware)) ||
        FAILED(adapter.CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver)))
    {
        AIR_LOG(Info, "PSOCache", "the driver hands out no compiled pipelines, keeping them in memory only");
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
    hash.Add(kStateVersion);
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
    const Digest identity = hash.Finish();
    if (identity == Digest{})
    {
        return;
    }
    // A driver update or another build's runtime gets a folder of its own; the budget drops the old one in time.
    std::string name = std::format("{:04x}-{:04x}-", hardware.VendorId, hardware.DeviceId);
    for (size_t i = 0; i < 8; ++i)
    {
        name += std::format("{:02x}", identity[i]);
    }
    mStore = std::make_unique<PipelineStore>(folder, name);
    const PipelineStore::Usage usage = mStore->GetUsage();
    AIR_LOG(Info, "PSOCache", "{} pipelines on disk ({:.1f} MiB), {}", usage.files, double(usage.bytes) / 1048576.0,
            name);
}

D3D12PipelineCache::~D3D12PipelineCache()
{
    if (mStore && mStored.load() != 0)
    {
        mStore->Trim(kMaxStoreBytes, kMaxStoreBytes / 4 * 3);
    }
    AIR_LOG(Info, "PSOCache",
            "memory_hits={} disk_hits={} misses={} dxr_hits={} dxr_creates={} stored={} rejected={} read_ms={} "
            "load_ms={} compile_ms={} enabled={}",
            mMemoryHits.load(), mDiskHits.load(), mMisses.load(), mTraceHits.load(), mTraceCreates.load(),
            mStored.load(), mRejected.load(), mReadMicroseconds.load() / 1000, mLoadMicroseconds.load() / 1000,
            mCompileMicroseconds.load() / 1000, int(mEnabled));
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

    const bool stored = mStore && key != Key{};
    HRESULT hr = E_FAIL;
    const Stopwatch reading;
    const std::vector<u8> file = stored ? mStore->Load(key) : std::vector<u8>{};
    reading.LogSlow("reading the file", name);
    mReadMicroseconds += reading.Microseconds();
    const Stopwatch time;
    if (!file.empty())
    {
        hr = Create(compute, graphics, file, out);
        if (SUCCEEDED(hr))
        {
            ++mDiskHits;
            mLoadMicroseconds += time.Microseconds();
            time.LogSlow("the driver", name);
        }
        else if (mRejected.fetch_add(1) == 0)
        {
            AIR_LOG(Warning, "PSOCache", "the driver rejected its compiled '{}': {}", name, HResultToString(hr));
        }
    }
    if (FAILED(hr))
    {
        ++mMisses;
        hr = Create(compute, graphics, {}, out);
        if (FAILED(hr))
        {
            return hr;
        }
        mCompileMicroseconds += time.Microseconds();
        time.LogSlow("the driver", name);
        // Kept at once: what follows may crash, and other processes may want it now.
        ComPtr<ID3DBlob> blob;
        if (stored && SUCCEEDED(out->GetCachedBlob(&blob)) &&
            mStore->Save(key, {static_cast<const u8*>(blob->GetBufferPointer()), blob->GetBufferSize()}))
        {
            ++mStored;
        }
    }
    NameObject(*out.Get(), name);
    entry->object = out;
    return hr;
}

HRESULT D3D12PipelineCache::Create(const D3D12_COMPUTE_PIPELINE_STATE_DESC* compute,
                                   const D3D12_PIPELINE_STATE_STREAM_DESC* graphics, std::span<const u8> blob,
                                   ComPtr<ID3D12PipelineState>& out)
{
    out.Reset();
    const D3D12_CACHED_PIPELINE_STATE cached{blob.data(), blob.size()};
    if (compute)
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC state = *compute;
        state.CachedPSO = cached;
        return mDevice.CreateComputePipelineState(&state, IID_PPV_ARGS(&out));
    }
    if (blob.empty())
    {
        return mDevice.CreatePipelineState(graphics, IID_PPV_ARGS(&out));
    }
    // The caller's stream and the blob as one more subobject: a type, then its value, aligned to a pointer.
    struct alignas(void*) CachedSubobject
    {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO;
        D3D12_CACHED_PIPELINE_STATE state;
    };
    static_assert(offsetof(CachedSubobject, state) == sizeof(void*));
    const CachedSubobject subobject{.state = cached};
    std::vector<u8> stream(graphics->SizeInBytes + sizeof(subobject));
    std::memcpy(stream.data(), graphics->pPipelineStateSubobjectStream, graphics->SizeInBytes);
    std::memcpy(stream.data() + graphics->SizeInBytes, &subobject, sizeof(subobject));
    const D3D12_PIPELINE_STATE_STREAM_DESC desc{stream.size(), stream.data()};
    return mDevice.CreatePipelineState(&desc, IID_PPV_ARGS(&out));
}

HRESULT D3D12PipelineCache::Trace(const RayTracingPipelineDesc& desc, const D3D12_STATE_OBJECT_DESC& native,
                                  D3D12_RAYTRACING_PIPELINE_FLAGS flags, D3D12_STATE_OBJECT_FLAGS stateFlags,
                                  ComPtr<ID3D12StateObject>& out)
{
    // D3D12 hands out no compiled form of a state object: across launches only the driver's own cache helps. Within
    // this device the object is shared, and each handle keeps a shader table of its own.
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
    const Stopwatch time;
    const HRESULT hr = mDevice.CreateStateObject(&native, IID_PPV_ARGS(&out));
    if (SUCCEEDED(hr))
    {
        time.LogSlow("the driver", desc.debugName);
        NameObject(*out.Get(), desc.debugName);
        entry->object = out;
    }
    return hr;
}

} // namespace air::rhi::d3d12
