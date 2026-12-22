// Direct3D 12 device: adapter selection, queues, memory, resources, descriptors and frame pacing.
// See D3D12Backend.h for the overall design.

#include "D3D12Backend.h"
#include "D3D12PipelineCache.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"

#include <tlhelp32.h>

#include <algorithm>
#include <format>
#include <utility>

namespace air::rhi
{

std::unique_ptr<Device> CreateD3D12Device(const DeviceDesc& desc)
{
    auto device = std::make_unique<d3d12::D3D12Device>(desc);
    if (!device->Initialize())
    {
        return nullptr;
    }
    return device;
}

} // namespace air::rhi

namespace air::rhi::d3d12
{

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

DXGI_FORMAT ToDxgi(Format format)
{
    switch (format)
    {
    case Format::Unknown: return DXGI_FORMAT_UNKNOWN;
    case Format::R8_UNORM: return DXGI_FORMAT_R8_UNORM;
    case Format::RG8_UNORM: return DXGI_FORMAT_R8G8_UNORM;
    case Format::RGBA8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case Format::RGBA8_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case Format::BGRA8_UNORM: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case Format::R16_FLOAT: return DXGI_FORMAT_R16_FLOAT;
    case Format::RG16_FLOAT: return DXGI_FORMAT_R16G16_FLOAT;
    case Format::RGBA16_FLOAT: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case Format::R32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    case Format::RG32_FLOAT: return DXGI_FORMAT_R32G32_FLOAT;
    case Format::RGB32_FLOAT: return DXGI_FORMAT_R32G32B32_FLOAT;
    case Format::RGBA32_FLOAT: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case Format::R32_UINT: return DXGI_FORMAT_R32_UINT;
    case Format::RG32_UINT: return DXGI_FORMAT_R32G32_UINT;
    case Format::RGBA32_UINT: return DXGI_FORMAT_R32G32B32A32_UINT;
    case Format::R11G11B10_FLOAT: return DXGI_FORMAT_R11G11B10_FLOAT;
    case Format::R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case Format::D32_FLOAT: return DXGI_FORMAT_D32_FLOAT;
    case Format::D24_UNORM_S8_UINT: return DXGI_FORMAT_D24_UNORM_S8_UINT;
    case Format::R8_UINT: return DXGI_FORMAT_R8_UINT;
    case Format::R16_UINT: return DXGI_FORMAT_R16_UINT;
    }
    return DXGI_FORMAT_UNKNOWN;
}

namespace
{

// Resource format: depth textures read as SRVs and sRGB textures with UAVs need typeless storage.
DXGI_FORMAT ResourceFormat(const TextureDesc& desc)
{
    const bool srv = Any(desc.usage & TextureUsage::ShaderResource);
    switch (desc.format)
    {
    case Format::D32_FLOAT: return srv ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_D32_FLOAT;
    case Format::D24_UNORM_S8_UINT: return srv ? DXGI_FORMAT_R24G8_TYPELESS : DXGI_FORMAT_D24_UNORM_S8_UINT;
    case Format::RGBA8_SRGB:
        return Any(desc.usage & TextureUsage::UnorderedAccess) ? DXGI_FORMAT_R8G8B8A8_TYPELESS
                                                               : DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    default: return ToDxgi(desc.format);
    }
}

DXGI_FORMAT SrvFormat(Format format)
{
    switch (format)
    {
    case Format::D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    case Format::D24_UNORM_S8_UINT: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    default: return ToDxgi(format);
    }
}

DXGI_FORMAT UavFormat(Format format)
{
    return format == Format::RGBA8_SRGB ? DXGI_FORMAT_R8G8B8A8_UNORM : ToDxgi(format);
}

// D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT: a texture that is no render target or depth buffer, whose
// most detailed mip covers at most 16 of the 4 KiB standard tiles (64 KiB), may be placed at 4 KiB.
// Asking for it otherwise is a debug layer error, so this is checked before asking the driver.
bool FitsSmallPlacement(const TextureDesc& desc)
{
    if (desc.dimension != TextureDimension::Tex2D || desc.depthOrArraySize != 1 || desc.sampleCount != 1 ||
        Any(desc.usage & (TextureUsage::RenderTarget | TextureUsage::DepthStencil)))
    {
        return false;
    }
    u32 tileWidth = 0; // the 4 KiB standard tile, in texels
    u32 tileHeight = 0;
    switch (FormatBytesPerPixel(desc.format))
    {
    case 1: tileWidth = 64, tileHeight = 64; break;
    case 2: tileWidth = 64, tileHeight = 32; break;
    case 4: tileWidth = 32, tileHeight = 32; break;
    case 8: tileWidth = 32, tileHeight = 16; break;
    case 16: tileWidth = 16, tileHeight = 16; break;
    default: return false;
    }
    return u64((desc.width + tileWidth - 1) / tileWidth) * ((desc.height + tileHeight - 1) / tileHeight) <= 16;
}

D3D12_RESOURCE_STATES InitialBufferState(MemoryLocation location, bool hostVisibleIsUpload)
{
    switch (location)
    {
    case MemoryLocation::Upload: return D3D12_RESOURCE_STATE_GENERIC_READ;
    case MemoryLocation::Readback: return D3D12_RESOURCE_STATE_COPY_DEST;
    case MemoryLocation::DeviceLocalHost:
        return hostVisibleIsUpload ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COMMON;
    default: return D3D12_RESOURCE_STATE_COMMON;
    }
}

std::wstring ToWide(std::string_view text)
{
    if (text.empty())
    {
        return {};
    }
    const int length = MultiByteToWideChar(CP_UTF8, 0, text.data(), int(text.size()), nullptr, 0);
    std::wstring wide(size_t(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), int(text.size()), wide.data(), length);
    return wide;
}

void SetName(ID3D12Object* object, std::string_view name)
{
    if (object && !name.empty())
    {
        object->SetName(ToWide(name).c_str());
    }
}

void __stdcall InfoQueueCallback(D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY severity, D3D12_MESSAGE_ID,
                                 LPCSTR description, void* context)
{
    auto* device = static_cast<D3D12Device*>(context);
    if (severity == D3D12_MESSAGE_SEVERITY_CORRUPTION || severity == D3D12_MESSAGE_SEVERITY_ERROR)
    {
        device->ReportValidation(std::format("VALIDATION: D3D12: {}", description));
    }
    else if (severity == D3D12_MESSAGE_SEVERITY_WARNING)
    {
        AIR_LOG(Warning, "D3D12", "{}", description);
    }
}

// NVIDIA's D3D12 driver (nvwgf2umx.dll 32.0.16.2101) runs a worker at THREAD_PRIORITY_IDLE and, when the device is
// destroyed, waits at most 10 s for it to stop before it frees what the worker reads. While every CPU is busy with
// threads of normal priority a thread of idle priority may not run for a minute: the worker then reads freed memory
// once it does, an access violation while the process exits. Raised to normal priority before the device goes, it
// stops within those 10 s. The driver's threads cannot be told apart from others, so every thread of idle priority
// is raised, and stays so; only the device's destruction does this.
void LetIdleThreadsRun()
{
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE)
    {
        return;
    }
    const DWORD process = GetCurrentProcessId();
    THREADENTRY32 entry = {};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry))
    {
        const DWORD access = THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION;
        const HANDLE thread =
            entry.th32OwnerProcessID == process ? OpenThread(access, FALSE, entry.th32ThreadID) : nullptr;
        if (thread)
        {
            if (GetThreadPriority(thread) == THREAD_PRIORITY_IDLE)
            {
                SetThreadPriority(thread, THREAD_PRIORITY_NORMAL);
            }
            CloseHandle(thread);
        }
    }
    CloseHandle(snapshot);
}

} // namespace

std::string ToUtf8(const wchar_t* text)
{
    if (!text || !*text)
    {
        return {};
    }
    const int length = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    std::string utf8(size_t(std::max(length - 1, 0)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, utf8.data(), length, nullptr, nullptr);
    return utf8;
}

std::string HResultToString(HRESULT hr)
{
    const char* name = nullptr;
    switch (hr)
    {
    case DXGI_ERROR_DEVICE_REMOVED: name = "DXGI_ERROR_DEVICE_REMOVED"; break;
    case DXGI_ERROR_DEVICE_HUNG: name = "DXGI_ERROR_DEVICE_HUNG"; break;
    case DXGI_ERROR_DEVICE_RESET: name = "DXGI_ERROR_DEVICE_RESET"; break;
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR: name = "DXGI_ERROR_DRIVER_INTERNAL_ERROR"; break;
    case DXGI_ERROR_INVALID_CALL: name = "DXGI_ERROR_INVALID_CALL"; break;
    case E_OUTOFMEMORY: name = "E_OUTOFMEMORY"; break;
    case E_INVALIDARG: name = "E_INVALIDARG"; break;
    default: break;
    }
    return name ? std::format("{} (0x{:08X})", name, u32(hr)) : std::format("HRESULT 0x{:08X}", u32(hr));
}

D3D12_RESOURCE_STATES ToStates(Access access)
{
    if (access == Access::None)
    {
        return D3D12_RESOURCE_STATE_COMMON;
    }
    D3D12_RESOURCE_STATES states = D3D12_RESOURCE_STATE_COMMON;
    auto add = [&](Access bit, D3D12_RESOURCE_STATES state)
    {
        if (Any(access & bit))
        {
            states |= state;
        }
    };
    add(Access::CopySrc, D3D12_RESOURCE_STATE_COPY_SOURCE);
    add(Access::CopyDst, D3D12_RESOURCE_STATE_COPY_DEST);
    add(Access::VertexOrIndex, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER);
    add(Access::Constant, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
    // Compute reads use the non-pixel state, which the compute queue supports too (async compute);
    // graphics reads include pixel shaders (the editor shows the output in one).
    add(Access::SRVCompute, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    add(Access::SRVGraphics, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    add(Access::UAVGraphics | Access::UAVCompute, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    add(Access::RenderTarget, D3D12_RESOURCE_STATE_RENDER_TARGET);
    add(Access::DepthRead, D3D12_RESOURCE_STATE_DEPTH_READ);
    add(Access::DepthWrite, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    add(Access::IndirectArgs, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    add(Access::AccelStructRead | Access::AccelStructWrite, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    add(Access::Present, D3D12_RESOURCE_STATE_PRESENT);
    return states;
}

// ---------------------------------------------------------------------------
// Memory: ID3D12Heap blocks for GpuMemoryAllocator
// ---------------------------------------------------------------------------

class D3D12Device::HeapProvider final : public IGpuHeapProvider
{
public:
    explicit HeapProvider(D3D12Device& device) : mDevice(device) {}

    std::optional<GpuHeap> CreateHeap(u32 memoryTypeKey, MemoryLocation location, u64 size) override
    {
        D3D12_HEAP_DESC desc = {};
        desc.SizeInBytes = size;
        desc.Properties.Type = mDevice.HeapTypeFor(location);
        desc.Alignment = kPlacementAlignment;
        switch (HeapCategoryOf(memoryTypeKey))
        {
        case HeapCategory::Buffer: desc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS; break;
        case HeapCategory::RenderTargetTexture: desc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES; break;
        case HeapCategory::Texture: desc.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES; break;
        case HeapCategory::All:
        case HeapCategory::Heap: desc.Flags = D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES; break;
        }
        if (location == MemoryLocation::DeviceLocal)
        {
            desc.Flags |= D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        }
        ID3D12Heap* heap = nullptr;
        const HRESULT hr = mDevice.Native()->CreateHeap(&desc, IID_PPV_ARGS(&heap));
        if (FAILED(hr))
        {
            AIR_LOG(Error, "D3D12", "CreateHeap({} bytes, {}) failed: {}", size, ToString(location),
                    HResultToString(hr));
            return std::nullopt;
        }
        if (location == MemoryLocation::DeviceLocal || location == MemoryLocation::DeviceLocalHost)
        {
            mDevice.SetPagePriority(heap, /*idle*/ false);
        }
        GpuHeap result;
        result.native = heap;
        result.size = size;
        return result;
    }

    void DestroyHeap(u32, const GpuHeap& heap) override { static_cast<ID3D12Heap*>(heap.native)->Release(); }
    void Evict(u32, const GpuHeap& heap) override { mDevice.PageOut(static_cast<ID3D12Heap*>(heap.native)); }
    void MakeResident(u32, const GpuHeap& heap) override { mDevice.PageIn(static_cast<ID3D12Heap*>(heap.native)); }
    void SetIdle(u32, const GpuHeap& heap, bool idle) override
    {
        mDevice.SetPagePriority(static_cast<ID3D12Heap*>(heap.native), idle);
    }
    u64 GetBudgetRoom(MemoryLocation location) override
    {
        if (location != MemoryLocation::DeviceLocal && location != MemoryLocation::DeviceLocalHost)
        {
            return ~0ull; // system memory: no budget we follow
        }
        const MemoryBudget vram = mDevice.QueryVideoMemory(); // now, not as of the last frame: loading adds a lot
        if (vram.budgetBytes == 0)
        {
            return ~0ull;
        }
        return vram.budgetBytes > vram.usageBytes ? vram.budgetBytes - vram.usageBytes : 0;
    }

private:
    D3D12Device& mDevice;
};

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

D3D12Device::D3D12Device(const DeviceDesc& desc) : mDesc(desc) {}

D3D12Device::~D3D12Device()
{
    LetIdleThreadsRun();
    if (mDevice)
    {
        WaitIdle();
    }
    mPipelineCache.reset();
    ReleaseCrashDumps();
    if (mInfoQueue && mInfoQueueCookie)
    {
        mInfoQueue->UnregisterMessageCallback(mInfoQueueCookie);
    }
    for (Queue& queue : mQueues)
    {
        for (std::unique_ptr<CommandAllocator>& allocator : queue.allocators.slots)
        {
            allocator.reset();
        }
        for (std::unique_ptr<NativeCommandList>& list : queue.lists.slots)
        {
            list.reset();
        }
    }
    mTimestampFrames.clear();
    for (PackedPool& pool : mPackedPools)
    {
        pool.blocks.clear(); // the shared buffers go before their heaps
    }
    mAllocator.reset(); // releases the remaining heaps
}

bool D3D12Device::Initialize()
{
    if (!CreateDeviceAndQueues() || !CreateRootSignature() || !CreateDescriptorHeaps())
    {
        return false;
    }
    QueryCapabilities();
    // ID3D12Device3 pages in without blocking the CPU (EnqueueMakeResident); without it MakeResident blocks.
    if (SUCCEEDED(mDevice.As(&mDevice3)))
    {
        AIR_D3D12_CHECK(mDevice->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&mResidencyFence)));
        SetName(mResidencyFence.Get(), "Residency Fence");
    }
    mHeapProvider = std::make_unique<HeapProvider>(*this);
    mAllocator = std::make_unique<GpuMemoryAllocator>(*mHeapProvider);
    if (FAILED(mAdapter.As(&mAdapter3)))
    {
        mAdapter3 = nullptr;
    }
    DXGI_ADAPTER_DESC1 adapterDesc = {};
    D3D12_FEATURE_DATA_ARCHITECTURE architecture = {};
    if (SUCCEEDED(mAdapter->GetDesc1(&adapterDesc)) &&
        SUCCEEDED(mDevice->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &architecture, sizeof(architecture))) &&
        !architecture.UMA)
    {
        mAdapterLuid = adapterDesc.AdapterLuid;
        mLocalSegments = FindLocalSegments(mAdapterLuid);
    }
    const MemoryBudget vram = QueryVideoMemory();
    mVideoMemoryBudget.store(vram.budgetBytes, std::memory_order_relaxed);
    mVideoMemoryUsage.store(vram.usageBytes, std::memory_order_relaxed);

    // Timestamp storage: one slot per frame that can be in flight, plus the one being recorded.
    u64 frequency = 0;
    if (SUCCEEDED(mQueues[size_t(QueueType::Graphics)].queue->GetTimestampFrequency(&frequency)) && frequency)
    {
        mTimestampFrequency = double(frequency) / 1000.0;
    }
    for (u32 i = 0; i < mDesc.framesInFlight + 1; ++i)
    {
        auto frame = std::make_unique<TimestampFrame>();
        for (QueueType type : {QueueType::Graphics, QueueType::Compute})
        {
            TimestampQueries& queries = frame->queues[size_t(type)];
            D3D12_QUERY_HEAP_DESC queryDesc = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kMaxTimestampsPerFrame, 0};
            AIR_D3D12_CHECK(mDevice->CreateQueryHeap(&queryDesc, IID_PPV_ARGS(&queries.heap)));
            D3D12_HEAP_PROPERTIES readback = {D3D12_HEAP_TYPE_READBACK};
            D3D12_RESOURCE_DESC bufferDesc = MakeBufferResourceDesc({.size = kMaxTimestampsPerFrame * 8});
            AIR_D3D12_CHECK(mDevice->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &bufferDesc,
                                                             D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                             IID_PPV_ARGS(&queries.readback)));
            void* mapped = nullptr;
            AIR_D3D12_CHECK(queries.readback->Map(0, nullptr, &mapped));
            queries.mapped = static_cast<const u64*>(mapped);
            SetName(queries.readback.Get(), std::format("Timestamps ({})", ToString(type)));
        }
        mTimestampFrames.push_back(std::move(frame));
    }

    AIR_LOG(Info, "D3D12",
            "device '{}' ({} MiB VRAM, SM {}.{}, ray tracing tier {}.{}, SER {}, linear algebra {}, clustered "
            "geometry {}, opacity micromaps {}, GPU upload heap {}, tight alignment {})",
            mCaps.adapterName, mCaps.dedicatedVideoMemory >> 20, mCaps.shaderModel >> 4, mCaps.shaderModel & 0xF,
            mCaps.rayTracingTier / 10, mCaps.rayTracingTier % 10, mCaps.shaderExecutionReordering ? "yes" : "no",
            mCaps.linearAlgebra ? "yes" : "no", mCaps.clusteredGeometry ? "yes" : "no",
            mCaps.opacityMicromaps ? "yes" : "no", mGpuUploadHeap ? "yes" : "no",
            mTightAlignment ? "yes" : "no (small buffers packed)");
    if (!mCaps.crashDumps)
    {
        AIR_LOG(Info, "D3D12",
                "crash dumps unavailable: this Windows writes no DirectX dump files (Windows 11 24H2 / 25H2 "
                "builds 26100.8524 / 26200.8524 and later do)");
    }
    else if (mDesc.crashDumps == CrashDumps::Off)
    {
        AIR_LOG(Info, "D3D12", "crash dumps off (driver tier {})", mCaps.crashDumpDriverTier);
    }
    else
    {
        AIR_LOG(Info, "D3D12", "crash dumps {} (driver tier {}), kept in {}", ToString(mDesc.crashDumps),
                mCaps.crashDumpDriverTier,
                mDesc.crashDumpDirectory.empty() ? std::string("%LOCALAPPDATA%\\CrashDumps")
                                                 : mDesc.crashDumpDirectory.string());
    }
    return true;
}

// PIX attaches only to a process that loaded its GPU capturer before creating a device: the newest
// installed one (Program Files\Microsoft PIX\<version>), unless PIX launched the process and loaded it.
static void LoadPixCapturer()
{
#if AIR_WITH_PIX
    if (GetModuleHandleW(L"WinPixGpuCapturer.dll"))
    {
        AIR_LOG(Info, "D3D12", "PIX GPU capturer already loaded");
    }
    else if (PIXLoadLatestWinPixGpuCapturerLibrary())
    {
        AIR_LOG(Info, "D3D12", "PIX GPU capturer loaded: PIX can attach to process {}", GetCurrentProcessId());
    }
    else
    {
        AIR_LOG(Warning, "D3D12", "PIX GPU capturer not found (install PIX on Windows)");
    }
#else
    AIR_LOG(Warning, "D3D12", "built without WinPixEventRuntime: no PIX GPU capturer");
#endif
}

bool D3D12Device::CreateDeviceAndQueues()
{
    if (mDesc.loadPixCapturer)
    {
        LoadPixCapturer();
    }
    if (mDesc.enableValidation)
    {
        ComPtr<ID3D12Debug1> debug;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
        {
            debug->EnableDebugLayer();
            debug->SetEnableGPUBasedValidation(mDesc.enableGpuValidation);
            if (mDesc.enableGpuValidation)
            {
                // Synchronized command queue validation (on by default) emulates the queues' order on the CPU. With
                // GPU-based validation it waited forever inside ExecuteCommandLists on a frame of 18 passes in one
                // submission (every queue wait named a fence value already submitted), and took minutes where the
                // frame takes seconds without it. Cross-queue states stay checked by the render graph's own rules
                // and the Null device's validation (docs/architecture.md §5.4).
                debug->SetEnableSynchronizedCommandQueueValidation(FALSE);
            }
        }
        else
        {
            AIR_LOG(Warning, "D3D12", "debug layer unavailable (install the Graphics Tools optional feature)");
        }
    }
    if (mDesc.enableValidation || mDesc.crashDumps == CrashDumps::Full)
    {
        // Device removed extended data: breadcrumbs and page fault data in the log of a lost device and
        // in its crash dump. Process-wide, before the device is created; it costs a little on the CPU.
        ComPtr<ID3D12DeviceRemovedExtendedDataSettings> dred;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dred))))
        {
            dred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        }
    }

    const UINT factoryFlags = mDesc.enableValidation ? DXGI_CREATE_FACTORY_DEBUG : 0;
    if (FAILED(CreateDXGIFactory2(factoryFlags, IID_PPV_ARGS(&mFactory))))
    {
        AIR_LOG(Error, "D3D12", "CreateDXGIFactory2 failed (needs Windows 10 1803+)");
        return false;
    }
    BOOL tearing = FALSE;
    if (SUCCEEDED(mFactory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing))))
    {
        mAllowTearing = tearing != FALSE;
    }

    const DXGI_GPU_PREFERENCE preference =
        mDesc.preferHighPerformanceAdapter ? DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE : DXGI_GPU_PREFERENCE_UNSPECIFIED;
    auto createDevice = [&]
    {
        for (UINT i = 0;; ++i)
        {
            ComPtr<IDXGIAdapter1> adapter;
            if (mFactory->EnumAdapterByGpuPreference(i, preference, IID_PPV_ARGS(&adapter)) == DXGI_ERROR_NOT_FOUND)
            {
                break;
            }
            DXGI_ADAPTER_DESC1 desc = {};
            adapter->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
            {
                continue;
            }
            if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&mDevice))))
            {
                mAdapter = adapter;
                mCaps.adapterName = ToUtf8(desc.Description);
                mCaps.dedicatedVideoMemory = desc.DedicatedVideoMemory;
                break;
            }
        }
    };
#if AIR_D3D12_LINEAR_ALGEBRA
    // Shader Model 6.10 (linear algebra) is an experimental shader model: it must be enabled before the
    // device is created, which Windows allows only in Developer Mode.
    bool experimental = false;
    if (mDesc.experimentalShaderModels)
    {
#if AIR_D3D12_CLUSTERS
        // DXR clustered geometry is a preview feature of its own; a runtime without it takes the shader
        // models alone.
        if (mDesc.clusteredGeometry)
        {
            UUID withClusters[] = {D3D12ExperimentalShaderModels, D3D12RaytracingPreview};
            experimental = SUCCEEDED(D3D12EnableExperimentalFeatures(2, withClusters, nullptr, nullptr));
        }
#endif
        UUID features[] = {D3D12ExperimentalShaderModels};
        experimental = experimental || SUCCEEDED(D3D12EnableExperimentalFeatures(1, features, nullptr, nullptr));
        if (!experimental)
        {
            AIR_LOG(Info, "D3D12",
                    "experimental shader models unavailable (Windows Developer Mode is off): no "
                    "Shader Model 6.10 linear algebra");
        }
    }
    createDevice();
    if (!mDevice && experimental)
    {
        AIR_LOG(Warning, "D3D12", "no device with experimental shader models; retrying without them");
        D3D12EnableExperimentalFeatures(0, nullptr, nullptr, nullptr);
        createDevice();
    }
#else
    createDevice();
#endif
    if (!mDevice)
    {
        AIR_LOG(Error, "D3D12", "no hardware adapter supports Direct3D 12 feature level 12_0 with ID3D12Device5");
        return false;
    }
    SetName(mDevice.Get(), "Airender");
    mDevice.As(&mDevice16); // CheckFeatureSupport1 (Agility SDK 1.620); absent on older runtimes

    // Bindless (SM 6.6 ResourceDescriptorHeap) is not optional: every shader uses it.
    D3D12_FEATURE_DATA_SHADER_MODEL shaderModel = {D3D_SHADER_MODEL_6_6};
    D3D12_FEATURE_DATA_D3D12_OPTIONS options = {};
    if (FAILED(CheckFeature(D3D12_FEATURE_SHADER_MODEL, &shaderModel, sizeof(shaderModel))) ||
        shaderModel.HighestShaderModel < D3D_SHADER_MODEL_6_6 ||
        FAILED(CheckFeature(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options))) ||
        options.ResourceBindingTier < D3D12_RESOURCE_BINDING_TIER_3 ||
        options.ResourceHeapTier < D3D12_RESOURCE_HEAP_TIER_2)
    {
        AIR_LOG(Error, "D3D12",
                "'{}' lacks shader model 6.6, resource binding tier 3 or resource heap tier 2 (update the driver; "
                "the Agility SDK runtime must sit in .\\D3D12\\ next to the executable)",
                mCaps.adapterName);
        return false;
    }

    ConfigureCrashDumps(); // before the queues and command lists (the driver's annotation mode)
    if (mDesc.enableValidation && SUCCEEDED(mDevice.As(&mInfoQueue)))
    {
        EnableInfoQueueCallback();
    }

    static constexpr D3D12_COMMAND_LIST_TYPE kTypes[] = {D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                         D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY};
    static constexpr const char* kNames[] = {"Graphics Queue", "Compute Queue", "Copy Queue"};
    static constexpr const char* kFenceNames[] = {"Graphics Fence", "Compute Fence", "Copy Fence"};
    for (size_t i = 0; i < size_t(QueueType::Count); ++i)
    {
        D3D12_COMMAND_QUEUE_DESC desc = {};
        desc.Type = kTypes[i];
        AIR_D3D12_CHECK(mDevice->CreateCommandQueue(&desc, IID_PPV_ARGS(&mQueues[i].queue)));
        AIR_D3D12_CHECK(mDevice->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&mQueues[i].fence)));
        SetName(mQueues[i].queue.Get(), kNames[i]);
        // Named after the queue: a crash dump lists fences with their completed values, which the crash
        // context's submissions refer to.
        SetName(mQueues[i].fence.Get(), kFenceNames[i]);
    }
    return true;
}

HRESULT D3D12Device::CheckFeature(D3D12_FEATURE feature, void* data, UINT size) const
{
    // The runtime reports what the SDK this executable announces knows of (D3D12SDKVersion,
    // cmake/AirThirdParty.cmake), never capabilities a later runtime added.
#if AIR_D3D12_PREVIEW_SDK
    constexpr UINT kSdkVersion = D3D12_PREVIEW_SDK_VERSION;
#else
    constexpr UINT kSdkVersion = D3D12_SDK_VERSION;
#endif
    return mDevice16 ? mDevice16->CheckFeatureSupport1(feature, data, size, kSdkVersion)
                     : mDevice->CheckFeatureSupport(feature, data, size);
}

void D3D12Device::EnableInfoQueueCallback()
{
    // Clearing with a value that differs from the optimized clear value is legal and only slower.
    D3D12_MESSAGE_ID denied[] = {D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE};
    D3D12_INFO_QUEUE_FILTER filter = {};
    filter.DenyList.NumIDs = UINT(std::size(denied));
    filter.DenyList.pIDList = denied;
    mInfoQueue->PushStorageFilter(&filter);
    if (FAILED(mInfoQueue->RegisterMessageCallback(&InfoQueueCallback, D3D12_MESSAGE_CALLBACK_FLAG_NONE, this,
                                                   &mInfoQueueCookie)))
    {
        AIR_LOG(Warning, "D3D12", "ID3D12InfoQueue1 callbacks unavailable; validation errors only reach the debugger");
    }
}

bool D3D12Device::CreateRootSignature()
{
    D3D12_ROOT_PARAMETER1 constants = {};
    constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    constants.Constants.ShaderRegister = 0;
    constants.Constants.RegisterSpace = 0;
    constants.Constants.Num32BitValues = kRootConstantCount;
    constants.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    // s0 linear clamp, s1 point clamp, s2 linear wrap, s3 anisotropic wrap (16 taps: material textures filtered
    // over a pixel's footprint, given its texture-coordinate derivatives).
    constexpr u32 kSamplers = 4;
    D3D12_STATIC_SAMPLER_DESC samplers[kSamplers] = {};
    const D3D12_FILTER filters[kSamplers] = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_FILTER_MIN_MAG_MIP_POINT,
                                             D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_FILTER_ANISOTROPIC};
    for (u32 i = 0; i < kSamplers; ++i)
    {
        const D3D12_TEXTURE_ADDRESS_MODE mode =
            i >= 2 ? D3D12_TEXTURE_ADDRESS_MODE_WRAP : D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[i].Filter = filters[i];
        samplers[i].AddressU = samplers[i].AddressV = samplers[i].AddressW = mode;
        samplers[i].MaxAnisotropy = filters[i] == D3D12_FILTER_ANISOTROPIC ? 16u : 1u;
        samplers[i].MaxLOD = D3D12_FLOAT32_MAX;
        samplers[i].ShaderRegister = i;
        samplers[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }

    D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc = {};
    desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    desc.Desc_1_1.NumParameters = 1;
    desc.Desc_1_1.pParameters = &constants;
    desc.Desc_1_1.NumStaticSamplers = kSamplers;
    desc.Desc_1_1.pStaticSamplers = samplers;
    desc.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;

    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> error;
    if (FAILED(D3D12SerializeVersionedRootSignature(&desc, &blob, &error)))
    {
        AIR_LOG(Error, "D3D12", "root signature: {}",
                error ? static_cast<const char*>(error->GetBufferPointer()) : "unknown error");
        return false;
    }
    AIR_D3D12_CHECK(mDevice->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                 IID_PPV_ARGS(&mRootSignature)));
    SetName(mRootSignature.Get(), "Bindless Root Signature");
    mPipelineCache = std::make_unique<D3D12PipelineCache>(*mDevice.Get(), *mAdapter.Get(), *blob.Get());
    // Indirect dispatches change no root arguments: the signature needs no root signature.
    D3D12_INDIRECT_ARGUMENT_DESC dispatch = {};
    dispatch.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC signature = {};
    signature.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
    signature.NumArgumentDescs = 1;
    signature.pArgumentDescs = &dispatch;
    AIR_D3D12_CHECK(mDevice->CreateCommandSignature(&signature, nullptr, IID_PPV_ARGS(&mDispatchSignature)));
    return true;
}

bool D3D12Device::CreateDescriptorHeaps()
{
    D3D12_DESCRIPTOR_HEAP_DESC desc = {};
    desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    desc.NumDescriptors = kBindlessCapacity;
    desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    AIR_D3D12_CHECK(mDevice->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&mBindlessHeap)));
    SetName(mBindlessHeap.Get(), "Bindless Heap");

    desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    AIR_D3D12_CHECK(mDevice->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&mUavMirrorHeap)));

    D3D12_DESCRIPTOR_HEAP_DESC rtv = {};
    rtv.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    rtv.NumDescriptors = kRtvCapacity;
    AIR_D3D12_CHECK(mDevice->CreateDescriptorHeap(&rtv, IID_PPV_ARGS(&mRtvHeap)));

    D3D12_DESCRIPTOR_HEAP_DESC dsv = {};
    dsv.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    dsv.NumDescriptors = kDsvCapacity;
    AIR_D3D12_CHECK(mDevice->CreateDescriptorHeap(&dsv, IID_PPV_ARGS(&mDsvHeap)));

    mDescriptorSize = mDevice->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    mRtvDescriptorSize = mDevice->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    mDsvDescriptorSize = mDevice->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    return true;
}

void D3D12Device::QueryCapabilities()
{
    mCaps.bindless = true; // checked in CreateDeviceAndQueues

    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options5 = {};
    if (SUCCEEDED(CheckFeature(D3D12_FEATURE_D3D12_OPTIONS5, &options5, sizeof(options5))))
    {
        mCaps.rayTracing = options5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
        mCaps.rayTracingTier = u32(options5.RaytracingTier);
    }
    D3D12_FEATURE_DATA_SHADER_MODEL shaderModel = {D3D_HIGHEST_SHADER_MODEL}; // returns the highest supported
    if (SUCCEEDED(CheckFeature(D3D12_FEATURE_SHADER_MODEL, &shaderModel, sizeof(shaderModel))))
    {
        mCaps.shaderModel = u32(shaderModel.HighestShaderModel);
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS22 options22 = {};
    const bool serReorders = SUCCEEDED(CheckFeature(D3D12_FEATURE_D3D12_OPTIONS22, &options22, sizeof(options22))) &&
                             options22.ShaderExecutionReorderingActuallyReorders;
    mCaps.shaderExecutionReordering = mCaps.shaderModel >= u32(D3D_SHADER_MODEL_6_9) &&
                                      mCaps.rayTracingTier >= u32(D3D12_RAYTRACING_TIER_1_2) && serReorders;
#if AIR_D3D12_LINEAR_ALGEBRA
    // Thread-scope linear algebra as the neural network passes use it: float16 matrix x vector (also
    // transposed), float16 outer products accumulated into float32 matrices in a buffer.
    D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT linearAlgebra = {};
    if (mCaps.shaderModel >= u32(D3D_SHADER_MODEL_6_10) &&
        SUCCEEDED(CheckFeature(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &linearAlgebra, sizeof(linearAlgebra))) &&
        linearAlgebra.LinearAlgebraTier >= D3D12_LINEAR_ALGEBRA_TIER_1_0 && SUCCEEDED(mDevice.As(&mDevicePreview)))
    {
        auto query = [&](D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT& op)
        { return SUCCEEDED(CheckFeature(D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &op, sizeof(op))); };
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT multiply = {};
        multiply.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY;
        multiply.ThreadVectorMatrixMultiply.VectorInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        multiply.ThreadVectorMatrixMultiply.MatrixInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        multiply.ThreadVectorMatrixMultiply.BiasInputType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        multiply.ThreadVectorMatrixMultiply.VectorResultType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        const D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAGS needed =
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED |
            D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_TRANSPOSE;
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT outer = {};
        outer.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_OUTER_PRODUCT;
        outer.ThreadOuterProductSupport.InputComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16;
        outer.ThreadOuterProductSupport.ResultComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
        D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT accumulate = {};
        accumulate.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_ATOMIC_ACCUMULATE_STORE;
        accumulate.AccumulateStore.ComponentType = D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32;
        mCaps.linearAlgebra = query(multiply) &&
                              (multiply.ThreadVectorMatrixMultiply.SupportFlags & needed) == needed && query(outer) &&
                              outer.ThreadOuterProductSupport.Supported && query(accumulate) &&
                              accumulate.AccumulateStore.RWByteAddressBufferSupported;
    }
    if (!mCaps.linearAlgebra)
    {
        mDevicePreview.Reset();
    }
#endif
#if AIR_D3D12_CLUSTERS
    D3D12_FEATURE_DATA_D3D12_OPTIONS_RAYTRACING2 raytracing2 = {};
    mCaps.clusteredGeometry =
        mDesc.clusteredGeometry && mCaps.rayTracing &&
        SUCCEEDED(CheckFeature(D3D12_FEATURE_D3D12_OPTIONS_RAYTRACING2, &raytracing2, sizeof(raytracing2))) &&
        raytracing2.ClustersAndPTLASSupported && SUCCEEDED(mDevice.As(&mRaytracing2));
    if (!mCaps.clusteredGeometry)
    {
        mRaytracing2.Reset();
    }
#endif
    // Opacity micromaps came with ray tracing tier 1.2 (DXR 1.2).
    mCaps.opacityMicromaps = mDesc.opacityMicromaps && mCaps.rayTracingTier >= u32(D3D12_RAYTRACING_TIER_1_2);
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 options7 = {};
    if (SUCCEEDED(CheckFeature(D3D12_FEATURE_D3D12_OPTIONS7, &options7, sizeof(options7))))
    {
        mCaps.meshShaders = mDesc.meshShaders && options7.MeshShaderTier >= D3D12_MESH_SHADER_TIER_1;
    }
    if (mCaps.meshShaders)
    {
        // Indirect mesh dispatches change no root arguments either.
        D3D12_INDIRECT_ARGUMENT_DESC dispatchMesh = {};
        dispatchMesh.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
        D3D12_COMMAND_SIGNATURE_DESC signature = {};
        signature.ByteStride = sizeof(D3D12_DISPATCH_MESH_ARGUMENTS);
        signature.NumArgumentDescs = 1;
        signature.pArgumentDescs = &dispatchMesh;
        if (FAILED(mDevice->CreateCommandSignature(&signature, nullptr, IID_PPV_ARGS(&mDispatchMeshSignature))))
        {
            mCaps.meshShaders = false;
        }
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 options16 = {};
    if (SUCCEEDED(CheckFeature(D3D12_FEATURE_D3D12_OPTIONS16, &options16, sizeof(options16))))
    {
        mGpuUploadHeap = options16.GPUUploadHeapSupported != FALSE;
    }
    mCaps.rebar = mGpuUploadHeap;
    D3D12_FEATURE_DATA_TIGHT_ALIGNMENT tightAlignment = {};
    if (SUCCEEDED(CheckFeature(D3D12_FEATURE_D3D12_TIGHT_ALIGNMENT, &tightAlignment, sizeof(tightAlignment))))
    {
        mTightAlignment = mDesc.tightAlignment && tightAlignment.SupportTier >= D3D12_TIGHT_ALIGNMENT_TIER_1;
    }
    if (!mCaps.rayTracing)
    {
        AIR_LOG(Warning, "D3D12", "'{}' has no DXR 1.1 support; the path tracer will refuse to run", mCaps.adapterName);
    }
}

// ---------------------------------------------------------------------------
// Resources
// ---------------------------------------------------------------------------

D3D12_HEAP_TYPE D3D12Device::HeapTypeFor(MemoryLocation location) const
{
    switch (location)
    {
    case MemoryLocation::Upload: return D3D12_HEAP_TYPE_UPLOAD;
    case MemoryLocation::Readback: return D3D12_HEAP_TYPE_READBACK;
    case MemoryLocation::DeviceLocalHost: return mGpuUploadHeap ? D3D12_HEAP_TYPE_GPU_UPLOAD : D3D12_HEAP_TYPE_UPLOAD;
    default: return D3D12_HEAP_TYPE_DEFAULT;
    }
}

D3D12_RESOURCE_DESC D3D12Device::MakeBufferResourceDesc(const BufferDesc& desc) const
{
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = AlignUp(std::max<u64>(desc.size, 4), 256);
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (Any(desc.usage & (BufferUsage::UnorderedAccess | BufferUsage::AccelStructStorage)))
    {
        rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    if (mTightAlignment)
    {
        // Alignment is the floor the buffer's views need; without it the driver may go down to 8 bytes.
        rd.Flags |= D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT;
        rd.Alignment = kTightBufferAlignment;
    }
    return rd;
}

D3D12_RESOURCE_DESC D3D12Device::MakeTextureResourceDesc(const TextureDesc& desc) const
{
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = desc.dimension == TextureDimension::Tex3D ? D3D12_RESOURCE_DIMENSION_TEXTURE3D
                                                             : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = desc.width;
    rd.Height = desc.height;
    rd.DepthOrArraySize =
        u16(desc.dimension == TextureDimension::TexCube ? 6 * desc.depthOrArraySize : desc.depthOrArraySize);
    rd.MipLevels = u16(desc.mipLevels);
    rd.Format = ResourceFormat(desc);
    rd.SampleDesc.Count = desc.sampleCount;
    if (Any(desc.usage & TextureUsage::UnorderedAccess))
    {
        rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    if (Any(desc.usage & TextureUsage::RenderTarget))
    {
        rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    }
    if (Any(desc.usage & TextureUsage::DepthStencil))
    {
        rd.Flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if (!Any(desc.usage & TextureUsage::ShaderResource))
        {
            rd.Flags |= D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        }
    }
    if (mTightAlignment)
    {
        // Optional for textures: a driver that does not pack them reports the usual 64 KiB / 4 MiB.
        rd.Flags |= D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT;
    }
    else if (FitsSmallPlacement(desc))
    {
        // The driver may still refuse 4 KiB (it reports a larger alignment): then the default one.
        rd.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
        if (ResourceAllocationInfo(mDevice.Get(), rd).Alignment != D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT)
        {
            rd.Alignment = 0;
        }
    }
    return rd;
}

AllocationInfo D3D12Device::GetBufferAllocationInfo(const BufferDesc& desc)
{
    const D3D12_RESOURCE_DESC rd = MakeBufferResourceDesc(desc);
    if (!mTightAlignment)
    {
        return {AlignUp(rd.Width, kPlacementAlignment), kPlacementAlignment};
    }
    const D3D12_RESOURCE_ALLOCATION_INFO info = ResourceAllocationInfo(mDevice.Get(), rd);
    return {AlignUp(info.SizeInBytes, kTightBufferAlignment), std::max<u64>(info.Alignment, kTightBufferAlignment)};
}

AllocationInfo D3D12Device::GetTextureAllocationInfo(const TextureDesc& desc)
{
    const D3D12_RESOURCE_DESC rd = MakeTextureResourceDesc(desc);
    const D3D12_RESOURCE_ALLOCATION_INFO info = ResourceAllocationInfo(mDevice.Get(), rd);
    // 4 KiB for a small texture (FitsSmallPlacement), less with tight alignment.
    return {AlignUp(info.SizeInBytes, kTightBufferAlignment), std::max<u64>(info.Alignment, kTightBufferAlignment)};
}

std::optional<D3D12Device::PackedPoolKind> D3D12Device::PackedKind(const BufferDesc& desc) const
{
    // A stride that does not divide kPackedAlignment moves the start off it (AllocatePacked), where a
    // constant buffer view cannot be.
    const bool offAlignment = desc.stride != 0 && kPackedAlignment % desc.stride != 0;
    if (mTightAlignment ||
        AlignUp(desc.size + (offAlignment ? desc.stride : 0), kPackedAlignment) >= kPlacementAlignment ||
        (offAlignment && Any(desc.usage & BufferUsage::Constant)) ||
        Any(desc.usage & (BufferUsage::UnorderedAccess | BufferUsage::AccelStructStorage)))
    {
        return std::nullopt;
    }
    switch (desc.memory)
    {
    case MemoryLocation::Upload: return kPackedUpload;
    case MemoryLocation::Readback: return kPackedReadback;
    case MemoryLocation::DeviceLocalHost: return kPackedDeviceLocalHost;
    default: break;
    }
    return Any(desc.usage & BufferUsage::Immutable) ? std::optional(kPackedImmutable) : std::nullopt;
}

bool D3D12Device::ShouldPackAccelStruct(u64 size) const
{
    return !mTightAlignment && AlignUp(size, kPackedAlignment) < kPlacementAlignment;
}

std::optional<D3D12Device::PackedAllocation> D3D12Device::AllocatePacked(PackedPoolKind kind, u64 size, u32 stride,
                                                                         std::string_view name)
{
    // The first element boundary in a range one element longer.
    const u64 pad = stride != 0 && kPackedAlignment % stride != 0 ? stride : 0;
    PackedPool& pool = mPackedPools[kind];
    std::lock_guard lock(pool.mutex);
    auto place = [&](u32 index) -> std::optional<PackedAllocation>
    {
        PackedBlock& block = pool.blocks[index];
        const auto r = block.resource ? block.ranges->Allocate(size + pad, kPackedAlignment) : std::nullopt;
        if (!r)
        {
            return std::nullopt;
        }
        const u64 offset = pad ? (r->offset + stride - 1) / stride * stride : r->offset;
        PackedAllocation out;
        out.range = {u32(kind), index, r->node, offset};
        out.allocation = block.allocation;
        out.allocation.offset += offset;
        out.allocation.size = r->size - (offset - r->offset);
        out.allocation.mapped = block.mapped ? block.mapped + offset : nullptr;
        out.resource = block.resource;
        out.mapped = out.allocation.mapped;
        return out;
    };
    u32 live = 0;
    for (u32 i = 0; i < pool.blocks.size(); ++i)
    {
        if (auto out = place(i))
        {
            return out;
        }
        live += pool.blocks[i].resource ? 1 : 0;
    }

    static constexpr MemoryLocation kLocations[kPackedPoolCount] = {
        MemoryLocation::DeviceLocal, MemoryLocation::DeviceLocal, MemoryLocation::Upload, MemoryLocation::Readback,
        MemoryLocation::DeviceLocalHost};
    const MemoryLocation location = kLocations[kind];
    const bool accelStruct = kind == kPackedAccelStruct;
    const u64 blockSize = std::min(kPackedMaxBlockSize, kPackedFirstBlockSize << std::min(live, 8u));
    auto heap =
        mAllocator->Allocate({MemoryTypeKey(location, kPlacedCategory), location, blockSize, kPlacementAlignment});
    if (!heap)
    {
        AIR_LOG(Error, "D3D12", "out of {} memory for a block of small buffers ('{}')", ToString(location), name);
        return std::nullopt;
    }
    const D3D12_RESOURCE_DESC rd = MakeBufferResourceDesc(
        {.size = blockSize, .usage = accelStruct ? BufferUsage::AccelStructStorage : BufferUsage::None});
    const D3D12_RESOURCE_STATES initial =
        accelStruct ? D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE
                    : InitialBufferState(location, HeapTypeFor(location) == D3D12_HEAP_TYPE_UPLOAD);
    ComPtr<ID3D12Resource> shared;
    const HRESULT hr = mDevice->CreatePlacedResource(static_cast<ID3D12Heap*>(heap->nativeHeap), heap->offset, &rd,
                                                     initial, nullptr, IID_PPV_ARGS(&shared));
    if (FAILED(hr))
    {
        AIR_LOG(Error, "D3D12", "block of small buffers ('{}'): CreatePlacedResource failed: {}", name,
                HResultToString(hr));
        mAllocator->Free(*heap);
        return std::nullopt;
    }
    SetName(shared.Get(), accelStruct ? std::string("Packed acceleration structures")
                                      : std::format("Packed buffers ({})", ToString(location)));
    u8* mapped = nullptr;
    if (location != MemoryLocation::DeviceLocal)
    {
        void* pointer = nullptr;
        const D3D12_RANGE noRead = {0, 0};
        AIR_D3D12_CHECK(shared->Map(0, location == MemoryLocation::Readback ? nullptr : &noRead, &pointer));
        mapped = static_cast<u8*>(pointer);
    }
    u32 slot = 0;
    while (slot < pool.blocks.size() && pool.blocks[slot].resource)
    {
        ++slot;
    }
    if (slot == pool.blocks.size())
    {
        pool.blocks.emplace_back();
    }
    pool.blocks[slot] = {std::move(shared), *heap, std::make_unique<TlsfAllocator>(blockSize), mapped};
    return place(slot);
}

void D3D12Device::FreePacked(const PackedRange& range)
{
    PackedPool& pool = mPackedPools[range.pool];
    std::lock_guard lock(pool.mutex);
    PackedBlock& block = pool.blocks[range.block];
    block.ranges->Free(range.node);
    if (block.ranges->IsEmpty())
    {
        // Frees are deferred until the GPU is done with a range, so with the last one it is done
        // with the whole block.
        block.resource.Reset(); // unmaps a host visible one
        block.ranges.reset();
        block.mapped = nullptr;
        mAllocator->Free(block.allocation);
    }
}

BufferHandle D3D12Device::FinishBuffer(const BufferDesc& desc, const GpuAllocation& allocation, ID3D12Heap* heap,
                                       u64 offset, bool ownsAllocation)
{
    D3D12Buffer buffer;
    buffer.desc = desc;
    buffer.allocation = allocation;
    buffer.ownsAllocation = ownsAllocation;
    buffer.hostVisible = desc.memory != MemoryLocation::DeviceLocal;
    const D3D12_RESOURCE_DESC rd = MakeBufferResourceDesc(desc);
    const bool uploadLike = HeapTypeFor(desc.memory) == D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_STATES initial = InitialBufferState(desc.memory, uploadLike);
    if (Any(desc.usage & BufferUsage::AccelStructStorage))
    {
        initial = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    }
    const HRESULT hr =
        mDevice->CreatePlacedResource(heap, offset, &rd, initial, nullptr, IID_PPV_ARGS(&buffer.resource));
    if (FAILED(hr))
    {
        AIR_LOG(Error, "D3D12", "buffer '{}' ({} bytes): CreatePlacedResource failed: {}", desc.debugName, desc.size,
                HResultToString(hr));
        if (ownsAllocation)
        {
            mAllocator->Free(allocation);
        }
        return {};
    }
    SetName(buffer.resource.Get(), desc.debugName);
    buffer.address = buffer.resource->GetGPUVirtualAddress();
    if (buffer.hostVisible)
    {
        void* mapped = nullptr;
        const D3D12_RANGE noRead = {0, 0};
        AIR_D3D12_CHECK(buffer.resource->Map(0, desc.memory == MemoryLocation::Readback ? nullptr : &noRead, &mapped));
        buffer.mapped = static_cast<u8*>(mapped);
    }
    return mBuffers.Allocate(std::move(buffer));
}

BufferHandle D3D12Device::CreateBuffer(const BufferDesc& desc)
{
    AIR_CHECK(desc.size > 0, "buffer '{}' has zero size", desc.debugName);
    AIR_CHECK(!Any(desc.usage & BufferUsage::Immutable) ||
                  !Any(desc.usage & (BufferUsage::UnorderedAccess | BufferUsage::AccelStructStorage)),
              "buffer '{}': an Immutable buffer is not written on the GPU (UnorderedAccess / AccelStructStorage)",
              desc.debugName);
    if (const auto kind = PackedKind(desc))
    {
        auto packed = AllocatePacked(*kind, desc.size, desc.stride, desc.debugName);
        if (!packed)
        {
            return {};
        }
        D3D12Buffer buffer;
        buffer.desc = desc;
        buffer.ownsAllocation = false;
        buffer.hostVisible = desc.memory != MemoryLocation::DeviceLocal;
        buffer.packed = packed->range;
        buffer.allocation = packed->allocation;
        buffer.resource = std::move(packed->resource);
        buffer.mapped = packed->mapped;
        buffer.address = buffer.resource->GetGPUVirtualAddress() + buffer.packed.offset;
        return mBuffers.Allocate(std::move(buffer));
    }
    const AllocationInfo info = GetBufferAllocationInfo(desc);
    auto allocation =
        mAllocator->Allocate({MemoryTypeKey(desc.memory, kPlacedCategory), desc.memory, info.size, info.alignment});
    if (!allocation)
    {
        AIR_LOG(Error, "D3D12", "out of {} memory for buffer '{}' ({} bytes)", ToString(desc.memory), desc.debugName,
                desc.size);
        return {};
    }
    return FinishBuffer(desc, *allocation, static_cast<ID3D12Heap*>(allocation->nativeHeap), allocation->offset, true);
}

TextureHandle D3D12Device::FinishTexture(const TextureDesc& desc, const GpuAllocation& allocation, ID3D12Heap* heap,
                                         u64 offset, bool ownsAllocation)
{
    D3D12Texture texture;
    texture.desc = desc;
    texture.allocation = allocation;
    texture.ownsAllocation = ownsAllocation;
    texture.uavs.assign(desc.mipLevels, kInvalidBindless);
    if (Any(desc.usage & TextureUsage::DepthStencil))
    {
        texture.dsvs.assign(size_t(desc.depthOrArraySize) * 2, ~0u); // sized up front: views publish lock-free
    }
    const D3D12_RESOURCE_DESC rd = MakeTextureResourceDesc(desc);
    D3D12_CLEAR_VALUE clear = {};
    const D3D12_CLEAR_VALUE* clearPtr = nullptr;
    if (Any(desc.usage & TextureUsage::RenderTarget))
    {
        clear.Format = ToDxgi(desc.format);
        std::copy(std::begin(desc.clearColor), std::end(desc.clearColor), clear.Color);
        clearPtr = &clear;
    }
    else if (Any(desc.usage & TextureUsage::DepthStencil))
    {
        clear.Format = ToDxgi(desc.format);
        clear.DepthStencil.Depth = desc.clearColor[0];
        clearPtr = &clear;
    }
    const HRESULT hr = mDevice->CreatePlacedResource(heap, offset, &rd, D3D12_RESOURCE_STATE_COMMON, clearPtr,
                                                     IID_PPV_ARGS(&texture.resource));
    if (FAILED(hr))
    {
        AIR_LOG(Error, "D3D12", "texture '{}' ({}x{} {}): CreatePlacedResource failed: {}", desc.debugName, desc.width,
                desc.height, ToString(desc.format), HResultToString(hr));
        if (ownsAllocation)
        {
            mAllocator->Free(allocation);
        }
        return {};
    }
    SetName(texture.resource.Get(), desc.debugName);
    return mTextures.Allocate(std::move(texture));
}

TextureHandle D3D12Device::CreateTexture(const TextureDesc& desc)
{
    const AllocationInfo info = GetTextureAllocationInfo(desc);
    auto allocation = mAllocator->Allocate({MemoryTypeKey(MemoryLocation::DeviceLocal, kPlacedCategory),
                                            MemoryLocation::DeviceLocal, info.size, info.alignment});
    if (!allocation)
    {
        AIR_LOG(Error, "D3D12", "out of video memory for texture '{}'", desc.debugName);
        return {};
    }
    return FinishTexture(desc, *allocation, static_cast<ID3D12Heap*>(allocation->nativeHeap), allocation->offset, true);
}

TextureHandle D3D12Device::RegisterExternalTexture(ComPtr<ID3D12Resource> resource, const TextureDesc& desc)
{
    D3D12Texture texture;
    texture.desc = desc;
    texture.resource = std::move(resource);
    texture.ownsAllocation = false;
    texture.uavs.assign(desc.mipLevels, kInvalidBindless);
    SetName(texture.resource.Get(), desc.debugName);
    return mTextures.Allocate(std::move(texture));
}

void D3D12Device::DestroyBuffer(BufferHandle handle)
{
    mBuffers.Modify(handle, [](D3D12Buffer& r) { r.destroyed = true; });
    DeferDelete(
        [this, handle]
        {
            D3D12Buffer* buffer = mBuffers.Get(handle);
            AIR_CHECK(buffer, "DestroyBuffer on stale handle");
            ReleaseDescriptor(buffer->srv);
            ReleaseDescriptor(buffer->uav);
            ReleaseDescriptor(buffer->cbv);
            buffer->resource.Reset();
            if (buffer->packed.IsValid())
            {
                FreePacked(buffer->packed);
            }
            else if (buffer->ownsAllocation)
            {
                mAllocator->Free(buffer->allocation);
            }
            mBuffers.Free(handle);
        });
}

void D3D12Device::DestroyTexture(TextureHandle handle)
{
    mTextures.Modify(handle, [](D3D12Texture& r) { r.destroyed = true; });
    DeferDelete(
        [this, handle]
        {
            D3D12Texture* texture = mTextures.Get(handle);
            AIR_CHECK(texture, "DestroyTexture on stale handle");
            ReleaseDescriptor(texture->srv);
            for (BindlessIndex uav : texture->uavs)
            {
                ReleaseDescriptor(uav);
            }
            if (texture->rtv != ~0u)
            {
                mRtvs.Free(texture->rtv);
            }
            for (u32 dsv : texture->dsvs)
            {
                if (dsv != ~0u)
                {
                    mDsvs.Free(dsv);
                }
            }
            texture->resource.Reset();
            if (texture->ownsAllocation)
            {
                mAllocator->Free(texture->allocation);
            }
            mTextures.Free(handle);
        });
}

const BufferDesc* D3D12Device::GetBufferDesc(BufferHandle handle)
{
    D3D12Buffer* buffer = mBuffers.Get(handle);
    return buffer ? &buffer->desc : nullptr;
}

const TextureDesc* D3D12Device::GetTextureDesc(TextureHandle handle)
{
    D3D12Texture* texture = mTextures.Get(handle);
    return texture ? &texture->desc : nullptr;
}

void* D3D12Device::GetMappedPointer(BufferHandle handle)
{
    D3D12Buffer* buffer = mBuffers.Get(handle);
    return buffer ? buffer->mapped : nullptr;
}

HeapHandle D3D12Device::CreateHeap(u64 size, MemoryLocation location, std::string_view debugName)
{
    auto allocation = mAllocator->Allocate(
        {MemoryTypeKey(location, HeapCategory::Heap), location, size, kPlacementAlignment, /*forceDedicated*/ true});
    if (!allocation)
    {
        return {};
    }
    SetName(static_cast<ID3D12Heap*>(allocation->nativeHeap), debugName);
    return mHeaps.Allocate(D3D12Heap{*allocation, size, std::string(debugName)});
}

void D3D12Device::DestroyHeap(HeapHandle handle)
{
    mHeaps.Modify(handle, [](D3D12Heap& r) { r.destroyed = true; });
    DeferDelete(
        [this, handle]
        {
            D3D12Heap* heap = mHeaps.Get(handle);
            AIR_CHECK(heap, "DestroyHeap on stale handle");
            mAllocator->Free(heap->allocation);
            mHeaps.Free(handle);
        });
}

// ---------------------------------------------------------------------------
// Residency
// ---------------------------------------------------------------------------

// The residency fields of a heap change under mResidencyMutex (and the handle pool's lock, so that
// GetResourceList sees them); the allocator pages the native heap outside the pool's lock.
void D3D12Device::Evict(std::span<const HeapHandle> heaps)
{
    for (HeapHandle handle : heaps)
    {
        u64 request = 0;
        std::string name;
        {
            std::lock_guard lock(mResidencyMutex);
            const bool live = mHeaps.Modify(handle,
                                            [&](D3D12Heap& heap)
                                            {
                                                AIR_CHECK(!heap.destroyed, "Evict on destroyed heap '{}'", heap.name);
                                                if (heap.resident)
                                                {
                                                    heap.resident = false;
                                                    request = heap.evictRequest = ++mEvictRequests;
                                                    name = heap.name;
                                                }
                                            });
            AIR_CHECK(live, "Evict on stale heap handle");
        }
        if (request == 0)
        {
            continue;
        }
        if (CaptureEnabled())
        {
            std::lock_guard lock(mCaptureMutex);
            mCaptured.push_back(std::format("[Residency] Evict heap '{}'", name));
        }
        // Frames in flight may still use the heap: it is paged out once the GPU has finished them,
        // unless MakeResident() took it back meanwhile.
        DeferDelete(
            [this, handle, request]
            {
                std::lock_guard lock(mResidencyMutex);
                std::optional<GpuAllocation> allocation;
                mHeaps.Modify(handle,
                              [&](D3D12Heap& heap)
                              {
                                  if (!heap.resident && heap.evictRequest == request)
                                  {
                                      allocation = heap.allocation;
                                  }
                              });
                if (allocation)
                {
                    mAllocator->SetResident(*allocation, false);
                }
            });
    }
}

void D3D12Device::MakeResident(std::span<const HeapHandle> heaps)
{
    std::lock_guard lock(mResidencyMutex);
    for (HeapHandle handle : heaps)
    {
        std::optional<GpuAllocation> allocation;
        std::string name;
        const bool live =
            mHeaps.Modify(handle,
                          [&](D3D12Heap& heap)
                          {
                              AIR_CHECK(!heap.destroyed, "MakeResident on destroyed heap '{}'", heap.name);
                              if (!heap.resident)
                              {
                                  heap.resident = true;
                                  allocation = heap.allocation;
                                  name = heap.name;
                              }
                          });
        AIR_CHECK(live, "MakeResident on stale heap handle");
        if (!allocation)
        {
            continue;
        }
        if (CaptureEnabled())
        {
            std::lock_guard captureLock(mCaptureMutex);
            mCaptured.push_back(std::format("[Residency] MakeResident heap '{}'", name));
        }
        // A no-op while the page-out is still pending: the heap never left.
        mAllocator->SetResident(*allocation, true);
    }
}

bool D3D12Device::IsResident(HeapHandle handle)
{
    bool resident = false;
    mHeaps.Modify(handle, [&](D3D12Heap& heap) { resident = heap.resident; });
    return resident;
}

void D3D12Device::SetResidencyPriority(std::span<const HeapHandle> heaps, ResidencyPriority priority)
{
    const bool idle = priority == ResidencyPriority::Idle;
    for (HeapHandle handle : heaps)
    {
        ID3D12Pageable* object = nullptr;
        std::string name;
        const bool live =
            mHeaps.Modify(handle,
                          [&](D3D12Heap& heap)
                          {
                              AIR_CHECK(!heap.destroyed, "SetResidencyPriority on destroyed heap '{}'", heap.name);
                              if (heap.idle != idle)
                              {
                                  heap.idle = idle;
                                  object = static_cast<ID3D12Heap*>(heap.allocation.nativeHeap);
                                  name = heap.name;
                              }
                          });
        AIR_CHECK(live, "SetResidencyPriority on stale heap handle");
        if (!object)
        {
            continue;
        }
        if (CaptureEnabled())
        {
            std::lock_guard lock(mCaptureMutex);
            mCaptured.push_back(std::format("[Residency] Priority of heap '{}': {}", name, idle ? "idle" : "in use"));
        }
        SetPagePriority(object, idle);
    }
}

void D3D12Device::SetPagePriority(ID3D12Pageable* object, bool idle)
{
    // In use: high, so that the OS keeps the heaps the frames use in video memory when other processes
    // (graphics debuggers, IDEs) have filled it; otherwise new heaps may be placed in system memory and
    // every pass runs at PCIe bandwidth. Idle (kept for reuse): the first of ours it pages out instead.
    const D3D12_RESIDENCY_PRIORITY priority = idle ? D3D12_RESIDENCY_PRIORITY_MINIMUM : D3D12_RESIDENCY_PRIORITY_HIGH;
    const HRESULT hr = mDevice->SetResidencyPriority(1, &object, &priority);
    if (FAILED(hr))
    {
        AIR_LOG(Warning, "D3D12", "SetResidencyPriority failed: {}", HResultToString(hr));
    }
}

MemoryBudget D3D12Device::QueryVideoMemory(MemoryBudget* nonLocal) const
{
    MemoryBudget local;
    DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
    if (mAdapter3 && SUCCEEDED(mAdapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
    {
        local = {info.Budget, info.CurrentUsage};
        // The OS's budget does not shrink for what the other processes hold (a desktop's compositor, browsers), yet the
        // OS demotes our memory once the adapter is full (docs/architecture.md §4.5).
        if (mLocalSegments.count != 0)
        {
            local = local.BesideOtherProcesses(mLocalSegments.bytes, ResidentBytes(mAdapterLuid, mLocalSegments));
        }
        if (mDesc.videoMemoryBudget != 0)
        {
            local.budgetBytes = std::min<u64>(local.budgetBytes, mDesc.videoMemoryBudget);
        }
    }
    if (nonLocal && mAdapter3 &&
        SUCCEEDED(mAdapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info)))
    {
        *nonLocal = {info.Budget, info.CurrentUsage};
    }
    return local;
}

void D3D12Device::PageOut(ID3D12Pageable* object)
{
    const HRESULT hr = mDevice->Evict(1, &object);
    if (FAILED(hr))
    {
        AIR_LOG(Warning, "D3D12", "Evict failed: {}", HResultToString(hr));
    }
}

void D3D12Device::PageIn(ID3D12Pageable* object)
{
    if (!mDevice3)
    {
        const HRESULT hr = mDevice->MakeResident(1, &object); // blocks until resident
        if (FAILED(hr))
        {
            LogDeviceRemoved(hr, "MakeResident");
        }
        return;
    }
    u64 value = 0;
    {
        std::lock_guard lock(mPageInMutex);
        value = ++mPageInValue;
        // Over budget the OS pages other memory out (ours too, lowest priority first) to make room.
        const HRESULT hr =
            mDevice3->EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, 1, &object, mResidencyFence.Get(), value);
        if (FAILED(hr))
        {
            LogDeviceRemoved(hr, "EnqueueMakeResident");
            return;
        }
    }
    // Every queue's later work waits on the GPU for the page-in; the CPU goes on.
    for (Queue& queue : mQueues)
    {
        std::lock_guard lock(queue.mutex);
        queue.queue->Wait(mResidencyFence.Get(), value);
    }
}

TextureHandle D3D12Device::CreatePlacedTexture(const TextureDesc& desc, HeapHandle heapHandle, u64 offset)
{
    D3D12Heap* heap = mHeaps.Get(heapHandle);
    AIR_CHECK(heap, "CreatePlacedTexture: invalid heap");
    GpuAllocation allocation = heap->allocation;
    allocation.offset += offset;
    allocation.size = GetTextureAllocationInfo(desc).size;
    AIR_CHECK(offset + allocation.size <= heap->size, "placed texture '{}' overflows heap '{}'", desc.debugName,
              heap->name);
    return FinishTexture(desc, allocation, static_cast<ID3D12Heap*>(heap->allocation.nativeHeap),
                         heap->allocation.offset + offset, false);
}

BufferHandle D3D12Device::CreatePlacedBuffer(const BufferDesc& desc, HeapHandle heapHandle, u64 offset)
{
    D3D12Heap* heap = mHeaps.Get(heapHandle);
    AIR_CHECK(heap, "CreatePlacedBuffer: invalid heap");
    GpuAllocation allocation = heap->allocation;
    allocation.offset += offset;
    allocation.size = GetBufferAllocationInfo(desc).size;
    AIR_CHECK(offset + allocation.size <= heap->size, "placed buffer '{}' overflows heap '{}'", desc.debugName,
              heap->name);
    BufferDesc placed = desc;
    placed.memory = heap->allocation.location;
    return FinishBuffer(placed, allocation, static_cast<ID3D12Heap*>(heap->allocation.nativeHeap),
                        heap->allocation.offset + offset, false);
}

// ---------------------------------------------------------------------------
// Descriptors
// ---------------------------------------------------------------------------

BindlessIndex D3D12Device::AllocateDescriptor()
{
    const u32 index = mDescriptors.Allocate();
    AIR_CHECK(index != IndexAllocator::kNone, "bindless heap full ({} descriptors)", kBindlessCapacity);
    return index;
}

void D3D12Device::ReleaseDescriptor(BindlessIndex index)
{
    if (index != kInvalidBindless)
    {
        mDescriptors.Free(index);
    }
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12Device::CpuHandle(BindlessIndex index) const
{
    D3D12_CPU_DESCRIPTOR_HANDLE handle = CpuHeapStart(mBindlessHeap.Get());
    handle.ptr += SIZE_T(index) * mDescriptorSize;
    return handle;
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12Device::GetUavCpuMirror(BindlessIndex index) const
{
    D3D12_CPU_DESCRIPTOR_HANDLE handle = CpuHeapStart(mUavMirrorHeap.Get());
    handle.ptr += SIZE_T(index) * mDescriptorSize;
    return handle;
}

BindlessIndex D3D12Device::GetBindlessSRV(TextureHandle handle)
{
    D3D12Texture* t = mTextures.Get(handle);
    AIR_CHECK(t, "GetBindlessSRV: invalid texture");
    return LazyView(t->srv,
                    [&](BindlessIndex index)
                    {
                        D3D12_SHADER_RESOURCE_VIEW_DESC srv = {};
                        srv.Format = SrvFormat(t->desc.format);
                        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                        switch (t->desc.dimension)
                        {
                        case TextureDimension::Tex2D:
                            if (t->desc.depthOrArraySize > 1)
                            {
                                srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                                srv.Texture2DArray.MipLevels = t->desc.mipLevels;
                                srv.Texture2DArray.ArraySize = t->desc.depthOrArraySize;
                            }
                            else
                            {
                                srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                                srv.Texture2D.MipLevels = t->desc.mipLevels;
                            }
                            break;
                        case TextureDimension::Tex3D:
                            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                            srv.Texture3D.MipLevels = t->desc.mipLevels;
                            break;
                        case TextureDimension::TexCube:
                            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                            srv.TextureCube.MipLevels = t->desc.mipLevels;
                            break;
                        }
                        mDevice->CreateShaderResourceView(t->resource.Get(), &srv, CpuHandle(index));
                    });
}

BindlessIndex D3D12Device::GetBindlessUAV(TextureHandle handle, u32 mip)
{
    D3D12Texture* t = mTextures.Get(handle);
    AIR_CHECK(t, "GetBindlessUAV: invalid texture");
    AIR_CHECK(Any(t->desc.usage & TextureUsage::UnorderedAccess), "texture '{}' lacks UnorderedAccess usage",
              t->desc.debugName);
    AIR_CHECK(mip < t->desc.mipLevels, "texture '{}' has no mip {}", t->desc.debugName, mip);
    return LazyView(t->uavs[mip],
                    [&](BindlessIndex index)
                    {
                        D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {};
                        uav.Format = UavFormat(t->desc.format);
                        if (t->desc.dimension == TextureDimension::Tex3D)
                        {
                            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                            uav.Texture3D.MipSlice = mip;
                            uav.Texture3D.WSize = ~0u;
                        }
                        else if (t->desc.depthOrArraySize > 1 || t->desc.dimension == TextureDimension::TexCube)
                        {
                            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                            uav.Texture2DArray.MipSlice = mip;
                            uav.Texture2DArray.ArraySize = t->desc.dimension == TextureDimension::TexCube
                                                               ? 6 * t->desc.depthOrArraySize
                                                               : t->desc.depthOrArraySize;
                        }
                        else
                        {
                            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                            uav.Texture2D.MipSlice = mip;
                        }
                        mDevice->CreateUnorderedAccessView(t->resource.Get(), nullptr, &uav, CpuHandle(index));
                        mDevice->CreateUnorderedAccessView(t->resource.Get(), nullptr, &uav, GetUavCpuMirror(index));
                    });
}

BindlessIndex D3D12Device::GetBindlessSRV(BufferHandle handle)
{
    D3D12Buffer* b = mBuffers.Get(handle);
    AIR_CHECK(b, "GetBindlessSRV: invalid buffer");
    return LazyView(b->srv,
                    [&](BindlessIndex index)
                    {
                        D3D12_SHADER_RESOURCE_VIEW_DESC srv = {};
                        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                        if (b->desc.stride > 0)
                        {
                            srv.Format = DXGI_FORMAT_UNKNOWN;
                            srv.Buffer.FirstElement = b->packed.offset / b->desc.stride;
                            srv.Buffer.NumElements = UINT(b->desc.size / b->desc.stride);
                            srv.Buffer.StructureByteStride = b->desc.stride;
                        }
                        else
                        {
                            srv.Format = DXGI_FORMAT_R32_TYPELESS;
                            srv.Buffer.FirstElement = b->packed.offset / 4;
                            srv.Buffer.NumElements = UINT(AlignUp(b->desc.size, 4) / 4);
                            srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
                        }
                        mDevice->CreateShaderResourceView(b->resource.Get(), &srv, CpuHandle(index));
                    });
}

BindlessIndex D3D12Device::GetBindlessCBV(BufferHandle handle)
{
    D3D12Buffer* b = mBuffers.Get(handle);
    AIR_CHECK(b, "GetBindlessCBV: invalid buffer");
    AIR_CHECK(
        Any(b->desc.usage & BufferUsage::Constant) && b->desc.size % 256 == 0 && b->desc.size <= 65536,
        "buffer '{}' needs Constant usage and a size of a multiple of 256 up to 64 KiB for a constant buffer view",
        b->desc.debugName);
    return LazyView(b->cbv,
                    [&](BindlessIndex index)
                    {
                        D3D12_CONSTANT_BUFFER_VIEW_DESC cbv = {};
                        cbv.BufferLocation = b->address;
                        cbv.SizeInBytes = UINT(b->desc.size);
                        mDevice->CreateConstantBufferView(&cbv, CpuHandle(index));
                    });
}

BindlessIndex D3D12Device::GetBindlessUAV(BufferHandle handle)
{
    D3D12Buffer* b = mBuffers.Get(handle);
    AIR_CHECK(b, "GetBindlessUAV: invalid buffer");
    AIR_CHECK(Any(b->desc.usage & BufferUsage::UnorderedAccess), "buffer '{}' lacks UnorderedAccess usage",
              b->desc.debugName);
    return LazyView(b->uav,
                    [&](BindlessIndex index)
                    {
                        D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {};
                        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                        if (b->desc.stride > 0)
                        {
                            uav.Format = DXGI_FORMAT_UNKNOWN;
                            uav.Buffer.NumElements = UINT(b->desc.size / b->desc.stride);
                            uav.Buffer.StructureByteStride = b->desc.stride;
                        }
                        else
                        {
                            uav.Format = DXGI_FORMAT_R32_TYPELESS;
                            uav.Buffer.NumElements = UINT(AlignUp(b->desc.size, 4) / 4);
                            uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
                        }
                        mDevice->CreateUnorderedAccessView(b->resource.Get(), nullptr, &uav, CpuHandle(index));
                        mDevice->CreateUnorderedAccessView(b->resource.Get(), nullptr, &uav, GetUavCpuMirror(index));
                    });
}

BindlessIndex D3D12Device::AllocateBindlessSlot()
{
    return AllocateDescriptor();
}

void D3D12Device::FreeBindlessSlot(BindlessIndex index)
{
    DeferDelete([this, index] { ReleaseDescriptor(index); });
}

DescriptorHandles D3D12Device::GetBindlessDescriptor(BindlessIndex index)
{
    AIR_CHECK(index < kBindlessCapacity, "bindless index {} out of range", index);
    D3D12_GPU_DESCRIPTOR_HANDLE gpu = GpuHeapStart(mBindlessHeap.Get());
    gpu.ptr += u64(index) * mDescriptorSize;
    return {u64(CpuHandle(index).ptr), u64(gpu.ptr)};
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12Device::GetRtv(TextureHandle handle)
{
    D3D12Texture* t = mTextures.Get(handle);
    AIR_CHECK(t, "render target: invalid texture");
    AIR_CHECK(Any(t->desc.usage & TextureUsage::RenderTarget), "texture '{}' lacks RenderTarget usage",
              t->desc.debugName);
    const auto handleOf = [&](u32 index)
    {
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = CpuHeapStart(mRtvHeap.Get());
        cpu.ptr += SIZE_T(index) * mRtvDescriptorSize;
        return cpu;
    };
    // Lock-free like LazyView: the first view published wins.
    std::atomic_ref<u32> view(t->rtv);
    u32 index = view.load(std::memory_order_acquire);
    if (index == ~0u)
    {
        const u32 fresh = mRtvs.Allocate();
        AIR_CHECK(fresh != IndexAllocator::kNone, "RTV heap full ({} views)", kRtvCapacity);
        D3D12_RENDER_TARGET_VIEW_DESC rtv = {};
        rtv.Format = ToDxgi(t->desc.format);
        rtv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
        mDevice->CreateRenderTargetView(t->resource.Get(), &rtv, handleOf(fresh));
        if (view.compare_exchange_strong(index, fresh, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            index = fresh;
        }
        else
        {
            mRtvs.Free(fresh);
        }
    }
    return handleOf(index);
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12Device::GetDsv(TextureHandle handle, u32 layer, bool readOnly)
{
    D3D12Texture* t = mTextures.Get(handle);
    AIR_CHECK(t, "depth target: invalid texture");
    AIR_CHECK(Any(t->desc.usage & TextureUsage::DepthStencil) && layer < t->desc.depthOrArraySize,
              "texture '{}' has no depth target view {} (usage DepthStencil, {} layers)", t->desc.debugName, layer,
              t->desc.depthOrArraySize);
    const auto handleOf = [&](u32 index)
    {
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = CpuHeapStart(mDsvHeap.Get());
        cpu.ptr += SIZE_T(index) * mDsvDescriptorSize;
        return cpu;
    };
    std::atomic_ref<u32> view(t->dsvs[size_t(layer) * 2 + (readOnly ? 1 : 0)]);
    u32 index = view.load(std::memory_order_acquire);
    if (index == ~0u)
    {
        const u32 fresh = mDsvs.Allocate();
        AIR_CHECK(fresh != IndexAllocator::kNone, "DSV heap full ({} views)", kDsvCapacity);
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv = {};
        dsv.Format = ToDxgi(t->desc.format);
        dsv.Flags = readOnly ? D3D12_DSV_FLAG_READ_ONLY_DEPTH : D3D12_DSV_FLAG_NONE;
        if (t->desc.depthOrArraySize > 1)
        {
            dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
            dsv.Texture2DArray.FirstArraySlice = layer;
            dsv.Texture2DArray.ArraySize = 1;
        }
        else
        {
            dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        }
        mDevice->CreateDepthStencilView(t->resource.Get(), &dsv, handleOf(fresh));
        if (view.compare_exchange_strong(index, fresh, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            index = fresh;
        }
        else
        {
            mDsvs.Free(fresh);
        }
    }
    return handleOf(index);
}

// ---------------------------------------------------------------------------
// Interop
// ---------------------------------------------------------------------------

std::unique_ptr<Swapchain> D3D12Device::CreateSwapchain(const SwapchainDesc& desc)
{
    return CreateD3D12Swapchain(*this, desc);
}

void* D3D12Device::GetNativeObject(NativeObject object)
{
    switch (object)
    {
    case NativeObject::Device: return mDevice.Get();
    case NativeObject::Adapter: return mAdapter.Get();
    case NativeObject::GraphicsQueue: return mQueues[size_t(QueueType::Graphics)].queue.Get();
    case NativeObject::ResourceDescriptorHeap: return mBindlessHeap.Get();
    }
    return nullptr;
}

void* D3D12Device::GetNativeResource(TextureHandle handle)
{
    D3D12Texture* t = mTextures.Get(handle);
    return t ? t->resource.Get() : nullptr;
}

void* D3D12Device::GetNativeResource(BufferHandle handle)
{
    D3D12Buffer* b = mBuffers.Get(handle);
    AIR_CHECK(!b || !b->packed.IsValid(), "GetNativeResource: '{}' is packed into a shared buffer at offset {}",
              b->desc.debugName, b->packed.offset);
    return b ? b->resource.Get() : nullptr;
}

// ---------------------------------------------------------------------------
// Submission
// ---------------------------------------------------------------------------

std::unique_ptr<CommandList> D3D12Device::CreateCommandList(QueueType queue)
{
    return std::make_unique<D3D12CommandList>(*this, queue);
}

namespace
{
constexpr D3D12_COMMAND_LIST_TYPE kCommandListTypes[] = {D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                         D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY};

// A new slot of `pool` (the caller fills it); checks the pool's capacity.
template <typename T> u32 NewSlot(ObjectPool<T>& pool, QueueType type, const char* what)
{
    const u32 slot = pool.created.fetch_add(1, std::memory_order_relaxed);
    AIR_CHECK(slot < ObjectPool<T>::kCapacity, "more than {} {} on the {} queue", ObjectPool<T>::kCapacity, what,
              ToString(type));
    return slot;
}
} // namespace

std::unique_ptr<CommandAllocator> D3D12Device::AcquireAllocator(QueueType type)
{
    ObjectPool<CommandAllocator>& pool = mQueues[size_t(type)].allocators;
    u32 slot = pool.ready.Pop();
    if (slot == IndexStack::kNone)
    {
        // Move the released allocators the GPU is done with to `ready` (the others go back).
        const u64 completed = mQueues[size_t(type)].fence->GetCompletedValue();
        for (u32 index = pool.released.TakeAll(); index != IndexStack::kNone;)
        {
            const u32 next = pool.released.Next(index);
            (pool.slots[index]->fence <= completed ? pool.ready : pool.released).Push(index);
            index = next;
        }
        slot = pool.ready.Pop();
    }
    if (slot != IndexStack::kNone)
    {
        return std::move(pool.slots[slot]);
    }
    auto allocator = std::make_unique<CommandAllocator>();
    allocator->slot = NewSlot(pool, type, "command allocators in flight");
    AIR_D3D12_CHECK(
        mDevice->CreateCommandAllocator(kCommandListTypes[size_t(type)], IID_PPV_ARGS(&allocator->allocator)));
    return allocator;
}

std::unique_ptr<NativeCommandList> D3D12Device::AcquireList(QueueType type)
{
    ObjectPool<NativeCommandList>& pool = mQueues[size_t(type)].lists;
    if (const u32 slot = pool.ready.Pop(); slot != IndexStack::kNone)
    {
        return std::move(pool.slots[slot]);
    }
    auto list = std::make_unique<NativeCommandList>();
    list->slot = NewSlot(pool, type, "command lists recording at once");
    // Created closed: Begin() resets it onto its allocator.
    AIR_D3D12_CHECK(mDevice->CreateCommandList1(0, kCommandListTypes[size_t(type)], D3D12_COMMAND_LIST_FLAG_NONE,
                                                IID_PPV_ARGS(&list->list)));
    if (mCaps.meshShaders && type == QueueType::Graphics)
    {
        list->list.As(&list->list6);
    }
#if AIR_D3D12_LINEAR_ALGEBRA
    if (mCaps.linearAlgebra && type != QueueType::Copy)
    {
        list->list.As(&list->preview);
    }
#endif
#if AIR_D3D12_CLUSTERS
    if (mCaps.clusteredGeometry && type != QueueType::Copy)
    {
        list->list.As(&list->raytracing2);
    }
#endif
    return list;
}

u64 D3D12Device::GetMatrixSize(u32 rows, u32 columns, MatrixType type, MatrixLayout layout, u32 stride)
{
#if AIR_D3D12_LINEAR_ALGEBRA
    if (mDevicePreview)
    {
        D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO info = {};
        info.DestLayout = ToD3D12(layout);
        info.DestStride = stride;
        info.NumRows = rows;
        info.NumColumns = columns;
        info.DestDataType = ToD3D12(type);
        mDevicePreview->GetLinearAlgebraMatrixConversionDestinationInfo(&info);
        return info.DestSize;
    }
#endif
    return PackedMatrixSize(rows, columns, type, layout, stride);
}

void D3D12Device::ReleaseAllocator(QueueType type, std::unique_ptr<CommandAllocator> allocator)
{
    ObjectPool<CommandAllocator>& pool = mQueues[size_t(type)].allocators;
    const u32 slot = allocator->slot;
    pool.slots[slot] = std::move(allocator); // the slot is ours until its index is pushed
    pool.released.Push(slot);
}

void D3D12Device::ReleaseList(QueueType type, std::unique_ptr<NativeCommandList> list)
{
    ObjectPool<NativeCommandList>& pool = mQueues[size_t(type)].lists;
    const u32 slot = list->slot;
    pool.slots[slot] = std::move(list);
    pool.ready.Push(slot); // a submitted list may be reset at once
}

u64 D3D12Device::Submit(QueueType type, std::span<CommandList* const> lists)
{
    Queue& queue = mQueues[size_t(type)];
    // Lists of the calling thread, kept from submission to submission (Submit is thread-safe: a thread's
    // own, no lock): a steady frame submits without allocating.
    thread_local std::vector<D3D12CommandList::Recording> recordings;
    thread_local std::vector<ID3D12CommandList*> native;
    thread_local std::vector<std::string_view> passes;
    recordings.clear();
    native.clear();
    passes.clear();
    std::vector<std::string> captured;
    for (CommandList* list : lists)
    {
        AIR_CHECK(list->GetQueueType() == type, "command list submitted to the wrong queue");
        auto* d3dList = static_cast<D3D12CommandList*>(list);
        recordings.push_back(d3dList->DetachRecording());
        AIR_CHECK(recordings.back().list, "Submit: command list was not recorded (Begin/End)");
        native.push_back(recordings.back().list->list.Get());
        if (TimestampFrame* timestamps = d3dList->Timestamps())
        {
            AppendTimestampScopes(timestamps, d3dList->TimestampScopes(), type);
        }
        static constexpr const char* kQueueNames[] = {"Graphics", "Compute", "Copy"};
        for (std::string& line : d3dList->Captured())
        {
            captured.push_back(std::format("[{}] {}", kQueueNames[size_t(type)], line));
        }
        d3dList->Captured().clear();
        // The list's passes, in its pooled object until ReleaseList below.
        const NativeCommandList& recorded = *recordings.back().list;
        u32 begin = 0;
        for (const u32 end : recorded.passEnds)
        {
            passes.push_back(std::string_view(recorded.passNames).substr(begin, end - begin));
            begin = end;
        }
    }

    u64 value = 0;
    HRESULT hr = S_OK;
    {
        std::lock_guard lock(queue.mutex);
        queue.queue->ExecuteCommandLists(UINT(native.size()), native.data());
        value = ++queue.lastSignaled;
        hr = queue.queue->Signal(queue.fence.Get(), value);
        mCrashContext.RecordSubmission(type, value, mFrameIndex.load(), passes);
    }
    if (FAILED(hr))
    {
        LogDeviceRemoved(hr, "Signal");
    }
    // The list objects may record again at once; their allocators once the GPU passed `value`.
    for (D3D12CommandList::Recording& recording : recordings)
    {
        ReleaseList(type, std::move(recording.list));
        recording.allocator->fence = value;
        ReleaseAllocator(type, std::move(recording.allocator));
    }
    if (!captured.empty() && CaptureEnabled())
    {
        std::lock_guard lock(mCaptureMutex);
        for (std::string& line : captured)
        {
            mCaptured.push_back(std::move(line));
        }
    }
    return value;
}

void D3D12Device::QueueWait(QueueType waiter, QueueType signaler, u64 value)
{
    Queue& queue = mQueues[size_t(waiter)];
    HRESULT hr = S_OK;
    {
        std::lock_guard lock(queue.mutex); // ordered with this queue's submissions
        hr = queue.queue->Wait(mQueues[size_t(signaler)].fence.Get(), value);
        mCrashContext.RecordWait(waiter, signaler, value);
    }
    if (FAILED(hr))
    {
        LogDeviceRemoved(hr, "Wait");
    }
    if (CaptureEnabled())
    {
        std::lock_guard lock(mCaptureMutex);
        mCaptured.push_back(std::format("[{}] Wait {} fence {}", ToString(waiter), ToString(signaler), value));
    }
}

bool D3D12Device::IsFenceComplete(QueueType type, u64 value)
{
    const u64 completed = mQueues[size_t(type)].fence->GetCompletedValue();
    mCrashContext.RecordCompleted(type, completed);
    return completed >= value;
}

void D3D12Device::WaitForFence(QueueType type, u64 value)
{
    if (IsFenceComplete(type, value))
    {
        return;
    }
    // A null event blocks until the fence reaches the value.
    const HRESULT hr = mQueues[size_t(type)].fence->SetEventOnCompletion(value, nullptr);
    if (FAILED(hr))
    {
        LogDeviceRemoved(hr, "WaitForFence");
        return;
    }
    mCrashContext.RecordCompleted(type, value);
}

void D3D12Device::WaitIdle()
{
    for (size_t i = 0; i < size_t(QueueType::Count); ++i)
    {
        Queue& queue = mQueues[i];
        u64 value = 0;
        {
            std::lock_guard lock(queue.mutex);
            value = ++queue.lastSignaled;
            queue.queue->Signal(queue.fence.Get(), value);
        }
        WaitForFence(QueueType(i), value);
    }
    std::deque<FrameRecord> retired;
    {
        std::lock_guard lock(mDeferredMutex);
        retired.swap(mPendingFrames);
    }
    for (const FrameRecord& record : retired)
    {
        ReadTimestamps(record.frame);
    }
    FlushDeferredDeletes(~0ull);
}

// ---------------------------------------------------------------------------
// Frames and deferred deletion
// ---------------------------------------------------------------------------

void D3D12Device::BeginFrame()
{
    RetireCompletedFrames(/*waitForOldest*/ true);
}

void D3D12Device::EndFrame()
{
    FrameRecord record;
    record.frame = mFrameIndex.load();
    for (size_t i = 0; i < size_t(QueueType::Count); ++i)
    {
        std::lock_guard lock(mQueues[i].mutex);
        record.fences[i] = mQueues[i].lastSignaled;
    }
    // The copy queue streams across frames (renderer::UploadQueue): frame pacing does not wait for it, and
    // whoever submits copies keeps their resources alive until they are done.
    record.fences[size_t(QueueType::Copy)] = 0;
    {
        std::lock_guard lock(mDeferredMutex);
        mPendingFrames.push_back(record);
    }
    mFrameIndex.fetch_add(1);
    RetireCompletedFrames(/*waitForOldest*/ false);
    // The budget once per frame (a cheap kernel query): the memory kept for reuse follows it. The
    // allocator pages out and releases the empty blocks its pools keep.
    const MemoryBudget vram = QueryVideoMemory();
    mVideoMemoryBudget.store(vram.budgetBytes, std::memory_order_relaxed);
    mVideoMemoryUsage.store(vram.usageBytes, std::memory_order_relaxed);
    mAllocator->Tick(vram.Pressure());
}

void D3D12Device::RetireCompletedFrames(bool waitForOldest)
{
    for (;;)
    {
        FrameRecord record;
        bool mustWait = false;
        {
            std::lock_guard lock(mDeferredMutex);
            if (mPendingFrames.empty())
            {
                return;
            }
            record = mPendingFrames.front();
            mustWait = waitForOldest && mPendingFrames.size() >= mDesc.framesInFlight;
        }
        bool complete = true;
        for (size_t i = 0; i < size_t(QueueType::Count); ++i)
        {
            if (mustWait)
            {
                WaitForFence(QueueType(i), record.fences[i]);
            }
            else if (!IsFenceComplete(QueueType(i), record.fences[i]))
            {
                complete = false;
            }
        }
        if (!complete)
        {
            return;
        }
        {
            std::lock_guard lock(mDeferredMutex);
            if (mPendingFrames.empty() || mPendingFrames.front().frame != record.frame)
            {
                continue; // retired concurrently (WaitIdle)
            }
            mPendingFrames.pop_front();
        }
        ReadTimestamps(record.frame);
        FlushDeferredDeletes(record.frame);
    }
}

void D3D12Device::DeferDelete(std::function<void()> fn)
{
    auto* node = new DeferredNode;
    node->frame = mFrameIndex.load();
    node->fn = std::move(fn);
    mDeferredIncoming.Push(node); // lock-free: any thread destroys resources
}

void D3D12Device::FlushDeferredDeletes(u64 completedFrame)
{
    std::vector<std::function<void()>> ready;
    {
        std::lock_guard lock(mDeferredMutex);
        // Take over what was pushed since the last flush, oldest first.
        const size_t first = mDeferred.size();
        for (DeferredNode* node = mDeferredIncoming.TakeAll(); node;)
        {
            DeferredNode* next = node->next;
            mDeferred.push_back({node->frame, std::move(node->fn)});
            delete node;
            node = next;
        }
        std::reverse(mDeferred.begin() + std::ptrdiff_t(first), mDeferred.end());
        auto it = std::stable_partition(mDeferred.begin(), mDeferred.end(),
                                        [&](const DeferredDelete& d) { return d.frame > completedFrame; });
        for (auto r = it; r != mDeferred.end(); ++r)
        {
            ready.push_back(std::move(r->fn));
        }
        mDeferred.erase(it, mDeferred.end());
    }
    for (auto& fn : ready)
    {
        fn();
    }
}

// ---------------------------------------------------------------------------
// GPU profiling
// ---------------------------------------------------------------------------

void D3D12Device::SetGpuProfiling(bool enabled)
{
    mProfiling.store(enabled);
}

TimestampFrame* D3D12Device::CurrentTimestampFrame()
{
    if (!mProfiling.load(std::memory_order_relaxed))
    {
        return nullptr;
    }
    const u64 frame = mFrameIndex.load();
    TimestampFrame* slot = mTimestampFrames[frame % mTimestampFrames.size()].get();
    std::lock_guard lock(slot->mutex);
    if (slot->frame != frame)
    {
        slot->frame = frame;
        slot->scopes.clear();
        for (TimestampQueries& queries : slot->queues)
        {
            queries.next.store(0);
        }
    }
    return slot;
}

void D3D12Device::AppendTimestampScopes(TimestampFrame* frame, std::vector<TimestampScope>& scopes, QueueType queue)
{
    std::lock_guard lock(frame->mutex);
    for (TimestampScope& scope : scopes)
    {
        scope.queue = queue;
        frame->scopes.push_back(std::move(scope));
    }
    scopes.clear();
}

void D3D12Device::ReadTimestamps(u64 frame)
{
    TimestampFrame* slot = mTimestampFrames[frame % mTimestampFrames.size()].get();
    GpuFrameTimings timings;
    {
        std::lock_guard lock(slot->mutex);
        if (slot->frame != frame || slot->scopes.empty())
        {
            return;
        }
        // Every queue counts its own ticks. A fresh calibration maps each onto the CPU clock, so scopes
        // on different queues share one timeline and async overlap shows.
        double msPerTick[size_t(QueueType::Count)] = {};
        double offsetMs[size_t(QueueType::Count)] = {}; // CPU time of tick 0
        LARGE_INTEGER cpuFrequency = {};
        QueryPerformanceFrequency(&cpuFrequency);
        for (size_t q = 0; q < size_t(QueueType::Count); ++q)
        {
            UINT64 frequency = 0;
            UINT64 gpu = 0;
            UINT64 cpu = 0;
            ID3D12CommandQueue* queue = mQueues[q].queue.Get();
            if (queue && SUCCEEDED(queue->GetTimestampFrequency(&frequency)) && frequency &&
                SUCCEEDED(queue->GetClockCalibration(&gpu, &cpu)))
            {
                msPerTick[q] = 1000.0 / double(frequency);
                offsetMs[q] = double(cpu) * 1000.0 / double(cpuFrequency.QuadPart) - double(gpu) * msPerTick[q];
            }
            else
            {
                msPerTick[q] = 1.0 / mTimestampFrequency;
            }
        }
        auto toMs = [&](const TimestampScope& scope, u64 ticks)
        { return offsetMs[size_t(scope.queue)] + double(ticks) * msPerTick[size_t(scope.queue)]; };
        auto ticks = [&](const TimestampScope& scope, u32 index)
        { return slot->queues[size_t(scope.queue)].mapped[index]; };
        double first = 1e300;
        double last = -1e300;
        for (const TimestampScope& scope : slot->scopes)
        {
            first = std::min(first, toMs(scope, ticks(scope, scope.begin)));
            last = std::max(last, toMs(scope, ticks(scope, scope.end)));
        }
        timings.frameIndex = frame;
        timings.frameMs = last - first;
        for (const TimestampScope& scope : slot->scopes)
        {
            const u64 begin = ticks(scope, scope.begin);
            const u64 end = std::max(begin, ticks(scope, scope.end));
            timings.scopes.push_back({scope.name, scope.queue, scope.depth, toMs(scope, begin) - first,
                                      double(end - begin) * msPerTick[size_t(scope.queue)]});
        }
        slot->scopes.clear();
        slot->frame = ~0ull;
    }
    // Scopes close inner-first; present them in start order (parents before children).
    std::stable_sort(timings.scopes.begin(), timings.scopes.end(), [](const GpuTimingScope& a, const GpuTimingScope& b)
                     { return a.beginMs < b.beginMs || (a.beginMs == b.beginMs && a.depth < b.depth); });
    timings.busyMs = ComputeBusyMs(timings.scopes);
    std::lock_guard lock(mTimingsMutex);
    mLastTimings = std::move(timings);
}

GpuFrameTimings D3D12Device::GetGpuTimings()
{
    std::lock_guard lock(mTimingsMutex);
    return mLastTimings;
}

// ---------------------------------------------------------------------------
// Statistics, capture, diagnostics
// ---------------------------------------------------------------------------

MemoryStats D3D12Device::GetMemoryStats()
{
    MemoryStats stats;
    for (u32 i = 0; i < u32(MemoryLocation::Count); ++i)
    {
        stats.perLocation[i] = mAllocator->GetStats(MemoryLocation(i));
    }
    stats.pools = mAllocator->GetPoolStats();
    stats.local = QueryVideoMemory(&stats.nonLocal);
    stats.liveBuffers = mBuffers.LiveCount();
    stats.liveTextures = mTextures.LiveCount();
    stats.liveAccelStructs = mAccelStructs.LiveCount();
    stats.livePipelines = mPipelines.LiveCount();
    mAccelStructs.ForEach([&](AccelStructHandle, const D3D12AccelStruct& as)
                          { stats.accelStructBytes += as.allocation.size; });
    stats.bindlessDescriptors = mDescriptors.InUse();
    for (const Queue& queue : mQueues)
    {
        stats.commandAllocators += queue.allocators.created.load(std::memory_order_relaxed);
        stats.commandLists += queue.lists.created.load(std::memory_order_relaxed);
    }
    return stats;
}

std::vector<ResourceInfo> D3D12Device::GetResourceList()
{
    std::vector<ResourceInfo> list;
    auto heapId = [](const GpuAllocation& allocation) { return reinterpret_cast<u64>(allocation.nativeHeap); };
    mBuffers.ForEach(
        [&](BufferHandle, const D3D12Buffer& b)
        {
            if (b.destroyed)
            {
                return;
            }
            list.push_back({ResourceInfo::Kind::Buffer, b.desc.debugName, b.allocation.size, b.desc.memory,
                            !b.ownsAllocation && !b.packed.IsValid(), heapId(b.allocation), b.allocation.offset});
        });
    mTextures.ForEach(
        [&](TextureHandle, const D3D12Texture& t)
        {
            if (t.destroyed)
            {
                return;
            }
            list.push_back({ResourceInfo::Kind::Texture, t.desc.debugName, t.allocation.size,
                            MemoryLocation::DeviceLocal, !t.ownsAllocation && t.allocation.IsValid(),
                            heapId(t.allocation), t.allocation.offset});
        });
    mHeaps.ForEach(
        [&](HeapHandle, const D3D12Heap& h)
        {
            if (h.destroyed)
            {
                return;
            }
            list.push_back({ResourceInfo::Kind::Heap, h.name, h.size, h.allocation.location, false,
                            heapId(h.allocation), h.allocation.offset, h.resident});
        });
    mAccelStructs.ForEach(
        [&](AccelStructHandle, const D3D12AccelStruct& as)
        {
            if (as.destroyed)
            {
                return;
            }
            list.push_back({ResourceInfo::Kind::AccelStruct, as.isTlas ? as.tlas.debugName : as.blas.debugName,
                            as.allocation.size, MemoryLocation::DeviceLocal, false, heapId(as.allocation),
                            as.allocation.offset});
        });
    return list;
}

void D3D12Device::SetCommandCapture(bool enabled)
{
    mCapture.store(enabled);
}

std::vector<std::string> D3D12Device::TakeCapturedCommands()
{
    std::lock_guard lock(mCaptureMutex);
    return std::exchange(mCaptured, {});
}

bool D3D12Device::CanCaptureGpuFrames() const
{
    return AIR_WITH_PIX && GetModuleHandleW(L"WinPixGpuCapturer.dll") != nullptr;
}

bool D3D12Device::CaptureGpuFrames(const std::filesystem::path& path, u32 frames)
{
#if AIR_WITH_PIX
    if (!CanCaptureGpuFrames())
    {
        return false;
    }
    const HRESULT hr = PIXGpuCaptureNextFrames(path.c_str(), frames);
    if (FAILED(hr))
    {
        AIR_LOG(Error, "D3D12", "PIXGpuCaptureNextFrames failed (0x{:08X})", u32(hr));
    }
    return SUCCEEDED(hr);
#else
    (void)path;
    (void)frames;
    return false;
#endif
}

void D3D12Device::ReportValidation(std::string message)
{
    AIR_LOG(Error, "D3D12", "{}", message);
    std::lock_guard lock(mCaptureMutex);
    mCaptured.push_back(std::move(message));
}

void D3D12Device::LogDeviceRemoved(HRESULT hr, std::string_view where)
{
    if (mLost.exchange(true))
    {
        return; // reported (and its crash dump waited for) by the first call that saw it
    }
    const HRESULT reason = mDevice->GetDeviceRemovedReason();
    const D3D12_DEVICE_ERROR_CODE error = mDumpFile ? mDumpFile->GetDeviceErrorCode() : D3D12_DEVICE_ERROR_NONE;
    std::string text = HResultToString(FAILED(reason) ? reason : hr);
    if (error != D3D12_DEVICE_ERROR_NONE)
    {
        text += std::format(", device error: {}", DeviceErrorName(error));
    }
    {
        std::lock_guard lock(mLostMutex);
        mLostReason = text;
        mLostError = error;
    }
    AIR_LOG(Error, "D3D12", "device lost: {} failed with {}; {}", where, HResultToString(hr), text);
    for (const std::string& line : mCrashContext.DescribeInFlight())
    {
        AIR_LOG(Error, "D3D12", "  in flight: {}", line);
    }
    ComPtr<ID3D12DeviceRemovedExtendedData1> dred;
    if (SUCCEEDED(mDevice.As(&dred)))
    {
        D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 breadcrumbs = {};
        if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput1(&breadcrumbs)))
        {
            for (const D3D12_AUTO_BREADCRUMB_NODE1* node = breadcrumbs.pHeadAutoBreadcrumbNode; node;
                 node = node->pNext)
            {
                const u32 done = node->pLastBreadcrumbValue ? *node->pLastBreadcrumbValue : 0;
                if (done < node->BreadcrumbCount)
                {
                    AIR_LOG(Error, "D3D12", "  unfinished: list '{}' on queue '{}', {} of {} operations completed",
                            node->pCommandListDebugNameA ? node->pCommandListDebugNameA : "?",
                            node->pCommandQueueDebugNameA ? node->pCommandQueueDebugNameA : "?", done,
                            node->BreadcrumbCount);
                }
            }
        }
        D3D12_DRED_PAGE_FAULT_OUTPUT1 pageFault = {};
        if (SUCCEEDED(dred->GetPageFaultAllocationOutput1(&pageFault)) && pageFault.PageFaultVA)
        {
            AIR_LOG(Error, "D3D12", "  page fault at GPU VA 0x{:X}", u64(pageFault.PageFaultVA));
        }
    }
    if (mDesc.crashDumps == CrashDumps::Off || !mCaps.crashDumps)
    {
        return;
    }
    const std::filesystem::path dump = WaitForCrashDump(error != D3D12_DEVICE_ERROR_NONE);
    if (dump.empty())
    {
        AIR_LOG(Warning, "D3D12", "  no crash dump was written");
    }
    else
    {
        AIR_LOG(Error, "D3D12", "  crash dump: {} (read it with: python3 tools/air.py dxdmp \"{}\")", dump.string(),
                dump.string());
    }
}

void D3D12Device::SetCrashContext(const std::string& key, json::Value value)
{
    mCrashContext.Set(key, std::move(value));
}

json::Value D3D12Device::DescribeCrashContext()
{
    return json::Parse(mCrashContext.Serialize()).value_or(json::Value()); // as a crash dump carries it
}

DeviceLost D3D12Device::GetDeviceLost()
{
    if (!mLost.load())
    {
        const HRESULT reason = mDevice->GetDeviceRemovedReason();
        if (SUCCEEDED(reason))
        {
            return {};
        }
        LogDeviceRemoved(reason, "GetDeviceRemovedReason");
    }
    DeviceLost lost;
    lost.lost = true;
    D3D12_DEVICE_ERROR_CODE error = D3D12_DEVICE_ERROR_NONE;
    {
        std::lock_guard lock(mLostMutex);
        lost.reason = mLostReason;
        error = mLostError;
    }
    if (lost.reason.empty()) // another thread is reporting it right now
    {
        lost.reason = HResultToString(mDevice->GetDeviceRemovedReason());
    }
    if (mDesc.crashDumps != CrashDumps::Off && mCaps.crashDumps)
    {
        lost.crashDump = WaitForCrashDump(error != D3D12_DEVICE_ERROR_NONE); // returns at once once written
    }
    return lost;
}

} // namespace air::rhi::d3d12
