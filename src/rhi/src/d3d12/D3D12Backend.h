#pragma once

// Direct3D 12 backend internals, shared by the files in src/rhi/src/d3d12/. Not a public header.
//
//   D3D12Device.cpp        adapter / device / queues / memory / resources / descriptors / frames
//   D3D12CommandList.cpp   command recording and barrier translation
//   D3D12RayTracing.cpp    acceleration structures, ray tracing state objects, shader tables
//   D3D12PipelineCache.cpp pipelines kept in memory and, as the driver compiled them, on disk
//   D3D12Swapchain.cpp     DXGI flip-model swapchain
//   D3D12CrashDumps.cpp    GPU crash dumps (DirectX dump files) and what they carry of ours
//
// Design:
//   * Requires an SM 6.6 + resource binding tier 3 GPU (bindless via ResourceDescriptorHeap) and
//     reports ray tracing when DXR 1.1 is available.
//   * One global root signature for compute and ray tracing: 32 root constants at b0 (push
//     constants) plus static samplers s0..s2; every resource is a bindless descriptor index.
//   * Memory comes from GpuMemoryAllocator: ID3D12Heap blocks per (heap type, tier-1 category),
//     sub-allocated with TLSF; every resource is a placed resource.
//   * Residency: video memory heaps get a high residency priority. A pool's spare empty heap and
//     the heaps the application calls Evict() on are paged out (ID3D12Device::Evict, once the GPU is
//     done with them) and paged back in with EnqueueMakeResident, which every queue waits for.
//   * Barriers use the legacy ResourceBarrier API. Host visible buffers keep their fixed heap state
//     (GENERIC_READ / COPY_DEST) and never get barriers.
//   * Small resources: with tight alignment (D3D12_TIGHT_ALIGNMENT_TIER_1) every resource takes about
//     its own size in a heap. Without it a placed buffer takes 64 KiB, so small buffers that need no
//     state of their own are packed into shared buffers instead (PackedPool): Immutable device-local
//     buffers, host visible buffers (their heap's fixed state) and acceleration structures (fixed
//     state, UAV barriers on the shared buffer). A packed Immutable buffer never gets barriers: it
//     is only written on the copy queue, and buffers are promoted from COMMON to the read states
//     they are used in and decay back after every ExecuteCommandLists. Small textures that are no
//     render target or depth buffer are placed at 4 KiB (D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT).
//   * The debug layer reports errors through ID3D12InfoQueue1; they become "VALIDATION:" lines in
//     the captured command stream, exactly like the Null backend's own checks.
//   * A lost device is reported once (LogDeviceRemoved): the reason, the passes still in flight
//     (CrashContext), DRED's breadcrumbs, and the crash dump the runtime writes, which it waits for.

#include "../Backends.h"
#include "../CrashContext.h"
#include "../PipelineTasks.h"

#include "air/core/HandlePool.h"
#include "air/core/LockFree.h"

#include <windows.h>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#ifndef AIR_WITH_PIX
#define AIR_WITH_PIX 0 // WinPixEventRuntime (cmake/AirThirdParty.cmake: air_pix)
#endif
#if AIR_WITH_PIX
#include <WinPixEventRuntime/pix3.h> // after d3d12.h: its events on command lists
#endif

#include <atomic>
#include <deque>
#include <filesystem>
#include <format>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace air::rhi::d3d12
{

using Microsoft::WRL::ComPtr;

constexpr u32 kRootConstantCount = 32; // 128 bytes of push constants
constexpr u32 kBindlessCapacity = 1u << 18;
constexpr u32 kRtvCapacity = 1024;
constexpr u32 kDsvCapacity = 256;
constexpr u64 kPlacementAlignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
// With tight alignment a placed buffer may start at any multiple of this (the constant buffer
// view's alignment, which also covers raw views and acceleration structures).
constexpr u64 kTightBufferAlignment = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;
constexpr u32 kMaxTimestampsPerFrame = 8192;
constexpr u32 kTimestampBlock = 64; // timestamps a command list reserves at a time

// D3D12 methods that return structs have a different C++ ABI outside MSVC (MinGW): these wrappers
// call the right variant.
inline D3D12_CPU_DESCRIPTOR_HANDLE CpuHeapStart(ID3D12DescriptorHeap* heap)
{
#if defined(_MSC_VER) || !defined(_WIN32)
    return heap->GetCPUDescriptorHandleForHeapStart();
#else
    D3D12_CPU_DESCRIPTOR_HANDLE handle;
    heap->GetCPUDescriptorHandleForHeapStart(&handle);
    return handle;
#endif
}
inline D3D12_GPU_DESCRIPTOR_HANDLE GpuHeapStart(ID3D12DescriptorHeap* heap)
{
#if defined(_MSC_VER) || !defined(_WIN32)
    return heap->GetGPUDescriptorHandleForHeapStart();
#else
    D3D12_GPU_DESCRIPTOR_HANDLE handle;
    heap->GetGPUDescriptorHandleForHeapStart(&handle);
    return handle;
#endif
}
inline D3D12_RESOURCE_ALLOCATION_INFO ResourceAllocationInfo(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc)
{
#if defined(_MSC_VER) || !defined(_WIN32)
    return device->GetResourceAllocationInfo(0, 1, &desc);
#else
    D3D12_RESOURCE_ALLOCATION_INFO info;
    device->GetResourceAllocationInfo(&info, 0, 1, &desc);
    return info;
#endif
}

DXGI_FORMAT ToDxgi(Format format);
std::string ToUtf8(const wchar_t* text);
std::string HResultToString(HRESULT hr);

// Resource heap tier 2 (required, D3D12Device::CreateDeviceAndQueues): one allocator pool per location
// holds the placed buffers and textures alike, so that no pool keeps a partly empty block per kind.
constexpr HeapCategory kPlacedCategory = HeapCategory::All;

// Where a packed resource lives: a range of one buffer of a D3D12Device::PackedPool.
struct PackedRange
{
    u32 pool = ~0u; // ~0u: not packed
    u32 block = 0;
    u32 node = 0;   // TlsfAllocator node of the range
    u64 offset = 0; // in the shared resource

    bool IsValid() const { return pool != ~0u; }
};

struct D3D12Buffer
{
    BufferDesc desc;
    ComPtr<ID3D12Resource> resource; // the shared buffer when packed: views and copies add packed.offset
    GpuAllocation allocation;
    bool ownsAllocation = true;
    bool hostVisible = false; // fixed heap state, no barriers
    PackedRange packed;       // no barriers either (promotion and decay, see the header comment)
    u8* mapped = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS address = 0;
    BindlessIndex srv = kInvalidBindless;
    BindlessIndex uav = kInvalidBindless;
    BindlessIndex cbv = kInvalidBindless;
    bool destroyed = false; // Destroy*() called, the release waits for the GPU (hidden from GetResourceList)
};

struct D3D12Texture
{
    TextureDesc desc;
    ComPtr<ID3D12Resource> resource;
    GpuAllocation allocation;
    bool ownsAllocation = true;
    BindlessIndex srv = kInvalidBindless;
    std::vector<BindlessIndex> uavs; // per mip
    u32 rtv = ~0u;                   // index in the RTV heap
    std::vector<u32> dsvs;           // depth targets: per array slice, written then read-only, in the DSV heap
    bool destroyed = false;          // Destroy*() called, the release waits for the GPU (hidden from GetResourceList)
};

struct D3D12Heap
{
    GpuAllocation allocation;
    u64 size = 0;
    std::string name;
    bool destroyed = false; // Destroy*() called, the release waits for the GPU (hidden from GetResourceList)
    bool resident = true;   // as the application sees it: false from Evict() until MakeResident()
    u64 evictRequest = 0;   // the Evict() whose deferred page-out may run; a later call supersedes it
    bool idle = false;      // SetResidencyPriority(Idle)
};

struct D3D12AccelStruct
{
    bool isTlas = false;
    bool partitioned = false; // a partitioned TLAS (`ptlas`; also isTlas, `tlas` holding its name and instances)
    bool destroyed = false;   // Destroy*() called, the release waits for the GPU (hidden from GetResourceList)
    BlasDesc blas;
    TlasDesc tlas;
    PartitionedTlasDesc ptlas;
    ComPtr<ID3D12Resource> resource; // the shared buffer when packed
    GpuAllocation allocation;
    PackedRange packed;
    D3D12_GPU_VIRTUAL_ADDRESS address = 0;
    u64 scratchSize = 0;
    BindlessIndex srv = kInvalidBindless;
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geometries; // BLAS
    u32 blasBuilt = 0; // an updatable BLAS needs a first build before it can refit (std::atomic_ref)
    // A BLAS's geometries with opacity micromaps point at their triangles and linkage, kept here (D3D12OpacityMicromaps
    // .cpp, LinkOpacityMicromaps); an array of opacity micromaps (`micromaps`) keeps its description.
    std::vector<D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC> ommTriangles;
    std::vector<D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC> ommLinkage;
    bool micromaps = false;
    OpacityMicromapArrayDesc omm;
    // TLAS: instance descriptors are written into a ring of upload memory, one slot per build,
    // so a build never overwrites instances the GPU may still read.
    ComPtr<ID3D12Resource> instanceRing;
    u8* instanceMapped = nullptr;
    u32 ringSlots = 0;
    u32 nextSlot = 0; // advanced with std::atomic_ref
    // The instances of the TLAS's last build anew (kNotBuilt: none yet), which a refit must take (std::atomic_ref).
    static constexpr u32 kNotBuilt = 0xFFFFFFFFu;
    u32 builtInstances = kNotBuilt;
};

// What the driver made of a pipeline's description; false where it refused it.
struct NativePipeline
{
    ComPtr<ID3D12PipelineState> pso;
    ComPtr<ID3D12StateObject> stateObject; // a ray tracing pipeline's, with its shader table
    ComPtr<ID3D12Resource> shaderTable;    // upload heap
    D3D12_GPU_VIRTUAL_ADDRESS_RANGE rayGen{};
    D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE miss{};
    D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE hitGroups{};

    explicit operator bool() const { return pso || stateObject; }
};

struct D3D12Pipeline
{
    bool rayTracing = false;
    bool graphics = false; // a raster pipeline: its root constants are the graphics root's
    std::string name;
    std::shared_ptr<PipelineCreation<NativePipeline>> creation;
};

// GPU timestamps of one frame. Command lists reserve blocks of query indices, resolve them into
// their queue's readback buffer at End(), and append their scopes at Submit() (so scopes are in
// GPU order).
struct TimestampScope
{
    std::string name;
    QueueType queue = QueueType::Graphics;
    u32 depth = 0;
    u32 begin = 0; // query indices in the queue's heap
    u32 end = 0;
};

// Each timed queue resolves into its own buffer: queues running at the same time must not write
// one resource, even at different offsets.
struct TimestampQueries
{
    ComPtr<ID3D12QueryHeap> heap;
    ComPtr<ID3D12Resource> readback;
    const u64* mapped = nullptr;
    std::atomic<u32> next{0};
};

struct TimestampFrame
{
    TimestampQueries queues[size_t(QueueType::Count)]; // the copy queue's stays empty: copies are not timed
    std::mutex mutex;                                  // guards scopes and frame
    std::vector<TimestampScope> scopes;
    u64 frame = ~0ull;
};

// DXR clustered geometry (cluster level acceleration structures, partitioned TLAS) came with the 1.722
// preview Agility SDK. The retail headers define D3D12_PREVIEW_SDK_VERSION as well, so the build says which SDK this
// is (AIR_D3D12_PREVIEW).
#if AIR_D3D12_PREVIEW_SDK && D3D12_PREVIEW_SDK_VERSION >= 722
#define AIR_D3D12_CLUSTERS 1
#else
#define AIR_D3D12_CLUSTERS 0
#endif

// Recording memory and the command list objects that record into it are pooled per queue and come back
// at different times (docs/architecture.md §3.3): a command allocator once the GPU has finished what was
// recorded into it (it returns with its submission's fence), a command list object right after
// ExecuteCommandLists (D3D12 lets a submitted list be reset while the GPU still runs it). No ring of
// per-frame allocators: there are as many as lists are recorded at once and kept by the GPU.
struct CommandAllocator
{
    ComPtr<ID3D12CommandAllocator> allocator;
    u64 fence = 0; // fence value on its queue that releases it
    u32 slot = 0;  // in its queue's pool (Queue::allocators)
};

struct NativeCommandList
{
    ComPtr<ID3D12GraphicsCommandList4> list;
    ComPtr<ID3D12GraphicsCommandList6> list6; // DispatchMesh, with meshShaders (graphics queue)
#if AIR_D3D12_CLUSTERS
    ComPtr<ID3D12CommandListRaytracing2> raytracing2; // ExecuteIndirectRTASOperations, with clusteredGeometry
#endif
    u32 slot = 0; // in its queue's pool (Queue::lists)
    // The outermost events recorded into it (the render graph's passes, for the crash context), their
    // names back to back: kept with the pooled object, so a frame records them into the memory of the
    // frames before.
    std::string passNames;
    std::vector<u32> passEnds; // where each name ends in passNames
};

// Pooled objects, recycled without a lock: a slot holds an object while it is idle, and its index sits on
// `released` (allocators whose submission may still run on the GPU) or on `ready` (free to use). Whoever
// holds an index owns the slot.
template <typename T> struct ObjectPool
{
    static constexpr u32 kCapacity = 1024;
    std::unique_ptr<T> slots[kCapacity];
    IndexStack ready{kCapacity};
    IndexStack released{kCapacity};
    std::atomic<u32> created{0};
};

struct Queue
{
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    std::mutex mutex; // guards submission and lastSignaled: ExecuteCommandLists and Signal in one order
    u64 lastSignaled = 0;
    ObjectPool<CommandAllocator> allocators;
    ObjectPool<NativeCommandList> lists;
};

// The adapter's video memory as the kernel's statistics see it (D3D12AdapterMemory.cpp, D3DKMTQueryStatistics: what
// Task Manager shows as dedicated GPU memory): its local segments (not the apertures into system memory) and their
// size. None on an adapter that shares system memory (UMA): its budget is the OS's alone.
struct LocalSegments
{
    u32 ids[8] = {};
    u32 count = 0;
    u64 bytes = 0;
};
LocalSegments FindLocalSegments(LUID adapter);
// What every process holds resident in them right now (0 where the query fails).
u64 ResidentBytes(LUID adapter, const LocalSegments& segments);

class D3D12Device;
class D3D12PipelineCache;

class D3D12CommandList final : public CommandList
{
public:
    D3D12CommandList(D3D12Device& device, QueueType queue) : mDevice(device), mQueue(queue) {}
    ~D3D12CommandList() override;

    QueueType GetQueueType() const override { return mQueue; }
    void Begin() override;
    void End() override;

    void Barriers(std::span<const Barrier> barriers) override;
    void CopyBuffer(BufferHandle dst, u64 dstOffset, BufferHandle src, u64 srcOffset, u64 size) override;
    void CopyBufferToTexture(TextureHandle dst, u32 mip, u32 layer, BufferHandle src, u64 srcOffset) override;
    void CopyTexture(TextureHandle dst, TextureHandle src) override;
    void CopyTextureToBuffer(BufferHandle dst, u64 dstOffset, TextureHandle src, u32 mip) override;
    void ClearTexture(TextureHandle texture, const float color[4]) override;

    void SetPipeline(PipelineHandle pipeline) override;
    void PushConstants(const void* data, u32 size) override;
    void Dispatch(u32 groupsX, u32 groupsY, u32 groupsZ) override;
    void DispatchIndirect(BufferHandle args, u64 offset) override;
    void DispatchRays(u32 width, u32 height, u32 depth) override;

    void BuildBlas(AccelStructHandle blas, BufferHandle scratch) override;
    void BuildBlasBatch(std::span<const BlasBuild> builds, BufferHandle scratch) override;
    void BuildOpacityMicromapArray(AccelStructHandle array, BufferHandle scratch) override;
    void BuildTlas(AccelStructHandle tlas, std::span<const TlasInstance> instances, BufferHandle scratch) override;
    void BuildTlasFromBuffer(AccelStructHandle tlas, BufferHandle instances, u64 offset, u32 count,
                             BufferHandle scratch, bool refit) override;
    void ExecuteClusterOperations(std::span<const ClusterOperation> operations) override;
    void BuildPartitionedTlas(AccelStructHandle tlas, BufferSpan ops, BufferSpan opCount, BufferHandle scratch,
                              bool initial) override;

    void BeginRenderPass(TextureHandle target, const float* clearColor) override;
    void EndRenderPass() override;
    void BeginRendering(const RenderingDesc& desc) override;
    void EndRendering() override;
    void Draw(u32 vertexCount, u32 instanceCount, u32 firstVertex, u32 firstInstance) override;
    void DispatchMesh(u32 groupsX, u32 groupsY, u32 groupsZ) override;
    void DispatchMeshIndirect(BufferHandle args, u64 offset) override;
    void BeginEvent(std::string_view name) override;
    void EndEvent() override;
    void* GetNativeHandle() override;

    // Used by D3D12Device::Submit: hands over the recorded list and its allocator, its captured text,
    // its outermost events (the render graph's passes, for the crash context) and its timestamp scopes.
    struct Recording
    {
        std::unique_ptr<CommandAllocator> allocator;
        std::unique_ptr<NativeCommandList> list;
    };
    Recording DetachRecording();
    std::vector<std::string>& Captured() { return mCaptured; }
    TimestampFrame* Timestamps() const { return mTimestamps; }
    std::vector<TimestampScope>& TimestampScopes() { return mClosedScopes; }

private:
    void BindRootState();
    void RecordBlas(D3D12AccelStruct& as, D3D12_GPU_VIRTUAL_ADDRESS scratch, bool refit);
    // Formats the line only while capturing: formatting costs more than recording the command.
    template <typename... Args> void Capture(std::format_string<Args...> format, Args&&... args)
    {
        if (mCapture)
        {
            mCaptured.push_back(std::format(format, std::forward<Args>(args)...));
        }
    }
    u32 AllocateTimestamp();

    struct OpenScope
    {
        std::string name;
        u32 begin;
    };

    D3D12Device& mDevice;
    QueueType mQueue;
    std::unique_ptr<CommandAllocator> mAllocator;
    std::unique_ptr<NativeCommandList> mNative;
    ID3D12GraphicsCommandList4* mList = nullptr;
    bool mRecording = false;
    bool mRootStateBound = false; // false after Begin() or after native code got the list
    bool mCapture = false;
    u32 mEventDepth = 0;
    const NativePipeline* mRayTracingPipeline = nullptr;
    bool mGraphicsPipeline = false; // the bound pipeline rasterizes: PushConstants sets the graphics root
    bool mRefusedPipeline = false;  // the driver refused the bound one: its draws and dispatches do nothing
    std::vector<std::string> mCaptured;

    // Profiling (graphics / compute queues only)
    TimestampFrame* mTimestamps = nullptr;
    struct TimestampBlock
    {
        u32 begin = 0;
        u32 used = 0; // next free index; the block ends at begin + kTimestampBlock
    };
    std::vector<TimestampBlock> mTimestampBlocks;
    std::vector<OpenScope> mOpenScopes;
    std::vector<TimestampScope> mClosedScopes;
};

class D3D12Device final : public Device
{
public:
    explicit D3D12Device(const DeviceDesc& desc);
    ~D3D12Device() override;

    bool Initialize();

    // --- Device interface ---------------------------------------------------------------------
    Backend GetBackend() const override { return Backend::D3D12; }
    const DeviceCaps& GetCapabilities() const override { return mCaps; }

    BufferHandle CreateBuffer(const BufferDesc& desc) override;
    TextureHandle CreateTexture(const TextureDesc& desc) override;
    void DestroyBuffer(BufferHandle buffer) override;
    void DestroyTexture(TextureHandle texture) override;
    const BufferDesc* GetBufferDesc(BufferHandle buffer) override;
    const TextureDesc* GetTextureDesc(TextureHandle texture) override;
    void* GetMappedPointer(BufferHandle buffer) override;

    AllocationInfo GetTextureAllocationInfo(const TextureDesc& desc) override;
    AllocationInfo GetBufferAllocationInfo(const BufferDesc& desc) override;
    HeapHandle CreateHeap(u64 size, MemoryLocation location, std::string_view debugName) override;
    void DestroyHeap(HeapHandle heap) override;
    TextureHandle CreatePlacedTexture(const TextureDesc& desc, HeapHandle heap, u64 offset) override;
    BufferHandle CreatePlacedBuffer(const BufferDesc& desc, HeapHandle heap, u64 offset) override;
    void Evict(std::span<const HeapHandle> heaps) override;
    void MakeResident(std::span<const HeapHandle> heaps) override;
    bool IsResident(HeapHandle heap) override;
    void SetResidencyPriority(std::span<const HeapHandle> heaps, ResidencyPriority priority) override;
    MemoryBudget GetVideoMemoryBudget() const override
    {
        return {mVideoMemoryBudget.load(std::memory_order_relaxed), mVideoMemoryUsage.load(std::memory_order_relaxed)};
    }

    BindlessIndex GetBindlessSRV(TextureHandle texture) override;
    BindlessIndex GetBindlessUAV(TextureHandle texture, u32 mip) override;
    BindlessIndex GetBindlessSRV(BufferHandle buffer) override;
    BindlessIndex GetBindlessCBV(BufferHandle buffer) override;
    BindlessIndex GetBindlessUAV(BufferHandle buffer) override;
    BindlessIndex GetBindlessSRV(AccelStructHandle tlas) override;
    BindlessIndex AllocateBindlessSlot() override;
    void FreeBindlessSlot(BindlessIndex index) override;
    DescriptorHandles GetBindlessDescriptor(BindlessIndex index) override;

    AccelStructHandle CreateBlas(const BlasDesc& desc) override;
    AccelStructHandle CreateTlas(const TlasDesc& desc) override;
    AccelStructHandle CreatePartitionedTlas(const PartitionedTlasDesc& desc) override;
    AccelStructHandle CreateOpacityMicromapArray(const OpacityMicromapArrayDesc& desc) override;
    // A BLAS geometry's opacity micromaps (D3D12OpacityMicromaps.cpp): turns geometries[i] into OMM triangles linked
    // to `g`'s array; LinkOpacityMicromaps points every such geometry of `geometries` at `as`'s descriptions.
    void AddOpacityMicromaps(D3D12AccelStruct& as, const RayTracingGeometryTriangles& g, const std::string& name);
    static void LinkOpacityMicromaps(const D3D12AccelStruct& as, std::span<D3D12_RAYTRACING_GEOMETRY_DESC> geometries);
    void DestroyAccelStruct(AccelStructHandle as) override;
    u64 GetAccelStructSize(AccelStructHandle as) override;
    u64 GetAccelStructScratchSize(AccelStructHandle as) override;
    ClusterOpSizes GetClusterOperationSizes(const ClusterOpLimits& limits) override;
    u64 GetGpuAddress(BufferHandle buffer) override;
    u64 GetGpuAddress(AccelStructHandle blas) override;

    PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) override;
    PipelineHandle CreateRayTracingPipeline(const RayTracingPipelineDesc& desc) override;
    PipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) override;
    void DestroyPipeline(PipelineHandle pipeline) override;
    bool IsPipelineRefused(PipelineHandle pipeline) override;
    bool WaitForPipeline(PipelineHandle pipeline) override;
    void WaitForPipelines() override { mPipelineTasks.Wait(); }
    u32 GetPendingPipelineCount() const override { return mPipelineTasks.GetPending(); }
    D3D12PipelineCache& PipelineCache() { return *mPipelineCache; }

    std::unique_ptr<Swapchain> CreateSwapchain(const SwapchainDesc& desc) override;
    std::unique_ptr<FileReader> CreateFileReader() override; // D3D12FileReads.cpp: DirectStorage
    void* GetNativeObject(NativeObject object) override;
    void* GetNativeResource(TextureHandle texture) override;
    void* GetNativeResource(BufferHandle buffer) override;

    std::unique_ptr<CommandList> CreateCommandList(QueueType queue) override;
    u64 Submit(QueueType queue, std::span<CommandList* const> lists) override;
    void QueueWait(QueueType waiter, QueueType signaler, u64 fenceValue) override;
    bool IsFenceComplete(QueueType queue, u64 fenceValue) override;
    void WaitForFence(QueueType queue, u64 fenceValue) override;
    void WaitIdle() override;

    void BeginFrame() override;
    void EndFrame() override;
    u64 GetFrameIndex() const override { return mFrameIndex.load(); }
    u32 GetFramesInFlight() const override { return mDesc.framesInFlight; }

    MemoryStats GetMemoryStats() override;
    std::vector<ResourceInfo> GetResourceList() override;
    u64 ReleaseUnusedMemory() override { return mAllocator->ReleaseEmptyBlocks(); }
    void SetGpuProfiling(bool enabled) override;
    GpuFrameTimings GetGpuTimings() override;
    void SetCommandCapture(bool enabled) override;
    std::vector<std::string> TakeCapturedCommands() override;
    bool CanCaptureGpuFrames() const override;
    bool CaptureGpuFrames(const std::filesystem::path& path, u32 frames) override;
    void SetCrashContext(const std::string& key, json::Value value) override;
    json::Value DescribeCrashContext() override;
    DeviceLost GetDeviceLost() override;

    // --- backend internals ----------------------------------------------------------------------
    ID3D12Device5* Native() const { return mDevice.Get(); }
    IDXGIFactory6* Factory() const { return mFactory.Get(); }
    Queue& GetQueue(QueueType type) { return mQueues[size_t(type)]; }
    ID3D12RootSignature* RootSignature() const { return mRootSignature.Get(); }
    ID3D12CommandSignature* DispatchSignature() const { return mDispatchSignature.Get(); }
    ID3D12CommandSignature* DispatchMeshSignature() const { return mDispatchMeshSignature.Get(); }
    ID3D12DescriptorHeap* BindlessHeap() const { return mBindlessHeap.Get(); }
    bool AllowTearing() const { return mAllowTearing; }
    bool CaptureEnabled() const { return mCapture.load(std::memory_order_relaxed); }

    D3D12Buffer* Buffer(BufferHandle h) { return mBuffers.Get(h); }
    D3D12Texture* Texture(TextureHandle h) { return mTextures.Get(h); }
    D3D12AccelStruct* AccelStruct(AccelStructHandle h) { return mAccelStructs.Get(h); }
    D3D12Pipeline* Pipeline(PipelineHandle h) { return mPipelines.Get(h); }

    // An allocator whose earlier submission the GPU has finished (or a new one), and a command list
    // object (reusable as soon as it was submitted). Lock-free.
    std::unique_ptr<CommandAllocator> AcquireAllocator(QueueType queue);
    std::unique_ptr<NativeCommandList> AcquireList(QueueType queue);
    // `allocator->fence` says when the GPU is done with it (0 or a completed value: at once).
    void ReleaseAllocator(QueueType queue, std::unique_ptr<CommandAllocator> allocator);
    void ReleaseList(QueueType queue, std::unique_ptr<NativeCommandList> list);

    D3D12_CPU_DESCRIPTOR_HANDLE GetRtv(TextureHandle texture);
    // A depth target's view of array slice `layer`, writable or read-only (created on first use).
    D3D12_CPU_DESCRIPTOR_HANDLE GetDsv(TextureHandle texture, u32 layer, bool readOnly);
    // CPU-only copy of a bindless UAV descriptor (ClearUnorderedAccessView needs one).
    D3D12_CPU_DESCRIPTOR_HANDLE GetUavCpuMirror(BindlessIndex index) const;

    // Swapchain back buffers: wraps a resource the device does not own memory for.
    TextureHandle RegisterExternalTexture(ComPtr<ID3D12Resource> resource, const TextureDesc& desc);

    // Timestamp storage for the frame being recorded; nullptr when profiling is off.
    TimestampFrame* CurrentTimestampFrame();
    void AppendTimestampScopes(TimestampFrame* frame, std::vector<TimestampScope>& scopes, QueueType queue);

    void ReportValidation(std::string message);
    // Reports a lost device once (`hr` is what the call `where` returned): see the header comment.
    void LogDeviceRemoved(HRESULT hr, std::string_view where);

    // Pages a heap out of video memory (the GPU must be done with it) or back in; later work on
    // every queue waits on the GPU for a page-in. Used by the allocator's heap provider.
    void PageOut(ID3D12Pageable* object);
    void PageIn(ID3D12Pageable* object);
    // Residency priority: idle memory (kept for reuse) is the first the OS pages out over the budget.
    void SetPagePriority(ID3D12Pageable* object, bool idle);

private:
    struct DeferredDelete
    {
        u64 frame;
        std::function<void()> fn;
    };
    struct FrameRecord
    {
        u64 frame;
        u64 fences[size_t(QueueType::Count)];
    };

    // Creates a checked description's pipeline, here or by a task (desc.async), and gives it a handle.
    template <typename Desc> PipelineHandle AddPipeline(const Desc& desc, D3D12Pipeline pipeline);
    // The driver's part of it; empty, and logged, where it refuses. Any thread.
    NativePipeline CreateNative(const ComputePipelineDesc& desc);
    NativePipeline CreateNative(const GraphicsPipelineDesc& desc);
    NativePipeline CreateNative(const RayTracingPipelineDesc& desc);

    bool CreateDeviceAndQueues();
    bool CreateRootSignature();
    bool CreateDescriptorHeaps();
    void QueryCapabilities();
    // ID3D12Device::CheckFeatureSupport, clamped to our SDK version where the runtime can (Device16).
    HRESULT CheckFeature(D3D12_FEATURE feature, void* data, UINT size) const;
    void EnableInfoQueueCallback();
    // DirectX dump files (D3D12CrashDumps.cpp): after the device exists, before its queues.
    void ConfigureCrashDumps();
    void ReleaseCrashDumps();

    D3D12_RESOURCE_DESC MakeBufferResourceDesc(const BufferDesc& desc) const;
    D3D12_RESOURCE_DESC MakeTextureResourceDesc(const TextureDesc& desc) const;
    D3D12_HEAP_TYPE HeapTypeFor(MemoryLocation location) const;
    BufferHandle FinishBuffer(const BufferDesc& desc, const GpuAllocation& allocation, ID3D12Heap* heap, u64 offset,
                              bool ownsAllocation);
    TextureHandle FinishTexture(const TextureDesc& desc, const GpuAllocation& allocation, ID3D12Heap* heap, u64 offset,
                                bool ownsAllocation);

    // Packing of small resources where tight alignment is missing (see the header comment).
    enum PackedPoolKind : u32
    {
        PackedImmutable = 0, // Immutable device-local buffers: COMMON, no UAV
        PackedAccelStruct,   // acceleration structures: RAYTRACING_ACCELERATION_STRUCTURE, UAV
        PackedUpload,        // host visible buffers: their heap's fixed state, persistently mapped
        PackedReadback,
        PackedDeviceLocalHost,
        PackedPoolCount
    };
    struct PackedBlock
    {
        ComPtr<ID3D12Resource> resource; // null once released
        GpuAllocation allocation;
        std::unique_ptr<TlsfAllocator> ranges;
        u8* mapped = nullptr; // host visible pools
    };
    struct PackedPool
    {
        std::mutex mutex;
        std::vector<PackedBlock> blocks;
    };
    struct PackedAllocation
    {
        PackedRange range;
        GpuAllocation allocation; // the block's, at the range
        ComPtr<ID3D12Resource> resource;
        u8* mapped = nullptr; // at the range
    };
    // A pool's first block is small and each further one twice the last: a scene with a few small
    // buffers does not pay for a large block.
    static constexpr u64 kPackedFirstBlockSize = 256ull << 10;
    // Ranges start at a texture copy footprint's alignment (also a constant buffer view's).
    static constexpr u64 kPackedAlignment = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    static constexpr u64 kPackedMaxBlockSize = 4ull << 20;
    // The pool a buffer is packed into: one that would otherwise take a whole 64 KiB placement.
    std::optional<PackedPoolKind> PackedKind(const BufferDesc& desc) const;
    bool ShouldPackAccelStruct(u64 size) const;
    // A range of `size` bytes at kPackedAlignment, or at a multiple of `stride` (a structured view
    // starts at an element) when that does not divide it; nullopt when out of memory.
    std::optional<PackedAllocation> AllocatePacked(PackedPoolKind kind, u64 size, u32 stride, std::string_view name);
    void FreePacked(const PackedRange& range); // once the GPU is done with it
    // The memory an acceleration structure is built into: its own buffer, or packed.
    bool CreateAccelStructStorage(D3D12AccelStruct& as, u64 size, const std::string& name);

    BindlessIndex AllocateDescriptor();
    void ReleaseDescriptor(BindlessIndex index);
    D3D12_CPU_DESCRIPTOR_HANDLE CpuHandle(BindlessIndex index) const;
    // The view `slot` holds (a D3D12Buffer/Texture/AccelStruct view index), made on first use by
    // create(index) in a fresh descriptor. Lock-free: recording threads ask for views all the time; the
    // first thread to publish its view wins and a thread that lost the race frees its descriptor.
    template <typename Create> BindlessIndex LazyView(BindlessIndex& slot, Create&& create)
    {
        std::atomic_ref<BindlessIndex> view(slot);
        BindlessIndex index = view.load(std::memory_order_acquire);
        if (index != kInvalidBindless)
        {
            return index;
        }
        const BindlessIndex fresh = AllocateDescriptor();
        create(fresh);
        if (view.compare_exchange_strong(index, fresh, std::memory_order_acq_rel, std::memory_order_acquire))
        {
            return fresh;
        }
        ReleaseDescriptor(fresh); // the same view, made by another thread first
        return index;
    }

    void DeferDelete(std::function<void()> fn);
    void FlushDeferredDeletes(u64 completedFrame);
    void RetireCompletedFrames(bool waitForOldest);
    void ReadTimestamps(u64 frame);
    // QueryVideoMemoryInfo (local and non-local), the local budget capped by what the other processes hold of the
    // adapter's video memory and by DeviceDesc::videoMemoryBudget.
    MemoryBudget QueryVideoMemory(MemoryBudget* nonLocal = nullptr) const;

    DeviceDesc mDesc;
    DeviceCaps mCaps;
    ComPtr<IDXGIFactory6> mFactory;
    ComPtr<IDXGIAdapter1> mAdapter;
    ComPtr<IDXGIAdapter3> mAdapter3; // QueryVideoMemoryInfo; null where the OS has no budgets
    // The adapter's local segments (none on a UMA adapter): what the other processes hold resident in them caps the
    // OS's budget (QueryVideoMemory, MemoryBudget::BesideOtherProcesses).
    LUID mAdapterLuid = {};
    LocalSegments mLocalSegments;
    // As of the last EndFrame() (GetVideoMemoryBudget).
    std::atomic<u64> mVideoMemoryBudget{0};
    std::atomic<u64> mVideoMemoryUsage{0};
    ComPtr<ID3D12Device5> mDevice;
    ComPtr<ID3D12Device3> mDevice3;      // EnqueueMakeResident; null on runtimes without it
    ComPtr<ID3D12Device16> mDevice16;    // CheckFeatureSupport1; null on runtimes without it
    ComPtr<ID3D12Fence> mResidencyFence; // signalled by EnqueueMakeResident, waited for by every queue
    std::mutex mPageInMutex;             // guards mPageInValue
    u64 mPageInValue = 0;                // last value a page-in signals mResidencyFence with
    std::mutex mResidencyMutex;          // serialises Evict / MakeResident / deferred page-outs
    u64 mEvictRequests = 0;              // D3D12Heap::evictRequest counter
#if AIR_D3D12_CLUSTERS
    ComPtr<ID3D12DeviceRaytracing2> mRaytracing2; // GetRTASOperationPrebuildInfo, with mCaps.clusteredGeometry
#endif
    ComPtr<ID3D12InfoQueue1> mInfoQueue;
    DWORD mInfoQueueCookie = 0;
    std::vector<DWORD> mRaisedThreads;      // the driver's, from idle priority (RaiseIdleThreads)
    ComPtr<ID3D12DeviceDumpFile> mDumpFile; // with DeviceDesc::crashDumps on, where the runtime has it
    CrashContext mCrashContext;
    std::atomic<bool> mLost{false}; // LogDeviceRemoved has reported the loss
    std::mutex mLostMutex;          // guards mLostReason, mLostError
    std::string mLostReason;
    D3D12_DEVICE_ERROR_CODE mLostError = D3D12_DEVICE_ERROR_NONE;
    bool mGpuUploadHeap = false;
    // D3D12_TIGHT_ALIGNMENT_TIER_1 (and DeviceDesc::tightAlignment): resources ask for
    // D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT, so a small buffer takes its own size in a heap rather
    // than 64 KiB. Without it small resources are packed (mPackedPools).
    bool mTightAlignment = false;
    bool mAllowTearing = false;
    Queue mQueues[size_t(QueueType::Count)];

    ComPtr<ID3D12RootSignature> mRootSignature;
    std::unique_ptr<D3D12PipelineCache> mPipelineCache;
    PipelineTasks mPipelineTasks; // they use the device and the cache: the destructor waits for them
    ComPtr<ID3D12CommandSignature> mDispatchSignature;     // DispatchIndirect: one D3D12_DISPATCH_ARGUMENTS
    ComPtr<ID3D12CommandSignature> mDispatchMeshSignature; // DispatchMeshIndirect (meshShaders)

    class HeapProvider;
    std::unique_ptr<HeapProvider> mHeapProvider;
    std::unique_ptr<GpuMemoryAllocator> mAllocator;
    PackedPool mPackedPools[PackedPoolCount];

    HandlePool<BufferTag, D3D12Buffer> mBuffers;
    HandlePool<TextureTag, D3D12Texture> mTextures;
    HandlePool<HeapTag, D3D12Heap> mHeaps;
    HandlePool<AccelStructTag, D3D12AccelStruct> mAccelStructs;
    HandlePool<PipelineTag, D3D12Pipeline> mPipelines;

    ComPtr<ID3D12DescriptorHeap> mBindlessHeap;  // shader visible
    ComPtr<ID3D12DescriptorHeap> mUavMirrorHeap; // CPU only, same indices as mBindlessHeap
    ComPtr<ID3D12DescriptorHeap> mRtvHeap;       // CPU only
    ComPtr<ID3D12DescriptorHeap> mDsvHeap;       // CPU only
    u32 mDescriptorSize = 0;
    u32 mRtvDescriptorSize = 0;
    u32 mDsvDescriptorSize = 0;
    // Lock-free slots of mBindlessHeap (and mUavMirrorHeap), mRtvHeap and mDsvHeap; views publish their
    // index with an atomic compare-exchange (LazyView).
    IndexAllocator mDescriptors{kBindlessCapacity};
    IndexAllocator mRtvs{kRtvCapacity};
    IndexAllocator mDsvs{kDsvCapacity};

    // DeferDelete() pushes from any thread without a lock; the frame's retirement takes them over.
    struct DeferredNode : DeferredDelete
    {
        DeferredNode* next = nullptr;
    };
    MpscStack<DeferredNode> mDeferredIncoming;
    std::mutex mDeferredMutex; // guards mDeferred and mPendingFrames (retirement, once per frame)
    std::vector<DeferredDelete> mDeferred;
    std::deque<FrameRecord> mPendingFrames;
    std::atomic<u64> mFrameIndex{0};
    std::atomic<bool> mInFrame{false}; // between BeginFrame() and EndFrame(): what is timed

    std::atomic<bool> mProfiling{false};
    std::vector<std::unique_ptr<TimestampFrame>> mTimestampFrames; // framesInFlight + 1
    double mTimestampFrequency = 1.0;                              // ticks per millisecond
    std::mutex mTimingsMutex;                                      // guards mLastTimings
    GpuFrameTimings mLastTimings;

    std::atomic<bool> mCapture{false};
    std::mutex mCaptureMutex; // guards mCaptured
    std::vector<std::string> mCaptured;
};

std::unique_ptr<Swapchain> CreateD3D12Swapchain(D3D12Device& device, const SwapchainDesc& desc);
D3D12_RESOURCE_STATES ToStates(Access access);

// GPU crash dumps (D3D12CrashDumps.cpp). After the device was lost: waits until the runtime has written
// the dump it is writing, if dumps are on and the OS writes them, and returns its path (empty: none).
// `dumpExpected`: the OS reported a device error (a timeout, a page fault), so a dump is on its way.
std::filesystem::path WaitForCrashDump(bool dumpExpected);
// Before a failed check ends the process: gives a crash dump being written the time to finish.
void WaitForPendingCrashDump(HRESULT hr);
const char* DeviceErrorName(D3D12_DEVICE_ERROR_CODE error);

#define AIR_D3D12_CHECK(expr, ...)                                                                                     \
    do                                                                                                                 \
    {                                                                                                                  \
        const HRESULT air_hr_ = (expr);                                                                                \
        if (FAILED(air_hr_)) [[unlikely]]                                                                              \
        {                                                                                                              \
            ::air::rhi::d3d12::WaitForPendingCrashDump(air_hr_);                                                       \
        }                                                                                                              \
        AIR_CHECK(SUCCEEDED(air_hr_), "{} failed: {}", #expr, ::air::rhi::d3d12::HResultToString(air_hr_));            \
    } while (false)

} // namespace air::rhi::d3d12
