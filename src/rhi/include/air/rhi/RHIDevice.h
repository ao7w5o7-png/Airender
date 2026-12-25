#pragma once

// RHI device and command list interfaces.
//
// Threading contract:
//   * Device: every function is thread-safe. Resource creation/destruction may happen on any thread.
//     Destroy*() is deferred until the GPU has finished every frame that could still reference it.
//   * CommandList: NOT thread-safe. One thread records one list at a time. Record different lists
//     on different threads in parallel and submit them in the order you want them executed.
//   * Submit(): thread-safe; submissions to one queue are serialised in call order.
//   * Queues run concurrently. Work on one queue that depends on another's waits for it on the GPU
//     with QueueWait(); the render graph inserts those waits for async compute passes.
//   * The copy queue is not part of frames: frame pacing and deferred destruction do not wait for it.
//     Whoever submits copies keeps their resources alive until the copies are done (renderer::UploadQueue
//     waits for its own before releasing anything).

#include "air/core/Json.h"
#include "air/rhi/GpuMemoryAllocator.h"
#include "air/rhi/RHIFileReads.h"
#include "air/rhi/RHITypes.h"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace air::rhi
{

class CommandList
{
public:
    virtual ~CommandList() = default;

    virtual QueueType GetQueueType() const = 0;

    virtual void Begin() = 0;
    virtual void End() = 0;

    virtual void Barriers(std::span<const Barrier> barriers) = 0;

    virtual void CopyBuffer(BufferHandle dst, u64 dstOffset, BufferHandle src, u64 srcOffset, u64 size) = 0;
    // Rows in `src` start TextureCopyRowPitch(format, mipWidth) bytes apart; the slices of a 3D
    // texture follow each other, mipHeight rows each.
    // Rows in `src` start TextureCopyRowPitch(format, mipWidth) bytes apart; `layer` is the slice of a 2D
    // texture array (0 otherwise).
    virtual void CopyBufferToTexture(TextureHandle dst, u32 mip, u32 layer, BufferHandle src, u64 srcOffset) = 0;
    virtual void CopyTexture(TextureHandle dst, TextureHandle src) = 0;
    // Rows in `dst` start TextureCopyRowPitch(format, mipWidth) bytes apart.
    virtual void CopyTextureToBuffer(BufferHandle dst, u64 dstOffset, TextureHandle src, u32 mip) = 0;
    virtual void ClearTexture(TextureHandle texture, const float color[4]) = 0;

    virtual void SetPipeline(PipelineHandle pipeline) = 0;
    // Root constants (D3D12) / push constants (Vulkan). Shaders read bindless indices from here.
    virtual void PushConstants(const void* data, u32 size) = 0;
    virtual void Dispatch(u32 groupsX, u32 groupsY, u32 groupsZ) = 0;
    // The group counts read on the GPU: three u32 (x, y, z) at byte `offset` (a multiple of 4) of `args`, a
    // buffer created with BufferUsage::Indirect and in Access::IndirectArgs (a pass declares it so).
    virtual void DispatchIndirect(BufferHandle args, u64 offset) = 0;
    virtual void DispatchRays(u32 width, u32 height, u32 depth) = 0;

    virtual void BuildBlas(AccelStructHandle blas, BufferHandle scratch) = 0;
    // Distinct BLAS, with nonoverlapping scratch ranges in ascending order, each starting on
    // kBlasScratchAlignment. GetAccelStructScratchSize covers both build and refit. One barrier at the end.
    virtual void BuildBlasBatch(std::span<const BlasBuild> builds, BufferHandle scratch) = 0;
    // DeviceCaps::opacityMicromaps: builds an array of micromaps (Device::CreateOpacityMicromapArray) from its data and
    // descriptions, before the BLAS that use it; it ends with a UAV barrier like BuildBlas.
    virtual void BuildOpacityMicromapArray(AccelStructHandle array, BufferHandle scratch)
    {
        (void)array;
        (void)scratch;
    }
    virtual void BuildTlas(AccelStructHandle tlas, std::span<const TlasInstance> instances, BufferHandle scratch) = 0;
    // Builds `tlas` from `count` instances the GPU wrote (kTlasInstanceBytes each, in Access::SRVCompute)
    // at byte `offset` of `instances`. `refit`: refits in place the tree the last build made (TlasDesc::allowUpdate) to
    // these instances instead, faster than a build, but its boxes grow as the instances move apart since that build and
    // rays slow down. A refit takes as many instances as that build, and the same of them inactive (without a BLAS):
    // an instance's transform and BLAS may change, never whether it has one.
    virtual void BuildTlasFromBuffer(AccelStructHandle tlas, BufferHandle instances, u64 offset, u32 count,
                                     BufferHandle scratch, bool refit) = 0;
    // Clustered geometry (DeviceCaps::clusteredGeometry; ClusterOperation). Each result and scratch buffer
    // gets a UAV barrier afterwards, so the next command of the pass may use them.
    virtual void ExecuteClusterOperations(std::span<const ClusterOperation> operations) = 0;
    // Applies the operations the GPU wrote to a partitioned TLAS (PartitionedTlasDesc) in place; `initial`: its first
    // build, every instance inactive before the operations. `ops` holds the PtlasOp entries, `opCount` a u32 that
    // says how many: both in Access::SRVCompute, like the arguments the entries point at (which the pass declares
    // reading); `scratch` in UAVCompute.
    virtual void BuildPartitionedTlas(AccelStructHandle tlas, BufferSpan ops, BufferSpan opCount, BufferHandle scratch,
                                      bool initial) = 0;

    // Raster: binds `target` (in Access::RenderTarget) as the only render target with a full-size
    // viewport and scissor. clearColor == nullptr keeps the contents.
    virtual void BeginRenderPass(TextureHandle target, const float* clearColor) = 0;
    virtual void EndRenderPass() = 0;
    // Raster passes of pipelines from CreateGraphicsPipeline: the targets stay bound until EndRendering().
    virtual void BeginRendering(const RenderingDesc& desc) = 0;
    virtual void EndRendering() = 0;
    // A triangle list of `vertexCount` vertices per instance; the vertex shader fetches them (SV_VertexID).
    virtual void Draw(u32 vertexCount, u32 instanceCount, u32 firstVertex, u32 firstInstance) = 0;
    // Mesh shader thread groups (DeviceCaps::meshShaders).
    virtual void DispatchMesh(u32 groupsX, u32 groupsY, u32 groupsZ) = 0;
    // The group counts read on the GPU: three u32 at byte `offset` (a multiple of 4) of `args`, a buffer with
    // BufferUsage::Indirect in Access::IndirectArgs.
    virtual void DispatchMeshIndirect(BufferHandle args, u64 offset) = 0;

    // Debug markers, visible in PIX / RenderDoc / Nsight.
    virtual void BeginEvent(std::string_view name) = 0;
    virtual void EndEvent() = 0;

    // The backend command list (ID3D12GraphicsCommandList4*, VkCommandBuffer; nullptr on Null) for
    // third-party SDKs such as ImGui or DLSS. Native code may change any pipeline state: the next
    // SetPipeline() re-binds everything this interface relies on.
    virtual void* GetNativeHandle() = 0;
};

struct SwapchainDesc
{
    void* window = nullptr; // HWND on Windows; ignored by the Null backend
    u32 width = 0;
    u32 height = 0;
    Format format = Format::BGRA8_UNORM;
    u32 bufferCount = 3;
    bool vsync = true;
};

// Presentation surface. Not thread-safe: use it from the thread that owns the frame loop.
class Swapchain
{
public:
    virtual ~Swapchain() = default;

    // This frame's back buffer (usage RenderTarget | CopyDst). It is in Access::Present between
    // frames, so transition it to RenderTarget before drawing and back to Present before Present().
    virtual TextureHandle GetCurrentTexture() = 0;
    virtual bool Present() = 0;
    // Waits for the GPU and recreates the back buffers. Handles from GetCurrentTexture() become invalid.
    virtual void Resize(u32 width, u32 height) = 0;
    virtual void SetVsync(bool vsync) = 0;
    virtual const SwapchainDesc& GetDesc() const = 0;
};

// Objects handed to third-party SDKs (ImGui, DLSS). nullptr when the backend has no such object.
enum class NativeObject : u8
{
    Device,                 // ID3D12Device5* / VkDevice
    Adapter,                // IDXGIAdapter1* / VkPhysicalDevice
    GraphicsQueue,          // ID3D12CommandQueue* / VkQueue
    ResourceDescriptorHeap, // shader visible ID3D12DescriptorHeap* holding every bindless index
};

// CPU / GPU descriptor handles (D3D12_CPU_DESCRIPTOR_HANDLE::ptr, D3D12_GPU_DESCRIPTOR_HANDLE::ptr).
struct DescriptorHandles
{
    u64 cpu = 0;
    u64 gpu = 0;
};

// What a GPU crash (a hang the OS times out, a page fault) leaves behind. D3D12: DirectX dump files
// (.dxdmp), which PIX opens and its DxDmp tools read from the command line (docs/architecture.md §9.3).
enum class CrashDumps : u8
{
    Off, // the runtime's defaults: it writes a dump and deletes it again
    // The dump is kept (DeviceDesc::crashDumpDirectory) with the device's account of its recent
    // submissions (Device::DescribeCrashContext); the driver adds what it collects at no cost.
    On,
    // Also what the driver can track at a cost (its high overhead level, shader registers, resources,
    // event markers), DRED's breadcrumbs and page faults, and PIX's events handed to the driver so that
    // the dump has them: slower, for reproducing a crash.
    Full,
};

const char* ToString(CrashDumps dumps);

struct DeviceDesc
{
    Backend backend = Backend::Null;
    bool enableValidation = true;     // D3D12 debug layer / Vulkan validation layers
    bool enableGpuValidation = false; // D3D12 GPU-based validation (slow, catches bindless misuse)
    // Clustered geometry (DeviceCaps::clusteredGeometry) where the device has it (D3D12: with the preview Agility SDK,
    // a preview feature Windows allows in Developer Mode only). Ray queries and ray tracing pipelines then allow
    // clustered BLAS everywhere, which may cost a little traversal speed.
    bool clusteredGeometry = true;
    // Opacity micromaps (DeviceCaps::opacityMicromaps) where the device has them (DXR 1.2); false leaves them out
    // (aircli --no-opacity-micromaps), to compare.
    bool opacityMicromaps = true;
    // Mesh shaders (DeviceCaps::meshShaders) where the device has them; false leaves them out, as on a device without
    // (to test the rasterized passes' fallbacks and the editor's start without the hybrid frame).
    bool meshShaders = true;
    // D3D12: load PIX's GPU capturer (WinPixGpuCapturer.dll of the newest PIX under Program Files)
    // before the device is created, so that PIX can attach to the running process and capture it.
    bool loadPixCapturer = false;
    // D3D12: place resources with tight alignment where the driver supports it. false takes the
    // fallback even then (small Immutable buffers and acceleration structures packed into shared
    // buffers), to test it.
    bool tightAlignment = true;
    bool preferHighPerformanceAdapter = true;
    u32 framesInFlight = 2;
    CrashDumps crashDumps = CrashDumps::On;
    // Where kept crash dumps are copied (created with the first one). Empty: the runtime keeps them in
    // its own folder (D3D12: %LOCALAPPDATA%\CrashDumps).
    std::filesystem::path crashDumpDirectory;
    // Caps the video memory budget the device works with (the OS's when that is smaller; 0: the OS's):
    // leaves room for other applications, and shows how the memory kept for reuse follows the budget
    // on a GPU with room to spare (docs/architecture.md §4.5).
    u64 videoMemoryBudget = 0;
    // Null: refuses the pipelines of this debugName, as a driver refuses a shader it cannot run (to test what a frame
    // does without one).
    std::string refusedPipeline;
};

// Whether the device was lost (D3D12: removed), why, and the crash dump it left.
struct DeviceLost
{
    bool lost = false;
    std::string reason;              // e.g. "DXGI_ERROR_DEVICE_HUNG (0x887A0006), device error: hung"
    std::filesystem::path crashDump; // empty when none was written
};

// What the OS says about video memory (DXGI QueryVideoMemoryInfo / VK_EXT_memory_budget), on D3D12 capped by what the
// other processes hold of the adapter's (BesideOtherProcesses; docs/architecture.md §4.5).
struct MemoryBudget
{
    u64 budgetBytes = 0; // how much the process may use before the OS starts demoting
    u64 usageBytes = 0;  // what the process uses right now (all allocations, not just ours)

    MemoryPressure Pressure() const { return MemoryPressure::Of(usageBytes, budgetBytes); }

    // This budget capped by the adapter's video memory (localBytes) less what the other processes hold resident in it
    // (residentBytes: every process's, this one's usageBytes among them). The OS's budget stays near the adapter's
    // size whatever the others hold, yet once what they and we use exceeds the adapter the OS pages it in and out every
    // frame: beside a desktop holding 3400 of a 12 GB GPU's 11943 MiB, with a budget of 11175 MiB, Zorah using 7130 MiB
    // ran its ray traced passes 8 - 50 times slower. Unchanged where either is not known (0).
    MemoryBudget BesideOtherProcesses(u64 localBytes, u64 residentBytes) const
    {
        if (budgetBytes == 0 || localBytes == 0 || residentBytes == 0)
        {
            return *this;
        }
        const u64 others = residentBytes > usageBytes ? residentBytes - usageBytes : 0;
        const u64 room = localBytes > others ? localBytes - others : 0;
        return {room < budgetBytes ? room : budgetBytes, usageBytes};
    }
};

// Which heaps the OS should page out first when it must page out some of the process's video memory
// (over the budget): those kept for reuse before those the frames use.
enum class ResidencyPriority : u8
{
    Idle, // kept for reuse: the first to go
    InUse
};

struct MemoryStats
{
    GpuMemoryAllocator::Stats perLocation[size_t(MemoryLocation::Count)];
    std::vector<GpuMemoryAllocator::PoolStats> pools; // per memory type, per heap block
    MemoryBudget local;                               // VRAM
    MemoryBudget nonLocal;                            // system memory visible to the GPU
    u32 liveBuffers = 0;
    u32 liveTextures = 0;
    u32 liveAccelStructs = 0;
    u32 livePipelines = 0;
    u64 accelStructBytes = 0;
    u32 bindlessDescriptors = 0; // allocated slots in the bindless heap
    // Pooled recording objects created so far, all queues: allocators come back once the GPU finished
    // their submission, command list objects right after submission (about lists recorded at once).
    u32 commandAllocators = 0;
    u32 commandLists = 0;
};

// One live GPU resource, for memory inspection.
struct ResourceInfo
{
    enum class Kind : u8
    {
        Buffer,
        Texture,
        AccelStruct,
        Heap
    };
    Kind kind = Kind::Buffer;
    std::string name;
    u64 sizeBytes = 0;
    MemoryLocation location = MemoryLocation::DeviceLocal;
    bool placedInHeap = false; // lives inside a CreateHeap() heap (render graph transient memory)
    // Where the memory is: the allocator heap (GpuMemoryAllocator::HeapUsage::id) and the byte offset
    // in it; resources placed in a CreateHeap() heap share that heap's id. 0 when not known.
    u64 heapId = 0;
    u64 heapOffset = 0;
    bool resident = true; // Kind::Heap: false from Device::Evict() until Device::MakeResident()
};

// GPU duration of one BeginEvent/EndEvent scope.
struct GpuTimingScope
{
    std::string name;
    QueueType queue = QueueType::Graphics; // scopes on different queues may overlap in time
    u32 depth = 0;                         // nesting level within its queue
    double beginMs = 0.0;                  // relative to the frame's first timestamp
    double durationMs = 0.0;
};

struct GpuFrameTimings
{
    u64 frameIndex = ~0ull; // ~0: nothing measured yet
    double frameMs = 0.0;   // first timestamp to last timestamp
    // Time some queue was inside a scope: frameMs without the gaps where queues waited, for another
    // queue or for a swapchain buffer (at vsync, a submission that writes one waits on the GPU).
    double busyMs = 0.0;
    std::vector<GpuTimingScope> scopes;
};

// The time covered by at least one scope (the union of their intervals, any queue or depth).
double ComputeBusyMs(std::span<const GpuTimingScope> scopes);

class Device
{
public:
    virtual ~Device() = default;

    virtual Backend GetBackend() const = 0;
    virtual const DeviceCaps& GetCapabilities() const = 0;

    // Resources
    virtual BufferHandle CreateBuffer(const BufferDesc& desc) = 0;
    virtual TextureHandle CreateTexture(const TextureDesc& desc) = 0;
    virtual void DestroyBuffer(BufferHandle buffer) = 0;
    virtual void DestroyTexture(TextureHandle texture) = 0;
    virtual const BufferDesc* GetBufferDesc(BufferHandle buffer) = 0;
    virtual const TextureDesc* GetTextureDesc(TextureHandle texture) = 0;
    // CPU pointer for Upload / Readback / DeviceLocalHost buffers, nullptr otherwise.
    virtual void* GetMappedPointer(BufferHandle buffer) = 0;

    // Placed resources: the render graph aliases transient resources inside one heap.
    virtual AllocationInfo GetTextureAllocationInfo(const TextureDesc& desc) = 0;
    virtual AllocationInfo GetBufferAllocationInfo(const BufferDesc& desc) = 0;
    virtual HeapHandle CreateHeap(u64 size, MemoryLocation location, std::string_view debugName) = 0;
    virtual void DestroyHeap(HeapHandle heap) = 0;
    virtual TextureHandle CreatePlacedTexture(const TextureDesc& desc, HeapHandle heap, u64 offset) = 0;
    virtual BufferHandle CreatePlacedBuffer(const BufferDesc& desc, HeapHandle heap, u64 offset) = 0;

    // Residency of CreateHeap() heaps: page out memory no frame needs for a while, so that it stops
    // counting against the process's video memory budget, and page it back in before it is used.
    //   * Evict(): work submitted after the call must not use the heap's resources (the Null backend
    //     reports barriers on them). The page-out itself waits until the GPU has finished the frames
    //     that may still use the heap; resources may still be placed in an evicted heap.
    //   * MakeResident(): does not block. Work submitted to any queue after the call waits on the GPU
    //     until the heaps are back (D3D12 EnqueueMakeResident). Cancels an Evict() still pending.
    // Heaps start resident; heaps already in the requested state are skipped. A paged-out heap's
    // contents survive, but the OS is free to keep it in video memory while nothing else wants it.
    virtual void Evict(std::span<const HeapHandle> heaps) = 0;
    virtual void MakeResident(std::span<const HeapHandle> heaps) = 0;
    virtual bool IsResident(HeapHandle heap) = 0;
    // Heaps start InUse (D3D12: residency priority high).
    virtual void SetResidencyPriority(std::span<const HeapHandle> heaps, ResidencyPriority priority) = 0;
    // The video memory budget and what the process uses of it, as of the last EndFrame() (cheap: what
    // memory kept for reuse decides with, MemoryBudget::Pressure()). Capped by DeviceDesc::videoMemoryBudget.
    virtual MemoryBudget GetVideoMemoryBudget() const = 0;

    // Bindless views. Indices stay valid until the resource is destroyed.
    virtual BindlessIndex GetBindlessSRV(TextureHandle texture) = 0;
    virtual BindlessIndex GetBindlessUAV(TextureHandle texture, u32 mip = 0) = 0;
    virtual BindlessIndex GetBindlessSRV(BufferHandle buffer) = 0;
    virtual BindlessIndex GetBindlessUAV(BufferHandle buffer) = 0;
    // A constant buffer view (HLSL ConstantBuffer<T> from ResourceDescriptorHeap) of a whole buffer with
    // BufferUsage::Constant whose size is a multiple of 256 bytes: what every thread reads alike, read
    // through the constant cache.
    virtual BindlessIndex GetBindlessCBV(BufferHandle buffer) = 0;
    virtual BindlessIndex GetBindlessSRV(AccelStructHandle tlas) = 0;
    // Raw slots in the bindless heap for code that writes its own descriptors (ImGui textures).
    // FreeBindlessSlot() is deferred like resource destruction.
    virtual BindlessIndex AllocateBindlessSlot() = 0;
    virtual void FreeBindlessSlot(BindlessIndex index) = 0;
    virtual DescriptorHandles GetBindlessDescriptor(BindlessIndex index) = 0;

    // Ray tracing
    virtual AccelStructHandle CreateBlas(const BlasDesc& desc) = 0;
    virtual AccelStructHandle CreateTlas(const TlasDesc& desc) = 0;
    // DeviceCaps::clusteredGeometry. Traced like a TLAS (GetBindlessSRV); built by CommandList::BuildPartitionedTlas.
    virtual AccelStructHandle CreatePartitionedTlas(const PartitionedTlasDesc& desc) = 0;
    // DeviceCaps::opacityMicromaps (none elsewhere): the storage of an array of opacity micromaps, built by
    // CommandList::BuildOpacityMicromapArray; GetAccelStructScratchSize and DestroyAccelStruct take it too.
    virtual AccelStructHandle CreateOpacityMicromapArray(const OpacityMicromapArrayDesc& desc)
    {
        (void)desc;
        return {};
    }
    virtual void DestroyAccelStruct(AccelStructHandle as) = 0;
    // Bytes allocated for the result, including alignment and excluding scratch. Zero on the Null device.
    virtual u64 GetAccelStructSize(AccelStructHandle as) = 0;
    virtual u64 GetAccelStructScratchSize(AccelStructHandle as) = 0;
    // The memory operations within `limits` need (DeviceCaps::clusteredGeometry).
    virtual ClusterOpSizes GetClusterOperationSizes(const ClusterOpLimits& limits) = 0;
    // A buffer's GPU virtual address, for arguments the GPU reads (cluster operations, TLAS instances).
    // The Null backend makes up stable addresses.
    virtual u64 GetGpuAddress(BufferHandle buffer) = 0;
    // A BLAS's, for TLAS instances the GPU writes (BuildTlasFromBuffer).
    virtual u64 GetGpuAddress(AccelStructHandle blas) = 0;

    // Pipelines
    virtual PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) = 0;
    virtual PipelineHandle CreateRayTracingPipeline(const RayTracingPipelineDesc& desc) = 0;
    virtual PipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) = 0;
    virtual void DestroyPipeline(PipelineHandle pipeline) = 0;
    // Of a pipeline created with `async`: whether the driver has refused it. False while it is being created.
    virtual bool IsPipelineRefused(PipelineHandle) { return false; }
    // Waits for this one, or creates it here where no task has begun: whether the driver took it. Any thread.
    virtual bool WaitForPipeline(PipelineHandle pipeline) { return pipeline.IsValid(); }
    // Waits for the pipelines that tasks still create, and takes part in it. Any thread.
    virtual void WaitForPipelines() {}
    virtual u32 GetPendingPipelineCount() const { return 0; } // for a loading screen

    // Presentation
    virtual std::unique_ptr<Swapchain> CreateSwapchain(const SwapchainDesc& desc) = 0;

    // Files read straight into buffers (RHIFileReads.h; D3D12: DirectStorage): nullptr where the device has no
    // reader. The reader must go before the buffers it writes.
    virtual std::unique_ptr<FileReader> CreateFileReader() { return nullptr; }

    // Interop with third-party SDKs (see NativeObject). The pointers are not AddRef'd.
    virtual void* GetNativeObject(NativeObject object) = 0;
    virtual void* GetNativeResource(TextureHandle texture) = 0; // ID3D12Resource* / VkImage
    virtual void* GetNativeResource(BufferHandle buffer) = 0;   // ID3D12Resource* / VkBuffer

    // Commands
    virtual std::unique_ptr<CommandList> CreateCommandList(QueueType queue) = 0;
    // Returns a fence value that completes when the GPU finished these lists.
    virtual u64 Submit(QueueType queue, std::span<CommandList* const> lists) = 0;
    // GPU-side wait, no CPU blocking: work submitted to `waiter` after this call starts once
    // `signaler` has completed `fenceValue` (a value Submit() returned for that queue).
    virtual void QueueWait(QueueType waiter, QueueType signaler, u64 fenceValue) = 0;
    virtual bool IsFenceComplete(QueueType queue, u64 fenceValue) = 0;
    virtual void WaitForFence(QueueType queue, u64 fenceValue) = 0;
    virtual void WaitIdle() = 0;

    // Frame pacing: EndFrame() advances the frame index and releases deferred deletions whose frame
    // the GPU has completed. Call from the thread that owns the frame loop.
    virtual void BeginFrame() = 0;
    virtual void EndFrame() = 0;
    virtual u64 GetFrameIndex() const = 0;
    // Frames the CPU may record ahead of the GPU. Per-frame upload rings need this many + 1 slots.
    virtual u32 GetFramesInFlight() const = 0;

    virtual MemoryStats GetMemoryStats() = 0;
    virtual std::vector<ResourceInfo> GetResourceList() = 0;
    // Releases memory kept for reuse now instead of after its delay: the empty blocks the allocator's
    // pools keep (GpuMemoryAllocator::Config::emptyHeapFrames). EndFrame() already releases them sooner
    // the closer the process is to its video memory budget (docs/architecture.md §4.5); this is for a
    // caller that knows better (an application going to the background). Returns the bytes released.
    virtual u64 ReleaseUnusedMemory() = 0;

    // GPU profiling: when enabled, every BeginEvent/EndEvent pair also writes GPU timestamps.
    // GetGpuTimings() returns the latest frame whose GPU work has completed (a few frames behind
    // the CPU). A frame's are those of the command lists begun between its BeginFrame() and EndFrame():
    // what is submitted between frames, as when a scene is loaded, counts to none. The Null backend
    // reports the scopes with zero durations.
    virtual void SetGpuProfiling(bool enabled) = 0;
    virtual GpuFrameTimings GetGpuTimings() = 0;

    // Command capture for debugging and tests (and for an AI agent inspecting what a frame did).
    // When enabled, every submitted command becomes one human readable line, e.g.
    //   "[Graphics] Barrier tex 'SceneColor' UAVCompute -> SRVCompute"
    // Backends that validate state also emit "VALIDATION: ..." lines, captured or not: they are
    // always collected (TakeCapturedCommands returns them), only the command lines cost recording time.
    virtual void SetCommandCapture(bool enabled) = 0;
    virtual std::vector<std::string> TakeCapturedCommands() = 0;

    // GPU captures for a graphics debugger (D3D12: PIX's capturer, DeviceDesc::loadPixCapturer, or PIX
    // having launched or attached to the process). CaptureGpuFrames captures the next `frames` frames
    // (up to the presents that end them) into `path` (.wpix); false where nothing captures.
    virtual bool CanCaptureGpuFrames() const = 0;
    virtual bool CaptureGpuFrames(const std::filesystem::path& path, u32 frames) = 0;

    // GPU crash diagnostics (DeviceDesc::crashDumps). The device keeps an account of its latest
    // submissions: per queue the fence value each one signals, the passes in it (its command lists'
    // outermost events) and the waits before it, and the last fence values it saw completed. A crash
    // dump carries that account as JSON with the values set here (the scene, the feature chain, the
    // command line): SetCrashContext replaces the value of `key`; values are small, the whole account
    // stays below 2 MiB. DescribeCrashContext returns what a crash dump would carry now. Thread-safe.
    virtual void SetCrashContext(const std::string& key, json::Value value) = 0;
    virtual json::Value DescribeCrashContext() = 0;
    // Whether the device was lost. Once it was, the first call waits (at most about a minute) until the
    // crash dump is written, so that `crashDump` names it.
    virtual DeviceLost GetDeviceLost() = 0;
};

std::unique_ptr<Device> CreateDevice(const DeviceDesc& desc);
const char* ToString(Backend backend);

} // namespace air::rhi
