#pragma once

// Render graph (frame graph): passes declare resource usage, the graph schedules the rest.
//
//   RenderGraph graph(device, &tasks);
//   auto color = graph.CreateTexture({.format = Format::RGBA16_FLOAT, .width = w, .height = h,
//                                     .usage = TextureUsage::UnorderedAccess | TextureUsage::ShaderResource,
//                                     .debugName = "SceneColor"});
//   graph.AddPass("Shade", PassFlags::Compute,
//       [&](PassBuilder& b) { b.Write(color, Access::UAVCompute); },
//       [=](PassContext& ctx) { ctx.cmd.SetPipeline(pso); ...; ctx.cmd.Dispatch(...); });
//   graph.Execute();
//
// Passes declare every resource they touch and how; the graph then
//   1. culls passes whose results nobody consumes,
//   2. computes transient resource lifetimes and aliases them inside one placed heap (resources on
//      different queues too, when the cross-queue waits order their uses); with a
//      TransientResourcePool the heap and the placed resources are reused from earlier frames,
//   3. derives every barrier (passes never write barriers by hand),
//   4. records chunks of passes in parallel (a task and a command list each) and submits them in
//      declaration order, each batch as soon as its chunks are recorded,
//   5. runs AsyncCompute passes on the compute queue, concurrently with graphics work they do not
//      depend on, and inserts the cross-queue waits and hand-over barriers they need.
//
// CPU data reaches the frame through upload memory (an UploadAllocator, kept across frames by
// FrameRunner): AllocateUpload() for data shaders read in place, UploadBuffer() / UploadTexture() /
// UploadToBuffer() for data copied into device-local resources by Copy passes the graph orders like
// any other pass.
//
// Threading: building the graph (Create*/Import*/AddPass/Execute) is single threaded and checked.
// Execute lambdas may run concurrently with each other on worker threads, so they must only use
// their PassContext and data captured by value (or immutable data).
//
// Memory: a graph lives one frame and allocates from a LinearAllocator of its own (pages recycled by
// air::PagePool): its passes, their names, accesses and barriers, the execute lambdas, the transient
// resources' descriptions and every list Compile() and Execute() build. Destroying the graph hands the
// pages back; a steady frame builds its graph without general (heap) allocations of its own.

#include "air/core/Json.h"
#include "air/core/LinearAllocator.h"
#include "air/core/TaskSystem.h"
#include "air/rdg/UploadAllocator.h"
#include "air/rhi/RHIDevice.h"

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace air::rdg
{

using rhi::Access;
class TransientResourcePool;

enum class PassFlags : u32
{
    None = 0,
    Raster = 1 << 0,
    Compute = 1 << 1,
    RayTracing = 1 << 2,
    Copy = 1 << 3,
    NeverCull = 1 << 4, // keep even if no output is consumed (e.g. readback, debug capture)
    // Run on the compute queue, overlapping graphics passes it does not depend on. For Compute,
    // RayTracing or Copy passes whose accesses the compute queue supports (rhi::IsAccessLegalOnQueue).
    AsyncCompute = 1 << 5,
};
AIR_ENUM_FLAGS(PassFlags)

struct TextureRef
{
    u32 id = ~0u;
    bool IsValid() const { return id != ~0u; }
};
struct BufferRef
{
    u32 id = ~0u;
    bool IsValid() const { return id != ~0u; }
};

class RenderGraph;

class PassBuilder
{
public:
    // Read accesses must be read-only (SRV, CopySrc, ...). Write accesses must be writable (UAV, RT, ...).
    // Declaring a UAV write on a resource also covers reading it in the same pass.
    void Read(TextureRef texture, Access access);
    void Write(TextureRef texture, Access access);
    void Read(BufferRef buffer, Access access);
    void Write(BufferRef buffer, Access access);

private:
    friend class RenderGraph;
    PassBuilder(RenderGraph& graph, u32 pass) : mGraph(graph), mPass(pass) {}
    RenderGraph& mGraph;
    u32 mPass;
};

class PassContext
{
public:
    rhi::CommandList& cmd;
    rhi::Device& device;

    // Only resources declared in the pass setup are accessible.
    rhi::TextureHandle Get(TextureRef texture) const;
    rhi::BufferHandle Get(BufferRef buffer) const;
    rhi::BindlessIndex SRV(TextureRef texture) const { return device.GetBindlessSRV(Get(texture)); }
    rhi::BindlessIndex UAV(TextureRef texture) const { return device.GetBindlessUAV(Get(texture)); }
    rhi::BindlessIndex SRV(BufferRef buffer) const { return device.GetBindlessSRV(Get(buffer)); }
    rhi::BindlessIndex UAV(BufferRef buffer) const { return device.GetBindlessUAV(Get(buffer)); }

private:
    friend class RenderGraph;
    PassContext(rhi::CommandList& c, rhi::Device& d, const RenderGraph& g, u32 pass)
        : cmd(c), device(d), mGraph(g), mPass(pass)
    {
    }
    const RenderGraph& mGraph;
    u32 mPass;
};

class RenderGraph
{
public:
    struct Config
    {
        bool enableCulling = true;
        bool enableAliasing = true;
        bool parallelRecording = true;
        u32 passesPerCommandList = 4;
        bool enableAsyncCompute = true; // off: AsyncCompute passes run on the graphics queue
    };

    struct Stats
    {
        u32 passCount = 0;
        u32 culledPassCount = 0;
        u32 barrierCount = 0;
        u32 transientResourceCount = 0;
        u64 transientHeapSize = 0;       // with aliasing
        u64 transientBytesUnaliased = 0; // what it would cost without aliasing
        u32 commandListCount = 0;
        u32 asyncComputePassCount = 0; // live passes on the compute queue
        u32 submissionCount = 0;       // batches submitted (one per run of passes on a queue)
        u32 queueWaitCount = 0;        // GPU-side cross-queue waits
        // Transient memory set up by Execute(): with a TransientResourcePool a frame like the last
        // one creates nothing; without one every frame creates the heap and every resource.
        u32 transientHeapsCreated = 0;
        u32 transientResourcesCreated = 0;
        u32 transientResourcesReused = 0; // placed resources an earlier frame created
        u64 uploadBytes = 0;              // upload memory the frame allocated (AllocateUpload and the Upload* calls)
        u32 uploadCount = 0;              // Upload* calls
    };

    // `pool` keeps transient memory and placed resources from frame to frame, `uploads` upload memory
    // (both must outlive the graph); without them, each frame gets a new heap and new resources, and
    // its own upload memory, released after Execute().
    RenderGraph(rhi::Device& device, TaskSystem* tasks, Config config, TransientResourcePool* pool = nullptr,
                UploadAllocator* uploads = nullptr);
    RenderGraph(rhi::Device& device, TaskSystem* tasks = nullptr) : RenderGraph(device, tasks, Config{}) {}
    ~RenderGraph();

    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;

    // Transient resources: created on first use, memory aliased, released after Execute(). The
    // description moves into the graph (pass a temporary: no copy of its name).
    TextureRef CreateTexture(rhi::TextureDesc desc);
    BufferRef CreateBuffer(rhi::BufferDesc desc);

    // Upload memory for this frame's data, valid until the GPU has finished the frame: shaders read it
    // in place (Allocation::srv, a ByteAddressBuffer, at byte Allocation::offset), as what every pass
    // of the frame reads without declaring it (it never changes while the GPU runs the frame).
    // Thread-safe: a pass may allocate while it records.
    UploadAllocator::Allocation AllocateUpload(u64 size, u64 alignment = 256);
    // A transient buffer holding `size` bytes of `data` (desc.size may be larger; usage gains CopyDst),
    // copied from upload memory by a Copy pass "Upload <name>" that is culled when nothing reads it.
    BufferRef UploadBuffer(rhi::BufferDesc desc, const void* data, u64 size);
    // Writes `size` bytes of `data` at byte `offset` of `buffer`, a buffer of this graph with CopyDst
    // usage (transient or imported), in a Copy pass "Upload <name>": the passes declared before it
    // read the old contents, those after it the new ones.
    void UploadToBuffer(BufferRef buffer, u64 offset, const void* data, u64 size);
    // A transient texture with one mip (usage gains CopyDst) holding `texels`: tightly packed rows of
    // desc.width texels, desc.height rows per slice (3D) or layer (2D array), slice after slice.
    TextureRef UploadTexture(rhi::TextureDesc desc, const void* texels);

    // External resources: `current` is their state now, they are left in `final` after the graph.
    TextureRef ImportTexture(rhi::TextureHandle texture, Access current, Access final);
    BufferRef ImportBuffer(rhi::BufferHandle buffer, Access current, Access final);

    // Keeps a transient resource alive past Execute(). It gets its own
    // committed memory, ends in `final`, and *out receives the handle. The caller destroys it.
    void ExtractTexture(TextureRef texture, Access final, rhi::TextureHandle* out);
    void ExtractBuffer(BufferRef buffer, Access final, rhi::BufferHandle* out);

    // `name` is copied into the graph. The execute callable moves into the graph's memory and is
    // destroyed with the graph.
    template <typename SetupFn, typename ExecuteFn>
    void AddPass(std::string_view name, PassFlags flags, SetupFn&& setup, ExecuteFn&& execute)
    {
        using Callable = std::decay_t<ExecuteFn>;
        Callable* callable = mArena.New<Callable>(std::forward<ExecuteFn>(execute));
        const PassExecute run{[](void* function, PassContext& context)
                              { (*static_cast<Callable*>(function))(context); }, callable};
        const u32 pass = AddPassInternal(name, flags, run);
        PassBuilder builder(*this, pass);
        setup(builder);
    }

    void Compile();
    // Compiles if needed, allocates transient memory, records and submits. Returns the fence value.
    u64 Execute();

    const Stats& GetStats() const { return mStats; }

    // CPU time each live pass spent recording (its execute lambda), valid after Execute().
    struct PassTiming
    {
        std::string name;
        double cpuMs = 0.0;
    };
    std::vector<PassTiming> GetPassTimings() const;
    // Human readable dump of the compiled graph: passes, accesses, barriers, lifetimes, heap offsets.
    std::string DumpText() const;
    // The same as data, for profile reports and tools: passes (queue, submission, barriers, CPU
    // recording time), submissions with their cross-queue waits, final barriers, and resources with
    // their lifetimes and transient heap offsets. Pass and resource fields are indices.
    json::Value DumpJson() const;
    // Graphviz dot of passes and resources (culled passes are grey).
    std::string DumpGraphviz() const;

private:
    friend class PassBuilder;
    friend class PassContext;

    enum class ResourceKind : u8
    {
        Texture,
        Buffer
    };

    struct Resource
    {
        ResourceKind kind = ResourceKind::Texture;
        // The description: the device's for an imported resource (it outlives the frame), else the
        // graph's own copy in its arena. `name` is its debug name.
        const rhi::TextureDesc* textureDesc = nullptr;
        const rhi::BufferDesc* bufferDesc = nullptr;
        std::string_view name;
        bool imported = false;
        bool extracted = false;
        Access initialAccess = Access::None;
        Access finalAccess = Access::None;
        rhi::TextureHandle* extractTextureOut = nullptr;
        rhi::BufferHandle* extractBufferOut = nullptr;

        // Compile results
        bool used = false;
        u32 firstPass = ~0u;
        u32 lastPass = 0;
        // First and last live pass using it on each queue (~0u: none), for ordering uses across queues.
        std::array<u32, size_t(rhi::QueueType::Count)> firstUse = {~0u, ~0u, ~0u};
        std::array<u32, size_t(rhi::QueueType::Count)> lastUse = {~0u, ~0u, ~0u};
        rhi::AllocationInfo allocation;
        u64 heapOffset = ~0ull;
        bool asyncUse = false;            // used by a compute-queue pass
        Access lastAccess = Access::None; // its state after the frame's last use

        // Execute results
        rhi::TextureHandle texture;
        rhi::BufferHandle buffer;
        Access currentAccess = Access::None; // the state the resource is in when the frame starts
        u32 poolEntry = ~0u;                 // TransientResourcePool placement

        bool IsTransient() const { return !imported && !extracted; }
    };

    struct ResourceAccess
    {
        u32 resource;
        Access access;
    };

    // A pass's execute callable, in the graph's arena: no allocation of its own, whatever it captures.
    struct PassExecute
    {
        void (*invoke)(void* callable, PassContext& context) = nullptr;
        void* callable = nullptr;
    };

    struct Pass
    {
        explicit Pass(LinearAllocator& arena)
            : accesses(ArenaAllocator<ResourceAccess>(arena)), barriersBefore(ArenaAllocator<rhi::Barrier>(arena)),
              barrierResources(ArenaAllocator<u32>(arena))
        {
        }
        std::string_view name; // in the arena
        PassFlags flags = PassFlags::None;
        PassExecute execute;
        ArenaVector<ResourceAccess> accesses; // merged: one entry per resource
        bool culled = false;
        ArenaVector<rhi::Barrier> barriersBefore;
        ArenaVector<u32> barrierResources; // resource id of each barrier
        double cpuMs = 0.0;                // recording time, written by the recording thread
        rhi::QueueType queue = rhi::QueueType::Graphics;
        u32 batch = 0;
    };

    // A run of consecutive live passes on one queue: one submission. Batch 0 is an (often empty)
    // graphics prologue: the compute queue starts the frame there (the fork), and it holds transitions
    // the compute queue cannot do before its first batch.
    struct Batch
    {
        explicit Batch(LinearAllocator& arena)
            : barriersAfter(ArenaAllocator<rhi::Barrier>(arena)), barriersAfterResources(ArenaAllocator<u32>(arena))
        {
        }
        rhi::QueueType queue = rhi::QueueType::Graphics;
        u32 begin = 0; // range in mLivePasses
        u32 end = 0;
        // The latest batch of each other queue this one waits for, ~0u for none.
        u32 waitFor[size_t(rhi::QueueType::Count)] = {~0u, ~0u, ~0u};
        // Transitions made at the end of this batch on behalf of a later batch on another queue.
        ArenaVector<rhi::Barrier> barriersAfter;
        ArenaVector<u32> barriersAfterResources;
        bool finalBarriers = false; // the graph's final barriers are recorded at the end of this batch
        bool fork = false;          // the prologue is submitted, even empty: the compute queue waits for it

        bool IsSubmitted() const { return begin != end || !barriersAfter.empty() || finalBarriers || fork; }
    };

    // A list for one frame, in the graph's arena.
    template <typename T> ArenaVector<T> MakeList() { return ArenaVector<T>(ArenaAllocator<T>(mArena)); }
    // `a` and `b` joined, in the arena.
    std::string_view ArenaString(std::string_view a, std::string_view b = {});

    u32 AddPassInternal(std::string_view name, PassFlags flags, PassExecute execute);
    void AddAccess(u32 pass, u32 resource, ResourceKind kind, Access access, bool write);
    void CheckThread() const;
    rhi::Barrier MakeBarrier(const Resource& resource, Access before, Access after, bool discard) const;

    void CullPasses();
    void BuildBatches();
    void ComputeLifetimes();
    void BuildBarriers();
    void ComputeReach();
    void AllocateTransientMemory();
    // Every use of resource `a` happens before every use of resource `b` on the GPU: on one queue
    // by pass order, across queues through the cross-queue waits. Such resources may share memory.
    bool Precedes(u32 a, u32 b) const;
    void RecordRange(rhi::CommandList& cmd, u32 begin, u32 end);

    const Resource& ResourceFor(u32 pass, u32 id, ResourceKind kind) const;

    rhi::Device& mDevice;
    TaskSystem* mTasks;
    Config mConfig;
    std::thread::id mOwnerThread;

    // Everything of this frame below lives here (declared first: it goes last).
    LinearAllocator mArena;
    ArenaVector<Resource> mResources{ArenaAllocator<Resource>(mArena)};
    ArenaVector<Pass> mPasses{ArenaAllocator<Pass>(mArena)};
    ArenaVector<u32> mLivePasses{ArenaAllocator<u32>(mArena)}; // non-culled pass indices in order
    ArenaVector<Batch> mBatches{ArenaAllocator<Batch>(mArena)};
    // Per batch, the latest batch of each queue it starts after (itself on its own queue; ~0u: none
    // of that queue): what the cross-queue waits order, directly or through other batches.
    ArenaVector<std::array<u32, size_t(rhi::QueueType::Count)>> mReach{
        ArenaAllocator<std::array<u32, size_t(rhi::QueueType::Count)>>(mArena)};
    ArenaVector<rhi::Barrier> mFinalBarriers{ArenaAllocator<rhi::Barrier>(mArena)};
    ArenaVector<u32> mFinalBarrierResources{ArenaAllocator<u32>(mArena)};
    rhi::HeapHandle mTransientHeap;
    TransientResourcePool* mPool = nullptr;
    u32 mPoolSlot = ~0u;                          // the pool heap this frame's transients live in
    std::unique_ptr<UploadAllocator> mOwnUploads; // without an UploadAllocator from the caller
    UploadAllocator* mUploads = nullptr;
    std::atomic<u64> mUploadBytes = 0;
    u32 mUploadCount = 0;
    bool mUploadsEnded = false; // Execute() handed the frame's upload memory back (UploadAllocator::EndFrame)
    bool mCompiled = false;
    bool mExecuted = false;
    Stats mStats;
};

} // namespace air::rdg
