# Airender Architecture

> Goal: a renderer that AI can write code for, drive and debug directly. It supports both
> real-time rendering and film-quality offline rendering, should eventually produce cinematic
> video from AI + renderer, and doubles as a testbed for quickly validating graphics algorithms.

This document describes the architecture of the first skeleton. The design follows established
RHI / render graph / task system patterns, simplified to prioritise **thread safety,
debuggability and AI friendliness**.

---

## 1. Layers

```
 apps/aircli            command line driver: render / features / compare, JSON reports
 tools/air.py           developer harness: check / test / run / golden-update / new-feature / layers
      │
 features/<name>        rendering feature plugins: pathtracer (GPU path tracing), example (template) ...
      │                 independent of each other, discovered by CMake, registered by name
 renderer               extension point: RenderFeature, FeatureRegistry, ParameterSet, FrameRunner, GpuScene
      │
 rdg (RenderGraph)      declarative passes: culling, automatic barriers, transient memory aliasing, parallel recording
      │
 rhi                    device abstraction: D3D12 / Vulkan / Null backends, bindless, GPU memory allocator
      │
 core                   task system (Task / Pipe / ParallelFor, lock-free), handle pool, logging, asserts, JSON, images
```

Dependencies point strictly downwards: a layer only depends on the layers below it, `core` knows
no graphics API, and features never depend on each other. `python3 tools/air.py layers` checks
every `#include "air/..."` against this rule and runs in CI.

| Module | Directory | Contents |
|---|---|---|
| Task system | `src/core` | Lock-free work-stealing scheduler: `Launch`, prerequisites, `Pipe`, `TaskEvent`, `TaskInbox`, `ParallelFor`; `LockFree.h` |
| CPU memory | `src/core` | `Memory.h`: the general allocator (mimalloc) with per-thread statistics; `LinearAllocator.h`: recycled pages for one frame's data (§4.7) |
| RHI | `src/rhi` | `Device` / `CommandList` / `Access` states, backends |
| GPU memory | `src/rhi/GpuMemoryAllocator` | TLSF pools per memory type, growing blocks, small-allocation pools, dedicated heaps (§4) |
| Render graph | `src/rdg` | `RenderGraph`, barriers, transient allocator |
| Feature framework | `src/renderer` | `RenderFeature` plugins, `FrameRunner` |
| Path tracer | `src/features/pathtracer` | Progressive hardware ray traced path tracer |

---

## 2. Task System (Multithreading)

Files: `src/core/include/air/core/TaskSystem.h` (scheduler, `Pipe`, `TaskEvent`, `TaskInbox`),
`src/core/include/air/core/LockFree.h` (`IndexStack`, `IndexAllocator`, `MpscStack`).

Everything that runs on more than one thread runs on one scheduler, `TaskSystem::Global()` (the apps
use it; tests may make private ones with given worker counts). Code that is handed no scheduler uses
`TaskSystem::Current()`: the scheduler of the worker it runs on, else the global one. The design aims
at two things: use every core when there is work, and keep threads out of each other's way by
**design** (ownership, pipes, per-thread contexts, hand-over by completion) instead of locks.

### 2.1 Model

- **Task**: `Launch(name, fn, prerequisites, priority)` returns a `TaskHandle`. A task runs once all
  its prerequisites completed; tasks form a DAG. `WhenAll` joins handles without occupying a worker
  (a task without a body completes in place). A `TaskEvent` is a task completed by `Trigger()`: a gate
  other tasks wait for.
- **Priorities**: `High` (frame work somebody waits for: recording, ParallelFor helpers), `Normal`,
  `Background` (loading, baking, shader compiles: long work nobody waits for this frame).
- **Workers**: `TaskSystemDesc::workers` threads (default: one per hardware thread but the caller's),
  `foregroundWorkers` of them (default a quarter) run only High and Normal tasks, so a long Background
  task can never hold them up; the others are background workers that run every priority, Background
  last, at a lower OS priority while they run Background work (Windows). With no background worker the
  foreground ones take Background tasks too.
- **Pipe**: tasks launched through one `Pipe` run one at a time, in launch order (a task with
  prerequisites also waits for them). Launching is lock-free: it exchanges the pipe's last task and
  makes the new one its subsequent. `Pipe::IsInContext()` says whether the calling thread runs one of
  the pipe's tasks: assert it where state belongs to the pipe.
- **TaskInbox**: functions posted from any thread, run by the one thread that pumps it, in posting
  order: how a worker hands a result to the frame thread.
- **ParallelFor**: `ParallelFor(count, fn, batch)` runs on the caller and the workers; batches are
  claimed with an atomic counter (`batch` 0 picks about four per thread). `ParallelForWithContext`
  gives each participating thread its own context (`contexts[participant]`): accumulate there without
  atomics or locks, merge afterwards. Helpers run at High priority, Background inside Background work.

### 2.2 Scheduling (lock-free)

- **Queues**: every worker owns one Chase-Lev deque per priority (Le et al. 2013, fixed 1024 entries):
  it pushes and pops at the bottom (newest first: the subtasks it just made, warm in its caches),
  idle workers steal from the top. Every access to the deque's ends is sequentially consistent (the
  paper's standalone fences are invisible to ThreadSanitizer). Threads that are not workers launch
  into one lock-free inbox per priority (an intrusive stack taken whole); a worker that takes it keeps
  the oldest task and hands the rest to its deque, where others steal them. A full deque overflows
  into the inbox.
- **Order of search**: highest priority first; within a priority: own deque, inbox, steal (from a
  random victim on).
- **Sleeping and waking**: an idle worker spins a little (at most four at once), then sleeps on its own
  wake word (`std::atomic::wait`: a futex / WaitOnAddress, no mutex or condition variable). Before it
  sleeps it sets its bit in a mask of sleepers and searches once more; a launch publishes the task,
  then claims one sleeper's bit that can run its priority (foreground workers first) and wakes it.
  Both sides are sequentially consistent, so either the launcher sees the bit or the sleeper sees the
  task: no lost wake-up, and no thundering herd (one wake per launch). A worker that takes a task
  while more are queued where it found it wakes one more, so a burst spreads over the workers.
- **Tasks**: one allocation each (callables up to 64 bytes and the name are stored inside), intrusive
  reference counts (handles, in flight, queue entries). A prerequisite registers its subsequents in a
  lock-free list that closes when it completes (a late registration sees it closed and counts the
  prerequisite done); the first subsequent it unlocks goes to the completing worker's own deque
  without waking anyone (it runs next, on warm caches).
- **Waiting** (`TaskHandle::Wait`): 1. *retraction*: a task that is queued but not started is run by
  the waiting thread itself (it claims the task with a compare-exchange; the queue's entry is left
  behind, stale); 2. *helping*: a waiting worker runs any task it may run (it must, or waits nested on
  every worker would leave queued work nobody runs), a waiting thread that is not a worker only tasks
  at least as urgent as the awaited one (the frame thread waiting for High recording never picks up a
  Background bake); helping stops 32 waits deep (bounded stacks); 3. spin, then sleep until the task
  completes. A sleeping waiting worker stays registered as a sleeper, so new work still wakes it.
- **Shutdown**: the destructor runs what is queued until nothing is queued or running, then joins the
  workers; tasks still waiting for prerequisites that never complete are reported.

### 2.3 Rules that keep threads out of each other's way

These are how the engine avoids locks; follow them in new code.

1. **One owner per mutable state.** Either one thread (the frame thread owns `FrameRunner`, the
   features, `ParameterSet`, `Scene`), or one `Pipe` (state only pipe tasks touch), or the holder of
   an index taken from a lock-free stack (`IndexStack`: a slot belongs to whoever popped its index).
2. **Hand results over by completion, not by shared state.** A task writes its result into an object
   only it touches until it completes; the owner reads it after `IsCompleted()` / `Wait()` (the
   completion is a release, the check an acquire). `Scene`'s async rebuilds and `ShaderHotReload` work
   this way; `TaskInbox::Post` when the result must run code on the owner's thread.
3. **Per-thread contexts for parallel accumulation**: `ParallelForWithContext`, or one slot per index
   (`std::vector<Result>(count)`, each index writes its own): no atomics, no locks, and the merge is
   deterministic (results in index order, not in finishing order).
4. **Immutable after publication.** Data shared across threads is built first and never changed
   afterwards (`std::shared_ptr<const T>`, e.g. a volume's voxels shared by a build task and the
   scene); changes make a new object.
5. **Publish with one atomic.** A lazily created value is made on the side and published with a
   compare-exchange (the D3D12 descriptor views: the first thread to publish wins, a loser frees its
   copy); lookups are then a single acquire load.
6. **Order by dependencies, not by locks.** "B after A" is a prerequisite or a pipe; submission order
   is the order the frame thread submits in (the render graph records in parallel and submits the
   completed prefix in declaration order).

### 2.4 Where the engine runs in parallel

| Work | How |
|---|---|
| Render graph recording | Each chunk of passes (one command list) records as a High task, resolving its own barriers; the frame thread submits batch after batch in declaration order as soon as a batch's chunks are done, recording itself whatever no worker took yet (retraction). The GPU starts on the first batches while later ones still record (§5). |
| Scene rebuilds (editor) | `Scene::SetAsyncRebuilds`: the sky table, the clouds and the volumes are built as Background tasks from a copy of their description (volumes in parallel with each other); the frame thread keeps drawing the old ones and swaps the new ones in when they finished, uploading them through its own `UploadQueue`. |
| CPU precomputation | Sky tables, cloud bakes, volume bricks, texture decoding of file scenes, CPU reference rendering, network training: `ParallelFor` on the current scheduler (no thread is created per call). |
| Shader hot reload | One Background task compiles every changed shader in parallel (a compiler process per background worker); the result is handed over by the task's completion. |
| RHI lookups while recording | Handle lookups, descriptor views and slots, command allocators and deferred deletes are lock-free (§2.6). |

### 2.5 Measuring

`aircli tasks-bench [--workers N] [--foreground N] [--runs N]` times the scheduler's overheads
(launches, dependency chains, fan-out, ParallelFor batches and latency, pipes from several producers,
nested waits) and prints them with the scheduler's counters (`TaskSystem::GetStats`: executed,
retracted, stolen, helped, sleeps, wakes, deque overflows) as JSON. On a 24-thread machine
(23 workers) it measured, against the earlier scheduler (one mutex-protected queue and a condition
variable notified for every task):

| Benchmark | Before | Now |
|---|---|---|
| 100k independent tasks from the main thread | 1926 ms | 58 ms |
| 10k tasks fanned out from a worker | 552 ms | 5.9 ms |
| Chain of 20k dependent tasks | 38.7 ms | 4.6 ms |
| Pipe, 4 producers x 25k tasks | 509 ms | 24 ms |
| 8 threads x 20k tasks at once | 208 ms | 48 ms |
| ParallelFor, 48 items of ~5 us | 0.50 ms (slower than serial: 0.21 ms) | 0.05 ms |
| Binary tree of 64k tasks with nested waits | stack overflow | 7.4 ms |

### 2.6 Thread-safety contract (whole codebase)

| Object | Rule |
|---|---|
| `TaskSystem` / `TaskHandle` / `TaskEvent` / `Pipe` | Every function may be called from any thread |
| `TaskInbox` | `Post` from any thread; `Pump` only on its owner's thread |
| `rhi::Device` | Every function is thread-safe; resources may be created on any thread; `Destroy*` is deferred until the GPU is done |
| `rhi::CommandList` | **Not** thread-safe: one thread records a list at a time; different lists may be recorded in parallel |
| `rhi::Device::Submit` | Thread-safe; submissions to one queue are serialised in call order |
| `HandlePool` | Thread-safe. `Get` and `Allocate` are lock-free (chunked slots that never move, generation and liveness in one atomic word, a tagged free stack); `Free`, `Modify` and `ForEach` take a structure lock so that iteration never sees a value while it is destroyed |
| Building an `rdg::RenderGraph` | Single threaded (the constructing thread), checked at runtime |
| RDG pass execute lambdas | Run concurrently with other passes on workers: only use `PassContext` and by-value / immutable captures |
| `rdg::UploadAllocator` | `Allocate` from any thread, lock-free (a compare-exchange bumps the current page; one thread swaps in a fresh page when it is full); `EndFrame` / `GetStats` on the frame thread between frames |
| `memory::Allocate` / `Free` (operator new / delete) | Any thread; each thread counts in a block of its own (§4.7) |
| `PagePool` | Any thread, lock-free (a stack of free blocks per size class) |
| `LinearAllocator` | One thread at a time (a render graph's is its building thread's) |
| `renderer::Scene` / `FrameRunner` / `RenderFeature` / `ParameterSet` | Called on the thread that drives the frame loop; parameters change only between frames |
| `renderer::UploadQueue` | Thread-safe; owned by one `Scene` in practice |
| `Profiler` | Thread-safe; each thread records into its own buffer without a lock or an allocation per scope, `EndFrame` reads behind them |

The locks that remain are off the hot paths, each next to what it guards ("guards ..."):

| Lock | Why it stays |
|---|---|
| D3D12 queue submission (`Queue::mutex`) | `ExecuteCommandLists` and the fence `Signal` must happen in one order per queue; taken once per submission, never while recording |
| `GpuMemoryAllocator` pools, packed small-buffer pools | TLSF allocation at resource creation (load time), a mutex per pool so pools do not contend |
| `HandlePool` structure lock | Destruction and diagnostics iteration (see above); lookups never take it |
| Deferred deletes and frame retirement | D3D12: the consumer side, once per frame (`DeferDelete` itself pushes lock-free); the Null device keeps one lock |
| GPU timestamps, captured commands, residency, device-lost state | Profiling and debugging paths, once per command list or frame |
| Null backend validation (`mSubmitMutex`) | The test device validates resource states in submission order, which is serial by nature |
| `Log` | Lines from several threads must not interleave (I/O dominates) |
| `UploadQueue` | Its staging ring is reserved and written under one lock; its only owner is a `Scene` (one thread) |

### 2.7 Next steps

- A submission thread owning the queues (the frame thread would hand finished command lists to it),
  so `Present` and the driver's submission cost leave the frame thread too.
- Parallel graph setup: features add their passes one after another on the frame thread; independent
  features could set up their passes concurrently into per-task pass lists merged in feature order.
- `UploadQueue`: reserve staging with a compare-exchange and copy outside any lock, for parallel
  scene uploads.

---

## 3. RHI (D3D12 + Vulkan)

Files: `src/rhi/include/air/rhi/`

### 3.1 Design points

1. **Handles, not raw pointers**: `BufferHandle`, `TextureHandle`, ... are `{index, generation}`
   value types. They can be printed, compared and passed across threads, and a stale handle is
   reported as an error. This makes AI-driven debugging much easier.
2. **Bindless first**: every shader resource is accessed through an index into the global
   descriptor heap (D3D12 SM 6.6 `ResourceDescriptorHeap`, Vulkan descriptor indexing). A pass only
   puts indices into push constants; there are no root signature or descriptor set layouts to
   manage. New passes need almost no boilerplate, and it is the binding model that AI gets wrong
   least often.
3. **Access states + barriers**: resource state is the `rhi::Access` bit set and a barrier is
   `before -> after`. The D3D12 backend maps them to resource states (`ResourceBarrier`); Enhanced
   Barriers and Vulkan synchronization2 fit the same model. The render graph generates barriers;
   pass code never writes them by hand.
4. **One HLSL source, two bytecodes**: DXC compiles to DXIL (D3D12) and SPIR-V (Vulkan).
5. **Command capture**: after `Device::SetCommandCapture(true)` every submitted command becomes a
   readable line such as `[Graphics] Barrier [tex 'SceneColor' UAVCompute -> SRVCompute]`. The Null
   backend also validates that each barrier's `before` matches the resource's real state and emits
   a `VALIDATION:` line when it does not. AI can see what a frame did, and what went wrong,
   without looking at a screen.
6. **Indirect dispatch**: `CommandList::DispatchIndirect(args, offset)` reads the group counts (three
   u32) from a buffer created with `BufferUsage::Indirect`, which the pass declares as
   `Access::IndirectArgs` (D3D12: `ExecuteIndirect` with one dispatch command signature). The Null
   backend validates the usage and that the buffer is in `IndirectArgs` when the dispatch executes.
7. **Raster passes**: `Device::CreateGraphicsPipeline` (`GraphicsPipelineDesc`: a vertex or a mesh
   shader, optionally an amplification shader, a pixel shader or none, colour and depth formats, depth
   test, write, clip and bias, culling; D3D12 pipeline state streams) and, inside `BeginRendering` /
   `EndRendering` (render targets, a depth texture's array layer, clears), `Draw`, `DispatchMesh` and
   `DispatchMeshIndirect` (one `DispatchMesh` command signature). There are no vertex buffers or input
   layouts: shaders pull vertices bindlessly. Root constants reach every stage. A shader names its stage
   in its first line (`// air-shader-target: vs_6_6`, `ps_`, `ms_`, `as_`); raster stages compile to DXIL
   only. The Null backend checks the targets' states and sizes, the pipeline's kind for the draw and
   the indirect arguments.

### 3.2 Backends

| Backend | Status | Notes |
|---|---|---|
| Null | ✅ working | No GPU; real memory bookkeeping, command capture and barrier validation. Used by unit tests, CI and GPU-less debugging |
| D3D12 | ✅ working | Agility SDK 1.722 preview (1.620 retail without `AIR_D3D12_PREVIEW`), SM 6.6 bindless, DXR 1.1 pipelines (1.2 shader execution reordering when available), Shader Model 6.10 linear algebra (§3.4), graphics + async compute queues, per-queue GPU timestamps, debug layer and DRED with `enableValidation`, GPU crash dumps (DirectX dump files, §9.3) |
| Vulkan | 🚧 stub | Plan: Vulkan 1.3 (dynamic rendering, sync2, timeline semaphores), KHR ray tracing pipeline + ray query |

### 3.3 Queues

There are `Graphics`, `Compute` and `Copy` queues. The render graph submits to Graphics, and to
Compute for passes flagged `PassFlags::AsyncCompute` (§5.4); `renderer::UploadQueue` streams data on
Copy (§4.6).

- `Device::Submit(queue, lists)` returns the fence value the submission signals on its queue.
  `Device::QueueWait(waiter, signaler, value)` makes one queue wait on the GPU until another
  queue's fence reaches `value`; the CPU does not block.
- `IsAccessLegalOnQueue(access, queue)`: the compute queue cannot use, or transition from,
  graphics-only states (render targets, depth, vertex input, pixel-shader reads `SRVGraphics`,
  present); the copy queue only copies. On D3D12 `SRVCompute` maps to
  `NON_PIXEL_SHADER_RESOURCE`, so compute reads are legal on both queues.
- The Null device validates cross-queue use: touching a resource last used on another queue
  without waiting for that use, or using a state the queue does not support, is a `VALIDATION:`
  error. Captured commands carry the queue (`[Compute] Dispatch ...`, `[Graphics] Wait Compute fence 3`).
- GPU timestamps are per queue: each queue has its own query heap and readback buffer (queues
  running at the same time must not write one resource). `GetClockCalibration` maps every
  queue's ticks onto the CPU clock, so `GpuFrameTimings` puts all queues on one timeline and each
  scope names its `queue`. `frameMs` spans the first to the last timestamp; `busyMs` is the time
  some queue was inside a scope (`ComputeBusyMs`). They differ by waits: a queue waiting for
  another, or, at vsync, a submission that writes a swapchain buffer waiting on the GPU for it
  (the editor's last batch, once async compute splits the frame). The editor shows busy time.
- **Command allocators and command lists (D3D12)** are two lock-free pools per queue, not a ring of
  per-frame allocators. A command list takes an allocator and a list object when it begins
  recording. At `Submit` the list object goes straight back to its pool (D3D12 lets a submitted list
  be reset while the GPU still runs it); the allocator goes back with the fence value of its
  submission and is reset only once that fence has completed. The pools grow to what the frames
  need: about one list object per command list recorded at once, and allocators for those times
  the frames in flight. `MemoryStats::commandAllocators` / `commandLists` count them (e.g. sponza,
  3 command lists a frame: 9 allocators, 4 list objects; door with probe GI: its first frame
  records 23 lists at once, later ones 6).
- **Frames in flight**: `DeviceDesc::framesInFlight` (default 2) frames may be on the GPU while the
  CPU records the next one; `BeginFrame` waits for the oldest beyond that (`FrameResult::cpuWaitMilliseconds`).
  Per-frame data that is not fenced on its own (timestamp heaps, TLAS instance rings, the scene's
  host-visible rings) is sized from it; the swapchain has 3 buffers.

### 3.4 Linear algebra (Shader Model 6.10)

Small neural networks (§8.11) multiply on the GPU's matrix units through Shader Model 6.10's
thread-scope matrices (`dx/linalg.h`, the successor of cooperative vectors): each thread multiplies
its own vector by a matrix in memory, and the hardware gathers a wave's.

- **Toolchain** (`AIR_D3D12_PREVIEW`, on by default): the preview Agility SDK (its runtime goes to
  `.\D3D12\`, and the executable exports `D3D12_PREVIEW_SDK_VERSION`) and the preview DXC, which
  compiles only the shaders marked `// air-shader-target: cs_6_10` (with 16-bit types, DXIL only;
  the manifest records each shader's compiler for hot reload and `air.py shaders`). Without it
  those shaders are not built and their features fall back to float32 kernels.
- **Device**: `DeviceDesc::experimentalShaderModels` enables D3D12's experimental shader models
  before the device exists (Windows Developer Mode only; a device that fails with them is created
  again without). `DeviceCaps::linearAlgebra` reports linear algebra tier 1 with what the networks
  use: float16 matrix x vector products, transposed too, float16 outer products accumulated into
  float32 matrices in a buffer. The Null device pretends, so the passes run headless.
- **Layouts**: the optimal layouts (`MatrixLayout::MulOptimal`, `OuterProductOptimal`) are the
  device's own; `Device::GetMatrixSize` gives their sizes and `CommandList::ConvertMatrices` copies
  matrices between layouts and types (source in `SRVCompute`, destination in `UAVCompute`, offsets
  128-byte aligned).
- **What this driver does** (RTX 5070, driver 617.42, Agility SDK 1.721.3-preview), measured with
  standalone probes and `aircli mlp-check`:
  - a ray tracing pipeline whose ray generation shader multiplies crashed when created; the same code
    in a compute shader runs (the cache's trace kernels are compute shaders with inline ray queries);
  - multiplications made only by the threads that took a branch after a loop with breaks returned
    NaN for about 1% of threads, although simple divergence (a branch, an early return, loops of
    different lengths) was exact: the kernels call them with every thread of the wave;
  - float16 x float16 products are summed in float16 blocks (about 7e-4 relative error per output,
    against 1.4e-4 for a single rounding);
  - the debug layer does not validate Shader Model 6.10 shaders (it says so once per pipeline).

### 3.5 Shader language: HLSL, not Slang

Every shader is HLSL compiled by DXC. Slang (a shading language with automatic differentiation,
modules and generics, the language of NVIDIA's neural shading samples) was assessed for the neural
work (§8.11, §8.16, §8.17) and is not needed:

- **What neural rendering needs from the language**: matrix x vector products on the matrix units
  (DXC's `dx/linalg.h`, §3.4), and gradients for training. The networks are small and of one shape
  (`MlpShared.h`), so their backward pass is written by hand once (`MlpGradients.hlsli`) and checked
  against the CPU twin (`aircli mlp-check`); automatic differentiation would save that one file.
- **Third-party code**: LibNTC's shader headers compile with DXC (`Inference.hlsli`; its
  cooperative-vector variant includes `dx/linalg.h` unless compiled as Slang); its only Slang shader
  is compiled into `libntc.dll`. NRD and DLSS ship HLSL or binaries.
- **What Slang would cost**: a second compiler beside DXC (which the preview linear algebra needs
  anyway) in the build, hot reload and `air.py shaders`; and the CPU twins compile the integrator's
  `.hlsli` as C++ (`HlslCompat.h`), which Slang's generics and interfaces would not.
- **When to revisit**: networks of many shapes whose gradients are a burden to write and check by
  hand, or a backend DXC does not reach (Metal). Slang reads HLSL, so `.slang` files could be added
  through a second compiler entry in `AirShaders.cmake` without porting the existing shaders.

---

## 4. Memory Management (GPU and CPU)

Files: `src/rhi/include/air/rhi/GpuMemoryAllocator.h` (video and host-visible GPU memory),
`src/rdg/include/air/rdg/TransientResourcePool.h` (render graph transients across frames),
`src/core/include/air/core/Memory.h` and `LinearAllocator.h` (CPU memory, §4.7).

Three rules run through all of it: memory a frame needs again is **kept and reused** instead of being
allocated again (heaps, placed resources, pages, lists); allocations of different sizes and lifetimes
are **kept apart** so that freeing leaves whole blocks behind instead of holes; and whatever stays
unused is **given back** after a delay, the sooner the closer the process is to its video memory budget
(§4.5). What a frame allocated, and where, is always measurable (§4.8).

### 4.1 Memory types

`MemoryLocation` says where a resource lives:

| MemoryLocation | D3D12 | Vulkan | Used for |
|---|---|---|---|
| `DeviceLocal` | `HEAP_TYPE_DEFAULT` | `DEVICE_LOCAL` | Textures, render targets, BVHs, most buffers |
| `Upload` | `HEAP_TYPE_UPLOAD` | `HOST_VISIBLE \| HOST_COHERENT` | Per-frame CPU constants, upload staging |
| `Readback` | `HEAP_TYPE_READBACK` | `HOST_VISIBLE \| HOST_CACHED` | Screenshots, offline render readback, GPU debug data |
| `DeviceLocalHost` | `HEAP_TYPE_GPU_UPLOAD` (ReBAR) | `DEVICE_LOCAL \| HOST_VISIBLE` | CPU writes straight into VRAM, saving a copy; falls back to Upload when unsupported |

### 4.2 Structure

```
GpuMemoryAllocator           thread-safe; one mutex per pool
  ├─ Pool (memory type key)  D3D12: location × category; placed buffers and textures share one per
  │    │                     location (resource heap tier 2, which the device requires)
  │    ├─ Block              ID3D12Heap / VkDeviceMemory from the backend's IGpuHeapProvider; blocks grow
  │    │    └─ TlsfAllocator  with the pool (video memory 32, 64, 128, 256 MiB ...; host visible 8 ... 64 MiB)
  │    └─ Dedicated          requests ≥ 64 MiB (host visible ≥ 16 MiB): a heap of their own
  └─ Small pool (same key)   requests below 64 KiB: blocks of 1 ... 8 MiB of their own
```

- **TLSF** (Two-Level Segregated Fit): constant-time allocation and free with low fragmentation,
  a common choice for GPU allocators in game engines. It only manages offsets and never touches
  GPU objects, so it can be stress tested on its own (`Tlsf_RandomStress`).
- **Blocks grow with the pool** (`Config::smallerBlockSteps`): a new block is the smallest of preferred
  / 8, / 4, / 2, preferred that is larger than every block the pool has and at least twice the request.
  A small scene no longer reserves a 256 MiB heap per pool for its first megabytes (cornell_box: 896 MiB
  reserved for 115 MiB used before, 66 MiB for 51 MiB now).
- **Fullest block first**: an allocation goes into the resident block with the fewest free bytes that
  holds it (TLSF fails a block in O(1) when its free space is fragmented). Dense blocks fill up, sparse
  ones drain and become empty, so that they can go.
- **Small allocations apart** (`Config::smallAllocationThreshold`, 64 KiB): small buffers (with tight
  alignment, 256-byte granular) and 4 KiB-aligned small textures go to the memory type's small pool.
  Islands of them never sit between large allocations, so freeing the large ones leaves ranges that
  merge.
- **Empty blocks**: a pool keeps at most one empty block, so that freeing and allocating again does not
  create and destroy heaps. `Tick()` (once per frame, in `Device::EndFrame`) releases it after
  `Config::emptyHeapFrames` (300) frames while the budget is relaxed, sooner under pressure, and pages it
  out meanwhile unless the budget is relaxed (§4.5); `Device::ReleaseUnusedMemory()` releases every
  empty block at once.
- **Near the budget**: a pool whose next, larger block would not fit in what is left of the video memory
  budget (`IGpuHeapProvider::GetBudgetRoom`, asked when a block is made, while loading too) stops growing
  its blocks: a larger block would mostly be free memory the OS has to make room for. Blocks only as
  large as each request did worse, with more partly used blocks: sponza at a 400 MiB budget reserved
  1314 MiB in 24 heaps that way, 1234 MiB in 12 heaps now (without a budget: 1234 MiB in 11).
- Placement alignment: D3D12 places a buffer at 64 KiB granularity, so every small buffer (a
  mesh's indices, vertices, BLAS) would take 64 KiB. Where the driver reports
  `D3D12_TIGHT_ALIGNMENT_TIER_1`, every resource is created with
  `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` and sized by `GetResourceAllocationInfo`: buffers take
  their own size at 256-byte alignment (the floor constant buffer views, raw views and
  acceleration structures need), textures what the driver allows (packing them is optional for
  drivers). This applies to the render graph's transients too. The device log line says whether it
  is on (`tight alignment yes`); on Sponza it returns about 14 MiB of the buffer heap.
- Without tight alignment (or with `aircli render --no-tight-alignment`, `DeviceDesc::tightAlignment
  = false`, to test it), small buffers that need no resource state of their own are packed into
  shared buffers, ranges of a TLSF per block (`PackedPool`; blocks start at 256 KiB and double up to
  4 MiB): `BufferUsage::Immutable` device-local buffers, host visible buffers (their heap's state
  is fixed) and acceleration structures (fixed state, UAV barriers). A packed buffer's views,
  copies and GPU address add its offset in the shared buffer; it never gets a transition barrier.
  `Immutable` is the contract that makes that safe under legacy barriers: the buffer is written
  only on the copy queue (`renderer::UploadQueue`; `Scene` uploads all its buffers so), then only
  read. Buffers are promoted from `COMMON` to any combination of read states on first use and
  decay back after every `ExecuteCommandLists`, and they allow one queue to write a range while
  others read different ranges. A copy into an `Immutable` buffer on another queue fails a check
  (D3D12) or reports `VALIDATION` (Null backend). Small textures that are no render target or depth
  buffer are placed at 4 KiB (`D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT`; their most detailed mip
  fits in 16 standard 4 KiB tiles). On Sponza this returns about 9 MiB.
- Third-party resources go through the engine too: NRD's permanent pool (its history) are the device's
  textures, its transient pool transients of the frame's graph (§8.14).
- Statistics: `Device::GetMemoryStats()` reports per memory type and per pool (`PoolStats`, the small
  pool flagged) heaps, reserved and used bytes, allocations, dedicated heaps, the largest free range
  (fragmentation: 1 - largest free / free) and the heaps created and released so far.
- **Not done: moving resources to compact blocks.** A resource's bindless descriptor is read by frames
  already on the GPU and by tables the GPU holds (material texture indices), so a move would need the
  old and new copies alive side by side until every frame that may read the old one finished, and
  read-only resources only. With growing blocks, small pools and fullest-first placement the blocks
  drain on their own; revisit if long editor sessions show fragmented pools (`largestFreeBytes`).

Measured on an RTX 5070 at 1920x1080 (`aircli render --profile`, the report's `vramUsageBytes`), the whole
process's video memory before and after these changes and the transient pool's (§4.3):

| Scene, features | Before | Now |
|---|---|---|
| cornell_box, pathtracer | 888 MiB | 186 MiB |
| sponza, pathtracer nrd taa (real time) | 2479 MiB | 1382 MiB |
| door, pathtracer probe_gi taa | 1642 MiB | 1188 MiB |
| braziers, pathtracer dlss | 1508 MiB | 815 MiB |

### 4.3 Transient memory in the render graph (aliasing and reuse)

Temporary resources created inside the render graph do not use the pools above. Memory is reused
twice: within a frame, by resources whose lifetimes do not overlap, and across frames, by the
transient pool.

**Within a frame** (`AllocateTransientMemory`, after the barriers so the cross-queue waits are
known):

1. each resource records its first and last pass on every queue it is used on;
2. `Precedes(a, b)` holds when every use of `a` happens before every use of `b` on the GPU: on one
   queue by pass order, across queues when `b`'s first pass starts after a wait that covers `a`'s
   last batch (`mReach`: per batch, the latest batch of each queue it is ordered after, through
   chains of waits too);
3. resources are placed in descending size order, each at the lowest offset where it overlaps none
   of the resources alive at the same time (first fit: the first gap they leave that holds it, above
   them all when none does). Two may share memory when one precedes the other. A transient of an async compute pass therefore shares memory with
   graphics transients its waits order it against (e.g. one consumed before the pass's input was
   produced), and with nothing that may run beside it.

The first barrier of a resource carries a `discard` flag: the backend issues an aliasing barrier
and transitions from the barrier's `before` state.

**Across frames** (`rdg::TransientResourcePool`, owned by FrameRunner; `poolTransients = false`
or `aircli render --no-transient-pool` turns it off):

- **One heap for the frames in flight.** A frame takes the most recently used pooled heap that holds
  it, at once, even while the GPU still runs the frame before: consecutive frames share it instead
  of one heap per frame in flight (sponza in real time: 368 MiB instead of 2 x 368 MiB). That is safe
  because a queue runs the frames in order and every transient's first barrier is an aliasing barrier
  (D3D12 waits there for the earlier work on the queue that used the memory), and because a frame's
  queues are joined at both ends: its compute queue starts after its graphics prologue (after every
  earlier graphics batch), and its last graphics batch waits for its compute work. The Null device
  checks it: a discard of placed memory that another queue used last without a wait since is a
  `VALIDATION` error (`RenderGraph_AliasedMemoryReusedOnAnotherQueueNeedsAWait`,
  `RenderGraph_TransientPoolSharesOneHeapAcrossFrames`).
- **Sizes**: heap sizes are multiples of 16 MiB. A frame that outgrows every heap gets a new one with
  12% of headroom (a window being resized does not make a heap every frame), and the idle heaps
  smaller than it go at once; a heap more than twice (and 64 MiB more than) what the frames need for
  240 frames in a row is replaced by one that fits.
- a transient described exactly like one placed at the same offset of that heap before reuses the
  placed resource and its bindless descriptors. The pool remembers the state the frame left it in
  and the graph patches the next first barrier's `before` to it. A transient first used on the
  compute queue that a frame would leave in a graphics-only state ends that frame in common
  (a final barrier), or the compute queue could never take it back.
- the size and alignment a description needs (`GetResourceAllocationInfo`, a driver call) is
  asked once per description and remembered while frames keep asking for it.
- a heap no frame took follows the budget (§4.5): while it is relaxed the heap stays resident until
  its release after 120 frames (`Config::retireAfterFrames`); above 70% of it the heap is evicted after
  30 frames (`Config::evictAfterFrames`), and released, shrunk (the 240 frames above) or given headroom
  less and less the closer the budget; over the budget it is released after the frames in flight and
  new heaps get no headroom. A frame takes an evicted heap back (made resident); frames prefer
  resident heaps.
- placed resources no frame placed for 120 frames are released.

In a steady frame nothing is created: `RenderGraph::Stats` reports `transientHeapsCreated`,
`transientResourcesCreated` and `transientResourcesReused` next to `transientHeapSize` (with
aliasing) and `transientBytesUnaliased`; FrameResult (and its JSON) adds the pool's totals
(`transientPool`). `aircli render --no-aliasing` places every transient in memory of its own, to rule
aliasing out when an image looks wrong.

### 4.4 Deferred release

`Destroy*` only records the request; `EndFrame()` releases objects recorded `framesInFlight`
frames ago, so the GPU never touches freed memory. The graphics and compute queues' work is part of
the frames; the copy queue's is not (§4.6): whoever submits copies keeps their resources alive until
they are done.

### 4.5 Residency and the video memory budget

Memory the process holds counts against its video memory budget (`MemoryStats::local`) while it
is resident. Over the budget the OS demotes memory to system memory, and every pass touching it
then runs at PCIe bandwidth; it may also freeze the process now and then to let other applications
run. Memory that no frame needs for a while is therefore paged out on purpose, and paged back in
before it is used:

| | D3D12 | Null |
|---|---|---|
| `Device::Evict(heaps)` | `ID3D12Device::Evict`, deferred like a release until the GPU has finished the frames that may use the heap | the same bookkeeping; a barrier on a resource in an evicted heap is a `VALIDATION:` error |
| `Device::MakeResident(heaps)` | `ID3D12Device3::EnqueueMakeResident` signals a residency fence that every queue waits for on the GPU: the CPU does not block (without `ID3D12Device3`, `MakeResident` blocks) | cancels a pending eviction, as on D3D12 |
| `Device::SetResidencyPriority(heaps, Idle / InUse)` | `ID3D12Device1::SetResidencyPriority`: video memory heaps start `HIGH`, idle ones (kept for reuse) are `MINIMUM`, so that when the OS must page out some of the process's memory it takes the idle memory first | the same bookkeeping |

**Following the budget.** `Device::GetVideoMemoryBudget()` is the budget and the process's use of it
as of the last `EndFrame()` (one `QueryVideoMemoryInfo` a frame), `MemoryBudget::Pressure()` the use
over the budget (`rhi::MemoryPressure`). Memory kept for reuse, the spare empty block of each
`DeviceLocal` pool (§4.2) and the transient pool's idle heaps (§4.3), follows it:

| Pressure | Memory kept for reuse |
|---|---|
| below 70% (relaxed) | stays resident until its release (an empty block after 300 frames, an idle transient heap after 120): paging it out would only cost a page-in when it is used again |
| 70% to 100% | paged out (an empty block at once, an idle transient heap after 30 frames); the delays (release, eviction, shrinking an oversized transient heap) and a new transient heap's headroom fall linearly to nothing at the budget (`MemoryPressure::Scale`) |
| over 100% | released: an empty block at the next frame, an idle transient heap after the frames in flight; new transient heaps get no headroom |

- Idle memory gets `ResidencyPriority::Idle` as soon as it is idle, at any pressure: when the budget
  drops at once (another application takes video memory), the OS pages it out before what the frames
  use, in the frames until the policy releases it.
- A steady frame keeps nothing idle, so none of this costs it anything: sponza with NRD at 1080p ran
  alike without a cap and with budgets it used 81%, 92% and 138% of (`--vram-budget 1700 / 1500 / 1000`):
  no heap evicted, created or paged in after the first frame, the same GPU time (29.5 to 29.7 ms) and CPU
  time.
- What it cannot give back is the memory the frames use. A working set larger than the budget is
  demoted by the OS whatever we keep (the heaps in use share one priority); the remedy is less memory
  per frame (render scale, fewer or cheaper features).
- `aircli render --vram-budget MIB` (`DeviceDesc::videoMemoryBudget`) caps the budget, to watch the
  policy on a GPU with room to spare (the OS itself demotes nothing there) or to leave room for other
  applications. Every frame's JSON has `videoMemory` (`usageBytes`, `budgetBytes`, `pressure`). Tests
  (Null device): `GpuAllocator_EmptyBlocksFollowTheBudget`,
  `RenderGraph_TransientPoolKeepsIdleHeapsResidentWhileTheBudgetIsRelaxed`,
  `RenderGraph_TransientPoolEvictsIdleHeapsUnderPressure`, `RenderGraph_TransientPoolReleasesIdleHeapsOverTheBudget`.

- The unit is a heap: with bindless resources a command list does not know what its shaders will
  read, so residency is decided per heap by the code that knows a heap is idle, not per command
  list. Who evicts what:
  - the render graph's transient pool: idle heaps as above (`heapsEvicted`, `heapsMadeResident`,
    `evictedBytes` in the frame JSON's `transientPool`), e.g. after a resize, or once an accumulating
    path tracer has converged and stops rendering;
  - `GpuMemoryAllocator`: the spare empty block of each `DeviceLocal` pool, paged in when the resident
    blocks are full (§4.2). Host visible pools stay resident (they are mapped).
- An eviction can be cancelled for free: `MakeResident()` before the deferred page-out ran leaves
  the heap where it was. After the page-out the OS may still keep the memory in place while nothing
  else wants it, so a page-in is cheap until there is real pressure.
- `MemoryStats::perLocation[...].evictedHeapCount / evictedBytes`, `PoolStats` heaps' `resident`
  and `ResourceInfo::resident` (heaps) show what is paged out, in the report JSON, the profile
  page and the editor's memory panel. The `[Residency]` lines of the captured command stream name
  the heaps the application evicted or made resident.

### 4.6 Uploads: the frame's upload memory and streaming on the copy queue

CPU data reaches the GPU in three ways, by how long it lives and how much of it there is:

| | What | For |
|---|---|---|
| `RenderGraph::AllocateUpload(size)` | linear allocation in the frame's upload memory (`rdg::UploadAllocator`) | constants and tables of one frame, read in place by shaders |
| `RenderGraph::UploadBuffer` / `UploadTexture` / `UploadToBuffer` | the same memory, copied into a device-local resource by a `Copy` pass "Upload <name>" | data a frame writes into transient or persistent resources, ordered against the passes around it |
| `renderer::UploadQueue` | a ring of staging memory, copied on the copy queue | loading and rebuilding: scene geometry and textures, volumes, clouds |

**The frame's upload memory** (`rdg::UploadAllocator`, owned by FrameRunner and handed to every
frame's graph; a graph without one makes its own and releases it after `Execute()`):

- pages of 4 MiB of `DeviceLocalHost` memory (D3D12 `GPU_UPLOAD`, video memory the CPU writes over
  ReBAR; `UPLOAD` without it), each with one raw bindless view. An allocation bumps an offset in the
  frame's current page; one larger than a page gets a page of its own, released after the frame.
- `Execute()` ends the frame: its pages come back once the graphics fence of the frame's last
  submission has passed, so the frames in flight write different pages and nothing is overwritten
  while the GPU reads it. Pages unused for 120 frames are released.
- `Allocate` is thread-safe: a pass may allocate while it records (`Execute` hands the pages back
  after the last command list is recorded).
- Shaders read an allocation as `ByteAddressBuffer` at its byte offset (`Allocation::srv`,
  `Allocation::offset`, both through push constants), e.g. probe GI's `GiFrame`
  (`LoadFrame(frameData, frameOffset)`: `buffer.Load<GiFrame>(offset)`, the same layout as a
  structured buffer's element). Such data never changes while the GPU runs the frame, so passes do
  not declare it.
- `RenderGraph::Stats::uploadBytes` / `uploadCount`, and FrameResult's `uploadMemory` (pages, bytes,
  allocations, pages created and released), show what a frame uploads.

This replaces the host-visible rings of `framesInFlight + 1` slots (`DeviceLocalHost` buffers a
feature wrote into directly): with the allocator a feature keeps no per-frame buffers and needs no
slot arithmetic. The scene's material, light and sky rings (written outside the graph, by
`Scene::Update`) still are such rings.

**Streaming** (`renderer::UploadQueue`, thread-safe):

- `WriteBuffer` / `WriteTexture` copy the data into a ring of staging memory (64 MiB of `UPLOAD`
  memory) at once and record the copy; batches are submitted to the copy queue at `Submit()` and
  whenever 8 MiB have accumulated, so the copy engine runs while the CPU fills the ring. When the ring
  is full the writer waits on the CPU for the oldest batch (`Stats::cpuWaits`, `waitMs`): memory
  stays bounded however much is streamed. A write larger than the ring gets its own staging buffer.
  The ring is made by the first write and released once it has been idle for 120 frames (`Trim()`,
  which `Scene::Update` calls every frame): a loaded scene keeps no staging memory (64 MiB of system
  memory before).
- Each write returns a ticket (its batch). `IsComplete(ticket)` polls; `WaitOnGpu(queue, ticket)`
  makes another queue wait on the GPU; `WaitOnCpu(ticket)` blocks.
- The copies leave the resources in `Access::None`: the users transition them on their queue after
  waiting. `MakeAvailable(queue, access)` does both for everything written since its last call: one
  GPU-side wait and one list of transitions. Resources written must be idle (in `Access::None`, no GPU
  work using them); destroying one with copies in flight is an error, so the queue's destructor
  waits for all of them.
- On D3D12 the copy queue's lists carry no transitions: resources there are promoted from `COMMON`
  to the copy states and decay back after the submission (an explicit `COPY_DEST` makes
  `CopyTextureRegion` fail on that queue). The Null device still tracks the transitions, so its
  cross-queue validation (§3.3) catches a use that did not wait for the copies.
- The copy queue is outside the frames (§4.4): frame pacing does not wait for it, so a long stream
  never stalls the frame loop.

`Scene` streams everything through its own `UploadQueue`: the constructor writes the textures and
the geometry, `MakeAvailable(Graphics, SRVCompute)` hands them over, and the acceleration structures
are built on the graphics queue after that wait, without the CPU waiting for anything; `Update()`
streams what it rebuilds (aerial perspective, clouds, volumes) the same way, and the next frame waits
for those copies on the GPU. Before, every texture was a synchronous upload (a staging buffer, a
submission and a CPU wait each) and the geometry went through one staging buffer the size of all of
it. Measured on an RTX 5070 (release, no debug layer), the CPU time to load the scene into GPU memory:

| Scene | Size | Before | Streamed |
|---|---|---|---|
| sponza | 201 MiB | 115 ms | 80 ms |
| helmets | 238 MiB | 104 ms | 79 ms |
| terrain | 56 MiB | 70 ms | 60 ms |

None of them waited for staging memory: the copy queue kept up with the CPU. The synchronous helpers
of `Transfer.h` (`CreateBufferWithData`, `CreateTextureWithData`, readbacks) stay for one-off data
such as a feature's tables at initialization.

### 4.7 CPU memory

Two allocators serve the CPU, by how long the data lives:

| | What | For |
|---|---|---|
| `memory::Allocate` / `Free` (`air/core/Memory.h`) | the general allocator, behind the executables' global `operator new` / `delete` | everything that outlives a frame, and what code allocates without choosing |
| `LinearAllocator` over a `PagePool` (`air/core/LinearAllocator.h`) | bump allocation in pooled pages, all freed at once | data of one frame: the render graph, frame lists |

**The general allocator.** `air_use_engine_allocator(target)` (CMake) gives an executable the engine's
global `operator new` / `delete` (`src/core/src/OperatorNew.cpp`; aircli, aireditor and air_tests take
it), which call `memory::Allocate` / `Free`:

- Backend: mimalloc (`AIR_MIMALLOC`, on by default; off under the sanitizers, which watch the C runtime's
  allocations): size classes in pages owned by the allocating thread, so the common path takes no lock and
  shares no cache line; a free from another thread goes back to the owner lock-free; pages that empty
  are returned to the OS after a short delay, so a long session does not fragment the process heap.
  Without it the C runtime's allocator (`memory::GetBackendName()` says which).
  `memory::ReleaseCachedMemory()` gives the backend's free memory back at once.
- Statistics: every thread counts its allocations, frees and bytes in a 64-byte block of its own (a
  plain load and store, no read-modify-write); `memory::GetStats()` sums the blocks of all threads,
  `GetThreadStats()` is the calling thread's. FrameRunner reports what a frame took
  (`FrameResult::cpuMemory`: allocations and bytes of every thread and of the frame thread, the
  process's live allocations), the editor's Memory panel plots allocations per frame.
- Memory third-party code allocates with `malloc` (ImGui, stb_image, ufbx) stays with the C runtime: the
  two never mix, as every allocation is freed by its own allocator.

**One frame's data.** `PagePool` keeps blocks of 64 KiB (pages) up to 16 MiB in power-of-two size
classes, one lock-free stack of free blocks per class (`IndexStack`): taking and returning a block never
touches the general allocator once the pool is warm; free blocks beyond 64 MiB go back to it.
`LinearAllocator` bumps a pointer through pool pages; `New<T>()` also remembers `T`'s destructor;
`Reset()` (or its destructor) runs the destructors, newest first, and returns every block. A request
larger than half a page takes a pool block of its own. `ArenaAllocator<T>` / `ArenaVector<T>` put
standard containers in one (`deallocate` does nothing: the arena frees everything).

- **The render graph** allocates from a `LinearAllocator` of its own (§5): its passes and their names,
  accesses and barriers, the execute lambdas (whatever they capture), the transient resources'
  descriptions and every list `Compile()` and `Execute()` build. Imported resources refer to the
  device's description instead of copying it. Destroying the graph hands the pages back.
- Per-frame state that is not the graph's keeps its memory instead: FrameRunner's `Blackboard` keeps its
  slots' entries from frame to frame (`Clear()` unsets them), the D3D12 backend keeps a command list's
  pass names with the pooled list object, `Submit` uses lists of the calling thread, `Barriers()`
  translates on the stack, the crash context (§9.3) keeps a ring of submissions and stores every pass
  name once, and the union of the features' consumed slots is rebuilt only when it changes.
- Formatting text costs allocations: the command stream (`SetCommandCapture`), graph dumps
  (`FrameRunnerDesc::captureGraph`, or `FrameRunner::RequestGraphDump()` for one frame) and the profile
  (`--profile`) are only made when asked for.

Measured (RTX 5070, release, the last 10 of 120 frames at 1920x1080, without `--profile`), general
allocations per frame:

| Scene, features | Before | Now |
|---|---|---|
| cornell_box, pathtracer | 153 | 4 |
| sponza, pathtracer nrd taa (real time) | 800 | 43 |
| door, pathtracer probe_gi taa | 2093 | 49 |
| braziers, pathtracer dlss | 533 | 22 |

What remains is one command list object and one task per recorded chunk of passes, the features'
`ConsumedSlots()` lists and a few allocations in features' `AddPasses` (`--alloc-sites` lists them).

### 4.8 Measuring memory

| Question | Where |
|---|---|
| What the process holds of video memory, and the budget | report frame `videoMemory` (usage, budget, pressure; always), `memory.vramUsageBytes` / `vramBudgetBytes` (`--profile`), editor Memory panel; `--vram-budget MIB` caps the budget (§4.5) |
| Reserved against used per pool, fragmentation | report `memory.pools[]` (`reservedBytes`, `usedBytes`, `largestFreeBytes`, `smallAllocations`, per heap `largestFree`), profile page heap map (`--html`) |
| Heaps made and released over a run | report `memory.locations.*.heapsCreated` / `heapsReleased` |
| Transient memory of a frame and of the pool | report frame `transientHeapBytes`, `transientBytesUnaliased`, `transientPool` |
| General allocations of a frame | report frame `cpuMemory` (always), editor Memory panel |
| Where a frame's allocations come from | `aircli render --alloc-sites N`: the last frame's N busiest call stacks with functions and lines (the report's `allocationSites`; build with symbols, e.g. Debug, to see names) |
| Whether aliasing is to blame for a wrong image | `aircli render --no-aliasing` against the same run without it |

---

## 5. Render Graph (Easy Pass Authoring)

File: `src/rdg/include/air/rdg/RenderGraph.h`

### 5.1 Writing a pass

```cpp
rdg::RenderGraph graph(device, &tasks);
auto color = graph.CreateTexture({.format = Format::RGBA16_FLOAT, .width = w, .height = h,
                                  .usage = TextureUsage::UnorderedAccess | TextureUsage::ShaderResource,
                                  .debugName = "SceneColor"});
auto out = graph.ImportTexture(backbuffer, Access::None, Access::Present);

graph.AddPass("Shade", PassFlags::Compute,
    [&](PassBuilder& b) { b.Write(color, Access::UAVCompute); },          // declare: writes color
    [=](PassContext& ctx) {                                               // execute: record commands only
        ShadeConstants c{.output = ctx.UAV(color)};
        ctx.cmd.SetPipeline(shadePso);
        ctx.cmd.PushConstants(&c, sizeof(c));
        ctx.cmd.Dispatch((w + 7) / 8, (h + 7) / 8, 1);
    });
graph.AddPass("Present", PassFlags::Compute,
    [&](PassBuilder& b) { b.Read(color, Access::SRVCompute); b.Write(out, Access::UAVCompute); },
    [=](PassContext& ctx) { ... });
graph.Execute();
```

A pass author does two things: **declare which resources are used and how**, and **record draw
/ dispatch commands**. Everything else is automatic:

| Automatic | Details |
|---|---|
| Culling | Reverse walk: passes whose outputs nobody consumes are removed (`NeverCull` keeps them) |
| Barriers | State changes derived in declaration order; consecutive UAV writes get UAV barriers; imported resources end in their requested final state |
| Transient resources | Created on first use, memory aliased, released (deferred) after execution |
| Parallel recording | Live passes are split into chunks of `passesPerCommandList`, each chunk is recorded into its own command list by a High priority task that also resolves its barriers, and batches are submitted in declaration order as soon as their chunks are recorded: the GPU starts on the first batches while later ones still record, and the frame thread records whatever chunk no worker took yet (§2.4) |
| Async compute | Passes flagged `AsyncCompute` run on the compute queue; cross-queue waits and hand-over barriers are inserted (§5.4) |
| Cross-frame resources | `ImportTexture` (external resources) / `ExtractTexture` (keep a transient resource for the next frame, e.g. TAA history, path tracing accumulation) |
| Memory | The graph lives one frame in a `LinearAllocator` of its own (§4.7): passes, names, accesses, barriers, the execute lambdas and the transient descriptions (`CreateTexture` takes its description by value: pass a temporary and its name is not copied). A steady frame builds its graph without general allocations |

### 5.2 Debugging and error messages (for AI)

- Checked at declaration time: a read declared with a writable state, a write declared with a
  read-only state, a missing usage flag (e.g. a UAV write on a texture created without
  `UnorderedAccess`), one pass using one resource in two different states. Every message names
  the pass and the resource.
- Checked at execution time: using a resource that was not declared in setup is an error.
- `DumpText()`: per pass state, barriers, reads and writes; per resource lifetime and heap offset;
  with async compute, the submissions: queue, passes, waits and hand-over barriers, e.g.
  `(3) Graphics: [3], waits for (2), final barriers`.
- `DumpGraphviz()`: a dot graph (culled passes grey, imported resources blue, extracted resources green).

### 5.3 Explicit dependency declaration

Some render graphs reflect resource dependencies from shader parameter structs. Here passes
declare them explicitly through `PassBuilder`: no macros or reflection, shorter
code, and easier for AI to get right. Code generation on top of the shared HLSL/C++ headers can
later keep push constant structs and declarations in sync automatically.

### 5.4 Async compute

Flag a compute pass `PassFlags::Compute | PassFlags::AsyncCompute` and it runs on the compute
queue, overlapping the graphics passes around it. Good candidates depend on little and are
needed late: the example feature's pattern today; BVH refits, light structure builds and
denoiser pre-passes later. The pass is written as usual, except that it may only use states
the compute queue supports: `AddPass` rejects `AsyncCompute | Raster`, and `Read`/`Write` reject
graphics-only accesses on an async pass.

The graph schedules it in `Compile()`:

1. **Batches**: live passes are split, in declaration order, into runs on one queue; each batch
   is one submission (its command lists still record in parallel). Batch 0 is a graphics
   prologue without passes.
2. **Fork**: the first compute batch waits at least for the prologue, which is then submitted
   even when empty. Without it, a compute batch with no graphics input starts as soon as it is
   submitted, while the graphics queue (frames in flight behind the CPU) may still be on the
   previous frame and using an imported resource the batch writes (a LUT, a reservoir buffer).
   With it, compute work overlaps this frame's graphics passes, and a frame's GPU timings
   (first to last timestamp) cover only that frame.
3. **Waits**: a use of a resource waits for its last write or change of state on another queue
   (read after write); a write or a change of state also waits for every read on the other queues
   since then (write after read). Reads that leave the state as it is run side by side on both
   queues (the volume probes read the shadow maps on the compute queue while the trace reads them
   on the graphics queue, §8.13), and so does the first use of an imported resource in the state
   its import declared. Waiting for a later batch of a queue covers its earlier ones, so a batch
   keeps one wait per queue.
4. **Hand-over**: a transition the compute queue cannot make (e.g. `RenderTarget -> SRVCompute`)
   is recorded at the end of the graphics batch that used the resource last (the prologue for an
   imported resource), and the compute batch waits for that batch.
5. **Join**: the graph's final barriers are recorded on the graphics queue after it waits for the
   last compute batch (an epilogue batch is added when needed), so the frame's graphics fence and
   imported resources' final states include the compute work. The next frame's graphics passes
   therefore come after this frame's compute work, and its compute passes after the fork.
6. **Memory**: a transient touched by an async pass shares memory only with transients the waits
   order it against (§4.3).

`DumpText()` prints the schedule under `Submissions:`, one line per submission, e.g.
`(0) Graphics: fork`, `(1) Graphics: [0] [1]`, `(2) Compute: [2], waits for (0)`,
`(3) Graphics: [3], waits for (2), final barriers`.

`RenderGraph::Config::enableAsyncCompute = false` runs async passes on the graphics queue in
declaration order, for A/B timing: `aircli render --no-async-compute`, or the editor's Debug >
Frame > Async compute. `Stats` has `asyncComputePassCount`, `submissionCount` and
`queueWaitCount` (frame JSON: `asyncComputePasses`, `submissions`, `queueWaits`). The editor's
GPU profiler draws one lane per queue; `aircli render --profile --report r.json` writes every
GPU scope with its `queue`, `beginMs` and `ms`, so overlap can be checked from the report.

---

## 6. Extensibility: Render Features

Files: `src/renderer/include/air/renderer/`

In a graphics testbed the most common change is "add a new effect". That is designed to happen
**without touching core code**:

```cpp
class MyFeature final : public renderer::RenderFeature {
public:
    MyFeature() { mParameters.Add("strength", &mStrength, "Effect strength", 0.0f, 10.0f); }
    bool Initialize(const renderer::FeatureInitContext& ctx) override;  // pipelines, persistent resources
    void AddPasses(renderer::FrameContext& ctx) override;               // add this frame's passes
    json::Value GetStatus() const override;                             // optional: state for reports
};
namespace air::features {
void Register_my_feature(renderer::FeatureRegistry& r) { r.Register({"my_feature", "...", [] { ... }}); }
}
```

| Component | Role |
|---|---|
| `RenderFeature` | One self-contained rendering technique: its C++, shaders and tests live in `src/features/<name>/` |
| `FeatureRegistry` + `air_add_feature()` | CMake scans `src/features/*` and generates `RegisterBuiltinFeatures()`; a new directory is a new feature |
| `ParameterSet` | Typed, range-checked, documented parameters; `--set feature.param=value` on the CLI, listed in reports |
| `FrameRunner` | Per frame: create the render graph → import the output texture → run features in order → execute → collect stats / commands / validation errors. The app, tests and harness all use this one path |
| `GpuScene` | Scene data features read (TLAS, instances, materials); features never own scene resources |

Features run in the order they were added and write the same output texture, so a later feature
can post-process an earlier one (e.g. `--features pathtracer,example`).

New feature: `python3 tools/air.py new-feature <name>` generates a complete skeleton (including
tests) from `src/features/example`; it builds and runs immediately.

---

## 7. AI Iteration Harness

Goal: after changing a line of code, an AI (or a human) learns **with one command** whether it is
right and, if not, what is wrong, without a GPU and without looking at a screen.

| Tool | Command | Output |
|---|---|---|
| Gate | `python3 tools/air.py check [--full]` | `ok/FAIL` per step, the tail of the output on failure, `--json` summary, exit code |
| Unit tests | `python3 tools/air.py test [filter]` | Tests for core / rhi / rdg / renderer / every feature, all on the Null backend |
| Render | `python3 tools/air.py run -- render ... --report r.json` | JSON report: per-frame pass / barrier / aliasing stats, feature parameters and status, validation errors, memory leaks after shutdown |
| Command stream | `aircli render --dump-commands` | Every GPU command of a frame (barriers, dispatches, events) with resource names |
| Snapshots | `tests/golden/*.txt` + `air.py golden-update` | Render graph and command stream of reference scenarios; any behaviour change is a reviewable text diff |
| Image comparison | `aircli compare ref.pfm test.pfm --diff d.ppm` | rmse / psnr / max error / differing pixel fraction (JSON) and a diff heatmap |
| Flicker | `aircli flicker image.ppm --map m.ppm` | Of the frames `render --output-frames N` wrote: the pixels and spots that change from frame to frame or slowly, the strongest spots' boxes (JSON) and a map |
| Neural network kernels | `aircli mlp-check --backend d3d12` | The GPU's float32 and linear algebra network kernels against the CPU's: outputs, input and weight gradients (JSON, exit 1 when they disagree; §8.11) |
| Scaffolding | `air.py new-feature <name>` | New feature skeleton |
| Conventions | `air.py format` / `tidy` / `layers` | Formatting, static analysis (naming + bug patterns), module layering |

Principles:

1. **Everything is text**: handles print, commands are captured, the render graph dumps, memory
   is accounted for, reports are JSON.
2. **Null backend + validation**: wrong barrier states, undeclared resource use, missing usage
   flags and out-of-range parameters all fail with the pass / resource / parameter name.
3. **Determinism**: parallel and serial recording produce identical command streams; golden
   snapshots contain no timing or thread information.
4. **Meaningful exit codes**: 0 passed, 1 a check failed (validation error, leak, image
   difference over threshold), 2 usage or environment error.
5. **CI runs the same commands**: `.github/workflows/ci.yml` calls `tools/air.py`, so passing
   locally means passing in CI.

Image tests: `Image` reads and writes PFM (linear HDR, exact) and PPM (8-bit preview).
`render --output` reads the final frame back; `aircli compare` measures rmse / psnr against a
reference (see §8.3). For what happens over time in real time (temporal filters, denoisers):
`--output-frames N` also writes the N - 1 frames before the last (`image.<frame>.pfm`), and
`--camera-motion RIGHT,UP,FORWARD[,YAW[,PITCH[,FRAMES[,START]]]]` moves the camera every frame (metres
along its own axes, degrees; for FRAMES frames, then it holds; after standing still for START frames, so
that what the move changes is told apart from what still converges after the first frame). Flicker is the
change between a static camera's frames; trails are the difference between a moving camera's frame and a
static camera's at the same place (§8.13). `aircli flicker IMAGE.ppm` reads the frames `--output IMAGE.ppm
--output-frames N` wrote (96 after the image has converged) and reports, per pixel of the displayed frame and
of 255, at three paces: `flick` (the mean of |x(t) - (x(t-1) + x(t+1)) / 2|: what changes from one frame to the
next), `wide` (the same over frames 8 apart: what repeats every few frames, a cycle of the frame's jitter or of
work spread over frames; the pace the eye is most sensitive to, and what a capture of the running editor every
60 ms sees) and `swing` (the deviation of its means over eighths of the sequence: what changes slowly); the
pixels that flicker (flick or wide above `--threshold` 1.5, or swing above twice that) and their 8-connected
spots of 6 pixels or more, the strongest with their boxes (`core/Image.h`'s `FlickerMeter`; `--map` writes
flick, swing and wide as an image's red, green and blue, `--ignore-bottom ROWS` leaves an overlay out). An
image's means hide a few spots that flash, and those are what the eye finds: judge a real-time chain by its
spots against the chain it should look like, both from the same camera (§8.21 *History*: 868 spots where a ray
traced frame had 121; counted without `wide`, 258 against 67, and most of what was left in the end went
unseen: 30 spots where there were 325).

---

## 8. GPU Path Tracer (Physically Based, Energy Conserving)

Files: `src/features/pathtracer/` (shaders in `shaders/`, tests in `tests/`). Registered as the
`pathtracer` feature with parameters `spp`, `maxBounces`, `targetSamples`, `accumulate`, `guides`,
`nee`, `lightTreeBounces`, `cloudEvents` (§8.10), `volumeEvents` (§8.12), `volumeMarch` and the other
`volume*` (§8.13), `restir*` (§8.7), `nrc*` (§8.11), `furnace`, `debugView`, `ser` and `debugScale`.

### 8.1 Units and scene

- Metres for distance, radiance in nits (cd/m²). Emissive materials store a color normalized to
  luminance 1 times an intensity in nits; the environment is a constant radiance.
- Camera exposure follows photographic EV100: `exposure = 1 / (1.2 * 2^EV100)`. The Cornell box
  (3000 nit light) uses EV100 8.
- `renderer::Scene` uploads a `SceneDesc` (meshes, instances, materials, camera, environment):
  device-local vertex/index buffers, one BLAS per mesh and a TLAS. Materials, the light list and
  the per-instance light offsets live in per-frame upload rings so they can be edited live;
  `GpuScene::version` changes whenever a frame's data must be re-accumulated.
- The light list holds the triangles of emissive instances only (all of an instance's triangles,
  in order), so it costs nothing for the non-emissive bulk of a large scene. `instanceLights[i]`
  is instance i's first entry or `kInvalidIndex`; the integrator looks up a hit emitter's entry
  (for its MIS light pdf) as `instanceLights[instance] + primitive`. Making a material emissive in
  the editor rebuilds both in the next ring slot.
- Built-in scenes (`MakeBuiltinScene`, `--scene NAME`, the editor's scene list), all procedural and
  deterministic (fixed-seed PCG, no assets):

  | Scene | Content | What it tests |
  |---|---|---|
  | `cornell_box` | the 2 m box, 3000 nit panel, tall box, gold sphere | default; GPU vs CPU reference |
  | `furnace` | spheres of roughness 0..1 in a uniform environment | energy conservation (`furnace=1`) |
  | `veach_mis` | 4 glossy plates, 4 spherical lights of equal power, r = 3 cm..90 cm | MIS: NEE and BSDF sampling each fail somewhere |
  | `material_grid` | white / red / gold spheres, roughness 0..1, one area light | BSDF appearance |
  | `sphere_field` | ~2400 instances of 2 meshes, 32 materials, physical sky and sun | TLAS scale, dynamic range, light imbalance |
  | `many_lights` | hall with 66 panels + 300 LEDs, radiance over 2 orders of magnitude | light selection (baseline for many-light sampling) |
  | `door` | light reaches the camera's room only through a door left ajar | indirect-dominated transport |
  | `terrain` | 2.1M triangle height field, lake, physical sky and sun | dense geometry, BLAS build and memory |
  | `sunset` | a plain, two spheres and five pillars under a sun 4 degrees high | the physical sky (§8.9), long shadows |
  | `cumulus` | a 4 km meadow, a farmstead and trees under fair-weather cumulus | volumetric clouds (§8.10): their light, shadows, cost |
  | `smoke` | smoke rising from a brazier in a walled yard, the low sun behind it | volumes (§8.12): scattering, NEE in a medium, its shadow |
  | `braziers` | three overlapping plumes over braziers at dusk, a lantern among them | several volumes and light groups near them (§8.13) |
  | `textured` | a courtyard corner of tiles, bricks and riveted metal plates in the afternoon sun | material textures and normal maps (§8.15), neural texture compression (§8.16) |
  | `coated` | the courtyard with clear coats: red car paint, blue lacquer, amber-lacquered tiles, coated plates | clear coats and their network (§8.17) |
  | `car_paint` | candy red, gold pearl, midnight blue, silver and solid black paints on a stretched body and five spheres | metallic flakes under clear coats and the network's flake inputs (§8.17) |
  | `subsurface` | marble, jade, skin and wax balls and a thin jade slab against a low sun behind them | subsurface scattering: light carried beneath surfaces, through thin parts and from lit backs (§8.20) |

  Daylight scenes use the physical sky (§8.9), whose sun has the real angular radius and
  luminance, so they use daylight exposure (EV100 14..15; 11.5 for the low sun of `sunset`).
- File scenes (§8.18; `MakeScene` and `SceneNames` cover both kinds), made from model files that
  `python3 tools/air.py fetch-scenes` downloads into `.deps/scenes`:

  | Scene | Content | What it tests |
  |---|---|---|
  | `picapica` | SEED's PICA PICA assets: a toy factory of plastic machines, pallets, books and seven robots around the mini diorama, on a table in the afternoon sun (886k triangles, 592 instances) | real assets, many small parts and materials, decals (cutouts), emissive LEDs, a clear coat |
  | `sponza` | the Sponza atrium under the sky through its open roof (262k triangles, 25 texture sets) | textures and normal maps at scale, cutout foliage, indirect light in arcades |
  | `helmets` | the flight, damaged and sci-fi helmets of the glTF sample assets on plinths (134k triangles) | physically based texture sets (metal, roughness, normal maps) |
  | `zorah` | NVIDIA's Zorah: a palace courtyard with gardens and the mountains around it, under its demo's sun 45 degrees high (1.63 billion triangles, 18.9 billion instanced, 16,917 instances; geometry only) | clustered geometry (§8.22): levels of detail, streaming, cluster BLAS and TLAS builds every frame |
  | `zorah_courtyard` | the same without the mountains (its authors' advice for measuring ray tracing) | the courtyard's own cost |

### 8.2 Integrator

The integrator is written once in `shaders/Integrator.hlsli` and `shaders/Bsdf.hlsli` and compiled
both as HLSL and as C++ through `air/renderer/shader/HlslCompat.h` (see coding standards §8). The
GPU path tracer and the CPU reference renderer therefore run the same code; only the hooks
(`TraceClosest`, `TraceVisible`, `LoadInstance`, `LoadMaterial`, `LoadLight`, `BsdfLutLoad`, ...)
differ.

- **BSDF**: GGX with height-correlated Smith G2, sampled with visible normals (spherical caps).
  Kulla-Conty multiple scattering restores the energy lost by single-scatter microfacets; the
  dielectric is a GGX coat (F0 = 0.04) over a Lambert base that receives exactly the energy the coat
  did not reflect. A white material reflects 100% at every roughness and angle (white furnace).
  The albedo tables are built on the CPU at startup (`GetBsdfLut`) and uploaded once.
- **Shading normals** (`EvaluateSurfaceBsdf`, `SampleSurfaceBsdf`): where the shading normal (the
  interpolated one, or a normal map's) leans away from the triangle's, part of the diffuse lobe points
  below the surface, where no light comes from. That part is mirrored in the surface's plane back
  above it (the reflection off a facet of Schuessler et al.'s microfacet-based normal mapping, 2017,
  with the surface as the facet): a direction above the surface also gets the diffuse lobe's value and
  pdf at its mirror image, and a diffuse sample below the surface is mirrored, so sampling, evaluation
  and MIS agree. White furnace, CPU reference at 128 bounces: `textured` -1.76% -> -0.58%, `terrain`
  -0.19% -> -0.03%, `sphere_field` -0.19% -> -0.15% (mostly metal). Mirroring the specular lobes too
  kept all of it (-0.04%, -0.001%, -0.05%) but takes a second evaluation of the whole BSDF, which cost
  every kernel 5-7% of its frame in registers (17% with coats), also where nothing is mirrored; the
  diffuse lobe's mirror costs nothing measurable (`coated` +4%). Coated materials are not mirrored.
- **Light transport**: next event estimation over emissive triangles chosen by power, combined
  with BSDF sampling by the power heuristic (MIS). Emitters are one sided (front = `cross(e1, e2)`).
  The light list is also a Walker/Vose alias table, so choosing a light is O(1) (one or two loads)
  whatever the light count; the alias decision uses its own random number, so the selection
  probability is exactly `probability`, as MIS assumes. A light tree can choose instead (§8.6).
  Russian roulette from the third bounce ends paths without bias; `maxBounces` (32) is a cap only.
- **Path regularization** (`pathtracer.regularize`, `regularizeShare`; `Regularize`; Kaplanyan and
  Dachsbacher 2013): a vertex after the first is at least `regularizeShare` (0.25) times as rough as the
  roughest vertex before it (a diffuse bounce counts as roughness 1). Light that only a narrow glossy lobe
  leads to after a rough bounce, a caustic, reaches a unidirectional path as a rare spike: on `harbor` the
  low sun mirrored by the calm water onto the facades, seen again in the water, left fireflies 1000 times
  the image's mean at 1024 samples. Regularized, that light spreads over directions paths find: the
  brightest water pixel at 1024 samples fell from 257 to 4.6 (a lamp's reflection), the fireflies' share
  of the light from 6.6% to 0.6%. Biased (sharp caustics blur), but the GGX lobes keep their energy at any
  roughness: the water's mean changed by -0.3% at a share of 0.25; 0.5 lost 6% (an isotropic lobe widened
  at a grazing angle sends light under the surface). On when not accumulating (1), off when accumulating
  so the CPU reference (`aircli reference --regularize SHARE`) stays the ground truth; the Blender
  add-on's renders turn it on (2) like Cycles' Filter Glossy. The first vertex is never regularized: what
  the camera sees in a mirror stays sharp.
  At 8 (the earlier default) `door`, lit through a door ajar, lacked 13% of its indirect light
  (`cornell_box` 1%, `sponza` and `picapica` under 0.05%); 32 costs 1-7% of a real-time frame.
- **Hardware ray tracing**: a DXR ray generation shader runs the whole path (bounce loop in raygen);
  primary, bounce and shadow rays are inline `RayQuery`s. `TraceRay` into a closest-hit shader (20
  byte payload) measured 19-29% slower on every test scene at 1080p (cornell_box 2.00 -> 1.53 ms,
  many_lights 4.00 -> 2.93 ms): the call saves the megakernel's live state around each ray. The miss
  and closest-hit shaders remain for the SER variant. Push constants only carry bindless indices;
  per-frame data comes from rings in the GPU upload heap (`DeviceLocalHost`) where available.
- **Kernel variants** of `PathTracerKernel.hlsli`: `PathTracer.hlsl` (SM 6.6), `PathTracerSer.hlsl`
  (SM 6.9, DXR 1.2 shader execution reordering: bounce rays trace into hit objects, threads regroup
  by hit instance, the hit is read from the object without a closest-hit call; `pathtracer.ser=1` on
  GPUs that reorder, `DeviceCaps::shaderExecutionReordering`) and `PathTracerGi.hlsl`
  (`AIR_PT_RESTIR_GI`: records ReSTIR GI's candidates, §8.8; compiled apart because that state
  halves the plain kernel's speed). `PathTracerNrc.hlsl` and `PathTracerNrcPortable.hlsl` (§8.11)
  end paths in the neural radiance cache; they are compute shaders (`AIR_PT_COMPUTE`) that run the
  same `TracePixel` with inline ray queries. `PathTracerVolume.hlsl` (`AIR_PT_VOLUME`) tracks the
  scene's volume (§8.12) and runs instead of the plain kernel while there is one;
  `PathTracerVolumeShadows.hlsl` (`AIR_PT_VOLUME_SHADOWS`) lights surfaces through the real-time
  volumes' moment shadow maps instead, when they are marched (§8.13).
- **Guides** (albedos, normal/roughness, depth, motion) are written only when an active feature
  lists them in `RenderFeature::ConsumedSlots()` (dlss does): they cost about a tenth of the trace.

#### Performance notes (RTX 5070, 1280x720, 1 spp, `aircli render --profile --no-validation`)

| Scene | Before | Alias table + guides on demand | Change |
|---|---|---|---|
| cornell_box | 0.914 ms | 0.807 ms | -12% |
| veach_mis | 0.694 ms | 0.516 ms | -26% |
| material_grid | 0.940 ms | 0.793 ms | -16% |
| sphere_field | 0.773 ms | 0.627 ms | -19% |
| many_lights | 2.389 ms | 1.700 ms | -29% |
| door | 1.694 ms | 1.555 ms | -8% |
| terrain | 0.671 ms | 0.572 ms | -15% |

- SER measured slower everywhere (+4% to +48%, still +3% to +46% when primary rays skip the
  reorder): shading here is cheap and uniform, and each reorder moves the whole path state of the
  megakernel. That is why it is off by default; revisit it when materials get expensive (textures,
  layered BSDFs) or with a wavefront split that keeps the reordered state small.
- `door` and `many_lights` are dominated by long paths in closed, bright rooms (halving
  `maxBounces` halves the time), not by per-bounce cost.
- Measure on an idle machine. With other processes holding most of the VRAM (two graphics
  debugger sessions held 8 GB here), WDDM pages continuously (the System process shows on a copy
  engine in `\GPU Engine(*)\Utilization Percentage`) and every pass slows down 4x to 180x:
  the same Cornell frame measured 3.17 ms of trace and 1.85 ms of resolve, against 0.91 ms and
  0.010 ms once that memory was freed. Device-local heaps get a high residency priority (idle ones the
  lowest, §4.5), which helps a little, not enough.
- **Accumulation**: a persistent `RGBA32F` buffer averages samples until `targetSamples`, then
  tracing stops. Camera, scene version or image-affecting setting changes reset it. With
  `accumulate=0` the camera is jittered (Halton) every frame for a temporal denoiser.

### 8.3 Validation

- `tests/BsdfTests.cpp`: white furnace for metal and dielectric, energy bound, reciprocity, sampled
  weight equals evaluation, sampling matches uniform integration; on a surface whose shading normal
  leans 35 degrees away the diffuse lobe keeps its albedo and nothing is gained, and its sampling
  matches uniform integration around the surface (`Bsdf_Surface*`).
- `tests/IntegratorTests.cpp`: an emissive white room collects exactly `B + 1` times the emission
  (B = bounces), NEE and BSDF-only estimators agree, furnace spheres average 0.18.
- `aircli reference` renders the same scene with the CPU reference renderer (BVH + the shared
  integrator, multithreaded). Compare a GPU frame with it:
  ```bash
  aircli reference --scene cornell_box --spp 1024 --output ref.pfm
  aircli render --backend d3d12 --scene cornell_box --frames 300 \
                --output gpu.pfm
  aircli compare ref.pfm gpu.pfm --diff diff.ppm
  ```

### 8.4 Debug views

`pathtracer.debugView` selects what `Resolve` writes: 0 lit, 1 normals, 2 base color,
3 roughness, 4 metallic, 5 first-hit distance, 6 intersection count heatmap (Turbo colormap),
7 path length heatmap, 8 direct light only, 9 indirect light only (the global illumination, before
denoising; `nrd.view=1` shows it denoised, §8.14), 10 what the neural radiance cache predicts the
first surface reflects (§8.11), for the real-time volumes (§8.13) 11 their march's steps, 12 its
adaptive sampling rate, 13 the volumes per ray, and 14 the neural coat (§8.17): blue where the
clear coats' network shades the first surface, green / red where it brightens / darkens the
analytic approximation towards the mirror direction (full at 2x / 0.5x), purple for a coat another
model evaluates, grey elsewhere, and 15 the light `probe_gi` must add to a frame whose GI it renders (the
radiance less the first surface's direct light and emission, plus the sky the first bounce sees: its
reference, §8.21). 16 and 17 split that light by the first surface's lobes as if they were white, without
the air in front: 16 the diffuse lobe's light divided by the diffuse albedo (the irradiance / pi; 0
without a diffuse lobe, e.g. on metals), 17 the specular lobes' divided by their albedo (the guides'
split sum), `probe_gi.view=2` / `3`'s references. 18 - 20 show the clustered meshes (§8.22) at the first hit,
lit by a fixed light: 18 each cluster in a colour of its own, 19 the level of detail each comes from (its
group's depth in the DAG, `ClusterSlotData::counts`: blue the original triangles through cyan, green and yellow
to red eight levels coarser), 20 each triangle in a colour of its own (any mesh: the density on screen); other
meshes are grey in 18 and 19. In real time a view of the surfaces (all but 0, 8 - 10 and 15 - 17) is rendered
without the frames' sub-pixel jitter: DLSS and TAA let such views pass, and jittered, their edges shook (the
cluster and triangle views changed 8-14% of their pixels from frame to frame with the camera still, none
since). The path splits what it found beyond the first vertex
by the share of the BSDF sample's weight its diffuse lobe gave (as the denoisers' signals do), less what
that sample reached directly of the emitters and the sun; ReSTIR and the radiance cache, which do not
split by lobe, stay off in both views. In the white furnace both are 0.18 (cornell_box: medians 0.177,
like view 15's). In real time with a denoiser of the signals (nrd) the views are denoised: the signals then
carry these two lights instead of the lit view's, the path tracer sets `slots::kSignalView` (1 diffuse, 2
specular) and NRD's composite shows that signal alone, denoised, before its albedo (`NRD.Composite`'s
views 2 / 3); accumulating, they converge to the reference themselves. The editor lists the views in two
menus: those of the surfaces and volumes any renderer could show (normals, base color, roughness, metallic,
depth, the volume march's) and the path tracer's own (intersections, bounces, direct / indirect light, the
radiance cache, the external GI and its lobes). `debugScale` scales the distance and heatmap views. `furnace=1` turns every
material white and every emitter off with a uniform environment, so any visible structure is an
energy error.

### 8.5 Feature chain and the blackboard

Features run in three stages (`RenderFeature::GetStage()`), and within a stage in the order they
were added:

| Stage | Resolution | Writes | Features |
|---|---|---|---|
| `Scene` | render (`FrameContext::renderWidth/Height`) | `FrameContext::sceneColor` | pathtracer, probe_gi, nrd |
| `Upscale` | render -> output | `FrameContext::output`, sets `outputWritten` | dlss, taa |
| `Post` | output (`FrameContext::width/height`) | `FrameContext::output` in place | tonemap, example |

The render resolution is the output resolution times `FrameRunnerDesc::renderScale` (`aircli
render --render-scale S`). At scale 1 `sceneColor` *is* the output texture and nothing extra runs.
Below 1 `sceneColor` is a transient texture (`FrameRunner.SceneColor`), and if no Upscale feature
wrote the output (dlss missing, disabled, failed, or a debug view) FrameRunner adds
`FrameRunner.Upscale` (bilinear, `src/renderer/shaders/Upscale.hlsl`) before the Post stage, so
the output is always defined.

Features communicate only through `renderer::Blackboard` (`FrameContext::blackboard`), never by
including each other. FrameRunner asks every feature for the slots it consumes each frame (a feature
a parameter switched off consumes none), and producers skip what nobody consumes. Slots live in
`renderer::slots`:

| Slot | Producer | Contents |
|---|---|---|
| `kDiffuseAlbedo`, `kSpecularAlbedo` | pathtracer (`guides=1`) | First-hit directional albedos of the BSDF's diffuse and other lobes (`GuideAlbedos`) |
| `kNormalRoughness` | pathtracer | World normal + roughness |
| `kViewDepth` | pathtracer | Distance along the view axis in metres |
| `kMotionVectors` | pathtracer | Previous minus current position, in pixels |
| `kColorBeforeTransparency` | pathtracer (real-time volumes, §8.13) | The frame resolved without the volumes over it; consuming it marks a denoiser of the whole frame |
| `kDiffuseSignal`, `kSpecularSignal` | pathtracer (real time, lit view) | The first surface's reflected indirect light per lobe, a = its reflected ray's length (§8.14) |
| `kSurfaceTransmittance` | pathtracer (real-time volumes) | What the volumes leave of the surfaces' light (absent: 1) |
| `kRealTime` | pathtracer | The frame holds its own jittered samples only (not accumulated) |
| `kJitterX/Y`, `kHistoryReset` | pathtracer | Sub-pixel jitter; history is invalid this frame |
| `kOutputIsDisplay` | pathtracer | Output is a display-referred debug view: do not tonemap or denoise |
| `kExternalGi` | (consumed by probe_gi) | Another feature renders the indirect light: the path tracer stops after the first surface's direct light and leaves the sky to it (§8.21) |
| `kEmission` | pathtracer (when consumed) | The first surface's emission, which a GI's reflected-light history must not count |
| `kExposure`, `kFurnace` | pathtracer | Radiance -> `sceneColor` factor; the white furnace is on |

- **dlss** (Windows, D3D12, `AIR_WITH_DLSS`): NVIDIA DLSS Ray Reconstruction (NGX DLSS-D), the
  Upscale stage: denoises `sceneColor` with the guides above and writes the output. The NGX mode
  follows the render scale: 1 = DLAA, 0.667 = Quality, 0.58 = Balanced, 0.5 = Performance,
  0.333 = Ultra Performance. Use Quality or lower for path tracing: at 2790x1125 Quality traces
  44% of the pixels and RR itself is far cheaper than DLAA, with no visible loss on the Cornell
  box (PSNR against a 2048 spp reference: DLAA 43.9 dB, Quality 46.4 dB). Run the path tracer
  with `accumulate=0, spp=1` in front of it; its jitter sequence has 8 x (output / render)^2
  phases (at least 32). The jitter is passed negated (NGX takes the image shift, the opposite of
  the sample offset); a static camera must give a steady image (`dlss.flipJitter=1` shows the
  wrong sign for comparison). The NGX feature is created in `Initialize()`; if NGX rejects the
  size it passes the frame through. It refuses to run on other backends. When a producer publishes
  `kColorBeforeTransparency` it passes it as RR's color-before-transparency guide, from which RR
  tells transparent layers from the surfaces behind them (§8.13).
- GPU timings are only meaningful when the GPU has VRAM to spare: with other processes (graphics
  debuggers, IDEs) holding most of it, WDDM pages resources to system memory and every pass slows
  down by an order of magnitude. Check `vramUsageBytes` / `vramBudgetBytes` in the report and the
  per-process usage before trusting a profile.
- **tonemap**: exposure is applied by the path tracer; tonemap maps HDR to display with `clamp`,
  `aces` or `neutral` (Khronos PBR Neutral), highlights NaN/Inf (magenta) and negative values
  (cyan), and optionally encodes sRGB.

### 8.6 Many lights: the light tree

Choosing the light by power ignores where the shading point is: in `many_lights` most samples go
to panels across the hall that barely light the point. The light tree (Conty Estevez and Kulla,
"Importance Sampling of Many Lights with Adaptive Tree Splitting", 2018, in the form of pbrt-v4)
chooses by power, distance and orientation as seen from the point instead.

- **Build** (`renderer::BuildLightTree`, `src/renderer/src/LightTree.cpp`): a binary tree over the
  light list, split by the surface area orientation heuristic (12 buckets per axis; median splits
  past depth 40 bound the depth). A node (`gpu::LightTreeNode`, 64 bytes) stores its box, its power
  and an orientation cone: the emitters' normals lie within `cosThetaO` of `axis`, and each emits
  within `cosThetaE` (90 degrees for these one-sided triangles) beyond that. Every light stores the
  bits of its path from the root (`treeTrailLow/High`, `treeDepth`); lights without power are not
  in the tree. Built with the light list and uploaded with it in the same ring slot, so editing
  emission rebuilds both.
- **Sampling** (`SampleLightTree` in `Integrator.hlsli`): from the root, compute the importance of
  both children (power x a bound of the emitter cosine / squared distance, times a bound of the
  receiver cosine) and descend into one with probability proportional to it; the product of the
  choices is the light's probability. Two exact tests give zero importance, so samples are not
  spent where nothing can arrive: the whole box is below the receiver's tangent plane (the box's
  support function), or the node's emitters all face one way (`cosThetaO` about 1, such as a group
  of coplanar panels) and the whole box faces away from the point. When both children are zero no
  light is chosen: a valid sample of zero.
- **MIS**: a BSDF-sampled ray that hits an emitter needs the probability the tree would have given
  that light at the previous vertex; `LightTreePmf` follows the light's trail from the root.
- **Where**: `pathtracer.lightTreeBounces=N` uses the tree at the first N path vertices and the
  alias table beyond. `aircli reference --light-tree-bounces N` does the same on the CPU.

Measured (RTX 5070, idle VRAM). Noise is relMSE at 16 spp, 640x360, against an 8192 spp
reference; time is the `PathTracer.Trace` pass at 1920x1080, 4 spp:

| Scene | Power | Tree at vertex 1 | Tree everywhere |
|---|---|---|---|
| `many_lights` noise | 2.27 | 2.01 | 1.16 |
| `many_lights` trace | 13.4 ms | 27.9 ms | 42.2 ms |
| `sphere_field` noise | 0.082 | 0.077 | 0.111 |
| `sphere_field` trace | 5.1 ms | 11.3 ms | 13.1 ms |

The tree halves the noise per sample among many lights, but in `many_lights` (36k emissive
triangles) each choice walks 16 to 19 levels of dependent loads in divergent warps, so in
time-to-quality it loses to the O(1) alias table, and in
`sphere_field`, where the sun dominates every point, it adds noise. That is why
`lightTreeBounces` defaults to 0. Use it for offline references of many-light scenes, where samples
are expensive anyway. The images are unbiased either way: means agree within 0.2% at 16 spp and
0.01% at 8192 spp. `tests/LightTreeTests.cpp` checks that every light has a leaf, that the
sampled frequencies match `LightTreePmf` and sum to at most 1, and that nearby lights win and lights
behind the horizon get nothing.

### 8.7 ReSTIR DI

ReSTIR DI estimates the direct light at each pixel's first surface with spatiotemporal reservoir
resampling (Bitterli et al. 2020) instead of one NEE sample per path, in the generalized RIS
formulation (Lin et al. 2022; the 2023 SIGGRAPH course "A Gentle Introduction to ReSTIR").
`pathtracer.restirDi` (and `restirGi`, §8.8): 0 off, 1 (default) only when frames do not accumulate
(`accumulate=0`, the real-time path under a denoiser), 2 always (to check it is unbiased by
accumulating). Files: `shaders/ReSTIRDI.hlsli` (the DI math), `shaders/ReSTIRCommon.hlsli` (shared
with GI: receivers, neighbours, push constants), `ReSTIRDIInitial/Temporal/Spatial.hlsl`,
`shaders/ReSTIRShared.h`, `src/ReSTIR.h/.cpp` (buffers and passes of both).

- **Split with the path tracer**: with `kFlagReSTIR`, `PathTracer.Trace` leaves out the direct light
  from emissive triangles at the first surface (no NEE there, and no emission found by its BSDF
  sample), and writes the first sample's hit (`PrimaryHit`: instance, primitive, barycentrics,
  distance, the shading normal and the material after its textures in float16). The passes rebuild
  the surface's geometry from it with the integrator's own `LoadSurface` and take its normal and
  material as stored, so they shade exactly what the path tracer did without reading textures again
  (a neural texture set decoded on sample, §8.16, would cost a decode per pass and neighbour), and add
  the result (times the samples per pixel) to the accumulation before `PathTracer.Resolve`. The
  environment is still reached only by BSDF sampling, and deeper vertices keep NEE.
- **Samples**: a point on an emissive triangle (light index, barycentrics), the same point in every
  pixel's domain, so shifts are the identity with Jacobian 1. The target function p̂ is the luminance
  of the unshadowed contribution f · Le · cos / d². A reservoir (16 bytes) holds the sample, its
  unbiased contribution weight W and its confidence M.
- **Passes** (one thread per pixel, 8x8 groups):

  | Pass | Inputs | What it does | Shadow rays |
  |---|---|---|---|
  | `ReSTIRDI.Initial` | primary hits | RIS over `restirLights` points on lights chosen by power and `restirBsdf` BSDF rays that hit an emitter, balance heuristic between the two strategies | 1 BSDF + 1 |
  | `ReSTIRDI.Temporal` | + last frame's hits and final reservoirs | reprojects the point with the previous camera; if the surface there is similar, generalized balance heuristic between the two domains, last frame's confidence capped at `restirHistory` | 1 + 1 |
  | `ReSTIRDI.Spatial` | temporal reservoirs | `restirSpatial` neighbours in a disc of `restirRadius` pixels (`restirDisocclusion` where the pixel has no history), defensive pairwise MIS (course eq. 7.8) with this pixel's visibility in the target; shades and stores the result as next frame's history | k + k |

- **Visibility reuse, without bias**: each pass traces the shadow ray of the sample it chose when the
  sample is new to the pixel, and zeroes W when it is occluded, so a reservoir only ever holds light
  its own surface sees. That domain restriction must appear in the MIS weights: another pixel's (or
  frame's) reservoir may get weight for a sample only if that surface sees it. With
  `restirUnbiased=1` (default) the weights trace exactly that visibility, one ray per reused
  reservoir. `restirUnbiased=0` assumes the other surface sees the sample: the classic biased
  visibility reuse, fewer rays, penumbrae and contact shadows darker (-2% on `many_lights`, -2.8% on
  `cornell_box` direct light).
- **Shading with every candidate**: the spatial pass traces this pixel's visibility for each reused
  sample, so its target is p̂ times visibility and the chosen sample needs no shading ray. The
  direct light it adds is the sum of all candidates' contributions weighted by their resampling
  weights (the expectation of f(Y) W over the choice, as in ReSTIR PT Enhanced, Lin et al. 2026)
  instead of the chosen sample's alone: with the scalar target choosing by luminance, one light per
  pixel otherwise shows as colour noise. Per-channel relMSE on `many_lights` drops 4x (5.4 -> 1.3),
  for about 0.15 ms.
- **Neighbour choice**: from geometry only (normal within 60 degrees, distance to the eye within
  10%), never from the samples, so heuristics change the noise but not the expected value. Pixels
  without a hit keep empty reservoirs.
- **History**: primary hits and final reservoirs are double-buffered by frame parity (`ReSTIR` owns
  them; they exist only once ReSTIR has been used). A scene or setting change, or a frame without
  ReSTIR, starts without history; a camera move does not (the reprojection handles it).
- **Limits**: lights must not move between frames (samples are reused as light-list points); light
  indices have 24 bits. Reuse is per-pixel only: large disocclusions recover over a few
  frames (the disocclusion boost helps); stochastic pairwise MIS over screen-space cells (Hedstrom et
  al. 2026) is the known fix.

Validation (`aircli render --set pathtracer.debugView=8` isolates the direct light):

- Unbiased: accumulating ReSTIR frames (`accumulate=1`) converges to the NEE reference. Mean
  difference after 8192 frames: `many_lights` -0.013%, full image -0.010%; `cornell_box` -0.012%
  and `veach_mis` -0.07% after 4096 (NEE alone: -0.010% and +0.09%). With `spp=4` the scaling holds.
- Noise of one frame (`accumulate=0, spp=1`, after 30 frames of history), relMSE of the direct
  light at 1920x1080: `many_lights` NEE 21.8, ReSTIR 0.20 (k=3: 0.18, 16 light candidates: 0.13,
  no BSDF candidate: 1.95, which the glossy floor needs). At 640x360: `veach_mis` 1.88 -> 0.0098,
  `cornell_box` 0.0089 -> 0.0019.
- Cost at 1920x1080 (RTX 5070, defaults, `accumulate=0, spp=1`):

  | Scene | Trace | Initial | Temporal | Spatial |
  |---|---|---|---|---|
  | `cornell_box` | 1.45 ms | 0.32 ms | 0.35 ms | 0.73 ms |
  | `door` | 2.73 ms | 0.46 ms | 0.39 ms | 0.76 ms |
  | `many_lights` | 2.74 ms | 1.10 ms | 0.65 ms | 1.62 ms |
  | `sphere_field` | 1.12 ms | 0.60 ms | 0.61 ms | 1.22 ms |

  The unbiased MIS rays cost about 0.1 ms; each neighbour about 0.4 ms on `many_lights`, each light
  candidate about 0.1 ms. Rebuilding a surface from its `PrimaryHit` costs about 0.1 ms per use
  (six per pixel), cheaper in total than storing a full-precision G-buffer twice. Storing the material
  (40 bytes a hit, from 24) also made the receivers of normal-mapped surfaces agree with the trace:
  rebuilt without the camera ray, a bent normal's side was judged differently, and ReSTIR GI on
  `textured` was 0.31% dark against NEE, now 0.10%.
- When frames accumulate, ReSTIR's correlated samples converge about as fast per unit of time as
  plain paths (§8.8 has the measurement), and with several samples per pixel per frame only the first
  one's light is resampled; hence the default of running it in real time only.
- Tests: `PathTracer_ReSTIRResamplesAcrossFrames` and `PathTracer_ReSTIROnlyRunsForLitViews`
  (Null backend: passes, buffer ping-pong, modes, which views run it).

### 8.8 ReSTIR GI

`pathtracer.restirGi` (same modes as `restirDi`) resamples the indirect light at each pixel's first
surface, all paths of two or more bounces, across pixels and frames (Ouyang et al. 2021), in the
path-space form of ReSTIR PT (Lin et al. 2022) with the reconnection shift always at the second
vertex x2. Files: `shaders/ReSTIRGI.hlsli`, `ReSTIRGITemporal/Spatial.hlsl`, the `GiPath` part of
`TracePath` (Integrator.hlsli), `PathTracerGi.hlsl`.

- **Initial samples from the path tracer**: with `kFlagReSTIRGI` the trace kernel (its GI variant)
  leaves every path of two or more bounces out of the radiance. Its first sample records them at x2
  instead, as two candidate paths: NEE at x2 (the light point), and x2's BSDF continuation, whose
  radiance arriving at x2 splits into the emission at x3 (weighted against NEE at x2 by MIS) and the
  rest, gathered with throughputs from x3 on. RIS picks one by the luminance of its contribution and
  writes it as the pixel's initial reservoir (`GiReservoir`, 64 bytes): x2's hit, the outgoing
  direction at x2, the two radiances, the light pdf the MIS needs, W, M and which of the two it is.
  The two candidates' sum is exactly what the path tracer would have added.
- **The shift, without a Lambertian assumption**: a sample moves to another pixel by connecting
  that pixel's x1 to the same x2 and keeping the rest: in area measure at x2 times solid angle at x2
  the shift is the identity. Its value there is evaluated in full: x1's BSDF towards x2, the
  geometry term, x2's BSDF between the new incoming and the kept outgoing direction (x2's shading
  frame rebuilt as `TracePath` builds it), and the power heuristic between NEE and BSDF sampling at
  x2, whose BSDF pdf depends on the incoming direction. Only the radiance arriving at x2 is reused as
  it is, and that does not depend on x1, so the reuse stays unbiased on glossy x2 too.
- **Where reconnection is allowed**: through a near-mirror vertex a moved path's value swings
  between nothing and a spike, which reuse turns into fireflies that persist. The shift exists only
  when x1 on both sides and x2 are rough enough (ReSTIR PT Enhanced, Lin et al. 2026, keeps such a
  threshold before the reconnection too): a roughness of 0.25 for a dielectric (`kGiMinRoughness`),
  which reflects mostly through its diffuse lobe, and 0.55 for a metal (`kGiMinMetalRoughness`, in
  between by the metallic factor), which reflects everything through its glossy one. Smoother pixels
  keep their own sample, neighbours are chosen among rough pixels, and a sample with a smooth x2
  stays where it was found. The criteria depend on surfaces only, so the reuse stays unbiased
  (`material_grid`, accumulated: the indirect light's mean within 0.04% of plain paths').
- **Where the Jacobian stays bounded** (`ShiftStable`, Ouyang et al. 2021): nor does a sample move
  between two receivers whose geometry terms towards its x2 (x2's cosine towards each over the squared
  distance) differ more than tenfold, either way, in the choice and in the MIS weights alike. In a corner
  (a stair's riser meeting its tread) x2 can lie millimetres from one receiver and centimetres from the
  other; the balance heuristic keeps such a move unbiased, but worth up to the history's confidence times
  the other receiver's value, a spike that stayed in the history while the camera moved. On Zorah's
  stairs (2576 x 1486, DLSS Performance, moving) a bright dot in a shaded crevice, 140 of 255 over the
  still image, fell to 100 (and went with the shorter history below). Accumulated (`restirGi=2`, 2048
  frames) the indirect light's mean stays within 0.05% of the plain references on `cornell_box`, `door`,
  `many_lights` and `material_grid`.
- **Under DLSS Ray Reconstruction**: reuse makes the noise correlated across pixels and frames, which
  the denoiser can take for detail. Zorah's gilded carvings (metal at roughness 0.5, reused while the
  metal threshold was 0.25) shared their samples into blotches that crawled and sparkled as the camera
  moved, though the reservoirs' own error was a third of plain paths'. With a sample of their own per
  frame the denoiser resolves them cleanly: at 2576 x 1486 (DLSS Performance), 40 frames of a moving
  camera against a still camera's at the same place, the pixels off by more than 32 of 255 on the
  carvings fell from 0.80% brighter / 0.93% darker to 0.11% / 0.07% (0.07% / 0.03% without ReSTIR GI),
  and the still image came closer to an accumulated reference (mean difference 7.25 -> 6.78). A
  shorter history alone helped less (8 frames: 0.41% / 0.39%). (Those 8-bit values are aircli's .ppm
  images of the time, which encoded the display values twice, lifting the darks.)
- **A history shorter than DI's** (`restirGiHistory`, 4 frames; DI's `restirHistory` 20): a sample is
  correlated with itself for as long as the history keeps it. On the shaded side of Zorah's
  balustrade (sandstone in the sun's shadow, lit by the floor; 1114 x 726, DLSS Quality; 8 frames of a
  moving camera against still references at the same cameras, display-encoded 8-bit), 20 frames left
  a mottled pattern that crawled: mean error 2.7 - 3.0, frame-to-frame change of the error 4.6 - 4.7.
  With 8 frames: 2.0 and 4.2, as without reuse (2.1, 4.2); 4 and 6 frames measured the same as 8,
  12 frames 2.2 and 4.4. The raw indirect light's error per frame stayed the same there (relMSE
  0.46 - 0.55 at 8 and at 20 frames, 1.5 without reuse), and a still camera's image settled closer to
  its reference (64th frame against the 128th: 0.94 against 1.47). Where the history matters more, a
  still camera's raw frames (640 x 360, no denoiser) cost 16% more relMSE on `door` and 8% on
  `many_lights` at 8 frames than at 20 (none on `cornell_box`, `material_grid`): 8 is the knee
  (`door` relative to 20: 1 frame 3.5x, 4 frames 1.52x, 8 frames 1.16x, 50 frames 0.97x).
  Under the denoiser 4 frames came out ahead even so, once the sun's shadow edges stopped sparkling
  (§8.23) and the Jacobian was bounded: a stair's shaded crevice held a bright dot for frames at 8 (140
  of 255 over the still image, 100 with the bound) and none at 4 (25, as without reuse: 27). The same
  measure (mean error, frame-to-frame change of the error) at 4 frames against 8: the balustrade 1.84 /
  4.00 -> 1.69 / 3.84 (every region lower), the stairs close up (2576 x 1486, DLSS Performance) 2.58 /
  4.35 -> 2.33 / 4.08, the stairs from afar 2.75 / 7.23 -> 2.70 / 7.19.
- **Passes**, sharing DI's receivers, neighbour choice and visibility handling (a reservoir only
  holds samples whose x2 its surface sees; MIS weights trace the other surfaces' visibility with
  `restirUnbiased`):

  | Pass | Inputs | What it does | Shadow rays |
  |---|---|---|---|
  | `ReSTIRGI.Temporal` | initial reservoirs, last frame's hits and history | generalized balance heuristic with the reprojected pixel, last frame's confidence capped at `restirGiHistory` | 1 + 1 |
  | `ReSTIRGI.Spatial` | temporal reservoirs | defensive pairwise MIS with neighbours; shades every candidate by its resampling weight; history | k + k |

Validation (`--set pathtracer.debugView=9` isolates the indirect light):

- Unbiased: accumulated ReSTIR GI (`restirGi=2`, 4096 frames, 640x360) matches 8192 spp NEE
  references within 0.06% on `cornell_box`, `many_lights`, `door` and `material_grid` (NEE alone:
  within 0.03%); DI and GI together on the full image within 0.04%. In the white furnace the
  accumulated mean is the same 0.1799 as without it.
- Noise of one frame (`accumulate=0, spp=1`, after 30 frames, 640x360), relMSE of the indirect
  light: `cornell_box` 0.284 -> 0.0089 (temporal reuse alone 0.0138, spatial alone 0.0606), `door`
  52.9 -> 0.68, `many_lights` 78.9 -> 5.0, `material_grid` 0.044 -> 0.026. Of the whole image with
  DI and GI: `door` 50.7 -> 0.57, `cornell_box` 0.223 -> 0.0083, `many_lights` 40.4 -> 2.94.
- The white furnace is the exception: white, energy-conserving BSDFs under a uniform sky make plain
  BSDF sampling almost noiseless, so any reuse adds noise there (std of one frame 0.016 -> 0.021).
  It stays a test of the mean only.
- Cost at 1920x1080 (RTX 5070, `accumulate=0, spp=1`, frame time NEE -> DI -> GI -> both):
  `cornell_box` 1.44 -> 2.89 -> 5.52 -> 6.87 ms, `door` 2.75 -> 4.37 -> 8.47 -> 9.98 ms,
  `many_lights` 2.88 -> 6.17 -> 8.88 -> 11.65 ms. Of GI's share, the trace kernel's recording costs
  1.1-1.3 ms (register pressure), the temporal pass 1.0-1.5 ms and the spatial pass 2.0-3.3 ms
  (per neighbour two surfaces rebuilt, three BSDF pairs, two shadow rays). Next steps there: ReSTIR
  PT Enhanced's paired spatial reuse (one shift serves both pixels) and a cheaper target function.
- Accumulating instead (`accumulate=1`): at equal time, 4096 frames of DI+GI against 16384 frames of
  NEE reach about the same error (`many_lights` 0.0067 vs 0.0066, `door` 0.0077 vs 0.0093,
  `cornell_box` rmse 0.0027 vs 0.0019), which is why both default to real time only.
- Tests: `PathTracer_ReSTIRGIResamplesTheIndirectLight` (Null backend: passes, history ping-pong,
  with and without DI, the furnace).


### 8.9 Physical sky

`SceneDesc::sky` (`renderer/Sky.h`) replaces the uniform `environment` with an Earth-like
atmosphere lit by the sun: sun elevation, azimuth and angular radius, the scene's altitude, the
aerosol (haze) optical depth at 550 nm (0.005 pristine, 0.05 the default clear day, 0.3 and up
hazy) and the albedo of the planet seen below the horizon. `sphere_field`, `terrain` and `sunset`
use it; `aircli render|reference --sun ELEVATION,AZIMUTH [--aerosols DEPTH]` gives it to any scene,
and the editor's Scene panel edits it.

- **Model** (`src/renderer/src/Sky.cpp`): the medium and data of Bruneton's 2017 reference
  implementation (Rayleigh scattering 1.24062e-6 / lambda^4 per metre over an 8 km scale height;
  aerosols over 1.2 km with single-scattering albedo 0.9 and a Cornette-Shanks phase, g = 0.8; 300
  Dobson units of ozone peaking at 25 km; the measured solar spectrum outside the atmosphere), and
  the light transport of Hillaire 2020: a transmittance table (256 x 64, Bruneton's
  parameterisation, 500 steps each), a multiple-scattering table (32 x 32; 64 directions, all
  orders as the geometric series of the second) and a 96-step ray march per sky direction with the
  planet's sunlit ground below the horizon.
- **Spectral, then RGB**: every table is computed for 16 bins of 25 nm (380-780 nm) and the sky
  radiance converted to linear sRGB in nits through the CIE 1931 colour matching functions (the
  analytic fit of Wyman, Sloan and Shirley 2013) and 683 lm/W. Colours come from spectra: the
  reddening of a low sun, the blue zenith, the twilight sky.
- **One table, two renderers**: the result is a 256 x 256 table of sky radiance over all
  directions as seen from the scene (`u = sqrt(azimuth from the sun / pi)`, elevation through a
  signed square root: texels gather near the sun's azimuth and the horizon) plus the sun's
  radiance after the atmosphere (`gpu::SkyData`, `shader/SkyShared.h`). The CPU builds it when the
  sky changes (0.75 s in debug builds, on all cores) and `Scene` uploads it into its ring; the GPU
  kernels and the CPU reference read it through the same `SkyLookup.hlsli`, so their skies are
  identical.
- **The sun is a disc light**: every path vertex samples a direction uniformly within the disc
  (next event estimation, one shadow ray), weighted by the power heuristic against BSDF samples
  that reach the disc, exactly like the emissive triangles. The sky itself is only reached by BSDF
  sampling. ReSTIR DI keeps resampling the triangles only; in ReSTIR GI the sun's NEE at x2 is one
  more NEE candidate (streamed with the triangle's), and a continuation that escapes into the disc
  keeps the sun as its MIS-weighted emission. The furnace replaces the sky with a uniform white one
  and switches the sun off.
- **Aerial perspective**: the same ray march, stopped at 32 distances (quadratically spaced up to
  100 km, the first at 104 m), fills two 32 x 64 x 32 RGBA16F tables over the sky table's
  directions: the light the air scatters towards the viewer over that distance and its
  transmittance (spectral, turned into RGB as the factor by which it changes sunlight's colour).
  What a camera ray sees on its surface becomes `inscatter + transmittance * radiance`
  (`AddAerialPerspective`; ReSTIR's light at that surface gets the same transmittance), and so does
  everything a ray sees on the clouds (§8.10); the sky table includes the air already. Segments
  between surfaces of the scene are taken as clear. The GPU samples the tables with hardware
  filtering (linear clamp), the CPU reference emulates it (half-float texels, 8-bit weights).

Validation:

- `tests/SkyTests.cpp`: the zenith optical depth at 550 nm (0.19: Rayleigh 0.11, ozone 0.03,
  aerosols 0.05) and its transmittance; the solar spectrum's illuminance outside the atmosphere
  (about 128 klux); with the sun 60 degrees high a sun of 1.3-1.75e9 nits, 75-100 klux direct and
  8-30 klux of sky light on a horizontal surface, a blue zenith of 1.5-12 kcd/m^2; a red sun and
  warm horizon at 2 degrees; no sun and a dim sky in civil twilight; the lookup returns the table and
  is mirror-symmetric; sun samples stay in the disc.
- `Integrator_SunNeeAndBsdfSamplingAgree`: with a 12-degree sun, NEE + MIS and BSDF sampling alone
  agree (0.5% apart at 256 spp).
- GPU against the CPU reference on `sunset` (96x54): the means differ by 0.06%, by 0.13% with
  ReSTIR DI and GI accumulated.
- `Sky_AerialPerspectiveMatchesTheSkyAndTheAir`: no air at the viewer; looking up through the whole
  atmosphere the air's light is the sky's within 1% (2% near the sun and 3% at the zenith, where the
  table's texels are wide); 10 km along the ground let through exp(-optical depth) in green (within
  0.03), red more than blue; the air's light grows with distance.
- GPU against the CPU reference on `terrain` (160x90): the means differ by 0.023%, by 0.024% with
  ReSTIR DI and GI accumulated.
- Not modelled yet: the air's light in cloud shadows (crepuscular rays: the tables assume clear
  sunlight); a viewer far above the scene's altitude (the tables are computed for that altitude);
  the sun's limb darkening.

### 8.10 Volumetric clouds

`SceneDesc::clouds` (`renderer/Clouds.h`) adds a layer of cumulus above the scene: the heights of
its base and tops, coverage, extinction at density 1, the droplets' effective diameter and
single-scattering albedo, a shape scale, a seed, the wind (speed and heading) and the high cirrus
above (coverage, altitude, optical depth). `cumulus` uses it;
`aircli render|reference --clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING]]]` adds it to any scene (0
removes it; it switches on the physical sky, whose sun lights the clouds; the wind in m/s, heading in
degrees from +x towards +z; `--cirrus COVERAGE[,ALTITUDE[,DEPTH]]` sets the cirrus over them), and
the editor's Scene panel edits it.

- **Density** (`src/renderer/src/Clouds.cpp`), procedural, baked on the CPU into two 8-bit 3D
  textures when the clouds change (2.1 s for `cumulus` in debug builds, all cores):
  - the base, 512 x 512 texels over a 25.6 km tile that repeats horizontally (too far away to show
    from the ground) and 25 m layers in height. A 2D weather field is thresholded at its
    1 - coverage quantile, so the requested fraction of the tile lies under cloud outlines; how far
    it exceeds the threshold sets a cloud's height and density. Gradient noise from 12.8 to 1.6 km
    gathers the clouds into fields with clear gaps between; cellular noise at 3.2, 1.6 and 0.8 km,
    over coordinates warped by about 700 m, makes clouds of many sizes with uneven outlines. Bases are
    flat at the condensation level; above, a cloud narrows into a dome, billowy cellular noise in
    cells of 640 to 160 m carves its flanks and top (barely its base) and liquid water grows with
    height above the base. As in Horizon's Nubis (Schneider 2015, 2017) a second field, of cloud
    types (gradient noise of 12.8 and 3.2 km), varies over the sky: stratocumulus (tops at
    0.06 + 0.18 strength of the layer, hardly narrowing: flat-topped sheets, the weather raised there
    so they spread), cumulus (0.12 + 0.88 strength^1.6: mostly shallow, the strongest tall; tall ones
    everywhere made a wall of clouds along the horizon) and congestus (0.3 + 0.7 strength^0.7, in
    fewer, larger cells, their tops spreading into anvils). The billows' and the weather's
    coordinates are swirled by curl noise (up to about 200 m, more higher up) and leaned by the
    wind's shear (500 m over the layer's height downwind, 150 m across).
  - the detail, 128^3 texels of cellular noise repeating every 1.024 km (25 to the tile), which
    erodes the base's fringe a little at render time (strength 0.4); the eroded density is then
    sharpened (times 5, clamped to 1): crisp outlines, even interiors. The earlier generator (a
    12.8 km tile, one size of cell, the detail at 0.75 and times 10) made a sky of same-sized
    cauliflowers.
  - majorants, one per 8 x 4 x 8 base texels plus the texels around them that trilinear filtering
    reaches. They bound the density everywhere because the erosion only lowers it and the
    sharpening is monotonic.
- **Cirrus** (`CirrusOpticalDepth` in `CloudLookup.hlsli`): high clouds of ice crystals, a sheet at
  9 km by default (above the layer's tops), too thin to march through: a ray crosses it once and
  scatters there with probability 1 - exp(-tau / mu) (its vertical optical depth over the cosine at
  which the ray crosses it, at least 0.05), with the clouds' phase function and albedo (ice crystals
  scatter forward like droplets; their halos are not modelled); the transmittance through it is
  exp(-tau / mu), exact. Its optical depth (up to 1 by default) is procedural, so nothing is baked
  and the CPU reference evaluates the same code. Cirrus is wisps of ice drawn out by the wind's shear:
  filaments a few hundred metres across and kilometres long that curl into hooks and taper, in patches
  with clear sky between and a faint veil among them. So: ridges of gradient noise (`1 - |n|`, thin
  lines; plain noise made evenly spaced bands, a sky combed into stripes) stretched 6:1 along the
  wind, three octaves each turned a little against the others, over coordinates warped by swirls of
  18 and 6 km, tapering along their length, under a soft mask of patches of 6 to 15 km over the
  fraction of the sky asked for (0.3).
- **The planet's curvature**: the layer's heights are altitudes above a sphere of 6371 km under the
  scene's origin, `a(p) = p.y + (p.x^2 + p.z^2) / 2R` (exact to a metre within the 100 km a ray goes):
  100 km away the layer is 785 m lower, so it sinks towards the horizon instead of a flat sheet whose
  edge-on view fills it. In (x, altitude, z) the grid stays flat and a ray is a parabola: the DDA
  crosses its altitude boundaries at the parabola's roots (`CloudCrossing`), its x and z boundaries
  as before. The shadow map (§8.19) starts at the base's altitude and its lookup follows the sun's
  ray to it.
- **One lookup, two renderers**: `shader/CloudLookup.hlsli` (the density, a 3D DDA over the
  majorant cells that skips empty ones, delta and ratio tracking, the phase function) is shared
  like the integrator. The GPU samples the textures with hardware trilinear filtering (the root
  signature's linear-wrap static sampler); the CPU reference emulates that filter including its
  8-bit weights (`renderer::SampleTexture3D`). Hardware filtering halved the cost of a cloud frame
  compared with 8 buffer loads per lookup.
- **Phase function**: Mie scattering by water droplets as fitted by Jendersie and d'Eon 2023:
  Henyey-Greenstein for the diffraction peak (g = 0.995 at 20 micrometres) blended with Draine's
  function for the rest (g = 0.59, alpha = 27), all four parameters from the droplet diameter
  (5-50 micrometres); both lobes are sampled exactly (Draine's CDF inverts in closed form).
- **Delta-M scaling** by default (`Clouds::exactPhase` false, Wiscombe 1977): the diffraction peak,
  about half of all scattering within a fraction of a degree, counts as unscattered light. The
  extinction becomes sigma (1 - f albedo) and the albedo albedo (1 - f) / (1 - f albedo) for the
  peak's weight f, and Draine's function alone is the phase function. Transport away from the
  forward direction is unchanged (the means of the two agree to 0.1%), but the rare paths that line
  up with the sun inside the peak, each carrying a large share of its 1.6e9 nits, are gone: with the
  exact phase function sunlit clouds sparkle with fireflies for thousands of samples. It only
  changes the image within a degree or so of the sun (the sun seen through a thin cloud keeps its
  sharp disc instead of a glowing peak around it).
- **Transport** (`EscapeRadiance` in `Integrator.hlsli`): the layer lies above all geometry
  (`Validate` checks it), so a path meets it only on its way to the sky. Every ray that leaves the
  geometry, and a camera ray from above the cloud base before it reaches its surface, walks through
  the clouds by delta tracking. At each scattering event the sun is sampled by next event
  estimation, its transmittance by ratio tracking (Russian roulette below 0.1), and weighted by the
  power heuristic against phase sampling, which continues the walk. A walk that leaves the layer
  gets the sky table's radiance; below the horizon that is the planet's sunlit ground: light that
  the scene's own geometry reflects back up into the clouds is not traced. The sun's NEE at a
  surface is dimmed by the clouds' transmittance, which casts their shadows. `pathtracer.cloudEvents`
  (256) caps the scattering events of a walk; light beyond it is lost (raising it to 4096 changes
  `cumulus` by less than its noise).
- **ReSTIR**: DI is unchanged (it resamples triangle lights only). In GI the sun's NEE at x2
  carries the clouds' transmittance into its candidate, and a continuation through the clouds
  splits into the sun seen straight through (the MIS-weighted emission) and the rest.

Validation:

- `tests/CloudTests.cpp`: the phase fit at 20 micrometres; the phase function integrates to 1 for
  5, 20 and 50 micrometres with a mean cosine of 0.75-0.92; sampled cosines follow its CDF at 8 cuts
  (400k samples, within 0.003); the volume covers about the requested sky and, along 2000 random
  rays, the density never exceeds the majorant of the cell the DDA is in; the density repeats with
  the tile; the wind's offsets carry the density and the majorant cells with it (the detail drifting
  on over the base stays bounded); ratio and delta tracking both match a 0.5 m ray march of
  exp(-optical depth) for rays of optical depth 0.1-3 (times the cirrus' transmittance); the cirrus
  covers the fraction of the sky asked for (0.15, 0.3, 0.6, within 20%; the noise is close to normal and its quantile sets the threshold) and a ray through a gap of
  the layer collides with it at 1 - exp(-depth); disabled clouds are transparent.
- `Integrator_CloudsVanishInAWhiteFurnace`: with albedo 1 in a uniform environment every path
  through the clouds returns the environment exactly, so every pixel is 0.18.
- `Integrator_CloudSunNeeAndPhaseSamplingAgree`: with a 12-degree sun, NEE + MIS and phase sampling
  alone agree within 0.5% at 512 spp, with and without delta-M scaling.
- `Scene_CloudsStayAboveTheGeometry`, `Scene_CloudResourcesFollowEdits`.
- GPU against the CPU reference on `cumulus` (160x90, `--sun 38,-20`, 8192 against 2048 spp): the
  means differ by 0.014%; sky, horizon and ground separately by at most 0.2%.
  With the 25.6 km generator and the curved layer (240x135, 1024 frames against 64 spp on the CPU):
  0.00%, 15 x 15 blocks within -1.2% .. +0.9% (the CPU's noise).
- Cost (RTX 5070, 960x540, 4 spp per frame, front-lit `cumulus`): 78 ms per frame. Multiple
  scattering in thick media is the most expensive transport here, and noisy: a cloud pixel's
  samples have a relative standard deviation of about 0.8, so clouds need hundreds of samples (or
  a denoiser).
  In real time the clouds are ray marched into maps instead (§8.19).
- The air between a ray's origin and its first collision with the clouds dims and adds to their
  light (§8.9's aerial perspective), so distant clouds fade into the haze.
- Not modelled: the scene's own geometry lighting the clouds, the clouds' shadows in the air between
  them and the viewer; a ray ends 100 km out. The wind (§8.19) only moves them in real time.

### 8.11 Neural radiance cache

`pathtracer.nrc` (0 off, 1 when not accumulating, 2 always; off by default) ends paths in a neural
radiance cache (Mueller et al. 2021, "Real-time Neural Radiance Caching for Path Tracing"): a small
network, trained every frame on a few longer paths, predicts the light a path vertex reflects. A
path ends at the first vertex where its footprint has spread past `nrcSpread` (0.01) times the
primary vertex's (as if the camera emitted uniformly; usually the first diffuse bounce, while
mirror-like chains go on), or at its last vertex, and adds the cache's prediction there instead of
its continuation: far less noise from long paths and fewer rays, for some bias. While the cache
runs it replaces ReSTIR GI (§8.8); ReSTIR DI keeps the first surface's direct light.

- **Network** (`renderer/shader/MlpShared.h`, `renderer/NeuralNetwork.h`): 64 inputs, two hidden
  layers of 64 ReLU neurons, 3 outputs (16 rows, the rest zero), no biases (an input held at 1).
  The inputs are a multiresolution hash grid of the position (Mueller et al. 2022: 16 levels of 2
  features from 16 to 512 cells across the scene's box, 2^`nrcTableLog2` (16) entries per level),
  spherical harmonics up to degree 3 of the direction the light leaves in, the shading normal, the
  roughness and both albedos. The outputs are reflected radiance times the camera's exposure (O(1)
  values, safe in float16; when the exposure changes the output layer is rescaled) divided by the
  albedo sum (the network learns the light, not the materials).
- **Training paths** (`shaders/NrcShared.h`): one pixel per tile of pixels (`nrcTrainingPaths`,
  32768 per frame; tiles of 2 x 2 at 480 x 270, 8 x 8 at 1080p) traces a training path, at a pixel
  that moves every frame. Its own render query is deferred to `NRC.Resolve`, so that every thread of
  the trace makes exactly one cache lookup; the path goes on for a suffix that ends in the cache in
  turn (self-training: the cache learns infinite bounces from its own predictions), except 1 in
  `nrcUnbiased` (16) paths, which go on until Russian roulette or their last vertex. Every vertex of
  a training path (at most 6; not the first with ReSTIR DI, whose direct light is not in the path)
  becomes a record: its inputs and the light the rest of the path found it reflect per unit of
  throughput up to it, the tail's prediction included.
- **Optimizer**: `nrcSteps` (4) steps per frame, each on a scattered quarter of the training paths
  (a multiplicative permutation of the path indices); the relative L2 loss of the luminance
  (prediction error over the prediction's squared luminance plus 0.01, which trains dark and bright
  regions alike); Adam at `nrcLearningRate` (0.01, beta 0.9 / 0.99), L2 regularization 1e-6 of the
  MLP's weights, sparse updates of the hash grid (entries no sample touched keep their moments).
  Loss gradients are clamped only far out (65536 per output): a cache learns the mean of its noisy
  targets, which their rare bright samples carry, and clamping them at 64 made `door` 28% dark.
- **Kernels**: on the matrix units (`nrcLinearAlgebra`, §3.4) the weights are float16 MulOptimal
  matrices: forward passes multiply, backpropagation multiplies by the same matrices loaded as
  MulOptimalTranspose, and every weight gradient is an outer product accumulated atomically into
  float32 OuterProductOptimal matrices, converted to row major for the optimizer, which writes new
  float16 weights that are converted back. Backpropagated gradients are scaled by 1/64 for float16
  range (the optimizer divides it out). Without linear algebra the float32 kernels run
  `renderer/shader/Mlp.hlsli`, the code the CPU twin (`renderer/Mlp.h`) runs, summing weight
  gradients over each wave before 64-bit fixed point atomics. Hash grid gradients are 64-bit fixed
  point atomics in both (exact and order independent). The float32 master parameters, Adam's
  moments and the gradients live in `renderer::NeuralNetwork`, whose passes any feature can use.
- **Passes**: `PathTracer.Trace` (the cache's kernel variant, a compute shader: every thread
  predicts at the end of its path, those without a query on a dummy one), `NRC.Resolve` (the
  training paths' render queries into the accumulation), then per step `NRC.Train[i]`,
  `NRC.Mlp.ConvertGradients`, `NRC.Mlp.Optimize`, `NRC.Mlp.ConvertWeights`. A new scene starts a
  new network. The cache's pipelines are created the first time it runs
  (`renderer::LazyComputePipeline`): the driver takes 0.7 s to compile them.
- `debugView=10` shows what the cache predicts the first surface reflects.

Validation:

- `tests/MlpTests.cpp`: backpropagation agrees with finite differences for 400 weights, all 64
  inputs and the hash grid's entries at all 16 levels; the spherical harmonics are orthonormal
  (4e-5); Adam fits a function of position and direction from 0.87 to 0.033 mean relative error
  in 400 steps; the GPU network's passes on the Null device. `PathTracer_RadianceCacheTrainsEveryFrame`
  checks the cache's passes, the float32 kernels and the views.
- `aircli mlp-check --backend d3d12` runs the GPU's network kernels on 1024 random inputs and loss
  gradients against the CPU: the float32 kernels agree to 2e-7 (relative RMS); the linear algebra
  ones to 7e-4 for the outputs, 1.4% for the weight gradients and 2.7% for the input gradients
  (float16 sums, and the ReLUs float16 rounding switches near zero); one transposed load made
  untransposed shows as 143%.
- White furnace (`furnace=1`): the `furnace` scene's spheres vanish (accumulated, -0.01%). Inside
  the Cornell box, where albedo 1 keeps nearly all light and a self-trained cache feeds on its own
  predictions, it reads +1.4% (1 in 1 paths unbiased) to +2.6% (1 in 16) over the true 0.18, which
  8 bounces of plain path tracing (then the default) miss by 14%.
- Against a same-jitter reference (2048 spp), 480 x 270, 4 spp per frame after 62 frames, relative
  MSE (bias of the mean):

  | Scene | Plain paths | ReSTIR DI + GI | ReSTIR DI + cache |
  |---|---|---|---|
  | cornell_box | 0.052 | 0.0092 | 0.0127 (-1.4%) |
  | door | 11.4 | 0.84 | 0.98 (+2.7%) |
  | terrain | 0.0076 | 0.0082 | 0.0075 (-0.02%) |
  | sunset | 0.135 | 0.190 | 0.057 (-0.16%) |
  | sphere_field | 0.231 | 0.432 | 0.062 (+0.10%) |

  The cache's mean moves by about 0.5% from frame to frame as it trains. In closed rooms whose
  light arrives through few paths (the box's ceiling, the door) the first bounce's sampling
  dominates the noise, and ReSTIR GI's reuse across pixels wins there.
- Cost (RTX 5070, cornell_box, 960 x 540, 1 spp, ReSTIR DI off): trace 0.99 ms (0.49 ms without the
  cache), `NRC.Resolve` 0.04 ms, 4 steps of training 4 x 0.28 ms and optimizer 4 x 0.05 ms: about
  2.4 ms. The float32 kernels take 15 ms (trace 4.1 ms, training 9.7 ms): the matrix units are 4.2
  times faster at inference and 8.4 at training.
- Not done yet: ReSTIR GI's candidates ending in the cache (the reuse of the first bounce together
  with the cache's tail); averaging the weights over steps for inference (steadier predictions);
  scenes that move (the network restarts with the scene).

### 8.12 Volumes: smoke and OpenVDB grids

`SceneDesc::volumes` (`renderer/Volume.h`, up to 16) put boxes of voxels among the surfaces that
absorb and scatter light: grids of OpenVDB files, or procedural plumes of smoke. They may overlap
(their densities add up). `smoke` uses one plume; `aircli render|reference --volume
FILE.vdb|plume|none[,EXTINCTION[,ALBEDO[,ANISOTROPY]]] [--volume-grid NAME] [--volume-at
X,Y,Z[,SIZE]]` sets a scene's volume, once per volume (the n-th `--volume` sets or adds the n-th,
`--volume-grid` and `--volume-at` apply to the last one given, `none` removes them all), `aircli vdb
FILE [--read GRID]` lists a file's grids (and reads one as a volume would), and the editor's Scene
panel lists, adds, edits and removes them. In real time (not accumulating) they are ray marched over
the path traced surfaces by default instead of tracked (§8.13).

- **OpenVDB without the library** (`renderer/Vdb.h`; the format is described at the top of
  `src/renderer/src/Vdb.cpp`): files of format version 222 (OpenVDB 2.0) on, float, double and half
  grids (and floats saved as halves) of 5-4-3 trees, their values raw or compressed with zlib or
  Blosc (LZ4, byte shuffled), with or without active-mask compression, and transforms that scale
  uniformly and translate. The decoders are `core/Compression.h` (inflate, LZ4 blocks, Blosc 1
  frames). Level sets, vector grids, rotated or anisotropic transforms and frustum maps are refused
  with the reason. A grid is read over the bounds of its active voxels (leaves and active tiles) and
  averaged while it is read over blocks of factor^3 voxels so that its longest side fits
  `maxResolution` (256, at most 2048): the full-resolution Disney cloud (1.5e9 active voxels) never
  becomes a 6 GB dense grid. Voxel i's centre is at i x scale + translation (OpenVDB's convention).
- **Placement**: `size` > 0 scales the box to that many metres along its longest side, its bottom
  centred on `position`; 0 keeps the file's own size and place, moved by `position`. Grids are read
  as stored: a file from a Z-up tool lies on its side. `renderer::Scene` builds each volume on its
  own: one that did not change keeps its resources, and it keeps the voxels it read (up to 512 MiB in
  all, shared by volumes of the same source), so edits of the optics or the placement do not read the
  file again; another file, grid, resolution or seed does.
- **The plume** (`MakeSmokePlume`): 64 x 128 x 64 voxels of 2.5 cm, a swaying column of value noise
  that widens with height and fades out in its top 30%.
- **On the GPU** (`renderer::BuildVolume`, `renderer::Scene`): per volume, the densities as an
  R16_FLOAT 3D texture with a zero voxel around them (hardware trilinear filtering through the static
  linear-clamp sampler reads zero outside), and majorants for cells of 8^3 texels: the largest
  texel trilinear filtering reaches from inside a cell, as rounded to half floats, times the
  extinction. `GpuScene::volumeTable` holds a `gpu::VolumeData` per volume that loaded, with the
  bindless indices of its resources. `shader/VolumeLookup.hlsli`, shared with the CPU reference (which emulates the filter,
  `renderer::SampleTexture3DClampedR16`), marches a 3D DDA over the cells that skips empty ones:
  delta tracking finds collisions, ratio tracking (Russian roulette below 0.1) transmittance; the
  Henyey-Greenstein phase function is sampled exactly.
- **Transport** (`Integrator.hlsli`): every ray, camera or bounce, is delta tracked through the
  volumes up to its surface, each volume on its own: the nearest collision wins (the first collision
  in a sum of media is distributed as the nearest of each medium's first collision, and the medium
  it is in is the one that scattered), and each volume is tracked only up to the nearest collision
  found so far. A collision is a path vertex: the throughput takes that volume's albedo, NEE samples
  a triangle light (the light tree without a receiver cosine, or by power) and the sun, their
  transmittance through the volumes (the product of each one's ratio tracking estimate; and the
  clouds, for the sun), weighed by the power heuristic against phase sampling, which continues the
  path. NEE from surfaces is dimmed by the volumes' transmittance too, which casts their shadows. Scattering events are not
  bounces: a path takes up to `pathtracer.volumeEvents` (256) of them on top of its `maxBounces`
  surfaces, and Russian roulette ends a walk only once its throughput has fallen below 0.25 (as the
  clouds' walks do), so walks through a bright medium are not cut short by chance. ReSTIR DI and GI
  and the radiance cache stay off while the scene has a volume: they do not model media.
- At a collision on the first segment the guides and debug views show the medium: its albedo, a
  normal facing the camera, the collision's distance.

Validation:

- `tests/VolumeTests.cpp`: placement and padding; along 3000 random rays the density never exceeds
  the majorant of the DDA's segment (its ends included); ratio and delta tracking match a 1 mm ray
  march of exp(-optical depth) for rays of optical depth 0.1-3, also up to a surface halfway;
  averaging down keeps the mass; the phase function integrates to 1 and its samples follow its CDF
  for g from -0.5 to 0.9; a disabled volume is transparent, a missing file gives none and says why.
- `tests/VdbTests.cpp`: zlib streams made by zlib (stored, fixed and dynamic Huffman blocks)
  inflate; corrupt ones fail with a message; LZ4 blocks and Blosc frames (stored, split into byte
  streams, 256-byte blocks with leftovers, 2- and 4-byte elements); a small writer's files in every
  encoding (raw, active mask, zlib, Blosc in one or 256-byte blocks, floats or halves, tiles and
  inactive values) read to the same voxels in the same place; reading at a lower resolution equals
  averaging the full grid down; listing grids, and why one cannot be read.
- Real files (not in the repository): openvdb.org's `smoke`, `smoke2`, `fire`, `explosion` and
  `bunny_cloud` and the Walt Disney Animation Studios cloud (eighth and sixteenth resolution) decode
  to the sums of densities (leaves and tiles) an independent reader finds, to 1e-11.
- `Integrator_VolumeVanishesInAWhiteFurnace`: with albedo 1 in a uniform environment every pixel is
  0.18 within 0.1%; `Integrator_OverlappingVolumesVanishInAWhiteFurnace` the same with two crossing
  plumes of different densities and anisotropies.
- `Integrator_TwoHalvesOfAVolumeLookLikeTheWhole`: two copies of the plume at half its extinction,
  lit from the side by the sun, give the image of the whole within 2% (512 spp).
- `Scene_VolumeResourcesFollowEdits`: a volume that does not change keeps its resources when another
  is added or fails to load; the table holds the volumes that loaded.
- `Integrator_VolumeNeeAndPhaseSamplingAgree`: three views, the plume's shadow on the wall and the
  plume lit from the side in a 12-degree sun, and the plume with its shadow on the ground under a
  3 m lamp: NEE with MIS and sampling alone agree within 4% at 512-1024 spp (at 16 times that, to
  0.15%, 0.26% and 0.04%); taking the transmittance out of any of the four NEE estimates fails it
  (the side-lit plume doubles). Sampling alone carries the noise: under a 1.2 m lamp it was 2.5% at
  1024 spp, too close to the tolerance.
- GPU against the CPU reference: `smoke` (320 x 180, 16384 against 1024 spp) -0.03%, relative MSE
  3e-4; the Disney cloud (eighth resolution, 700 m wide, extinction 0.05 /m, g 0.85) above
  `cumulus` +0.06%.
- Cost (RTX 5070, 1920 x 1080, 1 spp): `smoke` traces in 7.2 ms (1.6 ms without its plume, 7.7 ms
  with openvdb.org's smoke in its place), the Disney cloud over `cumulus` in 2.3 ms (0.75 ms
  without). A dense, bright medium is noisy: the cloud (albedo 1, g 0.85) still sparkles at 256 spp.
- The volume has a kernel of its own (`PathTracerVolume.hlsl`, `AIR_PT_VOLUME`; its pipeline is
  created the first time a scene has a volume): compiled into the plain kernel, the tracking code
  cost every other scene 1-6% (cornell_box +4.9%, sphere_field +5.8%, door +1.3%, sunset +5.4%,
  three alternating rounds each), with no volume to track.
- Not modelled: emission (a fire's temperature grid), extinction varying with wavelength, a sparse
  layout for the path tracer (its grids are dense: 2 bytes a voxel), Z-up files.

### 8.13 Real-time volumes: ray marched, lit through moment shadow maps

Tracking the volumes along every path (§8.12) is exact but costs a frame what the volumes' many
scattering events cost. In real time (`pathtracer.volumeMarch=1`, the default, when not accumulating;
`2` also when accumulating, to measure it) the paths ignore the volumes and every pixel ray marches
them over its path traced surface instead. The design follows Mueller's description of a production
volume renderer (SIGGRAPH 2026): per-pixel marching of sparse 4-bit bricks; a moment shadow map
rendered once per light (b0 in R16, four moments in RGBA16) and looked up everywhere, on async
compute; segments of up to four overlapping volumes per ray; light from the volumes' surroundings
(here probes) scaled by an occlusion grid; blue-noise jitter that accumulation or a temporal filter
resolves; adaptive sampling groups that share lighting over 2 x 2 and 4 x 4 pixels; mip levels of the
volumes; lights cast volume shadows by default, those that matter most to the volumes. Files:
`src/features/pathtracer/src/VolumeMarcher.*`, `VolumeShadowLayout.*`, `shaders/VolumeMarch*`,
`VolumeShadow*`, `VolumeProbes*`; `src/renderer/` `VolumeBricks.cpp`, `BlueNoise.cpp`,
`shader/VolumeBricks*`, `shader/MomentShadow*`.

**Data** (`renderer::Scene`, `GpuScene::volumeMarch`, `volumeLevels`, `lightGroups`):

- *Bricks* (`renderer::BuildVolumeBricks`, `shader/VolumeBricks.hlsli`): each volume at three levels of
  detail (2^l voxels averaged), cut into bricks of 4^3 voxels stored as 5^3 4-bit codes (the apron
  voxel makes trilinear filtering local to a brick) scaled between the brick's half-float minimum and
  maximum, an indirection table (empty bricks hold none) and per brick position its Chebyshev
  distance to the nearest allocated brick (8 bits, counted up to 15), so that a march leaves all the
  empty bricks closer than that at once. The plume keeps 2177 of 9537 bricks; its densities read back
  within 0.0003 on average of the path tracer's texture.
- *Occlusion grid*: per 8^3 voxels the volume's own mean transmittance over 32 directions, marched at
  the coarsest level with diffusion's effective extinction, sigma_t sqrt(3 (1 - albedo)(1 - g
  albedo)): light that scatters on its way in reaches deeper than Beer's law says.
- *Light groups* (`renderer::BuildLightGroups`): one per emissive instance, its centre, area, summed
  normal, mean radiance, power and radius; the light triangles carry their group.

**Passes** each frame, around `PathTracer.Trace`:

| Pass | Queue | What it does |
|---|---|---|
| `VolumeMarch.Shadows` | compute, async | the moment shadow maps, again only when the scene's version or the shadow settings change |
| `PathTracer.Trace` | graphics | `PathTracerVolumeShadows.hlsl` (`AIR_PT_VOLUME_SHADOWS`): paths that light surfaces through the maps; writes the frame's samples and their first hit's distance (`PathTracer.FrameSamples`) |
| `VolumeMarch.Probes` | compute, async, beside the trace | 512 probes per volume, 16 paths each |
| `VolumeMarch.March` | graphics | every pixel's ray through the volumes in front of its hit, over its samples, into the accumulation; under a denoiser it also rewrites the guides where the volumes hide the surfaces |
| `PathTracer.Resolve` | graphics | under a denoiser, also the frame without the volumes (`PathTracer.ColorBeforeVolumes`) |

- **Moment shadow maps** (`MomentShadow.hlsli`, `VolumeShadowLayout.cpp`): up to
  `pathtracer.volumeLights` (8) light groups, ranked by power over (distance to the volumes' box^2 +
  radius^2), and the sun get maps: orthographic over the box for the sun, octahedral around a point
  of the group, its depth through a square root (rays from a point cross the volumes in a short
  stretch of distances). A texel's ray is marched (`VolumeShadowMarch.hlsli`, `volumeShadowLevel` 1,
  `volumeShadowStep` 1 voxel) and its optical depth's power moments stored as half floats; a lookup
  reconstructs the transmittance in front of a depth with moment-based order-independent
  transparency's algorithm (Muenstermann et al. 2018; overestimation 0.25, bias 1e-3: rounded to
  half floats, moments need a stronger pull than 32-bit ones, `MomentTests.cpp`). A third slice holds
  the depth of the texel ray's first opaque hit, ray traced (past the light's own instance; for the
  sun also towards it), filtered as percentage-closer for points inside the volumes; surfaces trace
  their own opaque shadows and read the moments only.
- **Large emitters** (`volumeLightOrigins`, 4): a point sees a column of smoke over a bed of embers
  through its dense foot, which hides the embers' centre from the smoke above while their edges light
  it past the foot. An open emitter whose radius is at least a quarter of its distance to the volumes
  plus that radius gets a map from the centre of its area in each quadrant of its plane (around its
  centre, along the principal axes of the area). A surface reads the one nearest the point its path
  sampled on the emitter; the march reads one per pixel and frame (`MarchLightSample`: the pixel's
  quarter of the blue noise ranks, moved on every frame), so every pixel reads each in turn and
  accumulation or TAA averages them, at the cost of one.
- **Probes** (`VolumeProbes.hlsl`): 8^3 per volume at the cell centres of a lattice over its box
  trace the path tracer's paths (`AIR_PT_VOLUME` and `AIR_PT_PROBE`: they track the volumes), 16 a
  frame along a Fibonacci lattice turned at random per probe and frame. With `kFlagProbe` a path
  leaves out the light that reaches the probe without scattering from the sun and from the march's
  light groups, which the march adds itself; the rest (the sky and the surfaces through the volumes,
  the light the volumes scatter, other emitters) is projected onto L1 spherical harmonics per colour
  channel. The march scatters it once more, so its single scattering of the probes' light gives all
  orders beyond the first. The probe field (an RGBA32F 3D texture, `VolumeMarchShared.h`) keeps per
  probe the three channels and the occlusion grid's value there, filtered trilinearly within a volume.
  It is a running mean of the frames while the scene stands still and accumulates, 5% a frame when it
  does not.
- **The march** (`VolumeMarch.hlsl`, shared with the CPU in `VolumeMarch.hlsli`): a thread group
  covers 8 x 8 pixels, its lanes in Morton order; it gathers the volumes its rays cross in front of
  their surfaces and marches the first four. A ray steps from the first box it enters to its surface,
  `volumeStep` (1) voxels of `volumeLevel` (0) of the smallest voxel among its volumes, from a jitter
  in [0, 1) (its blue-noise rank moved on by the golden ratio every frame), and jumps over what the
  bricks' distances say is empty. The thread group reads its volumes and their level into groupshared
  memory once (`LoadRayVolume`, `LoadRayLevel`), and a step walks a volume's tables once
  (`BrickSample`: the indirection, then the brick or, where it is empty, the distance); a ray chooses
  each light group's map once (`MarchChooseMaps`), and volumes of one anisotropy share their phase
  function's evaluation. Each step: the volumes' extinction and scattering, the sun's light
  through its map, each light group's (exactly per triangle for up to 8 triangles, by their solid
  angle, Van Oosterom and Strackee, and the phase function at their centre; else a sphere or a disc of
  its area) through its maps, and the probes' light (the harmonics convolved with Henyey-Greenstein,
  which scales band l by g^l) times the ratio of the occlusion grid at the step to the probes' (at
  most 4): the grid is finer than the probes. A step's light is integrated as if constant over it
  (energy conserving); the ray ends where the transmittance falls below 1e-3. Over the surface: the
  volumes' light plus the surface's samples times their transmittance, the air (aerial perspective)
  fused at the depth the volumes' light comes from (its transmittance-weighted mean).
- **Adaptive sampling groups** (`volumeAdaptive`, `MarchRayShared`): lighting is most of a step's cost
  (70-85% here, 80-85% in Mueller's measurements), so a wave lights its steps together where
  neighbouring pixels would light them alike. It marches one grid of steps (from its rays'
  nearest entry, at their smallest step, so that a block's steps lie at the same depths on all its
  rays) and decides per block of steps. Once every ray it still marches has less than
  `volumeShareBelow2` (0.3) of the light from behind left (Mueller's criterion), or where a voxel at
  the block's depth covers `volumeShareFootprint2` (2) pixels or more (volumes close to the camera,
  whose pixels are many and lie within a voxel of each other), each 2 x 2 block of pixels lights 4
  steps, one per pixel at its own ray's depth, and every pixel's step takes the light of the pixel
  that lit it; below `volumeShareBelow4` (0.1) or from `volumeShareFootprint4` (4) pixels per voxel,
  4 x 4 blocks and 16 steps. A pixel lights per unit of scattering (`MarchLightAt`, valid in the empty
  parts of a box too), and only once a step of the block scatters, so empty space costs no light.
  Which pixel lights which step turns with a hash of the block, its first step and the frame: with a
  fixed order the front of the smoke, which shows most, took its light from one side, and wherever the
  light changes across the image it was biased (-5% over the embers at night). The tiles move by an R2
  offset every frame, so that blocks do not stay in place (else the converged light stepped every 4
  pixels). Densities, depths and transmittances stay every pixel's own; the wave skips emptiness where
  all its rays are empty, and all its lanes stay in the loop.
- **Under a denoiser** (DLSS Ray Reconstruction, §8.5): it reprojects its history with the guides,
  which describe the surfaces. Smoke over the sky moved with the sky, and smoke over a far wall with
  the wall, so moving the camera left trails of smoke behind and the smoke's light flickered as the
  history failed to match. As RR's integration guide asks for transparent layers, the march rewrites
  the guides where the volumes hide most of the surface (`DescribeVolumesInGuides`): from an opacity
  of 0.5, depth, motion and normal together describe the volumes (at the depth their light comes from,
  facing the camera), and the albedos (towards the volume's albedo, no specular) and roughness (towards
  1) blend by their opacity. The resolve also writes the frame without the volumes (the trace's samples
  resolved alike, equal to the frame where no volume is in front), `slots::kColorBeforeTransparency`,
  which RR takes as its color-before-transparency guide. Strafing past the `braziers` plumes up close
  at 0.015 m a frame (1920 x 1080, Quality), the last frame against a static camera's at its place
  (display luminance after x / (1 + x)): mean difference 0.0145 -> 0.0010, 99th percentile 0.158 ->
  0.0065 (the guides alone 0.0069, the frame without the volumes alone 0.0085); moving forwards at
  0.02 m a frame 0.152 -> 0.017. Over the last four frames the difference's own change from frame to
  frame (flicker) fell from 0.0126 to 0.0045 (99th percentile). Turning in place had no trails (no
  parallax), and a static camera's image is unchanged (within 0.0005).
- **Over frames** (`volumeTemporal`, `VolumeTemporal.hlsl`): what the march lights changes from frame
  to frame (its jitter, the maps it reads in turn, the blocks that share light). Accumulation and a
  denoiser of the whole frame average that; under a denoiser of the surfaces alone (NRD, §8.14) or
  none, `VolumeMarch.Temporal` does: the march writes its layer (the light in front, the transmittance,
  the depth that light comes from) instead of laying it over the surfaces, and the pass follows each
  pixel's layer point back to the previous frame along that depth, clamps the history found there to
  the 3 x 3 pixels around and blends in `volumeTemporalBlend` (0.1) of this frame. Under NRD at the
  `braziers` default view, the frame-to-frame deviation's 99th percentile went from 0.0079 to 0.0047
  (display luminance), and the grain over the embers is gone. 0.1 ms at 1080p.
- **Debug views** 11 (march steps per pixel, `debugScale` steps to the top of the Turbo colormap),
  12 (sampling rate: blue every pixel, green 2 x 2, red 4 x 4) and 13 (volumes per ray). Direct-only
  (8) and indirect-only (9) leave the probes' and the lights' light out of the march respectively.
- **Render graph**: the probes read the maps on the compute queue while the trace reads them on the
  graphics queue (reads in the same state no longer wait for each other, §5.4).

Parameters: `volumeMarch`, `volumeStep`, `volumeLevel`, `volumeShadowSize` (256), `volumeShadowLevel`,
`volumeShadowStep`, `volumeLights`, `volumeLightOrigins`, `volumeAdaptive`, `volumeShareBelow2`,
`volumeShareBelow4`, `volumeShareFootprint2`, `volumeShareFootprint4`, `volumeAir`,
`volumeShadowsEveryFrame` (render the maps every frame, to time them), `volumeTemporal`,
`volumeTemporalBlend`. Status: `volumeMarch` (whether it runs), `volumeMarchLights` (light groups with maps).

**CPU twin** (`pt::RenderVolumeMarchReference`, `VolumeMarchReference.cpp`; `aircli reference
--volume-march [--frames N] [--probe-frames N] [--volume-step S] [--volume-shadow-size N]
[--volume-lights N]`): the same shader code on the CPU, the maps marched and ray traced against the
reference's BVH and stored as half floats, the probes traced by the reference's kernel
(`AIR_PT_PROBE`), the surfaces by one with `AIR_PT_VOLUME_SHADOWS`, the march at full rate. It
accumulates `--frames` frames of one camera ray per pixel at the frame's sub-pixel offset, `--spp`
paths along it (16 by default). So the method can be measured against the path tracer that tracks
the volumes without a GPU, and the GPU against the method. `pt::VolumeMarchProbe` exposes the maps
and the light groups' light to tests.

Validation (`src/features/pathtracer/tests/VolumeMarchTests.cpp`, `tests/MomentTests.cpp`,
`tests/VolumeBricksTests.cpp`):

- An octant-sized triangle lights the march with exactly an eighth of its radiance (isotropic); a
  sphere and a square of 32 triangles are within 1% of the integral over their triangles, within 8%
  scattering forwards (g 0.5; the phase function at the centre, +5.6% at worst). A single triangle
  spanning an octant is 12% dark at g 0.5.
- The sun's map against the transmittance marched at a quarter voxel through the finest bricks, over
  1246 points the plume shades: 0.049 on average, 0.26 at worst. It is slightly too dark where the
  light enters (-0.05 to -0.08 at transmittances 0.7-1) and too bright deep inside (+0.08 at 0.1-0.4),
  the reconstruction's own error.
- The embers' four maps against the transmittance towards their four points: 0.027 on average; above
  1.6 m they let through 0.39 of the light, the embers' centre alone 0.025.
- Under adaptive sampling, the light a pixel lights for its neighbours times the scattering of their
  step is that step's own light where it is in smoke: within 3e-7 over 370 points of the `braziers`
  (three plumes of one anisotropy, the sun and four light groups).
- White furnace: the plume vanishes, 0.18000 at every pixel.
- Against tracked volumes on the CPU (24 x 24, the plume close up): in the sun from its side -2.9%, at
  night over its embers +0.9% (above the embers). With the probes on a lattice of 4^3 the first was
  -11%; with the embers' map from their centre alone the second was -44%, and -99% for the single
  scattering above the plume's foot.
- `PathTracer_RealTimeVolumesAreMarched` (Null backend): the passes and pipelines, the maps rendered
  once, the probes on the compute queue beside the trace, the status, the debug views, the maps
  rendered again after a change, tracking while accumulating and the march with `volumeMarch=2`.
  `PathTracer_RealTimeVolumesGuideDenoisers`: with a feature that reads the guides, the march writes
  them and the resolve writes the frame without the volumes, not when accumulating.
- GPU (`volumeMarch=2`, accumulating 512 frames of 4 spp, 160 x 90) against the tracked CPU reference
  (512 spp): `smoke` -0.01% (the plume +0.55%, relative MSE 0.006), `braziers` +1.1% (the plumes
  +1.4%); the GPU and the CPU twin agree within 0.3% in the plume.
- Adaptive sampling against the full rate (`volumeAdaptive=0`; GPU, 1920 x 1080, 256 frames
  accumulated, where a voxel covers about 5 pixels): the image means within 0.04% in the sun and at
  night; per 8 x 8 pixels at most 2.1%, 99% of them within 0.6-1.5%, where hard shadow edges on the
  smoke (a wall's) soften by up to 3 pixels. From 24 m away, where nothing shares by footprint, within
  0.25% everywhere.

Cost (RTX 5070, 1920 x 1080, 1 spp, `accumulate=0`):

| Scene | Tracked | Trace | March | Probes (async) | Busy |
|---|---|---|---|---|---|
| `smoke` | 5.3 ms | 1.9 ms | 0.48 ms | 0.44 ms | 2.4 ms |
| `braziers` | 10.1 ms | 2.4 ms | 1.19 ms | 0.92 ms | 3.6 ms |

Without adaptive sampling the march takes 0.86 ms (`smoke`) and 3.4 ms (`braziers`), 0.83 and 2.7 ms
sharing by transmittance alone: in these close-ups (a voxel covers about 5 pixels) the footprint does
most of it. Without any lighting it takes 0.30 and 0.61 ms. The brick distances, the volumes in
groupshared memory and one walk of the tables per step took a tenth off. Four maps per ember bed
cost the `braziers` march 0.03 ms over one map. Mueller reports 0.63-1.82 ms for the main view of
three production scenes at 1080p on an RTX 5060 Ti (the shadows on async compute aside).

Not modelled: the light the volumes scatter onto surfaces (a wall next to the glowing plume at night
is 8-11% darker than tracked), volumes seen in reflections and refractions (BSDF-sampled rays from
surfaces do not meet them), more than four volumes per 8 x 8 pixels, the march through the cloud
layer (§8.10, which the trace kernels still render), detail finer than the probes beyond what the
occlusion grid restores, emission.

### 8.14 Real-time denoising: NRD and TAA

In real time (`pathtracer.accumulate=0`, 1 spp) the path tracer's frame is noise. Two chains turn it
into an image:

| Chain | Features | What it denoises |
|---|---|---|
| default (editor) | `pathtracer,nrd,taa,tonemap` | NRD the surfaces' reflected indirect light and the area lights' diffuse direct light, TAA the edges and the rest of the direct light; the volumes filter themselves (§8.13) |
| DLSS | `pathtracer,dlss,tonemap` | Ray Reconstruction the whole frame (§8.5), also anti-aliasing and upscaling |

A feature that consumes `kColorBeforeTransparency` denoises the whole frame: nrd and taa then stand
aside, and the path tracer describes the volumes in the guides (§8.13).

**Signals** (`slots::kDiffuseSignal`, `kSpecularSignal`, `Integrator.hlsli`): NRD denoises diffuse
and specular indirect light separately, divided by their albedos, with the length of the ray that
brought it. `TracePath` (with `kFlagSignals`) splits the light its first vertex reflects beyond its
next event estimation by the diffuse part of the BSDF sample it continued with
(`BsdfSample::diffuseWeight`), a medium's scattering as diffuse; its own emission, its direct light
and a miss's sky are in neither. ReSTIR GI splits its shading alike and adds it to the signals, and so
does probe_gi (§8.21) with its irradiance and specular light, where it finds them on the blackboard.
The direct light (next event estimation, ReSTIR DI) passed NRD at first: all of it filtered, the
shadows spread into the lit surfaces around them (edge-stopping by normals and depth does not see a
shadow's edge) and the frame lost 2% (`textured`) to 10% (`many_lights`) of its light. Left to TAA,
though, the shadows of area lights stayed grainy in motion. With `pathtracer.denoiseDirect` (on by
default, `kFlagDirectSignals`; the editor's "Denoise direct light") the diffuse lobe's part of the
emissive triangles' direct light goes to the diffuse signal too, from the trace's NEE and from ReSTIR
DI's shading (`LightPoint::diffuse`), and NRD smooths their shadows: the temporal noise of a pixel
0.0010 -> 0.0008 on `cornell_box`, 0.0134 -> 0.0106 on `many_lights`; its energy against
accumulation -0.24% -> -0.44% and -2.7% -> -4.2%, `veach_mis` unchanged (-1.0%). Not the specular
part: the specular filter smeared the sharp highlights of small lights (`veach_mis` -1.0% -> -6.1%,
blocks +271%); nor the sun's: its sharp shadows washed out entirely, and a disc of half a degree
casts them nearly noise free. (The shadows lost on `many_lights` are its small lights' concentrated
light spread over surfaces of other albedos; RELAX's fast-history clamp, luminance edge stopping and
pre-pass blur, now `nrd.fastHistorySigma`, `phiLuminance`, `prepassBlur`, do not remove it.) The albedos (`GuideAlbedos`, `Bsdf.hlsli`) are the lobes' directional albedos as the BSDF weighs
them (the diffuse lobe's `1 - Es(wo)`, a coat's inner part). The signals are exposed like sceneColor
and dimmed by the air like it, but not by the volumes in front: those pass `kSurfaceTransmittance`.

**nrd** (`src/features/nrd/`, D3D12, `AIR_WITH_NRD`): NVIDIA's NRD 4.18 built from source
(`cmake/AirThirdParty.cmake`: NRD, ShaderMake and MathLib downloaded into `.deps`, its shaders compiled
to DXIL with our dxc; normal encoding R10G10B10A2, linear roughness). Three passes after the path
tracer, at the render resolution:

| Pass | What it does |
|---|---|
| `NRD.Prepare` | each lobe's light divided by its albedo (at least 0.01), sanitized and packed with NRD.hlsli (RELAX: with the hit distance; REBLUR: YCoCg and the normalized hit distance), the normal and roughness packed |
| `NRD.Denoise` | NRD's own dispatches, recorded with D3D12 into the RHI's command list: a root signature and pipeline per NRD pipeline (root CBV, one descriptor table, static samplers), its textures (the permanent pool, its history, the device's textures; the transient pool transients of the frame's graph, declared written by the pass, so they share memory with the frame's other transients, e.g. the path tracer's reservoirs, dead by then; states tracked across dispatches), a shader-visible descriptor heap and an upload buffer for its constants, both rings over the frames in flight. The render graph's textures end in the states it declared |
| `NRD.Composite` | `color += transmittance * (diffuseAlbedo * (denoised - noisy) + specularAlbedo * (...))`: exactly the signals NRD saw are replaced; emission, sky, volumes and anything the signals do not carry stay as they were |

The editor renders below the viewport under NRD (Render panel, "Render scale", 0.67 by default) and
TAA upsamples: at 1920 x 1080 a frame of `sponza` took 22.8 ms at full size, 10.3 ms at 0.67 and
5.8 ms at 0.5, with the image at 0.67 hard to tell apart. Primary rays are about 1 ms of such a frame
(`maxBounces=0` without NEE or ReSTIR), so a rasterized first hit would save at most that.

Parameters: `enabled`, `denoiser` (0 RELAX, the default; 1 REBLUR), `historyFrames` (30),
`antiFirefly` (off: it clamps bright samples, 4-5% of `sphere_field`'s light), `view` (1: the
denoised signals alone, the global illumination, in place of the frame; the editor's "GI only"). Camera
matrices are the left-handed view with the path tracer's view depth, the motion vectors the path
tracer's (pixels, previous - current) scaled to UV, the jitter its own.

**taa** (`src/features/taa/`, any backend): the Upscale stage behind nrd. Each output pixel gathers
the 3 x 3 render samples around it (at pixel + 0.5 + jitter, a Gaussian of the distance), reprojects
its last result with the motion vectors (Catmull-Rom, kept within the 2 x 2 texels around it), clips
it to a box in YCoCg and blends in 0.1 of the frame; so it also upsamples a frame rendered below the
output size. It stands aside for accumulated frames (`kRealTime` 0) and debug views. The box decides
whether the mean survives (`Taa.hlsli`): around the frame's own noisy samples (mean +- 1.25
deviations) it is drawn from skewed noise, mostly dark with a few bright samples, so its centre lies
below the true mean in most frames and its width is small, and the history (which holds the true
mean) was clipped down: TAA alone took 5% of `sphere_field`'s light. So `TAA.Fast` first keeps a fast
history (0.25 of each frame, clipped only far out: 3 deviations widened by the pixel's temporal
deviation, whose second moment its alpha keeps), and `TAA` clips a still pixel's history to the fast
history's 3 x 3 box (centre unskewed by the frames it averages; 1.6 x `clip` deviations widened by
what the frames' temporal variance leaves in it). A moving pixel (half a pixel of motion, or any
camera motion: smoke over the sky has the sky's motion vectors) uses the frame's own box as before,
the fast history too, so that nothing trails; it gives up some of the mean while it moves. Both
histories round to half precision at random (`StochasticHalf`): converting on store truncates on this
GPU, and an average that rounds every update down settles half a step times the frames it averages
below its inputs.
Weighing samples by 1 / (1 + luminance) against fireflies (Karis) took 5% of the Cornell box's ceiling
light, whose few pixels hold half the image's energy: the input is denoised, so it is not done.

Measured (RTX 5070, D3D12; display luminance after x / (1 + x)):

- `cornell_box` 960 x 540: one frame's RMSE against 4096 accumulated spp 0.027 noisy, 0.013 NRD,
  0.0067 NRD + TAA.
- `braziers` 960 x 540: RMSE 0.128 noisy, 0.016 NRD, 0.014 NRD + TAA; mean +0.01%.
- `braziers` 1920 x 1080 static: the frame-to-frame deviation's 99.9th percentile 0.073 with NRD
  alone (jittered edges crawl), 0.0084 with TAA (DLSS RR 0.0064). Strafing past the plumes up close
  at 0.015 m a frame, the last frame against a static camera's at its place: 99th percentile 0.013,
  the error's flicker 0.0035 (DLSS RR 0.012 and 0.0045).
- Cost at 1920 x 1080: `NRD.Denoise` 1.7 ms (`cornell_box`) to 2.0 ms (`braziers`), `NRD.Prepare`
  and `NRD.Composite` 0.1 ms each, TAA 0.1 ms.

#### Energy

A denoiser of noise that is skewed (rare bright samples) loses light wherever it clips or clamps, and a
filter that spreads shadows loses it where they meet the light. The mean of 32 real-time frames (after
96, 480 x 270) against 2048 accumulated ones, and one frame's RMSE in display luminance x / (1 + x):

| Scene | Before (energy / RMSE) | Now | NRD alone | TAA alone | Frames alone |
|---|---|---|---|---|---|
| `sphere_field` | -9.4% / 0.046 | -2.2% / 0.029 | -1.5% | -0.9% | -0.1% |
| `many_lights` | -12.9% / 0.067 | -2.7% / 0.053 | -1.7% | -1.7% | -0.1% |
| `textured` | -3.0% / 0.019 | -1.2% / 0.0065 | -1.3% | -0.3% | -0.2% |
| `coated` | -3.5% / 0.023 | -1.7% / 0.0088 | -1.7% | -0.8% | -0.6% |
| `cornell_box` | -1.5% / 0.0051 | -0.5% / 0.0083 | -0.5% | -0.1% | 0.0% |
| `material_grid` | -1.7% | -0.5% / 0.0036 | -0.5% | -0.2% | -0.1% |
| `braziers` | | +1.0% / 0.011 | +1.0% | +0.9% | +1.0% (the march's own, §8.13) |

- What went: NRD's anti-firefly (4-5% of `sphere_field`), NRD on the direct light (shadows spread:
  2-10%), TAA's clipping to the frame's skewed neighbourhood (5% of `sphere_field` alone), half
  precision truncation in TAA's history (0.1-0.2%), guides that did not follow the lobes.
- What is left: NRD on the indirect light, 0.5-1.7%, and none of RELAX's settings (history clamping,
  antilag, luminance edge stopping, pre-pass blur, history length, 32-bit textures) moves it; about
  two thirds of it at `sphere_field`'s edges, where the jitter switches a pixel between surfaces. TAA
  0.1-1.7%. In a white furnace (all light indirect, ReSTIR GI's noise heaviest) the chain is still
  3-4% below accumulation on `textured` and `coated`.
- Cornell box: the RMSE rose (0.0051 -> 0.0083) where the light's edge meets the dark ceiling. TAA's
  Gaussian reconstruction (`blend` 1: the frame's own mean) puts 0.38 nits outside the edge where the
  reference's box filter has 0.05; the old clipping cut that halo, and some of the light with it.
- Trails (the last frame of a strafing camera, 64 frames, against a static camera's at its place,
  99th percentile of the error): `braziers` 0.0153 (before 0.0153), `cornell_box` 0.0110 (0.0106),
  `sphere_field` 0.096 (0.085).

Validation: `Nrd_RefusesOnNullDevice`, `Taa_FiltersRealTimeFramesOnly`, `Taa_KnowsWhenTheCameraMoves`,
`PathTracer_SignalsForDenoisersOfSurfaces` (the trace and ReSTIR write the signals, the march leaves
the guides alone and filters its layer), `Editor_DenoiserChoice`; on the GPU the D3D12 debug layer
reports no errors for `cornell_box` and `braziers` with `pathtracer,nrd,taa`.

### 8.15 Material textures

A material may take a texture set (`SceneDesc::textureSets`, `Material::textures`): two RGBA8
textures of one size that repeat, `color` (the base colour, sRGB) and `surface` (the tangent-space
normal's x and y mapped to [0, 1] with z following, roughness, metallic). They multiply the
material's base colour, roughness and metallic (set those to 1 to take the textures as they are) at
the mesh's texture coordinates times `Material::uvScale`.

- **Shading** (`LoadSurface`, `Integrator.hlsli`): both textures bilinear at level 0 (a path has no
  footprint to choose a level by; accumulated samples filter what it aliases), except the camera's first
  surface in real time (below). The normal
  map bends the shading normal in the triangle's tangent frame along increasing u and v (from its
  positions and texture coordinates), orthogonalized against the interpolated normal; a bent normal
  below the geometric surface is ignored. What its lobes send below the surface is mirrored back above
  it (§8.2, "Shading normals"), the specular lobes' is lost. Hooks: `LoadTextureSet` (a bindless
  `StructuredBuffer<TextureSetData>`, `IntegratorParams::textureSets` from `FrameData::textureSets`)
  and `MaterialTextureSample` (bindless `Texture2D`, the static linear wrap sampler); on the CPU,
  `SampleTexture2DWrapRGBA8` emulates the hardware: 8 fractional bits, sRGB decoded before filtering.
- **Filtered texturing** (`pathtracer.textureFilter`: on when not accumulating; `kFlagTextureFilter`): one
  sample a frame takes one texel of the footprint a pixel covers, so a normal map finer than the pixels
  hands every frame other normals and a glossy surface other reflections: distant water became a grain of
  reflected town that no denoiser could tell from noise. The camera's first surface instead reads its
  textures over the pixel's footprint: a ray cone (Akenine-Moller et al. 2021) as wide as the hit
  distance times the pixel's angle (`IntegratorParams::pixelSpread`, from the camera's field of view and
  the render height), stretched along the ray's slant (16 times at most, as far as the anisotropic filter
  reaches), its axes taken to texture coordinates through the triangle's mapping and sampled with
  `SampleGrad` (`MaterialTextureSampleGrad`, static sampler s3: anisotropic, wrapping). The textures carry
  mip levels (`BuildMaterialTextureMips`, in parallel at upload: the colour averaged in linear values, the
  normals as their mean direction) and a third texture per set, `TextureSetData::spread` (R8 with mips):
  how far the normals within a texel spread, sqrt(1 - |mean of the unit normals|^2). It widens the lobes
  (Tokuyoshi and Kaplanyan 2019: alpha^2 += 2 spread^2, at most 0.18), but only so far that a lobe stays
  above the horizon (at most 0.25 slant^2): widened fully, an isotropic lobe at a grazing view sent most of
  the light into the surface, and the distant water lost its reflection (a flat sea at roughness 0.4 kept
  under half of it). The guides (normal, roughness) carry the filtered values, so a denoiser sees what the
  pixel shows. On `harbor` (1280 x 720, DLSS Ray Reconstruction from 0.667, still camera, 96 frames): the
  mean frame-to-frame change of the water's reflection fell from 0.41 to 0.11 levels of 255, of the open
  water from 0.35 to 0.06, of the town from 0.36 to 0.17. Accumulating, and in the CPU reference, the
  textures stay at level 0 (the samples filter them, unbiased); neural sets filter stochastically
  (§8.16). Filtered against level 0 (both accumulated, `textureFilter=2` / `0`), `textured`'s mean moves by
  +1.0%. Textures take a third more memory (`MaterialTextures_MipsAverageAndMeasureTheNormalsSpread`).
- **Cutouts** (`Material::alphaCutoff`, `Cutout.hlsli`): where the colour texture's alpha is below
  the cutoff the surface is a hole (leaves, chains, decals). The instances of cutout materials are
  non-opaque in the TLAS (`TlasInstance::opaque`, D3D12 `FORCE_NON_OPAQUE`), every other instance is
  forced opaque, so the ray queries (`TraceClosest`, `TraceVisible`, ReSTIR's, the probes'; the SER
  variant makes its hit object from such a query) see candidates only on cutouts and commit those that
  `AlphaCutsOut` keeps. The CPU reference's BVH runs the same function on a cutout's triangles. Scenes
  without cutouts measured the same trace time as before. The cutoff is fixed once the scene is
  uploaded (`SetMaterial` keeps it); neural texture compression leaves the cutouts' sets alone (the
  codec drops the colour's alpha); the volumes' moment shadow maps take every triangle as opaque.
- **Procedural sets** (`MaterialTextures.cpp`): a height field per material whose slopes give the
  normal map, with colour, roughness and metallic from the same pattern, from integer hashes and
  value noise that repeat with the texture. `MakeBrickTextures` (red bricks in mortar),
  `MakeTileTextures` (glazed tiles in grout), `MakeMetalPlateTextures` (brushed metal, seams, rivets).
  The `textured` scene uses all three at 512 x 512.
- **Validation**: `MaterialTextures_*` (sampling, the sets, Validate), `Integrator_TexturesScaleTheMaterial`
  (a flat grey texture renders as that grey), `Integrator_NormalMapsKeepTheLightInAWhiteFurnace`:
  `textured` in a white furnace (16 bounces) is within 1.2% of the environment (3.2% dark before the
  mirror of §8.2) and gains nothing. GPU against the CPU reference on `textured`: +0.05%.
  `Integrator_CutoutsLetLightThrough` (a half-transparent panel before an emitting wall).

### 8.16 Neural texture compression

A scene's texture sets may go through neural texture compression (Vaidyanathan et al., *Random-Access
Neural Compression of Material Textures*, SIGGRAPH 2023) with NVIDIA's LibNTC (RTXNTC 0.10 beta):
a set's seven channels (colour, the normal's x and y, roughness, metallic) become a few grids of
4-bit latents and a small MLP (48 -> 64 -> 48 -> 32 -> 16, int8 weights) that decodes a texel from
them and its position. `cmake/AirThirdParty.cmake` downloads the SDK's prebuilt `libntc.dll` (Windows
x64) and the library's headers and shaders at the commit that release pins (`AIR_WITH_NTC`, never
committed); `renderer/NeuralTextures.h` loads the DLL at run time from next to the executable. CUDA
compresses and decodes through the driver (no toolkit); without the DLL or an NVIDIA GPU the codec
says why and scenes keep their textures.

- **Modes** (`NeuralTextureOptions`, `aircli --neural-textures off|load|sample[,BPP[,STEPS]]
  [--ntc-cache DIR]`, the editor's Scene panel and `aireditor --neural-textures`):
  - **Decode on load**: compressed, then decoded once on CUDA into ordinary textures: the memory on
    disk / in transit shrinks, the renderer is unchanged.
  - **Decode on sample**: the GPU keeps only the latents (an RGBA8 2D array: LibNTC's BGRA4 texels
    widened, which filter the same since x / 15 is exact in 8 bits) and the MLP's constants and
    weights (`TextureSetData::latents`, `neural`), and the path tracer decodes a texel at every
    camera-visible hit with LibNTC's own shader code (`libntc/shaders/Inference.hlsli`, int8 dot
    products). The filter is stochastic (Pharr et al., *Filtering After Shading With Stochastic
    Texture Filtering*, 2024): the hit picks one texel with a hash of the hit and the frame, the
    bilinear weights as its probabilities, so one decode replaces four. Deeper vertices, whose
    footprints are wide, read the set's coarse copy (a quarter of its resolution, box filtered in
    linear light, `kNeuralTextureCoarseFactor`; what ray cones would choose at most of them), and
    ReSTIR reads the first surface's material from `PrimaryHit` (§8.7), so a pixel decodes once a
    frame. The decoder lives in the kernel variants with the neural parts (`PathTracerNeural.hlsl`,
    `PathTracerGiNeural.hlsl`, `AIR_PT_NEURAL`; also the clear coats' models, §8.17), used while the
    scene has such sets: compiled into the other kernels its registers cost them 7-10%. The volume and
    radiance cache kernels read the coarse copy everywhere.
  - Either way the scene's texels become the decoded ones (with the int8 weights, as the shader
    decodes), so the CPU reference renders what the GPU does.
- **Compression** (`NeuralTextureCodec`): `PickLatentShape` for the rate (4 bits per texel asks for
  3.75), 20000 training steps (about 4 s a set on an RTX 5070 whatever its size; LibNTC's default
  100000 adds a few dB), the colour learnt in sRGB. Results are cached by content and settings
  (`<temp>/airender-ntc`). Every channel must belong to a texture of the set's metadata
  (`AddTexture`, `SetChannels`), else LibNTC learns NaN.
- **Measured** (`textured`'s three 512 x 512 sets): 2 MiB of RGBA8 each to 113-140 KiB (14-18x), PSNR
  54-56 dB at 20000 steps (58-63 at 100000; photographed materials reach about 30 dB at 4 bpp). Images
  accumulated over 2048 frames: decode on load +0.04% against the source textures; decode on sample (the
  stochastic filter at the first surface, the coarse copy beyond) -0.12% against decode on load, as
  much as decoding four texels bilinearly at every vertex (the shader's int8 decode against CUDA's);
  the stochastic filter at every vertex gave -0.28%, shading single texels where bilinear shades their
  average (normal maps and roughness are not linear in the image). Cost at 1920 x 1080 in real time:
  `PathTracer.Trace` 3.9 ms with ordinary textures, 7.9 ms decoding on sample (the whole frame 8.4 ->
  12.4 ms); decoding at every vertex and in every ReSTIR pass took 81 ms. LibNTC's cooperative-vector
  path (FP8 weights on the matrix units) needs its weights converted on the device by LibNTC with our
  D3D12 device, not done yet.
- **Validation**: `aircli ntc-check` decodes every texel of `textured`'s sets with the shader
  (`NtcCheck.hlsl`, the code the path tracer runs) and compares with CUDA's decode: under 1 / 255 RMS
  per channel, means within 3e-4. `NeuralTextures_*` (the coarse copy, a scene's latents and its
  kernels on the Null device, and with LibNTC a codec round trip and the cache), and
  `Editor_NeuralTexturesReloadTheScene`; on the GPU the debug layer reports no errors.

### 8.17 Neural shading: clear coats

A material may wear a clear coat (`Material::coat`, `coatRoughness`, `coatColor`): a rough
dielectric interface (index 1.5, GGX) over a layer that absorbs (`coatColor` is what it lets through
at normal incidence, one way) over the material itself. The light the interface reflects has a
closed form; the light that enters, bounces between the base and the underside of the interface and
leaves again (the inner part) has none. Layered materials like this are where neural materials pay
off (Zeltner et al., *Real-Time Neural Appearance Models*, 2024): a small network stands in for an
evaluation that is otherwise a stochastic simulation. `pathtracer.coatModel` chooses how the inner
part is evaluated (`Bsdf.hlsli`):

| Model | What it is |
|---|---|
| 0 neural (default) | the approximation times `exp(z)`, z from an MLP trained for the scene's coated materials: noise free |
| 1 random walk | the reference: one walk between the interface and the base per evaluation, with next event estimation to wi from both ends weighed by the power heuristic (position-free layered BSDF, Guo et al. 2018, as pbrt-v4's `LayeredBxDF` evaluates it); unbiased and noisy |
| 2 approximate | one bounce off the base through a smooth interface, `(1 - F(wo)) (1 - F(wi)) f_base(wo', wi') T(wo') T(wi') / eta^2`, times `1 / (1 - albedo * 0.596)` for the diffuse light the interface sends back down |

- **The interface**: pbrt-v4's rough dielectric (reflection and refraction, either side, radiance and
  importance transport, visible normal sampling restricted to a lobe), the Fresnel term exact.
- **Sampling** serves all three models: the interface's reflection with probability
  `F(wo) / (F(wo) + (1 - F(wo)) * luminance(base * coat^2))` (clamped to [0.1, 0.9]), else the base's
  lobes; the inner part evaluated at what was drawn is weighed by that mixture's pdf, so every model
  is unbiased with respect to its own BSDF and MIS works as for any material. The walk evaluates from
  a seed hashed from the hit, the frame and wi: the same direction gets the same estimate wherever a
  frame evaluates it.
- **The network** (`NeuralCoat.hlsli`, shared by HLSL and C++): 32 inputs (the directions outside and
  refracted into the layer, their half vectors, azimuth, how far the base's lobe peaks there, sines
  and cosines of those angles, the material), two hidden layers of 16 ReLUs, three outputs, 852
  parameters. It corrects the approximation multiplicatively (`|z| <= 6`), so the analytic part keeps
  the peaks and the colour and the network learns a smooth factor.
- **Training** (`NeuralCoat.cpp`, on the CPU): `CollectCoatMaterials` samples the scene's coated
  materials, a textured one by its texels; every step draws 4096 samples (a material, wo from grazing
  to normal incidence, wi half from the sampling above and half uniform), each with the mean of four
  walks as its target, and takes an Adam step on the relative L2 error of the inner part (unbiased in
  the targets' noise: the gradient is linear in them). 1500 steps take about 2.5 s on 23 threads,
  deterministic (chunks summed in order); results are cached by the materials and settings
  (`<temp>/airender-neural-coat`; the version in its key goes up when the coat's code changes). The
  path tracer trains when the coated materials change: at once without a network, else once the scene
  has been unchanged for 30 frames (an editor slider keeps the last network meanwhile); the CPU
  reference trains (or finds) the same network. Its weights reach the shaders as a constant buffer
  (`Device::GetBindlessCBV`): every thread reads the same weights.
- **Kernels**: coats are compiled only into the kernels with the neural parts (`AIR_PT_NEURAL`:
  `PathTracerNeural.hlsl`, `PathTracerGiNeural.hlsl` and `ReSTIR*Neural.hlsl`, used while the scene
  has coated materials or neural textures); elsewhere a coated material is its base. Compiled into
  every kernel, even unused, the coat cost `cornell_box` 8.0 -> 24.3 ms a frame (the walk's loop inlined
  into ReSTIR's resampling loops: 47x in `ReSTIRDI.Initial`), its approximation alone 8%. The volume and
  radiance cache kernels render coated materials without their coats.
- **Measured** (`coated`, RTX 5070): the network's inner part against 256 walks per direction, over
  the scene's material samples: 2.2% relative RMS error (the approximation 12%; much of the 2.2% is the
  reference's own noise); directional albedos within about 1% of the walk's. Images accumulated over
  2048 frames at 320 x 180 against the walk: network +0.01% (blocks of 8 x 8 pixels: median +0.01%,
  5th-95th percentile -0.2% to +0.5%), approximation -0.71%; the CPU reference with the same network
  agrees with the GPU's (block median +0.02%). White furnace (the bases white, the layers clear): the
  walk 0.940 (a rough interface at grazing angles loses some light to its single scattering) to 1.008
  (`Coat_WhiteFurnaceRandomWalk`); with the scene's own shapes (64 bounces) the image means are walk
  -0.13%, network -1.5% (white bases are outside what it trained on), approximation -4.1%. Cost at
  1920 x 1080 in real time (frame / `Trace`): the approximation 11.4 / 5.0 ms, the network 16.7 / 6.3
  ms, the walk 22.6 / 6.1 ms (and noisy).
  A walk limited to 10 events (pbrt's default) lost 8% of a white coated base: light the interface
  traps by total internal reflection keeps much of its weight for several round trips, so the limit is
  64 and Russian roulette ends walks early.
- **Car paint** (`Material::flakes`, `flakeRoughness`, `flakeColor`; scene `car_paint`): under the
  coat, a share of what the light meets is metallic flakes, a metal of `flakeColor` whose flakes'
  normals spread like a GGX surface of `flakeRoughness`; the rest is the material's own base (its
  pigment). The walk's base is that mixture (`CoatBaseContext`: both lobes evaluated, either sampled
  by the share), the approximation takes it too, and from the outside the base's samples draw the
  flakes' GGX lobe about the mirror direction in that share (`BsdfContext::flakeProbability`), so
  sampling, evaluation and MIS agree. A coloured layer over them (`coatColor`) tints the flakes'
  light as a candy paint's does. The network's inputs grew from 32 to 40: the flakes' share,
  roughness and colour, and how far their lobe peaks at the refracted half vector; without flakes
  they are 0, and the first layer's other weights are drawn as before, so a coat over a plain base
  trains exactly the network it did (980 parameters). On `car_paint` (accumulated, 640 x 360, 256
  frames): the network against the walk -0.02% (16 x 16 blocks within -0.4% .. +0.2%), the
  approximation -0.31% (5th percentile -6.1%). Not modelled: the sparkle of single flakes (glints).
- **Validation**: `aircli coat-check [--scene NAME]` (the network and the approximation against the
  walk: errors, albedos), `Coat_*` (white furnace, absorption, reciprocity of the walk, sampling against
  uniform integration for the walk and the approximation, with flakes too, kernels on the Null device),
  `Coat_FlakesConserveEnergy` (white flakes in a white pigment reflect all the light; gold flakes in a
  blue pigment reflect gold towards the mirror direction and blue elsewhere),
  `NeuralCoat_LearnsTheRandomWalk`.

### 8.18 Scenes from model files

`renderer/SceneFiles.h` reads model files into a `SceneDesc` and composes the file scenes of §8.1 from
them. Their assets are never committed: `python3 tools/air.py fetch-scenes [NAMES]` downloads them
from pinned commits into `.deps/scenes/<scene>/` (`AIR_SCENE_ASSETS` elsewhere; the renderer looks
there too), each with its license:

| Scene | Source | License |
|---|---|---|
| `picapica` | SEED (Electronic Arts), `SEED-EA/pica-pica-assets` at b433c2e (an archive, sha256 checked) | CC BY-NC 4.0 |
| `sponza` | Crytek; `KhronosGroup/glTF-Sample-Assets` at 8f49239, `Models/Sponza` | the license that repository names for it |
| `helmets` | the same repository: `FlightHelmet` (CC0), `DamagedHelmet` (CC BY 4.0, ctxwing), `SciFiHelmet` (CC0) | as listed |
| `zorah`, `zorah_courtyard` | NVIDIA RTX Kit's Zorah sample, its geometry export v2 (`developer.download.nvidia.com/ProGraphics/nvpro-samples`, a 7.8 GB 7-Zip archive, sha256 checked; fetched only by name, unpacked with 7-Zip, then its clusters built: §8.22) | MIT (its `LICENSE`) |

A file scene without its assets fails to load with the command that fetches them. `aircli scenes`
lists the file scenes too (loaded when their assets are there), `aircli render|reference --model
FILE[,X,Y,Z[,HEIGHT[,YAW]]]` adds any model file to any scene, and the editor's scene list holds them.

- **Libraries** (`cmake/AirThirdParty.cmake`, `AIR_WITH_MODEL_FILES`, downloaded into `.deps` like the
  SDKs): ufbx 0.23.1 (FBX, OBJ), cgltf 1.15 (glTF), stb_image (PNG, JPEG, TGA), compiled into one
  static library without our warnings. Without them `ModelFilesAvailable()` is false and imports
  report it.
- **Import** (`ImportModel`): a mesh per mesh and material part (glTF primitive), an instance per node
  with its world transform, in metres and y up (ufbx converts FBX's axes and unit; `metresPerUnit`
  overrides a file whose unit is wrong). FBX and OBJ count v upwards: v becomes 1 - v. Normals the file
  lacks come from the faces. `materialFor` replaces a material by its name, `skipMaterial` and
  `skipNode` leave geometry out.
- **Materials**: glTF's metallic-roughness factors and textures (base colour sRGB with its alpha;
  roughness from green, metallic from blue), normal map, alpha mode (`MASK` and `BLEND` become cutouts
  at their cutoff, 0.5 for blend), a constant emission (`emissiveFactor`, strength; emissive textures
  are left out), a clear coat (`KHR_materials_clearcoat` above 0.5). `PackMaterialTextures` resamples a
  material's textures to one size (the largest, at most `maxTextureSize`, 1024 by default, 2048 for
  `helmets`): box filtered down, bilinear up; decoded in parallel, each file once.
- **Normal maps**: glTF's +y points up the image, towards decreasing v, while the renderer bends along
  increasing v (§8.15), so green flips (`normalGreenUp`); the same holds for FBX and OBJ after their v
  flip. Checked with the glTF sample `NormalTangentMirrorTest` (`--model`): the normal-mapped spheres,
  with mirrored texture coordinates too, are lit like the real geometry beside them.
- **picapica**: the PICA PICA files hold geometry and material names only (the demo's materials are
  not in the release), and the names say what they were: `PicaMaterial` makes coloured plastics in
  matte, satin and glossy finishes, metals, rubber and dark glass of them, a clear coat for
  `Coated_Black_Glossy`, emissive LEDs and lights for the robots. The mug, the books, the crayons'
  labels and the decals take the textures in the release's folders (the decals as cutouts); the
  machines' `Plastic_Decals` have none and are left out, as are the blue display stands each model was
  shown on (the diorama's is its floor). Scales differ by file and the mug's unit is wrong, so they are
  given per file. One robot is imported and six more instance its meshes.
- **sponza**: every material of the file scales its texture by 0.588 (a constant diffuse factor the
  original export carried), which leaves its stone reflecting 10-20% where limestone reflects 40-60%;
  as most of the arcades' light arrives by bouncing, that darkened them by the factor per bounce. The
  scene keeps the textures alone (stone 25-36%), at EV100 11 for the shade that fills the view.
- **Measured** (RTX 5070): loading takes 3.9 s (`picapica`), 1.8 s (`sponza`), 1.9 s (`helmets`), most
  of it decoding textures; a real-time frame at 1920 x 1080 with `pathtracer,nrd,taa,tonemap`: `sponza`
  21 ms (`Trace` 8.2 ms), `picapica` 18 ms (5.3 ms). The D3D12 debug layer reports no errors for the
  three in real time. GPU accumulation against the CPU reference: `sponza` -0.08%, `picapica` -0.04%.
- **Limits**: emissive textures, transmission and texture transforms' offsets and turns are not read (their
  scale is, §8.25); textures are sampled at level 0 (§8.15).
- **Validation**: `SceneFiles_*` (texture packing and the normal's flip, a glTF and an OBJ written by the
  test: transforms, units, v, materials replaced and skipped; the names and the missing-assets
  message), `Integrator_CutoutsLetLightThrough`.

### 8.19 Real-time clouds

In real time (`pathtracer.cloudMarch`, 0 off, 1 when not accumulating (the default), 2 always) the
clouds of §8.10 are not walked through by every path: a `cumulus` frame at 1920 x 1080 under
`pathtracer,nrd,taa,tonemap` took 93 ms (`Trace` 89 ms), and takes 8.0 ms with them marched (the
clouds' passes 0.76 ms). `src/CloudMarcher.h` follows Schneider's Nubis (the clouds of Horizon Zero
Dawn and Forbidden West, SIGGRAPH 2015-2023): the density is ray marched rather than tracked, empty
space is skipped whole (the majorant cells of `CloudLookup.hlsli`, which bound the density the way
Nubis' signed distance field bounds its voxels), a frame marches a sixteenth of the render's pixels
and reprojects the rest. Its passes run before `PathTracer.Trace`, into three maps the path tracer
reads with `kFlagCloudMaps` (`CloudMaps.hlsli`):

| Pass | Map | Read by |
|---|---|---|
| `Clouds.Shadow` | R32F, 512 x 512 over one tile of the clouds (they repeat): the optical depth along the sun from each point of their base up through the layer (steps of at most 25 m), indexed where the drifting base lies; rendered when the scene changes and whenever the wind has moved the detail 16 m over the base | every sun NEE below the clouds (`CloudSunTransmittance`): the transmittance of the point where the sun's ray crosses their base, instead of ratio tracking |
| `Clouds.Sky` | RGBA32F, 128 x 128 over the upper hemisphere (the octahedron's upper half): what the clouds add to and leave of the sky towards each direction, seen from the camera (48 steps, fixed offsets) | rays that leave the scene after a bounce (`EscapeRadiance`): the clouds are kilometres away, so one viewpoint serves the scene |
| `Clouds.March` | one pixel of every 4 x 4 block of the layer, a different one each frame in a Bayer order (96 steps; the ray, its steps and its samples towards the sun jittered) | `Clouds.Reconstruct` |
| `Clouds.Reconstruct` | RGBA32F + R32F at the render's size: the marched pixels blended into their history (0.5), the others reprojected along the depth of the clouds' light (and back along the wind's step), read through a Catmull-Rom filter and clamped to the march's 3 x 3 neighbourhood as far as parallax moves it (from a quarter of a pixel, fully from one) | the camera's rays (`AddCloudLayer`): the clouds' light added and what they let through scaling the sample and the denoiser's signals, where the ray found nothing before their front |

- **Light at a step**: the sun's single scattering with the clouds' phase function (§8.10, delta-M
  scaled) and an optical depth towards the sun from 8 samples whose steps grow by 1.6 from 20 m (to
  1.4 km), each at a place jittered along its step every frame: at fixed places the far, long steps
  stamped the outlines of the clouds they reached into the light as bands; the
  light that scattered more than once, isotropic, falling off as the two-stream solution of a
  conservative slab, `4.4 sqrt(density) / (1 + 0.3 tau)` times the sun's irradiance over 4 pi (octaves of
  single scattering, Wrenninge et al. 2013, came out 50% dark inside cumulus, whose optical depths
  towards the sun are tens); the sky's light from 8 directions above and below, `0.4 (up (0.3 + 0.7 h)
  + down (1 - 0.7 h))` at a height h in the layer. Each step integrates its light with its own
  extinction (Hillaire 2016). The air in front dims the clouds' light and adds its own where they hide
  the sky, as a path's walk sees it.
- **Matched** to the path traced clouds (`cloudMarch=0`, accumulated) on `cumulus` at 640 x 360, the
  march accumulated with `cloudMarch=2`: the image's mean -2.4% (8 x 8 blocks: 5th percentile -9.3%,
  95th +20.5%; the march's sunlit sides a little dark, their shaded sides a little bright), -0.1%
  with the sun at 25 degrees, azimuth 160 (-6.3%, +24.6%); cirrus included. (The diffused light scaled with the
  density itself made the thinner stratocumulus 8% dark: with its square root.)
- The layer was half the render's size at first (a quarter of its pixels; under the editor's render
  scale of 0.67 a ninth of the output's): the clouds were soft and their outlines blocky against the
  sky. At the render's size with a 4 x 4 pattern the march lights as many pixels a frame as before,
  and a still view is sharp after 16 frames, its outlines antialiased by the jittered rays.
- **Cirrus**: the march crosses the sheet behind the layer once (`MarchCirrus`): the sun's single
  scattering through a thin slab in closed form, `p (1 / muV) exp(-tau / muV) (1 - exp(-tau (1 / muS -
  1 / muV))) / (1 / muS - 1 / muV)` for the cosines muV and muS of the view and the sun, and the sky's
  light from above scattered as much as the sheet dims, through the air in front of it. It dims the sun
  of the layer's steps (taken where the ray enters the layer) and of the shadow map's lookups (exactly:
  the map does not hold it, its wind is not the layer's). The sun's term grows by `1 + 0.6 tau / muV`
  for the light the sheet scatters on forwards more than once. Matched to the path traced sheet
  (`cumulus` without its layer, `--clouds 0.00001`): +0.4% (the upper sky 0.0%), +0.1% with the sun
  at 25 degrees, azimuth 160.
- **Fine structure**: clamping the history to the sparse march (texels 4 pixels apart) erased
  whatever was finer, the cirrus' fibres most (they came out smeared and 18% dark in places). The
  clamp only guards against parallax, clouds at other depths coming into view: where the cloud's
  depth moves the reprojection less than a quarter of a pixel from that of a point at infinity the
  history is kept as it is (a camera that turns, or stands still), and fully clamped from a pixel.
  A camera flying 30 m a frame while turning shows no trails.
- **Flow** (`Clouds::flow`, 250 m, `flowPeriod`, 16 s; `CloudDetailFlow`): while the bodies drift, their
  fringe churns in place. The detail's coordinates move along a swirl (the curl of two products of
  sines, cells of 300 to 600 m, rising at 0.2 to 0.6 of it) by up to `flow` metres; two phases half a
  period apart are cross-faded, each restarting where the other has all the weight (a flow map: motion
  without the stretching of advecting the texture for ever). The detail only erodes, so the majorants
  still bound the density and the paths' walks see the same clouds. The shadow map is rendered again
  every 32nd of the period. Against the march accumulated at the same clock the real-time layer's
  error is 0.00090 at 1/60 s a frame (0.00085 without the flow). The editor drives the clouds' clock
  with its frames' wall time (`cloudWindStep` each frame) times a time-lapse factor. The clouds'
  passes at 1920 x 1080: 1.17 ms (sky map 0.42, march 0.52, reconstruction 0.23).
- **Wind** (`CloudData::windX` / `Z`, from `Clouds::windSpeed` and `windHeading`, 12 m/s by
  default): real-time frames advance the clouds' clock, `pathtracer.cloudTime` (seconds), by
  `pathtracer.cloudWindStep` (1/60 s; 0 stills them); accumulation holds it, so the paths' walks and
  an accumulated march see the clouds where it stopped (the CPU reference at time 0). The base density drifts with the wind; the detail half again as fast and rising at
  a quarter of its speed, so the fringes billow and change while the bodies hold their shape (Nubis
  animates its detail the same way). The offsets wrap to their periods (the tile holds 25 detail
  periods; the cirrus, twice as fast aloft, every 1000 km), the DDA's cells move with the base, the
  shadow map is indexed where the base lies, and
  `Clouds.Reconstruct` follows its history back along the wind's step as well as the camera's motion.
  The shear and the curl (§8.10) are baked, so the clouds lean downwind. Against the march accumulated
  at the same clock (`cumulus`, 960 x 540, 160 real-time frames, the sky's rows): the mean absolute
  error of the tone-mapped layer is 0.00085 at 12 m/s, as still (0.00091), and 0.00118 at six times
  that (without the cirrus); its gradients match the reference's. Blending fresh pixels at 0.25 instead of 0.5 lost to it
  in all three (0.00097, 0.00100, 0.00152), and the history read bilinearly lost a little sharpness
  in a strong wind.
- A yawing camera (0.5 degrees a frame) shows no trails. What a moving camera brings in at the edges
  has no history to follow back: `Clouds.Reconstruct` marches those pixels at once (upsampled from
  the sparse march they showed as streaks along the edge for 16 frames); yawing a degree a frame it
  takes 0.31 ms instead of 0.10.
- Not done: the clouds in the real-time volumes' shadow maps (with `volumeMarch` the paths walk
  through the clouds); the sky map's parallax for points far from the camera; the furnace walks
  through the clouds (`furnace=1` checks their energy, §8.10).
- **Validation**: `PathTracer_RealTimeCloudsMarchIntoMaps` (the passes, the shadow map only when the
  scene changes, the layer's history, none while accumulating).

### 8.20 Subsurface scattering

A dielectric material may scatter the light it does not reflect beneath its surface
(`Material::subsurfaceRadius`, per channel, metres; `subsurfaceAnisotropy`): skin, marble, jade, wax,
milk. The material's dielectric BSDF already splits its light that way (§8.3): of the light the
specular lobes do not reflect, `1 - Es(wo)` enters, and its diffuse lobe returns it as if where it
entered, `(1 - Es(wi)) / (pi (1 - EsAvg))` on the way out. Subsurface scattering keeps both factors
and moves the second: the light that enters at x_i is carried beneath the surface to where it leaves,
x_o, and leaves through the exit lobe there (`BsdfMaterial::subsurfaceExit`, white, integrating to 1).
The base colour stays what the material reflects in all; with the radius going to 0 the material is
the plain dielectric again, exactly. (`Subsurface.hlsli`, `SubsurfaceProfile.hlsli`.)

- **The medium**: homogeneous beneath the surface, its single-scattering albedo chosen so that a
  half-space of it reflects the base colour in all: a table of that reflectance by Monte Carlo
  (400000 walks per entry, single-scattering albedos `1 - (1 - i/31)^3`, g = 0, 0.3, 0.6, 0.9),
  inverted into the BSDF LUT as `sqrt(1 - albedo)` per colour (`kLutSubsurface`; textured colours
  look it up per shading point). Its extinction is `1 / (radius s(A) (1 - g))`, Chiang et al. 2016's
  scale `s = 1.9 - A + 3.5 (A - 0.8)^2` with the anisotropy's similarity scaling: the light spreads
  about `radius` whatever g (without it g = 0.9 spread ten times as far, past any profile's reach).
- **Three models** (`pathtracer.subsurfaceModel`, `aircli reference --subsurface-model`):

  | Model | What finds x_o |
  |---|---|
  | 1 random walk (default) | the medium inside the mesh itself: free flights against rays of the scene, Henyey-Greenstein scattering, out where a ray reaches a surface first. Unbiased for any shape: light through thin parts, from a lit back, around corners |
  | 2 Burley | a profile R(r) of the distance from x_i, Burley's normalized diffusion (Christensen and Burley 2015), the exit found by a probe ray through a disc around x_i (on the plane of the normal half of the time, of either tangent a quarter; one of up to 4 hits on the entering mesh, every axis and channel in its pdf) |
  | 0 neural profile | the same probe, R(r) Burley's times `exp(z(log(r/d), A, g))` from a 3-16-16-1 MLP fit to the half-space walk |

- **Colour channels** walk together: one channel, at random, draws every distance of a walk, and each
  channel's light is weighed by the balance heuristic over the three channels' pdfs of the whole
  walk (one-sample MIS, as pbrt-v4 weighs its wavelengths): the weight stays below 3 times the
  product of the channel's albedos. Weighing each segment on its own bounded the segments but not
  their product: in the white furnace 1.1% of the light went missing into the rare enormous weights
  of long walks, even at 4096 frames.
- **In the path tracer** (`TracePath`): at a subsurface vertex the path takes the specular lobes
  (the vertex's BSDF, the base colour black) or goes beneath, by the lobes' energy towards wo (`(1 -
  Es(wo)) A` against `Es(wo)`, clamped to [0.1, 0.9]); beneath, the vertex becomes x_o with the exit
  lobe, its normals outwards. ReSTIR DI and GI see the specular lobes at the first surface; a path
  that went beneath there gathers its own light (NEE at x_o included) and records no GI candidate, and
  the GI candidate's pdf includes the lobe's probability. The denoisers' guides take the base colour
  for the diffuse albedo, and the light from beneath is the diffuse signal. Compiled into the kernels
  with the neural parts (`AIR_PT_SUBSURFACE` with `AIR_PT_NEURAL`, chosen while the scene has
  subsurface materials); elsewhere (volumes, the radiance cache) the material is the plain
  dielectric. Meshes must be closed with their triangles winding outwards (the probe's exits must
  face the way x_i does: counting the back of a thin slab as a half-space created 50% more light there
  in the white furnace).
- **The neural profile** (`SubsurfaceFit.cpp`, `aircli subsurface-fit [--write FILE]`): the half-space
  walk at 22 colours (0.05 - 0.99) and 7 anisotropies (0 - 0.9), 200000 walks each (16 s on 24
  threads), histogrammed in 50 bins of log(r / d) from -6 to 4; the MLP (353 parameters, compiled into
  the shaders as constants, `SubsurfaceProfileNetwork.h`) fit to `log(walk / Burley)` per bin, weighed
  by the bin's share of the light, by Adam (6000 steps, 2.4 s). Its profile follows the walk's with a
  relative RMS of 0.056 against Burley's 0.196 (the light-weighted error per colour and g, averaged),
  the light in all within 1.4% (Burley 1.0%); worst near colour 0.99, whose tails pass the last bin.
  Evaluated with its loops unrolled (immediate weights, activations in registers): looped, the
  network made the trace 2.6 times slower.
- **The probe's budget**: up to 12 rays along the chord, of which only hits on the entering mesh count
  towards its 4: a budget of all hits lost the light where the chord ran through the neighbouring balls
  first, a dark cross on each.

Validation (`tests/SubsurfaceTests.cpp`, scene `subsurface`):

- The half-space walk reflects the colour it was given (6 colours and anisotropies, 40000 walks:
  within 1% plus the walk's noise); the shaders' network equals the CPU's; the compiled network follows
  the walk at least twice as closely as Burley with its energy within 3%.
- White furnace (the furnace scene's spheres, radius 5 / 2 / 1 cm): walk 0.1797, Burley 0.1793, network
  0.1766 (a white furnace's colour 1 lies past the fit's 0.99); on the GPU over `subsurface`, the
  objects -0.2% with the walk (the plain dielectric's own -0.05%), the profiles -2.5% (the balls'
  curvature).
- A thick slab under a uniform sky reflects as the plain dielectric of its colour: all three models
  within 0.3%.
- GPU against the CPU reference (`subsurface`, the walk, 320 x 180): the means agree to 0.0003%, 20 x 20
  blocks within the CPU's noise.
- `subsurface` lit from behind (accumulated, 320 x 180): against the walk, the profiles' median 8 x 8
  block -2.3%, the balls 15-44% dark (the walk carries the light of their lit backs through them; jade
  spreads 8 cm in a ball 44 cm across), the slab 70% dark (the sun through it). Neural and Burley differ
  little there: the profile's shape matters less than what a profile cannot do.
- Cost at 1920 x 1080 in real time (`PathTracer.Trace`): walk 6.4 ms, Burley 5.8, network 6.25; the noise
  of a frame on the balls alike for the three (relative deviation 1.0-1.5). The walk, exact and no
  dearer here, is the default.
- Not modelled: refraction at the boundary (the exit lobe is the dielectric's diffuse one), single
  scattering's glints, a medium that varies inside (textured colours set the medium at x_i).

### 8.21 Probe GI: indirect light without ray tracing

`probe_gi` renders a real-time frame's indirect light, the sky's and what other surfaces reflect,
without ray tracing hardware: its rays march a voxelized copy of the scene and the screen's depth. The
path tracer still renders the first surface: its direct light (NEE / ReSTIR DI, the sun) and emission.
When probe_gi consumes `slots::kExternalGi` the path tracer stops after that surface's BSDF sample and
leaves the sky the first bounce sees to it (`kFlagExternalGi`; ReSTIR GI and the neural radiance cache
are off); `pathtracer.debugView=15` is the reference of what probe_gi must add (§8.4). Chains:
`pathtracer,probe_gi,taa,tonemap`, or with `nrd` before `taa`. (`src/features/probe_gi`,
`shaders/ProbeGiShared.h`.) Under nrd the GI joins the denoiser's signals (`GiComposite.hlsl` adds
each lobe's light to `kDiffuseSignal` / `kSpecularSignal`, §8.14), so NRD filters it with the rest:
added to the frame alone, behind the probes' and pixels' own histories, only TAA smoothed it, and a
moving camera left grain in the shadows. A static camera's displayed frame, sponza at 1280 x 720
(render scale 0.67), last 24 of 200 frames: noise 1.24% -> 0.86% (the ray-traced GI's 0.99%), 16 x 16
block flicker 0.50% -> 0.24% (0.25%); cornell_box 0.53% -> 0.24%. NRD costs the GI its light as it
does the ray-traced GI's: the frame's mean -0.9% (sponza, RELAX; REBLUR -1.6%), -1.2% (cornell_box).

- **Voxel cascades** (`VoxelScene.cpp`): `cascades` (6) boxes of 128^3 voxels around the camera, the
  finest voxel `voxelSize` (5 cm), each cascade's twice the last's, stored toroidally (a voxel at its
  world coordinates mod 128). Each holds an unsigned distance field (R8, exact within 2 voxels,
  trilinear); per brick of 4^3 voxels the Chebyshev distance in bricks to the nearest brick a surface
  crosses; and its surface voxels (a triangle passes within half a diagonal of the centre), sparse: an
  index texture into a pool of 104-byte `SurfaceVoxel`s with up to six faces (+x .. -z). A face keeps the
  albedo the voxel shows that way (what the BSDF reflects in all, averaged over directions: a
  dielectric's coat 0.08 plus 0.92 times its base, a metal its mean Fresnel), how much of the voxel it
  covers, the averaged normal and where the surface lies along it from the centre, the light it
  reflects that way and, of that, its direct light (RGB9E5, written with stochastic rounding: rounded to
  the nearest, a value blended at 0.2 stops moving once a step is below half a unit of its mantissa, short
  of what it converges to). Both sides of a triangle reflect; a back side counts a quarter.
- **Voxelization** (`Voxelize*.hlsl`, on the GPU from the scene's triangles, instances culled on the
  CPU by their boxes): a work item per triangle and brick its band reaches (flagged where it may cross
  the brick's voxels), exact point-triangle distances by atomic minimum, a slot per surface voxel, the
  faces' attributes weighted by closeness and by the triangle's area (a lamp's 300 small triangles must
  not outweigh the floor around it), textures at the voxel's footprint (each set's GI texture, at most
  256^2 with mips), cutouts through their alpha. With a band of 4 voxels (a brick) every small triangle
  reached 27 bricks and sponza's coarse cascades lost 80% of their work items (light through walls,
  +11% GI); at 2 voxels it reaches about 7.
- **Moving with the camera**: a cascade's origin snaps to 8 voxels and moves when the camera is 8
  voxels from its centre (with 16 and 24 a camera moving ahead had 40 of the finest cascade's voxels before
  it, not 64: its probes' rays went on in the coarser, darker cascade sooner, and the frame was 3% darker than
  a still camera's there; twice as many, half as large updates cost 0.1 ms a frame). It then voxelizes only the bricks it did not cover (`scroll`): the slots of
  the voxels it left go to a ring of free slots that new ones take first, and new voxels start from the
  next coarser cascade's light until they are lit; they also go into a ring (`kFresh*`) whose voxels the
  lighting (only after a move, or observing) lights every frame for their first 8 frames, after the budget in
  the same dispatch: `ProbeGi.VoxelLight.Args` finds the young ones (a binary search of the ring by the frame
  each was made in) and sizes the dispatch to the widest cascade (moving 3 cm a frame through sponza, the last frame against a static
  camera's there: -4.1% before, -2.2%; lighting every voxel every frame, the bound, +0.6%). Sponza at
  1920 x 1080 moving 6 cm a frame: 0.6 - 1.8
  ms per move against 2 - 19 ms for a whole cascade (the first frame builds all six, 33 ms); the voxels
  equal a whole rebuild's. The pools grow: every cascade's counters are copied each frame into a
  readback ring, and where surface voxels or work items did not fit, the pool or the work buffer
  doubles and the cascade is built again (sponza's second cascade holds 262 000 at one end of the nave).
- **The voxels from what the camera sees** (`source=1`; `Observe*.hlsl`, `VoxelScene::AddObserve`): no
  triangles at all. Every frame every cascade compares its voxels with the depth buffer, so any geometry the
  first surface shows takes part (clustered meshes, rasterized or traced, whatever moves), at a constant cost
  instead of the triangles' spikes, and none of the scene's meshes or textures is read. A geometry texture
  (R32_UINT, 128^3, toroidal) keeps per voxel a state (fog: never seen; occluded: in view but far behind
  what it shows; propagated; observed) and a check point, the nearest surface point it knows (8-bit offsets of
  1/32 voxel, up to 3.9 voxels away), from which its distance follows.
  - *One dispatch for every cascade*: each of the observation's passes (the bricks' choice, the observation, the
    surfaces, each axis of the bricks' distances) runs once a frame over all the cascades observed, their constants
    in a table (`ObserveTable`; the listed bricks carry their cascade's slot): a cascade's passes alone were too
    small to fill the GPU and waited for each other (sponza at 960 x 540: the choice 0.046 -> 0.020 ms, the
    observation 0.096 -> 0.072, the surfaces 0.041 -> 0.029, the bricks 0.048 -> 0.032; the image alike).
  - *Which bricks* (`ObserveSelect`, one thread per brick of 4^3 voxels): only those a view may show are
    observed (the next two passes run a group per listed brick, an indirect dispatch): in a view's frustum
    (its five planes), and not wholly farther than the farthest depth of the tiles their box covers plus the
    thickness and a check point's reach (`ObserveTiles`: 16 x 16 pixels for the camera, 4 x 4 for the
    auxiliary views, whose pixels are larger), or moved into, or around the camera. A voxel no view shows
    learns nothing (one far behind what a view shows only that it is hidden: fog and hidden alike stop rays,
    and its check point still holds), so its state, slot, distance and brick occupancy (kept per cascade now)
    stay. Sponza at 960 x 540: the observation 0.42 -> 0.10 ms a frame, the surfaces' 0.11 -> 0.04, the view
    from the sun's frame 0.62 -> 0.32 (it spans the finer cascades whole, but the roofs hide the inside); the
    image, the flicker and a moving camera alike. An auxiliary view whose pixel spans more than 4 voxels at a
    cascade's centre (`kAuxFootprint`: the view from the sun, 0.75 m pixels, for the finest two) is left out of
    it: its coarse samples piled up beside the edges (as a moving camera's did), and without them sponza's GI
    came nearer the reference (mean 0.897 -> 0.944, error 0.481 -> 0.462, over 16 x 16 blocks 0.307 -> 0.277),
    and the sun's frame cost 0.1 ms less; Zorah's courtyard alike.
  - *Observing* (`ObserveUpdate`): a voxel in a view looks up the depth on its centre's ray (in front of that
    surface: empty; up to `thickness` (1) voxels behind: inside; farther: occluded), the foot of the
    perpendicular on that pixel's tangent plane where the view shows a surface there (a voxel beside a wall
    seen at a grazing angle), and the surface on the ray through a random spot of the voxel (one crossing it
    away from the centre's ray); the nearest of them is its check point. The candidates lie on the surface
    even where a pixel spans a voxel: the point a pixel's sample shows, and points of its tangent plane through
    that sample (where the centre's ray meets it within the pixel, and the foot), which stands for the surface
    over the pixel, so that every voxel near a surface a coarse view shows gets a point, not only those its
    samples fall in. The point at the pixel's depth on the centre's ray, as before, lay off a sloped surface by
    up to half a pixel times its slope, and the camera's view took it away again; the samples alone left the
    coarse views' surfaces sparse (Zorah's darkest corners, lit through the gaps, rose from 1.9 to 3.2 times
    the reference; with the planes 1.9).
  - *Remembering*: what it knew stays while its check point holds in every view: a view that sees past it
    drops it (what moved away), and a voxel a view shows in front of every surface cannot be inside one (a
    mesh seen from one side only looked thick). A view sees past a point only where each of the 2 x 2 pixels
    around it shows something farther (by 0.75 voxels and two pixels' footprint; silhouettes and grazing
    surfaces keep theirs) and its pixels span half a voxel at most there (a coarser view misses thin surfaces
    between its samples). The camera's view decides what it observes; the auxiliary views only tell of the
    rest. Then the more trusted state wins, and between equals the nearer check point. One step of a flood a
    frame takes a neighbour's nearer check point (where it holds), so distances are exact within the band after
    a few frames. With any one of the 2 x 2 pixels enough to drop a point, the coarse auxiliary views took away
    what the camera had found every few frames, and the camera's jitter at every silhouette: on sponza, still,
    18% of the pixels of the voxels' albedo (`view=4`) changed by more than 16 of 255 in 4 or more of 15
    frames (the triangles: 1.6%), 38% of the steps view (`view=6`, triangles 9.3%); now 3.6% and 9.3% (lowering
    `observeBlend` to 0.02 changed neither). Most of that was the views themselves: they traced through the
    frame's jittered sample, and nothing averages them, so the edges of distant voxels moved from pixel to pixel;
    through the pixels' centres 0.2% and 0.8% (the voxels barely change once seen).
  - *Surfaces*: a voxel whose check point lies in it gets a slot once a view shows that surface
    (`ObserveSurface`): one of its own candidates, or, for a check point it took from a neighbour or remembers,
    a view's pixel at the check point showing the surface there. With its own candidates only, the surfaces a
    view saw at a grazing angle, whose voxels mostly hold their neighbours' points, had no material in whole
    patches: looking along sponza's aisle, 4.2% of the camera's rays through the voxels (`view=4`) hit a
    surface without a face around (magenta), now none (the GI's mean 0.92 -> 0.95, Zorah's alike, the
    flicker alike). Each frame a view shows it, the faces its normal faces take the pixel's albedo
    (diffuse plus specular), normal, plane and coverage at 20%, and its **direct light** at 25%: what the view
    shows of the surface before the GI, without its emission and the air in front (`kGiScreenDirect`). The
    voxels need no shadow rays (`VoxelLight` gathers only their indirect light), and their direct light has
    the frame's shadows: the maps of a rasterized first surface, the sun's disc, every emitter. A voxel that
    loses its surface frees its slot; new ones are lit at once (the fresh ring, every frame).
  - *Fog*: space never seen stops rays (`fog`, on: occlusion over leaks). A ray that meets fog goes on in the
    next coarser cascade (`FogHit`: it may have seen more), in the coarsest it ends there, dark. A hit that
    lies in a fog voxel is fog whatever surface voxels stand beside it (`FogHit`, `VoxelRadiance`): taken as a
    hit of that surface, every lit surface a coarse view had found reached a voxel further into what no view
    saw around it, and, the ray going on in the coarser cascade, a voxel of that one's. From inside sponza's
    upper gallery, 18 m from the camera, the two patches of sunlight on its floor (3 m^2, seen by the view from
    the sun alone, 0.75 m pixels) lit rays over 14 m^2, and the gallery's irradiance was 1.8 times the path
    tracer's. Four views of sponza, the irradiance against the reference in linear values (blocks of 8 x 8
    pixels, the lighter preset / the full one): the mean 1.15 / 1.14 -> 1.09 / 1.07 of it, the relative error
    0.40 / 0.40 -> 0.37 / 0.35, the blocks within 25% of it 56% / 55% -> 60% / 63%. (Counting the fog voxels
    around a hit as dark surfaces instead darkened every surface seen at a grazing angle, whose own voxels have
    fog right behind them: the mean 0.92. More `thickness` did nothing at 2 and opened holes at 3. Auxiliary
    views of 256 pixels made it brighter, 1.19, of 64 darker, 1.03: more is seen, and what is seen is lit.)
    The voxels around the camera are empty (it is never inside a surface); a cascade that moved starts the
    voxels it did not cover as fog, or empty where the next coarser one saw no surface within 1.5 of its voxels.
  - *Auxiliary views* (`auxView`, on; `slots::kAuxView`): the camera alone left sponza's GI at 19% of the
    reference (everything above and behind the camera fog; with `fog=0`, 342%: the sky through every unseen
    wall). So the path tracer also traces one low-resolution view a frame (`PathTracer.AuxView`,
    `pathtracer.auxResolution` 128, 0.06 ms) through the same kernel, which probe_gi observes beside the
    frame: in turn the six faces of a cube around the camera (`renderer::AuxViewCamera`) and, under a sun, a
    view from 2 km towards it back at the camera, 2 x `auxSunExtent` (48 m) wide, nearly orthographic (what
    the sun lights: the air above a courtyard the camera stands beside, through which its sky comes), centred
    on the camera to a whole texel across it. Sponza (1280 x 720, 200 frames, the GI alone against
    `pathtracer.debugView=15`): camera only 0.2, with the cube 0.77 (the courtyard's floor 0.34; measured
    before the rules of *Remembering*), with the sun's view too **0.91** (triangles: 0.93); per ninth of the
    image 0.87 - 1.12 (triangles 0.85 - 0.99). Zorah's courtyard, rasterized (whose clustered meshes the
    triangles cannot voxelize: 2.9, the sky through every wall): **1.14**, too bright in its darkest corners.
  - *A moving camera*: the coarse views' samples stand for the surface around them (the tangent planes of
    *Observing*), beside an edge for some air too, and nothing coarse takes that away again (*Remembering*:
    only views whose pixels span half a voxel see past a point). A view that moved with the camera brought a
    new set of samples every frame and the air they stood for piled up: sponza, the camera moving sideways
    1 cm a frame for 200 frames, the GI fell to 0.69 of the reference (the vault over the camera to a quarter;
    the voxels the camera sees unchanged, the rays of the probes and the cache meeting the extra surfaces),
    and to 0.62 after holding still for 200 more frames, against 1.13 for a camera that had stood there all
    along; moving 1 mm a frame (no cascade scrolled) 0.68 of the still camera's. The sun's view now keeps its
    texels in place (`PathTracer.AuxView`): 0.93 at the end of the move, 0.91 after holding, 0.91 for 4 cm a
    frame (the still camera 1.07, the triangles 0.93). What remains differs both ways, by place: the still
    camera's GI leaks where it never saw (the far end of the aisle 4 - 7x the reference, the moving one's
    2.5x), the moving one's vault is darker (0.74 against 0.98). Things tried that did not help: snapping the
    cube's centre to a grid (it then stood in pillars: 1.22 still), jittering the auxiliary views (the
    still camera's samples piled up like a moving one's: 0.70), no tangent planes beside edges (the samples
    alone leave holes: still 1.51), letting the coarse views see past points (0.93, more flicker risk).
  - *Cost* (RTX 5070, sponza 1280 x 720 rasterized, with `ssr`; the median of each pass over 100 frames: other
    programs on this machine stall passes now and then, and means jumped by 2x): probe_gi 3.3 ms before
    2026-11-13 (the probes' trace 1.4, observing 0.65, `VoxelLight` 0.39, the gather 0.23), **1.8 ms** with the
    probes on 32 x 32 tiles (`probeTile`, was 16: the trace 0.40, the GI's mean alike), a lighting budget of 2048
    voxels a frame (`lightingBudget`, was 8192: 0.26 ms, the GI 1% lower; four times that for 240 frames after a
    cascade was lit whole, `kWarmFrames`: the further bounces converge over cycles through every voxel, and door
    after loading was at 0.61 of the reference after 400 frames with 2048 alone, 0.74 so, 0.77 with 8192 always,
    converged 0.80) and the cascades from the third on
    observing every second frame (`kObserveEveryFrame`; one that moved observes at once: 0.43 ms); then
    **1.67 ms** with the new voxels lit in the budget's dispatch (`VoxelLight` 0.25 -> 0.14 ms, the GI alike). The
    lighting's time is that of its longest radiosity rays more than of its voxels (a budget of 512: 0.22 ms
    against 0.25): the second dispatch over the whole ring, which the observing cascades ran every frame, cost
    0.12 ms, and 0.07 ms sized to its young voxels. Then **1.47 ms** with the pixels' light at half the size each
    way (`halfRes`, `kGiHalfRes`): the gather and the history take the top left pixel of every 2 x 2 (the gather
    0.24 -> 0.08 ms, the history 0.09 -> 0.03), the composite brings it back to each pixel from the 2 x 2 texels
    around, as far as each one's surface (view depth, normal) is the pixel's, else the 3 x 3's nearest (+0.01 ms);
    last frame's surfaces, which the screen traces check, have that size too. The GI's mean alike (0.874 against
    0.879), its error against the reference 0.484 -> 0.492 (relative RMS; 8 x 8 blocks 0.355 -> 0.364), mostly in
    foliage; the flicker and a moving camera alike. ssr reads the irradiance at whatever size it is. The GI's mean
    0.90 -> 0.88 (0.89 without ssr; the triangles' 0.93 -> 0.89 with the same probes and budget); Zorah 1.14 ->
    0.84, its ninths nearer the reference (mean |log| 0.44 -> 0.34: the dark corners less bright); the flicker
    and a moving camera alike. Culling the observation per thread group to the views' frustums gave the same
    voxels and cost more (the groups still ran); a list of the bricks to observe (*Which bricks* above) does not.
    The auxiliary view 0.06 ms. 8 MB more per cascade (the geometry texture).
    Then, at 960 x 540 (a phone's render size) and 1280 x 720: 1.27 / 1.47 ms -> **0.73 / 0.89 ms** (medians;
    90th percentiles 0.94 / 1.10, the view from the sun's frames), the GI nearer the reference (error 0.484 ->
    0.462): the observation over listed bricks only, the sun's view left out of the finest cascades, 6 x 6 rays a
    probe, and the traces' reads issued together (VoxelTrace.hlsli: the 2 x 2 x 2 voxels' loops unrolled, a
    step's brick and distance read at once: the probes' trace 0.22 -> 0.13 ms). The traces are chains of
    dependent reads, so their time is the longest chain, not the work: halving the cache's probes saved 0.02 ms,
    larger probe tiles (48: 240 probes) left the probes' trace at 0.19 ms, a step limit of 24 a cascade or a
    larger least step changed nothing, and neither did running the voxels' lighting and the cache's rays in one
    pass without a barrier (the sum), packing several probes' rays in a group (slower: they diverge), nor reading
    only the faces towards a ray (slower: local arrays). Parameters for a lighter preset (`probeTile=48
    adaptiveProbes=0 cacheProbes=64 lightingBudget=1024 cascades=5`): 0.58 / 0.65 ms, the error 7% higher.
  - *The lighter preset* (`mobile`, on by default with `source=1`, the path for a phone's renderer; the triangles
    keep their parameters; for a phone's budget: the GPU time of a 5070 taken as some ten times a phone's, 0.25 ms
    at 960 x 540): it sets the parameters (`mobile=0` restores them: the full preset, 0.69 ms) to 5 cascades, 32 pixel probe tiles without
    adaptive ones, and the
    world's work in turns (`schedule=6`: the observation, the probes, the voxels' lighting, the probes, the cache's
    update, the probes; 4: the observation, the lighting, the cache, the probes, a frame each; 5: the observation,
    the probes, the lighting, the probes, the cache; the probes' turns under ssr only, whose specular light reads no
    probe rays; a cascade lit whole does everything at once. With the probes every 4th frame, those a moving camera
    passed jumped where their light changes much from one place to the next: sponza's potted plant moving sideways
    1.2 cm a frame, the largest change of a 16 x 16 block over 8 frames 5.4 -> 1.9 levels, ray traced 1.5; the
    start view's blocks above a level 15 -> 12, ray traced 14; 0.01 ms a frame more on average, the probes' frames
    as before), the coarse cascades observed every 8th turn and the finest two every second
    (`observeEvery`, `fineObserveEvery`), with budgets the latency-bound lighting and cache take at no cost
    (`lightingBudget=2048`, `cacheProbes=128`: at 512 / 32 the same time, the error 0.519 against 0.503).
    The still pixels' history is 4 times as long (`staticBlend=0.0025`, GiTemporal.hlsl's `kMaxHistory` 512), as
    the probes trace a quarter as often, once the light has converged (`kConvergingFrames`, 600 after a reset or a
    change of the lights: before, the voxels' rising light left it behind, the error after 400 frames 0.478 -> 0.50):
    their noise between a still camera's frames 20 apart 1.38 -> 0.76 of 255 (the full preset's 0.95), the error
    after 1200 frames 0.478 -> 0.489 (the history's reprojection blurs).
    Sponza at 960 x 540: every frame 0.16 - 0.20 ms (median 0.17, the probes' frame 0.20) against the defaults'
    0.67; the error against the reference after 400 frames 0.480 against 0.453 (40 pixel tiles 0.486, 48 0.503;
    the turns converge slower), after 1200 0.489 against 0.455; the mean 0.96 against 0.99. With the pixels'
    occlusion and normals (below), their light at half the size and the probes every second frame, 0.22 - 0.27 ms
    (mean 0.25, the probes' frames 0.27; the user's view through dlss, 836 x 623, 0.27 against 0.72; the occlusion's
    filter 0.005, the texels' hold test 0.005). The light was kept at a quarter of the size
    each way at first (`quarterRes`, `kGiQuarterRes`, 0.03 ms less): patches of it jumped under a moving camera
    (History, below: 16 x 16 blocks that changed by more than a level over 8 frames 20, at half the size 13, ray
    traced 10). What did not fit: 3 cascades (the sky
    leaked: error 0.92), 6 (the cache's frame 0.21 ms), adaptive probes (0.22 ms), 28
    or 24 pixel tiles (the probes' frame 0.26 ms, error 0.472), a budget of 8192 (the lighting's frame 0.23 ms). The probes' state on the frames between is last frame's (positions in the world: a pixel's
    fit to them holds as the camera moves); the counters of the budgets' and the cache's cycles count their own
    updates, not frames, and so do the sequences that move what they sample: the probes' placement (an R2 index
    stepped by frames, read every 4th, moved a probe 2% of its tile a time and swept it across in some 200 frames:
    a wall's light swung slowly), the coarser cascades' rested voxels (lit every 8th of the budget's cycles). Placed
    every few frames, a probe takes the centres of its tile's 2 x 2 quarters in turn: the pixels' longer history
    averages the four evenly (a still view's slow swing of 16 x 16 blocks over 240 frames 3.5 -> 3.1 of 255, a wall's
    10 -> 5; the full preset's 1.8: its probes trace every frame). Its noise is what is left: four times fewer probe
    traces a second. Tracing a quarter of the probes every frame instead, reusing the others where they still lie on
    their tile's surface, cost as much a frame as tracing them all (the traces are chains of dependent reads: the time
    is the longest wave's, 0.09 ms for 84 probes as for 336; the voxel march 3.7 us a step, its plane test 22%), and
    left the noise as it was.
    The probes are what a moving camera shows: every pixel's light steps with them, while the voxels' and the
    cache's light, bounces behind them, changes slowly. Sponza through dlss (836 x 623 to 1254 x 934), the camera
    moving 1 cm a frame sideways, the second difference of the lit frame over time (a steady change cancels), of
    255: its 16 x 16 blocks' means with `schedule` 4 / 5 / 6 0.032 / 0.031 / 0.029 (a ray traced frame's 0.028, the
    full preset's 0.025), its pixels 0.31 / 0.28 / 0.27 (0.28, 0.25). The preset keeps 4: with 6 half the frames
    are the probes', the longest (the mean 0.01 ms more), and the world's work comes every 6th frame.
    With the pixels' occlusion and normals (below) every frame costs 0.02 ms more. Sponza at 960 x 540 now, by the
    frame's turn (the cache, the lighting, the observation, the probes): 0.19 / 0.18 / 0.19 / 0.23 ms (0.17 / 0.15 /
    0.17 / 0.20 before), the median 0.19 (0.17); the full preset 0.67 (0.66). Through dlss at 836 x 623: 0.19 /
    0.18 / 0.21 / 0.24 ms, the median 0.20 (0.18), the full preset 0.72 (0.71). `occlusion=0` gives 0.02 ms back.
  - *A start* (`kStartFrames`): after cascades were built whole (the first frame, another scene, a camera that
    jumped further than a cascade is wide) every cascade observes every frame for 8 frames, each auxiliary view
    once, and everything is lit whole on each (a bounce a frame); the pixels keep the short history of a change of
    the lights for a while after. At the schedule's turns a cascade waited hundreds of frames for its first sight
    of each view (the coarsest for the view from the sun: frame 48 with `schedule=4`, 216 with 6), the light rising
    from dark all the while, and slower since rays that end in fog are dark (*Fog*): sponza's irradiance at frames
    30 / 60 / 150 of a still camera, of its value at frame 1000, the lighter preset 0.42 / 0.51 / 0.78 -> 0.80 /
    0.94 / 0.98 (`schedule=6`: 0.43 / 0.46 / 0.57 -> 0.82 / 0.96 / 0.98; before 2026-11-14: 0.55 / 0.62 / 0.84), the
    full one 0.65 / 0.79 / 0.90 -> 0.81 / 0.93 / 0.96. The start's frames cost 1.2 - 2.2 ms each (the full preset 1.8
    - 4.1). A move must be measured from a converged image, not from a start (`--camera-motion ...,FRAMES,START`
    stands still for START frames first): a camera moving 1 cm and 0.1 degrees a frame for 150 frames after 600
    still ones shows 1.02 - 1.03 of a still camera's irradiance at the same place with every `schedule` (the full
    preset 0.99), where the same move from the first frame showed 0.86 with 4 and 0.61 with 6: the start's
    convergence, not the move.
  - *Limits*: what no view has seen is dark (a camera that never looked behind a pillar); the views'
    resolution limits small or thin things; a face's direct light is that of the last view that showed it
    (a light that changes leaves faces out of view stale until seen again); specular highlights the views
    show go into the voxels' light; the auxiliary views are traced (a renderer without ray tracing would
    rasterize them, like the frame).
- **Tracing** (`VoxelTrace.hlsli`): from the finest cascade holding the origin (or a given coarser
  one) on to the next coarser one where it leaves a box (or runs out of 48 steps); empty bricks are
  leapt over, the others sphere traced. Under 0.35 voxels is a hit; under 0.65 the surface voxel's
  planes decide (a hit within 0.1 voxels of one): the filtered field closes a gap of a voxel, the planes
  keep a door ajar open. The light at a hit: the 2 x 2 x 2 voxels around it, each through its faces
  towards the ray, weighed by facing and coverage. Rays from a visible surface start half a voxel off it
  and their hit distances ramp up from 0 over the first voxel (`gHitRampVoxels`), so that the surface's
  own band is no hit (door -23.2% -> -20.9%; with the ramp as a branch of its own the probe trace took twice
  as long: it is a factor on the distances).
- **The voxels' light** (`VoxelLight.hlsl`, one dispatch for every cascade, a thread per face): at a
  point jittered over the face's surface, the sun (a direction in its disc) and one emissive triangle
  resampled from 8 drawn by power (Talbot et al. 2005, by their unshadowed luminance there: one draw
  mostly picked a light far away, and many_lights' voxels took on random colours), each with a shadow
  ray through the voxels that stops a voxel (of the cascade it reaches the light in) short of the
  emitter; plus one cosine-weighted radiosity ray, whose hit gives what that voxel reflected before:
  every further bounce, over frames. The faces a wave lights (those of a few neighbouring voxels: slots
  follow the voxelization's order) share their estimates: each takes the mean of those that show the same
  surface (axis, normal within 0.9, plane within half a voxel, within 1.75 voxels), several rays for one.
  A face averages its first 15 estimates, then blends new ones in at `lightingBlend` (0.2), its direct
  light at a quarter of that. A frame lights `lightingBudget` (8192) voxels of each cascade, cycling, those
  of a coarse cascade within the finer one 8 times less often; a change of the sun, the sky or the
  emitters (`relights` in the status) lights all of them and the cache's probes again at once. The noise
  of a coarse voxel, which the rays of many probes hit, moved the whole image's light: many_lights' GI
  drifted by 3% over a hundred frames; with the shared estimates by 1.2%. (The direct light's slower blend
  alone left it; slowing the whole blend to 0.05 removed it but the bounces then converge too slowly:
  door -29%.)
- **World-space probes** (the radiance cache, `Cache*.hlsl`): over every cascade a lattice of 16^3
  probes (one per 8^3 voxels), each an 8 x 8 octahedral map of the light arriving there with its rays'
  distance moments, and its irradiance as spherical harmonics up to band 2 (Ramamoorthi and Hanrahan
  2001); 128 probes per level and frame; visibility by Chebyshev's bound on the moments (Majercik et al.
  2019); a probe whose rays mostly hit backs is inside a mesh. It lights the pixels no screen probe
  covers. As the far field of rays (`cacheDistance` for the screen probes', `radiosityDistance` for the
  voxels') it measured worse than tracing on, so both are 0: the coarse cascades make long rays cheap
  (sponza's probe trace 1.76 ms traced to the end, 2.23 ms ending in the cache at 8 spacings) and the
  interpolated probes darken (many_lights converged, 1200 frames: -17% against -3%); the voxels'
  radiosity through it also converges as slowly as its probes update (door at 300 frames -46%, -25%
  traced to the end). Measured again as a far field that excludes the near field (the probes' rays start
  a cell's diagonal out, a ray traces 3.5 spacings itself and then looks the probes around its origin up
  towards where it leaves a sphere of 2.6 spacings around each, without visibility weights, probes behind
  the surface left out): still darker everywhere (sunset -12%, sponza -6%, many_lights -11%, door -27%):
  8 x 8 directions and 32 frames between a probe's updates are too coarse, and a probe near a surface sees
  its back beyond that start. With voxels from what the views saw (`source=1`) a probe ray that ends in fog
  tells nothing of the light that way: it keeps the texel's radiance, and the texel's weight becomes how much
  of what its rays found was known; `CacheRadiance` uses the probes that knew (half the weight at least), else
  the ray traces on (the screen probes' rays handed over at 2 spacings: the GI 0.73 of the reference before,
  0.86 after; to the end 0.88). There the voxels' radiosity rays end in it after 4 voxels
  (`observedRadiosityDistance`): traced on they mostly end in fog, and the GI's mean rose 0.877 -> 0.894 of the
  reference, its error 0.491 -> 0.482 (the triangles keep 0: door converged 0.80 -> 0.72 with 4). On Zorah's
  courtyard the fog had darkened the cache's light everywhere (the GI 0.66 of the reference, error 1.60): with
  it known 0.95 and 1.46, but its corners 1.6 - 2.5 times too bright, where the fog had stood in for the
  shadows of geometry no view saw.
- **Screen probes** (`Probe*.hlsl`): one per 32 x 32 pixel tile (`probeTile`), at a pixel jittered per frame
  (R2); its 6 x 6 rays (`kScreenProbeTexels`: 8 x 8 cost a fifth more, and gave the same error) cover the hemisphere of its surface's normal (the depth buffer's, not a normal map's: *The pixels' own occlusion and normals* below; cosine-weighted, hemi-octahedral, jittered), 32 of them
  a frame, a 32-wide wave's (`ProbeRays.hlsli`'s `ProbeSkip`: the 4 cells left are another 4 for each of the 3 x 3
  probes around, and take the light of those probes' rays that way in the ray filter; turned every frame they
  flickered, a direction's light there one frame and borrowed the next: 1.61 against 1.54 of 255 between a still
  camera's frames 20 apart; the probe's
  group ran a second wave for the 4, as long as the first, and with 32 pixel tiles twice the waves the GPU holds at
  once: the trace 0.15 -> 0.09 ms at 960 x 540, the full preset's error 0.452 -> 0.453): first
  along the depth buffer (16 steps over up to half the screen; a hit within 3% of a pixel's depth takes
  the previous frame's reflected light there, the lit pixel less its emission, divided by exposure and
  the transmittance in front, less the inscattering, where last frame's pixel showed that surface too,
  its view depth within 2%, and not by the image's edge), then through the voxels, then the sky. The
  rays are averaged with the 3 x 3 probes around per direction (`ProbeRayFilter.hlsl`,
  `rayFilterRadius`): a neighbour on the probe's plane lends its cell that points the ray's way, weighed
  by how far the point it found lies from the ray's direction as seen from the probe (0 at 10 degrees), its
  distance clamped to the ray's. Averaging the harmonics instead (`filterRadius`, now 0) turned light that
  one probe saw occluded and the next did not into light from every direction (16 x 16 blocks within 10%
  of the reference: cornell_box 58% -> 78%, sunset 89% -> 95%, textured 74% -> 79%). The rays' light
  becomes spherical harmonics, with the irradiance at the probe's own normal exact by quadrature (the
  harmonics are off by -7% to +13% for light from one direction), blended over frames (below); each
  pixel takes the 4 probes around it (by plane distance and normal; the distance from the plane the depth
  buffer shows there, from its neighbours' positions: from a normal map's a probe a tile away on the same
  wall missed it, and the pixels a moving camera saw lit by the search and the cache 0.7% -> 0.3%, sponza
  moving sideways its grain's 90th percentile 2.2% -> 1.8%, 2.7% -> 2.3% in its darkest quarter; against the
  path tracer alike, textured and sponza within 0.5%); where none fits, adaptive probes:
  per tile, at a pixel jittered in each of its 2 x 2 quarters, the 4 probes around are weighed as the
  gather weighs them, and where they fit less than 0.05 (and no probe the tile placed fits) a probe of
  its own is placed and traced like the tiles' (`ProbeAdapt.hlsl`, `adaptiveProbes`; up to half as many
  again, in rows after the tiles', without history or neighbours), which the pixels of that tile and the
  8 around take by fit and distance; then a 4 x 4 search, the cache last (`view=8` shows the pixels the
  search and the cache light: sponza 6.2% and 3.3% without the adaptive probes, 1.2% and 1.1% with them;
  its 16 x 16 blocks' 95th percentile error +47% -> +39%; 0.06 - 0.46 ms). Its rough specular light: two directions drawn from its GGX lobe (visible normals) per
  probe, each the probe's filtered rays that way (bilinear over the cells), the harmonics' lobe where the
  lobe leaves the probe's hemisphere (sponza's specular light, blocks within 10%: 34% -> 51%; the
  harmonics' lobe was off for rough lobes as well, cornell_box +14.5% against -5.9%). Surfaces smoother
  than roughness 0.4 trace their own reflections (`reflections`, `Reflection*.hlsl`): a ray per 2 x 2
  pixels (the pixel in turn), drawn from the lobe and traced as the probes', resolved at full resolution
  from the 3 x 3 rays around, each weighed by this pixel's lobe density towards its hit over the density
  it was drawn with (Stachowiak 2015) and by its pixel's fit (mirror-like pixels without the density
  ratio), blended in from roughness 0.4 down to 0.3 (the specular light of pixels below 0.4, 4 x 4 blocks
  within 25%: cornell_box 65% -> 75%, textured 47% -> 60%; sponza, door, many_lights alike; 0.1 - 1.1 ms).
  With `ssr` among the features (§8.24) none of this specular light is made: ssr takes the specular lobe over
  (`slots::kExternalSpecular`) and this feature hands it its irradiance.
  History: at least 1% a frame where the pixel stays (`staticBlend`, up to 128 frames), 3% from a pixel of
  motion on (`temporalBlend`), 8% everywhere for 48 frames after the lights change, traced reflections 25%; reprojected where
  depth and normal agree (the surface's normal, the depth buffer's: above; the depth's tolerance widened on
  surfaces seen at a grazing angle), a frame where no probe fitted at a quarter of that; where none of the four
  texels there shows the pixel's surface, the nearest texel of the 3 x 3 around that does lends its history (64
  frames of it at most). A texel stands for 2 x 2 or 4 x 4 pixels, and at an edge the frame's jitter moves its
  sample from one surface to the other and back: its history was the other surface's every time and it started
  over each frame, as it did on a normal map whenever the sample landed on another brick: blocks of pixels
  flickering along every arch, relief and leaf, which is what read as noise through dlss. A texel of a pixel that
  stands still keeps the surface it stood for, and its light, while its sample shows another, this frame's
  sample left out, until the sample is back on it (the jitter's 32 phases repeat; after `kHeldFrames`, 32, in a
  row it takes the new surface): lent a neighbour's history of the other face each time, its light went between
  the two faces' every few frames, a dot around the sample on every edge. Only while the surface it stood for
  still shows within a pixel of its sample (`HeldSurfaceStays`: one of the 3 x 3 pixels around lies in its plane,
  near its point): with the pixel's own motion below half a pixel as the only test, a camera that moved shifted a
  near column over what lay behind it, whose pixels barely moved, and their texels kept the column's light, blocks
  of it trailing every column passed; held under a still camera only, the edges' dots came back as the camera
  moved. Sponza's upper gallery moving sideways 1.2 cm a frame, motion compensated: flickering pixels 3.3% -> 2.1%
  (ray traced 5.1%), 16 x 16 blocks that changed by more than a level over 8 frames 43 -> 0 (ray traced 0), single
  frames' jumps of more than 32 levels 162 -> 139 a frame (ray traced 68). (Changing the pixel the texel stands
  for, to one of its block that still shows the surface, or to the block's nearest and farthest on a
  checkerboard, did not help: an edge's two faces differ by their normals, not their depths, and the thin
  things got texels of their own that no probe fits.) Normals match within a cosine of 0.8 (0.9 before: a move's
  error against a still camera there 0.214 -> 0.198, a still camera's flicker alike). At a quarter of the size
  (`quarterRes`) the texels' samples lie 4 pixels apart, and on curved and bumpy surfaces (fluted columns,
  mouldings, leaves) their normals parted by more than 0.9 allowed: under a moving camera 3.7% of the pixels lent or
  restarted their history every frame (at half the size 2.4%), patches of light that jumped as the camera moved.
  There a texel matches normals within a cosine of 0.6 and takes their light at its own normal by the gradient
  (`HistoryAtNormal`). Sponza moving sideways 1.2 cm a frame (the editor's 1.5 m/s), the displayed frames motion
  compensated through the depth of the same camera path: 16 x 16 blocks whose light changed by more than a level
  over 8 frames 76 -> 20 (at half the size 13, the full preset 9, ray traced 10), the largest such change 3.5 -> 1.5
  levels (half the size 1.2, ray traced 1.2); a move's error against a still camera there 0.216 -> 0.175. The
  lighter preset keeps the light at half the size since. At half the size, a cosine of 0.6 and the light taken at
  the texel's normal each made a still camera's flicker worse (7410 -> 8017, -> 8036 flickering pixels). Sponza, a
  still camera's lit frame through dlss, the
  lighter preset, of 255: the deviation of its 16 x 16 blocks' means between frames 20 apart 0.28 -> 0.12, a
  ray traced frame's 0.14; their change from one frame to the next 0.052 -> 0.019, ray traced 0.016; the full
  preset 0.25 -> 0.20 and 0.025 -> 0.020; without the pixels' normals the first stayed at 0.27. Its flickering
  spots (`aircli flicker`, §7: 8-connected pixels that change by more than 1.5 of 255 from frame to frame or
  over frames 8 apart, or 3 slowly) 868 -> 230, their pixels 49524 -> 3301, the flickering pixels 55605 -> 6473
  (0.61% of the frame; a ray traced frame's 121, 1223 and 4109, 0.39%; the full preset's 232, 3654 and 7151).
  Step by step, counted from frame to frame and slowly alone (258 spots, 8698 pixels; ray traced 67, 3044):
  ssr's few and bright rays (§8.24) -> 125 spots, the kept surfaces -> 34, the occlusion kept over frames and
  ssr's step -> 30, the occlusion's texels keeping their surfaces -> 20; with frames 8 apart too, the quarter
  size's looser match 325 -> 266 spots, 9384 -> 7601 flickering pixels, the light at half the size and the match's
  0.8 -> 230, 6473. What is left repeats with the
  jitter's 32 phases (two thirds of the deviation over time of the pixels that vary; a ray traced frame's
  drifts instead, an eighth): edge pixels whose sample goes from one surface to the other take each one's
  light, right as that is, and dlss averages it less than it does a noisy frame's; a quarter of it is the
  occlusion's (`occlusion=0`: 7107 flickering pixels), the brocade's edge ssr's rays. Half of those pixels are
  10 levels or more brighter than the ray traced frame's: thin gaps behind the banners and curtains, whose
  irradiance is 10 times the path tracer's there (0.2 for 0.02; 28 times without the occlusion), with voxels
  from the views or from the triangles alike, smaller probe tiles, the light at the full size, without screen
  traces or the rays' filter (nor did screen trace hits on a surface's back take its light: none had): an
  estimate that is wrong there, and unsteady with it, the next thing to mend. Stored rounded
  stochastically to half floats (rounded to the
  nearest, a blend's step below half a unit stopped the history short of its mean: the white furnace
  0.4% darker at 3%, 0.3% at 8%). The probes sit at another pixel of their tiles every frame, so what a
  pixel interpolates between them changes with them: the probes' own history (`probeBlend`) does not
  reach that noise, a longer one of the pixels does, most of all in dark recesses lit through a small
  opening, whose light changes much from one place of a probe to the next (nor do the rays' filter radius
  or lighting every voxel every frame: only 4 times the probes compared). Sponza's `view=2` through taa, a
  static camera's last 60 of 400 frames, 8% / 3% / 1%: 16 x 16 blocks 1.48% / 0.58% / 0.26%, pixels' median
  1.49% / 0.92% / 0.43%; its darkest tenth of pixels under the arcades, 90th percentile 6% / 4.8% / 2.5%; a
  camera moving through it alike (20.7% / 20.7% / 19.1% from a static camera's there). A moving camera's
  histories stay short whatever the blend (what comes into view; sponza moving sideways, the moving blend
  8% -> 3% took the error between blocks only 3.0% -> 2.7%): where the blend is 2% or more, this frame's
  irradiance is first averaged over the pixel's surface around it (12 pixels on a disk of 24 pixels, above
  a blend of 8% times the square root of blend / 8%, at most 32, turned every frame, weighed by plane and
  normal), against a still camera's there at 8%: blocks 3.5% -> 2.3%, grain within them 0.93% -> 0.50%, the
  mean alike; a disk of 8 pixels gave 3.0%, of 32 traded the blocks for grain; 0.3 ms at 1280 x 720. What a
  moving camera shows as noise is the change of a surface from one frame to the next, measured motion
  compensated (the camera moving sideways, last frame's pixels moved by their parallax): with the disk the
  moving blend came down 8% -> 3%, that change 0.27% -> 0.11% (still camera 0.02%), its 90th percentile
  1.9% -> 1.0%, in the darkest quarter 1.5% -> 0.7%; against the path tracer there blocks 2.0% -> 1.8%, in
  the darkest quarter 3.3% -> 3.4% (90th percentile 12% -> 13%); moving sideways, forward and turning at
  once the frame lags a still camera's 7.2% -> 8.7% darker (at 8%, 3% of it the pixels' history's, 2.5% the
  probes'; not the disk's). Compare a moving camera
  with a still one at the same place: a different view's numbers are no baseline. Composited into
  `sceneColor` times exposure and the air's and volumes' transmittance.
- **Screen probes over frames** (`ProbeTemporal.hlsl`): a probe's harmonics are blended with those of last
  frame's probe where its surface was (its position projected with last frame's camera: that tile's probe
  when it lay on the probe's plane and faced its way, else the closest such probe of the 3 x 3 tiles
  there), 1 / n over the first frames, then at least `probeBlend` (0.3); the probes and their harmonics
  are ping-pong buffers. Since the pixels keep a long history where the camera stays, a still camera's noise
  is the same without the probes' (sponza `view=2`: 16 x 16 blocks 0.24% / 0.26%), while under a moving camera
  a long probe history darkened the frame (sponza moving 3.6 cm and 0.2 degrees a frame, voxels lit every
  frame, against a still camera's converged frame there: -11.7% at 0.1, -6.0% at 0.3, -3.3% without; its
  16 x 16 blocks 12.1% / 10.0% / 9.7% off; its grain, the pixels' error after the blocks', 0.97% / 1.07% /
  1.33%). Why the history darkens (not the normal it is moved to, nor screen traces, nor the voxels' speed of
  convergence: each measured) is open. What did not work: blending the 3 x 3 probes around by distance
  in metres rejected every history on surfaces seen at a grazing angle (a tile on the screen spans many
  tiles' width of a floor; the distance is now on the screen); blending several of last frame's probes,
  whose positions jitter over their tiles, mixed neighbouring tiles' light in a little differently every
  frame (6% noise of its own where the light changes across tiles) and, recursively, blurred it (cornell_box
  -2.5%): one probe per tile keeps the histories apart; and importance sampling the rays by the probe's
  light of last frame (half the rays by its 8 x 8 cells' luminance) changed nothing measurable (door
  +4%, sponza +2%, many_lights -6% noise), so it is not used. Nor a history of the rays per direction
  instead of the harmonics' (last frame's probe's cell pointing the same way): looked up bilinearly frame
  after frame it diffused the light over the hemi-octahedral square, whose cells differ in solid angle
  (sunset's bright horizon crept to the zenith, +18% over 60 frames), and a cell's mean light, however
  looked up, loses how light and direction correlate within the cell (sunset +5%).
- **The pixels' own occlusion and normals** (`GiOcclusion.hlsl`, `GiOcclusion.hlsli`, `GiComposite.hlsl`;
  `occlusion`, `normalDetail`, both on): the probes are a tile (32 pixels) apart, and the light the pixels take
  from them is smooth and, at half or a quarter of the size, kept for one normal per texel. Against the path
  tracer's irradiance (`pathtracer.debugView=16`, in linear values) sponza's had a sixth of the local contrast in
  the view the frame was judged flat in (the slope of its high-pass, log luminance less its blur of 16 pixels, on
  the reference's: 0.16; 0.41 over four views): no folds in the curtains, no relief, no bricks, no contact.
  - *Occlusion*: per 2 x 2 pixels one slice a frame of the hemisphere of their top left pixel, over the depth
    buffer within `occlusionRadius` pixels (a probe tile by default: what the probes do not resolve; in metres it
    grows with the distance as the probes' spacing does). A horizon search along the slice (Jimenez et al. 2016)
    whose samples are slabs `occlusionThickness` deep (2, of the reach in metres), the sectors of the slice they
    hide kept as 32 bits (Therrien et al. 2023: what is thin hides its own sectors only), sectors of equal
    weight in the slice's integral (the cosine around the normal times the sine of the angle from the view
    vector); around the normal of the surface the depth buffer shows (a normal map's would count the surface's
    own plane as an occluder). The slices' directions come from a 4 x 4 pattern that moves on every frame (7 of
    its 16 steps, and a turn within a sixteenth: fixed to the texels, each pixel kept its own four directions and
    the pattern showed along cornell_box's corners), and a texel's visibility is its slices' over frames: an
    eighth of this frame's blended into what the texel kept (the texel the pixel was in last frame, by its motion
    alone, where it held this surface, else the four around the pixel's place: `ProbeGi.Occlusion[2]`). A pixel
    takes the four texels around it that lie at its depth (kept beside the visibility; where none does, the
    four's that hold any surface: taken as open there, a pixel in a crevice flashed with all of the crevice's
    light on the jitter's phases that had moved its texels' samples to the surface beside it). One slice a frame
    alone, left to dlss or taa, is a visibility of 0 or 1 by the frame: they average the diffuse light, but not
    the specular light that takes the pixels' irradiance (ssr's fallback) on metal, gold thread in sponza's
    banners (a still camera through dlss, the pixels that flicker from frame to frame or slowly: 1400 of a
    banner's, 49 so; the image's 2683 -> 1596; 0.003 ms). Under a camera that stands still a texel keeps the
    surface it held, and its visibility, while its sample shows another (for 32 frames in a row at most, counted
    in the texture's third channel; as the texels of the light do, *History*): the pixels of an arch's edge that
    deviate by more than 3 of 255 over 96 frames 1038 -> 429 (ray traced 832). A texel with no history of its
    surface takes this frame's slices of the 3 x 3 texels around it on it (each another direction; shared within
    the 8 x 8 group). The composite and the probes read the texels averaged over the 5 x 5 around each on its
    surface (`GiOcclusionFilter.hlsl`, 0.005 ms; the texels' own values stay the history): what is left of the
    directions' differences in a texel's visibility differs from texel to texel, and under a moving camera, whose
    texels' histories are short, the light of leaves jumped from one frame to the next. Sponza's potted plant moving
    sideways 1.2 cm a frame, motion compensated, 16 x 16 blocks that changed by more than a level over 8 frames:
    the irradiance view 143 -> 94 (without the occlusion 34), the lit frame through dlss 55 -> 38 (ray traced 50);
    the irradiance's local contrast over four views 0.533 -> 0.521. (Starting a texel without history from
    nothing hidden instead faded the occlusion in over some 16 frames wherever something came into view: a moving
    camera's blocks 12 -> 26; its history taken bilinearly from the four texels around while it moves: 143 -> 170.)
    A probe's harmonics are divided by
    what the surroundings
    of its own pixel leave it (`ProbeSh.hlsl` takes the pixels' estimate there) and every pixel's light is
    multiplied by its own: at a probe nothing changes (its rays met the same occluders: no light is taken twice), between the
    probes the light follows the occlusion, and the probes' light, without the folds each happened to sit in, is
    smoother. The occluders' own light comes back by the albedo (all the surface reflects, both lobes):
    visibility / (1 - albedo (1 - visibility)), the series of their bounces were they lit as the surface is; a
    white surface among white ones keeps everything, as the white furnace demands (the polynomial fitted by
    Jimenez et al. keeps 0.9 at half the visibility there; from albedo 0.3 to 0.7 the two agree within 2%).
    Thinner slabs (0.5) kept less of the reference's contrast (the upper gallery's slope 0.21 against 0.49, the
    left curtains' 0.51 against 0.78: a curtain is a continuous surface and nothing passes behind its folds); a
    reach of 16 pixels gave a slope of 0.42 over two views, 32 gave 0.46, 64 gave 0.47.
  - *Normals*: the probes' normals are the surface's (the depth buffer's, `ProbeFit.hlsli`'s `SurfaceNormal`;
    the shading normal where the two lean more than 60 degrees apart, a thing a pixel wide), not a normal map's:
    the probes of a wall share one hemisphere, fit each other and every pixel of it alike, whatever its bricks'
    normals. The gather sums the probes' harmonics by their weights and evaluates them once (each probe's hold
    for any normal: the irradiance at its own, exact by its rays' quadrature, is folded into their constant
    term), for the surface's normal, with the gradient of their luminance over the normal; the history keeps
    both, and the composite moves each texel's light to the pixel's own normal by the gradient (first order,
    within 0.25 to 3 times the texel's). The texels' surfaces are told apart by the plane of the surface's
    normal, which the frame's jitter does not move as it does a normal map's: with the pixel's own normal a
    texel's history was dropped whenever the jitter landed on another brick (below, *History*).
  - *Measured* (sponza, the voxels from the views, four views, the irradiance against the reference in linear
    values over 8 x 8 pixel blocks; the lighter preset / the full one; before: the fog's hits as before too):
    the mean 1.15 / 1.14 -> 1.06 / 1.06 of the reference, the relative error 0.40 / 0.40 -> 0.33 / 0.33, the
    blocks within 25% 56% / 55% -> 65% / 65%, the slope of the local contrast 0.41 / 0.43 -> 0.54 / 0.51 (the
    view above 0.16 -> 0.30); the lit frame through taa against the accumulated one: the error 0.21 / 0.21 ->
    0.17 / 0.17, the slope 0.69 / 0.72 -> 0.80 / 0.79. Of that, without the occlusion: the error 0.38 against 0.34 and the slope 0.39
    against 0.46 (two views); without the pixels' normals the slope 0.43. With the voxels from the triangles
    (640 x 360): sponza's error 0.215 -> 0.201 and its blocks within 10% 50% -> 54%; cornell_box 0.282 -> 0.296
    and 68% -> 64%, sunset 0.423 -> 0.436, the white furnace's lit frame 0.025 -> 0.031 (its blocks within 10%:
    all -> 99%): the occlusion takes the far light to be the same from every side, and darkens a corner whose
    light comes from the room (a bent normal's direction against the light's would tell; not done). Cost
    (RTX 5070, 836 x 623): the occlusion 0.018 ms, the composite 0.036 -> 0.051 ms, the gather 0.028 -> 0.020 ms
    (one evaluation of the harmonics for four). The occlusion's pass comes after the probes' trace, and the probes
    take its estimate at their pixels when their harmonics are made: just ahead of the trace (for the placement to
    read it) it left the trace at 0.146 ms instead of 0.101 on most frames, whatever it read (the trace's time is
    its longest chain's while all its threads are in flight at once, and they no longer were). These passes wait for their longest chain of reads more than for
    their work, so each reads what it can before the first read is back: the occlusion its slice's depths and the
    four neighbours' (the surface's normal in view space, `ViewSurfaceNormal`, without their world positions:
    0.025 -> 0.018 ms), the composite the texels' surfaces, light and gradients before the pixel's depth (0.055 ->
    0.049 ms), and a texel's plane is told from the pixel's view ray without rebuilding its position (0.064 ->
    0.055 ms). The gather's harmonics stay read where a probe fits (read for all four at once: 5% slower, 128
    bytes each). A slice per pixel filtered over 4 x 4 pixels cost 0.065 ms and 0.03 ms more in the composite;
    slices of the probes' own (4 or 8 at their pixel) 0.02 ms in their placement.
- **Tried and dropped** (measured): voxel hits the camera sees taking last frame's image instead of the
  voxels' light (cornell_box -6%, many_lights +11%: the image holds glossy surfaces' light towards the
  camera); the probe trace split into a depth-buffer pass and a voxel pass over a list of the unfinished
  rays (indirect dispatch, `rhi::CommandList::DispatchIndirect`): twice as slow, a wave of the list holding
  the rays of two or three probes from different origins where a wave of the probe's group holds 32
  neighbouring rays of one; every pass on the compute queue: no overlap, as the graph's first compute
  batch waits for the graphics work recorded before it (the path tracer's trace). Not tried: rays drawn
  over the whole sphere by the BRDFs of the tile's pixels (the probes trace their own normal's hemisphere,
  pixels whose normal no probe shares take adaptive probes, and drawing the rays by the probes' light
  measured nothing, above); classifying 8 x 8 tiles for indirect dispatches (the per-pixel passes leave sky
  and rough pixels early: sunset's gather, half of it sky, 0.2 ms).
- **Noise** (a static camera's last 24 of 400 frames, each pixel's trend removed, as the standard deviation
  of the irradiance view `view=2` over its mean; and of the displayed frame of
  `pathtracer,probe_gi,nrd,taa,tonemap`, 1280 x 720, against `pathtracer,nrd,taa,tonemap`): door's
  irradiance 2.34% before the probes' history, 1.72% with it, its 16 x 16 blocks' flicker 1.52% -> 1.05%;
  its displayed frame 0.0007 -> 0.0003, as the ray-traced GI's 0.0003. Sponza (0.0017, ray-traced
  0.0014) and many_lights (0.0014, 0.0012) did not change: their remaining noise is the direct light's.
  Without the pixels' history a probe's own noise is 13.6%, 4.3% with the probes'. The voxels' light is
  noisier (door's `view=5`: 12.7% per pixel) but not what the probes show: lighting every voxel every frame
  at a quarter of the blend with 4 radiosity rays halved it and left the probes' as they were. The white
  furnace's 0.42% shows the rest: light that comes from a small part of the hemisphere. The pass costs
  0.01 ms (sponza, 1920 x 1080). Moving 3 cm a frame through sponza, the last frame's 16 x 16 blocks are
  off by 11.2% on average from a static camera's there (9.4% without the probes' history): the new voxels
  still converging, in larger blotches.
- Light kept in half floats is stored as nits / 256: next to a small lamp it reaches millions, which a
  half float truncates on store.
- **Views** (`probe_gi.view`): 1 the GI alone (against `pathtracer.debugView=15`), 2 irradiance, 3
  specular light, 4 the voxels' albedo, 5 their light, 6 steps, 7 cascades, 8 probes, 9 the cache's
  irradiance, 10 what the pixels' surroundings leave of their light (the occlusion with the bounces' return, per
  colour). TAA's history starts over when the view changes and then filters views 1 - 3 as it does the
  frame: reset every frame, their edges flickered with the camera's jitter (sponza's `view=2` through taa:
  16 x 16 blocks 1.5% -> 0.6%, the largest frame-to-frame step of a block 11% -> 0.6%). `multiBounce=0` leaves the voxels their direct light (one bounce, against the path
  tracer's `maxBounces=2`).

Validation (`ProbeGiTests.cpp` on the Null backend; on the GPU the GI view against the reference, 4096
spp, 640 x 360, the mean of the last 100 of 400 frames of a static camera; before the changes of
2026-10-29 in parentheses, one frame after 300):

| Scene | Mean | Median 16 x 16 block | Blocks within 10% |
|---|---|---|---|
| cornell_box | -1.2% (-1.3%) | +0.8% | 78% (57%) |
| door | -22.3% (-24.0%) | -23.6% | 3% (3%) |
| sponza | -3.2% (-2.7%) | -4.1% | 50% (46%) |
| textured | +5.9% (+5.3%) | +5.3% | 81% (73%) |
| sunset | +0.3% (+0.2%) | +2.9% | 96% (84%) |
| many_lights | +1.7% (-10.7%) | +0.0% | 75% (44%) |
| picapica | +0.0% (+6.2%) | -2.7% | 66% (60%) |
| terrain | +4.9% (-2.8%) | +4.3% | 83% (83%) |

By lobe (`probe_gi.view=2` / `3` against `pathtracer.debugView=16` / `17`, 1024 spp, 640 x 360; mean,
median 16 x 16 block, blocks within 10%; before in parentheses):

| Scene | Diffuse irradiance | Specular light |
|---|---|---|
| cornell_box | +2.2%, +2.3%, 73% (60%) | -5.8%, -8.0%, 40% (+14.5%, 33%) |
| door | -21.5%, -22.0%, 4% (2%) | -21.9%, -16.4%, 12% (-21.8%, 26%) |
| sponza | -2.3%, -4.8%, 52% (53%) | +1.5%, +1.7%, 51% (+7.0%, 31%) |

White furnace (`pathtracer.furnace=1`, the lit frame against the path tracer's): cornell_box -0.9%
(every 16 x 16 block within -2.0%). A camera moving through sponza voxelizes the same voxels scrolling
as rebuilding whole, its image within 1.4%. Over frames (sponza's GI view, no TAA): after 120 frames
moving 3 cm a frame the GI is 2.5% darker than a static camera's at the end (median block -4.8%, no
trails: the new voxels still converge); a static camera's consecutive frames differ by 3.8% per 16 x 16
block.

Cost at 1920 x 1080 (`--profile`, real time, 1 spp; RTX 5070): the ray-traced GI is the difference
between `pathtracer,nrd,taa,tonemap` and the same with `maxBounces=1, restirGi=0`; probe_gi's is its
passes in `pathtracer,probe_gi,taa,tonemap`:

| Scene | Ray-traced GI | probe_gi | Frame with nrd: ray-traced GI / probe_gi |
|---|---|---|---|
| cornell_box | 5.7 ms | 1.4 ms | 10.8 / 6.5 ms |
| door | 10.0 | 2.5 | 16.5 / 9.2 |
| sponza | 15.9 | 3.7 | 21.9 / 9.1 |
| textured | 7.6 | 2.9 | 12.7 / 7.3 |
| many_lights | 9.0 | 4.3 | 17.6 / 12.4 |
| sunset | 4.5 | 4.3 | 7.8 / 6.9 |
| picapica | 11.6 | 3.4 | 21.5 / 12.5 |
| terrain | 6.5 | 1.5 | 10.3 / 4.8 |

(probe_gi's column as of 2026-10-29: the traced reflections are 0.1 - 1.1 ms of it, which `reflections=0`
saves, the adaptive probes up to 0.5 ms, `adaptiveProbes=0`; the other columns from before.) Most of it is
the screen probes' trace (0.2 - 1.3 ms) and the gather (0.2 - 0.8 ms, its specular samples); sunset's
rays graze a ground that runs through every cascade (with 96 steps per cascade, 4.0 ms instead of 2.7,
the images alike).

Not modelled, or poorly:

- Mirror-like reflections: traced at half resolution through the voxels, as sharp as the voxels (a 5 cm
  voxel near the camera, coarser further) where the depth buffer cannot see; refraction not at all
  (many_lights' glass).
- Light through narrow openings: door's near room gets all its light through the gap beside the open
  door, and the voxels pass too little of it: the gap-lit wall's direct light is 40% short, also with
  the gap in the finest cascade and with the field's hit threshold lowered to 0.1 voxels (not yet
  understood; the lit room's own direct light is right, its median block +2.7%).
- Caustic paths (light by way of a glossy surface): the voxels are Lambertian.
- Far detail (coarse cascades) and thin diagonal panels, whose two sides share axis faces.
- Moving geometry: a change of the scene's instances voxelizes every cascade again (there is no edit
  that moves an instance yet: `renderer::Scene` changes geometry only by a new `SceneDesc`).
- Light that comes from one side past a near occluder: the pixels' occlusion weighs every direction alike, and
  the probes' hemispheres are their own surface's: a fold turned from the light takes the light of the fold that
  faces it, mirrored. Sponza's irradiance keeps half the path tracer's local contrast (a slope of 0.55), its
  curtains' folds a third. Next: the slices' free sectors as a bent direction against the gradient the texels
  already keep, and probes whose rays cover the sphere.
- With the voxels from the views (`source=1`): recesses the views see little of stay too bright (sponza: 5% of
  the 8 x 8 blocks at more than 2.3 times the reference, before the fog's hits 2.9 times): a surface the view
  from the sun found is lit, and what would shade it was not seen.

### 8.22 Clustered geometry: scenes larger than video memory

A BLAS per mesh at full detail cannot hold a scene like `zorah` (1.63 billion unique triangles, 18.9
billion instanced, 16,917 instances): its clusters alone take 61 GB. Clustered meshes are built at
many levels of detail offline, stream in by what the frames need, and are ray traced through DXR's
clustered geometry: an acceleration structure per cluster of at most 128 triangles (a CLAS), built
once when the cluster arrives, and per instance a cluster BLAS built every frame from the CLAS of the
clusters its level of detail picks. Files: `renderer/ClusterGeometry.h` (builder, cache),
`ClusterImport.cpp` (glTF), `src/renderer/src/ClusterScene.*` and `shaders/Cluster*.hlsl` (the frame's
passes), `shader/ClusterShared.h`.

- **Device**: D3D12 with the preview Agility SDK (`AIR_D3D12_PREVIEW`, 1.722.0-preview), whose
  experimental `D3D12RaytracingPreview` feature the device enables beside the shader models
  (`DeviceDesc::clusteredGeometry`, on unless `--no-clustered-geometry`); `DeviceCaps::clusteredGeometry`
  is `ClustersAndPTLASSupported` (an RTX 5070 with driver 621.01 has it). The RHI's
  `ExecuteClusterOperations` runs the operations (`ClusterOpType`: build CLAS, measure their sizes,
  BLAS from CLAS; implicit or explicit destinations) and `BuildTlasFromBuffer` builds a TLAS from
  descriptors the GPU wrote; the Null backend validates both. Without the capability a clustered scene
  does not load (`aircli` exits with 2); Vulkan has no implementation.
- **Ray queries** opt in: shaders below Shader Model 6.9 by a pipeline flag
  (`RAYQUERY_ALLOW_CLUSTERED_GEOMETRY_ON_PRE_SM69_SHADERS` on every compute pipeline and ray tracing
  state object of a device with the capability), 6.9 and above by `RayQuery<flags, 2>` (`AIR_RAYQUERY`;
  the DXIL builds define `AIR_CLUSTERED_GEOMETRY`). A cluster's CLAS carries its resident slot as its
  geometry index, so a hit's `primitive` is `slot << 8 | triangle` (`ClusterHitPrimitive`), and
  `LoadTriangle` (SceneAccess.hlsli) reads a clustered instance's triangle (`InstanceData::flags &
  kInstanceClustered`) from the slot table and the geometry pool. The flag costs nothing measurable
  on regular scenes (sponza within noise).
- **Build** (`BuildClusteredMesh`, the cluster LOD builder of meshoptimizer 1.3, `demo/clusterlod.h`,
  in its ray tracing configuration; `cmake/AirThirdParty.cmake` downloads it, MIT, into
  `air_meshoptimizer`): each part (a glTF primitive) is split into clusters, which are grouped and each group
  simplified to half and split again, level by level, into a DAG; groups are the unit of streaming.
  A group's clusters are drawn where its simplified version is too coarse while the cluster is fine
  enough (the group it was simplified from is not too coarse, or not resident); errors grow with
  coarseness, so every cut is a closed surface (`Cluster_EveryLevelOfDetailOfAClosedMeshIsClosed`). A
  cluster's 16-byte vertices (position, octahedral normal) and its triangles' 8-bit indices lie in its
  group's block; a tree per part and level (8 wide) bounds the groups' errors for the traversal.
- **Errors are measured** (`MeasureSimplificationErrors`, `kClusterBuilderVersion` 2): the builder's
  error of a simplified group is an estimate, and on Zorah it came out far below what simplification
  moved (a lantern floated off its chain, floors broke into shards, a portal melted). Each group's error
  is raised to the two-sided deviation between its clusters and their simplified version: the original
  vertices simplification removed against the simplified triangles (a removed disconnected piece
  counts at most its own size), the simplified triangles' centroids and longest edges' midpoints
  against the original ones, through a BVH over the triangles; then errors are made monotonic up the
  DAG again. It raised 99.3-99.5% of the groups of Zorah's largest meshes.
  `Cluster_ErrorsBoundWhatTheLevelsOfDetailMove` checks the bound against a brute-force distance.
- **Every level's own normals** (`LevelNormals`, `kClusterBuilderVersion` 3 and 4): a coarse level's vertices
  are a subset of the source's, and a vertex's source normal describes the fine surface around it (a
  bump's flank, the far side of a thin plate whose two sides simplification merged), so interpolated
  over a coarse triangle it leaned far from it. On the courtyard's dome roof
  (`SM_CeilingDome_Small_A1_Roof`, 1.68 million triangles) the levels a pixel's error picks from a few
  metres (4 and 5) leaned 27 and 46 degrees from their faces on average, 10% and 26% of their area past
  60 degrees and up to a fifth past 90 (behind the face): the dark and bright wedges on its plates. Now
  each level's corners take normals from that level's own triangles (its clusters' and the coarsest
  clusters of earlier levels its border meets, matched by position across clusters and groups): at each
  corner the faces there within 45 degrees of its own, weighted by their angle. Corners at one position
  whose normals lie within 10 degrees share their mean. Where they differ (a crease) the cluster's vertex
  takes the normal most of its corners there share, and the others take their triangle's face normal: a
  byte per triangle after its indices flags them (`LoadTriangle`, SceneAccess.hlsli). Builder 3 split such
  vertices instead, one per side: the coarse levels went from 0.9 to up to 2 vertices per triangle
  (geometry and CLAS 21% larger for all of Zorah, 35 bytes per triangle of the cut against 20 at the
  coarse levels a full pool picks), and a close-up at 2576 x 1683 needed 2.7 times the set error rather
  than 1.9. The builder emits the levels in order, so each is finished (normals, then its groups'
  blocks) as the next begins and only its corners are held. Most positions are smooth (every face there
  within half the crease of their mean: one normal, no pairs compared), so on the largest mesh (32 million
  triangles) the normals and blocks take 22 of its 102 s. The dome's levels 4 and 5 now lean 5.9 and 3.4
  degrees, none of it past 60, with as many vertices as before. A source's own normals still shade its
  original triangles. (A shader reading the flags of a cache without them, as the editor's hot reload once
  did, shades random corners flat: raise `kClusterBuilderVersion` with any change of the blocks.) `aircli clusters
  FILE --only M --levels M` reports a mesh's levels (triangles, vertices, errors, how far the normals
  lean); `Cluster_EveryLevelIsShadedByItsOwnFaces` checks ripples the coarse levels flatten, a cube's
  creased edges and a thin plate whose sides merge (where the source's normals turn up to 180 degrees).
- **Cache**: a model's clusters are written next to it (`<file>.clusters`, or
  `ClusterImportOptions::cache`): the groups' blocks, then the metadata; a fingerprint of the source
  files' sizes and times and `kClusterBuilderVersion` makes a stale cache rebuild. The build runs on
  every worker, largest meshes first with at most `buildTriangleBudget` source triangles in flight
  (100 million: memory stays bounded at about 230 bytes of commit per triangle in flight, the geometry's
  room reserved up front; `aircli clusters` reports the peak, `processMemory`), and writes meshes as they
  finish. A mesh whose allocations fail while others are in flight (the machine's commit limit reached) is
  built again alone at the end; any other failure fails the build. A cache in which a mesh with triangles
  has no clusters is rebuilt: a task's exception used to leave its mesh empty in a cache that loaded as
  complete (14 meshes ran out of memory beside the editor and other programs). Zorah (builder 4): 565 s
  on 24 threads with 80 million in flight and nothing else running (peak commit 19.4 GB; builder 3 took
  1446 s beside other work), 60.0 GB of blocks in a 60.7 GB file (57.5 with the source's normals, 69.5
  with builder 3's split vertices), 29.0 million clusters in 1.80 million groups, DAG depth up to 18, the
  coarsest level 259k triangles; the cache is mapped, not read: it opens in 0.4 s.
- **Import** (`ImportClusteredModel`): glTF with `EXT_meshopt_compression` (decoded by meshoptimizer),
  buffers mapped (Zorah's is 10 GB); normals the file lacks come from the faces (every level's own, above); materials by name
  (`materialFor`) or from glTF's factors; a clustered instance per node (`skipNode` leaves some out).
- **Streaming** (each frame, before the features: `GpuScene::framePasses`): the traversal marks the
  groups it would have refined into; read back a few frames later, they are read from the mapped
  cache on Normal-priority tasks (as Background work, at its lower OS priority, other processes keeping
  every core busy starved them: 600 frames streamed in no more than the coarsest levels), coarse before
  fine and once their parents are loading or resident, copied
  into the geometry pool, their CLAS sizes measured on the GPU and, once read back and their parents are
  resident (or built in the same frame), built at places the CPU allocated in the CLAS pool; a load whose
  parent went (no room, no longer needed) is dropped. The feedback names every level the camera needs, so
  a chain of levels streams in together, one round trip of feedback and CLAS sizes (about 7 frames) for
  all of them: when each level waited for the one above to be resident, a camera closing in saw the cut
  refine level by level, popping at each, and a cold start at 2576 x 1683 took 85 frames to settle, now 33.
  The coarsest groups stay resident. A full pool evicts the groups needed longest ago that no resident or
  loading group depends on; loads no feedback needed lately are dropped before their upload or CLAS build.
  Limits (`ClusterSettings`, `--cluster-memory G[,C]` in MiB): the pools from the process's video memory
  budget (`ClusterPoolBytes`: 45% of it split evenly between geometry and CLAS, 2 - 6 GiB in all: 2.5 GiB
  each of a 12 GB GPU's 11.7 GB budget; a group's CLAS take 1.0-1.2 times its geometry), 2 million resident
  clusters, 64 MiB uploaded and 4096 groups read per frame. Groups streaming in or out bump
  `GpuScene::geometryVersion`, which restarts accumulated images and shadow maps but not the reuse of
  earlier frames: as part of `GpuScene::version` it reset ReSTIR's reservoirs, DLSS's and NRD's history
  and the radiance caches in every frame a moving camera streamed, the image shimmering without any
  temporal reuse and ReSTIR GI's spatial pass taking 19 ms instead of 8 (eight neighbours where a pixel
  has no history); a camera closing in on the courtyard's railings at 2576 x 1683 went from 49 to 43 ms
  of GPU time a frame, 35 standing still.
- **Memory-driven level of detail** (`NextClusterLodScale`): the traversal marks every group too coarse
  for the camera, resident or not, so each feedback holds all its cut needs (every group's parents
  included); their bytes against the pools are `neededFill`. Above 0.9 of a pool, `lodPixels` and
  `shadowLodPixels` grow by `lodScale` (at most 1.1 times a frame: steps of 25% made a camera closing in
  on dense ornaments jump from level to level) to what would fill 0.8, the bytes
  going as 1 / scale^2 (a surface's triangles as 1 / error^2); below 0.65 they come back by at most 2% a
  frame, not before 60 frames after the last growth, so the level of detail does not swing, and not while
  the camera moves (until it has stood still for 8 frames): each step finer changes the cut everywhere at
  once, and a camera closing in on a wall saw 25 of them in a row, the whole image shimmering; now its scale
  holds while it moves and comes down in the 9 frames after it stops (`aircli render --camera-motion`, the
  report's `frames[i].clusters`: scale, requested and loading groups, loads and evictions per frame). Every
  part of the image coarsens alike instead of streaming stalling half refined: before, at 2576 x 1683
  Zorah's roofs needed 2.9 pools, 19,520 read groups waited for room for ever, 73,530 more were
  requested, what had arrived stayed as coarse as it was (faceted, gilded domes broken into dark wedges,
  which the coarse levels' normals made: see above) and a moving camera evicted and reloaded groups every
  frame (popping). The report's `clusters` and the editor's Scene panel show the scale; the panel's sliders
  set `lodPixels` and `shadowLodPixels` (`aireditor --lod-error` as aircli's).
- **Level of detail** (`ClusterSeed` / `ClusterTraverse.hlsl`, the test in `shader/ClusterLod.hlsli`): a
  cluster is fine enough when its error, projected at its distance, is below `lodPixels` (`--lod-error
  PIXELS[,SHADOW_PIXELS[,OFFSCREEN_SCALE]]`, the editor's Scene panel; 1 pixel of the render height:
  `ClusterErrorAngles`, below) in the view's cone (around the frustum's
  corners, 0.2 radians wider), `offscreenLodScale` (4) times that wholly outside it: rays leave the view
  (reflections, shadows, indirect light), but what is seen first takes the memory. A sphere holding
  another is never outside when that one is not and is nearer, so coarser groups stay at least as far
  from fine enough as finer ones and the cut stays closed (`Cluster_LevelOfDetailIsCoarserOnlyOutOfView`).
  At 2576 x 1683 a dome seen from its roof needed the scale above at 2.24 with every direction alike (and
  1.5 GiB of geometry), 1.08 with the cone (and 1.75 GiB); a factor of 4 and a cone 0.15 radians wider
  gave 1.00, but a camera turning at 45 degrees a second showed walls two levels coarse for a few frames.
  With chains of levels streaming together a turn catches up within about 7 frames, and the factor is 4:
  close up to the courtyard's gilded railings (`--camera -15.240,2.134,-0.199,-14.517,1.845,0.428,60`) the
  view needed 3.51 times the set error with every direction alike, 2.68 with a factor of 2, 2.51 with 4,
  2.47 with 16 (the view itself takes most), 2.07 with pools of 2.75 and 3 GiB and 1.86 with both.
  Those errors were pixels of the output height, so an upscaler kept the output's detail; once the
  editor's DLSS chose Performance for its maximized 2576 x 1683 (rendering 1288 x 842) that was half a
  render pixel, triangles of a pixel or two over much of the image. At the default view the median covered
  pixel lay in a triangle of 4 render pixels and 43% of them in triangles of at most 2 (`aircli
  triangle-sizes`, Tools), 86.3 million triangles were resident (scale 1.08, the pools nearly full) and a
  still frame with the raster first surface took 37.6 ms. In pixels of the render height: 9 pixels and 34%,
  29.9 million triangles (scale 1, a quarter of the pools, settled in 17 frames rather than 41) and 32.1 ms
  (visibility 5.1 to 2.7 ms, BLAS builds 3.1 to 1.6), the lit image hardly different; 2 render pixels
  flattened the carving of gilded columns a few metres away. The railings' close-up now fits at scale 1
  (about the cut the pools forced before), the carved arches hold 29.9 million triangles instead of 76.1.
  What stays dense is relief whose removal moves the surface by more than a pixel: ornaments, gravel,
  leaves (the errors are measured maxima, made monotonic by taking the larger, never summed). The shadow
  maps' cut stays in pixels of the output height (`shadowLodPixels`: their resolution does not follow the
  render's, and their bias is the sum of both cuts' errors) and never finer than the camera's.
  An instance whose finer groups are all
  fine enough takes its mesh's coarse BLAS (built once from the coarsest clusters); the others traverse
  their trees, a wavefront step per level (`DispatchIndirect`), into per-instance ranges of the picked
  list, a cluster BLAS each (`ClusterScan`, `ClusterFill`), then the TLAS's descriptors
  (`ClusterInstances.hlsl`) and the TLAS. The TLAS changes every frame: passes on the compute queue
  that trace it wait for its build (`slots::kSceneTlasBuilt`). What the cluster operations and the TLAS
  build read by address (the BLAS arguments, the TLAS instances, the CLAS sizes) lives in persistent
  buffers, not transients: aliased placements share addresses, and the debug layer can then neither
  tell which resource an address means (a warning per call) nor check its state.
- **Tools**: `aircli clusters FILE [--cache PATH] [--budget MILLIONS] [--meshes] [--only M,...] [--levels M,...]
  [--check N]` builds or opens a cache and reports it (`--check`: N groups spread over it, their indices
  in range and vertices inside their mesh's bounds; `--only` builds some meshes in memory; `--levels`: per
  level of those meshes, triangles, vertices, errors and the normals' lean from their faces); `aircli render
  --stream-frames N` (600) renders until streaming settles before the measured frames (the report's
  `clusterStreaming`) and reports `clusters` (resident groups and triangles, the pools, picked clusters,
  overflows), and every measured frame's streaming in `frames[i].clusters` (with `--camera-motion`: how
  far a moving camera's cut lags and how soon it settles); `--cluster-validate` reads every BLAS's
  arguments back and checks them against the resident clusters (slow). `aircli triangle-sizes IMAGE.pfm`
  measures how dense a cut looks: a `debugView=20` image gives each triangle a hash colour times its
  shading, so its regions of one chromaticity (`ChromaticityRegions`) are the visible triangles; it reports
  their count, `pixelsPerTriangle`, `medianPixelTriangle` (the triangle the median covered pixel lies in)
  and the share of covered pixels in triangles of at most 2, 8 and 32 pixels (`debugView=18`: clusters).
  Render the image at the render size without tone mapping or upscaling (`--features pathtracer --width
  1288 --height 842` for the maximized editor under DLSS Performance).
- **Measured** (RTX 5070, 1920 x 1080, `zorah`): streaming settles in 90 frames (3.8 s), 70.3 million
  triangles in 640k clusters resident (CLAS 1.69 GB, geometry 1.38 GB: near the pools' limits), 1.23
  million clusters picked over 9981 traversed instances. The CLAS pool holds 24 bytes per triangle (the
  prebuild bound says 45), a cluster BLAS 44 bytes per CLAS. Real time (`pathtracer,tonemap`,
  `accumulate=0`, 1 spp: ReSTIR DI and GI, no denoiser; `--profile`, the mean of the last 30 of 60
  frames after streaming settled): 48.6 ms per frame, of it the trace 24.9 ms and ReSTIR GI 20.1 ms, the
  clusters' passes 3.6 ms (BLAS builds 2.8, the TLAS 0.27, the traversal 0.26). With the builder's
  estimated errors 11.5 million triangles were resident and a frame took 37.8 ms: the estimates had
  coarsened the meshes about six times too early. (Those 1080p figures predate the view's cone and
  the memory-driven scale.) At 2576 x 1683 (the editor maximized; `pathtracer,dlss,tonemap`, rendering
  at 1717 x 1122) with both: the default view settles in 85 frames at scale 1.27 (68.2 million triangles,
  geometry 1.50 GB, CLAS 1.77 GB, 1.26 million clusters picked), the dome close-up in 90 at 1.08 (56.0
  million); a frame with the raster first surface and the camera moving takes 73 ms (the trace 32 ms).
  With every level's own normals (builder 3, 21% more geometry: the vertices split at creases) the
  default view settles in 85 frames at 1.51 (52.1 million triangles, geometry 1.62 GB, CLAS 1.64 GB), the
  courtyard's copper dome from a few metres (`--camera 32.361,16.329,23.953,37.422,16.442,15.329,60`) in
  86 at 1.17; at 1114 x 923 that view needs 47% of the pools (scale 1, 28.2 million triangles). Chains of
  levels streaming together took those cold starts to 33 and 32 frames (the same cut). A camera closing in
  on the courtyard's carved arches at 0.1 m a frame (`zorah_courtyard`, `--camera
  -12.787,4.827,7.886,-17.680,5.805,8.205,60 --camera-motion 0,0,0.1,0,0,60`) lags by 30-120 groups while it
  moves and settles 8 frames after it stops, then refines from 2.31 to 1.92; turning 1 degree a frame there
  it settles 7 frames after the turn (the scale grew from 1.76 to 1.88 where the view filled the pools).
  With the error in pixels of the render height and the editor's DLSS Performance at that size (1288 x
  842), the default view settles in 17 frames at scale 1 (29.9 million triangles, geometry 0.64 GB, CLAS
  0.72 GB, 639k clusters picked); a still frame with the raster first surface takes 32.1 ms (the trace
  12.8, ReSTIR GI 11.0, visibility 2.7, DLSS 3.0, BLAS builds 1.6).
- **Limits**: no texture coordinates (Zorah's public export has positions only: its materials are made
  from their names, its ornamental metal gilded like the gold beside it; the textured export was not
  downloadable); the CPU reference (`aircli reference`)
  and probe_gi's triangle voxels leave clustered instances out (its depth source sees them, §8.21);
  clustered meshes do not emit light. A prefix scan
  over the instances in one thread group gave offsets that changed from run to run (not understood):
  the ranges come from atomic adds instead.
- **Validation**: `Cluster_*` (the DAG and its trees; a closed mesh's cuts closed at thresholds across
  its groups' errors, every directed edge matched by its reverse once, and the check failing on a hole;
  the measured errors against brute force; the cache read back; the normal encoding and every level's
  normals close to its faces; the range
  allocator; a scene's instances; streaming and the TLAS on the Null backend, and the raster passes of
  §8.23; the level of detail's view cone on the CPU and the memory-driven scale's steps); on the GPU
  `--cluster-validate`, and after a change to streaming or the level of detail a maximized-editor size
  (`--width 2576 --height 1683 --render-scale 0.5`, the editor's DLSS Auto there: Performance):
  `clusterStreaming.settled` and `lodScale`.

### 8.23 Rasterized first surface and the sun's shadow maps

`pathtracer.raster` (off by default; real time and accumulating) takes the camera rays' first hits from a
visibility buffer rasterized each frame instead of tracing them, and lights those surfaces by the sun
through cascaded shadow maps. Everything else (the sun's light itself, other lights, every later bounce,
ReSTIR, the denoisers' guides) stays the path tracer's: a frame differs from a traced one only by its
sun shadows at the first surface. Files: `src/features/pathtracer/src/PrimaryRaster.*`,
`shaders/Raster*.hlsl`, `RasterShadows.hlsli`, `RasterShared.h`; the RHI's raster passes (§3.1).

| Pass | What it does |
|---|---|
| `PathTracer.RasterCull` | Compute, clustered scenes: the camera's cut (`slots::kClusterDrawList`, the TLAS's) into its view, those behind last frame's depth pyramid deferred; the shadow cut into the cascades it touches |
| `PathTracer.RasterArgs` | the lists' mesh dispatches (rows of 32768 groups) |
| `PathTracer.Visibility` | RG32_UINT (scene instance + 1, `HitInfo::primitive`) and depth: mesh instances by vertex pulling, clusters by mesh shaders |
| `PathTracer.RasterHzb` | a pass per mip: the depth's pyramid, each texel the farthest of the 2 x 2 below |
| `PathTracer.RasterCullLate`, `RasterArgsLate`, `VisibilityLate` | the deferred clusters the pyramid does not hide, drawn into the same targets |
| `PathTracer.SunShadows` | depth only, a layer per cascade, when the maps changed |

- **Visibility**: mesh instances are culled by their world boxes on the CPU and drawn without an input
  layout (`RasterInstance.hlsl`: `SV_VertexID` walks the index buffer; cutouts discarded with
  `SV_Barycentrics`). Clustered instances draw the same cut as their BLAS, a mesh shader group per
  cluster (`RasterClusters.hlsl`: 128 threads, the positions and 8-bit indices from the geometry pool, the
  hit's `ClusterHitPrimitive` per primitive), so raster and rays see the same geometry. The camera has
  reversed infinite depth and the trace's jitter in its projection: a pixel centre samples the ray the
  kernel would trace. The kernel (`kFlagRaster`) rebuilds the hit from the ids (`RasterHit`: the ray
  against that triangle, barycentrics clamped) and traces where the buffer is empty.
- **Occlusion culling** (`rasterOcclusion`, on): two passes. The early pass draws the clusters in
  front of last frame's depth pyramid as last frame's camera saw it and defers the others; the
  pyramid of the early depth then tests the deferred ones, and the late pass draws those it does not
  hide. A cluster's bound is its group's sphere (which holds every cluster of the group, dilated borders
  included); the rectangle of its box is read at the mip whose texels cover it with 2 x 2 at most;
  boxes reaching behind the camera or off the last frame's screen are drawn early. Only this frame's
  depth can hide a cluster, so the image does not change: Zorah's first-hit normals came out identical
  with the camera moving and turning (still: the same 6-7 of 2 million pixels that differ between any
  two runs, depth ties).
- **Sun shadow maps** (`rasterShadows`, on; off traces the sun's shadows): `shadowCascades` (4) of
  `shadowResolution` (2048) texels over `shadowDistance` (150 m) of view distance, split mostly
  logarithmically (lambda 0.8). Each cascade is a sphere around its slice of the view (its size does not
  change as the camera turns) centred on the map's texel grid (shadows do not crawl as it moves); its
  depth runs from the sphere's far side to the scene's top towards the sun, with depth clamping (casters
  beyond the near plane flatten onto it and still cast). The casters drawn are those over the receivers
  the cascade shades: the camera's frustum between its distances, widened by what the filter reaches;
  the far cascades' square boxes are mostly outside it. Clustered meshes cast from a coarser cut
  (`ClusterSettings::shadowLodPixels`, 4 pixels of the output height and never finer than the camera's cut,
  §8.22: `slots::kClusterShadowDrawList`, traversed beside the
  camera's from what is resident, every direction alike), and the receiver's bias adds how far apart the
  two cuts may lie (`slots::kClusterShadowError`, both errors times the memory-driven scale, §8.22). A
  finer shadow cut costs what the maps save: at 2576 x 1683 with the camera moving they took 7.2 ms at 4
  pixels, 16.8 at 2 and 33.0 at 1.
- **Filtering** (`RasterShadows.hlsli`, PCSS): a blocker search (the 2 x 2 texels around the point,
  so a thin shadow is never missed, and 16 taps over the penumbra the farthest blocker,
  `shadowFilterRadius` 30 m, would cast through the sun's disc), then 24 taps over the penumbra of the
  blockers found, each a bilinear comparison of the 2 x 2 texels around it (`GatherRed`; the binding
  has no comparison sampler); Vogel discs turned per pixel and frame (interleaved gradient noise), for
  the denoisers and accumulation to average. Beyond the maps the sun's shadow is traced.
- **Edges traced** (`shadowEdges`, on): where the filter finds a point partly lit and the penumbra's
  radius is under 1.5 texels, the kernel traces 8 shadow rays across the sun's disc (`SunDiscVisibility`:
  a Fibonacci lattice over equal areas, shifted per pixel and frame) and takes the fraction that reach it.
  One ray, as without the maps, gave each such pixel all or nothing: a still camera's denoiser averages
  that, a moving one's history is too short, and the edges of every shadow sparkled, most of all a carved
  railing's cast on stairs (2576 x 1486, DLSS Performance; pixels per 10 000 a frame whose error against a
  still image departs from its 5 x 5 neighbourhood's and from its own a frame before by more than 24 of
  255: 28.6 with one ray, 20.4 with 8, the same with 16, 16.9 with the maps' steps instead; on the
  balustrade the floor between the balusters' shadows changed its error from frame to frame by 5.8, now
  4.6). The light keeps the direction the caller sampled: across half a degree the BSDF barely changes.
  Near the camera
  a texel spans several pixels (the first cascade's 8.9 mm against 1.5 - 3 mm a pixel at 2 - 4 m in the
  maximized editor: 60 degrees, 2576 x 1486), and a sharp edge, whose penumbra is millimetres wide, was
  drawn as steps of texels; filtering wide enough to hide them blurs every contact shadow, and bilinear
  taps alone only soften the steps (4096 texels halve them). The traced edge is where the geometry puts
  it; plainly lit or shadowed points and wider penumbrae (smooth under the filter, and noise a moving
  camera shows when traced: tracing every partly lit point doubled the floor's frame-to-frame error under
  the dappled shade of a grille) keep the maps' noise-free answer. Cost at the balustrade view, 2576 x
  1486 with DLSS Performance: 0.01 ms still, 0.1-0.3 ms moving (one ray); with 8 rays at the stairs close
  up, where the railing's shadow is all edges: 0.2 ms moving, 0.3 ms still.
- **Cache**: the maps persist and are rendered again only when what they show changed (the cascades'
  places, the camera's position and view, the sun, the scene, the settings): a still camera renders
  none (`GetShadowRenders`).
- **Measured** (RTX 5070, `zorah`, 1920 x 1080, real time, 1 spp, the mean of 30 frames after streaming
  settled): visibility 3.4-3.6 ms (6.3-6.9 ms without occlusion culling; the pyramid and the late pass
  0.2 ms more), the culling 0.1 ms, the shadow maps 0 ms still and 5.5 ms with the camera moving (6.9
  ms without the casters' bound); the frame 52.9 ms against 48.6 ms traced. The trace pass costs the same
  either way (24.9 ms): rays through the cluster BLASes find Zorah's first hits about as fast as the
  raster draws them, and the sun's shadow ray is one of many per path (on `sponza` primary rays were
  about 1 ms of a frame, §8.14). What the mode buys is the sun's first-surface shadows without noise,
  at the cost of the maps' resolution. `sunset`: the mean of the image within 0.02% of the traced one
  (0.01% with the sun's shadows traced), the median 16 x 16 block within 0.07%.
- **Limits**: D3D12 (the raster shaders are DXIL only; mesh shaders for clusters); without the
  pipelines the first surface is traced. Shadow maps for the sun only; triangle lights keep their
  traced shadow rays. Clusters have no cutouts (no texture coordinates). Small shadows far away are
  lost: the bias that covers the casters' coarser cut (5 pixels of view distance: half a metre at 150 m)
  is deeper than the reliefs there, so in Zorah's courtyard (the palace 100 m and more away) the maps
  let 10% more of the sun's direct light through than traced shadow rays (`debugView=8`, 2576 x 1683);
  near the camera only the thin contact shadows of crevices differ. A short traced ray towards the sun
  could give them back (not done).
- **Validation**: `Raster_MeshesDrawWithTheSunsShadowMapsHeadless` and
  `Cluster_RasterDrawsTheCutInTwoPassesHeadless` (the passes, the cache, no validation errors on the
  Null backend); on the GPU, `--set pathtracer.rasterShadows=0` against `pathtracer.raster=0` (the same
  light) and `rasterOcclusion=0` against `=1` (the same image, compare a debug view such as normals).

### 8.24 Screen-space reflections

`src/features/ssr`: the first surface's specular indirect light from the depth buffer, where a GI that adds the
indirect light at the first surface leaves its specular lobe to another feature: `--features
pathtracer,probe_gi,ssr,taa,tonemap` (before `nrd` / `taa`). A diffuse-only GI with screen-space reflections for
the specular light is the usual split of a renderer without ray tracing hardware; probe_gi's own specular light
(the probes' GGX lobes and its traced reflections) flickered more than its diffuse light.

- **Hand-over** (`slots::kExternalSpecular`): ssr consumes it; probe_gi then adds the diffuse lobe alone (its
  reflection rays and the probes' specular lobes are skipped, `kGiExternalSpecular`), sets the value to 1 and
  publishes its irradiance (`slots::kIndirectIrradiance`, times `kIndirectIrradianceScale`: the pixels' as its
  composite made it, at their own normals and under their own occlusion, §8.21; the fallback then keeps the
  folds and contacts the diffuse light has). Without that
  value ssr stands aside (the frame has its specular light already); `ssr.enabled=0` gives probe_gi its
  specular lobe back.
- **Rays** (`SsrTrace`): one per 2 x 2 pixels, from one of the four in turn, for surfaces smoother than
  `maxRoughness` (0.6, fading over `roughnessFade` 0.15): a direction from the pixel's GGX lobe (visible
  normals; the mirror direction below 0.05), marched over the depth buffer in screen space (`steps` 32,
  growing towards the end, up to `reach` half the image's width; depth interpolated as 1 / z), the step that
  went behind a surface refined by bisection. A hit within `thickness` (3% of the view depth) behind the
  surface there, on its front, takes the light the frame shows there without its emission: this frame's
  direct light and diffuse GI (probe_gi has composed it; the specular light is not yet in). A ray that leaves
  the image, goes behind something or meets a back takes the fallback, the GI's irradiance / pi at the pixel,
  as do hits within 5% of the image's height of its border, in part.
- **Resolve, history, composite** (`SsrResolve`, `SsrTemporal`, `SsrComposite`): as probe_gi's traced
  reflections, every pixel takes the 3 x 3 rays around weighed by its own lobe's density towards each hit over
  the density it was drawn with (Stachowiak 2015) and by how well their surfaces fit; a history that follows the
  surface (motion vectors, last frame's view depth) blends in 20% a frame, clipped to the 3 x 3 neighbourhood's
  mean +- 1 (mirrors) to 3 (at `maxRoughness`) deviations. The light, the rays' fading into the fallback with
  roughness, times the specular albedo (the split sum's) is added to `sceneColor` and to `kSpecularSignal`.
  `ssr.view=1` shows the light alone (`pathtracer.debugView=17` is its reference), `2` the rays: green hits,
  red the fallback.
- **Few rays, bright rays** (what flashed): the rays count as far as all 9 around a pixel fit it
  (`kFullSupport`; fewer: in proportion, the rest the fallback). Smooth pixels scattered among rough ones, gold
  thread in a curtain, trace a ray only on the frames their turn comes and find one or two around, some frames
  none: an estimate of one sample, bright or dark by the frame. And this frame's light enters the history a step
  at a time (`kStep`, twice the brighter of the light kept and of what the whole neighbourhood shows, its mean
  less a deviation) where it is brighter than that: one ray of a rough lobe that met a sunlit floor among eight
  that did not shone a fifth of its light for a frame, and the clip took it away the next (the thread flashed to
  4 times its light every few frames; unclipped, or kept longer, the same rays swing slowly instead: their
  estimate has too few samples for a rough lobe). Sponza through dlss, a still camera (`aircli flicker`, the
  changes from frame to frame and the slow ones): the flickering spots 258 -> 120 (111 with no rays at all),
  the brocade's edge at the foot of a curtain 857 flickering pixels -> 230; where the rays are dense their light against the path tracer's changed by a
  hundredth (`material_grid` by roughness band: the error over 8 x 8 blocks 0.41 / 0.34 / 0.27 / 0.19 -> 0.41 /
  0.35 / 0.28 / 0.19; `cornell_box`'s glossy block 0.37 -> 0.38). The thread's light is 0.49 of the reference's
  (0.63 before, flashing; the fallback alone 0.45). Lowering `maxRoughness` instead (0.3) lost the rays where
  they help: `material_grid`'s error from roughness 0.3 to 0.45 0.27 -> 0.42, `cornell_box`'s 0.37 -> 0.81.
- **Under a view of the GI**: where probe_gi shows a view of its light instead of the frame (its irradiance, its GI
  alone: `slots::kFrameIsView`), the composite adds nothing over it (it added its specular light, and its noise,
  to what read as the irradiance); the other passes run on, their history kept, and a view of ssr's own
  (`ssr.view`) still replaces the frame. The irradiance view under ssr still differs from probe_gi's alone: there its
  probes trace every second frame, alone every frame, for its own reflections.
- **Measured** (sponza 1280 x 720, rasterized, the depth source, against probe_gi's specular light): the
  specular light's mean 0.99 of the reference (probe_gi's 1.00), per ninth of the image 0.77 - 1.31 (0.91 -
  1.20: sponza is mostly rougher than 0.6, where the fallback's irradiance has no direction); its pixels
  flickering (more than 4 of 255 in 4 of 15 still frames) 0.09% against 0.42%; moving 1 cm a frame, single
  pixels off their neighbourhood against a still camera there 0.19% against 0.47%. The lit frame's flicker is
  the direct light's (1.14% either way). `material_grid`: 1.07 against 1.11; the smooth spheres' lower halves
  reflect the floor, their upper halves, facing what the image does not show, take the fallback. Cost 0.16 ms
  (trace 0.035, resolve 0.085), probe_gi 0.27 ms less (RTX 5070).
- **Limits**: only what the image shows is reflected (what is behind the camera or off screen: the fallback,
  which has no direction, so a mirror shows the average light around instead of its surroundings); no air
  between the surface and what it reflects; one ray per 4 pixels, so rough surfaces up to `maxRoughness` are
  noisy before the history.
- **Validation**: `Ssr_TakesTheSpecularLightFromProbeGi`, `Ssr_StandsAsideWithoutAnExternalGi`,
  `Ssr_AddsToTheDenoisersSpecularSignal` (Null backend); on the GPU `ssr.view=1` against
  `pathtracer.debugView=17` accumulated.

### 8.25 Blender

Models, materials and whole scenes made in Blender reach the renderer through Blender's own glTF exporter.
The add-on in `tools/blender/airender` (Blender 4.2 and later) fills in what glTF has no place for, in the
`airender` object of the extras, and the renderer opens a glTF file as a whole scene. Nothing runs between
the two: no server and no protocol (an MCP server would let an agent drive an open Blender; scripts in
`blender --background --python` already do everything here without one).

- **A file as a scene** (`MakeScene` with a path, `MakeModelScene`): `--scene FILE.glb|gltf|fbx|obj` in aircli
  and aireditor. Besides the import of §8.18 it takes from a glTF file the camera its settings name (the
  add-on's: Blender's active one; else the first; else a view of the bounds), the first directional light as
  the physical sky's sun (its direction and the add-on's angular radius; the brightness stays the real sun's),
  point and spot lights as emissive spheres of the add-on's radius (5 cm without it) emitting their intensity
  (radiance = candela / (pi r^2); a spot without its cone), the add-on's area lights as one-sided quads and
  discs, and the settings: EV100 (14 with a sun, 10 without), haze, clouds, and for a scene without a sun a
  uniform environment (Blender's world colour). New for every glTF: images in the file's buffers (.glb) and
  the scale of `KHR_texture_transform` (as `uvScale`; offsets and turns are left out).
- **Units**: Blender's watts at 683 lumens each, as the exporter's standard lighting mode converts its lights:
  an emission strength S of colour C is 683 S luminance(C) nits; an area light of power P over area A
  radiates 683 P / (pi A) nits.
- **Materials** (the Principled BSDF that drives the surface): constant emission (an emission texture stays
  out, §8.18), subsurface (weight above 0.5: radius times scale in metres, anisotropy), the coat (weight above
  0.5: roughness, its tint as `coatColor`); custom properties `airender_<key>` pass the renderer's own
  values (`airender_flakes`, `airender_flakeColor`, ...). The renderer has no coat over subsurface light and
  no subsurface metal: such a material keeps its subsurface light (dielectric) or its metal. Glass
  (transmission) is not rendered.
- **The add-on** (`python3 tools/air.py blender-install` links it into Blender's user extensions and enables
  it), in Properties > Render > Airender and the Render menu: exposure, haze and clouds; **Render in Airender**
  exports, runs `aircli render` at the output resolution (path traced, or real time under DLSS) and shows the
  image in an Image Editor (saved as `airender/<blend>.png` beside the .blend); **Open in Airender Editor**
  runs `aireditor --scene` on the export; **Live Link** exports again 0.8 s after the last change. Every
  export is written beside the file and renamed over it, and the editor loads a scene file again when its
  write time changes (checked twice a second; the view follows the file's camera until it is moved there).
- **Without Blender's window**: `python3 tools/air.py blender-export X.blend X.glb` (`tools/blender/export.py`);
  scripts that build scenes run with `--factory-startup` and enable the add-on themselves. `air.py` finds
  Blender through `AIR_BLENDER`, the PATH or its installer's registry entry.
- **harbor** (`python3 tools/air.py fetch-scenes harbor`, or `blender-scene harbor` to build it again;
  `tools/blender/scenes/harbor.py`): a Mediterranean town on the terraced slope of a bay at the end of the
  day, generated with fixed seeds, its textures too (`harbor_textures.py`: tileable noise, cells and
  patterns in numpy, colour, normal and roughness; cards of leaves with alpha). 564 houses whose
  windows and doors are openings through the walls with their reveals, filled by instanced inserts
  (`harbor_detail.py`: frames and glazing bars, louvred shutters folded, ajar or closed, sills, panelled
  doors with steps, pots; 11,147 instances of 53 kinds, some windows lit), string courses, cornices, quoins,
  drainpipes, gable roofs of stepped tile courses with ridge caps and chimneys or terraces with parapets,
  tanks and aerials, balconies with iron railings, pots of flowers; a church with its tower and dome, a fort
  and a lighthouse on the headlands, a quay with 179 lamps, piers, a breakwater and 80 boats; trees of
  branches carrying cut-out leaf cards (cypresses, umbrella pines, olives, shrubs; some 23,000 with the
  rocks); a 3.6 km terrain of 2.4 million triangles rising to mountains, the sea, a sun 7.5 degrees high and
  cumulus: 2.7 million triangles in 100 meshes, 45 million placed by 35,900 instances, 57 materials on 16
  generated texture sets. Beside `harbor.glb` in `.deps/scenes/harbor` is `harbor.blend` to edit it with its
  cameras (Harbour, Promenade, Overview, ChurchView). Building takes 5 - 6 minutes (the exporter's Python
  spends half of it on the objects); the .glb is 160 MB, the .blend 50 MB. RTX 5070, 1920 x 1080: 1024
  samples a pixel accumulate in 96 s (`pathtracer,tonemap` with `regularize=2`, as the add-on renders;
  loading included); in real time (`pathtracer,dlss,tonemap`, 1 sample at render scale 0.667) a frame takes
  22.3 ms of GPU (`Trace` 7.1; the leaf cards' any-hit tests and the windows took it from 15.7) and 1.8 GB
  of video memory. Seen from a few hundred metres up, a hairline of the sky model's ground stays at the
  horizon beyond the 200 km sea.
- **Validation**: `SceneFiles_ModelScene` (a file as the add-on writes it: camera, sun, settings, lights,
  material extras, an image in a buffer), `Editor_ReloadsAChangedModelFile`.

---

## 9. Editor

`apps/aireditor/` is split in two:

- `air_editor_ui` (all platforms): `EditorApp` plus the diagnostics panels, built on ImGui core.
  `tests/EditorTests.cpp` drives it headless on the Null backend.
- `aireditor` (Windows, D3D12): Win32 window, swap chain and the ImGui DX12 backend. ImGui's
  descriptors come from the bindless heap; the UI is recorded by an RDG pass `Editor.UI` added
  through `FrameRunner::RenderFrame`'s `extraPasses` hook, so it gets automatic barriers like any
  other pass.

Panels: Viewport (fly camera: WASD/QE to move while the viewport is hovered or focused, hold right mouse
to look, wheel for speed, Shift for fast; F12 saves a screenshot), Scene (scene picker, camera,
EV100, materials), Render (VSync, the denoiser: accumulation, NRD with TAA (the default where NRD
runs) or DLSS Ray Reconstruction and its mode; shader hot reload, feature parameters),
Debug (debug views, furnace, NEE), Profiler (GPU pass timeline with one lane per queue, per-thread CPU scopes,
frame/GPU/CPU/samples-per-second history; pause with P or Pause and step frame by frame; Export
HTML writes the profile report of §9.2), Profiler (HTML) (that report, live, inside the editor),
Memory (VRAM budget, process memory, allocator pools and heaps, a filterable resource table) and Log.
Command line (default features `pathtracer,nrd,taa,tonemap`, real time where nrd runs):
`aireditor [--scene NAME] [--features pathtracer,example,tonemap] [--no-vsync] [--dlss]
[--dlss-mode auto|quality|...] [--focus WINDOW] [--lod-error PIXELS[,SHADOW[,OFFSCREEN]]]
[--camera EX,EY,EZ,TX,TY,TZ[,FOV]]` (`--lod-error` for clustered meshes, §8.22; `--camera` the view the scene
opens with, as aircli's, e.g. a report's `finalCamera`); DLSS's mode is Auto unless set: by the viewport's height as
NVIDIA recommends, Quality up to 1080 lines, Balanced up to 1440, Performance above (a maximized editor on a
4K display, 2576 x 1683: Zorah's courtyard took 52.5 ms a frame in Quality, 34.4 in Performance, ReSTIR GI's
and the trace's cost following the pixels traced); `--features` replaces the feature chain, e.g. to try a
new feature or an async compute pass in the editor; `--focus "Profiler (HTML)"` selects that
window's dock tab at startup (handy for screenshots, as nothing else selects a tab without a click).

GPU captures with PIX, through WinPixEventRuntime's `pix3.h` (cmake/AirThirdParty.cmake: `air_pix`,
linked by the D3D12 backend only; `WinPixEventRuntime.dll` is copied next to every D3D12 executable):
`aireditor --pix` loads PIX's GPU capturer (`PIXLoadLatestWinPixGpuCapturerLibrary`,
`rhi::DeviceDesc::loadPixCapturer`) before the device is created, which PIX requires to attach to a
running process: PIX's Attach then lists the editor for GPU capture. File > Capture GPU frame (PIX), or
F11, writes the next frame's capture to `out/captures/<scene>-<N>.wpix` without PIX running
(`rhi::Device::CaptureGpuFrames`, `PIXGpuCaptureNextFrames`: a frame ends at a present, so only the
editor captures this way). Command lists' events are `PIXBeginEvent`s named after the render graph's
passes, one colour per feature (the name up to its first '.'), and also mark CPU time in PIX's timing
captures. Under the capturer Shader Model 6.10 is unavailable (the log shows linear algebra no), so
the network kernels run in float32. `pixtool attach` refuses such a process (it attaches only to
processes it launched); `pixtool open-capture X.wpix save-event-list events.csv` reads a capture.
Use a Release editor (no debug layer by default) for captures.

### 9.1 Shader hot reload

Saving an `.hlsl`/`.hlsli` (or a header it includes) in a running editor recompiles the shaders
that use it and shows the result within about 100 ms:

- CMake writes `<build>/shaders/manifest.json` at configure time: the dxc path and, per output,
  the exact command line of the build and the files it depends on (`cmake/AirShaders.cmake`).
- `renderer::ShaderHotReload` checks those files' times every 250 ms, waits until they have been
  quiet for 150 ms (editors save in steps), and compiles the changed shaders on a worker thread
  into temporary files. Outputs are replaced only if every one compiled; otherwise the previous
  shaders keep running.
- The editor then recreates its FrameRunner (parameters are kept), so every feature reloads its
  pipelines. Compiler errors go to the Log one line each, and a red banner stays on the viewport
  until a compile succeeds. Ctrl+R or Render > Recompile all forces a full recompile.
- `*Shared.h` headers are compiled into C++ too: changing a struct layout still needs a rebuild,
  which the log points out.
- New shader files need a CMake reconfigure (the manifest lists the files that existed then).

`python3 tools/air.py shaders [filter]` compiles every shader from the same manifest into
`<build>/shader-check/`, a quick HLSL check that needs no C++ build and leaves a running editor's
shaders alone. (It does not write `<build>/shaders`: after editing shaders outside the editor, build
the feature's `air_feature_<name>_shaders` target.)

Shader debug information (`-DAIR_SHADER_DEBUG=pdb`, the default): every shader is compiled with `-Zi
-Qstrip_debug -Fd <build>/shaders/pdb/`, its debug information and sources (with every header it
includes) in `pdb/<hash>.pdb`, named after the shader's hash; the DXIL keeps only that name (its ILDN
part, 56 bytes) and is otherwise the same as without. Hash names keep recompiles with the same command
line (hot reload, `air.py shaders`) from overwriting a PDB another binary refers to. Add
`<build>/shaders/pdb` to PIX's shader PDB search paths (Settings) for source-level shader debugging.
`embed` (`-Zi -Qembed_debug`) puts the debug information in the DXIL instead: the driver's DXIL
verifier then prints, at every pipeline creation, the scopes DXC misplaces for loops in inlined
functions (such as the ray queries' candidate loops of alpha cutouts), and the preview compiler's
Shader Model 6.10 shaders build without it; `off` has none. `-DAIR_SHADER_OPTIMIZE=OFF` adds `-Od`, so
that every variable stays visible when stepping (slower shaders).

### 9.2 Profile report (HTML)

`aircli render ... --html out/profile.html` (the last frame; implies `--profile`) or the editor's
Profiler > Export HTML (also File > Export frame profile; written to
`out/profiles/<scene>-frame<N>.html` under the working directory, then opened in the browser)
writes one self-contained page about one frame, with no network access needed:

- **Overview**: GPU busy time and span, async overlap, CPU recording, passes, submissions,
  barriers, transient heap, VRAM.
- **GPU timeline**: one lane per queue; colour is the kind of work (ray tracing, compute, raster,
  copy), brackets are the submissions, arrows the cross-queue waits (the fork, the join), shaded
  bands where queues overlap. Wheel zooms, drag pans, clicking a pass selects it on every view.
- **GPU pipeline**: every captured command mapped to the stages and units it occupies
  (`renderer::CommandStages`): the command processor (front end, queue waits, barriers), copy,
  the raster stages, compute shader, ray generation / traversal (ray tracing units) / hit and
  miss shaders, AS build. A pass x stage matrix; a selected pass lists its commands and barriers.
- **Submissions & barriers**: every submission with its waits; every barrier with the stages it
  waits for and the stages it unblocks (`renderer::AccessStages`), narrowed to the passes that use
  the resource before and after it.
- **Memory**: the transient heap over the frame (offset against pass: aliased resources share
  rows in disjoint columns); every allocator heap with its resources at their offsets
  (`ResourceInfo::heapId` / `heapOffset`, `GpuMemoryAllocator::HeapUsage::id`), heaps released but
  still waiting for the GPU, memory outside the allocator.
- **Graph resources**. Every chart has a table view; Download JSON saves the data.

How it is built: `FrameRunner::RequestCapture()` makes the next `RenderFrame()` fill
`FrameResult::capture`: `rdg::RenderGraph::DumpJson()`, the command stream, the resource list and
pool statistics after submission, and the device frame index. That frame's GPU timings arrive a
few frames later (`GpuFrameTimings::frameIndex == capture->deviceFrame`; aircli waits for the GPU).
`renderer::MakeProfileReport()` joins them, splitting the command stream per pass
(`SplitCommandsByPass()`: a queue's waits and barriers between two passes count for the next), and
`WriteProfileHtml()` puts the JSON into `src/renderer/report/ProfileReport.html`, which
`cmake/AirEmbed.cmake` compiles into the binary. The page's address keeps the view
(`#pass=3&theme=light`). Tools read the data from the page's `<script id="report-data">` element.
To change the page, edit the HTML and rebuild; the data contract is `ProfileReport.h`.

Inside the editor, the **Profiler (HTML)** panel shows the same page live. `EditorOptions::
createHtmlView` supplies an `HtmlView` (`apps/aireditor/HtmlView.h`); on Windows that is
`WebViewHost.cpp`, a WebView2 control (the runtime is part of Windows 11; the SDK is downloaded,
see `cmake/AirThirdParty.cmake`) in a child window kept over the panel's content rectangle and
hidden while the tab is not shown or an ImGui popup is open (it would cover it). The page loads
once without data; then, while the panel is visible, Live is on and the profiler is not paused, the
editor captures a frame every `htmlProfilerInterval` seconds (1 s) and posts its report with
`PostWebMessageAsJson`; the page's `window.chrome.webview` message listener redraws everything,
keeping the selected pass and a zoomed timeline. Capture takes one now, Open in browser writes
the file of the export. Without a web view (other platforms, tests) the panel offers the browser.

### 9.3 GPU crash dumps (DirectX dump files)

When the GPU fails (a hang the OS times out, a page fault), the D3D12 runtime (Agility SDK 1.620 and
later) writes a DirectX dump file, `.dxdmp`: the OS, adapter and driver, DRED's breadcrumbs and page
fault when DRED is on, the D3D12 objects (resources with their GPU addresses and names, fences with
their completed values, queues, pipelines), the runtime's journal of errors, what the driver collected
(hardware state, shader waves and registers, at the driver's tier and options), and blobs the
application adds. PIX opens it on any PC; PIX's `DxDmp.exe` reads it from the command line (text,
JSON, Markdown) and `DxDmpMcp.exe` serves the same as MCP tools.

- **Configuration** (`rhi::DeviceDesc::crashDumps`, `aircli render --crash-dumps off|on|full`,
  `aireditor --crash-dumps ...`; `D3D12CrashDumps.cpp`). `On` (the default) keeps every dump and
  leaves the driver at its no-overhead collection; `Full` also asks the driver for its high
  overhead level, shader registers, resource tracking and event markers (what it offers,
  `D3D12_FEATURE_DATA_DUMP_FILE::DumpFileDriverOptionsMask`), turns DRED on, and puts the driver in
  retail annotation mode (`ID3D12DeviceTools2::SetUserDefinedAnnotationMode`, before the queues and
  command lists exist), so that PIX's events, the passes, are in the dump. `Full` costs frame time:
  use it to reproduce a crash. D3DConfig and PIX's connection settings can override the options
  without code changes (`d3dconfig apps --add aircli.exe`, `d3dconfig device dump-file-driver-options=65`;
  `d3dconfig.exe` is in the Agility SDK package's `bin`).
- **Where they go**: the runtime calls our end callback with the file's path; aircli and the editor
  copy it to `out/crashes/<exe>-<date>-<time>.dxdmp` (`DeviceDesc::crashDumpDirectory`; empty: the
  runtime keeps it in `%LOCALAPPDATA%\CrashDumps`).
- **What we add**: every device keeps a `CrashContext` (`src/rhi/src/CrashContext.h`): per queue the
  last fence value it signalled and the last it saw completed, and for the latest 64 submissions
  their fence value, device frame, the waits queued before them and their passes (the command lists'
  outermost events, which the render graph names after its passes), with the application's values
  (`Device::SetCrashContext`: aircli's command line and scene, the editor's scene, FrameRunner's
  feature chain and resolutions). The begin callback adds it to the dump as JSON (blob metadata
  `AIRC`, below 2 MiB); `Device::DescribeCrashContext()` returns the same. The queues' fences are
  named (`Graphics Fence`, ...), so the dump's fence table, the completed values at the crash, lines
  up with the submissions' fence values.
- **When the device is lost** the first call that sees it (`LogDeviceRemoved`) logs the reason
  (with `ID3D12DeviceDumpFile::GetDeviceErrorCode`: hung, page fault), the passes of the
  submissions not seen completed on each queue, DRED's unfinished lists and page fault, and waits
  for the dump (up to 10 s for it to start, 60 s to finish; a failed `AIR_D3D12_CHECK` waits too
  before it ends the process, which would end the dump). `Device::GetDeviceLost()` returns the
  reason and the dump's path: `aircli render` then fails with `deviceLost` in its report (the reason,
  the dump, the crash context).
- **Reading one**: `python3 tools/air.py dxdmp [FILE]` (default: the newest in `out/crashes`, then
  `%LOCALAPPDATA%\CrashDumps`) runs `DxDmp summary` (crash type, fidelity, and the content map of
  which sections hold data) and prints our crash context's unfinished submissions per queue. Then
  follow the content map with DxDmp (`page-faults`, `resources --address 0x...`, `waves --filter
  faulting`, `queues`, `events --queue N`, `dred`, `journal`); for a shader's HLSL pass the wave's
  DXIL and PDB: `DxDmp shader X.dxdmp --wave N --type HLSL --shader-object build/shaders/<feature>/<file>.dxil
  --pdb build/shaders/pdb/<hash>.pdb`. PIX ships a diagnosis workflow for agents in
  `<PIX>\Tools\DxDmp\agent-kit` (`skills/pix-diagnose/SKILL.md` and a knowledge base). For Claude
  Code, outside the repository (both are PIX's and name its versioned folder): copy
  `skills/pix-diagnose` to `~/.claude/skills/` and point its Step 4 at `<PIX>\Tools\DxDmp\agent-kit\knowledge`;
  `claude mcp add -s user pix-dxdmp -- "<PIX>\DxDmpMcp.exe"` registers the MCP server, which keeps dumps
  open across queries and serves the knowledge base. `DxDmp.exe` needs the .NET 10 runtime,
  `DxDmpMcp.exe` the ASP.NET Core 10 runtime as well.
- **Requirements**: Windows 11 24H2 / 25H2 from build 26100.8524 / 26200.8524 (KB5089573) writes them
  (`DeviceCaps::crashDumps`; the device logs whether it does), any driver; the driver's own data needs
  its support (`DeviceCaps::crashDumpDriverTier`: NVIDIA from Turing with R620 drivers, AMD RX 7000 and
  9000). Removals the runtime detects itself (invalid API use), not the OS, write no dump yet.

---

## 10. Building

```bash
python3 tools/air.py check                     # configure + build + every check
python3 tools/air.py run -- render --frames 2 --dump-commands
# or plain CMake:
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug && cmake --build build && ctest --test-dir build
```

| Option | Default | Description |
|---|---|---|
| `AIR_RHI_D3D12` | ON on Windows | D3D12 backend (Agility SDK and DXC are downloaded) |
| `AIR_RHI_VULKAN` | OFF | Vulkan backend (requires the Vulkan SDK) |
| `AIR_BUILD_EDITOR` | ON | Editor UI library and tests everywhere, `aireditor.exe` with D3D12 |
| `AIR_WITH_DLSS` | ON with D3D12 | `dlss` feature; the SDK is downloaded or taken from `AIR_DLSS_SDK_DIR` |
| `AIR_D3D12_PREVIEW` | ON with D3D12 | Preview Agility SDK and DXC for Shader Model 6.10 linear algebra (§3.4); off: the retail SDK and float32 network kernels |
| `AIR_BUILD_TESTS` | ON | Unit tests |
| `AIR_ENABLE_ASAN` / `AIR_ENABLE_TSAN` | OFF | Address / thread sanitizers |

Shaders are compiled by CMake with DXC when a GPU backend is enabled and copied next to the
executables.

---

## 11. Next Steps

1. Vulkan backend (ray tracing pipeline, bindless descriptor buffers).
2. Textures and glTF scene loading; environment map importance sampling.
3. Low-discrepancy sampling (Sobol / blue noise) and adaptive sampling.
4. Offline mode: batched dispatches, tiling for huge resolutions, image sequence output.
5. Shader hot reload in the editor.
