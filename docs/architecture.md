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
 apps/aircli            command line driver: render / features / compare / script, JSON reports
 tools/air.py           developer harness: check / test / run / golden-update / new-feature / layers
      │
 features/<name>        rendering feature plugins: raytracing (the frame), example (template) ...
      │                 independent of each other, discovered by CMake, registered by name
 scenes                 the scenes the engine is shown and tested with, for the tools and the tests (beside the features)
      │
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
every `#include "air/..."` against this rule and runs in CI. `physics`, `audio` and `script` stand beside the
renderer: each depends on `core` alone, and nothing of the renderer includes them. `gameplay` runs a game made of
scripts on these three, without a renderer; `stage` shows it, on `gameplay` and the renderer. `scenes` stands on the
renderer; nothing of the engine includes it, so a game that brings its own scenes does not build it.

| Module | Directory | Contents |
|---|---|---|
| Task system | `src/core` | Lock-free work-stealing scheduler: `Launch`, prerequisites, `Pipe`, `TaskEvent`, `TaskInbox`, `ParallelFor`; `LockFree.h` |
| CPU memory | `src/core` | `Memory.h`: the general allocator (mimalloc) with per-thread statistics; `LinearAllocator.h`: recycled pages for one frame's data (§4.7) |
| RHI | `src/rhi` | `Device` / `CommandList` / `Access` states, backends |
| GPU memory | `src/rhi/GpuMemoryAllocator` | TLSF pools per memory type, growing blocks, small-allocation pools, dedicated heaps (§4) |
| Render graph | `src/rdg` | `RenderGraph`, barriers, transient allocator |
| Feature framework | `src/renderer` | `RenderFeature` plugins, `FrameRunner` |
| Built-in scenes | `src/scenes` | The scenes of the tools and tests, by name (`air/scenes/Scenes.h`): test scenes, showcases, scenes of downloaded models |
| Ray tracing | `src/features/raytracing` | The hybrid frame: raster direct light, ray-traced GI and reflections; the path tracer that is its reference (§8) |
| Physics | `src/physics` | Rigid-body world, queries, characters, and the dynamics of vehicles, hulls and wings |
| Audio | `src/audio` | Mixer, WAV files, XAudio2 output |
| Scripts | `src/script` | The Luau machine, the binding of C++ functions, modules with hot reload, jobs, the library `@air`; `check/`: the type checker (§11) |
| Gameplay | `src/gameplay` | A scripted game without a renderer: fixed steps, what scripts call, plays; `tool/`: `aircli script` (§12) |
| Stage | `src/stage` | A scripted game on the screen: its things as movers of a scene, its steps beside the rendering (§12.4) |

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
  `TaskSystem::GetHelpedNs` tells how long a thread has helped so far: a limit on the time of a piece of work leaves
  that out (§11.2).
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
| Shader hot reload | Background file scans and cache validations run one at a time. Task completion hands results to the frame thread. An atomic revision notifies persistent scene pipelines. |
| D3D12 pipeline cache | A device mutex guards lookup and eviction. A mutex per entry serializes creation of the same state. On disk every pipeline is a file of its own, written beside its place and renamed into it: processes share the folder without a lock. |
| Pipelines created with `async` | Each is a Normal task of the current scheduler (`rhi/src/PipelineTasks.h`), so a frame's pipelines compile side by side. `SetPipeline` creates the one it binds where nobody has begun, else it sleeps until the thread that has is done. Meanwhile it helps with no other task, unlike `TaskHandle::Wait`: a creation waits for the driver alone and nobody waits for a thread that waits, so that it cannot deadlock even where every worker records. A device that goes drops what nobody has begun. |
| Scripts | A game's rules run as one task; what they start in the engine (physics, casts, `air.jobs`) spreads over the workers (§11.6). The files of a check, a test run or a set of plays are worked on side by side. |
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
| `script::Vm`, `gameplay::Session` and what belongs to them | One thread at a time; machines and sessions on different threads share nothing they write (§11.6) |
| `Profiler` | Thread-safe; each thread records into its own buffer without a lock or an allocation per scope, `EndFrame` reads behind them |

The locks that remain are off the hot paths, each next to what it guards ("guards ..."):

| Lock | Why it stays |
|---|---|
| D3D12 queue submission (`Queue::mutex`) | `ExecuteCommandLists` and the fence `Signal` must happen in one order per queue; taken once per submission, never while recording |
| `GpuMemoryAllocator` pools, packed small-buffer pools | TLSF allocation at resource creation (load time), a mutex per pool so pools do not contend |
| `HandlePool` structure lock | Destruction and diagnostics iteration (see above); lookups never take it |
| Deferred deletes and frame retirement | D3D12: the consumer side, once per frame (`DeferDelete` itself pushes lock-free); the Null device keeps one lock |
| GPU timestamps, captured commands, residency, device-lost state | Profiling and debugging paths, once per command list or frame |
| Pipeline recipe capture (`gCaptureMutex`) | One active recorder per process. Serializes seen and pending state only during successful pipeline creation, transfer to the writer and recorder handoff. Background merge and atomic publication use a separate per-file process lock. |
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
| D3D12 | ✅ working | Agility SDK 1.722 preview (1.620 retail without `AIR_D3D12_PREVIEW`), SM 6.6 bindless, DXR 1.1 pipelines (1.2 shader execution reordering when available), DXR clustered geometry (§8.22), graphics + async compute queues, per-queue GPU timestamps, debug layer and DRED with `enableValidation`, GPU crash dumps (DirectX dump files, §9.3) |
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
  scope names its `queue`. A frame's scopes are those of the command lists begun between its
  `BeginFrame` and `EndFrame`: what is submitted between frames, as when a scene is loaded, counts to
  none. `frameMs` spans the first to the last timestamp; `busyMs` is the time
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

### 3.5 Shader language: HLSL, not Slang

Every shader is HLSL compiled by DXC. Slang (a shading language with automatic differentiation,
modules and generics, the language of NVIDIA's neural shading samples) was assessed for neural
networks in shaders and is not needed:

- **What neural rendering needs from the language**: matrix x vector products and gradients for
  training. The engine's networks (the clouds' light, §8.19) are trained offline and only evaluated
  in shaders.
- **Third-party code**: NRD and DLSS ship HLSL or binaries.
- **What Slang would cost**: a second compiler beside DXC in the build, hot reload and `air.py
  shaders`; and the CPU twins compile the integrator's `.hlsli` as C++ (`HlslCompat.h`), which
  Slang's generics and interfaces would not.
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
| cornell_box, raytracing | 888 MiB | 186 MiB |
| sponza, raytracing nrd taa (real time) | 2479 MiB | 1382 MiB |
| door, raytracing probegi taa | 1642 MiB | 1188 MiB |
| braziers, raytracing dlss | 1508 MiB | 815 MiB |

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

**The budget beside the other processes (D3D12).** The OS's budget (`QueryVideoMemoryInfo`) stays near the adapter's
size whatever the other processes hold, and does not foresee what happens once the memory they and we use exceeds the
adapter: the OS pages it in and out every frame. On a 12 GB RTX 5070 (11943 MiB local) the budget said 11175 MiB while
a desktop's compositor, browsers and launchers held 2800 - 3700 MiB of the card; Zorah in the maximized editor
(2576 x 1683 at render scale 0.5) used 7130 MiB, cluster pools of 2514 MiB each from 45% of that budget (§8.22), at a
pressure of 0.64, and its ray traced passes ran 8 - 50 times slower (its GI 137 - 177 ms instead of 3.4, the frame
180 - 230 ms). With pools of 2300 MiB each (6700 MiB in all) it did not, nor below, in the same desktop. Reproduced
with a process that holds 2 GiB and touches all of it every 16 ms, as a compositor its surfaces (memory held but not
used the OS pages out once, and nothing slows down): beside it and a desktop of 2.5 GiB, Zorah with those pools took
238 ms a frame (its GI 189 ms). So the D3D12 device caps the budget by the adapter's local memory less what the other
processes hold resident in it (`MemoryBudget::BesideOtherProcesses`): the bytes resident in the adapter's local
segments, every process's, from the kernel's statistics (`D3DKMTQueryStatistics`, what Task Manager shows as dedicated
GPU memory; a microsecond or two a segment, read with the budget once a frame; `D3D12AdapterMemory.cpp`), less the
process's own use. Beside the 2 GiB process Zorah's pools take 1632 MiB each and it uses 5360 MiB: 11.6 ms a frame
(its GI 2.9 ms), at the same level of detail (`lodScale` 1; it needs some 600 - 700 MiB of each pool at the editor's
view); beside a desktop of 3400 MiB they take 1922 MiB each. Memory the others hold but do not use counts as theirs
too (the statistics cannot tell it apart): it costs the pools room they seldom need. Alone on the adapter the budget
is the OS's, as on an adapter sharing system memory (UMA). The pools are sized when a scene is made: a desktop that
takes more later raises the pressure on what is kept for reuse (above), not on the pools. Test:
`GpuMemory_BudgetBesideOtherProcesses`.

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
of `Transfer.h` (`CreateBufferWithData`, readbacks) stay for one-off data such as a feature's tables
at initialization.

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
  name once, and the union of the features' consumed slots is rebuilt only when it changes. Cluster streaming
  (§8.22) keeps its CLAS builds' lists, its groups' CLAS sizes in one array by slot and, in its `RangeAllocator`s,
  the nodes of the free ranges it erased for the next it inserts; the virtual shadow maps make their cache keys in a
  kept vector (with `--profile`, the Zorah flight at 30 m/s allocated 1870 times a frame and 5967 in its busiest
  streaming frames, now 457 and 520; without it 155).
- Formatting text costs allocations: the command stream (`SetCommandCapture`), graph dumps
  (`FrameRunnerDesc::captureGraph`, or `FrameRunner::RequestGraphDump()` for one frame) and the profile
  (`--profile`) are only made when asked for.

Measured (RTX 5070, release, the last 10 of 120 frames at 1920x1080, without `--profile`), general
allocations per frame:

| Scene, features | Before | Now |
|---|---|---|
| cornell_box, raytracing | 153 | 4 |
| sponza, raytracing nrd taa (real time) | 800 | 43 |
| door, raytracing probegi taa | 2093 | 49 |
| braziers, raytracing dlss | 533 | 22 |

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

7. **Submission order**: batches are submitted in declaration order and wait only for earlier
   ones, so no queue ever waits for a fence value that is not submitted yet (the GPU would hang
   there); the Null device reports such a wait (`RenderGraph_NullDeviceReportsWaitsOnUnsubmittedFences`,
   `RenderGraph_HybridScheduleWaitsOnlyForSubmittedWork`).

Under GPU-based validation (`--gpu-validation`) the D3D12 device turns the debug layer's
synchronized command queue validation off. With it, the debug layer waited forever inside
`ExecuteCommandLists` on the hybrid frame's one graphics submission (§8.34, sponza at 960 x 540:
18 passes; every queue wait named a fence value already submitted, and the frame passed with the
hybrid's passes on the compute queue), and validated a frame in minutes that takes seconds without
it. Cross-queue states stay checked by the rules above and the Null device.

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
can post-process an earlier one (e.g. `--features raytracing,example`).

New feature: `python3 tools/air.py new-feature <name>` generates a complete skeleton (including
tests) from `src/features/example`; it builds and runs immediately.

---

## 7. AI Iteration Harness

Goal: after changing a line of code, an AI (or a human) learns **with one command** whether it is
right and, if not, what is wrong, without a GPU and without looking at a screen.

| Tool | Command | Output |
|---|---|---|
| Gate | `python3 tools/air.py check [--full]` | `ok/FAIL` per step, the tail of the output on failure, `--json` summary, exit code. It runs the tests that the change calls for, as `test --changed` does; with `--full` all |
| A change's tests | `python3 tools/air.py test --changed` | What changed since the local `main` (on `main`: since what was pushed) names the suites by `crew.json`'s rules. The suite of a changed module (`src/audio`) runs whole. Of the engine's 840 tests, and of the suites of what stands on the module, run all that take under a second, those whose own lines changed, and of the slow ones, for each file that changed, those that speak most of its lines (`tools/related.py`): 194 of 202 mistakes in a trial. CI runs every test after a push |
| Unit tests | `python3 tools/air.py test [filter]` | Tests for core / rhi / rdg / renderer / every feature, all on the Null backend, and of physics, audio, scripts and gameplay; spread over processes, so that a crash costs one test its result and no other. A test that uses no processor time for two minutes while cores are idle is stopped and named. `out/test-times` of the main checkout holds what each takes, for all worktrees |
| One suite | `python3 tools/air.py test --suite physics\|audio\|script\|gameplay\|engine\|tools [filter]` | The same, building that suite's program only; `tools`: the Python tests of the tools |
| A game's loop | `python tools/project.py check \| try \| play \| run` in its repository | Design data against its schemas, the scripts' types and tests, plays (input as data and what must come of it), what another number would change ([roles.md](roles.md)); seconds, for nothing is compiled |
| A game's scripts | `aircli script check \| test \| play \| bench \| types \| pack` | What the line above is made of, on any folder of scripts (§12.5, [playbook](playbooks/scripting.md)) |
| Render | `python3 tools/air.py run -- render ... --report r.json` | JSON report: per-frame pass / barrier / aliasing stats, feature parameters and status, validation errors, memory leaks after shutdown |
| Command stream | `aircli render --dump-commands` | Every GPU command of a frame (barriers, dispatches, events) with resource names |
| Snapshots | `tests/golden/*.txt` + `air.py golden-update` | Render graph and command stream of reference scenarios; any behaviour change is a reviewable text diff |
| Image comparison | `aircli compare ref.pfm test.pfm --diff d.ppm` | rmse / psnr / max error / differing pixel fraction (JSON) and a diff heatmap |
| Flicker | `aircli flicker image.ppm --map m.ppm` | Of the frames `render --output-frames N` wrote: the pixels and spots that change from frame to frame or slowly, the strongest spots' boxes (JSON) and a map |
| Scaffolding | `air.py new-feature <name>` | New feature skeleton |
| Reach of a change | `air.py impact [FILE...] [--top N]` | How many sources and shaders a header makes the build compile again, and through which headers; the headers that cost most (§10) |
| Conventions | `air.py format` / `tidy` / `layers` / `layout` | Formatting, static analysis (naming + bug patterns), module layering, files where they belong |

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
that what the move changes is told apart from what still converges after the first frame; repeated, one motion
after another, each from where the one before left the camera). Flicker is the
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

## 8. Ray Tracing: the Hybrid Frame and the Path Tracer (Physically Based, Energy Conserving)

Files: `src/features/raytracing/` (shaders in `shaders/`, tests in `tests/`). Registered as the
`raytracing` feature with parameters `spp`, `maxBounces`, `targetSamples`, `accumulate`, `guides`,
`nee`, `lightTreeBounces`, `cloudEvents` (§8.10), `volumeEvents` (§8.12), `volumeMarch` and the other
`volume*` (§8.13), `restir*` (§8.7), `furnace`, `debugView`, `ser` and `debugScale`.

The feature draws the frame. In real time that is the hybrid frame: direct light and the sun's shadows from the
rasterized first surface, GI and reflections by rays. The path tracer is one part of it, its reference, and also what
shades water's pixels, what the debug views show and what runs where the hybrid cannot. Its parts are folders under
`src/` and `shaders/`; an include names the folder, except within it:

| Folder | What | Section |
|---|---|---|
| `frame` | what puts the frame together (below), the feature with its settings, `Frame.Resolve` | §8 |
| `lighting` | the hybrid frame's direct light, ReSTIR | §8.7, §8.34 |
| `indirect` | traced GI and reflections, the world radiance cache (the grass asks it too), mirrors, the glass layer | §8.35 |
| `water` | the sea, still and running water, the coast | §8.36, §8.37 |
| `paths` (shaders) | the path tracer's kernels | §8.1 - §8.6 |
| `reference` (C++) | the path tracer on the CPU, which the GPU's is tested against | §8.3 |

The feature was called `pathtracer`; command lines and settings that say so still work
(`renderer::CurrentFeatureName`), while reports say `raytracing`. A pass is named after its technique (`Hybrid.*`,
`Indirect.*`, `ReSTIRDI.*`, `Water.*`, `Fog.*`); `PathTracer.*` are the paths' kernels alone.

What several of them use is the renderer's: the rasterized first surface (`PrimaryRaster.h`, §8.23), the raster grass
(`Grass.h`, §8.31), the shading code (`air/renderer/shader/`: the integrator with what it knows of water, glass, grass
and volumes, the BSDF, the camera, sampling, the access to the scene and its cutouts, the frame's data in
`RaytracerShared.h`, the lookups of the sun's maps), the virtual shadow maps (`VirtualShadowMaps.h`, §8.32), the
real-time clouds (`CloudMarcher.h`, §8.19), the fog's froxels (`FroxelFog.h`, §8.38) and the volumes' ray march
(`VolumeMarcher.h`, §8.13).

`Raytracer::AddPasses` puts a frame together from functions that hand a `Raytracer::Frame` on (`RaytracerFrame.h`).
Their order is in `Raytracer.cpp`; what they do is in four files:

- `RaytracerPlan.cpp`, the plan: `FramePlan` holds what more than one pass must agree on, decided once from the
  settings, the scene and what the device can: which passes light the first surface, which medium is tracked or
  marched, how water is shown. A new pass adds its decision here instead of asking the settings in several places.
- `RaytracerFrameData.cpp`, the frame's data: `gpu::FrameData`, what all its shaders are told: camera, sky, clouds,
  fog, jitter, flags, ripples.
- `HybridPasses.cpp`: the rasterized first surface with its grass and the sun's maps, the hybrid's direct light, the
  traced GI and reflections, the panes. The raster runs before the frame's data is uploaded, which its passes add to.
- `RaytracerPasses.cpp`: the targets, the kernel, water's passes, ReSTIR, the volumes' march, the fog,
  `Frame.Resolve`.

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
- Built-in scenes (`MakeBuiltinScene`, `--scene NAME`), all procedural and deterministic (fixed-seed PCG, no
  assets). The scene lists (`SceneNames`: the editor's, `aircli scenes`) offer `cornell_box` of them and the
  showcases of the large worlds and the sea: `prop_world` (§8.29), `terrain_vista` (§8.30), `forest`,
  `terrain_forest`, `grassland` (§8.31), `ocean`, `coast` (§8.36); the others are test scenes (`IsTestScene`), the
  fixtures of tests and checks, loaded by name only:

  | Scene | Content | What it tests |
  |---|---|---|
  | `cornell_box` | the 2 m box, 3000 nit panel, tall box, gold sphere | default; GPU vs CPU reference |
  | `furnace` | spheres of roughness 0..1 in a uniform environment | energy conservation (`furnace=1`) |
  | `veach_mis` | 4 glossy plates, 4 spherical lights of equal power, r = 3 cm..90 cm | MIS: NEE and BSDF sampling each fail somewhere |
  | `many_lights` | hall with 66 panels + 300 LEDs, radiance over 2 orders of magnitude | light selection (baseline for many-light sampling) |
  | `sunset` | a plain, two spheres and five pillars under a sun 4 degrees high | the physical sky (§8.9), long shadows |
  | `cumulus` | a 4 km meadow, a farmstead and trees under fair-weather cumulus | volumetric clouds (§8.10): their light, shadows, cost |
  | `smoke` | smoke rising from a brazier in a walled yard, the low sun behind it | volumes (§8.12): scattering, NEE in a medium, its shadow |
  | `braziers` | three overlapping plumes over braziers at dusk, a lantern among them | several volumes and light groups near them (§8.13) |
  | `textured` | a courtyard corner of tiles, bricks and riveted metal plates in the afternoon sun | material textures and normal maps (§8.15) |
  | `coated` | the courtyard with clear coats: red car paint, blue lacquer, amber-lacquered tiles, coated plates | clear coats (§8.17) |
  | `subsurface` | marble, jade, skin and wax balls and a thin jade slab against a low sun behind them | subsurface scattering: light carried beneath surfaces, through thin parts and from lit backs (§8.20) |
  | `terrain`, `terrain_vista` | an 8 x 8 km procedural world, a mountain range eroded by rivers with plains and a wide valley around it, in the afternoon sun: seen from a slope across the valley and from high above the plains | terrain from heightfields (§8.30): clusters made at run time, height pages streamed, the virtual texture |
  | `terrain_patch`, `terrain_patch_mesh` | 512 x 512 m of that world, plain grey, as terrain and as a plain mesh of the same samples | the terrain's surface against a plain mesh (§8.30) |

  Daylight scenes use the physical sky (§8.9), whose sun has the real angular radius and
  luminance, so they use daylight exposure (EV100 14..15; 11.5 for the low sun of `sunset`).
- File scenes (§8.18; `MakeScene` and `SceneNames` cover both kinds), made from model files that
  `python3 tools/air.py fetch-scenes` downloads into `.deps/scenes`:

  | Scene | Content | What it tests |
  |---|---|---|
  | `picapica` | SEED's PICA PICA assets: a toy factory of plastic machines, pallets, books and seven robots around the mini diorama, on a table in the afternoon sun (886k triangles, 592 instances) | real assets, many small parts and materials, decals (cutouts), emissive LEDs, a clear coat |
  | `sponza` | the Sponza atrium under the sky through its open roof (262k triangles, 25 texture sets) | textures and normal maps at scale, cutout foliage, indirect light in arcades |
  | `zorah` | NVIDIA's Zorah: a palace courtyard with gardens and the mountains around it, under its demo's sun 45 degrees high (1.63 billion triangles, 18.9 billion instanced, 16,917 instances; geometry only: materials made from their names after the demo's renders, still water rippled by a breeze in its ponds and fountains, hazy air) | clustered geometry (§8.22): levels of detail, streaming, cluster BLAS and TLAS builds whenever the cut changes |
  | `zorah_courtyard` | the same without the mountains (its authors' advice for measuring ray tracing) | the courtyard's own cost |
  | `landscape` | Laubwerk's Landscape: a meadow between woods with a pond, a brook that runs through a lake, a stone path and a dock, in the afternoon (17 million triangles in its models; its 177 trees, shrubs, nettles and reeds clustered meshes, its meadow the raster grass in place of the 27,479 modelled patches of the file, its brook solved from the ground's own bed) | an engine's vegetation and water together in somebody else's scene: trees whose leaves nobody marked (§8.31), plants that sway, the sward among stones and along a bank, running water (§8.43) |
- Scenes removed in December 2026: the built-in `material_grid`, `sphere_field`, `door`, `terrain` (a mesh: the
  name is §8.30's now) and `car_paint`, the file scenes `helmets` and `harbor` (built in Blender by a script, §8.25). The measurements
  taken on them in this document stay as the record of the decisions they informed; git history keeps the
  scenes.

### 8.2 Integrator

The integrator is written once in `air/renderer/shader/Integrator.hlsli` and `Bsdf.hlsli` and compiled
both as HLSL and as C++ through `air/renderer/shader/HlslCompat.h` (see coding standards §8). The
GPU path tracer and the CPU reference renderer therefore run the same code; only the hooks
(`TraceClosest`, `TraceVisible`, `LoadInstance`, `LoadMaterial`, `LoadLight`, `BsdfLutLoad`, ...)
differ.

- **BSDF**: GGX with height-correlated Smith G2, sampled with visible normals (spherical caps).
  Kulla-Conty multiple scattering restores the energy lost by single-scatter microfacets; the
  dielectric is a GGX coat (F0 = 0.04) over a Lambert base that receives exactly the energy the coat
  did not reflect. A white material reflects 100% at every roughness and angle (white furnace).
  The albedo tables are built on the CPU at startup (`GetBsdfLut`) and uploaded once. A dielectric may keep
  only part of its specular reflection (`Material::specular`, 1 by default; `MaterialData::specularCut`, its
  complement, so that a material left zeroed keeps it all): its lobes scale by the share kept, and so do E_s and
  its average in the layering, so the Lambert base takes what they no longer reflect and a white material still
  reflects all (`Bsdf_SpecularShareKeepsTheEnergy`); at 0 it is Lambert's. The forest pack's leaves keep none
  (its `leafSpecularity`, §8.42).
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
- **Random numbers** (`Sampling.hlsli`): a pixel's sequence starts from a hash of its position and the frame (`Pcg`,
  Jarzynski and Olano's PCG hash, 2020), and `Rand` steps it as PCG32 does (O'Neill 2014): the state by the LCG, whose
  one cycle holds every 32-bit state, the number the hash's output of that step. The state was once the previous
  number's hash, a random permutation's cycles, some of them short: a seed of `ocean`'s white furnace came back after 21
  numbers, the walk it drew in the sea repeated every 7 events, and the coloured medium's weights grew until they
  overflowed (one non-finite pixel in 512 frames; `Sampling_RandomNumbersFollowOneCycle`).
- **Path regularization** (`raytracing.regularize`, `regularizeShare`; `Regularize`; Kaplanyan and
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
  by hit instance, the hit is read from the object without a closest-hit call; `raytracing.ser=1` on
  GPUs that reorder, `DeviceCaps::shaderExecutionReordering`) and `PathTracerGi.hlsl`
  (`AIR_PT_RESTIR_GI`: records ReSTIR GI's candidates, §8.8; compiled apart because that state
  halves the plain kernel's speed). `PathTracerVolume.hlsl` (`AIR_PT_VOLUME`) tracks the
  scene's volume (§8.12) and runs instead of the plain kernel while there is one;
  `PathTracerVolumeShadows.hlsl` (`AIR_PT_VOLUME_SHADOWS`) lights surfaces through the real-time
  volumes' moment shadow maps instead, when they are marched (§8.13). `PathTracerParticles.hlsl`
  (`AIR_PT_PARTICLE_SHADE`) runs while particles shade the sun (§8.44).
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

`raytracing.debugView` selects what `Resolve` writes: 0 lit, 1 normals, 2 base color,
3 roughness, 4 metallic, 5 first-hit distance, 6 intersection count heatmap (Turbo colormap),
7 path length heatmap, 8 direct light only, 9 indirect light only (the global illumination, before
denoising; `nrd.view=1` shows it denoised, §8.14), for the real-time volumes (§8.13) 11 their march's steps, 12 its
adaptive sampling rate and 13 the volumes per ray (10 and 14 are unused), and 15 the light `probegi` must add to a frame whose GI it renders (the
radiance less the first surface's direct light and emission, plus the sky the first bounce sees: its
reference, §8.21). 16 and 17 split that light by the first surface's lobes as if they were white, without
the air in front: 16 the diffuse lobe's light divided by the diffuse albedo (the irradiance / pi; 0
without a diffuse lobe, e.g. on metals), 17 the specular lobes' divided by their albedo (the guides'
split sum), `probegi.view=2` / `3`'s references. 18 - 20 show the clustered meshes (§8.22) at the first hit,
lit by a fixed light: 18 each cluster in a colour of its own, 19 the level of detail each comes from (its
group's depth in the DAG, `ClusterSlotData::counts`: blue the original triangles through cyan, green and yellow
to red eight levels coarser), 20 each triangle in a colour of its own (any mesh: the density on screen); other
meshes are grey in 18 and 19. 21 shows the sun's virtual shadow pages (§8.32); 22 counts the alpha tests of the
camera ray and of a ray from its first hit to the sun (divided by `debugScale`, raw: what opacity micromaps leave to
the shaders, §8.31). In real time a view of the surfaces (all but 0, 8 - 10 and 15 - 17) is rendered
without the frames' sub-pixel jitter: DLSS and TAA let such views pass, and jittered, their edges shook (the
cluster and triangle views changed 8-14% of their pixels from frame to frame with the camera still, none
since). The path splits what it found beyond the first vertex
by the share of the BSDF sample's weight its diffuse lobe gave (as the denoisers' signals do), less what
that sample reached directly of the emitters and the sun; ReSTIR, which does not
split by lobe, stays off in both views. In the white furnace both are 0.18 (cornell_box: medians 0.177,
like view 15's). In real time with a denoiser of the signals (nrd) the views are denoised: the signals then
carry these two lights instead of the lit view's, the path tracer sets `slots::kSignalView` (1 diffuse, 2
specular) and NRD's composite shows that signal alone, denoised, before its albedo (`NRD.Composite`'s
views 2 / 3); accumulating, they converge to the reference themselves. The editor lists the views in two
menus: those of the surfaces and volumes any renderer could show (normals, base color, roughness, metallic,
depth, the volume march's) and the path tracer's own (intersections, bounces, direct / indirect light, the
external GI and its lobes). `debugScale` scales the distance and heatmap views. `furnace=1` turns every
material white and every emitter off with a uniform environment, so any visible structure is an
energy error.

### 8.5 Feature chain and the blackboard

Features run in three stages (`RenderFeature::GetStage()`), and within a stage in the order they
were added:

| Stage | Resolution | Writes | Features |
|---|---|---|---|
| `Scene` | render (`FrameContext::renderWidth/Height`) | `FrameContext::sceneColor` | raytracing, probegi, nrd |
| `Upscale` | render -> output | `FrameContext::output`, sets `outputWritten` | dlss, taa |
| `Post` | output (`FrameContext::width/height`) | `FrameContext::output` in place | exposure, tonemap, example |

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
| `kDiffuseAlbedo`, `kSpecularAlbedo` | raytracing (`guides=1`) | First-hit directional albedos of the BSDF's diffuse and other lobes (`GuideAlbedos`) |
| `kNormalRoughness` | raytracing | World normal + roughness |
| `kViewDepth` | raytracing | Distance along the view axis in metres |
| `kMotionVectors` | raytracing | Previous minus current position, in pixels |
| `kColorBeforeTransparency` | raytracing (real-time volumes, §8.13) | The frame resolved without the volumes over it; consuming it marks a denoiser of the whole frame |
| `kDiffuseSignal`, `kSpecularSignal` | raytracing (real time, lit view) | The first surface's reflected indirect light per lobe, a = its reflected ray's length (§8.14) |
| `kSpecularHitDistance` | raytracing (real time, lit view; turns the signals on) | The first surface's specular ray's length (R16F, metres: the specular signal's a), by which a denoiser of the whole frame moves the reflections' history |
| `kSurfaceTransmittance` | raytracing (real-time volumes) | What the volumes leave of the surfaces' light (absent: 1) |
| `kRealTime` | raytracing | The frame holds its own jittered samples only (not accumulated) |
| `kJitterX/Y`, `kHistoryReset` | raytracing | Sub-pixel jitter; history is invalid this frame |
| `kOutputIsDisplay` | raytracing, exposure (`view=2`) | Output is a display-referred debug view: do not tonemap or denoise |
| `kExternalGi` | (consumed by probegi) | Another feature renders the indirect light: the path tracer stops after the first surface's direct light and leaves the sky to it (§8.21) |
| `kEmission` | raytracing (when consumed) | The first surface's emission, which a GI's reflected-light history must not count |
| `kExposure`, `kFurnace` | raytracing | Radiance -> `sceneColor` factor; the white furnace is on |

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
  tells transparent layers from the surfaces behind them (§8.13). It consumes `kSpecularHitDistance`
  (`dlss.hitDistance`, on), RR's specular hit distance: with the matrices it already takes, RR moves the
  reflections' history as the mirror images move; without it they move with their surfaces. A camera strafing
  low over Zorah's still pond (1.5 cm a frame, turning, at the maximized editor's 2794 x 1479 from half of it)
  left 18.0 transient bright dots a frame on the water without it (brighter than all of their ring 2 pixels out
  by 20 levels, gone the frames before and after) and 13.0 with it, in calm air; in the scene's breeze 13.6 with
  it, fewer under the breeze's ripples (§8.37 has their counts). The path tracer writes it for the consumer (the
  specular signal's a, so the signals run): 0.06 ms a frame there (the signals 0.045, RR 0.02).
- GPU timings are only meaningful when the GPU has VRAM to spare: with other processes (graphics
  debuggers, IDEs) holding most of it, WDDM pages resources to system memory and every pass slows
  down by an order of magnitude. Check `vramUsageBytes` / `vramBudgetBytes` in the report and the
  per-process usage before trusting a profile.
- **exposure** (§8.27): eye adaptation (the exposure metered from the output and followed over time) and
  local exposure (bright and dark regions moved towards middle grey), in place before tonemap.
- **tonemap**: the camera's exposure is applied by the path tracer (exposure, before tonemap, exposes the
  frame anew); tonemap maps HDR to display with `clamp`,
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
- **Where**: `raytracing.lightTreeBounces=N` uses the tree at the first N path vertices and the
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
`raytracing.restirDi` (and `restirGi`, §8.8): 0 off, 1 (default) only when frames do not accumulate
(`accumulate=0`, the real-time path under a denoiser), 2 always (to check it is unbiased by
accumulating). Files: `shaders/lighting/ReSTIRDI.hlsli` (the DI math), `shaders/lighting/ReSTIRCommon.hlsli` (shared
with GI: receivers, neighbours, push constants), `ReSTIRDIInitial/Temporal/Spatial.hlsl`,
`shaders/lighting/ReSTIRShared.h`, `src/lighting/ReSTIR.h/.cpp` (buffers and passes of both).

- **Split with the path tracer**: with `kFlagReSTIR`, `PathTracer.Trace` leaves out the direct light
  from emissive triangles at the first surface (no NEE there, and no emission found by its BSDF
  sample), and writes the first sample's hit (`PrimaryHit`: instance, primitive, barycentrics,
  distance, the shading normal and the material after its textures in float16). The passes rebuild
  the surface's geometry from it with the integrator's own `LoadSurface` and take its normal and
  material as stored, so they shade exactly what the path tracer did without reading textures again.
  They add the result (times the samples per pixel) to the accumulation before `Frame.Resolve`. The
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
  without a hit keep empty reservoirs. Draws past the image's edges are mirrored into it
  (`NextNeighbour`): pixels near an edge otherwise lost up to half of their neighbours and were the
  noisiest (with ReSTIR GI's disocclusion test below, Zorah's outer 60 pixels flickered 4.5% less under
  DLSS).
- **History**: primary hits and final reservoirs are double-buffered by frame parity (`ReSTIR` owns
  them; they exist only once ReSTIR has been used). A scene or setting change, or a frame without
  ReSTIR, starts without history; a camera move does not (the reprojection handles it).
- **Limits**: lights must not move between frames (samples are reused as light-list points); light
  indices have 24 bits. Reuse is per-pixel only: large disocclusions recover over a few
  frames (the disocclusion boost helps); stochastic pairwise MIS over screen-space cells (Hedstrom et
  al. 2026) is the known fix.

Validation (`aircli render --set raytracing.debugView=8` isolates the direct light):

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

`raytracing.restirGi` (same modes as `restirDi`) resamples the indirect light at each pixel's first
surface, all paths of two or more bounces, across pixels and frames (Ouyang et al. 2021), in the
path-space form of ReSTIR PT (Lin et al. 2022) with the reconnection shift always at the second
vertex x2. Files: `shaders/lighting/ReSTIRGI.hlsli`, `ReSTIRGITemporal/Spatial.hlsl`, the `GiPath` part of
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
- **Disocclusions, not facets** (`FindPreviousPixel`): the spatial pass takes `restirDisocclusion` (8)
  neighbours where a pixel has no history. On geometry finer than a pixel (Zorah's carvings, foliage)
  the jittered camera puts another facet into the reprojected pixel every frame, and in a still view a
  seventh of Zorah's rough pixels failed `SimilarSurface` there on the normal. Counted as
  disocclusions, they took 8 neighbours, scattered so that nearly every 8 x 4 wave of the spatial pass
  waited for them: 6.1 of the frame's 23.9 ms at 2576 x 1683 (DLSS Performance). The temporal pass
  also looks at the 8 pixels around the reprojected one: where one of them shows a similar surface,
  the pixel starts over with a fresh sample, but with `restirSpatial` neighbours (`kGiSeenBefore` in
  its reservoir). 1.3% of the rough pixels stay disoccluded, and the spatial pass takes 3.7 ms. The
  frame takes 21.5 ms still and 20.9 ms moving, against 22.9 ms moving before. Reusing the history
  found around the pixel instead was as fast, and the raw frames were as noisy, but the image
  flickered more under DLSS Ray Reconstruction: the temporal standard deviation of 32 displayed
  frames rose 4 - 11%. Another facet's sample kept for frames is correlated noise the denoiser holds.
  With fresh samples it is 1.4% below the old one (1332 x 847, DLSS Quality, the editor's chain).
  Accumulated (`restirGi=2`, 4096 frames, 480 x 300), Zorah's mean stays within 0.04% of plain
  paths', and every block of an 8 x 6 grid within 0.5%.
- **Passes**, sharing DI's receivers, neighbour choice and visibility handling (a reservoir only
  holds samples whose x2 its surface sees; MIS weights trace the other surfaces' visibility with
  `restirUnbiased`):

  | Pass | Inputs | What it does | Shadow rays |
  |---|---|---|---|
  | `ReSTIRGI.Temporal` | initial reservoirs, last frame's hits and history | generalized balance heuristic with the reprojected pixel, last frame's confidence capped at `restirGiHistory`; a similar surface only around that pixel: a fresh sample, no disocclusion | 1 + 1 |
  | `ReSTIRGI.Spatial` | temporal reservoirs | defensive pairwise MIS with `restirSpatial` neighbours (`restirDisocclusion` at disocclusions); shades every candidate by its resampling weight; history | k + k |

Validation (`--set raytracing.debugView=9` isolates the indirect light):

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
  sky changes and `Scene` uploads it into its ring. The GPU kernels and CPU reference
  share `SkyLookup.hlsli`. Eight 64 x 80 RGB float tables (480 KiB total) follow
  the base table at heights of 125, 500, 1125, 2000, 3125, 4500, 6125 and 8000 m.
  They reuse the spectral model and sample the full range of elevations at each
  height. Camera rays interpolate adjacent layers at their true view direction.
  Heights above 8000 m use the last layer.
- **The sun is a disc light**: every path vertex samples a direction uniformly within the disc
  (next event estimation, one shadow ray), weighted by the power heuristic against BSDF samples
  that reach the disc, exactly like the emissive triangles. The sky itself is only reached by BSDF
  sampling. ReSTIR DI keeps resampling the triangles only; in ReSTIR GI the sun's NEE at x2 is one
  more NEE candidate (streamed with the triangle's), and a continuation that escapes into the disc
  keeps the sun as its MIS-weighted emission. The furnace replaces the sky with a uniform white one
  and switches the sun off.
- **Aerial perspective**: the same ray march, stopped at 32 distances (quadratically spaced up to
  100 km, the first at 104 m), fills three 32 x 64 x 32 RGBA16F tables over the sky table's
  directions: the light the air scatters towards the viewer over that distance, the part of it
  scattered more than once (the light of the sky the air scatters again: the march's multiple
  scattering term), and its transmittance (spectral, turned into RGB as the factor by which it
  changes sunlight's colour). Closer than the first slice the light and the extinction grow in
  proportion to the distance (read between slices spaced by the distance's square root, 10 m of air
  had 3.2 times its light, 1 m 10 times). What a camera ray sees on its surface becomes
  `inscatter + transmittance * radiance` (`AddAerialPerspective`; ReSTIR's light at that surface gets
  the same transmittance), and so does everything a ray sees on the clouds (§8.10); the sky table
  includes the air already. Segments between surfaces of the scene are taken as clear. The GPU
  samples the tables with hardware filtering (linear clamp), the CPU reference emulates it
  (half-float texels, 8-bit weights).
- **Where the air is lit** (`raytracing.airShadows`, on; `aircli reference --air-shadows 0|1`): the
  tables take every point of the air as seeing the sun and the sky, so a sealed room glowed with the
  air's light, and eye adaptation brought it out (a fog in a hollow of sponza's wall, a haze in its
  arcades). The light splits into the sun's, scattered once (the whole less the multiple part), and
  the sky's (the multiple part), and each counts where its light reaches (`LitAerialPerspective`):
  a point along the camera ray, drawn as the air in front of it lets the light through (density
  exp(-tau t / d) over the segment's length d, tau its mean optical depth), traces a ray to a point
  of the sun's disc (through the clouds' and the real-time volumes' shadows, as a surface's sun) and
  one to the sky (cosine-distributed about the zenith); the air's light is `sun * V_sun + sky *
  V_sky`. Unbiased for the segment's mean visibilities if the air along it is uniform, exact where
  either is everywhere 0 or 1: open air keeps the tables' light bit for bit, a sealed room has none.
  The kernel's camera rays (both kernels, the water kernel's too, and through it the CPU reference)
  take it. The other segments of the paths have no air; the air the volume march lays in front of
  its volumes (§8.13) and the clouds' (the layer, the walked clouds: kilometres of open air, §8.10,
  §8.19) keep the tables' light. A frame of the hybrid's own (§8.34) leaves the air out of its
  surfaces' pass and adds it with the sun's light, its rays traced in cells (below, §8.34). The
  passes that take the air out of the frame's light again (the reflections' screen hits, §8.35;
  probegi's surfaces, §8.21) read what was added: `Frame.AirLight` (`slots::kAirLight`, exposed;
  a of 0, the water kernel's pixels in a frame of the hybrid's own: the tables' light).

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
- `Sky_AerialLightSplitsIntoTheSunsAndTheSkys`: the sun's and the sky's parts are not negative and
  add up to the whole (the sky's share over a set of views: 40% with the sun 60 degrees high, where
  the views across the sunlight see Rayleigh's weakest single scattering, 6% at 5 degrees); below the
  first slice the light and the extinction grow in proportion to the distance.
- `Integrator_AirInASealedRoomIsDark` / `Integrator_OpenAirKeepsTheTablesLight`: under a physical sky
  a closed black room is black where the air is lit (its air glows without), and open air over a
  black ground keeps the tables' light bit for bit.
- The air where it is lit, in the editor's chain (`raytracing,dlss,exposure,tonemap`, the hybrid's own
  frame, 1920 x 1080 at render scale 0.667, 120 frames): the hollow in sponza's wall (`--camera
  -7.908,8.553,6.943,2.088,8.286,7.002,57.3`), where eye adaptation brought out a blue fog, is black
  (the CPU reference: 0 in every pixel, against the fog's 0.0006 without); in sponza's side aisle
  (`--camera 0,1.7,-4.8,-10,1.9,-4.8,75`) the veil over the shade goes (its thirds 7 - 15% darker in
  linear values, though eye adaptation opened 0.24 stops); from sponza's own camera the shaded far end
  is 21% darker, the arcades 1 - 2%; terrain_forest 0.6% darker (1.3% in the middle third, under the
  canopies). Open air does not change: the mean of 32 real-time frames (960 x 540, the path tracer's
  output) on sunset -0.001%, terrain_vista -0.04%, coast +0.015% (against the tables' light before
  the near field's correction, too).
- GPU against the CPU reference on sponza under a low sun (`--sun 12,215`, 960 x 540, 256 samples per
  pixel on the CPU, 1024 accumulated frames on the GPU): the means differ by 0.08% (by 0.10% with
  `airShadows=0`); lighting the air where it is lit takes 3.37% of the image's light on the CPU, 3.35%
  on the GPU, and in the mean of 32 real-time frames 3.38% in the kernel's and 3.43% in the hybrid's
  own (§8.34), which lie 1.0% and 2.5% below the reference with the air lit or not (their indirect
  light under a low sun; the hybrid's 2.3% below its reference before the air was lit).
- GPU against the CPU reference on `terrain` (160x90): the means differ by 0.023%, by 0.024% with
  ReSTIR DI and GI accumulated.
- Not modelled yet: the air's light varying along a segment beyond the sun's and the sky's
  visibility (the scattering and the sunlight's transmittance are taken as uniform over it, the
  point drawn by its mean optical depth); the real-time volumes' shadows in the air of a frame of the
  hybrid's own; a viewer far above the scene's altitude (the tables are computed for that altitude);
  the sun's limb darkening.

### 8.10 Volumetric clouds

`SceneDesc::clouds` (`renderer/Clouds.h`) adds a layer of cumulus above the scene: the heights of
its base and tops, coverage, extinction at density 1, the droplets' effective diameter and
single-scattering albedo, a shape scale, a seed, the wind (speed and heading) and the high cirrus
above (coverage, altitude, optical depth). `cumulus` uses it;
`aircli render|reference --clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING[,TOWERING]]]]` adds it to any scene (0
removes it; it switches on the physical sky, whose sun lights the clouds; the wind in m/s, heading in
degrees from +x towards +z, the share of the largest clouds that grow into congestus;
`--cirrus COVERAGE[,ALTITUDE[,DEPTH]]` sets the cirrus over them), and
the editor's Scene panel edits it. The editor gives every scene under the physical sky that has none its
default clouds (`EditorOptions::defaultClouds`; `aireditor --no-clouds` leaves them out), the layer lifted
200 m over the scene around its camera where that stands above its base (`HighestPointNear`, within 2 km:
meshes by their vertices, the terrain by its heights, clustered instances by their boxes where those are no
wider than the circle); a backdrop further out reaches into the layer, as real mountains do. (Lifted over
everything, Zorah's clouds stood at 14 - 19 km above its mountains of up to 13.8 km: scattered puffs, the
same size all over the sky.) The furnace and scenes lit otherwise keep their skies.

- **Density** (`src/renderer/src/Clouds.cpp`), procedural, baked on the CPU into two 8-bit 3D
  textures when the clouds change:
  - the base, 1024 x 1024 texels over a 25.6 km tile that repeats horizontally (too far away to show
    from the ground) and slices of 25 m in height up to 2 km above the base, where every cumulus but congestus ends,
    thicker above (by 2 cm a metre: 85 m at 5 km; texel `s(y) = L / a + ln(1 + b (y - L) / a) / b` above L = 2 km,
    `CloudSlice`): the default layer of 1.5 - 6.5 km takes 142 slices (151 MB) instead of 200, and fair-weather
    clouds come out the same: a field of single clouds, made after photographs of
    fair-weather cumulus over flat land and water (level bases, domes of cauliflower lobes, many small
    clouds and few large ones gathered into fields with clear sky between, a dense bank towards the
    horizon). Candidates lie on jittered grids of 12, 24, 48 and 96 cells across the tile (radii of
    480 - 950 m down to 55 - 120 m, log-uniform), each ranked by a random number less a regional field of
    gradient noise (12.8 to 3.2 km: moist and dry regions), the smaller scales a little later (fields of a
    few large clouds, the smallest between), and are taken in that order until their footprints' discs
    cover 85% of the requested fraction of the tile (their soft edges and the shear's lean add the rest). A cloud is
    built as real cumulus are seen to be built (Bouthors and Neyret 2004: bubbles on bubbles): a heap of 3 - 7 turrets
    (thermals side by side, more on larger clouds) on a flat base at the condensation level, the tallest near its
    middle, the others lower and narrower further out, each bulging to its radius a quarter of the way up and rounding
    into a dome; 10 - 14 bubbles sit half out of each turret, evenly over its flank and top (smaller towards the top),
    and every bubble bears 5 - 8 smaller ones, 0.38 - 0.52 of its radius, half out of it, leaned up and a little
    outwards, down to 28 m (at most 1200 parts a cloud). The texels hold the distance into the union of the parts
    (40 m outside to 360 m inside), cut flat at the base, so that the filter keeps round outlines between texels. Its
    height to width follows a field of cloud types (gradient noise of 12.8 and 3.2 km): humilis (0.35, flat heaps)
    through mediocris (0.7) to heaps as tall as wide (1.1; up to 1.75 the bank towards the horizon stood as a row
    of pillars). The parts lean with the wind's shear (500 m over the heaps' height, 2 km or the layer's if thinner,
    downwind, 150 m across; half as much a metre above it, where the towers would otherwise lean over like the
    photographs' few sheared ones, all of them); liquid water grows with height above the base. Against photographs
    of humilis, mediocris and congestus: a body of one dome
    with lobes on it looked like a flying saucer from below, the smaller clouds most; turrets carved by billowy
    cellular noise (cells of 400 to 100 m, swirled by curl noise) made cotton without outlines; bubbles gathered on the
    turrets' tops made mushrooms (real cumulus are widest low down, their flanks as bubbly as their tops). The first
    generator thresholded a weather field of noise (cells of 3.2 to 0.8 km, cloud types after Schneider 2015, 2017) at
    its 1 - coverage quantile, over texels of 50 m: its clouds came out as flat, stretched sheets with smooth outlines,
    the sky of the reference photographs' cumulus fields nowhere.
  - congestus (`Clouds::towering`, 0.3 of the largest; `cumulus` keeps 0, fair weather): of the candidates of the
    coarsest grid, those where the cloud type's field (plus noise) is most convective grow into towering cumulus.
    Their footprint is 1.8 times as wide (1.7 - 3.4 km across), their heap of 5 - 7 turrets at most 1.1 km high, and
    on it rise a column, its tallest turret (0.7 - 0.85 of the footprint's radius), 1.7 - 3 times the footprint's
    radius and 2.2 - 4.8 km over the base (as high as the layer lets it), and 1 - 2 lower, narrower ones beside it
    (0.46 - 0.83 of its height before shaping). A column has 5 - 7 thermals (6 - 8 at sea). One reaches the top
    and a companion reaches 78 - 97% of the rise. The remaining plumes reach 14 - 81%,
    the shorter ones spreading farther out. Each thermal is a stack of spheres about its
    radius apart. Their bubbles bear 4 - 6 smaller ones of 0.32 - 0.46 their radius
    (up to 12000 parts a congestus). Against 40 photographs of congestus: a single stack on every large cloud made
    fingers and sausages, too many and too thin; a narrow column under a wide head made a mushroom; the heaps' full
    bubbles on bubbles on the columns made froth; columns of 0.6 - 0.75 of a footprint 1.5 times as wide, 2 - 3.5
    times its radius tall, stood as pillars beside the photographs' broad heads. The photographs' towers are few,
    about as tall as wide to twice as tall, broad (thermals side by side) and rounded into domes, and their flanks
    are smoother than their heads.
  - In tall banks, a curved cleft follows the join between two updrafts. It can let light
    through a narrow shoulder. `ShapeClouds` lifts the condensation level with local humidity.
    In both cumulus profiles smaller eddies erode the cleft and pull strands off the boundary.
    The dense cores resist this erosion. Baking it before computing majorants keeps the gaps
    consistent in the camera view, shadows and path tracing. The separate stratocumulus
    profile uses a broken deck driven by a moisture field.
  - Before clipping a cumulus part to its distance field, `BakeCloudRim` bends a cellular
    pattern with three periodic value-noise fields. A finer octave follows those bends.
    The shared 128³ R8 tile occupies 2 MiB during the CPU bake. The displacement fades
    towards the core and the condensation level and is capped by each part's radius.
    Shallow maritime streets limit outward growth to preserve the gaps between rows.
    The renderer still uploads just the original base and detail textures.
  - The moving fringe uses a 128³ cellular texture shared across profiles for a given seed.
    Cumulus fits 37 periods across the tile, maritime cumulus 43 and stratocumulus 39.
    Their erosion strengths are 0.45, 0.37 and 0.38, and their density multipliers after
    erosion are 6.5, 4.6 and 3.2 respectively. Density is clamped to one.
  - majorants, one per 8 x 4 x 8 base texels (200 x 100 x 200 m) plus the texels around them that
    trilinear filtering reaches. They bound the density everywhere because the erosion only lowers it and the
    sharpening is monotonic.
- **Cirrus** (`CirrusOpticalDepth` in `CloudLookup.hlsli`): high clouds of ice crystals, a sheet at
  9 km by default (above the layer's tops), too thin to march through: a ray crosses it once and
  scatters there with probability 1 - exp(-tau / mu) (its vertical optical depth over the cosine at
  which the ray crosses it, at least 0.05), with the clouds' phase function and albedo (ice crystals
  scatter forward like droplets; their halos are not modelled); the transmittance through it is
  exp(-tau / mu), exact. For rays starting above the sheet, `CloudCollision` tests it up to the
  nearest volume collision or surface, so a foreground wisp can obscure either one.
  Its optical depth (up to 1 by default) is procedural, so nothing is baked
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
- **Transport** (`EscapeRadiance` in `Integrator.hlsli`): every ray that leaves the geometry, and one
  that reaches above the cloud base before its surface (from a camera above it, or to a mountain reaching
  into the layer: the altitude along a ray is convex, so the higher of its two ends tells), walks through
  the clouds by delta tracking, up to its surface. At each scattering event the sun is sampled by next event
  estimation, its transmittance by ratio tracking (Russian roulette below 0.1), and weighted by the
  power heuristic against phase sampling, which continues the walk. A walk that leaves the layer
  gets the sky table's radiance; below the horizon that is the planet's sunlit ground: light that
  the scene's own geometry reflects back up into the clouds is not traced, and a walk ignores the
  surfaces (light it scatters around a mountain inside a cloud passes through the mountain). The sun's
  NEE at a surface is dimmed by the clouds' transmittance, which casts their shadows. `raytracing.cloudEvents`
  (256) caps the scattering events of a walk; light beyond it is lost (raising it to 4096 changes
  `cumulus` by less than its noise).
- **ReSTIR**: DI is unchanged (it resamples triangle lights only). In GI the sun's NEE at x2
  carries the clouds' transmittance into its candidate, and a continuation through the clouds
  splits into the sun seen straight through (the MIS-weighted emission) and the rest.

Validation:

- `tests/CloudTests.cpp`: the phase fit at 20 micrometres; the phase function integrates to 1 for
  5, 20 and 50 micrometres with a mean cosine of 0.75-0.92; sampled cosines follow its CDF at 8 cuts
  (400k samples, within 0.003); the volume covers about the requested sky and, along 2000 random
  rays, the density never exceeds the majorant of the cell the DDA is in (also over the congestus' thicker slices); the
  slices' mapping is 25 m to 2 km, continuous there and thicker above; congestus rise over 3 km in 0.5 - 10% of the
  texel columns at the default share (1.1%; 0.5% over 3.5 km) and fair-weather clouds in none; the density repeats with
  the tile; the wind's offsets carry the density and the majorant cells with it (the detail drifting
  on over the base stays bounded); ratio and delta tracking both match a 0.5 m ray march of
  exp(-optical depth) for rays of optical depth 0.1-3 (times the cirrus' transmittance); the cirrus
  covers the fraction of the sky asked for (0.15, 0.3, 0.6, within 20%; the noise is close to normal and its quantile sets the threshold) and a ray through a gap of
  the layer collides with it at 1 - exp(-depth); disabled clouds are transparent.
- `Integrator_CloudsVanishInAWhiteFurnace`: with albedo 1 in a uniform environment every path
  through the clouds returns the environment exactly, so every pixel is 0.18.
- `Integrator_CloudSunNeeAndPhaseSamplingAgree`: with a 12-degree sun, NEE + MIS and phase sampling
  alone agree within 0.5% at 512 spp, with and without delta-M scaling.
- `Scene_CloudsMayReachDownToTheGeometry` (and `HighestPointNear` leaves out what lies beyond its circle),
  `Scene_CloudResourcesFollowEdits`.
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
  bounces: a path takes up to `raytracing.volumeEvents` (256) of them on top of its `maxBounces`
  surfaces, and Russian roulette ends a walk only once its throughput has fallen below 0.25 (as the
  clouds' walks do), so walks through a bright medium are not cut short by chance. ReSTIR DI and GI
  stay off while the scene has a volume: they do not model media.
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
scattering events cost. In real time (`raytracing.volumeMarch=1`, the default, when not accumulating;
`2` also when accumulating, to measure it) the paths ignore the volumes and every pixel ray marches
them over its path traced surface instead. The design follows Mueller's description of a production
volume renderer (SIGGRAPH 2026): per-pixel marching of sparse 4-bit bricks; a moment shadow map
rendered once per light (b0 in R16, four moments in RGBA16) and looked up everywhere, on async
compute; segments of up to four overlapping volumes per ray; light from the volumes' surroundings
(here probes) scaled by an occlusion grid; blue-noise jitter that accumulation or a temporal filter
resolves; adaptive sampling groups that share lighting over 2 x 2 and 4 x 4 pixels; mip levels of the
volumes; lights cast volume shadows by default, those that matter most to the volumes. Files:
in `src/renderer`, `VolumeMarcher.*`, `VolumeShadowLayout.*`, `VolumeBricks.cpp`, `BlueNoise.cpp`; the passes in
`shaders/atmosphere/Volume*.hlsl`, and what they share with the CPU in `air/renderer/shader/`: `VolumeMarch*`,
`VolumeShadow*`, `VolumeProbes.hlsli`, `VolumeBricks*`, `MomentShadow*`.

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
| `PathTracer.Trace` | graphics | `PathTracerVolumeShadows.hlsl` (`AIR_PT_VOLUME_SHADOWS`): paths that light surfaces through the maps; writes the frame's samples and their first hit's distance (`Frame.Samples`) |
| `VolumeMarch.Probes` | compute, async, beside the trace | 512 probes per volume, 16 paths each |
| `VolumeMarch.March` | graphics | every pixel's ray through the volumes in front of its hit, over its samples, into the accumulation; under a denoiser it also rewrites the guides where the volumes hide the surfaces |
| `Frame.Resolve` | graphics | under a denoiser, also the frame without the volumes (`Frame.ColorBeforeVolumes`) |

- **Moment shadow maps** (`MomentShadow.hlsli`, `VolumeShadowLayout.cpp`): up to
  `raytracing.volumeLights` (8) light groups, ranked by power over (distance to the volumes' box^2 +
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

Validation (`src/features/raytracing/tests/VolumeMarchTests.cpp`, `tests/MomentTests.cpp`,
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

In real time (`raytracing.accumulate=0`, 1 spp) the path tracer's frame is noise. Two chains turn it
into an image:

| Chain | Features | What it denoises |
|---|---|---|
| default (editor) | `raytracing,nrd,taa,particles,tonemap` | NRD the surfaces' reflected indirect light and the area lights' diffuse direct light, TAA the edges and the rest of the direct light; the volumes filter themselves (§8.13) |
| DLSS | `raytracing,dlss,particles,tonemap` | Ray Reconstruction the whole frame (§8.5), also anti-aliasing and upscaling |

`particles` (§8.44) draws over what either has finished. The editor puts `exposure` (§8.27) before `tonemap`.

A feature that consumes `kColorBeforeTransparency` denoises the whole frame: nrd and taa then stand
aside, and the path tracer describes the volumes in the guides (§8.13).

**Signals** (`slots::kDiffuseSignal`, `kSpecularSignal`, `Integrator.hlsli`): NRD denoises diffuse
and specular indirect light separately, divided by their albedos, with the length of the ray that
brought it. `TracePath` (with `kFlagSignals`) splits the light its first vertex reflects beyond its
next event estimation by the diffuse part of the BSDF sample it continued with
(`BsdfSample::diffuseWeight`), a medium's scattering as diffuse; its own emission, its direct light
and a miss's sky are in neither, nor is the water that is shown as a mirror image, without noise
(`raytracing.waterMirror`, §8.37). ReSTIR GI splits its shading alike and adds it to the signals, and so
does probegi (§8.21) with its irradiance and specular light, where it finds them on the blackboard.
The direct light (next event estimation, ReSTIR DI) passed NRD at first: all of it filtered, the
shadows spread into the lit surfaces around them (edge-stopping by normals and depth does not see a
shadow's edge) and the frame lost 2% (`textured`) to 10% (`many_lights`) of its light. Left to TAA,
though, the shadows of area lights stayed grainy in motion. With `raytracing.denoiseDirect` (on by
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
denoised signals alone, the global illumination, in place of the frame; the editor's "GI only"), RELAX's
`fastHistorySigma`, `phiLuminance`, `prepassBlur` and `antilag` (its anti-lag's amounts scaled, 1). Camera
matrices are the left-handed view with the path tracer's view depth, the motion vectors the path
tracer's (pixels, previous - current) scaled to UV, the jitter its own.

Signals with fewer new samples a pixel are accumulated longer: the producer publishes their rate
(`slots::kSignalSampleRate`, absent 1; the hybrid's GI at half the resolution, a ray per 2 x 2 pixels, 0.25)
and the history is `historyFrames` / sqrt of it, at most twice as long (the status' `historyFrames`). On
sponza through `raytracing,nrd,taa,exposure,tonemap` (§8.35) RELAX left 4.6% of the pixels flickering at 30
frames and 2.9% at 60, against 2.8% with a ray a pixel at 30; a moving camera's frames stood as far from a
still one's at the same place as with a ray a pixel (the anti-lag on: off, 2.7% flickered but a stop left
more behind). REBLUR (2.9% at 30) lost more of the light: the mean of 32 frames 0.986 of the undenoised
frames' (RELAX 0.991), blocks of 16 x 16 pixels to 0.885 (0.922). REBLUR's history holds an R16_UINT
texture, which the RHI lacked: its instance failed half way, and the next frame dispatched into a missing
descriptor heap (aircli crashed with `denoiser=1`). An instance that fails now is released whole and the
frames go undenoised (the status' `denoiser`: none), without retrying every frame.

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
Thin geometry (the raster grass, the leaves of plants that sway) is marked in the motion guide (w = 2,
`kThinMotion`): under the jitter such a pixel shows another blade in every frame, now a near one, now
the ground behind it, so its depth tells no occlusion. Tested by it, the pixel lost its history in
nearly every frame and showed raw samples: a still meadow's pixels deviated by 11 - 14 of 255 levels
over 16 frames. The kept depth's second lowest bit remembers where such pixels lay (`ThinDepth`), and
one there takes the history of what was thin or the sky, whatever its depth (`ThinHistory`); one whose
history lies on a solid surface is tested as before (`Taa_ThinGeometryKeepsItsHistoryAcrossDepths`). A
pixel counts as thin where any of the 3 x 3 samples around it is, the most that any jitter can show it,
and while the camera rests also where its history was (`StaysThin`): a tip before a fence or water shows
under a few jitters only, and dropped its history whenever it did (hard dots along both). Blades before
water are not taken for a moving waterline either. Only frames that may hold such geometry look for it
(`slots::kThinMotion`); `TAA` finds what `TAA.Fast` decided in the kept depth, and looks again where the
pixel shows the sky, whose depth has no bit to spare.
Kept so, the history smears where the layers of a pixel move against each other: near blades slide over
the ground behind them when the camera travels or the wind sways them, no motion vector follows both,
and the clip does not see it (bright blades over dark ground give it a wide box). So a thin pixel takes
the largest difference of the motion of the 3 x 3 samples around it from its own, in render pixels a
frame, divides it by 1.5 and gives the frame at least that weight, up to 0.5 (`ThinBlend`): what slides
smears 1.5 pixels. The frame's samples are gathered from farther around in the same measure
(`ThinFalloff`), which hides the aliasing that a short history shows
(`Taa_ThinGeometryThatSlidesLeavesNoTrail`). Under a turning camera the layers move as one and nothing
changes. `grassland` without wind through `raytracing,nrd,taa` (1920 x 1080 at render scale 0.67), a
moving camera's last frame against the resting one's there, the lower half's correlation: 0.829 to 0.893
strafing at 0.05 m a frame, 0.885 to 0.916 at 0.015, 0.868 to 0.908 walking on at 0.08, 0.935 as before
turning by a degree. In the wind before a still camera the middle distance changes by 2.5 of 255 levels
a frame (2.1).
The outline of something that moves by itself is not thin, though blades lie beside it (`MoverPasses`): such pixels
hold its colour, and kept as thin they gave it, whatever its depth, to the blades it uncovers, a ring a frame behind a
falling ball. They are tested as solid ones, unless it goes along with what is beside it, or stands
before a resting camera, where the wind alone moves the blades (a camera that follows it has it resting on the screen;
`Taa_WhatPassesBeforeThinGeometryIsTestedAsSolid`). Of the meadow just uncovered by a ball 2.8% differ by more than 20
of 255 levels from the meadow without it (10.9% with the rings), as many as when no pixel was thin: they show their
first samples.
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
reports no errors for `cornell_box` and `braziers` with `raytracing,nrd,taa`.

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
- **Filtered texturing** (`raytracing.textureFilter`: on when not accumulating; `kFlagTextureFilter`): one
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
  textures stay at level 0 for unbiased filtering by the samples.
  Filtered against level 0 (both accumulated, `textureFilter=2` / `0`), `textured`'s mean moves by
  +1.0%. Textures take a third more memory (`MaterialTextures_MipsAverageAndMeasureTheNormalsSpread`). One that is the
  same everywhere is uploaded as a single texel: of a material with nothing but a base colour the flat normals and the
  constant roughness would else take 5 bytes of every 9 (`landscape`: 574 of 1034 MiB;
  `MaterialTextures_ConstantOnesTakeOneTexel`).
- **Cutouts** (`Material::alphaCutoff`, `Cutout.hlsli`): where the colour texture's alpha is below
  the cutoff the surface is a hole (leaves, chains, decals). The instances of cutout materials are
  non-opaque in the TLAS (`TlasInstance::opaque`, D3D12 `FORCE_NON_OPAQUE`), every other instance is
  forced opaque, so the ray queries (`TraceClosest`, `TraceVisible`, ReSTIR's, the probes'; the SER
  variant makes its hit object from such a query) see candidates only on cutouts and commit those that
  `AlphaCutsOut` keeps. The CPU reference's BVH runs the same function on a cutout's triangles. Scenes
  without cutouts measured the same trace time as before. The cutoff is fixed once the scene is
  uploaded (`SetMaterial` keeps it). The volumes' moment shadow maps take every triangle as opaque.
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

### 8.17 Clear coats

A material may wear a clear coat (`Material::coat`, `coatRoughness`, `coatColor`): a rough
dielectric interface (index 1.5, GGX) over a layer that absorbs (`coatColor` is what it lets through
at normal incidence, one way) over the material itself. The light the interface reflects has a
closed form; the light that enters, bounces between the base and the underside of the interface and
leaves again (the inner part) has none. `raytracing.coatModel` chooses how the inner part is evaluated
(`Bsdf.hlsli`):

| Model | What it is |
|---|---|
| 1 random walk | the reference: one walk between the interface and the base per evaluation, with next event estimation to wi from both ends weighed by the power heuristic (position-free layered BSDF, Guo et al. 2018, as pbrt-v4's `LayeredBxDF` evaluates it); unbiased and noisy |
| 2 approximate (default) | one bounce off the base through a smooth interface, `(1 - F(wo)) (1 - F(wi)) f_base(wo', wi') T(wo') T(wi') / eta^2`, times `1 / (1 - albedo * 0.596)` for the diffuse light the interface sends back down |

- **The interface**: pbrt-v4's rough dielectric (reflection and refraction, either side, radiance and
  importance transport, visible normal sampling restricted to a lobe), the Fresnel term exact.
- **Sampling** serves both models: the interface's reflection with probability
  `F(wo) / (F(wo) + (1 - F(wo)) * luminance(base * coat^2))` (clamped to [0.1, 0.9]), else the base's
  lobes; the inner part evaluated at what was drawn is weighed by that mixture's pdf, so every model
  is unbiased with respect to its own BSDF and MIS works as for any material. The walk evaluates from
  a seed hashed from the hit, the frame and wi: the same direction gets the same estimate wherever a
  frame evaluates it.
- **Kernels**: coats are compiled only into the layered kernels (`AIR_PT_LAYERED`:
  `PathTracerLayered.hlsl`, `PathTracerGiLayered.hlsl` and `ReSTIR*Layered.hlsl`, used while the scene
  has coated or subsurface materials). Elsewhere a coated material is its base. Compiled into
  every kernel, even unused, the coat cost `cornell_box` 8.0 -> 24.3 ms a frame (the walk's loop inlined
  into ReSTIR's resampling loops: 47x in `ReSTIRDI.Initial`), its approximation alone 8%. The volume
  kernels render coated materials without their coats.
- **Measured** (`coated`, RTX 5070): the approximation's inner part against 256 walks per direction, over
  the scene's material samples: 12% relative RMS error. Images accumulated over 2048 frames at 320 x 180
  against the walk: -0.71%. White furnace (the bases white, the layers clear): the walk 0.940 (a rough
  interface at grazing angles loses some light to its single scattering) to 1.008
  (`Coat_WhiteFurnaceRandomWalk`); with the scene's own shapes (64 bounces) the image means are walk
  -0.13%, approximation -4.1%. Cost at 1920 x 1080 in real time (frame / `Trace`): the approximation
  11.4 / 5.0 ms, the walk 22.6 / 6.1 ms (and noisy).
  A walk limited to 10 events (pbrt's default) lost 8% of a white coated base: light the interface
  traps by total internal reflection keeps much of its weight for several round trips, so the limit is
  64 and Russian roulette ends walks early.
- **Car paint** (`Material::flakes`, `flakeRoughness`, `flakeColor`): under the
  coat, a share of what the light meets is metallic flakes, a metal of `flakeColor` whose flakes'
  normals spread like a GGX surface of `flakeRoughness`; the rest is the material's own base (its
  pigment). The walk's base is that mixture (`CoatBaseContext`: both lobes evaluated, either sampled
  by the share), the approximation takes it too, and from the outside the base's samples draw the
  flakes' GGX lobe about the mirror direction in that share (`BsdfContext::flakeProbability`), so
  sampling, evaluation and MIS agree. A coloured layer over them (`coatColor`) tints the flakes'
  light as a candy paint's does. On `car_paint` (accumulated, 640 x 360, 256 frames) the approximation
  against the walk is -0.31% (5th percentile of its 16 x 16 blocks -6.1%). Not modelled: the sparkle of
  single flakes (glints).
- **Validation**: `Coat_*` (white furnace, absorption, reciprocity of the walk, sampling against
  uniform integration for the walk and the approximation, with flakes too, kernels on the Null device),
  `Coat_FlakesConserveEnergy` (white flakes in a white pigment reflect all the light; gold flakes in a
  blue pigment reflect gold towards the mirror direction and blue elsewhere).

### 8.18 Scenes from model files

`renderer/SceneFiles.h` reads model files into a `SceneDesc`; `air_scenes` composes the file scenes of §8.1 from
them. Their assets are never committed: `python3 tools/air.py fetch-scenes [NAMES]` downloads them
from pinned commits into `.deps/scenes/<scene>/` (`AIR_SCENE_ASSETS` elsewhere; the renderer looks
there too), each with its license:

| Scene | Source | License |
|---|---|---|
| `picapica` | SEED (Electronic Arts), `SEED-EA/pica-pica-assets` at b433c2e (an archive, sha256 checked) | CC BY-NC 4.0 |
| `sponza` | Crytek; `KhronosGroup/glTF-Sample-Assets` at 8f49239, `Models/Sponza` | the license that repository names for it |
| `zorah`, `zorah_courtyard` | NVIDIA RTX Kit's Zorah sample, its geometry export v2 (`developer.download.nvidia.com/ProGraphics/nvpro-samples`, a 7.8 GB 7-Zip archive, sha256 checked; fetched only by name, unpacked with 7-Zip, then its clusters built: §8.22) | MIT (its `LICENSE`) |
| `landscape` | Laubwerk's Landscape (Jan-Walter Schliep, Burak Kahraman, Timm Dapper) from pbrt-v4's scenes, as the glTF of `ErfanMo77/gltf-research-scenes` v1.4.0 (a 470 MB archive, sha256 checked; fetched only by name, then its clusters built) | CC BY 4.0; its sky (Greg Zaal, Jarod Guest) CC0. Whoever shows it names its authors: `source/LICENSE.txt` |
| `lilies` (Zorah's water lilies, fetched with `zorah` or by name) | six photos from Wikimedia Commons (`tools/blender/lilies/photos.json`: URLs, sha256, authors), made into `lilies.glb` by Blender (§8.22, §8.26); a `CREDITS.txt` beside it names them | each photo's own: CC0, public domain, CC BY 2.0 and CC BY 4.0 (attribution) |
| `leaves` (fallen leaves, fetched with `zorah` or by name; any scene's dynamics use them, §8.28) | six photos from Wikimedia Commons (`tools/blender/leaves/photos.json`: URLs, sha256, authors), made into `leaves.glb` by Blender; a `CREDITS.txt` beside it names them | each photo's own: CC0, public domain, CC BY 2.0 and CC BY 4.0 (attribution) |
| `vegetation` (the `forest` scene's trees, shrubs and turf, fetched by name; §8.31) | six photos from Wikimedia Commons (`tools/blender/trees/photos.json`: URLs, sha256, authors), made into `vegetation.glb` by Blender; a `CREDITS.txt` beside it names them | each photo's own: CC0, public domain, CC BY 2.0 and CC BY 4.0 (attribution) |

A file scene without its assets fails to load with the command that fetches them. `aircli scenes`
lists the file scenes too (loaded when their assets are there), `aircli render|reference --model
FILE[,X,Y,Z[,HEIGHT[,YAW]]]` adds any model file to any scene, and the editor's scene list holds them.

- **Libraries** (`cmake/AirThirdParty.cmake`, `AIR_WITH_MODEL_FILES`, downloaded into `.deps` like the
  SDKs): ufbx 0.23.1 (FBX, OBJ), cgltf 1.15 (glTF), stb_image (PNG, JPEG, TGA), compiled into one
  static library without our warnings. Without them `ModelFilesAvailable()` is false and imports
  report it.
- **Import** (`ImportModel`): a mesh per mesh and material part (glTF primitive), an instance per node with its world
  transform, or one per place of `EXT_mesh_gpu_instancing`, in metres and y up (ufbx converts FBX's axes and unit;
  `metresPerUnit` overrides a file whose unit is wrong). FBX and OBJ count v upwards: v becomes 1 - v. Normals the file
  lacks come from the faces. `materialFor` replaces a material by its name, `skipMaterial` and `skipNode` leave geometry
  out.
- **Materials**: glTF's metallic-roughness factors and textures (base colour sRGB with its alpha;
  roughness from green, metallic from blue), normal map, alpha mode (`MASK` and `BLEND` become cutouts
  at their cutoff, 0.5 for blend), a constant emission (`emissiveFactor`, strength; emissive textures
  are left out), a clear coat (`KHR_materials_clearcoat` above 0.5), how much of its interface reflects
  (`KHR_materials_specular`'s factor: `Material::specular`). A coat over a dielectric whose own factor is 0 is the way
  other renderers' coated diffuse materials are written: such a material is a plain dielectric of the coat's roughness
  here, not a coat over a second interface. `KHR_materials_diffuse_transmission` makes thin leaves: the share f that
  passes leaves the base colour (times 1 - f) and becomes `Material::translucency`, f / (1 - f) of it (times the
  transmission's colour); a sheet that passes more than it sends back scatters the sum evenly to both sides
  (`SceneFiles_ImportsPlantsExtensions`). `PackMaterialTextures` resamples a
  material's textures to one size (the largest, at most `maxTextureSize`, 1024 by default): box filtered
  down, bilinear up; decoded in parallel, each file once. Under a cutout's holes many files keep black, which the
  coarser levels and the filter mix into the leaf around: a leaf that fills a third of its image shows a third of its
  colour from afar. `FillUnderCutout` gives those texels the colour of the opaque ones near them, by a pyramid of their
  means; in a blended texture (`BLEND`) what shows, half transparent or not, keeps its own
  (`SceneFiles_FillsTheColourUnderACutout`).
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
  of it decoding textures; a real-time frame at 1920 x 1080 with `raytracing,nrd,taa,tonemap`: `sponza`
  21 ms (`Trace` 8.2 ms), `picapica` 18 ms (5.3 ms). The D3D12 debug layer reports no errors for the
  three in real time. GPU accumulation against the CPU reference: `sponza` -0.08%, `picapica` -0.04%.
- **Limits**: emissive textures, transmission and texture transforms' offsets and turns are not read (their
  scale is, §8.25); textures are sampled at level 0 (§8.15).
- **Validation**: `SceneFiles_*` (texture packing and the normal's flip, a glTF and an OBJ written by the
  test: transforms, units, v, materials replaced and skipped; the names and the missing-assets
  message), `Integrator_CutoutsLetLightThrough`.

### 8.19 Real-time clouds

In real time (`raytracing.cloudMarch`, 0 off, 1 when not accumulating (the default), 2 always) the
clouds of §8.10 are not walked through by every path: a `cumulus` frame at 1920 x 1080 under
`raytracing,nrd,taa,tonemap` took 93 ms (`Trace` 89 ms), and takes 8.0 ms with them marched (the
clouds' passes 0.76 ms). `CloudMarcher.h` (`src/renderer`) follows Schneider's real-time clouds (SIGGRAPH
2015-2023): the density is ray marched rather than tracked, empty
space is skipped whole (the majorant cells of `CloudLookup.hlsli`, which bound the density the way
a signed distance field bounds voxels). The stationary view march runs at a quarter of the render width
and height. All profiles sample every 2.5 pixels on both axes during camera motion by default.
`raytracing.cloudMotionStride` accepts fractional spacing from 2 to 4. A value
of 3 restores the earlier moving resolution. A value of 4 keeps the quarter
resolution throughout. A whole-cell scroll carries the depth jitter sequence
with the projected grid to avoid reassigning the pattern to each ray. Its passes run before
`PathTracer.Trace`, into three maps the path tracer
reads with `kFlagCloudMaps` (`CloudMaps.hlsli`):

| Pass | Map | Read by |
|---|---|---|
| `Clouds.Light` | Two RGBA8 volumes over one tile of cumulus. Each group writes a 4 x 4 x 4 block of the fine volume and its average in the coarse one. | `Clouds.Sky` and `Clouds.March` |
| `Clouds.Shadow` | R32F, 512 x 512 over one tile of the clouds (they repeat): the optical depth along the sun from each point of their base up through the layer (steps of at most 25 m), indexed where the drifting base lies; rendered when the scene changes and whenever the wind has moved the detail 16 m over the base | every sun NEE (`CloudSunTransmittance`): below the clouds the transmittance of the point where the sun's ray crosses their base, instead of ratio tracking; within the layer (mountains reaching into it, the air in front of them) 14 fixed samples towards the sun, steps growing by 1.6 from 25 m (`CloudLayerSunDepth`); the marches: how much cloud lies along the sun's line through a step |
| `Clouds.Sky` | RGBA32F, 128 x 128 over the upper hemisphere (the octahedron's upper half): what the clouds add to and leave of the sky towards each direction, seen from the camera (48 steps, fixed offsets) | rays that leave the scene after a bounce (`EscapeRadiance`): the clouds are kilometres away, so one viewpoint serves the scene |
| `Clouds.March` | One ray per 4 x 4 block when stationary. The default budget is 96 lighting samples. Empty probes advance the ray without spending this budget in all cloud profiles. | `Clouds.Reconstruct` |
| `Clouds.Reconstruct` | RGBA32F + R32F at render size. Reproject the layer at the cloud depth, compensating for wind, with a Catmull-Rom filter. Motion and changes in depth increase the contribution of the current frame. | Camera rays (`AddCloudLayer`) and motion vectors for the denoiser |

- **Stratocumulus lighting** uses the sun's single scattering with the clouds' phase function (§8.10, delta-M
  scaled) and an optical depth towards the sun from 8 samples whose steps grow by 1.6 from 20 m (to
  1.4 km), each at a place jittered along its step every frame: at fixed places the far, long steps
  stamped the outlines of the clouds they reached into the light as bands; the
  light that scattered more than once, falling off as the two-stream solution of a conservative slab,
  `3.5 sqrt(density) / (1 + 0.5 tau)` times the sun's irradiance and a Henyey-Greenstein lobe of
  g = 0.25 / (1 + behind / 10) (some of the droplets' forward peak survives a few scatterings, in light that leaves
  through the cloud's far side; where much cloud lies beyond the step, along the sun's line away from it, the light
  it diffused comes back out of the side it entered, as off a thick slab: `behind` is the shadow map's optical depth
  of the whole line less tau; octaves of single scattering, Wrenninge et al. 2013, came out 50% dark inside cumulus,
  whose optical depths towards the sun are tens); the sky's light from 8 directions above and below,
  `0.3 (up (0.3 + 0.7 h) + down (1 - 0.7 h))` at a height h over the heaps' depth (2 km, or the layer's if
  thinner: the columns of congestus are lit as the heaps' tops, and fair-weather clouds keep their light under a
  taller layer). Each step integrates its light with its own extinction (Hillaire 2016) and evaluates
  aerial perspective at its own distance. A thin fringe and a distant bank therefore see different air columns.
  With up to eight sun samples, intervals of at least two slice heights use mean erosion. The view
  step grows gradually between 3.6 and 17.5 km and behind accumulated opacity. To reproduce the
  editor's deck, use `--clouds-stratocumulus --clouds 0.89,840,2690,12,15,0,1.24,0.022` with `aircli render`.
- **Cumulus lighting** uses the path tracer's base with three extra octaves of erosion in the real-time march.
  The two light volumes measure 192 x 192 x 48 and 48 x 48 x 12 (x, z, altitude), together
  6.86 MiB before alignment. Both wrap horizontally and clamp at the lowest and highest
  texel centres. A change of base texture or sun direction triggers a bake. The volumes
  follow the base as the wind blows, independent of the view and the moving fine erosion.
  - `CloudLight.hlsl` bakes the optical depth towards the sun as `1 / (1 + 0.24 tau)`,
    sky visibility, reflected energy weighted by occupied fraction, and visibility below
    and to the side. It uses mean erosion and up to 72 steps spaced 72 to 205 m apart
    at unit scale. A distant bank can shadow a closer one even across a clear gap.
  - **Learned in-scattering**. With `raytracing.cloudNeuralLight=1` (default) and
    `cloudLightSamples=8`, the cumulus and maritime camera march predicts
    three incident-light weights for sun, upper sky and ground bounce at
    positive density. A sparse squared-ReLU network uses the base density
    before and after erosion, cached light and one filtered probe at 20.5/64
    of the local sun path to predict local mass and diffuse return.
    The fitted solar projection uses four decay rates (1, 0.5, 0.18 and 0.045).
    It evaluates the two slower rates of each pair with one float2 exponential
    and recovers the faster rates by squaring. The ray supplies its angular terms.
    Two fitted bilinear projections use height
    and visibility for the upper and lower sky terms. The shader keeps the
    cached shadow, phase functions, extinction and aerial perspective.
    Fully distant samples skip the local network and probes. Without a sun
    only the two ambient terms are needed. All operations use ordinary HLSL.
    `CloudMarchNeural` and `CloudMarchNeuralDense` specialize the camera kernels
    for this profile and budget. The general kernels can also evaluate the model.
    Outside a full-density local optical thickness of 3 to 6.5, at other light
    budgets or with the switch off, it uses the explicit queries below.
  - **Experimental camera intervals**. Set `raytracing.cloudNeuralSegments=1`
    to try longer camera steps with the learned light model. The default is off.
    Two extra shader variants cover dense and brick-backed cumulus. They reuse
    each endpoint in the next interval. Nearby rays use a finer quadratic grid,
    growing to a 50% spacing increase in the distance. An empty majorant cell closes a
    nonempty interval at zero density before the skip. The point model runs
    once at the first moment of a linear density profile. A squared-ReLU
    8–4–2 network corrects trapezoidal optical depth and the light source
    independently. The latter correction applies only to the cloud contribution.
    Each interval still composes front to back with Beer transmittance. The
    corrections include thin fringes and fade out for long intervals. Two clear endpoints
    can miss a wisp between them. Check moving edges before choosing this mode.
    The speedup comes mainly from fewer density and lighting evaluations.
  - **Interval training**. With the point weights installed, run
    `py -3 tools/clouds/capture_light.py --camera` then
    `py -3 tools/clouds/train_camera.py`. Each camera samples a 96 by 64 grid of
    directions twice, half a step apart. The production traversal records up to
    32 lit intervals per ray using the wider spacing and scene lighting.
    Eight midpoint samples supply each target. The loss composes attenuation
    and light along each prefix and penalizes phase differences for complete
    pairs. Training oversamples wisps and silhouettes. One camera per profile
    is held out for validation. Compare `out/cloud-training/rays/CloudSegmentWeights.hlsli`
    with the shipped weights. The older random-interval baseline remains
    available with `--segments` and `train_segment.py`.
    `py -3 tools/clouds/check_overlap.py --segments` checks the lighting budget
    against the same camera path with a higher step limit.
  - **Training**. From the repository root with Release `aircli` and the DXIL
    shaders built, run `py -3 tools/clouds/capture_light.py`, then
    `py -3 tools/clouds/train_light.py` (NumPy). An isolated copy of the shaders
    exports samples of the eight-interval local sun integral and the four diffuse
    taps. This is distillation of the real-time light model. Training reserves
    part of each batch for maritime clouds and emphasizes translucent fringes.
    The 12–4–3–2 network keeps the 22 largest first-layer weights in normalized
    coordinates halfway through the initial fit, then the seven largest weights
    of the second layer at three quarters. The generated shader omits all
    masked weights. This leaves 22 + 7 + 6 multiply-adds in the local network,
    excluding biases, activation functions and the three lighting projections.
    The trainer fits the three projections, then fine-tunes the local network
    on solar radiance with the mask fixed. A separate scene for each profile
    tests the ambient response, near and distant light, frontal illumination,
    the silver lining and the transition to the cache.
    Compare `out/cloud-training/CloudLocalLight.hlsli` with the file
    under `src/renderer/shaders/atmosphere` before updating the shipped weights.
    For a maritime capture, `aircli render` accepts `--clouds-maritime` and an
    optional scale and extinction after towering in `--clouds`.
  - The explicit path in `CloudMarch.hlsli` samples quadratic intervals over the first 250 m towards the sun
    at unit scale, then reads the remaining optical depth at that endpoint. With at least
    five intervals the first reuses the view density. The default budget of eight uses
    five intervals away from the sun, increasing to eight near the forward peak to
    preserve bright rims. In the five-interval case the four remaining intervals are
    integrated in pairs, weighting each query by the combined length of its pair.
    The sun path reaches the same cache location at every budget.
    The remaining samples blend moving detail into mean erosion over 18.75 m, saving
    repeated flow evaluations. With nine to twelve intervals the march evaluates moving detail directly
    out to 37.5 m. The view and light steps use independent offsets.
    The shadow map omits the three finest octaves and stops at optical depth 12 for cumulus.
    Three exponential terms
    approximate successive scatterings. The coarse volume supplies reflected light at
    two radii. The upper and lower visibility modulate the sky fill. At budgets
    up to eight, the cached sky visibility suffices and the last sample absorbs
    the remaining weight once transmission falls below 1.8%. Larger budgets
    also check local visibility 75 and 250 m above the sample. Accumulated
    paths with `cloudMarch=0` still sample the droplet phase function directly.
  - **Skipping empty cells**. At scene bake time `BuildGpuCloudVolume` computes a
    Chebyshev distance to occupied cells separately for each altitude row of the
    cumulus and maritime grids. Its eight-neighbour flood wraps in x and z.
    An empty cell at distance `d` stores `-(d - 1)` in the existing
    majorant slot. The real-time DDA can advance through that clear square up to
    the next altitude boundary or the end of the ray. The dense camera kernel
    reserves jumps for radii above five cells to limit divergence around silhouettes.
    Other paths read empty entries as zero. The CPU reference keeps the original grid.
  - **GPU base storage**. The renderer uses the device's memory pressure at bake
    time to choose a dense R8 texture below 70% of the video memory budget
    (or with an unknown budget), and a sparse brick atlas at or above 70%.
    Set `AIR_CLOUD_STORAGE=dense` or `AIR_CLOUD_STORAGE=sparse` before
    launch to compare them. Both support the same empty-space jumps. The atlas
    stores 8 x 8 x 8 interpolation cells in 9 x 9 x 9 texels, including the far
    faces, edges and corner even across the horizontal tile seam. A page index of
    zero means the entire footprint was empty. The table follows the majorants
    in the same buffer. The packing step falls back to dense storage if the atlas
    and table together would be larger or the atlas exceeds the 3D depth limit.
    The CPU still creates a dense volume while baking. Sparse storage saves GPU
    memory at the cost of a dependent page lookup for each base sample.
  - **Empty space and solid cores**. The view march skips cells with zero majorant (§8.10).
    Within a mixed cell the baked base bounds the density before flow. Zero stays empty,
    and a core that stays saturated under maximum erosion needs no detail samples.
    Elsewhere the march samples the more heavily weighted flow phase first. If its weight
    is `w` and its value is `d`, the blended detail lies in `[w*d, w*d + 1-w]`. When both
    ends yield zero or both yield one, the other phase and its detail reads are
    unnecessary. Only positive densities count towards the lighting budget
    in both the camera and sky marches. An eroded foreground cell can need many
    probes before the ray reaches a distant bank. The finite layer interval and
    positive step lengths bound this work. Both sides of each altitude boundary
    use the same integer face index to prevent a second crossing on shallow rays.
    Run `py -3 tools/clouds/check_overlap.py` with the Release CLI and DXIL built
    to compare the default 96-sample march against 512 samples at a fixed wind
    time where the foreground previously hid the bank behind it. Add `--stratocumulus`
    for the deck or `--segments` for the learned cumulus march.
  - Indirect rays see a world-space hemisphere. For cumulus it uses mean erosion and cached
    sun visibility. Rotation alone needs no new map. It refreshes on lighting or shadow changes,
    a reset, a change in sky sampling settings or sufficient travel relative to either layer
    (1 to 4 m for cumulus, 6 m for cirrus). The camera view is still marched every frame.
- **Original calibration** against the path traced clouds (`cloudMarch=0`, accumulated, 512 frames) on `cumulus` at 640 x
  360, the march accumulated with `cloudMarch=2`, over the clouds' pixels of three views: the scene's
  camera, one looking up towards the sun (`--camera 0,2,0,0,2200,-4000,75`) and the same with the sun
  behind it (`--sun 38,-30`). The clouds' mean +3.5%, +1.3%, -1.0%; their darkest quarter of pixels
  (shaded undersides) 11 - 15% bright, their brightest within 3% (15% dark with the sun behind). The
  isotropic diffused light of before (`4.4 / (1 + 0.3 tau)`, ambient 0.4) matched the first view as well
  (+2.3%) but made the clouds 1.8 times too bright with the sun behind the camera, and the undersides
  16 - 106% bright: grey, flat clouds without the contrast of the photographs. Cirrus included. (The diffused light scaled with the
  density itself made the thinner stratocumulus 8% dark: with its square root.)
- **Congestus** (§8.10), measured the same way (`--clouds 0.35,1500,6500,12,0,0.3`, 256 frames of the march, from
  the ground, `--camera -2000,2,-2000,-2000,3000,8000,70`, and from 2.5 km up, `--camera
  -2000,2500,-6000,-2000,2500,8000,70`): with g fixed at 0.25 the towers' sunlit faces with the sun behind the camera
  came out grey, the clouds' mean 0.82 / 0.78 of the path tracer's light and their brightest quarter of pixels 0.69 /
  0.59; with g falling off `behind` 0.93 / 0.94 and 0.84 / 0.81. With the sun in front 1.00 (was 1.01; the shaded
  sides of the towers, the darkest quarter, 1.44, were 1.52), from the side 0.96 (was 0.98). The fair-weather layer,
  split into opaque pixels (cores) and the rest (edges): front-lit its cores went from 0.90 to 1.00, its edges from 1.20
  to 1.34 (the mean from 1.02 to 1.13); lit from behind and from the side 0.98 and 1.02; the `cumulus` scene's own view
  1.018 (was 1.035). The rest of the towers' gap is light the local model cannot know (how far it diffuses sideways
  through a cloud kilometres wide): neither a boost of the diffused light by `behind` (it brightened the shaded sides
  of towers lit from behind, their darkest quarter 1.24 -> 1.32) nor the two-stream slab's
  `(1 + k behind) / (1 + k (tau + behind))` (the lit faces have tau 0 there) closed it, nor 12 samples towards the sun
  instead of 8. The lookup costs 0.03 ms a frame.
- The layer was half the render's size at first (a quarter of its pixels; under the editor's render
  scale of 0.67 a ninth of the output's): the clouds were soft and their outlines blocky against the
  sky. At the render's size with a 4 x 4 pattern the march lights as many pixels a frame as before,
  and a still view is sharp after 16 frames, its outlines antialiased by the jittered rays.
- **Cirrus**. The march compares the distance to the sheet with the start of the curved cloud
  interval. Looking down from above both, the sheet attenuates the bank. Looking up from below,
  the bank attenuates the sheet. The same transmittance weights the farther layer's light and its
  depth moments for reprojection. `MarchCirrus` evaluates the sun's single
  scattering through a thin slab in closed form, `p (1 / muV) exp(-tau / muV) (1 - exp(-tau (1 / muS -
  1 / muV))) / (1 / muS - 1 / muV)` for the cosines muV and muS of the view and the sun, and the sky's
  light from above scattered as much as the sheet dims, through the air in front of it. Each occupied
  step traces sunlight through the sheet from its scattering point. Using the layer entry would apply
  the cirrus shadow at the camera to the entire bank when flying inside it. Shadow map lookups also
  evaluate the sheet separately because it has its own wind. `tools/clouds/check_cirrus.py` measures
  that shadow along a flight and the order of the two layers from above and below. The sun's term grows by `1 + 0.6 tau / muV`
  for the light the sheet scatters on forwards more than once. Matched to the path traced sheet
  (`cumulus` without its layer, `--clouds 0.00001`): +0.4% (the upper sky 0.0%), +0.1% with the sun
  at 25 degrees, azimuth 160.
- **Flying through cumulus**. Near the camera, sample distances in metres follow
  `t(n) = q (3.5 + 0.022 q)` with `q = 0.67 n` and a common fractional offset along each ray. After an empty
  cell the march inverts this curve to find the next sample, keeping the spacing independent
  of cell faces. The spacing blends back to 20.1 m between 1.8 and 5.8 km. Near extinction increases
  gradually over the first 1050 m. Air is applied at each scattering distance. The aerial perspective
  tables start at scene height, so the march approximates downward air paths with the matching
  upward column. The camera background uses the height-dependent sky tables of §8.9.
  The physical sky used for lighting, the sun disc and actual surface hits keep their original values.
  The gallery scene `cumulus_golden` uses low sunlight. Try
  `--camera -1500,2450,-11100,-3800,2600,-21100,32` inside its layer.
- **Adaptive integration**. Inside cumulus, 96 consecutive lit samples on the fine grid reach only
  316 m, so the march can show sky through a cloud before extinction recovers. `CloudNearStep` keeps
  the first quarter of the lighting budget at full detail. Over the middle half it raises the minimum
  spacing quadratically to cross the 1050 m transition. This adjustment fades out by 2100 m.
  Empty probes do not advance the ramp. The erosion filter follows the adjusted spacing.
  With up to eight sun samples, transmission below 30% also widens the integration step nearby.
  The threshold increases to 55% between 1.55 and 3.9 km. Below the threshold
  the step grows smoothly to 2.65 times its original length at 4% transmission.
  This transmission adjustment leaves the erosion filter unchanged. Between 11 and 21.5 km the march also
  increases spacing by up to 16% and fades local sunlight and diffuse queries into the
  baked volumes. The actual step, capped at 250 m, controls both extinction and ray
  advancement. Empty cells still skip directly to their boundary. The 9–12 sample
  mode omits the transmittance and distant lighting adjustments.
- **Fine structure and motion**. With a still camera the Bayer offsets cover the full image
  over 16 frames. During a pan the sampling grid follows the previous central ray
  projected into the new view, wrapping by the moving block size. For translation it estimates
  a representative bank distance from the layer height and viewing angle and accounts
  for wind. During motion, the RG32F depth texture holds the first two
  opacity-weighted moments of inverse distance, including the cirrus. Reprojection
  uses their spread to follow the nearer cloud when multiple depths contribute
  to a pixel. Clear sky carries no weight in this estimate.
  The grid stays in motion mode through seven still frames to bridge gaps in mouse input.
  During a turn, eight subpixel positions cycle over each block without accumulating in
  the grid's drift. Neighbouring rays start at different phases of the view march and
  the phase advances by 9/16 per frame, so a projected ray does not repeatedly sample
  the same slices. Reconstruction favours the nearby samples. Between 0.15 and 1.1
  pixels of estimated translation the temporal pattern fades into a fixed spatial
  stagger over the middle 68% of each starting interval. This breaks up coherent
  slices without cycling the phase when history is unreliable. The sun march keeps
  its stable midpoint during motion. Spacing is independent of camera speed.
  During motion a five-tap cubic correction reduces changes in contrast when
  a contour crosses the bilinear grid. The reconstruction limits the result
  to the range of the nine rays already fetched for history clipping.
  The distant view step grows by 0.268% of distance, reduced to 0.228% at narrow fields of view.
  The density field follows the wind in world space. Erosion frequencies fade out as
  the footprint at the sample distance approaches their cell size. Filtering uses the larger
  of 2.2/6 of the unoccluded step and the projected width of 2.15 pixels.
  Cumulus reuses the cellular texture at relative frequencies 1, sqrt(10), 8 and
  approximately 17. The skewed octaves use integer coefficients. Each finer octave
  follows the filtered displacement of the coarser ones, including across tile seams.
  Camera cuts discard both history textures. Ordinary turns keep the reprojected
  image even when the whole view moves more than five pixels. Each pixel compares
  its own displacement against the motion of the same direction at infinity.
  During translation, conflicting history is rejected even at low parallax
  when the foreground moves away. Matching depth, opacity and light permit a
  short history which fades out from 10 to 32 pixels. A five-tap
  cross approximates Catmull-Rom by adding the horizontal and vertical filters and subtracting
  their shared central sample. The stationary deck keeps the full nine taps. Reconstruction uses the
  change in opacity, depth and parallax to reject stale samples even on pixels that were
  not marched. During translation a newly exposed background may have very little
  parallax of its own. As interleaving fades, depth, opacity and relative luminance
  disagreements can independently reject the old foreground there.
  To reduce stair steps, reconstruction follows the local contour of
  transmittance or, between opaque lobes, the relative radiance gradient. It filters
  new light and transmittance together along the contour, with less filtering on
  directly traced samples while the view settles. This needs no extra rays or history.
  Both hybrid and path traced sky motion vectors account for the cloud's depth
  and wind displacement. Ray reconstruction also receives the depth of clouds
  covering the sky. See [Cloud history](clouds/history.md) for the reprojection
  rules and [motion comparisons](playbooks/cloud-motion.md) for the test procedure.
- **Flow** (`Clouds::flow`, 250 m, `flowPeriod`, 16 s; `CloudDetailFlow`): while the bodies drift, their
  fringe churns in place. The detail's coordinates move along a swirl (the curl of two products of
  sines, cells of 300 to 600 m, rising at 0.2 to 0.6 of it) by up to `flow` metres; two phases half a
  period apart are cross-faded, each restarting where the other has all the weight (a flow map: motion
  without the stretching of advecting the texture for ever). The detail only erodes, so the majorants
  still bound the density and the paths' walks see the same clouds. The shadow map is rendered again
  every 32nd of the period. Against the march accumulated at the same clock the real-time layer's
  error is 0.00090 at 1/60 s a frame (0.00085 without the flow). The editor drives the clouds' clock
  with its frames' wall time (`cloudWindStep` each frame) times a time-lapse factor. The scene editor
  starts at 2x. Under Scene > Clouds, Time-lapse controls both drift and flow,
  and zero pauses them. Scene > Weather applies sky and cloud presets. Cloud layer changes just
  the lower profile or selects cirrus alone. Scene default restores the initial sky and clouds.
  The clouds'
  passes at 1920 x 1080: 1.17 ms (sky map 0.42, march 0.52, reconstruction 0.23).
- **Wind** (`CloudData::windX` / `Z`, from `Clouds::windSpeed` and `windHeading`, 12 m/s by
  default): real-time frames advance the clouds' clock, `raytracing.cloudTime` (seconds), by
  `raytracing.cloudWindStep` (1/60 s; 0 stills them); accumulation holds it, so the paths' walks and
  an accumulated march see the clouds where it stopped (the CPU reference at time 0). The base density drifts with the wind; the detail half again as fast and rising at
  a quarter of its speed, so the fringes billow and change while the bodies hold their shape (Schneider's
  clouds animate their detail the same way). The offsets wrap to their periods (the tile holds 25 detail
  periods; the cirrus, twice as fast aloft, every 1000 km), the DDA's cells move with the base, the
  shadow map is indexed where the base lies, and
  `Clouds.Reconstruct` follows its history back along the wind's step as well as the camera's motion.
  The shear and the curl (§8.10) are baked, so the clouds lean downwind. Against the march accumulated
  at the same clock (`cumulus`, 960 x 540, 160 real-time frames, the sky's rows): the mean absolute
  error of the tone-mapped layer is 0.00085 at 12 m/s, as still (0.00091), and 0.00118 at six times
  that (without the cirrus); its gradients match the reference's. Blending fresh pixels at 0.25 instead of 0.5 lost to it
  in all three (0.00097, 0.00100, 0.00152), and the history read bilinearly lost a little sharpness
  in a strong wind.
- When a cloud sample projects outside the previous view, `Clouds.Reconstruct` uses the current
  filtered march directly. The pass reads the current rays and optional history and needs no
  additional sun or density samples at the screen edges.
- Not done: the clouds in the real-time volumes' shadow maps (with `volumeMarch` the paths walk
  through the clouds); the sky map's parallax for points far from the camera; the march ignores the geometry
  reaching into the layer (mountains): a cloud around a peak lies in front of it or behind it whole, by its light's
  mean depth (`AddCloudLayer`), and the sky map's clouds are not hidden by mountains in front of them (rays that
  bounce off the scene towards a mountain see it bare); the furnace walks
  through the clouds (`furnace=1` checks their energy, §8.10).
- **Cost of the taller layer** (1920 x 1080, `--render-scale 0.667`, the editor's chain, the last 100 of 200
  frames): the default layer of 1.5 - 6.5 km with congestus against one of 1.5 - 3.5 km without, 1.37 / 1.45 ms
  for the clouds' passes against 1.15 / 1.18 ms (from the ground / looking at the towers; the sky map 0.45 ->
  0.58 - 0.61 ms, the march 0.56 - 0.61 -> 0.67 - 0.71 ms); video memory +48 MiB; the bake 0.34 s instead of 0.25 s.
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
- **Two models** (`raytracing.subsurfaceModel`, `aircli reference --subsurface-model`):

  | Model | What finds x_o |
  |---|---|
  | 1 random walk (default) | the medium inside the mesh itself: free flights against rays of the scene, Henyey-Greenstein scattering, out where a ray reaches a surface first. Unbiased for any shape: light through thin parts, from a lit back, around corners |
  | 2 Burley | a profile R(r) of the distance from x_i, Burley's normalized diffusion (Christensen and Burley 2015), the exit found by a probe ray through a disc around x_i (on the plane of the normal half of the time, of either tangent a quarter; one of up to 4 hits on the entering mesh, every axis and channel in its pdf) |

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
  for the diffuse albedo, and the light from beneath is the diffuse signal. Compiled into the layered
  kernels (`AIR_PT_SUBSURFACE` with `AIR_PT_LAYERED`, chosen while the scene has
  subsurface materials); elsewhere (volumes) the material is the plain
  dielectric. Meshes must be closed with their triangles winding outwards (the probe's exits must
  face the way x_i does: counting the back of a thin slab as a half-space created 50% more light there
  in the white furnace).
- **The probe's budget**: up to 12 rays along the chord, of which only hits on the entering mesh count
  towards its 4: a budget of all hits lost the light where the chord ran through the neighbouring balls
  first, a dark cross on each.

Validation (`tests/SubsurfaceTests.cpp`, scene `subsurface`):

- The half-space walk reflects the colour it was given (6 colours and anisotropies, 40000 walks:
  within 1% plus the walk's noise).
- White furnace (the furnace scene's spheres, radius 5 / 2 / 1 cm): walk 0.1797, Burley 0.1793; on
  the GPU over `subsurface`, the objects -0.2% with the walk (the plain dielectric's own -0.05%), the
  profile -2.5% (the balls' curvature).
- A thick slab under a uniform sky reflects as the plain dielectric of its colour: both models
  within 0.3%.
- GPU against the CPU reference (`subsurface`, the walk, 320 x 180): the means agree to 0.0003%, 20 x 20
  blocks within the CPU's noise.
- `subsurface` lit from behind (accumulated, 320 x 180): against the walk, the profile's median 8 x 8
  block -2.3%, the balls 15-44% dark (the walk carries the light of their lit backs through them; jade
  spreads 8 cm in a ball 44 cm across), the slab 70% dark (the sun through it).
- Cost at 1920 x 1080 in real time (`PathTracer.Trace`): walk 6.4 ms, Burley 5.8; the noise
  of a frame on the balls alike for both (relative deviation 1.0-1.5). The walk, exact and little
  dearer here, is the default.
- Not modelled: refraction at the boundary (the exit lobe is the dielectric's diffuse one), single
  scattering's glints, a medium that varies inside (textured colours set the medium at x_i).

### 8.21 Probe GI: indirect light without ray tracing

`probegi` renders a real-time frame's indirect light, the sky's and what other surfaces reflect,
without ray tracing hardware: its rays march a voxelized copy of the scene and the screen's depth. The
path tracer still renders the first surface: its direct light (NEE / ReSTIR DI, the sun) and emission.
When probegi consumes `slots::kExternalGi` the path tracer stops after that surface's BSDF sample and
leaves the sky the first bounce sees to it (`kFlagExternalGi`; ReSTIR GI is off); `raytracing.debugView=15` is the reference of what probegi must add (§8.4). Chains:
`raytracing,probegi,taa,tonemap`, or with `nrd` before `taa`. (`src/features/probegi`,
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
    shows of the surface before the GI, without its emission and the air in front (`kGiScreenDirect`; the air the
    frame holds, `slots::kAirLight`, where the path tracer counts it only where it is lit, §8.9). The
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
    `raytracing.auxResolution` 128, 0.06 ms) through the same kernel, which probegi observes beside the
    frame: in turn the six faces of a cube around the camera (`renderer::AuxViewCamera`) and, under a sun, a
    view from 2 km towards it back at the camera, 2 x `auxSunExtent` (48 m) wide, nearly orthographic (what
    the sun lights: the air above a courtyard the camera stands beside, through which its sky comes), centred
    on the camera to a whole texel across it. Sponza (1280 x 720, 200 frames, the GI alone against
    `raytracing.debugView=15`): camera only 0.2, with the cube 0.77 (the courtyard's floor 0.34; measured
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
    programs on this machine stall passes now and then, and means jumped by 2x): probegi 3.3 ms before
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
  tracer's irradiance (`raytracing.debugView=16`, in linear values) sponza's had a sixth of the local contrast in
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
  `raytracing,probegi,nrd,taa,tonemap`, 1280 x 720, against `raytracing,nrd,taa,tonemap`): door's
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
- **Views** (`probegi.view`): 1 the GI alone (against `raytracing.debugView=15`), 2 irradiance, 3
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

By lobe (`probegi.view=2` / `3` against `raytracing.debugView=16` / `17`, 1024 spp, 640 x 360; mean,
median 16 x 16 block, blocks within 10%; before in parentheses):

| Scene | Diffuse irradiance | Specular light |
|---|---|---|
| cornell_box | +2.2%, +2.3%, 73% (60%) | -5.8%, -8.0%, 40% (+14.5%, 33%) |
| door | -21.5%, -22.0%, 4% (2%) | -21.9%, -16.4%, 12% (-21.8%, 26%) |
| sponza | -2.3%, -4.8%, 52% (53%) | +1.5%, +1.7%, 51% (+7.0%, 31%) |

White furnace (`raytracing.furnace=1`, the lit frame against the path tracer's): cornell_box -0.9%
(every 16 x 16 block within -2.0%). A camera moving through sponza voxelizes the same voxels scrolling
as rebuilding whole, its image within 1.4%. Over frames (sponza's GI view, no TAA): after 120 frames
moving 3 cm a frame the GI is 2.5% darker than a static camera's at the end (median block -4.8%, no
trails: the new voxels still converge); a static camera's consecutive frames differ by 3.8% per 16 x 16
block.

Cost at 1920 x 1080 (`--profile`, real time, 1 spp; RTX 5070): the ray-traced GI is the difference
between `raytracing,nrd,taa,tonemap` and the same with `maxBounces=1, restirGi=0`; probegi's is its
passes in `raytracing,probegi,taa,tonemap`:

| Scene | Ray-traced GI | probegi | Frame with nrd: ray-traced GI / probegi |
|---|---|---|---|
| cornell_box | 5.7 ms | 1.4 ms | 10.8 / 6.5 ms |
| door | 10.0 | 2.5 | 16.5 / 9.2 |
| sponza | 15.9 | 3.7 | 21.9 / 9.1 |
| textured | 7.6 | 2.9 | 12.7 / 7.3 |
| many_lights | 9.0 | 4.3 | 17.6 / 12.4 |
| sunset | 4.5 | 4.3 | 7.8 / 6.9 |
| picapica | 11.6 | 3.4 | 21.5 / 12.5 |
| terrain | 6.5 | 1.5 | 10.3 / 4.8 |

(probegi's column as of 2026-10-29: the traced reflections are 0.1 - 1.1 ms of it, which `reflections=0`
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
once when the cluster arrives, and per instance a cluster BLAS built from the CLAS of the clusters its
level of detail picks, kept from frame to frame and built again when the instance's picks change. Files: `renderer/ClusterGeometry.h` (builder, cache),
`ClusterImport.cpp` (glTF), `ClusterMeshes.cpp` (a scene's meshes clustered), `src/renderer/src/ClusterScene.*` and
`shaders/Cluster*.hlsl` (the frame's passes), `shader/ClusterShared.h`, `shader/ClusterAccess.hlsli` (reading a
cluster's triangles in shaders).

- **Device**: D3D12 with the preview Agility SDK (`AIR_D3D12_PREVIEW`, 1.722.0-preview), whose
  experimental `D3D12RaytracingPreview` feature the device enables (Windows Developer Mode only), and
  `D3D12ExperimentalShaderModels` with it: without that the runtime reports clustered geometry but refuses
  ray tracing pipelines that allow it
  (`DeviceDesc::clusteredGeometry`, on unless `--no-clustered-geometry`); `DeviceCaps::clusteredGeometry`
  is `ClustersAndPTLASSupported` (an RTX 5070 with driver 621.01 has it). The RHI's
  `ExecuteClusterOperations` runs the operations (`ClusterOpType`: build CLAS, measure their sizes,
  BLAS from CLAS; implicit or explicit destinations), `BuildTlasFromBuffer` builds a TLAS from
  descriptors the GPU wrote and `BuildPartitionedTlas` changes a partitioned TLAS by operations the GPU
  wrote; the Null backend validates them all. Without the capability a clustered scene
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
  cluster's 16-byte vertices (position, octahedral normal), a textured part's texture coordinates after them
  (below) and its triangles' 8-bit indices lie in its group's block; a tree per part and level (8 wide) bounds
  the groups' errors for the traversal.
- **Errors are measured** (`MeasureSimplificationErrors`, `kClusterBuilderVersion` 2): the builder's
  error of a simplified group is an estimate, and on Zorah it came out far below what simplification
  moved (a lantern floated off its chain, floors broke into shards, a portal melted). Each group's error
  is raised to the two-sided deviation between its clusters and their simplified version: the original
  vertices simplification removed against the simplified triangles (a removed disconnected piece
  counts at most its own size), the simplified triangles' centroids and longest edges' midpoints
  against the original ones, through a BVH over the triangles; then errors are made monotonic up the
  DAG again. It raised 99.3-99.5% of the groups of Zorah's largest meshes.
  `Cluster_ErrorsBoundWhatTheLevelsOfDetailMove` checks the bound against a brute-force distance. A part may weigh
  its measured errors (`ClusterMeshPart::errorWeight`, 1 by default): below 1 the cut takes it coarser at the same
  pixel error, for a part whose look survives its geometry moving further (§8.31: the trees' bark, 0.5); a part's
  groups are weighed alike, so the DAG stays monotonic and the trees take the weighed errors
  (`Cluster_PartErrorWeightsScaleTheirCut`). Only `ClusterVegetation` sets it; imported models keep 1.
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
- **Texture coordinates** (`kClusterBuilderVersion` 5): a part whose material has textures keeps its texture
  coordinates; the others pay nothing. `gpu::ClusterVertex` stays 16 bytes: a textured cluster (`kClusterUvs` in
  its slot's counts) holds after its vertices a `gpu::ClusterUvRange` (16 bytes: its smallest coordinates and its
  range / 65535) and a uint per vertex, u and v as 16-bit fractions of that range (`ClusterDecodeUv`): 4 bytes a
  vertex, within range / 131070 of the source. Measured: on sponza, whose floor tiles its texture 42.7 times
  across one cluster, at most 3.1e-4 (1.3 texels of a 4096-texel texture there); on the glTF sample helmets
  (coordinates within 0 - 1) 7.6e-6 (0.03 texels). Half floats were 0.0138 on sponza (56 texels: their step near
  40 is 1/32) and 1 - 2 texels on the helmets; one range per glTF primitive instead of per cluster gives the same
  at the widest cluster and worse elsewhere. Sponza's clustered geometry (all levels) grows from 9.8 to 11.7 MB.
  The simplifier takes the coordinates as two attributes, in metres along the surface (the part's mean metres
  per texture unit) weighted by `kTextureWeight` (0.5: of 0 - 4, about the smallest cuts at fixed measured errors
  on sponza and the flight helmet), and keeps their seams (protected: permissive simplification, clusterlod's
  default, merges the sides of other seams). Strict seams (neither permissive nor sloppy simplification) gave the
  same errors with a coarsest level three times as large: where simplification gets stuck its fallbacks move
  textures, and a group's error is raised to the texture's measured displacement as to the surface's
  (`MeasureTexture`): at a corner of the group's clusters (A), the simplified clusters (B) show the coordinates of
  their nearest point, and the texel with them lies on A that far away, along A's triangle; likewise from B's
  triangle centres and longest edges' midpoints to A. Coordinates within half a texel of a 4096-texel texture
  count as the same; coordinates further apart than both triangles span are another chart's (what lies nearest
  changed: the surface's deviation, a detail sunk into the wall behind it); a displacement is at most B's
  triangle's size there. On sponza it raised 379 of 542 groups: a flat wall moves no surface when simplified, but
  its texture's layout moves. The first level's median group error went from 1.9 to 13 cm, and the cut at 8 cm
  from 38k to 175k triangles. Shaders read clustered triangles through `shader/ClusterAccess.hlsli`
  (`ClusterTriangleVertices`, `ClusterTriangleUvs`): the path tracer's `LoadTriangle` (SceneAccess.hlsli), so a
  clustered hit's textures, normal maps (the tangent frame from the triangle's coordinates) and footprint filter
  (`textureFilter`) are the meshes' code, the raster's `LoadTriangle` (RasterAccess.hlsli) and the cutout test
  (`Cutout.hlsli`). Clusters of cutout materials (`Material::IsCutout`; `kClusterCutout` in their slot's counts)
  are built without `kClusterGeometryOpaque`, and their instances (`kClusterInstanceCutout`) enter the TLAS
  without force-opaque: ray queries see those triangles as candidates, which `CandidateIsSolid` alpha-tests (the
  slot from `ClusterHitPrimitive` of the candidate's primitive and geometry index); every other cluster stays
  opaque. The raster draws them in a second dispatch of the same cut (§8.23). `aircli render --cluster-meshes
  [--cluster-cache FILE]` makes any scene's mesh instances clustered meshes (`ClusterSceneMeshes`, SceneFiles.h:
  one per mesh and material, built in parallel in memory or kept in the file, whose fingerprint is the meshes'
  content), so the same textured meshes render clustered and not. The textured scene and sponza (`--lod-error
  0.1`; 256 accumulated frames against the meshes' 8192-sample reference): rmse 0.00414 and 0.0219 (values clamped
  at 4) against the meshes' own 0.00415 and 0.0217, of 8 x 8 blocks' means 0.00044 and 0.00243 against 0.00044
  and 0.00244, the means within 0.03%. At the default cut sponza's blocks differ twice as much, in the shadows
  that plants off screen (cut 4 times coarser) cast on a banner. Accumulated debug views 1 - 3 (normals, base
  colour, roughness): rmse 0.0008 - 0.0028, means equal; the raster first surface against the traced one on
  clustered sponza: 0.03% of the pixels differ (edges). `Cluster_TextureCoordinatesSurviveTheirQuantization`,
  `Cluster_TextureSeamsAreKept`, `Cluster_ErrorsBoundTheTexturesDisplacement` (brute force on a stretched grid),
  `Cluster_ImportKeepsTheCoordinatesOfTexturedParts`, `Cluster_SceneMeshesAreClusteredWithTheirTexturesHeadless`.
- **Cache**: a model's clusters are written next to it (`<file>.clusters`, or
  `ClusterImportOptions::cache`): the groups' blocks, then the metadata; a fingerprint of the source
  files' sizes and times and `kClusterBuilderVersion` makes a stale cache rebuild. The build runs on
  every worker, largest meshes first with at most `buildTriangleBudget` source triangles in flight
  (100 million: memory stays bounded at about 230 bytes of commit per triangle in flight, the geometry's
  room reserved up front; `aircli clusters` reports the peak, `processMemory`), and writes meshes as they
  finish, into `<cache>.partial`, renamed when complete; on Windows that file is opened for this build alone, so a
  second build of the same cache (another process meeting it stale) fails at once rather than writing into it
  (sharing it, two builds would interleave their meshes into a file whose checks pass). A mesh whose allocations
  fail while others are in flight (the machine's commit limit reached) is built again alone at the end; any other
  failure fails the build. A cache in which a mesh with triangles has no clusters is rebuilt: a task's exception
  used to leave its mesh empty in a cache that loaded as complete (14 meshes ran out of memory beside the editor and
  other programs). Zorah (builder 4): 565 s on 24 threads with 80 million in flight and nothing else running (peak
  commit 19.4 GB; builder 3 took
  1446 s beside other work), 60.0 GB of blocks in a 60.7 GB file (57.5 with the source's normals, 69.5
  with builder 3's split vertices), 29.0 million clusters in 1.80 million groups, DAG depth up to 18, the
  coarsest level 259k triangles; the cache is mapped, not read: it opens in 0.4 s. Builder 6 stores the groups
  compressed (§8.33): Zorah's file is 45.8 GB (45.0 GB of blocks), built in 1953 s with `--budget 40` beside other
  work (peak commit 12.2 GB).
- **Import** (`ImportClusteredModel`): glTF with `EXT_meshopt_compression` (decoded by meshoptimizer), buffers mapped
  (Zorah's is 10 GB); normals the file lacks come from the faces (every level's own, above); materials by name
  (`materialFor`) or as `ImportModel` makes them (textures, normal maps, cutouts: `detail::AddGltfMaterials`, shared
  with it, `ClusterImportOptions::maxTextureSize`); the texture coordinates of parts whose material has textures; a
  clustered instance per node, or per place of its `EXT_mesh_gpu_instancing` (`skipNode` leaves some out).
- **Streaming** (each frame, before the features: `GpuScene::framePasses`): the traversal marks the
  groups it would have refined into; read back a few frames later, they are read from the mapped
  cache on Normal-priority tasks (as Background work, at its lower OS priority, other processes keeping
  every core busy starved them: 600 frames streamed in no more than the coarsest levels), coarse before
  fine and once their parents are loading or resident, copied
  into the geometry pool (on D3D12 DirectStorage reads them straight into it instead, decompressed on the GPU:
  §8.33), their CLAS sizes measured on the GPU and, once read back and their parents are
  resident (or built in the same frame), built at places the CPU allocated in the CLAS pool; a load whose
  parent went (no room, no longer needed) is dropped. The feedback names every level the camera needs, so
  a chain of levels streams in together, one round trip of feedback and CLAS sizes (about 7 frames) for
  all of them: when each level waited for the one above to be resident, a camera closing in saw the cut
  refine level by level, popping at each, and a cold start at 2576 x 1683 took 85 frames to settle, now 33.
  The coarsest groups stay resident. A full pool evicts the groups needed longest ago that no resident or
  loading group depends on; loads no feedback needed lately are dropped before their upload or CLAS build.
  Limits (`ClusterSettings`, `--cluster-memory G[,C]` in MiB): the pools from the process's video memory
  budget (`ClusterPoolBytes`: 45% of it split evenly between geometry and CLAS, 6 GiB in all at most: 2.5 GiB
  each of a 12 GB GPU's 11.7 GB budget, 1.9 GiB beside a desktop holding 3400 MiB of the card, §4.5; under some 8 GiB
  70% of what 3 GiB for everything else leave, 1.5 GiB in all at least: everything else
  does not shrink with the budget, and at 5.8 GiB of it `landscape` paged by its brook with pools of 1240 MiB each, 193
  ms a frame, where the 933 MiB each this gives take 29; a
  group's CLAS take 1.0-1.2 times its geometry), but no more than the
  whole geometry takes with room to spare (1.6 times every group's bytes, CLAS by 64 bytes a triangle: the
  vegetation's forms, 77 MiB of geometry and 66 of CLAS many thousand times instanced, took 4.9 GiB of pools,
  and the terrain forest paged at a lower budget, every pass several times slower), 2 million resident
  clusters, 64 MiB uploaded (DirectStorage's reads: what its queue holds) and 4096 groups read per frame. Groups
  streaming in or out bump
  `GpuScene::geometryVersion`, which restarts accumulated images and shadow maps but not the reuse of
  earlier frames: as part of `GpuScene::version` it reset ReSTIR's reservoirs, DLSS's and NRD's history
  and the radiance caches in every frame a moving camera streamed, the image shimmering without any
  temporal reuse and ReSTIR GI's spatial pass taking 19 ms instead of 8 (eight neighbours where a pixel
  has no history); a camera closing in on the courtyard's railings at 2576 x 1683 went from 49 to 43 ms
  of GPU time a frame, 35 standing still.
- **Memory-driven level of detail** (`NextClusterLodScale`): the traversal marks every group too coarse
  for the camera, resident or not, so each feedback holds all its cut needs (every group's parents
  included); their bytes against the pools, or the clusters it picked against the selection (`maxSelected`, 2^21:
  picks beyond it are dropped in the order the traversal's threads come, which bared the terrain forest's oaks of
  their deeper leaf groups under a 20 degree field of view), are `neededFill`. Above 0.9 of a pool, `lodPixels` and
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
  set `lodPixels` and `shadowLodPixels` (`aireditor --lod-error` as aircli's). A scene has a scale of its own on top of
  what they say (`SceneDesc::clusterLodScale`): a level coarser is hardly seen in leaves, whose pictures at an error of
  1 and of 2 pixels differ by noise, while every ray that crosses a crown tests half as many.
- **A moving camera's requests** (`ClusterSettings::motionLod`, the fourth value of `--lod-error`, 0.125; 0 turns
  it off): while the camera moves, the traversal leaves out of its requests the detail its motion carries across
  the view too fast to be seen (`ClusterMotionHides` in `shader/ClusterLod.hlsli`): a group is not marked needed
  when its error is below `motionLod` times how far a frame's motion moves its sphere across the view, in metres at
  the sphere (the translation times the least sine of the angles between the heading and the sphere's directions,
  plus the rotation times the sphere's nearest distance). The error streaming works to is then a share of each
  point's motion on screen, for translation and rotation alike. Only the requests change: what is resident is drawn
  at the set error, the memory-driven scale keeps its rule above, and the cut refines only as requested groups
  arrive. The allowance never grows for a sphere that holds another (a wider, nearer sphere has a smaller least sine
  and distance) and a coarser group's error is at least its children's, so a requested group's parents are
  requested too (`Cluster_MovingCameraLeavesDetailItCannotSeeUnrequested`, 40,000 random pairs among other cases);
  the detail grid's groups (§8.28) are requested regardless. The scene takes the fastest translation and rotation
  of the last 4 frames, so uneven frame times do not toggle requests, and nothing once the camera stands still: a
  stop requests its detail at once (`Cluster_MovingCameraRequestsByItsMotionHeadless`). The report's
  `frames[i].clusters.motionError` (a frame's translation times the share, metres) and `motionPixels` (the
  rotation's share in pixels of the render height). Measured on Zorah with DirectStorage (the setup of §8.33: 60
  frames of motion after a settled start), share 0 against 0.125: moving 5 cm and turning 0.5 degrees a frame
  (`motionPixels` 1.0), 3419 against 670 groups read during the move (112 against 25 MB), frames 65.7 against 65.2
  ms, streaming settled 8 against 9 frames after the stop (571 against 3087 groups read then); 0.25 m and 3 degrees
  (6.0 pixels), 21,088 against 491 groups (669 against 14 MB), frames 72.1 against 67.9 ms (517 against 373 BLAS
  builds a frame), settled 8 against 12 frames after the stop: the 10,497 groups the last view needs come at once,
  read back 3 frames after the stop, started 4096 a frame (`readsPerFrame`, and as many sized: `kMaxSizingPerFrame`
  clusters) and built 5 frames after their start; 1 m and 3 degrees, 34,213 against 820 groups (1.44 GB against
  39 MB), frames 64.5 against 60.6 ms, settled 8 against 9 frames after. Without the share that move left 95
  million triangles resident (CLAS 2.58 GB, near its pool's 2.5 GiB) of which the last view needed a tenth
  (`neededFill` 0.10), so the next move evicts as it streams; with it 45 million. Loads took 4 frames from start
  to build throughout, and the scale stayed 1. A share of 0.25 hid as much as 0.125 on the 0.25 m move (407
  against 491 groups) and settled alike. Flying through Zorah at 0.5 m a frame in the real-time chain (DLSS at
  render scale 0.667, rasterized first surface, `--profile`), shares 0 / 0.125 / 0.5 took 20.1 / 18.2 / 17.0 ms a
  frame (p95 30.9 / 25.9 / 21.7, at most 36.2 / 27.7 / 23.9) and loaded 393 / 87 / 15 groups a frame (at most 2351
  / 440 / 47), 85 / 71 / 35 million triangles resident at the end. Sizing fewer clusters a frame
  (`kMaxSizingPerFrame` 4096 instead of 65,536) spread the share 0.125's loads (at most 250 a frame; p95 24.0 ms, at
  most 26.2) but delayed them (5.0 frames from start to build instead of 3.4; mid-flight, 18% of the pixels showed
  other levels); 16,384 never bound.
- **Level of detail** (`ClusterSeed` / `ClusterTraverse.hlsl`, the test in `shader/ClusterLod.hlsli`): a
  cluster is fine enough when its error, projected at its distance, is below `lodPixels` (`--lod-error
  PIXELS[,SHADOW_PIXELS[,OFFSCREEN_SCALE[,MOTION]]]`, the editor's Scene panel; 1 pixel of the render height:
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
  Where the dynamics' leaves rest (§8.28) the cut is also no coarser than `detailError` metres of world error
  (5 cm, `--detail-error`) whatever the camera sees: the cells of a detail grid round them
  (`ClusterTraversalConstants::detailGrid`, a pyramid of bits the leaves set on the GPU as they move); behind the
  camera a cut 33 cm coarse let leaves through the gaps between its meshes to a valley 80 m below. Instances cut out
  all over (`kClusterInstanceFoliage`: grass, fronds, hedges, which hardly simplify and hold no leaf up) are left out
  of it, as are the shadow maps' cuts (`Cluster_LevelOfDetailIsFineWhereBodiesRest`).
  An instance whose finer groups are all
  fine enough takes its mesh's coarse BLAS (built once from the coarsest clusters), one for which a shared level
  is fine enough that level's (below); the others traverse
  their trees, a wavefront step per level (`DispatchIndirect`), into per-instance ranges of the picked
  list; the instances whose picks changed get a cluster BLAS again (`ClusterHash`, `ClusterScan`,
  `ClusterFill`: below), then the TLAS's descriptors
  (`ClusterInstances.hlsl`) and the TLAS. The TLAS changes in any frame: passes on the compute queue
  that trace it wait for its build (`slots::kSceneTlasBuilt`).
- **A cut that cannot have changed is not built again**: the cut follows from the traversal's view
  constants (but their frame number), the group and slot tables (changed only by a frame's records:
  groups made resident or evicted) and the instances (fixed). A frame where none of them changed
  since the last build keeps that build's cluster BLAS and TLAS (`ClusterStats::builtThisFrame`,
  `frames[i].clusters.built` in aircli's report). The traversal still runs: its feedback drives the
  streaming, and the raster views draw its cut. A still camera of Zorah settled at 2576 x 1683 (DLSS
  Performance) saves the BLAS builds' 1.54 ms and the TLAS's 0.26 ms a frame: 19.7 ms instead of
  21.5. The image is bit for bit the one of a build every frame (`--cluster-validate` builds every
  frame). After a move, the builds go on for the 7 frames streaming takes to catch up. What the cluster operations and the TLAS
  build read by address (the BLAS arguments, the TLAS instances, the CLAS sizes) lives in persistent
  buffers, not transients: aliased placements share addresses, and the debug layer can then neither
  tell which resource an address means (a warning per call) nor check its state.
- **An instance's BLAS stays until its picks change**: every traversed instance has a block of one buffer
  (`Clusters.BlasPool`, `ClusterSettings::blasBytes`, 0: the arena's size; `renderer/ClusterBlasPool.h`)
  holding its cluster BLAS, for a quarter more clusters than it picks, rounded to four sizes per power of
  two (16, 20, 24, 28, 32, 40, ...) and sized by the device (explicit destinations' bound for that many
  CLAS). After the traversal `ClusterHash` sums a 64-bit hash of every pick's slot per instance (a thread
  per pick, the lanes of one instance adding at once: `WaveMatch`). The slot says which cluster: a slot
  holds another group's cluster only frames after its group was evicted (a load takes its slots as it
  uploads and turns resident once its CLAS sizes came back), and in the frame of the eviction every
  instance that picked it picks otherwise or is not traversed (its block's last build is forgotten). `ClusterScan` compares an
  instance's count and hash and its block's generation with what the block was last built from
  (`ClusterBlasBuilt`): it keeps the BLAS, builds it again in its block (explicit destinations) or, while
  no block holds the count, in the frame's arena (implicit destinations; one `ExecuteClusterOperations`
  of both). The blocks follow the counts read back a few frames late: one grows when its count outgrew
  it, shrinks after 60 frames at under half of what it needs, goes after 240 frames untraversed; a full
  pool frees the blocks of the instances idle longest, and freed bytes wait for the frames in flight that
  still trace them (frames in flight + 1). A block's record (address, capacity, generation) reaches the
  GPU with the frame's table records. Building in place rewrites a BLAS that the last frames traced:
  their work precedes this frame's builds on every queue, and the passes that trace this frame's TLAS
  before them (the dynamics', §8.28) read the pool, so the graph orders them first. Hashing inside the
  traversal slowed its steps by a third (few threads, each looping over a group's clusters); after it,
  the hash takes 0.03 ms. Zorah at 1600 x 900 (`raytracing,dlss,tonemap`, 1 spp; the camera moving
  3 cm and 0.2 degrees a frame; `--profile`, the median of the last 150 of 240 frames): 6922 instances
  traversed, 565k clusters picked; a frame builds 163 instances' BLAS again (40 in the arena, 94k
  clusters) and keeps 7320, and the builds take 0.22 ms instead of 1.39 (the frame 17.7 ms instead of
  18.8; the scan 0.005 ms). The pool's 111 MB hold 48 MB of blocks. `--cluster-validate` also checks
  every kept BLAS (its generation, clusters still resident and the same) and every block's build against
  the block (the device's measured size after the explicit build: `GetSizes`); 330 frames of a turning
  camera passed (`Cluster_BlasBlocksFollowTheCounts` steps the blocks on the CPU).
- **A partitioned TLAS instead** (`ClusterSettings::partitionedTlas`, `aircli render --partitioned-tlas`;
  off): DXR's PTLAS (`rhi::PartitionedTlasDesc`, `Device::CreatePartitionedTlas`,
  `CommandList::BuildPartitionedTlas`) persists from build to build and applies operations the GPU wrote,
  in place, building again only the partitions they touch and the top level over them. The scene splits
  its instances at the median of their centres into partitions of at most 256 (`renderer/TlasPartitions.h`;
  thrown balls, which move anywhere, in the global partition). `ClusterTlasOps` writes a frame's
  operations, a thread per instance: a regular instance whose TLAS instance changed (a leaf the dynamics
  moved) is written again; a clustered one is written in the first build only, with explicit bounds (its
  mesh's box: every level keeps the source's vertices), so that an update changes its BLAS without
  building the partition again, and gives one to an instance written without (null until its mesh's
  coarse BLAS exists). It is updated whenever its BLAS changed: another one, or the same built again in
  its block. DXR asks for that update also where the address and the bounds stay; without it the GPU
  hung (TDR) some 50 frames into a moving camera. A world's cells take a partition each (§8.29). The
  images are the same (first hits identical; 2 pixels of 518k differed after 64 accumulated frames) and
  the TLAS builds faster, but tracing it is slower.
  Zorah as above, 46,789 instances in 256 partitions: with the camera moving, a frame writes 8 instances
  and updates 166, and the TLAS takes 0.21 ms instead of 0.33, but tracing 14.27 ms instead of 13.57 (the
  frame 18.6 ms instead of 18.1; with a still camera 14.54 instead of 13.86); with 300k more leaves
  (`--leaves 51,2.3,5,40,300000`, 346k instances) 0.37 ms instead of 1.30, tracing 16.72 instead of 14.99
  (the frame 21.6 instead of 20.6). Neither smaller nor larger partitions (32 - 8192 instances: 0.3 - 1.6
  ms slower to trace), the largest instances in the global partition (1.5 ms slower), partitions split by
  the surface area heuristic (2.4 ms) nor bounds the driver takes from the BLAS closed the gap, and one
  partition of everything traced 2.4 ms slower. So it stays off: it pays only where building the TLAS
  costs more than the slower tracing (`Cluster_PartitionedTlasChangesInPlaceHeadless`,
  `Cluster_PartitionsHoldEveryInstance`).
- **TLAS refits** (`ClusterSettings::tlasRefits`, `aircli render --tlas-refits N`; 32, 0: every build anew): the
  TLAS the GPU builds from its instances (`CommandList::BuildTlasFromBuffer`: the clustered meshes', the dynamics'
  bodies', a terrain's or a sea's own, `SurfaceTlas`, §8.28, §8.30, §8.36) is made with `allowUpdate`, and a frame whose
  instances are the last build's, only their transforms and BLAS changed (cluster BLAS built again, leaves the wind
  moved, the sea's BLAS made every frame), refits that build's tree in
  place (DXR's update, the TLAS its own source) instead of building it anew. An update must take as many instances, and
  the same of them without a BLAS, so `renderer/TlasRefits.h` builds anew in every frame that may change them: the CPU
  wrote instances (a world's cells came or went, slots, hidden or dropped instances, §8.29), the render origin moved,
  the coarse or shared levels were built (instances whose BLAS was null get one), `--cluster-validate`; and after N
  refits in a row, since a refit keeps the tree, whose boxes grow as its instances move apart. The bodies of particles
  (§8.44) grow them far faster, so it is built anew after every eighth birth and, for a second after the last, while
  they fly apart (`ParticleScene::Begin`, `Bodies_BirthsBuildTheTlasAnew`). D3D12 checks a refit's
  count against the last build anew, and the Null device reports a refit without one, of another count or of a TLAS
  made without `allowUpdate` (`NullDevice_TlasRefitsFollowABuildOfAsManyInstances`,
  `Cluster_MovingCameraRefitsTheTlasHeadless`, `Dynamics_MovingBodiesRefitTheTlasOnNull`,
  `World_InstancesThatComeOrGoBuildTheTlasAnewHeadless`); `frames[i].clusters.tlasRefit` marks a frame that refit.
  Measured (RTX 5070, `raytracing,dlss,exposure,tonemap` at 1920 x 1080, render scale 0.667, `raster=1`, `spp=1`,
  the camera moving 5 cm and turning 0.08 degrees a frame, the mean of 120 frames after 100, two runs each): the TLAS
  took 0.25 - 0.29 -> 0.07 ms a frame in `terrain_forest` (a build anew 0.25 - 0.29, a refit 0.065), 0.18 - 0.19 ->
  0.04 in `prop_world` (frames whose cells came or went build anew) and 0.33 - 0.34 -> 0.06 in Zorah (its leaves move
  every frame), and tracing (the path tracer's trace and indirect passes, the dynamics') took no longer, however old
  the tree: up to 120 refits in a row traced as fast as a build anew in the same run. The first hits are the same
  (`debugView=1`, `raster=0`, 90 moving frames): bit for bit in `terrain_forest` and `prop_world`; Zorah's differ in 129
  of 921 600 pixels, fewer than two runs that both build anew (262: its streamed cut and its leaves vary from run to
  run).
- **Shared levels of detail** (`ClusterSettings::sharedLevels`, `sharedTriangles`, `sharedTrianglesPerInstance`;
  `aircli render --shared-levels N[,TRIANGLES[,PER_INSTANCE]]`: 4, 8192, 1024; 0 turns them off): levels between a
  mesh's coarse BLAS and its traversal, built once and shared by its instances as the coarse BLAS is. A level is the
  cut of the mesh's DAG at one object-space error: the clusters whose own error (their `refined` group's, 0 for the
  original triangles) is at most that error and their group's above it, closed like every cut since errors grow up
  the DAG. `renderer::ChooseSharedLevels` takes them coarse to fine, each the coarsest cut with at least twice the
  triangles of the one before (the coarsest groups' the first), for every mesh of two instances or more, none over
  `sharedTriangles` nor `sharedTrianglesPerInstance` times its instances (what a mesh of few instances keeps resident
  should not outweigh the BLAS it saves). `ClusterSeed` gives an instance the coarsest level whose error is fine
  enough within its mesh's fine bounds, which hold every finer group's: fine enough for each of the level's
  clusters, so never coarser than the traversal's cut. The others traverse as before. The scan's verdict is
  `kClusterBlasShared | level` (both high bits, as `kClusterBlasCoarse`), the TLAS takes the level's BLAS
  (`ClusterBlasAddress`) and the raster views' draw list its clusters (mode 1, the level's (group, cluster) pairs).
  The levels' groups stay resident, with every group that must be resident with them (their parents, up to the
  coarsest; fewer levels where that would take more than an eighth of a pool); they stream in after the coarsest
  groups, and once all of them are resident one implicit build makes every level's BLAS (`Clusters.SharedBlas`),
  before which no instance takes one. Zorah: 2597 levels of 764 meshes (27k clusters; 63 MiB of groups always
  resident). At 1600 x 900 as above, a still camera traverses 2529 instances instead of 8316 (5787 take a level),
  the BLAS pool holds 35 MB instead of 46 and the traversal takes 0.216 ms instead of 0.224; the camera moving as
  above or flying in from afar (0.3 m a frame) builds 138 instances' BLAS a frame instead of 164, or 94 instead of
  164, but as many clusters: the cuts that change most are near and large, so the builds take about as long
  (0.297 ms instead of 0.301 flying in), and the frames are 0.3 - 0.7% faster (11.27 ms instead of 11.32). The
  pools, sized once, hold 30 - 40 MB more geometry and 40 - 55 MB more CLAS. It pays where instances are many
  and far, whose traversal and BLAS then scale with the instances near the camera
  (`Cluster_SharedLevelsAreClosedCuts`, `Cluster_SharedLevelsAreBuiltOnceHeadless`).
- **Tools**: `aircli clusters FILE [--cache PATH] [--budget MILLIONS] [--leaf-cards] [--meshes] [--only M,...] [--levels
  M,...] [--check N]` builds or opens a cache and reports it (`--check`: N groups spread over it, their indices in range
  and vertices inside their mesh's bounds; `--leaf-cards`: §8.31; `--only` builds some meshes in memory; `--levels`: per
  level of those meshes, triangles, vertices, errors and the normals' lean from their faces; `texturedClusters`, and
  from a build `uvError` and `textureErrorsRaised`); `aircli render --stream-frames N` (600) renders until streaming
  settles before the measured frames (the report's `clusterStreaming`) and reports `clusters` (resident groups and
  triangles, the pools, picked clusters, overflows), and every measured frame's streaming in `frames[i].clusters` (with
  `--camera-motion`: how far a moving camera's cut lags and how soon it settles; `blasRebuilt`, `blasArena`, `blasKept`,
  `blasClusters`: the instances' BLAS built again and kept; `sharedInstances`: those that took a shared level, and the
  summary's `sharedLevels`, `sharedGeometryBytes`, `sharedReady`; with `--partitioned-tlas`, `tlasWrites` and
  `tlasUpdates`, and the summary's `tlasPartitions` and `tlasGlobalInstances`); `--cluster-validate` reads every BLAS's
  arguments back and checks them against the resident clusters (slow). `aircli triangle-sizes IMAGE.pfm` measures how
  dense a cut looks: a `debugView=20` image gives each triangle a hash colour times its shading, so its regions of one
  chromaticity (`ChromaticityRegions`) are the visible triangles; it reports their count, `pixelsPerTriangle`,
  `medianPixelTriangle` (the triangle the median covered pixel lies in) and the share of covered pixels in triangles of
  at most 2, 8 and 32 pixels (`debugView=18`: clusters). Render the image at the render size without tone mapping or
  upscaling (`--features raytracing --width 1288 --height 842` for the maximized editor under DLSS Performance).
- **Measured** (RTX 5070, 1920 x 1080, `zorah`): streaming settles in 90 frames (3.8 s), 70.3 million
  triangles in 640k clusters resident (CLAS 1.69 GB, geometry 1.38 GB: near the pools' limits), 1.23
  million clusters picked over 9981 traversed instances. The CLAS pool holds 24 bytes per triangle (the
  prebuild bound says 45), a cluster BLAS 44 bytes per CLAS. Real time (`raytracing,tonemap`,
  `accumulate=0`, 1 spp: ReSTIR DI and GI, no denoiser; `--profile`, the mean of the last 30 of 60
  frames after streaming settled): 48.6 ms per frame, of it the trace 24.9 ms and ReSTIR GI 20.1 ms, the
  clusters' passes 3.6 ms (BLAS builds 2.8, the TLAS 0.27, the traversal 0.26). With the builder's
  estimated errors 11.5 million triangles were resident and a frame took 37.8 ms: the estimates had
  coarsened the meshes about six times too early. (Those 1080p figures predate the view's cone and
  the memory-driven scale.) At 2576 x 1683 (the editor maximized; `raytracing,dlss,tonemap`, rendering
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
- **Limits**: Zorah's public export has no texture coordinates (positions only): its materials are made
  from their names, coloured after the demo's published renders and asset sheets: limestone, grey-white and
  green marble, gilded ornament beside bronze grilles, slate and patinated copper roofs, snow on the mountains,
  leather dragon kites, silk ribbons; the textured export was not downloadable). Its decals (dirt blended
  through textures) and its cards of animated reflections are left out: untextured, they were dark slabs over
  the stone and stray quads. The default view's exposure (EV100 12.5) is that of its shaded arcade; views of
  sunlit stone alone take a stop less exposure (13.5), under air hazy enough (aerosol depth 0.25) to pale the sky
  and fade the mountains; at 0.4 the haze veiled the courtyard itself (its shade's darkest pixels at 35 of 255). Its water came two ways: the fountains' as meshes of a water material, made still
  water (a smooth dielectric over a dark base); the ponds' (three reflection ponds, the sunken pond round
  the central fountain) as boxes of a placeholder material whose tops are the surface, where the floating
  bowls rest. `MakeZorahScene` replaces each box by its top face, an ordinary quad of that water marked as
  a mirror (`Material::mirror`): the mirror feature reads ordinary meshes only, so the clustered fountain
  water is no mirror and keeps the path tracer's reflection. The demo's ponds hold water lilies, which the export
  leaves out: `AddLilyPads` (`air/scenes/LilyPads.h`) lays pads on each pond. It keeps clear of what crosses
  the water's level by its bounds (the paving laid over the boxes' margins, the floating bowls), gathers the pads
  in patches along the open water's edges (one per 16 m2 of it, 8 - 19 pads 0.24 - 0.6 m wide) with a few alone,
  and leaves the middle open for the reflections: 234 pads on the long pool and the side ponds. The sunken pond
  round the fountain has none: its curved walls' boxes cover all but 8% of its surface, and a pond less than a
  third open is left bare. Three in ten of the pads not under a flower turn their rims up, here and there or all
  round, showing their red-purple underside; flowers stand by about one pad in five and buds by one in ten, on open
  water: 53 flowers and 20 buds. What the lilies look like comes two ways, laid out alike (the same seed lays the
  same pads, flowers and buds in the same places):
  - **Templates made from photos** (the default when built): `tools/blender/lilies` makes them in Blender from six
    photos of water lilies (Wikimedia Commons, free licences, §8.18); `fetch-scenes lilies` (and `fetch-scenes
    zorah`, which fetches it too) downloads the photos, checks their sha256 and runs Blender headless (28 s) into
    `<assets>/lilies/lilies.glb` with the .blend beside it, and builds again when the scripts change (their hash in
    `.complete`). `lilyphoto.py` (numpy) cuts each pad out of its photo: a leaf score (green, or red for a red
    pad), cuts along lines that keep neighbours out, holes filled and stray parts opened away; the cleft from the
    deepest notch (or given), the pad turned so that its cleft lies along +x; other leaves lying across it cloned
    over; glints filled from around; the light flattened and the median texel's luminance set (wax-green 0.05 -
    0.08 linear, as measured leaves are); a height from the veins' band-pass for the normal map; roughness. Five
    pads (green, scarred, mottled, ruffled and red) with their outlines at 720 angles, the red pad's photo again as
    every pad's underside (veins raised beneath). Petals are straightened out of a white and a pink flower's
    photos (across, from base to tip; a band inside a petal where petals overlap), sepals likewise.
    `build_lilies.py` builds the meshes on those outlines (160 spokes, 14 rings; a gently waved rim, a swell, an
    underside 7 mm below and a rim between), two flat variants of the common pads and a curled one of each
    (`LilyPadCurled_*`), flowers of rounded, cupped petals in four whorls round 64 stamens and a stigma (white and
    pink, open and half open) and two buds (an egg of four sepals; opening, the petals' tip between them), and
    exports them as glTF at unit size (a pad's radius 1, a flower's height 1). `LoadLilyModels` imports the file;
    `AddLilyPads` adopts its meshes, materials and textures once (the first pond) and adds every pad, flower and
    bud as an instance of a template, turned, scaled and lowered to the water: 653 instances of 41 meshes, 2.5
    million triangles instanced, ten materials with textures up to 1024 x 1024. The pads' wax keeps roughness 0.28
    (0.9 - 1.1 of it, rougher where a leaf decays), as the pads below found (at 0.35 - 0.8 leaves seen towards the
    sun at a grazing angle turned paper white; 0.34 brightened such a view by 3%); far pads pale at grazing angles
    by the sky's reflection, as wax does. No measurable cost: the default view 9.38 ms against 9.31 with the pads
    below, a close view of the pool 6.17 against 6.51.
  - **Made here** (the fallback when `lilies.glb` is not built: the log says so and how to build it): twelve
    variants, each an outline (the cleft, the lobes' tips, a wavy rim, older leaves' bites) shared by its mesh and
    its tile of a procedural atlas (2048 x 2048, 4 x 4 tiles of 512 texels, made once per scene in 0.2 s): radial
    veins forking twice with loops along the rim (lighter, and grooves in the normal map), a reddish margin, mottled
    and speckled cultivars, leaf spots, older leaves yellowing and drying from the rim, drops. A pad's mesh (72 x 9
    rings) swells gently; the underside has its own tile, an underside mesh 1.5 mm below. Flowers (four green
    sepals, four whorls of 8, 8, 7 and 6 petals, cream or blushing pink, stamens round the stigma's disc). One mesh
    per pond and one material for all (wax 0.15 - 0.28): 437k triangles at no measurable cost (the default view 9.31
    ms, maximized 19.78, against 9.38 and 19.82 with flat discs, which read as cut-outs).

  `SceneFiles_LilyPadsFloatOnOpenWater` keeps a pond's lilies on its open water, clear of what crosses its level,
  the same for the same seed, and the atlas and material shared by the next pond; `SceneFiles_LilyPadsFromTemplates`
  lays templates (made in memory) where the procedural pads would lie, adopts their meshes, materials and textures
  once and keeps flowers on the water. The CPU reference (`aircli reference`)
  and probegi's triangle voxels leave clustered instances out (its depth source sees them, §8.21);
  clustered meshes do not emit light. A prefix scan
  over the instances in one thread group gave offsets that changed from run to run (not understood):
  the ranges come from atomic adds instead.
- **Validation**: `Cluster_*` (the DAG and its trees; a closed mesh's cuts closed at thresholds across
  its groups' errors, every directed edge matched by its reverse once, and the check failing on a hole;
  the measured errors against brute force; the cache read back; the normal encoding and every level's
  normals close to its faces; the texture coordinates' quantization, seams and displacement; the range
  allocator; a scene's instances; streaming and the TLAS on the Null backend, and the raster passes of
  §8.23; the level of detail's view cone on the CPU and the memory-driven scale's steps); on the GPU
  `--cluster-validate`, and after a change to streaming or the level of detail a maximized-editor size
  (`--width 2576 --height 1683 --render-scale 0.5`, the editor's DLSS Auto there: Performance):
  `clusterStreaming.settled` and `lodScale`.

### 8.23 Rasterized first surface and the sun's shadow maps

`raytracing.raster` (off by default; real time and accumulating) takes the camera rays' first hits from a
visibility buffer rasterized each frame instead of tracing them, and lights those surfaces by the sun
through cascaded shadow maps. Everything else (the sun's light itself, other lights, every later bounce,
ReSTIR, the denoisers' guides) stays the path tracer's: a frame differs from a traced one only by its
sun shadows at the first surface. Files, in `src/renderer`: `PrimaryRaster.*`, `RasterSettings.h`,
`shaders/raster/Raster*.hlsl`, `RasterShared.h`, `RasterShadows.hlsli`; the RHI's raster passes (§3.1). The sun's
maps are virtual shadow maps by default (§8.32); `virtualShadows=0` takes the cascades described here.

| Pass | What it does |
|---|---|
| `Raster.CullArgs` | the culls' dispatches, a thread per entry of the lists they cull (the cuts' counts) |
| `Raster.Cull` | Compute, clustered scenes: the camera's cut (`slots::kClusterDrawList`, the TLAS's) into its view, those behind last frame's depth pyramid deferred; the shadow cut into the cascades it touches; the mesh instances' meshlets into the camera's lists of their own |
| `Raster.Args` | the lists' mesh dispatches (rows of 32768 groups; two groups a cluster that splits in halves), and the late cull's over the deferred entries |
| `Raster.Visibility` | RG32_UINT (scene instance + 1, `HitInfo::primitive`) and depth: mesh instances as meshlets (or by vertex pulling), clusters by mesh shaders (in halves where they split) |
| `Raster.Hzb` | a pass per mip: the depth's pyramid, each texel the farthest of the 2 x 2 below |
| `Raster.CullLate`, `Raster.ArgsLate`, `Raster.VisibilityLate` | the deferred clusters the pyramid does not hide, drawn into the same targets |
| `ShadowCascades.Render` | depth only, a layer per cascade, when the maps changed |

- **Visibility**: mesh instances are culled by their world boxes on the CPU and drawn without an input
  layout (`RasterInstance.hlsl`: `SV_VertexID` walks the index buffer; cutouts discarded with
  `SV_Barycentrics`). Clustered instances draw the same cut as their BLAS, by mesh shaders (`RasterClusters.hlsli`:
  the positions and 8-bit indices from the geometry pool, the hit's `ClusterHitPrimitive` per primitive), so raster
  and rays see the same geometry. Their thread groups have 64 threads (`kRasterMeshThreads`): with 128 the visibility
  passes of `terrain_forest` took 6 - 8% longer (its first surfaces 4.59 / 5.04 ms in two rounds, 4.30 / 4.65 with
  64; with 32 as long as with 64). A cluster's slot comes from
  the cut's table (`slots::kClusterSlots`, in the draw's constants) beside its instance, not through the instance's
  descriptor after it: the vertices wait for one load less (the visibility passes of `terrain_forest` 4.89 -> 4.77 ms,
  the same triangle ids). In a scene with clusters
  of cutout materials (§8.22) the camera's clusters are drawn through a pixel shader that alpha-tests the triangles of
  cutout materials (`RasterClusterIdsCutout.hlsl`; the others' carry no material, `kInvalidIndex`, and skip the test),
  a cascade's cutouts by a second dispatch of their own (`RasterClusterCutout.hlsl`). A discard that no pixel takes,
  in the opaque clusters' pixel shader, left `terrain_forest`'s first surfaces as they were (4.62 against 4.59 ms):
  that the test may discard, its depth then written after it, costs nothing measurable there. The camera has
  reversed infinite depth and the trace's jitter in its projection: a pixel centre samples the ray the
  kernel would trace. The kernel (`kFlagRaster`) rebuilds the hit from the ids (`RasterHit`: the ray
  against that triangle, barycentrics clamped) and traces where the buffer is empty.
- **Plants that sway** (`ClusterInstance::sway`, §8.31): the mesh shaders move the vertices of clusters whose instance
  has `kInstanceSways` by the frame's wind, `Raster.Cull` widens their bounds by the farthest they may go, and the passes
  that make a hit again move its triangle alike, so everything read from the camera's first surface agrees with the
  picture; the acceleration structures and the sun's maps hold the plants at rest.
- **Halves**: where the visibility passes' time goes, in `terrain_forest` with occlusion culling off (every cluster in
  the frustum drawn, 9.4 ms with groups of 128 threads): launching the groups and reading their entries and slots took
  1.2 ms (a mesh shader that outputs nothing), the vertices (positions, transforms, texture coordinates and their
  outputs) 5.5 ms (one that outputs no triangle), the triangles 2.7 ms, and rasterizing them with the pixel shaders
  nothing measurable (degenerate triangles took as long). The outputs a group declares, sized for a whole cluster (256
  vertices, 128 triangles), limit how many groups run at once: at the same work, half of them took the pass 5.8 -> 3.3
  ms. So the camera's clusters that split in halves are drawn by two groups each with half the outputs
  (`RasterClusterHalves.hlsl`, `RasterClusters.hlsli` with `AIR_RASTER_HALVES`): the first takes the cluster's first
  64 triangles and first 128 vertices, the second its other triangles and last 128 vertices, both all of them where it
  has no more (`ClusterHalfFirstVertex`). A cluster splits so (`kClusterHalves`, a flag of its slot's counts that
  `ClusterUpdate` adds from its triangles in the pool when it writes the slot) when every triangle's corners lie within
  its half's vertices (`ClusterTriangleInHalf`): leaf cards do at every level (a card's two triangles use its own four
  vertices, numbered in the order of their first use), as do clusters of at most 128 vertices, the terrain's 81 and
  most closed meshes' (`Cluster_LeafCardClustersSplitInHalves`; every cluster of the forests drawn in halves, the
  triangles of those that do not split left out, showed in 3 - 4 of 921 600 pixels of their triangle ids). The camera's
  cluster lists take those that split from their start (two groups each, `Raster.Args`; at most 2^21, a mesh dispatch's
  2^22 groups) and the others from their end, of every material both; the cascades' stay parted by material.
  Measured as the TLAS refits were (§8.22, still and moving cameras), the 64 threads, the culls' dispatches (below) and
  the halves together took `terrain_forest`'s first surfaces 4.72 -> 3.17 ms still and 4.69 -> 3.21 moving (with the
  refits, its frame 19.2 -> 17.5 and 21.0 -> 19.3 ms), Zorah's 1.45 -> 1.06 and 1.47 -> 1.03, `prop_world`'s 0.19 ->
  0.10 (the culls' mostly). The triangle ids (`debugView=20`) of `terrain_forest`, `forest` and `prop_world` differ from
  the whole clusters' in 0 - 2 of 921 600 pixels, still and moving, where two runs of one build differ in 0 - 1, and the
  normals (`debugView=1`) of `terrain_forest` and `forest` in 0 - 1; Zorah's ids in 1.0% of them, fewer than two runs
  of one build (1.2%: its streamed cut and its leaves vary from run to run).
- **Meshlets** (`rasterMeshlets`, on; where mesh shaders run): the mesh instances are culled on the GPU like the
  clusters and drawn by a mesh shader of their own (`RasterMeshlets.hlsl`). Each mesh drawn is cut once, on the CPU,
  into meshlets (`RasterMeshlets.h`): runs of at most 128 of its triangles in their order, using at most 256
  vertices, each with a sphere around its vertices; a meshlet's triangle t is its mesh's `firstTriangle + t`, so the
  ids stay the rays'. Every instance lists its mesh's meshlets (scene instance, meshlet; a flag marks an instance of a
  cutout material), and `Raster.Cull` takes them with the camera's clusters: the frustum, the depth pyramid's two
  passes, into a list (and a late list) of their own, hidden instances (leaves before their first step, balls not
  thrown) left out. A thread group loads and transforms each of a meshlet's vertices once, where the vertex shader
  walking the index buffer (`rasterMeshlets=0`, culled by world boxes on the CPU) loads every corner and draws every
  instance the CPU's boxes keep. The cascades still draw the instances the CPU culls. Zorah's 30 573 mesh instances
  (some 30 000 leaves of 530 - 840 triangles, 22.7 million triangles in all) took 8.3 ms of the visibility pass at
  1280 x 720 drawn whole; as meshlets 2.7 ms, the frame 27.5 -> 21.9 ms (moving 27.2 -> 22.1 ms). The triangle ids
  of `sponza` differ from vertex pulling's in 3 of 921 600 pixels, with 3000 fallen leaves and two balls in 13 (depth
  ties); the opaque meshlets and clusters draw before the cutouts of either.
- **Occlusion culling** (`rasterOcclusion`, on): two passes. The early pass draws the clusters in
  front of last frame's depth pyramid as last frame's camera saw it and defers the others; the
  pyramid of the early depth then tests the deferred ones, and the late pass draws those it does not
  hide. A cluster's bound is its own sphere (`slots::kClusterSlotSpheres`, 16 bytes per slot: the centre of its
  vertices' box and its farthest vertex, made by `ClusterUpdate` from the geometry pool when the slot is written, a
  thread group per record). Its group's sphere, which holds every cluster of the group, dilated borders included,
  hid less: the visibility passes (early and late) of `terrain_forest` took 6.6 ms with the groups' spheres and 5.0
  with the clusters' own (moving 6.4 -> 4.7, `forest` 4.6 -> 3.8, Zorah 2.9 -> 1.5; the frames 0.9 - 1.8 ms shorter).
  The image does not change: the forests' triangle ids are the same still, moving and flying, close to the foliage
  and inside it (but for a pixel, a depth tie, which flips between two runs of one build too), and so is Zorah's
  first-hit depth still and moving (its normals differ in 213 and 32 of 921 600 pixels, where coplanar surfaces tie
  and are drawn in another order; two runs of one build: 187 and 3). Flying through Zorah at 30 m/s, the cut depends
  on when the streamed groups arrive: runs with the spheres and without differ no more than runs of one build, and one
  such pair had the same depth in all 39 frames compared. The early pass defers more of what shows through the leaves'
  holes, which move with the jitter: the late pass took 0.3 -> 0.8 ms of that. The rectangle a bound's sphere covers on
  the screen (exact: per clip row the roots of a quadratic, and its nearest depth likewise, where its box's corners
  reached further) is read at the mip whose texels are a quarter of it at least, 5 x 5 of them at most: against the
  box's corners on 2 x 2 texels as large as it, `terrain_forest`'s first surfaces took 5.4 -> 4.8 ms still and moving
  (1920 x 1080, render scale 0.667; 4.9 with 3 x 3 texels half as large), the late pass 0.15 ms more of them, and the
  frame 0.5 - 0.7 ms less; Zorah's 1.9 -> 1.4 ms moving (still 0 - 0.2 ms less), `prop_world`'s 0.02 ms more (the
  culling's reads). The forests' first-hit normals stay the same, still and moving (but for 1 - 2 pixels of depth ties).
  Bounds reaching behind the camera or off the last frame's screen are drawn early. After the render origin moved
  (§8.29) the early pass reads the pyramid through last frame's view moved with it (its clip rows' and
  planes' offsets by the move), so the frame that moves it culls as well as the others (`terrain_forest` flown
  across a move of 1024 m: that frame's early and late passes took 7.6 ms without, every box then off last frame's
  screen and drawn early, and 5.5 ms with it, as the frames around). A list's entries of cutout
  materials fill its room from its end, counted apart (`kRasterCounts`; the camera's cluster lists part theirs by
  halves instead, above): the opaque draw and the alpha-tested
  one each launch only their own thread groups, where each launched every group of the list and those of the other
  kind output nothing: `terrain_forest`'s 674 000 clusters, mostly leaves, took 9.1 ms of the visibility pass at
  1280 x 720, now 6.1 ms (`forest` 6.5 -> 4.3 ms). The culls launch a thread per entry of the lists they cull, as many
  as the cuts hold (`Raster.CullArgs` writes their dispatches from the cuts' counts, `Raster.Args` the late
  cull's from the deferred count), where they launched the lists' room: some 131 000 groups each in `terrain_forest`,
  nearly all of them empty, more than the 65 535 a dimension of a dispatch may hold (the Null device checks every
  dispatch's group counts, `NullDevice_ValidatesDispatchGroupCounts`). The culls took 0.22 -> 0.14 ms there and the
  late one 0.12 -> 0.045 ms, the triangle ids and normals the same. Only this frame's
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
- **Tried and dropped** (`terrain_forest`, the visibility pass at 1280 x 720): culling back faces. Every back face
  culled by the pipelines' cull mode (more than could be: the leaves' backs went missing too) took 6.12 ms against
  6.13: the clusters of cutout materials (the leaves, double-sided) take 5.3 ms of the pass (without them it took
  0.8 ms), so culling closed meshes' clusters that face away by cones of their normals could save little of the rest.
- **Limits**: D3D12 (the raster shaders are DXIL only; mesh shaders for clusters); without the
  pipelines the first surface is traced. Shadow maps for the sun only; triangle lights keep their
  traced shadow rays. Small shadows far away are
  lost: the bias that covers the casters' coarser cut (5 pixels of view distance: half a metre at 150 m)
  is deeper than the reliefs there, so in Zorah's courtyard (the palace 100 m and more away) the maps
  let 10% more of the sun's direct light through than traced shadow rays (`debugView=8`, 2576 x 1683);
  near the camera only the thin contact shadows of crevices differ. A short traced ray towards the sun
  could give them back (not done).
- **Validation**: `Raster_MeshesDrawWithTheSunsShadowMapsHeadless` and
  `Cluster_RasterDrawsTheCutInTwoPassesHeadless` (the passes, the cache, no validation errors on the
  Null backend); on the GPU, `--set raytracing.rasterShadows=0` against `raytracing.raster=0` (the same
  light) and `rasterOcclusion=0` against `=1` (the same image, compare a debug view such as normals).

### 8.24 Screen-space reflections

`src/features/ssr`: the first surface's specular indirect light from the depth buffer, where a GI that adds the
indirect light at the first surface leaves its specular lobe to another feature: `--features
raytracing,probegi,ssr,taa,tonemap` (before `nrd` / `taa`). A diffuse-only GI with screen-space reflections for
the specular light is the usual split of a renderer without ray tracing hardware; probegi's own specular light
(the probes' GGX lobes and its traced reflections) flickered more than its diffuse light.

- **Hand-over** (`slots::kExternalSpecular`): ssr consumes it; probegi then adds the diffuse lobe alone (its
  reflection rays and the probes' specular lobes are skipped, `kGiExternalSpecular`), sets the value to 1 and
  publishes its irradiance (`slots::kIndirectIrradiance`, times `kIndirectIrradianceScale`: the pixels' as its
  composite made it, at their own normals and under their own occlusion, §8.21; the fallback then keeps the
  folds and contacts the diffuse light has). Without that
  value ssr stands aside (the frame has its specular light already); `ssr.enabled=0` gives probegi its
  specular lobe back.
- **Rays** (`SsrTrace`): one per 2 x 2 pixels, from one of the four in turn, for surfaces smoother than
  `maxRoughness` (0.6, fading over `roughnessFade` 0.15): a direction from the pixel's GGX lobe (visible
  normals; the mirror direction below 0.05), marched over the depth buffer in screen space (`steps` 32,
  growing towards the end, up to `reach` half the image's width; depth interpolated as 1 / z), the step that
  went behind a surface refined by bisection (the renderer's `ScreenMarch.hlsli`, which the hybrid's reflections
  march with too, §8.35). A hit within `thickness` (3% of the view depth) behind the
  surface there, on its front, takes the light the frame shows there without its emission: this frame's
  direct light and diffuse GI (probegi has composed it; the specular light is not yet in). A ray that leaves
  the image, goes behind something or meets a back takes the fallback, the GI's irradiance / pi at the pixel,
  as do hits within 5% of the image's height of its border, in part.
- **Resolve, history, composite** (`SsrResolve`, `SsrTemporal`, `SsrComposite`): as probegi's traced
  reflections, every pixel takes the 3 x 3 rays around weighed by its own lobe's density towards each hit over
  the density it was drawn with (Stachowiak 2015) and by how well their surfaces fit; a history that follows the
  surface (motion vectors, last frame's view depth) blends in 20% a frame, clipped to the 3 x 3 neighbourhood's
  mean +- 1 (mirrors) to 3 (at `maxRoughness`) deviations. The light, the rays' fading into the fallback with
  roughness, times the specular albedo (the split sum's) is added to `sceneColor` and to `kSpecularSignal`.
  `ssr.view=1` shows the light alone (`raytracing.debugView=17` is its reference), `2` the rays: green hits,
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
- **Under a view of the GI**: where probegi shows a view of its light instead of the frame (its irradiance, its GI
  alone: `slots::kFrameIsView`), the composite adds nothing over it (it added its specular light, and its noise,
  to what read as the irradiance); the other passes run on, their history kept, and a view of ssr's own
  (`ssr.view`) still replaces the frame. The irradiance view under ssr still differs from probegi's alone: there its
  probes trace every second frame, alone every frame, for its own reflections.
- **Measured** (sponza 1280 x 720, rasterized, the depth source, against probegi's specular light): the
  specular light's mean 0.99 of the reference (probegi's 1.00), per ninth of the image 0.77 - 1.31 (0.91 -
  1.20: sponza is mostly rougher than 0.6, where the fallback's irradiance has no direction); its pixels
  flickering (more than 4 of 255 in 4 of 15 still frames) 0.09% against 0.42%; moving 1 cm a frame, single
  pixels off their neighbourhood against a still camera there 0.19% against 0.47%. The lit frame's flicker is
  the direct light's (1.14% either way). `material_grid`: 1.07 against 1.11; the smooth spheres' lower halves
  reflect the floor, their upper halves, facing what the image does not show, take the fallback. Cost 0.16 ms
  (trace 0.035, resolve 0.085), probegi 0.27 ms less (RTX 5070).
- **Limits**: only what the image shows is reflected (what is behind the camera or off screen: the fallback,
  which has no direction, so a mirror shows the average light around instead of its surroundings); no air
  between the surface and what it reflects; one ray per 4 pixels, so rough surfaces up to `maxRoughness` are
  noisy before the history.
- **Validation**: `Ssr_TakesTheSpecularLightFromProbeGi`, `Ssr_StandsAsideWithoutAnExternalGi`,
  `Ssr_AddsToTheDenoisersSpecularSignal` (Null backend); on the GPU `ssr.view=1` against
  `raytracing.debugView=17` accumulated.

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
- **Without Blender's window**: `python3 tools/air.py blender-export X.blend X.glb` (`tools/blender/export.py`,
  run with `--factory-startup`; it enables the add-on itself). `air.py` finds Blender through `AIR_BLENDER`,
  the PATH or its installer's registry entry.
- **Assets built in Blender**: `fetch-scenes` also runs scripts that build an asset in Blender rather than
  download it: `tools/blender/lilies/build_lilies.py` makes Zorah's water lilies from photos (§8.22) and
  `tools/blender/leaves/build_leaves.py` the dynamics' fallen leaves (§8.28), with no add-on and no window
  (`--background --factory-startup`; meshes from numpy arrays, images from pixels, the exporter's options filtered
  to those its version knows), into a glTF the renderer imports like any other. Scripts they share
  (`leaves` uses the lilies' `lilyphoto.py`) are part of the asset's hash, so either change builds it again.
- **Validation**: `SceneFiles_ModelScene` (a file as the add-on writes it: camera, sun, settings, lights,
  material extras, an image in a buffer), `Editor_ReloadsAChangedModelFile`.

### 8.27 Exposure: eye adaptation and local exposure

`src/features/exposure`, in the Post stage before `tonemap` (`--features raytracing,dlss,exposure,tonemap`; the
editor's chain has it). The path tracer exposes its radiance with the camera's EV100 (`slots::kExposure`), one
exposure for every view of a scene, and one view can hold more light than one exposure shows: Zorah's first view
looks from a shaded arcade (315 nits) through an arch at sunlit stone (8000 nits) and snow (10000), 8 stops; at
the arcade's EV100 the stone is white, at the stone's the arcade black. exposure measures the output in nits
again (dividing by `kExposure`) and exposes it anew, in place:

- **Metering** (`ExposureMeasure`, `ExposureAdapt`): a histogram of the pixels' log2 luminance from -12 to 20
  (an eighth of a stop a bin). Pixels without light (the bottom of the range) and pixels more than 12 stops
  darker than the metering's upper end are left out: the void around `cornell_box`, which DLSS leaves at 6e-4
  nits instead of 0, held 44% of the pixels and pulled the exposure 6.5 stops up. The geometric mean L of the
  pixels between `meterLow` (0.1) and `meterHigh` (0.9) of the rest is exposed to middle grey: EV100 =
  log2(L / (1.2 x 0.18)), clamped to `minEv100` / `maxEv100` (-6 / 20), less `compensation` stops (0.5:
  tonemap's ACES curve shows middle grey, 0.18, at 0.11; half a stop more shows the metered luminance at 0.17).
- **Highlight protection** (`highlightStops`, 1): the brighter half of the pixels (ranked between 0.5 and 0.98,
  the sun's disc and glints left out) is metered too, and its geometric mean B may lie at most `highlightStops`
  above L: the EV100 is at least log2(B / (1.2 x 0.18)) - `highlightStops`. A view from shade at sunlit stone
  was exposed for its shade: Zorah's first view metered 10.0, and its sunlit floors beyond the arch, the glass
  roof and the sky, pressed down by the local exposure, read as a grey-white veil over the upper half of the
  image. Its brighter half lies 1.7 stops above L (the view turned left towards the sunlit walls, 2.0), a view
  of sunlit stone alone or of shade alone about 0.9 (the palace, the dome, a shaded bay): those keep their
  metering, and the arcade is exposed 0.7 stops darker. 8 switches it off.
- **Adaptation**: the adapted EV100 stays on the GPU (`ExposureState`, written by one group) and moves towards
  the metered one by 1 - exp(-rate dt): `lightAdaptation` 3 per second when the scene brightens,
  `darkAdaptation` 1 when it darkens; dt is the time between frames (at most 0.25 s) or `timeStep`. Until the
  camera first moves after a start or a reset of the history (`kHistoryReset`; and for the first 8 frames,
  while a denoiser or an accumulation settles) the exposure takes the metered value at once: a still view's
  exposure does not depend on how fast its frames came, so renders of a still camera are deterministic, and a
  setting changed in the editor shows at once. A moving camera's frames follow the frame times unless
  `timeStep` is set.
- **Local exposure** (`ExposureBlurXY`, `ExposureBlurZ`, `ExposureApply`; the bilateral grid of Chen, Paris and
  Durand 2007): Measure also writes a grid of the frame's log luminance, square cells of a 32nd of the image's
  height and slices of half a stop, per slice the fraction of the cell's pixels in it and their mean log
  luminance. A 5 x 5 binomial filter across the image (a standard deviation of one cell) and a Gaussian of
  `edgeStops` (1.5) along luminance smooth it; sampled at a pixel's place and its own luminance (trilinear), it
  gives the smoothed luminance of the pixel's region, the base (Durand and Dorsey 2002). Pixels some stops apart
  across an edge belong to different regions, so no halo crosses the edge (the arch against the sky, a shadow's
  edge on sunlit paving). The base's distance from middle grey at the adapted exposure is scaled by
  `highlightContrast` (0.6) above it up to `highlightKnee` (2) stops, by `kneeContrast` (0.25) beyond, and by
  `shadowContrast` (0.85) below it, the pixel's distance from its base by `detailStrength` (1). 0.4 pressed the
  sunlit parts of a shaded view to grey: the brightest 5% of Zorah's arcade showed at 160 of 255 where the demo's
  frame shows them at 239 (now 223). The knee is for what lies far above the view's metering: seen from Zorah's
  shaded arcade the sunlit palace lies 3 stops up, and at 0.6 all the way its dome glowed at 215 (1920 x 1080
  frame, display values); a lower `highlightContrast` (0.45: 193) took the arcade's own sunlit parts down with it
  (its brightest 5%: 169 to 151), the knee leaves them at 164 and the dome at 186. `edgeStops` 1 made the
  dome's lit and shaded sides (1 - 2 stops apart) two regions, whose difference the compression took away (the
  dome flat and grey: 5 - 95% of its values within 160 - 206); at 1.5 (the luminance blur reaching 3 of them,
  `kGridBlurRadius`) they are one region and keep their contrast as detail (156 - 210; the demo's frame 169 - 234),
  while sun against shade (3 stops and more: the arch before the palace) stays apart: no halo. Views metered in
  the sun keep their mean (Zorah's courtyard 99.5 to 98.4, sponza 90.8 to 90.3, cumulus 102.5 to 101.3) and their
  brightest 1% their detail (243 to 212, 230 to 197).
- **Views and status**: `exposure.view=1` shows the bases, `2` the local change in display colours (blue
  where it darkens, red where it brightens, fully at 4 stops; the output is then marked display-referred). The
  status: `ev100` (adapted), `targetEv100` (metered), `luminance` (the metered mean, nits), read back from the
  GPU the frames in flight plus 2 frames late (a report of fewer frames has none), and `cameraEv100`,
  `adapting` (moving towards the metered value over time) and `applied`.
- **Stands aside** in display-referred debug views (`kOutputIsDisplay`) and in the white furnace (its 0.18
  must show as rendered); with `autoExposure=0` and `local=0` it adds no pass, and with `autoExposure=0` alone
  the camera's exposure stays and only the local exposure applies.
- **Measured** (1280 x 720, `raytracing,dlss,exposure,tonemap`, still cameras; without the highlight
  protection in parentheses where it differs, the camera's EV100 in brackets): Zorah's first view 10.7 (10.0),
  its palace 13.7, courtyard 13.9 and north pond 13.6 (13.1) [12.5]; sponza 9.9 (9.7) [11], picapica 14.6 (14.5)
  [14], sunset 11.5 (11.3) [11.5], cornell_box 5.7 [8; the same accumulated, 5.7]. Zorah's arcade is now bright
  and the stone beyond its arch, white at the camera's exposure, keeps its detail, as do the sunlit views that
  were washed out at 12.5. Walking out of the arcade into the courtyard (0.25 m a frame for 80 frames,
  `timeStep` 1/30 s), the exposure followed from 10.7 to 12.8 and settled within a second after the walk; the
  frames' mean display value stayed within 0.36 - 0.39. Cost at 2560 x 1440: 0.13 ms (Measure 0.068, Apply 0.038,
  the grid's filters 0.009, Adapt 0.010; tonemap 0.033), RTX 5070.
- **Limits**: the producers of the frame still expose it with the camera's EV100 (a far wrong EV100 costs
  only half floats' precision, some 30 stops wide); regions smaller than a few cells are compressed with their
  surroundings; `highlightContrast` much below 0.6 flattens sunlit views towards grey, and `edgeStops` at 1
  flattens sunlit objects seen from the shade; the local exposure
  follows each frame without a history of its own (it is as steady as the denoised frame it reads).
- **Validation**: `Exposure_RunsBeforeTonemap`, `Exposure_LeavesOutWhatIsSwitchedOff`,
  `Exposure_HighlightProtectionKeepsThePasses`, `Exposure_StandsAsideForDisplayViewsAndTheFurnace`,
  `Exposure_ViewsAtAnyOutputSize` (Null backend); on the
  GPU the status's `targetEv100` of the views above, the bases (`view=1`) following edges, and halos looked for
  at sunlit edges.

### 8.28 Dynamics: wind, fallen leaves and what pushes them

Dry leaves that lie on a scene's ground, blown about by the wind and kicked aside by feet and thrown balls. They are
bodies of one emitter of the scene's particles (§8.44, `ParticleBody::Plate`), and as such instances of the scene (a
mesh, a material, a transform): a simulation on the GPU moves their transforms every frame, tracing the scene for what
holds them up, and the scene's TLAS is built again (refit, §8.22) in every frame they may have moved.
Files: `renderer/Dynamics.h` (the wind, the balls, the walker, scene building), `renderer/Wind.h`,
`shader/DynamicsShared.h`, `shader/DynamicsStep.hlsli` (the balls' and the feet's steps, C++ and HLSL alike),
`shader/LeafStep.hlsli` (a leaf's), `shader/WindField.hlsli`, `src/renderer/src/Dynamics.cpp`, `DynamicScene.*` (the
frame's passes), `shaders/DynamicsBodies.hlsl`, `ParticleBodies.hlsl` (the leaves' among all bodies);
`tools/blender/leaves` (the leaves' templates).

- **Description** (`SceneDesc::dynamics`, `ValidateDynamics`): the wind; instances `[firstBall, firstBall +
  ballCount)` (at most 8) are balls to throw (`Scene::Throw`), out of sight until thrown; `walker` puts two feet under
  the camera. The leaves are the emitter named `leaves` of `SceneDesc::particles` (`FindLeaves`, `ValidateBodies`):
  its instances `[firstInstance, firstInstance + instanceCount)`, the last of the scene but for the balls, are meshes
  lying in the x-z plane round their middle, upper side +y, placed by a rotation, a uniform scale and a translation. A
  leaf lies where it is until stirred; one in `dropped` falls in the first frame onto the first surface below it within
  its `reach` (none within: lost, hidden). `bodyDensity` (`kLeafDensity`, 0.08 kg per square metre of one side) gives
  each leaf's mass from its area.
- **The wind** (`Wind`, `WindField.hlsli`): a mean speed at 2 m above the ground whose share falls logarithmically
  towards the ground (never below a floor among the leaves), gusts (travelling waves of the speed, `gustiness`,
  25 m long) and eddies (Fourier modes whose velocities are perpendicular to their wave vectors: the flow is free of
  divergence, `turbulence`, 4 m to 0.4 m). The modes' phases drift with the mean wind and churn as it goes; the CPU
  accumulates that motion in double precision (`WindClock`), so the patterns move with the air and a change of the
  wind never makes them jump. The same code runs on the CPU (the tests) and the GPU.
- **A leaf** (`LeafStep.hlsli`): a thin rigid plate of its mesh's shape (`LeafShapeOf`: half its extents along x
  and z, how far its rim rises above its middle, one side's area: a mesh of two layers counts once). In the air
  (quasi-steady): a normal force growing with the angle of attack at a centre of pressure that moves from a quarter
  chord upstream at grazing incidence to the middle face-on (a falling leaf turns broadside, flutters and glides
  from side to side: 1.0 - 1.4 s from 1.5 m, up to 0.5 m aside), skin friction, its curl's form drag, its spin's drag
  and the eddies' flutter. Near the ground the air over a raised rim lifts it and turns it over. On the ground it rests
  on its middle and four points of its rim at its own height (1.5 - 7.5 mm, so that leaves lying over each other do
  not cut through each other: leaves do not collide with each other), settles flat on whichever side is down, bridges
  a gap narrower than itself (paving's joints, a grate), tips off a ledge, and slides against Coulomb friction: it
  stirs once the air's drag beats friction, a curled leaf in a lighter wind than a flat one (in the editor's terms,
  from about 4 m/s at 2 m they slide, from about 7 m/s they fly). A leaf lying still for 0.5 s sleeps: no step and no
  ground ray until wind, a collider or rising water can move it, apart from the periodic support check. Lying still
  includes resting on the ground slower than 4 cm/s. Where nothing stirs the leaf, touching the ground slower than
  0.5 m/s or staying in place also counts. For an unstirred leaf a jolt or hop below 1 m/s neither counts nor ends
  its rest. A leaf bridged an opening in one step and fell into it in the next, and two wedged in a drain jolted
  on the spot, so that in still air Zorah never stopped moving (every frame built the TLAS again and restarted
  an accumulation). On a slope too steep for friction a leaf soon exceeds the settling speed. A leaf in the air
  for 3 s with no ground within 30 m below it has fallen through a gap or off the scene's edge. It is lost
  (Zorah's bounds reach 1.7 km down, past its mountains. Leaves fell towards them for some twenty minutes).
- **Colliders** (`DynamicsBodies.hlsl`, one group): beach balls (the thrown radius, 0.45 kg, bounce 0.55, rolling
  resistance; asleep after 1 s at rest) and the walker's feet, spheres of 4.5 cm that step a stride of 1.4 m on the
  ground under the camera when it is within 2.5 m of it (lifted 8 cm, 11 cm either side of the hips; a camera that
  jumps more than 2 m starts a new walk), or along `--walker-path` whatever the camera does. A collider pushes the
  leaves it meets off and along, tumbling them, and the air it pushes aside (the flow round a moving sphere and its
  wake) stirs the leaves near it.
- **A frame** (`DynamicScene::AddFramePasses`, before the features): `Dynamics.Bodies`, then `Particles.Bodies` (a
  thread per body, §8.44: dropped leaves put down, sleepers woken, the awake stepped, the moved ones' `InstanceData`
  and TLAS instances written), then the TLAS from the instances as moved (`Dynamics.BuildTlas`, or the clustered
  scene's `Clusters.BuildTlas`, which builds it every frame), and `Dynamics.Readback` (the balls, read back the frames
  in flight plus one later: `DynamicsStats`; the bodies' counts come back with the particles', `ParticleStats`). The
  steps trace the TLAS the frame before built, with
  `kRayMaskStatic`: leaves and balls carry masks of their own, and foliage (`Material::IsFoliage`: cut-outs, and
  materials marked `foliage`, loose blades and cards) has its own too, which the leaves settle through. A frame
  simulates the time `Scene::SetTimeStep` gives (aircli `--sim-step`, 1/60 s; the editor's wall time between frames),
  at most 50 ms of it, in steps of at most 1/240 s (up to 8). A frame changes nothing when nothing was awake at the
  last readback and nothing could stir it (no wind, waves, feet or throw): no steps, no TLAS build, and an accumulating
  render goes on accumulating. A wind too weak to lift the leaves still steps them, to wake those it can.
- **What moves, rendered**: a leaf's or ball's `InstanceData` has `kInstanceMoving` and keeps the frame before's
  transform (`previousToWorld`) for motion vectors; a ball not thrown and a dropped leaf before it lands are hidden
  (`kInstanceHidden`, TLAS mask 0). `GpuScene::motionVersion` is bumped in frames things may have moved: an
  accumulated image starts again, the temporal reuse of the denoisers, ReSTIR and the radiance caches follows the
  motion vectors. A rasterized first surface (§8.23) draws the movers per run of one mesh (`ScatterLeaves` and
  `PlaceLeaves` sort them by mesh), instanced; its shadow maps, cached while nothing static changes, leave them out
  and the sun's visibility from the maps is multiplied by a ray traced against the movers alone
  (`kInstanceMaskMovers`, `kFlagRasterMovers`), its direction across the sun's disc, so that a leaf's shadow is as
  sharp as a leaf near the ground casts.
- **Movers**: instances that the program moves, `[firstMover, firstMover + moverCount)`: a figure's parts (§8.40), a
  scripted game's things (§12.4). They are regular instances of one contiguous range, neither lights nor water.
  `Scene::SetMoverTransform` moves one, with motion from its last rendered pose; `PlaceMover` puts it somewhere at once,
  without motion; `HideMover` takes it out of sight, and `Instance::hidden` says so from the start. A figure moves,
  jumps, comes and goes whole, with what it carries, by its first instance. A hidden one lies in
  no bounds, has the TLAS mask 0 and no BLAS, so that rays never come near it wherever it lies, and is culled by
  `kInstanceHidden` where it would be rasterized. `Dynamics.Movers` writes the records of those that changed and of
  those whose motion ended, in runs, and none in a frame without either. The TLAS is refit when they moved, and built
  anew when one came, went or jumped. `GpuScene::moversMin` and `moversMax` are the box around every place where one was
  in sight, as far as 8 km from the render origin: the scene's own box (`boundsMin`) is around what it was made with,
  nothing in a game without a level, and the sun's pages (§8.32) have to reach what stands anywhere. The probes'
  voxels (§8.21) leave movers out.
- **Clustered scenes**: a clustered scene's ground is there once its coarsest groups are (nothing steps before),
  and the dropped leaves are put down once the view's streaming has settled (or after 240 frames), from a TLAS built
  since. Out of the camera's sight the cut is 4 times coarser (`offscreenLodScale`): a cut 33 cm coarse behind the
  camera let leaves through the gaps between its meshes to a valley 80 m below. The cut therefore keeps the geometry
  under the leaves no coarser than `ClusterSettings::detailError` (5 cm, aircli `--detail-error`, 0: off) wherever
  the camera looks: the detail grid (`BuildDetailGrid`; a pyramid of bits, cells of 25 cm round the leaves over their
  box grown by 24 m across and 6 m up and down) holds the cells the traversal keeps fine; the leaves set the cells
  they reach on the GPU, and a new version of the grid (at most every 16 frames) builds the cut again. Foliage
  instances (`kClusterInstanceFoliage`) are left out of it, and shadow maps' cuts never use it.
- **Leaves from photos** (`tools/blender/leaves`, `python3 tools/air.py fetch-scenes leaves`, fetched with `zorah`;
  §8.18, §8.25): six photos from Wikimedia Commons (`photos.json`: URLs, sha256, authors; CC0, public domain, CC BY)
  of maple, beech, linden, sycamore, an ovate dry leaf and ginkgo. `leafphoto.py` (numpy, beside the lilies'
  `lilyphoto.py`) cuts each leaf out of its photo (the background's statistics from the border of a box round it, the
  distance from them in spreads, cuts along lines that keep neighbours and the stalk's far end out, a closing, the
  part connected to a point inside, its holes filled), frames it from its blade's base to its tip, removes glints,
  flattens the light, browns it as it dries further for its older looks (`age`: from the rim, mottled), sets its
  median luminance, and derives a relief normal map from its veins (band-passes) and roughness; a coin for the scale
  and its shadow are cloned over. `build_leaves.py` (Blender, headless, 39 s) makes each leaf's mesh: its outline
  (marching squares, simplified, subdivided) and points inside on a hexagonal grid, triangulated by a constrained
  Delaunay triangulation, curled (cupped, folded along the midrib, bowed, twisted, the rim rolled, crinkled; the
  stalk lifted), and an underside 0.25 mm below it of its own texture (the right half of a 1024 x 512 atlas: paler,
  its veins stronger). Ten looks (maple red and russet, beech gold and brown, linden and sycamore yellow and brown,
  ovate tan, ginkgo yellow) in two shapes each: 20 templates of 500 - 916 triangles, 10 materials, `leaves.glb` (8 MB)
  and a `CREDITS.txt`. `LoadLeafTemplates` takes its meshes named `DryLeaf_*`, each moved to its area's middle with
  its middle vertex at height 0, and their materials once per scene (textures at most 1024); without the file,
  `MakeLeafKinds` makes leaves here (an oak's, a maple's, a beech's and a linden's outline in four colourings: 16
  kinds on an atlas of 4 x 4 tiles of 256 texels with veins, blotches and browned rims), as the log says.
- **Leaves in a scene**: `ScatterLeaves` drops leaves over ellipses (denser towards the middle), of kinds chosen at
  random, turned and scaled 0.8 - 1.25 at random, a third upside down. `LeafPosesOf` finds the leaves of a mesh of
  many (a model's strewn leaves): pieces of triangles joined by their corners (corners within 0.5 mm welded), each
  piece's middle and the major axis of its area's second moments over the ground, its length and width along and
  across it; pieces shorter than 1.5 cm and the second of two lying on top of each other (a leaf's sides modelled
  apart) left out. `PlaceLeaves` puts a leaf at each pose: a kind about as wide for its length (within 20%, at
  random, else the closest), scaled to its length (0.4 - 2.5 times), along its axis, dropped from 5 cm above onto
  ground within its reach.
- **Zorah** (`AddZorahLeaves`): its 142 patches of modelled dry leaves (`DryLeaves` materials, 33.5 square metres)
  become 8741 leaves dropped over their footprints (260 per square metre, at most 20000; a reach of 1 m: a patch's
  edge past a ledge drops none to the valley), and its strewn leaves, 87 meshes of `MI_Leaves` alone on floors and
  steps (88 instances, 8 million triangles; read as triangles at the import, `ClusterImportOptions::readMeshesOf`,
  `ImportedClusters::meshTriangles`), 21175 leaves where they lay (at most 24000; 406 of them are lost, most of them
  buried under stairs in the model). Both take the clustered instances' place. Leaves modelled into one mesh with twigs
  (`MI_SmallWoodenBranches_A`), planter grass or wood sorrel stay as they are: 173 million instanced triangles of
  leaves, far more than could be stepped one by one. Its materials named for plants are loose (`foliage`), so
  that leaves settle in among them; its planters' stone is not ("Plant_", not "Plant": loose, their rims let the
  leaves that lay on them fall through to nothing). The air of its courtyards: 4 m/s at 35 degrees.
- **Tools**: `aircli render` takes `--wind SPEED[,HEADING[,GUSTINESS[,TURBULENCE]]]`, `--leaves
  X,Y,Z,RADIUS,COUNT[,SEED]` (dropped onto what lies below a disc; repeated), `--walker`, `--walker-path
  X0,Y0,Z0,X1,Y1,Z1[,SPEED[,FRAME]]`, `--balls N` and `--throw X,Y,Z,VX,VY,VZ[,RADIUS[,FRAME]]`, `--sim-step SECONDS`,
  `--leaf-dump FILE.csv` (every leaf's position, velocity and state after the last frame: asleep, in contact, lost)
  and `--detail-error METRES`. The report's `dynamics` (simulated seconds, the balls, the wind) and `particles` (how
  many live, and of the bodies among them how many are awake, airborne, moved, the fastest), the latter also in every
  frame's `frames[i].particles`. The editor's Scene panel, "Wind and leaves":
  the wind's speed, direction, gustiness and turbulence, feet under the camera, a ball thrown from the camera along
  its view (also B in the viewport), leaves dropped ahead of the camera (the scene loaded again with them) and
  cleared, and the counts. `aircli reference` leaves the dynamics out: it renders the description.
- **Measured** (RTX 5070, Zorah, 1600 x 900, `raytracing,dlss,tonemap`, `spp=1`, its wind; medians of the last 40
  of 200 frames): its first view 17.73 ms a frame with the strewn leaves simulated (29916 leaves, 7148 of them
  stirring) against 17.49 with them as clustered meshes (8741 leaves, 1691 stirring): the trace 13.55 against 13.49
  ms, the TLAS 0.33 against 0.27, the leaves' step 0.35 against 0.22; a view of the strewn steps 18.57 against
  18.36 ms. In still air (`--wind 0`) every leaf sleeps by frame 210 (3.5 s), after which no frame steps or builds
  anything; 483 of the 29916 are lost, nearly all where they were put (406 strewn leaves, most of them buried under
  stairs in the model).
- **Limits**: leaves do not meet other leaves (they rest at their own heights instead) nor stack into piles; the
  ground is found by rays from a leaf's middle and two points either side of it, not by its outline: a leaf that comes
  down turned along a grate's slot slips through it (half of those dropped on bars 17 mm apart), and one wedged
  between two steep faces rocks from one to the other (it sleeps where nothing stirs it); the thrown balls and the
  walker's feet are the only colliders; the wind does not see the walls (it blows through them, and in a closed court
  as in the open); without ray tracing nothing moves.
- **Validation**: `Dynamics_LeafFallsGlidingAndSettlesFlat`, `Dynamics_DroppedLeavesComeToRestOnWhatTheyMeet`,
  `Dynamics_WindStirsLeavesOnlyAboveTheirThreshold`, `Dynamics_FootKicksLeavesAsideAndLeavesTheRest`,
  `Dynamics_BallBouncesRollsAndStops`, `Dynamics_DroppedLeavesLandOnlyWithinTheirReach`,
  `Dynamics_LeavesSettleOnAGrateInStillAir`, `Dynamics_LeavesComeToRestInAGrooveInStillAir`,
  `Dynamics_LeafFallingIntoTheVoidIsLost` (the steps on the CPU, against scenes of planes and boxes),
  `Wind_IsDivergenceFreeAndBlowsAtItsSpeed`, `Dynamics_DetailGridMarksAroundBodies`,
  `Cluster_LevelOfDetailIsFineWhereBodiesRest`, `Dynamics_LeafOfTwoLayersHasTheAreaOfOne`,
  `Dynamics_LeafPosesOfAMeshOfLeaves`, `Dynamics_PlacedLeavesTakeTheirPoses`, `SceneFiles_LeafTemplates`,
  `Dynamics_PassesRecordOnTheNullDevice`, `Editor_ThrowsBallsAndDropsLeaves`; on the GPU, `--leaf-dump` (how many
  are lost, and where), the counts settling in calm air, and a moving camera's frames for trails.

### 8.29 World cells, render origin and HLOD

A world larger than what is loaded at once: its clustered instances are split into the cells of a quadtree's levels,
made (generated or read) on background tasks when the camera comes near a cell and dropped once it is far, so that
what a frame holds, and what its CPU and GPU work cost, follow what is near the camera rather than the world's size.
The GPU sees everything relative to a render origin near the camera, so that a world tens of kilometres across keeps
the precision of one near its zero. Files: `renderer/World.h` (the description), `air/scenes/PropWorld.h` (the prop world),
`src/renderer/src/World.cpp`, `WorldStreamer.*` (the cells around the camera), `WorldHlod.cpp` (the cells' HLODs),
`ClusterSceneStreaming.cpp` (the instance slots and the origin's moves), `PropWorld.cpp`, `shader/WorldShared.h`,
`shaders/ClusterInstanceUpdate.hlsl`; the render origin in `Camera.h`, `SceneDesc.h` and `GpuScene.h` (`SceneDesc::origin`, `GpuScene::origin`,
`Scene::FollowCamera`, `FollowOrigin`), the dynamics' share of it in `shaders/DynamicsShift.hlsl`.

- **Description** (`SceneDesc::world`, `WorldDesc`, `ValidateWorld`): level 0's cells are `cellSize` metres a side,
  level l's 2^l times that; a level loads its cells within `loadDistance` of the camera (horizontally, to the cell's
  square) and drops them past `hysteresis` times that; `maxInstancesPerCell` per level; the extent in level 0's
  cells; per clustered mesh the material base of its instances; `instanceCapacity` (0: the bound, every cell within
  reach of a point at its level's most); `instancesPerFrame`. A `WorldCellSource` makes a cell's instances, their
  transforms relative to the cell's corner: const and thread-safe (cells are made several at once on any thread) and
  deterministic (a cell is made again when it comes back). Positions in the world are doubles (`WorldPosition`): a
  cell's corner is added to its instances' translations in double precision and rounded once
  (`PlaceWorldInstance`).
- **Streaming** (`WorldStreamer`, a `SceneFramePasses` before the clustered meshes' passes, on the frame thread): cells
  whose task finished are ready; once the camera moved a 32nd of the shortest load distance, cells past their unload
  distance give their slots back and the cells within the load distance that are not in start being made (coarse levels
  first, nearest first, at most 16 tasks at once, of `Normal` priority like the clustered meshes' reads: `Background`
  work starves while other processes keep every core busy, and a cell takes some 0.4 ms); ready cells' instances take
  slots, nearest cells first, at most `instancesPerFrame` a frame. A cell dropped while its task runs goes when the task
  completes, and comes back without being made again if the camera returns first. The plan enumerates the cells within
  reach of the camera (`WorldCellsNear`), never the world's: the work follows the load distances.
- **Slots** (ClusterScene): `ClusterStreaming::capacity` slots follow the fixed clustered instances in every table
  indexed by clustered instance (the instance table, the BLAS records and blocks, the pick hashes and verdicts, the TLAS
  instances at `firstTlas + slot`, the scene's `InstanceData` and light offsets), all sized at load. An empty slot is
  inactive (`kClusterInstanceInactive`: the traversal gives it no cut, its TLAS instance has mask 0 and no BLAS, its
  `InstanceData` is hidden). A frame writes only the slots that changed hands: a 272-byte `ClusterInstanceRecord` each
  in the frame's upload memory, which `Clusters.UpdateInstances` writes into the instance table and the scene's
  `InstanceData` (and a partitioned TLAS's bounds and partitions, below); the slot's BLAS block is freed (a new
  generation keeps the GPU from keeping the old BLAS) and the feedback counts read back from frames before the change
  are ignored. A slot given back waits `ClusterScene::kSlotQuarantine` (32) frames before another instance takes it:
  ReSTIR DI / GI keep lights and hits by (instance, primitive) across frames, and another mesh's triangle under the same
  index would take over their history. Last frame's hits are a frame old; a GI sample may live on for as long as it
  keeps winning (at `restirGiHistory` 20 about a fifth of them outlive 32 frames), so the temporal pass drops a sample
  whose instance is hidden, in the first frame of its slot's wait. Free slots are taken lowest first. A mesh's instances
  share one material base (its clusters' slots carry it), the fixed instances' where both use a mesh; a streamed mesh
  counts as many instances as there are slots for shared levels of detail. A frame whose slots changed bumps
  `GpuScene::geometryVersion` (accumulation restarts, the histories stay) and builds the TLAS.
- **Render origin** (`GpuScene::origin`): the world position of the GPU's zero, a point of the world's grid of
  `Scene::kOriginStep` (1024 m) horizontally, at the world's zero height. `SceneDesc::origin` says where the description
  lies in the world (aircli `--world-offset`); CPU positions are the description's, in double precision where they add
  up (`WorldPosition`). `Scene::FollowCamera`, called before every frame's `Update` with the camera it renders (aircli,
  the editor), puts the origin on the grid point nearest the camera on its first call and whenever the camera is
  farther than the reach (1024 m, `SetOriginReach`) from it, and moves the camera back by as much: its place in the
  world stays (a whole number of kilometres comes off its float). A move re-expresses from double precision what the
  GPU holds in world space, building no BLAS: the regular instances' `InstanceData` and TLAS instances (copied into
  the scene's buffers by the next frame's graph), the fixed clustered instances' transforms and every loaded cell's
  (placed again from its corner: `WorldStreamer` keeps what its source made while the cell is in), all through the next
  frame's `Clusters.UpdateInstances` records, the emitters' light list, tree and groups (written by the next `Update`,
  which bumps no version), and the scene's bounds. Features that keep positions from frame to frame move them by the
  old origin less the new one, as `FollowOrigin` does a kept camera: the path tracer's last camera (motion vectors,
  ReSTIR's reprojection), probe GI's last camera and screen probes (`GiFrame::pastOffsetX` / `Z`; a frame whose origin
  moved places the probes again) and its voxel cascades (their integer origins move by the step in voxels where it is
  a whole number of the cascade's 128 voxels, stored toroidally: 1024 m and 5 cm voxels keep all six cascades; another
  starts again), ssr's, taa's and exposure's last cameras, NRD's last world-to-view matrix. ReSTIR's reservoirs
  (instance, primitive, barycentrics) and the radiance caches' hash grids (over the bounds, which move with the
  origin) hold no positions of their own. What lies in the world stays there: the clouds (the origin is part of their
  offsets; their reprojection's wind step leaves it out), the texel grids of the sun's auxiliary view and of the
  shadow cascades (snapped in world coordinates, in double precision), and the culling boxes features compute from
  the description (`GpuScene::DescriptionToGpu`: probe GI's triangle voxelization, the rasterized first surface's
  instances). Nothing resets: a move bumps `geometryVersion` only (an accumulated image restarts, as when cells
  stream in). Only a scene with a world moves its origin.
- **Dynamics and volumes across a move**: the bodies the GPU moves (§8.28) move with the origin, with no reset. In the
  frame after a move `Dynamics.Shift` moves every ball's state, its `InstanceData` (the transform and the one before:
  the motion vectors stay its own motion) and TLAS instance, the colliders, the walker and the detail grid's corner by
  the step (the CPU writes the other regular instances only: `ClusterScene::MoveOrigin` takes their ranges), whether or
  not the bodies step that frame. The leaves and the other particles with meshes (§8.44) are moved by `Particles.Bodies`
  as it steps them, and in a frame in which they take no step, as their ground is not there yet, by
  `Dynamics.ShiftBodies`, which does nothing else; throws and the walker's eyes waiting on the CPU move with
  them (`DynamicScene::MoveOrigin`). That frame's steps trace the TLAS built before the move, from where the bodies
  were in its coordinates (`DynamicsFrame::traceShift`: hits' distances and normals do not depend on the origin), so
  a leaf lying on the ground stays on it. The volumes' tables are written again with their places
  (`Scene::UploadVolumeTables`: `VolumeData::origin`, the march's bounds and occlusion grid, the brick levels'
  corners; grids and bricks are relative to those), and the real-time volumes' moment shadow maps move their origins
  (what they hold stays: everything they show moved as much). The balls read back (a few frames late,
  `DynamicsStats`) are moved into the coordinates of now. aircli's `--throw` and `--walker-path`, the report's balls
  and `--leaf-dump` are in the description's coordinates.
- **HLOD** (`WorldLevel::hlodError`, `AddWorldHlods`, `WorldDesc::hlods`): for every cell of a level with an HLOD
  error E, its instances' cuts at E (`ClusterSharedLevel`'s rule, at E over each instance's scale) merged by material
  into one mesh in the cell's coordinates (welded where positions are the same) and clustered into a DAG of its own
  (`BuildClusteredMesh`), whose errors are then raised by E: every cut of the HLOD bounds its distance from the
  instances, its own simplification's and theirs. Only coarse levels are merged, so that instancing's sharing stays
  where it pays: an instance's finer levels, and level 0's small props, which have no HLOD. The streamer shows a cell's
  HLOD in its instances' place (one slot in the cell's partition; the instances keep theirs, out of the TLAS and
  hidden: `kClusterInstanceDropped`) where every instance would pick a cut at least as coarse as E: where the nearest
  point of the box around their finer groups (`ClusteredMesh::fine` placed, `WorldHlod::boundsMin` / `Max`) is at
  least E · 1.15 over the view's error angle (`ClusterScene::ViewErrorAngle`: the pixel error, the field of view, the
  LOD scale), back under 1.0 times that; meanwhile also while a cell's instances are not all in. The switch thus stays
  within the pixel error. The HLODs are made at load (the cells in parallel: 0.8 s for the 4 km prop world's 64, 3.4
  million triangles from 18 thousand instances) and appended to the scene's clustered meshes, each counted as one
  instance for shared levels of detail and the draw capacity, and cached in a file of their own (`AIRHLOD`, keyed by
  the format, `kClusterBuilderVersion` and the cluster structs' sizes, the cells' instances, the meshes they use and
  the errors; `SceneAssetsDirectory()/prop_world_hlod`, 104 MB, read in 0.1 s).
- **Small instances** (`WorldDesc::dropPixels`, 1 by default, 0: off): an instance whose bounding sphere (its mesh's
  box's, scaled) is narrower at the image's centre than a threshold of its own between dropPixels and twice that (a
  hash spreads one size's instances over a range of distances, rather than a ring of them vanishing at once) leaves
  the TLAS (`kClusterInstanceDropped`) and comes back a quarter larger; a cell whose instances are all larger than
  any threshold, or all smaller, is decided at once (from its spheres' extremes).
- **Partitioned TLAS** (`--partitioned-tlas`, `ClusterSettings::partitionedTlas`, §8.22; off): after the partitions of
  the regular and fixed instances, one for every cell the world may hold at once (`WorldDesc::CellCapacity`: per level,
  the cells within reach of its unload distance from a point; 116 in the 4 km prop world), each as large as the
  largest `maxInstancesPerCell`. A cell takes one with its first instance (`ClusterScene::AddPartition`; none free: it
  waits like a full pool) and gives it back when it is dropped; it is taken again 2 frames later
  (`kPartitionQuarantine`), after the build that moved its instances out. A slot's record carries its bounds over every
  level of detail (the explicit bounds, `ClusterInstanceBounds`) and its partition; `Clusters.UpdateInstances` writes
  them and marks its TLAS instance, which `Clusters.TlasOps` writes again: into its cell's partition as it comes in
  or back, into the global partition with a null BLAS as it goes or is dropped (small, or in an HLOD's place; disabled:
  it takes no update). A disabled instance keeps a place in the top level by its bounds, so the empty slots are never
  written and a hidden one lies at a point 10,000 km below the world, out of every ray's way (the 32k empty slots
  written where they lay made tracing 3 - 15 times slower; the dropped ones' points in their cells' partitions
  stretched those down to them, over the rays near the camera: a far view 10% slower a frame, now 1.3%). A cell's
  partition is built again only when its instances come, go or are dropped and when the render origin moves (every
  instance written again with its bounds moved); in between, cluster BLAS built again only update their instances.
  What moves (thrown balls, leaves) stays in the load's partitions or the global one, never in a cell's.
- **The prop world** (`MakePropWorld`, the test scene `prop_world`): 30 procedural clustered meshes (five houses with
  plinths, shutters, half-timbering, tiled or slate roofs and chimneys, a barn, a paved square, a well, a colonnade, two
  ruined walls, a ring of standing stones, a round keep, a bell tower, a windmill, two crags, three boulders, crates,
  barrels, fences, hay bales, carts, log piles, a wayside cross, two broadleaf trees and a conifer), every part a closed
  solid of one of 29 palette materials, on a meadow of 8 x 8 textured tiles over the extent and 16 km beyond (a
  procedural seamless texture with a normal map, repeating every 24 m). Level 0 (256 m cells, 500 m) holds the small
  things, level 1 (512 m, 1.6 km) a site per cell (a village of 7 - 12 houses round a square, ruins or a stone circle)
  with boulder fields and woods where slow noises are high, level 2 (1 km, 5 km) the landmarks (towers, windmills,
  crags). A cell computes the sites and landmarks it depends on from their hashes, so it is made alone; a site's small
  things go to the level-0 cells they stand in. 4 x 4 km by default, `--world-size KM` makes it larger; the camera
  starts in the village by the centre. Level 1's cells can have HLODs at 0.8 m (`--world-hlod on`,
  `PropWorldOptions::hlod`; shown from some 900 m at 1080 lines: the villages', woods' and boulder fields' coarse
  levels, where most instances are; level 0's small props keep their own sharing; none past 8 km). They are off by
  default, as here they do not pay (HLOD and small instances, measured, below): they halve the instances traced (3116
  against 6532 in the far view, 4549 against 7938 on a flight) but cost 0.2 ms a frame (7.94 against 7.72 ms, 7.80
  against 7.56 ms) and nine times the resident cluster geometry (CLAS 23.6 against 2.6 MB), where the TLAS's build took
  0.17 ms either way. The small instances leave the TLAS by default (`dropPixels` 1): 4% of the far view's instances, at
  no measurable cost (7.74 against 7.72 ms), changing 0.02% of the pixels.
- **aircli**: `--world-size KM`, `--world-fixed` (the cells within reach of the camera as fixed clustered instances: the
  same world without streaming, nor HLODs and drops: compare it with `--world-hlod off --world-drop 0`), the report's
  `world` and every frame's `frames[i].world` (cells loaded, pending and being made, instances and slots, this frame's
  added and removed instances and started and dropped cells, totals,
  `poolFull`, `cpuMs`: the streaming's work on the frame thread, `originMoved`); `--world-offset X,Y,Z`,
  `--origin-reach METRES` (0: the origin at the world's zero, to see what a float keeps there), the report's
  `renderOrigin` (where it ended, how often it moved); `finalCamera` is in the description's coordinates.
  `--world-hlod on|off` (off by default), `--world-drop PIXELS` (the prop world's `dropPixels`, 1); the report's
  `world.hlod` (`meshes`, the `instances` they merge, `baseTriangles` of the cuts merged and `triangles` over all their
  levels, `geometryBytes`, `built` or read, `seconds`) and every frame's `hlods`, `instancesHidden` (in an HLOD's
  place), `instancesDropped` (small), `instancesTraced` (the rest, the HLODs among them).
- **Measured** (RTX 5070, `prop_world`, `raytracing,tonemap` at 960 x 540, `spp=1`, the camera moving 1.5 m a frame
  for 600 frames from the first): the streaming's CPU time a frame, mean / 99th percentile / most, 0.007 / 0.05 / 0.42
  ms at 2 km, 0.021 / 0.17 / 0.48 ms at 8 km, 0.027 / 0.22 / 0.52 ms at 32 km, 0.028 / 0.21 / 0.68 ms at 128 km
  (16 thousand instances loaded at most, 18.5 thousand taken in and 2.5 thousand dropped over the run); the frame's CPU
  time, mean, 1.90 / 1.96 / 1.94 / 1.98 ms. The streamed world's image against `--world-fixed`'s (1280 x 720, 96 frames
  accumulated): PSNR 58.3 dB, the means equal to 5 digits.
- **Render origin, measured** (RTX 5070, `prop_world` at 1280 x 720): 96 frames accumulated with the world 50 km out
  (`--world-offset 50000,0,50000`: the origin at 50176, 50176, the GPU sees the village 176 m off from where it sees
  it at home) against at home, PSNR 49.2 dB (the ray offsets, `OffsetRayOrigin`, differ by 1.8 mm in the paving's
  2 - 3.5 cm gaps; with the former 1e-4 of the coordinates the 176 m alone gave 25.7 dB); with the origin at the
  world's zero (`--origin-reach 0`) 22.3 dB, the contact shadows washed out. A camera moving 1 m a frame past the
  reach (600 m: the origin moves at frame 56) against the same path with the origin pinned (`--origin-reach 1e9`),
  frame by frame: the same until the move, then 54 - 60 dB (`raytracing,dlss,tonemap`, render scale 0.667), 62 - 68
  dB (`raytracing,nrd,taa,tonemap`; 85 dB between them before) and 62 - 66 dB (`raytracing,probegi,ssr,taa,tonemap`;
  66 dB before); every frame's change from the last within 0.1 dB of the pinned run's, the move's frame too (a reset
  would dip there).
- **Dynamics across a move, measured** (RTX 5070, `prop_world` at 1280 x 720, real time, `spp=1`): 600 leaves in a 9 m/s
  wind with the walker's feet among them, a thrown ball and a plume, the camera creeping 2 cm a frame across 512 m with
  a reach of 100 m (the origin moves from 0 to 1024 m at frame 101), against the same run with the origin pinned: the
  move's frame 62.1 dB with no pixel off by more than 16/255 (`raytracing,dlss,tonemap`, render scale 0.667; the same in
  every pixel before), 67.3 dB with 9 (`raytracing,nrd,taa,tonemap`; 71 dB before, its runs differ that much), the next
  five frames 56.5 - 59.1 and 60.1 - 64.9 dB with at most 17 pixels that far off, and every frame's change from the last
  within 0.06 dB of the pinned run's: no jump and no trail. The runs drift apart slowly after it (50.4 and 51.4 dB by
  frame 139): aircli's moving camera adds its steps in floats, which round differently on either side of the move (1.1
  mm apart by then), and the walker's feet follow it. The leaves' states a frame after the move are the pinned run's to
  0.06 mm (0.4 mm at most); the turbulent wind and the feet then amplify that (38 frames later 1.6 cm median, 9.7 cm
  mean, none lost), where leaves at rest (no wind, no walker) stay within 0.03 mm. The ball keeps its path to 0.03 mm.
- **Partitioned TLAS, measured** (RTX 5070, `prop_world`, `raytracing,tonemap` at 1920 x 1080, `spp=1`, `--profile
  --no-validation`, the mean of 300 frames after 150, two runs each): the camera moving 1 m a frame (cells in and
  out, 16 thousand instances), the frame 7.39 / 7.40 ms against 7.30 / 7.30 with the TLAS built anew: tracing (the
  path tracer's trace and ReSTIR GI passes) 1.3 - 1.5% slower, the TLAS's work 0.19 ms either way (`Clusters.TlasOps`
  and the build against `Clusters.Instances` and the build); a still camera 8.90 ms both (the TLAS kept). The first
  hits (`debugView=1`, no warm-up) of a still camera's frame 200 and of a camera moving past an origin move, frames 50
  - 119, are the same in every pixel; 600 frames at 1.5 m a frame with an origin move (reach 300 m: it writes every
  instance again, 14.8 thousand) ran under the D3D12 debug layer without an error. At 16 thousand instances building
  the TLAS anew costs no more than changing it in place, so worlds keep the TLAS built anew by default, as Zorah does
  (§8.22); the partitions pay where the instances are many more (Zorah with 346k: 0.37 ms against 1.30).
- **HLOD and small instances, measured** (RTX 5070, `prop_world` at 1920 x 1080, `raytracing,tonemap`, real time,
  `spp=1`, the mean of the frames after 30): a still far view (from -1500, 50, -1500 across the world) traces 6532
  instances without either, 3314 with the HLODs (13 in the place of 3231 instances), 6266 with the small ones out (266)
  and 3116 with both; the frame takes 7.72 / 7.93 / 7.74 / 7.94 ms. With the HLODs the trace and ReSTIR GI passes are 2%
  slower (7.74 against 7.58 ms: an HLOD's cut is finer than its instances' far cuts would be), the cluster passes take
  0.06 ms more (`Clusters.Seed`, `Traverse`), and they hold 1.13 million resident triangles against 126 thousand (CLAS
  23.6 against 2.6 MB, geometry 17.7 against 2.0 MB): merged objects simplify no further than a closed solid each, where
  an instance's far cut is its mesh's coarsest levels, shared by all its instances. A flight 40 m up at 4 m a frame for
  450 frames (from -1800, 40, -1800) traces 4549 instances on average against 7938 (6468 against 12254 at most), with 41
  switches; the frame 7.80 against 7.56 ms on average (8.95 against 8.79 at most), the TLAS's build 0.174 against 0.177
  ms. The switch's image error, in first-hit albedo (`debugView=2`) accumulated over 256 frames: the far view with HLODs
  against without, 54.9 dB, 0.17% of the pixels off by more than 2/255 and 0.009% by more than 16/255 (the most a switch
  can show); the small instances out, 61.6 dB and 0.02%; both, 54.3 dB. The flight ends with 20 HLODs and 335 instances
  out where a still camera there has 24 and 201 (the hysteresis); its image held for 450 frames against the still
  camera's, 58.7 dB (60.2 dB without HLODs and drops: the accumulations' noise), 0.40% of the pixels over 2/255 either
  way. Single frames of the moving camera against still ones at the same places: 48.4 dB with both, 48.6 dB without (the
  jitter's floor).
- **Limits**: clustered instances only (the meadow, lights and volumes are the scene's own); the slots are sized at load
  (a cell that finds no room waits, `poolFull`); a cell past its level's most is cut, with a warning; the CPU reference
  renders no clustered meshes; a partitioned TLAS has as many cells' partitions as `CellCapacity` (a cell that finds
  none free waits like a full pool). A probe GI cascade whose voxels do not divide the step into whole multiples of 128
  starts again where the origin moves. The HLODs are made for the whole world at load and kept in memory with its
  geometry (97 MB for the 4 km prop world, which goes without them past 8 km): a larger world would make them with its
  cells. An HLOD holds the triangles of its instances' cuts, where the instances' far cuts share their meshes' coarse
  levels: in the prop world it halves the TLAS but costs memory and some 0.2 ms (measured above), so it makes none
  unless asked.
- **Validation**: `World_CellsNearAPointAndThePoolsBound`, `World_ValidateNamesTheProblem`,
  `World_PropWorldIsTheSameEveryTime`, `World_StreamsAroundTheCameraHeadless` (cells in and out with the camera, a
  still camera changing nothing, the hysteresis), `World_SlotsGivenBackWaitBeforeReuseHeadless` (the quarantine),
  `World_RenderOriginFollowsTheCameraHeadless` (the grid, the camera's place kept, no cell in or out at a move, reach
  0, a scene without a world), `World_RenderOriginKeepsTheHistoriesHeadless` (probe GI's cascades kept, or started
  again where the step is no whole number of their voxels), `World_CellsTakePartitionsHeadless` (a partitioned TLAS:
  the cells' partitions, cells in and out twice, a move of the origin, a still camera keeping the TLAS),
  `World_HlodsMergeTheCellsCoarseLevels` (a world of spheres: each HLOD the six spheres' cuts, its raised errors and
  bounds, the cache read back the same and built again for other instances), `World_HlodsTakeTheirCellsPlaceHeadless`
  (HLODs in and out with the camera, in both TLAS kinds), `World_SmallInstancesLeaveTheTlasHeadless`,
  `World_RenderOriginMovesBodiesAndVolumesHeadless` (`Dynamics.Shift` in the frame after a move only, the volumes'
  tables moved, the balls read back keeping their places), `World_RenderOriginMovesBodiesBeforeTheirGroundIsThere`
  (a frame that moves the origin and steps no body); on the GPU, the streamed image against `--world-fixed`'s,
  the world 50 km out against at home, a moving camera's frames against the pinned origin's (with leaves, a ball and
  a plume too), the partitioned TLAS's first hits against the TLAS built anew, the HLODs' images against the
  instances', a flight's against a still camera's.

### 8.30 Terrain

Ground made from heightfields: a square grid of heights drawn and traced as clusters made at run time (DXR cluster
templates, `RHIDevice.h`'s `ExecuteClusterOperations`) rather than meshes built offline. Files: `renderer/Terrain.h`
(the heightfield, its quadtree, the cut, the CPU queries, the procedural world and its layers), `TerrainSettings.h`,
`shader/TerrainShared.h` (layouts), `shader/TerrainAccess.hlsli` (a hit's triangle), `shader/TerrainSample.hlsli` (the
virtual texture), `TerrainErosion.h` (the erosion, public for its tests), `src/renderer/src/Terrain.cpp`,
`TerrainGenerate.cpp`, `TerrainErosion.cpp`, `TerrainLayers.cpp`, `PortableMath.h`, `TerrainScene.*` (the frame's
passes), `TerrainScenes.cpp`, `shaders/TerrainVertices.hlsl`, `TerrainBake.hlsl`; tests `tests/TerrainTests.cpp`.

- **Heightfield** (`Terrain`, `SceneDesc::terrain` with its `terrainMaterial`): `(8 << levels) + 1` samples a side,
  `uint16` codes (`heightBase + TerrainHeightValue(code, heightFocus) * heightStep`) every `spacing` metres from
  `(originX, originZ)`, and up to five material layers (`TerrainLayer`). A scene holds one terrain, beside its
  instances (with or without clustered meshes); it is the scene's last instance (`kInstanceTerrain`, after a world's
  slots, §8.29; its vertices in the description's coordinates, its transform a translation to the render origin), in
  the TLAS with every other.
- **Quadtree and errors**: a node of level l (0 the finest) covers 8 x 8 quads of 2^l samples: one cluster of 81
  vertices and 128 triangles. Its error is the largest vertical distance between the full-resolution heights it covers
  and its triangles (whichever of its templates it takes), raised to its children's: errors never fall up the tree
  (`Terrain_NodeErrorsAreMonotoneAndBoundTheSurface`). Its bounds: the height range of its samples and the sphere around
  them.
- **Vertical precision** (`TerrainShared.h`): zero `heightFocus` is linear, 1/32 m by default. A procedural
  coast puts 32 times as many codes into the two metres around sea level. On a 4% beach a 1/32 m rise
  spans 78 cm of sand. The new 1/1024 m rise spans 2.4 cm. The uppermost 124 m of the representable
  range above 1923.96875 m use steps of 1/16 m to keep the same endpoints and page size. A window uses
  the whole world's encoding. The first row's padding word (16 bits) carries the focus in every mip's page.
  The CPU queries, node bounds and errors, vertices, layer bake, deformation and depth map decode
  samples before computing slopes or interpolating. `Terrain_FineHeightBandPreservesRangeAndPages`
  checks the codes, page boundaries, mip agreement and a tilted plane.
- **The cut** (`TerrainCut::Select`, on the frame thread and its tasks: `woods`' 26 300 nodes in 0.75 ms): the coarsest nodes whose
  error the camera cannot see, the clustered meshes' test (`ClusterFineEnough`, `ClusterErrorAngles` with
  `ClusterSettings::lodPixels`, `--lod-error`) and their memory-driven scale (`NextClusterLodScale`; the report's
  `lodScale`), split only where their pages are resident and the frame's budget (`newNodesPerFrame`, counting only nodes
  new to the cut: a node the last cut split needs no slot, `TerrainCut::WasSplit`) has room, then restricted: nodes are
  split until no two neighbours differ by more than a level. One scale for the terrain and the clustered meshes: the
  terrain cuts at `ClusterStats::lodScale` (the clusters' scale of the frame before, its passes coming first) and
  reports the share of its fuller pool its cut needed (`ClusterScene::ReportLodFill`; `neededFill`: slots, or the pages
  where the pool cannot hold them all; 1 when either ran out); `UpdateLodScale` takes the coarser of the two sides'
  steps from the same scale and hold, so the scale grows when either side fills and comes down only as far as both have
  room, both settling together. Without clustered meshes the terrain keeps a scale of its own the same way. A node's
  sides next to a coarser neighbour take every second
  vertex (the neighbour's): one of 16 templates per node, by the set of such sides (`TerrainTemplateTriangles`, 128 - 4
  per stitched side triangles). Every edge of the cut is then made of the same vertices on both sides, made from the
  same samples by the same arithmetic: the surface is closed without skirts, bit for bit
  (`Terrain_CutsAreRestrictedAndWatertight` checks every pair of neighbouring clusters of random cuts, across levels).
- **Kept and parallel cuts**: the same view over the same field selects the same cut. Where the last selection got every
  split it asked for (no node, page or slot wanting, no budget run out) and neither the view (`ClusterTraversalConstants`,
  its frame number aside) nor the field changed since (no print pressed, no region remade), a still camera keeps that cut
  with its slots and pages and selects nothing (`Terrain_StillCameraKeepsItsCut`; the report's `visited` is 0). A moving
  camera selects again, its nodes' tests on tasks: the subtrees six levels under the root are each a task's (four taken
  at a time), which tests its nodes as if `refine` split every node too coarse (`QuadtreeField::NodeLod`, a node's
  sphere and error in one call, and `ClusterFineEnoughWorld`, the clusters' test without a transform); the frame thread
  then asks `refine` for those nodes in the order one stack takes them (a node it refuses passes over its subtree, which
  follows it) and restricts the cut (only the sides of a node that leave its grandparent's 4 x 4 nodes can need a
  split), and tasks collect the cut in the same order (only the sides that leave its parent's 2 x 2 can be stitched):
  the cut and `refine`'s calls are a single stack's, on any number of threads. The heightfield's node records are kept
  in Morton order (`TerrainNodeIndex`: a node's four children in a row), a node the last made cut split asks no slot
  for its children (none of them is new to the cut), and the nodes of a new cut find their slots on tasks
  (`TemplateSurface::KeepSlot`). In `woods` the terrain's CPU work fell from 5.3 ms a frame to 0.05 ms for a still
  camera and from 4.7 ms to 1.1 ms for one moving 0.05 m a frame (1.3 ms at 0.5 m). The walk's 33 000 tests had cost
  46 ns a node on one thread (two virtual calls, three Morton indices and an identity transform's multiplications by
  zero, which `/fp:precise` keeps), 18 ns now.
- **Height pages** (`Terrain::FillPage`): 128 x 128 quads of a mip (every 2^m-th sample, copied, never filtered: a
  vertex two levels share reads the same value from either page) with a sample of apron on each side (131 rows of 132
  `uint16`, 34 KiB), streamed by need into a pool (`pagePoolBytes`, 256 MiB: 7710 pages, never more than the terrain
  has: the whole 8 x 8 km world is 5465 pages, 181 MiB) through the frame's upload memory, `pagesPerFrame` at most, the
  least recently used evicted. A node is only split when its children's page is in.
- **Clusters** (`TerrainScene`): the 16 templates are built once (`BuildClusterTemplates`); a node entering the cut
  gets a slot (`maxNodes`, 32768) and its vertices are made on the GPU from its page (`Terrain.Vertices`: positions
  and the samples' smooth normals, central differences 2^l samples apart, 16 bytes each), then its CLAS is
  instantiated from its template (`Terrain.Clas`, `InstantiateClusterTemplates`, the geometry index its slot); a node
  whose neighbours changed level takes another slot, made again from another template (`restitched`). The slots nodes
  leave rest, their vertices and words kept, before another node takes them (`resting`): 64 frames while the pool has
  room, else until those resting longer are taken, and into the next frame unless the pool cannot hold both the cut
  and the nodes leaving it (a cut that fits is never refused for them). ReSTIR rebuilds earlier frames' hits and its
  samples' secondary vertices from slot and triangle (`LoadSurface`): a slot taken in the frame it was freed, or a
  template changed in place (it numbers the triangles otherwise), turned them into another node's triangles, anywhere
  in the world, under a moving camera. One cluster BLAS of the whole cut is built again in every frame the cut changes
  (`Terrain.Blas`, for a fast build: 0.131 ms + 0.0026 ms per 1000 clusters on a 5070, fitted over walking and flying
  cameras with 3000 - 15200 clusters; a fixed cost of the build dominates), then the TLAS (DynamicScene's or the
  clustered meshes' build when the scene has them, else `Terrain.BuildTlas`). `Terrain.Ready`, the last of its passes,
  writes the TLAS's token (`slots::kSceneTlasBuilt`) in every frame that wrote the terrain: the compute queue's tracers
  (the volumes' shadows and probes, §8.13) wait only for that token and read the terrain's buffers untracked, and in
  frames that baked or wrote the header without a TLAS build they overlapped `Terrain.Bake` and `Terrain.Ready`. A
  hit's primitive index is
  `slot << kClusterTriangleBits | triangle`: `TerrainAccess.hlsli` finds its three vertices through the slot's word
  (level, template) and the template's indices in the info buffer, for the path tracer, ReSTIR, shadows, reflections
  and the dynamics alike.
- **Materials** (`TerrainBake.hlsl`, `TerrainSample.hlsli`): a runtime virtual texture, a clipmap of `vtLevels` (13)
  levels of `vtResolution`^2 (1024^2) texels round the camera, level k's texel `vtTexel * 2^k` (1/256 m: level 0
  covers 4 m, a texel 4 mm, sharp at a step; level 12 the whole world), two RGBA8 arrays (albedo and roughness; the
  normal's x and z, the grass layer's share, which the raster grass of §8.31 grows by, and how deep the ground gives
  under a foot): 104 MiB. Each level's window moves in steps of 64 texels; the texels it uncovers (8 x 8
  tiles, a thread group each, `bakeTilesPerFrame` at most; a level moves only once all its new tiles fit, the coarse
  levels first) are baked from the layers (grass, soil, rock, scree, snow; tiled textures with normal maps, made
  procedurally, `TerrainLayers.cpp`) blended by slope, height, hollows and noise (snow on all but the steepest faces
  above the snow line, rock on the steep slopes below it, scree among alpine grass and below cliffs; rock projected
  three ways on cliffs; no painted splat map: the noise plays its part), the blend sharpened by the layers' heights (a
  layer within 0.12 of the best score shows; the scree's stones count most, so that grass grows between them, never
  over them), varied over hundreds of metres (drier and lusher grass, the rock's tone and faint beds), with the normal
  of the full-resolution heightfield (interpolated from its samples) under the layers'. A planar layer is read at two
  scales (the second 2.7 times larger and turned), and where the second's surface stands higher (raised in patches) it
  shows, colour, height and normal together: one stone over another, not two images mixed.
  The scree (`MakeScree`) is a heap of angular stones, compared with photographs of scree fields: about 17000 convex
  blocks a tile (outlines of 5 - 8 edges around stretched ellipses, sides of 50 - 70 degrees, tops of 1 - 3 tilted
  facets; platy to blocky) in seven octaves of sizes from 45 cm across to 3 cm (the bake's second scale adds blocks of
  a metre and more), each octave covering about half the ground, the larger ones gathered in places and missing in
  others; most lie on the grit, partly sunk, a few rest on stones already there, and the highest surface shows (so the
  stones' order does not matter, and the tile is made in parallel). Each stone has its tone, each face its own, a few
  fresh fractures, worn edges, dirt and shade where it meets what it lies on, lichen on some; the folds between stones
  are smoothed over 3 x 3 texels (their normals stepped along the texels).
  Cover: a terrain may carry a map of what lies on its ground (`TerrainCover`, the `Terrain` constructor's last
  argument; RGBA8 over a square of it, each texel's shares of grass, rock, sand and the snow's slot, mipmapped on upload,
  read at the baked texel's size, mirrored beyond its sides). Its shares take the place of the rules for those four
  layers: rock where the map says or past some 60 degrees, sand, grass and the fourth layer by their shares, soil and
  scree by the rules on what they leave open; the noise still breaks their borders up and the layers' heights still
  sharpen them. A covered terrain's layers are its own (`MakeTerrainLayer`: a layer from a material's photographs,
  its mips made as the procedural layers' are), so the bake leaves their colours alone (no dry or lush grass, no rock
  tones or beds; only the ground's faint tone over hundreds of metres) and its fourth layer gives under a foot as
  soil, not snow. A cover may also carry the ground's colour (`TerrainCover::color`, sRGB, as large as its shares):
  the baked colour is then scaled by that colour over the mean colour of the layers its shares put there (each
  layer's 1 x 1 mip, weighted as the shares weigh the layers without the noise; the scale within 1/4 - 4), so that a
  region takes the map's colour while a patch of soil stays browner than the grass around it. The forest pack's
  terrain is covered so (§8.42, "Terrain stamps").
  Shading reads it once, at the level the hit's footprint asks for (the ray cone of `kSurfaceDetail`), blended with
  the next, falling back to the finest level whose window holds the point; deeper path vertices read level 7 or
  coarser (half a metre a texel, always resident). Without layers (`TerrainLook::plainOnly`, the validation scenes) the
  terrain is its plain material with the vertices' normals.
- **Deformation and detail levels** (`TerrainSettings::deformation`, `deformationResolution`, `detailLevels`;
  `aircli render --terrain-detail LEVELS|off`; with a virtual texture, which says how deep the ground gives): bodies
  press the ground, and the quadtree reaches below the samples where they did.
  - *The map*: an R32F texture of `deformationResolution`^2 (2048^2) fine units round the camera (a fine unit is a
    32nd of the sample spacing, `kTerrainFineShift`: 3.1 cm, 64 m a side), wrapping, metres the ground lies below the
    heightfield (negative: a rim pushed up). Its window moves in steps of 4 m; `Terrain.DeformClear` zeroes the tiles
    it uncovers (8 x 8 fine units, a group each), and the nodes over deformed cells it leaves are made again (their
    vertices no longer sink). 17 MB with its cells.
  - *Pressing* (`Terrain.Deform`, `TerrainDeform.hlsl`, before the vertices): the dynamics name the regions bodies may
    press this frame (`TerrainScene::Handover`, in frames that step: 0.8 m round the walker's eyes while it walks and a
    second after it stops, where they are within 2.6 m of the heightfield; round the balls awake as of the last
    readback, as far as they may have gone since, near the ground), and only their tiles are pressed. A planted foot
    (slower than 0.5 m/s) on the terrain (its lowest point within 4 cm above the heightfield, not on a rock lying on
    it) presses a boot's sole, the hull of a heel's circle and a wider ball's (29 x 10 cm, `SoleDistance`), down to
    the depth the ground gives, the arch and the toes' tip less, its walls sloping out from the sole over 4 - 4.5 fine
    units (mud, snow) with a smooth lip 4 cm to either side of its crest beyond them (`FootDepth`; walls 1.5 - 3 fine
    units wide left the rim's convex edge, the outline the sun's shadow follows, on one or two of the 3 cm grid's
    triangles: a sawtooth along the curved walls, corners on the rim and spikes in the shadows; finer triangles are no
    way out: the 8 km world's 10 levels leave 5 detail levels to the 15 the slots' words hold); a ball in contact sinks
    a third of its radius at most, its
    dent the sphere's. How deep the ground gives is baked into the virtual texture's fourth normal channel from the
    layers (snow 16 cm, soil 5 cm, sand 3 cm, the soil under grass 2 cm, rock and scree none; `TerrainLook::mud` soaks
    the soil after rain, 9 cm, under a dark glossy film with water standing in its hollows). Snow crumbles (the walls'
    line and the lip wander by a smooth noise of 12 cm), mud is squeezed up into a higher lip (0.3 of the depth). A
    fine unit keeps the deepest press it met; a lip rises only where nothing pressed.
  - *Detail levels* (`TerrainDetailField`, a `QuadtreeField`): `detailLevels` (5) levels below the heightfield's level
    0, their nodes 8 x 8 quads of 2^l fine units (the finest 25 cm), their vertices on the finest level's triangles
    (`TerrainFineValue`: Terrain::HeightAt's split, exact on every sample, so that a detail node shares its edges'
    vertices with a heightfield node bit for bit) less the deformation at their fine unit, their normals interpolated
    from the corners' and bent by the deformation's slope. Every vertex at every level sinks by the deformation at its
    fine unit, so neighbours of any levels still share their edges (`Terrain_DetailCutsAreRestrictedAndWatertight`).
    The heights give the detail levels no error: the cut enters them only where the ground is deformed, with the
    deformation's depth as the error at the heightfield's level 0, halved at each finer level, and joining the
    heightfield's errors above. The depths come from cells of 8 x 8 fine units (a node of the finest level), the
    largest |depth| of their fine units kept on the GPU (`InterlockedMax`) and read back a few frames later
    (`Terrain.DeformReadback`, 256 KiB, only in frames that changed the map), with a pyramid of maxima on the CPU for
    the nodes' queries; until a readback holds what a region pressed, its cells count as `kTerrainDeformMax` deep (the
    cut refines there in the frame the region is pressed). The detail levels' spheres are their level-0 node's box of
    heights (grown by the deformation's reach, 20 cm down and 5 cm up), nested; the heightfield's grow by what their
    detail levels need, per node (the most of their children's). The field's levels stay within 15 (the slots' words):
    `detailLevels` is at most 15 less the heightfield's.
  - *Made again in place*: a node of the cut kept over a pressed region (or over the cells the window left) gets its
    vertices and CLAS again in the same frame (`remade`), its slot and template kept, its word's lowest change bit
    flipped so that the virtual shadow maps' pages under it see the change; the BLAS is built again. A still camera
    with nothing pressing builds nothing.
  - *Shading* (`TerrainSample.hlsli`): the normal bent by the deformation's slope (central differences a fine unit
    apart), the pressed ground darker (snow packed: x 0.88, smoother; soil and mud x 0.62, water pooling on the
    print's floor, not its walls).
  - Scene `terrain_snow` (winter: snow down to the valley), on the valley's flat floor looking
    down at the ground ahead: `--walker-path 94.34,29.83,2.06,101.38,29.83,5.86,1.4,10` walks across the
    view (a still camera watches the prints made), `--walker` with `--camera-motion` walks the camera itself (the
    scene starts with the walker on: in the editor its feet step under a camera moving within 2.5 m of the ground), `--balls N
    --throw ...` dents it. Report: `terrain.deformation` (detail nodes, tiles pressed and cleared, nodes made again,
    cells deformed, the deepest). Tests: `Terrain_DetailLevelsNestAndFollowTheDeformation`,
    `Terrain_DetailCutsAreRestrictedAndWatertight`, `Terrain_DeformationPyramidUpdatesInPlace`,
    `Terrain_DeformationPassesOnNull`.
  - *Cost* (terrain_snow, the walk, 1920 x 1080 at 0.667): on the GPU 0.2 ms a frame while walking, nearly all the
    BLAS built again (Deform, Vertices, Clas, the readback some 0.03 ms together), nothing once it stops; on the CPU
    the same 0.3 - 0.6 ms as without detail levels: a level of the cut's split set with more than 2^24 nodes keeps them
    in a hash set (the detail levels' millions, of which a cut splits a few hundred), the others as bits cleared word by
    word, and only the cells pressed are read back and their pyramid made again (all of it when the window moves).
- **Rasterized first surface** (§8.23): the cut is published on the blackboard (`slots::kTerrainDrawList`, count,
  capacity, the info buffer and the vertex pool); `Raster.Cull` culls it like the clustered meshes' cut
  (each slot's sphere in the info buffer, both passes of the occlusion culling, the sun's cascades) into the same
  lists, and `RasterClusters.hlsli` draws a terrain entry from its vertices and template (in halves for the camera: its
  81 vertices in each). The virtual shadow maps
  (§8.32) draw the same cut into their pages: `VirtualShadow.Cull` culls each slot's sphere against the
  pages to render (`kVsmItemTerrain`), `VirtualShadow.Render` draws it from its vertices and template. In frames that
  compare the cut, a slot new to it (its word and sphere hashed as a cluster's group: a slot names no node for long)
  makes the rendered pages under it dirty by how far its surface may lie from what it replaced: its error plus that
  of the last cut's node it lies in, else its parent's (children merged into it, another template), a half float in
  the slot word's upper bits (`TerrainSlotChange`). A kept page may hold an earlier cut, so the lookup's bias adds both
  cuts' errors (`slots::kTerrainShadowError`, twice the view's error angle), as it adds the clusters' shadow cut's.
- **Motion vectors, debug views**: the vertices do not move (a move of the render origin moves the camera's history
  with everything else, §8.29), so the camera's motion is the whole of it; debug views 1 (normals), 2 (base colour),
  18 (clusters), 19 (levels: blue the full resolution, magenta the detail levels below it, paler the finer) and 20
  (triangles) show the terrain.
- **Render origin** (§8.29): the terrain keeps everything in the description's coordinates (vertices, spheres, the
  cut, height pages, the virtual texture's windows, the CPU queries) and moves its instance alone. A move writes its
  InstanceData and TLAS instance (the translation minus the origin, exact on the 1024 m grid) with the regular
  instances', through whoever builds the TLAS, which builds it again; no vertex, CLAS, BLAS, page or texel is made
  again, and the cut and the bake see the camera where it was (the origin plus the camera, in double: a move is no
  motion to the level-of-detail hold either). Shaders reading the terrain's data in its own coordinates take the
  instance's translation off (`TerrainLocal`: the virtual texture's lookup) or add it (the slots' spheres in the
  raster's and the shadow pages' culling); hits, raster and shadow pages go through the instance's transform like
  every other instance's.
- **CPU queries** (`Terrain`, thread-safe, for placing things on the ground): `HeightAt(x, z)` (on the finest level's
  triangles), `NormalAt(x, z)` (smooth, interpolated between the samples'), `Drop(p, lift)` (p moved onto the ground,
  `lift` above it), `Contains`, `MinHeight` / `MaxHeight`.
- **The procedural world** (`MakeProceduralTerrain`, the scenes `terrain`, `terrain_vista`,
  `terrain_boulders`): 8 x 8 km at 1 m (67 million samples), the same everywhere, made in about 2 s (24 threads): a
  mountain range with plains and a wide valley around it, lower towards the world's border; 26 - 1120 m, snow from
  880 m. Layered noise makes the large shapes (warped ridged octaves for the ranges), then an erosion shapes them as rivers and
  slopes shape real ranges (`TerrainErosion.cpp`): on a grid of 32 m over the whole world, 80 steps of an uplift (where
  the noise made mountains) against the stream power law (a river lowers its bed by K A^m S, A the area it drains, m
  0.3: Braun and Willett's implicit solution along the flow, every step's depressions filled and the grid ordered by a
  priority flood from the border), hillslopes no steeper than a talus angle (30 - 38 degrees as the ground's hardness
  varies, up to 60% steeper higher up: rock faces) and creeping. Valleys branch up into every slope with spurs and
  gullies between them (a noise alone made either smooth lumps or needles: slopes add up over its octaves). The
  erosion's change is interpolated (a cubic B-spline: no overshoot, a valley's V stays one) into the second of three
  passes of rising resolution (16, 4, 1 samples) that add the finer octaves (weaker on the rivers' floors), each
  interpolating the last. Every value depends only on its place in the world (the eroded grid is the whole world's,
  made once), so a window of it (`windowX`, `windowZ`, `windowQuads`) has the same heights. The sky's viewer stands at
  the camera's height above sea level (`Sky::altitude`), so that the air in front of the distant slopes below the
  horizon is right.
  Every platform makes the same bits (built-in scenes must give the same images, `air/scenes/Scenes.h`): the world and its layers
  use float arithmetic, `sqrt`, `floor` and their own powers, logarithms, sines and cosines (`PortableMath.h`: series
  in double made of + - * / and exact scaling, where the C library's `pow`, `log`, `sin` and `cos` may round
  differently between compilers), never a library's, and no multiply-adds the compiler fuses (`-ffp-contract=off` on
  GCC and Clang; MSVC fuses only with `/fp:contract`); the boulders draw one random number a call (a call's arguments
  are evaluated in an order each compiler picks). The erosion's priority flood keys a point by its height's exact
  order and its index (a total order: any heap pops the same sequence, and every point after each lower neighbour, so
  after its receiver; heights rounded to the key's 4 mm tied a filled flat's 1 mm steps, and points drained into
  receivers already counted: a third of a flat's drained area was lost); its parallel parts (receivers, the
  hillslopes' change, the table of drained counts' powers) gather per point, the same for any number of threads. The
  erosion takes 0.35 s (the flood, sequential, 0.25 s of it). `terrain_boulders` strews 1135 clustered boulders (eight
  shapes of 82000 triangles: flattened ellipsoids cut by planes and roughened, `AddBoulders`) over a hollow of the
  world: a scene for the shared memory scale.
- **Report** (`aircli render --report`): every frame's and the last frame's `terrain`: nodes and per level, made,
  restitched and left this frame, slots resting, visited and forced nodes, whether the BLAS was built, resident pages
  and the pool's capacity, pages uploaded, wanted and evicted, the pools' bytes (pages, vertices, CLAS, BLAS, virtual
  texture), baked and pending tiles, `lodScale`, `slotFill`, `neededFill` (what the scale follows), triangles and the
  CPU's milliseconds. Streaming warm-up (`--stream-frames`) and `clusterStreaming.settled` wait for the terrain too.
  `--terrain-memory NODES[,PAGES_MIB]` sets its slots and page pool (small ones to watch the shared scale at work).
- **Validation**: `terrain_patch` (512 x 512 m of the world as terrain) against `terrain_patch_mesh` (the same samples
  as a plain mesh, `MakeTerrainMesh`, triangulated as the finest level): GPU images of both, noise-free (`debugView=1`
  normals, `5` depth: equal but for silhouettes' samples) and lit; the mesh against `aircli reference` (the CPU path
  tracer does not draw terrains: `aircli reference` refuses a scene with one). Tests:
  `Terrain_TemplatesTileTheNodeAndStitch`, `Terrain_NodeErrorsAreMonotoneAndBoundTheSurface`,
  `Terrain_CutsAreRestrictedAndWatertight`, `Terrain_CutsKeepToWhatRefineAllows`,
  `Terrain_ProceduralWindowsMatchTheWorld`, `Terrain_QueriesFollowTheSurface`, `Terrain_NormalsSurviveTheirEncoding`,
  `Terrain_TemplatesBuildAndInstantiateOnNull` (the Null device emulates templates and their instantiation, validating
  every argument at submission), `Terrain_ScenePassesOnNull`, `Terrain_VirtualTextureBakesOnNull`,
  `Terrain_RasterDrawsTheCutOnNull`, `Terrain_CutCompletesUnderItsFrameBudget`,
  `Terrain_SharesTheMemoryScaleWithClusteredMeshes`, `Terrain_SlotsRestBeforeAnotherNodeTakesThem`,
  `Terrain_RenderOriginMovesOnlyItsInstanceOnNull` (with each TLAS builder: a move uploads the instance and builds the
  TLAS, nothing else; Terrain.Ready writes the token), `Terrain_VirtualShadowsDrawTheTerrainOnNull` (the cut drawn into
  the pages, its new slots compared, a still camera idle again after a change and after an origin move); the erosion's
  `Terrain_FloodLeavesNoPits` (every point after each lower neighbour, raised only by the lift, the border kept),
  `Terrain_FlatsDrainToTheBorder` (flats ordered and drained whole) and `Terrain_ErosionKeepsItsBoundsAndSlopes`
  (bounds, the border, the drained areas adding up, slopes within the talus limit, the same bits on 1 and 4 threads),
  and `Terrain_ProceduralWorldIsTheSameEverywhere`: hashes of a small world's heights (which sample the eroded grid)
  and the layers' textures, so that any change shows (check it, then take the new hash).
- **Measured** (RTX 5070, 1280 x 720, Release; `vramBudgetBytes` 11.7 GB: nothing else held video memory): the terrain's
  passes while the camera moves, one path a pixel (`aircli render --backend d3d12 --scene terrain --features
  raytracing,tonemap --frames 240 --set raytracing.accumulate=0 --set raytracing.spp=1 --profile --camera-motion
  0,0,0.1,0.15`, walking; `--scene terrain_vista --camera-motion 0,0,4,0.2`, flying 650 m up at 4 m a frame): 0.12 ms a
  frame walking (p95 0.19), 0.31 ms flying (p95 0.37): the bake 0.17 ms (17700 tiles a frame), the BLAS 0.13 ms in every
  frame the cut changed, the CLAS instantiation 0.017 ms, vertices 0.003 ms, pages 0.003 ms; making the ground (pages,
  vertices, CLAS, bake) 0.19 ms; the TLAS build 0.03 ms. 3000 - 3700 nodes (380000 - 470000 triangles) at a pixel of
  error. Memory: height pages 181 MiB for the whole world (pool 256 MiB), the virtual texture 104 MiB, CLAS pool 196
  MiB, vertices 40.5 MiB, BLAS 1.4 MiB. One scale (`terrain_boulders`, 120 frames, `--lod-error 0.25 --shared-levels 0`,
  every boulder traversed): with `--cluster-memory 3` the clusters' fill (0.82) settles it at 1.28 and the terrain
  follows (its own fill 0.44); with `--terrain-memory 4096` the terrain's (0.88) at 4.6 and the clusters follow; with
  both and a camera moving 120 frames, then still, at 5.05, settled; the terrain cut at the clusters' scale of the frame
  before in every frame. `terrain_patch` at full resolution (`--lod-error 0.001`: 4096 nodes of level 0, the
  mesh's 524288 triangles) against `terrain_patch_mesh`: normals differ (by over 0.05) at 484 of 921600 pixels and depth
  at 1663, all but 91 on silhouettes; lit (640 x 360, 256 paths a pixel) the terrain against the mesh 70.7 dB, both
  against `aircli reference` of the mesh 49.9 dB (its noise), means within 0.02%. The rasterized first surface against
  the traced one (`terrain_vista`, `debugView=1`, one path a pixel, 16 frames): 959 pixels differ, at silhouettes. A
  camera moving 3 m a frame and turning (`--camera-motion 0,-1,3,0.2,0.05`, depth frames): no sky through the ground in
  31 frames; a camera's last frame after flying 96 frames against a still camera's at its `finalCamera` (noise-free
  normals, the same jitter): the same cut, 138 of 921600 pixels differ (19 walking).
  The render origin (`terrain_vista` flying 4 m a frame at 960 x 540, `--origin-reach 600`: the origin stepped before
  frames 31 and 139) against the same flight with `--origin-reach 0`: in every frame the same nodes made, BLAS builds,
  baked tiles and pages; depth (`debugView=5`) over 1% apart in at most 2 of 518400 pixels around the move, traced and
  rasterized, no sky through the ground; the shadow pages shifted, rendered none in the move's frame and started
  nothing again. Shadow pages (`terrain --sun 8,125`, the range's long shadows, 1280 x 720, `debugView=8`, 64
  accumulated frames) against traced shadows (`rasterShadows=0`): rmse 0.0013 (57.7 dB), the mean 0.1% brighter, all
  of it along the edge of the shadow a distant ridge casts, where the cascades stretched over the view
  (`shadowDistance=3000`; they reach 150 m, and rays do the rest) differ alike (56.8 dB, 0.14%: the filter's); after a
  walk of 90 frames 57.6 dB. A still camera's frames are idle after the first; walking, 0.9 pages a frame are drawn
  (18 at most), idle again 4 frames after the cut's last change. The shared scale under the motion rule (§8.22;
  `terrain_boulders` walking 100 frames, then still): with `--cluster-memory 1` it held at 1.48 while walking and came
  down to 1 once the camera had stood still; with `--terrain-memory 2048` it grew to 9.85, 10% a frame, and held; never
  finer while moving, the terrain at the clusters' scale of the frame before in every frame, the pages idle once it
  settled.
- **Limits**: no geomorphing (a node's change moves the surface by its error, at most `lodPixels`); the BLAS is built
  whole whenever the cut changes, and splitting it would not pay: a frame's change touches regions holding 4 - 7% of the
  cut's clusters at 512 m a region (1% at 128 m; walking and flying, 3000 - 15200 clusters), but most of a build's cost
  is fixed (0.131 ms, whatever the count), which a build of the changed regions' BLASes would still pay: it would save
  at most the clusters' part, 0.008 ms at 3100 clusters and 0.04 ms at 15200, for hundreds of TLAS instances; one
  terrain per scene, its heights fixed after loading (bodies deform it only within the deformation's window, 64 m
  round the camera: prints the window leaves are gone, and its 3 cm fine units hold a sole's outline, not its tread);
  D3D12 with DXR clustered
  geometry only (elsewhere a scene with a terrain is refused, like clustered meshes); the CPU reference does not draw
  it; the layers are procedural, and a DEM could come through `Terrain`'s constructor but none is fetched.

### 8.31 Vegetation: trees from photos, placement by rules, raster grass, opacity micromaps, leaf aggregation

Trees and shrubs are assets made from photos; where they stand is a pure function of a cell, a seed, biome rules and
the ground, so nothing about them is stored; grass is made every frame around the camera in the rasterized first
surface and never enters the TLAS. The trees are clustered meshes (levels of detail by leaf aggregation, opacity
micromaps on their cut out clusters) and stream with a world's cells (§8.29) over a terrain (§8.30): `terrain_forest`.

- **Species assets** (`python3 tools/air.py fetch-scenes vegetation`, into `.deps/scenes/vegetation`, never
  committed; `tools/blender/trees`): six photos from Wikimedia Commons (CC0, public domain, CC BY; `photos.json`
  records each one's URL, sha256, author and licence, `CREDITS.txt` lies next to the output) made into
  `vegetation.glb` in Blender (`build_trees.py`, a minute). Leaves are cut out of the photos (`treephoto.py`: the
  background's statistics, cuts between touching leaves, a clipped half mirrored), their other side derived (an
  upper side from an underside photo and back), recoloured into looks and packed into atlases with alpha (oak 2048 x
  1024, four leaves; hazel 2048 x 512, two); bark and turf are cropped, evened out and made to repeat (Efros-Freeman
  seams, the second one ending where it starts: a free end broke the sideways repeat in the tile's top eighth), with
  normal and roughness maps from their relief. Branches grow by space colonization (Runions et al.
  2007, `treegrow.py`) into crown envelopes of a main ellipsoid and lobes (`species.py`), their radii by the pipe
  model, tubes along rotation-minimizing frames; each root grows along its heading until the crown's points pull it
  (a hazel's stems from one stool: when the first pull stopped all the others, Hazel_A grew 2 of its 16 stems, 0.14
  m in radius); leaves are flat cards fit to each leaf's blade, in clusters at twig
  tips and on spurs, drooping with their length, their normals leaning with their fold. Three oaks (`Oak_A` 154k bark
  + 299k leaf triangles, `Oak_B` 98k + 188k, `Oak_C` 47k + 101k) and two hazels (`Hazel_A` 20k + 32k, `Hazel_B` 9k
  + 18k), a meadow material (`Ground_Meadow`, a quad as wide as its texture spans). Leaf materials are glTF MASK
  (cutout, foliage) with `airender` extras: `undersideOffset` (a back face reads the atlas this much further along u:
  the underside beside the upper side, cut out alike; `Material::undersideOffset`) and `translucency`.
- **Translucency** (`Material::translucency`, `MaterialData::translucency`): a thin leaf or blade lets the light through
  from behind, diffusely. The sun's next event estimation takes its light (Integrator.hlsli: a sun direction behind the
  surface is shadow-tested from the back side; its MIS weight is 1), and a share t / (1 + t) of the paths goes on from a
  leaf's other side (`LeafBehindShare`, `SampleLeafBehind`), for the sky's and what other leaves send: without it the
  shade of a crown, lit through its leaves, was near black. The hybrid's GI sends that share of its rays there (§8.35),
  and a leaf its rays hit takes as much of the light beyond through itself as if it were as bright behind it (the cached
  light and the continuation's, not the emitters the continuation reaches). Lamps are not looked for through a leaf: a
  path that went through one counts what it finds of them whole, and of the sun nothing, which was taken there. Left
  out: all but the sun's under ReSTIR GI and the hybrid GI's sample reuse, whose samples lie on the lit side
  (`kIndirectNoLeaves`: also in the frames of a moving camera that pause the reuse, or leaves would brighten as it
  moves; not at a fixed rate of 2 or 4, where it never runs). What goes through is bounded by what the surface does not
  reflect (`LeafTransmittance`, Bsdf.hlsli): per channel min(rho t, (1 - E_s(mu)) (1 - rho)) (1 - metallic), rho the
  base colour, t the translucency, E_s the specular lobe's directional albedo at the cosine mu. The diffuse lobe
  reflects at most (1 - E_s) rho, so reflection and transmission together stay within 1; before, rho t came on top of a
  full reflection, rho (1 + t), over 1 for bright leaves. A leaf's dark green (rho about 0.12) keeps all of rho t, a
  white furnace lets nothing through (`Bsdf_LeafScattersNoMoreThanItReceives`).
- **Placement** (`renderer/Vegetation.h`): `PlaceCell(cell, seed, rules, ground)` returns the plants whose foot lies
  in the cell (default 256 m), ordered by species and key, and depends on nothing else: a world streamed in cells
  (any cell, in any order, on any thread) and a scene made at once place the same plants, and every platform the
  same bits: positions are doubles, the transcendental functions PortableMath's (`PortableLog`, `PortableExp2`,
  `PortableSinCos`: the C library's differ between platforms in the last bits), and every random draw a statement of
  its own (the order in which a call's arguments or an operator's operands are evaluated is the compiler's to choose);
  `Vegetation_PlacementIsTheSameEverywhere` holds the hashes of a placement on level ground, on a terrain and of its
  instances' rotations. Per species
  (`SpeciesRule`, larger species first): candidates scattered over a world-aligned grid of squares (a Poisson count per
  square from its density, position, form, yaw, scale and priority from a hash of the seed, species and square); kept
  where the density map allows (patches of `cover` of the land, `patchSize` across, faded in by `patchiness`, times
  the optional `BiomeRules::density` function: clearings, roads, a terrain's masks), the ground's slope
  (`maxSlope`) and altitude; thinned to `spacing` by Matern's second hard-core process (a candidate stays unless one of
  higher priority lies within reach) and kept `clearance` from earlier species' plants. Candidates beyond the cell's
  border within the reach of every later rule take part, so neighbouring cells keep their distances across borders.
  The ground is a `GroundQuery` (height and upward normal under x, z): `PlaneGround`, `MeshGround` (rays straight
  down through a grid of a scene's triangles, the highest hit; the instances it uses chosen by a predicate), or
  `TerrainGround` (a terrain's `HeightAt` and `NormalAt` where it `Contains` the point, §8.30).
  `LoadVegetation` adds the asset's forms to a scene as meshes and materials, `AddPlants` instances of them.
- **The `forest` test scene** (by name; left out of the scene lists): a meadow on rolling ground 640 m wide (a steep
  knoll, a level plain beyond to the horizon) under a physical sky, oaks in groves (10 m apart, below 22 degrees of
  slope) and hazels in patches 4 m off the oaks (some 5400 plants, 0.97 M triangles of forms); a clearing round the
  camera. Close view: the scene's camera; wide view: `--camera 60,25,90,-20,8,-40,50`. Its trees are clustered
  meshes (Clustered trees, below); `forest_mesh` is the same forest of plain mesh instances. Without the assets: the
  meadow alone (and a warning).
- **Raster grass** (`raytracing.grass`, on with `raytracing.raster=1` where a material's `Material::grass` is above 0;
  `Grass.h`, `GrassFrameShared.h`): a sward of blades and the plants that stand in it, made around the camera every
  frame by mesh shaders into the visibility buffer after PrimaryRaster's passes. What grows is the scene's
  (`SceneDesc::groundCover`, `renderer/GroundCover.h`): blades per m^2, the mean blade's height and width, how far they
  gather in tussocks, open to the ground between their clumps (`gaps`) and bend over by themselves, how far height,
  colour and dryness wander over the meadow, the colours, how far the leaves' skins mirror the light (`gloss`), and up
  to 16 kinds of plants; `raytracing.grassDensity`, `grassHeight` and `grassWidth` above 0 override it, `grassPlants=0`
  leaves the plants out. Nothing of it is stored but maps that scroll with the camera and the plants' templates, and
  none of it is in the TLAS: rays see the ground under it.

  | Pass | What it does |
  |---|---|
  | `Grass.Ground` | what the plants stand on, from rays straight down (Ground maps, below) |
  | `Grass.Wind` | the wind they feel, this frame's and the frame before's: 5 levels of 128 x 128 texels from 0.5 m up |
  | `Grass.Trample` | where they are pressed to: 512 x 512 texels of 0.125 m |
  | `Grass.Cull`, `Grass.CullPlants` | a thread a patch of blades, a thread a cell of plants: what the frustum holds and the depth pyramid of PrimaryRaster's surfaces does not hide, into mesh shader groups of its level of detail |
  | `Grass.Args` | the groups' dispatches |
  | `Grass.Plants`, `Grass.Blades` | the groups into the visibility buffer and its depth, with ids they can be made again from |
  | `Grass.Surfaces` | what each pixel shows of the grass, 16 bytes a pixel (Records, below) |
  | `VirtualShadow.*`, `Grass.Light` | in the hybrid frame: the sun's virtual shadow maps (§8.32) where the grass's pixels need them, and the sun's share at each (Light without rays, below) |
  | `Grass.Sky`, `Grass.Ask`, `Grass.Indirect` | in the hybrid frame: the open sky's light, once a frame; the cells of the world radiance cache the grass stands in asked for (§8.35); each pixel's indirect light from them |

- **Blades** (`GrassBlade.hlsli`): a quadratic curve from the root, made whole from a hash of the blade's patch and
  number: place, height, width, facing, lean, how it turns about itself and colour; a third are short ones that fill
  the sward's foot, and all are drawn in towards the middle of a tussock of their quarter of a metre, share its tint
  and its dryness and lean out of it. They bend over by themselves as far as `GroundCover::arch` says (0.5: a sward
  that stands; 1.5: blades that lie across one another), some stiff and leaning from their foot, others arching over
  until their tips hang, a little more in the way their neighbours over two metres do. Low in the sward the air hardly
  moves: a blade of 10 cm gives way to the wind half as far as one of 40 cm. A blade is drawn at least 0.6 of a pixel
  wide (and has 5 segments to 1 by its length in pixels), and as many fewer of them are drawn as that makes them wider
  (`GrassBladesKept`): they cover what the sward does and its gaps stay open. Beyond `grassFullDistance` (7 m) and a
  little more their number falls by the square of the distance, out to `grassRadius` (250 m). That is enough where the
  look is flat and passes many blades; where it is steep (`GrassFacing`: a hillside, a view from above) as many stay
  as hide the ground until a blade is four pixels long, three times as far out at most. From 20 m up a meadow kept a
  twentieth of its blades at the picture's lower edge and showed its bare earth. Patches are drawn from the camera
  outwards, so that near blades hide those behind them before they are shaded; and pixels finer than those of 60
  degrees over 720 rows (a long lens, a larger picture) take all distances up to twice as far. The patches are 0.5 m x
  2^level wide and nested: every level is drawn over the ones coarser than it, each with a quarter of the density of
  the one below, its blades gone where a quarter of the sward's are left. So no blade is exchanged for another: the
  last ones of a patch grow in as the count passes them.
- **Plants** (`GrassPlantShared.h`, `GrassPlants.cpp`): grasses in flower (oats whose heads nod down the prevailing
  wind, dense spikes, feather grass with its awns), daisies, buttercups, sage, clouds of bedstraw, bunches of stiff
  leaves, herbs and small shrubs; stems and leaves take the sward's colours. A kind is a layer of cells around the
  camera, each with places a hash decides on, in patches of a noise from a metre up (a meadow changes from step to
  step: oats beside bare sward beside a cloud of flowers); there stands one of four variants of the form, which the
  program makes at load: a list of quads (lengths of stem, leaves, petals) in an order whose any first part is a
  thinner picture of the whole. With the distance a plant takes fewer of them, those that stay the larger for those
  left out, and beyond two and a half times as far as its every quad is drawn the plants themselves thin out. Nothing
  is drawn much thinner than a pixel (0.7 of one a stem, 0.6 a leaf or a grain): of what is thinner so many are left
  out, by a hash of theirs, that the others cover what all of them would. (All drawn that much wider than they are,
  half a meadow's pixels showed the stems of its oats, an even haze of straw before the sward; given the sward's
  colour, they still hid its gaps.) Plants reach twice as far seen from above as on a flat look, where those nearer
  hide them (`GrassPlantsReach`). A shrub stands alone, so it keeps 48 quads where the others keep 14 besides those
  that hold them up, its leaves come before its wood in the list (the other way round shrubs were black from afar: the
  twigs filled their first quads), and its few leaves are lit as its crown's outside. For the plants missing blades
  stand in: as many as their heads' area asks for are stems of theirs, as tall as they are and thin up to a head in
  the heads' colours (`GrassBlade::flower`), and beyond the blades the ground takes their tint, the more the flatter
  one looks at it (`GrassHeadsAt`). Shrubs are drawn as far as they show, some 500 m, and shade the sward behind them
  (`GrassShrubShade`: their crowns as ellipsoids of leaves). How many stand in a meadow and how large their heads are
  is measured rather than guessed: the `landscape` scene's file holds a meadow modelled leaf by leaf, 37 stems of oats
  on a square metre with 27 grains each, half a square centimetre a grain. A herb's leaves are broad enough to be looked
  at: each strip knows where on its leaf it lies and how far that bends there (`GrassPlantQuad::leaf`), and
  `BroadLeafAt` (GrassSurfaces.hlsl) gives the leaf one bend from stalk to tip, its folded halves, pale veins that let
  less light through with the blade puffed up between them, mottling, a paler lower side, and yellow margins on one in
  four or so; what is finer than a pixel fades out.
- **Records** (`GrassRecord.hlsli`): `Grass.Surfaces` makes each pixel's blade or quad again from its ids
  with the mesh shaders' code, once, and writes its distance, normal, albedo, roughness, how much of the sun and of
  the sky reaches it and where it was the frame before. The trace kernel, the hybrid frame's surfaces and rays and the
  ReSTIR passes read the record and know nothing of how a blade is made, and what the scene's clustered plants sway by
  is a structure of its own (`PlantSwayShared.h`): a change of the grass compiles its own shaders only. The ids are
  written by a pixel shader of the grass's own (`GrassIds.hlsl`), not the clusters' (`RasterClusterIds`), which does
  the same: mesh shaders that share a pixel shader must give it the same outputs in the same places. A driver's
  pipeline library (NVIDIA 621.47) keeps one variant of a pixel shader for all of its pipelines, laid out for the
  first one's outputs; loaded from it, the blades' ids read 0 and their pixels showed the sky's ground, from a
  program's second run on and never in its first.
- **Light** (`GrassSurfaces.hlsl`, `GrassLeaves.hlsli`): how deep in the sward a point lies decides how much light
  comes to it, by the leaf area above (`GrassAreaAbove`; Beer's law, the leaves in clumps): the blades', 1.6 times
  what is drawn of them (a sward's short leaves and last year's are too many to draw), and that of the plants standing
  over them. The sky's light goes into the point's albedo, the sun's beside it, and as much of its skin's mirror light
  is left (the whole sky's gleam on blades deep in the sward made it pale and blue), none where the leaves are matt
  (`GroundCover::gloss` 0, `GrassMirror`: a rough skin mirrors the sky too, which on leaves of a twentieth's albedo is
  as much blue light as they reflect green). A leaf lets the sun through (Translucency, above). Under others it lies
  in flecks of sun, not in an even dusk: each 3.5 cm of it is in the sun or in the shade, as often as light comes
  through what stands over it (`GrassFleck`, its mean the same), which is most of a sward's contrast. One that is less
  than two thirds as wide as it is drawn is lit the more as the mean of evenly turned leaves the thinner it is (Ross
  1981), which glow against the sun and gleam at grazing angles. Near the camera the blades cast their shadows on each
  other by a march through the frame (§8.34).
- **Light without rays** (`raytracing.grassRasterLight`, on; the hybrid frame of §8.34; `GrassLight.hlsl`,
  `GrassIndirect.hlsl`): the pixels of the grass and of the ground under it send no rays, neither to the sun nor for the GI, and hand
  nothing to a denoiser. The trees', shrubs', rocks' and slopes' shadows on it come from the hybrid frame's virtual shadow
  maps (§8.34; read with texels twice as wide as elsewhere, `VsmReceiverDepth`: soft shadows on blades hide no more;
  where rays take the other surfaces' sun, of half `virtualShadowPages` and for its pixels alone), its own blades'
  from the march through the frame; the blades cast into no map, which wind would redraw every frame. So they need none
  of the distance the lookup keeps between casters and surfaces that cast themselves (the cuts' errors, 0.4 m at 60 m in
  `landscape`), which took the shade of shrubs from the grass at their feet: a far bank was 48% brighter than by rays,
  23% without it (shade finer than the maps' texels is still missing there). What moves casts into these maps too
  (`VirtualShadowMaps`' `movers`; characters, balls, not blown leaves), the pages under it drawn again while it does.
  Where no map says yet (pages take a frame or more to render after a cut or under another sun) the sun's rays do, as
  for every other surface. Its indirect light
  is the ground's it stands on: a pixel in 16 asks for the world radiance cache's cell there (`Grass.Ask`,
  `CacheAsk`), whose own rays gather the sky and what stands around (`Indirect.AskedTrace`: 2 a frame, 4
  while it knows little, 16 where it knows nothing, along a sequence that fills the hemisphere evenly over the frames)
  and shade and train what they hit as the GI's do, and then every pixel looks its cell up. The cells learn before the
  lookup in the same frame, so that one new to the view, or all of them under a sun that moves, shows its own light and
  no stand-in. Rays go per cell, some 16 x 16 pixels, not per pixel, and a cell keeps what it learned. The sky's own shape, nine coefficients made from the
  same 256 directions every frame, says how much of that light falls on a leaf that faces another way than the ground
  (`GrassIndirectLight`), the sward around adds what it throws back, and the open sky stands in where no cell
  had room in the cache. Such pixels are marked (`kPrimaryHitCacheLit`): the GI, its reuse and the reflections leave them out, and
  without lamps they go around NRD as noiseless ones do (`kNoiselessGuide`); lamps light them through ReSTIR DI as they
  do everything else. Off, or in a debug view: the frame's rays, which see no blades (the sun's too, whatever
  `rasterShadows` says).
- **Beyond the last blade** the ground itself is shaded as the sward seen from its top: a half space of leaves whose
  light and sight fade alike with depth (`GrassCanopy`, single scattering), over the same maps' heights, colours,
  heads and wind, taken over as the blades thin out (`GrassBladesShare`), so that a grassland goes on to the horizon
  as it looked before. It hides of the ground what the leaves that are not drawn would, and the ground between them
  lies in the shade of all of them, drawn or not, and of the clump on the sun's side of a gap; tufts too fine for the
  maps are noise that leans the sward's surface (`GrassTufts`), and the heads above it stand in bunches half a metre
  across (as an even veil of their mean colour they turned a meadow seen from 40 m up brown and flat).
- **Ground maps**: a clipmap of 5 levels of 512 x 512 texels from 0.2 m to 3.2 m (to 819 m), addressed by world texel
  modulo their size, so they scroll without copies. A texel holds the ground's height and normal, how much and how tall
  grass grows there, its leaves' colour and the share of dry ones, what stands above it and the sun's share past the
  shrubs (all of the density on slopes to 45 degrees, none beyond 60). Only the texels the camera moved over are traced,
  and a row in 32 of the others in turn (faster for 16 frames after the geometry streamed or the scene changed), all of
  them for another scene, and none while nothing grows and nothing presses anything down. A ray straight down takes the
  first top of something that is not steep, past undersides (by the vertex normals) and steep sides, and past a top
  without grass more than a metre above the next top (a branch, a roof: grass grows under trees), but not into a solid
  (a closed mesh's top entered and not left: none inside a boulder); the rays pass what sways in the wind (a tree's
  modelled leaves) by its instances' mask (`kInstanceMaskSways`; foliage has its own): stepping through crowns of such
  leaves took 2.1 ms a frame of `landscape`, up to 8 while it moved on, and takes 0.08 without them. Grass stands in
  water up to 10 cm deep and in none deeper, nor where something without grass covers the ground within a hand's breadth
  of its height: four short rays a texel find the stones of a path that dips in and out of it (`Covered`). Across a step
  between texels the blades take the texel they stand in, not a blend (no blades standing in the air at a table's edge).
  A hit's triangle is decoded by the code every shader shares (`HitTriangle` in GrassMaps.hlsl: a clustered mesh's by
  `ClusterLoadTriangle`, the terrain's by `TerrainTemplateTriangle`, §8.30); on a terrain the grass grows where its
  grass layer lies (the virtual texture holds its share), not on its soil, rock, scree or snow.
- **What presses it down**: the dynamics' colliders (`slots::kDynamicsColliders`, §8.28: balls as deep as they come
  into the blades; the walker's feet stand for its legs, which part the whole sward around them), the limbs of the
  scene's figures in sight (`FigureScene::AddPressers`: the joints of the legs below the knee, from their poses) and the
  capsules a game sets (`Scene::SetGroundPressers`), away from them and along their motion. Pressed plants spring back
  half way within a second and rise for good over the next minute, so a trail stays behind who walks there.
- **Wind**: the plants follow the scene's wind through a low pass: each wave of the field is weakened by how fast it
  changes at a point, as a spring of 1.2 Hz responds (`BladeWind` in Grass.cpp): unfiltered, the smallest eddies shook
  the blades at 7 Hz and more, a new pose every frame, which DLSS smeared. On top of it gusts cross the sward in
  fronts (two octaves of noise drawn out across the wind, drifting with it), and every plant sways at a rate of its
  own. Where the ground stands for the sward, the fronts pass over it as a sheen.
- **The render origin** (§8.29): the maps' windows are kept in whole texels relative to the render origin; when it
  moves (steps of 1024 m, whole texels of every map and whole cells of the noises' lattices) the windows move by as many
  texels. The ground's coarser levels do not wrap within such a step: a phase a level (`GrassFrame::groundPhase`) keeps
  every texel where it lies, so nothing is traced again or lost (pressed grass stays pressed).
  What a hash decides takes the world's cells. The wind is placed by the scene's origin (the same offset as the
  dynamics').
- **Plants of clustered meshes sway with it** (`ClusterInstance::sway`, `renderer::PlantSway`; `PlantMotion.hlsli`,
  `PlantSway.hlsli`; `raytracing.plantSway`): trees, shrubs and reeds that stand in the scene as meshes (§8.22) take
  the same wind's map. A plant bends about its foot like a beam under an even load, swings there at a rate that falls
  with its height, and a tree's branches and leaves move on it; `renderer::PlantGive` says how far a plant of a height
  yields (6 cm for a metre of a meadow's plants and a m/s, trees far less). What walks through low ones lays them down
  as it does the sward (the trample map), those over 1.5 m it leaves alone. Where a point goes depends on where it
  rests and on its plant's foot and height alone, so a plant's meshes, clusters and levels of detail stay together,
  and nothing is stored per plant. PrimaryRaster's mesh shaders move the vertices, their cull shader widens the
  clusters' bounds by the most they can move (`PlantReach`, which `Grass_PlantsMoveWithinTheirReach` checks), and the
  passes that make a hit again from its ids do the same for its triangle and for where it was the frame before (the
  motion vectors), all of them from `PlantSwayFrame`. The TLAS keeps the plants at rest: their shadows, the light in
  them and their mirror images stand still.
- **Opacity micromaps** (DXR 1.2; `renderer/OpacityMicromaps.h`, `rhi::OpacityMicromapArrayDesc`; on where
  `DeviceCaps::opacityMicromaps`, `aircli --no-opacity-micromaps` turns them off): per triangle of a mesh whose
  instances all cut out alike (one texture set, cutoff and `uvScale`; plain textures), the opacity of
  its 4^level micro-triangles in four states, baked on the CPU at load from the alpha the test reads (mip 0, bilinear,
  repeating): opaque where every texel the filter can blend there (0.05 texel wider) reaches the cutoff, transparent
  where none does, unknown between. A micro-triangle spans some 2 texels (level 8 at most, every level lowered until
  the states fit 128 MiB); a triangle in one state throughout takes a special index, and identical micromaps are
  stored once (the forest's 638k leaf triangles are copies of its atlases' cards: 10 micromaps, 0.2 MiB; sponza's 35k
  cutout triangles: 3781, 2.4 MiB). `Scene::Upload` builds the array before the BLAS, whose cutout geometries link it
  (OMM triangles, not opaque); their instances force no opacity (a forced non-opaque instance would make the opaque
  micro-triangles candidates again), other cutouts stay forced non-opaque, the rest forced opaque. Traversal commits
  the opaque micro-triangles and skips the transparent ones without a candidate; only the unknown ones (4% of the
  forest's) reach `AlphaCutsOut`, whose answer decides as before. Queries that force non-opacity to take every
  triangle (`FirstOpaqueHit` of the volume shadow maps, debug view 6) skip transparent micro-triangles too: cutouts
  shade the volume shadow maps in their shape, not as quads. Debug view 22 counts the alpha tests of the camera ray
  and its sun shadow ray: per pixel 0.91 on the forest, 0.04 with micromaps (wide view 1.11 and 0.05, sponza 0.078 and
  0.016); the trace pass took 7.8 and 4.8 ms at 1280 x 720 (`raytracing,dlss,tonemap`, `raster=1`, `spp=1`; with
  traced camera rays 6.6 and 4.0 ms), sponza's 4.4 and 4.0 ms; the forest's acceleration structures 9 MiB more. The
  images agree but for ties: of the wide view's 921600 base colour pixels (4 frames) 34 changed, 30 of them at the
  same distance (the other BLAS takes the other triangle where a ray meets a shared edge or crossing leaves). Clustered
  meshes take them too (Clustered trees, below).
- **Leaf aggregation** (`ClusterMeshPart::leafCards`, `renderer/src/ClusterLeafCards.h`; per glTF mesh by
  `airender.leafCards` in its extras, which `build_trees.py` writes on the plants' meshes, or for a whole file of
  somebody else's that marks none, `ClusterImportOptions::leafCards`, `aircli clusters --leaf-cards`: a part that turns
  out to be no cards is built as any other): a clustered mesh so marked has the levels of detail of its cut out (MASK)
  primitives made by aggregating their cards, not by simplifying them. A simplifier drops whole cards or welds them into
  shards and counts a vanished leaf's error as its size: on the oaks its levels kept 57, 31, 17, 9 ... 1% of the leaf
  area at errors that stayed near 0.1 m, so a distant crown went bare. Pieces (triangles joined by shared positions,
  half a cluster at most, else the part is built as any other) are ordered along a k-d tree of their centres; clusters
  are runs of them, groups runs of 16 clusters. Within a group, halving the cards along their longest extent pairs them;
  of a pair the larger card stays, scaled by sqrt((A1 + A2) / A1) about its centre and moved to the pair's area-weighted
  centre, so a level holds about half the cards and all of their area (the canopy keeps its coverage; an aggregate keeps
  its card's normals and texture coordinates, `Cluster_LeafCardsKeepTheirTextureCoordinates`). A pair over twice the
  median error of its group's pairs stays apart. Leaves of more than two triangles, cut round their outline, are thinned
  before they pair, as long as that moves them less than the median pair would: each simplified to half its triangles
  and scaled about its centre back to its area (paired at once, a leaf of ten triangles would stand for its neighbours
  while its own outline still cost what it did in the model). An aggregate's error is its distance from the part's own
  cards it stands for, both ways (their vertices from it; its vertices and the middles of its triangles and edges from
  the nearest of them), so a cut at an error moves no card further; a group's error is never below its clusters'. The
  levels go through clodBuild's callbacks: the builder writes, measures and trees them as any other part's. Unmarked
  meshes are built as before, so existing caches stay valid (marking a file changes its stamp, and so its cache's
  fingerprint). On the forest's asset (its export as a .gltf beside its buffer, which the cluster import needs; `aircli
  clusters`, whose `levels[].partAreas` holds each part's area per level): the oaks' leaves halve level by level at 100%
  of their area, Oak_A's 453k triangles (299k of leaves) down to 104 in 12 levels, group errors (median) 0.10, 0.17,
  0.24, 0.35, 0.50, 0.71 m, the whole asset's 0.97 M triangles in 1.5 s.
- **Clustered trees** (`ClusterVegetation`, `renderer/Vegetation.h`): each form (three oaks, two hazels) is a
  clustered mesh made in memory from the asset's meshes (`LoadVegetation` reads the .glb, so the glTF cluster import
  and its external buffers are not involved), its parts bark and leaves, the leaves aggregated by their cards (Leaf
  aggregation, above), and cached in `vegetation_clusters/vegetation.clusters` under the scene assets (the forms
  built in parallel when the cache does not hold them, 1.5 s). The forms' materials follow the first form's
  (`VegetationLibrary::clusterMaterialBase`, every plant's material base); distant instances share levels of a
  mesh built once (§8.22: 17 shared levels of the five forms, 362 clusters). Cut out clusters are non-opaque in their
  CLAS, so the alpha test runs on them as on meshes; the rasterized first surface and the virtual shadow maps cut
  them out in their pixel shaders by the texture coordinates and material the mesh shader passes them: reading the
  geometry pool in a pixel shader raced with DirectStorage's writes of groups streaming into it (validation errors),
  so only compute and mesh shaders read it. At 1280 x 720 (`raytracing,dlss,tonemap`, `spp=1`, RTX 5070; every part
  at its measured errors) with `raster=1` the close view took 24.9 ms a frame instead of the meshes' 41.7 (the
  visibility pass 7.9 ms instead of 28.6, the trace pass 8.1 instead of 6.2), the wide view 26.2 instead of 51.0
  (visibility 10.0 instead of 39.0); with traced camera rays 16.6 instead of 12.0 (the trace 7.3 instead of 5.2: a
  cluster BLAS of foliage traces slower than the meshes' BLAS). The whole forest is resident (69 MiB of geometry, 59
  of CLAS, in pools of 1.6 times every group's bytes, §8.22); the process takes 2.8 GiB of video memory, the meshes'
  1.2 - 1.6.
- **Opacity micromaps on clusters** (`SceneDesc::clusterMicromaps`, `ClusterOpacityMicromapSet`): baked on the CPU
  at load from every level's cut out clusters (`ClusterGeometry::GroupGeometry`), their texture coordinates decoded
  as the GPU decodes them (`ClusterDecodeUv`). A triangle's key is its corners on a grid of 1/16 texel and the bake
  widens each micro-triangle's box by 1/16 texel, so the one micromap of a key holds for every triangle with it.
  `BuildClas` arguments link them (an array, a 32-bit index per triangle) and the CLAS and cluster BLAS operations
  allow them (`ClusterOpLimits::opacityMicromaps`, D3D12 `ALLOW_OMM`); without `DeviceCaps::opacityMicromaps`
  (or with `--no-opacity-micromaps`) none are made. The forest: 1353712 cut out triangles of all levels, 20
  micromaps in 0.3 MiB (49% of the micro-triangles opaque, 47% transparent, 5% left to the alpha test), baked in
  0.3 s. Alpha tests per pixel (debug view 22) fell from 1.19 to 0.042 (the meshes': 0.89 and 0.036), the trace pass
  from 10.4 to 7.3 ms with traced camera rays and from 12.6 to 8.1 with `raster=1`; in the terrain forest's wood
  (`raster=1`, 1280 x 720) the frame from 44.0 to 36.7 ms, its trace pass from 18.1 to 12.5, its alpha tests from
  1.98 to 0.075 per pixel. Of the wide view's 921600 base colour pixels (4 frames) 9 changed.
- **A forest on the terrain** (`terrain_forest`): the terrain's world (§8.30) with oaks in woods over its valleys
  and lower slopes and hazels in their understorey and along their edges (`TerrainForestRules`: oak stands in patches of 420 m over 62% of the land,
  below 24 degrees of slope, thinning out over the 140 m below the tree line's approach; hazels in patches of 90 m,
  3.5 m off the oaks). The plants are a world of cells (§8.29) whose `WorldCellSource` is a `VegetationCellSource`
  on a `TerrainGround`: level 0's cells (256 m) hold the hazels, loaded within 600 m, level 1's (512 m) the oaks,
  within 2.4 km (at most 1024 plants a cell, 98304 in all). A cell's plants are placed when it is made, on a worker,
  as clustered instances relative to its corner (the difference taken in doubles), so the frame thread's work does not
  grow with the world: the world's 0.05 - 0.10 ms a frame (at most 0.45) while cells stream. Views: in the oak wood on
  the valley's floor (`terrain_forest`: 116 cells, 43201 plants), on the meadow where the wood begins, the wood
  filling the valley below (`_edge`: 34551), and from high on the range over forested valleys and ridges (`_vista`:
  23587). Without the assets: the terrain alone. The render origin follows the camera in steps of 1024 m: a flight
  over the canopy, 1.2 km along the valley at 6 m a frame (`--origin-reach 600`, `--cluster-validate`), moved it once
  on the way, made 172 cells and dropped 34 (the world's work on the frame thread 0.12 ms a frame, at most 0.35),
  without validation errors, and its last frame, 40 frames after it stopped, matched a still camera's at its
  `finalCamera` (means 0.3% apart, 16 x 16 blocks 0.26 of 255 on average, none 12 apart); the grass's ground and
  trample maps keep their world texels across the moves (The render origin, above).
- **Performance of the grass** (RTX 5070; the hybrid frame with DLSS Ray Reconstruction, `raytracing,dlss,exposure,
  tonemap`, `hybrid=1`, `spp=1`; the last four fifths of 160 - 400 frames; ms on the GPU). Another program held a
  quarter of the card, whose slices fall into any pass: "frame" is the median and 95th percentile with them, "passes"
  the sum of the passes' medians, which leaves them out. Each row but the last column ran twice, the grass on and off
  in turn; "moving" goes 5 cm (`landscape`: 3 cm) a frame.

  | View | Frame (p95) | Passes | without grass | Grass |
  |---|---|---|---|---|
  | `grassland`, 1920 x 1080, still | 6.8 - 8.9 (14.4) | 6.4 | 4.8 | 1.29 |
  | moving | 7.1 - 9.8 (15.0) | 6.7 | 5.1 | 1.48 |
  | `grassland`, 2576 x 1683 at scale 0.5, still | 7.9 - 10.3 (15.7) | 7.6 | 5.9 | 1.38 |
  | moving | 8.5 - 8.7 (16.2) | 8.1 | 6.2 | 1.57 |
  | `landscape` over the lake, 1920 x 1080, still | 20.6 - 23.7 (24.6) | 16.0 | 15.3 | 1.10 |
  | moving | 21.8 (22.8) | 14.2 | | 1.08 |
  | from above (`--camera -61.106,44.007,-20.92,-58.954,42.075,-20.124,31.4`), still | 24.1 (24.9) | 16.2 | 14.8 | 1.30 |
  | by the brook (`--camera 37.6,0.5,26.6,31.5,-0.75,28.4,48`), still | 27.4 (28.1) | 19.3 | 19.2 | 0.92 |
  | moving | 26.7 (30.3) | 20.1 | | 0.80 |
  | by the brook, 2576 x 1683 at scale 0.5 | 30.8 (33.7) | 22.6 | | 0.96 |

  (`landscape` with `--cluster-memory 500,500`; with the pools its budget gave it, 933 MiB each, its trees are finer and
  the lake's passes take 21.) Of the grass in `grassland`, the blades take 0.46, the plants 0.30, the records 0.19, the
  ground's maps 0.15 at rest and 0.33 moving; the rest of what it adds is the light on it.
- **Performance** (1920 x 1080 under DLSS Quality: 1280 x 720 rendered; `raytracing,dlss,tonemap`, `raster=1`,
  `spp=1`, `--profile`; RTX 5070; 100 frames to warm the clocks, then the mean and 95th percentile of 150 frames'
  GPU time, ms; a walk goes 0.1 m and turns 0.1 degree a frame, the flight goes 3 m; first surfaces: the visibility
  pass with the clusters' cull, the late pass and the depth pyramid; full detail: every part at its measured errors).
  No frame took twice the mean in any run, the frame thread worked 1.0 - 2.6 ms a frame, the world's part of it
  0.05 - 0.10 (at most 0.45), and the video memory's pressure stayed at 0.28 - 0.39.

  | View | Frame (p95) | First surfaces | Grass | Trace | ReSTIR GI | DLSS | Full detail: frame, first surfaces |
  |---|---|---|---|---|---|---|---|
  | `terrain_forest`, still | 34.1 (34.9) | 9.8 | 0.14 | 12.1 | 9.4 | 2.3 | 36.8, 12.5 |
  | walking | 36.8 (38.8) | 9.4 | 0.47 | 12.5 | 9.6 | 2.3 | 39.1, 11.8 |
  | flying over the canopy | 34.1 (40.1) | 10.5 | 0.55 | 8.6 | 6.4 | 2.3 | |
  | through a 20 degree lens | 36.1 (37.0) | 10.6 | 0.07 | 13.3 | 9.4 | 2.3 | 36.9, 10.9 |
  | at the wood's edge (`--camera -800,111.54,500,-799.81,111.38,499.03,60`) | 25.2 (25.7) | 9.6 | 0.15 | 7.1 | 5.8 | 2.3 | 28.9, 12.9 |
  | from the range's slope (`--camera -450,582.98,1350,-449.64,582.80,1349.08,60`) | 13.7 (14.2) | 2.4 | 0.03 | 4.1 | 4.7 | 2.3 | 14.1, 2.6 |
  | `forest`, still | 23.5 (24.0) | 6.9 | 0.16 | 8.0 | 5.9 | 2.3 | 25.0, 8.4 |
  | walking | 25.3 (26.5) | 6.7 | 0.29 | 8.5 | 6.2 | 2.3 | |
  | `terrain_forest` at 2576 x 1683, scale 0.5 | 39.9 (40.6) | 11.2 | 0.14 | 14.3 | 11.0 | 3.0 | |
  | walking | 42.3 (44.4) | 10.5 | 0.48 | 14.6 | 11.3 | 3.0 | |
  | the terrain alone, the wood's camera | 9.7 (10.0) | 0.07 | | 3.1 | 4.1 | 2.3 | |
  | aimed at | 16.7 | 4 | 1 | | | | |

  The flight's virtual shadow maps took 4.1 ms (their pages rendered again as it passes). The first surfaces are the
  cut's triangles: in the wood 674k clusters at a pixel's error, the visibility pass bound by the mesh shaders' work
  on them. The bark's errors are weighed 0.5 (`ClusterMeshPart::errorWeight`, §8.22): its silhouettes look the same
  at two pixels as at one (against full detail the images' means are within 0.12%, 0.6% through the 20 degree lens,
  their local contrast, a 5 x 5 high pass, within 0.2%, their 16 x 16 blocks 0.25 of 255 apart on average at most; a
  walk's frames change from one to the next as much as at full detail), and the first surfaces took up to 3.3 ms
  less (2.6 in the wood). The leaves keep their errors: weighed 0.7, 0.5 and 0.35, the wood's visibility pass took
  6.7, 5.0 and 3.7 ms instead of 9.1, but the distant canopies' local contrast rose 8, 19 and 31% at the wood's edge
  (aggregated cards keep a canopy's area and colour, not its texture at the pixel's scale: fewer, larger cards
  average less, and the canopy sparkled), while the wood's own changed 1%. Tried and dropped: culling the triangles
  that cover no pixel's centre in the mesh shader (`SV_CullPrimitive`; the image did not change) made the pass
  slower, 9.1 to 18.8 ms, 16.7 with the test off (the vertices' clip positions in groupshared memory and a barrier:
  fewer groups at once); a mesh shader for the opaque clusters without texture coordinates gained nothing. Leaf cards
  trimmed to the smallest quadrilateral round what the alpha test can keep of each leaf (`build_trees.py --cards quad`,
  `treephoto.fit_quad`: mip 0, bilinear, within a texel of a texel at the cutoff less a byte's rounding, the stalk left
  out; in the rectangle's plane, texture mapping and normals: 0.88 of its area, hazel 0.95, oak 0.84 - 0.89; the same
  two triangles; unclustered, `forest_mesh`, the image the rectangles' but for rounding at the outlines) took the
  leaves' draws from 4.30 to 4.04 ms in the wood (3.22 to 3.08 in `forest`), the trace pass unchanged, but their
  aggregates took the distant canopies further from full detail (a cut at 0.25 pixels, accumulated): local contrast
  beyond 100 m +12.7% against the rectangles' +10.9% at the wood's edge (base colour; lit +36 and +32%), +6.2 and +5.9%
  over the vista (lit +23 and +21%), its 16 x 16 blocks' error there 0.010 against 0.008 (lit); so the rectangles stay.
  Cards cut closer with more corners were slower, the draws and the rays following the cards' triangles, not their area:
  polygons of 5 - 6, 6 and 8 corners (0.69, 0.66, 0.63 of the rectangles' area, 1.5, 2 and 3 times their triangles) took
  the draws to 5.2, 5.8 and 6.9 ms and the trace pass from 12.0 to 12.5, 13.1 and 13.7 (traced camera rays: 10.8 to
  11.3, 11.8, 12.6). The frame is the lighting's: the trace pass and ReSTIR GI through the canopies take 21.5 of the
  wood's 34.1 ms (on the terrain alone 7.2), so with its first surfaces at the 4 ms aimed at, the wood's frame would
  still take 28.
- **Validation**: `Vegetation_PlacementIsAPureFunctionOfItsInputs`, `Vegetation_SpacingAndClearanceHoldAcrossCells`,
  `Vegetation_DensitySlopeAndAltitudeRules`, `Vegetation_MeshGroundFindsTheHighestTriangle`,
  `Vegetation_TerrainGroundIsTheTerrains`, `Vegetation_PlacementIsTheSameEverywhere`,
  `Vegetation_CellSourceSplitsThePlacementByLevel` (a cell source's levels hold what one placement over the same land
  holds, made again alike), `Vegetation_ForestSceneRenders` (`forest` clustered, `forest_mesh` not),
  `Vegetation_TerrainForestStreamsHeadless` (cells stream in as the camera walks, the render origin moves with the
  camera kept, the grass stays), `Vegetation_RasterGrassHeadless` (the grass's passes on the Null device, its arguments
  read as indirect arguments and by the mesh shaders), `Grass_PlantsHeadless` (the plants' passes with it),
  `Grass_PlantsKeepWithinTheirTemplates` (a kind's variants within the size their culling takes),
  `Grass_LeavesScatterWhatTheyDoNotAbsorb`, `Grass_FineStemsKeepTheirArea`, `Grass_FlecksOfSunKeepItsMean`,
  `Grass_FarShrubsShowTheirLeaves`, `Grass_SeenFromAboveHidesItsGround`, `Grass_HeadsStandAboveTheSward`,
  `Grass_HeadsNodDownTheWind`, `Grass_FiguresAndSetPressersReachTheGrass`, `Grass_PlantsMoveWithinTheirReach`,
  `Grass_TheIndirectLightIsItsDirections`, `Hybrid_GrassRasterLightHeadless` (the grass's own light: which passes run,
  in which order, and none of them with it off), `Grass_GroundMapsKeepTheirPlacesOverOriginMoves`, `Grass_AnotherSceneTakesItsPlace` (scenes swapped under one
  renderer), `Integrator_LightBehindALeafIsCountedOnce`, `Cluster_LeafLevelsVersionLeavesPlainQuadsAlone`,
  `Grass_ClusteredPlantsSwayHeadless` (the wind's map in the draws and the passes that find their hits again, and none
  of it where nothing sways), `Bsdf_LeafScattersNoMoreThanItReceives`, `Integrator_LeavesLetTheSkysLightThrough`,
  `OpacityMicromap_*` (micro-triangles tile their triangle in the API's order, the bake is conservative against bilinear
  alpha everywhere, special indices and shared micromaps, which meshes get them, the Null device's checks of arrays,
  links and instance flags, the scene building them before its BLAS; on clusters: every level's cut out clusters linked,
  a card's copies sharing few micromaps, each triangle's states holding for the coordinates its own cluster decodes, the
  CLAS and cluster BLAS operations allowing them), `Cluster_LeafCard*` (every cut keeps the cards' area, each level
  about half the cards, a cut lies within its error of the cards both ways, a closed part beside them keeps closed cuts,
  a part of no cards is built as unmarked, the glTF mark), `Cluster_LeavesAreThinnedBeforeTheyPair`,
  `Cluster_PartErrorWeightsScaleTheirCut` (a part's weight scales its groups' errors and its trees', nothing else); on
  the GPU, close-ups of blades and leaves against their photos, `--profile` for the grass's passes,
  `--no-opacity-micromaps` against the default with debug views 2 (noise-free) and 22.
- **Not yet**: lamps looked for through leaves (the paths find their light alone), grass in the sun's shadow maps and in
  what rays see (the sward throws no shadow on what stands beside it, and a mirror shows the bare ground), swaying
  plants' shadows and mirror images that sway with them, figures that push aside what is taller than 1.5 m, leaves
  recycled around the camera, the ground beyond 150 m from a terrain's virtual texture, trees beyond 2.4 km (an HLOD of
  the forest's cells, §8.29), and tracing clustered foliage as fast as its meshes (the forest's trace pass 7.3 ms
  against 5.2 with traced camera rays), the frame aimed at in the terrain forest (Performance, above: the lighting
  through the canopies), and the leaves' first surfaces at fewer triangles with the look of full detail.

### 8.32 Virtual shadow maps

`raytracing.virtualShadows` (on; with `raytracing.raster`, §8.23) gives the rasterized first surface the
sun's shadows from virtual shadow maps instead of the cascades: a clipmap of 16 levels around the camera, each
16384 x 16384 virtual texels in pages of 128 x 128, of which only the pages the visible surfaces read are
rendered, into a pool of physical pages, and kept from frame to frame until what they show changes. The filter,
the traced sharp edges and the bias for the clusters' coarser shadow cut are the cascades' (§8.23); what changes
is where the depth comes from. Files: in `src/renderer`, `VirtualShadowMaps.*` (the passes and the
cache), `shaders/shadows/VirtualShadowCache.hlsli` (the page logic: marking, invalidation, eviction, allocation, the render
list, culling and what the lookup may read; compiled as HLSL by the passes and as C++ by the model, as
`DynamicsStep.hlsli` is, §8.28), `VirtualShadowModel.cpp` and `VirtualShadows.h`
(the model: the passes' steps in their order over the same state words on the CPU, for tests; the report's
counts), `shaders/shadows/VirtualShadow*.hlsl` (the passes, thin over that code), `VirtualShadowPages.hlsli` (page
arithmetic and where a lookup reads, shared with the CPU), `VirtualShadowSample.hlsli` (the lookup),
`VirtualShadowShared.h`. The hybrid frame has a set of its own (§8.34; the raster grass among its receivers, whose
pixels ask for coarser pages: `VirtualShadowMaps::Use`, `VirtualShadowReceivers.hlsli`), into which what moves by itself
casts too (`movers`: characters, by
the sphere around each part as its joints pose it (`GpuScene::posedInstances`), the dynamics' balls, never blown
leaves). Where its pages show each of them is kept (`VirtualShadowPlace`: place, turn and pose), and one found
elsewhere makes the pages under both places dirty. A kept place, not the instance's transform of the frame before: a
ball thrown again starts without motion, and its old shadow stayed. Nothing looks in frames in which none of them may
have moved (`GpuScene::castersVersion`), which can be idle like any other.

| Pass | What it does |
|---|---|
| `VirtualShadow.Reset` | when the cache starts again: the page table, the pool's free list, the cluster bits |
| `VirtualShadow.Shift` | frames the render origin moved (§8.29): where the camera was when each page was rendered follows the GPU's positions |
| `VirtualShadow.Moving` | with `movers` (the hybrid frame, §8.34), frames in which some may have moved: a thread per 64 triangles of what moves by itself, one per skinned part: the rendered pages under where they show it and under where it is, dirty |
| `VirtualShadow.Mark` | a thread per pixel of the visibility depth: the pages its lookup reads, from its footprint's level to the blocker search's, set in a bit array (a wave sets a page once) |
| `VirtualShadow.MarkParticles` | frames of the hybrid whose scene has particles to draw (`Use::particles`, §8.44): a thread per slot, 65,536 a frame at most: the pages of the one level a living, lit particle in the camera's view reads |
| `VirtualShadow.Changes` | frames that compare the shadow cut: its new clusters, and the terrain cut's new slots (§8.30), make the rendered pages under them dirty (one wider than 4096 pages of a level walks the pool's pages for it) |
| `VirtualShadow.Casting` | frames where streamed instances began or stopped casting (§8.29): the rendered pages under their boxes dirty in every level |
| `VirtualShadow.Update` | a thread per table entry: pages scrolled out of their window released, needed ones stamped with the frame, missing or dirty ones requested; the pool's ages counted |
| `VirtualShadow.Evict` | when the requests outnumber the free pages: the least recently used pages not needed this frame freed |
| `VirtualShadow.Allocate` | requests get physical pages, coarser levels first |
| `VirtualShadow.Args` | the frame's render list (missing pages first, then dirty ones, up to the budget) and the culling's dispatch |
| `VirtualShadow.Cull` | a thread per caster (a cluster of the shadow cut, a slot of the terrain's cut, 64 triangles of a mesh instance): (caster, page) pairs for the listed pages its sphere or box covers, found through 8 x 8 blocks of pages (one wider than 4096 pages of a level walks the render list for it) |
| `VirtualShadow.DrawArgs`, `VirtualShadow.Clear`, `VirtualShadow.Render` | the pairs' mesh dispatches; the listed tiles cleared; depth drawn by mesh shaders, a group per pair (cutout chunks and clusters with their alpha test, a cluster's texture coordinates read from the geometry pool as the raster's cutout clusters read them, `ClusterAccess.hlsli`, §8.22) |
| `VirtualShadow.Finish` | the listed pages marked rendered, the budget adapted |
| `VirtualShadow.Readback` | the counters, read a few frames late (the report's `virtualShadows`) |

- **Layout**: light space keeps its axes while the sun stands still, its depth running along the sun over the
  extent of the scene and of the places its movers came to (§8.28, `VirtualShadowDepths`). A mover that leaves it
  begins the pages again, with room for 64 m or half the extent more on that side: something that falls out of the
  world does so about a dozen times on its first 8 km, not in every frame. Level L has texels of 2^L / 512 m (2 mm
  at level 0, 64 m at 15) and a window of 128 x 128 pages centred on the camera and snapped to pages; its table is
  addressed modulo the window (a page keeps its entry while
  the window scrolls; an entry remembers its absolute page). Physical pages are tiles of 130 x 130 texels in one
  D32 atlas (a ring of their neighbours' texels: the filter's bilinear taps never cross a tile), 64 to a row;
  `virtualShadowPages` (2048) of them, of which a frame renders `virtualShadowBudget` (384, see Measured) at most
  (a frame whose pairs overflow their list drops its renders and halves the budget, which then doubles back; the
  opaque pairs fill the list from its start, the cutout ones from its end, so that either may take most of it).
  Everything runs on the GPU from the visibility buffer; the CPU uploads the frame's light space and windows.
- **Marking**: a pixel's level is the coarsest whose texels are no larger than its footprint (`virtualShadowLodBias`
  moves it); it marks the pages within the filter's reach (16 texels and 3 more) at that level and every coarser
  one to the blocker search's. The lookup reads what was marked: a page left for a later frame (the budget, a full
  pool; a dirty one too) is replaced by the next coarser level, and where no level has its pages the sun's rays decide.
- **Cache**: a page is rendered when it is needed and missing, and again when dirty; the oldest pages not needed
  are evicted when the pool runs short. Another sun direction, scene version, depth range or pool, or a frame
  without the cache, starts it again. Mesh instances change only with the scene's version; the dynamics' leaves and
  balls are not drawn into the kernel's maps (their shadows are traced, as with the cascades, §8.28); into the hybrid
  frame's the balls and characters are (`Use::movers`). Clustered geometry (§8.22): in
  frames where the shadow cut may differ (the camera moved or turned, `geometryVersion`, the cut's error scale)
  each of its clusters sets two bits (hashes of instance, slot and group) in a bit array of 16 bits per cluster of
  the list's room; a cluster whose bits were not both set in the last compared frame's array is new. Its own sphere
  (`slots::kClusterSlotSpheres`, made with its slot, which the raster's culling takes too, §8.23; its group's sphere
  is several times wider and dirtied 2.7 times the pages; a copy of their own, measured by a pass of theirs, cost 32
  MiB and 0.05 - 0.09 ms a moving frame for the same image), grown by its group's error (what it replaced lies within
  it), makes the rendered pages under it dirty in the levels whose texels are at most that error over
  `virtualShadowCutTolerance` (24 texels): where the change shows. Removed clusters need no test: the new ones
  cover what they covered within that error. At 6 texels a walk through `landscape` (0.05 m and 0.1 degrees a frame)
  drew 97 pages and 141,577 pairs a frame again and the hybrid's sun took 11.1 ms, at 24 texels 4 pages, 1973 pairs
  and 0.84 ms, for a picture as far from the rays' (its trees 11.1% brighter against 10.9%); without a limit 0.75 ms,
  but 17.2%. A page drawn from an earlier cut keeps its bias right: the cut's error
  and the camera's position when it was drawn are stored with it. What a streamed instance (§8.29) stops casting
  leaves no new cluster behind: the scene lists the instances given a slot or giving it back, dropped or shown again
  (a cell's instances coming and going, an HLOD taking their place or leaving it) with their boxes over every level of
  detail (`slots::kClusterCasterChanges`); `VirtualShadow.Casting` makes the rendered pages under each box dirty in
  every level, and the cut is compared in that frame (what began casting brings new clusters).
- **Render origin** (§8.29): the GPU's positions are relative to it, and it moves in steps of 1024 m, no whole number
  of pages in most levels. So the levels' grids are placed in the world's light space (the camera's light space
  coordinates plus the origin's, in double), the depths measured from the world's zero over the scene's box in the
  world (the box comes relative to the origin in floats, rounded again at each move: the range is kept while the box
  stays within it), and the mesh instances' chunks (boxes in the description's coordinates) uploaded again with the
  offset to the origin (`GpuScene::DescriptionToGpu`): a move leaves every page valid. Only where the camera was when
  a page was rendered is relative to the origin, and `VirtualShadow.Shift` moves it with the GPU's positions.
  `prop_world` (`--world-offset -246,0,0 --origin-reach 600`, strafing 0.7 m a frame at 1280 x 720, the origin
  stepping 1024 m in frame 83) rendered in every frame exactly the pages the same path rendered with the origin at the
  world's zero (`--origin-reach 0`: 9, 18, 42, 20 in the move's frames), and started nothing again; its direct light
  (`debugView=8`) differed from that run's by rmse 0.0003 in the move frame (0.05% of the pixels) and up to 0.003
  later, as much as with the cascades (0.0005; 0.003), and changed from the frame before as much (rmse 0.050 both).
- **Idle frames**: a frame whose camera, image size, casters (`geometryVersion`) and settings are those of a frame
  whose counters showed nothing rendered, deferred, dirtied or missing adds no passes (`virtualShadows.idle`); a
  frame whose streamed instances began or stopped casting, or whose render origin moved, is never idle, and where
  particles read the maps every fourth is not (they fly on under a camera that stands). Only
  the camera's jitter moves the depth meanwhile, by less than a pixel, which the marks' margin covers. The dynamics'
  movers (`motionVersion`, Zorah's leaves in the wind) keep frames idle where they cast nothing: they are no casters, so no page they could
  change is kept, and a receiver they uncover reads the pages its neighbours marked (the marks reach 19 texels,
  9.5 - 19 pixels' footprints at its level and twice that at the next), else a coarser level's or the sun's rays:
  never a wrong page, at most a coarser one. On `zorah_courtyard` (wind 4 m/s, a still camera) 117 of 120 frames
  were idle, `debugView=21` showed no page missing after 295 idle frames, and their last frame's direct light
  differed from the same frame with fresh marks in 6 pixels (rmse 4.8e-5), less than two runs of one command.
- **Lookup** (`VirtualShadowSample.hlsli`): the cascades' PCSS, each step at the level that suits it: the blocker
  search at the level whose texels make its disc at most 16 texels wide, the filter at the finest level from the
  footprint's whose texels make the penumbra at most 16 texels wide and whose pages are rendered. Taps compare the
  texels with the receiver's plane where they lie (from its geometric normal, the slope clamped at 8): searched at
  a coarser level than it is filtered, the surface itself read as blockers towards the sun, and at a low sun the
  filter's farther taps striped the ground near the camera (`sunset`: up to 1.7% darker over the bottom 90 rows).
  The bias is a texel and a half plus the larger of the page's cut error and the receivers' (§8.23). A block's four
  table entries are loaded before any is tested, and each page's render position and cut error come in one load
  (`VirtualShadowPhysical::rendered`): tested in turn, each load waited on the test before it, and on Zorah's still
  frames the trace pass took 0.41 - 0.48 ms more than with the cascades, now 0.11 - 0.26 (medians of 100 frames, two
  runs). The image moved in 0.12% of the pixels, single noisy ones of either sign: the cascades' image moved
  alike between the two binaries (the driver's code for the rest of the kernel; the DXIL computes the same).
- **Debug and report**: `debugView=21` colours a first hit by its footprint's level (blue the finest, through green
  to red 8 levels coarser), darkens page borders, brightens pages rendered this frame and shows missing ones in
  magenta. The status's `virtualShadows` (each frame in aircli's report): needed, cached, rendered, deferred,
  allocated, evicted, released, overflow, invalidated, changedClusters, pairs, pairOverflow, wide, budget,
  poolUsed, idle, memoryBytes.
- **Measured** (RTX 5070, 1920 x 1080, `raytracing,tonemap`, real time, 1 spp; the shadow passes' GPU time a frame,
  milliseconds, the mean of the last 50 - 55 of 80 frames after streaming settled, the largest in brackets; walking
  `--camera-motion 0.02,0,0.05,0.15,0,60,20`, 1.6 m/s turning 4.5 degrees a second at 30 frames a second; flying
  `0,0.01,0.6,0.6,0,60,20`, 18 m/s turning 18 degrees a second):

  | | still | walking | flying |
  |---|---|---|---|
  | `zorah_courtyard`, cascades | 0 | 6.60 (7.06) | 5.63 (6.86) |
  | `zorah_courtyard`, pages (tolerance 6, budget 384) | 0 (0) | 1.42 (2.52) | 4.57 (7.82) |
  | the same, budget 256 / 1024 | | 1.42 / 1.40 | 3.77 (5.57) / 4.65 (9.32) |
  | the same, tolerance 1 / 4 / 8 (budget 1024) | | 4.26 / 2.14 / 0.93 | 8.48 / 6.15 / 3.52 |
  | `sunset`, cascades / pages | 0 / 0 | 0.08 / 0.11 | 0.07 / 0.13 |
  | `textured` (`--sun 35,40`), cascades / pages | 0 / 0 | 0.03 / 0.16 | 0.02 / 0.07 |

  Zorah needs 600 - 700 pages: still, every frame after the first three is idle, its leaves blowing (the same with
  the render origin and the clusters' texture coordinates in, §8.29, §8.22: walking 1.42 and 1.43 ms, 2.50 and 2.52 at
  most, in two runs); walking, 78 a frame are drawn again (32 000 pairs), flying 303 (133 000; the pool full),
  against 415 (2.35 million pairs, 39.5 ms) with the groups' spheres for bounds. The budget bounds the flight's peaks: 384 is reached in 3 of its last 55
  frames (up to 145 pages left for the next ones), 1024 in none (529 at most), 256 in 52 (137 pages a frame left).
  Against tolerance 1 with the whole pool for a budget (direct light, the flight's last 8 frames) 384 differs in
  0.19% of the pixels on average and 1.0% at most, 1024 in 0.06 and 0.19%, 256 in 0.77 and 1.4% (as far as the
  cascades); the last frame in 0.20, 0.20 and 1.4%, walking in 0.11% at all three. 384 keeps 1024's mean and last
  image and lowers the peak by 1.5 ms; 256 lowers it by 3.8 but gives the pages' sharpness up while flying. A start
  renders its 600 - 700 pages over two frames, coarser levels first. The lookup costs more than the cascades': the
  trace pass took 0.11 - 0.26 ms more on Zorah's still frames and 0.20 - 0.21 on `sunset`, 0.07 - 0.10 less on
  `textured` (medians), so the frame's GPU time came out 0.07 - 0.19 ms longer still, 5.0 shorter walking and 0.7
  shorter flying (`sunset` 0.20 - 0.23 longer, `textured` 0.05 - 0.17 shorter). The small scenes have few
  casters: the marking (0.1 ms at this size) costs more there than drawing the cascades again. What a tolerance keeps
  (a moving camera's last frame against the same run at tolerance 1, direct light): pixels differing 0.03% at 4,
  walking and flying alike, 0.11 / 0.20% at 6 and 0.20 / 0.35% at 8, where the cascades differ from the pages in 1.3 -
  1.5%. Memory: 184 MiB with clustered meshes (the atlas 132, the pairs 32, the state and the cluster bits 20; the
  clusters' spheres are the slot table's), 167 MiB without, against the cascades' 64. Images: the accumulated direct light
  (`debugView=8`, 64 frames of 4 spp, a still camera) against traced shadows (`rasterShadows=0`), rmse and psnr:
  `sunset` cascades 0.00098 (60.2 dB), pages 0.00045 (66.9 dB); `textured` 0.00095 (60.5 dB), pages 0.00069 (63.3 dB);
  `zorah_courtyard` 0.0956 (20.4 dB), pages 0.0912 (20.8 dB) (both let through the light the bias for the shadow cut
  admits, §8.23 Limits); `sponza --cluster-meshes` (its vines and plants cutout clusters, alpha tested in the pages)
  cascades 0.0519 (25.7 dB), pages 0.0466 (26.6 dB). The pages are sharper near the camera (2 - 4 mm texels where
  the first cascade has 9 mm) and keep far shadows' shapes. They are the default: closer to traced shadows in every scene measured, and where shadows
  cost (a large scene, a moving camera) a fifth to four fifths of the cascades; the cascades stay for small scenes and
  little memory (`virtualShadows=0`).
- **Limits**: D3D12 (mesh shaders), as the cascades; 2.6 - 2.9 times their memory. The casters are the cascades'
  shadow cut (4 pixels of the output height): pages are sharper than its geometry near the camera, and a fast camera
  changes the cut everywhere, so a flight draws half of its pages again every frame (its peaks 7.8 ms with the
  budget, 9.3 without, above the cascades' 6.9). Pages kept by the tolerance are up to that many texels off the
  current cut; idle frames miss pages only the jitter's other phases need (the next coarser level stands in). The
  lookup reads up to two blocks of 2 x 2 pages per pixel and costs up to 0.26 ms more than the cascades' at
  1920 x 1080. The budget is a count of pages, measured at 1920 x 1080: a larger image needs more pages a frame
  while the camera moves, and leaves more of them for the next frames.
- **Validation**: `VirtualShadow_*`: the passes' page logic run by the model on the CPU (a still camera renders no
  pages after its first frame and its lookup reads only rendered pages, a moving one renders only the new ones,
  changed casters dirty pages only where the change shows, a change or a caster wider than 4096 pages of a level
  reaches every page under it, the clusters' bits find the cut's new clusters, another sun starts again, the budget
  leaves pages for later frames, overflowing pairs halve it and every page is rendered later, the least recently
  used are evicted, a full pool never evicts the frame's own pages, a move of the render origin keeps every page and
  shifts where it was rendered from) and the passes on the Null backend (meshes, cutouts, clusters, idle frames, a
  still camera staying idle while movers move; `World_VirtualShadowsFollowTheOriginAndTheCellsHeadless`: in a world
  the origin's move keeps the cache, the cells' instances coming and going make their pages dirty, and a still
  camera's frames come back to idle after both); on the GPU, `virtualShadows=0|1`
  against `rasterShadows=0` (accumulated `debugView=8`), and a moving camera's last frame against a still camera's
  at its `finalCamera`.

### 8.33 Cluster data on disk: compression and DirectStorage

Clustered geometry streams from its cache file (§8.22). Up to builder 5 the groups' blocks lay in it as built
(Zorah: 60.0 GB), the file was mapped, and tasks copied every group read into the frame's upload memory for a Copy
pass into the geometry pool. Builder 6 stores every group compressed with GDeflate, and on D3D12 DirectStorage reads
groups straight from the file into the geometry pool and decompresses them on the GPU; without its reads (the Null
backend, Vulkan, `--no-direct-storage`) the mapped file stays, with the tasks decompressing (its codec on the
processor). Without the runtime (Linux, missing DLLs) there is no codec: see Format.
Files: `rhi/RHIFileReads.h` (the reader and the codec), `src/rhi/src/d3d12/D3D12FileReads.cpp` (DirectStorage),
`src/rhi/src/null/NullDevice.cpp` (`NullFileReader`), `ClusterGeometry.cpp` (`StoreClusterGroups`, `GroupGeometry`),
`ClusterScene.cpp` (`ReadIntoPool`).

- **Runtime**: DirectStorage 1.4.0, the NuGet package `Microsoft.Direct3D.DirectStorage` that
  `cmake/AirThirdParty.cmake` downloads like the others (headers MIT; `dstorage.dll` and `dstoragecore.dll`
  redistributable under the DirectStorage SDK license, noted there), as `air_directstorage` (`AIR_WITH_DIRECTSTORAGE`).
  The two DLLs are copied next to the D3D12 executables and loaded at run time from the executable's directory
  (`LoadLibraryExW`; no import library), so a build without them runs, its caches uncompressed; the runtime's
  telemetry is off (`DStorageSetConfiguration1`).
- **Format** (`kClusterBuilderVersion` 6): `ClusterGroup::storedBytes` and `compressed` in the metadata, the blocks
  in DirectStorage's GDeflate (`DSTORAGE_COMPRESSION_DEFAULT`: the best ratio saved 0.1% more on sponza, the fastest
  lost 2%), compressed on the build's tasks as each mesh finishes (`StoreClusterGroups`). Every group, even one that
  grows: DirectStorage copies uncompressed requests on a queue of its own and decompresses on another, and the two
  writing one pool raced (the debug layer reported writes into `Clusters.GeometryPool` from both). Sponza's clustered
  geometry takes 7.15 MB of 11.70 (0.61); Zorah's 45.00 GB of 59.98 (0.75; float positions and octahedral normals
  hardly compress, the 8-bit indices do), its cache 45.8 GB instead of 60.7. A build without the codec stores groups
  as they are (`compressed` 0) and reads either; a compressed cache without it fails to load and is built again,
  uncompressed, in its place: the whole build (Zorah's half hour), after which it stays uncompressed for every build
  that shares it, and the build fails at its end if another process has the file open. A group that does not decompress (a damaged file) reads as zeros and is logged.
- **Reads** (`rhi::FileReader`, `Device::CreateFileReader`: DirectStorage on D3D12, none elsewhere): `OpenFile`,
  `Enqueue` (a file range, GDeflate or not, the destination buffer and offset, a tag), `Submit(afterGpuWork)` (a
  ticket), `CompletedTicket`, `TakeFailure`, `Capacity` (requests in flight at most). One queue of the device's
  capacity (8192; the reader takes 8128 so that signals never wait), 128 MiB of staging, GDeflate decompressed by
  the driver's metacommand where `GetCompressionSupport` says so (an RTX 5070 with driver 621.01 does), else by
  DirectStorage's shader, else on the CPU. `afterGpuWork`: the writes wait for the graphics and compute queues' work
  submitted before; a copy queue of the reader's own waits for their fences and signals one the requests wait for
  (`EnqueueRequests` with a fence), so reading and decompressing go ahead and no queue of the device waits. Failures
  come from DirectStorage's error event (`RetrieveErrorRecord`): the scene drops its reader and the tasks read what
  was in flight again.
- **In the scene** (`ClusterScene::ReadIntoPool`): with a reader, a requested group (Reading) takes its place in the
  pool and its slots as an upload would, within the reader's capacity (not the uploads' bytes per frame: Zorah's cold
  start settled in 0.98 - 1.06 s instead of 1.15 - 1.21 s), and its stored block is read into that place
  (Arriving); once its ticket completes (looked at when the frame begins and again before reading: a read that
  takes most of a frame arrives a frame earlier) it is sized like an uploaded group. No upload memory, Copy pass or
  CPU copy. Memory an eviction freed may still be traced: frame E's dynamics trace frame E - 1's TLAS before its
  uploads, which may hold the evicted groups. So reads go out at once unless a group was evicted lately: in frame E
  itself they wait for the next frame to begin and then for the work submitted then (`afterGpuWork`), within the
  frames in flight after E for the work submitted so far.
- **Fallback**: the mapped file, the groups read and decompressed (`GroupGeometry`) on Normal-priority tasks into
  the frame's upload memory, the Copy pass (`--no-direct-storage`, `ClusterSettings::fileReads`). The Null device's
  reader (`fileReads = On`, for tests) checks every request (an open file, ranges within the file and the buffer,
  no writes overlapping in flight, data that decompresses to its size), writes nothing and completes a frame later.
- **Measured** on Zorah (RTX 5070; an NVMe drive without BypassIO, which a file system minifilter does not support,
  so reads take the regular I/O stack; 1920 x 1080, `raytracing,tonemap`, `accumulate=0`, `spp=1`, `--lod-error
  1,4,4,0`; 200 frames from a cold start at the default view, then 60 frames moving 0.25 m and turning 3 degrees
  each, then 140 still: `aircli render --scene zorah --stream-frames 0 --frames 400 --camera-motion
  0,0,0.25,3,0,60,200`). Until streaming settled after the cold start: builder 4 (mapped, uncompressed) 1.07 s
  from a cold file and 0.98 s from the file cache; builder 6 with tasks (GDeflate on the CPU) 1.87 and 1.01 - 1.11
  s; DirectStorage 0.98 - 1.06 s (3 runs; unbuffered: always from the disk), in more frames (31 - 38 against 17 -
  23) because they are shorter: the frame thread took 17 - 19 ms a frame against 32 - 38 with tasks and 34 - 51
  with builder 4 (no copies into upload memory). The streaming's own CPU time: DirectStorage about 1 ms a frame in
  the cold start and 0.2 during the move (44 - 60 ms over a run); the tasks 350 - 710 ms a frame summed over the
  workers in the cold start and 120 during the move (15 - 33 s over a run, mostly decompression). DirectStorage
  read the 7033 coarsest groups (61 MB) in 119 ms and batches of 4000 - 7000 groups (66 - 164 MB) in 56 - 106 ms,
  1.0 - 1.6 GB/s. From a load's start (the feedback read back, 3 frames after the traversal marked the group) to
  its CLAS build: 150 ms (4 frames) during the move on every path, the feedback's and CLAS sizes' round trips
  rather than the reads, and streaming settled 8 frames after the move stopped on every path (builder 4: 7 - 8);
  in the cold start, where loads queue behind each other, 320 ms on average with DirectStorage and 300 (warm file)
  to 585 ms (cold) with tasks. The groups streamed compress less than the file's average: 1.46 GB read for 1.80
  GB of geometry (0.81). Our GPU passes took the same time on both paths (profiled frames of the move: 34.7, 42.1
  and 41.4 ms against 35.4, 41.4 and 41.1), yet the move's frames took 71.5 ms (median) with DirectStorage
  against 61 - 68 with tasks and 67 with builder 4: the frames waited longer for the GPU, probably for
  DirectStorage's decompression between them (some 350 small requests a frame); not attributed further.
- **Report** (`aircli render`): `clusters.reads` (`fileReader`, `mappedFile`, `memory`), `loads`,
  `meanLatencyMs`, `meanLatencyFrames`, `maxLatencyMs` (from the frame a load began to its CLAS build), `readBytes`,
  `streamedBytes`, `streamCpuMs`; per frame `readBytes`, `uploadedBytes`, `streamCpuMs`, `latencyMs`,
  `latencyFrames`, `streaming`.
- **Validation**: `Cluster_CacheReadsBackWhatWasWritten` (every group compressed with the codec, read back),
  `Cluster_FileReadsStreamIntoThePoolHeadless` (the Null reader: no uploads, the latency, a damaged group dropping the
  reader for the tasks). On the GPU, clustered sponza read by DirectStorage and by the tasks: 256 accumulated frames
  against a reference of 16384 samples per pixel, rmse 0.01644 and 0.01643, the means equal; debug views 1 and 2
  within 0.0008.

### 8.34 Hybrid rendering: the rasterized frame's direct light

`raytracing.hybridDirect` (off; real time over the rasterized first surface, §8.23, D3D12 with ray queries) takes the
first surface's direct light from the path tracer's next event estimation and computes it over the rasterized
surfaces instead, deferred: the sun analytic over its disc, without noise, times its visibility, which the virtual
shadow maps (§8.32) know, or (`rasterShadows=0`) rays across the disc measure and filters denoise as visibility; the
emissive triangles' light stays ReSTIR DI's (§8.7). The
indirect light stays the paths' (ReSTIR GI) unless `hybridIndirect` (§8.35) takes it: the kernel
then computes the first surface's emission and triangles' light alone, this the sun's over it, and §8.35's passes the
indirect light, each part once. `raytracing.hybrid` is the preset, the editor's default where the device can run it: in
real time `raster`, `hybridDirect` and `hybridIndirect` on (§8.35's mode B, a frame of the hybrid's own), whatever they
are set to (an OR in the frame's settings; accumulating, the path tracer stays the reference, its paths the indirect
light too, and the status says so). The status's `hybridSupport` says whether the device can run it (ray queries, mesh
shaders, which rasterize clustered meshes, terrain and the sea, and the passes' shaders); where it cannot, the editor
starts with the paths and its Hybrid switch says why, as it says why a frame fell back. aircli and the parameters'
defaults leave it off: tests, golden snapshots and the reference comparisons rely on them. Files:
`src/features/raytracing/src/lighting/HybridDirect.*` (the passes and their history), `shaders/lighting/HybridSurfaces.hlsli` (with
`HybridSurfaces.hlsl` and its variants `HybridSurfacesLayered.hlsl`, coats and subsurface materials, and
`HybridSurfacesVolume.hlsl`, real-time volumes' shadow maps), `HybridSunRays.hlsl`, `HybridShadowTemporal.hlsl`,
`HybridShadowFilter.hlsl`, `HybridAirRays.hlsl`, `HybridAirTemporal.hlsl`, `HybridCompose.hlsl`, `HybridShared.h`, and
`RasterHit.hlsli` (the camera ray's hit from the visibility buffer: one copy for the kernel and these passes).

| Pass | What it does |
|---|---|
| `Hybrid.Surfaces` | a thread per pixel: the camera ray's hit from the visibility buffer (`RasterHit`, traced where it is empty) and its surface (`LoadSurface`, the kernel's); the sun's light were nothing in its way, where its rays start, the filters' guides (view depth, the geometric normal, motion along the instance's own motion); in a frame of its own also what the kernel's first vertex writes |
| `VirtualShadow.Light` | with `rasterShadows`: how much of the sun's disc each surface sees by the virtual shadow maps, soft over its penumbra (the grass's pixels: `Grass.Light`, §8.31); less than 0 where no page is ready |
| `Hybrid.SunRays` | where the maps do not know, or without them everywhere: `hybridSunRays` (1) rays per pixel across the sun's disc, accept-first-hit against the whole TLAS (cutouts, clustered cuts, the terrain, movers); under grass a march through the frame for the blades' contact shadows; the fraction that saw the sun and the blockers' mean distance |
| `Hybrid.ShadowTemporal` | the visibility accumulated along the surfaces' motion (a pixel at rest: over its footprint), its rays weighed by their samples' sun light; a history this frame's rays around the pixel depart from is clamped to them |
| `Hybrid.ShadowFilter` | two passes: a disc over the surface as wide as the penumbra, taps weighed by how far their visibility is from the pixel's |
| `Hybrid.AirRays` | in a frame of its own under `airShadows` (§8.9): one pixel of each cell of `hybridAirCell` x `hybridAirCell` (4) pixels a frame, in turn, draws a point along its camera ray and traces the air's two rays from there, to the sun's disc (through the clouds' shadow) and to the sky |
| `Hybrid.AirTemporal` | the cells' visibilities of the sun and the sky over frames (64 still, 8 moving), along the surfaces' motion, where a cell's surface lay at the same depth |
| `Hybrid.DirectLight` | the sun's light times the visibility into the frame's samples: after the trace; in a frame of its own after ReSTIR DI, also the air's light where it is lit (its parts times the cells' visibilities) and writing the first surface's direct light whole (`Hybrid.SurfaceLight`) |
| `Hybrid.Compose` | in a frame of its own, last: `HybridIndirect`'s parts into the samples and the denoisers' signals (none without them) |

- **The sun's light**: the kernel's BSDF (`EvaluateSurfaceBsdf`: every lobe, coats, flakes, a leaf's light from behind,
  the surface of a subsurface material) over the disc, times the sun's radiance and solid angle, the clouds' shadow
  (`CloudSunTransmittance`, §8.19), the real-time volumes' (`SunTransmittance`, §8.13), and the air and the cloud layer
  between the camera and the surface. A mirror's lobe at one direction is a spike or nothing; over the disc it reflects
  the disc's light. A surface of one specular lobe takes its BSDF at a representative point, the direction nearest its
  mirror direction on a disc somewhat smaller than the sun's, its specular part scaled to the lobe's convolution with
  the disc at the disc's middle; the smaller disc's radius makes up the energy GGX's falloff carries beyond its edge
  (`HybridSunLight`). Against GGX's convolution with the disc (on the CPU: roughness 0.02 - 0.2, views at 0 and 70
  degrees) the glint keeps its energy within 2.5%, its peak within 12%, and the light beyond two disc radii is 0.16 to
  1.0 times the convolution's. On the pool's water under a low sun (`--sun 20,30`, `textureFilter=0`; 32 frames' mean
  against the path tracer's accumulated direct light, view 0 less view 15) the light 3 - 10 pixels from the glints fell
  from 11.5 to 1.2 times the reference's, 1 - 3 pixels from 3.9 to 0.5 times. Coats and their flakes, whose lobes
  differ in roughness, take every lobe widened by the disc's angular radius at its centre (`WidenRoughness`): the same
  peak and energy, but GGX's tails of the widened width, 4.6 - 10 times the convolution's light beyond two radii at
  water's roughness (a halo about the glints) and 1.3 to 2 times at 0.05. Points facing away from the sun get none and
  trace no ray; nor do the water kernel's pixels (water surfaces, every pixel with the camera in the water; §8.37).
- **The sun's maps** (`rasterShadows`, on, with `virtualShadows`): one set of virtual shadow maps for every first
  surface of the frame, `PathTracer`'s own beside the kernel's (`PrimaryRaster`'s, whose edges and movers rays take):
  what moves by itself (characters, thrown balls) casts into it, and a shadow's edges are the filter's, not traced, so
  that no pixel sends a ray once its pages are there. What a lookup misses beside a surface (casters nearer than its
  bias: a texel and a half of the search's level and the cuts' errors, 0.4 m at 60 m in `landscape`, which took a
  canopy's own shade from it and opened gaps under what stands on the ground), `VirtualShadow.Light` looks for in the
  frame (`VsmLookupBand`): a march through its depth over that distance, longer under a low sun, 16 steps at most (others every
  frame where they leave pixels out),
  from where the depth shows the surface (a plant the wind sways is lit where it rests). What it meets counts as 0.1 m
  deep or two pixels, more where the camera sees the surface at a slant, not as the whole bias: a tree metres in front
  of a far wall would shade it by its outline. It has to lie a quarter of a pixel above the surface's plane, or the
  surface would shade itself where the texels' centres lie beside the march. Leaves lit from behind get none (the
  depth shows the leaf itself before all behind it). The raster grass reads the same maps a level coarser
  (`VsmReceiverDepth`); with its raster light off it is left to the rays. The panes of the glass layer cast nothing
  (it filters the sun through them). Blown leaves cast into no map (their pages would be drawn again every frame) and
  so throw no shadow here. With `rasterShadows=0` the rays take the sun, and the grass alone keeps maps, of half the
  pages.
- **Visibility, not light**: the rays measure only whether the sun is seen (a Fibonacci lattice over the disc, shifted
  per pixel and frame); only that fraction is filtered, so the textures, normal detail and highlights the light shows
  stay sharp, and NRD and DLSS see a frame whose shadows are already smooth. The shift is an R2 sequence over the
  pixel's frames (low discrepancy in both dimensions: its history covers the disc) plus interleaved gradient noise per
  pixel in each dimension (neighbours sample other parts of the disc). One noise for both dimensions, as the kernel's
  8 edge rays take it, puts the two shifts on a line through the unit square: one ray then samples a spiral over the
  disc whose mean direction lies an eighth of the disc's radius off its centre, and a rim segment of the disc was
  sampled from never to 1.7 times its share by its side; penumbrae came out shifted and lopsided.
- **Over frames**. At rest the history is read at the same texel. A settled open
  receiver with a matching ray can update just its count and light. On a moving receiver the surviving
  bilinear coverage limits the inherited weight at disocclusions. Each nearby ray
  tests its own motion vector. Coherent changes on the ground under moving casters
  can reset an obsolete history.
  During motion last frame's visibility is read through Catmull-Rom's 4 x 4 taps where
  all of them hold the same surface (the point's depth in that view, the normal; clamped to the 2 x 2 around it), else
  through those of the bilinear 2 x 2 that do, and takes this frame's rays with weight 1 / n, up to
  `hybridShadowHistory` (32) frames, 8 while the surface moves across the screen (more than 0.1 pixel a frame). A
  history holds the mean of its pixel's jittered rays (over the pixel's footprint), so it is read along the motion
  alone: read where each frame's jitter put the point, it would be resampled between texels every frame, a still
  camera's too. Read between texels, a history loses detail every frame (bilinear taps spread it by f (1 - f) of a
  pixel's variance; no interpolation keeps a shadow a pixel wide), which the rays make up only at the history's pace:
  with 32 frames while moving, sponza's rod shadows faded during a move and they and the shadows' edges were still
  soft 30 frames after it stopped (the visibility's 99th percentile difference from a still camera there 0.058; with
  the cap and Catmull-Rom 0.026, bilinear 0.034; through dlss the worst 16 x 16 block 33.5 of 255, now 18.7, virtual
  shadow maps 16.3). Whether the history still holds is a test: the 3 x 3 rays around the pixel on its
  surface against last frame's histories where each of their points was. In a still scene the rays are draws of the
  visibility those histories estimate, so their sum departs from the histories' by its deviation (the rays' binomial
  spread, or the visibility's spread over the history's frames where that is larger, and the histories' own, a short
  history's larger; never less than half a pixel's visibility: `HybridDepartureVariance`, `HybridIsStale`) at most 3
  times; further, what casts the shadow moved (a leaf blown into the sun, the walker), and the history is clamped to the
  rays' mean plus or minus 1.5 deviations and keeps 2 frames. The clamp alone, every frame, took a thin shadow away:
  where a rod high above the floor halves the sun along a line a pixel wide, the 9 rays around a pixel of it all reach
  the sun one frame in eight, the clamp's range shrank to 1, and the line's visibility rose from about 0.5 to 0.8
  (sponza's rods). A pixel at rest (the camera where it was, its point moving less than a hundredth of a pixel a
  frame) holds the mean over its footprint instead, whichever surface the frame's jitter puts its sample on: a tap
  holds its surface where the two depths lie within a factor of two of each other, whichever came first
  (`HybridSameFootprint`), or where its history was kept over the sky, and a sample on the sky or facing away from the
  sun carries the history on. Measured against the frame's depth alone, a far sample went on with a near one's history
  while a near one after a far one started again, and distant canopies before farther ones settled up to 6% darker
  than their rays (16 x 16 blocks), 11% under a low sun. Tested sample by sample, the jitter moved a
  still camera's samples across thin leaves', twigs' and blades' edges, the test failed, and the pixel started again
  from one binary ray (terrain_forest flickered 9 points more than under the kernel's sun); moving, the strict test
  stays, so nothing leaks between surfaces under motion. The surfaces in a footprint see different sun light (a sunlit
  blade, the ground in its shade), and the frame shows each sample's light times the history's visibility, which is
  on average the light the samples receive only if each ray counts by its sample's light: a ray's weight is that light
  over n times the history's mean of it, at most 1 (`HybridRayWeight`; the light is the motion texture's w, the mean
  part of the history), and a sample's light counts for at most twice that mean (`HybridCappedLight`): weighed by
  their light alone, the slopes of a normal map turned towards a grazing sun, tens of times a roof's mean light, made
  the history of a few binary rays, and prop_world's well speckled (0.40% of its pixels flickered with a cap of 4,
  0.21 - 0.27% with 2 over runs). Unweighted, the meadow's 16 x 16 blocks came out up to 7% darker and 5% brighter; the
  cap darkens it 0.1%. At rest the staleness test takes the rays over the footprint too, each counted by its share of
  the history's light (`HybridLightShare`), of which the history is the expectation: one surface's plain rays against a
  footprint's mean called still histories stale and clamped them towards the frame's blade or ground (the meadow 0.9%
  darker). A stale history at rest is clamped within the spread of its own rays as well (`HybridClampDeviation`: the
  nine rays of a frame can all land on the ground between the blades and agree), and starts again only where the clamp
  moved it or the rays departed twice as far as the test asks (`HybridRestarts`). A history from before the camera
  stopped that holds another surface than the frame's sample counts as many frames as the camera has stood still: kept
  whole, a move's last rays stayed in a footprint's mean for tens of frames, and 30 frames after a flight the image
  departed from a still camera's twice as far as with the strict test. A frame whose clustered or terrain cut changed
  (`GpuScene::geometryVersion`) does not rest: the first frames of a still camera see coarse canopies, which let up to 7
  times the light through to terrain_forest's meadow, and its footprints kept that for over 100 frames (the shade under
  its trees 1.8 times its rays' light after the warm-up). The history's visibility and second moment are half floats
  rounded at random (`HybridRoundToHalf`): rounded to the nearest, a 32-frame history's steps towards a ray of 1 were
  lost within 2^-12 x 32 of 1, and a lit pixel whose rays now and then missed the sun (a blade's march) settled below
  them, terrain_forest's meadow 0.7% darker than its rays after 256 frames.
  `hybridShadowRate=2` traces one pixel of each 2 x 2 a frame, in turn: a quarter of the rays, the pixels between taking
  their neighbours' until their own ray comes.
- **Over the surface**: a disc of 12 and then 8 taps (Vogel, turned per pixel) whose radius is the penumbra's width,
  the blockers' distance times the sun's angular radius over the cosine of its angle to the surface, in pixels at the
  pixel's depth, times `hybridShadowFilter` (1; 0: none), narrowing to a third as the history fills; taps count by the
  plane and normal of the pixel's surface and by how far their visibility is from the pixel's, in the deviations of the
  pixel's estimate (its rays' spread over the rays in its history: noise is averaged, a feature is not). A contact
  shadow stays sharp, a far blocker's penumbra smooth, and a settled pixel fully lit or in shadow is not filtered:
  without the range weight a thin shadow's pixels took the light of their settled neighbours, which kept theirs, and
  the shadow faded. The blockers' distance is the first hit a ray finds, not the nearest: over twice the nearest's for
  7 - 13% of the blocked pixels (sponza, prop_world, terrain_forest), 82 - 100% of them in the umbra, which is not
  filtered; the nearest (a closest-hit query) lowered the penumbra's error against 16 rays x 128 frames by 1.4% at
  most, still or moving, and cost terrain_forest's rays 22% more.
- **Over the paths' frame** (`hybridDirect` alone): the kernel runs with `kFlagHybridDirect`: no next event estimation
  of the sun at the first vertex, and its BSDF sample that leaves towards the sun does not count the disc (the
  analytic term has all of it); light that went beneath a subsurface surface keeps the kernel's estimate where it
  leaves (§8.20). `Hybrid.DirectLight` adds its light to the trace's samples, before ReSTIR DI adds the
  triangles' light, the volumes' march attenuates it like the rest (`slots::kColorBeforeTransparency` holds it) and
  the resolve.
- **A frame of its own** (views 23 - 25; with `hybridIndirect` the lit view and views 26 - 28 too, §8.35's mode B): the
  kernel does not run (but for water pixels in mode B, §8.35). The surface pass writes what its first vertex does (the
  denoisers' guides, the emission guide, `PrimaryHit` for ReSTIR, the emission and the sky the camera sees through the
  air and the cloud layer in front; without ReSTIR DI a light sample with its shadow ray, weight 1). The frame's order:
  the surface pass, ReSTIR DI (the triangles' light into the samples), then `Hybrid.DirectLight`, which adds
  the sun's and writes the first surface's direct light whole as a texture, `Hybrid.SurfaceLight` (RGBA16F at the
  render size: rgb the mean of the pixel's samples, emission, the sky where the camera ray left, the triangles' light
  and the sun's, through the air and the cloud layer in front, times the exposure, a the exposure, so that rgb / a is
  the light in nits as the frame's samples are read; in nits the sun's disc and its glints overflowed half floats), then
  the indirect light's passes, which read it (the reflections take their hits' light from it: direct light plus their
  diffuse GI), and last `Hybrid.Compose`, which adds `HybridIndirect`'s parts (render-size textures per lobe,
  exposed as the direct light's texture is: the light the first surface reflects of the sky and of other surfaces, as
  `kDebugExternalGi` counts it) to the frame and, per lobe, to the signals (`kDiffuseSignal` / `kSpecularSignal`, §8.14;
  a pixel without a part, the sky or water, keeps its signal's ray length). Under real-time volumes (no ReSTIR there)
  the same before the march. Without the walk a subsurface material is lit as a Lambertian base of its subsurface colour
  there.
- **The air** (`airShadows`, §8.9): a frame of its own counts the air's light in front of its surfaces where the air is
  lit, as the kernel's camera rays do, but traces the air's two rays at one pixel of each cell of `hybridAirCell` x
  `hybridAirCell` pixels a frame (`HybridAirPixel`: the cells' pixels in turn, 4 x 4 over 16 frames), from a point
  along its camera ray, with the numbers of a low-discrepancy sequence over the cell's frames (R5: the point, the
  disc, the sky's direction; shifted per cell). The surface pass leaves the air out (`kHybridAirLater`; its share,
  what the cloud layer in front lets through, in `sunLight`'s w: 0 for the sky, -1 for the water kernel's pixels,
  whose paths take their own); `Hybrid.AirTemporal` keeps the cells' visibilities over frames along the
  surfaces' motion (a cell stands for its centre's surface, or where the centre takes no air's light for the first of
  its pixels that does; a tap of last frame's counts where its cell's surface lay at the point's depth then, within
  10%, and where none did the nearest of the 3 x 3 cells around that held it does; a ray where its pixel saw the cell's
  surface); `Hybrid.DirectLight` adds the tables' sun and sky parts times the
  visibilities read bilinearly over the cells of the pixel's depth, into the samples and the direct light, and writes
  what it added to `Frame.AirLight` for the reflections (§8.35) and probegi. The cells' visibility is smooth
  over the ray and changes slowly: shafts of sunlight through a canopy keep a cell's size. Cost (as below, a still
  camera): terrain_forest's rays 0.15 ms, their history 0.01 and `Hybrid.DirectLight` 0.01 more (with cells
  of 2: 0.32 and 0.04; the frame 13.2 ms against 13.0 without), sponza's 0.04, 0.01 and 0.005 (5.19 against 5.13).
  The kernel's camera rays trace the air's two rays per sample: in its real-time frame 0.14 ms more on sponza, 1.35 on
  terrain_forest (rays from the air through the canopies). Flicker (as below): sponza 0.21% of the pixels against 0.17%
  before, terrain_forest 37.8% against 37.2%, of which the near field's correction (§8.9; `airShadows=0`: 0.20% and
  37.6%) takes most: the tables' false veil over the far shade hid the noise that shows there now. After a stop (a
  camera moving 200 frames and turning, then still, against a still camera there, the exposure on a fixed step and
  its remaining difference taken out; the mean difference 1 and 8 frames after the stop, of 255): sponza 4.4 / 3.9
  against 4.5 / 4.0 before, terrain_forest 9.3 / 6.6 against 9.2 / 6.5.
- **Grass** (§8.31): what a pixel shows of it, a blade, a plant's leaf or the ground under the sward, is read from its
  record (`RasterHit`, `GrassSurface.hlsli`), its motion too, and lit as the kernel lights it: a leaf with the sun
  behind it by its diffuse transmission (`LeafTransmittance`, rays from its far side), what is thinner than a pixel and
  the ground beyond the last blade as the mean of their leaves (`GrassSun`). The grass is in neither the TLAS nor any
  shadow map, so the rays miss it. How much of the sun the leaves above a point take is in its record; near the camera
  (100 times the blades' mean height, within 12 - 40 m) the ray pass finds the blades that do: it marches from each
  ray's origin towards the sun's centre in 12 steps over twice the blades' mean height (longer under a low sun, up to
  five times that), each step's point projected into the frame, and a blade's or a leaf's texel in front of it by less
  than its thickness (twice a blade's width, 1% of its depth, 1.5 steps' depth) stops it; the pixel's own does not, and
  neither does anything else (the rays see that). Its distance is the blocker's, so the filter keeps the shadow sharp.
  The camera sees only some of the blades, so half of what the leaves above take stays in the record there.
- **History**: its own (view depth, normal, visibility, its moments, the blockers' distance, the frames in it, the
  mean sun light of its rays, twice: this frame's and last frame's), started again on `GpuScene::version` and on
  settings that change the image, never on `geometryVersion` (streaming, the dynamics: the taps' tests decide per
  pixel, a changed cut with the strict test); a moved render origin (§8.29) moves last frame's camera with it, so the
  history follows. A frame without the hybrid lets it go.
- **For comparison**: `rasterShadows=0` gives the hybrid's rays; `hybridDirect=0` the kernel's virtual shadow maps, whose
  edges it traces (§8.32), `hybridDirect=0 rasterShadows=0` the kernel's rays. The costs and the accuracy below are the
  hybrid's rays' (`rasterShadows=0`) unless they say otherwise.
- **The maps against the rays** (a 5070, 1920 x 1080 at 0.67, NRD; medians of one run each, moving by 0.05 m and 0.1
  degrees a frame): the sun's passes, `VirtualShadow.*` and the hybrid's rays and filters, take in `landscape` 0.51 ms
  at rest (rays 0.90) and 0.84 moving (1.02), in `terrain_forest` 0.46 (0.62) and 1.11 (1.20), moving in `coast` 0.56
  (0.53), in `sponza` 0.40 (0.24) and in `prop_world` 0.54 (0.25): the maps are the cheaper the more leaves a ray
  would test, and the dearer where it tests none. They hold 193 MiB in `landscape` (124 for the grass alone). The
  pictures' mean light is the rays' within 0.1% in `sponza`, `prop_world` (also under a sun 10 degrees high), `glass`
  and `sunset`, 1.3% darker in `terrain_forest` and 0.7% brighter in `landscape`, where 11.5% of the pixels differ by
  more than 16 of 255: a canopy's leaves shade each other less finely (trees in the middle distance 9% brighter).
  Neither flickers more than the other there, still or in the wind, and `check_fast_camera.py` finds the same of both.
- **Queues**: the passes run on the graphics queue. On the compute queue ahead of the trace (§5.4), the trace waited
  for all of them (a submission waits for the other queue at its start, and the visibility buffer's handover from the
  raster's state counts as the change of the compute submission that takes it, which the trace's read of the buffer
  then waits for) and for two handovers between the queues, 0.2 - 0.4 ms each on a 5070 and several ms under CPU load:
  frames took 0.5 - 0.8 ms longer than their passes. Beside the trace (the surface pass on the graphics queue, the
  filter's second pass after the trace, so that the trace waited for nothing) the two traces slowed each other: three
  alternating runs each, sponza's moving camera took 12.76 ms a frame against 12.75 on one queue, forest's 24.52
  against 24.33. GPU-based validation (`--gpu-validation`) finds no error in the passes on either queue (sponza's and
  terrain_forest's frames, the latter under dlss; the debug layer's synchronized queue validation, which hung the
  first frame's submission on one queue, is off under it, §5.4).
- **Cost** (RTX 5070, 1920 x 1080 at render scale 0.667 under dlss, spp 1; the mean of 120 frames after 100 with
  `--profile`; a still camera / one moving at 3 m/s and turning): the hybrid's passes take, moving, 0.53 ms on sponza
  (surfaces 0.29, rays 0.07, temporal 0.09, filter 0.04, light 0.04), 0.50 on prop_world, 0.52 on terrain_vista flown at
  180 m/s, 0.94 on forest and 1.47 on terrain_forest (rays 0.61 with the grass's march), and 1.37 there with a still
  camera (rays 0.50; the visibility's history 0.27 against 0.22 moving: at rest it weighs its footprint's rays by their
  light). In a frame of its own (§8.35's mode B) the surface pass also writes what the kernel's first vertex does (0.12
  ms more) and `Hybrid.Compose` adds the indirect light's parts (0.04): terrain_forest 1.49 / 1.64 ms, its
  whole frame 12.7 / 14.0 ms against 28.3 / 28.9 with the kernel's paths; sponza 0.66 ms moving, its frame 5.4 against
  12.9. The trace gets 0.3 - 1.9 ms cheaper (no sun ray at its first vertex) and the virtual shadow maps' passes (0.1 -
  1.1 ms) and memory (150 - 450 MiB) go: whole frames against `raster=1` alone, sponza 12.20 / 12.75 ms against 11.95 /
  12.64, prop_world 8.11 / 8.80 against 8.10 / 9.10, forest 23.07 / 25.46 against 23.66 / 25.62, terrain_forest 33.52 /
  35.98 against 34.03 / 37.21, terrain_vista 9.75 against 10.09, zorah settled 28.11 / 26.99 against 27.60 / 27.28 (its
  passes 1.12 / 1.00 ms, the visibility buffer 8.3; a still camera's maps are cached and cost nothing there); no frame
  over twice the mean, the CPU's frame 0.7 - 2.2 ms (zorah's 3.2 - 4.9, its streaming). At 2576 x 1683 and render scale
  0.5, moving: terrain_forest 41.39 against 42.88, prop_world 10.58 against 10.75, zorah 30.33 against 30.45, and 130 -
  460 MiB less video memory.
- **Accuracy** (960 x 540, the mean of 256 real-time frames against 2048 accumulated ones, `--features raytracing`):
  the sun at the first surface (view 8 over the paths' frame) on sponza -0.18% (the kernel's traced shadows -0.15%,
  the virtual shadow maps +0.56%: light through their edges), its 16 x 16 blocks within 3.6% at the 95th percentile
  (traced 3.7%, the maps 7.1%); prop_world -0.08%, sunset 0.00%, terrain_vista -0.01%, cumulus -2.95% (as the traced
  shadows: the clouds' map). The direct light alone in a frame of its own (view 25 against the accumulated view 0
  minus view 15): sponza -0.21%, cornell_box -0.05%, many_lights -0.12%, sunset 0.00%. The lit frame: sponza -0.82%
  against -0.30% with the virtual shadow maps, whose leaks make up part of the real-time indirect light's -1.48% (view
  15, the same in both); sunset +0.02% against +0.07%. Under trees it is darker than the kernel's (32 real-time frames
  each, the frame of `raster=1` with `hybridDirect=0` and `1`; `hybridGrassShadows=0`, since the kernel's sun casts no
  grass shadows, which take 5.4% more): terrain_forest -2.5%, all of it on the foliage (its canopies -6%), the same
  with 16 rays, no filter or a history of one frame; forest -2.3%, forest_mesh (its trees as plain meshes) -0.9%. The
  kernel's rays from the same rasterized surfaces (`hybridDirect=0 rasterShadows=0`) are as dark to 0.01% (forest's
  middle third -5.7% both), and so are the paths' own camera rays (`raster=0`) under terrain_forest's canopies: the
  virtual shadow maps let light through the foliage, more on clustered trees, whose shadow cut is coarser
  (`shadowLodPixels`, its error added to the maps' bias): with that cut at a pixel (`--lod-error 1,1`) forest's maps
  leak 1.5% instead of 2.3%, the hybrid and the rays unchanged. Not self-intersection (rays started 2 cm out brighten
  forest and forest_mesh alike, +0.5%), nor opacity micromaps (no change without them). Against the kernel's rays the
  hybrid differs only by the grass's shadows. In the white furnace the hybrid stands aside. More rays (`hybridSunRays`):
  on sponza the visibility's deviation from frame to frame in penumbrae falls from 0.019 (1 ray) to 0.015 (2) and 0.012
  (4), its bias within 0.0004 for each. Under terrain_forest's wind 4 rays raised it from 0.022 to 0.099 while the
  test's tolerance shrank with the rays: the grass's contact march decides all of a pixel's rays at once (a binary
  visibility, jittered every frame), so the test called the march's flips stale and kept 2 frames of them. With the
  visibility's own spread in its deviation and a floor of half a pixel's, 4 rays there deviate 0.018 from frame to frame
  (1 ray 0.022), and a moving camera over sponza's shadows keeps its error against 16 raw rays of each frame within 6%
  of before (0.040 against 0.038; 1 ray 0.041). Their cost, moving: sponza's passes 0.49 / 0.55 / 0.66 ms for 1 / 2 / 4
  rays, terrain_forest's 1.47 / 3.19 ms for 1 / 4 (the rays 0.61 / 2.34); `hybridShadowRate=2` there 1.06 ms (rays
  0.21). A still camera's history keeps its rays' light (the mean of the last 32 of 256 frames, against the same frames
  with a history of one ray and no filter): terrain_forest -0.04% (its lowest third, the meadow, -0.18%; 16 x 16 blocks
  within -2.1% / +1.7% at the 1st / 99th percentiles, and within -1.3% / +1.1% with a history tested sample by sample at
  rest too), the filter another -0.05% (the meadow -0.13%); sponza +0.03% (blocks within -0.4% / +0.6%). The kernel's
  sun against the same rays: terrain_forest +8.3% (the meadow +20%: the grass's shadows, which it does not cast; the
  rest the maps' light through the canopies), sponza +0.42%.
- **Flicker and trails** (`aircli flicker` over a still camera's 96 frames after 1304, through
  `raytracing,dlss,exposure,tonemap` at 1920 x 1080, render scale 0.667, spp 1; against the kernel's sun over the same
  raster, the virtual shadow maps): terrain_forest 40.5% of the pixels flicker against 41.5% (the change's mean 0.43 of
  255 against 0.45), sponza 0.40% against 0.40%, prop_world 0.26% against 0.13% (0.21 - 0.27% over runs; 0.079 / 0.056):
  the rays resolve the shadowed joints between the paving stones and between the roofs' tiles, a pixel wide and less,
  which the maps do not, and they shimmer under dlss. In a frame of its own with §8.35's indirect light (mode B):
  terrain_forest 37.2% (the kernel's frame with that indirect light, §8.35's mode A, 38.9%), sponza 0.17%, prop_world
  0.16%. Tested sample by sample (as while moving), the visibility's history gave terrain_forest 50.6%: the frame's
  jitter moved a pixel's sample across thin leaves', twigs' and blades' edges, the test failed, and the pixel started
  again from one binary ray, its grass march's flips included (a step meets a blade's texel in one frame and misses it
  in the next); the footprint's mean at rest (Over frames) holds them. A moving camera's frame 30 frames after it
  stopped, against a still camera's there (mean difference, worst 16 x 16 block, of 255): terrain_forest 3.6 / 9.2 (the
  maps 3.0 / 8.1, mode B 4.7 / 10.8), sponza 8.3 / 17.9 (8.2 / 16.3, mode B 10.6 / 20.8).
- **Falls back** to the path tracer, and the status's `hybrid.direct` says why: accumulating; no rasterized first
  surface (`raster=0`, no D3D12 raster); volumes tracked by the paths (`volumeMarch=0`); a debug view of the paths';
  no sun to light anything (the furnace, `nee=0`, no sun: the triangles' light is the same either way). `ownFrame`
  says whether the kernel ran, `lightSample` whether the surface pass drew the triangles' light sample (a frame of its
  own without ReSTIR DI, where §8.35's `Indirect.Light` does not), `historyResets` how often the visibility
  started again.
- **Debug views**: 23 the visibility the frame takes (denoised), 24 what this frame found before denoising: its rays'
  (black where a pixel traced none: rate 2, or no sun on its side) or, with `rasterShadows`, the maps' shares; both
  are display views (unjittered; a .pfm holds them decoded from sRGB: encode it again), and with `rasterShadows=0` the
  mean of view 24 over frames is view 23's reference. 25 the first surface's
  direct light alone, in a frame of the hybrid's own (emission, the sky seen, the sun, the triangles), read back from
  `Hybrid.SurfaceLight` as the indirect light's passes read it (rgb / a): its reference
  is an accumulated view 0 minus an accumulated view 15 (the light reflected of the sky and other surfaces).
  `debugView=8` with `hybridDirect` alone shows the sun over the paths' frame against an accumulated view 8.

### 8.35 Ray-traced GI and reflections

`raytracing.hybridIndirect` (1: in real time, `accumulate=0`; 2: also when accumulating, to measure it): the first
surface's indirect light from compute passes instead of the kernel's paths. The kernel computes the first surface's
emission and direct light alone, as under an external GI (§8.21, `kFlagExternalGi`: the BSDF's ray from the first
surface ends at its hit, where it only adds the emitters' and the sun's light under MIS; where nothing emits it is
not traced at all from surfaces whose lobes are broader than the sun's disc, below), and stores every pixel's
first surface (`PrimaryHit`, `kFlagPrimaryHits`); the passes (`TracedIndirect.h`) add the diffuse GI and the specular
light and their lobes to the denoisers' signals. Real-time ReSTIR GI stands aside under it. Paths spend the frame where it shows least: every pixel's bounces after the first, whose noise the reuse then
fights. Here one ray per pixel carries the GI, its hit is shaded once (its own direct light, and a world-space
radiance cache for the light beyond it), and the reflections of smooth surfaces come from the frame itself where the
screen shows what they reflect. Under DLSS Ray Reconstruction no reservoir reuse (ReSTIR GI, §8.8): on terrain_forest
the kernel's temporal and spatial passes alone took 3.5 + 5.8 ms, three times the GI's budget, and through Ray
Reconstruction its correlated samples flickered where one independent sample per pixel did not (measured below).
Without it (NRD, TAA alone, no denoiser) the GI's samples are resampled across frames and pixels by a pass of its own
wherever every pixel traces, as with a still camera (Sample reuse below). The preset `raytracing.hybrid` (§8.34) turns 1
on with the hybrid's direct light: mode B below, the editor's default (its ReSTIR GI switch greyed out while it is on).

- **The sun alone** (`raytracing.sunAlone`, on): under an external GI the first surface's BSDF ray
  looks only for the emitters and the sun's disc. In a scene where nothing emits (`GpuScene::emissiveMaterials`) it can
  find only the disc; from a surface whose lobes are broader than the disc (GGX at roughness 0.1 or more, no coat) and
  whose BSDF's pdf towards the disc's centre is under a twentieth of the disc's (1 / 6.8e-5 per steradian), the power
  heuristic would leave what it finds there at most a 400th of the disc's light. There the sun's next event estimation
  takes the whole disc (MIS weight 1: the same estimate) and the path ends at the first vertex. The decision is the
  vertex's (its material, normal and view), never a sample's, so that every direction's weights still sum to 1; a
  bound by the roughness alone was not enough: at grazing angles a glossy lobe's pdf grows by 1 / cos (GGX at roughness
  0.1 seen at 84 degrees reaches half the disc's), and such a vertex keeps its ray. The ray, an incoherent closest hit
  and its surface, cost `woods` 2.17 ms of its 6.8 ms trace (its frame 14.76 -> 12.65 ms, a still camera, calm air;
  the sun's shadow ray costs 0.44 ms). Accumulated with `hybridIndirect=2` the image keeps its mean (ratio 1.00000), its
  16 x 16 blocks differing by noise (median 0.06% at 1024 samples, 0.03% at 4096). In real time through DLSS it keeps
  the mean of 32 frames (ratio 1.0007 without the sun's disc, whose pixels vary by 1.7% from frame to frame there; blocks'
  median 0.05%) and the flicker of the displayed frames (`aircli flicker` after 1400 frames: 5.62% of the pixels against
  5.64%). The report's `raytracing` status says whether the last frame took it (`sunAlone`);
  `HybridIndirect_SunAloneWithoutEmitters` checks when.
- **Mode A and mode B**: with the hybrid's direct light on (`hybridDirect`, §8.34) the lit view and the views 26 - 28
  are a frame of the hybrid's own (mode B): no kernel traces the first surface. The hybrid's surface pass writes the
  guides, the emission and the sky and `PrimaryHit`, ReSTIR DI adds the emissive triangles' light (without it,
  `restirDi=0`, `Indirect.Light`, below), and `Hybrid.DirectLight` the sun's, writing the first
  surface's direct light whole as `Hybrid.SurfaceLight` (rgb / a its mean in nits); then these passes, and last
  `Hybrid.Compose`, which adds their parts to the frame and the signals. The split is the same in both modes:
  what comes straight from the emitters and the sun's disc at the first surface is the direct light's, everything else
  these passes' (but the emitters a reflection ray reaches without ReSTIR DI, below). Water pixels stay the water
  kernel's (§8.37): it runs for them alone (`kFlagWaterPixels`, without the plain kernel; its reflection paths in
  `PathTracer.WaterBranch`) after the hybrid's surface pass and before ReSTIR DI, writing their light, guides and an
  invalid `PrimaryHit`, so that ReSTIR DI and these passes leave them be and a reflection's screen hit on one takes its
  whole light. Everywhere else mode A: the kernel traces the first surface (the hybrid's sun over it where the hybrid
  runs) and these passes add to its samples, where the hybrid falls back (accumulating, no rasterized first surface,
  volumes the paths track), in the paths' and the hybrid's debug views, and with the water kernel for every pixel
  (`water=2`). The report's `hybrid.ownFrame` tells them apart. The preset (`raytracing.hybrid`) turns both parts on:
  mode B wherever neither falls back.
- **Passes** (mode A: after the trace and ReSTIR DI; mode B: after `Hybrid.DirectLight`; before
  `Frame.Resolve`):
  - `Indirect.Light` (mode B's lit view without ReSTIR DI, before `Hybrid.DirectLight`, in place of
    the hybrid's own light sample): one emissive triangle a pixel with a shadow ray, as the kernel's first vertex draws
    it, into the frame's samples (its diffuse part into the diffuse signal where the emitters' diffuse light goes to the
    denoisers). A light sample alone would leave mirrors without the emitters' reflections and glossy lobes with their
    fireflies, which ReSTIR DI's BSDF candidates and in mode A the kernel's BSDF sample carry: its specular part is
    weighed against the pixel's reflection ray by the power heuristic (0 for a mirror, 1 where no reflection ray goes,
    `indirectMaxRoughness` and rougher), and `Indirect.Reflect` adds the emitters its ray reaches with the
    other weight, into the frame's samples and not the signals, unclamped, as the kernel's direct light. Those
    reflections are traced, never marched: the screen cannot tell the emitter a ray meets (the march's thickness let
    rays that pass a small bright emitter take its light: veach_mis' smooth plates drew streaks below each light, 1.35
    of the reference's mean; its steps passed over many_lights' small lights, whose reflections lacked their share:
    0.965; traced, its reflections took 0.45 ms there, marched 0.65). Its diffuse part counts whole: the GI's rays leave
    the emitters out. So a small emitter next to a surface (many_lights' lights on its floor) is the light sample's
    alone there, which seldom draws it (the light tree clamps a node's distance to its size): the frames' mean converges
    slowly, from below.
  - `Indirect.Gi`: a ray from the first surface of every pixel (`indirectRate` 1; 2: one of each two side
    by side, which one by frame and a hash of the pair; 4: one of each 2 x 2 in turn; 0, the default: 1 while the
    camera stands still and 2 while it moves, Automatic rate below). A surface smoother than
    `indirectMaxRoughness` (0.4) draws it from its diffuse lobe (cosine weighted; its specular lobes are the
    reflections'), a rougher one from its whole BSDF (the kernel's `SampleSurfaceBsdf`), the light then split by lobe
    as `TracePath` splits it. From a thin leaf t / (1 + t) of the rays leave behind it, for the light it lets through
    (t: §8.31's translucency; not where `IndirectReuse` shares the rays' samples among pixels). Each lobe's light is
    divided by its albedo (as views 16 / 17 divide it) and exposed; a holds the ray's length.
  - `Indirect.Continue` (`indirectDefer`, on; only with `indirectOneBounce=0`, One bounce below): the GI
    hits' continuations (the rays that train their cells and bring the light beyond a cell that does not know it yet),
    queued by the GI (an atomic per wave) and traced together by an indirect dispatch. Inline, the few lanes of a wave
    that continued (11% of terrain_forest's hits with a still camera, 33% moving) held up nearly every wave: deferred,
    terrain_forest's GI and its continuations take 5.0 ms instead of 5.8 with a still camera, 5.8 instead of 6.9 moving,
    with the same mean. Each adds its light to its texel's outputs as the hit would have (the emitters it reaches
    weighed against the hit's next event estimation), with a firefly clamp of its own. A queued continuation takes 64
    bytes (`IndirectContinuation`, `kContinueStride`): the hit's position and shading normal exact, its direction and
    geometric normal octahedral, the lobes' factors in half floats. Exact, because the hit's next event estimation chose
    its emitter there: the light tree's probability of the emitter a continuation reaches, which weighs it against that
    choice, is evaluated at the same point (from the ray's offset origin it was another point's). The queue is the
    frame's (transient, aliased by the graph) and holds half the traced texels (`IndirectFrame::continueCapacity`: 28
    MiB at 1280 x 720, where an entry of 80 bytes for every texel took 70 MiB); a continuation beyond it is traced by
    its GI lane at once (a start, a camera that jumped: where every hit continues), so none is lost.
  - `Indirect.Upsample` (rates 2 and 4): every pixel takes the mean of the traced texels of the 3 x 3
    blocks around it, each weighed by how well its surface fits the pixel's (how far it lies from the pixel's plane,
    how its normal leans), each lobe from the texels that estimated it (the diffuse one where their diffuse albedo is,
    the specular one where their ray drew from the whole BSDF: the others' zeros darkened the pixels around them); a
    pixel no texel fits takes the nearest's, a pixel without the lobe gets none (as at rate 1). Demodulated, so the
    pixel's own albedo puts the textures back. No single texel drawn per pixel (the mean in expectation, with noise
    from pixel to pixel): through DLSS it flickered far more than the mean, and so did a short history blended into
    the mean (96% of sponza's pixels against 3.3%: DLSS took the two frames' blotches for detail). Interleaved
    (`indirectInterleave`, on) a pixel takes its own ray alone, this frame's or the previous frame's nearest to it on
    screen (within a pixel, through the motion vectors, its surface fitting and having the pixel's lobes), and the
    mean only where it has neither: noise from pixel to pixel, as a ray per pixel at rate 1 gives (measured below).
    The GI's light and its traced pixels' surfaces are kept a frame for it (a pair of textures each at the traced size,
    the surfaces relative to the render origin, which it follows). A history at rest was tried and dropped: while the
    camera stood still and the pixel's point did not move, a pixel showed the mean of its own rays over its footprint,
    each weighed by its sample's albedo, up to 16 of them. It took terrain_forest's flicker at rate 2 from 51.8% to
    35.5% (rate 1: 37.3%), but the noise its rays left changed slowly and DLSS kept it as detail (the slow changes,
    `swing`, 1.76 against rate 1's 1.53), a stop left more behind (Measured, below), and with 32 rays a still camera's
    frames 120 and 1000 on sponza differed by over 16 in 5.3% of their pixels (16 rays: 1.8%, rate 1: 0.3%).
  - `Indirect.Keep` (the automatic rate's first frame of a moving camera, traced at rate 1): the upsample's
    shader keeps the rays rate 2 would have traced this frame, with their pixels' surfaces, at rate 2's traced size as
    the next frame's history.
  - `Indirect.Reuse` (`indirectReuse`, without DLSS Ray Reconstruction, in frames at rate 1; in place of the
    upsample and the interleaved history): every pixel's GI resampled from the GI's samples, the previous frame's
    reservoirs and a partner's in its block (Sample reuse below).
  - `Indirect.Reflect`: every pixel smoother than `indirectMaxRoughness` draws a direction from its GGX
    lobe (visible normals; the mirror direction below 0.05). Below `indirectScreenRoughness` (0.4) it is marched over
    the frame's depth first (`ScreenMarch.hlsli`, the march ssr uses, §8.24: `indirectScreenSteps` 24 steps up to half
    the image's width): a hit on a surface's front takes the light the frame shows there (the surfaces' direct light,
    `TracedIndirect::Frame::surfaceLight`: in mode A the frame's samples after the kernel and ReSTIR DI, in mode B
    `Hybrid.SurfaceLight`, either's mean less the emission guide and the air in front, which `Frame.AirLight`
    holds where the air is lit, §8.9; plus this frame's diffuse GI there); near the image's border it fades into a
    traced ray. Rays the
    screen has no answer for (off screen, behind something, a back face) are traced and shaded like the GI's hits.
    Rougher pixels take their specular light from the GI ray, which drew from the whole BSDF
    (`indirectRoughFromCache`: from the cache at the pixel instead). In mode B without ReSTIR DI it also adds the
    emitters its ray reaches, weighed against the light sample (`Indirect.Light`).
  - `Indirect.CacheUpdate`: folds the frame's samples into the cells they trained, and only those: the hits
    append the cells to a list whose length sets an indirect dispatch.
  - `Indirect.Composite`: both lobes times their albedos and what the air and the real-time clouds' layer in
    front let through (as the kernel's camera rays, `AddCloudLayer`) into the frame's samples, their exposed light into
    `kDiffuseSignal` / `kSpecularSignal` (a: the rays' lengths), so DLSS Ray Reconstruction and NRD denoise them as the
    kernel's. In mode B's lit view it writes them as the hybrid's parts instead (`HybridIndirect`:
    `Indirect.DiffusePart` / `SpecularPart`, RGBA16F, the exposed light and the ray's length; zero on the sky
    and water), which `Hybrid.Compose` adds to both.
  - `Indirect.CacheClear`: when the cache starts afresh (a new scene, `GpuScene::version`; a new size).
- **Queues**: every pass runs on the graphics queue. The GI needs the kernel's first surfaces and the reflections need
  the GI, so on the compute queue (`indirectAsync=1`, the GI, the upsample and the cache's update) nothing ran beside
  them, and the hand-overs between the queues left the GPU idle: frames 0.4 ms longer on sponza, 0.5 on forest, 0.7 on
  zorah and 3.8 on terrain_forest, the GPU's busy time equal (interleaved runs, the image the same). Reading the first
  surface from the visibility buffer instead would let the GI run beside the kernel's trace.
- **Hit shading** (`HitShading.hlsli`; GI, reflections, and the water's refraction, §8.37): the light that leaves a hit
  towards the ray, from the kernel's own functions as `TracePath` composes them after the first vertex: the surface
  (`LoadSurface`, regularized by the first surface's lobe; clusters through the shared decoder), one emissive triangle
  (from the light tree within `lightTreeBounces`, else from the table by power, as the kernel's second vertex) and a
  direction in the sun's disc through the clouds' shadow, each with a shadow ray that tests cutouts as the kernel's does
  (opacity micromaps where the scene has them, §8.31), the sun through a thin leaf from behind (§8.31's translucency),
  and the sky and the clouds where a ray leaves the scene (`EscapeRadiance`, the sun's disc left to the kernel's direct
  light). The hit's emission is left out: the first surface's direct light already holds it (but for the reflections'
  share of it without ReSTIR DI in mode B, `Indirect.Light` above). `indirectTwoState` (off) has the GI's
  rays and continuations (1: and the hits' shadow rays; 2: not those) take the opacity micromaps' two states
  (`D3D12_RAY_FLAG_FORCE_OMM_2_STATE`): no alpha test where a micromap exists, its unknown micro-triangles as the bake
  rounded them. On terrain_forest that takes 0.7 - 0.8 ms off its GI with 1 and 0.5 ms with 2, and darkens it, a bias:
  0.7% (8 x 8 blocks 1.2% off on average, 2.7% at p90, against the passes without it; accumulated at 1280 x 720) with
  1, 0.5% (0.8%, 2.0%) with 2. Next event estimation is
  weighed against the hit's continuation (below) by the power heuristic, the continuation's density times the
  probability that the hit traces one, and the emitters and the sun the continuation reaches by the same weights: with
  light sampling alone a point next to a small bright emitter drew rare samples of unbounded value, which the passes'
  half floats and the cache's fixed point clipped (many_lights' LEDs on its floor: its GI lost 19%). Now its GI is 0.973
  of the reference's after 256 frames and 0.981 after 2048, the specular light 0.955 and 0.962, the lit frame 0.992:
  what is left lies in its brightest blocks, where 7% of the GI's light comes in a thousand isolated pixels (a heavy
  tail; with every hit continuing, `indirectCache=2`, 0.99).
- **World radiance cache** (`WorldCache.hlsli`): the light arriving at the scene's surfaces in the cells of a hash table
  (path space filtering, Binder, Fricke and Keller 2019; Gautron 2020) whose cells grow with their distance from the
  camera (Boissé et al. 2023), `indirectCellPixels` 16 pixels across wherever they lie: the cost follows what the camera
  sees, not the world's size. A key is the level, the normal's main direction of six and the cell's integer position,
  anchored in the world (the render origin's whole steps added in integers, §8.29), so origin moves keep it; streaming
  (`geometryVersion`) keeps it too, `GpuScene::version` empties it. Its bucket and its fingerprint come from two
  independent hashes (`WorldCacheKey.hlsli`): a fingerprint made from the bucket's own hash told a bucket's cells apart
  by that hash's other bits alone, 16 of them at 2^16 buckets, and a lookup took another cell's light about once in 8000
  (`HybridIndirect_CacheKeysTellCellsApart`). A hit's direct light samples its cell's direct light, a continuation in a
  cosine direction the light beyond it (`beyond`): the sky, or the cache's own light where the continuation lands, its
  albedos times that cell's `total`, so every bounce after the first goes through the cache's feedback. The direct light
  is two means: the hits' next event estimation, and the emitters their continuations reach (weighed against it as
  above) over the frame's continuations. As a part of the continuing hit's own sample (times one over the share that
  continues) the latter counted as often as a frame folds, which only frames with a continuation do: many_lights' GI was
  5% too bright. Each cell keeps two running means (`CacheCell`): `beyond`, slow (up to `indirectCacheSamples` 512
  samples, at least `indirectCacheBlend` 3% from every frame), which a hit shows (its albedos times `beyond`, plus its
  own direct light), and `total` (direct + beyond), fast (64 samples, at least 25% a frame), which the bounces read.
  With the slow mean alone every bounce waited for its blend: the white furnace in the closed box (each bounce keeps all
  of the light but what leaves through the opening) still lacked 10% after 256 frames and 1.3% after 1024. Where a hit's
  cell does not know its light yet, and for `indirectTraining` (a quarter) of the training hits, it traces the
  continuation, whose light shades it where the cell is new (`indirectCache=2`: every hit continues, and the cache is
  read a bounce later; 0: no light beyond the hits, to measure the cache's part). A lookup at a continuation's hit whose
  cell does not know its light (not in the cache, new this frame, forgotten) takes the cell at the other of the two
  levels the jitter picks between there (`CacheLookup`). With `indirectFallback` (on) a GI hit that does not train, in a
  cell that does not know its light yet, does the same (the other level, else the next coarser one: twice the
  distance) and traces its continuation only where neither knows it (`CacheLookupCoarser`): where the camera moves,
  new cells everywhere, terrain_forest's GI took 0.3 ms less (5.8 to 5.5 ms with `indirectDefer`), its mean the same
  (accumulated, 0.9999 of the plain passes'). As many hits train a frame at every rate (all at rate 4, a
  quarter at rate 1: where every pixel traces, the training's atomics cost more than the rays). Whether a hit trains and
  continues is its wave's choice (`WaveReadLaneFirst`; each hit's probabilities stay the same): a lane deciding alone
  held its wave as long, and at rate 1, where one hit in 16 continues, 87% of the waves of 32 had one. That took
  sponza's GI from 1.84 to 1.48 ms and terrain_forest's from 6.0 to 5.8, with the same means and flicker. 2^19 slots
  (`indirectCacheSize`), 8 per bucket scanned by every lookup, 136 bytes each (68 MiB); fixed-point sums (next event
  estimation, beyond, emitters, the cell's own rays) added by atomics, folded by the update pass over the list of the
  cells trained. A cell not trained for `indirectMaxAge` (240) frames is forgotten, and its slot goes to the next new
  cell its bucket gets: nothing sweeps the table.
- **One bounce** (`indirectOneBounce`, on; with the cache at the hits, `indirectCache=1`, and the cells' own rays): the
  GI's and the reflections' rays end at their first hit. It takes its direct light and what its cell knows of the light
  beyond; where the cell knows nothing, the other level's or the next coarser one's (`CacheLookupCoarser`), else none
  until the next frame. `Indirect.Continue` and its queue do not run. Every bounce after the first is the
  cache's: the cells the hits trained this frame trace rays of their own (the next paragraph), a young one
  `indirectCacheRays`, one that knows its light one for every eight hits that trained it (`kRaysPerHit`, four at most:
  the light many hits read counts for more of the picture), and those rays end in the cache too, so that the bounces add
  up from frame to frame. The emitters a cell's ray reaches are in its light beyond, weighed against next event
  estimation, and that is weighed as if every hit had a continuation (`CacheBeyond`): light samples alone lose what a
  small emitter gives the surface beside it (above). A frame that starts afresh (`kIndirectFresh`: a start, a change of
  the scene or the settings, which empties the cache) continues its hits in unknown cells as before. The water's walks
  keep their continuations (§8.37): their cells are not the surfaces'. Against the hits' continuations (still cameras,
  200 frames, through NRD; the light over the kernel's accumulated picture's): sponza 0.980 (0.979) with the same grain
  and flicker, many_lights 0.969 (0.944), its 8 x 8 blocks' flicker 0.336 levels (0.343). The GI, its continuations, the
  cache's passes and the reflections (1920 x 1080 at render scale 0.667, the 10th percentile of 200 frames, RTX 5070)
  take 0.82 ms (0.88) on sponza, 1.65 (1.80) on forest and 0.33 (0.34) on `pool`: the cells' own rays cost a part of
  what the continuations did.
- **The cells' own rays** (`indirectCacheRays` 2, `indirectCacheYoung` 32; `Indirect.CacheTrace`,
  `IndirectCacheTrace.hlsl`): a cell's samples come from the hits that land in it and continue, as many as the pixels it
  covers, so a cell few pixels see (far, grazing) or one new where the camera turned learns its light over many frames,
  its noise showing through every hit that reads it. After the passes that train, a cell on the frame's list whose slow
  mean holds fewer than `indirectCacheYoung` samples traces `indirectCacheRays` cosine rays from the point and normal the
  first hit that trained it this frame left (`kCachePoint`), each shaded as a continuation (the sky, or the cache's light
  where it lands), into sums of its own (`kCacheOwn`) that the update folds into its slow mean beside the continuations.
  Only the light beyond: the emitters the continuations reach are weighed against the hits' next event estimation by
  the hits' probability of continuing, so the direct light stays the hits'. A pass that wants the light at a point no
  hit needs to land at asks for its cell (`CacheAsk`, the raster grass's ground, §8.31): it goes on the list without a
  sample and traces every frame it is asked for, before the GI's passes read the cache (`Indirect.AskedTrace`,
  `Indirect.AskedUpdate`): 16 rays where it knows nothing, 4 while it is young, then 2 (`CacheOwnRays`). They
  shade what they hit as the GI's rays do, train the cells there onto the list `CacheTrace` takes at the frame's end,
  and go on from a cell that knows nothing, under one bounce too. With one bounce the emitters they land on are in the
  cell's light beyond, weighed as those its other rays reach. The cell keeps that part of it apart
  (`CacheCell::emitted`): the raster grass and the rough reflections that read the cell at the pixel have the lamps'
  light whole from their own light samples and leave it out (`CacheBeyondEmitters`), or a large lamp close by would
  light them twice. 0.09 ms on sponza and 0.26 ms on
  terrain_forest at rest (none of them asked for); accumulated images unchanged (1.0001 of those without); after a start sponza's GI (view 26 in
  real time) stood at 0.858 of its converged mean by frame 8 (0.848 without), its blocks' error 0.207 (0.218), and the
  last frame of a 60 frames' move at 0.947 and 0.968 of a still camera's converged GI on sponza and terrain_forest (0.945
  and 0.964 without); flicker through NRD unchanged.
- **Speed** (RTX 5070; 1920 x 1080 output at render scale 0.667, so 1280 x 720 rendered, through
  `raytracing,dlss,exposure,tonemap` with the rasterized first surface and one sample per pixel; 100 frames' warm-up,
  then 120 timed; from runs where the desktop's processes left the GPU and its memory alone: beside them the same run
  took up to 50% longer; zorah paged beside 3 GB of theirs until §4.5). A frame of the path tracer (its ReSTIR
  GI on) against the hybrid at rate 1, still camera: sponza 12.6 against 7.6 ms, forest 23.4 against 17.6,
  terrain_forest 34.1 against 24.8, zorah 28.9 against 21.1, prop_world 8.2 against 5.6, terrain_vista 9.1 against 5.3
  (in flight at 240 m/s 10.1 against 5.9); prop_world 16 x 16 km (`--world-size 16`), the hybrid's moving frame 6.7 ms
  (4 x 4 km: 6.4); no hitches. The GI at rate 1: sponza 1.8 ms, forest 3.4 (1.9 at rate 2), terrain_forest 6.0 (3.6
  and 1.8 at rates 2 and 4, its frame 20.9 ms at rate 4), zorah 4.1 (2.3 and 1.2), prop_world and terrain_vista 0.7 -
  0.9, prop_world 16 x 16 km too (the cost follows what the camera sees, not the world's size); a moving camera adds
  0.2 - 0.7 ms (new cells trace their continuations). The reflections 0.1 - 0.3 ms, zorah's 1.0; the cache's update,
  the composite and the upsample 0.05 - 0.15 each. At the maximized editor's 2576 x 1683 (render scale 0.5, 1288 x 842
  rendered) sponza's GI took 2.4 ms and its reflections 0.3; zorah's 4.9 and 1.2, its frame 25.4 ms against the path
  tracer's 30.3 (moving camera, the GI on the compute queue). The reflections keep their budget (1.5 ms at 1280 x 720)
  everywhere; the GI's (3 ms) holds at rate 1 on sponza, prop_world and terrain_vista, at rate 2 on forest and zorah,
  and on terrain_forest only at rate 4, where rates 2 and 4 flicker far more than the path tracer (below): rate 1
  stays a still camera's rate (the automatic rate takes 2 while it moves, below), and the GI of dense vegetation stays
  over its budget there. Its rays cross the canopies (opacity
  micromaps on, §8.31), where the kernel's direct light at the first surface alone takes 5.7 ms. On the previous base,
  before the vegetation's integration, zorah's trace, GI and reflections took 2.7, 3.2 and 0.7 ms: every ray grew
  dearer with it, the kernel's too. Mode B (a frame of the hybrid's own, `hybridDirect=1`; `indirectDefer` and
  `indirectFallback` on in both modes, interleaved runs): terrain_forest 15.2 ms with a still camera and 16.6 moving
  against mode A's 18.9 and 20.6 with the hybrid's sun over the kernel's samples (19.6 and 21.9 with the kernel's own
  sun, 20.0 and 23.3 before the deferred continuations), sponza 5.1 and 5.4 against 7.7 and 8.1. The kernel's trace
  (4.1 - 4.3 ms on terrain_forest, 2.8 - 2.9 on sponza) is gone, the hybrid's passes take 0.15 - 0.2 ms more (1.4 -
  1.6 and 0.7 ms: its surface pass writes the guides, the emission and the first surfaces too), and the GI with its
  continuations (5.0 - 5.5 and 1.4 - 1.7 ms), the reflections (0.3) and the composite (0.1) cost what they cost in
  mode A. At rate 2, interleaved, mode B takes 13.1 and 14.2 ms on terrain_forest (the GI 2.9 and 3.2 ms with its
  upsampling; its flicker below).
- **Cost in the canopy** (mode B at rate 1 on the base with §8.34's sun history, the same protocol, two rounds in
  opposite orders): terrain_forest's GI takes 4.7 ms with a still camera and 5.1 - 5.2 moving, its continuations 0.27
  and 0.44 (the frame 12.9 and 14.1 ms); zorah's 3.0 - 3.1 and 0.21 - 0.26. Of terrain_forest's GI the rays alone
  take 1.45 ms; the hits' sun (its shadow ray through the canopy, the leaves' translucency) 1.1 - 1.25; the cache's
  lookups and training 0.35; loading and shading the hits the rest, some 2 ms: clustered leaves scattered over the
  scene, whose textures cost nothing measurable (all at mip 4, or none: the same time) and whose alpha tests are few
  (opacity micromaps: 0.08 a GI ray, 0.04 a shadow ray). The budget of 3 ms (the GI with its continuations) holds at
  rate 2 but for terrain_forest's moving camera: terrain_forest 2.5 + 0.23 ms still and 2.7 + 0.36 moving, zorah 1.65
  + 0.20 and 1.66 + 0.24 (and the upsample's 0.1 - 0.2); at rate 1 on neither (terrain_forest 5.0 and 5.6 ms, zorah
  3.25 - 3.3). Rate 2 flickers more (Measured), and the history at rest that took its flicker below rate 1's left
  slow noise behind (`Indirect.Upsample` above): rate 1 stays a still camera's rate, over the budget where
  rays cross canopies. Hits that neither train nor continue, lit by their cell (its fast
  `total`, the direct light with what lies beyond) instead of their own next event estimation, took 0.65 ms off
  terrain_forest's GI and 0.35 off zorah's (2.87 still, 2.92 moving), its pixels' error a quarter as large
  (accumulated), the flicker about the same (terrain_forest 35.2% against 37.3%, zorah 1.11% against 0.96%), but the
  cells keep neither the light through a leaf from behind nor where on a cell the sun falls: sponza's GI came out 1.2%
  darker (8 x 8 blocks 5.3% off against 3.7%), many_lights' lit frame 1.9% brighter. Not taken.
- **The hits' continuations and the registers** (zorah in the maximized editor, 2794 x 1479 at render scale 0.5: 1397 x
  740 rendered; mode B, a still camera): the hit shading returns a hit's continuation (`HitShade::continues`) instead of
  tracing it. The GI queues it (`indirectDefer`, on) and traces it itself (`IndirectCommon.hlsli`'s
  `ContinuationLight`) only past the queue's capacity (a start's frames) and with `indirectDefer=0`; the reflections
  trace theirs at the end of their pass. Traced inside the hit shading, the continuation (a ray, its surface, the
  cache's lookup and training at its end) kept the hit's values in registers through it, and the registers it needed
  limited the waves in flight through the whole pass: the GI took 3.5 ms with it in its shader (273 KB of DXIL against
  200), 2.6 - 2.8 without, its continuations the same 0.25 ms, with the same light (the same frame of `debugView=26`
  with `hybridIndirect=2`, its random numbers the same: the mean the same to six digits, 0.02% of the pixels a little
  off, the order of the cache's atomics). The reflections, whose every traced hit trains its cell (a quarter of those
  in known cells continue), took 1.03 ms with the continuation in the hit shading, and as much traced right after the
  hit's shading, where the receiver's values (its BSDF, the lobe's weight, the screen's share) were still live; traced
  last, when little else is live, 0.81 ms (the frame 10.6 ms instead of 10.9), with the same light (1000 frames of
  `debugView=27` accumulated with the leaves at rest, `--wind 0`, as moving leaves restart the accumulation: the mean
  0.01% off, 16 x 16 blocks 0.11% at p90, as two runs of the old shader differ, 0.13%; the mean of 32 real-time frames
  0.02% brighter, the continuations' light clamped as fireflies apart from the hit's). Queued for a pass of their own
  as the GI's are, the reflections took 0.72 ms and their continuations 0.12 more: no faster a frame, for a pass and a
  queue more. Of the GI's 2.6 ms: the receivers, their setup and outputs 0.17 ms, the rays 1.3 (alike with every
  instance opaque, and without the leaves), loading their surfaces 0.3, the hit's direct light 0.56 (its sun's shadow
  ray 0.48 of it), the cache's lookup and training 0.29. The sun's shadow ray traced last in the hit shading, or the
  guides' albedos taken before the GI's ray (fewer values live through it), gained nothing; neither did leaving out
  the GI's own continuations past the queue's capacity (2.75 ms).
- **Automatic rate** (`indirectRate` 0, the default): a ray per pixel while the camera stands still, one of each two
  (interleaved) while it moves. At the maximized editor's 2576 x 1683 (render scale 0.5, DLSS Performance: 1288 x 842
  rendered) terrain_forest took 16.8 ms a moving frame at rate 1 (p95 18.2, its GI and continuations 6.75 ms) and 15.6
  a still one (p95 16.8): the moving frames needed the time, where the image changes anyway and DLSS keeps a short
  history. The camera moves once its motion in a frame (`CameraMotionPixels`, in pixels of the render height: its turn,
  as the clusters' `motionPixels`, plus its translation as a point 5 m away sees it, plus a zoom's at the image's top
  and bottom; the CPU knows no depths) exceeds `indirectMotionPixels` (1), and stands still again once that has stayed
  under half of it for `indirectMotionHold` frames (8: the editor's mouse turns the camera in steps of some 4 pixels,
  and a slow turn has frames without one; after a stop the hold made little difference, sponza's pixels off by over 16
  30 frames after it 1.40% with 1, 1.46% with 4 and 1.51% with 8, at rate 1 1.04%). While accumulating, rate 1. The
  first frame that moves stays at rate 1 and keeps the rays rate 2 would have traced, with their surfaces
  (`Indirect.Keep`), so that the next frame's untraced pixels take their own rays from it, not their
  neighbours' mean: the GI view's (`debugView=26`) detail from pixel to pixel (the mean difference from the 3 x 3 mean,
  over the mean) in sponza's first frame at rate 2 is 1.31, as at rate 2 throughout; the neighbours' mean gives 0.33.
  The history's textures stay allocated at rest (35 MB at 1288 x 842), so that a start allocates nothing. A still
  camera's frames are rate 1's: the same passes and constants (the Null test compares their graphs); on the GPU they
  differ from rate 1's as two runs of rate 1 differ (the order of atomics: sponza's frames before DLSS 0.0008% of their
  pixels apart, two runs at rate 1 0.04%; DLSS spreads either over most pixels, within a level). Moving
  (`--camera-motion 0,0,0.05,0.08,0`, two rounds of 120 frames after 100), at the maximized editor's size:
  terrain_forest 16.76 -> 13.98 ms (p95 18.20 -> 15.27), its GI and continuations 6.75 -> 3.75 ms and the upsampling
  0.24; zorah 12.95 -> 11.57 (14.79 -> 12.99), 3.91 -> 2.21 + 0.23. At 1920 x 1080 (render scale 0.667):
  terrain_forest 14.21 -> 11.89 (15.50 -> 13.00), zorah 10.83 -> 9.52 (12.37 -> 10.83), sponza 5.50 -> 4.94 (6.26 ->
  5.60). The price is noise while moving: half the fresh rays a frame, which DLSS turns into faint blotches. The
  displayed frames of a moving camera, each reprojected onto the frame 8 later through the depth of the same path (16
  x 16 blocks' mean signed change, less the frame's median, the exposure's drift; blocks whose pixels change little
  among themselves, under 4 levels: walls, floors, trunks): sponza moving sideways 1.25 cm a frame at 1920 x 1080,
  their change's deviation 0.80 levels against rate 1's 0.55, over a level in 15.4% of them against 6.2%;
  terrain_forest at the maximized size (the motion above) 0.80 against 0.68, 16.6% against 11.9% (its foliage changes
  by far more at either rate: 65% and 60% of its blocks over a level). The same structure as rate 1's, at 1.3 times its
  amplitude in sponza (over all its blocks of 16, 32 and 64 pixels 1.01, 0.75 and 0.57 against 0.76, 0.57 and 0.46;
  neighbouring blocks' changes correlated 0.40 against 0.41): blotches of a level or two that come and go in dim
  regions. The last frame of a move against a still camera's at its place (1920 x 1080, the frames' brightness
  matched): pixels off by over 16 5.3% against 4.3% in sponza, 21.5% against 20.4% in terrain_forest. After a stop
  (§8.34's measure, as under Measured below, the exposure's time step fixed): sponza 6.9 / 19.5 / 1.50% against rate
  1's 6.8 / 18.8 / 1.02%, 60 frames after it 0.45% against 0.33% of the pixels, 120 frames after 0.12% against 0.08%
  (what DLSS keeps of the moving frames fades as at rate 1); terrain_forest 4.4 / 10.0 / 1.91% against 4.3 / 10.1 /
  1.80%.
- **Sample reuse** (`indirectReuse`: 0 off; 1, the default, in real time unless DLSS Ray Reconstruction denoises the
  frame; 2 always, also while accumulating, to measure it): ReSTIR GI (§8.8's, after Ouyang et al. 2021) on the GI's
  samples, for the chains without Ray Reconstruction (`raytracing,nrd,taa,...`, TAA alone, none; DLSS missing or
  switched off), whose denoisers keep less of a frame than DLSS does and left one independent sample per pixel noisy.
  `dlss` declares that it denoises the frame (`slots::kRayReconstruction`, consumed while it runs): under it the graph
  stays the one without reuse (the Null test compares them frame by frame) and so does its shaders' code (below), since
  its correlated samples flickered through Ray Reconstruction (above). The GI writes each traced pixel's sample instead
  of its light (`Indirect.Samples`, `IndirectReservoir`, 32 bytes): the point x2 its ray found relative to
  the render origin, x2's normal, the light the hit shading found leaving x2 towards the pixel's surface in half floats
  (a deferred continuation adds its part through the hit's BSDF), and W, one over the ray's density per unit area at x2
  (a sky sample's x2 lies 100 km along its ray). The GI and its continuations write them from permutations of their
  shaders (`IndirectGiSamples.hlsl`, `IndirectContinueSamples.hlsl`), so that the shaders that run without reuse compile
  to the code they had (`dxc -dumpbin`; one field more in the hit's shading had changed the rounding of their light).
  `Indirect.Reuse` (one thread a pixel, after the continuations) resamples them into every pixel's GI at the
  render size, in place of the upsample and the interleaved history (in frames at rate 1: Rates below). Its target is
  the GI's integrand at the pixel's surface (the BSDF towards x2, the diffuse lobe below `indirectMaxRoughness` and the
  whole BSDF above, as the GI draws its rays, times x2's cosine over the squared distance times x2's light), its
  luminance the weight. A sample moves to another surface by connecting it to the same x2 (in area measure: no
  Jacobian), x2's light taken to leave it alike towards every surface that sees it; the sample of an x2 too smooth for
  that (`RoughEnough`, as §8.8's) moves only to the same surface's point in the next frame (a pixel's footprint away,
  which x2 sees under a sliver of an angle), never to a partner's.
  - Temporal: the pixel's own sample (this frame's ray, below) and the previous frame's final reservoir of its surface:
    in the pixel the motion vectors give, else the first of its 8 neighbours whose reservoir's surface lies at the
    expected distance from the previous eye (within 10%), with a normal within 60 degrees, and drew its sample as this
    one does (diffuse lobe or whole BSDF), its confidence capped at `indirectReuseHistory` frames (automatic: 2 where a
    denoiser takes the light by lobe, 8 elsewhere; Half the resolution through NRD, below), its point moved
    with the render origin, its light with the exposure. The generalized balance heuristic between the two surfaces
    weighs them, as §8.8's temporal pass does: the history keeps each reservoir's surface (`IndirectHistory`, 48 bytes:
    its point and geometric normal besides the reservoir and its receiver word), whose target the weights rebuild with
    this surface's material (exact where it matters, the target's support: the hemisphere and what the surface sees; a
    surface whose lobe reflects nothing keeps no history); the own sample's target there needs a visibility ray, and the
    previous frame's sample moves here with one where it is chosen, so that a reservoir holds only samples its own
    surface sees. A smooth hit's sample moves too (above): held back, such samples (2.6% of sponza's, x2 on smooth metal
    mostly) kept their whole weight in every frame, fireflies that held 95% of a frame's squared error in 0.1% of its
    pixels, and the raw frame's noise fell 1.7 times instead of 3.1 times (Measured below). Both samples taken as this
    surface's (confidence weights) lost the light only this frame's point of the surface sees: the jittered camera puts
    another point under the pixel every frame, far apart on distant surfaces, and an image accumulated with reuse
    (`indirectReuse=2`, 2000 frames) fell 1.3% short of one without on sponza, a twentieth of its 16 x 16 blocks (its
    far arcades) by more than 11%. Weighed as now, it holds 0.9998 of it (terrain_forest 1.0001), 90% of the blocks
    within 0.8% (terrain_forest 0.4%), although accumulating leaves the hits unregularized and many more of their
    samples smooth.
  - Spatial: `indirectReuseRounds` (1) rounds in which the pixels of 8 x 8 blocks (moved by a random offset every frame)
    meet in pairs, by a random XOR mask of their places, and trade their reservoirs through group shared memory. Each
    traces one ray, its partner's sample's visibility, which both pixels' MIS weights need: the generalized balance
    heuristic between the two surfaces then has the visibility in both targets, and the reuse stays unbiased at one ray
    a pixel a round (§8.8's spatial pass traces one for every neighbour). Partners trade only where their surfaces are
    alike (normals, distances, as §8.8's), both rough enough for the shift (a smooth surface's diffuse lobe always is),
    x2 too (no smooth hit's sample) and x2's geometry terms towards them within a factor of 10 (`ShiftStableAt`).
  - Visibility (`indirectReuseVisibility`): 2 traces every test above (unbiased), 1 (the default) only the spatial
    partner's sample, 0 none: the tests it does not trace march the frame's depth from the surface towards x2 instead
    (`ScreenVisible`: 8 samples to 0.9 of the way, densest near the surface, hidden within the reflections' thickness
    behind the depth). The temporal tests compare a surface's points a frame apart, which see alike. Measured as below
    (`--profile`): `Indirect.Reuse` took 0.89 / 0.80 / 0.71 ms on sponza and 2.78 / 1.45 / 0.82 ms on
    terrain_forest at 2 / 1 / 0; accumulated (1280 x 720, 2000 frames, `indirectReuse=2` against 0) sponza held 0.998 /
    0.999 / 0.996 of its image, its 16 x 16 blocks more than 5% off 0.3% / 0.6% / 4.2% (terrain_forest 1.000 / 1.001 /
    1.000, at most 0.1%); through NRD sponza's flickering pixels were 2.66% / 2.80% / 2.75%. The screen's tests alone
    lose light where its depth hides what lies between (their MIS weights disagree), one ray a pixel keeps the means.
  - Shading: the last round's two candidates by their resampling weights (the choice's expectation), split by lobe,
    demodulated and exposed as the GI writes its light (a: the chosen sample's distance), with the firefly clamp on
    the sum (none while accumulating). The lobes go to `kDiffuseSignal` / `kSpecularSignal` as before; the reflections
    are untouched (their rays are as many as the pixels that need them, and the screen answers most).
  - Rates: the reuse runs in frames at rate 1 only, where every pixel traces its own ray: at rest under the automatic
    rate (`indirectRate=0`), and every frame at `indirectRate=1`. A camera moving under the automatic rate pauses it for
    rate 2 and its interleaved history, as without reuse (the reservoirs stay; the reuse starts afresh once the camera
    stands still again, `indirectMotionHold` frames after it stopped), and the fixed rates 2 and 4 never reuse. A pixel
    without a sample of its own has nothing that reaches the part of its hemisphere no other pixel's ray could (each
    pixel's normal tilted by its normal map, its jittered point seeing past another edge): reused at rate 2 (the GI
    tracing one pixel of each pair, the first round pairing it with the other), sponza accumulated to 0.993 of its image
    without reuse (the temporal pass alone 0.994, the spatial pass alone 0.990, at rate 1 1.000), and the last frame of
    a 90 frames' move (the raw frame against the paths' reference at its place) fell to 0.977 on sponza and 0.849 on
    terrain_forest (0.996 and 0.892 without reuse). Reused at rate 1 while moving, that frame kept its light (0.995 and
    0.892) and its error fell from 1.81 to 0.76 on sponza (rmse over the mean), from 0.79 to 0.76 on terrain_forest, but
    terrain_forest's frame took 17.4 ms through NRD (11.5 ms at rate 2 without reuse), over 60 Hz's 16.7 ms: a fixed
    `indirectRate=1` chooses that. This is the reuse at the full resolution (`indirectReuseHalf=0`); the default is half
    of it (below), at rest and moving alike.
  - The rays' directions (`TexelSequence.hlsli`): the two numbers that choose a texel's GI ray come from the R2 sequence
    (Roberts 2018) along a Hilbert curve through 64 x 64 texels, each frame 288 numbers further on. NRD averages a
    texel's neighbourhood and its last frames: an even set of directions there, where independent ones left clumps and
    gaps (`HybridIndirect_GiRaysFillTheirNeighbourhoodEvenly`). The GI without the reuse (Ray Reconstruction's) keeps
    independent ones.
  - Half the resolution (`indirectReuseHalf`, on): the GI traces one pixel of each 2 x 2 (rate 4, in turn), the reuse
    runs over the traced texels (a texel's surface the pixel traced there this frame; the previous frame's reservoirs
    found through the texel whose block held the pixel the surface was seen in; partners in blocks of 8 x 8 texels) and
    keeps their final reservoirs at the traced size, and `Indirect.Resolve` (`IndirectResolve.hlsl`) shades
    every pixel from 4 texels on a spiral around it (0.4 to 2.5 texels out, golden angles apart, turned at random per
    pixel and frame) whose surfaces are alike (planes within two of its footprints, normals and lobes as the reuse's;
    else the 3 x 3 around its own texel, else any of the 2 x 2 around it): each tap's sample evaluated at the pixel's
    own surface (its BSDF and normal map) times its W, no visibility. How it moves there depends on how far its point
    lies (`ResolveWeight.hlsli`). A far one is light from that point: reconnected, the taps weighed against each other
    by the balance heuristic over their surfaces' densities at the point (a cosine draw in area measure), and counted at
    most 4 times what it does at its own texel. A near one (nearer than twice the farthest tap's distance, blended over
    as much again; than 8 of the pixel's footprints where no tap's surface is alike) is light from that direction:
    taken along it, turned as the one surface's normal turns into the other's, a plain share of the taps', and up to a
    third more where a normal map tilts the tap's normal further from its surface, which hid that part of its rays.
    Accumulating, every sample is reconnected and none bounded. Reconnected in real time, the pixel's
    distance to a point in a corner or among leaves was a small part of its texel's, and the inverse square made single
    samples dots brighter than anything around them, which NRD keeps: with a moving camera the forest's GI alone showed
    1130 lone dots a megapixel through NRD, 4.5% of its light in them, and 643 with 1.5% now, and a raw frame's brightest
    pixel fell from 115 to 14 at the same mean. The floor along a hall's walls, 17 - 19% too bright by the reconnection,
    is within 3%. A quarter of the
    rays and of the reuse's work: on sponza the GI took 0.37 ms (1.07 at the full resolution), the reuse 0.23 (0.80),
    the resolve 0.40, the frame 4.28 ms (5.12); on terrain_forest 1.01 (3.40), 0.41 (1.45) and 0.55, the frame 10.0 ms
    (12.73; 14.06 with every visibility test traced). The price, measured as above: a pixel that did not
    trace this frame has no sample of its own, so what only its own rays reach (the near field, a leaf's neighbours)
    goes missing where its neighbours' samples move to it. Each pixel's own sample alone, four times its weight in the
    frames that traced it, accumulated to 1.0001 of terrain_forest's image: the GI and the reuse at half the resolution
    keep the light, the resolve's moves lose it. Accumulated, sponza held 0.997 and terrain_forest 0.995, their blocks
    more than 5% off 6.7% and 8.9% (at the full resolution 0.6% and 0.1%), terrain_forest's canopies 5 - 10% darker;
    the 2 x 2 texels around the pixel instead of the spiral 0.998 and 0.996 (5.8% and 6.9%), averaged by their likeness
    0.997 and 0.994 (6.6% and 12.5%), weighed by their cosines alone 0.998 and 0.996 (5.9% and 7.9%).
  - Half the resolution through NRD: a ray per 2 x 2 pixels left NRD a quarter of the samples, and the 2 x 2 texels
    around each pixel served the same pixels every frame, their noise the texels' blurred: blotches 4 - 8 pixels wide
    that NRD keeps as signal and that drift (the `swing` of `aircli flicker`). Sponza's flickering pixels rose from 2.80%
    to 5.87% (the swing's mean 0.62 to 1.14), and the parts of the reuse were not the cause: without the temporal and
    spatial steps 11.1%, without the spatial round 15.6% (a texel's sample kept for frames), without the temporal step
    6.7%. The resolve's spiral, turned every frame, took it to 4.69% (its noise from pixel to pixel again);
    NRD's history twice as long for a quarter of the samples (`slots::kSignalSampleRate`, nrd's `historyFrames`) to
    2.92% (the 2 x 2 texels with that history: 3.42%), and terrain_forest from 54.2% to 53.0% (48.3% at the full
    resolution: its canopies' and grass's shimmer). A camera moved for 90 frames (`--camera-motion
    0,0,0.05,0.2,0,90,30`) stood as far from a still camera at its end as at the full resolution (mean differences of
    255: 3.87 against 3.78, 30 frames after it stopped 2.22 against 2.22). NRD's own settings did less: RELAX's anti-lag
    off 4.26%, `fastHistorySigma` 3 4.18%, `phiLuminance` 6 4.45%; REBLUR 2.90% at 30 frames, but darker (§8.14). A
    second spatial round took the bilinear resolve's 5.87% to 5.22% (0.15 ms more on terrain_forest), longer reservoir
    histories made it worse (`indirectReuseHistory` 16: 7.32%; 20 with three rounds 7.68%: slower, larger swings).
    A shorter one made it better, 2 frames instead of 8: the frames NRD averages then hold samples of their own, not
    one another's. With it and the even directions, sponza through NRD (frame 200, a still camera, levels of 255
    against the accumulated reference): the deviation over 24 frames 0.484 to 0.414 by pixels and 0.303 to 0.236 by
    blocks of 8 x 8, the blocks' error 4.56 to 4.03 (5.77 to 5.35 under a moving camera), the light 1.011 to 0.983. The
    GI alone, the camera moving, its noise from two runs along one path with other random numbers: sponza 2.44 to 1.70
    by pixels and 2.20 to 1.49 by blocks, terrain_forest 1.43 to 1.14 and 0.93 to 0.68, Zorah around its pond (without
    the water) 2.17 to 1.44 and 1.80 to 1.16. Through TAA alone, which averages few frames, 8 stay the default: at 2
    sponza's pixels deviated 2.64 instead of 2.00 and its blocks 1.67 instead of 1.33.
  - Outliers (`indirectReuseOutliers`, 40): after the temporal step a reservoir whose light (target times W) is more
    than 40 times the mean of its 8 x 8 block's reservoirs with light is emptied, before the spatial round passes it on
    and the history keeps it (never while accumulating; after the boiling filter of other ReSTIR implementations, a
    weight clamp in others). A camera that came out of a column at half the resolution left a bright square of 30 x 30
    pixels on sponza's green cloth: a texel's rare bright sample, spread over a few pixels by the resolve, which NRD's
    history reconstruction after the disocclusion widened (its 5 x 5 taps 14 pixels apart). The filter removed it, and
    took 0.07% of sponza's real-time light (0.01% of terrain_forest's).
  - Measured (1920 x 1080 at render scale 0.667, mode B, `spp=1`, a still camera): through
    `raytracing,nrd,taa,exposure,tonemap` (`aircli flicker` on the last 96 of 1400 frames) sponza's flickering pixels
    fell from 3.11% to 2.74% (spots 1078 to 817, the slow swing's mean 0.65 to 0.56), terrain_forest's spots from 2469
    to 2225 while its flickering pixels went from 47.7% to 49.1% (its canopies' and grass's, with or without reuse);
    through `raytracing,taa,exposure,tonemap`, where nothing else denoises the GI, the mean change from frame to frame
    fell from 3.72 to 0.65 on sponza (frames 8 apart: 14.2 to 2.9) and from 1.28 to 1.07 on terrain_forest. The raw
    frame (`--features raytracing`, the last 32 of 400 frames): its noise (each frame against their mean, over the
    reference's mean) fell from 1.71 to 0.55 on sponza and from 0.53 to 0.45 on terrain_forest, its error against the
    paths' accumulated reference from 1.90 to 0.91 and from 0.63 to 0.55, and the mean of the 32 stayed (sponza 1.002,
    terrain_forest 0.902, with and without: the hybrid's own shortfall there). On sponza `indirectReuseHistory` 4 and 16
    left 2.59% and 3.03% of the pixels flickering (noise 0.59 and 0.54), `indirectReuseRounds` 0 and 2 3.57% and 2.64%
    (0.59 and 0.54): a second round gains little for its visibility rays. After a stop (a camera moved for 90 frames,
    then held for 30; the exposure fixed, `exposure.autoExposure=0`, `local=0`, whose adaptation after the move differed
    between the runs) the frame stood as far from the still camera's converged one (1000 frames) as without reuse,
    beyond what the still camera's own frame 120 lacked (mean differences of 255): through NRD 1.31 against 1.15 on
    sponza (1.20 against 1.10 without reuse), 1.43 against 1.27 on terrain_forest (1.36 against 1.21); through TAA 4.81
    against 4.53 on sponza (13.65 against 13.64, its noise), 2.04 against 1.94 on terrain_forest (2.06 against 1.97):
    paused while the camera moved, the reuse starts afresh and keeps nothing from before. Cost through the NRD chain
    (`--profile`): `Indirect.Reuse` 0.88 ms on sponza and 2.83 ms on terrain_forest, 2.4 ms of that its
    visibility rays (0.50 ms without them; the spatial round 0.67 ms), where the kernel's ReSTIR GI took 3.5 + 5.8 ms;
    the GI's rays cost as without reuse. terrain_forest's whole frame: 15.5 ms at rest (p95 16.8 ms; 12.6 ms without
    reuse), 11.5 ms moving (the reuse paused, as without it), against 60 Hz's 16.7 ms; sponza's 5.5 ms at rest (4.6 ms).
- **Views**: `raytracing.debugView=26` the GI alone as diffuse irradiance / pi (`16` is its reference), `27` the
  specular light over the specular albedo (`17`'s), `28` where the specular light came from: green the screen, blue a
  traced hit, red the sky, yellow the GI's ray, magenta the cache. Accumulated over frames, so `hybridIndirect=2` with
  `accumulate=1` compares them with the references.
- **Stands aside** (status `hybridIndirectReason`) where its light would be wrong or counted twice: volumes in the
  scene (the passes know no media), `nee=0`, `guides=0`, probegi (its own GI), another debug view; without ray
  queries.
- **Measured**: per lobe accumulated (`hybridIndirect=2`, `accumulate=1`, 640 x 360, 150 frames' warm-up, then 512 on
  cornell_box and 256 on sponza): the GI (`26` against `16`) 1.009 and 0.995 of the reference's mean, the specular light
  (`27` against `17`) 1.008 and 1.003 (8 x 8 blocks' mean relative error 2.4 - 2.5% on cornell_box, 3.7 - 4.7% on
  sponza); the lit frame 1.002 and 1.001; the mean of 32 real-time frames (`hybridIndirect=1`) 0.999 and 1.002. At rates
  2 and 4 (sponza) the GI 0.994 and 1.002, the specular light 0.986 and 0.994 (blocks: the GI 4.2 and 5.4%, the specular
  light 6.0 and 7.3%), the real-time mean 1.003 and 1.001. Mode B (`hybridDirect=1`, the mean of 32 real-time frames
  against the same references, 128 on many_lights): cornell_box 1.000, sponza 0.995, veach_mis 1.004, many_lights 0.989
  (mode A without ReSTIR DI 0.987 and veach_mis 1.003), the white furnace on cornell_box 1.003 of the paths' light as in
  mode A, and views 26 / 27 within 0.02% of mode A's (the screen's light read from `Hybrid.SurfaceLight`). Without
  ReSTIR DI (`restirDi=0`): cornell_box 1.000, veach_mis 0.999, many_lights 0.979 over 128 frames and 0.981 over 512
  (`Indirect.Light` above). The white furnace: cornell_box 0.1785 against the paths' 0.1784 once the cache
  has settled (frames 256 - 384; 0.1748 over frames 128 - 256, 0.1681 over 64 - 192; with the slow mean alone 0.1605
  over frames 256 - 384), the open `furnace` scene 0.1799 for both. Flicker (`aircli flicker` on the last 96 of 1400
  frames, 1920 x 1080 at render scale 0.667, one sample per pixel, `--ignore-bottom 60`; share of the pixels
  flickering): sponza through dlss 11.6% with the path tracer, 0.22% with the hybrid at rate 1, 3.4% at rate 2 and 7.6%
  at rate 4 (one texel drawn per pixel instead of the mean: 3.7% and 85%; a running mean over frames: 1.6%, 81% and 35%
  at rates 1, 2 and 4; interleaved, 0.56% at rate 2, where the same runs gave 3.30% without and 0.18% at rate 1; mode B
  as mode A, both with the hybrid's sun: 0.19% and 0.20%); through `raytracing,nrd,taa,exposure,tonemap` 3.51% and
  3.53%; terrain_forest through dlss (its foliage flickers under both) 41.7% and 39.0% at rate 1, but 76% and 84% at
  rates 2 and 4 (51% at rate 2 interleaved; with the hybrid's sun 48.0% in mode B, 48.1% in mode A; with its history,
  §8.34, mode B 37.3% at rate 1, 51.8% at rate 2 interleaved and 35.5% with a history at rest): among leaves few
  traced texels fit a pixel's surface, and the nearest one changes from frame to frame. Trails (a camera moving until
  the last frame against a still camera at its `finalCamera`, 16 x 16 blocks off by more than 4 levels, exposure fixed):
  sponza through dlss 3.0% with the hybrid against the path tracer's 0.6%, through nrd 3.1% against 2.8%, terrain_forest
  through dlss 6.8% against 7.6%. No streaks: the hybrid's moving frame is 1.2% brighter on the whole through dlss (the
  path tracer's 0.4%), where before the denoiser both lie within 0.3% of the still frame. After a stop (§8.34's
  measure: the frame 30 frames after a move of 90 against a still camera's frame 120 there; the mean difference, the
  worst 16 x 16 block and the share of the pixels off by more than 16, of 255), the exposure's adaptation advanced by
  1/60 s a frame (`exposure.timeStep`): sponza 6.7 / 18.5 / 1.06% in mode B, 7.9 / 17.7 / 1.09% in mode A, 8.0 / 15.9
  / 1.02% with the kernel; terrain_forest 4.3 / 9.9 / 1.81%, 4.4 / 9.7 / 1.85% and 3.9 / 8.5 / 1.04%. By default the
  adaptation advances by the time between frames, so that in 30 of mode B's faster frames it went less of the way
  (sponza: 0.48 stops from its target there, mode A 0.37), and mode B seemed to leave more behind (10.6 / 20.8 / 4.1%
  against 8.3 / 17.9 / 1.3%). At rate 2 7.1 / 23.1 / 2.1% and 4.4 / 10.1 / 1.93%; with the history at rest that was
  tried (Upsample above) 7.7 / 18.9 / 4.2% and 6.0 / 12.7 / 5.0%: 30 frames after the stop a pixel held 15 rays, whose
  noise DLSS kept, as it kept what a still camera's history held (its frames 120 and 1000 differed by over 16 in 1.8%
  and 2.9% of their pixels, at rate 1 in 0.3% and 1.5%).
- **Limits**: one bounce of rays, the rest through the cache, which is coarse where cells are large and settles over
  frames (each bounce through it waits for a blend of the fast mean: a closed white box takes some 256 frames, a scene
  of ordinary albedos a few dozen; sponza's white furnace, whose galleries the sky lights through many bounces, holds
  0.56 of the paths' light after 400 frames and 0.91 after 1600, 0.87 after 400 with every hit continuing,
  `indirectCache=2`, where the real-time paths hold 0.98; lit, its mean is the paths'); the GI ray of a rough pixel
  carries its specular light, so rough reflections are as noisy as the GI; the screen's answer is the frame's light
  without its own specular part (a mirror in a mirror shows the second without its reflection); grass blades are not in
  the TLAS (§8.31): rays see the ground's proxy material under them. Where rays cross canopies the GI at rate 1 costs
  more than its budget; the automatic rate follows the camera's motion, not the frame's cost. The passes are built
  without the layered kernels' code (`AIR_PT_LAYERED`): a coat is its base (§8.17) and a subsurface material the plain
  dielectric (§8.20), at the first surface and at the hits alike; `coated` keeps its means (the GI 1.002, the specular
  light 1.009) but its coated objects' 8 x 8 blocks are 12% off, and `subsurface` loses light (the GI 0.74, the specular
  light 0.87, the lit frame 0.975 of the reference's). In mode B without ReSTIR DI the diffuse light of a small emitter
  next to a surface is the light sample's alone (`Indirect.Light`): many_lights holds 0.98 of the paths'
  light; the GI's ray could share it by MIS at rate 1, as the kernel's BSDF sample does.
- **Validation**: `HybridIndirect_*` (Null backend: the passes, the rates, cache modes and queues, the views, the
  signals, where it stands aside, the furnace, the real-time clouds' maps, modes A and B and the water kernel's pixels
  in mode B, the light sample without ReSTIR DI, the deferred continuations and the options, the interleaved history,
  the automatic rate's switch; the sample reuse: its passes, permutations and buffers, the history from frame to frame
  and its resets, every rate setting and round count, mode B, and under DLSS Ray Reconstruction the graph and the
  command stream of reuse off, frame by frame, still and moving; on the CPU the cache's keys); on the GPU `debugView=26`
  / `27` with `hybridIndirect=2` accumulated against `16` / `17`, the lit frame's mean against `hybridIndirect=0`
  accumulated, and the white furnace; mode B (accumulating, the hybrid falls back) by the mean of real-time frames with
  `hybridDirect=1` against the same references, in real lighting and in the furnace, beside mode A's (`hybridDirect=0`);
  the sample reuse forced while accumulating (`indirectReuse=2`, 2000 frames) against `indirectReuse=0`, 16 x 16 block
  by block, and the shaders that run without it against their code before it (`dxc -dumpbin`: the same).

### 8.36 The sea: waves from a spectrum, a surface to the horizon, coasts and what floats

An ocean from the camera to the horizon: waves made on the GPU every frame from a directional spectrum, a surface of
clusters made from them every frame (the terrain's templates and cut, §8.30), the same for raster and rays, and a CPU
twin of both. Files: `renderer/Ocean.h` (the spectrum, the cascades, the CPU twin, `CheckOcean`), `OceanSettings.h`
(`OceanDesc`, `OceanSettings`, `OceanStats`), `OceanSurface.h` (the surface's quadtree and its vertices' twin),
`QuadtreeCut.h` (the cut, the terrain's generalised), `TerrainCoast.h` (the coast of the procedural world),
`shader/OceanShared.h`, `shader/OceanSurface.hlsli` (the vertices' filtering), `shader/OceanSample.hlsli` (the sea at a
hit or a point); `src/renderer/src/Ocean.cpp`, `OceanSurface.cpp`, `QuadtreeCut.cpp`, `TemplateSurface.*` (templates,
slots, CLAS, BLAS, draw list and TLAS shared with the terrain), `OceanScene.*` (the frame's passes), `OceanScenes.cpp`,
`OceanCheck.cpp`, `TerrainCoast.cpp`; `shaders/OceanSpectrum.hlsl`, `OceanFft.hlsl`, `OceanFoam.hlsl`, `OceanMips.hlsl`,
`OceanVertices.hlsl`, `OceanDepth.hlsl`, `OceanCheck.hlsl`; tests `tests/OceanTests.cpp`, `tests/DynamicsTests.cpp`.

- **A sea** (`SceneDesc::sea`, `OceanDesc`): its mean level, its waves (`OceanWaves`: the wind 10 m above the sea and
  where it blows, the fetch, the depth the cascades are made for, the choppiness, the seed, a swell), its cascades
  and material. The scene's wind (`SceneDesc::dynamics.wind`, `--wind`, §8.28, at 2 m) sets the waves' wind where it
  blows (`OceanWindAt10m`: the log profile over the sea, about 1.17 times). `Scene::SetOceanSettings` (`--sea-time`)
  and `GetOceanStats` (the report's `ocean` and every frame's).
- **Optional analytic coast** (`SceneDesc::coast`, `shader/CoastParameters.h`, `shader/CoastWaves.h`): the scene
  supplies the place; the renderer supplies the wave, breaker, wetting and weather models. Value initialization
  disables this model, independently of `sea.enabled`. `Scene::SetCoast(CoastalState)` supplies simulation time
  and weather strength; it only activates the analytic model when `coast.enabled` is positive. The built-in
  `ocean` and `coast` scenes use the spectral sea and terrain-derived shallows above, publish no coastal state,
  and leave these optional parameters disabled. They carry their sea and terrain settings in `OceanScenes.cpp`.

  | Parameters | Meaning |
  | --- | --- |
  | `shoreX`, `shoreZ`, `shoreRadius`, `radiusCos2` / `phaseCos2` through `radiusCos12` / `phaseCos12` | Shore centre, mean radius and five radial harmonics; zero radius omits the analytic shore. Harmonics 3 and 8 use sine. |
  | `offshoreStart`, `offshoreWidth` | Along-X ramp from sheltered to open water. |
  | `shelterAlongStart`, `shelterAlongWidth`, `shelterCentreZ`, `shelterHalfWidth`, `shelterSideWidth` | End and sides of the sheltered region; increasing weather wind weakens its shelter. |
  | `exposureStartX`, `exposureStartZ`, `exposureSlope`, `exposureWidth`, `crossingStart`, `crossingWidth` | Oblique fetch ramp and the along-X ramp of the crossing swell. |
  | `waveOriginX`, `waveOriginZ` | Origin of the analytic wave phases; translate it with the masks to move the entire field. |
  | `seaLevel` | Absolute world Y of the analytic shore's mean waterline, wetting and local weather. |
  | `rippleWindReference` | Weather wind strength corresponding to `sea.waves.windSpeed`; zero keeps `dynamics.wind` directly. |
  | `meterRadius`, `meterWidth`, `meterY` | Local metering region about the shore centre at absolute world `meterY`; zero radius omits the bias. |
  | `strikeX`, `strikeZ`, `strikeSpanX`, `strikeSpanZ` | Lightning landing rectangle; zero span omits lightning and its sea reflection. |
  | `spoutX`, `spoutZ`, `spoutRadius`, `spoutWanderX`, `spoutWanderZ`, `spoutFrequencyX`, `spoutFrequencyZ` | Waterspout centre, bound and sinusoidal motion; zero radius omits it. |

  All positions are absolute world metres, even when `SceneDesc::origin` is nonzero or the render origin moves;
  widths and radii are metres, motion frequencies radians per second. Enabled descriptions require finite
  parameters, positive ramp widths and nonnegative optional radii, spans and wind reference. Parameters have the
  same scalar layout in C++ and HLSL (180 bytes). The sea rebases an uploaded copy to its anchor in double precision,
  keeping sub-millimetre vertex coordinates out of absolute-world floats. The post feature rebases its copy and
  camera to the fixed scene origin, so the procedural weather does not jump when the render origin moves.
  Active frames use the frame's upload allocator;
  `OceanHeader` retains its original 256-byte prefix; an optional `OceanCoastConstants` tail at byte 256
  carries their descriptor and byte offset for `OceanVertices` and `SceneAccess`. Only the existing enabled
  coast branch loads that tail, so disabled sea hits perform no additional parameter read or branch. The post feature
  uploads the same scene parameters with its frame data, referenced by an 8-byte push block, staying within the
  128-byte push-constant contract. Disabled scenes allocate neither coastal parameter block.

  CPU queries take this same description as their first argument: `air::coast::CoastHeight(scene.coast, x, z,
  time, wind)` (the analytic vertical displacement, added after inversion of spectral displacement), or
  `CoastHeightFiltered` with a footprint in metres. No overload supplies an implicit place. Tests
  `Ocean_CoastParameters*` compare with a frozen pre-parameterization reference, translate the field, validate
  descriptions and exercise opt-in and opt-out frames on the Null device.
  Whitecap trains, their advected film, capillary highlights and lightning glitter use `waveOrigin`;
  surf foam uses the shore centre. Rain and squall bands use `waveOrigin` horizontally and `seaLevel`
  vertically, as do the cloud-base floor and spindrift heights. Translating these scene parameters
  therefore keeps the surface and its shading together without requiring a change to `SceneDesc::origin`.
  `Ocean_CoastParametersMoveWhitecapsWithTheHeightField` runs the whitecap shader on the CPU with the
  weather lattice hooks, checking surface film and entrained bubbles at translated phases and waterlines.
  `CoastContourReach` shares the conservative radial envelope between C++ and HLSL: mean radius plus/minus
  the sum of absolute harmonic amplitudes, clamping the inner radius to zero. Height and surf broad phases
  extend its outer radius by their widest seaward blends (31 and 29 metres). Spray includes its 16-metre
  seaward activity band and the ray's at-most-26-metre reach, with a clamped inner exclusion derived from
  the same envelope. Wet-sand classification also uses this envelope, with 12 metres on each side for
  inland wetting and the seaward vertical-slab support. No branch assumes the former contour's size or
  slope. The waterspout integrates the supplied `spoutRadius` cylinder without an implicit cone tied to
  the former radius; its density profile remains an artistic model inside that cylinder.
  CPU tests sample small strands and harmonic extrema, check height continuity across former cutoffs,
  and use the same surf selection as HLSL; both harmonic regression scenes also record frames on Null.
  For large coordinates, `CoastParametersRelativeTo(model, originX, originY, originZ)` returns a rebased copy;
  subtract that same origin from double-precision query points before converting them to floats.
  The opt-in D3D12 target `air_coastcheck` captures the enabled fixture, a repeat and a disabled control:
  `air_coastcheck build/shaders OUTPUT_DIRECTORY --check-origin`. It checks finite readbacks, repeatability,
  the composite pass's presence and translated normal/depth images. A second invocation can use frozen
  shaders for a surface reference; their coastal composite must match the current upload ABI.
  For built-in surface comparisons, use `raytracing.accumulate=0` to make display debug views unjittered,
  and set `raytracing.debugScale` large enough to resolve the depths. Accumulated one-sample normals use
  random camera jitter seeded by the frame index, which includes the variable number of streaming frames.
- **Spectrum** (`OceanSpectrum`): fetch-limited JONSWAP (the peak frequency and Phillips' alpha from the wind and the
  fetch, gamma 3.3), times the directional spreading cos^2s((theta - heading) / 2) normalised over theta (Mitsuyasu's
  s, peaking at the spectrum's peak, Hasselmann's beyond), the TMA depth factor for a finite depth, and a swell: a
  narrow JONSWAP of its own height, period, heading and spread. Above 1.25 times the wind peak frequency, the
  background distribution blends into two normalized oblique lobes at ±37 degrees. Their weight tapers in the
  shortest waves. The angle and blend approximate the [observed directional split](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2009JC005495).
  This redistribution is baked into the mode amplitudes and preserves the integrated energy of each frequency
  band and the separate swell (`Ocean_CrossingWindWavesConserveEachBand`). Dispersion with depth and capillarity,
  w^2 = (g k + sigma / rho k^3) tanh(k d), its frequencies rounded to multiples of 2 pi / 4096 s so that a phase is
  frac(n frac(t / 4096)) and time never loses precision (`TimeParts`; the sea repeats after 68 minutes).
  `Ocean_SpectrumFollowsItsFormulas` and `Ocean_SpreadingIntegratesToOneAboutItsHeading` check both against their
  formulas, `Ocean_ModesHoldTheSpectrumsEnergyInItsDirection` the modes against the spectrum.
- **Cascades** (`OceanCascades`): four tiles, 503, 85.7, 17.3 and 3.71 m, sharing no period, of 256 x 256 modes each
  (a parameter, 16 - 512). Each holds a band of wave numbers (from where the finer one holds 6 waves a tile): no wave
  is counted twice. The amplitudes come from the seed by counter-based hashing and PortableMath's logarithm and sines
  (`Ocean_AmplitudesAreTheSameEverywhere` holds their hash), uploaded once, again when the wind changes.
- **The GPU's passes**, every frame the sea's time moves (`Scene::SetTimeStep`, `--sim-step`; 0: the sea stands still
  and nothing is made again): `Ocean.Spectrum` (the modes at the frame's time: four complex signals a cascade, two real
  fields each: the displacement in x, y and z, the slopes, the Jacobian's terms), `Ocean.FftRows` and
  `Ocean.FftColumns` (inverse FFTs in groupshared memory, radix-2 stages over a twiddle table: a group a row of a
  cascade's four signals, or four adjacent columns, two signals at a time, whose loads fill whole 32-byte sectors where
  one column's used an eighth of each), `Ocean.Foam` (the Jacobian; foam grows where the crests fold below a threshold,
  each cascade's steepest share of the sea: Monahan's whitecap coverage at the wind's speed, split among the cascades
  by how much of their bands is longer than 1 m, as shorter waves break without air, so that the last, under 0.62 m,
  makes none; at `foamRate` per second for each of the cascade's spreads of the Jacobian below it, fading over
  `foamLifetime`, 2 s). Thin residual foam drains faster on an expanding face. The threshold allows for the
  area occupied by old foam as the wind picks up. `Ocean_WhitecapsCoverTheShareTheWindBreaks` checks the
  simulated foam fields at 7, 9, 10.5 and 12 m/s against the empirical coverage curve. `Ocean.Mips` (box mips
  of every field). Textures: a slice a cascade, every mip: the displacement (two, this frame's and the last's: the
  motion), the derivatives, the shading (the slopes' moments, the foam). The CPU twin (`Ocean::Evaluate`, `StepFoam`)
  does the same arithmetic in the same order: `aircli ocean-check` compares every texel of every mip of every cascade,
  the foam made over its frames included, and every vertex of the cut (`Ocean_InverseFftMatchesADirectTransform`
  checks the FFT against a direct transform, `Ocean_FieldsAreTheSumOfTheirWaves` the fields against the sum of their
  waves).
  `Ocean::DisplacementAt`, `HeightAt` and `NormalAt` answer at any world point (doubles), for tests and placement.
- **Hull interaction** is local to scenes with `firstMoverWake`. `Ocean.Wake` updates two pairs of
  alternating 384 × 384 RGBA16F textures. The reference hull uses a 48 m square patch. Its centre follows
  the hull in whole cells, leaving the previous water in place through turns and render-origin shifts.
  A staggered wave step uses a filtered pressure gradient so long waves travel faster than short ones.
  The two separable tent filters (radii three and seven cells) run in the same dispatch as the wave
  step. A 16 × 16 group loads a 32 × 32 tile including the pressure and filter halos. The weighted
  response stays between 0.095 and 1, preserving the long-wave Courant limit. This approximates
  dispersion over the hull's wake scales. It is independent of the offshore spectrum. Each cell stores
  two face velocities, scaled surface height and foam concentration. A second field stores parcel
  displacement, entrained air and the previous frame's surface lift. Pitch, heel and side slip load the
  immersed side. The propellers introduce separate jets, while the float profile introduces pressure
  and foam at its waterlines. Converging convex crests spill foam. The flow carries turbulent
  momentum locally and the wind moves the film as it drains. A sponge layer absorbs outgoing waves. `Ocean.WakeBake`
  builds one periodic 512 × 512 RGBA8 tile of rolls and holes on first contact (5.5 MiB total with the
  fields). The material stretches this film with the flow and shades the shorter-lived cloud of
  bubbles through its openings. The mesh and its motion vectors include up to 1/3 m of local lift.
  The caller supplies hull motion through `Scene::SetMoverTransform`; the wake pass does not drive buoyancy.
  Airborne spray is an emitter of the scene's particles (§8.44).
  Pausing preserves the patch. A tow, change of emitter
  or step longer than 125 ms clears it. Once the trail drains the pass sleeps.
  Run `air_tests Ocean_Wake` for the shared wave step, decay, contact tracking and idle-pass checks,
  including render-graph validation on the Null backend. These tests do not capture or time a moving hull.
- **The surface** (`OceanSurface`, a `QuadtreeField`) uses a quadtree of 24 levels over nodes of 8 x 8 quads.
  The default finest pitch is 6.25 cm and the root spans 8 389 km. The CPU selects the cut, stitches its edges
  and submits vertex jobs. The GPU displaces the vertices and builds the cluster acceleration structures.
  A nearby wake adds a projected error estimate capped at 4 cm, including when the wind spectrum is flat.
  This contribution fades during the last second of the wake and between one and two patch widths from the
  patch centre. The vertex and cluster pools keep their original capacities. The cut is the terrain's, generalised
  (`QuadtreeCut`, `TerrainCut` now an alias): the coarsest nodes whose error the camera cannot see (the RMS
  displacement of the waves too short for the node's spacing: monotone up the tree), restricted, stitched with the
  same 16 templates; its split nodes kept as a set beyond 13 levels, so that a cut costs what it holds. Levels past
  the waves' reach are flat (`flatLevel`): their nodes are made when they enter the cut and kept; only waving nodes
  are made again every frame (`madeThisFrame`). Positions are relative to an anchor on a 4096 m grid near the camera:
  node origins and grid points are exact floats, so neighbours make a shared vertex alike.
- **Vertices** (`Ocean.Vertices`, a group a node, its twin `OceanSurface::MakeVertices`): the grid point displaced by
  every cascade its spacing can show, filtered to the mip of the coarsest node of the cut that shares the vertex (the
  corners' levels come from the cut, `Corners`), so that the far sea does not alias and shared vertices match bit for
  bit (`Ocean_SurfaceCutsAreRestrictedAndWatertight`: every pair of neighbouring clusters of random cuts, across
  levels); the normal from the summed slopes and Jacobian. Between levels a vertex moves towards the coarser level's
  surface as the camera's distance to it grows (the geomorph, `OceanMorph`: a grid point of that level to its
  displacement there, a point between two of them to the middle of their edge or diagonal), from a node's diameter past
  where its node splits to where its parent does: a node splits and its children merge as they look alike, and a moving
  camera sees no jump (`Ocean_CutChangesDoNotMoveTheSurface`). A vertex's move depends on its grid point, filter level
  and the camera alone, so neighbours still make it alike; nodes with waves are made again when the camera moves. Splits
  the restriction forces and those of nodes outside the view (coarser) still change the surface. Then, in frames whose
  rays ask for the sea's triangles (`slots::kSeaRays`, below), `Ocean.Clas` instantiates each made node's CLAS and
  `Ocean.Blas` builds one cluster BLAS (`TemplateSurface`, shared with the terrain).
- **In the scene**: one instance after the terrain's (`kInstanceTerrain | kInstanceOcean`: a hit's triangle is found as
  the terrain's, its rest point from the slot's node, `OceanTriangleRest`), a water surface (§8.37) of mask
  `kInstanceMaskWater`: water's rays find it as they find any water (the camera's water, the shadow rays that cross it),
  it is among `kInstanceMaskMovers`, and the grass maps trace it (no grass under the sea). A water surface carries no
  other bit (water's shadow rays leave it out by `0xFF & ~kInstanceMaskWater`), and the dynamics' static rays take
  water, where bodies land as on a pond: theirs go on past the sea's instance (`DynamicsTrace`, at most 16 crossings),
  and the bodies float on its own surface (`DynamicsFrame::sea`), which other particles meet by the fields as well
  (§8.44, "The sea"). Its TLAS instance goes with the regular ones', built
  by whoever builds the TLAS (the clustered meshes, the dynamics, the terrain, else `Ocean.BuildTlas`), a refit of the
  last build's tree in the frames only its BLAS changed (§8.22, "TLAS refits"); `Ocean.Ready` writes the TLAS's token.
  The visibility buffer (§8.23) draws its cut with the terrain's mesh shaders (in halves, its cull over the entries its
  cut holds, `kRasterCullSea`), for the camera alone: as a mover it casts into no shadow map, cascades or virtual pages
  (it would dirty every page over it every frame), and its shadows are traced (`GpuScene::movers`). It does not take
  part in the partitioned TLAS.
- **Out of the TLAS** (`raytracing.seaField`, on): in the hybrid's own frames (§8.35) no pass needs the sea's triangles.
  The raster draws them for the camera, and what its rays find of the sea is a mirror's or a bounce's: the frame's shaders
  look for it in the waves' fields instead (`OceanField.hlsli`), where `ClosestWithSea` follows the ray after the TLAS
  query (`TraceClosest`, and `TraceClosestMasked` where it asks for water). The waves lie within a slab about the mean
  level (`OceanSurface::Reach`); a flat ray through it takes its height above them at 6 points, averaged over a 32nd of
  their distance as a path's further hits are, and narrows the first change of sides down in 3 steps. A ray that climbs
  or falls by 24 degrees or more crosses waves once, and 2 - 4 steps from the mean level find where; one that left the
  surface by 14 degrees or more meets no wave again. A mirror's ray knows that it starts in the air (`gSeaSide`): off the
  far sea many dip under the waves beside their start and have met them there, as they meet the triangles; taken for rays
  into the water, they found the bright sky behind and doubled a sunset's glitter on the far waves' dark sides. The
  fields are read from the nearest mip: filtering 32-bit floats is most of a search's time. `OceanSearch.hlsli` runs on
  the CPU too, over waves `Ocean_RaysFindTheWaves` knows: no crossing at 12 degrees or steeper lost, none where nothing
  is, and of the rays along the surface that meet a crest before them one in five goes past it (twice the points find
  most of these). The hit carries the point at rest in place of a triangle (`kSeaFieldHit`), which `LoadHitTriangle`
  turns into the waves' tangent plane, and everything after shades it as any other. A feature whose rays must meet the
  triangles says so by consuming `slots::kSeaRays` (the mirrors, `probegi`, and `raytracing` but in those frames:
  accumulating, mode A, the debug views and the paths' kernels keep the exact surface); without one `OceanScene` makes
  no CLAS and no BLAS, its TLAS instance has none, and it publishes where the sea is (`slots::kSeaInstance`,
  `kSeaLevel`, `kSeaReach`). A change of sides builds the TLAS anew (`Ocean_HybridFramesLeaveTheSeaOutOfTheTlasOnNull`).
  An analytic coast's swell and a mover's wake are in the vertices alone: those seas stay in the TLAS. Shadow rays do not
  look for the fields, but the sea's own (`WavesHideSun`, for the sun's light on it and the glitter in its mirror): the
  waves before a sun lower than 14 degrees hide it from those behind. What stands in the sea is not shaded by its waves
  nor is the light on a mirrored sea, which cost a sixth of `Water.Mirror` for nothing seen, and the light in the water
  finds the surface as any water ray. The grass maps take the sea at its mean level. Rivers,
  lakes and ponds stay in the TLAS: they stand still, cost nothing there, and are nobody's fields.
  Measured with the triangles against the fields (`raytracing.seaField` 0, 1; 1920 x 1080 at render scale 0.67, NRD, GPU
  ms a frame, medians of three rounds): `ocean` 6.86 and 6.79, turning 3 degrees a frame 6.98 and 6.36, flying low over
  it 6.00 and 5.92; `coast` 5.45 and 5.41, turning 8.49 and 8.41, flying 9.95 and 10.44. What the BLAS cost (0.25 ms)
  goes into the search: under the low sun of `ocean` into the waves that hide it (`Water.Mirror` 0.69 and 0.99), over
  the coast into the random reflection paths (`PathTracer.WaterBranch` 1.20 and 2.12 in the flight). Against the
  accumulated paths of a still sea both are as far off (mean difference of 8-bit values: towards the sunset 6.5 and 6.9,
  low 4.0 and 4.3, from under water 3.7 and 4.0, from 120 m 8.5 and 8.5, `coast` 0.75 and 0.75).
- **Large worlds**: each cascade's phase at the anchor is reduced per tile in double precision (`SetAnchor`): the sea
  is right anywhere in a world. A move of the render origin (§8.29) changes the instance's translation (the anchor less
  the origin) alone: no vertex, CLAS or BLAS is made again (`Ocean_RenderOriginMovesOnlyItsInstanceOnNull`). Only an
  origin more than 4096 m from the anchor along x or z moves the anchor to the grid point nearest it, and every node is
  made again there (the same waves: their phases are the scene's). The anchor is in the scene's coordinates, so that
  `--world-offset` moves the sea with the scene, the same waves (`Ocean_WorldOffsetKeepsTheWavesOnNull`). The sea's
  level is the scene's (`OceanDesc::level`).
- **Shallow water**: over a terrain the sea bakes the seabed's depth around the camera (`Ocean.Depth`: two levels of 512
  x 512, 8 times apart, from the terrain's height pages, again when the camera moves a level's texels or pages arrive).
  Every vertex and shaded point scales its cascades by its depth: shoaling (Green's law through the group velocity), the
  horizontal motion growing against the vertical (coth k d, at most 2.5 times: steeper crests), and the significant
  height held to half the depth (breaking) before the final run-up
  (`Ocean_ShallowWaterCalmsAndSteepensTheWaves`). The nodes' culling spheres take the most these factors raise the
  displacement (`OceanSurface::SetSeabed`): 5 times the deep water's RMS fell to 2 - 2.5 near the shore.
- **Run-up on terrain** (`OceanLocalFactors`): a depth cap alone makes the mean shoreline immobile. The longest
  cascade carries a sheet across it, with a head H equal to its offshore RMS height limited to 30 cm. Blend its
  vertical RMS towards H/3 and its horizontal orbit towards 2.5 times that amplitude, at full strength at zero
  depth, fading out over H above sea level and 4H below. The gains never exceed one in the sheet. Shelter damps
  the sheet and the short waves still break at their depth limit. Vertices, shading, previous positions and body
  queries use the same gains. The intersection of the moving surface with the ground defines the waterline.
  This is a local estimate driven by the spectrum. It has no persistent water volume, inundation behind obstacles
  or sediment transport. The comparison with [Swash](https://github.com/Zicore/swash/tree/339d120/src/sim)
  motivated the distinction between column depth, the breaking face and the drifting foam.
- **Surf optics** (`OceanSurfFilm`): the ordinary terrain sea estimates the column at a visible hit from the
  displaced height and the depth gradient along the horizontal orbit. This first-order estimate can miss the
  terrain at a cell boundary. A hit still has a surface film at zero depth, but no submerged bubbles. Ground
  masks the dry part of the sheet. Near the breaking limit a high crest with a small horizontal Jacobian carries
  the most foam. The pattern follows part of the horizontal orbit. In the last 23 cm of water, the fraction of
  gaps filled by draining froth rises quadratically towards the contact. It still needs breaking waves and exposure.
  Only openings in the film show the entrained air, with a round trip bounded by twice the local column and
  3.2 m. The material uses the existing water absorption, light and shadow paths. Seas with a hull wake
  retain their dedicated foam and bubble mixture.
- **Coasts** (`TerrainCoast`, `ProceduralTerrain::coast`): the procedural world falls to the sea along a wandering
  coastline (and near its edges: an island), beaches with a sandbar and a bank where the land is low, cliffs over a
  rocky platform where hills meet the sea, the shelf's shallows falling to the seabed. Its look: sand below the shore
  line (a sixth layer, `TerrainLayerKind::Sand`: grains, ripples, shells), the ground wet near the sea's level.
  The coarse grid interpolates distance and offshore depth separately. In cells that straddle zero
  distance the interpolated depth can be positive there. `CoastHeight` carries the beach or platform
  grade through the waterline and blends it into the offshore depth over 12 m with zero end derivatives.
  `Ocean_InterpolatedBedMeetsTheStrand` exercises sand, rock and the blend between them.
- **One-sample sea reconstruction** (`ResolveSea`, `Resolve.hlsl`): rough terrain seas use the spatial
  reconstruction also used for wakes. Negative guide alpha selects only the actual sea surface. Sky,
  dry land and guides following the bed through water stay separate. The normal and foam weights use
  a broader horizontal footprint at grazing incidence. On a coast a steeper view increases the centre weight to
  retain the pattern of resolved ripples. Debug views, accumulation, the mirror layer, transmission
  guides and multiple samples per pixel keep their own paths.
- **Shoreline history**: sharing a normal and a depth does not mean that a wave and the beach have
  interchangeable lighting. `NRD.Prepare` maps the diffuse guide's alpha to distinct material IDs for
  exposed surfaces, rough sea and a visible bed. RELAX and REBLUR check both lobes. This keeps a
  wave's demodulated light out of the sand, including when the surface has its own spatial resolve
  and skips lobe replacement in `NRD.Composite`.
  The motion guide marks both water layers so that a change in transparency within the sea can still
  use history, but the beach uncovered by a wave cannot inherit the foam. When `kSeaMotion` is set,
  `TAA.Fast` uses one low bit in the existing half-depth history for water coverage. The sign still
  tells both passes whether history was accepted this frame. A format change resets history.
  The four reprojected taps must pass coverage as well as depth. At distance, only water-to-water
  taps get a wider depth tolerance for rays that sample different crests. At a visible bed the
  reconstruction gives other bed samples more weight, since the water reflection above it is
  outside the denoised lobes. When the four nearest motion samples straddle water and land, both
  TAA passes widen the current filter and give the current frame at least 80% of the weight. This
  smooths partial coverage without dragging foam onto newly exposed sand.
- **Floating** (`DynamicsStep.hlsli`'s `DynamicsWater`, its includer's: the sea's fields on the GPU, any function in
  `tests/DynamicsTests.cpp`): a leaf on the water takes its motion (4 a second) and drifts at 3% of the wind, lies on
  the surface and turns flat on the waves; a ball floats by the buoyancy of its cap under the surface and the water's
  drag on its wetted section. The cap depth uses the distance to the local tangent plane, limiting its reach to
  two radii on folded waves. Over terrain `OceanBodyFlow` measures the predicted surface and the body relative to
  the same bed. A fully mapped dry column gives no buoyancy. In the last 45 cm of water
  `OceanColumnFlow` estimates contact motion from the rise rate and the bilinear bed gradient, bounding the
  cross-slope correction by the wave speed at a minimum depth of 1 cm. Velocity falls towards the bed, vertically
  in proportion to height and horizontally with a logarithmic profile. This correction fades between 1 and 2 m
  depth. Even with all bodies asleep, waves keep the water checks running. A sleeping leaf tests the water's
  reach before tracing its support and a sleeping ball tests its immersed cap. Dry bodies stay asleep. Empty
  ball slots and lost balls alone do not keep the water checks running. Waking uses the first substep's
  water sample. Where all vertical and horizontal gains vanish, there is no orbit to invert or wave texture to read.
  Elsewhere height, motion and normal share the displacement lookup for each cascade.
  On an RTX 5070 (D3D12, coast without the forest, 320 by 180, zero wind, steps of 1/30 s), swapping only
  the body kernels from the pre-surf kit to these in the same executable, the GPU pass for one active ball
  in eight slots went from 113.4 to 89.5 us on dry sand and from 111.2 to 121.5 us afloat. The latter includes
  the changed trajectory. For 1024 floating leaves the pass went from 156.7 to 146.9 us. With 16384 sleeping
  leaves on dry land the full dynamics cost went from 27.6 to 71.9 us including the new water checks,
  comparing the two complete builds. These are medians over the last 64 frames of two 160-frame runs each.
  The bodies step before the sea's passes, on the fields of the frame before, the surface
  carried forward by its motion over the step; their ground rays go on past the sea (they rest on the seabed only where
  it is dry). `Dynamics_BallFloatsAtItsBuoyancyDepthAndDriftsWithTheWater`,
  `Dynamics_LeavesFloatFlatAndDriftWithTheWaterAndTheWind`, `Dynamics_LeavesRideTheWaves`; `aircli ocean-check` reads
  the bodies' surface on the GPU with the render origin 2.3 km from the anchor against `Ocean::HeightAt`.
- **Shading** (`OceanMaterialSample`, `SceneAccess.hlsli`): at the hit's rest point, over the pixel's footprint in real
  time, the normal of the waves, the slopes the footprint averages away widening the lobe (a share of their variance,
  `raytracing.seaLobe` 0.42, adds to GGX's alpha^2: the far sea's glitter stays bright rather than aliasing; GGX's tails
  see steeper facets at grazing views than the waves' Gaussian slopes do, and larger shares darken the far sea, below),
  and the foam: its coverage (`OceanFoamCoverage`: fresh foam covers all of a texel; fading, it breaks up into patches
  fixed to the water, two octaves of noise over cascades 1 and 2's texels, rather than turning grey; over a footprint
  wider than the patches, its mean) and its albedo by its amount, which falls as it ages (`OceanFoamAlbedo`: thick fresh
  foam 0.55, thin aged streaks 0.15; a whitecap reflects 0.4 - 0.55 fresh and 0.22 over its life, Whitlock et al. 1982,
  Koepke 1984). Motion vectors follow the waves (`OceanHitPreviousPosition`). Debug views 31 (the cascades' heights and
  the foam) and 32 (the cut's levels).
- **Facets** (`OceanFacets.hlsli`): the triangles show the waves down to their spacing, the shading normals down to the
  footprint (the finest when accumulating). A ray meets a triangle by the area it sees of it (the geometry masks the
  waves it shows) but a point of it by area: the shading normal there is the waves' as they lie, not as the ray sees
  them. `OceanFacetWeight` weighs the hit by the share in which the ray sees that normal: microfacet theory's visible
  normals (Heitz 2014) of the slopes the triangle does not show (`OceanSlopeVariance` over two spacings of its level;
  Gaussian, with Smith's masking of Beckmann's distribution of their variance), whose mean over the triangle's points is
  1 (`Ocean_SeaFacetsWeighTheirVisibleShare`). A normal facing the ray counts more; one facing away counts what of its
  lobe still faces the ray, the lobe taken about a normal bent towards it, and without a lobe (accumulating) nothing:
  the path ends. Before, a normal facing away fell back to the triangle's, a grazing mirror reflecting about 0.9: a
  quarter of the far sea's samples and a third of its light, and the light changed with the cut (a cut twice as coarse
  25% brighter 31 - 110 m out). Real time leaves the weight out (a path's further hits meet the sea at steep angles,
  where it is near 1; at the camera's hit it changes with the jitter's hit) and gives the lobe 0.42 of the variance
  instead of a quarter: the weight's darkening of the far sea is the wider lobe's. Under DLSS (`aircli flicker`, mode B,
  96 frames after 1400 of a still camera, the waves held) the pixels of `ocean`'s sea that flicker are 1.62 times what
  they were with the whole variance in the lobe and no weight (94076 against 58094), where the weight and a quarter of
  it, before, flickered 2.93 times; with the weight 2.27 times at the same lobe (the weight alone 1.29 - 1.4 times: a
  narrower lobe's glitter flickers, the weight's changing hit on it more), half the variance without it 1.44 times, and
  a weight clamped to 2 or to 0.5 - 1.5 flickered as much as the weight (2.79, 2.74). Carried in the denoisers' albedos,
  as a texture's are, it made fewer of them flicker but the far sea more, and the coast's horizon far more. `coast`'s
  flicker (its sea's last row against the sky, some 350 pixels; 107 in the build before the weight) is the same without
  the weight at any lobe, the normal facing away bent or not; the weight raised it 1.5 - 2 times. On `ocean` (640 x 360,
  the waves held, linear values; bands below the horizon: far 0 - 3% of the height, mid 3 - 10%, glitter 10 - 60%, near
  60 - 95%; the sun's glitter holds most of the far, mid and near bands' light) the reference's bands lost 53%, 34%, 12%
  and 1.5% of their light. A cut twice as fine or as coarse (`--lod-error 0.5`, `2`) changes its far and mid bands by -9
  / +17% and -18 / +17% (before: -9 / +10%, -25 / +41%), their sky's reflection alone by -7 / +12% and -5 / +7% (before:
  -12 / +19%, -9 / +13%): what is left is the two scales' masking taken one after the other (Smith's, nested), 3 - 8%
  there in a model of Gaussian slopes. Real time (32 frames, no denoiser) against it: far +2%, mid -3%, glitter -4%,
  near +2% (the sky's reflection -7%, -2%, +1%, +1%, the sun's glitter in its band -15%; with half the variance -9%,
  -11%, -7%, -2%, the far sea darker again; with the weight and a quarter of the variance, as before, far +24%, mid +1%,
  glitter -5%, near 0%, the excess the sun's glitter at the horizon; with the weight and half, -21%, -25%, -15%, -11%;
  before the weight, with the whole variance in the lobe against the reference of the fallback: -66%, -53%, -28%, -20%).
- **Water** (§8.37): the sea's material is water of the open sea (`WaterKind::Sea`, `AddSea`), so the water kernels
  render its pixels: refraction through the waves, the medium over the seabed, Snell's window and the medium seen from
  under the sea, the sun on and in the water by §8.37's rules (the hybrid's frame lights no water pixel itself), the
  reflections' paths in `PathTracer.WaterBranch`, and in mode B (§8.35) the water kernel alone for the pixels that see
  the sea. The foam is water's translucent layer: it reflects its albedo on the lit side and lets the rest through
  diffusely (`Water.hlsli`), and the straight shadow rays that cross the sea pass 1 - its coverage (`LoadWaterHit` reads
  the sea's foam). Where the water kernels do not run (`raytracing.water=0`, tracked volumes) and for the rays of the
  other passes (the hybrid's GI and reflections), the sea is water's stand-in (`WaterBodyColor` of its medium), its foam
  mixed in as a rough layer of that albedo.
- **Performance** (RTX 5070; `coast`, 1920 x 1080 output at `--render-scale 0.667`, `raster=1`, `spp=1`, DLSS, mode B
  (§8.35), `--profile`, the means of 200 frames after 100; `--sea off` for the difference): the sea adds 1.38 ms to the
  GPU's frame, 5.78 against 4.39 ms: the water kernel's paths on its pixels 0.55 ms (`PathTracer.Trace`), their
  reflections' 0.30 ms (`PathTracer.WaterBranch`), its own passes 0.46 ms (`Ocean.Blas` 0.19, `Ocean.Vertices` 0.09, the
  FFTs 0.08, `Ocean.Clas` 0.05, the rest 0.05), `Clusters.BuildTlas` 0.06 ms (the sea moves: the TLAS was built every
  frame, 0.25 ms; refit since, §8.22, 0.07 ms still and 0.08 moving, in 117 of 120 frames a refit) and 0.06 ms of the
  hybrid's sun rays, less the hybrid's reflections of the pixels the water kernel takes (0.11 ms). The water's paths
  cost by the pixels that see the sea close by: a sea over half the image adds 5.1 ms, the view from 250 m above
  the sea (below; all of its sea beyond 25 m) 2.3 ms, and under the sea, where every
  pixel is the water kernel's, `coast` takes 20.6 ms (the paths 16.5; a known limit, §8.37). Real time's levers: `raytracing.waterRoulette` 1 (§8.37; 0.32 ms less on `coast` than 4,
  1.4 ms from 250 m up), the body's term beyond 25 m (`raytracing.waterBody`, §8.37: 0.82 ms less on `coast`), the
  sun at one event of a walk in water (`raytracing.waterSunOnce`, §8.37: 4.3 ms less under the sea) and no split under
  it (2.6 ms; before them the sea added 2.45 ms to `coast`, 6.2 from 250 m up and under the sea took 27.3 - 28.5 ms).
  The simulation (0.12 ms: the spectrum, the FFTs, the mips) stays on the graphics queue: the same frame's vertices,
  CLAS and BLAS need it before anything is traced, so on the compute queue it would overlap only the frame's start. On
  the CPU its work (the report's `ocean.cpuMs`: the cut, the slots, the jobs) takes 0.55 ms a frame, the frame thread's
  1.0 ms more than without it. The columns' FFT groups of four columns took `Ocean.FftColumns` from 0.137 to 0.044 ms on
  `ocean` (`aircli ocean-check`: every texel within 2e-6 of its field's largest value of the CPU's).
- **Scenes** (test scenes): `ocean` (the open sea at Beaufort 5 under a low sun, 2.5 m above the water), `coast` (on
  a beach of the island world, the terrain's forest behind it). Other views: `ocean` from 120 m up, `--camera
  0,120,0,-0.5234,119.8436,-0.8376,51.57`; `coast` from a cliff's edge, `--camera
  1078,58.53,-1867.15,1078.7254,58.364,-1867.8192,51.57`, and from 250 m above the sea looking back at the island,
  `--camera -861.256,278,-861.256,-860.5565,277.855,-860.5564,51.57`.
  `--sea LEVEL[,FETCH_KM[,CHOPPINESS [,DEPTH]]]` gives any scene a sea (`--sea off`
  takes a scene's away), `--swell HEIGHT,PERIOD[,HEADING[,SPREAD]]` a swell; `aircli reference` refuses a sea.

### 8.37 Water: a rough interface over an absorbing, scattering medium

Water is a material (`Material::water`, made by `renderer/Water.h`): a surface whose triangles wind towards the air, a
rough dielectric interface of relative index `waterIor` (1.33) and the material's roughness, over the water behind its
front face, which absorbs and scatters per channel (`waterAbsorption`, `waterScattering`, 1/m) with Henyey-Greenstein's
`waterAnisotropy`, under foam of coverage `foam` and colour `foamColor`. A water body is its surface: a closed mesh, or
a sheet over its bed spanning the water (the pool's quad: a ray inside meets it before anything above). A texture set
works as for any material: the normal map ripples the surface, roughness scales, the colour texture's alpha scales the
foam's coverage and its rgb the foam's colour. The path tracer's water kernels render it (`AIR_PT_WATER`), the CPU
reference runs the same code (`Water.hlsli`, `WaterTransport.hlsli`, `WaterScene.hlsli`). The sea (§8.36) is water of
the open sea's kind: its waves and geometry are the ocean's, its foam's coverage and albedo come per hit through the
material hook in `LoadSurface` (and `LoadWaterHit` for the shadow rays that cross it).

- **Kinds of water** (`WaterKind`: `clear`, `sea`, `coastal`, `murky`): coefficients per linear sRGB channel from
  spectra (pure water's absorption, Pope and Fry 1997 and Smith and Baker 1981; molecular scattering, Morel 1974;
  dissolved organic matter and particles), each channel's the exponential that best matches the transmittance of
  daylight through 0 - 10 m weighted by the colour matching functions: red is gone within a few metres of clear water
  (0.33 per metre), blue travels tens of metres. `g` matches the particles' backscattered share (Mobley 1994).
- **On the GPU** `MaterialData` grows by 48 bytes to 160: `waterIor` (> 0 marks water), the coefficients, `foam`,
  `foamColor`. Every instance of a water material carries the instance mask `kInstanceMaskWater` (0x10, `SceneShared.h`;
  set by `Scene.cpp`, the sea's by `OceanScene`, the CPU reference's BVH likewise): rays that look for water find it
  alone (`TraceClosestMasked`), every other ray sees it (0xFF; grass maps trace static and water: no grass on water;
  the sea is in the TLAS only in frames that ask for it, §8.36).
- **The interface** is pbrt-v4's rough dielectric that the clear coats use (§8.17; `Bsdf.hlsli`, with `eta` a
  parameter): GGX with visible-normal sampling, exact Fresnel, either side (seen from the water, total internal
  reflection beyond the critical angle), radiance transport (light entering the water gains eta^2 in radiance, and loses
  it leaving). **Foam** is a white diffuse layer over a share `c` of the surface: `f = (1 - c) f_interface + c f_foam`;
  it reflects its albedo on the side light comes from and passes the rest diffusely, which crossing up from the water is
  `(1 - A) / eta^2` and the rest reflected back down (trapped like total internal reflection): energy conserving and
  reciprocal in Veach's sense, so a white furnace stays uniform. Sampling picks foam by `c`, else the interface
  (reflection or transmission by Fresnel at the sampled microfacet); the pdf is the mixture's.
- **The medium**: a path knows the water it is in (`kInvalidIndex`: the air); crossing a surface's front enters its
  water, its back leaves it. Along a segment in water a free flight is drawn with one coefficient for every channel,
  `min(min sigma_t, max sigma_s)` (`WaterMajorant`), the channels' differences carried by weights that never grow;
  without scattering it is 0 and absorption is the analytic `exp(-sigma_a t)` (no noise from strongly coloured
  absorption). A scattering event is a vertex: next event estimation of the emitters and the sun, and the phase function
  sampled, weighed by MIS; counted like the volumes' events, not as bounces. Past the segments whose hits the guides
  describe, the flight is drawn first and the ray traced only that far (the same flights and hits, shorter rays). After
  a scattering event Russian roulette keeps a path with probability min(1, `raytracing.waterRoulette` times its
  throughput's largest component): 4 accumulating, 1 in real time (deep water's long walks end sooner; the sea's frame
  on `coast` 0.32 ms shorter in mode B, 1.4 ms from 250 m above it, those frames under DLSS flickering within 6%
  as much), 4 again with the camera under water (1.5 ms more on `coast`), where every path walks the medium from its start (there 1
  left `still_sea`'s means of 31 frames 1.9 times the image's mean from 4's per pixel).
- **The camera's water**: `Water.Camera`, one thread before the trace while the scene has water, traces a ray
  up from the camera among the water surfaces alone: hit from behind, the camera is under water
  (`TraceConstants::waterCamera`). Floating leaves, pads and boats above it do not hide its water; a point in a cave
  under a sheet body's bed counts as in the water. The CPU reference asks the same function once per render.
- **Lights seen from under water** (`raytracing.waterShadows`, `aircli reference --water-shadows`): light from above
  reaches a point in the water only across the surface, where refraction bends it: no straight shadow ray reaches an
  emitter there, and paths that find it by sampling the BSDFs through a smooth surface are rare. 1 (default), straight
  lines: a shadow ray from inside water crosses water surfaces as if they were not there but for their Fresnel
  transmittance at the line's angle and the foam, dimmed by the water along the path refraction takes; anything else
  blocks it. For a light far above level water this gives a level diffuse floor exactly its light (refracted, radiance
  grows by eta^2 and the solid angle shrinks by `cos_air / (eta^2 cos_water)`, the floor's cosine is `cos_water`: the
  product is the line's); walls, glossy floors, the medium and lights close to the surface see a light without
  refraction's magnification and from the wrong direction. The sun is refracted exactly through level water
  (`WaterSun`: its disc compressed, its Fresnel transmittance and radiance): exact at any depth on any receiver. Waves
  focus light into caustics, which neither has. 0, blocked: water surfaces stop shadow rays from inside, light comes
  only by the paths sampled through the surface: unbiased, with caustics, noisy where the surface is smooth; it is the
  reference the straight lines are measured against. Only vertices in the water take light in straight lines (surfaces
  under it, its scattering events), and a path leaves out what it finds itself across the surface right after such a
  vertex (but the foam's share). A water surface's own vertex takes the lights on either side that no other water
  surface hides, by MIS against its BSDF, and leaves those beyond the next surface to that surface's vertex: straight
  lines from it met its sharp lobes at random and without MIS, and took the light through a closed body's far side
  that the far side's vertex then left out (a ball of clear water under a lamp came 1 - 8% off its paths' estimate
  from 256 to 32768 samples a pixel; `WaterRender_ClosedWaterTakesNoStraightLines`).
- **Kernels**: `PathTracerWater.lib` and `PathTracerGiWater.lib` (ReSTIR GI's recording), used while the scene has water
  materials (`GpuScene::waterMaterials`), over the layered kernels (coats then approximated); not with tracked volumes,
  which draw water as its still water, as `raytracing.water=0` does for comparison: a smooth
  surface over `baseColor`, what the water body sends back up (`WaterBodyColor`: a deep body's, or a shallow one's over
  its floor, Maritorena et al. 1994, as the pool's tiles through its steps' depths). Scenes without water run unchanged
  kernels: their DXIL differs only by `MaterialData`'s stride and the new root constant (sponza's trace pass 5.30 ms
  before, 5.29 after). The water kernels have no shader execution reordering variant: an accumulating scene with water
  loses it.
- **Which pixels** (`raytracing.water`, 1): the water kernels traced every pixel half as long again as the plain ones,
  even with no water in view (the pool from its far end at 1280 x 720 on an RTX 5070: 3.80 ms against 2.49; their
  registers, and the reflection's path, a second inlined `TracePath`, 0.53 ms of it; both paths from one call in a
  loop, half the code, traced the pool's water pixels 4% faster but the sea 15% and `water=2` 11% slower). In real
  time the plain kernel and then the water kernel trace the frame, two dispatches of `PathTracer.Trace` sharing its
  pixels by what the first sample's camera ray meets (`kFlagWaterPixels`, `IsWaterPixel`; under `raster=1` the
  visibility buffer's surface): a water surface, or anything while the camera is under water, makes the pixel the
  water kernel's; the plain kernel takes the rest at its own cost (2.59 ms there), its paths seeing water further
  along as still water. Their writes never meet, so no barrier parts the dispatches. Accumulating, and with `water=2`,
  the water kernel takes every pixel: the reference for that approximation, which shows where water lights what is
  round it (a pool's walls above the water line, lit by its floor through the water: with the pool's shallow-body
  colour they came 0.91, 0.98 and 1.0 of their display values under the water kernels everywhere, black before it;
  over the whole image 39.4 dB for the pool, 48.9 dB for the sea, means of 16 frames).
- **Cost** (RTX 5070; 1280 x 720 rendered for 1920 x 1080 under DLSS Ray Reconstruction, one sample a pixel; the trace
  pass's mean over 300 frames after 100 of warm-up): the pool 5.79 ms (2.76 as still water), the still sea 4.29 (2.69);
  at 2576 x 1683 rendered at half size 7.56 and 4.78. A moving camera costs no more (no frame over twice the mean).
  `Water.Camera` 0.004 ms. A pixel of water costs about 2.4 plain ones: its path crosses the surface and a
  second takes the reflection (`waterSplit`, 0.9 ms of the pool's).
- **Reflection pass** (`raytracing.waterBranchPass`, on): at one sample a pixel without a debug view the water kernel
  does not trace the reflection's path after the path across. `PathTracerWaterDefer.lib` / `PathTracerGiWaterDefer.lib`
  append it (`WaterBranch`, 64 bytes: origin, direction, the density that chose it, the surface's point and whether its
  lights came from the light tree, the water it starts in, its weight times what the air and the clouds in front of the
  surface let through, and the pixel's random sequence where the trace left it) to `PathTracer.WaterBranches`
  (`WaterShared.h`, a slot a pixel, its header reset by `Water.Camera`), and `PathTracer.WaterBranch`
  (`PathTracerWaterBranch.cs`: the kernel as a compute shader, one thread a path, `DispatchIndirect` over the count the
  trace appended) traces them and adds their light to their pixels' samples before ReSTIR's passes. The buffer takes 59
  MB at 1280 x 720, but only from `Water.Camera` to `PathTracer.WaterBranch`: it shares the transient heap
  with later passes' resources (`raytracing,dlss,tonemap` at 1920 x 1080, render scale 0.667: a 143 MB heap with it and
  without, the pool seen from above and from under water). The trace's kernel no longer inlines a second path (DXIL 784
  KB to 446 KB): the pool's trace 5.78 ms became 4.65 + 0.60, the still sea's 4.25 became 3.76 + 0.16 (GPU frame 9.71 to
  9.14 and 9.21, 7.95 to 7.61; two pairs each in alternating order), and it is the same estimator with the same random
  numbers: through DLSS no 16 x 16 block apart by more than 0.3 of 255; accumulated with the split forced
  (`waterSplit=2`, `spp=1`, 512 frames at 320 x 180) the pool and the still sea seen from above and from under water,
  and the furnace from below, have means within 4e-5 of the kernel's. From above the images are equal but for a few
  pixels; under water the two compilations' rounding sends about 1% of a frame's paths another way, so their pixels
  differ while their means do not. More samples a pixel or a debug view keep the path in the kernel (`waterSplit=0`, and
  accumulating unless `waterSplit=2`, split off none). Both weigh it alike (`WeighWaterBranch`): what the air and clouds
  in front let through, and `fireflyClamp` on the reflection's own path, apart from the path across (the kernel clamped
  the two together, 0.2 - 0.4% darker than the pass at `fireflyClamp=0.25`).
- **Refraction pass** (`raytracing.waterRefract`, on): under the hybrid's traced indirect light (`hybridIndirect`,
  §8.35), at one sample a pixel without a debug view, the water kernel ends a camera's path at its first vertex in clear
  water: x2 behind the camera's water surface, or x1 when the camera is in water (a surface, or a point of the medium
  where the path scattered; its emission and the guides already taken). `PathTracerWaterDefer.lib` appends it
  (`WaterRefraction`, 64 bytes: the ray that reached it, the point or the hit, the water, the path's roughness, its
  weight times what the air and the clouds in front let through, a random sequence of its own) after the reflection
  paths in `PathTracer.WaterBranches`, and `Water.Refract` (`WaterRefract.cs`, `DispatchIndirect` over their
  count) shades them between the GI and the reflections, with the world radiance cache bound (`TracedIndirect`'s
  `IndirectCacheUser`; `WaterHitShading.hlsli`): the vertex's next event estimation as the kernel's (straight lines
  through the water and its surface), and the light beyond as `ShadeHit` takes it: x2's cell, which x2 trains, or a
  continuation where the cell does not know it yet; x1's and a point of the medium's from a continuation every time. x1
  draws it from its whole BSDF, and its emitters are weighed against that density: from a cosine, as x2 whose cell
  learns from it, the rays that chanced on the narrow lobe of the pool's glazed tiles were white dots all over its
  floor, which NRD kept (`check_fast_camera.py`'s `under-still` 5157 to 2, `under-turn` 785 to 3, `under-flight` 316 to
  17). A continuation is a walk in the water (`TraceWaterWalk`: free flights with the sun and an emitter at each point
  where it scatters, the surface's reflection from below, across it the sky or a cached surface above) to the first
  surface it reaches, x3, which its cell lights (cells of their own, apart from x2's: each learns its light where it is
  read): its diffuse lobe takes the cell's light, its specular lobe its own next event estimation and the cell's light
  beyond. Taken whole from the cell, a glossy tile's light had the sun's highlight in every direction (its albedo times
  the light arriving): the pool's water read 1.9% too bright (2.5% with x2's cells shared, which the camera trains where
  it sees). The highlight's shadow rays are traced in proportion to its share of x3's light (always from a quarter of it
  on: Russian roulette, the same estimate). Where x3's cell does not know its light (`kWaterLearnedSamples`, 8 samples;
  x2's, 8 of its slow mean's), x3 is shaded as `ShadeHit` shades a hit that continues, which trains its cell (walls the
  camera does not see through the surface learn their light that way), and the walk goes on past it to the first cell
  that knows its light, which lights its surface as x3's would (by lobe, as above: that cell's light taken whole read
  1.6% too bright from above and 2.1% under water): every sample of a cell is a whole path's light, so that the water's
  light is right from the first frame after a start and where a moving camera brings new cells, and the walks are long
  only while the cells learn. Read as none, the cells the cache had not learned darkened the water frame after frame,
  until their light had come through their bounces one at a time: from a start the pool's water was at 0.84 of its
  converged mean from above and 0.60 - 0.75 under water over the first 8 frames, 0.93 and 0.98 at frame 70. Under the
  water the cells of the surfaces above it, which nothing else trains there (the GI's rays leave the camera's first
  surfaces, all the water kernel's), learn their light from the walks that cross the surface (read as none, the pool
  seen from below was 3% dark after a start). A quarter of the known cells' waves train them all the same (the wave's
  choice, as `ShadeHit`'s; their light stays the cell's, so that which waves train does not show): one lane in four
  choosing for itself held nearly every wave of 32, and the pool's frame under water took 1.4 ms more. The walk's two
  legs share one loop: as four inlined copies (1.09 MB of DXIL) a wave ran each kind of vertex after the other (the
  pool's frame under water 13.90 ms, 11.15 with one copy). Clear water only (`WaterRefracts`: its scattering coefficient
  times `kWaterRefractFreePath`, 25 m, under 1; a scene without clear water does not set the flag): in the sea the walks
  end in the water or across its surface, where the cache shortens nothing, and the pass only added its own cost (the
  still sea's frame 0.3 ms longer from above, 0.5 ms under it; with its surfaces alone, 1.5 ms under it). At 1920 x
  1080, render scale 0.667, `raytracing,dlss,tonemap` in mode A (two runs each in alternating order): the pool's GPU
  frame 8.01 to 6.93 ms from above (Trace + WaterBranch + Water.Refract 4.55 to 3.43) and 17.05 to 11.51 under water
  (14.19 to 8.56, the pass 3.26); the still sea's, which keeps its paths, 6.30 to 6.35 and 13.29 to 13.39 (the kernel's
  larger code). The walks past the cells the cache has not learned left that as it was (7.21 against 7.40 ms from above,
  12.41 against 12.37 under water, in one call before mode B). In mode B (§8.35) the pool's frame takes 5.99 ms from
  above and 12.86 under water (Water.Refract 0.58 and 4.19), the still sea's 5.45 and 13.99; after a start, while the
  cells learn, the pool's frames 4 - 7 take 8.2 ms from above and 13.1 under water (6.3 and 12.9 from frame 8 on). The
  water pixels' mean of 512 real-time frames at 320 x 180 against the reference, in mode B: the pool 1.0098 from above
  and 1.0079 under water (with the kernel's paths 0.9987 and 0.9998), and 0.998 and 1.003 at 1280 x 720 after 640
  frames. From a start each frame's water is within 2% of its converged mean (0.984 - 0.997 from above and 0.980 - 1.006
  under water over frames 1 - 16, 0.995 and 1.003 at frame 70); a camera moving along the pool, across it under water or
  down through its surface stays within 1.5% of the kernel's paths on the same path, and where it stops within 2% of a
  still camera there (single frames to 1.047). In the white furnace, where the light stays in the water, the pool's
  water is at 0.994 of the reference from above and 0.989 under water after 640 frames, 1.007 and 0.994 after 2000. In
  mode B (a frame of the hybrid's own, §8.35) the pass adds its light to the frame the hybrid composes and to
  `Hybrid.SurfaceLight`, so that the reflections' screen hits on the water take it too. `waterRefract=0` keeps the
  paths whole for comparison; `WaterRender_RefractionThroughTheCache` holds the passes' order.
- **ReSTIR**: DI and GI do not model the interface or the medium: pixels whose first surface is water, and every pixel
  while the camera is under water, are the kernel's own (their `PrimaryHit` is invalid: ReSTIR leaves them; the path
  does next event estimation at the first surface itself and records no GI candidate).
- **Hybrid frame** (§8.34): those pixels stay the kernel's under `hybridDirect` too. `Hybrid.Surfaces` gives them no sun
  and traces them no shadow rays while the water kernels run (it reads `Water.Camera`: a water surface, and
  every pixel while the camera is in the water, whose shadow rays would all end at the surface); their paths, the
  reflection's included (`TraceWaterBranchPath` clears `kFlagHybridDirect`), count the sun whole, by next event
  estimation at the surface and by the BSDF's rays that reach the disc, which elsewhere the hybrid's light replaces.
  Before, the hybrid lit a water surface as the plain BSDF over the water's stand-in colour, on top of the paths' sun:
  the sunlit pool's water pixels came out at 1.82 times the reference's mean, the sea's at 1.023. Now they are the
  paths' as without the hybrid (0.998 and 0.999 of the reference with `regularize` and `textureFilter` off, which trade
  bias for noise in real time), and the hybrid's passes take 0.08 - 0.1 ms less (1280 x 720).
  `WaterRender_HybridSunLeavesWaterPixelsToThePaths` holds the paths of water pixels to the same bits with and without
  `kFlagHybridDirect` on the CPU. With the water kernels off (`raytracing.water=0`) the plain kernels leave a water
  surface's sun to the frame like any other's, and `Hybrid.Surfaces` takes it (it had kept the sun off water surfaces
  whether the water kernels ran or not, and with them off those had none: the sunlit pool's water pixels came out at
  0.20 of the reference's mean, the sea's at 0.98; now 1.005 and 1.000).
- **Real time**: one sample a pixel choosing the reflection or the transmission by Fresnel showed the sky's reflection
  in 2 - 5% of frames, which no denoiser averages. `raytracing.waterSplit` (1, when not accumulating): at the camera's
  water surface seen from the air the path goes across and a second path, which the kernel runs after it (or
  `PathTracer.WaterBranch`, above), takes the reflection (`kFlagWaterSplit`, `TraceWaterBranch`). The reflection passes
  the denoiser as the direct light does; the surface behind takes the first vertex's part in the signals. Seen from
  below, the reflection is total outside Snell's window and the dim water's inside it: the path chooses as without the
  split, which took 2.6 ms off `coast`'s frame under the sea (mode B), its mean the same within 0.1% (32 frames, linear,
  against the accumulated reference: x1.0058 against x1.0064) and 295 pixels flickering under DLSS against 219.
- **A mirror image without a random choice** (`raytracing.waterMirror`: 2, the default, in real time where a denoiser
  takes the surfaces' light by lobe, NRD, and for bodies of water with the traced indirect light's cache; 1 in every
  real-time frame; 0 never): under NRD the water stayed grainy. Its
  reflection is no signal of NRD's (a history that follows the surface smears an image that moves with the ripples), and
  TAA averages one random ray a pixel over a few frames only. Where the camera sees water from the air the frame now
  draws nothing at random, so that nothing is left to denoise: the pixels carry no signal, and the diffuse albedo
  guide's alpha of -2.75 (`kWaterMirrorGuide`) makes NRD leave them as they are.
  - The surface (`TracePath`): one ray mirrored about the waves' normal, one refracted under it, each with its share.
    Of the slopes a pixel averages away the eye sees the facets that face it: `WaterFacets` weighs their Gaussian by the
    area each shows, for the share of the light that Fresnel returns, and by that light for the facet the ray leaves. A
    sight 1 degree above water whose slopes vary by 0.05 an axis finds 0.66 of the light and the sky 6 degrees up, where
    level water returns 0.9 of the horizon. (The accumulated reference weighs no facets of a normal map or of ripples,
    as `OceanFacetWeight` does the sea's, §8.36, and takes level water for those that face away: its far water is
    brighter.) The normal map's and the ripples' footprint is four times the pixel's: the finer ones sweep the image of
    all they mirror over tens of pixels every fraction of a second. The open sea's is twice the pixel's, by the slant of
    a wave's own face where that turns away from the eye (`MirrorFootprint`): a crest's last pixels had shown a ripple
    of their own each, a dashed line along it. Its waves hide one another too, so that it returns less than its facets
    alone say, the share at their cosine's root mean square: away from the glitter it is 1.1 to 1.3 times as bright by
    rows as its paths through NRD, which lie above the accumulated sea already (1.3 to 1.6 with the facets' share).
  - Under it (`TraceWaterUnder`): the first thing along Snell's ray that is not water, dimmed by the water's absorption
    and backscattering (what scatters forwards goes on with the ray), and the light the water sends up, the body's term
    (`WaterBodyReflectance`), under the light at the surface. In clear water `Water.Refract` lights the bed
    (above), in other waters the light at the surface does, in closed form. Clear water and the sea's are within 1% of
    the paths', murky water 16% too bright (`WaterRender_MirroredBodyHasNoNoise`). Past the far side of a closed body
    lies what the ray meets there, or the sky.
  - The light at the surface: the sun's centre in a straight line. The sky's, the surroundings' and the lamps' comes
    from the world radiance cache's cells on the surface, which a ray in a cosine direction and a random point on the
    emissive triangles from one pixel in 16 train (`WaterSurfaceLight`, `Water.Mirror`: the kernel leaves it
    what the pixel shows of that light, `PackShares`). The lamps' light on the bed comes from the bed's cells as well
    (`kWaterSteadyCells`). The open sea takes the open sky's mean, and one random point on a lamp a pixel. That mean let
    a pool in a hall open at one side glow 3 to 6 times as bright as it is; by the cache's light it is within 12%.
  - What the mirror ray meets (`Water.Mirror`, beside `Water.Refract` with the world radiance cache
    bound; `SteadyShading.hlsli`): lit by the centre of the sun's disc and by the cache's cells around it, blended by
    their distance instead of picked at random. A quarter of the rays (whole SIMD waves of the shader) train the cells
    with the reflections' own estimate, which also shows where the cells around hold no more than a sample or two:
    `ShadeSurface` at the hit the image has, with the sun's light found there (tracing both rays again took 0.08 ms on
    Zorah's pond). The emissive triangles' light has cells of its own, which the same rays train (`SteadyLampLight`).
    Where the ripples smear the image over the pixels around, what it shows is taken as rough (0.7 at least, 0.3 where
    it is sharp): the sun's highlight on gilding, which one ray in hundreds met, was a bright square that flashed.
    Another wave shows the sky once more, off the facets the ray sees of it, its foam and the light out of the water
    (`OceanReflectedWater`).
  - Where the cells know nothing yet, no denoiser smooths what stands in for their light. That was the training's own
    sample: a camera that turned to a pool met a strip of white dots at the picture's edge. Now the cells of other
    distances come first (`CacheAround`: twice, half, 4 and 8 times as far), and one training in 8 goes to the cells 8
    times as large, which reach from what the camera saw into what it turns to (`TrainingDistance`). Where none of them
    knows the light, the open sky's mean stands in for the frame or two until they learn, on what lies open to the sky
    straight above (`OpenSkyLight`; without that ray a pool under a roof glowed by it), under water with what the
    water's surface returns from below (`WaterUnknownLight`); of the lamps' light none does. On `pool` with clouds
    (1920 x 1080, pixels brighter than all around them for one frame) 48.9 a frame fell to 0 as the camera turned 2.5
    degrees a frame, and 6.7 to 0 in flight; the strip that comes into view is as bright as before.
  - The ripples' lobe (`MirrorLobe.hlsli`): one ray a pixel off that facet catches unrelated points of what rippled
    water mirrors, a grain that moves with the ripples. The slopes the pixel averages away turn its ray by one of 16
    fixed turns, the same in every frame, a pixel of each 4 x 4 one (in the plane of sight by those the eye sees; a ray
    turned into the water is mirrored again), and `Water.Mirror.Means` averages the image over the 4 x 4
    pixels around each, as far as the lobe smears the image there (what touches the water keeps its edge). Sixteen turns
    show an edge 16 times, in steps up to tens of pixels wide, and a small bright thing as squares:
    `Water.Mirror.Filter` takes 12 of those means over half the lobe's width around the pixel (`MirrorTap`;
    across the sight over less, as the lobe is narrower there), which widens the lobe by 3%, before the share. Both
    weigh a neighbour by how likely this pixel's own lobe sends a ray where the neighbour's went (`MirrorReuse`,
    `MirrorTapShare`; the lobes' directions in `Water.Mirror.Lobes`): over level water all count alike, and a
    wave that mirrors another way counts little. Without that weight the ripples the pixels resolve blurred: a lamp's
    streaks on a pool at night ran together into one white column. No history: nothing trails behind the water. A ray
    that leaves the scene brings the sky over the whole lobe (`OceanSky`), the sun's disc spread along the sight by
    twice the slopes and across it by that times the ray's elevation: a low sun's glitter is a path towards it, not a
    glow around it, and shows only where the water sees the sun, not over the top of a wall before it. A pixel whose own
    ray leaves keeps that sky, sharp as its wave, and takes from the pixels around it only the share of their rays that
    met a thing, and its light (`MirrorMean`): the whole mean blurred the open sea's near waves.
  - Plain water (`Material::ripples` on a base smoother than 0.05: Zorah's ponds) is no medium: in mode B the
    reflections (§8.35) leave its mirror image to `Indirect.ReflectWater`, by the same shading and filter;
    the light of its base stays the surfaces', the lamps' in the mirror image is that pass's (ReSTIR DI's samples light
    the base alone, `Receiver::plainWater`). Water that mirrors other water shows the open sky in it, under a roof too.
    The sea over a terrain keeps its own resolve (`ResolveSea`, §8.36), and without other water in the scene none of
    these passes runs.
  - Measured (1920 x 1080 at render scale 0.667, mode B through `raytracing,nrd,taa,exposure,tonemap`, the last 8 of 48
    frames of a still camera, levels of 255) against the paths through NRD (`waterMirror=0`): pixels more than 12 levels
    off the median of their 3 x 3 fell from 2879 to 242 on `pool`, from 5976 to 43 on `still_sea` and from 31665 to 7223
    on `ocean`, whose waves have edges of their own; the change from frame to frame in the sixth of the picture's height
    with the most of it from 0.57 to 0.12 on `pool` and from 1.05 to 0.10 on `still_sea`. The distance to the
    accumulated picture (1280 x 720, linear, RMS over its mean) fell from 0.056 to 0.050 and from 0.154 to 0.062.
    `pool`'s light is within 1% of it in every ninth of the height, `still_sea`'s 8% too dark under the horizon (above)
    and up to 19% too bright 28 - 40 m out, where the reference loses the light of facets that send their ray under the
    surface (with that light within 4%); the paths' was up to 37% too bright nearer the shore. The mirrored dome in
    Zorah's pond keeps 0.62 levels of grain (the deviation from its blur over a pixel) instead of 1.39. `pool` at night,
    lit by five lamps of 4000 nits: 19695 such pixels to 2476, its water 1.4% darker than the accumulated light
    (the paths' 6%).
  - Its time (as above, 300 frames, the 10th percentile of the whole frame on an RTX 5070, before and after): `ocean`
    8.41 to 6.45 ms, `pool` 5.71 to 5.35, `still_sea` 4.63 to 4.14, where it replaces the reflection paths; Zorah's pond
    7.84 to 8.40, whose reflections were cheap (`Indirect.ReflectWater` 0.64, the other reflections 0.94 to
    0.61; 0.14 of it is the GI's resolve, §8.35). The filter's two steps take 0.14 to 0.32 ms, all but 0.02 of it on the
    water's pixels (all that a list of the tiles with water could save); `MirrorReuse`'s weights are half of it on the
    pond.
- **The sun at one event** (`raytracing.waterSunOnce`, real time; accumulating, every event takes it): a walk's
  scattering events in water take the sun in straight lines (above) at one of them, not each its own. Each event draws
  its direction to the sun and weighs it by what it would take unshadowed (the luminance of its throughput times the
  phase function, times the refraction's factor); weighted reservoir sampling keeps one, and after the walk the kept
  one's straight line (three rays: to the water's surface, the blockers before it, the air above) brings its light
  over the probability it was kept: unbiased (`WaterRender_SunAtOneEventOfAWalkKeepsTheMean`), one shadow test a walk
  instead of one an event. Events beyond ReSTIR GI's second vertex keep their own. Under `coast`'s sea in mode B the
  frame went from 28.5 to 24.2 ms; against the accumulated reference (640 x 360, 32 frames, linear, no denoiser) its
  mean is x1.0064 where every event's own is x1.0071 (under `ocean`'s x0.9830 against x0.9826), the shafts' contrast
  (the image's structure between 2 and 24 pixels) and each frame's noise within 1.5% of theirs, and 219 pixels
  flicker under DLSS against 287.
- **The body's term** (`raytracing.waterBody`, 25 m in real time, off when accumulating: the reference stays
  unbiased): where the camera's ray meets water from the air farther away than that, the light the water sends back up
  is the body's term instead of the paths through it (`WaterBodyLight`: the deep water's irradiance reflectance, Gordon's
  `0.33 b_b / (a + b_b)`, over the bed seen through 2 x 1.2 times its depth, times the irradiance of the sun across the
  surface and of the sky over it, shadowed by what lies over the water, over pi), the guides as the paths would leave
  them. It is the sea's biased term, as the radiance cache's is the indirect light's: on `coast` its sea beyond 25 m is
  0.5 - 1.3% darker by rows than the paths', and 4% darker in 1% of the image's 8 x 8 blocks, for 0.82 ms less in mode
  B (the distant sea's walks are long and their light varies little).
- **Guides**: where the camera sees water and the surface behind it carries most of the pixel's light (the share
  through, `(1 - foam)(1 - F)` times the water's transmittance, at least 0.5) the guides describe that surface: its
  normal, roughness and albedos times what reaches the camera, at its image's depth along the camera ray (its distance
  behind the water's surface over the index), moving as that image moves; elsewhere the water's surface. Debug view 29
  shows the water's transmittance from the camera to the first surface behind it, 30 which layer the guides describe
  (green the surface behind, blue the water's surface, brighter with the share through).
- **Under water** the camera's water attenuates and scatters every camera ray; the surface seen from below shows the sky
  through Snell's window (compressed into 2 x 48.8 degrees) and reflects the water below totally outside it. A white
  furnace under water is `0.18 eta^2` everywhere (radiance in a medium of index n is n^2 L in equilibrium). A known
  limit: in mode B (§8.35; 1920 x 1080 at `--render-scale 0.667`) the camera under `coast`'s sea takes 20.6 ms a frame,
  over the 16.7 of 60 frames a second (the water kernel's paths 16.5 ms, its walks' events and bounces; 28.5 with the
  sun at every event, the split and the facet weight). What would bring it under are coarser or biased: `--render-scale
  0.5` 12.8 ms, `volumeEvents=2` 18.3 ms and `maxBounces=2` 18.5, both darker (from 21.6 ms, before real time left the
  facet weight out).
- **Scenes** (a test scene, by name): `still_sea`, a calm sea over a sandy beach sloping into deep water,
  boulders, foam along the waterline (shore foam texture's alpha). The pool of this chapter's figures (`pool`: tiles in
  steps 0.25 to 4 m below clear water) was removed on 2026-12-24. Zorah's ponds stay still water (`ZorahWater`,
  rippled: below): as real water (coastal, some 10 - 20 cm over their pale stone) they showed their floors milky through
  it where the demo's ponds are dark mirrors, for 1.2 ms more a frame (trace 13.3 ms against 12.1 at 1280 x 720,
  `raster=1`); its fountains are clustered meshes, which the water's instance mask does not reach.
- **Checks**: the GPU's accumulated images against `aircli reference` on the same camera (the same code): means within
  0.1% (the pool 0.5948 against 0.5950, the still sea, both seen from under water, the white furnace 0.1784 above the
  water and 0.3007 against 0.3008 under the pool's rippled surface). A white furnace is 0.18 above the water and 0.18 x
  1.33^2 = 0.318 under it. Under the pool 5.5% is missing, none of it the water's: shading normals that are not their
  geometry's lose a little at every bounce, and light under a surface that reflects it back totally takes many (the
  tiles' and paving's normal maps about 3 points, the water's ripples 1), and the 32 bounces cut off 1.4 points; without
  textures and with `--bounces 256` the CPU reference gives 0.3176 (0.24% short). In the furnace water is grey
  (`LoadWaterMedium`: no absorption, every channel its scattering's mean): coloured, its flights are drawn by its least
  coefficient and the other channels carried by weights above 1 (1.5 an event for the sea's blue), products over a deep
  sea's long walks that spread beyond what any sample keeps: under the open sea (`ocean`, 512 frames) the furnace was
  12% short in green and 30% in blue, unbiased as it was, and a walk the generator's short cycle locked (§8.2)
  overflowed. Grey, it is 0.1748 above the open sea and 0.2994 under it in every channel, red's before, with no
  non-finite pixel. Straight-line shadow rays against blocked ones (`waterShadows=0`, unbiased): the means within 2%
  (the pool's blue 1.7% brighter, the sea's within 0.5%). Real time: through `raytracing,dlss,tonemap` after 1400
  frames, 96 frames of a still camera: the sea 1 flickering spot (7 pixels; as still water 5, 87 pixels), the pool 24
  (333 pixels, where the lane line shows through the ripples); a camera that moved for 60 frames, 40 frames after it
  stopped, against a still one there: 46.7 dB (the pool), 52.9 dB (the sea), no trails.
- **Against photographs** (chromaticity and ratios inside one image: a photograph's exposure and processing are
  unknown): over sand the still sea goes as a tropical lagoon does, the sand tinted green in the shallows, turquoise at
  1 - 2 m, teal at 2 - 4 m (0.096, 0.431, 0.473 of r + g + b; a Maldives lagoon 0.058, 0.443, 0.498), then blue; the
  open sea from above at 36 degrees (0.055, 0.235, 0.710) as a photograph of the Mediterranean (0.045, 0.242, 0.713),
  with eye adaptation 0.10 against the photograph's 0.14. The Clear preset's deep water is pure water's violet-blue
  (blue 12 times green), for pools and lakes, not the sea. The calm still sea mirrors the sky at the horizon more than a
  sea with waves (0.75 of the sky above it against 0.38).
- **Ripples** (`Material::ripples`, the glTF extra `ripples`; `renderer/shader/Ripples.hlsli`, the shaders' and the CPU
  reference's code): the small waves on water without waves of its own (a pond, a pool, a basin), any surface's level
  parts, water medium or not, made after photographs of such water (Wikimedia Commons: the Court of the Myrtles' pool in
  the Alhambra, a mirror on a still day and near its inflow on a winter one, `Courtyard of Myrtles - Alhambra (4).JPG`;
  ponds in a breeze, `Vind i vand.jpg`, `Tuuli vedessä.jpg`; a mill pond seen across, `Little Glade Mill Pond`; long
  ripples in a pond's reflections, `Pond reflections City of London Cemetery 1.jpg`). What they show: a pool's water is
  never quite still, gentle undulations of some 0.3 - 1 m (slopes of 0.005 - 0.01) bend its reflections into smooth wavy
  bands; a breeze raises ripples of a few centimetres in patches with ragged edges (cat's paws) that race across the
  water and change as they go, the water between them a mirror; from afar a patch dulls and darkens the reflection
  rather than showing grain. The field is a height field over the horizontal plane whose slopes bend the shading normal,
  the same field seen from either side: 32 of the wind's waves of 50 cm - 5 cm about its heading
  (`SceneDesc::dynamics.wind`), each at its own speed (omega^2 = g k + sigma / rho k^3: 0.87 - 0.30 m/s), wave numbers
  at even steps of log k, their slopes' variance a normal curve of log wavelength about 15 cm (0.5 wide), directions
  from a normal lobe of 30 degrees' deviation for the longest and 60 for the shortest. Where the gusts strike
  (`RipplePatch`) they rise whole from 4 m/s of wind on: three octaves of periodic gradient noise (cells of 8, 4 and 2 m
  that drift downwind at a half, three eighths and a quarter of the wind's speed, so that the patches change their shape
  as they go) and a front of gusts across the wind (43 m apart, at seven eighths of its speed), through a smooth step,
  scale them between whole and a fifth (`kRippleCalmShare`) in the lulls (a quarter of the water at gustiness 0.5,
  half at 1); in calm air a fifth is left everywhere: a pool's water never lies quite still, its reflections bent into
  gentle wobbles rather than a perfect mirror. Their root mean square slope where the gusts strike whole is the
  material's, times `raytracing.ripples` (0 stills every one, to compare).
  Whole cycles over 1024 m and 256 s, the noise's cells whole over 1024 m and its drift wrapped at 8 x 1024 m (where
  every octave's and the front's share of it is whole tiles): the render origin's moves and the clocks' wraps leave the
  water as it was. Over a hit's footprint (the camera's pixel for its first surface in real time, 1/32 of its distance
  for a path's further hits, none when accumulating) the waves shorter than it fade (a Gaussian filter's response,
  exp(-2 (F / lambda)^2)), and their slopes' variance widens the lobe by the sea's share (`seaLobe`, §8.36), within the
  textures' bounds: far water dulls its reflections where the gusts ripple it, as in the photographs, instead of
  sparkling. Each loop stops at the first wave the footprint has faded, the rest's variance taken at once (tables of
  their sums). The hybrid's rays (§8.35) take every wave's variance into the lobe at their hits (`kSurfaceHit`, as where
  the gusts strike whole: `RippleVariance`): the loops in their passes held registers whether any water rippled or not
  (the GI 0.19 ms slower, the reflections 0.25), so with `hybridIndirect=2` accumulated, the GI and reflections of
  rippled water seen through them are those of a rough surface. The clock runs in real time (the scene's time step, at
  most 50 ms a frame) and holds while accumulating; the CPU reference takes its start (`aircli reference` takes `--wind`
  for them). Zorah's ponds take 0.05, its fountains' basins 0.08 (their jets stir them). Three earlier versions missed
  the photographs: the first, led by longer waves (0.5 m - 1.5 cm, three patch waves carried at the wind's speed), drew
  a lattice of 0.3 - 0.5 m cells that slid across the pond at 0.9 m/s; the second (ripples of 30 cm - 1.2 cm, a quarter
  of them left in calm air, under patches made of six long waves) laid a uniform grain over rounded, regular patches and
  left perfect mirrors between them; the third (a swell of 2.5 m - 30 cm everywhere, a fifth of the ripples' slope, and
  ripples of 10 cm - 1.2 cm in the patches) was too fine and too coarse at once, two scales with nothing between. The
  measurements below are the third's. Measured:
  - Against the reference (a rippled pond of Zorah's water, a glTF of boxes standing in it, 480 x 270, 1024 samples a
    pixel, `--sun 35,60 --wind 4,35`): the means within 0.11%, 16 x 16 blocks within 0.08% at the median (95% within
    5.6%: the sun's caustics on the wall, fireflies in both); still water's blocks differed by 1.4% at the median (23%
    at the 95th percentile).
  - Motion (a still camera at the long pond's end, `--camera 48.5,5.6,0.5,36,4.3,1.5,60`, the editor's chain and size,
    frames 1/60 s apart, the pond's water without its lilies): the displayed pond changed by 0.96 levels a pixel from
    frame to frame and 3.8 over 8 frames (the second version 0.80 and 3.2, the first's lattice 1.88 and 9.4).
  - Sparkles (the editor's chain and size, 2794 x 1479 from half of it, a camera strafing low over Zorah's long pond,
    1.5 cm a frame, turning; transient bright dots on the pond, as for RR's hit distance in §8.5): with the scene's
    breeze 8.2 a frame (still water 12.7, the second version 10.5, the first 9.2: the calm water mirrors sharp edges
    again, the swell bends them smoothly, the far patches dull rather than break them; the rest gathers on the floating
    bowls' gold and the lilies); in calm air 14.4, still water's count (a mirror again, with a swell too long to roughen
    it: the dome's reflected ornament, the bowls' gold, the lilies; the second version, which left a quarter of its
    ripples in calm air, 7.1).
  - Cost: the editor's frame on Zorah's default view, 10.62 and 10.42 ms in runs alternating with the second version's
    10.43 and 10.56 (still water 10.36): the reflections 0.84 ms and the surfaces 0.47, both within 0.01 of it. The
    noise's three octaves cost what its six patch waves did.

### 8.38 Fog: height fog, local volumes, light shafts

`renderer::Fog` (`Fog.h`, `SceneDesc::fog`, `Scene::SetFog`) is participating media without a grid of their own: a
**height fog** (`FogLayer`: extinction `density` per metre at `height` and below, falling by e every `falloff` metres
above it), **local volumes** (`FogVolume`: boxes and ellipsoids, turned by `yaw`, their density fading in over `edge`
metres from their surface); beside them it shows the particles' **gas volumes** (§8.39), each medium with its
single-scattering `albedo` and Henyey-Greenstein
`anisotropy`. Value noise (3 octaves, `FogLookup.hlsli`) varies every medium's density between `1 - noise` and
`1 + noise` times, in patches of `noiseScale` metres that drift with the scene's wind (`Fog::drift` times its speed:
the noise is looked up at `p + drift`, where the drift is the render origin less the wind's travel, accumulated by the
path tracer in real time only, so an accumulated image stays still; it wraps at 65536 m). The scene writes the media as
a table of `gpu::FogMedium` (96 bytes, `FogShared.h`, at most `kMaxFogMedia` 24: the layer first, the volumes, the
gases, which name their density's 3D texture), relative to the render origin (`GpuScene::fogTable`; a move of the
origin rewrites it). `aircli render`: `--fog DENSITY[,HEIGHT[,FALLOFF[,ALBEDO[,ANISOTROPY[,NOISE]]]]]` (`--fog off`),
`--fog-volume X,Y,Z,SX,SY,SZ[,DENSITY[,EDGE[,box|ellipsoid[,YAW]]]]`, repeated; the editor's Fog section edits all of
it. Test scenes `forest_fog` (morning mist in the forest, the sun low behind an oak: shafts through the canopy)
and `fog_fluid` (§8.39).

`raytracing.fog` chooses how the path tracer renders it: `1` (the default) tracks it while accumulating and lights it in
froxels in real time, `2` froxels always, `3` tracked always, `0` off. The status' `fog` says which ran (`mode`, or why
not: `off: a debug view`, the white furnace, `guides=0`), the froxel grid and how many light groups lit it.

- **Tracked** (the reference; `aircli reference` renders the layer and the volumes the same way): the volume kernel
  (`AIR_PT_VOLUME`, §8.12) samples a free flight through the fog's media beside the grids' (`VolumesCollision`: delta
  tracking, each medium's collision a candidate, the nearest wins and its albedo and phase scatter) and their
  transmittance on shadow rays (`VolumesTransmittance`: ratio tracking, Russian roulette below 0.1). The volumes'
  majorant is their density times `1 + noise`; the layer's changes by six orders of magnitude over its height, so a ray
  crosses it in segments with a majorant each: rising, segments of half the falloff from its height up; sinking from
  above, of the larger of half the falloff and half its height above the layer; a rising ray stops where what it could
  still meet is below 1e-4 of optical depth, at most 64 segments. A pixel's estimate is unbiased: compare it with
  `exp(-optical depth)` (`Fog_TrackingMatchesTheTransmittance` checks both trackers against the integral through every
  kind of medium, `Fog_LayerOpticalDepthMatchesItsIntegral` the layer's closed form). It is not tracked beside the
  real-time volumes' march (`volumeMarch`, whose kernel does not track): there the froxels light it.
- **Froxels** (real time; `FroxelFog.h`, `FogTileDepth.hlsl`, `FogInject.hlsl`, `FogIntegrate.hlsl`): a grid of
  `fogTile` x `fogTile` (8) pixels by `fogSlices` (128) slices along the view depth, slice `s` beginning at
  `near (ratio^(s / slices) - 1)` with `ratio = distance / near + 1` (`fogNear` 1 m, `fogDistance` 200 m: fine near the
  camera, a slice 0.4 m deep at 10 m and 4 m at 100 m). Three passes a frame:
  - `Fog.TileDepth`: the farthest view depth of each tile's pixels (the guides' `kViewDepth`), so that
    columns stop at their surfaces.
  - `Fog.Inject`, one thread per froxel in front of its tile's surfaces: the media's density at its centre
    (all of them, with their noise and drift: no history), and their light, kept over frames in a history reprojected
    through the previous frame's camera (`fogHistory`, 16 frames; a froxel without one traces at once): each traced
    frame (one of `fogRate`, 4, frames per froxel, staggered by a hash, so that a frame traces a quarter of the grid)
    casts a ray to a point on the sun's disc (times the clouds' shadow and the transmittance of the local media towards
    the sun, marched in 8 steps a medium; the layer's own is analytic), a ray in a uniform direction of the upper
    hemisphere (the sky's openness) and a shadow ray to one of the `fogLights` (8) brightest light groups by power over
    squared distance, chosen by its contribution there, its light divided by the choice's probability. The light per
    unit of scattering is the sun's irradiance times the phase function towards the camera times its visibility and the
    layer's transmittance, plus the sky's openness times the sky's mean radiance
    (`SkyData::meanRadiance`, the table's mean over the upper hemisphere, made with it on the CPU) and the ground's
    (`fogGround`, 0.2, of the sun's and the sky's light), each by the share of its hemisphere the phase function turns
    towards the camera (`FogHemisphereShare`: looking down into fog that scatters forwards, little of the sky's light,
    0.084 of it at g = 0.7), plus the lights'. The higher orders: the sun's as octaves of its single scattering
    (Wrenninge 2013; 3 more, `FogSunScattering`), each a share `fogMultiple (0.5) albedo` of the one before, through
    half the optical depth towards the sun, with half the anisotropy and half as shadowed (light forward scattering
    carries deeper into the fog, spread wider, from around the shadows too); the sky's and the lights' as that share of
    theirs (a share that grew with the density around lit the dense fog at the ground too brightly and the thin fog over
    it too dimly). It writes in-scattered light (in exposed
    units: the frame's exposure) and extinction per froxel.
  - `Fog.Integrate`, one thread per column: front to back, each slice's light and transmittance integrated
    over its depth in closed form (`L (1 - T) / extinction`, energy conserving at any slice depth), in place.
  - `Frame.Resolve` composes the lit view, in front of each pixel's surface (`kDebugNone` alone): the colour times
    the transmittance plus the light, trilinearly from the grid; the first slice from the camera (where the trilinear
    lookup would blend with nothing) and beyond the grid's distance (the layer's analytic optical depth, with the last
    occupied slice's light per unit of extinction, kept in the `far` texture) by hand. When a column is entirely
    above the fog, `Fog.Integrate` estimates the layer's light one optical depth into it and includes the air on
    the way there. At the horizon it blends into the camera's sky. At a translucent cloud fringe, the
    real-time view samples the fog at both the cloud and the surface or sky behind it. For premultiplied
    cloud light `C`, cloud transmittance `t` and background `B`, the result is
    `T_cloud C + (1 - t) L_cloud + t (T_back B + L_back)`, where `L` and `T` are the fog's light and
    transmittance to each depth. The denoiser's half-coverage depth guide never selects the blend.
    `tools/clouds/check_height_fog.py` checks the horizon, cloud tops, gaps and new sharp edges.
  Accumulating with froxels (`fog=2`), every froxel traces every frame and its history is a running mean (65000
  frames); the last traced frame's froxels and view depth are kept (`FroxelFog::AddKept`), so that a complete
  accumulation, which traces nothing more, still shows its fog.
- **Under a denoiser** (§8.13, "Under a denoiser"): the fog lies over the surfaces like the real-time volumes, so it
  does as they do: with `transparencyGuides` the colour before it goes to `kColorBeforeTransparency` and its
  transmittance to `kSurfaceTransmittance` (scaling the volumes' march's where both are), so that the denoisers see the
  surfaces' light and add the fog's after. A scene with fog forces the guides on.
- **The sun's light on the surfaces** under the froxels: the other kernels multiply the sun's shadow rays by the
  share of it the layer lets through (`fogSunLayer`, `FogSunLayerTransmittance`): its optical depth towards the sun in
  closed form, less the part forward scattering keeps going (similarity, `sigma_t (1 - albedo g)`: what tracking finds
  as the light the paths scatter in the fog above the surface; with `exp(-sigma_t)` alone the ground under forest_fog's
  low sun got a third of the reference's warm light); the local volumes' shadows on the surfaces only show tracked, the
  gases' come with the particles' (§8.44). The rays that leave the scene (but the camera's, which the froxels cover)
  cross the layer to the sky (`FogEscape`): the sky comes through as its transmittance lets, the rest is the fog's own
  light, its single scattering (the sun's where the ray has crossed half of the layer, the sky's mean) taken as constant
  along the ray; the light scattered more than once comes with the sun's shadow rays (the similarity above: with the
  froxels' octaves here too a fogged plane's ground got 1.4 times the light tracking gives it, without them 1.03,
  `sunset --sun 16,-160 --fog 0.035,0,14,0.97,0.7,0`, the camera 0.6 m over it); the sun's disc dims as its shadow rays
  do, so that their weights agree. Without it the fog's surfaces were lit by the clear blue sky (the ground of
  forest_fog 46% too blue against tracking).
- **Against tracking** (an accumulated `fog=2` image against an accumulated `fog=3` one, the same camera): over an open
  plain (`sunset --sun 16,-160 --fog 0.035,0,14,0.97,0.7,0`, forest_fog's camera) the froxels' mean is 0.95 of
  tracking's, every eighth of the rows within -15% (at the horizon) and +18% (the nearest ground); the plain's ground
  seen from 0.6 m above it 1.03. In forest_fog the fog over the canopy agrees (the top quarter 0.99 - 1.04), the ground
  in the canopy's shade gets 35 - 57% too much: the light forward scattering carries comes along the sun's shadow rays
  (the similarity above), lit where the ground sees the sun, where tracking's comes from fog the canopy shades.
- **God rays** are the sun's visibility traced per froxel: a canopy's or a wall's shadow cuts the fog's light into
  shafts, which the anisotropy brightens towards the sun. `airShadows` (§8.9) shows the same in the clear air, where at
  short range the air is too thin to see them; in fog they are what the scene shows. Contact shadows are not needed: the
  surfaces' shadows are traced (the hybrid's sun visibility, the virtual shadow maps' traced edges, §8.34, §8.32), and
  grass, in no TLAS, marches the frame for its own (`hybridGrassShadows`).

### 8.39 Gas volumes: smoke and fog that move

A `renderer::ParticleGas` (`Particles::gases`, at most `kMaxParticleGases` 8) is a box of gas whose flow a GPU
simulation moves (`ParticleGasScene`, `ParticleGasAdvect.hlsl`, `ParticleGasStep.hlsl`): a collocated grid of
`resolution` cells along its longest side (cubic cells), velocity, density and heat, stepped by stable fluids:
semi-Lagrangian advection (the flow trilinearly; density and heat with Catmull-Rom's curvature in seven taps, held
within the eight cells around, for a linear lookup wears fine smoke away: 0.006 ms at 755 thousand cells), buoyancy
(`buoyancy` per unit of heat, `weight` per unit of density downwards: cold fog sinks and pools), drag towards the
scene's wind (`windDrag`), then what the particles brought. With `bodies` enabled, the dynamics' colliders (§8.28) sweep
out the part of the path belonging to each substep using their end velocities. Each foot drives a vertical capsule 0.85
m tall with a radius of at least 0.12 m. Moving bodies displace mist and entrain air, while resting bodies resist the
flow. A positive `vorticity` enables curl and confinement. The pressure projection uses six red-black SOR sweeps with a
warm start. Each dispatch updates one colour in place and reads the opposite colour. The divergence pass computes the
wall-adjusted diagonal once. The last advection writes the fog density directly. The floor and the cells under the
terrain (its heights, `Terrain::HeightAt`, sampled once per column) are walls; the sides and the top are open, the air
coming in clean at the wind's velocity. `initialDensity` fills a layer over the ground at the start (a third of the box
deep on average, at most 1.2 m, its top rolling over patches some 8 m across and its density varying over 3 m: a uniform
layer showed nothing of how the wind and the bodies moved it), `dissipation` and `cooling` take density and heat away. A
frame steps it by the particles' time step in steps of at most 1/30 s, at most four of them, longer ones where a frame
stands for more; its density (R16F) is a medium of the fog table (`kFogGrid`, sampled trilinearly through its 3D
texture), tracked and lit in froxels like the others, while there is something in it: a gas that is still empty costs
the fog nothing. It shades surfaces, sprites and other gases from the sun as particles do (§8.44, "Shadows"): in
`fog_fluid`, standing still and accumulated, the sunlit snow under the fog is 2% brighter than in the tracked picture,
where it was 9% before, for 0.3 ms of a frame of 5.6. A step bumps `GpuScene::gasVersion`: accumulation restarts (a gas
that stands still accumulates). Changing a gas's box starts it again; its other parameters apply from the next step.

- **What feeds it are particles** (§8.44): every living one of an emitter that names the gas (`ParticleEmitter::gas`)
  gives it `gasDensity` (extinction times volume, m2, evenly over its life; one that stays gives as much every `forever`
  seconds), `gasHeat` and `gasPush` (per second, over a cubic metre: the push takes the flow towards the particle's own
  velocity). These are amounts of the particle's, not of a cell's. `Gas.Feed` (`ParticleGasFeed.hlsli`, C++ and HLSL)
  spreads them over the cells around the way the particle went in the step under the kernel `(1 - d^2)^2`, as wide as
  the particle (between 1.5 and 16 cells), its weights made one in all over the open cells it reaches: twice through the
  cells, once for the sum. A particle has a group of threads for it, which share the rows of its cells: with one thread
  a particle, a source 5.5 cells wide took 0.51 ms, now 0.016 (RTX 5070). So the same arrives in large cells and small,
  at any frame rate and beside a wall; what lies beyond the open sides is outside. The cells add up integers (1/65536 of
  a density; six 32-bit words a cell, a transient buffer), in whatever order: each thread rounds down and hands the
  remainder on to its next cell, starting from a random one, so that the amounts are right on average and faint smoke is
  not rounded away. A slot whose particle ended keeps the age it reached until the next step, so that its last share
  arrives too. A cell's density saturates at 1: what is fed beyond that is gone. Bodies with meshes feed nothing (let an
  emitter be born at them). Density and heat are kept in 16-bit floats, rounded up or down by chance (`GasKept`): a
  store alone rounds towards 0, which took 2.2% of a gas away in a second of 144 steps and 0.75% in one of 60. Now a
  source's smoke after a second is within 0.4% of its formula at 20, 60 and 144 frames a second, in grids of 16, 64 and
  160 cells a side.
- **What it carries**: a particle of an emitter that names the gas takes the gas's velocity where it is for the air's
  motion, in the wind's place (going over into the wind's within four cells of the box's sides), with its own eddies
  on top; its drag says how closely it follows.
- **A frame**: the dynamics, the particles' births and step in the flow the last step left, `Gas.Clear` and `Gas.Feed`,
  the gas's step, then the fog reads the density. Emitters with a warm-up fill their gas in it.
- **Sleep**: a gas nothing feeds and nothing is left in takes no step. Its last advection counts its density and heat,
  its densest cell and its flow's largest difference from the wind; the counts come back with the particles' a few
  frames later (`ParticleStats::gases`, `smoke` in m2). Once less than 1/255 of optical depth is left through its box it
  is emptied (`Gas.Init`) and sleeps until something comes; one that carries particles stays awake while its flow is
  not the wind's yet or bodies may stir it. What it carries flies in the open air meanwhile.

`MakeGasSource` makes the emitter of a steady source: a sphere that adds density and heat at a rate and holds the gas at
a velocity, 160 unseen particles a second (`ParticleLook::Gas`) of a tenth of a second each. `aircli render --fluid
X,Y,Z,SX,SY,SZ[,RESOLUTION[,INITIAL]]` adds a gas and `--fluid-source X,Y,Z[,RADIUS[,RATE[,HEAT[,VX,VY,VZ]]]]` a source
to the last one; the report's `particles.gases` (per frame: cells, steps, smoke, heat) says what ran. `fog_fluid`: a
layer of ground fog in terrain_snow's valley at dawn, carried by a breeze, steam rising from a warm spring by the path
(a source with heat: it rises, cools and bends over in the breeze), the camera looking across the path into the low sun;
`--walker-path 94.34,29.83,2.06,101.38,29.83,5.86,1.4,10` walks through it. Use `--profile` to measure the sum of the
`Gas.*` scopes separately from fog lighting.

### 8.40 Animated figures

A glTF import can append skeletons, clips, skins and figures to a scene. Each figure occupies one
contiguous range of movers. Each part has a material and its own instance ID. Its mesh stores the rest
vertices, a shared index buffer and four packed joint indices and weights per vertex. Only the deformed
copies receive acceleration structures. The reference path uses `PoseFigures` on a copy to turn the
selected instant into ordinary geometry. Multiple levels of detail still use this fixed CPU path.

The game sets an absolute clip time with `Scene::SetFigureTime`, or passes the output of
`ModelTransforms` to `Scene::SetFigurePose` after blending, constraints and IK. The matrices are
copied and are in model space, before the inverse bind. Supply the figure's first mover transform in
scene coordinates to carry all parts and attachments. Setting time again returns control to the clip.
For authored root motion the clip displacement is measured from the spawn transform. A game moving the
root through physics removes the exported travel from its pose. Keep hip sway. Only the last supplied
pose before a frame enters the motion history.

`FigureScene` seeds the first TLAS from the CPU twin, so simulation rays have a valid surface before
the first frame graph. It evaluates changed rigs in independent task-system jobs. Each skin combines
the model matrices with its inverse binds. Four-weight linear blending matches the glTF reference and
handles nonuniform scale. Normals use the shared cofactor transform. The vertex layout carries position,
normal and UV. Surface shading derives its tangent frame from triangle edges and UVs at the hit.

1. After simulation rays have read the old TLAS, `Figures.Skin` reads the rest mesh, packed weights
   and two palettes from frame upload memory. It writes the current vertices and previous local
   positions. One thread owns one vertex. The first upload starts from the initial pose.
2. `Figures.Blas` makes both buffers readable, refits or rebuilds the per-part BLAS in ascending
   scratch ranges and publishes the TLAS token. The D3D12 batch uses one global UAV barrier at each
   end. The refit decision uses the largest joint displacement since the last build. Nearby figures
   get the rebuild budget first. Scene settings default to a quarter of the largest part's extent and
   60,000 triangles per frame. The regular mover TLAS pass includes the new bounds.
3. Both primary paths read the same vertex descriptor. Rest-pose meshlet bounds cannot cull an animated
   limb. At a moving hit, the triangle ID and barycentric coordinates address the same point in the
   previous positions. The previous rigid transform then puts the point in the rebased scene. A skinned
   instance uses the spare fourth component of the first normal row for the numeric descriptor index.
   The first still upload writes -1 so the rigid path takes over. The instance layout stays 160 bytes.
4. Motion invalidates static accumulation via `motionVersion`. Stable instance IDs, `version` and
   `geometryVersion` preserve temporal reuse. Probe GI omits these instances from its static voxel
   input. Frame depth still sees them. `GetFigureStats` reports pose work, geometry counts and allocations.
   Scenes with no figures create no figure buffers and record neither pass.

### 8.41 Thin glass in the hybrid frame

A single surface describes the whole sheet. The constant transmission extension from a glTF without
positive volume thickness becomes a thin sheet. The temporary CPU and GPU tag uses a negative water
index on a material outside water. The first absorption component holds fractional coverage. Call
`SetThinGlass` to validate this combination. With single-interface Fresnel reflectance R and one-way
linear RGB filter A, `PaneOptics.hlsli` sums the slab's internal round trips per channel,

    T = (1-R)^2 A / (1-R^2 A^2)
    F = R (1 + A T)

The CPU reference and the accumulated plain kernels select one of the two directions and filter
sampled light through successive sheets. They also handle partial coverage. The transmission direction
stays straight. The normal of a single surface cannot describe the separation of the two interfaces.
The material roughness is carried in the guides. The current lobe has no frosted spread.

In a lit hybrid indirect frame with guides, a full non-cutout sheet in an ordinary mesh has its own
instance mask. The primary raster skips it and the opaque path excludes this mask, so the real receiver
owns the initial visibility, history, lighting and camera motion. The raster's instance and meshlet
caches are invalidated together when entering or leaving this mode. A sheet can move or deform. Edits
that switch a material into or out of the mask require rebuilding the scene. The dynamics query sees
fixed panes and steps past movable ones. Clustered assets do not yet classify individual pane triangles.

The sun term uses a filtered ray at disc centre alongside ordinary blocker visibility over the disc.
Direct emitter samples, GI hits, continuations and cache lookups carry a filter on the segment from their
receiver. Incident light in the shared cache stays at the hit. Applying the receiver filter before storing
that light would darken it even when read from the same side of the glass. Reuse can shift a ray across a
pane edge without recomputing its tint. The hybrid single-emitter pass is used to filter direct
samples. Optional ReSTIR DI does not recompute coloured transmission for reused lights.

`Glass.Layer` runs after `Hybrid.Compose`, before fog and reconstruction. The same jittered ray
as the primary raster searches up to the opaque view depth. It multiplies the transmittances of up to
four sheets, and adds one front reflection. A miss uses the environment. A hit estimates direct sunlight,
emission and diffuse sky. It omits subsequent reflected paths, inter-sheet reflections, and rough spread.
The pass reads and modifies only its own pixel. Albedos, lobe signals and the emission guide carry
the transmission. Where reflection has greater optical weight, guides move to the front sheet, including
its previous rigid or skinned position. This decision is independent of radiance noise.
For diagnostics without display transforms use `raytracing.glassView` 1 for T, 2 for the guide layer
(green behind, red front), or 3 for the original view depth in metres. Areas outside the pane are zero.

The thin-glass tests in [IntegratorTests.cpp](../src/features/raytracing/tests/IntegratorTests.cpp)
check energy conservation and transmission against the shared BSDF. The fixtures in
[SceneFilesTests.cpp](../tests/SceneFilesTests.cpp) check geometry and moving panes, and
`Hybrid_GlassOnlyOverTheLitFrameHeadless` checks the Null-backend pass chain. These checks
do not provide a rendered motion sequence or GPU performance measurements.

### 8.42 Plants with bones: motion groups, cards and their micromaps

The forest pack (`python3 tools/air.py fetch-scenes forest_pack`, into `.deps/scenes/forest_pack`, never committed:
a content pack of 29 plant models of seven species, their textures, an 8 x 8 km terrain's maps and a configuration)
holds plants as the pack's XML plant export: materials, twig templates (`Meshes`), branch objects whose vertices name
their bone, twigs placed on bones by position, quaternion and scale, and the skeleton. `renderer::LoadPlantModel`
(`PlantModel.h`) reads one (some 100 MB of XML in 1 - 4 s) into the renderer's frame (y up; the file's z up);
`aircli plant FILE.xml` prints what it holds. `OpenForestPack` reads the configuration (camera, time of day, wind,
the terrain's maps) and the plants' categories; `AddPlantMeshes` / `AddPlantInstances` (`ForestPack.h`) put a model in
a scene at full detail, still: a mesh per twig template and per bone's branches of one material, an instance per twig
and per bone. Test scenes: `woods` (the pack's terrain from its camera), `woods_gallery` (a model of each species).

Bones (`PlantLod.h`): `AnalyzePlantBones` measures what each holds (the median distance of its branches' vertices from
its axis as its radius; its reach over its twigs and descendants) and how it moves: its largest angle grows with its
slenderness (a slender twig turns further than a trunk), its frequency with its stiffness. Motion groups: bones whose
motion nobody sees at a distance move with their parent, rigidly. `MakePlantMergeSchedule` merges them one at a time,
the merge whose frozen motion (its arc) is smallest first: a merged bone's points miss as far as the sum along the chain
of each frozen bone's largest angle times the point's distance from that bone's joint. A level of detail takes every
merge whose arc is below its motion error (`PlantLodErrors`: geometry at 1 pixel, motion at 4.5 pixels of 1440 rows at
60 degrees: motion shows less than shape); `PlantMergeSchedule::GroupRoots` replays them.
`Forest_PlantMergeArcsBoundTheFrozenMotion` poses random skeletons at their largest angles and checks that no point
moves further than its arc.

Levels (`MakePlantLods`): the model itself nearest; then up to five levels whose geometric error doubles from 4 cm,
each a mesh per motion group and material at rest, drawn from where its error and its frozen motion are a pixel and
4.5 pixels; and last three cards through the plant's vertical axis, 60 degrees apart, rigid, from where it is 32
pixels tall (a card lying across the crown, as the three axes' layout has, shaded the upright ones below it in a
band). In a level the twigs' templates are replaced by their cards (below; boxes of ten times the error), branches
thicker than the error are simplified to it bone by bone (meshoptimizer, borders free and pieces smaller than the
error pruned: the joints part by at most the error; locked borders kept a fifth more triangles, and one call over a
group's bones, separate tubes, 1.6 times as many), thinner ones become cards too. A template's cards are made once a
level and placed with every twig of it; levels share them where they come out the same.

Cards (`PlantCards.h`): over a template's triangles (or a group's thin branches, or a whole plant) a tree of oriented
boxes is split until a box is no larger than the level allows; a leaf box with few triangles keeps them, the others
get a card across each axis through their centre (a flat box only the one across its thin axis). A card is two
triangles whose opacity micromap (level 5 by default: 1024 micro-triangles) is opaque where the box's geometry covers
the card seen along its normal (seven samples a micro-triangle, error diffusion along the curve so that needles finer
than a micro-triangle keep their density), so that traversal takes the card where there are leaves and passes through
elsewhere, without an any-hit shader. A triangle counts on a card by how much it faces it: with weight |n.a| over the
sum of n.a^2 over its box's cards, at most 1 (a cell's coverage is one less the product of one less the weights over
it). A ray through a box crosses one of its cards on average, so a leaf at full weight on all three counted about half
as much again as itself: the first levels' canopies came out denser and 3 - 4% darker than the full tree's, their gaps
filled; at these weights a leaf hides, averaged over directions, what it hides itself, and exactly so seen along the
card it faces (`Forest_PlantCardsStopWhatTheLeavesStop` casts rays from 13 directions through both). A hit shows what
the card stands for, not the card: each fragment of a card triangle (16 micro-triangles by default) that covers
geometry holds two records (`gpu::PlantCardRecord`, 8 bytes: the shading normal in the card's frame, the material, the
texture coordinates), what is nearest its front side and its back side under the fragment; a sparse mask says which
fragments hold them. Every card triangle has levels of its own: the plant's bounds cards are seen from 32 pixels tall,
where fragments of the twigs' level (8 across a card) were mosaics of 4 - 5 pixels with odd colours, so theirs are a
pixel or so there (fragment level 5, micromap level 7). A plant's cards are one table (`SceneDesc::plantCards`,
`PlantCardTableWords`, a ByteAddressBuffer: per card triangle its levels and where its mask, records and micromap lie;
the masks as words, each with the count of fragments before it that hold records, so that a fragment's record is one
count of bits away), named by its card material (`Material::plantCards`), which its materials follow: a record's
material is the card material's index plus one plus the plant's. A card triangle's vertices carry
`gpu::kPlantCardMarker` in v and the card triangle in u; `LoadSurface` (`PlantCards.hlsli`) looks up the fragment hit
and shades the record from the side the ray came from: its normal (no normal map), its texture coordinates (no
footprint), its material. Card triangles link their micromaps in the scene's array (`BakeOpacityMicromaps`, every
card triangle of a table once, as baked: opaque or transparent, never unknown); where the device has none, or a pass
rasterizes them (the visibility buffer's and the shadow maps' cutout pixel shaders, with `SV_Barycentrics` in the
mesh's corner order), the table's copy of the micromaps decides (`Cutout.hlsli`), and so on the CPU (`aircli
reference`, the same code through `PlantCardLoad`).

A forest (`SceneDesc::forest`, `Forest` in `Forest.h`) holds many plants of a few models: per model its levels of
detail (its full detail first, the others each from a distance, its bounds cards marked), the radius it is drawn
within and its height, per level its parts (a mesh, a material and where it rests in the plant), per plant its place
and model. A plant's level for a camera is `ChooseForestLevel`: its model's last level whose distance, times the
plant's scale, its centre (half its model's height above its foot) lies beyond; its full detail only within
`Forest::fullDetail` (15 m: beyond, the first level's error is under 2 pixels on 1440 rows) unless its next level is its
bounds cards; none beyond its model's radius. Its parts at that level are TLAS instances in slots, InstanceID
`gpu::kInstancePlant` (bit 23) or'd with the slot, and keep no InstanceData of their own: the scene's last InstanceData
heads the forest's tables (`ForestShared.h`: plants of 16 bytes, parts of 128, slots of 8 naming a plant and a part),
and `LoadInstance` makes a plant instance's from them (`PlantInstanceData`, `PlantInstances.hlsli`: a slot given back
is hidden, as ReSTIR's samples may name it a few frames later; the grass's maps and the mirror feature read them the
same way). Its transform is `PlantInstanceRows`: the part's under the plant's turn about +y and scale, both from a hash
of where it stands (as the pack's viewer turns and scales its plants), the function the CPU and the GPU write the TLAS
instances with. The parts' meshes get their micromaps as the instances' do (`BakeOpacityMicromaps` counts both). The
render origin stays at the world's zero (the pack's terrain is 5 km across), and a forest takes no clustered meshes,
dynamics, movers (figures are movers), sea or world beside it. The raster passes do not draw it: with a forest the first
surfaces are traced (`PrimaryRaster::IsAvailable`).

Where the device has a partitioned TLAS (DXR clusters) the GPU keeps the plants (`ForestScene`, internal to the
renderer), every frame before the features, after a terrain's passes (which it runs: the terrain builds no TLAS of its
own then). Its table holds the plants by cells of 32 m, a cell's consecutively, and each cell keeps where the camera was
when its plants were last chosen and its slack: the least distance of any of them from one at which its level changes.
`Forest.Cells`, a thread per cell, lists the cells the camera has since moved as far as their slack from (no plant of
the others can have changed level); `Forest.Select`, a group per listed cell, chooses each plant's level (as
`ChooseForestLevel`), asks for the plants whose level changed, those about as far away together (`PlantRequestClass`: up
to 40, 120 and 360 m, beyond, and the plants to be drawn no more; at most 256k of each a frame, the others wait a frame)
and keeps the camera and the slack (none while a plant of the cell asks: it is chosen again next frame). While the
camera moves a cell also waits until it has moved 2% of the cell's distance (8 m at most), so that a partition's changes
come together in fewer frames: a level changes that much nearer or further, and a still camera takes every cell whose
slack it passed, so that the levels are again exactly the camera's. `Forest.Allocate`, one group of 1024 threads in
batches with a prefix sum, grants the requests, the nearest plants' first, while slots, operations (256k a frame) and
partitions last, the first that finds too few turning down itself and the rest (they ask again), takes their slots from
the head of a free list and writes their new parts' instances, the batch's together (a plant at full detail has some
1200); then, whatever the others found, it lets go of the plants to be drawn no more, which need no slot.
`Forest.Collect`, a thread per slot, gives the slots of parts no longer at their plant's level back to the list's tail
and disables their instances; `Forest.Finish` and `Forest.BuildTlas` apply the operations, which builds again only the
partitions that changed and the top level. The free list hands out the slots given back longest ago: slots given back in
a frame rest at least until the next, mostly much longer (ReSTIR's histories name surfaces by instance). Partitions: a
plant at full detail (an ash's some 1200 twigs and branches) takes one of its own from a pool; the other levels go to
their cell's in grids of 16, 64 and 128 m by the distance they are drawn from (under 150 m, under 800 m, beyond), so
that near the camera, where a plant takes most instances, the cells are small (on `woods` 33, 163 and 307 instances a
partition in use on average, 2000 at most); a partition holds 8192 instances, and a cell whose plants may ask for more,
whatever their levels, is cut into strips, each a partition with room for its own. A slot given back lies disabled, at a
point of its own far below the world, in a graveyard partition by its place in the free list (8192 a graveyard): a frame
changes only the graveyards where slots join and leave the list. The regular instances and a terrain's (written again in
the frames that build its BLAS again, in place) lie in the global partition. The CPU writes the first state, for the
description's camera, and builds the TLAS from it once. How many slots and partitions there are follows from the forest
alone (`ForestLayout.h`): the most instances the levels take for a camera anywhere over the plants, estimated within
some percent from sums over discs about it, 2 s for `woods`' 12.4 million plants. Sized by where its camera starts, as
at first, the forest lost plants where it is denser: they found no slot, or their cell's partition full, and stayed
undrawn or at the level they had. The CPU reads the counts back a few frames late: the report's `forest` (slots and
those live, plants at full detail, requests, failed, overflow, instances written, cells chosen again), and, once a frame
with a still camera changed nothing, the passes stand aside until it moves. Without a partitioned TLAS the levels chosen
for the description's camera are drawn, in a TLAS built once.

What a build costs: on an RTX 5070 a build that changes any partition took some 0.4 ms whatever it changed (2 000 or
17 000 instances written, 0.45 or 0.68 ms), little more with three times the live instances (0.38 ms with 0.64 million,
0.45 with 2.1 million), the same with 400 000 partitions more, partitions a quarter or a sixteenth as large, graveyards
an eighth as large or a third fewer slots; one that changes only the global partition 0.02 ms. Fewer partitions changed
a frame is what helps, hence the moving camera's wait above (at 0.5 m a frame 0.98 ms every frame without it, 0.81 ms
waiting 1%, 0.68 ms waiting 2%).

Layers (`Forest::layers`, `ForestNear.h`): undergrowth and the things that lie on the ground are too many to keep
(`woods`: 98 million plants of ground cover on its 25 km2, and 3 scattered things a square metre). A layer is a square
of cells, about how many plants each holds, and a function that makes a cell's plants, the same whenever it is asked and
on any thread. The cells within a layer's reach of the camera (the furthest any of its models is drawn) hold their
plants; those a cell further out are made ahead, on tasks, and a cell is given up half a cell beyond that. A frame takes
a task's plants eight frames after it began, so that what it shows does not depend on how fast the tasks ran, and waits
for any cell within the reach: a plant is there before it is near enough to be drawn, however the camera moves. A cell's
plants lie in chunks of up to 512 that stand close together, each a cell (as `Forest.Cells` has them) and a partition of
its own in the GPU's tables; `Forest.Stream` writes the plants of the chunks that take others this frame. A chunk given
up keeps its plants until they have lost their levels, as any others by requests, and takes others once the counts read
back say that the GPU has none of its own at a level. There are half as many chunks again as the cells about a camera
hold where they are fullest. The plants a forest is described with hold the layers' about the scene's camera as well
(`Forest::layerPlants`), which is what is drawn without a partitioned TLAS.

A plant is not drawn up to its model's radius but up to a share of it between 0.8 and 1, by a hash of where it stands
(`PlantRadius`): 1 - t^2 of them are left over the last fifth. Where all of them ended at the same distance, the edge of
a class ran over the ground ahead of a moving camera.

Wind (`ForestShared.h`, "The wind"; the scene's `dynamics.wind`, `aircli --wind`). A forest's model has bones
(`Forest::bones`: parent, joint, direction, largest angle, frequency and limb, `AnalyzePlantBones`'), and a part moves
with a bone (`ForestPart::bone`, none: it rests) under every bone above it that moves at its level: at full detail
every bone (a twig with the bone it grows on), at a level of motion groups its group's root under the roots of the
groups above (`ForestLevel::firstParent`: per bone the root of its parent's group, `GroupRoots` at the level's arc),
so that what a level freezes is what its motion error allows. The export cuts a trunk or a branch into bones of a
metre or two: a bone that starts at its parent's end and points the way it does goes on with its parent's limb, and a
limb bends as one. Its slenderness (its length over its first bone's thickness) gives the angle the strongest wind
turns it by (0.1 radians at 30, growing with its power 1.5; a root a third; a twig, a bone without wood of its own,
whose thickness is a guess, 0.03: its leaves flutter), which its bones share by their lengths; its stiffness gives its
frequency (a trunk of 20 m some 0.4 Hz, a branch of 3 m 0.9 Hz, a twig 2.4 Hz), and its bones sway in its phases
(`PlantBoneData::phase`). Bones that swayed alone, each in phases of its own and at a third of these angles (a pine's
trunk in segments of 1.8 m at 2.5 Hz), shivered by a fraction of a pixel; as limbs, a pine 13 m away moves its crown's
edges by 2 - 8 pixels at 960 x 540 in the pack's wind across the view (a third of its textured 24-pixel tiles 2 pixels
or more, a quarter 5 or more, against a tenth at a third of the limbs' angles). More compliant twigs would split the
first levels into four times the groups (their arcs exceed the levels' motion errors). A bone's turn about its joint
relative to the bone above it is stateless: a function of the bone, the plant (phases hashed from where it stands, the
gusts there) and the frame's wind (`gpu::PlantWindFrame`: direction, strength, the mean speed over 12 m/s,
`MakeWindData`'s gusts drifting with the air, the time, the view). Drag bends it downwind with the square of the load
(the strength times the gusts), and it sways about that at its own frequency along the wind and a little across it at
1.37 times it, never beyond its largest angle (what the motion groups take as the most a bone moves). The bones'
frequencies are whole cycles of 256 s and the time is kept below it (in double precision on the CPU), so that a float
holds the phase and the time wraps without a jump. The function is evaluated where a part's TLAS instance is written
(`Forest.Collect`, under this frame's wind and the frame before's in one walk of the bones: `PlantPartPoses`) and on
the CPU (`ForestPartPose`, the tests' twin); Collect keeps what it computed for shading (`PlantPosedRows`, per posed
slot: this frame's transform and the frame before's, which the frame keeps, for `previousToWorld`, an index of them
per slot), and `PlantInstanceData` reads them for a posed slot (flagged `kInstanceMoving` for the motion vectors)
instead of posing the part again, bone by bone, at every hit: frames in the wind 0.1 ms faster, and two runs of the
same frames agree to 51 dB, not 28. As the reference keeps off-camera plants still (their motion shows little, in
shadows, reflections and the light they pass on), the wind moves a plant only while its bounds' sphere
(`PlantPartData::sphere`, its sway included) is in the camera's view widened by 0.2 radians on every side
(`PlantWindReaches`; `MakePlantWindView`'s planes, this frame's and the frame before's, in the wind's frame), so that
a plant starts before it comes into view. While the wind blows (or blew the frame before) `Forest.Collect` writes the
live slots of a level that moves (`kForestLevelMoves`) of the plants in view where the wind has moved them, into the
PTLAS's global partition (384k a frame, any beyond resting), and those of a plant that left the view back into their
own partition, at rest. `Forest.Allocate` leaves the new instances of those levels to it, as an instance takes one
write a build, and marks their slots (`kForestSlotPending`); a slot also keeps whether its instance lies where the
wind moved it (`kForestSlotPosed`): worked out again from the view's planes in another pass or the next frame, a plant
on a plane's edge could be written twice or never. Every write of a frame lies in one array under one operation entry
(`Forest.Finish`): DXR takes at most one entry of a type a build. A build makes the top level again whatever changed
(some 0.4 ms on an RTX 5070) and the partitions only whose instances changed: posed in their cells' partitions, the
instances took the static ones there with them (on woods 0.63 ms a build against 0.47 ms in the global partition, and
before the view decided, 90 056 posed instances, 1.4 ms). On woods (1920 x 1080 at 0.667 with DLSS, one sample, the
indirect light traced) a still camera's frame takes 14.6 ms in the wind (95th percentile 15.1) against 13.3 ms in calm
air: 34 296 posed instances, the build 0.53 ms, `Forest.Collect` 0.12 ms, and the rays that meet moving plants 0.6 ms,
when their shading posed them bone by bone (before the posed rows above). A moving camera's takes 12.9 ms against 12.8
ms, the partitions being built again anyway. The limbs' motion groups (2.32 M instances against 2.18 M at a third of
the angles) cost the calm frame 0.26 ms. The passes run every frame, a still camera's too, and an accumulated image
starts again (`GpuScene::motionVersion`, not `geometryVersion`: the reuse of earlier frames follows the plants through
their motion vectors, and the hybrid's shadows keep a still camera's history). Which levels move is the scene's
choice: the reference keeps large plants near the camera moving and distant or small ones still; `woods` moves the
large class's levels drawn from within 150 m and the medium class's within 60 m (the plant itself and its first level
or two), made a mesh per motion group and material, and the shrubs' and the ground cover's within 30 m and 15 m: their
first levels start further away, so that only their full detail sways, every twig an instance written every frame (157
000 instances posed against 34 000; a still camera's frame in the wind 0.68 ms longer, 15.8 ms against 15.1:
`Forest.BuildTlas` 0.5 ms more, some 4.3 us per thousand instances written, `Forest.Collect` 0.15 ms; a moving
camera's 0.1 ms, its partitions built again anyway). The others are rigid, a mesh per material, and still. Its wind is
the pack's, 5 m/s, blowing 30 degrees from +x towards +z in gusts of 60 m; `--wind 0` stills it (references). The
report's `forest.posed` counts the instances the wind moved in a frame.

Placement (`ForestPlacement.h`) follows the pack's viewer. The terrain's maps class the ground: road and rock from the
second mask (red, green), rock where it is steeper than 60 degrees, else the vegetation's level from the density maps
(high where the large plants' is above zero, medium where the medium plants' is, low where the ground cover's is).
Large plants grow on high vegetation, medium ones on high or medium, small ones and ground cover on any. A class has
its density per hectare (the configuration's `maxPlantsPerHectare*`, the viewer's 500 / 1000 / 3000 / 20000 by
default) times the area that holds it, spread over 30 m cells by its map over that area (the viewer weights by the map
alone and loses the plants of cells that cannot hold them), each cell's count rounded at random (`floor(n + u)`), each
plant at a uniform point of its cell that holds it (20 tries), on the lowest ground under its trunk, a model of its
class picked uniformly. A cell's plants come from a random stream of its own, so a region asked for (a radius about
the camera) has exactly the plants the whole terrain has there. Float and integer arithmetic alone (no contraction:
`-ffp-contract=off`), so the hash in `Forest_PlacementIsTheSameEverywhere` holds everywhere.

`woods` loads the pack's 29 models and makes their levels in parallel, places the small, medium and large plants on
the whole terrain and makes a layer of the ground cover, and draws each within its class's radius of the camera
(ground cover 128 m, small 428 m, medium 1070 m, large everywhere; thinned out over the last fifth, as many as within
the reference's 120, 400 and 1000 m) at the level its distance takes (the levels' distances times its scale), its full
detail only within 15 m (beyond it the first level's error is under 2 pixels on 1440 rows) unless its first level is
its bounds cards. The levels the wind moves are a mesh per motion group and material (above), the others rigid, at
rest, a mesh per material (`AddPlantLodMeshes(..., firstRigid)`: per group a shrub's first level was some 400
instances). `woods_full` draws every plant within 60 m at full detail (compare the levels there), `woods_bare` is the
valley without plants, `woods_vista` looks from a slope 30 m up across the valley to the southern ridge 3 km away
(medium plants within 2.1 km). On an RTX 5070: the load takes some 50 s (the plants' models and their levels 15 s,
beside them the scattered models 10 s, then the meshes of every level 12 s and the micromaps 2 s; the plants
themselves 0.4 s); `woods` keeps 12.4 million plants (7 million small, 4.6 million medium, 0.8 million large) and
makes those of the ground cover, 98 million, and the scattered things about the camera, 0.47 million at a time. The
camera draws 2.4 million parts (37 421 parts of 17 million triangles in all), in 6.3 million slots and 139 736
partitions (939 MiB of tables; 7.0 GiB of video memory). A frame at 1920 x 1080 (`--render-scale 0.667`, dlss,
`spp=1`, `raster=0`, `hybridIndirect=1`) takes 13.0 ms with a still camera in calm air (the forest's passes stand
aside); moving 0.05, 0.5 and 3 m a frame the forest's passes take 0.73, 1.00 and 2.38 ms (the build 0.46, 0.65 and
1.77 ms, `Forest.Collect` 0.23 - 0.29 ms, the others 0.05 - 0.31 ms together; 160, 2000 and 16 000 plants change level
a frame) and the frame 12.7, 12.3 and 14.8 ms. A flight that stops holds exactly the levels of a camera that started
there (after 1.3 km 1 949 259 parts live in both). Before the cells, `Forest.Select` took 0.42 ms a frame over every
plant (12.6 million threads); 500 - 2700 of the 24 649 cells and 4665 chunks are chosen again a frame moving 0.5 - 3
m. With the levels chosen once on the CPU, in a TLAS built once, a frame took 21.2 ms with ReSTIR GI instead of
`hybridIndirect`, 12.1 without either, 12.4 with `hybridIndirect=1`; `woods_vista` 10.1 with it.

Terrain stamps: away from the camera the reference has no instances of its low vegetation; it is stamped into the
terrain's shading and height. `woods` covers its terrain (`TerrainCover`, §8.30 "Cover"; `MakeForestPackTerrain` given
the placement's maps) with a map of 2048 x 2048 texels (2.4 m each, the mean of the 4 x 4 texels of the 8192 x 8192
maps it covers): the ground cover's density where the ground holds plants as the grass's share, the second mask's rock
and road as the rock's and the sand's, the medium and large plants' density there as the share of the stands' floor
(the snow's slot), and the pack's albedo map as its colour. Its layers are the pack's terrain materials (photographs of
1024 x 1024 texels: the low vegetation in the grass's slot, the dirty ground in the soil's, the dry rock, the dry ground,
a pebbly meadow, in the scree's, the high vegetation, a forest floor, in the snow's, the dry road in the sand's; tiles
of 3 m, the rock's 6 m, the road's 4 m; their normal maps point y down the rows, as the procedural layers' do: measured
against their height maps). The ground cover's instances stand within 128 m of the camera on the same ground as beyond
them: the stamp is the same everywhere, independent of the camera, and the same in real time and accumulated (the
virtual texture's level follows a hit's footprint, so a stamp cut out by level would have differed between them). The
stamp's height is left out: under half a metre over a heightfield of a metre's spacing, smoothed over 2.4 m texels, it
is a swell of under a pixel beyond a hundred metres. The rule's grey rock on every slope past 34 degrees is gone: rock
lies where the mask puts it and past 60 degrees, and the map's colour brings the reference's lighter olive ground, its
drier patches and grey outcrops. `woods_vista`'s frame took 11.24 ms against 11.22 ms (the bake reads the cover's two
maps and the layers' 1 x 1 mips a texel; a still camera bakes nothing), `woods`' 14.18 ms calm and 15.63 ms in the
wind against 14.23 ms and 15.76 ms, moving 13.89 ms against 14.04 ms (`Terrain.Bake` 0.098 ms against 0.079 ms).
Its camera stands on one of the pack's roads, as the mask has it: a band of some 15 - 20 m, the road's material
there.

Sky and leaves: the valley takes the sky the pack's configuration describes. Its haze
(`rendering.clouds.atmosphericHaze`, 0.4: the viewer blends a surface by that strength towards a Rayleigh haze of an
optical depth of some 0.2 - 0.4 across the valley) is aerosols of half its value (`Sky::aerosolDepth` 0.2, a hazy summer
day: an optical depth of 0.37 in green over 3 km at the valley's altitude; 0.4 greyed the far ridge more than the
viewer's screenshot does), its cloud cover (`environment.cloudCover`, 0.78) cumulus between the layer's base and top
(`rendering.clouds.height` 1800 m, `thickness` 500 m), without towers, drifting with the wind at twice its speed at the
ground (§8.10). Its fog (`rendering.fog`, off in the configuration) is left out: at its density (0.0013 a metre, the
layer 250 m deep) the valley was a brown veil under the morning sun. The configuration's `leafSpecularity` (0) and
`leafSubsurfaceStrength` (0.66) are its leaves' `Material::specular` and `translucency` (`PlantLeafLook`, §8.2): the
waxy sheen that flecked the shrubs white under the low sun is gone, its light in their diffuse base. `woods_vista`'s
frame took 11.74 ms against 11.24 ms, `woods`' 14.97 ms calm, 16.49 ms in the wind and 14.74 ms moving against 14.18,
15.63 and 13.89 ms: the clouds cost 1.0 - 1.1 ms (`Clouds.March` 0.50, `Clouds.Sky` 0.37, `Clouds.Reconstruct` 0.12;
the GI's rays that leave for the sky 0.1 - 0.2 ms more), and the matte leaves saved `Indirect.Reflect` 0.5 -
0.7 ms (0.87 ms to 0.32 ms in `woods`: it traces no reflection where a surface reflects nothing). `--clouds 0` times the
valley without them.

Scatter (`ForestScatter.h`): the pack's scatter manifest (`scatter/scatter_manifest.json`: per class of ground the
models that lie on it and their weights) strews stones, pebbles, bark and dead wood, tufts and patches of grass, ferns,
nettles and sprouts over the ground, and boulders over its cliffs: layers about the camera, one for the reaches of each
factor of two, so that the cells that reach far need not hold the small things between. A model is its
file's meshes merged per material (every node's transform baked in, mirrored ones wound back) into a rigid model of the
forest drawn at one level (two levels of the same parts: the first, a plant's full detail, is never drawn, so that a
prop's parts go to its cell's partition), its meshes simplified within 0.5 mm (14.6 million triangles read, 5.1 million
kept: the patches of grass and nettles are blades of hundreds of triangles), its textures shared with the other models'
where they are the same, its foliage looking as the leaves do. The rules are the viewer's: a grid of 0.5 m with a chance
of 0.75 a place (3 props a square metre), the class's model drawn by weight, clumped by two noise fields (foliage over
12 m patches, the others over 30 m, 0.6 of the ground each); a prop within its reach, the distance where it spans 3
pixels of 1080 rows (at least 12 m, at most the configuration's `scatterRadius`, 600 m) times its ground's factor (0.7
on low and medium vegetation, 0.6 under the large plants), thinning out over its last fifth (1 - t^2); fewer on slopes
(to 0.15 of them), none where 1 - n.y passes 0.45 (57 degrees), but the cliffs' boulders (the manifest's `cliff`, drawn
three times their size) only from 0.42 on, sunk into the face by 0.35 of their bounding sphere's radius. Placed
anywhere, as at first, their 6 m boulders stood every 9 m around the camera. The others sit on the lower of the ground
at their place and the mean around it, sunk 3 cm and more with their footprint. At most about 100 000 props, the
viewer's budget: where more lie within their reach of the scene's camera, the reach is scaled for all of the forest
(`woods`: 182 000, scaled by 0.68 to some 84 000; reading and merging the models takes 8.3 s). The props cost
the frame what the camera's and the GI's rays meeting them near the camera cost: `woods`' frame took 15.59 ms calm and
16.93 ms in the wind against 14.97 ms and 16.49 ms (`PathTracer.Trace` +0.37 ms, `Indirect.Gi` +0.1 -
0.2 ms), the same with 236 000 instances (a budget of 250 000), and 1.1 GB of video memory more (their BLAS 0.47 GB,
their textures most of the rest); `woods_vista`'s camera stands above its 90 074 props: its frame took 11.55 ms
against 11.74 ms.
`Forest_Scatter*` tests check the manifest, the merge (transforms, windings, bounds, shared textures), the placement's
rules (classes, reach, fading, clumps, slopes and cliffs) and its hash.

Aggregates (the reference's far field: the plants of a region as one BLAS of three cards each, instanced once in place
of an instance per plant) were built, measured and left out: the partitioned TLAS already carries the instances the
reference aggregates (2.3 million in `woods`, its build changing only what moved), and the aggregates cost more than
they saved. With the plants of complete groups in aggregates (278 000) `woods`' frame took 14.57 ms against 14.29 ms
(all groups: 15.09 ms) and `woods_vista`'s 11.96 ms against 11.22 ms (12.31 ms); they added 131 MiB of BLAS (518 MiB),
and the TLAS's memory stayed (its tables are sized by capacity). Their code alone, with no aggregate in the scene, took
`Indirect.Reflect` from 0.82 ms to 1.12 ms: any branch more on the plant instances' path in the shared hit
shading cost the reflections' kernel its register allocation; measure a change there first.

Performance (RTX 5070; `woods` and its 2.4 million instances in real time: `raytracing,dlss,exposure,tonemap`, one
sample a pixel, the indirect light traced, `--profile`; the median of 90 frames after 30, the 95th percentile in
brackets). At 1920 x 1080 under DLSS Quality a still camera's frame takes 13.0 ms (13.9) in calm air and 14.5 ms
(15.2) in a 6 m/s wind (`--wind 6`: the TLAS build 1.1 ms more, `Forest.Collect` 0.4 ms); moving 0.05, 0.5 and 3 m a
frame 12.7 ms (13.5), 12.3 ms (13.7) and 14.8 ms (15.8), in the wind 13.6 ms (14.2), 12.6 ms (13.8) and 14.9 ms
(16.1): the GI's rays at half the rate while the camera moves (§8.35) pay for the partitions built again, but at 3 m a
frame. That the layers' plants stay with the camera, in partitions of their own, costs a still frame 0.4 ms
(`PathTracer.Trace` 4.42 -> 4.58 ms, `Indirect.Gi` 3.34 -> 3.54 ms; `woods_bare` takes 5.93 ms with and
without their code). At the maximized editor's 2576 x 1683 under render scale 0.5, in the wind: 16.9 ms (17.8) still,
15.7 ms (16.8) and 14.6 ms (15.7) moving 0.05 and 0.5 m a frame, DLSS's 3.0 ms of it at the output size. The frame
thread's work (a frame's `cpuMs` less its `cpuWaitMs`): 0.7 ms (0.8) still, 2.1 ms (2.8), 2.5 ms (3.3) and 3.5 ms
(4.6) moving 0.05, 0.5 and 3 m a frame. Faster cameras outrun the queues: at 10 m a frame (17.1 ms, the frame thread
3.6 ms) plants wait for their level until some 15 frames after a stop. A cut of a kilometre costs the frame thread 56
ms once (the terrain's cut 27 ms, 2936 chunks of the layers most of the rest) and the GPU up to 19 ms a frame; every
plant has its level 14 frames later. What brought them there: the sun alone (§8.35: the trace 6.8 -> 4.6 ms, a still
frame in calm air 14.8 -> 12.7 ms) and the terrain's kept and parallel cuts (§8.30: its CPU work 5.3 -> 0.05 ms still,
4.7 -> 1.1 ms moving; the frame thread's 6.4 -> 2.2 ms moving, with the same cut every frame).

Check a level against the full plant at its distance: `woods_lods` puts the pack's first large tree's levels each at
its distance, beside the full tree at half the first one's, at 60 degrees on 1440 rows as the errors are measured;
`woods_lods_full` has the full tree in the same places. Render both accumulated (`--features raytracing`, linear
PFMs) and compare each plant's mean (the cards must keep the light the leaves reflect and let through) and its
differences; `Forest_*` tests check the curve, the bones, the arcs, the cards' coverage and records, the levels, the
micromaps' links, the placement's rules and hash, the plants' transforms and a scene with a forest on the Null
device.

### 8.43 Running water: rivers, brooks and the lakes they pass through

A river is solved from its bed when the scene is made (`renderer/River.h`): how high the water stands and how fast it
runs everywhere, from the heights of the ground, where water comes in and how much of it. Its surface is a mesh of a
water material (§8.37), its currents a map (`renderer/FlowMap.h`) that the water's shading reads its waves and its foam
from (`Material::flow`, `SceneDesc::flows`). Nothing of it runs per frame but that shading.

- **The flow** (`SolveRiver`): the steady state of the shallow water equations (averaged over the depth, with Manning's
  friction) on a grid of heights, `RiverGrid`, of some 12 cm (`MakeRiverBed` takes the highest triangle facing up over
  each cell, so stones and piers in the bed are walls the water goes round or sills it falls over). `RiverSource`s give
  so many m^3/s, `RiverOutlet`s hold the level where the water leaves. The grid is staggered; the surface's gradient is
  taken implicitly (Casulli 1990), so a step may be as long as the current takes to cross a cell while waves run far
  faster, and the momentum is carried semi-Lagrangian. A face is as deep as the side the water comes from stands over
  the higher bed (Stelling and Duinmeijer 2003): water spills over sills, runs dry and wets its banks. A cell's water is
  a function of its level that never falls below none (Casulli 2009), so what comes in goes out to a few parts in a
  hundred however often the banks fall dry; a step's levels are found by a few rounds of Newton's, each a symmetric
  system over the wet cells solved by conjugate gradients behind a V cycle of multigrid. Only the steady flow is wanted,
  so a cell stores a share of the water its rising level takes in (a two hundredth in still water, all of it in a flow
  near its critical speed), which settles a lake in a minute of its own time instead of an hour, and the flow is found
  on cells of four times the size first, then of twice. What still sways at the end (an eddy behind a stone) is averaged
  out. Puddles that the first moments left in hollows beside the bed, joined to no source and no outlet by water, are
  taken out (`River_LeavesNoPuddlesBesideIt`).
- **The surface** (`MakeRiverMesh`): the water's levels as a sheet that reaches three cells into its banks, which cut it
  where they rise through it: the waterline is the ground's own, not the grid's.
- **The waves** (`shader/FlowWaves.hlsli`, shared by C++ and HLSL): slopes that bend the shading normal, of three kinds,
  after photographs of brooks. *Standing waves*: a current holds the waves in place whose own speed against it is its
  speed, g / k tanh(k depth) = speed^2: 5 - 25 cm long in a brook of 0.3 - 0.6 m/s, none where the flow is faster than
  any wave on it. A wave at an angle to the current meets less of it and is shorter, which weaves the lozenges of a
  riffle. They are packets of two or three crests that stay where they are while they swell and sink (sparse convolution
  noise, Lagae et al. 2009), on lattices of 10 - 80 cm by their length. *What the current carries*: the dimples of its
  eddies, noise that goes along with it for two seconds at a time, two patterns taking turns, the squares of their
  weights summing to one so that the surface never pulses. *The wind's ripples* (`Material::ripples`), which the current
  breaks up as it quickens and which are all there is on the lake. The standing waves' steepness grows with the
  current's speed and its Froude number (`MakeFlowMap`). What the pixel's footprint averages away widens the lobe
  instead, wave length by wave length (`River_StandingWavesStandAndKeepTheirSlope`), so a far river gleams as the near
  one does.
- **Foam**: made where the water loses more than half a watt per kilogram falling, carried down the current, half of it
  gone after 0.6 seconds (a brook's bubbles burst at once): the map holds its mean coverage. The shading tears it into
  flecks of 1 to 15 cm that go along with the water and cover that share of it whatever a pixel's footprint
  (`River_FoamCoversItsShare`), and shades them as the sea's (§8.36).
- **In rays** the water is as the camera sees it: `LoadSurface` and the water kernels' `LoadWaterHit` read the same map
  (what a reflection or a refracted ray meets takes the foam's mean and the waves' variance), and the CPU's reference
  compiles the same code (`Flow.hlsli`'s `FlowLoad` is its hook). The waves' clock holds while accumulating, as the
  ripples' (§8.37).
- **In a scene**: `AddRiver(scene, name, SolveRiver(desc), water)` adds the mesh, the map and an instance of a water
  material of the scene's (`MakeWaterMaterial`). A lake a river passes through is part of the same grid: there the
  current dies away by itself. What lies in the bed belongs to it as much as the ground, and a brook is made by it: the
  `landscape` scene solves its own over the bare ground first, a smooth cut of one depth throughout; fills that cut with
  gravel (`MakeGravelTextures`) where the water ran, in bars and hollows some metres long and up its sides to the
  water's edge, nowhere steeper than loose stones lie, and strews pebbles past its rim, ever fewer, so that no line
  parts it from the damp earth of its banks (`MakeSoilTextures`); solves it again over the gravel, now in pools and
  riffles; lays some hundreds of stones in that water, those it reaches dark and wet, and solves it a last time among
  them, so that it narrows, quickens and breaks between the larger ones. Of its 0.09 m^3/s, 2.4 m wide at the median,
  the slowest quarter of its length runs 0.43 m deep at a mean 0.18 m/s and the fastest 0.17 m deep at 0.74 m/s, 1.1 m/s
  where it is quickest (medians, from the scene's own map; what leaves its lower end is 0.084 m^3/s). None of what lies
  in it may be put where the bed has no ground (`kRiverWall`): a few pebbles a million kilometres up, which nobody saw,
  stretched their mesh's acceleration structure so far that the brook's view took 543 ms a frame instead of 27
  (`Validate` refuses such a mesh now).
- **Validation**: `River_ChannelRunsAtItsNormalDepth` (a straight channel against Manning's formula, what comes in goes
  out), `River_StillWaterStaysStill` (a pool over an uneven bed keeps its level and stands still),
  `River_WaterGoesRoundAStoneAndOverASill`, `River_MeshCoversTheWaterAndFacesUp`, the two above; in pictures the
  `landscape` scene's brook against photographs of brooks as shallow and as fast (§8.1).
- **Not yet**: the flow is the one it was solved for (no rising water, no gate that opens); nothing drifts on it (leaves
  and balls, §8.28, see still water); its mesh is flat between the banks, so no wave laps a stone and none has a
  silhouette; no spray where it falls; and the bed is a mesh's heights, not a streamed terrain's (§8.30).

### 8.44 Particles

One system for everything small and many: sparks, rain, snow, dust, embers, spray, flames and smoke as sprites, debris
and fallen leaves as meshes, and what feeds a gas volume (§8.39). A scene describes emitters, force fields and gases
(`SceneDesc::particles`, `renderer/Particles.h`); the GPU gives birth to the particles, moves them, lets them meet the
scene's surfaces, lights and shades them and draws them. The CPU's part of a frame does not grow with their number.
Files: `renderer/Particles.h` (the description), `renderer/ParticleFiles.h` (effects as JSON files),
`src/renderer/src/ParticleSchedule.*` (the CPU's part), `ParticleScene.*` (the frame's passes), `Bodies.*` (those with
meshes), `ParticleGasScene.*`, `shader/ParticleShared.h`, `shader/ParticleStep.hlsli` (the step, C++ and HLSL alike),
`shader/ParticleShade*.hlsli` (their shadows), `src/features/particles` (drawing the sprites). How to write an effect
and judge it: `docs/playbooks/particles.md`. Tests: `air_tests Particle`, `Bodies_`, `Gas_`.

- **Slots, not lists.** Each emitter owns a ring of slots in one pool, and the CPU counts its births but never its
  deaths: birth number n takes slot n mod capacity. What may be alive is therefore always one window of the ring, from
  the oldest birth that can still live to the newest: at most two runs of slots per emitter and frame, taken 64 to a
  group. There are no free lists and no counters to fight over, and nothing depends on the order the GPU works in: a
  particle's slot and its random numbers follow from its number alone, so a replay is the same to the bit. The price is
  the slots of those that died early (`dieOnHit`), which are stepped over until their window has passed. An emitter
  whose `parent` is another is born at that one's living particles, a fixed number of slots for each of the parent's;
  with `parentAge` only at the young ones, whose window the CPU knows as well. One born where another's particles hit
  (`hitEmitter`) has a stretch of slots for every hit there may be in a frame, so that no hit waits for a counter.
- **When a particle is born** follows from its number too: birth number n of a rate lies somewhere between n and n + 1
  over the rate, where its seed says, and the frame it falls into steps it over what is left of the frame. A stream is
  therefore the same at 24 and at 144 frames a second, without bunches where a frame took long. An effect with a warm-up
  runs through it when it appears, in steps of a thirtieth of a second.
- **The step** (`ParticleStep.hlsli`, `Particles.Update`): gravity, buoyancy that cools, drag towards the air, linear
  and squared. The air is the scene's wind (§8.28) with the eddies of its own the emitter asks for, the force fields
  (attraction, vortex, fan, blast), what the dynamics' bodies push aside, and inside a gas's box the gas's flow in the
  wind's place. Drag is solved exactly over the step for an air that stays the same meanwhile, so that a light particle
  in a strong wind takes its speed and never overshoots it. Of the wind's gusts, sprites take what goes across it and
  up, not what goes along it: those are waves that travel with the air, and what is light enough to follow them
  gathers in their fronts, so that falling snow came in sheets. `flutter` sways each particle on its own.
- **Meeting the scene** (`Particles.Collide`, emitters with `collide`): one ray along each particle's way, longer by how
  far its middle keeps from what it touches (`contact`) and bent to where it is pushed, so that it feels the ground it
  glides over. Where it meets something it goes on from there with what is left of the step, `bounce` of its speed into
  the surface turned round and `friction` of that along it gone. That speed is the one it had when it touched, not the
  one the whole step would have given it: a bounce wins no energy at any frame rate (`Particles_BouncesWinNothing`).
  What comes in slowly glides along the surface instead, and lies still once it hardly moves, for the rest of its life;
  one kept in a box around the camera falls again when it comes back on the other side. Or it sticks, or dies, and may
  give birth to others where it hit. Without ray tracing they fly through everything.
  - *The sea.* It is in the TLAS only in frames whose rays ask for its triangles (§8.36). In every frame the particles
    meet it by its fields instead, as the bodies float on it (`ParticleCollideSea.hlsl`, in scenes that have one; the
    rays go on past its triangles): the plane that touches this frame's waves where the step ends. Only what ends lower
    than the highest wave looks at them, and only what ends in the water or too near to it at the last frame's as well,
    where its step began: was it above them? What was under water then, by more than a centimetre, sinks or rises
    freely. The water moves too, so the step is taken as the water sees it: a rising wave takes what hovers in its way
    and throws back faster what falls onto it, and what glides on it goes along. What would lie on the sea or stick to
    it ends. A sea whose fields are not its whole surface (an analytic coast's, one with a mover's wake) is in every
    frame's TLAS, and the rays meet it there, as if it stood still.
- **Bodies** (`BodyScene`, `ParticleBodies.hlsl`). A particle whose look is a mesh is a body: an instance of the scene
  with a place, orientation, velocity, spin and scale. Its place, velocity and age also stand in its slot of the
  particle pool, so that emitters can be born at it or where it hits. `Plate` is the fallen leaf's step (§8.28,
  `LeafStep.hlsli`). `Chunk` is a box of its mesh's extents (`ChunkStep.hlsli`) that touches the surfaces its rays find
  with its corners: it bounces (`bounce`), slides and rolls against `friction`, comes to rest on a side, and falls
  asleep.
  - *A box's rays.* Two a frame from its middle, along its way and straight down, whose planes its corners meet. Over a
    gap narrower than itself (a joint of paving, a grate) those see past what it lies on. A box that falls, for which
    the two would be one, casts the second to under one of four sides in turn; once that finds higher ground than its
    middle, and where one that lay on something has lost it, up to four more rays look for ground under two opposite
    sides. At much the same height those hold it up. About one in eighty that come down right over a gap of a third of
    their size still falls through. Gaps in walls and ceilings are not looked for, and boxes do not meet each other.
  - *Sleep.* What lies still costs the reading of its state and of what could wake it: a collider near it, the air, a
    force field, the water's surface or flow, its ground gone. On the bed of the sea, and afloat where nothing moves the
    surface, it sleeps as on land. What sticks where it hit (`stick`) stays there.
  - *Order.* `ParticleScene` schedules the frame first. The bodies are born and stepped amid the dynamics' passes
    (`Particles.Spawn`, `Particles.Bodies`), before the TLAS is built; the sprites follow, at the bodies as they then
    are. One born this frame moves as its velocity says, not from where its slot's last body ended; one that dies is
    hidden by a mask of 0.
  - *Instances.* `Scene` appends hidden instances for each mesh emitter, those of one mesh side by side, unless
    `instanceCount` names some the description placed, as the leaves do. `Scene::TakesParticles` says whether edited
    particles fit them or the scene has to be made anew.
  - *The TLAS.* Births stretch a refitted tree far more than motion does. It is built anew after every eighth birth, in
    every frame while some may be born at hits, when many that lay take off at once (a blast: `TakeOffs`, a readback
    later), and, while a burst flies apart, each time it has flown about twice as far as at the last build, for about a
    second. With 50,000 chunks in the air (RTX 5070, 720p) this took the frame from 120 to 11 ms; their step takes
    0.13 ms.
  - *Shadows.* Chunks cast into the sun's shadow maps like balls (§8.32), leaves do not: too many pages would be drawn
    again in every frame.
  - *Glass.* Panes that move wear another TLAS mask than panes that stand still (`kInstanceMaskLoosePane`,
    `kInstanceMaskStillPane`): a body's rays meet a window, but none of the splinters of a broken one. As long as they
    met those and went on past each, 2,000 of them took 17 ms a frame.
- **Edits.** One that lays the pool out anew (an emitter comes, goes or outgrows its ring) keeps what lives, sprites and
  bodies: their slots are copied into the new pool (`ParticleSchedule::Kept`), and the warm-up of what is new passes
  them by. Which emitter of a new description goes on from which of those there were `ParticleSchedule::Match` says:
  from the one that is the same in the same place, whatever its number was; from one that `Scene::PlaceEmitter` carries,
  wherever the description has it; an edited one from that of its number, or of its name and its place. Where others
  come or go in the same edit its number does only for one of the same look in the same place: give those that are
  edited as they move names, and move them with `PlaceEmitter`. With another `seed` it is another one: a blast in the
  place of the last begins anew. A new lifetime is that of the living at once, and shots that still wait (for bodies
  whose ground streams in) go along with their emitter.
- **No order to get wrong** (`ParticleBlend.hlsli`). The sprites are not blended in the order they were drawn, nor
  sorted by their middles, which is what makes puffs of smoke pop when they change places and cards cut each other along
  hard lines. Every splat fills a range of depths: it begins at one, ends at another and holds its optical depth evenly
  in between. What a pixel sees is the integral through the medium in which they overlap: two puffs in one another mix,
  and one that moves through another does it gradually. Where a surface stands inside a splat, only the part in front of
  it counts, which is all there is to soft edges. Up to five ranges at once are exact; one more joins the one that ends
  nearest to it (`Particles_Blend*` compare it with the exact integral).
- **Drawing** (`src/features/particles`, after the denoiser and the upscaler, at the output's resolution).
  `Particles.Project` turns the living that the camera sees into splats, each at one of three levels of tiles (16, 64
  and 256 pixels wide), so that a splat is in a few tiles' lists whatever its size; what lies behind all of a tile's
  surfaces goes into none. `Particles.Bin` writes the lists. `Particles.Sort` picks a tile's splats out of them and
  sorts them by where they begin (512 at once, a crowded tile in rounds), with a bit per block of 4 x 4 pixels that a
  splat touches, and says which of the passes after it the tile needs:
  - `Particles.Soft` looks through the puffs of smoke and the wide soft discs from the nodes of a grid, and notes what
    they send and let through behind all of them and at up to ten depths, chosen so that every surface and every other
    splat of the tile lies between two near it. The nodes are two pixels apart, or four where all of a tile's puffs are
    so thin that nobody sees their folds one by one, or so wide that their folds are wider than that. Where there are
    more than three depths, every second node notes them (`DepthCells`): so much fits into every tile's own room, and no
    tile is coarser than those beside it because others were there first.
  - `Particles.Plain` takes every pixel through the discs and the streaks up to its surfaces, with the smoke between
    those notes: the edges of what stands in the smoke are as sharp as ever. `Particles.Rich` does the same where there
    are pictures, spray or flames as well. Looking ends where nothing shines through any more.
  - *Edges.* The frame they are drawn over is as sharp as the upscaler made it, but the depths that say what stands
    before them have the render resolution, with a sample somewhere else in every frame. Where the samples around a
    pixel lie on two surfaces the pixel has both, each with a share of it, and that share is gathered over the frames
    and follows the nearer surface as it moves (`Particles.Edges`): a post before a cloud of smoke would have teeth
    that change with every frame otherwise.

  Each of them holds only the looks it draws. A shader that knows them all needs so many registers, for looks its tile
  has none of, that a GPU keeps few of its threads in flight: 100,000 puffs took 10.8 ms looked through with it and
  3.4 ms with the puffs' code alone. And their loops ask for an end that is never reached (`kWalkMost`) between finding
  the next splat and looking at it: the same puffs take 1.4 ms then, and 6.3 where the loop asks first or not at all.
- **Crowds** get coarser and never break up (`ParticleCrowd.hlsli`). A part of the particles is drawn for all, each for
  its life, by its own random number; one whose turn comes or goes fades. One that is drawn hides as much as those it is
  drawn for would: it is thicker. That happens
  - *where they cost too much.* What a splat costs is counted in the smallest tiles it touches, less where a tile's hide
    each other (around the eye none does: they all begin there). `Particles.Project` sums that up, binned by what each
    costs, and `Particles.Light` thins out what costs more than `MostCost` says, so that a tile has some 256 splats on
    average (`particles.tileSplats`). The large ones go first: 20,000 puffs that all fill the frame thin out themselves
    and not the few sparks before them. Of those so faint that nobody sees one among many (less than a tenth of an
    optical depth) as many go as make the rest no longer faint (`FaintShare`), whose heaps even out as those of many seen
    through each other do.
  - *where there are too many.* No more than `particles.maxSplats` are drawn, a knob for slower GPUs. Only the emitters
    with the most are thinned out, a storm and not the camp fire in it: `Particles.Count` counts first how many of theirs
    and of the others the camera sees. Here one that is opaque already, and hides no more for being thicker, gets larger
    as well.

  `Particles.Sort` leaves out the puffs and the wide soft discs that begin behind so many others that nothing shines
  through them, of each the part in front of that place counted: a light in the middle of a dark cloud is seen as far as
  it is. Where thousands begin in one place (a burst from a point) none lies in front of another, and some hundreds show
  what all would: once a round of them is kept, a tenth of each counts at least. They are sorted a few steps apart
  (`kSplatSpread`), or a tile that sorts 512 at a time would have to choose among equals; and splats around the eye,
  which all begin before it, begin each at a place of its own. (Of more than 4,096 that begin at one depth in one tile
  some are lost.) Where the memory for the sorted splats runs out nevertheless, a tile keeps its nearest 64 of either
  kind, in room set aside for that.
- **Looks** (`ParticleLook`, `ParticleLooks.hlsli`): a soft disc, an image (a material's textures, still or a flipbook,
  with normals), a puff of smoke, a streak along the motion, spray, a tongue of flame, a mesh. A puff is a ball of
  medium whose density a volume of curled heaps carves (`Particles.Folds`, made once), looked at in three depths, a thin
  or small one, where these would not differ, in one; its creases shade themselves by the slope of the heaps towards the
  sun. Smoke that burns (`emission` on a puff) glows out of its heaps while the creases are soot already. A flame stands
  on its particle's place and reaches along its motion: a fire's emitter lies on what burns.
- **Light** (`Particles.Light`, a thread per splat; beyond `particles.lightBudget` of them they take turns): the sun
  through what stands before it and the particles that shade, one of the scene's lights drawn by its share, and the sky
  and the frame's own surfaces around it, the last two each found by a ray a frame and kept with the particle's slot.
  Of a lamp such a ray finds only what it reflects counts, for what it gives off is among the lights. A surface the
  camera does not see is taken to be lit as the particle is, so that smoke darkens little as the camera turns away from
  a bright wall.
  How much of the sun a particle sees the hybrid frame's shadow maps say (§8.34, `slots::kSunShadowAtlas`,
  `VirtualShadowBall.hlsli`): eight points in its upper half, compared at the one level whose texels are at most a
  quarter of its radius or four pixels wide, whose pages it asked for before (`VirtualShadow.MarkParticles`, §8.32). It
  is the same in every frame: nothing gathers and nothing flickers. A ray towards the sun a frame, gathered over six,
  finds it where no level has the pages yet, and in frames without such maps. Under real-time clouds (§8.19) the sun and
  the sky are what these leave of them, from their two maps (`slots::kCloudShadowMap`, `kCloudSkyMap`), which an
  accumulated image keeps for what is drawn over it once it is complete. Scattering is Henyey-Greenstein's, flattened
  with the depth the light went through (`ParticleShade`).
- **Shadows** (`ParticleEmitter::shadow`): particles put their share of the sun's light into cells that stand along its
  direction, four levels of 96 x 96 x 48 before the camera, each four times as wide as the one before
  (`Particles.Deposit`), which are summed up from the sun's side (`Particles.Transmit`). A place looks its optical depth
  up in every level, a particle being in one or shared among two. Gases are looked through on the same way: each column
  of cells marches the boxes it crosses and adds what their density takes, in a channel of its own, for the fog's
  froxels march the gases for themselves already, and what is tracked meets them on its way. Surfaces, fog and the
  particles themselves take the same lookup (`ParticleShade.hlsli`). Of very many particles a part casts the shadows of
  all, as much darker (`ParticleView::shadeShare`). The lookup slows whatever kernel it is compiled into, also where
  there is nothing to find (the plain one by 7%, water's by 6%): the hybrid frame's passes have it, and of the kernels
  that trace whole paths those for volumes, `PathTracerWater.hlsl`, which traces the references of scenes with water,
  and `PathTracerParticles.hlsl`, which runs only while there are such shadows. The others' text holds nothing of it at
  all (`AIR_PT_PARTICLE_SHADE`): a factor that was always 1 cost the sea's 15%, by the order of the variables alone.
- **Cost** (RTX 5070, 1920 x 1080 at render scale 0.667 under dlss, the hybrid frame; ms, the mean of 50 frames, in
  brackets the worst 95th percentile). The passes are all of `Particles.*` and `Gas.*`; bodies cost the frame more than
  these, in its acceleration structures and shadow maps.

  | Drawn | Passes | Frame |
  |---|---|---|
  | `particles`: standing / turning by 150 degrees/s / flying at 6 m/s | 0.7 / 0.4 / 0.7 | 6.6 / 5.5 / 6.6 (6.9) |
  | `particles_snow`, a million flakes: standing / turning / flying at 18 m/s | 1.4 / 1.5 / 1.7 | 6.5 / 7.5 / 7.2 (8.6) |
  | `particles_blast`: standing / turning | 1.1 / 0.6 | 6.5 / 5.0 (6.7) |
  | `particles` with 200 thousand streaks of rain | 1.2 | 6.9 (7.3) |
  | with 1 / 4 million specks | 2.9 / 7.0 | 8.8 / 12.9 (13.1) |
  | with 100 thousand / a million puffs of mist | 2.6 / 3.5 | 8.4 / 9.3 (9.6) |
  | with a million puffs of thick smoke | 5.6 | 11.3 (11.5) |
  | with 20 thousand puffs that each fill the frame | 3.8 | 9.6 (9.8) |
  | with 10 / 50 thousand bodies in the air | 0.8 / 0.8 | 9.1 / 11.1 (11.5) |
  | with 50 thousand bodies come down | 0.8 | 9.1 (9.5) |

  A scene without particles pays nothing (`cornell_box`: 4.55 ms, before there were any 4.59). The frame's thread
  takes 1.0 to 1.6 ms in all of these. At the size of an editor that fills a large screen (2576 x 1683 at scale
  0.5): `particles` 8.2, `particles_snow` 8.3, `particles_blast` 8.6, 100 thousand puffs 11.7.
- **Not there**: sprites light nothing around them and are not in reflections; panes and water between them and the
  camera do not colour them. Real-time water, what is seen in it or through it, and paths under ReSTIR GI do not know
  their shadows.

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
Memory (VRAM budget, process memory, allocator pools and heaps, a filterable resource table), Particles (the
scene's emitters, force fields and gases, editable while they run, and effect files to add, reload and save:
docs/playbooks/particles.md) and Log.
Command line (default features `raytracing,nrd,taa,particles,exposure,tonemap`, real time where nrd runs):
`aireditor [--scene NAME] [--features raytracing,example,tonemap] [--no-vsync] [--dlss]
[--dlss-mode auto|quality|...] [--focus WINDOW] [--lod-error PIXELS[,SHADOW[,OFFSCREEN[,MOTION]]]]
[--camera EX,EY,EZ,TX,TY,TZ[,FOV]]` (`--lod-error` for clustered meshes, §8.22; `--camera` the view the scene
opens with, as aircli's, e.g. a report's `finalCamera`); DLSS's mode is Auto unless set: by the viewport's height as
NVIDIA recommends, Quality up to 1080 lines, Balanced up to 1440, Performance above (a maximized editor on a
4K display, 2576 x 1683: Zorah's courtyard took 52.5 ms a frame in Quality, 34.4 in Performance, ReSTIR GI's
and the trace's cost following the pixels traced); `--features` replaces the feature chain, e.g. to try a
new feature or an async compute pass in the editor; `--focus "Profiler (HTML)"` selects that
window's dock tab at startup (handy for screenshots, as nothing else selects a tab without a click).

A game made of scripts (§12) may take the scene's place:
`aireditor --scripts DIR [--assets DIR] [--alias NAME=DIR]... [--play-only]`. `GameView` plays it in the viewport with a
`stage::Player` (§12.4). The Game panel pauses it, moves it on by one step and starts it anew. It shows the game's
values, its errors with their traces, what the last change of its scripts did and what a step costs. Scripts that are
saved are taken over while the game runs; where they change what there is to be seen, the scene is made again and the
game starts anew. The keyboard and a gamepad reach the game while the viewport has the focus. A game that follows the
mouse has it from a click into the picture until Escape; another one hears the clicks into its picture. Keys go by their
place, whatever the keyboard's language: `GameDevices` reads them where the window lives, and tests hand
`GameView::SetDevices` their own. With "Game's camera" off the editor's camera flies through the game, which goes on
without input. Its words are drawn over the picture, and its sounds go through `audio::Output`, which rests while the
game does. `--play-only` starts with the viewport alone, as a player would see the game; F1 brings the panels and hides
them, also for a scene without a game. `--camera` opens with the free camera there, and `--set` goes before the
parameters that the game sets.

GPU captures with PIX, through WinPixEventRuntime's `pix3.h` (cmake/AirThirdParty.cmake: `air_pix`,
linked by the D3D12 backend only; `WinPixEventRuntime.dll` is copied next to every D3D12 executable):
`aireditor --pix` loads PIX's GPU capturer (`PIXLoadLatestWinPixGpuCapturerLibrary`,
`rhi::DeviceDesc::loadPixCapturer`) before the device is created, which PIX requires to attach to a
running process: PIX's Attach then lists the editor for GPU capture. File > Capture GPU frame (PIX), or
F11, writes the next frame's capture to `out/captures/<scene>-<N>.wpix` without PIX running
(`rhi::Device::CaptureGpuFrames`, `PIXGpuCaptureNextFrames`: a frame ends at a present, so only the
editor captures this way). Command lists' events are `PIXBeginEvent`s named after the render graph's
passes, one colour per technique (the name up to its first '.'), and also mark CPU time in PIX's timing
captures. `pixtool attach` refuses such a process (it attaches only to
processes it launched); `pixtool open-capture X.wpix save-event-list events.csv` reads a capture.
Use a Release editor (no debug layer by default) for captures.

### 9.1 Shader compilation, packaging and live editing

CMake writes the configured renderer and feature shader roots, include paths and compiler
profiles to `<build>/shaders/manifest.json`. With Python 3.9 or newer, the build, editor,
validation and packaging share recursive discovery in `tools/shader_registry.py`. New files
under `src/renderer/shaders` or `src/features/<configured feature>/shaders` need no list
edit or reconfiguration. Configure again for a new feature, toolchain or build flags.
The compiler-only fallback uses CMake discovery at build time and a fixed list at runtime.

- Use one entry per `.hlsl` and put shared code in `.hlsli`. Names must be unique per
  feature and stage, even in different subdirectories. The output key stays
  `<feature>/<stem>.<stage>.dxil`. Compute, mesh and ray tracing library targets are
  inferred from `[numthreads]`, `[outputtopology]` and `[shader]`. Specify an explicit
  target such as `// air-shader-target: ps_6_6` for a pixel, vertex or amplification
  stage, an entry hidden in an include, or another shader model. Non-library entries
  use `Main`. Use separate source wrappers for explicit permutations. Compiler features
  and configured backends determine which outputs are built.
- A new file registers a loadable shader. Its pass still supplies resources and dispatch
  or draw calls. Moving, renaming or removing a file revises the inventory on successful
  compilation. Only owned outputs are retired. A failed batch leaves the old catalog and
  bytecode in place. A removal by itself leaves already created GPU objects alive.
- The build checks all outputs in the feature even when file times have been preserved.
  Set the CMake path `AIR_SHADER_CACHE_DIR` to share one object store across build trees;
  empty keeps the store at `<build>/shader-cache/v1`. The manifest carries this choice into
  hot reload and command-line checks. Tree-specific recipe indices track absolute dependency
  paths, include search layout and file contents so an edit in one checkout cannot validate
  another checkout's inputs. Shared object keys track DXC and library contents, arguments,
  backend, and expanded HLSL. Source and include paths under the configured source and SDK
  roots use root-relative names; preprocessor `#line` filenames are normalized before hashing.
  Unknown external paths remain distinct, as do ordinary strings expanded from `__FILE__`.
  On an input miss, a second lookup checks the expanded HLSL before running the optimizer.
  A third asks DXC's front end, which takes about a second, and compares the part of its code
  that the program is made of (`lean` in `tools/shader_cache.py`): a comment, or a function
  and a constant that only other shaders use, compile nothing. That code is silent about who
  may read and write a ray payload's fields, so the text of those structs counts as well, and
  about wave sizes and root signatures: a shader with an attribute that is not in `SHOWN` is
  compiled after every edit, as are SPIR-V and embedded debug information. Add an attribute
  there only with a test that its edit gives another key.
  Reverting to an earlier input can restore bytecode directly. Up to eight input records
  per recipe are retained. Checksums detect damaged objects. Bytecode and its PDB are one
  checksummed, compressed artifact, replaced atomically. Process locks guard each recipe,
  and each object from before its compile to its replacement: another tree that needs the
  same object waits for it and takes it. What took longest last time (`seconds.json` in the
  store) starts first, so that a batch does not end with one long compile alone.
  Publication rechecks inputs under a separate lock and replaces only changed files.
  Objects outlive index eviction because other trees may reference them. Remove an unused
  store while no builds or editors are using it to reclaim its space. The artifact schema
  changes the key version; existing cache objects are left unused and rebuilt once.
- With shader hot reload enabled, a background startup check catches edits made while closed.
  Background scans check times every 250 ms and content every two seconds. Saving a source
  queues a cache check after 150 ms of quiet. The current output remains active on a compiler
  error. A successful bytecode change recreates the frame runner with its current parameters.
  Persistent scene kernels also check for changed bytecode, including terrain baking, ocean
  depth and skinning. Changing a shared C++ structure still needs a host rebuild.
  Ctrl+R and Render > Recompile all in the editor force DXC. A no-op build keeps the runner.
- `python tools/air.py shaders [filter]` uses the shared store with a separate output tree
  at `<build>/shader-check`. To update the runtime shader files, build the feature's
  `air_feature_<name>_shaders` target or prepare all shaders as below.

To package shaders for an installed engine application, run
`python tools/prepare_shaders.py --build build --output build/installed/shaders --jobs 4`.
This validates all configured variants and writes `build/installed/shaders/shaders.airpack`.
The sorted index maps each key to a compressed byte range. Identical outputs share one
range. Every entry is decoded and compared before publication. Install only the resulting
`shaders` folder next to the executable. A pack-only folder needs no source tree, development
manifest, Python or DXC. Explicit `--shaders DIR` wins over the folder next to the executable.
In a mixed directory a loose file overrides its packed entry. Use the development tree
for live editing. The packer requires a separate clean destination.

For local D3D12 preparation, add `--prewarm all` to that command after
building the Release editor. The tool runs windowless processes, by default in eight batches
for all or compute. `--batch 3 --batches 8` runs one partition of the same inventory.
A process keeps each pipeline as soon as it is compiled, so that one which fails loses only what it
had not reached. Select `--batches 1` for a single process. The standalone editor also accepts `--prewarm-pipelines` with a preset or
one compute/library key, e.g. `raytracing/PathTracerWaterDefer.lib.dxil`. Use
`--warmup-batch 3 8` for one partition.

- The all preset covers the configured compute shaders and graphics recipes,
  startup ray tracing, deferred and reference water,
  volume and layered-material variants. The individual presets are `compute`, `graphics`,
  `raytracing` and `nrd`. The last prepares both denoisers using the feature itself, also
  included in all when configured. Unsupported hardware features are reported separately.
- D3D12 applications automatically record successful file-backed compute,
  graphics (including mesh) and ray tracing layouts, even on cache hits. The recorder
  merges pending entries every ten seconds and at clean exit into
  `%LOCALAPPDATA%/Airender/PSO/observed.airrecipes`. Override with `AIR_PSO_CACHE_DIR`
  or `--recipes FILE`, or use `--no-pso-capture`. Entries contain the asset keys, entry
  points and render state. Debug labels and bytecode changes do not create new identities.
  Embedded shaders without asset keys still use their feature-specific preparation.
- `python tools/prepare_shaders.py --prewarm collected` replays the recorded layouts
  against the newly verified shader pack. A specific `--recipes FILE` can also be supplied.
  The editor accepts `--prewarm-pipelines collected` directly. Missing assets are skipped
  and reported. Offline runs do not record themselves. The other presets incorporate
  applicable recorded layouts into their built-in coverage. Counts are requests and can
  overlap the built-in graphics passes. Use the device counters to distinguish memory
  hits from disk hits. Unseen custom graphics layouts and ray tracing exports require
  one successful creation in an application before replay.
- Graphics and compute states, the denoiser's with their own root signatures included, are kept on disk
  as the driver compiled them (`GetCachedBlob`, `rhi/src/PipelineStore.h`): one file per pipeline in
  `%LOCALAPPDATA%/Airender/PSO/<adapter, driver, SDK and root signature>/`, named by the hash of its
  bytecode and state and written as soon as it is compiled. A changed shader adds a file and leaves
  the others valid, a crash loses nothing that was compiled, and every program of the machine finds
  what another has compiled. At shutdown the files used longest ago leave a folder over 512 MiB, those
  of earlier drivers among them. A damaged file, or one the driver refuses, is a miss: the pipeline is
  compiled again and its file replaced. The data stays on the machine. Set `AIR_PSO_CACHE_DIR` to
  isolate a test, or `AIR_PSO_CACHE=0` to bypass the engine cache. The `PSOCache` line at exit counts
  disk hits, compiles (`misses`), what was `stored`, and the time for reading the files, for the driver to load them
  and to compile.
- A pipeline is asked for by the first frame that runs its pass, not by its feature's start: the lazy pipelines of
  `renderer/ShaderLoader.h` load the shader with the feature, answer `IsAvailable()` from that, and ask in `Get()`.
  A frame therefore pays for the kernels it runs and no others (the hybrid's own frame runs no trace kernel, §8.35),
  and turning something on in the middle of a session may wait for the driver once. The log names every pipeline that
  took it a second or more (`PSOCache`).
- They are created with `async` (`ComputePipelineDesc`, and the graphics and ray tracing ones): the handle comes at once
  and a task creates the pipeline (§2.4). A frame asks for all it needs while its graph is built, before its command
  lists wait for the first, so a first frame takes about as long as its slowest kernel. A runner's very first frame
  waits for them all before its graph takes memory: the path tracer's kernel, created after that, traced 1.4 % slower
  (cornell_box at 1080p, 9.01 ms against 8.89, whatever else was the same). The driver's refusal comes after the handle
  then: the log names it, binding the pipeline is a validation error, its draws and dispatches do nothing,
  and `IsAvailable()` is false from the lazy pipeline's next `Get()` on. A valid handle is therefore not the driver's
  answer: `Create()` is, which waits for it.
- What the GPU acts on by itself never comes from a refused pipeline: TLAS instances, the vertices of a BLAS, the
  arguments of an indirect dispatch or draw and their counts. The pipelines that write those are created together and
  waited for before their pass is added (`renderer::CreatePipelines`), and a refusal leaves out the pass and those that
  follow from it. Arguments that an upload starts at zero groups are safe without. A scene's parts ask for theirs at the
  first frame (`SceneFramePasses::AskForPipelines`, `WaitForPipelines`); where one is refused the frames go on without
  the scene's passes, over the TLAS it was loaded with: every scene's is built then, from its regular instances (the
  forest's from its plants too, a partitioned one empty). Refused dynamics or particles (§8.44) leave
  their bodies where they lie; the particles go on where the rest of the scene has none of its passes, and are drawn
  whole or not at all.
- A raytracer frame whose kernel was refused counts no samples and leaves no history; the next takes the kernel without
  the refused one's speciality. Without `PathTracer.Trace` the feature adds no passes, as one that is not in the chain.
- Ray tracing state objects can be reused across runner rebuilds on the same device.
  Direct3D has no way to serialize them. Across launches only the driver's own shader cache helps,
  which it keeps by the program's file name. A new driver or changed library may still make creation
  expensive.
  Runtime-only third-party states are populated on use.

Shader debug information (`-DAIR_SHADER_DEBUG=pdb`, the default): every shader is compiled with `-Zi
-Qstrip_debug -Fd <build>/shaders/pdb/`, its debug information and sources (with every header it
includes) in `pdb/<hash>.pdb`, named after the shader's hash; the DXIL keeps only that name (its ILDN
part, 56 bytes) and is otherwise the same as without. Hash names keep recompiles with the same command
line (hot reload, `air.py shaders`) from overwriting a PDB another binary refers to. Add
`<build>/shaders/pdb` to PIX's shader PDB search paths (Settings) for source-level shader debugging.
The content cache restores this PDB on a hit, including when only the PDB has been deleted.
A cross-checkout hit retains the producing checkout's source paths and embedded source snapshots
in its PDB. Debugging therefore shows the sources that produced the cached shader; those paths
can name another or removed checkout. Use the embedded sources rather than newer files at those
paths. So does a hit after an edit that left the program as it was: its lines are those from before the
edit. A forced compile records the current checkout's paths. Debug information and container
checksums can differ between such compiles without changing the executable shader instructions.
`embed` (`-Zi -Qembed_debug`) puts the debug information in the DXIL instead: the driver's DXIL
verifier then prints, at every pipeline creation, the scopes DXC misplaces for loops in inlined
functions (such as the ray queries' candidate loops of alpha cutouts); `off` has none. `-DAIR_SHADER_OPTIMIZE=OFF` adds `-Od`, so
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

The JSON report's frame records (`aircli render --profile --report r.json`) are as late: a record's
`gpu` times the frame its `gpu.frame` names, mostly 2 frames before the record's own `frame` (the
frames in flight; a record may also be 1 frame behind, or repeat the last timings). Join a frame's
statistics (`clusters`, `terrain`, `dynamics`, ...) with its GPU timings through `gpu.frame`.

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
- **CPU crashes** (`air/core/CrashHandler.h`, installed first thing by aircli and the editor): an unhandled
  exception, `abort()` (`AIR_CHECK`, `std::terminate`), a pure virtual call or an invalid C runtime parameter
  writes a minidump to `out/crashes/<exe>-<date>-<time>-<pid>.dmp` (every thread's stack and the memory it
  points to, the executable's globals), names it in one stderr line and ends the process with its own exit
  code, also while it exits (Windows Error Reporting writes nothing for processes started with its dialog off, as
  Git Bash starts them). Another process writes it, because a thread that stands still for the dump may hold the
  heap's or the loader's lock, for which a dump written inside would wait for ever: beside every aircli and editor
  therefore stands a second, suspended process of the same name (2 to 3 MB, no CPU), which ends with it. Open the
  dump with WinDbg (`cdbX64 -z FILE -c ".ecxr;kn"`) or Visual Studio: Release builds put a PDB next to every
  executable.

---

## 10. Building

```bash
python3 tools/air.py check                     # configure + build + every check + the change's tests
python3 tools/air.py run -- render --frames 2 --dump-commands
python3 tools/air.py build air_tests           # these targets alone, and only what changed
python3 tools/air.py build --preset release aircli   # Release, beside Debug in the same tree (Windows)
# or plain CMake:
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug && cmake --build build && ctest --test-dir build
```

**The build of the loop** (`air.py build`, and all that builds first; `tools/building.py`). An agent builds dozens of
times an hour, often beside a person at the same machine and beside other agents:

- *Only what changed.* New trees use Ninja where there is one (Visual Studio brings it; its compiler's environment is
  looked up once and kept in the tree), with Debug and Release side by side in folders, as Visual Studio has them. A
  tree made for Visual Studio stays one. `AIR_CMAKE_ARGS` holds arguments of this machine for new trees, a game's too:
  `-DAIR_DEPS_DIR=...` for one copy of the downloads, `-DAIR_SHADER_CACHE_DIR=...` for shaders compiled once. The tree
  of a worktree takes these two from the main checkout's by itself.
- *Every free core.* As many compilers as cores, fewer where the memory would not hold them, and the builds of one
  machine share them (each notes itself in `%LOCALAPPDATA%/airender-builds`; cores that the others leave idle when it
  starts are its own too). `CMAKE_BUILD_PARALLEL_LEVEL` sets the number by hand. Two builds of one tree take turns:
  they would write the same objects.
- *Not held back.* Compilers and tests are told to run at full speed: Windows holds back what it takes for background
  work, and keeps it to the slow cores (`tools/crew/cores.py`). They run at the normal priority. Below it, so that
  whoever works at the machine gets a core first, a program hardly got to start on a full machine: 13 s in the median
  instead of 0.2 to 0.6, one compilation of 66 stood for 78 s (at the normal priority none of 133 for more than 3),
  and a test of 17 s that starts compilers did not end in 330.
- *What the tests wait for is optimized in Debug too.* A few sources of arithmetic took most of the tests' time: one
  table in `Bsdf.cpp`, made anew by every process that renders, took ten seconds of each. `air_optimize_debug(TARGET
  SOURCE...)` (`cmake/AirCompileOptions.cmake`) optimizes such a source, with all checks on; `-DAIR_OPTIMIZE_DEBUG=OFF`
  leaves it out, to step through one. The engine's 840 tests are 1300 s of work with it instead of 3700, and a build of
  `air_tests` and `aircli` from nothing takes 51 s instead of 42.
- *The standard library is read once.* With Ninja and Visual C++ its headers are precompiled for all targets of the
  engine (`air_std` in `cmake/AirCompileOptions.cmake`): 60 of its sources took 113.6 s of compiling instead of
  200.0 s in Release, and 43.8 s instead of 111.8 s in Debug. The file takes 170 MB a configuration. Headers of ours
  stay out of it, or an edit of one would compile everything. A source still includes what it uses: the CI's builds
  have no precompiled header, nor has `-DAIR_PRECOMPILE_STD=OFF`.
- *Nothing waits for what it does not read.* Programs wait for the shaders when they link; no source does, so an edit
  of a header that C++ and HLSL share compiles both at once. Static libraries do not wait for each other. With Ninja
  debug information goes into the objects, or the compilers of a target would queue for its one PDB.
- *Short answers.* The first error is printed when it happens; the build goes on with what does not depend on the
  failed file, and ends with the errors of all of them, each once. The whole output is in the tree's `air-build.log`.

**How far a change reaches** decides the rest: a header that half of the engine includes costs half of a build at every
edit. `air.py impact Name.h` counts the sources and shaders behind a header and names the headers that carry it;
`--top 20` ranks headers by that reach times how often they changed lately. What to do about one: split it by who needs
what, forward declare what is only named (a reference, a pointer, a return type), move bodies into the `.cpp`. What has
been taken apart stays apart: `KEEP_APART` in `tools/impact.py` names the pairs, and `air.py check` fails when an
include joins them again. The scene's headers are the example: `Camera.h`, `SceneDesc.h` (the description), `GpuScene.h`
(what features read), `Forest.h`, `ClusterSettings.h`, and `Scene.h` for who owns or edits a scene.

What that came to (i7-13700K, Debug, `air_tests` and `aircli`, both trees in turn on a machine others worked at; medians
of seven and eight runs, headers measured once):

| Changed | Visual Studio tree, one `Scene.h` | Ninja tree, headers apart |
|---|---|---|
| nothing | 11.0 s | 4.1 s |
| one source of the renderer | 10.9 s | 4.8 s |
| `Scene.h` | 121 sources, 147 s | 52 sources, 38 s |
| `SceneDesc.h` | (in `Scene.h`) | 108 sources, 78 s |
| `GpuScene.h` | (in `Scene.h`) | 95 sources, 41 s |

| Option | Default | Description |
|---|---|---|
| `AIR_RHI_D3D12` | ON on Windows | D3D12 backend (Agility SDK and DXC are downloaded) |
| `AIR_RHI_VULKAN` | OFF | The Vulkan backend's stub, which creates no device yet (§3.2; requires the Vulkan SDK) |
| `AIR_BUILD_EDITOR` | ON | Editor UI library and tests everywhere, `aireditor.exe` with D3D12 |
| `AIR_WITH_UI` | OFF | The UI libraries (`air_imgui_core`, `air_imgui`, `air_webview2`) without the editor, for an application with a window of its own |
| `AIR_WITH_DLSS` | ON with D3D12 | `dlss` feature; the SDK is downloaded or taken from `AIR_DLSS_SDK_DIR` |
| `AIR_D3D12_PREVIEW` | ON with D3D12 | Preview Agility SDK, for DXR clustered geometry (§8.22); off: the retail SDK, without it |
| `AIR_BUILD_TESTS` | ON | Unit tests |
| `AIR_PRECOMPILE_STD` | ON with Ninja and Visual C++ | The standard library's headers precompiled once for all targets |
| `AIR_ENABLE_ASAN` / `AIR_ENABLE_TSAN` | OFF | Address / thread sanitizers |

Shaders are compiled by CMake with DXC when a GPU backend is enabled and copied next to the
executables.

---

## 11. Scripts

Files: `src/script` (the machine; on `core` alone), `src/script/library` (the framework, in Luau),
`src/script/check` (the type checker, for tools). How to write scripts: [the playbook](playbooks/scripting.md).

The rules of one game change every day and belong to that game; a mechanism changes seldom and serves every game.
So the engine keeps the mechanisms in C++, and a game's rules are scripts in the game's repository. A script calls
the engine's functions, is type checked before it runs, and is replaced while the game runs. A game compiles
nothing: the engine's own programs run it.

### 11.1 The language

Scripts are Luau 0.751 (MIT): Lua's small core with static types that are inferred, a `vector` value type that
allocates nothing, string interpolation, a compiler that inlines and unrolls, native code for x64 and arm64, and
no way out of its sandbox. What was measured before choosing it (i7-13700K, ns, one machine at one moment: only
the factors count):

| | update a vector | branchy update | allocate a table | call the engine | engine calls script |
|---|---|---|---|---|---|
| C# (CoreCLR) | 1.5 | 1.4 | 7.0 | 3.1 | 6.5 |
| Luau, native code | 20.8 | 12.0 | 39.5 | 31.8 | 31.2 |
| Luau, interpreted | 22.6 | 24.9 | 51.6 | 33.9 | 31.2 |
| LuaJIT | 14.8 | 4.9 | 61.4 | 46.1 | 19.5 |
| Lua 5.4 | 92.8 | 42.3 | 134.3 | 81.1 | 31.9 |
| Python 3 | 133.4 | 72.4 | 156.3 | 131.3 | 43.5 |
| AngelScript | 201.6 | 122.6 | 112.2 | 153.8 | 165.8 |
| QuickJS | 260.0 | 147.6 | 204.1 | 275.1 | 23.5 |

C# computes faster by an order of magnitude and brings a runtime of tens of megabytes, a collector of its own
threads, and a build. LuaJIT has no types, no sandbox and no release. For rules, which mostly ask the engine and
decide, Luau is fast enough by far: what computes over thousands of things belongs to the engine anyway.

### 11.2 The machine

`script::Vm` is one Luau state. One thread owns it; machines on different threads run side by side. An error ends
the call that met it and is reported with the calls that led there and their locals; nothing else stops. Scripts
reach what the `Api` names and nothing of the system: no files, no clock, no network, and globals are read-only,
so that no module can disturb another (and calls to library functions need no lookup). `require` and the names of
sounds and models stay below their folders (`script::IsInside`). Memory has a limit, and the collector runs in the
time a frame gives it. A call can have a limit too (`VmDesc::callLimit`): an endless loop ends as an error, in a job as
well, and with it the program (`script::Program`), which would stand still for as long at the next step. A call that
waits, for jobs or for casts, runs other tasks of the engine meanwhile (§2.2); their time does not count.
The same calls give the same results, natively or interpreted.

A module that starts with `--!native` becomes machine code. It pays where a loop computes with numbers; a loop
that walks tables gains little, and machine code takes some 17 times the memory of bytecode.

### 11.3 Binding the engine

One line registers a C++ function, and gives it its type and its description:

```cpp
api.Module("air.physics", "Rigid bodies and what they meet.")
    .Function<&CastRay>("castRay", "origin, direction, reach", "The nearest body a ray meets ...");
```

Templates convert the parameters and results (`Type.h`), name their Luau types and write the declaration that the
checker and code editors read (`Api::WriteDefinitions`), so the three cannot disagree. A parameter that is a
non-const reference is a *service*: the object the host gave the machine, which scripts do not see. That is how
one set of functions works on the world of whichever game calls them, and no global state exists. Handles
(`Body`, `Visual`) are values with a kind and a generation: a stale one, or one of another kind, is an error at
the line that used it and never memory of somebody else. So is a number that is none, or a vector with an infinite
part: `vector.normalize(vector.zero)` stops where it is handed over, not in the physics a second later.

Numbers have limits: `Field("mass", &BodySetup::mass, "kg", kMassLimits)` in a record, `Within(kForceLimits, force, "the
force")` for a parameter. They are not a game's rules but what the engine can compute with, and they are said once: the
reading checks them, and the definitions name them after the description. What only the whole shows (a hull whose points
lie in one plane, a body whose size and density make a mass beyond 32 bits) the physics refuses, and the error says why.

Vectors, numbers, handles and enum names cross without an allocation; a record is a table each time. Functions
that are called often return several values rather than a record.

### 11.4 Modules and hot reload

A module is a file that runs once and returns a value; `require` finds it by a path or an alias and works only
while a module loads, so the graph of modules is known. When files change, the changed ones and all that lead to
them run again beside the old ones, and take their place only if every one of them worked: a mistake leaves the
running code as it is and is reported. A file that nothing requires any more is forgotten. Compiling happens on a
background task.

This is why code and state are apart. `script::Program` holds the state that `start` returned and hands it to
every call; modules return read-only values, and the checker warns about state in a module's locals. New code goes
on with the old state. Only a task that waits (§11.5) ends with the code it was started with; a job that it starts is
named by its module and runs the code of now.

### 11.5 The framework

`@air/world` is where a game's state lives. An entity is a plain table of components. A system is a table with a
name, the components it works on, and functions for steps, pictures and events; it gets the list of the entities
that have them all. What is spawned, changed, removed or emitted while a system runs takes effect when it is done,
in the order it happened, so no list changes under a loop and no system sees half of another's work. A component
may stand for something of the engine (`@air/components`: a body, a picture, a sound), which goes when the entity
does. `@air/tasks` lets a rule wait in simulation time (`task:wait(2)`), also for work on another core
(`task:run(job, input, 0.25)`), `@air/random` gives reproducible numbers, `@air/test` says what a test expects. The
library is embedded in the program that runs it (`air_embed_scripts`, `Api::AddLibrary`) and is Luau as a game's own:
readable, checked and tested the same way.

### 11.6 Threads

The rules of a game run on one thread, as one task: they decide about one shared state, and in an order. Heavy
work under them is parallel in the engine, where it is safe: a physics step, `air.physics.castRays`, the renderer.
A computation of the game's own goes to every core as a job: `air.jobs.map(score, enemies)` runs a script function
over many inputs, `air.jobs.start` one in the background. Each thread borrows a machine from a pool, made from the
bytecode the program runs; inputs and results are copied. Nothing is shared, so there is nothing to lock, and no
result depends on which thread did what: a job draws its random numbers from the game's seed and its own number, and
nothing says whether one is done, since that differs between machines. A game that must not wait gives a job a time
(`task:run(job, input, 0.25)`): its result is taken at that moment of the simulation, on every machine. Everything
goes through the engine's one scheduler (§2): scripts create no threads and cannot block one, because a waiting
`finish` helps with other tasks.

| Object | Rule |
|---|---|
| `script::Api` | Filled by one thread before the first machine, then read by any |
| `script::Vm`, `Modules`, `Program`, `gameplay::Session` | One thread at a time: whoever runs the step |
| `script::Source` | Any thread |
| `script::Jobs` | Called by its program's thread; the jobs run on any |
| `script::CheckScripts`, `RunTests` | Any thread; files are tested side by side, a machine each |

### 11.7 Checking and testing

`air_script_check` runs Luau's type checker over a game and the library with the engine's definitions: a misspelt
field, a wrong argument or a nil that nobody looked at is found without running anything, in a tenth of a second
for a small game. It adds what the language's checker lets pass and a game suffers from: fields a table's type does
not have, constants of the wrong type inside optional tables, writes to globals, state that a reload would lose.
JSON files are typed by their content, so a renamed number in the design data is an error in the script that reads
it. Tests (`*.test.luau`) run each in a machine of its own.

Nothing a script does may end the program. The storm (`tests/gameplay/storm`) holds the engine to that: it reads the
definitions and calls every function in them at random, with numbers no game would use, with things that are gone and
with values of other types, while the game steps and sounds. A new function is in it without a word.

### 11.8 What it costs

`aircli script bench` measures the machine, `aircli script bench DIR` a game's steps, both interpreted and as
machine code (i7-13700K, Release, ns; twice that beside work that fills the machine):

| | interpreted | native |
|---|---|---|
| move one of 10,000 entities in a system | 14 | 8 |
| spawn and remove an entity | 140 | 108 |
| allocate a table of three fields | 30 | 25 |
| add up a square root | 4.7 | 1.5 |
| the same as jobs on all cores | 0.4 | 0.1 |
| ask the engine for a body's position | 20 | 20 |
| cast a ray | 172 | 164 |
| call a script function from the engine | 51 | 52 |

`aircli script bench DIR` also names the functions of the game that take the time (`Vm::StartProfile`). The machine stops
at every call, return and turn of a loop; there the profile reads the processor's counter, and every 10 us or so, at
random, it gives the time that passed to the calls it finds. What the stops cost is measured first and taken off.
Without a profile none of this is there.

So a step that moves ten thousand entities in scripts takes 0.14 ms of the 16 ms a frame has, beside the rendering
(§12.1). Entities that follow a body cost scripts nothing at all: the stage reads the body (§12.3).

---

## 12. A Game Made of Scripts

Files: `src/gameplay` (the session and the functions scripts call; on `core`, `script`, `physics` and `audio`),
`src/gameplay/library` (`@air/game`, `@air/components`, `@air/play`), `src/gameplay/tool` (`aircli script`),
`src/stage` (a game on the screen; on `gameplay` and the renderer).

### 12.1 The session

`gameplay::Session` runs a game without a window: scripts, physics, sounds and input move on together in fixed
steps of 1/60 s. A step reads the input, calls the scripts, moves the physics, and tells the scripts what touched.
`Advance(seconds, input)` runs the steps that are due, at most six, and then the scripts' `frame` for what is only
to be seen. The picture lies between the last two steps, so motion is smooth at any rate and rules never see it.

The same scripts, seed and input give the same game bit by bit (`Session::GetHash`): tests, plays and replays rely
on it. A program that renders runs the steps as a task beside the rendering of the picture before (§12.4).

### 12.2 What scripts call

| Module | Offers |
|---|---|
| `air.physics` | bodies, forces, rays and shapes cast, overlaps; `castRays` on all cores |
| `air.character` | people on foot: steer, jump, what they stand on, who ran into them |
| `air.rotation` | rotations as vectors: apply, combine, look at |
| `air.scene` | models shown, moved, hidden, following a body; the camera, words, the sky, the renderer's parameters |
| `air.audio` | sounds at a place, with a body or everywhere; volumes, echoes |
| `air.input` | the actions a game named: value, vector, held, pressed, released |
| `air.jobs`, `air.json`, `air.log`, `air.debug` | jobs, data as text, lines in the log, hashes and guarded calls |
| `air.testing` | for tests: a world of their own, moved on by hand |

`main.luau` returns what `Game.define` makes: the controls (which keys and sticks make which action), the scene
(which models may be shown, how many at a time), the systems, the start, and the values that tests see. A game that
needs a function of its own in C++ registers it beside these (`gameplay::AddModules`, `SessionDesc::api`) and hands
the same `Api` to the tool library `air_gameplay_tool`, so that its checks and tests know it too.

### 12.3 Input, stage and sounds are data

Rules ask for actions and never for a key; they show models and never touch a renderer; they play sounds that end by
the game's time. `Controls`, `Stage` and `Sounds` hold these as data that a host may use or leave alone. So a test, a
server and a player's machine run the same code, and a play gives the actions a player would.

A visual that follows a body is read from the physics when a picture is taken (`Stage::Capture`): thousands of
falling things cost the scripts nothing. The room for all things of a model is made when the scene is, so showing one
allocates nothing.

### 12.4 On the screen

`stage::StageScene` makes a renderer's scene of what a game wants to be seen: the level, a file or a scene that the
program makes by its name, then an instance for every mesh of every thing that may be shown, all hidden. These are the
scene's movers (§8.28), so showing, moving and hiding a thing writes its record and nothing else. Without a level the
things stand under a clear day. A thing may be a file of several meshes and materials; it is no light and no water, and
a figure stands as it was modelled, for scripts play no clips yet.

The level is solid as it is drawn: a shape for each mesh, shared by its instances, and height fields for a terrain.
Water and plants give way, and clustered meshes (§8.22) are not solid yet, which the log says. A session asks for
these bodies through `SessionDesc::level`. The game on the screen has those of its scene; a play, a test or a server,
which draws nothing, reads the same level with `stage::LoadLevels`, as `aircli script` does. So all of them run in the
same world and end with the same hash.

`stage::Player` runs the two side by side. Its `Update`, once a picture, waits for the steps that ran beside the last
one, takes what is to be seen of them, and starts the next as a task:

```
frame's thread | take what steps n - 1 made, start steps n | build and record picture n ...
a worker       |                                           | steps n ...
```

The game costs the frame's thread only what it shows, and what is seen is one picture old. It never shows less than the
whole of a step, and the same input makes the same game as without a renderer. Values, words, timings and errors are
copied out at the same moment, so that no window waits for the game. Between two `Update` the session belongs to the
task: `Wait` hands it to whoever must ask it something.

A thing that is shown, hidden or put somewhere at once has no motion there: `Picture::Thing::jumps` tells such a change
from a movement, and the denoisers find no trail to follow. A camera that cuts (`renderer::Camera::cuts`) starts their
histories anew. A host that moves the camera itself (`View::cameraFree`) gets its exposure from the game's sky all the
same, and asks `GetExposure` for it where it puts a camera back. The sky is changed when a game says something new of it,
and is rebuilt beside the frames. The renderer's parameters that a game names are set when they change, and have their
old values again when it names them no longer or is left. Those that the host has set itself (`PlayerDesc::kept`) stay as
they are.

Changed scripts are taken over while the game runs, or while it is paused. Another sky and other parameters go into the
scene that is there. Anything else in `scene` needs a new one: the game stands still, and `NeedsLoad` tells the host, as
it does when scripts that could not be loaded are mended. An error is kept once, with its trace, until the scripts that
made it are gone.

A thing costs the frame's thread something when it changes. Of 10,000 things (Release, RTX 5070, D3D12, 1280 x 720, a
hybrid frame of 1.8 ms) those that rest cost 0.05 ms together, 100 that move 0.07 ms, and all of them 0.85 ms: 0.5 to
take their places over and 0.35 to write them for the GPU, whose frame takes as long either way.

`aircli render --scripts DIR --play FILE` renders a game with the input of a play, or with none. A frame moves it on by
`--sim-step`, and every step has the play's input for it, however long a frame is. So the report's `game` ends with the
values and the hash that `aircli script play` finds without a renderer. Pictures need `--backend d3d12`, as with any
scene.

### 12.5 Plays and tools

A play (`gameplay::RunPlay`) is a test as data: what the player does from second to second, and what must hold of
the game's values at a time, by a time or always. Designers and testers write them without programming, and a
number tried in the design data shows at once which of them it breaks. `aircli script` checks, tests, plays,
measures and packs a game ([playbook](playbooks/scripting.md)); the game template's `tools/project.py` wraps it.
A pack is one file of bytecode and data (`script::WritePack`, `OpenPack`) for a game that ships.

---

## 13. Next Steps

1. Vulkan backend (ray tracing pipeline, bindless descriptor buffers).
2. Environment map importance sampling.
3. Low-discrepancy sampling (Sobol / blue noise) and adaptive sampling.
4. Offline mode: batched dispatches, tiling for huge resolutions, image sequence output.
