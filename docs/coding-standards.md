# Airender Coding Standards

The standards are enforced by tools rather than memory: code conforms when
`python3 tools/air.py check` passes.

| Area | Tool | Configuration |
|---|---|---|
| Formatting | clang-format 18 | `.clang-format` |
| Naming, common bugs, concurrency, performance | clang-tidy 18 | `.clang-tidy` (bug patterns and naming are errors) |
| Module layering | `tools/air.py layers` | `LAYERS` table in the script |
| Where files belong | `tools/air.py layout` | `docs/repository-layout.md`; the tables of `tools/layout.py` |
| Editors | EditorConfig | `.editorconfig` |
| Behaviour | Unit tests + golden snapshots | `tests/`, `src/features/*/tests/`, `tests/golden/` |

### Layout

- The opening brace of every multi-line block goes on its own line, aligned with the statement it
  belongs to (Allman): functions, classes/structs/enums, namespaces, `if`/`else`/`for`/`while`/
  `switch`/`case` blocks and multi-line lambda bodies. `} else {` is three lines.
- One-line inline functions and one-line lambdas stay on one line (`bool IsValid() const { return
  mIndex != 0; }`); braced initializers are not blocks (`Desc{.width = 8}` stays as is).
- C++ is laid out by clang-format 18 (`BreakBeforeBraces: Allman`). clang-format cannot parse HLSL,
  so `.hlsl`/`.hlsli` brace placement is checked and fixed by `tools/air.py format` itself, which
  touches nothing else in shader files.
- Never hand-format around the tools: run `python3 tools/air.py format` and commit the result.

## 1. Modules and dependencies (low coupling)

Which folder a file belongs in: [repository-layout.md](repository-layout.md).

```
core  ←  rhi  ←  rdg  ←  renderer  ←  features/<name>      apps / tests may depend on anything
                                   ←  scenes               (for apps and tests alone)
core  ←  physics, audio, script  ←  gameplay  ←  stage     (stage: also on the renderer)
```

- A module may only include modules to its left (lower layers); `tools/air.py layers` checks every
  `#include "air/..."`.
- **Features never depend on each other**: `features/a` must not include `features/b`. Move shared
  code down into `renderer`.
- One CMake library per module, linking only its direct dependencies. Feature libraries are created
  by `air_add_feature()` and link only `air_renderer`.
- Public headers go in `include/air/<module>/`, implementation in `src/`; implementation details
  (e.g. backend classes) stay in `.cpp` files inside an anonymous namespace.
- Headers include only what their interface needs; everything else is included in the `.cpp`. A type that is
  only named (a reference, a pointer, a return type) is forward declared.
- What a header reaches is compiled again at every edit of it: ask `tools/air.py impact Name.h` before adding
  to a widely included one, and include the narrow header of a family (`Camera.h`, `GpuScene.h`,
  `SceneDesc.h` rather than `Scene.h`). Headers once taken apart are held apart by `KEEP_APART`
  (`tools/impact.py`), which `air.py check` tests.

- What belongs to one game is a script in that game's repository; what any game may want is C++ here, with a function for
  scripts where rules need it ([playbooks/scripting.md](playbooks/scripting.md)). The library that scripts require as
  `@air/...` is Luau in `src/script/library` and `src/gameplay/library`: `--!strict`, a comment at the top of a file that
  says what it is for with an example, `camelCase` names, `kName` for constants, `_name` for what callers leave alone.

## 2. Extension points

| Goal | How | Core code changes? |
|---|---|---|
| New rendering algorithm / effect | `python3 tools/air.py new-feature <name>`, implement `RenderFeature` | No |
| New tunable parameter | `mParameters.Add(...)` in the feature constructor; `--set <feature>.<param>=v` on the CLI | No |
| New function for scripts | A C++ function and its line in `src/gameplay/src/Bind*.cpp` | No |
| New RHI backend | Implement `rhi::Device` in `src/rhi/src/<backend>/`, add a case to `CreateDevice()` | Factory function only |
| New resource format / state | Add the enum value in `RHITypes.h` and update its `ToString` | Yes (RHI vocabulary) |

## 3. Naming

| Kind | Rule | Example |
|---|---|---|
| Types (class/struct/enum) | `PascalCase` | `RenderGraph`, `TextureDesc` |
| Functions, methods | `PascalCase` | `AddPass()`, `GetStats()` |
| Locals, parameters | `camelCase` | `passIndex`, `heapSize` |
| Private/protected members | `m` + `PascalCase` | `mDevice`, `mPasses` |
| Public struct fields | `camelCase` | `desc.debugName` |
| `constexpr` constants | `k` + `PascalCase` | `kMinBlockSize` |
| Enum values | `PascalCase`; texture formats keep DXGI spelling | `Access::UAVCompute`, `Format::RGBA16_FLOAT` |
| Namespaces | lower case | `air::rdg` |
| Feature names | `lower_snake_case` (also the directory and CLI name) | `raytracing`, `soft_shadows` |
| Files | Named after the main type | `RenderGraph.h / RenderGraph.cpp` |

Debug names (`debugName`, pass names) use the `Feature.Thing` form, e.g.
`Frame.Accumulation`, so they are easy to find in command streams and in PIX / RenderDoc.

## 4. Ownership and lifetime

- GPU resources are handles (`TextureHandle`, ...); whoever creates one destroys it. `Destroy*` is
  deferred and may be called while the GPU still uses the resource.
- CPU objects with a single owner use `std::unique_ptr`; no raw `new/delete` (low-level
  allocators excepted).
- Transient resources belong to the render graph; never keep a `TextureRef` outside a pass. Use
  `ImportTexture` / `ExtractTexture` for data that crosses frames.
- Non-copyable classes explicitly `= delete` their copy constructor and assignment.
- Code that runs every frame does not allocate when it can avoid it (`docs/architecture.md` §4.7): one
  frame's data goes into the render graph (its arena holds the execute lambdas and the descriptions
  passed as temporaries) or a `LinearAllocator`; lists a feature keeps from frame to frame are members
  that `clear()` (assigning `{}` frees their memory); text is formatted only when it is captured. A
  steady frame's `cpuMemory.allocations` in the report shows the result; `aircli render --alloc-sites`
  where it comes from.

## 5. Thread safety

See `docs/architecture.md` §2.6 (the contract) and §2.3 (the rules that keep threads apart).
Additional rules:

- No new locks on a path that runs per frame, per pass or per command. Give the state one owner
  instead (a thread, a `Pipe`, the holder of an index), hand results over by a task's completion or a
  `TaskInbox`, accumulate per thread with `ParallelForWithContext`, publish lazily made values with one
  compare-exchange. The building blocks are in `air/core/TaskSystem.h` and `air/core/LockFree.h`.
- When a lock is unavoidable (a cold path: resource creation, diagnostics, I/O), keep the mutex next
  to the data it protects, comment it with "guards ...", and add it to the table of remaining locks
  in `docs/architecture.md` §2.6 with the reason.
- Never create threads: launch tasks (`TaskSystem::Current()` when no scheduler was handed in). Work
  nobody waits for this frame is `TaskPriority::Background`; work the frame waits for is `High`.
- Pass execute lambdas capture by value only; never capture `this` to read members that change.
- After changing concurrent code in core / rhi / rdg, run `python3 tools/air.py test --preset tsan`
  (Linux CI runs it) and `aircli tasks-bench` before and after a scheduler change.

## 6. Error handling

- Invariants whose violation would corrupt GPU state use `AIR_CHECK(cond, "fmt", args...)`, which
  is always enabled; messages name the pass / resource involved.
- Debug-only checks use `AIR_DCHECK`.
- Recoverable failures (missing files, invalid parameters, out of memory) return `bool` /
  `std::optional` / an invalid handle and explain why with `AIR_LOG(Error, ...)`.
- No exceptions on the rendering path; the task system catches and logs exceptions thrown by tasks.

## 7. Testing

- Every new feature has at least one Null backend test asserting that `validationErrors` is empty
  (use `Headless` from `tests/TestHelpers.h`).
- Changing pass order, barriers, culling or aliasing makes the golden snapshots fail: once the
  change is confirmed as intended, run `python3 tools/air.py golden-update` and review the
  `tests/golden/` diff in the PR.
- Tests must not depend on timing, thread scheduling, or randomness other than fixed seeds.
- A pass that reads a history, a cache or a denoiser is tested with a camera that moves fast, beside a still one: on
  the Null backend frames whose camera turns by tens of degrees each, on the GPU `tools/lighting/check_fast_camera.py`
  (docs/playbooks/rendering.md). What only a fast camera shows passed every test with a still or a slow one.
- `air_tests [NAME]` runs tests whose names contain the case-sensitive substring `NAME`.
  Add `--suite PREFIX` to select names beginning with a case-sensitive prefix; repeat it to select
  any of several prefixes. The substring and suite filters narrow each other.
- `air_tests --list` prints one matching test name per line without running tests or printing a summary.
  It accepts the same filters as a test run. No matches prints a diagnostic and exits 1 in either mode.
- `--shard I/N` selects one of `N` shards, numbered from 1 (`1 <= I <= N <= 4294967295`).
  A test belongs to shard `1 + (FNV-1a-32(name bytes) % N)`, independent of registration order,
  platform, and other tests added to the registry. Shards are approximately equal in size and intersect
  the other filters. For example, `air_tests --suite Core_ --shard 1/4` runs that part of the suite.
  Invalid arguments exit 2; test runs retain their final `N tests, M failed` summary and exit 1 on failure.

## 8. Shaders

- HLSL, SM 6.6, bindless (`ResourceDescriptorHeap[index]`), parameters through push constants
  (≤ 128 bytes).
- Structs shared with C++ go in `src/features/<name>/shaders/<Name>Shared.h`, compile on both
  sides, and have their sizes locked with `static_assert`.
- One entry point per `.hlsl` file (Vulkan allows one push constant block per entry point);
  compiled outputs are named `<Stem>.cs.dxil|spv` and `<Stem>.lib.dxil|spv`.
- Code that must match on the GPU and the CPU (BSDFs, the integrator) goes in `.hlsli` files that
  compile as both HLSL and C++ through `air/renderer/shader/HlslCompat.h`: use only the types and
  intrinsics it provides, `AIR_INOUT` / `AIR_OUT` for out parameters, `AIR_CONST` for constants and
  `AIR_UNROLL` (HLSL `[unroll]`) on loops over register arrays.
  Resource access goes through hook functions that the including file defines (HLSL: descriptor
  loads; C++: a test kernel or the reference renderer), and CPU tests cover the shared code.

## 9. Language

- Code comments, documentation, commit messages and pull request descriptions are written in English.

## 10. Commits

- Run `python3 tools/air.py check` before pushing. It runs the tests that the change calls for; CI runs all of them
  after the push, plus TSAN and the Windows build.
- One pull request does one thing; the first line of a commit message is an imperative English
  summary of the change. At most a few short points follow, and no trailers (co-authors, sessions, tasks).
