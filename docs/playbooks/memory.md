# Memory

- Memory (docs/architecture.md §4): GPU pools grow their blocks, fill the fullest first and keep small
  allocations in pools of their own; the frames in flight share one transient heap (the Null device reports
  aliased memory reused on another queue without a wait); per-frame CPU data lives in the render graph's
  arena. Check a change with the report: `memory.pools` (`--profile`: reserved against used,
  `largestFreeBytes`), `transientPool`, and every frame's `cpuMemory` (general allocations; a steady frame
  stays near zero). `aircli render --alloc-sites N` lists the last frame's N busiest allocation call stacks
  (a Debug build names them); `--no-aliasing` rules transient aliasing out of a wrong image. Per-frame
  code: pass `graph.CreateTexture({...})` a temporary description, keep member lists and `clear()` them
  (`= {}` throws their memory away), and format text only when capturing.
- VRAM budget (docs/architecture.md §4.5): memory kept for reuse (empty pool blocks, idle transient heaps)
  gets the lowest residency priority, stays resident below 70% of the budget, is paged out above and
  released sooner the closer the budget, at once over it. `aircli render --vram-budget MIB` caps the
  budget to watch that on a GPU with room; every frame's JSON has `videoMemory` (usage, budget, pressure).
- Small GPU allocations (docs/architecture.md §4.2): with the driver's tight alignment a buffer takes
  its own size, else small buffers are packed into shared ones; `--no-tight-alignment` forces that
  fallback. A buffer written once by `renderer::UploadQueue` and then only read should carry
  `BufferUsage::Immutable` so the fallback can pack it.
