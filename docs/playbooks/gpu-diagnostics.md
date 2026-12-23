# GPU diagnostics

- Profile one frame as an HTML page: `aircli render --backend d3d12 ... --html out/profile.html`
  (GPU timeline per queue with async overlap and waits, the pipeline stages of every command,
  barriers, transient aliasing and heap offsets; docs/architecture.md §9.2). The data is the JSON
  in its `<script id="report-data">` element. The editor shows the same page live in its
  Profiler (HTML) panel; `aireditor --focus "Profiler (HTML)"` opens with that tab selected.
- GPU captures (docs/architecture.md §9, WinPixEventRuntime's pix3.h): `aireditor --pix` lets PIX
  attach to the running editor, and F11 writes the next frame's capture to `out/captures/*.wpix`; open
  it in PIX, or read it with `pixtool open-capture X.wpix save-event-list events.csv`. Shader sources
  for PIX's shader debugger are in `build/shaders/pdb/*.pdb` (add it to PIX's PDB search paths;
  `-DAIR_SHADER_OPTIMIZE=OFF` keeps every variable).
- GPU crashes (DirectX dump files, docs/architecture.md §9.3): a lost device logs the passes still in
  flight and the dump it left in `out/crashes/*.dxdmp`; `aircli render` then fails with `deviceLost` in
  its report. `python3 tools/air.py dxdmp [FILE]` summarises it with PIX's DxDmp (crash type, which
  sections hold data) and our crash context (each queue's unfinished submissions and their passes);
  drill down with `DxDmp <command> FILE` as the summary's content map says (shader objects in
  `build/shaders/<feature>`, PDBs in `build/shaders/pdb`). To reproduce a crash with more data, rerun
  with `--crash-dumps full` (aircli render, aireditor: the driver's costly tracking, DRED, the passes'
  events in the dump). Windows writes dumps from 11 24H2 / 25H2 build 26100.8524 / 26200.8524.
  Where PIX's `pix-diagnose` skill or its `pix-dxdmp` MCP server is installed (docs/architecture.md
  §9.3), follow that workflow for the diagnosis. A CPU crash of aircli or aireditor, also while it exits,
  leaves a minidump, `out/crashes/<exe>-<date>-<time>-<pid>.dmp`, and a stderr line naming it: open it with
  WinDbg's `cdbX64 -z FILE -c ".ecxr;kn"` or Visual Studio (PDBs next to the executables, Release too).
- Before trusting GPU timings, check the report's `vramBudgetBytes`: other processes holding VRAM
  (graphics debuggers, IDEs) make WDDM page resources to system memory and inflate every pass.
