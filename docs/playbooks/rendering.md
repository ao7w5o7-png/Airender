# Rendering and validation

- Run the renderer: `python3 tools/air.py run -- render --features pathtracer,example --frames 2 --report out/report.json`
  - The report is JSON: per-frame stats, feature parameters and status, `errors`, `passed`. Exit
    code 0 = passed, 1 = validation errors or leaks, 2 = usage or environment error.
  - `--dump-commands` prints the full command stream; `--dump-graph x.dot` writes the render
    graph; `aircli features` lists every feature and its parameters.
  - `--output x.ppm` is the image as the editor shows it (with `tonemap` last: display-encoded, compare
    8-bit values there), `x.pfm` the output's float values.
- Image comparison: `aircli compare ref.pfm test.pfm --diff diff.ppm` prints rmse / psnr /
  differing pixels as JSON.
- A failing golden snapshot (`tests/golden/`) means the command stream or render graph changed:
  once the change is confirmed as intended, run `python3 tools/air.py golden-update` and say so in
  the PR.
- Debug a frame with `--set pathtracer.debugView=N` (normals, albedo, depth, heatmaps, direct /
  indirect; 18 - 20 clustered meshes' clusters, their levels of detail, triangles) or `--set
  pathtracer.furnace=1`; see docs/architecture.md §8.4.
- All of the above works without a GPU (Null backend), except GPU renders.
