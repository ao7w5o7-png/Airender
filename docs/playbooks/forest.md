# Forest

- Forest pack (docs/architecture.md §8.42; `fetch-scenes forest_pack`, which converts its height map in Blender with
  `tools/blender/forest_pack/convert_height.py`; D3D12 with a partitioned TLAS keeps the plants on the GPU): `woods`
  (the pack's valley from its camera: 12.4 million plants on its terrain, the ground cover and scattered things about
  the camera), `woods_vista` (across the valley), `woods_full` (full detail within 60 m), `woods_bare`, `woods_lods` /
  `woods_lods_full` (a tree's levels against the full tree, accumulated).
- A camera that moves must show what a still one shows there. Render a flight, a turn or a cut (`--camera-motion`, may
  be given several times, one after another: a cut is a motion of one frame) with `--output-frames` as depth
  (`--features pathtracer --set pathtracer.accumulate=0 --set pathtracer.debugView=5 --set pathtracer.debugScale=100000
  --output x.pfm`), then a still camera at a frame's place (the report's `finalCamera` for the last) for as many frames,
  so that the wind is at the same time. Pixels further away than the still camera's are plants that are missing, those
  nearer plants that should be gone; the levels' lag (2% of the distance) leaves about 1% of either. Look where the
  scene does not start: over its densest plants, and past what the first camera saw.
- The report's `forest`: `failed` (requests that found no slot, partition or operation) and `overflow` stay 0 but for the
  frames after a cut, `nearWaiting` (cells of the layers without a chunk) too; `live` settles at a still camera's.
  `Forest_NearPlantsAreThereBeforeTheyAreDrawn` flies and cuts over a small forest and compares it plant by plant.
- No test loads the pack (its scenes take minutes each; `Scene_BuiltinScenesValidateAndRender` puts them on the
  procedural world, as where the pack is not fetched): after a change to the import, the placement or the layout, render
  `woods`, `woods_vista` and `woods_full` and read the log's `forest on the GPU` line (plants, slots, partitions, MiB).
- Every write of a frame's instances goes into one operation entry: DXR takes at most one of a type a build, and a
  second loses instances, or the device, without a word from the debug layer.
- Time as §8.42 does (1920 x 1080, `--render-scale 0.667`, dlss, `spp=1`, `hybridIndirect=1`, 120 frames, `--profile`):
  a still camera in the wind and calm (`--wind 0`) and a moving one (`--camera-motion 0,0,0.5,0,0,120`); the report's
  `forest` (requests, writes, live, posed), the `Forest.*` passes and the frame thread's work (each frame's `cpuMs` less
  `cpuWaitMs`), also at the maximized editor's 2576 x 1683 (`--render-scale 0.5`). Anything on the plant instances' path
  in the shared hit shading: time `PathTracer.IndirectReflect` first (one more branch there cost it 0.3 ms).
- The terrain's cover and the pack's materials (§8.30 "Cover"): judge `woods_vista` against the pack's albedo map and the
  viewer's screenshot, `woods` up close for the materials' scale. Its sky (aerosols, the pack's cumulus) and leaves (no
  specular, translucent) follow the configuration (§8.42 "Sky and leaves"; `--clouds 0` times it without the clouds'
  1 ms). The log's `scatter:` line counts the scattered things about the scene's camera; cliff boulders belong on steep
  ground only.
- In a scene without emitters the first surface's BSDF ray is left out where the surface is rough
  (`pathtracer.sunAlone`, §8.35): check a change there accumulated against `sunAlone=0` (`hybridIndirect=2`, 4096
  frames, 16 x 16 blocks).
