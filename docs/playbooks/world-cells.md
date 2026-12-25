# World cells

- World cells (docs/architecture.md §8.29): a world's clustered instances in cells of a quadtree, made on background
  tasks around the camera and dropped behind it, in slots of the clustered instance tables. `prop_world` (a test scene:
  4 x 4 km of villages, ruins, woods and towers on a meadow; `--world-size KM` makes it larger) and `--world-fixed` (the
  cells near the camera as fixed instances: compare its image with the streamed one's under `--world-hlod off`
  `--world-drop 0`, which it has no part of); the report's `world` /
  `frames[i].world` (cells, instances, slots, `cpuMs`: the streaming's work must not grow with the world's size). A slot
  given back waits 32 frames before reuse: ReSTIR's histories name instances by index. The GPU sees positions relative
  to a render origin on a 1024 m grid near the camera (`Scene::FollowCamera` before each frame's `Update`;
  `GpuScene::origin`): a feature that keeps a position from frame to frame moves it by the old origin less the new
  (`renderer::FollowOrigin`), and must not reset its history there. `--world-offset X,Y,Z` puts the scene 50 km out
  (compare with the scene at home), `--origin-reach 0` holds the origin at the world's zero (what a float keeps there),
  `frames[i].world.originMoved` marks a move: compare a camera moving past one with the same path under
  `--origin-reach 1e9`, frame by frame. The dynamics' bodies move with it on the GPU (`Dynamics.Shift`, no reset), the
  volumes with their tables: check `--wind` / `--leaves` / `--walker` / `--throw` / `--volume` the same way (in real
  time, `--set raytracing.accumulate=0`), and the `--leaf-dump`s of both runs (scene coordinates; turbulent leaves
  amplify the move's rounding within tens of frames, leaves at rest stay put). `--partitioned-tlas` gives every cell a
  TLAS partition of its own (on a par with the TLAS built anew at 16k instances, so off): compare first hits
  (`debugView=1`, `--stream-frames 0`, the same frame), not accumulated images, whose warm-up may end a frame apart.
  With `--world-hlod on` (off by default: in prop_world it halves the TLAS but costs 0.2 ms a frame and memory) far
  cells show their HLOD (their instances' coarse cuts merged and clustered at load, cached in
  `.deps/scenes/prop_world_hlod`) where it is within the pixel error, and instances under 1 - 2 pixels leave the TLAS
  (`--world-drop PIXELS`, 0: off); the report's `world.hlod` and `frames[i].world` (`hlods`, `instancesHidden`,
  `instancesDropped`, `instancesTraced`). Judge a switch with accumulated `debugView=2` images (one frame's jitter hides
  it): a flight's held end against a still camera there.
