# 0003: Offline capture sampling begins after streaming

`aircli render` finishes its existing streaming warm-up before starting the measured sampling
sequence at frame zero. `--capture-frame N` selects another first sampling frame. Warm-up still
renders the scene to settle residency; its samples do not contribute to the measured image.

An idle streaming query alone is not settled residency: requests can still be in the GPU feedback
ring. Warm-up requires no pending streaming and an unchanged geometry version for
`framesInFlight + 2` consecutive frames, covering the clustered traversal's feedback latency.
`--stream-min-frames N` raises the minimum warm-up length (default 4); `--stream-frames` retains
its upper bound. The report includes the stable window and reports `settled: false` if the limit
expires first.

The additive public path tracer contract is `ResetSampling(u32 firstFrameIndex = 0)` and
`GetNextSamplingFrameIndex()`. Call the reset on the frame thread between frames. It discards
accumulated samples, selects the random seed and real-time jitter sequence, and invalidates
temporal histories on the next frame. It does not restore simulation time, scene contents or
learned caches. Exact comparisons require the same build, scene, camera, simulation and feature
settings as well as sampling state; paused captures use `--sim-step 0`.

`ResetAccumulation()` retains its existing semantics: ordinary camera and scene changes discard
the accumulated image without rewinding the interactive random sequence. The upload ring uses
an independent monotonically advancing index, so a sampling reset cannot overwrite an in-flight
frame's constants. Existing applications need not request a reset.

Existing callers compile unchanged. Rebuild callers with the matching kit headers and libraries;
the private object layout now holds separate sampling and upload indices.

The feature exposes `pathtracer.captureFrame` and the one-shot `pathtracer.captureReset` request.
The CLI requests the reset after warm-up by default, including when no streaming was needed.
Reports record the first sampling frame, warm-up and measured frame counts, simulation step,
final next sampling frame, accumulated samples, and all feature parameters. The measured
frame's first index may differ from the renderer's lifetime frame index in the frame report.

Sampling changes can change probe images. Image tolerances and probe definitions are unchanged.
