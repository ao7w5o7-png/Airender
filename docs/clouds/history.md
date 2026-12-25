# The moving cloud layer's history

How the real-time clouds' layer (docs/architecture.md §8.19) keeps the history it can trust while the
camera or the wind moves it, why each part exists, and how to reproduce the measurements behind it.
The code: `CloudReconstruct.hlsl` (the reconstruction), `CloudMarchShared.h` (its decisions, shared
with the tests), `MarchClouds` in `CloudMarch.hlsli` and `CloudMarchKernel.hlsli` (the depths a ray's
light comes from), `CloudPreviousPixel` and `CloudGuideDepth` in `Integrator.hlsli` (what the denoiser
gets), `CloudMarcher::BeginFrame` (the wind's step). The tests: `PathTracer_CloudHistory*`,
`PathTracer_CloudMotion*`, `PathTracer_CloudConflict*`, `PathTracer_CloudDepthSpread*` and
`PathTracer_CloudDriftRefresh*` in `src/features/raytracing/tests/PathTracerTests.cpp`.

## What a frame keeps

`Clouds.March` traces one ray per block (a 2.5-pixel grid while the camera moves, a 4 x 4 Bayer
sequence while it is still). `Clouds.Reconstruct` follows each layer pixel back to the frame before at
the layer's depth, minus the wind's step of the clouds' base, samples the history there with a
Catmull-Rom filter and blends it with this frame's march, clamped to the range of the nine rays
around the pixel. The denoiser (DLSS Ray Reconstruction by default) then keeps a history of its own,
reprojected by the motion vectors and the view depth guide the path tracer writes.

So a cloud contour is retained twice, and the measurements showed history lost at both places:

1. **The motion vectors.** They followed a cloud only where its opacity exceeded about 0.4
   (`smoothstep(0.1, 0.8)`), so translucent fringes moved with the sky at infinity, and they ignored
   the wind. They now follow the cloud from an opacity of 0.01 up (`smoothstep(0.01, 0.12)`) and
   subtract the same wind step the reconstruction uses (`FrameData::cloudWindX/Z`, zero on the first
   frame and after a cut). The sky behind a fringe has no detail a cloud's vector could misplace.
   The opacity ramp alone took the `fly` case's shake (P90) from 0.638 to 0.540 pixels.
2. **The denoiser's depth guide.** A sky miss writes the sky's depth into the view depth guide
   (65504). With that guide, Ray Reconstruction's history of the clouds trailed in flight as if they
   lay at infinity, whatever their motion vectors said: writing the clouds' own depth into the guide
   where they hide most of the sky (`CloudGuideDepth`, only with Ray Reconstruction:
   `FrameData::cloudDepthGuide`) took `fly` from 0.540 to 0.260 pixels on top of item 1, nothing else
   changed. The hybrid frame's internal depth and the other denoisers' guides keep the sky's depth.
3. **The reconstruction's rejection.** While moving it compared the history with this frame's
   interpolated march: a change of opacity of 0.085 to 0.32 between them rejected the history. A thin
   edge that moves by a fraction of a pixel changes the opacity a pixel sees by far more than that,
   so contours were rebuilt from 2.5-pixel rays every frame and shook. `CloudHistoryConflict` compares
   the history with the *range* of the nine rays instead: a subpixel move of the same layer stays
   inside it (the clamp still bounds it), newly exposed sky and a cloud that moved on do not. Depths
   are compared only where both frames see opaque cloud (`1 - transmittance` above 0.15 to 0.5): the
   opacity-weighted depth of a translucent edge is uncertain and must not reject the layer. A depth
   never written (zero), negative or not finite matches nothing (`CloudDepthMismatch`).
   `CloudMovingRefresh` keeps a short history for the same layer under large projected motion (12 %
   to 40 % of the march between rays, 23 % more on a ray) and takes the march where parallax spans
   many blocks (10 to 32 pixels) or the history conflicts. Below a tenth of a pixel of parallax (a
   turn) the earlier tests decide alone; up to half a pixel the two blend (before: 0.5 to 3 pixels).
4. **The depth a moving pixel follows.** A pixel's light comes from a range of distances (a thick
   cloud's front and back, a near fringe over a far bank), and translation moves each part by a
   parallax proportional to 1 / distance. Items 1-3 followed one depth, the opacity-weighted harmonic
   mean: a history kept longer (item 3) then trails the parts that move faster, and the motion vectors
   are too short for the visible contour of a thick near cloud, its nearer light. The march now also
   accumulates the weighted mean of 1 / distance^2 (`CloudRay::inverseSquare`; `Clouds.MarchedDepth`
   holds both means, opacity-weighted, as RG32 while the camera moves). From the two,
   `CloudDepthSpread` is how far apart the parts drift relative to the pixel's parallax (sigma / mean
   of 1 / distance; zero for one distance), and `CloudFrontDepth` puts the layer's depth one standard
   deviation of 1 / distance in front of the harmonic mean. The reconstruction's reprojection, its
   depth test, the layer depth it writes and so the motion vectors and the denoiser's guide use that
   depth. For light spread evenly over two distances it is the nearer one; for light mostly in front
   with a faint tail far behind, it can lie up to a sixth nearer than the front (two distances, about
   85 % of the light in front).
5. **Drift bounds the kept history.** A history that takes a share r of each frame's march trails a
   steady drift of e pixels a frame by e (1 - r) / r. `CloudDriftRefresh` takes r = e / (e + 0.15),
   which keeps that trail at 0.15 pixels however fast the drift, where e combines the parts' drift under
   translation (parallax x `CloudDepthSpread`) and the wind's slip: the wind carries the detail that
   erodes the fringes half as fast again as the base density and lifts it at a quarter of the base's
   speed (`detailOffset`, `RaytracerFrameData.cpp`), and the history follows the base, so a kept fringe lies
   where the detail was (`CloudDetailSlip`, projected to the screen). Below a twentieth of a pixel of
   slip a frame the slip counts for nothing: a still camera's march between its rays is an
   interpolation, and without that floor the scene's own 1x wind (a few hundredths of a pixel)
   replaced a few percent of the gathered detail every frame and softened the contours by about a
   tenth (sharpness P10 0.888 to 0.799 in the `wind` case, measured on an earlier build). This replaces
   the earlier `CloudSlipRefresh` (half at 0.3 pixels of slip, the rise left out).
6. **A cloud that moved on, without parallax.** Item 3 applies its conflict from a tenth of a pixel of
   parallax up, the parallax of the pixel's own depth. Where a near cloud moves on, the pixels it
   leaves see past it, below the horizon or to a far bank, and their depth (the far bank's, or the
   march's far fallback for clear sky) has almost no parallax: the stationary tests then took about
   18 % of the march a frame however much the history disagreed, and the cloud's stale fringe stayed
   behind it as a trail of bright specks fading over 10-20 frames (`combined`, beside the near cloud,
   with and without the denoiser; neither the original nor the converged references show them).
   `CloudMovingReplace` lets a conflict take the march at any parallax, as the original's test did,
   except where a turn interleaves its rays (`interleave`), whose history of the same directions is
   what the interleaving gathers.

What did not change: the march's budgets, density, flow, lighting, the layer's resolution and the
grid's stride; the stationary path (Bayer accumulation, its cubic filter, its tests, its depth), which
only the wind's slip (item 5) enters, and only beyond a breeze; resets (a cut, a scene reset, a change
of resolution or stride drop the history as before).

How items 4 to 6 were found (each step a build differing in one switch, scored against the original
references and windows): restoring the original reconstruction's moving tests on top of items 1-3
returned the trails at the horizon and at a near edge during flight and the residual of flight at 30x
wind (offset P90 0.374 to 0.209 px) to the original's, so they came from the kept history. The
residual at a near shaded cloud just after the stop (0.81 px against the original's 0.47 at frame 141)
did not: without the denoiser both reconstructions left 0.41 px there, and the denoiser's own history
carried it. Lengthening every cloud motion vector by 6 % (12 %) took it to 0.48 (0.34) px: the vectors
were short for thick near clouds. A uniform scale of the reconstruction's depth instead made a near
edge lead, so the bias has to follow each pixel's spread of depths. Item 6 showed in the clips rather
than in the scores (the scored windows lie in the upper sky): a render without the denoiser kept the
specks, so they came from the layer, and letting the conflict decide at any parallax removed them.

## Layout

`FrameData` (`RaytracerShared.h`) gains `cloudWindX`, `cloudWindZ`, `cloudDepthGuide` and a padding
word after `cloudDepth` (16 bytes; the `static_assert` holds the size).
`Clouds.MarchedDepth` (transient, at the march's resolution) is RG32 instead of R32.

## Measuring

The measurement is TOOL-17's `check_motion.py` (fifteen cases; 96 x 96 windows in the upper sky,
registered against converged stationary references of the same instant: shake is the frame-to-frame
change of the residual offset, lag its signed component along the motion, sharpness the ratio of edge
energy). Its cases: `cumulus` with `--clouds 0.35,1500,6500,12,0,0.3`, cloud seed 5, display
1920 x 1080 at render scale 0.667, `raytracing.spp=1`, `raytracing.accumulate=0`, `--sim-step 0`,
`--capture-frame 256`, camera motion from frame 80 for 60 frames; scored
frames 120 to 123, and 136 to 148 for `stop` (frame 140 is the last that moves: read 136-140 and
141-148 apart, the scorer's `byPhase.moving` and `byPhase.afterStop`). `fly`: 8 m forward per
frame at 2 km; `strafe`: 8 m sideways; `travel` and `drive`: a ground camera at 1.7 m moving 30 m and
0.5 m per frame; `wind`, `wind30`, `wind100`: a still ground camera with the clouds' time stepping 1x,
30x and 100x (`raytracing.cloudWindStep` 1/60, 0.5 and 5/3 seconds of wind per frame); `yaw`: a turn
(`--camera-motion 0,0,0,2,0,60,80`); `hold`: nothing
moves; `combined`: `fly` at 30x wind; `fly-no-dlss`: `fly` without the denoiser. Motion captures run
with `--no-validation`; one default-validation render checks the device separately.

Reproduce a candidate against the original references (never choose new windows on an improved
renderer):

```powershell
# Each case with the candidate's frozen payload; stop is scored over 136:149, the others over 120:124.
py -3 tools/clouds/check_motion.py capture --crew <crew.py> --aircli <aircli.exe> --shaders <shaders> `
    --build-identity <identity.json> --out <candidate> --cases fly --no-validation --timeout 110
py -3 tools/clouds/check_motion.py against-original <original manifest> <candidate manifest> `
    --output <common.json> --own-output <own.json>
py -3 tools/clouds/check_motion.py score <common.json> --output <common-score.json>
py -3 tools/clouds/check_motion.py score <own.json> --output <own-score.json>
py -3 tools/clouds/check_motion.py compare <baseline score> <common-score.json> --own-score <own-score.json> `
    --output <comparison.json>
```

For quick iterations a continuous render of one case's scored frames (the harness's `sequence`
command line) scored with the harness's own registration against the original references and
windows reproduces the original scores exactly for the task parent's build.

Watch, besides the P90 shake of each case: the signed lag (a history kept longer trails a moving
contour), the stop (how fast residual motion decays once the camera halts), sharpness at P10 (a
blurred contour shakes less), P99 spikes, the windows that match at all (a case that improves by
losing its hard windows has not improved), and the static views (`day`, `golden`, `inside`), which
the changes must leave within repeatability.

## Results and trade-offs

Against the original references (TOOL-17 scorer of revision 8830c1b1c8, common valid set, the original's
calibration; display pixels; original -> items 1-3 alone -> all six items). P90 shake per frame: fly 0.638 ->
0.095 -> 0.181, strafe 0.212 -> 0.134 -> 0.090, ground travel 0.615 -> 0.374 -> 0.445, 30x wind 0.248 -> 0.194
-> 0.216, 100x wind 0.998 -> 0.654 -> 0.625 (four more windows match), drive 0.057 -> 0.053 -> 0.047, yaw
0.181 -> 0.177 -> 0.175, flight at 30x wind 0.286 -> 0.297 -> 0.265. Signed lag median (positive trails):
fly 0.272 -> 0.388 -> -0.083, strafe 0.075 -> 0.118 -> 0.009, travel 0.099 -> 0.163 -> -0.018, 30x wind
0.414 -> 0.536 -> 0.511. Flight at 30x wind: offset P90 0.272 -> 0.374 -> 0.209, maximum 0.342 -> 0.485 ->
0.302. The stop (frames 136-140 moving, 141-148 stopped): offset P90 while moving 1.899 -> 1.404 -> 0.306 and
maximum 4.336 -> 1.497 -> 0.374; after the stop P90 0.334 -> 0.405 -> 0.224 and maximum 0.471 -> 0.879 ->
0.385; the near shaded cloud's first stopped residual (frame 141) 0.47 -> 0.88 -> 0.16 px. Specks below the
horizon in flight at 30x wind (pixels at least 6 levels above their 9 x 9 mean and brightest in their 3 x 3,
rows 600-1000, mean of frames 96-140, cloud texture included): 81 -> 234 -> 92 (items 1-5: 242). The still
views keep their windows' light, coverage, gradient and contrast to 3-4 decimals.

What it costs, all six items against the original: the near edge's shake in flight at 30x wind (0.262 ->
0.318; items 1-5 0.340), whose offsets fell (maximum 0.461 -> 0.302 from items 1-5); without the denoiser the
raw layer's near edge in flight moves by about half a pixel in two of three frame steps (the original once by
0.67), so that case's pooled shake P90 rises 0.196 -> 0.367 while its offsets and lag fall (offset P90 0.450
-> 0.309, lag median 0.179 -> -0.050); edges in 30x wind are softer (sharpness P10 0.561 -> 0.513, all twelve
measured edge rows beyond the original's repeatability; items 1-3 alone 0.528); the 1x wind's still view is as
with items 1-3 alone (shake 0.047 -> 0.053, offset P90 0.749 -> 0.813). Item 6 costs the far bank at the
horizon some of what items 4 and 5 gained there: in flight its shake is the original's (0.099 -> 0.098; items
1-5 0.060), and at the stop its residual is 0.22 and 0.19 px at frames 140 and 141 (original 0.11 and 0.10,
items 1-3 0.38 and 0.26, items 1-5 0.13 and 0.12), settling to 0.05 by frame 148. The depth part of the
conflict causes it: applying the conflict only where every ray around the pixel sees through (transmittance
of the most opaque of the nine rays above 0.85 to 0.97) kept the horizon as with items 1-5 but left the stale
near cloud over a far bank as bright dots; with the depth part added back the horizon was as now. Compared with
items 1-3 alone, items 4-6 trade some steadiness of the raw layer for contours that no longer trail. Two
builds that differ only in the order of floating-point operations moved the moving cases' shake P90 by up to
0.016 px and offsets by up to 0.007 px; the denoiser answers any change of the layer's bits with changes of a
few levels on high-contrast silhouettes. Cost (three alternating warm runs each, medians over frames 40-159):
`Clouds.March` takes about 0.01 ms (2-3 %) longer in flight, at 100x wind and on a still view, repeatably (the
extra sum of each sample); `Clouds.Reconstruct`, the other cloud scopes and all memory (device pools, the
transient heap the RG32 depth shares, CPU, growth across ten cuts) are unchanged within run noise.
