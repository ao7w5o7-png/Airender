# Cloud motion against stationary references

Use `tools/clouds/check_motion.py` to measure the displayed cloud edges against stationary
histories at the same instant. It does not change the renderer, clouds, lighting, weights or defaults.
NumPy is the only Python dependency. CPU examples run with:

```powershell
py -3 tools/tests/test_cloud_motion.py --evidence OUT/synthetic.json
```

`ORIGINAL/`, `CANDIDATE/`, `OUT/` and `CREW/` are operator-supplied paths. Keep absolute evidence
paths, revisions, executed command lines and run-specific findings in an external report or manifest.
All offline commands require new output paths and refuse to overwrite existing files. `prepare`
writes a separate manifest and crops under its output stem; edit that reviewed copy, preserving the
raw capture manifest. Capture alone resumes its own directory and receipts.

To measure image-streaming cost without a GPU, add `--benchmark-out PATH --benchmark-frames 32`.
This creates clearly labelled synthetic 1920 x 1080 pairs, runs scoring in a fresh process and saves
`score.json` with elapsed time and peak working set. Compare 8 and 32 frames to check memory growth.
These synthetic reports contain no measured renderer timings and are not cloud appearance evidence.

## Capture an immutable original

Build only through the crew and finish the build before rendering. Keep captures outside the source
tree. Do not reuse an output directory for a different revision or build: the harness rejects that.

```powershell
py -3 CREW/crew.py build --target aircli
py -3 tools/clouds/check_motion.py capture --crew CREW/crew.py --out ORIGINAL --no-validation --timeout 110
```

The capture command runs every renderer through `crew gpu`. A 180-second watchdog runs **inside**
that lock. On timeout it terminates and waits for its own renderer before the lock is released.
It never stops another agent's process. Each attempt records its full command, exit code and elapsed
time including the queue; a separate timing receipt inside the lock records renderer time without
the queue. Renderer logs, command receipts, JSON reports, display PPMs,
an identity record and a manifest remain at the output path. A failed case is recorded and subsequent
cases still run. Identical completed renders are reused; a subset run preserves other cases in the
manifest. A case interrupted before completion resumes from its existing render receipts.

`identity.json` pins the source revision, executable hash and path, every shader file hash and path,
display size, render scale, sampling start, reference history length, cloud seed, validation mode,
case definitions and exposure policy. A changed camera/motion recipe requires a new output directory.
It also pins the build's Halton(2,3) sampling sequence length (`--jitter-phases 32` by default).
Verify this value against the captured build; it is not inferred from a renderer image or a candidate.
Each receipt holds the complete argument vector. Reports hold all feature parameters and final
camera and time. Keep this folder as the common original for later renderer tasks. Source changes
alone do not certify a build: the recorded executable and shader payloads identify what actually ran.

All captures use D3D12, 1920 x 1080, render scale 0.667, one sample per pixel, `accumulate=0`, profiling,
simulation step zero and the `pathtracer,dlss,tonemap` chain. The diagnostic `fly-no-dlss` case uses
`pathtracer,tonemap` with the same render scale. No image gets an exposure adjustment.

Use `--no-validation` for the paired long captures and timing captures.
Match this flag between revisions: both directory identity and offline comparison check it. Keep a
separate short default-validation smoke with the same frozen executable and shaders, omitting
`--no-validation`. A successful long capture alone does not establish validation-enabled correctness.

Cases `day`, `golden` and `inside` keep their native scene, cloud layer, sun and camera settings,
except the explicitly specified inside camera. Wind is frozen at time zero for these originals:

| Case | Scene | Camera |
| --- | --- | --- |
| day | cumulus | native |
| golden | cumulus_golden | native |
| inside | cumulus_golden | -1500,2450,-11100,-3800,2600,-21100,32 |

The motion suite uses `cumulus --clouds 0.35,1500,6500,12,0,0.3`. Camera cases hold through frame 80,
move on frames 81 through 140 inclusive, and then stop. This is the CLI's actual `frame > START`
semantics, not an assumed off-by-one correction. Camera-only cases freeze wind to isolate motion.

| Case | Camera | Motion per frame | Cloud wind step, seconds |
| --- | --- | --- | --- |
| fly | 0,2000,0,0,2100,-5000,60 | forward 8 m | 0 |
| strafe | same as fly | right 8 m | 0 |
| travel | 0,1.7,0,300,751.7,-1000,60 | horizontal forward 30 m | 0 |
| wind | same as travel | none | 1/60 |
| wind30 | same as travel | none | 0.5 |
| wind100 | same as travel | none | 100/60 |
| drive | same as travel | horizontal forward 0.5 m | 0 |
| yaw | same as travel | yaw 2 degrees | 0 |
| stop | same as fly | forward 8 m, then stop | 0 |
| hold | same as travel | none | 0 |
| combined | same as fly | forward 8 m | 0.5 |
| fly-no-dlss | same as fly | forward 8 m | 0 |

The stop case intentionally repeats the fly trajectory, with its stopped phase reported separately.
The ground controls preserve the upward-looking view while moving horizontally. The CLI's Forward
axis follows that tilted view, so Forward alone climbs. `ground_motion` resolves each horizontal step
into local Up/Forward components: approximately -17.50297144/24.36485155 m for travel and
-0.2917161906/0.4060808591 m for drive. Each measured ground pose is checked within 2 mm of 1.7 m
height and 1 cm of its expected horizontal position. Replaying these same local operations produces
the stationary references without rounding the reported target.
Wind cases advance their clock throughout the run, including the initial camera hold. This CLI has no
mid-run wind-step schedule. Do not describe those first 80 frames as stationary clouds.

The default sample plan uses all 15 cases. The moving and control cases score consecutive
frames 120-123; the dedicated `stop` case scores every frame 136-148, spanning the stop. Native views
score frame 159. Nonstop cases need no second stop interval. Change `--frames` for a longer contiguous
sample, for example `--frames 116:153`. An end index is
exclusive. `--cases day,golden,inside` captures just the native views. To establish a noise floor,
repeat a fast case into a separate directory with the same executable, shaders and arguments. Do not
count a resumed render as a repeat. Record both elapsed times, pixel differences, scoring differences,
GPU adapter/budget and storage paths. Freeze the task parent and the requested original separately if
they are different revisions; keep identical commands and the original comparison windows.

## Match actual sampling, camera and cloud time

The moving sequence starts at sampling index 256, independently of simulation. Every scored frame is
also rendered as a deterministic prefix ending at that frame. Its report supplies the actual final
camera and effective cloud time. The continuous sequence's corresponding image must have the same
hash as that prefix; differences reject the case rather than silently mixing runs.

A static reference starts at the same initial camera, replays precisely the same number of float camera
operations, then holds for 160 frames by default. Its wind step is zero, with its cloud time set to the
moving report's effective time. Replaying avoids loss of direction precision from using `finalCamera`
as a new `--camera`: the reported target is only one metre from the eye and its float coordinates are
too coarsely quantized at kilometre positions. Reference and moving `finalCamera` values must agree
exactly. No camera pose is estimated by registering images.

The reference's first sampling index is chosen so its **last** sampling index equals the moving
frame's, including all preparatory camera moves. The cloud clock advances before rendering each
real-time frame, including streaming warm-up. The harness reproduces float32 additions and verifies
the reported clock. Resetting sampling after warm-up does not reset this clock. Simulation step zero
does not freeze the separate cloud wind step.

The first and last scored poses additionally get 32 more stationary frames, with the first sampling
index reduced by 32 to retain the exact final sampling phase. Endpoint convergence must pass on every
selected window: residual offset at most 0.1 px, aligned mean absolute display error at most 0.002,
and, where the window's sharpness is measurable, the sharpness ratio within 0.03 of one **in both
directions** (each history scored against the other). Scorer version 5 checks offset and aligned
error in both directions as well. Sharpness may be unavailable in both directions. If only one
direction is measurable, the pair fails convergence regardless of input order. Increase the stationary history if this fails; do not declare an unconverged
reference ground truth. Interior poses have the same minimum hold length; the extra convergence
check is at the endpoints, not every interior pose. These endpoint pairs also calibrate the
comparison allowances (below).

The harness rejects failed render reports, validation errors, device loss, unsettled streaming,
sampling-state mismatches, changed image/report hashes, different poses, different effective cloud
times, nonzero reference wind and different original path tracer settings or feature chains. Pairs also retain
their actual camera, cloud time and sampling index in the manifest.

## Inspect and retain the comparison area

```powershell
py -3 tools/clouds/check_motion.py prepare ORIGINAL/manifest.json --output OUT/reviewed-manifest.json
```

`prepare` proposes textured 96 x 96 display-pixel sky windows at three elevations and writes identical
moving/reference crop rectangles for the first and last sample into `OUT/`. Inspect the full images and crops. Keep multiple
cloud distances and both silhouettes and shaded cloud structure. Remove foreground, the sun disc,
overlays, clear sky and ambiguous one-dimensional edges. Also review the 64-pixel border around each
window: a 224 x 224 reference context estimates motion direction during fast yaw. The residual fit
and its sharpness and shake scores still use only the fixed 96 x 96 rectangle.
Add a shade crop in the manifest's window
list where the proposed windows miss the shaded structure. Set each accepted window's `reviewedSky`
to `true` and its `distance` to a descriptive distance group; record how those groups were determined.
Elevation bands are placement suggestions, **not measured depths**. The automatic proposal cannot
certify cloud distances or absence of foreground. Scoring refuses unreviewed or unlabelled windows.

Use the same fixed rectangles for every frame and every revision. Do not select windows separately
on an improved image. Inspect the entire real-time sequence, particularly frames 120-123 and the
transition after frame 140. Newly untextured or mismatched windows stay in the denominator.

## Offline scoring and comparison

```powershell
py -3 tools/clouds/check_motion.py calibrate OUT/reviewed-manifest.json --output OUT/baseline-calibrated.json
```

Scoring reads one image pair at a time, plus one endpoint convergence image where needed, and retains
only the previous small moving/reference contexts. It records elapsed wall time and the process peak working
set in bytes. It does not retain a whole sequence in memory. GPU measurements in the report include
the last 32 frames' median `Clouds.*` scopes and total CPU/GPU times, with `memory`, including its
pools, `transientPool`, `cpuMemory` and process memory retained from renderer reports. Check the VRAM
budget before interpreting performance. Capture elapsed time includes GPU-lock waits; score time does
not include rendering. A renderer timeout or missing report supplies no valid frame timing.

The estimator smooths both patches with a fixed separable binomial filter, searches integer translations
within six display pixels using normalized correlation, then fits a continuous translation with
least squares and bilinear sampling. Gain and bias are nuisance variables for registration only;
photometric errors and edge strength use the unchanged display values. Constant patches, an aperture
ambiguity, non-finite inputs, search-boundary results and correlation below 0.85 are not valid offsets.
This is a local translation measurement, not a depth reconstruction or an optical-flow ground truth.
Nonrigid edges, occlusion and large displacement can be insufficient matches and must be reported as such.

The sharpness ratio projects the moving patch's unsmoothed display gradient onto the reference's,
summed over the reference's strongest edges, and divides by the reference's own gradient energy
there: how much of the reference's edge gradient the moving image reproduces in place and direction.
The edge mask is the top 20% of the *smoothed* reference gradient, so single-pixel rounding steps do not
select it. Both images are resampled by half the fitted offset in opposite directions, so bilinear
interpolation softens them equally. Independent noise in the moving image has no projection on the
reference's edges and does not raise the ratio; a visible blur lowers it. Local misplacement of an
edge inside the window lowers it as well. A contrast or gain change scales it; photometry guards that.

The ratio needs edges that 8-bit display rounding does not dominate. Rounding errs uniformly by up to
half a level per channel; its central-difference gradient has an rms length of 0.216 display levels per
pixel after the luminance weights. Were two renders' rounding independent, the ratio would read
1 / (1 + 0.216^2 / g^2), with g the reference's rms edge gradient (levels per pixel, rounding removed).
Sharpness is measured only where g is at least ten times that (2.16 levels per pixel), which keeps the
bias within 1%, a third of the 0.03 convergence tolerance. The reference alone decides this, so a
candidate cannot move a window in or out of the measurement. Below it the row reports
`sharpnessRatio: null`, `sharpnessAvailable: false`, the reason and `edgeGradientLsbPerPx`; its
offsets, shake, lag and photometry stay in every statistic. Shaded interiors and faint distant
banks typically fall below it: there, two converged histories score each other well below one in
both directions, and one noise realization moves the ratio by about the tolerance, so no ratio would
mean sharpness.

Per case, phase and distance group the JSON reports:

- Residual offsets, right/down positive, relative to the same-instant static image, in display pixels.
- Shake P90: the 90th percentile of the length of the change in residual offset between adjacent frames
  of the same window, in display px/frame. This matched-phase residual excludes sampling jitter shared
  by moving and reference images. It cannot establish how steady the displayed sequence looks.
  Gaps and invalid frames never form shake pairs.
- Displayed step P90: motion fitted directly between adjacent displayed frames on the 224-pixel
  context, including camera/wind motion, residual motion and any unremoved sampling jitter.
  `displayedExcessP90PxPerFrame` removes only the estimated physical scene flow. Neither number
  replaces residual shake; raw per-row vectors and valid step counts accompany both. In particular,
  read these numbers beside residual shake when diagnosing the no-DLSS chain.
- Signed lag: the negative projection of residual offset onto the reference's local motion direction,
  in pixels; positive trails the scene. Median, mean and P90 are reported. Direction is obtained from
  adjacent static references using a quarter-resolution fit on a 224-pixel sky context, supporting
  up to 64 display pixels/frame independently of the six-pixel residual fit. For unfiltered
  `pathtracer,tonemap` output, subtract the known displayed Halton displacement step before projecting
  lag. The ray offset is the negative image displacement, scaled from render pixels to display pixels.
  For camera-only translation with a pinned orientation and no wind or turn, use the analytic
  camera-translation direction at the window centre. Depth affects its speed, not its direction;
  this also avoids the angular error of subtracting a large jitter step from a small fitted motion.
  The image fit still supplies the speed estimate and the minimum-speed eligibility check.
  DLSS and TAA remove that camera jitter. The JSON retains the phase-matched observed reference flow,
  the jitter-corrected flow, the direction used for lag and its source. Unknown chains or missing sampling metadata
  leave direction unavailable instead of using the phase step as scene motion. Unavailable direction
  matches are counted. Identical actual camera and cloud time imply zero physical flow; stationary
  history noise must not invent a lag direction. Other speeds below 0.05 px/frame have no signed lag;
  after a stop, inspect residual
  offsets and their decay instead.
- Worst shake spikes with frame/window identifiers, sharpness ratios, aligned display error,
  luminance bias, valid/expected counts and invalid reasons. `sharpnessAvailable` counts the valid
  rows with a measured ratio and `sharpnessUnavailable` counts the rest by reason; sharpness P10 and
  median use the measured rows only. `offsetMaxPx` and absolute lag P90 expose tails. `byFrame`,
  `byDistance` and every raw offset remain available; `byPhase.moving` ends at frame 140 and
  `byPhase.afterStop` starts at frame 141.

For legacy manifests, save a new copy with `identity.samplingJitter` set to
`{"pattern":"halton-2-3","phases":32}` only after verifying that model in the pinned build.
Record the source manifest's path/hash and this annotation outside the repository. Never edit the
raw manifest to add it. Rescore both sides with the same scorer version and the same sampling model.

Fewer than 80% valid matches, no measured sharpness row, a sharpness P10 below 0.85, absent shake
pairs or failed convergence makes the case ineligible for an improvement claim. Missing metrics are
null, never zero. Native single-frame views have no shake measurement and use appearance eligibility
(coverage, sharpness and convergence) when compared. They serve as appearance references.

`calibrate` scores the original, then measures what two renders of one instant actually differ by.
The renderer is deterministic, so a repeat is byte-identical and supplies no spread. The capture's
endpoint pairs do: the reference and its convergence image are two converged histories of the same
pose, time and final sampling phase. A window's *choices* are each of its measured differences
(convergence image minus reference), as measured, added and subtracted: the difference stays where
the renders differed, and either render may be the one a candidate resembles. Calibration scores the
original once per choice, applying that choice to every moving patch, so every row is measured under
every choice (four scorings for two endpoint pairs). Separate renders differ independently, so 512
joint realizations then draw one choice per row, seeded with 1701, and are summarized from those row
measurements without further registration. Images are never rewritten. `comparisonCalibration`
records the method, per-window statistics of the differences (changed channel fraction, largest
change, luminance MAE), the number of choices, seed and realizations, each choice's summary and the
resulting allowances.

An allowance is twice the largest *worsening* observed, and zero if nothing got worse. Each row sees
both signs of every difference, so a fluctuation always shows its worsening side; a shift that every
choice shares in the improving direction is never granted as an allowance for a loss
(`largestImprovementNotGranted` records it). Case-level allowances take the largest worsening over
the joint realizations and keep the physical floors of 0.1 px for residual and lag and 0.002 for
aligned display error. Per window, the edge allowance is twice the largest sharpness loss of any of
the window's rows under any choice, and the shake allowance twice the largest worsening of the
window's own shake P90 over the joint realizations. A window whose registration is noise-limited must
not loosen the shake guard of a textured one. Calibrate the original once before examining a
candidate; never calibrate or tune allowances from candidate results. Comparison refuses an
uncalibrated baseline. Coverage, original match retention, convergence and the absolute 0.85
sharpness floor remain mandatory. Calibration that loses an original match, or whose sharpness
availability changes, fails visibly.

These allowances bound what converged renders of one instant differ by. A candidate whose moving
frames carry a different noise realization can exceed them without being worse: then read the raw
deltas, the per-window values and the candidate-own score rather than loosening a guard. An
unfiltered chain has almost no history to converge, so its endpoint pairs barely differ and its
allowances are near zero. A held-out realization checks the calibration without a candidate:

```powershell
py -3 tools/clouds/check_motion.py score OUT/reviewed-manifest.json --realization 9001 --output OUT/held-out.json
py -3 tools/clouds/check_motion.py compare OUT/baseline-calibrated.json OUT/held-out.json --output OUT/held-out-comparison.json
```

A held-out seed draws one choice per row on its own; it must differ from the calibration seed 1701,
which the command refuses. Its comparison should fail no guard beyond those the original fails against
itself (`compare` of the calibrated baseline with itself lists them; they are absolute floors). A seed
only redraws measured choices, so each row matches a calibrated measurement and the test exercises
the joint statistics. Independent captures of the same instants (longer histories) are the stronger
held-out evidence: score each pair in both directions with the same scorer, and add their differences
to the original's moving patches in place of the calibration's.

For a later candidate, capture its rebuilt executable and shaders into a **new** folder
at the identical settings and sample plan. Copy no candidate image over an original. Keep the reviewed
original manifest as the source of fixed rectangles and original stationary references. The pairing
command creates two candidate manifests without selecting new windows:

```powershell
py -3 tools/clouds/check_motion.py against-original OUT/reviewed-manifest.json CANDIDATE/manifest.json --output OUT/candidate-common.json --own-output OUT/candidate-own.json
py -3 tools/clouds/check_motion.py score OUT/candidate-own.json --output OUT/candidate-own-score.json
py -3 tools/clouds/check_motion.py score OUT/candidate-common.json --output OUT/candidate-score.json
py -3 tools/clouds/check_motion.py compare OUT/baseline-calibrated.json OUT/candidate-score.json --own-score OUT/candidate-own-score.json --output OUT/comparison.json
```

The common-reference manifest replaces only moving images, moving reports and their hashes, retaining
the original reference images, metadata, convergence evidence and windows. It records the candidate's
build identity and frame timings. The own-reference manifest checks the candidate against its own
stationary histories at the same windows. Comparison requires that own score, the same candidate
build, camera/time/sampling alignment and successful own-reference convergence and quality checks.
The candidate's own views must also keep every edge the original could measure (`candidateOwnEdges`):
a window whose converged edge gradient falls below the rounding bound is a lost edge, not a
skipped one. Inspect the candidate's full native views and matched edge/shade crops alongside the
originals.

Common-reference validation compares every original path tracer parameter by key. A missing original
key or a changed original value still fails. A new candidate parameter is allowed and disclosed, with
its value and frame, in `additionalCandidateParameters`. Its own-reference and convergence reports
must agree on the entire parameter set, including additions. Feature chains and post-processing
settings must continue to match exactly. Adding a tunable therefore needs no settings-check bypass.

New shader builds are expected to change image bytes. Hashes protect each stored image's identity;
they are not cross-build equality requirements. Prefix/continuous equality is a deterministic
within-build alignment check. Across builds, score the displayed differences against the immutable
original and also check the candidate's own converged views. Never relabel new stationary images as
the common original.

Comparison requires the same cases, frames, windows, original static-image hashes, actual cameras,
cloud times and sampling indices, and the same sharpness availability on every original row (the
common reference decides it). It rejects failed captures, reduced valid counts, loss of any
original valid pair, edges weakened beyond their window's allowance, worse offset P90 or maximum,
increased absolute mean, median or P90 signed lag, reduced lag counts, worse median aligned display
error, increased case shake P90 and increased shake P90 of any single window (`eachWindowShake`)
beyond their respective allowances. A lower shake number
from a blurred, frozen or trailing sequence therefore cannot pass by itself. A baseline with weak
edges or lost matches remains a measured deficiency: it is retained and may be repaired by a candidate
that passes the guards. Its own eligibility flag does not veto that repair. Comparison JSON always
includes raw baseline/candidate values and numeric deltas for each case, even if a quality guard
rejects the result. Missing deltas are null, not zero. Report insufficient original matches and their
counts when interpreting those differences; absent baseline shake is not evidence of zero shake.
The motion, offset, lag and photometry guards compare the candidate on the original valid matches.
`commonMatchDeltas` exposes that same-match comparison alongside the full-population `deltas`.
Recovering new matches therefore cannot dilute worse shaking on the old ones into an improvement.
These are conservative measurement guards, not a claim that the thresholds replace inspecting matched full views, edge and
shade crops, or a measured repeat noise floor.
