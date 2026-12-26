"""Deterministic, GPU-free examples for cloud motion scoring and capture contracts."""
import copy
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    spec = importlib.util.spec_from_file_location(
        "check_motion", Path(__file__).resolve().parents[1] / "clouds" / "check_motion.py")
    motion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(motion)

EVIDENCE = {}


def compare_reports(baseline, candidate, own=None):
    """A fixed fixture policy for isolated guard tests; real noise is calibrated below."""
    baseline = copy.deepcopy(baseline)
    if "comparisonCalibration" not in baseline:
        baseline["comparisonCalibration"] = {"cases": {c["name"]: {
            "tolerances": {**motion.METRIC_ALLOWANCES, "sharpnessP10Ratio": 0.02, "shakeP90PxPerFrame": 0.05},
            "edges": [{"frame": r["frame"], "window": r["window"], "tolerance": 0.02}
                      for r in c["rows"] if r.get("valid")],
            "windows": [{"window": w["id"], "shakeTolerance": 0.05} for w in c["windows"]]}
            for c in baseline["cases"]}}
    return motion.compare_reports(baseline, candidate, own)


def texture(dx=0, dy=0, size=96):
    y, x = np.mgrid[:size, :size].astype(float)
    x, y = x - dx, y - dy
    edge = 0.2 * np.tanh((x - 44 - 7 * np.sin(y / 13)) / 1.8)
    detail = 0.055 * np.sin(x / 3.1 + y / 5.3) + 0.04 * np.cos(y / 2.7 - x / 8.1)
    return 0.5 + edge + detail + 0.07 * np.exp(-((x - 62) ** 2 + (y - 28) ** 2) / 80)


TINT = None if np is None else np.array([0.94, 0.98, 1.0])


def faint(dx=0, dy=0, size=96):
    """Cloud detail a few display levels deep (contrast about 0.02), with fine structure."""
    y, x = np.mgrid[:size, :size].astype(float)
    x, y = x - dx, y - dy
    detail = np.sin(x / 2.3 + y / 3.7) + 0.8 * np.cos(y / 2.1 - x / 4.3) + 0.6 * np.sin(x / 1.9 - y / 5.3)
    return 140 + 3.6 * detail + 5 * np.tanh((x - 40 - 5 * np.sin(y / 11)) / 1.5)


def flat(dx=0, dy=0, size=96):
    """Shading of a few display levels without edges, like a cloud's shaded interior."""
    y, x = np.mgrid[:size, :size].astype(float)
    x, y = x - dx, y - dy
    return 120 + 3 * (np.sin(x / 13.1 + y / 17.3) + 0.8 * np.cos(y / 9.7 - x / 21.9))


def display(levels, seed, sigma=0.1):
    """An 8-bit RGB render of display levels: independent per-channel noise, then rounding."""
    rng = np.random.default_rng(seed)
    value = levels[..., None] * TINT + rng.normal(0, sigma, levels.shape + (3,))
    return np.clip(np.rint(value), 0, 255).astype(np.uint8)


def gaussian_blur(image, sigma=0.8):
    """A visible blur of a stored display image, rounded back to display levels."""
    kernel = np.exp(-np.arange(-3, 4) ** 2 / (2 * sigma * sigma))
    kernel /= kernel.sum()
    result = image.astype(np.float64)
    for axis in (0, 1):
        pad = [(0, 0)] * result.ndim
        pad[axis] = (3, 3)
        padded = np.pad(result, pad, mode="edge")
        result = sum(w * np.take(padded, range(i, i + result.shape[axis]), axis=axis) for i, w in enumerate(kernel))
    return np.clip(np.rint(result), 0, 255).astype(np.uint8) if image.dtype == np.uint8 else result


def dither(image, rng):
    """An independent +/-1 display level per channel, the noise the earlier calibration added."""
    return np.clip(image.astype(np.int16) + rng.choice([-1, 1], size=image.shape), 0, 255).astype(np.uint8)


def magnitude_ratio(reference, current):
    """The earlier statistic: gradient lengths on the reference's strongest unsmoothed gradients."""
    a, b = motion.gray(reference), motion.gray(current)
    ay, ax = np.gradient(a)
    by, bx = np.gradient(b)
    strength = np.hypot(ax, ay)[9:-9, 9:-9]
    mask = strength >= max(float(np.quantile(strength, 0.8)), 0.001)
    return float(np.hypot(bx, by)[9:-9, 9:-9][mask].sum() / strength[mask].sum())


LOW_CONTRAST = {"edge": (16, lambda dx, dy: 255 * texture(dx, dy)), "faint": (176, faint), "flat": (336, flat)}


def low_contrast_frame(shift, seed, blurred=None):
    """One display frame of a static view with a textured, a faint and a flat sky window."""
    canvas = np.full((224, 448, 3), 128, dtype=np.uint8)
    for n, (name, (x, levels)) in enumerate(LOW_CONTRAST.items()):
        patch = display(levels(*shift), seed * 10 + n)
        canvas[16:112, x:x + 96] = gaussian_blur(patch) if name == blurred else patch
    return canvas


def low_contrast_references(folder, frames=range(120, 126)):
    """Converged static histories and, at the endpoints, a second converged history of the instant."""
    folder.mkdir(parents=True)
    references = {}
    for i, index in enumerate(frames):
        path = folder / f"reference-{index}.ppm"
        motion.write_ppm(path, low_contrast_frame((0, 0), 500 + i))
        motion.write_json(path.with_suffix(".json"), report(160, 256 + index + 1 - 160))
        item = {"reference": str(path), "referenceReport": str(path.with_suffix(".json")),
                "hashes": {"reference": motion.digest(path), "referenceReport": motion.digest(path.with_suffix(".json"))}}
        if index in (frames[0], frames[-1]):
            check = folder / f"convergence-{index}.ppm"
            motion.write_ppm(check, low_contrast_frame((0, 0), 700 + i))
            motion.write_json(check.with_suffix(".json"), report(192, 256 + index + 1 - 192))
            item["convergence"] = {"image": str(check), "report": str(check.with_suffix(".json")),
                                   "imageSha256": motion.digest(check),
                                   "reportSha256": motion.digest(check.with_suffix(".json"))}
        references[index] = item
    return references


def low_contrast_case(folder, references, scale=1.0, seed=100, blurred=None):
    """A hold-like run: subpixel residual shake of `scale` times (0.012, 0.006) px, one render per frame."""
    folder.mkdir(parents=True)
    pairs = []
    for i, index in enumerate(sorted(references)):
        path = folder / f"moving-{index}.ppm"
        shift = (scale * 0.012 * (-1) ** index, scale * 0.006 * (-1) ** (index // 2))
        motion.write_ppm(path, low_contrast_frame(shift, seed + i, blurred))
        motion.write_json(path.with_suffix(".json"), report(index + 1, 256))
        pair = {"frame": index, "camera": "0,2000,0,0,2000,-1,60", "effectiveCloudTime": 0,
                "samplingIndex": 256 + index, "moving": str(path), "movingReport": str(path.with_suffix(".json")),
                **copy.deepcopy(references[index])}
        pair["hashes"].update({"moving": motion.digest(path), "movingReport": motion.digest(path.with_suffix(".json"))})
        pairs.append(pair)
    return {"schema": 1, "identity": {"kind": "synthetic, not a GPU baseline", "displaySize": [448, 224]}, "cases": [
        {"name": "hold-like", "pairs": pairs, "windows": [
            {"id": name, "x": x, "y": 16, "size": 96, "reviewedSky": True, "distance": name}
            for name, (x, _) in LOW_CONTRAST.items()]}]}


def sequence(residuals, blur=0, frozen=False):
    rows = []
    previous = None
    for frame, residual in enumerate(residuals):
        reference = texture(frame * 0.6, frame * 0.2)
        current = texture(0, 0) if frozen else texture(frame * 0.6 + residual[0], frame * 0.2 + residual[1])
        for _ in range(blur):
            current = motion.smooth(current)
        result = motion.register(reference, current)
        row = {"frame": frame, "window": "edge", **result}
        if previous is not None:
            flow = motion.register(previous, reference)
            row["referenceFlow"] = flow.get("offset") if flow["valid"] else None
        previous = reference
        rows.append(row)
    return {"name": "synthetic", "windows": [{"id": "edge", "x": 0, "y": 0, "size": 96}],
            "frames": list(range(len(rows))), "rows": rows, "summary": motion.summarize(rows, len(rows))}


def report(frames=160, first=256, wind=0, cloud_time=0):
    params = {k: {"value": v} for k, v in {
        "accumulate": False, "spp": 1, "cloudWindStep": wind, "cloudTime": cloud_time,
        "captureFrame": first, "captureReset": False, "cloudMarch": 1}.items()}
    return {"passed": True, "errors": [], "frames": [{"validationErrors": []} for _ in range(frames)],
            "captureSampling": {"firstFrameIndex": first, "measuredFrames": frames, "warmupFrames": 0,
                                "resetAfterStreaming": True, "simulationStep": 0},
            "features": [{"name": "raytracing", "parameters": params,
                          "status": {"nextSamplingFrameIndex": first + frames}}],
            "finalCamera": "0,2000,0,0,2000,-1,60"}


def fixture(folder, frame_count=8, display_size=(224, 224)):
    pairs = []
    for index in range(120, 120 + frame_count):
        pair = {"frame": index, "camera": "0,2000,0,0,2000,-1,60", "effectiveCloudTime": 0,
                "samplingIndex": 256 + index, "hashes": {}}
        width, height = display_size
        image = np.zeros((height, width, 3), dtype=np.uint8)
        patch = (texture((index - 120) * 0.6, 0) * 255).astype(np.uint8)
        image[16:112, 64:160] = patch[..., None]
        for kind, measured in (("moving", index + 1), ("reference", 160)):
            path = folder / f"{kind}-{index}.ppm"
            motion.write_ppm(path, image)
            motion.write_json(path.with_suffix(".json"), report(measured, 256 + index + 1 - measured))
            pair[kind], pair[kind + "Report"] = str(path), str(path.with_suffix(".json"))
            pair["hashes"][kind] = motion.digest(path)
            pair["hashes"][kind + "Report"] = motion.digest(path.with_suffix(".json"))
        if index in (120, 119 + frame_count):
            path = folder / f"convergence-{index}.ppm"
            motion.write_ppm(path, image)
            motion.write_json(path.with_suffix(".json"), report(192, 256 + index + 1 - 192))
            pair["convergence"] = {"image": str(path), "report": str(path.with_suffix(".json")),
                                   "imageSha256": motion.digest(path),
                                   "reportSha256": motion.digest(path.with_suffix(".json"))}
        pairs.append(pair)
    return {"schema": 1, "identity": {"kind": "synthetic, not a GPU baseline", "displaySize": list(display_size)}, "cases": [
        {"name": "synthetic", "pairs": pairs, "windows": [
            {"id": "edge", "x": 64, "y": 16, "size": 96, "reviewedSky": True, "distance": "synthetic"}]}]}


@unittest.skipIf(np is None, "cloud motion scoring requires NumPy")
class CloudMotion(unittest.TestCase):
    def test_calibration_never_turns_a_gain_into_a_loss_allowance(self):
        stable = sequence([(0, 0)] * 6)

        def realization(sharpness_change, offset_change):
            result = copy.deepcopy(stable)
            for row in result["rows"]:
                row["sharpnessRatio"] += sharpness_change
                row["offset"] = [row["offset"][0] + offset_change * (-1) ** row["frame"], row["offset"][1]]
            result["summary"] = motion.summarize(result["rows"], 6)
            return {"cases": [result]}

        # Every choice, added or subtracted, reads sharper and shakes more: only the shake may widen
        # its allowance, and only by what the joint realizations actually showed.
        combinations = [realization(0.1 + 0.01 * i, 0.01 * (-1) ** i) for i in range(4)]
        calibrated = motion.calibrate_report({"cases": [stable]}, combinations)
        case = calibrated["comparisonCalibration"]["cases"]["synthetic"]
        self.assertEqual(case["tolerances"]["sharpnessP10Ratio"], 0)
        self.assertGreater(case["largestImprovementNotGranted"]["sharpnessP10Ratio"], 0.1)
        self.assertTrue(all(edge["tolerance"] == 0 and edge["largestGainNotGranted"] > 0.1 for edge in case["edges"]))
        self.assertAlmostEqual(case["tolerances"]["shakeP90PxPerFrame"], 2 * case["largestWorsening"]["shakeP90PxPerFrame"])
        self.assertLessEqual(case["largestWorsening"]["shakeP90PxPerFrame"], 0.04 + 1e-9)  # two opposite 0.01 px moves
        self.assertGreater(case["windows"][0]["shakeTolerance"], 0)
        self.assertEqual(calibrated["comparisonCalibration"]["realizations"], motion.CALIBRATION_REALIZATIONS)
        weaker = realization(-0.01, 0)
        self.assertIn("eachEdge", motion.compare_reports(calibrated, weaker)[0]["failedGuards"])
        with self.assertRaisesRegex(ValueError, "calibration"):
            motion.compare_reports({"cases": [stable]}, {"cases": [stable]})
        with self.assertRaisesRegex(ValueError, "added and subtracted"):
            motion.calibrate_report({"cases": [stable]}, combinations[:1])
        EVIDENCE["gainNotGranted"] = {k: case[k] for k in ("tolerances", "largestWorsening", "largestImprovementNotGranted")}

    def test_low_contrast_sharpness_reads_neither_noise_nor_rounding_as_edges(self):
        # Fine detail a few display levels deep still carries a measurable edge.
        first, second = display(faint(), 1), display(faint(), 2)
        forward, reverse = motion.register(first, second), motion.register(second, first)
        self.assertLess(forward["contrast"], 0.03)
        self.assertGreater(forward["edgeGradientLsbPerPx"], motion.EDGE_GRADIENT_MIN_LSB)
        for result in (forward, reverse):
            self.assertTrue(result["sharpnessAvailable"])
            self.assertAlmostEqual(result["sharpnessRatio"], 1, delta=0.03)
        noisy = [motion.register(first, dither(first, np.random.default_rng(s)))["sharpnessRatio"] for s in range(8)]
        earlier = [magnitude_ratio(first, dither(first, np.random.default_rng(s))) for s in range(8)]
        self.assertLess(np.mean(noisy), 1.005)  # zero-mean noise has no projection on the reference's edges
        self.assertGreater(np.mean(earlier), 1.015)  # the earlier length ratio read the noise as edges
        blurred = gaussian_blur(first)
        self.assertLess(motion.register(first, blurred)["sharpnessRatio"], 0.95)
        both = [motion.register(first, dither(blurred, np.random.default_rng(s)))["sharpnessRatio"] for s in range(8)]
        self.assertLess(max(both), 0.95)
        # Shading without edges has no reliable sharpness; its offset and photometry remain.
        shade, other = display(flat(), 1), display(flat(), 2)
        result = motion.register(shade, other)
        self.assertTrue(result["valid"])
        self.assertFalse(result["sharpnessAvailable"])
        self.assertIsNone(result["sharpnessRatio"])
        self.assertIn("8-bit", result["sharpnessReason"])
        self.assertLess(result["edgeGradientLsbPerPx"], motion.EDGE_GRADIENT_MIN_LSB)
        self.assertLess(result["alignedMae"], 0.002)
        self.assertLess(max(magnitude_ratio(shade, other), magnitude_ratio(other, shade)), 0.97)
        summary = motion.summarize([{"frame": 0, "window": "flat", **result}], 1)
        self.assertEqual((summary["sharpnessAvailable"], summary["sharpnessP10Ratio"], summary["eligible"]), (0, None, False))
        self.assertEqual(summary["sharpnessUnavailable"], {result["sharpnessReason"]: 1})
        EVIDENCE["lowContrast"] = {"forward": forward["sharpnessRatio"], "reverse": reverse["sharpnessRatio"],
                                   "contrast": forward["contrast"], "edgeGradientLsb": forward["edgeGradientLsbPerPx"],
                                   "noiseMean": float(np.mean(noisy)), "earlierNoiseMean": float(np.mean(earlier)),
                                   "blurPlusNoiseMax": max(both), "flat": result}

    def test_convergence_needs_both_directions(self):
        first, second = display(faint(), 3), display(faint(), 4)
        self.assertTrue(motion.convergence_row(first, second)["converged"])
        # Noise in the second history raises its own gradient energy: only the reverse sees it.
        reference = motion.gray(first)
        noisy = reference + np.random.default_rng(10).normal(0, 0.55 / 255, reference.shape)
        row = motion.convergence_row(reference, noisy)
        self.assertLess(row["alignedMae"], 0.002)
        self.assertAlmostEqual(row["sharpnessRatio"], 1, delta=0.03)
        self.assertLess(row["sharpnessReverse"], 0.97)
        self.assertFalse(row["converged"])
        shade = motion.convergence_row(display(flat(), 3), display(flat(), 4))
        self.assertTrue(shade["converged"])
        self.assertFalse(shade["sharpnessAvailable"])
        EVIDENCE["convergenceBothDirections"] = {"forward": row["sharpnessRatio"], "reverse": row["sharpnessReverse"]}

    def test_convergence_rejects_one_sided_sharpness_in_either_order(self):
        # Independent 8-bit noise moves just one history above the detection threshold.
        first = display((faint() - 140) * 0.76 + 140, 1)
        noise = np.random.default_rng(10).normal(0, 0.6, first.shape)
        second = np.clip(np.rint(first.astype(float) + noise), 0, 255).astype(np.uint8)
        forward = motion.convergence_row(first, second)
        reverse = motion.convergence_row(second, first)
        self.assertFalse(forward["sharpnessAvailable"])
        self.assertTrue(reverse["sharpnessAvailable"])
        self.assertLess(forward["sharpnessReverse"], 1 - motion.CONVERGENCE_SHARPNESS)
        for result in (forward, reverse):
            self.assertTrue(result["valid"])
            self.assertLess(result["alignedMae"], 0.002)
            self.assertLess(np.linalg.norm(result["offset"]), 0.1)
            self.assertFalse(result["converged"])

    def test_one_sided_sharpness_disqualifies_the_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = fixture(Path(tmp), frame_count=2, display_size=(448, 224))
            case = manifest["cases"][0]
            case["windows"].append({"id": "boundary", "x": 224, "y": 16, "size": 96,
                                    "reviewedSky": True, "distance": "faint"})
            first = display((faint() - 140) * 0.76 + 140, 1)
            for pair in case["pairs"]:
                for kind in ("moving", "reference"):
                    image = motion.read_ppm(pair[kind]).copy()
                    image[16:112, 224:320] = first
                    motion.write_ppm(pair[kind], image)
                    pair["hashes"][kind] = motion.digest(pair[kind])
                check = pair["convergence"]
                motion.write_ppm(check["image"], image)
                check["imageSha256"] = motion.digest(check["image"])
            self.assertTrue(motion.score_manifest(manifest)["cases"][0]["summary"]["eligible"])

            check = case["pairs"][0]["convergence"]
            image = motion.read_ppm(check["image"]).copy()
            noise = np.random.default_rng(10).normal(0, 0.6, first.shape)
            image[16:112, 224:320] = np.clip(np.rint(first.astype(float) + noise), 0, 255)
            motion.write_ppm(check["image"], image)
            check["imageSha256"] = motion.digest(check["image"])
            summary = motion.score_manifest(manifest)["cases"][0]["summary"]
            self.assertFalse(summary["convergencePassed"])
            self.assertFalse(summary["eligible"])

    def test_low_contrast_case_calibrates_from_converged_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            references = low_contrast_references(folder / "references")
            manifest = low_contrast_case(folder / "original", references)
            source, output = folder / "original.json", folder / "calibrated.json"
            motion.write_json(source, manifest)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(motion.main(["calibrate", str(source), "--output", str(output)]), 0)
            calibrated = motion.read_json(output)
            baseline = calibrated["cases"][0]
            self.assertTrue(baseline["summary"]["eligible"])
            self.assertEqual(baseline["summary"]["sharpnessUnavailable"], {"edge gradient below 10x 8-bit rounding": 6})
            self.assertEqual(sum(r["window"] == "flat" and r["valid"] and r["offset"] is not None
                                 for r in baseline["rows"]), 6)
            calibration = calibrated["comparisonCalibration"]
            fields = calibration["fields"]["hold-like"]["faint"]
            self.assertTrue(all(0 < item["changedChannelFraction"] < 0.3 for item in fields))
            self.assertEqual(calibration["combinations"], 4)  # two converged pairs, each added and subtracted

            def compared(name, **variant):
                candidate = motion.score_manifest(low_contrast_case(folder / name, references, **variant))
                return motion.compare_reports(calibrated, candidate)[0]

            outcomes = {"heldOut": compared("held-out", seed=300), "blurredFaint": compared("blur", blurred="faint"),
                        "doubledShake": compared("double", scale=2.0)}
            self.assertEqual(outcomes["heldOut"]["failedGuards"], [])
            self.assertTrue(outcomes["heldOut"]["accepted"])
            self.assertIn("eachEdge", outcomes["blurredFaint"]["failedGuards"])
            self.assertIn("eachWindowShake", outcomes["doubledShake"]["failedGuards"])
            seeded = folder / "realization.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(motion.main(["score", str(source), "--realization", str(motion.HELD_OUT_SEED),
                                              "--output", str(seeded)]), 0)
            self.assertEqual(motion.compare_reports(calibrated, motion.read_json(seeded))[0]["failedGuards"], [])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(motion.main(["score", str(source), "--realization", str(motion.CALIBRATION_SEED),
                                              "--output", str(folder / "reused.json")]), 1)
            missing = motion.score_manifest(low_contrast_case(folder / "missing", references, seed=300))
            row = next(r for r in missing["cases"][0]["rows"] if r["window"] == "faint")
            row.update({"valid": False, "reason": "mismatch"})
            missing["cases"][0]["summary"] = motion.summarize(missing["cases"][0]["rows"], 18)
            self.assertIn("sameMatches", motion.compare_reports(calibrated, missing)[0]["failedGuards"])
            EVIDENCE["lowContrastCalibration"] = {
                "windows": calibration["cases"]["hold-like"]["windows"],
                "tolerances": calibration["cases"]["hold-like"]["tolerances"],
                "outcomes": {k: {"failedGuards": v["failedGuards"], "windowShake": v["windowShake"]}
                             for k, v in outcomes.items()}}

    def test_visible_gradient_loss_is_measured_before_registration_smoothing(self):
        original = texture()
        blurred = gaussian_blur(original)
        result = motion.register(original, blurred)
        gy, gx = np.gradient(original)
        by, bx = np.gradient(blurred)
        sy, sx = np.gradient(motion.smooth(original))
        inner = (slice(9, -9), slice(9, -9))
        strength = np.hypot(sx, sy)[inner]
        mask = strength >= np.quantile(strength, 0.8)
        actual = (bx * gx + by * gy)[inner][mask].sum() / (gx * gx + gy * gy)[inner][mask].sum()
        self.assertAlmostEqual(result["sharpnessRatio"], actual, delta=0.005)
        self.assertLess(result["sharpnessRatio"], 0.96)
        EVIDENCE["visibleSigma0_8Blur"] = {"actualDisplayRatio": float(actual), "reported": result}

    def test_phase_jitter_does_not_supply_the_scene_direction(self):
        identity = {"displaySize": [1920, 1080], "renderScale": 0.667,
                    "samplingJitter": {"pattern": "halton-2-3", "phases": 32}}
        reports = [report(frames=121 + i, first=256) for i in range(2)]
        for r in reports:
            r["features"].append({"name": "tonemap", "parameters": {}})
        jitter = [motion.sampling_displacement(r, identity) for r in reports]
        np.testing.assert_allclose(jitter[0], [-0.09375 * 1920 / 1281, -(17 / 27 - 0.5) * 1080 / 720])
        np.testing.assert_allclose(np.subtract(jitter[1], jitter[0]), [0.25 * 1920 / 1281, -0.5])
        physical = np.array([0.6, 0.2])
        y, x = np.mgrid[:224, :224].astype(float)
        rng = np.random.default_rng(42)
        centers, widths, amplitudes = rng.uniform(40, 180, (30, 2)), rng.uniform(6, 20, 30), rng.uniform(-0.15, 0.15, 30)

        def field(dx, dy):
            return 0.5 + sum(a * np.exp(-((x - dx - cx) ** 2 + (y - dy - cy) ** 2) / (2 * s * s))
                             for (cx, cy), s, a in zip(centers, widths, amplitudes))

        patches = [field(*(np.array(jitter[i]) + i * physical)) for i in range(2)]
        observed = motion.reference_flow(*patches)
        corrected = motion.scene_flow(observed, *jitter)
        np.testing.assert_allclose(corrected, physical, atol=0.1)
        residual = [-1.2, -0.4]
        row = {"frame": 1, "window": "edge", **motion.register(texture(), texture(*residual)),
               "referenceFlow": corrected, "displayedFlow": observed}
        summary = motion.summarize([row], 1)
        self.assertAlmostEqual(summary["signedLagMedianPx"], np.linalg.norm(residual), delta=0.1)
        self.assertGreater(summary["displayedStepP90PxPerFrame"], np.linalg.norm(physical))
        self.assertIsNone(motion.scene_flow(observed, None, None))
        self.assertEqual(motion.scene_flow(observed, *jitter, stationary=True), [0, 0])
        unknown = copy.deepcopy(identity)
        del unknown["samplingJitter"]
        self.assertIsNone(motion.sampling_displacement(reports[0], unknown))
        identity["caseDefinitions"] = {"fly": motion.CASES["fly"]}
        definition = {"x": 1200, "y": 588, "size": 96}
        previous = motion.FLY
        current = "0,2000.159968,-7.9984,0,2100.159968,-5007.9984,60"
        direction = motion.translation_direction("fly", previous, current, definition, identity)
        np.testing.assert_allclose(direction, physical / np.linalg.norm(physical), atol=0.001)
        self.assertIsNone(motion.translation_direction("unknown", previous, current, definition, identity))
        self.assertIsNone(motion.translation_direction("fly", previous, previous, definition, identity))
        row["referenceFlow"] = (np.array(direction) * np.linalg.norm(corrected)).tolist()
        self.assertAlmostEqual(motion.summarize([row], 1)["signedLagMedianPx"], np.linalg.norm(residual), delta=0.01)
        EVIDENCE["phaseJitter"] = {"samplingDisplacements": jitter, "observed": observed,
                                  "sceneFlow": corrected, "truth": physical.tolist(), "summary": summary}

    def test_candidate_additions_are_disclosed_only_for_common_references(self):
        moving, reference = report(), report()
        moving["features"][0]["parameters"]["newCloudControl"] = {"value": 0.5}
        with self.assertRaisesRegex(ValueError, "settings"):
            motion.validate_pair(moving, reference)
        self.assertEqual(motion.validate_pair(moving, reference, common_reference=True), {"newCloudControl": 0.5})
        removed = copy.deepcopy(moving)
        del removed["features"][0]["parameters"]["cloudMarch"]
        with self.assertRaisesRegex(ValueError, "settings"):
            motion.validate_pair(removed, reference, common_reference=True)
        changed = copy.deepcopy(moving)
        changed["features"][0]["parameters"]["cloudMarch"]["value"] = 2
        with self.assertRaisesRegex(ValueError, "settings"):
            motion.validate_pair(changed, reference, common_reference=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "original").mkdir()
            (folder / "candidate").mkdir()
            original, candidate = fixture(folder / "original", 2), fixture(folder / "candidate", 2)
            for pair in candidate["cases"][0]["pairs"]:
                for kind in ("movingReport", "referenceReport", "convergence"):
                    path = pair[kind] if kind != "convergence" else pair[kind]["report"]
                    data = motion.read_json(path)
                    data["features"][0]["parameters"]["newCloudControl"] = {"value": 0.5}
                    motion.write_json(path, data)
                    if kind == "convergence":
                        pair[kind]["reportSha256"] = motion.digest(path)
                    else:
                        pair["hashes"][kind] = motion.digest(path)
            common, own = motion.against_original(original, candidate)
            common_score, own_score = motion.score_manifest(common), motion.score_manifest(own)
            self.assertEqual(common_score["cases"][0]["additionalCandidateParameters"], [
                {"frame": frame, "parameters": {"newCloudControl": 0.5}} for frame in (120, 121)])
            self.assertEqual(own_score["cases"][0]["additionalCandidateParameters"], [])

    def test_prepare_and_offline_outputs_preserve_input_and_existing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = fixture(folder, frame_count=1)
            source, output = folder / "manifest.json", folder / "reviewed.json"
            motion.write_json(source, manifest)
            original = source.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(motion.main(["prepare", str(source), "--output", str(output)]), 0)
            self.assertEqual(source.read_bytes(), original)
            saved = output.read_bytes()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(motion.main(["prepare", str(source), "--output", str(source)]), 1)
                self.assertEqual(motion.main(["score", str(source), "--output", str(output)]), 1)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(output.read_bytes(), saved)

    def test_known_subpixel_offsets(self):
        examples = []
        for dx, dy in [(0, 0), (2, -1), (-2.25, 1.4), (0.1, -0.3), (0.35, 0.65),
                       (0.6, -0.45), (1.05, 0.2), (-0.4, -0.75)]:
            result = motion.register(texture(), texture(dx, dy))
            self.assertTrue(result["valid"], result)
            np.testing.assert_allclose(result["offset"], [dx, dy], atol=0.1)
            examples.append({"truth": [dx, dy], "recovered": result["offset"]})
        EVIDENCE["knownOffsets"] = examples

    def test_stationary_and_shake(self):
        # Scene motion is present in both sequences; only residual offsets shake.
        stable = sequence([(0, 0)] * 8)
        shaken = sequence([((-1) ** i * 0.7, 0) for i in range(8)])
        self.assertLess(stable["summary"]["shakeP90PxPerFrame"], 0.01)
        self.assertAlmostEqual(shaken["summary"]["shakeP90PxPerFrame"], 1.4, delta=0.1)
        self.assertEqual(shaken["summary"]["shakePairs"], 7)
        self.assertTrue(stable["summary"]["eligible"])
        EVIDENCE["stable"], EVIDENCE["shaken"] = stable["summary"], shaken["summary"]

    def test_trailing_and_frozen_are_not_improvements(self):
        stable = sequence([(0, 0)] * 8)
        trailing = sequence([(-1.2, -0.4)] * 8)
        frozen = sequence([(0, 0)] * 8, frozen=True)
        self.assertAlmostEqual(trailing["summary"]["signedLagMedianPx"], np.hypot(1.2, 0.4), delta=0.1)
        for bad in (trailing, frozen):
            result = compare_reports({"cases": [stable]}, {"cases": [bad]})[0]
            self.assertFalse(result["accepted"], result)
            self.assertFalse(result["checks"]["lag"])
        EVIDENCE["trailing"], EVIDENCE["frozen"] = trailing["summary"], frozen["summary"]

    def test_blur_is_not_an_improvement(self):
        stable = sequence([(0, 0)] * 8)
        mild = sequence([(0, 0)] * 8, blur=1)
        blurred = sequence([(0, 0)] * 8, blur=12)
        self.assertLess(blurred["summary"]["sharpnessP10Ratio"], 0.85)
        self.assertFalse(blurred["summary"]["eligible"])
        result = compare_reports({"cases": [stable]}, {"cases": [blurred]})[0]
        self.assertFalse(result["accepted"])
        self.assertFalse(result["checks"]["sharpness"])
        self.assertFalse(compare_reports({"cases": [stable]}, {"cases": [mild]})[0]["checks"]["eachEdge"])
        EVIDENCE["blurred"] = blurred["summary"]
        EVIDENCE["mildBlur"] = mild["summary"]

    def test_invalid_untextured_and_aperture(self):
        self.assertEqual(motion.register(np.ones((96, 96)), np.ones((96, 96)))["reason"], "untextured")
        straight = np.tile(np.linspace(0, 1, 96), (96, 1))
        self.assertEqual(motion.register(straight, straight)["reason"], "aperture")
        rng = np.random.default_rng(123)
        self.assertFalse(motion.register(texture(), rng.random((96, 96)))["valid"])
        self.assertFalse(motion.register(texture(), texture(12, 0))["valid"])
        for invalid in (np.ones((95, 96)), np.ones((8, 8)), np.full((96, 96), np.nan)):
            with self.assertRaises(ValueError):
                motion.register(texture(), invalid)

    def test_weak_baseline_can_be_repaired_without_hiding_findings(self):
        stable = sequence([(0, 0)] * 8)
        blurred = sequence([(0, 0)] * 8, blur=12)
        fewer = copy.deepcopy(stable)
        for index in (2, 5):
            fewer["rows"][index] = {"frame": index, "window": "edge", "valid": False, "reason": "untextured"}
        fewer["summary"] = motion.summarize(fewer["rows"], 8)
        for baseline in (blurred, fewer):
            self.assertFalse(baseline["summary"]["eligible"])
            result = compare_reports({"cases": [baseline]}, {"cases": [stable]})[0]
            self.assertTrue(result["accepted"], result)
            self.assertFalse(result["baselineEligible"])
            self.assertTrue(result["candidateEligible"])
            for key in ("valid", "sharpnessP10Ratio"):
                self.assertEqual(result["deltas"][key]["baseline"], baseline["summary"][key])
            self.assertGreater(result["deltas"]["sharpnessP10Ratio"]["delta"] +
                               result["deltas"]["valid"]["delta"], 0)
        rejected = compare_reports({"cases": [stable]}, {"cases": [blurred]})[0]
        self.assertFalse(rejected["accepted"])
        self.assertLess(rejected["deltas"]["sharpnessP10Ratio"]["delta"], 0)
        EVIDENCE["weakBaselineRecovery"] = result
        EVIDENCE["rejectedBlurDeltas"] = rejected

    def test_match_loss_and_gaps_cannot_hide_shake(self):
        stable = sequence([(0, 0)] * 8)
        fewer = copy.deepcopy(stable)
        fewer["rows"][3] = {"frame": 3, "window": "edge", "valid": False, "reason": "untextured"}
        fewer["summary"] = motion.summarize(fewer["rows"], 8)
        self.assertEqual(fewer["summary"]["shakePairs"], 5)
        result = compare_reports({"cases": [stable]}, {"cases": [fewer]})[0]
        self.assertFalse(result["checks"]["coverage"])
        self.assertFalse(result["checks"]["sameMatches"])
        empty = motion.summarize([], 8)
        self.assertIsNone(empty["shakeP90PxPerFrame"])
        self.assertFalse(empty["eligible"])
        gapped = motion.summarize([stable["rows"][0], stable["rows"][2]], 2)
        self.assertEqual(gapped["shakePairs"], 0)
        EVIDENCE["fewerMatches"] = fewer["summary"]

    def test_new_matches_cannot_dilute_worse_shake_on_original_matches(self):
        original = sequence([(1 if i == 8 else 0, 0) for i in range(20)])
        candidate = sequence([(2 if i == 8 else 0, 0) for i in range(20)])
        original["rows"][16:] = [{"frame": i, "window": "edge", "valid": False, "reason": "untextured"}
                                  for i in range(16, 20)]
        original["summary"] = motion.summarize(original["rows"], 20)
        result = compare_reports({"cases": [original]}, {"cases": [candidate]})[0]
        self.assertLess(result["deltas"]["shakeP90PxPerFrame"]["delta"], 0)
        self.assertGreater(result["commonMatchDeltas"]["shakeP90PxPerFrame"]["delta"], 0)
        self.assertFalse(result["checks"]["shake"])
        self.assertFalse(result["accepted"])
        EVIDENCE["newMatchesCannotHideShake"] = result

    def test_smaller_residuals_do_not_hide_new_signed_lag(self):
        noisy = sequence([((-1) ** i * 0.7, 0) for i in range(16)])
        trailing = sequence([(-0.4, -0.13)] * 16)
        self.assertLess(trailing["summary"]["offsetP90Px"], noisy["summary"]["offsetP90Px"])
        result = compare_reports({"cases": [noisy]}, {"cases": [trailing]})[0]
        self.assertFalse(result["checks"]["lag"])
        self.assertFalse(result["accepted"])

    def test_photometry_and_area_are_guards(self):
        stable = sequence([(0, 0)] * 8)
        bright = copy.deepcopy(stable)
        bright["rows"][0] = {**bright["rows"][0], **motion.register(texture(), texture() + 0.1)}
        self.assertAlmostEqual(bright["rows"][0]["lumaBias"], 0.1)
        for row in bright["rows"]:
            row["alignedMae"] = 0.1
        bright["summary"] = motion.summarize(bright["rows"], 8)
        self.assertFalse(compare_reports({"cases": [stable]}, {"cases": [bright]})[0]["checks"]["photometry"])
        changed = copy.deepcopy(stable)
        changed["windows"][0]["x"] = 1
        with self.assertRaisesRegex(ValueError, "area"):
            compare_reports({"cases": [stable]}, {"cases": [changed]})

    def test_sampling_clock_and_report_validation(self):
        moving = report(frames=124, wind=0.5, cloud_time=62)
        reference = report(frames=160, first=220, cloud_time=62)
        motion.validate_report(moving, 124, 256, 0.5)
        motion.validate_report(reference, 160, 220)
        motion.validate_pair(moving, reference)
        invalids = []
        for key, value in [("passed", False), ("errors", ["bad"]), ("deviceLost", True)]:
            bad = copy.deepcopy(moving)
            bad[key] = value
            invalids.append(bad)
        bad = copy.deepcopy(moving)
        bad["frames"][1]["validationErrors"] = ["bad barrier"]
        invalids.append(bad)
        bad = copy.deepcopy(moving)
        bad["captureSampling"]["firstFrameIndex"] = 0
        invalids.append(bad)
        bad = copy.deepcopy(moving)
        bad["features"][0]["status"]["nextSamplingFrameIndex"] -= 1
        invalids.append(bad)
        bad = copy.deepcopy(moving)
        bad["captureSampling"]["warmupFrames"] = 4
        invalids.append(bad)  # clock was not reset by captureReset
        bad = copy.deepcopy(moving)
        bad["clusterStreaming"] = {"settled": False}
        invalids.append(bad)
        bad = copy.deepcopy(moving)
        del bad["frames"][1]["validationErrors"]
        invalids.append(bad)
        bad = copy.deepcopy(moving)
        bad["features"].append({"name": "dlss", "status": {"created": False}})
        invalids.append(bad)
        for invalid in invalids:
            with self.assertRaises(ValueError):
                motion.validate_report(invalid, 124, 256, 0.5)

    def test_mismatched_pose_time_phase_settings_and_chain(self):
        moving, reference = report(), report(first=256)
        for kind in ("pose", "time", "phase", "wind", "settings", "chain"):
            bad = copy.deepcopy(reference)
            if kind == "pose":
                bad["finalCamera"] = "0.1,2000,0,0.1,2000,-1,60"
            elif kind == "time":
                bad["features"][0]["parameters"]["cloudTime"]["value"] = 0.1
            elif kind == "phase":
                bad["features"][0]["status"]["nextSamplingFrameIndex"] += 1
            elif kind == "wind":
                bad["features"][0]["parameters"]["cloudWindStep"]["value"] = 0.5
            elif kind == "settings":
                bad["features"][0]["parameters"]["cloudMarch"]["value"] = 2
            else:
                bad["features"].append({"name": "dlss"})
            with self.assertRaises(ValueError, msg=kind):
                motion.validate_pair(moving, bad)

    def test_ppm_roundtrip_and_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.ppm"
            image = np.arange(96 * 96 * 3, dtype=np.uint8).reshape(96, 96, 3)
            motion.write_ppm(path, image)
            np.testing.assert_array_equal(motion.read_ppm(path), image)
            for raw in (b"P3\n96 96\n255\n", b"P6\n96 96\n255\nabc", b"P6\n-1 2\n255\n"):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    motion.read_ppm(path)

    def test_frame_ranges_and_memory_instrumentation(self):
        self.assertEqual(motion.scored_frames("fly"), [120, 121, 122, 123])
        self.assertEqual(motion.scored_frames("stop"), list(range(136, 149)))
        self.assertEqual(motion.scored_frames("day"), [159])
        self.assertEqual(motion.scored_frames("stop", "120:124"), [120, 121, 122, 123])
        self.assertEqual(motion.parse_frames("120:124,139:142"), [120, 121, 122, 123, 139, 140, 141])
        self.assertGreater(motion.peak_working_set(), 0)
        for bad in ("-1", "10001", "5:3"):
            with self.assertRaises(ValueError):
                motion.parse_frames(bad)

    def test_ground_controls_hold_height_and_measure_horizontal_speed(self):
        _, direction, _ = motion.camera_values(motion.GROUND)
        right = np.array([1000.0, 0, 300.0]) / np.hypot(1000, 300)
        up = np.cross(right, direction)
        for name, speed in (("travel", 30), ("drive", 0.5)):
            local = np.array([float(v) for v in motion.CASES[name][2].split(",")[:3]])
            step = right * local[0] + up * local[1] + direction * local[2]
            self.assertAlmostEqual(step[1], 0, delta=1e-7)
            self.assertAlmostEqual(np.linalg.norm(step), speed, delta=1e-7)
            for frame in (80, 120, 140, 148):
                moves = min(max(frame - 80, 0), 60)
                eye = np.array([0, 1.7, 0]) + step * moves
                target = eye + direction
                p = report()
                p["finalCamera"] = ",".join(str(v) for v in (*eye, *target, 60))
                motion.validate_ground_camera(p, frame, speed)
                for offset in (np.array([0, 1, 0]), np.array([1, 0, 0])):
                    bad_eye = eye + offset
                    p["finalCamera"] = ",".join(str(v) for v in (*bad_eye, *(bad_eye + direction), 60))
                    with self.assertRaisesRegex(ValueError, "ground camera"):
                        motion.validate_ground_camera(p, frame, speed)

    def test_frozen_build_revision_is_verified_not_taken_from_current_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            binary, provenance = folder / "aircli.exe", folder / "frozen-build.json"
            binary.write_bytes(b"test executable payload")
            shader_identity = {"test.dxil": "test shader hash"}
            motion.write_json(provenance, {"originalIdentity": {"revision": "original-source-revision",
                              "aircliSha256": motion.digest(binary), "shaderIdentity": shader_identity}})
            self.assertEqual(motion.build_revision(binary, shader_identity, provenance), "original-source-revision")
            with self.assertRaisesRegex(ValueError, "provenance"):
                motion.build_revision(binary, {}, provenance)
            binary.write_bytes(b"different build")
            with self.assertRaisesRegex(ValueError, "provenance"):
                motion.build_revision(binary, shader_identity, provenance)

    def test_reference_replays_float_moves_before_static_hold(self):
        base, movement, _ = motion.case_arguments("fly")
        for frame, moves in ((80, 0), (81, 1), (120, 40), (139, 59), (140, 60), (148, 60)):
            args, measured, first = motion.reference_arguments(base, movement, frame, 62, 160)
            self.assertEqual(measured, 160 + moves)
            self.assertEqual(first + measured, 256 + frame + 1)
            self.assertEqual(args[args.index("--camera") + 1], motion.FLY)
            if moves:
                self.assertEqual(args[args.index("--camera-motion") + 1], f"0,0,8,0,0,{moves},-1")
            else:
                self.assertNotIn("--camera-motion", args)

    def test_reference_direction_covers_fast_yaw(self):
        y, x = np.mgrid[:224, :224].astype(float)
        rng = np.random.default_rng(42)
        centers = rng.uniform(60, 165, (20, 2))
        widths = rng.uniform(6, 15, 20)
        amplitudes = rng.uniform(-0.15, 0.15, 20)
        def field(dx, dy):
            return 0.5 + sum(a * np.exp(-((x - dx - cx) ** 2 + (y - dy - cy) ** 2) / (2 * s * s))
                             for (cx, cy), s, a in zip(centers, widths, amplitudes))
        direction = motion.reference_flow(field(0, 0), field(36, -8))
        self.assertIsNotNone(direction)
        np.testing.assert_allclose(direction, [36, -8], atol=0.5)
        self.assertIsNone(motion.reference_flow(np.ones((224, 224)), np.ones((224, 224))))
        self.assertIsNone(motion.reference_flow(np.ones((96, 96)), np.ones((96, 96))))

    def test_offline_pipeline_and_artifact_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = fixture(folder)
            manifest_path, output = folder / "manifest.json", folder / "score.json"
            motion.write_json(manifest_path, manifest)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(motion.main(["score", str(manifest_path), "--output", str(output)]), 0)
            scored = motion.read_json(output)
            self.assertTrue(scored["cases"][0]["summary"]["eligible"])
            self.assertTrue(scored["cases"][0]["summary"]["convergencePassed"])
            self.assertGreater(scored["harnessElapsedSeconds"], 0)
            self.assertGreater(scored["peakWorkingSetBytes"], 0)
            EVIDENCE["offlineHarness"] = {k: scored[k] for k in ("harnessElapsedSeconds", "peakWorkingSetBytes")}
            EVIDENCE["offlineHarness"]["dimensions"] = [224, 224]
            EVIDENCE["offlineHarness"]["frames"] = 8
            bad = copy.deepcopy(manifest)
            bad["cases"][0]["pairs"][1]["effectiveCloudTime"] = 1
            with self.assertRaisesRegex(ValueError, "alignment"):
                motion.score_manifest(bad)
            Path(manifest["cases"][0]["pairs"][1]["moving"]).write_bytes(b"changed image")
            with self.assertRaisesRegex(ValueError, "identity"):
                motion.score_manifest(manifest)

    def test_unconverged_static_history_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = fixture(Path(tmp))
            check = manifest["cases"][0]["pairs"][0]["convergence"]
            image = motion.read_ppm(check["image"]).copy()
            image[16:112, 64:160] = (texture(1, 0) * 255).astype(np.uint8)[..., None]
            motion.write_ppm(check["image"], image)
            check["imageSha256"] = motion.digest(check["image"])
            scored = motion.score_manifest(manifest)
            summary = scored["cases"][0]["summary"]
            self.assertFalse(summary["convergencePassed"])
            self.assertFalse(summary["eligible"])

    def test_known_stationary_pose_and_time_have_no_signed_lag_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = fixture(Path(tmp))
            scored = motion.score_manifest(manifest)
            case = scored["cases"][0]
            self.assertEqual(case["summary"]["lagCount"], 0)
            self.assertIsNone(case["summary"]["signedLagMedianPx"])
            self.assertTrue(all(row.get("referenceFlow") == [0, 0] for row in case["rows"][1:]))

    def test_missing_review_and_changed_original_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = fixture(Path(tmp))
            manifest["cases"][0]["windows"][0]["reviewedSky"] = False
            with self.assertRaisesRegex(ValueError, "inspect"):
                motion.score_manifest(manifest)
        a = sequence([(0, 0)] * 4)
        b = copy.deepcopy(a)
        a["referenceIdentity"], b["referenceIdentity"] = ["original"], ["different"]
        with self.assertRaisesRegex(ValueError, "original"):
            compare_reports({"cases": [a]}, {"cases": [b]})

    def test_cross_build_pairing_keeps_original_references_and_candidate_own_histories(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "original").mkdir()
            (folder / "candidate").mkdir()
            original = fixture(folder / "original", frame_count=2)
            candidate = fixture(folder / "candidate", frame_count=2)
            candidate["identity"]["revision"] = "rebuilt-shaders"
            candidate["cases"][0]["windows"] = []
            for pair in candidate["cases"][0]["pairs"]:
                for kind in ("moving", "reference"):
                    image = motion.read_ppm(pair[kind]).copy()
                    image[16:112, 64:160] += 1
                    motion.write_ppm(pair[kind], image)
                    pair["hashes"][kind] = motion.digest(pair[kind])
                if "convergence" in pair:
                    check = pair["convergence"]
                    image = motion.read_ppm(check["image"]).copy()
                    image[16:112, 64:160] += 1
                    motion.write_ppm(check["image"], image)
                    check["imageSha256"] = motion.digest(check["image"])
            common, own = motion.against_original(original, candidate)
            self.assertEqual(common["identity"]["revision"], "rebuilt-shaders")
            for i, pair in enumerate(common["cases"][0]["pairs"]):
                old = original["cases"][0]["pairs"][i]
                new = candidate["cases"][0]["pairs"][i]
                self.assertEqual(pair["reference"], old["reference"])
                self.assertEqual(pair["hashes"]["reference"], old["hashes"]["reference"])
                self.assertNotEqual(pair["hashes"]["moving"], old["hashes"]["moving"])
                self.assertEqual(pair["convergence"], old["convergence"])
                self.assertEqual(pair["moving"], new["moving"])
                self.assertEqual(own["cases"][0]["pairs"][i]["reference"], new["reference"])
            for paired in (common, own):
                self.assertEqual(paired["cases"][0]["windows"], original["cases"][0]["windows"])
            self.assertEqual(candidate["cases"][0]["windows"], [])  # inputs stay unchanged
            own_score = motion.score_manifest(own)
            common_score = motion.score_manifest(common)
            self.assertTrue(own_score["cases"][0]["summary"]["convergencePassed"])
            self.assertEqual(common_score["cases"][0]["summary"]["valid"], 2)
            baseline_score = motion.score_manifest(original)
            with self.assertRaisesRegex(ValueError, "candidate-own score required"):
                compare_reports(baseline_score, common_score)
            compared = compare_reports(baseline_score, common_score, own_score)[0]
            self.assertFalse(compared["checks"]["photometry"])
            self.assertTrue(compared["checks"]["candidateOwnConvergence"])
            self.assertTrue(compared["checks"]["candidateOwnEdges"])
            self.assertGreater(compared["deltas"]["alignedMaeMedian"]["delta"], 0.002)
            bad_own = copy.deepcopy(own_score)
            bad_own["cases"][0]["summary"]["convergencePassed"] = False
            self.assertFalse(compare_reports(baseline_score, common_score, bad_own)[0][
                "checks"]["candidateOwnConvergence"])
            # Its own views losing a measurable edge fails; the common reference decides availability.
            bad_own = copy.deepcopy(own_score)
            bad_own["cases"][0]["rows"][0].update({"sharpnessAvailable": False, "sharpnessRatio": None})
            self.assertFalse(compare_reports(baseline_score, common_score, bad_own)[0]["checks"]["candidateOwnEdges"])
            bad_common = copy.deepcopy(common_score)
            bad_common["cases"][0]["rows"][0].update({"sharpnessAvailable": False, "sharpnessRatio": None})
            with self.assertRaisesRegex(ValueError, "availability"):
                compare_reports(baseline_score, bad_common, own_score)
            for kind, pattern in (("build", "build identity"), ("cases", "cases differ"),
                                  ("frames", "area/frames"), ("time", "alignment")):
                bad_own = copy.deepcopy(own_score)
                if kind == "build":
                    bad_own["identity"]["revision"] = "different"
                elif kind == "cases":
                    bad_own["cases"][0]["name"] = "different"
                elif kind == "frames":
                    bad_own["cases"][0]["frames"][0] += 1
                else:
                    bad_own["cases"][0]["referenceIdentity"][0]["cloudTime"] += 1
                with self.assertRaisesRegex(ValueError, pattern):
                    compare_reports(baseline_score, common_score, bad_own)
            bad = copy.deepcopy(candidate)
            bad["cases"][0]["pairs"][1]["frame"] += 1
            with self.assertRaisesRegex(ValueError, "frames"):
                motion.against_original(original, bad)
            bad = copy.deepcopy(candidate)
            bad["identity"]["validationEnabled"] = False
            with self.assertRaisesRegex(ValueError, "validationEnabled"):
                motion.against_original(original, bad)
            bad = copy.deepcopy(candidate)
            bad["failures"] = [{"case": "synthetic", "error": "failed render"}]
            with self.assertRaisesRegex(ValueError, "failed captures"):
                motion.against_original(original, bad)
            for kind, pattern in (("schema", "schema"), ("case", "cases"), ("scene", "scene conditions")):
                bad = copy.deepcopy(candidate)
                if kind == "schema":
                    bad["schema"] = 0
                elif kind == "case":
                    bad["cases"][0]["name"] = "different"
                else:
                    bad["cases"][0]["sceneConditions"] = {"scene": "different"}
                with self.assertRaisesRegex(ValueError, pattern):
                    motion.against_original(original, bad)
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                result = motion.main(["against-original", "original.json", "candidate.json",
                                      "--output", str(folder / "same.json"),
                                      "--own-output", str(folder / "same.json")])
            self.assertEqual(result, 1)
            self.assertIn("different output paths", stderr.getvalue())

    def test_appearance_has_no_shake_but_can_be_compared(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = fixture(Path(tmp), frame_count=1)
            manifest["cases"][0]["measurement"] = "appearance"
            scored = motion.score_manifest(manifest)
            summary = scored["cases"][0]["summary"]
            self.assertIsNone(summary["shakeP90PxPerFrame"])
            self.assertTrue(summary["eligible"])
            self.assertTrue(compare_reports(scored, scored)[0]["accepted"])

    def test_renderer_watchdog_terminates_its_own_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "timeout.log"
            tool = Path(__file__).resolve().parents[1] / "clouds" / "check_motion.py"
            result = subprocess.run([sys.executable, str(tool), "_render", "1", str(log),
                                     sys.executable, "-c", "import time; time.sleep(30)"],
                                    capture_output=True, timeout=15, check=False)
            self.assertEqual(result.returncode, 124, result.stderr)
            self.assertIn("own child terminated", log.read_text())
            timing = motion.read_json(log.with_suffix(".timing.json"))
            self.assertFalse(timing["includesGpuQueue"])
            self.assertGreaterEqual(timing["rendererElapsedSeconds"], 1)

    def test_comparison_rejects_unmatched_capture_and_validation_conditions(self):
        baseline = {"identity": {"validationEnabled": False, "renderScale": 0.667},
                    "cases": [sequence([(0, 0)] * 4)]}
        for key, value in (("validationEnabled", True), ("renderScale", 1.0)):
            candidate = copy.deepcopy(baseline)
            candidate["identity"][key] = value
            with self.assertRaisesRegex(ValueError, key):
                compare_reports(baseline, candidate)

    def test_capture_validation_flag_is_explicit_and_receipts_do_not_mix_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            binary = folder / "aircli.exe"
            binary.write_bytes(b"test executable")
            options = SimpleNamespace(aircli=binary, shaders=folder, shader_identity={},
                                      timeout=60, no_validation=True, crew=folder / "crew.py")
            calls = []

            def render(command, **kwargs):
                calls.append(command)
                motion.write_ppm(folder / "probe.ppm", np.zeros((32, 32, 3), dtype=np.uint8))
                motion.write_json(folder / "probe.json", {"passed": True})
                return SimpleNamespace(returncode=0)

            with mock.patch.object(motion.subprocess, "run", side_effect=render):
                motion.render_capture(options, folder, "probe", [])
                motion.render_capture(options, folder, "probe", [])
                self.assertEqual(len(calls), 1)  # identical completed capture resumes
                self.assertIn("--no-validation", calls[0])
                self.assertEqual(calls[0][1], str(options.crew))
                options.no_validation = False
                motion.render_capture(options, folder, "probe", [])
                self.assertEqual(len(calls), 2)
                self.assertNotIn("--no-validation", calls[1])


if __name__ == "__main__":
    evidence_path = None
    benchmark_path = None
    benchmark_frames = 32
    if "--evidence" in sys.argv:
        index = sys.argv.index("--evidence")
        evidence_path = Path(sys.argv[index + 1])
        del sys.argv[index:index + 2]
    if "--benchmark-out" in sys.argv:
        index = sys.argv.index("--benchmark-out")
        benchmark_path = Path(sys.argv[index + 1])
        del sys.argv[index:index + 2]
    if "--benchmark-frames" in sys.argv:
        index = sys.argv.index("--benchmark-frames")
        benchmark_frames = int(sys.argv[index + 1])
        del sys.argv[index:index + 2]
    result = unittest.main(exit=False)
    if evidence_path and np is not None:
        motion.write_json(evidence_path, EVIDENCE)
    if benchmark_path and np is not None and result.result.wasSuccessful():
        if not 1 <= benchmark_frames <= 256:
            raise SystemExit("benchmark frames must be 1..256")
        benchmark_path.mkdir(parents=True, exist_ok=True)
        motion.write_json(benchmark_path / "manifest.json", fixture(benchmark_path, benchmark_frames, (1920, 1080)))
        tool = Path(__file__).resolve().parents[1] / "clouds" / "check_motion.py"
        completed = subprocess.run([sys.executable, str(tool), "score", str(benchmark_path / "manifest.json"),
                                    "--output", str(benchmark_path / "score.json")], check=False)
        if completed.returncode:
            raise SystemExit(completed.returncode)
    raise SystemExit(not result.result.wasSuccessful())
