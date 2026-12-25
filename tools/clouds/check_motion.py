"""Capture and score cloud motion against same-pose, same-time static histories.

NumPy is required. Captures use the crew GPU lock; score/compare need no GPU.
Images and manifests belong outside the source tree. See the cloud-motion playbook.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


SCHEMA = 1
SCORER_VERSION = 5
SIZE = 96
FIRST_SAMPLE = 256
CAPTURE_CONDITIONS = ("displaySize", "renderScale", "simulationStep", "samplingFirst", "referenceFrames",
                      "cloudSeed", "exposure", "validationEnabled", "caseDefinitions", "samplingJitter")
# Joint realizations drawn from the per-row measurements of every repeatability difference.
CALIBRATION_SEED = 1701
CALIBRATION_REALIZATIONS = 512
HELD_OUT_SEED = 9001
SAFETY_FACTOR = 2
# Existing physical allowances; sharpness and shake allowances come only from calibration.
METRIC_ALLOWANCES = {"sharpnessP10Ratio": 0.0, "shakeP90PxPerFrame": 0.0,
                     "offsetP90Px": 0.1, "offsetMaxPx": 0.1, "signedLagMeanPx": 0.1,
                     "signedLagMedianPx": 0.1, "signedLagAbsP90Px": 0.1,
                     "alignedMaeMedian": 0.002}
# The direction in which each guarded metric gets worse. Lag is worse when its magnitude grows.
WORSE = {"sharpnessP10Ratio": -1, "shakeP90PxPerFrame": 1, "offsetP90Px": 1, "offsetMaxPx": 1,
         "signedLagMeanPx": "magnitude", "signedLagMedianPx": "magnitude", "signedLagAbsP90Px": 1,
         "alignedMaeMedian": 1}
LUMA = np.array([0.2126, 0.7152, 0.0722])
# Rms length of the central-difference gradient of 8-bit display rounding, in display levels per
# pixel: each channel errs uniformly by up to half a level, combined by the luminance weights.
QUANTIZATION_GRADIENT_LSB = float(np.sqrt(np.sum(LUMA ** 2) / 12))
# Two renders whose rounding differed independently would read 1 / (1 + q^2 / g^2) on the
# projection below. Edges with g >= 10 q keep that bias within 1%, a third of the 0.03 tolerance.
EDGE_GRADIENT_MIN_LSB = 10 * QUANTIZATION_GRADIENT_LSB
CONVERGENCE_SHARPNESS = 0.03
FLY = "0,2000,0,0,2100,-5000,60"
GROUND = "0,1.7,0,300,751.7,-1000,60"
INSIDE = "-1500,2450,-11100,-3800,2600,-21100,32"


def ground_motion(speed):
    """Horizontal travel in the CLI's local Up/Forward axes, preserving the sky view."""
    values = [float(v) for v in GROUND.split(",")]
    direction = np.array(values[3:6]) - values[:3]
    vertical = float(direction[1] / np.linalg.norm(direction))
    return f"0,{-speed * vertical:.10g},{speed * math.sqrt(1 - vertical * vertical):.10g},0,0,60,80"


# A case is (scene, camera or native, camera motion, wind seconds/frame, cloud override).
CASES = {
    "day": ("cumulus", None, None, 0, False),
    "golden": ("cumulus_golden", None, None, 0, False),
    "inside": ("cumulus_golden", INSIDE, None, 0, False),
    "fly": ("cumulus", FLY, "0,0,8,0,0,60,80", 0, True),
    "strafe": ("cumulus", FLY, "8,0,0,0,0,60,80", 0, True),
    "travel": ("cumulus", GROUND, ground_motion(30), 0, True),
    "wind": ("cumulus", GROUND, None, 1 / 60, True),
    "wind30": ("cumulus", GROUND, None, 0.5, True),
    "wind100": ("cumulus", GROUND, None, 100 / 60, True),
    "drive": ("cumulus", GROUND, ground_motion(0.5), 0, True),
    "yaw": ("cumulus", GROUND, "0,0,0,2,0,60,80", 0, True),
    "stop": ("cumulus", FLY, "0,0,8,0,0,60,80", 0, True),
    "hold": ("cumulus", GROUND, None, 0, True),
    "combined": ("cumulus", FLY, "0,0,8,0,0,60,80", 0.5, True),
    "fly-no-dlss": ("cumulus", FLY, "0,0,8,0,0,60,80", 0, True),
}


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    # Reports from before the feature `pathtracer` was renamed are compared with those since.
    features = value.get("features") if isinstance(value, dict) else None
    for feature in features if isinstance(features, list) else []:
        if isinstance(feature, dict) and feature.get("name") == "pathtracer":
            feature["name"] = "raytracing"
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def peak_working_set():
    """Process high water mark, not a sum of image sizes; includes NumPy allocations."""
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peakWorkingSet", "workingSet", "peakPaged", "paged", "peakNonpaged",
                    "nonpaged", "pagefile", "peakPagefile")]

        data = Counters()
        data.cb = ctypes.sizeof(data)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return data.peakWorkingSet
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def read_ppm(path):
    """Read display RGB P6 (aircli's tonemap output), without rescaling exposure."""
    with Path(path).open("rb") as f:
        def token():
            value = bytearray()
            while True:
                c = f.read(1)
                if not c:
                    raise ValueError(f"truncated PPM: {path}")
                if c == b"#" and not value:
                    f.readline()
                elif c.isspace():
                    if value:
                        return bytes(value)
                else:
                    value.extend(c)
        if token() != b"P6":
            raise ValueError(f"expected P6: {path}")
        w, h, maximum = int(token()), int(token()), int(token())
        if maximum != 255 or w <= 0 or h <= 0 or w * h > 32_000_000:
            raise ValueError(f"invalid PPM dimensions/range: {path}")
        raw = f.read()
        if len(raw) != w * h * 3:
            raise ValueError(f"invalid PPM length: {path}")
        return np.frombuffer(raw, np.uint8).reshape(h, w, 3)


def write_ppm(path, image):
    h, w = image.shape[:2]
    Path(path).write_bytes(f"P6\n{w} {h}\n255\n".encode() + image.astype(np.uint8).tobytes())


def gray(image):
    if image.ndim == 2:
        return np.asarray(image, dtype=np.float64)
    return np.asarray(image, dtype=np.float64) @ LUMA / 255


def smooth(image):
    result = image
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (2, 2)
        padded = np.pad(result, pad, mode="edge")
        slices = []
        for i in range(5):
            section = [slice(None), slice(None)]
            section[axis] = slice(i, i + result.shape[axis])
            slices.append(padded[tuple(section)])
        result = sum(weight * item for weight, item in zip((1, 4, 6, 4, 1), slices)) / 16
    return result


def sample(image, x, y):
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - ix, y - iy
    return ((1 - fy) * ((1 - fx) * image[iy, ix] + fx * image[iy, ix + 1]) +
            fy * ((1 - fx) * image[iy + 1, ix] + fx * image[iy + 1, ix + 1]))


def register(reference, current, radius=6):
    """Residual current displacement in display pixels (right/down positive).

    NCC integer search followed by a translation + gain/bias least-squares fit.
    Gain/bias are nuisance variables ONLY for matching; photometric errors and
    gradient strength are reported from the unmodified images.
    """
    a, b = gray(reference), gray(current)
    if a.shape != b.shape or a.ndim != 2 or min(a.shape) < 32:
        raise ValueError("pairs must have equal dimensions of at least 32 pixels")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("non-finite image")
    margin = radius + 3
    raw_a, raw_b = a, b
    a, b = smooth(a), smooth(b)
    core = a[margin:-margin, margin:-margin]
    gy, gx = np.gradient(core)
    tensor = np.array([[np.mean(gx * gx), np.mean(gx * gy)],
                       [np.mean(gx * gy), np.mean(gy * gy)]])
    eigen = np.linalg.eigvalsh(tensor)
    contrast = float(core.std())
    if contrast < 0.006 or eigen[1] < 1e-7:
        return {"valid": False, "reason": "untextured", "contrast": contrast}
    if eigen[0] / eigen[1] < 0.002:
        return {"valid": False, "reason": "aperture", "contrast": contrast}
    centered = core - core.mean()
    norm = np.linalg.norm(centered)
    best = (-2.0, 0, 0)
    h, w = core.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            patch = b[margin + dy:margin + dy + h, margin + dx:margin + dx + w]
            zero = patch - patch.mean()
            correlation = float(np.sum(centered * zero) / max(1e-12, norm * np.linalg.norm(zero)))
            if correlation > best[0]:
                best = (correlation, dx, dy)
    _, dx, dy = best
    dx, dy = float(dx), float(dy)
    yy, xx = np.mgrid[margin:margin + h, margin:margin + w]
    by, bx = np.gradient(b)
    for _ in range(16):
        moved = sample(b, xx + dx, yy + dy)
        design = np.stack([sample(bx, xx + dx, yy + dy).ravel(),
                           sample(by, xx + dx, yy + dy).ravel(),
                           moved.ravel(), np.ones(moved.size)], axis=1)
        update = np.linalg.lstsq(design, (core - moved).ravel(), rcond=None)[0]
        step = np.clip(update[:2], -0.5, 0.5)
        dx += float(step[0])
        dy += float(step[1])
        if max(abs(dx), abs(dy)) > radius + 0.5:
            return {"valid": False, "reason": "search-boundary"}
        if np.linalg.norm(step) < 0.0001:
            break
    moved = sample(b, xx + dx, yy + dy)
    zero = moved - moved.mean()
    correlation = float(np.sum(centered * zero) / max(1e-12, norm * np.linalg.norm(zero)))
    # Registration alone uses the binomial filter. Measure visible display values.
    core = raw_a[margin:-margin, margin:-margin]
    moved = sample(raw_b, xx + dx, yy + dy)
    gain, bias = np.linalg.lstsq(np.stack([moved.ravel(), np.ones(moved.size)], axis=1),
                                core.ravel(), rcond=None)[0]
    return {"valid": correlation >= 0.85, "reason": "ok" if correlation >= 0.85 else "mismatch",
            "offset": [dx, dy], "correlation": correlation, **edge_sharpness(raw_a, raw_b, a, dx, dy, margin),
            "contrast": contrast, "alignedMae": float(np.mean(np.abs(core - moved))),
            "lumaBias": float(np.mean(raw_b - raw_a)), "fitGain": float(gain), "fitBias": float(bias)}


def edge_sharpness(reference, current, smoothed, dx, dy, margin):
    """How much of the reference's display edge gradient the current image reproduces in place.

    The ratio projects the current image's unsmoothed gradient onto the reference's, on the
    reference's strongest edges, so independent noise in the current image does not raise it and
    blur lowers it. The edge mask comes from the smoothed reference, never from single-pixel steps,
    and both images are resampled by half the offset so interpolation softens them equally.
    Availability depends on the reference alone: where its edge gradient is not ten times that
    of 8-bit rounding, no ratio is reported, only the reason and the measured gradient.
    """
    sy, sx = np.gradient(smoothed)
    ay, ax = np.gradient(reference)
    inner = (slice(margin, -margin), slice(margin, -margin))
    strength = np.hypot(sx[inner], sy[inner])
    edges = strength >= float(np.quantile(strength, 0.8))
    energy = float(np.mean((ax[inner] ** 2 + ay[inner] ** 2)[edges])) * 255 ** 2
    gradient = math.sqrt(max(0.0, energy - QUANTIZATION_GRADIENT_LSB ** 2))
    result = {"edgeGradientLsbPerPx": gradient, "edgePixels": int(edges.sum())}
    if gradient < EDGE_GRADIENT_MIN_LSB:
        return {**result, "sharpnessRatio": None, "sharpnessAvailable": False,
                "sharpnessReason": "edge gradient below 10x 8-bit rounding"}
    by, bx = np.gradient(current)
    h, w = reference.shape[0] - 2 * margin, reference.shape[1] - 2 * margin
    yy, xx = np.mgrid[margin:margin + h, margin:margin + w].astype(float)
    a, b = (xx - dx / 2, yy - dy / 2), (xx + dx / 2, yy + dy / 2)
    gax, gay, gbx, gby = sample(ax, *a), sample(ay, *a), sample(bx, *b), sample(by, *b)
    strength = np.hypot(sample(sx, *a), sample(sy, *a))
    edges = strength >= float(np.quantile(strength, 0.8))
    ratio = float(np.sum((gbx * gax + gby * gay)[edges]) / max(1e-18, np.sum((gax * gax + gay * gay)[edges])))
    return {**result, "sharpnessRatio": ratio, "sharpnessAvailable": True, "sharpnessReason": "ok"}


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def reference_flow(previous, current):
    """Direction from a 224-pixel sky context, at quarter resolution.

    A 2-degree yaw can move farther than the residual fit's six-pixel radius.
    This separate, coarser fit supports up to 64 display pixels per frame.
    It never supplies the residual displacement or its shake measurement.
    """
    if previous.shape != current.shape or previous.shape[:2] != (224, 224):
        return None
    a, b = smooth(gray(previous))[::4, ::4], smooth(gray(current))[::4, ::4]
    result = register(a, b, radius=16)
    return [v * 4 for v in result["offset"]] if result["valid"] else None


def sampling_displacement(report, identity):
    """Displayed translation caused by the explicitly pinned sampling jitter model.

    Temporal upscalers remove camera jitter. An unfiltered chain needs its model
    recorded by the capture operator; legacy/unknown chains have no lag direction.
    This is not a correction to residuals or to the measured displayed motion.
    """
    names = [f["name"] for f in report["features"]]
    if names in (["raytracing", "dlss", "tonemap"], ["raytracing", "nrd", "taa", "tonemap"]):
        return [0.0, 0.0]
    model = identity.get("samplingJitter")
    if names != ["raytracing", "tonemap"] or model is None:
        return None
    if model.get("pattern") != "halton-2-3" or not isinstance(model.get("phases"), int) or model["phases"] < 1:
        raise ValueError("unsupported sampling jitter model")
    display = np.array(identity["displaySize"], dtype=float)
    scale = float(np.float32(identity["renderScale"]))
    render = np.maximum(1, np.minimum(display, np.floor(display * scale + 0.5)))
    index = feature(report)["status"]["nextSamplingFrameIndex"] - 1
    phase = index % model["phases"] + 1

    def halton(index, base):
        value, weight = 0.0, 1.0
        while index:
            weight /= base
            value += weight * (index % base)
            index //= base
        return value

    # A positive ray offset moves the displayed image in the opposite direction.
    return ((0.5 - np.array([halton(phase, 2), halton(phase, 3)])) * display / render).tolist()


def scene_flow(observed, previous_jitter, current_jitter, stationary=False):
    if stationary:
        return [0.0, 0.0]
    if observed is None or previous_jitter is None or current_jitter is None:
        return None
    return (np.array(observed) - np.subtract(current_jitter, previous_jitter)).tolist()


def translation_direction(case_name, previous_camera, current_camera, window, identity):
    """Camera-only translation has a depth-independent screen direction.

    Use the pinned initial orientation, not the coarsely printed one-metre target.
    Depth changes magnitude but not direction for the ray at the window centre.
    Rotation and wind need the reference-image estimator instead.
    """
    definition = identity.get("caseDefinitions", {}).get(case_name)
    if not definition or not definition[1] or not definition[2] or definition[3] != 0:
        return None
    movement = [float(v) for v in definition[2].split(",")]
    if any(movement[3:5]):
        return None
    _, forward, fov = camera_values(definition[1])
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    delta = camera_values(current_camera)[0] - camera_values(previous_camera)[0]
    width, height = identity["displaySize"]
    focal = height / (2 * math.tan(math.radians(fov) / 2))
    x = window["x"] + window["size"] / 2 - width / 2
    y = window["y"] + window["size"] / 2 - height / 2
    direction = np.array([np.dot(delta, forward) * x - focal * np.dot(delta, right),
                          np.dot(delta, forward) * y + focal * np.dot(delta, up)])
    length = np.linalg.norm(direction)
    return (direction / length).tolist() if length > 1e-8 else None


def summarize(rows, expected):
    valid = [r for r in rows if r.get("valid")]
    differences, lags, spikes, displayed, excess = [], [], [], [], []
    direction_unavailable = 0
    previous = {}
    for row in rows:
        key = row["window"]
        old = previous.get(key)
        if row.get("valid"):
            if old and old.get("valid") and row["frame"] == old["frame"] + 1:
                shake = float(np.linalg.norm(np.subtract(row["offset"], old["offset"])))
                differences.append(shake)
                spikes.append({"pxPerFrame": shake, "frame": row["frame"], "window": key})
                if "referenceFlow" in row and row["referenceFlow"] is None:
                    direction_unavailable += 1
            if row.get("referenceFlow") is not None:
                flow = np.array(row["referenceFlow"])
                speed = float(np.linalg.norm(flow))
                if speed >= 0.05:
                    # Positive = trailing the scene's instantaneous direction of motion.
                    lags.append(-float(np.dot(row["offset"], flow)) / speed)
        if row.get("displayedFlow") is not None:
            displayed.append(float(np.linalg.norm(row["displayedFlow"])))
            if row.get("referenceFlow") is not None:
                excess.append(float(np.linalg.norm(np.subtract(row["displayedFlow"], row["referenceFlow"]))))
        previous[key] = row
    # Rows without a reliable edge keep their motion and photometry; only sharpness skips them.
    sharpness = [r["sharpnessRatio"] for r in valid if r.get("sharpnessAvailable")]
    return {"expected": expected, "valid": len(valid), "coverage": len(valid) / max(1, expected),
            "invalidReasons": dict(Counter(r["reason"] for r in rows if not r.get("valid"))),
            "sharpnessAvailable": len(sharpness),
            "sharpnessUnavailable": dict(Counter(r.get("sharpnessReason", "not measured") for r in valid
                                                 if not r.get("sharpnessAvailable"))),
            "shakeP90PxPerFrame": percentile(differences, 90), "shakePairs": len(differences),
            "displayedStepP90PxPerFrame": percentile(displayed, 90), "displayedStepCount": len(displayed),
            "displayedExcessP90PxPerFrame": percentile(excess, 90),
            "offsetP90Px": percentile([float(np.linalg.norm(r["offset"])) for r in valid], 90),
            "offsetMaxPx": max((float(np.linalg.norm(r["offset"])) for r in valid), default=None),
            "signedLagMedianPx": percentile(lags, 50), "lagCount": len(lags),
            "signedLagMeanPx": float(np.mean(lags)) if lags else None,
            "signedLagP90Px": percentile(lags, 90),
            "signedLagAbsP90Px": percentile([abs(v) for v in lags], 90),
            "lagDirectionUnavailable": direction_unavailable,
            "sharpnessP10Ratio": percentile(sharpness, 10),
            "sharpnessMedianRatio": percentile(sharpness, 50),
            "alignedMaeMedian": percentile([r["alignedMae"] for r in valid], 50),
            "lumaBiasMedian": percentile([r["lumaBias"] for r in valid], 50),
            "worstSpikes": sorted(spikes, key=lambda v: v["pxPerFrame"], reverse=True)[:8],
            "eligible": bool(expected and len(valid) / expected >= 0.8 and differences and sharpness and
                             percentile(sharpness, 10) >= 0.85)}


def feature(report, name="raytracing"):
    return next(item for item in report["features"] if item["name"] == name)


def parameter(report, name):
    return feature(report)["parameters"][name]["value"]


def camera_values(camera):
    v = np.array([float(n) for n in camera.split(",")])
    if len(v) != 7 or not np.isfinite(v).all():
        raise ValueError("invalid camera")
    direction = v[3:6] - v[:3]
    length = np.linalg.norm(direction)
    if length < 1e-8:
        raise ValueError("zero camera direction")
    return v[:3], direction / length, v[6]


def same_camera(a, b):
    ae, ad, af = camera_values(a)
    be, bd, bf = camera_values(b)
    return bool(np.array_equal(ae, be) and np.array_equal(ad, bd) and af == bf)


def validate_report(report, measured, first, wind_step=None):
    if report.get("passed") is not True or report.get("errors") != [] or "deviceLost" in report:
        raise ValueError("render failed, errors present or deviceLost")
    frames = report.get("frames", [])
    if len(frames) != measured or any(f.get("validationErrors") != [] or "deviceLost" in f for f in frames):
        raise ValueError("missing frames or frame validation errors/deviceLost")
    sampling = report["captureSampling"]
    if (sampling["firstFrameIndex"] != first or sampling["measuredFrames"] != measured or
            not sampling["resetAfterStreaming"] or sampling["simulationStep"] != 0):
        raise ValueError("capture sampling mismatch")
    if feature(report)["status"]["nextSamplingFrameIndex"] != first + measured:
        raise ValueError("final sampling index mismatch")
    if report.get("clusterStreaming", {}).get("settled", True) is not True:
        raise ValueError("streaming not settled")
    if parameter(report, "accumulate") or parameter(report, "spp") != 1:
        raise ValueError("not the real-time one-sample chain")
    for item in report["features"]:
        if item["name"] == "dlss" and (not item["status"].get("created") or item["status"].get("error")):
            raise ValueError("DLSS capture did not create the requested upscaler")
    if wind_step is not None:
        if not math.isclose(parameter(report, "cloudWindStep"), wind_step, rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError("wind step mismatch")
        # The clock is float32 and increments BEFORE rendering, including warm-up.
        effective = np.float32(0)
        for _ in range(sampling["warmupFrames"] + measured):
            effective = np.float32(effective + np.float32(wind_step))
        if abs(parameter(report, "cloudTime") - float(effective)) > 2e-5:
            raise ValueError("effective cloud time mismatch (reset is not a time reset)")
    camera_values(report["finalCamera"])


def validate_pair(moving, reference, common_reference=False):
    if not same_camera(moving["finalCamera"], reference["finalCamera"]):
        raise ValueError("actual camera mismatch")
    if abs(parameter(moving, "cloudTime") - parameter(reference, "cloudTime")) > 2e-5:
        raise ValueError("effective cloud time mismatch")
    if parameter(reference, "cloudWindStep") != 0:
        raise ValueError("reference wind is not frozen")
    if (feature(moving)["status"]["nextSamplingFrameIndex"] !=
            feature(reference)["status"]["nextSamplingFrameIndex"]):
        raise ValueError("final sampling phase mismatch")
    # A common original defines the required keys; candidate additions are disclosed.
    # Own histories must still agree exactly, including any newly added parameters.
    ignored = {"cloudTime", "cloudWindStep", "captureFrame", "captureReset"}
    a, b = feature(moving)["parameters"], feature(reference)["parameters"]
    additions = {k: v["value"] for k, v in a.items() if k not in b and k not in ignored}
    if (any(k not in a or a[k]["value"] != v["value"] for k, v in b.items() if k not in ignored) or
            (additions and not common_reference)):
        raise ValueError("reference feature settings mismatch")
    if [f["name"] for f in moving["features"]] != [f["name"] for f in reference["features"]]:
        raise ValueError("feature chain mismatch")
    for a, b in zip(moving["features"], reference["features"]):
        if a["name"] != "raytracing" and ({k: v["value"] for k, v in a["parameters"].items()} !=
                                           {k: v["value"] for k, v in b["parameters"].items()}):
            raise ValueError("reference post-processing settings mismatch")
    return additions


def validate_ground_camera(report, frame, speed):
    eye, _, _ = camera_values(report["finalCamera"])
    moves = min(max(frame - 80, 0), 60)
    horizontal = np.array([300.0, -1000.0])
    expected = horizontal / np.linalg.norm(horizontal) * speed * moves
    if abs(eye[1] - 1.7) > 0.002 or np.linalg.norm(eye[[0, 2]] - expected) > 0.01:
        raise ValueError("ground camera height or horizontal travel distance mismatch")


def performance(report):
    frames = report["frames"][-32:]
    scopes = {}
    for f in frames:
        for s in f.get("gpu", {}).get("scopes", []):
            if s["name"].startswith("Clouds."):
                scopes.setdefault(s["name"], []).append(s["ms"])
    return {"medianCloudScopesMs": {k: percentile(v, 50) for k, v in scopes.items()},
            "medianCpuMs": percentile([f["cpuMs"] for f in frames if "cpuMs" in f], 50),
            "medianGpuMs": percentile([f["gpu"]["frameMs"] for f in frames if "gpu" in f], 50),
            "memory": report.get("memory"), "processMemory": report.get("processMemory"),
            "lastFrameMemory": {k: frames[-1].get(k) for k in ("memory", "transientPool", "cpuMemory")}}


def render_capture(options, folder, label, args):
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / label
    image, report_path = stem.with_suffix(".ppm"), stem.with_suffix(".json")
    command = [str(options.aircli), "render", "--backend", "d3d12", "--shaders", str(options.shaders),
               "--width", "1920", "--height", "1080", "--render-scale", "0.667", "--sim-step", "0",
               "--profile", *(["--no-validation"] if options.no_validation else []),
               "--set", "raytracing.accumulate=0", "--set", "raytracing.spp=1", *args,
               "--output", str(image), "--report", str(report_path)]
    invocation = {"command": command, "aircliSha256": digest(options.aircli),
                  "shaderIdentity": options.shader_identity}
    receipt = stem.with_suffix(".command.json")
    if receipt.exists() and read_json(receipt) == invocation and image.exists() and report_path.exists():
        return image, read_json(report_path)
    # Put the watchdog INSIDE the GPU lock. Killing the lock owner on timeout
    # would leave its renderer running while another agent acquired the GPU.
    started = time.perf_counter()
    with stem.with_suffix(".crew.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run([sys.executable, str(options.crew), "gpu", "--", sys.executable,
                                   str(Path(__file__).resolve()), "_render", str(options.timeout),
                                   str(stem.with_suffix(".log")), *command],
                                   stdout=log, stderr=subprocess.STDOUT, check=False)
    write_json(stem.with_suffix(".attempt.json"), {**invocation, "exitCode": completed.returncode,
               "elapsedSecondsIncludingQueue": time.perf_counter() - started,
               "childTimeoutSeconds": options.timeout})
    if completed.returncode:
        log_path = stem.with_suffix(".log")
        if not log_path.exists():
            log_path = stem.with_suffix(".crew.log")
        raise ValueError(f"render exit {completed.returncode}: {log_path}")
    report = read_json(report_path)
    if not report.get("passed"):
        raise ValueError(f"render did not pass: {report_path}")
    write_json(receipt, invocation)
    return image, report


def case_arguments(name):
    scene, camera, motion, wind, override = CASES[name]
    args = ["--scene", scene, "--features", "raytracing,tonemap" if name.endswith("no-dlss")
            else "raytracing,dlss,tonemap"]
    if camera:
        args += ["--camera", camera]
    if override:
        args += ["--clouds", "0.35,1500,6500,12,0,0.3"]
    return args, motion, wind


def reference_arguments(base, motion, index, cloud_time, stationary_frames):
    """Replay the exact float camera operations, then hold the resulting pose.

    The CLI prints a target only one metre from the eye. At kilometre positions
    that string is too coarsely quantized to round-trip subpixel directions.
    Replaying the same initial camera and moves avoids that loss entirely.
    """
    moves = min(max(index - 80, 0), 60) if motion else 0
    measured = moves + stationary_frames
    first = FIRST_SAMPLE + index + 1 - measured
    if first < 0:
        raise ValueError("reference history cannot precede sampling index zero; select a later scored frame")
    args = [*base, "--set", "raytracing.cloudWindStep=0", "--set",
            f"raytracing.cloudTime={cloud_time:.10g}", "--capture-frame", str(first),
            "--frames", str(measured)]
    if moves:
        args += ["--camera-motion", ",".join(motion.split(",")[:5] + [str(moves), "-1"])]
    return args, measured, first


def build_revision(aircli, shader_identity, provenance=None):
    if provenance is None:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    pinned = read_json(provenance)
    pinned = pinned.get("originalIdentity", pinned)
    if digest(aircli) != pinned["aircliSha256"] or shader_identity != pinned["shaderIdentity"]:
        raise ValueError("frozen build provenance does not match executable/shader payloads")
    return pinned["revision"]


def capture(options):
    start = time.perf_counter()
    options.out = options.out.resolve()
    options.aircli, options.shaders = options.aircli.resolve(), options.shaders.resolve()
    # Hash all shader payloads once. Never relabel old captures with a new build.
    options.shader_identity = {str(p.relative_to(options.shaders)): digest(p)
                               for p in sorted(options.shaders.rglob("*")) if p.is_file()}
    revision = build_revision(options.aircli, options.shader_identity, options.build_identity)
    identity = {"revision": revision, "aircli": str(options.aircli), "aircliSha256": digest(options.aircli),
                "shaders": str(options.shaders), "shaderIdentity": options.shader_identity,
                "samplingFirst": FIRST_SAMPLE, "referenceFrames": options.reference_frames,
                "displaySize": [1920, 1080], "renderScale": 0.667, "simulationStep": 0,
                "cloudSeed": 5, "validationEnabled": not options.no_validation,
                "samplingJitter": {"pattern": "halton-2-3", "phases": options.jitter_phases},
                "caseDefinitions": {name: list(case) for name, case in CASES.items()},
                "exposure": "scene native; never adjusted per image"}
    identity_path = options.out / "identity.json"
    if identity_path.exists() and read_json(identity_path) != identity:
        raise ValueError("capture directory belongs to a different revision/build/settings")
    write_json(identity_path, identity)
    prior = read_json(options.out / "manifest.json") if (options.out / "manifest.json").exists() else {}
    selected = set(options.cases.split(","))
    cases = [c for c in prior.get("cases", []) if c["name"] not in selected]
    failures = [f for f in prior.get("failures", []) if f["case"] not in selected]
    for name in options.cases.split(","):
        if name not in CASES:
            raise ValueError(f"unknown case {name}")
        try:
            base, motion, wind = case_arguments(name)
            folder = options.out / name
            native = name in ("day", "golden", "inside")
            indices = scored_frames(name, options.frames)
            pairs = []
            # Each prefix returns actual finalCamera and effective cloudTime for
            # its last frame. Do not infer per-frame telemetry from a final pose.
            for index in indices:
                args = [*base, "--set", f"raytracing.cloudWindStep={wind:.10g}",
                        "--capture-frame", str(FIRST_SAMPLE), "--frames", str(index + 1)]
                if motion:
                    args += ["--camera-motion", motion]
                image, moving = render_capture(options, folder, f"moving-{index:04}", args)
                validate_report(moving, index + 1, FIRST_SAMPLE, wind)
                if name in ("travel", "drive"):
                    validate_ground_camera(moving, index, 30 if name == "travel" else 0.5)
                args, measured, first = reference_arguments(base, motion, index,
                    parameter(moving, "cloudTime"), options.reference_frames)
                ref_image, reference = render_capture(options, folder, f"reference-{index:04}", args)
                validate_report(reference, measured, first)
                validate_pair(moving, reference)
                pair = {"frame": index, "moving": str(image), "reference": str(ref_image),
                              "movingReport": str(image.with_suffix(".json")),
                              "referenceReport": str(ref_image.with_suffix(".json")),
                              "camera": moving["finalCamera"], "effectiveCloudTime": parameter(moving, "cloudTime"),
                              "samplingIndex": FIRST_SAMPLE + index,
                              "hashes": {"moving": digest(image), "reference": digest(ref_image),
                                         "movingReport": digest(image.with_suffix(".json")),
                                         "referenceReport": digest(ref_image.with_suffix(".json"))}}
                if index in (indices[0], indices[-1]):
                    args, measured, first = reference_arguments(base, motion, index,
                        parameter(moving, "cloudTime"), options.reference_frames + 32)
                    check_image, check_report = render_capture(options, folder, f"convergence-{index:04}", args)
                    validate_report(check_report, measured, first)
                    validate_pair(moving, check_report)
                    pair["convergence"] = {"image": str(check_image), "report": str(check_image.with_suffix(".json")),
                                           "imageSha256": digest(check_image),
                                           "reportSha256": digest(check_image.with_suffix(".json"))}
                pairs.append(pair)
            # A continuous render cross-checks deterministic prefixes and supplies
            # the real-time sequence, including every frame around the stop.
            last = max(indices)
            args = [*base, "--set", f"raytracing.cloudWindStep={wind:.10g}",
                    "--capture-frame", str(FIRST_SAMPLE), "--frames", str(last + 1),
                    "--output-frames", str(last - min(indices) + 1)]
            if motion:
                args += ["--camera-motion", motion]
            sequence_image, sequence = render_capture(options, folder, "sequence", args)
            validate_report(sequence, last + 1, FIRST_SAMPLE, wind)
            for pair in pairs:
                frame = pair["frame"]
                sequence_frame = sequence_image if frame == last else folder / f"sequence.{frame:04}.ppm"
                if digest(sequence_frame) != digest(pair["moving"]):
                    raise ValueError(f"prefix/continuous sequence differs at {frame}")
            cases.append({"name": name, "pairs": pairs, "sequence": str(sequence_image),
                          "measurement": "appearance" if native else "motion",
                          "sceneConditions": {"scene": CASES[name][0], "cloudSeed": 5,
                                              "sunElevationAzimuth": [10, 144] if native and name != "day" else [38, 150],
                                              "ev100": 13.2 if native and name != "day" else 14.5,
                                              "clouds": "native" if native else "0.35,1500,6500,12,0,0.3"},
                          "performance": performance(sequence), "windows": []})
            print(f"ok   capture {name}: {len(pairs)} aligned pairs", flush=True)
        except (ValueError, OSError, KeyError, StopIteration) as error:
            failures.append({"case": name, "error": str(error)})
            print(f"FAIL capture {name}: {error}", flush=True)
        write_json(options.out / "manifest.json", {"schema": SCHEMA, "identity": identity,
                   "cases": sorted(cases, key=lambda c: list(CASES).index(c["name"])),
                   "failures": failures, "captureElapsedSeconds": time.perf_counter() - start,
                   "capturePeakWorkingSetBytes": peak_working_set()})
    return 1 if failures else 0


def scored_frames(name, value=None):
    if name in ("day", "golden", "inside"):
        return [159]
    return parse_frames(value if value is not None else "136:149" if name == "stop" else "120:124")


def parse_frames(value):
    frames = []
    for item in value.split(","):
        if ":" in item:
            a, b = map(int, item.split(":"))
            frames.extend(range(a, b))
        else:
            frames.append(int(item))
    result = sorted(set(frames))
    if not result or result[0] < 0 or result[-1] > 10000:
        raise ValueError("invalid frame range")
    return result


def choose_windows(image):
    """Fixed original-reference windows; upper sky only, with explicit elevation bands.

    The operator must inspect crops and label distance/foreground before scoring.
    Automatic placement is a proposal, never a claim of measured cloud distance.
    """
    candidates = []
    for band, y in (("upper", 80), ("middle", 250), ("lower", 420)):
        scored = []
        for x in range(96, image.shape[1] - SIZE - 96, SIZE):
            patch = image[y:y + SIZE, x:x + SIZE]
            check = register(patch, patch)
            if check.get("valid"):
                scored.append((check["contrast"], x))
        for _, x in sorted(scored, reverse=True)[:3]:
            candidates.append({"id": f"{band}-{x}", "x": x, "y": y, "size": SIZE,
                               "band": band, "distance": "unverified", "reviewedSky": False})
    return candidates


def prepare(options):
    manifest = read_json(options.manifest)
    for case in manifest["cases"]:
        if not case["windows"]:
            case["windows"] = choose_windows(read_ppm(case["pairs"][0]["reference"]))
        crop_dir = options.output.parent / (options.output.stem + "-crops") / case["name"]
        crop_dir.mkdir(parents=True, exist_ok=True)
        for pair in (case["pairs"][0], case["pairs"][-1]):
            for kind in ("moving", "reference"):
                image = read_ppm(pair[kind])
                for window in case["windows"]:
                    x, y, size = (window[k] for k in ("x", "y", "size"))
                    write_ppm(crop_dir / f"{pair['frame']:04}-{window['id']}-{kind}.ppm",
                              image[y:y + size, x:x + size])
    write_json(options.output, manifest)
    print("ok   proposed windows/crops; inspect and set reviewedSky/distance in manifest")
    return 0


def repeatability_fields(manifest):
    """What two renders of one instant differ by when nothing about the method changed.

    The renderer is deterministic, so repeats are byte-identical. The only such pairs in a capture
    are its endpoint references and their convergence images: two converged static histories of
    the same pose, time and final sampling phase. Returns their display differences per window.
    """
    fields = {}
    for case in manifest["cases"]:
        windows = {w["id"]: [] for w in case["windows"]}
        for pair in case["pairs"]:
            if "convergence" not in pair:
                continue
            check = pair["convergence"]
            if (pair.get("hashes", {}).get("reference") != digest(pair["reference"]) or
                    check["imageSha256"] != digest(check["image"])):
                raise ValueError("repeatability evidence changed")
            reference, converged = read_ppm(pair["reference"]), read_ppm(check["image"])
            for window in case["windows"]:
                x, y, size = (window[k] for k in ("x", "y", "size"))
                windows[window["id"]].append({"frame": pair["frame"], "difference": (
                    converged[y:y + size, x:x + size].astype(np.int16) - reference[y:y + size, x:x + size])})
            del reference, converged
        if any(not items for items in windows.values()):
            raise ValueError(f"{case['name']}: no converged pair to calibrate against")
        fields[case["name"]] = windows
    return fields


def repeatability_choices(fields, case, window):
    """Every measured difference of the window, as measured, added and subtracted.

    A difference stays where the two renders differed, so it keeps its relation to the content;
    either render may be the one a candidate resembles, so both signs are equally plausible.
    """
    return [(item["difference"], sign) for item in fields[case][window] for sign in (1, -1)]


def combination_count(fields):
    return max(2 * len(items) for windows in fields.values() for items in windows.values())


def add_difference(patch, difference, sign):
    return np.clip(patch.astype(np.int16) + sign * difference, 0, 255).astype(np.uint8)


def combination_perturbation(fields, index):
    """Apply one choice to every patch; a window with fewer choices repeats them in order."""
    def apply(case, window, patch):
        choices = repeatability_choices(fields, case, window)
        return add_difference(patch, *choices[index % len(choices)])
    return apply


def repeatability_perturbation(fields, seed):
    """One realization: each patch independently gets one choice of its window."""
    rng = np.random.default_rng(seed)

    def apply(case, window, patch):
        choices = repeatability_choices(fields, case, window)
        return add_difference(patch, *choices[int(rng.integers(len(choices)))])
    return apply


def field_statistics(fields):
    stats = {}
    for case, windows in fields.items():
        stats[case] = {window: [{"frame": item["frame"],
                                 "changedChannelFraction": float(np.mean(item["difference"] != 0)),
                                 "maxAbsLevels": int(np.abs(item["difference"]).max()),
                                 "lumaMae": float(np.mean(np.abs(item["difference"] @ LUMA)) / 255)}
                                for item in items] for window, items in windows.items()}
    return stats


def convergence_row(reference, converged):
    """Two converged histories of one instant must agree, in both directions."""
    forward, reverse = register(reference, converged), register(converged, reference)
    row = {**forward, "sharpnessReverse": reverse.get("sharpnessRatio") if reverse.get("valid") else None}
    # Only two unmeasurable histories may skip the sharpness check. Crossing the
    # detection threshold in either direction cannot certify a reference.
    both = (forward, reverse)
    same_availability = forward.get("sharpnessAvailable") == reverse.get("sharpnessAvailable")
    row["converged"] = same_availability and all(
        r.get("valid") and np.linalg.norm(r["offset"]) <= 0.1 and r["alignedMae"] <= 0.002 and
        (not r["sharpnessAvailable"] or abs(r["sharpnessRatio"] - 1) <= CONVERGENCE_SHARPNESS)
        for r in both)
    return row


def score_manifest(manifest, perturbation=None):
    if manifest.get("schema") != SCHEMA or not manifest.get("cases"):
        raise ValueError("unsupported manifest schema or no completed cases")
    cases = []
    for case in manifest["cases"]:
        windows = case["windows"]
        if not windows or any(not w.get("reviewedSky") or w.get("distance") == "unverified" for w in windows):
            raise ValueError(f"{case['name']}: inspect/label fixed sky windows before scoring")
        rows, convergence_rows, previous, additions = [], [], {}, []
        for pair in sorted(case["pairs"], key=lambda p: p["frame"]):
            moving_report, reference_report = read_json(pair["movingReport"]), read_json(pair["referenceReport"])
            for key in ("moving", "reference", "movingReport", "referenceReport"):
                if pair.get("hashes", {}).get(key) != digest(pair[key]):
                    raise ValueError(f"{key} identity missing or changed")
            for report in (moving_report, reference_report):
                sampling = report["captureSampling"]
                validate_report(report, sampling["measuredFrames"], sampling["firstFrameIndex"])
            added = validate_pair(moving_report, reference_report, manifest.get("candidateOwnViewsRequired", False))
            if added:
                additions.append({"frame": pair["frame"], "parameters": added})
            if (pair["camera"] != moving_report["finalCamera"] or
                    pair["effectiveCloudTime"] != parameter(moving_report, "cloudTime") or
                    pair["samplingIndex"] + 1 != feature(moving_report)["status"]["nextSamplingFrameIndex"]):
                raise ValueError("manifest/report alignment mismatch")
            moving, reference = read_ppm(pair["moving"]), read_ppm(pair["reference"])
            if moving.shape != reference.shape:
                raise ValueError("image dimensions mismatch")
            convergence_image = None
            if pair["frame"] in (case["pairs"][0]["frame"], case["pairs"][-1]["frame"]):
                check = pair["convergence"]
                if digest(check["image"]) != check["imageSha256"] or digest(check["report"]) != check["reportSha256"]:
                    raise ValueError("convergence evidence changed")
                check_report = read_json(check["report"])
                sampling = check_report["captureSampling"]
                validate_report(check_report, sampling["measuredFrames"], sampling["firstFrameIndex"])
                validate_pair(moving_report, check_report, manifest.get("candidateOwnViewsRequired", False))
                if sampling["measuredFrames"] != reference_report["captureSampling"]["measuredFrames"] + 32:
                    raise ValueError("convergence check did not add 32 stationary frames")
                convergence_image = read_ppm(check["image"])
                if convergence_image.shape != reference.shape:
                    raise ValueError("convergence image dimensions mismatch")
            for window in windows:
                x, y, size = (window[k] for k in ("x", "y", "size"))
                if size != SIZE or min(x, y) < 0 or x + size > moving.shape[1] or y + size > moving.shape[0] - 96:
                    raise ValueError("invalid window or possible bottom overlay")
                a, b = reference[y:y + size, x:x + size], moving[y:y + size, x:x + size]
                # Calibration perturbs the displayed patch only; references remain immutable.
                if perturbation is not None:
                    b = perturbation(case["name"], window["id"], b)
                row = {"frame": pair["frame"], "window": window["id"], "distance": window["distance"], **register(a, b)}
                old = previous.get(window["id"])
                context = reference[max(0, y - 64):y + size + 64, max(0, x - 64):x + size + 64]
                moving_context = moving[max(0, y - 64):y + size + 64, max(0, x - 64):x + size + 64]
                jitter = sampling_displacement(reference_report, manifest["identity"])
                if old and pair["frame"] == old[0] + 1:
                    stationary = old[2:4] == (pair["camera"], pair["effectiveCloudTime"])
                    observed = reference_flow(old[1], context)
                    row["phaseMatchedReferenceFlow"] = observed
                    row["referenceFlow"] = scene_flow(observed, old[4], jitter, stationary)
                    row["jitterCorrectedReferenceFlow"] = row["referenceFlow"]
                    row["displayedFlow"] = reference_flow(old[5], moving_context)
                    row["directionSource"] = ("stationary-pose/time" if stationary else
                                              "reference-minus-pinned-jitter" if jitter is not None else "unavailable")
                    if (not stationary and jitter is not None and any(jitter) and
                            old[3] == pair["effectiveCloudTime"] and row["referenceFlow"] is not None):
                        direction = translation_direction(case["name"], old[2], pair["camera"], window, manifest["identity"])
                        if direction is not None:
                            row["referenceFlow"] = (np.array(direction) * np.linalg.norm(row["referenceFlow"])).tolist()
                            row["directionSource"] = "pinned-camera-translation"
                row["referenceSamplingDisplacement"] = jitter
                previous[window["id"]] = (pair["frame"], context.copy(), pair["camera"], pair["effectiveCloudTime"],
                                          jitter, moving_context.copy())
                rows.append(row)
                if convergence_image is not None:
                    convergence_rows.append({"frame": pair["frame"], "window": window["id"],
                                             **convergence_row(a, convergence_image[y:y + size, x:x + size])})
            # Keep one image pair plus previous small patches, never a whole run.
            del a, b, context, moving, reference, convergence_image
        summary = summarize(rows, len(case["pairs"]) * len(windows))
        summary["convergencePassed"] = bool(convergence_rows and all(r["converged"] for r in convergence_rows))
        summary["convergenceSharpnessUnavailable"] = sum(not r.get("sharpnessAvailable") for r in convergence_rows)
        if case.get("measurement") == "appearance":
            summary["eligible"] = bool(summary["coverage"] >= 0.8 and summary["sharpnessP10Ratio"] is not None and
                                       summary["sharpnessP10Ratio"] >= 0.85)
        summary["eligible"] &= summary["convergencePassed"]
        cases.append({"name": case["name"], "windows": windows,
                      "measurement": case.get("measurement", "motion"),
                      "sceneConditions": case.get("sceneConditions"),
                      "frames": [p["frame"] for p in case["pairs"]], "rows": rows,
                      "referenceIdentity": [{"sha256": p["hashes"]["reference"],
                                             "camera": p["camera"], "cloudTime": p["effectiveCloudTime"],
                                             "samplingIndex": p["samplingIndex"]} for p in case["pairs"]],
                      "summary": summary, "convergence": convergence_rows,
                      "additionalCandidateParameters": additions,
                      "byFrame": [{"frame": frame, "summary": summarize([r for r in rows if r["frame"] == frame], len(windows))}
                                  for frame in sorted({r["frame"] for r in rows})],
                      "byDistance": {d: summarize([r for r in rows if r["distance"] == d],
                                     sum(w["distance"] == d for w in windows) * len(case["pairs"]))
                                     for d in sorted({w["distance"] for w in windows})},
                      "byPhase": {phase: summarize([r for r in rows if predicate(r["frame"])],
                                  sum(predicate(p["frame"]) for p in case["pairs"]) * len(windows))
                                  for phase, predicate in (("still", lambda f: f <= 80),
                                                           ("moving", lambda f: 80 < f <= 140),
                                                           ("afterStop", lambda f: f > 140))},
                      "performance": case.get("performance")})
    return {"schema": SCHEMA, "scorerVersion": SCORER_VERSION,
            "identity": manifest["identity"], "failures": manifest.get("failures", []),
            "candidateOwnViewsRequired": manifest.get("candidateOwnViewsRequired", False), "cases": cases}


def window_shake(rows, frames):
    """Shake P90 of one window over its own adjacent valid frames."""
    return summarize(sorted(rows, key=lambda r: r["frame"]), frames)["shakeP90PxPerFrame"]


def worsening(key, value, baseline):
    """Signed change in the metric's bad direction; an improvement is negative."""
    if value is None or baseline is None:
        return None
    direction = WORSE[key]
    if direction == "magnitude":
        return abs(value) - abs(baseline)
    return direction * (value - baseline)


def calibrate_report(baseline, combinations, method=None, seed=CALIBRATION_SEED, count=CALIBRATION_REALIZATIONS):
    """Freeze comparison allowances from what two renders of one instant actually differ by.

    `combinations` score the original with one repeatability choice applied to every moving patch
    (combination_perturbation), so every row is measured under each measured difference added and
    subtracted: a fluctuation always shows its worsening side. Joint realizations then draw one
    choice per row independently, as separate renders would differ, from those row measurements.
    Each allowance is SAFETY_FACTOR times the largest worsening observed and zero if nothing got
    worse: a shift that every choice shares in the improving direction is never granted. The
    existing physical floors remain. Use only the original; never calibrate from a candidate.
    """
    if len(combinations) < 2:
        raise ValueError("calibration needs every measured difference added and subtracted")
    rng = np.random.default_rng(seed)
    result = copy.deepcopy(baseline)
    cases = {}
    for index, case in enumerate(baseline["cases"]):
        variants = [c["cases"][index] for c in combinations]
        if any(v["name"] != case["name"] or v["windows"] != case["windows"] or v["frames"] != case["frames"] for v in variants):
            raise ValueError("calibration area/frames differ")
        original = {(r["frame"], r["window"]): r for r in case["rows"] if r.get("valid")}
        keys = list(original)
        rows = [{(r["frame"], r["window"]): r for r in v["rows"] if r.get("valid")} for v in variants]
        if any(not original.keys() <= measured.keys() for measured in rows):
            raise ValueError("calibration lost an original match; inspect the perturbation")
        joint = [[rows[choice][key] for choice, key in zip(draw, keys)]
                 for draw in rng.integers(len(rows), size=(count, len(keys)))]
        summaries = [summarize(realization, case["summary"]["expected"]) for realization in joint]
        worst, best = {}, {}
        for key in METRIC_ALLOWANCES:
            changes = [worsening(key, s.get(key), case["summary"].get(key)) for s in summaries]
            changes = [c for c in changes if c is not None]
            worst[key] = max([0.0] + changes)
            best[key] = max([0.0] + [-c for c in changes])
        # Edges pool every frame and choice of their window: the window's content sets how much a
        # render difference moves its edges, and a noisy window must not loosen a textured one.
        edges, windows = [], []
        frames = len(case["frames"])
        for window in case["windows"]:
            members = [i for i, key in enumerate(keys) if key[1] == window["id"]]
            losses = {}
            for i in members:
                key = keys[i]
                if not original[key].get("sharpnessAvailable"):
                    continue
                if any(not measured[key].get("sharpnessAvailable") for measured in rows):
                    raise ValueError("sharpness availability must not depend on the moving image")
                losses[key] = [original[key]["sharpnessRatio"] - measured[key]["sharpnessRatio"] for measured in rows]
            pooled = [v for values in losses.values() for v in values]
            tolerance = SAFETY_FACTOR * max([0.0] + pooled)
            edges += [{"frame": key[0], "window": key[1], "largestLoss": max([0.0] + values),
                       "largestGainNotGranted": max([0.0] + [-v for v in values]), "tolerance": tolerance}
                      for key, values in losses.items()]
            shake = window_shake([original[keys[i]] for i in members], frames)
            changes = [worsening("shakeP90PxPerFrame", window_shake([realization[i] for i in members], frames), shake)
                       for realization in joint]
            changes = [c for c in changes if c is not None]
            windows.append({"window": window["id"], "sharpnessRows": len(losses),
                            "largestSharpnessLoss": max([0.0] + pooled), "sharpnessTolerance": tolerance,
                            "shakeP90PxPerFrame": shake, "largestShakeWorsening": max([0.0] + changes),
                            "largestShakeImprovementNotGranted": max([0.0] + [-c for c in changes]),
                            "shakeTolerance": SAFETY_FACTOR * max([0.0] + changes)})
        cases[case["name"]] = {"largestWorsening": worst, "largestImprovementNotGranted": best,
                              "tolerances": {key: max(floor, SAFETY_FACTOR * worst[key])
                                             for key, floor in METRIC_ALLOWANCES.items()},
                              "windows": windows, "edges": edges,
                              "combinationSummaries": [summarize([measured[key] for key in keys], case["summary"]["expected"])
                                                       for measured in rows]}
    result["comparisonCalibration"] = {**(method or {}), "combinations": len(combinations), "seed": seed,
                                       "realizations": count, "safetyFactor": SAFETY_FACTOR,
                                       "rule": "allowance = safety factor x largest worsening over every row choice "
                                               "and joint realization; improvements are never granted; physical floors kept",
                                       "cases": cases}
    return result


def against_original(original, candidate):
    """Keep the common original references, and separately inspect candidate histories.

    Image hashes are never compared across builds here. Each score subsequently
    validates the hashes, reports, actual poses, cloud times and sampling phases.
    """
    if original.get("schema") != SCHEMA or candidate.get("schema") != SCHEMA:
        raise ValueError("unsupported manifest schema")
    if original.get("failures") or candidate.get("failures"):
        raise ValueError("reference pairing contains failed captures")
    for key in CAPTURE_CONDITIONS:
        if original.get("identity", {}).get(key) != candidate.get("identity", {}).get(key):
            raise ValueError(f"comparison capture condition differs: {key}")
    if [c["name"] for c in original["cases"]] != [c["name"] for c in candidate["cases"]]:
        raise ValueError("comparison cases differ")
    own = copy.deepcopy(candidate)
    common = copy.deepcopy(candidate)
    for a, b, c in zip(original["cases"], own["cases"], common["cases"]):
        if [p["frame"] for p in a["pairs"]] != [p["frame"] for p in b["pairs"]]:
            raise ValueError("comparison frames differ")
        if a.get("measurement") != b.get("measurement") or a.get("sceneConditions") != b.get("sceneConditions"):
            raise ValueError("comparison measurement/scene conditions differ")
        b["windows"] = copy.deepcopy(a["windows"])
        c["windows"] = copy.deepcopy(a["windows"])
        c["pairs"] = copy.deepcopy(a["pairs"])
        for original_pair, candidate_pair in zip(c["pairs"], b["pairs"]):
            for key in ("moving", "movingReport"):
                original_pair[key] = candidate_pair[key]
                original_pair["hashes"][key] = candidate_pair["hashes"][key]
    common["originalReferenceRevision"] = original.get("identity", {}).get("revision")
    common["candidateOwnViewsRequired"] = True
    return common, own


def metric_deltas(baseline, candidate):
    metrics = ("valid", "expected", "coverage", "shakeP90PxPerFrame", "shakePairs", "offsetP90Px",
               "signedLagMeanPx", "signedLagMedianPx", "signedLagP90Px", "lagCount",
               "sharpnessP10Ratio", "sharpnessMedianRatio", "sharpnessAvailable", "alignedMaeMedian",
               "lumaBiasMedian", "offsetMaxPx", "signedLagAbsP90Px", "displayedStepP90PxPerFrame",
               "displayedExcessP90PxPerFrame")
    return {key: {"baseline": baseline.get(key), "candidate": candidate.get(key),
                  "delta": candidate[key] - baseline[key] if baseline.get(key) is not None and
                  candidate.get(key) is not None else None} for key in metrics}


def compare_reports(baseline, candidate, own=None):
    """A low shake number alone cannot pass: keep the same denominator/edges/lag."""
    results = []
    if baseline.get("failures") or candidate.get("failures"):
        raise ValueError("comparison contains failed captures")
    if baseline.get("scorerVersion") != candidate.get("scorerVersion"):
        raise ValueError("scorer versions differ; rescore both raw manifests")
    if "comparisonCalibration" not in baseline:
        raise ValueError("baseline needs calibration; run calibrate on the original manifest")
    if candidate.get("candidateOwnViewsRequired") and own is None:
        raise ValueError("candidate-own score required for original-reference comparison")
    if own is not None:
        if own.get("failures") or own.get("identity") != candidate.get("identity"):
            raise ValueError("candidate-own score has failures or a different build identity")
        if own.get("scorerVersion") != candidate.get("scorerVersion"):
            raise ValueError("candidate-own scorer version differs; rescore its raw manifest")
        if [c["name"] for c in own["cases"]] != [c["name"] for c in candidate["cases"]]:
            raise ValueError("candidate-own cases differ")
    for key in CAPTURE_CONDITIONS:
        if baseline.get("identity", {}).get(key) != candidate.get("identity", {}).get(key):
            raise ValueError(f"comparison capture condition differs: {key}")
    if [c["name"] for c in baseline["cases"]] != [c["name"] for c in candidate["cases"]]:
        raise ValueError("comparison cases differ")
    for index, (a, b) in enumerate(zip(baseline["cases"], candidate["cases"])):
        if a["windows"] != b["windows"] or a["frames"] != b["frames"]:
            raise ValueError("comparison area/frames differ")
        if a.get("referenceIdentity") != b.get("referenceIdentity"):
            raise ValueError("comparison must retain the original static references and capture conditions")
        if a.get("measurement") != b.get("measurement") or a.get("sceneConditions") != b.get("sceneConditions"):
            raise ValueError("comparison measurement/scene conditions differ")
        ar, br = a["summary"], b["summary"]
        calibration = baseline["comparisonCalibration"]["cases"][a["name"]]
        tolerance = calibration["tolerances"]
        original_valid = {(r["frame"], r["window"]) for r in a["rows"] if r.get("valid")}
        common = summarize([r for r in b["rows"] if (r["frame"], r["window"]) in original_valid], ar["expected"])
        checks = {"coverage": br["valid"] >= ar["valid"] and br["coverage"] >= 0.8,
                  "sharpness": br["sharpnessP10Ratio"] is not None and
                  br["sharpnessP10Ratio"] >= max(0.85, (ar["sharpnessP10Ratio"] or 0) - tolerance["sharpnessP10Ratio"]),
                  "residual": common["offsetP90Px"] is not None and ar["offsetP90Px"] is not None and
                  common["offsetP90Px"] <= ar["offsetP90Px"] + tolerance["offsetP90Px"],
                  "offsetTail": common["offsetMaxPx"] is not None and ar["offsetMaxPx"] is not None and
                  common["offsetMaxPx"] <= ar["offsetMaxPx"] + tolerance["offsetMaxPx"],
                  "photometry": common["alignedMaeMedian"] is not None and ar["alignedMaeMedian"] is not None and
                  common["alignedMaeMedian"] <= ar["alignedMaeMedian"] + tolerance["alignedMaeMedian"],
                  "shake": common["shakeP90PxPerFrame"] is not None and ar["shakeP90PxPerFrame"] is not None and
                  common["shakeP90PxPerFrame"] <= ar["shakeP90PxPerFrame"] + tolerance["shakeP90PxPerFrame"]}
        if a.get("measurement") == "appearance":
            checks["shake"] = True  # single-frame appearance has no shake statistic
        checks["lag"] = bool(common["lagCount"] >= ar["lagCount"] and
                             ((common["signedLagMeanPx"] is None and ar["signedLagMeanPx"] is None) or
                              (common["signedLagMeanPx"] is not None and ar["signedLagMeanPx"] is not None and
                               abs(common["signedLagMeanPx"]) <= abs(ar["signedLagMeanPx"]) + tolerance["signedLagMeanPx"] and
                               abs(common["signedLagMedianPx"]) <= abs(ar["signedLagMedianPx"]) + tolerance["signedLagMedianPx"])))
        checks["lagTail"] = bool((common["signedLagAbsP90Px"] is None and ar["signedLagAbsP90Px"] is None) or
                                  (common["signedLagAbsP90Px"] is not None and ar["signedLagAbsP90Px"] is not None and
                                   common["signedLagAbsP90Px"] <= ar["signedLagAbsP90Px"] + tolerance["signedLagAbsP90Px"]))
        # Do not exchange hard baseline patches for easier ones at equal counts.
        new_valid = {(r["frame"], r["window"]) for r in b["rows"] if r.get("valid")}
        checks["sameMatches"] = original_valid <= new_valid
        original_rows = {(r["frame"], r["window"]): r for r in a["rows"] if r.get("valid")}
        new_rows = {(r["frame"], r["window"]): r for r in b["rows"] if r.get("valid")}
        # The common reference alone decides where sharpness is measured.
        if any(key in new_rows and new_rows[key].get("sharpnessAvailable") != row.get("sharpnessAvailable")
               for key, row in original_rows.items()):
            raise ValueError("sharpness availability differs; compare against the same original references")
        edge_tolerances = {(r["frame"], r["window"]): r["tolerance"] for r in calibration["edges"]}
        checks["eachEdge"] = all(key in new_rows and new_rows[key]["sharpnessRatio"] >= row["sharpnessRatio"] - edge_tolerances[key]
                                 for key, row in original_rows.items() if row.get("sharpnessAvailable"))
        # Shake per window on the original matches, so a noisy window cannot hide a textured one.
        if [w["window"] for w in calibration.get("windows", [])] != [w["id"] for w in a["windows"]]:
            raise ValueError("baseline calibration lacks per-window allowances; recalibrate the original")
        window_checks = []
        for window in calibration["windows"]:
            keys = [key for key in original_rows if key[1] == window["window"]]
            old = window_shake([original_rows[key] for key in keys], len(a["frames"]))
            new = window_shake([new_rows[key] for key in keys if key in new_rows], len(a["frames"]))
            window_checks.append({"window": window["window"], "baseline": old, "candidate": new,
                                  "tolerance": window["shakeTolerance"],
                                  "passed": old is None or (new is not None and new <= old + window["shakeTolerance"])})
        if a.get("measurement") != "appearance":
            checks["eachWindowShake"] = bool(window_checks) and all(w["passed"] for w in window_checks)
        if own is not None:
            c = own["cases"][index]
            if c["windows"] != b["windows"] or c["frames"] != b["frames"]:
                raise ValueError("candidate-own comparison area/frames differ")
            metadata = lambda case: [{k: v for k, v in item.items() if k != "sha256"}
                                     for item in case.get("referenceIdentity", [])]
            if metadata(c) != metadata(b):
                raise ValueError("candidate-own camera/time/sampling alignment differs")
            checks["candidateOwnConvergence"] = c["summary"].get("convergencePassed") is True
            checks["candidateOwnQuality"] = c["summary"]["eligible"]
            # Its own converged views must keep every edge the original could measure.
            own_rows = {(r["frame"], r["window"]): r for r in c["rows"] if r.get("valid")}
            checks["candidateOwnEdges"] = all(key in own_rows and own_rows[key].get("sharpnessAvailable")
                                              for key, row in original_rows.items() if row.get("sharpnessAvailable"))
        # A baseline's weak edges or lost matches are findings that can be repaired.
        # The candidate must still pass every quality guard and retain each old match.
        results.append({"case": a["name"], "measurement": a.get("measurement", "motion"), "checks": checks,
                        "baselineEligible": ar["eligible"], "candidateEligible": br["eligible"],
                        "tolerances": tolerance, "edgeTolerances": calibration["edges"], "windowShake": window_checks,
                        "failedGuards": [key for key, value in checks.items() if not value],
                        "deltas": metric_deltas(ar, br), "commonMatchDeltas": metric_deltas(ar, common),
                        "accepted": bool(br["eligible"] and all(checks.values()))})
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture", help="resumable crew-locked capture; failures do not stop other cases")
    cap.add_argument("--aircli", type=Path, default=Path("build/apps/aircli/Release/aircli.exe"))
    cap.add_argument("--crew", type=Path, required=True, help="crew office entry point; renderer runs inside its GPU lock")
    cap.add_argument("--shaders", type=Path, default=Path("build/shaders"))
    cap.add_argument("--build-identity", type=Path, help="pinned identity or frozen-build.json; verify payloads and retain build revision")
    cap.add_argument("--out", type=Path, required=True)
    cap.add_argument("--cases", default=",".join(CASES))
    cap.add_argument("--frames", help="zero-based; end exclusive; default 120:124, or 136:149 for stop")
    cap.add_argument("--reference-frames", type=int, default=160)
    cap.add_argument("--jitter-phases", type=int, default=32, help="pin the build's Halton sequence length for unfiltered output")
    cap.add_argument("--timeout", type=int, default=180, help="seconds per renderer process inside GPU lock")
    cap.add_argument("--no-validation", action="store_true", help="matched long captures; retain an independent validation smoke")
    prep = commands.add_parser("prepare", help="propose fixed windows and matching crops for inspection")
    prep.add_argument("manifest", type=Path)
    prep.add_argument("--output", type=Path, required=True, help="new manifest; source evidence is never rewritten")
    scoring = commands.add_parser("score", help="offline only; validates reports before scoring")
    scoring.add_argument("manifest", type=Path)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--realization", type=int, help="held-out seed: one independent draw of the converged-pair "
                                                         "differences calibrate measures")
    calibration = commands.add_parser("calibrate", help="score original and freeze allowances from its own "
                                                        "converged-pair differences, added and subtracted")
    calibration.add_argument("manifest", type=Path)
    calibration.add_argument("--output", type=Path, required=True, help="new baseline score with measured comparison allowances")
    comparison = commands.add_parser("compare", help="offline quality guards against blur, lag and missing matches")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--output", type=Path, required=True)
    comparison.add_argument("--own-score", type=Path, help="required after against-original; validate candidate's own converged views")
    pairing = commands.add_parser("against-original", help="reuse original windows/references and retain candidate's own views")
    pairing.add_argument("original", type=Path)
    pairing.add_argument("candidate", type=Path)
    pairing.add_argument("--output", type=Path, required=True, help="candidate motion against original references")
    pairing.add_argument("--own-output", type=Path, required=True, help="candidate motion against its own converged views")
    options = parser.parse_args(argv)
    start = time.perf_counter()
    try:
        if options.command == "capture":
            if not 32 <= options.reference_frames <= FIRST_SAMPLE or options.jitter_phases < 1:
                raise ValueError("reference frames must be 32..256")
            return capture(options)
        # Every offline command writes new artifacts. Capture alone is resumable.
        outputs = [options.output] + ([options.own_output] if options.command == "against-original" else [])
        if len({p.resolve() for p in outputs}) != len(outputs):
            raise ValueError("common and candidate-own manifests need different output paths")
        for path in outputs:
            if path.exists():
                raise ValueError(f"output already exists; choose a fresh path: {path}")
        if options.command == "prepare":
            return prepare(options)
        if options.command in ("score", "calibrate"):
            manifest = read_json(options.manifest)
            realization = getattr(options, "realization", None)
            if realization is not None and realization == CALIBRATION_SEED:
                raise ValueError("a held-out realization must not reuse the calibration seed")
            fields = repeatability_fields(manifest) if options.command == "calibrate" or realization is not None else None
            method = {"method": "each moving patch plus or minus one measured converged-pair difference of its "
                                "window (endpoint convergence image minus its reference), as measured",
                      "scope": "moving measurement patches only; references and stored images never change",
                      "fields": field_statistics(fields)} if fields else None
            report = score_manifest(manifest, repeatability_perturbation(fields, realization)
                                    if realization is not None else None)
            if realization is not None:
                report["realization"] = {**method, "seed": realization}
            report["baselineScoreElapsedSeconds"] = time.perf_counter() - start
            if options.command == "calibrate":
                combinations, elapsed = [], []
                count = combination_count(fields)
                for index in range(count):
                    combination_start = time.perf_counter()
                    combinations.append(score_manifest(manifest, combination_perturbation(fields, index)))
                    elapsed.append(time.perf_counter() - combination_start)
                    print(f"ok   calibration choice {index + 1}/{count}", flush=True)
                report = calibrate_report(report, combinations, method=method)
                report["comparisonCalibration"]["combinationElapsedSeconds"] = elapsed
            report["sourceManifest"] = str(options.manifest.resolve())
            report["sourceManifestSha256"] = digest(options.manifest)
            report["harnessElapsedSeconds"] = time.perf_counter() - start
            report["peakWorkingSetBytes"] = peak_working_set()
            write_json(options.output, report)
            text = lambda v: f"{v:.3f}" if v is not None else "n/a"
            for case in report["cases"]:
                s = case["summary"]
                print(f"{'ok  ' if s['eligible'] else 'WARN'} {case['name']}: valid {s['valid']}/{s['expected']}; "
                      f"sharpness {s['sharpnessAvailable']} measured, P10 {text(s['sharpnessP10Ratio'])}; "
                      f"shake P90 {text(s['shakeP90PxPerFrame'])} px/frame; offset P90 {text(s['offsetP90Px'])} px")
            return 1 if report["failures"] else 0
        if options.command == "against-original":
            if options.output.resolve() == options.own_output.resolve():
                raise ValueError("common and candidate-own manifests need different output paths")
            common, own = against_original(read_json(options.original), read_json(options.candidate))
            write_json(options.output, common)
            write_json(options.own_output, own)
            print("ok   retained original references/windows; score both common and candidate-own manifests")
            return 0
        results = compare_reports(read_json(options.baseline), read_json(options.candidate),
                                  read_json(options.own_score) if options.own_score else None)
        write_json(options.output, results)
        for result in results:
            print(f"{'ok  ' if result['accepted'] else 'FAIL'} {result['case']}: {result['checks']}")
        return 0 if results and all(r["accepted"] for r in results) else 1
    except (ValueError, OSError, KeyError, StopIteration) as error:
        print(f"FAIL {options.command}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_render":
        # Internal crew-locked child. subprocess.run kills and waits for its own
        # renderer on timeout, before the crew releases the GPU lock.
        with Path(sys.argv[3]).open("w", encoding="utf-8") as render_log:
            started = time.perf_counter()
            try:
                result = subprocess.run(sys.argv[4:], stdout=render_log, stderr=subprocess.STDOUT,
                                        timeout=int(sys.argv[2]), check=False)
                raise SystemExit(result.returncode)
            except subprocess.TimeoutExpired:
                render_log.write(f"\nFAIL renderer exceeded {sys.argv[2]} seconds; own child terminated\n")
                raise SystemExit(124)
            finally:
                write_json(Path(sys.argv[3]).with_suffix(".timing.json"),
                           {"rendererElapsedSeconds": time.perf_counter() - started,
                            "childTimeoutSeconds": int(sys.argv[2]), "includesGpuQueue": False})
    raise SystemExit(main())
