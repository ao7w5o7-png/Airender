"""Score animated hybrid sunlight against freeze-frame references.

Run via the shared GPU runner. First run "reference" once on the baseline pack,
then compare arbitrary named runs with --shaders and optional --set KEY=VALUE.
Frames are zero-based, matching aircli's animation clock and output suffixes.
Full scoring requires motion that covers and releases ground pixels; a supplied
scene or rig without those regions fails the existing coverage check.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image


BASE = Path(__file__).resolve().parents[2]
BUILD = BASE / "build"
ASSET = BASE / ".deps/scenes/skinned/Models/CesiumMan/glTF-Binary/CesiumMan.glb"
WIDTH, HEIGHT = 768, 432
SUN = "45,130"
STEP, STOP, COUNT = 1 / 32, 24, 33
POSES = (8, 9, 16, 17, 23, 24)
HOLD = (25, 28, 32)
SAMPLES = POSES + HOLD


def settings(kind, rate, rays):
    if kind == "depth":
        return dict(accumulate=0, debugView=5, debugScale=8, raster=0, maxBounces=1, spp=1)
    ref = kind == "reference"
    return dict(accumulate=0, hybrid=1, debugView=23, hybridGrassShadows=0,
                hybridShadowRate=1 if ref else rate, hybridShadowHistory=128 if ref else 32,
                hybridSunRays=16 if ref else rays, hybridShadowFilter=int(not ref))


def verify(data, kind, pose, options, scene="skinned_sample", joints=19):
    feature = data["features"][0]
    frames = data["frames"]
    if (not data["passed"] or data["scene"] != scene or
            (data["width"], data["height"]) != (WIDTH, HEIGHT) or
            len(frames) != (128 if pose is not None else COUNT) or
            any(feature["parameters"][key]["value"] != value for key, value in options.items())):
        raise ValueError("wrong scene, dimensions, settings or frame count")
    for i, frame in enumerate(frames):
        f = frame["figures"]
        time = (min(i, STOP) if pose is None else pose) * STEP
        if (frame["frame"] != i or f["time"] != time or f["joints"] != joints or
                f["jitterX"] or f["jitterY"] or f["visible"] != 1 or
                (pose is None and 0 < i <= STOP and f["skinnedVertices"] == 0) or
                (i > STOP and f["skinnedVertices"] != 0)):
            raise ValueError(f"mismatched pose or motion on frame {i}")
    if kind != "depth":
        status = feature["status"]["hybrid"]
        if (status["direct"] != "on" or status["historyResets"] != 1 or
                any(frame["figures"]["historyReset"] for frame in frames[1:])):
            raise ValueError("inactive lighting or unexpected history reset")


def render(args, directory, kind, pose=None):
    prefix = directory / (f"ref-{pose}" if pose is not None else kind)
    log, report = prefix.with_suffix(".log"), prefix.with_suffix(".json")
    cmd = [args.cli, "render", "--features", "raytracing", "--backend", "d3d12", "--shaders", args.shaders,
           "--width", str(WIDTH), "--height", str(HEIGHT), "--frames", str(COUNT if pose is None else 128),
           "--profile", "--sun", args.sun, "--scene", args.scene, "--wind", "0", "--report", report]
    if args.camera:
        cmd += ["--camera", args.camera]
    if pose is None:
        cmd += ["--anim-step", f"{STEP},{STOP}", "--output-frames", str(COUNT)]
    else:
        cmd += ["--anim-time", str(pose * STEP)]
    options = settings(kind, args.rate, args.rays)
    if kind == "live":
        for flag in args.set:
            name, sep, value = flag.removeprefix("pathtracer.").removeprefix("raytracing.").partition("=")
            if not sep or name in options:
                raise ValueError(f"malformed or conflicting option {flag}")
            options[name] = float(value)
    for key, value in options.items():
        cmd += ["--set", f"raytracing.{key}={value:g}"]
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        output = Path(tmp) / "view.ppm"
        with log.open("wb") as stream:
            result = subprocess.run([*cmd, "--output", output], cwd=BASE, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode or not report.is_file():
            raise RuntimeError(f"capture failed, see {log}")
        data = json.loads(report.read_bytes())
        verify(data, kind, pose, options, args.scene, args.joints)
        for i in ((pose,) if pose is not None else SAMPLES):
            frame = output if pose is not None or i == COUNT - 1 else output.with_name(f"view.{i:04}.ppm")
            with Image.open(frame) as image:
                image.getchannel("R").save(directory / f"{kind}-{i}.png")
    print(kind, pose if pose is not None else "sequence", data["finalCamera"], flush=True)
    return data


def read_frame(path):
    with Image.open(path) as image:
        if image.mode != "L" or image.size != (WIDTH, HEIGHT):
            raise ValueError(f"unexpected image format in {path}")
        return np.asarray(image, dtype=np.float32) / 255


def masks(refs, depths):
    """Derive all regions from references only, independent of each tested renderer."""
    # The ground and camera are static. The furthest observed sample at each pixel
    # approximates the unobstructed depth. Ignore differences of one depth code.
    ground = np.maximum.reduce(list(depths.values()))
    actor = {i: ground - depth > 1.5 / 255 for i, depth in depths.items()}
    span = np.maximum.reduce(list(refs.values())) - np.minimum.reduce(list(refs.values()))
    changed = span > 0.05
    regions = {}
    for i, target in refs.items():
        regions[i] = {"whole": np.ones_like(changed), "motion": changed, "actor": actor[i],
                      "penumbra": (target > 0) & (target < 1)}
        # Freeze the last moving pair's masks for the post-stop decay measurements.
        j = min(i, STOP)
        if j - 1 in refs:
            lit = (target >= 0.95) & ~actor[j]
            regions[i]["uncovered"] = lit & actor[j - 1]
            ground_pair = ~actor[j] & ~actor[j - 1]
            regions[i]["released"] = lit & ground_pair & (refs[j - 1] <= 0.05)
            regions[i]["covered"] = ground_pair & (target <= 0.05) & (refs[j - 1] >= 0.95)
    return regions


def statistics(errors, regions, indices):
    groups = {}
    for i in indices:
        for name, region in regions[i].items():
            groups.setdefault(name, []).append(errors[i][region])
    result = {}
    for name, samples in groups.items():
        values = np.concatenate(samples)
        if len(values):
            result[name] = dict(pixels=len(values), rmse=float(np.sqrt(np.mean(values ** 2, dtype=np.float64))),
                                mae=float(np.mean(abs(values), dtype=np.float64)), bias=float(values.mean()))
    return result


def timings(data):
    measurements = {}
    for gpu in [f["gpu"] for f in data["frames"]] + [data["gpuProfile"]]:
        if not gpu["available"] or not POSES[0] <= gpu["frame"] <= STOP:
            continue
        row = []
        for name, count in (("SunRays", 1), ("ShadowTemporal", 1), ("ShadowFilter", 2)):
            times = [s["ms"] for s in gpu["scopes"] if s["name"] == "Hybrid." + name]
            if len(times) != count:
                raise RuntimeError(f"unexpected GPU scope count for {name}")
            row.append(sum(times))
        measurements[gpu["frame"]] = [*row, sum(row)]
    if not measurements:
        raise RuntimeError("no GPU timestamps during motion")
    values = np.array(list(measurements.values()))
    names = ("rays", "temporal", "filter", "sum")
    return dict(frames=len(values), median_ms=dict(zip(names, np.median(values, axis=0).tolist())),
                sum_p95_ms=float(np.percentile(values[:, -1], 95)))


def score(folder, target, data):
    refs = {i: read_frame(target / f"reference-{min(i, STOP)}.png") for i in SAMPLES}
    depths = {i: read_frame(target / f"depth-{i}.png") for i in SAMPLES}
    if any(not np.array_equal(depths[STOP], depths[i]) for i in HOLD):
        raise RuntimeError("the worker moved during the hold")
    regions = masks(refs, depths)
    errors = {i: read_frame(folder / f"live-{i}.png") - refs[i] for i in SAMPLES}
    walk = statistics(errors, regions, POSES)
    if set(walk) != {"whole", "motion", "actor", "penumbra", "uncovered", "released", "covered"}:
        raise RuntimeError("incomplete dynamic test coverage")
    frames = {i: statistics(errors, regions, [i]) for i in SAMPLES}
    gpu = timings(data)
    result = dict(walk=walk, frames=frames, gpu=gpu)
    (folder / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for label, values in [("walk", walk), *((str(i), frames[i]) for i in HOLD)]:
        print(label, "RMSE", *[f"{name}={item['rmse']:.6f}" for name, item in values.items()])
    print("moving GPU ms", gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("name", help="reference, baseline or a new variant name")
    parser.add_argument("--root", type=Path, default=BUILD / "anim-shadow", help="capture root directory")
    parser.add_argument("--shaders", type=Path, default=BUILD / "shaders", help="shader directory")
    parser.add_argument("--cli", type=Path, default=BUILD / "apps/aircli/Release/aircli.exe", help="aircli executable")
    parser.add_argument("--rate", type=int, choices=(1, 2), default=1)
    parser.add_argument("--rays", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--set", action="append", default=[], help="extra numeric raytracing option KEY=VALUE")
    parser.add_argument("--scene", default="skinned_sample", help="animated scene name or scene file")
    parser.add_argument("--camera", help="EX,EY,EZ,TX,TY,TZ[,FOV]; default scene camera")
    parser.add_argument("--sun", default=SUN, help="sun ELEVATION,AZIMUTH")
    parser.add_argument("--asset", type=Path, default=ASSET, help="animated asset to fingerprint; default requires air.py fetch-scenes skinned. A custom --scene must load this asset.")
    parser.add_argument("--joints", type=int, default=19, help="expected rig joint count")
    args = parser.parse_args()
    if not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("use a simple run name")
    if not args.asset.is_file():
        parser.error(f"missing animated asset {args.asset}; run air.py fetch-scenes skinned or supply --scene, --asset and --joints")
    if args.name == "reference" and (args.set or args.rate != 1 or args.rays != 1):
        parser.error("fixed references do not accept live settings")
    if args.name != "reference" and not (args.root / "reference/identity.json").is_file():
        parser.error("create a reference run first")
    args.cli, args.shaders = args.cli.resolve(), args.shaders.resolve()
    folder = args.root.resolve() / args.name
    folder.mkdir(exist_ok=True, parents=True)
    identity = {"worker": hashlib.sha256(args.asset.read_bytes()).hexdigest(), "scene": args.scene, "joints": args.joints, "sun": args.sun,
                "width": WIDTH, "height": HEIGHT, "step": STEP, "stop": STOP}
    target = folder.parent / "reference"
    if args.name == "reference":
        cameras = {render(args, folder, "depth")["finalCamera"]}
        for i in POSES:
            cameras.add(render(args, folder, "reference", i)["finalCamera"])
        if len(cameras) != 1:
            raise RuntimeError("camera changed during reference generation")
        identity["camera"] = cameras.pop()
        (folder / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
        return
    data = render(args, folder, "live")
    identity["camera"] = data["finalCamera"]
    if identity != json.loads((target / "identity.json").read_bytes()):
        raise ValueError("camera, lighting, timing or worker differs from reference")
    score(folder, target, data)


if __name__ == "__main__":
    main()
