"""Plan and capture a lighting study. All artistic decisions live in the brief and the scene binding."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METRICS = ("mean", "p10", "p50", "p95", "p99", "clipped")
FEATURES = ["pathtracer", "exposure", "tonemap"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"{path}: duplicate JSON key")
        return obj

    def invalid(value):
        raise ValueError(f"{path}: invalid number {value}")

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique, parse_constant=invalid)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def fields(item, required, optional=""):
    require(isinstance(item, dict), "Expected a JSON object")
    missing = set(required.split()) - item.keys()
    unknown = item.keys() - set((required + " " + optional).split())
    require(not missing, f"Missing keys {sorted(missing)}")
    require(not unknown, f"Unknown keys {sorted(unknown)}")


def words(value):
    return isinstance(value, str) and bool(value.strip())


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def vector(values, size, name):
    require(isinstance(values, list) and len(values) == size and all(map(number, values)),
            f"{name} requires {size} finite numbers")


def identifier(name):
    require(isinstance(name, str) and re.fullmatch("[a-z][a-z0-9-]{0,47}", name),
            f"Use a short lowercase identifier for {name!r}")


def select(items, chosen, name):
    require(isinstance(items, list) and items, f"Missing {name}")
    keys = set()
    for item in items:
        require(isinstance(item, dict) and words(item.get("label")), f"Missing {name} label")
        identifier(item.get("id"))
        require(item["id"] not in keys, f"Duplicate {name} id {item['id']}")
        keys.add(item["id"])
    require(not chosen or chosen in keys, f"Unknown {name} {chosen!r}")
    return [item for item in items if not chosen or chosen == item["id"]]


def check_view(view, rules):
    fields(view, "id label camera", "regions checks")
    camera = view["camera"]
    vector(camera, 7, "camera")
    require(0 < camera[-1] < 180 and math.dist(camera[:3], camera[3:6]) > 1e-5, "Invalid camera target or FOV")
    regions = view.get("regions", {})
    require(isinstance(regions, dict) and "frame" not in regions, "Reserve 'frame' for the entire image")
    for name, bounds in regions.items():
        identifier(name)
        vector(bounds, 4, name)
        x, y, right, bottom = bounds
        require(0 <= x < right <= 1 and 0 <= y < bottom <= 1, f"Invalid region {name}")
    checks = view.get("checks", [])
    require(isinstance(checks, list), "Expected a list of checks")
    for check in checks:
        fields(check, "rule region metric", "min max against")
        require(check["rule"] in rules and check["metric"] in METRICS, "Unknown rule or metric")
        for field in ("region", "against"):
            region = check.get(field, "frame")
            require(region == "frame" or region in regions, f"Unknown region {region}")
        bounds = [check[k] for k in ("min", "max") if k in check]
        require(bounds and all(map(number, bounds)) and bounds == sorted(bounds), "Invalid check limits")


def check_state(state):
    fields(state, "id label ev fog", "sun aerosols multiple contrast")
    require(number(state["ev"]), "Use a finite EV100 for each state")
    if "sun" in state:
        vector(state["sun"], 2, "sun")
        require(-90 <= state["sun"][0] <= 90, "Sun elevation outside -90..90")
    if "aerosols" in state:
        require("sun" in state and number(state["aerosols"]) and state["aerosols"] >= 0,
                "Aerosols require a physical sky and a non-negative depth")
    if "contrast" in state:
        vector(state["contrast"], 2, "contrast")
        require(all(0 <= x <= 1 for x in state["contrast"]), "Local contrast must be in 0..1")
    if state["fog"] == "off":
        require("multiple" not in state, "Scattering requested with fog off")
    else:
        vector(state["fog"], 6, "fog")
        density, _, falloff, albedo, phase, noise = state["fog"]
        require(density > 0 and falloff > 0 and 0 <= albedo <= 1 and -1 < phase < 1 and 0 <= noise <= 1,
                "Invalid height fog")
        value = state.get("multiple", 0)
        require(number(value) and 0 <= value <= 4, "Scattering must be in 0..4")


def plan(path, *, view=None, state=None, frames=None, compare_air=False):
    spec = read(path)
    fields(spec, "schema scene look adaptation size frames spp sources views states")
    require(type(spec["schema"]) is int and spec["schema"] == 1, "Unsupported lighting schema")
    require(all(words(spec[k]) for k in ("scene", "look", "adaptation")), "Missing scene, look or adaptation")
    if Path(spec["scene"]).suffix.lower() in (".glb", ".gltf"):
        asset = (path.parent / spec["scene"]).resolve()
        require(asset.is_file(), f"Missing scene {asset}")
        spec["scene"] = asset.as_posix()
    else:
        require(re.fullmatch("[A-Za-z0-9_]+", spec["scene"]), "Use a named scene or a glTF file")
    look = read(path.parent / spec["look"])
    fields(look, "title intent depth sources transmission air finish", "time")
    require(all(words(v) for k, v in look.items() if k != "time"), "Incomplete look")
    timeline = look.get("time", {})
    require(isinstance(timeline, dict) and all(map(words, timeline.values())), "Invalid time notes")
    rules = read(HERE / "rules.json")
    ids = [r["id"] for r in rules["rules"]]
    require(ids == [f"R{i}" for i in range(1, 11)], "Expected R1 through R10")
    require(isinstance(spec["sources"], list) and spec["sources"], "Describe the motivated sources")
    for choice in spec["sources"]:
        fields(choice, "source receiver shadow transmission air reason")
        require(all(map(words, choice.values())), "Incomplete source decision")
        require(choice["transmission"] in ("plain", "pattern", "tinted", "pattern-and-tint")
                and choice["air"] in ("off", "neutral", "tinted"), "Unknown transmission or air treatment")
    vector(spec["size"], 2, "size")
    require(all(type(n) is int and 1 <= n <= 16384 for n in spec["size"]), "Invalid resolution")
    if frames is not None:
        spec["frames"] = frames
    require(all(type(spec[k]) is int and spec[k] > 0 for k in ("frames", "spp"))
            and spec["spp"] <= 4096 and spec["frames"] * spec["spp"] <= 1048576, "Invalid sample count")
    views = select(spec["views"], view, "view")
    states = select(spec["states"], state, "state")
    for item in spec["views"]:
        check_view(item, ids)
    for item in spec["states"]:
        check_state(item)
    spec.update(views=views, states=states)
    jobs = []
    for light in states:
        for camera in views:
            for control in ([False, True] if compare_air and light["fog"] != "off" else [False]):
                key = light["id"] + "_" + camera["id"] + ("_clear" if control else "")
                jobs.append({"key": key, "state": light["id"], "view": camera["id"], "control": control,
                             "args": arguments(spec, camera, light, control)})
    return {"binding": spec, "look": look, "standard": rules, "jobs": jobs}


def csv(values):
    return ",".join(map(str, values))


def arguments(spec, view, light, control):
    width, height = spec["size"]
    fog = "off" if control else light["fog"]
    args = ["render", "--backend", "d3d12", "--features", ",".join(FEATURES), "--scene", spec["scene"],
            "--width", str(width), "--height", str(height), "--frames", str(spec["frames"]),
            "--camera", csv(view["camera"]), "--ev", str(light["ev"])]
    if "sun" in light:
        args += ["--sun", csv(light["sun"])]
    if "aerosols" in light:
        args += ["--aerosols", str(light["aerosols"])]
    args += ["--fog", "off" if fog == "off" else csv(fog)]
    params = {"pathtracer.accumulate": 1, "pathtracer.spp": spec["spp"],
              "pathtracer.targetSamples": spec["spp"] * spec["frames"],
              "pathtracer.fog": 0 if fog == "off" else 2, "exposure.autoExposure": 0,
              "exposure.compensation": 0, "exposure.local": int("contrast" in light), "tonemap.srgb": 1}
    if "multiple" in light:
        params["pathtracer.fogMultiple"] = light["multiple"]
    if "contrast" in light:
        params["exposure.highlightContrast"], params["exposure.shadowContrast"] = light["contrast"]
    for key, value in params.items():
        args += ["--set", f"{key}={value}"]
    return args


def verify(report, job, spec, camera):
    require(report.get("passed") is True and report.get("errors") == [], "Renderer validation failed")
    require(report["scene"] == spec["scene"] and report["backend"].lower() == "d3d12"
            and [report["width"], report["height"]] == spec["size"], "Unexpected scene, backend or size")
    require(len(report["frames"]) == spec["frames"] and not any(f["validationErrors"] for f in report["frames"]),
            "Missing or invalid frames")
    actual = [float(s) for s in report["finalCamera"].split(",")]
    vector(actual, 7, "finalCamera")

    def forward(pose):
        length = math.dist(pose[:3], pose[3:6])
        require(length > 0, "Degenerate camera")
        return [(pose[i + 3] - pose[i]) / length for i in range(3)]

    require(math.dist(camera[:3], actual[:3]) < 0.001 and abs(actual[6] - camera[6]) < 0.001
            and math.dist(forward(camera), forward(actual)) < 0.001, "Camera drift")
    require([f["name"] for f in report["features"]] == FEATURES, "Unexpected feature chain")
    features = {f["name"]: f for f in report["features"]}
    args = job["args"]
    for index, option in enumerate(args):
        if option == "--set":
            name, value = args[index + 1].split("=")
            feature, key = name.split(".")
            got = features[feature]["parameters"][key]["value"]
            require(math.isclose(float(got), float(value), abs_tol=1e-5), f"{name} read back as {got}")
    exposure = features["exposure"]["status"]
    # A fully bypassed exposure feature has no meter readback. Its cameraEv100 is a placeholder.
    local = features["exposure"]["parameters"]["local"]["value"]
    require(not exposure["adapting"] and exposure["applied"] == bool(local), "Unexpected exposure mode")
    ev = None
    if exposure["applied"]:
        ev = exposure.get("ev100", exposure["cameraEv100"])
        require(abs(ev - float(args[args.index("--ev") + 1])) < 0.001, "Exposure drift")
    status = features["pathtracer"]["status"]
    require(status["accumulatedSamples"] == spec["spp"] * spec["frames"], "Incomplete accumulation")
    fog = status.get("fog", {}).get("mode", "off")
    expected = "off" if args[args.index("--fog") + 1] == "off" else "froxels"
    require(fog == expected, f"Expected fog mode {expected}, got {fog}")
    return {"camera": actual, "ev": ev, "samples": status["accumulatedSamples"],
            "fog": fog}


def measure(image, regions):
    """Display-referred Rec.709 luma on the final sRGB bytes. Clipping counts any channel at 250 or above."""
    from PIL import ImageChops
    result = {}
    for name, bounds in {"frame": [0, 0, 1, 1], **regions}.items():
        box = [round(x * size) for x, size in zip(bounds, image.size * 2)]
        patch = image.crop(box)
        count = patch.width * patch.height
        require(count > 0, f"Empty measurement region: {name}")
        hist = patch.convert("L", (0.2126, 0.7152, 0.0722, 0)).histogram()
        mean = sum(index * n for index, n in enumerate(hist)) / count
        r, g, b = patch.split()
        clipped = sum(ImageChops.lighter(ImageChops.lighter(r, g), b).histogram()[250:])
        row = {"mean": round(mean, 3), "clipped": round(clipped / count, 6)}
        total = 0
        for value, n in enumerate(hist):
            total += n
            for p in (10, 50, 95, 99):
                if total * 100 >= count * p:
                    row.setdefault(f"p{p}", value)
        result[name] = row
    return result


def evaluate(stats, checks):
    results = []
    for check in checks:
        value = stats[check["region"]][check["metric"]]
        if "against" in check:
            value = round(abs(value - stats[check["against"]][check["metric"]]), 6)
        flag = value < check.get("min", -math.inf) or value > check.get("max", math.inf)
        results.append(dict(check, value=value, flag=flag))
    return results


def capture(study, cli, shaders, out):
    from PIL import Image
    spec = study["binding"]
    views = {v["id"]: v for v in spec["views"]}
    require(cli and cli.is_file() and shaders.is_dir(), "Build aircli and its shaders, or select --cli and --shaders")
    out.mkdir(parents=True, exist_ok=False)
    study["renderer"] = {"cli": str(cli), "shaders": str(shaders),
                         "sha256": hashlib.sha256(cli.read_bytes()).hexdigest()}
    write(out / "plan.json", study)
    for index, job in enumerate(study["jobs"], 1):
        name = job["key"]
        print(f"[{index}/{len(study['jobs'])}] {name}", file=sys.stderr, flush=True)
        raw, report, png = [out / f"{name}.{suffix}" for suffix in ("ppm", "json", "png")]
        log = out / f"{name}.log"
        cmd = [str(cli), *job["args"], "--shaders", str(shaders), "--output", str(raw), "--report", str(report)]
        with log.open("wb") as stream:
            run = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
        require(run.returncode == 0 and raw.exists() and report.exists(), f"aircli failed for {name}. See {log}")
        view = views[job["view"]]
        job["actual"] = verify(read(report), job, spec, view["camera"])
        with Image.open(raw) as image:
            require(image.mode == "RGB" and list(image.size) == spec["size"], f"Unexpected pixels for {name}")
            job["metrics"] = measure(image, view.get("regions", {}))
            job["checks"] = evaluate(job["metrics"], view.get("checks", []))
            image.save(png)
        raw.unlink()
        job["image"] = png.name
        job["sha256"] = hashlib.sha256(png.read_bytes()).hexdigest()
    study["flagged"] = [j["key"] for j in study["jobs"] if any(c["flag"] for c in j["checks"])]
    write(out / "study.json", study)


def configure(parser):
    parser.add_argument("binding", type=Path, help="Scene binding JSON")
    parser.add_argument("--plan", action="store_true", help="Validate and emit a render plan without using the GPU")
    parser.add_argument("--view", help="One view id")
    parser.add_argument("--state", help="One lighting state id")
    parser.add_argument("--frames", type=int, help="Override the frame count for the whole run")
    parser.add_argument("--compare-air", action="store_true", help="Add a matching clear-air control for each fog state")
    parser.add_argument("--out", type=Path, help="A new output directory")
    parser.add_argument("--cli", type=Path, help="Path to aircli")
    parser.add_argument("--shaders", type=Path, help="Compiled shader directory")


def run(args, default_cli):
    try:
        study = plan(args.binding.resolve(), view=args.view, state=args.state, frames=args.frames,
                     compare_air=args.compare_air)
        if args.plan:
            return True, study
        cli = args.cli.resolve() if args.cli else default_cli
        require(cli is not None, "Build aircli or pass --cli")
        shaders = args.shaders.resolve() if args.shaders else next(
            (p / "shaders" for p in cli.parents if (p / "shaders").is_dir()), ROOT / "build/shaders")
        out = (args.out or ROOT / "out/lighting" / time.strftime("%Y%m%d-%H%M%S")).resolve()
        require(not out.exists(), f"Choose a new output directory. Already exists: {out}")
        capture(study, cli, shaders, out)
        return True, f"{out} | {len(study['jobs'])} captures, {len(study['flagged'])} flagged for review"
    except (ValueError, TypeError, KeyError, OverflowError, ImportError, OSError, subprocess.SubprocessError) as error:
        return False, str(error)
