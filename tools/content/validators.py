"""What the rulebooks' rules mean, in code: one function a kind, from an item's outputs to what was
measured and what was found.

A finding names its rule; its level is the rulebook's (a project that turns a rule `off` is not told about
it). A rule that could not be checked says so as a warning: nothing passes by not being looked at.
"""

from __future__ import annotations

import array
import json
import math
import re
import wave
from pathlib import Path

from . import gltf, images


class Report:
    def __init__(self, book: dict):
        self.book = book
        self.findings: list[dict] = []

    def check(self, rule: str, ok: bool, text: str) -> bool:
        level = self.book["rules"].get(rule, {}).get("level", "off")
        if not ok and level != "off":
            self.findings.append({"rule": rule, "level": level, "text": text})
        return bool(ok)

    def unchecked(self, rule: str, why: str) -> None:
        if self.book["rules"].get(rule, {}).get("level", "off") != "off":
            self.findings.append({"rule": rule, "level": "warning", "text": f"not checked: {why}"})


def named(book: dict, name: str) -> bool:
    return bool(re.fullmatch(book.get("naming") or ".*", name or ""))


def inside(value: float, bounds: list) -> bool:
    return bounds[0] <= value <= bounds[1]


def luminance(colour) -> float:
    return 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2]


def read_object(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# --------------------------------------------------------------------------------------- models
def model(item: dict, out: Path, limits: dict, book: dict) -> tuple[dict, list[dict]]:
    report = Report(book)
    name, kind = item["id"], item["class"]
    path = out / f"{name}.glb"
    others = sorted(p.name for p in out.glob("*.glb") if not re.fullmatch(re.escape(name) + r"(_lod\d+)?\.glb", p.name))
    report.check("M8", not others, "files not named after the item: " + ", ".join(others[:5]))
    try:
        m = gltf.measure(gltf.load(path))
    except gltf.GltfError as error:
        report.check("M1", False, f"{path.name}: {error}")
        return {}, report.findings
    report.check("M1", m["scenes"] == 1 and len(m["roots"]) == 1 and m["rootIdentity"],
                 f"{m['scenes']} scene(s), {len(m['roots'])} root node(s), the root's transform is "
                 f"{'the identity' if m['rootIdentity'] else 'not the identity'}")
    report.check("M2", 0 < m["triangles"] <= limits["maxTriangles"],
                 f"{m['triangles']} triangles; {kind} allows 1 to {limits['maxTriangles']}")
    largest = max(m["size"])
    report.check("M3", inside(largest, limits["sizeMetres"]),
                 f"largest dimension {largest:.3f} m; {kind} is {limits['sizeMetres'][0]} to {limits['sizeMetres'][1]} m")
    slack = limits["pivotTolerance"] * max(largest, 1e-6)
    centre = [(a + b) / 2 for a, b in zip(m["min"], m["max"])]
    if limits["pivot"] == "base":
        report.check("M4", abs(m["min"][1]) <= slack and abs(centre[0]) <= slack and abs(centre[2]) <= slack,
                     f"lowest point at height {m['min'][1]:.3f}, centre ({centre[0]:.3f}, {centre[2]:.3f}) over the "
                     f"ground; the pivot is the base (within {slack:.3f} m)")
    else:
        report.check("M4", all(abs(c) <= slack for c in centre),
                     f"centre at ({centre[0]:.3f}, {centre[1]:.3f}, {centre[2]:.3f}); the pivot is the centre")
    lacking = [f"{key} ({count})" for key, count in m["missing"].items() if count]
    report.check("M5", not lacking, "primitives without " + ", ".join(lacking))
    report.check("M6", len(m["materials"]) <= limits["maxMaterials"],
                 f"{len(m['materials'])} materials; {kind} allows {limits['maxMaterials']}")
    unnamed = [x["name"] or "(no name)" for x in m["materials"] if not named(book, x["name"])]
    report.check("M6", not unnamed, "material names that break the naming rule: " + ", ".join(unnamed[:5]))
    for image in m["images"]:
        if "width" not in image:
            report.check("M7", False, f"texture {image['name'] or '?'} is not embedded or not an image the rules know")
            continue
        report.check("M7", images.power_of_two(image["width"]) and images.power_of_two(image["height"])
                     and max(image["width"], image["height"]) <= limits["maxTextureSize"],
                     f"texture {image['name'] or '?'} is {image['width']} x {image['height']}; {kind} allows powers of "
                     f"two up to {limits['maxTextureSize']}")
    odd = sorted({n for n in m["names"] if not named(book, n)})
    report.check("M8", not odd, "node or mesh names that break the naming rule: " + ", ".join(odd[:5]))
    report.check("M9", m["degenerate"] == 0,
                 f"{m['degenerate']} of {m['sampledTriangles']} triangles looked at have zero area")
    levels, previous = [], m["triangles"]
    for level in range(1, int(limits.get("lods", 0)) + 1):
        lod = out / f"{name}_lod{level}.glb"
        try:
            count = gltf.measure(gltf.load(lod))["triangles"]
        except gltf.GltfError as error:
            report.check("M10", False, f"{lod.name}: {error}")
            break
        report.check("M10", count <= previous * limits["lodRatio"],
                     f"{lod.name} has {count} triangles; at most {limits['lodRatio']:g} of {previous} are allowed")
        levels.append(count)
        previous = count
    measured = {key: m[key] for key in ("triangles", "vertices", "primitives", "size", "min", "max")}
    measured.update(materials=len(m["materials"]), lods=levels,
                    textures=[f"{i.get('width', 0)}x{i.get('height', 0)}" for i in m["images"]])
    return measured, report.findings


# --------------------------------------------------------------------------------------- textures
def texture(item: dict, out: Path, limits: dict, book: dict) -> tuple[dict, list[dict]]:
    report = Report(book)
    name, kind = item["id"], item["class"]
    files = sorted(p for p in out.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".ktx2"))
    report.check("T3", bool(files), "no texture files")
    roles: dict[str, list[Path]] = {}
    sizes = {}
    for path in files:
        meta = images.info(path)
        if not report.check("T1", meta is not None and meta["width"] > 0, f"{path.name} is not an image that reads"):
            continue
        sizes[path.name] = (meta["width"], meta["height"])
        report.check("T1", images.power_of_two(meta["width"]) and images.power_of_two(meta["height"])
                     and max(meta["width"], meta["height"]) <= limits["maxSize"],
                     f"{path.name} is {meta['width']} x {meta['height']}; {kind} allows powers of two up to "
                     f"{limits['maxSize']}")
        role = images.role_of(path.name)
        if report.check("T2", role is not None and path.stem == f"{name}_{role}" and named(book, path.stem),
                        f"{path.name} is not `{name}_<role>` with a role of {', '.join(images.ROLES)}"):
            roles.setdefault(role, []).append(path)
    missing = [role for role in limits["requires"] if role not in roles]
    report.check("T3", not missing, "the set lacks " + ", ".join(missing))
    report.check("T3", all(len(paths) == 1 for paths in roles.values()), "a role has more than one file")
    report.check("T3", len(set(sizes.values())) <= 1,
                 "the set's files differ in size: " + ", ".join(f"{k} {v[0]}x{v[1]}" for k, v in sizes.items()))
    measured = {"files": {k: f"{v[0]}x{v[1]}" for k, v in sizes.items()}, "pixels": {}}
    pixel_rules = (("basecolor", "T4"), ("normal", "T5"), ("orm", "T6"))
    for role, rule in pixel_rules:
        for path in roles.get(role, []):
            seen = images.stats(path)
            if seen is None:
                report.unchecked(rule, f"{path.name}: its pixels need Pillow (and a PNG or JPEG file)")
                continue
            mean, deviation = seen["mean"], seen["deviation"]
            measured["pixels"][path.name] = seen
            if role == "basecolor":
                level = luminance(mean)
                report.check(rule, inside(level, limits["baseColourRange"]),
                             f"{path.name}: mean {level:.0f} of 255; {kind} allows {limits['baseColourRange'][0]} to "
                             f"{limits['baseColourRange'][1]} (darker than coal or brighter than snow lights wrongly)")
                report.check(rule, max(deviation[:3]) >= limits["minDeviation"],
                             f"{path.name} is flat (deviation {max(deviation[:3]):.1f}): a placeholder, not a surface")
            elif role == "normal":
                report.check(rule, abs(mean[0] - 128) <= limits["normalTolerance"]
                             and abs(mean[1] - 128) <= limits["normalTolerance"] and mean[2] >= limits["normalMinBlue"],
                             f"{path.name}: mean ({mean[0]:.0f}, {mean[1]:.0f}, {mean[2]:.0f}); a tangent space "
                             f"normal map is near (128, 128, 255)")
            else:
                report.check(rule, inside(mean[1], limits["roughnessRange"]),
                             f"{path.name}: mean roughness {mean[1]:.0f} of 255; {kind} allows "
                             f"{limits['roughnessRange'][0]} to {limits['roughnessRange'][1]}")
    return measured, report.findings


# --------------------------------------------------------------------------------------- materials
def material(item: dict, out: Path, limits: dict, book: dict) -> tuple[dict, list[dict]]:
    report = Report(book)
    name, kind = item["id"], item["class"]
    path = out / f"{name}.material.json"
    data = read_object(path)
    if not report.check("P1", data is not None, f"{path.name} is missing or is not a JSON object"):
        return {}, report.findings
    report.check("P1", data.get("name") == name and named(book, name), f"its name is {data.get('name')!r}, not {name!r}")
    textures = data.get("textures") or {}
    try:
        metallic = float(data.get("metallic", 0.0))
        roughness = float(data.get("roughness", 0.5))
        base = [float(v) for v in data.get("baseColor", (0.5, 0.5, 0.5))][:3]
        emissive = [float(v) for v in data.get("emissive", (0.0, 0.0, 0.0))][:3]
        if len(base) != 3 or len(emissive) != 3:
            raise ValueError
    except (TypeError, ValueError):
        report.check("P1", False, "metallic and roughness are numbers, baseColor and emissive three numbers each")
        return {}, report.findings
    if "orm" not in textures:
        report.check("P2", min(abs(metallic), abs(1.0 - metallic)) <= limits["metallicTolerance"],
                     f"metallic {metallic:g}: a surface is a metal (1) or it is not (0)")
        report.check("P4", inside(roughness, limits["roughness"]),
                     f"roughness {roughness:g}; {kind} allows {limits['roughness'][0]} to {limits['roughness'][1]}")
    if "basecolor" not in textures:
        level = luminance(base)
        if metallic >= 0.5:
            report.check("P3", level >= limits["metalBaseColourMin"],
                         f"a metal with base colour luminance {level:.3f}; metals reflect at least "
                         f"{limits['metalBaseColourMin']}")
        else:
            report.check("P3", inside(level, limits["baseColourLinear"]),
                         f"base colour luminance {level:.3f}; {kind} allows {limits['baseColourLinear'][0]} to "
                         f"{limits['baseColourLinear'][1]} (linear)")
    for role, file in sorted(textures.items()):
        report.check("P5", isinstance(file, str) and (out / file).is_file() and images.role_of(file) == role,
                     f"texture {role}: {file!r} is missing or its name does not end in _{role}")
    report.check("P6", limits["allowEmissive"] or not any(v > 0 for v in emissive),
                 f"it emits light ({emissive}); {kind} does not")
    return {"metallic": metallic, "roughness": roughness, "baseColor": base, "emissive": emissive,
            "textures": sorted(textures)}, report.findings


# --------------------------------------------------------------------------------------- animation
def animation(item: dict, out: Path, limits: dict, book: dict) -> tuple[dict, list[dict]]:
    report = Report(book)
    name, kind = item["id"], item["class"]
    path = out / f"{name}.glb"
    try:
        m = gltf.measure(gltf.load(path))
    except gltf.GltfError as error:
        report.check("A1", False, f"{path.name}: {error}")
        return {}, report.findings
    clips = m["animations"]
    if not report.check("A1", len(clips) == 1 and clips[0]["name"] == name,
                        f"{len(clips)} animation(s) named {[c['name'] for c in clips]}; one named {name!r} is expected"):
        return {"animations": len(clips)}, report.findings
    clip = clips[0]
    report.check("A2", inside(clip["duration"], limits["duration"]),
                 f"{clip['duration']:.3f} s long; {kind} allows {limits['duration'][0]} to {limits['duration'][1]} s")
    report.check("A3", clip["uniformKeys"] and abs(clip["fps"] - limits["fps"]) <= limits["fpsTolerance"],
                 f"keys at {clip['fps']:.2f} a second{'' if clip['uniformKeys'] else ', unevenly spaced'}; "
                 f"{kind} is keyed at {limits['fps']}")
    if limits["loop"]:
        report.check("A4", clip["loopError"] <= limits["loopTolerance"],
                     f"the last pose differs from the first by {clip['loopError']:.4f}; a loop closes within "
                     f"{limits['loopTolerance']}")
    report.check("A5", m["bones"] <= limits["maxBones"], f"{m['bones']} bones; {kind} allows {limits['maxBones']}")
    if not limits["rootMotion"]:
        report.check("A6", clip["rootTravel"] <= limits["rootTolerance"],
                     f"the root travels {clip['rootTravel']:.3f} m; {kind} keeps it in place")
    return {"duration": clip["duration"], "fps": clip["fps"], "channels": clip["channels"], "bones": m["bones"],
            "loopError": clip["loopError"], "rootTravel": clip["rootTravel"]}, report.findings


# --------------------------------------------------------------------------------------- environment
def placement(report: Report, item: dict, data: dict, limits: dict, kind: str) -> dict:
    instances = data.get("instances")
    size = data.get("size")
    if not report.check("E1", isinstance(instances, list) and isinstance(size, (int, float)) and size > 0,
                        "a placement has `size` in metres and a list of `instances`"):
        return {}
    report.check("E2", len(instances) <= limits["maxInstances"],
                 f"{len(instances)} instances; {kind} allows {limits['maxInstances']} a cell")
    models = item.get("params", {}).get("models")
    outside = unknown = scaled = malformed = 0
    points, used = [], set()
    for instance in instances:
        try:
            x, _, z = (float(v) for v in instance["position"])
            scale = float(instance.get("scale", 1.0))
            name = instance["model"]
        except (KeyError, TypeError, ValueError):
            malformed += 1
            continue
        outside += not (0.0 <= x <= size and 0.0 <= z <= size)
        unknown += models is not None and name not in models
        scaled += not inside(scale, limits["scale"])
        points.append((x, z))
        used.add(name)
    report.check("E3", not malformed, f"{malformed} instance(s) without a model or a position of three numbers")
    report.check("E3", not outside, f"{outside} instance(s) outside the cell of {size:g} m")
    report.check("E3", not unknown, f"{unknown} instance(s) of models the item does not list")
    report.check("E3", not scaled, f"{scaled} instance(s) with a scale outside {limits['scale'][0]} to {limits['scale'][1]}")
    close = 0
    spacing = float(limits["minSpacing"])
    if spacing > 0:
        grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
        for x, z in points:
            cell = (int(x // spacing), int(z // spacing))
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    close += sum(1 for px, pz in grid.get((cell[0] + dx, cell[1] + dz), ())
                                 if (px - x) ** 2 + (pz - z) ** 2 < spacing * spacing)
            grid.setdefault(cell, []).append((x, z))
        report.check("E4", close == 0, f"{close} pair(s) of instances closer than {spacing:g} m")
    report.check("E6", bool(points) and len(used) >= limits["minVariety"],
                 f"{len(points)} instance(s) of {len(used)} model(s); {kind} wants at least {limits['minVariety']}")
    return {"instances": len(points), "models": len(used), "tooClose": close}


def atmosphere(report: Report, data: dict, limits: dict) -> dict:
    period = data.get("period")
    if not report.check("E5", period in limits["sunElevation"],
                        f"period {period!r}; one of {', '.join(limits['sunElevation'])}"):
        return {}
    try:
        elevation = float(data["sun"][0])
        exposure = float(data["ev100"])
        fog = float((data.get("fog") or {}).get("density", 0.0))
        clouds = float((data.get("clouds") or {}).get("coverage", 0.0))
        wind = float(data.get("wind", 0.0))
    except (KeyError, TypeError, ValueError, IndexError):
        report.check("E5", False, "an atmosphere has `sun` [elevation, azimuth] and `ev100` as numbers")
        return {}
    for label, value, bounds in (("sun elevation", elevation, limits["sunElevation"][period]),
                                 ("EV100", exposure, limits["ev100"][period]),
                                 ("fog density", fog, limits["fogDensity"]),
                                 ("cloud coverage", clouds, limits["cloudCoverage"]),
                                 ("wind", wind, limits["wind"])):
        report.check("E5", inside(value, bounds), f"{label} {value:g}; {period} allows {bounds[0]} to {bounds[1]}")
    return {"period": period, "sunElevation": elevation, "ev100": exposure, "fogDensity": fog,
            "cloudCoverage": clouds, "wind": wind}


def environment(item: dict, out: Path, limits: dict, book: dict) -> tuple[dict, list[dict]]:
    report = Report(book)
    name, kind = item["id"], item["class"]
    measured = {}
    found = False
    for suffix, check in (("placement", lambda d: placement(report, item, d, limits, kind)),
                          ("atmosphere", lambda d: atmosphere(report, d, limits))):
        path = out / f"{name}.{suffix}.json"
        if not path.exists():
            continue
        found = True
        data = read_object(path)
        if report.check("E1", data is not None, f"{path.name} is not a JSON object"):
            measured[suffix] = check(data)
    report.check("E1", found, f"neither {name}.placement.json nor {name}.atmosphere.json")
    return measured, report.findings


# --------------------------------------------------------------------------------------- audio
def audio(item: dict, out: Path, limits: dict, book: dict) -> tuple[dict, list[dict]]:
    report = Report(book)
    name, kind = item["id"], item["class"]
    path = out / f"{name}.wav"
    try:
        with wave.open(str(path), "rb") as sound:
            rate, channels, width, frames = (sound.getframerate(), sound.getnchannels(), sound.getsampwidth(),
                                             sound.getnframes())
            data = sound.readframes(frames)
    except (OSError, EOFError, wave.Error) as error:
        report.check("U1", False, f"{path.name}: {error or 'not a PCM WAV file'}")
        return {}, report.findings
    report.check("U2", rate in limits["sampleRates"] and channels in limits["channels"] and width * 8 in limits["bits"],
                 f"{rate} Hz, {channels} channel(s), {width * 8} bits; {kind} allows {limits['sampleRates']} Hz, "
                 f"{limits['channels']} channel(s), {limits['bits']} bits")
    duration = frames / rate if rate else 0.0
    report.check("U3", inside(duration, limits["duration"]),
                 f"{duration:.3f} s long; {kind} allows {limits['duration'][0]} to {limits['duration'][1]} s")
    if width == 2:
        samples = array.array("h", data[:len(data) // 2 * 2])
    elif width == 3:  # the upper 16 of 24 bits
        upper = bytearray(len(data) // 3 * 2)
        upper[0::2], upper[1::2] = data[1::3], data[2::3]
        samples = array.array("h", bytes(upper))
    else:
        report.unchecked("U4", f"levels of {width * 8}-bit samples")
        return {"rate": rate, "channels": channels, "bits": width * 8, "duration": round(duration, 4)}, report.findings
    if samples.itemsize != 2:
        report.unchecked("U4", "this platform's 16-bit samples")
        return {"rate": rate, "channels": channels, "bits": width * 8, "duration": round(duration, 4)}, report.findings
    peak = max(max(samples, default=0), -min(samples, default=0)) / 32768.0
    level = 20.0 * math.log10(peak) if peak > 0 else -math.inf
    report.check("U4", limits["minPeakDb"] <= level <= limits["peakDb"],
                 f"peak {level:.1f} dBFS; {kind} allows {limits['minPeakDb']} to {limits['peakDb']}")
    seam = max((abs(v) for v in list(samples[:channels]) + list(samples[-channels:])), default=0) / 32768.0
    if limits["loop"]:
        report.check("U5", seam <= limits["loopSeam"],
                     f"the loop starts or ends at {seam:.3f} of full scale: it clicks (allowed: {limits['loopSeam']})")
    return {"rate": rate, "channels": channels, "bits": width * 8, "duration": round(duration, 4),
            "peakDb": round(level, 2) if peak > 0 else None, "seam": round(seam, 4)}, report.findings


VALIDATORS = {"model": model, "texture": texture, "material": material, "animation": animation,
              "environment": environment, "audio": audio}
