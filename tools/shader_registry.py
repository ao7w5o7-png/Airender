"""Discover build and live shader variants from the same configured source roots."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re


def shader_id(entry):
    return entry["name"] + "/" + Path(entry["output"]).name


def target(source, text):
    explicit = re.findall(r"^\s*//\s*air-shader-target\s*:\s*([^\r\n]*)", text, re.MULTILINE)
    if explicit:
        profile = explicit[0].strip()
        if len(explicit) != 1 or not re.fullmatch(r"(lib|cs|vs|ps|ms|as)_6_(?:\d|1\d)", profile):
            raise ValueError(f"{source}: expected one valid air-shader-target, got {explicit}")
        return profile
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.DOTALL)
    for attribute, stage in (("shader", "lib"), ("outputtopology", "ms"), ("numthreads", "cs")):
        if re.search(r"\[\s*" + attribute + r"\s*\(", code):
            return stage + "_6_6"
    raise ValueError(f"{source}: cannot infer shader profile, specify e.g. // air-shader-target: ps_6_6")


def scan(directory, suffixes):
    def fail(error):
        if not isinstance(error, FileNotFoundError):
            raise error

    return sorted((Path(base) / name).as_posix()
                  for base, _, names in os.walk(directory, onerror=fail)
                  for name in names if name.lower().endswith(suffixes))


def headers(directories):
    return [path for directory in directories
            for path in scan(directory, (".h", ".hlsli", ".hpp", ".inc"))]


def variants(table, root, group, source, text, watch):
    profiles = table.get("profiles", {})
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", source.stem):
        raise ValueError(f"{source}: invalid filename for a packed shader")
    profile = target(source, text)
    stage, _, minor = profile.split("_")
    preview = int(minor) >= 10
    compiler = profiles.get("previewCompiler") if preview else table["compiler"]
    if not compiler:
        return  # The preview kernels have portable fallbacks in this configuration.
    args = ["-T", profile]
    if stage != "lib":
        args.extend(["-E", "Main"])
    elif profile == "lib_6_6":
        args.append("-enable-payload-qualifiers")
    args.extend(profiles.get("common", ["-HV", "2021", "-WX", "-Wno-ignored-attributes", "-Zpr"]))
    if preview:
        args.extend(profiles["preview"])
        watch = watch + headers([profiles["previewInclude"]])
    for directory in [*group["includeDirs"], source.parent.as_posix()]:
        args.extend(["-I", directory])
    stem = f"{source.stem}.{stage}"
    folder = root / group["name"]
    base = dict(name=group["name"], source=source.as_posix(), compiler=compiler,
                watch=list(dict.fromkeys([source.as_posix(), *watch])))
    flags = profiles.get("previewDxil" if preview else "dxil", [])
    yield dict(base, output=(folder / (stem + ".dxil")).as_posix(), format="dxil", args=args + flags)
    if (profiles.get("spirv") and stage in ("cs", "lib") and not preview
            and not re.search(r"^\s*//\s*air-shader-dxil-only\b", text, re.MULTILINE)):
        yield dict(base, output=(folder / (stem + ".spv")).as_posix(), format="spirv",
                   args=args + profiles["spirv"])


class Registration:
    """A tentative set of entries. Publish only after every selected shader succeeds."""

    def __init__(self, table, root, feature=None):
        self.table = table
        self.root = Path(root).resolve()
        self.feature = feature
        self.groups = {}
        for group in table["registry"]:
            name = group["name"]
            if name in self.groups or not re.fullmatch("[a-z][a-z0-9_]*", name):
                raise ValueError(f"duplicate or invalid shader group: {name}")
            if (self.root / name).resolve() != self.root / name:
                raise ValueError(f"shader output directory escapes the registry: {name}")
            self.groups[name] = group
        if feature and feature not in self.groups:
            raise ValueError(f"unknown shader group: {feature}")
        self.entries = []
        self.inputs = {}
        self.watch = set()
        self.removed = []
        self.added = set()
        self.changed = False

    def sources(self):
        for name, group in self.groups.items():
            if self.feature and self.feature != name:
                continue
            for path in scan(group["directory"], ".hlsl"):
                yield name, Path(path)

    def discover(self):
        self.entries.clear()
        self.inputs.clear()
        self.watch.clear()
        known = {Path(entry["source"]) for entry in self.table["shaders"]}
        files = list(self.sources())
        self.watch.update(str(path) for _, path in files if path not in known)
        outputs = {}
        watches = {}
        for name, source in files:
            group = self.groups[name]
            if name not in watches:
                watches[name] = headers(group.get("watchDirs", group["includeDirs"]))
            try:
                data = source.read_bytes()
                self.inputs[source] = hashlib.sha256(data).hexdigest()
                text = data.decode("utf-8-sig")
                for entry in variants(self.table, self.root, group, source, text, watches[name]):
                    key = shader_id(entry).casefold()
                    if key in outputs:
                        self.watch.add(str(outputs[key]))
                        raise ValueError(f"duplicate shader output {key}: {outputs[key]} and {source}")
                    outputs[key] = source
                    self.entries.append(entry)
            except (OSError, ValueError):
                self.watch.add(str(source))
                raise
        return self.entries

    def merge(self, latest, snapshot):
        """Under the publish lock, preserve concurrently updated unrelated groups."""
        if any(self.table.get(k) != latest.get(k) for k in ("compiler", "profiles", "registry")):
            raise RuntimeError("shader configuration changed during registration, retry")
        if {path for _, path in self.sources()} != self.inputs.keys() or any(
                snapshot.file(str(path)) != digest for path, digest in self.inputs.items()):
            raise RuntimeError("shader sources changed during registration, retry")
        current = latest["shaders"]
        keep = [e for e in current if self.feature and e["name"] != self.feature and e["name"] in self.groups]
        old = {shader_id(e): e for e in current}
        entries = sorted(keep + self.entries, key=shader_id)
        new = {shader_id(e) for e in entries}
        self.added = new - old.keys()
        self.removed = sorted(old.keys() - new)
        self.changed = sorted(current, key=shader_id) != entries
        return dict(latest, shaders=entries)

    def stale_outputs(self, latest, updated):
        # Never infer ownership by globbing the output tree. Only retire the
        # exact matching, previously registered binary beneath this manifest.
        active = {Path(e["output"]) for e in updated["shaders"]}
        for entry in latest["shaders"]:
            path = Path(entry["output"])
            if shader_id(entry) not in self.removed or path in active:
                continue
            group = entry["name"]
            if (not re.fullmatch("[a-z][a-z0-9_]*", group) or path.parent != self.root / group
                    or path.parent.resolve() != path.parent or path.is_symlink()
                    or not re.fullmatch(re.escape(Path(entry["source"]).stem) +
                                        r"\.(cs|lib|ms|as|vs|ps)\.(dxil|spv)", path.name)):
                raise ValueError(f"refusing to remove non-registry output: {path}")
            yield path
