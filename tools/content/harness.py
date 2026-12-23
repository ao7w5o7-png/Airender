"""Content in batches, made by rules (docs/content-harness.md).

    python tools/air.py content rules model                  what every model must satisfy
    python tools/air.py content plan SPEC [--json]           the items a spec asks for
    python tools/air.py content build SPEC [--only ID ...]   make what is missing or stale, check it, write the manifest
    python tools/air.py content check SPEC ...               the manifests prove their batches (no build)
    python tools/air.py content verify SPEC --sample 8       make a sample again and compare it with the manifest
    python tools/air.py content sheet SPEC [--capture]       review sheets of the items' pictures

A spec (`NAME.spec.json`) lists what to make: a kind, a rulebook, a builder command and items, written out
or generated from ranges and a seed. `build` runs the builder for each item whose inputs changed, checks
the outputs against the rulebook and writes `NAME.manifest.json` next to the spec: per item its inputs'
hash, its outputs' hashes, what was measured and what was found. The manifest is what a delivery commits
and a gate checks; outputs that are not game data stay in `content/.cache`, to be made again from the spec.

Run from the repository's root. Prints a line per item that failed and one summary line; exits 1 if any
item failed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import VERSION, images, rulebook, sheet
    from .rulebook import ContentError
    from .validators import VALIDATORS
else:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from content import VERSION, images, rulebook, sheet
    from content.rulebook import ContentError
    from content.validators import VALIDATORS

HERE = Path(__file__).resolve().parent
CACHE = Path("content/.cache")
MAX_ITEMS = 200000


# --------------------------------------------------------------------------------------- specs
def unit(seed: int, name: str) -> float:
    """A number in [0, 1) that depends only on its arguments, on every machine."""
    return int(hashlib.sha256(f"{seed}/{name}".encode("utf-8")).hexdigest()[:13], 16) / float(16 ** 13)


def draw(value, seed: int, name: str):
    """A generated item's parameter: `[low, high]` is a range, `{"choice": [...]}` a pick, the rest itself."""
    if isinstance(value, list) and len(value) == 2 and all(type(v) in (int, float) for v in value):
        drawn = value[0] + (value[1] - value[0]) * unit(seed, name)
        return int(round(drawn)) if all(type(v) is int for v in value) else round(drawn, 6)
    if isinstance(value, dict) and set(value) == {"choice"} and value["choice"]:
        return value["choice"][int(unit(seed, name) * len(value["choice"])) % len(value["choice"])]
    return value


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash(path: Path) -> str:
    """A script's hash, the same whichever line endings a checkout gave it."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class Batch:
    """A spec, read and expanded."""

    def __init__(self, path: Path, root: Path):
        self.root = root
        self.path = path if path.is_absolute() else root / path
        if not self.path.name.endswith(".spec.json"):
            raise ContentError(f"{path.as_posix()}: a spec is named NAME.spec.json")
        self.name = self.path.name[:-len(".spec.json")]
        self.relative = self.path.relative_to(root).as_posix() if self.path.is_relative_to(root) else self.path.as_posix()
        self.spec = rulebook.read_json(self.path)
        self.kind = self.spec.get("kind")
        if self.spec.get("schema") != 1 or self.kind not in VALIDATORS:
            raise ContentError(f"{self.relative}: needs \"schema\": 1 and a kind of {', '.join(VALIDATORS)}")
        self.book = rulebook.load(self.spec.get("rulebook") or self.kind, root)
        if self.book["kind"] != self.kind:
            raise ContentError(f"{self.relative}: its rulebook is for {self.book['kind']}, not {self.kind}")
        self.builder = self.spec.get("builder") or {}
        run = self.builder.get("run")
        if run is not None and not (isinstance(run, list) and run and all(isinstance(part, str) for part in run)):
            raise ContentError(f"{self.relative}: builder.run is a list of arguments")
        self.manifest_path = self.path.with_name(self.name + ".manifest.json")
        self.files = self.spec.get("files")  # outputs that are game data live in the repository, under this folder
        self.items = self.expand()
        self._inputs = None

    def expand(self) -> list[dict]:
        default_class = self.spec.get("class", "default")
        defaults = self.spec.get("params") or {}
        items = []
        for entry in self.spec.get("items") or []:
            items.append({"id": entry.get("id"), "kind": self.kind, "class": entry.get("class", default_class),
                          "seed": int(entry.get("seed", 0)), "params": {**defaults, **(entry.get("params") or {})}})
        for group in self.spec.get("generate") or []:
            count = int(group.get("count", 0))
            if not 0 < count <= MAX_ITEMS:
                raise ContentError(f"{self.relative}: generate.count is 1 to {MAX_ITEMS}")
            first = int(group.get("seed", 0))
            for index in range(count):
                seed = first + index
                params = {**defaults, **{key: draw(value, seed, key) for key, value in (group.get("params") or {}).items()}}
                try:
                    name = str(group.get("id", "")).format(index=index, seed=seed, **{k: v for k, v in params.items()
                                                                                       if isinstance(v, (str, int))})
                except (KeyError, IndexError, ValueError) as error:
                    raise ContentError(f"{self.relative}: generate.id {group.get('id')!r}: {error}") from error
                items.append({"id": name, "kind": self.kind, "class": group.get("class", default_class), "seed": seed,
                              "params": params})
        seen = set()
        for item in items:
            name = item["id"]
            if not isinstance(name, str) or not re.fullmatch(self.book.get("naming") or ".+", name):
                raise ContentError(f"{self.relative}: item id {name!r} breaks the naming rule {self.book.get('naming')}")
            if name in seen:
                raise ContentError(f"{self.relative}: item id {name!r} is used twice")
            seen.add(name)
            rulebook.limits(self.book, item["class"])  # the class exists
        if not items:
            raise ContentError(f"{self.relative}: no items (`items` or `generate`)")
        return items

    def inputs(self) -> dict:
        """What every item's hash shares: the rules, the builder and its sources, the harness."""
        if self._inputs is None:
            sources = {}
            for pattern in self.builder.get("sources") or []:
                base, text = (HERE, pattern[len("{content}/"):]) if pattern.startswith("{content}/") else (self.root, pattern)
                found = sorted(p for p in base.glob(text) if p.is_file())
                if not found:
                    raise ContentError(f"{self.relative}: builder source {pattern} matches no file")
                sources.update({f"{pattern}:{p.relative_to(base).as_posix()}": source_hash(p) for p in found})
            rules = {key: self.book.get(key) for key in ("rules", "classes", "naming")}
            self._inputs = {"version": VERSION, "rules": rulebook.digest(rules), "run": self.builder.get("run"),
                            "sources": sources, "files": self.files}
        return self._inputs

    def item_hash(self, item: dict) -> str:
        return rulebook.digest({"item": item, "inputs": self.inputs()})

    def work(self, item: dict, cache: Path) -> Path:
        return cache / self.name / item["id"]

    def out(self, item: dict, cache: Path) -> Path:
        return self.root / self.files / item["id"] if self.files else self.work(item, cache) / "out"

    def manifest(self) -> dict | None:
        return rulebook.read_json(self.manifest_path) if self.manifest_path.is_file() else None


# --------------------------------------------------------------------------------------- tools
def find_blender() -> str:
    found = os.environ.get("AIR_BLENDER") or shutil.which("blender")
    if not found:
        try:
            sys.path.insert(0, str(HERE.parent))
            import air  # the repository's own search (the installer's registry entry)

            found = air.find_blender()
        except Exception:  # noqa: BLE001 - any failure means: not found
            found = None
    if not found:
        raise ContentError("Blender not found: set AIR_BLENDER or put it on the PATH")
    return str(found)


def find_aircli(given: str | None) -> str:
    name = "aircli.exe" if os.name == "nt" else "aircli"
    candidates = [given, os.environ.get("AIR_CLI"), HERE.parents[1] / "bin" / "aircli" / name,  # in a kit
                  Path("build/apps/aircli/Release") / name, Path("build/apps/aircli") / name]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise ContentError("no aircli: pass --cli, set AIR_CLI, or run from a kit or a built tree")


def fill(parts: list[str], values: dict) -> list[str]:
    def one(match: re.Match) -> str:
        if match[1] not in values:
            raise ContentError(f"unknown placeholder {match[0]} (known: {', '.join('{' + k + '}' for k in values)})")
        value = values[match[1]]
        return str(value() if callable(value) else value)

    return [re.sub(r"\{([a-z]+)\}", one, part) for part in parts]


def outputs_of(folder: Path) -> dict:
    found = {}
    for path in sorted(folder.rglob("*")) if folder.is_dir() else []:
        if path.is_file():
            found[path.relative_to(folder).as_posix()] = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
    return found


# --------------------------------------------------------------------------------------- building
def build_item(batch: Batch, item: dict, cache: Path, force: bool = False) -> dict:
    """Makes one item if its inputs changed, checks its outputs, returns its record."""
    work, out = batch.work(item, cache), batch.out(item, cache)
    wanted = batch.item_hash(item)
    done_path = work / "done.json"
    done = rulebook.read_json(done_path) if done_path.is_file() else None
    if not force and done and done.get("hash") == wanted and outputs_of(out) == done["record"]["outputs"]:
        return {**done["record"], "reused": True}
    limits = rulebook.limits(batch.book, item["class"])
    work.mkdir(parents=True, exist_ok=True)
    findings, measured = [], {}
    run = batch.builder.get("run")
    if run:
        if out.is_dir():
            shutil.rmtree(out)  # the builder owns this folder: what it made before is not an input
        out.mkdir(parents=True, exist_ok=True)
        item_file = work / "item.json"
        item_file.write_text(json.dumps({**item, "limits": limits, "spec": batch.relative}, indent=2), encoding="utf-8")
        try:
            command = fill(run, {"py": sys.executable, "content": HERE.as_posix(), "root": batch.root.as_posix(),
                                 "item": item_file.as_posix(), "out": out.as_posix(), "blender": find_blender})
            process = subprocess.run(command, cwd=batch.root, capture_output=True, text=True, encoding="utf-8",
                                     errors="replace", stdin=subprocess.DEVNULL,
                                     timeout=float(batch.builder.get("timeoutSeconds", 3600)))
            log, code = process.stdout + process.stderr, process.returncode
        except subprocess.TimeoutExpired:
            log, code = "the builder ran out of time", 124
        except OSError as error:
            log, code = f"the builder did not start: {error}", 127
        (work / "build.log").write_text(log, encoding="utf-8")
        if code != 0:
            tail = " | ".join(line.strip() for line in log.strip().splitlines()[-3:])
            findings.append({"rule": "build", "level": "error", "text": f"the builder failed (exit {code}): {tail}"[:400]})
    if not findings:
        if out.is_dir():
            measured, findings = VALIDATORS[batch.kind](item, out, limits, batch.book)
        else:
            findings = [{"rule": "build", "level": "error", "text": f"no outputs in {out.as_posix()}"}]
    record = {"hash": wanted, "class": item["class"],
              "status": "failed" if any(f["level"] == "error" for f in findings) else "ok",
              "outputs": outputs_of(out), "measured": measured, "findings": findings}
    done_path.write_text(json.dumps({"hash": wanted, "record": record}), encoding="utf-8")
    return record


def summary(records: dict) -> dict:
    return {"items": len(records), "ok": sum(1 for r in records.values() if r["status"] == "ok"),
            "failed": sum(1 for r in records.values() if r["status"] != "ok"),
            "warnings": sum(1 for r in records.values() for f in r["findings"] if f["level"] == "warning")}


def write_manifest(batch: Batch, records: dict) -> None:
    ordered = {name: records[name] for name in sorted(records)}
    manifest = {"schema": 1, "kind": batch.kind, "spec": batch.relative, "summary": summary(ordered), "items": ordered}
    batch.manifest_path.write_bytes((json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def build(batch: Batch, cache: Path, only: list[str] | None, jobs: int, force: bool) -> tuple[dict, int]:
    """Builds the chosen items, keeps the manifest's other entries that still belong to the spec."""
    known = {item["id"] for item in batch.items}
    unknown = [name for name in only or [] if name not in known]
    if unknown:
        raise ContentError(f"{batch.relative}: no item {', '.join(unknown[:5])}")
    chosen = [item for item in batch.items if not only or item["id"] in only]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = list(pool.map(lambda item: build_item(batch, item, cache, force), chosen))
    previous = (batch.manifest() or {}).get("items", {})
    records = {name: record for name, record in previous.items() if name in known}
    reused = 0
    for item, record in zip(chosen, results):
        reused += bool(record.pop("reused", False))
        records[item["id"]] = record
    write_manifest(batch, records)
    return records, reused


def report(batch: Batch, records: dict, names: list[str], note: str = "") -> list[str]:
    lines = []
    for name in names:
        for finding in records[name]["findings"]:
            lines.append(f"{'FAIL' if finding['level'] == 'error' else 'warn'} {name} {finding['rule']} {finding['text']}")
    totals = summary({name: records[name] for name in names})
    lines.append(f"{batch.name}: {totals['items']} item(s){note}, {totals['ok']} ok, {totals['failed']} failed, "
                 f"{totals['warnings']} warning(s) [{batch.manifest_path.relative_to(batch.root).as_posix()}]")
    return lines


# --------------------------------------------------------------------------------------- checking
def check(batch: Batch) -> list[str]:
    """Whether the manifest proves the batch as the spec has it now. Builds nothing."""
    manifest = batch.manifest()
    if manifest is None:
        return [f"{batch.relative}: no manifest (`content build {batch.relative}`)"]
    entries = manifest.get("items", {})
    problems = []
    for item in batch.items:
        entry = entries.get(item["id"])
        if entry is None:
            problems.append(f"{item['id']}: not in the manifest (build it)")
        elif entry.get("hash") != batch.item_hash(item):
            problems.append(f"{item['id']}: its spec, rules or builder changed since the manifest was written (build it)")
        elif entry.get("status") != "ok":
            first = next((f for f in entry.get("findings", []) if f["level"] == "error"), {"rule": "?", "text": "failed"})
            problems.append(f"{item['id']}: {first['rule']} {first['text']}")
    known = {item["id"] for item in batch.items}
    problems += [f"{name}: in the manifest but not in the spec" for name in entries if name not in known]
    return [f"{batch.relative}: {problem}" for problem in problems]


def specs_among(files: list[str], root: Path) -> list[Path]:
    """The specs a change touches: those changed, those whose manifest changed, and, when anything else
    under a spec's folders changed (a rulebook, a builder), every spec of the repository's content."""
    chosen: set[Path] = set()
    everything = False
    for name in files:
        path = root / name
        if name.endswith(".spec.json"):
            chosen.add(path)
        elif name.endswith(".manifest.json"):
            chosen.add(path.with_name(path.name[:-len(".manifest.json")] + ".spec.json"))
        else:
            everything = True
    if everything:
        chosen |= {p for p in root.glob("content/**/*.spec.json") if CACHE.as_posix() not in p.as_posix()}
    return sorted(p for p in chosen if p.is_file() or p.with_name(p.name[:-len(".spec.json")] + ".manifest.json").is_file())


def verify(batch: Batch, sample: int, only: list[str] | None) -> list[str]:
    """Makes items again in a fresh place and compares them with the manifest: the proof behind it."""
    manifest = batch.manifest()
    if manifest is None:
        return [f"{batch.relative}: no manifest"]
    entries = manifest.get("items", {})
    names = [item["id"] for item in batch.items if item["id"] in entries]
    if only:
        names = [name for name in names if name in only]
    elif sample and sample < len(names):
        salt = rulebook.digest(entries)
        names = sorted(names, key=lambda name: hashlib.sha256(f"{salt}/{name}".encode()).hexdigest())[:sample]
    if batch.files and batch.builder.get("run"):
        return [f"{batch.relative}: its outputs live in the repository ({batch.files}): build it and look at "
                f"`git status` instead"]
    problems = []
    with scratch("content-verify-") as folder:
        for item in batch.items:
            if item["id"] not in names:
                continue
            record = build_item(batch, item, Path(folder), force=True)
            entry = entries[item["id"]]
            if record["status"] != entry.get("status"):
                problems.append(f"{item['id']}: the manifest says {entry.get('status')}, made again it is {record['status']}")
            elif batch.builder.get("deterministic", True) and record["outputs"] != entry.get("outputs"):
                problems.append(f"{item['id']}: made again its outputs differ from the manifest's")
            elif record["hash"] != entry.get("hash"):
                problems.append(f"{item['id']}: the manifest is older than the spec")
    return [f"{batch.relative}: {problem}" for problem in problems] or [f"{batch.relative}: {len(names)} item(s) made again, all as the manifest says"]


def new_folder(prefix: str, parent: Path | None = None) -> Path:
    """A new empty folder for temporary files. Not one of `tempfile.mkdtemp`: those are made for their owner
    alone, and a sandbox that runs tools under a restricted token cannot enter them, its own included."""
    parent = parent or Path(tempfile.gettempdir())
    for attempt in range(1000):
        path = parent / f"{prefix}{os.getpid():x}-{attempt}"
        try:
            path.mkdir(parents=True)  # the default mode: the parent's permissions
            return path
        except FileExistsError:
            continue
    raise OSError(f"no free name for a temporary folder {prefix}* in {parent}")


@contextlib.contextmanager
def scratch(prefix: str):
    folder = new_folder(prefix)
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# --------------------------------------------------------------------------------------- review sheets
def camera_for(measured: dict, fov: float = 35.0) -> str:
    low, high = measured.get("min") or [0, 0, 0], measured.get("max") or [1, 1, 1]
    centre = [(a + b) / 2 for a, b in zip(low, high)]
    radius = max(0.5 * math.dist(low, high), 1e-3)
    distance = radius / math.sin(math.radians(fov) / 2) * 1.15
    direction = (0.55, 0.42, 0.72)
    length = math.sqrt(sum(v * v for v in direction))
    eye = [c + d / length * distance for c, d in zip(centre, direction)]
    return ",".join(f"{v:.4f}" for v in (*eye, *centre, fov))


def sheets(batch: Batch, cache: Path, capture: bool, cli: str | None, shaders: str | None, columns: int) -> list[str]:
    manifest = batch.manifest()
    if manifest is None:
        raise ContentError(f"{batch.relative}: no manifest (build first)")
    entries = manifest.get("items", {})
    lines, cells = [], []
    rule = batch.book.get("capture")
    for item in batch.items:
        entry = entries.get(item["id"])
        if entry is None:
            continue
        work, out = batch.work(item, cache), batch.out(item, cache)
        picture = work / "capture.ppm"
        if capture:
            if not rule:
                raise ContentError(f"the {batch.kind} rulebook has no `capture` command")
            subject = next((out / name for name in sorted(entry["outputs"]) if name.endswith((".glb", ".gltf"))), None)
            if subject is not None and subject.is_file():
                def compiled() -> str:
                    return shaders or next((str(p / "shaders") for p in Path(find_aircli(cli)).parents
                                            if (p / "shaders").is_dir()), "build/shaders")

                command = fill(rule["run"], {"py": sys.executable, "root": batch.root.as_posix(),
                                             "aircli": lambda: find_aircli(cli), "shaders": compiled,
                                             "file": subject.as_posix(), "image": picture.as_posix(),
                                             "camera": camera_for(entry["measured"])})
                process = subprocess.run(command, cwd=batch.root, capture_output=True, text=True, encoding="utf-8",
                                         errors="replace", stdin=subprocess.DEVNULL)
                (work / "capture.log").write_text(process.stdout + process.stderr, encoding="utf-8")
                if process.returncode != 0:
                    lines.append(f"FAIL {item['id']} capture exit {process.returncode} (log: "
                                 f"{(work / 'capture.log').as_posix()})")
        if not picture.is_file():  # nothing drawn: an item that is a picture shows itself, its colour first
            own = [out / name for name in sorted(entry["outputs"]) if name.lower().endswith((".png", ".jpg", ".jpeg"))]
            picture = next((path for path in own if images.role_of(path.name) == "basecolor"), own[0] if own else picture)
        cells.append((item["id"], picture if picture.is_file() else None, entry["status"] == "ok"))
    per_page = columns * 5
    for page in range(0, len(cells), per_page):
        target = cache / batch.name / f"sheet_{page // per_page + 1:02d}.png"
        sheet.draw(cells[page:page + per_page], target, columns)
        lines.append(f"sheet {target.as_posix()} ({len(cells[page:page + per_page])} items)")
    return lines


# --------------------------------------------------------------------------------------- command line
def configure(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("rules", help="print a rulebook: a kind's name, or a project's file")
    p.add_argument("book")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("plan", help="the items a spec asks for")
    p.add_argument("spec", type=Path)
    p.add_argument("--json", action="store_true", help="{\"items\": [{\"id\": ...}]}, as `crew items add --from` reads")
    p = sub.add_parser("build", help="make what is missing or stale, check it, write the manifest")
    p.add_argument("specs", nargs="+", type=Path, metavar="spec")
    p.add_argument("--only", nargs="+", metavar="ID")
    p.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    p.add_argument("--force", action="store_true", help="make every chosen item again")
    p.add_argument("--cache", type=Path, default=CACHE)
    p = sub.add_parser("check", help="whether the manifests prove their batches; builds nothing")
    p.add_argument("specs", nargs="*", type=Path)
    p.add_argument("--files-from", type=Path, help="a file of changed paths, one a line: check what they touch")
    p = sub.add_parser("verify", help="make items again in a fresh place and compare with the manifest")
    p.add_argument("spec", type=Path)
    p.add_argument("--sample", type=int, default=8, help="how many items (0: all)")
    p.add_argument("--only", nargs="+", metavar="ID")
    p = sub.add_parser("sheet", help="review sheets of the items' pictures")
    p.add_argument("spec", type=Path)
    p.add_argument("--capture", action="store_true", help="draw each item first (run under the GPU lock)")
    p.add_argument("--cli", help="the renderer (default: AIR_CLI, the kit's, the tree's build)")
    p.add_argument("--shaders")
    p.add_argument("--columns", type=int, default=6)
    p.add_argument("--cache", type=Path, default=CACHE)


def run(args: argparse.Namespace) -> int:
    root = Path.cwd()
    try:
        if args.action == "rules":
            book = rulebook.load(args.book, root)
            print(json.dumps(book, indent=2) if args.json else rulebook.describe(book))
            return 0
        if args.action == "check":
            names = [line.strip() for line in args.files_from.read_text(encoding="utf-8").splitlines() if line.strip()] \
                if args.files_from else []
            paths = [root / p for p in args.specs] + specs_among(names, root)
            problems = []
            for path in dict.fromkeys(paths):
                try:
                    problems += check(Batch(path, root))
                except ContentError as error:
                    problems.append(str(error))
            for problem in problems[:60]:
                print(f"FAIL {problem}")
            if len(problems) > 60:
                print(f"... and {len(problems) - 60} more")
            print(f"content check: {len(dict.fromkeys(paths))} spec(s), {len(problems)} problem(s)")
            return 1 if problems else 0
        if args.action == "build":
            if args.only and len(args.specs) > 1:
                raise ContentError("`--only` names items of one spec: give one spec with it")
            failed = False
            for path in args.specs:
                batch = Batch(path, root)
                records, reused = build(batch, args.cache, args.only, args.jobs, args.force)
                names = args.only or [item["id"] for item in batch.items]
                print("\n".join(report(batch, records, names, f" ({len(names) - reused} made, {reused} up to date)")))
                failed = failed or any(records[name]["status"] != "ok" for name in names)
            return 1 if failed else 0
        batch = Batch(args.spec, root)
        if args.action == "plan":
            if args.json:
                print(json.dumps({"spec": batch.relative, "items": [{"id": item["id"]} for item in batch.items]}))
            else:
                classes = sorted({item["class"] for item in batch.items})
                print(f"{batch.name}: {len(batch.items)} {batch.kind} item(s) of class {', '.join(classes)}")
                print(" ".join(item["id"] for item in batch.items[:40]) + (" ..." if len(batch.items) > 40 else ""))
            return 0
        if args.action == "verify":
            lines = verify(batch, args.sample, args.only)
            print("\n".join(lines))
            return 0 if len(lines) == 1 and "all as the manifest says" in lines[0] else 1
        if args.action == "sheet":
            lines = sheets(batch, args.cache, args.capture, args.cli, args.shaders, args.columns)
            print("\n".join(lines))
            return 1 if any(line.startswith("FAIL") for line in lines) else 0
    except (ContentError, RuntimeError) as error:
        print(f"content: {error}", file=sys.stderr)
        return 2
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="content", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    configure(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
