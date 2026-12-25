#!/usr/bin/env python3
"""{{title}}'s one entry for everyone, people and agents of every role. Each command prints `ok` or `FAIL` a step,
says what is wrong, and exits 1 if anything is. Nothing is compiled: the engine's programs run the scripts.

    python tools/project.py run                         # opens the game: change a script and it goes on with it
    python tools/project.py check                       # everything a change must pass; the parts of it:
    python tools/project.py design                      #   the design data against its schemas
    python tools/project.py scripts                     #   the scripts' types
    python tools/project.py test [FILTER]               #   the tests beside them (scripts/**.test.luau)
    python tools/project.py play [NAME...]              #   the plays in tests/plays whose name holds NAME
    python tools/project.py try walker.speed=2 [NAME...] # what other numbers would do to the plays; writes nothing
    python tools/project.py picture NAME [SECONDS]      # build/NAME.png: what the play shows at that time
    python tools/project.py types                       # what a code editor needs to complete and check the scripts
    python tools/project.py content ARGS...             # the engine's content harness (content/README.md)

The engine: the crew's kit that engine.lock.json names. Without the crew, set AIR_ENGINE_SOURCE to a checkout of the
engine's repository whose programs are built (`python tools/air.py build --preset release aircli aireditor` there).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import uuid
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DESIGN = ROOT / "design" / "rules.json"
SCRIPTS = ["scripts", "--assets", "content"]  # what the engine's programs are given, from the root
CREW = "{{crew}}".split(" ")
# Where a checkout of the engine has a program: one tree for every configuration, or one for each.
BUILDS = ("build/apps/{}/Release", "build-release/apps/{}", "build/apps/{}/RelWithDebInfo", "build/apps/{}/Debug",
          "build/apps/{}")
sys.path.insert(0, str(ROOT / "tools"))


def report(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{name}: {'ok' if ok else 'FAIL'}{' - ' + detail if detail else ''}", flush=True)
    return ok


@contextlib.contextmanager
def scratch_folder():
    """A folder in build/ that is gone afterwards. (Python's own temporary folders cannot be entered in every
    sandbox agents run in.)"""
    path = BUILD / f"scratch-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------------------- the engine
@functools.lru_cache
def engine() -> Path:
    """The engine's folder: its kit, or its checkout."""
    source = os.environ.get("AIR_ENGINE_SOURCE")
    if source:
        return Path(source)
    found = subprocess.run([*CREW, "kit", "path", "{{engine}}"], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    if found.returncode:
        raise SystemExit(f"no engine: {found.stdout.strip()}\n(or set AIR_ENGINE_SOURCE to a checkout of it)")
    return Path(found.stdout.strip())


def program(name: str) -> list[str]:
    """The command that starts one of the engine's programs."""
    for folder in ("bin/{}", *BUILDS):  # a kit's first
        file = engine() / folder.format(name) / (name + (".exe" if os.name == "nt" else ""))
        if file.is_file():
            return [str(file)]
    raise SystemExit(f"{engine()} has no {name}: `python tools/air.py build --preset release {name}` there")


def script(command: str, *arguments: str) -> subprocess.CompletedProcess:
    """`aircli script ...`, from the root."""
    return subprocess.run([*program("aircli"), "script", command, *arguments], cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")


def step(name: str, done: subprocess.CompletedProcess, always: str = "") -> bool:
    """What a program said matters where it failed, and lines with `always` in them do in any case; its last line sums
    it up."""
    lines = done.stdout.splitlines() or ["it said nothing"]
    print("".join(f"{line}\n" for line in lines[:-1] if done.returncode or (always and always in line)), end="")
    return report(name, done.returncode == 0, re.sub(r"^(ok|FAIL)\b *|^OK$", "", lines[-1]))


# --------------------------------------------------------------------------------------- the parts of `check`
def design() -> bool:
    import check_design

    found = [f"{path.relative_to(ROOT).as_posix()}: {problem}"
             for path in sorted((ROOT / "design").rglob("*.json")) for problem in check_design.problems(path)]
    print("".join(f"{line}\n" for line in found), end="")
    return report("design", not found, f"{len(found)} problem(s)" if found else "")


def scripts() -> bool:
    return step("scripts", script("check", "scripts"), always="warning:")


def test(test_filter: str | None) -> bool:
    return step("tests", script("test", *SCRIPTS, *([test_filter] if test_filter else [])))


def plays(names: list[str]) -> list[str]:
    """The plays that match, as paths from the root."""
    found = sorted((ROOT / "tests" / "plays").glob("*.json"))
    return [path.relative_to(ROOT).as_posix() for path in found
            if not names or any(name in path.stem for name in names)]


def run_plays(files: list[str], design_folder: Path | None = None) -> dict | None:
    """Every play's report, by its path; with the design data of another folder, where one is given."""
    with scratch_folder() as folder:
        out = folder / "report.json"
        other = ["--alias", f"design={design_folder}"] if design_folder else []
        done = script("play", *SCRIPTS, *files, *other, "--report", str(out))
        if not out.is_file():
            print(done.stdout)
            return None
        return json.loads(out.read_text(encoding="utf-8"))


def play(names: list[str]) -> bool:
    files = plays(names)
    if not files:
        return report("plays", False, f"no play in tests/plays holds {' or '.join(names) or 'anything'}")
    reports = run_plays(files)
    if reports is None:
        return report("plays", False)
    for file, result in reports.items():
        report(f"play {Path(file).stem}", bool(result.get("ok")), "; ".join(result.get("failures", ["not readable"])))
    failed = [file for file, result in reports.items() if not result.get("ok")]
    return report("plays", not failed, f"{len(files)} played, {len(failed)} failed")


def tools() -> bool:
    done = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tools/tests"], cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return step("tools", done)


def check() -> bool:
    # All of them, so that one run shows everything there is to mend.
    return report("check", all([design(), tools(), scripts(), test(None), play([])]))


# --------------------------------------------------------------------------------------- trying numbers
def changed(data: dict, changes: list[str]) -> dict:
    """The design data with `path.to.number=value` applied. A path that does not exist is a mistake, not a new name."""
    data = json.loads(json.dumps(data))
    for change in changes:
        path, _, text = change.partition("=")
        *groups, name = path.split(".")
        target = data
        for group in groups:
            target = target.get(group) if isinstance(target, dict) else None
        if not isinstance(target, dict) or name not in target:
            raise SystemExit(f"{DESIGN.name} has no {path}")
        try:
            target[name] = json.loads(text)
        except ValueError:
            target[name] = text
    return data


def attempt(changes: list[str], names: list[str]) -> bool:
    """Runs the plays with the design as it is and as changed, and prints what came out differently."""
    import check_design

    before = json.loads(DESIGN.read_text(encoding="utf-8"))
    after = changed(before, changes)
    schema = DESIGN.with_name(f"{DESIGN.stem}.schema.json")
    if schema.is_file():
        for problem in check_design.against(after, json.loads(schema.read_text(encoding="utf-8"))):
            print(f"outside the schema: {problem}")
    files = plays(names)
    if not files:
        return report("try", False, "no such play")
    with scratch_folder() as folder:
        trial = folder / "design"
        shutil.copytree(DESIGN.parent, trial)
        (trial / DESIGN.name).write_text(json.dumps(after), encoding="utf-8")
        old, new = run_plays(files), run_plays(files, trial)
    if old is None or new is None:
        return report("try", False)
    for file in files:
        was, now = old[file], new[file]
        print(f"{Path(file).stem}: {'ok' if was.get('ok') else 'FAIL'} -> {'ok' if now.get('ok') else 'FAIL'}")
        for line in now.get("failures", []):
            print(f"    {line}")
        for name, value in now.get("final", {}).items():
            if value != was.get("final", {}).get(name):
                print(f"    {name} at the end: {was.get('final', {}).get(name):g} -> {value:g}")
        for flag in ("won", "lost"):  # when it was decided
            moments = [next((second for second, state in enumerate(played.get("timeline", []), 1)
                             if state.get(flag)), None) for played in (was, now)]
            if moments[0] != moments[1]:
                print(f"    {flag} within: " + " -> ".join(f"{m} s" if m else "never" for m in moments))
    print(f"{DESIGN.relative_to(ROOT).as_posix()} is as it was: write the numbers there to keep them")
    return True


# --------------------------------------------------------------------------------------- the engine's other programs
def shaders() -> list[str]:
    """Where a kit has the compiled shaders, or a checkout's build tree."""
    found = [engine() / folder for folder in ("shaders", "build/shaders", "build-release/shaders")]
    return next((["--shaders", str(folder)] for folder in found if folder.is_dir()), [])


def run() -> bool:
    command = [*program("aireditor"), "--scripts", *SCRIPTS, *shaders()]
    return report("run", subprocess.run(command, cwd=ROOT).returncode == 0)


def write_png(path: Path, ppm: bytes) -> None:
    """The engine writes PPM (P6, 8 bits), which few programs open."""
    width, height = (int(number) for number in ppm.split(maxsplit=3)[1:3])
    pixels = ppm[-width * height * 3:]
    rows = b"".join(b"\0" + pixels[y * width * 3:(y + 1) * width * 3] for y in range(height))
    chunks = ((b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)), (b"IDAT", zlib.compress(rows)),
              (b"IEND", b""))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        for kind, data in chunks))


def picture(name: str, seconds: float) -> bool:
    """The last of a few frames, so that what moves is blurred and lit as it is in the game."""
    matching, frames = plays([name]), 7
    file = next((play for play in matching if Path(play).stem == name), next(iter(matching), None))
    if file is None:
        return report("picture", False, f"no play is called {name}")
    with scratch_folder() as folder:
        done = subprocess.run([*program("aircli"), "render", "--scripts", *SCRIPTS, *shaders(), "--backend", "d3d12",
                               "--play", file, "--play-from", str(max(0.0, seconds - frames / 60)),
                               "--frames", str(frames), "--width", "1280", "--height", "720",
                               "--set", "raytracing.spp=64", "--output", str(folder / "frame.ppm")],
                              cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace")
        if done.returncode or not (folder / "frame.ppm").is_file():
            print("\n".join(done.stdout.splitlines()[-20:]))
            return report("picture", False, f"aircli render ended with {done.returncode}")
        write_png(BUILD / f"{Path(file).stem}.png", (folder / "frame.ppm").read_bytes())
    return report("picture", True, f"build/{Path(file).stem}.png")


def types() -> bool:
    return step("types", script("types", "--out", str(BUILD / "script-types")))


def content(arguments: list[str]) -> bool:
    return subprocess.run([sys.executable, str(engine() / "tools" / "air.py"), "content", *arguments],
                          cwd=ROOT).returncode == 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["content"]:
        return 0 if content(argv[1:]) else 1
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "check", "design", "scripts", "types"):
        commands.add_parser(name)
    commands.add_parser("test").add_argument("filter", nargs="?")
    commands.add_parser("play").add_argument("names", nargs="*")
    pictures = commands.add_parser("picture")
    pictures.add_argument("name")
    pictures.add_argument("seconds", nargs="?", type=float, default=1.0)
    commands.add_parser("try").add_argument("changes", nargs="+", help="path.to.number=value, then names of plays")
    args = parser.parse_args(argv)
    if args.command == "test":
        ok = test(args.filter)
    elif args.command == "play":
        ok = play(args.names)
    elif args.command == "picture":
        ok = picture(args.name, args.seconds)
    elif args.command == "try":
        changes = [text for text in args.changes if "=" in text]
        ok = attempt(changes, [text for text in args.changes if "=" not in text]) if changes else \
            report("try", False, "name a change, as walker.speed=2")
    else:
        ok = {"run": run, "check": check, "design": design, "scripts": scripts, "types": types}[args.command]()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
