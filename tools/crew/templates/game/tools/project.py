#!/usr/bin/env python3
"""{{title}}'s one entry for everyone, people and agents of every role. Each command prints `ok` or `FAIL` a step,
says what is wrong, and exits 1 if anything is.

    python tools/project.py check                       # everything a change must pass; the parts of it:
    python tools/project.py design                      #   the design data against its schemas (builds nothing)
    python tools/project.py test [FILTER]               #   the C++ tests
    python tools/project.py play [NAME...]              #   the plays in tests/plays whose name holds NAME
    python tools/project.py try walker.speed=2 [NAME...] # what other numbers would do to the plays; writes nothing
    python tools/project.py content ARGS...             # the engine's content harness (content/README.md)

The engine: the crew's kit that engine.lock.json names. Without the crew, set AIR_ENGINE_SOURCE to a checkout of the
engine's repository (and AIR_DEPS_DIR to a folder its downloads may be shared in).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DESIGN = ROOT / "design" / "rules.json"
CREW = "{{crew}}".split(" ")
CONFIGS = ("Release", "RelWithDebInfo", "Debug")
sys.path.insert(0, str(ROOT / "tools"))


def report(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{name}: {'ok' if ok else 'FAIL'}{' - ' + detail if detail else ''}", flush=True)
    return ok


def run(name: str, command: list[str], environment: dict | None = None, show: int = 40) -> bool:
    """A step whose output matters only when it fails: its last lines then."""
    try:
        done = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", env={**os.environ, **(environment or {})})
    except OSError as error:
        return report(name, False, str(error))
    if done.returncode:
        print("\n".join(done.stdout.splitlines()[-show:]))
    return report(name, done.returncode == 0)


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


# --------------------------------------------------------------------------------------- building
def engine_source() -> str | None:
    return os.environ.get("AIR_ENGINE_SOURCE")


def binary(name: str) -> Path | None:
    suffix = ".exe" if os.name == "nt" else ""
    for folder in ("game", "tests"):
        for config in ("", *CONFIGS):
            path = BUILD / folder / config / (name + suffix)
            if path.is_file():
                return path
    return None


def engine_build(source: str):
    """The engine's build of its own tree: every free core, below normal priority, only what changed."""
    sys.path.insert(0, str(Path(source) / "tools"))
    import building
    return building


def build(*targets: str) -> bool:
    source = engine_source()
    if not source:  # the crew's build: it knows the kit, and shares the machine with other builds
        return all([run(f"build {target}", [*CREW, "build", "--target", target]) for target in targets])
    building = engine_build(source)
    if not (BUILD / "CMakeCache.txt").is_file():
        deps = os.environ.get("AIR_DEPS_DIR") or str(Path(source) / ".deps")
        arguments, environment = building.configure_arguments(BUILD)
        if not run("configure", ["cmake", "-S", str(ROOT), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
                                 f"-DAIR_ENGINE_SOURCE={Path(source).as_posix()}",
                                 f"-DAIR_DEPS_DIR={Path(deps).as_posix()}", *arguments], environment):
            return False
    name = f"build {' '.join(targets)}"
    ok, errors, work = building.build(BUILD, list(targets), "Release", ROOT,
                                      lambda text: print(f"{name}: {text}", flush=True))
    print("".join(f"{line}\n" for line in errors), end="")
    return report(name, ok, work)


# --------------------------------------------------------------------------------------- the parts of `check`
def design() -> bool:
    import check_design

    found = [f"{path.relative_to(ROOT).as_posix()}: {problem}"
             for path in sorted((ROOT / "design").rglob("*.json")) for problem in check_design.problems(path)]
    print("".join(f"{line}\n" for line in found), end="")
    return report("design", not found, f"{len(found)} problem(s)" if found else "")


def plays(names: list[str]) -> list[str]:
    """The plays that match, as paths from the root."""
    found = sorted((ROOT / "tests" / "plays").glob("*.json"))
    return [path.relative_to(ROOT).as_posix() for path in found
            if not names or any(name in path.stem for name in names)]


def run_plays(design_file: Path, files: list[str]) -> dict | None:
    """Every play's report, by its path."""
    with scratch_folder() as folder:
        out = folder / "report.json"
        done = subprocess.run([str(binary("game")), "--play", str(design_file), *files, "--report", str(out)], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        if not out.is_file():
            print(done.stdout)
            return None
        return json.loads(out.read_text(encoding="utf-8"))


def play(names: list[str]) -> bool:
    files = plays(names)
    if not files:
        return report("plays", False, f"no play in tests/plays holds {' or '.join(names) or 'anything'}")
    if not build("game"):
        return False
    reports = run_plays(DESIGN, files)
    if reports is None:
        return report("plays", False)
    for file, result in reports.items():
        report(f"play {Path(file).stem}", bool(result.get("ok")), "; ".join(result.get("failures", ["not readable"])))
    failed = [file for file, result in reports.items() if not result.get("ok")]
    return report("plays", not failed, f"{len(files)} played, {len(failed)} failed")


def test(test_filter: str | None) -> bool:
    if not build("game_tests"):
        return False
    return run("tests", [str(binary("game_tests")), *([test_filter] if test_filter else [])])


def tools() -> bool:
    return run("tools", [sys.executable, "-m", "unittest", "discover", "-s", "tools/tests"])


def check() -> bool:
    # All of them, so that one run shows everything there is to mend.
    # One build of both, so that the engine's libraries are looked at once.
    built = build("game", "game_tests") if engine_source() else True
    return report("check", all([design(), tools(), built and test(None), built and play([])]))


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
    if not files or not build("game"):
        return report("try", False, "" if files else "no such play")
    with scratch_folder() as folder:
        trial = folder / DESIGN.name
        trial.write_text(json.dumps(after), encoding="utf-8")
        old, new = run_plays(DESIGN, files), run_plays(trial, files)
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


# --------------------------------------------------------------------------------------- content
def content(arguments: list[str]) -> bool:
    folder = engine_source()
    if not folder:
        found = subprocess.run([*CREW, "kit", "path", "{{engine}}"], cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
        if found.returncode:
            return report("content", False, found.stdout.strip())
        folder = found.stdout.strip()
    return subprocess.run([sys.executable, str(Path(folder) / "tools" / "air.py"), "content", *arguments],
                          cwd=ROOT).returncode == 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["content"]:
        return 0 if content(argv[1:]) else 1
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("design")
    commands.add_parser("test").add_argument("filter", nargs="?")
    commands.add_parser("play").add_argument("names", nargs="*")
    commands.add_parser("try").add_argument("changes", nargs="+", help="path.to.number=value, then names of plays")
    args = parser.parse_args(argv)
    if args.command == "check":
        ok = check()
    elif args.command == "design":
        ok = design()
    elif args.command == "test":
        ok = test(args.filter)
    elif args.command == "play":
        ok = play(args.names)
    else:
        changes = [text for text in args.changes if "=" in text]
        ok = attempt(changes, [text for text in args.changes if "=" not in text]) if changes else \
            report("try", False, "name a change, as walker.speed=2")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
