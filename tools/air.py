#!/usr/bin/env python3
"""Airender developer harness: one entry point for building, testing, checking and scaffolding.

Designed so that a human or an AI agent can iterate with a single command and get a short,
unambiguous answer (every step prints `ok` / `FAIL`, the exit code is non-zero on failure, and
`--json` prints a machine readable summary).

    python3 tools/air.py check              # format + layering + layout + build + the tests the change calls for
    python3 tools/air.py check --full       # with all tests, + clang-tidy + ThreadSanitizer run
    python3 tools/air.py test [filter]      # build and run the C++ tests, side by side (substring filter)
    python3 tools/air.py test --changed     # only the tests the change calls for
    python3 tools/air.py test --suite physics|script|engine|tools|... [filter]  # one suite; tools: the Python tests
    python3 tools/air.py shaders [filter]   # compile every HLSL shader with the build's dxc commands
    python3 tools/air.py run -- render --features raytracing --frames 2 --report out/report.json
    python3 tools/air.py lighting tools/lighting/examples/materials.json --plan
    python3 tools/air.py golden-update      # rewrite tests/golden/* after an intended change
    python3 tools/air.py new-feature bloom  # scaffold src/features/bloom from the example feature
    python3 tools/air.py format [--check] | tidy | layers | layout
    python3 tools/air.py fetch-scenes [picapica sponza zorah lilies leaves ...]  # assets of file scenes
    python3 tools/air.py blender-export x.blend x.glb | blender-install   # Blender's side (§8.25)
    python3 tools/air.py dxdmp [out/crashes/x.dxdmp]          # read a GPU crash dump (PIX's DxDmp)
    python3 tools/air.py crew status | next | deliver ...     # agents working as a team (docs/crew/README.md)
    python3 tools/air.py content rules | plan | build | check ...  # content made by rules, in batches
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ["src", "apps", "tests"]
CPP_SUFFIXES = {".h", ".hpp", ".cpp"}

PRESETS = {
    "debug": {"dir": "build", "args": ["-DCMAKE_BUILD_TYPE=Debug"]},
    "release": {"dir": "build-release", "args": ["-DCMAKE_BUILD_TYPE=Release"]},
    "asan": {"dir": "build-asan", "args": ["-DCMAKE_BUILD_TYPE=Debug", "-DAIR_ENABLE_ASAN=ON"]},
    "tsan": {"dir": "build-tsan", "args": ["-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DAIR_ENABLE_TSAN=ON"]},
}
# What a build tree with several configurations builds.
CONFIGS = {"debug": "Debug", "release": "Release", "asan": "Debug", "tsan": "RelWithDebInfo"}

# Module layering: a module may include only the modules listed for it. Features may additionally
# include their own headers, never another feature's.
LAYERS = {
    "core": {"core"},
    "rhi": {"core", "rhi"},
    "rdg": {"core", "rhi", "rdg"},
    "renderer": {"core", "rhi", "rdg", "renderer"},
    "feature": {"core", "rhi", "rdg", "renderer"},
    "scenes": {"core", "rhi", "rdg", "renderer", "scenes"},
    "physics": {"core", "physics"},
    "audio": {"core", "audio"},
    "script": {"core", "script"},
    "gameplay": {"core", "script", "physics", "audio", "gameplay"},
    "stage": {"core", "script", "physics", "audio", "gameplay", "rhi", "rdg", "renderer", "stage"},
}

RESULTS: list[dict] = []


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
@contextlib.contextmanager
def scratch_folder():
    """A folder for temporary files, removed afterwards. Not `tempfile.TemporaryDirectory`: that makes its
    folder for the owner alone, and a sandbox that runs tools under a restricted token is refused in the folder
    it has just made."""
    parent = Path(tempfile.gettempdir())
    for _ in range(tempfile.TMP_MAX):
        path = parent / f"air{os.urandom(4).hex()}"
        try:
            path.mkdir()  # the default mode: the parent's permissions
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"no usable name for a scratch folder in {parent}")
    try:
        yield str(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


def crew(name: str):
    """A module of the crew's tools, which all the others share."""
    return importlib.import_module(f".crew.{name}" if __package__ else f"crew.{name}", __package__)


def log(message: str) -> None:
    print(f"[air] {message}", flush=True)


def run_step(name: str, cmd: list[str], env: dict | None = None, cwd: Path = ROOT, tail: int = 60) -> bool:
    """Runs a command, prints `ok`/`FAIL` and on failure the last `tail` lines of its output."""
    start = time.monotonic()
    with crew("processes").Command(cmd, bound=True, cwd=cwd, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace") as process:
        output = process.communicate()[0]
    elapsed = time.monotonic() - start
    ok = process.returncode == 0
    RESULTS.append({"step": name, "ok": ok, "seconds": round(elapsed, 2), "exitCode": process.returncode})
    log(f"{name}: {'ok' if ok else 'FAIL'} ({elapsed:.1f}s)")
    if not ok:
        lines = output.splitlines()
        print("\n".join(lines[-tail:]))
        annotate(name, lines)
    return ok


# Lines that explain a failure: failed expectations and checks, compiler and linker errors, sanitizer reports, and of a
# Python test its name and the exception. The log's own "[error][...]" lines are not: tests of error handling print them.
FAILURE_RE = re.compile(r"EXPECT failed|\[ FAIL \]|check failed|error:|FAILED:|undefined reference|Sanitizer|"
                        r"runtime error|Segmentation fault|Aborted|^(FAIL|ERROR): |^[\w.]+(Error|Exception): ")
ANNOTATION_CHARS, ANNOTATIONS = 4000, 2  # GitHub keeps about the first 4 KB of one, and ten a step


def annotate(name: str, lines: list[str]) -> None:
    """On GitHub Actions, a failed step's diagnostics become error annotations, which the pull request's checks show
    without the job log: each failure line with the two before it and the next few (a sanitizer's whole stack, the first
    time), then the last lines of the output."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    picked: list[str] = []
    seen: set[str] = set()
    end = 0
    for i, line in enumerate(lines):
        if i < end or line.startswith("[error][") or not FAILURE_RE.search(line):
            continue
        after = 3 if "Sanitizer" not in line else 1 if line in seen else 32
        seen.add(line)
        begin = max(i - 2, end)
        end = next((at for at in range(i + 1, min(i + after, len(lines))) if "Sanitizer" in lines[at]), i + after)
        picked += [*lines[begin:end], "..."]
    message = "\n".join([*picked, *lines[-8:]])
    title = f"air {name} failed".replace("%", "%25").replace(":", "%3A").replace(",", "%2C")
    for begin in range(0, min(len(message), ANNOTATIONS * ANNOTATION_CHARS), ANNOTATION_CHARS):
        part = message[begin:begin + ANNOTATION_CHARS].replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error title={title}::{part}", flush=True)


def record(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"step": name, "ok": ok, "detail": detail})
    log(f"{name}: {'ok' if ok else 'FAIL'}{' - ' + detail if detail else ''}")
    if not ok:
        annotate(name, [detail])
    return ok


def source_files(suffixes: set[str] = CPP_SUFFIXES) -> list[Path]:
    files = []
    for d in SOURCE_DIRS:
        files += [p for p in (ROOT / d).rglob("*") if p.suffix in suffixes and p.is_file()]
    return sorted(files)


def build_dir(preset: str) -> Path:
    """The preset's build tree. Release lies beside Debug where one tree holds both: they share the shaders."""
    debug = ROOT / PRESETS["debug"]["dir"]
    if preset == "release" and building_tools().several_configurations(debug):
        return debug
    return ROOT / PRESETS[preset]["dir"]


def exe(path: Path, config: str = "Debug") -> Path:
    if os.name == "nt":
        for candidate in (path.parent / config / (path.name + ".exe"), path.with_suffix(".exe"),
                          path.parent / "Debug" / (path.name + ".exe"), path.parent / "Release" / (path.name + ".exe")):
            if candidate.exists():
                return candidate
    return path


def find_tool(*names: str) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


# ---------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------
def building_tools():
    if __package__:
        from . import building
    else:
        import building
    return building


def configure(preset: str) -> bool:
    directory = build_dir(preset)
    if (directory / "CMakeCache.txt").exists():
        return True
    arguments, env = building_tools().configure_arguments(directory)
    return run_step(f"configure[{preset}]", ["cmake", "-S", str(ROOT), "-B", str(directory), *PRESETS[preset]["args"],
                                             *arguments], env=env)


def build(preset: str, targets: list[str] | None = None) -> bool:
    """Builds what changed (tools/building.py). On failure prints the errors, each once: the whole output is in the
    build tree's air-build.log."""
    if not configure(preset):
        return False
    start = time.monotonic()
    name = f"build[{preset}]" + (f"({', '.join(targets)})" if targets else "")
    ok, errors, work = building_tools().build(build_dir(preset), targets or [], CONFIGS[preset], ROOT,
                                              lambda text: log(f"{name}: {text}"))
    elapsed = time.monotonic() - start
    RESULTS.append({"step": name, "ok": ok, "seconds": round(elapsed, 2), "work": work, "errors": errors})
    log(f"{name}: {'ok' if ok else 'FAIL'} ({work}, {elapsed:.1f}s)")
    if not ok:
        print("\n".join(errors))
        annotate(name, errors)
    return ok


# The C++ test programs. Physics and audio build without the renderer: seconds instead of minutes.
SUITES = {"engine": "air_tests", "physics": "air_physics_tests", "audio": "air_audio_tests",
          "script": "air_script_tests", "gameplay": "air_gameplay_tests"}
TOOL_TESTS = "tools"  # the suite of the Python tests in tools/tests
SHOWN_LINES = 40  # of a failed test's output


def test_runner():
    if __package__:
        from . import test_runner as runner
    else:
        import test_runner as runner
    return runner


def tests_done(name: str, ran: int, failed: dict[str, list[str]], seconds: float, unit: str = "",
               slowest: str = "", of: str = "") -> bool:
    """Prints a suite's failures with their output and records it. `unit`: what failed, where that is not a test; `of`:
    out of how many tests those that ran were chosen."""
    for title, output in failed.items():
        print(f"[ FAIL ] {title}")
        print("\n".join(output[-SHOWN_LINES:]))
    lines = [line for title, output in failed.items() for line in [f"[ FAIL ] {title}", *output]]
    ok = not failed
    RESULTS.append({"step": name, "ok": ok, "seconds": round(seconds, 2), "tests": ran, "failed": list(failed)})
    log(f"{name}: {'ok' if ok else 'FAIL'} ({ran}{of} tests, {len(failed)} {unit}failed, {seconds:.1f}s{slowest})")
    if not ok:
        annotate(name, lines)
    return ok


def test(preset: str, test_filter: str | None, env: dict | None = None, suite: str | None = None,
         jobs: int | None = None) -> bool:
    """Builds and runs the C++ tests that match: all suites, or one, of which only its program is built."""
    if suite == TOOL_TESTS:
        return test_tools(test_filter, jobs)
    if not build(preset, [SUITES[suite]] if suite else None):
        return False
    ok, ran = True, 0
    for name in [suite] if suite else SUITES:
        passed, count = run_suite(preset, name, test_filter, env, jobs)
        ok, ran = passed and ok, ran + count
    if not ran and ok:
        return record(f"test[{preset}]", False, f"no test's name holds '{test_filter}'")
    return ok


def run_suite(preset: str, name: str, test_filter: str | None = None, env: dict | None = None, jobs: int | None = None,
              choose=None) -> tuple[bool, int]:
    """Runs a suite's tests that match, or those that `choose(names, seconds)` picks. Returns whether all of them
    passed, and how many ran."""
    runner = test_runner()
    # TSAN needs ASLR off on newer kernels.
    prefix = ["setarch", "-R"] if preset == "tsan" and sys.platform.startswith("linux") and find_tool("setarch") else []
    start = time.monotonic()
    step = f"test[{preset}] {name}" + (f"({test_filter})" if test_filter else "")
    # How long each test takes is one file for all worktrees: a new one knows it from its first run on.
    times = (building_tools().main_checkout(ROOT) or ROOT) / "out" / "test-times" / f"{SUITES[name]}-{preset}.json"
    run = runner.run_program(exe(build_dir(preset) / "tests" / SUITES[name], CONFIGS[preset]), test_filter,
                             jobs or runner.default_jobs(), scratch_folder, ROOT, env, prefix,
                             lambda text: log(f"{step}: {text}"), choose, times)
    if isinstance(run, str):
        return record(step, False, run), 0
    passed = [test_name for test_name in run.passed if test_name not in run.failed]
    ran = len(passed) + len(run.failed)
    if not ran:
        if choose:
            log(f"{step}: the change calls for none of its {run.listed} tests")
        return True, 0  # or the filter names tests of another suite
    slow = max([*passed, *run.failed], key=lambda test_name: run.seconds[test_name])
    slowest = f", slowest {slow} {run.seconds[slow]:.0f}s" if run.seconds[slow] >= runner.LONG_SECONDS else ""
    of = f" of {run.listed}" if ran < run.listed else ""
    return tests_done(step, ran, run.failed, time.monotonic() - start, slowest=slowest, of=of), ran


def test_changed(preset: str, files: list[str] | None, jobs: int | None = None, everything: bool = False) -> bool:
    """Runs the tests that a change of these files calls for (None: it is not known what changed, and all run). Builds
    what they need, or `everything` that a change of sources may break."""
    if files is None:
        ok = test_tools(jobs=jobs)
        return test(preset, None, jobs=jobs) and ok
    ok = True
    if tools := python_tests(calls_for(files)):
        ok = test_tools(jobs=jobs, files=tools)
    else:
        log("test tools: skipped, the change calls for none of them (test --suite tools runs them)")
    wanted = suites_for(files)
    if not wanted:
        log(f"test[{preset}]: skipped, the change touches nothing that is compiled")
        return ok
    if not build(preset, None if everything else [SUITES[suite] for suite in wanted]):
        return False
    for suite, choose in wanted.items():
        ok = run_suite(preset, suite, jobs=jobs, choose=choose)[0] and ok
    return ok


def suites_for(files: list[str]) -> dict:
    """The suites that a change of these files calls for, by the rules of the crew's gate (crew.json), each with what
    picks its tests out of (names, seconds): all where the suite's own module changed (src/audio, tests/audio), else
    those that speak of the change (tools/related.py). The engine's render without compiled shaders: one that no C++
    source includes is seen only by the few that load some."""
    related, includes = related_tests(), impact_tools().Includes(ROOT)
    # Nothing to compare with, as in a checkout of one commit: what is not committed.
    change, tests = related.changed(ROOT, changed_from() or "HEAD"), related.tests_of(ROOT)
    shaders = [file for file in files if Path(file).suffix in HLSL_SUFFIXES]
    unseen = {file for file in shaders if not includes.compiled([file])[0]}
    loading = {name for name, test in tests.items() if shaders and "AIR_BUILD_SHADER_DIR" in test.text}
    calls: dict[str, list[tuple[str, list[str]]]] = {"air_tests": []} if unseen else {}
    for file in files:
        for entry in [] if file in unseen else calls_for([file])["tests"]:
            program, *parts = entry["command"]
            calls.setdefault(program, []).append((file, parts))

    def picks(suite: str, called: list[tuple[str, list[str]]]):
        def pick(names: list[str], seconds: dict[str, float]) -> list[str]:
            if any(Path(file).parts[1] == suite for file, _ in called):
                return names
            asked = [file for file, parts in called if not parts]
            chosen = set(related.choose(names, seconds, change.of(asked), tests)) if asked else set()
            wanted = [part for _, parts in called for part in parts]
            return [name for name in names if name in chosen or name.split(".")[0] in loading
                    or any(part in name for part in wanted)]
        return pick

    return {suite: picks(suite, calls[program]) for suite, program in SUITES.items() if program in calls}


def related_tests():
    if __package__:
        from . import related
    else:
        import related
    return related


def test_tools(test_filter: str | None = None, jobs: int | None = None, files: list[Path] | None = None) -> bool:
    """The Python tests of the tools, all or those of `files`: the files whose name holds the filter, else the tests
    whose name does."""
    runner = test_runner()
    crew("cores").settle()  # nothing was built before them that would have done it
    files = files or sorted((ROOT / "tools" / "tests").glob("test_*.py"))
    if named := [file for file in files if test_filter and test_filter in file.stem]:
        files, test_filter = named, None
    start = time.monotonic()
    # They wait for git and small programs most of the time.
    found = runner.run_python(files, test_filter, jobs or max(4, runner.default_jobs()), scratch_folder, ROOT)
    failed = {file: output for file, (_, ok, output) in found.items() if not ok}
    count = sum(ran for ran, _, _ in found.values())
    if not count and not failed:
        return record("test tools", False, f"no test's name holds '{test_filter}'")
    return tests_done("test tools", count, failed, time.monotonic() - start, unit="files ")


def git(*arguments: str) -> str:
    return subprocess.run(["git", "-c", "core.quotepath=off", *arguments], cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace").stdout.strip()


def changed_from() -> str | None:
    """The commit this work began at: where it left the local `main` it will go onto, and for `main` itself what was
    pushed. None where there is neither."""
    onto = ["origin/main"] if git("branch", "--show-current") == "main" else ["main", "origin/main"]
    return next(filter(None, (git("merge-base", "HEAD", branch) for branch in onto)), None)


def changed_files() -> list[str] | None:
    """What this work changes, in commits or not yet. None where it is not known what it began at."""
    base = changed_from()
    if base is None:
        return None
    return [*git("diff", "--name-only", "--no-renames", base).splitlines(),
            *git("ls-files", "--others", "--exclude-standard").splitlines()]


@functools.cache
def gate_rules() -> list[dict]:
    return json.loads((ROOT / "crew.json").read_text(encoding="utf-8"))["gates"]["affected"]


def calls_for(files: list[str]) -> dict:
    """What a change of these files calls for, by the rules the crew's gate has (crew.json): see `gates.affected`."""
    return crew("gates").affected(gate_rules(), files)


def python_tests(called: dict) -> list[Path]:
    return [file for tests in crew("gates").python_tests(ROOT, called["python"]).values() for file in tests]


HLSL_SUFFIXES = {".hlsl", ".hlsli"}
HLSL_ELSE_RE = re.compile(r"^(\s*)\}\s*(else\b.*?)\s*\{\s*$")
HLSL_OPEN_RE = re.compile(r"^(\s*)(\S.*?)\s*\{\s*$")


def hlsl_files() -> list[Path]:
    return sorted(p for d in ["src"] for p in (ROOT / d).rglob("*") if p.suffix in HLSL_SUFFIXES)


def hlsl_brace_lines(lines: list[str]) -> list[str]:
    """Allman braces for HLSL, which clang-format cannot parse: a block brace that ends a line of
    code moves onto its own line, `} else {` becomes three lines. Nothing else changes."""
    out = []
    for line in lines:
        match = HLSL_ELSE_RE.match(line)
        if match:
            out += [f"{match[1]}}}", f"{match[1]}{match[2]}", f"{match[1]}{{"]
            continue
        match = HLSL_OPEN_RE.match(line)
        if match and not match[2].startswith("//") and not match[2].endswith(("=", "(", ",")):
            out += [f"{match[1]}{match[2]}", f"{match[1]}{{"]
            continue
        out.append(line)
    return out


def among(paths: list[Path], files: list[str] | None) -> list[Path]:
    """Those of the paths that are among these files of the repository (None: all)."""
    return paths if files is None else [path for path in paths if path.relative_to(ROOT).as_posix() in set(files)]


def format_hlsl(check: bool, files: list[str] | None = None) -> bool:
    problems = []
    for path in among(hlsl_files(), files):
        lines = path.read_text(encoding="utf-8").split("\n")
        fixed = hlsl_brace_lines(lines)
        if fixed == lines:
            continue
        if check:
            first = next(i for i, (a, b) in enumerate(zip(lines, fixed)) if a != b)
            problems.append(f"{path.relative_to(ROOT)}:{first + 1}: opening brace must be on its own line")
        else:
            path.write_text("\n".join(fixed), encoding="utf-8", newline="")
    if problems:
        print("\n".join(problems))
    return record("format hlsl" + (" --check" if check else ""), not problems, f"{len(problems)} files" if problems else "")


def format_sources(check: bool, files: list[str] | None = None) -> bool:
    """Formats the sources, or checks them: all, or those among `files`."""
    sources = among(source_files(), files)
    if not sources:
        return format_hlsl(check, files)
    clang_format = find_tool("clang-format", "clang-format-18", "clang-format-17")
    if not clang_format:
        return record("format", False, "clang-format not found")
    # The sources are named in a file: with all of them on it, a command line outgrows what Windows starts
    # (in a checkout with a longer path than a few letters).
    with scratch_folder() as folder:
        listing = Path(folder) / "sources.txt"
        listing.write_text("\n".join(str(p) for p in sources), encoding="utf-8")
        if check:
            ok = run_step("format --check", [clang_format, "--dry-run", "--Werror", f"--files={listing}"], tail=40)
        else:
            ok = run_step("format", [clang_format, "-i", f"--files={listing}"])
    return format_hlsl(check, files) and ok


def tidy(preset: str, paths: list[str]) -> bool:
    runner = find_tool("run-clang-tidy", "run-clang-tidy-18")
    if not runner:
        return record("tidy", False, "run-clang-tidy not found")
    if not build(preset):
        return False
    # Anchored at the repository: third-party sources under .deps have src/ directories of their own.
    regex = "|".join(re.escape(p) for p in paths) if paths else f"^{re.escape(ROOT.as_posix())}/(src|apps|tests)/"
    return run_step("tidy", [runner, "-p", str(build_dir(preset)), "-quiet", regex], tail=80)


def module_of(path: Path) -> tuple[str, str | None]:
    rel = path.relative_to(ROOT).parts
    if rel[0] != "src":
        return "unrestricted", None
    if rel[1] == "features":
        return "feature", rel[2]
    return rel[1], None


def check_layers() -> bool:
    include_re = re.compile(r'^\s*#\s*include\s+"air/([a-z_]+)(?:/([a-z0-9_]+))?/')
    violations = []
    for path in source_files():
        module, feature = module_of(path)
        if module not in LAYERS:
            continue
        # A feature's tests are part of air_tests, which links the built-in scenes.
        allowed = LAYERS[module] | ({"scenes"} if feature and "tests" in path.relative_to(ROOT).parts else set())
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            match = include_re.match(line)
            if not match:
                continue
            target, sub = match.group(1), match.group(2)
            if target == "features":
                ok = module == "feature" and sub == feature
            else:
                ok = target in allowed
            if not ok:
                violations.append(f"{path.relative_to(ROOT)}:{number}: {module} must not include air/{target}"
                                  + (f"/{sub}" if sub else ""))
    for v in violations:
        print(v)
    return record("layers", not violations, f"{len(violations)} violation(s)" if violations else "")


def impact_tools():
    if __package__:
        from . import impact as tool
    else:
        import impact as tool
    return tool


def impact(files: list[str], top: int | None) -> bool:
    ok, lines = (True, impact_tools().top(ROOT, top)) if top else impact_tools().report(ROOT, files)
    print("\n".join(lines))
    return ok


def check_impact() -> bool:
    """No header leads again to one it was taken apart from (tools/impact.py KEEP_APART)."""
    found = impact_tools().joined_again(ROOT)
    for problem in found:
        print(problem)
    return record("impact", not found, f"{len(found)} problem(s)" if found else "")


def check_layout() -> bool:
    """Every file where docs/repository-layout.md puts it (tools/layout.py)."""
    if __package__:
        from . import layout
    else:
        import layout
    found = layout.problems(ROOT)
    for problem in found:
        print(problem)
    return record("layout", not found, f"{len(found)} problem(s)" if found else "")


def golden_update(preset: str) -> bool:
    ok = test(preset, "Golden", env={"AIR_UPDATE_GOLDEN": "1"}, suite="engine")
    if ok and find_tool("git"):
        subprocess.run(["git", "--no-pager", "diff", "--stat", "--", "tests/golden"], cwd=ROOT)
    return ok


def run_aircli(preset: str, args: list[str]) -> bool:
    if not build(preset):
        return False
    binary = exe(build_dir(preset) / "apps" / "aircli" / "aircli", CONFIGS[preset])
    log(f"aircli {' '.join(args)}")
    return subprocess.run([str(binary), *args], cwd=ROOT).returncode == 0


def new_feature(name: str) -> bool:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        return record("new-feature", False, "name must be lower_snake_case")
    template = ROOT / "src" / "features" / "example"
    target = ROOT / "src" / "features" / name
    if target.exists():
        return record("new-feature", False, f"{target.relative_to(ROOT)} already exists")
    pascal = "".join(part.capitalize() for part in name.split("_"))
    replacements = [("ExampleFeature", f"{pascal}Feature"), ("Example", pascal), ("example", name),
                    ("EXAMPLE", name.upper()), ("AIR_EX_", f"AIR_{name.upper()}_")]

    def rename(text: str) -> str:
        for old, new in replacements:
            text = text.replace(old, new)
        return text

    for src in template.rglob("*"):
        dst = target / rename(str(src.relative_to(template)))
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(rename(src.read_text(encoding="utf-8")), encoding="utf-8")
    record("new-feature", True, f"created {target.relative_to(ROOT)} (re-run cmake to pick it up)")
    log(f"next: edit {target.relative_to(ROOT)}/src/{pascal}Feature.cpp, then `python3 tools/air.py test {pascal}`")
    # The build directory globs features at configure time; force a reconfigure.
    for preset in PRESETS:
        cache = build_dir(preset) / "CMakeCache.txt"
        if cache.exists():
            subprocess.run(["cmake", str(build_dir(preset))], cwd=ROOT, stdout=subprocess.DEVNULL)
    return True


def compile_shaders(preset: str, name_filter: str | None) -> bool:
    """Compiles every shader of the build's manifest (written by CMake, see cmake/AirShaders.cmake)
    with exactly the build's command lines into a scratch directory: a fast HLSL check that needs no
    C++ build and leaves the build's shader outputs (and a running editor) alone."""
    if not configure(preset):
        return False
    manifest_path = build_dir(preset) / "shaders" / "manifest.json"
    if not manifest_path.exists():
        return record("shaders", False, f"no {manifest_path.relative_to(ROOT)} (configure found no dxc)")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scratch = build_dir(preset) / "shader-check"
    scratch.mkdir(parents=True, exist_ok=True)
    if manifest.get("cacheTool"):
        if "registry" in manifest:
            # Discover using the configured rules, then detach the scratch list from the live
            # registry. A validation run must never publish or retire the editor's outputs.
            sys.path.insert(0, str(ROOT / "tools"))
            try:
                from shader_registry import Registration
                entries = Registration(manifest, scratch.resolve()).discover()
            except (ValueError, OSError, KeyError) as error:
                return record("shaders", False, str(error))
            finally:
                sys.path.pop(0)
            manifest = {"compiler": manifest["compiler"], "python": manifest["python"],
                        "cacheTool": manifest["cacheTool"], "shaders": entries,
                        **{k: manifest[k] for k in ("cacheDir", "sourceRoot", "depsRoot") if k in manifest}}
        selected = []
        for shader in manifest["shaders"]:
            name = f"{shader['name']}/{Path(shader['output']).name}"
            if not name_filter or name_filter in name:
                selected.append({**shader, "output": str(scratch / name)})
        if not selected:
            return record("shaders", False, "no matching shader")
        # The scratch directory shares the content store but never publishes application outputs.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=scratch,
                                         suffix=".json", delete=False) as stream:
            json.dump({**manifest, "shaders": selected}, stream)
        try:
            return run_step("shaders", [manifest["python"], "-I", manifest["cacheTool"],
                                        "--manifest", stream.name])
        finally:
            Path(stream.name).unlink(missing_ok=True)
    compiled = failed = 0
    for shader in manifest["shaders"]:
        name = f"{shader['name']}/{Path(shader['output']).name}"
        if name_filter and name_filter not in name:
            continue
        compiled += 1
        output = scratch / name.replace("/", "_")
        compiler = shader.get("compiler") or manifest["compiler"]
        command = [compiler, *shader["args"], shader["source"], "-Fo", str(output)]
        if not run_step(f"shader {name}", command, tail=40):
            failed += 1
    return record("shaders", compiled > 0 and failed == 0, f"{compiled} compiled, {failed} failed")


# Scenes made from downloaded assets (docs/architecture.md §8.18). Nothing of them is committed: they
# are fetched from pinned commits into .deps/scenes/<scene>/, where SceneFiles.cpp looks for them.
KHRONOS_ASSETS = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/8f492390ddc7a2ae221a1369ef560589cf8c70fb"
SCENE_ASSETS = {
    "picapica": [("zip", "https://github.com/SEED-EA/pica-pica-assets/archive/b433c2edc0c3120b6d61a9c64daa2d24ebc677a9.zip",
                  "def7bd10a185d5695be0a7c58315e5f78c00883feb8e5b7f2e0099e85cee1722")],
    "sponza": [("gltf", f"{KHRONOS_ASSETS}/Models/Sponza/glTF/Sponza.gltf", "Sponza")],
    # CLI skinning fixture only. Cesium Man by Cesium (2017), CC BY 4.0, excluding the logo.
    # Preserve the licence's relative links, attribution and separate trademark notice.
    "skinned": [
        ("khronos", "Models/CesiumMan/glTF-Binary/CesiumMan.glb",
         "b7001eaeea8254bd44773bcd247e78696d94169388fbb2a1800fc69434e777d9"),
        ("khronos", "Models/CesiumMan/LICENSE.md",
         "709e02749c7c904c480d98f883cae63046f589031b5f22249544b13c159eedf6"),
        ("khronos", "Models/CesiumMan/metadata.json",
         "635ca496eafa7b82639b3b90f65e35beb9d0ac0d8721e6425a9471f08a9cc603"),
        ("khronos", "LICENSES/LicenseRef-LegalMark-Cesium.txt",
         "7bafc8dbff0b9d04297bced53a47809e3ab6721cb35b4a2d780533476b28ebd4"),
    ],
    # The geometry export of NVIDIA's RTX Kit Zorah sample (MIT, its LICENSE inside; §8.22): a 7.8 GB
    # archive, 10 GB unpacked, and the cache of its clusters another 61 GB.
    "zorah": [("7z", "https://developer.download.nvidia.com/ProGraphics/nvpro-samples/zorah_main_public.v2.gltf.7z",
               "22ab65828038b24c6f94796f8f0080eb2508beca502729484b3fd9c9f44c6bc8")],
    # Zorah's water lilies (§8.22): the photos tools/blender/lilies/photos.json names, made into templates by
    # build_lilies.py in Blender. Built again when those sources change.
    "lilies": [("blender", "tools/blender/lilies", "build_lilies.py")],
    # The fallen leaves the wind blows about (§8.28): tools/blender/leaves/photos.json's photos made into templates by
    # build_leaves.py, which uses the lilies' filters too.
    "leaves": [("blender", "tools/blender/leaves", "build_leaves.py")],
    # The forest's trees, shrubs and ground (§8.31): tools/blender/trees/photos.json's photos made into oaks, hazels
    # and textures by build_trees.py, with the lilies' and the fallen leaves' filters.
    "vegetation": [("blender", "tools/blender/trees", "build_trees.py")],
    # NVIDIA's forest content pack (MIT; its scatter/, audio/ and aircraft/ partly CC0 / CC BY, the notices inside;
    # §8.42): 29 plant models with their skeletons, a 5 x 5 km terrain's maps and materials, props, the scene's
    # configuration. A 3.0 GB archive, 3.9 GB unpacked; its height map is converted to raw floats in Blender.
    "forest_pack": [("archive", "https://developer.download.nvidia.com/ProGraphics/nvpro-samples/"
                                "forest_ray_tracing_assets_20261112.zip", None),
                    ("blender-script", "tools/blender/forest_pack", "convert_height.py")],
    # Laubwerk's Landscape from pbrt-v4's scenes, as glTF (CC BY 4.0, its sky CC0, the notices inside; §8.43): 470 MB,
    # 804 MB unpacked, its clusters beside it.
    "landscape": [("zip", "https://github.com/ErfanMo77/gltf-research-scenes/releases/download/v1.4.0/"
                          "gltf_research_scenes_landscape.zip",
                   "b6f7de13fe87c63a0483367ef810b9f8b2f19914a21140807ea71ba7ad2edd47")],
}
# What a scene built in Blender uses from outside its folder: a change to it builds the scene again too.
BLENDER_SHARED = {"leaves": ["tools/blender/lilies/lilyphoto.py"],
                  "vegetation": ["tools/blender/lilies/lilyphoto.py", "tools/blender/leaves/leafphoto.py"]}
# Fetched only when named: large, needing Blender or used only for a specific test.
ONLY_WHEN_NAMED = {"zorah", "lilies", "leaves", "vegetation", "skinned", "forest_pack", "landscape"}
# What a scene uses of another, fetched with it where it can be: without Blender, zorah makes its lily pads and its
# leaves itself.
COMPANIONS = {"zorah": ["lilies", "leaves"]}
# Wikimedia asks automated clients to name themselves.
PHOTO_AGENT = "asset-fetch/1.0 (photos for building models)"
# The models whose clusters a fetch builds (aircli clusters, with these options: those the scene loads them with), when
# an aircli is built: else the first load does, for minutes.
CLUSTERED_MODELS = {
    "zorah": ("zorah_main_public.v2.gltf", []),
    "landscape": ("gltf/landscape_extended.gltf", ["--leaf-cards"]),
}


def sha256_of(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, sha256: str | None = None, headers: dict[str, str] | None = None) -> bool:
    """Downloads `url` into `dest` through `dest`.part, resuming where a broken connection (or an
    earlier run) left it when the server takes ranges, and waiting where it asks to (429)."""
    import urllib.error
    import urllib.request

    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    attempts = 0
    while True:
        offset = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={**(headers or {}),
                                                       **({"Range": f"bytes={offset}-"} if offset else {})})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                resumed = offset > 0 and response.status == 206
                total = response.headers.get("Content-Length")
                if offset and not resumed:
                    offset = 0  # the server sends the whole file
                if total and int(total) > 1 << 30:
                    log(f"downloading {url} ({(offset + int(total)) / 1e9:.1f} GB{', resumed' if resumed else ''})")
                with open(part, "ab" if resumed else "wb") as out:
                    shutil.copyfileobj(response, out, 1 << 20)
                # http.client ends a body cut short without an error: compare with what was announced.
                if total and part.stat().st_size < offset + int(total):
                    raise OSError(f"connection closed after {part.stat().st_size} of {offset + int(total)} bytes")
            break
        except urllib.error.HTTPError as error:
            if error.code == 416 and offset > 0:
                break  # nothing left after the offset: it had all arrived
            if error.code in (429, 503) and attempts < 8:
                attempts += 1
                retry = error.headers.get("Retry-After", "")
                wait = min(int(retry) if retry.isdigit() else 5 * attempts, 120)
                log(f"{url}: {error.code}, trying again in {wait} s")
                time.sleep(wait)
                continue
            return record("fetch", False, f"{url}: {error}")
        except OSError as error:
            attempts += 1
            if attempts > 20 or (part.exists() and part.stat().st_size == offset and attempts > 3):
                return record("fetch", False, f"{url}: {error} ({dest.name}.part keeps what arrived: run again)")
            log(f"{url}: {error}; resuming")
            time.sleep(min(2 * attempts, 30))
    if sha256:
        digest = sha256_of(part)
        if digest != sha256:
            part.unlink()
            return record("fetch", False, f"{url}: sha256 {digest}, expected {sha256}")
    part.replace(dest)
    return True


def find_7z() -> str | None:
    found = find_tool("7z", "7zz", "7za")
    if found or os.name != "nt":
        return found
    for folder in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles(x86)")):
        if folder and (Path(folder) / "7-Zip" / "7z.exe").exists():
            return str(Path(folder) / "7-Zip" / "7z.exe")
    return None


def find_aircli() -> Path | None:
    """A built aircli, optimised builds first (building clusters in a debug build takes hours)."""
    for directory, config in (("build-release", ""), ("build", "Release"), ("build", "RelWithDebInfo"),
                              ("build-release", "Release")):
        folder = ROOT / directory / "apps" / "aircli"
        candidate = folder / config / ("aircli.exe" if os.name == "nt" else "aircli")
        if candidate.exists():
            return candidate
    return None


def build_clusters(name: str, gltf: Path, options: list[str]) -> bool:
    aircli = find_aircli()
    if not aircli:
        return record(f"clusters {name}", True, "no optimised aircli built: the first load builds them")
    log(f"building the clusters of {gltf.name} with {aircli.relative_to(ROOT)} (minutes)")
    return run_step(f"clusters {name}", [str(aircli), "clusters", str(gltf), *options], tail=20)


def scene_stamp(name: str) -> str:
    """What a fetched scene's .complete holds: nothing for downloads, the sources' digest for a scene built
    here (a change to them builds it again)."""
    import hashlib

    digest = hashlib.sha256()
    for kind, url, extra in SCENE_ASSETS[name]:
        if kind == "blender-script":  # converted again when the script changes
            digest.update(extra.encode() + b"\0" + (ROOT / url / extra).read_bytes())
            return digest.hexdigest()
        if kind == "blender":
            for source in sorted((ROOT / url).glob("*")):
                if source.suffix in (".py", ".json"):
                    digest.update(source.name.encode() + b"\0" + source.read_bytes())
            for shared in BLENDER_SHARED.get(name, []):
                digest.update(shared.encode() + b"\0" + (ROOT / shared).read_bytes())
            return digest.hexdigest()
    return ""


def fetch_scene(name: str, root: Path) -> bool:
    target = root / name
    marker = target / ".complete"
    stamp = scene_stamp(name)
    verify_files = any(kind == "khronos" for kind, _, _ in SCENE_ASSETS[name])
    if not verify_files and marker.exists() and marker.read_text(encoding="utf-8").strip() == stamp:
        record(f"fetch {name}", True, "already there")
    elif fetch_files(name, root, target):
        marker.write_text(stamp, encoding="utf-8")
        record(f"fetch {name}", True, str(target.relative_to(ROOT)) if target.is_relative_to(ROOT) else str(target))
    else:
        return False
    if name in CLUSTERED_MODELS:
        model, options = CLUSTERED_MODELS[name]
        if not (target / (model + ".clusters")).exists():
            build_clusters(name, target / model, options)
    return True


def fetch_files(name: str, root: Path, target: Path) -> bool:
    import urllib.parse
    import zipfile

    for kind, url, extra in SCENE_ASSETS[name]:
        if kind == "khronos":  # a file relative to the pinned glTF-Sample-Assets root
            dest = target / url
            if dest.exists() and sha256_of(dest) != extra:
                return record(f"fetch {name}", False, f"SHA-256 mismatch in cached {dest}")
            if not download(f"{KHRONOS_ASSETS}/{url}", dest, extra):
                return False
        elif kind == "zip":  # a repository archive at a commit: unpacked without its top directory
            archive = root / f"{name}.zip"
            if not download(url, archive, extra):
                return False
            with zipfile.ZipFile(archive) as zf:
                for member in zf.infolist():
                    parts = Path(member.filename).parts[1:]
                    if member.is_dir() or not parts or ".." in parts:
                        continue
                    out = target.joinpath(*parts)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(zf.read(member))
            archive.unlink()
        elif kind == "7z":  # an archive of the scene's files, unpacked into its folder
            seven = find_7z()
            if not seven:
                return record(f"fetch {name}", False, "unpacking it needs 7-Zip (7z, 7zz or 7za on PATH)")
            archive = root / f"{name}.7z"
            if not download(url, archive, extra):
                return False
            if not run_step(f"unpack {name}", [seven, "x", "-y", f"-o{target}", str(archive)], tail=20):
                return False
            archive.unlink()
        elif kind == "archive":  # a zip of the scene's files as they lie in its folder
            if (target / ".unpacked").exists():
                continue
            archive = root / f"{name}.zip"
            if not download(url, archive, extra):
                return False
            with zipfile.ZipFile(archive) as zf:
                for member in zf.infolist():
                    parts = Path(member.filename).parts
                    if member.is_dir() or not parts or ".." in parts or Path(member.filename).is_absolute():
                        continue
                    out = target.joinpath(*parts)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as source, open(out, "wb") as sink:
                        shutil.copyfileobj(source, sink, 16 << 20)
            (target / ".unpacked").write_text(url, encoding="utf-8")
            archive.unlink()
        elif kind == "blender-script":  # a script run in Blender over the fetched files (conversions)
            if not blender_run(f"{extra} {name}", ["--python", str(ROOT / url / extra), "--", str(target)], tail=20):
                return False
        elif kind == "blender":  # photos a manifest names, made into models by a script in Blender (§8.22)
            source = ROOT / url
            manifest = json.loads((source / "photos.json").read_text(encoding="utf-8"))
            photos = target / "photos"
            for key, photo in manifest["photos"].items():
                if not download(photo["url"], photos / f"{key}.jpg", photo["sha256"], {"User-Agent": PHOTO_AGENT}):
                    return False
            log(f"building {name} from {len(manifest['photos'])} photos in Blender (a minute)")
            if not blender_run(f"build {name}", ["--python", str(source / extra), "--", "--photos", str(photos),
                                                 "--output", str(target / f"{name}.glb"),
                                                 "--blend", str(target / f"{name}.blend")], tail=20):
                return False
        else:  # a glTF file and the buffers and images it names, next to it
            folder = target / extra
            gltf = folder / Path(urllib.parse.urlparse(url).path).name
            if not download(url, gltf):
                return False
            document = json.loads(gltf.read_text(encoding="utf-8"))
            base = url.rsplit("/", 1)[0]
            for item in document.get("buffers", []) + document.get("images", []):
                uri = item.get("uri")
                if not uri or uri.startswith("data:"):
                    continue
                relative = urllib.parse.unquote(uri)
                if ".." in Path(relative).parts:
                    return record(f"fetch {name}", False, f"{uri}: outside its folder")
                if not download(f"{base}/{urllib.parse.quote(relative)}", folder / relative):
                    return False
    return True


def fetch_scenes(names: list[str]) -> bool:
    unknown = [n for n in names if n not in SCENE_ASSETS]
    if unknown:
        return record("fetch", False, f"unknown scene(s) {', '.join(unknown)}; known: {', '.join(SCENE_ASSETS)}")
    root = Path(os.environ.get("AIR_SCENE_ASSETS", ROOT / ".deps" / "scenes"))
    if not names:
        names = [n for n in SCENE_ASSETS if n not in ONLY_WHEN_NAMED]
        log(f"fetching {', '.join(names)}; {', '.join(sorted(ONLY_WHEN_NAMED))} only when named")
    ok = True
    for name in names:
        ok = fetch_scene(name, root) and ok
        for companion in COMPANIONS.get(name, []):
            if companion in names:
                continue
            if any(kind == "blender" for kind, _, _ in SCENE_ASSETS[companion]) and not find_blender():
                record(f"fetch {companion}", True, f"skipped: no Blender ({name} goes without it)")
            else:
                ok = fetch_scene(companion, root) and ok
    return ok


# ---------------------------------------------------------------------------------------------
# Blender (docs/architecture.md §8.25): the add-on in tools/blender/airender and the headless export
# ---------------------------------------------------------------------------------------------
def find_blender() -> str | None:
    """AIR_BLENDER, the PATH, else (Windows) the newest Blender its installer registered."""
    if os.environ.get("AIR_BLENDER"):
        return os.environ["AIR_BLENDER"]
    if shutil.which("blender"):
        return shutil.which("blender")
    if os.name != "nt":
        return None
    import winreg

    found = []
    for hive, key in ((winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                      (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall")):
        try:
            with winreg.OpenKey(hive, key) as uninstall:
                for i in range(winreg.QueryInfoKey(uninstall)[0]):
                    with winreg.OpenKey(uninstall, winreg.EnumKey(uninstall, i)) as app:
                        try:
                            if winreg.QueryValueEx(app, "DisplayName")[0] != "Blender":
                                continue
                            exe = Path(winreg.QueryValueEx(app, "InstallLocation")[0]) / "blender.exe"
                            version = winreg.QueryValueEx(app, "DisplayVersion")[0]
                        except OSError:
                            continue
                        if exe.is_file():
                            found.append(([int(v) for v in re.findall(r"\d+", version)], str(exe)))
        except OSError:
            continue
    return max(found)[1] if found else None


def blender_run(name: str, args: list[str], tail: int = 40) -> bool:
    """Runs Blender without its window and user settings; scripts enable the add-on themselves."""
    blender = find_blender()
    if not blender:
        return record(name, False, "Blender not found: install it, put it on PATH or set AIR_BLENDER")
    return run_step(name, [blender, "--background", "--factory-startup", *args], tail=tail)


def blender_export(blend: str, out: str) -> bool:
    return blender_run("blender-export", [str(Path(blend).resolve()), "--python",
                                          str(ROOT / "tools" / "blender" / "export.py"), "--", str(Path(out).resolve())])


def blender_install() -> bool:
    """Links the add-on into Blender's user extensions (edits here take effect on Blender's next start)
    and enables it in the user's preferences."""
    blender = find_blender()
    if not blender:
        return record("blender-install", False, "Blender not found: install it, put it on PATH or set AIR_BLENDER")
    version = re.search(r"Blender (\d+\.\d+)", subprocess.run([blender, "--version"], capture_output=True,
                                                               text=True).stdout)
    if not version:
        return record("blender-install", False, f"cannot tell {blender}'s version")
    if os.name == "nt":
        config = Path(os.environ["APPDATA"]) / "Blender Foundation" / "Blender" / version.group(1)
    else:
        config = Path.home() / ".config" / "blender" / version.group(1)
    link = config / "extensions" / "user_default" / "airender"
    source = ROOT / "tools" / "blender" / "airender"
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":  # a junction needs no administrator rights, unlike a symbolic link
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(source)], check=True, capture_output=True)
        else:
            link.symlink_to(source, target_is_directory=True)
    enable = ("import bpy; bpy.ops.preferences.addon_enable(module='bl_ext.user_default.airender'); "
              "bpy.ops.wm.save_userpref()")
    if not run_step("blender-install", [blender, "--background", "--python-expr", enable]):
        return False
    return record("blender-install", True, f"{link} -> {source}")


# ---------------------------------------------------------------------------------------------
# GPU crash dumps (docs/architecture.md §9.3)
# ---------------------------------------------------------------------------------------------
CRASH_CONTEXT_FORMAT = "airender-crash-context-1"


def find_dxdmp() -> Path | None:
    """PIX's DxDmp.exe: AIR_DXDMP, the PATH, or the newest PIX under Program Files."""
    if os.environ.get("AIR_DXDMP"):
        return Path(os.environ["AIR_DXDMP"])
    on_path = shutil.which("DxDmp")
    if on_path:
        return Path(on_path)
    candidates = []
    for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432")):
        for flavour in ("Microsoft PIX", "Microsoft PIX Preview"):
            base = Path(root or "") / flavour
            if root and base.is_dir():
                candidates += [d / "DxDmp.exe" for d in base.iterdir() if (d / "DxDmp.exe").is_file()]

    def version(path: Path) -> list[int]:
        return [int(part) for part in re.findall(r"\d+", path.parent.name)]

    return max(candidates, key=version) if candidates else None


def newest_dump() -> Path | None:
    """The latest dump the apps kept (out/crashes) or the runtime retained (%LOCALAPPDATA%/CrashDumps)."""
    dirs = [ROOT / "out" / "crashes"]
    if os.environ.get("LOCALAPPDATA"):
        dirs.append(Path(os.environ["LOCALAPPDATA"]) / "CrashDumps")
    dumps = [f for d in dirs if d.is_dir() for f in d.iterdir() if f.suffix in (".dxdmp", ".dxdmp_preview")]
    return max(dumps, key=lambda f: f.stat().st_mtime) if dumps else None


def print_crash_context(context: dict) -> None:
    """Our blob: what was in flight on every queue when the GPU failed."""
    values = context.get("context", {})
    print("\n## Airender crash context\n")
    for key in ("commandLine", "scene", "frameRunner"):
        if key in values:
            print(f"- {key}: {json.dumps(values[key]) if not isinstance(values[key], str) else values[key]}")
    for name, queue in context.get("queues", {}).items():
        if not queue.get("submitted"):
            continue
        pending = [s for s in context.get("submissions", []) if s["queue"] == name and not s["completed"]]
        print(f"\n### {name} queue ({name} Fence): submitted {queue['submitted']}, seen completed "
              f"{queue['completed']}, {len(pending)} submission(s) not seen completed")
        for s in pending:
            waits = ", ".join(f"{w['queue']} fence {w['fence']}" for w in s.get("waits", []))
            print(f"- fence {s['fence']} (frame {s['frame']}){' after waiting for ' + waits if waits else ''}: "
                  f"{', '.join(s.get('passes', [])) or 'no passes'}")
    print("\nThe first submission not seen completed on a queue is the earliest work the GPU may have been "
          "running; compare with the fences' completed values in `DxDmp api-objects`. Shader objects: "
          "build/shaders/<feature>/*.dxil, PDBs: build/shaders/pdb/<hash>.pdb "
          "(`DxDmp shader DUMP --wave N --type HLSL --shader-object X.dxil --pdb Y.pdb`).")


def dxdmp(dump: str | None, full: bool) -> bool:
    tool = find_dxdmp()
    if tool is None:
        return record("dxdmp", False, "DxDmp.exe not found: install PIX 2610.28 or later, or set AIR_DXDMP")
    path = Path(dump) if dump else newest_dump()
    if path is None or not path.is_file():
        return record("dxdmp", False, f"no crash dump {'at ' + str(path) if path else 'in out/crashes'}")
    log(f"{tool} summary {path}")
    summary = [str(tool), "summary", str(path), "--output", "markdown", "--quiet"] + (["--full"] if full else [])
    ok = subprocess.run(summary, cwd=ROOT).returncode == 0
    with scratch_folder() as blobs:
        subprocess.run([str(tool), "blobs", str(path), "--out-dir", blobs, "--quiet"], cwd=ROOT,
                       stdout=subprocess.DEVNULL)
        found = False
        for blob in sorted(Path(blobs).rglob("*")):
            try:
                context = json.loads(blob.read_bytes().decode("utf-8"))
            except (OSError, UnicodeDecodeError, ValueError):
                continue
            if isinstance(context, dict) and context.get("format") == CRASH_CONTEXT_FORMAT:
                print_crash_context(context)
                found = True
        if not found:
            print("\n(no Airender crash context in this dump)")
    return record("dxdmp", ok, str(path))


def check(full: bool) -> bool:
    changed = None if full else changed_files()
    ok = format_sources(True, changed)
    ok = check_layers() and ok
    ok = check_layout() and ok
    ok = check_impact() and ok
    ok = test_changed("debug", changed, everything=True) and ok
    if full:
        ok = tidy("debug", []) and ok
        ok = test("tsan", None) and ok
    return ok


# ---------------------------------------------------------------------------------------------
def main() -> int:
    if sys.argv[1:2] == ["crew"]:  # the crew's own command line (docs/crew/README.md)
        if __package__:
            from .crew import cli
        else:
            from crew import cli
        return cli.main(sys.argv[2:])
    if sys.argv[1:2] == ["content"]:  # content made by rules, in batches (docs/content-harness.md)
        if __package__:
            from .content import harness as content
        else:
            from content import harness as content
        return content.main(sys.argv[2:])
    if __package__:
        from .lighting import harness
    else:
        from lighting import harness

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="print a JSON summary of all steps at the end")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_preset(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--preset", choices=sorted(PRESETS), default="debug")
        return p

    with_preset(sub.add_parser("configure"))
    p = with_preset(sub.add_parser("build", help="build what changed (tools/building.py)"))
    p.add_argument("targets", nargs="*", help="only these (air_tests, aircli, aireditor, ...): faster than everything")
    p = sub.add_parser("impact", help="what a change makes the build compile again (tools/impact.py)")
    p.add_argument("files", nargs="*", help="headers or sources; without any, what the working tree changed")
    p.add_argument("--top", type=int, metavar="N", help="the N headers whose changes cost most")
    p = with_preset(sub.add_parser("test", help="build and run tests, side by side"))
    p.add_argument("filter", nargs="?", help="only tests whose name holds this")
    p.add_argument("--suite", choices=[*SUITES, TOOL_TESTS], help="one suite, and build only what it needs")
    p.add_argument("--changed", action="store_true",
                   help="only the tests that what changed since `main` calls for (tools/related.py), of every suite")
    p.add_argument("--jobs", type=int, help="test processes at once (each may hold a gigabyte)")
    p = with_preset(sub.add_parser("shaders", help="compile every shader from the build manifest"))
    p.add_argument("filter", nargs="?")
    p = with_preset(sub.add_parser("run", help="run aircli; pass its arguments after --"))
    p.add_argument("args", nargs=argparse.REMAINDER)
    harness.configure(sub.add_parser("lighting", help="plan, render and measure a lighting study"))
    with_preset(sub.add_parser("golden-update"))
    p = sub.add_parser("format")
    p.add_argument("--check", action="store_true")
    p = with_preset(sub.add_parser("tidy"))
    p.add_argument("paths", nargs="*")
    sub.add_parser("layers")
    sub.add_parser("layout", help="check that every file is where docs/repository-layout.md puts it")
    p = sub.add_parser("check")
    p.add_argument("--full", action="store_true", help="also run clang-tidy and the TSAN test run")
    p = sub.add_parser("new-feature")
    p.add_argument("name")
    p = sub.add_parser("fetch-scenes", help="download the assets of scenes made from files (without names: all "
                                            "but zorah, large, and lilies and leaves, built in Blender, which zorah "
                                            "fetches)")
    p.add_argument("names", nargs="*")
    p = sub.add_parser("blender-export", help="export a .blend for the renderer (glTF with the add-on's extras)")
    p.add_argument("blend")
    p.add_argument("output")
    sub.add_parser("blender-install", help="install the Blender add-on (a link to tools/blender/airender)")
    p = sub.add_parser("dxdmp", help="summarise a GPU crash dump with PIX's DxDmp (default: the newest one)")
    p.add_argument("dump", nargs="?")
    p.add_argument("--full", action="store_true", help="DxDmp's long summary (device error code, narrative)")

    argv = sys.argv[1:]
    want_json = "--json" in argv  # accepted anywhere on the command line
    args = parser.parse_args([a for a in argv if a != "--json"])
    args.json = args.json or want_json
    if args.command == "configure":
        ok = configure(args.preset)
    elif args.command == "build":
        ok = build(args.preset, args.targets)
    elif args.command == "impact":
        ok = impact(args.files, args.top)
    elif args.command == "test" and args.changed:
        if args.filter or args.suite:
            parser.error("--changed chooses the suites and the tests itself")
        ok = test_changed(args.preset, changed_files(), args.jobs)
    elif args.command == "test":
        ok = test(args.preset, args.filter, suite=args.suite, jobs=args.jobs)
    elif args.command == "shaders":
        ok = compile_shaders(args.preset, args.filter)
    elif args.command == "lighting":
        ok, detail = harness.run(args, find_aircli())
        if args.plan and ok:
            print(json.dumps(detail, indent=2))
            return 0
        record("lighting", ok, detail)
    elif args.command == "run":
        ok = run_aircli(args.preset, [a for a in args.args if a != "--"])
    elif args.command == "golden-update":
        ok = golden_update(args.preset)
    elif args.command == "format":
        ok = format_sources(args.check)
    elif args.command == "tidy":
        ok = tidy(args.preset, args.paths)
    elif args.command == "layers":
        ok = check_layers()
    elif args.command == "layout":
        ok = check_layout()
    elif args.command == "check":
        ok = check(args.full)
    elif args.command == "fetch-scenes":
        ok = fetch_scenes(args.names)
    elif args.command == "dxdmp":
        ok = dxdmp(args.dump, args.full)
    elif args.command == "blender-export":
        ok = blender_export(args.blend, args.output)
    elif args.command == "blender-install":
        ok = blender_install()
    else:
        ok = new_feature(args.name)

    if args.json:
        print(json.dumps({"ok": ok, "steps": RESULTS}, indent=2))
    log("SUCCESS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        annotate("itself", traceback.format_exc().splitlines())
        raise
