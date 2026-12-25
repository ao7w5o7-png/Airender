"""Builds that suit an agent's loop: only what a change reaches, on every core that is free, without slowing down
the person at the machine. Used by `air.py build` and by all that builds first.

- New build trees use Ninja, which looks at every file of every target at once: a build that has nothing to do ends in
  about a second, and one target never waits for another that it does not need. A tree made for Visual Studio stays one.
- The compilers run below the priority of what a person works with, on every core at full speed (Windows keeps
  low-priority work without a window on the slow cores otherwise). Whoever types or plays gets the core first. What
  starts the compilers keeps the normal priority: below it each start took seconds when the slow cores were full.
- How many run at once follows the cores, the free memory, and the other builds of this machine: two sessions that
  build share it instead of starting twice as many compilers. What another build leaves idle is not kept for it.
- A failed build prints its errors, each once, not the compiler's log.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

GIGABYTES_A_JOB = 0.75  # a compiler on this engine's largest sources, in Debug
KEPT_FREE = 3.0  # GB nobody's compiler takes
NINJA = "Ninja Multi-Config"  # Debug/ and Release/ below each target's folder, as Visual Studio has them
LOG = "air-build.log"
TURN = "air-build.lock"
FAILURES = 64  # a build ends after so many failed steps
SAY_EVERY = 60.0  # seconds between two words about a long build


def _crew():
    """What the crew's tools already know about compilers and cores."""
    if __package__:
        from .crew import buildtools, cores
    else:
        from crew import buildtools, cores
    return buildtools, cores


def free_gigabytes() -> float:
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                       [(name, ctypes.c_ulonglong) for name in
                        ("total", "free", "pageTotal", "pageFree", "virtualTotal", "virtualFree", "extended")]

        status = Status(length=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.free / 2**30
    else:
        with contextlib.suppress(OSError, ValueError, StopIteration):
            line = next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable"))
            return int(line.split()[1]) / 2**20
    return 1024.0


def idle_cores(cores: int, seconds: float = 0.5) -> int:
    """How many cores' worth of work the machine had room for in a moment just now."""
    def times() -> tuple[int, int]:
        """(idle, all) of every core together since the machine started"""
        if os.name == "nt":
            import ctypes

            idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
            ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
            return idle.value, kernel.value + user.value  # the kernel's time has the idle time in it
        with contextlib.suppress(OSError, ValueError, IndexError):
            fields = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
            return fields[3] + fields[4], sum(fields)
        return 0, 0

    before = times()
    time.sleep(seconds)
    after = times()
    return round(cores * (after[0] - before[0]) / max(1, after[1] - before[1]))


def alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True
    import ctypes

    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


def register() -> Path:
    """Where the builds of this machine and user note that they run: a file each, named after its process."""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_RUNTIME_DIR") or str(Path.home())
    return Path(base) / "airender-builds"


@contextlib.contextmanager
def one_of_the_builds(folder: Path):
    """Notes this build while it runs, and gives how many run, itself included."""
    mine, count = folder / str(os.getpid()), 1
    try:
        folder.mkdir(parents=True, exist_ok=True)
        mine.write_text("", encoding="utf-8")
        for other in folder.iterdir():
            if other.name == mine.name or not other.name.isdigit():
                continue
            if alive(int(other.name)):
                count += 1
            else:
                other.unlink(missing_ok=True)  # its process was stopped
    except OSError:
        pass  # a sandbox: this build does not know of the others
    try:
        yield count
    finally:
        with contextlib.suppress(OSError):
            mine.unlink(missing_ok=True)


def _locked(file) -> bool:
    """Takes the file for this process if nobody has it. The system gives it back when the process ends, however."""
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


@contextlib.contextmanager
def turn(build_dir: Path, note=lambda text: None):
    """One build at a time in a tree: two compile everything twice and fail on the objects the other has open."""
    try:
        file = open(build_dir / TURN, "a+", encoding="utf-8")
    except OSError:
        yield  # no tree yet, or one that is only read
        return
    with file:
        file.seek(0)
        if not _locked(file):
            note("waits for another build of this tree")
            while not _locked(file):
                time.sleep(0.2)
        yield  # closing the file gives the turn back


def job_count(cores: int, free: float, builds: int, idle: int = 0) -> int:
    """Compilers at once: every core, less where the memory would not hold them or others build too. One of those may
    wait for a single long step, so the cores that are `idle` are this build's as well."""
    return max(2, min(max(cores // builds, idle), int((free - KEPT_FREE) / GIGABYTES_A_JOB) // builds))


def compiler_environment(build: Path) -> dict[str, str]:
    """What cl needs outside Visual Studio. Asking for it takes seconds, so the build tree keeps the answer."""
    if os.name != "nt":
        return {}
    kept = build / "air-compiler-environment.json"
    with contextlib.suppress(OSError, ValueError):
        known = json.loads(kept.read_text(encoding="utf-8"))
        if Path(known["VCToolsInstallDir"]).is_dir():
            return known
    found = _crew()[0].vs_environment() or {}
    # What the prompt adds or changes, not this session's own variables.
    changed = {key: value for key, value in found.items() if os.environ.get(key) != value}
    if "VCToolsInstallDir" in changed:
        build.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps(changed, indent=1), encoding="utf-8")
    return changed


def generator(build: Path) -> str:
    return _crew()[0].cache_value(build, "CMAKE_GENERATOR") or ""


def several_configurations(build: Path) -> bool:
    """Whether a tree holds Debug and Release side by side. Of one that is not made yet: whether it will."""
    kind = generator(build)
    return "Multi-Config" in kind or "Visual Studio" in kind if kind else os.name == "nt"


SHARED = ("AIR_DEPS_DIR", "AIR_SHADER_CACHE_DIR", "AIR_SHADER_CACHE_JOBS")


def main_checkout(root: Path) -> Path | None:
    """The checkout that `root` is a linked worktree of; None where it is that checkout, or no repository."""
    found = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=root,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.strip()
    main = Path(found).parent if found.endswith("/.git") else None
    return None if main is None or main.resolve() == root.resolve() else main


def shared_arguments(root: Path, given: list[str]) -> list[str]:
    """Where the main checkout's tree keeps downloads and compiled shaders: a worktree that did without fetched all of
    them again, and compiled for minutes what lay there. What `given` says goes before it."""
    main = main_checkout(root)
    cache = main / "build" / "CMakeCache.txt" if main else None
    if cache is None or not cache.is_file():
        return []
    values = dict(re.findall(r"^(\w+):\w+=(.*)$", cache.read_text(encoding="utf-8", errors="replace"), re.MULTILINE))
    if values.get("AIR_SHADER_CACHE_DIR") == "":  # its own tree's
        values["AIR_SHADER_CACHE_DIR"] = (main / "build" / "shader-cache" / "v1").as_posix()
    return [f"-D{name}={values[name]}" for name in SHARED if values.get(name)
            and not any(argument.startswith((f"-D{name}=", f"-D{name}:")) for argument in given)]


def configure_arguments(build: Path) -> tuple[list[str], dict[str, str]]:
    """(the arguments of a new tree: its generator, CMake's own choice where there is no Ninja, and what this machine
    adds, what the main checkout's tree shares and AIR_CMAKE_ARGS as a shell would split it; the environment)"""
    machine = shlex.split(os.environ.get("AIR_CMAKE_ARGS", ""))
    machine = shared_arguments(build.parent, machine) + machine
    ninja = _crew()[0].find_ninja()
    if not ninja:
        return machine, {}
    if os.name != "nt":
        return ["-G", "Ninja", *machine], {}
    environment = compiler_environment(build)
    if not environment:
        return machine, {}
    return ["-G", NINJA, f"-DCMAKE_MAKE_PROGRAM={Path(ninja).as_posix()}", "-DCMAKE_CXX_COMPILER=cl",
            "-DCMAKE_C_COMPILER=cl", *machine], environment


def command_and_environment(build: Path, targets: list[str], config: str | None, jobs: int) -> tuple[list[str], dict]:
    command = ["cmake", "--build", str(build)]
    command += ["--config", config] if config else []
    command += ["--target", *targets] if targets else []
    kind = generator(build)
    if "Visual Studio" in kind:
        # MSBuild builds projects side by side, and each starts compilers of its own: one count for all of them.
        # Nodes that stay behind would hold the tree's files, and this build's priority.
        projects = max(1, min(6, jobs))
        return [*command, "--parallel", str(projects), "--", "-p:UseMultiToolTask=true",
                "-p:EnforceProcessCountAcrossBuilds=true", f"-p:MultiProcMaxCount={jobs}", "-nodeReuse:false"], {}
    command += ["--parallel", str(jobs)]
    if "Ninja" in kind:
        # Goes on after an error with what does not depend on it: one build shows the errors of many files.
        return [*command, "--", "-k", str(FAILURES)], compiler_environment(build)
    return command, {}


COMPILED = re.compile(r"^\[\d+/\d+\] Building (?:C|CXX) object|^\s+(?:[\w.-]+/)*[\w.-]+\.(?:cpp|c|cc)\s*$",
                      re.MULTILINE)
STEP = re.compile(r"^\[(\d+)/(\d+)\] ")
ERROR = re.compile(r"\berror(?: [A-Z]+\d+)?: |: fatal error")
LINKED = re.compile(r"^\[\d+/\d+\] Linking|^\s+\S+\.vcxproj -> ", re.MULTILINE)


def build(build_dir: Path, targets: list[str], config: str | None, root: Path,
          note=lambda text: None) -> tuple[bool, list[str], str]:
    """Builds, and returns whether it did, the errors, and what there was to do. The whole output is in LOG. `note` is
    told how it goes."""
    buildtools, cores = _crew()
    cores.settle()  # this process and all it starts
    limit = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL")
    with turn(build_dir, note), one_of_the_builds(register()) as builds:
        count = cores.count()
        jobs = int(limit) if limit and limit.isdigit() else \
            job_count(count, free_gigabytes(), builds, idle_cores(count) if builds > 1 else 0)
        note(f"{jobs} jobs" + (f", {builds} builds on this machine" if builds > 1 else ""))
        command, extra = command_and_environment(build_dir, targets, config, jobs)
        # The linkers' server is this build's own: one that another build has started ends when that is stopped.
        environment = {"_MSPDBSRV_ENDPOINT_": f"air-{os.getpid():x}", **os.environ, **extra}
        code, output = run(command, root, environment, note)
    with contextlib.suppress(OSError):
        (build_dir / LOG).write_text(output, encoding="utf-8")
    compiled, linked = len(COMPILED.findall(output)), len(LINKED.findall(output))
    work = f"{compiled} compiled, {linked} linked" if compiled or linked else "up to date"
    if code == 0:
        return True, [], work
    return False, buildtools.diagnostics(output, root) or output.splitlines()[-40:], work


def run(command: list[str], root: Path, environment: dict[str, str], note) -> tuple[int, str]:
    """(the exit code, the output). A long build says where it is now and then, and the first error at once: whoever
    waits can start on it while the rest compiles."""
    lines, said, failed = [], time.monotonic(), False
    with _crew()[0].Command(command, bound=True, cwd=root, env=environment, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            lines.append(line)
            if not failed and ERROR.search(line):
                failed = True
                note(line.strip())
            step = STEP.match(line)
            if step and time.monotonic() - said > SAY_EVERY:
                said = time.monotonic()
                note(f"{step[1]} of {step[2]}")
    return process.returncode, "".join(lines)
