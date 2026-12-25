"""Builds an agent can live with: a slot of the machine's cores, the whole log in a file, and on the
command line only what failed, as `file:line: message`.

A build of this engine prints thousands of lines; an agent that reads them pays for every one. The log goes
to the agent's output folder and the caller gets the diagnostics, without repeats, the first few.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from . import cores
from .locks import Slot
from .office import Office, run
from .processes import Command
from .store import CrewError, read_json, stamp, write_json

MSVC_RE = re.compile(r"^\s*(?:\d+>)?(?P<file>(?:[A-Za-z]:)?[^:(]+?)\((?P<line>\d+)(?:,\d+)?\)\s*:\s*(?:fatal )?"
                     r"error (?P<code>[A-Z]+\d+)\s*:\s*(?P<text>.*?)(?:\s*\[[^\]]+\.vcxproj\])?\s*$")
LINK_RE = re.compile(r"^\s*(?:\d+>)?(?P<file>(?:[A-Za-z]:)?[^:]*?)\s*:\s*(?:fatal )?error (?P<code>(?:LNK|MSB|C1|D8)\d+)\s*:\s*"
                     r"(?P<text>.*?)(?:\s*\[[^\]]+\.vcxproj\])?\s*$")
GNU_RE = re.compile(r"^\s*(?P<file>(?:[A-Za-z]:)?[^:\s][^:]*):(?P<line>\d+):(?:\d+:)?\s*(?:fatal )?error:\s*(?P<text>.*)$")
CMAKE_RE = re.compile(r"^CMake Error(?: at (?P<file>[^:]+):(?P<line>\d+))?")
OTHER_RE = re.compile(r"^(?:FAILED: .*|ninja: (?:error|build stopped).*|LINK : fatal error .*|"
                      r".*: error: .*|.*undefined reference to .*|collect2: error.*)$")
TEST_FAIL_RE = re.compile(r"^\[ FAIL \] (?P<name>.+)$|EXPECT failed|check failed", re.MULTILINE)


def relative(path: str, root: Path) -> str:
    text = path.strip().replace("\\", "/")
    base = str(root).replace("\\", "/").rstrip("/") + "/"
    if text.lower().startswith(base.lower()):
        text = text[len(base):]
    return text


def diagnostics(log: str, root: Path, limit: int = 20) -> list[str]:
    """The errors of a build log, each once: `file:line: CODE text`."""
    found: list[str] = []
    seen = set()
    lines = log.splitlines()
    for index, line in enumerate(lines):
        entry = None
        match = MSVC_RE.match(line)
        if match:
            entry = f"{relative(match['file'], root)}:{match['line']}: {match['code']} {match['text']}"
        elif (match := GNU_RE.match(line)):
            entry = f"{relative(match['file'], root)}:{match['line']}: {match['text']}"
        elif (match := LINK_RE.match(line)):
            where = relative(match["file"], root)
            entry = f"{where + ': ' if where else ''}{match['code']} {match['text']}"
        elif (match := CMAKE_RE.match(line)):
            detail = next((l.strip() for l in lines[index + 1:index + 4] if l.strip()), "")
            where = f"{relative(match['file'], root)}:{match['line']}: " if match["file"] else ""
            entry = f"{where}CMake Error: {detail}"
        elif OTHER_RE.match(line):
            entry = relative(line, root)
        if entry and entry not in seen:
            seen.add(entry)
            found.append(entry[:400])
    if len(found) > limit:
        found = found[:limit] + [f"... and {len(found) - limit} more (see the log)"]
    return found


TEST_RESULT_RE = re.compile(r"^\[ (?P<state>FAIL| OK ) \] (?P<name>\S+)\s*$", re.MULTILINE)
TEST_TOTAL_RE = re.compile(r"^(?P<ran>\d+) tests, (?P<failed>\d+) failed\s*$", re.MULTILINE)


def known_failures(log: str, known: list[str]) -> list[str] | None:
    """The tests a failed run failed, when the run counts as held: it ended in its summary, and every failure
    is one the repository lists as known. None otherwise: a new failure, a crash, a run without a summary."""
    totals = TEST_TOTAL_RE.findall(log)
    failed = [match["name"] for match in TEST_RESULT_RE.finditer(log) if match["state"] == "FAIL"]
    if not totals or not failed or int(totals[-1][1]) != len(failed) or not set(failed) <= set(known):
        return None
    return failed


def ended(log: str) -> bool:
    """Whether a run came to its summary. One that did not has crashed, and what follows its last test never ran."""
    return bool(TEST_TOTAL_RE.search(log))


def last_test(log: str) -> str:
    """The test that had started last: where a run that was stopped stood."""
    started = re.findall(r"^\[ RUN  \] (\S+)", log, re.MULTILINE)
    return started[-1] if started else ""


def test_failures(log: str, limit: int = 20) -> list[str]:
    """Failed tests and the expectation lines above them."""
    found = []
    lines = log.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("[ FAIL ]"):
            start = index
            while start > 0 and not lines[start - 1].startswith("[ RUN"):
                start -= 1
            context = [l for l in lines[start:index] if l.strip()][:4]
            found.append(line + ("\n    " + "\n    ".join(context) if context else ""))
    tail = [l for l in lines[-3:] if "tests," in l]
    return found[:limit] + tail


# --------------------------------------------------------------------------------------- environment
def vs_environment() -> dict | None:
    """The variables of a Visual Studio x64 developer prompt (what Ninja needs to find cl), or None."""
    if os.name != "nt":
        return None
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    install = run([str(vswhere), "-latest", "-products", "*", "-requires",
                   "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                  check=False).stdout.strip().splitlines()
    if not install:
        return None
    script = Path(install[0]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not script.is_file():
        return None
    process = subprocess.run(f'"{script}" >nul 2>&1 && set', capture_output=True, text=True, shell=True)
    if process.returncode != 0:
        return None
    env = dict(line.split("=", 1) for line in process.stdout.splitlines() if "=" in line)
    return env if "VCINSTALLDIR" in env or "VCToolsInstallDir" in env else None


def find_ninja(env: dict | None = None) -> str | None:
    import shutil

    found = shutil.which("ninja", path=(env or os.environ).get("PATH"))
    if found:
        return found
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if not base:
            continue
        for edition in Path(base, "Microsoft Visual Studio").glob("*/*"):
            candidate = edition / "Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def cache_value(build: Path, key: str) -> str | None:
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        return None
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(key + ":"):
            return line.split("=", 1)[1]
    return None


def find_clang_tidy(build: Path) -> str | None:
    """Use PATH or Visual Studio's bundled LLVM, including installs outside Program Files."""
    for name in ("clang-tidy", "clang-tidy-18", "clang-tidy-19"):
        if found := shutil.which(name):
            return found
    installs = []
    if instance := cache_value(build, "CMAKE_GENERATOR_INSTANCE"):
        installs.append(Path(instance))
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if base:
            installs.extend(sorted(Path(base, "Microsoft Visual Studio").glob("*/*")))
    for install in installs:
        candidate = install / "VC/Tools/Llvm/x64/bin/clang-tidy.exe"
        if candidate.is_file():
            return str(candidate)
    return None


# What CMake adds for a precompiled header: a path with spaces is quoted, with its option or by itself.
PRECOMPILED = re.compile(r'\s(?:"[/-](?:Yu|Fp|FI)[^"]*cmake_pch[^"]*"|[/-](?:Yu|Fp|FI)(?:"[^"]*cmake_pch[^"]*"|\S*cmake_pch\S*))')


def tidy_arguments(build: Path, worktree: Path, files: list[str], config: str) -> dict[str, list[str]]:
    """Arguments after the source name: a compile database, or CMake's VS configuration's includes/defines.

    Only sources actually listed by the configured build are returned. Unresolved MSBuild properties are
    not compiler arguments; external includes in AdditionalOptions are needed by CMake's system libraries.
    A precompiled header is the compiler's own: without it a source is read as it stands.
    """
    wanted = {(worktree / name).resolve(): name for name in files}
    database = build / "compile_commands.json"
    if database.is_file():
        entries = json.loads(database.read_text(encoding="utf-8"))
        # A tree of several configurations lists a source once for each, and clang-tidy analyses every entry.
        chosen = [entry for entry in entries if config in Path(entry.get("output", "")).parts]
        entries = [{**entry, "command": PRECOMPILED.sub("", entry.get("command", ""))} for entry in chosen or entries]
        build = build / "clang-tidy" / config
        write_json(build / "compile_commands.json", entries)
        present = {(Path(entry["directory"]) / entry["file"]).resolve() for entry in entries}
        return {name: ["-p", str(build)] for path, name in wanted.items() if path in present}
    ns = {"m": "http://schemas.microsoft.com/developer/msbuild/2003"}
    found = {}
    for project in sorted(build.rglob("*.vcxproj")):
        tree = ET.parse(project)
        sources = {(project.parent / item.attrib["Include"].replace("\\", "/")).resolve()
                   for item in tree.findall("m:ItemGroup/m:ClCompile[@Include]", ns)}
        matching = sources & wanted.keys()
        if not matching:
            continue
        for group in tree.findall("m:ItemDefinitionGroup", ns):
            # CMake writes one group per Configuration|Platform (or just Configuration).
            condition = group.get("Condition", "")
            if not re.search(r"==\s*['\"]" + re.escape(config) + r"(?:\|[^'\"]+)?['\"]", condition):
                continue
            compile = group.find("m:ClCompile", ns)
            if compile is None:
                continue
            args = ["--", "--driver-mode=cl", "/std:c++20", "/EHsc", "/Zc:preprocessor", "/Zc:__cplusplus"]
            for tag, flag in (("AdditionalIncludeDirectories", "/I"), ("PreprocessorDefinitions", "/D")):
                for value in (compile.findtext("m:" + tag, "", ns) or "").split(";"):
                    if value and not re.search(r"[$%]\(", value):
                        if flag == "/I":
                            value = str((project.parent / value.replace("\\", "/")).resolve())
                        args.append(flag + value)
            options = compile.findtext("m:AdditionalOptions", "", ns) or ""
            for match in re.finditer(r'/external:I\s*(?:"([^"]+)"|([^\s]+))', options):
                value = match[1] or match[2]
                if not re.search(r"[$%]\(", value):
                    args.append("/I" + str((project.parent / value.replace("\\", "/")).resolve()))
            for path in matching:
                found.setdefault(wanted[path], args)
            break
    return found


def targets_of(build: Path) -> set[str]:
    """The targets a configured tree knows (every generator writes this list)."""
    listing = build / "CMakeFiles" / "TargetDirectories.txt"
    if not listing.is_file():
        return set()
    names = set()
    for line in listing.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r"/CMakeFiles/([^/]+)\.dir$", line.strip().replace("\\", "/"))
        if match:
            names.add(match[1])
    return names


def own_temp(office: Office, agent: str) -> dict[str, str]:
    """Temporary files off the system drive, an agent's apart from another's and from a person's."""
    tmp = office.tmp_dir(agent)
    tmp.mkdir(parents=True, exist_ok=True)
    return {"TMP": str(tmp), "TEMP": str(tmp)}


def program_env(office: Office, agent: str) -> dict[str, str]:
    """The environment of what a gate runs. Test programs use fixed names for their temporary files: two at once in
    one folder, a merge's and a delivery's, delete them under each other."""
    return {**os.environ, **own_temp(office, agent)}


def build_env(office: Office, agent: str, build: Path, jobs: int) -> dict:
    env = dict(os.environ)
    generator = cache_value(build, "CMAKE_GENERATOR") or ""
    if "Ninja" in generator:
        env.update(vs_environment() or {})
    else:
        # MSBuild builds `projects` at once and each compiler `/MP` files: cap their product at the slot.
        projects = max(1, min(4, jobs // 4))
        env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(projects)
        env["_CL_"] = f"/MP{max(2, jobs // projects)} " + env.get("_CL_", "")
    env.update(own_temp(office, agent))
    # The compiler's processes of one user share one server for debug information (mspdbsrv.exe) unless this
    # names another. A build that starts while a sandboxed agent's build runs would write its own through a
    # server with that sandbox's rights, and fail to open any (C1041): every build gets a server of its own.
    env["_MSPDBSRV_ENDPOINT_"] = f"crew-{agent}-{os.getpid():x}-{os.urandom(4).hex()}"
    for key, value in office.machine().get("environment", {}).items():
        env.setdefault(key, value)
    return env


def slot_jobs(office: Office) -> tuple[int, int]:
    machine = office.machine()
    slots = int(machine.get("buildSlots") or 2)
    return slots, max(2, int(machine.get("buildJobs") or cores.count() // slots))


def log_path(office: Office, agent: str, name: str) -> Path:
    folder = office.out_dir(agent) / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    moment = stamp()[:19].replace(":", "").replace("-", "").replace("T", "-")
    return folder / f"{moment}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', name)[:60]}.log"


TIMED_OUT, STALLED = 124, 125  # exit codes of a command that `run_logged` stopped


def run_logged(command: list[str], log: Path, cwd: Path, env: dict | None = None,
               timeout: float | None = None, stall: float | None = None,
               given: Path | None = None) -> tuple[int, float, str]:
    """Runs a command with its output in `log`, and the file `given` as its input. Returns (exit code, seconds,
    the output). A command that runs longer than `timeout` seconds, or writes nothing for `stall` seconds, is
    stopped with what it started: exit code TIMED_OUT or STALLED. It ends with this process, too: a build must not go on
    when its slot is free again."""
    began = time.monotonic()
    code = None
    try:
        with open(log, "wb") as stream, open(given or os.devnull, "rb") as source:
            stream.write((f"$ {' '.join(command)}\n").encode())
            stream.flush()
            # Elsewhere than on Windows a bound one could not be stopped with all it started.
            process = Command(command, bound=os.name == "nt", cwd=cwd, env=env, stdin=source, stdout=stream,
                              stderr=subprocess.STDOUT)
            size, quiet_since, ended = log.stat().st_size, began, False
            try:
                while code is None:
                    try:
                        code, ended = process.wait(timeout=1 if stall else timeout), True
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    now = time.monotonic()
                    if log.stat().st_size != size:
                        size, quiet_since = log.stat().st_size, now
                    if timeout is not None and now - began >= timeout:
                        code = TIMED_OUT
                    elif stall is not None and now - quiet_since >= stall:
                        code = STALLED
            finally:
                if not ended:  # it reached a limit, or this was interrupted
                    process.stop()
    except FileNotFoundError:
        code = 127
    return code, time.monotonic() - began, log.read_text(encoding="utf-8", errors="replace")


def step(name: str, ok: bool, seconds: float = 0.0, detail: list[str] | str = "", log: Path | None = None) -> dict:
    lines = [detail] if isinstance(detail, str) and detail else list(detail or [])
    return {"name": name, "ok": ok, "seconds": round(seconds, 1), "detail": lines, "log": str(log) if log else ""}


def cmake_arguments(office: Office, repo: str | None, worktree: Path) -> list[str]:
    """The arguments this machine gives every configure of a repository (machine.json `cmakeArgs`), with
    `{root}` the team folder and, for a repository built on another, `{kit:NAME}` the kit in use,
    `{sdk:NAME}` its headers and libraries (empty where the kit has none) and `{source:NAME}` its source at
    the kit's commit (empty where the kit has an SDK: nothing needs to be built from source then)."""
    from .kit import Tools  # kit imports nothing of this module; the cycle is with gates only

    tools = None
    arguments = []
    for argument in office.machine().get("cmakeArgs", {}).get(repo or "", []):
        argument = argument.replace("{root}", office.root.as_posix())
        for kind, name in re.findall(r"\{(kit|sdk|source):([a-z0-9-]+)\}", argument):
            tools = tools or Tools(office, office.repo(repo), worktree)
            sdk = tools.sdk(name)
            value = tools.kit_root(name) if kind == "kit" else sdk if kind == "sdk" else \
                None if sdk else tools.source_root(name)
            argument = argument.replace(f"{{{kind}:{name}}}", value.as_posix() if value else "")
        arguments.append(argument)
    return arguments


def configure(office: Office, worktree: Path, agent: str, generator: str | None = None,
              repo: str | None = None) -> dict:
    """Configures `<worktree>/build` with the arguments this machine gives the repository: once, and again
    when they change (a lock file that names another kit moves `{kit:...}`) or when the last configure did
    not finish (it leaves a cache behind, and no build files)."""
    build = worktree / "build"
    machine = office.machine()
    repo = repo or office.here
    try:
        arguments = cmake_arguments(office, repo, worktree)
    except CrewError as error:
        return step("configure", False, detail=str(error))
    record = build / "crew-configure.json"
    if (build / "CMakeCache.txt").is_file() and (generator is None or generator == cache_value(build, "CMAKE_GENERATOR")):
        if (read_json(record) or {}).get("arguments") == arguments:
            return step("configure", True, detail="already configured")
    command = ["cmake", "-S", str(worktree), "-B", str(build), *arguments]
    env = dict(os.environ)
    generator = generator or machine.get("generator")
    if generator and "Ninja" in generator:
        vs = vs_environment()
        ninja = find_ninja(vs)
        if os.name == "nt" and not (vs and ninja):
            raise CrewError("Ninja needs Visual Studio's C++ tools and ninja.exe: neither vswhere nor ninja found")
        env.update(vs or {})
        command += ["-G", generator] + ([f"-DCMAKE_MAKE_PROGRAM={ninja}"] if ninja else [])
        if os.name == "nt":
            command += ["-DCMAKE_CXX_COMPILER=cl", "-DCMAKE_C_COMPILER=cl"]
    log = log_path(office, agent, "configure")
    code, seconds, output = run_logged(command, log, worktree, env)
    if code == 0:
        write_json(record, {"arguments": arguments, "at": stamp()})
    elif record.exists():
        record.unlink()  # what the tree holds now is no longer what the record says
    return step("configure", code == 0, seconds, diagnostics(output, worktree) if code else "", log)


ONE_NODE = "crew-one-node.txt"  # in a build tree: MSBuild runs on one node there


def nodes_failed(output: str) -> bool:
    """Whether a failed MSBuild named no error at all: its nodes could not reach each other. A sandbox that
    runs the build with a restricted token does that to every build of more than one node, and at the
    verbosity builds run with, the log then ends after `Checking Build System` without another word."""
    return re.search(r"\berror\b", re.sub(r"\b0 Error\(s\)", "", output), re.I) is None


def build(office: Office, worktree: Path, agent: str, targets: list[str], config: str = "Release",
          wait: float = 7200.0, repo: str | None = None) -> dict:
    """Builds targets of `<worktree>/build` in one of the machine's build slots."""
    configured = configure(office, worktree, agent, repo=repo)
    if not configured["ok"]:
        return configured
    build_dir = worktree / "build"
    slots, jobs = slot_jobs(office)
    name = "build " + (" ".join(targets) if targets else "all")
    ninja = "Ninja" in (cache_value(build_dir, "CMAKE_GENERATOR") or "")
    with Slot(office, "build", slots) as slot:
        env = build_env(office, agent, build_dir, jobs)
        command = ["cmake", "--build", str(build_dir), "--config", config]
        if targets:
            command += ["--target", *targets]
        log = log_path(office, agent, name)

        def attempt(one_node: bool) -> tuple[int, float, str]:
            if ninja:
                return run_logged(command + ["--", f"-j{jobs}"], log, worktree, env)
            if not one_node:
                return run_logged(command, log, worktree, env)
            # One node, and the compiler spreads each project's files over the slot's cores instead.
            single = {**env, "CMAKE_BUILD_PARALLEL_LEVEL": "1", "_CL_": f"/MP{jobs} " + os.environ.get("_CL_", "")}
            return run_logged(command + ["--", "/m:1", "/nr:false"], log, worktree, single)

        one_node = not ninja and (build_dir / ONE_NODE).exists()
        code, seconds, output = attempt(one_node)
        if code and not ninja and not one_node and nodes_failed(output):
            (build_dir / ONE_NODE).write_text("MSBuild's nodes could not reach each other here (a sandbox): builds "
                                              "of this tree use one node.\n", encoding="utf-8")
            one_node = True
            code, more, output = attempt(True)
            seconds += more
        office.event("build", by=agent, targets=targets, ok=code == 0, seconds=round(seconds), slot=slot.index,
                     **({"oneNode": True} if one_node else {}))
    return step(name, code == 0, seconds, diagnostics(output, worktree) if code else "", log)


def report(steps: list[dict]) -> str:
    lines = []
    for item in steps:
        lines.append(f"{'ok  ' if item['ok'] else 'FAIL'} {item['name']} ({item['seconds']}s)")
        if not item["ok"] or item.get("always"):
            lines += [f"     {line}" for detail in item["detail"] for line in str(detail).splitlines()]
            if item["log"] and not item["ok"]:
                lines.append(f"     log: {item['log']}")
    return "\n".join(lines)


def to_json(steps: list[dict]) -> str:
    return json.dumps(steps, indent=2)
