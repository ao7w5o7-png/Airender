"""Gates: what a change has to pass, in tiers by cost, with the evidence kept.

    static       seconds   ownership of every changed file, hygiene (UTF-8, LF, no binaries, valid JSON and
                           Python), forbidden terms, format of the changed C++ and HLSL, the repository's own
                           quick checks (module layering), bounded clang-tidy on added C++ lines
    affected     minutes   the builds and tests that the repository's crew.json maps the changed files to,
                           the task's `auto` acceptance commands, and the probes the files call for: what
                           the change costs and shows against the integration branch (probes.py)
    integration  longer    on the merged tree, by the integrator: every target, every test, a smoke run,
                           the probes again; what they measure is the new head's baseline

An agent runs the first two before it may deliver (`crew deliver` runs them itself); the third decides a
merge. Each repository states its own rules (`gates` in its crew.json, read at its integration head). A
gate's record names the exact tree it ran on (`gitops.fingerprint`).

A test that fails is run again by itself before it stops anyone: what passes alone failed for what ran beside
it, and what fails on the integration branch too is not this change's. Both are told to the reviewer, who
judges whether the change can have a part in it, and cost its author no session.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import sysconfig
import time
from pathlib import Path

from . import buildtools, globs
from .buildtools import step
from .gitops import changed_files, fingerprint, ignored_entries, merge_base
from .kit import Tools, find_binary
from .locks import run_on_gpu
from .office import Office, Repo, run
from .store import CrewError, FileLock, read_json, stamp, write_json

WORD_RE = re.compile(r"[a-z0-9]+")
HLSL_ELSE_RE = re.compile(r"^(\s*)\}\s*(else\b.*?)\s*\{\s*$")
HLSL_OPEN_RE = re.compile(r"^(\s*)(\S.*?)\s*\{\s*$")


# --------------------------------------------------------------------------------------- what changed
def added_lines(worktree: Path, base: str, files: list[str]) -> dict[str, list[tuple[int, str]]]:
    """The lines a change adds, by file: a check that reads them blames a task only for its own text."""
    added: dict[str, list[tuple[int, str]]] = {}
    diff = run(["git", "diff", "-U0", "--no-color", "--no-ext-diff", base, "--"], cwd=worktree).stdout
    current, number = None, 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            current = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@"):
            match = re.match(r"@@ -\S+ \+(\d+)", line)
            number = int(match[1]) if match else 0
        elif line.startswith("+") and current is not None:
            added.setdefault(current, []).append((number, line[1:]))
            number += 1
    for name in files:  # files git does not track yet: every line is new
        path = worktree / name
        if name not in added and path.is_file() and not tracked(worktree, name):
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            added[name] = list(enumerate(text.splitlines(), 1))
    return added


def tracked(worktree: Path, name: str) -> bool:
    return run(["git", "ls-files", "--error-unmatch", "--", name], cwd=worktree, check=False).returncode == 0


# --------------------------------------------------------------------------------------- static checks
def left_behind(rules: dict, worktree: Path, task: dict) -> list[str]:
    """What lies inside the task's paths but is ignored by git: the delivery would pass here and lack it
    everywhere else (a folder named `builders` under a rule `build*/`)."""
    found = []
    for entry in ignored_entries(worktree):
        folder = entry.endswith("/")
        if globs.match_any(entry + "x" if folder else entry, rules["ignored"]):
            continue
        if any(globs.overlap(entry + "**", pattern) if folder else globs.match(entry, pattern)
               for pattern in task["paths"]):
            found.append(entry)
    return found


def check_ownership(shared: list[str], task: dict, files: list[str], ignored: list[str] | None = None) -> dict:
    excursions = {e["path"]: e["why"] for e in task.get("excursions", [])}
    outside, notes = [], []
    if ignored:
        detail = [f"{name}: inside the task's paths but ignored by git: it would not be delivered"
                  for name in ignored[:20]]
        detail.append("give it a name no ignore rule matches (`git check-ignore -v PATH` names the rule), or delete "
                      "it if it is not part of the work")
        return step("ownership", False, detail=detail)
    for name in files:
        if globs.match_any(name, task["paths"]):
            continue
        if globs.match_any(name, shared):
            notes.append(f"shared file: {name} (keep the edit small and additive)")
        elif (hit := globs.match_any(name, list(excursions))):
            notes.append(f"excursion: {name} ({excursions[hit]})")
        else:
            outside.append(name)
    if outside:
        detail = [f"{name}: outside the task's paths" for name in outside[:20]]
        detail.append("undo these changes, or declare each with `crew excursion PATH --why \"...\"` "
                      "(the reviewer judges it); files of another active task are never yours")
        return step("ownership", False, detail=detail)
    result = step("ownership", True, detail=notes)
    result["always"] = bool(notes)
    return result


def check_hygiene(rules: dict, worktree: Path, files: list[str]) -> dict:
    problems = []
    for name in files:
        path = worktree / name
        if not path.is_file():
            continue  # deleted
        allowed = globs.match_any(name, rules["binaryAllowed"])
        base = name.rsplit("/", 1)[-1].lower()
        if not allowed and any(globs.match(base, pattern) for pattern in rules["binary"]):
            problems.append(f"{name}: binary files are not committed here (what makes them is; what they are "
                            f"goes to the content store)")
            continue
        size = path.stat().st_size
        if not allowed and size > rules["maxFileBytes"]:
            problems.append(f"{name}: {size} bytes, over the limit of {rules['maxFileBytes']}")
            continue
        if not any(globs.match(base, pattern) for pattern in rules["text"]):
            continue
        data = path.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            problems.append(f"{name}: not UTF-8")
            continue
        if b"\r\n" in data:
            problems.append(f"{name}: CRLF line ends (the repository is LF: write bytes, or convert)")
        if data.startswith(b"\xef\xbb\xbf"):
            problems.append(f"{name}: starts with a byte order mark")
        if name.endswith(".json"):
            try:
                json.loads(text)
            except ValueError as error:
                problems.append(f"{name}: invalid JSON ({error})")
        if name.endswith(".py"):
            try:
                compile(text, name, "exec")
            except SyntaxError as error:
                problems.append(f"{name}:{error.lineno}: {error.msg}")
    return step("hygiene", not problems, detail=problems[:30])


def check_forbidden(rules: dict, added: dict[str, list[tuple[int, str]]]) -> dict:
    """Terms that must not appear are kept as hashes of their lower-case words, so that the list itself
    does not name them."""
    hashes = set(rules["forbiddenWordHashes"])
    problems = []
    if hashes:
        for name, lines in added.items():
            for number, text in lines:
                words = WORD_RE.findall(text.lower())
                candidates = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
                if any(hashlib.sha256(c.encode()).hexdigest() in hashes for c in candidates):
                    problems.append(f"{name}:{number}: a forbidden term ({rules['forbiddenWhy']})")
    return step("forbidden terms", not problems, detail=problems[:20])


def find_clang_format(office: Office) -> tuple[str | None, str]:
    """clang-format 18, the version CI formats with: another major version formats differently."""
    names = [office.machine().get("clangFormat"), shutil.which("clang-format"), shutil.which("clang-format-18")]
    scheme = "nt_user" if os.name == "nt" else "posix_user"
    try:
        scripts = Path(sysconfig.get_path("scripts", scheme))
        names.append(str(scripts / ("clang-format.exe" if os.name == "nt" else "clang-format")))
    except KeyError:
        pass
    seen = ""
    for name in names:
        if not name or not Path(name).exists():
            continue
        version = run([name, "--version"], check=False).stdout
        match = re.search(r"version (\d+)\.", version)
        if match and match[1] == "18":
            return name, version.strip()
        seen = version.strip() or seen
    return None, seen


def hlsl_brace_lines(lines: list[str]) -> list[str]:
    """Allman braces for HLSL, which clang-format cannot parse: a block brace that ends a line of code
    belongs on its own line, `} else {` on three. The same rule as the engine's `tools/air.py format`,
    which fixes what this finds."""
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


def check_format(office: Office, rules: dict, worktree: Path, files: list[str]) -> list[dict]:
    steps = []
    cpp = [f for f in files if f.endswith((".h", ".hpp", ".cpp")) and globs.match_any(f, rules["clangFormat"])
           and (worktree / f).is_file()]
    if cpp:
        tool, version = find_clang_format(office)
        if not tool:
            steps.append(step("format", False, detail=f"clang-format 18 not found ({version or 'none on PATH'}): "
                              "`pip install clang-format==18.1.8`, or set clangFormat in the office's machine.json"))
        else:
            process = run([tool, "--dry-run", "--Werror", *cpp], cwd=worktree, check=False)
            bad = sorted({m[1].replace("\\", "/") for m in re.finditer(r"^(.+?):\d+:\d+: error:",
                                                                          process.stderr, re.MULTILINE)})
            fix = f"{Path(tool).name} -i " + " ".join(buildtools.relative(b, worktree) for b in bad[:12])
            steps.append(step("format", process.returncode == 0,
                              detail=[] if process.returncode == 0 else [f"not formatted: {len(bad)} file(s)", fix]))
    hlsl = [f for f in files if globs.match_any(f, rules["hlslBraces"]) and (worktree / f).is_file()]
    if hlsl:
        problems = []
        for name in hlsl:
            lines = (worktree / name).read_text(encoding="utf-8", errors="replace").split("\n")
            fixed = hlsl_brace_lines(lines)
            if fixed != lines:
                first = next(i for i, (a, b) in enumerate(zip(lines, fixed)) if a != b)
                problems.append(f"{name}:{first + 1}: opening brace must be on its own line")
        steps.append(step("format hlsl", not problems, detail=problems[:20]))
    return steps


# One shared budget, including queued files. A source takes 15 to 45 s, and twice that beside a build.
TIDY_SECONDS = 120.0
TIDY_WORKERS = 4
TIDY_HEADERS = (".h", ".hpp", ".hh", ".hxx", ".inl", ".inc", ".hlsli")
TIDY_ERROR_RE = re.compile(r"^(.+?):(\d+):\d+: (?:fatal )?error: (.*?)\s+\[([^\]]+)\]\s*$", re.MULTILINE)


def tidy_errors(output: str, worktree: Path, files: list[str],
                added: dict[str, list[tuple[int, str]]]) -> tuple[set[str], set[str]]:
    """Only errors in changed C++ sources/headers; warnings and untouched dependencies hold nobody."""
    names = {os.path.normcase(str((worktree / name).resolve())): name for name in files
             if name.endswith((".cpp", *TIDY_HEADERS)) and name.startswith(("src/", "apps/", "tests/"))}
    lines = {name: {number for number, _ in values} for name, values in added.items()}
    new, older = set(), set()
    for match in TIDY_ERROR_RE.finditer(output):
        path = (worktree / match[1].replace("\\", "/")).resolve()
        name = names.get(os.path.normcase(str(path)))
        if name is not None:
            detail = f"{name}:{match[2]}: {match[3]} [{match[4]}]"
            (new if int(match[2]) in lines.get(name, set()) else older).add(detail)
    return new, older


def check_tidy(office: Office, repo: Repo, worktree: Path, agent: str, files: list[str],
               added: dict[str, list[tuple[int, str]]]) -> list[dict]:
    """Check changed translation units without holding the gate for absent tools, build data or timeouts."""
    cpp = [name for name in files if name.endswith(".cpp") and name.startswith(("src/", "apps/", "tests/"))
           and (worktree / name).is_file()]
    cpp.sort(key=lambda name: ((worktree / name).stat().st_size, name))  # the most files the budget can reach
    if not cpp:
        return []
    began = time.monotonic()

    def result(ok: bool, detail: list[str], log: Path | None = None) -> list[dict]:
        item = step("clang-tidy", ok, time.monotonic() - began, detail, log)
        item["always"] = True  # Skips and older errors must be visible even when the gate passes.
        return [item]

    build = worktree / "build"
    tool = buildtools.find_clang_tidy(build)
    if not tool:
        return result(True, ["not checked: clang-tidy not found"])
    if not build.is_dir():
        return result(True, ["not checked: no build tree"])
    config = repo.config["gates"]["integration"]["config"]
    try:
        arguments = buildtools.tidy_arguments(build, worktree, cpp, config)
    except (OSError, ValueError, KeyError, buildtools.ET.ParseError) as error:
        return result(True, [f"not checked: cannot read build settings ({error})"])
    deadline = began + TIDY_SECONDS
    env = buildtools.program_env(office, agent)
    summary = buildtools.log_path(office, agent, "clang-tidy")
    # Changed headers only, with either separator: untouched ones stay out of the log as well as the findings.
    headers = [re.escape(name).replace("/", r"[/\\]") for name in files
               if name.endswith(TIDY_HEADERS) and name.startswith(("src/", "apps/", "tests/"))]
    header_filter = r"(^|[/\\])(" + "|".join(headers) + ")$" if headers else "^$"

    def check(index: int, name: str) -> tuple[str, int, str]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return name, buildtools.TIMED_OUT, ""
        log = summary.with_name(f"{summary.stem}-{index}.log")
        # The full diagnostic set is needed to count older errors as well as reject added ones.
        command = [tool, str(worktree / name), "--quiet", "--use-color=false",
                   "--header-filter=" + header_filter, *arguments[name]]
        try:
            code, _, output = buildtools.run_logged(command, log, worktree, env, timeout=remaining)
        except OSError as error:
            return name, 127, str(error)
        return name, code, output

    with concurrent.futures.ThreadPoolExecutor(max_workers=TIDY_WORKERS) as pool:
        futures = [pool.submit(check, index, name) for index, name in enumerate(cpp) if name in arguments]
        outputs = [future.result() for future in futures]
    new, older, unchecked = set(), set(), [f"{name} (no compile settings)" for name in cpp if name not in arguments]
    checked = 0
    for name, code, output in outputs:
        if code in (buildtools.TIMED_OUT, buildtools.STALLED, 127):
            reason = "time budget" if code != 127 else "could not run; see log"
            unchecked.append(f"{name} ({reason})")
            continue
        errors, old = tidy_errors(output, worktree, files, added)
        new.update(errors)
        older.update(old)
        if "[clang-diagnostic-error]" in output:
            unchecked.append(f"{name} (compiler errors interrupted analysis; see log)")
        elif code != 0 and not TIDY_ERROR_RE.search(output):
            unchecked.append(f"{name} (clang-tidy exit {code}; see log)")
        else:
            checked += 1
    summary.write_bytes((f"tool: {tool}\n" + "\n".join(f"--- {name} (exit {code}) ---\n{output}"
                                                      for name, code, output in outputs)).encode("utf-8"))
    detail = [f"checked {checked}/{len(cpp)} C++ files; {len(new)} errors on added lines"]
    detail += sorted(new)[:20]
    if len(new) > 20:
        detail.append(f"... and {len(new) - 20} more errors on added lines; see log")
    if older:
        older_files = sorted({re.split(r":\d+: ", entry, maxsplit=1)[0] for entry in older})
        detail.append(f"older errors: {len(older)} in " + ", ".join(older_files) + " (not held; see log)")
    detail += ["not checked: " + name for name in unchecked]
    return result(not new, detail, summary)


class LazyTools:
    """A worktree's tools, looked up when a command first names one: most checks name none."""

    def __init__(self, office: Office, repo: Repo, worktree: Path):
        self._make = lambda: Tools(office, repo, worktree, repo.config["gates"]["integration"]["config"])
        self._tools = None

    def __getattr__(self, name: str):
        if self._tools is None:
            self._tools = self._make()
        return getattr(self._tools, name)


def check_commands(office: Office, repo: Repo, worktree: Path, agent: str, files: list[str]) -> list[dict]:
    """The repository's own quick checks: a command each, run when files it cares about changed. `{filelist}`
    in a command is a file that lists those files, one a line (a batch can change thousands)."""
    steps = []
    tools = LazyTools(office, repo, worktree)
    for check in repo.config["gates"]["static"]["checks"]:
        matching = [f for f in files if globs.match_any(f, check["when"])]
        if not matching:
            continue
        began = time.monotonic()
        try:
            parts = list(check["run"])
            if "{filelist}" in parts:
                listing = office.tmp_dir(agent) / f"changed-{re.sub(r'[^A-Za-z0-9]+', '-', check['name'])}.txt"
                listing.parent.mkdir(parents=True, exist_ok=True)
                listing.write_bytes("\n".join(matching).encode("utf-8") + b"\n")
                parts = [str(listing) if part == "{filelist}" else part for part in parts]
            command = command_of(parts, office, worktree, agent, tools)
        except CrewError as error:
            steps.append(step(check["name"], False, detail=str(error)))
            continue
        process = run(command, cwd=worktree, check=False)
        output = (process.stdout + process.stderr).splitlines()
        shown = [l for l in output if re.search(check["show"], l)] if check.get("show") else output[-8:]
        steps.append(step(check["name"], process.returncode == 0, time.monotonic() - began,
                          (shown or output[-8:])[:20] if process.returncode else ""))
    return steps


def static_checks(office: Office, repo: Repo, worktree: Path, files: list[str], task: dict | None,
                  base: str, agent: str = "local") -> list[dict]:
    rules = repo.config["gates"]["static"]
    steps = []
    if task is not None:
        steps.append(check_ownership(repo.shared, task, files, left_behind(rules, worktree, task)))
    steps.append(check_hygiene(rules, worktree, files))
    added = added_lines(worktree, base, files)
    steps.append(check_forbidden(rules, added))
    steps += check_format(office, rules, worktree, files)
    steps += check_tidy(office, repo, worktree, agent, files, added)
    steps += check_commands(office, repo, worktree, agent, files)
    return steps


# --------------------------------------------------------------------------------------- affected
def affected(rules: list[dict], files: list[str]) -> dict:
    """Which builds and tests the changed files call for: each file goes to the first rule it matches. A
    rule's `python` names folders of tests or patterns of test files; `{file}` is the changed file itself."""
    plan = {"rules": [], "targets": [], "optional": [], "tests": [], "python": [], "unmatched": []}

    def extend(key: str, values) -> None:
        for value in values or []:
            if value not in plan[key]:
                plan[key].append(value)

    for name in files:
        rule = next((r for r in rules if globs.match_any(name, r["paths"])), None)
        if rule is None:
            plan["unmatched"].append(name)
            continue
        extend("rules", [rule["name"]])
        extend("python", [entry.replace("{file}", name) for entry in rule.get("python") or []])
        extend("optional" if rule.get("optional") else "targets", rule.get("targets"))
        for test in rule.get("tests", []):
            entry = {"command": test, "optional": bool(rule.get("optional"))}
            if entry not in plan["tests"]:
                plan["tests"].append(entry)
    return plan


def python_tests(worktree: Path, entries: list[str]) -> dict[str, list[Path]]:
    """The test files that `entries` (folders, or patterns of files) name, by the folder they run in."""
    found: dict[str, set[Path]] = {}
    for entry in entries:
        files = (worktree / entry).glob("test_*.py") if (worktree / entry).is_dir() else worktree.glob(entry)
        for file in files:
            if file.is_file() and file.name.startswith("test_"):
                found.setdefault(file.parent.relative_to(worktree).as_posix(), set()).add(file)
    return {folder: sorted(files) for folder, files in sorted(found.items())}


TESTS = """import sys, unittest
name = sys.argv[1]
tests = [test for suite in unittest.defaultTestLoader.loadTestsFromName(name) for test in suite]
module, kinds = sys.modules.get(name), {type(test) for test in tests}
if not hasattr(module, "load_tests") and all(getattr(module, kind.__name__, None) is kind for kind in kinds):
    print(*(f"{name}.{type(test).__name__}.{test._testMethodName}" for test in tests), sep="\\n")
"""


def tests_of(file: Path, env: dict, log: Path) -> list[str]:
    """The tests of a Python test file as unittest itself finds them, so that none is left out. The whole file
    where that does not settle it: one that does not load, or that chooses its tests by a rule of its own."""
    code, _, output = buildtools.run_logged([sys.executable, "-c", TESTS, file.stem], log, file.parent, env,
                                            timeout=120)
    log.unlink(missing_ok=True)
    found = [line for line in output.splitlines() if line.startswith(f"{file.stem}.")]
    return found if found and code == 0 else [file.stem]


def failed_tests(name: str, code: int, output: str) -> list[str]:
    """The tests that a run of a Python test file, or of one test in it, failed (the name of what ran where it
    did not come that far)."""
    if not code:
        return []
    return sorted({line for line in output.splitlines() if line.startswith(("FAIL:", "ERROR:"))}) \
        or [f"{name}: exit {code}"]


def run_again(name: str, failed: list[str]) -> list[str]:
    """What runs the `failed_tests` of a file by themselves: their names, or the whole file where one has none
    (a file that cannot be imported, one that crashed as a whole)."""
    found = [re.match(r"(?:FAIL|ERROR): \S+ \(([\w.]+)\)|([\w.]+): exit ", line) for line in failed]
    names = {match[1] or match[2] for match in found if match}
    return sorted(names) if all(found) and all(test.startswith(f"{name}.") for test in names) else [name]


def run_python_suites(office: Office, repo: Repo, worktree: Path, agent: str, entries: list[str],
                      proven: dict[str, str] | None = None) -> list[dict]:
    """Each test in a process of its own, several at a time: they share nothing, and one after the other the
    crew's own took half an hour and more beside other work. What fails has another try by itself."""
    steps, env = [], buildtools.program_env(office, agent)
    for folder, files in python_tests(worktree, entries).items():
        name = f"python tests {folder} ({len(files)} files)"
        if name in (proven or {}):
            steps.append(step(name, True, detail=proven[name]))
            continue
        began = time.monotonic()
        log = buildtools.log_path(office, agent, f"python {folder}")

        def one(name: str, where: Path = worktree / folder) -> tuple[str, int, str]:
            part = log.with_name(f"{log.stem}.{name}.log")
            code, _, output = buildtools.run_logged([sys.executable, "-m", "unittest", name], part, where, env,
                                                    timeout=1800)
            part.unlink(missing_ok=True)
            return name, code, output

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            found = list(pool.map(lambda file: tests_of(file, env, log.with_name(f"{log.stem}.{file.stem}.list.log")),
                                  files))
            ended = pool.map(one, [name for names in found for name in names])
            results = [[next(ended) for _ in names] for names in found]
        written = [f"===== {name}: exit {code}\n{output}" for runs in results for name, code, output in runs]
        detail, notes = [], []
        for file, runs in zip(files, results):
            failed = [test for result in runs for test in failed_tests(*result)]
            if not failed:
                continue
            again = [one(name) for name in run_again(file.stem, failed)]  # each alone: a crash hides no other
            written += [f"===== {name} by itself: exit {code}\n{output}" for name, code, output in again]
            failed_again = [test for result in again for test in failed_tests(*result)]
            if not failed_again:
                notes.append(f"{ALONE}: {'; '.join(failed[:4])}")
                continue
            merging = FileLock(office.dir / "locks" / "merge.lock")  # its holder moves the integration worktree
            wait = 600 if os.environ.get("AIR_CREW_DEADLINE") else 2400  # inside a session: its time runs
            there = repo.worktree / folder / file.name
            if there.is_file() and repo.worktree.resolve() != worktree.resolve() and merging.acquire(wait, poll=1.0):
                try:
                    base = [one(name, there.parent) for name in run_again(file.stem, failed_again)]
                finally:
                    merging.release()
                written += [f"===== {name} on {repo.integration}: exit {code}\n{output}" for name, code, output in base]
                failed_there = {test for result in base for test in failed_tests(*result)}
                both = [test for test in failed_again if test in failed_there]
                if both:
                    notes.append(f"{THERE_TOO.format(branch=repo.integration)}: {'; '.join(both[:4])}")
                    tell_director(office, repo, file.stem, both, log)
                failed_again = [test for test in failed_again if test not in failed_there]
            detail += failed_again[:8]
        log.write_text("\n".join(written), encoding="utf-8")
        result = step(name, not detail, time.monotonic() - began, detail[:20] + notes[:20], log)
        result["always"] = bool(notes) and not detail
        steps.append(result)
    return steps


ALONE = ("failed in the full run and passed by itself, so it does not stop the delivery: judge whether the change can "
         "have a part in it (a race, a time limit)")
THERE_TOO = "fails on {branch} too, so it is not held against this change"
CRASHED = ("crashed in the full run and came to its end when that ran again, so it does not stop the delivery: judge "
           "whether the change can have a part in it (a race, a lifetime)")


def tell_director(office: Office, repo: Repo, name: str, failed: list[str], log: Path) -> None:
    """Once a commit: a test the integration branch fails itself stops nobody, and somebody has to mend it."""
    from . import mail

    commit = repo.head()
    told = office.dir / "baselines" / repo.name / "failing-tests" / f"{commit[:12]}-{name}"
    if told.exists():
        return
    told.parent.mkdir(parents=True, exist_ok=True)
    told.write_text("\n".join(failed) + "\n", encoding="utf-8")
    mail.send(office, "gate", "director", f"{repo.integration} of {repo.name} at {commit[:10]} fails a test itself: "
              f"{'; '.join(failed[:4])} (log: {log}). It is held against no change until it is mended.")


def crashed(code: int, output: str) -> str:
    """How and where a test program's run broke off before its summary ("": it did not)."""
    from . import probes

    if not code or code in (buildtools.TIMED_OUT, buildtools.STALLED) or buildtools.ended(output):
        return ""
    return f"{probes.exit_text(code)} in {buildtools.last_test(output) or 'its start'}"


def run_tests(office: Office, worktree: Path, agent: str, tests: list[dict], tools: Tools,
              proven: dict[str, str] | None = None) -> list[dict]:
    steps, env = [], buildtools.program_env(office, agent)
    quiet, known = (tools.repo.config["gates"][key] for key in ("testQuietMinutes", "knownFailures"))
    for entry in tests:
        command, name = entry["command"], f"test {' '.join(entry['command'])}"
        if name in (proven or {}):
            steps.append(step(name, True, detail=proven[name]))
            continue
        binary = tools.own_binary(command[0]) or find_binary(worktree / "build", "tests", command[0], tools.config)
        if binary is None:
            if not entry.get("optional"):
                steps.append(step(name, False, detail=f"{command[0]} is not built"))
            continue
        log = buildtools.log_path(office, agent, name)
        whole = {"timeout": 5400, "stall": quiet * 60 if quiet else None}
        code, seconds, output = buildtools.run_logged([str(binary), *command[1:]], log, worktree, env, **whole)
        crash = crashed(code, output)
        if crash:  # what comes after it has not run: the program runs whole once more, and that run counts
            log = log.with_name(f"{log.stem}.again.log")
            code, more, output = buildtools.run_logged([str(binary), *command[1:]], log, worktree, env, **whole)
            seconds += more
        wrong, notes = [], [f"{CRASHED}: {crash}"] if crash and buildtools.ended(output) else []
        if crashed(code, output):
            wrong = [f"it crashed twice: {crash}, then {crashed(code, output)}"]
        elif code in (buildtools.TIMED_OUT, buildtools.STALLED):
            # A test that hangs holds a session for as long as it is allowed to: stop it and name it.
            why = f"wrote nothing for {quiet} minutes" if code == buildtools.STALLED else "ran for 90 minutes"
            wrong = [f"stopped: it {why}. The test that had started last: {buildtools.last_test(output) or 'none'}"]
        elif code:
            # A repository may be adopted with tests that fail (`gates.knownFailures`): the gate then holds the line.
            # A run that fails those alone passes, and says which. Any other failure has a try by itself.
            held = buildtools.known_failures(output, known)
            alone = None if held else pass_alone(binary, command, output, log, worktree, known, env)
            if held:
                notes.append(f"known failures, not held against this change (crew.json `gates.knownFailures`): "
                             f"{', '.join(held)}")
            elif alone:
                notes.append(f"{ALONE}: {', '.join(alone)}")
            else:
                wrong = buildtools.test_failures(output) or [f"it ended with {code}"]
        result = step(name, not wrong, seconds, wrong + notes, log)
        result["always"] = bool(notes) and not wrong
        steps.append(result)
    return steps


def pass_alone(binary: Path, command: list[str], output: str, log: Path, worktree: Path,
               known: list[str], env: dict) -> list[str] | None:
    """The tests a run failed beyond the `known` ones, when each passes by itself (None: one does not, or there
    are many)."""
    failed = buildtools.known_failures(output, [match["name"] for match in buildtools.TEST_RESULT_RE.finditer(output)])
    if not failed or len(failed) > 6 + len(known) or len(command) > 1:
        return None
    failed = [name for name in failed if name not in known]
    for name in failed:
        code, _, _ = buildtools.run_logged([str(binary), name], log.with_name(f"{log.stem}.{name}.log"), worktree,
                                           env, timeout=900)
        if code:
            return None
    return failed


def proven(worktree: Path, task: dict) -> dict[str, str]:
    """The test steps the task's own gate passed on this very tree, with where that was shown: a merge that adds
    nothing to what was delivered (the integration branch has not moved since) has nothing new to test."""
    file = (task.get("gate") or {}).get("file")
    record = read_json(Path(file)) if file and Path(file).is_file() else None
    if not record or not record.get("ok") or record.get("fingerprint") != task["head"]:
        return {}
    merged = run(["git", "write-tree"], cwd=worktree, check=False).stdout.strip()
    delivered = run(["git", "rev-parse", f"{task['head']}^{{tree}}"], cwd=worktree, check=False).stdout.strip()
    if not merged or merged != delivered:
        return {}
    return {item["name"]: f"passed on this very tree in the delivery's gate ({record['at'][:16]})"
            for item in record["steps"] if item["ok"] and item["name"].startswith(("test ", "python tests "))}


def run_affected(office: Office, repo: Repo, worktree: Path, agent: str, plan: dict) -> list[dict]:
    steps = run_python_suites(office, repo, worktree, agent, plan["python"])
    config = repo.config["gates"]["integration"]["config"]
    wanted = list(plan["targets"])
    if wanted or plan["optional"]:
        configured = buildtools.configure(office, worktree, agent, repo=repo.name)
        if not configured["ok"]:
            return steps + [configured]
        known = buildtools.targets_of(worktree / "build")
        wanted += [t for t in plan["optional"] if t in known]
    if wanted:
        built = buildtools.build(office, worktree, agent, wanted, config, repo=repo.name)
        steps.append(built)
        if built["ok"]:
            steps += run_tests(office, worktree, agent, plan["tests"], Tools(office, repo, worktree, config))
    return steps


# --------------------------------------------------------------------------------------- acceptance
PLACEHOLDER_RE = re.compile(r"\{([a-z]+)(?::([A-Za-z0-9_.-]+))?\}")
PLACEHOLDERS = ("{py} {root} {out} {tmp} {shaders} {kit} {kit:REPOSITORY} {tools:REPOSITORY} {exe:NAME} and an "
                "application's name, {aircli}")


def expand(text: str, office: Office, worktree: Path, agent: str, tools: Tools) -> str:
    def value(match: re.Match) -> str:
        key, argument = match[1], match[2]
        if key == "py":
            return sys.executable
        if key == "root":
            return str(worktree)
        if key == "out":
            folder = office.out_dir(agent)
            folder.mkdir(parents=True, exist_ok=True)
            return str(folder)
        if key == "tmp":
            folder = office.tmp_dir(agent)
            folder.mkdir(parents=True, exist_ok=True)
            return str(folder)
        if key == "shaders":
            return str(tools.shaders())
        if key == "kit":
            return str(tools.kit_root(argument))
        if key == "tools" and argument:
            return str(tools.tools_root(argument))
        if key == "exe" and argument:
            return str(tools.test(argument))
        if argument is None and any(key in office.repo(name).config["kit"]["apps"] for name in office.repo_names()):
            return str(tools.app(key))
        raise CrewError(f"unknown placeholder {match[0]} (known: {PLACEHOLDERS})")

    return PLACEHOLDER_RE.sub(value, text)


def command_of(text, office: Office, worktree: Path, agent: str, tools: Tools) -> list[str]:
    """A criterion's command as arguments. No shell runs it: one that needs pipes names a script."""
    parts = list(text) if isinstance(text, list) else shlex.split(text, posix=True)
    if not parts:
        raise CrewError("an empty command")
    return [expand(part, office, worktree, agent, tools).replace("\\", "/") if "{" in part else part
            for part in parts]


def run_acceptance(office: Office, worktree: Path, agent: str, task: dict, tools: Tools) -> list[dict]:
    steps, env = [], buildtools.program_env(office, agent)
    for criterion in task["accept"]:
        if criterion["kind"] != "auto":
            continue
        name = f"{criterion['id']} {criterion['text']}"[:90]
        try:
            command = command_of(criterion["run"], office, worktree, agent, tools)
        except CrewError as error:
            steps.append(step(name, False, detail=str(error)))
            continue
        log = buildtools.log_path(office, agent, f"{task['id']} {criterion['id']}")
        timeout = float(criterion.get("timeout", 1800))
        if criterion.get("gpu"):
            began = time.monotonic()
            code = run_on_gpu(office, agent, command, cwd=worktree, capture=log, timeout=timeout, env=env)
            seconds, output = time.monotonic() - began, log.read_text(encoding="utf-8", errors="replace")
        else:
            code, seconds, output = buildtools.run_logged(command, log, worktree, env, timeout=timeout)
        tail = [l for l in output.splitlines() if l.strip()][-6:]
        steps.append(step(name, code == 0, seconds, [f"exit {code}: {' '.join(command)[:200]}", *tail] if code
                          else "", log))
    return steps


# --------------------------------------------------------------------------------------- a task's gate
def gate(office: Office, repo: Repo, worktree: Path, agent: str, task: dict | None, tier: str = "affected",
         measure: bool = True) -> dict:
    """Runs the static tier, then (unless `tier` is "static" or the static tier failed) the affected one,
    the task's `auto` criteria and the probes the changed files call for (`measure`; a session's own gate
    leaves them to the gate that follows its hand-in: they wait for the GPU). Returns the record;
    `save_record` keeps it with the task. Its `probes` says whether they ran: `run`, `skipped`, `none`."""
    from . import probes  # probes builds its commands with this module's `command_of`

    base = merge_base(worktree, repo.integration)
    files = changed_files(worktree, repo.integration)
    steps = static_checks(office, repo, worktree, files, task, base, agent)
    plan = affected(repo.config["gates"]["affected"], files)
    config = repo.config["gates"]["integration"]["config"]
    measured, built = "none", set()
    if tier != "static" and all(s["ok"] for s in steps):
        steps += run_affected(office, repo, worktree, agent, plan)
        if any(s["name"].startswith("build ") and s["ok"] for s in steps):
            built = set(plan["targets"])
        if task is not None and all(s["ok"] for s in steps):
            steps += run_acceptance(office, worktree, agent, task, Tools(office, repo, worktree, config))
        if all(s["ok"] for s in steps) and probes.wanted(repo, files, risk=(task or {}).get("risk", "normal")):
            measured = "run" if measure else "skipped"
            if measure:
                steps += probes.run_for_change(office, repo, worktree, agent, task, files, built=built)
    return {"task": task["id"] if task else None, "repo": repo.name, "agent": agent, "at": stamp(), "tier": tier,
            "fingerprint": fingerprint(worktree), "base": base, "files": files, "rules": plan["rules"],
            "tools": Tools(office, repo, worktree, config).source, "probes": measured, "built": sorted(built),
            "ok": all(s["ok"] for s in steps), "steps": steps}


def save_record(office: Office, record: dict) -> Path:
    folder = office.task_dir(record["task"]) / "gate"
    folder.mkdir(parents=True, exist_ok=True)
    number = len(list(folder.glob("*.json"))) + 1
    path = folder / f"{number:03d}.json"
    record["file"] = str(path)
    from . import probes  # probes builds its commands with this module's `command_of`

    probes.keep_evidence(record, folder, number)
    write_json(path, record)
    return path


def last_record(office: Office, task_id: str) -> dict | None:
    folder = office.task_dir(task_id) / "gate"
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    return read_json(files[-1]) if files else None


# --------------------------------------------------------------------------------------- integration
def integration_gate(office: Office, repo: Repo, agent: str, worktree: Path, files: list[str],
                     broken: dict[str, str] | None = None, strict: set[str] | None = None,
                     proven: dict[str, str] | None = None) -> tuple[bool, str, list[dict]]:
    """The merged tree's gate. A merge that changes no source runs no build: documents and data do not
    wait for the compiler. `broken`: probes the integration branch did not pass before the merge.
    `strict`: what the merged task has to keep as it is. `proven`: test steps that have passed on this very
    tree (`proven`): they are not run again."""
    rules = repo.config["gates"]
    plan = affected(rules["affected"], files)
    integration = rules["integration"]
    steps = check_commands(office, repo, worktree, agent, files)
    steps += run_python_suites(office, repo, worktree, agent, plan["python"], proven)
    builds = bool(plan["targets"] or plan["optional"])
    if builds and all(s["ok"] for s in steps):
        configured = buildtools.configure(office, worktree, agent, repo=repo.name)
        steps.append(configured)
        if configured["ok"]:
            known = buildtools.targets_of(worktree / "build")
            targets = integration["targets"] + [t for t in integration["optionalTargets"] if t in known]
            built = buildtools.build(office, worktree, agent, targets, integration["config"], repo=repo.name)
            steps.append(built)
            if built["ok"]:
                tools = Tools(office, repo, worktree, integration["config"])
                tests = [{"command": t} for t in integration["tests"]]
                tests += [{"command": t, "optional": True} for t in integration["optionalTests"]]
                steps += run_tests(office, worktree, agent, tests, tools, proven)
                env = buildtools.program_env(office, agent)
                for smoke in integration["smoke"]:
                    if not all(s["ok"] for s in steps):
                        break
                    entry = smoke if isinstance(smoke, dict) else {"run": smoke}
                    command = command_of(entry["run"], office, worktree, agent, tools)
                    log = buildtools.log_path(office, agent, f"smoke {Path(command[0]).stem}")
                    if entry.get("gpu"):
                        began = time.monotonic()
                        code = run_on_gpu(office, agent, command, cwd=worktree, capture=log, timeout=1800, env=env)
                        seconds, output = time.monotonic() - began, log.read_text(encoding="utf-8", errors="replace")
                    else:
                        code, seconds, output = buildtools.run_logged(command, log, worktree, env, timeout=1800)
                    tail = [l for l in output.splitlines() if l.strip()][-6:]
                    steps.append(step(f"smoke {' '.join(entry['run'][1:4])}", code == 0, seconds,
                                      tail if code else "", log))
    if all(s["ok"] for s in steps):
        from . import probes  # probes builds its commands with this module's `command_of`

        steps += probes.run_for_integration(office, repo, worktree, agent, files, built=builds, broken=broken,
                                            strict=strict)
    failed = [s for s in steps if not s["ok"]]
    if not failed:
        return True, "", steps
    first = failed[0]
    reason = f"the merged tree fails `{first['name']}`: " + "; ".join(str(d) for d in first["detail"][:3])
    if first["log"]:
        reason += f" (log: {first['log']})"
    return False, reason, steps
