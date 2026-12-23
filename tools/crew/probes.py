"""Probes: what a change costs and shows, measured, beside what the tests prove.

A test says whether the code does what it should. A probe runs the program and measures it: how long a
frame takes, how much video and process memory it holds, whether the run ended clean (no crash, no lost
device, no validation error, no leak), and whether the picture is still the one the integration branch
renders. A repository names its probes in crew.json (`gates.probes`):

    {"name": "cornell", "when": ["src/**"], "needs": ["aircli"], "gpu": true,
     "run": ["{aircli}", "render", ..., "--report", "{probe}/report.json", "--output", "{probe}/frame.pfm"],
     "report": "{probe}/report.json", "crashes": "out/crashes",
     "sound": [{"path": "passed", "is": true}, {"path": "errors", "empty": true}],
     "measure": [{"name": "gpu frame", "dimension": "performance", "path": "frames.*.gpu.frameMs",
                  "last": 32, "reduce": "median", "unit": "ms", "worse": "higher", "warn": 0.03, "fail": 0.15,
                  "noise": 0.2}],
     "images": [{"name": "frame", "file": "{probe}/frame.pfm",
                 "compare": ["{aircli}", "compare", "{baseline}", "{file}"], "value": "rmse", "warn": 0.001}]}

After a change's tests, the gate runs the probes its files call for and compares every value with the same
probe on the integration branch: the baseline, measured from the integration worktree's own build and
kept by commit. A run that is not sound, or a value past its `fail` limit, fails the gate; a value past
its `warn` limit is flagged, and the reviewer has to answer it. A task that must keep a dimension as it is
(`strict`: a change that should not move the picture) fails on a flag in it. A probe with `"risk": "high"`
runs for high-risk tasks only: the slow checks, kept for the changes that can do most harm.

Both sides of a comparison are measured by the same machine minutes apart: a frame's time moves with what
else runs and with a driver, a device can be lost to another process's memory. So a gate measures the
integration branch as well as the change, and a merge measures the branch before it touches the tree. A
kept baseline serves where the branch cannot be measured: inside a session (`crew probe`), while a merge
holds its worktree, or once the branch has moved on in what the probe watches. Where the integration branch
does not pass a probe itself, the director is told and no change is held to that probe.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
import time
from pathlib import Path

from . import buildtools, gitops, globs, mail, pictures
from .buildtools import step
from .kit import Tools
from .locks import run_on_gpu
from .office import INTEGRATOR, Office, Repo, git_ok, run
from .store import CrewError, FileLock, Unavailable, clear_folder, read_json, stamp, write_json

DIMENSIONS = ("performance", "memory", "picture", "stability")
DEFAULTS = {"about": "", "when": ["**"], "needs": [], "gpu": False, "timeout": 900, "repeat": 1, "report": "",
            "sound": [], "crashes": "", "measure": [], "images": [], "risk": ""}
MEASURE = {"dimension": "performance", "reduce": "median", "last": 0, "unit": "", "scale": 1.0, "worse": "higher",
           "warn": 0.05, "fail": None, "noise": 0.0, "max": None, "min": None, "minus": ""}
IMAGE = {"dimension": "picture", "value": "rmse", "warn": 0.0, "fail": None, "view": "display", "compare": []}
FLAGGED = ("worse", "differs", "missing")  # verdicts a reviewer has to answer
ABSENT = "the integration branch does not report it either: the probe names something that is gone"
PAST = "the integration branch is past this limit itself: not held against this change"
UNMEASURED = ("the integration branch was not measured in this gate, so no time fails it here: a later gate "
              "(after the session, at the merge) measures both sides")
KEPT = 4  # baselines kept for a probe
SEGMENT = r"[^.\[\]]+(?:\[[A-Za-z0-9_]+=[^\]]*\])?"  # a key, or `key[field=value]` (the value may hold dots)
PATH_RE = re.compile(rf"{SEGMENT}(?:\.{SEGMENT})*")
PART_RE = re.compile(SEGMENT)
SEGMENT_RE = re.compile(r"^([^\[\]]+)(?:\[([A-Za-z0-9_]+)=([^\]]*)\])?$")
EXITS = {0xC0000005: "access violation", 0xC00000FD: "stack overflow", 0xC0000374: "heap corruption",
         0xC0000409: "the program stopped itself (abort or a failed check)", 0x80000003: "a breakpoint or an assert",
         0xC000001D: "illegal instruction", 0xC0000094: "integer division by zero",
         0xC0000135: "a library it needs was not found", 0xE06D7363: "a C++ exception nobody caught"}


# --------------------------------------------------------------------------------------- definitions
def definitions(repo: Repo) -> list[dict]:
    """The repository's probes, as its crew.json at the integration head names them."""
    out = []
    for given in repo.config["gates"].get("probes") or []:
        probe = {**DEFAULTS, **given}
        if not probe.get("name") or not probe.get("run"):
            raise CrewError(f"{repo.name}: a probe in crew.json needs a `name` and the command it runs (`run`)")
        probe["measure"] = [{**MEASURE, **measure} for measure in probe["measure"]]
        probe["images"] = [{**IMAGE, **image} for image in probe["images"]]
        for entry in probe["measure"] + probe["images"]:
            if not entry.get("name") or entry["dimension"] not in DIMENSIONS:
                raise CrewError(f"{repo.name}: probe {probe['name']}: every value needs a `name` and a `dimension` "
                                f"of {', '.join(DIMENSIONS)}")
        out.append(probe)
    names = [probe["name"] for probe in out]
    if len(set(names)) != len(names):
        raise CrewError(f"{repo.name}: two probes in crew.json share a name")
    return out


def wanted(repo: Repo, files: list[str], names: list[str] | None = None, risk: str = "normal") -> list[dict]:
    """The probes a change of `files` calls for, or the ones named. A probe with a `risk` runs only for
    tasks of that risk (and when named): the slow ones, kept for the changes that can do most harm."""
    every = definitions(repo)
    if names:
        unknown = [name for name in names if name not in [probe["name"] for probe in every]]
        if unknown:
            raise CrewError(f"no probe {', '.join(unknown)} in {repo.name} (it has: "
                            f"{', '.join(probe['name'] for probe in every) or 'none'})")
        return [probe for probe in every if probe["name"] in names]
    return [probe for probe in every if probe["risk"] in ("", risk)
            and any(globs.match_any(name, probe["when"]) for name in files)]


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def digest(probe: dict) -> str:
    """What a baseline was measured with: another command or another way to read it is another baseline."""
    described = {key: probe[key] for key in ("run", "report", "repeat", "measure", "images")}
    return hashlib.sha256(json.dumps(described, sort_keys=True).encode()).hexdigest()[:8]


# --------------------------------------------------------------------------------------- reading a report
def select(data, path: str) -> list:
    """Every value `path` names in a JSON document: keys joined by dots, `*` for each element of a list (or
    each value of an object), and `name[key=value]` for the elements of a list whose `key` is `value`."""
    if not PATH_RE.fullmatch(path):
        raise CrewError(f"probe path `{path}`: its parts are `name`, `*` or `name[key=value]`, joined by dots")
    found = [data]
    for segment in PART_RE.findall(path):
        name, key, value = SEGMENT_RE.match(segment).groups()
        chosen = []
        for item in found:
            if name == "*":
                children = list(item.values()) if isinstance(item, dict) else list(item) if isinstance(item, list) \
                    else []
            else:
                children = [item[name]] if isinstance(item, dict) and name in item else []
            if key is not None:
                children = [child for group in children for child in (group if isinstance(group, list) else [group])
                            if isinstance(child, dict) and str(child.get(key)) == value]
            chosen += children
        found = chosen
    return found


def numbers(values: list) -> list[float]:
    return [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]


def reduce(values: list[float], how: str) -> float | None:
    if how == "count":
        return float(len(values))
    if not values:
        return None
    if how == "median":
        return float(statistics.median(values))
    if how == "mean":
        return float(statistics.fmean(values))
    if how in ("min", "max", "sum"):
        return float({"min": min, "max": max, "sum": sum}[how](values))
    if how in ("last", "first"):
        return values[-1] if how == "last" else values[0]
    if how == "growth":  # what the frames that count gain from their first to their last: a leak shows here
        return values[-1] - values[0]
    raise CrewError(f"a probe's `reduce` is median, mean, min, max, sum, first, last, growth or count, "
                    f"not '{how}'")


def unsound(probe: dict, report) -> list[str]:
    """What in a run's report says the run cannot be trusted: a failed check, an error, a leak."""
    problems = []
    for rule in probe["sound"]:
        found = select(report, rule["path"])
        if "is" in rule:
            if not found or any(value != rule["is"] for value in found):
                shown = json.dumps(found[0]) if found else "absent"
                problems.append(f"`{rule['path']}` is {shown}, not {json.dumps(rule['is'])}")
        if rule.get("empty"):
            full = [value for value in found if value not in (None, "", [], {}, 0, False)]
            if full:
                problems.append(f"`{rule['path']}` is not empty: {json.dumps(full[0])[:240]}"
                                + (f" (and {len(full) - 1} more)" if len(full) > 1 else ""))
        if rule.get("max") is not None:
            over = [value for value in numbers(found) if value > rule["max"]]
            if over:
                problems.append(f"`{rule['path']}` reaches {max(over):g}, over {rule['max']:g}")
    return problems


def exit_text(code: int) -> str:
    if code == buildtools.TIMED_OUT:
        return "a timeout: it was stopped"
    value = code & 0xFFFFFFFF
    if value in EXITS:
        return f"exit code 0x{value:08X} ({EXITS[value]})"
    return f"exit code {code}" if 0 <= code < 256 else f"exit code 0x{value:08X}"


# --------------------------------------------------------------------------------------- one measurement
def fill(text: str, **values: str) -> str:
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text


def dumps_in(folder: Path | None) -> dict[str, float]:
    if folder is None or not folder.is_dir():
        return {}
    return {path.name: path.stat().st_mtime for path in folder.iterdir() if path.is_file()}


def command_for(office: Office, worktree: Path, agent: str, tools: Tools, parts: list[str], **values: str) -> list[str]:
    from .gates import command_of  # gates runs probes: the two modules name each other

    return command_of([fill(part, **values) for part in parts], office, worktree, agent, tools)


def run_once(office: Office, worktree: Path, agent: str, probe: dict, folder: Path, tools: Tools) -> dict:
    """One run of a probe's command: whether it ended sound, and the report it wrote."""
    if "probes" not in folder.parts or not folder.resolve().is_relative_to(office.root.resolve()):
        raise CrewError(f"{folder}: a probe's folder lies under the team's output folders")
    clear_folder(folder)
    here = folder.as_posix()
    command = command_for(office, worktree, agent, tools, probe["run"], probe=here)
    crashes = worktree / probe["crashes"] if probe["crashes"] else None
    before = dumps_in(crashes)
    log = folder / "run.log"
    began = time.monotonic()
    if probe["gpu"]:
        code = run_on_gpu(office, agent, command, cwd=worktree, capture=log, timeout=probe["timeout"],
                          env=buildtools.program_env(office, agent))
    else:
        code, _, _ = buildtools.run_logged(command, log, worktree, buildtools.program_env(office, agent),
                                           timeout=probe["timeout"])
    problems = []
    if code != 0:
        problems.append(f"the run ended with {exit_text(code)}")
    left = [name for name, written in dumps_in(crashes).items() if before.get(name) != written]
    if left:
        problems.append("it left " + ", ".join((crashes / name).as_posix() for name in sorted(left)[:4])
                        + ": a crash on the CPU or a lost GPU device")
    report = None
    if probe["report"]:
        path = Path(fill(probe["report"], probe=here))
        try:
            report = read_json(path)
        except CrewError as error:
            problems.append(f"its report cannot be read: {error}")
        else:
            if report is None:
                problems.append(f"it wrote no report ({path.name})")
            else:
                problems += unsound(probe, report)
    return {"exit": code, "seconds": time.monotonic() - began, "problems": problems, "report": report,
            "log": str(log)}


def across(values: list[float], worse: str) -> float | None:
    """One value from several runs: the best one where higher or lower is worse (what the code can do when
    nothing else disturbs the machine), the median otherwise."""
    if not values:
        return None
    return min(values) if worse == "higher" else max(values) if worse == "lower" else float(statistics.median(values))


def measure(office: Office, worktree: Path, agent: str, probe: dict, folder: Path, tools: Tools) -> dict:
    """Runs a probe (`repeat` times) and reads its values. The last run's files stay in `folder`."""
    runs = []
    for _ in range(max(1, int(probe["repeat"]))):
        runs.append(run_once(office, worktree, agent, probe, folder, tools))
        if runs[-1]["problems"]:
            break  # a run that is not sound is not repeated: its values would not count
    problems = runs[-1]["problems"]
    values: dict[str, float | None] = {}
    if not problems:
        for entry in probe["measure"]:
            each = []
            for one in runs:
                found = numbers(select(one["report"], entry["path"])) if one["report"] is not None else []
                if entry["minus"] and found:  # frame by frame: a frame's time less what it waited, say
                    less = numbers(select(one["report"], entry["minus"]))
                    found = [a - b for a, b in zip(found, less)] if len(less) == len(found) else []
                value = reduce(found[-entry["last"]:] if entry["last"] else found, entry["reduce"])
                if value is not None:
                    each.append(value * entry["scale"])
            values[entry["name"]] = across(each, entry["worse"])
    files = {}
    for image in probe["images"]:
        path = Path(fill(image["file"], probe=folder.as_posix()))
        if path.is_file():
            files[image["name"]] = str(path)
        elif not problems:
            problems = problems + [f"it wrote no {path.name}"]
    return {"name": probe["name"], "sound": not problems, "problems": problems, "values": values, "files": files,
            "seconds": round(sum(one["seconds"] for one in runs), 1), "log": runs[-1]["log"],
            "folder": str(folder), "at": stamp()}


# --------------------------------------------------------------------------------------- baselines
def baseline_root(office: Office, repo: Repo, probe: dict) -> Path:
    return office.dir / "baselines" / repo.name / safe(probe["name"])


def stored(office: Office, repo: Repo, probe: dict) -> list[dict]:
    """The baselines kept for a probe as it is defined now, newest first."""
    root = baseline_root(office, repo, probe)
    entries = [read_json(path / "baseline.json") for path in root.iterdir() if path.is_dir()] \
        if root.is_dir() else []
    mine = [entry for entry in entries if entry and entry.get("digest") == digest(probe)]
    return sorted(mine, key=kept_order, reverse=True)


def kept_order(entry: dict) -> tuple[str, int]:
    """When a baseline was kept. Stamps keep seconds, and a merge can measure the integration branch and the
    merged tree within one: the nanoseconds of keeping it tell them apart."""
    return entry.get("at", ""), entry.get("kept", 0)


_LAST_KEPT = 0


def kept_now() -> int:
    """Nanoseconds, rising within a process: this Windows clock moves in steps of 15.6 ms."""
    global _LAST_KEPT
    _LAST_KEPT = max(time.time_ns(), _LAST_KEPT + 1)
    return _LAST_KEPT


def keep_baseline(office: Office, repo: Repo, probe: dict, commit: str, result: dict) -> dict:
    """Keeps a sound measurement as the baseline of `commit`, with its images, and drops the oldest."""
    root = baseline_root(office, repo, probe)
    folder = clear_folder(root / f"{commit[:12]}-{digest(probe)}")
    files = {}
    for name, path in result["files"].items():
        target = folder / Path(path).name
        shutil.copyfile(path, target)
        files[name] = str(target)
    entry = {"probe": probe["name"], "digest": digest(probe), "commit": commit, "at": stamp(),
             "kept": kept_now(), "values": result["values"], "files": files, "folder": str(folder)}
    write_json(folder / "baseline.json", entry)
    every = sorted((path for path in root.iterdir() if (path / "baseline.json").is_file()),
                   key=lambda path: kept_order(read_json(path / "baseline.json") or {}), reverse=True)
    for old in every[KEPT:]:
        shutil.rmtree(old, ignore_errors=True)
    return entry


def watched_change(repo: Repo, probe: dict, old: str, new: str) -> bool:
    """Whether anything the probe watches differs between two commits."""
    if old == new:
        return False
    # Without rename detection: a file moved out of what the probe watches is a change of what it watches.
    listed = run(["git", "diff", "--name-only", "--no-renames", "-z", old, new], cwd=repo.worktree, check=False)
    if listed.returncode != 0:
        return True
    return any(name and globs.match_any(name, probe["when"]) for name in listed.stdout.split("\0"))


def find_baseline(office: Office, repo: Repo, probe: dict, commit: str) -> dict | None:
    """The newest kept baseline that describes `commit`: measured at it, or at an ancestor of it since
    which nothing the probe watches has changed."""
    for entry in stored(office, repo, probe):
        if entry["commit"] == commit:
            return entry
        if git_ok("merge-base", "--is-ancestor", entry["commit"], commit, cwd=repo.worktree) \
                and not watched_change(repo, probe, entry["commit"], commit):
            return entry
    return None


class Unsound(CrewError):
    """The integration branch itself does not pass a probe: no change can be held to it."""


def measure_head(office: Office, repo: Repo, probe: dict) -> dict:
    """Measures a probe on the integration branch's head, from the integration worktree's own build, and
    keeps it. The caller holds the merge lock: nothing else moves that tree meanwhile."""
    worktree = repo.worktree
    if gitops.current_branch(worktree) != repo.integration or gitops.is_dirty(worktree):
        raise CrewError(f"no baseline: {worktree} is not a clean checkout of {repo.integration}")
    commit = gitops.head(worktree)
    config = repo.config["gates"]["integration"]["config"]
    if probe["needs"]:
        configured = buildtools.configure(office, worktree, INTEGRATOR, repo=repo.name)
        built = buildtools.build(office, worktree, INTEGRATOR, probe["needs"], config, repo=repo.name) \
            if configured["ok"] else configured
        if not built["ok"]:
            raise CrewError(f"no baseline: {repo.integration} does not build "
                            f"({'; '.join(str(line) for line in built['detail'][:3])})")
    folder = office.out_dir(INTEGRATOR) / "probes" / "baseline" / safe(probe["name"])
    result = measure(office, worktree, INTEGRATOR, probe, folder, Tools(office, repo, worktree, config))
    where = f"{repo.integration} of {repo.name} at {commit[:10]}"
    if not result["sound"]:
        why = "; ".join(result["problems"][:3])
        if once(office, repo, probe, f"unsound-{commit[:12]}", why):
            office.event("probe.unsound", repo=repo.name, probe=probe["name"], commit=commit, why=why)
            mail.send(office, INTEGRATOR, "director",
                      f"{where} does not pass probe `{probe['name']}` itself: {why} (log: {result['log']}). "
                      f"Until it does, no change is held to that probe.")
        raise Unsound(f"{repo.integration} at {commit[:10]} does not pass probe `{probe['name']}` itself: {why}")
    amiss = beyond(probe, result)
    if amiss and once(office, repo, probe, f"limits-{commit[:12]}", "; ".join(amiss)):
        office.event("probe.limits", repo=repo.name, probe=probe["name"], commit=commit, why=amiss)
        mail.send(office, INTEGRATOR, "director",
                  f"{where}, probe `{probe['name']}`: {'; '.join(amiss)}. No change is held to these until the "
                  f"branch, or the probe's definition in crew.json, is mended.")
    office.event("probe.baseline", repo=repo.name, probe=probe["name"], commit=commit, seconds=result["seconds"])
    return keep_baseline(office, repo, probe, commit, result)


def once(office: Office, repo: Repo, probe: dict, name: str, why: str) -> bool:
    """Whether this is the first time: the director hears a thing once a commit, however many gates meet it."""
    told = baseline_root(office, repo, probe) / name
    if told.exists():
        return False
    told.parent.mkdir(parents=True, exist_ok=True)
    told.write_text(f"{stamp()} {why}\n", encoding="utf-8")
    return True


def beyond(probe: dict, result: dict) -> list[str]:
    """What a measurement of the integration branch itself lacks or exceeds: values a change cannot be held to."""
    amiss = []
    for entry in probe["measure"]:
        value = result["values"].get(entry["name"])
        if value is None:
            amiss.append(f"`{entry['name']}` is not in the report ({entry['path']})")
        elif outside(entry, value):
            limit = f"max {entry['max']:g}" if entry["max"] is not None and value > entry["max"] \
                else f"min {entry['min']:g}"
            amiss.append(f"`{entry['name']}` is {number(value, entry['unit'])}, outside its limit ({limit})")
    return amiss


def measure_baseline(office: Office, repo: Repo, probe: dict, wait: float = 2400.0) -> dict:
    """`measure_head` when no merge moves the integration worktree; a merge that runs is waited for."""
    lock = FileLock(office.dir / "locks" / "merge.lock")
    if not lock.acquire(wait, poll=2.0):
        raise Unavailable(f"no baseline: a merge has held {repo.worktree} for {wait / 60:.0f} minutes")
    try:
        return measure_head(office, repo, probe)
    finally:
        lock.release()


def compares(probe: dict) -> bool:
    """Whether a probe has anything a baseline is needed for (one that only asks for a sound run has not)."""
    return bool(probe["measure"] or probe["images"])


def may_measure(agent: str) -> bool:
    """A session's sandbox cannot build in the integration worktree: inside its own session an agent takes
    the baseline that is kept, measured by the harness before the session (`ensure_baselines`). The
    harness measures, whoever started it: a session's variable it inherited names another agent."""
    return os.environ.get("AIR_CREW_SESSION") != agent


def baseline_for(office: Office, repo: Repo, probe: dict, base: str, again: bool = False,
                 agent: str = "") -> tuple[dict | None, str, bool]:
    """What a tree that started from commit `base` is compared with, a note where that is not `base`'s own
    baseline as the machine measures it now, and whether it was measured for this call. The integration
    branch is measured now wherever its head still stands for `base`; a merge that holds its worktree is
    waited for a minute, or as long as it takes where nothing is kept or the result is doubted (`again`).
    Raises `Unsound` when the integration branch does not pass the probe."""
    head = repo.head()
    kept = find_baseline(office, repo, probe, base)
    own = kept is not None  # it describes `base` itself
    if kept is None:
        kept = find_baseline(office, repo, probe, head)
    stands = not own or base == head or not watched_change(repo, probe, base, head)
    note = ""
    if may_measure(agent) and (kept is None or stands):
        try:
            entry = measure_baseline(office, repo, probe, 2400.0 if kept is None or again else 60.0)
            if not own or not watched_change(repo, probe, base, entry["commit"]):
                return entry, describes(repo, probe, base, entry), True
        except Unsound:
            raise
        except CrewError as error:
            if kept is None:
                return None, f"{error}: the values are not compared", False
            note = f"{repo.integration} was not measured for this gate ({error})"
    if kept is None:
        return None, (f"no baseline of {repo.integration} is kept for this probe yet: the values are not "
                      f"compared"), False
    parts = (note.rstrip("; "), describes(repo, probe, base, kept))
    return kept, "; ".join(part for part in parts if part), False


def describes(repo: Repo, probe: dict, base: str, entry: dict) -> str:
    """Empty where a baseline stands for `base`; what lies between them otherwise."""
    if entry["commit"] == base or not watched_change(repo, probe, base, entry["commit"]):
        return ""
    return (f"compared with {repo.integration} at {entry['commit'][:10]}; the branch started from {base[:10]}, "
            f"and what this probe watches changed in between")


def ensure_baselines(office: Office, repo: Repo, paths: list[str]) -> list[str]:
    """Before a session: the baselines of the probes a task's paths call for, measured where none is kept,
    so that the session's own `crew probe` has something to compare with."""
    notes = []
    head = repo.head()
    for probe in definitions(repo):
        if not compares(probe) or not globs.first_overlap(paths, probe["when"]) \
                or find_baseline(office, repo, probe, head):
            continue
        try:
            entry = measure_baseline(office, repo, probe)
            notes.append(f"baseline of probe {probe['name']} measured at {entry['commit'][:10]}")
        except CrewError as error:
            notes.append(f"probe {probe['name']}: {error}")
    return notes


# --------------------------------------------------------------------------------------- judging
def outside(entry: dict, value: float) -> bool:
    return (entry["max"] is not None and value > entry["max"]) or (entry["min"] is not None and value < entry["min"])


def judge(entry: dict, value: float | None, base: float | None, known: bool = False) -> tuple[str, float | None]:
    """A value against the baseline's: `same`, `better`, `worse` (past `warn`), `fail` (past `fail`, or
    outside `max` / `min` where the baseline is inside), `new` (nothing to compare with), `missing` (the
    report does not hold it), `absent` (neither does the baseline's: `known` says there is one)."""
    if value is None:
        return ("absent" if known and base is None else "missing"), None
    if outside(entry, value) and (base is None or not outside(entry, base)):
        return "fail", None if base is None else ((value - base) / abs(base) if base else None)
    if base is None:
        return "new", None
    change = value - base
    if abs(change) <= entry["noise"]:
        return "same", (change / abs(base)) if base else 0.0
    delta = change / abs(base) if base else math.copysign(math.inf, change)
    signed = delta if entry["worse"] == "higher" else -delta if entry["worse"] == "lower" else abs(delta)
    if entry["fail"] is not None and signed > entry["fail"]:
        return "fail", delta
    if signed > entry["warn"]:
        return "worse", delta
    if entry["worse"] != "different" and -signed > entry["warn"]:
        return "better", delta
    return "same", delta


def json_in(text: str) -> dict:
    """The JSON object a tool printed among other lines."""
    body = text.split("\n", 1)[1] if text.startswith("$ ") and "\n" in text else text
    try:
        return json.loads(body[body.index("{"):body.rindex("}") + 1])
    except ValueError:
        return {}


def compare_image(office: Office, worktree: Path, agent: str, tools: Tools, image: dict, now: str,
                  baseline: str | None, folder: Path) -> dict:
    """A probe's image against the baseline's, through the repository's own comparison, and a sheet of
    both that a reviewer can open."""
    row = {"kind": "image", "name": image["name"], "dimension": image["dimension"], "unit": image["value"],
           "value": None, "base": None, "delta": None, "verdict": "new", "note": "", "sheet": ""}
    try:
        row["sheet"] = str(pictures.single(Path(now), folder / f"{safe(image['name'])}.png", image["view"]))
    except (CrewError, OSError, ValueError) as error:
        row["note"] = f"no picture of it could be made ({error})"
    if baseline is None or not Path(baseline).is_file() or not image["compare"]:
        return row
    command = command_for(office, worktree, agent, tools, image["compare"], baseline=Path(baseline).as_posix(),
                          file=Path(now).as_posix(), probe=folder.as_posix())
    _, _, output = buildtools.run_logged(command, folder / f"compare-{safe(image['name'])}.log", worktree, timeout=900)
    found = json_in(output).get(image["value"])
    if not isinstance(found, (int, float)) or isinstance(found, bool):
        row.update(verdict="missing", note=f"the comparison printed no `{image['value']}`")
        return row
    row["value"] = float(found)
    if image["fail"] is not None and found > image["fail"]:
        row["verdict"] = "fail"
    else:
        row["verdict"] = "differs" if found > image["warn"] else "same"
    if row["verdict"] != "same":
        try:
            row["sheet"] = str(pictures.sheet(Path(baseline), Path(now), folder / f"{safe(image['name'])}-sheet.png",
                                              image["view"]))
            row["note"] = "the sheet shows the baseline's frame, this one and their difference times 8"
        except (CrewError, OSError, ValueError) as error:
            row["note"] = f"no sheet of the two could be made ({error})"
    return row


def compare(office: Office, worktree: Path, agent: str, tools: Tools, probe: dict, result: dict,
            baseline: dict | None) -> list[dict]:
    """A measurement's values and images, each with the baseline's and a verdict."""
    rows = []
    for entry in probe["measure"]:
        value = result["values"].get(entry["name"])
        base = (baseline or {}).get("values", {}).get(entry["name"])
        verdict, delta = judge(entry, value, base, baseline is not None)
        note = ABSENT if verdict == "absent" else PAST if value is not None and outside(entry, value) \
            and verdict != "fail" else ""
        rows.append({"kind": "value", "name": entry["name"], "dimension": entry["dimension"], "unit": entry["unit"],
                     "value": value, "base": base, "delta": delta, "verdict": verdict, "note": note, "sheet": ""})
    for image in probe["images"]:
        now = result["files"].get(image["name"])
        if now:
            rows.append(compare_image(office, worktree, agent, tools, image, now,
                                      (baseline or {}).get("files", {}).get(image["name"]), Path(result["folder"])))
    return rows


def number(value: float | None, unit: str) -> str:
    if value is None:
        return "-"
    text = f"{value:.4g}" if abs(value) < 100000 else f"{value:,.0f}"
    return f"{text} {unit}".strip()


def describe(row: dict) -> str:
    if row["kind"] == "image":
        text = f"{row['name']}: {row['unit']} {number(row['value'], '')} against the baseline's picture"
    else:
        text = f"{row['name']}: {number(row['value'], row['unit'])}"
        if row["base"] is not None:
            text += f", baseline {number(row['base'], row['unit'])}"
        if row["delta"] is not None and math.isfinite(row["delta"]):
            text += f" ({row['delta'] * 100:+.1f}%)"
    text += f": {row['verdict']}"
    if row["sheet"] and row["verdict"] != "same":
        text += f" (look at {Path(row['sheet']).as_posix()})"
    return text


def as_step(probe: dict, result: dict, rows: list[dict], baseline: dict | None, note: str, strict: set[str],
            seconds: float, broken: str = "", fresh: bool = True) -> dict:
    """A probe's outcome as a step of the gate: it fails on a run that is not sound, on a value past its
    hard limit, and on a flag in a dimension the task has to keep as it is. `broken`: the integration
    branch does not pass the probe either, measured now: then this run's faults are told, not held
    against the change. `fresh`: the baseline was measured in this gate; against an older one a time
    is flagged and fails nothing, because what else the machine ran then is not known."""
    hard = [] if broken else list(result["problems"])
    flagged = [f"not sound: {problem}" for problem in result["problems"]] if broken else []
    loose = False
    for row in rows:
        against = row["verdict"] == "fail" or (row["verdict"] in FLAGGED and row["dimension"] in strict)
        if against and not fresh and row["dimension"] == "performance":
            flagged.append(describe(row))
            loose = True
        elif row["verdict"] == "fail":
            hard.append(describe(row))
        elif row["verdict"] in FLAGGED and row["dimension"] in strict:
            hard.append(describe(row) + f" (this task keeps the {row['dimension']} as it is)")
        elif row["verdict"] in FLAGGED:
            flagged.append(describe(row))
    parts = (broken and f"{broken}: not held against this change", note, UNMEASURED if loose else "")
    note = "; ".join(part for part in parts if part)
    detail = hard + flagged + ([note] if note and (hard or flagged or broken) else [])
    item = step(f"probe {probe['name']}", not hard, seconds, detail, Path(result["log"]))
    item["always"] = bool(flagged or broken) and not hard
    flags = sorted({row["dimension"] for row in rows if row["verdict"] in FLAGGED + ("fail",)}
                   | ({"stability"} if not result["sound"] else set()))
    item["probe"] = {"name": probe["name"], "about": probe["about"], "sound": result["sound"],
                     "problems": result["problems"], "rows": rows, "flags": flags, "note": note,
                     "baseline": {"commit": baseline["commit"], "at": baseline["at"]} if baseline else None,
                     "values": result["values"], "files": result["files"], "folder": result["folder"],
                     "log": result["log"], "at": result["at"]}
    return item


# --------------------------------------------------------------------------------------- where probes run
def run_for_change(office: Office, repo: Repo, worktree: Path, agent: str, task: dict | None, files: list[str],
                   names: list[str] | None = None, built: set[str] | None = None) -> list[dict]:
    """The probes a change calls for (or the named ones), in its own worktree, each against the baseline of
    the commit the branch started from. `built`: targets this gate has just built."""
    chosen = wanted(repo, files, names, (task or {}).get("risk", "normal"))
    if not chosen:
        return []
    config = repo.config["gates"]["integration"]["config"]
    base = gitops.merge_base(worktree, repo.integration)
    strict = set((task or {}).get("strict") or [])
    steps = []
    for probe in chosen:
        began = time.monotonic()
        try:
            needed = [target for target in probe["needs"] if target not in (built or set())]
            if needed:
                configured = buildtools.configure(office, worktree, agent, repo=repo.name)
                made = buildtools.build(office, worktree, agent, needed, config, repo=repo.name) \
                    if configured["ok"] else configured
                if not made["ok"]:
                    steps.append(step(f"probe {probe['name']}", False, time.monotonic() - began,
                                      ["what it runs does not build"] + [str(line) for line in made["detail"][:6]],
                                      Path(made["log"]) if made.get("log") else None))
                    continue
            tools = Tools(office, repo, worktree, config)
            folder = office.out_dir(agent) / "probes" / safe(task["id"] if task else worktree.name) \
                / safe(probe["name"])
            result = measure(office, worktree, agent, probe, folder, tools)
            baseline, note, broken, rows, fresh = judged(office, repo, worktree, agent, tools, probe, result, base)
        except Unavailable:
            raise  # the machine did not give the GPU or a build slot: nothing to hold against the change
        except CrewError as error:
            steps.append(step(f"probe {probe['name']}", False, time.monotonic() - began, str(error)))
            continue
        steps.append(as_step(probe, result, rows, baseline, note, strict, time.monotonic() - began, broken, fresh))
    return steps


def judged(office: Office, repo: Repo, worktree: Path, agent: str, tools: Tools, probe: dict, result: dict,
           base: str) -> tuple[dict | None, str, str, list[dict], bool]:
    """A change's measurement against its baseline: (baseline, note, broken, rows, fresh). What speaks
    against the change (a run that is not sound, a value that fails or is flagged) has to hold against
    the integration branch measured now, by the same machine in the same state: where only a kept baseline
    was at hand, the branch is waited for and measured before the verdict stands. `broken`: the
    integration branch does not pass the probe itself. `fresh`: the baseline was measured in this call
    (it cannot be once the branch has moved on in what the probe watches)."""
    def rows_for(entry: dict | None) -> list[dict]:
        return compare(office, worktree, agent, tools, probe, result, entry) if result["sound"] else []

    def doubted(rows: list[dict]) -> bool:
        return not result["sound"] or any(row["verdict"] in FLAGGED + ("fail",) for row in rows)

    if result["sound"] and not compares(probe):
        return None, "", "", [], True  # it only asks for a sound run, and this one is
    try:
        baseline, note, measured = baseline_for(office, repo, probe, base, agent=agent)
        rows = rows_for(baseline)
        if doubted(rows) and not measured and may_measure(agent):
            baseline, note, measured = baseline_for(office, repo, probe, base, again=True, agent=agent)
            rows = rows_for(baseline)
        if not result["sound"] and not measured and may_measure(agent):
            # Whether a run ends well does not depend on which commit it is compared with: the branch as it
            # is now tells whether this machine, at this moment, runs the probe at all.
            try:
                measure_baseline(office, repo, probe)
            except Unsound:
                raise
            except CrewError as error:  # it stands against the change, and the reader knows what was not seen
                unseen = f"{repo.integration} could not be run beside it ({error})"
                note = "; ".join(part for part in (note, unseen) if part)
    except Unsound as error:
        return None, "", str(error), rows_for(None), True
    return baseline, note, "", rows, measured


def before_merge(office: Office, repo: Repo, files: list[str], say=print) -> dict[str, str]:
    """Before a merge touches the integration worktree (its caller holds the merge lock): the probes the
    merge will run, measured on the tree as it is, so that the merged tree is compared with the same
    machine minutes earlier and not with another day's. Returns the probes the integration branch does
    not pass itself, with the reason: the merge is not held to those."""
    broken: dict[str, str] = {}
    for probe in wanted(repo, files):
        try:
            entry = measure_head(office, repo, probe)
            say(f"baseline of probe {probe['name']} measured at {entry['commit'][:10]}")
        except Unavailable:
            raise  # the machine did not give the GPU or a build slot: the merge is tried again later
        except CrewError as error:  # the branch is not sound under it, or does not build what it runs
            broken[probe["name"]] = str(error)
            say(f"probe {probe['name']}: {error}")
            head = repo.head()
            if not isinstance(error, Unsound) and once(office, repo, probe, f"unrun-{head[:12]}", str(error)):
                mail.send(office, INTEGRATOR, "director",
                          f"{repo.integration} of {repo.name} at {head[:10]}: probe `{probe['name']}` could not "
                          f"be run on it ({error}). Merges are not held to that probe until it can.")
    return broken


def run_for_integration(office: Office, repo: Repo, worktree: Path, agent: str, files: list[str],
                        built: bool = False, broken: dict[str, str] | None = None,
                        strict: set[str] | None = None) -> list[dict]:
    """On a merged tree that is not committed yet: the probes the merge's files call for, against the
    baseline of the head the merge started from. `adopt` keeps what was measured as the new head's.
    `built`: the gate has just built every target of the tree. `broken`: probes the integration branch
    did not pass before the merge (`before_merge`): they are not run. `strict`: what the merged task has
    to keep as it is."""
    before = gitops.head(worktree)
    config = repo.config["gates"]["integration"]["config"]
    steps = []
    for probe in wanted(repo, files):
        began = time.monotonic()
        if probe["name"] in (broken or {}):
            item = step(f"probe {probe['name']}", True, 0.0,
                        [f"not run: {broken[probe['name']]}: the merge is not held to it"])
            item["always"] = True
            steps.append(item)
            continue
        try:
            if probe["needs"] and not built:
                configured = buildtools.configure(office, worktree, agent, repo=repo.name)
                made = buildtools.build(office, worktree, agent, probe["needs"], config, repo=repo.name) \
                    if configured["ok"] else configured
                if not made["ok"]:
                    steps.append(step(f"probe {probe['name']}", False, time.monotonic() - began,
                                      ["what it runs does not build"] + [str(line) for line in made["detail"][:6]],
                                      Path(made["log"]) if made.get("log") else None))
                    continue
            tools = Tools(office, repo, worktree, config)
            folder = office.out_dir(agent) / "probes" / "merge" / safe(probe["name"])
            result = measure(office, worktree, agent, probe, folder, tools)
            baseline = find_baseline(office, repo, probe, before) if result["sound"] else None
            rows = compare(office, worktree, agent, tools, probe, result, baseline) if result["sound"] else []
        except Unavailable:
            raise
        except CrewError as error:
            steps.append(step(f"probe {probe['name']}", False, time.monotonic() - began, str(error)))
            continue
        steps.append(as_step(probe, result, rows, baseline, "", strict or set(), time.monotonic() - began))
    return steps


def adopt(office: Office, repo: Repo, commit: str, steps: list[dict]) -> list[str]:
    """After a merge is committed: what its gate measured on the merged tree is that commit's baseline."""
    known = {probe["name"]: probe for probe in definitions(repo)}
    kept = []
    for item in steps:
        data = item.get("probe")
        if data and data["sound"] and data["name"] in known:
            keep_baseline(office, repo, known[data["name"]], commit, data)
            kept.append(data["name"])
    return kept


# --------------------------------------------------------------------------------------- telling
def evidence(steps: list[dict]) -> list[dict]:
    return [item["probe"] for item in steps if item.get("probe")]


def keep_evidence(record: dict, folder: Path, number: int) -> None:
    """Puts the pictures a reviewer has to look at beside the gate's record: in the office, which every
    agent's sandbox may read, and where no later run writes over them."""
    for data in evidence(record["steps"]):
        for row in data["rows"]:
            if row["sheet"] and row["verdict"] != "same" and Path(row["sheet"]).is_file():
                target = folder / f"{number:03d}-{safe(data['name'])}-{Path(row['sheet']).name}"
                shutil.copyfile(row["sheet"], target)
                row["sheet"] = str(target)


def flags(steps: list[dict]) -> list[str]:
    """The dimensions in which a gate's probes found something a reviewer has to answer."""
    return sorted({flag for data in evidence(steps) for flag in data["flags"]})


def table(steps: list[dict]) -> list[str]:
    """A gate's probes as lines an agent reads: one table a probe, the flagged rows marked."""
    lines = []
    for data in evidence(steps):
        compared = (f"against {data['baseline']['commit'][:10]} as measured at "
                    f"{data['baseline']['at'][:16].replace('T', ' ')}") if data["baseline"] \
            else "nothing to compare with"
        state = "the run was sound" if data["sound"] else "THE RUN WAS NOT SOUND: " + "; ".join(data["problems"])
        lines.append(f"- probe `{data['name']}`" + (f" ({data['about']})" if data["about"] else "")
                     + f": {state}; {compared}. Its files: {Path(data['folder']).as_posix()}")
        if data["note"]:
            lines.append(f"  {data['note']}")
        if data["rows"]:
            lines += ["  | value | dimension | now | baseline | change | verdict |", "  |---|---|---|---|---|---|"]
        for row in data["rows"]:
            change = f"{row['delta'] * 100:+.1f}%" if row["delta"] is not None and math.isfinite(row["delta"]) \
                else "-"
            verdict = row["verdict"].upper() if row["verdict"] in FLAGGED + ("fail",) else row["verdict"]
            now = f"{row['unit']} {number(row['value'], '')}" if row["kind"] == "image" \
                else number(row["value"], row["unit"])
            base = "its picture" if row["kind"] == "image" else number(row["base"], row["unit"])
            lines.append(f"  | {row['name']} | {row['dimension']} | {now} | {base} | {change} | {verdict} |")
        for row in data["rows"]:
            if row["sheet"] and row["verdict"] != "same":
                lines.append(f"  picture of `{row['name']}`: {Path(row['sheet']).as_posix()}"
                             + (f" ({row['note']})" if row["note"] else ""))
            elif row["note"]:
                lines.append(f"  {row['name']}: {row['note']}")
    return lines
