"""The board: tasks, who holds them, and the only ways their state may change.

    draft -> ready -> doing -> delivered -> approved -> merged     (draft or ready -> merged: done outside the crew)
                        |          |            |
                        v          v            v
                     blocked    changes <-------+        (changes -> doing when its author takes it up again)

A task that takes more than the crew allows one (sessions, tokens, returns by reviews) is parked: blocked,
with the reason, until the director answers it (`stuck`, `park`).

Reviews weigh what they find. A finding (`F1`) returns the task; a note (`N1`) does not. The whole change is
read once by as many reviewers as the task's risk asks for (`readers`); a delivery that answers findings is
judged by its answers alone (`scope`), so that a fix of ten lines does not cost another reading of a thousand.

A task belongs to one repository and owns path patterns in it. While it is active (doing, delivered,
changes, approved) no other task that could touch the same files starts: collisions are prevented at the
claim, not found at the merge. Work that spans repositories is one task in each, joined by `deps`.
Functions that change the office are called with its lock held (`with office.change():`).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from . import globs
from .office import Office, run
from .store import CrewError, expired, later, parse_stamp, read_json, read_text, stamp, write_json, write_text

STATUSES = ("draft", "ready", "doing", "delivered", "changes", "approved", "merged", "blocked", "cancelled")
ACTIVE = ("doing", "delivered", "changes", "approved", "blocked")  # a branch exists: the paths are held
CLOSED = ("merged", "cancelled")
KINDS = ("feature", "bug", "content", "chore", "research")
RISKS = ("low", "normal", "high")
ID_RE = re.compile(r"^([A-Z]+)-(\d+)$")
ACCEPT_KINDS = ("auto", "review", "human")
STRICT = ("performance", "memory", "picture")  # what a probe measures and a task may have to keep as it is
EFFORTS = ("low", "medium", "high", "xhigh", "max")
DIFFICULTIES = ("easy", "medium", "hard")  # which model a task needs (models.py)
READERS = (1, 2)  # how many reviewers read a task's whole change
MANY_CRITERIA, LONG_BRIEF = 6, 6000  # beyond these a new task is told to be heavy
EVIDENCE_BYTES = 64 << 20  # what a task's folder takes of evidence
COMMON_WORDS = frozenset("about after again also before does down each from have into keep keeps like made make makes more "
                         "most must need needs never only other over same some still than that them then there they this "
                         "under until what when where which while with without".split())


def sort_key(task_id: str):
    match = ID_RE.match(task_id)
    return (match[1], int(match[2])) if match else (task_id, 0)


# --------------------------------------------------------------------------------------- storage
def load(office: Office, task_id: str) -> dict:
    task = read_json(office.task_dir(task_id) / "task.json")
    if task is None:
        raise CrewError(f"no task {task_id}")
    return task


def save(office: Office, task: dict) -> None:
    task["updated"] = stamp()
    write_json(office.task_dir(task["id"]) / "task.json", task)


def all_tasks(office: Office) -> list[dict]:
    if not office.tasks_dir.is_dir():
        return []
    tasks = [read_json(path / "task.json") for path in office.tasks_dir.iterdir() if (path / "task.json").exists()]
    return sorted((t for t in tasks if t), key=lambda t: sort_key(t["id"]))


def brief_of(office: Office, task_id: str) -> str:
    return read_text(office.task_dir(task_id) / "brief.md", "")


# --------------------------------------------------------------------------------------- evidence
def evidence_dir(office: Office, task_id: str) -> Path:
    """Pictures, logs and scripts that show what a task is about. They lie with the task: worktrees go and output
    folders are cleared, often long before somebody takes a draft up."""
    return office.task_dir(task_id) / "evidence"


def evidence_of(office: Office, task_id: str) -> list[Path]:
    folder = evidence_dir(office, task_id)
    return sorted(path for path in folder.iterdir() if path.is_file()) if folder.is_dir() else []


def check_evidence(files: list[str] | None, kept: list[Path] | None = None) -> list[Path]:
    """The files to keep with a task, beside those it has; one of the same name takes the place of the old."""
    paths = [Path(name) for name in files or []]
    for path in paths:
        if not path.is_file():
            raise CrewError(f"{path}: no such file (evidence is files: a picture, a log, a script that shows it)")
    names = [path.name.casefold() for path in paths]
    twice = next((path.name for path in paths if names.count(path.name.casefold()) > 1), None)
    if twice:
        raise CrewError(f"two files of evidence are called {twice}: give each its own name")
    size = sum(path.stat().st_size for path in [*paths, *(p for p in kept or [] if p.name.casefold() not in names)])
    if paths and size > EVIDENCE_BYTES:
        raise CrewError(f"{size / 1048576:.0f} MiB of evidence: a task keeps {EVIDENCE_BYTES >> 20}. Choose what shows it, "
                        f"and say in the brief how to make the rest")
    return paths


def keep_evidence(office: Office, task_id: str, paths: list[Path]) -> None:
    for path in paths:
        target = evidence_dir(office, task_id) / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.exists() and target.samefile(path)):  # not where it lies already
            shutil.copyfile(path, target)


def alike(office: Office, task: dict) -> list[dict]:
    """Open tasks of its repository whose titles share two words that matter, the most alike first: it may be on the
    board already."""

    def words(title: str) -> set[str]:
        return set(re.findall(r"\w{4,}", title.casefold())) - COMMON_WORDS

    mine = words(task["title"])
    shared = [(len(mine & words(other["title"])), other) for other in all_tasks(office)
              if other["id"] != task["id"] and other["repo"] == task["repo"] and other["status"] not in CLOSED]
    return [other for count, other in sorted(shared, key=lambda pair: -pair[0]) if count > 1]


# --------------------------------------------------------------------------------------- creation
def parse_accept(items: list) -> list[dict]:
    """Acceptance criteria as dictionaries, or as text: `auto: COMMAND :: what it proves`,
    `human: what a person judges`, anything else a criterion the reviewer checks."""
    out = []
    for index, item in enumerate(items, 1):
        if isinstance(item, str):
            kind, _, rest = item.partition(":")
            if kind.strip() in ("auto", "human", "review") and rest.strip():
                text = rest.strip()
                item = {"kind": kind.strip(), "text": text}
                if item["kind"] == "auto":
                    command, _, why = text.partition("::")
                    item = {"kind": "auto", "run": command.strip(), "text": why.strip() or command.strip()}
            else:
                item = {"kind": "review", "text": item.strip()}
        item = dict(item)
        item.setdefault("kind", "review")
        item["id"] = item.get("id") or f"A{index}"
        if item["kind"] not in ACCEPT_KINDS or not item.get("text"):
            raise CrewError(f"acceptance {item['id']}: needs a text and a kind of {', '.join(ACCEPT_KINDS)}")
        if item["kind"] == "auto" and not item.get("run"):
            raise CrewError(f"acceptance {item['id']}: an auto criterion needs the command that proves it (`run`)")
        out.append(item)
    if len({item["id"] for item in out}) != len(out):
        raise CrewError("acceptance ids must differ")
    return out


def check_strict(names: list[str] | None) -> list[str]:
    """The dimensions a task has to keep as they are: a probe's flag in one of them fails its gate."""
    names = sorted(set(names or []))
    unknown = [name for name in names if name not in STRICT]
    if unknown:
        raise CrewError(f"strict: {', '.join(unknown)} is none of {', '.join(STRICT)}")
    return names


def check_effort(effort: str | None) -> str | None:
    if effort and effort not in EFFORTS:
        raise CrewError(f"effort is one of {', '.join(EFFORTS)}, not '{effort}'")
    return effort or None


def check_difficulty(difficulty: str | None) -> str | None:
    if difficulty and difficulty not in DIFFICULTIES:
        raise CrewError(f"difficulty is one of {', '.join(DIFFICULTIES)}, not '{difficulty}'")
    return difficulty or None


def check_readers(readers: int | None) -> int | None:
    if readers is not None and readers not in READERS:
        raise CrewError(f"readers is one of {', '.join(map(str, READERS))}, not '{readers}'")
    return readers


def heavy(accept: list[dict], brief: str) -> list[str]:
    """What makes a task dear before it starts. Every criterion is evidence its author makes and a reviewer
    checks, and every line of the brief is read again at each step of each session."""
    notes = []
    if len(accept) > MANY_CRITERIA:
        notes.append(f"{len(accept)} criteria: more than {MANY_CRITERIA} is usually two tasks, or evidence nobody "
                     f"will use")
    size = len(brief.encode("utf-8"))
    if size > LONG_BRIEF:
        notes.append(f"a brief of {size / 1000:.0f} kB: name files instead of pasting them, and say what is asked, "
                     f"not how to do it")
    return notes


def validate_paths(office: Office, repo: str, role: str, paths: list[str], force: bool = False) -> list[str]:
    office.role(role)
    try:
        normal = [globs.normalize(p) for p in paths]
    except ValueError as error:
        raise CrewError(str(error)) from error
    domain = office.pick_repo(repo).domain(role)
    if force:
        return normal
    if domain is None:
        raise CrewError(f"role '{role}' has no work in repository '{repo}' (its crew.json gives the role no "
                        f"domain): the task belongs to another role or another repository")
    outside = globs.covered(normal, domain)
    if outside:
        raise CrewError(f"'{outside}' is outside the domain of role '{role}' in repository '{repo}' (crew.json): "
                        f"give the task to the role that owns it, or pass --force with the reason in the brief")
    return normal


def new_task(office: Office, by: str, role: str, title: str, *, repo: str, paths: list[str], accept: list,
             brief: str = "", deps: list[str] | None = None, reads: list[str] | None = None, priority: int = 2,
             risk: str = "normal", kind: str = "feature", vendors: list[str] | None = None,
             ready: bool = True, force: bool = False, task_id: str | None = None,
             strict: list[str] | None = None, effort: str | None = None, difficulty: str | None = None,
             bulk: bool = False, readers: int | None = None, evidence: list[str] | None = None) -> dict:
    if kind not in KINDS or risk not in RISKS or not 0 <= priority <= 3:
        raise CrewError(f"kind is one of {KINDS}, risk one of {RISKS}, priority 0 (first) to 3")
    strict = check_strict(strict)
    check_effort(effort)
    check_difficulty(difficulty)
    check_readers(readers)
    if not title.strip():
        raise CrewError("a task needs a title")
    criteria = parse_accept(accept)
    if not criteria:
        raise CrewError("a task needs at least one acceptance criterion: what shows it is done?")
    normal = validate_paths(office, repo, role, paths, force)
    reads = [p.replace("\\", "/") for p in reads or []]
    for entry in reads:
        read_ref(office, repo, entry)
    known = {t["id"] for t in all_tasks(office)}
    for dep in deps or []:
        if dep not in known:
            raise CrewError(f"dependency {dep} is no task")
    check_vendors(office, vendors)
    shown = check_evidence(evidence)
    task_id = task_id or office.next_id(office.role(role)["prefix"])
    if task_id in known:
        raise CrewError(f"{task_id} exists")
    task = {
        "schema": 1, "id": task_id, "title": title.strip(), "repo": repo, "role": role, "kind": kind, "status":
        "ready" if ready else "draft", "priority": priority, "risk": risk, "deps": list(deps or []),
        "paths": normal, "reads": reads, "accept": criteria, "strict": strict,
        "vendors": list(vendors or []), "assignee": None, "lease": None, "branch": None, "base": None,
        "head": None, "pins": {}, "decisions": [], "excursions": [], "reviews": [], "reviewLeases": {},
        "verdicts": {}, "snapshot": None, "note": "", "created": stamp(), "by": by,
        **({"effort": effort} if effort else {}), **({"difficulty": difficulty} if difficulty else {}),
        **({"bulk": True} if bulk else {}), **({"readers": readers} if readers else {}),
    }
    save(office, task)
    write_text(office.task_dir(task_id) / "brief.md", brief.strip() + "\n" if brief.strip() else "")
    keep_evidence(office, task_id, shown)
    office.event("task.new", task=task_id, by=by, repo=repo, role=role, title=task["title"])
    return task


def apply_plan(office: Office, by: str, plan: dict, repo: str | None = None) -> list[str]:
    """Creates a graph of tasks from one document: `{"repo": NAME, "tasks": [{"key": "a", "role": ...,
    "deps": ["b"]}]}`. Keys are local names; dependencies may name keys of the plan or existing task ids;
    a task may name a repository of its own."""
    entries = plan.get("tasks") or []
    keys = [entry.get("key") for entry in entries]
    if not entries or None in keys or len(set(keys)) != len(keys):
        raise CrewError("a plan is {\"tasks\": [...]}, each with a `key` of its own")
    existing = {t["id"] for t in all_tasks(office)}
    order, placed, pending = [], set(), list(entries)
    while pending:  # topological: a cycle leaves entries that never become placeable
        progress = [e for e in pending if all(d in placed or d in existing for d in e.get("deps", []))]
        if not progress:
            raise CrewError(f"plan: cyclic or unknown dependencies among {', '.join(e['key'] for e in pending)}")
        for entry in progress:
            order.append(entry)
            placed.add(entry["key"])
            pending.remove(entry)
    # Everything is checked before anything is written: a plan lands whole or not at all.
    for entry in order:
        unknown = set(entry) - {"key", "repo", "role", "title", "paths", "accept", "brief", "deps", "reads",
                                "priority", "risk", "kind", "vendors", "ready", "force", "strict", "effort",
                                "difficulty", "bulk", "readers"}
        if unknown:
            raise CrewError(f"plan task {entry['key']}: unknown field(s) {', '.join(sorted(unknown))}")
        for field in ("role", "title", "paths", "accept"):
            if not entry.get(field):
                raise CrewError(f"plan task {entry['key']}: needs `{field}`")
        entry_repo = entry.get("repo") or plan.get("repo") or repo
        if not entry_repo:
            raise CrewError(f"plan task {entry['key']}: which repository? (`repo` in the task or the plan)")
        validate_paths(office, entry_repo, entry["role"], entry["paths"], entry.get("force", False))
        parse_accept(entry["accept"])
        check_strict(entry.get("strict"))
        check_effort(entry.get("effort"))
        check_difficulty(entry.get("difficulty"))
        check_readers(entry.get("readers"))
    ids: dict[str, str] = {}
    for entry in order:
        task = new_task(office, by, entry["role"], entry["title"], repo=entry.get("repo") or plan.get("repo") or repo,
                        paths=entry["paths"], accept=entry["accept"],
                        brief=entry.get("brief", ""), deps=[ids.get(d, d) for d in entry.get("deps", [])],
                        reads=entry.get("reads"), priority=entry.get("priority", 2),
                        risk=entry.get("risk", "normal"), kind=entry.get("kind", "feature"),
                        vendors=entry.get("vendors"), ready=entry.get("ready", True),
                        force=entry.get("force", False), strict=entry.get("strict"), effort=entry.get("effort"),
                        difficulty=entry.get("difficulty"), bulk=bool(entry.get("bulk")),
                        readers=entry.get("readers"))
        ids[entry["key"]] = task["id"]
    return [ids[entry["key"]] for entry in entries]


# --------------------------------------------------------------------------------------- claiming
def held_paths(office: Office, task: dict) -> list[str]:
    shared = office.repo(task["repo"]).shared
    return [p for p in task["paths"] if p not in shared]


def collision(office: Office, task: dict, tasks: list[dict]) -> tuple[dict, str, str] | None:
    """An active task of the same repository whose paths meet this one's."""
    for other in tasks:
        if other["id"] == task["id"] or other["status"] not in ACTIVE or other["repo"] != task["repo"]:
            continue
        hit = globs.first_overlap(held_paths(office, task), held_paths(office, other))
        if hit:
            return other, hit[0], hit[1]
    return None


def waiting_on(task: dict, tasks: list[dict]) -> list[str]:
    status = {t["id"]: t["status"] for t in tasks}
    return [d for d in task["deps"] if status.get(d) != "merged"]


def why_not(office: Office, task: dict, tasks: list[dict], agent: str) -> str | None:
    """Why `agent` cannot start `task` now (None: it can)."""
    record = office.agent(agent)
    if task["status"] == "changes":
        if task["assignee"] != agent:
            return f"{task['assignee']} is answering its review"
        # Two reviewers read a high-risk delivery side by side: its author hears both at once.
        still = reviewing(task)
        return f"{', '.join(sorted(still))} has not finished reading it" if still else None
    if task["status"] != "ready":
        return f"it is {task['status']}"
    if record["role"] != task["role"]:
        return f"it is for role {task['role']}"
    if task["vendors"] and record["vendor"] not in task["vendors"]:
        return f"it is for {' or '.join(task['vendors'])}"
    if record.get("repos") and task["repo"] not in record["repos"]:
        return f"{agent} works in {', '.join(record['repos'])} only"
    waiting = waiting_on(task, tasks)
    if waiting:
        return f"it waits for {', '.join(waiting)}"
    if not office.repo(task["repo"]).there:
        return f"the repository {task['repo']} is gone from where it was registered"
    hit = collision(office, task, tasks)
    if hit:
        return f"{hit[0]['id']} ({hit[0]['status']}) holds {hit[2]}, which meets {hit[1]}"
    return None


def current_of(tasks: list[dict], agent: str) -> dict | None:
    """The task an agent is working on."""
    return next((t for t in tasks if t["assignee"] == agent and t["status"] == "doing"), None)


def next_for(office: Office, agent: str, repo: str | None = None, only: set[str] | None = None,
             exclude: set[str] | None = None, at_it: dict[str, set[str]] | None = None) -> tuple[dict | None, str]:
    """What an agent should do next, and in what capacity: its task in hand, findings to answer, a
    review (reviewers), then the first ready task of its role by priority. With `repo`, new work is taken
    from that repository only: a session works where it was started. `only` limits it to those tasks (a
    run of the loop over a part of the board), `exclude` leaves out what the caller has given to another,
    `at_it` names the reviewers it has sent to each task already."""
    def offered(task: dict) -> bool:
        return (only is None or task["id"] in only) and task["id"] not in (exclude or ())

    tasks = all_tasks(office)
    record = office.agent(agent)
    doing = current_of(tasks, agent)
    if doing:
        return (doing, "continue") if offered(doing) else (None, "idle")
    for task in tasks:
        if task["status"] == "changes" and task["assignee"] == agent and offered(task) and not reviewing(task):
            return task, "answer"
    allowed = record.get("repos") or None
    tasks = [t for t in tasks if (repo is None or t["repo"] == repo) and (allowed is None or t["repo"] in allowed)
             and offered(t)]
    everything = all_tasks(office)
    if record["role"] == "review":
        candidates = [t for t in tasks if reviewable(office, t, agent, (at_it or {}).get(t["id"], ())) is None]
        # The review in hand first, then answers to findings of its own; then another vendor's work:
        # reviewers of a different make see different mistakes.
        candidates.sort(key=lambda t: (agent not in reviewing(t), not raised(office, t, agent),
                                       office.agent(t["assignee"])["vendor"] == record["vendor"], t["priority"],
                                       sort_key(t["id"])))
        return (candidates[0], "review") if candidates else (None, "idle")
    candidates = [t for t in tasks if t["status"] == "ready" and why_not(office, t, everything, agent) is None]
    candidates.sort(key=lambda t: (t["priority"], sort_key(t["id"])))
    return (candidates[0], "claim") if candidates else (None, "idle")


def read_ref(office: Office, repo: str, entry: str):
    """A `reads` entry: a path of the task's repository, or `REPOSITORY:path` of another."""
    name, _, path = entry.partition(":")
    if path and name in office.repo_names():
        return office.repo(name), path
    return office.repo(repo), entry


def pin(office: Office, task: dict) -> None:
    """Remembers the versions of what the task reads, at the integration heads."""
    task["pins"] = {entry: blob_of(office, task["repo"], entry) for entry in task["reads"]}
    task["decisions"] = decision_names(office, task["repo"])
    task["pinnedAt"] = stamp()


def blob_of(office: Office, repo: str, entry: str) -> str | None:
    source, path = read_ref(office, repo, entry)
    return source.blob(path)


def decision_names(office: Office, repo: str) -> list[str]:
    """The decisions that bind work in a repository: its own, and those of the repositories it is built
    on (`REPOSITORY:file` for the latter)."""
    from .office import run

    here = office.repo(repo)
    found = []
    for source in [here] + [office.repo(used["repo"]) for used in here.uses() if used["repo"] in office.repo_names()]:
        process = run(["git", "ls-tree", "--name-only", f"{source.integration}:docs/crew/decisions"],
                      cwd=source.worktree, check=False)
        names = process.stdout.split() if process.returncode == 0 else []
        prefix = "" if source is here else f"{source.name}:"
        found += sorted(prefix + n for n in names if re.match(r"^\d{4}-.+\.md$", n))
    return found


def staleness(office: Office, task: dict) -> dict:
    """What changed on the integration branches since the task pinned what it reads."""
    changed = [entry for entry, blob in task.get("pins", {}).items() if blob_of(office, task["repo"], entry) != blob]
    seen = set(task.get("decisions", []))
    return {"reads": changed, "decisions": [n for n in decision_names(office, task["repo"]) if n not in seen]}


def claim(office: Office, agent: str, task_id: str) -> dict:
    tasks = all_tasks(office)
    task = next((t for t in tasks if t["id"] == task_id), None)
    if task is None:
        raise CrewError(f"no task {task_id}")
    busy = current_of(tasks, agent)
    if busy and busy["id"] != task_id:
        raise CrewError(f"{agent} is doing {busy['id']}: deliver it, or block it with what it needs")
    if task["status"] == "doing" and task["assignee"] == agent:
        return touch(office, task)
    reason = why_not(office, task, tasks, agent)
    if reason:
        raise CrewError(f"{agent} cannot start {task_id}: {reason}")
    answering = task["status"] == "changes"
    task.update(status="doing", assignee=agent)
    if not answering:
        task["branch"] = office.config["taskBranch"].format(id=task_id)
        pin(office, task)
    touch(office, task)
    office.event("task.resume" if answering else "task.claim", task=task_id, by=agent)
    return task


def touch(office: Office, task: dict) -> dict:
    minutes = office.config["lease"]["taskMinutes"]
    task["lease"] = {"agent": task["assignee"], "until": later(minutes * 60)}
    save(office, task)
    return task


def require_assignee(task: dict, agent: str, *statuses: str) -> None:
    if task["assignee"] != agent:
        raise CrewError(f"{task['id']} is {task['assignee'] or 'nobody'}'s, not {agent}'s")
    if task["status"] not in statuses:
        raise CrewError(f"{task['id']} is {task['status']}: this needs {' or '.join(statuses)}")


def acknowledge(office: Office, agent: str, task_id: str) -> dict:
    task = load(office, task_id)
    require_assignee(task, agent, "doing", "changes", "blocked")
    pin(office, task)
    save(office, task)
    office.event("task.ack", task=task_id, by=agent)
    return task


def add_excursion(office: Office, agent: str, task_id: str, path: str, why: str) -> dict:
    """A file outside the task's paths that it had to change: declared, so that the reviewer judges it."""
    task = load(office, task_id)
    require_assignee(task, agent, "doing", "changes")
    if not why.strip():
        raise CrewError("say why the change is needed there")
    path = globs.normalize(path)
    other = next((t for t in all_tasks(office) if t["id"] != task_id and t["status"] in ACTIVE
                  and globs.first_overlap([path], held_paths(office, t))), None)
    if other:
        raise CrewError(f"{path} belongs to {other['id']} ({other['assignee']}, {other['status']}): ask its "
                        f"owner (`crew say --to {other['assignee']}`) or wait for its merge")
    task["excursions"] = [e for e in task["excursions"] if e["path"] != path] + [{"path": path, "why": why.strip()}]
    save(office, task)
    office.event("task.excursion", task=task_id, by=agent, path=path, why=why.strip())
    return task


def drop_excursion(office: Office, agent: str, task_id: str, path: str) -> dict:
    """Takes a declaration back: the change there was not needed after all, and the reviewer judges
    only what the delivery really changes."""
    task = load(office, task_id)
    require_assignee(task, agent, "doing", "changes")
    path = globs.normalize(path)
    if not any(e["path"] == path for e in task["excursions"]):
        declared = ", ".join(e["path"] for e in task["excursions"]) or "none"
        raise CrewError(f"{task_id} declares no excursion to {path} (declared: {declared})")
    task["excursions"] = [e for e in task["excursions"] if e["path"] != path]
    save(office, task)
    office.event("task.excursion.withdrawn", task=task_id, by=agent, path=path)
    return task


def block(office: Office, agent: str, task_id: str, need: str) -> dict:
    task = load(office, task_id)
    require_assignee(task, agent, "doing", "changes")
    if not need.strip():
        raise CrewError("say exactly what is needed, and from whom")
    task.update(status="blocked", note=need.strip(), lease=None, handIn=None)
    save(office, task)
    office.event("task.block", task=task_id, by=agent, need=need.strip())
    return task


def unblock(office: Office, by: str, task_id: str, note: str = "") -> dict:
    task = load(office, task_id)
    if task["status"] != "blocked":
        raise CrewError(f"{task_id} is {task['status']}")
    # Its author takes it up again with `crew next`. A hand-in whose gate could not run is gated again
    # first, before any session (the launcher settles what is handed in).
    task.update(status="doing" if task.get("handIn") else "changes", note=note.strip())
    looked(task)  # an answer is worth new tries
    save(office, task)
    office.event("task.unblock", task=task_id, by=by, note=note.strip())
    return task


DECISIONS = "## The director's decisions"


def decide(office: Office, by: str, task_id: str, text: str) -> dict:
    """A decision on a task, written into its brief: authors and reviewers both read the brief, and hold the
    work to what it settles (a residual accepted, a criterion read one way), so it is not asked again. An
    answer in the author's mail alone reached no reviewer."""
    task = load(office, task_id)
    if task["status"] in ("merged", "cancelled"):
        raise CrewError(f"{task_id} is {task['status']}")
    text = " ".join(text.split())
    if len(text) < 40:
        raise CrewError("a decision says what is decided and why")
    path = office.task_dir(task_id) / "brief.md"
    brief = read_text(path, "").rstrip()
    if DECISIONS not in brief:
        brief += (f"\n\n{DECISIONS}\n\nPart of this brief: what one settles is intended, and no finding."
                  if brief else f"{DECISIONS}\n\nPart of this brief: what one settles is intended, and no finding.")
    moment = stamp()
    write_text(path, f"{brief}\n\n- {moment[:16].replace('T', ' ')} ({by}): {text}\n")
    # `decisions` names the crew's decision documents the task has read: a ruling is kept apart from them.
    task.setdefault("rulings", []).append({"at": moment, "by": by, "text": text})
    save(office, task)
    office.event("task.decide", task=task_id, by=by, text=text)
    return task


def rewrite_brief(office: Office, task_id: str, text: str) -> int:
    """Replaces what a brief asks for. The decisions taken on the task stay below the new text, unless it has a
    section for them of its own: then the director has gone through them. Returns how many were kept."""
    path = office.task_dir(task_id) / "brief.md"
    _, heading, decisions = read_text(path, "").partition(DECISIONS)
    text, kept = text.strip(), 0
    if heading and DECISIONS not in text:
        text += f"\n\n{DECISIONS}{decisions.rstrip()}"
        kept = len(re.findall(r"^- \d{4}-\d\d-\d\d ", decisions, re.MULTILINE))
    write_text(path, text + "\n" if text else "")
    return kept


def settle(office: Office, by: str, task_id: str, why: str) -> dict:
    """The director takes a delivery as it stands: what its reviews left open is accepted, in the brief, so
    that nobody raises it again, and the task goes on to its merge. For a finding that is true and costs
    more to mend than it is worth."""
    task = load(office, task_id)
    if task["status"] not in ("delivered", "changes", "blocked") or not task.get("deliveries"):
        raise CrewError(f"{task_id} is {task['status']}: a delivery is settled, after its gate and its first review")
    if task.get("snapshot"):
        raise CrewError(f"{task_id}: its delivery waits for a snapshot commit (`crew snapshot`)")
    if reviewing(task):
        raise CrewError(f"{', '.join(sorted(reviewing(task)))} is reading it: wait for the verdict")
    if not readers(task):
        raise CrewError(f"nobody has reviewed {task_id} yet: the one who made it does not judge it")
    if not why.strip():
        raise CrewError("say why it may stay as it is (`--note`)")
    accepted = open_findings(office, task)
    listed = "; ".join(f"{name} ({finding['title']})" for name, finding in accepted.items()) or "no finding is open"
    decide(office, by, task_id,
           f"Accepted as delivered at {task['head'][:10]}: {why.strip()} Stays as it is: {listed}.")
    task = load(office, task_id)
    record_review(office, task, by, "approve", f"# Settled by {by}\n\n{why.strip()}\n\nAccepted as it is: {listed}.\n",
                  "director", settled=list(accepted))
    task.update(status="approved", note="", lease=None, handIn=None)
    save(office, task)
    office.event("task.settle", task=task_id, by=by, accepted=list(accepted), why=why.strip())
    return task


# --------------------------------------------------------------------------------------- what a task costs
def session_limit(office: Office) -> int:
    """Sessions an author may spend on one task before the director has to look (0: any number)."""
    return int(office.config.get("loop", {}).get("maxSessions", 4))


def token_limit(office: Office, task: dict) -> int:
    """Tokens a task of this risk may take before the director has to look, its reviews' included (0: any)."""
    return int(1e6 * (office.config.get("loop", {}).get("taskTokens") or {}).get(task["risk"], 0))


def returns(task: dict) -> int:
    """How many of the task's deliveries reviews have returned."""
    return len({review.get("delivery", review["head"]) for review in task["reviews"] if review["verdict"] == "changes"})


def spent_on(task: dict) -> dict:
    return {"sessions": task.get("sessions", 0), "returns": returns(task),
            "tokens": (task.get("cost") or {}).get("in", 0)}


def looked(task: dict) -> None:
    """The director has looked at the task: what it may take is counted from here."""
    task["looked"] = spent_on(task)
    task.pop("sessionsAllowed", None)  # how records before `looked` kept it


def since_looked(office: Office, task: dict) -> dict:
    """What the task has taken since the director last looked at it."""
    before = dict(task.get("looked") or {})
    if "sessionsAllowed" in task:
        before.setdefault("sessions", max(0, task["sessionsAllowed"] - session_limit(office)))
    return {key: value - before.get(key, 0) for key, value in spent_on(task).items()}


def stuck(office: Office, task: dict) -> str | None:
    """Why no further session should be spent on a task without the director's word (None: go on)."""
    if task["status"] not in ("doing", "changes"):
        return None
    since, spent = since_looked(office, task), spent_on(task)
    rounds = int(office.config["review"].get("rounds", 0))
    if session_limit(office) and since["sessions"] >= session_limit(office):
        why = f"{spent['sessions']} sessions have worked on it and it is not approved"
    elif rounds and since["returns"] > rounds:
        why = f"reviews have returned it {spent['returns']} times"
    elif token_limit(office, task) and since["tokens"] >= token_limit(office, task):
        why = (f"it has taken {spent['tokens'] / 1e6:.0f} M tokens, and {token_limit(office, task) / 1e6:.0f} M is what "
               f"a task of {task['risk']} risk may take")
    else:
        return None
    return (f"{why}: read its last gate and what its reviews left open. `settle` takes the delivery as it stands; "
            f"else mend the task or its brief (`task edit`) and answer with `unblock`")


def park(office: Office, by: str, task_id: str, why: str, handed_in: bool = False) -> dict:
    """Takes a task out of the loop: blocked, with the reason, until the director answers. `handed_in`:
    its delivery stays handed in (its gate could not run), and is gated when the task is unblocked."""
    task = load(office, task_id)
    task.update(status="blocked", note=why.strip(), lease=None)
    if not handed_in:
        task["handIn"] = None
    save(office, task)
    office.event("task.stuck", task=task_id, by=by, why=why.strip())
    return task


def note_session(office: Office, task_id: str, kind: str) -> dict:
    """Counts a session that starts on a task: an author's (`work`) or a reviewer's (`review`)."""
    task = load(office, task_id)
    key = "sessions" if kind == "work" else "reviewSessions"
    task[key] = task.get(key, 0) + 1
    save(office, task)
    return task


def add_cost(office: Office, task_id: str, seconds: float, tokens: dict | None, usd: float | None,
             kind: str = "work", model: str = "") -> dict:
    """Adds what a session spent to its task, a review's (`kind`) also to the part its reviews took, and its
    tokens to the `model` it ran on: the board shows what each piece of work has cost, and on what."""
    task = load(office, task_id)
    cost = task.setdefault("cost", {})
    if model:
        ran = cost.setdefault("models", {})
        ran[model] = ran.get(model, 0) + int((tokens or {}).get("in") or 0)
    for part in [cost] + ([cost.setdefault("reviews", {})] if kind == "review" else []):
        part["seconds"] = round(part.get("seconds", 0) + seconds, 1)
        for key in ("in", "cached", "out"):
            part[key] = part.get(key, 0) + int((tokens or {}).get(key) or 0)
        part["usd"] = round(part.get("usd", 0.0) + float(usd or 0.0), 4)
    save(office, task)
    return task


def check_vendors(office: Office, vendors: list[str] | None) -> list[str]:
    """The vendors whose agents may take a task up (team.json's names); none: any."""
    for vendor in vendors or []:
        if vendor not in office.config["vendors"]:
            raise CrewError(f"unknown vendor '{vendor}' (team.json: {', '.join(office.config['vendors'])})")
    return list(vendors or [])


def release(office: Office, by: str, task_id: str, note: str = "", vendors: list[str] | None = None) -> dict:
    """The director takes a task back: ready again, its branch kept for whoever continues. Its agent is gone,
    its lease ran out, or the work needs an agent of another vendor (`vendors`): an author that took a task's
    sessions without passing is rarely helped by more of them, another make of model may be. The agent that
    takes it over starts with as many sessions as a new task, and answers the findings it finds."""
    task = load(office, task_id)
    if task["status"] not in ("doing", "changes", "blocked"):
        raise CrewError(f"{task_id} is {task['status']}")
    previous = task["assignee"]
    handed = ""
    if vendors:
        task["vendors"] = check_vendors(office, vendors)
        looked(task)
        handed = f" (handed to {' or '.join(task['vendors'])})"
    task.update(status="ready", assignee=None, lease=None, handIn=None,
                note=(f"continues {previous}'s work on branch {task['branch']}{handed}. " + note).strip())
    save(office, task)
    office.event("task.release", task=task_id, by=by, previous=previous,
                 **({"vendors": task["vendors"]} if vendors else {}))
    return task


def set_status(office: Office, by: str, task_id: str, status: str, note: str = "") -> dict:
    """The director's own moves: draft <-> ready, cancel."""
    task = load(office, task_id)
    allowed = {"ready": ("draft",), "draft": ("ready",), "cancelled": tuple(s for s in STATUSES if s not in CLOSED)}
    if status not in allowed or task["status"] not in allowed[status]:
        raise CrewError(f"{task_id} is {task['status']}: it cannot become {status} this way")
    task.update(status=status, note=note.strip() or task["note"])
    if status == "cancelled":
        task["lease"] = None
    save(office, task)
    office.event(f"task.{status}", task=task_id, by=by, note=note.strip())
    return task


def done(office: Office, by: str, task_id: str, commit: str, note: str = "") -> dict:
    """Someone outside the crew did what an open task asks for: a person's own session. It counts as merged, so its
    commit has to be where merged work is: whatever waits for this task starts from there."""
    task = load(office, task_id)
    if task["status"] not in ("draft", "ready"):
        raise CrewError(f"{task_id} is {task['status']}: only a draft or a ready task can be done outside the crew")
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
        raise CrewError(f"--commit {commit}: give the commit's id (`git rev-parse {commit}` in your worktree tells it): "
                        f"a name may mean another commit elsewhere")
    repo = office.repo(task["repo"])
    found = run(["git", "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"], cwd=repo.worktree,
                check=False).stdout.strip()
    if not found:
        raise CrewError(f"{commit}: no commit of {repo.name}")
    if run(["git", "merge-base", "--is-ancestor", found, repo.integration], cwd=repo.worktree, check=False).returncode:
        raise CrewError(f"{found[:10]} is not in {repo.integration} yet: bring it there first (`git merge --ff-only "
                        f"BRANCH` in {repo.worktree.as_posix()}), then close {task_id}")
    task.update(status="merged", merged=found, mergedAt=stamp(), lease=None, note=note.strip())
    save(office, task)
    office.event("task.done", task=task_id, by=by, commit=found, note=note.strip())
    return task


# --------------------------------------------------------------------------------------- delivery
REPORT_LINE = re.compile(r"^\s*(?:[-*]\s*)?\**(A\d+)\**\s*[:.]\s*\**\s*(met|not met|n/a)\b", re.IGNORECASE | re.MULTILINE)


def check_report(task: dict, report: str) -> list[str]:
    """A report answers every criterion on a line of its own: `A1: met - evidence` (or `not met`, `n/a`)."""
    answered = {match[1].upper(): match[2].lower() for match in REPORT_LINE.finditer(report)}
    problems = [f"{c['id']}: no line `{c['id']}: met|not met|n/a - evidence` in the report"
                for c in task["accept"] if c["id"] not in answered]
    if len(report.strip()) < 40:
        problems.append("the report says too little: what was built, the evidence, what is not done")
    return problems


def hand_in(office: Office, agent: str, task_id: str, report: str, fingerprint: str) -> dict:
    """A delivery asked for inside a session: its gate runs once the session has ended (`launch.after_run`),
    so that no session waits for a build or a test run. Until then the task stays in its author's hands."""
    task = load(office, task_id)
    require_assignee(task, agent, "doing")
    problems = check_report(task, report)
    if problems:
        raise CrewError("the report is incomplete:\n  " + "\n  ".join(problems))
    write_text(office.task_dir(task_id) / "handin.md", report.strip() + "\n")
    task["handIn"] = {"fingerprint": fingerprint, "at": stamp()}
    touch(office, task)
    office.event("task.handin", task=task_id, by=agent)
    return task


def gate_failed(office: Office, task_id: str, why: str) -> dict:
    """The gate of a handed-in delivery did not pass: the task goes on in its author's hands."""
    task = load(office, task_id)
    task.update(handIn=None, note=why, gateFailures=task.get("gateFailures", 0) + 1)
    touch(office, task)
    return task


def interrupted(office: Office, task_id: str, agent: str, minutes: float) -> dict:
    """A session was stopped at its time limit before it handed in: the next one begins with what it left."""
    task = load(office, task_id)
    if task["status"] == "doing" and task["assignee"] == agent and not task.get("handIn"):
        task["note"] = (f"the last session was stopped at its limit of {minutes:.0f} minutes before it handed in. Its "
                        f"work is in this worktree, uncommitted, and its notes may be in your output folder: look at "
                        f"both first (`git status`, `git diff`), finish what is missing and hand in.")
        touch(office, task)
    return task


def deliver(office: Office, agent: str, task_id: str, report: str, head: str, gate: dict,
            snapshot: dict | None) -> dict:
    task = load(office, task_id)
    require_assignee(task, agent, "doing")
    problems = check_report(task, report)
    if problems:
        raise CrewError("the report is incomplete:\n  " + "\n  ".join(problems))
    if not gate.get("ok"):
        raise CrewError("the gate did not pass: fix what it reports, then deliver again")
    folder = office.task_dir(task_id)
    round_number = len(task["reviews"]) + 1
    previous = folder / "report.md"
    if previous.exists():
        write_text(folder / f"report-{round_number - 1}.md", read_text(previous))
    write_text(previous, report.strip() + "\n")
    task.update(status="delivered", head=head, lease=None, snapshot=snapshot, deliveredAt=stamp(), handIn=None,
                deliveries=task.get("deliveries", 0) + 1, note="", reviewLeases={},
                gate={"fingerprint": gate["fingerprint"], "file": gate.get("file", "")})
    save(office, task)
    office.event("task.deliver", task=task_id, by=agent, head=head, snapshot=bool(snapshot))
    return task


# --------------------------------------------------------------------------------------- review
MARK = r"^[ \t]*(?:[-*#>]+[ \t]*)*\**"  # a list's, a heading's or a bold mark before a review's numbered line
NUMBERED_RE = re.compile(MARK + r"([FN]\d+)\b[ \t.:)*-]*(.*)$", re.MULTILINE)
ANSWER_RE = re.compile(MARK + r"(R\d+\.[FN]\d+)\**[ \t]*[:.-][ \t]*\**[ \t]*(settled|open)\b",
                       re.IGNORECASE | re.MULTILINE)


def review_path(office: Office, task_id: str, number: int) -> Path:
    return office.task_dir(task_id) / "reviews" / f"{number}.md"


def facts(text: str) -> dict:
    """What a review says in its numbered lines: findings (`F1: ...`) and notes (`N1: ...`) by their first
    line, and what it answers of earlier ones (`R2.F1: settled - ...` or `R2.F1: open - ...`)."""
    numbered: dict[str, str] = {}
    for match in NUMBERED_RE.finditer(text):
        numbered.setdefault(match[1], match[2].strip().rstrip("*").strip()[:200])
    answers = {match[1].upper(): match[2].lower() for match in ANSWER_RE.finditer(text)}
    return {"findings": {name: title for name, title in numbered.items() if name[0] == "F"},
            "notes": {name: title for name, title in numbered.items() if name[0] == "N"},
            "settled": [name for name, answer in answers.items() if answer == "settled"],
            "open": [name for name, answer in answers.items() if answer == "open"]}


def passage(text: str, name: str) -> str:
    """A finding as its review wrote it: from its line to the next numbered one or the next heading."""
    lines = text.splitlines()
    found = [(index, match[1]) for index, line in enumerate(lines) if (match := NUMBERED_RE.match(line))]
    start = next((index for index, other in found if other == name), None)
    if start is None:
        return ""
    level = len(lines[start]) - len(lines[start].lstrip("#")) or 7
    end = next((index for index, line in enumerate(lines[start + 1:], start + 1)
                if any(at == index and other != name for at, other in found)
                or (line.startswith("#") and len(line) - len(line.lstrip("#")) <= level)), len(lines))
    return "\n".join(lines[start:end]).strip()


def reviewing(task: dict) -> set[str]:
    """Who is reading the task's delivery now."""
    return {agent for agent, until in (task.get("reviewLeases") or {}).items() if not expired(until)}


def readers(task: dict) -> set[str]:
    """Who has read the whole change, at whichever delivery."""
    return {review["by"] for review in task["reviews"] if review.get("scope", "full") == "full"}


def readers_needed(office: Office, task: dict) -> int:
    """As many as the director says, else as its risk asks for."""
    review = office.config["review"]
    return task.get("readers") or review["highRiskRequired" if task["risk"] == "high" else "required"]


def scope(office: Office, task: dict, agent: str) -> str:
    """What a review by `agent` judges now: the whole change (`full`) while the task lacks readers and the
    agent is none of them, else what its author answered since (`answer`)."""
    have = readers(task)
    return "full" if agent not in have and len(have) < readers_needed(office, task) else "answer"


def open_findings(office: Office, task: dict) -> dict[str, dict]:
    """What reviews returned the task for and none has called settled since: `R2.F1` is review 2's F1."""
    found: dict[str, dict] = {}
    for review in task["reviews"]:
        said = review
        if "findings" not in review:  # a record from before findings had a weight: it judged everything anew
            found.clear()
            if review["verdict"] == "approve":
                continue
            said = facts(read_text(review_path(office, task["id"], review["n"]), ""))
        for name in said["settled"]:
            found.pop(name, None)
        for name, title in said["findings"].items():
            found[f"R{review['n']}.{name}"] = {"title": title, "by": review["by"], "review": review["n"], "name": name}
    return found


def answers_due(office: Office, task: dict) -> dict[str, dict]:
    """The findings a review of the current delivery has to answer: those of earlier deliveries."""
    now = {review["n"] for review in task["reviews"] if judged_this_delivery(task, review)}
    return {name: finding for name, finding in open_findings(office, task).items() if finding["review"] not in now}


def raised(office: Office, task: dict, agent: str) -> bool:
    """Whether a finding the delivery answers is this reviewer's: who asked knows best what settles it."""
    return any(finding["by"] == agent for finding in answers_due(office, task).values())


def review_notes(task: dict) -> dict[str, str]:
    """What reviews noted without returning the task for it."""
    noted = {f"R{review['n']}.{name}": title for review in task["reviews"]
             for name, title in (review.get("notes") or {}).items()}
    done = {name for review in task["reviews"] for name in review.get("settled") or []}
    return {name: title for name, title in noted.items() if name not in done}


def review_state(office: Office, task: dict) -> str:
    waiting = open_findings(office, task)
    return (f"read by {len(readers(task))} of {readers_needed(office, task)}"
            + (f", to be confirmed: {', '.join(waiting)}" if waiting else ""))


def reviewable(office: Office, task: dict, agent: str, others=()) -> str | None:
    """Why `agent` cannot review `task` now (None: it can). `others`: reviewers the caller has sent to it
    who may not have started yet."""
    here = reviewing(task)
    if agent in here and task["status"] in ("delivered", "changes"):
        return None  # its review in hand, also where another reviewer has returned the delivery meanwhile
    if task["status"] != "delivered":
        return f"it is {task['status']}"
    if task.get("snapshot"):
        return "its delivery waits for a snapshot commit (`crew snapshot`)"
    if task["assignee"] == agent:
        return "nobody reviews their own work"
    # A review judges a delivery: an author may answer findings in the report alone, at the same commit.
    if any(review["by"] == agent and judged_this_delivery(task, review) for review in task["reviews"]):
        return "you have reviewed this delivery"
    here = (here | set(others)) - {agent}
    missing = readers_needed(office, task) - len(readers(task) | here)
    if missing <= 0 and here:  # as many as it needs, side by side; one for the answers to its findings
        return f"{', '.join(sorted(here))} is reviewing it"
    if missing > 0 and agent in readers(task):
        return "you have read it: it needs another reader"
    policy = office.config["review"]["crossVendor"]
    if policy == "require" and office.agent(agent)["vendor"] == office.agent(task["assignee"])["vendor"]:
        return "this crew requires a reviewer of another vendor"
    return None


def judged_this_delivery(task: dict, review: dict) -> bool:
    """Whether `review` judged the task's current delivery: deliveries are counted (a review keeps the count
    it saw); records from before the count go by time, which keeps seconds."""
    if "delivery" in review and "deliveries" in task:
        return review["delivery"] == task["deliveries"]
    delivered, reviewed = task.get("deliveredAt"), review.get("at")
    return not delivered or not reviewed or parse_stamp(reviewed) >= parse_stamp(delivered)


def review_start(office: Office, agent: str, task_id: str) -> dict:
    task = load(office, task_id)
    reason = reviewable(office, task, agent)
    if reason:
        raise CrewError(f"{agent} cannot review {task_id}: {reason}")
    task["reviewLeases"] = {**(task.get("reviewLeases") or {}),
                            agent: later(office.config["lease"]["reviewMinutes"] * 60)}
    save(office, task)
    office.event("review.start", task=task_id, by=agent, scope=scope(office, task, agent))
    return task


def review_drop(office: Office, agent: str, task_id: str) -> dict:
    """A reviewer left without a verdict: the delivery returns to the reviewers at once."""
    task = load(office, task_id)
    task["reviewLeases"] = {name: until for name, until in (task.get("reviewLeases") or {}).items() if name != agent}
    save(office, task)
    office.event("review.dropped", task=task_id, by="launcher", agent=agent)
    return task


def approved(office: Office, task: dict) -> bool:
    """Enough reviewers have read the whole change, nothing they returned it for is open, and one of them
    has approved the delivery as it is now."""
    return (len(readers(task)) >= readers_needed(office, task) and not open_findings(office, task)
            and any(review["verdict"] == "approve" and judged_this_delivery(task, review)
                    for review in task["reviews"]))


def pending_verdicts(task: dict) -> list[dict]:
    """Human criteria nobody has accepted for this delivery: a verdict is on what was shown, so a later
    delivery needs it again (or the director carries it over, saying why)."""
    def accepted(criterion: dict) -> bool:
        verdict = task["verdicts"].get(criterion["id"], {})
        return verdict.get("accept") is True and verdict.get("head") == task["head"]

    return [c for c in task["accept"] if c["kind"] == "human" and not accepted(c)]


def dimension_lines(office: Office, text: str) -> dict[str, str]:
    """What a review says of each dimension the crew judges a delivery by: `Title: ok|finding|note|n/a - how`."""
    found = {}
    for dimension in office.config["review"].get("dimensions") or []:
        match = re.search(rf"^\s*(?:[-*]\s*)?\**{re.escape(dimension['title'])}\**\s*:\s*\**\s*(ok|finding|note|n/a)\b",
                          text, re.IGNORECASE | re.MULTILINE)
        if match:
            found[dimension["id"]] = match[1].lower()
    return found


def dimension_stub(office: Office, answer: str = "ok", how: str = "checked against the brief and the diff",
                   **others: str) -> str:
    """A review's lines for every dimension, all with one answer (others by keyword: `picture="n/a - why"`)."""
    return "\n".join(f"{d['title']}: {others.get(d['id'], f'{answer} - {how}')}"
                     for d in office.config["review"].get("dimensions") or []) + "\n"


def probe_flags(task: dict) -> list[str]:
    """The dimensions in which the delivered tree's probes found something to answer."""
    from . import probes  # probes reads the repository's rules through modules that read the board

    file = (task.get("gate") or {}).get("file")
    record = read_json(Path(file)) if file and Path(file).is_file() else None
    return probes.flags(record["steps"]) if record else []


def dimensions_due(office: Office, task: dict, agent: str) -> list[dict]:
    """The dimensions a review has to answer on a line each: every one where the whole change is judged, and
    whatever the case those the delivery's probes flagged."""
    every = office.config["review"].get("dimensions") or []
    if scope(office, task, agent) == "full" and task["risk"] != "low":
        return every
    flagged = probe_flags(task)
    return [dimension for dimension in every if dimension["id"] in flagged]


def check_review(office: Office, task: dict, agent: str, verdict: str, text: str) -> list[str]:
    """What a review still lacks: an answer to every finding the delivery answers, a line for each dimension
    it judges, and a verdict that goes with its findings."""
    said, lines, flagged = facts(text), dimension_lines(office, text), probe_flags(task)
    due, asked = answers_due(office, task), dimensions_due(office, task, agent)
    problems = [f"{name}: no line `{name}: settled - what you checked` or `{name}: open - what is still wrong` "
                f"({finding['title'][:100]})" for name, finding in due.items()
                if name not in said["settled"] and name not in said["open"]]
    problems += [f"{d['title']}: no line `{d['title']}: ok|finding|note|n/a - what you checked` ({d['ask']})"
                 for d in asked if d["id"] not in lines]
    problems += [f"{d['title']}: the delivery's probes flagged it, so it applies: answer what they measured "
                 f"(`ok - why the change is intended or harmless`, a note, or a finding)"
                 for d in asked if d["id"] in flagged and lines.get(d["id"]) == "n/a"]
    if problems:
        return problems
    still = [name for name in due if name in said["open"]]
    if verdict == "approve":
        blocking = list(said["findings"]) + still
        if blocking:
            problems.append(f"{', '.join(blocking)}: a finding and the verdict approve do not go together: return the "
                            f"delivery, or make what may stay as it is a note (`N1: ...`)")
        titles = {d["id"]: d["title"] for d in office.config["review"].get("dimensions") or []}
        problems += [f"{titles[name]}: a finding there and the verdict approve do not go together: return the "
                     f"delivery, or say why it holds (`{titles[name]}: ok - ...`, `{titles[name]}: note N1`)"
                     for name, answer in lines.items() if answer == "finding" and not blocking]
    elif not said["findings"] and not still:
        problems.append("number the findings (F1, F2, ...), each with the file and line, what is wrong and what would "
                        "settle it. Notes alone (N1, ...) return nothing: approve, and they stay with the task")
    return problems


def record_review(office: Office, task: dict, by: str, verdict: str, text: str, kind: str,
                  findings: dict | None = None, notes: dict | None = None, settled: list | None = None) -> int:
    number = len(task["reviews"]) + 1
    write_text(review_path(office, task["id"], number), text.strip() + "\n")
    task["reviews"].append({"n": number, "by": by, "vendor": office.agent(by)["vendor"], "verdict": verdict,
                            "head": task["head"], "at": stamp(), "scope": kind, "findings": findings or {},
                            "notes": notes or {}, "settled": settled or [],
                            **({"delivery": task["deliveries"]} if "deliveries" in task else {})})
    return number


def review_finish(office: Office, agent: str, task_id: str, verdict: str, text: str) -> dict:
    task = load(office, task_id)
    started = agent in (task.get("reviewLeases") or {}) and task["status"] in ("delivered", "changes")
    reason = None if started else reviewable(office, task, agent)
    if reason:
        raise CrewError(f"{agent} cannot review {task_id}: {reason}")
    if verdict not in ("approve", "changes"):
        raise CrewError("the verdict is approve or changes")
    problems = check_review(office, task, agent, verdict, text)
    if problems:
        raise CrewError("the review is incomplete:\n  " + "\n  ".join(problems))
    if len(text.strip()) < 40:
        raise CrewError("a review says what was checked and how (commands run, files read), not just a verdict")
    said, kind = facts(text), scope(office, task, agent)
    number = record_review(office, task, agent, verdict, text, kind, said["findings"], said["notes"], said["settled"])
    task["reviewLeases"] = {name: until for name, until in (task.get("reviewLeases") or {}).items() if name != agent}
    if verdict == "changes":
        task.update(status="changes", note=f"findings to answer: {', '.join(open_findings(office, task))}")
    elif task["status"] == "delivered" and approved(office, task):
        task.update(status="approved", note="")
    save(office, task)
    office.event("review.finish", task=task_id, by=agent, verdict=verdict, n=number, scope=kind)
    return task


def give_verdict(office: Office, by: str, task_id: str, criterion: str, accept: bool, note: str = "") -> dict:
    """A person's judgement of a `human` criterion (a look, a feel), given by them or relayed by the director."""
    task = load(office, task_id)
    target = next((c for c in task["accept"] if c["id"] == criterion and c["kind"] == "human"), None)
    if target is None:
        raise CrewError(f"{task_id} has no human criterion {criterion}")
    if task["status"] not in ("delivered", "approved", "changes"):
        raise CrewError(f"{task_id} is {task['status']}: nothing has been delivered to judge")
    task["verdicts"][criterion] = {"accept": accept, "by": by, "note": note.strip(), "at": stamp(),
                                   "head": task["head"]}
    if not accept:
        task.update(status="changes", note=f"{criterion} rejected: {note.strip()}", reviewLeases={})
    save(office, task)
    office.event("task.verdict", task=task_id, by=by, criterion=criterion, accept=accept, note=note.strip())
    return task


def mergeable(office: Office, task: dict) -> str | None:
    if task["status"] != "approved":
        return f"it is {task['status']}"
    if task.get("snapshot"):
        return "its delivery waits for a snapshot commit"
    pending = pending_verdicts(task)
    if pending:
        return f"a person has yet to judge {', '.join(c['id'] for c in pending)}"
    return None


def mark_merged(office: Office, by: str, task_id: str, commit: str) -> dict:
    task = load(office, task_id)
    task.update(status="merged", merged=commit, mergedAt=stamp(), lease=None, note="")
    save(office, task)
    office.event("task.merge", task=task_id, by=by, commit=commit)
    return task


def send_back(office: Office, by: str, task_id: str, note: str) -> dict:
    """The integrator returns an approved task: it no longer merges cleanly, or the merged tree fails the gate."""
    task = load(office, task_id)
    task.update(status="changes", note=note.strip())
    save(office, task)
    office.event("task.sendback", task=task_id, by=by, note=note.strip())
    return task


# --------------------------------------------------------------------------------------- work items
def items_path(office: Office, task_id: str) -> Path:
    return office.task_dir(task_id) / "items.json"


def items_add(office: Office, by: str, task_id: str, ids: list[str]) -> int:
    """A batch task's queue: many small units (assets of a batch) that several agents drain side by side."""
    load(office, task_id)
    table = read_json(items_path(office, task_id), {})
    added = 0
    for item in ids:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", item):
            raise CrewError(f"item id '{item}': letters, digits, `_`, `-`, `.`")
        if item not in table:
            table[item] = {"status": "todo", "agent": None, "until": None, "note": "", "tries": 0}
            added += 1
    write_json(items_path(office, task_id), table)
    office.event("items.add", task=task_id, by=by, count=added)
    return added


def items_next(office: Office, agent: str, task_id: str, count: int = 1) -> list[str]:
    table = read_json(items_path(office, task_id), {})
    minutes = office.config["lease"]["itemMinutes"]
    taken = [name for name, item in table.items() if item["status"] == "doing" and item["agent"] == agent
             and not expired(item["until"])]
    for name, item in table.items():
        if len(taken) >= count:
            break
        free = item["status"] == "todo" or (item["status"] == "doing" and expired(item["until"]))
        if free and name not in taken:
            item.update(status="doing", agent=agent, until=later(minutes * 60), tries=item["tries"] + 1)
            taken.append(name)
    write_json(items_path(office, task_id), table)
    return taken[:count]


def items_done(office: Office, agent: str, task_id: str, name: str, ok: bool, note: str = "") -> dict:
    table = read_json(items_path(office, task_id), {})
    item = table.get(name)
    if item is None:
        raise CrewError(f"{task_id} has no item {name}")
    if item["status"] != "doing" or item["agent"] != agent:
        raise CrewError(f"{name} is not {agent}'s (it is {item['status']}, {item['agent'] or 'nobody'}'s)")
    item.update(status="done" if ok else "failed", until=None, note=note.strip(), at=stamp())
    write_json(items_path(office, task_id), table)
    office.event("items.done", task=task_id, by=agent, item=name, ok=ok)
    return item


def items_retry(office: Office, by: str, task_id: str, names: list[str]) -> int:
    table = read_json(items_path(office, task_id), {})
    count = 0
    for name, item in table.items():
        if item["status"] == "failed" and (not names or name in names):
            item.update(status="todo", agent=None, until=None)
            count += 1
    write_json(items_path(office, task_id), table)
    office.event("items.retry", task=task_id, by=by, count=count)
    return count


def items_summary(office: Office, task_id: str) -> dict:
    table = read_json(items_path(office, task_id), {})
    summary = {"todo": 0, "doing": 0, "done": 0, "failed": 0}
    for item in table.values():
        status = "todo" if item["status"] == "doing" and expired(item["until"]) else item["status"]
        summary[status] += 1
    return summary
