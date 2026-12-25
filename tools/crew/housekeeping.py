"""Housekeeping: what the crew's work leaves behind in the team folder, and when it goes.

Each kind of leftover has one rule that says when nobody can need it any more:

    tmp/<agent>/           scratch of sessions and builds: a day after it was last written, while no session
                           of the agent runs
    out/<agent>/           logs, reports and captures: files two weeks old, once the agent holds no task and no
                           open task's brief names them
    office/log/<agent>/    session logs: after a month
    kits/<repository>/     all but the newest few; never one a lock file names or a build tree is configured
                           against
    src/<repository>/      a pinned source tree no kit, no build tree and no integration head stands on
    wt/<agent>/<repo>/     the worktree, with its build tree, of an agent that is retired or has not worked
                           for a month, when nothing uncommitted is in it (its next task makes it again)
    deliveries/<ID>/       the program a delivery's gate built for its reviewers, once the task is closed
    task/<ID> branches     of merged tasks, once no worktree is on them: their commits are in the
                           integration branch
    office/bin.*           copies an update of the installed tools could not remove

Nothing else is touched: no file of a repository, no build tree of an agent at work, nothing outside the
team folder, and nothing in it that the crew did not make. A link or a junction is removed, never followed.
`crew clean` shows or removes the leftovers; `crew dispatch`, `crew launch` and `crew merge` do it once a
day, so nothing has to be scheduled. The numbers are `housekeeping` in team.json (0 switches a rule off).
"""

from __future__ import annotations

import json
import os
import re
import stat
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Callable

from . import board, gitops, kit
from .office import INTEGRATOR, Office, Repo, git, merged, run
from .store import CrewError, FileLock, now, parse_stamp, read_json, stamp, write_json

DEFAULTS = {"everyHours": 24, "tmpHours": 24, "outDays": 14, "logDays": 30, "kits": 5, "idleDays": 30}
KINDS = ("tmp", "out", "log", "kit", "source", "delivery", "worktree", "branch", "tools")


@dataclass
class Leftover:
    kind: str
    name: str            # as shown: a path below the team folder, or `repository:branch`
    why: str
    remove: Callable[[], None] = field(repr=False)
    path: Path | None = None  # what is measured
    bytes: int = 0


def settings(office: Office) -> dict:
    return merged(DEFAULTS, office.config.get("housekeeping", {}))


# --------------------------------------------------------------------------------------- files
def linked(status: os.stat_result) -> bool:
    """A symbolic link or, on Windows, any reparse point (a junction is one): what it shows is elsewhere."""
    return stat.S_ISLNK(status.st_mode) or bool(getattr(status, "st_file_attributes", 0)
                                                & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def is_link(path: Path) -> bool:
    try:
        return linked(os.lstat(path))
    except OSError:
        return False


def remove_tree(path: Path) -> None:
    """Removes a file, or a folder with what is in it. A link is removed as a link: what it points to
    belongs to someone else."""
    if is_link(path):
        try:
            os.unlink(path)
        except OSError:
            os.rmdir(path)  # a junction, or a link to a folder on Windows
        return
    if path.is_dir():
        with os.scandir(path) as entries:
            inner = [Path(entry.path) for entry in entries]
        for child in inner:
            remove_tree(child)
        os.rmdir(path)
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except PermissionError:  # read-only, as git's object files are on Windows
        os.chmod(path, stat.S_IWRITE)
        os.unlink(path)


def scan(folder: Path) -> list[tuple[Path, os.stat_result]]:
    """Every file and link below `folder` with its own status; links are listed, not followed."""
    found = []
    pending = [str(folder)] if folder.is_dir() and not is_link(folder) else []
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    try:
                        status = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISDIR(status.st_mode) and not linked(status):
                        pending.append(entry.path)
                    else:
                        found.append((Path(entry.path), status))
        except OSError:
            continue
    return found


def measure(path: Path) -> tuple[int, float]:
    """(bytes, the time of the newest change) of a file or of everything in a folder."""
    try:
        status = os.lstat(path)
    except OSError:
        return 0, 0.0
    if linked(status) or not stat.S_ISDIR(status.st_mode):
        return status.st_size, status.st_mtime
    inner = scan(path)
    return (sum(item.st_size for _, item in inner),
            max([status.st_mtime] + [item.st_mtime for _, item in inner]))


def place(office: Office, path: Path, least: int = 3) -> Path | None:
    """Where `path` is below the team folder, None when it is not the team folder's own: outside it, less
    than `least` levels deep (`tmp/<agent>/x` is three), or reached through a link that leads elsewhere. The
    entry itself may be a link: that is removed, not followed."""
    root = office.root.resolve()
    target = path.parent.resolve() / path.name
    if not target.is_relative_to(root) or len(target.relative_to(root).parts) < least:
        return None
    return target.relative_to(root)


def shown(office: Office, path: Path) -> str:
    relative = place(office, path, 1)
    return relative.as_posix() if relative else path.as_posix()


def session_lock(office: Office, agent: str) -> FileLock:
    return FileLock(office.dir / "locks" / f"agent-{agent}.lock")


def session_runs(office: Office, agent: str) -> bool:
    if not (office.dir / "locks" / f"agent-{agent}.lock").exists():
        return False
    running = session_lock(office, agent)
    if not running.acquire(0):
        return True
    running.release()
    return False


def remover(office: Office, paths: list[Path], agent: str | None = None, within: Path | None = None,
            least: int = 3) -> Callable[[], None]:
    """Removes `paths` and, with `within`, the folders below it they leave empty; with `agent`, only while
    no session of that agent runs."""

    def remove() -> None:
        running = session_lock(office, agent) if agent else None
        if running and not running.acquire(0):
            raise CrewError(f"a session of {agent} is running")
        try:
            for path in paths:
                if place(office, path, least) is None:
                    raise CrewError(f"{path} is not the team folder's own")
                remove_tree(path)
            parents = {parent for path in paths for parent in path.parents
                       if within and parent != within and parent.is_relative_to(within)}
            for parent in sorted(parents, key=lambda parent: -len(parent.parts)):
                try:
                    os.rmdir(parent)  # only when nothing is left in it
                except OSError:
                    pass
        finally:
            if running:
                running.release()

    return remove


def children(folder: Path) -> list[Path]:
    return sorted(folder.iterdir()) if folder.is_dir() and not is_link(folder) else []


def agent_folders(office: Office, parent: Path) -> list[Path]:
    """The folders below `parent` that are agents' (the roster names them, retired ones too): a folder a
    person made beside them is not the crew's."""
    names = set(office.agents())
    return [folder for folder in children(parent) if folder.name in names and folder.is_dir()]


def detach(office: Office, repo: Repo, tree: Path, agent: str | None = None) -> None:
    """Takes a worktree away: its ignored files (a build tree) first, link by link and never through one,
    then the checkout as git does it. Refused while anything uncommitted is in it, while it holds commits no
    branch has, and, with `agent`, while a session of that agent runs."""
    if place(office, tree) is None:
        raise CrewError(f"{tree} is not the team folder's own")
    running = session_lock(office, agent) if agent else None
    if running and not running.acquire(0):
        raise CrewError(f"a session of {agent} is running")
    try:
        if gitops.status_entries(tree):
            raise CrewError("something uncommitted is in it")
        if not git("for-each-ref", "--count=1", "--contains", "HEAD", "refs/heads", cwd=tree, check=False).strip():
            raise CrewError("it holds commits that are on no branch")
        for name in gitops.ignored_entries(tree):
            remove_tree(tree / name.rstrip("/"))
        process = run(["git", "worktree", "remove", str(tree)], cwd=repo.worktree, check=False)
        if process.returncode != 0:
            reason = (process.stderr or process.stdout).strip().splitlines()
            raise CrewError(reason[-1] if reason else "git worktree remove failed")
    finally:
        if running:
            running.release()


# --------------------------------------------------------------------------------------- what is left behind
def at_work(tasks: list[dict]) -> set[str]:
    """The agents that hold a task or a review."""
    return {task["assignee"] for task in tasks if task["status"] in board.ACTIVE and task["assignee"]} | \
        {agent for task in tasks for agent in task.get("reviewLeases") or {}}


class Named:
    """What the briefs of open tasks name in the team folder: evidence that somebody will want to read, however old it
    is. An agent's whole folder is no evidence."""

    def __init__(self, office: Office, tasks: list[dict]) -> None:
        briefs = (board.brief_of(office, task["id"]) for task in tasks if task["status"] not in board.CLOSED)
        self.text = "\n".join(briefs).replace("\\", "/").casefold()
        self.root = office.root
        self.folders: dict[Path, bool] = {}

    def name(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix().casefold()

    def has(self, path: Path) -> bool:
        """It is named, or something in it."""
        return self.name(path) in self.text

    def folder(self, path: Path) -> bool:
        """It is named itself, not only something in it."""
        if path not in self.folders:
            self.folders[path] = bool(re.search(re.escape(self.name(path)) + r"(?!/?[\w-]|\.\w)", self.text))
        return self.folders[path]

    def keeps(self, file: Path, agents: Path) -> bool:
        """The file is named, or a folder around it in the folder that is an agent's."""
        around = (path for path in file.parents if path != agents and path.is_relative_to(agents))
        return self.has(file) or any(self.folder(path) for path in around)


def scratch(office: Office, rules: dict, named: Named) -> list[Leftover]:
    if rules["tmpHours"] <= 0:
        return []
    found = []
    cutoff = time.time() - rules["tmpHours"] * 3600
    for folder in agent_folders(office, office.root / "tmp"):
        if session_runs(office, folder.name):
            continue
        for entry in children(folder):
            size, changed = measure(entry)
            if changed < cutoff and not named.has(entry):
                found.append(Leftover("tmp", shown(office, entry), f"scratch, not written for {rules['tmpHours']} h",
                                      remover(office, [entry], folder.name), None, size))
    return found


def old_files(office: Office, kind: str, parent: Path, days: int, what: str, skip: set[str],
              named: Named) -> list[Leftover]:
    """The files of each agent's folder below `parent` that were last written `days` ago, but for what is named."""
    if days <= 0:
        return []
    found = []
    cutoff = time.time() - days * 86400
    for folder in agent_folders(office, parent):
        if folder.name in skip or session_runs(office, folder.name):
            continue
        old = sorted((path, status.st_size) for path, status in scan(folder)
                     if status.st_mtime < cutoff and not named.keeps(path, folder))
        if old:
            found.append(Leftover(kind, f"{shown(office, folder)} ({len(old)} file(s))", f"{what}, {days} days old",
                                  remover(office, [path for path, _ in old], folder.name, folder), None,
                                  sum(size for _, size in old)))
    return found


def configured(office: Office) -> str:
    """What the build trees of every worktree were configured with: a kit or a source tree named there is
    in use until that tree configures again."""
    records = {tree / "build" / "crew-configure.json" for repo in office.repos() for tree in repo.checkouts()}
    records |= set((office.root / "wt").glob("*/*/build/crew-configure.json"))
    return "\n".join(json.dumps((read_json(record) or {}).get("arguments", [])) for record in sorted(records))


def kits(office: Office, rules: dict, in_use: str) -> list[Leftover]:
    found = []
    day_ago = time.time() - 86400
    for repo in office.repo_names():
        for item in kit.prunable(office, repo, rules["kits"]) if rules["kits"] > 0 else []:
            if f"/kits/{repo}/{item['name']}" in in_use:
                continue
            path = kit.kit_path(office, repo, item["name"])
            found.append(Leftover("kit", shown(office, path), f"older than the newest {rules['kits']}, in no lock "
                                  f"file", remover(office, [path]), None, item.get("bytes", 0)))
        for path in children(kit.kits_dir(office, repo)):
            if path.name.startswith(".") and path.name.endswith(".tmp"):  # a publish that did not finish
                size, changed = measure(path)
                if changed < day_ago:
                    found.append(Leftover("kit", shown(office, path), "a kit that was never finished",
                                          remover(office, [path]), None, size))
    return found


def present(office: Office) -> list[Repo]:
    """The repositories git still finds. One that a person moved or deleted is left alone with all that hangs on
    it, its worktrees above all: they may be the last copy of its files."""
    return [repo for repo in office.repos() if repo.there]


def sources(office: Office, in_use: str) -> list[Leftover]:
    found = []
    for repo in present(office):
        trees = [tree for tree in children(office.root / "src" / repo.name) if (tree / ".git").exists()]
        if not trees:
            continue
        needed = {item["commit"][:12] for item in kit.list_kits(office, repo.name)} | {repo.head()[:12]}
        for tree in trees:
            if tree.name in needed or f"/src/{repo.name}/{tree.name}" in in_use or gitops.status_entries(tree):
                continue

            def remove(tree=tree, repo=repo) -> None:
                detach(office, repo, tree)

            found.append(Leftover("source", shown(office, tree), f"no kit of {repo.name} is built from it", remove,
                                  tree))
    return found


def deliveries(office: Office, tasks: list[dict]) -> list[Leftover]:
    closed = {task["id"] for task in tasks if task["status"] in board.CLOSED}
    return [Leftover("delivery", shown(office, path), "its task is closed", remover(office, [path], least=2), path)
            for path in children(office.root / "deliveries")
            if path.name.removeprefix(".").removesuffix(".tmp") in closed]  # also a copy that was not finished


def last_work(name: str, record: dict, tasks: list[dict]) -> str:
    """When an agent last did anything the office saw: a session of the launcher, or a task or a review
    of a session someone started by hand."""
    moments = [record.get("lastRun"), record.get("added")]
    moments += [task.get("updated") for task in tasks if task["assignee"] == name]
    moments += [review.get("at") for task in tasks for review in task.get("reviews", []) if review.get("by") == name]
    return max((moment for moment in moments if moment), key=parse_stamp, default=stamp())


def worktrees(office: Office, rules: dict, tasks: list[dict]) -> list[Leftover]:
    """Worktrees nobody works in: an agent's next task makes its worktree again, at the price of a build."""
    busy = at_work(tasks)
    idle_since = now() - timedelta(days=rules["idleDays"])
    found = []
    for name, record in office.agents().items():
        if name == INTEGRATOR or name in busy:
            continue
        if record.get("retired"):
            why = f"{name} is retired"
        elif rules["idleDays"] > 0 and parse_stamp(last_work(name, record, tasks)) < idle_since:
            why = f"{name} has not worked for {rules['idleDays']} days"
        else:
            continue
        if session_runs(office, name):
            continue
        for repo in present(office):
            tree = office.worktree(name, repo.name)
            if not (tree / ".git").exists() or gitops.status_entries(tree):
                continue  # something uncommitted: a person looks at it first

            def remove(tree=tree, repo=repo, name=name) -> None:
                detach(office, repo, tree, name)

            found.append(Leftover("worktree", shown(office, tree), why, remove, tree))
    return found


def branches(office: Office, tasks: list[dict]) -> list[Leftover]:
    found = []
    for repo in present(office):
        mine = [task for task in tasks if task["repo"] == repo.name and task["status"] == "merged"]
        if not mine:
            continue
        done = set(git("branch", "--merged", repo.integration, "--format=%(refname:short)",
                       cwd=repo.worktree).splitlines())
        held = {line[len("branch refs/heads/"):] for line in
                git("worktree", "list", "--porcelain", cwd=repo.worktree).splitlines()
                if line.startswith("branch refs/heads/")}
        for task in mine:
            branch = task["branch"]
            if branch not in done or branch in held or branch == repo.integration \
                    or branch in repo.config["protected"]:
                continue

            def remove(branch=branch, repo=repo) -> None:
                git("branch", "-d", branch, cwd=repo.worktree)

            found.append(Leftover("branch", f"{repo.name}:{branch}", f"{task['id']} is merged", remove))
    return found


def tools(office: Office) -> list[Leftover]:
    """Copies of the installed tools that an update could not remove (a file of them was in use)."""
    day_ago = time.time() - 86400
    found = []
    for path in children(office.dir):
        if path.name.startswith(("bin.new.", "bin.old.")):
            size, changed = measure(path)
            if changed < day_ago:
                found.append(Leftover("tools", shown(office, path), "a copy of the tools an update left",
                                      remover(office, [path], least=2), None, size))
    return found


def find(office: Office, kinds: list[str] | None = None) -> list[Leftover]:
    rules = settings(office)
    tasks = board.all_tasks(office)
    kinds = list(kinds or KINDS)
    in_use = configured(office) if {"kit", "source"} & set(kinds) else ""
    named = Named(office, tasks)
    finders = {"tmp": lambda: scratch(office, rules, named),
               "out": lambda: old_files(office, "out", office.root / "out", rules["outDays"], "output",
                                        at_work(tasks), named),
               "log": lambda: old_files(office, "log", office.dir / "log", rules["logDays"], "session logs", set(),
                                        named),
               "kit": lambda: kits(office, rules, in_use), "source": lambda: sources(office, in_use),
               "delivery": lambda: deliveries(office, tasks),
               "worktree": lambda: worktrees(office, rules, tasks), "branch": lambda: branches(office, tasks),
               "tools": lambda: tools(office)}
    found: list[Leftover] = []
    for kind in kinds:
        found += finders[kind]()
    for item in found:
        if item.path is not None and not item.bytes:
            item.bytes = measure(item.path)[0]
    return found


def clean(office: Office, by: str, kinds: list[str] | None = None) -> tuple[list[Leftover], list[tuple[Leftover, str]]]:
    """Removes what `find` finds. Returns what went, and what stayed with the reason."""
    removed, kept = [], []
    for item in find(office, kinds):
        try:
            item.remove()
            removed.append(item)
        except (CrewError, OSError) as error:
            lines = str(error).strip().splitlines()
            kept.append((item, lines[-1] if lines else type(error).__name__))
    if removed:
        with office.change():
            office.event("clean", by=by, removed=[item.name for item in removed][:200],
                         bytes=sum(item.bytes for item in removed), kept=len(kept))
    return removed, kept


def routine(office: Office) -> str | None:
    """The same, once in `everyHours`, from the commands the crew's work passes anyway. Returns what to
    tell, None when nothing happened."""
    rules = settings(office)
    if rules["everyHours"] <= 0:
        return None
    record = office.dir / "housekeeping.json"
    last = (read_json(record) or {}).get("last")
    if last and parse_stamp(last) + timedelta(hours=rules["everyHours"]) > now():
        return None
    turn = FileLock(office.dir / "locks" / "housekeeping.lock")
    if not turn.acquire(0):
        return None
    try:
        write_json(record, {"last": stamp()})  # first: a failure is not tried again with every command
        try:
            removed, kept = clean(office, "routine")
        except (CrewError, OSError) as error:
            return f"housekeeping failed ({error}): see `crew clean --dry-run`"
    finally:
        turn.release()
    if not removed and not kept:
        return None
    text = f"housekeeping: removed {len(removed)} leftover(s), {megabytes(sum(item.bytes for item in removed))}"
    return text + (f"; {len(kept)} stayed (`crew clean --dry-run` shows them)" if kept else "")


def megabytes(size: int) -> str:
    return f"{size / 1048576:.0f} MiB" if size >= 10 * 1048576 else f"{size / 1048576:.1f} MiB"


def usage(office: Office) -> list[tuple[str, int]]:
    """How much each part of the team folder holds, whatever its age: where the space is."""
    parts = []
    for folder in children(office.root):
        if folder.name == "wt":
            for agent in children(folder):
                trees = [agent] if (agent / ".git").exists() else children(agent)
                parts += [(tree.relative_to(office.root).as_posix(), measure(tree)[0]) for tree in trees]
        else:
            parts.append((folder.name, measure(folder)[0]))
    return sorted(parts, key=lambda part: -part[1])
