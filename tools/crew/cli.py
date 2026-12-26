"""The crew's command line: `python tools/air.py crew ...` in the tools' repository, or the office's own
copy from anywhere.

Output is for an agent to read: short, plain, the next command where one follows. Refusals go to stderr as
`crew: reason` with exit code 1. `--json` where a machine reads the answer.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import (PROTOCOL, board, brief, buildtools, cores, dashboard, gates, gitops, housekeeping, kit, launch, limits,
               locks, loop, mail, models, probes, reading, scaffold, work)
from .office import INTEGRATOR, REPO_DEFAULTS, Office, git, repo_root
from .processes import Command
from .store import CrewError, read_json, read_text, stamp, write_json

REMIND_MINUTES = 25  # a session is told of its end by every command from here on
HERE = Path(__file__).resolve().parent
LOCAL_COMMANDS = {"init", "install"}  # these make the office's copy: they run from the checkout
SESSION_COMMANDS = {"run", "launch", "dispatch"}  # what these start goes on when whoever called them is gone
MANAGERS = ("director", INTEGRATOR)


def say(text: str = "") -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:  # a console code page that cannot show a character of a title or a path
        sys.stdout.buffer.write((text + "\n").encode("utf-8", "replace"))
        sys.stdout.flush()


def actor(office: Office, args, default: str | None = None) -> str:
    """Who runs the command. A person at a terminal, in no agent's worktree, acts as the director where a
    default allows it."""
    try:
        return office.whoami(getattr(args, "agent", None))
    except CrewError:
        if default and default in office.agents() and not getattr(args, "agent", None) \
                and not os.environ.get("AIR_CREW_AGENT"):
            return default
        raise


def manager(office: Office, args) -> str:
    name = actor(office, args, "director")
    office.require_role(name, *MANAGERS)
    return name


def worktree_of(office: Office, agent: str, repo: str) -> Path:
    path = office.worktree(agent, repo)
    if not (path / ".git").exists():
        raise CrewError(f"{agent} has no worktree of {repo} yet (`crew next` or `crew launch` makes it)")
    return path


def file_text(path: str) -> str:
    text = sys.stdin.read().lstrip("\ufeff") if path == "-" else read_text(Path(path))
    if text is None:
        raise CrewError(f"{path}: no such file")
    return text


def session_repo(office: Office, args) -> str | None:
    """The repository a session works in: named, else the one the caller stands in."""
    given = getattr(args, "repo", None)
    if given:
        return office.repo(given).name
    return office.here if office.here in office.repo_names() else None


def machine_settings(office: Office, name: str, args) -> None:
    machine = office.machine()
    machine.setdefault("buildSlots", 2)
    machine.setdefault("generator", "")
    if getattr(args, "cmake_arg", None):
        machine.setdefault("cmakeArgs", {})[name] = list(args.cmake_arg)
    for pair in getattr(args, "env", None) or []:
        key, _, value = pair.partition("=")
        machine.setdefault("environment", {})[key] = value
    if getattr(args, "gpu_lock_dir", None):
        machine["gpuLockDir"] = Path(args.gpu_lock_dir).resolve().as_posix()
    write_json(office.dir / "machine.json", machine)


def cmd_machine(args) -> int:
    """This machine's settings: how many builds run side by side, what every configure of a repository
    gets, what launched agents find in their environment."""
    office = Office.find()
    machine = office.machine()
    changed = False
    if args.build_slots is not None:
        if args.build_slots < 1:
            raise CrewError("at least one build slot")
        machine["buildSlots"], changed = args.build_slots, True
    if args.cores:
        machine["cores"], changed = args.cores, True
    if args.generator is not None:
        machine["generator"], changed = args.generator, True
    if args.gpu_lock_dir:
        machine["gpuLockDir"], changed = Path(args.gpu_lock_dir).resolve().as_posix(), True
    for pair in args.env or []:
        key, _, value = pair.partition("=")
        machine.setdefault("environment", {})[key] = value
        changed = True
    if args.cmake_arg is not None or args.add_cmake_arg:
        repo = office.pick_repo(args.repo).name
        arguments = machine.setdefault("cmakeArgs", {})
        current = [a for a in (args.cmake_arg if args.cmake_arg is not None else arguments.get(repo, [])) if a]
        for argument in args.add_cmake_arg or []:  # the same variable again replaces its value
            name = argument.split("=", 1)[0]
            current = [a for a in current if a.split("=", 1)[0] != name] + [argument]
        arguments[repo], changed = current, True
    if changed:
        manager(office, args)
        write_json(office.dir / "machine.json", machine)
        with office.change():
            office.event("machine", by="director")
    say(json.dumps(machine, indent=2))
    if changed and (args.cmake_arg is not None or args.add_cmake_arg):
        say("each worktree configures again at its next build")
    return 0


# --------------------------------------------------------------------------------------- setting up
def cmd_init(args) -> int:
    checkout = repo_root()
    if checkout is None:
        raise CrewError("run `crew init` inside the repository that holds tools/crew")
    described = read_json(checkout / "crew.json", {})
    name = args.name or described.get("name") or "engine"
    integration = args.integration or described.get("integration") or REPO_DEFAULTS["integration"]
    if integration in described.get("protected", REPO_DEFAULTS["protected"]):
        raise CrewError(f"'{integration}' is protected: the integration branch is one agents' work merges into")
    root = Path(args.root).resolve()
    office = Office(root, checkout, name)
    for folder in ("office/tasks", "office/mail", "office/locks", "office/log", "wt", "kits", "out", "tmp"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    record = gitops.register_repo(office, name, checkout, integration, args.start)
    state = office.state() or {"protocol": PROTOCOL, "created": stamp(), "repositories": {}}
    state["repositories"][name] = record
    state.setdefault("tools", name)
    write_json(office.dir / "office.json", state)
    machine_settings(office, name, args)
    with office.change():
        agents = office.agents()
        for agent, role in (("director", "director"), (INTEGRATOR, INTEGRATOR)):
            agents.setdefault(agent, {"role": role, "vendor": args.director_vendor, "model": "", "added": stamp()})
        office.save_agents(agents)
        office.event("office.init", root=root.as_posix(), repo=name, integration=integration)
    version = gitops.install_tools(office, source=checkout)
    say(f"office ready at {office.dir.as_posix()} (tools {version[:10]}); repository '{name}' integrates on "
        f"{integration} in {record['worktree']}")
    say(f"next: `{brief.crew_command(office)} agent add NAME --role ROLE --vendor VENDOR`, then "
        f"`task new` or `plan apply`; `repo add` or `repo new` brings another repository in")
    return 0


def cmd_install(args) -> int:
    office = Office.find()
    version = gitops.install_tools(office, source=office.checkout if args.from_worktree else None)
    with office.change():
        office.event("office.install", version=version)
    say(f"installed {version} into {(office.dir / 'bin').as_posix()}")
    return 0


def retire_repo(office: Office, name: str) -> int:
    """Takes a repository off the board, one that was deleted or that the crew works in no longer. Its files, its
    branches and what its tasks recorded stay as they are."""
    if name not in office.repo_names():
        raise CrewError(f"'{name}' is no repository the crew works in ({', '.join(office.repo_names())})")
    if name == office.tools_repo().name:
        raise CrewError(f"'{name}' holds the crew's own tools")
    users = [repo.name for repo in office.repos() if any(used["repo"] == name for used in repo.uses())]
    if users:
        raise CrewError(f"{', '.join(users)} is built on '{name}'")
    with office.change():
        still = [t["id"] for t in board.all_tasks(office)
                 if t["repo"] == name and t["status"] not in ("merged", "cancelled")]
        if still:
            raise CrewError(f"'{name}' has open tasks: {', '.join(still)} (`crew task cancel ID --note WHY`)")
        state = office.state()
        state["repositories"][name]["retired"] = stamp()
        write_json(office.dir / "office.json", state)
        office.event("repo.retire", repo=name)
    say(f"repository '{name}' is retired: its tasks keep their records, and `crew repo add {name}` brings it back")
    return 0


def cmd_repo(args) -> int:
    office = Office.find()
    if args.action == "list":
        for repo in office.repos():
            if not repo.there:
                say(f"{repo.name:<12} {repo.integration}@GONE  {repo.worktree.as_posix()}  (`crew repo retire "
                    f"{repo.name}` takes it off the board)")
                continue
            rules = "" if repo.config["described"] else "  (no crew.json on its integration branch: no rules apply)"
            uses = ", ".join(used["repo"] for used in repo.uses())
            say(f"{repo.name:<12} {repo.integration}@{repo.head()[:10]}  {repo.worktree.as_posix()}"
                + (f"  uses {uses}" if uses else "") + rules)
        return 0
    manager(office, args)
    if not args.name or not re.fullmatch(r"[a-z][a-z0-9-]{1,30}", args.name):
        raise CrewError("a repository's name: lower-case letters, digits and `-`")
    if args.action == "retire":
        return retire_repo(office, args.name)
    if args.name in office.repo_names():
        raise CrewError(f"'{args.name}' is registered")
    if args.action == "new":
        if not args.path:
            raise CrewError("`crew repo new NAME --path DIR`: where the new repository goes")
        checkout = Path(args.path).resolve()
        settings = scaffold.new_repository(office, args.name, checkout, args.template, args.title or args.name)
        if not args.cmake_arg:  # the template's arguments, and those of the tools' repository it asks to share
            shared = [a for a in office.machine().get("cmakeArgs", {}).get(office.tools_repo().name, [])
                      if a.startswith(tuple(settings.get("inheritCmakeArgs", [])) or ("\0",))]
            args.cmake_arg = settings.get("cmakeArgs", []) + shared
        say(f"made {checkout.as_posix()} from the '{args.template}' template (one commit on main)")
    else:
        checkout = repo_root(Path(args.path) if args.path else None)
        if checkout is None:
            raise CrewError(f"{args.path or Path.cwd()} is not inside a git checkout")
    described = read_json(checkout / "crew.json", {})
    integration = args.integration or described.get("integration") or REPO_DEFAULTS["integration"]
    record = gitops.register_repo(office, args.name, checkout, integration, args.start)
    with office.change():
        state = office.state()
        state["repositories"][args.name] = record
        write_json(office.dir / "office.json", state)
        machine_settings(office, args.name, args)
        office.event("repo.add", repo=args.name, checkout=checkout.as_posix(), integration=integration)
    say(f"repository '{args.name}' integrates on {integration} in {record['worktree']}")
    return 0


def cmd_doctor(args) -> int:
    try:
        office = Office.find()
    except CrewError:
        office = None
    bad = 0
    for name, ok, detail in launch.doctor(office):
        say(f"{'ok  ' if ok else 'MISS'} {name}: {detail}")
        bad += 0 if ok or name in ("gemini", "ninja") or name.startswith("repository") else 1
    return 0 if bad == 0 else 1


def cmd_status(args) -> int:
    office = Office.find()
    if args.json:
        view = dashboard.snapshot(office)
        say(json.dumps({"repositories": view["heads"], "agents": view["agents"], "tasks": view["tasks"],
                        "gpu": view["gpu"], "kits": view["kits"]}, indent=2))
    else:
        say(dashboard.status_text(office, args.all))
    return 0


def cmd_board(args) -> int:
    office = Office.find()
    say(str(dashboard.write_board(office, Path(args.out) if args.out else None)))
    return 0


def cmd_events(args) -> int:
    office = Office.find()
    events = [e for e in office.events() if not args.task or e.get("task") == args.task]
    for event in events[-args.last:]:
        rest = {k: v for k, v in event.items() if k not in ("at", "kind")}
        say(f"{event['at'][:19]} {event['kind']:<16} {json.dumps(rest, ensure_ascii=False)}")
    return 0


# --------------------------------------------------------------------------------------- agents
def cmd_agent_add(args) -> int:
    office = Office.find()
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,30}", args.name):
        raise CrewError("an agent's name: lower-case letters, digits and `-` (role-vendor-number reads well)")
    office.role(args.role)
    if args.vendor not in office.config["vendors"]:
        raise CrewError(f"unknown vendor '{args.vendor}' (team.json: {', '.join(office.config['vendors'])})")
    for name in args.repos or []:
        office.repo(name)
    with office.change():
        agents = office.agents()
        if args.name in agents and not agents[args.name].get("retired"):
            raise CrewError(f"{args.name} exists")
        agents[args.name] = {"role": args.role, "vendor": args.vendor, "model": args.model or "",
                             "options": list(args.option or []), "auto": bool(args.auto),
                             "repos": list(args.repos or []), "added": stamp()}
        office.save_agents(agents)
        office.event("agent.add", agent=args.name, role=args.role, vendor=args.vendor)
    where = [repo.name for repo in office.repos() if repo.domain(args.role) is not None
             and (not args.repos or repo.name in args.repos)]
    if args.role in MANAGERS or args.role == "review":
        works = "; it works in " + (", ".join(args.repos) if args.repos else "every repository")
    else:
        works = f"; its role has work in {', '.join(where)}" if where else \
            "; its role has no domain in any repository yet (crew.json `domains`)"
    say(f"{args.name}: {args.role} on {args.vendor}{works}")
    say(f"start it: `{brief.crew_command(office)} launch {args.name}` (`--dry-run` prints its prompt and command)")
    return 0


def cmd_agent_edit(args) -> int:
    office = Office.find()
    with office.change():
        agents = office.agents()
        if args.name not in agents or agents[args.name].get("retired"):
            raise CrewError(f"unknown agent {args.name}")
        record = agents[args.name]
        if args.model is not None:
            record["model"] = args.model
        if args.option is not None:
            record["options"] = [option for option in args.option if option]
        if args.auto or args.manual:
            record["auto"] = bool(args.auto)
        if args.repos is not None:
            for name in args.repos:
                office.repo(name)
            record["repos"] = list(args.repos)
        office.save_agents(agents)
        office.event("agent.edit", agent=args.name)
    say(f"{args.name}: model {record.get('model') or '(what its task needs)'}, options "
        f"{' '.join(record.get('options') or []) or '(none)'}, {'auto' if record.get('auto') else 'started by hand'}, "
        f"repositories {', '.join(record.get('repos') or []) or 'any'}")
    return 0


def cmd_agent_retire(args) -> int:
    office = Office.find()
    manager(office, args)
    with office.change():
        agents = office.agents()
        if args.name not in agents:
            raise CrewError(f"unknown agent {args.name}")
        held = [t["id"] for t in board.all_tasks(office) if t["assignee"] == args.name and t["status"] in board.ACTIVE]
        if held:
            raise CrewError(f"{args.name} still holds {', '.join(held)}: release or finish them first")
        agents[args.name]["retired"] = stamp()
        agents[args.name]["auto"] = False
        office.save_agents(agents)
        office.event("agent.retire", agent=args.name)
    say(f"{args.name} retired (`crew clean` takes its worktrees once nothing uncommitted is in them)")
    return 0


def cmd_agents(args) -> int:
    office = Office.find()
    for name, record in office.agents().items():
        flags = " retired" if record.get("retired") else " auto" if record.get("auto") else ""
        repos = ",".join(record.get("repos") or []) or "any"
        say(f"{name:<18} {record['role']:<16} {record['vendor']:<7} {record.get('model') or '-':<10} "
            f"{repos}{flags}")
    return 0


# --------------------------------------------------------------------------------------- tasks
def cmd_task_new(args) -> int:
    office = Office.find()
    by = manager(office, args)
    repo = office.pick_repo(args.repo)
    text = file_text(args.brief_file) if args.brief_file else (args.brief or "")
    with office.change():
        task = board.new_task(office, by, args.role, args.title, repo=repo.name, paths=args.paths,
                              accept=args.accept, brief=text, deps=args.deps, reads=args.reads,
                              priority=args.priority, risk=args.risk, kind=args.kind, vendors=args.vendors,
                              ready=not args.draft, force=args.force, strict=args.strict, effort=args.effort,
                              difficulty=args.difficulty, bulk=args.bulk, readers=args.readers,
                              evidence=args.evidence)
        hit = board.collision(office, task, board.all_tasks(office))
    say(f"{task['id']} {task['status']} in {repo.name}: {task['title']}")
    tell_heavy(office, [task["id"]])
    if hit:
        say(f"note: it starts after {hit[0]['id']}, which holds {hit[2]} (meets {hit[1]})")
    return 0


def tell_heavy(office: Office, ids: list[str]) -> None:
    """What will make a new task dear, said while it still costs nothing to change."""
    for task_id in ids:
        for note in board.heavy(board.load(office, task_id)["accept"], board.brief_of(office, task_id)):
            say(f"note: {task_id} is heavy: {note}")


def cmd_propose(args) -> int:
    """Any agent may say what should be done: a bug with its reproduction, a follow-up, work it met outside
    its own task. It becomes a draft that the director reads, corrects and makes ready (or cancels)."""
    office = Office.find()
    by = actor(office, args, "director")
    repo = office.pick_repo(args.repo)
    text = file_text(args.brief_file) if args.brief_file else (args.brief or "")
    if args.kind == "bug" and not text.strip():
        raise CrewError("a bug needs its reproduction in the brief: the commit, the exact command, what was "
                        "expected and what happened")
    with office.change():
        task = board.new_task(office, by, args.role, args.title, repo=repo.name, paths=args.paths,
                              accept=args.accept, brief=text, deps=args.deps, reads=args.reads,
                              priority=args.priority, risk=args.risk, kind=args.kind, vendors=args.vendors,
                              ready=False, strict=args.strict, effort=args.effort, difficulty=args.difficulty,
                              bulk=args.bulk, readers=args.readers, evidence=args.evidence)
        same = board.alike(office, task)
        mail.send(office, by, "director", f"proposed {task['id']} ({args.kind}, {repo.name}, for {args.role}): "
                                          f"{task['title']}. `task show {task['id']}`, then `task ready` or "
                                          f"`task cancel`.", task=task["id"])
    say(f"{task['id']} proposed in {repo.name} (a draft until the director makes it ready): {task['title']}")
    for other in same[:3]:
        say(f"note: {other['id']} ({other['status']}) may be the same: {other['title']}")
    return 0


def cmd_task_list(args) -> int:
    office = Office.find()
    for task in board.all_tasks(office):
        if (args.status and task["status"] != args.status) or (args.role and task["role"] != args.role) \
                or (args.repo and task["repo"] != args.repo):
            continue
        if not args.all and not args.status and task["status"] in board.CLOSED:
            continue
        say(f"{task['id']:<8} {task['status']:<9} P{task['priority']} {task['repo']:<10} {task['role']:<16} "
            f"{task['assignee'] or '-':<18} {task['title']}")
    return 0


def cmd_task_show(args) -> int:
    office = Office.find()
    task = board.load(office, args.id)
    if args.json:
        say(json.dumps(task, indent=2, ensure_ascii=False))
        return 0
    say(f"{task['id']} [{task['status']}] {task['title']}")
    say(f"repository {task['repo']} | role {task['role']} | kind {task['kind']} | priority {task['priority']} | "
        f"risk {task['risk']} | difficulty {models.difficulty(office, task)}"
        f"{', much to read' if task.get('bulk') else ''} | readers {board.readers_needed(office, task)} | "
        f"assignee {task['assignee'] or '-'} | "
        f"branch {task['branch'] or '-'}")
    say("paths: " + ", ".join(task["paths"]))
    if task["deps"]:
        say("deps: " + ", ".join(task["deps"]))
    if task["reads"]:
        say("reads: " + ", ".join(task["reads"]))
    if task.get("strict"):
        say("keeps as it is: " + ", ".join(task["strict"]))
    if task["note"]:
        say("note: " + task["note"])
    if task["status"] == "merged":
        say(f"merged: {task['merged'][:10]} at {task['mergedAt'][:16]}")
    shown = board.evidence_of(office, args.id)
    if shown:
        say("evidence: " + ", ".join(path.as_posix() for path in shown))
    cost = task.get("cost")
    if cost or task.get("sessions"):
        cost = cost or {}
        say(f"spent: {task.get('sessions', 0)} session(s) of its author, {task.get('reviewSessions', 0)} of "
            f"reviewers; " + loop.spent_text(cost.get("seconds", 0), cost, cost.get("usd")))
    say("acceptance:")
    say("\n".join(brief.acceptance_lines(task)))
    for review in task["reviews"]:
        said = [f"{len(review[key])} {word}" for key, word in (("findings", "finding(s)"), ("notes", "note(s)"),
                                                                ("settled", "settled")) if review.get(key)]
        say(f"review {review['n']}: {review['verdict']} by {review['by']} ({review['vendor']}) at {review['at'][:16]}"
            + (f", {', '.join(said)}" if said else ""))
    for name, finding in board.open_findings(office, task).items():
        say(f"open: {name} {finding['title']}")
    text = board.brief_of(office, args.id).strip()
    if text:
        say("\nbrief:\n" + text)
    say(f"\nfiles: {office.task_dir(args.id).as_posix()}")
    return 0


def cmd_task_move(args) -> int:
    office = Office.find()
    by = manager(office, args)
    with office.change():
        if args.move == "release":
            previous = board.load(office, args.id)["assignee"]
            task = board.release(office, by, args.id, args.note or "", getattr(args, "vendors", None))
        elif args.move == "done":
            previous = None
            task = board.done(office, by, args.id, args.commit, args.note or "")
        else:
            previous = None
            task = board.set_status(office, by, args.id, {"cancel": "cancelled"}.get(args.move, args.move),
                                    args.note or "")
    if previous:  # free the branch for whoever continues: git allows a branch in one worktree only
        worktree = office.worktree(previous, task["repo"])
        if (worktree / ".git").exists() and gitops.current_branch(worktree) == task["branch"]:
            if gitops.is_dirty(worktree):
                gitops.commit_all(worktree, gitops.commit_message(task, "work in progress when the task was released"))
            if not gitops.is_dirty(worktree):
                git("switch", "--detach", cwd=worktree)
    say(f"{task['id']} is {task['status']}")
    if args.move == "release" and getattr(args, "vendors", None):
        takers = [name for name, record in office.agents().items() if not record.get("retired")
                  and record["role"] == task["role"] and record["vendor"] in task["vendors"]]
        say(f"{' or '.join(takers)} takes it up next (`run --task {task['id']}`)" if takers else
            f"no agent of {' or '.join(task['vendors'])} holds role {task['role']}: `crew agent add NAME --role "
            f"{task['role']} --vendor {task['vendors'][0]}` gives it one")
    return 0


def cmd_task_edit(args) -> int:
    office = Office.find()
    by = manager(office, args)
    with office.change():
        task = board.load(office, args.id)
        # What a task asks for stands still while someone works on it or reads its delivery. Between two
        # sessions the director may ask for less, or say it better: the next one reads the brief anew. Where
        # the work happens (paths, dependencies) is settled once it has begun.
        started = task["status"] not in ("draft", "ready")
        asks = any((args.title, args.accept, args.risk, args.effort, args.difficulty, args.brief_file))
        where = any((args.paths, args.deps is not None, args.reads is not None))
        idle = task["status"] in ("doing", "changes", "blocked") and not task.get("handIn") \
            and not board.reviewing(task) and not housekeeping.session_runs(office, task["assignee"])
        if started and args.vendors is not None and task["status"] not in ("merged", "cancelled"):
            raise CrewError(f"{args.id} is {task['status']}: `crew task release {args.id} --vendors ...` hands it "
                            f"to an agent of another vendor, with its branch")
        if started and (where or ((asks or args.readers) and not idle) or task["status"] in ("merged", "cancelled")):
            raise CrewError(f"{args.id} is {task['status']}: what it asks for (`--accept`, `--brief-file`, `--risk`, "
                            f"`--effort`, `--difficulty`, `--readers`, `--title`) changes between two sessions of its "
                            f"agent, where it works (`--paths`, `--deps`, `--reads`) only before it starts; "
                            f"`--strict`, `--priority` and `--evidence` until it is closed")
        shown = board.check_evidence(args.evidence, board.evidence_of(office, args.id))
        if args.vendors is not None:
            task["vendors"] = board.check_vendors(office, args.vendors)
        if args.title:
            task["title"] = args.title
        if args.paths:
            task["paths"] = board.validate_paths(office, task["repo"], task["role"], args.paths, args.force)
        if args.accept:
            before, task["accept"] = task["accept"], board.parse_accept(args.accept)
            same = {criterion["id"] for criterion in task["accept"] if criterion in before}
            task["verdicts"] = {name: said for name, said in task["verdicts"].items() if name in same}
        if args.deps is not None:
            task["deps"] = args.deps
        if args.reads is not None:
            task["reads"] = args.reads
        if args.priority is not None:
            task["priority"] = args.priority
        if args.risk:
            task["risk"] = args.risk
        if args.effort:
            task["effort"] = args.effort
        if args.difficulty:
            task["difficulty"] = args.difficulty
        if args.bulk is not None:
            task["bulk"] = args.bulk
        if args.readers:
            task["readers"] = args.readers
        if started and asks and task["assignee"]:
            mail.send(office, by, task["assignee"], "what this task asks for has changed: read its brief anew",
                      task["id"])
        if args.strict is not None:
            kept = list(task.get("strict") or [])
            task["strict"] = board.check_strict(args.strict)
            if started and task["assignee"] and task["strict"] != kept:
                now = ", ".join(task["strict"]) or "nothing by its gate: a flagged value is the reviewers' to answer"
                mail.send(office, by, task["assignee"], f"what this task keeps as it is changed: {now}", task["id"])
        if shown:
            board.keep_evidence(office, args.id, shown)
            if started and task["assignee"]:
                names = ", ".join((board.evidence_dir(office, args.id) / path.name).as_posix() for path in shown)
                mail.send(office, by, task["assignee"], f"new evidence for this task: {names}", task["id"])
        board.save(office, task)
        kept = board.rewrite_brief(office, args.id, file_text(args.brief_file)) if args.brief_file else 0
        office.event("task.edit", task=args.id, by=by)
    say(f"{args.id} updated" + (f"; the {kept} decision(s) taken on it stay below its new brief (a brief with a "
                                f"section `{board.DECISIONS}` of its own replaces them)" if kept else ""))
    if args.accept or args.brief_file:
        tell_heavy(office, [args.id])
    return 0


def cmd_plan_apply(args) -> int:
    office = Office.find()
    by = manager(office, args)
    try:
        plan = json.loads(file_text(args.file))
    except ValueError as error:
        raise CrewError(f"{args.file}: not JSON ({error})") from error
    default = session_repo(office, args) or (office.repo_names()[0] if len(office.repo_names()) == 1 else None)
    with office.change():
        ids = board.apply_plan(office, by, plan, default)
    say("created " + ", ".join(ids))
    tell_heavy(office, ids)
    return 0


# --------------------------------------------------------------------------------------- an agent's loop
def manager_view(office: Office, agent: str) -> str:
    lines = [dashboard.status_text(office)]
    if office.agent(agent)["role"] == INTEGRATOR:
        ready = [t for t in board.all_tasks(office) if board.mergeable(office, t) is None]
        lines.append("\nmerge queue: " + (", ".join(f"{t['id']} ({t['repo']})" for t in ready) or "empty"))
        lines.append(f"`{brief.crew_command(office)} merge` merges what passes its repository's integration gate")
    return "\n".join(lines)


def cmd_next(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    if office.agent(agent)["role"] in MANAGERS:
        say(manager_view(office, agent))
        return 0
    taken = work.take(office, agent, session_repo(office, args), getattr(args, "id", None))
    say(brief.packet(office, agent, taken["task"], taken["action"], taken["mail"], taken["elsewhere"]))
    return 0


def cmd_brief(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    if office.agent(agent)["role"] in MANAGERS:
        say(manager_view(office, agent))
        return 0
    task, action = board.next_for(office, agent, session_repo(office, args))
    in_hand = action == "continue" or (action == "review" and agent in board.reviewing(task))
    text = brief.packet(office, agent, task if in_hand else None, action, mail.unread(office, agent))
    if not in_hand and task is not None:
        text += f"\nWaiting for you: {task['id']} ({action}). `{brief.crew_command(office)} next` takes it up.\n"
    say(text)
    return 0


def current_task(office: Office, agent: str) -> dict:
    task = board.current_of(board.all_tasks(office), agent)
    if task is None:
        raise CrewError(f"{agent} holds no task (`crew next`)")
    return task


def cmd_ack(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    with office.change():
        task = board.acknowledge(office, agent, current_task(office, agent)["id"])
    say(f"{task['id']}: pinned to what the integration branches hold now")
    return 0


def cmd_heartbeat(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    with office.change():
        task = board.touch(office, current_task(office, agent))
    say(f"{task['id']}: lease until {task['lease']['until'][:16]}")
    return 0


def cmd_excursion(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    with office.change():
        current = current_task(office, agent)["id"]
        if args.withdraw:
            task = board.drop_excursion(office, agent, current, args.path)
        else:
            task = board.add_excursion(office, agent, current, args.path, args.why or "")
    say(f"{task['id']}: {args.path} " + ("is no longer declared" if args.withdraw
                                         else "declared; the reviewer will judge it"))
    return 0


def cmd_block(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    with office.change():
        task = board.block(office, agent, current_task(office, agent)["id"], args.need)
        if "director" in office.agents():
            mail.send(office, agent, "director", f"blocked: {args.need}", task["id"], "question")
    say(f"{task['id']} blocked; the director has your question. Stop here.")
    return 0


def cmd_unblock(args) -> int:
    office = Office.find()
    by = manager(office, args)
    with office.change():
        task = board.unblock(office, by, args.id, args.note or "")
        mail.send(office, by, task["assignee"], f"unblocked: {args.note or 'go on'}", task["id"])
    say(f"{task['id']} returns to {task['assignee']}")
    return 0


def cmd_decide(args) -> int:
    office = Office.find()
    by = manager(office, args)
    text = " ".join(args.text)
    with office.change():
        task = board.decide(office, by, args.id, text)
        if task.get("assignee"):
            mail.send(office, by, task["assignee"], f"decided, now in the brief: {text}", task["id"])
    say(f"{task['id']}: the decision is in its brief, for its author and its reviewers")
    if len(task["rulings"]) >= 3:
        say(f"note: {len(task['rulings'])} decisions on one task by now. A brief that needs so many asks for too much, "
            f"or not clearly: rewrite it (`task edit {task['id']} --brief-file FILE --accept ...`), or `settle` what "
            f"there is")
    return 0


def cmd_settle(args) -> int:
    """The director takes a delivery as it stands, its open findings accepted."""
    office = Office.find()
    by = manager(office, args)
    task = board.load(office, args.id)
    repo = office.repo(task["repo"])
    if task.get("branch") and task.get("head"):
        tip = git("rev-parse", "--verify", "--quiet", f"refs/heads/{task['branch']}", cwd=repo.worktree, check=False)
        if tip and tip != task["head"]:
            raise CrewError(f"{args.id}: its branch has moved on to {tip[:10]} since the delivery {task['head'][:10]}: "
                            f"what is merged is what was judged")
    with office.change():
        accepted = list(board.open_findings(office, task))
        task = board.settle(office, by, args.id, args.note)
        if task.get("assignee"):
            mail.send(office, by, task["assignee"], f"accepted as delivered: {args.note}", task["id"])
    say(f"{task['id']} is approved as delivered at {task['head'][:10]}"
        + (f"; accepted as it is: {', '.join(accepted)}" if accepted else ""))
    tree = office.worktree(task["assignee"], repo.name)
    if tree.exists() and gitops.current_branch(tree) == task["branch"]:
        later = [name for _, name in gitops.status_entries(tree)]
        if later:  # work of a session after the delivery: nobody judged it, and it keeps the agent from new work
            say(f"note: {tree.as_posix()} holds {len(later)} change(s) made after that delivery, which are no part of "
                f"it: {', '.join(later[:6])}. Look at them before {task['assignee']} takes up another task")
    waits = board.mergeable(office, task)
    say(f"not merged yet: {waits}" if waits else f"`{brief.crew_command(office)} merge {task['id']}` merges it")
    return 0


def cmd_costs(args) -> int:
    say(dashboard.costs_text(Office.find(), args.all))
    return 0


def cmd_limits(args) -> int:
    """What is left on the vendors' accounts, and which model a new task would get now."""
    office = Office.find()
    for vendor in models.settings(office).get("vendors", {}) if args.fresh else ():
        limits.forget(office, vendor)
    for line in models.report(office):
        say(line)
    return 0


def cmd_read(args) -> int:
    """Has a new session that had no part in a change read it once: for work outside the board."""
    office, worktree = Office.find(), repo_root()
    if worktree is None:
        raise CrewError("stand in the repository whose change is to be read")
    here = Path.cwd().resolve()
    paths = [Path(os.path.relpath(here / path, worktree)).as_posix() for path in args.paths]  # as the caller sees them
    text = reading.change(worktree, args.base, args.commit, paths)
    if not text.strip():
        named = args.commit or args.base or args.paths
        raise CrewError("no change to read: " + ("what you named is empty" if named else
                                                 "nothing is uncommitted here (`--base BRANCH`, `--commit SHA`)"))
    if len(text) > reading.LARGEST:
        raise CrewError(f"{len(text) // 1000} thousand characters are too much for one reading: name the paths that "
                        f"matter, or give the work to the crew")
    calls = "codex" if "CODEX_THREAD_ID" in os.environ else "claude" if "CLAUDECODE" in os.environ else ""
    said = reading.read(office, worktree, text, args.about, calls, args.difficulty, args.vendor)
    say(f"{said['model']} read {text.count(chr(10))} lines of changes in "
        + loop.spent_text(said["seconds"], said["tokens"], said["costUsd"]))
    say(f"it gave no reading: {said['why']} (log: {said['log']})" if said["why"] else said["tail"].strip())
    return 1 if said["why"] else 0


def cmd_gate(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    task = board.current_of(board.all_tasks(office), agent)
    if task:
        repo = office.repo(task["repo"])
        worktree = worktree_of(office, agent, repo.name)
    else:  # no task in hand: check the tree the caller stands in
        repo = office.pick_repo(getattr(args, "repo", None))
        if office.checkout is None:
            raise CrewError(f"{agent} holds no task and stands in no checkout")
        worktree = office.checkout
    # A session's own gate leaves the probes out: they wait for the GPU, and the gate that follows the
    # hand-in runs them whatever happens. `crew probe` is the one look at them a session takes.
    measure = args.probes or not launch.in_session(agent)
    record = gates.gate(office, repo, worktree, agent, task, "static" if args.static else "affected", measure)
    if task:
        gates.save_record(office, record)
    say(buildtools.report(record["steps"]))
    for line in probes.table(record["steps"]):
        say(line)
    if record["probes"] == "skipped":
        say("The probes of these files did not run here: the gate after your hand-in runs them. `probe` runs "
            "them now, once.")
    say(f"{'PASS' if record['ok'] else 'FAIL'} ({record['tier']} gate on {len(record['files'])} changed file(s) "
        f"of {repo.name}, tools: {record['tools']})")
    return 0 if record["ok"] else 1


def cmd_probe(args) -> int:
    """Measures a tree with the repository's probes against the integration branch: the one of the caller's task,
    or the worktree the caller stands in where a person's session made it."""
    office = Office.find()
    own = office.in_own_worktree()
    agent = standing_checkout(office, args)[0] if own else actor(office, args)
    task = None if own else board.current_of(board.all_tasks(office), agent)
    if task:
        repo = office.repo(task["repo"])
        worktree = worktree_of(office, agent, repo.name)
    else:
        repo = office.pick_repo(getattr(args, "repo", None))
        if office.checkout is None:
            raise CrewError(f"{agent} holds no task and stands in no checkout")
        worktree = office.checkout
    if args.list:
        for probe in probes.definitions(repo):
            say(f"{probe['name']}: {probe['about'] or ' '.join(probe['run'][:4])} (for changes of "
                f"{', '.join(probe['when'])})")
        return 0
    files = gitops.changed_files(worktree, repo.integration)
    names = args.names or ([probe["name"] for probe in probes.definitions(repo)] if args.all else None)
    steps = probes.run_for_change(office, repo, worktree, agent, task, files, names)
    if not steps:
        say("No probe is called for by the files you changed. `probe --list` names them, `probe NAME` runs one.")
        return 0
    say(buildtools.report(steps))
    for line in probes.table(steps):
        say(line)
    flagged = probes.flags(steps)
    ok = all(item["ok"] for item in steps)
    say(("PASS" if ok else "FAIL") + (f"; flagged: {', '.join(flagged)}. Say in your report what moved them and "
                                      f"why that is intended: the reviewer has to answer each." if flagged else ""))
    return 0 if ok else 1


def cmd_deliver(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    task = current_task(office, agent)
    repo = office.repo(task["repo"])
    worktree = worktree_of(office, agent, repo.name)
    if gitops.current_branch(worktree) != task["branch"]:
        raise CrewError(f"{worktree} is on {gitops.current_branch(worktree)}, not {task['branch']}")
    report = file_text(args.report)
    problems = board.check_report(task, report)
    if problems:
        raise CrewError("the report is incomplete:\n  " + "\n  ".join(problems))
    # A gate that has passed on this very tree is not run again: `crew gate`, then `crew deliver`, is one
    # build and one test run, not two.
    last = gates.last_record(office, task["id"])
    passed = (last is not None and last["ok"] and last["tier"] == "affected"
              and last.get("probes") != "skipped"
              and last["fingerprint"] == gitops.fingerprint(worktree)
              and last["base"] == gitops.merge_base(worktree, repo.integration))
    if not passed and not args.now and launch.in_session(agent):
        # A session that waits for a build and a test run reads its whole context again at every look at
        # them. Inside one, only the checks that take seconds run now; the rest runs when the session has
        # ended, outside it (`launch.after_run`).
        record = gates.gate(office, repo, worktree, agent, task, "static")
        gates.save_record(office, record)
        say(buildtools.report(record["steps"]))
        if not record["ok"]:
            say("FAIL: not handed in. Fix what the checks report and deliver again.")
            return 1
        with office.change():
            board.hand_in(office, agent, task["id"], report, gitops.fingerprint(worktree))
        say(f"{task['id']} is handed in. End your session now: the harness commits your tree as it then is, "
            f"builds and tests it, and passes it to review. Do not wait for that and do not look for its "
            f"result: if a step fails, the task comes back to you with the step and its log.")
        return 0
    pending = None
    entries = gitops.status_entries(worktree)
    if entries:
        if gitops.commit_all(worktree, gitops.commit_message(task)) is None:
            pending = [path for _, path in entries]
    if passed:
        # What was committed above is the tree the gate checked; the record follows it to its commit.
        record = {**last, "fingerprint": gitops.fingerprint(worktree), "reused": last["file"], "at": stamp()}
        say(f"The gate passed on this tree at {last['at']}: not run again.")
    else:
        record = gates.gate(office, repo, worktree, agent, task, "affected")
    gates.save_record(office, record)
    say(buildtools.report(record["steps"]))
    if not record["ok"]:
        say("FAIL: not delivered. Fix what the gate reports and deliver again.")
        return 1
    snapshot = {"fingerprint": record["fingerprint"], "files": pending} if pending else None
    if not snapshot:
        kit.keep_delivery(office, repo, task["id"], worktree, record.get("built") or [])
    with office.change():
        task = board.deliver(office, agent, task["id"], report, gitops.head(worktree), record, snapshot)
    say(f"{task['id']} delivered at {task['head'][:10]}" + (" (a snapshot commit is pending: your sandbox cannot "
                                                             "commit; the launcher or the integrator makes it)"
                                                             if snapshot else ""))
    say("It is in review now. Stop here, or run `next` for other work.")
    return 0


def cmd_review_start(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    with office.change():
        task = board.review_start(office, agent, args.id)
    gitops.detach_for_review(office, agent, task)
    say(brief.packet(office, agent, task, "review", []))
    return 0


def cmd_review(args) -> int:
    office = Office.find()
    agent = actor(office, args)
    text = file_text(args.file)
    with office.change():
        task = board.review_finish(office, agent, args.id, args.verdict, text)
        if args.verdict == "changes":
            mail.send(office, agent, task["assignee"], f"review {len(task['reviews'])}: findings to answer",
                      task["id"])
    say(f"{task['id']} is {task['status']} (review {len(task['reviews'])}: {args.verdict})")
    return 0


def cmd_verdict(args) -> int:
    office = Office.find()
    by = manager(office, args)
    with office.change():
        task = board.give_verdict(office, by, args.id, args.criterion, args.accept, args.note or "")
        if not args.accept:
            mail.send(office, by, task["assignee"], f"{args.criterion} rejected: {args.note or ''}", task["id"])
    say(f"{task['id']} {args.criterion}: {'accepted' if args.accept else 'rejected'}; the task is {task['status']}")
    return 0


def cmd_snapshot(args) -> int:
    office = Office.find()
    task = board.load(office, args.id)
    commit = gitops.snapshot(office, task)
    with office.change():
        task = board.load(office, args.id)
        task.update(head=commit, snapshot=None)
        board.save(office, task)
        office.event("task.snapshot", task=args.id, by=actor(office, args, INTEGRATOR), commit=commit)
    say(f"{args.id} committed as {commit[:10]}")
    return 0


def cmd_merge(args) -> int:
    office = Office.find()
    by = actor(office, args, INTEGRATOR)
    office.require_role(by, *MANAGERS)
    tasks = board.all_tasks(office)
    chosen = [t for t in tasks if t["id"] in args.ids] if args.ids else \
        [t for t in tasks if board.mergeable(office, t) is None and (not args.repo or t["repo"] == args.repo)]
    if args.ids and len(chosen) != len(args.ids):
        raise CrewError("unknown task among " + ", ".join(args.ids))
    chosen.sort(key=lambda t: (t["priority"], board.sort_key(t["id"])))
    if not chosen:
        say("nothing to merge")
        return 0
    done = loop.merge_tasks(office, by, chosen, args.dry_run, say=say)
    failed = len(done["sentBack"]) + len(done["refused"])
    dashboard.write_board(office)
    tidy(office)
    return 0 if failed == 0 else 1


# --------------------------------------------------------------------------------------- talking
def cmd_say(args) -> int:
    office = Office.find()
    sender = actor(office, args, "director")
    with office.change():
        names = mail.send(office, sender, args.to, args.text, args.task)
    say("sent to " + (", ".join(names) or "nobody"))
    return 0


def cmd_ask(args) -> int:
    office = Office.find()
    sender = actor(office, args)
    task = board.current_of(board.all_tasks(office), sender)
    with office.change():
        mail.send(office, sender, "director", args.text, task["id"] if task else None, "question")
    say("the director has your question; go on with what does not depend on the answer")
    return 0


def cmd_inbox(args) -> int:
    office = Office.find()
    agent = actor(office, args, "director")
    messages = mail.everything(office, agent) if args.all else mail.unread(office, agent)
    say(mail.render(messages) or "no new mail")
    if not args.all and not args.peek:
        with office.change():
            mail.mark_read(office, agent)
    return 0


# --------------------------------------------------------------------------------------- batch items
def cmd_items(args) -> int:
    office = Office.find()
    if args.action == "status":
        say(json.dumps(board.items_summary(office, args.id)))
        if args.verbose:
            for name, item in read_json(board.items_path(office, args.id), {}).items():
                say(f"{name:<40} {item['status']:<7} {item['agent'] or '-':<18} {item['note'][:60]}")
        return 0
    agent = actor(office, args, "director")
    with office.change():
        if args.action == "add":
            names = list(args.names)
            if args.source:
                data = json.loads(file_text(args.source))
                names += [entry["id"] if isinstance(entry, dict) else entry
                          for entry in (data.get("items", data) if isinstance(data, dict) else data)]
            say(f"{board.items_add(office, agent, args.id, names)} item(s) added")
        elif args.action == "next":
            taken = board.items_next(office, agent, args.id, args.count)
            say("\n".join(taken) if taken else "none left")
        elif args.action == "done":
            for name in args.names:
                board.items_done(office, agent, args.id, name, not args.fail, args.note or "")
            say(json.dumps(board.items_summary(office, args.id)))
        elif args.action == "retry":
            say(f"{board.items_retry(office, agent, args.id, args.names)} item(s) back in the queue")
    return 0


# --------------------------------------------------------------------------------------- the machine
def cmd_gpu(args) -> int:
    office = Office.find()
    if args.show:
        say(locks.gpu_line(office))
        return 0
    command = args.command_line[1:] if args.command_line[:1] == ["--"] else args.command_line
    try:
        name = actor(office, args)
    except CrewError:  # a session of a person's: its checkout's name, or its own word, and what tells it from others
        name = args.name or (office.checkout or Path.cwd()).name
        session = os.environ.get("CLAUDE_CODE_SESSION_ID") or os.environ.get("CODEX_THREAD_ID")
        name += "@" + (session[:8] if session else os.environ.get("USERNAME") or os.environ.get("USER") or "someone")
    return locks.run_on_gpu(office, re.sub(r"[^\w.@-]+", "-", name), command, wait=args.wait)


def standing_checkout(office: Office, args) -> tuple[str, str, Path]:
    """(agent, repository, checkout) for commands that act on the tree the caller stands in."""
    if office.checkout is None or office.here not in office.repo_names():
        raise CrewError("run this inside a checkout of one of the crew's repositories")
    try:
        agent = actor(office, args)
    except CrewError:
        agent = "local"
    return agent, office.here, office.checkout


def cmd_configure(args) -> int:
    office = Office.find()
    agent, repo, worktree = standing_checkout(office, args)
    result = buildtools.configure(office, worktree, agent, args.generator, repo)
    say(buildtools.report([result]))
    return 0 if result["ok"] else 1


def cmd_build(args) -> int:
    office = Office.find()
    agent, repo, worktree = standing_checkout(office, args)
    result = buildtools.build(office, worktree, agent, args.target, args.config, repo=repo)
    say(buildtools.report([result]))
    return 0 if result["ok"] else 1


def cmd_kit(args) -> int:
    office = Office.find()
    if args.action == "list":
        pinned = kit.pinned_names(office)
        for name in ([office.repo(args.repo).name] if args.repo else office.repo_names()):
            for item in kit.list_kits(office, name):
                mark = "  pinned" if item["name"] in pinned.get(name, set()) else ""
                say(f"{name:<10} {item['name']:<34} {item['commit'][:10]} {item['bytes'] >> 20:>5} MiB  "
                    f"{item.get('note', '')}{mark}")
        return 0
    if args.action == "pin":
        if office.checkout is None or office.here not in office.repo_names() or not args.names:
            raise CrewError("`crew kit pin REPOSITORY [KIT]` runs in a worktree of the repository that uses it")
        lock = kit.pin(office, office.repo(office.here), office.checkout, args.names[0],
                       args.names[1] if len(args.names) > 1 else None)
        say(f"{office.here} now uses {lock['repo']} kit {lock['kit']} ({lock['commit'][:10]}): deliver the lock "
            f"file through your task")
        return 0
    repo = office.pick_repo(args.repo)
    if args.action == "path" and args.names:
        say(kit.Tools(office, repo, office.checkout).kit_root(args.names[0]).as_posix())
        return 0
    if args.action in ("publish", "prune"):
        manager(office, args)  # what every repository built on this one runs: the integrator's, or the director's
    if args.action == "publish":
        build = Path(args.source) if args.source else gitops.integration_worktree(repo) / "build"
        if not args.source and (build.parent / "CMakeLists.txt").is_file():
            # A kit is named after a commit: what it carries is built from that commit, not from whatever
            # the tree was last built at. An up-to-date tree builds nothing.
            rules = repo.config["kit"]
            apps = [app for app, relative in rules["apps"].items()
                    if app in rules["required"] or kit.find_binary(build, relative, app, args.config)]
            result = buildtools.build(office, build.parent, "integrator", apps, args.config, repo=repo.name)
            if not result["ok"]:
                say(buildtools.report([result]))
                say(f"no kit: {repo.name} does not build at its integration head")
                return 1
        made = kit.publish(office, repo, build, args.config, args.note or "")
        say(f"kit {repo.name}/{made['name']}: {', '.join(made['apps'])}, {made['files']} files, "
            f"{made['bytes'] >> 20} MiB" + (" (from a tree with uncommitted changes)" if made["dirty"] else ""))
    elif args.action == "prune":
        removed = kit.prune(office, repo.name, args.keep)
        say(f"removed {len(removed)} kit(s) of {repo.name}" + (": " + ", ".join(removed) if removed else ""))
    else:
        newest = kit.latest(office, repo.name)
        if not newest:
            raise CrewError(f"no kit of {repo.name} yet (`crew kit publish`)")
        say(kit.kit_path(office, repo.name, newest["name"]).as_posix())
    return 0


def cmd_launch(args) -> int:
    office = Office.find()
    result = launch.launch(office, args.name, dry_run=args.dry_run, model=args.model,
                           timeout_minutes=args.timeout, repo=args.repo)
    if result.get("skipped"):
        say(f"{args.name}: {result['skipped']} (`--repo NAME` starts a session anyway)")
        return 0
    if args.dry_run:
        say("prompt: " + launch.boot_prompt(office, args.name))
        say("in " + result["cwd"])
        say("run: " + subprocess.list2cmdline(result["argv"]))
        say(f"it would {result['action']}" + (f" {result['task']}" if result["task"] else ""))
        return 0
    say(json.dumps({k: v for k, v in result.items() if k not in ("argv", "tail")}, indent=2))
    if result.get("tail"):
        say("--- the agent's last words ---\n" + result["tail"])
    tidy(office)
    return 0 if result.get("exit", 0) == 0 and not result.get("error") else 1


def cmd_run(args) -> int:
    """The loop: merges, sessions and reviews until nothing moves without a person (loop.py)."""
    office = Office.find()
    by = manager(office, args)
    carried = read_json(loop.state_file(office)) if args.resume else None
    state = loop.run(office, by, set(args.task) if args.task else None, args.only, args.also, args.parallel,
                     args.sessions, args.hours, not args.no_merge, args.dry_run, say, carried=carried,
                     tokens=args.tokens)
    if args.dry_run:
        return 0
    dashboard.write_board(office)
    if state.get("restart"):
        # The tools this process runs are no longer the installed ones: the run goes on in a new process,
        # with what it has spent so far.
        argv = [sys.executable, str(office.dir / "bin" / "crew.py"), "run", "--resume", "--agent", by]
        for flag, values in (("--task", args.task), ("--only", args.only), ("--also", args.also)):
            argv += [flag, *values] if values else []
        for flag, value in (("--parallel", args.parallel), ("--sessions", args.sessions), ("--hours", args.hours),
                            ("--tokens", args.tokens)):
            argv += [flag, str(value)] if value is not None else []
        argv += ["--no-merge"] if args.no_merge else []
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace")
        for line in process.stdout:
            say(line.rstrip("\n"))
        return process.wait()
    tidy(office)
    return 0


def cmd_stop(args) -> int:
    office = Office.find()
    by = manager(office, args)
    if loop.request_stop(office, by, args.note or ""):
        say("The run ends when its running sessions have ended: it starts none, and merges nothing more.")
    else:
        say("no run is going")
    return 0


def cmd_dispatch(args) -> int:
    office = Office.find()
    manager(office, args)
    results = launch.dispatch(office, args.max, args.dry_run, args.only)
    if not results:
        say("no agent has work waiting")
    for result in results:
        if result.get("dryRun"):
            say(f"{result['agent']}: would {result['action']} {result['task'] or ''} in {result['repo']}")
        else:
            say(f"{result['agent']}: " + (result.get("error") or result.get("skipped") or
                                           f"exit {result.get('exit')} after {result.get('seconds')} s"
                                           + (f", ${result['costUsd']:.2f}" if result.get("costUsd") else ""))
                + ("; " + "; ".join(result["settled"]) if result.get("settled") else ""))
    dashboard.write_board(office)
    if not args.dry_run:
        tidy(office)
    return 0


def tidy(office: Office) -> None:
    """Housekeeping where the crew's work passes anyway: once a day, and never a reason to fail."""
    told = housekeeping.routine(office)
    if told:
        say(told)


def cmd_clean(args) -> int:
    """What the crew's work left in the team folder and nobody can need any more: shown, or removed."""
    office = Office.find()
    if args.usage:
        for name, size in housekeeping.usage(office):
            say(f"{housekeeping.megabytes(size):>10}  {name}")
        return 0
    if args.dry_run:
        found = housekeeping.find(office, args.kind)
        for item in found:
            say(f"{item.kind:<9}{housekeeping.megabytes(item.bytes):>10}  {item.name}  ({item.why})")
        say(f"{len(found)} leftover(s), {housekeeping.megabytes(sum(item.bytes for item in found))}"
            + ("" if not found else ": `crew clean` removes them"))
        return 0
    by = manager(office, args)
    removed, kept = housekeeping.clean(office, by, args.kind)
    for item, reason in kept:
        say(f"stayed: {item.name} ({reason})")
    say(f"removed {len(removed)} leftover(s), {housekeeping.megabytes(sum(item.bytes for item in removed))}"
        + (f"; {len(kept)} stayed" if kept else ""))
    return 0


def cmd_guard(args) -> int:
    agent = args.agent or os.environ.get("AIR_CREW_AGENT")
    if not agent:
        return 0  # not a crew session: nothing to guard
    office = Office.find()
    if args.file:
        ok, reason = launch.guard(office, agent, args.file)
    else:
        ok, reason = launch.guard_from_hook(office, agent, sys.stdin.read())
    if not ok:
        print(reason, file=sys.stderr)
        return 2  # the exit code with which a hook refuses a tool call
    return 0


# --------------------------------------------------------------------------------------- parser
def task_arguments(p) -> None:
    """What describes a task, for `task new` and `propose` alike."""
    p.add_argument("--role", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--paths", nargs="+", required=True, help="what the task may change (patterns)")
    p.add_argument("--accept", nargs="+", required=True, action="extend",
                   help="criteria: 'text', 'auto: COMMAND :: what it proves', 'human: what a person judges'")
    p.add_argument("--brief")
    p.add_argument("--brief-file")
    p.add_argument("--evidence", nargs="+", metavar="FILE",
                   help="pictures, logs, a script that shows it: copied to the task, where they stay as long as it does")
    p.add_argument("--deps", nargs="*", default=[])
    p.add_argument("--reads", nargs="*", default=[],
                   help="files to read first (REPOSITORY:path for another repository's); the agent hears when "
                        "they change")
    p.add_argument("--priority", type=int, default=2)
    p.add_argument("--risk", default="normal", choices=board.RISKS)
    p.add_argument("--kind", default="feature", choices=board.KINDS)
    p.add_argument("--vendors", nargs="*", default=[])
    p.add_argument("--strict", nargs="*", choices=board.STRICT,
                   help="what the change has to keep as it is: a probe's flag there fails its gate")
    p.add_argument("--difficulty", choices=board.DIFFICULTIES,
                   help="which model it needs: a light, a middle or a strong one (default: by its risk)")
    p.add_argument("--bulk", action="store_true", help="it reads much and is not hard: another account's work first")
    p.add_argument("--effort", choices=board.EFFORTS,
                   help="how hard its author and first reviewers think (default: by its difficulty)")
    p.add_argument("--readers", type=int, choices=board.READERS,
                   help="how many reviewers read the whole change (default: by its risk)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crew", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, help_text: str, identity: bool = True) -> argparse.ArgumentParser:
        command = sub.add_parser(name, help=help_text)
        command.set_defaults(handler=handler)
        if identity:
            command.add_argument("--agent", help="who is calling (default: AIR_CREW_AGENT, or the worktree's agent)")
        return command

    def leaf(group, name: str, handler, identity: bool = True) -> argparse.ArgumentParser:
        command = group.add_parser(name)
        command.set_defaults(handler=handler)
        if identity:
            command.add_argument("--agent", help="who is calling")
        return command

    def machine_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--integration", help="the integration branch (default: the repository's crew.json)")
        command.add_argument("--start", help="where a new integration branch starts (default: HEAD)")
        command.add_argument("--cmake-arg", action="append",
                             help="an argument every configure of this repository gets on this machine "
                                  "(repeat; {root} is the team folder)")
        command.add_argument("--env", action="append", metavar="KEY=VALUE",
                             help="an environment variable for launched agents on this machine (repeat)")

    p = add("init", cmd_init, "make the office, with this repository as its first", identity=False)
    p.add_argument("--root", required=True, help="the team folder: office, worktrees, kits, output")
    p.add_argument("--name", help="this repository's name in the crew (default: crew.json's, else engine)")
    p.add_argument("--gpu-lock-dir", help="an existing GPU lock folder to share with other tools")
    p.add_argument("--director-vendor", default="claude")
    machine_options(p)
    p = add("install", cmd_install, "refresh the office's copy of the tools from their integration branch",
            identity=False)
    p.add_argument("--from-worktree", action="store_true", help="from this checkout instead")
    p = add("repo", cmd_repo, "the crew's repositories: add an existing one, make a new one, list them, retire one")
    p.add_argument("action", choices=("add", "new", "list", "retire"))
    p.add_argument("name", nargs="?")
    p.add_argument("--path", help="add: a checkout of the repository (default: here); new: where to make it")
    p.add_argument("--template", default="game", choices=scaffold.templates(), help="new: what to start from")
    p.add_argument("--title", help="new: the project's name in its documents")
    machine_options(p)
    p = add("machine", cmd_machine, "this machine's settings: show them, or change build slots and arguments")
    p.add_argument("--build-slots", type=int, help="how many builds run side by side")
    p.add_argument("--cores", choices=cores.CHOICES, help="where the crew's work runs on a hybrid processor: at full "
                                                          "speed on all cores, started from the fast ones "
                                                          "(default), or as the system places it")
    p.add_argument("--generator", help="the CMake generator of new build trees ('' is CMake's default)")
    p.add_argument("--gpu-lock-dir")
    p.add_argument("--env", action="append", metavar="KEY=VALUE")
    p.add_argument("--repo", help="whose configure arguments (default: the repository you stand in)")
    p.add_argument("--cmake-arg", action="append", help="replaces the repository's arguments (repeat; '' alone: none)")
    p.add_argument("--add-cmake-arg", action="append", metavar="-DNAME=VALUE",
                   help="adds one, replacing an argument of the same name (repeat)")
    add("doctor", cmd_doctor, "what this machine has of what the crew uses", identity=False)
    p = add("status", cmd_status, "the board in a few lines", identity=False)
    p.add_argument("--all", action="store_true", help="merged and cancelled tasks too")
    p.add_argument("--json", action="store_true")
    p = add("board", cmd_board, "write the board as an HTML page", identity=False)
    p.add_argument("--out")
    p = add("costs", cmd_costs, "what each task has taken: sessions, returns, tokens, its reviews' part",
            identity=False)
    p.add_argument("--all", action="store_true", help="merged and cancelled tasks too")
    p = add("limits", cmd_limits, "what is left on the vendors' accounts, and which model a new task would get",
            identity=False)
    p.add_argument("--fresh", action="store_true", help="ask again (a reading is kept for some minutes)")
    p = add("read", cmd_read, "a new session that had no part in a change reads it once, outside the board (default: "
                              "what is not committed yet)", identity=False)
    p.add_argument("paths", nargs="*", help="only these")
    p.add_argument("--about", default="", help="what the change is for, and what to look at above all")
    p.add_argument("--base", help="all since the branch left this one")
    p.add_argument("--commit", help="this commit alone")
    p.add_argument("--difficulty", choices=("medium", "hard"), default="medium", help="how strong a model reads")
    p.add_argument("--vendor", help="whose model reads (default: whose account has room, another than the caller's "
                                    "first)")
    p = add("events", cmd_events, "the audit log", identity=False)
    p.add_argument("--task")
    p.add_argument("--last", type=int, default=30)

    add("agents", cmd_agents, "the roster", identity=False)
    agent = add("agent", None, "add or retire an agent", identity=False)
    agent_sub = agent.add_subparsers(dest="agent_command", required=True)
    p = leaf(agent_sub, "add", cmd_agent_add, identity=False)
    p.add_argument("name")
    p.add_argument("--role", required=True)
    p.add_argument("--vendor", required=True)
    p.add_argument("--model")
    p.add_argument("--repos", nargs="*", help="work in these repositories only (default: wherever its role has work)")
    p.add_argument("--auto", action="store_true", help="`crew dispatch` starts it when work waits")
    p.add_argument("--option", action="append", metavar="ARG",
                   help="an argument more for its vendor's command line (repeat; `--option=-c --option=key=value`)")
    p = leaf(agent_sub, "edit", cmd_agent_edit, identity=False)
    p.add_argument("name")
    p.add_argument("--model", help="keeps it on one model; '' lets its tasks choose (`crew limits`)")
    p.add_argument("--option", action="append", metavar="ARG", help="replaces its options ('' alone: none)")
    p.add_argument("--repos", nargs="*")
    p.add_argument("--auto", action="store_true")
    p.add_argument("--manual", action="store_true", help="`crew dispatch` leaves it alone")
    p = leaf(agent_sub, "retire", cmd_agent_retire)
    p.add_argument("name")

    task = add("task", None, "create and manage tasks (the director's)", identity=False)
    task_sub = task.add_subparsers(dest="task_command", required=True)
    p = leaf(task_sub, "new", cmd_task_new)
    p.add_argument("--repo", help="the repository it changes (default: the one you stand in)")
    task_arguments(p)
    p.add_argument("--draft", action="store_true")
    p.add_argument("--force", action="store_true", help="allow paths outside the role's domain")
    p = leaf(task_sub, "list", cmd_task_list, identity=False)
    p.add_argument("--status", choices=board.STATUSES)
    p.add_argument("--role")
    p.add_argument("--repo")
    p.add_argument("--all", action="store_true")
    p = leaf(task_sub, "show", cmd_task_show, identity=False)
    p.add_argument("id")
    p.add_argument("--json", action="store_true")
    for move in ("ready", "draft", "cancel", "done", "release"):
        p = leaf(task_sub, move, cmd_task_move)
        p.set_defaults(move=move)
        p.add_argument("id")
        p.add_argument("--note")
        if move == "done":
            p.add_argument("--commit", required=True, help="what did it, outside the crew; in the integration branch")
        if move == "release":
            p.add_argument("--vendors", nargs="+", help="hand the task to an agent of these vendors: it continues "
                                                         "the branch with as many sessions as a new task")
    p = leaf(task_sub, "edit", cmd_task_edit)
    p.add_argument("id")
    p.add_argument("--title")
    p.add_argument("--paths", nargs="+")
    p.add_argument("--accept", nargs="+", action="extend")
    p.add_argument("--deps", nargs="*")
    p.add_argument("--reads", nargs="*")
    p.add_argument("--priority", type=int)
    p.add_argument("--risk", choices=board.RISKS)
    p.add_argument("--difficulty", choices=board.DIFFICULTIES)
    p.add_argument("--bulk", action=argparse.BooleanOptionalAction, help="whether it reads much and is not hard")
    p.add_argument("--effort", choices=board.EFFORTS)
    p.add_argument("--readers", type=int, choices=board.READERS)
    p.add_argument("--strict", nargs="*", choices=board.STRICT)
    p.add_argument("--vendors", nargs="*", help="whose agents may take it up (none: any); before it starts")
    p.add_argument("--brief-file")
    p.add_argument("--evidence", nargs="+", metavar="FILE", help="more to keep with the task, at any time")
    p.add_argument("--force", action="store_true")
    plan = add("plan", None, "create a graph of tasks from one JSON document", identity=False)
    plan_sub = plan.add_subparsers(dest="plan_command", required=True)
    p = leaf(plan_sub, "apply", cmd_plan_apply)
    p.add_argument("file")
    p.add_argument("--repo", help="the repository of tasks that name none")

    p = add("next", cmd_next, "take up what is next for you and print its brief")
    p.add_argument("id", nargs="?", help="a specific task")
    p.add_argument("--repo", help="take new work from this repository (default: the one you stand in)")
    add("brief", cmd_brief, "print your brief again (changes nothing)")
    add("ack", cmd_ack, "you have read what changed: pin the new versions")
    add("heartbeat", cmd_heartbeat, "extend your task's lease")
    p = add("excursion", cmd_excursion, "declare a needed change outside your task's paths")
    p.add_argument("path")
    p.add_argument("--why", help="why the change is needed there")
    p.add_argument("--withdraw", action="store_true", help="take the declaration back: nothing changes there")
    p = add("block", cmd_block, "you cannot go on: say what you need")
    p.add_argument("--need", required=True)
    p = add("unblock", cmd_unblock, "return a blocked task to its agent")
    p.add_argument("id")
    p.add_argument("--note")
    p = add("decide", cmd_decide, "the director: settle a question of a task in its brief, for author and "
                                  "reviewers alike")
    p.add_argument("id")
    p.add_argument("text", nargs="+", help="what is decided and why")
    p = add("settle", cmd_settle, "the director: take a delivery as it stands, its open findings accepted")
    p.add_argument("id")
    p.add_argument("--note", required=True, help="why they may stay as they are")
    p = add("probe", cmd_probe, "measure your tree against the integration branch: frame time, memory, a "
                                "clean run, the picture")
    p.add_argument("names", nargs="*", help="these probes (default: the ones your changed files call for)")
    p.add_argument("--all", action="store_true", help="every probe of the repository")
    p.add_argument("--list", action="store_true", help="name the repository's probes and run none")
    p.add_argument("--repo")
    p = add("gate", cmd_gate, "check your tree as a delivery would")
    p.add_argument("--probes", action="store_true",
                   help="in a session: run the probes too (the gate after your hand-in runs them anyway)")
    p.add_argument("--static", action="store_true", help="only the checks that take seconds")
    p.add_argument("--repo")
    p = add("deliver", cmd_deliver, "commit, pass the gate, hand the task to review")
    p.add_argument("--report", required=True, help="the delivery report (a file, or - for stdin)")
    p.add_argument("--now", action="store_true",
                   help="inside a session: run the whole gate at once and wait for it, instead of handing the "
                        "work in for the gate that runs after the session")
    p = add("review-start", cmd_review_start, "take a delivered task for review")
    p.add_argument("id")
    p = add("review", cmd_review, "give your review of a delivered task")
    p.add_argument("id")
    p.add_argument("--verdict", required=True, choices=("approve", "changes"))
    p.add_argument("--file", required=True)
    p = add("verdict", cmd_verdict, "a person's judgement of a `human` criterion")
    p.add_argument("id")
    p.add_argument("criterion")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--accept", dest="accept", action="store_true")
    group.add_argument("--reject", dest="accept", action="store_false")
    p.add_argument("--note")
    p = add("snapshot", cmd_snapshot, "commit a delivery whose agent could not (run outside its sandbox)")
    p.add_argument("id")
    p = add("merge", cmd_merge, "merge approved tasks that pass their repository's integration gate")
    p.add_argument("ids", nargs="*")
    p.add_argument("--repo", help="only this repository's tasks")
    p.add_argument("--dry-run", action="store_true")

    p = add("propose", cmd_propose, "propose a task (a bug, a follow-up): a draft the director decides on")
    p.add_argument("--repo", help="the repository it changes (default: the one you stand in)")
    task_arguments(p)
    p = add("say", cmd_say, "tell an agent, a role (role:NAME) or all something")
    p.add_argument("--to", required=True)
    p.add_argument("--task")
    p.add_argument("text")
    p = add("ask", cmd_ask, "ask the director")
    p.add_argument("text")
    p = add("inbox", cmd_inbox, "read your mail")
    p.add_argument("--all", action="store_true")
    p.add_argument("--peek", action="store_true")

    p = add("items", cmd_items, "a batch task's queue of small units")
    p.add_argument("action", choices=("add", "next", "done", "retry", "status"))
    p.add_argument("id")
    p.add_argument("names", nargs="*")
    p.add_argument("--from", dest="source", help="a JSON list of ids, or {\"items\": [{\"id\": ...}]}")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--fail", action="store_true")
    p.add_argument("--note")
    p.add_argument("--verbose", action="store_true")

    p = add("gpu", cmd_gpu, "run a command while holding the machine's GPU lock: crew gpu -- COMMAND ...")
    p.add_argument("--wait", type=float, default=3600.0)
    p.add_argument("--as", dest="name", help="the name others see (default: the checkout's)")
    p.add_argument("--show", action="store_true", help="who has it and who waits")
    p.add_argument("command_line", nargs=argparse.REMAINDER)
    p = add("configure", cmd_configure, "configure this checkout's build with the machine's arguments")
    p.add_argument("--generator", help='for example "Ninja Multi-Config"')
    p = add("build", cmd_build, "build targets in a machine slot; prints only errors")
    p.add_argument("--target", nargs="*", default=[])
    p.add_argument("--config", default="Release")
    p = add("kit", cmd_kit, "prebuilt binaries: publish a repository's, list them, pin the one a repository uses")
    p.add_argument("action", choices=("publish", "list", "path", "pin", "prune"))
    p.add_argument("names", nargs="*", help="pin: the repository used, and a kit's name (default: its newest); "
                   "path: the repository used, for the kit in use (default: the caller's own newest)")
    p.add_argument("--repo")
    p.add_argument("--from", dest="source", help="publish: a build directory (default: the integration worktree's)")
    p.add_argument("--config", default="Release")
    p.add_argument("--note")
    p.add_argument("--keep", type=int, default=5, help="prune: how many of the newest to keep")
    p = add("launch", cmd_launch, "run one session of an agent with its vendor's CLI", identity=False)
    p.add_argument("name")
    p.add_argument("--dry-run", action="store_true", help="print the prompt and the command only")
    p.add_argument("--model")
    p.add_argument("--timeout", type=float, help="minutes")
    p.add_argument("--repo", help="start a session in this repository although nothing waits")
    p = add("run", cmd_run, "the loop: merge, start sessions, review, again, until nothing moves without a person")
    p.add_argument("--task", nargs="+", help="work on these tasks only (default: the whole board)")
    p.add_argument("--only", nargs="+", help="exactly these agents (default: the ones marked auto and, with "
                                             "`--task`, all whose roles the tasks need)")
    p.add_argument("--also", nargs="+", help="these agents beside those")
    p.add_argument("--parallel", type=int, help="sessions at a time (default: loop.parallel)")
    p.add_argument("--sessions", type=int, help="sessions this run may start, 0: any number (default: "
                                                "loop.sessions)")
    p.add_argument("--hours", type=float, help="how long it may start sessions, 0: without end (default: loop.hours)")
    p.add_argument("--tokens", type=float, help="millions of tokens after which it starts no further session, 0: any "
                                                "number (default: loop.tokens)")
    p.add_argument("--no-merge", action="store_true", help="leave approved tasks to `crew merge`")
    p.add_argument("--dry-run", action="store_true", help="say what it would start with, and start nothing")
    p.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    p = add("stop", cmd_stop, "end the running loop after its sessions")
    p.add_argument("--note")
    p = add("dispatch", cmd_dispatch, "start a session for every `auto` agent that has work")
    p.add_argument("--max", type=int, default=2, help="sessions at a time")
    p.add_argument("--only", nargs="*")
    p.add_argument("--dry-run", action="store_true")
    p = add("clean", cmd_clean, "remove what the crew's work left behind and nobody can need any more")
    p.add_argument("--dry-run", action="store_true", help="show what would go, and why")
    p.add_argument("--kind", nargs="+", choices=housekeeping.KINDS, help="only these kinds")
    p.add_argument("--usage", action="store_true", help="how much each part of the team folder holds")
    p = add("guard", cmd_guard, "whether an edit is allowed (for the vendors' hooks; exit 2 refuses)")
    p.add_argument("--file")
    return parser


def redirect(argv: list[str]) -> int | None:
    """Runs the office's installed copy instead of this one, so that every agent uses the same tools
    whatever its branch holds. None: this copy runs."""
    if os.environ.get("AIR_CREW_LOCAL") == "1" or not argv or argv[0] in LOCAL_COMMANDS:
        return None
    try:
        office = Office.find(must_exist=False)
    except CrewError:
        return None
    installed = office.dir / "bin" / "crew.py"
    if not installed.is_file() or installed.parent.resolve() == HERE.parent.resolve():
        return None
    command = [sys.executable, str(installed), *argv]
    if argv[0] in SESSION_COMMANDS:
        return subprocess.call(command)
    with Command(command, bound=True) as process:  # a build or the GPU's lock ends with the call that asked for it
        return process.wait()


def remind(command: str) -> None:
    """Tells a session that its end is near. A session that did not know it was stopped with its work done and
    not handed in, waiting for one more piece of evidence."""
    left = brief.minutes_left()
    if left is not None and left <= REMIND_MINUTES and command not in ("guard", "deliver", "review", "next"):
        print(f"NOTE: this session is stopped in {left} minutes. Hand in now what is built and checked (`deliver`, or "
              f"your `review`), and name in it what is missing.", file=sys.stderr)


def main(argv: list[str] | None = None, installed: bool = False) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not installed:
        code = redirect(argv)
        if code is not None:
            return code
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.handler is None:
        parser.error("a subcommand is missing")
    try:
        if args.command not in LOCAL_COMMANDS | {"doctor"}:
            office = Office.find()
            office.require_protocol()
            cores.settle(office.machine().get("cores") or cores.FAST)
        code = int(args.handler(args) or 0)
        if args.command in ("task", "plan", "propose", "verdict", "unblock"):
            with contextlib.suppress(OSError):  # the page is held by another program: the next command writes it
                dashboard.refresh_board(office)
        remind(args.command)
        return code
    except CrewError as error:
        print(f"crew: {error}", file=sys.stderr)
        remind(args.command)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
