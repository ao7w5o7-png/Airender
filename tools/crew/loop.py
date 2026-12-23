"""The loop: the board kept moving until nothing can move without a person.

`crew dispatch` starts one round of sessions. What follows a round was the director's work: merge what
was approved, start the author again when the gate after its session failed or a review returned
findings, start the reviewers when something was delivered. `crew run` does that by itself:

    merge what is approved  ->  a session for every agent that has work  ->  wait for one to end  ->  again

    write -> build and test -> measure (probes) -> review in every dimension -> findings? write again
                                                                              -> approved: merge, gated

It ends when nothing can move without a person: every task of the run is merged, parked, blocked, waits
for a person's verdict, or belongs to agents that take no part. It is bounded on every side, because
sessions are what the work costs:

- a task takes at most `loop.maxSessions` sessions of its author, `review.rounds` returns by reviews and
  `loop.taskTokens` tokens, then it is parked for the director;
- an agent that twice ends a session on a task without a delivery or a verdict is not started on it again
  in this run;
- the run has a number of sessions, of hours and of tokens (`--sessions`, `--hours`, `--tokens`; `loop.sessions`,
  `loop.hours`, `loop.tokens`);
- `crew stop` ends it after the sessions that are running.

A merge that changes the crew's own code waits until no session runs, and the run then starts again as a
new process: sessions and their launcher never run two versions of the tools.
"""

from __future__ import annotations

import concurrent.futures
import os
import time
from pathlib import Path

from . import board, buildtools, gates, gitops, launch, limits, mail, models, probes
from .office import INTEGRATOR, Office, run as run_command
from .store import CrewError, FileLock, Unavailable, read_json, stamp, write_json

STALLS = 2   # sessions of one agent on one task that may end without moving it
POLL = 2.0   # seconds between two looks at the stop file while sessions run
RESTART = "the crew's tools changed: the run goes on as a new process"
HAND_OVER = 120.0  # seconds a run that ended so may take to go on: a stop asked meanwhile is the new process's


def fresh(office: Office) -> Office:
    """The office read anew: a run lasts hours, and merges change what the repositories' rules say."""
    return Office(office.root, office.checkout, office.here)


def state_file(office: Office) -> Path:
    return office.dir / "run" / "state.json"


def stop_file(office: Office) -> Path:
    return office.dir / "run" / "stop"


def going(office: Office) -> bool:
    """Whether a run holds the office now (its state file alone may be what a run that died left)."""
    lock = FileLock(office.dir / "locks" / "run.lock")
    if lock.acquire(0):
        lock.release()
        return False
    return True


def handing_over(office: Office) -> bool:
    """Whether a run has just ended to go on as a new process (its tools changed): for a moment no run
    holds the office, and what is asked of the run is asked of the process about to start."""
    path = state_file(office)
    try:
        recent = time.time() - path.stat().st_mtime < HAND_OVER
    except OSError:
        return False
    return recent and bool((read_json(path) or {}).get("restart"))


def request_stop(office: Office, by: str, why: str = "") -> bool:
    """Asks a run to end after the sessions that are running. False: no run is going."""
    if not going(office) and not handing_over(office):
        return False
    stop_file(office).parent.mkdir(parents=True, exist_ok=True)
    stop_file(office).write_text(f"{stamp()} {by}: {why}\n", encoding="utf-8")
    office.event("run.stop", by=by, why=why)
    return True


# --------------------------------------------------------------------------------------- merging
def touches_tools(office: Office, task: dict) -> bool:
    """Whether merging the task changes the crew's own code, which is installed for every agent at once."""
    repo = office.repo(task["repo"])
    if repo.name != office.tools_repo().name or not task.get("head"):
        return False
    listed = run_command(["git", "diff", "--name-only", f"{repo.integration}...{task['head']}", "--", "tools/crew"],
                         cwd=repo.worktree, check=False)
    return listed.returncode != 0 or bool(listed.stdout.strip())


def merge_tasks(office: Office, by: str, tasks: list[dict], dry_run: bool = False, wait: float = 0.0,
                say=print) -> dict:
    """Merges approved tasks, each if its merged tree passes its repository's integration gate. What the
    gate's probes measured on a merged tree becomes the new head's baseline. Returns what happened:
    `merged` (task: commit), `sentBack` and `refused` (task: why), `installed` (the tools' new version)."""
    done: dict = {"merged": {}, "sentBack": {}, "refused": {}, "installed": None}
    merging = FileLock(office.dir / "locks" / "merge.lock")
    if not merging.acquire(wait, poll=1.0):
        raise CrewError("another merge is running")
    try:
        for listed in tasks:
            task = board.load(office, listed["id"])
            reason = board.mergeable(office, task)
            if reason:
                say(f"{task['id']}: not merged, {reason}")
                done["refused"][task["id"]] = reason
                continue
            if dry_run:
                say(f"{task['id']}: would merge {task['head'][:10]} into {task['repo']}")
                continue
            repo = office.repo(task["repo"])
            steps: list[dict] = []
            before = repo.head()
            strict = set(task.get("strict") or [])
            try:
                # What the merged tree is compared with is measured now, before the merge moves the tree.
                broken = probes.before_merge(office, repo, gitops.incoming_files(
                    gitops.integration_worktree(repo), task["head"]), say)

                def gate(worktree: Path, files: list[str], repo=repo, steps=steps, strict=strict,
                         broken=broken, task=task) -> tuple[bool, str]:
                    ok, why, made = gates.integration_gate(office, repo, by, worktree, files, broken, strict,
                                                           gates.proven(worktree, task))
                    steps.extend(made)
                    return ok, why

                ok, info = gitops.merge_task(office, task, gate)
            except Unavailable as error:
                # The machine did not give the GPU or a build slot: nothing is known against the task. It
                # stays approved, and a later merge tries again.
                say(f"{task['id']}: not merged, {error}")
                done["refused"][task["id"]] = str(error)
                continue
            if steps:
                say(buildtools.report(steps))
                for line in probes.table(steps):
                    say(line)
            with office.change():
                if ok:
                    board.mark_merged(office, by, task["id"], info)
                else:
                    board.send_back(office, by, task["id"], info)
                    mail.send(office, by, task["assignee"], f"not merged: {info}", task["id"])
            say(f"{task['id']}: " + (f"merged as {info[:10]}" if ok else f"sent back, {info}"))
            if not ok:
                done["sentBack"][task["id"]] = info
                continue
            done["merged"][task["id"]] = info
            kept = probes.adopt(office, repo, info, steps)
            if kept:
                say(f"the baseline of {', '.join(kept)} is now {info[:10]}'s")
            noted = board.review_notes(task)
            if noted:  # they returned nothing: whether one becomes a task is the director's to say
                with office.change():
                    mail.send(office, by, "director", f"{task['id']} is merged. Its reviews noted, and nothing was "
                              f"done about it: " + "; ".join(f"{name} {text}" for name, text in noted.items())
                              + ". Propose a task for one that matters, forget the rest.", task["id"])
            # (A task whose result is its report brings no commit: `info` is the head as it was.)
            if info != before and repo.name == office.tools_repo().name and not gitops.git_ok(
                    "diff", "--quiet", f"{info}~1", info, "--", "tools/crew", cwd=repo.worktree):
                done["installed"] = gitops.install_tools(office)
                say(f"the office's tools are now {done['installed'][:10]}")
    finally:
        merging.release()
    return done


# --------------------------------------------------------------------------------------- who and what
def participants(office: Office, only: list[str] | None, also: list[str] | None,
                 tasks: set[str] | None = None) -> list[str]:
    """The agents a run starts sessions for: those marked `auto`, everyone who holds a role that the run's
    `tasks` need, and the ones named with them (`also`), or exactly the named ones (`only`). Reviewers first:
    a delivery that waits is judged before new work starts."""
    roster = office.agents()
    unknown = [name for name in list(only or []) + list(also or []) if name not in roster]
    if unknown:
        raise CrewError(f"no agent {', '.join(unknown)} (the roster: {', '.join(roster)})")
    needed = {board.load(office, name)["role"] for name in tasks or ()} | ({"review"} if tasks else set())
    names = [name for name, record in roster.items() if not record.get("retired")
             and (name in only if only else (record.get("auto") or record["role"] in needed or name in (also or [])))]
    return sorted(names, key=lambda name: (roster[name]["role"] != "review", name))


def standing(office: Office, task: dict, agents: list[str], stalls: dict, everything: list[dict],
             merging: bool) -> str | None:
    """Why a task of the run does not move (None: it is done with)."""
    status, name = task["status"], task["id"]
    if status in ("merged", "cancelled"):
        return None
    if status == "draft":
        return "a draft (`task ready` lets it start)"
    if status == "blocked":
        return f"blocked: {task['note'] or 'no reason given'} (`unblock {name} --note ...` answers it)"
    if status == "approved":
        why = board.mergeable(office, task) or ("its merge was refused or is still to come" if merging
                                                else "this run merges nothing")
        return f"approved, not merged: {why}"
    roster = office.agents()

    def stalled(agent: str) -> bool:
        return stalls.get(f"{agent}|{name}", 0) >= STALLS

    if status == "delivered":
        reviewers = [agent for agent in agents if roster[agent]["role"] == "review"]
        if not reviewers:
            return "delivered: no reviewer takes part in this run"
        free = [agent for agent in reviewers if board.reviewable(office, task, agent) is None]
        if not free:
            return (f"delivered, {board.review_state(office, task)}: "
                    + "; ".join(f"{agent}: {board.reviewable(office, task, agent)}" for agent in reviewers))
        if all(stalled(agent) for agent in free):
            return f"delivered: {', '.join(free)} ended {STALLS} sessions on it without a verdict"
        return "delivered: waits for its review"
    if status in ("doing", "changes"):
        author = task["assignee"]
        if author not in agents:
            return f"{status}, with {author}, who takes no part in this run"
        if stalled(author):
            return f"{status}: {author} ended {STALLS} sessions on it without a delivery"
        if board.reviewing(task):
            return f"{status}: {', '.join(sorted(board.reviewing(task)))} has not finished reading it"
        return f"{status}, with {author}"
    mine = [agent for agent in agents if roster[agent]["role"] == task["role"]]
    if not mine:
        return f"ready: no {task['role']} agent takes part in this run"
    reasons = {agent: board.why_not(office, task, everything, agent) for agent in mine}
    if all(reasons.values()):
        return "ready: " + "; ".join(sorted(set(reasons.values())))
    busy = {agent: board.current_of(everything, agent) for agent in mine if reasons[agent] is None}
    held = [f"{agent} holds {doing['id']}" for agent, doing in busy.items() if doing and doing["id"] != name]
    return "ready: " + ("; ".join(held) if held and len(held) == len(busy) else "waits for a session")


# --------------------------------------------------------------------------------------- telling
def amount(value: float) -> str:
    return f"{value / 1e6:.1f} M" if value >= 1e6 else f"{value / 1e3:.0f} k" if value >= 1e3 else f"{value:.0f}"


def spent_text(seconds: float, tokens: dict | None, usd: float | None) -> str:
    parts = [f"{seconds:.0f} s"]
    if tokens and (tokens.get("in") or tokens.get("out")):
        cached = f" ({amount(tokens['cached'])} from the cache)" if tokens.get("cached") else ""
        parts.append(f"tokens {amount(tokens.get('in') or 0)} in{cached}, {amount(tokens.get('out') or 0)} out")
    if usd:
        parts.append(f"${usd:.2f}")
    return ", ".join(parts)


def summary(office: Office, state: dict) -> list[str]:
    """What a run did, what it cost, and why each task that is not merged stands where it does."""
    totals = state["totals"]
    hours, rest = divmod(int(state["elapsed"]), 3600)
    lines = [f"crew run: ended after {hours} h {rest // 60} min: {state['ended']}",
             f"  sessions: {len(state['sessions'])} ("
             + spent_text(totals["seconds"], totals, totals["usd"]) + ")"]
    if state["merged"]:
        lines.append("  merged: " + ", ".join(f"{name} as {commit[:10]}" for name, commit in state["merged"].items()))
    if state["parked"]:
        lines.append("  parked for the director: " + ", ".join(state["parked"]))
    everything = board.all_tasks(office)
    chosen = [task for task in everything if state["tasks"] is None or task["id"] in state["tasks"]]
    still = [(task, standing(office, task, state["agents"], state["stalls"], everything, state["merge"]))
             for task in sorted(chosen, key=lambda t: (t["priority"], board.sort_key(t["id"])))]
    still = [(task, why) for task, why in still if why]
    if still:
        lines.append("  not merged:")
        lines += [f"    {task['id']} ({task['repo']}, {task['role']}): {why}" for task, why in still[:40]]
        if len(still) > 40:
            lines.append(f"    ... and {len(still) - 40} more (`status` shows the board)")
    return lines


# --------------------------------------------------------------------------------------- the run
def new_state(office: Office, by: str, tasks: set[str] | None, agents: list[str], parallel: int, sessions: int,
              hours: float, merge: bool, tokens: float = 0) -> dict:
    return {"by": by, "pid": os.getpid(), "began": stamp(), "elapsed": 0.0, "tasks": sorted(tasks) if tasks else None,
            "agents": agents, "parallel": parallel, "merge": merge,
            "budget": {"sessions": sessions, "hours": hours, "tokens": tokens},
            "spent": 0, "stalls": {}, "totals": {"seconds": 0, "in": 0, "cached": 0, "out": 0, "usd": 0.0},
            "sessions": [], "merged": {}, "sentBack": {}, "refused": {}, "parked": [], "running": [], "ended": None}


def plan(office: Office, state: dict, running: list[dict],
         accounts: dict | None = None) -> list[tuple[str, dict, str]]:
    """What each free agent of the run would do now: (agent, task, action). A task has one agent at a time,
    but for the reviewers a delivery needs side by side. `running`: the sessions that have not ended. `accounts`:
    what the vendors' accounts have left (default: as `limits.accounts` reads them)."""
    only = set(state["tasks"]) if state["tasks"] else None
    planned: list[tuple[str, dict, str]] = []
    written = {job["task"] for job in running if job["action"] != "review"}
    read: dict[str, set[str]] = {}
    for job in running:
        if job["action"] == "review":
            read.setdefault(job["task"], set()).add(job["agent"])
    busy = {job["agent"] for job in running}
    tasks = board.all_tasks(office)
    roster = office.agents()
    accounts = limits.accounts(office) if accounts is None else accounts

    def spent(agent: str) -> bool:
        return accounts.get(roster[agent]["vendor"], {}).get("state") == "out"

    def stalled(agent: str, name: str) -> bool:
        return state["stalls"].get(f"{agent}|{name}", 0) >= STALLS

    def able(agent: str, task: dict, action: str) -> bool:
        """Whether the agent could take the task up in this run, now or when it is through with its own."""
        if spent(agent) or stalled(agent, task["id"]) or task["repo"] not in (roster[agent].get("repos")
                                                                              or [task["repo"]]):
            return False
        if action == "review":
            at_it = board.reviewing(task) | read.get(task["id"], set())
            return agent not in at_it and board.reviewable(office, task, agent, at_it) is None
        holds = board.current_of(tasks, agent)
        if holds and (stalled(agent, holds["id"]) or only is not None and holds["id"] not in only):
            return False
        return board.why_not(office, task, tasks, agent) is None

    def for_another(agent: str, task: dict, action: str) -> bool:
        """Whether the agent leaves the task to others whom it suits better (`models.rank`). A review waits for
        them, where they are as many as it still needs. A task does not wait for an author who is at work,
        unless this one's account runs short. Work in hand stays where its branch is, and the answers to
        findings go to who raised them."""
        if action not in ("claim", "review") or agent in board.reviewing(task) or board.raised(office, task, agent):
            return False
        suits = {name: models.rank(office, task, action, roster[name]["vendor"], accounts) for name in state["agents"]
                 if roster[name]["role"] == roster[agent]["role"]}
        better = [name for name in suits if suits[name] < suits[agent] and able(name, task, action)]
        if action == "review":
            at_it = board.readers(task) | board.reviewing(task) | read.get(task["id"], set())
            return len(better) >= max(1, board.readers_needed(office, task) - len(at_it))
        if accounts.get(roster[agent]["vendor"], {}).get("state") == "low":
            return bool(better)
        working = busy | {name for name, _, _ in planned}
        return any(name not in working and not board.current_of(tasks, name) for name in better)

    # Reviewers first, and among them who raised the findings a delivery answers.
    asked = {agent for agent in state["agents"] for task in tasks if task["status"] == "delivered"
             and board.raised(office, task, agent)}
    for agent in sorted(state["agents"], key=lambda name: name not in asked):
        if agent in busy or spent(agent):
            continue
        leave = written | {task["id"] for task in tasks if stalled(agent, task["id"])}
        leave |= set() if roster[agent]["role"] == "review" else set(read)
        while True:
            task, action = board.next_for(office, agent, only=only, at_it=read, exclude=leave)
            if task is None or not for_another(agent, task, action):
                break
            leave.add(task["id"])
        if task is not None:
            planned.append((agent, task, action))
            if action == "review":
                read.setdefault(task["id"], set()).add(agent)
            else:
                written.add(task["id"])
    return planned


def waits_for(office: Office, state: dict) -> tuple[float, str] | None:
    """When the run can go on, and whose account begins anew then, where work waits for that alone."""
    accounts = dict(limits.accounts(office))
    empty = sorted((account["until"], vendor) for vendor, account in accounts.items() if account["state"] == "out")
    for until, vendor in empty:
        accounts[vendor] = {**accounts[vendor], "state": "ample", "share": 1.0}
        if plan(office, state, [], accounts):
            return until, vendor
    return None


def spent_out(state: dict) -> str | None:
    """The bound of the run that its sessions have reached (None: it may start another)."""
    budget, tokens = state["budget"], state["totals"]["in"]
    if budget["sessions"] and state["spent"] >= budget["sessions"]:
        return f"its {budget['sessions']} sessions are spent"
    if budget.get("tokens") and tokens >= budget["tokens"] * 1e6:
        return f"it has taken {amount(tokens)} tokens of its {budget['tokens']:g} M"
    return None


def run(office: Office, by: str, tasks: set[str] | None = None, only: list[str] | None = None,
        also: list[str] | None = None, parallel: int | None = None, sessions: int | None = None,
        hours: float | None = None, merge: bool = True, dry_run: bool = False, say=print, launcher=None,
        carried: dict | None = None, tokens: float | None = None) -> dict:
    """Keeps the board moving until nothing can move without a person, or a bound of the run is reached.
    Returns the run's state; its `restart` asks the caller to start the run again as a new process."""
    settings = office.config.get("loop", {})
    launcher = launcher or launch.launch
    unknown = sorted(set(tasks or ()) - {task["id"] for task in board.all_tasks(office)})
    if unknown:
        raise CrewError(f"no task {', '.join(unknown)}")
    agents = participants(office, only, also, tasks)
    if not agents:
        raise CrewError("no agent takes part: mark agents `auto` (`agent edit NAME --auto`) or name them (`--only`)")
    state = new_state(office, by, tasks, agents, max(1, parallel or settings.get("parallel", 2)),
                      settings.get("sessions", 12) if sessions is None else sessions,
                      settings.get("hours", 8.0) if hours is None else hours, merge,
                      settings.get("tokens", 0) if tokens is None else tokens)
    if carried:  # the same run, after its tools changed under it
        for key in ("began", "spent", "stalls", "totals", "sessions", "merged", "sentBack", "refused", "parked"):
            state[key] = carried.get(key, state[key])
        state["elapsed"] = carried.get("elapsed", 0.0)
    merger = INTEGRATOR if INTEGRATOR in office.agents() else by
    if dry_run:
        return rehearse(office, state, say)
    running = FileLock(office.dir / "locks" / "run.lock")
    if not running.acquire(0):
        raise CrewError("another `crew run` is going (`crew stop` ends it after its sessions)")
    began = time.monotonic() - state["elapsed"]
    told: set[str] = set()

    def tell(text: str) -> None:
        say(f"[{time.strftime('%H:%M:%S')}] {text}")

    def once(text: str) -> None:
        if text not in told:
            told.add(text)
            tell(text)

    def session(agent: str, task_id: str) -> dict:
        try:
            return launcher(fresh(office), agent, only={task_id})
        except CrewError as error:
            return {"agent": agent, "task": task_id, "error": str(error)}
        except Exception as error:  # the other sessions go on, and the run says what happened
            return {"agent": agent, "task": task_id, "error": f"{type(error).__name__}: {error}"}

    def merging(task_id: str) -> dict:
        lines: list[str] = []
        try:
            done = merge_tasks(fresh(office), merger, [{"id": task_id}], wait=7200.0, say=lines.append)
        except CrewError as error:
            done = {"merged": {}, "sentBack": {}, "refused": {task_id: str(error)}, "installed": None}
        except Exception as error:  # the sessions go on, and the run says what happened
            done = {"merged": {}, "sentBack": {}, "refused": {task_id: f"{type(error).__name__}: {error}"},
                    "installed": None}
        return {**done, "lines": lines}

    try:
        if not carried:  # a stop asked of this run while its tools changed still holds for the new process
            stop_file(office).unlink(missing_ok=True)
        office.event("run.start", by=by, agents=agents, tasks=state["tasks"], budget=state["budget"])
        restart = False
        with concurrent.futures.ThreadPoolExecutor(max_workers=state["parallel"] + 1) as pool:
            jobs: dict = {}
            while True:
                now = fresh(office)
                state["elapsed"] = time.monotonic() - began
                halt = None
                if stop_file(office).exists():
                    halt = "stopped (`crew stop`)"
                elif state["budget"]["hours"] and state["elapsed"] >= state["budget"]["hours"] * 3600:
                    halt = f"its {state['budget']['hours']:g} hours are over"
                active = [job for job in jobs.values() if job["kind"] == "session"]
                quiet = restart or any(job.get("quiet") for job in jobs.values())
                if merge and not halt and not restart and not any(job["kind"] == "merge" for job in jobs.values()):
                    chosen = [task for task in board.all_tasks(now)
                              if (tasks is None or task["id"] in tasks) and board.mergeable(now, task) is None
                              and task["id"] not in state["refused"]]
                    chosen.sort(key=lambda task: (task["priority"], board.sort_key(task["id"])))
                    if chosen:
                        first = chosen[0]
                        own = touches_tools(now, first)
                        if own and active:
                            quiet = True
                            once(f"{first['id']} changes the crew's own tools: it merges when the running sessions "
                                 f"have ended, and none starts before")
                        else:
                            tell(f"merging {first['id']} into {first['repo']}")
                            jobs[pool.submit(merging, first["id"])] = {"kind": "merge", "task": first["id"],
                                                                        "quiet": own, "since": stamp()}
                            quiet = quiet or own
                if not halt and not quiet and not spent_out(state):
                    for agent, task, action in plan(now, state, active):
                        if len(active) >= state["parallel"] or spent_out(state):
                            break
                        state["spent"] += 1
                        job = {"kind": "session", "agent": agent, "task": task["id"], "action": action,
                               "since": stamp()}
                        ran = models.words(models.choose(now, agent, task, action))
                        tell(f"{agent}: {action} {task['id']} ({task['title']})" + (f" with {ran}" if ran else ""))
                        jobs[pool.submit(session, agent, task["id"])] = job
                        active.append(job)
                state["running"], state["waits"] = list(jobs.values()), None
                write_json(state_file(office), state)
                if not jobs:
                    back = None if halt or restart or spent_out(state) else waits_for(now, state)
                    if not back:
                        break
                    left = back[0] - time.time()
                    clock = time.strftime("%d %b %H:%M", time.localtime(back[0]))
                    if state["budget"]["hours"] and state["elapsed"] + left >= state["budget"]["hours"] * 3600:
                        halt = f"what is left of {back[1]}'s account is the person's until {clock}"
                        break
                    state["waits"] = f"what is left of {back[1]}'s account is the person's: the run goes on at {clock}"
                    write_json(state_file(office), state)
                    once(state["waits"])
                    time.sleep(min(60.0, max(POLL, left)))
                    continue
                finished, _ = concurrent.futures.wait(jobs, timeout=POLL,
                                                      return_when=concurrent.futures.FIRST_COMPLETED)
                for future in finished:
                    job = jobs.pop(future)
                    result = future.result()
                    if job["kind"] == "merge":
                        for line in result["lines"]:
                            say(line)
                        for key in ("merged", "sentBack", "refused"):
                            state[key].update(result[key])
                        restart = restart or bool(result["installed"])
                    else:
                        settle(office, state, job, result, tell)
        state["elapsed"] = time.monotonic() - began
        state["running"] = []
        if halt:  # a stop or the run's hours hold, also where the tools changed: no new process goes on
            state["ended"] = halt
        elif restart:
            state["ended"], state["restart"] = RESTART, True
        else:
            waiting = plan(fresh(office), state, [])
            state["ended"] = (spent_out(state) if waiting else None) or "nothing more moves without a person"
        write_json(state_file(office), state)
        office.event("run.end", by=by, why=state["ended"], sessions=len(state["sessions"]),
                     merged=sorted(state["merged"]), parked=state["parked"], totals=state["totals"])
        for line in summary(fresh(office), state):
            say(line)
        return state
    finally:
        running.release()


def settle(office: Office, state: dict, job: dict, result: dict, tell) -> None:
    """Books a session that ended: what it did, what it cost, and whether it moved its task."""
    key = f"{job['agent']}|{job['task']}"
    ran = "exit" in result
    if not ran:
        state["spent"] -= 1  # no session was spent
    if result.get("parked"):
        state["parked"].append(result["parked"])
        tell(f"{job['agent']}: {result['skipped']}")
        return
    if result.get("until"):  # its vendor's account has nothing left for the crew: nobody's fault
        tell(f"{job['agent']}: no session on {job['task']}: {result['skipped']}")
        return
    if not ran:
        settled = [note for note in result.get("settled") or [] if note]
        if settled and not result.get("error"):  # the launcher settled what was handed in: that was the work
            for note in settled:
                tell(f"{job['agent']}: {note}")
            return
        state["stalls"][key] = state["stalls"].get(key, 0) + 1
        tell(f"{job['agent']}: no session on {job['task']}: {result.get('error') or result.get('skipped')}")
        return
    tokens = result.get("tokens") or {}
    totals = state["totals"]
    totals["seconds"] += result.get("seconds") or 0
    for name in ("in", "cached", "out"):
        totals[name] += int(tokens.get(name) or 0)
    totals["usd"] = round(totals["usd"] + float(result.get("costUsd") or 0.0), 4)
    moved = bool(result.get("progress"))
    cut = not moved and limits.accounts(office).get(result.get("vendor"), {}).get("state") == "out"
    if moved:
        state["stalls"].pop(key, None)
    elif not cut:  # a session that its account's end cut short is no try of its agent
        state["stalls"][key] = state["stalls"].get(key, 0) + 1
    outcome = result.get("outcome") or f"exit {result.get('exit')}"
    state["sessions"].append({"agent": job["agent"], "task": job["task"], "action": job["action"],
                              "outcome": outcome, "moved": moved, "seconds": result.get("seconds"),
                              "model": result.get("model"), "tokens": tokens, "usd": result.get("costUsd"),
                              "at": stamp(),
                              "log": result.get("log")})
    tell(f"{job['agent']}: {job['task']} {outcome} ("
         + spent_text(result.get("seconds") or 0, tokens, result.get("costUsd")) + ")"
         + ("" if moved else "; its account has nothing left for the crew" if cut
            else f"; that moved nothing ({state['stalls'][key]} of {STALLS})"))
    for note in result.get("settled") or []:
        tell(f"  {note}")


def rehearse(office: Office, state: dict, say) -> dict:
    """What a run would start with, and what would stand still: nothing is started."""
    everything = board.all_tasks(office)
    only = set(state["tasks"]) if state["tasks"] else None
    if state["merge"]:
        for task in everything:
            if (only is None or task["id"] in only) and board.mergeable(office, task) is None:
                say(f"would merge {task['id']} into {task['repo']}"
                    + (" (when no session runs: it changes the crew's tools)" if touches_tools(office, task) else ""))
    for vendor, account in limits.accounts(office).items():
        say(f"{vendor}: {account['state']} ({account['text']})")
    planned = plan(office, state, [])
    parked = {task["id"]: why for _, task, action in planned
              if action != "review" and (why := board.stuck(office, task))}
    for name, why in parked.items():
        say(f"{name} would be parked for the director: {why}")
    starts = [entry for entry in planned if entry[1]["id"] not in parked]
    for index, (agent, task, action) in enumerate(starts):
        late = "" if index < state["parallel"] else f" (after one of the first {state['parallel']} has ended)"
        since, limit = board.since_looked(office, task), board.session_limit(office)
        spent = f", session {since['sessions'] + 1} of {limit}" if action != "review" and limit else ""
        ran = models.words(models.choose(office, agent, task, action))
        say(f"{agent} would {action} {task['id']}: {task['title']}{spent}{late}" + (f", with {ran}" if ran else ""))
    given = {task["id"] for _, task, _ in planned}
    chosen = [task for task in everything if (only is None or task["id"] in only) and task["id"] not in given]
    for task in sorted(chosen, key=lambda t: (t["priority"], board.sort_key(t["id"]))):
        why = standing(office, task, state["agents"], state["stalls"], everything, state["merge"])
        if why and task["status"] != "draft":
            say(f"  {task['id']}: {why}")
    budget = state["budget"]
    hours = f"{budget['hours']:g}" if budget["hours"] else "any number of"
    say(f"bounds: {budget['sessions'] or 'any number of'} sessions, {hours} hours, "
        + (f"{budget['tokens']:g} M tokens, " if budget["tokens"] else "")
        + f"{state['parallel']} at a time, {board.session_limit(office)} sessions a task")
    state["ended"] = "a rehearsal: nothing was started"
    return state
