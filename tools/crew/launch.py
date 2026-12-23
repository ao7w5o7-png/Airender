"""Starting agents of any vendor on the same footing.

Every vendor's command-line agent is started the same way: in its worktree of the repository where its
next work is, with one boot prompt that tells it to ask the office what to do. What differs (flags,
sandbox names, how the result is printed) is a template in team.json, so a new or changed CLI is
configuration. The launcher stays outside any sandbox: after the run it commits what a sandboxed agent
could not, and records what the run cost.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import board, buildtools, cores, gates, gitops, globs, kit, limits, locks, mail, models, probes, work
from .brief import crew_command
from .office import Office
from .processes import Command
from .store import CrewError, FileLock, Unavailable, later, read_json, read_text, stamp, write_json

HERE = Path(__file__).resolve().parent


def boot_prompt(office: Office, agent: str) -> str:
    """One line, plain characters: it passes through command shims that mangle quotes and line breaks. The
    command comes last, with nothing after it: a full stop after it was taken for an argument."""
    return (f"You are agent {agent} of this repository's crew. Your work comes from the crew's office: do what "
            f"its output says, and use only the commands it names for the board. When you have delivered, are "
            f"blocked, or are told there is nothing for you, stop. Start by running exactly this command: "
            f"{crew_command(office)} next --agent {agent}")


def resolve(program: str) -> str:
    found = shutil.which(program)
    if not found:
        raise CrewError(f"`{program}` is not installed or not on PATH (see `crew doctor`)")
    return found


def guard_settings(office: Office, agent: str) -> str:
    """A hook for Claude Code that refuses an edit outside the agent's task before it is made."""
    command = f"{crew_command(office)} guard --agent {agent}"
    return json.dumps({"hooks": {"PreToolUse": [{"matcher": "Edit|Write|NotebookEdit", "hooks": [
        {"type": "command", "command": command}]}]}})


def drained(office: Office, vendor: str) -> dict | None:
    """Why no session starts on the vendor's account, and until when (None: one may)."""
    account = limits.accounts(office).get(vendor, {})
    if account.get("state") != "out":
        return None
    return {"until": account["until"],
            "skipped": f"what is left of {vendor}'s account is the person's ({account['text']})"}


def command_for(office: Office, agent: str, repo: str, model: str | None = None, effort: str = "") -> dict:
    """The process that runs an agent in a repository: argv, stdin, working directory, environment."""
    record = office.agent(agent)
    vendor = office.config["vendors"].get(record["vendor"])
    if vendor is None:
        raise CrewError(f"{agent}: unknown vendor '{record['vendor']}'")
    role = office.role(record["role"])
    worktree = office.worktree(agent, repo)
    out, tmp = office.out_dir(agent), office.tmp_dir(agent)
    log_dir = office.dir / "log" / agent
    moment = stamp()[:19].replace(":", "").replace("-", "").replace("T", "-")
    prompt = boot_prompt(office, agent)
    gpu = locks.gpu_dir(office)  # where `crew gpu` takes the machine's GPU lock: a sandbox must reach it
    gpu.mkdir(parents=True, exist_ok=True)
    # The team's shared build caches (machine.json's shader store is `{root}/cache/shaders`): a first
    # configure takes its publish lock, so a sandbox that cannot write there cannot build a fresh worktree.
    cache = office.root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    values = {
        "prompt": prompt, "agent": agent, "worktree": worktree.as_posix(), "office": office.dir.as_posix(),
        "out": out.as_posix(), "tmp": tmp.as_posix(), "py": sys.executable, "crewdir": HERE.as_posix(),
        "gpulock": gpu.as_posix(), "cache": cache.as_posix(),
        "access": vendor["access"].get(role.get("access", "write"), ""),
        "last": (log_dir / f"{moment}.last.txt").as_posix(), "model": model or record.get("model") or "",
        "effort": effort,
    }

    def fill(parts: list[str]) -> list[str]:
        return [part.format(**values) for part in parts]

    # What a run may add to the template, where it says `{options}`: a model, network access, the guard.
    options: list[str] = []
    if values["model"] and vendor.get("model"):
        options += fill(vendor["model"])
    if role.get("network") and vendor.get("network"):
        options += fill(vendor["network"])
    own = list(record.get("options") or [])  # this agent's (a profile, an effort: then that one holds)
    if effort and vendor.get("effort"):
        flag = next(part.partition("{effort}")[0] for part in vendor["effort"] if "{effort}" in part) \
            or vendor["effort"][0]
        options += [] if any(option.startswith(flag) for option in own) else fill(vendor["effort"])
    options += own
    if vendor.get("guard") == "claude-hook" and office.config.get("launch", {}).get("guardHook"):
        options += ["--settings", guard_settings(office, agent)]
    argv: list[str] = []
    for part in vendor["argv"]:
        argv += options if part == "{options}" else fill([part])
    argv[0] = argv[0] if Path(argv[0]).is_file() else resolve(argv[0])
    env = dict(os.environ)
    env.update(AIR_CREW_AGENT=agent, AIR_CREW_SESSION=agent, AIR_CREW_ROOT=str(office.root), TMP=str(tmp),
               TEMP=str(tmp))
    if record["role"] == "review":
        env.update(vendor.get("judging") or {})
    # Every Python the session starts loads the crew's site hook (sandbox/sitecustomize.py): temporary
    # folders that the session can enter under its vendor's sandbox, the same for every vendor.
    hook = str(Path(__file__).resolve().parent / "sandbox")
    env["PYTHONPATH"] = os.pathsep.join([hook] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    for key, value in office.machine().get("environment", {}).items():
        env.setdefault(key, value)
    return {"argv": argv, "stdin": prompt if vendor.get("stdin") else None, "cwd": str(worktree), "env": env,
            "log": str(log_dir / f"{moment}.log"), "last": values["last"], "output": vendor.get("output", "text"),
            "vendor": record["vendor"], "model": values["model"]}


def read_event(line: str) -> dict:
    """A line of a vendor's event stream (empty: something else, or the torn last line of a stopped session)."""
    try:
        event = json.loads(line) if line.startswith("{") else {}
    except ValueError:
        return {}
    return event if isinstance(event, dict) else {}


def codex_usage(thread: str | None) -> dict | None:
    """What a Codex session had used when it was stopped: its own record keeps a running total, its output
    names one only at the end."""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    for file in home.glob(f"sessions/*/*/*/rollout-*{thread}.jsonl") if thread else ():
        for line in reversed(file.read_text(encoding="utf-8", errors="replace").splitlines()):
            usage = ((read_event(line).get("payload") or {}).get("info") or {}).get("total_token_usage")
            if usage:
                return {"in": usage.get("input_tokens", 0), "cached": usage.get("cached_input_tokens", 0),
                        "out": usage.get("output_tokens", 0)}
    return None


def reason(event: dict) -> str:
    """What an error event says. Its message may be the service's whole answer: JSON in a string."""
    error = event.get("error")
    message = str((error if isinstance(error, dict) else event).get("message") or "")
    answer = read_event(message).get("error")
    return str(answer.get("message") or message) if isinstance(answer, dict) else message


def summarize(spec: dict, text: str, keep: int = 800) -> dict:
    """What a run reported about itself, as far as its vendor's format says: its last words (`tail`, `keep`
    characters of them), and where it failed, the vendor's reason (`why`)."""
    info = {"session": None, "costUsd": None, "tokens": None, "error": None, "why": "", "tail": ""}
    kind = spec["output"]
    try:
        if kind == "claude-stream":
            # One event a line. The last one sums the session up; a session that was stopped has none, and is
            # counted from its messages. (One comes in several events: its usage counts once. What it wrote is
            # counted low, since the events name that while it is being written.)
            messages: dict[str, dict] = {}
            final, said = None, ""
            for line in text.splitlines():
                event = read_event(line)
                info["session"] = event.get("session_id") or info["session"]
                if event.get("type") == "result":
                    final = event
                elif event.get("type") == "assistant":
                    message = event.get("message") or {}
                    messages[str(message.get("id"))] = message.get("usage") or {}
                    said = "".join(part.get("text", "") for part in message.get("content") or []
                                   if part.get("type") == "text") or said
            if final:
                info.update(costUsd=final.get("total_cost_usd"), error=bool(final.get("is_error")))
                ended = str(final.get("result") or "")
                if info["error"]:
                    failed = "; ".join(map(str, final.get("errors") or []))
                    info["why"] = failed or ended or str(final.get("subtype") or "")
                else:
                    info["tail"] = ended[-keep:]
            usages = [final.get("usage") or {}] if final else list(messages.values())
            tokens = {"in": 0, "cached": 0, "out": 0}
            for usage in usages:
                cached = usage.get("cache_read_input_tokens") or 0
                written = usage.get("cache_creation_input_tokens") or 0
                tokens["in"] += (usage.get("input_tokens") or 0) + cached + written
                tokens["cached"] += cached
                tokens["out"] += usage.get("output_tokens") or 0
            info["tokens"] = tokens if usages else None
            info["tail"] = info["tail"] or (said or text)[-keep:]
        elif kind == "codex-jsonl":
            tokens = {"in": 0, "cached": 0, "out": 0}
            for line in text.splitlines():
                event = read_event(line)
                if event.get("type") == "thread.started":
                    info["session"] = event.get("thread_id")
                elif event.get("type") == "turn.completed":
                    info["error"], info["why"] = None, ""  # it got over what had gone wrong before
                    usage = event.get("usage") or {}
                    tokens["in"] += usage.get("input_tokens", 0)
                    tokens["cached"] += usage.get("cached_input_tokens", 0)
                    tokens["out"] += usage.get("output_tokens", 0)
                elif event.get("type") in ("turn.failed", "error"):
                    info["error"], info["why"] = True, reason(event) or info["why"]
            info["tokens"] = tokens if any(tokens.values()) else codex_usage(info["session"])
            last = Path(spec["last"])
            info["tail"] = last.read_text(encoding="utf-8", errors="replace")[-keep:] if last.is_file() else ""
        elif kind == "gemini-json":
            data = json.loads(text[text.index("{"):])
            info.update(tail=str(data.get("response", ""))[-keep:], error=bool(data.get("error")),
                        why=reason(data) if data.get("error") else "")
        else:
            info["tail"] = text[-keep:]
    except (ValueError, KeyError, TypeError):
        info["tail"] = text[-keep:]
    info["why"] = shorten(" ".join(info["why"].split()), 300)
    return info


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + " [...]"


def in_session(agent: str) -> bool:
    """Whether the caller runs inside a session of `agent` that this launcher started."""
    return os.environ.get("AIR_CREW_SESSION") == agent


def settle_hand_in(office: Office, agent: str, task: dict) -> str:
    """A delivery handed in during the session: commit the tree, run its gate, and pass it to review or
    leave it with its author together with what failed. Here, after the session, a build and a test run
    cost machine time only."""
    repo = office.repo(task["repo"])
    worktree = office.worktree(agent, repo.name)
    report = read_text(office.task_dir(task["id"]) / "handin.md", "")
    record, failed = None, []
    try:
        if gitops.current_branch(worktree) != task["branch"]:
            raise CrewError(f"{worktree} is on {gitops.current_branch(worktree)}, not {task['branch']}")
        if gitops.status_entries(worktree):
            if gitops.commit_all(worktree, gitops.commit_message(task)) is None:
                raise CrewError(f"the work in {worktree} could not be committed")
        record = gates.gate(office, repo, worktree, agent, task, "affected")
        gates.save_record(office, record)
        failed = [step for step in record["steps"] if not step["ok"]]
        if record["ok"]:
            kit.keep_delivery(office, repo, task["id"], worktree, record["built"])
            with office.change():
                board.deliver(office, agent, task["id"], report, gitops.head(worktree), record, None)
            return f"{task['id']}: the gate passed, delivered at {gitops.head(worktree)[:10]}"
        why = "; ".join(f"{step['name']}: {' | '.join(step['detail'][:6])}"
                        + (f" (log: {step['log']})" if step.get("log") else "") for step in failed)
    except Unavailable as error:
        # The machine did not give the gate what it needs. Nothing is known against the delivery, and a
        # session would mend nothing: it stays handed in, and the director says when to try again.
        why = (f"its gate could not run: {error}. Nothing is known against the delivery: `unblock` it when "
               f"the machine is free, and its gate runs again before any session")
        with office.change():
            board.park(office, "launcher", task["id"], why, handed_in=True)
            mail.send(office, "launcher", "director", f"{task['id']}: {why}", task["id"])
        return f"{task['id']}: its gate could not run ({error}); it waits for the director"
    except CrewError as error:
        why = str(error)
    with office.change():
        board.gate_failed(office, task["id"], f"the gate after the session failed: {shorten(why, 600)}")
        office.event("task.gate.failed", task=task["id"], by="launcher", steps=[step["name"] for step in failed])
        mail.send(office, "launcher", agent,
                  f"Your delivery of {task['id']} did not pass the gate that ran after your session, so it is "
                  f"not delivered. {shorten(why, 3000)}\nMend it and deliver again.", task["id"])
    return f"{task['id']}: the gate failed ({', '.join(step['name'] for step in failed) or why}); it stays with {agent}"


def warm_up(office: Office, agent: str, task: dict) -> str | None:
    """Builds what the task's paths call for before the session starts, outside it. The first build of a
    new worktree takes a quarter of an hour, and an agent that waits for a build looks at it again and
    again, reading its whole context each time; after this one its own builds take up where it ended."""
    repo = office.repo(task["repo"])
    if not office.config.get("launch", {}).get("warmUp", True):
        return None
    targets: list[str] = []
    for rule in repo.config["gates"]["affected"]:
        if rule.get("targets") and not rule.get("optional") and globs.first_overlap(task["paths"], rule["paths"]):
            targets += [target for target in rule["targets"] if target not in targets]
    if not targets:
        return None
    built = buildtools.build(office, office.worktree(agent, repo.name), agent, targets,
                             repo.config["gates"]["integration"]["config"], repo=repo.name)
    with office.change():
        fresh = board.load(office, task["id"])
        fresh["warmedUp"] = {"targets": targets, "ok": built["ok"], "at": stamp()}
        board.save(office, fresh)
        office.event("launch.warmup", by=agent, task=task["id"], targets=targets, ok=built["ok"],
                     seconds=built["seconds"])
    if built["ok"]:
        return f"{task['id']}: built {' '.join(targets)} before the session ({built['seconds']:.0f} s)"
    return f"{task['id']}: the build before the session failed: {shorten(' | '.join(built['detail'][:3]), 300)}"


def baselines(office: Office, task: dict) -> list[str]:
    """Measures, before the session, the integration branch's values of the probes the task's paths call
    for, where none is kept: the session's own `crew probe` and the gate after it compare with them."""
    if not office.config.get("launch", {}).get("warmUp", True):
        return []
    try:
        return [f"{task['id']}: {note}" for note in probes.ensure_baselines(office, office.repo(task["repo"]),
                                                                            task["paths"])]
    except CrewError as error:
        return [f"{task['id']}: no baseline ({error})"]


def outcome(office: Office, agent: str, task_id: str, action: str, before: dict) -> tuple[str, bool]:
    """What a session did to its task (`before`: the task as the session found it), in a word, and whether
    that moved it."""
    task = board.load(office, task_id)
    if action == "review":  # another reviewer's may have come in beside it
        given = [review for review in task["reviews"][len(before["reviews"]):] if review["by"] == agent]
        return (f"review {given[-1]['n']}: {given[-1]['verdict']}", True) if given else ("no verdict", False)
    if task["status"] in ("delivered", "approved", "merged"):
        return "delivered", True
    if task["status"] == "blocked":
        return f"blocked: {shorten(task['note'], 200)}", True
    if task.get("gateFailures", 0) != before.get("gateFailures", 0):
        # Its hand-in was gated and did not pass. (The note alone does not say so: an earlier session's
        # failure leaves the same words, and the session's own `crew gate` leaves records too.)
        return shorten(task["note"], 300), True
    return "no delivery", False


def settle_hand_ins(office: Office, agent: str) -> list[str]:
    return [settle_hand_in(office, agent, task) for task in board.all_tasks(office)
            if task["assignee"] == agent and task["status"] == "doing" and task.get("handIn")]


def drop_reviews(office: Office, agent: str) -> list[str]:
    """Gives back the reviews an agent holds while no session of it runs: another reviewer may take them, and
    an author that waits for this one's verdict goes on."""
    notes = []
    for task in board.all_tasks(office):
        if agent in (task.get("reviewLeases") or {}):
            with office.change():
                board.review_drop(office, agent, task["id"])
            notes.append(f"{task['id']}: {agent} left without a review")
    return notes


def after_run(office: Office, agent: str) -> list[str]:
    """What the launcher settles for the agent: a delivery handed in for its gate, a delivery its sandbox
    could not commit, and a review it started but did not give (the task returns to the reviewers at once,
    not when the lease ends)."""
    notes = settle_hand_ins(office, agent) + drop_reviews(office, agent)
    for task in board.all_tasks(office):
        if task["assignee"] == agent and task["status"] == "delivered" and task.get("snapshot"):
            try:
                commit = gitops.snapshot(office, task)
            except CrewError as error:
                with office.change():
                    fresh = board.load(office, task["id"])
                    fresh.update(status="doing", snapshot=None, note=str(error))
                    board.touch(office, fresh)
                    office.event("task.snapshot.failed", task=task["id"], by="launcher", why=str(error))
                notes.append(f"{task['id']}: snapshot refused ({error})")
                continue
            with office.change():
                fresh = board.load(office, task["id"])
                fresh.update(head=commit, snapshot=None)
                board.save(office, fresh)
                office.event("task.snapshot", task=task["id"], by="launcher", commit=commit)
            notes.append(f"{task['id']}: committed as {commit[:10]}")
    return notes


def launch(office: Office, agent: str, dry_run: bool = False, model: str | None = None,
           timeout_minutes: float | None = None, repo: str | None = None, only: set[str] | None = None,
           exclude: set[str] | None = None) -> dict:
    """Runs one session of an agent, in the repository of its next work (or `repo`, to start a session
    although nothing waits), to its end or its time limit. `only` and `exclude` choose among the tasks as
    `board.next_for` does. Returns the run's record."""
    record = office.agent(agent)
    if record.get("retired"):
        raise CrewError(f"{agent} is retired")
    running = FileLock(office.dir / "locks" / f"agent-{agent}.lock")
    earlier: list[str] = []
    if not dry_run:
        # A launcher that was stopped while it gated a hand-in left it behind: it is gated now, before a
        # session is spent on a task that only waits for its gate.
        if not running.acquire(0):
            return {"agent": agent, "vendor": record["vendor"], "action": "idle", "task": None,
                    "skipped": "a session of this agent is running"}
        try:
            earlier = settle_hand_ins(office, agent) + drop_reviews(office, agent)
        finally:
            running.release()
    task, action = board.next_for(office, agent, only=only, exclude=exclude)
    if task is None and repo is None:
        return {"agent": agent, "vendor": record["vendor"], "action": action, "task": None, "settled": earlier,
                "skipped": "nothing to do: no session started"}
    empty = None if dry_run else drained(office, record["vendor"])
    if empty:
        return {"agent": agent, "vendor": record["vendor"], "action": action, "task": task["id"] if task else None,
                "settled": earlier, **empty}
    if task is not None and action != "review" and not dry_run:
        why = board.stuck(office, task)
        if why:
            # Sessions are what the work costs: a task that does not pass after several of them needs a
            # look at the task itself, not one more try.
            with office.change():
                board.park(office, "launcher", task["id"], why)
                mail.send(office, "launcher", "director", f"{task['id']} is parked: {why}", task["id"])
            return {"agent": agent, "vendor": record["vendor"], "action": action, "task": task["id"],
                    "settled": earlier, "parked": task["id"], "skipped": f"{task['id']} is parked: {why}"}
    where = office.repo(task["repo"] if task else repo)
    if not dry_run:
        gitops.ensure_worktree(office, agent, where)
    choice = models.choose(office, agent, task, action, model)
    spec = command_for(office, agent, where.name, choice["model"], choice["effort"])
    plan = {"agent": agent, "vendor": spec["vendor"], **choice, "action": action, "task": task["id"] if task else None,
            "repo": where.name, "argv": spec["argv"], "cwd": spec["cwd"], "stdin": spec["stdin"]}
    if dry_run:
        return {**plan, "dryRun": True}
    if not running.acquire(0):
        return {**plan, "skipped": "a session of this agent is running"}
    try:
        if task is not None:
            # Outside the agent's sandbox, which may keep `.git` read-only: the claim, the branch, what the
            # integration branch gained since the task began, and the sources the work builds against. The
            # session's own `crew next` then finds them in place.
            try:
                work.take(office, agent, where.name, task["id"], read_mail=False, catch_up=True)
                work.prepare(office, agent, where.name)
            except CrewError as error:
                return {**plan, "error": f"could not take up {task['id']}: {error}"}
            if action != "review":
                warmed = warm_up(office, agent, task)
                earlier += [warmed] if warmed else []
                earlier += baselines(office, task)
                empty = drained(office, spec["vendor"])  # builds take long, and others draw on the account
                if empty:
                    return {**plan, "settled": earlier, **empty}
            with office.change():
                board.note_session(office, task["id"], "review" if action == "review" else "work")
        log = Path(spec["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        office.event("launch", by=agent, vendor=spec["vendor"], **choice, task=plan["task"], action=action,
                     repo=where.name)
        began = time.monotonic()
        limit = (timeout_minutes or office.config.get("launch", {}).get("timeoutMinutes", 120)) * 60
        # A session that does not know its end is stopped in the middle of its evidence, its work not handed
        # in: `crew next` names the time, and every command reminds of it when it is near.
        spec["env"]["AIR_CREW_DEADLINE"] = later(limit)
        with open(log, "wb") as stream:
            process = Command(spec["argv"], cwd=spec["cwd"], env=spec["env"], stdout=stream, stderr=subprocess.STDOUT,
                              stdin=subprocess.PIPE if spec["stdin"] else subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            try:
                if spec["stdin"]:
                    process.stdin.write(spec["stdin"].encode("utf-8"))
                    process.stdin.close()
                code = process.wait(timeout=limit)
                timed_out = False
            except subprocess.TimeoutExpired:
                process.stop()
                code, timed_out = process.wait(), True
            except BaseException:  # interrupted: nobody waits for the session, and another could start beside it
                process.stop()
                raise
        seconds = time.monotonic() - began
        limits.forget(office, spec["vendor"])
        text = log.read_text(encoding="utf-8", errors="replace")
        info = summarize(spec, text)
        with office.change():  # booked at once: the gate that follows takes long, and a run may be stopped in it
            if task is not None:
                board.add_cost(office, task["id"], seconds, info["tokens"], info["costUsd"],
                               "review" if action == "review" else "work", spec["model"])
            agents = office.agents()
            mine = agents[agent]
            mine["lastRun"] = stamp()
            mine["runs"] = mine.get("runs", 0) + 1
            mine["seconds"] = mine.get("seconds", 0) + round(seconds)
            if info["costUsd"]:
                mine["costUsd"] = round(mine.get("costUsd", 0.0) + info["costUsd"], 4)
            if info["session"]:
                mine["lastSession"] = info["session"]
            office.save_agents(agents)
        try:
            notes = after_run(office, agent)
        except Exception as error:  # the session is over and paid for: it counts, and the run says what happened
            notes = [f"what it left is not settled yet: {type(error).__name__}: {error}"]
        result = {**plan, "exit": code, "timedOut": timed_out, "seconds": round(seconds), "log": str(log), **info,
                  "settled": earlier + notes, "at": stamp()}
        result.pop("stdin", None)
        if task is not None:
            result["outcome"], result["progress"] = outcome(office, agent, task["id"], action, task)
            if info["why"] and not result["progress"]:  # a refused model, a service that is down
                result["outcome"] += f": {info['why']}"
            if timed_out and not result["progress"]:
                result["outcome"] = f"stopped at its limit of {limit / 60:.0f} minutes, {result['outcome']}"
                if action != "review":
                    with office.change():
                        board.interrupted(office, task["id"], agent, limit / 60)
        write_json(log.with_suffix(".json"), result)
        office.event("launch.end", by=agent, exit=code, seconds=result["seconds"], cost=info["costUsd"],
                     timedOut=timed_out)
        return result
    finally:
        running.release()


def dispatch(office: Office, limit: int = 2, dry_run: bool = False, only: list[str] | None = None) -> list[dict]:
    """Starts a session for every agent marked `auto` that has something to do, at most `limit` at a time.
    Sessions cost tokens: this runs when the director (or the person) calls it, not by itself."""
    names = [name for name, record in office.agents().items()
             if not record.get("retired") and (name in only if only else record.get("auto"))]
    waiting = [name for name in names if board.next_for(office, name)[0] is not None]
    results: list[dict] = []
    if dry_run:
        return [launch(office, name, dry_run=True) for name in waiting]
    gate = threading.Semaphore(max(1, limit))

    def work(name: str) -> None:
        with gate:
            try:
                results.append(launch(office, name))
            except CrewError as error:
                results.append({"agent": name, "error": str(error)})

    threads = [threading.Thread(target=work, args=(name,)) for name in waiting]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


# --------------------------------------------------------------------------------------- the edit guard
def guard(office: Office, agent: str, file_path: str, cwd: Path | None = None) -> tuple[bool, str]:
    """Whether `agent` may write `file_path` now. Hooks of the vendors' CLIs call this before an edit."""
    record = office.agent(agent)
    path = Path(file_path)
    path = (path if path.is_absolute() else (cwd or Path.cwd()) / path).resolve()
    for folder in (office.out_dir(agent), office.tmp_dir(agent)):
        if path.is_relative_to(folder.resolve()):
            return True, ""
    mine = (office.root / "wt" / agent).resolve()
    if not path.is_relative_to(mine) or len(path.relative_to(mine).parts) < 2:
        return False, (f"{path} is outside your worktrees: write output to {office.out_dir(agent).as_posix()}, and "
                       f"change the office only through crew commands")
    repo, *rest = path.relative_to(mine).parts
    relative = "/".join(rest)
    if record["role"] == "review":
        return False, "a reviewer changes nothing in the worktree: write the review to your output folder"
    task = board.current_of(board.all_tasks(office), agent)
    if task is None:
        return False, "you hold no task: `crew next` gives you one before you edit"
    if task["repo"] != repo:
        return False, f"{task['id']} is in repository '{task['repo']}': this file is in '{repo}'"
    allowed = task["paths"] + office.repo(repo).shared + [e["path"] for e in task["excursions"]]
    if globs.match_any(relative, allowed) and not globs.match_any(
            relative, office.repo(repo).config["gates"]["static"]["ignored"]):
        ignored = subprocess.run(["git", "check-ignore", "-v", relative], cwd=mine / repo, capture_output=True,
                                 text=True)
        if ignored.returncode == 0:  # git would leave it behind: say so before it is written
            rule = ignored.stdout.split("\t")[0].strip()
            return False, (f"{relative} is ignored by git ({rule}): it would not be delivered. Give it a name no "
                           f"ignore rule matches")
    if globs.match_any(relative, allowed):
        return True, ""
    return False, (f"{relative} is outside {task['id']}'s paths ({', '.join(task['paths'])}). If the task needs "
                   f"it, declare it: crew excursion {relative} --why \"...\"; if it belongs to another task, ask "
                   f"its owner")


def guard_from_hook(office: Office, agent: str, payload: str) -> tuple[bool, str]:
    """A hook's JSON on stdin (`tool_input.file_path` and `cwd`, as Claude Code sends them)."""
    try:
        data = json.loads(payload) if payload.strip() else {}
    except ValueError:
        return True, ""  # not a hook call this guard understands: the gate still checks ownership
    tool_input = data.get("tool_input") or {}
    target = tool_input.get("file_path") or tool_input.get("notebook_path") or tool_input.get("path")
    cwd = Path(data["cwd"]) if data.get("cwd") else None
    return guard(office, agent, target, cwd) if target else (True, "")


def doctor(office: Office | None) -> list[tuple[str, bool, str]]:
    """What this machine has of what the crew uses."""
    from .buildtools import find_ninja, vs_environment
    from .gates import find_clang_format

    checks = []
    for name in ("git", "cmake", "claude", "codex", "gemini"):
        found = shutil.which(name)
        version = ""
        if found:
            process = subprocess.run([found, "--version"], capture_output=True, text=True, errors="replace")
            output = (process.stdout or process.stderr).strip()
            version = output.splitlines()[0] if output else ""
        checks.append((name, bool(found), version or ("not found" if not found else found)))
    ninja = find_ninja()
    checks.append(("ninja", bool(ninja), ninja or "not found (the Visual Studio generator is used)"))
    if os.name == "nt":
        checks.append(("Visual Studio C++", vs_environment() is not None, "x64 tools environment"))
    checks.append(("cores", True, cores.describe(office.machine().get("cores") if office else None)))
    if office is not None:
        tool, version = find_clang_format(office)
        checks.append(("clang-format 18", bool(tool), tool or f"not found ({version or 'none'}): C++ changes "
                       "cannot pass the format check"))
        state = read_json(office.dir / "office.json", {})
        checks.append(("office", bool(state), f"{office.dir} (protocol {state.get('protocol')})"))
        for repo in office.repos():
            described = repo.there and repo.config["described"]
            checks.append((f"repository {repo.name}", described, f"{repo.worktree} on {repo.integration}" + (
                "" if described else ": no crew.json there yet (no rules apply)" if repo.there else
                ": gone from where it was registered (`crew repo retire` takes it off the board)")))
    return checks
