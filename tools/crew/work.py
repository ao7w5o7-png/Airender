"""Taking work up: the claim on the board, and the worktree that follows it.

`crew next` does this inside a session. The launcher does it before one, outside the agent's sandbox: a
sandbox that keeps `.git` read-only cannot move a worktree to a branch or make a checkout, so the session
has to find both in place.
"""

from __future__ import annotations

import re

from . import board, gitops, mail
from .kit import Tools
from .office import Office
from .store import CrewError


def take(office: Office, agent: str, here: str | None = None, task_id: str | None = None,
         read_mail: bool = True, catch_up: bool = False) -> dict:
    """Gives `agent` its next work, or `task_id`: claims it or starts its review, and puts the agent's
    worktree where the work is. New work is taken in repository `here` only. With `catch_up`, a branch that
    exists follows the integration branch where it can (`gitops.catch_up`): before a session, never in one,
    where files would change under the agent. Returns the task (None: nothing to do), the capacity it is
    taken in, the mail not seen before, a task that waits in another repository and what catching up did."""
    if task_id and not re.fullmatch(r"[A-Z]+-[0-9]+", task_id):
        raise CrewError(f"'{task_id}' is not a task's id (they look like ENG-12): run `next` without one to take "
                        f"your next work")
    with office.change():
        task, action = board.next_for(office, agent, here)
        elsewhere = None
        if task is None and here:
            elsewhere = board.next_for(office, agent)[0]
        if task_id:
            task, action = board.load(office, task_id), "claim"
            if office.agent(agent)["role"] == "review":
                action = "review"
            elif task["status"] == "changes":
                action = "answer"
            elif task["status"] == "doing" and task["assignee"] == agent:
                action = "continue"
        new_mail = mail.unread(office, agent) if read_mail else []
        if read_mail:
            mail.mark_read(office, agent)
        before = dict(task) if task else None
        if action in ("claim", "answer"):
            task = board.claim(office, agent, task["id"])
        elif action == "review":
            task = board.review_start(office, agent, task["id"])
    caught = None
    try:
        if action in ("claim", "answer", "continue"):
            base = gitops.start_branch(office, agent, task)
            if catch_up:
                caught = gitops.catch_up(office, agent, task)
                if caught:
                    with office.change():
                        office.event("task.catchup", by=agent, **caught)
                    if caught["how"] != "behind":
                        base = gitops.merge_base(office.worktree(agent, task["repo"]),
                                                 office.repo(task["repo"]).integration)
            if task.get("base") != base:
                with office.change():
                    task = board.load(office, task["id"])
                    task["base"] = base
                    board.save(office, task)
        elif action == "review":
            gitops.detach_for_review(office, agent, task)
    except CrewError:
        if action in ("claim", "answer", "review"):  # the worktree could not follow: give the claim back
            with office.change():
                if action == "review":  # only this agent's: another reviewer may be at the same delivery
                    board.review_drop(office, agent, task["id"])
                else:
                    fresh = board.load(office, task["id"])
                    for key in ("status", "assignee", "lease", "branch", "pins", "decisions"):
                        fresh[key] = before[key]
                    board.save(office, fresh)
                office.event("task.claim.undone", task=task["id"], by=agent)
        raise
    return {"task": task, "action": action, "mail": new_mail, "elsewhere": elsewhere, "caughtUp": caught}


def prepare(office: Office, agent: str, repo: str) -> None:
    """Makes what a session in a repository reads but may be unable to make itself: the source of the
    repositories it is built on, where their kits carry no SDK."""
    where = office.repo(repo)
    tools = Tools(office, where, office.worktree(agent, repo))
    for used in where.uses():
        try:
            if tools.sdk(used["repo"]) is None:
                tools.source_root(used["repo"])
        except CrewError:
            pass  # a repository that is not there yet: the session's own commands say so
