"""Which model works on what.

The strongest model is not the best one for every task: it takes more of the plan and more time, and a plain change
comes out the same. What a session runs on follows from what its task needs and from what the accounts have left
(team.json `models`; the accounts: limits.py):

- **The task's difficulty** (`easy`, `medium`, `hard`) names a grade: `light`, `middle` or `strong`. Every vendor has
  a model for each, and the grade says how hard it thinks. The director says the difficulty; else the risk does.
- **Every further session raises it.** What one session of a light model did not bring through (a failed gate,
  findings, nothing handed in) goes to a middle one, what two of a middle one did not to a strong one: cheap first,
  and never cheap for long.
- **A floor.** A review and a task of high risk get no light model: what they miss costs more than they save.
- **The account.** A new task goes to the vendor `first` names while its account has room, else to one that has.
  Work that reads much and is not hard (`bulk`) goes to the vendor `bulk` names. A review goes where there is room too,
  and there to another vendor than its author's first: another model sees other mistakes.

A model kept for one agent in the roster (`crew agent edit NAME --model M`) or named for one session holds against all
of it. `crew limits` shows the accounts and what a task would get now.
"""

from __future__ import annotations

import time

from . import board, limits
from .office import Office

GRADES = ("light", "middle", "strong")


def settings(office: Office) -> dict:
    return office.config.get("models") or {}


def graded(office: Office, vendor: str) -> dict:
    """The vendor's model of each grade (empty: it has none, and runs on its own default)."""
    return settings(office).get("vendors", {}).get(vendor) or {}


# --------------------------------------------------------------------------------------- what a session runs on
def difficulty(office: Office, task: dict) -> str:
    return task.get("difficulty") or settings(office)["byRisk"][task["risk"]]


def grade(office: Office, task: dict, action: str) -> str:
    """The grade of the task's next session. A review has that of the session it reads, and a middle one at
    least."""
    middle = GRADES.index("middle")
    at = GRADES.index(settings(office)["grades"][difficulty(office, task)])
    if task["risk"] == "high":
        at = max(at, middle)
    tried = task.get("sessions", 0) - (1 if action == "review" else 0)
    while at < len(GRADES) - 1 and tried > at:  # a light model has one session, a middle one two
        tried -= at + 1
        at += 1
    return GRADES[max(at, middle) if action == "review" else at]


def effort(office: Office, agent: str, task: dict | None, action: str) -> str:
    """How hard a session thinks: its grade says it, or its task (`--effort`). A review that judges the answers to
    findings reads a small change."""
    table = settings(office).get("effort") or {}
    if task is None:
        return table.get("middle", "")
    if action == "review" and board.scope(office, task, agent) == "answer":
        return table.get("answer", "")
    return task.get("effort") or table.get(grade(office, task, action), "")


def usable(office: Office, vendor: str, level: str, accounts: dict[str, dict]) -> str:
    """The vendor's model of a grade ('' is its default). One whose own window is used up is passed over for the
    next stronger one, else the next lighter."""
    names, without = graded(office, vendor), accounts.get(vendor, {}).get("without") or ()
    at = GRADES.index(level)
    for name in (*GRADES[at:], *reversed(GRADES[:at])):
        if names.get(name) and not any(model in names[name] for model in without):
            return names[name]
    return names.get(level, "")


def choose(office: Office, agent: str, task: dict | None, action: str, model: str | None = None) -> dict:
    """What a session of `agent` runs on: `model` and `effort`."""
    record = office.agent(agent)
    kept = model or record.get("model")
    level = grade(office, task, action) if task else "middle"
    return {"model": kept or usable(office, record["vendor"], level, limits.accounts(office)),
            "effort": effort(office, agent, task, action)}


def words(choice: dict) -> str:
    return ", ".join(part for part in (choice["model"], choice["effort"] and f"{choice['effort']} effort") if part)


# --------------------------------------------------------------------------------------- who takes it
def short(vendor: str, accounts: dict[str, dict]) -> float:
    """0 while the vendor's account has room; of those that run short, the least has the most left for its time."""
    account = accounts.get(vendor)
    return 3.0 - account["share"] if account and account["state"] in ("low", "out") else 0.0


def rank_reader(maker: str, vendor: str, accounts: dict[str, dict]) -> float:
    """How well a vendor suits a review of what `maker`'s model wrote, the lowest best. Every vendor's will do: what
    makes a review independent is a new session that had no part in the work."""
    return short(vendor, accounts) or float(vendor == maker)


def rank(office: Office, task: dict, action: str, vendor: str, accounts: dict[str, dict]) -> float:
    """How well a vendor suits a new session on the task, the lowest best (the loop asks: `plan`)."""
    if action == "review":
        return rank_reader(office.agent(task["assignee"])["vendor"], vendor, accounts)
    rules = settings(office)
    bulk = task.get("bulk") and grade(office, task, action) != "strong"
    return short(vendor, accounts) or float(vendor != rules.get("bulk" if bulk else "first"))


# --------------------------------------------------------------------------------------- telling
def report(office: Office, now: float | None = None) -> list[str]:
    """The accounts, and what a new task would get now."""
    now = time.time() if now is None else now
    accounts = limits.accounts(office, now)
    lines = [f"{vendor:<8}{account['state']:<9}{account['text']}"
             + (f"; the crew waits until {time.strftime('%d %b %H:%M', time.localtime(account['until']))}"
                if account["state"] == "out" else "") for vendor, account in accounts.items()]
    able = [vendor for vendor, account in accounts.items() if account["state"] != "out"]
    if not able:
        return lines
    for title, bulk in (("a new task", False), ("one that reads much (`--bulk`)", True)):
        lines.append(f"{title}:")
        for name, level in settings(office)["grades"].items():
            task = {"risk": "normal", "difficulty": name, "bulk": bulk, "reviews": []}
            vendor = min(able, key=lambda vendor: rank(office, task, "claim", vendor, accounts))
            choice = {"model": usable(office, vendor, level, accounts), "effort": settings(office)["effort"][level]}
            lines.append(f"  {name:<8}{vendor}: {words(choice)}")
    return lines
