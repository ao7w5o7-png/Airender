"""Messages between agents: one inbox a name, read once.

A message informs; it never instructs. What an agent does comes from its task's brief, which the director
writes: a message that asks for work outside the brief is answered with a question to the director.
"""

from __future__ import annotations

from .office import Office
from .store import CrewError, append_line, read_lines, stamp


def recipients(office: Office, to: str) -> list[str]:
    agents = office.agents()
    if to == "all":
        return sorted(agents)
    if to in agents:
        return [to]
    if to.startswith("role:"):
        names = sorted(name for name, record in agents.items() if record["role"] == to[5:])
        if names:
            return names
    raise CrewError(f"nobody is '{to}' (an agent's name, role:ROLE or all)")


def send(office: Office, sender: str, to: str, text: str, task: str | None = None, kind: str = "note") -> list[str]:
    """Takes the office lock unless the caller holds it."""
    if not text.strip():
        raise CrewError("an empty message")
    names = [name for name in recipients(office, to) if name != sender]
    record = {"at": stamp(), "from": sender, "to": to, "kind": kind, "task": task, "text": text.strip()}
    with office.held():
        for name in names:
            append_line(office.dir / "mail" / f"{name}.jsonl", record)
        office.event("mail", by=sender, to=to, type=kind, task=task)
    return names


def unread(office: Office, agent: str) -> list[dict]:
    messages = read_lines(office.dir / "mail" / f"{agent}.jsonl")
    return messages[office.agent(agent).get("mailRead", 0):]


def mark_read(office: Office, agent: str) -> None:
    """Call with the office lock held."""
    agents = office.agents()
    agents[agent]["mailRead"] = len(read_lines(office.dir / "mail" / f"{agent}.jsonl"))
    office.save_agents(agents)


def everything(office: Office, agent: str) -> list[dict]:
    return read_lines(office.dir / "mail" / f"{agent}.jsonl")


def render(messages: list[dict]) -> str:
    lines = []
    for message in messages:
        about = f" [{message['task']}]" if message.get("task") else ""
        mark = "?" if message.get("kind") == "question" else "-"
        lines.append(f"{mark} {message['at'][5:16]} {message['from']}{about}: {message['text']}")
    return "\n".join(lines)
