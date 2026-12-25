"""The board as a person or an agent reads it: a few lines of text, or one HTML page."""

from __future__ import annotations

import html
import re
from pathlib import Path

from . import board, kit, locks, loop, mail
from .office import Office
from .store import CrewError, expired, now, parse_stamp, read_json, stamp, write_text

PICTURES = (".png", ".jpg", ".jpeg", ".gif", ".webp")
ORDER = ("doing", "changes", "blocked", "delivered", "approved", "ready", "draft", "merged", "cancelled")


def ago(text: str | None) -> str:
    if not text:
        return ""
    seconds = int((now() - parse_stamp(text)).total_seconds())
    future = seconds < 0
    seconds = abs(seconds)
    value = f"{seconds // 86400}d" if seconds >= 86400 else f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" \
        if seconds >= 3600 else f"{seconds // 60}m"
    return f"in {value}" if future else f"{value} ago"


def snapshot(office: Office) -> dict:
    """Everything the views show, read once."""
    tasks = board.all_tasks(office)
    agents = office.agents()
    doing = {t["assignee"]: t for t in tasks if t["status"] == "doing"}
    reviewing = {agent: t for t in tasks for agent in board.reviewing(t)}
    heads, kits = {}, {}
    for repo in office.repos():
        try:
            heads[repo.name] = {"integration": repo.integration, "head": repo.head()[:10]}
        except CrewError:
            heads[repo.name] = {"integration": repo.integration, "head": "?" if repo.there else
                                "GONE (the repository is not where it was registered; its tasks wait)"}
        newest = kit.latest(office, repo.name)
        kits[repo.name] = newest["name"] if newest else None
    needs_person = [(t, c) for t in tasks if t["status"] in ("delivered", "approved")
                    for c in board.pending_verdicts(t)]
    stale = [t for t in tasks if t["status"] == "doing" and t.get("lease") and expired(t["lease"]["until"])]
    waiting_snapshot = [t for t in tasks if t["status"] == "delivered" and t.get("snapshot")]
    questions = [m for m in mail.unread(office, "director") if m.get("kind") == "question"] \
        if "director" in agents else []
    return {"tasks": tasks, "agents": agents, "doing": doing, "reviewing": reviewing, "heads": heads, "kits": kits,
            "needsPerson": needs_person, "stale": stale, "snapshots": waiting_snapshot, "questions": questions,
            "gpu": locks.gpu_holder(office)}


def repositories_line(view: dict) -> str:
    return "; ".join(f"{name} {info['integration']}@{info['head']}" + (f" kit {view['kits'][name]}"
                                                                         if view["kits"][name] else "")
                     for name, info in view["heads"].items())


def spent(task: dict) -> str:
    """What a task has cost so far, in a few words (empty: no session yet)."""
    sessions = task.get("sessions", 0) + task.get("reviewSessions", 0)
    if not sessions:
        return ""
    tokens = (task.get("cost") or {}).get("in") or 0
    return f"{sessions} session{'s' if sessions != 1 else ''}" + (f", {loop.amount(tokens)} tokens in" if tokens else "")


def costs_text(office: Office, everything: bool = False) -> str:
    """What each task has taken, the dearest first: where the tokens go, and how often it went round."""
    tasks = [task for task in board.all_tasks(office) if (task.get("cost") or {}).get("in")
             and (everything or task["status"] not in board.CLOSED)]
    lines = [f"{'task':<9}{'state':<11}{'risk':<8}{'sessions':>9}{'reviews':>9}{'returned':>10}{'tokens in':>11}"
             f"{'by reviews':>12}{'out':>9}{'cost':>10}  title"]
    totals = {"in": 0, "out": 0, "usd": 0.0}
    for task in sorted(tasks, key=lambda t: -t["cost"]["in"]):
        cost = task["cost"]
        reviews = cost.get("reviews")  # not told apart in what was booked before it was
        for key in totals:
            totals[key] += cost.get(key) or 0
        lines.append(f"{task['id']:<9}{task['status']:<11}{task['risk']:<8}{task.get('sessions', 0):>9}"
                     f"{task.get('reviewSessions', 0):>9}{board.returns(task):>10}{loop.amount(cost['in']):>11}"
                     f"{loop.amount(reviews['in']) if reviews else '-':>12}{loop.amount(cost.get('out') or 0):>9}"
                     f"{'$%.2f' % cost['usd'] if cost.get('usd') else '-':>10}  {task['title'][:60]}"
                     + (" [" + ", ".join(f"{model} {loop.amount(tokens)}" for model, tokens in cost["models"].items())
                        + "]" if cost.get("models") else ""))
    lines.append(f"{len(tasks)} task(s): {loop.amount(totals['in'])} tokens in, {loop.amount(totals['out'])} out"
                 + (f", ${totals['usd']:.2f} where the vendor names a price" if totals["usd"] else ""))
    return "\n".join(lines)


def run_line(office: Office) -> str | None:
    """The loop that is going, if one is (`crew run`)."""
    state = read_json(loop.state_file(office))
    if not state or state.get("ended") or not loop.going(office):
        return None
    running = ", ".join(f"{job['agent']} on {job['task']}" if job["kind"] == "session" else f"merging {job['task']}"
                        for job in state.get("running") or []) or state.get("waits") or "between sessions"
    return (f"run: going since {state['began'][11:16]} (process {state['pid']}), {len(state['sessions'])} session(s) "
            f"done; now: {running} (`crew stop` ends it after its sessions)")


def status_text(office: Office, everything: bool = False) -> str:
    view = snapshot(office)
    tasks, agents = view["tasks"], view["agents"]
    counts = {s: sum(1 for t in tasks if t["status"] == s) for s in board.STATUSES}
    many = len(view["heads"]) > 1
    lines = [f"crew at {office.root.as_posix()} | GPU {view['gpu']}",
             f"repositories: {repositories_line(view)}",
             "tasks: " + ", ".join(f"{counts[s]} {s}" for s in ORDER if counts[s]) if tasks else "tasks: none"]
    going = run_line(office)
    if going:
        lines.append(going)
    if agents:
        lines.append("agents:")
        for name, record in agents.items():
            if record.get("retired"):
                continue
            task = view["doing"].get(name)
            review = view["reviewing"].get(name)
            what = f"doing {task['id']} (lease ends {ago(task['lease']['until'])})" if task and task.get("lease") \
                else f"reviewing {review['id']}" if review else "idle"
            spend = f" | {record['runs']} runs" + (f", ${record['costUsd']:.2f}" if record.get("costUsd") else "") \
                if record.get("runs") else ""
            lines.append(f"  {name:<18} {record['role']:<16} {record['vendor']:<7} {what}{spend}")
    shown = [t for t in tasks if everything or t["status"] not in board.CLOSED]
    if shown:
        lines.append("board:")
        for task in sorted(shown, key=lambda t: (ORDER.index(t["status"]), t["priority"], board.sort_key(t["id"]))):
            who = task["assignee"] or "-"
            waits = board.waiting_on(task, tasks) if task["status"] == "ready" else []
            extra = f" (waits for {', '.join(waits)})" if waits else ""
            if task["status"] in ("changes", "blocked") and task["note"]:
                extra += f" ({task['note'][:70]})"
            if spent(task) and task["status"] != "ready":
                extra += f" [{spent(task)}]"
            where = f"{task['repo']:<8} " if many else ""
            lines.append(f"  {task['id']:<8} {task['status']:<9} P{task['priority']} {where}{who:<18} "
                         f"{task['title'][:60]}{extra}")
    for task, criterion in view["needsPerson"]:
        lines.append(f"NEEDS A PERSON: {task['id']} {criterion['id']}: {criterion['text'][:90]} "
                     f"(`crew verdict {task['id']} {criterion['id']} --accept|--reject`)")
    for task in view["stale"]:
        lines.append(f"STALE: {task['id']} lease of {task['assignee']} ended {ago(task['lease']['until'])} "
                     f"(`crew task release {task['id']}` returns it to the board)")
    for task in view["snapshots"]:
        lines.append(f"WAITS FOR A COMMIT: {task['id']} (`crew snapshot {task['id']}` outside a sandbox)")
    if view["questions"]:
        lines.append(f"QUESTIONS for the director: {len(view['questions'])} (`crew inbox --agent director`)")
    return "\n".join(lines)


CSS = """
:root{color-scheme:light dark;--bg:#f6f5f2;--card:#fff;--ink:#1c1b19;--dim:#6b675f;--line:#dedad2;--accent:#0b6e4f;
--warn:#b4530a;--bad:#a3262a}
@media(prefers-color-scheme:dark){:root{--bg:#161513;--card:#201f1c;--ink:#ece9e2;--dim:#9a958b;--line:#34322d;
--accent:#5fc49f;--warn:#e0984a;--bad:#e5777a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,"Segoe UI",sans-serif}
header{padding:18px 24px 10px;border-bottom:1px solid var(--line)}h1{font-size:18px;margin:0 0 4px}
.meta{color:var(--dim);font-size:13px}main{padding:16px 24px 40px}
.alerts div{border-left:3px solid var(--warn);background:var(--card);padding:6px 10px;margin:0 0 6px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;align-items:start}
.col h2,.section{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim);margin:14px 0 6px}
.task{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px 10px;margin-bottom:8px}
.task b{font-variant-numeric:tabular-nums}.task .who{color:var(--dim);font-size:12px}.task .note{color:var(--warn);font-size:12px}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:6px}
td,th{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
th{font-size:12px;color:var(--dim);font-weight:600}tr:last-child td{border-bottom:0}
.task details{margin-top:6px;font-size:13px}.task summary{color:var(--dim);cursor:pointer}
.task .brief{white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0 0}.task img{display:block;max-width:100%;margin-top:6px}
.pill{display:inline-block;font-size:11px;padding:0 6px;border:1px solid var(--line);border-radius:9px;color:var(--dim)}
.high{color:var(--bad);border-color:var(--bad)}.repo{color:var(--accent);border-color:var(--accent)}
"""


def flowing(text: str) -> str:
    """A text that was wrapped at a fixed width, for a page that wraps it itself: a line goes on the one before it,
    unless it begins something (a heading, an item, a table's row) or belongs to a command."""
    lines: list[str] = []
    fenced = False
    for line in text.splitlines():
        before = lines[-1] if lines else ""
        fence = line.lstrip().startswith("```")
        starts = fence or fenced or line.startswith(" " * 4) or re.match(r"\s*([-*>|#]|\d+\.\s)", line)
        ended = not before.strip() or before.startswith(("#", " " * 4)) or before.lstrip().startswith("```")
        if starts or ended or not line.strip():
            lines.append(line)
        else:
            lines[-1] = f"{before} {line.strip()}"
        fenced ^= fence
    return "\n".join(lines)


def details(office: Office, task: dict) -> str:
    """What a task asks for and the evidence kept with it, to unfold: a person decides about a draft by these."""
    esc = html.escape
    brief = flowing(board.brief_of(office, task["id"]).strip())
    asks = "\n".join(f"{criterion['id']} [{criterion['kind']}] {criterion['text']}" for criterion in task["accept"])
    shown = []
    for path in board.evidence_of(office, task["id"]):
        inside = f"<img src='{esc(path.as_uri())}' alt='{esc(path.name)}' loading='lazy'>" \
            if path.suffix.lower() in PICTURES else ""
        shown.append(f"<a href='{esc(path.as_uri())}' target='_blank'>{inside}{esc(path.name)}</a>")
    return (f"<details><summary>what it asks for{f' ({len(shown)} to look at)' if shown else ''}</summary>"
            f"<div class='brief'>{esc(brief + chr(10) * 2 if brief else '')}{esc(asks)}</div>{'<br>'.join(shown)}</details>")


def board_html(office: Office) -> str:
    view = snapshot(office)
    tasks, agents = view["tasks"], view["agents"]
    esc = html.escape
    alerts = [f"A person decides: <b>{esc(t['id'])}</b> {esc(c['id'])} {esc(c['text'])}" for t, c in view["needsPerson"]]
    alerts += [f"Stale lease: <b>{esc(t['id'])}</b> ({esc(t['assignee'])}, ended {ago(t['lease']['until'])})"
               for t in view["stale"]]
    alerts += [f"Waits for a commit outside the sandbox: <b>{esc(t['id'])}</b>" for t in view["snapshots"]]
    if view["questions"]:
        alerts.append(f"{len(view['questions'])} question(s) for the director")
    columns = []
    for status in ("draft", "ready", "doing", "delivered", "changes", "approved", "blocked", "merged"):
        group = [t for t in tasks if t["status"] == status]
        if not group:
            continue  # its place is worth more to the others: a brief unfolded needs a wide column
        if status == "merged":
            group = sorted(group, key=lambda t: t.get("mergedAt", ""), reverse=True)[:12]
        else:
            group = sorted(group, key=lambda t: (t["priority"], board.sort_key(t["id"])))
        cards = []
        for task in group:
            waits = board.waiting_on(task, tasks) if status == "ready" else []
            note = f"waits for {', '.join(waits)}" if waits else task["note"] if status in ("changes", "blocked") else ""
            risk = " <span class='pill high'>high risk</span>" if task["risk"] == "high" else ""
            risk += " <span class='pill'>bug</span>" if task["kind"] == "bug" else ""
            cards.append(f"<div class='task'><b>{esc(task['id'])}</b> <span class='pill'>P{task['priority']}</span> "
                         f"<span class='pill repo'>{esc(task['repo'])}</span>{risk}<br>{esc(task['title'])}"
                         f"<div class='who'>{esc(task['role'])}"
                         f"{' · ' + esc(task['assignee']) if task['assignee'] else ''}"
                         f"{' · ' + esc(spent(task)) if spent(task) else ''}</div>"
                         + (f"<div class='note'>{esc(note[:140])}</div>" if note else "")
                         + (details(office, task) if status != "merged" else "") + "</div>")
        columns.append(f"<div class='col'><h2>{status} · {len(group)}</h2>{''.join(cards)}</div>")
    rows = []
    for name, record in agents.items():
        if record.get("retired"):
            continue
        task = view["doing"].get(name)
        review = view["reviewing"].get(name)
        what = f"doing {task['id']}" if task else f"reviewing {review['id']}" if review else "idle"
        cost = f"${record['costUsd']:.2f}" if record.get("costUsd") else ""
        rows.append(f"<tr><td>{esc(name)}</td><td>{esc(record['role'])}</td><td>{esc(record['vendor'])}</td>"
                    f"<td>{esc(what)}</td><td>{record.get('runs', 0)}</td><td>{cost}</td>"
                    f"<td>{esc(ago(record.get('lastRun')))}</td></tr>")
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>Crew board</title><style>{CSS}</style></head><body>"
            f"<header><h1>Crew board</h1><div class='meta'>{esc(repositories_line(view))} · GPU {esc(view['gpu'])} · "
            f"written {esc(stamp()[:16])}</div></header><main>"
            f"<div class='alerts'>{''.join(f'<div>{a}</div>' for a in alerts)}</div>"
            f"<div class='cols'>{''.join(columns) or '<div class=meta>No task is on the board.</div>'}</div>"
            f"<div class='section'>Agents</div><table><tr><th>Agent</th><th>Role</th><th>Vendor</th><th>Now</th>"
            f"<th>Runs</th><th>Cost</th><th>Last run</th></tr>{''.join(rows)}</table></main></body></html>\n")


def write_board(office: Office, path: Path | None = None) -> Path:
    path = path or office.dir / "board.html"
    write_text(path, board_html(office))
    return path


def refresh_board(office: Office) -> None:
    """Writes the page again where something has happened since: who opens it sees what was just filed or decided."""
    page, events = office.dir / "board.html", office.dir / "events.jsonl"
    if events.is_file() and not (page.is_file() and page.stat().st_mtime_ns > events.stat().st_mtime_ns):
        write_board(office)
