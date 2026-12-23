"""A scripted stand-in for an agent: it follows the crew's protocol without a model.

The launcher starts it like any vendor's CLI (`vendors.mock` in team.json). It asks the office what to do
and does what the task's brief scripts in a fenced block:

    ```mock
    {"write": {"docs/design/note.md": "text\n"}, "delete": [], "excursion": {"PATH": "why"},
     "report": {"A2": "not met"}, "block": "what is needed", "review": ["changes", "approve"],
     "idle": false, "silent": false,
     "rounds": [{...first delivery...}, {...after the first review...}],
     "sessions": [{...the author's first session...}, {...its second...}]}
    ```

`idle` ends an author's session without a delivery, `silent` a reviewer's without a verdict: what a run of
the loop has to survive.

Without a script it writes one file inside the task's paths and reports every criterion met; as a reviewer
it approves. It exists for tests of the mechanism and for dry runs that cost no tokens: what it writes says
nothing about a real agent's work.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crew import board, cli  # noqa: E402
from crew.office import Office  # noqa: E402

BLOCK_RE = re.compile(r"```mock\s*\n(.*?)\n```", re.DOTALL)


def crew(*args: str) -> tuple[int, str]:
    """A crew command, in this process: the copy this file belongs to."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args), installed=True)
    return code, out.getvalue() + err.getvalue()


def script_of(office: Office, task: dict) -> dict:
    match = BLOCK_RE.search(board.brief_of(office, task["id"]))
    script = json.loads(match[1]) if match else {}
    rounds = script.get("rounds")
    if rounds:
        script = {**script, **rounds[min(len(task["reviews"]), len(rounds) - 1)]}
    turns = script.get("sessions")
    if turns:
        script = {**script, **turns[min(max(task.get("sessions", 1), 1) - 1, len(turns) - 1)]}
    return script


def default_file(task: dict) -> str:
    pattern = task["paths"][0]
    if not any(c in pattern for c in "*?["):
        return pattern
    folder = pattern.split("*")[0].rstrip("/")
    return f"{folder}/{task['id'].lower()}.md" if folder else f"{task['id'].lower()}.md"


def work(office: Office, agent: str, task: dict) -> str:
    script = script_of(office, task)
    worktree = office.worktree(agent, task["repo"])
    if script.get("idle"):
        return f"{task['id']}: the script ends without a delivery"
    if script.get("block"):
        code, text = crew("block", "--agent", agent, "--need", script["block"])
        return f"blocked {task['id']}: {text.strip()}"
    for path, why in script.get("excursion", {}).items():
        code, text = crew("excursion", "--agent", agent, path, "--why", why)
        if code:
            return f"excursion refused: {text.strip()}"
    writes = script.get("write")
    if writes is None:
        writes = {default_file(task): f"# {task['title']}\n\nWritten by the mock agent for {task['id']}.\n"}
    for path, content in writes.items():
        target = worktree / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
    for path in script.get("delete", []):
        (worktree / path).unlink(missing_ok=True)
    answers = script.get("report", {})
    lines = [f"# {task['id']}: delivery by the mock agent", "", "Files: " + ", ".join(writes) + ".", ""]
    lines += [f"{c['id']}: {answers.get(c['id'], 'met')} - scripted" for c in task["accept"]]
    report = office.out_dir(agent) / f"{task['id']}-report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    code, text = crew("deliver", "--agent", agent, "--report", str(report))
    return f"deliver {task['id']}: exit {code}\n{text.strip()}"


def review(office: Office, agent: str, task: dict) -> str:
    script = script_of(office, task)
    verdicts = script.get("review", ["approve"])
    verdict = verdicts[min(len(task["reviews"]), len(verdicts) - 1)]
    if script.get("silent"):
        return f"review {task['id']}: the script ends without a verdict"
    lines = [f"# Review of {task['id']} by the mock agent", "",
             f"Checked: the diff {task['base'][:10]}...{task['head'][:10]} against the brief (scripted).", ""]
    lines += [f"{name}: settled - scripted" for name in board.answers_due(office, task)]
    if verdict == "changes":
        lines.append(f"F1: {task['paths'][0]}:1: a scripted finding; it is settled by delivering again.")
        lines.append(board.dimension_stub(office, how="scripted", logic="finding F1"))
    else:
        lines.append("Nothing returns it.")
        lines.append(board.dimension_stub(office, how="scripted"))
    path = office.out_dir(agent) / f"{task['id']}-review.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    code, text = crew("review", "--agent", agent, task["id"], "--verdict", verdict, "--file", str(path))
    return f"review {task['id']} ({verdict}): exit {code}\n{text.strip()}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", required=True)
    args, _ = parser.parse_known_args()
    code, text = crew("next", "--agent", args.agent)
    if code:
        print(text)
        return code
    office = Office.find()
    tasks = board.all_tasks(office)
    mine = board.current_of(tasks, args.agent)
    reviewing = next((t for t in tasks if args.agent in board.reviewing(t)), None)
    if mine:
        print(work(office, args.agent, mine))
    elif reviewing:
        print(review(office, args.agent, reviewing))
    else:
        print("nothing to do")
    return 0


if __name__ == "__main__":
    sys.exit(main())
