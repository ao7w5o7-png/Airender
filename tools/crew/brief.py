"""The packet an agent reads when it starts: who it is, what to do now, what changed, the commands.

Every vendor's agent gets the same text from the same command, built from the office's state and the
integration branches' files. It is all an agent needs to open a session with, and it is short: logs and
long documents are named, not pasted.
"""

from __future__ import annotations

import os
from pathlib import Path

from . import board, buildtools, gates, globs, kit, mail, probes
from .kit import Tools
from .office import Office, Repo, python_command, run
from .store import CrewError, now, parse_stamp, read_json, read_text

HERE = Path(__file__).resolve().parent
ROLE_CARD_LINES = 70
REPORT_LINES = 120
FINDING_LINES = 40


def crew_command(office: Office) -> str:
    """How an agent calls this tool: the office's copy, the same for everyone in every repository."""
    installed = office.dir / "bin" / "crew.py"
    if installed.is_file():
        return " ".join(python_command()) + f" {installed.as_posix()}"
    return " ".join(python_command()) + " tools/air.py crew"


def clip(text: str, limit: int, where: str) -> str:
    lines = text.rstrip().splitlines()
    if len(lines) <= limit:
        return "\n".join(lines)
    return "\n".join(lines[:limit]) + f"\n[... {len(lines) - limit} more lines: {where}]"


def minutes_left() -> int | None:
    """How long the session this runs in still has (None: no session the launcher started)."""
    end = os.environ.get("AIR_CREW_DEADLINE")
    return max(0, int((parse_stamp(end) - now()).total_seconds() // 60)) if end else None


def end_lines(what: str) -> list[str]:
    left = minutes_left()
    if left is None:
        return []
    return [f"This session is stopped in {left} minutes (at {os.environ['AIR_CREW_DEADLINE'][11:16]}), whatever runs "
            f"then: {what}"]


def role_card(office: Office, repo: Repo | None, role: str) -> str:
    """What the role means in any repository (the team's card), then what this repository adds to it."""
    text = clip(read_text(HERE / "roles" / f"{role}.md", f"(no role card for '{role}' yet)"), ROLE_CARD_LINES,
                f"the team's card for {role}")
    path = f"docs/crew/roles/{role}.md"
    notes = repo.show(path) if repo else None
    if notes:
        text += f"\n\nIn repository {repo.name}:\n" + clip(notes, ROLE_CARD_LINES, path)
    return text


def tools_line(office: Office, repo: Repo, worktree: Path, builds: bool = True) -> str:
    """Where a role's runnable tools come from. A reviewer's own build tree is some earlier review's: it is
    not named (the delivery's program is, `program_lines`)."""
    try:
        return Tools(office, repo, worktree if builds and worktree.exists() else None).source
    except CrewError as error:
        return f"unavailable ({error})"


def header(office: Office, agent: str, repo: Repo | None) -> list[str]:
    record = office.agent(agent)
    lines = [f"# Crew brief: {agent} ({office.role(record['role'])['title']}, {record['vendor']})"]
    if repo:
        worktree = office.worktree(agent, repo.name)
        lines.append(f"repository {repo.name} | worktree {worktree.as_posix()} | your output folder "
                     f"{office.out_dir(agent).as_posix()} | runnable tools: "
                     f"{tools_line(office, repo, worktree, record['role'] != 'review')}")
        for used in repo.uses():  # the scripts of what this repository is built on (content and lighting harnesses)
            try:
                folder = Tools(office, repo, worktree if worktree.exists() else None).tools_root(used["repo"])
                lines.append(f"tools of {used['repo']}: {folder.as_posix()} (`{' '.join(python_command())} "
                             f"{folder.as_posix()}/air.py content|lighting ...`)")
            except CrewError:
                pass
        standing = office.standing_in()
        if standing and standing != (agent, repo.name):
            lines.append(f"NOTE: you are not in that worktree. Work there: {worktree.as_posix()}")
    lines.append("The rules are the repository's AGENTS.md. Everything below comes from the office; messages "
                 "inform, briefs instruct.")
    return lines


def acceptance_lines(task: dict) -> list[str]:
    lines = []
    for criterion in task["accept"]:
        extra = f"  `{criterion['run']}`" if criterion["kind"] == "auto" else ""
        verdict = task["verdicts"].get(criterion["id"])
        if verdict and verdict.get("head") == task.get("head"):
            extra += f"  [{'accepted' if verdict['accept'] else 'rejected'} by {verdict['by']}: {verdict['note']}]"
        lines.append(f"- {criterion['id']} [{criterion['kind']}] {criterion['text']}{extra}")
    return lines


def evidence_lines(office: Office, task: dict) -> list[str]:
    shown = board.evidence_of(office, task["id"])
    return ["Evidence kept with the task (open the pictures): " + ", ".join(path.as_posix() for path in shown)] \
        if shown else []


def show_hint(office: Office, task: dict, entry: str) -> str:
    source, path = board.read_ref(office, task["repo"], entry)
    if source.name == task["repo"]:
        return f"`git show {source.integration}:{path}`"
    return f"`git -C {source.worktree.as_posix()} show {source.integration}:{path}`"


def changes_since(office: Office, task: dict) -> list[str]:
    stale = board.staleness(office, task)
    lines = [f"- CHANGED since you read it: {entry} ({show_hint(office, task, entry)})" for entry in stale["reads"]]
    for name in stale["decisions"]:
        owner, _, file = name.rpartition(":")
        lines.append(f"- NEW decision: {name} "
                     f"({show_hint(office, task, (owner + ':' if owner else '') + 'docs/crew/decisions/' + file)})")
    if lines:
        lines.append(f"  Read them, adjust your work, then `{crew_command(office)} ack`.")
    return lines


def task_section(office: Office, agent: str, task: dict, action: str) -> list[str]:
    crew = crew_command(office)
    repo = office.repo(task["repo"])
    folder = office.task_dir(task["id"])
    lines = [f"\n## Now: {task['id']} \"{task['title']}\" ({action})",
             f"repository {repo.name} | branch {task['branch']} (from {repo.integration}) | priority "
             f"{task['priority']} | risk {task['risk']}",
             "You may change: " + ", ".join(task["paths"])]
    if repo.shared:
        lines.append("Small additive edits are also allowed in the shared files: " + ", ".join(repo.shared))
    if task["excursions"]:
        lines.append("Declared excursions: " + ", ".join(e["path"] for e in task["excursions"]))
    if task["reads"]:
        lines.append("Read first: " + ", ".join(task["reads"]))
    if task.get("strict"):
        lines.append(f"This task keeps as it is: {', '.join(task['strict'])}. A probe that finds a change there "
                     f"fails the gate.")
    if task["note"]:
        lines.append(f"Note: {task['note']}")
    lines += end_lines("hand in before that. What is built and checked counts, and the report names what is missing; a "
                       "later session goes on from there.")
    lines += last_gate(office, task)
    lines += changes_since(office, task)
    brief = board.brief_of(office, task["id"]).strip()
    lines += ["\n### Brief", brief or "(no brief text: the title and the acceptance criteria are the task)"]
    lines += evidence_lines(office, task)
    lines += ["\n### Acceptance (a delivery answers each one)"] + acceptance_lines(task)
    # Whoever has the task answers them: its author, or the agent that takes it over (`task release`).
    findings = board.open_findings(office, task)
    if findings:
        lines += ["\n### Findings to answer: they come before anything new", *finding_lines(office, task, findings),
                  f"Mend what each one names and no more: the next review reads your answers and what changed since, "
                  f"not the whole task again. Answer each in the report (`{next(iter(findings))}: fixed - how`, or "
                  f"`{next(iter(findings))}: not changed - why`)."]
    noted = board.review_notes(task)
    if noted:
        lines.append("\nNotes of its reviews, which ask nothing of you (take one up only where it costs a line): "
                     + "; ".join(f"{name} {title}" for name, title in noted.items()))
    if (folder / "items.json").exists():
        summary = board.items_summary(office, task["id"])
        lines += [f"\n### Batch items: {summary}",
                  f"`{crew} items next {task['id']}` leases the next one, `{crew} items done {task['id']} NAME "
                  f"--ok|--fail --note \"...\"` returns it."]
    warmed = task.get("warmedUp")
    if warmed and warmed["ok"] and os.environ.get("AIR_CREW_SESSION") == agent:
        lines += [f"\nYour tree is built: {' '.join(warmed['targets'])} at the state this session started from "
                  f"({warmed['at'][:16]}). `{crew} build --target NAME` now compiles only what you change."]
    lines += [
        "\n### Commands",
        *delivery_lines(crew, agent),
        *probe_lines(office, crew, task),
        f"- `{crew} excursion PATH --why \"...\"` declares a needed change outside your paths "
        f"(`--withdraw` takes it back).",
        f"- `{crew} block --need \"...\"` when you cannot go on: finish what does not depend on it first.",
        f"- `{crew} ask \"...\"` asks the director; `{crew} say --to NAME \"...\"` tells another agent.",
        f"- `{crew} propose -h`: file what you meet outside your task (a bug with its reproduction and its pictures, "
        f"a follow-up) as a draft for the director, instead of fixing it here.",
        f"- `{crew} build --target NAME` builds in a machine slot and prints only errors; `{crew} gpu -- COMMAND` "
        f"runs anything that renders or is timed under the GPU lock.",
        "Stay on your branch. Never commit to, merge into or push a protected branch; never push at all.",
    ]
    return lines


def finding_lines(office: Office, task: dict, findings: dict[str, dict]) -> list[str]:
    """Findings as their reviews wrote them, each under the name that answers use."""
    lines = []
    for name, finding in findings.items():
        path = board.review_path(office, task["id"], finding["review"])
        written = board.passage(read_text(path, ""), finding["name"]) or finding["title"]
        lines += [f"\n**{name}** (review {finding['review']} by {finding['by']}):",
                  clip(written, FINDING_LINES, path.as_posix())]
    return lines


def last_gate(office: Office, task: dict) -> list[str]:
    """The gate that last ran on the task, where it failed or its probes flagged something: what the next
    session has to mend, with the numbers."""
    record = gates.last_record(office, task["id"])
    if not record or record.get("tier") == "static":
        return []
    measured = probes.table(record["steps"])
    if record["ok"] and not probes.flags(record["steps"]):
        return []
    lines = [f"\n### The last gate ({record['at'][:16]}): {'passed' if record['ok'] else 'FAILED'}"]
    if not record["ok"]:
        lines.append(clip(buildtools.report([item for item in record["steps"] if not item["ok"]]), 40,
                          record.get("file", "the gate's record")))
    if measured:
        lines += ["What its probes measured (a value marked in capitals is yours to mend or to explain):"] + measured
    return lines


def probe_lines(office: Office, crew: str, task: dict) -> list[str]:
    """The probes the task's paths call for, and how its author runs them."""
    repo = office.repo(task["repo"])
    mine = [probe for probe in probes.definitions(repo) if globs.first_overlap(task["paths"], probe["when"])]
    if not mine:
        return []
    names = ", ".join(f"`{probe['name']}`" + (f" ({probe['about']})" if probe["about"] else "") for probe in mine)
    return [f"- `{crew} probe` measures your tree as the gate will, after its tests: {names}. Each value is "
            f"compared with the integration branch's: frame time, memory, a clean run, the picture. One call, a "
            f"few minutes under the GPU lock: run it once before you hand in when your change can move what it "
            f"measures, and say in the report what you found."]


def delivery_lines(crew: str, agent: str) -> list[str]:
    """How this caller delivers. A session the launcher started hands its work in and ends: the build and
    the tests run after it, where waiting costs nothing."""
    report = ("The report has a line `A1: met - evidence` (or `not met`, `n/a`) for each criterion, the commands "
              "you ran, and what is not done. Prove each criterion once, by the cheapest thing that does: a test's "
              "name, a value a probe or a report holds, one picture. No tool, table or film of your own for what a "
              "number shows.")
    if os.environ.get("AIR_CREW_SESSION") != agent:
        return [f"- `{crew} gate` checks your tree as a delivery would (ownership, hygiene, the affected builds "
                f"and tests).",
                f"- `{crew} deliver --report FILE` commits, runs the gate and hands the task to review. {report}"]
    return [f"- `{crew} deliver --report FILE` hands your work in: the quick checks run now (ownership, hygiene), "
            f"and when your session has ended the harness commits your tree, builds and tests it and passes it "
            f"to review, or returns it to you with the step that failed and its log. Hand in and end your "
            f"session: do not run `{crew} gate` first and do not wait for a result. {report}",
            f"- Before that, check your change with what it needs and no more: `{crew} build --target NAME`, the "
            f"tests by name, `{crew} gate --static` for the quick checks.",
            "- Every step reads your whole context again, and that is what a session costs: a command that runs long "
            "is one call with a long timeout, not a look every few seconds; ask for the lines you need, not for whole "
            f"logs and files. If your context was summarized, `{crew} brief` prints this again."]


def program_lines(office: Office, crew: str, task: dict) -> list[str]:
    """The program the gate built from the delivered commit, where it built one."""
    folder = kit.delivery_path(office, task["id"])
    record = read_json(folder / "delivery.json") or {}
    if record.get("commit") != task.get("head"):
        return []
    programs = ", ".join(f"`{(folder / 'bin' / app / kit.exe_name(app)).as_posix()}`" for app in record["apps"])
    shaders = f", its shaders in `{(folder / 'shaders').as_posix()}`" if (folder / "shaders").is_dir() else ""
    return [f"That gate's build of this commit: {programs}{shaders}. `{crew} kit path` names the newest kit of the "
            f"integration branch, to compare with; what renders or is timed runs as `{crew} gpu -- COMMAND`."]


def gate_section(office: Office, crew: str, task: dict) -> list[str]:
    """What the harness has already shown of the delivered commit."""
    gate_file = (task.get("gate") or {}).get("file")
    record = read_json(Path(gate_file)) if gate_file else None
    if not record:
        return []
    lines = ["\n### The gate it passed: take its results as they are, and build and run none of it again"]
    lines += [f"- {'ok' if s['ok'] else 'FAIL'} {s['name']} ({s['seconds']}s)"
              + (f" log: {Path(s['log']).as_posix()}"
                 if s.get("log") and s["name"].startswith(("test", "python")) else "")
              for s in record["steps"]]
    lines += [f"  {note}" for s in record["steps"] if s.get("always") and not s.get("probe") for note in s["detail"]]
    lines += program_lines(office, crew, task)
    measured = probes.table(record["steps"])
    if measured:
        flagged = probes.flags(record["steps"])
        lines += ["\n### What its probes measured",
                  "The delivered tree against the integration branch, on this machine, under the GPU lock."
                  + (f" FLAGGED: {', '.join(flagged)}. Answer each flag in its dimension's line: the task "
                     f"intends it (say where the brief, or a decision in it, says so), or it is a finding."
                     if flagged else "")]
        lines += measured
        lines.append("A picture named above is a PNG: open it and look.")
    return lines


WEIGHT = [
    "- `F1: file:line - what is wrong, why it matters, what settles it` is a **finding** and returns the delivery. It "
    "is one of these: a criterion of the brief is not met; input that really occurs brings a wrong result, a crash, a "
    "leak or a race; a cost beyond what the brief allows (beyond the noise, where it says nothing) on a path that "
    "runs often; a contract broken without its document; something the change adds could break and no test or probe "
    "would show it.",
    "- `N1: ...` is a **note** and returns nothing: a case no real data meets, a cost within the noise, wording, one "
    "more test of what is covered, an old fault this change does not touch. The director reads the notes at the "
    "merge and makes a task of one that matters.",
    "- A return costs an author's session and another review: weigh a finding against that, and when in doubt whether "
    "it matters, it is a note. What is wrong and matters is always a finding.",
]


def review_section(office: Office, agent: str, task: dict) -> list[str]:
    crew = crew_command(office)
    folder = office.task_dir(task["id"])
    author = office.agent(task["assignee"])
    whole = board.scope(office, task, agent) == "full"
    due, dimensions = board.answers_due(office, task), board.dimensions_due(office, task, agent)
    lines = [
        f"\n## Now: review {task['id']} \"{task['title']}\"" + ("" if whole else ": the answers of its author"),
        f"repository {task['repo']} | by {task['assignee']} ({author['vendor']}), delivery "
        f"{task.get('deliveries', 1)} of {task.get('deliveredAt', '')[:16]}, commit {(task.get('head') or '')[:10]} | "
        f"risk {task['risk']}",
        f"Your worktree is at that commit, detached. Change nothing there: write the review to a file in "
        f"{office.out_dir(agent).as_posix()}.",
        *end_lines("give your verdict before that."),
    ]
    lines += change_lines(office, agent, task, whole)
    lines.append("It may change: " + ", ".join(task["paths"]))
    if task["excursions"]:
        lines.append("Excursions to judge: " + "; ".join(f"{e['path']} ({e['why']})" for e in task["excursions"]))
    if task.get("strict"):
        lines.append(f"The task keeps as it is: {', '.join(task['strict'])}.")
    if due:
        lines += ["\n### Findings this delivery answers: judge each answer", *finding_lines(office, task, due),
                  f"\nThe review has a line for each: `{next(iter(due))}: settled - what you checked`, or "
                  f"`{next(iter(due))}: open - what is still wrong`. An author may answer in words: a reason that "
                  f"holds settles a finding."]
    elif not whole:
        lines.append("\nNo finding is open: it came back from its merge or from a person. The report says what "
                     "changed.")
    brief = board.brief_of(office, task["id"]).strip()
    lines += ["\n### Brief", brief or "(none)", *evidence_lines(office, task), "\n### Acceptance"]
    lines += acceptance_lines(task)
    lines += ["\n### The author's report", clip(read_text(folder / "report.md", "(none)"), REPORT_LINES,
                                                  (folder / "report.md").as_posix())]
    lines += gate_section(office, crew, task)
    lines.append("\n### How to review")
    if whole:
        lines.append(
            "Read the whole diff, and look where a gate cannot: a wrong assumption, a case nobody named, a number that "
            "does not carry its claim, a test that would pass without the change. Settle a doubt by the smallest run "
            "that does; do not repeat the report's measurements to confirm them. Compare the result with every "
            "acceptance criterion and with AGENTS.md. A criterion marked `not met` is a finding unless the brief "
            "allows it. `human` criteria are not yours to judge: say what a person should look at.")
        lines.append("Say everything that returns it now: the next review judges the answers to it, and no more.")
    else:
        lines.append(
            f"The whole change has been read ({', '.join(sorted(board.readers(task)))}). Judge the answers and what "
            f"changed since, not the rest again: a new finding is a fault that change brought in; anything else you "
            f"meet is a note.")
    lines += WEIGHT
    if dimensions:
        every = len(dimensions) == len(office.config["review"].get("dimensions") or [])
        lines += [f"\n### Judge it in {'every dimension' if every else 'the dimensions its probes flagged'}",
                  "The review has one line for each, exactly so: `Title: ok - what you checked and found`, `Title: "
                  "finding F2`, `Title: note N1`, or `Title: n/a - why it does not apply to this change`. A line "
                  "without evidence is not a judgement."]
        lines += [f"- **{d['title']}**: {d['ask']}" for d in dimensions]
    lines += [
        "\n### The verdict",
        f"- `{crew} review {task['id']} --verdict approve --file FILE` (notes may stand in it) or `--verdict changes "
        f"--file FILE` (with at least one finding).",
        "- The file says what you checked and how, in a page: what was fine needs a line, not a table.",
        f"- Every step reads your whole context again: ask for the lines you need, not for whole files and logs. If "
        f"your context was summarized, `{crew} brief` prints this again.",
    ]
    return [line for line in lines if line != ""]


def change_lines(office: Office, agent: str, task: dict, whole: bool) -> list[str]:
    """The diff a review reads: the whole change, or what its author changed since the last review."""
    worktree = office.worktree(agent, task["repo"])
    base, head = task.get("base") or "", task.get("head") or ""

    def git(*args: str) -> str:
        return run(["git", *args], cwd=worktree, check=False).stdout if worktree.exists() and base and head else ""

    if whole:
        stat = git("diff", "--stat", f"{base}...{head}")
        return [f"The whole change: `git diff {base[:10]}...{head[:10]}`", clip(stat, 40, "git diff --stat")]
    before = next((review["head"] for review in reversed(task["reviews"])
                   if not board.judged_this_delivery(task, review)), base)
    if before == head:
        return ["The commit is the one that was reviewed: its author answered in the report alone."]
    # Only the task's own files: the branch may have followed the integration branch in between.
    mine = [name for name in git("diff", "--name-only", "-z", f"{base}...{head}").split("\0") if name]
    stat = git("diff", "--stat", before, head, "--", *mine)
    named = f" -- {' '.join(mine)}`" if len(mine) <= 12 else \
        "` for the task's files (others in it came with the integration branch)"
    return [f"What changed since the last review: `git diff {before[:10]} {head[:10]}{named}",
            clip(stat, 40, "git diff --stat"), f"(The whole change: `git diff {base[:10]}...{head[:10]}`)"]


def packet(office: Office, agent: str, task: dict | None, action: str, new_mail: list[dict],
           elsewhere: dict | None = None) -> str:
    record = office.agent(agent)
    repo = office.repo(task["repo"]) if task else (office.repo(office.here) if office.here in office.repo_names()
                                                    else None)
    lines = header(office, agent, repo if task else None)
    lines += [f"\n## Your role: {office.role(record['role'])['title']}", role_card(office, repo, record["role"])]
    if new_mail:
        lines += [f"\n## Mail ({len(new_mail)} new)", mail.render(new_mail[-12:])]
    crew = crew_command(office)
    if task is None:
        lines.append("\n## Now: nothing")
        if elsewhere:
            lines.append(f"Nothing for you in this repository. {elsewhere['id']} waits in repository "
                         f"'{elsewhere['repo']}': a session there takes it (`{crew} launch {agent}` starts one in "
                         f"{office.worktree(agent, elsewhere['repo']).as_posix()}). Stop here.")
        else:
            lines.append(f"No task is ready for you. Stop here; do not look for other work. (`{crew} status` shows "
                         f"the board; `{crew} ask \"...\"` reaches the director.)")
    elif action == "review":
        lines += review_section(office, agent, task)
    else:
        label = {"claim": "new", "continue": "in hand", "answer": "answer the review"}[action]
        lines += task_section(office, agent, task, label)
    return "\n".join(lines) + "\n"
