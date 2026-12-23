"""A change read once by somebody who had no part in it, outside the board (`crew read`).

A person's own session does work of middle size itself: no task, no brief, no gate of the crew's. What it cannot do is
judge its own work. So one short session gets the change as text, may look at the code around it and do nothing else,
and answers in a few lines. It is independent because it is new: it knows the repository's rules, the change and what
that is for, not how its maker came to it or what the maker's sessions noted (`judging`). Whose model it is follows
from the accounts.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from . import buildtools, gitops, launch, limits, models
from .office import Office, run
from .store import CrewError

LARGEST = 200_000  # characters of a change that one reading takes in whole
MINUTES = 15
ASKED = """\
Read the change below once. Somebody else made it in the repository you stand in, and nobody else checks it.

Say what is wrong with it: what it is for and does not do, a wrong result, a crash, a race or a leak for input that
really occurs, a cost every frame pays, a broken rule of AGENTS.md or a broken contract, a new behaviour whose break no
test would show. Look at the code around it where that decides. Leave out style, praise, a summary, and what you only
suppose.

Change nothing, and run no build and no test. Answer with at most eight findings, the worst first, one a line:
`file:line - what is wrong - the input or state that shows it`. Where there is none, answer `nothing found`.
"""


def change(worktree: Path, base: str | None, commit: str | None, paths: list[str]) -> str:
    """The change as a diff: a commit, or what differs from HEAD (from where the branch left `base`), with the files
    git does not know yet."""
    diff = ["--no-color", "--no-ext-diff"]
    if commit:
        shown = run(["git", "show", *diff, "--diff-merges=first-parent", "--format=%B", commit, "--", *paths],
                    cwd=worktree).stdout
        return f"A commit; the files here may have changed since.\n\n{shown}" if "\ndiff --git " in shown else ""
    since = gitops.merge_base(worktree, base) if base else "HEAD"
    parts = [run(["git", "--no-optional-locks", "diff", *diff, since, "--", *paths], cwd=worktree).stdout]
    new = run(["git", "ls-files", "--others", "--exclude-standard", "-z", "--", *paths], cwd=worktree).stdout
    for name in filter(None, new.split("\0")):
        added = ["git", "diff", *diff, "--no-index", "--", "/dev/null", name]
        parts.append(run(added, cwd=worktree, check=False).stdout)  # exit code 1: they differ
    return "".join(parts)


def reader(office: Office, maker: str, level: str, named: str | None = None) -> tuple[str, str]:
    """The vendor (the one `named`, else as the accounts say) and the model that read."""
    accounts = limits.accounts(office)
    able = [vendor for vendor, account in accounts.items() if account["state"] != "out" and vendor == (named or vendor)
            and (template := office.config["vendors"].get(vendor, {}).get("read")) and shutil.which(template[0])]
    if not able:
        raise CrewError(f"no model of {named or 'any account'} is free to read it (`crew limits`, `crew doctor`)")
    vendor = min(able, key=lambda name: (models.rank_reader(maker, name, accounts), -accounts[name]["share"]))
    return vendor, models.usable(office, vendor, level, accounts)


def read(office: Office, worktree: Path, text: str, about: str, maker: str, difficulty: str,
         named: str | None = None) -> dict:
    """What the reader says (`tail`), or why it could not (`why`); who it was, and what it took. `about`: what the
    change is for, in its maker's words. `maker`: whose model made it. `named`: whose is to read it."""
    settings = models.settings(office)
    level = settings["grades"][difficulty]
    vendor, model = reader(office, maker, level, named)
    template = office.config["vendors"][vendor]
    log = buildtools.log_path(office, "director", f"read-{os.getpid()}")
    given, last = log.with_suffix(".prompt.txt"), log.with_suffix(".last.txt")
    told = f"What it is for, in its maker's words (what was meant, not what is shown): {about.strip()}\n\n" \
        if about.strip() else ""
    given.write_text(f"{ASKED}\n{told}{text}", encoding="utf-8", newline="\n")
    values = {"worktree": worktree.as_posix(), "last": last.as_posix(), "model": model,
              "effort": settings["effort"][level]}
    command = [part.format(**values) for part in template["read"]]
    command[0] = launch.resolve(command[0])
    env = {**os.environ, **(template.get("judging") or {})}
    code, seconds, output = buildtools.run_logged(command, log, worktree, env, timeout=MINUTES * 60, given=given)
    limits.forget(office, vendor)
    info = launch.summarize({"output": template["output"], "last": str(last)}, output, keep=8000)
    if code == buildtools.TIMED_OUT:
        info["why"] = f"stopped after {MINUTES} minutes"
    elif not info["why"] and (code or not info["tail"].strip()):
        info["why"] = f"exit {code}, and no answer"
    office.event("read", vendor=vendor, model=model, seconds=round(seconds), tokens=info["tokens"],
                 cost=info["costUsd"])
    return {**info, "model": model or vendor, "seconds": seconds, "log": log.as_posix()}
