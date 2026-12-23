"""Git for the crew: a worktree an agent and repository, a branch a task, commits on behalf of agents
whose sandbox keeps `.git` read-only, and the merge into a repository's integration branch.

Nothing here touches a protected branch or pushes. An integration branch only moves by `merge_task`.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .office import INTEGRATOR, Office, Repo, git, git_ok, run
from .store import CrewError, move_folder


# --------------------------------------------------------------------------------------- reading
def status_entries(worktree: Path) -> list[tuple[str, str]]:
    """(XY, path) of everything that differs from HEAD, untracked files one by one. Reads only: it works in a
    sandbox that cannot write the index."""
    out = run(["git", "--no-optional-locks", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
              cwd=worktree).stdout
    fields = out.split("\0")
    entries = []
    index = 0
    while index < len(fields):
        field = fields[index]
        index += 1
        if len(field) < 4:
            continue
        code, path = field[:2], field[3:]
        entries.append((code, path))
        if code[0] in "RC" or code[1] in "RC":  # the path it was renamed or copied from follows
            if index < len(fields):
                entries.append((" D" if code[0] == "R" or code[1] == "R" else "  ", fields[index]))
            index += 1
    return [(code, path) for code, path in entries if code.strip()]


def ignored_entries(worktree: Path) -> list[str]:
    """What git ignores in a worktree: files, and folders as `name/` (git does not look inside those)."""
    out = run(["git", "--no-optional-locks", "status", "--porcelain=v1", "-z", "--ignored=matching",
               "--untracked-files=all"], cwd=worktree).stdout
    return [field[3:] for field in out.split("\0") if field.startswith("!! ")]


def head(worktree: Path) -> str:
    return git("rev-parse", "HEAD", cwd=worktree)


def current_branch(worktree: Path) -> str:
    return git("rev-parse", "--abbrev-ref", "HEAD", cwd=worktree)


def merge_base(worktree: Path, integration: str) -> str:
    return git("merge-base", "HEAD", integration, cwd=worktree)


def changed_files(worktree: Path, integration: str) -> list[str]:
    """What the branch changes against the integration branch: its commits since they parted, and what is
    not committed yet. A file the branch deleted counts: deleting is a change to it."""
    base = merge_base(worktree, integration)
    # Without rename detection: a file that moved is a change at both of its names.
    committed = run(["git", "diff", "--name-only", "--no-renames", "-z", base, "HEAD"],
                    cwd=worktree).stdout.split("\0")
    names = {name for name in committed if name} | {path for _, path in status_entries(worktree)}
    return sorted(names)


def fingerprint(worktree: Path) -> str:
    """The tree a gate ran on: the commit when nothing else is there, else a digest of HEAD and of every
    file that differs from it."""
    entries = status_entries(worktree)
    commit = head(worktree)
    if not entries:
        return commit
    digest = hashlib.sha256(commit.encode())
    for code, path in sorted(entries, key=lambda entry: entry[1]):
        file = worktree / path
        content = hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else "-"
        digest.update(f"\0{code}\0{path}\0{content}".encode())
    return "dirty:" + digest.hexdigest()


def is_dirty(worktree: Path) -> bool:
    return bool(status_entries(worktree))


# --------------------------------------------------------------------------------------- repositories
def register_repo(office: Office, name: str, checkout: Path, integration: str, start: str | None) -> dict:
    """Makes `checkout`'s repository one of the crew's: its integration branch (from `start`, where it does
    not exist) in a worktree of its own, and the two settings by which any of its worktrees finds the office."""
    if not (checkout / ".git").exists():
        raise CrewError(f"{checkout} is not a git checkout")
    if not git_ok("rev-parse", "--verify", "--quiet", "HEAD", cwd=checkout):
        raise CrewError(f"{checkout} has no commit yet: the integration branch starts from one")
    known = git("config", "--get", "crew.repo", cwd=checkout, check=False)
    if known and known != name:
        raise CrewError(f"{checkout} is already registered as '{known}'")
    git("config", "crew.root", office.root.as_posix(), cwd=checkout)
    git("config", "crew.repo", name, cwd=checkout)
    if not branch_exists(checkout, integration):
        git("branch", integration, start or "HEAD", cwd=checkout)
    worktree = office.worktree(INTEGRATOR, name)
    if not (worktree / ".git").exists():
        worktree.parent.mkdir(parents=True, exist_ok=True)
        git("worktree", "add", str(worktree), integration, cwd=checkout)
    return {"integration": integration, "worktree": worktree.as_posix()}


# --------------------------------------------------------------------------------------- worktrees
def ensure_worktree(office: Office, agent: str, repo: Repo) -> Path:
    """The agent's worktree of a repository, made at the integration head (detached: a task gives it a
    branch)."""
    office.agent(agent)
    path = office.worktree(agent, repo.name)
    if not (path / ".git").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        git("worktree", "add", "--detach", str(path), repo.integration, cwd=repo.worktree)
    for folder in (office.out_dir(agent), office.tmp_dir(agent)):
        folder.mkdir(parents=True, exist_ok=True)
    return path


def branch_exists(checkout: Path, branch: str) -> bool:
    return git_ok("rev-parse", "--verify", "--quiet", f"refs/heads/{branch}", cwd=checkout)


def require_clean(worktree: Path, what: str) -> None:
    entries = status_entries(worktree)
    if entries:
        listed = ", ".join(path for _, path in entries[:6]) + (" ..." if len(entries) > 6 else "")
        raise CrewError(f"{worktree} has uncommitted changes ({listed}): {what}")


def start_branch(office: Office, agent: str, task: dict) -> str:
    """Puts the agent's worktree on the task's branch: a new one from the integration head, or the one that
    exists (answering a review, continuing a released task). Returns the commit the branch parts from."""
    repo = office.repo(task["repo"])
    worktree = ensure_worktree(office, agent, repo)
    branch = task["branch"]
    protect(repo, branch)
    if current_branch(worktree) != branch:
        require_clean(worktree, "deliver or commit the task in hand first")
        if branch_exists(worktree, branch):
            git("switch", branch, cwd=worktree)
        else:
            git("switch", "-c", branch, repo.integration, cwd=worktree)
    return merge_base(worktree, repo.integration)


def catch_up(office: Office, agent: str, task: dict) -> dict | None:
    """Brings the task's branch in its agent's worktree up to date with the integration branch, where that
    leaves the agent's own work as it is: a fast-forward or a merge without conflicts, with no file in work
    among those that come in. What merged since the task began (a mended tool, a contract) reaches the next
    session this way; an agent whose sandbox keeps `.git` read-only cannot fetch it by itself. Returns None
    when the branch holds the integration head already, else what happened: `how` is `fast-forward`,
    `merge`, or `behind` with `why` (the branch stays as it was: the merge of its delivery will say so too)."""
    repo = office.repo(task["repo"])
    worktree = office.worktree(agent, repo.name)
    if current_branch(worktree) != task["branch"] or \
            git_ok("merge-base", "--is-ancestor", repo.integration, "HEAD", cwd=worktree):
        return None
    result = {"task": task["id"], "to": git("rev-parse", repo.integration, cwd=worktree), "how": "behind"}
    listed = run(["git", "diff", "--name-only", "-z", f"HEAD...{repo.integration}"], cwd=worktree).stdout
    in_work = sorted(set(filter(None, listed.split("\0"))) & {path for _, path in status_entries(worktree)})
    if in_work:
        more = " ..." if len(in_work) > 6 else ""
        return {**result, "why": f"files in work changed on {repo.integration} too: {', '.join(in_work[:6])}{more}"}
    if git_ok("merge-base", "--is-ancestor", "HEAD", repo.integration, cwd=worktree):
        how, command = "fast-forward", ["git", "merge", "--ff-only", repo.integration]
    elif git_ok("merge-tree", "--write-tree", "HEAD", repo.integration, cwd=worktree):
        how, command = "merge", ["git", "merge", "--no-edit", "-m",
                                 f"Bring {task['branch']} up to date with {repo.integration}", repo.integration]
    else:
        return {**result, "why": f"it conflicts with {repo.integration}"}
    done = run(command, cwd=worktree, check=False)
    if done.returncode != 0:
        if git_ok("rev-parse", "--quiet", "--verify", "MERGE_HEAD", cwd=worktree):
            run(["git", "merge", "--abort"], cwd=worktree, check=False)
        said = (done.stderr or done.stdout).strip().splitlines()
        return {**result, "why": said[-1] if said else f"git merge: exit {done.returncode}"}
    return {**result, "how": how}


def detach_for_review(office: Office, agent: str, task: dict) -> Path:
    """Shows a reviewer the delivered commit, on no branch: a reviewer's worktree is never merged."""
    worktree = ensure_worktree(office, agent, office.repo(task["repo"]))
    require_clean(worktree, "a reviewer's worktree stays clean (`git stash` or `git checkout -- .`)")
    if head(worktree) != task["head"] or current_branch(worktree) != "HEAD":  # there already: nothing to write
        git("switch", "--detach", task["head"], cwd=worktree)
    return worktree


def protect(repo: Repo, branch: str) -> None:
    if branch in repo.config["protected"] or branch == repo.integration:
        raise CrewError(f"'{branch}' is protected in {repo.name}: agents work on task branches")


# --------------------------------------------------------------------------------------- committing
def commit_message(task: dict, what: str = "") -> str:
    """One line, and no trailers: who wrote, reviewed and merged a task is in the office's record of it."""
    return f"{task['id']}: {what or task['title']}\n"


def commit_all(worktree: Path, message: str, paths: list[str] | None = None) -> str | None:
    """Commits what differs from HEAD (only `paths` when given). Returns the new commit, None when a
    sandbox keeps the index read-only: then the delivery waits for `snapshot`."""
    add = ["git", "add", "-A"] + (["--", *paths] if paths else [])
    if run(add, cwd=worktree, check=False).returncode != 0:
        return None
    if git_ok("diff", "--cached", "--quiet", cwd=worktree):
        return head(worktree)  # nothing staged: nothing to commit
    process = run(["git", "commit", "-q", "-F", "-"], cwd=worktree, check=False, stdin=message)
    if process.returncode != 0:
        detail = (process.stderr or process.stdout).strip()
        if "ermission denied" in detail or "index.lock" in detail or "ead-only" in detail:
            return None
        raise CrewError(f"git commit failed in {worktree}:\n{detail[-600:]}")
    return head(worktree)


def snapshot(office: Office, task: dict) -> str:
    """Commits a delivery its agent could not commit, exactly as the gate saw it. Run by a process outside
    the agent's sandbox: the launcher after the agent's run, or the integrator."""
    pending = task.get("snapshot")
    if not pending:
        raise CrewError(f"{task['id']} has nothing waiting for a snapshot")
    worktree = office.worktree(task["assignee"], task["repo"])
    if current_branch(worktree) != task["branch"]:
        raise CrewError(f"{worktree} is on {current_branch(worktree)}, not {task['branch']}")
    if fingerprint(worktree) != pending["fingerprint"]:
        raise CrewError(f"{worktree} changed after {task['id']} passed its gate: its agent delivers again")
    commit = commit_all(worktree, commit_message(task), pending["files"])
    if commit is None:
        raise CrewError(f"cannot commit in {worktree} either: run `crew snapshot` outside any sandbox")
    return commit


# --------------------------------------------------------------------------------------- integration
def integration_worktree(repo: Repo) -> Path:
    if current_branch(repo.worktree) != repo.integration:
        raise CrewError(f"{repo.worktree} must be on {repo.integration}")
    return repo.worktree


def conflicts(worktree: Path) -> list[str]:
    return [name for name in run(["git", "diff", "--name-only", "--diff-filter=U", "-z"],
                                 cwd=worktree).stdout.split("\0") if name]


def incoming_files(worktree: Path, commit: str) -> list[str]:
    """The files a merge of `commit` brings to the branch a worktree is on."""
    listed = run(["git", "diff", "--name-only", "--no-renames", "-z", f"{head(worktree)}...{commit}"],
                 cwd=worktree)
    return [name for name in listed.stdout.split("\0") if name]


def merge_task(office: Office, task: dict, gate) -> tuple[bool, str]:
    """Merges an approved task into its repository's integration branch if the merged tree passes
    `gate(worktree, files)`. Nothing is committed otherwise: the merge is tried without a commit and taken
    back on any failure. Returns (merged, commit or the reason)."""
    repo = office.repo(task["repo"])
    worktree = integration_worktree(repo)
    require_clean(worktree, "the integration worktree holds only merged work")
    before = head(worktree)
    files = incoming_files(worktree, task["head"])
    process = run(["git", "merge", "--no-ff", "--no-commit", task["head"]], cwd=worktree, check=False)
    merging = git_ok("rev-parse", "--verify", "--quiet", "MERGE_HEAD", cwd=worktree)
    if process.returncode != 0:
        clashing = conflicts(worktree)
        if merging:
            git("merge", "--abort", cwd=worktree)
        return False, (f"conflicts with {repo.integration} in {', '.join(clashing) or 'the merge'}: merge "
                       f"{repo.integration} into {task['branch']}, resolve, deliver again")
    if not merging:
        return True, before  # the branch brings nothing new: a task whose result is its report
    try:
        ok, reason = gate(worktree, files)
    except BaseException:
        git("merge", "--abort", cwd=worktree)
        raise
    if not ok:
        git("merge", "--abort", cwd=worktree)
        return False, reason
    run(["git", "commit", "-q", "-F", "-"], cwd=worktree, stdin=f"Merge {commit_message(task)}")
    return True, head(worktree)


def install_tools(office: Office, source: Path | None = None) -> str:
    """Puts the crew's code and configuration into the office (`office/bin`), from the tools repository's
    integration branch (or from a checkout, before the first merge): every agent then runs the same copy."""
    import io
    import shutil
    import tarfile

    target = office.dir / "bin"
    # A plain folder, not one of `tempfile`: those are made for their owner alone, and an agent's sandbox
    # that runs with fewer rights than its user could then not read the tools it is told to run.
    staging = office.dir / f"bin.new.{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        if source is None:
            repo = office.tools_repo()
            commit = repo.head()
            archive = subprocess_bytes(["git", "archive", "--format=tar", commit, "tools/crew"], repo.worktree)
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                for member in tar.getmembers():
                    name = Path(member.name)
                    if member.isfile() and ".." not in name.parts and not name.is_absolute():
                        destination = staging / name.relative_to("tools")
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(tar.extractfile(member).read())
            version = commit
        else:
            shutil.copytree(source / "tools" / "crew", staging / "crew",
                            ignore=shutil.ignore_patterns("__pycache__"))
            version = f"{head(source)}+worktree"
        if not (staging / "crew" / "cli.py").is_file():
            raise CrewError("the tools repository's integration branch has no tools/crew yet: install from a "
                            "checkout that has it (`crew install --from-worktree`)")
        (staging / "crew.py").write_text(
            "import sys\nfrom pathlib import Path\n\nsys.path.insert(0, str(Path(__file__).resolve().parent))\n"
            "from crew.cli import main\n\nsys.exit(main(sys.argv[1:], installed=True))\n", encoding="utf-8")
        (staging / "VERSION").write_text(version + "\n", encoding="utf-8")
        old = office.dir / f"bin.old.{os.getpid()}"
        try:
            if target.exists():
                move_folder(target, old)
            move_folder(staging, target)
        except OSError as error:
            if old.exists():
                move_folder(old, target)
            raise CrewError(f"the new tools could not take their place, the installed ones stay: {error}") from error
        shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return version


def subprocess_bytes(command: list[str], cwd: Path) -> bytes:
    import subprocess

    process = subprocess.run(command, cwd=cwd, capture_output=True)
    if process.returncode != 0:
        raise CrewError(f"{' '.join(command[:3])}: {process.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return process.stdout
