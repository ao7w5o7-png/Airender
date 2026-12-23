"""Kits: a repository's runnable parts, published once and used by everyone who does not build them.

A kit is an immutable copy of what a build of a repository's integration branch can run: executables with
their runtime, compiled shaders, and the tools of the source tree that go with them. The integrator
publishes it. Roles that change no code of that repository work with it (design, art and content agents
render and check with the engine's kit; nothing relinks an executable under them), and a repository built
on another names the kit it uses in a lock file: a game moves to a new engine by a task that changes that
file and passes the game's gate with it.

What a kit holds is the `kit` section of the repository's crew.json.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

from .office import Office, Repo, git, git_ok, run
from .store import CrewError, locked, move_folder, read_json, read_text, stamp, write_json

SKIP_SUFFIXES = {".pdb", ".lib", ".exp", ".ilk", ".exe"}  # executables are copied by name


def exe_name(name: str) -> str:
    return name + ".exe" if os.name == "nt" else name


def find_binary(build: Path, relative: str, name: str, config: str) -> Path | None:
    """A target's executable in a multi-config tree (`<dir>/<Config>/`) or a single-config one."""
    for folder in (build / relative / config, build / relative):
        candidate = folder / exe_name(name)
        if candidate.is_file():
            return candidate
    return None


def kits_dir(office: Office, repo: str) -> Path:
    return office.root / "kits" / repo


def list_kits(office: Office, repo: str) -> list[dict]:
    folder = kits_dir(office, repo)
    if not folder.is_dir():
        return []
    kits = [read_json(path / "kit.json") for path in folder.iterdir() if (path / "kit.json").exists()]
    return sorted((k for k in kits if k), key=lambda k: k["created"])


def latest(office: Office, repo: str) -> dict | None:
    kits = list_kits(office, repo)
    return kits[-1] if kits else None


def kit_path(office: Office, repo: str, name: str) -> Path:
    return kits_dir(office, repo) / name


def copy_runnable(rules: dict, build: Path, found: dict[str, Path | None], target: Path) -> None:
    """The applications of a build tree with their runtime (`bin/<app>/`), and its compiled shaders."""
    for app, binary in found.items():
        if not binary:
            continue
        destination = target / "bin" / app
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(binary, destination / binary.name)
        for item in binary.parent.iterdir():  # the runtime beside it: DLLs and their folders
            if item.is_dir():
                shutil.copytree(item, destination / item.name, dirs_exist_ok=True)
            elif item.suffix.lower() not in SKIP_SUFFIXES:
                shutil.copy2(item, destination / item.name)
    if rules["shaders"] and (build / rules["shaders"]).is_dir():
        shutil.copytree(build / rules["shaders"], target / "shaders", ignore=shutil.ignore_patterns("pdb", "*.in"))


def delivery_path(office: Office, task_id: str) -> Path:
    return office.root / "deliveries" / task_id


def keep_delivery(office: Office, repo: Repo, task_id: str, worktree: Path, built: list[str]) -> Path | None:
    """The program a delivery's gate has just built, kept for its reviewers in place of the one of the delivery
    before: they run what would be merged, and no review waits for a build of its own. (Its tests are not
    kept: they read the tree they were built in, which its author leaves for other work.) None: the gate
    built nothing that runs."""
    rules = repo.config["kit"]
    build = worktree / "build"
    target = delivery_path(office, task_id)
    shutil.rmtree(target, ignore_errors=True)  # an older delivery's is worse than none
    found = {app: find_binary(build, relative, app, repo.config["gates"]["integration"]["config"])
             for app, relative in rules["apps"].items() if app in built}
    if not any(found.values()):
        return None
    staging = target.with_name(f".{task_id}.tmp")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        copy_runnable(rules, build, found, staging)
        write_json(staging / "delivery.json", {"task": task_id, "commit": git("rev-parse", "HEAD", cwd=worktree),
                                               "at": stamp(), "apps": [app for app, binary in found.items() if binary]})
        move_folder(staging, target)
    except OSError as error:  # a convenience: a full disk returns no delivery
        shutil.rmtree(staging, ignore_errors=True)
        office.event("delivery.unkept", task=task_id, why=str(error))
        return None
    return target


def publish(office: Office, repo: Repo, build: Path, config: str = "Release", note: str = "") -> dict:
    """Copies the runnable parts of `build` (a build tree of a checkout of `repo`) into a new kit."""
    rules = repo.config["kit"]
    if not rules["apps"]:
        raise CrewError(f"{repo.name}: crew.json names no `kit.apps` to publish")
    build = build.resolve()
    source = build.parent
    found = {app: find_binary(build, relative, app, config) for app, relative in rules["apps"].items()}
    missing = [app for app in rules["required"] if not found.get(app)]
    if missing:
        raise CrewError(f"{build}: {', '.join(missing)} not built for {config}")
    commit = git("rev-parse", "HEAD", cwd=source)
    dirty = bool(run(["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"],
                     cwd=source).stdout.strip())
    moment = stamp()[:19].replace(":", "").replace("-", "").replace("T", "-")
    name = base = f"{moment}-{commit[:8]}" + ("-dirty" if dirty else "")
    number = 1
    while kit_path(office, repo.name, name).exists():  # two in the same second
        number += 1
        name = f"{base}-{number}"
    target = kit_path(office, repo.name, name)
    staging = kits_dir(office, repo.name) / f".{name}.tmp"
    shutil.rmtree(staging, ignore_errors=True)
    copy_runnable(rules, build, found, staging)
    # Tools of the source tree, as committed: a kit never carries a file nobody can find in history.
    paths = [path for path in rules["source"] if git_ok("cat-file", "-e", f"{commit}:{path}", cwd=source)]
    if paths:
        archive = subprocess.run(["git", "archive", "--format=tar", commit, *paths], cwd=source, capture_output=True)
        if archive.returncode != 0:
            raise CrewError(f"git archive: {archive.stderr.decode('utf-8', 'replace')[-300:]}")
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            for member in tar.getmembers():
                inside = Path(member.name)
                if member.isfile() and ".." not in inside.parts and not inside.is_absolute():
                    destination = staging / inside
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(tar.extractfile(member).read())
    files = size = 0
    for path in staging.rglob("*"):
        if path.is_file():
            files += 1
            size += path.stat().st_size
    kit = {"name": name, "repo": repo.name, "commit": commit, "dirty": dirty, "config": config, "created": stamp(),
           "from": str(build), "files": files, "bytes": size, "note": note,
           "apps": [app for app, binary in found.items() if binary]}
    write_json(staging / "kit.json", kit)
    move_folder(staging, target)
    office.event("kit.publish", repo=repo.name, name=name, commit=commit, dirty=dirty)
    # A repository built on this one checks it out at the kit's commit (`{source:NAME}`): prepared here, outside
    # any sandbox, since a session that pins the kit cannot add a worktree to this repository.
    source_tree(office, repo, commit)
    return kit


def read_lock(worktree: Path | None, used: dict) -> dict | None:
    if not worktree or not used.get("lock"):
        return None
    return read_json(worktree / used["lock"])


def pin(office: Office, repo: Repo, worktree: Path, used_name: str, kit_name: str | None = None) -> dict:
    """Writes the lock by which `repo` (in `worktree`) uses a kit of the repository it is built on."""
    used = next((u for u in repo.uses() if u["repo"] == used_name), None)
    if used is None or not used.get("lock"):
        raise CrewError(f"{repo.name}: crew.json names no lock file for '{used_name}' "
                        f"(`\"uses\": [{{\"repo\": \"{used_name}\", \"lock\": \"{used_name}.lock.json\"}}]`)")
    chosen = next((k for k in list_kits(office, used_name) if k["name"] == kit_name), None) if kit_name \
        else latest(office, used_name)
    if chosen is None:
        raise CrewError(f"no kit {kit_name or ''} of {used_name} (`crew kit list --repo {used_name}`)")
    lock = {"repo": used_name, "kit": chosen["name"], "commit": chosen["commit"]}
    write_json(worktree / used["lock"], lock)
    return lock


def pinned_names(office: Office) -> dict[str, set[str]]:
    """The kits lock files name, on the integration branches and in every worktree (a task that moves a
    lock has not merged yet; a person's checkout may be behind): what must not be pruned."""
    names: dict[str, set[str]] = {}
    for repo in office.repos():
        for used in repo.uses():
            if not used.get("lock"):
                continue
            texts = [repo.show(used["lock"])]
            texts += [read_text(path / used["lock"], "") for path in repo.checkouts()]
            for text in texts:
                try:
                    lock = json.loads(text) if text else None
                except ValueError:
                    lock = None
                if lock and lock.get("kit"):
                    names.setdefault(used["repo"], set()).add(lock["kit"])
    return names


def prunable(office: Office, repo: str, keep: int) -> list[dict]:
    """All but the newest `keep` kits of a repository, and never one a lock file names."""
    kits = list_kits(office, repo)
    pinned = pinned_names(office).get(repo, set())
    return [kit for kit in kits[:max(0, len(kits) - max(1, keep))] if kit["name"] not in pinned]


def prune(office: Office, repo: str, keep: int) -> list[str]:
    """Removes the kits of a repository that `prunable` names."""
    removed = []
    for kit in prunable(office, repo, keep):
        shutil.rmtree(kit_path(office, repo, kit["name"]), ignore_errors=True)
        removed.append(kit["name"])
    if removed:
        office.event("kit.prune", repo=repo, removed=removed)
    return removed


def source_tree(office: Office, repo: Repo, commit: str) -> Path:
    """A checkout of a repository at one commit, shared by everything built on that commit and changed by
    nobody: `<root>/src/<repository>/<commit>`. Made on first use."""
    path = office.root / "src" / repo.name / commit[:12]
    if (path / ".git").exists():
        return path
    with locked(office.dir / "locks" / f"source-{repo.name}.lock", wait=600.0):
        if not (path / ".git").exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            git("worktree", "prune", cwd=repo.worktree)
            git("worktree", "add", "--detach", str(path), commit, cwd=repo.worktree)
    return path


class Tools:
    """Where the runnable tools of a worktree are: its own build first, then its repository's newest kit,
    then the kits of the repositories it is built on (the one its lock file names, else the newest)."""

    def __init__(self, office: Office, repo: Repo, worktree: Path | None, config: str = "Release"):
        self.office = office
        self.repo = repo
        self.worktree = worktree
        self.config = config
        self.build = worktree / "build" if worktree and (worktree / "build").is_dir() else None
        self.kits: list[tuple[str, dict]] = []  # (repository, kit), in the order they are searched
        own = latest(office, repo.name)
        if own:
            self.kits.append((repo.name, own))
        for used in repo.uses():
            lock = read_lock(worktree, used)
            if lock and lock.get("kit"):
                kit = next((k for k in list_kits(office, used["repo"]) if k["name"] == lock["kit"]), None)
                if kit is None:
                    raise CrewError(f"{used['lock']} names kit {lock['kit']} of {used['repo']}, which is not on "
                                    f"this machine (`crew kit list --repo {used['repo']}`)")
            else:
                kit = latest(office, used["repo"])
            if kit:
                self.kits.append((used["repo"], kit))

    def own_binary(self, name: str) -> Path | None:
        if not self.build:
            return None
        relative = self.repo.config["kit"]["apps"].get(name)
        return find_binary(self.build, relative, name, self.config) if relative else None

    @property
    def source(self) -> str:
        parts = []
        if self.build and any(self.own_binary(app) for app in self.repo.config["kit"]["apps"]):
            parts.append("own build")
        parts += [f"kit {repo}/{kit['name']}" for repo, kit in self.kits]
        return ", ".join(parts) or "none"

    def app(self, name: str) -> Path:
        binary = self.own_binary(name)
        if binary:
            return binary
        for repo, kit in self.kits:
            binary = kit_path(self.office, repo, kit["name"]) / "bin" / name / exe_name(name)
            if binary.is_file():
                return binary
        raise CrewError(f"no {name}: build it (`crew build --target {name}`) or ask the integrator for a kit "
                        f"(`crew kit publish`)")

    def shaders(self) -> Path:
        relative = self.repo.config["kit"]["shaders"]
        if self.build and relative and (self.build / relative).is_dir():
            return self.build / relative
        for repo, kit in self.kits:
            folder = kit_path(self.office, repo, kit["name"]) / "shaders"
            if folder.is_dir():
                return folder
        raise CrewError("no compiled shaders: build, or ask the integrator for a kit")

    def kit_root(self, repo: str | None = None) -> Path:
        """The folder of the kit in use (of `repo`, else the first): its `tools/` are the pipeline's."""
        for name, kit in self.kits:
            if repo in (None, name):
                return kit_path(self.office, name, kit["name"])
        raise CrewError(f"no kit{' of ' + repo if repo else ''} (`crew kit publish`)")

    def used(self, name: str) -> Repo:
        if name not in [used["repo"] for used in self.repo.uses()]:
            raise CrewError(f"{self.repo.name} is not built on '{name}' (crew.json `uses`)")
        return self.office.repo(name)

    def sdk(self, name: str) -> Path | None:
        """The headers and libraries of a repository this one is built on, where its kit carries them."""
        self.used(name)
        for repo, kit in self.kits:
            if repo == name:
                folder = kit_path(self.office, repo, kit["name"]) / "sdk"
                return folder if folder.is_dir() else None
        return None

    def source_root(self, name: str) -> Path:
        """The source of a repository this one is built on, at the commit of the kit in use (without a kit:
        at its integration branch's head)."""
        used = self.used(name)
        commit = next((kit["commit"] for repo, kit in self.kits if repo == name), None) or used.head()
        return source_tree(self.office, used, commit)

    def tools_root(self, name: str) -> Path:
        """The `tools` folder of a repository this one is built on: the kit's, else its source's (scripts
        run from either; only binaries need a kit)."""
        self.used(name)
        for repo, kit in self.kits:
            if repo == name and (kit_path(self.office, repo, kit["name"]) / "tools").is_dir():
                return kit_path(self.office, repo, kit["name"]) / "tools"
        return self.source_root(name) / "tools"

    def test(self, name: str) -> Path:
        if not self.worktree:
            raise CrewError(f"{name}: tests run from a worktree's build")
        binary = self.own_binary(name) or find_binary(self.worktree / "build", "tests", name, self.config)
        if not binary:
            raise CrewError(f"{name} is not built (`crew build --target {name}`)")
        return binary
