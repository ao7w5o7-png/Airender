"""The office: the one place the crew's live state is kept, shared by every repository, worktree and vendor.

    <team root>/                   `git config crew.root` of each repository (worktrees share it), or AIR_CREW_ROOT
      office/                      the board, the roster, mail, locks, the event log, the installed tools
      wt/<agent>/<repository>/     one worktree an agent and repository
      wt/integrator/<repository>/  the integration worktree: the only place a repository's integration branch moves
      kits/<repository>/<name>/    prebuilt binaries for the roles and repositories that never compile them
      out/<agent>/, tmp/<agent>/   what agents produce outside the repositories

One crew works on several repositories (an engine, the game built on it): one board, one roster, a task
in exactly one repository. What is versioned (rules, role cards, contracts, decisions, a repository's
`crew.json`) is read at that repository's integration head, so every agent sees the same text whatever it
has checked out. The team's own configuration (`team.json`: roles, vendors, review policy) travels with
this code, which every agent runs from the office's installed copy.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import PROTOCOL
from .store import CrewError, append_line, holding, locked, read_json, read_lines, read_text, stamp, write_json

HERE = Path(__file__).resolve().parent
INTEGRATOR = "integrator"

# What a repository's `crew.json` may leave out.
REPO_DEFAULTS = {
    "integration": "crew/main",
    "protected": ["main", "master"],
    "shared": [],
    "domains": {},
    "uses": [],
    "kit": {"apps": {}, "required": [], "shaders": "", "source": []},
    "gates": {
        "static": {
            "maxFileBytes": 1048576,
            "binary": [],
            "binaryAllowed": [],
            # What git ignores and nobody misses. Anything else that is ignored inside a task's paths is
            # refused: it would be left behind by the delivery.
            "ignored": ["build*/**", "out/**", ".deps/**", ".vs/**", ".vscode/**", ".idea/**", "**/__pycache__/**",
                        "**/*.pyc", "content/.cache/**", "compile_commands.json"],
            "text": ["*.cpp", "*.h", "*.hpp", "*.hlsl", "*.hlsli", "*.py", "*.md", "*.json", "*.cmake", "*.txt",
                     "*.yml", "*.yaml", "*.toml", "*.svg", "*.html", "*.css", "*.ps1", "*.sh", "*.in"],
            "forbiddenWordHashes": [],
            "forbiddenWhy": "",
            "clangFormat": [],
            "hlslBraces": [],
            "checks": [],
        },
        "affected": [],
        # Tests that failed when the crew took the repository over, by name: a run that fails only these passes
        # its gate, so that work can go on while tasks mend them. A mended test is taken off the list.
        "knownFailures": [],
        # A test program that writes nothing for this long is stopped and its last test named (0: never).
        "testQuietMinutes": 15,
        # What a change is measured by after its tests: frame times, memory, clean runs, pictures (probes.py).
        "probes": [],
        "integration": {"config": "Release", "targets": [], "optionalTargets": [], "tests": [], "optionalTests": [],
                        "smoke": []},
    },
}


def run(command: list[str], cwd: Path | None = None, env: dict | None = None, check: bool = True,
        stdin: str | None = None) -> subprocess.CompletedProcess:
    if cwd is not None and not os.path.isdir(cwd):  # a person may have moved or deleted it
        if check:
            raise CrewError(f"{Path(cwd).as_posix()} is not there")
        return subprocess.CompletedProcess(command, 128, "", f"{cwd} is not there")
    try:
        process = subprocess.run(command, cwd=cwd, env=env, input=stdin, capture_output=True, text=True,
                                 encoding="utf-8", errors="replace")
    except FileNotFoundError as error:
        raise CrewError(f"{command[0]}: not found") from error
    if check and process.returncode != 0:
        detail = (process.stderr or process.stdout).strip().splitlines()[-6:]
        raise CrewError(f"{' '.join(command[:4])} ...: exit {process.returncode}\n" + "\n".join(detail))
    return process


def git(*args: str, cwd: Path, check: bool = True) -> str:
    return run(["git", *args], cwd=cwd, check=check).stdout.strip()


def git_ok(*args: str, cwd: Path) -> bool:
    return run(["git", *args], cwd=cwd, check=False).returncode == 0


def repo_root(start: Path | None = None) -> Path | None:
    """The checkout `start` is in (what `git rev-parse --show-toplevel` prints), found without a process:
    every crew command asks, and a process costs tens of milliseconds on Windows."""
    here = Path(start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / ".git").exists():
            return folder
    return None


@functools.lru_cache(maxsize=None)
def python_command() -> tuple[str, ...]:
    """How this machine starts Python 3 from a shell: what briefs and prompts print."""
    if os.name == "nt" and shutil.which("py"):
        return ("py", "-3")
    return ("python3",) if shutil.which("python3") else (sys.executable,)


def merged(defaults: dict, given: dict) -> dict:
    """`given` over `defaults`, dictionaries key by key."""
    out = copy.deepcopy(defaults)
    for key, value in given.items():
        out[key] = merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


class Repo:
    """One of the crew's repositories: its integration branch, the worktree that branch lives in, and its
    own rules (`crew.json` at the integration head)."""

    def __init__(self, office: "Office", name: str, record: dict):
        self.office = office
        self.name = name
        self.integration: str = record["integration"]
        self.worktree = Path(record["worktree"])
        self._config: dict | None = None

    def show(self, path: str, ref: str | None = None) -> str | None:
        """A versioned file as the integration branch has it (None: not there)."""
        process = run(["git", "show", f"{ref or self.integration}:{path}"], cwd=self.worktree, check=False)
        return process.stdout if process.returncode == 0 else None

    def blob(self, path: str, ref: str | None = None) -> str | None:
        process = run(["git", "rev-parse", "--verify", "--quiet", f"{ref or self.integration}:{path}"],
                      cwd=self.worktree, check=False)
        return process.stdout.strip() or None

    def head(self) -> str:
        return git("rev-parse", self.integration, cwd=self.worktree)

    @property
    def there(self) -> bool:
        """Whether git still finds it: a person may have moved or deleted the repository its worktrees name."""
        entry = self.worktree / ".git"
        if entry.is_dir():
            return True
        text = read_text(entry, "")
        return text.startswith("gitdir:") and (self.worktree / text.partition(":")[2].strip()).is_dir()

    def checkouts(self) -> list[Path]:
        """Every worktree git knows of this repository: the crew's, the checkout it was registered from,
        a person's own."""
        listed = run(["git", "worktree", "list", "--porcelain"], cwd=self.worktree, check=False).stdout
        return [Path(line[len("worktree "):]) for line in listed.splitlines() if line.startswith("worktree ")]

    @property
    def config(self) -> dict:
        if self._config is None:
            text = self.show("crew.json")
            try:
                given = json.loads(text) if text else {}
            except ValueError as error:
                raise CrewError(f"{self.name}: crew.json on {self.integration} is not JSON ({error})") from error
            self._config = merged(REPO_DEFAULTS, given)
            self._config["described"] = bool(text)
        return self._config

    @property
    def shared(self) -> list[str]:
        return self.config["shared"]

    def domain(self, role: str) -> list[str] | None:
        """The paths a role may be given here. None: the role has no work in this repository."""
        if not self.config["described"] or role == INTEGRATOR:
            return ["**"]  # a repository without rules yet restricts nobody; the integrator mends anything
        return self.config["domains"].get(role)

    def uses(self) -> list[dict]:
        """The repositories this one is built on: `{"repo": NAME, "lock": FILE}`."""
        return [{"repo": entry} if isinstance(entry, str) else entry for entry in self.config["uses"]]


class Office:
    _found: dict = {}

    def __init__(self, root: Path, checkout: Path | None = None, here: str | None = None):
        self.root = Path(root)
        self.dir = self.root / "office"
        self.checkout = checkout  # the checkout the caller stands in
        self.here = here          # the name of the repository that checkout belongs to
        self._config = None
        self._repos: dict[str, Repo] = {}

    # ------------------------------------------------------------------ where things are
    @classmethod
    def find(cls, start: Path | None = None, must_exist: bool = True) -> "Office":
        checkout = repo_root(start)
        root = os.environ.get("AIR_CREW_ROOT")
        key = (str(checkout), root)
        if key not in cls._found:
            here = None
            if checkout:
                listed = git("config", "--get-regexp", r"^crew\.", cwd=checkout, check=False)
                values = dict(line.split(" ", 1) for line in listed.splitlines() if " " in line)
                root = root or values.get("crew.root")
                here = values.get("crew.repo")
            if not root and (HERE.parent.parent / "office.json").is_file():
                root = str(HERE.parents[2])  # the office's installed copy knows where it is
            if not root:
                raise CrewError("no crew here: run `crew init --root DIR` in the repository (or set AIR_CREW_ROOT)")
            cls._found[key] = (str(root), here)
        root, here = cls._found[key]
        office = cls(Path(root), checkout, here)
        if must_exist and not (office.dir / "office.json").exists():
            raise CrewError(f"{office.dir}: no office (run `crew init --root {office.root}`)")
        return office

    @property
    def tasks_dir(self) -> Path:
        return self.dir / "tasks"

    def task_dir(self, task_id: str) -> Path:
        return self.tasks_dir / task_id

    def worktree(self, agent: str, repo: str) -> Path:
        return self.root / "wt" / agent / repo

    def out_dir(self, agent: str) -> Path:
        return self.root / "out" / agent

    def tmp_dir(self, agent: str) -> Path:
        return self.root / "tmp" / agent

    # ------------------------------------------------------------------ configuration
    @property
    def config(self) -> dict:
        """team.json beside this code: the installed copy for everyone, the local one in tests and before
        the first installation."""
        if self._config is None:
            self._config = read_json(HERE / "team.json")
            if self._config is None:
                raise CrewError(f"{HERE / 'team.json'}: missing")
        return self._config

    def state(self) -> dict:
        return read_json(self.dir / "office.json", {})

    def machine(self) -> dict:
        return read_json(self.dir / "machine.json", {})

    def role(self, name: str) -> dict:
        roles = self.config["roles"]
        if name not in roles:
            raise CrewError(f"unknown role '{name}' (roles: {', '.join(roles)})")
        return roles[name]

    # ------------------------------------------------------------------ repositories
    def repo_names(self) -> list[str]:
        """The repositories the crew works in. A retired one keeps its record, which its tasks' history names."""
        return [name for name, record in self.state().get("repositories", {}).items() if not record.get("retired")]

    def repo(self, name: str) -> Repo:
        if name not in self._repos:
            records = self.state().get("repositories", {})
            if name not in records:
                raise CrewError(f"unknown repository '{name}' (known: {', '.join(records) or 'none'}; "
                                f"`crew repo add` registers one)")
            self._repos[name] = Repo(self, name, records[name])
        return self._repos[name]

    def repos(self) -> list[Repo]:
        return [self.repo(name) for name in self.repo_names()]

    def pick_repo(self, given: str | None = None) -> Repo:
        """The repository a command means: named, else the one the caller stands in, else the only one."""
        names = self.repo_names()
        name = given or (self.here if self.here in names else None) or (names[0] if len(names) == 1 else None)
        if not name:
            raise CrewError(f"which repository? pass --repo ({', '.join(names)})")
        if name not in names:
            raise CrewError(f"unknown repository '{name}' (known: {', '.join(names) or 'none'}; `crew repo add` "
                            f"registers one)")
        return self.repo(name)

    def tools_repo(self) -> Repo:
        """The repository this code is versioned in."""
        return self.repo(self.state().get("tools") or self.repo_names()[0])

    # ------------------------------------------------------------------ changes
    def change(self, wait: float = 120.0):
        """Hold this around every read-modify-write of office files."""
        return locked(self.dir / "crew.lock", wait)

    def require_protocol(self) -> None:
        protocol = self.state().get("protocol", PROTOCOL)
        if protocol > PROTOCOL:
            raise CrewError(f"the office speaks protocol {protocol}, this tool {PROTOCOL}: use the office's own "
                            f"copy ({self.dir / 'bin'}) or merge the tools repository's integration branch")

    @contextlib.contextmanager
    def held(self):
        """The office lock, taken unless this thread holds it already: around a line appended to a file
        by code that may or may not stand inside `change`."""
        if holding(self.dir / "crew.lock"):
            yield
        else:
            with self.change():
                yield

    def event(self, kind: str, **fields) -> None:
        with self.held():
            append_line(self.dir / "events.jsonl", {"at": stamp(), "kind": kind, **fields})

    def events(self) -> list[dict]:
        return read_lines(self.dir / "events.jsonl")

    def next_id(self, prefix: str) -> str:
        """Call with the office lock held."""
        counters = read_json(self.dir / "seq.json", {})
        counters[prefix] = counters.get(prefix, 0) + 1
        write_json(self.dir / "seq.json", counters)
        return f"{prefix}-{counters[prefix]}"

    # ------------------------------------------------------------------ roster
    def agents(self) -> dict:
        return read_json(self.dir / "roster.json", {})

    def save_agents(self, agents: dict) -> None:
        write_json(self.dir / "roster.json", agents)

    def agent(self, name: str) -> dict:
        agents = self.agents()
        if name not in agents:
            raise CrewError(f"unknown agent '{name}' (see `crew agents`; add one with `crew agent add`)")
        return agents[name]

    def standing_in(self) -> tuple[str, str] | None:
        """(agent, repository) when the caller stands in an agent's worktree."""
        if not self.checkout:
            return None
        try:
            parts = self.checkout.resolve().relative_to((self.root / "wt").resolve()).parts
        except ValueError:
            return None
        return (parts[0], parts[1]) if len(parts) == 2 else None

    def in_own_worktree(self) -> bool:
        """Whether the caller stands in a worktree a person's session made for its work: no agent's, and not the
        repository's own checkout, whose build tree is set up as the person wants it."""
        return bool(self.checkout) and self.here in self.repo_names() and not self.standing_in() \
            and (self.checkout / ".git").is_file()  # a folder in the checkout, a pointer in its worktrees

    def whoami(self, given: str | None) -> str:
        """The calling agent: --agent, AIR_CREW_AGENT, or the agent whose worktree the caller stands in."""
        name = given or os.environ.get("AIR_CREW_AGENT")
        if not name:
            standing = self.standing_in()
            name = standing[0] if standing else None
        if not name:
            raise CrewError("who is asking? pass --agent NAME (or set AIR_CREW_AGENT)")
        self.agent(name)
        return name

    def require_role(self, agent: str, *roles: str) -> None:
        role = self.agent(agent)["role"]
        if role not in roles:
            raise CrewError(f"{agent} is '{role}': this needs {' or '.join(roles)}")


def describe(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
