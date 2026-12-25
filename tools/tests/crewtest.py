"""A crew in temporary repositories, for the tests of tools/crew."""

from __future__ import annotations

import atexit
import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from crew import board, cli, limits, store  # noqa: E402
from crew.office import Office  # noqa: E402

ROLE_CARD = "# {role}\n\nA role card of the test repository.\n"
BINARY = ["*.png", "*.jpg", "*.glb", "*.exe", "*.dll"]

ENGINE_RULES = {
    "name": "engine",
    "shared": [".gitignore", "docs/crew/decisions/**"],
    "domains": {
        "director": ["docs/**", "AGENTS.md", "crew.json"],
        "design": ["docs/design/**"],
        "engine": ["src/**", "tests/**", "docs/**"],
        "tools": ["tools/**", "docs/**", "tests/**", "AGENTS.md", "crew.json"],
    },
    "kit": {"apps": {"aircli": "apps/aircli"}, "required": ["aircli"], "shaders": "shaders",
            "source": ["tools/pipeline.py", "tools/absent.py"]},
    "gates": {
        "static": {"binary": BINARY, "binaryAllowed": ["tests/golden/**"], "clangFormat": ["src/**"],
                   "hlslBraces": ["src/**/*.hlsl"]},
        "affected": [
            {"name": "tools", "paths": ["tools/**"], "python": ["tools/tests"]},
            {"name": "documents", "paths": ["docs/**", "*.md", "crew.json"]},
        ],
    },
}

GAME_RULES = {
    "name": "game",
    "shared": [".gitignore"],
    "uses": [{"repo": "engine", "lock": "engine.lock.json"}],
    "domains": {
        "director": ["docs/**", "AGENTS.md", "crew.json", "engine.lock.json"],
        "design": ["design/**", "docs/design/**"],
        "tools": ["tools/**", "engine.lock.json", "crew.json"],
    },
    "gates": {
        "static": {"binary": BINARY},
        "affected": [{"name": "data and documents", "paths": ["design/**", "docs/**", "*.md", "*.json"]}],
    },
}


def remove_tree(path: Path) -> None:
    def retry(function, target, _):  # git's object files are read-only on Windows
        os.chmod(target, stat.S_IWRITE)
        function(target)

    shutil.rmtree(path, onerror=retry)


def git(*args: str, cwd: Path) -> str:
    process = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if process.returncode != 0:
        raise AssertionError(f"git {' '.join(args)}: {process.stderr}")
    return process.stdout.strip()


def start_repository(path: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
    git("init", "-q", "-b", "main", cwd=path)
    git("config", "user.name", "Test", cwd=path)
    git("config", "user.email", "test@example.invalid", cwd=path)
    git("config", "core.autocrlf", "false", cwd=path)
    git("add", "-A", cwd=path)
    git("commit", "-q", "-m", "start", cwd=path)


class CrewCase(unittest.TestCase):
    """A repository `engine` on `main` with the crew's tools in it, an office beside it, and helpers to act
    as its agents. `add_game()` brings a second repository in."""

    AGENTS = (("des", "design", "mock"), ("des2", "design", "mock"), ("rev", "review", "claude"),
              ("rev2", "review", "mock"), ("eng", "engine", "codex"), ("tool", "tools", "mock"))
    COPIED = ("crew",)  # what of tools/ the test engine starts with
    RULES = None  # the test engine's crew.json as text (the fixture's own where None)
    FILES: dict[str, str] = {}  # more files of the test engine's first commit
    prepared: dict[tuple, Path] = {}  # by its settings: a crew as `prepare` leaves it, for this process's later tests

    def setUp(self) -> None:
        self.base = store.new_folder("crewtest-").resolve()
        self.addCleanup(remove_tree, self.base)
        self.repo = self.base / "engine"
        self.game = self.base / "game"
        self.root = self.base / "team"
        self.previous = Path.cwd()
        self.addCleanup(os.chdir, self.previous)
        environment = {"AIR_CREW_LOCAL": "1", "AIR_CREW_ROOT": None, "AIR_CREW_AGENT": None}
        saved = {key: os.environ.get(key) for key in environment}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                                 for k, v in saved.items()])
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

        # No test asks the vendors' own programs: they take seconds, and what they say changes from day to day.
        silent = mock.patch.dict(limits.ASK, {vendor: lambda office, now: [] for vendor in limits.ASK})
        silent.start()
        self.addCleanup(silent.stop)

        # Preparing a crew starts some twenty programs, on a busy machine for longer than most tests take. So the first
        # test of a process that needs one prepares it and the others get a copy, in the same place: git and the office
        # write down where they are.
        settings = (self.base, self.AGENTS, self.COPIED, self.RULES, tuple(sorted(self.FILES.items())))
        if settings in self.prepared:
            shutil.copytree(self.prepared[settings], self.base, dirs_exist_ok=True)
            os.chdir(self.repo)
        else:
            self.prepare()
            kept = store.new_folder("crewkept-")
            atexit.register(remove_tree, kept)
            shutil.copytree(self.base, kept, dirs_exist_ok=True)
            self.prepared[settings] = kept
        limits.keep(self.office, {})  # nothing is known of the accounts, as of now

    def prepare(self) -> None:
        for name in self.COPIED:
            if (TOOLS / name).is_dir():
                shutil.copytree(TOOLS / name, self.repo / "tools" / name, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                (self.repo / "tools").mkdir(parents=True, exist_ok=True)
                shutil.copy(TOOLS / name, self.repo / "tools" / name)
        files = {"AGENTS.md": "# Rules\n\nThe test repository's rules.\n",
                 "crew.json": self.RULES or json.dumps(ENGINE_RULES, indent=2) + "\n",
                 ".gitignore": "build*/\n__pycache__/\n",
                 "docs/design/overview.md": "# Overview\n\nFirst version.\n",
                 "docs/crew/contracts/units.md": "# Units\n\nMetres.\n",
                 "tools/pipeline.py": "print('pipeline')\n"}
        files.update({f"docs/crew/roles/{role}.md": ROLE_CARD.format(role=role)
                      for role in ("design", "review", "engine", "tools")})
        files.update(self.FILES)
        start_repository(self.repo, files)
        os.chdir(self.repo)
        self.ok("init", "--root", str(self.root), "--director-vendor", "mock")
        for name, role, vendor in self.AGENTS:
            self.ok("agent", "add", name, "--role", role, "--vendor", vendor)

    # ------------------------------------------------------------------ helpers
    def add_game(self) -> None:
        start_repository(self.game, {"AGENTS.md": "# The game's rules\n",
                                     "crew.json": json.dumps(GAME_RULES, indent=2) + "\n",
                                     "design/rules.json": "{}\n",
                                     "docs/crew/roles/design.md": "# design\n\nThe game's card for designers.\n"})
        self.ok("repo", "add", "game", "--path", str(self.game))

    def write(self, name: str, text: str, where: Path | None = None) -> Path:
        path = (where or self.repo) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        return path

    def crew(self, *args: str) -> tuple[int, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main([str(a) for a in args])
            except SystemExit as stop:  # argparse refusing the arguments
                code = int(stop.code or 0)
        return code, out.getvalue() + err.getvalue()

    def ok(self, *args: str) -> str:
        code, text = self.crew(*args)
        self.assertEqual(code, 0, f"crew {' '.join(str(a) for a in args)}\n{text}")
        return text

    def refused(self, *args: str) -> str:
        code, text = self.crew(*args)
        self.assertNotEqual(code, 0, f"crew {' '.join(str(a) for a in args)} should have been refused\n{text}")
        return text

    @property
    def office(self) -> Office:
        return Office.find(self.repo)

    def task(self, task_id: str) -> dict:
        return board.load(self.office, task_id)

    def worktree(self, agent: str, repo: str = "engine") -> Path:
        return self.root / "wt" / agent / repo

    def new_task(self, role: str = "design", title: str = "Write the note", paths=("docs/design/**",),
                 accept=("the note says what it is for",), **options) -> str:
        args = ["task", "new", "--role", role, "--title", title, "--paths", *paths, "--accept", *accept]
        for key, value in options.items():
            flag = "--" + key.replace("_", "-")
            if value is True:
                args.append(flag)
            elif isinstance(value, (list, tuple)):
                args += [flag, *value]
            else:
                args += [flag, str(value)]
        text = self.ok(*args)
        return text.split()[0]

    def report(self, agent: str, task_id: str, lines: dict | None = None, extra: str = "") -> Path:
        task = self.task(task_id)
        answers = lines or {}
        body = [f"# {task_id}", "", "What was built and how it was checked, for the tests.", ""]
        body += [f"{c['id']}: {answers.get(c['id'], 'met')} - evidence" for c in task["accept"]]
        return self.write(f"{task_id}-report.md", "\n".join(body) + "\n" + extra, self.root / "out" / agent)

    def deliver(self, agent: str, task_id: str) -> str:
        return self.ok("deliver", "--agent", agent, "--report", self.report(agent, task_id))

    def dimensions(self, **others: str) -> str:
        """A review's lines for every dimension the crew judges by, `ok` unless given otherwise."""
        return board.dimension_stub(self.office, **others)

    def review_text(self, task_id: str, verdict: str = "approve", notes=(), still=(), **others: str) -> str:
        """A review as the crew asks for it: a finding of its own (`changes`, unless one of an earlier review
        is `still` open), its `notes`, an answer to every finding the delivery answers, every dimension."""
        found = verdict == "changes" and not still
        text = "Checked the diff against the brief and ran what the report names.\n\n"
        text += "F1: docs/design/note.md:1: the first line is wrong; say what the note is for.\n" if found else ""
        text += "".join(f"N{number}: {note}\n" for number, note in enumerate(notes, 1))
        text += "".join(f"{name}: " + ("open - it says what it said before\n" if name in still else
                                       "settled - read the new text\n")
                        for name in board.answers_due(self.office, self.task(task_id)))
        return text + "\n" + self.dimensions(**({"logic": "finding F1"} if found else {}) | others)

    def review_file(self, agent: str, task_id: str, text: str) -> Path:
        return self.write(f"{task_id}-review.md", text, self.root / "out" / agent)

    def review(self, agent: str, task_id: str, verdict: str = "approve", **options) -> str:
        path = self.review_file(agent, task_id, self.review_text(task_id, verdict, **options))
        return self.ok("review", "--agent", agent, task_id, "--verdict", verdict, "--file", path)

    def delivered(self, files: dict[str, str] | None = None, agent: str = "des", **options) -> str:
        """A new task, taken up and delivered."""
        task = self.new_task(**options)
        self.answer(agent, task, files or {"docs/design/note.md": "# Note\n"})
        return task

    def answer(self, agent: str, task_id: str, files: dict[str, str] | None = None) -> None:
        """A task taken up by its author, `files` written, and delivered (again)."""
        self.ok("next", "--agent", agent)
        for name, text in (files or {}).items():
            self.write(name, text, self.worktree(agent))
        self.deliver(agent, task_id)

    def carry(self, agent: str, task_id: str, files: dict[str, str], repo: str = "engine",
              reviewer: str = "rev") -> None:
        """Takes a task from the board into its integration branch: claim, write, deliver, review, merge."""
        self.ok("next", "--agent", agent, "--repo", repo)
        for name, text in files.items():
            self.write(name, text, self.worktree(agent, repo))
        self.deliver(agent, task_id)
        self.ok("next", "--agent", reviewer, "--repo", repo)
        self.review(reviewer, task_id)
        self.ok("merge", task_id)

    def commit_message(self, branch: str) -> str:
        """All of the newest commit's message."""
        return git("log", "-1", "--format=%B", branch, cwd=self.repo).strip()

    def integration_log(self, repo: Path | None = None) -> str:
        return git("log", "--format=%s", "crew/main", cwd=repo or self.repo)
