"""One crew, several repositories: an engine and a game built on it share a board, a roster and a
machine; each has its own integration branch, rules and kits."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from crewtest import TOOLS, CrewCase, git

from crew import board, kit, launch  # noqa: E402
from crew.store import CrewError  # noqa: E402

SCRIPT = "Write the rules.\n\n```mock\n{script}\n```\n"


class TwoRepositories(CrewCase):
    def setUp(self) -> None:
        super().setUp()
        self.add_game()

    def test_a_task_lives_in_one_repository_and_merges_there(self) -> None:
        heads = {name: git("rev-parse", "main", "crew/main", cwd=path)
                 for name, path in (("engine", self.repo), ("game", self.game))}
        task = self.new_task(repo="game", paths=("design/**",), title="Rules of the sea")
        self.assertEqual(self.task(task)["repo"], "game")

        packet = self.ok("next", "--agent", "des")  # standing in the engine's checkout
        self.assertIn("DES-1 waits in repository 'game'", packet)
        self.assertEqual(self.task(task)["status"], "ready", "a session takes new work where it stands")

        packet = self.ok("next", "--agent", "des", "--repo", "game")
        self.assertIn("repository game | worktree", packet)
        self.assertIn("The game's card for designers", packet)
        tree = self.worktree("des", "game")
        self.assertEqual(git("rev-parse", "--abbrev-ref", "HEAD", cwd=tree), "task/DES-1")
        self.assertFalse(self.worktree("des", "engine").exists())
        self.write("design/sea.json", '{"tide": 2}\n', tree)
        self.assertIn("1 changed file(s) of game", self.ok("gate", "--agent", "des"))
        self.deliver("des", task)
        self.assertIn("review DES-1", self.ok("next", "--agent", "rev", "--repo", "game"))
        self.review("rev", task)
        self.assertIn("DES-1: merged", self.ok("merge"))

        self.assertIn("Merge DES-1: Rules of the sea", self.integration_log(self.game))
        self.assertEqual(git("show", "crew/main:design/sea.json", cwd=self.game), '{"tide": 2}')
        self.assertEqual(git("rev-parse", "main", "crew/main", cwd=self.repo), heads["engine"],
                         "the engine did not move")
        self.assertEqual(git("rev-parse", "main", cwd=self.game), heads["game"].splitlines()[0],
                         "a protected branch moved")

    def test_the_same_paths_in_two_repositories_do_not_collide(self) -> None:
        first = self.new_task(paths=("docs/design/**",))
        second = self.new_task(repo="game", paths=("docs/design/**",), title="The game's notes")
        self.assertIn(first, self.ok("next", "--agent", "des"))
        self.assertIn(second, self.ok("next", "--agent", "des2", "--repo", "game"))
        third = self.new_task(repo="game", paths=("docs/design/sea/**",), title="More of the game's notes")
        self.assertIsNotNone(board.why_not(self.office, self.task(third), board.all_tasks(self.office), "des"))

    def test_a_role_works_only_where_a_repository_gives_it_a_domain(self) -> None:
        text = self.refused("task", "new", "--repo", "game", "--role", "engine", "--title", "A renderer in the game",
                            "--paths", "src/**", "--accept", "it renders")
        self.assertIn("role 'engine' has no work in repository 'game'", text)
        text = self.refused("task", "new", "--repo", "engine", "--role", "gameplay", "--title", "A game in the engine",
                            "--paths", "apps/game/**", "--accept", "it plays")
        self.assertIn("role 'gameplay' has no work in repository 'engine'", text)
        self.assertIn("unknown repository 'nowhere'", self.refused(
            "task", "new", "--repo", "nowhere", "--role", "design", "--title", "x", "--paths", "a/**", "--accept", "y"))

    def test_an_agent_can_be_kept_to_some_repositories(self) -> None:
        self.ok("agent", "add", "des9", "--role", "design", "--vendor", "mock", "--repos", "game")
        self.new_task()
        self.assertEqual(board.next_for(self.office, "des9"), (None, "idle"))
        task = self.new_task(repo="game", paths=("design/**",), title="Rules of the sea")
        self.assertEqual(board.next_for(self.office, "des9")[0]["id"], task)
        self.refused("agent", "add", "des10", "--role", "design", "--vendor", "mock", "--repos", "nowhere")

    def test_what_a_task_reads_may_be_in_the_repository_it_is_built_on(self) -> None:
        task = self.new_task(repo="game", paths=("design/**",), title="Rules of the sea",
                             reads=("engine:docs/crew/contracts/units.md", "design/rules.json"))
        self.ok("next", "--agent", "des", "--repo", "game")
        self.assertNotIn("CHANGED", self.ok("brief", "--agent", "des"))

        other = self.new_task(role="tools", title="Units in seconds", paths=("docs/crew/contracts/**",))
        self.carry("tool", other, {"docs/crew/contracts/units.md": "# Units\n\nMetres, seconds.\n",
                                   "docs/crew/decisions/0001-seconds.md": "# Time is in seconds\n"})
        packet = self.ok("brief", "--agent", "des")
        engine = self.worktree("integrator", "engine").as_posix()
        self.assertIn(f"CHANGED since you read it: engine:docs/crew/contracts/units.md (`git -C {engine} show "
                      f"crew/main:docs/crew/contracts/units.md`)", packet)
        self.assertIn("NEW decision: engine:0001-seconds.md", packet, "the engine's decisions bind the game")
        self.assertNotIn("design/rules.json (", packet)
        self.ok("ack", "--agent", "des")
        self.assertNotIn("CHANGED", self.ok("brief", "--agent", "des"))
        self.assertEqual(self.task(task)["status"], "doing")

    def test_the_launcher_starts_a_session_where_the_work_is(self) -> None:
        script = json.dumps({"write": {"design/sea.json": "{\"tide\": 2}\n"}})
        task = self.new_task(repo="game", paths=("design/**",), title="Rules of the sea",
                             brief=SCRIPT.format(script=script))
        plan = launch.launch(self.office, "des", dry_run=True)
        self.assertEqual((plan["repo"], plan["cwd"]), ("game", str(self.worktree("des", "game"))))
        result = launch.launch(self.office, "des")
        self.assertEqual(self.task(task)["status"], "delivered", result["tail"])
        result = launch.launch(self.office, "rev2")
        self.assertEqual(self.task(task)["status"], "approved", result["tail"])
        self.assertIn("merged", self.ok("merge", "--repo", "game"))
        self.assertEqual(git("show", "crew/main:design/sea.json", cwd=self.game), '{"tide": 2}')

    def test_the_guard_knows_the_repository_of_the_task(self) -> None:
        self.new_task(repo="game", paths=("design/**",), title="Rules of the sea")
        self.ok("next", "--agent", "des", "--repo", "game")
        office = self.office
        self.assertEqual(launch.guard(office, "des", str(self.worktree("des", "game") / "design/sea.json")), (True, ""))
        ok, why = launch.guard(office, "des", str(self.worktree("des", "engine") / "docs/design/note.md"))
        self.assertFalse(ok)
        self.assertIn("DES-1 is in repository 'game'", why)

    def test_the_board_names_the_repositories(self) -> None:
        self.new_task(repo="game", paths=("design/**",), title="Rules of the sea")
        status = self.ok("status")
        self.assertRegex(status, r"repositories: engine crew/main@[0-9a-f]{10}; game crew/main@[0-9a-f]{10}")
        self.assertRegex(status, r"DES-1\s+ready\s+P2 game")
        listing = self.ok("repo", "list")
        self.assertRegex(listing, r"game\s+crew/main@[0-9a-f]{10}.*uses engine")
        self.assertIn("game", self.ok("task", "list", "--repo", "game"))
        self.assertEqual(self.ok("task", "list", "--repo", "engine").strip(), "")
        self.assertIn("'game' is registered", self.refused("repo", "add", "game", "--path", str(self.game)))

    def test_a_plan_spans_repositories(self) -> None:
        plan = {"tasks": [
            {"key": "units", "repo": "engine", "role": "tools", "title": "Units in seconds",
             "paths": ["docs/crew/contracts/**"], "accept": ["the contract says seconds"]},
            {"key": "sea", "repo": "game", "role": "design", "title": "Rules of the sea", "paths": ["design/**"],
             "accept": ["tides are in seconds"], "deps": ["units"], "reads": ["engine:docs/crew/contracts/units.md"]},
        ]}
        path = self.write("plan.json", json.dumps(plan), self.base)
        self.assertIn("TOOL-1, DES-1", self.ok("plan", "apply", path))
        self.assertEqual((self.task("TOOL-1")["repo"], self.task("DES-1")["repo"]), ("engine", "game"))
        self.assertEqual(board.next_for(self.office, "des"), (None, "idle"), "it waits for the engine's task")
        self.carry("tool", "TOOL-1", {"docs/crew/contracts/units.md": "# Units\n\nMetres, seconds.\n"})
        self.assertEqual(board.next_for(self.office, "des")[0]["id"], "DES-1")


class ThisRepository(CrewCase):
    """The settings and the seed plan this repository carries, on an office of their own."""

    RULES = (TOOLS.parent / "crew.json").read_text(encoding="utf-8")
    AGENTS = ()

    def test_its_backlog_fits_its_roles_and_domains(self) -> None:
        plan = json.loads((TOOLS.parent / "docs/crew/backlog.json").read_text(encoding="utf-8"))
        text = self.ok("plan", "apply", str(TOOLS.parent / "docs/crew/backlog.json"))
        tasks = board.all_tasks(self.office)
        self.assertEqual(len(tasks), len(plan["tasks"]), text)
        self.assertEqual({task["repo"] for task in tasks}, {"engine"})
        roles = set(self.office.repo("engine").config["domains"])
        for task in tasks:
            self.assertIn(task["role"], roles, task["id"])
            self.assertTrue(task["accept"], task["id"])
        # Every role with a domain here has a card to brief its agents with.
        for role in roles - {"director", "integrator"}:
            self.office.role(role)


class Kits(CrewCase):
    def fake_build(self, checkout: Path, marker: str) -> Path:
        build = checkout / "build"
        folder = build / "apps" / "aircli" / "Release"
        self.write(kit.exe_name("aircli"), marker, folder)
        self.write("runtime.dll", "a library", folder)
        self.write("aircli.pdb", "symbols", folder)
        self.write("D3D12/core.dll", "the runtime's folder", folder)
        self.write("shaders/pathtracer/Trace.dxil", "a shader", build)
        self.write("shaders/pdb/Trace.pdb", "its symbols", build)
        return build

    def publish(self, marker: str) -> dict:
        self.fake_build(self.worktree("integrator"), marker)
        self.ok("kit", "publish", "--note", marker)
        return kit.latest(self.office, "engine")

    def test_a_kit_holds_what_runs_and_nothing_else(self) -> None:
        made = self.publish("one")
        root = kit.kit_path(self.office, "engine", made["name"])
        self.assertEqual((root / "bin/aircli" / kit.exe_name("aircli")).read_text(), "one")
        self.assertTrue((root / "bin/aircli/runtime.dll").is_file())
        self.assertTrue((root / "bin/aircli/D3D12/core.dll").is_file())
        self.assertFalse((root / "bin/aircli/aircli.pdb").exists())
        self.assertTrue((root / "shaders/pathtracer/Trace.dxil").is_file())
        self.assertFalse((root / "shaders/pdb").exists())
        self.assertEqual((root / "tools/pipeline.py").read_text(), "print('pipeline')\n", "the tools, as committed")
        self.assertEqual((made["commit"], made["dirty"], made["apps"]),
                         (git("rev-parse", "crew/main", cwd=self.repo), False, ["aircli"]))
        self.assertEqual(git("status", "--porcelain", cwd=self.worktree("integrator")), "",
                         "a build leaves the integration worktree clean")
        self.assertIn(made["name"], self.ok("kit", "list"))
        self.assertEqual(Path(self.ok("kit", "path").strip()), root)

    def test_a_published_kit_has_its_source_ready(self) -> None:
        """GAME-5, 2026-12-20: a game's session pinned a new kit, and its build had to check out the engine at
        the kit's commit: a sandbox cannot add a worktree to the engine's repository. Publishing, outside any
        sandbox, prepares it."""
        made = self.publish("one")
        source = self.office.root / "src" / "engine" / made["commit"][:12]
        self.assertTrue((source / ".git").exists())
        self.assertEqual(git("rev-parse", "HEAD", cwd=source), made["commit"])

    def test_the_program_a_gate_built_waits_for_its_reviewers(self) -> None:
        """ENG-7, 2026-12-21: each of nine reviews built the engine again, up to eighteen minutes, to run it."""
        task = self.delivered()
        repo, tree = self.office.repo("engine"), self.worktree("des")
        self.assertIsNone(kit.keep_delivery(self.office, repo, task, tree, []), "the gate built nothing that runs")
        self.assertNotIn("That gate's build", self.ok("next", "--agent", "rev"))
        self.fake_build(tree, "delivered")
        folder = kit.keep_delivery(self.office, repo, task, tree, ["aircli", "air_tests"])
        self.assertEqual(folder, self.root / "deliveries" / task)
        self.assertEqual((folder / "bin/aircli" / kit.exe_name("aircli")).read_text(), "delivered")
        self.assertTrue((folder / "shaders/pathtracer/Trace.dxil").is_file())
        packet = self.ok("brief", "--agent", "rev")
        self.assertIn(f"That gate's build of this commit: `{(folder / 'bin/aircli').as_posix()}/", packet)
        self.assertIn(f"its shaders in `{(folder / 'shaders').as_posix()}`", packet)
        # The next delivery's gate leaves none of an older one's behind.
        self.review("rev", task, "changes")
        self.answer("des", task, {"docs/design/note.md": "# Another note\n"})
        self.assertFalse(folder.exists())
        self.assertNotIn("That gate's build", self.ok("next", "--agent", "rev"))

    def test_a_kit_needs_its_required_applications(self) -> None:
        (self.worktree("integrator") / "build").mkdir()
        self.assertIn("aircli not built for Release", self.refused("kit", "publish"))
        self.assertIn("this needs director or integrator", self.refused("kit", "publish", "--agent", "eng"))
        self.assertIn("this needs director or integrator", self.refused("kit", "prune", "--agent", "des"))

    def test_roles_that_do_not_build_use_the_kit_and_builders_their_own(self) -> None:
        made = self.publish("kit")
        engine = self.office.repo("engine")
        tools = kit.Tools(self.office, engine, self.worktree("des"))
        self.assertEqual(tools.app("aircli").read_text(), "kit")
        self.assertEqual(tools.source, f"kit engine/{made['name']}")
        self.assertEqual(tools.shaders(), kit.kit_path(self.office, "engine", made["name"]) / "shaders")
        own = self.worktree("eng")
        self.fake_build(own, "own")
        tools = kit.Tools(self.office, engine, own)
        self.assertEqual(tools.app("aircli").read_text(), "own")
        self.assertEqual(tools.shaders(), own / "build" / "shaders")
        self.assertTrue(tools.source.startswith("own build, kit engine/"))
        with self.assertRaises(CrewError):
            tools.app("aireditor")

    def test_a_game_uses_the_engine_kit_its_lock_names(self) -> None:
        self.add_game()
        first = self.publish("one")
        task = self.new_task(repo="game", role="tools", title="Take the engine's first kit",
                             paths=("engine.lock.json",))
        self.ok("next", "--agent", "tool", "--repo", "game")
        tree = self.worktree("tool", "game")
        os.chdir(tree)
        try:
            self.assertIn(f"game now uses engine kit {first['name']}", self.ok("kit", "pin", "engine"))
        finally:
            os.chdir(self.repo)
        self.assertEqual(json.loads((tree / "engine.lock.json").read_text())["kit"], first["name"])

        second = self.publish("two")
        self.assertNotEqual(second["name"], first["name"])
        # What the game's own tool asks: the lock's kit where there is a lock, else the newest.
        for folder, used in ((tree, first), (self.worktree("integrator", "game"), second)):
            os.chdir(folder)
            try:
                self.assertEqual(Path(self.ok("kit", "path", "engine").strip()),
                                 kit.kit_path(self.office, "engine", used["name"]))
                self.assertIn("no kit of nothing", self.refused("kit", "path", "nothing"))
            finally:
                os.chdir(self.repo)
        game = self.office.repo("game")
        self.assertEqual(kit.Tools(self.office, game, tree).app("aircli").read_text(), "one",
                         "the lock decides, not what is newest")
        self.assertEqual(kit.Tools(self.office, game, self.worktree("integrator", "game")).app("aircli").read_text(),
                         "two", "without a lock: the newest")
        self.assertEqual(kit.pinned_names(self.office), {"engine": {first["name"]}})
        self.assertIn("removed 0 kit(s)", self.ok("kit", "prune", "--repo", "engine", "--keep", "1"),
                      "a kit a worktree's lock names stays")

        self.deliver("tool", task)
        self.ok("next", "--agent", "rev", "--repo", "game")
        self.review("rev", task)
        self.ok("merge", task)
        third = self.publish("three")
        self.assertIn(f"removed 1 kit(s) of engine: {second['name']}",
                      self.ok("kit", "prune", "--repo", "engine", "--keep", "1"))
        names = [item["name"] for item in kit.list_kits(self.office, "engine")]
        self.assertEqual(names, [first["name"], third["name"]])
        self.assertIn("pinned", self.ok("kit", "list", "--repo", "engine").splitlines()[0])

    def test_a_lock_that_names_a_missing_kit_is_an_error(self) -> None:
        self.add_game()
        tree = self.worktree("integrator", "game")
        self.write("engine.lock.json", json.dumps({"repo": "engine", "kit": "20260101-000000-absent"}), tree)
        with self.assertRaises(CrewError) as raised:
            kit.Tools(self.office, self.office.repo("game"), tree)
        self.assertIn("engine.lock.json names kit 20260101-000000-absent", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
