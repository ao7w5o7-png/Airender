"""Housekeeping: what the crew's work leaves in the team folder goes when nobody can need it, and nothing
else does."""

from __future__ import annotations

import json
import os
import subprocess
import time
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

from crewtest import CrewCase, git, remove_tree

from crew import board, housekeeping, kit  # noqa: E402
from crew.store import CrewError, FileLock, now, stamp, write_json  # noqa: E402

DAY = 86400


def age(path: Path, days: float) -> Path:
    """Makes a file, or everything in a folder, look `days` old."""
    moment = time.time() - days * DAY
    for item in [path, *(path.rglob("*") if path.is_dir() else [])]:
        os.utime(item, (moment, moment))
    return path


def later(days: float):
    """Housekeeping's clock, `days` ahead: what was written a moment ago is that old."""
    ahead = time.time() + days * DAY
    return mock.patch.object(housekeeping, "time", mock.Mock(time=lambda: ahead))


def link_folder(link: Path, target: Path) -> None:
    if os.name == "nt":  # a junction: what a person without the right to make symbolic links can make
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        os.symlink(target, link, target_is_directory=True)


class Scratch(CrewCase):
    def test_scratch_goes_a_day_after_it_was_last_written(self) -> None:
        old = age(self.write("old/notes.txt", "x" * 2048, self.root / "tmp/des").parent, 2)
        new = self.write("new.txt", "still in use", self.root / "tmp/des")
        listing = self.ok("clean", "--dry-run")
        self.assertIn("tmp/des/old", listing)
        self.assertNotIn("new.txt", listing)
        self.assertTrue(old.exists(), "a dry run removes nothing")
        self.assertIn("removed 1 leftover(s)", self.ok("clean"))
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.assertEqual(self.office.events()[-1]["kind"], "clean")

    def test_a_folder_is_as_new_as_the_newest_file_in_it(self) -> None:
        folder = age(self.write("work/a.txt", "a", self.root / "tmp/des").parent, 2)
        self.write("deep/b.txt", "written a moment ago", folder)
        self.assertIn("0 leftover(s)", self.ok("clean", "--dry-run"))

    def test_a_running_session_keeps_its_scratch(self) -> None:
        old = age(self.write("old.txt", "x", self.root / "tmp/des"), 2)
        session = FileLock(self.root / "office/locks/agent-des.lock")
        self.assertTrue(session.acquire(0))
        try:
            self.assertIn("0 leftover(s)", self.ok("clean", "--dry-run"))
            self.ok("clean")
            self.assertTrue(old.exists())
        finally:
            session.release()
        self.ok("clean")
        self.assertFalse(old.exists())

    def test_a_link_is_removed_and_never_followed(self) -> None:
        elsewhere = self.base / "elsewhere"
        kept = self.write("precious.txt", "someone else's", elsewhere)
        scratch = self.root / "tmp/des/work"
        scratch.mkdir(parents=True)
        link_folder(scratch / "shortcut", elsewhere)
        self.write("mine.txt", "x", scratch)
        with later(2):  # a link's own time cannot be set everywhere
            self.assertIn("removed 1 leftover(s)", self.ok("clean"))
        self.assertFalse(scratch.exists())
        self.assertEqual(kept.read_text(), "someone else's")

    def test_only_the_team_folders_own_is_removed(self) -> None:
        office = self.office
        outside = self.write("file.txt", "x", self.base / "elsewhere")
        for path in (outside, self.root / "tmp", self.root / "tmp/des", self.root, self.repo / "AGENTS.md"):
            self.assertIsNone(housekeeping.place(office, path), path)
            with self.assertRaises(CrewError):
                housekeeping.remover(office, [path])()
        self.assertTrue(outside.exists())
        self.assertEqual(housekeeping.place(office, self.root / "tmp/des/x").as_posix(), "tmp/des/x")
        # An agent's folder that is a link to somewhere else is not the team folder's own either.
        link_folder(self.root / "tmp/rev", outside.parent)
        self.assertIsNone(housekeeping.place(office, self.root / "tmp/rev/file.txt"))
        age(outside, 2)
        self.ok("clean")
        self.assertTrue(outside.exists(), "nothing behind a link is looked at")

    def test_what_a_person_put_beside_the_agents_folders_stays(self) -> None:
        mine = [age(self.write("keep.txt", "a person's", self.root / folder / "mine"), 60)
                for folder in ("tmp", "out", "office/log")]
        beside = age(self.write("notes.txt", "a person's", self.root / "backup"), 60)
        self.assertIn("0 leftover(s)", self.ok("clean", "--dry-run"))
        self.ok("clean")
        self.assertTrue(all(path.exists() for path in [*mine, beside]))

    def test_copies_an_update_of_the_tools_left_go(self) -> None:
        stale = age(self.write("crew/cli.py", "an old copy", self.root / "office/bin.old.4242").parent.parent, 2)
        fresh = self.write("crew/cli.py", "an update that is running", self.root / "office/bin.new.4243").parent.parent
        self.assertIn("office/bin.old.4242", self.ok("clean", "--dry-run", "--kind", "tools"))
        self.ok("clean")
        self.assertFalse(stale.exists())
        self.assertTrue(fresh.exists())
        self.assertTrue((self.root / "office/bin/crew.py").is_file(), "the installed tools stay")

    def test_cleaning_is_the_directors_or_the_integrators(self) -> None:
        self.assertIn("this needs director or integrator", self.refused("clean", "--agent", "des"))
        self.ok("clean", "--dry-run", "--agent", "des")
        self.ok("clean", "--agent", "integrator")


class Output(CrewCase):
    def test_output_stays_while_its_agent_holds_a_task(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n\nWhat it is for.\n", self.worktree("des"))
        sheet = age(self.write("sheets/review.png.txt", "what a person judges", self.root / "out/des"), 30)
        self.deliver("des", task)
        self.assertNotIn("out/des", self.ok("clean", "--dry-run"))
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        self.ok("merge", task)
        age(self.root / "out/des", 30)
        fresh = self.write("logs/today.log", "a build of today", self.root / "out/des")
        listing = self.ok("clean", "--dry-run", "--kind", "out")
        self.assertRegex(listing, r"out/des \(\d+ file\(s\)\)")
        self.ok("clean", "--kind", "out")
        self.assertFalse(sheet.exists())
        self.assertFalse(sheet.parent.exists(), "a folder left empty goes too")
        self.assertTrue(fresh.exists(), "what is new stays, in a folder that has old files too")

    def test_what_an_open_tasks_brief_names_stays_until_it_is_closed(self) -> None:
        """2026-12-24: drafts named reports, pictures and a script that shows a bug in an agent's output folder. They
        would have been gone two weeks later, with nobody yet at work on the drafts."""
        out = self.root / "out/des"
        folder = (out / "TOOL-17/frozen").as_posix()
        kept = [age(self.write(name, "x", out), 30) for name in ("TOOL-17/report.md", "TOOL-17/frozen/bin/a.dll", "repro.py",
                                                                 "a run/shot (2).png")]
        scratch = [age(self.write(name, "x", self.root / "tmp/des").parent, 30) for name in ("case/a.py", "other/a.py")]
        gone = [age(self.write(name, "x", out), 30) for name in ("TOOL-17/report.md.old", "TOOL-17/frozen2.txt", "x.log")]
        brief = (f"The report: {kept[0].as_posix()}:12.\nIts build: `{folder}/`, and\n    py -3 "
                 f"{str(kept[2]).upper() if os.name == 'nt' else kept[2]} --all\nIt draws {kept[3].as_posix()} from "
                 f"tmp/des/case/a.py.\nWrite yours into {out.as_posix()}/ as always.\n")
        draft = self.new_task(title="Shadows leave rings", brief=brief, draft=True)
        self.assertIn("out/des (3 file(s))", self.ok("clean", "--dry-run", "--kind", "out"))
        self.ok("clean")
        self.assertEqual([path.exists() for path in kept + gone], [True] * 4 + [False] * 3)
        self.assertEqual([path.exists() for path in scratch], [True, False])
        self.ok("task", "cancel", draft)
        self.ok("clean")
        self.assertFalse(any(path.exists() for path in kept + scratch))

    def test_session_logs_go_after_a_month(self) -> None:
        old = age(self.write("20260101-000000.log", "an old session", self.root / "office/log/des"), 40)
        new = self.write("20261201-000000.log", "a session of this month", self.root / "office/log/des")
        self.assertIn("office/log/des (1 file(s))", self.ok("clean", "--dry-run", "--kind", "log"))
        self.ok("clean")
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())


class Deliveries(CrewCase):
    def test_the_program_of_a_delivery_goes_when_its_task_is_closed(self) -> None:
        task, other = self.delivered(), self.new_task(title="Another", paths=("docs/crew/**",), role="tools")
        for name in (task, other):
            self.write("bin/aircli/aircli.exe", "a program", self.root / "deliveries" / name)
        self.assertNotIn("delivery", [item.kind for item in housekeeping.find(self.office)])
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        self.ok("merge", task)
        self.ok("clean")
        self.assertEqual([folder.name for folder in (self.root / "deliveries").iterdir()], [other])


class Gone(CrewCase):
    def test_a_repository_that_is_gone_is_left_alone_and_the_rest_goes_on(self) -> None:
        """2026-12-22: a game's repository was deleted, its worktrees in the team folder were the last copy of its
        files, and nothing of any repository could be cleaned any more."""
        self.add_game()
        held = self.new_task(repo="game", paths=("design/a/**",))
        waits = self.new_task(repo="game", title="Another", paths=("design/b/**",))
        self.ok("next", "--agent", "des", "--repo", "game")
        tree = self.worktree("des", "game")
        remove_tree(self.game)
        old = age(self.write("old/notes.txt", "x", self.root / "tmp/des2").parent, 2)
        with later(60):  # every agent has been idle for two months
            self.assertNotIn("game", self.ok("clean", "--dry-run"))
        self.assertIn("removed 1 leftover(s)", self.ok("clean"))
        self.assertFalse(old.exists())
        self.assertTrue((tree / "design/rules.json").is_file())
        self.assertIn("game crew/main@GONE", self.ok("status"))
        tasks = board.all_tasks(self.office)
        self.assertEqual(board.why_not(self.office, self.task(waits), tasks, "des2"),
                         "the repository game is gone from where it was registered")
        self.assertIn("Now: nothing", self.ok("next", "--agent", "des2"), "no session is spent on it")
        self.assertEqual(self.task(held)["status"], "doing")

    def test_a_repository_that_does_not_come_back_is_retired(self) -> None:
        """The same day its integration worktree went too, and `crew status` ended in a traceback."""
        self.add_game()
        task = self.new_task(repo="game", paths=("design/a/**",))
        self.assertIn("holds the crew's own tools", self.refused("repo", "retire", "engine"))
        remove_tree(self.game)
        remove_tree(self.root / "wt/integrator/game")
        self.assertIn("game crew/main@GONE", self.ok("status"))
        self.assertIn("gone from where it was registered", self.crew("doctor")[1])
        self.assertIn("game         crew/main@GONE", self.ok("repo", "list"))
        self.assertIn("has open tasks: " + task, self.refused("repo", "retire", "game"))
        self.ok("task", "cancel", task, "--note", "its repository was deleted")
        self.ok("repo", "retire", "game")
        self.assertNotIn("GONE", self.ok("status"))
        self.assertNotIn("game", self.ok("repo", "list"))
        self.assertIn("its repository was deleted", self.ok("task", "show", task), "what was done stays readable")
        self.assertIn(task, self.ok("status", "--all"))
        self.assertIn("unknown repository", self.refused("task", "new", "--repo", "game", "--role", "design", "--title",
                                                         "T", "--paths", "design/**", "--accept", "A note"))
        with self.assertRaisesRegex(CrewError, "unknown repository"):  # as a plan's tasks are checked
            board.validate_paths(self.office, "game", "design", ["design/**"], force=True)


class Branches(CrewCase):
    def test_the_branch_of_a_merged_task_goes_once_no_worktree_is_on_it(self) -> None:
        first = self.new_task()
        self.carry("des", first, {"docs/design/note.md": "# Note\n\nWhat it is for.\n"})
        self.assertIn("task/DES-1", git("branch", "--list", "task/*", cwd=self.repo))
        self.assertNotIn("branch", self.ok("clean", "--dry-run"), "its agent's worktree is still on it")
        second = self.new_task(title="Another note")
        self.ok("next", "--agent", "des")
        self.assertIn("engine:task/DES-1", self.ok("clean", "--dry-run", "--kind", "branch"))
        self.ok("clean")
        branches = git("branch", "--list", "task/*", cwd=self.repo)
        self.assertNotIn("task/DES-1", branches)
        self.assertIn(f"task/{second}", branches, "a task in hand keeps its branch")
        self.assertEqual(git("show", "crew/main:docs/design/note.md", cwd=self.repo), "# Note\n\nWhat it is for.")

    def test_a_branch_with_work_that_is_not_merged_stays(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n\nWhat it is for.\n", self.worktree("des"))
        self.deliver("des", task)
        self.ok("task", "cancel", task)
        self.ok("clean")
        self.assertIn("task/DES-1", git("branch", "--list", "task/*", cwd=self.repo))


class Worktrees(CrewCase):
    def test_a_retired_agents_worktree_goes_when_nothing_is_left_in_it(self) -> None:
        task = self.new_task()
        self.carry("des", task, {"docs/design/note.md": "# Note\n\nWhat it is for.\n"})
        tree = self.worktree("des")
        self.write("build/big.obj", "x" * 4096, tree)  # ignored: a build tree goes with its worktree
        self.assertNotIn("worktree", self.ok("clean", "--dry-run"), "an agent on the roster keeps its worktree")
        self.ok("agent", "retire", "des")
        left = self.write("docs/design/unfinished.md", "not delivered\n", tree)
        self.ok("clean")
        self.assertTrue(left.exists(), "something uncommitted: a person looks at it first")
        left.unlink()
        self.assertIn("wt/des/engine", self.ok("clean", "--dry-run", "--kind", "worktree"))
        self.ok("clean")
        self.assertFalse(tree.exists())
        self.assertNotIn("wt/des/engine", git("worktree", "list", cwd=self.repo))
        self.assertTrue(self.worktree("integrator").exists())

    def test_a_link_in_a_build_tree_is_not_followed(self) -> None:
        task = self.new_task()
        self.carry("des", task, {"docs/design/note.md": "# Note\n\nWhat it is for.\n"})
        tree = self.worktree("des")
        shared = self.base / "shared-dependencies"
        kept = self.write("scenes/large.bin", "gigabytes someone else fetched", shared)
        self.write("build/objects/a.obj", "x", tree)
        link_folder(tree / "build" / "deps", shared)
        self.ok("agent", "retire", "des")
        self.assertIn("removed 1 leftover(s)", self.ok("clean", "--kind", "worktree"))
        self.assertFalse(tree.exists())
        self.assertEqual(kept.read_text(), "gigabytes someone else fetched")

    def test_commits_that_are_on_no_branch_keep_their_worktree(self) -> None:
        task = self.new_task()
        self.carry("des", task, {"docs/design/note.md": "# Note\n\nWhat it is for.\n"})
        tree = self.worktree("des")
        git("checkout", "--detach", cwd=tree)
        self.write("docs/design/late.md", "# Late\n", tree)
        git("add", "-A", cwd=tree)
        git("commit", "-m", "Work nobody delivered", cwd=tree)
        self.ok("agent", "retire", "des")
        self.assertIn("stayed: wt/des/engine (it holds commits that are on no branch)", self.ok("clean"))
        self.assertTrue((tree / "docs/design/late.md").is_file())

    def test_an_agent_idle_for_a_month_gives_its_worktree_back(self) -> None:
        task = self.new_task()
        self.carry("des", task, {"docs/design/note.md": "# Note\n\nWhat it is for.\n"})
        self.assertNotIn("worktree", self.ok("clean", "--dry-run"))
        long_ago = stamp(now() - timedelta(days=45))
        office = self.office
        with office.change():
            agents = office.agents()
            for record in agents.values():
                record["added"] = long_ago
            office.save_agents(agents)
        record = self.task(task)
        record["updated"] = long_ago
        write_json(office.task_dir(task) / "task.json", record)
        listing = self.ok("clean", "--dry-run", "--kind", "worktree")
        self.assertIn("wt/des/engine  (des has not worked for 30 days)", listing)
        self.assertNotIn("wt/rev/engine", listing, "its review is its last work")
        self.assertNotIn("integrator", listing)
        self.ok("clean", "--kind", "worktree")
        self.assertFalse(self.worktree("des").exists())
        # Its next task makes the worktree again.
        self.new_task(title="Another note")
        self.ok("next", "--agent", "des")
        self.assertTrue((self.worktree("des") / "AGENTS.md").is_file())


class KitsAndSources(CrewCase):
    def setUp(self) -> None:
        super().setUp()
        rules = dict(housekeeping.DEFAULTS, kits=1)  # one kit kept, to see the others go
        patch = mock.patch.object(housekeeping, "settings", return_value=rules)
        patch.start()
        self.addCleanup(patch.stop)

    def publish(self, marker: str) -> dict:
        folder = self.worktree("integrator") / "build/apps/aircli/Release"
        self.write(kit.exe_name("aircli"), marker, folder)
        self.ok("kit", "publish", "--note", marker)
        return kit.latest(self.office, "engine")

    def move_engine(self, title: str) -> None:
        task = self.new_task(title=title)
        self.carry("des", task, {f"docs/design/{title.replace(' ', '-')}.md": f"# {title}\n"})

    def test_old_kits_go_but_not_one_that_is_in_use(self) -> None:
        self.add_game()
        first = self.publish("one")
        self.move_engine("first note")
        second = self.publish("two")
        self.move_engine("second note")
        third = self.publish("three")
        self.move_engine("third note")
        fourth = self.publish("four")
        # The first is named by a lock file, the second by a build tree that was configured against it.
        self.write("engine.lock.json", json.dumps({"repo": "engine", "kit": first["name"], "commit": first["commit"]}),
                   self.worktree("integrator", "game"))
        second_path = kit.kit_path(self.office, "engine", second["name"]).as_posix()
        write_json(self.worktree("tool", "game") / "build/crew-configure.json",
                   {"arguments": [f"-DAIR_ENGINE_KIT={second_path}"], "at": stamp()})
        listing = self.ok("clean", "--dry-run", "--kind", "kit")
        self.assertIn(third["name"], listing)
        for name in (first["name"], second["name"], fourth["name"]):
            self.assertNotIn(name, listing)
        self.ok("clean", "--kind", "kit")
        names = [item["name"] for item in kit.list_kits(self.office, "engine")]
        self.assertEqual(names, [first["name"], second["name"], fourth["name"]])

    def test_a_kit_the_persons_checkout_names_stays(self) -> None:
        self.add_game()
        first = self.publish("one")
        self.move_engine("first note")
        second = self.publish("two")
        # The game's own checkout, where a person works, is still on the first kit.
        self.write("engine.lock.json", json.dumps({"repo": "engine", "kit": first["name"], "commit": first["commit"]}),
                   self.game)
        self.assertEqual(kit.pinned_names(self.office), {"engine": {first["name"]}})
        self.ok("clean")
        self.assertEqual([item["name"] for item in kit.list_kits(self.office, "engine")],
                         [first["name"], second["name"]])

    def test_a_pinned_source_tree_goes_with_the_last_kit_built_from_it(self) -> None:
        self.add_game()
        office = self.office
        engine = office.repo("engine")
        first = self.publish("one")
        old_tree = kit.source_tree(office, engine, first["commit"])
        self.move_engine("first note")
        second = self.publish("two")
        new_tree = kit.source_tree(office, engine, second["commit"])
        self.assertNotIn("source", self.ok("clean", "--dry-run", "--kind", "source"), "its kit is still there")
        # A build tree configured against the old source keeps it, also when its kit is gone.
        record = self.worktree("tool", "game") / "build/crew-configure.json"
        write_json(record, {"arguments": [f"-DAIR_ENGINE_SOURCE={old_tree.as_posix()}"], "at": stamp()})
        self.ok("clean")
        self.assertEqual([item["name"] for item in kit.list_kits(office, "engine")], [second["name"]])
        self.assertTrue(old_tree.exists())
        write_json(record, {"arguments": [f"-DAIR_ENGINE_SOURCE={new_tree.as_posix()}"], "at": stamp()})
        self.assertIn(f"src/engine/{old_tree.name}", self.ok("clean", "--dry-run", "--kind", "source"))
        self.ok("clean")
        self.assertFalse(old_tree.exists())
        self.assertTrue((new_tree / "AGENTS.md").is_file(), "the tree of the kit in use stays")
        self.assertNotIn(old_tree.name, git("worktree", "list", cwd=self.repo))


class Routine(CrewCase):
    def test_it_runs_once_a_day_where_the_work_passes(self) -> None:
        office = self.office
        old = age(self.write("old.txt", "x" * 4096, self.root / "tmp/des"), 2)
        self.assertRegex(housekeeping.routine(office), r"housekeeping: removed 1 leftover\(s\)")
        self.assertFalse(old.exists())
        again = age(self.write("again.txt", "x", self.root / "tmp/des"), 2)
        self.assertIsNone(housekeeping.routine(office), "not twice a day")
        self.assertTrue(again.exists())
        write_json(office.dir / "housekeeping.json", {"last": stamp(now() - timedelta(hours=25))})
        task = self.new_task()
        self.carry("des", task, {"docs/design/note.md": "# Note\n\nWhat it is for.\n"})  # `crew merge` passes it
        self.assertFalse(again.exists())

    def test_usage_says_where_the_space_is(self) -> None:
        self.write("big.bin", "x" * 3 * 1048576, self.root / "tmp/des")
        text = self.ok("clean", "--usage")
        self.assertRegex(text.splitlines()[0], r"3\.0 MiB\s+tmp")
        self.assertIn("wt/integrator/engine", text)


if __name__ == "__main__":
    unittest.main()
