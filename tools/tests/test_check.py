"""Which tests `air.py check` and `air.py test --changed` run: those of what a branch changes against the branch it goes
onto."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import air


class Changed(unittest.TestCase):
    def setUp(self) -> None:
        folder = air.scratch_folder()
        self.root = Path(folder.__enter__())
        self.addCleanup(folder.__exit__, None, None, None)
        rooted = mock.patch.object(air, "ROOT", self.root)
        rooted.start()
        self.addCleanup(rooted.stop)
        self.git("init", "-q", "-b", "main")

    def git(self, *arguments: str) -> None:
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *arguments],
                       cwd=self.root, check=True, stdout=subprocess.DEVNULL)

    def commit(self, name: str) -> None:
        (self.root / name).write_text(name, encoding="utf-8")
        self.git("add", name)
        self.git("commit", "-q", "-m", name)

    def test_a_branch_answers_for_itself_and_main_for_what_was_not_pushed(self) -> None:
        """2026-12-23: `main` was 23 commits ahead of what was pushed, and every branch ran all tests of the tools."""
        self.commit("pushed.py")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.commit("on_main.py")
        self.assertEqual(air.changed_files(), ["on_main.py"])
        self.git("switch", "-q", "-c", "work")
        self.assertEqual(air.changed_files(), [])
        self.commit("on_branch.py")
        (self.root / "new.py").write_text("", encoding="utf-8")
        self.git("mv", "pushed.py", "moved.py")
        self.assertEqual(sorted(air.changed_files()), ["moved.py", "new.py", "on_branch.py", "pushed.py"])
        self.git("branch", "-q", "-D", "main")  # as in a checkout of one branch
        self.assertIn("on_main.py", air.changed_files())

    def test_without_a_branch_to_go_onto_nothing_is_known(self) -> None:
        self.commit("first.py")
        self.assertIsNone(air.changed_files())


class Chosen(unittest.TestCase):
    LOADS = "ShaderHotReload_CacheInvalidationAndRollback"  # a test of the engine that loads compiled shaders

    def names(self, *files: str) -> set[str]:
        return {file.stem for file in air.python_tests(air.calls_for(list(files)))}

    def suites(self, *files: str) -> dict[str, list[str]]:
        """The suites that a change of `files` runs, each with its tests out of three, `Related` standing for those
        that speak of the change (test_related.py)."""
        with mock.patch.object(air.related_tests(), "choose", return_value=["Related"]):
            return {suite: choose(["Related", "Stage_Walks", self.LOADS], {})
                    for suite, choose in air.suites_for(list(files)).items()}

    def test_a_change_runs_the_suites_that_see_it(self) -> None:
        every = ["Related", "Stage_Walks", self.LOADS]
        self.assertEqual(self.suites("docs/architecture.md", "tools/air.py"), {})
        self.assertEqual(self.suites("src/renderer/src/Ocean.cpp"), {"engine": ["Related"]})
        self.assertEqual(self.suites("src/physics/src/World.cpp"), {"physics": every, "gameplay": ["Related"]})
        self.assertEqual(self.suites("src/gameplay/src/Game.cpp"), {"engine": ["Stage_Walks"], "gameplay": every})
        self.assertEqual(self.suites("src/gameplay/src/Game.cpp", "src/core/src/Json.cpp"),
                         {"engine": ["Related", "Stage_Walks"], "gameplay": every,
                          **{suite: ["Related"] for suite in ("physics", "audio", "script")}})
        with mock.patch.object(air, "changed_from", return_value=None):  # as in a checkout of one commit
            self.assertEqual(self.suites("src/renderer/src/Ocean.cpp"), {"engine": ["Related"]})

    def test_a_suite_is_asked_for_the_files_that_call_for_it(self) -> None:
        related, shader = air.related_tests(), "src/features/raytracing/shaders/indirect/GlassLayer.hlsl"
        files = ["src/physics/src/World.cpp", "src/core/src/Json.cpp", shader]
        change = related.Change({file: [] for file in files})
        with mock.patch.multiple(related, changed=mock.Mock(return_value=change), choose=mock.DEFAULT) as found:
            suites = air.suites_for(files)
            suites["engine"]([], {})
            suites["gameplay"]([], {})
        self.assertEqual([list(call.args[2].text) for call in found["choose"].call_args_list], [files[1:2], files[:2]])

    def test_a_shader_that_no_source_includes_runs_only_the_tests_that_load_shaders(self) -> None:
        """2026-12-25: 255 of 306 shader files are such, the other tests render without compiled shaders, and a change
        of any ran all 840."""
        alone = "src/features/raytracing/shaders/indirect/GlassLayer.hlsl"
        self.assertEqual(self.suites(alone), {"engine": [self.LOADS]})
        self.assertEqual(self.suites("src/renderer/include/air/renderer/shader/Bsdf.hlsli"),
                         {"engine": ["Related", self.LOADS]})
        self.assertEqual(self.suites(alone, "src/renderer/src/Ocean.cpp"), {"engine": ["Related", self.LOADS]})

    def test_a_change_runs_the_tests_of_what_it_touches(self) -> None:
        self.assertEqual(self.names("src/core/src/Json.cpp", "docs/architecture.md"), set())
        self.assertEqual(self.names("tools/lighting/harness.py", "tools/tests/test_check.py"),
                         {"test_lighting", "test_lighting_fast_camera", "test_check"})
        self.assertIn("test_crew_board", self.names("tools/crew/board.py"))
        self.assertNotIn("test_crew_board", self.names("tools/building.py"))

    def test_the_check_runs_them_or_says_that_it_does_not(self) -> None:
        def checked(files: list[str] | None, full: bool = False) -> tuple:
            """(the tools' tests that ran, the suites chosen from, whether all suites ran)"""
            steps = ("format_sources", "check_layers", "check_layout", "check_impact", "tidy", "build")
            with mock.patch.multiple(air, changed_files=lambda: files, log=mock.DEFAULT, test_tools=mock.DEFAULT,
                                     run_suite=mock.DEFAULT, test=mock.DEFAULT,
                                     **{step: mock.Mock(return_value=True) for step in steps}) as found:
                found["run_suite"].return_value = (True, 1)
                self.assertTrue(air.check(full))
            tools = found["test_tools"].call_args
            return (tools and tools.kwargs.get("files", "all"),
                    [call.args[1] for call in found["run_suite"].call_args_list],
                    [call.args[0] for call in found["test"].call_args_list])

        self.assertEqual(checked(["src/renderer/src/Ocean.cpp"]), (None, ["engine"], []))
        tools, *others = checked(["tools/tests/test_check.py"])
        self.assertEqual(([file.name for file in tools], others), (["test_check.py"], [[], []]))
        self.assertEqual(checked(["LICENSE"]), (None, [], []))
        self.assertEqual(checked(None), ("all", [], ["debug"]))
        self.assertEqual(checked(["src/core/src/Json.cpp"], full=True), ("all", [], ["debug", "tsan"]))

    def test_the_format_is_checked_of_what_changed(self) -> None:
        """Of all sources it took eight seconds of every check."""
        with mock.patch.multiple(air, run_step=mock.DEFAULT, format_hlsl=mock.DEFAULT, log=mock.DEFAULT,
                                 find_tool=lambda *names: "clang-format") as found:
            seen = []
            found["run_step"].side_effect = lambda name, command, **options: seen.append(
                Path(command[-1].split("=", 1)[1]).read_text(encoding="utf-8").split("\n")) or True
            self.assertTrue(air.format_sources(True, ["src/core/src/Json.cpp", "tools/air.py", "src/core/src/Gone.cpp"]))
            self.assertTrue(air.format_sources(True, ["tools/air.py"]), "also where there is no clang-format")
            self.assertTrue(air.format_sources(True))
        self.assertEqual(seen[0], [str(air.ROOT / "src/core/src/Json.cpp")])
        self.assertEqual(len(seen), 2)
        self.assertGreater(len(seen[1]), 300)
        with mock.patch.object(air, "log"):
            self.assertTrue(air.format_hlsl(True, ["src/features/raytracing/shaders/indirect/GlassLayer.hlsl"]))

    def test_a_test_that_fails_fails_the_check(self) -> None:
        with mock.patch.multiple(air, log=mock.DEFAULT, build=mock.Mock(return_value=True),
                                 run_suite=mock.Mock(side_effect=[(False, 3), (True, 2)])):
            self.assertFalse(air.test_changed("debug", ["src/gameplay/src/Game.cpp"]))


if __name__ == "__main__":
    unittest.main()
