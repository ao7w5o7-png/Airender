"""The crew's gates: what a delivery's tree must pass, and the pieces they are made of."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import unittest
from unittest import mock

from crewtest import TOOLS, CrewCase, git

from crew import buildtools, gates, globs, kit, office, store  # noqa: E402


class Globs(unittest.TestCase):
    def test_match(self) -> None:
        self.assertTrue(globs.match("src/renderer/Water.h", "src/**"))
        self.assertTrue(globs.match("src/renderer/Water.h", "src/*/Water.h"))
        self.assertTrue(globs.match("docs/a.md", "docs/**/*.md"))
        self.assertTrue(globs.match("docs/x/y/a.md", "docs/**/*.md"))
        self.assertFalse(globs.match("src/renderer/shaders/Water.hlsl", "src/*/Water.hlsl"))
        self.assertFalse(globs.match("docs2/a.md", "docs/**"))
        self.assertTrue(globs.match("README.md", "*.md"))
        self.assertFalse(globs.match("docs/README.md", "*.md"))
        self.assertEqual(globs.normalize("docs\\design/"), "docs/design/**")
        for bad in ("/etc/passwd", "../x", "C:/x", ""):
            with self.assertRaises(ValueError):
                globs.normalize(bad)

    def test_overlap_finds_patterns_that_can_name_the_same_file(self) -> None:
        self.assertTrue(globs.overlap("src/**", "src/renderer/Water.h"))
        self.assertTrue(globs.overlap("src/**/*.h", "src/renderer/**"))
        self.assertTrue(globs.overlap("apps/*/data/**", "apps/seagame/**"))
        self.assertTrue(globs.overlap("docs/design/*.md", "docs/*/rules.md"))
        self.assertFalse(globs.overlap("docs/design/garden/**", "docs/design/sea/**"))
        self.assertFalse(globs.overlap("src/**/*.h", "src/**/*.cpp"))
        self.assertFalse(globs.overlap("tools/crew/**", "tools/content/**"))
        self.assertEqual(globs.first_overlap(["a/**", "b/x"], ["c/**", "b/*"]), ("b/x", "b/*"))

    def test_covered_tells_whether_patterns_stay_inside_a_domain(self) -> None:
        domain = ["docs/**", "apps/*/data/**"]
        self.assertIsNone(globs.covered(["docs/design/**", "apps/seagame/data/**"], domain))
        self.assertEqual(globs.covered(["docs/design/**", "src/**"], domain), "src/**")
        self.assertEqual(globs.covered(["apps/**"], domain), "apps/**")
        self.assertIsNone(globs.covered(["anything/**"], ["**"]))


class Static(CrewCase):
    def setUp(self) -> None:
        super().setUp()
        self.task_id = self.new_task(role="tools", title="Odds and ends", paths=("tools/**", "docs/**", "src/**",
                                                                                   "tests/**"), force=True)
        self.ok("next", "--agent", "tool")
        self.tree = self.worktree("tool")

    def gate(self) -> tuple[int, str]:
        return self.crew("gate", "--agent", "tool", "--static")

    def test_line_ends_encoding_and_syntax(self) -> None:
        (self.tree / "docs/a.md").write_bytes(b"one\r\ntwo\r\n")
        (self.tree / "docs/b.md").write_bytes(b"caf\xe9\n")
        (self.tree / "docs/c.json").write_bytes(b'{"a": 1,}\n')
        (self.tree / "tools/d.py").write_bytes(b"def broken(:\n")
        (self.tree / "docs/e.md").write_bytes(b"\xef\xbb\xbfwith a mark\n")
        code, text = self.gate()
        self.assertEqual(code, 1)
        self.assertIn("docs/a.md: CRLF line ends", text)
        self.assertIn("docs/b.md: not UTF-8", text)
        self.assertIn("docs/c.json: invalid JSON", text)
        self.assertIn("tools/d.py:1:", text)
        self.assertIn("docs/e.md: starts with a byte order mark", text)

    def test_binaries_and_large_files_stay_out(self) -> None:
        (self.tree / "docs/shot.png").write_bytes(b"\x89PNG....")
        (self.tree / "docs/big.md").write_bytes(b"x" * (1 << 20) + b"\n")
        self.write("tests/golden/frame.png", "golden images are the exception", self.tree)
        code, text = self.gate()
        self.assertEqual(code, 1)
        self.assertIn("docs/shot.png: binary files are not committed", text)
        self.assertIn("docs/big.md: 1048577 bytes", text)
        self.assertNotIn("tests/golden/frame.png", text)

    def test_what_git_ignores_inside_the_task_is_not_left_behind_silently(self) -> None:
        """The repository ignores `build*/`: a folder named `builders` would stay out of the delivery, which
        would pass here and miss its files everywhere else."""
        self.write("tools/builders/rock.py", "print('rock')\n", self.tree)
        self.write("tools/__pycache__/rock.cpython-312.pyc", "junk nobody misses", self.tree)
        self.write("build/CMakeCache.txt", "outside the task's paths, and nobody misses it", self.tree)
        code, text = self.gate()
        self.assertEqual(code, 1, text)
        self.assertIn("tools/builders/: inside the task's paths but ignored by git: it would not be delivered", text)
        self.assertNotIn("__pycache__", text)
        self.assertNotIn("CMakeCache", text)
        (self.tree / "tools/builders").rename(self.tree / "tools/generators")
        code, text = self.gate()
        self.assertEqual(code, 0, text)

    def test_forbidden_terms_are_found_in_what_a_task_adds_only(self) -> None:
        word = "zz" + "forbidden" + "zz"
        pair = "quite " + "unwelcome"
        rules = {"forbiddenWordHashes": [hashlib.sha256(text.encode()).hexdigest() for text in (word, pair)],
                 "forbiddenWhy": "a rule of the test"}
        base = git("rev-parse", "crew/main", cwd=self.repo)
        self.write("docs/old.md", f"it said {word} before\n", self.tree)
        git("add", "-A", cwd=self.tree)
        git("commit", "-q", "-m", "before the rule", cwd=self.tree)
        # What was there before the branch is not the task's: only added lines count.
        added = gates.added_lines(self.tree, git("rev-parse", "HEAD", cwd=self.tree), ["docs/new.md"])
        self.assertTrue(gates.check_forbidden(rules, added)["ok"])
        self.write("docs/new.md", f"fine\nThe {word.upper()}, again.\nand a Quite  Unwelcome pair\n", self.tree)
        added = gates.added_lines(self.tree, git("rev-parse", "HEAD", cwd=self.tree), ["docs/new.md"])
        result = gates.check_forbidden(rules, added)
        self.assertFalse(result["ok"])
        self.assertEqual([d.split(": ")[0] for d in result["detail"]], ["docs/new.md:2", "docs/new.md:3"])
        self.assertNotIn(word, " ".join(result["detail"]), "a finding does not repeat the term")
        added = gates.added_lines(self.tree, base, ["docs/old.md", "docs/new.md"])
        self.assertEqual(len(gates.check_forbidden(rules, added)["detail"]), 3)

    def test_the_engines_list_of_forbidden_terms_holds_no_term(self) -> None:
        rules = json.loads((TOOLS.parent / "crew.json").read_text(encoding="utf-8"))["gates"]["static"]
        self.assertGreaterEqual(len(rules["forbiddenWordHashes"]), 10)
        for value in rules["forbiddenWordHashes"]:
            self.assertRegex(value, r"^[0-9a-f]{64}$")

    def test_hlsl_braces(self) -> None:
        self.write("src/features/x/shaders/A.hlsl", "void F()\n{\n    if (a) {\n        b();\n    }\n}\n", self.tree)
        self.write("src/features/x/shaders/B.hlsl", "void G()\n{\n    b();\n}\n", self.tree)
        code, text = self.gate()
        self.assertEqual(code, 1)
        self.assertIn("src/features/x/shaders/A.hlsl:3: opening brace", text)
        self.assertNotIn("B.hlsl", text)

    def test_cpp_format(self) -> None:
        office = self.office
        tool, _ = gates.find_clang_format(office)
        if not tool:
            self.skipTest("clang-format 18 is not installed")
        shutil.copy(TOOLS.parent / ".clang-format", self.tree / ".clang-format")
        self.write("src/core/Good.h", "#pragma once\n\nint Add(int a, int b);\n", self.tree)
        self.write("src/core/Bad.cpp", "int   Add(int a,int b){return a+b;}\n", self.tree)
        self.write("apps/tool/Unchecked.cpp", "int   Sub(int a,int b){return a-b;}\n", self.tree)
        rules = office.repo("engine").config["gates"]["static"]
        steps = gates.check_format(office, rules, self.tree,
                                   ["src/core/Good.h", "src/core/Bad.cpp", "apps/tool/Unchecked.cpp"])
        self.assertFalse(steps[0]["ok"])
        self.assertIn("not formatted: 1 file(s)", steps[0]["detail"][0])
        self.assertIn("src/core/Bad.cpp", steps[0]["detail"][1])


class Affected(unittest.TestCase):
    """The engine repository's own mapping from changed files to builds and tests."""

    def setUp(self) -> None:
        self.config = json.loads((TOOLS.parent / "crew.json").read_text(encoding="utf-8"))

    def plan(self, *files: str) -> dict:
        return gates.affected(self.config["gates"]["affected"], list(files))

    def test_documents_build_nothing(self) -> None:
        plan = self.plan("docs/architecture.md", "AGENTS.md", "docs/crew/README.md")
        self.assertEqual(plan["rules"], ["documents"])
        self.assertEqual((plan["targets"], plan["tests"], plan["python"]), ([], [], []))

    def python(self, *files: str) -> set[str]:
        """The Python test files that a change of `files` runs."""
        plan = self.plan(*files)
        self.assertEqual((plan["targets"], plan["unmatched"]), ([], []))
        found = gates.python_tests(TOOLS.parent, plan["python"])
        return {file.stem for tests in found.values() for file in tests}

    def test_a_tool_runs_its_own_tests(self) -> None:
        """TOOL-17, 2026-12-21: a change of the cloud tools ran the crew's own tests, a quarter of an hour, and
        three of its deliveries came back for tests it had no part in."""
        every = {file.stem for file in (TOOLS / "tests").glob("test_*.py")}
        crew = {name for name in every if name.startswith("test_crew_")}
        self.assertEqual(self.python("tools/crew/board.py"), crew)
        self.assertEqual(self.python("tools/crew/processes.py"), crew | {"test_building", "test_test_runner"})
        self.assertEqual(self.python("crew.json"), {"test_crew_gates", "test_crew_repos"})
        self.assertEqual(self.python("docs/crew/README.md"), set())
        self.assertEqual(self.python("tools/tests/crewtest.py"), crew)
        self.assertEqual(self.python("tools/tests/test_crew_gates.py"), {"test_crew_gates"})
        self.assertEqual(self.python("tools/content/harness.py"), {"test_content", "test_crew_build"})
        self.assertEqual(self.python("tools/lighting/harness.py"), {"test_lighting", "test_lighting_fast_camera"})
        self.assertIn("test_dynamic_shadows", self.python("tools/shadows/validate_dynamic.py"))
        self.assertIn("test_shader_registry", self.python("tools/shader_cache.py"))
        self.assertFalse(self.python("tools/clouds/check_overlap.py") & crew)
        self.assertEqual(self.python("tools/something_new/run.py"), every - crew)
        starting = {name for name in crew if "air.py" in (TOOLS / "tests" / f"{name}.py").read_text(encoding="utf-8")}
        self.assertEqual(self.python("tools/air.py"), every - crew | starting - {"test_crew_gates"},
                         "2026-12-25: the crew's own took four minutes at every change of it, and hardly one starts it")

    def test_engine_code_builds_and_runs_the_unit_tests(self) -> None:
        plan = self.plan("src/renderer/src/Water.cpp", "docs/architecture.md")
        self.assertEqual(plan["targets"], ["air_tests", "aircli"])
        self.assertEqual(plan["tests"], [{"command": ["air_tests"], "optional": False}])

    def test_optional_modules_are_built_where_they_exist(self) -> None:
        rules = [{"name": "physics", "paths": ["src/physics/**"], "optional": True, "targets": ["physics_tests"],
                  "tests": [["physics_tests"]]}]
        plan = gates.affected(rules, ["src/physics/src/Solver.cpp", "LICENSE"])
        self.assertEqual(plan["optional"], ["physics_tests"])
        self.assertEqual(plan["tests"], [{"command": ["physics_tests"], "optional": True}])
        self.assertEqual(plan["unmatched"], ["LICENSE"])

    def test_the_engine_holds_no_game(self) -> None:
        """Roles that make a game have no domain here, and no rule or domain names a project's folders."""
        domains = self.config["domains"]
        for role in ("design", "gameplay", "audio"):
            self.assertNotIn(role, domains)
        patterns = [p for paths in domains.values() for p in paths] + self.config["shared"]
        patterns += [p for rule in self.config["gates"]["affected"] for p in rule["paths"]]
        for pattern in patterns:
            globs.normalize(pattern)
            self.assertFalse(pattern.startswith(("content/", "design/", "game/", "assets/")), pattern)
        self.assertEqual(self.config["uses"], [])


class KnownFailures(unittest.TestCase):
    """A repository adopted with failing tests holds the line: those may fail, nothing else may."""

    RUN = ("[ RUN  ] Sea_Floats\n[  OK  ] Sea_Floats\n[ RUN  ] Pier_Lights\n  Pier.cpp:12: EXPECT failed: lit\n"
           "[ FAIL ] Pier_Lights\n[ RUN  ] Boat_Moors\n[ FAIL ] Boat_Moors\n3 tests, 2 failed\n")

    def test_a_run_that_fails_only_listed_tests_is_held(self) -> None:
        self.assertEqual(buildtools.known_failures(self.RUN, ["Boat_Moors", "Pier_Lights", "Gone_Test"]),
                         ["Pier_Lights", "Boat_Moors"])

    def test_a_failure_that_is_not_listed_fails(self) -> None:
        self.assertIsNone(buildtools.known_failures(self.RUN, ["Pier_Lights"]))
        self.assertIsNone(buildtools.known_failures(self.RUN, []))

    def test_a_run_without_its_summary_fails(self) -> None:
        """A crash after a known failure is not a known failure."""
        crashed = self.RUN.rsplit("3 tests", 1)[0]
        self.assertIsNone(buildtools.known_failures(crashed, ["Boat_Moors", "Pier_Lights"]))

    def test_a_summary_that_counts_more_failures_than_are_named_fails(self) -> None:
        log = self.RUN.replace("3 tests, 2 failed", "3 tests, 3 failed")
        self.assertIsNone(buildtools.known_failures(log, ["Boat_Moors", "Pier_Lights"]))

    def test_a_run_that_fails_nothing_is_not_explained_by_the_list(self) -> None:
        """A non-zero exit without a failed test (no test ran, a leak at exit) stays a failure."""
        self.assertIsNone(buildtools.known_failures("0 tests, 0 failed\n", ["Boat_Moors"]))

    def test_a_name_is_matched_whole(self) -> None:
        self.assertIsNone(buildtools.known_failures(self.RUN, ["Boat_Moors", "Pier"]))

    def test_no_repository_starts_with_known_failures(self) -> None:
        self.assertEqual(office.REPO_DEFAULTS["gates"]["knownFailures"], [])
        engine = json.loads((TOOLS.parent / "crew.json").read_text(encoding="utf-8"))
        self.assertEqual(engine["gates"].get("knownFailures", []), [])


class TestPrograms(CrewCase):
    """What the gate makes of a test program's run: passed, failed, failed as known, or stopped."""

    def outcome(self, code: int, log: str, known: list[str] | None = None, alone: dict | None = None,
                again: tuple[int, str] | None = None) -> dict:
        """The step of a run that ended with `code` and wrote `log`; `alone`: how tests end run by themselves;
        `again`: how the whole program ends when it is run once more."""
        repo = self.office.repo("engine")
        repo.config["gates"]["knownFailures"] = known or []
        program = self.repo / "build" / "tests" / "Release" / kit.exe_name("unit_tests")
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_bytes(b"")
        self.asked: list[str] = []
        runs = [(code, log), *([again] if again else [])]

        def run(command, _log, _cwd, env=None, **options):
            self.assertEqual({env["TMP"], env["TEMP"]}, {str(self.office.tmp_dir("eng"))})
            if len(command) == 1:
                self.assertEqual(options["stall"], 15 * 60, "the default: a quarter of an hour of silence")
                ended, wrote = runs.pop(0)
                return ended, 12.0, wrote
            self.asked.append(command[1])
            return (alone or {}).get(command[1], 1), 1.0, ""

        with mock.patch.object(buildtools, "run_logged", run):
            steps = gates.run_tests(self.office, self.repo, "eng", [{"command": ["unit_tests"], "optional": False}],
                                    kit.Tools(self.office, repo, self.repo))
        return steps[0]

    RUN = "[ RUN  ] Sea_Floats\n[  OK  ] Sea_Floats\n[ RUN  ] Pier_Lights\n[ FAIL ] Pier_Lights\n2 tests, 1 failed\n"

    def test_a_run_that_passes(self) -> None:
        self.assertTrue(self.outcome(0, "[ RUN  ] Sea_Floats\n[  OK  ] Sea_Floats\n1 tests, 0 failed\n")["ok"])

    def test_a_failure_fails_the_step_and_is_named(self) -> None:
        step = self.outcome(1, self.RUN)
        self.assertFalse(step["ok"])
        self.assertIn("[ FAIL ] Pier_Lights", "\n".join(step["detail"]))

    def test_a_failure_that_passes_by_itself_stops_nobody_and_is_told(self) -> None:
        step = self.outcome(1, self.RUN, alone={"Pier_Lights": 0})
        self.assertTrue(step["ok"])
        self.assertTrue(step["always"], "its reviewer reads it")
        self.assertIn("failed in the full run and passed by itself", step["detail"][0])
        self.assertIn("Pier_Lights", step["detail"][0])
        # A failure the repository lists as known is not asked again; the new one beside it is.
        both = self.RUN.replace("2 tests, 1 failed", "[ RUN  ] Boat_Moors\n[ FAIL ] Boat_Moors\n3 tests, 2 failed")
        self.assertTrue(self.outcome(1, both, known=["Boat_Moors"], alone={"Pier_Lights": 0})["ok"])
        self.assertEqual(self.asked, ["Pier_Lights"])
        self.assertFalse(self.outcome(1, both, alone={"Pier_Lights": 0})["ok"], "one of the two fails alone too")

    def test_a_crash_runs_whole_once_more(self) -> None:
        """ENG-7, 2026-12-22: approved, and sent back to its author for a crash in a test of something else."""
        crashed = "[ RUN  ] Sea_Floats\n[  OK  ] Sea_Floats\n[ RUN  ] Pier_Lights\n"
        passed = "[ RUN  ] Sea_Floats\n[  OK  ] Sea_Floats\n[ RUN  ] Pier_Lights\n[  OK  ] Pier_Lights\n2 tests, 0 failed\n"
        step = self.outcome(0xE06D7363, crashed, again=(0, passed))
        self.assertTrue(step["ok"])
        self.assertTrue(step["always"], "its reviewer reads it")
        self.assertIn("exit code 0xE06D7363 (a C++ exception nobody caught) in Pier_Lights", step["detail"][0])
        self.assertEqual(self.asked, [], "what followed the crash had not run: one test by itself says too little")
        # Its second run counts like any other: what fails there is asked again by itself.
        self.assertTrue(self.outcome(3, crashed, again=(1, self.RUN), alone={"Pier_Lights": 0})["ok"])
        self.assertFalse(self.outcome(3, crashed, again=(1, self.RUN))["ok"])
        twice = self.outcome(3, crashed, again=(0xC0000005, "[ RUN  ] Sea_Floats\n"))
        self.assertFalse(twice["ok"])
        self.assertIn("exit code 3 in Pier_Lights", twice["detail"][0])
        self.assertIn("(access violation) in Sea_Floats", twice["detail"][0])

    def test_a_known_failure_passes_and_is_named(self) -> None:
        step = self.outcome(1, self.RUN, known=["Pier_Lights"])
        self.assertTrue(step["ok"])
        self.assertTrue(step["always"], "the record shows it every time")
        self.assertIn("known failures, not held against this change", step["detail"][0])
        self.assertIn("Pier_Lights", step["detail"][0])

    def test_a_program_that_went_quiet_was_stopped_and_its_test_is_named(self) -> None:
        step = self.outcome(buildtools.STALLED, "[ RUN  ] Sea_Floats\n[  OK  ] Sea_Floats\n[ RUN  ] Pier_Lights\n",
                            known=["Pier_Lights"])
        self.assertFalse(step["ok"], "a test that hangs is no known failure")
        self.assertIn("wrote nothing for 15 minutes", step["detail"][0])
        self.assertIn("The test that had started last: Pier_Lights", step["detail"][0])


class Acceptance(CrewCase):
    def test_auto_criteria_run_and_decide_the_delivery(self) -> None:
        check = 'auto: {py} -c "import pathlib,sys; sys.exit(0 if pathlib.Path(\'docs/design/note.md\').read_text()' \
                '.startswith(\'# Note\') else 3)" :: the note has its title'
        task = self.new_task(accept=(check, "it says what it is for"))
        self.assertIn("[auto] the note has its title", self.ok("next", "--agent", "des"))
        self.write("docs/design/note.md", "Note\n", self.worktree("des"))
        code, text = self.crew("deliver", "--agent", "des", "--report", self.report("des", task))
        self.assertEqual(code, 1)
        self.assertIn("FAIL A1 the note has its title", text)
        self.assertIn("exit 3", text)
        self.assertEqual(self.task(task)["status"], "doing")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        text = self.deliver("des", task)
        self.assertIn("ok   A1 the note has its title", text)
        record = gates.last_record(self.office, task)
        self.assertTrue(record["ok"])
        self.assertEqual(record["fingerprint"], self.task(task)["head"])
        self.assertEqual(record["files"], ["docs/design/note.md"])

    def test_a_delivery_does_not_repeat_the_gate_that_passed_on_its_tree(self) -> None:
        task = self.new_task(accept=("auto: {py} -c \"print('checked')\" :: the check runs",))
        self.ok("next", "--agent", "des")
        tree = self.worktree("des")
        self.write("docs/design/note.md", "# Note\n", tree)
        self.assertIn("PASS", self.ok("gate", "--agent", "des"))
        first = gates.last_record(self.office, task)
        with mock.patch.object(gates, "gate", side_effect=AssertionError("the gate ran again")):
            text = self.deliver("des", task)
        self.assertIn("not run again", text)
        record = gates.last_record(self.office, task)
        self.assertEqual(record["reused"], first["file"])
        self.assertEqual(record["fingerprint"], self.task(task)["head"], "the record names the commit delivered")
        self.assertEqual(git("status", "--porcelain", cwd=tree), "")

    def test_a_tree_that_changed_after_its_gate_is_checked_again(self) -> None:
        task = self.new_task()
        self.ok("next", "--agent", "des")
        tree = self.worktree("des")
        self.write("docs/design/note.md", "# Note\n", tree)
        self.ok("gate", "--agent", "des")
        self.write("docs/design/note.md", "# Note, second thoughts\n", tree)
        self.assertNotIn("not run again", self.deliver("des", task))
        self.assertNotIn("reused", gates.last_record(self.office, task))

    def test_a_static_gate_or_a_failed_one_is_no_delivery_gate(self) -> None:
        task = self.new_task(accept=("auto: {py} -c \"import sys; sys.exit(3)\" :: it fails",))
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        self.ok("gate", "--agent", "des", "--static")
        code, text = self.crew("deliver", "--agent", "des", "--report", self.report("des", task))
        self.assertEqual(code, 1, "the static tier had passed; the delivery ran the whole gate, which fails")
        self.assertNotIn("not run again", text)
        code, text = self.crew("deliver", "--agent", "des", "--report", self.report("des", task))
        self.assertEqual(code, 1, "a failed record is not reused either")
        self.assertNotIn("not run again", text)

    def test_an_unknown_placeholder_fails_the_criterion(self) -> None:
        task = self.new_task(accept=("auto: {nothing} --version :: a tool that is not there",))
        self.ok("next", "--agent", "des")
        self.write("docs/design/note.md", "# Note\n", self.worktree("des"))
        code, text = self.crew("deliver", "--agent", "des", "--report", self.report("des", task))
        self.assertEqual(code, 1)
        self.assertIn("unknown placeholder {nothing}", text)

    def test_the_python_tests_of_changed_tools_run(self) -> None:
        task = self.new_task(role="tools", title="A tool", paths=("tools/**",))
        self.ok("next", "--agent", "tool")
        tree = self.worktree("tool")
        # 11, not another single digit: Python runs what it compiled before for as long as a source has the same length
        # and was written in the same second, and a quick machine writes both versions within one.
        self.write("tools/tests/test_sums.py", "import unittest\n\n\nclass Sums(unittest.TestCase):\n"
                   "    def test_sum(self):\n        self.assertEqual(1 + 1, 11)\n", tree)
        code, text = self.crew("deliver", "--agent", "tool", "--report", self.report("tool", task))
        self.assertEqual(code, 1)
        self.assertIn("FAIL python tests tools/tests (1 files)", text)
        self.assertIn("FAIL: test_sum", text)
        self.write("tools/tests/test_sums.py", "import unittest\n\n\nclass Sums(unittest.TestCase):\n"
                   "    def test_sum(self):\n        self.assertEqual(1 + 1, 2)\n", tree)
        self.assertIn("ok   python tests tools/tests (1 files)", self.deliver("tool", task))


SUM = ("import unittest\n\n\nclass Sums(unittest.TestCase):\n    def test_sum(self):\n"
       "        self.assertEqual({left}, {right})\n")


class SideBySide(unittest.TestCase):
    """The tests of a file run in processes of their own, and none of them is left out."""

    CASE = "import unittest\n\n\nclass First(unittest.TestCase):\n    def test_a(self):\n        pass\n"

    def found(self, text: str) -> list[str]:
        folder = store.new_folder("crew-tests-")
        self.addCleanup(shutil.rmtree, folder, True)
        (folder / "test_it.py").write_text(text, encoding="utf-8")
        return gates.tests_of(folder / "test_it.py", dict(os.environ), folder / "list.log")

    def test_every_test_is_found(self) -> None:
        text = self.CASE + "\n\nclass Heir(First):\n    def test_b(self):\n        pass\n"
        self.assertEqual(self.found(text), ["test_it.First.test_a", "test_it.Heir.test_a", "test_it.Heir.test_b"])

    def test_a_file_that_does_not_say_runs_as_a_whole(self) -> None:
        for text in ("import absent\n" + self.CASE, self.CASE.replace("(self)", "(self"), "",
                     self.CASE + "\n\ndef load_tests(loader, tests, pattern):\n    return unittest.TestSuite()\n"):
            self.assertEqual(self.found(text), ["test_it"])


class RunAgain(unittest.TestCase):
    def test_only_what_failed_runs_again(self) -> None:
        """The crew's own test files take minutes each: a flicker in one of them costs that one test."""
        output = ("FAIL: test_b (test_sums.Sums.test_b)\nERROR: test_a (test_sums.Sums.test_a) (case=1)\n"
                  "ERROR: test_a (test_sums.Sums.test_a) (case=2)\nERROR: setUpClass (test_sums.Other)\n"
                  "Ran 9 tests in 1.0s\n")
        failed = gates.failed_tests("test_sums", 1, output)
        self.assertEqual(gates.run_again("test_sums", failed),
                         ["test_sums.Other", "test_sums.Sums.test_a", "test_sums.Sums.test_b"])
        broken = gates.failed_tests("test_sums", 1, "ERROR: test_sums (unittest.loader._FailedTest.test_sums)\n")
        self.assertEqual(gates.run_again("test_sums", broken), ["test_sums"], "a file that cannot be imported")
        self.assertEqual(gates.run_again("test_sums", gates.failed_tests("test_sums", 3, "")), ["test_sums"])
        crashed = gates.failed_tests("test_sums.Sums.test_a", 3, "")
        self.assertEqual(gates.run_again("test_sums", crashed), ["test_sums.Sums.test_a"], "one that crashed")
        self.assertEqual(gates.failed_tests("test_sums", 0, output), [])


class OtherPeoplesFailures(CrewCase):
    """A test that fails for a reason outside the change costs its author no session."""

    FILES = {"tools/tests/test_old.py": SUM.format(left="1 + 1", right="3")}

    def tool_task(self, files: dict[str, str], **options) -> str:
        task = self.new_task(role="tools", title="A tool", paths=("tools/**",), **options)
        self.ok("next", "--agent", "tool")
        for name, text in files.items():
            self.write(name, text, self.worktree("tool"))
        return task

    def test_what_a_gate_runs_has_temporary_files_of_its_own(self) -> None:
        """2026-12-22: a merge's tests ran beside a delivery's, and a person's, in one folder. Tests use fixed names
        there, and each run deleted the files of the other."""
        place = "os.path.basename(os.environ['TMP'])"
        task = self.tool_task({"tools/x.py": "print('x')\n", "tools/tests/test_place.py":
                               "import os\nimport unittest\n\n\nclass Place(unittest.TestCase):\n"
                               f"    def test_place(self):\n        self.assertEqual({place}, 'tool')\n"},
                              accept=(f'auto: {{py}} -c "import os; assert {place} == \'tool\'" :: it has its own',))
        self.assertIn("delivered at", self.deliver("tool", task))

    def test_what_the_integration_branch_fails_itself_is_not_held_against_a_change(self) -> None:
        task = self.tool_task({"tools/x.py": "print('x')\n"})
        text = self.deliver("tool", task)
        self.assertIn("fails on crew/main too, so it is not held against this change: FAIL: test_sum", text)
        self.assertIn("fails on crew/main too", self.ok("next", "--agent", "rev"), "its reviewer is told")
        told = self.ok("inbox", "--agent", "director")
        self.assertIn("fails a test itself: FAIL: test_sum", told)
        self.review("rev", task, "changes")
        self.answer("tool", task, {"tools/x.py": "print('y')\n"})
        self.assertNotIn("fails a test itself", self.ok("inbox", "--agent", "director"), "once a commit")

    def test_a_failure_the_change_adds_beside_it_is(self) -> None:
        worse = SUM.format(left="1 + 1", right="3") + "\n    def test_more(self):\n        self.fail('new')\n"
        task = self.tool_task({"tools/tests/test_old.py": worse})
        code, text = self.crew("deliver", "--agent", "tool", "--report", self.report("tool", task))
        self.assertEqual(code, 1, text)
        self.assertIn("FAIL: test_more", text)

    def test_what_fails_in_the_crowd_and_passes_by_itself_is_told_to_the_reviewer(self) -> None:
        mark = (self.base / "seen").as_posix()
        flickers = ("import pathlib\nimport unittest\n\nMARK = pathlib.Path('" + mark + "')\n\n\n"
                    "class Sums(unittest.TestCase):\n    def test_time(self):\n        first = not MARK.exists()\n"
                    "        MARK.write_text('seen')\n        self.assertFalse(first, 'too slow')\n")
        task = self.tool_task({"tools/tests/test_old.py": SUM.format(left="1 + 1", right="2"),
                               "tools/tests/test_time.py": flickers})
        text = self.deliver("tool", task)
        self.assertIn("ok   python tests tools/tests (2 files)", text)
        self.assertIn("failed in the full run and passed by itself", text)
        self.assertIn("passed by itself, so it does not stop the delivery", self.ok("next", "--agent", "rev"))


class ACrashBeside(CrewCase):
    """A test that takes its process with it hides no other: each is asked again alone."""

    CRASH = ("import os\nimport unittest\n\n\nclass Sums(unittest.TestCase):\n"
             "    def test_a(self):\n        os._exit(3)\n")
    FILES = {"tools/tests/test_old.py": CRASH}

    def test_what_a_change_breaks_is_held_against_it(self) -> None:
        task = self.new_task(role="tools", title="A tool", paths=("tools/**",))
        self.ok("next", "--agent", "tool")
        worse = self.CRASH + "\n    def test_b(self):\n        self.fail('new')\n"
        self.write("tools/tests/test_old.py", worse, self.worktree("tool"))
        code, text = self.crew("deliver", "--agent", "tool", "--report", self.report("tool", task))
        self.assertEqual(code, 1, text)
        self.assertIn("FAIL: test_b", text)
        self.assertIn("fails on crew/main too, so it is not held against this change: test_old.Sums.test_a: exit 3",
                      text)


class TheSameTree(CrewCase):
    """A merge that adds nothing to the delivered tree has nothing new to test."""

    def approved_tool(self) -> str:
        task = self.new_task(role="tools", title="A tool", paths=("tools/**",))
        self.answer("tool", task, {"tools/tests/test_sums.py": SUM.format(left="1 + 1", right="2")})
        self.ok("next", "--agent", "rev")
        self.review("rev", task)
        return task

    def merge(self, task: str) -> list[str]:
        """Merges the task; returns the Python tests the merge ran."""
        ran: list[str] = []
        real = buildtools.run_logged

        def run(command, *arguments, **options):
            ran.extend(part for part in command if str(part).startswith("test_"))
            return real(command, *arguments, **options)

        with mock.patch.object(buildtools, "run_logged", run):
            self.assertIn("merged as", self.ok("merge", task))
        return ran

    def test_a_merge_of_what_was_delivered_runs_its_tests_no_second_time(self) -> None:
        self.assertEqual(self.merge(self.approved_tool()), [])

    def test_a_merge_beside_other_work_tests_the_merged_tree(self) -> None:
        task = self.approved_tool()
        self.carry("des", self.new_task(), {"docs/design/note.md": "# Note\n"})
        self.assertEqual(self.merge(task), ["test_sums", "test_sums.Sums.test_sum"], "listed, then run")


if __name__ == "__main__":
    unittest.main()
