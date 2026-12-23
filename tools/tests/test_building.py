"""Tests of tools/building.py: how many compilers run, the builds of a machine, and what a build says."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import building


class Jobs(unittest.TestCase):
    def test_every_core_where_the_memory_holds_them(self):
        self.assertEqual(building.job_count(16, 64.0, 1), 16)

    def test_little_memory_means_fewer(self):
        self.assertEqual(building.job_count(16, 9.0, 1), 8)
        self.assertEqual(building.job_count(16, 1.0, 1), 2)

    def test_builds_share_the_cores(self):
        self.assertEqual(building.job_count(16, 64.0, 2), 8)
        self.assertEqual(building.job_count(16, 64.0, 100), 2)


class Configurations(unittest.TestCase):
    def tree(self, generator):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        if generator:
            Path(folder.name, "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL={generator}\n", encoding="utf-8")
        return Path(folder.name)

    def test_release_shares_a_tree_that_holds_both(self):
        self.assertTrue(building.several_configurations(self.tree("Ninja Multi-Config")))
        self.assertTrue(building.several_configurations(self.tree("Visual Studio 17 2022")))
        self.assertFalse(building.several_configurations(self.tree("Ninja")))
        self.assertFalse(building.several_configurations(self.tree("Unix Makefiles")))

    def test_a_tree_to_come_holds_what_this_system_makes(self):
        self.assertEqual(building.several_configurations(self.tree(None)), os.name == "nt")


class Register(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "builds"

    def test_a_build_counts_those_that_run_and_forgets_those_that_ended(self):
        ended = subprocess.Popen([sys.executable, "-c", ""])
        ended.wait()
        running = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        try:
            self.path.mkdir()
            for process in (ended, running):
                (self.path / str(process.pid)).write_text("")
            with building.one_of_the_builds(self.path) as count:
                self.assertEqual(count, 2)
                self.assertEqual({file.name for file in self.path.iterdir()}, {str(running.pid), str(os.getpid())})
            self.assertEqual([file.name for file in self.path.iterdir()], [str(running.pid)])
        finally:
            running.communicate(b"\n")

    def test_a_folder_it_may_not_write_does_not_stop_a_build(self):
        self.path.write_text("a file where the folder would be")
        with building.one_of_the_builds(self.path) as count:
            self.assertEqual(count, 1)


class Command(unittest.TestCase):
    def tree(self, generator: str) -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        (Path(folder.name) / "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL={generator}\n")
        return Path(folder.name)

    def test_a_visual_studio_tree_shares_one_count_among_its_projects(self):
        command, _ = building.command_and_environment(self.tree("Visual Studio 17 2022"), ["air_tests"], "Debug", 12)
        self.assertIn("-p:MultiProcMaxCount=12", command)
        self.assertIn("-nodeReuse:false", command)
        self.assertEqual(command[command.index("--target") + 1], "air_tests")

    def test_other_trees_get_the_jobs(self):
        command, _ = building.command_and_environment(self.tree("Unix Makefiles"), [], None, 5)
        self.assertEqual(command[-2:], ["--parallel", "5"])
        self.assertNotIn("--config", command)


class Turn(unittest.TestCase):
    def test_a_second_build_of_a_tree_waits_for_the_first(self):
        other = ("import sys; sys.path.insert(0, sys.argv[1]); import building; from pathlib import Path\n"
                 "with building.turn(Path(sys.argv[2])):\n    print('has it', flush=True); sys.stdin.readline()")
        with tempfile.TemporaryDirectory() as folder:
            first = subprocess.Popen([sys.executable, "-c", other, str(Path(building.__file__).parent), folder],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            self.assertEqual(first.stdout.readline().strip(), "has it")
            said = []

            def waits(text: str) -> None:
                said.append(text)
                first.kill()  # a build that was stopped gives its turn back too

            with building.turn(Path(folder), waits):
                self.assertEqual(said, ["waits for another build of this tree"])
            first.communicate()
            with building.turn(Path(folder), said.append):
                self.assertEqual(len(said), 1)


class Output(unittest.TestCase):
    def run_script(self, script: str) -> tuple[int, str, list[str]]:
        notes = []
        code, output = building.run([sys.executable, "-c", script], Path.cwd(), dict(os.environ), notes.append)
        return code, output, notes

    def test_the_first_error_is_said_at_once_and_all_of_it_kept(self):
        code, output, notes = self.run_script(
            "print('[1/3] Building CXX object a.obj'); print('a.cpp(3): error C2065: x'); "
            "print('b.cpp(4): error C2065: y'); raise SystemExit(1)")
        self.assertEqual(code, 1)
        self.assertEqual(notes, ["a.cpp(3): error C2065: x"])
        self.assertIn("b.cpp(4)", output)

    def test_what_was_compiled_and_linked_is_counted(self):
        ninja = "[1/3] Building CXX object src/a.cpp.obj\n[2/3] Building C object b.c.obj\n[3/3] Linking CXX executable x\n"
        studio = "  Camera.cpp\n  air_core.vcxproj -> F:\\build\\air_core.lib\n"
        self.assertEqual((len(building.COMPILED.findall(ninja)), len(building.LINKED.findall(ninja))), (2, 1))
        self.assertEqual((len(building.COMPILED.findall(studio)), len(building.LINKED.findall(studio))), (1, 1))


if __name__ == "__main__":
    unittest.main()
