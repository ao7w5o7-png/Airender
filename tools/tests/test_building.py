"""Tests of tools/building.py: how many compilers run, the builds of a machine, and what a build says."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import building


class Worktrees(unittest.TestCase):
    def test_a_new_tree_takes_the_shared_folders_of_the_main_checkout(self):
        """2026-12-25: a worktree built by `air.py build` alone fetched all downloads again, and compiled for minutes
        the shaders that lay in the machine's store."""
        with tempfile.TemporaryDirectory() as folder:
            main, work = Path(folder) / "main", Path(folder) / "work"
            main.mkdir()

            def git(*arguments):
                subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid", *arguments], cwd=main,
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            git("init", "-q", "-b", "main")
            git("commit", "-q", "--allow-empty", "-m", "one")
            git("worktree", "add", "-q", str(work), "-b", "work")
            self.assertEqual(building.shared_arguments(work, []), [], "the main checkout has no tree yet")
            (main / "build").mkdir()
            cache = ("// downloads\nAIR_DEPS_DIR:PATH=D:/deps\nAIR_SHADER_CACHE_DIR:STRING=D:/store\n"
                     "AIR_SHADER_CACHE_JOBS:STRING=\nCMAKE_BUILD_TYPE:STRING=Debug\n")
            (main / "build" / "CMakeCache.txt").write_text(cache, encoding="utf-8")
            store = "-DAIR_SHADER_CACHE_DIR=D:/store"
            self.assertEqual(building.shared_arguments(work, []), ["-DAIR_DEPS_DIR=D:/deps", store])
            self.assertEqual(building.shared_arguments(work, ["-DAIR_DEPS_DIR:PATH=E:/own"]), [store])
            (main / "build" / "CMakeCache.txt").write_text("AIR_SHADER_CACHE_DIR:PATH=\n", encoding="utf-8")
            self.assertEqual(building.shared_arguments(work, []),
                             [f"-DAIR_SHADER_CACHE_DIR={main.resolve().as_posix()}/build/shader-cache/v1"],
                             "without a store of its own it keeps them in its tree")
            (main / "build" / "CMakeCache.txt").write_text(cache, encoding="utf-8")
            self.assertEqual(building.shared_arguments(main, []), [], "the main checkout goes by its own arguments")
            self.assertIsNone(building.main_checkout(Path(folder)), "no repository")
            with mock.patch.dict(os.environ, {"AIR_CMAKE_ARGS": "-DAIR_DEPS_DIR=E:/own"}):
                arguments = building.configure_arguments(work / "build")[0]
            self.assertEqual([one for one in arguments if one.startswith("-DAIR_")], [store, "-DAIR_DEPS_DIR=E:/own"])


class Jobs(unittest.TestCase):
    def test_every_core_where_the_memory_holds_them(self):
        self.assertEqual(building.job_count(16, 64.0, 1), 16)

    def test_little_memory_means_fewer(self):
        self.assertEqual(building.job_count(16, 9.0, 1), 8)
        self.assertEqual(building.job_count(16, 1.0, 1), 2)

    def test_builds_share_the_cores(self):
        self.assertEqual(building.job_count(16, 64.0, 2), 8)
        self.assertEqual(building.job_count(16, 64.0, 100), 2)

    def test_what_another_build_leaves_idle_is_used(self):
        """2026-12-25: a build waited eight minutes for two shaders, and each that began beside it got half the cores."""
        self.assertEqual(building.job_count(24, 64.0, 2, idle=20), 20)
        self.assertEqual(building.job_count(24, 64.0, 2, idle=3), 12)
        self.assertEqual(building.job_count(24, 9.0, 2, idle=20), 4, "the memory is shared all the same")

    def test_idle_cores_are_counted(self):
        idle = building.idle_cores(16, 0.2)
        self.assertGreaterEqual(idle, 0)
        self.assertLessEqual(idle, 16)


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
