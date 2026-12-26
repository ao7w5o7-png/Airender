"""Builds an agent can live with, the machine's locks, and repositories made from templates."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from crewtest import CrewCase, git

import building  # noqa: E402
from content import harness as content_harness  # noqa: E402
from crew import buildtools, gitops, kit, locks, processes, scaffold, store  # noqa: E402
from crew.store import CrewError, FileLock  # noqa: E402

BUILD_LOG = r"""
  Building Custom Rule F:/team/wt/eng/engine/src/core/CMakeLists.txt
  Json.cpp
F:\team\wt\eng\engine\src\core\src\Json.cpp(41,17): warning C4100: 'x': unreferenced parameter [F:\b\air_core.vcxproj]
F:\team\wt\eng\engine\src\core\src\Json.cpp(57,5): error C2065: 'cout': undeclared identifier [F:\b\air_core.vcxproj]
F:\team\wt\eng\engine\src\core\src\Json.cpp(57,5): error C2065: 'cout': undeclared identifier [F:\b\air_core.vcxproj]
  12>F:\team\wt\eng\engine\src\rhi\Device.h(9): fatal error C1083: Cannot open include file: 'x.h' [F:\b\air_rhi.vcxproj]
LINK : fatal error LNK1104: cannot open file 'air_core.lib' [F:\b\aircli.vcxproj]
Scene.obj : error LNK2019: unresolved external symbol "void Draw(void)" referenced in function main
F:\team\wt\eng\engine\build\apps\aircli\Release\aircli.exe : fatal error LNK1120: 1 unresolved externals
F:/team/wt/eng/engine/src/features/x/shaders/Trace.hlsl:88:12: error: use of undeclared identifier 'radiance'
CMake Error at cmake/AirShaders.cmake:40 (message):
  dxc not found

ninja: build stopped: subcommand failed.
"""

TEST_LOG = """[ RUN  ] Json_ParsesNumbers
[  OK  ] Json_ParsesNumbers
[ RUN  ] Json_KeepsOrder
tests/CoreTests.cpp:88: EXPECT failed: text == expected
  text: {"b":1}
[ FAIL ] Json_KeepsOrder
[ RUN  ] Tasks_Finish
[  OK  ] Tasks_Finish
3 tests, 1 failed
"""


class Diagnostics(unittest.TestCase):
    def test_a_build_log_becomes_its_errors_each_once(self) -> None:
        found = buildtools.diagnostics(BUILD_LOG, Path("F:/team/wt/eng/engine"))
        self.assertEqual(found, [
            "src/core/src/Json.cpp:57: C2065 'cout': undeclared identifier",
            "src/rhi/Device.h:9: C1083 Cannot open include file: 'x.h'",
            "LINK: LNK1104 cannot open file 'air_core.lib'",
            'Scene.obj: LNK2019 unresolved external symbol "void Draw(void)" referenced in function main',
            "build/apps/aircli/Release/aircli.exe: LNK1120 1 unresolved externals",
            "src/features/x/shaders/Trace.hlsl:88: use of undeclared identifier 'radiance'",
            "cmake/AirShaders.cmake:40: CMake Error: dxc not found",
            "ninja: build stopped: subcommand failed.",
        ])

    def test_a_long_log_is_cut_and_says_so(self) -> None:
        log = "\n".join(f"a.cpp({n}): error C2065: 'v{n}': undeclared identifier" for n in range(50))
        found = buildtools.diagnostics(log, Path("."), limit=5)
        self.assertEqual(len(found), 6)
        self.assertEqual(found[-1], "... and 45 more (see the log)")

    def test_a_test_log_becomes_its_failures(self) -> None:
        found = buildtools.test_failures(TEST_LOG)
        self.assertEqual(len(found), 2)
        self.assertTrue(found[0].startswith("[ FAIL ] Json_KeepsOrder\n"))
        self.assertIn("tests/CoreTests.cpp:88: EXPECT failed: text == expected", found[0])
        self.assertEqual(found[1], "3 tests, 1 failed")

    def test_a_report_shows_only_what_failed(self) -> None:
        steps = [buildtools.step("build aircli", True, 12.34), buildtools.step("test air_tests", False, 3.0,
                                                                                 ["[ FAIL ] X"], Path("x.log"))]
        text = buildtools.report(steps)
        self.assertEqual(text.splitlines(), ["ok   build aircli (12.3s)", "FAIL test air_tests (3.0s)",
                                             "     [ FAIL ] X", "     log: x.log"])


class StoppingCommands(unittest.TestCase):
    """A command that hangs holds an agent's session for as long as it is allowed to."""

    def setUp(self) -> None:
        self.folder = store.new_folder("crew-run-")
        self.addCleanup(shutil.rmtree, self.folder, True)

    def run_script(self, script: str, **limits) -> tuple[int, float, str]:
        return buildtools.run_logged([sys.executable, "-u", "-c", script], self.folder / "run.log", self.folder,
                                     **limits)

    def test_a_command_that_goes_quiet_is_stopped_with_what_it_started(self) -> None:
        marker = self.folder / "child.txt"
        began = time.monotonic()
        subprocess.run([sys.executable, "-c", ""], check=True)
        quiet = 2 + 4 * (time.monotonic() - began)  # it is no quiet command that a full machine has yet to start
        last = f"import time, pathlib; time.sleep({quiet + 4}); pathlib.Path(r'{marker}').write_text('alive')"
        child = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {last!r}])"  # and ends before it
        script = ("import subprocess, sys, time\nprint('[ RUN  ] Slow_Test', flush=True)\n"
                  f"subprocess.Popen([sys.executable, '-c', {child!r}])\ntime.sleep(60)\n")
        code, seconds, output = self.run_script(script, stall=quiet)
        self.assertEqual(code, buildtools.STALLED)
        self.assertLess(seconds, 58)
        self.assertEqual(buildtools.last_test(output), "Slow_Test")
        time.sleep(quiet + 5)
        self.assertFalse(marker.exists(), "what the command had started was stopped with it, to the last")

    def test_a_command_is_stopped_where_it_was_interrupted(self) -> None:
        stopped = []
        with mock.patch.object(processes.Command, "wait", side_effect=KeyboardInterrupt), \
                mock.patch.object(processes.Command, "stop", lambda command: stopped.append(command)), \
                self.assertRaises(KeyboardInterrupt):
            self.run_script("print('begun')")
        self.assertEqual(len(stopped), 1)
        stopped[0].wait()

    def test_what_a_command_leaves_behind_when_it_ends_stays(self) -> None:
        """A compiler's server, say: nobody asked for its end."""
        for bound in (False, True):
            marker = self.folder / f"server-{bound}.txt"
            server = f"import time, pathlib; time.sleep(2); pathlib.Path(r'{marker}').write_text('alive')"
            script = f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', {server!r}])\nsys.exit(124)\n"
            if bound:
                with processes.Command([sys.executable, "-c", script], bound=True) as command:
                    code = command.wait()
                del command
            else:
                code, _, _ = self.run_script(script, timeout=60)
            self.assertEqual(code, buildtools.TIMED_OUT, "its own word, not the clock's")
            deadline = time.monotonic() + 30
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertTrue(marker.exists())

    @unittest.skipUnless(os.name == "nt", "elsewhere a command outlives a caller that was killed")
    def test_a_command_ends_with_its_caller_however_that_ends(self) -> None:
        """A render went on without the lock it had been started under when `crew gpu` was killed, and a compiler
        would in a slot that is free again."""
        log = self.folder / "run.log"
        caller = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from crew import buildtools\n"
                  "sleeper = 'import os, time; print(os.getpid(), flush=True); time.sleep(60)'\n"
                  "buildtools.run_logged([sys.executable, '-c', sleeper], Path(sys.argv[2]), Path.cwd())")
        with subprocess.Popen([sys.executable, "-c", caller, str(Path(__file__).resolve().parents[1]), str(log)]) as process:
            started, deadline = None, time.monotonic() + 30
            while started is None and time.monotonic() < deadline:
                time.sleep(0.05)
                lines = log.read_text().splitlines() if log.exists() else []
                started = next((int(line) for line in lines if line.isdigit()), None)
            self.assertTrue(started and building.alive(started))
            process.kill()
        deadline = time.monotonic() + 10
        while building.alive(started) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(building.alive(started))

    @unittest.skipUnless(os.name == "nt", "Windows alone has jobs")
    def test_a_command_may_start_a_program_outside_its_job(self) -> None:
        script = ("import subprocess, sys\n"
                  "sys.exit(subprocess.call([sys.executable, '-c', 'pass'], creationflags=0x01000000))\n")
        code, _, output = self.run_script(script)  # CREATE_BREAKAWAY_FROM_JOB: refused unless the job allows it
        self.assertEqual(code, 0, output)

    def test_a_command_that_keeps_writing_is_left_alone(self) -> None:
        script = "import time\nfor i in range(5):\n    print(i, flush=True)\n    time.sleep(1)\n"
        code, seconds, output = self.run_script(script, stall=3)
        self.assertEqual(code, 0)
        self.assertIn("4", output)

    def test_a_command_that_runs_too_long_is_stopped(self) -> None:
        script = "import time\nwhile True:\n    print('.', flush=True)\n    time.sleep(0.5)\n"
        code, seconds, _ = self.run_script(script, timeout=3, stall=30)
        self.assertEqual(code, buildtools.TIMED_OUT)
        self.assertLess(seconds, 30)
        code, seconds, _ = self.run_script(script, timeout=3)
        self.assertEqual(code, buildtools.TIMED_OUT)

    def test_a_program_that_is_not_there(self) -> None:
        code, _, _ = buildtools.run_logged([str(self.folder / "absent.exe")], self.folder / "run.log", self.folder)
        self.assertEqual(code, 127)


class Machine(CrewCase):
    def test_the_targets_of_a_build_tree(self) -> None:
        build = self.base / "tree"
        self.write("CMakeFiles/TargetDirectories.txt", "F:/b/apps/aircli/CMakeFiles/aircli.dir\n"
                   "F:/b/tests/CMakeFiles/air_tests.dir\nF:/b/CMakeFiles/edit_cache.dir\n", build)
        self.assertEqual(buildtools.targets_of(build), {"aircli", "air_tests", "edit_cache"})
        self.assertEqual(buildtools.targets_of(self.base / "absent"), set())

    def test_build_slots_bound_what_runs_at_once(self) -> None:
        first, second, third = (locks.Slot(self.office, "build", 2) for _ in range(3))
        self.assertEqual({first.acquire(0), second.acquire(0)}, {0, 1})
        with self.assertRaises(CrewError):
            third.acquire(0)
        first.release()
        self.assertEqual(third.acquire(0), 0)
        second.release()
        third.release()

    def test_every_build_has_its_own_server_for_debug_information(self) -> None:
        """Else a build that starts beside a sandboxed agent's writes through a server with that sandbox's
        rights, and none of its program databases can be opened."""
        build = self.repo / "build"
        build.mkdir()
        first = buildtools.build_env(self.office, "eng", build, 8)["_MSPDBSRV_ENDPOINT_"]
        second = buildtools.build_env(self.office, "eng", build, 8)["_MSPDBSRV_ENDPOINT_"]
        other = buildtools.build_env(self.office, "tool", build, 8)["_MSPDBSRV_ENDPOINT_"]
        self.assertEqual(len({first, second, other}), 3)
        self.assertTrue(first.startswith("crew-eng-") and other.startswith("crew-tool-"), (first, other))
        self.assertRegex(first, r"^[A-Za-z0-9-]+$")

    def test_a_file_lock_is_held_by_one(self) -> None:
        path = self.base / "x.lock"
        one, two = FileLock(path), FileLock(path)
        self.assertTrue(one.acquire(0))
        self.assertFalse(two.acquire(0))
        one.release()
        self.assertTrue(two.acquire(0))
        two.release()

    def test_the_gpu_is_held_while_a_command_runs(self) -> None:
        office = self.office
        marker = self.base / "holder.txt"
        program = ("import pathlib, sys; pathlib.Path(sys.argv[1]).write_text("
                   "pathlib.Path(sys.argv[2]).read_text())")
        holder = locks.gpu_dir(office) / "gpu.holder"
        code = locks.run_on_gpu(office, "eng", [sys.executable, "-c", program, str(marker), str(holder)])
        self.assertEqual(code, 0)
        self.assertTrue(marker.read_text().startswith(f"eng ({os.getpid()}."))
        self.assertEqual(locks.gpu_holder(office), "free")
        self.assertIn("eng waited 0s", (locks.gpu_dir(office) / "gpu.log").read_text())
        self.assertEqual(self.crew("gpu", "--agent", "eng", "--", sys.executable, "-c", "raise SystemExit(3)")[0], 3)
        # What a gate or a probe runs there keeps its temporary files in the agent's folder too.
        said = self.base / "said.txt"
        locks.run_on_gpu(office, "eng", [sys.executable, "-c", "import os; print(os.environ['TMP'])"], capture=said,
                         env=buildtools.program_env(office, "eng"))
        self.assertEqual(said.read_text().strip(), str(office.tmp_dir("eng")))

    def test_configure_arguments_follow_the_kit_in_use(self) -> None:
        self.add_game()
        office = self.office
        machine = office.machine()
        machine["cmakeArgs"] = {"game": ["-DENGINE_KIT={kit:engine}", "-DENGINE_SDK={sdk:engine}",
                                         "-DENGINE_SOURCE={source:engine}", "-DROOT={root}/x"],
                                "engine": ["-DDEPS={root}/deps"]}
        (office.dir / "machine.json").write_text(json.dumps(machine), encoding="utf-8")
        tree = self.worktree("integrator", "game")
        engine_head = git("rev-parse", "crew/main", cwd=self.repo)
        self.assertEqual(buildtools.cmake_arguments(office, "engine", self.worktree("integrator")),
                         [f"-DDEPS={self.root.as_posix()}/deps"])

        # Without a kit: the engine's source at its integration head.
        with self.assertRaises(CrewError):
            buildtools.cmake_arguments(office, "game", tree)  # {kit:engine} needs a kit
        machine["cmakeArgs"]["game"] = machine["cmakeArgs"]["game"][1:]
        (office.dir / "machine.json").write_text(json.dumps(machine), encoding="utf-8")
        source = self.root / "src" / "engine" / engine_head[:12]
        self.assertEqual(buildtools.cmake_arguments(office, "game", tree),
                         ["-DENGINE_SDK=", f"-DENGINE_SOURCE={source.as_posix()}", f"-DROOT={self.root.as_posix()}/x"])
        self.assertEqual(git("rev-parse", "HEAD", cwd=source), engine_head)
        self.assertTrue((source / "tools/pipeline.py").is_file())

        # With a kit that carries an SDK: the SDK, and no source.
        folder = self.worktree("integrator") / "build" / "apps" / "aircli" / "Release"
        self.write(kit.exe_name("aircli"), "x", folder)
        made = kit.publish(office, office.repo("engine"), self.worktree("integrator") / "build", "Release", "")
        sdk = kit.kit_path(office, "engine", made["name"]) / "sdk"
        self.assertEqual(buildtools.cmake_arguments(office, "game", tree)[0], "-DENGINE_SDK=")
        sdk.mkdir()
        self.assertEqual(buildtools.cmake_arguments(office, "game", tree)[:2],
                         [f"-DENGINE_SDK={sdk.as_posix()}", "-DENGINE_SOURCE="])


class Scaffold(CrewCase):
    def test_a_template_says_what_it_shares_with_the_engine(self) -> None:
        """What a repository with code of its own asks for: the engine's settings of this machine, files of its style."""
        self.write(".clang-format", "BasedOnStyle: LLVM\n")
        task = self.new_task(role="tools", title="A style", paths=(".clang-format",), force=True)
        self.carry("tool", task, {".clang-format": "BasedOnStyle: LLVM\nColumnLimit: 120\n"})
        machine = self.office.machine()
        machine["cmakeArgs"] = {"engine": ["-DAIR_DEPS_DIR={root}/deps", "-DOTHER=1"]}
        (self.office.dir / "machine.json").write_text(json.dumps(machine), encoding="utf-8")
        source = self.base / "templates" / "native"
        source.mkdir(parents=True)
        (source / "template.json").write_text(json.dumps({
            "cmakeArgs": ["-DAIR_ENGINE_SDK={sdk:{{engine}}}", "-DAIR_ENGINE_SOURCE={source:{{engine}}}"],
            "inheritCmakeArgs": ["-DAIR_DEPS_DIR="], "copyFromEngine": [".clang-format"]}), encoding="utf-8")
        (source / "dot_gitignore").write_text("build/\n", encoding="utf-8")
        with mock.patch.object(scaffold, "TEMPLATES", source.parent):
            self.ok("repo", "new", "seagame", "--path", self.base / "seagame", "--template", "native")
        self.assertEqual((self.base / "seagame" / ".clang-format").read_text(),
                         "BasedOnStyle: LLVM\nColumnLimit: 120\n", "as the engine's integration branch has it")
        self.assertEqual(self.office.machine()["cmakeArgs"]["seagame"],
                         ["-DAIR_ENGINE_SDK={sdk:engine}", "-DAIR_ENGINE_SOURCE={source:engine}",
                          "-DAIR_DEPS_DIR={root}/deps"])

    def test_a_new_game_repository_starts_with_the_crew_in_it(self) -> None:
        path = self.base / "seagame"
        text = self.ok("repo", "new", "seagame", "--path", path, "--title", "Sea Game")
        self.assertIn("repository 'seagame' integrates on crew/main", text)
        self.assertEqual(git("log", "--format=%s", "main", cwd=path), "Start Sea Game from the crew's game template")
        self.assertEqual(git("status", "--porcelain", cwd=path), "")
        self.assertEqual((path / "CLAUDE.md").read_text(), "@AGENTS.md\n")
        self.assertTrue((path / ".gitignore").is_file())
        self.assertFalse((path / "template.json").exists())
        rules = json.loads((path / "crew.json").read_text(encoding="utf-8"))
        self.assertEqual((rules["name"], rules["uses"]), ("seagame", [{"repo": "engine", "lock": "engine.lock.json"}]))
        for name in ("AGENTS.md", "README.md", "scripts/main.luau", "tools/project.py"):
            body = (path / name).read_text(encoding="utf-8")
            self.assertNotIn("{{", body, name)
            self.assertNotIn("\r", body, name)
        self.assertIn("Sea Game", (path / "AGENTS.md").read_text(encoding="utf-8"))
        self.assertIn("exists and is not empty", self.refused("repo", "new", "other", "--path", path))

        # The project's own tools pass on what the template holds, without an engine.
        for command in (["tools/project.py", "design"], ["-m", "unittest", "discover", "-s", "tools/tests"]):
            done = subprocess.run([sys.executable, *command], cwd=path, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(git("status", "--porcelain", cwd=path), "", "and leave nothing behind")

        # A designer's first task in it passes the project's own check, and a broken file does not.
        self.ok("agent", "add", "game1", "--role", "gameplay", "--vendor", "mock")
        self.assertIn("role 'engine' has no work in repository 'seagame'", self.refused(
            "task", "new", "--repo", "seagame", "--role", "engine", "--title", "x", "--paths", "scripts/**",
            "--accept", "y"))
        task = self.new_task(repo="seagame", paths=("design/**",), title="The sea's rules")
        packet = self.ok("next", "--agent", "des", "--repo", "seagame")
        self.assertIn("# Game design", packet, "the team's card serves a repository that has none of its own")
        tree = self.worktree("des", "seagame")
        self.write("design/sea.json", "[1, 2]\n", tree)
        code, text = self.crew("gate", "--agent", "des")
        self.assertEqual(code, 1, text)
        self.assertIn("FAIL design data", text)
        self.assertIn("design/sea.json: the top level must be an object", text)
        # Numbers change what the rules do: the plays run them, on the kit that this office does not have.
        self.write("design/sea.json", '{"schema": 1, "tide": 2}\n', tree)
        code, text = self.crew("gate", "--agent", "des")
        self.assertEqual(code, 1, text)
        self.assertNotIn("FAIL design data", text)
        self.assertRegex(text, r"FAIL plays(.|\n)*ask the integrator for a kit")
        (tree / "design/sea.json").unlink()
        self.write("design/sea.md", "# The sea\n", tree)
        self.assertIn("PASS", self.ok("gate", "--agent", "des"))
        self.deliver("des", task)


@unittest.skipUnless(shutil.which("cmake"), "needs cmake")
class Configuring(CrewCase):
    def test_a_configure_that_failed_is_run_again(self) -> None:
        """A configure that stops halfway leaves its cache: the tree is not configured for that."""
        tree = self.worktree("eng")
        self.write("CMakeLists.txt", "cmake_minimum_required(VERSION 3.20)\nproject(probe NONE)\n"
                   "if(NOT EXISTS \"${CMAKE_SOURCE_DIR}/ready.txt\")\n  message(FATAL_ERROR \"not ready\")\nendif()\n"
                   "add_custom_target(probe_target)\n", tree)
        first = buildtools.configure(self.office, tree, "eng", repo="engine")
        self.assertFalse(first["ok"])
        self.assertTrue((tree / "build" / "CMakeCache.txt").is_file(), "the failed configure left its cache")
        self.write("ready.txt", "x\n", tree)
        second = buildtools.configure(self.office, tree, "eng", repo="engine")
        self.assertTrue(second["ok"], second)
        self.assertNotIn("already configured", second["detail"])
        self.assertIn("probe_target", buildtools.targets_of(tree / "build"))
        self.assertEqual(buildtools.configure(self.office, tree, "eng", repo="engine")["detail"], ["already configured"])

        # Other arguments for this machine: configured again, and a failure forgets what was recorded.
        machine = self.office.machine()
        machine["cmakeArgs"] = {"engine": ["-DPROBE=1"]}
        (self.office.dir / "machine.json").write_text(json.dumps(machine), encoding="utf-8")
        (tree / "ready.txt").unlink()
        self.assertFalse(buildtools.configure(self.office, tree, "eng", repo="engine")["ok"])
        self.write("ready.txt", "x\n", tree)
        self.assertNotIn("already configured", buildtools.configure(self.office, tree, "eng", repo="engine")["detail"])


@unittest.skipUnless(shutil.which("cmake"), "needs cmake")
class PublishingBuilds(CrewCase):
    def test_a_kit_carries_what_its_commit_builds(self) -> None:
        """The integration tree was built, then the branch moved: publishing builds first, so that the kit
        named after the new commit does not carry the old one's programs."""
        tree = self.worktree("integrator")
        program = kit.exe_name("aircli")
        self.write("CMakeLists.txt", "cmake_minimum_required(VERSION 3.20)\nproject(probe NONE)\n"
                   f"set(out \"${{CMAKE_BINARY_DIR}}/apps/aircli/Release/{program}\")\n"
                   "add_custom_command(OUTPUT \"${out}\" DEPENDS \"${CMAKE_SOURCE_DIR}/version.txt\"\n"
                   "    COMMAND ${CMAKE_COMMAND} -E copy \"${CMAKE_SOURCE_DIR}/version.txt\" \"${out}\")\n"
                   "add_custom_target(aircli ALL DEPENDS \"${out}\")\n", tree)
        self.write("version.txt", "one\n", tree)
        git("add", "-A", cwd=tree)
        git("commit", "-q", "-m", "A program", cwd=tree)
        self.assertIn("kit engine/", self.ok("kit", "publish"))
        first = kit.latest(self.office, "engine")
        self.assertEqual((kit.kit_path(self.office, "engine", first["name"]) / "bin/aircli" / program).read_text(), "one\n")

        self.write("version.txt", "two\n", tree)
        git("commit", "-q", "-am", "The program changes", cwd=tree)
        self.ok("kit", "publish")
        second = kit.latest(self.office, "engine")
        self.assertNotEqual(second["commit"], first["commit"])
        self.assertEqual((kit.kit_path(self.office, "engine", second["name"]) / "bin/aircli" / program).read_text(), "two\n")

        # What does not build is not published.
        self.write("CMakeLists.txt", "cmake_minimum_required(VERSION 3.20)\nproject(probe NONE)\n"
                   "message(FATAL_ERROR \"broken\")\n", tree)
        git("commit", "-q", "-am", "Broken", cwd=tree)
        code, text = self.crew("kit", "publish")
        self.assertEqual(code, 1)
        self.assertIn("no kit: engine does not build at its integration head", text)
        self.assertEqual(kit.latest(self.office, "engine")["name"], second["name"])


class Nodes(unittest.TestCase):
    def test_a_build_that_fails_without_an_error_lost_its_nodes(self) -> None:
        """What MSBuild prints inside a sandbox when it is asked for more than one node."""
        lost = ("  1>Checking Build System\n     1>Done Building Project \"game.vcxproj\" (default targets) -- FAILED."
                "\n\nBuild FAILED.\n    0 Warning(s)\n    0 Error(s)\n\nTime Elapsed 00:00:06.48\n")
        self.assertTrue(buildtools.nodes_failed(lost))
        quiet = ("$ cmake --build build --config Release --target game\nMSBuild version 17.14.60+43b635718 for .NET "
                 "Framework\n\n  Checking File Globs\n  1>Checking Build System\n")
        self.assertTrue(buildtools.nodes_failed(quiet), "at the verbosity builds run with it says nothing more")
        for broken in ("Main.cpp(3,1): error C2143: syntax error\n\nBuild FAILED.\n    0 Warning(s)\n    1 Error(s)\n",
                       "LINK : fatal error LNK1104: cannot open file 'air_core.lib'\n",
                       "MSBUILD : error MSB1009: Project file does not exist.\n"):
            self.assertFalse(buildtools.nodes_failed(broken), broken)


class MachineSettings(CrewCase):
    def test_settings_are_shown_and_changed(self) -> None:
        self.assertIn('"buildSlots": 2', self.ok("machine"))
        text = self.ok("machine", "--build-slots", "3", "--repo", "engine", "--add-cmake-arg=-DAIR_DEPS_DIR=D:/deps",
                       "--add-cmake-arg=-DAIR_NRD_DIR=D:/nrd")
        self.assertIn("each worktree configures again at its next build", text)
        self.ok("machine", "--repo", "engine", "--add-cmake-arg=-DAIR_DEPS_DIR=E:/deps")
        machine = self.office.machine()
        self.assertEqual(machine["buildSlots"], 3)
        self.assertEqual(machine["cmakeArgs"]["engine"], ["-DAIR_NRD_DIR=D:/nrd", "-DAIR_DEPS_DIR=E:/deps"],
                         "the same variable again replaces its value")
        self.assertIn("this needs director or integrator", self.refused("machine", "--build-slots", "9", "--agent", "eng"))


def access(folder: Path) -> list[str]:
    """Who may do what in a folder. A folder made for its owner alone is not as open as a plain one beside it."""
    listing = subprocess.run(["icacls", str(folder)], capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in listing.replace(str(folder), "").splitlines()[:-2] if line.strip()]


class Installed(CrewCase):
    @unittest.skipUnless(os.name == "nt", "access control lists")
    def test_the_tools_can_be_read_by_whoever_reads_the_office(self) -> None:
        """A sandboxed agent runs with fewer rights than its user: a folder made for its owner alone (as the
        temporary-file module makes them) would be closed to it."""
        self.ok("install")
        folder = self.office.dir / "bin"
        self.assertTrue((folder / "crew.py").is_file())
        plain = self.office.dir / "plain"
        plain.mkdir()
        self.assertEqual(access(folder), access(plain), "the folder has its parent's permissions")

    def test_the_office_is_never_without_tools(self) -> None:
        """2026-12-22: Windows refused once to rename the folder that had just been written, as it does while a
        scanner reads a file in it. The old tools had been moved away by then."""
        self.ok("install")
        tools = self.office.dir / "bin"
        rename, refusals = Path.rename, [2]

        def refused(path: Path, target: Path):
            if path.name.startswith("bin.new.") and refusals[0]:
                refusals[0] -= 1
                raise PermissionError(5, "Access is denied")
            return rename(path, target)

        with mock.patch.object(Path, "rename", refused), mock.patch.object(store.time, "sleep"):
            (tools / "VERSION").write_text("old\n", encoding="utf-8")
            gitops.install_tools(self.office)
            self.assertNotIn("old", (tools / "VERSION").read_text(encoding="utf-8"), "refused for a moment")
            (tools / "VERSION").write_text("old\n", encoding="utf-8")
            refusals[0] = 10 ** 6
            with self.assertRaisesRegex(CrewError, "the installed ones stay"):
                gitops.install_tools(self.office)
        self.assertIn("old", (tools / "VERSION").read_text(encoding="utf-8"), "refused for good")
        self.assertTrue((tools / "crew.py").is_file())
        self.assertEqual([path.name for path in self.office.dir.glob("bin.*")], [])


class Files(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = store.new_folder("crewtest-files-")
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_a_byte_order_mark_is_not_part_of_what_a_file_says(self) -> None:
        """Some shells put one before whatever they write: a report, a plan."""
        plan = self.folder / "plan.json"
        plan.write_bytes(b"\xef\xbb\xbf" + b'{"tasks": []}')
        self.assertEqual(store.read_json(plan), {"tasks": []})
        report = self.folder / "report.md"
        report.write_bytes(b"\xef\xbb\xbfA1: met - it runs\n")
        self.assertEqual(store.read_text(report), "A1: met - it runs\n")

    @unittest.skipUnless(os.name == "nt", "access control lists")
    def test_a_temporary_folder_is_open_to_whoever_its_parent_is_open_to(self) -> None:
        plain = self.folder.with_name(self.folder.name + "-plain")
        plain.mkdir()
        self.addCleanup(shutil.rmtree, plain, True)
        for folder in (self.folder, content_harness.new_folder("contenttest-files-")):
            self.addCleanup(shutil.rmtree, folder, True)
            self.assertEqual(access(folder), access(plain), "the folder has its parent's permissions")
        (self.folder / "inner").mkdir()


class ContentInACrew(CrewCase):
    COPIED = ("crew", "content", "air.py")

    def test_a_batch_is_delivered_with_the_manifest_that_proves_it(self) -> None:
        self.ok("repo", "new", "seagame", "--path", self.base / "seagame")
        self.ok("agent", "add", "mdl", "--role", "art-model", "--vendor", "mock")
        task = self.new_task(repo="seagame", role="art-model", title="Rocks of the shore",
                             paths=("content/specs/models/**",))
        packet = self.ok("next", "--agent", "mdl", "--repo", "seagame")
        head = git("rev-parse", "crew/main", cwd=self.repo)
        tools = self.root / "src" / "engine" / head[:12] / "tools"
        self.assertIn(f"tools of engine: {tools.as_posix()} ", packet)
        self.assertIn("# Models", packet)

        tree = self.worktree("mdl", "seagame")
        spec = {"schema": 1, "kind": "model", "rulebook": "content/rulebooks/model.json", "class": "prop.small",
                "builder": {"run": ["{py}", "{content}/generators/rock.py", "{item}", "{out}"],
                            "sources": ["{content}/generators/rock.py"]},
                "generate": [{"id": "shore_rock_{index:02d}", "count": 5, "seed": 9, "params": {"size": [0.2, 0.8]}}]}
        self.write("content/specs/models/shore.spec.json", json.dumps(spec, indent=2) + "\n", tree)
        code, text = self.crew("gate", "--agent", "mdl")
        self.assertEqual(code, 1, text)
        self.assertIn("FAIL content manifests", text)
        self.assertIn("content/specs/models/shore.spec.json: no manifest", text)

        built = subprocess.run([sys.executable, str(tools / "air.py"), "content", "build",
                                "content/specs/models/shore.spec.json"], cwd=tree, capture_output=True, text=True)
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        self.assertIn("5 ok, 0 failed", built.stdout)
        self.assertIn("PASS", self.ok("gate", "--agent", "mdl"))
        self.deliver("mdl", task)
        self.assertEqual(git("show", "--name-only", "--format=", "task/" + task, cwd=tree).splitlines(),
                         ["content/specs/models/shore.manifest.json", "content/specs/models/shore.spec.json"],
                         "the spec and its proof are committed; the meshes stay in the cache")
        self.assertTrue((tree / "content/.cache/shore/shore_rock_00/out/shore_rock_00.glb").is_file())

        # A project rule that the batch breaks stops the next delivery that touches the content.
        self.ok("next", "--agent", "rev", "--repo", "seagame")
        self.review("rev", task)
        self.ok("merge", task)
        rules = self.new_task(repo="seagame", role="tools", title="Smaller props",
                              paths=("content/rulebooks/**",))
        self.ok("next", "--agent", "tool", "--repo", "seagame")
        self.write("content/rulebooks/model.json", json.dumps(
            {"extends": "model", "classes": {"prop.small": {"maxTriangles": 100}}}), self.worktree("tool", "seagame"))
        code, text = self.crew("gate", "--agent", "tool")
        self.assertEqual(code, 1, text)
        self.assertIn("shore_rock_00: its spec, rules or builder changed since the manifest was written", text)
        self.assertEqual(self.task(rules)["status"], "doing")


if __name__ == "__main__":
    unittest.main()
