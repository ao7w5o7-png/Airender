"""How `air.py test` spreads tests over processes and what it makes of failures and crashes, with a test program made
of Python: no build needed."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import air
import test_runner

# Speaks the protocol of tests/TestMain.cpp. `crash` ends the process, `fail` fails, `folder` leaves a file with a
# fixed name in the temporary folder and fails when it finds one.
PROGRAM = '''
import os, sys, tempfile, time
names = ["a_passes", "b_fails", "c_crashes", "d_passes", "e_folder", "f_folder"]
if sys.argv[1:] == ["--list"]:
    print("\\n".join(names))
    sys.exit(0)
assert sys.argv[1] == "--exact"
bad = 0
for name in sys.argv[2:]:
    print(f"[ RUN  ] {name}", flush=True)
    ok = True
    if "fails" in name:
        print("  file.cpp:1: EXPECT failed: x", flush=True)
        ok = False
    if "crashes" in name:
        print("about to crash", flush=True)
        os._exit(77)
    if "folder" in name:
        file = os.path.join(tempfile.gettempdir(), "fixed_name")
        ok = not os.path.exists(file)
        open(file, "w").close()
    print(f"[ {' OK ' if ok else 'FAIL'} ] {name}", flush=True)
    bad += not ok
sys.exit(1 if bad else 0)
'''


class Batches(unittest.TestCase):
    def test_long_tests_run_alone_and_first(self) -> None:
        queue = test_runner.batches(["a", "b", "long", "c"], {"long": 60.0, "a": 0.1, "b": 0.2})
        self.assertEqual(list(queue), [["long"], ["c", "b", "a"]])

    def test_a_batch_is_bounded(self) -> None:
        queue = test_runner.batches([f"t{i}" for i in range(100)], {f"t{i}": 0.0 for i in range(100)})
        self.assertEqual([len(batch) for batch in queue], [40, 40, 20])
        queue = test_runner.batches([f"t{i}" for i in range(6)], {f"t{i}": 4.0 for i in range(6)})
        self.assertEqual([len(batch) for batch in queue], [2, 2, 2])


class Programs(unittest.TestCase):
    def run_program(self, test_filter: str | None, seconds: str = "{}", text: str = PROGRAM) -> test_runner.Run | str:
        with air.scratch_folder() as folder:
            program = Path(folder) / "program.py"
            program.write_text(text, encoding="utf-8")
            (Path(folder) / "program.times.json").write_text(seconds, encoding="utf-8")
            run = test_runner.run_program(program, test_filter, 2, air.scratch_folder, Path(folder),
                                          prefix=[sys.executable])
            self.times = (Path(folder) / "program.times.json").read_text(encoding="utf-8")
            return run

    def test_a_crash_costs_its_own_result_only(self) -> None:
        run = self.run_program("s")  # one batch: a_passes b_fails c_crashes d_passes
        self.assertEqual(sorted(run.passed), ["a_passes", "d_passes"])
        self.assertEqual(sorted(run.failed), ["b_fails", "c_crashes"])
        self.assertIn("EXPECT failed: x", run.failed["b_fails"][0])
        self.assertEqual(run.failed["c_crashes"][0], "about to crash")
        self.assertIn("ended with 77", run.failed["c_crashes"][1])

    def test_each_process_has_a_temporary_folder_of_its_own(self) -> None:
        alone = '{"e_folder": 9, "f_folder": 9}'
        self.assertEqual(sorted(self.run_program("folder", alone).passed), ["e_folder", "f_folder"])
        self.assertIn('"e_folder"', self.times)
        self.assertEqual(list(self.run_program("folder").failed), ["f_folder"], "one process, one folder")

    def test_an_interrupt_does_not_wait_for_a_test_that_hangs(self) -> None:
        def interrupt(text: str) -> None:
            raise KeyboardInterrupt

        with air.scratch_folder() as folder, mock.patch.object(test_runner, "SAY_EVERY", 1.0):
            program = Path(folder) / "program.py"
            program.write_text(PROGRAM.replace('    ok = True\n', '    ok = True; time.sleep(60)\n'),
                               encoding="utf-8")
            began = time.monotonic()
            with self.assertRaises(KeyboardInterrupt):
                test_runner.run_program(program, None, 2, air.scratch_folder, Path(folder), prefix=[sys.executable],
                                        note=interrupt)
            self.assertLess(time.monotonic() - began, 30)

    def instead_of_crashing(self, what: str, idle: int = 8, **limits: float) -> test_runner.Run:
        """A run in which `c_crashes` does `what` and then passes, on a machine with so many idle cores."""
        with mock.patch.multiple(test_runner, LOOK_EVERY=0.1, idle_cores=lambda cores: idle, **limits):
            return self.run_program("s", '{"c_crashes": 0.05}', PROGRAM.replace("os._exit(77)", what))

    def test_a_race_is_a_failure_of_the_test_that_met_it(self) -> None:
        """ThreadSanitizer reports it and goes on. 2026-12-23: the batch's last test was named, and the report lost."""
        report = ["WARNING: ThreadSanitizer: data race (pid=1)", "  Write of size 8 at 0x1 by thread T2:",
                  "    #0 Pipe::Run() Pipe.cpp:12", "SUMMARY: ThreadSanitizer: data race Pipe.cpp:12 in Pipe::Run()"]
        text = PROGRAM.replace("os._exit(77)", f"print({chr(10).join(report)!r}, flush=True)")
        run = self.run_program("s", text=text.replace("sys.exit(1 if bad else 0)", "sys.exit(66)"))
        self.assertEqual((sorted(run.passed), sorted(run.failed)), (["a_passes", "d_passes"], ["b_fails", "c_crashes"]))
        self.assertEqual(run.failed["c_crashes"], [report[-1], *report[1:-1]])

    def test_each_race_of_a_test_is_told_once_and_without_what_nobody_reads(self) -> None:
        """2026-12-26: a test met two races, and CI showed one of them, half of it addresses."""
        def report(where: str, *frames: str) -> list[str]:
            return ["==================", "WARNING: ThreadSanitizer: data race (pid=7)", "  Read of size 8 at 0x72 by thread T1:",
                    *frames, "", "  Thread T1 (tid=9, running) created by main thread at:", "    #0 pthread_create x.cpp:1", "",
                    f"SUMMARY: ThreadSanitizer: data race /home/runner/work/a/a/src/{where}", "=================="]

        first = report("Pipe.cpp:12 in Pipe::Run()",
                       "    #0 std::vector<int>::size() const /usr/include/c++/13/bits/stl_vector.h:993 (air_tests+0x1)",
                       "    #1 Pipe::Run() /home/runner/work/a/a/src/Pipe.cpp:12 (air_tests+0x86a8b2) (BuildId: 92eb)")
        second = report("Jobs.cpp:3 in Drop", *[f"    #{at} Drop /home/x/src/Jobs.cpp:{at} (air_tests+0x2)" for at in range(20)])
        told = test_runner.race([*first, "a line of the test", *second, *first])
        self.assertEqual(told[:3], ["SUMMARY: ThreadSanitizer: data race src/Pipe.cpp:12 in Pipe::Run()",
                                    "  Read of size 8 at 0x72 by thread T1:", "    #1 Pipe::Run() src/Pipe.cpp:12"])
        self.assertEqual(told[3:6], ["SUMMARY: ThreadSanitizer: data race src/Jobs.cpp:3 in Drop",
                                     "  Read of size 8 at 0x72 by thread T1:", "    #0 Drop src/Jobs.cpp:0"])
        self.assertEqual(len(told), 5 + test_runner.RACE_FRAMES)
        self.assertEqual(test_runner.race(first[1:5]), [first[1], *told[1:3]], "the program ended within the report")
        locks = ["WARNING: ThreadSanitizer: lock-order-inversion (pid=7)", "  Mutex M1 acquired here while holding mutex M0:",
                 "    #0 A() /home/x/src/A.cpp:1 (air_tests+0x2)", "  Mutex M0 (0x72) created at:", "    #0 B() b.cpp:1"]
        self.assertEqual(test_runner.race(locks), [*locks[:2], "    #0 A() src/A.cpp:1"])
        self.assertIsNone(test_runner.race(["a line of the test"]))

    def test_a_test_that_hangs_is_stopped_and_named(self) -> None:
        run = self.instead_of_crashing("time.sleep(60)", STOP_AFTER_SECONDS=2.0)
        self.assertRegex(run.failed["c_crashes"][-1], r"^stopped after \d s$")
        self.assertEqual((sorted(run.passed), sorted(run.failed)), (["a_passes", "d_passes"], ["b_fails", "c_crashes"]))
        self.assertIn('"c_crashes": 0.05', self.times, "how long it hung is not what it takes")

    @unittest.skipUnless(sys.platform == "win32", "a job counts the processor time")
    def test_one_that_stands_still_does_not_get_the_hour(self) -> None:
        """2026-12-25: a test that waited for ever, at no load, held up the 800 others of its suite (ENG-31)."""
        run = self.instead_of_crashing("time.sleep(60)", STILL_SECONDS=1.5)
        self.assertRegex(run.failed["c_crashes"][-1], r"^stopped after \d s: no processor time used for \d s$")
        run = self.instead_of_crashing("while time.process_time() < 3: pass", STILL_SECONDS=1.5)
        self.assertEqual(sorted(run.passed), ["a_passes", "c_crashes", "d_passes"], "slow is not still")
        run = self.instead_of_crashing("time.sleep(4)", idle=1, STILL_SECONDS=1.5)
        self.assertEqual(sorted(run.passed), ["a_passes", "c_crashes", "d_passes"],
                         "2026-12-25: sound tests were stopped that got no processor while other programs took them all")

    def test_a_process_that_hangs_at_its_end_is_no_success(self) -> None:
        """Windows ends a stopped one with 1, as one ends itself in which a test failed."""
        with mock.patch.multiple(test_runner, LOOK_EVERY=0.1, STOP_AFTER_SECONDS=2.0):
            run = self.run_program("d_passes", text=PROGRAM.replace("sys.exit(1 if bad", "time.sleep(60); sys.exit(1 if bad"))
        self.assertRegex(run.failed["d_passes"][-1], r"^stopped after \d s$")

    def test_the_times_of_all_trees_come_together(self) -> None:
        with air.scratch_folder() as folder:
            file = Path(folder) / "new" / "times.json"
            for known, took in (("same", 2.0), ("quicker", 1.0), ("grown", 9.0), ("other", 3.0), ("instant", 0.0)):
                file.parent.mkdir(exist_ok=True)
                run = test_runner.Run({})
                run.result(known, None, took)
                test_runner.keep_times(file, run)
            run = test_runner.Run({})
            for name, took in (("same", 2.0), ("quicker", 0.5), ("grown", 60.0), ("first", 4.0), ("instant", 5.0)):
                run.result(name, None, took)
            run.result("failed", ["why"], 7.0)
            test_runner.keep_times(file, run)
            known = {"same": 2.0, "quicker": 0.5, "grown": 60.0, "other": 3.0, "first": 4.0, "instant": 5.0}
            self.assertEqual(test_runner.read_times(file), known)
            run = test_runner.Run({})
            for name, took in (("same", 6.0), ("quicker", 1.6), ("grown", 700.0), ("other", 2.9), ("first", 9.0)):
                run.result(name, None, took)
            test_runner.keep_times(file, run)
            self.assertEqual(test_runner.read_times(file), {**known, "other": 2.9}, "on a busy machine none has grown")
            self.assertEqual([path.name for path in file.parent.iterdir()], ["times.json"])
            self.assertEqual(test_runner.read_times(Path(folder) / "none.json"), {})

    def test_a_choice_of_the_tests_is_told_apart_from_all(self) -> None:
        with air.scratch_folder() as folder:
            program = Path(folder) / "program.py"
            program.write_text(PROGRAM, encoding="utf-8")
            times = Path(folder) / "elsewhere.json"
            times.write_text('{"a_passes": 3.0}', encoding="utf-8")
            asked = []
            run = test_runner.run_program(program, None, 2, air.scratch_folder, Path(folder), prefix=[sys.executable],
                                          choose=lambda *what: asked.append(what) or ["d_passes"], times=times)
            self.assertEqual((run.passed, run.listed), (["d_passes"], 6))
            self.assertEqual((len(asked[0][0]), asked[0][1]), (6, {"a_passes": 3.0}))
            self.assertEqual(sorted(test_runner.read_times(times)), ["a_passes", "d_passes"])

    def test_a_filter_without_a_match_runs_nothing(self) -> None:
        run = self.run_program("nowhere")
        self.assertEqual((run.passed, run.failed), ([], {}))

    def test_a_program_that_cannot_list_its_tests_says_so(self) -> None:
        with air.scratch_folder() as folder:
            program = Path(folder) / "broken.py"
            program.write_text("import sys; print('no such library'); sys.exit(3)", encoding="utf-8")
            found = test_runner.run_program(program, None, 1, air.scratch_folder, Path(folder),
                                            prefix=[sys.executable])
        self.assertIn("ended with 3: no such library", found)


class Annotations(unittest.TestCase):
    def test_a_python_test_is_named_with_the_reason_it_failed_for(self) -> None:
        """Whoever cannot sign in where CI runs sees the annotation alone."""
        lines = ["[ FAIL ] test_x.py", "F.E", "=" * 70, "FAIL: test_open (test_x.Files.test_open)", "-" * 70,
                 "Traceback (most recent call last):", *["  a frame"] * 30, "AssertionError: 1 != 0 : no identity", "",
                 "=" * 70, "ERROR: test_shut (test_x.Files.test_shut)", "-" * 70, "Traceback (most recent call last):",
                 *["  a frame"] * 30, "json.decoder.JSONDecodeError: Expecting value", "", *["the end"] * 20]
        said = io.StringIO()
        with mock.patch.dict(os.environ, GITHUB_ACTIONS="true"), contextlib.redirect_stdout(said):
            air.annotate("test tools", lines)
        for line in ("FAIL: test_open", "AssertionError: 1 != 0 : no identity", "ERROR: test_shut", "JSONDecodeError"):
            self.assertIn(line, said.getvalue())

    def test_a_race_that_many_tests_met_is_told_in_full_once(self) -> None:
        race = ["SUMMARY: ThreadSanitizer: data race src/a.cpp:1 in A()", *[f"    #{at} A() src/a.cpp:{at}" for at in range(24)]]
        said = io.StringIO()
        with mock.patch.dict(os.environ, GITHUB_ACTIONS="true"), contextlib.redirect_stdout(said):
            air.annotate("test engine", [*["[ FAIL ] one", *race] * 3, *["the end"] * 20])
        self.assertEqual([said.getvalue().count(line) for line in (race[0], race[1], race[-5])], [3, 1, 1])
        self.assertEqual(said.getvalue().count("::error title="), 1)
        with mock.patch.dict(os.environ, GITHUB_ACTIONS="true"), contextlib.redirect_stdout(said):
            air.annotate("test engine", [f"a.cpp:{at}: EXPECT failed: {'x' * 90}" for at in range(300)])
        self.assertEqual(said.getvalue().count("::error title="), 1 + air.ANNOTATIONS)


class PythonFiles(unittest.TestCase):
    def test_files_run_apart_and_a_filter_may_leave_one_without_tests(self) -> None:
        body = "import unittest, shared\nclass T(unittest.TestCase):\n    def test_{0}(self): self.assertTrue({1})\n"
        with air.scratch_folder() as folder:
            files = []
            (Path(folder) / "shared.py").write_text("", encoding="utf-8")
            for name, holds in (("good", True), ("bad", False)):
                files.append(Path(folder) / f"test_{name}.py")
                files[-1].write_text(body.format(name, holds), encoding="utf-8")
            found = test_runner.run_python(files, None, 2, air.scratch_folder, Path(folder))
            self.assertEqual({name: entry[:2] for name, entry in found.items()},
                             {"test_good.py": (1, True), "test_bad.py": (1, False)})
            found = test_runner.run_python(files, "good", 2, air.scratch_folder, Path(folder))
            self.assertEqual({name: entry[:2] for name, entry in found.items()},
                             {"test_good.py": (1, True), "test_bad.py": (0, True)})

    def test_a_long_file_runs_in_parts_and_each_test_once(self) -> None:
        body = ("import unittest\nfrom pathlib import Path\nclass T(unittest.TestCase):\n" + "".join(
            f"    def test_{number}(self): Path(__file__).with_name('ran-{number}').touch(exist_ok=False)\n"
            for number in range(7)) + "    def test_wrong(self): self.fail('this one')\n")
        with air.scratch_folder() as folder, mock.patch.object(test_runner, "PART_BYTES", len(body) // 3):
            file = Path(folder) / "test_long.py"
            file.write_text(body, encoding="utf-8")
            with mock.patch.object(test_runner, "Command", side_effect=test_runner.Command) as started:
                count, passed, output = test_runner.run_python([file], None, 4, air.scratch_folder,
                                                               Path(folder))["test_long.py"]
            self.assertEqual((count, passed, started.call_count), (8, False, 4))
            self.assertEqual(len(list(Path(folder).glob("ran-*"))), 7)
            self.assertIn("AssertionError: this one", output)


if __name__ == "__main__":
    unittest.main()
