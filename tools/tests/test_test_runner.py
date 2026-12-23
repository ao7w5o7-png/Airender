"""How `air.py test` spreads tests over processes and what it makes of failures and crashes, with a test program made
of Python: no build needed."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import air
import test_runner

# Speaks the protocol of tests/TestMain.cpp. `crash` ends the process, `fail` fails, `folder` leaves a file with a
# fixed name in the temporary folder and fails when it finds one.
PROGRAM = '''
import os, sys, tempfile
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
    def run_program(self, test_filter: str | None, seconds: str = "{}") -> test_runner.Run | str:
        with air.scratch_folder() as folder:
            program = Path(folder) / "program.py"
            program.write_text(PROGRAM, encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
