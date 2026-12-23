"""Where the crew's work runs on a processor with fast and efficient cores."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crew import buildtools, cores  # noqa: E402
from crewtest import CrewCase  # noqa: E402

# What a process may use, and its priority class.
LOOK = ("import ctypes, sys, time; time.sleep(0.3); sys.path.insert(0, sys.argv[1]); from crew import cores; "
        "kernel = cores._kernel(); kernel.GetPriorityClass.argtypes = [ctypes.c_void_p]; "
        "print(cores.masks()[0], kernel.GetPriorityClass(kernel.GetCurrentProcess()), flush=True)")
# A crew command on a machine whose first processor alone is fast: what it starts, and what it times.
COMMAND = ("import subprocess, sys; sys.path.insert(0, sys.argv[1]); from crew import cores, locks; "
           "cores.table = lambda: [(0, 0, 1)] + [(0, index, 0) for index in range(1, 8)]; "
           "print(cores.settle(sys.argv[2]), cores.count(), flush=True); look = [sys.executable, '-c', sys.argv[3], "
           "sys.argv[1]]; subprocess.run(look); locks.run_free(look, None, 60)")


class Choice(unittest.TestCase):
    def test_the_fast_cores_are_those_of_the_highest_class(self) -> None:
        self.assertEqual(cores.fast_mask([(0, 0, 1), (0, 1, 1), (0, 2, 0), (0, 3, 0)]), 0b0011)
        self.assertEqual(cores.fast_mask([(0, 0, 0), (0, 1, 1), (0, 2, 2), (0, 3, 2)]), 0b1100)

    def test_there_is_nothing_to_choose_where_all_are_alike_or_one_mask_does_not_hold_them(self) -> None:
        self.assertEqual(cores.fast_mask([(0, 0, 0), (0, 1, 0)]), 0)
        self.assertEqual(cores.fast_mask([(0, 0, 1), (1, 0, 0)]), 0)
        self.assertEqual(cores.fast_mask([]), 0)


class Applied(CrewCase):
    def test_a_build_gets_its_share_of_the_cores_it_may_use(self) -> None:
        with mock.patch.object(cores, "count", return_value=16):
            self.assertEqual(buildtools.slot_jobs(self.office), (2, 8))

    def test_the_machine_says_where_the_work_runs(self) -> None:
        self.ok("machine", "--cores", "all")
        self.assertEqual(self.office.machine()["cores"], "all")
        self.assertIn("as the system places it", cores.describe("all"))
        self.refused("machine", "--cores", "all", "--agent", "des")

    @unittest.skipUnless(os.name == "nt" and cores.masks()[1].bit_count() > 1, "Windows, and several processors")
    def test_what_a_command_starts_inherits_them_and_what_it_times_gets_the_machine(self) -> None:
        """2026-12-22: the efficient cores were full, the fast ones idle, and a test of 12 s took 94."""
        tools = str(Path(__file__).resolve().parents[1])
        every = cores.masks()[1]

        def lines(choice: str) -> list[str]:
            done = subprocess.run([sys.executable, "-c", COMMAND, tools, choice, LOOK], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            return done.stdout.splitlines()

        settled, started, timed = lines(cores.FAST)
        self.assertEqual((settled, started, timed), ("True 1", f"1 {0x4000}", f"{every} {0x20}"))
        self.assertEqual(lines(cores.ALL)[0].split()[0], "False")


if __name__ == "__main__":
    unittest.main()
