"""Where the crew's work runs on a processor with fast and efficient cores, and how fast."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crew import buildtools, cores  # noqa: E402
from crewtest import CrewCase  # noqa: E402

# What a process may use, its priority class, and whether it is to run at full speed; then the same of one it starts.
LOOK = """import ctypes, struct, subprocess, sys, time
time.sleep(0.5)  # whoever started it is told of it, and says how it runs
sys.path.insert(0, sys.argv[1])
from crew import cores
kernel, state = cores._kernel(), ctypes.create_string_buffer(struct.pack("<3I", 1, 0, 0))
kernel.GetPriorityClass.argtypes = [ctypes.c_void_p]
kernel.GetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
kernel.GetProcessInformation(kernel.GetCurrentProcess(), 4, state, 12)
full = struct.unpack("<3I", state.raw[:12]) == (1, 1, 0)
print(cores.masks()[0], kernel.GetPriorityClass(kernel.GetCurrentProcess()), "full" if full else "-", flush=True)
if sys.argv[3:]:
    subprocess.run([sys.executable, "-c", sys.argv[2], *sys.argv[1:3]])
"""
# A crew command on a machine whose first processor alone is fast: what it starts, and what it times.
COMMAND = """import sys
sys.path.insert(0, sys.argv[1])
from crew import cores, locks, processes
cores.table = lambda: [(0, 0, 1)] + [(0, index, 0) for index in range(1, 8)]
print(cores.settle(sys.argv[2]), cores.count(), flush=True)
look = [sys.executable, "-c", sys.argv[3], sys.argv[1], sys.argv[3], "and one more"]
processes.Command(look).wait()
processes.Command(look, heavy=True).wait()
cores.COMPILERS = {"python"}
processes.Command(look).wait()
locks.run_free(look, None, 60)
"""
# A session: a command of its own runs and ends, and then it starts a program by itself.
SESSION = """import subprocess, sys
sys.path.insert(0, sys.argv[1])
from crew import processes
processes.Command([sys.executable, "-c", "pass"]).wait()
subprocess.run([sys.executable, "-c", sys.argv[2], *sys.argv[1:3]])
"""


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
        self.refused("machine", "--cores", "all", "--agent", "des")

    @unittest.skipUnless(os.name == "nt", "the kinds of cores are asked of Windows")
    def test_cores_of_two_kinds_are_told_from_cores_that_are_all_alike(self) -> None:
        with mock.patch.object(cores, "fast_mask", return_value=0b0011):
            self.assertIn("as the system places it", cores.describe("all"))
            self.assertIn("at full speed on all", cores.describe())
        with mock.patch.object(cores, "fast_mask", return_value=0):
            self.assertIn("all alike", cores.describe("all"))

    @unittest.skipUnless(os.name == "nt" and cores.masks()[1].bit_count() > 1, "Windows, and several processors")
    def test_its_work_runs_on_every_core_at_full_speed(self) -> None:
        """2026-12-22: the efficient cores were full, the fast ones idle, and a test of 12 s took 94. 2026-12-25: on
        all cores 24 programs did 1.6 times as much as on the fast ones, where each was told to run at full speed; and
        with ninja itself below the normal priority a build took seconds to start each of its compilers."""
        tools = str(Path(__file__).resolve().parents[1])
        every, below, normal = cores.masks()[1], cores.BELOW_NORMAL, cores.NORMAL

        def lines(choice: str) -> list[str]:
            done = subprocess.run([sys.executable, "-c", COMMAND, tools, choice, LOOK], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            return done.stdout.splitlines()

        starter, computes, timed = ([f"{every} {priority} full"] * 2 for priority in (normal, below, normal))
        self.assertEqual(lines(cores.FAST),
                         [f"True {every.bit_count()}", *starter, *computes, *computes, *timed])
        left = lines(cores.ALL)
        self.assertEqual((left[0].split()[0], left[-2:]), ("False", timed))

    @unittest.skipUnless(os.name == "nt" and cores.masks()[1].bit_count() > 1, "Windows, and several processors")
    def test_it_does_so_also_after_a_command_inside_it_has_ended(self) -> None:
        """By its documentation Windows might take the inner one's end for that of all. It does not (2026-12-25)."""
        tools = str(Path(__file__).resolve().parents[1])
        start = COMMAND.split("look = ")[0] + (
            "with processes.Command([sys.executable, '-c', sys.argv[4], sys.argv[1], sys.argv[3]]) as session:\n"
            "    session.wait()\n")
        done = subprocess.run([sys.executable, "-c", start, tools, cores.FAST, LOOK, SESSION], capture_output=True,
                              text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines()[1:], [f"{cores.masks()[1]} {cores.NORMAL} full"])


if __name__ == "__main__":
    unittest.main()
