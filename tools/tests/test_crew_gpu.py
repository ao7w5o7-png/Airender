"""Whose turn it is at the GPU, and what others are told of it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from crewtest import CrewCase, remove_tree

from crew import gpu_queue, locks, store  # noqa: E402
from crew.store import FileLock  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]
# Waits for the card as `crew gpu` does, and writes its name when it has had it.
WAITER = """import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from crew import gpu_queue
from crew.store import FileLock
folder, name = Path(sys.argv[2]), sys.argv[3]
lock = FileLock(folder / "gpu.lock")
with gpu_queue.place(folder, name, "render") as before:
    print("in line", flush=True)
    assert gpu_queue.wait_for(lock, before, 60)
with open(folder / "order.txt", "a") as order:
    order.write(name + "\\n")
lock.release()
"""


class Line(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = store.new_folder("crewgpu-")
        self.addCleanup(remove_tree, self.folder)

    def log(self, *jobs: tuple[str, int, float]) -> None:
        """(who, seconds at the card, minutes since it ended)"""
        lines = [f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(time.time() - ago * 60))}+08:00 {name} "
                 f"waited 3s ran {seconds}s: aircli.exe render" for name, seconds, ago in jobs]
        (self.folder / "gpu.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def place(self, name: str):
        time.sleep(0.02)  # more than a step of the clock: two that come in the same one have no order
        entered = gpu_queue.place(self.folder, name, "render")
        before = entered.__enter__()
        self.addCleanup(entered.__exit__, None, None, None)
        return before

    def names(self) -> list[str]:
        return [ticket.name for ticket in gpu_queue.line(self.folder)]

    def wait_in_line(self, name: str) -> subprocess.Popen:
        waiter = subprocess.Popen([sys.executable, "-c", WAITER, str(TOOLS), str(self.folder), name],
                                  stdout=subprocess.PIPE, text=True)
        self.addCleanup(waiter.stdout.close)
        self.addCleanup(waiter.wait)
        self.addCleanup(waiter.kill)
        self.assertEqual(waiter.stdout.readline().strip(), "in line")
        return waiter

    def test_who_came_first_goes_first(self) -> None:
        first, second = self.place("a@1"), self.place("b@2")
        self.assertEqual(self.names(), ["a@1", "b@2"])
        self.assertEqual((first(), [ticket.name for ticket in second()]), ([], ["a@1"]))

    def test_who_had_the_card_lets_others_before_it(self) -> None:
        """A session's use counts in all its checkouts, and only for a while."""
        self.log(("water@1", 400, 20), ("clouds@1", 200, 1), ("forest@2", 30, 1), ("old@3", 900, 45), ("eng", 50, 2))
        for name in ("water@1", "forest@2", "old@3", "eng"):
            self.place(name)
        self.assertEqual(self.names(), ["old@3", "forest@2", "eng", "water@1"])
        self.assertEqual(gpu_queue.used(self.folder / "gpu.log", time.time()), {"1": 600, "2": 30, "eng": 50})

    def test_nobody_waits_for_ever(self) -> None:
        """Ten minutes at the card count like ten minutes of coming later."""
        self.log(("films@1", 600, 1))
        with mock.patch.object(time, "time", return_value=time.time() - 700):
            self.place("films@1")
        self.place("picture@2")
        self.assertEqual(self.names(), ["films@1", "picture@2"])

    def test_the_ticket_of_a_program_that_was_killed_does_not_count(self) -> None:
        lock = FileLock(self.folder / "gpu.lock")
        self.assertTrue(lock.acquire(0))
        killed = self.wait_in_line("killed@1")
        self.place("alive@2")
        self.assertEqual(self.names(), ["killed@1", "alive@2"])
        killed.kill()
        killed.wait()
        lock.release()
        with mock.patch.object(gpu_queue, "YOUNG", 0.0):
            self.assertEqual(self.names(), ["alive@2"])
        self.assertEqual(len(list((self.folder / "queue").iterdir())), 1)

    def test_several_programs_take_their_turns(self) -> None:
        self.log(("a@1", 500, 1), ("b@2", 100, 1))
        lock = FileLock(self.folder / "gpu.lock")
        self.assertTrue(lock.acquire(0))
        waiters = [self.wait_in_line(name) for name in ("a@1", "b@2", "c@3")]
        lock.release()
        for waiter in waiters:
            self.assertEqual(waiter.wait(30), 0)
        self.assertEqual((self.folder / "order.txt").read_text().split(), ["c@3", "b@2", "a@1"])
        self.assertEqual(list((self.folder / "queue").iterdir()), [])

    def test_one_who_does_not_take_a_free_card_is_passed_over(self) -> None:
        self.place("asleep@1")
        before, lock = self.place("awake@2"), FileLock(self.folder / "gpu.lock")
        self.assertFalse(gpu_queue.wait_for(lock, before, 0))
        with mock.patch.object(gpu_queue, "LATER", 0.01):
            self.assertTrue(gpu_queue.wait_for(lock, before, 10))
        lock.release()


class Command(CrewCase):
    def test_a_session_is_named_by_its_checkout_and_its_number(self) -> None:
        look = [sys.executable, "-c", "import sys; sys.exit(3)"]
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "5116e7aa-213a-44fb"}):
            self.assertEqual(self.crew("gpu", "--", *look)[0], 3)
            self.crew("gpu", "--as", "the sea", "--", *look)
        self.crew("gpu", "--agent", "eng", "--", *look)
        log = (locks.gpu_dir(self.office) / "gpu.log").read_text(encoding="utf-8")
        self.assertEqual([line.split()[1] for line in log.splitlines()], ["engine@5116e7aa", "the-sea@5116e7aa", "eng"])

    def test_it_shows_who_has_the_card_and_who_waits(self) -> None:
        self.assertEqual(self.ok("gpu", "--show").strip(), "GPU: free")
        with gpu_queue.place(locks.gpu_dir(self.office), "sea@1", "aircli render"):
            self.assertRegex(self.ok("gpu", "--show"),
                             r"GPU: free\n1\. sea@1 waits \d s, had it 0 min of the last 30: aircli render")

    def test_a_command_that_holds_the_card_may_ask_for_it_again(self) -> None:
        """A script that takes the lock for each of its renders, started under the lock itself, waited an hour."""
        inner = [sys.executable, str(TOOLS / "air.py"), "crew", "gpu", "--wait", "1", "--", sys.executable, "-c",
                 "print('drawn')"]
        said = self.base / "said.txt"
        with gpu_queue.place(locks.gpu_dir(self.office), "other@1", "render"):
            pass
        code = locks.run_on_gpu(self.office, "eng", inner, cwd=self.repo, capture=said)
        self.assertEqual((code, said.read_text().strip()), (0, "drawn"))
        self.assertEqual(len((locks.gpu_dir(self.office) / "gpu.log").read_text().splitlines()), 1)

    def test_what_outlived_its_turn_waits_like_everybody(self) -> None:
        """An editor that a script had left open still had the word that it was started under the lock."""
        said = self.base / "said.txt"
        look = [sys.executable, "-c", "import os; print(os.environ['AIR_GPU_HELD'])"]
        words = set()
        for _ in range(3):  # the same command, by the same process, within a second or two
            self.assertEqual(locks.run_on_gpu(self.office, "eng", look, capture=said), 0)
            words.add(said.read_text())
        self.assertEqual(len(words), 3)
        lock = FileLock(locks.gpu_dir(self.office) / "gpu.lock")
        self.assertTrue(lock.acquire(0))
        self.addCleanup(lock.release)
        store.write_text(locks.gpu_dir(self.office) / "gpu.holder", "sea@1 since now: aircli render\n")
        with mock.patch.dict(os.environ, {"AIR_GPU_HELD": said.read_text().strip()}), self.assertRaises(store.Unavailable):
            locks.run_on_gpu(self.office, "eng", look, wait=0)

    def test_a_holder_that_was_killed_is_not_shown(self) -> None:
        store.write_text(locks.gpu_dir(self.office) / "gpu.holder", "sea@1 since now: aircli render\n")
        self.assertEqual(self.ok("gpu", "--show").strip(), "GPU: free")
        lock = FileLock(locks.gpu_dir(self.office) / "gpu.lock")
        self.assertTrue(lock.acquire(0))
        self.addCleanup(lock.release)
        self.assertEqual(self.ok("gpu", "--show").strip(), "GPU: sea@1 since now: aircli render")

    def test_where_no_ticket_can_be_written_the_lock_alone_decides(self) -> None:
        """A sandbox may be let to the lock's file and not make a folder beside it."""
        locks.gpu_dir(self.office).mkdir(parents=True, exist_ok=True)
        (locks.gpu_dir(self.office) / "queue").write_text("in the way")
        self.assertEqual(locks.run_on_gpu(self.office, "eng", [sys.executable, "-c", "import sys; sys.exit(3)"]), 3)

    def test_a_long_job_hears_who_waited(self) -> None:
        with mock.patch.object(locks, "LONG", 0.0), gpu_queue.place(locks.gpu_dir(self.office), "sea@1", "render"), \
                mock.patch.object(gpu_queue, "ASLEEP", 0):
            text = self.crew("gpu", "--agent", "eng", "--", sys.executable, "-c", "pass")[1]
        self.assertIn("while 1 waited", text)


if __name__ == "__main__":
    unittest.main()
