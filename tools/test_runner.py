"""Runs test programs and the tools' own tests side by side, and says what failed: used by `air.py test`.

The tests of one program are spread over processes: long ones alone, short ones in batches. A test that crashes
costs its own result only, the rest of its batch runs again without it. Every process gets a temporary folder of its
own, because tests use fixed file names there.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

LONG_SECONDS = 5.0  # a test known to take longer runs alone
BATCH_SECONDS = 10.0
BATCH_TESTS = 40
UNKNOWN_SECONDS = 0.5  # before a test's first run
STOP_AFTER_SECONDS = 3600  # one process: a test that hangs is named, not waited for
SAY_EVERY = 60.0  # seconds between two words about a long run

STARTED = re.compile(r"^\[ RUN  \] (\S+)")
ENDED = re.compile(r"^\[ ( OK |FAIL) \] (\S+)")


def default_jobs() -> int:
    """The tests use the task system, and hold up to a gigabyte: far fewer processes than cores."""
    return min(8, max(2, (os.cpu_count() or 2) // 3))


def batches(names: list[str], seconds: dict[str, float]) -> deque[list[str]]:
    """The names in the order to start them: the longest first, so that none is left over at the end."""
    queue: deque[list[str]] = deque()
    batch: list[str] = []
    total = 0.0
    for name in sorted(names, key=lambda n: -seconds.get(n, UNKNOWN_SECONDS)):
        cost = seconds.get(name, UNKNOWN_SECONDS)
        if cost >= LONG_SECONDS:
            queue.append([name])
            continue
        if batch and (total + cost > BATCH_SECONDS or len(batch) == BATCH_TESTS):
            queue.append(batch)
            batch, total = [], 0.0
        batch.append(name)
        total += cost
    if batch:
        queue.append(batch)
    return queue


class Run:
    """What the processes have found so far. One lock: a result every few milliseconds at most."""

    def __init__(self, seconds: dict[str, float]):
        self.lock = threading.Lock()
        self.seconds = dict(seconds)
        self.passed: list[str] = []
        self.failed: dict[str, list[str]] = {}  # a test's name: its output
        self.running: dict[str, float] = {}  # since when

    def started(self, name: str) -> None:
        with self.lock:
            self.running[name] = time.monotonic()

    def progress(self, tests: int) -> str:
        with self.lock:
            done = len(self.passed) + len(self.failed)
            longest = min(self.running, key=self.running.get, default=None)
            since = f", {longest} for {time.monotonic() - self.running[longest]:.0f}s" if longest else ""
            failed = f", failed: {', '.join(self.failed)}" if self.failed else ""
            return f"{done} of {tests}{failed}{since}"

    def result(self, name: str, output: list[str] | None, seconds: float) -> None:
        with self.lock:
            self.running.pop(name, None)
            self.seconds[name] = round(seconds, 3)
            if output is None:
                self.passed.append(name)
            else:
                self.failed[name] = output


def run_batch(program: list[str], names: list[str], run: Run, env: dict, cwd: Path) -> list[str]:
    """Runs the named tests in one process and records each. Returns those that a crash kept from running."""
    process = subprocess.Popen([*program, "--exact", *names], cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    stopped = threading.Event()

    def stop() -> None:
        stopped.set()
        process.kill()

    timer = threading.Timer(STOP_AFTER_SECONDS, stop)
    timer.start()
    current, output, begun, done = None, [], time.monotonic(), set()
    for line in process.stdout:
        line = line.rstrip()
        if started := STARTED.match(line):
            current, output, begun = started[1], [], time.monotonic()
            run.started(current)
        elif (ended := ENDED.match(line)) and ended[2] == current:
            run.result(current, output if ended[1] == "FAIL" else None, time.monotonic() - begun)
            done.add(current)
            current = None
        else:
            output.append(line)
    process.stdout.close()
    code = process.wait()
    timer.cancel()
    left = [name for name in names if name not in done]
    if not left and code in (0, 1):  # 1: a test failed, and is recorded
        return []
    if stopped.is_set():
        why = f"stopped after {STOP_AFTER_SECONDS} s"
    else:
        why = f"the process ended with {code} (0x{code & 0xFFFFFFFF:08x})"
    # Without a test under way it ended before the first or after the last one.
    victim = current or (left[0] if left else names[-1])
    run.result(victim, [*output, why], time.monotonic() - begun)
    return [name for name in left if name != victim]


def run_program(program: Path, test_filter: str | None, jobs: int, scratch, cwd: Path, env: dict | None = None,
                prefix: list[str] | None = None, note=lambda text: None) -> Run | str:
    """Runs a test program's tests that match. `scratch` makes a context's temporary folder; `note` is told how a long
    run goes. A str: why it could not."""
    command = [*(prefix or []), str(program)]
    listed = subprocess.run([*command, "--list"], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors="replace")
    if listed.returncode:
        return f"{program.name} --list ended with {listed.returncode}: {listed.stdout.strip()[-400:]}"
    names = [name for name in listed.stdout.split() if not test_filter or test_filter in name]
    times = program.parent / f"{program.stem}.times.json"
    try:
        known = json.loads(times.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    run, queue = Run(known), batches(names, known)

    def work() -> None:
        while True:
            try:
                batch = queue.popleft()
            except IndexError:
                return
            with scratch() as folder:
                own = {**os.environ, **(env or {}), "TMP": folder, "TEMP": folder, "TMPDIR": folder}
                rest = run_batch(command, batch, run, own, cwd)
            if rest:
                queue.append(rest)

    with ThreadPoolExecutor(jobs) as pool:
        workers = [pool.submit(work) for _ in range(jobs)]
        while wait(workers, SAY_EVERY).not_done:
            note(run.progress(len(names)))
        for worker in workers:
            worker.result()
    try:
        times.write_text(json.dumps(run.seconds, indent=0, sort_keys=True), encoding="utf-8")
    except OSError:
        pass  # only the next run's order
    return run


def run_python(files: list[Path], test_filter: str | None, jobs: int, scratch, cwd: Path) -> dict[str, tuple]:
    """Runs unittest files, a process each. Returns for each file: its tests, whether they passed, its output."""

    def one(file: Path) -> tuple[int, bool, list[str]]:
        # Discovered from its own folder, so that a file finds the modules it shares with its neighbours.
        command = [sys.executable, "-m", "unittest", "discover", "-s", str(file.parent), "-p", file.name]
        command += ["-k", test_filter] if test_filter else []
        with scratch() as folder:
            done = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace",
                                  env={**os.environ, "TMP": folder, "TEMP": folder, "TMPDIR": folder})
        ran = re.search(r"^Ran (\d+) tests? in", done.stdout, re.MULTILINE)
        count = int(ran[1]) if ran else 0
        # Python 3.12 and later end with 5 when a filter leaves no test.
        return count, done.returncode == 0 or (count == 0 and done.returncode == 5), done.stdout.splitlines()

    # The largest first: a file's size is a fair guess of its time.
    ordered = sorted(files, key=lambda file: -file.stat().st_size)
    with ThreadPoolExecutor(jobs) as pool:
        return dict(zip((file.name for file in ordered), pool.map(one, ordered)))
