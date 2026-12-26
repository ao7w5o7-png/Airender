"""Runs test programs and the tools' own tests side by side, and says what failed: used by `air.py test`.

The tests of one program are spread over processes: long ones alone, short ones in batches. A test that crashes
costs its own result only, the rest of its batch runs again without it. Every process gets a temporary folder of its
own, because tests use fixed file names there.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from statistics import median

if __package__:
    from .building import idle_cores
    from .crew.processes import Command
else:
    from building import idle_cores
    from crew.processes import Command

LONG_SECONDS = 5.0  # a test known to take longer runs alone
BATCH_SECONDS = 10.0
BATCH_TESTS = 40
PART_BYTES = 10_000  # of a Python file with tests: what is larger runs in several processes
UNKNOWN_SECONDS = 0.5  # before a test's first run
STOP_AFTER_SECONDS = 3600.0  # one test: one that hangs is named, not waited for
# One that uses no processor time for so long while cores are idle hangs too, and most do it so. On a full machine sound
# tests have got no processor for as long, and have taken a hundred times what they took before.
STILL_SECONDS = 120.0
LOOK_EVERY = 1.0
SAY_EVERY = 60.0  # seconds between two words about a long run

STARTED = re.compile(r"^\[ RUN  \] (\S+)")
ENDED = re.compile(r"^\[ ( OK |FAIL) \] (\S+)")
RACE, RACE_SUMMARY = "WARNING: ThreadSanitizer: ", "SUMMARY: ThreadSanitizer: "
RACE_FRAMES = 9  # of each side: what a test's own functions call lies below the standard library and the allocator
FRAME = re.compile(r"^\s+#\d+ ")
FRAME_EXTRA = re.compile(r" \(\S+\+0x[0-9a-f]+\)| \(BuildId: \w+\)|(?<= )/\S*?/(?=(?:src|apps|tests|\.deps)/)")
RACED = 66  # a process ends with it in which ThreadSanitizer reported something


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


class UnderWay:
    """The processes that run now. Threads wait for them, so an interrupt ends them here."""

    def __init__(self) -> None:
        self.processes: set[Command] = set()
        self.stopped = False

    def add(self, process: Command) -> None:
        self.processes.add(process)
        if self.stopped:
            process.stop()

    def stop(self) -> None:
        self.stopped = True
        for process in list(self.processes):
            process.stop()


class Run:
    """What the processes have found so far. One lock: a result every few milliseconds at most."""

    def __init__(self, seconds: dict[str, float]):
        self.lock = threading.Lock()
        self.seconds = dict(seconds)
        self.passed: list[str] = []
        self.failed: dict[str, list[str]] = {}  # a test's name: its output
        self.running: dict[str, float] = {}  # since when
        self.listed = 0  # the tests that match, chosen or not
        self.under_way = UnderWay()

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


def race(output: list[str]) -> list[str] | None:
    """What ThreadSanitizer reported in a test's output: each race once, where it is and what met there. CI shows a few
    kilobytes to whoever does not sign in, so frames of the standard library and the addresses of the others are left out,
    and where threads and locks were made."""
    found: dict[str, list[str]] = {}
    report, frames, told = None, 0, False
    for line in output:
        if line.startswith(RACE):
            report, told = [], True
            found.setdefault(line, report)  # it stays under this name when the program ends within the report
        elif line.startswith(RACE_SUMMARY) and report is not None:
            found = {name: lines for name, lines in found.items() if lines is not report}
            found.setdefault(FRAME_EXTRA.sub("", line), report)
            report = None
        elif report is None or not line.strip():
            continue
        elif not FRAME.match(line):
            frames, told = 0, " created " not in line
            report += [FRAME_EXTRA.sub("", line)] if told else []
        elif told and frames < RACE_FRAMES and "/usr/include/" not in line:
            frames += 1
            report.append(FRAME_EXTRA.sub("", line))
    return [line for name, lines in found.items() for line in (name, *lines)] or None


def run_batch(program: list[str], names: list[str], run: Run, env: dict, cwd: Path) -> list[str]:
    """Runs the named tests in one process and records each. Returns those that a crash kept from running."""
    process = Command([*program, "--exact", *names], heavy=True, bound=True, cwd=cwd, env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    run.under_way.add(process)
    current, output, begun, done, raced = None, [], time.monotonic(), set(), False
    stopped, over = [], threading.Event()

    def watch() -> None:
        still, worked, now = 0.0, None, time.monotonic()
        while not over.wait(LOOK_EVERY):
            used, looked = process.worked(), now
            if used is None or worked is None or used > worked + 0.1:
                still, worked, now = 0.0, used, time.monotonic()
            else:
                room = idle_cores(os.cpu_count() or 1) > 1
                now = time.monotonic()
                still += now - looked if room else 0.0
            if still > STILL_SECONDS or now - begun > STOP_AFTER_SECONDS:
                why = f": no processor time used for {still:.0f} s" if still > STILL_SECONDS else ""
                stopped.append(f"stopped after {now - begun:.0f} s{why}")
                process.stop()
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    for line in process.stdout:
        line = line.rstrip()
        if started := STARTED.match(line):
            current, output, begun = started[1], [], time.monotonic()
            run.started(current)
        elif (ended := ENDED.match(line)) and ended[2] == current:
            report = race(output)  # it lets the test go on, and pass
            raced = raced or report is not None
            run.result(current, output if ended[1] == "FAIL" else report, time.monotonic() - begun)
            done.add(current)
            current, begun = None, time.monotonic()
        else:
            output.append(line)
    process.stdout.close()
    code = process.wait()
    run.under_way.processes.discard(process)
    over.set()
    left = [name for name in names if name not in done]
    if not left and not stopped and (code in (0, 1) or raced and code == RACED):  # 1: a test failed, and is recorded
        return []
    why = stopped[0] if stopped else f"the process ended with {code} (0x{code & 0xFFFFFFFF:08x})"
    # Without a test under way it ended before the first or after the last one.
    victim = current or (left[0] if left else names[-1])
    run.result(victim, [*output, why], time.monotonic() - begun)
    return [name for name in left if name != victim]


def read_times(file: Path) -> dict[str, float]:
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def keep_times(file: Path, run: Run) -> None:
    """Notes how long the tests take that passed: one that hung would have as long to hang the next time. The least of
    several runs is what a test takes. A busy machine makes it many times as long, and one that is taken for slow seldom
    runs again to show that it is not: so a longer time counts only where it is double, in a run whose tests took what
    they take by and large. Read again before it is written: runs of other trees share the file."""
    known = read_times(file)
    took = {name: run.seconds[name] for name in run.passed if name not in run.failed}
    busy = median([seconds / known[name] for name, seconds in took.items() if known.get(name, 0.0) > 0.05] or [1.0])
    for name, seconds in took.items():
        before = known.get(name, math.inf)
        known[name] = seconds if busy < 1.3 and seconds > 2 * before + 0.2 else min(seconds, before)
    fresh = file.with_name(f"{file.name}.{os.getpid()}")
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        fresh.write_text(json.dumps(known, indent=0, sort_keys=True), encoding="utf-8")
        fresh.replace(file)
    except OSError:  # another run reads it: only the next one's order
        fresh.unlink(missing_ok=True)


def run_program(program: Path, test_filter: str | None, jobs: int, scratch, cwd: Path, env: dict | None = None,
                prefix: list[str] | None = None, note=lambda text: None, choose=None,
                times: Path | None = None) -> Run | str:
    """Runs a test program's tests that match. `scratch` makes a context's temporary folder; `note` is told how a long
    run goes; `choose(names, seconds)` picks from them; `times` is the file of how long each takes (without one it lies
    beside the program). A str: why it could not."""
    command = [*(prefix or []), str(program)]
    listed = subprocess.run([*command, "--list"], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors="replace")
    if listed.returncode:
        return f"{program.name} --list ended with {listed.returncode}: {listed.stdout.strip()[-400:]}"
    names = [name for name in listed.stdout.split() if not test_filter or test_filter in name]
    times = times or program.parent / f"{program.stem}.times.json"
    known = read_times(times)
    run = Run(known)
    run.listed = len(names)
    names = choose(names, known) if choose else names
    queue = batches(names, known)

    def work() -> None:
        while not run.under_way.stopped:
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
        try:
            while wait(workers, SAY_EVERY).not_done:
                note(run.progress(len(names)))
        except BaseException:  # interrupted: the pool waits for its threads
            run.under_way.stop()
            raise
        for worker in workers:
            worker.result()
    keep_times(times, run)
    return run


# Runs a part of a file's tests: every `parts`th from number `part` on. They are discovered from the file's own folder,
# so that it finds the modules it shares with its neighbours.
PART = """
import sys, unittest
folder, name, wanted, part, parts = sys.argv[1:]
def each(suite):
    for test in suite:
        yield from each(test) if isinstance(test, unittest.TestSuite) else [test]
loader = unittest.TestLoader()
loader.testNamePatterns = [f"*{wanted}*"] if wanted else None
tests = list(each(loader.discover(folder, name)))[int(part)::int(parts)]
sys.exit(not unittest.TextTestRunner().run(unittest.TestSuite(tests)).wasSuccessful())
"""


def run_python(files: list[Path], test_filter: str | None, jobs: int, scratch, cwd: Path) -> dict[str, tuple]:
    """Runs unittest files, a process each, a long one in several. Returns for each file: its tests, whether they
    passed, its output."""
    under_way = UnderWay()

    def one(file: Path, part: int, parts: int) -> tuple[int, bool, list[str]]:
        command = [sys.executable, "-c", PART, str(file.parent), file.name, test_filter or "", str(part), str(parts)]
        with scratch() as folder, \
                Command(command, bound=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        encoding="utf-8", errors="replace",
                        env={**os.environ, "TMP": folder, "TEMP": folder, "TMPDIR": folder}) as process:
            under_way.add(process)
            output = process.communicate()[0]
            under_way.processes.discard(process)
        ran = re.search(r"^Ran (\d+) tests? in", output, re.MULTILINE)
        return int(ran[1]) if ran else 0, process.returncode == 0, output.splitlines()

    # A file's size is a fair guess of its time: the largest first, and none much longer than the others.
    ordered = sorted(files, key=lambda file: -file.stat().st_size)
    parts = [(file, part, 1 + file.stat().st_size // PART_BYTES) for file in ordered
             for part in range(1 + file.stat().st_size // PART_BYTES)]
    with ThreadPoolExecutor(jobs) as pool:
        try:
            found: dict[str, tuple] = {}
            for (file, *_), (count, passed, output) in zip(parts, pool.map(lambda part: one(*part), parts)):
                before = found.get(file.name, (0, True, []))
                found[file.name] = (before[0] + count, before[1] and passed, before[2] + ([] if passed else output))
            return found
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            under_way.stop()
            raise
