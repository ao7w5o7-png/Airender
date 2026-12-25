"""The machine's shared resources: one GPU, and a few slots for heavy builds.

Both are operating system locks on files, so a holder that crashes or is killed frees them. The GPU lock
is the same byte of the same file the earlier `gpu.py` took, wherever `machine.json` points it: sessions
that still use that script and the crew exclude each other. Who takes it next is `gpu_queue`'s to say.
"""

from __future__ import annotations

import itertools
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import gpu_queue
from .office import Office
from .processes import Command
from .store import CrewError, FileLock, Unavailable, read_text, stamp, write_text


def gpu_dir(office: Office) -> Path:
    return Path(office.machine().get("gpuLockDir") or office.dir / "locks" / "gpu")


HELD = "AIR_GPU_HELD"  # whom the lock's folder named as its holder when this command was started under it
LONG = 600.0  # seconds after which a job is asked to let others in between
TURNS = itertools.count(1)  # of this process


def gpu_holder(office: Office) -> str:
    return (read_text(gpu_dir(office) / "gpu.holder", "free") or "free").strip()


def gpu_line(office: Office) -> str:
    """Who has the GPU and who waits for it, the next one first."""
    lock = FileLock(gpu_dir(office) / "gpu.lock")
    free = lock.acquire(0)  # a holder that was killed is still named
    lock.release()
    now, lines = time.time(), ["GPU: free" if free else f"GPU: {gpu_holder(office)}"]
    seconds = gpu_queue.used(gpu_dir(office) / "gpu.log", now)
    for place, ticket in enumerate(gpu_queue.line(gpu_dir(office)), 1):
        lines.append(f"{place}. {ticket.name} waits {now - ticket.since:.0f} s, had it "
                     f"{seconds.get(gpu_queue.caller(ticket.name), 0) / 60:.0f} min of the last "
                     f"{gpu_queue.WINDOW / 60:.0f}: {ticket.command}")
    return "\n".join(lines)


def resolve_program(program: str) -> str:
    """CreateProcess does not find `build/apps/x`: give it the absolute path."""
    if "/" in program or "\\" in program:
        for candidate in (program, program + ".exe"):
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
        return program
    return shutil.which(program) or program


def run_free(command: list[str], cwd: Path | None, timeout: float | None, **streams) -> int:
    """Runs a command with the whole machine to itself (`cores`): what is timed is timed as it would run alone."""
    with Command(command, timed=True, bound=True, cwd=cwd, stdin=subprocess.DEVNULL, **streams) as process:
        return process.wait(timeout)


def run_on_gpu(office: Office, agent: str, command: list[str], wait: float = 3600.0, cwd: Path | None = None,
               capture: Path | None = None, timeout: float | None = None, env: dict | None = None) -> int:
    """Runs `command` while holding the GPU: everything that renders or is timed goes through here."""
    if not command:
        raise CrewError("no command")
    command = [resolve_program(command[0]), *command[1:]]
    directory, said = gpu_dir(office), " ".join(command)
    lock = FileLock(directory / "gpu.lock")
    env = dict(os.environ if env is None else env)

    def run() -> int:
        try:
            if capture:
                with open(capture, "wb") as stream:
                    return run_free(command, cwd, timeout, env=env, stdout=stream, stderr=subprocess.STDOUT)
            return run_free(command, cwd, timeout, env=env)
        except subprocess.TimeoutExpired:
            return 124
        except FileNotFoundError as error:
            raise CrewError(f"{command[0]}: not found") from error

    started = time.time()
    with gpu_queue.place(directory, agent, said[:160]) as before:
        if not gpu_queue.wait_for(lock, before, 0):
            if os.environ.get(HELD) == gpu_holder(office):
                return run()  # part of the command that holds it: it would wait for its own end
            names = ", ".join(ticket.name for ticket in before())
            print(f"[crew] waiting for the GPU (held by {gpu_holder(office)}{f'; before you: {names}' if names else ''})",
                  file=sys.stderr, flush=True)
            if not gpu_queue.wait_for(lock, before, wait):
                raise Unavailable(f"no GPU after {wait:.0f} s (held by {gpu_holder(office)})")
    waited = time.time() - started
    try:
        # The process and the number of its turn: no two turns have the same holder, not even within a second.
        write_text(directory / "gpu.holder", f"{agent} ({os.getpid()}.{next(TURNS)}) since {stamp()}: {said[:200]}\n")
        env[HELD] = gpu_holder(office)
        began = time.time()
        try:
            return run()
        finally:
            ran = time.time() - began
            with open(directory / "gpu.log", "a", encoding="utf-8") as log:
                log.write(f"{stamp()} {agent} waited {waited:.0f}s ran {ran:.0f}s: {said[:160]}\n")
            write_text(directory / "gpu.holder", "free\n")
            others = len(gpu_queue.line(directory)) if ran > LONG else 0
            if others:
                print(f"[crew] had the GPU for {ran / 60:.0f} min while {others} waited: a script of many renders takes "
                      f"`crew gpu` for each of them, not around all", file=sys.stderr, flush=True)
    finally:
        lock.release()


class Slot:
    """One of the machine's `count` slots of a kind (heavy builds): a counting semaphore of file locks."""

    def __init__(self, office: Office, kind: str, count: int):
        self.directory = office.dir / "locks"
        self.kind = kind
        self.count = max(1, count)
        self.lock: FileLock | None = None
        self.index = -1

    def acquire(self, wait: float = 7200.0) -> int:
        deadline = time.monotonic() + wait
        told = False
        while True:
            for index in range(self.count):
                lock = FileLock(self.directory / f"{self.kind}-{index}.lock")
                if lock.acquire(0):
                    self.lock, self.index = lock, index
                    return index
            if time.monotonic() >= deadline:
                raise Unavailable(f"no free {self.kind} slot after {wait:.0f} s")
            if not told:
                print(f"[crew] waiting for one of {self.count} {self.kind} slot(s)", file=sys.stderr, flush=True)
                told = True
            time.sleep(1.0)

    def release(self) -> None:
        if self.lock:
            self.lock.release()
            self.lock = None

    def __enter__(self) -> "Slot":
        self.acquire()
        return self

    def __exit__(self, *_) -> None:
        self.release()
