"""The machine's shared resources: one GPU, and a few slots for heavy builds.

Both are operating system locks on files, so a holder that crashes or is killed frees them. The GPU lock
is the same byte of the same file the earlier `gpu.py` took, wherever `machine.json` points it: sessions
that still use that script and the crew exclude each other.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import cores
from .office import Office
from .store import CrewError, FileLock, Unavailable, read_text, stamp, write_text


def gpu_dir(office: Office) -> Path:
    return Path(office.machine().get("gpuLockDir") or office.dir / "locks" / "gpu")


def gpu_holder(office: Office) -> str:
    return (read_text(gpu_dir(office) / "gpu.holder", "free") or "free").strip()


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
    with subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, **streams) as process:
        cores.release(process)
        try:
            return process.wait(timeout)
        except BaseException:  # out of time, or stopped by its caller
            process.kill()
            raise


def run_on_gpu(office: Office, agent: str, command: list[str], wait: float = 3600.0, cwd: Path | None = None,
               capture: Path | None = None, timeout: float | None = None, env: dict | None = None) -> int:
    """Runs `command` while holding the GPU: everything that renders or is timed goes through here."""
    if not command:
        raise CrewError("no command")
    command = [resolve_program(command[0]), *command[1:]]
    directory = gpu_dir(office)
    lock = FileLock(directory / "gpu.lock")
    started = time.time()
    if not lock.acquire(0):
        print(f"[crew] waiting for the GPU (held by {gpu_holder(office)})", file=sys.stderr, flush=True)
        if not lock.acquire(wait, poll=1.0):
            raise Unavailable(f"no GPU after {wait:.0f} s (held by {gpu_holder(office)})")
    waited = time.time() - started
    try:
        write_text(directory / "gpu.holder", f"{agent} since {stamp()}: {' '.join(command)[:200]}\n")
        began = time.time()
        try:
            if capture:
                with open(capture, "wb") as stream:
                    code = run_free(command, cwd, timeout, env=env, stdout=stream, stderr=subprocess.STDOUT)
            else:
                code = run_free(command, cwd, timeout, env=env)
        except subprocess.TimeoutExpired:
            code = 124
        except FileNotFoundError as error:
            raise CrewError(f"{command[0]}: not found") from error
        finally:
            with open(directory / "gpu.log", "a", encoding="utf-8") as log:
                log.write(f"{stamp()} {agent} waited {waited:.0f}s ran {time.time() - began:.0f}s: "
                          f"{' '.join(command)[:160]}\n")
            write_text(directory / "gpu.holder", "free\n")
        return code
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
