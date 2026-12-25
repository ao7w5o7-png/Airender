"""Whose turn it is at the GPU.

The lock alone goes to whoever happens to ask first after it is free. So whoever wants it takes a ticket: a file beside
the lock, held open and locked, so that the ticket of a program that was killed no longer counts. The first in line asks
for the lock, the others wait until they are. A caller who used the card for ten minutes of the last half hour stands in
line as if it had come ten minutes later: a picture of twenty seconds waits for no film to be cut, and nobody waits for
ever. The tools of an older checkout take no ticket and ask for the lock as they always did.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .store import _try_lock

WINDOW = 1800.0  # seconds of the log that count
TAIL = 1 << 16  # bytes of the log that hold them
YOUNG = 5.0  # seconds: a ticket may not be locked yet
NEXT, LATER = 0.25, 1.0  # seconds between two looks, of the first in line and of the others
ASLEEP = 5  # looks at a free card in a row, after which one who is not first takes it: the first does not
RAN = re.compile(r"^(\S+) (\S+) waited \d+s ran (\d+)s: ", re.MULTILINE)


@dataclass(frozen=True)
class Ticket:
    path: Path
    name: str
    since: float
    command: str


def caller(name: str) -> str:
    """Whose use a name's use is: a session (`checkout@session`) has it from all its checkouts together."""
    return name.rpartition("@")[2]


def used(log: Path, now: float) -> dict[str, float]:
    """The seconds each caller had the card in the jobs that ended lately."""
    try:
        with open(log, "rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - TAIL))
            lines = stream.read().decode("utf-8", "replace")
    except OSError:
        return {}
    seconds: dict[str, float] = {}
    for moment, name, ran in RAN.findall(lines):
        with contextlib.suppress(ValueError):
            if now - time.mktime(time.strptime(moment[:19], "%Y-%m-%dT%H:%M:%S")) < WINDOW:
                seconds[caller(name)] = seconds.get(caller(name), 0.0) + float(ran)
    return seconds


def abandoned(ticket: Path) -> bool:
    """Whether the program that took it is gone: the system has given back its lock."""
    try:
        with open(ticket, "r+b") as stream:
            return _try_lock(stream)
    except OSError:
        return False


def line(folder: Path) -> list[Ticket]:
    """Who waits, the next one first."""
    now, waiting = time.time(), []
    for path in (folder / "queue").glob("*.ticket"):
        try:
            with open(path, "rb", buffering=0) as stream:
                stream.seek(1)  # the first byte is locked
                found = json.loads(stream.read())
            waiting.append(Ticket(path, found["name"], found["since"], found["command"]))
        except (OSError, ValueError, KeyError):
            continue  # being written, or just gone
    seconds = used(folder / "gpu.log", now)
    waiting.sort(key=lambda ticket: (ticket.since + seconds.get(caller(ticket.name), 0.0), ticket.path.name))
    while waiting and now - waiting[0].since > YOUNG and abandoned(waiting[0].path):
        with contextlib.suppress(OSError):
            waiting[0].path.unlink(missing_ok=True)
        waiting.pop(0)
    return waiting


@contextlib.contextmanager
def place(folder: Path, name: str, command: str):
    """A place in the line while the block runs. Gives a function that says who is before it. Where no ticket can be
    written (a sandbox that may use the lock alone) nobody is: it asks for the lock like an older checkout."""
    since = time.time()
    path = folder / "queue" / f"{since:.3f}-{os.getpid():x}-{os.urandom(2).hex()}.ticket"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = open(path, "x+b")
    except OSError:
        yield list
        return

    def before() -> list[Ticket]:
        waiting = line(folder)
        mine = next((index for index, ticket in enumerate(waiting) if ticket.path == path), 0)
        return waiting[:mine]

    with stream:
        _try_lock(stream)
        stream.write(b" " + json.dumps({"name": name, "since": since, "command": command}).encode())
        stream.flush()
        try:
            yield before
        finally:
            stream.close()  # gives the lock back too
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)


def wait_for(lock, before, seconds: float) -> bool:
    """Takes the machine's lock when the caller's turn comes. False: it did not come in time."""
    deadline, free = time.monotonic() + seconds, 0
    while True:
        first = not before()
        if lock.acquire(0):
            free += 1
            if first or free > ASLEEP:
                return True
            lock.release()
        else:
            free = 0
        if time.monotonic() >= deadline:
            return False
        time.sleep(NEXT if first else LATER)
