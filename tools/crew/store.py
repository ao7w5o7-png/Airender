"""Files the crew shares: atomic JSON, one lock for every change, append-only logs.

Every process that changes the office holds its lock for the whole read-modify-write. The lock is the
operating system's (a byte range on Windows, flock elsewhere): a holder that dies releases it.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


class CrewError(Exception):
    """A refusal the caller can act on: printed without a traceback, exit code 1."""


class Unavailable(CrewError):
    """The machine did not give something in time (the GPU, a build slot, a worktree a merge holds, a folder
    a program stands in). No change is at fault: what waited for it is tried again, not handed back to
    its author."""


def now() -> datetime:
    return datetime.now(timezone.utc).astimezone().replace(microsecond=0)


def stamp(moment: datetime | None = None) -> str:
    return (moment or now()).isoformat()


def parse_stamp(text: str) -> datetime:
    return datetime.fromisoformat(text)


def later(seconds: float) -> str:
    return stamp(now() + timedelta(seconds=seconds))


def expired(text: str | None) -> bool:
    return bool(text) and parse_stamp(text) < now()


def _retry(action, attempts: int = 40, pause: float = 0.05):
    """Windows refuses to replace or open a file another process has open at that instant (a reader, a
    virus scanner): the same call succeeds a moment later."""
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(pause)


def move_folder(source: Path, target: Path) -> None:
    """Renames a folder. One that was just written is held for longer than a file: a scanner reads all of it."""
    _retry(lambda: source.rename(target), attempts=200)


def read_text(path: Path, default: str | None = None) -> str | None:
    """A file's text, without the byte order mark some shells put before what they write."""
    try:
        return _retry(lambda: path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default


def new_folder(prefix: str, parent: Path | None = None) -> Path:
    """A new empty folder for temporary files. Not one of `tempfile.mkdtemp`: those are made for their owner
    alone, and a sandbox that runs tools under a restricted token cannot enter them, its own included."""
    parent = parent or Path(tempfile.gettempdir())
    for attempt in range(1000):
        path = parent / f"{prefix}{os.getpid():x}-{attempt}"
        try:
            path.mkdir(parents=True)  # the default mode: the parent's permissions
            return path
        except FileExistsError:
            continue
    raise OSError(f"no free name for a temporary folder {prefix}* in {parent}")


def write_text(path: Path, text: str) -> None:
    """Atomic, UTF-8, LF line ends (the repository's `eol=lf`, on Windows too)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        _retry(lambda: os.replace(name, path))
    finally:
        with contextlib.suppress(OSError):
            os.unlink(name)


def read_json(path: Path, default=None):
    text = read_text(path)
    if text is None:
        return default
    try:
        return json.loads(text)
    except ValueError as error:
        raise CrewError(f"{path}: not JSON ({error})") from error


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def append_line(path: Path, record: dict) -> None:
    """One JSON object a line. Callers hold the office lock (`Office.held`), so lines never interleave."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"

    def write():
        with open(path, "a", encoding="utf-8", newline="\n") as stream:
            stream.write(line)

    _retry(write)


def read_lines(path: Path) -> list[dict]:
    text = read_text(path, "")
    records = []
    for line in text.splitlines():
        if line.strip():
            with contextlib.suppress(ValueError):  # a torn last line of a killed writer
                records.append(json.loads(line))
    return records


def _try_lock(stream) -> bool:
    if os.name == "nt":
        import msvcrt

        try:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(stream) -> None:
    if os.name == "nt":
        import msvcrt

        with contextlib.suppress(OSError):
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        with contextlib.suppress(OSError):
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class FileLock:
    """An exclusive lock on a file, held until `release` or the process's end."""

    def __init__(self, path: Path):
        self.path = path
        self.stream = None

    def acquire(self, wait: float = 0.0, poll: float = 0.05) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = _retry(lambda: open(self.path, "a+b"))
        deadline = time.monotonic() + wait
        while True:
            if _try_lock(stream):
                self.stream = stream
                return True
            if time.monotonic() >= deadline:
                stream.close()
                return False
            time.sleep(poll)

    def release(self) -> None:
        if self.stream is not None:
            _unlock(self.stream)
            self.stream.close()
            self.stream = None


_HELD = threading.local()  # the locks this thread holds through `locked`


def _key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def holding(path: Path) -> bool:
    """Whether this thread holds the lock at `path` through `locked` (a file lock cannot be taken twice)."""
    return _key(path) in getattr(_HELD, "paths", ())


@contextlib.contextmanager
def locked(path: Path, wait: float = 120.0):
    lock = FileLock(path)
    if not lock.acquire(wait):
        raise CrewError(f"{path}: still locked after {wait:.0f} s (another crew command is running)")
    if not hasattr(_HELD, "paths"):
        _HELD.paths = []
    _HELD.paths.append(_key(path))
    try:
        yield
    finally:
        _HELD.paths.remove(_key(path))
        lock.release()


def clear_folder(folder: Path) -> Path:
    """An empty folder at `folder`. Windows removes neither a folder a program stands in nor a file one
    has open: what can go goes, the folder may stay, and a file that stays is said."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    left = next((path for path in folder.rglob("*") if path.is_file()), None)
    if left is not None:
        raise Unavailable(f"{folder}: {left.name} cannot be removed (a program holds it open)")
    return folder
