"""Loaded by every Python an agent's session starts: the launcher puts this folder on PYTHONPATH.

Python makes the folders of `tempfile.mkdtemp` (and so of `TemporaryDirectory`) for their owner alone. On
Windows that is an access list naming the user, and a sandbox that runs an agent's tools under a restricted
token is then refused in the folder it has just made: tools and tests that are right everywhere else fail
there. Inside a session such a folder gets its parent's permissions instead. A session's scratch folder is
the agent's own, and what keeps others out of it is the sandbox, not the folder's mode.

A Python started in isolated mode (`-I`, as the build starts its tools) does not load this. Code that runs
there makes its scratch folders with a plain `mkdir`.
"""

import os
import tempfile

_stock = tempfile.mkdtemp


def _mkdtemp(suffix=None, prefix=None, dir=None):  # noqa: A002 (the stock function's parameter names)
    if any(isinstance(part, bytes) for part in (suffix, prefix, dir)):
        return _stock(suffix, prefix, dir)  # paths as bytes: rare enough to leave alone
    folder = os.path.abspath(dir if dir is not None else tempfile.gettempdir())
    for _ in range(tempfile.TMP_MAX):
        path = os.path.join(folder, f"{'tmp' if prefix is None else prefix}{os.urandom(4).hex()}{suffix or ''}")
        try:
            os.mkdir(path)  # the default mode: the parent's permissions
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"no usable name for a temporary folder in {folder}")


if os.name == "nt":
    tempfile.mkdtemp = _mkdtemp
