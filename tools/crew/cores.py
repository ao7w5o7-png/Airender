"""The cores the crew's work runs on.

A hybrid processor has fast cores and efficient ones, and the system keeps what it takes for background work to the
efficient ones. With several sessions at work those are full while the fast ones idle: on the crew's machine a
test of 12 seconds took 94 (2026-12-22). So a command of the crew, and with it all it starts (sessions, builds,
tests, git), runs on the fast cores.

What computes (compilers, tests) does so below the priority of what a person works with, which never waits for it.
What starts them does not: whenever the slow cores were full, each start by a program below the normal priority took
up to five seconds, whatever the fast cores had to spare. The same build did 0 steps in 13 seconds with its ninja
below the normal priority, and all of its 139 with the compilers alone there (2026-12-25).

A process can be told to run at full speed on every core instead. Nothing it starts inherits that, so whoever
starts long work asks for it anew for each process (`processes.Command` does). When the system held them back, 24
programs at once did 1125 units of work as it placed them, 2232 on the fast cores and 3625 at full speed on all of
them (2026-12-25); at other times it leaves them alone. What runs under the GPU lock is measured: it gets the full
speed and the normal priority, so that its times do not hang on that.
"""

from __future__ import annotations

import os
import struct

ALL, FAST = "all", "fast"
CHOICES = (FAST, ALL)  # machine.json `cores`
NORMAL, BELOW_NORMAL = 0x20, 0x4000  # priority classes
COMPILERS = {"cl", "clang-cl", "clang-tidy", "dxc", "lib", "link", "lld-link"}  # what a build computes with
_settled = False  # whether this process has moved to the fast cores, so that its work may be told to spread


def _kernel():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    mask = ctypes.c_size_t
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(mask), ctypes.POINTER(mask)]
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, mask]
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                  ctypes.POINTER(wintypes.DWORD)]
    kernel.GetSystemCpuSetInformation.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG),
                                                  wintypes.HANDLE, wintypes.ULONG]
    return kernel


def table() -> list[tuple[int, int, int]]:
    """(group, logical processor, efficiency class) of every logical processor: a higher class is faster."""
    import ctypes
    from ctypes import wintypes

    kernel, size = _kernel(), wintypes.ULONG(0)
    kernel.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), None, 0)
    data = ctypes.create_string_buffer(size.value)
    if not size.value or not kernel.GetSystemCpuSetInformation(data, size, ctypes.byref(size), None, 0):
        return []
    # SYSTEM_CPU_SET_INFORMATION: Size and Type (4 bytes each), Id (4), Group (2), LogicalProcessorIndex,
    # CoreIndex, LastLevelCacheIndex, NumaNodeIndex, EfficiencyClass (a byte each), ...
    found, at = [], 0
    while at + 19 <= size.value:
        length = int.from_bytes(data.raw[at:at + 4], "little")
        found.append((int.from_bytes(data.raw[at + 12:at + 14], "little"), data.raw[at + 14], data.raw[at + 18]))
        at += length or size.value
    return found


def fast_mask(processors: list[tuple[int, int, int]]) -> int:
    """The fast cores as an affinity mask, 0 where there is no choice to make: all are alike, or the machine
    has more processors than one mask holds."""
    classes = {kind for _, _, kind in processors}
    if len(classes) < 2 or any(group for group, _, _ in processors):
        return 0
    return sum(1 << index for _, index, kind in processors if kind == max(classes))


def masks() -> tuple[int, int]:
    """(the processors this process may use, those of the machine)."""
    import ctypes

    kernel, mine, every = _kernel(), ctypes.c_size_t(), ctypes.c_size_t()
    kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(mine), ctypes.byref(every))
    return mine.value, every.value


def count() -> int:
    """How many logical processors the work of this process has: all of them where it spreads."""
    if os.name == "nt":
        return masks()[1 if _settled else 0].bit_count() or os.cpu_count() or 8
    return os.cpu_count() or 8


def settle(choice: str = FAST) -> bool:
    """Moves this process to the fast cores, at the normal priority: it starts others. They inherit both, and may
    `spread`. Says whether it did."""
    global _settled
    if os.name != "nt" or choice == ALL:
        return False
    try:
        mask = fast_mask(table()) & masks()[1]
        kernel = _kernel()
        _settled = bool(mask and kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask)
                        and kernel.SetPriorityClass(kernel.GetCurrentProcess(), NORMAL))
    except (OSError, AttributeError, ValueError):
        return False  # an older system: everything runs as it comes
    return _settled


def spreads() -> bool:
    """Whether what this process starts is to run on every core."""
    return _settled


def spread(handle: int, priority: int | None = None) -> None:
    """Gives a process every core at full speed, and a priority where one is named."""
    try:
        kernel = _kernel()
        kernel.SetProcessAffinityMask(handle, masks()[1])
        if priority:
            kernel.SetPriorityClass(handle, priority)
        # PROCESS_POWER_THROTTLING_STATE (4), version 1: its speed (1) is ours to say, and it is not held back (0).
        kernel.SetProcessInformation(handle, 4, struct.pack("<3I", 1, 1, 0), 12)
    except (OSError, AttributeError, ValueError):
        pass  # an older system


def compiles(handle: int) -> bool:
    """Whether a process is one of a build's `COMPILERS`."""
    import ctypes
    from ctypes import wintypes

    path, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
    known = _kernel().QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size))
    return bool(known) and path.value.rsplit("\\", 1)[-1].lower().removesuffix(".exe") in COMPILERS


def describe(choice: str | None = None) -> str:
    """Where the crew's work runs on this machine, in a line."""
    mask = 0
    if os.name == "nt":
        try:
            mask = fast_mask(table())
        except (OSError, AttributeError, ValueError):
            pass
    if not mask:
        return f"{os.cpu_count()} logical processors, all alike"
    where = "as the system places it (`crew machine --cores fast` lets it have them)" if choice == ALL else \
        "at full speed on all, what computes below a person's programs (`crew machine --cores all` leaves it to the " \
        "system)"
    return f"{mask.bit_count()} of {os.cpu_count()} logical processors are fast; the crew's work runs {where}"
