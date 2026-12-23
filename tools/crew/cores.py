"""The cores the crew's work runs on.

A hybrid processor has fast cores and efficient ones, and the system keeps what has no window in front to the
efficient ones. With several sessions at work those are full while the fast ones idle: on the crew's machine a
test of 12 seconds took 94 (2026-12-22). So a command of the crew, and with it all it starts (sessions, builds,
tests, git), runs on the fast cores, below the priority of what a person works with, which never waits for it.
What runs under the GPU lock is measured, so it gets the whole machine, as it would by itself.
"""

from __future__ import annotations

import os

ALL, FAST = "all", "fast"
CHOICES = (FAST, ALL)  # machine.json `cores`


def _kernel():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    mask = ctypes.c_size_t
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(mask), ctypes.POINTER(mask)]
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, mask]
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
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
    """How many logical processors this process has to work with."""
    if os.name == "nt":
        return masks()[0].bit_count() or os.cpu_count() or 8
    return os.cpu_count() or 8


def settle(choice: str = FAST) -> bool:
    """Moves this process to the fast cores, below the priority of a person's own programs. What it starts
    inherits both. Says whether it did."""
    if os.name != "nt" or choice == ALL:
        return False
    try:
        mask = fast_mask(table()) & masks()[1]
        kernel = _kernel()
        return bool(mask and kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask)
                    and kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000))  # below normal
    except (OSError, AttributeError, ValueError):
        return False  # an older system: everything runs as it comes


def release(process) -> None:
    """Gives a process that was just started the whole machine and the normal priority."""
    if os.name != "nt":
        return
    try:
        kernel, handle = _kernel(), int(process._handle)
        kernel.SetProcessAffinityMask(handle, masks()[1])
        kernel.SetPriorityClass(handle, 0x20)  # normal
    except (OSError, AttributeError, ValueError):
        pass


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
    where = "as the system places it (`crew machine --cores fast` moves it to them)" if choice == ALL else \
        "on them, below a person's programs (`crew machine --cores all` leaves it to the system)"
    return f"{mask.bit_count()} of {os.cpu_count()} logical processors are fast; the crew's work runs {where}"
