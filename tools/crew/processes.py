"""A command together with everything it starts.

What has to be stopped (a build that hangs, a session at its limit) ends whole, and nothing of anybody else with
it: other agents run programs of the same name. On Windows a command runs in a job of its own, and the system
counts into it whatever the command starts, also what outlives the one that started it. `taskkill /T` follows the
numbers of parents instead: on a machine that starts processes all the time that took half a minute, and inside an
agent's sandbox it was refused, so what a stopped command had started went on (2026-12-23). Elsewhere a command
leads a process group of its own.

The job also names every process as it starts, so that each can be told to run at full speed, and a compiler to do so
below the priority of a person's programs (`cores`).
"""

from __future__ import annotations

import contextlib
import os
import signal
import struct
import subprocess
import threading

from . import cores

CREATE_SUSPENDED = 0x4
BREAKAWAY_OK, KILL_ON_CLOSE = 0x800, 0x2000  # JOB_OBJECT_LIMIT_...
NONE_LEFT, NEW_PROCESS = 4, 6  # JOB_OBJECT_MSG_ACTIVE_PROCESS_ZERO, ..._NEW_PROCESS
FOREVER = 0xFFFFFFFF
NO_FILE = (1 << 8 * struct.calcsize("P")) - 1  # INVALID_HANDLE_VALUE: a port that no file belongs to
ENDING = 10.0  # seconds to wait for the end of what was stopped


def _system():
    """The functions of Windows that jobs take."""
    import ctypes
    from ctypes import wintypes

    kernel, native = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("ntdll")
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                 ctypes.c_void_p]
    kernel.CreateIoCompletionPort.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.c_size_t, wintypes.DWORD]
    kernel.CreateIoCompletionPort.restype = wintypes.HANDLE
    kernel.GetQueuedCompletionStatus.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD),
                                                 ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
                                                 wintypes.DWORD]
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    native.NtResumeProcess.argtypes = [wintypes.HANDLE]
    return kernel, native


def _limit(kernel, job, flags: int) -> None:
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION (9) with nothing set but its flags."""
    limits = struct.pack("<2q I4x 2Q I4x Q 2I 6Q 4Q", 0, 0, flags, *[0] * 16)
    kernel.SetInformationJobObject(int(job), 9, limits, len(limits))


def _spread_all(kernel, port, timed: bool) -> None:
    """Tells each process a job starts to run on every core at full speed, until the job has none left."""
    import ctypes
    from ctypes import wintypes

    message, key, process = wintypes.DWORD(), ctypes.c_size_t(), ctypes.c_size_t()
    while message.value != NONE_LEFT and kernel.GetQueuedCompletionStatus(
            port, ctypes.byref(message), ctypes.byref(key), ctypes.byref(process), FOREVER):
        if message.value == NEW_PROCESS:
            handle = kernel.OpenProcess(0x1200, False, process.value)  # to set and to ask, PROCESS_..._INFORMATION
            if handle:  # None: it has ended already
                cores.spread(handle, cores.BELOW_NORMAL if not timed and cores.compiles(handle) else None)
                kernel.CloseHandle(handle)
    kernel.CloseHandle(port)


class Command(subprocess.Popen):
    """A process that `stop` ends with everything it started. What it leaves behind when it ends by itself stays.

    All of it runs on every core where this process's work does (`cores.settle`). `timed`: it is measured, so it does
    that in any case, and at the normal priority. `heavy`: it computes, so a person's programs go first; the same holds
    for every compiler it starts. `bound`: it ends with this process, however that ends. A program must not go on
    rendering, or compiling into a tree, when the lock it was started under is free again."""

    _job = None

    def __init__(self, arguments: list[str], timed: bool = False, heavy: bool = False, bound: bool = False, **options):
        if os.name != "nt":
            # A bound one stays in the terminal's group: an interrupt reaches it and all it started, and `stop` ends it
            # alone. Of several in a row each in a session of its own, the innermost would hear of none.
            self._leads = not bound
            super().__init__(arguments, **options, start_new_session=not bound)
            return
        options["creationflags"] = options.get("creationflags", 0) | CREATE_SUSPENDED
        super().__init__(arguments, **options)  # it has not begun yet: nothing it starts can be missed
        kernel, native = _system()
        job = kernel.CreateJobObjectW(None, None)
        spreads = timed or cores.spreads()
        if spreads:
            cores.spread(int(self._handle), cores.NORMAL if timed else cores.BELOW_NORMAL if heavy else None)
        if job:
            job = subprocess.Handle(job)  # closed with the last one who holds it
            # A program that asks to start another outside every job may do so, as it could without this one.
            _limit(kernel, job, BREAKAWAY_OK | (KILL_ON_CLOSE if bound else 0))
            port = kernel.CreateIoCompletionPort(NO_FILE, None, 0, 1) if spreads else None
            if port:  # JobObjectAssociateCompletionPortInformation (7): a key of ours, and the port
                kernel.SetInformationJobObject(int(job), 7, struct.pack("<2Q", 0, port), 16)
            if kernel.AssignProcessToJobObject(int(job), int(self._handle)):
                self._job = job
                if port:
                    threading.Thread(target=_spread_all, args=(kernel, port, timed), daemon=True).start()
            elif port:
                kernel.CloseHandle(port)
        if native.NtResumeProcess(int(self._handle)):  # a status: 0 is success
            self.kill()
            raise OSError(f"{arguments[0]}: could not be started")

    def __exit__(self, kind, value, trace) -> None:
        if kind:  # whoever waited for it was interrupted, or has waited long enough
            self.stop()
        super().__exit__(kind, value, trace)

    def wait(self, timeout: float | None = None) -> int:
        code = super().wait(timeout)
        if self._job:
            _limit(_system()[0], self._job, BREAKAWAY_OK)  # it ended by itself: what it left behind stays
        return code

    def worked(self) -> float | None:
        """The seconds of processor time that it and all it started have used. None where the system does not count
        them together."""
        import ctypes

        counted = ctypes.create_string_buffer(48)  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION (1): user, kernel, ...
        if not self._job or not _system()[0].QueryInformationJobObject(int(self._job), 1, counted, len(counted), None):
            return None
        return sum(struct.unpack_from("<2q", counted)) / 1e7

    def stop(self) -> None:
        """Ends it and everything it started, and waits for its end."""
        if os.name != "nt":
            if not self._leads:
                self.kill()
            elif self.returncode is None:  # nobody has asked how it ended, so its number still is its group's
                with contextlib.suppress(OSError):
                    os.killpg(self.pid, signal.SIGKILL)
        elif not (self._job and _system()[0].TerminateJobObject(int(self._job), 1)):
            self.kill()  # the system refused it a job
        try:
            self.wait(timeout=ENDING)
        except subprocess.TimeoutExpired:
            pass
