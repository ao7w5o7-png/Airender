"""A command together with everything it starts.

What has to be stopped (a build that hangs, a session at its limit) ends whole, and nothing of anybody else with
it: other agents run programs of the same name. On Windows a command runs in a job of its own, and the system
counts into it whatever the command starts, also what outlives the one that started it. `taskkill /T` follows the
numbers of parents instead: on a machine that starts processes all the time that took half a minute, and inside an
agent's sandbox it was refused, so what a stopped command had started went on (2026-12-23). Elsewhere a command
leads a process group of its own.
"""

from __future__ import annotations

import contextlib
import os
import signal
import struct
import subprocess

CREATE_SUSPENDED = 0x4
BREAKAWAY_OK = 0x800  # JOB_OBJECT_LIMIT_BREAKAWAY_OK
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
    native.NtResumeProcess.argtypes = [wintypes.HANDLE]
    return kernel, native


class Command(subprocess.Popen):
    """A process that `stop` ends with everything it started. What it leaves behind when it ends by itself stays."""

    _job = None

    def __init__(self, arguments: list[str], **options):
        if os.name != "nt":
            super().__init__(arguments, **options, start_new_session=True)
            return
        options["creationflags"] = options.get("creationflags", 0) | CREATE_SUSPENDED
        super().__init__(arguments, **options)  # it has not begun yet: nothing it starts can be missed
        kernel, native = _system()
        job = kernel.CreateJobObjectW(None, None)
        if job:
            job = subprocess.Handle(job)  # closed with the last one who holds it
            # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (9) with nothing set but its flags: a program that asks to
            # start another outside every job may do so, as it could without this one.
            limits = struct.pack("<2q I4x 2Q I4x Q 2I 6Q 4Q", 0, 0, BREAKAWAY_OK, *[0] * 16)
            kernel.SetInformationJobObject(int(job), 9, limits, len(limits))
            if kernel.AssignProcessToJobObject(int(job), int(self._handle)):
                self._job = job
        if native.NtResumeProcess(int(self._handle)):  # a status: 0 is success
            self.kill()
            raise OSError(f"{arguments[0]}: could not be started")

    def stop(self) -> None:
        """Ends it and everything it started, and waits for its end."""
        if os.name != "nt":
            if self.returncode is None:  # nobody has asked how it ended, so its number still is its group's
                with contextlib.suppress(OSError):
                    os.killpg(self.pid, signal.SIGKILL)
        elif not (self._job and _system()[0].TerminateJobObject(int(self._job), 1)):
            self.kill()  # the system refused it a job
        try:
            self.wait(timeout=ENDING)
        except subprocess.TimeoutExpired:
            pass
