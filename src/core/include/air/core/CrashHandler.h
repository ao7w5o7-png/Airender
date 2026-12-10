#pragma once

// CPU crash dumps (docs/architecture.md §9.3). After InstallCrashHandler() a crash of the process writes a minidump
// to <directory>/<exe>-<date>-<time>-<pid>.dmp and prints one line naming it (stderr, and the debugger's output),
// then the process ends as it would have without the handler, with the same exit code. A crash is an unhandled
// exception on any thread (an access violation, a stack overflow, ...), also while statics are destroyed or DLLs
// detach at exit, or one of the C runtime's fatal errors: abort() (std::terminate, a failed AIR_CHECK), an invalid
// parameter, a pure virtual call. Windows only: elsewhere nothing is installed.
//
// The dump holds every thread's stack and registers with the memory they point to, the executable's globals, the
// threads' and the process's environment blocks, the memory map, the handles and the modules (also those unloaded):
// a debugger shows every thread's stack and the crashing frame's locals, given the PDBs next to the executables.
//
// A thread made at installation writes the dumps while the crashing thread waits (it may have no stack left, and
// the writer suspends it with the others). It is the one thread the engine makes outside the task system: it runs no
// work and must not depend on the scheduler, which may be what crashed or be gone at exit. Where it cannot write
// (the loader's shutdown, after ExitProcess ended every other thread; a crash in a DLL's notification, which holds
// the loader lock the writer would wait for) the crashing thread writes the dump itself. The handlers' own code
// neither allocates nor takes a lock; MiniDumpWriteDump does (the process heap, the loader lock, which it is only
// given once it is free), and a crashed thread waits for the writer at most a minute. While a dump is written, the
// threads below normal priority run at normal priority: it reads every thread's registers, which a thread of idle
// priority (a driver's worker) gave only after a minute while every CPU was busy. The dump's comment names them, and
// after a requested dump they get their priorities back.

#include <filesystem>
#include <string_view>

namespace air
{

// Call once, first thing in main: makes the writer thread and installs the handlers (the process's unhandled
// exception filter, SIGABRT, the C runtime's invalid parameter and pure call handlers). Later calls change nothing
// and return what the first returned: false when the handler could not be installed, and on other platforms.
bool InstallCrashHandler(const std::filesystem::path& directory);

// Writes a dump of the running process now, the way a crash does but without an exception (diagnostics, tests).
// Its path, or empty when no handler is installed or the dump could not be written.
std::filesystem::path WriteCrashDump(std::string_view reason);

} // namespace air
