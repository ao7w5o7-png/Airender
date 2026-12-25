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
// Another process writes the dump: this executable once more, made at installation but suspended before its first
// instruction, and let go by the crash. The threads of the crashed process stand still while they are read, and one may
// hold any lock, the heap's or the loader's: a dump written in the process itself would wait for it for ever. The
// crashed thread only makes system calls, which need no lock and little stack, and waits for the writer about a minute
// and a half at most; when the writer is late or dies, the line says that there is no dump. The process that stands by
// takes 2 to 3 MB and no time, shows in the task manager under the same name, and ends with this one, however that
// ends. It never comes to main.
//
// While a dump is written, the process runs at high priority and its threads at normal priority at least: each has to
// run for a moment to be stopped and read, and one of low priority got to it only after a minute while every CPU was
// busy. The dump's comment names the priorities they had, and after a requested dump they have them again.

#include <filesystem>
#include <string_view>

namespace air
{

// Call once, first thing in main: makes the writer's process and installs the handlers (the process's unhandled
// exception filter, SIGABRT, the C runtime's invalid parameter and pure call handlers). Later calls change nothing
// and return what the first returned: false when the handler could not be installed, and on other platforms.
bool InstallCrashHandler(const std::filesystem::path& directory);

// Writes a dump of the running process now, the way a crash does but without an exception (diagnostics, tests).
// Its path, or empty when no handler is installed or the dump could not be written.
std::filesystem::path WriteCrashDump(std::string_view reason);

} // namespace air
