// air_crash_probe KIND DIRECTORY [DLL]: installs the crash handler (air/core/CrashHandler.h) with DIRECTORY (none
// for "-"), then crashes the way KIND says. CrashHandlerTests.cpp runs it with and without the handler and checks the
// exit codes, the line that names the dump and the dump. Most kinds crash while the process exits, with the task
// system's workers alive, as the applications do:
//
//   access-violation    the main thread writes through a null pointer
//   stack-overflow      the main thread recurses without end
//   abort               std::abort() (std::terminate and a failed AIR_CHECK end there)
//   cpp-exception       a C++ exception nothing catches
//   pure-call           a pure virtual function called
//   invalid-parameter   a C runtime function given an invalid parameter
//   static-destructor   a static's destructor crashes in exit()
//   task-at-exit        a task crashes while exit() waits for the workers
//   thread-at-exit      a thread crashes late in exit(), while the statics made before main are destroyed (the
//                       process must not end under the dump, nor with exit()'s code)
//   dll-detach          DLL (air_crash_probe_dll) crashes in DLL_PROCESS_DETACH, after ExitProcess ended the threads
//   thread-detach       DLL crashes in DLL_THREAD_DETACH, holding the loader lock while the other threads run
//   idle-thread         a thread of idle priority crashes while another one waits, as a driver's workers do
//   heap-lock           the main thread crashes inside the process's heap, holding its lock
//   pipe-read           the main thread crashes while another one waits for a pipe, as for what a compiler prints
//   loader-busy         threads start and DLL comes and goes all the time: dumps are asked for, then the main thread
//                       crashes
//   writer-ended        the main thread ends the process that stands by to write its dump, then crashes
//   full-pipe           the main thread calls abort() while stderr is a full pipe that nobody reads
//   two-threads         a second thread crashes in another way while the first one's dump is written
//   none                no crash: prints the id of that process and ends

#include "air/core/CrashHandler.h"
#include "air/core/TaskSystem.h"

#include <windows.h>
// After windows.h.
#include <crtdbg.h>
#include <tlhelp32.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <thread>

// NOLINTNEXTLINE(readability-identifier-naming): the C runtime's own name
extern "C" int __cdecl _purecall();

namespace
{

// Exit codes of its own, apart from the crashes'.
constexpr int kUsage = 64;
constexpr int kNoHandler = 65;
constexpr int kNoDll = 66;
constexpr int kNoDump = 67; // one that was asked for
constexpr int kNoWriter = 68;

constexpr int kDumpsAskedFor = 8; // of loader-busy, before it crashes

int* volatile gNull = nullptr; // read at run time: the compiler cannot see the crash coming
std::atomic<bool> gExiting{false};
std::atomic<bool> gCrashing{false};

void Crash()
{
    *gNull = 1;
}

int Recurse(int depth)
{
    volatile char frame[1024];
    frame[0] = char(depth);
    return Recurse(depth + 1) + frame[0];
}

struct CrashOnDestruction
{
    ~CrashOnDestruction() { Crash(); }
};

// Its destructor lets a task or a thread crash while exit() runs, and returns once it is crashing.
struct ExitSignal
{
    bool armed = true;

    ~ExitSignal()
    {
        if (!armed)
        {
            return;
        }
        gExiting = true;
        while (!gCrashing)
        {
            Sleep(1);
        }
        Sleep(100); // the exception reaches the handler meanwhile
    }
};

// Made before main: destroyed after everything made in main, the task system among them.
ExitSignal gLateExitSignal{.armed = false};

void CrashWhenExiting()
{
    while (!gExiting)
    {
        Sleep(1);
    }
    gCrashing = true;
    Crash();
}

// The process that stands by to write this one's dump: its only child. 0: none.
DWORD FindWriter()
{
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    PROCESSENTRY32W entry = {};
    entry.dwSize = sizeof(entry);
    DWORD writer = 0;
    for (BOOL more = Process32FirstW(snapshot, &entry); more && writer == 0; more = Process32NextW(snapshot, &entry))
    {
        const bool child = entry.th32ParentProcessID == GetCurrentProcessId();
        writer = child && _wcsicmp(entry.szExeFile, L"air_crash_probe.exe") == 0 ? entry.th32ProcessID : 0;
    }
    CloseHandle(snapshot);
    return writer;
}

// Threads that start and a library that comes and goes, until the process ends: at any moment some thread is inside the
// loader, with its locks.
void KeepLoaderBusy(const char* library)
{
    for (int i = 0; i < 4; ++i)
    {
        std::thread(
            [library]
            {
                for (;;)
                {
                    if (const HMODULE loaded = LoadLibraryA(library))
                    {
                        FreeLibrary(loaded);
                    }
                }
            })
            .detach();
        std::thread(
            []
            {
                for (;;)
                {
                    std::thread([] {}).join();
                }
            })
            .detach();
    }
}

bool CrashInDll(const char* path, DWORD reason)
{
    const HMODULE dll = LoadLibraryA(path);
    const auto crashIn = dll ? reinterpret_cast<void (*)(DWORD)>(GetProcAddress(dll, "AirCrashProbeIn")) : nullptr;
    if (!crashIn)
    {
        std::fprintf(stderr, "air_crash_probe: cannot load %s\n", path);
        return false;
    }
    crashIn(reason);
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    // No Windows Error Reporting (its dialog would hold the test up) and no message boxes from the debug runtime.
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: air_crash_probe KIND DIRECTORY [DLL]\n");
        return kUsage;
    }
    const std::string_view kind = argv[1];
    if (std::string_view(argv[2]) != "-" && !air::InstallCrashHandler(argv[2]))
    {
        return kNoHandler;
    }
    air::TaskSystem& tasks = air::TaskSystem::Global(); // workers, as in the applications
    if (kind == "access-violation")
    {
        Crash();
    }
    else if (kind == "stack-overflow")
    {
        return Recurse(0);
    }
    else if (kind == "abort")
    {
        std::abort();
    }
    else if (kind == "cpp-exception")
    {
        throw std::runtime_error("air_crash_probe");
    }
    else if (kind == "pure-call")
    {
        _purecall();
    }
    else if (kind == "invalid-parameter")
    {
        std::FILE* volatile none = nullptr;
        std::fclose(none);
    }
    else if (kind == "static-destructor")
    {
        static CrashOnDestruction crash;
    }
    else if (kind == "task-at-exit")
    {
        static ExitSignal signal; // made after the task system: destroyed before it, while the workers run
        tasks.Launch("CrashProbe.Crash", &CrashWhenExiting, {}, air::TaskPriority::Background);
    }
    else if (kind == "thread-at-exit")
    {
        gLateExitSignal.armed = true;
        std::thread(&CrashWhenExiting).detach();
    }
    else if (kind == "dll-detach" && argc > 3)
    {
        return CrashInDll(argv[3], DLL_PROCESS_DETACH) ? 0 : kNoDll;
    }
    else if (kind == "thread-detach" && argc > 3)
    {
        if (!CrashInDll(argv[3], DLL_THREAD_DETACH))
        {
            return kNoDll;
        }
        std::thread([] {}).join();
    }
    else if (kind == "idle-thread")
    {
        std::thread waiter(
            []
            {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
                Sleep(INFINITE);
            });
        waiter.detach();
        std::thread(
            []
            {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
                std::fputs("air_crash_probe: an idle thread crashes\n", stderr); // when, for timing the dump
                Crash();
            })
            .join();
    }
    else if (kind == "heap-lock")
    {
        HeapLock(GetProcessHeap());
        Crash();
    }
    else if (kind == "pipe-read")
    {
        HANDLE read = nullptr;
        HANDLE write = nullptr;
        CreatePipe(&read, &write, nullptr, 0);
        std::thread(
            [read]
            {
                char byte = 0;
                DWORD count = 0;
                ReadFile(read, &byte, 1, &count, nullptr);
            })
            .detach();
        Sleep(100); // it waits by then
        Crash();
    }
    else if (kind == "loader-busy" && argc > 3)
    {
        KeepLoaderBusy(argv[3]);
        for (int i = 0; i < kDumpsAskedFor; ++i)
        {
            if (air::WriteCrashDump("air_crash_probe").empty())
            {
                TerminateProcess(GetCurrentProcess(), kNoDump); // exit() would wait for the loader for long
            }
        }
        Crash();
    }
    else if (kind == "writer-ended")
    {
        const HANDLE writer = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, FindWriter());
        if (!writer)
        {
            return kNoWriter;
        }
        TerminateProcess(writer, 1);
        WaitForSingleObject(writer, INFINITE);
        Crash();
    }
    else if (kind == "full-pipe")
    {
        HANDLE read = nullptr;
        HANDLE write = nullptr;
        CreatePipe(&read, &write, nullptr, 1);
        DWORD mode = PIPE_NOWAIT; // only to fill it
        SetNamedPipeHandleState(write, &mode, nullptr, nullptr);
        for (DWORD written = 1; written != 0;)
        {
            WriteFile(write, "", 1, &written, nullptr);
        }
        mode = PIPE_WAIT;
        SetNamedPipeHandleState(write, &mode, nullptr, nullptr);
        SetStdHandle(STD_ERROR_HANDLE, write);
        std::abort();
    }
    else if (kind == "two-threads")
    {
        std::thread(
            []
            {
                while (!gCrashing)
                {
                    Sleep(1);
                }
                Sleep(10); // the first is with its writer
                std::FILE* volatile none = nullptr;
                std::fclose(none);
            })
            .detach();
        gCrashing = true;
        Crash();
    }
    else if (kind == "none")
    {
        std::printf("%lu\n", FindWriter());
    }
    else
    {
        std::fprintf(stderr, "air_crash_probe: unknown kind '%s'\n", argv[1]);
        return kUsage;
    }
    return 0;
}
