#include "air/core/CrashHandler.h"

#if defined(_WIN32)

#include "air/core/Log.h"
#include "air/core/Types.h"

#include <windows.h>
// After windows.h.
#include <dbghelp.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <format>
#include <iterator>
#include <mutex>
#include <span>
#include <string>
#include <system_error>

namespace air
{

namespace
{

constexpr DWORD kStatusFatalAppExit = 0x40000015;        // STATUS_FATAL_APP_EXIT: what abort() reports
constexpr DWORD kStatusInvalidCrtParameter = 0xC0000417; // STATUS_INVALID_CRUNTIME_PARAMETER
constexpr DWORD kCppException = 0xE06D7363;              // an exception thrown by C++ code
constexpr DWORD kStatusFailFast = 0xC0000409;            // how the C runtime ends a process after its fatal errors

// How long a crashed thread waits for its writer to start, how long the writer may take (a dump of a large process
// takes seconds) before it lets the process go, how long either then waits for the other, and how long the rest of the
// process waits for the crashed thread to end it with its exception's code once the dump is written.
constexpr DWORD kStartLimitMs = 30000;
constexpr DWORD kWriteLimitMs = 60000;
constexpr DWORD kGraceMs = 5000;
constexpr DWORD kCrashLimitMs = kStartLimitMs + kWriteLimitMs + 3 * kGraceMs; // all of a crash's dump
constexpr DWORD kCrashExitWaitMs = 10000;
constexpr DWORD kLookMs = 5; // between two looks at what the other process says

// What a dump holds: no full memory, yet a debugger shows every thread's stack and the crashing frame's locals.
constexpr auto kDumpType = MINIDUMP_TYPE(MiniDumpWithIndirectlyReferencedMemory | // what the stacks point to
                                         MiniDumpWithDataSegs |                   // globals, the executable's only
                                         MiniDumpWithThreadInfo |                 // start addresses, times, priorities
                                         MiniDumpWithProcessThreadData | // the PEB and TEBs: loader, TLS, errors
                                         MiniDumpWithFullMemoryInfo |    // the map: was a faulting address mapped
                                         MiniDumpWithUnloadedModules |   // a call into a DLL that is gone
                                         MiniDumpWithHandleData |        // what waiting threads wait for
                                         MiniDumpIgnoreInaccessibleMemory);

// The argument that makes this executable a writer. The name of the request's memory follows it.
constexpr wchar_t kWriterArgument[] = L" --air-crash-writer ";

struct ThreadPriority
{
    DWORD threadId;
    int priority;
};

// One dump, in memory two processes share: the one whose dump it is asks, and the writer answers.
struct Request
{
    DWORD size;                    // sizeof(Request): an executable replaced since does not write for this one
    DWORD processId;               // whose dump
    DWORD threadId;                // the thread that crashed or asked; 0: nobody has asked yet
    EXCEPTION_POINTERS* exception; // in that process; null: a requested dump, without an exception
    EXCEPTION_RECORD record;       // the exception's
    DWORD exitCode;                // what the crash ends the process with
    DWORD64 executableBase;
    unsigned number; // among the process's dumps: file names after the first get it
    char reason[128];
    wchar_t directory[MAX_PATH]; // absolute, ends with a separator
    wchar_t name[64];            // the executable's file name without its extension

    volatile LONG begun;    // the writer runs, and limits its time itself
    volatile LONG stopped;  // it holds the process's threads, and has raised their priorities
    volatile LONG answered; // it is done, and `written`, `path` and `line` say with what
    volatile LONG printed;  // the asking thread has said so, too
    bool written;
    wchar_t path[MAX_PATH]; // the file
    char line[1024];        // what to say about it

    // What the writer raised, as it was before.
    DWORD priorityClass; // 0: nothing yet
    unsigned raisedCount;
    ThreadPriority raised[256];
};

// A process that writes one dump: this executable once more, held before its first instruction until it is wanted.
struct Writer
{
    HANDLE memory;
    Request* request;
    HANDLE process;
    HANDLE thread; // its first, suspended
};

// ntdll's NtSuspendProcess and NtResumeProcess: all threads of a process at once.
using ProcessCall = LONG(NTAPI*)(HANDLE);

ProcessCall FindProcessCall(const char* name)
{
    return reinterpret_cast<ProcessCall>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), name));
}

// Everything the handlers use is fixed in size and trivially destructible: never torn down, it stays intact while
// statics are destroyed and DLLs detach.
struct State
{
    wchar_t executable[1024];
    wchar_t directory[MAX_PATH];
    wchar_t name[64];
    HANDLE job;       // the writers': it closes with this process, however that ends, and ends them
    Writer standby;   // the writer of the crash that ends the process
    HANDLE crashDone; // manual-reset: the dump of that crash is written, or given up
    ProcessCall resume;
    LPTOP_LEVEL_EXCEPTION_FILTER previousFilter;
    std::atomic<unsigned> asked; // dumps so far
};

State gState;
std::mutex gRequestedDump;       // one at a time: each gives the threads the priorities back that it found
std::atomic<int> gInstalled{0};  // 1 installed, -1 failed
std::atomic<DWORD> gCrashing{0}; // the thread whose crash ends the process

// ---------------------------------------------------------------------------------------------------
// Text without allocating
// ---------------------------------------------------------------------------------------------------

template <typename Char, size_t N> void Copy(Char (&out)[N], std::basic_string_view<Char> text)
{
    const size_t size = std::min(text.size(), N - 1);
    std::memcpy(out, text.data(), size * sizeof(Char));
    out[size] = 0;
}

// One line of text in its caller's buffer: a thread that overflowed its stack has no room for one.
class Line
{
public:
    template <size_t N> explicit Line(char (&text)[N]) : mText(text), mRoom(N - 1) { mText[0] = 0; }
    Line& operator<<(const char* text)
    {
        while (*text && mSize < mRoom)
        {
            mText[mSize++] = *text++;
        }
        mText[mSize] = 0;
        return *this;
    }
    Line& operator<<(const wchar_t* text)
    {
        const int written =
            WideCharToMultiByte(CP_UTF8, 0, text, -1, mText + mSize, int(mRoom + 1 - mSize), nullptr, nullptr);
        mSize += written > 0 ? size_t(written) - 1 : 0; // without its terminating zero
        mText[mSize] = 0;
        return *this;
    }
    Line& Decimal(u64 value)
    {
        char digits[24];
        size_t first = sizeof(digits) - 1;
        digits[first] = 0;
        do
        {
            digits[--first] = char('0' + value % 10);
            value /= 10;
        } while (value != 0);
        return *this << digits + first;
    }
    Line& Signed(i64 value) { return value < 0 ? (*this << "-").Decimal(u64(0) - u64(value)) : Decimal(u64(value)); }
    Line& Hex(u64 value, int digits)
    {
        *this << "0x";
        for (int shift = (digits - 1) * 4; shift >= 0; shift -= 4)
        {
            const char digit[2] = {"0123456789ABCDEF"[(value >> shift) & 0xF], 0};
            *this << digit;
        }
        return *this;
    }

private:
    char* mText;
    size_t mRoom;
    size_t mSize = 0;
};

const char* ExceptionName(DWORD code)
{
    switch (code)
    {
    case EXCEPTION_ACCESS_VIOLATION: return "access violation";
    case EXCEPTION_STACK_OVERFLOW: return "stack overflow";
    case EXCEPTION_ILLEGAL_INSTRUCTION: return "illegal instruction";
    case EXCEPTION_PRIV_INSTRUCTION: return "privileged instruction";
    case EXCEPTION_IN_PAGE_ERROR: return "in-page error";
    case EXCEPTION_INT_DIVIDE_BY_ZERO: return "integer division by zero";
    case EXCEPTION_DATATYPE_MISALIGNMENT: return "misaligned data";
    case EXCEPTION_BREAKPOINT: return "breakpoint";
    case kCppException: return "C++ exception";
    case kStatusFatalAppExit: return "fatal application exit";
    case kStatusInvalidCrtParameter: return "invalid C runtime parameter";
    default: return "exception";
    }
}

// "<reason>[: <exception> (0x...) [reading 0x...] at 0x...], thread N"
void Describe(Line& line, const char* reason, const EXCEPTION_RECORD* record, DWORD threadId)
{
    line << reason;
    if (record)
    {
        line << ": " << ExceptionName(record->ExceptionCode) << " (";
        line.Hex(record->ExceptionCode, 8) << ")";
        if ((record->ExceptionCode == EXCEPTION_ACCESS_VIOLATION || record->ExceptionCode == EXCEPTION_IN_PAGE_ERROR) &&
            record->NumberParameters >= 2)
        {
            const ULONG_PTR operation = record->ExceptionInformation[0];
            line << (operation == 0 ? " reading " : operation == 8 ? " executing " : " writing ");
            line.Hex(record->ExceptionInformation[1], 16);
        }
        line << " at ";
        line.Hex(u64(reinterpret_cast<uintptr_t>(record->ExceptionAddress)), 16);
    }
    line << ", thread ";
    line.Decimal(threadId);
}

// The process goes on after a requested dump: as it was before. (After a crash it ends, its crashed thread first, which
// must keep running.)
void RestorePriorities(const Request& request, HANDLE process)
{
    if (request.exception)
    {
        return;
    }
    for (const ThreadPriority& before : std::span(request.raised, request.raisedCount))
    {
        if (const HANDLE thread = OpenThread(THREAD_SET_LIMITED_INFORMATION, FALSE, before.threadId))
        {
            SetThreadPriority(thread, before.priority);
            CloseHandle(thread);
        }
    }
    if (request.priorityClass != 0)
    {
        SetPriorityClass(process, request.priorityClass);
    }
}

// Lets a process go whose writer comes to an early end: WriteDump has stopped it, and MiniDumpWriteDump perhaps too.
void LetGo(Request& request, HANDLE process, ProcessCall resume)
{
    if (ReadAcquire(&request.stopped) != 0)
    {
        RestorePriorities(request, process);
        resume(process);
        resume(process);
        InterlockedExchange(&request.stopped, 0);
    }
}

// ---------------------------------------------------------------------------------------------------
// The writer's process
// ---------------------------------------------------------------------------------------------------

struct Writing
{
    Request* request;
    HANDLE process; // whose dump
    HANDLE asking;  // its thread that waits for it
    HANDLE thread;  // the one of this process that writes
    ProcessCall suspend;
    ProcessCall resume;
};

Writing gWriting;

// At once: no library has anything to say when a writer ends.
[[noreturn]] void EndWriter(UINT code)
{
    TerminateProcess(GetCurrentProcess(), code);
    for (;;)
    {
        Sleep(INFINITE);
    }
}

// The writer ends before its time. The thread that asks sees it and lets its process go, unless this happens in the few
// milliseconds in which MiniDumpWriteDump has stopped that one too: hence it is done here already.
[[noreturn]] void EndWriterEarly(UINT code)
{
    LetGo(*gWriting.request, gWriting.process, gWriting.resume);
    EndWriter(code);
}

LONG WINAPI OnWriterCrash(EXCEPTION_POINTERS* exception)
{
    EndWriterEarly(exception->ExceptionRecord->ExceptionCode);
}

DWORD WINAPI LimitWriting(void*)
{
    Sleep(kWriteLimitMs);
    SuspendThread(gWriting.thread);
    if (ReadAcquire(&gWriting.request->answered) == 0)
    {
        EndWriterEarly(ERROR_TIMEOUT);
    }
    ResumeThread(gWriting.thread); // it limits the printing now
    return 0;
}

// Globals of the executable only (the engine is linked into it): the drivers' and runtimes' would make the dump many
// times larger.
BOOL CALLBACK IncludeExecutableGlobalsOnly(void*, PMINIDUMP_CALLBACK_INPUT input, PMINIDUMP_CALLBACK_OUTPUT output)
{
    switch (input->CallbackType)
    {
    case IncludeModuleCallback:
        ResumeThread(gWriting.asking); // MiniDumpWriteDump stopped it too, and has read its registers by now
        return TRUE;
    case IncludeThreadCallback:
    case ThreadCallback:
    case ThreadExCallback: return TRUE;
    case ModuleCallback:
        if (input->Module.BaseOfImage != gWriting.request->executableBase)
        {
            output->ModuleWriteFlags &= ~ULONG(ModuleWriteDataSeg);
        }
        return TRUE;
    default: return FALSE;
    }
}

// MiniDumpWriteDump makes every thread run a moment of kernel code (its suspension, the reading of its registers), and
// a thread gets that moment only when no thread of higher priority wants the processor: with every processor busy,
// reading one of idle priority took a minute, and a process that runs below normal priority waits so for all of its
// threads. While its dump is written the process therefore runs at high priority, as its writer does, and its threads
// below normal priority at normal priority. The dump's comment says what they had before.
void RaisePriorities()
{
    Request& request = *gWriting.request;
    request.priorityClass = GetPriorityClass(gWriting.process);
    SetPriorityClass(gWriting.process, HIGH_PRIORITY_CLASS);
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    THREADENTRY32 entry = {};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Thread32First(snapshot, &entry); more && request.raisedCount < std::size(request.raised);
         more = Thread32Next(snapshot, &entry))
    {
        constexpr DWORD kAccess = THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION;
        const bool its = entry.th32OwnerProcessID == request.processId;
        if (const HANDLE thread = its ? OpenThread(kAccess, FALSE, entry.th32ThreadID) : nullptr)
        {
            const int priority = GetThreadPriority(thread); // THREAD_PRIORITY_ERROR_RETURN when it fails
            if (priority < THREAD_PRIORITY_NORMAL)
            {
                request.raised[request.raisedCount++] = {entry.th32ThreadID, priority};
                SetThreadPriority(thread, THREAD_PRIORITY_NORMAL);
            }
            CloseHandle(thread);
        }
    }
    CloseHandle(snapshot);
}

// <directory><name>-<yyyymmdd>-<hhmmss>-<pid>[-<n>].dmp
std::wstring DumpPath(const Request& request)
{
    SYSTEMTIME time = {};
    GetLocalTime(&time);
    return std::format(L"{}{}-{:04}{:02}{:02}-{:02}{:02}{:02}-{}{}.dmp", request.directory, request.name, time.wYear,
                       time.wMonth, time.wDay, time.wHour, time.wMinute, time.wSecond, request.processId,
                       request.number > 1 ? std::format(L"-{}", request.number) : std::wstring());
}

// A dump's file goes with its handle, however this process ends, until the dump is complete.
bool KeepFile(HANDLE file, bool keep)
{
    FILE_DISPOSITION_INFO disposition = {!keep};
    return SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition)) != FALSE;
}

// Writes the request's dump and the line that names it.
void WriteDump()
{
    // First of all the process stands still: its other threads as close to the crash as can be. MiniDumpWriteDump stops
    // them too, but only after it has begun to read: it fails when a library or a thread comes or goes meanwhile. The
    // thread that asks waits anyway: it is let go, to see it when this process comes to a sudden end.
    Request& request = *gWriting.request;
    InterlockedExchange(&request.stopped, 1);
    gWriting.suspend(gWriting.process);
    ResumeThread(gWriting.asking);

    std::error_code ignored;
    std::filesystem::create_directories(request.directory, ignored);
    Copy(request.path, std::wstring_view(DumpPath(request)));
    DWORD error = 0;
    const HANDLE file = CreateFileW(request.path, GENERIC_WRITE | DELETE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
    {
        error = GetLastError();
    }
    else
    {
        KeepFile(file, false);
        RaisePriorities();
        std::string comment =
            std::format("While this dump was written the process ran at high priority and its threads "
                        "at normal priority at least. Before, its priority class was 0x{:X}",
                        request.priorityClass);
        for (const ThreadPriority& before : std::span(request.raised, request.raisedCount))
        {
            comment += std::format(", thread {}'s priority {}", before.threadId, before.priority);
        }
        MINIDUMP_EXCEPTION_INFORMATION exception = {request.threadId, request.exception, TRUE};
        MINIDUMP_USER_STREAM stream = {CommentStreamA, ULONG(comment.size() + 1), comment.data()};
        MINIDUMP_USER_STREAM_INFORMATION streams = {1, &stream};
        MINIDUMP_CALLBACK_INFORMATION callback = {&IncludeExecutableGlobalsOnly, nullptr};
        request.written = MiniDumpWriteDump(gWriting.process, request.processId, file, kDumpType,
                                            request.exception ? &exception : nullptr, &streams, &callback) &&
                          KeepFile(file, true);
        error = request.written ? 0 : GetLastError();
        CloseHandle(file);
    }
    RestorePriorities(request, gWriting.process);
    gWriting.resume(gWriting.process);
    InterlockedExchange(&request.stopped, 0);

    Line line(request.line);
    Describe(line << (request.exception ? "[fatal][Crash] " : "[info][Crash] "), request.reason,
             request.exception ? &request.record : nullptr, request.threadId);
    for (const ThreadPriority& before : std::span(request.raised, request.raisedCount))
    {
        if (before.threadId == request.threadId)
        {
            line << " (priority ";
            line.Signed(before.priority) << ")";
        }
    }
    if (request.written)
    {
        line << ": crash dump written to " << request.path;
    }
    else
    {
        line << ": no crash dump, writing " << request.path << " failed (error ";
        line.Hex(error, 8) << ")";
    }
    line << "\n";
    InterlockedExchange(&request.answered, 1);
    OutputDebugStringA(request.line);
}

// A crashed thread still has to print the line: for ever, when that goes into a full pipe whose reader waits for the
// process to end. Then this ends it, with the code it would have ended with. What the process does once the line is
// printed is its own affair again (a debugger may be asked for).
void LimitPrinting()
{
    const Request& request = *gWriting.request;
    const ULONGLONG start = GetTickCount64();
    while (ReadAcquire(&request.printed) == 0 && WaitForSingleObject(gWriting.process, kLookMs) == WAIT_TIMEOUT)
    {
        if (GetTickCount64() - start > kGraceMs)
        {
            TerminateProcess(gWriting.process, request.exitCode);
        }
    }
}

// The whole life of a writer's process, from the initialization of its libraries' statics on: neither the program's
// own statics nor its main ever run in it.
[[noreturn]] void RunWriter(const wchar_t* memoryName)
{
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX); // no window when it crashes itself
    const HANDLE memory = OpenFileMappingW(FILE_MAP_WRITE, FALSE, memoryName);
    auto* request = memory ? static_cast<Request*>(MapViewOfFile(memory, FILE_MAP_WRITE, 0, 0, 0)) : nullptr;
    if (!request || request->size != sizeof(Request) || request->threadId == 0)
    {
        EndWriter(ERROR_INVALID_DATA);
    }
    gWriting.request = request;
    gWriting.process =
        OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ | PROCESS_DUP_HANDLE | PROCESS_SUSPEND_RESUME |
                        PROCESS_SET_INFORMATION | PROCESS_TERMINATE | SYNCHRONIZE,
                    FALSE, request->processId);
    gWriting.asking = OpenThread(THREAD_SUSPEND_RESUME, FALSE, request->threadId);
    gWriting.thread = OpenThread(THREAD_SUSPEND_RESUME, FALSE, GetCurrentThreadId());
    gWriting.suspend = FindProcessCall("NtSuspendProcess");
    gWriting.resume = FindProcessCall("NtResumeProcess");
    SetUnhandledExceptionFilter(&OnWriterCrash);
    // Nothing is stopped that could not be let go again.
    if (!gWriting.process || !gWriting.asking || !gWriting.suspend || !gWriting.resume ||
        !CreateThread(nullptr, 0, &LimitWriting, nullptr, 0, nullptr))
    {
        EndWriter(GetLastError());
    }
    InterlockedExchange(&request->begun, 1);
    WriteDump();
    if (request->exception)
    {
        LimitPrinting();
    }
    EndWriter(0);
}

// The name of the request's memory when this process was started as a writer, else null.
const wchar_t* WriterMemoryName()
{
    const wchar_t* command = GetCommandLineW(); // "<executable>" --air-crash-writer <name>
    command = *command == L'"' ? std::wcschr(command + 1, L'"') : nullptr;
    constexpr size_t kLength = std::size(kWriterArgument) - 1;
    return command && std::wcsncmp(command + 1, kWriterArgument, kLength) == 0 ? command + 1 + kLength : nullptr;
}

// ---------------------------------------------------------------------------------------------------
// The process whose dump is written
// ---------------------------------------------------------------------------------------------------

void Close(Writer& writer)
{
    if (writer.request)
    {
        UnmapViewOfFile(writer.request);
    }
    for (const HANDLE handle : {writer.memory, writer.process, writer.thread})
    {
        if (handle)
        {
            CloseHandle(handle);
        }
    }
    writer = {};
}

// Makes a writer's process, which waits suspended. Never on a thread that crashed: this takes locks of the process, the
// heap's and the loader's.
bool MakeWriter(Writer& writer)
{
    LARGE_INTEGER ticks = {};
    QueryPerformanceCounter(&ticks);
    const std::wstring name = std::format(L"Local\\air-crash-{}-{}", GetCurrentProcessId(), ticks.QuadPart);
    writer.memory = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Request), name.c_str());
    writer.request = writer.memory
                         ? static_cast<Request*>(MapViewOfFile(writer.memory, FILE_MAP_WRITE, 0, 0, sizeof(Request)))
                         : nullptr;
    // In the job from its first moment: a writer never outlives this process.
    alignas(std::max_align_t) std::byte room[256];
    SIZE_T size = sizeof(room);
    const auto attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(room);
    if (writer.request && InitializeProcThreadAttributeList(attributes, 1, 0, &size))
    {
        Request& request = *writer.request; // zero so far
        request.size = sizeof(Request);
        request.processId = GetCurrentProcessId();
        request.executableBase = DWORD64(reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr)));
        Copy(request.directory, std::wstring_view(gState.directory));
        Copy(request.name, std::wstring_view(gState.name));

        STARTUPINFOEXW startup = {};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_FORCEOFFFEEDBACK; // the pointer does not show that something starts
        startup.lpAttributeList = attributes;
        std::wstring command = std::format(L"\"{}\"{}{}", gState.executable, kWriterArgument, name);
        PROCESS_INFORMATION process = {};
        if (UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, static_cast<void*>(&gState.job),
                                      sizeof(gState.job), nullptr, nullptr) &&
            CreateProcessW(gState.executable, command.data(), nullptr, nullptr, FALSE,
                           CREATE_SUSPENDED | DETACHED_PROCESS | HIGH_PRIORITY_CLASS | EXTENDED_STARTUPINFO_PRESENT,
                           nullptr, nullptr, &startup.StartupInfo, &process))
        {
            writer.process = process.hProcess;
            writer.thread = process.hThread;
        }
        DeleteProcThreadAttributeList(attributes);
    }
    if (!writer.process)
    {
        AIR_LOG(Error, "Crash", "crash dumps: no process to write them (error {})", GetLastError());
        Close(writer);
    }
    return writer.process != nullptr;
}

void PrintLine(const char* line)
{
    DWORD written = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), line, DWORD(std::strlen(line)), &written, nullptr);
}

// What a crash ends the process with: the exception's code, unless the C runtime ends it.
DWORD ExitCode(DWORD exceptionCode)
{
    switch (exceptionCode)
    {
    case kStatusInvalidCrtParameter: return kStatusFailFast; // OnInvalidParameter
    case kStatusFatalAppExit:
    case kCppException: return (_set_abort_behavior(0, 0) & _CALL_REPORTFAULT) != 0 ? kStatusFailFast : 3; // abort()
    default: return exceptionCode;
    }
}

// Waits until the writer gives the sign, for so long at most. False: it did not, or ended before.
bool WaitForSign(const Writer& writer, const volatile LONG& sign, DWORD limitMs)
{
    const ULONGLONG start = GetTickCount64();
    while (ReadAcquire(&sign) == 0 && GetTickCount64() - start < limitMs)
    {
        if (WaitForSingleObject(writer.process, kLookMs) != WAIT_TIMEOUT)
        {
            break;
        }
    }
    return ReadAcquire(&sign) != 0;
}

// Has the writer write the calling thread's dump and waits for it. It gets by with calls that go straight into the
// kernel and with little stack: a thread that crashed may hold any lock of the process, the heap's or the loader's, and
// may have used up its stack.
bool Write(const Writer& writer, EXCEPTION_POINTERS* exception, std::string_view reason)
{
    Request& request = *writer.request;
    request.exception = exception;
    if (exception)
    {
        request.record = *exception->ExceptionRecord;
        request.exitCode = ExitCode(request.record.ExceptionCode);
    }
    request.number = ++gState.asked;
    Copy(request.reason, reason);
    request.threadId = GetCurrentThreadId();
    ResumeThread(writer.thread);
    if (!WaitForSign(writer, request.begun, kStartLimitMs) ||
        !WaitForSign(writer, request.answered, kWriteLimitMs + kGraceMs))
    {
        TerminateProcess(writer.process, ERROR_TIMEOUT); // one that has ended keeps its code
        WaitForSingleObject(writer.process, kGraceMs);
        LetGo(request, GetCurrentProcess(), gState.resume);
        DWORD code = 0;
        GetExitCodeProcess(writer.process, &code);
        Line line(request.line);
        Describe(line << (exception ? "[fatal][Crash] " : "[error][Crash] "), request.reason,
                 exception ? &request.record : nullptr, request.threadId);
        line << ": no crash dump, its writer ";
        if (code == ERROR_TIMEOUT)
        {
            line << "did not finish in time\n";
        }
        else
        {
            (line << "ended with code ").Hex(code, 8) << "\n";
        }
        request.written = false;
    }
    PrintLine(request.line);
    InterlockedExchange(&request.printed, 1);
    return request.written;
}

// Another thread crashed first: once its dump is written it ends the process, with its exception's code.
void WaitForFirstCrash()
{
    WaitForSingleObject(gState.crashDone, kCrashLimitMs);
    Sleep(kCrashExitWaitMs);
}

// The dump of a crash of the calling thread. Returns once it is written or given up; the process then ends.
void DumpCrash(EXCEPTION_POINTERS* exception, const char* reason)
{
    const DWORD self = GetCurrentThreadId();
    DWORD first = 0;
    if (!gCrashing.compare_exchange_strong(first, self))
    {
        if (first != self)
        {
            WaitForFirstCrash();
        }
        return; // or this thread crashed again while its crash was handled
    }
    Write(gState.standby, exception, reason);
    SetEvent(gState.crashDone);
}

// ---------------------------------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------------------------------

LONG WINAPI OnUnhandledException(EXCEPTION_POINTERS* exception)
{
    // Little stack is used on this thread: after a stack overflow it has only what the system left it.
    DumpCrash(exception, "unhandled exception");
    // Then what would have happened without the handler (the C runtime's filter ends an uncaught C++ exception
    // with std::terminate).
    return gState.previousFilter ? gState.previousFilter(exception) : EXCEPTION_CONTINUE_SEARCH;
}

// A fatal error the C runtime reports without an exception: an exception record of our own makes this call the
// dump's exception context, so that a debugger opens on the stack that failed.
void DumpRuntimeError(DWORD code, const char* reason)
{
    CONTEXT context = {};
    RtlCaptureContext(&context);
    EXCEPTION_RECORD record = {};
    record.ExceptionCode = code;
    record.ExceptionFlags = EXCEPTION_NONCONTINUABLE;
#if defined(_M_X64)
    record.ExceptionAddress = reinterpret_cast<void*>(context.Rip);
#elif defined(_M_ARM64)
    record.ExceptionAddress = reinterpret_cast<void*>(context.Pc);
#endif
    EXCEPTION_POINTERS pointers = {&record, &context};
    DumpCrash(&pointers, reason);
}

void __cdecl OnAbort(int)
{
    DumpRuntimeError(kStatusFatalAppExit, "abort() (std::terminate, a failed AIR_CHECK)");
    // abort() goes on to end the process as it would have.
}

void __cdecl OnPureCall()
{
    DumpRuntimeError(kStatusFatalAppExit, "pure virtual function call");
    // _purecall() calls abort() next (whose handler writes nothing more).
}

void __cdecl OnInvalidParameter(const wchar_t*, const wchar_t*, const wchar_t*, unsigned, uintptr_t)
{
    DumpRuntimeError(kStatusInvalidCrtParameter, "invalid parameter passed to a C runtime function");
    __fastfail(FAST_FAIL_INVALID_ARG); // what the default handler does: never back into the function
}

// Runs in exit(): while another thread's crash is dumped, the process must neither end under the writer nor with
// exit()'s code instead of the crash's (without the handler the crash would have ended it at once, with its own).
void __cdecl WaitForCrash()
{
    const DWORD crashing = gCrashing.load();
    if (crashing != 0 && crashing != GetCurrentThreadId())
    {
        WaitForFirstCrash();
    }
}

// Before the program's own statics are made: a writer's process does its work here and ends, whatever the program does
// first in its main. And exit() calls the functions given to atexit, statics' destructors among them, in the reverse
// order of their registration: registered here, WaitForCrash runs after all of them, as late as exit() allows.
// (Registered in InstallCrashHandler, it would run before the destructors of the statics made before main.)
#pragma warning(push)
#pragma warning(disable : 4073) // initializers put in library initialization area
#pragma init_seg(lib)
#pragma warning(pop)
struct AtStart
{
    AtStart()
    {
        if (const wchar_t* memoryName = WriterMemoryName())
        {
            RunWriter(memoryName);
        }
        std::atexit(&WaitForCrash);
    }
} gAtStart;

bool Install(const std::filesystem::path& directory)
{
    std::error_code error;
    std::wstring absolute = std::filesystem::absolute(directory, error).make_preferred().wstring();
    if (error || absolute.empty())
    {
        AIR_LOG(Error, "Crash", "crash dumps: no directory '{}' ({})", directory.string(), error.message());
        return false;
    }
    if (absolute.back() != L'\\')
    {
        absolute += L'\\';
    }
    // Room for the file name (<name>-<yyyymmdd>-<hhmmss>-<pid>-<n>.dmp).
    if (absolute.size() + std::size(gState.name) + 40 >= MAX_PATH)
    {
        AIR_LOG(Error, "Crash", "crash dumps: the directory's path is too long: '{}'", directory.string());
        return false;
    }
    Copy(gState.directory, std::wstring_view(absolute));
    GetModuleFileNameW(nullptr, gState.executable, DWORD(std::size(gState.executable)));
    Copy(gState.name, std::wstring_view(std::filesystem::path(gState.executable).stem().wstring()));

    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    gState.job = CreateJobObjectW(nullptr, nullptr);
    gState.crashDone = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    gState.resume = FindProcessCall("NtResumeProcess");
    if (!gState.job || !gState.crashDone || !gState.resume ||
        !SetInformationJobObject(gState.job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
    {
        AIR_LOG(Error, "Crash", "crash dumps: could not prepare their writer (error {})", GetLastError());
        return false;
    }
    if (!MakeWriter(gState.standby))
    {
        return false;
    }

    gState.previousFilter = SetUnhandledExceptionFilter(&OnUnhandledException);
    std::signal(SIGABRT, &OnAbort);
    _set_invalid_parameter_handler(&OnInvalidParameter);
    _set_purecall_handler(&OnPureCall);
    return true;
}

} // namespace

bool InstallCrashHandler(const std::filesystem::path& directory)
{
    if (const int installed = gInstalled.load(); installed != 0)
    {
        return installed > 0;
    }
    const bool installed = Install(directory);
    gInstalled.store(installed ? 1 : -1);
    return installed;
}

std::filesystem::path WriteCrashDump(std::string_view reason)
{
    std::filesystem::path path;
    if (gInstalled.load() > 0)
    {
        // By a writer of its own: the standby stays for a crash.
        const std::lock_guard one(gRequestedDump);
        Writer writer = {};
        if (MakeWriter(writer) && Write(writer, nullptr, reason))
        {
            path = writer.request->path;
        }
        Close(writer);
    }
    return path;
}

} // namespace air

#else

namespace air
{

bool InstallCrashHandler(const std::filesystem::path&)
{
    return false;
}

std::filesystem::path WriteCrashDump(std::string_view)
{
    return {};
}

} // namespace air

#endif
