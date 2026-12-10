#include "air/core/CrashHandler.h"

#if defined(_WIN32)

#include "air/core/Log.h"
#include "air/core/Types.h"

#include <windows.h>
// After windows.h.
#include <dbghelp.h>
#include <tlhelp32.h>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <intrin.h>
#include <iterator>
#include <string>
#include <system_error>

namespace air
{

namespace
{

// ntdll functions looked up at installation (each missing one disables what it serves).
// RtlDllShutdownInProgress: ExitProcess has ended the other threads and the loader detaches the DLLs.
// LdrLockLoaderLock / LdrUnlockLoaderLock: whether the loader lock can be taken without waiting.
using ShutdownInProgressFn = BOOLEAN(NTAPI*)();
using LockLoaderLockFn = LONG(NTAPI*)(ULONG flags, ULONG* disposition, void** cookie);
using UnlockLoaderLockFn = LONG(NTAPI*)(ULONG flags, void* cookie);
constexpr ULONG kLoaderLockTryOnly = 0x2;  // LDR_LOCK_LOADER_LOCK_FLAG_TRY_ONLY
constexpr ULONG kLoaderLockAcquired = 0x1; // LDR_LOCK_LOADER_LOCK_DISPOSITION_LOCK_ACQUIRED

constexpr DWORD kStatusFatalAppExit = 0x40000015;        // STATUS_FATAL_APP_EXIT: what abort() reports
constexpr DWORD kStatusInvalidCrtParameter = 0xC0000417; // STATUS_INVALID_CRUNTIME_PARAMETER
constexpr DWORD kCppException = 0xE06D7363;              // an exception thrown by C++ code

// How long a crashing thread waits for the writer (a dump of a large process takes seconds), how long either of
// them tries the loader lock before deciding that another thread holds it, and how long exit() waits for a crashed
// thread to end the process with its exception's code once its dump is written.
constexpr DWORD kWriterWaitMs = 60000;
constexpr DWORD kLoaderLockWaitMs = 3000;
constexpr DWORD kCrashExitWaitMs = 10000;

// What a dump holds: no full memory, yet a debugger shows every thread's stack and the crashing frame's locals.
constexpr auto kDumpType = MINIDUMP_TYPE(MiniDumpWithIndirectlyReferencedMemory | // what the stacks point to
                                         MiniDumpWithDataSegs |                   // globals, the executable's only
                                         MiniDumpWithThreadInfo |                 // start addresses, times, priorities
                                         MiniDumpWithProcessThreadData | // the PEB and TEBs: loader, TLS, errors
                                         MiniDumpWithFullMemoryInfo |    // the map: was a faulting address mapped
                                         MiniDumpWithUnloadedModules |   // a call into a DLL that is gone
                                         MiniDumpWithHandleData |        // what waiting threads wait for
                                         MiniDumpIgnoreInaccessibleMemory);

enum class Outcome
{
    Written,
    Failed,
    LoaderLockBusy, // the writer did not start: the crashed thread may hold the loader lock it would wait for
};

// One dump: filled by the thread that owns gBusy, completed by the thread that writes it.
struct Request
{
    EXCEPTION_POINTERS* exception; // null: a requested dump, without an exception
    DWORD threadId;                // the thread that crashed or asked
    char reason[128];
    Outcome outcome;
    DWORD error;            // why it failed (GetLastError)
    wchar_t path[MAX_PATH]; // the file
};

// Everything the handlers use is fixed in size and trivially destructible: never torn down, it stays intact while
// statics are destroyed and DLLs detach.
struct State
{
    wchar_t directory[MAX_PATH]; // absolute, ends with a separator
    wchar_t name[64];            // the executable's file name without its extension
    DWORD64 executableBase;
    HANDLE writer;
    DWORD writerId;
    HANDLE request;   // auto-reset: `pending` holds a dump for the writer
    HANDLE done;      // auto-reset: the writer is done with it
    HANDLE crashDone; // manual-reset: the dump of the crash that ends the process is written, or given up
    LPTOP_LEVEL_EXCEPTION_FILTER previousFilter;
    ShutdownInProgressFn shutdownInProgress;
    LockLoaderLockFn lockLoaderLock;
    UnlockLoaderLockFn unlockLoaderLock;
    unsigned written; // dumps written (file names after the first get a number)
    Request pending;
    struct Raised
    {
        DWORD threadId;
        int priority;
    } raised[256]; // the threads raised from a low priority for the dump being written, and their priorities
    unsigned raisedCount;
    char comment[1024]; // the dump's comment: those threads
};

State gState;
std::atomic<int> gInstalled{0};  // 1 installed, -1 failed
std::atomic<DWORD> gBusy{0};     // the thread whose dump is being written: it owns gState.pending
std::atomic<DWORD> gCrashing{0}; // the thread whose crash ends the process

// ---------------------------------------------------------------------------------------------------
// Text without allocating
// ---------------------------------------------------------------------------------------------------

class Line
{
public:
    Line& operator<<(const char* text)
    {
        while (*text && mSize + 1 < sizeof(mText))
        {
            mText[mSize++] = *text++;
        }
        return *this;
    }
    Line& operator<<(const wchar_t* text)
    {
        const int room = int(sizeof(mText) - 1 - mSize);
        const int written = WideCharToMultiByte(CP_UTF8, 0, text, -1, mText + mSize, room, nullptr, nullptr);
        mSize += written > 0 ? size_t(written) - 1 : 0; // without its terminating zero
        return *this;
    }
    Line& Decimal(u64 value)
    {
        char digits[24];
        int count = 0;
        do
        {
            digits[count++] = char('0' + value % 10);
            value /= 10;
        } while (value != 0);
        while (count > 0 && mSize + 1 < sizeof(mText))
        {
            mText[mSize++] = digits[--count];
        }
        return *this;
    }
    Line& Signed(i64 value) { return value < 0 ? (*this << "-").Decimal(u64(0) - u64(value)) : Decimal(u64(value)); }
    Line& Hex(u64 value, int digits)
    {
        *this << "0x";
        for (int shift = (digits - 1) * 4; shift >= 0 && mSize + 1 < sizeof(mText); shift -= 4)
        {
            mText[mSize++] = "0123456789ABCDEF"[(value >> shift) & 0xF];
        }
        return *this;
    }
    const char* Text()
    {
        mText[mSize] = 0;
        return mText;
    }
    size_t Size() const { return mSize; }
    // To stderr and to the debugger's output.
    void Print()
    {
        mText[mSize] = '\n';
        DWORD written = 0;
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), mText, DWORD(mSize + 1), &written, nullptr);
        mText[mSize + 1 < sizeof(mText) ? mSize + 1 : mSize] = 0;
        OutputDebugStringA(mText);
    }

private:
    char mText[1024];
    size_t mSize = 0;
};

void AppendWide(wchar_t* out, size_t& size, const wchar_t* text)
{
    while (*text && size + 1 < MAX_PATH)
    {
        out[size++] = *text++;
    }
    out[size] = 0;
}

void AppendNumber(wchar_t* out, size_t& size, u64 value, int width)
{
    wchar_t digits[24];
    int count = 0;
    do
    {
        digits[count++] = wchar_t(L'0' + value % 10);
        value /= 10;
    } while (value != 0 || count < width);
    while (count > 0 && size + 1 < MAX_PATH)
    {
        out[size++] = digits[--count];
    }
    out[size] = 0;
}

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

// "<reason>: <exception> (0x...) [reading 0x...] at 0x..., thread N"
void Describe(Line& line, const Request& request)
{
    line << request.reason;
    if (const EXCEPTION_RECORD* record = request.exception ? request.exception->ExceptionRecord : nullptr)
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
    line.Decimal(request.threadId);
}

// ---------------------------------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------------------------------

// Creates the directory and its parents (each level that exists already fails harmlessly).
void CreateDirectories(const wchar_t* directory)
{
    wchar_t partial[MAX_PATH];
    for (size_t i = 0; directory[i] != 0 && i + 1 < MAX_PATH; ++i)
    {
        partial[i] = directory[i];
        if ((directory[i] == L'\\' || directory[i] == L'/') && i > 0 && directory[i - 1] != L':')
        {
            partial[i] = 0;
            CreateDirectoryW(partial, nullptr);
            partial[i] = directory[i];
        }
    }
}

// Globals of the executable only (the engine is linked into it): the drivers' and runtimes' would make the dump many
// times larger.
BOOL CALLBACK IncludeExecutableGlobalsOnly(void*, PMINIDUMP_CALLBACK_INPUT input, PMINIDUMP_CALLBACK_OUTPUT output)
{
    switch (input->CallbackType)
    {
    case IncludeModuleCallback:
    case IncludeThreadCallback:
    case ThreadCallback:
    case ThreadExCallback: return TRUE;
    case ModuleCallback:
        if (input->Module.BaseOfImage != gState.executableBase)
        {
            output->ModuleWriteFlags &= ~ULONG(ModuleWriteDataSeg);
        }
        return TRUE;
    default: return FALSE;
    }
}

// MiniDumpWriteDump makes every thread run a moment of kernel code (its suspension, the reading of its registers),
// which a thread of idle priority gets only when no thread of higher priority wants a CPU: under full CPU load
// reading one took a minute (a driver's worker of idle priority, the crashed thread among them). The threads below
// normal priority run at normal priority while the dump is written, and the dump's comment names them.
__declspec(noinline) void RaiseLowPriorityThreads()
{
    gState.raisedCount = 0;
    gState.comment[0] = 0;
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE)
    {
        return;
    }
    const DWORD process = GetCurrentProcessId();
    THREADENTRY32 entry = {};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Thread32First(snapshot, &entry); more && gState.raisedCount < std::size(gState.raised);
         more = Thread32Next(snapshot, &entry))
    {
        const DWORD access = THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION;
        const HANDLE thread =
            entry.th32OwnerProcessID == process ? OpenThread(access, FALSE, entry.th32ThreadID) : nullptr;
        if (thread)
        {
            const int priority = GetThreadPriority(thread); // THREAD_PRIORITY_ERROR_RETURN when it fails
            if (priority < THREAD_PRIORITY_NORMAL && SetThreadPriority(thread, THREAD_PRIORITY_NORMAL))
            {
                gState.raised[gState.raisedCount++] = {entry.th32ThreadID, priority};
            }
            CloseHandle(thread);
        }
    }
    CloseHandle(snapshot);
    if (gState.raisedCount > 0)
    {
        Line comment;
        comment << "Threads below normal priority ran at normal priority while this dump was written (id: priority):";
        for (unsigned i = 0; i < gState.raisedCount; ++i)
        {
            comment << (i == 0 ? " " : ", ");
            comment.Decimal(gState.raised[i].threadId) << ": ";
            comment.Signed(gState.raised[i].priority);
        }
        const size_t size = comment.Size() < sizeof(gState.comment) ? comment.Size() : sizeof(gState.comment) - 1;
        for (size_t i = 0; i < size; ++i)
        {
            gState.comment[i] = comment.Text()[i];
        }
        gState.comment[size] = 0;
    }
}

// After a requested dump the process goes on: its threads get their priorities back. (A crashed process ends, its
// crashed thread first, which must keep running.)
void RestoreThreadPriorities()
{
    for (unsigned i = 0; i < gState.raisedCount; ++i)
    {
        if (const HANDLE thread = OpenThread(THREAD_SET_LIMITED_INFORMATION, FALSE, gState.raised[i].threadId))
        {
            SetThreadPriority(thread, gState.raised[i].priority);
            CloseHandle(thread);
        }
    }
}

// The priority the thread had before RaiseLowPriorityThreads, or THREAD_PRIORITY_ERROR_RETURN.
int RaisedFrom(DWORD threadId)
{
    for (unsigned i = 0; i < gState.raisedCount; ++i)
    {
        if (gState.raised[i].threadId == threadId)
        {
            return gState.raised[i].priority;
        }
    }
    return THREAD_PRIORITY_ERROR_RETURN;
}

// Writes the request's dump on the calling thread, completes the request and prints the line that names the file.
// Never inlined, like the other functions with large locals: the crashing thread's frames stay small.
__declspec(noinline) void WriteNow(Request& request)
{
    // <directory><name>-<yyyymmdd>-<hhmmss>-<pid>[-<n>].dmp
    SYSTEMTIME time = {};
    GetLocalTime(&time);
    wchar_t* path = request.path;
    size_t size = 0;
    path[0] = 0;
    AppendWide(path, size, gState.directory);
    AppendWide(path, size, gState.name);
    AppendWide(path, size, L"-");
    AppendNumber(path, size, time.wYear, 4);
    AppendNumber(path, size, time.wMonth, 2);
    AppendNumber(path, size, time.wDay, 2);
    AppendWide(path, size, L"-");
    AppendNumber(path, size, time.wHour, 2);
    AppendNumber(path, size, time.wMinute, 2);
    AppendNumber(path, size, time.wSecond, 2);
    AppendWide(path, size, L"-");
    AppendNumber(path, size, GetCurrentProcessId(), 1);
    if (++gState.written > 1)
    {
        AppendWide(path, size, L"-");
        AppendNumber(path, size, gState.written, 1);
    }
    AppendWide(path, size, L".dmp");

    CreateDirectories(gState.directory);
    request.outcome = Outcome::Failed;
    gState.raisedCount = 0;
    const HANDLE file =
        CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
    {
        request.error = GetLastError();
    }
    else
    {
        RaiseLowPriorityThreads();
        MINIDUMP_EXCEPTION_INFORMATION exception = {request.threadId, request.exception, FALSE};
        MINIDUMP_USER_STREAM comment = {CommentStreamA, ULONG(std::strlen(gState.comment) + 1), gState.comment};
        MINIDUMP_USER_STREAM_INFORMATION streams = {1, &comment};
        MINIDUMP_CALLBACK_INFORMATION callback = {&IncludeExecutableGlobalsOnly, nullptr};
        if (MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), file, kDumpType,
                              request.exception ? &exception : nullptr, gState.raisedCount ? &streams : nullptr,
                              &callback))
        {
            request.outcome = Outcome::Written;
        }
        else
        {
            request.error = GetLastError();
        }
        CloseHandle(file);
        if (!request.exception)
        {
            RestoreThreadPriorities();
        }
    }

    Line line;
    line << (request.exception ? "[fatal][Crash] " : "[info][Crash] ");
    Describe(line, request);
    if (const int priority = RaisedFrom(request.threadId); priority != THREAD_PRIORITY_ERROR_RETURN)
    {
        line << " (priority ";
        line.Signed(priority) << ")";
    }
    if (request.outcome == Outcome::Written)
    {
        line << ": crash dump written to " << path;
    }
    else
    {
        line << ": no crash dump, writing " << path << " failed (error ";
        line.Hex(request.error, 8) << ")";
    }
    line.Print();
}

__declspec(noinline) void PrintNoDump(const Request& request, const char* why)
{
    Line line;
    Describe(line << "[fatal][Crash] ", request);
    line << ": no crash dump, " << why;
    line.Print();
}

// Whether the loader lock can be taken (it is released again at once). Writing a dump takes it: a thread that
// crashed in a DLL's notification holds it while it waits for the writer, which would wait for it forever. Tried for
// a while, since another thread may hold it for a moment (loading a DLL). The calling thread may hold it already.
bool LoaderLockAvailable()
{
    if (!gState.lockLoaderLock || !gState.unlockLoaderLock)
    {
        return true; // cannot tell
    }
    const ULONGLONG start = GetTickCount64();
    for (;;)
    {
        ULONG disposition = 0;
        void* cookie = nullptr;
        if (gState.lockLoaderLock(kLoaderLockTryOnly, &disposition, &cookie) >= 0 && disposition == kLoaderLockAcquired)
        {
            gState.unlockLoaderLock(0, cookie);
            return true;
        }
        if (GetTickCount64() - start >= kLoaderLockWaitMs)
        {
            return false;
        }
        Sleep(10);
    }
}

DWORD WINAPI WriterMain(void*)
{
    for (;;)
    {
        WaitForSingleObject(gState.request, INFINITE);
        Request& request = gState.pending;
        if (LoaderLockAvailable())
        {
            WriteNow(request);
        }
        else
        {
            request.outcome = Outcome::LoaderLockBusy;
        }
        SetEvent(gState.done);
    }
}

// Writes gState.pending (the calling thread owns gBusy): by the writer where it can, else on the calling thread. The
// writer cannot once ExitProcess has ended it with every other thread (the loader's shutdown, when the crashing
// thread holds the loader lock), nor while the crashing thread holds the loader lock (a DLL's notification).
// Returns false while the writer still has the request (it did not finish in time): gBusy then stays taken.
bool Dump()
{
    Request& request = gState.pending;
    request.outcome = Outcome::Failed;
    request.error = 0;
    request.path[0] = 0;
    const bool shuttingDown = gState.shutdownInProgress && gState.shutdownInProgress();
    if (!shuttingDown && WaitForSingleObject(gState.writer, 0) == WAIT_TIMEOUT)
    {
        SetEvent(gState.request);
        const HANDLE handles[] = {gState.done, gState.writer};
        const DWORD waited = WaitForMultipleObjects(2, handles, FALSE, kWriterWaitMs);
        if (waited == WAIT_OBJECT_0 && request.outcome != Outcome::LoaderLockBusy)
        {
            return true;
        }
        if (waited != WAIT_OBJECT_0 && waited != WAIT_OBJECT_0 + 1)
        {
            PrintNoDump(request, "the writer did not finish within a minute");
            return false;
        }
        // The loader lock is held (by this thread, in a DLL's notification), or the writer has ended (the process
        // is exiting): write here.
    }
    if (LoaderLockAvailable())
    {
        WriteNow(request);
        return true;
    }
    PrintNoDump(request, "another thread holds the loader lock");
    return true;
}

// Takes gState.pending for the calling thread: waits while another dump is written, as long as one may take. Fails
// at once when the calling thread has it (it crashed while writing a dump).
bool AcquirePending(DWORD self)
{
    const ULONGLONG start = GetTickCount64();
    for (;;)
    {
        DWORD idle = 0;
        if (gBusy.compare_exchange_strong(idle, self))
        {
            return true;
        }
        if (idle == self)
        {
            return false;
        }
        if (GetTickCount64() - start >= kWriterWaitMs + 2 * kLoaderLockWaitMs)
        {
            return false;
        }
        Sleep(10);
    }
}

void SetReason(Request& request, std::string_view reason)
{
    const size_t size = reason.size() < sizeof(request.reason) ? reason.size() : sizeof(request.reason) - 1;
    for (size_t i = 0; i < size; ++i)
    {
        request.reason[i] = reason[i];
    }
    request.reason[size] = 0;
}

// The dump of a crash of the calling thread. Returns once it is written or given up; the process then ends.
void DumpCrash(EXCEPTION_POINTERS* exception, const char* reason)
{
    const DWORD self = GetCurrentThreadId();
    if (self == gState.writerId)
    {
        return; // the writer crashed: no one is left to write
    }
    DWORD first = 0;
    if (!gCrashing.compare_exchange_strong(first, self))
    {
        if (first != self)
        {
            // Another thread crashed first: wait while its dump is written, then the process ends.
            WaitForSingleObject(gState.crashDone, kWriterWaitMs + 2 * kLoaderLockWaitMs);
        }
        return; // or this thread crashed again while its crash was handled
    }
    if (AcquirePending(self))
    {
        Request& request = gState.pending;
        request.exception = exception;
        request.threadId = self;
        SetReason(request, reason);
        if (Dump())
        {
            gBusy.store(0);
        }
    }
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
// The crashed thread ends the process once its handlers return.
void __cdecl WaitForCrash()
{
    const DWORD crashing = gCrashing.load();
    if (crashing == 0 || crashing == GetCurrentThreadId())
    {
        return;
    }
    WaitForSingleObject(gState.crashDone, kWriterWaitMs + 2 * kLoaderLockWaitMs);
    Sleep(kCrashExitWaitMs);
}

// exit() calls the functions given to atexit, statics' destructors among them, in the reverse order of their
// registration: WaitForCrash is registered while the libraries' statics are made, before the program's, so that it
// runs after all of them, as late as exit() allows. (Registered in InstallCrashHandler, it would run before the
// destructors of the statics made before main.)
#pragma warning(push)
#pragma warning(disable : 4073) // initializers put in library initialization area
#pragma init_seg(lib)
#pragma warning(pop)
struct WaitForCrashAtExit
{
    WaitForCrashAtExit() { std::atexit(&WaitForCrash); }
} gWaitForCrashAtExit;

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
    size_t size = 0;
    AppendWide(gState.directory, size, absolute.c_str());

    wchar_t module[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, module, MAX_PATH);
    const wchar_t* name = module;
    for (const wchar_t* c = module; *c; ++c)
    {
        if (*c == L'\\' || *c == L'/')
        {
            name = c + 1;
        }
    }
    size_t length = 0;
    for (; name[length] && name[length] != L'.' && length + 1 < std::size(gState.name); ++length)
    {
        gState.name[length] = name[length];
    }
    gState.name[length] = 0;
    gState.executableBase = DWORD64(reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr)));

    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    gState.shutdownInProgress =
        reinterpret_cast<ShutdownInProgressFn>(GetProcAddress(ntdll, "RtlDllShutdownInProgress"));
    gState.lockLoaderLock = reinterpret_cast<LockLoaderLockFn>(GetProcAddress(ntdll, "LdrLockLoaderLock"));
    gState.unlockLoaderLock = reinterpret_cast<UnlockLoaderLockFn>(GetProcAddress(ntdll, "LdrUnlockLoaderLock"));

    gState.request = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    gState.done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    gState.crashDone = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (gState.request && gState.done && gState.crashDone)
    {
        gState.writer = CreateThread(nullptr, 0, &WriterMain, nullptr, 0, &gState.writerId);
    }
    if (!gState.writer)
    {
        AIR_LOG(Error, "Crash", "crash dumps: could not start the writer thread (error {})", GetLastError());
        return false;
    }
    SetThreadDescription(gState.writer, L"Crash dump writer");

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
    const DWORD self = GetCurrentThreadId();
    if (gInstalled.load() <= 0 || !AcquirePending(self))
    {
        return {};
    }
    Request& request = gState.pending;
    request.exception = nullptr;
    request.threadId = self;
    SetReason(request, reason);
    if (!Dump())
    {
        return {};
    }
    std::filesystem::path path;
    if (request.outcome == Outcome::Written)
    {
        path = request.path;
    }
    gBusy.store(0);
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
