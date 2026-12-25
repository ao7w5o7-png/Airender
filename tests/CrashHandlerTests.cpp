// The crash handler (air/core/CrashHandler.h, docs/architecture.md §9.3): dumps written on request, and the dumps of
// real crashes of a probe process (CrashProbe.cpp), at run time and while it exits.

#include "TestFolder.h"
#include "TestFramework.h"

#include "air/core/CrashHandler.h"
#include "air/core/Types.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
// After windows.h.
#include <dbghelp.h>
#endif

namespace
{

#if defined(_WIN32)

using air::u32;

// What the tests read from a minidump (its header, stream directory and a few streams).
struct DumpSummary
{
    bool valid = false;
    u32 threads = 0;
    u32 modules = 0;
    bool exception = false;
    u32 exceptionCode = 0;
    std::string comment; // the priorities before they were raised for the dump
};

DumpSummary ReadDump(const std::filesystem::path& path)
{
    DumpSummary summary;
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    auto read = [&](size_t offset, void* out, size_t size)
    {
        if (offset + size > bytes.size())
        {
            return false;
        }
        std::memcpy(out, bytes.data() + offset, size);
        return true;
    };
    MINIDUMP_HEADER header = {};
    if (!read(0, &header, sizeof(header)) || header.Signature != MINIDUMP_SIGNATURE)
    {
        return summary;
    }
    for (u32 i = 0; i < header.NumberOfStreams; ++i)
    {
        MINIDUMP_DIRECTORY entry = {};
        if (!read(header.StreamDirectoryRva + i * sizeof(entry), &entry, sizeof(entry)))
        {
            return summary;
        }
        const size_t rva = entry.Location.Rva;
        if (entry.StreamType == ThreadListStream && !read(rva, &summary.threads, sizeof(u32)))
        {
            return summary;
        }
        if (entry.StreamType == ModuleListStream && !read(rva, &summary.modules, sizeof(u32)))
        {
            return summary;
        }
        if (entry.StreamType == ExceptionStream)
        {
            MINIDUMP_EXCEPTION_STREAM exception = {};
            if (!read(rva, &exception, sizeof(exception)))
            {
                return summary;
            }
            summary.exception = true;
            summary.exceptionCode = exception.ExceptionRecord.ExceptionCode;
        }
        if (entry.StreamType == CommentStreamA && rva + entry.Location.DataSize <= bytes.size())
        {
            summary.comment.assign(bytes.data() + rva, entry.Location.DataSize);
        }
    }
    summary.valid = true;
    return summary;
}

std::vector<std::filesystem::path> DumpsIn(const std::filesystem::path& directory)
{
    std::vector<std::filesystem::path> dumps;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(directory, error))
    {
        if (entry.path().extension() == ".dmp")
        {
            dumps.push_back(entry.path());
        }
    }
    return dumps;
}

#endif

#if defined(AIR_CRASH_PROBE)

constexpr u32 kAccessViolation = 0xC0000005;
constexpr DWORD kProbeLimitMs = 300000; // for a probe that hangs, not for one on a busy machine

struct ProbeResult
{
    bool hung = false;
    u32 exitCode = 0;
    std::string output;
};

// Runs the probe with its dumps in the folder, or without the handler. One that hangs is ended: the test then fails
// instead of holding up every other.
ProbeResult RunProbe(const TestFolder& folder, const std::string& kind, bool handler = true)
{
    const std::filesystem::path output = folder.path / "output.txt";
    SECURITY_ATTRIBUTES inherit = {sizeof(inherit), nullptr, TRUE};
    const HANDLE file = CreateFileW(output.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &inherit, CREATE_ALWAYS,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    std::string command = std::format("\"{}\" {} \"{}\" \"{}\"", AIR_CRASH_PROBE, kind,
                                      handler ? folder.path.string() : "-", AIR_CRASH_PROBE_DLL);
    STARTUPINFOA startup = {sizeof(startup)};
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdOutput = file;
    startup.hStdError = file;
    PROCESS_INFORMATION process = {};
    ProbeResult result;
    if (CreateProcessA(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &startup,
                       &process))
    {
        result.hung = WaitForSingleObject(process.hProcess, kProbeLimitMs) == WAIT_TIMEOUT;
        if (result.hung)
        {
            TerminateProcess(process.hProcess, 1);
            WaitForSingleObject(process.hProcess, INFINITE);
        }
        DWORD exitCode = 0;
        GetExitCodeProcess(process.hProcess, &exitCode);
        result.exitCode = exitCode;
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
    }
    CloseHandle(file);
    std::ifstream text(output, std::ios::binary);
    result.output.assign(std::istreambuf_iterator<char>(text), std::istreambuf_iterator<char>());
    return result;
}

struct Crash
{
    std::string_view kind; // of CrashProbe.cpp
    u32 dumpCode;          // the dump's exception
    std::string_view line; // more the line must say
};

constexpr Crash kCrashes[] = {
    {"access-violation", kAccessViolation, ""},
    {"stack-overflow", 0xC00000FD, ""},
    {"abort", 0x40000015, ""},
    {"cpp-exception", 0xE06D7363, ""}, // dumped as thrown, then std::terminate
    {"pure-call", 0x40000015, ""},
    {"invalid-parameter", 0xC0000417, ""},
    {"static-destructor", kAccessViolation, ""},
    {"task-at-exit", kAccessViolation, ""},
    {"thread-at-exit", kAccessViolation, ""},
    {"dll-detach", kAccessViolation, ""},
    {"thread-detach", kAccessViolation, ""},
    {"idle-thread", kAccessViolation, "(priority -15)"},
    {"heap-lock", kAccessViolation, ""},
    {"pipe-read", kAccessViolation, ""},
};

std::vector<std::string> CrashKinds()
{
    std::vector<std::string> kinds;
    for (const Crash& crash : kCrashes)
    {
        kinds.emplace_back(crash.kind);
    }
    return kinds;
}

#endif

} // namespace

TEST(CrashHandler_WritesADumpOnRequest)
{
#if defined(_WIN32)
    const TestFolder folder("crash-handler");
    EXPECT(air::InstallCrashHandler(folder.path));
    EXPECT(air::InstallCrashHandler(folder.path)); // once per process: changes nothing
    // A thread of idle priority runs at normal priority while a dump is written (the dump's comment names it), then
    // gets its priority back, and the process its own.
    const HANDLE release = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::thread idle([release] { WaitForSingleObject(release, INFINITE); });
    SetThreadPriority(idle.native_handle(), THREAD_PRIORITY_IDLE);
    const DWORD priorityClass = GetPriorityClass(GetCurrentProcess());
    const std::filesystem::path first = air::WriteCrashDump("test");
    const std::filesystem::path second = air::WriteCrashDump("test");
    EXPECT(GetThreadPriority(idle.native_handle()) == THREAD_PRIORITY_IDLE);
    EXPECT(GetPriorityClass(GetCurrentProcess()) == priorityClass);
    const std::string raised = std::format("thread {}'s priority -15", GetThreadId(idle.native_handle()));
    SetEvent(release);
    idle.join();
    CloseHandle(release);
    EXPECT(!first.empty() && !second.empty() && first != second);
    std::error_code error;
    EXPECT(std::filesystem::equivalent(first.parent_path(), folder.path, error));
    EXPECT(first.filename().string().starts_with("air_tests-"));
    EXPECT(std::filesystem::file_size(first, error) > 0);
    const DumpSummary dump = ReadDump(first);
    EXPECT(dump.valid);
    EXPECT(dump.threads >= 2); // this thread and the idle one at least
    EXPECT(dump.modules > 0);
    EXPECT(!dump.exception); // asked for, not a crash
    EXPECT(dump.comment.find(raised) != std::string::npos);
#endif
}

#if defined(AIR_CRASH_PROBE)

// Each crash runs twice: without the handler, for the exit code it must leave unchanged, and with it.
TEST_CASES(CrashHandler_WritesTheDumpOfACrash, CrashKinds())
{
    const Crash& crash = *std::ranges::find(kCrashes, testCase, &Crash::kind);
    const TestFolder folder("crash-" + testCase);
    const ProbeResult baseline = RunProbe(folder, testCase, false);
    const ProbeResult result = RunProbe(folder, testCase);
    const std::vector<std::filesystem::path> dumps = DumpsIn(folder.path);
    const DumpSummary dump = dumps.size() == 1 ? ReadDump(dumps[0]) : DumpSummary{};
    const u32 crashed = baseline.exitCode;
    const bool ok = !baseline.hung && !result.hung && crashed != 0 &&
                    (crashed < 64 || crashed > 68) && // the probe's own codes: 64 - 68
                    baseline.output.find("crash dump") == std::string::npos && result.exitCode == crashed &&
                    result.output.find("crash dump written to") != std::string::npos &&
                    result.output.find(crash.line) != std::string::npos && dump.valid && dump.threads > 0 &&
                    dump.exception && dump.exceptionCode == crash.dumpCode;
    if (!ok)
    {
        std::fprintf(
            stderr, "  exit code 0x%08X%s (0x%08X%s without the handler), %zu dump(s), exception 0x%08X; output:\n%s\n",
            result.exitCode, result.hung ? " after hanging" : "", crashed, baseline.hung ? " after hanging" : "",
            dumps.size(), dump.exceptionCode, result.output.c_str());
    }
    EXPECT(ok);
}

// Threads that start and libraries that load hold locks of the loader's. A dump written in the process itself needs
// them too, after it has stopped their owners: it hung for ever after a few.
TEST(CrashHandler_WritesDumpsWhileTheLoaderIsBusy)
{
    const TestFolder folder("crash-loader-busy");
    const ProbeResult result = RunProbe(folder, "loader-busy");
    u32 requested = 0;
    u32 crashed = 0;
    for (const std::filesystem::path& path : DumpsIn(folder.path))
    {
        const DumpSummary dump = ReadDump(path);
        requested += dump.valid && !dump.exception ? 1u : 0u;
        crashed += dump.valid && dump.exception ? 1u : 0u;
    }
    EXPECT(!result.hung && result.exitCode == kAccessViolation);
    EXPECT(requested == 8 && crashed == 1);
}

// Somebody ended the process that stands by to write a crash's dump: the crash still ends the process, and says why
// there is none.
TEST(CrashHandler_ACrashEndsTheProcessWithoutItsWriter)
{
    const TestFolder folder("crash-writer-ended");
    const ProbeResult result = RunProbe(folder, "writer-ended");
    EXPECT(!result.hung && result.exitCode == kAccessViolation);
    EXPECT(result.output.find("access violation") != std::string::npos);
    EXPECT(result.output.find("no crash dump") != std::string::npos);
    EXPECT(DumpsIn(folder.path).empty());
}

// Whoever started the process may wait for its end before reading what it says: the line that names the dump then finds
// the pipe full, and writing it would take for ever.
TEST(CrashHandler_ACrashEndsTheProcessWhoseOutputNobodyReads)
{
    const TestFolder folder("crash-full-pipe");
    const ProbeResult baseline = RunProbe(folder, "full-pipe", false);
    const ProbeResult result = RunProbe(folder, "full-pipe");
    EXPECT(!result.hung && result.exitCode != 0 && result.exitCode == baseline.exitCode);
    EXPECT(DumpsIn(folder.path).size() == 1);
}

// The crash that is dumped is the one whose exit code the process leaves.
TEST(CrashHandler_TheFirstOfTwoCrashesEndsTheProcess)
{
    const TestFolder folder("crash-two-threads");
    const ProbeResult result = RunProbe(folder, "two-threads");
    const std::vector<std::filesystem::path> dumps = DumpsIn(folder.path);
    EXPECT(!result.hung && dumps.size() == 1);
    const u32 dumped = dumps.size() == 1 ? ReadDump(dumps[0]).exceptionCode : 0;
    EXPECT(dumped == kAccessViolation ? result.exitCode == kAccessViolation
                                      : dumped == 0xC0000417 && result.exitCode == 0xC0000409); // the second came first
}

// The process that stands by ends with the one it stands by for: it would keep the executable from being built again.
TEST(CrashHandler_LeavesNoWriterBehind)
{
    const TestFolder folder("crash-none");
    const ProbeResult result = RunProbe(folder, "none");
    EXPECT(!result.hung && result.exitCode == 0);
    const DWORD writer = DWORD(std::strtoul(result.output.c_str(), nullptr, 10)); // the probe prints its id
    EXPECT(writer != 0);
    if (const HANDLE process = writer ? OpenProcess(SYNCHRONIZE, FALSE, writer) : nullptr)
    {
        EXPECT(WaitForSingleObject(process, kProbeLimitMs) == WAIT_OBJECT_0);
        CloseHandle(process);
    }
}

#endif
