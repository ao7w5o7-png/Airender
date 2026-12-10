// The crash handler (air/core/CrashHandler.h, docs/architecture.md §9.3): a dump written on request through the
// writer thread, and the dumps of real crashes of a probe process (CrashProbe.cpp), at run time and while it exits.

#include "TestFramework.h"

#include "air/core/CrashHandler.h"
#include "air/core/Process.h"
#include "air/core/Types.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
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
    bool comment = false; // the threads raised from a low priority for the dump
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
        summary.comment |= entry.StreamType == CommentStreamA && entry.Location.DataSize > 1;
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

std::filesystem::path TestDirectory(const char* name)
{
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "airender-tests" / name;
    std::error_code error;
    std::filesystem::remove_all(directory, error);
    return directory;
}

#endif

} // namespace

TEST(CrashHandler_WritesADumpOnRequest)
{
#if defined(_WIN32)
    const std::filesystem::path directory = TestDirectory("crash-handler");
    EXPECT(air::InstallCrashHandler(directory));
    EXPECT(air::InstallCrashHandler(directory)); // once per process: changes nothing
    // A thread of idle priority runs at normal priority while a dump is written (the dump's comment names it), then
    // gets its priority back.
    const HANDLE release = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::thread idle([release] { WaitForSingleObject(release, INFINITE); });
    SetThreadPriority(idle.native_handle(), THREAD_PRIORITY_IDLE);
    const std::filesystem::path first = air::WriteCrashDump("test");
    const std::filesystem::path second = air::WriteCrashDump("test");
    EXPECT(GetThreadPriority(idle.native_handle()) == THREAD_PRIORITY_IDLE);
    SetEvent(release);
    idle.join();
    CloseHandle(release);
    EXPECT(!first.empty() && !second.empty() && first != second);
    std::error_code error;
    EXPECT(std::filesystem::equivalent(first.parent_path(), directory, error));
    EXPECT(first.filename().string().starts_with("air_tests-"));
    EXPECT(std::filesystem::file_size(first, error) > 0);
    const DumpSummary dump = ReadDump(first);
    EXPECT(dump.valid);
    EXPECT(dump.threads >= 2); // this thread and the writer at least
    EXPECT(dump.modules > 0);
    EXPECT(!dump.exception); // asked for, not a crash
    EXPECT(dump.comment);
    std::filesystem::remove_all(directory, error);
#endif
}

TEST(CrashHandler_WritesTheDumpOfACrash)
{
#if defined(_WIN32) && defined(AIR_CRASH_PROBE)
    // Each crash runs twice: without the handler, for the exit code it must leave unchanged, and with it.
    struct Case
    {
        const char* kind;
        u32 dumpCode;          // the dump's exception
        const char* line = ""; // more the line must say
    };
    constexpr u32 kAccessViolation = 0xC0000005;
    const Case cases[] = {
        {"access-violation", kAccessViolation},
        {"stack-overflow", 0xC00000FD},
        {"abort", 0x40000015},
        {"cpp-exception", 0xE06D7363}, // dumped as thrown, then std::terminate
        {"pure-call", 0x40000015},
        {"invalid-parameter", 0xC0000417},
        {"static-destructor", kAccessViolation},
        {"task-at-exit", kAccessViolation},
        {"thread-at-exit", kAccessViolation},
        {"dll-detach", kAccessViolation},
        {"thread-detach", kAccessViolation},
        {"idle-thread", kAccessViolation, "(priority -15)"},
    };
    const std::filesystem::path root = TestDirectory("crash-probe");
    for (const Case& test : cases)
    {
        const air::ProcessResult baseline = air::RunProcess(AIR_CRASH_PROBE, {test.kind, "-", AIR_CRASH_PROBE_DLL});
        const std::filesystem::path directory = root / test.kind;
        const air::ProcessResult result =
            air::RunProcess(AIR_CRASH_PROBE, {test.kind, directory.string(), AIR_CRASH_PROBE_DLL});
        const std::vector<std::filesystem::path> dumps = DumpsIn(directory);
        const DumpSummary dump = dumps.size() == 1 ? ReadDump(dumps[0]) : DumpSummary{};
        const u32 crashed = u32(baseline.exitCode);
        const bool ok = crashed != 0 && (crashed < 64 || crashed > 66) && // the probe's own codes: 64 - 66
                        baseline.output.find("crash dump") == std::string::npos && u32(result.exitCode) == crashed &&
                        result.output.find("crash dump written to") != std::string::npos &&
                        result.output.find(test.line) != std::string::npos && dump.valid && dump.threads > 0 &&
                        dump.exception && dump.exceptionCode == test.dumpCode;
        if (!ok)
        {
            std::fprintf(stderr,
                         "  %s: exit code 0x%08X (0x%08X without the handler), %zu dump(s), exception 0x%08X; "
                         "output:\n%s\n",
                         test.kind, u32(result.exitCode), crashed, dumps.size(), dump.exceptionCode,
                         result.output.c_str());
        }
        EXPECT(ok);
    }
    std::error_code error;
    std::filesystem::remove_all(root, error);
#endif
}
