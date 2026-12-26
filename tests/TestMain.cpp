#include "TestFramework.h"

#include "air/core/Log.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string_view>

#ifdef __SANITIZE_THREAD__
// GCC's runtime guards its table of the code that script machines compile with atomics of its own. ThreadSanitizer does
// not see them, for that library is built without it, and would call every two machines made at once a race.
extern "C" const char* __tsan_default_suppressions()
{
    return "called_from_lib:libgcc_s.so\n";
}
#endif

namespace
{

struct RunOptions
{
    bool list = false;
    std::string_view filter;
    std::vector<std::string_view> suites;
    std::vector<std::string_view> exact; // these alone (tools/test_runner.py spreads the tests over processes)
    uint32_t shardIndex = 0;
    uint32_t shardCount = 1;
};

bool ParsePositiveNumber(std::string_view text, uint32_t& value)
{
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size() && value > 0;
}

bool ParseOptions(int argc, const char* const* argv, RunOptions& options, std::string& error)
{
    bool hasFilter = false, hasShard = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "--list")
        {
            options.list = true;
        }
        else if (arg == "--exact")
        {
            options.exact.assign(argv + i + 1, argv + argc);
            if (options.exact.empty())
            {
                error = "--exact requires the names of tests, up to the end of the line";
                return false;
            }
            return true;
        }
        else if (arg == "--suite" || arg == "--shard")
        {
            ++i;
            if (i == argc || std::string_view(argv[i]).empty() || std::string_view(argv[i]).starts_with("--"))
            {
                error = std::string(arg) + " requires a value";
                return false;
            }
            const std::string_view value = argv[i];
            if (arg == "--suite")
            {
                options.suites.push_back(value);
                continue;
            }
            uint32_t index = 0, count = 0;
            const auto slash = value.find('/');
            if (hasShard || slash == std::string_view::npos || !ParsePositiveNumber(value.substr(0, slash), index) ||
                !ParsePositiveNumber(value.substr(slash + 1), count) || index > count)
            {
                error = "--shard requires I/N with 1 <= I <= N <= 4294967295, specified once";
                return false;
            }
            options.shardIndex = index - 1;
            options.shardCount = count;
            hasShard = true;
        }
        else if (arg.starts_with('-') || hasFilter)
        {
            error = "unexpected argument: " + std::string(arg);
            return false;
        }
        else
        {
            options.filter = arg;
            hasFilter = true;
        }
    }
    return true;
}

uint32_t NameHash(std::string_view name)
{
    // Fixed FNV-1a over name bytes: registration order and standard-library hashes cannot move a test.
    uint32_t hash = 2166136261u;
    for (const char c : name)
    {
        hash = (hash ^ static_cast<unsigned char>(c)) * 16777619u;
    }
    return hash;
}

bool Matches(std::string_view name, const RunOptions& options)
{
    if (!options.exact.empty() && std::find(options.exact.begin(), options.exact.end(), name) == options.exact.end())
    {
        return false;
    }
    if (name.find(options.filter) == std::string_view::npos ||
        NameHash(name) % options.shardCount != options.shardIndex)
    {
        return false;
    }
    if (options.suites.empty())
    {
        return true;
    }
    for (const auto suite : options.suites)
    {
        if (name.starts_with(suite))
        {
            return true;
        }
    }
    return false;
}

// Whether the test passed. One that throws fails alone: the tests after it still run.
bool Run(const airtest::TestCase& test)
{
    const int before = airtest::FailureCount();
    try
    {
        test.fn();
    }
    catch (const std::exception& thrown)
    {
        std::fprintf(stderr, "  %s threw: %s\n", test.name.c_str(), thrown.what());
        ++airtest::FailureCount();
    }
    catch (...)
    {
        std::fprintf(stderr, "  %s threw what is no std::exception\n", test.name.c_str());
        ++airtest::FailureCount();
    }
    return airtest::FailureCount() == before;
}

} // namespace

TEST(TestRunner_ParsesCombinedOptions)
{
    const char* args[] = {"air_tests", "--list", "--suite", "Core_", "Works", "--suite", "RHI_", "--shard", "2/4"};
    RunOptions options;
    std::string error;
    EXPECT(ParseOptions(static_cast<int>(std::size(args)), args, options, error));
    EXPECT(error.empty());
    EXPECT(options.list && options.filter == "Works");
    EXPECT(options.suites == (std::vector<std::string_view>{"Core_", "RHI_"}));
    EXPECT(options.shardIndex == 1 && options.shardCount == 4);
}

TEST(TestRunner_ExactNamesMatchNoOther)
{
    const char* args[] = {"air_tests", "--exact", "Core_Works", "RHI_Works"};
    RunOptions options;
    std::string error;
    EXPECT(ParseOptions(static_cast<int>(std::size(args)), args, options, error));
    EXPECT(Matches("Core_Works", options) && Matches("RHI_Works", options));
    EXPECT(!Matches("Core_WorksToo", options) && !Matches("Core_", options));
    EXPECT(!ParseOptions(2, args, options, error));
}

TEST(TestRunner_RejectsInvalidOptions)
{
    for (const char* shard : {"", "0/4", "1/0", "5/4", "1", "/4", "1/", "-1/4", "+1/4", "1/2/3", "1/4x",
                              "4294967296/4294967296", "1/4294967296"})
    {
        const char* args[] = {"air_tests", "--shard", shard};
        RunOptions options;
        std::string error;
        EXPECT(!ParseOptions(static_cast<int>(std::size(args)), args, options, error));
        EXPECT(!error.empty());
    }
    for (const auto& args :
         {std::vector<const char*>{"air_tests", "--suite"}, std::vector<const char*>{"air_tests", "--shard"},
          std::vector<const char*>{"air_tests", "--suite", ""},
          std::vector<const char*>{"air_tests", "--suite", "--list"},
          std::vector<const char*>{"air_tests", "--unknown"}, std::vector<const char*>{"air_tests", "a", "b"},
          std::vector<const char*>{"air_tests", "--shard", "1/2", "--shard", "2/2"}})
    {
        RunOptions options;
        std::string error;
        EXPECT(!ParseOptions(static_cast<int>(args.size()), args.data(), options, error));
        EXPECT(!error.empty());
    }
}

TEST(TestRunner_FiltersIntersectAndShardsAreStable)
{
    RunOptions options;
    EXPECT(Matches("Core_Works", options));
    options.filter = "Works";
    options.suites = {"Core_", "RHI_"};
    EXPECT(Matches("Core_Works", options));
    EXPECT(Matches("RHI_Works", options));
    EXPECT(!Matches("Other_Works", options));
    EXPECT(!Matches("Core_Fails", options));
    options.suites = {"Core_", "Core_W"};
    EXPECT(Matches("Core_Works", options));
    EXPECT(!Matches("Prefix_Core_Works", options));

    EXPECT(NameHash("a") == 0xe40c292cu);
    EXPECT(NameHash("b") == 0xe70c2de5u);
    options = {};
    options.shardCount = 4;
    for (const auto name : {"a", "b", "Core_Works", "RHI_Works", "Other_Works"})
    {
        int matches = 0;
        for (uint32_t i = 0; i < options.shardCount; ++i)
        {
            options.shardIndex = i;
            matches += Matches(name, options) ? 1 : 0;
        }
        EXPECT(matches == 1);
    }
}

TEST(TestRunner_ATestThatThrowsFailsAlone)
{
    const int before = airtest::FailureCount();
    const bool passed = Run({"TestRunner_Throws (as it should)", [] { throw std::runtime_error("a file is held"); }}) ||
                        Run({"TestRunner_ThrowsANumber (as it should)", [] { throw 7; }});
    const int failures = airtest::FailureCount() - before;
    airtest::FailureCount() = before; // these failures were meant
    EXPECT(!passed && failures == 2);
    EXPECT(Run({"TestRunner_Passes", [] {}}));
}

int main(int argc, char** argv)
{
    air::SetMinLogLevel(air::LogLevel::Warning);
    RunOptions options;
    std::string error;
    if (!ParseOptions(argc, argv, options, error))
    {
        std::fprintf(stderr,
                     "%s\nUsage: air_tests [NAME] [--list] [--suite PREFIX]... [--shard I/N] [--exact NAME...]\n",
                     error.c_str());
        return 2;
    }
    int ran = 0, failedTests = 0;
    for (const auto& test : airtest::Registry())
    {
        if (!Matches(test.name, options))
        {
            continue;
        }
        ++ran;
        if (options.list)
        {
            std::printf("%s\n", test.name.c_str());
            continue;
        }
        // Flushed: failed expectations print to stderr at once, and through a pipe (a CI log) stdout
        // is buffered, which would put them before their test's name.
        std::printf("[ RUN  ] %s\n", test.name.c_str());
        std::fflush(stdout);
        const bool ok = Run(test);
        std::printf("[ %s ] %s\n", ok ? " OK " : "FAIL", test.name.c_str());
        std::fflush(stdout);
        failedTests += ok ? 0 : 1;
    }
    if (ran == 0)
    {
        std::fprintf(stderr, "No tests matched the requested filters.\n");
    }
    if (!options.list)
    {
        std::printf("%d tests, %d failed\n", ran, failedTests);
    }
    return failedTests == 0 && ran > 0 ? 0 : 1;
}
