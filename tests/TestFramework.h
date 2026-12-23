#pragma once

// Minimal self-registering test framework (no external dependencies, works offline).
//   TEST(Name) { EXPECT(a == b); }
//   TEST_CASES(Name, {"a", "b"}) { EXPECT(Works(testCase)); }   // Name.a and Name.b, which run side by side
// Run all: air_tests        Run matching: air_tests <substring>
// List matching names: --list; select suite prefixes: --suite PREFIX (repeatable); split: --shard I/N.

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace airtest
{

struct TestCase
{
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& Registry()
{
    static std::vector<TestCase> tests;
    return tests;
}

inline int& FailureCount()
{
    static int failures = 0;
    return failures;
}

struct Registrar
{
    Registrar(const char* name, std::function<void()> fn) { Registry().push_back({name, std::move(fn)}); }
    Registrar(const char* name, const std::vector<std::string>& cases, void (*fn)(const std::string&))
    {
        for (const std::string& testCase : cases)
        {
            Registry().push_back({std::string(name) + "." + testCase, [fn, testCase] { fn(testCase); }});
        }
    }
};

} // namespace airtest

#define AIR_TEST_CONCAT2(a, b) a##b
#define AIR_TEST_CONCAT(a, b) AIR_TEST_CONCAT2(a, b)

#define TEST(name)                                                                                                     \
    static void AIR_TEST_CONCAT(Test_, name)();                                                                        \
    static ::airtest::Registrar AIR_TEST_CONCAT(Registrar_, name)(#name, &AIR_TEST_CONCAT(Test_, name));               \
    static void AIR_TEST_CONCAT(Test_, name)()

// A test of its own for each of the cases, a std::vector<std::string> or a list of names (made before main: no other
// file's dynamic state). For a loop whose rounds take seconds each: tools/test_runner.py spreads tests, not loops.
#define TEST_CASES(name, ...)                                                                                          \
    static void AIR_TEST_CONCAT(Test_, name)(const std::string& testCase);                                             \
    static ::airtest::Registrar AIR_TEST_CONCAT(Registrar_, name)(#name, __VA_ARGS__, &AIR_TEST_CONCAT(Test_, name));  \
    static void AIR_TEST_CONCAT(Test_, name)(const std::string& testCase)

#define EXPECT(cond)                                                                                                   \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "  %s:%d: EXPECT failed: %s\n", __FILE__, __LINE__, #cond);                           \
            ++::airtest::FailureCount();                                                                               \
        }                                                                                                              \
    } while (0)
