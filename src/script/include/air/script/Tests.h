#pragma once

// Tests written in Luau. A file whose name ends in ".test.luau" returns functions by name; one that raises no error
// has passed:
//
//   -- systems/fuel.test.luau
//   local Test = require("@air/test")
//   local World = require("@air/world")
//   return {
//       ["a burning ship uses fuel"] = function()
//           local world = World.new({ systems = { require("./fuel") } })
//           local ship = world:spawn({ fuel = 10, burning = true })
//           world:step(0.5)
//           Test.equal(ship.fuel, 9.5)
//       end,
//   }
//
// Every file has a machine of its own, so files run side by side and none finds what another left. The tests of one
// file run in the order of their names.

#include "air/core/TaskSystem.h"
#include "air/script/Source.h"
#include "air/script/Vm.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace air::script
{

inline constexpr std::string_view kTestEnding = ".test.luau";

struct TestResult
{
    std::string file;
    std::string name; // empty: the file did not get as far as its tests
    bool ok = false;
    Error error;
    double milliseconds = 0.0;
};

struct TestsDesc
{
    VmDesc vm;
    std::shared_ptr<const Source> scripts;
    std::string filter;          // runs the tests with this in "file: name"; empty: all
    TaskSystem* tasks = nullptr; // null: TaskSystem::Current()
    // Gives a machine its services: called before a file's modules load and again before each of its tests, on many
    // threads. What it returns lives until the next call.
    std::function<std::shared_ptr<void>(Vm&)> prepare;
};

// The results in the order of the files' and the tests' names.
std::vector<TestResult> RunTests(const TestsDesc& desc);

} // namespace air::script
