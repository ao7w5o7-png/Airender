#pragma once

// What a Vm holds, for the files of this module.

#include "Profile.h"

#include "air/script/Vm.h"

#include <lua.h>
#include <lualib.h>

#include <array>
#include <chrono>
#include <vector>

namespace air::script
{

struct Vm::Impl
{
    static constexpr u32 kMaxServices = 32;

    VmDesc desc;
    VmStats stats;
    lua_State* state = nullptr; // the main thread of the machine
    bool nativeCode = false;    // the generator was created for this machine
    std::array<void*, kMaxServices> services{};
    std::vector<int> names; // detail::PushName: references of the names of enums, by their number
    int handler = 0;        // the reference of the function that turns an error into a message with its trace
    int seeder = 0;         // that of math.randomseed, which scripts do not have
    int refs = 0;           // Refs alive

    // The call in progress.
    int depth = 0;
    std::chrono::steady_clock::time_point deadline;
    u64 helpedNs = 0;   // TaskSystem::GetHelpedNs when it began
    int untilCheck = 0; // interrupts until the clock is read again
    bool late = false;  // it, or the last one, went beyond its limit, or waited for a job that did
    std::unique_ptr<Profile> profile;

    Error pending;             // of the call that is failing
    std::optional<Error> last; // reported
    std::string repeated;      // the message logged last
    u64 repeats = 0;
    size_t bytesAfterCollection = 0; // when the last cycle ended

    // Loads bytecode as a function onto lua's stack, compiled to machine code where it is to be. False: the message is
    // on top instead.
    bool Load(lua_State* lua, const std::string& chunkName, const std::string& bytecode);
    // Calls the function below `arguments` values on lua's stack under the handler and the limits. False: the error is
    // `pending` and nothing is left on the stack.
    bool Call(lua_State* lua, int arguments, int results);
    // Whether the call in progress is beyond its limit. A thread that waits, for jobs or for the engine, takes up other
    // tasks meanwhile, however long they are: their time is not the call's.
    bool IsOverdue() const;
};

// The calls on a stack, innermost first, from `level` on.
std::string Trace(lua_State* lua, int level);

} // namespace air::script
