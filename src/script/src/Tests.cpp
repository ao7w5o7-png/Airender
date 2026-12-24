#include "air/script/Tests.h"

#include "VmImpl.h"

#include "air/core/Assert.h"
#include "air/script/Jobs.h"

#include <algorithm>
#include <chrono>
#include <format>

namespace air::script
{

namespace
{

// The names of a table's functions, sorted.
std::vector<std::string> FunctionNames(Vm& vm, const Ref& table)
{
    std::vector<std::string> names;
    lua_State* lua = vm.GetState();
    lua_checkstack(lua, LUA_MINSTACK);
    vm.Push(lua, table);
    if (lua_istable(lua, -1))
    {
        for (int i = 0; (i = lua_rawiter(lua, -1, i)) >= 0; lua_pop(lua, 2))
        {
            if (lua_type(lua, -2) == LUA_TSTRING && lua_isfunction(lua, -1))
            {
                names.emplace_back(detail::ReadString(lua, -2));
            }
        }
    }
    lua_pop(lua, 1);
    std::sort(names.begin(), names.end());
    return names;
}

std::vector<TestResult> RunFile(const TestsDesc& desc, const std::string& file)
{
    std::vector<TestResult> results;
    std::vector<Error> errors; // of the test that runs: also those a system's guard kept to itself
    VmDesc vmDesc = desc.vm;
    vmDesc.onError = [&](const Error& error) { errors.push_back(error); };
    Vm vm(vmDesc);
    std::shared_ptr<void> services = desc.prepare ? desc.prepare(vm) : nullptr;
    Modules modules(vm, desc.scripts);
    Jobs jobs(modules, {.vm = desc.vm, .tasks = desc.tasks, .prepare = {}});
    vm.Provide(&jobs);
    const Ref& tests = modules.Get(file.substr(0, file.size() - std::string_view(".luau").size()));
    const std::vector<std::string> names = FunctionNames(vm, tests);
    if (names.empty())
    {
        results.push_back({.file = file, .error = errors.empty() ? Error{file + " returns no tests", {}} : errors[0]});
        return results;
    }
    for (const std::string& name : names)
    {
        if (std::format("{}: {}", file, name).find(desc.filter) == std::string::npos)
        {
            continue;
        }
        errors.clear();
        if (desc.prepare)
        {
            services = desc.prepare(vm); // the old ones go once the new ones are in place
        }
        const auto start = std::chrono::steady_clock::now();
        vm.Call(vm.GetField(tests, name));
        const double milliseconds =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        results.push_back({file, name, errors.empty(), errors.empty() ? Error() : std::move(errors[0]), milliseconds});
    }
    return results;
}

} // namespace

std::vector<TestResult> RunTests(const TestsDesc& desc)
{
    AIR_CHECK(desc.scripts, "script tests need their scripts");
    std::vector<std::string> files;
    for (const SourceFile& file : desc.scripts->List())
    {
        if (file.name.ends_with(kTestEnding))
        {
            files.push_back(file.name);
        }
    }
    std::vector<std::vector<TestResult>> results(files.size());
    TaskSystem& tasks = desc.tasks ? *desc.tasks : TaskSystem::Current();
    tasks.ParallelFor(u32(files.size()), [&](u32 i) { results[i] = RunFile(desc, files[i]); });
    std::vector<TestResult> all;
    for (std::vector<TestResult>& part : results)
    {
        std::move(part.begin(), part.end(), std::back_inserter(all));
    }
    return all;
}

} // namespace air::script
