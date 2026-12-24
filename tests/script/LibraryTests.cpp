// The library scripts build on, by its own tests in Luau (tests/script/library), and the runner of such tests.

#include "TestFramework.h"
#include "air/core/TaskSystem.h"
#include "air/script/Tests.h"

#include <string>

using namespace air;

namespace
{

const script::Api& CoreApi()
{
    static script::Api api;
    static const bool filled = [] { return script::AddCoreModules(api), true; }();
    (void)filled;
    return api;
}

} // namespace

TEST(Script_Library_PassesItsTests)
{
    const std::shared_ptr<const script::Source> scripts = script::OpenFolder(AIR_SOURCE_DIR "/tests/script/library");
    EXPECT(scripts != nullptr);
    for (const script::NativeCode native : {script::NativeCode::Off, script::NativeCode::All})
    {
        const std::vector<script::TestResult> results =
            script::RunTests({.vm = {.api = &CoreApi(), .native = native}, .scripts = scripts});
        EXPECT(results.size() > 30);
        for (const script::TestResult& result : results)
        {
            if (!result.ok)
            {
                std::printf("  %s: %s\n    %s\n%s\n", result.file.c_str(), result.name.c_str(),
                            result.error.message.c_str(), result.error.trace.c_str());
            }
            EXPECT(result.ok);
        }
    }
}

TEST(Script_Tests_ReportEveryKindOfFailure)
{
    const auto scripts = std::make_shared<script::MemorySource>(std::map<std::string, std::string>{
        {"a.test.luau", "return {second = function() error('no') end, first = function() end,\n"
                        "guarded = function() air.debug.guard('part', function() error('inside') end) end}"},
        {"broken.test.luau", "return {"},
        {"empty.test.luau", "return {}"},
        {"plain.luau", "error('not a test')"}});
    const std::vector<script::TestResult> all = script::RunTests({.vm = {.api = &CoreApi()}, .scripts = scripts});
    EXPECT(all.size() == 5);
    EXPECT(all[0].name == "first" && all[0].ok);
    EXPECT(all[1].name == "guarded" && !all[1].ok && all[1].error.message.ends_with("inside"));
    EXPECT(all[2].name == "second" && !all[2].ok && all[2].error.message == "a.test.luau:1: no");
    EXPECT(all[3].file == "broken.test.luau" && !all[3].ok && all[3].name.empty());
    EXPECT(all[4].file == "empty.test.luau" && !all[4].ok);
    const std::vector<script::TestResult> some =
        script::RunTests({.vm = {.api = &CoreApi()}, .scripts = scripts, .filter = "a.test.luau: sec"});
    EXPECT(some.size() == 3 && some[0].name == "second"); // files that do not run are never left out
}
