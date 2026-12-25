// Modules, programs, hot reload, packs and jobs.

#include "Await.h"
#include "TestFolder.h"
#include "TestFramework.h"
#include "air/core/TaskSystem.h"
#include "air/script/Program.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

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

// A program from files in memory that keeps its errors.
struct Fixture
{
    explicit Fixture(std::map<std::string, std::string> files, TaskSystem* tasks = nullptr)
        : source(std::make_shared<script::MemorySource>(std::move(files))),
          program(
              {.vm = {.api = &CoreApi(), .onError = [this](const script::Error& error) { errors.push_back(error); }},
               .scripts = source,
               .tasks = tasks})
    {
    }
    double Number(const std::string& callback) { return program.Evaluate<double>(callback).value_or(-1.0); }
    std::string LastError() const { return errors.empty() ? std::string() : errors.back().message; }

    std::vector<script::Error> errors;
    std::shared_ptr<script::MemorySource> source;
    script::Program program;
};

bool Holds(const std::string& text, std::string_view part)
{
    if (text.find(part) == std::string::npos)
    {
        std::printf("  \"%s\" does not hold \"%s\"\n", text.c_str(), std::string(part).c_str());
        return false;
    }
    return true;
}

} // namespace

TEST(Script_Modules_ResolvePathsFromTheRequiringFile)
{
    const auto resolve = [](std::string_view from, std::string_view request)
    {
        std::string error;
        const std::string file = script::ResolveModule(from, request, error);
        return file.empty() ? "error: " + error : file;
    };
    EXPECT(resolve("main.luau", "./ships") == "ships.luau");
    EXPECT(resolve("systems/fuel.luau", "./walk") == "systems/walk.luau");
    EXPECT(resolve("systems/fuel.luau", "../items/list") == "items/list.luau");
    EXPECT(resolve("systems/fuel.luau", "@design/rules.json") == "@design/rules.json");
    EXPECT(resolve("@design/a/b.luau", "../c") == "@design/c.luau");
    EXPECT(Holds(resolve("main.luau", "../out"), "leads out of the scripts"));
    EXPECT(Holds(resolve("@design/a.luau", "../out"), "leads out of the scripts"));
    EXPECT(Holds(resolve("main.luau", "ships"), "must start with"));
    EXPECT(Holds(resolve("main.luau", "./ships.luau"), "without its ending"));
    EXPECT(Holds(resolve("main.luau", ".//ships"), "empty part"));
    // No way round the folder on any system.
    for (const char* request : {"./C:/secret.json", "@design/C:/secret.json", "./..\\..\\secret.json", "./a\nb"})
    {
        EXPECT(Holds(resolve("main.luau", request), "a character that no file's name has"));
    }
    for (const char* path : {"", "/a.wav", "../a.wav", "a/../../b.wav", "C:/a.wav", "a\\b.wav", "a//b.wav", "a/"})
    {
        EXPECT(!script::IsInside(path));
    }
    EXPECT(script::IsInside("a.wav") && script::IsInside("steps/on stone/1.5.wav"));
}

TEST(Script_Modules_RunOnceAndReturnReadOnlyValues)
{
    Fixture test({{"main.luau", "local a = require('./a') local b = require('./b')\n"
                                "return {start = function() return {} end, value = function() return a.n + b.n end,\n"
                                "write = function() a.n = 5 end}"},
                  {"a.luau", "return {n = 1}"},
                  {"b.luau", "local a = require('./a') return {n = a.n * 10, same = a}"}});
    EXPECT(test.program.Start());
    EXPECT(test.Number("value") == 11.0);
    EXPECT(test.program.GetModules().GetLoaded() == (std::vector<std::string>{"a.luau", "b.luau", "main.luau"}));
    EXPECT(!test.program.Call("write"));
    EXPECT(Holds(test.LastError(), "main.luau:3: attempt to modify a readonly table"));
}

TEST(Script_Modules_SayWhatIsWrongWithARequire)
{
    const auto error = [](std::map<std::string, std::string> files)
    {
        Fixture test(std::move(files));
        return test.program.Start() ? "it started" : test.LastError();
    };
    EXPECT(
        Holds(error({{"main.luau", "\nreturn require('./gone')"}}), "main.luau:2: require: gone.luau does not exist"));
    EXPECT(Holds(error({{"main.luau", "return require('./a')"}, {"a.luau", "return {\n  x = = 1\n}"}}), "a.luau:2: "));
    EXPECT(Holds(error({{"main.luau", "return require('./a')"}, {"a.luau", "local x = nil\nreturn x.y"}}),
                 "a.luau:2: attempt to index nil with 'y'"));
    EXPECT(Holds(error({{"main.luau", "return require('./a')"},
                        {"a.luau", "return {b = require('./b')}"},
                        {"b.luau", "return {a = require('./a')}"}}),
                 "in a circle: a.luau -> b.luau -> a.luau"));
    EXPECT(Holds(error({{"main.luau", "local x = 1"}}), "main.luau returns nothing"));
    EXPECT(Holds(
        error({{"main.luau", "return {start = function() require('./a') return {} end}"}, {"a.luau", "return 1"}}),
        "require belongs at the top of a module"));
    EXPECT(Holds(error({}), "main.luau does not exist"));
}

TEST(Script_Modules_ReadDataFilesAsReadOnlyTables)
{
    Fixture test({{"main.luau", "local rules = require('./rules.json')\n"
                                "return {value = function() return rules.walker.speed + #rules.list end,\n"
                                "write = function() rules.walker.speed = 2 end}"},
                  {"rules.json", "{\"walker\": {\"speed\": 1.5}, \"list\": [1, 2, 3]}"}});
    EXPECT(test.program.Start());
    EXPECT(test.Number("value") == 4.5);
    EXPECT(!test.program.Call("write") && Holds(test.LastError(), "readonly"));
    Fixture broken({{"main.luau", "return require('./rules.json')"}, {"rules.json", "{\"walker\": }"}});
    EXPECT(!broken.program.Start() && Holds(broken.LastError(), "rules.json: "));
}

TEST(Script_Program_KeepsItsStateFromCallToCall)
{
    Fixture test({{"main.luau", "return {start = function(first, second) return {n = first + second} end,\n"
                                "step = function(state, dt) state.n += dt end,\n"
                                "value = function(state) return state.n end}"}});
    EXPECT(!test.program.Call("step", 1.0)); // nothing runs yet
    EXPECT(test.program.Start(1.0, 2.0));
    EXPECT(test.program.Call("step", 0.5) && test.program.Call("step", 0.5));
    EXPECT(test.Number("value") == 4.0);
    EXPECT(test.program.Has("step") && !test.program.Has("frame"));
    EXPECT(test.program.Call("frame", 1.0)); // a callback it does not have
    EXPECT(test.program.Start(1.0, 1.0) && test.Number("value") == 2.0);
    test.program.Stop();
    EXPECT(!test.program.IsRunning());
    EXPECT(test.errors.empty());
}

void Rest(double seconds)
{
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
}

// A call's limit is one on time, which a machine that has none for the test's threads uses up as well: what has to go
// on goes on at one of a few tries.
template <typename Try> bool AtOneOfFiveTries(Try&& goesOn)
{
    for (int i = 0; i < 5; ++i)
    {
        if (goesOn())
        {
            return true;
        }
    }
    return false;
}

// An endless loop would be there at every step: the program ends with the first one, also where a script keeps the
// error to itself, where a job loops, and where the engine itself takes so long.
TEST(Script_Program_EndsWithACallThatTakesTooLong)
{
    script::Api api;
    script::AddCoreModules(api);
    api.Module("air.slow", "For this test.").Function<&Rest>("rest", "seconds", "Waits.");
    struct Case
    {
        std::string first, second; // what the steps do
        size_t errors;             // how many are told, the last one that the program ends
    };
    const Case cases[] = {
        {"", "while true do end", 2},
        {"", "pcall(function() while true do end end)", 2},
        {"", "air.jobs.map(endless, {1})", 2},
        {"", "pcall(air.jobs.map, endless, {1})", 1},
        {"", "air.slow.rest(0.3)", 1},
        // The second step waits for the rest of the job's time, less than its own limit, and the job may well end.
        {"state.job = air.jobs.start(endless, 1) air.slow.rest(0.1)", "air.jobs.finish(state.job)", 2},
        {"state.job = air.jobs.start(resting, 0.3) air.slow.rest(0.1)", "air.jobs.finish(state.job)", 1},
    };
    for (const Case& c : cases)
    {
        std::vector<script::Error> errors;
        const auto source = std::make_shared<script::MemorySource>(std::map<std::string, std::string>{
            {"endless.luau", "return function(_) while true do end end"},
            {"resting.luau", "return function(seconds) air.slow.rest(seconds) return 1 end"},
            {"main.luau", "local endless, resting = require('./endless'), require('./resting')\n"
                          "return {start = function(late) return {n = 0, late = late} end,\n"
                          "step = function(state) state.n += 1\n"
                          "if state.n == state.late - 1 then " +
                              c.first + " end\nif state.n == state.late then " + c.second +
                              " end end,\nsteps = function(state) return state.n end}"}});
        script::Program program({.vm = {.api = &api,
                                        .callLimit = 0.25,
                                        .onError = [&](const script::Error& error) { errors.push_back(error); }},
                                 .scripts = source});
        EXPECT(AtOneOfFiveTries(
            [&]
            {
                errors.clear();
                return program.Start(2) && program.Call("step") && program.Evaluate<double>("steps") == 1.0;
            }));
        EXPECT(!program.Call("step") && !program.IsRunning() && !program.Evaluate<double>("steps"));
        EXPECT(errors.size() == c.errors && Holds(errors.front().message, "took longer than 0.25 s") &&
               Holds(errors.back().message, "main.luau: the program ends"));
        EXPECT(AtOneOfFiveTries(
            [&]
            {
                errors.clear();
                return program.Start(0) && program.Call("step") && program.Call("step") && errors.empty();
            }));
    }
}

// A job on another thread sends an errand, which the thread that waits for the job takes up meanwhile.
struct Errand
{
    TaskSystem tasks{1};
    std::atomic<bool> jobBegan{false}, taken{false};

    static bool OnWorker() { return sCurrent->tasks.IsWorkerThread(); }
    static void AwaitJob() { Await(sCurrent->jobBegan); }
    static void Send()
    {
        sCurrent->jobBegan = true;
        // As urgent as what it waits for: a thread that is no worker takes up nothing less.
        sCurrent->tasks.Launch("Errand", [] { sCurrent->taken = true, Rest(0.6); }, {}, TaskPriority::High);
        Await(sCurrent->taken);
    }
    static void Await(const std::atomic<bool>& flag)
    {
        while (!flag)
        {
            std::this_thread::yield();
        }
    }

    // Whether a program goes on whose first step is `step`, with calls of at most 0.5 s, and the errors it tells.
    static std::vector<script::Error> Run(const std::string& job, const std::string& step, bool& goesOn)
    {
        Errand errand;
        sCurrent = &errand;
        script::Api api;
        script::AddCoreModules(api);
        api.Module("air.errand", "For these tests.")
            .Function<&Rest>("rest", "seconds", "Waits.")
            .Function<&OnWorker>("onWorker", "", "Whether another thread runs this than the step's.")
            .Function<&AwaitJob>("awaitJob", "", "Waits until the errand is sent.")
            .Function<&Send>("send", "", "Sends it, and waits until it is taken.");
        const auto source = std::make_shared<script::MemorySource>(std::map<std::string, std::string>{
            {"job.luau", "return function(_) " + job + " return 1 end"},
            {"main.luau", "local job = require('./job')\n"
                          "return {start = function() return {n = 0} end, step = function(state) " +
                              step + " for i = 1, 5000 do state.n += 1 end end}"}});
        std::vector<script::Error> errors;
        script::Program program({.vm = {.api = &api,
                                        .callLimit = 0.5,
                                        .onError = [&](const script::Error& error) { errors.push_back(error); }},
                                 .scripts = source,
                                 .tasks = &errand.tasks});
        const u64 before = TaskSystem::GetHelpedNs();
        goesOn = program.Start() && program.Call("step") && program.IsRunning();
        EXPECT(TaskSystem::GetHelpedNs() - before > 500'000'000); // else nothing was tried
        return errors;
    }

    static inline Errand* sCurrent = nullptr;
};

// A thread that waits takes up what is queued: a shader that compiles, or another game's tests. That is not the call's
// time, neither for the loop that comes after nor at its end.
TEST(Script_Program_GoesOnWhenItsThreadWorkedForOthers)
{
    EXPECT(AtOneOfFiveTries(
        []
        {
            bool goesOn = false;
            const std::vector<script::Error> errors = Errand::Run(
                "air.errand.send()",
                "local started = air.jobs.start(job, 1) air.errand.awaitJob() air.jobs.finish(started)", goesOn);
            return goesOn && errors.empty();
        }));
}

// The time of the jobs that it waits for is: one of a map went beyond the limit on another thread.
TEST(Script_Program_EndsWithAJobThatTakesTooLongElsewhere)
{
    EXPECT(AtOneOfFiveTries(
        []
        {
            bool goesOn = true;
            const std::vector<script::Error> errors = Errand::Run(
                "if air.errand.onWorker() then air.errand.send() air.errand.rest(0.6) else air.errand.awaitJob() end",
                "air.jobs.map(job, {1, 2})", goesOn);
            return !goesOn && errors.size() == 1 && Holds(errors[0].message, "main.luau: the program ends");
        }));
}

TEST(Script_Program_ReloadsCodeUnderTheState)
{
    Fixture test({{"main.luau", "local rule = require('./rule')\n"
                                "return {start = function() return {n = 0, reloads = 0} end,\n"
                                "step = function(state) state.n = rule.next(state.n) end,\n"
                                "reloaded = function(state) state.reloads += 1 end,\n"
                                "value = function(state) return state.n end,\n"
                                "reloads = function(state) return state.reloads end}"},
                  {"rule.luau", "return {next = function(n) return n + 1 end}"},
                  {"other.luau", "return {}"}});
    EXPECT(test.program.Start());
    test.program.Call("step");
    EXPECT(test.Number("value") == 1.0);

    test.source->Set("rule.luau", "return {next = function(n) return n + 100 end}");
    script::ReloadResult result = test.program.Reload();
    EXPECT(result.ok && result.changed == std::vector<std::string>{"rule.luau"});
    EXPECT(result.ran == (std::vector<std::string>{"rule.luau", "main.luau"}));
    test.program.Call("step");
    EXPECT(test.Number("value") == 101.0 && test.Number("reloads") == 1.0);

    // Nothing changed, or nothing that runs.
    EXPECT(test.program.Reload().ran.empty());
    test.source->Set("other.luau", "return {1}");
    result = test.program.Reload();
    EXPECT(result.ok && result.ran.empty() && test.Number("reloads") == 1.0);
}

TEST(Script_Program_KeepsTheOldCodeWhenTheNewOneFails)
{
    Fixture test({{"main.luau", "local a, b = require('./a'), require('./b')\n"
                                "return {value = function() return a.n + b.n end}"},
                  {"a.luau", "return {n = 1}"},
                  {"b.luau", "return {n = 10}"}});
    EXPECT(test.program.Start());
    // One good change and one that does not compile: neither is taken.
    test.source->Set("a.luau", "return {n = 2}");
    test.source->Set("b.luau", "return {n = }");
    script::ReloadResult result = test.program.Reload();
    EXPECT(!result.ok && Holds(result.error, "b.luau:1: "));
    EXPECT(test.Number("value") == 11.0);
    // One that compiles and fails while it runs.
    test.source->Set("b.luau", "return {n = nil + 1}");
    EXPECT(!test.program.Reload().ok);
    EXPECT(test.Number("value") == 11.0);
    // Mending the one file brings the other's change along.
    test.source->Set("b.luau", "return {n = 20}");
    result = test.program.Reload();
    EXPECT(result.ok && test.Number("value") == 22.0);
    // A module that is gone, and back.
    test.source->Remove("a.luau");
    result = test.program.Reload();
    EXPECT(!result.ok && Holds(result.error, "a.luau does not exist") && test.Number("value") == 22.0);
    test.source->Set("a.luau", "return {n = 3}");
    EXPECT(test.program.Reload().ok && test.Number("value") == 23.0);
}

TEST(Script_Program_ForgetsAFileThatNothingRequires)
{
    const auto main = [](const std::string& part)
    { return "local part = require('./" + part + "')\nreturn {value = function() return part.n end}"; };
    Fixture test({{"main.luau", main("old")}, {"old.luau", "return {n = 1}"}});
    EXPECT(test.program.Start() && test.Number("value") == 1.0);
    test.source->Remove("old.luau"); // renamed
    test.source->Set("new.luau", "return {n = 2}");
    test.source->Set("main.luau", main("new"));
    const script::ReloadResult result = test.program.Reload();
    EXPECT(result.ok && result.ran == (std::vector<std::string>{"new.luau", "main.luau"}));
    EXPECT(test.program.GetModules().GetLoaded() == result.ran && test.Number("value") == 2.0);
    test.source->Set("new.luau", "return {n = 3}");
    EXPECT(test.program.Reload().ok && test.Number("value") == 3.0);
    // A file of the old name is nothing to the program until it asks for it.
    test.source->Set("old.luau", "return {n = }");
    EXPECT(test.program.Reload().ok && test.Number("value") == 3.0);
    test.source->Set("main.luau", main("old"));
    EXPECT(!test.program.Reload().ok && test.Number("value") == 3.0);
    test.source->Set("old.luau", "return {n = 4}");
    EXPECT(test.program.Reload().ok && test.Number("value") == 4.0);
    EXPECT(test.errors.size() == 1);
}

TEST(Script_Program_ReloadsDataFiles)
{
    Fixture test(
        {{"main.luau", "local rules = require('./rules.json')\nreturn {value = function() return rules.n end}"},
         {"rules.json", "{\"n\": 1}"}});
    EXPECT(test.program.Start() && test.Number("value") == 1.0);
    test.source->Set("rules.json", "{\"n\": 2}");
    EXPECT(test.program.Reload().ok && test.Number("value") == 2.0);
}

TEST(Script_Program_WatchesAFolder)
{
    const TestFolder folder("air_script_watch");
    folder.Write("scripts/main.luau", "local rules = require('@design/rules.json')\n"
                                      "return {value = function() return rules.n end}");
    folder.Write("scripts/.luaurc", "{\"aliases\": {\"design\": \"../design\"}}");
    folder.Write("design/rules.json", "{\"n\": 1}");
    TaskSystem tasks(2);
    script::Program program({.vm = {.api = &CoreApi()},
                             .scripts = script::OpenFolder(folder.path / "scripts"),
                             .watch = true,
                             .tasks = &tasks});
    EXPECT(program.Start() && program.Evaluate<double>("value") == 1.0);
    folder.Write("design/rules.json", "{\"n\": 25}");
    std::optional<script::ReloadResult> result;
    airtest::Await([&] { return result.has_value(); }, [&] { result = program.Poll(); });
    EXPECT(result && result->ok && result->changed == std::vector<std::string>{"@design/rules.json"});
    EXPECT(program.Evaluate<double>("value") == 25.0);
}

TEST(Script_Pack_RunsWithoutItsSources)
{
    const TestFolder folder("air_script_pack");
    folder.Write("main.luau", "local a = require('./parts/a') local rules = require('./rules.json')\n"
                              "return {value = function() return a.n + rules.n end,\n"
                              "fail = function() local t = nil\nreturn t.x end}");
    folder.Write("parts/a.luau", "return {n = 40}");
    folder.Write("rules.json", "{\"n\": 2}");
    const std::filesystem::path pack = folder.path / "game.pack";
    const std::shared_ptr<const script::Source> source = script::OpenFolder(folder.path);
    EXPECT(source && script::WritePack(*source, pack).empty());
    const std::shared_ptr<const script::Source> packed = script::OpenPack(pack);
    EXPECT(packed && packed->List().size() == 3);
    std::vector<script::Error> errors;
    script::Program program({.vm = {.api = &CoreApi(), .onError = [&](const script::Error& e) { errors.push_back(e); }},
                             .scripts = packed});
    EXPECT(program.Start() && program.Evaluate<double>("value") == 42.0);
    EXPECT(!program.Call("fail") && errors.size() == 1 &&
           Holds(errors[0].message, "main.luau:4: attempt to index nil"));

    folder.Write("parts/a.luau", "return {n = }");
    folder.Write("rules.json", "{");
    const std::string problems = script::WritePack(*source, pack);
    EXPECT(Holds(problems, "parts/a.luau:1: ") && Holds(problems, "rules.json: "));
    EXPECT(script::OpenPack(folder.path / "rules.json") == nullptr);
}

namespace
{

const std::map<std::string, std::string> kJobs = {{"main.luau", R"(
        local square, fail = require("./jobs/square"), require("./jobs/fail")
        return {
            map = function(_, count: number)
                local inputs = table.create(count)
                for i = 1, count do inputs[i] = { n = i, at = vector.create(i, 0, 0), name = `item {i}` } end
                local sum = 0
                for i, result in air.jobs.map(square, inputs) do
                    assert(result.n == i * i and result.name == `item {i}` and result.at.x == i * 2, result.name)
                    sum += result.random
                end
                return sum
            end,
            background = function()
                local running = {}
                for i = 1, 50 do running[i] = air.jobs.start(square, { n = i, at = vector.zero, name = "" }) end
                local sum = 0
                for _, job in running do sum += air.jobs.finish(job).n end
                return sum
            end,
            failing = function() return #air.jobs.map(fail, { 1, 2, 3 }) end,
            wrong = function() return #air.jobs.map(function(x) return x end, { 1 }) end,
            unsendable = function() return #air.jobs.map(square, { { n = print } }) end,
            twice = function()
                local job = air.jobs.start(square, { n = 1, at = vector.zero, name = "" })
                air.jobs.finish(job)
                return air.jobs.finish(job).n
            end,
            dropped = function()
                air.jobs.drop(air.jobs.start(fail, 1))
                return 1
            end,
        }
    )"},
                                                  {"jobs/square.luau", R"(
        local double = require("../double")
        return function(input)
            return { n = input.n * input.n, at = double(input.at), name = input.name, random = math.random() }
        end
    )"},
                                                  {"jobs/fail.luau", R"(
        return function(input)
            if input > 1 then error(`no {input}`) end
            return input
        end
    )"},
                                                  {"double.luau", "return function(v) return v * 2 end"}};

} // namespace

TEST(Script_Jobs_MapGivesTheSameResultsOnAnyNumberOfThreads)
{
    double sums[2] = {};
    for (const u32 workers : {1u, 7u})
    {
        TaskSystem tasks(workers);
        Fixture test(kJobs, &tasks);
        EXPECT(test.program.Start());
        for (int round = 0; round < 3; ++round) // the machines are used again
        {
            sums[workers > 1] += test.program.Evaluate<double>("map", 500).value_or(-1e9);
        }
        EXPECT(test.program.Evaluate<double>("map", 0) == 0.0);
        EXPECT(test.program.GetJobs().GetMachineCount() <= workers + 1);
        EXPECT(test.errors.empty());
    }
    EXPECT(sums[0] > 0.0 && sums[0] == sums[1]);
}

TEST(Script_Jobs_RunInTheBackground)
{
    TaskSystem tasks(3);
    Fixture test(kJobs, &tasks);
    EXPECT(test.program.Start());
    EXPECT(test.Number("background") == 42925.0); // 1 + 4 + ... + 2500
    EXPECT(test.Number("dropped") == 1.0);
    EXPECT(test.errors.empty());
    EXPECT(test.Number("twice") == -1.0 &&
           Holds(test.LastError(), "air.jobs.finish: this job was finished or dropped"));
}

TEST(Script_Jobs_BringTheirErrorsBack)
{
    TaskSystem tasks(3);
    Fixture test(kJobs, &tasks);
    EXPECT(test.program.Start());
    EXPECT(test.Number("failing") == -1.0);
    EXPECT(Holds(test.LastError(), "air.jobs.map: input 2: jobs/fail.luau:3: no 2")); // the first in order, always
    EXPECT(test.Number("wrong") == -1.0 && Holds(test.LastError(), "a job is the function that a module returns"));
    EXPECT(test.Number("unsendable") == -1.0 && Holds(test.LastError(), "a function cannot go to another thread"));
    EXPECT(test.program.Evaluate<double>("map", 10).has_value()); // and go on working
}

TEST(Script_Jobs_RunTheReloadedCode)
{
    TaskSystem tasks(3);
    Fixture test({{"main.luau", "local job = require('./job')\n"
                                "return {value = function() return air.jobs.map(job, {1, 2, 3})[3] end}"},
                  {"job.luau", "return function(n) return n + 1 end"}},
                 &tasks);
    EXPECT(test.program.Start() && test.Number("value") == 4.0);
    test.source->Set("job.luau", "return function(n) return n * 100 end");
    EXPECT(test.program.Reload().ok && test.Number("value") == 300.0);
    // Refused code does not reach the jobs either.
    test.source->Set("job.luau", "return function(n) return n * end");
    EXPECT(!test.program.Reload().ok && test.Number("value") == 300.0);
}

// A module may hand on what another one returns: the job is still the other's.
TEST(Script_Jobs_RunTheModuleTheirFunctionIsFrom)
{
    Fixture test({{"main.luau", "local job = require('./job')\nlocal same = require('./same')\n"
                                "return {value = function() return air.jobs.map(job, {7})[1] end,\n"
                                "other = function() return air.jobs.map(same, {7})[1] end}"},
                  {"same.luau", "return require('./job')"},
                  {"job.luau", "return function(n) return n end"}});
    EXPECT(test.program.Start() && test.Number("value") == 7.0 && test.Number("other") == 7.0);
    test.source->Set("same.luau", "return function(n) return 100 * n end");
    EXPECT(test.program.Reload().ok && test.Number("value") == 7.0 && test.Number("other") == 700.0);
    test.source->Set("main.luau", "local job = require('./job')\n"
                                  "return {value = function() return air.jobs.map(job, {7})[1] end}");
    test.source->Remove("same.luau");
    EXPECT(test.program.Reload().ok && test.Number("value") == 7.0 && test.errors.empty());
}

// Two modules hand on a function of a third one. Whichever of them changes or goes, the job stays what it is.
TEST(Script_Jobs_OutliveTheModuleThatHandedThemOnFirst)
{
    const auto main = [](const std::string& first)
    {
        return first + "local b = require('./b')\n"
                       "return {value = function() return air.jobs.map(b, {7})[1] end}";
    };
    Fixture test({{"main.luau", main("local a = require('./a')\n")},
                  {"a.luau", "return require('./all').double"},
                  {"b.luau", "return require('./all').double"},
                  {"all.luau", "return {double = function(n) return 2 * n end}"}});
    EXPECT(test.program.Start() && test.Number("value") == 14.0);
    test.source->Set("a.luau", "return function(n) return 100 * n end");
    EXPECT(test.program.Reload().ok && test.Number("value") == 14.0);
    test.source->Set("main.luau", main(""));
    EXPECT(test.program.Reload().ok && test.Number("value") == 14.0 && test.errors.empty());
}

TEST(Script_Jobs_DoNotRunWhileModulesLoad)
{
    Fixture test({{"main.luau", "local job = require('./job')\nlocal made = air.jobs.map(job, {1, 2})\n"
                                "return {value = function() return made[1] end}"},
                  {"job.luau", "return function(n) return n + 1 end"}});
    EXPECT(!test.program.Start());
    EXPECT(Holds(test.LastError(), "main.luau:2: air.jobs.map: jobs run when the game does, not while its modules"));
}

TEST(Script_Jobs_DrawTheirRandomNumbersFromTheSeed)
{
    Fixture test({{"main.luau", "local job = require('./job')\n"
                                "return {value = function()\n"
                                "local drawn = air.jobs.map(job, {1, 2})\n"
                                "assert(drawn[1] ~= drawn[2], 'the same numbers twice')\n"
                                "return drawn[1] + 10 * drawn[2] + 100 * air.jobs.finish(air.jobs.start(job, 3))\n"
                                "end}"},
                  {"job.luau", "return function() return math.random() end"}});
    EXPECT(test.program.Start());
    const double first = test.Number("value");
    const double second = test.Number("value");
    EXPECT(first > 0.0 && second != first);
    test.program.Seed(7);
    const double other = test.Number("value");
    EXPECT(other != first && other != second);
    test.program.Seed(1); // what a machine starts with
    EXPECT(test.Number("value") == first && test.Number("value") == second);
    EXPECT(test.errors.empty());
}

TEST(Script_Jobs_AreForgottenWhenTheProgramStops)
{
    Fixture test({{"main.luau", "local job = require('./job')\nlocal kept = {}\n"
                                "return {start = function(old) if not old then kept.job = air.jobs.start(job, 1) end\n"
                                "return {} end, value = function() return air.jobs.finish(kept.job) end}"},
                  {"job.luau", "return function(n) return n end"}});
    EXPECT(test.program.Start(false) && test.Number("value") == 1.0);
    EXPECT(test.program.Start(false) && test.program.Start(true));
    EXPECT(test.Number("value") == -1.0 && Holds(test.LastError(), "finished or dropped before"));
}

TEST(Script_Jobs_AreForgottenWhenTheStartFails)
{
    Fixture test({{"main.luau", "local job = require('./job')\nlocal kept = {}\n"
                                "return {start = function(works) if works then return {} end\n"
                                "kept.job = air.jobs.start(job, 1) return nil end,\n"
                                "value = function() return air.jobs.finish(kept.job) end}"},
                  {"job.luau", "return function(n) return n end"}});
    EXPECT(!test.program.Start(false) && Holds(test.LastError(), "returned nothing"));
    EXPECT(test.program.Start(true));
    EXPECT(test.Number("value") == -1.0 && Holds(test.LastError(), "finished or dropped before"));
}

TEST(Script_Jobs_AreStartedByWhatWaitedThroughAReload)
{
    Fixture test({{"main.luau", "local World = require('@air/world')\nlocal job = require('./job')\n"
                                "return {start = function()\n"
                                "local world = World.new({systems = {}})\n"
                                "world.tasks:start(function(task)\n"
                                "task:wait(2) world.state.first = task:run(job, 7)\n"
                                "task:wait(2) world.state.second = task:run(job, 7) end)\n"
                                "return world end,\n"
                                "step = function(world) world:step(1) end,\n"
                                "value = function(world) return world.state.first or 0 end}"},
                  {"job.luau", "return function(n) return n end"}});
    const auto step = [&](int times)
    {
        for (int i = 0; i < times; ++i)
        {
            test.program.Call("step");
        }
    };
    EXPECT(test.program.Start());
    step(1);
    test.source->Set("job.luau", "return function(n) return 10 * n end");
    EXPECT(test.program.Reload().ok);
    test.program.GetVm().CollectAllGarbage(); // the task alone holds the function from before
    step(4);
    EXPECT(test.errors.empty() && test.Number("value") == 70.0); // the code of now
    test.source->Set("main.luau", "return {step = function(world) world:step(1) end}");
    test.source->Remove("job.luau");
    EXPECT(test.program.Reload().ok);
    step(4);
    EXPECT(Holds(test.LastError(), "job.luau is no part of the program any more"));
}

TEST(Script_Jobs_TellOfTooLittleMemory)
{
    // The program holds one block and hands it over three times: the job's machine gets more than its limit.
    std::vector<script::Error> errors;
    const auto source = std::make_shared<script::MemorySource>(std::map<std::string, std::string>{
        {"main.luau", "local job = require('./job')\n"
                      "return {value = function(_, size, copy)\n"
                      "local block = buffer.create(size)\n"
                      "return air.jobs.map(job, {{blocks = {block, block, block}, copy = copy}})[1] end}"},
        {"job.luau", "return function(input)\n"
                     "local size = 0\n"
                     "for _, block in input.blocks do size += buffer.len(block) end\n"
                     "return if input.copy then #buffer.tostring(input.blocks[1]) else size end"}});
    script::Program program({.vm = {.api = &CoreApi(),
                                    .memoryLimit = size_t(8) << 20,
                                    .onError = [&](const script::Error& error) { errors.push_back(error); }},
                             .scripts = source});
    EXPECT(program.Start());
    EXPECT(program.Evaluate<int>("value", 3 << 20, false) == 9 << 20); // what it is handed is not its fault
    EXPECT(errors.empty() && !program.Evaluate<int>("value", 3 << 20, true));
    EXPECT(errors.size() == 1 && Holds(errors[0].message, "air.jobs.map: input 1: not enough memory"));
    EXPECT(program.Evaluate<int>("value", 1000, true) == 1000); // and goes on
}

TEST(Script_Tasks_AConditionThatFailsEndsItsTaskAlone)
{
    Fixture test({{"main.luau", "local World = require('@air/world')\n"
                                "return {start = function()\n"
                                "local world = World.new({systems = {}})\n"
                                "local function wait(name, ready)\n"
                                "world.tasks:start(function(task) task:waitUntil(ready) world.state[name] = true end)\n"
                                "end\n"
                                "wait('first', function() return world.steps >= 3 end)\n"
                                "wait('broken', function() return world.gone.open end)\n"
                                "wait('last', function() return world.steps >= 3 end)\n"
                                "return world end,\n"
                                "step = function(world) world:step(1) end,\n"
                                "value = function(world) return (if world.state.first then 1 else 0)\n"
                                "+ (if world.state.last then 2 else 0) + 10 * world.tasks:count() end}"}});
    EXPECT(test.program.Start());
    EXPECT(test.program.Call("step") && test.program.Call("step"));
    EXPECT(test.errors.size() == 1 && Holds(test.LastError(), "main.luau:8: attempt to index nil with 'open'"));
    EXPECT(test.Number("value") == 20.0);
    EXPECT(test.program.Call("step") && test.program.Call("step"));
    EXPECT(test.Number("value") == 3.0 && test.errors.size() == 1);
}
