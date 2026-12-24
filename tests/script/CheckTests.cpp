// The static type checker: what it finds, and what it leaves alone.

#include "TestFramework.h"
#include "air/script/Check.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>

using namespace air;

namespace
{

enum class Tone : u8
{
    Low,
    High
};
struct Note
{
    float length = 1.0f;
    Tone tone = Tone::Low;
};
struct Voice
{
    u64 bits = 0;
};

} // namespace

template <> struct air::script::Enum<Tone>
{
    static constexpr std::string_view kName = "Tone";
    static constexpr EnumValue<Tone> kValues[] = {{"low", Tone::Low}, {"high", Tone::High}};
};
template <> struct air::script::Record<Note>
{
    static constexpr std::string_view kName = "Note";
    static constexpr std::string_view kAbout = "A note.";
    static constexpr auto kFields =
        std::tuple(Field("length", &Note::length, "s"), Field("tone", &Note::tone, "Its height."));
};
template <> struct air::script::Handle<Voice>
{
    static constexpr std::string_view kName = "Voice";
    static constexpr std::string_view kAbout = "Something that sounds.";
    static u64 Pack(Voice voice) { return voice.bits; }
    static Voice Unpack(u64 bits) { return {bits}; }
};

namespace
{

Voice Play(const Note&)
{
    return {};
}
void Stop(Voice) {}

const script::Api& TestApi()
{
    static script::Api api;
    static const bool filled = []
    {
        script::AddCoreModules(api);
        api.Module("game.sound", "Sounds of the test.")
            .Function<&Play>("play", "note", "Starts a note.")
            .Function<&Stop>("stop", "voice", "Ends it.");
        return true;
    }();
    (void)filled;
    return api;
}

std::string Line(const script::Finding& finding)
{
    return std::format("{}:{}:{}: {}: {}", finding.file, finding.line, finding.column,
                       finding.error ? "error" : "warning", finding.message);
}

script::CheckResult Check(std::map<std::string, std::string> files)
{
    return script::CheckScripts(script::MemorySource(std::move(files)), TestApi());
}

script::CheckResult CheckMain(const std::string& text)
{
    return Check({{"main.luau", text}});
}

void Print(const script::CheckResult& result)
{
    for (const script::Finding& finding : result.findings)
    {
        std::printf("  %s\n", Line(finding).c_str());
    }
}

bool Clean(const script::CheckResult& result)
{
    Print(result);
    return result.findings.empty();
}

bool Counts(const script::CheckResult& result, size_t count)
{
    if (result.findings.size() != count)
    {
        Print(result);
    }
    return result.findings.size() == count;
}

// One finding on this line of this file that holds this text.
bool Finds(const script::CheckResult& result, std::string_view file, u32 line, std::string_view part, bool error = true)
{
    for (const script::Finding& finding : result.findings)
    {
        if (finding.file == file && finding.line == line && finding.error == error &&
            finding.message.find(part) != std::string::npos)
        {
            return true;
        }
    }
    std::printf("  no %s at %s:%u with \"%s\" among:\n", error ? "error" : "warning", std::string(file).c_str(), line,
                std::string(part).c_str());
    Print(result);
    return false;
}

} // namespace

TEST(Script_Check_PassesACleanProgram)
{
    const script::CheckResult result = Check({
        {"main.luau", R"(
local fuel = require("./systems/fuel")
local voice = game.sound.play({ length = 2, tone = "high" })
game.sound.stop(voice)
air.log.info(`{fuel.burn(2)}`)
print(math.floor(1.5), require("@air/random").new(1):number())
)"},
        {"systems/fuel.luau", "return { burn = function(amount: number): number return amount * 2 end }"},
    });
    EXPECT(Clean(result));
    EXPECT(result.Passed());
    EXPECT(result.files == 2);
}

TEST(Script_Check_HoldsCallsToTheBoundTypes)
{
    const script::CheckResult result = CheckMain(R"(
air.log.info(5)
game.sound.play({ tone = "loud" })
game.sound.stop(3)
air.log.shout("x")
game.sound.pause()
)");
    EXPECT(Finds(result, "main.luau", 2, "string"));
    EXPECT(Finds(result, "main.luau", 3, "loud"));
    EXPECT(Finds(result, "main.luau", 4, "Voice"));
    EXPECT(Finds(result, "main.luau", 5, "shout"));
    EXPECT(Finds(result, "main.luau", 6, "pause"));
    EXPECT(!result.Passed());
}

TEST(Script_Check_FindsAFunctionAModuleLacks)
{
    const script::CheckResult result = Check({
        {"main.luau", "local fuel = require(\"./fuel\")\nfuel.bunr(1)\n"},
        {"fuel.luau", "return { burn = function(amount: number) return amount end }"},
    });
    EXPECT(Finds(result, "main.luau", 2, "bunr"));
}

TEST(Script_Check_ResolvesRequiresAsTheMachineDoes)
{
    const script::CheckResult result = Check({
        {"main.luau",
         "require(\"./gone\")\nrequire(\"./Systems/fuel\")\nrequire(\"fuel\")\nrequire(\"@air/nothing\")\n"},
        {"systems/fuel.luau", "return require(\"../other\")"},
        {"other.luau", "return {}"},
    });
    EXPECT(Finds(result, "main.luau", 1, "there is no file gone.luau"));
    EXPECT(Finds(result, "main.luau", 2, "there is systems/fuel.luau: names are exact in case"));
    EXPECT(Finds(result, "main.luau", 3, "must start with"));
    EXPECT(Finds(result, "main.luau", 4, "@air/nothing.luau"));
    // Each is told once.
    EXPECT(Counts(result, 4));
}

TEST(Script_Check_FindsModulesThatRequireEachOther)
{
    const script::CheckResult result = Check({
        {"a.luau", "local b = require(\"./b\")\nreturn { b = b }\n"},
        {"b.luau", "local a = require(\"./a\")\nreturn { a = a }\n"},
    });
    Print(result);
    EXPECT(!result.Passed());
}

TEST(Script_Check_HoldsCodeToADataFile)
{
    const std::map<std::string, std::string> files = {
        {"main.luau", R"(
local rules = require("@design/rules.json")
local speed: number = rules.walker.speed
print(speed, rules.walker.sped)
for _, coin in rules.coins do
    print(coin.worth + 1, coin["two words"], coin.shine)
end
local name: number = rules.name
print(name)
)"},
        {"@design/rules.json", R"({ "name": "a\n\"b\"", "walker": { "speed": 2.5 }, "empty": [], "none": null,
            "coins": [ { "worth": 1, "two words": true }, { "worth": 2, "two words": false, "shine": 3 } ] })"},
    };
    const script::CheckResult result = Check(files);
    EXPECT(Finds(result, "main.luau", 4, "sped"));
    EXPECT(Finds(result, "main.luau", 8, "string"));
    EXPECT(Counts(result, 2));
}

TEST(Script_Check_RefusesWritesToData)
{
    const script::CheckResult result = Check({
        {"main.luau", "local rules = require(\"./rules.json\")\nrules.speed = 2\ntable.insert(rules.names, \"b\")\n"},
        {"rules.json", R"({ "speed": 1, "names": [ "a" ] })"},
    });
    EXPECT(Finds(result, "main.luau", 2, "read-only"));
    EXPECT(Finds(result, "main.luau", 3, "read-only"));
    EXPECT(Counts(result, 2));
}

TEST(Script_Check_FindsAMistakeInADataFile)
{
    const script::CheckResult result = Check({
        {"main.luau", "local rules = require(\"./rules.json\")\nprint(rules.anything)\n"},
        {"rules.json", "{\n  \"a\": 1,\n  \"b\": ,\n}"},
    });
    EXPECT(Finds(result, "rules.json", 3, "byte"));
    EXPECT(Counts(result, 1));
}

TEST(Script_Check_KnowsNoMoreThanTheMachine)
{
    for (const char* name : {"os.time()", "io.write()", "getfenv()", "setfenv(1, {})", "newproxy()", "collectgarbage()",
                             "gcinfo()", "loadstring('')", "math.randomseed(1)", "nothing()"})
    {
        const script::CheckResult result = CheckMain(std::format("print({})\n", name));
        EXPECT(!result.Passed());
    }
    EXPECT(Clean(CheckMain("print(math.random(), require, debug.traceback())\n")));
}

TEST(Script_Check_RefusesWritesToGlobals)
{
    const script::CheckResult result = CheckMain("count = 1\nfunction helper() end\nprint(count, helper)\n");
    EXPECT(Finds(result, "main.luau", 1, "declare `count` with local"));
    EXPECT(Finds(result, "main.luau", 2, "declare `helper` with local"));
}

TEST(Script_Check_RunsTheLanguagesLints)
{
    const script::CheckResult result = CheckMain(R"(
local unused = 1
local function f(x: number)
    if x > 0 then
        return 1
    end
    error("no")
    print(x)
end
print(f, string.format("%y", 1))
)");
    EXPECT(Finds(result, "main.luau", 2, "LocalUnused", false));
    EXPECT(Finds(result, "main.luau", 8, "UnreachableCode", false));
    EXPECT(Finds(result, "main.luau", 10, "FormatString", false));
    EXPECT(result.Passed());
}

TEST(Script_Check_WarnsOfStateInAModule)
{
    const script::CheckResult result = CheckMain(R"(
local count, last = 0, nil :: number?
local cache: { [string]: number } = {}
local state = { x = { y = 0 } }
local list: { number } = {}
local function step(key: string)
    count += 1
    last = count
    cache[key] = 1
    state.x.y = 2
    table.insert(list, 1)
    table.clear(list)
    table.remove(list)
    rawset(cache, key, 2)
end
return { step = step, last = last }
)");
    EXPECT(
        Finds(result, "main.luau", 7, "module state: `count` is lost at a hot reload; keep it in world.state", false));
    for (const u32 line : {8u, 9u, 10u, 11u, 12u, 13u, 14u})
    {
        EXPECT(Finds(result, "main.luau", line, "module state", false));
    }
    EXPECT(Counts(result, 8));
    EXPECT(result.Passed());
}

TEST(Script_Check_LeavesModulesTheirConstantsAndTables)
{
    const std::string module = R"(
local World = {}
World.__index = World
local kinds: { string } = {}
for _, kind in { "a", "b" } do
    table.insert(kinds, kind)
end
kinds[3] = "c"
function World.step(entity: { fuel: number }, names: { string })
    local count = 0
    count += 1
    entity.fuel -= count
    table.insert(names, kinds[1])
end
World.frame = function() end
return World
)";
    EXPECT(Clean(CheckMain(module)));
    // A test may count what it likes.
    const std::string test = "local calls = 0\nreturn { one = function() calls += 1 end }\n";
    EXPECT(Clean(Check({{"main.test.luau", test}})));
    EXPECT(!Clean(Check({{"main.luau", test}})));
}

TEST(Script_Check_LetsAFileSayHowStrictItIs)
{
    const std::string wrong = "local n: number = \"x\"\nprint(n)\n";
    EXPECT(!CheckMain(wrong).Passed());
    EXPECT(Clean(CheckMain("--!nocheck\n" + wrong)));
    EXPECT(Clean(CheckMain("--!nonstrict\nlocal function f(x) return x.y end\nprint(f)\n")));
}

TEST(Script_Check_SortsAndPlacesFindings)
{
    const script::CheckResult result = Check({
        {"b.luau", "local n: number = \"x\" print(n)"},
        {"a.luau", "\n  missing()\n  local m: number = \"y\" print(m)"},
        {"c.luau", "local = 1"},
    });
    EXPECT(Counts(result, 4));
    if (result.findings.size() == 4)
    {
        EXPECT(result.findings[0].file == "a.luau" && result.findings[0].line == 2 && result.findings[0].column == 3);
        EXPECT(result.findings[1].file == "a.luau" && result.findings[1].line == 3);
        EXPECT(result.findings[2].file == "b.luau");
        EXPECT(result.findings[3].file == "c.luau" && result.findings[3].line == 1);
    }
}

TEST(Script_Check_NamesTheLineOfADefinitionThatDoesNotLoad)
{
    script::Api api;
    api.Module("game.bad").Raw("f", "(value: NoSuchType) -> ()", "", nullptr);
    const script::CheckResult result = script::CheckScripts(script::MemorySource(), api);
    const std::string text = api.WriteDefinitions();
    const u32 line = 1 + u32(std::count(text.begin(), text.begin() + text.find("NoSuchType"), '\n'));
    EXPECT(Finds(result, "air.d.luau", line, "NoSuchType"));
}

// The language lets both pass: a field no type knows of, and what lies in the tables of an optional map.
TEST(Script_Check_FindsMisspeltFieldsAndNames)
{
    const script::CheckResult result = CheckMain(R"(game.sound.play({ length = 1, tnoe = "low" })
type Tune = { notes: { [string]: Note }?, speed: number? }
local tune: Tune = { sped = 2, notes = { first = { lenght = 3, tone = "lwo" }, last = { length = "long" } } }
local open: { [string]: number } = { anything = 1 }
local function any(_: any) end
any({ anything = 1 })
print(tune, open, { anything = 1 })
)");
    EXPECT(Counts(result, 5));
    EXPECT(Finds(result, "main.luau", 1, "there is no field `tnoe` here: Note has length, tone"));
    EXPECT(Finds(result, "main.luau", 3, "there is no field `sped` here: Tune has notes, speed"));
    EXPECT(Finds(result, "main.luau", 3, "there is no field `lenght` here"));
    EXPECT(Finds(result, "main.luau", 3, "got \"lwo\""));
    EXPECT(Finds(result, "main.luau", 3, "expected number?, got \"long\""));
}

TEST(Script_Check_FindsNothingInTheLibraryAndItsTests)
{
    std::map<std::string, std::string> files;
    const std::filesystem::path folder = std::filesystem::path(AIR_SOURCE_DIR) / "tests/script/library";
    const std::shared_ptr<const script::Source> tests = script::OpenFolder(folder);
    for (const script::SourceFile& file : tests->List())
    {
        files[file.name] = tests->Read(file.name).value_or("");
    }
    EXPECT(files.size() >= 4);
    std::string all;
    for (const script::SourceFile& file : TestApi().GetLibrary().List())
    {
        all += std::format("require(\"{}\")\n", file.name.substr(0, file.name.rfind('.')));
    }
    files["all.luau"] = all;
    const auto start = std::chrono::steady_clock::now();
    const script::CheckResult result = Check(std::move(files));
    std::printf("  the library and its tests: %.0f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    EXPECT(Clean(result));
}
