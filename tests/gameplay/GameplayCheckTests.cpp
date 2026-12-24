// The engine's functions as the static checker knows them: the gameplay library, its tests, and a game an author wrote.

#include "TestFramework.h"
#include "air/gameplay/Session.h"
#include "air/script/Check.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

using namespace air;

namespace
{

script::CheckResult Check(std::map<std::string, std::string> files)
{
    return script::CheckScripts(script::MemorySource(std::move(files)), gameplay::GetApi());
}

void Print(const script::CheckResult& result)
{
    for (const script::Finding& finding : result.findings)
    {
        std::printf("  %s:%u:%u: %s\n", finding.file.c_str(), finding.line, finding.column, finding.message.c_str());
    }
}

bool Clean(const script::CheckResult& result)
{
    Print(result);
    return result.findings.empty();
}

// An error on this line of this file that holds this text.
bool Finds(const script::CheckResult& result, std::string_view file, u32 line, std::string_view part)
{
    const bool found = std::any_of(result.findings.begin(), result.findings.end(),
                                   [&](const script::Finding& finding)
                                   {
                                       return finding.error && finding.file == file && finding.line == line &&
                                              finding.message.find(part) != std::string::npos;
                                   });
    if (!found)
    {
        Print(result);
    }
    return found;
}

} // namespace

TEST(Gameplay_Check_FindsNothingInTheLibraryAndItsTests)
{
    std::map<std::string, std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(AIR_SOURCE_DIR "/tests/gameplay/library"))
    {
        std::ifstream in(entry.path(), std::ios::binary);
        files[entry.path().filename().generic_string()] = std::string(std::istreambuf_iterator<char>(in), {});
    }
    EXPECT(files.size() >= 9);
    for (const script::SourceFile& file : gameplay::GetApi().GetLibrary().List())
    {
        files["all.luau"] += std::format("require(\"{}\")\n", file.name.substr(0, file.name.rfind('.')));
    }
    EXPECT(Clean(Check(std::move(files))));
}

// What an author writes to be strictly typed, without a cast.
TEST(Gameplay_Check_TypesAGameWithoutCasts)
{
    const std::map<std::string, std::string> files = {
        {"types.luau", R"(
local World = require("@air/world")

export type Ship = World.Entity & { fuel: number, burning: boolean?, position: vector }

return {}
)"},
        {"systems/fuel.luau", R"(
local World = require("@air/world")
local types = require("../types")
type Ship = types.Ship

local system: World.System = {
    name = "fuel",
    query = { "fuel", "burning" },
    step = function(world, dt, ships: { Ship })
        for _, ship in ships do
            ship.fuel -= dt
            if ship.fuel <= 0 then
                world:set(ship, "burning", nil)
                world:emit("emptied", ship)
            end
        end
    end,
    on = {
        refuelled = function(world, ship: Ship)
            ship.fuel = 100
            world:set(ship, "burning", true)
        end,
    },
}
return system
)"},
        {"main.luau", R"(
local Game = require("@air/game")
local types = require("./types")
type Ship = types.Ship

return Game.define({
    systems = { require("./systems/fuel") },
    start = function(world, options)
        local ship = world:spawn({ fuel = options.seed, burning = true, position = vector.zero })
        ship.fuel += 1
        ship.position += vector.one
        print(ship.id)
        world:emit("refuelled", ship)
        local found: Ship? = world:find(ship.id)
        if found then
            world:remove(found)
        end
    end,
    values = function(world)
        local ships: { Ship } = world:query("fuel")
        local fuel = 0
        for _, ship in ships do
            fuel += ship.fuel
        end
        return { fuel = fuel, count = world:count(), time = world.time }
    end,
})
)"},
    };
    EXPECT(Clean(Check(files)));
    // And the types hold: a misspelt field of an entity is found.
    std::map<std::string, std::string> wrong = files;
    std::string& fuel = wrong["systems/fuel.luau"];
    fuel.replace(fuel.find("ship.fuel -= dt"), 9, "ship.feul");
    EXPECT(Finds(Check(wrong), "systems/fuel.luau", 11, "feul"));
    // So do the engine's records: what a game says of its controls and models is checked before it runs.
    wrong = files;
    std::string& main = wrong["main.luau"];
    main.replace(
        main.find("    systems = {"), 0,
        "    controls = { jump = { keys = { \"Spcae\" } } },\n    scene = { models = { a = { shpae = \"box\" } } },\n");
    const script::CheckResult result = Check(wrong);
    EXPECT(Finds(result, "main.luau", 7, "got \"Spcae\""));
    EXPECT(Finds(result, "main.luau", 8, "there is no field `shpae` here: Model has color, count"));
}
