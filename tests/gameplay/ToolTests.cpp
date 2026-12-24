// The command line around scripts: what its exit codes say, and that a pack plays as its folder does.

#include "TestFolder.h"
#include "TestFramework.h"
#include "air/core/Json.h"
#include "air/gameplay/Tool.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

using namespace air;

namespace
{

// A small game in a folder.
struct Game : TestFolder
{
    Game() : TestFolder("script_tool")
    {
        Write("scripts/main.luau", R"(--!strict
local Game = require("@air/game")
local World = require("@air/world")
local rules = require("@design/rules.json")
type Walker = World.Entity & { walked: number }
local walk: World.System = {
    name = "walk",
    query = { "walked" },
    step = function(_, dt: number, walkers: { Walker })
        for _, walker in walkers do
            walker.walked += rules.speed * dt
        end
    end,
}
return Game.define({
    systems = { walk },
    start = function(world)
        world:spawn({ walked = 0 })
    end,
    values = function(world)
        return { walked = world:query("walked")[1].walked }
    end,
}))");
        Write("scripts/walk.test.luau", R"(--!strict
local Play = require("@air/play")
local Test = require("@air/test")
local main = require("./main")
return {
    ["it walks"] = function()
        local play = Play.new(main)
        play:run(1)
        Test.near(play:values().walked, 2)
    end,
})");
        Write("scripts/.luaurc", R"({ "aliases": { "design": "../design" } })");
        Write("design/rules.json", R"({ "speed": 2 })");
        Write("fast/rules.json", R"({ "speed": 3 })");
        Write("plays/walk.json",
              R"({ "seconds": 1, "expect": [ { "at": 1, "value": "walked", "min": 1.99, "max": 2.01 } ] })");
    }
};

int Run(const std::vector<std::string>& args, const gameplay::LevelLoaderMaker& levels = {})
{
    return gameplay::RunTool(std::vector<std::string_view>(args.begin(), args.end()), gameplay::GetApi(), levels);
}

} // namespace

TEST(Gameplay_Tool_ChecksTestsAndPlaysAFolder)
{
    const Game folder;
    const std::string scripts = folder.At("scripts");
    EXPECT(Run({"check", scripts, "--json", folder.At("check.json")}) == 0);
    EXPECT(std::filesystem::is_regular_file(folder.path / "check.json"));
    EXPECT(Run({"test", scripts}) == 0);
    EXPECT(Run({"test", scripts, "it runs"}) == 1); // no such test: nothing was tested
    EXPECT(Run({"play", scripts, folder.At("plays"), "--report", folder.At("report.json")}) == 0);
    EXPECT(std::filesystem::is_regular_file(folder.path / "report.json"));
    // The same rules with other numbers.
    EXPECT(Run({"play", scripts, folder.At("plays"), "--alias", "design=" + folder.At("fast")}) == 1);
    EXPECT(Run({"play", scripts, folder.At("plays/missing.json")}) == 1);
    EXPECT(Run({"bench", scripts, "--seconds", "0.1", "--report", folder.At("bench.json")}) == 0);
    {
        // The step of the library, which calls everything else, has all of the scripts' time with its calls.
        std::ifstream file(folder.path / "bench.json");
        const std::string text(std::istreambuf_iterator<char>(file), {});
        const std::optional<json::Value> report = json::Parse(text);
        const json::Value* functions = report ? report->Find("functions") : nullptr;
        EXPECT(functions && !functions->AsArray().empty());
        double shares = 0.0;
        bool steps = false;
        for (const json::Value& function : functions->AsArray())
        {
            shares += function.Find("share")->AsNumber();
            steps |= function.Find("module")->AsString() == "@air/game.luau" &&
                     function.Find("name")->AsString() == "step" && function.Find("line")->AsNumber() > 0.0 &&
                     std::abs(function.Find("shareWithCalls")->AsNumber() - 1.0) < 1e-6;
            EXPECT(function.Find("shareWithCalls")->AsNumber() >= function.Find("share")->AsNumber());
        }
        EXPECT(steps && std::abs(shares - 1.0) < 1e-6);
    }
    EXPECT(Run({"types", "--out", folder.At("types")}) == 0);
    EXPECT(std::filesystem::is_regular_file(folder.path / "types/air.d.luau"));
    EXPECT(std::filesystem::is_regular_file(folder.path / "types/air/world.luau"));

    EXPECT(Run({"pack", scripts, "--out", folder.At("game.pack")}) == 0);
    const auto pack = script::OpenPack(folder.path / "game.pack");
    EXPECT(pack != nullptr);
    gameplay::Session session({.scripts = pack});
    EXPECT(session.Start());
    session.Advance(0.05, {});
    EXPECT(session.GetValues()["walked"] > 0.09);

    folder.Write("scripts/main.luau", "--!strict\nlocal text: string = 1\nreturn { text = text }\n");
    EXPECT(Run({"check", scripts}) == 1);
    EXPECT(Run({"pack", scripts, "--out", folder.At("broken.pack")}) == 1);
    EXPECT(!std::filesystem::exists(folder.path / "broken.pack"));
}

// Who calls the tool knows how a level becomes bodies: plays, tests and measurements stand on it.
TEST(Gameplay_Tool_PutsTheLevelUnderAGame)
{
    const TestFolder folder("script_tool_level");
    folder.Write("scripts/main.luau", R"(--!strict
local Game = require("@air/game")
return Game.define({
    scene = { level = "yard" },
    systems = {},
    start = function(world)
        world:spawn({ ball = air.physics.createSphere(0.25, { position = vector.create(0, 1, 0) }) })
    end,
    values = function(world)
        return { y = air.physics.position(world:query("ball")[1].ball).y }
    end,
}))");
    folder.Write("scripts/rest.test.luau", R"(--!strict
local Play = require("@air/play")
local Test = require("@air/test")
local main = require("./main")
return {
    ["the ball rests on the level"] = function()
        local play = Play.new(main)
        play:run(2)
        Test.near(play:values().y, 0.25, 0.01)
    end,
})");
    folder.Write("plays/rest.json",
                 R"({ "seconds": 2, "expect": [ { "at": 2, "value": "y", "min": 0.24, "max": 0.26 } ] })");
    folder.Write("plays/rest_again.json",
                 R"({ "seconds": 2, "expect": [ { "always": true, "value": "y", "min": 0.24 } ] })");
    std::string fault;
    // A level is read once, before the plays that run side by side.
    std::atomic<u32> calls{0};
    std::atomic<bool> read{false}, tooEarly{false};
    const auto levels = [&](const std::filesystem::path& assets)
    {
        return [&, assets](const gameplay::StageSetup& scene, physics::World& world)
        {
            if (calls.fetch_add(1) == 0)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                read = true;
            }
            tooEarly = tooEarly || !read;
            world.CreateBody({.shape = physics::MakeBox({5.0f, 0.5f, 5.0f}),
                              .pose = {{0.0f, -0.5f, 0.0f}, {}},
                              .motion = physics::Motion::Static,
                              .layer = physics::Layer::Static});
            return scene.level == "yard" && assets == "content" ? fault : "another level";
        };
    };
    const std::string scripts = folder.At("scripts");
    EXPECT(Run({"play", scripts, folder.At("plays"), "--assets", "content"}, levels) == 0);
    EXPECT(calls == 3 && !tooEarly);
    EXPECT(Run({"test", scripts, "--assets", "content"}, levels) == 0 && calls == 5);
    EXPECT(Run({"bench", scripts, "--assets", "content", "--seconds", "0.05"}, levels) == 0);
    // Without it all fall. One that cannot be read ends the run.
    EXPECT(Run({"play", scripts, folder.At("plays")}) == 1 && Run({"test", scripts}) == 1);
    fault = "yard.glb: cannot be read";
    EXPECT(Run({"play", scripts, folder.At("plays"), "--assets", "content"}, levels) == 1);
    EXPECT(Run({"test", scripts, "--assets", "content"}, levels) == 1);
    gameplay::Session session(
        {.scripts = script::OpenFolder(scripts), .assets = "content", .level = levels("content")});
    EXPECT(!session.Start() && !session.IsRunning());
    fault.clear();
    EXPECT(session.Start() && session.GetServices().GetWorld().BodyCount() == 2);
    // The world goes with what is in it, and the next start makes another one.
    session.Unload();
    EXPECT(!session.IsRunning() && !session.GetServices().HasWorld());
    session.Advance(0.1, {});
    EXPECT(session.GetHash() == "none" && session.Start() && session.GetServices().GetWorld().BodyCount() == 2);
}

// The game that a new repository starts with must run on the engine as it is now.
TEST(Gameplay_Tool_RunsTheGameTemplate)
{
    const std::string game = std::string(AIR_SOURCE_DIR) + "/tools/crew/templates/game";
    const std::string scripts = game + "/scripts";
    const std::string design = "design=" + game + "/design";
    EXPECT(Run({"check", scripts, "--alias", design}) == 0);
    EXPECT(Run({"test", scripts, "--alias", design}) == 0);
    EXPECT(Run({"play", scripts, game + "/tests/plays", "--alias", design}) == 0);
}

TEST(Gameplay_Tool_RefusesWhatItDoesNotKnow)
{
    EXPECT(Run({}) == 2);
    EXPECT(Run({"dance"}) == 2);
    EXPECT(Run({"check"}) == 2);
    EXPECT(Run({"types"}) == 2);
    EXPECT(Run({"check", "scripts", "--report", "file"}) == 2);
    EXPECT(Run({"play", "no such folder", "plays"}) == 2);
}
