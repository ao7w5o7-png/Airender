// Plays: what holds passes, what does not is told, and what nobody could mean is refused.

#include "TestFramework.h"
#include "air/gameplay/Play.h"

#include <cstdio>
#include <string>

using namespace air;

namespace
{

// A walker on a line; `fail` breaks a rule of the scripts.
constexpr const char* kGame = R"(
local Game = require("@air/game")
return Game.define({
    controls = { move = { left = { "A" }, right = { "D" }, up = { "W" } }, jump = { keys = { "Space" } },
        fail = { keys = { "X" } } },
    systems = { {
        name = "walker",
        query = { "walker" },
        step = function(_, dt, walkers)
            local move = air.input.vector("move")
            for _, walker in walkers do
                walker.x += move.x * dt
                walker.y += move.y * dt
                walker.jumps += if air.input.wasPressed("jump") then 1 else 0
                if air.input.isHeld("fail") then
                    error("a broken rule")
                end
            end
        end,
    } },
    start = function(world, options)
        world:spawn({ walker = true, x = 0, y = 0, jumps = 0, seed = options.seed })
    end,
    values = function(world)
        local walker = world:query("walker")[1]
        return { x = walker.x, y = walker.y, jumps = walker.jumps, seed = walker.seed }
    end,
})
)";

json::Value Run(const std::string& play, const std::string& game = kGame)
{
    std::string problem;
    const std::optional<json::Value> data = json::Parse(play, &problem);
    EXPECT(data.has_value());
    const auto scripts =
        std::make_shared<script::MemorySource>(std::map<std::string, std::string>{{"main.luau", game}});
    return gameplay::RunPlay(data.value_or(json::Value()), {.scripts = scripts});
}

bool Fails(const std::string& play, std::string_view failure)
{
    const json::Value report = Run(play);
    const json::Value::Array& failures = report.Find("failures")->AsArray();
    for (const json::Value& line : failures)
    {
        if (line.AsString().find(failure) != std::string::npos)
        {
            return !report.Find("ok")->AsBool();
        }
        std::printf("  %s\n", line.AsString().c_str());
    }
    return false;
}

} // namespace

TEST(Gameplay_Play_HoldsAGameToItsExpectations)
{
    const json::Value report = Run(R"({
        "about": "A walk with two jumps.", "seed": 7, "seconds": 3.5,
        "input": [ { "from": 0, "to": 3, "move": 1 }, { "from": 1, "to": 2, "move": [0, 1], "jump": true },
                   { "from": 2.5, "to": 2.501, "jump": true } ],
        "expect": [ { "at": 1, "value": "x", "min": 0.99, "max": 1.01 }, { "by": 3.5, "value": "x", "min": 1.99 },
                    { "at": 3.5, "value": "y", "min": 0.99, "max": 1.01 }, { "at": 3.5, "value": "jumps", "min": 2, "max": 2 },
                    { "always": true, "value": "seed", "min": 7, "max": 7 } ] })");
    EXPECT(report.Find("ok")->AsBool());
    for (const json::Value& failure : report.Find("failures")->AsArray())
    {
        std::printf("  %s\n", failure.AsString().c_str());
    }
    EXPECT(report.Find("timeline")->AsArray().size() == 3);
    EXPECT(report.Find("final")->Find("jumps")->AsNumber() == 2.0);
    EXPECT(report.Find("hash")->AsString().size() == 33);
}

TEST(Gameplay_Play_HashesAGameThatWaits)
{
    // An entity that keeps its task, to stop it when it goes: the task holds a thread and a function.
    const json::Value report = Run(R"({ "seconds": 1, "expect": [{ "at": 1, "value": "n", "min": 1, "max": 1 }] })",
                                   R"(
        local Game = require("@air/game")
        return Game.define({
            systems = {},
            start = function(world)
                local door = world:spawn({ door = true, open = false })
                world:set(door, "closing", world.tasks:start(function(task)
                    task:waitUntil(function() return door.open end)
                end))
            end,
            values = function(world) return { n = world.tasks:count() } end,
        })
    )");
    EXPECT(report.Find("ok")->AsBool());
    EXPECT(report.Find("hash")->AsString().size() == 33);
}

TEST(Gameplay_Play_TellsWhatDoesNotHold)
{
    const auto play = [](const std::string& input, const std::string& expect)
    { return "{\"seconds\": 2, \"input\": [" + input + "], \"expect\": [" + expect + "]}"; };
    const std::string walk = R"({ "from": 0, "to": 2, "move": 1 })";
    EXPECT(Fails(play(walk, R"({ "at": 1, "value": "x", "max": 0.5 })"), "x <= 0.5 at 1 s: it was 1 at 1 s"));
    EXPECT(Fails(play(walk, R"({ "by": 1, "value": "x", "min": 1.5 })"), "x >= 1.5 by 1 s: it was 1 at 1 s"));
    EXPECT(Fails(play(walk, R"({ "always": true, "value": "x", "max": 0.5 })"), "x <= 0.5 always: it was 0.5167"));
    EXPECT(Fails(play(walk, R"({ "at": 1, "value": "speed", "max": 1 })"), "the game has no value \"speed\""));
    EXPECT(Fails(play(R"({ "from": 1, "to": 2, "fail": true })", R"({ "at": 1, "value": "x", "max": 1 })"),
                 "a broken rule"));
}

TEST(Gameplay_Play_RefusesWhatTestsNothing)
{
    EXPECT(Fails(R"({ "seconds": 1, "expect": [] })", "\"expect\" is empty"));
    EXPECT(Fails(R"({ "seconds": 0, "expect": [{ "at": 0, "value": "x", "min": 0 }] })", "\"seconds\" lies between"));
    EXPECT(Fails(R"({ "seconds": 1, "expects": [] })", "play: unknown key \"expects\""));
    EXPECT(
        Fails(R"({ "seconds": 1, "expect": [{ "value": "x", "min": 0 }] })", "one of \"at\", \"by\" and \"always\""));
    EXPECT(Fails(R"({ "seconds": 1, "expect": [{ "at": 1, "value": "x" }] })", "has neither \"min\" nor \"max\""));
    EXPECT(Fails(R"({ "seconds": 1, "expect": [{ "at": 2, "value": "x", "min": 0 }] })", "the play ends before that"));
    EXPECT(Fails(R"({ "seconds": 1, "input": [{ "from": 0, "to": 1, "mvoe": 1 }],
                      "expect": [{ "at": 1, "value": "x", "min": 0 }] })",
                 "input: no action is called \"mvoe\""));
    EXPECT(Fails(R"({ "seconds": 1, "input": [{ "from": 1, "move": 1 }],
                      "expect": [{ "at": 1, "value": "x", "min": 0 }] })",
                 "an entry lasts `from` one time `to` a later one"));
}
