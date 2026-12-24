--!strict

-- The rules as a programmer holds them: `python tools/project.py test`. What a play can say belongs into tests/plays.

local Play = require("@air/play")
local Test = require("@air/test")
local main = require("./main")
local rules = require("@design/rules.json")

return {
    ["a coin is collected by walking into it"] = function()
        local play = Play.new(main)
        local before = #play.world:query("coin")
        Test.equal(before, rules.course.coins)
        assert(play:await(function()
            return play:values().coins > 0
        end, rules.course.timeLimit, { move = 1 }))
        Test.equal(#play.world:query("coin"), before - play:values().coins)
    end,
    ["nobody walks once the course is over"] = function()
        local play = Play.new(main)
        play:run(rules.course.timeLimit + 0.1)
        Test.equal(play:values().lost, 1)
        play:run(1, { move = 1 })
        Test.near(play:values().position, 0, 0.01)
    end,
    ["the same seed gives the same course"] = function()
        local function run(seed: number): string
            local play = Play.new(main, { seed = seed })
            play:run(5, { move = 1 })
            return play.world:hash()
        end
        Test.equal(run(3), run(3))
        assert(run(3) ~= run(4))
    end,
}
