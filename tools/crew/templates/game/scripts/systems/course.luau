--!strict

-- The course: won where it ends, lost when the time runs out.

local Things = require("../things")
local World = require("@air/world")
local rules = require("@design/rules.json")

local system: World.System = {
    name = "course",
    query = { "walker", "character" },
    start = function(world)
        world.state.course = { coins = 0, won = false, lost = false } :: Things.Course
    end,
    step = function(world, _, walkers: { Things.Walker })
        local course: Things.Course = world.state.course
        if course.won or course.lost then
            return
        end
        for _, walker in walkers do
            course.won = course.won or air.character.position(walker.character).x >= rules.course.length
        end
        course.lost = not course.won and world.time >= rules.course.timeLimit
    end,
    on = {
        collected = function(world)
            local course: Things.Course = world.state.course
            course.coins += 1
        end,
    },
}

return system
