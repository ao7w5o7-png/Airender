--!strict

-- What the player sees of it: the camera beside the walker, and the words on the screen.

local Things = require("../things")
local World = require("@air/world")
local rules = require("@design/rules.json")

local system: World.System = {
    name = "view",
    query = { "walker", "character" },
    step = function(_, _, walkers: { Things.Walker })
        for _, walker in walkers do
            local place = air.character.position(walker.character)
            air.scene.setCamera(place + vector.create(0, 2.5, 9), place + vector.create(1.5, 1, 0))
        end
    end,
    frame = function(world)
        local course: Things.Course = world.state.course
        local left = math.max(0, rules.course.timeLimit - world.time)
        local text = if course.won then "The goal!" elseif course.lost then "Too late." else `{math.ceil(left)} s`
        air.scene.write("time", text, 0.04, 0.05, 0.05)
        air.scene.write("coins", `{course.coins} of {rules.course.coins} coins`, 0.04, 0.12, 0.035)
    end,
}

return system
