--!strict

-- The walker goes where the player sends it, until the course is over.

local Things = require("../things")
local World = require("@air/world")

local system: World.System = {
    name = "walk",
    query = { "walker", "character" },
    step = function(world, _, walkers: { Things.Walker })
        local course: Things.Course = world.state.course
        local move = if course.won or course.lost then 0 else air.input.value("move")
        for _, walker in walkers do
            air.character.steer(walker.character, vector.create(move, 0, 0), "walk")
        end
    end,
}

return system
