--!strict

-- A coin is a sensor: whoever walks into it has it.

local Game = require("@air/game")
local Things = require("../things")
local World = require("@air/world")

local system: World.System = {
    name = "coins",
    on = {
        touched = function(world, touch: Game.Touch<Things.Thing>)
            local coin, other = touch.entity, touch.other
            if coin.coin and other and other.walker then
                world:remove(coin)
                world:emit("collected", coin)
            end
        end,
    },
}

return system
