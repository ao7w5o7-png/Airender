--!strict

local Game = require("@air/game")
local Test = require("@air/test")

return {
    ["a game starts, steps, answers and stops"] = function()
        local ended = 0
        local game = Game.define({
            systems = {
                {
                    name = "clock",
                    query = { "ticks" },
                    step = function(_, _, clocks)
                        for _, clock in clocks do
                            clock.ticks += 1
                        end
                    end,
                    on = {
                        reset = function(world)
                            for _, clock in world:query("ticks") do
                                clock.ticks = 0
                            end
                        end,
                    },
                },
            },
            components = {
                ticks = {
                    removed = function()
                        ended += 1
                    end,
                },
            },
            start = function(world, options)
                world:spawn({ ticks = options.seed })
            end,
            values = function(world)
                return { ticks = world:query("ticks")[1].ticks, time = world.time }
            end,
        })
        local world = game.start({ seed = 5 })
        game.step(world, 0.25)
        game.step(world, 0.25)
        Test.equal(game.values(world), { ticks = 7, time = 0.5 })
        world:emit("reset", nil)
        game.step(world, 0.25)
        Test.equal(game.values(world).ticks, 1)
        game.reloaded(world)
        game.step(world, 0.25)
        Test.equal(game.values(world).ticks, 2)
        game.stop(world)
        Test.equal(ended, 1)
    end,
}
