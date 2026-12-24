--!strict

-- Somebody who goes where the player sends them, the coins they touch, and the camera behind them.

local Game = require("@air/game")
local World = require("@air/world")

type Walker = World.Entity & { walker: boolean, character: Character }
type Thing = World.Entity & { walker: boolean?, coin: boolean? }
type State = { coins: number, yaw: number, pitch: number }

local system: World.System = {
    name = "walker",
    query = { "walker", "character" },
    start = function(world)
        world.state.walker = { coins = 0, yaw = 0, pitch = 0.25 } :: State
        world:spawn({
            walker = true,
            character = air.character.create({ position = vector.create(0, 0, 6) }),
            visual = air.scene.show("walker", vector.create(0, 0, 6)),
        })
        local upright = vector.create(math.pi / 2, 0, 0)
        for i = 1, 12 do
            local place = vector.create(-6 + i, 0.7, 4 - i % 3)
            world:spawn({
                coin = true,
                body = air.physics.createSphere(0.3, { position = place, rotation = upright, sensor = true }),
                visual = air.scene.show("coin", place, upright),
            })
        end
    end,
    step = function(world, _, walkers: { Walker })
        local state: State = world.state.walker
        local look = air.input.vector("look")
        state.yaw -= look.x
        state.pitch = math.clamp(state.pitch - look.y, -0.2, 1.2)
        local move = air.input.vector("move")
        local forward = vector.create(-math.sin(state.yaw), 0, -math.cos(state.yaw))
        local right = vector.create(-forward.z, 0, forward.x)
        for _, walker in walkers do
            local way = forward * move.y + right * move.x
            air.character.steer(walker.character, way, "jog", air.input.wasPressed("jump"))
            local head = air.character.position(walker.character) + vector.create(0, 1.6, 0)
            local back = vector.create(0, math.sin(state.pitch), 0) - forward * math.cos(state.pitch)
            air.scene.setCamera(head + back * 7, head)
        end
    end,
    frame = function(world)
        air.scene.write("coins", `{world.state.walker.coins} coins`, 0.03, 0.04, 0.05)
    end,
    on = {
        touched = function(world, touch: Game.Touch<Thing>)
            if touch.entity.coin and touch.other and touch.other.walker then
                world:remove(touch.entity)
                world.state.walker.coins += 1
            end
        end,
    },
}

return system
