--!strict

-- What happens without anybody: things that fall and go after a while, a lamp that is there every other half second and
-- a sign that is now here, now there.

local World = require("@air/world")

type Faller = World.Entity & { goes: number } -- s of the world's time
type State = { dropped: number, lamp: Visual?, sign: Visual }

local kModels = { "crate", "ball", "pill", "drum" }

local function drop(world: World.World, state: State)
    local random = world.random
    local place = vector.create(random:number(-6, 6), random:number(5, 8), random:number(-7, 1))
    local rotation = vector.create(random:number(-2, 2), 0, random:number(-2, 2))
    local setup: BodySetup = { position = place, rotation = rotation }
    state.dropped += 1
    local model = kModels[state.dropped % #kModels + 1]
    local body = if model == "crate"
        then air.physics.createBox(vector.one * 0.8, setup)
        elseif model == "ball" then air.physics.createSphere(0.35, setup)
        elseif model == "pill" then air.physics.createCapsule(1.2, 0.25, setup)
        else air.physics.createCylinder(0.9, 0.3, setup)
    world:spawn({ goes = world.time + 4, body = body, visual = air.scene.show(model, place, rotation) })
end

local system: World.System = {
    name = "yard",
    query = { "goes" },
    start = function(world)
        world.state.yard = { dropped = 0, lamp = nil, sign = air.scene.show("sign", vector.create(-4, 1, 3)) } :: State
    end,
    step = function(world, _, fallers: { Faller })
        local state: State = world.state.yard
        for _, faller in fallers do
            if world.time >= faller.goes then
                world:remove(faller)
            end
        end
        if world.steps % 10 == 0 then
            drop(world, state)
        end
        if world.steps % 30 == 0 then
            if state.lamp then
                air.scene.hide(state.lamp)
                state.lamp = nil
            else
                state.lamp = air.scene.show("lamp", vector.create(4, 1.5, 3))
            end
        end
        if world.steps % 45 == 0 then
            local side = if world.steps % 90 == 0 then -4 else -7
            air.scene.place(state.sign, vector.create(side, 1, 3), nil, true)
        end
    end,
}

return system
