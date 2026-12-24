--!strict

--[[
The entry of a game made of systems. main.luau returns what `define` makes:

    local Game = require("@air/game")

    return Game.define({
        controls = { move = { left = { "A" }, right = { "D" } }, jump = { keys = { "Space" } } },
        scene = { models = { coin = { shape = "cylinder", color = vector.create(1, 0.7, 0.2), count = 20 } } },
        systems = {
            require("./systems/walker"),
            require("./systems/coins"),
        },
        start = function(world, options)
            world:spawn({ position = vector.zero, walker = true })
        end,
        values = function(world)
            return { time = world.time }
        end,
    })

The engine calls the functions it makes: `start` once, `step` at every fixed step, `frame` at every picture. After a hot
reload the new systems go on with the world as it is.

What bodies touch arrives as events, if one of them asked for it (`touches` in its setup, or a sensor):

    on = {
        touched = function(world, touch: Game.Touch<Thing>) -- and `parted`
            if touch.entity.coin and touch.other then
                world:remove(touch.entity)
            end
        end,
    }
]]

local Components = require("./components")
local World = require("./world")

export type Options = StartOptions

-- As seen from `entity`, whose `body` asked for it; `other` is nil where the other body belongs to no entity. `Thing` is
-- the game's own type of what an entity may have.
export type Touch<Thing = any> = BodyTouch & { entity: Thing, other: Thing? }

export type Definition = {
    -- What the player can do, and what is to be seen: read before the game starts.
    controls: { [string]: Control }?,
    scene: Scene?,
    -- What moves the world on, in this order.
    systems: { World.System },
    -- Besides those of @air/components, or in place of them.
    components: { [string]: World.Component }?,
    -- Fills the new world.
    start: ((world: World.World, options: Options) -> ())?,
    -- What tests, plays and tools see of the game: numbers by name, flags as 0 or 1.
    values: ((world: World.World) -> { [string]: number })?,
}

-- What main.luau returns: the functions the engine calls, and what it reads before.
export type Game = {
    controls: { [string]: Control }?,
    scene: Scene?,
    start: (options: Options) -> World.World,
    step: (world: World.World, dt: number) -> (),
    frame: (world: World.World, dt: number, alpha: number) -> (),
    touches: (world: World.World, touches: { BodyTouch }) -> (),
    reloaded: (world: World.World) -> (),
    values: (world: World.World) -> { [string]: number },
    hash: (world: World.World) -> string,
    stop: (world: World.World) -> (),
}

local Game = {}

function Game.define(definition: Definition): Game
    local components = table.clone(Components)
    for name, component in definition.components or {} do
        components[name] = component
    end
    return {
        controls = definition.controls,
        scene = definition.scene,
        start = function(options: Options): World.World
            local world = World.new({
                systems = definition.systems,
                components = components,
                seed = options.seed,
            })
            if definition.start then
                definition.start(world, options)
                world:settle()
            end
            return world
        end,
        step = function(world: World.World, dt: number)
            world:step(dt)
        end,
        frame = function(world: World.World, dt: number, alpha: number)
            world:frame(dt, alpha)
        end,
        touches = function(world: World.World, touches: { BodyTouch })
            for _, touch in touches :: { any } do
                touch.entity = world:find(touch.owner)
                touch.other = world:find(touch.otherOwner)
                world:emit(if touch.began then "touched" else "parted", touch)
            end
            world:settle()
        end,
        reloaded = function(world: World.World)
            world:use({ systems = definition.systems, components = components })
        end,
        values = function(world: World.World): { [string]: number }
            return if definition.values then definition.values(world) else {}
        end,
        hash = function(world: World.World): string
            return world:hash()
        end,
        stop = function(world: World.World)
            world:clear()
        end,
    }
end

return Game
