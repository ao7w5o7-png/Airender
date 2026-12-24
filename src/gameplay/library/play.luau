--!strict

--[[
Plays a game in a test, with the engine's physics, stage and input around it and nobody at the keyboard:

    local Play = require("@air/play")

    return {
        ["walking over a coin collects it"] = function()
            local play = Play.new(require("../main"), { seed = 3 })
            play:run(2, { move = 1 })
            Test.equal(play:values().coins, 1)
        end,
    }

An action is a number (left to right), a vector (x to the right, y up) or true for a button that is held.
]]

local Game = require("./game")
local World = require("./world")

export type Actions = { [string]: number | vector | boolean }

local kStep = 1 / 60 -- s

local Play = {}
Play.__index = Play

export type Play = typeof(setmetatable({} :: {
    game: Game.Game,
    world: World.World,
    steps: number,
}, Play))

local function read(actions: Actions?): { [string]: vector }
    local values = {}
    for name, value in actions or {} do
        values[name] = if type(value) == "vector"
            then value
            elseif type(value) == "number" then vector.create(value, 0, 0)
            else vector.create(if value then 1 else 0, 0, 0)
    end
    return values
end

function Play.new(game: Game.Game, options: Game.Options?): Play
    air.testing.reset(game.scene, game.controls)
    return setmetatable({ game = game, world = game.start(options or { seed = 1 }), steps = 0 }, Play)
end

-- One step, 1/60 s, as the engine makes it.
function Play.step(self: Play, actions: Actions?)
    air.testing.begin(read(actions))
    self.game.step(self.world, kStep)
    local touches = air.testing.finish()
    if #touches > 0 then
        self.game.touches(self.world, touches)
    end
    self.steps += 1
end

-- So many seconds in which the player does this.
function Play.run(self: Play, seconds: number, actions: Actions?)
    for _ = 1, math.round(seconds / kStep) do
        self:step(actions)
    end
end

-- Goes on until `done` returns true, `seconds` at most. Whether it did.
function Play.await(self: Play, done: () -> boolean, seconds: number, actions: Actions?): boolean
    for _ = 1, math.round(seconds / kStep) do
        if done() then
            return true
        end
        self:step(actions)
    end
    return done()
end

function Play.values(self: Play): { [string]: number }
    return self.game.values(self.world)
end

return Play
