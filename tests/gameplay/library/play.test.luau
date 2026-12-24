--!strict

local Game = require("@air/game")
local Play = require("@air/play")
local Test = require("@air/test")
local World = require("@air/world")

type Thing = World.Entity & { coin: number?, person: boolean?, purse: number? }

-- A person who walks into a sensor with a coin in it.
local coins: World.System = {
    name = "coins",
    query = { "person" },
    step = function(_, _, people)
        for _, person in people do
            local move = air.input.vector("move")
            air.character.steer(person.character, vector.create(move.x, 0, move.y), "jog", air.input.wasPressed("jump"))
        end
    end,
    on = {
        touched = function(world, touch: Game.Touch<Thing>)
            local coin, person = touch.entity, touch.other
            if coin.coin and person and person.purse then
                person.purse += coin.coin
                world:remove(coin)
            end
        end,
    },
}

local game = Game.define({
    controls = { move = { left = { "A" }, right = { "D" } }, jump = { keys = { "Space" } } },
    scene = { models = { coin = { shape = "cylinder", count = 3 } } },
    systems = { coins },
    start = function(world, options)
        world:spawn({
            body = air.physics.createBox(
                vector.create(50, 1, 50),
                { position = vector.create(0, -0.5, 0), motion = "static" }
            ),
        })
        world:spawn({ person = true, purse = 0, character = air.character.create({}) })
        for i = 1, options.seed do
            local at = vector.create(i * 3, 1, 0)
            world:spawn({
                coin = 5,
                body = air.physics.createSphere(0.5, { position = at, motion = "static", sensor = true }),
                visual = air.scene.show("coin", at),
            })
        end
    end,
    values = function(world)
        return { purse = world:query("person")[1].purse, coins = #world:query("coin") }
    end,
})

return {
    ["a game is played through its input alone"] = function()
        local play = Play.new(game, { seed = 3 })
        Test.equal(play:values(), { purse = 0, coins = 3 })
        play:run(1, { move = 1 })
        Test.equal(play:values(), { purse = 5, coins = 2 })
        Test.equal(play.steps, 60)
        play:run(1)
        Test.equal(play:values(), { purse = 5, coins = 2 })
        local all = play:await(function()
            return play:values().coins == 0
        end, 5, { move = vector.create(1, 0), jump = true })
        Test.equal({ all, play:values().purse }, { true, 15 })
        Test.equal(
            play:await(function()
                return false
            end, 0.1),
            false
        )
    end,

    ["two games in one test do not meet"] = function()
        local first = Play.new(game, { seed = 1 })
        first:run(1, { move = 1 })
        local second = Play.new(game, { seed = 1 })
        Test.equal(second:values(), { purse = 0, coins = 1 })
        second:run(1, { move = 1 })
        Test.equal(second:values(), { purse = 5, coins = 0 })
    end,
}
