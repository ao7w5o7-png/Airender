--!strict

-- A yard: what the tests of src/stage run and pictures are taken of. Things fall, come, go and jump, and somebody walks
-- among them for coins.

local Game = require("@air/game")

return Game.define({
    controls = {
        move = { left = { "A" }, right = { "D" }, down = { "S" }, up = { "W" }, stick = "left" },
        look = { mouse = 0.003 },
        jump = { keys = { "Space", "PadA" } },
    },
    scene = {
        sky = { sunElevation = 38, sunAzimuth = 40, clouds = 0.25 },
        models = {
            floor = { shape = "box", size = vector.create(40, 1, 40), color = vector.create(0.42, 0.4, 0.36) },
            crate = { shape = "box", size = vector.one * 0.8, color = vector.create(0.55, 0.36, 0.2), count = 8 },
            ball = { shape = "sphere", size = vector.one * 0.7, color = vector.create(0.7, 0.12, 0.1), count = 8 },
            pill = { shape = "capsule", size = vector.create(0.5, 1.2, 0.5), roughness = 0.25, count = 8 },
            drum = {
                shape = "cylinder",
                size = vector.create(0.6, 0.9, 0.6),
                color = vector.create(0.6, 0.65, 0.7),
                roughness = 0.3,
                metallic = 1,
                count = 8,
            },
            coin = {
                shape = "cylinder",
                size = vector.create(0.6, 0.08, 0.6),
                color = vector.create(1, 0.72, 0.25),
                roughness = 0.2,
                metallic = 1,
                count = 12,
            },
            walker = {
                shape = "capsule",
                size = vector.create(0.6, 1.8, 0.6),
                offset = vector.create(0, 0.9, 0),
                color = vector.create(0.12, 0.25, 0.6),
            },
            lamp = { shape = "sphere", size = vector.one * 0.8, color = vector.create(0.9, 0.75, 0.1) },
            sign = { shape = "box", size = vector.create(0.2, 2, 1.2), color = vector.create(0.1, 0.5, 0.2) },
        },
    },
    systems = {
        require("./systems/yard"),
        require("./systems/walker"),
    },
    start = function()
        local place = vector.create(0, -0.5, 0)
        air.physics.createBox(vector.create(40, 1, 40), { position = place, motion = "static" })
        air.scene.show("floor", place)
    end,
    values = function(world)
        local walker = world:query("walker", "character")[1]
        return {
            time = world.time,
            coins = world.state.walker.coins,
            falling = #world:query("goes", "body"),
            x = air.character.position(walker.character).x,
            z = air.character.position(walker.character).z,
        }
    end,
})
