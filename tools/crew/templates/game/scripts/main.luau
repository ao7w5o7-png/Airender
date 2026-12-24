--!strict

-- {{title}}. A placeholder: a walker collects coins on the way to a goal, before the time runs out. Replace its rules
-- and keep the shape. Numbers of the rules live in design/rules.json.

local Game = require("@air/game")
local Things = require("./things")
local rules = require("@design/rules.json")

local length = rules.course.length

return Game.define({
    controls = {
        move = { left = { "A", "Left" }, right = { "D", "Right" }, stick = "left" },
    },
    scene = {
        sky = { sunElevation = 32, sunAzimuth = 60, clouds = 0.3 },
        models = {
            ground = { shape = "box", size = vector.create(length + 20, 1, 6), color = vector.create(0.35, 0.42, 0.3) },
            walker = {
                shape = "capsule",
                size = vector.create(0.6, 1.8, 0.6),
                offset = vector.create(0, 0.9, 0), -- it stands on its feet
                color = vector.create(0.2, 0.35, 0.7),
            },
            coin = {
                shape = "cylinder",
                size = vector.create(0.5, 0.06, 0.5),
                color = vector.create(1, 0.72, 0.25),
                roughness = 0.25,
                metallic = 1,
                count = rules.course.coins,
            },
            goal = { shape = "box", size = vector.create(0.2, 3, 3), color = vector.create(0.7, 0.2, 0.15) },
        },
    },
    systems = {
        require("./systems/course"),
        require("./systems/walk"),
        require("./systems/coins"),
        require("./systems/view"),
    },
    start = function(world)
        local ground = vector.create(length / 2, -0.5, 0)
        world:spawn({
            body = air.physics.createBox(vector.create(length + 20, 1, 6), { position = ground, motion = "static" }),
            visual = air.scene.show("ground", ground),
        })
        world:spawn({ visual = air.scene.show("goal", vector.create(length + 1, 1.5, 0)) })
        world:spawn({
            walker = true,
            character = air.character.create({ walkSpeed = rules.walker.speed }),
            visual = air.scene.show("walker", vector.zero),
        })
        local upright = vector.create(math.pi / 2, 0, 0)
        for _ = 1, rules.course.coins do
            local place = vector.create(world.random:number(0, length), 1, 0)
            world:spawn({
                coin = true,
                body = air.physics.createSphere(0.25, { position = place, rotation = upright, sensor = true }),
                visual = air.scene.show("coin", place, upright),
            })
        end
    end,
    values = function(world)
        local course: Things.Course = world.state.course
        local walker: Things.Walker = world:query("walker", "character")[1]
        return {
            time = world.time,
            position = air.character.position(walker.character).x,
            coins = course.coins,
            won = if course.won then 1 else 0,
            lost = if course.lost then 1 else 0,
        }
    end,
})
