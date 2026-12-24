--!strict

local Components = require("@air/components")
local Test = require("@air/test")
local World = require("@air/world")

local function new(): World.World
    air.testing.reset({ models = { ball = { shape = "sphere", count = 4 } } })
    return World.new({ systems = {}, components = Components })
end

return {
    ["what the engine holds for an entity goes with it"] = function()
        local world = new()
        local ball = world:spawn({
            body = air.physics.createSphere(0.5),
            visual = air.scene.show("ball", vector.zero),
            voice = air.audio.play("tone.wav", { loop = true }),
        })
        local person = world:spawn({ character = air.character.create({ position = vector.create(9, 0, 0) }) })
        Test.equal(air.physics.owner(ball.body), ball.id)
        Test.equal(air.physics.owner(air.character.body(person.character)), person.id)
        world:remove(ball)
        world:remove(person)
        world:settle()
        Test.equal(air.physics.count(), 0)
        Test.equal(air.scene.isShown(ball.visual), false)
        Test.equal(air.audio.isPlaying(ball.voice), false)
        Test.equal(air.character.exists(person.character), false)
    end,

    ["a visual follows its entity's body, whichever comes first"] = function()
        local world = new()
        air.physics.setGravity(vector.zero)
        local together = world:spawn({
            body = air.physics.createSphere(0.5, { position = vector.create(1, 0, 0) }),
            visual = air.scene.show("ball", vector.zero),
        })
        local later = world:spawn({ body = air.physics.createSphere(0.5, { position = vector.create(3, 0, 0) }) })
        world:set(later, "visual", air.scene.show("ball", vector.zero))
        local first = world:spawn({ visual = air.scene.show("ball", vector.zero) })
        world:set(first, "body", air.physics.createSphere(0.5, { position = vector.create(5, 0, 0) }))
        Test.equal(air.scene.position(together.visual), vector.create(1, 0, 0))
        Test.equal(air.scene.position((later :: any).visual), vector.create(3, 0, 0))
        Test.equal(air.scene.position(first.visual), vector.create(5, 0, 0))
    end,

    ["a person's picture follows its feet"] = function()
        local world = new()
        local person = world:spawn({
            character = air.character.create({ position = vector.create(9, 0, 0) }),
            visual = air.scene.show("ball", vector.zero),
        })
        Test.near(air.scene.position(person.visual), vector.create(9, 0, 0), 0.001)
        air.character.teleport(person.character, vector.create(4, 0, 0))
        air.testing.begin()
        air.testing.finish()
        Test.near(air.scene.position(person.visual), air.character.position(person.character), 0.001)
    end,

    ["one that was given back by hand is no trouble"] = function()
        local world = new()
        local ball = world:spawn({ body = air.physics.createSphere(0.5), visual = air.scene.show("ball", vector.zero) })
        air.physics.destroy(ball.body)
        air.scene.hide(ball.visual)
        world:remove(ball)
        world:settle()
        Test.equal(world:count(), 0)
    end,
}
