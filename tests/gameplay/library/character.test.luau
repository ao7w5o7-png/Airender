--!strict

local Test = require("@air/test")

local character, physics = air.character, air.physics

local function step(count: number)
    for _ = 1, count do
        air.testing.begin()
        air.testing.finish()
    end
end

local function floor(): Body
    return physics.createBox(
        vector.create(40, 1, 40),
        { position = vector.create(0, -0.5, 0), motion = "static", surface = "wood" }
    )
end

return {
    ["a person walks where it is steered, at its gait"] = function()
        local ground = floor()
        local person = character.create({ walkSpeed = 2 })
        step(5)
        Test.equal(character.footing(person), "ground")
        local body, normal, surface = character.ground(person)
        Test.equal({ body, surface }, { ground, "wood" })
        Test.near(normal, vector.create(0, 1, 0), 1e-3)
        character.steer(person, vector.create(0, 0, 1), "walk")
        step(60)
        local walked = character.position(person)
        Test.near(walked, vector.create(0, 0, 2), 0.2)
        Test.near(character.velocity(person), vector.create(0, 0, 2), 0.05)
        character.steer(person, vector.zero)
        step(30)
        Test.near(character.velocity(person), vector.zero, 0.01)
    end,

    ["it jumps as high as it can and comes down"] = function()
        floor()
        local person = character.create({ jumpHeight = 1 })
        step(5)
        character.steer(person, vector.zero, nil, true)
        local highest = 0
        for _ = 1, 30 do
            step(1)
            character.steer(person, vector.zero)
            highest = math.max(highest, character.position(person).y)
        end
        Test.near(highest, 1, 0.1)
        step(40)
        Test.near(character.position(person).y, 0, 0.03)
    end,

    ["it is a body to casts, and is told what ran into it"] = function()
        floor()
        local person = character.create({ position = vector.create(0, 0, 5), owner = 7 })
        step(2)
        local _, _, _, body = physics.castRay(vector.create(0, 1, 0), vector.create(0, 0, 1), 20)
        Test.equal(body, character.body(person))
        Test.equal(physics.owner(character.body(person)), 7)
        local ball =
            physics.createSphere(0.3, { position = vector.create(0, 1, 2), velocity = vector.create(0, 0, 9), mass = 1 })
        local struck: Body?, speed = nil, 0
        for _ = 1, 40 do
            step(1)
            if not struck then
                struck, speed = character.struckBy(person)
            end
        end
        Test.equal(struck, ball)
        assert(speed > 5, `it was struck at {speed} m/s`)
    end,

    ["one that was destroyed is refused"] = function()
        local first = character.create({})
        character.destroy(first)
        Test.equal(character.exists(first), false)
        local second = character.create({}) -- in the place of the first
        Test.equal(character.exists(first), false)
        Test.equal(character.exists(second), true)
        Test.fails(function()
            character.position(first)
        end, "this character was destroyed")
        Test.fails(function()
            character.create({ height = 0.5, radius = 0.3 })
        end, "a capsule 0.5 high is no higher than its two round ends of 0.3")
    end,

    ["it can be put somewhere else"] = function()
        floor()
        local person = character.create({})
        character.teleport(person, vector.create(5, 0, 5))
        step(1)
        Test.near(character.position(person), vector.create(5, 0, 5), 0.01)
        character.setVelocity(person, vector.create(0, 3, 0))
        step(1)
        Test.equal(character.footing(person), "air")
    end,
}
