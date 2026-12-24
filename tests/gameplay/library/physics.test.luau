--!strict

local Test = require("@air/test")

local physics = air.physics
local kStep = 1 / 60

local function step(count: number)
    for _ = 1, count do
        air.testing.begin()
        air.testing.finish()
    end
end

local function floor(): Body
    return physics.createBox(vector.create(20, 1, 20), { position = vector.create(0, -0.5, 0), motion = "static" })
end

return {
    ["a box falls, lands and comes to rest"] = function()
        floor()
        local box = physics.createBox(vector.one, { position = vector.create(0, 3, 0), mass = 5 })
        Test.equal(physics.count(), 2)
        Test.near(physics.mass(box), 5, 1e-4)
        step(30)
        local velocity = physics.velocity(box)
        Test.near(velocity, vector.create(0, -9.81 * 0.5, 0), 0.05)
        step(150)
        Test.near(physics.position(box), vector.create(0, 0.5, 0), 0.02)
        Test.equal(physics.isAsleep(box), true)
        physics.wake(box)
        Test.equal(physics.isAsleep(box), false)
    end,

    ["a sensor stays where it is and tells who comes"] = function()
        local sensor = physics.createSphere(1, { position = vector.create(0, 2, 0), sensor = true, owner = 7 })
        local ball = physics.createSphere(0.2, { position = vector.create(0, 4, 0), owner = 8 })
        local met = 0
        for _ = 1, 60 do
            air.testing.begin()
            for _, touch in air.testing.finish() do
                Test.equal({ touch.owner, touch.otherOwner }, { 7, 8 })
                met += if touch.began then 1 else 0
            end
        end
        Test.equal(met, 1)
        Test.equal(physics.position(sensor), vector.create(0, 2, 0))
        assert(physics.position(ball).y < 1)
    end,

    ["every shape can be made and weighs what its density says"] = function()
        local setup: BodySetup = { density = 100 }
        Test.near(physics.mass(physics.createBox(vector.create(1, 2, 3), setup)), 600, 6)
        Test.near(physics.mass(physics.createSphere(1, setup)), 100 * 4 / 3 * math.pi, 5)
        Test.near(physics.mass(physics.createCylinder(2, 1, setup)), 200 * math.pi, 12)
        Test.near(physics.mass(physics.createCapsule(4, 1, setup)), 100 * (2 + 4 / 3) * math.pi, 12)
        local points = {}
        for corner = 0, 7 do
            table.insert(points, vector.create(corner % 2, corner // 2 % 2, corner // 4))
        end
        Test.near(physics.mass(physics.createHull(points, setup)), 100, 5)
    end,

    ["the smallest things that have a place in a game can be made"] = function()
        Test.near(physics.mass(physics.createCapsule(0.015, 0.003, { mass = 0.0006 })), 0.0006, 1e-6) -- a spent case
        Test.near(physics.mass(physics.createSphere(0.001)), 4.19e-6, 1e-7) -- a grain of sand
        air.character.create({ height = 0.3, radius = 0.01 })
    end,

    ["what cannot be a shape is refused"] = function()
        Test.fails(function()
            physics.createSphere(0)
        end, "the radius is 0")
        Test.fails(function()
            physics.createBox(vector.create(1, 0, 1))
        end, "the size is 1, 0, 1: each part must lie between 0.001 and 100000")
        Test.fails(function()
            physics.createCapsule(1, 0.5)
        end, "a capsule 1 high is no higher than its two round ends of 0.5")
        Test.fails(function()
            physics.createHull({ vector.zero, vector.one })
        end, "a hull needs four points")
        Test.fails(function()
            local flat = { vector.zero, vector.create(1, 1, 0), vector.create(0, 1, 1), vector.create(1, 2, 1) }
            physics.createHull(flat)
        end, "that do not lie in one plane")
        Test.fails(function()
            physics.createBox(vector.one * 1e5)
        end, "its mass is 1e+18 kg: a body that moves has between 1e-09 and 1e+12")
        Test.fails(function()
            physics.createSphere(1, { radius = 2 } :: any)
        end, "BodySetup has no field radius")
    end,

    ["a number that no world can hold is refused where it is handed over"] = function()
        local mistakes: { [string]: () -> any } = {
            ["(setup.position): expected a vector of finite numbers"] = function()
                return physics.createSphere(1, { position = vector.normalize(vector.zero) })
            end,
            ["(setup.density): expected a number from 0.1 to 100000, got number 0"] = function()
                return physics.createSphere(1, { density = 0 })
            end,
            ["(setup.mass): expected a number from 1e-06 to 1e+12, got number -1"] = function()
                return physics.createSphere(1, { mass = -1 })
            end,
            ["(setup.mass): expected a finite number"] = function()
                return physics.createSphere(1, { mass = math.huge })
            end,
            ["(setup.friction): expected a number from 0 to 100, got number -2"] = function()
                return physics.createSphere(1, { friction = -2 })
            end,
            ["(size): expected a vector of finite numbers"] = function()
                return physics.createBox(vector.create(1, 0 / 0, 1))
            end,
            ["(reach): expected a finite number"] = function()
                return physics.castRay(vector.zero, vector.one, math.huge)
            end,
            ["how far to look is 0: it must lie between 1e-06 and 1e+09"] = function()
                return physics.castRay(vector.zero, vector.one, 0)
            end,
            ["the size is 1, 0, 1: each part must lie between 0.001 and 100000"] = function()
                return physics.createBox(vector.create(1, 0, 1))
            end,
            ["(setup.position): expected a vector with parts from -1e+09 to 1e+09"] = function()
                return physics.createSphere(1, { position = vector.create(0, 2e9, 0) })
            end,
            ["a capsule 1 high is no higher than its two round ends of 0.5"] = function()
                return physics.createCapsule(1, 0.5)
            end,
            ["a direction of length 0 leads nowhere"] = function()
                return physics.castRay(vector.zero, vector.zero, 1)
            end,
            ["(setup.mass): expected a number from 1e-06 to 1e+12, got number 0"] = function()
                return air.character.create({ mass = 0 })
            end,
            ["(setup.jogSpeed): expected a number from 0 to 1000, got number -1"] = function()
                return air.character.create({ jogSpeed = -1 })
            end,
        }
        for message, mistake in mistakes do
            Test.fails(mistake, message)
        end
        Test.equal(physics.count(), 0)
        local ball = physics.createSphere(1)
        Test.fails(function()
            physics.setVelocity(ball, vector.create(0 / 0, 0, 0))
        end, "(velocity): expected a vector of finite numbers")
    end,

    ["a body that was destroyed is refused, not mistaken for another"] = function()
        local old = physics.createSphere(1)
        physics.destroy(old)
        Test.equal(physics.exists(old), false)
        local new = physics.createSphere(1)
        Test.equal(physics.exists(old), false)
        Test.equal(physics.exists(new), true)
        Test.fails(function()
            physics.position(old)
        end, "this body was destroyed")
    end,

    ["impulses and forces move a body as its mass has it"] = function()
        physics.setGravity(vector.zero)
        local ball = physics.createSphere(0.5, { mass = 2 })
        physics.addImpulse(ball, vector.create(4, 0, 0))
        step(1)
        Test.near(physics.velocity(ball), vector.create(2, 0, 0), 1e-3)
        physics.addForce(ball, vector.create(0, 0, 60))
        step(1)
        Test.near(physics.velocity(ball), vector.create(2, 0, 30 * kStep), 1e-3)
        step(1) -- the force held for one step
        Test.near(physics.velocity(ball), vector.create(2, 0, 30 * kStep), 1e-3)
        -- Beside the centre it turns the body too.
        physics.addImpulse(ball, vector.create(0, 1, 0), physics.position(ball) + vector.create(0.5, 0, 0))
        step(1)
        local _, turning = physics.velocity(ball)
        assert(turning.z > 0.1, "it does not turn")
        physics.setVelocity(ball, vector.zero, vector.zero)
        local still, unturned = physics.velocity(ball)
        Test.equal({ still, unturned }, { vector.zero, vector.zero })
    end,

    ["a kinematic body goes where it is sent and pushes what it meets"] = function()
        physics.setGravity(vector.zero)
        local pusher = physics.createBox(vector.one, { motion = "kinematic" })
        local ball = physics.createSphere(0.5, { position = vector.create(1.5, 0, 0) })
        for i = 1, 60 do
            physics.moveTo(pusher, vector.create(i / 60, 0, 0))
            step(1)
        end
        Test.near(physics.position(pusher), vector.create(1, 0, 0), 1e-4)
        assert(physics.position(ball).x > 1.9, "the ball was not pushed")
        Test.fails(function()
            physics.moveTo(ball, vector.zero)
        end, "only a kinematic body")
    end,

    ["a ray tells how far, where, which way and what"] = function()
        local ground = floor()
        local box = physics.createBox(vector.one, { position = vector.create(0, 2, 0), motion = "static" })
        local down = vector.create(0, -2, 0)
        local distance, point, normal, body = physics.castRay(vector.create(0, 10, 0), down, 100)
        Test.near(distance or 0, 7.5, 1e-3)
        Test.near(point, vector.create(0, 2.5, 0), 1e-3)
        Test.near(normal, vector.create(0, 1, 0), 1e-3)
        Test.equal(body, box)
        local below, _, _, under = physics.castRay(vector.create(0, 10, 0), down, 100, box)
        Test.near(below or 0, 10, 1e-3)
        Test.equal(under, ground)
        Test.equal(physics.castRay(vector.create(0, 10, 0), down, 5), nil)
        Test.equal(physics.castRay(vector.create(0, 10, 0), down, 100, nil, physics.DYNAMIC), nil)
        distance = physics.castSphere(vector.create(0, 10, 0), 0.5, down, 100)
        Test.near(distance or 0, 7, 0.01)
        Test.fails(function()
            physics.castRay(vector.zero, vector.zero, 1)
        end, "a direction of length 0")
    end,

    ["many rays at once are as many single ones"] = function()
        floor()
        for i = 0, 9 do
            physics.createSphere(0.4, { position = vector.create(i - 5, 1 + i / 5, 0), motion = "static" })
        end
        local origins, directions = {}, {}
        for i = 0, 499 do
            table.insert(origins, vector.create(i / 50 - 5, 5, math.sin(i)))
            table.insert(directions, vector.create(math.cos(i) / 4, -1, 0))
        end
        local distances = physics.castRays(origins, directions, 20)
        Test.equal(#distances, 500)
        for i, distance in distances do
            Test.equal(distance, physics.castRay(origins[i], directions[i], 20) or 20)
        end
        Test.fails(function()
            physics.castRays(origins, {}, 1)
        end, "500 origins and 0 directions")
    end,

    ["overlaps find the bodies in a place"] = function()
        physics.setGravity(vector.zero)
        local near = physics.createSphere(0.5, { position = vector.create(1, 0, 0) })
        local far = physics.createSphere(0.5, { position = vector.create(8, 0, 0) })
        step(1)
        Test.equal(physics.overlapSphere(vector.zero, 2), { near })
        Test.equal(physics.overlapSphere(vector.zero, 2, near), {})
        Test.equal(#physics.overlapSphere(vector.zero, 20), 2)
        Test.equal(physics.overlapBox(vector.create(8, 0, 0), vector.one), { far })
        -- A long box finds it only when it is turned that way.
        local long = vector.create(1, 1, 12)
        Test.equal(physics.overlapBox(vector.create(8, 0, 5), long), { far })
        Test.equal(physics.overlapBox(vector.create(8, 0, 5), long, vector.create(0, math.pi / 2, 0)), {})
    end,

    ["a body moves smoothly, or is somewhere else at once"] = function()
        local body = physics.createBox(vector.one, { motion = "static" })
        physics.setPose(body, vector.create(1, 2, 3), vector.create(0, 1, 0))
        Test.equal(physics.position(body), vector.create(1, 2, 3))
        Test.near(physics.rotation(body), vector.create(0, 1, 0), 1e-5)
        physics.setPose(body, vector.zero)
        Test.near(physics.rotation(body), vector.create(0, 1, 0), 1e-5)
    end,
}
