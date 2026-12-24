--!strict

local Test = require("@air/test")

local scene = air.scene

local kModels: Scene = {
    models = {
        crate = { shape = "box", count = 2 },
        tree = { file = "plants/tree.glb", scale = 0.5 },
    },
}

local function step(change: (() -> ())?)
    air.testing.begin()
    if change then
        change()
    end
    air.testing.finish()
end

return {
    ["as many things are shown as a model has places for"] = function()
        air.testing.reset(kModels)
        local first = scene.show("crate", vector.zero)
        local second = scene.show("crate", vector.one)
        Test.fails(function()
            scene.show("crate", vector.zero)
        end, 'all 2 things that may look like "crate" are shown')
        scene.hide(first)
        Test.equal({ scene.isShown(first), scene.isShown(second) }, { false, true })
        local third = scene.show("crate", vector.zero)
        Test.equal({ scene.isShown(first), scene.isShown(third) }, { false, true })
        Test.fails(function()
            scene.place(first, vector.zero)
        end, "this visual was hidden")
        Test.fails(function()
            scene.show("house", vector.zero)
        end, 'no model is called "house"')
    end,

    ["a model has a shape or a file"] = function()
        Test.fails(function()
            air.testing.reset({ models = { a = { shape = "box", file = "a.glb" } } })
        end, "scene.models.a: a model has either")
    end,

    ["the sky takes what is possible"] = function()
        air.testing.reset({ sky = { sunElevation = 12, clouds = 0.4 } })
        scene.setSky({ sunElevation = -3, haze = 0.2 })
        Test.fails(function()
            scene.setSky({ clouds = 2 })
        end, "(sky.clouds): expected a number from 0 to 1, got number 2")
        Test.fails(function()
            air.testing.reset({ sky = { sunElevation = 100 } })
        end, "(scene.sky.sunElevation): expected a number from -90 to 90, got number 100")
    end,

    ["things stand where they are placed or follow a body"] = function()
        air.testing.reset(kModels)
        local tree = scene.show("tree", vector.create(1, 2, 3))
        Test.equal(scene.position(tree), vector.create(1, 2, 3))
        scene.place(tree, vector.create(4, 5, 6), vector.create(0, 1, 0))
        Test.equal(scene.position(tree), vector.create(4, 5, 6))

        air.physics.setGravity(vector.zero)
        local body = air.physics.createSphere(1, {
            position = vector.create(0, 0, 1),
            velocity = vector.create(60, 0, 0),
            rotation = vector.create(0, math.pi / 2, 0),
        })
        scene.follow(tree, body, vector.create(0, 0, 2)) -- in front of the body, which looks along +x
        Test.near(scene.position(tree), vector.create(2, 0, 1), 1e-4)
        step()
        Test.near(scene.position(tree), vector.create(3, 0, 1), 1e-3)
        step()
        air.physics.destroy(body)
        step()
        Test.near(scene.position(tree), vector.create(3, 0, 1), 1e-3) -- where the last step began
    end,

    ["the camera, words and parameters are the game's to set"] = function()
        air.testing.reset(kModels)
        Test.equal({ scene.camera() }, {})
        scene.setCamera(vector.create(0, 2, -5), vector.zero, 1)
        local eye, target = scene.camera()
        Test.equal({ eye, target }, { vector.create(0, 2, -5), vector.zero })
        Test.fails(function()
            scene.setCamera(vector.one, vector.one)
        end, "the camera cannot look at the point where it is")
        scene.setCamera(vector.zero, vector.one, 0.01)
        Test.fails(function()
            scene.setCamera(vector.zero, vector.one, 4)
        end, "the field of view is 4: it must lie between 0.01 and 3")
        Test.fails(function()
            scene.setSky({ sunAzimuth = math.huge })
        end, "(sky.sunAzimuth): expected a finite number")
        Test.fails(function()
            scene.setParameter("pathtracer.exposure", -math.huge)
        end, "pathtracer.exposure cannot be -inf")
        scene.write("score", "7 coins", 0.02, 0.02)
        scene.write("score", nil)
        scene.setParameter("pathtracer.exposure", 1.5)
    end,
}
