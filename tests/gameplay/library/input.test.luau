--!strict

local Test = require("@air/test")

local input = air.input

local kControls: { [string]: Control } = {
    move = { left = { "A" }, right = { "D" }, down = { "S" }, up = { "W" }, stick = "left" },
    jump = { keys = { "Space", "PadA" } },
    look = { mouse = 0.1 },
}

local function step(actions: { [string]: vector }?, look: () -> ())
    air.testing.begin(actions)
    look()
    air.testing.finish()
end

return {
    ["an action has a value, a beginning and an end"] = function()
        air.testing.reset({}, kControls)
        step(nil, function()
            Test.equal({ input.isHeld("jump"), input.wasPressed("jump"), input.value("jump") }, { false, false, 0 })
        end)
        step({ jump = vector.create(1, 0) }, function()
            Test.equal({ input.isHeld("jump"), input.wasPressed("jump"), input.value("jump") }, { true, true, 1 })
        end)
        step({ jump = vector.create(1, 0), move = vector.create(-1, 0.5) }, function()
            Test.equal({ input.isHeld("jump"), input.wasPressed("jump") }, { true, false })
            Test.equal(input.vector("move"), vector.create(-1, 0.5, 0))
        end)
        step(nil, function()
            Test.equal({ input.isHeld("jump"), input.wasReleased("jump") }, { false, true })
            Test.equal(input.vector("move"), vector.zero)
        end)
        step(nil, function()
            Test.equal(input.wasReleased("jump"), false)
        end)
    end,

    ["an action nobody named is a mistake"] = function()
        air.testing.reset({}, kControls)
        Test.fails(function()
            input.isHeld("jmup")
        end, 'no action is called "jmup": the game\'s `controls` name jump, look, move')
        Test.fails(function()
            air.testing.begin({ fly = vector.one })
        end, 'no action is called "fly"')
    end,

    ["the mouse does not mix with keys"] = function()
        Test.fails(function()
            air.testing.reset({}, { look = { mouse = 1, keys = { "A" } } })
        end, "controls.look: the mouse makes an action of its own")
    end,
}
