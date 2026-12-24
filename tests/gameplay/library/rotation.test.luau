--!strict

local Test = require("@air/test")

local rotation = air.rotation
local kForward = vector.create(0, 0, 1)
local kUp = vector.create(0, 1, 0)

local function same(a: vector, b: vector)
    -- As rotations, not as vectors: half a turn has two axes.
    for _, v in { vector.create(1, 0, 0), kUp, kForward } do
        Test.near(rotation.apply(a, v), rotation.apply(b, v), 2e-5)
    end
end

return {
    ["a rotation turns by its length around itself"] = function()
        local quarter = kUp * (math.pi / 2)
        Test.near(rotation.apply(quarter, kForward), vector.create(1, 0, 0), 1e-6)
        Test.near(rotation.undo(quarter, vector.create(1, 0, 0)), kForward, 1e-6)
        Test.near(rotation.apply(-quarter, vector.create(1, 0, 0)), kForward, 1e-6)
        Test.equal(rotation.apply(vector.zero, kForward), kForward)
    end,

    ["combined ones turn one after the other"] = function()
        local first, second = vector.create(0.3, 1, -0.4), vector.create(-1, 0.2, 0.7)
        local v = vector.create(1, 2, 3)
        Test.near(
            rotation.apply(rotation.combine(first, second), v),
            rotation.apply(second, rotation.apply(first, v)),
            1e-5
        )
        same(rotation.combine(first, -first), vector.zero)
    end,

    ["between two there is a way by the shorter side"] = function()
        same(rotation.between(vector.zero, kUp, 0.25), kUp * 0.25)
        same(rotation.between(kUp * 3, kUp * -3, 0.5), kUp * math.pi)
        same(rotation.between(kUp, vector.create(1, 0, 0), 0), kUp)
        same(rotation.between(kUp, vector.create(1, 0, 0), 1), vector.create(1, 0, 0))
    end,

    ["looking somewhere points forward there and stays upright"] = function()
        for _, direction in
            {
                kForward,
                -kForward,
                vector.create(1, 0, 0),
                vector.create(-3, 2, -5),
                kUp,
                -kUp,
                vector.create(0, 0, -1e-3),
            }
        do
            local r = rotation.looking(direction)
            Test.near(rotation.apply(r, kForward), vector.normalize(direction), 2e-5)
            Test.near(rotation.apply(r, vector.create(1, 0, 0)).y, 0, 2e-5)
            assert(rotation.apply(r, kUp).y > -1e-5, `upside down towards {direction}`)
        end
        Test.near(rotation.apply(rotation.looking(kForward, vector.create(1, 0, 0)), kUp), vector.create(1, 0, 0), 1e-5)
        Test.fails(function()
            rotation.looking(vector.zero)
        end, "a direction of length 0")
    end,
}
