--!strict

local Test = require("@air/test")

return {
    ["equal compares what tables hold"] = function()
        Test.equal({ 1, { a = vector.one } }, { 1, { a = vector.one } })
        Test.equal(0 / 0, 0 / 0)
        Test.fails(function()
            Test.equal({ 1, { a = 2 } }, { 1, { a = 3 } })
        end, "[2].a is 2, not 3")
        Test.fails(function()
            Test.equal({ x = 1 }, { x = 1, y = 2 })
        end, ".y is nil, not 2")
        Test.fails(function()
            Test.equal(1, "1")
        end, 'it is 1, not "1"')
        Test.fails(function()
            Test.equal({ x = 1 }, nil)
        end, "it is {x = 1}, not nil")
    end,

    ["near takes numbers and vectors"] = function()
        Test.near(1, 1 + 1e-7)
        Test.near(vector.create(1, 0, 0), vector.create(1.05, 0, 0), 0.1)
        Test.fails(function()
            Test.near(1, 2, 0.5)
        end, "it is 1, 1 away from 2")
        Test.fails(function()
            Test.near(0 / 0, 0, 1)
        end, "it is")
    end,

    ["fails wants the error it names"] = function()
        Test.fails(function()
            Test.fails(function() end)
        end, "the call did not fail")
        Test.fails(function()
            Test.fails(function()
                error("this")
            end, "that")
        end, 'not "that"')
    end,
}
