--!strict

local Random = require("@air/random")
local Test = require("@air/test")

return {
    ["the same seed gives the same numbers"] = function()
        local a, b, c = Random.new(7), Random.new(7), Random.new(8)
        local same, other = 0, 0
        for _ = 1, 100 do
            local value = a:number()
            same += if value == b:number() then 1 else 0
            other += if value == c:number() then 1 else 0
        end
        Test.equal(same, 100)
        Test.equal(other, 0)
    end,

    ["seeds past 32 bits differ, and so do neighbours"] = function()
        local seen = {}
        for _, seed in { 0, 1, 2, 2 ^ 32, 2 ^ 32 + 1, 2 ^ 40, 1.5 } do
            local value = Random.new(seed):number()
            Test.equal(seen[value], if seed == 1.5 then 1 else nil)
            seen[value] = seed
        end
    end,

    ["numbers fill their range evenly"] = function()
        local random = Random.new(1)
        local sum, squares, count = 0, 0, 20000
        for _ = 1, count do
            local x = random:number(2, 4)
            assert(x >= 2 and x < 4)
            sum += x
            squares += (x - 3) ^ 2
        end
        Test.near(sum / count, 3, 0.02)
        Test.near(squares / count, 1 / 3, 0.02)
    end,

    ["whole numbers include both ends, each as often"] = function()
        local random = Random.new(3)
        local counts = { 0, 0, 0, 0, 0, 0 }
        for _ = 1, 12000 do
            counts[random:integer(1, 6)] += 1
        end
        for _, count in counts do
            Test.near(count, 2000, 200)
        end
    end,

    ["chance, pick and shuffle"] = function()
        local random = Random.new(5)
        local hits = 0
        for _ = 1, 10000 do
            hits += if random:chance(0.25) then 1 else 0
        end
        Test.near(hits, 2500, 200)
        Test.equal(random:chance(0), false)
        Test.equal(random:chance(1), true)
        local list = {}
        for i = 1, 100 do
            list[i] = i
        end
        random:shuffle(list)
        assert(list[1] ~= 1 or list[2] ~= 2 or list[3] ~= 3)
        table.sort(list)
        Test.equal(list[100], 100)
        assert(table.find({ "a", "b" }, random:pick({ "a", "b" })))
    end,

    ["directions are of length one and lean nowhere"] = function()
        local random = Random.new(9)
        local sum = vector.zero
        for _ = 1, 10000 do
            local direction = random:direction()
            Test.near(vector.magnitude(direction), 1, 1e-5)
            sum += direction
        end
        Test.near(sum / 10000, vector.zero, 0.03)
    end,

    ["a stream split off does not depend on what is drawn later"] = function()
        local a, b = Random.new(1), Random.new(1)
        local part, same = a:split(), b:split()
        a:number()
        Test.equal(part:number(), same:number())
        assert(part:number() ~= a:number())
    end,

    ["a saved state goes on where it was"] = function()
        local random = Random.new(1)
        random:number()
        local state = random:save()
        local value = random:number()
        random:load(state)
        Test.equal(random:number(), value)
    end,
}
