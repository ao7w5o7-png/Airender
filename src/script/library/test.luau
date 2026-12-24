--!strict

--[[
What a test expects (*.test.luau). Each function raises an error that shows both values, at the line that called it.

    Test.equal(ship.fuel, 9.5)                 tables too: the same data inside
    Test.near(ship.position, target, 0.01)     numbers and vectors
    Test.fails(function() ... end, "no fuel")  the call ends with an error that holds this text
]]

local Test = {}

local kDeepest = 32

local function show(value: any): string
    if type(value) == "string" then
        return `"{value}"`
    elseif type(value) == "table" then
        local parts = {}
        for key, field in value do
            if #parts == 8 then
                table.insert(parts, "...")
                break
            end
            table.insert(parts, `{key} = {if type(field) == "table" then "{...}" else tostring(field)}`)
        end
        return `\{{table.concat(parts, ", ")}}`
    end
    return tostring(value)
end

-- Where two values differ, as a path (".position", "[3].name"); nil when they hold the same.
local function difference(a: any, b: any, path: string, depth: number): (string?, any, any)
    if a == b or (a ~= a and b ~= b) then
        return nil
    end
    if type(a) ~= "table" or type(b) ~= "table" or depth > kDeepest then
        return path, a, b
    end
    local function step(key: any): string
        return path .. if type(key) == "string" then `.{key}` else `[{key}]`
    end
    for key, value in a do
        local where, x, y = difference(value, b[key], step(key), depth + 1)
        if where then
            return where, x, y
        end
    end
    for key, value in b do
        if a[key] == nil then
            return step(key), nil, value
        end
    end
    return nil
end

function Test.equal(value: any, expected: any)
    local where, a, b = difference(value, expected, "", 0)
    if where then
        error(`{if where == "" then "it" else where} is {show(a)}, not {show(b)}`, 2)
    end
end

function Test.near(value: number | vector, expected: number | vector, tolerance: number?)
    local distance
    if type(value) == "vector" and type(expected) == "vector" then
        distance = vector.magnitude(value - expected)
    elseif type(value) == "number" and type(expected) == "number" then
        distance = math.abs(value - expected)
    else
        error(`a {type(value)} is not near a {type(expected)}`, 2)
    end
    if not (distance <= (tolerance or 1e-6)) then
        error(`it is {value}, {distance} away from {expected}`, 2)
    end
end

function Test.fails(call: () -> (), message: string?)
    local ok, problem = pcall(call)
    if ok then
        error("the call did not fail", 2)
    end
    if message and not string.find(tostring(problem), message, 1, true) then
        error(`it failed with "{problem}", not "{message}"`, 2)
    end
end

return Test
