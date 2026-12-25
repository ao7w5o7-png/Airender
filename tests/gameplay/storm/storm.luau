--!nonstrict

--[[
Calls everything that scripts can call of the engine, at random, with what its types allow: also with numbers no game
would use, things that are gone, and now and then a value of another type. It learns the functions from the definitions
that scripts are checked against, so that a new one is called without a word here. Mistakes end as errors; whoever runs
this looks whether the engine is well afterwards.
]]

local definitions = require("./definitions.json")
local job = require("./job")

local random = math.random

local kinds = {} -- name -> { names = { string } } or { fields = { { name, type } } }
local functions = {} -- { name, call, parameters = { type }, worked }

-- "a: vector, b: { Body }" -> the types.
local function parametersOf(list: string): { string }
    local types, depth, from = {}, 0, 1
    for i = 1, #list + 1 do
        local letter = string.sub(list, i, i)
        if string.find(letter, "[({<]") then
            depth += 1
        elseif string.find(letter, "[)}>]") and string.sub(list, i - 1, i) ~= "->" then
            depth -= 1
        elseif depth == 0 and (letter == "," or i == #list + 1) and i > from then
            table.insert(types, (string.match(string.sub(list, from, i - 1), "^%s*%w+: (.+)$")))
            from = i + 1
        end
    end
    return types
end

local function learn()
    local record, module
    for line in string.gmatch(definitions.text, "[^\n]+") do
        local enum, names = string.match(line, '^export type (%w+) = (".+)$')
        local begun = string.match(line, "^export type (%w+) = {$")
        local field, kind = string.match(line, "^    (%w+): (.+),$")
        local name, signature = string.match(line, "^        (%w+): (.+),$")
        if enum then
            local list = {}
            for value in string.gmatch(names, '"([^"]+)"') do
                table.insert(list, value)
            end
            kinds[enum] = { names = list }
        elseif begun then
            record = { fields = {} }
            kinds[begun] = record
        elseif line == "}" then
            record = nil
        elseif record and field then
            table.insert(record.fields, { field, kind })
        elseif string.match(line, "^    %w+: {$") then
            module = string.match(line, "%w+")
        elseif name and string.find(signature, ") ->", 1, true) and module ~= "log" then
            table.insert(functions, {
                name = `{module}.{name}`,
                call = air[module][name],
                parameters = parametersOf(string.sub(string.match(signature, "%b()"), 2, -2)),
                worked = 0,
            })
        end
    end
end
learn()

local NUMBERS = { 0, -0, 1, -1, 2, 3, 1e-6, 1e-30, 1e-45, 1e4, 1e6, 1e9, 1e20, 3e38, -3e38, 1e300, 2 ^ 31, 2 ^ 32, 2 ^ 53 }
local STRANGE = { math.huge, -math.huge, 0 / 0 }
local NAMES = { "ball", "crate", "move", "jump", "tone.wav", "score", "raytracing.exposure", "", "no such thing" }
local PATHS = { "../tone.wav", "C:/tone.wav", "\0", "a\nb", string.rep("long", 1000), '{"a": [1, 2]}', "[[[[" }

local things = {} -- what the engine has given, by its type: it stays here when it is gone

local function keep(value)
    local kind = typeof(value)
    if kind == "table" then
        for i = 1, math.min(#value, 4) do
            keep(value[i])
        end
    elseif kinds[kind] == nil and kind ~= "vector" and type(value) == "userdata" then
        local list = things[kind] or {}
        things[kind] = list
        list[if #list < 200 then #list + 1 else random(200)] = value
    end
end

local function number(): number
    local dice = random()
    return if dice < 0.6
        then random() * 3
        elseif dice < 0.75 then random(0, 100)
        elseif dice < 0.85 then (random() - 0.5) * 10 ^ random(-6, 12)
        elseif dice < 0.97 then NUMBERS[random(#NUMBERS)]
        else STRANGE[random(#STRANGE)]
end

local function idle() end

local function part(): number
    return if random() < 0.9 then (random() - 0.5) * 10 else number()
end

local make: (kind: string, depth: number) -> any

local function anything(depth: number): any
    local list = { "number", "vector", "boolean", "string", "Body", "nil" }
    if depth < 3 then
        table.insert(list, "{ any }")
        table.insert(list, "{ [string]: any }")
    end
    return make(list[random(#list)], depth + 1)
end

function make(kind: string, depth: number): any
    if random() < 0.005 then
        return anything(depth) -- of another type
    end
    local optional = string.match(kind, "^(.+)%?$")
    if optional then
        return if random() < 0.5 then nil else make(optional, depth)
    elseif kind == "number" then
        return number()
    elseif kind == "vector" then
        return vector.create(part(), part(), part())
    elseif kind == "boolean" then
        return random() < 0.5
    elseif kind == "string" then
        return if random() < 0.9 then NAMES[random(#NAMES)] else PATHS[random(#PATHS)]
    elseif kind == "nil" then
        return nil
    elseif kind == "any" or kind == "A" or kind == "A..." then
        return anything(depth)
    elseif string.find(kind, "->", 1, true) then
        return if random() < 0.9 then job else idle
    end
    local valueKind = string.match(kind, "^{ %[string%]: (.+) }$")
    local itemKind = string.match(kind, "^{ (.+) }$")
    if valueKind then
        local map = {}
        for _ = 1, random(0, 4) do
            map[NAMES[random(#NAMES)]] = make(valueKind, depth + 1)
        end
        return map
    elseif itemKind then
        local list = {}
        for i = 1, if random() < 0.1 then random(0, 400) else random(0, 12) do
            list[i] = make(itemKind, depth + 1)
        end
        return list
    end
    local known = kinds[kind]
    if known and known.names then
        return known.names[random(#known.names)]
    elseif known then
        local record = {}
        for _, field in known.fields do
            if not string.match(field[2], "%?$") or random() < 0.3 then
                record[field[1]] = make(string.gsub(field[2], "%?$", ""), depth + 1)
            end
        end
        return record
    end
    local list = things[kind]
    return list and list[random(#list)]
end

local function call(what)
    local arguments = {}
    for i, kind in what.parameters do
        arguments[i] = make(kind, 0)
    end
    local results = table.pack(pcall(what.call, table.unpack(arguments, 1, #what.parameters)))
    if results[1] then
        what.worked += 1
        for i = 2, results.n do
            keep(results[i])
        end
    end
end

return {
    run = function(calls: number)
        for _ = 1, calls do
            call(functions[random(#functions)])
        end
    end,
    -- How many calls of each function have worked, by its name.
    worked = function(): { [string]: number }
        local counts = {}
        for _, what in functions do
            counts[what.name] = what.worked
        end
        return counts
    end,
}
