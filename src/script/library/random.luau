--!strict
--!native

--[[
Random numbers that come out the same again: a stream with a seed of its own.

    local random = Random.new(7)
    random:number(0.5, 2)   random:integer(1, 6)   random:chance(0.25)   random:pick(names)   random:shuffle(cards)

The world has one (`world.random`). A part of a game whose numbers should not move when another part draws more takes a
stream of its own: `world.random:split()`.
]]

type Fields = { _a: number, _b: number, _c: number, _d: number }

local Random = {}
Random.__index = Random
export type Random = typeof(setmetatable({} :: Fields, Random))

local bxor, rshift, lshift, lrotate, bor = bit32.bxor, bit32.rshift, bit32.lshift, bit32.lrotate, bit32.bor
local kScale = 2 ^ -32

-- 32 random bits (sfc32: four words of state, additions and shifts alone).
local function draw(self: Fields): number
    local a, b, c, d = self._a, self._b, self._c, self._d
    local result = bor(a + b + d)
    self._d = bor(d + 1)
    self._a = bxor(b, rshift(b, 9))
    self._b = bor(c + lshift(c, 3))
    self._c = bor(lrotate(c, 21) + result)
    return result
end

function Random.new(seed: number): Random
    local self = setmetatable({
        _a = bor(seed // 1),
        _b = bor((seed / 2 ^ 32) // 1),
        _c = 0x9E3779B9,
        _d = 1,
    }, Random)
    for _ = 1, 12 do -- until every bit of the seed has reached every word
        draw(self)
    end
    return self
end

-- From `low` (0) to below `high` (1).
function Random.number(self: Random, low: number?, high: number?): number
    local from = low or 0
    return from + ((high or 1) - from) * draw(self) * kScale
end

-- A whole number from `low` to `high`, both included.
function Random.integer(self: Random, low: number, high: number): number
    return low + (draw(self) * kScale * (high - low + 1)) // 1
end

-- True with this probability.
function Random.chance(self: Random, probability: number): boolean
    return draw(self) * kScale < probability
end

function Random.pick<T>(self: Random, list: { T }): T
    return list[self:integer(1, #list)]
end

-- Mixes a list in place.
function Random.shuffle<T>(self: Random, list: { T })
    for i = #list, 2, -1 do
        local j = self:integer(1, i)
        list[i], list[j] = list[j], list[i]
    end
end

-- A direction, every one as likely as another.
function Random.direction(self: Random): vector
    local y = self:number(-1, 1)
    local angle = self:number(0, 2 * math.pi)
    local radius = math.sqrt(math.max(0, 1 - y * y))
    return vector.create(radius * math.cos(angle), y, radius * math.sin(angle))
end

-- A stream of its own whose numbers do not depend on what this one draws later.
function Random.split(self: Random): Random
    return Random.new(draw(self) * 2 ^ 20 + rshift(draw(self), 12))
end

-- The state as data, for `load`.
function Random.save(self: Random): { number }
    return { self._a, self._b, self._c, self._d }
end

function Random.load(self: Random, state: { number })
    self._a, self._b, self._c, self._d = state[1], state[2], state[3], state[4]
end

return Random
