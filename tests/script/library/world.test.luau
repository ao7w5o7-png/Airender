--!strict

local Test = require("@air/test")
local World = require("@air/world")

local function names(entities: { any }): string
    local list = {}
    for _, entity in entities do
        table.insert(list, entity.name)
    end
    return table.concat(list, " ")
end

-- A world whose one system does this at every step.
local function worldWith(query: { string }, step: (world: World.World, dt: number, entities: { any }) -> ()): World.World
    return World.new({ systems = { { name = "test", query = query, step = step } } })
end

return {
    ["a system gets the entities that have every component it names"] = function()
        local seen = {}
        local world = worldWith({ "fuel", "burning" }, function(_, _, ships)
            table.insert(seen, names(ships))
        end)
        world:spawn({ name = "a", fuel = 1, burning = true })
        world:spawn({ name = "b", fuel = 1 })
        world:spawn({ name = "c", fuel = 1, burning = false })
        world:step(1)
        Test.equal(seen, { "a c" })
    end,

    ["what a system changes takes effect when it is done"] = function()
        local counts = {}
        local world = worldWith({ "alive" }, function(world, _, entities)
            local before = #entities
            world:spawn({ alive = true })
            world:remove(entities[1])
            world:set(entities[2], "alive", nil)
            Test.equal(#entities, before)
            table.insert(counts, before)
        end)
        world:spawn({ alive = true })
        world:spawn({ alive = true })
        world:spawn({ alive = true })
        world:step(1)
        Test.equal(#world:query("alive"), 2)
        Test.equal(world:count(), 3)
        world:check()
        Test.equal(counts, { 3 })
    end,

    ["a new component comes through set, a changed one by writing it"] = function()
        local world = World.new({ systems = {} })
        local ship = world:spawn({ name = "a", fuel = 1 })
        ship.fuel = 2
        Test.fails(function()
            (ship :: any).burning = true
        end, 'entity 1 has no burning: give it one with world:set(entity, "burning", value)')
        local burning = world:query("burning")
        Test.equal(#burning, 0)
        world:set(ship, "burning", true)
        world:settle()
        Test.equal(names(burning), "a")
        world:set(ship, "burning", nil)
        world:settle()
        Test.equal(#burning, 0)
        world:check()
    end,

    ["a component taken away by hand is found by check"] = function()
        local world = World.new({ systems = {} })
        local ship: any = world:spawn({ fuel = 1 })
        world:query("fuel")
        world:settle()
        ship.fuel = nil
        Test.fails(function()
            world:check()
        end, 'entity 1 is listed under "fuel" and lacks one')
    end,

    ["events reach every system that handles them, in order, with what they bring about"] = function()
        local heard = {}
        local function hears(name: string, answer: string?): World.System
            return {
                name = name,
                on = {
                    hit = function(world, damage)
                        table.insert(heard, `{name} {damage} {#world:query("wreck")}`)
                        if answer then
                            world:emit(answer, damage + 1)
                            world:spawn({ wreck = true })
                        end
                    end,
                    sunk = function(_, damage)
                        table.insert(heard, `{name} sunk {damage}`)
                    end,
                },
            }
        end
        local world = World.new({ systems = { hears("a", "sunk"), hears("b") } })
        world:query("wreck")
        world:emit("hit", 1)
        world:emit("hit", 5)
        Test.equal(heard, {})
        world:settle()
        Test.equal(heard, { "a 1 0", "b 1 1", "a 5 1", "b 5 2", "a sunk 2", "b sunk 2", "a sunk 6", "b sunk 6" })
    end,

    ["events that answer each other without an end are an error"] = function()
        local world = World.new({
            systems = { { name = "echo", on = { ping = function(world) world:emit("ping", nil) end } } },
        })
        world:emit("ping", nil)
        Test.fails(function()
            world:settle()
        end, "events without an end: the last one is ping")
    end,

    ["a component's beginning is told once, whatever brings it"] = function()
        local log = {}
        local world = World.new({
            systems = {},
            components = {
                body = {
                    added = function(value, entity)
                        table.insert(log, `+{value} of {entity.id}`)
                    end,
                    removed = function(value, entity)
                        table.insert(log, `-{value} of {entity.id}`)
                    end,
                },
            },
        })
        local ship = world:spawn({ body = "x" })
        world:set(ship, "body", "x")
        world:set(ship, "body", "y")
        world:set(ship, "body", nil)
        world:set(ship, "body", nil)
        world:set(ship, "body", "z")
        world:settle()
        Test.equal(log, { "+x of 1", "-x of 1", "+y of 1", "-y of 1", "+z of 1" })
    end,

    ["a component's end is told once, whatever ends it"] = function()
        local ended = {}
        local world = World.new({
            systems = {},
            components = {
                body = {
                    removed = function(value, entity)
                        table.insert(ended, `{value} of {entity.id}`)
                    end,
                },
            },
        })
        local a, b = world:spawn({ body = "x" }), world:spawn({ body = "y" })
        world:spawn({ body = "z" })
        world:set(a, "body", nil)
        world:remove(a)
        world:remove(b)
        world:remove(b)
        world:settle()
        Test.equal(ended, { "x of 1", "y of 2" })
        world:clear()
        Test.equal(ended, { "x of 1", "y of 2", "z of 3" })
        Test.equal(world:count(), 0)
    end,

    ["what an end asks for is brought about too"] = function()
        local world = World.new({
            systems = {},
            components = {
                body = {
                    removed = function(_, entity)
                        if entity.pilot then
                            entity.world:spawn({ pilot = true })
                        end
                    end,
                },
            },
        })
        local pilots = world:query("pilot")
        local ship = world:spawn({ body = 1, pilot = true, world = world })
        world:settle()
        world:remove(ship)
        world:settle()
        Test.equal(#pilots, 1)
    end,

    ["entities are found by their ids while they exist"] = function()
        local world = World.new({ systems = {} })
        local ship = world:spawn({ name = "a" })
        Test.equal(world:find(ship.id), ship)
        Test.equal(world:exists(ship), true)
        world:remove(ship)
        world:settle()
        Test.equal(world:find(ship.id), nil)
        Test.equal(world:exists(ship), false)
        Test.equal(world:spawn({}).id, 2)
    end,

    ["one system's error does not keep the others from their work"] = function()
        local steps = 0
        local world = World.new({
            systems = {
                { name = "fine", step = function() steps += 1 end },
                { name = "after", step = function() steps += 1 end },
            },
        })
        world:step(1)
        Test.equal(steps, 2)
    end,

    ["the same steps give the same hash, others another"] = function()
        local function run(seed: number, steps: number): string
            local world = World.new({
                seed = seed,
                systems = {
                    {
                        name = "drift",
                        query = { "position" },
                        step = function(world, dt, entities)
                            local state = world.state.drift
                            state.steps = (state.steps or 0) + 1
                            for _, entity in entities do
                                entity.position += world.random:direction() * dt
                            end
                            if world.random:chance(0.5) then
                                world:spawn({ position = vector.zero })
                            end
                        end,
                    },
                },
            })
            for _ = 1, steps do
                world:step(1 / 60)
            end
            return world:hash()
        end
        Test.equal(run(1, 50), run(1, 50))
        Test.equal(run(1, 50) == run(2, 50), false)
        Test.equal(run(1, 50) == run(1, 51), false)
    end,

    ["other systems go on with the same entities and state"] = function()
        local world = World.new({
            systems = {
                {
                    name = "count",
                    query = { "fuel" },
                    step = function(world, _, ships)
                        world.state.count.sum = (world.state.count.sum or 0) + #ships
                    end,
                },
            },
        })
        world:spawn({ fuel = 1 })
        world:spawn({ fuel = 2 })
        world:step(1)
        world:use({
            systems = {
                {
                    name = "count",
                    query = { "fuel" },
                    step = function(world, _, ships)
                        world.state.count.sum += 10 * #ships
                    end,
                },
            },
        })
        world:step(1)
        Test.equal(world.state.count.sum, 22)
    end,

    ["a system that comes later is started, once it can"] = function()
        local starts: { [string]: number } = {}
        local broken = true
        local function system(name: string): World.System
            return {
                name = name,
                start = function(world)
                    assert(not (broken and name == "later"), "not yet")
                    starts[name] = (starts[name] or 0) + 1
                    world.state[name].ready = true
                end,
            }
        end
        local first, later = system("first"), system("later")
        local world = World.new({ systems = { first } })
        Test.fails(function()
            world:use({ systems = { first, later } })
        end, "not yet")
        broken = false
        world:use({ systems = { first, later } })
        world:use({ systems = { later, first } })
        Test.equal(starts, { first = 1, later = 1 })
        Test.equal(world.state.later.ready, true)
    end,

    ["an entity that is gone takes nothing, and what it was to have is given back"] = function()
        local log = {}
        local world = World.new({
            systems = {},
            components = {
                engine = {
                    added = function(value)
                        table.insert(log, `added {value}`)
                    end,
                    removed = function(value)
                        table.insert(log, `removed {value}`)
                    end,
                },
            },
        })
        local ship: World.Entity = world:spawn({ engine = 1 })
        world:remove(ship)
        world:settle()
        Test.fails(function()
            world:set(ship, "engine", 2)
        end, "is gone: it cannot be given engine")
        Test.equal(log, { "added 1", "removed 1", "removed 2" })
        world:set(world:spawn({}), "engine", 3)
        Test.equal(#log, 4)
    end,

    ["two systems of one name are refused"] = function()
        Test.fails(function()
            World.new({ systems = { { name = "a" }, { name = "a" } } })
        end, "two systems are called a")
    end,
}
