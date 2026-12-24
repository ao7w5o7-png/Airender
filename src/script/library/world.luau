--!strict
--!native

--[[
The state of a game and the systems that move it on.

    local World = require("@air/world")

    local world = World.new({ systems = { require("./systems/fuel") }, seed = 1 })
    local ship = world:spawn({ fuel = 100, burning = true })
    world:step(1 / 60)

An entity is a table of components: plain data under a name. A system names the components it works on and gets every
entity that has them all, in a list that does not change while it runs:

    -- systems/fuel.luau
    return {
        name = "fuel",
        query = { "fuel", "burning" },
        step = function(world: World.World, dt: number, ships: { Ship })
            for _, ship in ships do
                ship.fuel -= dt
                if ship.fuel <= 0 then
                    world:set(ship, "burning", nil)
                    world:emit("emptied", ship)
                end
            end
        end,
        on = {
            refuelled = function(world: World.World, ship: Ship) ship.fuel = 100 end,
        },
    }

 -  A component that is there is read and written as a field. One that comes or goes is set by `world:set`: the lists
    follow. Writing a new field of an entity by hand is an error.
 -  Entities spawned, changed or removed and events emitted while a system runs take effect when it is done, in the
    order they were made. So a system never sees half of another's work.
 -  Systems hold no state of their own, or a hot reload would lose it: what one keeps goes into `world.state`.
 -  The same steps from the same seed give the same world (`world:hash()`).
]]

local Tasks = require("./tasks")
local Random = require("./random")

-- A game says what its entities carry, `type Ship = World.Entity & { fuel: number }`, and a misspelt field is found.
export type Entity = { id: number }

export type Handler = (world: World, event: any) -> ()

export type System = {
    name: string,
    query: { string }?, -- components; the entities that have them all are what `step` and `frame` get
    start: ((world: World) -> ())?, -- once: when the world is made, or when a hot reload brings the system
    step: ((world: World, dt: number, entities: { any }) -> ())?, -- at every fixed step
    frame: ((world: World, dt: number, entities: { any }, alpha: number) -> ())?, -- at every picture, between two steps
    on: { [string]: Handler }?, -- events by name
}

-- What a component needs that stands for more than data (@air/components has the engine's).
export type Component = {
    added: ((value: any, entity: any) -> ())?, -- an entity is spawned with it, or is given it
    removed: ((value: any, entity: any) -> ())?, -- the entity goes, or the component is taken away or replaced
}

export type Setup = {
    systems: { System },
    components: { [string]: Component }?,
    seed: number?,
}

type Query = {
    key: string,
    names: { string },
    entities: { Entity },
    places: { [number]: number }, -- of an entity in the list, by its id
}

type Event = { name: string, value: any }

-- A system with the list of its query, looked up once.
type Running = { system: System, entities: { Entity } }

type Fields = {
    time: number, -- s of simulation
    steps: number,
    state: { [string]: any }, -- what systems keep, a table each under the system's name
    random: Random.Random,
    tasks: Tasks.Tasks,

    _systems: { Running },
    _started: { [string]: boolean }, -- systems by name
    _components: { [string]: Component },
    _entities: { [number]: Entity },
    _count: number,
    _nextId: number,
    _queries: { Query },
    _byName: { [string]: { Query } },
    _joined: { Entity },
    _changed: { Entity },
    _removed: { Entity },
    _events: { Event },
}

local World = {}
World.__index = World
export type World = typeof(setmetatable({} :: Fields, World))

-- Events that answer events without an end are a mistake in the rules, not a long step.
local kMostEvents = 100_000
local kNone = table.freeze({} :: { Entity })

local entityMeta = table.freeze({
    __newindex = function(entity: Entity, name: string)
        error(`entity {entity.id} has no {name}: give it one with world:set(entity, "{name}", value)`, 2)
    end,
    __tostring = function(entity: Entity): string
        return `entity {entity.id}`
    end,
})

local function hasAll(entity: Entity, names: { string }): boolean
    for _, name in names do
        if (entity :: any)[name] == nil then
            return false
        end
    end
    return true
end

local function join(query: Query, entity: Entity)
    if query.places[entity.id] == nil then
        table.insert(query.entities, entity)
        query.places[entity.id] = #query.entities
    end
end

-- The last entity takes the place of the one that leaves.
local function leave(query: Query, entity: Entity)
    local place = query.places[entity.id]
    if place then
        local entities = query.entities
        local last = entities[#entities]
        entities[place] = last
        query.places[last.id] = place
        entities[#entities] = nil
        query.places[entity.id] = nil
    end
end

function World.new(setup: Setup): World
    local self = setmetatable({
        time = 0,
        steps = 0,
        state = {},
        random = Random.new(setup.seed or 1),
        tasks = Tasks.new(),
        _systems = {},
        _started = {},
        _components = {},
        _entities = {},
        _count = 0,
        _nextId = 1,
        _queries = {},
        _byName = {},
        _joined = {},
        _changed = {},
        _removed = {},
        _events = {},
    } :: Fields, World)
    self:use(setup)
    return self
end

-- Takes other systems and components for the same state: what a hot reload does. Systems that were not there before start.
function World.use(self: World, setup: Setup)
    local names = {}
    local systems: { Running } = {}
    for _, system in setup.systems do
        if names[system.name] then
            error(`two systems are called {system.name}`, 2)
        end
        names[system.name] = true
        self.state[system.name] = self.state[system.name] or {}
        table.insert(systems, { system = system, entities = if system.query then self:_query(system.query) else kNone })
    end
    self._systems = systems
    self._components = setup.components or {}
    for _, running in systems do
        local system = running.system
        if not self._started[system.name] then
            if system.start then
                system.start(self) -- where this fails, the next reload tries again
            end
            self._started[system.name] = true
            self:settle()
        end
    end
end

-- The entities that have all of these components, in a list that is kept up to date: ask once, or at every use.
function World.query(self: World, ...: string): { any }
    return self:_query({ ... })
end

function World._query(self: World, names: { string }): { Entity }
    local key = table.concat(names, " ")
    for _, query in self._queries do
        if query.key == key then
            return query.entities
        end
    end
    local query: Query = { key = key, names = names, entities = {}, places = {} }
    table.insert(self._queries, query)
    for _, name in names do
        local list = self._byName[name] or {}
        self._byName[name] = list
        table.insert(list, query)
    end
    -- In the order of their making, whatever order the table holds them in.
    local ids = {}
    for id, entity in self._entities do
        if hasAll(entity, names) then
            table.insert(ids, id)
        end
    end
    table.sort(ids)
    for _, id in ids do
        join(query, self._entities[id])
    end
    return query.entities
end

-- Makes an entity of these components and returns it. The table becomes the entity.
function World.spawn<T>(self: World, components: T): T & Entity
    local entity = components :: any
    entity.id = self._nextId
    self._nextId += 1
    setmetatable(entity :: any, entityMeta) -- cast again, or the checker retypes the local
    self._entities[entity.id] = entity
    self._count += 1
    table.insert(self._joined, entity)
    for name in self._components do
        self:_tell("added", name, entity[name], entity)
    end
    return entity
end

-- Gives an entity a component, or takes it away with nil. Changing plain data it has needs only the field. An entity that
-- is gone takes nothing: whoever kept one asks `exists` first.
function World.set(self: World, entity: Entity, name: string, value: any)
    if self._entities[entity.id] ~= entity then
        self:_tell("removed", name, value, entity) -- what it was to have goes too
        error(`{entity} is gone: it cannot be given {name}`, 2)
    end
    local old = (entity :: any)[name]
    if old == value then
        return
    end
    self:_tell("removed", name, old, entity)
    rawset(entity :: any, name, value)
    self:_tell("added", name, value, entity)
    if (old == nil) ~= (value == nil) then
        table.insert(self._changed, entity)
    end
end

-- Takes an entity out of the world when the running system is done.
function World.remove(self: World, entity: Entity)
    if self._entities[entity.id] == entity then
        table.insert(self._removed, entity)
    end
end

function World.exists(self: World, entity: Entity): boolean
    return self._entities[entity.id] == entity
end

-- The entity of an id: what an event or a saved game holds in place of the entity.
function World.find(self: World, id: number): any
    return self._entities[id]
end

function World.count(self: World): number
    return self._count
end

-- Tells every system that handles `name`, when the running one is done.
function World.emit(self: World, name: string, value: any)
    table.insert(self._events, { name = name, value = value })
end

-- One fixed step: every system in the order of the list, then the tasks that are due.
function World.step(self: World, dt: number)
    self.steps += 1
    self.time += dt
    self:settle()
    for _, running in self._systems do
        local step = running.system.step
        if step then
            air.debug.guard(running.system.name, step, self, dt, running.entities)
            self:settle()
        end
    end
    self.tasks:run(self.time)
    self:settle()
end

-- One picture, `alpha` of the way from the last step to the next.
function World.frame(self: World, dt: number, alpha: number)
    for _, running in self._systems do
        local frame = running.system.frame
        if frame then
            air.debug.guard(running.system.name, frame, self, dt, running.entities, alpha)
        end
    end
    self:settle()
end

-- Brings about what was asked for: spawned, changed and removed entities, then the events, each followed by what its
-- handlers ask for.
function World.settle(self: World)
    self:_apply()
    local handled = 0
    while #self._events > 0 do
        local events = self._events
        self._events = {}
        for _, event in events do
            handled += 1
            if handled > kMostEvents then
                self._events = {}
                error(`events without an end: the last one is {event.name}`)
            end
            for _, running in self._systems do
                local on = running.system.on
                local handler = on and on[event.name]
                if handler then
                    air.debug.guard(running.system.name, handler, self, event.value)
                    self:_apply()
                end
            end
        end
    end
end

function World._apply(self: World)
    while #self._joined + #self._changed + #self._removed > 0 do
        local joined, changed, removed = self._joined, self._changed, self._removed
        if #joined > 0 then
            self._joined = {}
            for _, entity in joined do
                for _, query in self._queries do
                    if hasAll(entity, query.names) then
                        join(query, entity)
                    end
                end
            end
        end
        if #changed > 0 then
            self._changed = {}
            for _, entity in changed do
                if self._entities[entity.id] == entity then
                    for _, query in self._queries do
                        if hasAll(entity, query.names) then
                            join(query, entity)
                        else
                            leave(query, entity)
                        end
                    end
                end
            end
        end
        if #removed > 0 then
            self._removed = {}
            for _, entity in removed do
                if self._entities[entity.id] == entity then
                    self:_drop(entity)
                end
            end
        end
    end
end

function World._drop(self: World, entity: Entity)
    self._entities[entity.id] = nil
    self._count -= 1
    for _, query in self._queries do
        leave(query, entity)
    end
    for name in self._components do
        self:_tell("removed", name, (entity :: any)[name], entity)
    end
end

function World._tell(self: World, what: "added" | "removed", name: string, value: any, entity: Entity)
    local component = self._components[name]
    if component and value ~= nil then
        local handler = if what == "added" then component.added else component.removed
        if handler then
            air.debug.guard(name, handler, value, entity)
        end
    end
end

-- Removes every entity: what the engine holds for them is given back.
function World.clear(self: World)
    local ids = {}
    for id in self._entities do
        table.insert(ids, id)
    end
    table.sort(ids)
    for _, id in ids do
        self:remove(self._entities[id])
    end
    self:_apply()
end

-- What two runs have in common when they are at the same point: the entities' data and what systems keep.
function World.hash(self: World): string
    return air.debug.hash({
        entities = self._entities,
        state = self.state,
        time = self.time,
        random = self.random:save(),
    })
end

-- For tests: an error where an entity's fields and the lists do not agree, which a component set to nil by hand leaves.
function World.check(self: World)
    for _, query in self._queries do
        for _, entity in query.entities do
            if not hasAll(entity, query.names) then
                error(`{entity} is listed under "{query.key}" and lacks one: take components away with world:set`, 2)
            end
        end
    end
end

return World
