--!strict

--[[
What takes time, written in the order it happens: a function that can wait.

    world.tasks:start(function(task)
        task:wait(2)
        world:emit("warning", nil)
        task:waitUntil(function() return door.open end)
        local way = task:run(findWay, { from = guard.place, to = door.place }, 0.25) -- a job, on another core
        world:emit("alarm", way)
    end)

Time is the simulation's. Tasks go on at the end of a step, those that are due earlier first, and those due together in
the order they were started. A task that belongs to an entity is stopped by whoever removes the entity: keep what `start`
returns. An error ends the task that met it, not the others.

A task runs the code it was started with to its end, also after a hot reload (the jobs it starts then run the new one):
use tasks for what is over soon, and components with a system for what lasts.
]]

export type Task = {
    -- Goes on after so many seconds.
    wait: (self: Task, seconds: number) -> (),
    -- Goes on at the first step at which `ready` returns true.
    waitUntil: (self: Task, ready: () -> boolean) -> (),
    -- Has a job (air.jobs) work on `input` and goes on with its result after so many seconds, at the next step without
    -- them. That moment is the same on every machine, and so the game is: a job that needs longer is waited for.
    run: <A, B>(self: Task, job: (A) -> B, input: A, seconds: number?) -> B,
    -- Ends the task where it waits, or where it waits next when it stops itself. A task that is over stays over.
    stop: (self: Task) -> (),
    isRunning: (self: Task) -> boolean,
}

-- What a task is inside.
type Running = {
    due: number, -- when it goes on
    order: number,
    wake: number, -- s it asked to wait, 0 or more
    ready: (() -> boolean)?, -- asked at every step until it says yes
    job: Job?, -- whose result it waits for
    thread: thread?, -- nil: over or stopped
}

type Fields = {
    _now: number,
    _order: number,
    _waiting: { Running }, -- a heap: the one due first is at its top
}

local TaskMethods = {}
TaskMethods.__index = TaskMethods

local Tasks = {}
Tasks.__index = Tasks
export type Tasks = typeof(setmetatable({} :: Fields, Tasks))

local function before(a: Running, b: Running): boolean
    return a.due < b.due or (a.due == b.due and a.order < b.order)
end

local function push(heap: { Running }, task: Running)
    local place = #heap + 1
    while place > 1 do
        local parent = place // 2
        if not before(task, heap[parent]) then
            break
        end
        heap[place] = heap[parent]
        place = parent
    end
    heap[place] = task
end

local function pop(heap: { Running }): Running
    local top = heap[1]
    local last = table.remove(heap) :: Running
    local count = #heap
    if count > 0 then
        local place = 1
        while true do
            local child = place * 2
            if child > count then
                break
            end
            if child < count and before(heap[child + 1], heap[child]) then
                child += 1
            end
            if not before(heap[child], last) then
                break
            end
            heap[place] = heap[child]
            place = child
        end
        heap[place] = last
    end
    return top
end

-- What waits is the function that runs: it must be the task's.
local function isOwn(task: Running)
    if task.thread and task.thread ~= coroutine.running() then
        error("a task waits in its own function, and not in another's", 3)
    end
end

function TaskMethods.wait(self: any, seconds: number)
    isOwn(self)
    if seconds ~= seconds then
        error("a task waits for a number of seconds, not for nan", 2)
    end
    self.wake = math.max(seconds, 0)
    coroutine.yield()
end

function TaskMethods.waitUntil(self: any, ready: () -> boolean)
    isOwn(self)
    self.ready = ready
    self.wake = 0
    coroutine.yield()
end

function TaskMethods.run(self: any, job: any, input: any, seconds: number?): any
    isOwn(self)
    if self.thread then -- one that was stopped ends here, and nobody would take the result
        self.job = air.jobs.start(job, input)
    end
    self:wait(seconds or 0)
    local started = self.job
    self.job = nil
    return air.jobs.finish(started)
end

function TaskMethods.stop(self: any)
    self.thread = nil
    if self.job then
        air.jobs.drop(self.job)
        self.job = nil
    end
end

function TaskMethods.isRunning(self: any): boolean
    return self.thread ~= nil
end

function Tasks.new(): Tasks
    return setmetatable({ _now = 0, _order = 0, _waiting = {} } :: Fields, Tasks)
end

-- Starts a function as a task: it runs for the first time at the end of the current step.
function Tasks.start(self: Tasks, body: (task: Task) -> ()): Task
    self._order += 1
    local task: any = setmetatable({ due = self._now, order = self._order, wake = 0 }, TaskMethods)
    task.thread = coroutine.create(function()
        body(task)
    end)
    push(self._waiting, task)
    return task
end

-- Calls a function once, after so many seconds.
function Tasks.after(self: Tasks, seconds: number, call: () -> ()): Task
    return self:start(function(task)
        task:wait(seconds)
        call()
    end)
end

function Tasks.count(self: Tasks): number
    local count = 0
    for _, task in self._waiting do
        if task.thread then
            count += 1
        end
    end
    return count
end

-- Goes on with a task, unless what it waits for is not so yet.
local function resume(task: Running)
    local ready = task.ready
    if ready then
        if not ready() then
            return
        end
        task.ready = nil
    end
    local thread = task.thread
    if not thread then
        return -- `ready` has stopped it
    end
    local ok, problem = coroutine.resume(thread)
    if not ok then
        error(`{problem}\n{debug.traceback(thread)}`, 0)
    elseif coroutine.status(thread) == "dead" then
        task.thread = nil
    end
end

-- Runs what is due at `now`. The world calls it at the end of every step.
function Tasks.run(self: Tasks, now: number)
    self._now = now
    local heap = self._waiting
    local again: { Running } = {} -- those that wait on: after this step
    while #heap > 0 and heap[1].due <= now do
        local task = pop(heap)
        if task.thread and not air.debug.guard("task", resume, task) then
            TaskMethods.stop(task)
        end
        if task.thread then
            task.due = now + task.wake
            table.insert(again, task)
        end
    end
    for _, task in again do
        push(heap, task)
    end
end

return Tasks
