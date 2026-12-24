--!strict

local Tasks = require("@air/tasks")
local Test = require("@air/test")
local square = require("./jobs/square")

return {
    ["a task waits in simulation time"] = function()
        local tasks = Tasks.new()
        local log = {}
        tasks:start(function(task)
            table.insert(log, "start")
            task:wait(1)
            table.insert(log, "one")
            task:wait(0.5)
            table.insert(log, "end")
        end)
        Test.equal(log, {})
        tasks:run(0)
        Test.equal(log, { "start" })
        tasks:run(0.9)
        Test.equal(#log, 1)
        tasks:run(1)
        Test.equal(log, { "start", "one" })
        tasks:run(1.5)
        Test.equal(log, { "start", "one", "end" })
        Test.equal(tasks:count(), 0)
    end,

    ["tasks due first run first, and those due together in the order of their start"] = function()
        local tasks = Tasks.new()
        local log = ""
        for i, seconds in { 3, 1, 2, 1, 3 } do
            tasks:after(seconds, function()
                log ..= `{i} `
            end)
        end
        tasks:run(0)
        tasks:run(10)
        Test.equal(log, "2 4 3 1 5 ")
    end,

    ["a task waits until something is so"] = function()
        local tasks = Tasks.new()
        local open, passed = false, 0
        tasks:start(function(task)
            task:waitUntil(function()
                return open
            end)
            passed += 1
        end)
        for step = 1, 5 do
            tasks:run(step)
        end
        Test.equal(passed, 0)
        open = true
        tasks:run(6)
        Test.equal(passed, 1)
    end,

    ["a task goes on with the result of a job, at its time and not before"] = function()
        local tasks = Tasks.new()
        local log = {}
        tasks:start(function(task)
            table.insert(log, task:run(square, 7, 0.5))
            table.insert(log, task:run(square, 8))
        end)
        tasks:run(0)
        tasks:run(0.4)
        Test.equal(log, {})
        tasks:run(0.5)
        Test.equal(log, { 49 })
        tasks:run(0.6)
        Test.equal(log, { 49, 64 })
        Test.equal(tasks:count(), 0)
    end,

    ["a stopped task has its job forgotten"] = function()
        local tasks = Tasks.new()
        local task = tasks:start(function(task)
            task:run(square, 7, 1)
        end)
        tasks:run(0)
        local job = (task :: any).job
        Test.equal(typeof(job), "Job")
        task:stop()
        Test.fails(function()
            air.jobs.finish(job)
        end, "finished or dropped")
        tasks:run(2)
        Test.equal(task:isRunning(), false)
    end,

    ["a task that stops itself ends where it waits next"] = function()
        local tasks = Tasks.new()
        local log: { any } = {}
        local ways: { (task: Tasks.Task) -> () } = {
            function(task)
                task:wait(0)
            end,
            function(task)
                task:run(square, 7)
            end,
            function(task)
                task:waitUntil(function()
                    return true
                end)
            end,
        }
        for i, way in ways do
            local task = tasks:start(function(task)
                task:stop()
                table.insert(log, i)
                way(task)
                table.insert(log, "went on")
            end)
            tasks:run(i)
            Test.equal((task :: any).job, nil)
        end
        tasks:run(10)
        Test.equal(log, { 1, 2, 3 })
        Test.equal(tasks:count(), 0)
    end,

    ["a condition may stop the task that waits for it"] = function()
        local tasks = Tasks.new()
        local ran = 0
        for _, answer in { true, false } do
            tasks:start(function(task)
                task:waitUntil(function()
                    task:stop()
                    return answer
                end)
                ran += 1
            end)
        end
        for step = 1, 3 do
            tasks:run(step)
        end
        Test.equal(ran, 0)
        Test.equal(tasks:count(), 0)
    end,

    ["a task waits for a number of seconds, and in its own function"] = function()
        local tasks = Tasks.new()
        local ended = false
        local other = tasks:after(5, function() end)
        tasks:start(function(task)
            Test.fails(function()
                task:wait(0 / 0)
            end, "not for nan")
            Test.fails(function()
                other:wait(1)
            end, "in its own function")
            Test.fails(function()
                other:waitUntil(function()
                    return true
                end)
            end, "in its own function")
            task:wait(-1) -- no time at all
            ended = true
        end)
        tasks:run(0)
        tasks:run(0.1)
        Test.equal(ended, true)
        tasks:run(4.9)
        Test.equal(other:isRunning(), true)
        tasks:run(5)
        Test.equal(other:isRunning(), false)
    end,

    ["a stopped task does not go on"] = function()
        local tasks = Tasks.new()
        local ran = false
        local task = tasks:after(1, function()
            ran = true
        end)
        tasks:run(0)
        Test.equal(task:isRunning(), true)
        task:stop()
        Test.equal(task:isRunning(), false)
        Test.equal(tasks:count(), 0)
        tasks:run(2)
        Test.equal(ran, false)
    end,

    ["a task that starts and stops others while it runs"] = function()
        local tasks = Tasks.new()
        local log = {}
        local late = tasks:after(1, function()
            table.insert(log, "late")
        end)
        tasks:start(function(task)
            task:wait(1)
            late:stop()
            tasks:start(function()
                table.insert(log, "new")
            end)
        end)
        tasks:run(0)
        tasks:run(0.5)
        tasks:run(1)
        tasks:run(2)
        -- Both were due at 1, and the one started first ran first.
        Test.equal(log, { "late", "new" })
    end,

    ["many tasks keep their order"] = function()
        local tasks = Tasks.new()
        local last, count = 0, 0
        for i = 1, 1000 do
            local due = (i * 7919) % 101
            tasks:after(due, function()
                assert(due >= last)
                last = due
                count += 1
            end)
        end
        for now = 0, 101 do
            tasks:run(now)
        end
        Test.equal(count, 1000)
    end,
}
