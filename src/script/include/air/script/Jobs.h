#pragma once

// Script functions on many threads.
//
// A machine runs on one thread at a time, so what goes to other threads runs on machines of its own. A job is a module
// that returns a function from data to data:
//
//   -- jobs/score.luau
//   return function(enemy: Enemy): number ... end
//
//   -- in the program
//   local score = require("./jobs/score")
//   local scores = air.jobs.map(score, enemies)   -- now, on every core: one result for each
//   local running = air.jobs.start(score, enemy)  -- in the background; `finish` gives the result
//
// Each thread that takes part borrows a machine from a pool, made from the very code the program runs. What a job is
// given and what it returns is copied: numbers, strings, vectors, handles, buffers and tables of these. Nothing is
// shared, so there is nothing to lock; and a job sees no world, only what it is handed.
//
// The results do not depend on the threads: `map` keeps the order of its inputs, `finish` waits for a job that is not
// done (nothing tells whether one is: that would depend on the machine), and math.random starts anew in every call,
// from the program's seed and the job's number. A job must not keep anything from one call for the next: which machine
// it runs on changes. Jobs run when the program does, not while its modules load, and always the code of now: a
// function from before a hot reload still names its module.

#include "air/core/TaskSystem.h"
#include "air/script/Modules.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace air::script
{

struct JobsDesc
{
    VmDesc vm;                   // of every machine of the pool
    TaskSystem* tasks = nullptr; // null: TaskSystem::Current()
    // Gives a new machine services that may be used from its thread while the program runs.
    std::function<void(Vm&)> prepare;
};

struct JobId
{
    u64 value = 0;
};

class Jobs
{
public:
    // `program`: the modules whose functions become jobs. It must outlive this, and its thread alone calls this.
    Jobs(Modules& program, const JobsDesc& desc);
    ~Jobs(); // waits for the jobs that run
    Jobs(const Jobs&) = delete;
    Jobs& operator=(const Jobs&) = delete;

    // The program's code has changed: jobs started from now on run the new one.
    void Renew();
    // Starts the random numbers of the jobs anew.
    void Seed(u32 seed);
    // Forgets every job in the background, as its program does when it stops.
    void Drop();
    u32 GetMachineCount() const; // made so far

    // air.jobs: for machines whose host provides a Jobs.
    static void AddModule(Api& api);

private:
    struct Machine;
    struct Pool;
    struct Work;
    struct Started
    {
        std::shared_ptr<Work> work; // the task's until that is done
        TaskHandle task;
    };

    static Jobs& Of(lua_State* lua); // the machine's; fails where it has none
    static int Map(lua_State* lua);
    static int Start(lua_State* lua);
    static int Finish(lua_State* lua);
    static void DropOne(Jobs& jobs, JobId id);
    // The module whose value is the function at an index of the stack.
    std::string FileOf(lua_State* lua, int index) const;
    static u32 SeedOf(u32 seed, u32 job);

    Modules& mProgram;
    TaskSystem& mTasks;
    std::shared_ptr<Pool> mPool; // jobs in the background hold it too
    std::map<u64, Started> mStarted;
    std::vector<TaskHandle> mDropped; // whose results nobody wants
    u64 mNext = 1;
    u32 mSeed;
    u32 mCalls = 0; // since then

    // Of the last Map, kept for their memory.
    std::string mInput;
    std::vector<size_t> mInputEnds;
};

} // namespace air::script
