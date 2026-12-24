#include "air/script/Jobs.h"

#include "Message.h"
#include "VmImpl.h"

#include "air/core/Assert.h"
#include "air/core/LockFree.h"
#include "air/core/Profiler.h"

#include <array>
#include <atomic>

namespace air::script
{

template <> struct Handle<JobId>
{
    static constexpr std::string_view kName = "Job";
    static constexpr std::string_view kAbout = "A job in the background (air.jobs.start).";
    static u64 Pack(JobId id) { return id.value; }
    static JobId Unpack(u64 bits) { return {bits}; }
};

// A machine of the pool with the code it was made from.
struct Jobs::Machine
{
    Machine(const JobsDesc& desc, std::shared_ptr<const Source> source, u64 codeVersion)
        : vm(Fill(desc.vm)), modules(vm, std::move(source)), version(codeVersion)
    {
        if (desc.prepare)
        {
            desc.prepare(vm);
        }
    }

    VmDesc Fill(VmDesc desc)
    {
        desc.onError = [this](const Error& problem) { error = problem; };
        return desc;
    }

    // Runs the function of a module on one encoded value and appends the encoded result. False: `error` says why.
    bool Run(const std::string& file, std::string_view input, u32 seed, std::string& output)
    {
        lua_State* lua = vm.GetState();
        vm.GetImpl().late = false;
        const Ref& job = modules.Get(file.substr(0, file.size() - std::string_view(".luau").size()));
        late = vm.WasLate(); // the module, where this is its first job here
        if (!job.IsValid())
        {
            return false;
        }
        vm.Seed(seed);
        lua_checkstack(lua, LUA_MINSTACK);
        vm.Push(lua, job);
        Decode(lua, input);
        const bool done = vm.GetImpl().Call(lua, 1, 1);
        late = late || vm.WasLate();
        if (!done)
        {
            error = vm.GetImpl().pending;
            return false;
        }
        const size_t before = output.size();
        try
        {
            Encode(lua, -1, output);
            lua_pop(lua, 1);
            return true;
        }
        catch (const Failure& failure)
        {
            output.resize(before);
            lua_settop(lua, 0);
            error = {std::format("{}: its result: {}", file, failure.what()), {}};
            return false;
        }
    }

    Error error;
    bool late = false; // the last Run went beyond the limit of a call, however it ended
    Vm vm;
    Modules modules;
    u64 version;
};

struct Jobs::Pool
{
    // More than the threads that can be at a job at once: a thread at a job takes up no other.
    static constexpr u32 kMachines = 512;
    static constexpr double kCollectMs = 0.1;

    explicit Pool(const JobsDesc& jobsDesc) : desc(jobsDesc) {}

    // The holder of an index is the one user of its machine.
    u32 Borrow(const std::shared_ptr<const Source>& source, u64 version)
    {
        const u32 index = free.Allocate();
        AIR_CHECK(index != IndexAllocator::kNone, "more script jobs at once than machines");
        std::unique_ptr<Machine>& machine = machines[index];
        if (!machine || machine->version != version)
        {
            AIR_PROFILE_SCOPE("Script.NewMachine");
            made.fetch_add(machine ? 0 : 1, std::memory_order_relaxed);
            machine.reset();
            machine = std::make_unique<Machine>(desc, source, version);
        }
        machine->vm.CollectGarbage(kCollectMs); // what its last jobs left, on the thread that uses it now
        return index;
    }

    JobsDesc desc;
    std::array<std::unique_ptr<Machine>, kMachines> machines;
    IndexAllocator free{kMachines};
    std::atomic<u32> made{0};

    // What the program runs now; its thread alone reads and changes these.
    std::shared_ptr<const Source> source;
    u64 version = 0;
};

struct Jobs::Work
{
    std::string file;
    std::string input;
    std::string output;
    Error error;
    bool ok = false;
    bool late = false; // Machine::late
};

namespace
{

// The call that waits for a job ends the program as the job's own would: else every step could wait for a job of the
// one before, each a little less than its own limit.
void TakeLateness(lua_State* lua, bool jobWasLate)
{
    bool& late = Vm::Of(lua).GetImpl().late;
    late = late || jobWasLate;
}

} // namespace

Jobs::Jobs(Modules& program, const JobsDesc& desc)
    : mProgram(program), mTasks(desc.tasks ? *desc.tasks : TaskSystem::Current()), mPool(std::make_shared<Pool>(desc)),
      mSeed(desc.vm.seed)
{
}

Jobs::~Jobs()
{
    for (const auto& [id, started] : mStarted)
    {
        started.task.Wait();
    }
    for (const TaskHandle& task : mDropped)
    {
        task.Wait();
    }
}

void Jobs::Renew()
{
    mPool->source.reset();
}

void Jobs::Seed(u32 seed)
{
    mSeed = seed;
    mCalls = 0;
}

// Numbers that have nothing to do with those of the job before, nor with those of the seed next to it.
u32 Jobs::SeedOf(u32 seed, u32 job)
{
    u64 mixed = (u64(seed) << 32 | job) + 0x9E3779B97F4A7C15ull;
    mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
    return u32(mixed >> 32);
}

u32 Jobs::GetMachineCount() const
{
    return mPool->made.load(std::memory_order_relaxed);
}

Jobs& Jobs::Of(lua_State* lua)
{
    Jobs* jobs = Vm::Of(lua).Find<Jobs>();
    if (!jobs)
    {
        Fail("jobs are started by the program, not by another job");
    }
    return *jobs;
}

std::string Jobs::FileOf(lua_State* lua, int index) const
{
    std::string file = lua_isfunction(lua, index) ? mProgram.FileOf(lua, index) : std::string();
    if (file.empty())
    {
        Fail("a job is the function that a module returns: `local job = require(\"./jobs/name\")`");
    }
    if (!mProgram.IsLoaded(file)) // the function is from before a reload
    {
        Fail("{} is no part of the program any more: nothing requires it", file);
    }
    if (mProgram.IsLoading()) // it would run the code from before, or not all of it
    {
        Fail("jobs run when the game does, not while its modules load");
    }
    if (!mPool->source)
    {
        mPool->source = mProgram.Snapshot();
        ++mPool->version;
    }
    return file;
}

// map(job, inputs): the results, in the order of the inputs.
int Jobs::Map(lua_State* lua)
{
    AIR_PROFILE_SCOPE("Script.Jobs.Map");
    luaL_checktype(lua, 2, LUA_TTABLE);
    // What a thread holds that takes part.
    struct Worker
    {
        u32 machine = IndexAllocator::kNone;
        bool late = false;
        std::string output;
    };
    // Where the result of an input lies.
    struct Result
    {
        u32 worker = 0;
        size_t begin = 0;
        size_t end = 0;
        std::unique_ptr<Error> error;
    };
    try
    {
        Jobs& jobs = Of(lua);
        const std::string file = jobs.FileOf(lua, 1);
        const u32 count = u32(lua_objlen(lua, 2));
        std::string& input = jobs.mInput;
        std::vector<size_t>& ends = jobs.mInputEnds;
        input.clear();
        ends.assign(1, 0);
        for (u32 i = 1; i <= count; ++i)
        {
            lua_rawgeti(lua, 2, int(i));
            Encode(lua, -1, input);
            lua_pop(lua, 1);
            ends.push_back(input.size());
        }
        Pool& pool = *jobs.mPool;
        const u32 seed = jobs.mSeed;
        const u32 firstCall = jobs.mCalls;
        jobs.mCalls += count;
        std::vector<Worker> workers;
        std::vector<Result> results(count);
        jobs.mTasks.ParallelForWithContext(
            count, workers,
            [&](Worker& worker, u32 i)
            {
                if (worker.machine == IndexAllocator::kNone)
                {
                    worker.machine = pool.Borrow(pool.source, pool.version);
                }
                Machine& machine = *pool.machines[worker.machine];
                Result& result = results[i];
                result.worker = u32(&worker - workers.data());
                result.begin = worker.output.size();
                const std::string_view value = std::string_view(input).substr(ends[i], ends[i + 1] - ends[i]);
                if (!machine.Run(file, value, SeedOf(seed, firstCall + i), worker.output))
                {
                    result.error = std::make_unique<Error>(machine.error);
                }
                worker.late = worker.late || machine.late;
                result.end = worker.output.size();
            },
            0);
        for (const Worker& worker : workers)
        {
            TakeLateness(lua, worker.late);
            if (worker.machine != IndexAllocator::kNone)
            {
                pool.free.Free(worker.machine);
            }
        }
        for (u32 i = 0; i < count; ++i)
        {
            if (const Error* error = results[i].error.get())
            {
                Fail("input {}: {}\n{}", i + 1, error->message, error->trace);
            }
        }
        lua_createtable(lua, int(count), 0);
        for (u32 i = 0; i < count; ++i)
        {
            const Result& result = results[i];
            const std::string& output = workers[result.worker].output;
            std::string_view value = std::string_view(output).substr(result.begin, result.end - result.begin);
            Decode(lua, value);
            lua_rawseti(lua, -2, int(i + 1));
        }
        return 1;
    }
    catch (const Failure& failure)
    {
        detail::PushFailure(lua, 0, failure);
    }
    detail::RaisePushed(lua);
}

int Jobs::Start(lua_State* lua)
{
    try
    {
        Jobs& jobs = Of(lua);
        const auto work = std::make_shared<Work>();
        work->file = jobs.FileOf(lua, 1);
        Encode(lua, 2, work->input);
        const TaskHandle task =
            jobs.mTasks.Launch("Script.Job",
                               [work, pool = jobs.mPool, source = jobs.mPool->source, version = jobs.mPool->version,
                                seed = SeedOf(jobs.mSeed, jobs.mCalls++)]
                               {
                                   const u32 index = pool->Borrow(source, version);
                                   Machine& machine = *pool->machines[index];
                                   work->ok = machine.Run(work->file, work->input, seed, work->output);
                                   work->error = machine.error;
                                   work->late = machine.late;
                                   pool->free.Free(index);
                               });
        const JobId id{jobs.mNext++};
        jobs.mStarted[id.value] = {work, task};
        Type<JobId>::Push(lua, id);
        return 1;
    }
    catch (const Failure& failure)
    {
        detail::PushFailure(lua, 0, failure);
    }
    detail::RaisePushed(lua);
}

int Jobs::Finish(lua_State* lua)
{
    try
    {
        Jobs& jobs = Of(lua);
        const auto found = jobs.mStarted.find(Type<JobId>::Read(lua, 1).value);
        if (found == jobs.mStarted.end())
        {
            Fail("this job was finished or dropped before");
        }
        const Started started = std::move(found->second);
        jobs.mStarted.erase(found);
        started.task.Wait(); // runs it here when no thread has begun it
        const Work& work = *started.work;
        TakeLateness(lua, work.late);
        if (!work.ok)
        {
            Fail("{}\n{}", work.error.message, work.error.trace);
        }
        std::string_view output = work.output;
        Decode(lua, output);
        return 1;
    }
    catch (const Failure& failure)
    {
        detail::PushFailure(lua, 1, failure);
    }
    detail::RaisePushed(lua);
}

void Jobs::Drop()
{
    std::erase_if(mDropped, [](const TaskHandle& task) { return task.IsCompleted(); });
    for (auto& [id, started] : mStarted)
    {
        mDropped.push_back(std::move(started.task));
    }
    mStarted.clear();
}

void Jobs::DropOne(Jobs& jobs, JobId id)
{
    std::erase_if(jobs.mDropped, [](const TaskHandle& task) { return task.IsCompleted(); });
    const auto found = jobs.mStarted.find(id.value);
    if (found != jobs.mStarted.end())
    {
        jobs.mDropped.push_back(std::move(found->second.task));
        jobs.mStarted.erase(found);
    }
}

void Jobs::AddModule(Api& api)
{
    detail::Describe<JobId>(api);
    api.Module("air.jobs", "Script functions on many threads: a job is a module that returns a function from data to "
                           "data. What it takes and returns is copied, and it sees nothing else of the game.")
        .Raw("map", "<A, B>(job: (A) -> B, inputs: { A }) -> { B }",
             "Calls the job for every input, on all cores, and gives the results in the order of the inputs. Worth it "
             "from some microseconds of work for each. An error in one is an error here.",
             Map)
        .Raw("start", "<A, B>(job: (A) -> B, input: A) -> Job",
             "Starts the job in the background. In a task of @air/world, `task:run(job, input, seconds)` does this "
             "and goes on with the result.",
             Start)
        .Raw("finish", "(job: Job) -> any",
             "The result of a job that was started, once: waits for it where it is not done.", Finish)
        .Function<&Jobs::DropOne>("drop", "job", "Forgets a job whose result nobody wants any more. Nothing waits.");
}

} // namespace air::script
