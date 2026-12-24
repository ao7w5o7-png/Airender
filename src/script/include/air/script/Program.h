#pragma once

// A script program: an entry module whose functions the host calls, the state they work on, and hot reload under it.
//
//   -- main.luau
//   return {
//       start = function(seed: number) return { height = 10, speed = 0 } end, -- makes the state
//       step = function(state, dt: number) state.speed -= 9.81 * dt end,      -- gets it back at every call
//   }
//
//   script::Program program({.vm = {.api = &api}, .scripts = script::OpenFolder("scripts"), .watch = true});
//   program.Start(seed);
//   program.Call("step", dt);
//   program.Poll(); // once a frame: takes changed files over
//
// The program is code, the state is data, and only the host's hands hold both: when files change, the new functions go
// on with the state of the old ones.
//
// An error ends the call it is in, and the program goes on. A call that takes longer than VmDesc::callLimit ends the
// program: the next one would not come back either.

#include "air/core/TaskSystem.h"
#include "air/script/Jobs.h"
#include "air/script/Modules.h"

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace air::script
{

struct ProgramDesc
{
    VmDesc vm;
    std::shared_ptr<const Source> scripts;
    std::string entry = "main";
    bool watch = false;          // Poll looks for changed files
    TaskSystem* tasks = nullptr; // where it looks, compiles and runs jobs; null: TaskSystem::Current()
    // Services for the machines that run jobs (JobsDesc::prepare).
    std::function<void(Vm&)> prepareJobs;
};

class Program
{
public:
    explicit Program(const ProgramDesc& desc);
    ~Program();
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    // The machine, to provide services before Start.
    Vm& GetVm() { return *mVm; }
    Modules& GetModules() { return *mModules; }
    Jobs& GetJobs() { return *mJobs; }

    // Runs the entry module and its `start`, which returns the state. False: it failed (reported), and nothing runs. A
    // program that runs is stopped first.
    template <typename... Args> bool Start(const Args&... args)
    {
        Stop();
        if (!Load())
        {
            return false;
        }
        const Ref& start = Find("start");
        std::optional<Ref> state =
            start.IsValid() ? mVm->Evaluate<Ref>(start, args...) : mVm->Run("state", "return {}");
        return Begin(std::move(state));
    }
    // Calls `stop` and forgets the state.
    void Stop();
    // Starts math.random anew, here and in the jobs.
    void Seed(u32 seed);
    bool IsRunning() const { return mState.IsValid(); }

    bool Has(std::string_view callback) { return Find(callback).IsValid(); }
    // Calls a function of the entry module with the state and `args`. False: it failed (reported), or nothing runs. A
    // function the module does not have is no failure: nothing happens.
    template <typename... Args> bool Call(std::string_view callback, const Args&... args)
    {
        if (!IsRunning())
        {
            return false;
        }
        const Ref& function = Find(callback);
        return !function.IsValid() || EndWhenLate(mVm->Call(function, mState, args...));
    }
    template <typename Result, typename... Args>
    std::optional<Result> Evaluate(std::string_view callback, const Args&... args)
    {
        const Ref& function = Find(callback);
        if (!IsRunning() || !function.IsValid())
        {
            return std::nullopt;
        }
        std::optional<Result> result = mVm->Evaluate<Result>(function, mState, args...);
        return EndWhenLate(result.has_value()) ? std::move(result) : std::nullopt;
    }

    // A field of what the entry module returns that is data: `missing` when it has none. Empty: it cannot be read as
    // this type, or the module does not run (reported).
    template <typename T> std::optional<T> Read(std::string_view field, T missing = {})
    {
        if (!mModules->Get(mEntry).IsValid())
        {
            return std::nullopt;
        }
        const Ref& value = Find(field);
        return value.IsValid() ? mVm->Read<T>(value, field) : std::optional<T>(std::move(missing));
    }

    // Once a frame with ProgramDesc::watch: looks for changed files on a background task, a few times a second,
    // compiles them there and takes them over here. The result, when there was something to take over.
    std::optional<ReloadResult> Poll();
    // Looks, compiles and takes over at once.
    ReloadResult Reload();
    // How often other code has been taken over: an error reported before the last time is of code that is gone.
    u32 GetVersion() const { return mVersion; }

private:
    struct Watch;

    bool Load();
    bool Begin(std::optional<Ref> state);
    // After a call: whether it did what it should (`done`) in the time it has. The program ends when it took longer.
    bool EndWhenLate(bool done);
    const Ref& Find(std::string_view callback);
    ReloadResult Take();

    std::unique_ptr<Vm> mVm;
    std::unique_ptr<Modules> mModules;
    std::unique_ptr<Jobs> mJobs;
    std::string mEntry;
    std::vector<std::pair<std::string, Ref>> mCallbacks; // looked up so far, invalid where there is none
    Ref mState;

    std::shared_ptr<const Source> mSource;
    std::shared_ptr<Watch> mWatch; // the background task's while mLook runs
    TaskSystem& mTasks;
    TaskHandle mLook;
    std::chrono::steady_clock::time_point mLastLook;
    bool mWatching;
    u32 mVersion = 0;
};

} // namespace air::script
