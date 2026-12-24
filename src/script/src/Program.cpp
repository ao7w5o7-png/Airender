#include "air/script/Program.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <format>

namespace air::script
{

namespace
{

constexpr std::chrono::milliseconds kLookInterval{250};

} // namespace

// The files as the program knows them, and the changes ready to be taken over.
struct Program::Watch
{
    std::vector<SourceFile> known;  // whose code runs, or failed to
    std::vector<SourceFile> seen;   // at the last look: editors write a file in several steps
    std::vector<std::string> stale; // changed files whose code was refused: part of every later attempt
    PreparedFiles prepared;
    bool ready = false;

    // `settle`: takes changes only once two looks in a row saw the same.
    void Look(const Source& source, bool settle)
    {
        std::vector<SourceFile> files = source.List();
        if (files == known || (settle && files != seen))
        {
            seen = std::move(files);
            return;
        }
        std::vector<std::string> changed = stale;
        const auto differs = [&](const std::vector<SourceFile>& from, const std::vector<SourceFile>& to)
        {
            for (const SourceFile& file : from)
            {
                const auto other =
                    std::lower_bound(to.begin(), to.end(), file,
                                     [](const SourceFile& a, const SourceFile& b) { return a.name < b.name; });
                if (other == to.end() || !(*other == file))
                {
                    changed.push_back(file.name);
                }
            }
        };
        differs(files, known);
        differs(known, files);
        std::sort(changed.begin(), changed.end());
        changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
        prepared = Modules::Prepare(source, changed);
        known = std::move(files);
        seen = known;
        ready = true;
    }
};

Program::Program(const ProgramDesc& desc)
    : mVm(std::make_unique<Vm>(desc.vm)), mEntry(desc.entry), mSource(desc.scripts), mWatch(std::make_shared<Watch>()),
      mTasks(desc.tasks ? *desc.tasks : TaskSystem::Current()), mWatching(desc.watch)
{
    AIR_CHECK(mSource, "a script program needs its scripts");
    mModules = std::make_unique<Modules>(*mVm, mSource);
    mJobs = std::make_unique<Jobs>(*mModules, JobsDesc{.vm = desc.vm, .tasks = &mTasks, .prepare = desc.prepareJobs});
    mVm->Provide<Jobs>(mJobs.get());
    mWatch->known = mSource->List();
}

Program::~Program()
{
    if (mLook.IsValid())
    {
        mLook.Wait();
    }
    mState.Reset();
    mCallbacks.clear();
}

bool Program::Load()
{
    mCallbacks.clear();
    return mModules->Get(mEntry).IsValid();
}

bool Program::Begin(std::optional<Ref> state)
{
    if (state && EndWhenLate(true)) // else it failed, and that has been reported
    {
        mState = std::move(*state);
        if (!IsRunning())
        {
            mVm->Report({mEntry + ".luau: `start` returned nothing: what it returns is the state that every other "
                                  "function is given",
                         {}});
        }
    }
    if (!IsRunning())
    {
        mJobs->Drop();
    }
    return IsRunning();
}

bool Program::EndWhenLate(bool done)
{
    if (!mVm->WasLate())
    {
        return done;
    }
    mVm->Report(
        {std::format("{}.luau: the program ends: a call took longer than {:g} s", mEntry, mVm->GetDesc().callLimit),
         {}});
    mJobs->Drop();
    mState.Reset();
    return false;
}

void Program::Stop()
{
    if (IsRunning())
    {
        Call("stop");
        mJobs->Drop();
        mState.Reset();
    }
}

void Program::Seed(u32 seed)
{
    mVm->Seed(seed);
    mJobs->Seed(seed);
}

const Ref& Program::Find(std::string_view callback)
{
    for (const auto& [name, function] : mCallbacks)
    {
        if (name == callback)
        {
            return function;
        }
    }
    const Ref& entry = mModules->Get(mEntry);
    return mCallbacks.emplace_back(std::string(callback), entry.IsValid() ? mVm->GetField(entry, callback) : Ref())
        .second;
}

std::optional<ReloadResult> Program::Poll()
{
    if (!mWatching)
    {
        return std::nullopt;
    }
    if (mLook.IsValid())
    {
        if (!mLook.IsCompleted())
        {
            return std::nullopt;
        }
        mLook = {};
        if (mWatch->ready)
        {
            return Take();
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - mLastLook >= kLookInterval)
    {
        mLastLook = now;
        mLook = mTasks.Launch(
            "Script.Watch", [watch = mWatch, source = mSource] { watch->Look(*source, true); }, {},
            TaskPriority::Background);
    }
    return std::nullopt;
}

ReloadResult Program::Reload()
{
    if (mLook.IsValid())
    {
        mLook.Wait();
        mLook = {};
    }
    if (!mWatch->ready)
    {
        mWatch->Look(*mSource, false);
    }
    return mWatch->ready ? Take() : ReloadResult{.ok = true, .changed = {}, .ran = {}, .error = {}};
}

ReloadResult Program::Take()
{
    mWatch->ready = false;
    ReloadResult result = mModules->Reload(std::exchange(mWatch->prepared, {}));
    if (!result.ok)
    {
        mWatch->stale = result.changed;
        return result;
    }
    mWatch->stale.clear();
    if (!result.ran.empty())
    {
        ++mVersion;
        mCallbacks.clear();
        mJobs->Renew();
        if (IsRunning())
        {
            Call("reloaded");
        }
    }
    return result;
}

} // namespace air::script
