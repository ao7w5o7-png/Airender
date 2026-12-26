#include "air/gameplay/Session.h"

#include "Modules.h"

#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/core/TaskSystem.h"
#include "air/gameplay/Bind.h"

#include <algorithm>
#include <chrono>
#include <optional>

// The files of library/ (src/gameplay/CMakeLists.txt).
namespace air::embedded
{
std::string_view GameplayLibrary(size_t index, std::string_view& name);
}

namespace air::gameplay
{

namespace
{

using Clock = std::chrono::steady_clock;

// Of the scripts' garbage a picture, collected while no step waits for it.
constexpr double kCollectMs = 0.5;

double Milliseconds(Clock::time_point from, Clock::time_point to)
{
    return std::chrono::duration<double, std::milli>(to - from).count();
}

// What a script's `start` is given.
struct Options
{
    u32 seed = 1;
};

script::ProgramDesc ProgramOf(const SessionDesc& desc)
{
    return {.vm = {.api = desc.api ? desc.api : &GetApi(),
                   .native = desc.native,
                   .callLimit = desc.callLimit,
                   .seed = desc.seed,
                   .onError = desc.onError},
            .scripts = desc.scripts,
            .watch = desc.watch,
            .tasks = desc.tasks};
}

} // namespace

} // namespace air::gameplay

template <> struct air::script::Record<air::gameplay::Options>
{
    static constexpr std::string_view kName = "StartOptions";
    static constexpr std::string_view kAbout = "What a game is started with.";
    static constexpr auto kFields =
        std::tuple(Required("seed", &air::gameplay::Options::seed, "Of the world's random numbers."));
};

namespace air::gameplay
{

void AddModules(script::Api& api)
{
    script::AddCoreModules(api);
    AddPhysicsModules(api);
    AddStageModules(api);
    AddTestingModule(api);
    api.Declare<Options>();
    api.AddLibrary(&embedded::GameplayLibrary);
}

const script::Api& GetApi()
{
    static script::Api api;
    static const bool filled = [] { return AddModules(api), true; }();
    (void)filled;
    return api;
}

Session::Session(const SessionDesc& desc)
    : mDesc(desc), mServices({.assets = desc.assets,
                              .level = desc.level,
                              .physics = desc.physics,
                              .tasks = desc.tasks,
                              .mixer = desc.mixer}),
      mProgram(ProgramOf(desc))
{
}

Session::~Session()
{
    Stop();
}

std::optional<StageSetup> Session::ReadSetup()
{
    std::optional<StageSetup> scene = mProgram.Read<StageSetup>("scene");
    const std::string fault = scene ? Services::FindFault(*scene) : std::string();
    if (!fault.empty())
    {
        mProgram.GetVm().Report({fault, {}});
        return std::nullopt;
    }
    return scene;
}

std::optional<Controls> Session::ReadControls()
{
    std::optional<Controls> controls = mProgram.Read<Controls>("controls");
    const std::string fault = controls ? Services::FindFault(*controls) : std::string();
    if (!fault.empty())
    {
        mProgram.GetVm().Report({fault, {}});
        return std::nullopt;
    }
    return controls;
}

bool Session::Start()
{
    Stop();
    const std::optional<StageSetup> scene = ReadSetup();
    const std::optional<Controls> controls = scene ? ReadControls() : std::nullopt;
    if (!scene || !controls)
    {
        return false;
    }
    mControls = *controls;
    mDue = 0.0;
    mSteps = 0;
    if (std::string fault = mServices.Reset(*scene, mControls, mProgram.GetVm()); !fault.empty())
    {
        mProgram.GetVm().Report({std::move(fault), {}});
        return false;
    }
    mProgram.Seed(mDesc.seed);
    if (mDesc.prepare)
    {
        mDesc.prepare(*this);
    }
    return mProgram.Start(Options{mDesc.seed});
}

void Session::Stop()
{
    mProgram.Stop();
    mServices.GetSounds().StopAll();
}

void Session::Unload()
{
    Stop();
    mServices.Clear(mProgram.GetVm());
}

void Session::Step(const Actions& actions)
{
    if (IsRunning())
    {
        mServices.GetInput().Step(actions);
        RunStep();
    }
}

void Session::RunStep()
{
    AIR_PROFILE_SCOPE("Game.Step");
    const Clock::time_point start = Clock::now();
    mServices.BeginStep();
    mProgram.Call("step", kStep);
    const Clock::time_point stepped = Clock::now();
    const std::vector<Touch>& touches = mServices.EndStep();
    const Clock::time_point moved = Clock::now();
    if (!touches.empty())
    {
        mProgram.Call("touches", touches);
    }
    ++mSteps;
    mStats.physicsMs = Milliseconds(stepped, moved);
    mStats.scriptMs = Milliseconds(start, stepped) + Milliseconds(moved, Clock::now());
}

void Session::Poll()
{
    std::optional<script::ReloadResult> result = mProgram.Poll();
    if (!result)
    {
        return;
    }
    mReload = std::move(result);
    ++mReloads;
    if (mReload->ok && !mReload->ran.empty())
    {
        if (std::optional<Controls> controls = ReadControls())
        {
            if (*controls != mControls) // a key that is held stays held under other code
            {
                mControls = std::move(*controls);
                mServices.GetInput().Reset(mControls);
            }
        }
    }
}

void Session::Advance(double seconds, const Actions& actions)
{
    AIR_PROFILE_SCOPE("Game.Advance");
    const Clock::time_point start = Clock::now();
    mStats.steps = 0;
    if (IsRunning())
    {
        Input& input = mServices.GetInput();
        input.Add(actions);
        for (mDue = std::min(mDue + seconds, (kMostSteps + 0.5) * kStep); IsStepDue(0.0) && IsRunning(); mDue -= kStep)
        {
            input.Step();
            RunStep();
            ++mStats.steps;
        }
        const Clock::time_point stepped = Clock::now();
        input.BeginPicture();
        mProgram.Call("frame", seconds, GetAlpha());
        input.EndPicture();
        mStats.frameMs = Milliseconds(stepped, Clock::now());
        mProgram.GetVm().CollectGarbage(kCollectMs);
    }
    // Also when nothing runs: the mixer has yet to hear that the sounds ended.
    const Stage& stage = mServices.GetStage();
    const Vec3 eye = stage.GetEye().value_or(Vec3{});
    const std::optional<Vec3> target = stage.GetTarget();
    mServices.GetSounds().Update(eye, target ? Normalize(*target - eye) : physics::kForward);
    Poll(); // last: the actions were made for the controls that were there before
    mStats.totalMs = Milliseconds(start, Clock::now());
}

void Session::Capture(Picture& picture) const
{
    if (mServices.HasWorld())
    {
        mServices.GetStage().Capture(mServices.GetWorld(), GetAlpha(), picture);
    }
}

std::map<std::string, double> Session::GetValues()
{
    if (!IsRunning() || !mProgram.Has("values"))
    {
        return {};
    }
    return mProgram.Evaluate<std::map<std::string, double>>("values").value_or(std::map<std::string, double>());
}

std::string Session::GetHash()
{
    const std::string scripts =
        IsRunning() && mProgram.Has("hash") ? mProgram.Evaluate<std::string>("hash").value_or("failed") : "none";
    return mServices.HasWorld() ? std::format("{}-{:016x}", scripts, mServices.GetWorld().StateHash()) : scripts;
}

} // namespace air::gameplay
