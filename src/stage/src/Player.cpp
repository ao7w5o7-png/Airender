#include "air/stage/Player.h"

#include "air/core/Log.h"
#include "air/core/Profiler.h"
#include "air/renderer/FrameRunner.h"
#include "air/renderer/Scene.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <utility>

namespace air::stage
{

namespace
{

constexpr size_t kMostErrors = 100;

} // namespace

Player::Player(const PlayerDesc& desc)
    : mDesc(desc), mTasks(desc.session.tasks ? *desc.session.tasks : TaskSystem::Current()),
      mSession(
          [&]
          {
              gameplay::SessionDesc session = desc.session;
              session.onError = [this](const script::Error& error) { Hear(error); };
              session.level = [this](const gameplay::StageSetup&, physics::World& world)
              {
                  mStage->AddLevel(world);
                  return std::string();
              };
              return session;
          }())
{
    mDesc.scene.assets = mDesc.session.assets;
    mDesc.kept.clear();
    for (const std::string& name : desc.kept)
    {
        mDesc.kept.insert(renderer::CurrentSettingName(name));
    }
}

Player::~Player()
{
    Join();
}

// From here to the next launch the session, and what goes with it, is the caller's thread's.
void Player::Join()
{
    const auto start = std::chrono::steady_clock::now();
    if (mSteps.IsValid())
    {
        mSteps.Wait();
        mSteps = {};
    }
    mWaitMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    TakeSteps();
}

// What the session has come to.
void Player::TakeSteps()
{
    mRunning = mSession.IsRunning();
    mUsesMouse =
        std::ranges::any_of(mSession.GetControls(), [](const auto& control) { return control.second.IsMouse(); });
    if (mSession.GetReloadCount() != mReloads)
    {
        mReloads = mSession.GetReloadCount();
        mReload = mSession.GetReload();
        mReloaded = mReload && mReload->ok;
        if (mReload && mReload->ok && (!mRunning || !mReload->ran.empty()))
        {
            DropErrors();
            std::erase_if(mHeard, [version = mSession.GetProgram().GetVersion()](const Heard& heard)
                          { return heard.version != version; });
        }
    }
    TakeErrors();
}

void Player::Hear(script::Error error)
{
    mHeard.push_back({std::move(error), mSession.GetProgram().GetVersion()});
}

// Those of scripts that are gone. What is wrong with the new ones as well is told again.
void Player::DropErrors()
{
    mErrors.clear();
    for (auto& [name, parameter] : mParameters)
    {
        parameter.value = parameter.refused ? std::nullopt : parameter.value;
    }
}

void Player::TakeErrors()
{
    for (auto& [error, version] : mHeard)
    {
        if (mErrors.size() < kMostErrors &&
            std::ranges::find(mErrors, error.message, &script::Error::message) == mErrors.end())
        {
            AIR_LOG(Error, "Game", "{}{}{}", error.message, error.trace.empty() ? "" : "\n", error.trace);
            mErrors.push_back(std::move(error));
        }
    }
    mHeard.clear();
}

gameplay::Session& Player::Wait()
{
    Join();
    mStale = true;
    return mSession;
}

std::optional<renderer::SceneDesc> Player::Load()
{
    Stop();
    mStarted = mNeedsLoad = mReloaded = false;
    DropErrors();
    mShown = {};
    mExposure = GetExposure();
    mStage.reset();
    if (std::optional<gameplay::StageSetup> setup = mSession.ReadSetup())
    {
        std::string error;
        mStage = StageScene::Make(*setup, mDesc.scene, error);
        mSetup = std::move(*setup);
        if (!mStage)
        {
            Hear({std::move(error), {}});
        }
    }
    TakeErrors();
    return mStage ? std::optional(mStage->TakeDesc()) : std::nullopt;
}

void Player::Refuse(std::string reason)
{
    mStage.reset();
    Hear({std::move(reason), {}});
    TakeErrors();
}

bool Player::Start()
{
    Wait();
    if (mReloaded)
    {
        TakeReload();
    }
    mWanted = mStage.has_value();
    if (mNeedsLoad)
    {
        return false;
    }
    mRunning = mStarted = mWanted && mSession.Start();
    TakeErrors();
    return mRunning;
}

void Player::Stop()
{
    Wait().Stop();
    TakeErrors();
    mWanted = mRunning = false;
}

void Player::Leave(renderer::FrameRunner& runner)
{
    Stop();
    mSession.Unload();
    mStage.reset();
    mExposure.reset();
    mStarted = mNeedsLoad = false;
    mShown = {};
    SetParameters(runner);
}

void Player::StepOnce()
{
    mPaused = true;
    ++mSingleSteps;
}

void Player::Update(double seconds, const gameplay::Devices& devices, const View& view)
{
    Join();
    gameplay::Evaluate(mSession.GetControls(), devices, mActions);
    Next(seconds, view);
}

void Player::Update(double seconds, const gameplay::Actions& actions, const View& view)
{
    Join();
    mActions = actions;
    Next(seconds, view);
}

void Player::Next(double seconds, const View& view)
{
    AIR_PROFILE_SCOPE("Game.Update");
    FollowReload();
    const bool paused = mPaused || mNeedsLoad; // the new scripts have another scene to run in
    const u32 steps = mNeedsLoad ? 0 : std::exchange(mSingleSteps, 0u);
    if (!mDesc.beside)
    {
        Run(seconds, paused, steps);
        mStale = false;
        TakeSteps();
        FollowReload();
    }
    if (std::exchange(mStale, false))
    {
        Capture();
    }
    std::swap(mShown, mNext);
    if (mStage)
    {
        if (mDesc.beside)
        {
            view.scene.SetAsyncRebuilds(true); // the hours of a day hold no frame up
        }
        mStage->Show(mShown.picture, view.scene, view.camera, view.cameraFree);
    }
    SetParameters(view.runner);
    TakeErrors();
    if (mDesc.beside)
    {
        mSteps = mTasks.Launch(
            "Game.Steps", [this, seconds, paused, steps] { Run(seconds, paused, steps); }, {}, TaskPriority::High);
    }
}

void Player::Run(double seconds, bool paused, u32 steps)
{
    if (paused)
    {
        for (; steps > 0; --steps)
        {
            mSession.Step(mActions);
        }
        mSession.Poll(); // last, as in Advance: the actions were made for the controls that were there before
    }
    else
    {
        mSession.Advance(seconds, mActions);
    }
    Capture();
}

void Player::Capture()
{
    if (mStarted)
    {
        mSession.Capture(mNext.picture);
    }
    else
    {
        mNext.picture = {};
        mNext.picture.sky = mSetup.sky;
    }
    mNext.values = mSession.GetValues();
    mNext.stats = mSession.GetStats();
    mNext.time = mSession.GetTime();
}

// One parameter stays one by whichever of its names a game gives it, also where changed scripts give it by the other.
void Player::NameParameters()
{
    const std::map<std::string, double>& given = mShown.picture.parameters;
    if (mGiven == given)
    {
        return;
    }
    const std::map<std::string, double> before = std::exchange(mGiven, given);
    mSettings.clear();
    for (const auto& [name, value] : mGiven)
    {
        std::string current = renderer::CurrentSettingName(name);
        if (current != name && mGiven.contains(current))
        {
            if (!before.contains(name))
            {
                AIR_LOG(Warning, "Stage", "the game sets {} by its former name too, {}: that one does not count",
                        current, name);
            }
            continue;
        }
        if (!mDesc.kept.contains(current))
        {
            mSettings.emplace(std::move(current), value);
        }
    }
}

void Player::SetParameters(renderer::FrameRunner& runner)
{
    NameParameters();
    const bool other = std::exchange(mRunner, &runner) != &runner;
    for (const auto& [name, value] : mSettings)
    {
        const auto [known, added] = mParameters.try_emplace(name);
        Parameter& parameter = known->second;
        if (!added && !other && parameter.value == value)
        {
            continue;
        }
        parameter.value = value;
        // Which features there are is the host's choice and the device's: no mistake of the game.
        if (const size_t dot = name.find('.'); dot != std::string::npos && !runner.FindFeature(name.substr(0, dot)))
        {
            if (added)
            {
                AIR_LOG(Warning, "Stage", "the game sets {}, but the renderer has no such feature here", name);
            }
            continue;
        }
        if (!parameter.before)
        {
            parameter.before = runner.GetParameter(name);
        }
        std::string error;
        parameter.refused = !runner.SetParameter(name, std::format("{}", value), &error);
        if (parameter.refused)
        {
            Hear({std::format("the renderer's parameter {}: {}", name, error), {}});
        }
    }
    // What the game says nothing of any more is as it was before.
    std::erase_if(mParameters,
                  [&](const auto& set)
                  {
                      const auto& [name, parameter] = set;
                      const bool gone = !mSettings.contains(name);
                      if (gone && parameter.before)
                      {
                          runner.SetParameter(name, *parameter.before);
                      }
                      return gone;
                  });
}

void Player::FollowReload()
{
    if (!mReloaded)
    {
        return;
    }
    TakeReload();
    if (mWanted && !mRunning && !mNeedsLoad)
    {
        Start();
    }
    mStale = true; // the picture that was made before has the old sky and parameters
}

// What a reload has changed of the scene.
void Player::TakeReload()
{
    mReloaded = false;
    const std::optional<gameplay::StageSetup> setup = mSession.ReadSetup();
    if (!setup) // which has been told: the game goes on in the scene there is
    {
        return;
    }
    if (!mStage)
    {
        mNeedsLoad = true;
        return;
    }
    if (mStarted)
    {
        gameplay::Stage& stage = mSession.GetServices().GetStage();
        stage.sky = setup->sky != mSetup.sky ? setup->sky : stage.sky;
        std::erase_if(stage.parameters, [&](const auto& set)
                      { return mSetup.parameters.contains(set.first) && !setup->parameters.contains(set.first); });
        for (const auto& [name, value] : setup->parameters)
        {
            const auto before = mSetup.parameters.find(name);
            if (before == mSetup.parameters.end() || before->second != value)
            {
                stage.parameters[name] = value;
            }
        }
    }
    mSetup.sky = setup->sky;
    mSetup.parameters = setup->parameters;
    mNeedsLoad = *setup != mSetup;
}

} // namespace air::stage
