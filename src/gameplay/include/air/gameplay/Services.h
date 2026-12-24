#pragma once

// What the engine's functions for scripts work on: the bodies and the people of one game, what is seen and heard of it,
// and what its player does, moved on by a step together. A session has these for the game it runs (Session.h), a test
// written in Luau has its own (PrepareTests).

#include "air/gameplay/Bodies.h"
#include "air/gameplay/Controls.h"
#include "air/gameplay/Sounds.h"
#include "air/gameplay/Stage.h"
#include "air/script/Vm.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace air::gameplay
{

// Two bodies met or parted, as seen from one of them: from every body that asked for it (`touches` in its setup).
struct Touch
{
    physics::BodyId body, otherBody;
    u32 owner = 0, otherOwner = 0; // the entities they belong to; 0: none
    bool began = true;             // else they parted, and the rest is zero
    Vec3 point;
    Vec3 normal;                                           // from `body` towards `otherBody`
    Vec3 relativeVelocity;                                 // of `otherBody` against `body`, m/s
    float impulse = 0.0f;                                  // N s
    physics::Surface surface = physics::Surface::Concrete; // of `otherBody`
};

// Puts the bodies of the setup's level into a new world. Empty, or what is wrong. The stage has one that makes them of
// what is drawn (stage::LoadLevels), so that a play, a test and a server have the world the player sees.
using LevelLoader = std::function<std::string(const StageSetup& scene, physics::World& world)>;

struct ServicesDesc
{
    std::filesystem::path assets; // models and sounds are found below it
    LevelLoader level;            // empty: bodies fall through a level, which the log says
    physics::WorldDesc physics;
    TaskSystem* tasks = nullptr;   // null: TaskSystem::Current(). Physics uses it too, unless its own is set
    audio::Mixer* mixer = nullptr; // null: silent
    bool testing = false;          // the scripts themselves make the world and move it on (air.testing)
};

class Services
{
public:
    explicit Services(const ServicesDesc& desc);

    // What is wrong with what a game says of itself; empty: nothing.
    static std::string FindFault(const StageSetup& scene);
    static std::string FindFault(const Controls& controls);

    // A new world with the level's bodies, nothing to be seen, silence. From now on the scripts of `vm` work on it.
    // Returns what is wrong with the level; empty: nothing.
    std::string Reset(const StageSetup& scene, const Controls& controls, script::Vm& vm);
    // The world goes with all that is in it. The scripts have none until the next Reset.
    void Clear(script::Vm& vm);

    // A step: the caller has moved the input on, begins, calls the scripts, and ends with the physics. What touched in
    // it, for those that asked, is there until the next.
    void BeginStep();
    const std::vector<Touch>& EndStep();

    bool HasWorld() const { return mWorld != nullptr; }
    physics::World& GetWorld() const { return *mWorld; }
    Bodies& GetBodies() const { return *mBodies; }
    Stage& GetStage() { return mStage; }
    const Stage& GetStage() const { return mStage; }
    Sounds& GetSounds() { return mSounds; }
    Input& GetInput() { return mInput; }
    TaskSystem& GetTasks() const { return mTasks; }
    bool IsTesting() const { return mTesting; }

private:
    TaskSystem& mTasks;
    physics::WorldDesc mPhysics;
    LevelLoader mLevel;
    bool mTesting;
    std::unique_ptr<physics::World> mWorld;
    std::unique_ptr<Bodies> mBodies; // its people go before the world
    Stage mStage;
    Sounds mSounds;
    Input mInput;
    std::vector<Touch> mTouches;
};

// For script::TestsDesc::prepare: every test finds an empty world, a stage, sounds nobody hears and an input, and may
// play a whole game (@air/play). `desc.testing` is set by itself.
std::function<std::shared_ptr<void>(script::Vm&)> PrepareTests(const ServicesDesc& desc);

} // namespace air::gameplay
