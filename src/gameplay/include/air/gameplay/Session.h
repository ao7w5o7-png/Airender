#pragma once

// A running game made of scripts: its program, the world its bodies live in, what is seen and heard of it, and the
// player's input, moved on together. It needs no window, renderer or sound device: a test, a server and a player's
// screen run the same session (docs/architecture.md §12).
//
//   gameplay::Session session({.scripts = script::OpenFolder("scripts"), .assets = "content"});
//   session.Start();
//   session.Step(actions);             // tests and plays: one step of 1/60 s with this input
//   session.Advance(seconds, actions); // a program with a window, once a picture: the steps that are due
//   session.Capture(picture);          // what is to be seen now
//
// A step: the scripts (`step`: their systems in order), then the physics, then what touched is told to the scripts. The
// same scripts, seed and input give the same game, bit by bit.
//
// main.luau returns a table; @air/game makes it. The session calls these functions of it, those that are there:
//
//   start(options: { seed }) -> state    step(state, dt)      touches(state, { Touch })    frame(state, dt, alpha)
//   reloaded(state)    values(state) -> { [string]: number }    hash(state) -> string      stop(state)
//
// and reads two tables: `controls` (Controls.h) and `scene` (Stage.h).
//
// Threads: a session belongs to one thread at a time, and starts none. Physics, air.jobs and air.physics.castRays
// spread over the task system. A program that renders runs Advance as a task beside the rendering of the picture it
// captured before.

#include "air/gameplay/Services.h"
#include "air/script/Program.h"

#include <algorithm>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace air::gameplay
{

// All that scripts may call: the machine's own modules (script::AddCoreModules) and air.physics, air.character,
// air.rotation, air.input, air.scene, air.audio and air.testing, with @air/game, @air/components and @air/play. A game
// that adds functions of its own fills an Api with AddModules and its modules, and gives it to the session.
void AddModules(script::Api& api);
const script::Api& GetApi();

struct SessionDesc
{
    std::shared_ptr<const script::Source> scripts;
    std::filesystem::path assets;     // models and sounds are found below it
    LevelLoader level;                // of `scene.level`; empty: bodies fall through it, which the log says
    const script::Api* api = nullptr; // null: GetApi()
    u32 seed = 1;                     // of the scripts' random numbers: `options.seed`
    bool watch = false;               // takes changed scripts over while the game runs
    script::NativeCode native = script::NativeCode::Marked;
    double callLimit = 0.0; // s a call into the scripts may take: a longer one ends the game; 0: no limit
    physics::WorldDesc physics;
    TaskSystem* tasks = nullptr;   // null: TaskSystem::Current(). Physics uses it too, unless its own is set
    audio::Mixer* mixer = nullptr; // null: silent
    std::function<void(const script::Error&)> onError; // empty: into the log
    // Called with every new world, before the scripts start: services for a game's own functions.
    std::function<void(class Session&)> prepare;
};

struct SessionStats
{
    // The last step, ms.
    double scriptMs = 0.0;
    double physicsMs = 0.0; // and what follows from it: touches, sounds
    // The last Advance.
    double frameMs = 0.0; // the scripts' `frame`
    double totalMs = 0.0;
    u32 steps = 0;
};

class Session
{
public:
    static constexpr double kStep = 1.0 / 60.0; // s
    static_assert(float(kStep) == physics::kStepSeconds);
    // More time than this in one Advance is dropped: a program that was held up goes on, it does not catch up.
    static constexpr u32 kMostSteps = 6;

    explicit Session(const SessionDesc& desc);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // What the scripts want to be seen; empty when they cannot be read (reported). A renderer makes its scene of it
    // before Start.
    std::optional<StageSetup> ReadSetup();

    // Starts the game anew: a new world, a new state. False: the scripts failed (reported), and nothing runs.
    bool Start();
    void Stop();
    // Stops, and frees the world with all that is in it. Start makes a new one.
    void Unload();
    bool IsRunning() const { return mProgram.IsRunning(); }

    void Step(const Actions& actions);
    // Runs the steps that `seconds` make due, takes changed scripts over, then calls the scripts' `frame`.
    void Advance(double seconds, const Actions& actions);
    // The same time passes without steps, as in a pause: scripts reload, the picture stays.
    void Poll();
    void Capture(Picture& picture) const;

    u64 GetStepCount() const { return mSteps; }
    double GetTime() const { return double(mSteps) * kStep; }
    // Whether an Advance by so many seconds runs a step.
    bool IsStepDue(double seconds) const { return mDue + seconds >= kStep - kSlack; }
    // How far the picture is on the way from the last step to the next, 0 .. 1.
    float GetAlpha() const { return float(std::clamp(mDue / kStep, 0.0, 1.0)); }
    std::map<std::string, double> GetValues();
    // A hash of the scripts' state and the bodies: two runs that agree in it are at the same point.
    std::string GetHash();
    const SessionStats& GetStats() const { return mStats; }
    // The last reload that took over or refused something, until the next; how many there were.
    const std::optional<script::ReloadResult>& GetReload() const { return mReload; }
    u32 GetReloadCount() const { return mReloads; }

    const Controls& GetControls() const { return mControls; }
    Services& GetServices() { return mServices; } // they have a world from Start to Unload
    script::Program& GetProgram() { return mProgram; }

private:
    // Pictures that last a whole part of a step add up to it but for the last digits.
    static constexpr double kSlack = 1e-9; // s

    std::optional<Controls> ReadControls();
    void RunStep();

    SessionDesc mDesc;
    Services mServices;
    script::Program mProgram; // goes before what its functions work on
    Controls mControls;
    std::optional<script::ReloadResult> mReload;
    u32 mReloads = 0;
    SessionStats mStats;
    double mDue = 0.0; // s since the last step
    u64 mSteps = 0;
};

} // namespace air::gameplay
