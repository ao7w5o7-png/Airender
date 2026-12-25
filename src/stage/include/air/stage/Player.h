#pragma once

// A game that is played: its session, the scene that shows it, and the two side by side. An editor, a game's own
// window, aircli's render command and tests run games with it.
//
//   stage::Player player({.session = {.scripts = script::OpenFolder("scripts"), .assets = "content"}});
//   std::optional<renderer::SceneDesc> desc = player.Load(); // none: GetErrors says why
//   renderer::Scene scene(device, std::move(*desc));
//   camera = scene.Desc().camera;
//   player.Start();
//   ... once a picture:
//     player.Update(seconds, devices, {scene, camera, runner});
//     scene.FollowCamera(camera); scene.Update(); runner.RenderFrame(scene.Get(), camera);
//
// Update shows what the game's last steps made, then starts its next ones as a task that runs beside the rendering of
// this picture. So the game costs a frame nothing while its steps are done before the next one, and what is seen is one
// picture old. Between two Updates the session belongs to that task: what a host wants to know of the game it reads
// from what Update left (GetValues ...), and what it wants to ask it, it asks through Wait().

#include "air/core/TaskSystem.h"
#include "air/gameplay/Session.h"
#include "air/stage/StageScene.h"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace air::renderer
{
class FrameRunner;
} // namespace air::renderer

namespace air::stage
{

struct PlayerDesc
{
    gameplay::SessionDesc session; // `onError` and `level` are the player's
    StageSceneDesc scene;          // `assets` is the session's
    bool beside = true;            // off: the steps run in Update, before the picture that shows them (tests, captures)
    std::set<std::string> kept;    // the renderer's parameters that the game does not change: the host has set them
};

// The renderer's objects of one picture.
struct View
{
    renderer::Scene& scene;
    renderer::Camera& camera;
    renderer::FrameRunner& runner; // takes the parameters that the game shown has set, until Leave
    bool cameraFree = false;       // the host moves the camera: the game's sky exposes it, and that is all
};

class Player
{
public:
    explicit Player(const PlayerDesc& desc);
    ~Player(); // waits for the steps that run
    Player(const Player&) = delete;
    Player& operator=(const Player&) = delete;

    // Reads what the scripts want to be seen and makes a scene's description of it. The game that ran stops. None: that
    // failed, and a scene the player had made before shows it no more.
    std::optional<renderer::SceneDesc> Load();
    bool IsLoaded() const { return mStage.has_value(); }
    // After a Load whose scene the host cannot draw: as if it had failed for this reason.
    void Refuse(std::string reason);
    // Starts the game anew in the scene that was loaded. False: the scripts failed, and a player that watches them
    // tries again when they are mended; or they need a new Load.
    bool Start();
    // The game's last picture stays, with its parameters of the renderer, until Start, Load or Leave.
    void Stop();
    // Stops the game for a host that shows something else from now on, and gives the renderer the parameters back that
    // the game had changed. Load brings it back.
    void Leave(renderer::FrameRunner& runner);
    bool IsRunning() const { return mRunning; }
    // The scripts have changed what is to be seen (`scene` in main.luau), or have been mended after a Load that failed:
    // it takes a new Load, a new renderer::Scene and a new Start, and the game stands still until then. Another sky and
    // other parameters need none of it.
    bool NeedsLoad() const { return mNeedsLoad; }

    // A paused game takes changed scripts over and shows what it last was. StepOnce pauses it and moves it on by a
    // step.
    void SetPaused(bool paused) { mPaused = paused; }
    bool IsPaused() const { return mPaused; }
    void StepOnce();

    // Once a picture. With `actions` the player's devices are left out: a play is shown.
    void Update(double seconds, const gameplay::Devices& devices, const View& view);
    void Update(double seconds, const gameplay::Actions& actions, const View& view);

    // StageScene::GetExposure, for a host that puts the camera back. Of a game that has failed since: as it was seen
    // last. None: nothing of it was seen.
    std::optional<float> GetExposure() const { return mStage ? mStage->GetExposure() : mExposure; }

    // As of the picture that is shown.
    const std::map<std::string, double>& GetValues() const { return mShown.values; }
    const std::map<std::string, gameplay::Label>& GetLabels() const { return mShown.picture.labels; }
    // Whether an action follows the mouse's movement: then a window keeps the mouse for the game.
    bool UsesMouse() const { return mUsesMouse; }
    const gameplay::SessionStats& GetStats() const { return mShown.stats; }
    double GetTime() const { return mShown.time; } // s of the game
    double GetWaitMs() const { return mWaitMs; }   // how long the last Update waited for the steps
    const std::optional<script::ReloadResult>& GetReload() const { return mReload; } // the last one
    // Errors of the scripts as they are now, since the last Load or ClearErrors: the oldest first, each once. The log
    // has them too.
    const std::vector<script::Error>& GetErrors() const { return mErrors; }
    void ClearErrors() { mErrors.clear(); }

    // Waits until no steps run: until the next Update the session is the caller's.
    gameplay::Session& Wait();

private:
    // Of the renderer, that the game has set.
    struct Parameter
    {
        std::optional<double> value;       // none: to be tried again
        std::optional<std::string> before; // none: the renderer has no such parameter
        bool refused = false;
    };
    struct Heard
    {
        script::Error error;
        u32 version = 0; // script::Program::GetVersion
    };
    // What there is to know of the game at one moment.
    struct Moment
    {
        gameplay::Picture picture;
        std::map<std::string, double> values;
        gameplay::SessionStats stats;
        double time = 0.0;
    };

    void Join();
    void Next(double seconds, const View& view);
    void Run(double seconds, bool paused, u32 steps);
    void Capture();
    void NameParameters();
    void SetParameters(renderer::FrameRunner& runner);
    void TakeSteps();
    void FollowReload();
    void TakeReload();
    void Hear(script::Error error);
    void TakeErrors();
    void DropErrors();

    PlayerDesc mDesc;
    TaskSystem& mTasks;
    std::optional<StageScene> mStage;
    std::optional<float> mExposure; // of the stage before
    gameplay::StageSetup mSetup;    // which mStage was made of

    // The task's while it runs.
    TaskHandle mSteps;
    std::vector<Heard> mHeard; // from the session
    gameplay::Session mSession;
    gameplay::Actions mActions;
    Moment mNext;

    Moment mShown;
    bool mStale = true;    // mNext is not of the session's last step
    bool mStarted = false; // the session's stage is mStage's
    bool mRunning = false;
    bool mWanted = false; // to run, by the host
    bool mPaused = false;
    u32 mSingleSteps = 0;
    double mWaitMs = 0.0;
    std::optional<script::ReloadResult> mReload;
    u32 mReloads = 0;
    bool mReloaded = false; // since the last Update
    bool mNeedsLoad = false;
    std::vector<script::Error> mErrors;
    bool mUsesMouse = false;
    const renderer::FrameRunner* mRunner = nullptr;
    std::map<std::string, double> mGiven;         // the renderer's parameters as the game names them
    std::map<std::string, double> mSettings;      // and by the names they have today, without those the host keeps
    std::map<std::string, Parameter> mParameters; // which mRunner has, by the same names
};

} // namespace air::stage
