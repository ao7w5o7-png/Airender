#pragma once

// What is to be seen of a game, as data: which models stand where, the camera, words on the screen. Scripts write it
// (air.scene), a renderer reads it (src/stage); without one the game runs the same. That is what tests rely on.
//
// A model is a shape or a file, and a number of things that may look like it at the same time: the renderer makes room
// for them all when the scene is made, so that showing and hiding one costs nothing.
//
// Things move in fixed steps and are drawn between them: Capture gives the picture a part `alpha` of the way from the
// step before the last to the last.

#include "air/physics/Math.h"
#include "air/physics/World.h"

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace air::gameplay
{

using physics::Pose;
using physics::Quat;
using physics::Vec3;

enum class Shape : u8
{
    Box,
    Sphere,
    Capsule,
    Cylinder
};

struct ModelSetup
{
    std::optional<Shape> shape;   // one the engine makes ...
    Vec3 size{1.0f, 1.0f, 1.0f};  // ... in a box this big, m; capsules and cylinders stand upright
    Vec3 color{0.8f, 0.8f, 0.8f}; // what it reflects, 0 .. 1
    float roughness = 0.5f;
    float metallic = 0.0f;
    std::string file;   // or a glTF file, below the assets' folder
    float scale = 1.0f; // of the file
    Vec3 offset;        // of the shape's middle or the file's origin from where the thing stands, m
    u32 count = 1;      // how many can be shown at the same time

    bool operator==(const ModelSetup&) const = default;
};

// The daylight. What is not given is the level's own, or a clear day's.
struct SkySetup
{
    std::optional<float> sunElevation; // degrees above the horizon
    std::optional<float> sunAzimuth;   // degrees, from +z towards +x
    std::optional<float> haze;         // the optical depth of what floats in the air
    std::optional<float> clouds;       // the part of the sky they cover, 0 .. 1

    bool operator==(const SkySetup&) const = default;
};

// `scene` in main.luau.
struct StageSetup
{
    std::string level;      // what never moves: a glTF file below the assets' folder, or a built-in scene's name
    bool solidLevel = true; // bodies stand on it and bump into it
    std::map<std::string, ModelSetup> models;
    SkySetup sky;
    std::map<std::string, double> parameters; // the renderer's, "raytracing.exposure" = ...

    bool operator==(const StageSetup&) const = default;
};

// A thing shown. Stale once it is hidden.
struct VisualId
{
    u32 value = 0;

    bool operator==(const VisualId&) const = default;
};

struct Label
{
    std::string text;
    float x = 0.0f, y = 0.0f; // of its top left corner, parts of the picture's width and height
    float size = 0.03f;       // of its letters, a part of the picture's height

    bool operator==(const Label&) const = default;
};

// What a renderer needs for one picture: a copy, so that the game can move on while the picture is drawn.
struct Picture
{
    struct Thing
    {
        Pose pose;
        float scale = 0.0f; // 0: not to be seen
        u32 jumps = 0;      // another number than in the picture before: it is there at once, it did not move there
    };
    std::vector<Thing> things; // Stage::GetPlaces

    bool hasCamera = false;
    Vec3 eye, target;
    float fieldOfView = 0.0f; // rad, vertical; 0: the renderer's own
    u32 cameraCuts = 0;       // another number than in the picture before: it did not move there

    SkySetup sky;
    std::map<std::string, Label> labels;
    std::map<std::string, double> parameters; // those the game has set, with their last values
};

class Stage
{
public:
    // Where the things of a model lie in Picture::things.
    struct Places
    {
        u32 first = 0;
        u32 count = 0;
        u32 shown = 0;
    };

    Stage() = default;
    Stage(const Stage&) = delete; // its things know where their model's are
    Stage& operator=(const Stage&) = delete;

    // Clears it: nothing is shown.
    void Reset(const StageSetup& setup);
    const StageSetup& GetSetup() const { return mSetup; }
    const std::map<std::string, Places, std::less<>>& GetPlaces() const { return mPlaces; }

    // Shows a thing that looks like the model. False: there is no such model, or all that may look like it are shown.
    bool Show(std::string_view model, const Pose& pose, VisualId& visual);
    void Hide(VisualId visual);
    bool IsShown(VisualId visual) const { return Find(visual) != nullptr; }
    u32 GetShownCount() const { return mShown; }

    // Moves a thing during this step, or at once. It lets go of what it followed.
    void Place(VisualId visual, const Pose& pose, bool atOnce);
    void SetScale(VisualId visual, float scale);
    // From now on it stands where the body does, `offset` in the body's frame. When the body goes, it stays. The same
    // body with another offset turns it on its body, as a turret.
    void Follow(VisualId visual, physics::BodyId body, const Pose& offset, const physics::World& world);
    // Where it stands after the last step.
    Pose GetPose(VisualId visual, const physics::World& world) const;

    // Outside a step the camera is there at once, inside one it moves with the things. `cut`: as from one shot of a
    // film to the next.
    void SetCamera(Vec3 eye, Vec3 target, float fieldOfView, bool cut);
    std::optional<Vec3> GetEye() const;
    std::optional<Vec3> GetTarget() const;

    SkySetup sky;
    std::map<std::string, Label> labels;
    std::map<std::string, double> parameters;

    // Around a step: things start from where they stand.
    void BeginStep(const physics::World& world);
    void EndStep() { mStepping = false; }
    void Capture(const physics::World& world, float alpha, Picture& picture) const;

private:
    struct Thing
    {
        Pose before, now;
        float scale = 1.0f;
        physics::BodyId body; // followed, or none
        Pose offset;
        u32 generation = 0;
        u32 jumps = 0;            // a new number of mJumps for each it makes by itself
        u32 bodyJumps = 0;        // those it made with the bodies it followed, until the last step began
        u32 bodyCounted = 0;      // World::JumpCount of its body at that time
        Places* places = nullptr; // its model's; null: it is not shown
    };
    struct Camera
    {
        Vec3 eye, target;
        float fieldOfView = 0.0f;
    };

    const Thing* Find(VisualId visual) const;
    Thing* Find(VisualId visual) { return const_cast<Thing*>(std::as_const(*this).Find(visual)); }

    StageSetup mSetup;
    std::map<std::string, Places, std::less<>> mPlaces;
    std::vector<Thing> mThings;
    std::vector<u32> mFree; // of each model's Places from `shown` on: those that are not shown
    u32 mShown = 0;
    u32 mJumps = 0; // of all things; goes on in a game that starts anew, whose things did not move there
    std::optional<Camera> mCameraBefore, mCamera;
    u32 mCuts = 0; // goes on in a game that starts anew
    bool mStepping = false;
};

} // namespace air::gameplay
