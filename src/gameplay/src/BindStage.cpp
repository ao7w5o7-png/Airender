// air.scene, air.audio and air.input.

#include "Modules.h"

#include "air/gameplay/Bind.h"

#include <cmath>

namespace air::gameplay
{

namespace
{

using script::Fail;
using script::Within;

Pose PoseAt(Vec3 position, std::optional<Vec3> rotation)
{
    return {Within(kPlaceLimits, position, "the position"), ToQuat(rotation.value_or(Vec3{}))};
}

// --- air.scene ---------------------------------------------------------------------------------------------------

VisualId Shown(const Stage& stage, VisualId visual)
{
    if (!stage.IsShown(visual)) [[unlikely]]
    {
        Fail("this visual was hidden");
    }
    return visual;
}

VisualId Show(Stage& stage, std::string_view model, Vec3 position, std::optional<Vec3> rotation)
{
    VisualId visual;
    if (!stage.Show(model, PoseAt(position, rotation), visual))
    {
        const auto places = stage.GetPlaces().find(model);
        if (places == stage.GetPlaces().end())
        {
            Fail("no model is called \"{}\": the game names them in scene.models", model);
        }
        Fail("all {} things that may look like \"{}\" are shown: raise its `count`", places->second.count, model);
    }
    return visual;
}

void Hide(Stage& stage, VisualId visual)
{
    stage.Hide(Shown(stage, visual));
}

bool IsShown(Stage& stage, VisualId visual)
{
    return stage.IsShown(visual);
}

void Place(Stage& stage, VisualId visual, Vec3 position, std::optional<Vec3> rotation, std::optional<bool> atOnce)
{
    stage.Place(Shown(stage, visual), PoseAt(position, rotation), atOnce.value_or(false));
}

void Follow(Stage& stage, physics::World& world, VisualId visual, physics::BodyId body, std::optional<Vec3> offset,
            std::optional<Vec3> rotation)
{
    if (!world.IsValid(body))
    {
        Fail("this body was destroyed");
    }
    stage.Follow(Shown(stage, visual), body, PoseAt(offset.value_or(Vec3{}), rotation), world);
}

void SetScale(Stage& stage, VisualId visual, float scale)
{
    stage.SetScale(Shown(stage, visual), Within(kScaleLimits, scale, "the scale"));
}

Vec3 PositionOf(Stage& stage, physics::World& world, VisualId visual)
{
    return stage.GetPose(Shown(stage, visual), world).position;
}

void SetCamera(Stage& stage, Vec3 eye, Vec3 target, std::optional<float> fieldOfView, std::optional<bool> cut)
{
    constexpr script::Limits kFieldOfViewLimits{0.01, 3.0}; // rad: half a circle is 3.14
    Within(kPlaceLimits, eye, "the eye");
    Within(kPlaceLimits, target, "the target");
    if (Length(target - eye) == 0.0f)
    {
        Fail("the camera cannot look at the point where it is");
    }
    if (fieldOfView)
    {
        Within(kFieldOfViewLimits, *fieldOfView, "the field of view");
    }
    stage.SetCamera(eye, target, fieldOfView.value_or(0.0f), cut.value_or(false));
}

std::tuple<std::optional<Vec3>, std::optional<Vec3>> GetCamera(Stage& stage)
{
    return {stage.GetEye(), stage.GetTarget()};
}

void Write(Stage& stage, const std::string& name, const std::optional<std::string>& text, std::optional<float> x,
           std::optional<float> y, std::optional<float> size)
{
    if (!text)
    {
        stage.labels.erase(name);
        return;
    }
    const auto old = stage.labels.find(name);
    const Label before = old != stage.labels.end() ? old->second : Label{};
    constexpr script::Limits kOnPicture{-1.0, 2.0}; // it may slide in and out
    stage.labels[name] = {*text, Within(kOnPicture, x.value_or(before.x), "x"),
                          Within(kOnPicture, y.value_or(before.y), "y"),
                          Within({0.001, 1.0}, size.value_or(before.size), "the size")};
}

void SetParameter(Stage& stage, const std::string& name, double value)
{
    if (!std::isfinite(value))
    {
        Fail("{} cannot be {}", name, value);
    }
    stage.parameters[name] = value;
}

void SetSky(Stage& stage, const SkySetup& sky)
{
    const auto take = [](std::optional<float>& now, const std::optional<float>& given) { now = given ? given : now; };
    take(stage.sky.sunElevation, sky.sunElevation);
    take(stage.sky.sunAzimuth, sky.sunAzimuth);
    take(stage.sky.haze, sky.haze);
    take(stage.sky.clouds, sky.clouds);
}

// --- air.audio ---------------------------------------------------------------------------------------------------

VoiceId Play(Sounds& sounds, physics::World& world, const std::string& file, const std::optional<VoiceSetup>& setup)
{
    if (setup && setup->body && !world.IsValid(*setup->body))
    {
        Fail("this body was destroyed");
    }
    const std::optional<VoiceId> voice = sounds.Play(file, setup.value_or(VoiceSetup{}), world);
    if (!voice)
    {
        Fail("\"{}\" cannot be played: it is no WAV file (16 bit) below the assets' folder, or all {} voices go round",
             file, audio::kVoices);
    }
    return *voice;
}

// A sound that is over is no mistake: nobody knows the step at which one ends.
void Stop(Sounds& sounds, VoiceId voice)
{
    sounds.Stop(voice);
}

bool IsPlaying(Sounds& sounds, VoiceId voice)
{
    return sounds.IsPlaying(voice);
}

void SetVolume(Sounds& sounds, VoiceId voice, float volume)
{
    sounds.SetVolume(voice, Within(kVolumeLimits, volume, "the volume"));
}

void SetPitch(Sounds& sounds, VoiceId voice, float pitch)
{
    sounds.SetPitch(voice, Within(kPitchLimits, pitch, "the pitch"));
}

void SetPosition(Sounds& sounds, VoiceId voice, Vec3 position)
{
    sounds.SetPosition(voice, Within(kPlaceLimits, position, "the position"));
}

void SetBusVolume(Sounds& sounds, audio::Bus bus, float volume)
{
    sounds.SetBusVolume(bus, Within(kVolumeLimits, volume, "the volume"));
}

void SetEnvironment(Sounds& sounds, audio::Environment place)
{
    sounds.SetEnvironment(place);
}

// --- air.input ---------------------------------------------------------------------------------------------------

int Find(const Input& input, std::string_view action)
{
    const int found = input.Find(action);
    if (found < 0) [[unlikely]]
    {
        std::string names;
        for (const std::string& name : input.GetNames())
        {
            names += (names.empty() ? "" : ", ") + name;
        }
        Fail("no action is called \"{}\": the game's `controls` name {}", action, names.empty() ? "none" : names);
    }
    return found;
}

float Value(Input& input, std::string_view action)
{
    return input.Value(Find(input, action)).x;
}

Vec3 Vector(Input& input, std::string_view action)
{
    const Axes value = input.Value(Find(input, action));
    return {value.x, value.y, 0.0f};
}

bool IsHeld(Input& input, std::string_view action)
{
    return input.IsHeld(Find(input, action));
}

bool WasPressed(Input& input, std::string_view action)
{
    return input.WasPressed(Find(input, action));
}

bool WasReleased(Input& input, std::string_view action)
{
    return input.WasReleased(Find(input, action));
}

} // namespace

void AddStageModules(script::Api& api)
{
    script::ApiModule& scene = api.Module(
        "air.scene",
        "What is to be seen. A game names its models in `scene.models`; things that look like them are shown, moved "
        "and hidden here. What moves in a step is drawn in between, so rules never care about the picture's rate. "
        "Without a picture, in tests, all of it works the same.");
    api.Declare<StageSetup>();
    scene
        .Function<&Show>("show", "model, position, rotation",
                         "A thing that looks like this model. An error when all its `count` are shown.")
        .Function<&Hide>("hide", "visual", "Takes it away and gives its place back.")
        .Function<&IsShown>("isShown", "visual", "")
        .Function<&Place>("place", "visual, position, rotation, atOnce",
                          "Moves it there during this step, or at once. It lets go of what it followed.")
        .Function<&Follow>(
            "follow", "visual, body, offset, rotation",
            "From now on it stands where the body does, `offset` and `rotation` in the body's frame. This "
            "costs the scripts nothing, however many follow. When the body goes, it stays.")
        .Function<&SetScale>("setScale", "visual, scale", "")
        .Function<&PositionOf>("position", "visual", "")
        .Function<&SetCamera>("setCamera", "eye, target, fieldOfView, cut",
                              "From where, at what, and how wide (rad, from the bottom to the top of the picture). Set "
                              "in a step it moves smoothly like the things; set in `frame` it is there at once. With "
                              "`cut` it begins another shot: say so when it goes somewhere else, or the renderer looks "
                              "for the last picture in this one.")
        .Function<&GetCamera>("camera", "", "The eye and what it looks at; nil until the game sets it.")
        .Function<&Write>("write", "name, text, x, y, size",
                          "Words on the picture under a name of their own, nil takes them away. The place of their top "
                          "left corner and their height are parts of the picture, 0 .. 1.")
        .Function<&SetSky>(
            "setSky", "sky",
            "Changes what is given of the daylight. The renderer makes the new sky in the background, in a "
            "tenth of a second or so: for the hours of a day, not for a lamp that flickers.")
        .Function<&SetParameter>("setParameter", "name, value",
                                 "One of the renderer's parameters (\"pathtracer.exposure\"), as its command line and "
                                 "the editor name them.");

    api.Module("air.audio", "Sounds: WAV files of 16 bit below the assets' folder. A sound ends by the game's time, "
                            "whether anybody hears it or not.")
        .Function<&Play>("play", "file, setup",
                         "Once, or round and round. With all voices taken, the one that would end "
                         "first gives way.")
        .Function<&Stop>("stop", "voice", "Fades it out quickly. One that is over stays over.")
        .Function<&IsPlaying>("isPlaying", "voice", "")
        .Function<&SetVolume>("setVolume", "voice, volume", "")
        .Function<&SetPitch>("setPitch", "voice, pitch", "")
        .Function<&SetPosition>("setPosition", "voice, position", "")
        .Function<&SetBusVolume>("setBusVolume", "bus, volume", "Of all sounds of a kind, as in a player's settings.")
        .Function<&SetEnvironment>("setEnvironment", "place", "How it echoes.");

    script::ApiModule& input = api.Module(
        "air.input", "What the player does, by the names of the game's `controls`. In a step: what is held, and what "
                     "began or ended with this step. In `frame`: what is held at this moment.");
    api.Declare<Control>();
    input.Function<&Value>("value", "action", "0 .. 1 for a button, -1 .. 1 from left to right.")
        .Function<&Vector>("vector", "action", "x to the right, y up or forward, z 0.")
        .Function<&IsHeld>("isHeld", "action", "")
        .Function<&WasPressed>("wasPressed", "action", "It is held since this step.")
        .Function<&WasReleased>("wasReleased", "action", "It was held until this step.");
}

} // namespace air::gameplay
