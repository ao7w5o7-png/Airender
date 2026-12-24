#pragma once

// How the engine's types look to scripts (air/script/Type.h). Included where functions that take them are bound: by the
// engine's modules, and by a game that adds functions of its own.

#include "air/gameplay/Services.h"
#include "air/script/Api.h"

namespace air::gameplay
{

// What the numbers of scripts may be (script::Within): far beyond what a game uses, and well inside what the engine's
// 32 bits compute with.
inline constexpr script::Limits kPlaceLimits{-1e9, 1e9};        // m, each part of a position
inline constexpr script::Limits kSizeLimits{1e-3, 1e5};         // m: a side, a radius, a height
inline constexpr script::Limits kReachLimits{1e-6, 1e9};        // m: how far to look
inline constexpr script::Limits kRotationLimits{-1e6, 1e6};     // rad
inline constexpr script::Limits kVelocityLimits{-1e6, 1e6};     // m/s, rad/s
inline constexpr script::Limits kAccelerationLimits{-1e6, 1e6}; // m/s^2
inline constexpr script::Limits kForceLimits{-1e12, 1e12};      // N, N m, N s, N m s
inline constexpr script::Limits kMassLimits{1e-6, 1e12};        // kg
inline constexpr script::Limits kScaleLimits{1e-4, 1e4};
inline constexpr script::Limits kVolumeLimits{0.0, 8.0}; // these two are the mixer's
inline constexpr script::Limits kPitchLimits{0.125, 8.0};

// A rotation as scripts have it, a vector along the axis and as long as the angle, and back.
physics::Quat ToQuat(physics::Vec3 rotation);
physics::Vec3 ToRotation(physics::Quat q);

} // namespace air::gameplay

namespace air::script
{

template <> struct Handle<physics::BodyId>
{
    static constexpr std::string_view kName = "Body";
    static constexpr std::string_view kAbout = "A body in the physics world (air.physics).";
    static u64 Pack(physics::BodyId id) { return u64(id.value) + 1; }
    static physics::BodyId Unpack(u64 bits) { return {u32(bits - 1)}; }
};
template <> struct Handle<gameplay::CharacterId>
{
    static constexpr std::string_view kName = "Character";
    static constexpr std::string_view kAbout = "A person on foot (air.character).";
    static u64 Pack(gameplay::CharacterId id) { return id.value; }
    static gameplay::CharacterId Unpack(u64 bits) { return {u32(bits)}; }
};
template <> struct Handle<gameplay::VisualId>
{
    static constexpr std::string_view kName = "Visual";
    static constexpr std::string_view kAbout = "A thing to be seen (air.scene).";
    static u64 Pack(gameplay::VisualId id) { return id.value; }
    static gameplay::VisualId Unpack(u64 bits) { return {u32(bits)}; }
};
template <> struct Handle<gameplay::VoiceId>
{
    static constexpr std::string_view kName = "Voice";
    static constexpr std::string_view kAbout = "A sound that plays (air.audio).";
    static u64 Pack(gameplay::VoiceId id) { return id.value; }
    static gameplay::VoiceId Unpack(u64 bits) { return {u32(bits)}; }
};

template <> struct Enum<physics::Motion>
{
    using E = physics::Motion;
    static constexpr std::string_view kName = "Motion";
    static constexpr EnumValue<E> kValues[] = {
        {"static", E::Static}, {"kinematic", E::Kinematic}, {"dynamic", E::Dynamic}};
};
template <> struct Enum<physics::Layer>
{
    using E = physics::Layer;
    static constexpr std::string_view kName = "Layer";
    static constexpr EnumValue<E> kValues[] = {{"static", E::Static},       {"dynamic", E::Dynamic},
                                               {"character", E::Character}, {"vehicle", E::Vehicle},
                                               {"debris", E::Debris},       {"sensor", E::Sensor}};
};
template <> struct Enum<physics::Surface>
{
    using E = physics::Surface;
    static constexpr std::string_view kName = "Surface";
    static constexpr EnumValue<E> kValues[] = {
        {"tarmac", E::Tarmac}, {"wetTarmac", E::WetTarmac}, {"concrete", E::Concrete}, {"gravel", E::Gravel},
        {"dirt", E::Dirt},     {"grass", E::Grass},         {"sand", E::Sand},         {"wood", E::Wood},
        {"metal", E::Metal},   {"rock", E::Rock},           {"mud", E::Mud},           {"snow", E::Snow}};
};
template <> struct Enum<physics::Gait>
{
    using E = physics::Gait;
    static constexpr std::string_view kName = "Gait";
    static constexpr EnumValue<E> kValues[] = {{"walk", E::Walk}, {"jog", E::Jog}, {"sprint", E::Sprint}};
};
template <> struct Enum<physics::Footing>
{
    using E = physics::Footing;
    static constexpr std::string_view kName = "Footing";
    static constexpr EnumValue<E> kValues[] = {{"ground", E::Ground}, {"steep", E::Steep}, {"air", E::Air}};
};
template <> struct Enum<audio::Bus>
{
    using E = audio::Bus;
    static constexpr std::string_view kName = "Bus";
    static constexpr EnumValue<E> kValues[] = {{"engine", E::Engine},
                                               {"world", E::World},
                                               {"ambience", E::Ambience},
                                               {"interface", E::Interface},
                                               {"music", E::Music}};
};
template <> struct Enum<audio::Environment>
{
    using E = audio::Environment;
    static constexpr std::string_view kName = "Environment";
    static constexpr EnumValue<E> kValues[] = {{"openQuay", E::OpenQuay},
                                               {"street", E::Street},
                                               {"forest", E::Forest},
                                               {"interior", E::Interior},
                                               {"bridge", E::Bridge}};
};
template <> struct Enum<gameplay::Shape>
{
    using E = gameplay::Shape;
    static constexpr std::string_view kName = "Shape";
    static constexpr EnumValue<E> kValues[] = {
        {"box", E::Box}, {"sphere", E::Sphere}, {"capsule", E::Capsule}, {"cylinder", E::Cylinder}};
};
template <> struct Enum<gameplay::Stick>
{
    using E = gameplay::Stick;
    static constexpr std::string_view kName = "Stick";
    static constexpr EnumValue<E> kValues[] = {{"none", E::None}, {"left", E::Left}, {"right", E::Right}};
};
template <> struct Enum<gameplay::Key>
{
    using E = gameplay::Key;
    static constexpr std::string_view kName = "Key";
    // clang-format off
    static constexpr EnumValue<E> kValues[] = {
        {"A", E::A}, {"B", E::B}, {"C", E::C}, {"D", E::D}, {"E", E::E}, {"F", E::F}, {"G", E::G}, {"H", E::H},
        {"I", E::I}, {"J", E::J}, {"K", E::K}, {"L", E::L}, {"M", E::M}, {"N", E::N}, {"O", E::O}, {"P", E::P},
        {"Q", E::Q}, {"R", E::R}, {"S", E::S}, {"T", E::T}, {"U", E::U}, {"V", E::V}, {"W", E::W}, {"X", E::X},
        {"Y", E::Y}, {"Z", E::Z},
        {"0", E::Digit0}, {"1", E::Digit1}, {"2", E::Digit2}, {"3", E::Digit3}, {"4", E::Digit4}, {"5", E::Digit5},
        {"6", E::Digit6}, {"7", E::Digit7}, {"8", E::Digit8}, {"9", E::Digit9},
        {"F1", E::F1}, {"F2", E::F2}, {"F3", E::F3}, {"F4", E::F4}, {"F5", E::F5}, {"F6", E::F6}, {"F7", E::F7},
        {"F8", E::F8}, {"F9", E::F9}, {"F10", E::F10}, {"F11", E::F11}, {"F12", E::F12},
        {"Space", E::Space}, {"Enter", E::Enter}, {"Escape", E::Escape}, {"Tab", E::Tab}, {"Backspace", E::Backspace},
        {"Shift", E::Shift}, {"Control", E::Control}, {"Alt", E::Alt}, {"Left", E::Left}, {"Right", E::Right},
        {"Up", E::Up}, {"Down", E::Down},
        {"MouseLeft", E::MouseLeft}, {"MouseRight", E::MouseRight}, {"MouseMiddle", E::MouseMiddle},
        {"PadA", E::PadA}, {"PadB", E::PadB}, {"PadX", E::PadX}, {"PadY", E::PadY},
        {"PadLeftShoulder", E::PadLeftShoulder}, {"PadRightShoulder", E::PadRightShoulder},
        {"PadLeftTrigger", E::PadLeftTrigger}, {"PadRightTrigger", E::PadRightTrigger},
        {"PadStart", E::PadStart}, {"PadBack", E::PadBack}, {"PadLeft", E::PadLeft}, {"PadRight", E::PadRight},
        {"PadUp", E::PadUp}, {"PadDown", E::PadDown}, {"PadLeftStick", E::PadLeftStick},
        {"PadRightStick", E::PadRightStick}};
    // clang-format on
    static_assert(std::size(kValues) == size_t(E::Count));
};

template <> struct Record<gameplay::Control>
{
    using T = gameplay::Control;
    static constexpr std::string_view kName = "Control";
    static constexpr std::string_view kAbout =
        "What makes an action: keys and a stick, or the mouse. An action's value is a vector: x to the right, y up or "
        "forward, at most 1 long; a button is x = 0 or 1.";
    static constexpr auto kFields = std::tuple(
        Field("keys", &T::keys, "A button: any of them."), Field("left", &T::left, "x = -1"),
        Field("right", &T::right, "x = 1"), Field("down", &T::down, "y = -1"), Field("up", &T::up, "y = 1"),
        Field("stick", &T::stick, "Of a gamepad."),
        Field("mouse", &T::mouse, "The mouse's movement since it was last asked, times this. Alone.", {-1e4, 1e4}));
};
template <> struct Record<gameplay::ModelSetup>
{
    using T = gameplay::ModelSetup;
    static constexpr std::string_view kName = "Model";
    static constexpr std::string_view kAbout = "What things look like: a shape the engine makes, or a file.";
    static constexpr auto kFields = std::tuple(
        Field("shape", &T::shape, ""),
        Field("size", &T::size, "m, of the box around the shape. Capsules and cylinders stand upright.",
              gameplay::kSizeLimits),
        Field("color", &T::color, "What the shape reflects of red, green and blue.", {0.0, 1.0}),
        Field("roughness", &T::roughness, "0.5 when left out.", {0.0, 1.0}),
        Field("metallic", &T::metallic, "0 when left out.", {0.0, 1.0}),
        Field("file", &T::file, "A glTF file below the assets' folder."),
        Field("scale", &T::scale, "Of the file; 1.", gameplay::kScaleLimits),
        Field(
            "offset", &T::offset,
            "m: the shape's middle, or the file's origin, as seen from where the thing stands. A person stands on its "
            "feet, a capsule's middle is half its height above.",
            gameplay::kPlaceLimits),
        Field("count", &T::count, "How many can be shown at the same time; 1.", {0.0, 1e6}));
};
template <> struct Record<gameplay::SkySetup>
{
    using T = gameplay::SkySetup;
    static constexpr std::string_view kName = "Sky";
    static constexpr std::string_view kAbout = "The daylight.";
    static constexpr auto kFields =
        std::tuple(Field("sunElevation", &T::sunElevation, "Degrees above the horizon; below it, dusk.", {-90.0, 90.0}),
                   Field("sunAzimuth", &T::sunAzimuth, "Degrees, from +z towards +x.", {-1e6, 1e6}),
                   Field("haze", &T::haze,
                         "What floats in the air: 0.05 on a clear day, 0.3 and more where it is hazy.", {0.0, 10.0}),
                   Field("clouds", &T::clouds, "The part of the sky they cover.", {0.0, 1.0}));
};
template <> struct Record<gameplay::StageSetup>
{
    using T = gameplay::StageSetup;
    static constexpr std::string_view kName = "Scene";
    static constexpr std::string_view kAbout = "What a game wants to be seen, made before it starts.";
    static constexpr auto kFields = std::tuple(
        Field("level", &T::level, "What never moves: a glTF file below the assets' folder, or a built-in scene."),
        Field("solidLevel", &T::solidLevel, "Bodies stand on the level and bump into it; true."),
        Field("models", &T::models, "What air.scene.show can show, by name."),
        Field("sky", &T::sky, "The daylight; what is left out is the level's own, or a clear day's."),
        Field("parameters", &T::parameters, "The renderer's, as its command line and editor name them."));
};
template <> struct Record<gameplay::VoiceSetup>
{
    using T = gameplay::VoiceSetup;
    static constexpr std::string_view kName = "Sound";
    static constexpr std::string_view kAbout = "How a sound is played.";
    static constexpr auto kFields = std::tuple(
        Field("position", &T::position, "Where it sounds. Without it and `body`: everywhere.", gameplay::kPlaceLimits),
        Field("body", &T::body, "It moves with this body, and ends with it when it goes round."),
        Field("volume", &T::volume, "1 when left out.", gameplay::kVolumeLimits),
        Field("pitch", &T::pitch, "1; 2 is an octave up and twice as fast.", gameplay::kPitchLimits),
        Field("loop", &T::loop, "It goes round until it is stopped."), Field("bus", &T::bus, "\"world\""),
        Field("reach", &T::reach, "m: as loud as `volume` up to here, softer beyond; 1.", {0.1, 1000.0}));
};
template <> struct Record<gameplay::Touch>
{
    using T = gameplay::Touch;
    static constexpr std::string_view kName = "BodyTouch";
    static constexpr std::string_view kAbout = "Two bodies met or parted, as seen from one that asked for it.";
    static constexpr auto kFields = std::tuple(
        Required("body", &T::body, ""), Required("otherBody", &T::otherBody, ""),
        Required("owner", &T::owner, "The id of the entity `body` belongs to; 0: none."),
        Required("otherOwner", &T::otherOwner, "The same of `otherBody`."),
        Required("began", &T::began, "They met. Else they parted, and the rest is zero."),
        Required("point", &T::point, "Where."), Required("normal", &T::normal, "From `body` towards `otherBody`."),
        Required("relativeVelocity", &T::relativeVelocity, "Of `otherBody` against `body` before they met, m/s."),
        Required("impulse", &T::impulse, "How hard, N s."), Required("surface", &T::surface, "Of `otherBody`."));
};

} // namespace air::script
