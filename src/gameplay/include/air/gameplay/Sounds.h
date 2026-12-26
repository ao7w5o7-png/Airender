#pragma once

// The sounds a game plays (air.audio): files that sound once or go round, at a place, with a body, or everywhere. What
// plays follows the game's own time, so a game sounds the same to its rules with a loudspeaker, in a test and in a
// replay; a mixer is only told.

#include "air/audio/Mixer.h"
#include "air/physics/World.h"

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace air::gameplay
{

using physics::Vec3;

struct VoiceId
{
    u32 value = 0;

    bool operator==(const VoiceId&) const = default;
};

struct VoiceSetup
{
    std::optional<Vec3> position;        // where it sounds; without it and a body: everywhere
    std::optional<physics::BodyId> body; // it moves with this, and ends with it when it goes round
    float volume = 1.0f;
    float pitch = 1.0f; // 2: an octave up, twice as fast
    bool loop = false;
    audio::Bus bus = audio::Bus::World;
    float reach = 1.0f; // m: as loud as `volume` up to here, softer beyond
};

class Sounds
{
public:
    // Files are found below `assets`. Without a mixer nothing is heard. One that is given is rendered (Mixer::Render)
    // while this lives, or what it was told piles up, and its output is closed before this goes: it borrows the sounds.
    Sounds(std::filesystem::path assets, audio::Mixer* mixer);
    ~Sounds();
    Sounds(const Sounds&) = delete;
    Sounds& operator=(const Sounds&) = delete;

    // Empty: the file cannot be read, or all voices are taken by sounds that go round. Otherwise the sound that ends
    // first gives way.
    std::optional<VoiceId> Play(const std::string& file, const VoiceSetup& setup, const physics::World& world);
    void Stop(VoiceId voice);
    bool IsPlaying(VoiceId voice) const { return Find(voice) != nullptr; }
    u32 GetPlayingCount() const;
    // Generators of sounds that gave way, kept until the mixer has let go of them.
    u32 GetRetiredCount() const { return u32(mRetired.size()); }
    void SetVolume(VoiceId voice, float volume);
    void SetPitch(VoiceId voice, float pitch);
    void SetPosition(VoiceId voice, Vec3 position);
    void SetBusVolume(audio::Bus bus, float volume);
    void SetEnvironment(audio::Environment place);

    // Moves on by a step: voices end, and follow their bodies.
    void Step(const physics::World& world, float seconds);
    // Tells the mixer what has changed, from where the ear is. Once a picture.
    void Update(Vec3 ear, Vec3 forward);
    void StopAll();

private:
    struct File;
    struct Voice;

    const Voice* Find(VoiceId voice) const;
    Voice* Find(VoiceId voice) { return const_cast<Voice*>(std::as_const(*this).Find(voice)); }
    File* Load(const std::string& name);

    std::filesystem::path mAssets;
    audio::Mixer* mMixer;
    std::map<std::string, std::unique_ptr<File>, std::less<>> mFiles;
    std::vector<Voice> mVoices; // one per voice of the mixer
    std::vector<std::unique_ptr<audio::Generator>> mRetired;
    std::map<audio::Bus, float> mBusVolumes; // to be told
    std::optional<audio::Environment> mEnvironment;
};

} // namespace air::gameplay
