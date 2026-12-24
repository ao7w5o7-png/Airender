#include "air/gameplay/Sounds.h"

#include "air/audio/Wav.h"
#include "air/script/Source.h"

#include <algorithm>

namespace air::gameplay
{

namespace
{

// Longer sounds are read from their file while they play.
constexpr double kLongestInMemory = 10.0; // s

audio::Vec3 ToAudio(Vec3 v)
{
    return {v.x, v.y, v.z};
}

} // namespace

struct Sounds::File
{
    std::filesystem::path path;
    std::vector<float> samples; // empty for a stream
    unsigned rate = 0;
    double seconds = 0.0; // 0: it cannot be read
    bool stream = false;
};

struct Sounds::Voice
{
    std::unique_ptr<audio::Generator> generator;
    audio::WavStream* stream = nullptr; // the generator, where it is one
    audio::VoiceParams params;
    std::optional<physics::BodyId> body;
    double left = 0.0; // s of the file
    bool loop = false;
    bool playing = false;
    // For the mixer, which takes only so many commands at a time.
    bool start = false, change = false, stop = false;
    // Of the place, whichever voice has it: the mixer was told to start something here and not yet to stop.
    bool sounding = false;
    u32 generation = 0;
};

Sounds::Sounds(std::filesystem::path assets, audio::Mixer* mixer)
    : mAssets(std::move(assets)), mMixer(mixer), mVoices(audio::kVoices)
{
}

Sounds::~Sounds() = default;

Sounds::File* Sounds::Load(const std::string& name)
{
    const auto known = mFiles.find(name);
    if (known != mFiles.end())
    {
        return known->second->seconds > 0.0 ? known->second.get() : nullptr;
    }
    std::unique_ptr<File>& file = mFiles[name];
    file = std::make_unique<File>();
    file->path = mAssets / name;
    audio::WavInfo info;
    if (!script::IsInside(name) || !audio::ReadWavInfo(file->path, info))
    {
        return nullptr; // and is not looked for again
    }
    file->stream = info.Seconds() > kLongestInMemory;
    if (file->stream || audio::ReadWav(file->path, file->samples, file->rate))
    {
        file->seconds = info.Seconds();
    }
    return file->seconds > 0.0 ? file.get() : nullptr;
}

const Sounds::Voice* Sounds::Find(VoiceId voice) const
{
    const u32 slot = voice.value % audio::kVoices;
    const Voice& found = mVoices[slot];
    return found.playing && found.generation == voice.value / audio::kVoices ? &found : nullptr;
}

std::optional<VoiceId> Sounds::Play(const std::string& name, const VoiceSetup& setup, const physics::World& world)
{
    const File* file = Load(name);
    if (!file)
    {
        return std::nullopt;
    }
    // A free voice, else the one that would end first.
    const auto rank = [](const Voice& voice) { return !voice.playing ? -1.0 : voice.loop ? 1e30 : voice.left; };
    const auto best = std::min_element(mVoices.begin(), mVoices.end(),
                                       [&](const Voice& a, const Voice& b) { return rank(a) < rank(b); });
    if (best->playing && best->loop)
    {
        return std::nullopt;
    }
    Voice& voice = *best;
    if (voice.generator && !voice.start) // else the mixer has never heard of it
    {
        mRetired.push_back(std::move(voice.generator));
    }
    const u32 slot = u32(best - mVoices.begin());
    const u32 generation = voice.generation + 1;
    const bool sounding = voice.sounding;
    voice = {};
    voice.generation = generation;
    voice.sounding = sounding;
    voice.params = {.bus = setup.bus, .gain = setup.volume, .pitch = setup.pitch, .referenceDistance = setup.reach};
    voice.body = setup.body;
    if (setup.position || setup.body)
    {
        voice.params.spatial = true;
        voice.params.position = ToAudio(setup.body ? world.State(*setup.body).position : *setup.position);
    }
    voice.left = file->seconds;
    voice.loop = setup.loop;
    voice.playing = true;
    if (mMixer)
    {
        if (file->stream)
        {
            auto stream = std::make_unique<audio::WavStream>();
            stream->Open(file->path, setup.loop);
            voice.stream = stream.get();
            voice.generator = std::move(stream);
        }
        else
        {
            voice.generator = std::make_unique<audio::Clip>(file->samples, file->rate, setup.loop);
        }
        voice.start = true;
    }
    return VoiceId{generation * audio::kVoices + slot};
}

void Sounds::Stop(VoiceId id)
{
    if (Voice* voice = Find(id))
    {
        voice->playing = false;
        voice->stop = true;
    }
}

u32 Sounds::GetPlayingCount() const
{
    return u32(std::count_if(mVoices.begin(), mVoices.end(), [](const Voice& voice) { return voice.playing; }));
}

void Sounds::SetVolume(VoiceId id, float volume)
{
    if (Voice* voice = Find(id))
    {
        voice->params.gain = volume;
        voice->change = true;
    }
}

void Sounds::SetPitch(VoiceId id, float pitch)
{
    if (Voice* voice = Find(id))
    {
        voice->params.pitch = pitch;
        voice->change = true;
    }
}

void Sounds::SetPosition(VoiceId id, Vec3 position)
{
    if (Voice* voice = Find(id))
    {
        voice->body.reset();
        voice->params.spatial = true;
        voice->params.position = ToAudio(position);
        voice->params.velocity = {};
        voice->change = true;
    }
}

void Sounds::SetBusVolume(audio::Bus bus, float volume)
{
    mBusVolumes[bus] = volume;
}

void Sounds::SetEnvironment(audio::Environment place)
{
    mEnvironment = place;
}

void Sounds::Step(const physics::World& world, float seconds)
{
    for (Voice& voice : mVoices)
    {
        if (!voice.playing)
        {
            continue;
        }
        voice.left -= double(seconds) * voice.params.pitch;
        const bool alone = voice.body && !world.IsValid(*voice.body);
        if (voice.loop ? alone : voice.left <= 0.0)
        {
            voice.playing = false;
            voice.stop = true;
        }
        else if (voice.body && !alone)
        {
            const physics::BodyState state = world.State(*voice.body);
            voice.params.position = ToAudio(state.position);
            voice.params.velocity = ToAudio(state.velocity);
            voice.change = true;
        }
    }
}

void Sounds::Update(Vec3 ear, Vec3 forward)
{
    if (!mMixer)
    {
        return;
    }
    // Before the mixer is told anything new: it answers for a generator once it has heard all it was told.
    std::erase_if(mRetired, [&](const std::unique_ptr<audio::Generator>& old) { return mMixer->IsIdle(*old); });
    // A full queue refuses: what it did not take is told at the next picture.
    mMixer->SetListener({.position = ToAudio(ear), .forward = ToAudio(forward)});
    std::erase_if(mBusVolumes, [&](const auto& bus) { return mMixer->SetBus(bus.first, bus.second); });
    if (mEnvironment && mMixer->SetEnvironment(*mEnvironment))
    {
        mEnvironment.reset();
    }
    for (unsigned slot = 0; slot < audio::kVoices; ++slot)
    {
        Voice& voice = mVoices[slot];
        if (voice.stream)
        {
            voice.stream->Pump();
        }
        if (voice.stop)
        {
            // A sound that was over before the mixer heard of it is never started; the one that had its place before it
            // may still go on.
            voice.sounding = voice.sounding && !mMixer->Stop(slot);
            voice.stop = voice.sounding;
            voice.start = voice.change = false;
        }
        else if (voice.start)
        {
            voice.start = !mMixer->Start(slot, *voice.generator, voice.params);
            voice.sounding = voice.sounding || !voice.start;
            voice.change = false;
        }
        else if (voice.change)
        {
            voice.change = !mMixer->SetVoice(slot, voice.params);
        }
    }
}

void Sounds::StopAll()
{
    for (Voice& voice : mVoices)
    {
        voice.stop = voice.stop || voice.playing;
        voice.playing = false;
    }
}

} // namespace air::gameplay
