#include "TestFramework.h"

#include "air/audio/Wav.h"
#include "air/core/TaskSystem.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace air::audio;

namespace
{
using Clock = std::chrono::steady_clock;

// Each test owns its directory, including in parallel invocations of the executable.
struct TempWave
{
    std::filesystem::path dir = std::filesystem::temp_directory_path() /
                                ("air-audio-" + std::to_string(Clock::now().time_since_epoch().count()));
    std::filesystem::path path = dir / "probe.wav";
    bool owned = std::filesystem::create_directory(dir);
    ~TempWave()
    {
        if (owned)
        {
            std::error_code error;
            std::filesystem::remove(path, error);
            std::filesystem::remove(dir, error);
        }
    }
};
} // namespace

TEST(Audio_RingPreservesOrderAcrossWrapAndOverflow)
{
    SnapshotQueue<unsigned, 3> queue;
    unsigned value = 0;
    EXPECT(!queue.Pop(value));
    for (unsigned n = 0; n < 500; ++n)
    {
        EXPECT(queue.Push(n) && queue.Push(n + 1) && queue.Push(n + 2));
        EXPECT(!queue.Push(n + 3));
        for (unsigned i = 0; i < 3; ++i)
            EXPECT(queue.Pop(value) && value == n + i);
        EXPECT(!queue.Pop(value));
    }
    // A flooded parameter queue can recover after the next audio pass.
    Mixer mixer;
    unsigned accepted = 0;
    while (accepted < 8192 && mixer.SetBus(Bus::Music, .5f))
        ++accepted;
    EXPECT(accepted >= 64 && accepted < 8192);
    float pair[2];
    mixer.Render(pair, 1);
    EXPECT(mixer.SetBus(Bus::Music, 1.f));
}

TEST(Audio_GameAndMixerHandoff)
{
    struct State
    {
        unsigned id;
        unsigned mirror;
        unsigned duplicate[8];
    };
    SnapshotQueue<State, 13> queue;
    const unsigned count = 100000;
    air::TaskSystem tasks(1);
    const auto timeout = Clock::now() + std::chrono::seconds(8);
    auto producer = tasks.Launch("Audio test producer",
                                 [&]
                                 {
                                     for (unsigned i = 0; i < count; ++i)
                                     {
                                         State state{i, ~i, {}};
                                         for (auto& value : state.duplicate)
                                             value = i;
                                         while (!queue.Push(state))
                                             if (Clock::now() > timeout)
                                                 return;
                                     }
                                 });
    bool ordered = true;
    unsigned read = 0;
    while (read < count)
    {
        State state{};
        if (!queue.Pop(state))
        {
            if (Clock::now() > timeout)
                break;
            continue;
        }
        ordered &= state.id == read && state.mirror == ~read;
        for (auto value : state.duplicate)
            ordered &= value == read;
        ++read;
    }
    producer.Wait();
    EXPECT(read == count && ordered);
    std::printf("  %u complete snapshots read in order\n", read);
}

TEST(Audio_ResamplesClipAcrossLoop)
{
    const float data[] = {0, 1, 0, -1};
    Clip looping(data, 24000, true);
    float out[12];
    looping.Generate(out, 3, 1);
    looping.Generate(out + 3, 9, 1);
    const float expected[] = {0, .5f, 1, .5f, 0, -.5f, -1, -.5f, 0, .5f, 1, .5f};
    for (size_t i = 0; i < 12; ++i)
        EXPECT(out[i] == expected[i]);
    Clip oneShot(data);
    oneShot.Generate(out, 12, 2);
    EXPECT(out[0] == 0 && out[1] == 0 && out[11] == 0);
    Clip empty({}, kSampleRate, true);
    empty.Generate(out, 12, 1);
    for (float sample : out)
        EXPECT(sample == 0);
}

TEST(Audio_StreamsBoundedPCMThroughPacketAndLoopBoundaries)
{
    TempWave file;
    EXPECT(file.owned);
    if (!file.owned)
        return;
    const unsigned frames = 44117;
    std::vector<float> input(frames * 2);
    for (unsigned i = 0; i < frames; ++i)
    {
        input[2 * i] = std::sin(.03f * i) * .7f;
        input[2 * i + 1] = std::cos(.05f * i) * .3f;
    }
    EXPECT(WriteWav(file.path, input));
    EXPECT(std::filesystem::file_size(file.path) == 44 + input.size() * 2);
    std::vector<float> whole;
    unsigned rate = 0;
    EXPECT(ReadWav(file.path, whole, rate));
    EXPECT(whole.size() == frames && rate == kSampleRate);
    WavInfo info;
    EXPECT(ReadWavInfo(file.path, info));
    EXPECT(info.channels == 2 && info.frames == frames && info.sampleRate == kSampleRate);
    EXPECT(std::abs(whole[1234] - .5f * (input[2468] + input[2469])) < .00005f);
    WavStream sound;
    EXPECT(sound.Open(file.path, true));
    std::array<float, 481> result{};
    float error = 0;
    for (unsigned block = 0; block < 240; ++block)
    {
        if (block % 6 == 0)
            sound.Pump();
        sound.Generate(result.data(), unsigned(result.size()), 1);
        for (size_t i = 0; i < result.size(); ++i)
        {
            const size_t at = 2 * ((block * result.size() + i) % frames);
            error = std::max(error, std::abs(result[i] - .5f * (input[at] + input[at + 1])));
        }
    }
    std::printf("  WAV loop maximum error %.8f, %u underruns\n", error, sound.Underruns());
    EXPECT(error < .00005f && sound.Underruns() == 0);
    for (unsigned i = 0; i < 40; ++i)
        sound.Generate(result.data(), unsigned(result.size()), 1);
    EXPECT(sound.Underruns() > 0);
    sound.Pump();
    sound.Generate(result.data(), unsigned(result.size()), 1);
    sound.Generate(result.data(), unsigned(result.size()), 1);
    EXPECT(std::abs(result[0]) + std::abs(result[1]) > 0);
}

TEST(Audio_RejectsCorruptWaveAndPadsEndWithSilence)
{
    TempWave file;
    EXPECT(file.owned);
    if (!file.owned)
        return;
    WavStream sound;
    const float invalid[] = {0, 0, 1};
    EXPECT(!WriteWav(file.path, invalid));
    const float samples[] = {1.f, -1.f, .5f, .5f, std::numeric_limits<float>::infinity(), 0};
    EXPECT(WriteWav(file.path, samples));
    {
        WavStream shortClip;
        EXPECT(shortClip.Open(file.path));
        float block[32];
        shortClip.Generate(block, 32, 1);
        EXPECT(block[0] == 0 && std::abs(block[1] - .5f) < .00005f);
        for (unsigned i = 2; i < 32; ++i)
            EXPECT(block[i] == 0);
        EXPECT(shortClip.Underruns() == 0);
    }
    std::filesystem::resize_file(file.path, 45);
    EXPECT(!sound.Open(file.path));
    std::vector<float> whole;
    unsigned rate = 0;
    EXPECT(!ReadWav(file.path, whole, rate));
    WavInfo info;
    EXPECT(!ReadWavInfo(file.path, info));
    std::ofstream(file.path, std::ios::binary).write("RIFF\xff\xff\xff\xffWAVE", 12);
    EXPECT(!sound.Open(file.path));
}

TEST(Audio_StarvedStreamFadesOutAndResumes)
{
    TempWave file;
    EXPECT(file.owned);
    if (!file.owned)
        return;
    const float samples[] = {.5f, .5f};
    EXPECT(WriteWav(file.path, samples));
    WavStream sound;
    EXPECT(sound.Open(file.path, true));
    float previous = .5f;
    float delta = 0;
    for (unsigned block = 0; block < 45; ++block)
    {
        if (block == 40)
            sound.Pump();
        float out[kBlockFrames];
        sound.Generate(out, kBlockFrames, 1);
        for (float sample : out)
        {
            delta = std::max(delta, std::abs(sample - previous));
            previous = sample;
        }
        if (block == 39)
            EXPECT(previous == 0);
    }
    EXPECT(sound.Underruns() > 0 && delta < .003f && previous > .49f);
}
