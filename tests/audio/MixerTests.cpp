#include "TestFramework.h"

#include "air/audio/Mixer.h"
#include "air/audio/Output.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <limits>
#ifdef _WIN32
#include <windows.h>
#endif

using namespace air::audio;

namespace
{
using Block = std::array<float, kBlockFrames * 2>;

// Time charged to this core excludes descheduling while other builds run. Windows accounts
// CPU time in coarse ticks, so measure batches as well as reporting individual wall times.
double CpuMicros()
{
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user))
        return -1;
    const auto micros = [](FILETIME t) { return (double(t.dwHighDateTime) * 4294967296.0 + t.dwLowDateTime) * 0.1; };
    return micros(kernel) + micros(user);
#else
    return double(std::clock()) * (1.e6 / CLOCKS_PER_SEC);
#endif
}

struct Constant final : Generator
{
    float value = .5f;
    float ratio = 0;
    unsigned generated = 0;
    void Generate(float* out, unsigned frames, float pitch) noexcept override
    {
        std::fill_n(out, frames, value);
        ratio = pitch;
        generated += frames;
    }
};

struct Saw final : Generator
{
    float phase = 0;
    void Generate(float* out, unsigned frames, float pitch) noexcept override
    {
        const float step = 150.f / kSampleRate * pitch;
        for (unsigned i = 0; i < frames; ++i)
        {
            phase += step;
            if (phase >= 1)
                phase -= 1;
            out[i] = phase - .5f;
        }
    }
};

float Energy(const Block& block)
{
    float sum = 0;
    for (float x : block)
        sum += x * x;
    return sum;
}

float PeakDelta(const Block& block)
{
    float delta = 0;
    for (size_t i = 2; i < block.size(); ++i)
        delta = std::max(delta, std::abs(block[i] - block[i - 2]));
    return delta;
}
} // namespace

TEST(Mixer_RampsAcrossArbitraryBlockBoundaries)
{
    Constant source;
    Constant replacement;
    replacement.value = -.5f;
    Mixer mixer;
    Block block{};
    EXPECT(!mixer.Start(kVoices, source));
    EXPECT(!mixer.SetBus(Bus::Count, 1));
    EXPECT(mixer.Start(0, source, {.pan = -1, .send = 0}));
    // A source begins immediately, even with a 1-frame pull. It reaches unity in four ms.
    for (unsigned i = 0; i < kBlockFrames; ++i)
        mixer.Render(block.data() + 2 * i, 1);
    EXPECT(block[0] > 0 && block[0] < .003f && block[1] == 0);
    EXPECT(std::abs(block[2 * 191] - .5f) < 1.e-5f);
    EXPECT(PeakDelta(block) < .003f);
    EXPECT(mixer.Start(0, replacement, {.pan = -1, .send = 0}));
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(block[0] > .49f && block[block.size() - 2] == -.5f);
    EXPECT(PeakDelta(block) < .006f);
    EXPECT(mixer.Stop(0));
    mixer.Render(block.data(), 80);
    mixer.Render(block.data() + 160, kBlockFrames - 80);
    EXPECT(block[0] < -.49f && PeakDelta(block) < .003f);
    EXPECT(block[2 * 191] == 0 && block.back() == 0);
    EXPECT(replacement.generated == kBlockFrames + 192);
    std::printf("  stopping first frame %.6f, 192-frame fade, greatest stopping delta %.6f\n", block[0],
                PeakDelta(block));
}

TEST(Mixer_BusGainDistancePanAndDoppler)
{
    Constant source;
    Mixer mixer;
    Block block{};
    VoiceParams params{
        .bus = Bus::Engine, .gain = .8f, .send = 0, .spatial = true, .position = {4, 0, 0}, .velocity = {-20, 0, 0}};
    EXPECT(mixer.Start(4, source, params));
    EXPECT(mixer.SetListener({.velocity = {10, 0, 0}}));
    EXPECT(mixer.SetBus(Bus::Engine, .5f));
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(std::abs(source.ratio - 353.f / 323.f) < .00001f);
    EXPECT(std::abs(block[958] - .05f) < .00001f && block[959] == 0);
    std::printf("  approaching %.5fx, left gain %.5f, right gain %.5f\n", source.ratio, block[958] * 2, block[959] * 2);
    params.position = {-4, 0, 0};
    mixer.SetVoice(4, params);
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(std::abs(source.ratio - 333.f / 363.f) < .00001f);
    EXPECT(std::abs(block[958]) < .00001f && std::abs(block[959] - .05f) < .00001f);
    params.spatial = false;
    mixer.SetVoice(4, params);
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(std::abs(block[958] * block[958] + block[959] * block[959] - .04f) < .00001f);
    mixer.SetBus(Bus::Engine, 0);
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(block[958] == 0 && block[959] == 0);
    EXPECT(PeakDelta(block) < .001f);
}

TEST(Mixer_OcclusionAndAirLoss)
{
    const float samples[] = {.3f, -.3f};
    Clip alternating(samples, kSampleRate, true);
    Mixer mixer;
    Block block{};
    VoiceParams p{.send = 0};
    mixer.Start(0, alternating, p);
    mixer.Render(block.data(), kBlockFrames);
    const float clear = Energy(block);
    p.occlusion = 1;
    mixer.SetVoice(0, p);
    mixer.Render(block.data(), kBlockFrames);
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(Energy(block) < clear * .002f);
    p.occlusion = 0;
    p.spatial = true;
    p.position = {0, 0, 100};
    mixer.SetVoice(0, p);
    mixer.Render(block.data(), kBlockFrames);
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(Energy(block) * 10000 < clear * .6f);
}

TEST(Mixer_ReverbDecaysToSilenceWithoutSubnormals)
{
    for (auto place :
         {Environment::OpenQuay, Environment::Street, Environment::Forest, Environment::Interior, Environment::Bridge})
    {
        Constant source;
        Mixer mixer;
        Block block{};
        mixer.SetEnvironment(place);
        mixer.Start(0, source, {.send = .5f});
        mixer.Render(block.data(), kBlockFrames);
        mixer.Stop(0);
        NullOutput(mixer).Advance(kBlockFrames * 3);
        mixer.Render(block.data(), kBlockFrames);
        EXPECT(Energy(block) > 0);
        NullOutput(mixer).Advance(kSampleRate * 15);
        mixer.Render(block.data(), kBlockFrames);
        EXPECT(std::all_of(block.begin(), block.end(), [](float x) { return x == 0; }));
    }
}

TEST(Mixer_LinkedLimiterAndInvalidInput)
{
    Mixer mixer;
    Block block{};
    auto direct = [](void*, float* out, unsigned count) noexcept
    {
        for (unsigned i = 0; i < count; ++i)
        {
            out[2 * i] = 8;
            out[2 * i + 1] = 4;
        }
    };
    mixer.SetCallback(nullptr, direct);
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(std::abs(block[0] - .98f) < 1.e-5f && std::abs(block[1] - .49f) < 1.e-5f);
    Constant bad;
    bad.value = std::numeric_limits<float>::quiet_NaN();
    mixer.SetCallback(nullptr, nullptr);
    mixer.Start(0, bad);
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(Energy(block) == 0);
    bad.value = std::numeric_limits<float>::denorm_min();
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(Energy(block) == 0);
}

TEST(Mixer_ReplayAndNullPullAgree)
{
    Saw a, b;
    Mixer first, second;
    first.Start(0, a, {.pitch = 1.25f});
    second.Start(0, b, {.pitch = 1.25f});
    Block p{}, q{};
    for (unsigned i = 0; i < 20; ++i)
        first.Render(p.data(), kBlockFrames);
    NullOutput(second).Advance(20 * kBlockFrames);
    first.Render(p.data(), kBlockFrames);
    second.Render(q.data(), kBlockFrames);
    EXPECT(p == q && Energy(p) > .1f);
    Output unopened;
    unopened.SetPaused(true);
    unopened.Close();
    EXPECT(!unopened.Running() && unopened.LatencyMs() == 0);
}

TEST(Mixer_SixtyFourVoicesBudget)
{
    std::array<Saw, kVoices> sources{};
    Mixer mixer;
    Block block{};
    mixer.SetEnvironment(Environment::Bridge);
    for (unsigned i = 0; i < kVoices; ++i)
    {
        const VoiceParams params{.bus = Bus(i % unsigned(Bus::Count)),
                                 .gain = .08f,
                                 .pitch = .5f + .031f * i,
                                 .send = .3f,
                                 .occlusion = .1f * float(i % 5),
                                 .spatial = true,
                                 .position = {float(i % 9) - 4, 0, float(i % 7) + 1},
                                 .velocity = {.1f * i, 0, 3}};
        EXPECT(mixer.Start(i, sources[i], params));
    }
    NullOutput(mixer).Advance(kBlockFrames * 20);
    using Clock = std::chrono::steady_clock;
    constexpr unsigned kBatch = 200;
    constexpr unsigned kGroups = 6;
    std::array<double, kBatch * kGroups> micros{};
    double total = 0, charged = 0, worst = 0;
    for (unsigned batch = 0; batch < kGroups; ++batch)
    {
        const double cpuStart = CpuMicros();
        for (unsigned sample = 0; sample < kBatch; ++sample)
        {
            const auto begin = Clock::now();
            mixer.Render(block.data(), kBlockFrames);
            const double elapsed = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            micros[batch * kBatch + sample] = elapsed;
            total += elapsed;
        }
        const double cpu = CpuMicros() - cpuStart;
        charged += cpu;
        worst = std::max(worst, cpu / kBatch);
    }
    std::sort(micros.begin(), micros.end());
    std::printf("  64 spatial oscillators, five buses, bridge reverb, limiter. us/10 ms mean %.2f, "
                "p50 %.2f, p95 %.2f, p99 %.2f, max %.2f\n",
                total / micros.size(), micros[micros.size() / 2], micros[micros.size() * 95 / 100],
                micros[micros.size() * 99 / 100], micros.back());
    std::printf("  CPU us/block %.2f, worst 200-block group %.2f\n", charged / micros.size(), worst);
    EXPECT(Energy(block) > .0001f);
#if defined(NDEBUG) && !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__) // they take their own time
    // One millisecond of one core per block. Wall time includes OS preemption and must also meet
    // the device's quantum at p95.
    EXPECT(charged > 0 && worst < 1000.);
    EXPECT(micros[micros.size() * 95 / 100] < 10000.);
#endif
}

TEST(Mixer_DeviceRequestsOnlyTheDeficitAndRecyclesCompletedPackets)
{
    struct Host
    {
        unsigned count = 0;
        unsigned total = 0;
        bool reject = false;
        std::array<void*, 12> tokens{};
        std::array<const float*, 12> starts{};
    } host;
    const auto submit = [](void* context, const float* stereo, unsigned size, void* token) noexcept
    {
        auto& h = *static_cast<Host*>(context);
        if (h.reject || h.count >= h.tokens.size())
            return false;
        h.tokens[h.count] = token;
        h.starts[h.count] = stereo;
        ++h.count;
        h.total += size;
        return true;
    };
    Constant source;
    Mixer mixer;
    mixer.Start(0, source);
    detail::OutputBuffers buffers;
    const unsigned bytes = 2 * sizeof(float) * kBlockFrames;
    EXPECT(buffers.Fill(mixer, 0, &host, submit));
    EXPECT(host.count == 0 && source.generated == 0);
    EXPECT(buffers.Fill(mixer, bytes + 8, &host, submit));
    EXPECT(host.count == 2 && host.total == bytes + 8 && source.generated == kBlockFrames + 1);
    const float first = host.starts[0][0];
    EXPECT(first > 0 && first < .003f && host.starts[0] != host.starts[1]);
    EXPECT(buffers.Fill(mixer, 4 * bytes, &host, submit));
    EXPECT(!buffers.Fill(mixer, bytes, &host, submit));
    EXPECT(host.count == 6 && host.starts[0][0] == first);
    detail::OutputBuffers::Release(host.tokens[1]);
    host.reject = true;
    EXPECT(!buffers.Fill(mixer, bytes, &host, submit));
    host.reject = false;
    EXPECT(buffers.Fill(mixer, bytes, &host, submit));
    EXPECT(host.starts[6] == host.starts[1] && host.starts[0][0] == first);
    buffers.Flush();
    EXPECT(buffers.Fill(mixer, bytes, &host, submit));
    std::printf("  packet tests passed, first output frame %.6f at 48 kHz\n", first);
}

TEST(Mixer_RestartDuringCrossfadeKeepsOneClockPerSource)
{
    Constant primary, other;
    Mixer mixer;
    Block block{};
    mixer.Start(0, primary);
    mixer.Render(block.data(), kBlockFrames);
    mixer.Start(0, other);
    mixer.Render(block.data(), 20);
    mixer.Start(0, primary);
    mixer.Render(block.data(), kBlockFrames);
    EXPECT(primary.generated == kBlockFrames * 2 + 20);
    EXPECT(other.generated == 20 + 192);
}

TEST(Audio_Mixer_SaysWhenAGeneratorMayGo)
{
    Mixer mixer;
    Block out;
    Constant first, second, never;
    EXPECT(mixer.IsIdle(first));
    EXPECT(mixer.Start(3, first));
    EXPECT(!mixer.IsIdle(first)); // the command that names it has not been read
    mixer.Render(out.data(), kBlockFrames);
    EXPECT(!mixer.IsIdle(first));
    EXPECT(mixer.IsIdle(never));
    // Another takes the slot: the first is faded out before it is let go.
    EXPECT(mixer.Start(3, second));
    EXPECT(!mixer.IsIdle(never)); // a command nobody has read could name it
    mixer.Render(out.data(), 16);
    EXPECT(!mixer.IsIdle(first) && !mixer.IsIdle(second));
    for (int i = 0; i < 20; ++i)
    {
        mixer.Render(out.data(), kBlockFrames);
    }
    EXPECT(mixer.IsIdle(first) && !mixer.IsIdle(second));
    EXPECT(mixer.Stop(3));
    for (int i = 0; i < 20; ++i)
    {
        mixer.Render(out.data(), kBlockFrames);
    }
    EXPECT(mixer.IsIdle(second));
}
