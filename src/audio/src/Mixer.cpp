#include "air/audio/Mixer.h"

#include <algorithm>
#include <cmath>

namespace air::audio
{
namespace
{
constexpr float kPi = 3.14159265f;
constexpr float kSoundSpeed = 343.0f;
constexpr unsigned kRamp = kSampleRate / 250; // 4 ms
constexpr unsigned kMaxCommands = 1024;
constexpr unsigned kBuses = unsigned(Bus::Count);

float Limit(float v, float low, float high, float fallback = 0) noexcept
{
    return std::isfinite(v) ? std::clamp(v, low, high) : fallback;
}

// A faulty source cannot pollute other voices or leave a filter running indefinitely at subnormal levels.
float Clean(float x) noexcept
{
    const float magnitude = std::abs(x);
    return magnitude > 1.0e-18f && magnitude < 1.0e8f ? x : 0;
}

float Dot(Vec3 a, Vec3 b) noexcept
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 Unit(Vec3 v) noexcept
{
    const float norm = std::sqrt(Dot(v, v));
    return norm > 1.e-6f && std::isfinite(norm) ? Vec3{v.x / norm, v.y / norm, v.z / norm} : Vec3{};
}

struct Gains
{
    float left = 0, right = 0, wet = 0, filter = 1;
    bool operator==(const Gains&) const = default;
};

struct Voice
{
    Generator* generator = nullptr;
    VoiceParams params;
    Gains current, target, change;
    unsigned remaining = 0;
    float memory = 0;
    bool stopping = false;
};

struct Spatial
{
    Gains gains;
    float ratio;
};

Spatial Locate(const VoiceParams& params, const Listener& listener, Vec3 right, float bus) noexcept
{
    const float obscured = Limit(params.occlusion, 0, 1);
    float pan = Limit(params.pan, -1, 1);
    float gain = Limit(params.gain, 0, 8) * bus * (1 - .75f * obscured);
    float ratio = Limit(params.pitch, .125f, 8, 1);
    float range = 0;
    if (params.spatial)
    {
        const Vec3 r{params.position.x - listener.position.x, params.position.y - listener.position.y,
                     params.position.z - listener.position.z};
        const float reference = Limit(params.referenceDistance, .1f, 1000, 1);
        const float distance = Limit(std::sqrt(Dot(r, r)), 0, 1.e6f, 1.e6f);
        range = std::max(0.f, distance - reference);
        gain *= reference / (reference + range);
        const Vec3 direction = Unit(r);
        pan = Limit(pan + Dot(direction, right), -1, 1);
        const float receiver = Limit(Dot(listener.velocity, direction), -250, 250);
        const float source = Limit(Dot(params.velocity, direction), -250, 250);
        ratio *= (kSoundSpeed + receiver) / (kSoundSpeed + source);
    }
    const float theta = (pan + 1) * (.25f * kPi);
    const float cutoff = std::max(300.f, 20000.0f * std::exp(-3.2f * obscured) / (1 + .014f * range));
    const float filter = obscured == 0 && range == 0 ? 1 : 1 - std::exp((-2 * kPi / kSampleRate) * cutoff);
    return {{gain * std::cos(theta), gain * std::sin(theta), gain * Limit(params.send, 0, 1), filter},
            std::clamp(ratio, .125f, 8.f)};
}

// Orthogonal four-line feedback network. A change of place moves the damping and decay targets
// without erasing a previous room's tail or resizing the delay lines on the callback.
struct Reverb
{
    struct Tap
    {
        unsigned length;
        unsigned index = 0;
        float sample = 0;
        std::array<float, 2671> ring{};
        float Read(float damping) noexcept
        {
            sample = Clean(sample + damping * (ring[index] - sample));
            return sample;
        }
        void Write(float x) noexcept
        {
            ring[index] = Clean(x);
            if (++index == length)
                index = 0;
        }
    };
    struct Room
    {
        float feedback, damping, level;
    };
    static constexpr Room kPresets[] = {
        {.33f, .44f, .10f}, {.79f, .72f, .25f}, {.47f, .23f, .15f}, {.65f, .42f, .27f}, {.84f, .62f, .32f}};
    Tap taps[4]{{1499}, {1867}, {2221}, {2671}};
    Room room = kPresets[0];
    Room target = room;

    void Process(float input, float& left, float& right) noexcept
    {
        const float smoothing = .001f;
        room.feedback += smoothing * (target.feedback - room.feedback);
        room.damping += smoothing * (target.damping - room.damping);
        room.level += smoothing * (target.level - room.level);
        const float a = taps[0].Read(room.damping), b = taps[1].Read(room.damping);
        const float c = taps[2].Read(room.damping), d = taps[3].Read(room.damping);
        const float f = .5f * room.feedback;
        taps[0].Write(input + f * (a + b + c + d));
        taps[1].Write(input + f * (a - b + c - d));
        taps[2].Write(input + f * (a + b - c - d));
        taps[3].Write(-input + f * (a - b - c + d));
        left += room.level * (a + c);
        right += room.level * (b - d);
    }
};

enum class Operation
{
    Start,
    Change,
    Stop,
    Gain,
    Move,
    Place,
    Direct
};
struct Command
{
    Operation op;
    unsigned slot = 0;
    VoiceParams params;
    Generator* generator = nullptr;
    Listener listener;
    void* context = nullptr;
    Mixer::Callback render = nullptr;
};

struct Slot
{
    Voice live;
    Voice release;
};

void Mix(Voice& v, const Listener& listener, Vec3 right, float gain, float* out, float* wet, unsigned count) noexcept
{
    const Spatial spatial = Locate(v.params, listener, right, gain);
    const Gains target = v.stopping ? Gains{} : spatial.gains;
    Gains g = v.current;
    if (v.target != target)
    {
        v.target = target;
        const float scale = 1.f / kRamp;
        v.change = {(target.left - g.left) * scale, (target.right - g.right) * scale, (target.wet - g.wet) * scale,
                    (target.filter - g.filter) * scale};
        v.remaining = kRamp;
    }
    const unsigned ramp = std::min(count, v.remaining);
    const Gains change = v.change;
    std::array<float, kBlockFrames> samples;
    const unsigned length = v.stopping ? ramp : count;
    if (length == 0)
    {
        v = {};
        return;
    }
    v.generator->Generate(samples.data(), length, spatial.ratio);
    float value = v.memory;
    for (unsigned i = 0; i < length; ++i)
    {
        if (i < ramp)
        {
            g.left += change.left;
            g.right += change.right;
            g.wet += change.wet;
            g.filter += change.filter;
            if (i + 1 == v.remaining)
                g = target;
        }
        value = Clean(value + g.filter * (Clean(samples[i]) - value));
        out[2 * i] += value * g.left;
        out[2 * i + 1] += value * g.right;
        wet[i] += value * g.wet;
    }
    v.current = g;
    v.remaining -= ramp;
    v.memory = value;
    if (v.stopping && !v.remaining)
        v = {};
}
} // namespace

struct Mixer::Impl
{
    SnapshotQueue<Command, kMaxCommands> commands;
    Slot slots[kVoices];
    Listener listener;
    float buses[kBuses];
    Reverb reverb;
    float limiter = 1;
    void* context = nullptr;
    Callback render = nullptr;

    // What the last block left in use, for the producer: written before `applied`, read after it.
    std::array<std::atomic<const Generator*>, 2 * kVoices> used{};
    std::atomic<unsigned> applied{0};
    unsigned pushed = 0; // the producer's

    Impl() { std::fill_n(buses, kBuses, 1.f); }

    bool Push(const Command& cmd) noexcept
    {
        const bool taken = commands.Push(cmd);
        pushed += taken ? 1 : 0;
        return taken;
    }

    void Apply(const Command& cmd) noexcept
    {
        switch (cmd.op)
        {
        case Operation::Start:
        {
            Slot& slot = slots[cmd.slot];
            if (slot.live.generator == cmd.generator)
            {
                slot.live.params = cmd.params;
                slot.live.stopping = false;
                break;
            }
            // A rapid A->B->A change may target the source already fading out. Reuse its
            // filter history and avoid generating two different slices of A in the same pull.
            Voice incoming{cmd.generator, cmd.params};
            if (slot.release.generator == cmd.generator)
            {
                incoming = slot.release;
                incoming.params = cmd.params;
                incoming.stopping = false;
                slot.release = {};
            }
            if (slot.live.generator && (slot.live.current.left != 0 || slot.live.current.right != 0))
            {
                slot.release = slot.live;
                slot.release.stopping = true;
            }
            slot.live = incoming;
            break;
        }
        case Operation::Change: slots[cmd.slot].live.params = cmd.params; break;
        case Operation::Stop: slots[cmd.slot].live.stopping = true; break;
        case Operation::Gain: buses[cmd.slot] = Limit(cmd.params.gain, 0, 4); break;
        case Operation::Move: listener = cmd.listener; break;
        case Operation::Place: reverb.target = Reverb::kPresets[cmd.slot]; break;
        case Operation::Direct:
            context = cmd.context;
            render = cmd.render;
            break;
        }
    }

    void Block(float* out, unsigned frames) noexcept
    {
        // Bound command work even if the producer floods a running callback.
        Command cmd{};
        unsigned taken = 0;
        for (; taken < kMaxCommands && commands.Pop(cmd); ++taken)
            Apply(cmd);
        std::fill_n(out, frames * 2, 0.f);
        if (render)
            render(context, out, frames);
        float wet[kBlockFrames]{};
        const Vec3 f = listener.forward, u = listener.up;
        const Vec3 right = Unit({f.y * u.z - f.z * u.y, f.z * u.x - f.x * u.z, f.x * u.y - f.y * u.x});
        for (Slot& slot : slots)
        {
            if (slot.release.generator)
                Mix(slot.release, listener, right, buses[unsigned(slot.release.params.bus)], out, wet, frames);
            if (slot.live.generator)
                Mix(slot.live, listener, right, buses[unsigned(slot.live.params.bus)], out, wet, frames);
        }
        for (unsigned i = 0; i < kVoices; ++i)
        {
            used[2 * i].store(slots[i].live.generator, std::memory_order_relaxed);
            used[2 * i + 1].store(slots[i].release.generator, std::memory_order_relaxed);
        }
        applied.fetch_add(taken, std::memory_order_release);
        for (unsigned i = 0; i < frames; ++i)
        {
            float left = Clean(out[2 * i]), r = Clean(out[2 * i + 1]);
            reverb.Process(wet[i], left, r);
            const float peak = std::max(std::abs(left), std::abs(r));
            limiter += .00026f * (1 - limiter); // 80 ms release. Same instantaneous attack for both ears.
            if (peak * limiter > .98f)
                limiter = .98f / peak;
            out[2 * i] = Clean(left * limiter);
            out[2 * i + 1] = Clean(r * limiter);
        }
    }
};

Mixer::Mixer() : mImpl(std::make_unique<Impl>()) {}
Mixer::~Mixer() = default;
bool Mixer::Start(unsigned slot, Generator& generator, VoiceParams params) noexcept
{
    return slot < kVoices && unsigned(params.bus) < kBuses && mImpl->Push({Operation::Start, slot, params, &generator});
}
bool Mixer::IsIdle(const Generator& generator) const noexcept
{
    return mImpl->applied.load(std::memory_order_acquire) == mImpl->pushed &&
           std::none_of(mImpl->used.begin(), mImpl->used.end(), [&](const std::atomic<const Generator*>& used)
                        { return used.load(std::memory_order_relaxed) == &generator; });
}
bool Mixer::SetVoice(unsigned slot, VoiceParams params) noexcept
{
    return slot < kVoices && unsigned(params.bus) < kBuses && mImpl->Push({Operation::Change, slot, params});
}
bool Mixer::Stop(unsigned slot) noexcept
{
    return slot < kVoices && mImpl->Push({Operation::Stop, slot});
}
bool Mixer::SetBus(Bus bus, float gain) noexcept
{
    return unsigned(bus) < kBuses && mImpl->Push({Operation::Gain, unsigned(bus), {.gain = gain}});
}
bool Mixer::SetListener(Listener listener) noexcept
{
    return mImpl->Push({.op = Operation::Move, .listener = listener});
}
bool Mixer::SetEnvironment(Environment place) noexcept
{
    return unsigned(place) < std::size(Reverb::kPresets) && mImpl->Push({Operation::Place, unsigned(place)});
}
bool Mixer::SetCallback(void* context, Callback render) noexcept
{
    return mImpl->Push({.op = Operation::Direct, .context = context, .render = render});
}
void Mixer::Render(float* stereo, unsigned frames) noexcept
{
    while (frames > 0)
    {
        const unsigned count = std::min(frames, kBlockFrames);
        mImpl->Block(stereo, count);
        stereo += 2 * count;
        frames -= count;
    }
}

Clip::Clip(std::span<const float> samples, unsigned sampleRate, bool loop)
    : mSamples(samples), mRatio(double(sampleRate) / kSampleRate), mLoop(loop)
{
}
void Clip::Generate(float* mono, unsigned frames, float pitch) noexcept
{
    const size_t size = mSamples.size();
    const double increment = mRatio * Limit(pitch, .125f, 8.f, 1.f);
    for (unsigned i = 0; i < frames; ++i)
    {
        if (mCursor >= double(size))
        {
            if (!mLoop || !size)
            {
                std::fill_n(mono + i, frames - i, 0.f);
                break;
            }
            mCursor = std::fmod(mCursor, double(size));
        }
        const size_t at = size_t(mCursor);
        const float next = at + 1 < size ? mSamples[at + 1] : mLoop ? mSamples[0] : 0.f;
        mono[i] = std::lerp(mSamples[at], next, float(mCursor - double(at)));
        mCursor += increment;
    }
}
} // namespace air::audio
