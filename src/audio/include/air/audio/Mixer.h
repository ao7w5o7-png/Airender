#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <span>
#include <type_traits>

namespace air::audio
{
inline constexpr unsigned kSampleRate = 48000;
inline constexpr unsigned kBlockFrames = 480;
inline constexpr unsigned kVoices = 64;

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324) // Keep the two cursors on separate cache lines.
#endif
// Exactly one producer and one consumer. An unsuccessful Push leaves the unread entries intact.
// Publish with release after writing the value, recycle its cell only after the consumer has copied it.
template <class T, unsigned Capacity = 8> class SnapshotQueue
{
    static_assert(Capacity > 0 && Capacity < ~0u);
    static_assert(std::is_nothrow_copy_assignable_v<T>);
    static_assert(std::atomic<unsigned>::is_always_lock_free);

public:
    bool Push(const T& value) noexcept
    {
        const unsigned tail = mTail.load(std::memory_order_relaxed);
        const unsigned next = Next(tail);
        if (next == mHead.load(std::memory_order_acquire))
        {
            return false;
        }
        mCells[tail] = value;
        mTail.store(next, std::memory_order_release);
        return true;
    }

    bool Pop(T& value) noexcept
    {
        const unsigned head = mHead.load(std::memory_order_relaxed);
        if (head == mTail.load(std::memory_order_acquire))
        {
            return false;
        }
        value = mCells[head];
        mHead.store(Next(head), std::memory_order_release);
        return true;
    }

private:
    static constexpr unsigned Next(unsigned index) noexcept { return index == Capacity ? 0 : index + 1; }
    alignas(64) std::atomic<unsigned> mHead{0};
    alignas(64) std::atomic<unsigned> mTail{0};
    alignas(64) std::array<T, Capacity + 1> mCells{};
};

#ifdef _MSC_VER
#pragma warning(pop)
#endif

enum class Bus
{
    Engine,
    World,
    Ambience,
    Interface,
    Music,
    Count
};
enum class Environment
{
    OpenQuay,
    Street,
    Forest,
    Interior,
    Bridge
};

struct Vec3
{
    float x = 0, y = 0, z = 0;
};

struct Listener
{
    Vec3 position, velocity;
    Vec3 forward{0, 0, 1};
    Vec3 up{0, 1, 0};
};

struct VoiceParams
{
    Bus bus = Bus::World;
    float gain = 1; // linear amplitude
    float pitch = 1;
    float pan = 0;     // -1 left to +1 right, before spatial pan
    float send = 0.1f; // reverb send
    float occlusion = 0;
    bool spatial = false;
    Vec3 position, velocity; // metres, m/s. A listener facing +Z has +X to the left.
    float referenceDistance = 1;
};

struct Generator
{
    virtual ~Generator() = default;
    // Audio thread only. Fill frames mono samples without allocating, locking or doing I/O.
    // pitch is the playback ratio including Doppler. The block length may be 1 to kBlockFrames.
    virtual void Generate(float* mono, unsigned frames, float pitch) noexcept = 0;
};

class Mixer
{
public:
    Mixer();
    ~Mixer();
    Mixer(const Mixer&) = delete;
    Mixer& operator=(const Mixer&) = delete;

    // One producer, normally the game thread. False on a bad slot/bus or a full command queue.
    // Generators and callback context are borrowed. Keep them alive until output has stopped.
    bool Start(unsigned slot, Generator& generator, VoiceParams params = {}) noexcept;
    // Whether this generator may go or be changed: no voice plays it or fades it out, and no command that could name it
    // is on its way. Asked by the producer; while nobody renders, what was started stays in use.
    bool IsIdle(const Generator& generator) const noexcept;
    bool SetVoice(unsigned slot, VoiceParams params) noexcept;
    bool Stop(unsigned slot) noexcept;
    bool SetBus(Bus bus, float gain) noexcept;
    bool SetListener(Listener listener) noexcept;
    bool SetEnvironment(Environment place) noexcept;
    using Callback = void (*)(void*, float* stereo, unsigned frames) noexcept;
    bool SetCallback(void* context, Callback render) noexcept;

    // Exactly one consumer, either Output or the synchronous renderer. Interleaved float stereo.
    void Render(float* stereo, unsigned frames) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

// Borrowed mono PCM clip at its original sample rate. Source storage must outlive playback.
class Clip final : public Generator
{
public:
    Clip(std::span<const float> samples, unsigned sampleRate = kSampleRate, bool loop = false);
    void Generate(float* mono, unsigned frames, float pitch) noexcept override;

private:
    std::span<const float> mSamples;
    double mCursor = 0;
    double mRatio;
    bool mLoop;
};
} // namespace air::audio
