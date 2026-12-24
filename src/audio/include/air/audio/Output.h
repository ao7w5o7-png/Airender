#pragma once

#include "air/audio/Mixer.h"

namespace air::audio
{
namespace detail
{
// The platform-independent portion of the device callback. A host must release each accepted
// packet exactly once when finished with its memory. Flush only after every callback has stopped.
class OutputBuffers
{
public:
    using Submit = bool (*)(void* host, const float* stereo, unsigned bytes, void* packet) noexcept;
    bool Fill(Mixer& mixer, unsigned requiredBytes, void* host, Submit submit) noexcept;
    static void Release(void* packet) noexcept;
    void Flush() noexcept;

private:
    struct Packet
    {
        std::atomic_flag busy = ATOMIC_FLAG_INIT;
        std::array<float, kBlockFrames * 2> data{};
    };
    Packet mPool[6];
};
} // namespace detail

// XAudio2 owns the consumer thread. Open and Close on the same game thread, with Mixer outliving Output.
// On systems without a device Open returns false. Offline rendering never needs this object.
class Output
{
public:
    Output();
    ~Output();
    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;
    bool Open(Mixer& mixer);
    void Close() noexcept;
    // Holds every sound where it is, and lets them go on. An output that is not open takes no notice.
    void SetPaused(bool paused) noexcept;
    bool Running() const noexcept;
    float LatencyMs() const noexcept; // host-reported output latency, excludes simulation and command scheduling
    unsigned Errors() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

class NullOutput
{
public:
    explicit NullOutput(Mixer& mixer) : mMixer(mixer) {}
    void Advance(unsigned frames) noexcept;

private:
    Mixer& mMixer;
};
} // namespace air::audio
