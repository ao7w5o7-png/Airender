#pragma once

#include "air/audio/Mixer.h"

#include <filesystem>
#include <vector>

namespace air::audio
{
// Synchronous writer for offline renderers, 48 kHz 16-bit interleaved stereo PCM.
bool WriteWav(const std::filesystem::path& path, std::span<const float> stereo);

struct WavInfo
{
    unsigned channels = 0;
    unsigned sampleRate = 0;
    size_t frames = 0;

    double Seconds() const noexcept { return sampleRate ? double(frames) / sampleRate : 0.0; }
};
// What a mono/stereo PCM16 WAV says it holds, without reading it all. False when it cannot be read.
bool ReadWavInfo(const std::filesystem::path& path, WavInfo& info);
// The whole of it in memory, mixed down to mono: what a Clip plays.
bool ReadWav(const std::filesystem::path& path, std::vector<float>& mono, unsigned& sampleRate);

// Stream long mono/stereo PCM16 WAVs through a bounded queue. Decode on the producer with Pump,
// downmix to mono for placement in the world. The audio callback never touches the file.
class WavStream final : public Generator
{
public:
    WavStream();
    ~WavStream() override;
    // Open only while detached from the audio callback. Prefills the queue.
    bool Open(const std::filesystem::path& path, bool loop = false);
    void Pump();
    unsigned Underruns() const noexcept;
    void Generate(float* mono, unsigned frames, float pitch) noexcept override;

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};
} // namespace air::audio
