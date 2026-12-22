#pragma once

#include "air/audio/Mixer.h"

#include <filesystem>

namespace air::audio
{
// Synchronous writer for offline renderers, 48 kHz 16-bit interleaved stereo PCM.
bool WriteWav(const std::filesystem::path& path, std::span<const float> stereo);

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
