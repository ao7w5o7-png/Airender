#include "air/audio/Wav.h"

#include "air/core/MappedFile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace air::audio
{
namespace
{
void Write(std::ostream& out, unsigned value, unsigned bytes)
{
    for (unsigned i = 0; i < bytes; ++i)
        out.put(char((value >> (8 * i)) & 0xff));
}

unsigned U16(const u8* bytes) noexcept
{
    return unsigned(bytes[0]) | (unsigned(bytes[1]) << 8);
}
unsigned U32(const u8* bytes) noexcept
{
    return U16(bytes) | (U16(bytes + 2) << 16);
}
float Decode(const u8* p) noexcept
{
    const int value = int(U16(p));
    return float(value >= 32768 ? value - 65536 : value) * (1.f / 32768);
}

struct Wav
{
    std::span<const u8> pcm;
    unsigned channels = 0;
    unsigned rate = 0;

    size_t FrameBytes() const noexcept { return channels * size_t(2); }
    float Mono(size_t offset) const noexcept
    {
        const u8* p = pcm.data() + offset;
        return channels == 2 ? .5f * (Decode(p) + Decode(p + 2)) : Decode(p);
    }
};

bool Parse(std::span<const u8> bytes, Wav& wav)
{
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
        return false;
    const size_t extent = U32(bytes.data() + 4);
    if (extent < 4 || extent > bytes.size() - 8)
        return false;
    const size_t end = extent + 8;
    for (size_t i = 12; i + 8 <= end;)
    {
        const u8* chunk = bytes.data() + i;
        const size_t size = U32(chunk + 4);
        i += 8;
        if (size > end - i)
            return false;
        const u8* data = bytes.data() + i;
        if (!std::memcmp(chunk, "fmt ", 4))
        {
            if (size < 16 || wav.channels || U16(data) != 1 || U16(data + 14) != 16)
                return false;
            wav.channels = U16(data + 2);
            wav.rate = U32(data + 4);
            if ((wav.channels != 1 && wav.channels != 2) || wav.rate < 8000 || wav.rate > 192000 ||
                U16(data + 12) != wav.channels * 2 || U32(data + 8) != wav.rate * wav.channels * 2)
                return false;
        }
        else if (!std::memcmp(chunk, "data", 4))
        {
            if (!wav.pcm.empty())
                return false;
            wav.pcm = bytes.subspan(i, size);
        }
        i += size + (size & 1u);
    }
    return wav.channels && !wav.pcm.empty() && wav.pcm.size() % wav.FrameBytes() == 0;
}
} // namespace

bool WriteWav(const std::filesystem::path& path, std::span<const float> stereo)
{
    if (stereo.empty() || (stereo.size() & 1) || stereo.size() > (0xffffffffu - 36) / 2)
        return false;
    std::ofstream out(path, std::ios::binary);
    if (!out)
        return false;
    const unsigned bytes = unsigned(stereo.size()) * 2;
    out.write("RIFF", 4);
    Write(out, 36 + bytes, 4);
    out.write("WAVEfmt ", 8);
    Write(out, 16, 4);
    Write(out, 1, 2);
    Write(out, 2, 2);
    Write(out, kSampleRate, 4);
    Write(out, 4 * kSampleRate, 4);
    Write(out, 4, 2);
    Write(out, 16, 2);
    out.write("data", 4);
    Write(out, bytes, 4);

    std::array<char, 4096> buffer;
    size_t used = 0;
    for (float sample : stereo)
    {
        sample = std::isfinite(sample) ? std::clamp(sample, -1.f, 1.f) : 0;
        const unsigned value = unsigned(std::lround(sample * 32767.f));
        buffer[used++] = char(value & 0xff);
        buffer[used++] = char((value >> 8) & 0xff);
        if (used == buffer.size())
        {
            out.write(buffer.data(), std::streamsize(used));
            used = 0;
        }
    }
    out.write(buffer.data(), std::streamsize(used));
    out.close();
    return bool(out);
}

bool ReadWavInfo(const std::filesystem::path& path, WavInfo& info)
{
    MappedFile file;
    Wav wav;
    if (!file.Open(path) || !Parse(file.Bytes(), wav))
        return false;
    info = {wav.channels, wav.rate, wav.pcm.size() / wav.FrameBytes()};
    return true;
}

bool ReadWav(const std::filesystem::path& path, std::vector<float>& mono, unsigned& sampleRate)
{
    MappedFile file;
    Wav wav;
    if (!file.Open(path) || !Parse(file.Bytes(), wav))
        return false;
    mono.resize(wav.pcm.size() / wav.FrameBytes());
    for (size_t i = 0; i < mono.size(); ++i)
        mono[i] = wav.Mono(i * wav.FrameBytes());
    sampleRate = wav.rate;
    return true;
}

struct WavStream::Impl
{
    static constexpr unsigned kPackets = 16;
    struct Packet
    {
        std::array<float, 1024> data{};
        unsigned frames = 0;
        bool last = false;
    };
    SnapshotQueue<Packet, kPackets> queue;
    // Producer-owned. The file map and page faults never reach the audio thread.
    MappedFile file;
    Wav wav;
    bool loop = false;
    size_t offset = 0;
    double ratio = 1;

    // Consumer-owned. Fractional source time carries over packet and output block boundaries.
    Packet packet;
    unsigned cursor = 0;
    double phase = 0;
    float a = 0, b = 0;
    bool primed = false;
    bool missing = false;
    std::atomic<unsigned> underruns{0};

    float Read() noexcept
    {
        if (cursor == packet.frames)
        {
            if (packet.last)
                return 0;
            if (!queue.Pop(packet))
            {
                underruns.fetch_add(1, std::memory_order_relaxed);
                // A missed producer deadline must not create a step to zero. Bridge the gap in
                // source time, then bring the next packet back in over the same short interval.
                const float last = cursor ? packet.data[cursor - 1] : 0.f;
                packet.frames = kBlockFrames;
                packet.last = false;
                for (unsigned i = 0; i < packet.frames; ++i)
                    packet.data[i] = last * std::max(0.f, 1.f - float(i + 1) / 192.f);
                missing = true;
            }
            else if (missing)
            {
                const unsigned fade = std::min(packet.frames, 192u);
                for (unsigned i = 0; i < fade; ++i)
                    packet.data[i] *= float(i + 1) / fade;
                missing = false;
            }
            cursor = 0;
        }
        return packet.data[cursor++];
    }
};

WavStream::WavStream() : mImpl(std::make_unique<Impl>()) {}
WavStream::~WavStream() = default;

bool WavStream::Open(const std::filesystem::path& path, bool loop)
{
    auto source = std::make_unique<Impl>();
    if (!source->file.Open(path) || !Parse(source->file.Bytes(), source->wav))
        return false;
    source->ratio = double(source->wav.rate) / kSampleRate;
    source->loop = loop;
    mImpl = std::move(source);
    Pump();
    return true;
}

void WavStream::Pump()
{
    Impl& s = *mImpl;
    const size_t size = s.wav.pcm.size();
    for (unsigned i = 0; i < Impl::kPackets && s.offset < size; ++i)
    {
        Impl::Packet packet;
        size_t offset = s.offset;
        while (packet.frames < packet.data.size() && offset < size)
        {
            packet.data[packet.frames++] = s.wav.Mono(offset);
            offset += s.wav.FrameBytes();
            if (s.loop && offset == size)
                offset = 0;
        }
        packet.last = offset == size;
        if (!s.queue.Push(packet))
            break;
        s.offset = offset;
    }
}
unsigned WavStream::Underruns() const noexcept
{
    return mImpl->underruns.load(std::memory_order_relaxed);
}

void WavStream::Generate(float* mono, unsigned frames, float pitch) noexcept
{
    Impl& s = *mImpl;
    if (!s.primed)
    {
        s.a = s.Read();
        s.b = s.Read();
        s.primed = true;
    }
    const double increment = s.ratio * (std::isfinite(pitch) ? std::clamp(pitch, .125f, 8.f) : 1.f);
    for (unsigned i = 0; i < frames; ++i)
    {
        mono[i] = std::lerp(s.a, s.b, float(s.phase));
        s.phase += increment;
        while (s.phase >= 1)
        {
            s.phase -= 1;
            s.a = s.b;
            s.b = s.Read();
        }
    }
}
} // namespace air::audio
