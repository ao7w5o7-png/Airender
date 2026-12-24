#include "air/audio/Output.h"

#include <algorithm>

#ifdef _WIN32
#include <windows.h>
#include <xaudio2.h>
#endif

namespace air::audio
{
void NullOutput::Advance(unsigned frames) noexcept
{
    float scratch[kBlockFrames * 2];
    while (frames)
    {
        const unsigned count = std::min(kBlockFrames, frames);
        mMixer.Render(scratch, count);
        frames -= count;
    }
}

bool detail::OutputBuffers::Fill(Mixer& mixer, unsigned bytes, void* host, Submit submit) noexcept
{
    const unsigned bytesPerFrame = sizeof(float) * 2;
    unsigned remaining = bytes / bytesPerFrame + (bytes % bytesPerFrame != 0);
    if (!remaining)
        return true;
    for (auto& packet : mPool)
    {
        if (packet.busy.test_and_set(std::memory_order_acquire))
            continue;
        const unsigned count = std::min(remaining, kBlockFrames);
        mixer.Render(packet.data.data(), count);
        if (!submit(host, packet.data.data(), count * bytesPerFrame, &packet))
        {
            Release(&packet);
            return false;
        }
        remaining -= count;
        if (!remaining)
            return true;
    }
    return false;
}
void detail::OutputBuffers::Release(void* context) noexcept
{
    static_cast<Packet*>(context)->busy.clear(std::memory_order_release);
}
void detail::OutputBuffers::Flush() noexcept
{
    for (auto& packet : mPool)
        Release(&packet);
}

#ifdef _WIN32
struct Output::Impl final : IXAudio2VoiceCallback, IXAudio2EngineCallback
{
    detail::OutputBuffers buffers;
    Mixer* mixer = nullptr;
    IXAudio2* audio = nullptr;
    IXAudio2MasteringVoice* master = nullptr;
    IXAudio2SourceVoice* source = nullptr;
    bool registered = false;
    bool ownsCom = false;
    bool paused = false;
    std::atomic<unsigned> errors{0};
    std::atomic<bool> failed{false};

    void STDMETHODCALLTYPE OnVoiceProcessingPassStart(UINT32 bytes) noexcept override
    {
        // BytesRequired is the deficit for this pass. Never queue a spare pass of latency.
        if (failed.load(std::memory_order_relaxed))
            return;
        const auto submit = [](void* host, const float* data, unsigned size, void* packet) noexcept
        {
            XAUDIO2_BUFFER buffer{};
            buffer.AudioBytes = size;
            buffer.pAudioData = reinterpret_cast<const BYTE*>(data);
            buffer.pContext = packet;
            return SUCCEEDED(static_cast<IXAudio2SourceVoice*>(host)->SubmitSourceBuffer(&buffer));
        };
        if (!buffers.Fill(*mixer, bytes, source, submit))
            errors.fetch_add(1, std::memory_order_relaxed);
    }
    void STDMETHODCALLTYPE OnBufferEnd(void* context) noexcept override { detail::OutputBuffers::Release(context); }
    void STDMETHODCALLTYPE OnCriticalError(HRESULT) noexcept override
    {
        errors.fetch_add(1, std::memory_order_relaxed);
        failed.store(true, std::memory_order_release);
    }
    void STDMETHODCALLTYPE OnVoiceError(void*, HRESULT error) noexcept override { OnCriticalError(error); }
    void STDMETHODCALLTYPE OnBufferStart(void*) noexcept override {}
    void STDMETHODCALLTYPE OnStreamEnd() noexcept override {}
    void STDMETHODCALLTYPE OnLoopEnd(void*) noexcept override {}
    void STDMETHODCALLTYPE OnVoiceProcessingPassEnd() noexcept override {}
    void STDMETHODCALLTYPE OnProcessingPassStart() noexcept override {}
    void STDMETHODCALLTYPE OnProcessingPassEnd() noexcept override {}
};

bool Output::Open(Mixer& mixer)
{
    Close();
    Impl& s = *mImpl;
    const HRESULT com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(com) && com != RPC_E_CHANGED_MODE)
        return false;
    s.ownsCom = SUCCEEDED(com);
    s.errors.store(0, std::memory_order_relaxed);
    s.failed.store(false, std::memory_order_relaxed);
    s.mixer = &mixer;
    if (FAILED(XAudio2Create(&s.audio)) || FAILED(s.audio->RegisterForCallbacks(&s)))
    {
        Close();
        return false;
    }
    s.registered = true;
    WAVEFORMATEX format{};
    format.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
    format.nChannels = 2;
    format.nSamplesPerSec = kSampleRate;
    format.wBitsPerSample = 32;
    format.nBlockAlign = 8;
    format.nAvgBytesPerSec = kSampleRate * 8;
    if (FAILED(s.audio->CreateMasteringVoice(&s.master, 2, kSampleRate)) ||
        FAILED(s.audio->CreateSourceVoice(&s.source, &format, XAUDIO2_VOICE_NOPITCH, 1.f, &s)) ||
        FAILED(s.source->Start()))
    {
        Close();
        return false;
    }
    return true;
}
void Output::Close() noexcept
{
    Impl& s = *mImpl;
    // DestroyVoice waits until its callbacks are over. Keep the mixer and packet storage alive until then.
    if (s.source)
    {
        s.source->DestroyVoice();
        s.source = nullptr;
    }
    if (s.master)
    {
        s.master->DestroyVoice();
        s.master = nullptr;
    }
    if (s.audio)
    {
        if (s.registered)
            s.audio->UnregisterForCallbacks(&s);
        s.registered = false;
        s.audio->Release();
        s.audio = nullptr;
    }
    s.paused = false;
    s.mixer = nullptr;
    s.buffers.Flush();
    if (s.ownsCom)
    {
        CoUninitialize();
        s.ownsCom = false;
    }
}
void Output::SetPaused(bool paused) noexcept
{
    Impl& s = *mImpl;
    if (!s.audio || paused == s.paused)
        return;
    // Neither waits for the device, as closing and opening it would.
    if (paused)
        s.audio->StopEngine();
    else if (FAILED(s.audio->StartEngine()))
        s.OnCriticalError(E_FAIL);
    s.paused = paused;
}
bool Output::Running() const noexcept
{
    return mImpl->source && !mImpl->failed.load(std::memory_order_acquire);
}
unsigned Output::Errors() const noexcept
{
    return mImpl->errors.load(std::memory_order_relaxed);
}
float Output::LatencyMs() const noexcept
{
    if (!Running())
        return 0;
    XAUDIO2_PERFORMANCE_DATA stats{};
    mImpl->audio->GetPerformanceData(&stats);
    return 1000.f * stats.CurrentLatencyInSamples / kSampleRate;
}
#else
struct Output::Impl
{
};
bool Output::Open(Mixer&)
{
    return false;
}
void Output::Close() noexcept {}
void Output::SetPaused(bool) noexcept {}
bool Output::Running() const noexcept
{
    return false;
}
unsigned Output::Errors() const noexcept
{
    return 0;
}
float Output::LatencyMs() const noexcept
{
    return 0;
}
#endif
Output::Output() : mImpl(std::make_unique<Impl>()) {}
Output::~Output()
{
    Close();
}
} // namespace air::audio
