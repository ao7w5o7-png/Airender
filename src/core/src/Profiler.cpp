#include "air/core/Profiler.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>

#if defined(_WIN32)
#include <windows.h>
// windows.h first
#include <psapi.h>
#else
#include <fstream>
#include <unistd.h>
#endif

namespace air
{

namespace
{
constexpr size_t kNameBytes = 64; // longer scope names are truncated
constexpr u32 kChunkEvents = 256; // events per chunk of a thread's buffer
constexpr u32 kMaxDepth = 64;     // deeper scopes are not recorded

void CopyName(char (&to)[kNameBytes], std::string_view name)
{
    const size_t n = std::min(name.size(), kNameBytes - 1);
    std::memcpy(to, name.data(), n);
    to[n] = '\0';
}
} // namespace

// One thread's events: the thread appends to a chain of chunks and publishes each event with a
// release store of the chunk's count; EndFrame() reads behind it (single producer, single consumer,
// no lock) and frees the chunks the thread has moved past.
struct Profiler::ThreadBuffer
{
    struct Event
    {
        char name[kNameBytes];
        u32 depth;
        double startMs; // since the profiler epoch
        double durationMs;
    };
    struct Chunk
    {
        Event events[kChunkEvents];
        std::atomic<u32> count{0};
        std::atomic<Chunk*> next{nullptr};
    };
    struct Open
    {
        char name[kNameBytes];
        double startMs;
    };

    ThreadBuffer() : write(new Chunk), read(write) {}
    ~ThreadBuffer()
    {
        for (Chunk* chunk = read; chunk;)
        {
            Chunk* next = chunk->next.load(std::memory_order_acquire);
            delete chunk;
            chunk = next;
        }
    }

    // Owner thread only.
    Open stack[kMaxDepth];
    u32 depth = 0; // open scopes, recorded or not
    Chunk* write;

    void Append(const Open& open, u32 eventDepth, double endMs)
    {
        Chunk* chunk = write;
        u32 n = chunk->count.load(std::memory_order_relaxed);
        if (n == kChunkEvents)
        {
            Chunk* fresh = new Chunk;
            chunk->next.store(fresh, std::memory_order_release); // the reader may free `chunk` from now on
            write = chunk = fresh;
            n = 0;
        }
        Event& event = chunk->events[n];
        std::memcpy(event.name, open.name, kNameBytes);
        event.depth = eventDepth;
        event.startMs = open.startMs;
        event.durationMs = endMs - open.startMs;
        chunk->count.store(n + 1, std::memory_order_release);
    }

    // The reader (EndFrame, under Profiler::mMutex).
    Chunk* read;
    u32 readIndex = 0;
    std::string name; // guarded by Profiler::mMutex

    template <typename Fn> void Drain(Fn&& fn)
    {
        for (;;)
        {
            const u32 n = read->count.load(std::memory_order_acquire);
            while (readIndex < n)
            {
                fn(read->events[readIndex++]);
            }
            if (readIndex < kChunkEvents)
            {
                return;
            }
            Chunk* next = read->next.load(std::memory_order_acquire);
            if (!next)
            {
                return; // the thread has not started its next chunk yet
            }
            delete read;
            read = next;
            readIndex = 0;
        }
    }
    bool IsDrained() const
    {
        return readIndex == read->count.load(std::memory_order_acquire) &&
               (readIndex < kChunkEvents || read->next.load(std::memory_order_acquire) == nullptr);
    }
};

namespace
{
thread_local std::shared_ptr<Profiler::ThreadBuffer> tlsBuffer;

i64 SteadyNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
} // namespace

Profiler& Profiler::Get()
{
    static Profiler profiler;
    return profiler;
}

Profiler::Profiler() : mEpochNs(SteadyNowNs()) {}

double Profiler::NowMs() const
{
    return double(SteadyNowNs() - mEpochNs) / 1e6;
}

Profiler::ThreadBuffer& Profiler::LocalBuffer()
{
    if (!tlsBuffer)
    {
        tlsBuffer = std::make_shared<ThreadBuffer>();
        std::lock_guard lock(mMutex); // once per thread
        tlsBuffer->name = std::format("Thread {}", mThreads.size());
        mThreads.push_back(tlsBuffer);
    }
    return *tlsBuffer;
}

void Profiler::SetThreadName(std::string name)
{
    ThreadBuffer& buffer = LocalBuffer();
    std::lock_guard lock(mMutex);
    buffer.name = std::move(name);
}

void Profiler::BeginScope(std::string_view name)
{
    ThreadBuffer& buffer = LocalBuffer();
    if (buffer.depth < kMaxDepth)
    {
        ThreadBuffer::Open& open = buffer.stack[buffer.depth];
        CopyName(open.name, name);
        open.startMs = NowMs();
    }
    ++buffer.depth;
}

void Profiler::EndScope()
{
    ThreadBuffer& buffer = LocalBuffer();
    if (buffer.depth == 0)
    {
        return; // profiling was enabled inside the scope
    }
    --buffer.depth;
    if (buffer.depth < kMaxDepth)
    {
        buffer.Append(buffer.stack[buffer.depth], buffer.depth, NowMs());
    }
}

void Profiler::BeginFrame()
{
    std::lock_guard lock(mMutex);
    mFrameStartMs = NowMs();
}

void Profiler::EndFrame()
{
    const double end = NowMs();
    CpuFrame frame;
    std::lock_guard lock(mMutex);
    frame.frameIndex = mFrameIndex++;
    frame.durationMs = end - mFrameStartMs;
    // Threads that exited and have nothing left to read are dropped from the list.
    std::erase_if(mThreads,
                  [](const std::shared_ptr<ThreadBuffer>& t) { return t.use_count() == 1 && t->IsDrained(); });
    for (u32 i = 0; i < mThreads.size(); ++i)
    {
        ThreadBuffer& buffer = *mThreads[i];
        frame.threadNames.push_back(buffer.name);
        buffer.Drain(
            [&](const ThreadBuffer::Event& event)
            {
                frame.events.push_back(
                    {std::string(event.name), i, event.depth, event.startMs - mFrameStartMs, event.durationMs});
            });
    }
    std::stable_sort(frame.events.begin(), frame.events.end(), [](const CpuEvent& a, const CpuEvent& b)
                     { return a.thread != b.thread ? a.thread < b.thread : a.startMs < b.startMs; });
    mFrameStartMs = end;
    mLastFrame = std::move(frame);
}

CpuFrame Profiler::GetLastFrame() const
{
    std::lock_guard lock(mMutex);
    return mLastFrame;
}

ProcessMemory GetProcessMemory()
{
    ProcessMemory memory;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters = {};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
    {
        memory.residentBytes = counters.WorkingSetSize;
        memory.peakResidentBytes = counters.PeakWorkingSetSize;
        memory.committedBytes = counters.PagefileUsage;
        memory.peakCommittedBytes = counters.PeakPagefileUsage;
    }
#else
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line))
    {
        u64 kib = 0;
        if (line.rfind("VmRSS:", 0) == 0 && std::sscanf(line.c_str(), "VmRSS: %llu", (unsigned long long*)&kib) == 1)
        {
            memory.residentBytes = kib * 1024;
        }
        else if (line.rfind("VmHWM:", 0) == 0 &&
                 std::sscanf(line.c_str(), "VmHWM: %llu", (unsigned long long*)&kib) == 1)
        {
            memory.peakResidentBytes = kib * 1024;
        }
    }
#endif
    return memory;
}

} // namespace air
