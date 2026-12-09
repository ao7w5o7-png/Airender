// Files read straight into buffers with DirectStorage, and its GDeflate codec on the CPU (RHIFileReads.h,
// docs/architecture.md §8.33). The runtime is loaded when first used, from the executable's directory, where the
// build copies it: without it there is no reader and no codec.

#include "D3D12Backend.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"

#if AIR_WITH_DIRECTSTORAGE
#include <dstorage.h>
#endif

#include <format>

namespace air::rhi::d3d12
{

#if AIR_WITH_DIRECTSTORAGE

namespace
{

constexpr char kDirectStorageVersion[] = "DirectStorage 1.4";
// The GPU memory DirectStorage stages reads in (decompressed from there on the GPU): more than its default of
// 32 MiB keeps a frame's reads (ClusterSettings::streamBytesPerFrame, 64 MiB) in flight together.
constexpr u32 kStagingBytes = 128u << 20;

// The runtime's entry points, loaded once.
struct DirectStorageRuntime
{
    decltype(&DStorageGetFactory) getFactory = nullptr;
    decltype(&DStorageCreateCompressionCodec) createCodec = nullptr;
    std::string problem; // why there is none

    static const DirectStorageRuntime& Get()
    {
        static const DirectStorageRuntime runtime = Load();
        return runtime;
    }

private:
    static DirectStorageRuntime Load()
    {
        DirectStorageRuntime r;
        // From the executable's directory only: an older dstorage.dll elsewhere on the path is not taken up.
        // dstorage.dll loads dstoragecore.dll from beside itself.
        const HMODULE module = LoadLibraryExW(L"dstorage.dll", nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR);
        if (!module)
        {
            r.problem = "dstorage.dll is not next to the executable";
            return r;
        }
        r.getFactory = reinterpret_cast<decltype(&DStorageGetFactory)>(GetProcAddress(module, "DStorageGetFactory"));
        r.createCodec = reinterpret_cast<decltype(&DStorageCreateCompressionCodec)>(
            GetProcAddress(module, "DStorageCreateCompressionCodec"));
        const auto configure =
            reinterpret_cast<decltype(&DStorageSetConfiguration1)>(GetProcAddress(module, "DStorageSetConfiguration1"));
        if (!r.getFactory || !r.createCodec || !configure)
        {
            r = {};
            r.problem = "dstorage.dll lacks the entry points of DirectStorage 1.4";
            return r;
        }
        DSTORAGE_CONFIGURATION1 configuration = {}; // the defaults, without the runtime's telemetry
        configuration.DisableTelemetry = TRUE;
        configure(&configuration);
        return r;
    }
};

// A codec per thread: DirectStorage does not say whether one codec may work on several threads at once.
IDStorageCompressionCodec* Codec()
{
    thread_local ComPtr<IDStorageCompressionCodec> codec;
    thread_local bool created = false;
    if (!created)
    {
        created = true;
        const DirectStorageRuntime& runtime = DirectStorageRuntime::Get();
        if (runtime.createCodec &&
            FAILED(runtime.createCodec(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, 1, IID_PPV_ARGS(&codec))))
        {
            codec = nullptr;
        }
    }
    return codec.Get();
}

class D3D12FileReader final : public FileReader
{
public:
    explicit D3D12FileReader(D3D12Device& device) : mDevice(device) {}

    ~D3D12FileReader() override
    {
        // The reads in flight write buffers their owner frees after this.
        if (mQueue && mSubmitted > 0 && mDone->GetCompletedValue() < mSubmitted)
        {
            const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (event && SUCCEEDED(mDone->SetEventOnCompletion(mSubmitted, event)) &&
                WaitForSingleObject(event, 30000) != WAIT_OBJECT_0)
            {
                AIR_LOG(Error, "D3D12", "DirectStorage: reads still in flight after 30 s (device lost?)");
            }
            if (event)
            {
                CloseHandle(event);
            }
        }
        if (mQueue)
        {
            mQueue->Close();
        }
        for (const ComPtr<IDStorageFile>& file : mFiles)
        {
            if (file)
            {
                file->Close();
            }
        }
    }

    bool Initialize(std::string* problem)
    {
        const DirectStorageRuntime& runtime = DirectStorageRuntime::Get();
        if (!runtime.getFactory)
        {
            *problem = runtime.problem;
            return false;
        }
        HRESULT hr = runtime.getFactory(IID_PPV_ARGS(&mFactory));
        if (FAILED(hr))
        {
            *problem = std::format("DStorageGetFactory failed (0x{:08x})", u32(hr));
            return false;
        }
        mFactory->SetStagingBufferSize(kStagingBytes);
        DSTORAGE_QUEUE_DESC desc = {};
        desc.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        desc.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
        desc.Priority = DSTORAGE_PRIORITY_NORMAL;
        desc.Name = "Airender.FileReads";
        desc.Device = mDevice.Native();
        ComPtr<IDStorageQueue> queue;
        hr = mFactory->CreateQueue(&desc, IID_PPV_ARGS(&queue));
        if (FAILED(hr) || FAILED(queue.As(&mQueue)))
        {
            *problem = std::format("its queue could not be created (0x{:08x}; DirectStorage 1.4 needed)", u32(hr));
            return false;
        }
        ComPtr<IDStorageQueue2> queue2;
        if (SUCCEEDED(queue.As(&queue2)))
        {
            mSupport = queue2->GetCompressionSupport(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE);
        }
        D3D12_COMMAND_QUEUE_DESC syncDesc = {};
        syncDesc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
        if (FAILED(mDevice.Native()->CreateCommandQueue(&syncDesc, IID_PPV_ARGS(&mSync))) ||
            FAILED(mDevice.Native()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&mGpuDone))) ||
            FAILED(mDevice.Native()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&mDone))))
        {
            *problem = "its fences could not be created";
            return false;
        }
        mSync->SetName(L"Airender.FileReads.Sync");
        mErrorEvent = mQueue->GetErrorEvent();
        return true;
    }

    u32 OpenFile(const std::filesystem::path& path, std::string* error) override
    {
        ComPtr<IDStorageFile> file;
        const HRESULT hr = mFactory->OpenFile(path.c_str(), IID_PPV_ARGS(&file));
        if (FAILED(hr))
        {
            if (error)
            {
                *error = std::format("{}: DirectStorage cannot open it (0x{:08x})", path.string(), u32(hr));
            }
            return ~0u;
        }
        mFiles.push_back(std::move(file));
        return u32(mFiles.size() - 1);
    }

    void Enqueue(std::span<const FileReadRequest> requests) override
    {
        for (const FileReadRequest& r : requests)
        {
            AIR_CHECK(r.file < mFiles.size() && r.size > 0 && (r.gdeflate || r.uncompressedSize == r.size),
                      "FileReader: request {} (file {}, {} bytes, {} uncompressed)", r.tag, r.file, r.size,
                      r.uncompressedSize);
            DSTORAGE_REQUEST q = {};
            q.Options.CompressionFormat =
                r.gdeflate ? DSTORAGE_COMPRESSION_FORMAT_GDEFLATE : DSTORAGE_COMPRESSION_FORMAT_NONE;
            q.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
            q.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
            q.Source.File.Source = mFiles[r.file].Get();
            q.Source.File.Offset = r.offset;
            q.Source.File.Size = r.size;
            q.Destination.Buffer.Resource = static_cast<ID3D12Resource*>(mDevice.GetNativeResource(r.destination));
            q.Destination.Buffer.Offset = r.destinationOffset;
            q.Destination.Buffer.Size = r.uncompressedSize;
            q.UncompressedSize = r.uncompressedSize;
            q.CancellationTag = r.tag;
            AIR_CHECK(q.Destination.Buffer.Resource, "FileReader: request {} into a buffer without a resource", r.tag);
            mPending.push_back(q);
        }
    }

    u64 Submit(bool afterGpuWork) override
    {
        if (mPending.empty())
        {
            return mSubmitted;
        }
        const u64 ticket = ++mSubmitted;
        if (afterGpuWork)
        {
            // The reads write only after the graphics and compute queues' work submitted so far: a queue of the
            // reader's own waits for their last submissions and signals the fence the requests wait for. Reading and
            // decompressing go ahead meanwhile, and no queue of the device waits for anything.
            for (const QueueType type : {QueueType::Graphics, QueueType::Compute})
            {
                Queue& q = mDevice.GetQueue(type);
                u64 value = 0;
                {
                    std::lock_guard lock(q.mutex);
                    value = q.lastSignaled;
                }
                if (value > 0)
                {
                    mSync->Wait(q.fence.Get(), value);
                }
            }
            mSync->Signal(mGpuDone.Get(), ticket);
            mQueue->EnqueueRequests(mPending.data(), UINT(mPending.size()), mGpuDone.Get(), ticket,
                                    DSTORAGE_ENQUEUE_REQUEST_FLAG_NONE);
        }
        else
        {
            for (const DSTORAGE_REQUEST& request : mPending)
            {
                mQueue->EnqueueRequest(&request);
            }
        }
        mQueue->EnqueueSignal(mDone.Get(), ticket);
        mQueue->Submit();
        mPending.clear();
        return ticket;
    }

    u64 CompletedTicket() override { return mDone->GetCompletedValue(); }
    // Half the queue's entries: its signals take others.
    // The queue's entries but a few for the submissions' signals.
    u32 Capacity() const override { return DSTORAGE_MAX_QUEUE_CAPACITY - 64; }

    std::optional<FileReadFailure> TakeFailure() override
    {
        if (!mErrorEvent || WaitForSingleObject(mErrorEvent, 0) != WAIT_OBJECT_0)
        {
            return std::nullopt;
        }
        DSTORAGE_ERROR_RECORD record = {};
        mQueue->RetrieveErrorRecord(&record);
        if (record.FailureCount == 0)
        {
            return std::nullopt;
        }
        FileReadFailure failure;
        failure.failures = record.FailureCount;
        const DSTORAGE_ERROR_FIRST_FAILURE& first = record.FirstFailure;
        if (first.CommandType == DSTORAGE_COMMAND_TYPE_REQUEST)
        {
            failure.tag = first.Request.Request.CancellationTag;
            failure.error =
                std::format("a read of {} bytes at {} failed (0x{:08x})", first.Request.Request.Source.File.Size,
                            first.Request.Request.Source.File.Offset, u32(first.HResult));
        }
        else
        {
            failure.error = std::format("command {} failed (0x{:08x})", int(first.CommandType), u32(first.HResult));
        }
        return failure;
    }

    std::string Describe() const override
    {
        const char* gdeflate =
            (mSupport & DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED) != 0  ? "on the GPU (the driver's)"
            : (mSupport & DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK) != 0 ? "on the GPU (DirectStorage's shader)"
                                                                          : "on the CPU";
        return std::format("{}, GDeflate decompressed {}", kDirectStorageVersion, gdeflate);
    }

    bool IsEmulated() const override { return false; }

private:
    D3D12Device& mDevice;
    ComPtr<IDStorageFactory> mFactory;
    ComPtr<IDStorageQueue3> mQueue;
    ComPtr<ID3D12CommandQueue> mSync; // waits and signals only: joins the device's queues for the requests
    ComPtr<ID3D12Fence> mGpuDone;     // the device's work before a Submit() done: its requests may write
    ComPtr<ID3D12Fence> mDone;        // a Submit()'s requests in their buffers
    HANDLE mErrorEvent = nullptr;     // the queue's
    DSTORAGE_COMPRESSION_SUPPORT mSupport = DSTORAGE_COMPRESSION_SUPPORT_NONE;
    std::vector<ComPtr<IDStorageFile>> mFiles;
    std::vector<DSTORAGE_REQUEST> mPending;
    u64 mSubmitted = 0;
};

} // namespace

std::unique_ptr<FileReader> D3D12Device::CreateFileReader()
{
    auto reader = std::make_unique<D3D12FileReader>(*this);
    std::string problem;
    if (!reader->Initialize(&problem))
    {
        AIR_LOG(Info, "D3D12", "no DirectStorage: {}", problem);
        return nullptr;
    }
    return reader;
}

#else // !AIR_WITH_DIRECTSTORAGE: the codec's stand-ins are in FileReads.cpp

std::unique_ptr<FileReader> D3D12Device::CreateFileReader()
{
    return nullptr; // built without the DirectStorage package
}

#endif

} // namespace air::rhi::d3d12

#if AIR_WITH_DIRECTSTORAGE

namespace air::rhi
{

bool GDeflateAvailable()
{
    return d3d12::Codec() != nullptr;
}

bool GDeflateCompress(std::span<const u8> data, std::vector<u8>& out)
{
    IDStorageCompressionCodec* codec = d3d12::Codec();
    if (!codec)
    {
        return false;
    }
    const size_t start = out.size();
    const size_t bound = codec->CompressBufferBound(data.size());
    out.resize(start + bound);
    size_t written = 0;
    // The default level: sponza's clusters (11.7 MB) took 7.15 MB, 7.14 at the best ratio and 7.32 at the fastest.
    if (FAILED(codec->CompressBuffer(data.data(), data.size(), DSTORAGE_COMPRESSION_DEFAULT, out.data() + start, bound,
                                     &written)))
    {
        out.resize(start);
        return false;
    }
    out.resize(start + written);
    return true;
}

bool GDeflateDecompress(std::span<const u8> data, std::span<u8> out)
{
    IDStorageCompressionCodec* codec = d3d12::Codec();
    size_t written = 0;
    return codec && SUCCEEDED(codec->DecompressBuffer(data.data(), data.size(), out.data(), out.size(), &written)) &&
           written == out.size();
}

} // namespace air::rhi

#endif
