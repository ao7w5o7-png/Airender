#pragma once

// Files read straight into GPU buffers, and the compression of what they read (docs/architecture.md §8.33).
//
// D3D12 reads with DirectStorage: its runtime (dstorage.dll, dstoragecore.dll next to the executable) is loaded
// when first used, and GDeflate data is decompressed on the GPU where the device can, by DirectStorage on the CPU
// elsewhere. Without the runtime, and on other backends but the Null one, there is no reader
// (Device::CreateFileReader returns nullptr) and no codec: callers read files themselves. The Null backend's
// reader checks the requests and writes nothing (it has no memory), for tests of what drives it.

#include "air/rhi/RHITypes.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace air::rhi
{

// GDeflate, the format DirectStorage decompresses on the GPU, on the CPU (DirectStorage's codec): false without
// its runtime. Thread-safe.
bool GDeflateAvailable();
// Appends `data` compressed to `out`; false (and `out` as it was) without the codec.
bool GDeflateCompress(std::span<const u8> data, std::vector<u8>& out);
// Decompresses `data` into `out`, which must be its uncompressed size; false for damaged data or without the codec.
bool GDeflateDecompress(std::span<const u8> data, std::span<u8> out);

struct FileReadRequest
{
    u32 file = 0;   // FileReader::OpenFile's
    u64 offset = 0; // bytes into the file
    u32 size = 0;   // bytes read from the file
    bool gdeflate = false;
    u32 uncompressedSize = 0; // bytes written: `size`, or what the GDeflate data decompresses to
    BufferHandle destination;
    u64 destinationOffset = 0;
    u64 tag = 0; // the caller's: a failure names the request by it
};

struct FileReadFailure
{
    u64 tag = 0;       // the first failed request's
    u32 failures = 0;  // since the last failure taken
    std::string error; // what went wrong with the first
};

// Thread-compatible: one thread drives a reader (its owner).
class FileReader
{
public:
    virtual ~FileReader() = default; // waits for the reads in flight

    // A file to read from: its index for requests, or ~0u with `error`.
    virtual u32 OpenFile(const std::filesystem::path& path, std::string* error) = 0;
    // Queues reads; Submit() starts those queued since the last one and returns their ticket. `afterGpuWork`: they
    // write their buffers only after the work submitted to the device's graphics and compute queues before Submit()
    // has finished (so they may write memory that work still uses; the copy queue, renderer::UploadQueue's, is not
    // waited for); false: at once (memory no GPU work uses any more). They are all in their buffers once
    // CompletedTicket() reaches the ticket.
    virtual void Enqueue(std::span<const FileReadRequest> requests) = 0;
    virtual u64 Submit(bool afterGpuWork) = 0;
    virtual u64 CompletedTicket() = 0;
    // Requests queued and in flight at most before Enqueue() or Submit() would wait for earlier ones to finish.
    virtual u32 Capacity() const = 0;
    // A failure since the last call (a failed read leaves its destination undefined), or nothing.
    virtual std::optional<FileReadFailure> TakeFailure() = 0;
    // What reads ("DirectStorage 1.4, GDeflate on the GPU"), for logs and reports.
    virtual std::string Describe() const = 0;
    // The Null backend's: reads nothing. Callers use one only when asked to (tests).
    virtual bool IsEmulated() const = 0;
};

} // namespace air::rhi
