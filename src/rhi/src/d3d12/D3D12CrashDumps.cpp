// GPU crash dumps: DirectX dump files (Agility SDK 1.620, ID3D12DeviceDumpFile). When the device fails
// (a GPU timeout, a page fault) the D3D12 runtime writes a .dxdmp file with what the driver collected,
// DRED's data, the D3D12 objects and our crash context (CrashContext.h), which PIX opens and its DxDmp
// tools read. See docs/architecture.md §9.3.
//
// The runtime's callbacks take no context pointer, so the state they need is process-wide: the device
// created last with DeviceDesc::crashDumps on owns them. They may run on any thread, during or after a
// call that found the device removed, and may overlap the device's destruction: they take only
// gState.mutex and the crash context's own mutex, which no thread holds while calling into D3D12.

#include "D3D12Backend.h"

#include "air/core/Log.h"

#include <chrono>
#include <condition_variable>
#include <system_error>

namespace air::rhi::d3d12
{
namespace
{

// AddBlobToDumpFile's metadata of our blob: "AIRC", Airender's crash context as JSON.
constexpr UINT64 kCrashContextBlob = 0x43524941;

struct DumpFileState
{
    std::mutex mutex;
    std::condition_variable changed;
    ID3D12DeviceDumpFile* owner = nullptr; // the device whose context goes into a dump (not AddRef'd)
    CrashContext* context = nullptr;
    std::filesystem::path directory; // where dumps are copied; empty: the runtime keeps them
    bool enabled = false;            // a device wants dumps and the OS writes them
    bool writing = false;            // between the begin and the end callback
    u32 written = 0;                 // dumps finished since the process started
    u32 writtenBefore = 0;           // `written` when the owner was configured
    std::filesystem::path last;      // the latest dump kept
};

DumpFileState gState;

UINT DumpFileBegin(UINT64 /*flags*/)
{
    std::lock_guard lock(gState.mutex);
    gState.writing = true;
    if (gState.owner && gState.context)
    {
        std::string blob = gState.context->Serialize();
        const HRESULT hr = gState.owner->AddBlobToDumpFile(blob.data(), UINT(blob.size()), kCrashContextBlob);
        if (FAILED(hr))
        {
            AIR_LOG(Warning, "D3D12", "AddBlobToDumpFile ({} bytes) failed: {}", blob.size(), HResultToString(hr));
        }
    }
    gState.changed.notify_all();
    return 1; // write the dump
}

void DumpFileEnd(const wchar_t* path)
{
    std::filesystem::path directory;
    {
        std::lock_guard lock(gState.mutex);
        directory = gState.directory;
    }
    // The runtime deletes its file once this returns unless it retains it, so it is copied first.
    std::filesystem::path kept = path ? std::filesystem::path(path) : std::filesystem::path();
    if (!kept.empty() && !directory.empty())
    {
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        const std::filesystem::path target = directory / kept.filename();
        std::filesystem::copy_file(kept, target, std::filesystem::copy_options::overwrite_existing, error);
        if (error)
        {
            AIR_LOG(Error, "D3D12", "could not copy the crash dump {} to {}: {}", kept.string(), target.string(),
                    error.message());
            kept.clear();
        }
        else
        {
            kept = target;
        }
    }
    if (!kept.empty())
    {
        AIR_LOG(Error, "D3D12", "GPU crash dump written: {}", kept.string());
    }
    {
        std::lock_guard lock(gState.mutex);
        gState.writing = false;
        ++gState.written;
        gState.last = kept;
    }
    gState.changed.notify_all();
}

bool IsDeviceLostResult(HRESULT hr)
{
    return hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_HUNG || hr == DXGI_ERROR_DEVICE_RESET ||
           hr == DXGI_ERROR_DRIVER_INTERNAL_ERROR;
}

// The overhead level and the data DeviceDesc::crashDumps asks of the driver, among what it offers.
D3D12_DUMP_FILE_DRIVER_OPTIONS FullDriverOptions(UINT supported)
{
    auto offers = [&](D3D12_DUMP_FILE_DRIVER_OPTIONS option) { return (supported & UINT(option)) != 0; };
    D3D12_DUMP_FILE_DRIVER_OPTIONS options =
        offers(D3D12_DUMP_FILE_DRIVER_OPTION_HIGH_OVERHEAD)     ? D3D12_DUMP_FILE_DRIVER_OPTION_HIGH_OVERHEAD
        : offers(D3D12_DUMP_FILE_DRIVER_OPTION_MEDIUM_OVERHEAD) ? D3D12_DUMP_FILE_DRIVER_OPTION_MEDIUM_OVERHEAD
                                                                : D3D12_DUMP_FILE_DRIVER_OPTION_NO_OVERHEAD;
    for (D3D12_DUMP_FILE_DRIVER_OPTIONS option :
         {D3D12_DUMP_FILE_DRIVER_OPTION_SHADER_REGISTERS, D3D12_DUMP_FILE_DRIVER_OPTION_RESOURCES,
          D3D12_DUMP_FILE_DRIVER_OPTION_EVENT_MARKERS})
    {
        if (offers(option))
        {
            options |= option;
        }
    }
    return options;
}

} // namespace

void D3D12Device::ConfigureCrashDumps()
{
    D3D12_FEATURE_DATA_DUMP_FILE feature = {};
    if (FAILED(CheckFeature(D3D12_FEATURE_DUMP_FILE, &feature, sizeof(feature))))
    {
        return; // a runtime without dump files
    }
    mCaps.crashDumps = feature.SupportedByOS != FALSE;
    mCaps.crashDumpDriverTier = u32(feature.DumpFileDriverTier);
    if (mDesc.crashDumps == CrashDumps::Off || FAILED(mDevice.As(&mDumpFile)))
    {
        return;
    }
    if (mDesc.crashDumps == CrashDumps::Full)
    {
        // Otherwise the runtime's default (no overhead), which D3DConfig and PIX may override.
        const D3D12_DUMP_FILE_DRIVER_OPTIONS options = FullDriverOptions(feature.DumpFileDriverOptionsMask);
        const HRESULT hr = mDumpFile->ConfigureDumpFile(options);
        if (FAILED(hr))
        {
            AIR_LOG(Warning, "D3D12", "ConfigureDumpFile(0x{:X}) failed: {}", u32(options), HResultToString(hr));
        }
        // PIX's events reach the driver, and so the dump, only in the driver's annotation mode. It applies
        // to the objects created after it: this runs before the queues and command lists exist.
        D3D12_FEATURE_DATA_USER_DEFINED_ANNOTATION annotation = {};
        ComPtr<ID3D12DeviceTools2> tools;
        if (SUCCEEDED(CheckFeature(D3D12_FEATURE_USER_DEFINED_ANNOTATION, &annotation, sizeof(annotation))) &&
            annotation.Supported && SUCCEEDED(mDevice.As(&tools)))
        {
            tools->SetUserDefinedAnnotationMode(D3D12_USER_DEFINED_ANNOTATION_MODE_DRIVER_RETAIL);
        }
    }
    std::filesystem::path directory;
    if (!mDesc.crashDumpDirectory.empty())
    {
        std::error_code error;
        directory = std::filesystem::absolute(mDesc.crashDumpDirectory, error);
    }
    // Without a directory of our own the runtime keeps them (%LOCALAPPDATA%\CrashDumps); with one the
    // end callback copies them there and the runtime deletes its file, unless D3DConfig or PIX told it
    // to keep it (not keeping is the default, so it is not set here and their setting stands).
    if (directory.empty())
    {
        mDumpFile->RetainDumpFile(TRUE);
    }
    {
        std::lock_guard lock(gState.mutex);
        gState.owner = mDumpFile.Get();
        gState.context = &mCrashContext;
        gState.directory = directory;
        gState.enabled = mCaps.crashDumps;
        gState.writtenBefore = gState.written;
    }
    mDumpFile->SetDumpFileCallbacks(&DumpFileBegin, &DumpFileEnd);
}

void D3D12Device::ReleaseCrashDumps()
{
    if (!mDumpFile)
    {
        return;
    }
    {
        std::lock_guard lock(gState.mutex); // waits for a begin callback that is reading our context
        if (gState.owner == mDumpFile.Get())
        {
            gState.owner = nullptr;
            gState.context = nullptr;
            gState.enabled = false;
        }
    }
    mDumpFile->SetDumpFileCallbacks(nullptr, nullptr);
}

std::filesystem::path WaitForCrashDump(bool dumpExpected)
{
    using namespace std::chrono_literals;
    std::unique_lock lock(gState.mutex);
    if (!gState.enabled)
    {
        return {};
    }
    auto finished = [] { return gState.written > gState.writtenBefore && !gState.writing; };
    // The runtime starts a dump when the OS reports the device error, which may come a little after a
    // call has seen the device removed; it is not written for every removal (not yet for errors the
    // runtime itself detects), so a removal without a device error waits only briefly.
    if (!gState.changed.wait_for(lock, dumpExpected ? 10s : 2s, [&] { return gState.writing || finished(); }))
    {
        return {};
    }
    gState.changed.wait_for(lock, 60s, finished);
    return finished() ? gState.last : std::filesystem::path();
}

void WaitForPendingCrashDump(HRESULT hr)
{
    if (IsDeviceLostResult(hr))
    {
        WaitForCrashDump(true); // the check is about to end the process, which would end the dump too
    }
}

const char* DeviceErrorName(D3D12_DEVICE_ERROR_CODE error)
{
    switch (error)
    {
    case D3D12_DEVICE_ERROR_NONE: return "none";
    case D3D12_DEVICE_ERROR_DEVICE_HUNG: return "hung";
    case D3D12_DEVICE_ERROR_PAGE_FAULT: return "page fault";
    case D3D12_DEVICE_ERROR_UNKNOWN: return "unknown";
    }
    return "?";
}

} // namespace air::rhi::d3d12
