#pragma once

#include "../PipelineStore.h"
#include "D3D12Backend.h"

#include <map>
#include <memory>

namespace air::rhi::d3d12
{

// Only used during pipeline creation. Bind and destruction still use ordinary generational handles.
// Graphics and compute pipelines are kept on disk as the driver compiled them (PipelineStore), each written right
// after its creation. Every member function may be called from any thread; pipelines are created side by side.
class D3D12PipelineCache
{
public:
    D3D12PipelineCache(ID3D12Device5& device, IDXGIAdapter1& adapter, ID3DBlob& root);
    ~D3D12PipelineCache();
    D3D12PipelineCache(const D3D12PipelineCache&) = delete;
    D3D12PipelineCache& operator=(const D3D12PipelineCache&) = delete;

    HRESULT Compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& native, std::string_view name,
                    ComPtr<ID3D12PipelineState>& out, ID3DBlob* customRoot = nullptr);
    HRESULT Graphics(const GraphicsPipelineDesc& desc, const D3D12_PIPELINE_STATE_STREAM_DESC& stream,
                     ComPtr<ID3D12PipelineState>& out);
    HRESULT Trace(const RayTracingPipelineDesc& desc, const D3D12_STATE_OBJECT_DESC& native,
                  D3D12_RAYTRACING_PIPELINE_FLAGS flags, D3D12_STATE_OBJECT_FLAGS stateFlags,
                  ComPtr<ID3D12StateObject>& out);

private:
    using Key = PipelineStore::Key;

    template <typename T> struct Entry
    {
        std::mutex mutex; // guards creation of just this PSO
        ComPtr<T> object;
        u64 lastUse = 0;
    };
    template <typename T> using Table = std::map<Key, std::shared_ptr<Entry<T>>>;
    template <typename T> std::shared_ptr<Entry<T>> Lookup(Table<T>& table, const Key& key, size_t limit);

    HRESULT Pipeline(const Key& key, std::string_view name, const D3D12_COMPUTE_PIPELINE_STATE_DESC* compute,
                     const D3D12_PIPELINE_STATE_STREAM_DESC* graphics, ComPtr<ID3D12PipelineState>& out);
    // From the driver's own blob of it, or compiled where that is empty.
    HRESULT Create(const D3D12_COMPUTE_PIPELINE_STATE_DESC* compute, const D3D12_PIPELINE_STATE_STREAM_DESC* graphics,
                   std::span<const u8> blob, ComPtr<ID3D12PipelineState>& out);

    ID3D12Device5& mDevice;
    bool mEnabled = true;
    std::unique_ptr<PipelineStore> mStore; // none: pipelines are kept in memory only
    std::mutex mMutex;                     // guards the two tables, last-use counters and eviction
    u64 mClock = 0;
    Table<ID3D12PipelineState> mPipelines;
    Table<ID3D12StateObject> mTraces;
    std::atomic<u32> mMemoryHits{0}, mDiskHits{0}, mMisses{0}, mTraceHits{0}, mTraceCreates{0}, mRejected{0};
    std::atomic<u32> mStored{0};
    // Reading the files, the driver's part of what they hold, and what it compiled: summed over the threads that
    // waited.
    std::atomic<u64> mReadMicroseconds{0}, mLoadMicroseconds{0}, mCompileMicroseconds{0};
};

} // namespace air::rhi::d3d12
