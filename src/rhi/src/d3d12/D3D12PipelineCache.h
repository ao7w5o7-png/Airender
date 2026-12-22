#pragma once

#include "D3D12Backend.h"

#include <array>
#include <map>
#include <memory>
#include <set>

namespace air::rhi::d3d12
{

// Only used during pipeline creation. Bind and destruction still use ordinary generational handles.
// The driver library is immutable while recording and flushed at device shutdown if a PSO was added.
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
    using Key = std::array<u8, 32>;

    template <typename T> struct Entry
    {
        std::mutex mutex; // guards creation of just this PSO, including loads of the same name from the library
        ComPtr<T> object;
        u64 lastUse = 0;
    };
    template <typename T> using Table = std::map<Key, std::shared_ptr<Entry<T>>>;
    template <typename T> std::shared_ptr<Entry<T>> Lookup(Table<T>& table, const Key& key, size_t limit);

    HRESULT Pipeline(const Key& key, std::string_view name, const D3D12_COMPUTE_PIPELINE_STATE_DESC* compute,
                     const D3D12_PIPELINE_STATE_STREAM_DESC* graphics, ComPtr<ID3D12PipelineState>& out);
    bool Load();
    void Save();

    ID3D12Device5& mDevice;
    bool mEnabled = true;
    Key mIdentity{};
    std::filesystem::path mFile;
    std::vector<u8> mBacking; // CreatePipelineLibrary borrows these bytes until the library is released
    ComPtr<ID3D12PipelineLibrary1> mLibrary;
    std::set<Key> mKeys;
    std::mutex mMutex; // guards the two tables, last-use counters and eviction during cold creation
    u64 mClock = 0;
    Table<ID3D12PipelineState> mPipelines;
    Table<ID3D12StateObject> mTraces;
    std::atomic<u32> mMemoryHits{0}, mDiskHits{0}, mMisses{0}, mTraceHits{0}, mTraceCreates{0}, mRejected{0};
    u32 mStored = 0;
    u64 mDiskBytes = 0;
};

} // namespace air::rhi::d3d12
