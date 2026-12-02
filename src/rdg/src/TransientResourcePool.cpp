#include "air/rdg/TransientResourcePool.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <utility>

namespace air::rdg
{

namespace
{

bool SameDesc(const rhi::TextureDesc& a, const rhi::TextureDesc& b)
{
    return a.dimension == b.dimension && a.format == b.format && a.width == b.width && a.height == b.height &&
           a.depthOrArraySize == b.depthOrArraySize && a.mipLevels == b.mipLevels && a.sampleCount == b.sampleCount &&
           a.usage == b.usage &&
           std::equal(std::begin(a.clearColor), std::end(a.clearColor), std::begin(b.clearColor)) &&
           a.debugName == b.debugName;
}

bool SameDesc(const rhi::BufferDesc& a, const rhi::BufferDesc& b)
{
    return a.size == b.size && a.stride == b.stride && a.usage == b.usage && a.memory == b.memory &&
           a.debugName == b.debugName;
}

u64 AlignUp(u64 value, u64 alignment)
{
    return alignment == 0 ? value : (value + alignment - 1) / alignment * alignment;
}

constexpr u64 kShrinkSlack = 64ull << 20; // a heap at least this much larger than the frames need may shrink

} // namespace

TransientResourcePool::TransientResourcePool(rhi::Device& device, Config config) : mDevice(device), mConfig(config) {}

TransientResourcePool::~TransientResourcePool()
{
    for (Heap& heap : mHeaps)
    {
        if (heap.heap.IsValid())
        {
            for (Entry& entry : heap.entries)
            {
                Release(entry);
            }
            mDevice.DestroyHeap(heap.heap);
        }
    }
}

u32 TransientResourcePool::CreateHeap(u64 size)
{
    Heap heap;
    heap.size = size;
    heap.heap = mDevice.CreateHeap(heap.size, rhi::MemoryLocation::DeviceLocal, "RDG Transient Pool");
    AIR_CHECK(heap.heap.IsValid(), "failed to allocate a {} byte transient heap", heap.size);
    ++mCounters.heapsCreated;
    // Slots stay where they are (a graph holds its slot until EndFrame): a released heap's slot is reused.
    for (u32 i = 0; i < mHeaps.size(); ++i)
    {
        if (!mHeaps[i].heap.IsValid())
        {
            mHeaps[i] = std::move(heap);
            return i;
        }
    }
    mHeaps.push_back(std::move(heap));
    return u32(mHeaps.size() - 1);
}

void TransientResourcePool::ReleaseHeap(Heap& heap)
{
    for (Entry& entry : heap.entries)
    {
        Release(entry);
        ++mCounters.resourcesReleased;
    }
    mDevice.DestroyHeap(heap.heap); // deferred by the device until the GPU has finished the frames using it
    heap = Heap{};
    ++mCounters.heapsReleased;
}

u32 TransientResourcePool::AcquireHeap(u64 bytes, bool* created)
{
    if (created)
    {
        *created = false;
    }
    // The most recently used heap that fits, a resident one before an evicted one: consecutive frames
    // share it (laid out like the frame before when the frame does not change), without waiting for the
    // GPU to finish the earlier frame (see the header).
    u32 best = ~0u;
    for (u32 i = 0; i < mHeaps.size(); ++i)
    {
        const Heap& heap = mHeaps[i];
        if (!heap.heap.IsValid() || heap.inUse || heap.size < bytes)
        {
            continue;
        }
        if (best == ~0u || heap.resident > mHeaps[best].resident ||
            (heap.resident == mHeaps[best].resident && heap.lastUsed > mHeaps[best].lastUsed))
        {
            best = i;
        }
    }
    const u64 fitted = AlignUp(std::max<u64>(bytes, 1), mConfig.heapGranularity);
    bool shrink = false;
    if (best != ~0u && mConfig.shrinkAfterFrames != 0)
    {
        // Far too large for many frames in a row (the resolution went down, a feature was switched off):
        // replaced by one that fits; sooner under pressure.
        Heap& heap = mHeaps[best];
        const bool oversized = heap.size > 2 * fitted && heap.size - fitted >= kShrinkSlack;
        heap.oversizedFrames = oversized ? heap.oversizedFrames + 1 : 0;
        if (oversized && heap.oversizedFrames >= Delay(mConfig.shrinkAfterFrames))
        {
            ReleaseHeap(heap);
            best = ~0u;
            shrink = true;
        }
    }
    if (best == ~0u)
    {
        // Outgrown: some headroom, so that a frame growing step by step (a window being resized) does
        // not make a heap every frame; less under pressure, none over the budget. The idle heaps
        // smaller than the new one only hold frames it holds.
        bool outgrown = false;
        for (const Heap& heap : mHeaps)
        {
            outgrown = outgrown || heap.heap.IsValid();
        }
        const u64 headroom = bytes * mPressure.Scale(mConfig.growthPercent) / 100;
        const u64 size = outgrown && !shrink ? AlignUp(bytes + headroom, mConfig.heapGranularity) : fitted;
        for (Heap& heap : mHeaps)
        {
            if (heap.heap.IsValid() && !heap.inUse && heap.size < size)
            {
                ReleaseHeap(heap);
            }
        }
        best = CreateHeap(size);
        if (created)
        {
            *created = true;
        }
    }
    Heap& heap = mHeaps[best];
    if (!heap.resident)
    {
        // The frame's work waits on the GPU for the page-in (free if the OS had not paged it out yet).
        mDevice.MakeResident({&heap.heap, 1});
        heap.resident = true;
        ++mCounters.heapsMadeResident;
    }
    if (heap.idle)
    {
        mDevice.SetResidencyPriority({&heap.heap, 1}, rhi::ResidencyPriority::InUse);
        heap.idle = false;
    }
    heap.inUse = true;
    heap.lastUsed = mFrame;
    return best;
}

TransientResourcePool::Placement
TransientResourcePool::AcquireTexture(u32 slot, u64 offset, const rhi::TextureDesc& desc, rhi::QueueType firstQueue)
{
    return Acquire(slot, offset, &desc, nullptr, firstQueue);
}

TransientResourcePool::Placement TransientResourcePool::AcquireBuffer(u32 slot, u64 offset, const rhi::BufferDesc& desc,
                                                                      rhi::QueueType firstQueue)
{
    return Acquire(slot, offset, nullptr, &desc, firstQueue);
}

TransientResourcePool::Placement TransientResourcePool::Acquire(u32 slot, u64 offset,
                                                                const rhi::TextureDesc* textureDesc,
                                                                const rhi::BufferDesc* bufferDesc,
                                                                rhi::QueueType firstQueue)
{
    Heap& heap = mHeaps[slot];
    AIR_CHECK(heap.inUse, "TransientResourcePool: heap slot {} was not acquired this frame", slot);
    for (u32 i = 0; i < heap.entries.size(); ++i)
    {
        Entry& entry = heap.entries[i];
        const bool same =
            entry.offset == offset && entry.isTexture == (textureDesc != nullptr) &&
            (textureDesc ? SameDesc(entry.textureDesc, *textureDesc) : SameDesc(entry.bufferDesc, *bufferDesc));
        // The compute queue cannot transition out of graphics-only states (a render target, ...).
        if (entry.inUse || !same || !rhi::IsAccessLegalOnQueue(entry.state, firstQueue))
        {
            continue;
        }
        entry.inUse = true;
        entry.lastUsed = mFrame;
        ++mCounters.resourcesReused;
        return {entry.texture, entry.buffer, entry.state, i, true};
    }
    Entry entry;
    entry.offset = offset;
    entry.isTexture = textureDesc != nullptr;
    if (textureDesc)
    {
        entry.textureDesc = *textureDesc;
        entry.texture = mDevice.CreatePlacedTexture(*textureDesc, heap.heap, offset);
        AIR_CHECK(entry.texture.IsValid(), "failed to place texture '{}'", textureDesc->debugName);
    }
    else
    {
        entry.bufferDesc = *bufferDesc;
        entry.buffer = mDevice.CreatePlacedBuffer(*bufferDesc, heap.heap, offset);
        AIR_CHECK(entry.buffer.IsValid(), "failed to place buffer '{}'", bufferDesc->debugName);
    }
    entry.inUse = true;
    entry.lastUsed = mFrame;
    heap.entries.push_back(std::move(entry));
    ++mCounters.resourcesCreated;
    const Entry& added = heap.entries.back();
    return {added.texture, added.buffer, rhi::Access::None, u32(heap.entries.size() - 1), false};
}

void TransientResourcePool::SetFinalState(u32 slot, u32 entry, rhi::Access state)
{
    mHeaps[slot].entries[entry].state = state;
}

size_t TransientResourcePool::InfoKeyHash::operator()(const InfoKey& key) const
{
    u64 hash = 1469598103934665603ull ^ key.size; // FNV-1a over the fields
    for (const u32 field : key.fields)
    {
        hash = (hash ^ field) * 1099511628211ull;
    }
    return size_t(hash);
}

rhi::AllocationInfo TransientResourcePool::CachedAllocationInfo(const InfoKey& key, const rhi::TextureDesc* textureDesc,
                                                                const rhi::BufferDesc* bufferDesc)
{
    auto [it, inserted] = mInfos.try_emplace(key);
    if (inserted)
    {
        it->second.info =
            textureDesc ? mDevice.GetTextureAllocationInfo(*textureDesc) : mDevice.GetBufferAllocationInfo(*bufferDesc);
    }
    it->second.lastUsed = mFrame;
    return it->second.info;
}

rhi::AllocationInfo TransientResourcePool::GetAllocationInfo(const rhi::TextureDesc& desc)
{
    InfoKey key;
    key.fields[0] = 1; // texture
    key.fields[1] = u32(desc.dimension) | (u32(desc.format) << 8);
    key.fields[2] = desc.width;
    key.fields[3] = desc.height;
    key.fields[4] = desc.depthOrArraySize;
    key.fields[5] = desc.mipLevels;
    key.fields[6] = desc.sampleCount;
    key.fields[7] = u32(desc.usage);
    return CachedAllocationInfo(key, &desc, nullptr);
}

rhi::AllocationInfo TransientResourcePool::GetAllocationInfo(const rhi::BufferDesc& desc)
{
    InfoKey key;
    key.size = desc.size;
    key.fields[0] = 2; // buffer
    key.fields[1] = desc.stride;
    key.fields[2] = u32(desc.usage);
    key.fields[3] = u32(desc.memory);
    return CachedAllocationInfo(key, nullptr, &desc);
}

void TransientResourcePool::Release(Entry& entry)
{
    if (entry.isTexture)
    {
        mDevice.DestroyTexture(entry.texture);
    }
    else
    {
        mDevice.DestroyBuffer(entry.buffer);
    }
}

void TransientResourcePool::EndFrame(u32 slot, u64 graphicsFence)
{
    if (slot != ~0u)
    {
        Heap& heap = mHeaps[slot];
        heap.inUse = false;
        heap.fence = graphicsFence;
        for (Entry& entry : heap.entries)
        {
            entry.inUse = false;
        }
    }
    // What the memory kept for later frames may cost, from the budget after the frame before.
    mPressure = mDevice.GetVideoMemoryBudget().Pressure();
    // Release what has been idle for long: a resource that stopped being placed (a pass went away, a
    // resize), then a heap no frame fitted in (the frame shrank, or grew past it); heaps sooner under
    // pressure.
    ReleaseIdle(Delay(mConfig.retireAfterFrames), mConfig.retireAfterFrames);
    MarkIdle();
    EvictIdle();
    // Descriptions no frame asked for in a while (sizes a window went through while it was resized).
    if (mFrame % 64 == 0)
    {
        std::erase_if(mInfos,
                      [&](const auto& item) { return mFrame - item.second.lastUsed >= mConfig.retireAfterFrames; });
    }
    ++mFrame;

    mStats = mCounters;
    mCounters = {};
    UpdateTotals();
}

void TransientResourcePool::Trim(u32 unusedFrames)
{
    ReleaseIdle(unusedFrames, unusedFrames);
    mStats.heapsReleased += std::exchange(mCounters.heapsReleased, 0u);
    mStats.resourcesReleased += std::exchange(mCounters.resourcesReleased, 0u);
    UpdateTotals();
}

void TransientResourcePool::UpdateTotals()
{
    mStats.heaps = 0;
    mStats.heapBytes = 0;
    mStats.resources = 0;
    mStats.evictedBytes = 0;
    for (const Heap& heap : mHeaps)
    {
        if (!heap.heap.IsValid())
        {
            continue;
        }
        ++mStats.heaps;
        mStats.heapBytes += heap.size;
        mStats.resources += u32(heap.entries.size());
        mStats.evictedBytes += heap.resident ? 0 : heap.size;
    }
}

u32 TransientResourcePool::Delay(u32 relaxedFrames) const
{
    return std::max(mPressure.Scale(relaxedFrames), mDevice.GetFramesInFlight() + 1);
}

void TransientResourcePool::MarkIdle()
{
    // A heap the frame did not take waits for later frames: until then, the first of the process's
    // memory the OS may page out.
    for (Heap& heap : mHeaps)
    {
        if (heap.heap.IsValid() && !heap.inUse && !heap.idle && heap.lastUsed < mFrame)
        {
            mDevice.SetResidencyPriority({&heap.heap, 1}, rhi::ResidencyPriority::Idle);
            heap.idle = true;
        }
    }
}

void TransientResourcePool::EvictIdle()
{
    // While the budget is relaxed an idle heap stays resident until its release: paging it out would
    // only cost a page-in if a frame takes it again.
    if (mConfig.evictAfterFrames == 0 || mPressure.IsRelaxed())
    {
        return;
    }
    const u32 frames = std::max(mPressure.Scale(mConfig.evictAfterFrames), 1u);
    std::vector<rhi::HeapHandle> idle;
    for (Heap& heap : mHeaps)
    {
        if (heap.heap.IsValid() && heap.resident && !heap.inUse && mFrame - heap.lastUsed >= frames)
        {
            heap.resident = false;
            idle.push_back(heap.heap);
        }
    }
    if (!idle.empty())
    {
        mDevice.Evict(idle);
        mCounters.heapsEvicted += u32(idle.size());
    }
}

void TransientResourcePool::ReleaseIdle(u32 heapFrames, u32 entryFrames)
{
    for (Heap& heap : mHeaps)
    {
        // A heap a graph holds keeps its entries where they are: the graph refers to them by index.
        if (!heap.heap.IsValid() || heap.inUse)
        {
            continue;
        }
        if (mFrame - heap.lastUsed >= heapFrames)
        {
            ReleaseHeap(heap);
            continue;
        }
        std::erase_if(heap.entries,
                      [&](Entry& entry)
                      {
                          if (mFrame - entry.lastUsed < entryFrames)
                          {
                              return false;
                          }
                          Release(entry);
                          ++mCounters.resourcesReleased;
                          return true;
                      });
    }
}

} // namespace air::rdg
