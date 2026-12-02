// Direct3D 12 command recording and barrier translation.

#include "D3D12Backend.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"

#include <algorithm>
#include <cstring>
#include <format>

namespace air::rhi::d3d12
{

D3D12CommandList::~D3D12CommandList()
{
    if (mNative)
    {
        if (mRecording)
        {
            mList->Close();
        }
        // Never submitted: both are reusable at once (the allocator's fence is an old one).
        mDevice.ReleaseList(mQueue, std::move(mNative));
        mDevice.ReleaseAllocator(mQueue, std::move(mAllocator));
    }
}

void D3D12CommandList::Begin()
{
    AIR_CHECK(!mRecording, "Begin() on a command list that is already recording");
    if (!mNative)
    {
        mAllocator = mDevice.AcquireAllocator(mQueue);
        mNative = mDevice.AcquireList(mQueue);
    }
    AIR_D3D12_CHECK(mAllocator->allocator->Reset());
    AIR_D3D12_CHECK(mNative->list->Reset(mAllocator->allocator.Get(), nullptr));
    mList = mNative->list.Get();
    mRecording = true;
    mRootStateBound = false;
    mEventDepth = 0;
    mRayTracingPipeline = nullptr;
    mGraphicsPipeline = false;
    mCapture = mDevice.CaptureEnabled();
    mTimestamps = mQueue == QueueType::Copy ? nullptr : mDevice.CurrentTimestampFrame();
    mTimestampBlocks.clear();
    mOpenScopes.clear();
    mClosedScopes.clear();
    mNative->passNames.clear(); // the memory stays with the pooled list
    mNative->passEnds.clear();
}

void D3D12CommandList::End()
{
    AIR_CHECK(mRecording, "End() without Begin()");
    AIR_CHECK(mEventDepth == 0, "{} unbalanced BeginEvent()", mEventDepth);
    if (mTimestamps)
    {
        const TimestampQueries& queries = mTimestamps->queues[size_t(mQueue)];
        for (const TimestampBlock& block : mTimestampBlocks)
        {
            if (block.used > block.begin)
            {
                mList->ResolveQueryData(queries.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, block.begin,
                                        block.used - block.begin, queries.readback.Get(), u64(block.begin) * 8);
            }
        }
    }
    AIR_D3D12_CHECK(mList->Close());
    mRecording = false;
}

D3D12CommandList::Recording D3D12CommandList::DetachRecording()
{
    AIR_CHECK(!mRecording, "Submit() of a command list that is still recording (missing End())");
    mList = nullptr;
    return {std::move(mAllocator), std::move(mNative)};
}

void D3D12CommandList::BindRootState()
{
    if (mRootStateBound || mQueue == QueueType::Copy)
    {
        return;
    }
    ID3D12DescriptorHeap* heap = mDevice.BindlessHeap();
    mList->SetDescriptorHeaps(1, &heap);
    mList->SetComputeRootSignature(mDevice.RootSignature());
    if (mQueue == QueueType::Graphics)
    {
        mList->SetGraphicsRootSignature(mDevice.RootSignature());
    }
    mRootStateBound = true;
}

void D3D12CommandList::Barriers(std::span<const Barrier> barriers)
{
    // On the stack, handed to the list in batches: no allocation per call.
    D3D12_RESOURCE_BARRIER native[64];
    u32 count = 0;
    auto push = [&](const D3D12_RESOURCE_BARRIER& b)
    {
        if (count == std::size(native))
        {
            mList->ResourceBarrier(count, native); // in order, as one call would
            count = 0;
        }
        native[count++] = b;
    };
    auto uavBarrier = [&](ID3D12Resource* resource)
    {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource = resource;
        push(b);
    };
    auto transition = [&](ID3D12Resource* resource, Access before, Access after)
    {
        if (mQueue == QueueType::Copy)
        {
            // The copy queue promotes resources from COMMON to the copy states on use and they decay back to
            // COMMON after the submission; copies require COMMON there (an explicit COPY_DEST fails them).
            return;
        }
        const D3D12_RESOURCE_STATES from = ToStates(before);
        const D3D12_RESOURCE_STATES to = ToStates(after);
        if (from == to)
        {
            // Acceleration structure memory never leaves its state: a build and its use are ordered by a
            // UAV barrier, like UAV writes.
            if (to == D3D12_RESOURCE_STATE_UNORDERED_ACCESS ||
                (to == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE && IsWriteAccess(before)))
            {
                uavBarrier(resource);
            }
            return;
        }
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = resource;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = from;
        b.Transition.StateAfter = to;
        push(b);
    };

    for (const Barrier& barrier : barriers)
    {
        switch (barrier.type)
        {
        case Barrier::Type::Texture:
        {
            D3D12Texture* texture = mDevice.Texture(barrier.texture);
            AIR_CHECK(texture, "barrier on invalid texture");
            if (barrier.discard)
            {
                // First use of a (possibly aliased) transient: activate it in the heap. `before` is
                // its real state: COMMON (Access::None) for a fresh placed resource, where an earlier
                // frame left one the render graph's transient pool reuses.
                D3D12_RESOURCE_BARRIER aliasing = {};
                aliasing.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
                aliasing.Aliasing.pResourceAfter = texture->resource.Get();
                push(aliasing);
            }
            transition(texture->resource.Get(), barrier.before, barrier.after);
            if (mCapture) // the arguments format (allocate) before Capture() could look
            {
                Capture("Barrier tex '{}' {} -> {}{}", texture->desc.debugName, ToString(barrier.before),
                        ToString(barrier.after), barrier.discard ? " discard" : "");
            }
            break;
        }
        case Barrier::Type::Buffer:
        {
            D3D12Buffer* buffer = mDevice.Buffer(barrier.buffer);
            AIR_CHECK(buffer, "barrier on invalid buffer");
            if (buffer->hostVisible || buffer->packed.IsValid())
            {
                // Upload / readback heaps have a fixed state. A packed buffer shares its resource
                // (and so its state) with others: it relies on promotion and decay instead.
                break;
            }
            if (barrier.discard && !buffer->ownsAllocation)
            {
                D3D12_RESOURCE_BARRIER aliasing = {};
                aliasing.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
                aliasing.Aliasing.pResourceAfter = buffer->resource.Get();
                push(aliasing);
            }
            if (Any(buffer->desc.usage & BufferUsage::AccelStructStorage))
            {
                // Acceleration structure memory is created in its state and never leaves it: what orders
                // its builds and uses is a UAV barrier.
                if (IsWriteAccess(barrier.before) || IsWriteAccess(barrier.after))
                {
                    uavBarrier(buffer->resource.Get());
                }
            }
            else
            {
                transition(buffer->resource.Get(), barrier.before, barrier.after);
            }
            if (mCapture)
            {
                Capture("Barrier buf '{}' {} -> {}", buffer->desc.debugName, ToString(barrier.before),
                        ToString(barrier.after));
            }
            break;
        }
        case Barrier::Type::AccelStruct:
        {
            D3D12AccelStruct* as = mDevice.AccelStruct(barrier.accelStruct);
            AIR_CHECK(as, "barrier on invalid acceleration structure");
            uavBarrier(as->resource.Get());
            break;
        }
        case Barrier::Type::Aliasing:
        {
            D3D12_RESOURCE_BARRIER aliasing = {};
            aliasing.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
            push(aliasing);
            break;
        }
        }
    }
    if (count > 0)
    {
        mList->ResourceBarrier(count, native);
    }
}

void D3D12CommandList::ConvertMatrices(std::span<const MatrixConversion> conversions)
{
#if AIR_D3D12_LINEAR_ALGEBRA
    AIR_CHECK(mNative->preview, "ConvertMatrices needs DeviceCaps::linearAlgebra");
    std::vector<D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO> infos;
    infos.reserve(conversions.size());
    for (const MatrixConversion& c : conversions)
    {
        D3D12Buffer* src = mDevice.Buffer(c.src);
        D3D12Buffer* dst = mDevice.Buffer(c.dst);
        AIR_CHECK(src && dst, "ConvertMatrices: invalid buffer");
        AIR_CHECK(c.srcOffset % 128 == 0 && c.dstOffset % 128 == 0,
                  "ConvertMatrices: offsets must be 128-byte aligned");
        D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO info = {};
        info.DestInfo.DestLayout = ToD3D12(c.dstLayout);
        info.DestInfo.DestStride = c.dstStride;
        info.DestInfo.NumRows = c.rows;
        info.DestInfo.NumColumns = c.columns;
        info.DestInfo.DestDataType = ToD3D12(c.dstType);
        info.DestInfo.DestSize = UINT(mDevice.GetMatrixSize(c.rows, c.columns, c.dstType, c.dstLayout, c.dstStride));
        info.SrcInfo.SrcSize = UINT(mDevice.GetMatrixSize(c.rows, c.columns, c.srcType, c.srcLayout, c.srcStride));
        info.SrcInfo.SrcDataType = ToD3D12(c.srcType);
        info.SrcInfo.SrcLayout = ToD3D12(c.srcLayout);
        info.SrcInfo.SrcStride = c.srcStride;
        info.DataDesc.SrcVA = src->address + c.srcOffset;
        info.DataDesc.DestVA = dst->address + c.dstOffset;
        AIR_CHECK(c.srcOffset + info.SrcInfo.SrcSize <= src->desc.size &&
                      c.dstOffset + info.DestInfo.DestSize <= dst->desc.size,
                  "ConvertMatrices: {}x{} matrix out of the bounds of '{}' or '{}'", c.rows, c.columns,
                  src->desc.debugName, dst->desc.debugName);
        infos.push_back(info);
        Capture("ConvertMatrix {}x{} '{}'+{} {} <- '{}'+{} {}", c.rows, c.columns, dst->desc.debugName, c.dstOffset,
                ToString(c.dstLayout), src->desc.debugName, c.srcOffset, ToString(c.srcLayout));
    }
    mNative->preview->ConvertLinearAlgebraMatrix(infos.data(), UINT(infos.size()));
#else
    (void)conversions;
    AIR_CHECK(false, "ConvertMatrices needs the preview Agility SDK (AIR_D3D12_PREVIEW)");
#endif
}

void D3D12CommandList::CopyBuffer(BufferHandle dst, u64 dstOffset, BufferHandle src, u64 srcOffset, u64 size)
{
    D3D12Buffer* d = mDevice.Buffer(dst);
    D3D12Buffer* s = mDevice.Buffer(src);
    AIR_CHECK(d && s, "CopyBuffer: invalid buffer");
    AIR_CHECK(dstOffset + size <= d->desc.size && srcOffset + size <= s->desc.size,
              "CopyBuffer '{}' <- '{}': {} bytes out of range", d->desc.debugName, s->desc.debugName, size);
    AIR_CHECK(!Any(d->desc.usage & BufferUsage::Immutable) || mQueue == QueueType::Copy,
              "CopyBuffer: '{}' is Immutable, written only on the copy queue", d->desc.debugName);
    mList->CopyBufferRegion(d->resource.Get(), d->packed.offset + dstOffset, s->resource.Get(),
                            s->packed.offset + srcOffset, size);
    Capture("CopyBuffer '{}' <- '{}' ({} bytes)", d->desc.debugName, s->desc.debugName, size);
}

namespace
{

D3D12_PLACED_SUBRESOURCE_FOOTPRINT Footprint(const TextureDesc& desc, u32 mip, u64 offset)
{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint = {};
    footprint.Offset = offset;
    footprint.Footprint.Format = ToDxgi(desc.format);
    footprint.Footprint.Width = std::max(1u, desc.width >> mip);
    footprint.Footprint.Height = std::max(1u, desc.height >> mip);
    footprint.Footprint.Depth =
        desc.dimension == TextureDimension::Tex3D ? std::max(1u, desc.depthOrArraySize >> mip) : 1u;
    footprint.Footprint.RowPitch = TextureCopyRowPitch(desc.format, footprint.Footprint.Width);
    return footprint;
}

} // namespace

void D3D12CommandList::CopyBufferToTexture(TextureHandle dst, u32 mip, u32 layer, BufferHandle src, u64 srcOffset)
{
    D3D12Texture* t = mDevice.Texture(dst);
    D3D12Buffer* b = mDevice.Buffer(src);
    AIR_CHECK(t && b, "CopyBufferToTexture: invalid resource");
    srcOffset += b->packed.offset;
    AIR_CHECK(srcOffset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0, "CopyBufferToTexture: offset {} not 512 aligned",
              srcOffset);
    D3D12_TEXTURE_COPY_LOCATION to = {};
    to.pResource = t->resource.Get();
    to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    AIR_CHECK(layer == 0 || (t->desc.dimension == TextureDimension::Tex2D && layer < t->desc.depthOrArraySize),
              "CopyBufferToTexture: layer {} of '{}'", layer, t->desc.debugName);
    to.SubresourceIndex = mip + layer * t->desc.mipLevels;
    D3D12_TEXTURE_COPY_LOCATION from = {};
    from.pResource = b->resource.Get();
    from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    from.PlacedFootprint = Footprint(t->desc, mip, srcOffset);
    mList->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    if (layer == 0)
    {
        Capture("CopyBufferToTexture '{}' mip {} <- '{}'", t->desc.debugName, mip, b->desc.debugName);
    }
    else
    {
        Capture("CopyBufferToTexture '{}' mip {} layer {} <- '{}'", t->desc.debugName, mip, layer, b->desc.debugName);
    }
}

void D3D12CommandList::CopyTextureToBuffer(BufferHandle dst, u64 dstOffset, TextureHandle src, u32 mip)
{
    D3D12Texture* t = mDevice.Texture(src);
    D3D12Buffer* b = mDevice.Buffer(dst);
    AIR_CHECK(t && b, "CopyTextureToBuffer: invalid resource");
    AIR_CHECK(!Any(b->desc.usage & BufferUsage::Immutable), "CopyTextureToBuffer: '{}' is Immutable",
              b->desc.debugName);
    dstOffset += b->packed.offset;
    AIR_CHECK(dstOffset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0, "CopyTextureToBuffer: offset {} not 512 aligned",
              dstOffset);
    D3D12_TEXTURE_COPY_LOCATION to = {};
    to.pResource = b->resource.Get();
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint = Footprint(t->desc, mip, dstOffset);
    D3D12_TEXTURE_COPY_LOCATION from = {};
    from.pResource = t->resource.Get();
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.SubresourceIndex = mip;
    mList->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    Capture("CopyTextureToBuffer '{}' <- '{}' mip {}", b->desc.debugName, t->desc.debugName, mip);
}

void D3D12CommandList::CopyTexture(TextureHandle dst, TextureHandle src)
{
    D3D12Texture* d = mDevice.Texture(dst);
    D3D12Texture* s = mDevice.Texture(src);
    AIR_CHECK(d && s, "CopyTexture: invalid texture");
    mList->CopyResource(d->resource.Get(), s->resource.Get());
    Capture("CopyTexture '{}' <- '{}'", d->desc.debugName, s->desc.debugName);
}

void D3D12CommandList::ClearTexture(TextureHandle handle, const float color[4])
{
    D3D12Texture* t = mDevice.Texture(handle);
    AIR_CHECK(t, "ClearTexture: invalid texture");
    if (Any(t->desc.usage & TextureUsage::RenderTarget))
    {
        mList->ClearRenderTargetView(mDevice.GetRtv(handle), color, 0, nullptr);
    }
    else
    {
        AIR_CHECK(Any(t->desc.usage & TextureUsage::UnorderedAccess),
                  "ClearTexture '{}' needs RenderTarget or UnorderedAccess usage", t->desc.debugName);
        BindRootState();
        const BindlessIndex uav = mDevice.GetBindlessUAV(handle, 0);
        const DescriptorHandles handles = mDevice.GetBindlessDescriptor(uav);
        mList->ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE{handles.gpu}, mDevice.GetUavCpuMirror(uav),
                                             t->resource.Get(), color, 0, nullptr);
    }
    Capture("ClearTexture '{}'", t->desc.debugName);
}

void D3D12CommandList::SetPipeline(PipelineHandle handle)
{
    D3D12Pipeline* pipeline = mDevice.Pipeline(handle);
    AIR_CHECK(pipeline, "SetPipeline: invalid pipeline");
    BindRootState();
    if (pipeline->rayTracing)
    {
        mList->SetPipelineState1(pipeline->stateObject.Get());
        mRayTracingPipeline = pipeline;
    }
    else
    {
        mList->SetPipelineState(pipeline->pso.Get());
        mRayTracingPipeline = nullptr;
    }
    mGraphicsPipeline = pipeline->graphics;
    Capture("SetPipeline '{}'", pipeline->name);
}

void D3D12CommandList::PushConstants(const void* data, u32 size)
{
    AIR_CHECK(size <= kRootConstantCount * 4, "push constants limited to {} bytes, got {}", kRootConstantCount * 4,
              size);
    BindRootState();
    u32 words[kRootConstantCount] = {};
    std::memcpy(words, data, size);
    if (mGraphicsPipeline)
    {
        mList->SetGraphicsRoot32BitConstants(0, (size + 3) / 4, words, 0);
    }
    else
    {
        mList->SetComputeRoot32BitConstants(0, (size + 3) / 4, words, 0);
    }
}

void D3D12CommandList::Dispatch(u32 x, u32 y, u32 z)
{
    mList->Dispatch(x, y, z);
    Capture("Dispatch {}x{}x{}", x, y, z);
}

void D3D12CommandList::DispatchIndirect(BufferHandle args, u64 offset)
{
    D3D12Buffer* b = mDevice.Buffer(args);
    AIR_CHECK(b, "DispatchIndirect: invalid buffer");
    AIR_CHECK(Any(b->desc.usage & BufferUsage::Indirect), "DispatchIndirect: '{}' lacks BufferUsage::Indirect",
              b->desc.debugName);
    AIR_CHECK(offset % 4 == 0 && offset + 12 <= b->desc.size, "DispatchIndirect: offset {} out of '{}' ({} bytes)",
              offset, b->desc.debugName, b->desc.size);
    mList->ExecuteIndirect(mDevice.DispatchSignature(), 1, b->resource.Get(), b->packed.offset + offset, nullptr, 0);
    Capture("DispatchIndirect '{}' +{}", b->desc.debugName, offset);
}

void D3D12CommandList::DispatchRays(u32 width, u32 height, u32 depth)
{
    AIR_CHECK(mRayTracingPipeline, "DispatchRays without a ray tracing pipeline");
    D3D12_DISPATCH_RAYS_DESC desc = {};
    desc.RayGenerationShaderRecord = mRayTracingPipeline->rayGen;
    desc.MissShaderTable = mRayTracingPipeline->miss;
    desc.HitGroupTable = mRayTracingPipeline->hitGroups;
    desc.Width = width;
    desc.Height = height;
    desc.Depth = depth;
    mList->DispatchRays(&desc);
    Capture("DispatchRays {}x{}x{}", width, height, depth);
}

void D3D12CommandList::BeginRenderPass(TextureHandle target, const float* clearColor)
{
    D3D12Texture* t = mDevice.Texture(target);
    AIR_CHECK(t, "BeginRenderPass: invalid texture");
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv = mDevice.GetRtv(target);
    BindRootState();
    mList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    const D3D12_VIEWPORT viewport = {0, 0, float(t->desc.width), float(t->desc.height), 0, 1};
    const D3D12_RECT scissor = {0, 0, LONG(t->desc.width), LONG(t->desc.height)};
    mList->RSSetViewports(1, &viewport);
    mList->RSSetScissorRects(1, &scissor);
    if (clearColor)
    {
        mList->ClearRenderTargetView(rtv, clearColor, 0, nullptr);
    }
    Capture("BeginRenderPass '{}'", t->desc.debugName);
}

void D3D12CommandList::EndRenderPass()
{
    Capture("EndRenderPass");
}

void D3D12CommandList::BeginRendering(const RenderingDesc& desc)
{
    AIR_CHECK(mQueue == QueueType::Graphics, "BeginRendering on the {} queue", ToString(mQueue));
    AIR_CHECK(desc.colorCount <= RenderingDesc::kMaxColors && (desc.colorCount > 0 || desc.depth.IsValid()),
              "BeginRendering: {} render targets{}", desc.colorCount, desc.depth.IsValid() ? " and depth" : "");
    BindRootState();
    D3D12_CPU_DESCRIPTOR_HANDLE rtvs[RenderingDesc::kMaxColors] = {};
    u32 width = desc.width;
    u32 height = desc.height;
    for (u32 i = 0; i < desc.colorCount; ++i)
    {
        rtvs[i] = mDevice.GetRtv(desc.colors[i]);
        if (width == 0)
        {
            width = mDevice.Texture(desc.colors[i])->desc.width;
            height = mDevice.Texture(desc.colors[i])->desc.height;
        }
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = {};
    if (desc.depth.IsValid())
    {
        dsv = mDevice.GetDsv(desc.depth, desc.depthLayer, desc.depthReadOnly);
        if (width == 0)
        {
            width = mDevice.Texture(desc.depth)->desc.width;
            height = mDevice.Texture(desc.depth)->desc.height;
        }
    }
    mList->OMSetRenderTargets(desc.colorCount, rtvs, FALSE, desc.depth.IsValid() ? &dsv : nullptr);
    const D3D12_VIEWPORT viewport = {0, 0, float(width), float(height), 0, 1};
    const D3D12_RECT scissor = {0, 0, LONG(width), LONG(height)};
    mList->RSSetViewports(1, &viewport);
    mList->RSSetScissorRects(1, &scissor);
    mList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    if (desc.clearColor)
    {
        for (u32 i = 0; i < desc.colorCount; ++i)
        {
            mList->ClearRenderTargetView(rtvs[i], desc.clearColor, 0, nullptr);
        }
    }
    if (desc.depth.IsValid() && desc.clearDepth)
    {
        mList->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, desc.depthClear, 0, 0, nullptr);
    }
    Capture("BeginRendering {} targets{} {}x{}", desc.colorCount, desc.depth.IsValid() ? " and depth" : "", width,
            height);
}

void D3D12CommandList::EndRendering()
{
    mList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    Capture("EndRendering");
}

void D3D12CommandList::Draw(u32 vertexCount, u32 instanceCount, u32 firstVertex, u32 firstInstance)
{
    AIR_CHECK(mGraphicsPipeline, "Draw without a graphics pipeline");
    mList->DrawInstanced(vertexCount, instanceCount, firstVertex, firstInstance);
    Capture("Draw {} x{}", vertexCount, instanceCount);
}

void D3D12CommandList::DispatchMesh(u32 x, u32 y, u32 z)
{
    AIR_CHECK(mGraphicsPipeline && mNative->list6, "DispatchMesh without a mesh pipeline on a mesh shader device");
    mNative->list6->DispatchMesh(x, y, z);
    Capture("DispatchMesh {}x{}x{}", x, y, z);
}

void D3D12CommandList::DispatchMeshIndirect(BufferHandle args, u64 offset)
{
    AIR_CHECK(mGraphicsPipeline && mNative->list6,
              "DispatchMeshIndirect without a mesh pipeline on a mesh shader device");
    D3D12Buffer* b = mDevice.Buffer(args);
    AIR_CHECK(b, "DispatchMeshIndirect: invalid buffer");
    AIR_CHECK(Any(b->desc.usage & BufferUsage::Indirect), "DispatchMeshIndirect: '{}' lacks BufferUsage::Indirect",
              b->desc.debugName);
    AIR_CHECK(offset % 4 == 0 && offset + 12 <= b->desc.size, "DispatchMeshIndirect: offset {} out of '{}' ({} bytes)",
              offset, b->desc.debugName, b->desc.size);
    mList->ExecuteIndirect(mDevice.DispatchMeshSignature(), 1, b->resource.Get(), b->packed.offset + offset, nullptr,
                           0);
    Capture("DispatchMeshIndirect '{}' +{}", b->desc.debugName, offset);
}

u32 D3D12CommandList::AllocateTimestamp()
{
    if (mTimestampBlocks.empty() || mTimestampBlocks.back().used == mTimestampBlocks.back().begin + kTimestampBlock)
    {
        const u32 begin = mTimestamps->queues[size_t(mQueue)].next.fetch_add(kTimestampBlock);
        if (begin + kTimestampBlock > kMaxTimestampsPerFrame)
        {
            return ~0u; // out of queries this frame: the scope is not timed
        }
        mTimestampBlocks.push_back({begin, begin});
    }
    return mTimestampBlocks.back().used++;
}

void D3D12CommandList::BeginEvent(std::string_view name)
{
    if (mEventDepth++ == 0)
    {
        // A render graph pass: the device's crash context lists it.
        mNative->passNames.append(name);
        mNative->passEnds.push_back(u32(mNative->passNames.size()));
    }
    // Null-terminated on the stack (long names are cut): no allocation per event.
    char text[256];
    const size_t length = std::min(name.size(), sizeof(text) - 1);
    std::memcpy(text, name.data(), length);
    text[length] = '\0';
#if AIR_WITH_PIX
    // PIX's own event format (also a CPU timing event), one colour per feature: the name up to its first '.'.
    const std::string_view feature = name.substr(0, name.find('.'));
    const BYTE colour = BYTE(std::hash<std::string_view>{}(feature));
    PIXBeginEvent(mList, PIX_COLOR_INDEX(colour), "%s", text);
#else
    // PIX convention: metadata 1 = ANSI string (also shown by RenderDoc and Nsight).
    mList->BeginEvent(1, text, UINT(length + 1));
#endif
    if (mTimestamps)
    {
        const u32 index = AllocateTimestamp();
        if (index != ~0u)
        {
            mList->EndQuery(mTimestamps->queues[size_t(mQueue)].heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, index);
        }
        mOpenScopes.push_back({std::string(name), index}); // profiling only
    }
    Capture("BeginEvent '{}'", name);
}

void D3D12CommandList::EndEvent()
{
    AIR_CHECK(mEventDepth > 0, "EndEvent without BeginEvent");
    --mEventDepth;
    if (mTimestamps && !mOpenScopes.empty())
    {
        OpenScope scope = std::move(mOpenScopes.back());
        mOpenScopes.pop_back();
        const u32 index = scope.begin == ~0u ? ~0u : AllocateTimestamp();
        if (index != ~0u)
        {
            mList->EndQuery(mTimestamps->queues[size_t(mQueue)].heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, index);
            mClosedScopes.push_back({std::move(scope.name), mQueue, u32(mOpenScopes.size()), scope.begin, index});
        }
    }
#if AIR_WITH_PIX
    PIXEndEvent(mList);
#else
    mList->EndEvent();
#endif
    Capture("EndEvent");
}

void* D3D12CommandList::GetNativeHandle()
{
    mRootStateBound = false; // native code may change heaps and root signatures
    mRayTracingPipeline = nullptr;
    return mList;
}

} // namespace air::rhi::d3d12
