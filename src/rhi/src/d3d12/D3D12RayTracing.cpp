// Direct3D 12 pipelines: compute PSOs, DXR acceleration structures, state objects and shader tables.

#include "D3D12Backend.h"
#include "D3D12PipelineCache.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/rhi/PipelineRecipes.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <format>
#include <memory>
#include <unordered_set>
#include <vector>

namespace air::rhi::d3d12
{

namespace
{

std::wstring Widen(std::string_view text)
{
    return std::wstring(text.begin(), text.end()); // entry point names are ASCII
}

D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS BuildFlags(bool allowUpdate, bool fastTrace)
{
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags =
        fastTrace ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE
                  : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD;
    if (allowUpdate)
    {
        flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE;
    }
    return flags;
}

ComPtr<ID3D12Resource> CreateUploadBuffer(ID3D12Device5* device, u64 size, std::string_view name)
{
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = AlignUp(size, 256);
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> resource;
    AIR_D3D12_CHECK(device->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&resource)));
    const std::wstring wide = Widen(name);
    resource->SetName(wide.c_str());
    return resource;
}

} // namespace

// ---------------------------------------------------------------------------
// Acceleration structures
// ---------------------------------------------------------------------------

AccelStructHandle D3D12Device::CreateBlas(const BlasDesc& desc)
{
    D3D12AccelStruct as;
    as.blas = desc;
    for (const RayTracingGeometryTriangles& g : desc.geometries)
    {
        D3D12Buffer* vertices = mBuffers.Get(g.vertexBuffer);
        D3D12Buffer* indices = mBuffers.Get(g.indexBuffer);
        AIR_CHECK(vertices, "BLAS '{}': invalid vertex buffer", desc.debugName);
        D3D12_RAYTRACING_GEOMETRY_DESC geometry = {};
        geometry.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        geometry.Flags = g.opaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        geometry.Triangles.VertexBuffer.StartAddress = vertices->address + g.vertexOffset;
        geometry.Triangles.VertexBuffer.StrideInBytes = g.vertexStride;
        geometry.Triangles.VertexCount = g.vertexCount;
        geometry.Triangles.VertexFormat = ToDxgi(g.vertexFormat);
        if (indices)
        {
            geometry.Triangles.IndexBuffer = indices->address + g.indexOffset;
            geometry.Triangles.IndexCount = g.indexCount;
            geometry.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
        }
        as.geometries.push_back(geometry);
        if (g.opacityMicromaps.IsValid())
        {
            AddOpacityMicromaps(as, g, desc.debugName);
        }
    }
    LinkOpacityMicromaps(as, as.geometries);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
    inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    inputs.Flags = BuildFlags(desc.allowUpdate, desc.preferFastTrace);
    inputs.NumDescs = UINT(as.geometries.size());
    inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    inputs.pGeometryDescs = as.geometries.data();
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild = {};
    mDevice->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
    as.scratchSize = AlignUp(
        std::max(prebuild.ScratchDataSizeInBytes, desc.allowUpdate ? prebuild.UpdateScratchDataSizeInBytes : 0ull),
        kBlasScratchAlignment);

    if (!CreateAccelStructStorage(as, prebuild.ResultDataMaxSizeInBytes, desc.debugName))
    {
        return {};
    }
    return mAccelStructs.Allocate(std::move(as));
}

bool D3D12Device::CreateAccelStructStorage(D3D12AccelStruct& as, u64 size, const std::string& name)
{
    const char* kind = as.isTlas ? "TLAS" : "BLAS";
    size = AlignUp(size, 256);
    if (ShouldPackAccelStruct(size))
    {
        auto packed = AllocatePacked(PackedAccelStruct, size, 0, name);
        if (!packed)
        {
            AIR_LOG(Error, "D3D12", "out of video memory for {} '{}'", kind, name);
            return false;
        }
        as.packed = packed->range;
        as.allocation = packed->allocation;
        as.resource = std::move(packed->resource);
        as.address = as.resource->GetGPUVirtualAddress() + as.packed.offset;
        return true;
    }
    const BufferDesc storage = {.size = size, .usage = BufferUsage::AccelStructStorage, .debugName = name};
    const AllocationInfo info = GetBufferAllocationInfo(storage);
    auto allocation = mAllocator->Allocate({MemoryTypeKey(MemoryLocation::DeviceLocal, kPlacedCategory),
                                            MemoryLocation::DeviceLocal, info.size, info.alignment});
    if (!allocation)
    {
        AIR_LOG(Error, "D3D12", "out of video memory for {} '{}'", kind, name);
        return false;
    }
    const D3D12_RESOURCE_DESC rd = MakeBufferResourceDesc(storage);
    AIR_D3D12_CHECK(mDevice->CreatePlacedResource(static_cast<ID3D12Heap*>(allocation->nativeHeap), allocation->offset,
                                                  &rd, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, nullptr,
                                                  IID_PPV_ARGS(&as.resource)));
    as.resource->SetName(Widen(name).c_str());
    as.allocation = *allocation;
    as.address = as.resource->GetGPUVirtualAddress();
    return true;
}

AccelStructHandle D3D12Device::CreateTlas(const TlasDesc& desc)
{
    AIR_CHECK(desc.maxInstances > 0, "TLAS '{}' needs maxInstances > 0", desc.debugName);
    D3D12AccelStruct as;
    as.isTlas = true;
    as.tlas = desc;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};
    inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    inputs.Flags = BuildFlags(desc.allowUpdate, true);
    inputs.NumDescs = desc.maxInstances;
    inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild = {};
    mDevice->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);
    // (Refits take their own scratch size, usually less.)
    as.scratchSize = AlignUp(
        std::max(prebuild.ScratchDataSizeInBytes, desc.allowUpdate ? prebuild.UpdateScratchDataSizeInBytes : 0ull),
        256);

    if (!CreateAccelStructStorage(as, prebuild.ResultDataMaxSizeInBytes, desc.debugName))
    {
        return {};
    }

    // Enough slots that a build never reuses instance memory the GPU may still read.
    as.ringSlots = mDesc.framesInFlight + 2;
    const u64 slotSize = AlignUp(u64(desc.maxInstances) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), 256);
    as.instanceRing = CreateUploadBuffer(mDevice.Get(), slotSize * as.ringSlots, desc.debugName + ".Instances");
    void* mapped = nullptr;
    const D3D12_RANGE noRead = {0, 0};
    AIR_D3D12_CHECK(as.instanceRing->Map(0, &noRead, &mapped));
    as.instanceMapped = static_cast<u8*>(mapped);
    return mAccelStructs.Allocate(std::move(as));
}

void D3D12Device::DestroyAccelStruct(AccelStructHandle handle)
{
    mAccelStructs.Modify(handle, [](D3D12AccelStruct& r) { r.destroyed = true; });
    DeferDelete(
        [this, handle]
        {
            D3D12AccelStruct* as = mAccelStructs.Get(handle);
            AIR_CHECK(as, "DestroyAccelStruct on stale handle");
            ReleaseDescriptor(as->srv);
            as->resource.Reset();
            as->instanceRing.Reset();
            if (as->packed.IsValid())
            {
                FreePacked(as->packed);
            }
            else
            {
                mAllocator->Free(as->allocation);
            }
            mAccelStructs.Free(handle);
        });
}

u64 D3D12Device::GetAccelStructSize(AccelStructHandle handle)
{
    D3D12AccelStruct* as = mAccelStructs.Get(handle);
    AIR_CHECK(as, "GetAccelStructSize: invalid handle");
    return as->allocation.size;
}

u64 D3D12Device::GetAccelStructScratchSize(AccelStructHandle handle)
{
    D3D12AccelStruct* as = mAccelStructs.Get(handle);
    AIR_CHECK(as, "GetAccelStructScratchSize: invalid handle");
    return as->scratchSize;
}

BindlessIndex D3D12Device::GetBindlessSRV(AccelStructHandle handle)
{
    D3D12AccelStruct* as = mAccelStructs.Get(handle);
    AIR_CHECK(as && as->isTlas, "GetBindlessSRV: invalid TLAS");
    return LazyView(as->srv,
                    [&](BindlessIndex index)
                    {
                        D3D12_SHADER_RESOURCE_VIEW_DESC srv = {};
                        srv.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
                        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                        srv.RaytracingAccelerationStructure.Location = as->address;
                        mDevice->CreateShaderResourceView(nullptr, &srv, CpuHandle(index));
                    });
}

void D3D12CommandList::RecordBlas(D3D12AccelStruct& as, D3D12_GPU_VIRTUAL_ADDRESS scratch, bool refit)
{
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build = {};
    build.DestAccelerationStructureData = as.address;
    build.ScratchAccelerationStructureData = scratch;
    build.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    build.Inputs.Flags = BuildFlags(as.blas.allowUpdate, as.blas.preferFastTrace);
    if (refit)
    {
        AIR_CHECK(as.blas.allowUpdate && std::atomic_ref<u32>(as.blasBuilt).load(),
                  "BLAS '{}': refit needs a prior build with allowUpdate", as.blas.debugName);
        build.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        build.SourceAccelerationStructureData = as.address;
    }
    else if (as.blas.allowUpdate)
    {
        std::atomic_ref<u32>(as.blasBuilt).store(1);
    }
    build.Inputs.NumDescs = UINT(as.geometries.size());
    build.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    build.Inputs.pGeometryDescs = as.geometries.data();
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> linked; // geometries with opacity micromaps point at `as`
    if (!as.ommTriangles.empty())
    {
        linked = as.geometries;
        D3D12Device::LinkOpacityMicromaps(as, linked);
        build.Inputs.pGeometryDescs = linked.data();
    }
    mList->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
}

void D3D12CommandList::BuildBlas(AccelStructHandle handle, BufferHandle scratchHandle)
{
    D3D12AccelStruct* as = mDevice.AccelStruct(handle);
    D3D12Buffer* scratch = mDevice.Buffer(scratchHandle);
    AIR_CHECK(as && !as->isTlas && !as->micromaps, "BuildBlas: invalid BLAS");
    AIR_CHECK(scratch && scratch->desc.size >= as->scratchSize, "BuildBlas '{}': scratch buffer too small",
              as->blas.debugName);
    RecordBlas(*as, scratch->address, false);

    // Builds are always followed by a UAV barrier: the result feeds TLAS builds / traces and the
    // scratch buffer is usually reused by the next build.
    D3D12_RESOURCE_BARRIER barriers[2] = {};
    barriers[0].Type = barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barriers[0].UAV.pResource = as->resource.Get();
    barriers[1].UAV.pResource = scratch->resource.Get();
    mList->ResourceBarrier(2, barriers);
    Capture("BuildBlas '{}'", as->blas.debugName);
}

void D3D12CommandList::BuildBlasBatch(std::span<const BlasBuild> builds, BufferHandle scratchHandle)
{
    if (builds.empty())
    {
        return;
    }
    AIR_CHECK(mQueue != QueueType::Copy, "BuildBlasBatch on the copy queue");
    D3D12Buffer* scratch = mDevice.Buffer(scratchHandle);
    AIR_CHECK(scratch && Any(scratch->desc.usage & BufferUsage::UnorderedAccess),
              "BuildBlasBatch: expected UAV scratch memory");
    // Previous traces read these trees through the old TLAS. Order them before the batch, then make all trees
    // visible to the next TLAS build and release the scratch buffer for reuse. No barriers between independent trees.
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    mList->ResourceBarrier(1, &barrier);
#ifndef NDEBUG
    std::unordered_set<const D3D12AccelStruct*> targets;
#endif
    u64 end = 0;
    size_t refits = 0;
    for (const BlasBuild& op : builds)
    {
        D3D12AccelStruct* as = mDevice.AccelStruct(op.blas);
        AIR_CHECK(as && !as->isTlas && !as->micromaps && !as->destroyed, "BuildBlasBatch: invalid BLAS");
        AIR_DCHECK(targets.insert(as).second, "BuildBlasBatch: duplicate BLAS '{}'", as->blas.debugName);
        AIR_CHECK(op.scratchOffset >= end && (scratch->address + op.scratchOffset) % kBlasScratchAlignment == 0 &&
                      op.scratchOffset <= scratch->desc.size &&
                      as->scratchSize <= scratch->desc.size - op.scratchOffset,
                  "BuildBlasBatch: invalid scratch range for '{}'", as->blas.debugName);
        end = op.scratchOffset + as->scratchSize;
        RecordBlas(*as, scratch->address + op.scratchOffset, op.refit);
        refits += op.refit;
    }
    mList->ResourceBarrier(1, &barrier);
    Capture("BuildBlasBatch count {} refits {} scratch '{}'", builds.size(), refits, scratch->desc.debugName);
}

void D3D12CommandList::BuildTlas(AccelStructHandle handle, std::span<const TlasInstance> instances,
                                 BufferHandle scratchHandle)
{
    D3D12AccelStruct* as = mDevice.AccelStruct(handle);
    D3D12Buffer* scratch = mDevice.Buffer(scratchHandle);
    AIR_CHECK(as && as->isTlas, "BuildTlas: invalid TLAS");
    AIR_CHECK(instances.size() <= as->tlas.maxInstances, "TLAS '{}': {} instances > maxInstances {}",
              as->tlas.debugName, instances.size(), as->tlas.maxInstances);
    AIR_CHECK(scratch && scratch->desc.size >= as->scratchSize, "BuildTlas '{}': scratch buffer too small",
              as->tlas.debugName);

    const u64 slotSize = AlignUp(u64(as->tlas.maxInstances) * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), 256);
    const u32 slot = std::atomic_ref<u32>(as->nextSlot).fetch_add(1) % as->ringSlots;
    auto* descs = reinterpret_cast<D3D12_RAYTRACING_INSTANCE_DESC*>(as->instanceMapped + slot * slotSize);
    for (size_t i = 0; i < instances.size(); ++i)
    {
        const TlasInstance& in = instances[i];
        D3D12AccelStruct* blas = mDevice.AccelStruct(in.blas);
        AIR_CHECK(blas && !blas->isTlas, "TLAS '{}': instance {} has an invalid BLAS", as->tlas.debugName, i);
        D3D12_RAYTRACING_INSTANCE_DESC desc = {};
        std::memcpy(desc.Transform, in.transform, sizeof(desc.Transform));
        desc.InstanceID = in.instanceId & 0xFFFFFF;
        desc.InstanceMask = in.mask & 0xFF;
        desc.InstanceContributionToHitGroupIndex = in.hitGroupOffset & 0xFFFFFF;
        desc.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE |
                     (in.opaque           ? D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE
                      : in.forceNonOpaque ? D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE
                                          : D3D12_RAYTRACING_INSTANCE_FLAG_NONE);
        desc.AccelerationStructure = blas->address;
        descs[i] = desc;
    }

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build = {};
    build.DestAccelerationStructureData = as->address;
    build.ScratchAccelerationStructureData = scratch->address;
    build.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    build.Inputs.Flags = BuildFlags(as->tlas.allowUpdate, true);
    build.Inputs.NumDescs = UINT(instances.size());
    build.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    build.Inputs.InstanceDescs = as->instanceRing->GetGPUVirtualAddress() + slot * slotSize;
    mList->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
    std::atomic_ref<u32>(as->builtInstances).store(u32(instances.size()));

    D3D12_RESOURCE_BARRIER barriers[2] = {};
    barriers[0].Type = barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barriers[0].UAV.pResource = as->resource.Get();
    barriers[1].UAV.pResource = scratch->resource.Get();
    mList->ResourceBarrier(2, barriers);
    Capture("BuildTlas '{}' instances {}", as->tlas.debugName, instances.size());
}

void D3D12CommandList::BuildTlasFromBuffer(AccelStructHandle handle, BufferHandle instancesHandle, u64 offset,
                                           u32 count, BufferHandle scratchHandle, bool refit)
{
    D3D12AccelStruct* as = mDevice.AccelStruct(handle);
    D3D12Buffer* instances = mDevice.Buffer(instancesHandle);
    D3D12Buffer* scratch = mDevice.Buffer(scratchHandle);
    AIR_CHECK(as && as->isTlas, "BuildTlasFromBuffer: invalid TLAS");
    AIR_CHECK(count <= as->tlas.maxInstances, "TLAS '{}': {} instances > maxInstances {}", as->tlas.debugName, count,
              as->tlas.maxInstances);
    AIR_CHECK(instances && offset % 16 == 0 && offset + u64(count) * kTlasInstanceBytes <= instances->desc.size,
              "TLAS '{}': the instance buffer does not hold {} instances at offset {}", as->tlas.debugName, count,
              offset);
    AIR_CHECK(scratch && scratch->desc.size >= as->scratchSize, "BuildTlasFromBuffer '{}': scratch buffer too small",
              as->tlas.debugName);
    static_assert(sizeof(D3D12_RAYTRACING_INSTANCE_DESC) == kTlasInstanceBytes);
    std::atomic_ref<u32> built(as->builtInstances);
    AIR_CHECK(!refit || (as->tlas.allowUpdate && built.load() == count),
              "TLAS '{}': a refit of {} instances needs a build anew of as many before it (allowUpdate {}; last build "
              "anew: {} instances, -1: none)",
              as->tlas.debugName, count, as->tlas.allowUpdate,
              built.load() == D3D12AccelStruct::kNotBuilt ? -1 : i64(built.load()));
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build = {};
    build.DestAccelerationStructureData = as->address;
    build.ScratchAccelerationStructureData = scratch->address;
    build.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    build.Inputs.Flags = BuildFlags(as->tlas.allowUpdate, true);
    if (refit) // in place: the source is the destination
    {
        build.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        build.SourceAccelerationStructureData = as->address;
    }
    else
    {
        built.store(count);
    }
    build.Inputs.NumDescs = count;
    build.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    build.Inputs.InstanceDescs = instances->address + offset;
    // Rays traced through the TLAS earlier in the list (a scene's dynamics step through the one an earlier frame
    // built) finish before the build overwrites it.
    D3D12_RESOURCE_BARRIER before = {};
    before.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    before.UAV.pResource = as->resource.Get();
    mList->ResourceBarrier(1, &before);
    mList->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
    D3D12_RESOURCE_BARRIER barriers[2] = {};
    barriers[0].Type = barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barriers[0].UAV.pResource = as->resource.Get();
    barriers[1].UAV.pResource = scratch->resource.Get();
    mList->ResourceBarrier(2, barriers);
    Capture("BuildTlasFromBuffer '{}' instances {} from '{}'+{}{}", as->tlas.debugName, count,
            instances->desc.debugName, offset, refit ? " refit" : "");
}

// ---------------------------------------------------------------------------
// Clustered geometry
// ---------------------------------------------------------------------------

#if AIR_D3D12_CLUSTERS
namespace
{

static_assert(sizeof(D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS) == kClusterBuildArgsBytes);
static_assert(sizeof(D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS) == kBlasFromClasArgsBytes);
static_assert(sizeof(D3D12_RTAS_OPERATION_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES_ARGS) == kClusterTemplateArgsBytes);
static_assert(sizeof(D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS) == kInstantiateTemplateArgsBytes);
static_assert(D3D12_RAYTRACING_CLAS_BYTE_ALIGNMENT == kClasAlignment);
static_assert(D3D12_RAYTRACING_CLUSTER_TEMPLATE_BYTE_ALIGNMENT == kClusterTemplateAlignment);
static_assert(offsetof(ClusterTemplateArgs, triangleCount) ==
                  offsetof(D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS, TriangleCount) &&
              offsetof(ClusterTemplateArgs, geometryIndexAndFlags) ==
                  offsetof(D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS, BaseGeometryIndexAndFlags) &&
              offsetof(ClusterTemplateArgs, indexStride) ==
                  offsetof(D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS, IndexBufferStride) &&
              offsetof(ClusterTemplateArgs, indexBuffer) ==
                  offsetof(D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS, IndexBuffer) &&
              offsetof(ClusterTemplateArgs, boundsLimit) ==
                  offsetof(D3D12_RTAS_OPERATION_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES_ARGS,
                           InstantiationBoundingBoxLimit));
static_assert(offsetof(InstantiateTemplateArgs, clusterTemplate) ==
                  offsetof(D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS, ClusterTemplate) &&
              offsetof(InstantiateTemplateArgs, vertexBuffer) ==
                  offsetof(D3D12_RTAS_OPERATION_INSTANTIATE_CLUSTER_TEMPLATES_ARGS, VertexBuffer));
// The partitioned TLAS's operations as the GPU writes them (PartitionedTlasDesc).
static_assert(sizeof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION) == kPtlasOpBytes);
static_assert(offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION, ArgCount) == 4 &&
              offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION, ArgData) == 8);
static_assert(sizeof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS) == kPtlasWriteInstanceBytes);
static_assert(offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS, InstanceID) == 48 &&
              offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS, InstanceFlags) == 60 &&
              offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS, AccelerationStructure) == 64 &&
              offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS, PartitionIndex) == 76 &&
              offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS, ExplicitAABB) == 80);
static_assert(sizeof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_UPDATE_INSTANCE_ARGS) == kPtlasUpdateInstanceBytes);
static_assert(offsetof(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_UPDATE_INSTANCE_ARGS, AccelerationStructure) == 8);
static_assert(D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TYPE_WRITE_INSTANCE == kPtlasOpWriteInstance &&
              D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TYPE_UPDATE_INSTANCE == kPtlasOpUpdateInstance);
static_assert(D3D12_RTAS_PARTITIONED_TLAS_PARTITION_INDEX_GLOBAL_PARTITION == kPtlasGlobalPartition &&
              D3D12_RTAS_PARTITIONED_TLAS_INSTANCE_FLAG_ENABLE_EXPLICIT_AABB == kPtlasInstanceFlagExplicitBounds &&
              D3D12_RTAS_PARTITIONED_TLAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE == kTlasInstanceFlagCullDisable &&
              D3D12_RTAS_PARTITIONED_TLAS_INSTANCE_FLAG_FORCE_OPAQUE == kTlasInstanceFlagForceOpaque &&
              D3D12_RTAS_PARTITIONED_TLAS_INSTANCE_FLAG_FORCE_NON_OPAQUE == kTlasInstanceFlagForceNonOpaque);

D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC PartitionedInputs(const PartitionedTlasDesc& desc)
{
    D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC inputs = {};
    inputs.Flags =
        desc.fastTrace ? D3D12_RTAS_PARTITIONED_TLAS_FLAG_FAST_TRACE : D3D12_RTAS_PARTITIONED_TLAS_FLAG_FAST_BUILD;
    inputs.InstanceCount = desc.maxInstances;
    inputs.MaxInstancePerPartitionCount = desc.maxInstancesPerPartition;
    inputs.PartitionCount = desc.partitionCount;
    inputs.MaxInstanceInGlobalPartitionCount = desc.maxGlobalInstances;
    return inputs;
}

D3D12_RTAS_OPERATION_MODE ToD3D12(ClusterOpMode mode)
{
    switch (mode)
    {
    case ClusterOpMode::ImplicitDestinations: return D3D12_RTAS_OPERATION_MODE_IMPLICIT_DESTINATIONS;
    case ClusterOpMode::ExplicitDestinations: return D3D12_RTAS_OPERATION_MODE_EXPLICIT_DESTINATIONS;
    case ClusterOpMode::GetSizes: return D3D12_RTAS_OPERATION_MODE_GET_SIZES;
    }
    return D3D12_RTAS_OPERATION_MODE_IMPLICIT_DESTINATIONS;
}

// The limits of a BuildClas, BuildClusterTemplates or InstantiateClusterTemplates operation.
D3D12_RTAS_CLUSTER_LIMITS ClusterLimits(const ClusterOpLimits& l)
{
    D3D12_RTAS_CLUSTER_LIMITS limits = {};
    limits.MaxArgCount = l.maxArgs;
    limits.MaxGeometryIndexValue = l.maxGeometryIndex;
    limits.MaxUniqueGeometryIndexAndFlagsCountPerCluster = 1;
    limits.MaxTriangleCountPerCluster = l.maxTrianglesPerCluster;
    limits.MaxUniqueVertexIndexCountPerCluster = l.maxVerticesPerCluster;
    limits.MaxTotalTriangleCount = l.maxTotalTriangles;
    limits.MaxSumOfUniqueVertexIndexCounts = l.maxTotalVertices;
    return limits;
}

// The CPU-side descriptions of an operation, kept together so their pointers stay valid.
struct OperationInputs
{
    D3D12_RTAS_CLUSTER_TRIANGLES_INPUTS_DESC triangles = {};
    D3D12_RTAS_CLAS_INPUTS_DESC clas = {};
    D3D12_RTAS_CLUSTER_TEMPLATE_TRIANGLES_INPUTS_DESC templates = {};
    D3D12_RTAS_INSTANTIATE_CLUSTER_TEMPLATE_INPUTS_DESC instantiate = {};
    D3D12_RTAS_OPERATION_INPUTS inputs = {};

    explicit OperationInputs(const ClusterOpLimits& l)
    {
        D3D12_RTAS_OPERATION_FLAGS flags =
            l.fastTrace ? D3D12_RTAS_OPERATION_FLAG_FAST_TRACE : D3D12_RTAS_OPERATION_FLAG_FAST_OPERATION;
        if (l.opacityMicromaps)
        {
            flags |= D3D12_RTAS_OPERATION_FLAG_ALLOW_OMM;
        }
        if (l.type == ClusterOpType::BuildClas)
        {
            triangles.ClusterLimits.MaxArgCount = l.maxArgs;
            triangles.ClusterLimits.MaxGeometryIndexValue = l.maxGeometryIndex;
            triangles.ClusterLimits.MaxUniqueGeometryIndexAndFlagsCountPerCluster = 1;
            triangles.ClusterLimits.MaxTriangleCountPerCluster = l.maxTrianglesPerCluster;
            triangles.ClusterLimits.MaxUniqueVertexIndexCountPerCluster = l.maxVerticesPerCluster;
            triangles.ClusterLimits.MaxTotalTriangleCount = l.maxTotalTriangles;
            triangles.ClusterLimits.MaxSumOfUniqueVertexIndexCounts = l.maxTotalVertices;
            triangles.Flags = flags;
            triangles.Mode = ToD3D12(l.mode);
            triangles.VertexFormat = D3D12_VERTEX_FORMAT_FLOAT32_3;
            triangles.IndexFormat = D3D12_INDEX_FORMAT_UINT8;
            triangles.GeometryIndexAndFlagsIndexFormat = D3D12_INDEX_FORMAT_NONE;
            triangles.OpacityMicromapIndexFormat =
                l.opacityMicromaps ? D3D12_INDEX_FORMAT_UINT32 : D3D12_INDEX_FORMAT_NONE;
            triangles.ClusterLimits.MaxOpacityMicromapIndicesPerCluster =
                l.opacityMicromaps ? l.maxTrianglesPerCluster : 0;
            triangles.MinPositionTruncateBitCount = l.minPositionTruncateBits;
            inputs.Type = D3D12_RTAS_OPERATION_TYPE_BUILD_CLAS_FROM_TRIANGLES;
            inputs.pClusterTrianglesDesc = &triangles;
        }
        else if (l.type == ClusterOpType::BuildBlasFromClas)
        {
            clas.Flags = flags;
            clas.MaxArgCount = l.maxArgs;
            clas.Mode = ToD3D12(l.mode);
            clas.MaxTotalClasCount = l.maxTotalClas;
            clas.MaxClasCountPerArg = l.maxClasPerBlas;
            inputs.Type = D3D12_RTAS_OPERATION_TYPE_BUILD_BLAS_FROM_CLAS;
            inputs.pClasDesc = &clas;
        }
        else if (l.type == ClusterOpType::BuildClusterTemplates)
        {
            templates.ClusterLimits = ClusterLimits(l);
            templates.Flags = flags;
            templates.Mode = ToD3D12(l.mode);
            templates.VertexHintFormat = D3D12_VERTEX_FORMAT_FLOAT32_3;
            templates.VertexInstantiationFormat = D3D12_VERTEX_FORMAT_FLOAT32_3;
            templates.IndexFormat = D3D12_INDEX_FORMAT_UINT8;
            templates.GeometryIndexAndFlagsIndexFormat = D3D12_INDEX_FORMAT_NONE;
            templates.OpacityMicromapIndexFormat = D3D12_INDEX_FORMAT_NONE;
            inputs.Type = D3D12_RTAS_OPERATION_TYPE_BUILD_CLUSTER_TEMPLATES_FROM_TRIANGLES;
            inputs.pClusterTemplateTrianglesDesc = &templates;
        }
        else
        {
            instantiate.ClusterLimits = ClusterLimits(l);
            instantiate.Flags = flags;
            instantiate.Mode = ToD3D12(l.mode);
            instantiate.VertexSourceFormat = D3D12_VERTEX_FORMAT_FLOAT32_3;
            inputs.Type = D3D12_RTAS_OPERATION_TYPE_INSTANTIATE_CLUSTER_TEMPLATES;
            inputs.pInstantiateClusterTemplateDesc = &instantiate;
        }
    }
    OperationInputs(const OperationInputs&) = delete;
    OperationInputs& operator=(const OperationInputs&) = delete;
};

} // namespace
#endif

ClusterOpSizes D3D12Device::GetClusterOperationSizes(const ClusterOpLimits& limits)
{
    AIR_CHECK(mCaps.clusteredGeometry, "GetClusterOperationSizes needs DeviceCaps::clusteredGeometry");
    ClusterOpSizes sizes;
#if AIR_D3D12_CLUSTERS
    const OperationInputs op(limits);
    D3D12_RTAS_OPERATION_PREBUILD_INFO info = {};
    mRaytracing2->GetRTASOperationPrebuildInfo(&op.inputs, &info);
    sizes.resultBytes = info.ResultDataMaxSizeInBytes;
    sizes.scratchBytes = AlignUp(info.ScratchDataSizeInBytes, 256);
#else
    (void)limits;
#endif
    return sizes;
}

u64 D3D12Device::GetGpuAddress(BufferHandle handle)
{
    D3D12Buffer* buffer = mBuffers.Get(handle);
    AIR_CHECK(buffer, "GetGpuAddress: invalid buffer");
    return buffer->address;
}

u64 D3D12Device::GetGpuAddress(AccelStructHandle handle)
{
    D3D12AccelStruct* as = mAccelStructs.Get(handle);
    AIR_CHECK(as, "GetGpuAddress: invalid acceleration structure");
    return as->address;
}

AccelStructHandle D3D12Device::CreatePartitionedTlas(const PartitionedTlasDesc& desc)
{
    AIR_CHECK(mCaps.clusteredGeometry, "CreatePartitionedTlas needs DeviceCaps::clusteredGeometry");
    AIR_CHECK(desc.maxInstances > 0 && desc.partitionCount + desc.maxGlobalInstances > 0,
              "partitioned TLAS '{}' needs instances and partitions", desc.debugName);
#if AIR_D3D12_CLUSTERS
    D3D12AccelStruct as;
    as.isTlas = true;
    as.partitioned = true;
    as.ptlas = desc;
    as.tlas = {.maxInstances = desc.maxInstances, .allowUpdate = true, .debugName = desc.debugName};
    const D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC partitioned = PartitionedInputs(desc);
    D3D12_RTAS_OPERATION_INPUTS inputs = {};
    inputs.Type = D3D12_RTAS_OPERATION_TYPE_PARTITIONED_TLAS;
    inputs.pPartitionedTLASInputsDesc = &partitioned;
    D3D12_RTAS_OPERATION_PREBUILD_INFO info = {};
    mRaytracing2->GetRTASOperationPrebuildInfo(&inputs, &info);
    as.scratchSize = AlignUp(std::max<u64>(info.ScratchDataSizeInBytes, 256), 256);
    if (!CreateAccelStructStorage(as, info.ResultDataMaxSizeInBytes, desc.debugName))
    {
        return {};
    }
    return mAccelStructs.Allocate(std::move(as));
#else
    return {};
#endif
}

void D3D12CommandList::BuildPartitionedTlas(AccelStructHandle handle, BufferSpan ops, BufferSpan opCount,
                                            BufferHandle scratchHandle, bool initial)
{
#if AIR_D3D12_CLUSTERS
    AIR_CHECK(mNative->raytracing2, "BuildPartitionedTlas needs DeviceCaps::clusteredGeometry");
    D3D12AccelStruct* as = mDevice.AccelStruct(handle);
    D3D12Buffer* scratch = mDevice.Buffer(scratchHandle);
    D3D12Buffer* opBuffer = mDevice.Buffer(ops.buffer);
    D3D12Buffer* countBuffer = mDevice.Buffer(opCount.buffer);
    AIR_CHECK(as && as->partitioned, "BuildPartitionedTlas: not a partitioned TLAS");
    AIR_CHECK(scratch && scratch->desc.size >= as->scratchSize, "BuildPartitionedTlas '{}': scratch buffer too small",
              as->ptlas.debugName);
    AIR_CHECK(opBuffer && ops.offset % 8 == 0 && ops.offset + kPtlasOpBytes <= opBuffer->desc.size,
              "BuildPartitionedTlas '{}': invalid operation buffer", as->ptlas.debugName);
    AIR_CHECK(countBuffer && opCount.offset % 4 == 0 && opCount.offset + 4 <= countBuffer->desc.size,
              "BuildPartitionedTlas '{}': invalid operation count", as->ptlas.debugName);
    const D3D12_RTAS_PARTITIONED_TLAS_INPUTS_DESC partitioned = PartitionedInputs(as->ptlas);
    D3D12_RTAS_PARTITIONED_TLAS_OPERATION_DATA data = {};
    data.SourceAccelerationStructureData = initial ? 0 : as->address; // in place
    data.DestAccelerationStructureData = as->address;
    data.ScratchAccelerationStructureData = scratch->address;
    data.IndirectPartitionedTlasOpCount = countBuffer->address + opCount.offset;
    data.IndirectPartitionedTlasOps = opBuffer->address + ops.offset;
    D3D12_RTAS_OPERATION_DESC desc = {};
    desc.Inputs.Type = D3D12_RTAS_OPERATION_TYPE_PARTITIONED_TLAS;
    desc.Inputs.pPartitionedTLASInputsDesc = &partitioned;
    desc.pPartitionedTlasOperationData = &data;
    // Rays traced through it earlier in the list (a scene's dynamics step through the one an earlier frame built)
    // finish before the build changes it.
    D3D12_RESOURCE_BARRIER before = {};
    before.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    before.UAV.pResource = as->resource.Get();
    mList->ResourceBarrier(1, &before);
    mNative->raytracing2->ExecuteIndirectRTASOperations(1, &desc, D3D12_EXECUTE_INDIRECT_RTAS_OPERATIONS_FLAG_NONE);
    D3D12_RESOURCE_BARRIER barriers[2] = {};
    barriers[0].Type = barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barriers[0].UAV.pResource = as->resource.Get();
    barriers[1].UAV.pResource = scratch->resource.Get();
    mList->ResourceBarrier(2, barriers);
    Capture("BuildPartitionedTlas '{}' {}", as->ptlas.debugName, initial ? "initial" : "update");
#else
    (void)handle, (void)ops, (void)opCount, (void)scratchHandle, (void)initial;
    AIR_CHECK(false, "BuildPartitionedTlas: built without the preview Agility SDK's clustered geometry");
#endif
}

void D3D12CommandList::ExecuteClusterOperations(std::span<const ClusterOperation> operations)
{
#if AIR_D3D12_CLUSTERS
    AIR_CHECK(mNative->raytracing2, "ExecuteClusterOperations needs DeviceCaps::clusteredGeometry");
    auto address = [&](const BufferSpan& span, bool required, const char* what) -> D3D12_GPU_VIRTUAL_ADDRESS
    {
        if (!span.buffer.IsValid())
        {
            AIR_CHECK(!required, "ExecuteClusterOperations: no {} buffer", what);
            return 0;
        }
        D3D12Buffer* buffer = mDevice.Buffer(span.buffer);
        AIR_CHECK(buffer && span.offset < buffer->desc.size, "ExecuteClusterOperations: invalid {} buffer", what);
        return buffer->address + span.offset;
    };
    std::vector<std::unique_ptr<OperationInputs>> inputs;
    std::vector<D3D12_RTAS_BATCHED_OPERATION_DATA> data(operations.size());
    std::vector<D3D12_RTAS_OPERATION_DESC> descs(operations.size());
    std::vector<ID3D12Resource*> written;
    for (size_t i = 0; i < operations.size(); ++i)
    {
        const ClusterOperation& op = operations[i];
        inputs.push_back(std::make_unique<OperationInputs>(op.limits));
        const bool implicit = op.limits.mode == ClusterOpMode::ImplicitDestinations;
        const bool sizesOnly = op.limits.mode == ClusterOpMode::GetSizes;
        D3D12_RTAS_BATCHED_OPERATION_DATA& d = data[i];
        d.BatchResultData = implicit ? address(op.result, true, "result") : 0;
        d.BatchScratchData = address(op.scratch, true, "scratch");
        // A stride of 0 is the elements' natural size (BufferSpan, as the Null device takes it): D3D12 defines none.
        const auto stride = [](const BufferSpan& span, u32 natural)
        { return UINT64(span.stride ? span.stride : natural); };
        d.ResultAddressArray = {sizesOnly ? 0 : address(op.addresses, true, "address"), stride(op.addresses, 8)};
        d.ResultSizeArray = {address(op.sizes, sizesOnly, "size"), stride(op.sizes, 8)};
        d.IndirectArgumentArray = {address(op.args, true, "argument"),
                                   stride(op.args, ClusterOpArgsBytes(op.limits.type))};
        d.IndirectArgumentArraySize = address(op.argCount, false, "argument count");
        descs[i].Inputs = inputs.back()->inputs;
        descs[i].pBatchedOperationData = &d;
        // What the operation writes: its results, scratch, sizes and (placed by the device) addresses.
        for (const BufferSpan* span : {&op.result, &op.scratch, implicit ? &op.addresses : nullptr, &op.sizes})
        {
            D3D12Buffer* buffer = span && span->buffer.IsValid() ? mDevice.Buffer(span->buffer) : nullptr;
            if (buffer && !buffer->hostVisible &&
                Any(buffer->desc.usage & (BufferUsage::UnorderedAccess | BufferUsage::AccelStructStorage)))
            {
                written.push_back(buffer->resource.Get());
            }
        }
    }
    mNative->raytracing2->ExecuteIndirectRTASOperations(UINT(descs.size()), descs.data(),
                                                        D3D12_EXECUTE_INDIRECT_RTAS_OPERATIONS_FLAG_NONE);
    std::sort(written.begin(), written.end());
    written.erase(std::unique(written.begin(), written.end()), written.end());
    std::vector<D3D12_RESOURCE_BARRIER> barriers(written.size());
    for (size_t i = 0; i < written.size(); ++i)
    {
        barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barriers[i].UAV.pResource = written[i];
    }
    if (!barriers.empty())
    {
        mList->ResourceBarrier(UINT(barriers.size()), barriers.data());
    }
    if (mCapture)
    {
        for (const ClusterOperation& op : operations)
        {
            Capture("ClusterOperation {} {} args {}", ClusterOpName(op.limits.type),
                    op.limits.mode == ClusterOpMode::ImplicitDestinations   ? "implicit"
                    : op.limits.mode == ClusterOpMode::ExplicitDestinations ? "explicit"
                                                                            : "sizes",
                    op.limits.maxArgs);
        }
    }
#else
    (void)operations;
    AIR_CHECK(false, "ExecuteClusterOperations: built without the preview Agility SDK's clustered geometry");
#endif
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

PipelineHandle D3D12Device::CreateComputePipeline(const ComputePipelineDesc& desc)
{
    if (desc.shader.bytecode.empty())
    {
        AIR_LOG(Error, "D3D12", "compute pipeline '{}': no shader bytecode (was the shader compiled?)", desc.debugName);
        return {};
    }
    AIR_CHECK(desc.pushConstantBytes <= kRootConstantCount * 4, "pipeline '{}': {} push constant bytes > {}",
              desc.debugName, desc.pushConstantBytes, kRootConstantCount * 4);
    return AddPipeline(desc, {});
}

template <typename Desc> PipelineHandle D3D12Device::AddPipeline(const Desc& desc, D3D12Pipeline pipeline)
{
    pipeline.name = desc.debugName;
    pipeline.creation =
        std::make_shared<PipelineCreation<NativePipeline>>(desc.debugName, [this, desc] { return CreateNative(desc); });
    if (desc.async)
    {
        mPipelineTasks.Launch(desc.debugName, pipeline.creation);
    }
    else if (!pipeline.creation->Get())
    {
        return {};
    }
    return mPipelines.Allocate(std::move(pipeline));
}

NativePipeline D3D12Device::CreateNative(const ComputePipelineDesc& desc)
{
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso = {};
    pso.pRootSignature = mRootSignature.Get();
    pso.CS = {desc.shader.bytecode.data(), desc.shader.bytecode.size()};
#if AIR_D3D12_CLUSTERS
    // Ray queries of shaders before Shader Model 6.9 meet clustered BLAS only where the pipeline allows
    // it (later shaders say so in their RayQuery's flags).
    if (mCaps.clusteredGeometry)
    {
        pso.Flags |= D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_CLUSTERED_GEOMETRY_ON_PRE_SM69_SHADERS;
    }
#endif
    // Likewise opacity micromaps (DXR 1.2).
    if (mCaps.opacityMicromaps)
    {
        pso.Flags |= D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS_ON_PRE_SM69_SHADERS;
    }
    NativePipeline pipeline;
    const HRESULT hr = mPipelineCache->Compute(pso, desc.debugName, pipeline.pso);
    if (FAILED(hr))
    {
        AIR_LOG(Error, "D3D12", "compute pipeline '{}': CreateComputePipelineState failed: {}", desc.debugName,
                HResultToString(hr));
        return {};
    }
    PipelineRecipes::Record(desc);
    return pipeline;
}

namespace
{

// A pipeline state stream (ID3D12Device2::CreatePipelineState) of the subobjects a description has: each
// subobject is its type followed by its value, aligned to a pointer.
class PipelineStream
{
public:
    template <D3D12_PIPELINE_STATE_SUBOBJECT_TYPE Type, typename T> void Add(const T& value)
    {
        // Keep the value naturally aligned and zero the padding up to the next pointer boundary.
        static_assert(alignof(T) <= alignof(void*));
        const auto tag = Type;
        const size_t valueOffset = AlignUp(sizeof(tag), alignof(T));
        // NOLINTBEGIN(bugprone-sizeof-expression): a root signature's value is its pointer
        const size_t size = AlignUp(valueOffset + sizeof(T), alignof(void*));
        const size_t offset = mBytes.size();
        mBytes.resize(offset + size);
        std::memcpy(mBytes.data() + offset, &tag, sizeof(tag));
        std::memcpy(mBytes.data() + offset + valueOffset, static_cast<const void*>(&value), sizeof(T));
        // NOLINTEND(bugprone-sizeof-expression)
    }
    D3D12_PIPELINE_STATE_STREAM_DESC Desc() { return {mBytes.size(), mBytes.data()}; }

private:
    std::vector<u8> mBytes; // new[] aligns it for any subobject
};

D3D12_COMPARISON_FUNC ToD3D12(CompareOp op)
{
    switch (op)
    {
    case CompareOp::Never: return D3D12_COMPARISON_FUNC_NEVER;
    case CompareOp::Less: return D3D12_COMPARISON_FUNC_LESS;
    case CompareOp::LessEqual: return D3D12_COMPARISON_FUNC_LESS_EQUAL;
    case CompareOp::Equal: return D3D12_COMPARISON_FUNC_EQUAL;
    case CompareOp::GreaterEqual: return D3D12_COMPARISON_FUNC_GREATER_EQUAL;
    case CompareOp::Greater: return D3D12_COMPARISON_FUNC_GREATER;
    case CompareOp::Always: return D3D12_COMPARISON_FUNC_ALWAYS;
    }
    return D3D12_COMPARISON_FUNC_ALWAYS;
}

} // namespace

PipelineHandle D3D12Device::CreateGraphicsPipeline(const GraphicsPipelineDesc& desc)
{
    const bool mesh = !desc.mesh.bytecode.empty();
    const bool vertex = !desc.vertex.bytecode.empty();
    if (mesh == vertex)
    {
        AIR_LOG(Error, "D3D12", "graphics pipeline '{}': {} (were the shaders compiled?)", desc.debugName,
                mesh ? "both a vertex and a mesh shader" : "no vertex or mesh shader bytecode");
        return {};
    }
    if (mesh && !mCaps.meshShaders)
    {
        AIR_LOG(Error, "D3D12", "graphics pipeline '{}': the device has no mesh shaders", desc.debugName);
        return {};
    }
    AIR_CHECK(desc.pushConstantBytes <= kRootConstantCount * 4, "pipeline '{}': {} push constant bytes > {}",
              desc.debugName, desc.pushConstantBytes, kRootConstantCount * 4);
    AIR_CHECK(desc.colorFormats.size() <= D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT, "pipeline '{}': {} render targets",
              desc.debugName, desc.colorFormats.size());
    return AddPipeline(desc, {.graphics = true});
}

NativePipeline D3D12Device::CreateNative(const GraphicsPipelineDesc& desc)
{
    const bool mesh = !desc.mesh.bytecode.empty();
    auto bytecode = [](const ShaderBlob& blob)
    { return D3D12_SHADER_BYTECODE{blob.bytecode.data(), blob.bytecode.size()}; };

    PipelineStream stream;
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE>(mRootSignature.Get());
    if (mesh)
    {
        if (!desc.amplification.bytecode.empty())
        {
            stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS>(bytecode(desc.amplification));
        }
        stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS>(bytecode(desc.mesh));
    }
    else
    {
        stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS>(bytecode(desc.vertex));
    }
    // All raster stages emit triangles.
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY>(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    if (!desc.pixel.bytecode.empty())
    {
        stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS>(bytecode(desc.pixel));
    }
    D3D12_RASTERIZER_DESC rasterizer = {};
    rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
    rasterizer.CullMode = desc.cull == CullMode::Back    ? D3D12_CULL_MODE_BACK
                          : desc.cull == CullMode::Front ? D3D12_CULL_MODE_FRONT
                                                         : D3D12_CULL_MODE_NONE;
    rasterizer.FrontCounterClockwise = desc.frontCounterClockwise;
    rasterizer.DepthBias = desc.depthBias;
    rasterizer.DepthBiasClamp = desc.depthBiasClamp;
    rasterizer.SlopeScaledDepthBias = desc.depthBiasSlope;
    rasterizer.DepthClipEnable = desc.depthClip;
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER>(rasterizer);
    D3D12_DEPTH_STENCIL_DESC depth = {};
    depth.DepthEnable = desc.depthFormat != Format::Unknown;
    depth.DepthWriteMask =
        depth.DepthEnable && desc.depthWrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    depth.DepthFunc = ToD3D12(desc.depthCompare);
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL>(depth);
    D3D12_BLEND_DESC blend = {};
    for (D3D12_RENDER_TARGET_BLEND_DESC& target : blend.RenderTarget)
    {
        target.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND>(blend);
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK>(UINT_MAX);
    D3D12_RT_FORMAT_ARRAY formats = {};
    formats.NumRenderTargets = UINT(desc.colorFormats.size());
    for (size_t i = 0; i < desc.colorFormats.size(); ++i)
    {
        formats.RTFormats[i] = ToDxgi(desc.colorFormats[i]);
    }
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS>(formats);
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT>(
        desc.depthFormat == Format::Unknown ? DXGI_FORMAT_UNKNOWN : ToDxgi(desc.depthFormat));
    stream.Add<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC>(DXGI_SAMPLE_DESC{1, 0});

    NativePipeline pipeline;
    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc = stream.Desc();
    const HRESULT hr = mPipelineCache->Graphics(desc, streamDesc, pipeline.pso);
    if (FAILED(hr))
    {
        AIR_LOG(Error, "D3D12", "graphics pipeline '{}': CreatePipelineState failed: {}", desc.debugName,
                HResultToString(hr));
        return {};
    }
    PipelineRecipes::Record(desc);
    return pipeline;
}

PipelineHandle D3D12Device::CreateRayTracingPipeline(const RayTracingPipelineDesc& desc)
{
    if (!mCaps.rayTracing)
    {
        AIR_LOG(Error, "D3D12", "ray tracing pipeline '{}': device has no DXR 1.1", desc.debugName);
        return {};
    }
    if (desc.library.bytecode.empty())
    {
        AIR_LOG(Error, "D3D12", "ray tracing pipeline '{}': no library bytecode (was the shader compiled?)",
                desc.debugName);
        return {};
    }
    return AddPipeline(desc, {.rayTracing = true});
}

NativePipeline D3D12Device::CreateNative(const RayTracingPipelineDesc& desc)
{
    // Wide strings must outlive CreateStateObject.
    std::vector<std::wstring> names;
    names.reserve(desc.hitGroups.size() * 3 + desc.missShaders.size() + 1);
    auto keep = [&](std::string_view s) -> LPCWSTR
    {
        if (s.empty())
        {
            return nullptr;
        }
        names.push_back(Widen(s));
        return names.back().c_str();
    };

    std::vector<D3D12_STATE_SUBOBJECT> subobjects;
    subobjects.reserve(4 + desc.hitGroups.size());

    D3D12_DXIL_LIBRARY_DESC library = {};
    library.DXILLibrary = {desc.library.bytecode.data(), desc.library.bytecode.size()};
    subobjects.push_back({D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, &library}); // exports everything

    std::vector<D3D12_HIT_GROUP_DESC> hitGroups(desc.hitGroups.size());
    for (size_t i = 0; i < desc.hitGroups.size(); ++i)
    {
        hitGroups[i].HitGroupExport = keep(desc.hitGroups[i].name);
        hitGroups[i].Type = D3D12_HIT_GROUP_TYPE_TRIANGLES;
        hitGroups[i].ClosestHitShaderImport = keep(desc.hitGroups[i].closestHit);
        hitGroups[i].AnyHitShaderImport = keep(desc.hitGroups[i].anyHit);
        subobjects.push_back({D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP, &hitGroups[i]});
    }

    D3D12_RAYTRACING_SHADER_CONFIG shaderConfig = {desc.maxPayloadBytes, desc.maxAttributeBytes};
    subobjects.push_back({D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG, &shaderConfig});

    D3D12_GLOBAL_ROOT_SIGNATURE globalRoot = {mRootSignature.Get()};
    subobjects.push_back({D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, &globalRoot});

    D3D12_RAYTRACING_PIPELINE_CONFIG pipelineConfig = {desc.maxRecursionDepth};
    // Traces (TraceRay) and the ray queries of shaders before Shader Model 6.9 may meet clustered BLAS and opacity
    // micromaps where the device has them.
    D3D12_RAYTRACING_PIPELINE_CONFIG1 pipelineConfig1 = {desc.maxRecursionDepth, D3D12_RAYTRACING_PIPELINE_FLAG_NONE};
    D3D12_STATE_OBJECT_CONFIG stateConfig = {D3D12_STATE_OBJECT_FLAG_NONE};
#if AIR_D3D12_CLUSTERS
    if (mCaps.clusteredGeometry)
    {
        pipelineConfig1.Flags |= D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_CLUSTERED_GEOMETRY;
        stateConfig.Flags |= D3D12_STATE_OBJECT_FLAG_RAYQUERY_ALLOW_CLUSTERED_GEOMETRY_ON_PRE_SM69_SHADERS;
    }
#endif
    if (mCaps.opacityMicromaps)
    {
        pipelineConfig1.Flags |= D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS;
        stateConfig.Flags |= D3D12_STATE_OBJECT_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS_ON_PRE_SM69_SHADERS;
    }
    if (pipelineConfig1.Flags != D3D12_RAYTRACING_PIPELINE_FLAG_NONE)
    {
        subobjects.push_back({D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1, &pipelineConfig1});
        subobjects.push_back({D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG, &stateConfig});
    }
    else
    {
        subobjects.push_back({D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG, &pipelineConfig});
    }

    D3D12_STATE_OBJECT_DESC stateDesc = {};
    stateDesc.Type = D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE;
    stateDesc.NumSubobjects = UINT(subobjects.size());
    stateDesc.pSubobjects = subobjects.data();

    NativePipeline pipeline;
    const HRESULT hr =
        mPipelineCache->Trace(desc, stateDesc, pipelineConfig1.Flags, stateConfig.Flags, pipeline.stateObject);
    if (FAILED(hr))
    {
        AIR_LOG(Error, "D3D12",
                "ray tracing pipeline '{}': CreateStateObject failed: {} (the debug layer log has "
                "the details)",
                desc.debugName, HResultToString(hr));
        return {};
    }

    ComPtr<ID3D12StateObjectProperties> properties;
    AIR_D3D12_CHECK(pipeline.stateObject.As(&properties));

    // Shader table: [raygen][miss...][hit groups...]; each table starts 64-byte aligned and each
    // record is one 32-byte identifier (no local root arguments: everything is bindless).
    constexpr u64 kRecord = D3D12_RAYTRACING_SHADER_RECORD_BYTE_ALIGNMENT;
    static_assert(D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES == kRecord);
    constexpr u64 kTableAlign = D3D12_RAYTRACING_SHADER_TABLE_BYTE_ALIGNMENT;
    const u64 rayGenOffset = 0;
    const u64 missOffset = AlignUp(rayGenOffset + kRecord, kTableAlign);
    const u64 hitOffset = AlignUp(missOffset + kRecord * std::max<size_t>(desc.missShaders.size(), 1), kTableAlign);
    const u64 total = hitOffset + kRecord * std::max<size_t>(desc.hitGroups.size(), 1);
    pipeline.shaderTable = CreateUploadBuffer(mDevice.Get(), total, desc.debugName + ".ShaderTable");
    u8* table = nullptr;
    const D3D12_RANGE noRead = {0, 0};
    AIR_D3D12_CHECK(pipeline.shaderTable->Map(0, &noRead, reinterpret_cast<void**>(&table)));
    // A recorded library can still exist after an export is renamed. Reject its stale recipe
    // without publishing a partially populated shader table or aborting the rest of the warmup.
    auto writeRecord = [&](u64 offset, std::string_view name)
    {
        const void* id = properties->GetShaderIdentifier(Widen(name).c_str());
        if (!id)
        {
            AIR_LOG(Error, "D3D12", "ray tracing pipeline '{}': no export named '{}'", desc.debugName, name);
            return false;
        }
        std::memcpy(table + offset, id, kRecord);
        return true;
    };
    bool valid = writeRecord(rayGenOffset, desc.rayGen);
    for (size_t i = 0; valid && i < desc.missShaders.size(); ++i)
    {
        valid = writeRecord(missOffset + i * kRecord, desc.missShaders[i]);
    }
    for (size_t i = 0; valid && i < desc.hitGroups.size(); ++i)
    {
        valid = writeRecord(hitOffset + i * kRecord, desc.hitGroups[i].name);
    }
    pipeline.shaderTable->Unmap(0, nullptr);
    if (!valid)
    {
        return {};
    }

    const D3D12_GPU_VIRTUAL_ADDRESS base = pipeline.shaderTable->GetGPUVirtualAddress();
    pipeline.rayGen = {base + rayGenOffset, kRecord};
    pipeline.miss = {base + missOffset, kRecord * desc.missShaders.size(), kRecord};
    pipeline.hitGroups = {base + hitOffset, kRecord * desc.hitGroups.size(), kRecord};
    PipelineRecipes::Record(desc);
    return pipeline;
}

bool D3D12Device::IsPipelineRefused(PipelineHandle handle)
{
    const D3D12Pipeline* pipeline = mPipelines.Get(handle);
    return pipeline && pipeline->creation->IsRefused();
}

bool D3D12Device::WaitForPipeline(PipelineHandle handle)
{
    const D3D12Pipeline* pipeline = mPipelines.Get(handle);
    return pipeline && bool(pipeline->creation->Get());
}

void D3D12Device::DestroyPipeline(PipelineHandle handle)
{
    DeferDelete([this, handle] { mPipelines.Free(handle); });
}

} // namespace air::rhi::d3d12
