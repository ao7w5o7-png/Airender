// Direct3D 12 opacity micromaps (DXR 1.2, OpacityMicromapArrayDesc): arrays of micromaps, built like acceleration
// structures into acceleration structure memory, and the BLAS geometries linked to them.

#include "D3D12Backend.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"

#include <vector>

namespace air::rhi::d3d12
{

namespace
{

// An array's build inputs. Its histogram and description must outlive their use.
struct ArrayInputs
{
    std::vector<D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY> histogram;
    D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC array = {};
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = {};

    ArrayInputs(const OpacityMicromapArrayDesc& desc, D3D12_GPU_VIRTUAL_ADDRESS data, D3D12_GPU_VIRTUAL_ADDRESS descs)
    {
        histogram.reserve(desc.usage.size());
        for (const OpacityMicromapUsage& u : desc.usage)
        {
            histogram.push_back({u.count, u.level, D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT(u.format)});
        }
        array.NumOmmHistogramEntries = UINT(histogram.size());
        array.pOmmHistogram = histogram.data();
        array.InputBuffer = data;
        array.PerOmmDescs = {descs, sizeof(OpacityMicromapDesc)};
        inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY;
        inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        inputs.NumDescs = 1;
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        inputs.pOpacityMicromapArrayDesc = &array;
    }
    ArrayInputs(const ArrayInputs&) = delete;
    ArrayInputs& operator=(const ArrayInputs&) = delete;
};

static_assert(sizeof(OpacityMicromapDesc) == sizeof(D3D12_RAYTRACING_OPACITY_MICROMAP_DESC));
static_assert(u32(OpacityMicromapFormat::TwoState) == D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_2_STATE &&
              u32(OpacityMicromapFormat::FourState) == D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_4_STATE);
static_assert(kOpacityMicromapFullyTransparent == D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_TRANSPARENT &&
              kOpacityMicromapFullyOpaque == D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE &&
              kOpacityMicromapFullyUnknownTransparent ==
                  D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_TRANSPARENT &&
              kOpacityMicromapFullyUnknownOpaque ==
                  D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE);
static_assert(kOpacityMicromapMaxLevel == D3D12_RAYTRACING_OPACITY_MICROMAP_OC1_MAX_SUBDIVISION_LEVEL);

} // namespace

AccelStructHandle D3D12Device::CreateOpacityMicromapArray(const OpacityMicromapArrayDesc& desc)
{
    AIR_CHECK(mCaps.opacityMicromaps, "CreateOpacityMicromapArray needs DeviceCaps::opacityMicromaps");
    D3D12Buffer* data = mBuffers.Get(desc.data);
    D3D12Buffer* descs = mBuffers.Get(desc.descs);
    AIR_CHECK(data && descs && desc.count > 0, "opacity micromap array '{}': invalid data or descriptions",
              desc.debugName);
    D3D12AccelStruct as;
    as.micromaps = true;
    as.omm = desc;
    as.blas.debugName = desc.debugName; // its name in resource lists
    const ArrayInputs inputs(desc, data->address, descs->address);
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild = {};
    mDevice->GetRaytracingAccelerationStructurePrebuildInfo(&inputs.inputs, &prebuild);
    if (prebuild.ResultDataMaxSizeInBytes == 0)
    {
        AIR_LOG(Error, "D3D12", "opacity micromap array '{}': the device builds none of {} micromaps", desc.debugName,
                desc.count);
        return {};
    }
    as.scratchSize = AlignUp(prebuild.ScratchDataSizeInBytes, 256);
    if (!CreateAccelStructStorage(as, prebuild.ResultDataMaxSizeInBytes, desc.debugName))
    {
        return {};
    }
    return mAccelStructs.Allocate(std::move(as));
}

void D3D12CommandList::BuildOpacityMicromapArray(AccelStructHandle handle, BufferHandle scratchHandle)
{
    D3D12AccelStruct* as = mDevice.AccelStruct(handle);
    D3D12Buffer* scratch = mDevice.Buffer(scratchHandle);
    AIR_CHECK(as && as->micromaps, "BuildOpacityMicromapArray: invalid array");
    AIR_CHECK(scratch && scratch->desc.size >= as->scratchSize,
              "BuildOpacityMicromapArray '{}': scratch buffer too small", as->omm.debugName);
    D3D12Buffer* data = mDevice.Buffer(as->omm.data);
    D3D12Buffer* descs = mDevice.Buffer(as->omm.descs);
    AIR_CHECK(data && descs, "BuildOpacityMicromapArray '{}': its inputs were destroyed", as->omm.debugName);
    const ArrayInputs inputs(as->omm, data->address, descs->address);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build = {};
    build.DestAccelerationStructureData = as->address;
    build.ScratchAccelerationStructureData = scratch->address;
    build.Inputs = inputs.inputs;
    mList->BuildRaytracingAccelerationStructure(&build, 0, nullptr);

    // As BuildBlas: the BLAS builds read the result, the next build may reuse the scratch buffer.
    D3D12_RESOURCE_BARRIER barriers[2] = {};
    barriers[0].Type = barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barriers[0].UAV.pResource = as->resource.Get();
    barriers[1].UAV.pResource = scratch->resource.Get();
    mList->ResourceBarrier(2, barriers);
    Capture("BuildOpacityMicromapArray '{}'", as->omm.debugName);
}

void D3D12Device::AddOpacityMicromaps(D3D12AccelStruct& as, const RayTracingGeometryTriangles& g,
                                      const std::string& name)
{
    AIR_CHECK(mCaps.opacityMicromaps, "BLAS '{}': opacity micromaps need DeviceCaps::opacityMicromaps", name);
    D3D12AccelStruct* array = mAccelStructs.Get(g.opacityMicromaps);
    D3D12Buffer* indices = mBuffers.Get(g.opacityMicromapIndices);
    AIR_CHECK(array && array->micromaps && indices, "BLAS '{}': invalid opacity micromap array or indices", name);
    D3D12_RAYTRACING_GEOMETRY_DESC& geometry = as.geometries.back();
    as.ommTriangles.resize(as.geometries.size());
    as.ommLinkage.resize(as.geometries.size());
    as.ommTriangles.back() = geometry.Triangles; // before the union is changed
    D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC& linkage = as.ommLinkage.back();
    // 32-bit indices, the special ones negative (kOpacityMicromapFully*).
    linkage.OpacityMicromapIndexBuffer = {indices->address + g.opacityMicromapIndexOffset, sizeof(u32)};
    linkage.OpacityMicromapIndexFormat = DXGI_FORMAT_R32_UINT;
    linkage.OpacityMicromapBaseLocation = 0;
    linkage.OpacityMicromapArray = array->address;
    geometry.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES;
    geometry.OmmTriangles = {};
}

void D3D12Device::LinkOpacityMicromaps(const D3D12AccelStruct& as, std::span<D3D12_RAYTRACING_GEOMETRY_DESC> geometries)
{
    for (size_t i = 0; i < geometries.size(); ++i)
    {
        if (geometries[i].Type == D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES)
        {
            geometries[i].OmmTriangles.pTriangles = &as.ommTriangles[i];
            geometries[i].OmmTriangles.pOmmLinkage = &as.ommLinkage[i];
        }
    }
}

} // namespace air::rhi::d3d12
