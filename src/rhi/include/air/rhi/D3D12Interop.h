#pragma once

#if AIR_RHI_D3D12
#include <d3d12.h>
#include <wrl/client.h>

#include <string_view>

namespace air::rhi
{
class Device;

namespace d3d12
{
// SDKs recording their own native dispatches can share the device pipeline library. The serialized
// signature must be the blob used to create state.pRootSignature. The caller owns the returned PSO.
HRESULT CreateNativeComputePipeline(Device& device, const D3D12_COMPUTE_PIPELINE_STATE_DESC& state, ID3DBlob& signature,
                                    std::string_view name, Microsoft::WRL::ComPtr<ID3D12PipelineState>& out);
} // namespace d3d12
} // namespace air::rhi
#endif
