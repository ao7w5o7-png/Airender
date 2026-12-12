// PathTracer.FogIntegrate (FroxelFogShared.h): a thread per froxel column, front to back. Each slice's scattered light
// and extinction become, in place, the light in front of its far boundary and the transmittance to it; within a slice
// the medium is taken as uniform, its light integrated against its own extinction (energy-conserving: a dense slice
// adds what it scatters times its opacity, not its length). The column's farthest lit slice also leaves the light it
// scatters per unit of optical depth, which Resolve takes for the layer beyond the froxels.

#include "air/renderer/shader/SceneShared.h"
#include "PathTracerShared.h"
#include "FroxelFogShared.h"
#include "Camera.hlsli"

[[vk::push_constant]] ConstantBuffer<FroxelConstants> g : register(b0);

[numthreads(8, 8, 1)]
void Main(uint2 id : SV_DispatchThreadID)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.froxelData];
    FroxelFrame fr = data.Load<FroxelFrame>(g.froxelOffset);
    if (id.x >= fr.gridX || id.y >= fr.gridY)
    {
        return;
    }
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    RWTexture3D<float4> scatter = ResourceDescriptorHeap[g.scatter];
    RWTexture2D<float4> far = ResourceDescriptorHeap[g.far];
    float2 pixel = (float2(id) + 0.5f) * float(fr.tile);
    float3 view = CameraRayDirection(f.camera, pixel, float2(f.width, f.height));
    float perDepth = 1.0f / max(dot(view, f.camera.forward.xyz), 1e-4f); // metres of ray per metre of depth
    float3 light = float3(0.0f, 0.0f, 0.0f);
    float transmittance = 1.0f;
    float3 farLight = float3(0.0f, 0.0f, 0.0f);
    float depth0 = 0.0f;
    for (uint s = 0u; s < fr.gridZ; ++s)
    {
        float depth1 = fr.nearDepth * (pow(fr.depthRatio, float(s + 1u) / float(fr.gridZ)) - 1.0f);
        uint3 froxel = uint3(id, s);
        float4 v = scatter[froxel];
        float length = (depth1 - depth0) * perDepth;
        float sliceTransmittance = exp(-v.a * length);
        float3 added = v.a > 1e-7f ? v.rgb * ((1.0f - sliceTransmittance) / v.a) : v.rgb * length;
        light += transmittance * added;
        transmittance *= sliceTransmittance;
        if (v.a > 1e-7f)
        {
            farLight = v.rgb / v.a;
        }
        scatter[froxel] = float4(light, transmittance);
        depth0 = depth1;
    }
    far[id] = float4(farLight, 1.0f);
}
