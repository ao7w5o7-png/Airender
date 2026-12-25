// Fog.Integrate (FroxelFogShared.h): a thread per froxel column, front to back. Each slice's scattered light
// and extinction become, in place, the light in front of its far boundary and the transmittance to it; within a slice
// the medium is taken as uniform, its light integrated against its own extinction (energy-conserving: a dense slice
// adds what it scatters times its opacity, not its length). The column's farthest lit slice also leaves the light it
// scatters per unit of optical depth, which Resolve takes for the layer beyond the froxels. A column
// entirely above the fog instead estimates that light at the distant layer.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/FroxelFogShared.h"
#include "air/renderer/shader/Camera.hlsli"

[[vk::push_constant]] ConstantBuffer<FroxelConstants> g : register(b0);

#include "air/renderer/shader/SceneAccess.hlsli"
#include "air/renderer/shader/Sampling.hlsli"
#include "air/renderer/shader/SkyLookup.hlsli"
#include "air/renderer/shader/FogLookup.hlsli"

// Looking down from clear air, the layer can be opaque thousands of metres beyond the grid.
// Estimate its source at one optical depth along the ray, the mean under exponential extinction.
// The vertical column above that point is then -view.y optical depths, independent of falloff.
float3 DistantLayerLight(FrameData f, FroxelFrame fr, float3 view)
{
    FogMedium layer = LoadFogMedium(fr.mediaTable, 0u);
    float down = max(-view.y, 1e-5f);
    float3 sun = f.sky.sunDirection;
    float3 irradiance = f.sky.sunRadiance * SunSolidAngle(f.sky);
    float sunDepth = sun.y > 0.0f ? down / sun.y : 1e30f;
    float share = fr.multiple * layer.albedo;
    float3 direct = irradiance * FogSunScattering(layer.anisotropy, dot(view, sun), sunDepth, share, 1.0f);
    float3 sky = f.sky.meanRadiance;
    float3 ground = fr.groundAlbedo * (sky + irradiance * (max(sun.y, 0.0f) * exp(-sunDepth) / kPi));
    float3 diffuse = lerp(ground, sky, FogHemisphereShare(layer.anisotropy, view.y));
    float3 light = layer.albedo * (direct + diffuse * (1.0f + share));
    if (f.sky.aerialDistance > 0.0f)
    {
        // Invert the layer's vertical integral above and below its constant-density base.
        float metres = down / max(layer.density, 1e-12f);
        float height = layer.center.y + (metres < layer.edge ? layer.edge * log(layer.edge / metres)
                                                             : layer.edge - metres);
        float distance = max(0.0f, f.camera.position.y - height) / down;
        Aerial air = AerialPerspective(f.sky, float3(view.x, abs(view.y), view.z), distance);
        light = air.inscatter + air.transmittance * light;
        // The layer recedes to infinity at the horizon. Continue into the camera's sky there
        // instead of holding the last slice of the ground-level aerial table across the horizon.
        if (distance > 0.5f * f.sky.aerialDistance)
        {
            float fade = smoothstep(0.5f * f.sky.aerialDistance, f.sky.aerialDistance, distance);
            light = lerp(light, CameraSkyRadiance(f.sky, view, f.camera.position.y), fade);
        }
    }
    return light * f.exposure;
}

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
    bool sampled = false;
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
            sampled = true;
            farLight = v.rgb / v.a;
        }
        scatter[froxel] = float4(light, transmittance);
        depth0 = depth1;
    }
    // A sampled shadow may legitimately be black. Only replace missing samples.
    if (!sampled && (fr.flags & kFroxelLayer) != 0u)
    {
        farLight = DistantLayerLight(f, fr, view);
    }
    far[id] = float4(farLight, 1.0f);
}
