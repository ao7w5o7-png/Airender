// Grass.Light (docs/architecture.md §8.31): how much of the sun reaches what the pixels show of the raster
// grass (its blades, its plants, the ground under them) past everything that stands around it, from virtual shadow maps
// (§8.32), without rays. What the grass itself keeps from it is in the records (GrassSurfaces.hlsl) and found by a march
// through the frame (HybridSunRays.hlsl): the blades cast into no map. Negative where no grass is, and where no map says
// (kSunShadowUncovered: a view's first frames, whose pages take more than one to render): others find it there.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/GrassFrameShared.h"
#include "air/renderer/shader/RaytracerShared.h"

[[vk::push_constant]] ConstantBuffer<GrassLightConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "air/renderer/shader/Camera.hlsli"
#include "air/renderer/shader/GrassGround.hlsli"
#include "air/renderer/shader/GrassRecord.hlsli"
#include "air/renderer/shader/RasterShadows.hlsli"
#include "air/renderer/shader/VirtualShadowReceivers.hlsli"
#include "air/renderer/shader/VirtualShadowSample.hlsli"

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    RWTexture2D<float> light = ResourceDescriptorHeap[g.light];
    Texture2D<uint4> records = ResourceDescriptorHeap[g.records];
    float share = kSunShadowUncovered;
    [branch]
    if (any(records[pixel] != 0u))
    {
        GrassFrame d = LoadGrassFrame(g.grass, g.grassOffset);
        Texture2D<float> depths = ResourceDescriptorHeap[g.depth];
        float3 direction = CameraRayDirection(f.camera, float2(pixel) + f.jitter + 0.5f, float2(f.width, f.height));
        float viewDepth = d.nearPlane / max(depths[pixel], 1e-9f);
        float3 p = f.camera.position.xyz + direction * (viewDepth / max(dot(direction, f.camera.forward.xyz), 1e-3f));
        // The maps' kernels compare against the receiver's plane: the ground's, a blade stands on it and casts nothing.
        float3 n = GrassGroundAt(d, p.xz).normal;
        share = 1.0f; // (no sun)
        if (g.sunShadows != kInvalidIndex)
        {
            // The lookup keeps casters off a receiver by as much as the casters' cut and the camera's may lie apart, for
            // surfaces that cast themselves. The blades cast nothing, and 60 m away those 0.4 m took the shade of the
            // shrubs from the grass at their feet: moved from the sun by as much, a pixel is compared where it is. The
            // ground between them casts itself, and keeps it.
            if ((records[pixel].w & kGrassRecordGround) == 0u)
            {
                VirtualShadowData maps = VsmLookupData(g.sunShadows, g.sunShadowOffset);
                p -= maps.toSun.xyz * (maps.casterError * length(p - maps.anchor.xyz));
            }
            share = VirtualShadowVisibility(g.sunShadows, g.sunShadowOffset, p, n, VsmReceiverDepth(viewDepth, true), pixel,
                                            f.frameIndex);
        }
    }
    light[pixel] = share;
}
