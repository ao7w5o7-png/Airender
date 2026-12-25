// VirtualShadow.Light (docs/architecture.md §8.34): how much of the sun's disc each pixel's first surface sees, from the
// virtual shadow maps (§8.32), without rays: the hybrid frame's sun shadows. The raster grass's pixels have theirs already
// (GrassLight.hlsl) or, without its light, leave it to the rays. Less than 0 there, where no map says
// (kSunShadowUncovered: a view's first frames, whose pages take more than one to render) and where nothing asks (the sky,
// a side the sun does not light).

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "lighting/HybridShared.h"

[[vk::push_constant]] ConstantBuffer<VirtualShadowLightConstants> g : register(b0);

#include "air/renderer/shader/Camera.hlsli"
#include "air/renderer/shader/RasterShadows.hlsli"
#include "air/renderer/shader/VirtualShadowReceivers.hlsli"
#include "air/renderer/shader/VirtualShadowSample.hlsli"

AIR_CONST uint kBandSteps = 16u; // of the march, a pixel apart where they reach

// The surface a pixel shows at a view depth, from the eye.
float3 ViewOffset(FrameData f, uint2 pixel, float viewDepth)
{
    float3 direction = CameraRayDirection(f.camera, float2(pixel) + f.jitter + 0.5f, float2(f.width, f.height));
    return direction * (viewDepth / max(dot(direction, f.camera.forward.xyz), 1e-3f));
}

// Whether a caster too near for the maps stops the sun (VsmLookupBand: 0.4 m at 60 m under trees, whose leaves shaded each
// other no more, and light showed under what stands on the ground): a march through the frame's depth. From where the
// pixel's depth lies, not from where the sun's rays start: a plant the wind sways is lit where it rests (RasterHit.hlsli),
// and the depth shows it where it stands. `n`: the surface's normal, on the sun's side.
bool BandBlocked(FrameData f, Texture2D<float> depth, uint2 pixel, float3 n, float viewDepth, VsmBand band)
{
    float2 size = float2(f.width, f.height);
    float3 eye = f.camera.position.xyz;
    float3 forward = f.camera.forward.xyz;
    float3 start = eye + ViewOffset(f, pixel, viewDepth);
    float3 way = f.sky.sunDirection * band.reach;
    float pixels = length(CameraProject(f.camera, start + way, 1.0f, size) - CameraProject(f.camera, start, 1.0f, size));
    uint steps = uint(clamp(ceil(pixels), 1.0f, float(kBandSteps)));
    // Where the steps leave pixels out, others every frame: a thin caster between them would shade in stripes.
    float shift = pixels > float(kBandSteps) ? InterleavedGradientNoise(pixel, f.frameIndex) : 1.0f;
    for (uint i = 1u; i <= steps; ++i)
    {
        float3 p = start + way * ((float(i) - 1.0f + shift) / float(steps));
        float z = dot(p - eye, forward);
        float2 at = CameraProject(f.camera, p, 1.0f, size) - f.jitter;
        if (!(z > 0.0f) || any(at < 0.0f) || any(at >= size))
        {
            break;
        }
        float seen = depth[uint2(at)];
        if (VsmBandStops(band, z - seen, dot(eye + ViewOffset(f, uint2(at), seen) - start, n)))
        {
            return true;
        }
    }
    return false;
}

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    Texture2D<float4> rayOrigins = ResourceDescriptorHeap[g.rayOrigins];
    float4 origin = rayOrigins[pixel];
    bool asks = origin.w > 0.0f;
    bool grass = false;
    if (g.grassRecords != kInvalidIndex)
    {
        Texture2D<uint4> records = ResourceDescriptorHeap[g.grassRecords];
        grass = any(records[pixel] != 0u);
    }
    float share = kSunShadowUncovered;
    if (asks && grass && g.grassLight != kInvalidIndex)
    {
        Texture2D<float> grassLight = ResourceDescriptorHeap[g.grassLight];
        share = grassLight[pixel];
    }
    [branch]
    if (asks && !grass)
    {
        Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
        Texture2D<float2> normal = ResourceDescriptorHeap[g.normal];
        // The guides' normal faces the camera, the maps' lookup wants the lit side (a leaf's other one, light coming
        // through it). There the frame's depth shows the leaf itself in front of all behind it: nothing to march.
        float3 n = HybridOctDecode(normal[pixel]);
        bool through = dot(n, f.sky.sunDirection) < 0.0f;
        n = through ? -n : n;
        float viewDepth = depth[pixel];
        share = VirtualShadowVisibility(g.sunShadows, g.sunShadowOffset, origin.xyz, n, VsmReceiverDepth(viewDepth, false),
                                        pixel, f.frameIndex);
        if (share > 0.0f && !through)
        {
            VirtualShadowData maps = VsmLookupData(g.sunShadows, g.sunShadowOffset);
            float3 eye = maps.anchor.xyz - origin.xyz;
            float away = length(eye);
            VsmBand band = VsmLookupBand(maps, away, dot(n, f.sky.sunDirection), abs(dot(n, eye)) / max(away, 1e-6f),
                                         viewDepth);
            share = BandBlocked(f, depth, pixel, n, viewDepth, band) ? 0.0f : share;
        }
    }
    RWTexture2D<float> shares = ResourceDescriptorHeap[g.shares];
    shares[pixel] = share;
}
