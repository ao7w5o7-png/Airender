// Screen-space reflections: a ray per 2 x 2 pixels (SsrShared.h), from the pixel of the four whose turn it is when
// its surface is smooth enough: a direction drawn from its GGX lobe (visible normals), marched over the depth buffer
// in screen space (depth interpolated as 1 / z, steps growing towards the end, the last one refined by bisection).
// A hit within `thickness` behind the surface there, on its front, takes the light the frame shows there without
// its emission (this frame's: the direct light and the diffuse GI, the specular indirect light not yet added);
// a ray that leaves the image, goes behind something or meets a back takes the fallback (the GI's diffuse
// irradiance / pi at the pixel), as does a hit near the image's border in part. One thread per half resolution
// texel.
//   SsrConstants: depth, normalRoughness, color (the frame), emission, irradiance; output0 the rays' light
//   (RWTexture2D<float4>: rgb times kSsrLightScale, a the distance, kSsrFarHit: none, -1: no ray), output1 their
//   directions (RWTexture2D<uint>, PackDirection).

#include "SsrCommon.hlsli"
#include "air/renderer/shader/ScreenMarch.hlsli"

static const float kEdgeFade = 0.05f; // of the image's height: hits fade to the fallback towards the border

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    SsrFrame f = LoadFrame();
    uint2 half = uint2((f.width + 1u) / 2u, (f.height + 1u) / 2u);
    if (any(id.xy >= half))
    {
        return;
    }
    RWTexture2D<float4> light = ResourceDescriptorHeap[g.output0];
    RWTexture2D<uint> directions = ResourceDescriptorHeap[g.output1];
    uint2 pixel = min(TracedPixel(id.xy, f.frameIndex), uint2(f.width - 1u, f.height - 1u));
    Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.normalRoughness];
    float z = depth.Load(int3(pixel, 0));
    float4 nr = normalRoughness.Load(int3(pixel, 0));
    if (!IsSurface(z) || TracedWeight(f, nr.w) <= 0.0f || dot(nr.xyz, nr.xyz) <= 0.0f)
    {
        light[id.xy] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        directions[id.xy] = 0u;
        return;
    }
    float3 view;
    float3 p = PixelPosition(f, pixel, z, view);
    float3 n = normalize(nr.xyz);
    Basis basis = MakeBasis(n);
    float3 wo = ToLocal(basis, -view);
    wo.z = max(wo.z, 1e-4f);
    uint seed = Pcg(pixel.x + pixel.y * f.width ^ Pcg(f.frameIndex * 3u + 1u));
    float3 wi = nr.w < kMirrorRoughness ? float3(-wo.x, -wo.y, wo.z)
                                        : reflect(-wo, SampleGgxVndf(wo, Alpha(nr.w), Rand2(seed)));
    if (wi.z <= 0.0f)
    {
        wi = float3(-wo.x, -wo.y, wo.z);
    }
    float3 direction = ToWorld(basis, wi);
    float3 fallback = Fallback(f, pixel);
    float3 radiance = fallback;
    float distance = kSsrFarHit;

    // The march over the depth buffer (ScreenMarch.hlsli): from a pixel's footprint off the surface.
    float2 size = float2(f.width, f.height);
    float3 origin = p + n * PixelFootprint(f, z);
    ScreenCamera camera;
    camera.position = f.camera.position;
    camera.forward = f.camera.forward;
    camera.right = f.camera.right;
    camera.up = f.camera.up;
    float jitter = Rand(seed);
    ScreenRay ray = MarchScreen(camera, depth, origin, direction, pixel, size, f.steps, f.reach, f.thickness,
                                kSsrSkyDepth, jitter);
    if (ray.hit)
    {
        float2 xy = ray.position;
        uint2 texel = ray.texel;
        float sceneZ = depth.Load(int3(texel, 0));
        float3 hitView;
        float3 hitPoint = PixelPosition(f, texel, sceneZ, hitView);
        float3 hitNormal = normalRoughness.Load(int3(texel, 0)).xyz;
        if (dot(hitNormal, direction) < 0.0f && IsSurface(sceneZ))
        {
            Texture2D<float4> color = ResourceDescriptorHeap[g.color];
            float3 shown = color.Load(int3(texel, 0)).xyz;
            if (g.emission != 0xFFFFFFFFu)
            {
                Texture2D<float4> emission = ResourceDescriptorHeap[g.emission];
                shown -= emission.Load(int3(texel, 0)).xyz;
            }
            float3 surfaceLight = max(shown, 0.0f) / max(f.exposure, 1e-12f);
            float edge = ScreenBorderFade(xy, size, kEdgeFade);
            radiance = lerp(fallback, surfaceLight, edge);
            distance = edge > 0.5f ? length(hitPoint - p) : kSsrFarHit;
        }
    }
    light[id.xy] = float4(radiance * kSsrLightScale, distance);
    directions[id.xy] = PackDirection(direction);
}
