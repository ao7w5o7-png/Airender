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

static const uint kRefineSteps = 5u;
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

    // The segment on screen: from a pixel's footprint off the surface to the near plane or far away, clipped to
    // the image and to the reach.
    float2 size = float2(f.width, f.height);
    float3 origin = p + n * PixelFootprint(f, z);
    float3 p0 = CameraProject(f.camera, origin, size);
    float dz = dot(direction, f.camera.forward.xyz);
    float tMax = 1000.0f;
    const float kNear = 0.01f;
    if (dz < 0.0f)
    {
        tMax = min(tMax, (p0.z - kNear) / -dz);
    }
    float3 p1 = CameraProject(f.camera, origin + direction * tMax, size);
    float2 delta = p1.xy - p0.xy;
    float s1 = 1.0f;
    float length2 = length(delta);
    float reach = f.reach * size.x;
    if (length2 > reach)
    {
        s1 = reach / length2;
    }
    float2 dInv = 1.0f / select(abs(delta) > 1e-6f, delta, 1e-6f);
    float2 tExit = max(-p0.xy * dInv, (size - p0.xy) * dInv);
    s1 = min(s1, min(tExit.x, tExit.y));
    float invZ0 = 1.0f / p0.z;
    float invZ1 = 1.0f / p1.z;
    float jitter = Rand(seed);
    uint steps = max(f.steps, 1u);
    float sFree = 0.0f;
    bool hit = false;
    float sHit = 0.0f;
    for (uint i = 1u; i <= steps && s1 > 0.0f; ++i)
    {
        float u = (float(i) - 1.0f + jitter) / float(steps);
        float s = s1 * u * u;
        uint2 texel = uint2(clamp(p0.xy + delta * s, 0.0f, size - 1.0f));
        if (all(texel == pixel))
        {
            sFree = s;
            continue;
        }
        float rayZ = 1.0f / lerp(invZ0, invZ1, s);
        float sceneZ = depth.Load(int3(texel, 0));
        if (rayZ > sceneZ && IsSurface(sceneZ))
        {
            hit = rayZ - sceneZ < f.thickness * sceneZ;
            sHit = s;
            break; // a hit, or behind something the depth buffer cannot see past: unknown
        }
        sFree = s;
    }
    if (hit)
    {
        // Bisection between the last free step and the hit.
        float lo = sFree;
        float hi = sHit;
        for (uint k = 0u; k < kRefineSteps; ++k)
        {
            float mid = 0.5f * (lo + hi);
            uint2 texel = uint2(clamp(p0.xy + delta * mid, 0.0f, size - 1.0f));
            float rayZ = 1.0f / lerp(invZ0, invZ1, mid);
            float sceneZ = depth.Load(int3(texel, 0));
            if (rayZ > sceneZ && IsSurface(sceneZ))
            {
                hi = mid;
            }
            else
            {
                lo = mid;
            }
        }
        float2 xy = clamp(p0.xy + delta * hi, 0.0f, size - 1.0f);
        uint2 texel = uint2(xy);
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
            float border = min(min(xy.x, size.x - xy.x), min(xy.y, size.y - xy.y));
            float edge = saturate(border / (kEdgeFade * size.y));
            radiance = lerp(fallback, surfaceLight, edge);
            distance = edge > 0.5f ? length(hitPoint - p) : kSsrFarHit;
        }
    }
    light[id.xy] = float4(radiance * kSsrLightScale, distance);
    directions[id.xy] = PackDirection(direction);
}
