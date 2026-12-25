// Composite a smooth pane over the hybrid frame after opaque lighting and before reconstruction.
// All UAV reads are confined to this thread's pixel. Reflections trace off-screen geometry too.
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "lighting/HybridShared.h"
#include "GlassLayerShared.h"

[[vk::push_constant]] ConstantBuffer<GlassConstants> g : register(b0);

#include "air/renderer/shader/SceneAccess.hlsli"
#include "air/renderer/shader/SkinnedMotion.hlsli"

HitInfo TraceClosest(float3 origin, float3 direction, uint bounce)
{
    return TraceClosestMasked(origin, direction, 1e30f, gSceneMask);
}

#include "air/renderer/shader/Integrator.hlsli"
#include "air/renderer/shader/IntegratorFrame.hlsli"
#include "air/renderer/shader/GlassRays.hlsli"

float3 ReflectedLight(IntegratorParams params, float3 origin, float3 direction, uint seed)
{
    HitInfo hit = TraceClosest(origin, direction, 0u);
    if (!hit.hit)
    {
        Escape sky = EscapeRadiance(params, origin, direction, 1e30f, false, seed);
        return sky.rest + sky.sun;
    }
    Surface s = LoadSurface(hit, direction, params, kSurfaceCoarse);
    float3 n = s.shadingNormal;
    float3 sun = params.sky.sunDirection;
    float3 p = OffsetRayOrigin(s.position, s.geometricNormal);
    float3 incident = SkyRadiance(params.sky, n);
    float cosine = saturate(dot(n, sun));
    if (cosine > 0.0f && TraceVisible(p, sun, 1e30f))
    {
        incident += params.sky.sunRadiance * (SunSolidAngle(params.sky) * kInvPi * cosine) *
                    TracePanes(p, sun, 1e30f, params.flags).transmission * CloudSunTransmittance(params, p, sun, seed);
    }
    return s.emission + incident * s.material.baseColor;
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
    IntegratorParams params = FrameIntegratorParams(f);
    float2 size = float2(f.width, f.height);
    float2 pixelPos = float2(pixel) + f.jitter + 0.5f;
    float3 eye = f.camera.position.xyz;
    float3 ray = CameraRayDirection(f.camera, pixelPos, size);
    RWTexture2D<float> depths = ResourceDescriptorHeap[g.viewDepth];
    RWTexture2D<float4> frame = ResourceDescriptorHeap[g.accumulation];
    float z = depths[pixel];
    float forward = dot(ray, f.camera.forward.xyz);
    bool sky = z >= kHybridSkyDepth;
    float distance = sky ? 1e30f : z / max(forward, 1e-6f);
    PaneStack panes = TracePanes(eye, ray, distance, f.flags);
    bool visible = panes.distance > 0.0f;
    // Pick a stable guide with the optical weights, independent of noise in the underlying radiance.
    bool through = Luminance(panes.transmission) >= Luminance(panes.reflection);
    if (g.glassView != 0u)
    {
        float3 debug = through ? float3(0, 1, 0) : float3(1, 0, 0);
        if (g.glassView == 1u)
        {
            debug = panes.transmission;
        }
        if (g.glassView == 3u)
        {
            debug = sky ? 0.0f : z;
        }
        frame[pixel] = float4(visible ? debug / max(f.exposure, 1e-12f) : float3(0, 0, 0), 1.0f);
        return;
    }
    if (!visible)
    {
        return;
    }

    float3 world = eye + ray * panes.distance;
    float3 reflected = reflect(ray, panes.normal);
    float3 origin = OffsetRayOrigin(world, panes.normal);
    float3 reflectedLight = ReflectedLight(params, origin, reflected, Pcg(pixel.x + f.width * pixel.y));
    float4 behind = frame[pixel];
    float3 t = panes.transmission;
    frame[pixel] = float4(behind.rgb * t + behind.a * panes.reflection * reflectedLight, behind.a);

    RWTexture2D<float4> diffuse = ResourceDescriptorHeap[g.diffuseAlbedo];
    RWTexture2D<float4> specular = ResourceDescriptorHeap[g.specularAlbedo];
    if (through)
    {
        diffuse[pixel] *= float4(t, 1.0f);
        specular[pixel] *= float4(t, 1.0f);
    }
    else
    {
        RWTexture2D<float4> normal = ResourceDescriptorHeap[g.normalRoughness];
        normal[pixel] = float4(panes.normal, panes.roughness);
        depths[pixel] = panes.distance * forward;
        InstanceData inst = LoadInstance(panes.instance);
        float3 prev = (inst.flags & kInstanceMoving) != 0u
                          ? MovingHitPreviousPosition(inst, panes.primitive, panes.barycentrics, world)
                          : world;
        float priorZ = dot(prev - f.previousCamera.position.xyz, f.previousCamera.forward.xyz);
        StoreMotion(g.motionVectors, pixel, f.motionDepth, CameraProject(f.previousCamera, prev, 1.0f, size) - pixelPos,
                    priorZ - panes.distance * forward, (inst.flags & kInstanceMoving) != 0u);
        diffuse[pixel] = float4(0, 0, 0, 1);
        specular[pixel] = float4(panes.reflection, 1.0f);
    }
    if (g.diffuseSignal != kInvalidIndex)
    {
        RWTexture2D<float4> d = ResourceDescriptorHeap[g.diffuseSignal];
        RWTexture2D<float4> s = ResourceDescriptorHeap[g.specularSignal];
        d[pixel] *= float4(t, 1.0f);
        s[pixel] *= float4(t, 1.0f);
    }
    if (g.emission != kInvalidIndex)
    {
        RWTexture2D<float4> emission = ResourceDescriptorHeap[g.emission];
        emission[pixel] *= float4(t, 1.0f);
    }
}
