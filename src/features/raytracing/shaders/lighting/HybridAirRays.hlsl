// Hybrid.AirRays (docs/architecture.md §8.9, §8.34): where the air in front of the hybrid frame's surfaces is
// lit (kHybridAirLater). One pixel of each cell of `cell` x `cell` pixels a frame, in turn (HybridAirPixel), draws a
// point along its camera ray as the kernel's LitAerialPerspective does (AirSamplePoint) and traces two rays from there,
// as the kernel's do: towards a point of the sun's disc (through the clouds' shadow map) and towards a direction about
// the zenith drawn by its cosine. Their numbers run a low-discrepancy sequence over the cell's frames (R5: the point,
// the disc, the sky's direction), shifted per cell. Writes the sun's and the sky's visibility, the pixel's view depth
// and 1; all 0 where the pixel takes no air's light (the sky, the water kernels' pixels).

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "HybridShared.h"

[[vk::push_constant]] ConstantBuffer<HybridAirConstants> g : register(b0);

#include "air/renderer/shader/SceneAccess.hlsli"
#include "air/renderer/shader/Sampling.hlsli"
#include "air/renderer/shader/CloudLookup.hlsli"
#include "air/renderer/shader/CloudMaps.hlsli"
#include "air/renderer/shader/SkyLookup.hlsli"
#include "air/renderer/shader/Camera.hlsli"

// Whether a ray from `origin` along `direction` leaves the scene (HybridSunRays' Occluder: the first hit ends it).
bool Reaches(float3 origin, float3 direction)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = 1e30f;
    AIR_RAYQUERY(RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, gSceneMask, ray);
    while (query.Proceed())
    {
        if (CandidateIsSolid(query.CandidateType(), query.CandidateInstanceID(),
                             ClusterHitPrimitive(query.CandidatePrimitiveIndex(), query.CandidateGeometryIndex()),
                             query.CandidateTriangleBarycentrics()))
        {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    return query.CommittedStatus() == COMMITTED_NOTHING;
}

// The cell's numbers in its frame `n`: the R sequence of five dimensions (x^6 = x + 1; 0.32 fixed point), shifted per
// cell by a hash (Cranley-Patterson rotation).
void AirNumbers(uint2 cellId, uint n, out float u, out float2 uSun, out float2 uSky)
{
    static const uint kAlpha[5] = {3785032106u, 3335640776u, 2939605022u, 2590590015u, 2283013049u};
    uint hash = Pcg(cellId.x + Pcg(cellId.y + 0x41495252u));
    float x[5];
    for (uint i = 0u; i < 5u; ++i)
    {
        hash = Pcg(hash);
        x[i] = float((n * kAlpha[i] + hash) >> 8u) * (1.0f / 16777216.0f);
    }
    u = x[0];
    uSun = float2(x[1], x[2]);
    uSky = float2(x[3], x[4]);
}

[numthreads(8, 8, 1)]
void Main(uint2 id : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    gTextureSets = f.textureSets;
    gSceneMask = SceneRayMask(f.flags);
    uint2 size = uint2(f.width, f.height);
    uint2 cells = (size + g.cell - 1u) / g.cell;
    if (id.x >= cells.x || id.y >= cells.y)
    {
        return;
    }
    RWTexture2D<float4> rays = ResourceDescriptorHeap[g.rays];
    uint2 pixel = min(id * g.cell + HybridAirPixel(f.frameIndex, g.cell), size - 1u);
    Texture2D<float4> sunLight = ResourceDescriptorHeap[g.sunLight];
    Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
    float viewDepth = depth[pixel];
    if (!(sunLight[pixel].w > 0.0f) || !(viewDepth < kHybridSkyDepth))
    {
        rays[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float3 eye = f.camera.position.xyz;
    float3 direction = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(size));
    float distance = viewDepth / max(dot(direction, f.camera.forward.xyz), 1e-6f);
    AerialParts parts = AerialPerspectiveParts(f.sky, direction, distance);
    float u;
    float2 uSun;
    float2 uSky;
    AirNumbers(id, f.frameIndex, u, uSun, uSky);
    float3 p = eye + direction * AirSamplePoint(parts.transmittance, distance, u);
    float sun = 0.0f;
    if (MaxComponent(parts.sun) > 0.0f)
    {
        float3 wi = SampleSunDirection(f.sky, uSun);
        if (Reaches(p, wi))
        {
            // The clouds on the way, as the kernel's CloudSunTransmittance: their shadow map, else their walk.
            uint seed = Pcg(id.x + Pcg(id.y + Pcg(f.frameIndex + 0x41495253u)));
            sun = (f.flags & kFlagCloudMaps) != 0u ? CloudShadowMapTransmittance(f.clouds, p, wi)
                                                   : CloudTransmittance(f.clouds, p, wi, 1e30f, seed);
            sun *= ParticleSunTransmittance(f.particleShade, p);
        }
    }
    float sky = 0.0f;
    if (MaxComponent(parts.sky) > 0.0f)
    {
        float3 local = SampleCosineHemisphere(uSky);
        sky = Reaches(p, float3(local.x, local.z, local.y)) ? 1.0f : 0.0f;
    }
    rays[id] = float4(sun, sky, viewDepth, 1.0f);
}
