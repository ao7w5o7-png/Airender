// Hybrid.SunRays (docs/architecture.md §8.34): how much of the sun's disc each pixel's first surface sees.
// Rays from where HybridSurfaces put their origins through a Fibonacci lattice over the disc (equal areas), shifted per
// pixel and frame (HybridDiscShift), against everything in the TLAS: cutouts by their alpha test (opacity micromaps
// decide most of it in traversal), clustered meshes at their BLAS's cut, the terrain, what the dynamics move. A shadow
// ray needs any hit, not the closest: the first one found ends it, and its distance stands for the blocker's (the
// filters size the penumbra by it). For some rays it is a farther blocker's, nearly all of them in the umbra, which is
// not filtered: the nearest hit changed no penumbra measurably and cost up to a fifth more (docs/architecture.md
// §8.34). Grass blades are in no TLAS: what the camera sees of them stops a short march in screen space (GrassContact).
// Where the sun's shadow maps know a pixel's share (VirtualShadowLight.hlsl, GrassLight.hlsl) it sends no rays.
// Writes the share of the rays that reach the sun and the mean distance of the others' hits; -1 where no ray is wanted
// (the sky, a side the sun does not light).

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "HybridShared.h"

[[vk::push_constant]] ConstantBuffer<HybridRayConstants> g : register(b0);

#include "air/renderer/shader/SceneAccess.hlsli"
#include "air/renderer/shader/SkyLookup.hlsli"
#include "air/renderer/shader/Camera.hlsli"
#include "air/renderer/shader/RasterShadows.hlsli" // InterleavedGradientNoise

AIR_CONST uint kContactSteps = 12u;        // of the grass's contact march
AIR_CONST float kContactLowestSun = 0.2f;  // the sun's height (sine) below which the march grows no longer
AIR_CONST float kContactBlades = 2.0f;     // the march's reach in mean blades' heights (the tallest blades' tips)
AIR_CONST float kContactThickness = 0.01f; // of a blade in front of a step's point, at least, per metre of its depth

// Where on the disc a pixel's rays go in a frame: an R2 sequence over the pixel's frames (low discrepancy in both
// dimensions: its history spans the whole disc) shifted per pixel by interleaved gradient noise along each of them
// (neighbours take other parts of the disc, which the spatial filter averages). The kernel's two shifts from one noise
// lie on a line through the unit square: with one ray they put a pixel's samples on a spiral over the disc, whose
// mean direction is off the sun's centre; shadows' edges came out offset and their penumbrae lopsided.
float2 HybridDiscShift(uint2 pixel, uint frame)
{
    uint2 r2 = uint2(frame * 3242174889u, frame * 2447445414u); // frame * (1 / g, 1 / g^2) in 0.32 fixed point
    float2 sequence = float2(r2 >> 8u) * (1.0f / 16777216.0f);
    return frac(sequence + float2(InterleavedGradientNoise(pixel, 0u),
                                  InterleavedGradientNoise(pixel.yx + uint2(5u, 11u), 0u)));
}

// The distance at which a ray from `origin` along `direction` is stopped; -1 when it reaches the sun.
float Occluder(float3 origin, float3 direction)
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
    return query.CommittedStatus() == COMMITTED_NOTHING ? -1.0f : query.CommittedRayT();
}

// Whose blade or leaf a texel of the visibility buffer shows (GrassShared.h): a blade by its ids but its triangle's, a
// plant by its ids but its quad's and triangle's; 0 where none.
uint2 GrassOwnerIds(uint2 v)
{
    if ((v.x & kGrassHitBit) == 0u || v.x == 0xFFFFFFFFu)
    {
        return uint2(0u, 0u);
    }
    return (v.x & kGrassPlantBit) != 0u ? uint2(v.x & ~0x1FFFFu, v.y) : uint2(v.x, v.y & 0x01FFFFFFu);
}

// The grass's contact shadow (GrassShared.h, docs/architecture.md §8.34): the plants are in neither the TLAS nor the
// sun's shadow maps (§8.31). A march from where the rays start towards the sun's centre, over the tallest blades'
// height (longer under a low sun), each step's point projected into the frame (where the jittered samples lie): a
// blade's or a leaf's texel in front of it by less than its thickness stops it; the texels of the pixel's own blade or
// plant (each a hand's breadth thick to the march, they turned a shrub's crown black, whose shade its record holds:
// GrassCrownLight), and anything but grass (the rays see that), do not. What the camera does not see of the grass casts
// nothing: the records count that in (GrassSurfaces.hlsl), and all of it beyond GrassData::contact. Returns how far
// along the march it was stopped, or -1.
float GrassContact(FrameData f, float3 origin, uint2 pixel)
{
    GrassData grass = f.grass;
    float3 eye = f.camera.position.xyz;
    if (g.depth == kInvalidIndex || grass.enabled == 0u || length(origin - eye) > grass.contact)
    {
        return -1.0f;
    }
    Texture2D<uint2> ids = ResourceDescriptorHeap[g.rasterVisibility];
    Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
    float2 size = float2(f.width, f.height);
    float3 forward = f.camera.forward.xyz;
    float3 sun = f.sky.sunDirection;
    uint2 own = GrassOwnerIds(ids[pixel]);
    float reach = kContactBlades * grass.height / max(sun.y, kContactLowestSun);
    float step = reach / float(kContactSteps);
    float stepDepth = step * abs(dot(sun, forward));
    float jitter = InterleavedGradientNoise(pixel, f.frameIndex);
    for (uint i = 0u; i < kContactSteps; ++i)
    {
        float t = step * (float(i) + jitter);
        float3 p = origin + sun * t;
        float z = dot(p - eye, forward);
        float2 at = CameraProject(f.camera, p, 1.0f, size) - f.jitter;
        if (!(z > 0.0f) || any(at < 0.0f) || any(at >= size))
        {
            break;
        }
        uint2 q = uint2(at);
        uint2 owner = GrassOwnerIds(ids[q]);
        if (owner.x == 0u || all(owner == own))
        {
            continue;
        }
        float front = z - depth[q];
        float thickness = max(max(2.0f * grass.width, kContactThickness * z), 1.5f * stepDepth);
        if (front > 1e-3f * z && front < thickness)
        {
            return t;
        }
    }
    return -1.0f;
}

[numthreads(8, 8, 1)]
void Main(uint2 id : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    gTextureSets = f.textureSets;
    gSceneMask = SceneRayMask(f.flags);
    uint2 size = uint2(f.width, f.height);
    uint2 outSize = g.rate == 2u ? (size + 1u) / 2u : size;
    if (id.x >= outSize.x || id.y >= outSize.y)
    {
        return;
    }
    uint2 pixel = g.rate == 2u ? min(id * 2u + HybridRateOffset(f.frameIndex), size - 1u) : id;
    Texture2D<float4> rayOrigins = ResourceDescriptorHeap[g.rayOrigins];
    RWTexture2D<float2> visibility = ResourceDescriptorHeap[g.visibility];
    float4 origin = rayOrigins[pixel];
    if (origin.w == 0.0f)
    {
        visibility[id] = float2(-1.0f, 0.0f);
        return;
    }
    // At rate 2 a pixel traces every fourth frame: its own count of them runs the sequence.
    float2 shift = HybridDiscShift(pixel, g.rate == 2u ? f.frameIndex / 4u : f.frameIndex);
    // The maps' soft shadows, where they know.
    float share = -1.0f;
    if (g.shares != kInvalidIndex)
    {
        Texture2D<float> shares = ResourceDescriptorHeap[g.shares];
        share = shares[pixel];
    }
    uint rays = share >= 0.0f ? 0u : g.rays;
    uint visible = 0u;
    float blocker = 0.0f;
    for (uint i = 0u; i < rays; ++i)
    {
        float2 u = frac(float2((float(i) + 0.5f) / float(rays), float(i) * 0.618033989f) + shift);
        float t = Occluder(origin.xyz, SampleSunDirection(f.sky, u));
        if (t < 0.0f)
        {
            ++visible;
        }
        else
        {
            blocker += t;
        }
    }
    uint stopped = rays - visible;
    share = rays > 0u ? float(visible) / float(rays) : share;
    float distance = stopped > 0u ? blocker / float(stopped) : 0.0f;
    if (share > 0.0f)
    {
        float contact = GrassContact(f, origin.xyz, pixel);
        if (contact >= 0.0f)
        {
            // It fades out towards where the records take over.
            float away = length(origin.xyz - f.camera.position.xyz);
            share *= smoothstep(0.5f * f.grass.contact, f.grass.contact, away);
            distance = stopped > 0u ? min(distance, contact) : contact;
        }
    }
    visibility[id] = float2(share, distance);
}
