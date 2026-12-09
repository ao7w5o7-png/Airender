// GPU path tracer kernel: one pixel per thread, bindless resources. Compiled nine times:
// PathTracer.hlsl (DXR 1.1, SM 6.6, every RTX GPU), PathTracerSer.hlsl (AIR_PT_SER: DXR 1.2 shader
// execution reordering, SM 6.9), PathTracerGi.hlsl (AIR_PT_RESTIR_GI: records ReSTIR GI's
// candidates), PathTracerNeural.hlsl and PathTracerGiNeural.hlsl (AIR_PT_NEURAL: the first and the GI
// kernel with neural texture decoding and the clear coats' network), PathTracerNrc.hlsl and PathTracerNrcPortable.hlsl (AIR_PT_NRC: paths end in the
// neural radiance cache, evaluated with Shader Model 6.10 linear algebra or in float32),
// PathTracerVolume.hlsl (AIR_PT_VOLUME: tracks the scene's volumes) and PathTracerVolumeShadows.hlsl
// (AIR_PT_VOLUME_SHADOWS: lights through the volumes the ray march renders); PathTracer.cpp picks one
// at runtime. The estimator itself is
// Integrator.hlsli, shared with the CPU reference renderer. This file supplies TraceClosest (an inline
// ray query; SceneAccess.hlsli has the other hooks) and writes the accumulation buffer, denoiser
// guides, debug views and, for ReSTIR, the primary hits and GI reservoirs.
// The ray tracing variants run TracePixel from a ray generation shader; their miss and closest-hit
// shaders only serve the SER variant's hit objects (the pipeline keeps them in every variant). With
// AIR_PT_COMPUTE (the cache's variants) a compute shader runs it instead: its rays are inline queries
// anyway, and drivers that run linear algebra in compute shaders may not in ray tracing pipelines.
#ifndef AIR_PT_SER
#define AIR_PT_SER 0
#endif
#ifndef AIR_PT_COMPUTE
#define AIR_PT_COMPUTE 0
#endif
#ifndef AIR_PT_GRASS
#define AIR_PT_GRASS 1 // grass blades in the visibility buffer (GrassShared.h)
#endif

#include "air/renderer/shader/SceneShared.h"
#include "PathTracerShared.h"
#include "ReSTIRShared.h"

[[vk::push_constant]] ConstantBuffer<TraceConstants> g : register(b0);

#if !AIR_PT_COMPUTE
// Payload access qualifiers tell the driver which stage reads and writes each field, so it keeps
// them live only where needed (always on from SM 6.7; the build enables them for 6.6 too).
struct [raypayload] Payload
{
    float t : read(caller) : write(caller, closesthit, miss); // < 0: miss
    uint instance : read(caller) : write(caller, closesthit);
    uint primitive : read(caller) : write(caller, closesthit);
    float2 barycentrics : read(caller) : write(caller, closesthit);
};
#endif

// --- Integrator hooks ----------------------------------------------------------------------------

#define AIR_PT_SUN_VISIBILITY 1 // ours reads the shadow maps of a rasterized first surface
#include "SceneAccess.hlsli"
#include "GrassBlade.hlsli"

// The rasterized first surface (kFlagRaster), set by TracePixel: the camera ray's hit comes from the
// visibility buffer, and the sun lights that surface through its shadow maps.
static bool gRasterPrimary;
static bool gRasterMovers; // kFlagRasterMovers
static uint2 gPixel;
static uint gFrameIndex;
static float3 gCameraPosition;
static float3 gCameraForward;

// The camera ray's hit from the visibility buffer: the rasterized triangle (the raster took the ray's
// jitter), intersected with the ray for its distance and barycentrics. False where the ray runs along
// the triangle's plane: the caller traces it.
bool RasterHit(float3 origin, float3 direction, out HitInfo hit)
{
    hit.hit = false;
    hit.t = -1.0f;
    hit.instance = 0u;
    hit.primitive = 0u;
    hit.barycentrics = float2(0.0f, 0.0f);
    Texture2D<uint2> visibility = ResourceDescriptorHeap[g.rasterVisibility];
    uint2 v = visibility[gPixel];
    if (v.x == 0u)
    {
        return true; // nothing: the ray leaves the scene
    }
    float3 p[3];
    bool grass = IsGrassHit(v.x);
    if (grass)
    {
        // A grass blade's triangle, made again as GrassBlades.hlsl made it.
        StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
        float3 n[3];
        float2 uv[3];
        GrassBlade blade;
        GrassTriangle(frames[g.frameSlot].grass, v.x, v.y, false, p, n, uv, blade);
    }
    else
    {
        InstanceData instance = LoadInstance(v.x - 1u);
        Vertex v0;
        Vertex v1;
        Vertex v2;
        uint material;
        LoadTriangle(instance, v.y, v0, v1, v2, material);
        p[0] = v0.position;
        p[1] = v1.position;
        p[2] = v2.position;
        for (uint k = 0u; k < 3u; ++k)
        {
            float4 q = float4(p[k], 1.0f);
            p[k] = float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q),
                          dot(instance.objectToWorld2, q));
        }
    }
    float3 e1 = p[1] - p[0];
    float3 e2 = p[2] - p[0];
    float3 pv = cross(direction, e2);
    float det = dot(e1, pv);
    if (det == 0.0f)
    {
        return false;
    }
    float inv = 1.0f / det;
    float3 tv = origin - p[0];
    float b1 = dot(tv, pv) * inv;
    float3 qv = cross(tv, e1);
    float b2 = dot(direction, qv) * inv;
    float t = dot(e2, qv) * inv;
    if (!(t > 0.0f))
    {
        return false;
    }
    // The pixel centre on the triangle's edge: the ray may pass just beside it. Keep the hit on it.
    b1 = saturate(b1);
    b2 = saturate(b2);
    if (b1 + b2 > 1.0f)
    {
        float s = 1.0f / (b1 + b2);
        b1 *= s;
        b2 *= s;
    }
    hit.hit = true;
    hit.t = t;
    hit.instance = grass ? v.x : v.x - 1u; // a blade keeps its ids (IsGrassHit)
    hit.primitive = v.y;
    hit.barycentrics = float2(b1, b2);
    return true;
}

// Closest hits come from an inline ray query: TraceRay into the closest-hit shader measured 19-29%
// slower on every test scene (it saves the megakernel's live state around each call), and twice as
// slow in the ReSTIR GI variant, whose state is larger. Only the SER variant traces into hit objects.
HitInfo TraceClosest(float3 origin, float3 direction, uint bounce)
{
    if (bounce == 0u && gRasterPrimary)
    {
        HitInfo raster;
        if (RasterHit(origin, direction, raster))
        {
            return raster;
        }
    }
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = 1e30f;
    HitInfo hit;
#if AIR_PT_SER
    // Make a hit object, regroup the threads by the instance they hit (misses together), then read the
    // hit straight from the object: no closest-hit invocation. Bounce rays scatter in all directions,
    // so neighbouring threads shade unrelated materials; after reordering a warp mostly shades one,
    // which keeps its loads and branches coherent. The ray is traced inline for the alpha test of
    // cutouts (Cutout.hlsli), the hit object made from the query's result.
    AIR_RAYQUERY(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
    {
        if (CandidateIsSolid(query.CandidateType(), query.CandidateInstanceID(),
                             ClusterHitPrimitive(query.CandidatePrimitiveIndex(), query.CandidateGeometryIndex()),
                             query.CandidateTriangleBarycentrics()))
        {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    dx::HitObject hitObject = dx::HitObject::FromRayQuery(query);
    if (bounce > 0u) // primary rays are coherent already
    {
        const uint coherence = hitObject.IsHit() ? hitObject.GetInstanceID() + 1u : 0u;
        dx::MaybeReorderThread(hitObject, coherence, 16);
    }
    hit.hit = hitObject.IsHit();
    hit.t = hit.hit ? hitObject.GetRayTCurrent() : -1.0f;
    hit.instance = hitObject.GetInstanceID();
    hit.primitive = ClusterHitPrimitive(hitObject.GetPrimitiveIndex(), hitObject.GetGeometryIndex());
    BuiltInTriangleIntersectionAttributes attributes;
    hitObject.GetAttributes(attributes);
    hit.barycentrics = attributes.barycentrics;
#else
    AIR_RAYQUERY(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
    {
        if (CandidateIsSolid(query.CandidateType(), query.CandidateInstanceID(),
                             ClusterHitPrimitive(query.CandidatePrimitiveIndex(), query.CandidateGeometryIndex()),
                             query.CandidateTriangleBarycentrics()))
        {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hit.t = hit.hit ? query.CommittedRayT() : -1.0f;
    hit.instance = hit.hit ? query.CommittedInstanceID() : 0u;
    hit.primitive = hit.hit ? ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex()) : 0u;
    hit.barycentrics = hit.hit ? query.CommittedTriangleBarycentrics() : float2(0.0f, 0.0f);
#endif
    return hit;
}

#include "RasterShadows.hlsli"
#include "VirtualShadowSample.hlsli"

// Shadow rays a sharp shadow's edge takes across the sun's disc (SunDiscVisibility).
static const uint kSunEdgeRays = 8u;

float3 SampleSunDirection(SkyData sky, float2 u); // SkyLookup.hlsli, included with the integrator below

// How much of the sun's disc a point on a sharp shadow's edge sees: kSunEdgeRays rays through a Fibonacci
// lattice over the disc (equal areas), shifted per pixel and frame. One ray there gave each pixel all or
// nothing, noise a denoiser smooths while the camera stands still; moving, its history is short and the edges
// of every shadow (most of all a carved railing's on stairs) sparkled. A fraction is nearly what the
// accumulated rays give, in one frame. The direction the caller sampled weighs the light: the disc spans half
// a degree, its BSDF barely changes across it.
float SunDiscVisibility(float3 origin, SkyData sky)
{
    float2 shift = float2(InterleavedGradientNoise(gPixel, gFrameIndex),
                          InterleavedGradientNoise(gPixel + uint2(17u, 31u), gFrameIndex));
    uint visible = 0u;
    for (uint i = 0u; i < kSunEdgeRays; ++i)
    {
        float2 u = frac(float2((float(i) + 0.5f) / float(kSunEdgeRays), float(i) * 0.618033989f) + shift);
        visible += TraceVisible(origin, SampleSunDirection(sky, u), 1e30f) ? 1u : 0u;
    }
    return float(visible) / float(kSunEdgeRays);
}

// The sun's visibility at a surface vertex (Integrator.hlsli): at a rasterized first surface its shadow
// maps where they reach it (and a ray against what the dynamics move, which they leave out), rays across the disc on a
// sharp shadow's edge, else a shadow ray.
float SunVisibility(float3 origin, float3 direction, float3 normal, uint bounce)
{
    if (bounce == 0u && gRasterPrimary && (g.rasterShadows != kInvalidIndex || g.virtualShadows != kInvalidIndex))
    {
        StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
        float viewDepth = dot(origin - gCameraPosition, gCameraForward);
        float visible;
        if (g.virtualShadows != kInvalidIndex)
        {
            visible = VirtualShadowVisibility(g.virtualShadows, g.virtualShadowOffset, origin, normal, viewDepth,
                                              gPixel, gFrameIndex);
        }
        else
        {
            visible = SunShadowMapVisibility(frames[g.frameSlot].raster, g.rasterShadows, origin, normal, viewDepth,
                                             gPixel, gFrameIndex);
        }
        if (visible >= 0.0f)
        {
            // A leaf near the ground casts a shadow sharper than the maps' texels: the sampled direction across the
            // disc draws its penumbra over frames.
            if (visible > 0.0f && gRasterMovers && !TraceVisibleMasked(origin, direction, 1e30f, kInstanceMaskMovers))
            {
                return 0.0f;
            }
            return visible;
        }
        if (visible == kSunShadowEdge)
        {
            return SunDiscVisibility(origin, frames[g.frameSlot].sky);
        }
    }
    return TraceVisible(origin, direction, 1e30f) ? 1.0f : 0.0f;
}

#if AIR_PT_NRC
// --- Neural radiance cache hooks (NrcShared.h) ----------------------------------------------------

static NrcData gNrc;   // this frame's, set by TracePixel
static uint gNrcPath;  // the training path of the pixel's tile
static uint gNrcPixel; // y * width + x

float4 MlpLoadWeights4(uint index)
{
    ByteAddressBuffer parameters = ResourceDescriptorHeap[gNrc.network.parameters];
    return asfloat(parameters.Load4(index * 4u));
}

float2 MlpLoadFeatures(uint index)
{
    ByteAddressBuffer parameters = ResourceDescriptorHeap[gNrc.network.parameters];
    return asfloat(parameters.Load2(index * 4u));
}

#include "Nrc.hlsli"
#if AIR_PT_NRC == 1
#include "air/renderer/shader/MlpLinAlg.hlsli"
#endif

float3 NrcPredict(NrcQuery q)
{
    MlpVector x = NrcEncode(gNrc.grid, q);
#if AIR_PT_NRC == 1
    MlpLinAlgForward f = MlpLinAlgEvaluate(gNrc.network, MlpToHalf(x));
    float3 output = float3(f.output[0], f.output[1], f.output[2]);
#else
    MlpForward f = MlpEvaluate(x);
    float3 output = f.output.v[0].xyz;
#endif
    return NrcRadiance(q, output, gNrc.normalization);
}

NrcTrainingRecord NrcReadRecord(uint slot)
{
    RWStructuredBuffer<NrcTrainingRecord> records = ResourceDescriptorHeap[gNrc.trainingRecords];
    return records[slot];
}

void NrcWriteRecord(uint slot, NrcTrainingRecord record)
{
    RWStructuredBuffer<NrcTrainingRecord> records = ResourceDescriptorHeap[gNrc.trainingRecords];
    records[slot] = record;
}

void NrcDeferQuery(NrcQuery q, float3 throughput)
{
    RWStructuredBuffer<NrcPixelQuery> queries = ResourceDescriptorHeap[gNrc.pixelQueries];
    NrcPixelQuery p;
    p.query = q;
    p.throughput = throughput;
    p.pixel = gNrcPixel;
    queries[gNrcPath] = p;
}
#endif

#if AIR_PT_VOLUME_SHADOWS
#include "VolumeShadowHooks.hlsli"
#endif

#include "Integrator.hlsli"

// --- Debug helpers -------------------------------------------------------------------------------

// Every triangle the ray crosses, not just the closest: shows where geometry piles up.
uint CountIntersections(float3 origin, float3 direction)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = 1e30f;
    AIR_RAYQUERY(RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
    uint count = 0;
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            ++count; // never committed, so traversal visits every intersection
        }
    }
    return count;
}

// The alpha tests the camera ray asks for (its closest hit, as the trace's), and a ray from its first hit towards the
// sun (accepting the first hit, as a shadow ray): the candidates traversal leaves to the shader.
uint CountAlphaTests(float3 origin, float3 direction, float3 sun)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = 1e30f;
    uint count = 0u;
    AIR_RAYQUERY(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
    {
        ++count;
        if (CandidateIsSolid(query.CandidateType(), query.CandidateInstanceID(), query.CandidatePrimitiveIndex(),
                             query.CandidateTriangleBarycentrics()))
        {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT || sun.y <= 0.0f)
    {
        return count;
    }
    ray.Origin = origin + direction * query.CommittedRayT();
    ray.Direction = sun;
    ray.TMin = 1e-3f * (1.0f + query.CommittedRayT());
    AIR_RAYQUERY(RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) shadow;
    shadow.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
    while (shadow.Proceed())
    {
        ++count;
        if (CandidateIsSolid(shadow.CandidateType(), shadow.CandidateInstanceID(), shadow.CandidatePrimitiveIndex(),
                             shadow.CandidateTriangleBarycentrics()))
        {
            shadow.CommitNonOpaqueTriangleHit();
        }
    }
    return count;
}

// A lobe's light divided by its albedo, 0 where the lobe reflects (next to) nothing.
float3 Demodulate(float3 light, float3 albedo)
{
    return select(albedo > 1e-3f, light / max(albedo, 1e-3f), float3(0.0f, 0.0f, 0.0f));
}

// A colour of its own for a hash, never dark.
float3 DebugColor(uint key)
{
    uint h = Pcg(key);
    return 0.2f + 0.8f * float3(float(h & 0xFFu), float((h >> 8u) & 0xFFu), float((h >> 16u) & 0xFFu)) / 255.0f;
}

// kDebugClusters, kDebugClusterLevels, kDebugTriangles at the first hit, lit by a fixed light so shapes read.
float3 ClusterDebugValue(uint view, PathSample s)
{
    if (!s.hit || s.instance == kInvalidIndex)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float light = 0.4f + 0.6f * saturate(0.5f + 0.5f * dot(s.normal, float3(0.37f, 0.84f, 0.4f)));
    InstanceData instance = LoadInstance(s.instance);
    float3 color = float3(0.5f, 0.5f, 0.5f);
    if (view == kDebugTriangles)
    {
        color = DebugColor(s.instance * 0x9E3779B9u ^ s.primitive);
    }
    else if ((instance.flags & (kInstanceClustered | kInstanceTerrain)) != 0u)
    {
        uint slot = s.primitive >> kClusterTriangleBits;
        if (view == kDebugClusters)
        {
            color = DebugColor(slot ^ 0x5bd1e995u);
        }
        else
        {
            // Blue (the original triangles) through cyan, green and yellow to red 8 levels coarser; the terrain's
            // nodes by their quadtree level, 0 its full resolution.
            uint level;
            if ((instance.flags & kInstanceTerrain) != 0u)
            {
                ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
                level = TerrainSlotLevel(TerrainHitWord(info, s.primitive));
            }
            else
            {
                StructuredBuffer<ClusterSlotData> slots =
                    ResourceDescriptorHeap[NonUniformResourceIndex(instance.vertexBuffer)];
                level = ClusterLevel(slots[slot].counts);
            }
            float t = saturate(float(level + 1u) / 9.0f);
            color = saturate(float3(1.5f - abs(4.0f * t - 3.0f), 1.5f - abs(4.0f * t - 2.0f), 1.5f - abs(4.0f * t - 1.0f)));
        }
    }
    return color * light;
}

// kDebugVirtualShadows at the first hit (VirtualShadowDebugColor), lit by a fixed light so shapes read; black
// without virtual shadow maps.
float3 VirtualShadowDebugValue(PathSample s)
{
    if (!s.hit || g.virtualShadows == kInvalidIndex)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float light = 0.4f + 0.6f * saturate(0.5f + 0.5f * dot(s.normal, float3(0.37f, 0.84f, 0.4f)));
    float viewDepth = dot(s.position - gCameraPosition, gCameraForward);
    return VirtualShadowDebugColor(g.virtualShadows, g.virtualShadowOffset, s.position, viewDepth) * light;
}

float3 DebugValue(uint view, PathSample s, float intersections, FrameData f)
{
    switch (view)
    {
    case kDebugVirtualShadows: return VirtualShadowDebugValue(s);
    case kDebugClusters:
    case kDebugClusterLevels:
    case kDebugTriangles: return ClusterDebugValue(view, s);
    case kDebugNormals: return s.hit ? s.normal * 0.5f + 0.5f : float3(0.0f, 0.0f, 0.0f);
    case kDebugBaseColor: return s.material.baseColor;
    case kDebugRoughness: return s.material.roughness;
    case kDebugMetallic: return s.material.metallic;
    case kDebugDepth: return s.hit ? saturate(s.hitDistance / f.debugScale) : 1.0f;
    case kDebugIntersections:
    case kDebugAlphaTests: return intersections / f.debugScale;
    case kDebugBounces: return float(s.bounces) / float(max(f.maxBounces, 1u));
    case kDebugDirect: return s.directRadiance;
    case kDebugIndirect: return s.radiance - s.directRadiance;
    case kDebugExternalGi: return s.radiance - s.directRadiance + s.skyRadiance;
    case kDebugGiIrradiance: return Demodulate(s.giDiffuse, s.diffuseAlbedo);
    case kDebugGiSpecular: return Demodulate(s.giSpecular, s.specularAlbedo);
    default: return s.radiance;
    }
}

// kDebugNeuralCoat at the first surface s, seen along `direction`.
float3 NeuralCoatView(PathSample s, float3 direction)
{
    float g = 0.05f + 0.25f * Luminance(s.material.baseColor);
    float3 grey = float3(g, g, g);
    if (!s.hit || s.material.coat == kCoatNone)
    {
        return grey;
    }
#if AIR_BSDF_COATS
    if (s.material.coat != kCoatNeural)
    {
        return float3(0.45f, 0.1f, 0.6f);
    }
    Frame frame = MakeFrame(s.normal);
    float3 wo = ToLocal(frame, -direction);
    if (wo.z <= 0.0f)
    {
        return grey;
    }
    BsdfContext c = PrepareBsdf(s.material, wo);
    float3 wi = float3(-wo.x, -wo.y, wo.z);
    float network = Luminance(NeuralCoatInner(c, wi));
    float approximation = Luminance(CoatInnerApproximate(c, wi));
    float change = clamp(log2(max(network, 1e-12f) / max(approximation, 1e-12f)), -1.0f, 1.0f);
    return float3(max(-change, 0.0f), max(change, 0.0f), 0.0f) + float3(0.0f, 0.15f, 0.55f) * (1.0f - abs(change));
#else
    return float3(0.45f, 0.1f, 0.6f); // a coat, but these kernels evaluate it as its base
#endif
}

// The real-time clouds over a camera ray (kFlagCloudMaps): their layer at uv in front of what the ray
// found, when that lies behind their front. Like the air in front (AddAerialPerspective) their light is
// added to the sample and what they let through scales the denoiser's signals.
void AddCloudLayer(FrameData f, float2 uv, AIR_INOUT(PathSample) s)
{
    Texture2D<float4> layer = ResourceDescriptorHeap[f.cloudLayer];
    Texture2D<float> front = ResourceDescriptorHeap[f.cloudDepth];
    float4 clouds = layer.SampleLevel(gLinearClamp, uv, 0.0f);
    if (s.hit && !(s.hitDistance > front.SampleLevel(gLinearClamp, uv, 0.0f)))
    {
        return;
    }
    s.radiance = clouds.rgb + clouds.a * s.radiance;
    s.directRadiance = clouds.rgb + clouds.a * s.directRadiance;
    s.diffuseRadiance *= clouds.a;
    s.specularRadiance *= clouds.a;
    s.emission *= clouds.a;
    s.skyRadiance *= clouds.a;
}

// FrameData::fireflyClamp: the sample's indirect light (beyond its paths of at most one bounce) scaled down to
// that exposed luminance at most. What it takes away leaves the denoiser's signals too, and the GI views'
// lobes (they split the same light).
void ClampFireflies(FrameData f, AIR_INOUT(PathSample) s)
{
    float3 indirect = s.radiance - s.directRadiance;
    float luminance = Luminance(indirect) * f.exposure;
    if (!(luminance > f.fireflyClamp))
    {
        return;
    }
    float keep = f.fireflyClamp / luminance;
    float3 removed = indirect * (1.0f - keep);
    s.radiance -= removed;
    float rest = Luminance(s.diffuseRadiance + s.specularRadiance);
    float signalKeep = rest > 0.0f ? saturate(1.0f - Luminance(removed) / rest) : 1.0f;
    s.diffuseRadiance *= signalKeep;
    s.specularRadiance *= signalKeep;
    s.giDiffuse *= keep;
    s.giSpecular *= keep;
}

// --- Shaders -------------------------------------------------------------------------------------

void TracePixel(uint2 pixel)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    float2 size = float2(f.width, f.height);
    gRasterPrimary = (f.flags & kFlagRaster) != 0u;
    gRasterMovers = (f.flags & kFlagRasterMovers) != 0u;
    gPixel = pixel;
    gFrameIndex = f.frameIndex;
    gCameraPosition = f.camera.position.xyz;
    gCameraForward = f.camera.forward.xyz;

    IntegratorParams params;
    params.sky = f.sky;
    params.clouds = f.clouds;
    params.volumeCount = f.volumeCount;
    params.volumeTable = f.volumeTable;
    params.textureSets = f.textureSets;
    gTextureSets = f.textureSets;
    params.textureSeed = f.frameIndex;
    params.coatModel = f.coatModel;
    params.subsurfaceModel = f.subsurfaceModel;
    gNeuralCoat = f.neuralCoat;
    params.lightCount = f.lightCount;
    params.maxBounces = f.maxBounces;
    params.flags = f.flags;
    params.lightTreeBounces = f.lightTreeBounces;
    params.cloudEvents = f.cloudEvents;
    params.volumeEvents = f.volumeEvents;
    params.nrcSpread = f.nrc.spread;
    params.nrcSlot = 0u;
    params.regularization = f.regularization;
    params.pixelSpread = (f.flags & kFlagTextureFilter) != 0u ? 2.0f * f.camera.position.w / float(f.height) : 0.0f;
    params.nrcRecords = f.nrc.recordsPerPath;
    uint nrcFlags = 0u; // of the first sample: its pixel's training path, if it traces one
#if AIR_PT_VOLUME_SHADOWS
    gVolumeShadows = f.volumeShadows;
#endif
#if AIR_PT_NRC
    gNrc = f.nrc;
    if ((f.flags & kFlagNrc) != 0u)
    {
        uint2 tile = pixel / f.nrc.tile;
        gNrcPath = tile.y * f.nrc.tilesX + tile.x;
        gNrcPixel = pixel.y * f.width + pixel.x;
        if (tile.x < f.nrc.tilesX && tile.y < f.nrc.tilesY && pixel.x % f.nrc.tile == f.nrc.offsetX &&
            pixel.y % f.nrc.tile == f.nrc.offsetY)
        {
            params.nrcSlot = gNrcPath * f.nrc.recordsPerPath;
            bool unbiased = Pcg(gNrcPath ^ Pcg(f.nrc.frame)) % f.nrc.unbiasedPeriod == 0u;
            nrcFlags = kFlagNrcTrain | (unbiased ? kFlagNrcUnbiased : 0u);
            RWStructuredBuffer<NrcPixelQuery> queries = ResourceDescriptorHeap[f.nrc.pixelQueries];
            queries[gNrcPath].pixel = kNrcNoPixel; // until the path makes its render query
        }
    }
#endif

    uint seed = Pcg(pixel.x + Pcg(pixel.y + Pcg(f.frameIndex)));
    float3 sum = 0.0f;
    float3 diffuseSum = 0.0f; // kFlagSignals
    float3 specularSum = 0.0f;
    PathSample first = (PathSample)0;
    float2 firstPixel = float2(pixel) + 0.5f;
    for (uint i = 0; i < f.samplesPerPixel; ++i)
    {
        float2 jitter = (f.flags & kFlagGlobalJitter) != 0u ? f.jitter + 0.5f : Rand2(seed);
        float2 pixelPos = float2(pixel) + jitter;
        float3 direction = CameraRayDirection(f.camera, pixelPos, size);
        // ReSTIR GI and the cache's training take the first sample.
        params.flags = i == 0u ? f.flags | kFlagRecordGi | nrcFlags : f.flags;
        PathSample s = TracePath(f.camera.position.xyz, direction, params, seed);
        AddAerialPerspective(params, direction, s);
        if ((f.flags & kFlagCloudMaps) != 0u)
        {
            AddCloudLayer(f, pixelPos / size, s);
        }
#if AIR_PT_NRC
        if ((params.flags & kFlagNrcTrain) != 0u && s.hit && params.sky.aerialDistance > 0.0f)
        {
            // The deferred render query's light crosses the same air as the rest of the sample.
            RWStructuredBuffer<NrcPixelQuery> queries = ResourceDescriptorHeap[f.nrc.pixelQueries];
            if (queries[gNrcPath].pixel != kNrcNoPixel)
            {
                queries[gNrcPath].throughput *= AerialPerspective(params.sky, direction, s.hitDistance).transmittance;
            }
        }
#endif
        if (f.fireflyClamp > 0.0f)
        {
            ClampFireflies(f, s);
        }
        float intersections = 0.0f;
        if (f.debugView == kDebugIntersections)
        {
            intersections = float(CountIntersections(f.camera.position.xyz, direction));
        }
        else if (f.debugView == kDebugAlphaTests)
        {
            intersections = float(CountAlphaTests(f.camera.position.xyz, direction, f.sky.sunDirection));
        }
        float3 value = f.debugView == kDebugNone ? s.radiance : DebugValue(f.debugView, s, intersections, f);
        if (f.debugView == kDebugNeuralCoat)
        {
            value = NeuralCoatView(s, direction);
        }
#if AIR_PT_NRC
        if (f.debugView == kDebugNrcCache)
        {
            // What the cache predicts the first surface reflects towards the camera (every thread
            // predicts, like TracePath's lookups).
            NrcQuery q;
            q.position = s.position;
            q.normal = NrcPackDirection(s.hit ? s.normal : float3(0.0f, 0.0f, 1.0f));
            q.direction = NrcPackDirection(-direction);
            q.roughness = NrcPackUnorm16x2(s.material.roughness, 0.0f);
            q.diffuse = NrcPackColor(s.diffuseAlbedo);
            q.specular = NrcPackColor(s.specularAlbedo);
            float3 prediction = NrcPredict(q);
            value = s.hit ? prediction : float3(0.0f, 0.0f, 0.0f);
        }
#endif
        sum += value;
        // In the views of the GI's lobes the signals carry that light as if the surfaces were white (divided by
        // the albedos here, the albedo guides 1): the denoiser shows it (slots::kSignalView) with nothing lost to
        // its floor on albedos.
        bool lobeView = f.debugView == kDebugGiIrradiance || f.debugView == kDebugGiSpecular;
        diffuseSum += lobeView ? Demodulate(s.giDiffuse, s.diffuseAlbedo) : s.diffuseRadiance;
        specularSum += lobeView ? Demodulate(s.giSpecular, s.specularAlbedo) : s.specularRadiance;
        if (i == 0)
        {
            first = s;
            firstPixel = pixelPos;
        }
    }

    RWTexture2D<float4> accumulation = ResourceDescriptorHeap[g.accumulation];
#if AIR_PT_VOLUME_SHADOWS
    if ((f.flags & kFlagVolumeMarch) != 0u)
    {
        // The march adds the volumes in front of the first hit (every sample's: they share the
        // frame's jitter), then accumulates (VolumeMarch.hlsl).
        accumulation[pixel] = float4(sum, first.hit ? first.hitDistance : 1e30f);
    }
    else
#endif
    {
        float4 previous = (f.flags & kFlagReset) != 0u ? float4(0.0f, 0.0f, 0.0f, 0.0f) : accumulation[pixel];
        accumulation[pixel] = previous + float4(sum, float(f.samplesPerPixel));
    }

    if ((f.flags & (kFlagReSTIR | kFlagReSTIRGI)) != 0u)
    {
        // Every sample left the direct light at its first surface out of `sum`; the ReSTIR passes
        // add the first sample's, times the sample count, so the average stays unbiased.
        RWStructuredBuffer<PrimaryHit> primaryHits = ResourceDescriptorHeap[g.primaryHits];
        PrimaryHit h;
        h.instance = first.instance;
        h.primitive = first.primitive;
        h.barycentrics = first.barycentrics;
        h.normalAndRoughness =
            EncodeNormalRoughness(first.hit ? first.normal : float3(0.0f, 0.0f, 1.0f), first.material.roughness);
        h.distance = first.hitDistance;
        h.redGreen = f32tof16(first.material.baseColor.x) | (f32tof16(first.material.baseColor.y) << 16);
        h.blueRoughness = f32tof16(first.material.baseColor.z) | (f32tof16(first.material.roughness) << 16);
        h.metallic = f32tof16(first.material.metallic);
        h.pad0 = 0u;
        primaryHits[pixel.y * f.width + pixel.x] = h;
    }
#if AIR_PT_RESTIR_GI
    if ((f.flags & kFlagReSTIRGI) != 0u)
    {
        // The first sample's indirect light as ReSTIR GI's initial reservoir (confidence 1).
        RWStructuredBuffer<GiReservoir> giReservoirs = ResourceDescriptorHeap[g.giReservoirs];
        GiReservoir r;
        r.instance = first.gi.valid ? first.gi.instance : kInvalidIndex;
        r.primitive = first.gi.primitive;
        r.barycentrics = first.gi.barycentrics;
        r.direction = first.gi.direction;
        r.lightPdf = first.gi.lightPdf;
        r.radianceMis = first.gi.radianceMis;
        r.weight = first.gi.valid ? first.gi.weight : 0.0f;
        r.radianceFixed = first.gi.radianceFixed;
        r.strategyAndConfidence = first.gi.strategy | (1u << 8);
        giReservoirs[pixel.y * f.width + pixel.x] = r;
    }
#endif

    if ((f.flags & kFlagSignals) != 0u)
    {
        // Per sample and exposed (as the resolve makes sceneColor), and the reflected ray's length (the
        // samples share the camera ray under global jitter).
        RWTexture2D<float4> diffuseSignal = ResourceDescriptorHeap[g.diffuseSignal];
        RWTexture2D<float4> specularSignal = ResourceDescriptorHeap[g.specularSignal];
        float scale = f.exposure / float(f.samplesPerPixel);
        diffuseSignal[pixel] = float4(diffuseSum * scale, first.reflectionDistance);
        specularSignal[pixel] = float4(specularSum * scale, first.reflectionDistance);
    }

    if ((f.flags & kFlagGuides) != 0u)
    {
        RWTexture2D<float4> diffuseAlbedo = ResourceDescriptorHeap[g.diffuseAlbedo];
        RWTexture2D<float4> specularAlbedo = ResourceDescriptorHeap[g.specularAlbedo];
        RWTexture2D<float4> normalRoughness = ResourceDescriptorHeap[g.normalRoughness];
        RWTexture2D<float> viewDepth = ResourceDescriptorHeap[g.viewDepth];
        RWTexture2D<float2> motionVectors = ResourceDescriptorHeap[g.motionVectors];
        bool lobeView = f.debugView == kDebugGiIrradiance || f.debugView == kDebugGiSpecular; // white, see above
        diffuseAlbedo[pixel] = float4(lobeView ? float3(1.0f, 1.0f, 1.0f) : first.diffuseAlbedo, 1.0f);
        specularAlbedo[pixel] = float4(lobeView ? float3(1.0f, 1.0f, 1.0f) : first.specularAlbedo, 1.0f);
        normalRoughness[pixel] = float4(first.normal, first.material.roughness);
        if (g.emission != kInvalidIndex)
        {
            RWTexture2D<float4> emission = ResourceDescriptorHeap[g.emission];
            emission[pixel] = float4(first.emission * f.exposure, 1.0f);
        }
        float3 direction = CameraRayDirection(f.camera, firstPixel, size);
        viewDepth[pixel] = first.hit ? first.hitDistance * dot(direction, f.camera.forward.xyz) : 65504.0f;
        // Motion: the camera's, and a moving instance's own (a leaf in the wind: where its point was in the frame
        // before, InstanceData::previousToWorld). Misses reproject their direction.
        float3 previousPosition = first.position;
        if (first.hit && IsGrassHit(first.instance))
        {
            previousPosition = GrassPreviousPosition(first.instance, first.primitive, first.barycentrics);
        }
        else if (first.hit)
        {
            InstanceData moved = LoadInstance(first.instance);
            if ((moved.flags & kInstanceMoving) != 0u)
            {
                previousPosition = InstancePreviousPosition(moved, first.position);
            }
        }
        float2 previousPixel = first.hit ? CameraProject(f.previousCamera, previousPosition, 1.0f, size)
                                         : CameraProject(f.previousCamera, direction, 0.0f, size);
        motionVectors[pixel] = previousPixel - firstPixel;
    }
}

#if AIR_PT_COMPUTE
[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    TracePixel(id.xy);
}
#else
[shader("raygeneration")]
void RayGen()
{
    TracePixel(DispatchRaysIndex().xy);
}

[shader("miss")]
void Miss(inout Payload payload)
{
    payload.t = -1.0f;
}

[shader("closesthit")]
void ClosestHit(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes)
{
    payload.t = RayTCurrent();
    payload.instance = InstanceID();
    payload.primitive = ClusterHitPrimitive(PrimitiveIndex(), GeometryIndex());
    payload.barycentrics = attributes.barycentrics;
}
#endif
