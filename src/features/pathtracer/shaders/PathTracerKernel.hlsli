// GPU path tracer kernel: one pixel per thread, bindless resources. Compiled fourteen times:
// PathTracer.hlsl (DXR 1.1, SM 6.6, every RTX GPU), PathTracerSer.hlsl (AIR_PT_SER: DXR 1.2 shader
// execution reordering, SM 6.9), PathTracerGi.hlsl (AIR_PT_RESTIR_GI: records ReSTIR GI's
// candidates), PathTracerNeural.hlsl and PathTracerGiNeural.hlsl (AIR_PT_NEURAL: the first and the GI
// kernel with clear coats and subsurface scattering), PathTracerNrc.hlsl and PathTracerNrcPortable.hlsl
// (AIR_PT_NRC: paths end in the neural radiance cache, evaluated with Shader Model 6.10 linear algebra
// or in float32),
// PathTracerVolume.hlsl (AIR_PT_VOLUME: tracks the scene's volumes) and PathTracerVolumeShadows.hlsl
// (AIR_PT_VOLUME_SHADOWS: lights through the volumes the ray march renders), PathTracerWater.hlsl and
// PathTracerGiWater.hlsl (AIR_PT_WATER: the first and the GI kernel with water's interface and medium, for scenes
// with water materials), PathTracerWaterDefer.hlsl and PathTracerGiWaterDefer.hlsl (AIR_PT_WATER_DEFER: the same,
// leaving their reflection paths to PathTracerWaterBranch.hlsl, AIR_PT_WATER_BRANCH, which traces them in a compute
// shader); PathTracer.cpp picks one at runtime. The estimator itself is
// Integrator.hlsli, shared with the CPU reference renderer. This file supplies TraceClosest (an inline
// ray query; SceneAccess.hlsli has the other hooks) and writes the accumulation buffer, denoiser
// guides, debug views and, for ReSTIR, the primary hits and GI reservoirs.
// The ray tracing variants run TracePixel from a ray generation shader; their miss and closest-hit
// shaders only serve the SER variant's hit objects (the pipeline keeps them in every variant). With
// AIR_PT_COMPUTE (the cache's variants, the reflection paths' pass) a compute shader runs it instead: its rays are
// inline queries anyway, and drivers that run linear algebra in compute shaders may not in ray tracing pipelines.
#ifndef AIR_PT_SER
#define AIR_PT_SER 0
#endif
#ifndef AIR_PT_COMPUTE
#define AIR_PT_COMPUTE 0
#endif
#ifndef AIR_PT_GRASS
#define AIR_PT_GRASS 1 // grass blades in the visibility buffer (GrassShared.h)
#endif
// The water kernels' reflection paths in a pass of their own (PathTracerSettings::waterBranchPass): the trace's water
// kernels append them (AIR_PT_WATER_DEFER), PathTracer.WaterBranch traces them (AIR_PT_WATER_BRANCH).
#ifndef AIR_PT_WATER_DEFER
#define AIR_PT_WATER_DEFER 0
#endif
#ifndef AIR_PT_WATER_BRANCH
#define AIR_PT_WATER_BRANCH 0
#endif

#include "air/renderer/shader/SceneShared.h"
#include "PathTracerShared.h"
#include "ReSTIRShared.h"
#include "WaterShared.h"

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
#include "SkinnedMotion.hlsli"
#include "GrassBlade.hlsli"

// The rasterized first surface (kFlagRaster), set by TracePixel: the camera ray's hit comes from the
// visibility buffer, and the sun lights that surface through its shadow maps.
static bool gRasterPrimary;
static bool gRasterMovers; // kFlagRasterMovers
static uint2 gPixel;
static uint gFrameIndex;
static float3 gCameraPosition;
static float3 gCameraForward;

#include "RasterHit.hlsli" // RasterHit(): the camera ray's hit from the visibility buffer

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
#include "IntegratorFrame.hlsli"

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
            // nodes by their quadtree level, 0 its full resolution, its detail levels below the samples (where bodies
            // pressed it) magenta, paler the finer.
            uint level;
            if ((instance.flags & kInstanceTerrain) != 0u)
            {
                ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
                level = TerrainSlotLevel(TerrainHitWord(info, s.primitive));
                uint detail = info.Load<TerrainDeformHeader>(kTerrainDeformOffset).detailLevels;
                if (level < detail)
                {
                    float fine = 1.0f - float(level) / float(detail);
                    return float3(1.0f, 0.2f + 0.6f * fine, 1.0f) * light;
                }
                level -= detail;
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

// kDebugOceanCascades, kDebugOceanLevels at the first hit, lit by a fixed light so shapes read.
float3 OceanDebugValue(uint view, PathSample s)
{
    if (!s.hit || s.instance == kInvalidIndex)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float light = 0.4f + 0.6f * saturate(0.5f + 0.5f * dot(s.normal, float3(0.37f, 0.84f, 0.4f)));
    InstanceData instance = LoadInstance(s.instance);
    if ((instance.flags & kInstanceOcean) == 0u)
    {
        return float3(0.5f, 0.5f, 0.5f) * light;
    }
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
    OceanHeader h = OceanLoadHeader(info);
    float3 color;
    if (view == kDebugOceanLevels)
    {
        uint level = OceanSlotLevel(TerrainHitWord(info, s.primitive));
        float t = saturate(float(level + 1u) / 13.0f);
        color = level >= h.surface.flatLevel ? float3(0.2f, 0.2f, 0.2f)
                                             : saturate(float3(1.5f - abs(4.0f * t - 3.0f), 1.5f - abs(4.0f * t - 2.0f),
                                                               1.5f - abs(4.0f * t - 1.0f)));
    }
    else
    {
        float2 r0;
        float2 r1;
        float2 r2;
        OceanTriangleRest(info, s.primitive, TerrainTriangleVertices(info, s.primitive), r0, r1, r2);
        float2 rest = r0 * (1.0f - s.barycentrics.x - s.barycentrics.y) + r1 * s.barycentrics.x + r2 * s.barycentrics.y;
        Texture2DArray<float4> displacement = ResourceDescriptorHeap[NonUniformResourceIndex(h.displacement)];
        float heights[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c = 0u; c < h.surface.cascades; ++c)
        {
            float d = displacement.SampleLevel(gLinearWrap, OceanTexcoord(h.surface, c, rest), 0.0f).y;
            heights[c] = d / max(2.5f * OceanComponent(h.shallow.cascadeSigma, c), 1e-4f);
        }
        color = saturate(0.5f + 0.5f * float3(heights[0], heights[1], 0.5f * (heights[2] + heights[3])));
        color = lerp(color, float3(1.0f, 1.0f, 1.0f), OceanShade(h, gLinearWrap, rest, 0.0f).film.coverage);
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

#if AIR_PT_WATER
// Water pixels whose guides describe the surface behind the water (docs/architecture.md §8.37): where it carries most
// of the pixel's light, the share of the camera's view that comes through the water's surface (Fresnel transmittance)
// and the water (its transmittance) reaching half.
bool WaterGuidesThrough(PathSample s)
{
    return s.water && s.through && s.throughShare >= 0.5f;
}

// kDebugWaterGuides: green the surface behind the water, blue the water's surface, brighter with the share that comes
// through; grey without water.
float3 WaterGuidesView(PathSample s)
{
    if (!s.water)
    {
        return float3(0.15f, 0.15f, 0.15f);
    }
    float3 layer = WaterGuidesThrough(s) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.35f, 1.0f);
    return layer * (0.25f + 0.75f * saturate(s.throughShare));
}

// The reflection path from its first vertex on: TraceWaterBranch runs it in the trace's kernel, PathTracer.WaterBranch
// after the trace (AIR_PT_WATER_BRANCH, PathTracerSettings::waterBranchPass).
PathSample TraceWaterBranchPath(IntegratorParams params, float3 origin, float3 direction, float pdf, float3 vertex,
                                bool tree, uint medium, AIR_INOUT(uint) seed)
{
    PathStart start;
    start.bounce = 1u;
    start.bsdfPdf = pdf;
    start.vertex = vertex;
    start.tree = tree;
    start.medium = medium;
    // A path of its own: ReSTIR, the external GI, the hybrid frame's sun and the signals cover the first vertices of
    // others (the camera's water surface is the paths' alone).
    params.flags &= ~(kFlagReSTIR | kFlagReSTIRGI | kFlagRecordGi | kFlagExternalGi | kFlagHybridDirect |
                      kFlagSignals | kFlagDirectSignals | kFlagWaterSplit | kFlagWaterRefract);
    return TracePathFrom(origin, direction, params, start, seed);
}
#endif

// The water the camera is in (TraceConstants::waterCamera; kInvalidIndex: the air): the trace's water kernel and
// PathTracer.WaterBranch read it from the reflection paths' buffer when the paths go there (WaterShared.h).
uint WaterCameraMedium()
{
    if (g.waterCamera == kInvalidIndex)
    {
        return kInvalidIndex;
    }
#if AIR_PT_WATER_DEFER
    RWByteAddressBuffer branches = ResourceDescriptorHeap[g.waterCamera];
    return branches.Load(kWaterCameraOffset);
#elif AIR_PT_WATER_BRANCH
    ByteAddressBuffer branches = ResourceDescriptorHeap[g.waterCamera];
    return branches.Load(kWaterCameraOffset);
#else
    StructuredBuffer<uint> waterCamera = ResourceDescriptorHeap[g.waterCamera];
    return waterCamera[0];
#endif
}

// kFlagWaterPixels: whether the pixel is the water kernel's, by what its first sample's camera ray (`direction`) meets:
// a water surface, or anything while the camera is under water. Both kernels ask it the same way.
bool IsWaterPixel(FrameData f, float3 direction)
{
    if (WaterCameraMedium() != kInvalidIndex)
    {
        return true;
    }
    HitInfo hit = TraceClosest(f.camera.position.xyz, direction, 0u);
    if (!hit.hit)
    {
        return false;
    }
    Vertex v0;
    Vertex v1;
    Vertex v2;
    uint material;
    LoadTriangle(LoadInstance(hit.instance), hit.primitive, v0, v1, v2, material);
    return LoadMaterial(material).waterIor > 0.0f;
}

float3 DebugValue(uint view, PathSample s, float intersections, FrameData f)
{
    switch (view)
    {
    case kDebugVirtualShadows: return VirtualShadowDebugValue(s);
    case kDebugOceanCascades:
    case kDebugOceanLevels: return OceanDebugValue(view, s);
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
#if AIR_PT_WATER
    case kDebugWaterTransmittance: return s.water ? s.waterTransmittance : float3(0.0f, 0.0f, 0.0f);
    case kDebugWaterGuides: return WaterGuidesView(s);
#else
    case kDebugWaterTransmittance:
    case kDebugWaterGuides: return float3(0.0f, 0.0f, 0.0f);
#endif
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
#if AIR_PT_WATER
    s.branchWeight *= clouds.a;  // a reflection path traced after (TraceWaterBranch, AppendWaterBranch)
    s.refractWeight *= clouds.a; // a vertex in the water shaded after (AppendWaterRefraction)
#endif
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

#if AIR_PT_WATER
// kFlagWaterSplit: the reflection path's light at its pixel, its own times `weight` (the surface's reflection, times
// what the air and the clouds in front of the surface let through), its fireflies clamped apart from the path across.
// The trace's kernel (TraceWaterBranch) and PathTracer.WaterBranch (TraceDeferredWaterBranch) both weigh it here.
void WeighWaterBranch(FrameData f, AIR_INOUT(PathSample) b, float3 weight)
{
    b.radiance *= weight;
    b.directRadiance *= weight;
    b.skyRadiance *= weight;
    if (f.fireflyClamp > 0.0f)
    {
        ClampFireflies(f, b);
    }
}
#endif

#if AIR_PT_WATER && !AIR_PT_WATER_DEFER
// kFlagWaterSplit: the reflection the camera's water surface left to a second path (PathSample::branch*), traced once
// the sample is complete, as PathTracer.WaterBranch traces it after the trace, and added to its light as the
// surface's own (it passes a denoiser of the surfaces, as the direct light does).
void TraceWaterBranch(FrameData f, IntegratorParams params, AIR_INOUT(PathSample) s, AIR_INOUT(uint) seed)
{
    if (!any(s.branchWeight > 0.0f))
    {
        return;
    }
    PathSample b = TraceWaterBranchPath(params, s.branchOrigin, s.branchDirection, s.branchPdf, s.branchVertex,
                                        s.branchTree, s.branchMedium, seed);
    WeighWaterBranch(f, b, s.branchWeight);
    s.radiance += b.radiance;
    s.directRadiance += b.directRadiance;
    s.skyRadiance += b.skyRadiance;
}
#endif

#if AIR_PT_WATER_DEFER
// The reflection path the camera's water surface left (kFlagWaterSplit), appended to the reflection paths' buffer for
// PathTracer.WaterBranch (WaterShared.h; these kernels run at one sample a pixel). Its weight carries what the air and
// clouds in front of the surface let through (AddAerialPerspective and AddCloudLayer scaled it).
void AppendWaterBranch(FrameData f, PathSample s, uint2 pixel, uint seed)
{
    bool append = any(s.branchWeight > 0.0f);
    uint count = WaveActiveCountBits(append);
    if (count == 0u)
    {
        return;
    }
    RWByteAddressBuffer branches = ResourceDescriptorHeap[g.waterCamera];
    uint first = 0u;
    if (WaveIsFirstLane())
    {
        branches.InterlockedAdd(kWaterBranchCountOffset, count, first);
        uint groups = (first + count + kWaterBranchGroupSize - 1u) / kWaterBranchGroupSize;
        branches.InterlockedMax(kWaterBranchArgsOffset, groups);
    }
    uint slot = WaveReadLaneFirst(first) + WavePrefixCountBits(append);
    if (append && slot < f.width * f.height)
    {
        WaterBranch b;
        b.origin = s.branchOrigin;
        b.pdf = s.branchPdf;
        b.direction = s.branchDirection;
        b.medium = s.branchMedium;
        b.weight = s.branchWeight;
        b.pixel = pixel.x | (pixel.y << 16) | (s.branchTree ? 0x80000000u : 0u);
        b.vertex = s.branchVertex;
        b.seed = seed;
        branches.Store<WaterBranch>(kWaterBranchesOffset + slot * kWaterBranchSize, b);
    }
}

// kFlagWaterRefract: the camera's path ended at its first vertex in the water, appended after the reflection paths for
// PathTracer.WaterRefract (WaterShared.h), with a random sequence of its own. Its weight carries what the air and
// clouds in front of the water's surface let through (AddAerialPerspective and AddCloudLayer scaled it).
void AppendWaterRefraction(FrameData f, PathSample s, uint2 pixel, uint seed)
{
    bool append = any(s.refractWeight > 0.0f);
    uint count = WaveActiveCountBits(append);
    if (count == 0u)
    {
        return;
    }
    RWByteAddressBuffer branches = ResourceDescriptorHeap[g.waterCamera];
    uint first = 0u;
    if (WaveIsFirstLane())
    {
        branches.InterlockedAdd(kWaterRefractCountOffset, count, first);
        uint groups = (first + count + kWaterRefractGroupSize - 1u) / kWaterRefractGroupSize;
        branches.InterlockedMax(kWaterRefractArgsOffset, groups);
    }
    uint slot = WaveReadLaneFirst(first) + WavePrefixCountBits(append);
    if (append && slot < f.width * f.height)
    {
        WaterRefraction r;
        r.direction = s.refractDirection;
        r.pixel = pixel.x | (pixel.y << 16) | (s.refractScatters ? 0x80000000u : 0u) |
                  (s.refractFirst ? 0x40000000u : 0u);
        r.weight = s.refractWeight;
        r.seed = Pcg(seed ^ 0x52465241u);
        r.position = s.refractScatters ? s.refractPosition : float3(s.refractHit.t, s.refractRoughness, 0.0f);
        r.medium = s.refractMedium;
        r.instance = s.refractHit.instance;
        r.primitive = s.refractHit.primitive;
        r.barycentrics = s.refractHit.barycentrics;
        branches.Store<WaterRefraction>(kWaterBranchesOffset + f.width * f.height * kWaterBranchSize +
                                            slot * kWaterRefractSize,
                                        r);
    }
}
#endif

#if AIR_PT_WATER_BRANCH
static WaterBranch gWaterBranch; // the path this thread traces (PathTracerWaterBranch.hlsl)

// PathTracer.WaterBranch: the reflection path the trace left at this pixel, its light added to the pixel's samples.
void TraceDeferredWaterBranch(FrameData f, IntegratorParams params, uint2 pixel)
{
    uint seed = gWaterBranch.seed;
    PathSample b = TraceWaterBranchPath(params, gWaterBranch.origin, gWaterBranch.direction, gWaterBranch.pdf,
                                        gWaterBranch.vertex, (gWaterBranch.pixel & 0x80000000u) != 0u,
                                        gWaterBranch.medium, seed);
    WeighWaterBranch(f, b, gWaterBranch.weight);
    RWTexture2D<float4> accumulation = ResourceDescriptorHeap[g.accumulation];
    accumulation[pixel] += float4(b.radiance, 0.0f);
}
#endif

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

    IntegratorParams params = FrameIntegratorParams(f);
    params.nrcSpread = f.nrc.spread;
    params.nrcRecords = f.nrc.recordsPerPath;
#if AIR_PT_WATER
    params.waterCamera = WaterCameraMedium();
    // Under water every path walks the medium from its start: there 1 left still_sea's means of 31 frames 1.9 times the
    // image's mean from 4's per pixel. The camera under water keeps the accumulation's 4.
    params.waterRoulette = params.waterCamera != kInvalidIndex ? max(f.waterRoulette, 4.0f) : f.waterRoulette;
    params.waterBody = f.waterBody;
#endif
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

#if AIR_PT_WATER_BRANCH
    TraceDeferredWaterBranch(f, params, pixel);
    return;
#endif
    uint seed = Pcg(pixel.x + Pcg(pixel.y + Pcg(f.frameIndex)));
    if ((f.flags & kFlagWaterPixels) != 0u)
    {
        uint probe = seed; // the first sample's jitter, as the loop below draws it
        float2 jitter = (f.flags & kFlagGlobalJitter) != 0u ? f.jitter + 0.5f : Rand2(probe);
        bool water = IsWaterPixel(f, CameraRayDirection(f.camera, float2(pixel) + jitter, size));
#if AIR_PT_WATER
        if (!water)
#else
        if (water)
#endif
        {
            return; // the other kernel's pixel
        }
    }
    float3 sum = 0.0f;
    float3 airSum = 0.0f;     // the air's light the samples took (TraceConstants::airLight)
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
        airSum += AddAerialPerspective(params, f.camera.position.xyz, direction, s, seed);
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
        // The reflection path the camera's water surface split off (kFlagWaterSplit), from the random sequence where
        // the path across left it (nothing above draws from it): here, or appended for PathTracer.WaterBranch.
#if AIR_PT_WATER_DEFER
        AppendWaterBranch(f, s, pixel, seed);
        AppendWaterRefraction(f, s, pixel, seed);
#elif AIR_PT_WATER
        TraceWaterBranch(f, params, s, seed);
#endif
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
    if (g.airLight != kInvalidIndex)
    {
        RWTexture2D<float4> airLight = ResourceDescriptorHeap[g.airLight];
        airLight[pixel] = float4(min(airSum * (f.exposure / float(f.samplesPerPixel)), 65504.0f), 1.0f);
    }

    if ((f.flags & (kFlagReSTIR | kFlagReSTIRGI | kFlagPrimaryHits)) != 0u)
    {
        // The first sample's surface for the passes after the kernel. Under ReSTIR every sample left the direct
        // light at its first surface out of `sum`; the ReSTIR passes add the first sample's, times the sample count,
        // so the average stays unbiased. The hybrid's GI and reflections (kFlagPrimaryHits) start from it.
        RWStructuredBuffer<PrimaryHit> primaryHits = ResourceDescriptorHeap[g.primaryHits];
        PrimaryHit h;
        h.instance = first.instance;
#if AIR_PT_WATER
        h.instance = first.water ? kInvalidIndex : first.instance; // the path gathered all of a water pixel's light
#endif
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

#if AIR_PT_WATER
    if (WaterGuidesThrough(first))
    {
        // The guides describe the surface behind the water where it carries most of the pixel's light: its normal,
        // roughness and albedos (times what reaches the camera of its light), at its image's depth along the camera
        // ray (the water's surface bends the rays: its distance behind it over the index), which moves as that image
        // moves (docs/architecture.md §8.37).
        first.normal = first.throughNormal;
        first.material.roughness = first.throughRoughness;
        first.diffuseAlbedo = first.throughDiffuseAlbedo * first.throughWeight;
        first.specularAlbedo = first.throughSpecularAlbedo * first.throughWeight;
        first.hitDistance += first.throughDistance;
        first.position = f.camera.position.xyz + CameraRayDirection(f.camera, firstPixel, size) * first.hitDistance;
    }
#endif
    if ((f.flags & kFlagGuides) != 0u)
    {
        RWTexture2D<float4> diffuseAlbedo = ResourceDescriptorHeap[g.diffuseAlbedo];
        RWTexture2D<float4> specularAlbedo = ResourceDescriptorHeap[g.specularAlbedo];
        RWTexture2D<float4> normalRoughness = ResourceDescriptorHeap[g.normalRoughness];
        RWTexture2D<float> viewDepth = ResourceDescriptorHeap[g.viewDepth];
        bool lobeView = f.debugView == kDebugGiIrradiance || f.debugView == kDebugGiSpecular; // white, see above
        float guideAlpha = 1.0f;
        float sea = 0.0f;
        specularAlbedo[pixel] = float4(lobeView ? float3(1.0f, 1.0f, 1.0f) : first.specularAlbedo, 1.0f);
        normalRoughness[pixel] = float4(first.normal, first.material.roughness);
        if (g.emission != kInvalidIndex)
        {
            RWTexture2D<float4> emission = ResourceDescriptorHeap[g.emission];
            emission[pixel] = float4(first.emission * f.exposure, 1.0f);
        }
        float3 direction = CameraRayDirection(f.camera, firstPixel, size);
        float z = first.hit ? first.hitDistance * dot(direction, f.camera.forward.xyz) : 65504.0f;
        viewDepth[pixel] = first.hit ? z : CloudGuideDepth(f, pixel, direction, z);
        bool moving = false;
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
                moving = true;
                previousPosition = MovingHitPreviousPosition(moved, first.primitive, first.barycentrics, first.position);
            }
            else if ((moved.flags & kInstanceOcean) != 0u)
            {
                // The sea's waves move its points (docs/architecture.md §8.36).
                previousPosition = OceanHitPreviousPosition(moved, first.primitive, first.barycentrics, first.position);
#if AIR_PT_WATER
                // Both the refracted bed and the wave cover land as the sea advances.
                // Keep the bed's lobes in NRD but distinguish them from exposed sand.
                if ((f.flags & kFlagSeaResolve) != 0u && first.water && params.waterCamera == kInvalidIndex)
                {
                    if (f.waterMirror != 0u)
                    {
                        guideAlpha = -3.0f;
                    }
                    else
                    {
                        bool bed = WaterGuidesThrough(first);
                        guideAlpha = bed ? 0.5f : -1.0f - first.surfaceFoam;
                        sea = bed ? 3.0f : 2.0f;
                    }
                }
#endif
            }
        }
        float2 previousPixel = first.hit ? CameraProject(f.previousCamera, previousPosition, 1.0f, size)
                                         : CameraProject(f.previousCamera, direction, 0.0f, size);
        if (!first.hit)
        {
            previousPixel = CloudPreviousPixel(f, pixel, direction, size, previousPixel);
        }
        float priorZ = dot(previousPosition - f.previousCamera.position.xyz, f.previousCamera.forward.xyz);
        StoreMotion(g.motionVectors, pixel, f.motionDepth, previousPixel - firstPixel, first.hit ? priorZ - z : 0.0f,
                    moving, sea);
        diffuseAlbedo[pixel] = float4(lobeView ? float3(1.0f, 1.0f, 1.0f) : first.diffuseAlbedo, guideAlpha);
    }
}

#if AIR_PT_WATER_BRANCH
[numthreads(kWaterBranchGroupSize, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ByteAddressBuffer branches = ResourceDescriptorHeap[g.waterCamera];
    if (id.x >= branches.Load(kWaterBranchCountOffset))
    {
        return;
    }
    gWaterBranch = branches.Load<WaterBranch>(kWaterBranchesOffset + id.x * kWaterBranchSize);
    TracePixel(uint2(gWaterBranch.pixel & 0xFFFFu, (gWaterBranch.pixel >> 16) & 0x7FFFu));
}
#elif AIR_PT_COMPUTE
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
