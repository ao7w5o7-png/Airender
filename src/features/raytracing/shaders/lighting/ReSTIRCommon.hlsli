// Shared by the ReSTIR passes (ReSTIRDI.hlsli, ReSTIRGI.hlsli): their push constants, the
// integrator compiled with inline ray queries, each pixel's first surface rebuilt from its
// PrimaryHit (a Receiver, exactly as TracePath shades it), neighbour selection by geometry, and
// weighted reservoir sampling.
#ifndef AIR_PT_RESTIR_COMMON_HLSLI
#define AIR_PT_RESTIR_COMMON_HLSLI

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "ReSTIRShared.h"

// A shader with push constants of its own that hold the same fields declares `g` and defines this first
// (IndirectCommon.hlsli).
#ifndef AIR_PT_RESTIR_CONSTANTS_DECLARED
[[vk::push_constant]] ConstantBuffer<ReSTIRConstants> g : register(b0);
#endif

#include "air/renderer/shader/SceneAccess.hlsli"

HitInfo TraceClosest(float3 origin, float3 direction, uint bounce)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = 1e30f;
    AIR_RAYQUERY(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
    query.TraceRayInline(scene, AIR_PT_RAY_FLAGS, gSceneMask, ray);
    while (query.Proceed())
    {
        if (CandidateIsSolid(query.CandidateType(), query.CandidateInstanceID(),
                             ClusterHitPrimitive(query.CandidatePrimitiveIndex(), query.CandidateGeometryIndex()),
                             query.CandidateTriangleBarycentrics()))
        {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    HitInfo hit;
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hit.t = hit.hit ? query.CommittedRayT() : -1.0f;
    hit.instance = hit.hit ? query.CommittedInstanceID() : 0u;
    hit.primitive = hit.hit ? ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex()) : 0u;
    hit.barycentrics = hit.hit ? query.CommittedTriangleBarycentrics() : float2(0.0f, 0.0f);
    return ClosestWithSea(hit, origin, direction, 1e30f);
}

#include "air/renderer/shader/GrassRecord.hlsli"
#include "air/renderer/shader/Integrator.hlsli"
#include "air/renderer/shader/IntegratorFrame.hlsli"

AIR_CONST float kNormalThreshold = 0.5f;   // cosine between the normals of surfaces that share samples
AIR_CONST float kDistanceThreshold = 0.1f; // relative difference of their distances to the eye

FrameData LoadFrame()
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    return frames[g.frameSlot];
}

IntegratorParams MakeParams(FrameData f)
{
    IntegratorParams params = FrameIntegratorParams(f);
    params.pixelSpread = 0.0f; // ReSTIR reads the first surface as Trace stored it
    return params;
}

// What the air between the camera and a first surface lets through: the paths' own light there gets
// the same (AddAerialPerspective, which also adds the air's light).
float3 CameraAirTransmittance(FrameData f, float3 position)
{
    float3 toPoint = position - f.camera.position.xyz;
    float distance = length(toPoint);
    return AerialPerspective(f.sky, toPoint / max(distance, 1e-6f), distance).transmittance;
}

// Independent random streams per pixel, frame and use.
uint StreamSeed(uint2 pixel, uint frameIndex, uint stream)
{
    return Pcg(pixel.x + Pcg(pixel.y + Pcg(frameIndex + Pcg(stream + 0x52455354u))));
}

PrimaryHit LoadPrimaryHit(uint buffer, uint index)
{
    StructuredBuffer<PrimaryHit> hits = ResourceDescriptorHeap[buffer];
    return hits[index];
}

// The same for the indirect light's passes: no surface where Grass.Indirect adds it (kPrimaryHitCacheLit).
PrimaryHit LoadLitHit(uint buffer, uint index)
{
    PrimaryHit h = LoadPrimaryHit(buffer, index);
    h.instance = (h.flags & kPrimaryHitCacheLit) != 0u ? kInvalidIndex : h.instance;
    return h;
}

// Whether a surface (b) is close enough to another (a) in normal and distance to the same eye to
// share samples with it. Only a heuristic for variance: the MIS weights keep any reuse unbiased.
bool SimilarSurface(PrimaryHit a, PrimaryHit b, float expectedDistance)
{
    return b.instance != kInvalidIndex &&
           dot(DecodeNormal(a.normalAndRoughness), DecodeNormal(b.normalAndRoughness)) >= kNormalThreshold &&
           abs(b.distance - expectedDistance) <= kDistanceThreshold * expectedDistance;
}

// Whether a pixel's first surface is at least minRoughness rough (minMetalRoughness when it is metal, in
// between by its metallic factor).
bool RoughAtLeast(PrimaryHit h, float minRoughness, float minMetalRoughness)
{
    return DecodeRoughness(h.normalAndRoughness) >=
           lerp(minRoughness, minMetalRoughness, saturate(f16tof32(h.metallic)));
}

// --- The reconnection shift of the GI's reuse (ReSTIRGI.hlsli, IndirectReuse.hlsl) ---------------

AIR_CONST float kGiMinRoughness = 0.25f;      // perceptual roughness of a dielectric x1 or x2 for the shift
AIR_CONST float kGiMinMetalRoughness = 0.55f; // of a metal

// Whether a vertex is rough enough for the shift (a smoother one keeps its samples).
bool RoughEnough(float roughness, float metallic)
{
    return roughness >= lerp(kGiMinRoughness, kGiMinMetalRoughness, saturate(metallic));
}

// The shift's Jacobian between receivers a and b at x2 (its cosine towards each over the squared distance)
// may differ by this factor at most, either way (Ouyang et al. 2021).
AIR_CONST float kGiMaxJacobian = 10.0f;

// ReSTIRGI.hlsli's ShiftStable for an x2 given by its point and normal (n2): whether the shift moves a sample
// between receivers at a and b, x2 not so close to one of them that its geometry term there dwarfs the other's.
// Symmetric and fixed by the surfaces.
bool ShiftStableAt(float3 a, float3 b, float3 x2, float3 n2)
{
    float3 toA = a - x2;
    float3 toB = b - x2;
    float da2 = dot(toA, toA);
    float db2 = dot(toB, toB);
    float ga = max(dot(toA, n2), 0.0f) * rsqrt(max(da2, 1e-12f)) / max(da2, 1e-12f);
    float gb = max(dot(toB, n2), 0.0f) * rsqrt(max(db2, 1e-12f)) / max(db2, 1e-12f);
    return ga <= kGiMaxJacobian * gb && gb <= kGiMaxJacobian * ga;
}

// --- Receivers and light samples -----------------------------------------------------------------

// A pixel's first surface as TracePath shades it at bounce 0, rebuilt from its PrimaryHit and seen
// from `eye`.
struct Receiver
{
    bool valid;
    float3 position;
    float3 origin; // where its rays start, off the surface
    float3 ng;      // geometric normal, facing the eye
    Frame frame;    // around the shading normal the BSDF uses
    float3 ngLocal; // ng in that frame (EvaluateSurfaceBsdf)
    BsdfContext bsdf;
    float translucency; // a thin leaf's (Surface::translucency; not a raster blade's, whose colour holds the sky's light)
    bool plainWater; // its mirror image is Indirect.ReflectWater's, the lamps in it too (kPrimaryHitWater)
};

// The first surface's material as Trace stored it (PrimaryHit::redGreen, blueRoughness, metallic);
// its coat is the material's (LoadSurface).
BsdfMaterial DecodeMaterial(PrimaryHit h)
{
    BsdfMaterial m = (BsdfMaterial)0;
    m.baseColor = float3(f16tof32(h.redGreen), f16tof32(h.redGreen >> 16), f16tof32(h.blueRoughness));
    m.roughness = f16tof32(h.blueRoughness >> 16);
    m.metallic = f16tof32(h.metallic);
    m.specularCut = f16tof32(h.metallic >> 16);
    return m;
}

Receiver LoadReceiver(PrimaryHit h, float3 eye, IntegratorParams params)
{
    Receiver r = (Receiver)0;
    r.valid = false;
    if (h.instance == kInvalidIndex)
    {
        return r;
    }
    // The geometry from LoadSurface, the shading normal and the material as Trace stored them.
    // LoadSurface orients the normals against a ray, and gives a card's material on the side it meets: the stored
    // shading normal is on that side, as LoadSurface keeps it. The normals are then oriented towards the eye.
    Surface s = (Surface)0;
    if (IsGrassHit(h.instance))
    {
        // The raster grass is no scene instance: its point is its offset from the eye, its face the shading normal.
        s.position = eye + GrassHitOffset(h.primitive, h.barycentrics);
        s.geometricNormal = DecodeNormal(h.normalAndRoughness);
        s.material.coat = kCoatNone;
    }
    else
    {
        HitInfo hit;
        hit.hit = true;
        hit.t = h.distance;
        hit.instance = h.instance;
        hit.primitive = h.primitive;
        hit.barycentrics = h.barycentrics;
        s = LoadSurface(hit, -DecodeNormal(h.normalAndRoughness), params, kSurfaceGeometry);
    }
    float3 toEye = eye - s.position;
    if (dot(s.geometricNormal, toEye) < 0.0f)
    {
        s.geometricNormal = -s.geometricNormal;
    }
    s.shadingNormal = DecodeNormal(h.normalAndRoughness);
    if (dot(s.shadingNormal, s.geometricNormal) < 0.0f)
    {
        s.shadingNormal = -s.shadingNormal;
    }
    BsdfMaterial stored = DecodeMaterial(h);
    s.material.baseColor = stored.baseColor;
    s.material.roughness = stored.roughness;
    s.material.metallic = stored.metallic;
    s.material.specularCut = stored.specularCut;
    float3 wo = normalize(toEye);
    float3 ns = dot(s.shadingNormal, wo) > 0.0f ? s.shadingNormal : s.geometricNormal;
    r.valid = true;
    r.position = s.position;
    r.origin = OffsetRayOrigin(s.position, s.geometricNormal);
    r.ng = s.geometricNormal;
    r.frame = MakeFrame(ns);
    r.ngLocal = ToLocal(r.frame, r.ng);
    r.bsdf = PrepareBsdf(s.material, ToLocal(r.frame, wo));
    r.translucency = s.translucency;
    r.plainWater = (h.flags & kPrimaryHitWater) != 0u;
    return r;
}

// Draws the next spatial neighbour of `pixel`: uniform in the disc of spatialRadius (mirrored into the
// image), accepted when similar to the centre and at least minRoughness rough (minMetalRoughness when it is
// metal, in between by its metallic factor). Replaying the same `draw` state gives the same neighbours.
bool NextNeighbour(inout uint draw, uint2 pixel, PrimaryHit center, FrameData f, float minRoughness,
                   float minMetalRoughness, out uint neighbour)
{
    float radius = g.spatialRadius * sqrt(Rand(draw));
    float angle = kTwoPi * Rand(draw);
    int2 q = int2(pixel) + int2(round(radius * float2(cos(angle), sin(angle))));
    // Mirrored into the image at its edges, where draws outside left pixels with fewer neighbours, the noisiest.
    int2 last = int2(f.width, f.height) - 1;
    q = select(q < 0, -q, select(q > last, 2 * last - q, q));
    neighbour = 0u;
    if (any(q < 0) || any(q > last) || all(q == int2(pixel)))
    {
        return false;
    }
    neighbour = uint(q.y) * f.width + uint(q.x);
    PrimaryHit candidate = LoadPrimaryHit(g.primaryHits, neighbour);
    return SimilarSurface(center, candidate, center.distance) &&
           RoughAtLeast(candidate, minRoughness, minMetalRoughness);
}

#endif
