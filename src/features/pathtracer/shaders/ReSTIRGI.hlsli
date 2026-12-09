// ReSTIR GI: the indirect light at each pixel's first surface (every path with two or more bounces)
// resampled across pixels and frames (Ouyang et al. 2021), in the path-space form of ReSTIR PT (Lin
// et al. 2022) with the reconnection shift at the second vertex x2. PathTracer.Trace leaves that
// light out (kFlagReSTIRGI) and writes each pixel's initial reservoir: one of the two candidate
// paths its first sample found at x2 (NEE there, or the BSDF continuation with all it gathered),
// chosen by RIS (Integrator.hlsli, GiPath).
//
// A sample moves to another pixel by connecting that pixel's first surface x1 to the same x2 and
// keeping the rest of the path, which in area measure at x2 times solid angle at x2 is the
// identity. Its value there is evaluated in full: x1's BSDF towards x2, the geometry term, x2's BSDF
// between the new incoming and the kept outgoing direction, and the MIS weight between NEE and BSDF
// sampling at x2, whose BSDF pdf depends on the incoming direction. Only the radiance arriving at x2
// is reused as it is, and it does not depend on x1, so no Lambertian assumption is made and the reuse
// stays unbiased.
//   Temporal  generalized balance heuristic between the initial reservoir and last frame's at the
//             reprojected pixel, whose confidence is capped at maxConfidence: the GI history
//             (ReSTIRSettings::giMaxConfidence), shorter than DI's, as a sample kept for many frames is
//             correlated noise a denoiser keeps. Where last frame showed the surface only in a pixel next to
//             that one (another facet of geometry finer than a pixel), the pixel starts over, but is no
//             disocclusion (FindPreviousPixel).
//   Spatial   defensive pairwise MIS with neighbours (more of them at disocclusions); shades every
//             candidate by its resampling weight and keeps the chosen one as next frame's history.
// Visibility works as in ReSTIR DI: a reservoir only holds samples whose x2 its own surface sees
// (the initial one by construction), reused samples get this pixel's visibility in the target, and
// with kReSTIRUnbiased the MIS weights trace the other surfaces' visibility.
// Reconnecting is only worth it between rough vertices: through a near-mirror x1 or x2 the value of a
// moved path swings between nothing and a spike, which reuse turns into persistent fireflies. So the
// shift is defined only when x1 on both sides and x2 are rough enough (Lin et al. 2026 keep such a
// threshold at the vertex before the reconnection too): kGiMinRoughness for a dielectric, which
// reflects mostly through its diffuse lobe, kGiMinMetalRoughness for a metal, which reflects all of
// its light through the glossy lobe (in between by the metallic factor). Zorah's gilded carvings, metal at
// 0.5, shared their samples into a blotchy pattern that crawled as the camera moved, which the denoiser
// (DLSS Ray Reconstruction) kept as detail; with a sample of their own per frame it denoises them cleanly.
// Pixels with a smoother first surface keep their own sample, neighbours are chosen among rough pixels,
// and a sample with a smooth x2 stays where it was found, its MIS weight counting no other domain. Nor does
// a sample move between receivers whose geometry terms towards x2 differ more than tenfold (ShiftStable).
// The criteria depend on surfaces, not on random choices, so the reuse stays unbiased.
#ifndef AIR_PT_RESTIR_GI_HLSLI
#define AIR_PT_RESTIR_GI_HLSLI

#include "ReSTIRCommon.hlsli"

AIR_CONST float kGiMinRoughness = 0.25f;      // perceptual roughness of a dielectric x1 or x2 for the shift
AIR_CONST float kGiMinMetalRoughness = 0.55f; // of a metal

// Whether a vertex is rough enough for the shift (a smoother one keeps its samples).
bool RoughEnough(float roughness, float metallic)
{
    return roughness >= lerp(kGiMinRoughness, kGiMinMetalRoughness, saturate(metallic));
}

struct GiSample
{
    uint instance; // x2; kInvalidIndex: none
    uint primitive;
    float2 barycentrics;
    float3 direction;
    uint strategy;
    float3 radianceMis;
    float3 radianceFixed;
    float lightPdf;
    float W;
    float M;
};

GiSample UnpackGi(GiReservoir p)
{
    GiSample s;
    s.instance = p.instance;
    s.primitive = p.primitive;
    s.barycentrics = p.barycentrics;
    s.direction = p.direction;
    s.strategy = p.strategyAndConfidence & 1u;
    s.radianceMis = p.radianceMis;
    s.radianceFixed = p.radianceFixed;
    s.lightPdf = p.lightPdf;
    s.W = p.instance != kInvalidIndex ? p.weight : 0.0f;
    s.M = float((p.strategyAndConfidence >> 8) & 0xFFu);
    return s;
}

GiReservoir PackGi(GiSample s)
{
    GiReservoir p;
    p.instance = s.W > 0.0f ? s.instance : kInvalidIndex;
    p.primitive = s.primitive;
    p.barycentrics = s.barycentrics;
    p.direction = s.direction;
    p.lightPdf = s.lightPdf;
    p.radianceMis = s.radianceMis;
    p.weight = s.W;
    p.radianceFixed = s.radianceFixed;
    p.strategyAndConfidence = (s.strategy & 1u) | (min(uint(s.M + 0.5f), 255u) << 8);
    return p;
}

// x2 as the sample's path left it: its surface, normals on the side its outgoing direction leaves.
struct SecondaryVertex
{
    float3 position;
    float3 ng;
    float3 ns;
    BsdfMaterial material;
};

SecondaryVertex LoadSecondaryVertex(GiSample x, IntegratorParams params)
{
    HitInfo hit;
    hit.hit = true;
    hit.t = 0.0f;
    hit.instance = x.instance;
    hit.primitive = x.primitive;
    hit.barycentrics = x.barycentrics;
    // LoadSurface orients the normals against a ray; the path's side is the one it leaves from.
    Surface s = LoadSurface(hit, float3(0.0f, 0.0f, 0.0f), params, kSurfaceCoarse);
    if (dot(s.geometricNormal, x.direction) < 0.0f)
    {
        s.geometricNormal = -s.geometricNormal;
        s.shadingNormal = -s.shadingNormal;
    }
    SecondaryVertex v;
    v.position = s.position;
    v.ng = s.geometricNormal;
    v.ns = s.shadingNormal;
    v.material = s.material;
    return v;
}

// A sample's integrand at receiver r without the visibility between them (area measure at x2,
// solid angle at x2), and the segment r -> x2.
struct GiPoint
{
    float3 contribution;
    float3 diffuse; // the part of it the receiver's diffuse base reflects
    float3 wi; // from r towards x2
    float dist;
};

GiPoint EvaluateGi(Receiver r, SecondaryVertex v, GiSample x)
{
    GiPoint p;
    p.contribution = float3(0.0f, 0.0f, 0.0f);
    p.diffuse = float3(0.0f, 0.0f, 0.0f);
    p.wi = float3(0.0f, 0.0f, 1.0f);
    p.dist = 0.0f;
    float3 toX2 = v.position - r.origin;
    float dist2 = dot(toX2, toX2);
    if (!(dist2 > 0.0f))
    {
        return p;
    }
    p.dist = sqrt(dist2);
    p.wi = toX2 / p.dist;
    float3 wo2 = -p.wi; // at x2, towards r
    float cos2 = dot(wo2, v.ng);
    if (dot(p.wi, r.ng) <= 0.0f || !(cos2 > 0.0f))
    {
        return p; // x2 below r's horizon, or r on the other side of x2 than the path
    }
    BsdfEval e1 = EvaluateSurfaceBsdf(r.bsdf, r.ngLocal, ToLocal(r.frame, p.wi));
    // x2's shading frame as TracePath builds it for this incoming direction.
    float3 ns2 = dot(v.ns, wo2) > 0.0f ? v.ns : v.ng;
    Frame frame2 = MakeFrame(ns2);
    BsdfEval e2 = EvaluateSurfaceBsdf(v.material, ToLocal(frame2, wo2), ToLocal(frame2, v.ng), ToLocal(frame2, x.direction));
    float mis = 1.0f;
    if (x.strategy == 0u)
    {
        mis = PowerHeuristic(x.lightPdf, e2.pdf);
    }
    else if (x.lightPdf > 0.0f)
    {
        mis = PowerHeuristic(e2.pdf, x.lightPdf);
    }
    float3 arriving = (cos2 / dist2) * e2.fCos * (x.radianceMis * mis + x.radianceFixed);
    p.contribution = e1.fCos * arriving;
    p.diffuse = e1.fCosDiffuse * arriving;
    return p;
}

// Whether the shift can move a sample to other pixels: x2 must be rough enough.
bool Shifts(SecondaryVertex v)
{
    return RoughEnough(v.material.roughness, v.material.metallic);
}

// The shift's Jacobian between receivers a and b at x2 (its cosine towards each over the squared distance)
// may differ by this factor at most, either way (Ouyang et al. 2021).
AIR_CONST float kGiMaxJacobian = 10.0f;

// Whether the shift moves a sample between receivers at a and b: x2 is not so close to one of them that its
// geometry term there dwarfs the other's. In a corner (a stair's riser meeting its tread) x2 can lie
// millimetres from one receiver and centimetres from the other; the balance heuristic keeps such a move
// unbiased, but up to the history's confidence times the other's value, a spike a moving camera kept for
// frames, which the denoiser then held as a bright dot. Symmetric and fixed by the surfaces, as Shifts.
bool ShiftStable(float3 a, float3 b, SecondaryVertex v)
{
    float3 toA = a - v.position;
    float3 toB = b - v.position;
    float da2 = dot(toA, toA);
    float db2 = dot(toB, toB);
    float ga = max(dot(toA, v.ng), 0.0f) * rsqrt(max(da2, 1e-12f)) / max(da2, 1e-12f);
    float gb = max(dot(toB, v.ng), 0.0f) * rsqrt(max(db2, 1e-12f)) / max(db2, 1e-12f);
    return ga <= kGiMaxJacobian * gb && gb <= kGiMaxJacobian * ga;
}

bool RoughPrimaryHit(PrimaryHit h)
{
    return RoughEnough(DecodeRoughness(h.normalAndRoughness), f16tof32(h.metallic));
}

// Whether r sees x2 (the shadow ray stops just off x2's surface).
bool VisibleGi(Receiver r, SecondaryVertex v)
{
    float3 target = OffsetRayOrigin(v.position, v.ng);
    float3 toTarget = target - r.origin;
    float dist = length(toTarget);
    return dist > 0.0f && TraceVisible(r.origin, toTarget / dist, dist);
}

// p̂ of another surface's reservoirs at x: zero where that surface does not see x2 when
// traceVisibility, else assumed visible.
float DomainTargetGi(Receiver r, SecondaryVertex v, GiSample x, bool traceVisibility)
{
    float target = Luminance(EvaluateGi(r, v, x).contribution);
    if (traceVisibility && target > 0.0f && !VisibleGi(r, v))
    {
        target = 0.0f;
    }
    return target;
}

// Weighted reservoir sampling over inputs identified by an index (samples are too large to copy
// along): keeps one with probability w / sum(w).
struct GiChoice
{
    float targetPdf; // p̂ at this pixel of the chosen input
    float weightSum;
    uint source; // reservoir index the chosen input came from
    bool chosen;
};

GiChoice MakeGiChoice()
{
    GiChoice c;
    c.targetPdf = 0.0f;
    c.weightSum = 0.0f;
    c.source = 0u;
    c.chosen = false;
    return c;
}

void StreamGi(inout GiChoice c, float targetPdf, float w, uint source, inout uint seed)
{
    if (!(w > 0.0f)) // also rejects NaN
    {
        return;
    }
    c.weightSum += w;
    if (Rand(seed) * c.weightSum < w)
    {
        c.targetPdf = targetPdf;
        c.source = source;
        c.chosen = true;
    }
}

// The chosen input with W = sum(w) / p̂.
GiSample FinishGi(GiChoice c, GiSample chosen, float confidence)
{
    GiSample r = chosen;
    r.W = c.chosen && c.targetPdf > 0.0f ? c.weightSum / c.targetPdf : 0.0f;
    r.M = confidence;
    return r;
}

// What the temporal pass finds of a pixel's surface in last frame's image (FindPreviousPixel).
AIR_CONST uint kPreviousNone = 0u;   // nothing similar around where the camera saw it: a disocclusion
AIR_CONST uint kPreviousSame = 1u;   // the pixel last frame's camera saw it in: its history is reused
AIR_CONST uint kPreviousNearby = 2u; // only a pixel next to that one: seen before, but no history to reuse

// Around the reprojected pixel, the pixels FindPreviousPixel looks at when that one does not match.
static const int2 kPreviousAround[8] = {int2(1, 0),  int2(-1, 0), int2(0, 1),  int2(0, -1),
                                        int2(1, 1),  int2(-1, 1), int2(1, -1), int2(-1, -1)};

// Last frame's pixel whose first surface continues this pixel's (`hit`, at `position`), both rough enough to
// shift: the pixel last frame's camera saw the point in when its surface there is similar (SimilarSurface);
// else whether a pixel around it is. Surfaces finer than a pixel (Zorah's carvings, foliage) put another
// facet into that pixel every frame as the camera's jitter moves, often one whose normal turns away more than
// SimilarSurface allows. Such a pixel is no disocclusion: it starts over with a fresh sample (kGiSeenBefore),
// but takes the spatial pass's spatialSamples neighbours, not disocclusionSamples. Counted as disoccluded, a
// seventh of Zorah's rough pixels in a still view took 8 neighbours, scattered so that nearly every wave of
// the spatial pass waited for them: 6.1 of its 23.9 ms at 2576 x 1683 (Performance; 3.6 ms with this). Reusing
// the history found around it instead left the raw frames as noisy as this, but flickered 4 - 11% more under
// DLSS Ray Reconstruction: another facet's sample kept for frames is correlated noise the denoiser holds.
uint FindPreviousPixel(PrimaryHit hit, float3 position, FrameData f, out uint previousIndex,
                       out PrimaryHit previousHit)
{
    float2 size = float2(float(f.width), float(f.height));
    int2 centre = int2(floor(CameraProject(f.previousCamera, position, 1.0f, size)));
    float expectedDistance = length(position - f.previousCamera.position.xyz);
    int2 last = int2(f.width, f.height) - 1;
    previousIndex = 0u;
    previousHit = (PrimaryHit)0;
    previousHit.instance = kInvalidIndex;
    if (all(centre >= 0) && all(centre <= last))
    {
        previousIndex = uint(centre.y) * f.width + uint(centre.x);
        previousHit = LoadPrimaryHit(g.previousPrimaryHits, previousIndex);
        if (SimilarSurface(hit, previousHit, expectedDistance) && RoughPrimaryHit(previousHit))
        {
            return kPreviousSame;
        }
    }
    for (uint i = 0u; i < 8u; ++i)
    {
        int2 q = centre + kPreviousAround[i];
        if (all(q >= 0) && all(q <= last))
        {
            PrimaryHit around = LoadPrimaryHit(g.previousPrimaryHits, uint(q.y) * f.width + uint(q.x));
            if (SimilarSurface(hit, around, expectedDistance) && RoughPrimaryHit(around))
            {
                return kPreviousNearby;
            }
        }
    }
    return kPreviousNone;
}

// --- Passes --------------------------------------------------------------------------------------

void GiTemporalPass(uint2 pixel)
{
    FrameData f = LoadFrame();
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    uint index = pixel.y * f.width + pixel.x;
    StructuredBuffer<GiReservoir> initial = ResourceDescriptorHeap[g.input];
    RWStructuredBuffer<GiReservoir> output = ResourceDescriptorHeap[g.output];
    GiSample canonical = UnpackGi(initial[index]);
    PrimaryHit hit = LoadPrimaryHit(g.primaryHits, index);
    if (hit.instance == kInvalidIndex || (g.flags & kReSTIRTemporal) == 0u)
    {
        output[index] = PackGi(canonical);
        return;
    }
    IntegratorParams params = MakeParams(f);
    Receiver r = LoadReceiver(hit, f.camera.position.xyz, params);
    // The pixel last frame's camera saw this surface in (FindPreviousPixel), both rough enough to shift.
    float3 previousEye = f.previousCamera.position.xyz;
    uint previousIndex;
    PrimaryHit previousHit;
    uint found = RoughPrimaryHit(hit) ? FindPreviousPixel(hit, r.position, f, previousIndex, previousHit)
                                      : kPreviousNone;
    if (found != kPreviousSame)
    {
        GiReservoir fresh = PackGi(canonical);
        if (found == kPreviousNearby)
        {
            fresh.strategyAndConfidence |= kGiSeenBefore;
        }
        output[index] = fresh;
        return;
    }
    Receiver rt = LoadReceiver(previousHit, previousEye, params);
    StructuredBuffer<GiReservoir> previous = ResourceDescriptorHeap[g.previous];
    GiSample t = UnpackGi(previous[previousIndex]);
    t.M = min(t.M, g.maxConfidence);
    // x2 on an instance gone from the scene (hidden: a world's slot given back, or dropped; docs/architecture.md §8.29)
    // goes with it, before the slot may hold another instance, however long the sample would have lived on.
    if (t.W > 0.0f && (LoadInstance(t.instance).flags & kInstanceHidden) != 0u)
    {
        t.W = 0.0f;
    }
    bool unbiased = (g.flags & kReSTIRUnbiased) != 0u;
    uint seed = StreamSeed(pixel, f.frameIndex, 5u);
    GiChoice c = MakeGiChoice();
    // Generalized balance heuristic between this pixel's domain and last frame's. The initial
    // sample's x2 was found by a ray from this surface, so it is visible.
    if (canonical.W > 0.0f)
    {
        SecondaryVertex v = LoadSecondaryVertex(canonical, params);
        float pc = Luminance(EvaluateGi(r, v, canonical).contribution);
        float pt = Shifts(v) && ShiftStable(r.origin, rt.origin, v) ? DomainTargetGi(rt, v, canonical, unbiased) : 0.0f;
        float m = canonical.M * pc / (canonical.M * pc + t.M * pt);
        StreamGi(c, pc, m * pc * canonical.W, 0u, seed);
    }
    SecondaryVertex vt = (SecondaryVertex)0;
    if (t.W > 0.0f)
    {
        vt = LoadSecondaryVertex(t, params);
    }
    if (t.W > 0.0f && Shifts(vt) && ShiftStable(r.origin, rt.origin, vt))
    {
        SecondaryVertex v = vt;
        float pc = Luminance(EvaluateGi(r, v, t).contribution);
        float pt = Luminance(EvaluateGi(rt, v, t).contribution); // its surface sees it: W would be 0 otherwise
        float m = t.M * pt / (canonical.M * pc + t.M * pt);
        StreamGi(c, pc, m * pc * t.W, 1u, seed);
    }
    GiSample chosen = canonical; // (HLSL has no conditional operator on structs)
    if (c.source == 1u)
    {
        chosen = t;
    }
    GiSample result = FinishGi(c, chosen, canonical.M + t.M);
    // Last frame's sample needs a ray from here (visibility reuse); its x2 is vt (FinishGi keeps the point).
    if (result.W > 0.0f && c.source == 1u && !VisibleGi(r, vt))
    {
        result.W = 0.0f;
    }
    output[index] = PackGi(result);
}

void GiSpatialPass(uint2 pixel)
{
    FrameData f = LoadFrame();
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    uint index = pixel.y * f.width + pixel.x;
    StructuredBuffer<GiReservoir> temporal = ResourceDescriptorHeap[g.input];
    RWStructuredBuffer<GiReservoir> history = ResourceDescriptorHeap[g.output];
    GiReservoir packed = temporal[index];
    GiSample canonical = UnpackGi(packed);
    PrimaryHit hit = LoadPrimaryHit(g.primaryHits, index);
    if (hit.instance == kInvalidIndex)
    {
        history[index] = PackGi(canonical);
        return;
    }
    IntegratorParams params = MakeParams(f);
    float3 eye = f.camera.position.xyz;
    Receiver r = LoadReceiver(hit, eye, params);
    bool unbiased = (g.flags & kReSTIRUnbiased) != 0u;

    // Neighbours and the sum of their confidences (the MIS weights need it before any of them). A pixel without
    // history takes more of them where its surface was not on screen (FindPreviousPixel).
    bool disoccluded = canonical.M <= 1.0f && (packed.strategyAndConfidence & kGiSeenBefore) == 0u;
    uint draws = min(disoccluded ? g.disocclusionSamples : g.spatialSamples, kReSTIRMaxSpatialSamples);
    if (!RoughPrimaryHit(hit))
    {
        draws = 0u; // a smooth first surface keeps its own sample
    }
    uint firstDraw = StreamSeed(pixel, f.frameIndex, 6u);
    uint draw = firstDraw;
    float neighbourConfidence = 0.0f;
    for (uint i = 0u; i < draws; ++i)
    {
        uint neighbour;
        if (NextNeighbour(draw, pixel, hit, f, kGiMinRoughness, kGiMinMetalRoughness, neighbour))
        {
            neighbourConfidence += UnpackGi(temporal[neighbour]).M;
        }
    }

    // Defensive pairwise MIS with this pixel's visibility in the target, and shading by every
    // candidate's resampling weight, as in ReSTIR DI's spatial pass.
    float cc = canonical.M;
    float total = cc + neighbourConfidence;
    SecondaryVertex vc = (SecondaryVertex)0;
    GiPoint canonicalPoint = (GiPoint)0;
    float pc = 0.0f;
    if (canonical.W > 0.0f) // its x2 is visible from here: zeroed otherwise
    {
        vc = LoadSecondaryVertex(canonical, params);
        canonicalPoint = EvaluateGi(r, vc, canonical);
        pc = Luminance(canonicalPoint.contribution);
    }
    bool canonicalShifts = Shifts(vc);
    float canonicalMis = cc / total;
    float3 indirect = float3(0.0f, 0.0f, 0.0f);
    float3 indirectDiffuse = float3(0.0f, 0.0f, 0.0f);
    uint seed = StreamSeed(pixel, f.frameIndex, 7u);
    GiChoice c = MakeGiChoice();
    draw = firstDraw;
    for (uint j = 0u; j < draws; ++j)
    {
        uint neighbour;
        if (!NextNeighbour(draw, pixel, hit, f, kGiMinRoughness, kGiMinMetalRoughness, neighbour))
        {
            continue;
        }
        Receiver rn = LoadReceiver(LoadPrimaryHit(g.primaryHits, neighbour), eye, params);
        GiSample n = UnpackGi(temporal[neighbour]);
        if (pc > 0.0f)
        {
            float pn = canonicalShifts && ShiftStable(r.origin, rn.origin, vc) ? DomainTargetGi(rn, vc, canonical, unbiased)
                                                                               : 0.0f;
            canonicalMis += (n.M / total) * cc * pc / (neighbourConfidence * pn + cc * pc);
        }
        if (n.W > 0.0f)
        {
            SecondaryVertex v = LoadSecondaryVertex(n, params);
            if (!Shifts(v) || !ShiftStable(r.origin, rn.origin, v))
            {
                continue;
            }
            GiPoint here = EvaluateGi(r, v, n);
            float pq = Luminance(here.contribution);
            if (pq > 0.0f && VisibleGi(r, v))
            {
                float pn = Luminance(EvaluateGi(rn, v, n).contribution); // its surface sees x2: W would be 0 otherwise
                float m = (neighbourConfidence / total) * n.M * pn / (neighbourConfidence * pn + cc * pq);
                StreamGi(c, pq, m * pq * n.W, neighbour, seed);
                indirect += here.contribution * (m * n.W);
                indirectDiffuse += here.diffuse * (m * n.W);
            }
        }
    }
    if (pc > 0.0f)
    {
        StreamGi(c, pc, canonicalMis * pc * canonical.W, index, seed);
        indirect += canonicalPoint.contribution * (canonicalMis * canonical.W);
        indirectDiffuse += canonicalPoint.diffuse * (canonicalMis * canonical.W);
    }
    GiSample chosen = canonical;
    if (c.chosen && c.source != index)
    {
        chosen = UnpackGi(temporal[c.source]);
    }
    GiSample result = FinishGi(c, chosen, total);
    if ((g.flags & kReSTIRShade) != 0u && any(indirect > 0.0f) && all(isfinite(indirect)))
    {
        RWTexture2D<float4> accumulation = ResourceDescriptorHeap[g.accumulation];
        float3 air = CameraAirTransmittance(f, r.position);
        // FrameData::fireflyClamp, as the paths' indirect light.
        float luminance = Luminance(indirect * air) * f.exposure;
        if (f.fireflyClamp > 0.0f && luminance > f.fireflyClamp)
        {
            float keep = f.fireflyClamp / luminance;
            indirect *= keep;
            indirectDiffuse *= keep;
        }
        accumulation[pixel] += float4(indirect * air * float(f.samplesPerPixel), 0.0f);
        if ((g.flags & kReSTIRSignals) != 0u)
        {
            RWTexture2D<float4> diffuseSignal = ResourceDescriptorHeap[g.diffuseSignal];
            RWTexture2D<float4> specularSignal = ResourceDescriptorHeap[g.specularSignal];
            diffuseSignal[pixel] += float4(indirectDiffuse * air * f.exposure, 0.0f);
            specularSignal[pixel] += float4((indirect - indirectDiffuse) * air * f.exposure, 0.0f);
        }
    }
    history[index] = PackGi(result);
}

#endif
