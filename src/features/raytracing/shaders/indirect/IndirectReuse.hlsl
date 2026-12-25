// The hybrid's GI resampled across frames and pixels (HybridIndirectSettings::reuse, docs/architecture.md §8.35):
// ReSTIR GI (Ouyang et al. 2021; the kernel's is §8.8's) on the samples IndirectGiSamples.hlsl wrote at its traced
// pixels (IndirectReservoir: the GI ray's point x2, x2's normal, the light the hit shading found leaving x2 towards the
// pixel's surface, W per unit area at x2). A sample moves to another surface by connecting that surface to the same x2,
// which in area measure needs no Jacobian; x2's light is taken to leave it alike towards every surface that sees it (a
// Lambertian x2: the sample of an x2 too smooth for that, kReservoirFixed, moves only between frames, to the same
// surface's point a pixel's footprint away). The GI's integrand at a surface is its lobe's BSDF towards x2 (the diffuse
// lobe below IndirectFrame::maxRoughness, the whole BSDF above, as the GI draws its rays) times x2's cosine over the
// squared distance times x2's light; the target its luminance. One thread per pixel, in blocks of 8 x 8 moved by a
// random offset every frame (no block's edge stays put). At half the resolution (HybridIndirectSettings::reuseHalf,
// IndirectFrame::rate 4) a thread is a texel of the GI's traced image, whose surface is the pixel the GI traced there
// this frame (one of its 2 x 2, in turn), and Indirect.Resolve (IndirectResolve.hlsl) shades every pixel
// from the final reservoirs; at rate 1 a thread is a pixel, shaded here:
//   Temporal  the pixel's own sample (the reuse runs at rate 1 only) and the previous frame's final reservoir
//             in the pixel the surface was seen in (through the motion vectors; else the nearest of its neighbours that
//             saw it), whose surface the history kept (IndirectHistory: its point, normals, distance from the eye, as
//             SimilarSurface tests them), its confidence capped at IndirectFrame::reuseHistory. The generalized balance
//             heuristic between the two surfaces, as §8.8's temporal pass weighs them: the own sample's target at the
//             previous surface needs a visibility ray, the previous sample is moved here with one where it is chosen (a
//             reservoir holds only samples its own surface sees). The jittered camera puts another point of the pixel's
//             surface (another surface, far away) under it every frame: confidence weights alone lost the light only
//             this frame's point sees, over 11% in a twentieth of sponza's 16 x 16 blocks (its far arcades).
//   Spatial   IndirectFrame::reuseRounds rounds in which the block's pixels meet in pairs (a random XOR mask of their
//             places in the block a round) and trade their reservoirs through group shared memory. Each pixel traces
//             one ray, its partner's sample's visibility, which the partner's MIS weight needs too: the generalized
//             balance heuristic between the two surfaces then has the visibility in both targets and the reuse stays
//             unbiased. Partners trade only where their surfaces are alike (normals, distances), both rough enough for
//             the shift (RoughEnough; a smooth surface's diffuse lobe always is) and x2's geometry terms towards them
//             close (ShiftStableAt).
//   Visibility (IndirectFrame::reuseVisibility) the tests above as rays (kIndirectReuseVisibilityRays), or marched over
//             the frame's depth (ScreenVisible): the temporal ones always then, the spatial partner's sample with a ray
//             (kIndirectReuseVisibilityPartner) or on the screen too (kIndirectReuseVisibilityScreen). The rays took 2.4
//             of terrain_forest's 2.83 ms.
//   Shading   the last round's two candidates by their resampling weights (the chosen one's expectation), demodulated
//             per lobe and exposed as IndirectGi.hlsli writes its light (a: the chosen sample's distance), the firefly
//             clamp on the sum (FrameData::fireflyClamp, none while accumulating, where the reuse stays unbiased).
//   IndirectReuseConstants: initial the GI's samples, previous the previous frame's final reservoirs (with
//   kIndirectReuseHistory), history this frame's (all at the traced size), diffuse / specular the GI's light at the
//   render size (rate 1 only).

#include "air/renderer/shader/SceneShared.h"
#include "HybridIndirectShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "lighting/ReSTIRShared.h"

[[vk::push_constant]] ConstantBuffer<IndirectReuseConstants> g : register(b0);
#define AIR_PT_INDIRECT_CONSTANTS_DECLARED 1

#include "IndirectCommon.hlsli"
#include "IndirectMotion.hlsli"
#include "IndirectReuse.hlsli"
#include "air/renderer/shader/ScreenMarch.hlsli"

static const uint kBlock = 8u;
// Samples of a visibility test's march over the screen.
static const uint kVisibilitySteps = 8u;
static const uint kBlockPixels = kBlock * kBlock;

// Where the previous frame's reservoir of a surface is looked for: the pixel it was seen in, then its neighbours.
static const int2 kPreviousOrder[9] = {int2(0, 0),  int2(1, 0),  int2(-1, 0), int2(0, 1),  int2(0, -1),
                                       int2(1, 1),  int2(-1, 1), int2(1, -1), int2(-1, -1)};

// A pixel's surface and reservoir, for its partner of a round: the surface's ray origin and its distance from the eye
// (0: it trades nothing), its shading normal; the sample (x2, W), x2's normal, its light, M and flags, and its target
// at the pixel's surface; then the partner's sample's target there, with its visibility.
groupshared float4 gsSurface[kBlockPixels];
groupshared uint gsSurfaceNormal[kBlockPixels];
groupshared float4 gsSample[kBlockPixels];
groupshared uint4 gsSampleRest[kBlockPixels];
groupshared float gsAcross[kBlockPixels];
groupshared float2 gsLight[kBlockPixels]; // the outlier filter's sums, one per wave

// Whether a surface sees a sample's x2 (the sky's point: whether its ray leaves the scene).
bool VisibleFrom(Receiver r, IndirectSample y)
{
    float3 target = OffsetRayOrigin(y.position, y.normal);
    float3 toTarget = target - r.origin;
    float dist = length(toTarget);
    return dist > 0.0f && TraceVisible(r.origin, toTarget / dist, dist);
}

// Whether the frame's depth shows nothing between a point in front of the camera and a sample's x2: the segment
// towards x2 on screen (to 0.9 of the way, so that x2's own surface does not hide it; clipped to the image, the near
// plane and IndirectFrame::reach), sampled densest near the point (an occluder one surface has and a surface alike
// beside it has not lies close to them), a sample within IndirectFrame::thickness behind the depth there hidden;
// farther behind, the depth cannot tell (seen), as the reflections' march (ScreenMarch.hlsli).
bool ScreenVisible(FrameData f, IndirectFrame q, float3 origin, IndirectSample y, float jitter)
{
    Texture2D<float> depth = ResourceDescriptorHeap[g.viewDepth];
    ScreenCamera camera;
    camera.position = f.camera.position;
    camera.forward = f.camera.forward;
    camera.right = f.camera.right;
    camera.up = f.camera.up;
    float2 size = float2(f.width, f.height);
    float3 toX2 = y.position - origin;
    float dist = length(toX2);
    if (!(dist > 0.0f))
    {
        return true;
    }
    float3 direction = toX2 / dist;
    float3 p0 = ScreenProject(camera, origin, size);
    if (!(p0.z > 0.0f))
    {
        return true;
    }
    float tEnd = 0.9f * dist;
    float dz = dot(direction, camera.forward.xyz);
    const float kNear = 0.01f;
    if (dz < 0.0f)
    {
        tEnd = min(tEnd, (p0.z - kNear) / -dz);
    }
    float3 p1 = ScreenProject(camera, origin + direction * tEnd, size);
    float2 delta = p1.xy - p0.xy;
    float s1 = 1.0f;
    float span = length(delta);
    float reachPixels = q.reach * size.x;
    if (span > reachPixels)
    {
        s1 = reachPixels / span;
    }
    float2 dInv = 1.0f / select(abs(delta) > 1e-6f, delta, 1e-6f);
    float2 tExit = max(-p0.xy * dInv, (size - p0.xy) * dInv);
    s1 = min(s1, min(tExit.x, tExit.y));
    uint2 start = uint2(clamp(p0.xy, 0.0f, size - 1.0f));
    float invZ0 = 1.0f / p0.z;
    float invZ1 = 1.0f / p1.z;
    for (uint i = 1u; i <= kVisibilitySteps && s1 > 0.0f; ++i)
    {
        float u = (float(i) - 1.0f + jitter) / float(kVisibilitySteps);
        float s = s1 * u * u;
        uint2 texel = uint2(clamp(p0.xy + delta * s, 0.0f, size - 1.0f));
        if (all(texel == start))
        {
            continue;
        }
        float rayZ = 1.0f / lerp(invZ0, invZ1, s);
        float sceneZ = depth.Load(int3(texel, 0));
        if (sceneZ > 0.0f && sceneZ < kIndirectSkyDepth && rayZ > sceneZ && rayZ - sceneZ < q.thickness * sceneZ)
        {
            return false;
        }
    }
    return true;
}

// The previous frame's surface of a reservoir (IndirectHistory): its point and geometric normal as kept, the shading
// normal its BSDF used as the receiver word keeps it, and this frame's surface's material (`r`): the target of the
// temporal MIS weights for the previous frame's domain. Its support is that domain's (the hemisphere the normals leave,
// a lobe that reflects: the history keeps no surface whose lobe reflects nothing), its value close.
Receiver PreviousSurface(FrameData f, IndirectFrame q, IndirectHistory e, Receiver r)
{
    Receiver p = (Receiver)0;
    p.valid = true;
    p.position = e.receiverPosition + q.originShift;
    p.ng = IndirectUnpackUnit(e.receiverNormal);
    p.origin = OffsetRayOrigin(p.position, p.ng);
    float3 wo = normalize(f.previousCamera.position.xyz - p.position);
    float3 ns = IndirectReceiverNormal(e.reservoir.receiver);
    p.frame = MakeFrame(dot(ns, wo) > 0.0f ? ns : p.ng);
    p.ngLocal = ToLocal(p.frame, p.ng);
    p.bsdf = PrepareBsdf(r.bsdf.material, ToLocal(p.frame, wo));
    return p;
}

// The previous frame's final reservoir of the surface at `pixel` and that surface (none without one: M 0): its light at
// this frame's exposure, its point relative to this frame's render origin, its confidence capped. The reservoirs are
// the traced texels' (IndirectFrame::rate 1 or 4): the texel whose block held the pixel the surface was seen in, then
// its neighbours. Its surface's GI must
// have drawn as this one's does (wholeBsdf): both domains' targets take this surface's lobe.
IndirectSample PreviousSample(FrameData f, IndirectFrame q, uint2 pixel, Receiver r, bool wholeBsdf,
                              out Receiver surface)
{
    IndirectSample none = EmptyIndirectSample(0u);
    surface = (Receiver)0;
    if ((q.flags & kIndirectReuseHistory) == 0u || !r.valid)
    {
        return none;
    }
    float2 size = float2(f.width, f.height);
    float2 previous;
    float expected = length(r.position - f.previousCamera.position.xyz);
    if (g.motionVectors != kInvalidIndex)
    {
        float4 guide = IndirectMotionGuide(g.motionVectors, pixel, f.motionDepth);
        previous = float2(pixel) + 0.5f + guide.xy;
        if (guide.w > 0.0f)
        {
            // A tracked subject can stay at the same distance while the camera travels.
            float z = dot(r.position - f.camera.position.xyz, f.camera.forward.xyz);
            expected = IndirectPreviousPoint(f.previousCamera, size, float2(pixel) + 0.5f + f.jitter, z, guide).w;
            if (!(expected > 0.0f))
            {
                return none;
            }
        }
    }
    else
    {
        previous = CameraProject(f.previousCamera, r.position, 1.0f, size);
    }
    int2 centre = int2(floor(previous));
    if (q.rate == 4u)
    {
        centre = int2(floor(previous * 0.5f));
    }
    StructuredBuffer<IndirectHistory> reservoirs = ResourceDescriptorHeap[g.previous];
    int2 last = int2(q.traceWidth, q.traceHeight) - 1;
    for (uint i = 0u; i < 9u; ++i)
    {
        int2 at = centre + kPreviousOrder[i];
        if (any(at < 0) || any(at > last))
        {
            continue;
        }
        IndirectHistory e = reservoirs[uint(at.y) * q.traceWidth + uint(at.x)];
        uint receiver = e.reservoir.receiver;
        if (receiver != 0u && abs(IndirectReceiverDistance(receiver) - expected) <= kDistanceThreshold * expected &&
            dot(IndirectReceiverNormal(receiver), r.frame.n) >= kNormalThreshold &&
            IndirectReceiverWholeBsdf(receiver) == wholeBsdf)
        {
            IndirectSample s = UnpackIndirectSample(e.reservoir);
            s.position += q.originShift;
            s.radiance *= q.historyScale;
            s.M = min(s.M, q.reuseHistory);
            surface = PreviousSurface(f, q, e, r);
            return s;
        }
    }
    return none;
}

// A round's pairing: the XOR mask of the pixels' places in the block, (x, y) = (mask & 7, mask >> 3), never 0.
uint RoundMask(uint2 group, uint frame, uint turn)
{
    uint h = Pcg(group.x * 0x8DA6B343u ^ group.y * 0xD8163841u ^ Pcg(frame * 5u + turn));
    return 1u + h % (kBlockPixels - 1u);
}

[numthreads(8, 8, 1)]
void Main(uint2 group : SV_GroupID, uint2 thread : SV_GroupThreadID)
{
    FrameData f = LoadFrame();
    IndirectFrame q = LoadIndirectFrame();
    SetIndirectRayFlags(q.flags);
    // The blocks' offset this frame.
    uint offsetHash = Pcg(f.frameIndex ^ 0x52555345u);
    int2 offset = int2(offsetHash & 7u, (offsetHash >> 3) & 7u);
    int2 at = int2(group * kBlock + thread) - offset;
    bool inside = all(at >= 0) && at.x < int(q.traceWidth) && at.y < int(q.traceHeight);
    uint2 texel = uint2(max(at, int2(0, 0)));
    uint index = texel.y * q.traceWidth + texel.x; // the reservoirs'
    uint2 pixel = TracedPixel(texel, q.rate, f.frameIndex, f.width, f.height);
    uint place = thread.y * kBlock + thread.x;

    IntegratorParams params = MakeParams(f);
    PrimaryHit h = (PrimaryHit)0;
    h.instance = kInvalidIndex;
    if (inside)
    {
        h = LoadLitHit(g.primaryHits, pixel.y * f.width + pixel.x);
    }
    Receiver r = LoadReceiver(h, f.camera.position.xyz, params);
    float3 normal = DecodeNormal(h.normalAndRoughness);
    float roughness = r.bsdf.material.roughness;
    bool wholeBsdf = roughness >= q.maxRoughness && (q.flags & kIndirectRoughCache) == 0u;
    bool trades = r.valid && (!wholeBsdf || RoughEnough(roughness, r.bsdf.material.metallic));

    // Temporal: the pixel's own sample and the previous frame's reservoir of its surface.
    IndirectSample reservoir = EmptyIndirectSample(0u);
    ReusePoint here = (ReusePoint)0; // the reservoir's sample at this surface
    uint seed = StreamSeed(pixel, f.frameIndex, kStreamReuse);
    if (r.valid)
    {
        // The GI traced every pixel (rate 1) or this texel's pixel (rate 4, at half the resolution).
        StructuredBuffer<IndirectReservoir> initial = ResourceDescriptorHeap[g.initial];
        IndirectSample own = UnpackIndirectSample(initial[index]);
        Receiver rt;
        IndirectSample previous = PreviousSample(f, q, pixel, r, wholeBsdf, rt);
        // Generalized balance heuristic between this surface's domain and the previous frame's: each sample's target
        // at the other surface, zero where the shift does not exist (x2's geometry terms towards the two surfaces too
        // far apart: ShiftStableAt). The own sample was found by a ray from here; the previous one is seen from its
        // surface (its W would be 0 else). The sample of an x2 too smooth to move between partners (kReservoirFixed)
        // moves between the frames: the two surfaces are one surface's points a pixel's footprint apart (the motion
        // vectors' and the jitter's), which x2 sees under a sliver of an angle. Held back, such samples (2.6% of
        // sponza's, x2 on smooth metal mostly) kept their whole weight every frame, fireflies that held 95% of a
        // frame's squared error; moved, no bias showed where accumulating leaves smooth hits unregularized.
        float mo = float(own.M);
        float mt = float(previous.M);
        ReusePoint ownHere = EvaluateReuse(r, wholeBsdf, own);
        float ownThere = 0.0f;
        if (mt > 0.0f && ownHere.target > 0.0f && ShiftStableAt(r.origin, rt.origin, own.position, own.normal))
        {
            ownThere = EvaluateReuse(rt, wholeBsdf, own).target;
            if (ownThere > 0.0f &&
                !(q.reuseVisibility == kIndirectReuseVisibilityRays ? VisibleFrom(rt, own)
                                                                    : ScreenVisible(f, q, rt.origin, own, Rand(seed))))
            {
                ownThere = 0.0f;
            }
        }
        ReusePoint previousHere = (ReusePoint)0;
        float previousThere = 0.0f;
        if (previous.W > 0.0f && ShiftStableAt(r.origin, rt.origin, previous.position, previous.normal))
        {
            previousHere = EvaluateReuse(r, wholeBsdf, previous);
            previousThere = EvaluateReuse(rt, wholeBsdf, previous).target;
        }
        float ownMis = ownHere.target > 0.0f ? mo * ownHere.target / (mo * ownHere.target + mt * ownThere) : 0.0f;
        float previousMis =
            previousThere > 0.0f ? mt * previousThere / (mo * previousHere.target + mt * previousThere) : 0.0f;
        float ownWeight = ownMis * ownHere.target * own.W;
        float previousWeight = previousMis * previousHere.target * previous.W;
        float sum = ownWeight + previousWeight;
        bool tookPrevious = sum > 0.0f && Rand(seed) * sum < previousWeight;
        reservoir = own;
        here = ownHere;
        if (tookPrevious)
        {
            reservoir = previous;
            here = previousHere;
        }
        reservoir.M = own.M + previous.M; // within kReservoirMaxConfidence: IndirectFrame::reuseHistory <= 64
        reservoir.W = here.target > 0.0f ? sum / here.target : 0.0f;
        if (tookPrevious && reservoir.W > 0.0f &&
            !(q.reuseVisibility == kIndirectReuseVisibilityRays ? VisibleFrom(r, reservoir)
                                                                : ScreenVisible(f, q, r.origin, reservoir, Rand(seed))))
        {
            reservoir.W = 0.0f;
            here = (ReusePoint)0;
        }
    }

    // Outliers: a reservoir whose light stands far above its block's (IndirectFrame::outlierRatio) is emptied, before
    // the spatial rounds pass it on and the history keeps it.
    if (q.outlierRatio > 0.0f)
    {
        float light = here.target * reservoir.W;
        light = light > 0.0f && isfinite(light) ? light : 0.0f;
        float2 wave = float2(WaveActiveSum(light), float(WaveActiveCountBits(light > 0.0f)));
        uint lanes = WaveGetLaneCount();
        uint waves = (kBlockPixels + lanes - 1u) / lanes;
        if (WaveIsFirstLane())
        {
            gsLight[place / lanes] = wave;
        }
        GroupMemoryBarrierWithGroupSync();
        float2 block = float2(0.0f, 0.0f);
        for (uint w = 0u; w < waves; ++w)
        {
            block += gsLight[w];
        }
        if (block.y > 0.0f && light > q.outlierRatio * block.x / block.y)
        {
            reservoir.W = 0.0f;
            here = (ReusePoint)0;
        }
    }

    // Spatial: rounds of pairs, the last one's candidates shaded.
    float3 shaded = here.value * reservoir.W;
    float3 shadedDiffuse = here.diffuse * reservoir.W;
    float distance = here.target > 0.0f ? SampleDistance(r, reservoir) : 0.0f;
    for (uint turn = 0u; turn < q.reuseRounds; ++turn)
    {
        uint partner = place ^ RoundMask(group, f.frameIndex, turn);
        gsSurface[place] = float4(r.origin, trades ? h.distance : 0.0f);
        gsSurfaceNormal[place] = IndirectPackUnit(normal);
        gsSample[place] = float4(reservoir.position, reservoir.W);
        uint2 radiance = IndirectPackRadiance(reservoir.radiance);
        gsSampleRest[place] = uint4(IndirectPackUnit(reservoir.normal), radiance.x,
                                    radiance.y | (reservoir.M << kReservoirConfidenceShift) | reservoir.flags,
                                    asuint(here.target));
        GroupMemoryBarrierWithGroupSync();

        float4 surface = gsSurface[partner];
        float4 partnerSample = gsSample[partner];
        uint4 rest = gsSampleRest[partner];
        IndirectSample y;
        y.position = partnerSample.xyz;
        y.W = partnerSample.w;
        y.normal = IndirectUnpackUnit(rest.x);
        y.radiance = float3(f16tof32(rest.y), f16tof32(rest.y >> 16), f16tof32(rest.z));
        y.M = (rest.z >> kReservoirConfidenceShift) & kReservoirMaxConfidence;
        y.flags = rest.z & (kReservoirFixed | kReservoirSky);
        float partnerTarget = asfloat(rest.w); // its sample at its surface
        bool alike = trades && surface.w > 0.0f &&
                     dot(normal, IndirectUnpackUnit(gsSurfaceNormal[partner])) >= kNormalThreshold &&
                     abs(h.distance - surface.w) <= kDistanceThreshold * min(h.distance, surface.w);
        // The partner's sample here, seen from here (its x2 not fixed to its surface, its geometry terms close).
        ReusePoint there = (ReusePoint)0;
        if (alike && y.W > 0.0f && (y.flags & kReservoirFixed) == 0u &&
            ShiftStableAt(r.origin, surface.xyz, y.position, y.normal))
        {
            there = EvaluateReuse(r, wholeBsdf, y);
            if (there.target > 0.0f &&
                !(q.reuseVisibility >= kIndirectReuseVisibilityPartner ? VisibleFrom(r, y)
                                                                       : ScreenVisible(f, q, r.origin, y, Rand(seed))))
            {
                there = (ReusePoint)0;
            }
        }
        gsAcross[place] = there.target;
        GroupMemoryBarrierWithGroupSync();

        if (alike)
        {
            // Generalized balance heuristic between the two surfaces, both targets with their visibility (a
            // reservoir's own sample is seen from its surface).
            float ownAcross = gsAcross[partner]; // this pixel's sample at the partner's surface
            float mi = float(reservoir.M);
            float mj = float(y.M);
            float ownMis = here.target > 0.0f ? mi * here.target / (mi * here.target + mj * ownAcross) : 0.0f;
            float partnerMis = there.target > 0.0f ? mj * partnerTarget / (mi * there.target + mj * partnerTarget)
                                                   : 0.0f;
            float ownWeight = ownMis * here.target * reservoir.W;
            float partnerWeight = partnerMis * there.target * y.W;
            float sum = ownWeight + partnerWeight;
            shaded = here.value * (ownMis * reservoir.W) + there.value * (partnerMis * y.W);
            shadedDiffuse = here.diffuse * (ownMis * reservoir.W) + there.diffuse * (partnerMis * y.W);
            // Both partners count the merged confidence alike, as it is stored (the MIS weights must agree).
            uint confidence = min(reservoir.M + y.M, kReservoirMaxConfidence);
            if (sum > 0.0f && Rand(seed) * sum < partnerWeight)
            {
                reservoir = y;
                here = there;
            }
            reservoir.M = confidence;
            reservoir.W = here.target > 0.0f ? sum / here.target : 0.0f;
            distance = here.target > 0.0f ? SampleDistance(r, reservoir) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync(); // the next round's pairs write over these
    }
    if (!inside)
    {
        return;
    }

    float3 diffuseAlbedo = float3(0.0f, 0.0f, 0.0f);
    float3 specularAlbedo = float3(0.0f, 0.0f, 0.0f);
    if (r.valid)
    {
        GuideAlbedos(r.bsdf.material, r.bsdf.wo.z, diffuseAlbedo, specularAlbedo);
    }
    // A surface whose GI's lobe reflects nothing keeps no history: the next frame's MIS weights take its material for
    // the previous surface's, whose target must not be zero everywhere where this one's is not.
    bool reflects = any((wholeBsdf ? diffuseAlbedo + specularAlbedo : diffuseAlbedo) > 0.0f);
    RWStructuredBuffer<IndirectHistory> history = ResourceDescriptorHeap[g.history];
    IndirectHistory e;
    uint receiver = r.valid && reflects ? IndirectPackReceiver(h.distance, wholeBsdf, r.frame.n) : 0u;
    e.reservoir = PackIndirectSample(reservoir, receiver);
    e.receiverPosition = r.position;
    e.receiverNormal = IndirectPackUnit(r.ng);
    history[index] = e;
    if (q.rate != 1u)
    {
        return; // Indirect.Resolve shades the pixels
    }
    float4 diffuse = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 specular = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (r.valid && all(isfinite(shaded)))
    {
        float luminance = Luminance(shaded); // exposed
        float keep = f.fireflyClamp > 0.0f && luminance > f.fireflyClamp ? f.fireflyClamp / luminance : 1.0f;
        diffuse = float4(IndirectDemodulate(shadedDiffuse * keep, diffuseAlbedo), distance);
        specular = wholeBsdf ? float4(IndirectDemodulate((shaded - shadedDiffuse) * keep, specularAlbedo), distance)
                             : float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    RWTexture2D<float4> diffuseOut = ResourceDescriptorHeap[g.diffuse];
    RWTexture2D<float4> specularOut = ResourceDescriptorHeap[g.specular];
    diffuseOut[pixel] = diffuse;
    specularOut[pixel] = specular;
}
