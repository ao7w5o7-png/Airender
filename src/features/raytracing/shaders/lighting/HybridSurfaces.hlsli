// The hybrid frame's first surfaces (docs/architecture.md §8.34). Every pixel's surface comes from the visibility
// buffer and is rebuilt with the trace kernel's own functions (RasterHit, LoadSurface, the BSDF, the sky and the air),
// so it is the surface the kernel shades. For the passes after it this writes the sun's light were nothing in its way
// (over the whole disc; HybridSunRays traces what is in its way), where the sun's shadow rays start and the visibility
// filters' guides; in a frame of its own (kHybridOwnFrame) also what the kernel's first vertex writes and the frame's
// samples without the sun's light. Compiled as HybridSurfaces.hlsl, HybridSurfacesLayered.hlsl (AIR_PT_LAYERED: coats,
// subsurface scattering) and HybridSurfacesVolume.hlsl
// (AIR_PT_VOLUME_SHADOWS: the sun through the real-time volumes' moment shadow maps).

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "ReSTIRShared.h"
#include "HybridShared.h"

[[vk::push_constant]] ConstantBuffer<HybridSurfaceConstants> g : register(b0);

#include "air/renderer/shader/SceneAccess.hlsli"
#include "air/renderer/shader/SkinnedMotion.hlsli"

static uint2 gPixel; // RasterHit's texel

// The integrator's closest-hit hook: a camera ray along its triangle's plane is traced, as in the kernel.
HitInfo TraceClosest(float3 origin, float3 direction, uint bounce)
{
    RaytracingAccelerationStructure scene = ResourceDescriptorHeap[g.tlas];
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0f;
    ray.TMax = 1e30f;
    AIR_RAYQUERY(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES) query;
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
    HitInfo hit;
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hit.t = hit.hit ? query.CommittedRayT() : -1.0f;
    hit.instance = hit.hit ? query.CommittedInstanceID() : 0u;
    hit.primitive = hit.hit ? ClusterHitPrimitive(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex()) : 0u;
    hit.barycentrics = hit.hit ? query.CommittedTriangleBarycentrics() : float2(0.0f, 0.0f);
    return ClosestWithSea(hit, origin, direction, 1e30f);
}

#include "air/renderer/shader/RasterHit.hlsli"
#if AIR_PT_VOLUME_SHADOWS
#include "air/renderer/shader/VolumeShadowHooks.hlsli"
#endif
#define AIR_PT_GRASS 1 // the visibility buffer may show the raster grass (GrassRecord.hlsli)
#define AIR_PT_PARTICLE_SHADE 1
#include "air/renderer/shader/Integrator.hlsli"
#include "air/renderer/shader/IntegratorFrame.hlsli"
#include "air/renderer/shader/GlassRays.hlsli"

// What the real-time clouds' layer (kFlagCloudMaps) lays over a camera ray's first hit, as the kernel's AddCloudLayer
// does: rgb the light it adds, a what it lets through.
float4 CloudLayerInFront(FrameData f, float2 uv, bool hit, float distance)
{
    if ((f.flags & kFlagCloudMaps) == 0u)
    {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    Texture2D<float4> layer = ResourceDescriptorHeap[f.cloudLayer];
    Texture2D<float> front = ResourceDescriptorHeap[f.cloudDepth];
    float4 clouds = layer.SampleLevel(gLinearClamp, uv, 0.0f);
    if (hit && !(distance > front.SampleLevel(gLinearClamp, uv, 0.0f)))
    {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    return clouds;
}

// The direction nearest `r` on a disc of directions around `sun` whose angular radius has the sine `sinRadius`: r itself
// where it lies within the disc, else the disc's edge towards it.
float3 HybridNearestDiscDirection(float3 sun, float sinRadius, float3 r)
{
    float cosRadius = sqrt(max(1.0f - sinRadius * sinRadius, 0.0f));
    float c = dot(r, sun);
    if (c >= cosRadius)
    {
        return r;
    }
    float3 across = r - sun * c;
    float length2 = dot(across, across);
    if (!(length2 > 1e-12f))
    {
        return sun;
    }
    return sun * cosRadius + across * (sinRadius * rsqrt(length2));
}

// The sun's light the surface reflects towards wo were nothing in the sun's way, over the whole disc: the BSDF times
// the disc's radiance and solid angle, through the clouds and the volumes (nits). A mirror's lobe at one direction is a
// spike or nothing, while over the disc it reflects all of it. In the plane of half vectors (small angles) the disc's
// image has the area pi add, add = its solid angle / (4 pi cos(theta_o)), and the light is GGX's D convolved with it. A
// surface of one specular lobe takes D at a representative point, the direction nearest the lobe's mirror direction on
// a smaller disc of radius rho, scaled by alpha^2 / (alpha^2 + add): a plateau of the convolution's value at the disc's
// middle (add / (add + alpha^2) of the disc's mirror image), then GGX's own falloff from the smaller disc's edge, whose
// energy, (pi / 2) alpha rho + alpha^2 against the plateau's rho^2, makes up the whole disc's when rho^2 + (pi / 2)
// alpha rho = add. A lobe widened to alpha^2 + add at the disc's centre has that peak too, but GGX's tails of the
// widened width, some times brighter than the convolution's: a halo about the glints of water and polished floors.
// Widening stays for coats and their flakes, whose lobes differ in roughness; rough lobes barely change either way. A
// thin leaf or grass blade with the sun behind it lets its diffuse transmission through (Surface::translucency), as
// TracePath's sun. `origin` is where the shadow rays start, off the side of the surface the sun lights; false where it
// lights none.
bool HybridSunLight(Surface s, float3 wo, IntegratorParams params, AIR_INOUT(uint) seed, out float3 light,
                    out float3 origin)
{
    light = float3(0.0f, 0.0f, 0.0f);
    origin = s.position;
    if (!HasSun(params.sky) || (params.flags & (kFlagNoNee | kFlagFurnace)) != 0u)
    {
        return false;
    }
    float3 ng = s.geometricNormal;
    float3 ns = dot(s.shadingNormal, wo) > 0.0f ? s.shadingNormal : ng; // as TracePath
    float3 wi = params.sky.sunDirection;
    bool through = dot(wi, ng) <= 0.0f && s.translucency > 0.0f;
    if (!(dot(wi, ng) > 0.0f) && !through)
    {
        return false;
    }
    BsdfEval e = (BsdfEval)0;
    if (through)
    {
        float mu = abs(dot(wi, s.shadingNormal));
        e.fCos = LeafTransmittance(s.material, s.translucency, mu) * (kInvPi * mu);
    }
    else
    {
        Frame frame = MakeFrame(ns);
        float3 woLocal = ToLocal(frame, wo);
        BsdfMaterial m = GrassPlainMaterial(s);
        float add = (1.0f - params.sky.sunCosRadius) / (2.0f * max(woLocal.z, 0.1f)); // theta^2 ~ 2 (1 - cos theta)
        if (m.coat == kCoatNone)
        {
            float alpha = RoughnessToAlpha(m.roughness);
            float edge = 0.25f * kPi * alpha; // half of (pi / 2) alpha
            float rho = sqrt(edge * edge + add) - edge;
            float sinRadius = sqrt(max(1.0f - params.sky.sunCosRadius * params.sky.sunCosRadius, 0.0f));
            float3 mirror = normalize(reflect(-wo, ns)); // unit: a direction of it inside the disc is evaluated as is
            float3 nearest = HybridNearestDiscDirection(wi, sinRadius * rho * rsqrt(max(add, 1e-20f)), mirror);
            nearest = dot(nearest, ng) > 0.0f ? nearest : wi;
            e = EvaluateSurfaceBsdf(m, woLocal, ToLocal(frame, ng), ToLocal(frame, nearest));
            e.fCos = e.fCosDiffuse + (e.fCos - e.fCosDiffuse) * (alpha * alpha / (alpha * alpha + add));
        }
        else
        {
            m.roughness = WidenRoughness(m.roughness, add);
            m.coatRoughness = WidenRoughness(m.coatRoughness, add);
            m.flakeRoughness = WidenRoughness(m.flakeRoughness, add);
            e = EvaluateSurfaceBsdf(m, woLocal, ToLocal(frame, ng), ToLocal(frame, wi));
        }
    }
    e.fCos = s.plainWater ? e.fCosDiffuse : e.fCos; // the sun in its mirror image is the image's
    if (s.grass != 0u)
    {
        e.fCos = GrassSun(s, e.fCos, wo, wi);
    }
    if (!any(e.fCos > 0.0f))
    {
        return false;
    }
    origin = OffsetRayOrigin(s.position, through ? -ng : ng);
    // One estimate after the other: the operands of * are unsequenced in C++.
    float transmittance = CloudSunTransmittance(params, origin, wi, seed);
    transmittance *= SunTransmittance(params, origin, wi, seed);
    light = e.fCos * params.sky.sunRadiance * (SunSolidAngle(params.sky) * transmittance);
    return true;
}

// One light sample for the emissive triangles at a first surface without ReSTIR DI, with its shadow ray: the light
// tree's choice (lightTreeBounces > 0) or the power-proportional table's, as TracePath's next event estimation, but
// alone (weight 1): in a frame of the hybrid's own nothing reaches the emitters through the first surface's BSDF.
// `diffuse` is the part of it the diffuse base reflects.
float3 HybridLightSample(Surface s, float3 wo, IntegratorParams params, AIR_INOUT(uint) seed, out float3 diffuse)
{
    diffuse = float3(0.0f, 0.0f, 0.0f);
    if (params.lightCount == 0u || (params.flags & (kFlagNoNee | kFlagFurnace)) != 0u)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 ng = s.geometricNormal;
    float3 ns = dot(s.shadingNormal, wo) > 0.0f ? s.shadingNormal : ng;
    float3 rayOrigin = OffsetRayOrigin(s.position, ng);
    float uLight = Rand(seed);
    float uAlias = Rand(seed);
    float2 uPoint = Rand2(seed);
    LightTriangle light = LoadLight(0u); // the list has an entry even without lights
    float pmf = 0.0f;
    if (params.lightTreeBounces > 0u)
    {
        LightChoice choice = SampleLightTree(s.position, ns, uLight);
        if (choice.light != kInvalidIndex)
        {
            light = LoadLight(choice.light);
            pmf = choice.pmf;
        }
    }
    else
    {
        light = SampleLight(uLight, uAlias, params.lightCount);
        pmf = light.probability;
    }
    float2 b = SampleTriangle(uPoint);
    float3 toLight = light.p0 + light.e1 * b.x + light.e2 * b.y - rayOrigin;
    float dist = length(toLight);
    float3 wi = toLight / dist;
    float cosLight = dot(-wi, normalize(cross(light.e1, light.e2)));
    if (!(pmf > 0.0f && cosLight > 0.0f && dot(wi, ng) > 0.0f))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    Frame frame = MakeFrame(ns);
    BsdfEval e = EvaluateSurfaceBsdf(s.material, ToLocal(frame, wo), ToLocal(frame, ng), ToLocal(frame, wi));
    float lightPdf = LightPdf(pmf, light.area, dist, cosLight);
    if (!any(e.fCos > 0.0f) || !(lightPdf > 0.0f) || !TraceVisible(rayOrigin, wi, dist * (1.0f - 1e-4f)))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float3 scale = PaneFilter(params.flags, rayOrigin, wi, dist) *
                   (LightTransmittance(params, light, rayOrigin, wi, dist, seed) / lightPdf);
    diffuse = e.fCosDiffuse * light.radiance * scale;
    return e.fCos * light.radiance * scale;
}

void SurfacePass(uint2 pixel)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    gPixel = pixel;
    IntegratorParams params = FrameIntegratorParams(f); // as the kernel's paths take them (TracePixel)
#if AIR_PT_VOLUME_SHADOWS
    gVolumeShadows = f.volumeShadows;
#endif
    float2 size = float2(f.width, f.height);
    // The frame's camera ray (kFlagGlobalJitter: the raster drew the visibility buffer with this jitter).
    float2 pixelPos = float2(pixel) + f.jitter + 0.5f;
    float3 eye = f.camera.position.xyz;
    float3 direction = CameraRayDirection(f.camera, pixelPos, size);
    float3 wo = -direction;
    HitInfo hit;
    if (!RasterHit(eye, direction, hit))
    {
        hit = TraceClosest(eye, direction, 0u);
    }
    uint seed = Pcg(pixel.x + Pcg(pixel.y + Pcg(f.frameIndex + 0x48594252u)));
    bool own = (g.flags & kHybridOwnFrame) != 0u;

    // The sky and the clouds the camera ray meets, as TracePath's first segment: where it leaves the scene, or (the
    // clouds walked, without their maps) meets the clouds before its surface.
    Escape escape;
    escape.sun = float3(0.0f, 0.0f, 0.0f);
    escape.rest = float3(0.0f, 0.0f, 0.0f);
    escape.surface = true;
    bool cloudWalk = params.clouds.enabled != 0u && eye.y > params.clouds.bottom && (f.flags & kFlagCloudMaps) == 0u;
    float walked = 1.0f; // under the kernel's frame: what the clouds let through of the surface's light, estimated
    if (own && (!hit.hit || cloudWalk))
    {
        escape = EscapeRadiance(params, eye, direction, hit.hit ? hit.t : 1e30f, true, seed);
    }
    else if (hit.hit && cloudWalk)
    {
        walked = CloudTransmittance(params.clouds, eye, direction, hit.t, seed);
    }
    bool surface = hit.hit && escape.surface;
    float4 front = CloudLayerInFront(f, pixelPos / size, surface, hit.t);
    front.a *= walked;
    Aerial air;
    air.inscatter = float3(0.0f, 0.0f, 0.0f);
    air.transmittance = float3(1.0f, 1.0f, 1.0f);
    Surface s = (Surface)0;
    Surface lit = (Surface)0; // the surface the sun and the light sample light
    float3 sun = float3(0.0f, 0.0f, 0.0f);
    float4 rayOrigin = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float viewDepth = kHybridSkyDepth;
    float3 previousPosition = direction; // a miss reprojects its direction
    bool water = false;
    bool waterKernel = g.waterCamera != kInvalidIndex;
    bool cameraInWater = false;
    if (waterKernel)
    {
        StructuredBuffer<uint> waterCamera = ResourceDescriptorHeap[g.waterCamera];
        cameraInWater = waterCamera[0] != kInvalidIndex;
    }
    float previousViewDepth = kHybridSkyDepth;
    bool moving = false;
    bool thin = false; // blades and leaves finer than pixels (StoreMotion)
    if (surface)
    {
        // (A water surface's light is the water kernel's, below: its geometry is enough. Without the water kernels it
        // is a plain surface the frame lights.)
        s = LoadSurface(hit, direction, params, waterKernel ? kSurfaceDetailDry : kSurfaceDetail);
        if ((params.flags & kFlagFurnace) == 0u)
        {
            GrassOverGround(s);
        }
        air = AerialPerspective(params.sky, direction, hit.t);
        // In a frame of its own no walk goes beneath a subsurface material: its light there is a Lambertian base of its
        // subsurface colour (an approximation). Under the kernel's frame the walk's light stays the kernel's.
        lit = s;
#if AIR_PT_SUBSURFACE
        if (own && s.subsurface)
        {
            lit.material.baseColor = s.subsurfaceColor;
        }
#endif
        // A water kernel's pixel (docs/architecture.md §8.37: a water surface, or anything while the camera is in the
        // water) is its paths', which count the sun there whole (Integrator.hlsli): the frame's sun lights nothing
        // there and traces no rays (under water they would all end at the surface). Without the water kernels
        // (raytracing.water=0) a water surface is a plain one, whose sun the kernel leaves to the frame.
        water = waterKernel && (cameraInWater || s.waterIor > 0.0f);
        float3 origin;
        if (!water && HybridSunLight(lit, wo, params, seed, sun, origin))
        {
            sun *= air.transmittance * front.a;
            if ((f.flags & kFlagGlassLayer) != 0u)
            {
                sun *= TracePanes(origin, params.sky.sunDirection, 1e30f, f.flags).transmission;
            }
            rayOrigin = float4(origin, 1.0f);
        }
        viewDepth = hit.t * dot(direction, f.camera.forward.xyz);
        // Motion: the camera's, and a moving instance's own (InstanceData::previousToWorld) or a grass blade's in the
        // wind, as the kernel's guides.
        previousPosition = s.position;
        thin = s.grass != 0u;
        if (IsGrassHit(hit.instance))
        {
            previousPosition = s.position + gGrass.moved;
        }
        else
        {
            InstanceData moved = LoadInstance(hit.instance);
            if ((moved.flags & kInstanceMoving) != 0u)
            {
                moving = true;
                previousPosition = MovingHitPreviousPosition(moved, hit.primitive, hit.barycentrics, s.position);
            }
            else if ((moved.flags & kInstanceOcean) != 0u)
            {
                // The sea's waves move its points (docs/architecture.md §8.36).
                previousPosition = OceanHitPreviousPosition(moved, hit.primitive, hit.barycentrics, s.position);
            }
            else if ((moved.flags & kInstanceSways) != 0u)
            {
                previousPosition = s.position + gPlantBefore; // (s.position: where it rests, RasterHit)
                thin = true;
            }
        }
        previousViewDepth = dot(previousPosition - f.previousCamera.position.xyz, f.previousCamera.forward.xyz);
    }
    float2 previousPixel = CameraProject(f.previousCamera, previousPosition, surface ? 1.0f : 0.0f, size);
    if (!surface)
    {
        previousPixel = CloudPreviousPixel(f, pixel, direction, size, previousPixel);
    }
    float2 motion = previousPixel - pixelPos;

    RWTexture2D<float4> sunLight = ResourceDescriptorHeap[g.sunLight];
    RWTexture2D<float4> rayOrigins = ResourceDescriptorHeap[g.rayOrigins];
    RWTexture2D<float> depth = ResourceDescriptorHeap[g.depth];
    RWTexture2D<float2> normal = ResourceDescriptorHeap[g.normal];
    RWTexture2D<float4> motionOut = ResourceDescriptorHeap[g.motion];
    // w: the share of the air's light in front of the surface the frame takes, which Hybrid.DirectLight adds
    // where the air is lit (kHybridAirLater): what the clouds in front let through; 0 for the sky, -1 where the water
    // kernel's paths take the pixel's light whole (its own air's).
    bool airLater = own && (g.flags & kHybridAirLater) != 0u;
    sunLight[pixel] = float4(sun, !airLater ? 0.0f : (water ? -1.0f : (surface ? front.a : 0.0f)));
    rayOrigins[pixel] = rayOrigin;
    depth[pixel] = viewDepth;
    normal[pixel] = surface ? HybridOctEncode(s.geometricNormal) : float2(0.0f, 0.0f);
    // w: the sun's light here, by which the visibility's history weighs this pixel's rays (exposed: a half float).
    motionOut[pixel] = float4(motion, previousViewDepth, min(Luminance(sun) * f.exposure, 65504.0f));
    if (!own)
    {
        return;
    }

    // The frame's own: what the trace kernel's first vertex writes, and the frame's samples but the sun's light.
    float3 diffuseAlbedo = float3(0.0f, 0.0f, 0.0f);
    float3 specularAlbedo = float3(0.0f, 0.0f, 0.0f);
    BsdfMaterial guide = (BsdfMaterial)0;
    float3 emission = float3(0.0f, 0.0f, 0.0f);
    float3 light = float3(0.0f, 0.0f, 0.0f);
    float3 lightDiffuse = float3(0.0f, 0.0f, 0.0f);
    bool cacheLit = surface && s.grass != 0u && (g.flags & kHybridGrassCache) != 0u;
    float3 base;
    if (surface)
    {
        guide = s.material;
#if AIR_PT_SUBSURFACE
        if (s.subsurface)
        {
            guide.baseColor = s.subsurfaceColor; // the denoisers see the light beneath as the diffuse lobe it replaces
        }
#endif
        GuideAlbedos(guide, dot(s.shadingNormal, wo), diffuseAlbedo, specularAlbedo);
        emission = s.emission;
        if ((g.flags & kHybridLightSample) != 0u && !water)
        {
            light = HybridLightSample(lit, wo, params, seed, lightDiffuse);
            light = s.plainWater ? lightDiffuse : light;
        }
        base = (airLater ? float3(0.0f, 0.0f, 0.0f) : air.inscatter) + air.transmittance * (emission + light);
    }
    else
    {
        base = escape.rest + escape.sun;
    }
    base = front.rgb + front.a * base;
    float3 inFront = air.transmittance * front.a; // what the air and the clouds let through of the surface's light
    float spp = float(f.samplesPerPixel);
    RWTexture2D<float4> frame = ResourceDescriptorHeap[g.frame];
    frame[pixel] = float4(base * spp, (g.flags & kHybridMarch) != 0u ? (surface ? hit.t : 1e30f) : spp);
    if (g.diffuseAlbedo != kInvalidIndex)
    {
        RWTexture2D<float4> diffuseOut = ResourceDescriptorHeap[g.diffuseAlbedo];
        RWTexture2D<float4> specularOut = ResourceDescriptorHeap[g.specularAlbedo];
        RWTexture2D<float4> normalRoughness = ResourceDescriptorHeap[g.normalRoughness];
        RWTexture2D<float> viewDepthOut = ResourceDescriptorHeap[g.viewDepth];
        // Without lamps nothing of such grass is noise (theirs ReSTIR DI adds).
        diffuseOut[pixel] = float4(diffuseAlbedo, cacheLit && f.lightCount == 0u ? kNoiselessGuide : 1.0f);
        specularOut[pixel] = float4(specularAlbedo, 1.0f);
        normalRoughness[pixel] = float4(surface ? s.shadingNormal : float3(0.0f, 0.0f, 0.0f), guide.roughness);
        viewDepthOut[pixel] = surface ? viewDepth : CloudGuideDepth(f, pixel, direction, viewDepth);
        StoreMotion(g.motionVectors, pixel, f.motionDepth, motion, previousViewDepth - viewDepth, moving,
                    0.0f, thin);
    }
    if (g.emission != kInvalidIndex)
    {
        RWTexture2D<float4> emissionOut = ResourceDescriptorHeap[g.emission];
        // As the kernel's: the surface's own, through the air and the cloud layer in front.
        emissionOut[pixel] = float4(emission * inFront * f.exposure, 1.0f);
    }
    if (g.primaryHits != kInvalidIndex)
    {
        RWStructuredBuffer<PrimaryHit> primaryHits = ResourceDescriptorHeap[g.primaryHits];
        PrimaryHit h;
        h.instance = surface ? hit.instance : kInvalidIndex;
        h.primitive = surface ? hit.primitive : 0u;
        h.barycentrics = surface ? hit.barycentrics : float2(0.0f, 0.0f);
        float3 n = surface ? s.shadingNormal : float3(0.0f, 0.0f, 1.0f);
        h.normalAndRoughness = EncodeNormalRoughness(n, guide.roughness);
        h.distance = surface ? hit.t : 0.0f;
        h.redGreen = f32tof16(guide.baseColor.x) | (f32tof16(guide.baseColor.y) << 16);
        h.blueRoughness = f32tof16(guide.baseColor.z) | (f32tof16(guide.roughness) << 16);
        h.metallic = f32tof16(guide.metallic) | (f32tof16(guide.specularCut) << 16);
        h.flags = (surface && s.plainWater ? kPrimaryHitWater : 0u) | (cacheLit ? kPrimaryHitCacheLit : 0u);
        primaryHits[pixel.y * f.width + pixel.x] = h;
    }
    if (g.diffuseSignal != kInvalidIndex)
    {
        // As the kernel's: the light reflected beyond the first surface (the indirect parts', HybridCompose), and with
        // kFlagDirectSignals the diffuse part of the emitters' direct light.
        RWTexture2D<float4> diffuseSignal = ResourceDescriptorHeap[g.diffuseSignal];
        RWTexture2D<float4> specularSignal = ResourceDescriptorHeap[g.specularSignal];
        bool direct = (f.flags & kFlagDirectSignals) != 0u;
        diffuseSignal[pixel] = float4(direct ? lightDiffuse * inFront * f.exposure : float3(0.0f, 0.0f, 0.0f), 0.0f);
        specularSignal[pixel] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
