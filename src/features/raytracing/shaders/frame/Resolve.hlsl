// Accumulation buffer -> frame output: average and exposure (radiance views), or the display
// encoding of a debug view. Tonemapping is the separate `tonemap` feature.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/FroxelFogShared.h"

[[vk::push_constant]] ConstantBuffer<ResolveConstants> g : register(b0);

SamplerState gLinearClamp : register(s0);

#include "air/renderer/shader/Sampling.hlsli"
#include "air/renderer/shader/Camera.hlsli"
#include "air/renderer/shader/FogShared.h"

float FogGridSample(FogMedium m, float3 uvw)
{
    return 0.0f; // the fog's closed forms here read the layer alone
}

#include "air/renderer/shader/FogLookup.hlsli"

// The fog's light and transmittance to a view depth, including the layer beyond the grid.
float4 FogAtDepth(FroxelFrame fr, float2 uv, float depth, float eyeY, float directionY, float perDepth)
{
    Texture3D<float4> fog = ResourceDescriptorHeap[g.fog];
    float slice = float(fr.gridZ) * log(min(depth, fr.farDepth) / fr.nearDepth + 1.0f) / log(fr.depthRatio);
    float4 v = fog.SampleLevel(gLinearClamp, float3(uv, (max(slice, 1.0f) - 0.5f) / float(fr.gridZ)), 0.0f);
    if (slice < 1.0f)
    {
        v = lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), v, slice);
    }
    if (depth > fr.farDepth && (fr.flags & kFroxelLayer) != 0u)
    {
        StructuredBuffer<FogMedium> media = ResourceDescriptorHeap[fr.mediaTable];
        FogMedium layer = media[0];
        Texture2D<float4> far = ResourceDescriptorHeap[g.fogFar];
        float y = eyeY + directionY * fr.farDepth * perDepth;
        float length = depth >= 65000.0f ? 1e30f : (depth - fr.farDepth) * perDepth;
        float beyond = exp(-FogLayerOpticalDepth(layer, y, directionY, length));
        float3 farLight = far.SampleLevel(gLinearClamp, uv, 0.0f).rgb;
        v.rgb += v.a * farLight * (1.0f - beyond);
        v.a *= beyond;
    }
    return v;
}

float4 FogInFront(FrameData f, uint2 pixel)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.fogData];
    FroxelFrame fr = data.Load<FroxelFrame>(g.fogOffset);
    Texture2D<float> viewDepth = ResourceDescriptorHeap[g.fogDepth];
    float depth = viewDepth[pixel];
    float2 uv = (float2(pixel) + 0.5f) / (float2(fr.gridX, fr.gridY) * float(fr.tile));
    float2 size = float2(f.width, f.height);
    float2 samplePixel = float2(pixel) + 0.5f + f.jitter;
    float3 direction = CameraRayDirection(f.camera, samplePixel, size);
    float cosine = max(dot(direction, f.camera.forward.xyz), 1e-4f);
    float perDepth = rcp(cosine);

    // Match the jittered cloud layer already in the colour. CloudGuideDepth can substitute
    // the unfiltered cloud distance for the sky in the denoiser guide, but the sky behind
    // that layer still sees the full fog column.
    float4 cloud = float4(0.0f, 0.0f, 0.0f, 1.0f);
    float cloudDepth = 0.0f;
    if (f.fogSunLayer != 0u && (f.flags & kFlagCloudMaps) != 0u && (f.flags & kFlagGlobalJitter) != 0u)
    {
        Texture2D<float4> layer = ResourceDescriptorHeap[f.cloudLayer];
        Texture2D<float> front = ResourceDescriptorHeap[f.cloudDepth];
        if (f.cloudDepthGuide != 0u && abs(depth - front[pixel] * cosine) <= 1e-6f * depth && layer[pixel].a < 0.5f)
        {
            depth = 65504.0f;
        }
        cloudDepth = front.SampleLevel(gLinearClamp, samplePixel / size, 0.0f) * cosine;
        if (depth >= 65000.0f || cloudDepth < depth)
        {
            cloud = layer.SampleLevel(gLinearClamp, samplePixel / size, 0.0f);
        }
    }
    float4 fog = FogAtDepth(fr, uv, depth, f.camera.position.y, direction.y, perDepth);
    if (cloud.a < 1.0f)
    {
        float4 nearFog = FogAtDepth(fr, uv, cloudDepth, f.camera.position.y, direction.y, perDepth);
        // The input already contains cloud.rgb + cloud.a * background. Replace just the
        // cloud's share of the fog and its attenuation. The cloud radiance is premultiplied.
        fog.rgb = lerp(nearFog.rgb, fog.rgb, cloud.a) + (nearFog.a - fog.a) * (cloud.rgb * f.exposure);
    }
    return fog;
}

float3 SrgbToLinear(float3 c)
{
    c = saturate(c);
    return select(c <= 0.04045f, c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f));
}

// The guides' marks of the sea's pixels (the diffuse albedo's alpha): the separate mirror layer's (-3), and those
// ResolveSea filters (-1 less their foam). A body of water shown without a random choice (kNoiselessGuide) is
// neither.
bool MirroredSea(float film)
{
    return film < -2.9f;
}

bool FilteredSea(float film)
{
    return film < 0.0f && film > -2.5f;
}

// Long underwater paths can carry a nearly monochromatic blue weight. Bound
// their influence on the estimator, not their RGB values. Applying this to
// the denominator too keeps a uniformly blue surface at its original colour.
float SeaConfidence(float3 light)
{
    float blue = max(1e-12f, light.b);
    float support = saturate((2.15f * light.g + light.r) / blue);
    return lerp(0.035f, 1.0f, support * support);
}

// A split reflection and the light scattered inside the sea are outside the surface denoiser's signals.
// Reconstruct that one-sample pixel from nearby sea samples while the guides still describe the surface.
// At grazing incidence a row spans less water than a column, so extend the support along the horizon.
// Guide the weights by wave orientation and foam coverage, never by a noisy radiance difference which
// would throw away glints. Hulls, the sky and surfaces visible through clear water cannot contribute.
float3 ResolveSea(Texture2D<float4> samples, uint2 pixel, uint2 size, float3 ray, float3 value, float film)
{
    Texture2D<float4> guide = ResourceDescriptorHeap[g.seaGuide];
    Texture2D<float4> normals = ResourceDescriptorHeap[g.surface];
    float3 normal = normals[pixel].xyz;
    float grazing = 1.0f - smoothstep(0.05f, 0.42f, abs(ray.y));
    // Foam is diffuse. A steep wave face need not reject the other samples in
    // the same streak. Loosen the normal and spatial tests as coverage builds,
    // tightening the coverage test to avoid smearing foam onto open sea.
    float foam = smoothstep(0.0f, 0.36f, -film - 1.0f);
    float2 falloff = lerp(float2(0.44f, 0.52f), float2(0.14f, 0.33f), grazing) * (1.0f - 0.38f * foam);
    // Away from grazing views the pixel covers much less water. Keep the
    // larger neighbourhood for rejecting isolated paths, but give the
    // centre more weight to retain resolved ripples and gaps in the foam.
    if (g.terrainSea != 0u)
        falloff *= 1.0f + 2.0f * (1.0f - grazing);
    float range = lerp(lerp(16.0f, 13.0f, grazing), 3.5f, foam);
    float coverageRange = 21.0f + 6.0f * foam;
    float weights = SeaConfidence(value);
    float peakWeight = weights;
    float3 light = value * weights;
    float3 strongest = light;
    float peak = max(light.r, max(light.g, light.b)), runnerUp = 0.0f;
    [unroll]
    for (int y = -2; y <= 2; ++y)
    {
        [unroll]
        for (int x = -2; x <= 2; ++x)
        {
            int d2 = x * x + y * y;
            if (d2 == 0 || d2 > 5)
            {
                continue;
            }
            int2 q = clamp(int2(pixel) + int2(x, y), int2(0, 0), int2(size) - 1);
            float other = guide[q].a;
            float3 change = normals[q].xyz - normal;
            float df = other - film;
            float distance = dot(float2(x * x, y * y), falloff);
            float weight = FilteredSea(other)
                               ? exp2(-distance - range * dot(change, change) - coverageRange * df * df)
                               : 0.0f;
            // Rank actual contributions. A very bright ray can dominate even a
            // weakly weighted tap, while a dim neighbour across a crest cannot
            // corroborate a glint on this facet.
            float3 sampleLight = samples[q].rgb;
            weight *= SeaConfidence(sampleLight);
            float3 contribution = sampleLight * weight;
            float energy = max(contribution.r, max(contribution.g, contribution.b));
            runnerUp = max(runnerUp, min(energy, peak));
            if (energy > peak)
            {
                strongest = contribution;
                peakWeight = weight;
                peak = energy;
            }
            light += contribution;
            weights += weight;
        }
    }
    // One outlier can open the history clip box for every pixel in a 3 x 3 block.
    // A steep facet can reject nearly all of its neighbours. A blue path can
    // also have a small weight itself. Count only the support left without it.
    float support = weights - peakWeight;
    if (support > 0.05f && peak > max(runnerUp, 1e-20f))
    {
        float3 rest = max(0.0f, light - strongest);
        float energy = max(rest.r, max(rest.g, rest.b));
        float invPeak = rcp(peak);
        // Keep the conservative bound and fade for white foam and sun glints.
        float upper = energy / max(0.25f, weights - 1.0f);
        float limit = max(lerp(2.5f, 1.4f, foam) * runnerUp, lerp(1.0f, 1.8f, foam) * upper);
        float keep = lerp(1.0f, saturate(limit * invPeak), smoothstep(1.25f, 2.5f, weights));
        // The long scattering tail has little red even where green survives.
        // Compare a suspect tap with the radiance the remaining sea estimates
        // at its weight. A uniform blue patch keeps its full contribution.
        float scatter = saturate(dot(strongest, float3(-1.6f, -3.4f, 3.0f)) * invPeak);
        float mean = energy / support;
        float isolated = saturate(2.5f * (1.0f - min(runnerUp, 1.85f * mean) * invPeak));
        float bound = max(0.35f * runnerUp, max(0.3f, peakWeight) * mean);
        keep = lerp(keep, min(keep, bound * invPeak), scatter * isolated * smoothstep(0.05f, 0.55f, support));
        light = rest + strongest * keep;
    }
    return max(0.0f, light / weights);
}

// A thin reflected line is supported by the two samples along it. Bound
// only extrema outside all four directional averages before upsampling.
// Keeping a residual lets a genuinely tiny glint still sparkle.
float3 LimitMirrorImpulse(Texture2D<float4> radiance, Texture2D<float4> guide, int2 pixel, int2 size, float3 value)
{
    const int2 axis[4] = {int2(1, 0), int2(0, 1), int2(1, 1), int2(1, -1)};
    const float3 luma = float3(.2126f, .7152f, .0722f);
    float4 lo = 0.f, hi = 0.f;
    bool interior = true;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        int2 a = clamp(pixel - axis[i], 0, size - 1);
        int2 b = clamp(pixel + axis[i], 0, size - 1);
        interior = interior && MirroredSea(guide[a].a) && MirroredSea(guide[b].a);
        float4 u = radiance[a], v = radiance[b];
        float3 pair = .5f * (u.rgb / max(1.f, u.a) + v.rgb / max(1.f, v.a));
        float4 estimate = float4(pair, dot(pair, luma));
        if (i == 0 || estimate.a < lo.a)
            lo = estimate;
        if (i == 0 || estimate.a > hi.a)
            hi = estimate;
    }
    float light = dot(value, luma);
    float4 bound = light < lo.a ? lo : hi;
    float excess = abs(light - clamp(light, lo.a, hi.a));
    float isolation = excess / max(max(light, bound.a), 1e-6f);
    return interior ? lerp(value, bound.rgb, .92f * smoothstep(.22f, .93f, isolation)) : value;
}

// Reconstruction kernels cross silhouettes. Extend the adjacent *non-water* sample into
// the hole so a black placeholder cannot outline the horizon, wing or hull. Farther
// inside the hole a low-frequency sky proxy is enough. Neither contains a mirror ray.
float3 MirrorBackdrop(FrameData f, Texture2D<float4> samples, uint2 pixel)
{
    Texture2D<float4> guide = ResourceDescriptorHeap[g.seaGuide];
    int2 last = int2(f.width, f.height) - 1;
    const int2 offsets[4] = {int2(0, -1), int2(0, 1), int2(-1, 0), int2(1, 0)};
    [unroll]
    for (uint i = 0; i < 4; ++i)
    {
        int2 q = clamp(int2(pixel) + offsets[i], int2(0, 0), last);
        [branch]
        if (!MirroredSea(guide[q].a))
        {
            float4 other = samples[q];
            return other.rgb * (f.exposure / max(other.a, 1.0f));
        }
    }
    float3 ray = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(f.width, f.height));
    float grazing = 1.0f - saturate(abs(ray.y));
    return f.sky.meanRadiance * (f.exposure * lerp(0.05f, 1.0f, pow(grazing, 5.0f)));
}

// Turbo colormap (Mikhailov 2019), polynomial fit. x in [0, 1], returns sRGB-encoded color.
float3 Turbo(float x)
{
    x = saturate(x);
    const float4 kr = float4(0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f);
    const float4 kg = float4(0.09140261f, 2.19418839f, 4.84296658f, -14.18503333f);
    const float4 kb = float4(0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f);
    const float2 kr2 = float2(-152.94239396f, 59.28637943f);
    const float2 kg2 = float2(4.27729857f, 2.82956604f);
    const float2 kb2 = float2(-89.90310912f, 27.34824973f);
    float4 v4 = float4(1.0f, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return float3(dot(v4, kr) + dot(v2, kr2), dot(v4, kg) + dot(v2, kg2), dot(v4, kb) + dot(v2, kb2));
}

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    if (id.x >= f.width || id.y >= f.height)
    {
        return;
    }
    Texture2D<float4> accumulation = ResourceDescriptorHeap[g.accumulation];
    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output];

    float4 sum = accumulation[id.xy];
    float3 value = sum.a > 0.0f ? sum.rgb / sum.a : 0.0f;
    bool mirror = false;
    if (g.seaGuide != kInvalidIndex)
    {
        Texture2D<float4> guide = ResourceDescriptorHeap[g.seaGuide];
        float film = guide[id.xy].a;
        mirror = MirroredSea(film) && g.mirrorSea != kInvalidIndex;
        [branch]
        if (mirror)
        {
            value = LimitMirrorImpulse(accumulation, guide, id.xy, int2(f.width, f.height), value);
        }
        [branch]
        if (FilteredSea(film))
        {
            float3 ray = CameraRayDirection(f.camera, float2(id.xy) + 0.5f + f.jitter, float2(f.width, f.height));
            value = ResolveSea(accumulation, id.xy, uint2(f.width, f.height), ray, value, film);
        }
    }
    switch (f.debugView)
    {
    case kDebugNone:
    case kDebugDirect:
    case kDebugIndirect:
    case kDebugExternalGi:
    case kDebugGiIrradiance:
    case kDebugGiSpecular:
    case kDebugHybridDirect:
    case kDebugHybridGi:
    case kDebugHybridSpecular: value *= f.exposure; break; // radiance -> scene-linear
    case kDebugBaseColor:                                  // already linear reflectance
    case kDebugAlphaTests: break;                          // counts, to measure
    case kDebugIntersections:
    case kDebugBounces:
    case kDebugVolumeSteps:
    case kDebugVolumeSegments: value = SrgbToLinear(Turbo(value.r)); break;
    default: value = SrgbToLinear(value); break; // normals and scalars are shown as raw values
    }
    if (g.fog != kInvalidIndex)
    {
        float4 fog = FogInFront(f, id.xy);
        if (f.debugView == kDebugNone)
        {
            value = value * fog.a + fog.rgb;
        }
        if (g.fogTransmittance != kInvalidIndex)
        {
            RWTexture2D<float> transmittance = ResourceDescriptorHeap[g.fogTransmittance];
            transmittance[id.xy] = (g.fogTransmittanceScale != 0u ? transmittance[id.xy] : 1.0f) * fog.a;
        }
    }
    // No reflected radiance or virtual hit length enters temporal histories.
    if (g.mirrorSea != kInvalidIndex)
    {
        RWTexture2D<float4> layer = ResourceDescriptorHeap[g.mirrorSea];
        // Pack the mirror footprint in the coverage weight. Weight one leaves
        // the near field sharp. Zero belongs only to non-water samples.
        float weight = 1.0f;
        if (mirror && g.fogDepth != kInvalidIndex)
        {
            Texture2D<float> viewDepth = ResourceDescriptorHeap[g.fogDepth];
            float3 ray = CameraRayDirection(f.camera, float2(id.xy) + 0.5f + f.jitter, float2(f.width, f.height));
            float range = viewDepth[id.xy] / max(dot(ray, f.camera.forward.xyz), 1e-4f);
            // A pixel spans a much longer strip along the water at grazing incidence.
            // Use the mean plane so individual crests cannot switch the filter on and off.
            float pixel = 2.0f * f.camera.position.w * range / float(f.height);
            float strip = pixel / max(abs(ray.y), 0.04f);
            float spread = smoothstep(0.025f, 0.18f, strip);
            weight -= 0.5f * spread;
        }
        layer[id.xy] = mirror ? float4(value * weight, weight) : 0.0f;
    }
    [branch]
    if (mirror)
    {
        value = MirrorBackdrop(f, accumulation, id.xy);
    }
    output[id.xy] = float4(value, 1.0f);
    if (g.before != kInvalidIndex)
    {
        // The surfaces the march laid the volumes over, resolved as above (in real time, so sum.a is
        // also their sample count): equal to the output wherever no volume is in front.
        Texture2D<float4> surface = ResourceDescriptorHeap[g.surface];
        RWTexture2D<float4> before = ResourceDescriptorHeap[g.before];
        float3 alone = sum.a > 0.0f ? surface[id.xy].rgb / sum.a : 0.0f;
        before[id.xy] = float4(mirror ? value : alone * f.exposure, 1.0f);
    }
    if (g.specularHitDistance != kInvalidIndex)
    {
        Texture2D<float4> specularSignal = ResourceDescriptorHeap[g.specularSignal];
        RWTexture2D<float> hitDistance = ResourceDescriptorHeap[g.specularHitDistance];
        hitDistance[id.xy] = mirror ? 0.0f : specularSignal[id.xy].a;
    }
}
