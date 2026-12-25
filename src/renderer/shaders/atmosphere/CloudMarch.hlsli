// The real-time clouds' ray march (docs/architecture.md §8.19), shared by their passes. In the manner
// of Schneider's real-time clouds (SIGGRAPH 2015-2023): the
// density is marched in steps rather than tracked, empty space is skipped whole (here the majorant
// cells of CloudLookup.hlsli, which bound the density as a signed distance field bounds
// voxels). Cumulus resolves the moving fringe towards the sun, then continues through a light volume
// shared across views. The broken deck uses a short march and the two-stream approximation below.
// March one ray per block and reconstruct the render at full resolution
// (CloudReconstruct.hlsl). The cirrus above the layer is
// a thin sheet: its single scattering of the sun in closed form and the sky's light it scatters.
//
// The including shader includes SceneShared.h, RaytracerShared.h and CloudMarchShared.h and declares
// `g` (CloudMarchConstants) before this file.

SamplerState gLinearClamp : register(s0);
SamplerState gLinearWrap : register(s2);

float3 SkyTableLoad(uint texel)
{
    StructuredBuffer<float> table = ResourceDescriptorHeap[g.skyTable];
    return float3(table[texel * 3u], table[texel * 3u + 1u], table[texel * 3u + 2u]);
}

float4 AerialInscatterSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialInscatter];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

float4 AerialTransmittanceSample(SkyData sky, float3 uvw)
{
    Texture3D<float4> table = ResourceDescriptorHeap[sky.aerialTransmittance];
    return table.SampleLevel(gLinearClamp, uvw, 0.0f);
}

#include "air/renderer/shader/CloudBase.hlsli"

float FilteredCloudDetail(CloudData c, float3 uvw, float3 response)
{
    Texture3D<float> detail = ResourceDescriptorHeap[c.detailTexture];
    float erosion = detail.SampleLevel(gLinearWrap, uvw, 0.0f);
#if !defined(AIR_CLOUD_SKY_MAP) && !defined(AIR_CLOUD_SHADOW_MAP)
    if (c.cumulus != 0u)
    {
        float billow = (erosion - 0.5f) * response.x;
        erosion = 0.5f + billow;
        if (response.y == 0.0f)
        {
            return erosion;
        }
        // Skew the finer cells around a moving billow. Integer combinations
        // of the tile axes keep every wrapped face continuous.
        float3 q = 3.0f * uvw.yzx + float3(-uvw.z, uvw.x, uvw.y);
        q += float3(0.17f, 0.64f, 0.35f) + billow * float3(0.16f, -0.12f, 0.09f);
        float curl = (detail.SampleLevel(gLinearWrap, q, 0.0f) - 0.5f) * response.y;
        erosion += (1.06f + 0.40f * billow) * curl;
        if (response.z > 0.0f)
        {
            float3 r = 8.0f * uvw.zxy + 0.084f * float3(curl, -billow, billow - curl);
            float grain = detail.SampleLevel(gLinearWrap, r, 0.0f);
            float fine = response.z * (grain - 0.5f);
            erosion += 0.78f * fine;
            // As in Cloud Lab, warp each band by the preceding cells. The
            // last band is about 7 m at unit scale. Fade it before it aliases.
            float finest = smoothstep(0.49f, 1.0f, response.z);
            if (finest > 0.0f)
            {
                float3 w = 17.0f * uvw.yzx + float3(uvw.x, -uvw.z, uvw.y);
                w += 0.060f * float3(fine, curl - fine, -curl);
                float scallop = detail.SampleLevel(gLinearWrap, w, 0.0f) - 0.5f;
                erosion += 0.47f * finest * scallop;
            }
        }
        erosion = saturate(erosion);
    }
#endif
    return erosion;
}

float CloudDetailSample(CloudData c, float3 uvw)
{
    return FilteredCloudDetail(c, uvw, 1.0f);
}

float CloudMajorantLoad(CloudData c, uint cell)
{
    StructuredBuffer<float> majorants = ResourceDescriptorHeap[c.majorants];
    float bound = majorants[cell];
#ifdef AIR_CLOUD_DIRECT_BASE
    // Short jumps around a silhouette diverge across adjacent camera rays.
    // Keep the ordinary DDA within five cells of occupied space.
    return bound < -5.0f ? bound : max(bound, 0.0f);
#else
    return bound;
#endif
}

#include "air/renderer/shader/Camera.hlsli"
#include "air/renderer/shader/Sampling.hlsli"
#include "air/renderer/shader/CloudLookup.hlsli"
#include "air/renderer/shader/SkyLookup.hlsli"

FrameData LoadFrame()
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    return frames[g.frameSlot];
}

bool CloudCameraMoving()
{
    return g.offset == kInvalidIndex;
}

// A clear texel keeps a small weight so a wholly clear footprint still
// reconstructs a finite fallback depth. Both sides of the filter use it.
float CloudDepthWeight(float transmittance)
{
    return 1.001f - transmittance;
}

float2 CloudPixelOffset()
{
    if (CloudCameraMoving())
    {
        return 0.5f * (g.stride - 1.0f) + float2(g.shiftX, g.shiftY);
    }
    return float2(g.offset % kCloudStride, g.offset / kCloudStride);
}

// The gradient used for subpixel sampling shows up as long diagonal streaks along a
// grazing edge when used again for the depth of the first droplet. Decorrelate the two.
float CloudViewOffset(CloudData c, uint2 pixel, float ign, float cycle)
{
    if (c.cumulus != 0u)
    {
        uint seed = Pcg(pixel.y ^ 0xadf8ce91u) ^ pixel.x;
        ign = Rand(seed);
    }
    return frac(ign + cycle * 0.618034f + 0.25f);
}

// Give the sun its own sequence, including at newly revealed screen edges.
float CloudLightOffset(CloudData c, uint2 pixel, float ign, float cycle)
{
    float offset = ign * 0.7548777f;
    if (c.cumulus != 0u)
    {
        uint seed = Pcg(pixel.x) ^ pixel.y;
        offset = Rand(seed);
    }
    return frac(offset + cycle * 0.4142136f);
}

// The sun's light at a step: its single scattering (the clouds' phase function, the optical depth
// towards the sun) and the light that scattered more than once, which the clouds diffuse: in thick
// clouds (optical depths of tens) it falls off as the two-stream solution of a conservative slab,
// 1 / (1 + 3/4 (1 - g) tau), not exponentially (octaves of single scattering, Wrenninge et al. 2013, came
// out 50% dark inside cumulus). Its scale, slope and forward lobe matched to the path traced clouds.
static const float kCloudMsScale = 3.5f;
static const float kCloudMsSlope = 0.5f;
// Where the clouds thin out (their eroded fringe) little light has scattered more than once: the
// diffused light scales with the density to this power.
static const float kCloudMsEdge = 0.5f;
// The light scattered more than once keeps some of the droplets' forward peak (Henyey-Greenstein's g) where it leaves
// the cloud on through its far side. Isotropic, the clouds came out 1.8 times as bright as the path tracer's with the
// sun behind the camera, and their sides lit from behind 13% dark.
static const float kCloudMsForward = 0.25f;
// Where much cloud lies beyond a point (away from the sun, along its line: `behind`, optical depth), the light it
// diffused comes back out of the side it entered, as off a thick slab: g falls to kCloudMsForward / (1 + behind /
// kCloudMsIsotropic). With g fixed, the sunlit faces of towering cumulus seen with the sun behind the camera came out
// 25 - 30% dark against the path tracer (the brightest quarter of their pixels 0.6 - 0.68 of its light), the cores of
// fair-weather cumulus 10%; with it 0.82 - 0.87 and 1.0 (docs/architecture.md §8.19).
static const float kCloudMsIsotropic = 10.0f;
// The sky's light at a height h (0 at the base, 1 at the heaps' tops) of the layer: kCloudAmbientBottom +
// (1 - kCloudAmbientBottom) h of the light the sky sends from above, and the reverse share from below.
static const float kCloudAmbientBottom = 0.3f;
static const float kCloudAmbientScale = 0.3f;
// The march ends where the clouds let less than this through, and takes them for opaque there: what is left (some
// optical depth past 6) let the sun's disc, a billion nits, shine through thick clouds as a white dot.
static const float kCloudOpaque = 0.003f;


// The optical depth along the sun's line through p across the whole layer: the shadow map (CloudShadow.hlsl, from the
// base up, the sun no lower than 3 degrees as there) where that line meets the base.
float CloudLineDepth(CloudData c, float3 p, float3 sun)
{
    float3 s = normalize(float3(sun.x, max(sun.y, 0.05f), sun.z));
    float back = max(CloudAltitude(p) - c.bottom, 0.0f) / s.y;
    float2 q = float2(p.x - c.baseOffsetX, p.z - c.baseOffsetZ) - float2(s.x, s.z) * back;
    Texture2D<float> map = ResourceDescriptorHeap[c.shadowMap];
    return map.SampleLevel(gLinearWrap, q / c.tileSize, 0.0f);
}

// The optical depth from p towards the sun in `samples` steps that grow by 1.6 from 20 m (8 reach
// 1.4 km), each sampled at `jitter` (0..1) along it. Samples at fixed places stamped the outlines of
// the clouds they reached into the light as bands; jittered, the frames average them out.
float CloudSunDepth(CloudData c, float3 p, float3 sun, uint samples, float jitter)
{
    float depth = 0.0f;
    float start = 0.0f;
    float segment = 20.0f;
    for (uint i = 0u; i < samples; ++i)
    {
        float3 q = p + sun * (start + jitter * segment);
        if (CloudAltitude(q) > c.top)
        {
            break;
        }
        // A long shadow interval spans several slices of the deck. Use mean
        // erosion there and retain the moving fringe for the local taps.
        if (segment < 2.0f * c.sliceHeight || samples > 8u)
        {
            depth += CloudDensity(c, q) * segment;
        }
        else
        {
            float base = CloudBaseAtHeight(c, CloudColumn(c, q), CloudAltitude(q) - c.bottom);
            float erosion = 0.5f * c.detailStrength * (1.0f - base);
            depth += saturate((base - erosion) * c.sharpness / (1.0f - erosion)) * segment;
        }
        start += segment;
        segment *= 1.6f;
    }
    return depth * c.extinction;
}

// The tile wraps horizontally. Clamp only the height to texel centres so a cloud at its
// condensation level cannot read the light of a high crown through the bottom of the texture.
float3 CloudLightCoord(float2 uv, float altitude, float slices)
{
    float pad = 0.5f / slices;
    return float3(uv, clamp(altitude, pad, 1.0f - pad));
}

// The majorants skip whole empty cells. Inside a mixed cell, use the baked
// shape to reject empty space and solid cores before evaluating any flow.
float CumulusDensity(CloudData c, float3 p, float3 response, out float baseDensity)
{
    float altitude = CloudAltitude(p);
    float base = CloudBaseAtHeight(c, CloudColumn(c, p), altitude - c.bottom);
    // Preserve the shape before erosion for the local lighting model.
    baseDensity = saturate(base);
    if (base <= 0.0f || c.detailStrength <= 0.0f)
    {
        return saturate(base * c.sharpness);
    }
    float worst = c.detailStrength * (1.0f - base);
    if ((base - worst) * c.sharpness >= 1.0f - worst)
    {
        return 1.0f;
    }

    // CloudDetailFlow blends two phases of the same noise. Sample the heavier
    // one first. The other can only add between zero and its weight in erosion.
    float3 uvw = float3(p.x - c.detailOffsetX, p.z - c.detailOffsetZ, altitude - c.detailOffsetY) / c.detailPeriod;
    float detail;
    if (c.flowAmount > 0.0f)
    {
        float3 q = float3(p.x - c.baseOffsetX, altitude, p.z - c.baseOffsetZ);
        float3 flow = CloudFlowField(c, q).xzy * (c.flowAmount / c.detailPeriod);
        float phase0 = frac(c.flowPhase);
        float phase1 = frac(c.flowPhase + 0.5f);
        float w = abs(1.0f - 2.0f * phase0);
        float primary = FilteredCloudDetail(c, frac(uvw - flow * (w > 0.5f ? phase1 : phase0)), response);
        float lo = max(w, 1.0f - w) * primary * worst;
        float hi = lo + min(w, 1.0f - w) * worst;
        if (lo >= base)
        {
            return 0.0f;
        }
        if ((base - hi) * c.sharpness >= 1.0f - hi)
        {
            return 1.0f;
        }
        detail = primary;
        if (w > 0.0f && w < 1.0f)
        {
            float secondary = FilteredCloudDetail(c, frac(uvw - flow * (w > 0.5f ? phase0 : phase1)), response);
            detail = w > 0.5f ? lerp(secondary, primary, w) : lerp(primary, secondary, w);
        }
    }
    else
    {
        detail = FilteredCloudDetail(c, frac(uvw), response);
    }
    float erosion = detail * c.detailStrength * (1.0f - base);
    // Ease the transition out of the eroded surface without moving the zero contour.
    return smoothstep(0.0f, 1.0f, (base - erosion) / (1.0f - erosion) * c.sharpness);
}

// Filter out erosion smaller than a long light step. Keep a soft edge like the light volume.
float CumulusMeanDensity(CloudData c, float3 p)
{
    float base = CloudBaseAtHeight(c, CloudColumn(c, p), CloudAltitude(p) - c.bottom);
    float edge = c.detailStrength * 0.5f;
    return smoothstep(-0.24f, 1.24f, (base - edge * (1.0f - base)) * c.sharpness);
}

// Anchor the short sun path in the view sample's moving detail. At the default
// spacing a second evaluation of the flow can cost eight texture samples.
// Fade into the filtered base instead. Finer light budgets resolve the flow directly.
float CumulusSunDepth(CloudData c, float3 p, float density, float3 sun, uint samples, float jitter)
{
    float reach = 10.0f * c.sliceHeight;
    float unit = reach / float(samples * samples);
    // With fewer than five intervals the first segment is too long to use a point at its start.
    uint first = samples >= 5u ? 1u : 0u;
    float depth = first != 0u ? density * unit : 0.0f;
    // In the five-interval path, integrate the four filtered intervals in
    // pairs. Each query carries the exact combined length of its two segments.
    uint stride = samples == 5u ? 2u : 1u;
    jitter = stride == 2u ? lerp(0.5f, jitter, 0.5f) : jitter;
    for (uint i = first; i < samples; i += stride)
    {
        float width = float(stride * (2u * i + stride)) * unit;
        float t = float(i * i) * unit + width * jitter;
        float3 q = p + sun * t;
        float mass;
        if (samples > 8u && t <= c.sliceHeight * 1.5f)
        {
            float unused;
            mass = CumulusDensity(c, q, 1.0f, unused);
        }
        else
        {
            mass = CumulusMeanDensity(c, q);
            mass = lerp(density, mass, smoothstep(0.0f, 0.75f * c.sliceHeight, t));
        }
        depth += mass * width;
    }
    float3 end = p + sun * reach;
    float altitude = (CloudAltitude(end) - c.bottom) / (c.top - c.bottom);
    float farDepth = 0.0f;
    if (altitude < 1.0f)
    {
        Texture3D<float4> volume = ResourceDescriptorHeap[g.lightVolume];
        float3 uvw = CloudLightCoord(CloudColumn(c, end), altitude, kCloudLightSlices);
        float encoded = volume.SampleLevel(gLinearWrap, uvw, 0.0f).r;
        farDepth = (rcp(max(encoded, 0.04f)) - 1.0f) / 0.24f;
    }
    return depth * c.extinction + farDepth;
}

// The sky's mean radiance over the upper (rgb of .up) and lower hemispheres (.down), from 8 directions
// each.
struct CloudAmbient
{
    float3 up;
    float3 down;
};

#include "CloudLocalLight.hlsli"
#ifdef AIR_CLOUD_SEGMENT
#include "CloudSegment.hlsli"
#endif

float3 CumulusLight(CloudData c, float3 p, float density, float baseDensity, float3 sun, float3 irradiance,
                    CloudAmbient ambient, float mu, float phase, float rimPhase, uint samples, float jitter,
                    bool hasSun, float farLight, CloudScatterBasis basis)
{
    float2 uv = CloudColumn(c, p);
    float h = CloudAltitude(p) - c.bottom;
    float altitude = h / (c.top - c.bottom);
    Texture3D<float4> volume = ResourceDescriptorHeap[g.lightVolume];
    Texture3D<float4> bounce = ResourceDescriptorHeap[g.lightBounce];
    float3 uvw = CloudLightCoord(uv, altitude, kCloudLightSlices);
    float4 aperture = volume.SampleLevel(gLinearWrap, uvw, 0.0f);
    const float slices = float(kCloudLightSlices / kCloudLightBlock);
    float3 coarse = CloudLightCoord(uv, altitude, slices);
    float4 neighbourhood = bounce.SampleLevel(gLinearWrap, coarse, 0.0f);
#ifndef AIR_CLOUD_SKY_MAP
#ifdef AIR_CLOUD_NEURAL
    const bool learned = true;
#else
    bool learned = g.neuralLight != 0u;
#endif
    if (learned)
    {
        float reach = 10.0f * c.sliceHeight;
        float3 path = 0.0f;
        if (hasSun && farLight < 1.0f)
        {
            // One filtered base probe at the centre of interval four in the
            // eight-step training path. Do not evaluate moving erosion here.
            float3 end = p + sun * reach;
            float endHeight = (CloudAltitude(end) - c.bottom) / (c.top - c.bottom);
            float3 at = CloudLightCoord(CloudColumn(c, end), endHeight, kCloudLightSlices);
            float4 endpoint = volume.SampleLevel(gLinearWrap, at, 0.0f);
            path.rb = endHeight >= 1.0f ? float2(1.0f, 0.0f) : endpoint.rb;
            path.g = CumulusMeanDensity(c, p + sun * (reach * (20.5f / 64.0f)));
        }
        float4 context = float4(baseDensity, sun.y, density, reach * c.extinction);
        float3 weights = PredictCloudInscatter(aperture, neighbourhood, path, context, altitude,
                                                basis, farLight, hasSun);
        return irradiance * weights.x + ambient.up * weights.y + ambient.down * weights.z;
    }
#endif
    // The volume already integrates four heights. Reserve the two extra local
    // density probes for the mode that resolves moving erosion towards the sun.
    float sky = aperture.g;
    if (samples > 8u)
    {
        sky = lerp(sky, CloudOpening(c, uv, h, 1.0f), 0.32f);
    }
    float below = lerp(aperture.a, neighbourhood.a, 0.25f);
    float upper = 0.115f + 0.11f * altitude + (0.22f + 0.25f * altitude) * sky;
    float lower = (0.15f + 0.15f * below) * (1.0f - 0.56f * altitude);
    float3 fill = ambient.up * upper + ambient.down * lower;
    if (!hasSun)
    {
        return fill;
    }

    // The indirect sky and distant banks share the cached beam and diffuse return.
    float tau = (rcp(max(aperture.r, 0.04f)) - 1.0f) / 0.24f;
    float wide = 4.0f * neighbourhood.b;
#ifndef AIR_CLOUD_SKY_MAP
    if (farLight < 1.0f)
    {
        tau = lerp(CumulusSunDepth(c, p, density, sun, samples, jitter), tau, farLight);
        // Gather diffuse return across nearby gaps, biased slightly upward.
        float step = 0.64f * float(kCloudLightBlock) / float(kCloudLightSize);
        float hi = CloudLightCoord(uv, altitude + 0.86f / slices, slices).z;
        float lo = CloudLightCoord(uv, altitude - 0.42f / slices, slices).z;
        float localWide = bounce.SampleLevel(gLinearWrap, float3(uv + float2(step, step), hi), 0.0f).b +
                          bounce.SampleLevel(gLinearWrap, float3(uv - float2(step, step), hi), 0.0f).b +
                          bounce.SampleLevel(gLinearWrap, float3(uv + float2(step, -step), lo), 0.0f).b +
                          bounce.SampleLevel(gLinearWrap, float3(uv - float2(step, -step), lo), 0.0f).b;
        wide = lerp(localWide, wide, farLight);
    }
#endif
    // Successive scatterings diffuse farther and retain less of the forward peak. The light
    // re-emitted by nearby sunlit cloud reaches across the creases between adjacent thermals.
    float first = (0.41f + 0.10f * mu) * exp(-0.32f * tau);
    float second = (0.22f + 0.02f * mu) * exp(-0.094f * tau);
    float tail = 0.068f * exp(-0.034f * tau);
    float multiple = (first + second + tail) * (0.17f + 0.44f * sqrt(density));
    float indirect = 0.04f * aperture.b + 0.15f * neighbourhood.b + 0.042f * wide;
    // In frontal light the beam and the first orders illuminate the same ridges.
    // A broad shadow above the sample limits the diffuse return into these pockets.
    float frontal = smoothstep(-0.2f, 0.85f, -mu);
    float relief = lerp(0.89f + 0.14f * sky, 0.40f + 0.53f * sky, frontal);
    float rim = rimPhase * 0.62f * sqrt(density) * exp(-0.55f * tau);
    return fill + irradiance * (phase * exp(-tau) + rim + (multiple + indirect) * relief);
}

CloudAmbient SkyAmbient(SkyData sky)
{
    CloudAmbient a;
    a.up = float3(0.0f, 0.0f, 0.0f);
    a.down = float3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < 8u; ++i)
    {
        float phi = (float(i) + 0.5f) * (kTwoPi / 8.0f);
        float y = i % 2u == 0u ? 0.3f : 0.8f;
        float r = sqrt(1.0f - y * y);
        float3 d = float3(r * cos(phi), y, r * sin(phi));
        a.up += SkyRadiance(sky, d);
        a.down += SkyRadiance(sky, float3(d.x, -d.y, d.z));
    }
    a.up *= 1.0f / 8.0f;
    a.down *= 1.0f / 8.0f;
    return a;
}

struct CloudRay
{
    float3 light;        // what the clouds add along the ray (nits, through the air in front)
    float transmittance; // what they leave of what lies behind
    float depth;         // where their light comes from (its weighted mean distance); without clouds
                         // the middle of the layer
    float inverseSquare; // the same weights' mean of 1 / distance^2: with a moving camera's (harmonic) depth, how
                         // far apart the distances its light comes from lie (CloudDepthSpread)
};

// The sky's light the cirrus scatters towards the viewer, of what it takes from the sky above (thin
// and forward scattering: mostly the light from above, carried on downwards).
static const float kCirrusAmbientScale = 1.0f;
// Light scattered on forwards inside the sheet (twice or more), which single scattering leaves out: the
// sun's term grows by this times the optical depth along the ray.
static const float kCirrusForward = 0.6f;

// The cirrus sheet's light along o + t d (nits, before the air in front) and what it lets through:
// the sun's single scattering through a thin slab of optical depth tau seen at a cosine muV and lit
// at muS, phase p (1 / muV) exp(-tau / muV) (1 - exp(-tau (1 / muS - 1 / muV))) / (1 / muS - 1 / muV),
// and the sky's light from above scattered as the sheet dims it.
float4 MarchCirrus(FrameData f, float3 o, float3 d, float tMax, CloudAmbient ambient, AIR_OUT(float) tCirrus)
{
    CloudData c = f.clouds;
    float depth;
    if (!CirrusCrossing(c, o, d, 1.0f, tMax, tCirrus, depth))
    {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    float3 p = o + d * tCirrus;
    float3 up = normalize(float3(p.x / kCloudPlanetRadius, 1.0f, p.z / kCloudPlanetRadius));
    float invMuV = 1.0f / max(abs(dot(d, up)), kCirrusMinCosine);
    float tau = depth / invMuV; // vertical
    float transmittance = exp(-depth);
    float3 light = kCirrusAmbientScale * ambient.up * (1.0f - transmittance);
    if (HasSun(f.sky))
    {
        float3 sun = f.sky.sunDirection;
        float invMuS = 1.0f / max(dot(sun, up), kCirrusMinCosine);
        float k = invMuS - invMuV;
        float slab = abs(k * tau) > 1e-4f ? (1.0f - exp(-tau * k)) / k : tau;
        light += f.sky.sunRadiance * SunSolidAngle(f.sky) *
                 (CloudPhase(c, dot(d, sun)) * invMuV * transmittance * slab * (1.0f + kCirrusForward * depth));
    }
    return float4(light, transmittance);
}

#ifdef AIR_CLOUD_CAPTURE_RAYS
// Offline only. SampleCamera supplies the writer and runs this same traversal.
void RecordInterval(FrameData f, uint index, float3 o, float3 d, float endT, float len, float2 mean,
                    float2 slope, float3 response, float3 source, float3 sunlight, CloudAmbient ambient,
                    float mu, float phase, float rim, float farLight, CloudScatterBasis basis, float incoming);
#endif

// The layer along the march `m` (begun along o + t d): its light and transmittance into `ray`, the
// weights of its distances into weightSum, depthSum and inverseSquareSum.
void MarchLayer(FrameData f, float3 o, float3 d, float offset, float lightOffset, uint maxSteps, uint lightSamples,
                CloudAmbient ambient, AIR_INOUT(CloudMarch) m, AIR_INOUT(CloudRay) ray, AIR_INOUT(float) weightSum,
                AIR_INOUT(float) depthSum, AIR_INOUT(float) inverseSquareSum)
{
    CloudData c = f.clouds;
    bool sun = HasSun(f.sky);
    float3 sunDirection = f.sky.sunDirection;
    float3 unshadowedSun = sun ? f.sky.sunRadiance * SunSolidAngle(f.sky) : float3(0.0f, 0.0f, 0.0f);
    float cosSun = dot(d, sunDirection);
    float cloudPhase = CloudPhase(c, cosSun);
    // Low orders retain a broader forward lobe than the direct beam, most visible at a thin rim.
    float rimPhase = HgPhase(0.48f, cosSun);
    CloudScatterBasis basis = CloudInscatterBasis(cosSun, cloudPhase, rimPhase);
    // Away from the forward peak, five intervals retain the local density anchor
    // and cover the same distance to the light cache. Keep the full budget near
    // the sun and leave the 9-12 sample mode that resolves moving erosion alone.
    if (c.cumulus != 0u && lightSamples <= 8u)
    {
        float forward = smoothstep(0.88f, 0.995f, cosSun);
        lightSamples = min(lightSamples, 5u + uint(3.0f * forward + 0.5f));
    }
    // The aerial table starts at the scene floor. A downward lookup there stops at
    // the ground even when the segment is high in the air. Use the corresponding
    // upward air column for those segments.
    float3 airDirection = float3(d.x, abs(d.y), d.z);
    if (c.cumulus != 0u && sun)
    {
        // At grazing angles keep a cool skylight in shadowed pockets. The hemisphere
        // average includes the bright, warm horizon even in a deep, upward-facing cleft.
        float lowSun = 1.0f - smoothstep(0.08f, 0.55f, sunDirection.y);
        ambient.up *= lerp(float3(0.92f, 0.99f, 1.12f), float3(0.84f, 0.92f, 1.56f), lowSun);
        ambient.down *= lerp(float3(0.92f, 0.98f, 1.08f), float3(0.8f, 0.87f, 1.27f), lowSun);
        unshadowedSun *= lerp(1.0f, float3(1.13f, 0.97f, 0.94f), lowSun);
    }
    bool adaptive = lightSamples <= 8u;
    uint steps = 0u;
    // Keep the footprint and the spacing independent of camera velocity.
    float pixelAngle = 2.0f * f.camera.position.w / float(f.height);
    const float pixelSpan = 2.15f;
    float footprint = pixelAngle * pixelSpan * (6.0f / c.detailPeriod);
    // A thin fringe needs at least two depth samples per visible cell.
    // Fade the fine octaves before the axial grid resolves them as slices.
    const float axialFilter = 2.2f;
#ifdef AIR_CLOUD_SKY_MAP
    const bool fineView = false;
#else
    bool fineView = c.cumulus != 0u;
#endif
    // At telephoto angles a distant interval can span a whole visible wisp.
    // Keep the ordinary distance ramp for wide views and the indirect sky.
    float zoom = fineView ? 1.0f - smoothstep(0.075f, 0.20f, f.camera.position.w) : 0.0f;
    float stepSlope = lerp(0.004f, 0.0034f, zoom);
    // Near the eye use t(n) = n * (first + growth * n). A skipped cell
    // must not set the phase. Blend back to the normal spacing farther out.
#ifdef AIR_CLOUD_SEGMENT
    const float intervalScale = 1.5f;
    float previousT = m.t;
    float2 previousDensity = 0.0f;
#else
    const float intervalScale = 1.0f;
#endif
    float rate = fineView ? 0.67f * intervalScale : 1.0f;
#if defined(AIR_CLOUD_SEGMENT) && !defined(AIR_CLOUD_CAPTURE_RAYS)
    // Two clear endpoints cannot tell the network about an intervening
    // wisp. Keep the quadratic grid finer nearby. The offline capture
    // also covers the wider 1.5x intervals used on distant banks.
    float first = 2.8f * rate;
    float growth = 0.0145f * rate * rate;
#else
    float first = 3.5f * rate;
    float growth = 0.022f * rate * rate;
#endif
    const float fineEnd = 5800.0f;
    float t = m.t;
    float step = 30.0f;
    bool started = false;
    float t0;
    float t1;
    float majorant;
    while (steps < maxSteps && ray.transmittance > kCloudOpaque && NextCloudSegment(c, m, t0, t1, majorant))
    {
#ifdef AIR_CLOUD_SEGMENT
        // Finish a nonempty interval at a known zero before skipping a gap.
        bool closeGap = majorant <= 0.0f && previousDensity.x > 0.0f;
#else
        const bool closeGap = false;
#endif
        if (majorant <= 0.0f && !closeGap)
        {
            // Seek the first sample beyond the gap on re-entry.
            if (c.cumulus != 0u)
            {
                started = false;
            }
            continue; // empty: skipped whole
        }
        // Inside a cloud a 30 m step can span the whole visible part of a ray.
        step = clamp(t0 * stepSlope, 30.0f, 250.0f);
        if (!fineView && c.cumulus != 0u)
        {
            step = lerp(8.0f, step, smoothstep(0.0f, 2400.0f, t0));
        }
        // Fade the local lighting refinements out over distant banks. Use the
        // same distance ramp for the extra spacing, once per occupied cell.
        float farLight = adaptive && c.cumulus != 0u ? smoothstep(11000.0f, 21500.0f, t0) : 0.0f;
        if (adaptive && c.cumulus == 0u)
        {
            // Near-horizontal rays can follow the deck for tens of kilometres.
            // Grow the spacing with distance without changing the near samples.
            step *= 1.0f + 0.82f * smoothstep(3600.0f, 17500.0f, t0);
        }
        step = min(250.0f, step * (1.0f + 0.16f * farLight)) * rate;
        t = max(t, t0);
        if (!started)
        {
#ifdef AIR_CLOUD_SEGMENT
            previousDensity = 0.0f;
            previousT = t0;
#endif
            if (fineView && t0 < fineEnd)
            {
                float phase = 2.0f * t0 / (sqrt(first * first + 4.0f * growth * t0) + first);
                float n = ceil(phase - offset) + offset;
                t = max(t0, n * (first + growth * n));
            }
            else
            {
                // Keep the grid phase across empty majorant cells, including
                // the constant-spacing range just beyond the quadratic grid.
                t = fineView ? max(t0, (ceil(t0 / step - offset) + offset) * step) : t0 + offset * step;
            }
            started = true;
        }
        if (closeGap)
        {
            t = t0;
        }
        while (t < t1 && steps < maxSteps && ray.transmittance > kCloudOpaque)
        {
            // Coarsen the integration behind accumulated extinction.
            float hidden = adaptive ? 1.0f - smoothstep(0.04f, 0.55f, ray.transmittance) : 0.0f;
            float viewStep = step;
            if (fineView && t < fineEnd)
            {
                // t(n+1) - t(n). Widen the filter with the step when nearby
                // droplets would exhaust the budget before reaching the next bank.
                float spacing = sqrt(first * first + 4.0f * growth * t) + growth;
                viewStep = lerp(spacing, step, smoothstep(1800.0f, fineEnd, t));
                viewStep = CloudNearStep(viewStep, t, steps, maxSteps);
                float tail = 1.0f - smoothstep(0.045f, 0.30f, ray.transmittance);
                hidden *= lerp(tail, 1.0f, smoothstep(1550.0f, 3900.0f, t));
            }
            float span = min(250.0f, viewStep * (1.0f + 1.65f * hidden));
            float3 p = o + d * t;
            float baseDensity = 0.0f;
#ifdef AIR_CLOUD_SKY_MAP
            float density = c.cumulus != 0u ? CumulusMeanDensity(c, p) : CloudDensity(c, p);
#else
            // Filter along the ray as well as across it. Use the unoccluded
            // spacing so changes in transmittance do not animate the erosion.
            float coverage = max(t * footprint, viewStep * (axialFilter / (intervalScale * c.detailPeriod)));
            // The skewed octave has axes of length sqrt(10) in the detail tile.
            float3 response = 1.0f - smoothstep(0.17f, 1.0f, coverage * float3(1.0f, 3.16f, 8.0f));
#ifdef AIR_CLOUD_SEGMENT
            float density = closeGap ? 0.0f : CumulusDensity(c, p, response, baseDensity);
#else
            float density = c.cumulus != 0u ? CumulusDensity(c, p, response, baseDensity) : CloudDensity(c, p);
#endif
#endif
            float sampleT = t;
#ifdef AIR_CLOUD_SEGMENT
            // Each endpoint costs a single density evaluation shared by both intervals.
            // At the camera extend the first density back to the eye.
            float2 endpoint = float2(density, baseDensity);
            float2 start = previousT <= 0.0f ? endpoint : previousDensity;
            float2 mean = 0.5f * (start + endpoint);
            float2 slope = endpoint - start;
            float lengthMetres = t - previousT;
            previousDensity = endpoint;
            previousT = t;
            density = lengthMetres > 0.0f ? mean.x : 0.0f;
#endif
            // A nonempty cell still contains gaps. Charge only lit samples
            // so probing clear air cannot cut off the next bank of clouds.
            if (density > 0.0f)
            {
                ++steps;
#ifdef AIR_CLOUD_SEGMENT
                float2 transport = CloudSegment(mean, slope, lengthMetres, c, response.z, t,
                                               sampleT, density, baseDensity);
                p = o + d * sampleT;
                float opticalDepth = transport.x;
                float sourceGain = transport.y;
#else
                float extinction = c.extinction * density;
                if (c.cumulus != 0u)
                {
                    // Open up a short path through the nearest droplets, fading back to
                    // the full extinction of the body. Sun and shadow rays are unchanged.
                    float nearDensity = lerp(0.055f, 0.16f, density);
                    extinction *= lerp(nearDensity, 1.0f, smoothstep(0.0f, kCloudNearReach, t));
                }
                float opticalDepth = extinction * span;
                const float sourceGain = 1.0f;
#endif
                // Inside the layer every ray enters at the eye. Trace the cirrus shadow from
                // the scattering point so flying under a strand cannot dim the entire bank.
                float3 sunLight = unshadowedSun;
                if (sun && c.cirrusDepth > 0.0f)
                {
                    sunLight *= CirrusTransmittance(c, p, sunDirection, 1e30f);
                }
                float jitter = CloudCameraMoving() ? 0.5f : frac(lightOffset + float(steps) * 0.618034f);
                float3 inscattered;
                if (c.cumulus != 0u)
                {
                    inscattered = CumulusLight(c, p, density, baseDensity, sunDirection, sunLight, ambient, cosSun,
                                               cloudPhase, rimPhase, lightSamples, jitter, sun, farLight, basis);
#ifdef AIR_CLOUD_CAPTURE_RAYS
                    RecordInterval(f, steps - 1u, o, d, t, lengthMetres, mean, slope, response, inscattered,
                                   sunLight, ambient, cosSun, cloudPhase, rimPhase, farLight, basis, ray.transmittance);
#endif
                }
                else
                {
                    float h = saturate((CloudAltitude(p) - c.bottom) / min(c.top - c.bottom, c.sliceLinear));
                    float upper = lerp(kCloudAmbientBottom, 1.0f, h);
                    float lower = lerp(1.0f, kCloudAmbientBottom, h);
                    inscattered = kCloudAmbientScale * (ambient.up * upper + ambient.down * lower);
                    if (sun)
                    {
                        float depth = CloudSunDepth(c, p, sunDirection, lightSamples, jitter);
                        float behind = max(CloudLineDepth(c, p, sunDirection) - depth, 0.0f);
                        float msPhase = HgPhase(kCloudMsForward / (1.0f + behind / kCloudMsIsotropic), cosSun);
                        float multiple = kCloudMsScale * pow(density, kCloudMsEdge) * msPhase /
                                         (1.0f + kCloudMsSlope * depth);
                        inscattered += sunLight * (cloudPhase * exp(-depth) + multiple);
                    }
                }
                // Integrated over the step with the step's own extinction (Hillaire 2016): no light is
                // created however long the step.
                float stepTransmittance = exp(-opticalDepth);
                // Once less than 1.8% can get through, approximate the remaining
                // scattering with this sample. Keep its weight in the integral.
                if (adaptive && c.cumulus != 0u && ray.transmittance * stepTransmittance < 0.018f)
                {
                    stepTransmittance = 0.0f;
                }
                float weight = ray.transmittance * (1.0f - stepTransmittance);
                float3 light = inscattered * (c.albedo * sourceGain);
                if (f.sky.aerialDistance > 0.0f)
                {
                    // Apply air at each scattering distance. Evaluating it once at the
                    // mean depth lets a distant cloud darken a translucent nearby fringe.
                    Aerial air = AerialPerspective(f.sky, airDirection, sampleT);
                    light = air.inscatter + air.transmittance * light;
                    weight *= 1.0f - smoothstep(22000.0f, 78000.0f, sampleT);
                }
                ray.light += weight * light;
                weightSum += weight;
                // Translation moves a layer by an amount proportional to 1/t.
                // Average that displacement along the ray as well as across
                // rays. A distant bank must not pin a moving fringe in place.
                depthSum += weight * (CloudCameraMoving() ? rcp(max(sampleT, 0.1f)) : sampleT);
                inverseSquareSum += weight * rcp(max(sampleT * sampleT, 0.01f));
                ray.transmittance *= stepTransmittance;
            }
            if (closeGap)
            {
                started = false;
                break;
            }
            t += span;
        }
    }
}

// The clouds along o + t d up to tMax, including the cirrus. `offset` and `lightOffset` in
// [0, 1) shift the steps along the ray and towards the sun (a frame's jitter); each step along the ray
// shifts its samples towards the sun on by the golden ratio, so that one ray already averages over
// their places.
CloudRay MarchClouds(FrameData f, float3 o, float3 d, float tMax, float offset, float lightOffset, uint maxSteps,
                     uint lightSamples)
{
    CloudData c = f.clouds;
    CloudRay ray;
    ray.light = float3(0.0f, 0.0f, 0.0f);
    ray.transmittance = 1.0f;
    ray.depth = min(CloudCrossing(MakeCloudCurve(o, d), 0.5f * (c.bottom + c.top), 0.0f), kCloudMaxDistance);
    CloudAmbient ambient = SkyAmbient(f.sky);
    float weightSum = 0.0f;
    float depthSum = 0.0f;
    float inverseSquareSum = 0.0f;
    float layerEntry = 0.0f;
    CloudMarch m;
    if (BeginCloudMarch(c, o, d, tMax, m))
    {
        layerEntry = m.t;
        if (f.sky.aerialDistance > 0.0f)
        {
            // Contributions past the end of the aerial fade have zero weight.
            m.tEnd = min(m.tEnd, 78000.0f);
        }
        MarchLayer(f, o, d, offset, lightOffset, maxSteps, lightSamples, ambient, m, ray, weightSum, depthSum,
                   inverseSquareSum);
        if (f.sky.aerialDistance > 0.0f)
        {
            // Beyond the visible range the missing weight belongs to the sky.
            ray.transmittance = saturate(1.0f - weightSum);
        }
        if (ray.transmittance <= kCloudOpaque)
        {
            ray.transmittance = 0.0f;
        }
    }
    // The sheet is above the bank, so its crossing is either before the whole
    // interval or after it. Attenuate the farther layer's depth weights with its light.
    float tCirrus;
    float4 cirrus = MarchCirrus(f, o, d, tMax, ambient, tCirrus);
    if (cirrus.w < 1.0f)
    {
        Aerial air = AerialPerspective(f.sky, float3(d.x, abs(d.y), d.z), tCirrus);
        float3 light = air.inscatter * (1.0f - cirrus.w) + air.transmittance * float3(cirrus.x, cirrus.y, cirrus.z);
        bool inFront = tCirrus < layerEntry;
        float toSheet = inFront ? 1.0f : ray.transmittance;
        float toBank = inFront ? cirrus.w : 1.0f;
        ray.light = toBank * ray.light + toSheet * light;
        ray.transmittance *= cirrus.w;
        float weight = toSheet * (1.0f - cirrus.w);
        weightSum = toBank * weightSum + weight;
        depthSum = toBank * depthSum + (CloudCameraMoving() ? weight / max(tCirrus, 0.1f) : weight * tCirrus);
        inverseSquareSum = toBank * inverseSquareSum + weight * rcp(max(tCirrus * tCirrus, 0.01f));
    }
    if (weightSum > 1e-4f)
    {
        ray.depth = CloudCameraMoving() ? weightSum / depthSum : depthSum / weightSum;
        ray.inverseSquare = inverseSquareSum / weightSum;
    }
    else
    {
        ray.inverseSquare = rcp(max(ray.depth * ray.depth, 0.01f));
    }
    return ray;
}
