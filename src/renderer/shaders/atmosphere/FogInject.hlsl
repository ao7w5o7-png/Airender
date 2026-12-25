// Fog.Inject (FroxelFogShared.h, docs/architecture.md §8.38): a thread per froxel. Its media's density at its
// centre (every frame: gases and drifting noise move without a lag), and the light it scatters towards the camera:
//   the sun's   E_sun HG(g, cos) V_sun T_layer: its disc's irradiance, the phase function between the camera's ray and
//               the sun, the visibility of a point of its disc from a point in the froxel (a ray through the scene and
//               the clouds' shadow, and a short march through the fog's boxes and gases: their own shadows), and the
//               layer's transmittance towards the sun in closed form (every frame);
//   the sky's   V_sky (L_sky + L_ground) / 2: the sky's mean radiance over the upper hemisphere and the ground's over
//               the lower (its albedo under the sun and the sky), isotropic, through the share of the upper hemisphere
//               a ray from the froxel finds open;
//   the lights' the light groups' (the brightest at the camera), one drawn by its contribution and its shadow ray;
// and the higher orders: the sun's as octaves of its single scattering, the others' as a share of theirs. The visibilities and the lights' light are traced every `rate`-th frame in
// turn (every frame where the froxel has no history), at a point jittered within the froxel, and kept over at most
// `maxFrames` traced frames in a history reprojected through the previous camera. Froxels behind the column's farthest
// surface are not lit (their history empties: they trace when they come into view).

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "air/renderer/shader/FroxelFogShared.h"

[[vk::push_constant]] ConstantBuffer<FroxelConstants> g : register(b0);

#include "air/renderer/shader/SceneAccess.hlsli"
#include "air/renderer/shader/Sampling.hlsli"
#include "air/renderer/shader/CloudLookup.hlsli"
#include "air/renderer/shader/CloudMaps.hlsli"
#include "air/renderer/shader/SkyLookup.hlsli"
#include "air/renderer/shader/FogLookup.hlsli"
#include "air/renderer/shader/Camera.hlsli"

FroxelFrame LoadFroxelFrame()
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.froxelData];
    return data.Load<FroxelFrame>(g.froxelOffset);
}

LightGroup LoadFroxelLight(uint i)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.froxelData];
    return data.Load<LightGroup>(g.froxelOffset + uint(sizeof(FroxelFrame)) + i * uint(sizeof(LightGroup)));
}

float SliceDepth(FroxelFrame fr, float s)
{
    return fr.nearDepth * (pow(fr.depthRatio, s / float(fr.gridZ)) - 1.0f);
}

float DepthSlice(FroxelFrame fr, float depth)
{
    return float(fr.gridZ) * log(max(depth, 0.0f) / fr.nearDepth + 1.0f) / log(fr.depthRatio);
}

// A direction of the upper hemisphere, uniform over it, from u (Fibonacci points for the sky's mean).
float3 UniformUpper(float2 u)
{
    float y = u.x;
    float r = sqrt(max(0.0f, 1.0f - y * y));
    float phi = 2.0f * kCloudPi * u.y;
    return float3(r * cos(phi), y, r * sin(phi));
}

// The fog's own shadow towards the sun: a short march through each box, ellipsoid and gas the ray crosses (the layer
// is in closed form).
float LocalSunTransmittance(FroxelFrame fr, float3 p, float3 wi, float u)
{
    float depth = 0.0f;
    for (uint i = 0u; i < fr.mediaCount; ++i)
    {
        FogMedium m = LoadFogMedium(fr.mediaTable, i);
        float t0;
        float t1;
        if (m.type == kFogLayer || !FogMediumInterval(m, p, wi, 1e30f, t0, t1))
        {
            continue;
        }
        const uint steps = 8u;
        float dt = (t1 - t0) / float(steps);
        for (uint k = 0u; k < steps; ++k)
        {
            depth += FogMediumDensity(m, p + wi * (t0 + (float(k) + u) * dt), fr.drift) * dt;
        }
    }
    return exp(-depth);
}

[numthreads(4, 4, 4)]
void Main(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    gTextureSets = f.textureSets;
    FroxelFrame fr = LoadFroxelFrame();

    float3 skyMean = f.sky.meanRadiance; // over the upper hemisphere
    if (id.x >= fr.gridX || id.y >= fr.gridY || id.z >= fr.gridZ)
    {
        return;
    }

    RWTexture3D<float4> scatter = ResourceDescriptorHeap[g.scatter];
    RWTexture3D<float4> historyOut = ResourceDescriptorHeap[g.historyOut];
    RWTexture3D<float2> visibilityOut = ResourceDescriptorHeap[g.visibilityOut];
    Texture2D<float> tileDepth = ResourceDescriptorHeap[g.tileDepth];
    float2 size = float2(f.width, f.height);
    float z0 = SliceDepth(fr, float(id.z));
    if (z0 > tileDepth[id.xy])
    {
        scatter[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        historyOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        visibilityOut[id] = float2(0.0f, 0.0f);
        return;
    }

    // The froxel's centre and its media there.
    float3 eye = f.camera.position.xyz;
    float3 forward = f.camera.forward.xyz;
    float2 pixel = (float2(id.xy) + 0.5f) * float(fr.tile);
    float3 view = CameraRayDirection(f.camera, pixel, size);
    float zc = SliceDepth(fr, float(id.z) + 0.5f);
    float3 p = eye + view * (zc / max(dot(view, forward), 1e-4f));
    float sigmaT = 0.0f;
    float sigmaS = 0.0f;
    float anisotropy = 0.0f;
    for (uint i = 0u; i < fr.mediaCount; ++i)
    {
        FogMedium m = LoadFogMedium(fr.mediaTable, i);
        float density = FogMediumDensity(m, p, fr.drift);
        sigmaT += density;
        sigmaS += density * m.albedo;
        anisotropy += density * m.albedo * m.anisotropy;
    }
    anisotropy = sigmaS > 0.0f ? anisotropy / sigmaS : 0.0f;
    if (!(sigmaT > 1e-7f))
    {
        scatter[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        historyOut[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        visibilityOut[id] = float2(0.0f, 0.0f);
        return;
    }

    // Its history, through the previous camera.
    float4 history = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float2 visibility = float2(0.0f, 0.0f);
    if ((fr.flags & kFroxelHistory) != 0u)
    {
        float3 previousEye = f.previousCamera.position.xyz;
        float previousDepth = dot(p - previousEye, f.previousCamera.forward.xyz);
        float2 previousPixel = CameraProject(f.previousCamera, p, 1.0f, size);
        float3 uvw = float3(previousPixel / (float2(fr.gridX, fr.gridY) * float(fr.tile)),
                            DepthSlice(fr, previousDepth) / float(fr.gridZ));
        if (previousDepth > 0.0f && all(uvw >= 0.0f) && all(uvw <= 1.0f))
        {
            Texture3D<float4> historyIn = ResourceDescriptorHeap[g.historyIn];
            Texture3D<float2> visibilityIn = ResourceDescriptorHeap[g.visibilityIn];
            history = historyIn.SampleLevel(gLinearClamp, uvw, 0.0f);
            visibility = visibilityIn.SampleLevel(gLinearClamp, uvw, 0.0f);
        }
    }
    uint froxel = (id.z * fr.gridY + id.y) * fr.gridX + id.x;
    bool trace = history.w < 0.5f || (Pcg(froxel) + fr.frame) % max(fr.rate, 1u) == 0u;
    float3 sunDirection = f.sky.sunDirection;
    bool sun = MaxComponent(f.sky.sunRadiance) > 0.0f && sunDirection.y > -0.1f;
    if (trace)
    {
        uint seed = Pcg(froxel + Pcg(fr.frame + 0x464f4721u));
        // A point within the froxel.
        float2 jitterPixel = (float2(id.xy) + Rand2(seed)) * float(fr.tile);
        float3 jitterView = CameraRayDirection(f.camera, jitterPixel, size);
        float zj = SliceDepth(fr, float(id.z) + Rand(seed));
        float3 q = eye + jitterView * (zj / max(dot(jitterView, forward), 1e-4f));
        float sunVisibility = 0.0f;
        if (sun)
        {
            float3 wi = SampleSunDirection(f.sky, Rand2(seed));
            if (TraceVisible(q, wi, 1e30f))
            {
                sunVisibility = (f.flags & kFlagCloudMaps) != 0u ? CloudShadowMapTransmittance(f.clouds, q, wi)
                                                                 : CloudTransmittance(f.clouds, q, wi, 1e30f, seed);
                sunVisibility *= LocalSunTransmittance(fr, q, wi, Rand(seed));
                sunVisibility *= ParticleSunTransmittance(f.particleShade, q, 0.0f); // (the gases': the march's)
            }
        }
        float3 skyDirection = UniformUpper(Rand2(seed));
        float skyOpen = TraceVisible(q, skyDirection, 1e30f) ? 1.0f : 0.0f;
        // One light group, drawn by its contribution, and its shadow ray.
        float3 lights = float3(0.0f, 0.0f, 0.0f);
        float total = 0.0f;
        float3 chosen = float3(0.0f, 0.0f, 0.0f);
        float chosenWeight = 0.0f;
        float3 chosenDirection = float3(0.0f, 1.0f, 0.0f);
        float chosenReach = 0.0f;
        float pick = Rand(seed);
        for (uint l = 0u; l < fr.lightCount; ++l)
        {
            LightGroup light = LoadFroxelLight(l);
            float3 toLight = light.centre - q;
            float distance2 = dot(toLight, toLight);
            float distance = sqrt(distance2);
            float3 w = toLight / max(distance, 1e-6f);
            float flat = length(light.normalArea);
            float intensity = max(dot(light.normalArea, -w), 0.0f) + max(light.area - flat, 0.0f) * 0.25f;
            float3 c = light.radiance * (intensity / max(distance2, light.radius * light.radius)) *
                       HgPhase(anisotropy, dot(view, w));
            float weight = Luminance(c);
            if (!(weight > 0.0f))
            {
                continue;
            }
            total += weight;
            if (pick * total < weight)
            {
                chosen = c;
                chosenWeight = weight;
                chosenDirection = w;
                chosenReach = distance - 1.05f * light.radius;
            }
        }
        if (chosenWeight > 0.0f && chosenReach > 0.0f && TraceVisible(q, chosenDirection, chosenReach))
        {
            lights = chosen * (total / chosenWeight) * f.exposure;
        }
        float count = min(history.w + 1.0f, float(max(fr.maxFrames, 1u)));
        float w = 1.0f / count;
        history = float4(lerp(history.rgb, lights, w), count);
        visibility = lerp(visibility, float2(sunVisibility, skyOpen), w);
    }
    historyOut[id] = history;
    visibilityOut[id] = visibility;

    // The light it scatters per metre towards the camera.
    float layerDepth = 0.0f; // the layer's optical depth towards the sun
    if ((fr.flags & kFroxelLayer) != 0u)
    {
        FogMedium layer = LoadFogMedium(fr.mediaTable, 0u);
        layerDepth = sunDirection.y > 0.0f ? FogLayerOpticalDepth(layer, p.y, sunDirection.y, 1e30f) : 1e30f;
    }
    float layerToSun = exp(-layerDepth);
    float3 sunIrradiance = f.sky.sunRadiance * SunSolidAngle(f.sky);
    float albedo = sigmaS / sigmaT;
    // The share of the light scattered once that scatters again (FogSunScattering's octaves): `multiple` of the albedo
    // (a share that grew with the local density, as the optical depth around, lit the dense fog at the ground too
    // brightly and the thin fog above it too dimly against tracking).
    float share = fr.multiple * albedo;
    float3 sunLight = float3(0.0f, 0.0f, 0.0f);
    if (sun)
    {
        sunLight = sunIrradiance * FogSunScattering(anisotropy, dot(view, sunDirection), layerDepth, share, visibility.x);
    }
    float3 ground =
        fr.groundAlbedo * (sunIrradiance * (max(sunDirection.y, 0.0f) * layerToSun / kCloudPi) + skyMean);
    // The sky's light from above and the ground's from below, by how much of each the phase function turns towards
    // the camera; the sky's and the lights' higher orders: a share of their single scattering.
    float upper = FogHemisphereShare(anisotropy, view.y);
    float3 diffuse = (visibility.y * (upper * skyMean + (1.0f - upper) * ground)) * f.exposure + history.rgb;
    float3 light = sunLight * f.exposure + diffuse * (1.0f + share);
    scatter[id] = float4(sigmaS * light, sigmaT);
}
