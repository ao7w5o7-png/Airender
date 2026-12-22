// Sky radiance, the sun's disc and the air in front of things from SkyData and its tables
// (SkyShared.h). Shared by C++ and HLSL; the including code defines, before including this file:
//   float3 SkyTableLoad(uint texel)   linear sRGB radiance of texel y * width + x, nits
//   float4 AerialInscatterSample(SkyData sky, float3 uvw)      the aerial perspective tables at
//   float4 AerialTransmittanceSample(SkyData sky, float3 uvw)  texture coordinates (trilinear, clamping)
// and, where it defines AIR_SKY_AERIAL_PARTS (for AerialPerspectiveParts):
//   float4 AerialMultipleSample(SkyData sky, float3 uvw)       the table of the light scattered more than once
#ifndef AIR_RENDERER_SKY_LOOKUP_HLSLI
#define AIR_RENDERER_SKY_LOOKUP_HLSLI

#include "air/renderer/shader/SkyShared.h"

// Radiance of the sky (without the sun's disc) towards `direction`, bilinear between texel centres.
float3 SkyLayerRadiance(float2 uv, uint width, uint height, uint offset)
{
    float x = clamp(uv.x * float(width) - 0.5f, 0.0f, float(width - 1u));
    float y = clamp(uv.y * float(height) - 0.5f, 0.0f, float(height - 1u));
    uint x0 = min(uint(x), width - 2u);
    uint y0 = min(uint(y), height - 2u);
    float fx = x - float(x0);
    float fy = y - float(y0);
    uint row0 = offset + y0 * width;
    uint row1 = row0 + width;
    float3 bottom = lerp(SkyTableLoad(row0 + x0), SkyTableLoad(row0 + x0 + 1u), fx);
    float3 top = lerp(SkyTableLoad(row1 + x0), SkyTableLoad(row1 + x0 + 1u), fx);
    return lerp(bottom, top, fy);
}

float3 SkyRadiance(SkyData sky, float3 direction)
{
    if (sky.width == 0u)
        return sky.uniformRadiance;
    return SkyLayerRadiance(SkyTableUv(direction, sky.sunDirection), sky.width, sky.height, 0u);
}

// Keep the actual angle to the sun on both sides of the horizon. Interpolate
// in physical height, including the interval from the scene to the first layer.
float3 CameraSkyRadiance(SkyData sky, float3 direction, float height)
{
    if (sky.width == 0u || height <= 0.0f)
        return SkyRadiance(sky, direction);
    float2 uv = SkyTableUv(direction, sky.sunDirection);
    float h = min(height / kCameraSkyStep, float(kCameraSkyLayers * kCameraSkyLayers));
    uint layer = min(uint(sqrt(h)), kCameraSkyLayers - 1u);
    float blend = saturate((h - float(layer * layer)) / float(2u * layer + 1u));
    uint stride = kCameraSkyWidth * kCameraSkyHeight;
    uint upper = sky.width * sky.height + layer * stride;
    float3 lo = layer == 0u ? SkyLayerRadiance(uv, sky.width, sky.height, 0u)
                            : SkyLayerRadiance(uv, kCameraSkyWidth, kCameraSkyHeight, upper - stride);
    float3 hi = SkyLayerRadiance(uv, kCameraSkyWidth, kCameraSkyHeight, upper);
    return lerp(lo, hi, blend);
}

// The air between a viewer in the scene and what it sees at `distance` along `direction`: the light
// it scatters towards the viewer (nits) and the fraction of the light from behind that gets
// through. None without a physical sky.
struct Aerial
{
    float3 inscatter;
    float3 transmittance;
};

// The tables' coordinates for the air over `distance` along `direction`, and the share of the first slice's light
// (104 m) it holds below that slice (1 beyond). The air's density barely changes over the first slice, so its light
// and its extinction grow there in proportion to the distance: read between slices 0 and 1, whose square-root spacing
// interpolates in the distance's square root, they came out 3.2 times too large at 10 m and 10 times at 1 m.
float3 AerialTableUvw(SkyData sky, float3 direction, float distance, AIR_OUT(float) share)
{
    float2 uv = SkyTableUv(direction, sky.sunDirection);
    float slices = float(sky.aerialSlices);
    float first = sky.aerialDistance / ((slices - 1.0f) * (slices - 1.0f));
    share = saturate(distance / first);
    float w = (sqrt(saturate(max(distance, first) / sky.aerialDistance)) * (slices - 1.0f) + 0.5f) / slices;
    return float3(uv.x, uv.y, w);
}

Aerial AerialPerspective(SkyData sky, float3 direction, float distance)
{
    Aerial air;
    air.inscatter = float3(0.0f, 0.0f, 0.0f);
    air.transmittance = float3(1.0f, 1.0f, 1.0f);
    if (sky.aerialDistance <= 0.0f)
    {
        return air;
    }
    float share;
    float3 uvw = AerialTableUvw(sky, direction, distance, share);
    float4 inscatter = AerialInscatterSample(sky, uvw);
    float4 transmittance = AerialTransmittanceSample(sky, uvw);
    air.inscatter = float3(inscatter.x, inscatter.y, inscatter.z) * (kAerialInscatterScale * share);
    air.transmittance = 1.0f - (1.0f - float3(transmittance.x, transmittance.y, transmittance.z)) * share;
    return air;
}

#ifdef AIR_SKY_AERIAL_PARTS
// The air's light split by where it comes from: `sun` the sun's light scattered once (lit where the sun reaches the
// air), `sky` the light scattered more than once, which the air takes from the whole sky and the planet's ground (lit
// where the sky reaches it); together AerialPerspective's inscatter.
struct AerialParts
{
    float3 sun;
    float3 sky;
    float3 transmittance;
};

AerialParts AerialPerspectiveParts(SkyData sky, float3 direction, float distance)
{
    AerialParts air;
    air.sun = float3(0.0f, 0.0f, 0.0f);
    air.sky = float3(0.0f, 0.0f, 0.0f);
    air.transmittance = float3(1.0f, 1.0f, 1.0f);
    if (sky.aerialDistance <= 0.0f)
    {
        return air;
    }
    float share;
    float3 uvw = AerialTableUvw(sky, direction, distance, share);
    float4 inscatter = AerialInscatterSample(sky, uvw);
    float4 multiple = AerialMultipleSample(sky, uvw);
    float4 transmittance = AerialTransmittanceSample(sky, uvw);
    float3 all = float3(inscatter.x, inscatter.y, inscatter.z) * (kAerialInscatterScale * share);
    air.sky = min(float3(multiple.x, multiple.y, multiple.z) * (kAerialInscatterScale * share), all);
    air.sun = all - air.sky;
    air.transmittance = 1.0f - (1.0f - float3(transmittance.x, transmittance.y, transmittance.z)) * share;
    return air;
}

// Where along a camera ray of `distance` metres the air's light is sampled: t drawn with a density proportional to the
// air's transmittance from the camera, exp(-tau t / distance) for the optical depth tau of the transmittance over the
// whole ray (its channels' mean), as the air's light per metre falls; uniform where the air is clear (and within the
// tables' first slice, 104 m, where the lookups grow in proportion to the distance). Kept short of the surface.
float AirSamplePoint(float3 transmittance, float distance, float u)
{
    float tau = -log(max((transmittance.x + transmittance.y + transmittance.z) * (1.0f / 3.0f), 1e-6f));
    float x = tau > 1e-3f ? -log(1.0f - u * (1.0f - exp(-tau))) / tau : u;
    return min(x, 1.0f - 1e-3f) * distance;
}
#endif

bool HasSun(SkyData sky)
{
    return sky.sunRadiance.x + sky.sunRadiance.y + sky.sunRadiance.z > 0.0f;
}

// Solid angle of the sun's disc: the inverse pdf of sampling it uniformly.
float SunSolidAngle(SkyData sky)
{
    return 2.0f * kSkyPi * (1.0f - sky.sunCosRadius);
}

// A direction uniformly within the sun's disc (cone sampling).
float3 SampleSunDirection(SkyData sky, float2 u)
{
    float cosTheta = 1.0f - u.x * (1.0f - sky.sunCosRadius);
    float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
    float phi = 2.0f * kSkyPi * u.y;
    float3 w = sky.sunDirection;
    // Orthonormal basis around w (Duff et al. 2017).
    float s = w.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (s + w.z);
    float b = w.x * w.y * a;
    float3 t = float3(1.0f + s * w.x * w.x * a, s * b, -s * w.x);
    float3 bt = float3(b, s + w.y * w.y * a, -w.y);
    return t * (sinTheta * cos(phi)) + bt * (sinTheta * sin(phi)) + w * cosTheta;
}

#endif
