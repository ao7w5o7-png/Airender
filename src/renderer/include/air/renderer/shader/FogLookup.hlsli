// The fog's media (FogShared.h, docs/architecture.md §8.38): their density at a point, delta tracking (the first real
// collision) and ratio tracking (transmittance) along a ray, and the layer's optical depth in closed form. Shared by
// C++ and HLSL; the including code includes Sampling.hlsli (Rand) and defines, before including this file:
//   float FogGridSample(FogMedium m, float3 uvw)   a fluid's density (0 - 1) at uvw over its box, trilinear
//
// Majorants: a box's, an ellipsoid's and a grid's density never exceeds `majorant` within its box; the layer's falls
// with height, so a ray crosses it in segments of half its falloff in height, each bounded by its density at the
// segment's lowest point, and a rising ray stops once what it could still meet is below 1e-4 of optical depth.
// Tracking is unbiased within that.
#ifndef AIR_RENDERER_FOG_LOOKUP_HLSLI
#define AIR_RENDERER_FOG_LOOKUP_HLSLI

#include "air/renderer/shader/FogShared.h"

AIR_CONST uint kFogSegments = 64u;        // a ray's segments through one medium, at most
AIR_CONST float kFogNegligible = 1e-4f;   // optical depth a rising ray may leave of the layer

// A lattice point's hash, in [0, 1).
float FogHash(int x, int y, int z)
{
    uint h = uint(x) * 0x8da6b343u ^ uint(y) * 0xd8163841u ^ uint(z) * 0xcb1ab31fu;
    h ^= h >> 13u;
    h *= 0x5bd1e995u;
    h ^= h >> 15u;
    return float(h & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

float FogSmooth(float x)
{
    x = saturate(x);
    return x * x * (3.0f - 2.0f * x);
}

// Value noise over the integer lattice, smoothly interpolated: [0, 1).
float FogValueNoise(float3 p)
{
    float fx = floor(p.x);
    float fy = floor(p.y);
    float fz = floor(p.z);
    int x = int(fx);
    int y = int(fy);
    int z = int(fz);
    float u = FogSmooth(p.x - fx);
    float v = FogSmooth(p.y - fy);
    float w = FogSmooth(p.z - fz);
    float a = lerp(FogHash(x, y, z), FogHash(x + 1, y, z), u);
    float b = lerp(FogHash(x, y + 1, z), FogHash(x + 1, y + 1, z), u);
    float c = lerp(FogHash(x, y, z + 1), FogHash(x + 1, y, z + 1), u);
    float d = lerp(FogHash(x, y + 1, z + 1), FogHash(x + 1, y + 1, z + 1), u);
    return lerp(lerp(a, b, v), lerp(c, d, v), w);
}

// Three octaves: [0, 1).
float FogNoise(float3 p)
{
    return 0.5f * FogValueNoise(p) + 0.3f * FogValueNoise(p * 2.03f + float3(17.1f, 3.7f, 8.9f)) +
           0.2f * FogValueNoise(p * 4.07f + float3(31.7f, 11.3f, 5.1f));
}

// A point in the medium's own frame (its centre the origin, turned about y).
float3 FogLocal(FogMedium m, float3 p)
{
    float3 d = p - m.center;
    float3 axisZ = float3(-m.axisX.z, 0.0f, m.axisX.x);
    return float3(dot(d, m.axisX), d.y, dot(d, axisZ));
}

float3 FogLocalDirection(FogMedium m, float3 d)
{
    float3 axisZ = float3(-m.axisX.z, 0.0f, m.axisX.x);
    return float3(dot(d, m.axisX), d.y, dot(d, axisZ));
}

// The medium's density at p without its noise, as a share (0 - 1) of `density`.
float FogMediumShape(FogMedium m, float3 p)
{
    if (m.type == kFogLayer)
    {
        return min(1.0f, exp(-(p.y - m.center.y) / m.edge));
    }
    float3 q = FogLocal(m, p);
    float3 h = m.halfExtent;
    if (m.type == kFogEllipsoid)
    {
        float r = length(float3(q.x / h.x, q.y / h.y, q.z / h.z));
        if (r >= 1.0f)
        {
            return 0.0f;
        }
        float inside = (1.0f - r) * min(min(h.x, h.y), h.z);
        return m.edge > 0.0f ? FogSmooth(inside / m.edge) : 1.0f;
    }
    float inside = min(min(h.x - abs(q.x), h.y - abs(q.y)), h.z - abs(q.z));
    if (inside <= 0.0f)
    {
        return 0.0f;
    }
    if (m.type == kFogGrid)
    {
        float3 uvw = float3((q.x + h.x) / (2.0f * h.x), (q.y + h.y) / (2.0f * h.y), (q.z + h.z) / (2.0f * h.z));
        return saturate(FogGridSample(m, uvw));
    }
    return m.edge > 0.0f ? FogSmooth(inside / m.edge) : 1.0f;
}

// Extinction per metre at p; `drift` moves the noise (the wind's, FogFrame).
float FogMediumDensity(FogMedium m, float3 p, float3 drift)
{
    float shape = FogMediumShape(m, p);
    if (shape <= 0.0f || m.noise <= 0.0f)
    {
        return m.density * shape;
    }
    float n = FogNoise((p + drift) * m.noiseFrequency);
    return m.density * shape * (1.0f - m.noise + 2.0f * m.noise * n);
}

// The ray's interval inside [lo, hi] along one axis, intersected with [t0, t1].
void FogSlab(float origin, float direction, float lo, float hi, AIR_INOUT(float) t0, AIR_INOUT(float) t1)
{
    if (abs(direction) < 1e-12f)
    {
        if (origin < lo || origin > hi)
        {
            t1 = -1.0f;
        }
        return;
    }
    float ta = (lo - origin) / direction;
    float tb = (hi - origin) / direction;
    t0 = max(t0, min(ta, tb));
    t1 = min(t1, max(ta, tb));
}

// Where o + t d, t in [0, tMax], may meet the medium: [t0, t1]; false where it cannot.
bool FogMediumInterval(FogMedium m, float3 o, float3 d, float tMax, AIR_OUT(float) t0, AIR_OUT(float) t1)
{
    t0 = 0.0f;
    t1 = tMax;
    if (m.density <= 0.0f)
    {
        return false;
    }
    if (m.type == kFogLayer)
    {
        return true;
    }
    float3 q = FogLocal(m, o);
    float3 v = FogLocalDirection(m, d);
    FogSlab(q.x, v.x, -m.halfExtent.x, m.halfExtent.x, t0, t1);
    FogSlab(q.y, v.y, -m.halfExtent.y, m.halfExtent.y, t0, t1);
    FogSlab(q.z, v.z, -m.halfExtent.z, m.halfExtent.z, t0, t1);
    return t0 < t1;
}

// The end of the segment from `a` (at most t1) and the majorant over it. The layer: a rising ray's segments climb half
// its falloff each (the density at their start bounds them), a sinking ray's above the layer's height fall by half
// their height over it, at least half the falloff (the density at their end bounds them), and once below it one
// segment takes the rest.
float FogSegment(FogMedium m, float3 o, float3 d, float a, float t1, AIR_OUT(float) majorant)
{
    if (m.type != kFogLayer)
    {
        majorant = m.majorant;
        return t1;
    }
    float ya = o.y + d.y * a;
    float b = t1;
    if (d.y > 1e-6f)
    {
        b = min(t1, a + max(0.5f * m.edge / d.y, 1.0f));
    }
    else if (d.y < -1e-6f && ya > m.center.y)
    {
        float drop = max(0.5f * m.edge, 0.5f * (ya - m.center.y));
        b = min(t1, a + max(drop / -d.y, 1.0f));
    }
    float lowest = min(ya, o.y + d.y * min(b, 1e9f));
    majorant = m.majorant * min(1.0f, exp(-(lowest - m.center.y) / m.edge));
    return b;
}

// What a rising ray could still meet of the layer beyond `a` is negligible.
bool FogLayerDone(FogMedium m, float3 o, float3 d, float a, float majorant)
{
    return m.type == kFogLayer && d.y > 1e-6f && o.y + d.y * a > m.center.y &&
           majorant * m.edge / d.y < kFogNegligible;
}

// The first real collision with the medium along o + t d within [0, tMax], by delta tracking.
bool FogMediumCollision(FogMedium m, float3 o, float3 d, float tMax, float3 drift, AIR_INOUT(uint) seed,
                        AIR_OUT(float) tHit)
{
    tHit = tMax;
    float t0;
    float t1;
    if (!FogMediumInterval(m, o, d, tMax, t0, t1))
    {
        return false;
    }
    float a = t0;
    for (uint segment = 0u; segment < kFogSegments && a < t1; ++segment)
    {
        float majorant;
        float b = FogSegment(m, o, d, a, t1, majorant);
        if (FogLayerDone(m, o, d, a, majorant))
        {
            break;
        }
        if (majorant > 0.0f)
        {
            float t = a;
            for (;;)
            {
                t -= log(1.0f - Rand(seed)) / majorant;
                if (t >= b)
                {
                    break;
                }
                if (Rand(seed) * majorant < FogMediumDensity(m, o + d * t, drift))
                {
                    tHit = t;
                    return true;
                }
            }
        }
        a = b;
    }
    return false;
}

// Transmittance through the medium along o + t d over [0, tMax], by ratio tracking; Russian roulette below 0.1.
float FogMediumTransmittance(FogMedium m, float3 o, float3 d, float tMax, float3 drift, AIR_INOUT(uint) seed)
{
    float t0;
    float t1;
    if (!FogMediumInterval(m, o, d, tMax, t0, t1))
    {
        return 1.0f;
    }
    float transmittance = 1.0f;
    float a = t0;
    for (uint segment = 0u; segment < kFogSegments && a < t1; ++segment)
    {
        float majorant;
        float b = FogSegment(m, o, d, a, t1, majorant);
        if (FogLayerDone(m, o, d, a, majorant))
        {
            break;
        }
        if (majorant > 0.0f)
        {
            float t = a;
            for (;;)
            {
                t -= log(1.0f - Rand(seed)) / majorant;
                if (t >= b)
                {
                    break;
                }
                transmittance *= max(1.0f - FogMediumDensity(m, o + d * t, drift) / majorant, 0.0f);
                if (transmittance < 0.1f)
                {
                    if (Rand(seed) >= transmittance * 10.0f)
                    {
                        return 0.0f;
                    }
                    transmittance = 0.1f;
                }
            }
        }
        a = b;
    }
    return transmittance;
}

// Henyey-Greenstein's phase function for the cosine between the light's direction of travel reversed and the
// viewer's (towards the light: 1 is straight ahead).
float FogHg(float g, float cosine)
{
    float denominator = 1.0f + g * g - 2.0f * g * cosine;
    return (1.0f - g * g) / (4.0f * 3.14159265f * denominator * sqrt(max(denominator, 1e-8f)));
}

// The share of the light from one hemisphere of directions that Henyey-Greenstein's phase function (anisotropy g)
// scatters towards a viewer looking along `view`: the hemisphere above the horizon (light from the sky, travelling
// down) for `up` = view.y, below it (light from the ground) for -view.y. Exact looking straight up (1 - B) and down
// (B, the back hemisphere's share: (1 - g^2) / (2 g) (1 / sqrt(1 + g^2) - 1 / (1 + g)); 0.084 at g = 0.7), linear in
// between (as the first moment of the phase function is): looking down into forward scattering fog, the sky's light
// scatters backwards towards the viewer, little of it.
float FogHemisphereShare(float g, float up)
{
    float back = abs(g) < 1e-3f ? 0.5f - 0.75f * g
                                : (1.0f - g * g) / (2.0f * g) * (rsqrt(1.0f + g * g) - 1.0f / (1.0f + g));
    return 0.5f + (0.5f - back) * clamp(up, -1.0f, 1.0f);
}

// Per unit of the sun's irradiance, the light a point of the fog scatters towards the viewer per unit of scattering
// coefficient, `cosine` between the view and the sun, `depth` the fog's optical depth towards the sun: its single
// scattering (times the sun's `visibility`), then its light scattered more than once as octaves of it (Wrenninge
// 2013): each a `share` of the one before, through half the optical depth and with half the anisotropy (light forward
// scattering carries deeper into the fog than its transmittance lets through, spread wider), and half as shadowed
// (it comes from around the shadows too).
float FogSunScattering(float g, float cosine, float depth, float share, float visibility)
{
    float light = FogHg(g, cosine) * visibility * exp(-depth);
    float weight = 1.0f;
    float shadowed = lerp(visibility, 1.0f, 0.5f);
    for (uint octave = 1u; octave < kFogOctaves; ++octave)
    {
        weight *= share;
        depth *= 0.5f;
        g *= 0.5f;
        light += weight * FogHg(g, cosine) * shadowed * exp(-depth);
    }
    return light;
}

// The layer's optical depth along `length` metres from height y0, rising dy per metre, without its noise (its mean;
// `length` may be 1e30: to the end). 1e30 where it is unbounded (a ray sinking for ever).
float FogLayerOpticalDepth(FogMedium m, float y0, float dy, float length)
{
    float h = m.center.y;
    float scaleHeight = m.edge;
    if (abs(dy) < 1e-6f)
    {
        return length >= 1e29f ? 1e30f : m.density * min(1.0f, exp(-(y0 - h) / scaleHeight)) * length;
    }
    float y1 = y0 + dy * min(length, 1e9f);
    float lo = min(y0, y1);
    float hi = max(y0, y1);
    float perHeight = 1.0f / abs(dy); // metres of ray per metre of height
    if (dy < 0.0f && length >= 1e29f)
    {
        return 1e30f;
    }
    // Below h the density is constant, above it falls by e every scaleHeight metres.
    float below = max(min(hi, h) - lo, 0.0f) * perHeight;
    float a = max(lo, h);
    float above = hi > a ? scaleHeight * perHeight * (exp(-(a - h) / scaleHeight) - exp(-(hi - h) / scaleHeight)) : 0.0f;
    return m.density * (below + above);
}

#endif
