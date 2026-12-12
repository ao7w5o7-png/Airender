// Ripples on still water (renderer::Material::ripples, docs/architecture.md §8.37), shared by C++ and HLSL: the slopes of
// a height field over the horizontal plane that bend a pond's or a pool's shading normal, made after photographs of such
// water (a courtyard's reflecting pool, garden ponds in a breeze and around fountains: §8.37). One set of waves: the
// wind's, of 50 cm - 5 cm about its heading (their slopes' variance peaking at 15 cm, the shorter the wider their
// spread), at 0.30 - 0.87 m/s (omega^2 = g k + sigma / rho k^3). Where the gusts strike the water (cat's paws,
// RipplePatch: irregular patches of a few metres that drift at a quarter to half of the wind's speed and change their
// shape as they go, and fronts of gusts tens of metres apart that sweep the pond) they rise whole; in the lulls between
// them, and in calm air, a fifth of them is left (kRippleCalmShare): the water never lies quite still, its reflections
// bent into gentle wobbles rather than a perfect mirror. Over a pixel's footprint the waves shorter than it fade, and
// the variance of their slopes goes to the lobe (as the sea's, IntegratorParams::seaLobe): far water dulls its
// reflections where the gusts ripple it, as in the photographs, instead of sparkling. Periodic over kRippleTile metres
// (whole cycles and noise cells: the render origin's moves, multiples of it, leave the water as it was) and over
// kRipplePeriod seconds (whole cycles: the clock wraps without a jump).
#ifndef AIR_RENDERER_RIPPLES_HLSLI
#define AIR_RENDERER_RIPPLES_HLSLI

#include "air/renderer/shader/HlslCompat.h"

AIR_CONST uint kRippleWaves = 32u;
AIR_CONST float kRippleTile = 1024.0f;  // metres
AIR_CONST float kRipplePeriod = 256.0f; // seconds
AIR_CONST float kRippleTwoPi = 6.28318530718f;
// The share of the waves left where no gust strikes the water, and in calm air.
AIR_CONST float kRippleCalmShare = 0.2f;

// The waves, longest first: its wave number (radians per metre), its frequency (Hz, from the dispersion above with
// g = 9.81 m/s^2 and sigma / rho = 7.4e-5 m^3/s^2, rounded to a multiple of 1 / kRipplePeriod), the cosine and sine of
// its direction from the wind's heading, its phase (cycles) and its slope's weight (their mean square 1). Wave numbers
// at the middles of 32 equal steps of log k over [2 pi / 50 cm, 2 pi / 5 cm]; the weights' squares a normal curve of
// log k about 15 cm (deviation 0.5); directions from a normal lobe of 30 + 30 u degrees (u: the step's place, 0 - 1)
// at the golden ratio's points (i + 1) 0.618 + 0.5, phases at (i + 1) 0.414 + 0.5.
AIR_CONST float kRippleTable[6u * kRippleWaves] = {
    13.0267f, 1.800781f, 0.80797f, -0.58922f, 0.91421f, 0.35028f, // 48.2 cm
    13.9986f, 1.867188f, 0.94073f, 0.33916f, 0.32843f, 0.41226f, // 44.9 cm
    15.0430f, 1.933594f, 0.97776f, -0.20971f, 0.74264f, 0.48020f, // 41.8 cm
    16.1653f, 2.007812f, 0.44351f, 0.89627f, 0.15685f, 0.55358f, // 38.9 cm
    17.3714f, 2.078125f, 0.99074f, 0.13574f, 0.57107f, 0.63160f, // 36.2 cm
    18.6674f, 2.156250f, 0.87823f, -0.47824f, 0.98528f, 0.71318f, // 33.7 cm
    20.0602f, 2.234375f, 0.82995f, 0.55784f, 0.39949f, 0.79702f, // 31.3 cm
    21.5568f, 2.320312f, 0.99590f, -0.09046f, 0.81371f, 0.88152f, // 29.1 cm
    23.1651f, 2.402344f, 0.52534f, -0.85089f, 0.22792f, 0.96495f, // 27.1 cm
    24.8934f, 2.492188f, 0.94979f, 0.31289f, 0.64214f, 1.04539f, // 25.2 cm
    26.7507f, 2.585938f, 0.93308f, -0.35968f, 0.05635f, 1.12087f, // 23.5 cm
    28.7465f, 2.679688f, 0.55439f, 0.83226f, 0.47056f, 1.18941f, // 21.9 cm
    30.8912f, 2.781250f, 0.99802f, 0.06290f, 0.88478f, 1.24915f, // 20.3 cm
    33.1959f, 2.882812f, 0.72224f, -0.69164f, 0.29899f, 1.29837f, // 18.9 cm
    35.6726f, 2.992188f, 0.84543f, 0.53409f, 0.71320f, 1.33563f, // 17.6 cm
    38.3341f, 3.101562f, 0.97589f, -0.21827f, 0.12742f, 1.35980f, // 16.4 cm
    41.1941f, 3.218750f, -0.38657f, -0.92226f, 0.54163f, 1.37015f, // 15.3 cm
    44.2675f, 3.339844f, 0.96709f, 0.25442f, 0.95584f, 1.36635f, // 14.2 cm
    47.5702f, 3.468750f, 0.83832f, -0.54518f, 0.37006f, 1.34853f, // 13.2 cm
    51.1193f, 3.597656f, 0.61143f, 0.79130f, 0.78427f, 1.31723f, // 12.3 cm
    54.9332f, 3.738281f, 0.99895f, -0.04584f, 0.19848f, 1.27340f, // 11.4 cm
    59.0316f, 3.878906f, 0.41916f, -0.90791f, 0.61270f, 1.21835f, // 10.6 cm
    63.4359f, 4.031250f, 0.87470f, 0.48467f, 0.02691f, 1.15367f, // 9.9 cm
    68.1687f, 4.187500f, 0.92398f, -0.38245f, 0.44113f, 1.08117f, // 9.2 cm
    73.2546f, 4.351562f, 0.04248f, 0.99910f, 0.85534f, 1.00278f, // 8.6 cm
    78.7200f, 4.523438f, 0.98670f, 0.16254f, 0.26955f, 0.92050f, // 8.0 cm
    84.5931f, 4.707031f, 0.65904f, -0.75211f, 0.68377f, 0.83627f, // 7.4 cm
    90.9044f, 4.898438f, 0.66990f, 0.74245f, 0.09798f, 0.75191f, // 6.9 cm
    97.6866f, 5.101562f, 0.98157f, -0.19112f, 0.51219f, 0.66910f, // 6.4 cm
    104.9748f, 5.316406f, -0.17816f, -0.98400f, 0.92641f, 0.58928f, // 6.0 cm
    112.8067f, 5.542969f, 0.91343f, 0.40700f, 0.34062f, 0.51363f, // 5.6 cm
    121.2230f, 5.785156f, 0.81701f, -0.57663f, 0.75483f, 0.44308f, // 5.2 cm
};

// The sums of the weights' squares from each wave on: the variance of the waves a footprint has faded.
AIR_CONST float kRippleTail[kRippleWaves] = {
    32.00000f, 31.87730f, 31.70734f, 31.47675f, 31.17030f, 30.77139f, 30.26276f, 29.62752f,
    28.85044f, 27.91931f, 26.82647f, 25.57013f, 24.15543f, 22.59506f, 20.90930f, 19.12540f,
    17.27634f, 15.39904f, 13.53212f, 11.71359f, 9.97849f, 8.35694f, 6.87257f, 5.54162f,
    4.37270f, 3.36713f, 2.51981f, 1.82047f, 1.25509f, 0.80739f, 0.46014f, 0.19632f,
};

// The gusts' patches: per octave of gradient noise its cells over the tile (a power of two: 8, 4 and 2 m cells, the
// patches' sizes), its weight, the share of the wind's carried distance it drifts by (eighths) and its seed; and a
// front of gusts across the wind, 24 cycles over the tile along it (rounded to multiples of 8 when turned to
// the wind's heading), drifting at 0.875 of it, of weight 0.6. The octaves' noise has a spread of
// 0.176; each drifts at its own speed, so that the patches change their shape as they go.
AIR_CONST uint kRippleGustOctaves = 3u;
AIR_CONST float kRippleGustTable[4u * kRippleGustOctaves] = {
    128.0f, 1.00f, 0.500f, 11.0f, // 8 m cells
    256.0f, 0.70f, 0.375f, 23.0f, // 4 m cells
    512.0f, 0.45f, 0.250f, 37.0f, // 2 m cells
};
AIR_CONST float kRippleFrontCycles = 24.0f;
AIR_CONST float kRippleFrontShare = 0.875f;
AIR_CONST float kRippleFrontWeight = 0.6f;
AIR_CONST float kRippleNoiseSpread = 0.176f;
// The drift wraps where every octave's and the front's share of it is whole tiles (eighths of 8 tiles).
AIR_CONST float kRippleDriftWrap = 8.0f * kRippleTile;

// The waves' strength, a share of their material's, by the wind's speed (m/s) and how much the gusts strike the place
// (RipplePatch): whole where they strike whole from a moderate breeze (4 m/s) on, kRippleCalmShare in the lulls and in
// calm air.
AIR_INLINE float RippleStrength(float windSpeed, float patch)
{
    return kRippleCalmShare + (1.0f - kRippleCalmShare) * saturate(windSpeed * 0.25f) * patch;
}

// The slopes' mean square where the gusts strike whole, for the root mean square slope `amplitude` of the waves there
// at a moderate breeze: the variance a lobe takes for them all (a hybrid ray's hit, kSurfaceHit).
AIR_INLINE float RippleVariance(float amplitude, float windSpeed)
{
    float strength = amplitude * RippleStrength(windSpeed, 1.0f);
    return strength * strength;
}

// `direction` (a unit vector over x and z) turned by the angle whose cosine and sine are c and s (from +x towards +z).
AIR_INLINE float2 RippleTurn(float2 direction, float c, float s)
{
    return float2(direction.x * c - direction.y * s, direction.x * s + direction.y * c);
}

// The wave vector of wave number k (radians per metre) along `direction`, in whole cycles over kRippleTile.
AIR_INLINE float2 RippleCycles(float k, float2 direction)
{
    float scale = k * (kRippleTile / kRippleTwoPi);
    return float2(floor(direction.x * scale + 0.5f), floor(direction.y * scale + 0.5f));
}

// A hash of a lattice point (x, y) of noise `seed`.
AIR_INLINE uint RippleHash(uint x, uint y, uint seed)
{
    uint h = x * 0x27d4eb2du + y * 0x165667b1u + seed * 0x9e3779b9u;
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    h *= 0x297a2d39u;
    h ^= h >> 15u;
    return h;
}

// A lattice point's ramp at (x, y) from it: its gradient's components from the hash's halves, each in [-1, 1].
AIR_INLINE float RippleRamp(uint h, float x, float y)
{
    float gx = float(h & 0xffffu) * (2.0f / 65535.0f) - 1.0f;
    float gy = float(h >> 16u) * (2.0f / 65535.0f) - 1.0f;
    return gx * x + gy * y;
}

// Gradient noise at q (in cells), periodic over `cells` (a power of two), of spread kRippleNoiseSpread.
AIR_INLINE float RippleNoise(float2 q, uint cells, uint seed)
{
    float ix = floor(q.x);
    float iy = floor(q.y);
    float fx = q.x - ix;
    float fy = q.y - iy;
    uint x0 = uint(int(ix)) & (cells - 1u);
    uint y0 = uint(int(iy)) & (cells - 1u);
    uint x1 = (x0 + 1u) & (cells - 1u);
    uint y1 = (y0 + 1u) & (cells - 1u);
    float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    float a = RippleRamp(RippleHash(x0, y0, seed), fx, fy);
    float b = RippleRamp(RippleHash(x1, y0, seed), fx - 1.0f, fy);
    float c = RippleRamp(RippleHash(x0, y1, seed), fx, fy - 1.0f);
    float d = RippleRamp(RippleHash(x1, y1, seed), fx - 1.0f, fy - 1.0f);
    return lerp(lerp(a, b, ux), lerp(c, d, ux), uy);
}

// How much the gusts ripple the water at the horizontal position p (metres along x and z): 1 where they strike it
// whole, 0 where a lull leaves it calm, smooth between; the wind blowing towards `heading` (a unit vector over x and z),
// `drift` how far it has blown (metres, within kRippleDriftWrap), `gusts` the wind's gustiness (0: no patches, every
// place 1; 0.5: calm over a quarter of the water, whole over another quarter; 1: calm over half).
AIR_INLINE float RipplePatch(float2 p, float2 heading, float2 drift, float gusts)
{
    if (gusts <= 0.0f)
    {
        return 1.0f;
    }
    float sum = 0.0f;
    for (uint j = 0u; j < kRippleGustOctaves; ++j)
    {
        float cells = kRippleGustTable[4u * j];
        float share = kRippleGustTable[4u * j + 2u];
        float perMetre = cells / kRippleTile;
        float2 q = float2((p.x - share * drift.x) * perMetre, (p.y - share * drift.y) * perMetre);
        sum += kRippleGustTable[4u * j + 1u] * RippleNoise(q, uint(cells), uint(kRippleGustTable[4u * j + 3u]));
    }
    sum *= 1.0f / kRippleNoiseSpread;
    // The front, in whole cycles over the tile (multiples of 8: its share of the drift wraps with the drift).
    float2 n = float2(8.0f * floor(heading.x * kRippleFrontCycles * 0.125f + 0.5f),
                      8.0f * floor(heading.y * kRippleFrontCycles * 0.125f + 0.5f));
    float cycles = frac(n.x * (p.x / kRippleTile)) + frac(n.y * (p.y / kRippleTile)) -
                   frac(n.x * kRippleFrontShare * (drift.x / kRippleTile)) -
                   frac(n.y * kRippleFrontShare * (drift.y / kRippleTile));
    sum += kRippleFrontWeight * 1.41421356f * cos(kRippleTwoPi * cycles);
    // Of spread 1, about normal: calm below (1 - 1 / gusts) / 1.5, whole over 1 / 1.5.
    sum *= 0.698005f;
    float a = saturate(1.0f + gusts * (1.5f * sum - 1.0f));
    return a * a * (3.0f - 2.0f * a);
}

// The slope (dh/dx, dh/dz) at the horizontal position p (metres along x and z) of the waves, for the root mean square
// slope `amplitude` where the gusts strike whole at a moderate breeze: the wind of `windSpeed` m/s blowing towards
// `heading` (a unit vector over x and z), `time` the waves' clock (seconds), `drift` how far the wind has blown
// (metres), `gusts` its gustiness (RipplePatch), averaged over a footprint `footprint` metres wide (0: every wave).
// `unresolved` takes the variance of the slopes the footprint averages away.
AIR_INLINE float2 RippleSlope(float2 p, float amplitude, float windSpeed, float2 heading, float time, float2 drift,
                              float gusts, float footprint, AIR_OUT(float) unresolved)
{
    // Positions in tiles; a wave's phase is the sum of its whole cycles' fractions along x and z (each exact enough
    // hundreds of metres from the render origin).
    float2 at = float2(p.x / kRippleTile, p.y / kRippleTile);
    float2 slope = float2(0.0f, 0.0f);
    unresolved = 0.0f;
    float patch = windSpeed > 0.0f ? RipplePatch(p, heading, drift, gusts) : 0.0f;
    float scale = amplitude * RippleStrength(windSpeed, patch) * sqrt(2.0f / float(kRippleWaves));
    if (scale <= 0.0f)
    {
        return slope;
    }
    for (uint i = 0u; i < kRippleWaves; ++i)
    {
        float k = kRippleTable[6u * i];
        float b = scale * kRippleTable[6u * i + 5u];        // the wave's slope amplitude
        float span = footprint * k * (1.0f / kRippleTwoPi); // the footprint in wavelengths
        float fade = exp(-2.0f * span * span);              // a Gaussian filter's
        if (fade < 1e-3f)
        {
            // This wave and the shorter ones after it are gone: their variance, whole, to the lobe.
            unresolved += 0.5f * scale * scale * kRippleTail[i];
            break;
        }
        unresolved += 0.5f * b * b * (1.0f - fade * fade);
        float2 direction = RippleTurn(heading, kRippleTable[6u * i + 2u], kRippleTable[6u * i + 3u]);
        float2 n = RippleCycles(k, direction);
        float cycles = frac(n.x * at.x) + frac(n.y * at.y) + kRippleTable[6u * i + 4u] -
                       frac(kRippleTable[6u * i + 1u] * time);
        // h = a cos(theta), theta = k . p - omega t + phase: its gradient -a k sin(theta) along the wave.
        float s = b * fade * sin(kRippleTwoPi * cycles);
        slope = float2(slope.x - direction.x * s, slope.y - direction.y * s);
    }
    return slope;
}

#endif
