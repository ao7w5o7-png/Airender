#pragma once

// Noise for the procedural terrain and its layers' textures (TerrainGenerate.cpp, TerrainLayers.cpp): gradient noise
// with its derivatives, periodic where a texture must tile, cellular noise, and sums of octaves. Integer hashes and
// float arithmetic only: the same values on every compiler and platform. Shared with
// the built-in scenes (src/scenes); not for games.

#include "air/core/Types.h"

#include <algorithm>
#include <cmath>

namespace air::renderer::detail
{

inline u32 NoiseHash(i32 x, i32 y, u32 seed)
{
    u32 h = u32(x) * 0x8da6b343u ^ u32(y) * 0xd8163841u ^ (seed + 0x9e3779b9u) * 0xcb1ab31fu;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return h;
}

inline float NoiseUnit(u32 h)
{
    return float(h >> 8) * (1.0f / 16777216.0f); // [0, 1)
}

struct Noise2
{
    float value = 0.0f; // about [-1, 1]
    float dx = 0.0f;    // its derivatives along x and y
    float dy = 0.0f;
};

inline i32 NoiseWrap(i32 v, i32 period)
{
    if (period <= 0)
    {
        return v;
    }
    v %= period;
    return v < 0 ? v + period : v;
}

// Gradient noise of unit lattice cells with quintic fades, repeating every `period` cells (0: never).
inline Noise2 GradientNoise(float x, float y, u32 seed, i32 period = 0)
{
    // 16 unit directions (a table: no trigonometry per lattice point).
    static constexpr float kDirections[16][2] = {
        {1.0f, 0.0f},  {0.92387953f, 0.38268343f},   {0.70710678f, 0.70710678f},   {0.38268343f, 0.92387953f},
        {0.0f, 1.0f},  {-0.38268343f, 0.92387953f},  {-0.70710678f, 0.70710678f},  {-0.92387953f, 0.38268343f},
        {-1.0f, 0.0f}, {-0.92387953f, -0.38268343f}, {-0.70710678f, -0.70710678f}, {-0.38268343f, -0.92387953f},
        {0.0f, -1.0f}, {0.38268343f, -0.92387953f},  {0.70710678f, -0.70710678f},  {0.92387953f, -0.38268343f}};
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const i32 ix = i32(fx);
    const i32 iy = i32(fy);
    const float u = x - fx;
    const float v = y - fy;
    const auto g = [&](i32 cx, i32 cy) -> const float*
    { return kDirections[NoiseHash(NoiseWrap(cx, period), NoiseWrap(cy, period), seed) >> 28]; };
    const float* g00 = g(ix, iy);
    const float* g10 = g(ix + 1, iy);
    const float* g01 = g(ix, iy + 1);
    const float* g11 = g(ix + 1, iy + 1);
    const float va = g00[0] * u + g00[1] * v;
    const float vb = g10[0] * (u - 1.0f) + g10[1] * v;
    const float vc = g01[0] * u + g01[1] * (v - 1.0f);
    const float vd = g11[0] * (u - 1.0f) + g11[1] * (v - 1.0f);
    const float su = u * u * u * (u * (u * 6.0f - 15.0f) + 10.0f);
    const float sv = v * v * v * (v * (v * 6.0f - 15.0f) + 10.0f);
    const float dsu = 30.0f * u * u * (u - 1.0f) * (u - 1.0f);
    const float dsv = 30.0f * v * v * (v - 1.0f) * (v - 1.0f);
    const float k = va - vb - vc + vd;
    Noise2 n;
    n.value = (va + su * (vb - va) + sv * (vc - va) + su * sv * k) * 1.41421356f;
    n.dx = (g00[0] + su * (g10[0] - g00[0]) + sv * (g01[0] - g00[0]) + su * sv * (g00[0] - g10[0] - g01[0] + g11[0]) +
            dsu * (vb - va + sv * k)) *
           1.41421356f;
    n.dy = (g00[1] + su * (g10[1] - g00[1]) + sv * (g01[1] - g00[1]) + su * sv * (g00[1] - g10[1] - g01[1] + g11[1]) +
            dsv * (vc - va + su * k)) *
           1.41421356f;
    return n;
}

// Octaves of gradient noise, each twice the frequency and `gain` times the amplitude of the last, normalized to
// about [-1, 1]; periodic when `period` (cells of the first octave) is set.
inline float Fbm(float x, float y, u32 seed, u32 octaves, float gain = 0.5f, i32 period = 0)
{
    float sum = 0.0f;
    float amplitude = 1.0f;
    float total = 0.0f;
    for (u32 o = 0; o < octaves; ++o)
    {
        sum += amplitude * GradientNoise(x, y, seed + o * 101u, period).value;
        total += amplitude;
        amplitude *= gain;
        x *= 2.0f;
        y *= 2.0f;
        period *= 2;
    }
    return sum / total;
}

// Eroded octaves: each octave weakened where the octaves before it slope (their derivatives' sum), so that slopes
// stay smooth while ridges and valley floors keep their detail; about [-1, 1].
inline float ErodedFbm(float x, float y, u32 seed, u32 octaves, float erosion)
{
    float sum = 0.0f;
    float amplitude = 1.0f;
    float total = 0.0f;
    float dx = 0.0f;
    float dy = 0.0f;
    // Each octave turned against the last (about 37 degrees), so their lattices do not line up.
    const float c = 0.8f;
    const float s = 0.6f;
    for (u32 o = 0; o < octaves; ++o)
    {
        const Noise2 n = GradientNoise(x, y, seed + o * 131u);
        dx += n.dx * erosion;
        dy += n.dy * erosion;
        sum += amplitude * n.value / (1.0f + dx * dx + dy * dy);
        total += amplitude;
        amplitude *= 0.5f;
        const float rx = c * x - s * y;
        const float ry = s * x + c * y;
        x = rx * 2.0f;
        y = ry * 2.0f;
    }
    return sum / total;
}

// Ridged octaves (sharp crests where the noise crosses zero), each octave weighted by the crest of the one before:
// about [0, 1].
inline float RidgedFbm(float x, float y, u32 seed, u32 octaves, float gain = 0.5f)
{
    float sum = 0.0f;
    float amplitude = 1.0f;
    float total = 0.0f;
    float weight = 1.0f;
    const float c = 0.8f;
    const float s = 0.6f;
    for (u32 o = 0; o < octaves; ++o)
    {
        float signal = 1.0f - std::abs(GradientNoise(x, y, seed + o * 157u).value);
        signal *= signal;
        sum += amplitude * signal * weight;
        total += amplitude;
        weight = std::clamp(signal * 1.6f, 0.0f, 1.0f);
        amplitude *= gain;
        const float rx = c * x - s * y;
        const float ry = s * x + c * y;
        x = rx * 2.0f;
        y = ry * 2.0f;
    }
    return sum / total;
}

// Cellular noise: a jittered point per unit cell; the nearest two points' distances and the nearest one's hash.
struct Cells
{
    float f1 = 0.0f;
    float f2 = 0.0f;
    u32 id = 0;
};

inline Cells CellNoise(float x, float y, u32 seed, i32 period = 0, float jitter = 0.85f)
{
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const i32 ix = i32(fx);
    const i32 iy = i32(fy);
    Cells c;
    c.f1 = 1e9f;
    c.f2 = 1e9f;
    for (i32 j = -1; j <= 1; ++j)
    {
        for (i32 i = -1; i <= 1; ++i)
        {
            const u32 h = NoiseHash(NoiseWrap(ix + i, period), NoiseWrap(iy + j, period), seed);
            const float px = float(i) + 0.5f + jitter * (NoiseUnit(h) - 0.5f);
            const float py = float(j) + 0.5f + jitter * (NoiseUnit(h * 0x9e3779b9u + 7u) - 0.5f);
            const float dx = px - (x - fx);
            const float dy = py - (y - fy);
            const float d = std::sqrt(dx * dx + dy * dy);
            if (d < c.f1)
            {
                c.f2 = c.f1;
                c.f1 = d;
                c.id = h;
            }
            else if (d < c.f2)
            {
                c.f2 = d;
            }
        }
    }
    return c;
}

inline float SmoothStep(float lo, float hi, float v)
{
    const float t = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace air::renderer::detail
