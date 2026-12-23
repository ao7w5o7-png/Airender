// The terrain's material layers (Terrain.h, docs/architecture.md §8.30): grass, soil, rock, scree and snow as
// procedural textures that tile, each a height field first (blades, pebbles, ribs and joints, stones, drifts), its
// normals, occlusion and colours derived from it, then every mip.

#include "air/core/Assert.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/detail/PortableMath.h"
#include "air/renderer/detail/TerrainNoise.h"

#include <array>
#include <bit>
#include <cmath>
#include <numbers>
#include <vector>

namespace air::renderer
{
namespace
{

using detail::CellNoise;
using detail::Fbm;
using detail::NoiseHash;
using detail::NoiseUnit;
using detail::SmoothStep;

struct Rgb
{
    float r = 0.0f, g = 0.0f, b = 0.0f;
};

Rgb Mix(Rgb a, Rgb b, float t)
{
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t};
}

Rgb Scale(Rgb a, float s)
{
    return {a.r * s, a.g * s, a.b * s};
}

// The sRGB curve through tables made once with the portable power (PortableMath.h): every byte's linear value, and
// the linear values from which a byte rounds up to the next (halfway between them in sRGB).
struct SrgbTables
{
    float linear[256];
    float rounding[255];
};

const SrgbTables& Srgb8()
{
    static const SrgbTables tables = []
    {
        const auto decode = [](double c)
        { return c <= 0.04045 ? c / 12.92 : detail::PortablePow((c + 0.055) / 1.055, 2.4); };
        SrgbTables t{};
        for (int v = 0; v < 256; ++v)
        {
            t.linear[v] = float(decode(double(v) / 255.0));
        }
        for (int v = 0; v < 255; ++v)
        {
            t.rounding[v] = float(decode((double(v) + 0.5) / 255.0));
        }
        return t;
    }();
    return tables;
}

// sRGB 8-bit values to linear.
Rgb Srgb(int r, int g, int b)
{
    const SrgbTables& t = Srgb8();
    return {t.linear[r], t.linear[g], t.linear[b]};
}

// A linear value's sRGB byte (rounded to the nearest).
u32 SrgbByte(float c)
{
    const SrgbTables& t = Srgb8();
    return u32(std::upper_bound(std::begin(t.rounding), std::end(t.rounding), c) - std::begin(t.rounding));
}

u32 Byte(float v)
{
    return u32(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

u32 Pack(float r, float g, float b, float a)
{
    return Byte(r) | Byte(g) << 8 | Byte(b) << 16 | Byte(a) << 24;
}

// A linear colour in sRGB bytes, and `a` as stored.
u32 PackSrgb(float r, float g, float b, float a)
{
    return SrgbByte(r) | SrgbByte(g) << 8 | SrgbByte(b) << 16 | Byte(a) << 24;
}

// sin and cos of float angles, portable (PortableMath.h).
float Sin(float x)
{
    return float(detail::PortableSin(double(x)));
}

float Cos(float x)
{
    return float(detail::PortableCos(double(x)));
}

float Channel(u32 texel, u32 c)
{
    return float((texel >> (8 * c)) & 0xFFu) / 255.0f;
}

// A layer being made: linear colour, roughness and height per texel (x fastest), wrapping.
struct Canvas
{
    u32 size = 0;
    std::vector<Rgb> color;
    std::vector<float> roughness;
    std::vector<float> height;
    explicit Canvas(u32 n) : size(n), color(size_t(n) * n), roughness(size_t(n) * n, 0.9f), height(size_t(n) * n) {}
    size_t Index(i32 x, i32 y) const
    {
        const i32 n = i32(size);
        x = ((x % n) + n) % n;
        y = ((y % n) + n) % n;
        return size_t(y) * size + size_t(x);
    }
};

// Every texel in parallel: fn(x, y, u, v) with u, v in [0, 1).
template <typename F> void ForEachTexel(u32 size, F&& fn)
{
    TaskSystem::Current().ParallelFor(
        size,
        [&](u32 y)
        {
            for (u32 x = 0; x < size; ++x)
            {
                fn(x, y, (float(x) + 0.5f) / float(size), (float(y) + 0.5f) / float(size));
            }
        },
        8);
}

// Periodic octaves over the tile: `cells` lattice cells a tile at the first octave.
float TileFbm(float u, float v, u32 cells, u32 seed, u32 octaves, float gain = 0.5f)
{
    return Fbm(u * float(cells), v * float(cells), seed, octaves, gain, i32(cells));
}

detail::Cells TileCells(float u, float v, u32 cells, u32 seed, float jitter = 0.85f)
{
    return CellNoise(u * float(cells), v * float(cells), seed, i32(cells), jitter);
}

// A box blur of the height (radius r texels, wrapping), for the cavities' occlusion.
std::vector<float> Blur(const Canvas& c, i32 r)
{
    const u32 n = c.size;
    std::vector<float> rows(c.height.size());
    std::vector<float> out(c.height.size());
    const float scale = 1.0f / float(2 * r + 1);
    TaskSystem::Current().ParallelFor(n,
                                      [&](u32 y)
                                      {
                                          for (u32 x = 0; x < n; ++x)
                                          {
                                              float sum = 0.0f;
                                              for (i32 k = -r; k <= r; ++k)
                                              {
                                                  sum += c.height[c.Index(i32(x) + k, i32(y))];
                                              }
                                              rows[size_t(y) * n + x] = sum * scale;
                                          }
                                      });
    TaskSystem::Current().ParallelFor(n,
                                      [&](u32 y)
                                      {
                                          for (u32 x = 0; x < n; ++x)
                                          {
                                              float sum = 0.0f;
                                              for (i32 k = -r; k <= r; ++k)
                                              {
                                                  sum += rows[c.Index(i32(x), i32(y) + k)];
                                              }
                                              out[size_t(y) * n + x] = sum * scale;
                                          }
                                      });
    return out;
}

// Mips: colour averaged in linear values, the normals as their mean direction, the rest as stored.
void AddMips(TerrainLayer& layer)
{
    for (u32 size = layer.size / 2; size >= 1; size /= 2)
    {
        const std::vector<u32>& pc = layer.color.back();
        const std::vector<u32>& ps = layer.surface.back();
        std::vector<u32> mc(size_t(size) * size);
        std::vector<u32> ms(size_t(size) * size);
        const u32 parent = size * 2;
        for (u32 y = 0; y < size; ++y)
        {
            for (u32 x = 0; x < size; ++x)
            {
                float sum[4] = {};
                float nx = 0.0f;
                float ny = 0.0f;
                float nz = 0.0f;
                float hh = 0.0f;
                float ao = 0.0f;
                for (u32 k = 0; k < 4; ++k)
                {
                    const size_t j = size_t(y * 2 + (k >> 1)) * parent + x * 2 + (k & 1);
                    for (u32 ch = 0; ch < 3; ++ch)
                    {
                        sum[ch] += Srgb8().linear[(pc[j] >> (8 * ch)) & 0xFFu];
                    }
                    sum[3] += Channel(pc[j], 3);
                    const float tx = Channel(ps[j], 0) * 2.0f - 1.0f;
                    const float ty = Channel(ps[j], 1) * 2.0f - 1.0f;
                    nx += tx;
                    ny += ty;
                    nz += std::sqrt(std::max(1.0f - tx * tx - ty * ty, 0.0f));
                    hh += Channel(ps[j], 2);
                    ao += Channel(ps[j], 3);
                }
                const float nl = std::max(std::sqrt(nx * nx + ny * ny + nz * nz), 1e-6f);
                const size_t i = size_t(y) * size + x;
                mc[i] = PackSrgb(sum[0] * 0.25f, sum[1] * 0.25f, sum[2] * 0.25f, sum[3] * 0.25f);
                ms[i] = Pack(nx / nl * 0.5f + 0.5f, ny / nl * 0.5f + 0.5f, hh * 0.25f, ao * 0.25f);
            }
        }
        layer.color.push_back(std::move(mc));
        layer.surface.push_back(std::move(ms));
    }
}

// The layer's textures from the canvas: normals from the height (`relief`: the height's range in texels), occlusion
// where the height lies below its surroundings, then the mips.
TerrainLayer Finish(std::string name, float tile, const Canvas& c, float relief, float cavity)
{
    const u32 n = c.size;
    TerrainLayer layer;
    layer.name = std::move(name);
    layer.tile = tile;
    layer.size = n;
    const std::vector<float> around = Blur(c, std::max(2, i32(n / 128)));
    std::vector<u32> color(size_t(n) * n);
    std::vector<u32> surface(size_t(n) * n);
    TaskSystem::Current().ParallelFor(
        n,
        [&](u32 y)
        {
            for (u32 x = 0; x < n; ++x)
            {
                const i32 ix = i32(x);
                const i32 iy = i32(y);
                const auto h = [&](i32 dx, i32 dy) { return c.height[c.Index(ix + dx, iy + dy)]; };
                // Sobel.
                const float gx = (h(1, -1) + 2.0f * h(1, 0) + h(1, 1)) - (h(-1, -1) + 2.0f * h(-1, 0) + h(-1, 1));
                const float gy = (h(-1, 1) + 2.0f * h(0, 1) + h(1, 1)) - (h(-1, -1) + 2.0f * h(0, -1) + h(1, -1));
                const float sx = -gx * relief / 8.0f;
                const float sy = -gy * relief / 8.0f;
                const float length = std::sqrt(sx * sx + sy * sy + 1.0f);
                const size_t i = size_t(y) * n + x;
                const float occlusion =
                    std::clamp(1.0f - cavity * std::max(around[i] - c.height[i], 0.0f), 0.35f, 1.0f);
                const Rgb albedo = c.color[i];
                color[i] = PackSrgb(albedo.r, albedo.g, albedo.b, c.roughness[i]);
                surface[i] = Pack(sx / length * 0.5f + 0.5f, sy / length * 0.5f + 0.5f, c.height[i], occlusion);
            }
        });
    layer.color.push_back(std::move(color));
    layer.surface.push_back(std::move(surface));
    AddMips(layer);
    return layer;
}

// Grass seen from above: tens of thousands of blades, each a thin tapering stroke rising from its root, the highest
// one at a texel showing; thatch and soil between them.
TerrainLayer MakeGrass(u32 n, u32 seed)
{
    Canvas c(n);
    const Rgb soil = Srgb(52, 42, 28);
    const Rgb thatch = Srgb(96, 84, 52);
    ForEachTexel(n,
                 [&](u32 x, u32 y, float u, float v)
                 {
                     const size_t i = size_t(y) * n + x;
                     const float t = 0.5f + 0.5f * TileFbm(u, v, 24, seed + 1u, 4);
                     c.color[i] = Mix(soil, thatch, SmoothStep(0.35f, 0.75f, t));
                     c.height[i] = 0.08f * t;
                     c.roughness[i] = 0.95f;
                 });
    // Patches over the tile: lush, dry and dark clumps.
    const auto patch = [&](float u, float v) { return 0.5f + 0.5f * TileFbm(u, v, 3, seed + 7u, 3); };
    const Rgb greens[4] = {Srgb(62, 92, 30), Srgb(84, 112, 40), Srgb(48, 74, 26), Srgb(102, 124, 50)};
    const Rgb dry[2] = {Srgb(150, 140, 82), Srgb(126, 118, 66)};
    const u32 blades = n * n / 14;
    const float scale = float(n) / 1024.0f;
    for (u32 b = 0; b < blades; ++b)
    {
        const u32 h0 = NoiseHash(i32(b), 17, seed);
        const u32 h1 = NoiseHash(i32(b), 29, seed);
        const u32 h2 = NoiseHash(i32(b), 43, seed);
        const float rx = NoiseUnit(h0) * float(n);
        const float ry = NoiseUnit(h1) * float(n);
        const float angle = NoiseUnit(h2) * 2.0f * std::numbers::pi_v<float>;
        const float pu = rx / float(n);
        const float pv = ry / float(n);
        const float lush = patch(pu, pv);
        const float length = (14.0f + 30.0f * NoiseUnit(h0 * 31u + 5u)) * scale * (0.7f + 0.6f * lush);
        const float top = 0.45f + 0.55f * NoiseUnit(h1 * 37u + 3u);
        const float width = (1.2f + 1.6f * NoiseUnit(h2 * 41u + 9u)) * scale;
        const float pick = NoiseUnit(h2 * 7u + 1u);
        Rgb tint = greens[(h0 >> 4) & 3u];
        if (pick < 0.16f * (1.2f - lush))
        {
            tint = dry[(h1 >> 5) & 1u];
        }
        tint = Scale(tint, 0.8f + 0.4f * NoiseUnit(h1 * 13u + 11u));
        const float dx = Cos(angle);
        const float dy = Sin(angle);
        const i32 steps = std::max(2, i32(length));
        for (i32 s = 0; s <= steps; ++s)
        {
            const float t = float(s) / float(steps);
            // A blade curves a little and tapers to its tip; it rises from the root.
            const float bend = 0.18f * t * t * length;
            const float px = rx + dx * t * length - dy * bend;
            const float py = ry + dy * t * length + dx * bend;
            const float w = width * (1.0f - 0.8f * t);
            const float hb = top * (0.25f + 0.75f * std::sqrt(t));
            const i32 r = i32(std::ceil(w));
            for (i32 oy = -r; oy <= r; ++oy)
            {
                for (i32 ox = -r; ox <= r; ++ox)
                {
                    const float d2 = float(ox * ox + oy * oy);
                    if (d2 > w * w + 0.25f)
                    {
                        continue;
                    }
                    const size_t i = c.Index(i32(std::floor(px)) + ox, i32(std::floor(py)) + oy);
                    const float hh = hb - 0.04f * d2 / std::max(w * w, 0.5f);
                    if (hh > c.height[i])
                    {
                        c.height[i] = hh;
                        // Darker towards the root, lighter towards the tip.
                        c.color[i] = Scale(tint, 0.55f + 0.6f * t);
                        c.roughness[i] = 0.72f + 0.12f * (1.0f - t);
                    }
                }
            }
        }
    }
    return Finish("grass", 2.5f, c, 3.0f, 2.4f);
}

// Bare soil: earth of varying dampness, crumbs, small pebbles half sunk in it, a few dark twigs.
TerrainLayer MakeSoil(u32 n, u32 seed)
{
    Canvas c(n);
    const Rgb dryEarth = Srgb(118, 92, 66);
    const Rgb dampEarth = Srgb(74, 57, 41);
    const Rgb pebbleColors[3] = {Srgb(132, 124, 110), Srgb(104, 96, 86), Srgb(150, 132, 108)};
    ForEachTexel(n,
                 [&](u32 x, u32 y, float u, float v)
                 {
                     const size_t i = size_t(y) * n + x;
                     const float damp = SmoothStep(-0.25f, 0.45f, TileFbm(u, v, 4, seed + 3u, 4));
                     const float grain = TileFbm(u, v, 96, seed + 5u, 3);
                     const float clods = TileFbm(u, v, 18, seed + 9u, 4);
                     Rgb earth = Mix(dryEarth, dampEarth, damp);
                     earth = Scale(earth, 0.86f + 0.22f * grain + 0.1f * clods);
                     float height = 0.35f + 0.18f * clods + 0.06f * grain;
                     float roughness = 0.92f - 0.12f * damp;
                     // Pebbles: a few cells of a fine cellular grid hold a rounded stone.
                     const detail::Cells cells = TileCells(u, v, 56, seed + 11u, 0.9f);
                     const float keep = NoiseUnit(cells.id);
                     if (keep < 0.22f)
                     {
                         const float radius = 0.18f + 0.22f * NoiseUnit(cells.id * 7u + 1u);
                         const float d = cells.f1 / radius;
                         if (d < 1.0f)
                         {
                             const float dome = std::sqrt(1.0f - d * d);
                             const float stone = 0.42f + 0.3f * dome;
                             if (stone > height)
                             {
                                 height = stone;
                                 earth = Scale(pebbleColors[cells.id % 3u], 0.75f + 0.35f * dome + 0.1f * grain);
                                 roughness = 0.7f;
                             }
                         }
                     }
                     // Crumbs and a fine crust.
                     const detail::Cells crumbs = TileCells(u, v, 220, seed + 13u);
                     if (NoiseUnit(crumbs.id) < 0.3f && crumbs.f1 < 0.3f)
                     {
                         height += 0.05f * (1.0f - crumbs.f1 / 0.3f);
                         earth = Scale(earth, 1.05f);
                     }
                     c.color[i] = earth;
                     c.height[i] = height;
                     c.roughness[i] = roughness;
                 });
    // Twigs: thin dark strokes.
    const u32 twigs = n * n / 9000;
    for (u32 t = 0; t < twigs; ++t)
    {
        const u32 h = NoiseHash(i32(t), 101, seed);
        const float rx = NoiseUnit(h) * float(n);
        const float ry = NoiseUnit(h * 31u + 7u) * float(n);
        const float angle = NoiseUnit(h * 17u + 3u) * std::numbers::pi_v<float>;
        const float length = (20.0f + 50.0f * NoiseUnit(h * 13u + 5u)) * float(n) / 1024.0f;
        const Rgb wood = Scale(Srgb(70, 52, 36), 0.7f + 0.5f * NoiseUnit(h * 11u + 1u));
        for (i32 s = 0; s <= i32(length); ++s)
        {
            const size_t i = c.Index(i32(rx + Cos(angle) * float(s)), i32(ry + Sin(angle) * float(s)));
            if (c.height[i] < 0.62f)
            {
                c.height[i] = 0.62f;
                c.color[i] = wood;
                c.roughness[i] = 0.8f;
            }
        }
    }
    return Finish("soil", 2.0f, c, 2.0f, 1.6f);
}

// Beach sand: fine pale grains of wandering tone, the ripples waves and wind leave (crests about 8 cm apart, their
// lines wandering, in patches) with the darker heavy grains gathered in their troughs, scattered dark mineral grains
// and fragments of shells.
TerrainLayer MakeSand(u32 n, u32 seed)
{
    Canvas c(n);
    const Rgb pale = Srgb(204, 186, 152);
    const Rgb warm = Srgb(178, 154, 116);
    const Rgb shellColors[3] = {Srgb(236, 230, 216), Srgb(216, 198, 176), Srgb(186, 168, 158)};
    const float turn = 2.0f * std::numbers::pi_v<float>;
    ForEachTexel(n,
                 [&](u32 x, u32 y, float u, float v)
                 {
                     const size_t i = size_t(y) * n + x;
                     const float tone = SmoothStep(-0.4f, 0.5f, TileFbm(u, v, 3, seed + 3u, 4));
                     const float grain = TileFbm(u, v, 256, seed + 5u, 2);
                     const float warp = TileFbm(u, v, 4, seed + 7u, 3);
                     const float strength = SmoothStep(-0.25f, 0.35f, TileFbm(u, v, 2, seed + 9u, 2));
                     // Whole periods across the tile (24 along v, 2 along u): it tiles seamlessly.
                     const float s = 0.5f + 0.5f * Sin(turn * (24.0f * v + 2.0f * u + 1.5f * warp));
                     const float ripple = s * s * strength; // sharp crests, wide troughs
                     Rgb sand = Mix(pale, warm, tone);
                     sand = Scale(sand, (0.9f + 0.2f * grain) * (0.93f + 0.07f * ripple + 0.07f * (1.0f - strength)));
                     float height = 0.4f + 0.16f * ripple + 0.04f * grain;
                     float roughness = 0.86f;
                     // Dark mineral grains.
                     const detail::Cells grains = TileCells(u, v, 300, seed + 11u);
                     if (NoiseUnit(grains.id) < 0.07f && grains.f1 < 0.35f)
                     {
                         sand = Scale(Srgb(96, 86, 76), 0.8f + 0.4f * grain);
                     }
                     // Shell fragments: a few cells of a coarser grid hold a flat, pale piece.
                     const detail::Cells cells = TileCells(u, v, 40, seed + 13u, 0.9f);
                     if (NoiseUnit(cells.id) < 0.06f)
                     {
                         const float radius = 0.12f + 0.2f * NoiseUnit(cells.id * 7u + 1u);
                         if (cells.f1 < radius)
                         {
                             const float edge = cells.f1 / radius;
                             height = std::max(height, 0.5f + 0.06f * (1.0f - edge));
                             sand = Scale(shellColors[cells.id % 3u], 0.85f + 0.15f * (1.0f - edge));
                             roughness = 0.55f;
                         }
                     }
                     c.color[i] = sand;
                     c.height[i] = height;
                     c.roughness[i] = roughness;
                 });
    return Finish("sand", 2.0f, c, 1.5f, 1.0f);
}

// Periodic ridged octaves over the tile, in [0, 1]: sharp crests where each octave's noise crosses zero.
float TileRidged(float u, float v, u32 cells, u32 seed, u32 octaves, float gain)
{
    float sum = 0.0f;
    float total = 0.0f;
    float amplitude = 1.0f;
    for (u32 o = 0; o < octaves; ++o)
    {
        const u32 c = cells << o;
        const float noise = detail::GradientNoise(u * float(c), v * float(c), seed + o * 101u, i32(c)).value;
        const float ridge = 1.0f - std::abs(noise);
        sum += amplitude * ridge * ridge;
        total += amplitude;
        amplitude *= gain;
    }
    return sum / total;
}

// Rock: a weathered, fractured face. Ribs and hollows of warped ridged noise, two sets of joints across it (warped
// lines, each broken in places and wider in others), colour from stains, iron, the cavities and sparse lichen.
TerrainLayer MakeRock(u32 n, u32 seed)
{
    Canvas c(n);
    const Rgb pale = Srgb(152, 146, 136);
    const Rgb dark = Srgb(92, 89, 85);
    const Rgb iron = Srgb(138, 112, 88);
    const Rgb lichenYellow = Srgb(150, 146, 96);
    const Rgb lichenPale = Srgb(180, 182, 170);
    constexpr float kPi = std::numbers::pi_v<float>;
    ForEachTexel(
        n,
        [&](u32 x, u32 y, float u, float v)
        {
            const size_t i = size_t(y) * n + x;
            // Warped coordinates (still periodic: the warp is).
            const float pu = u + 0.05f * TileFbm(u, v, 4, seed + 71u, 3);
            const float pv = v + 0.05f * TileFbm(u, v, 4, seed + 73u, 3);
            // Ledges: the ribs' height in steps, each step's edge rounded.
            const float ribs = TileRidged(pu, pv, 4, seed + 75u, 6, 0.55f);
            const float level = ribs * 7.0f;
            const float ledge = (std::floor(level) + SmoothStep(0.55f, 1.0f, level - std::floor(level))) / 7.0f;
            const float rough = TileFbm(u, v, 24, seed + 77u, 4, 0.55f);
            // Joints: lines 4 and 3 a tile, the second set oblique, each kept where noise says.
            const float j1 = std::abs(Sin(kPi * (4.0f * pu + pv + 0.4f * TileFbm(u, v, 2, seed + 79u, 2))));
            const float j2 = std::abs(Sin(kPi * (3.0f * pv - 2.0f * pu + 0.4f * TileFbm(u, v, 2, seed + 81u, 2))));
            const float keep1 = SmoothStep(-0.15f, 0.15f, TileFbm(u, v, 3, seed + 83u, 2));
            const float keep2 = SmoothStep(0.05f, 0.3f, TileFbm(u, v, 3, seed + 85u, 2));
            const float width = 0.025f + 0.05f * (0.5f + 0.5f * TileFbm(u, v, 6, seed + 87u, 2));
            const float crack = (1.0f - keep1 * (1.0f - SmoothStep(0.0f, width, j1))) *
                                (1.0f - keep2 * (1.0f - SmoothStep(0.0f, 0.7f * width, j2)));
            float height = 0.2f + 0.3f * ribs + 0.3f * ledge + 0.08f * rough - 0.2f * (1.0f - crack);
            // Colour: broad stains, rust, darker in hollows and cracks.
            const float stain = TileFbm(u, v, 2, seed + 89u, 4);
            Rgb rock = Mix(dark, pale, SmoothStep(-0.6f, 0.7f, stain + 0.8f * (ribs - 0.45f)));
            rock = Mix(rock, iron, 0.4f * SmoothStep(0.2f, 0.6f, TileFbm(u, v, 3, seed + 91u, 3)));
            rock = Scale(rock, (0.86f + 0.28f * rough) * (0.5f + 0.5f * crack));
            float roughness = 0.74f + 0.14f * rough + 0.1f * (1.0f - crack);
            // Lichen, on the higher parts.
            const float lichen = TileFbm(u, v, 10, seed + 93u, 4) + 0.35f * (ribs - 0.5f);
            if (lichen > 0.38f && crack > 0.6f)
            {
                const float amount = 0.6f * SmoothStep(0.38f, 0.55f, lichen);
                const float kind = TileFbm(u, v, 5, seed + 95u, 2);
                rock = Mix(rock, Scale(kind > 0.0f ? lichenYellow : lichenPale, 0.85f + 0.2f * rough), 0.75f * amount);
                height += 0.015f * amount;
                roughness = std::max(roughness, 0.9f);
            }
            c.color[i] = rock;
            c.height[i] = height;
            c.roughness[i] = std::min(roughness, 1.0f);
        });
    return Finish("rock", 5.0f, c, 24.0f, 2.5f);
}

// A stone of the scree seen from above, in texels: a convex block whose height at an offset q from its centre is the
// lowest of its planes there, a[k] q.x + b[k] q.y + c[k] (steep sides rising from its outline, tilted facets on top),
// standing on `base`; it covers where they all lie above zero.
struct Stone
{
    float x = 0.0f; // centre (the tile wraps)
    float y = 0.0f;
    float base = 0.0f;  // its outline's height: below the grit when half sunk, on what lies under it when resting
    float top = 0.0f;   // its thickness
    float reach = 0.0f; // beyond every point of its outline
    u32 sides = 0;      // planes [0, sides) rise from the outline, [sides, planes) are the top's facets
    u32 planes = 0;
    u32 seed = 0;
    std::array<float, 12> a{};
    std::array<float, 12> b{};
    std::array<float, 12> c{};
};

constexpr u32 kNoStone = ~0u;

// A block of about `radius` texels: an outline of 5 to 8 edges around a stretched ellipse, sides of 50 to 70 degrees, a
// top of 1 to 3 facets tilted together (a slab lying askew) and apart (the ridges between them); platy to blocky.
Stone MakeStone(float x, float y, float radius, u32 seed)
{
    Stone s;
    s.x = x;
    s.y = y;
    s.seed = seed;
    const auto unit = [&](u32 k) { return NoiseUnit(NoiseHash(i32(k), 17, seed)); };
    constexpr float kTau = 2.0f * std::numbers::pi_v<float>;
    const float angle = kTau * unit(0);
    const float stretch = 1.0f + 0.9f * unit(1) * unit(1);
    s.sides = 5u + std::min(u32(unit(2) * 4.0f), 3u);
    std::array<float, 8> nx{};
    std::array<float, 8> ny{};
    std::array<float, 8> touch{}; // the ellipse's support along each edge's normal: the edges lie within it
    for (u32 i = 0; i < s.sides; ++i)
    {
        const float local = kTau * (float(i) + 0.8f * (unit(10u + i) - 0.5f)) / float(s.sides);
        const float along = Cos(local) * stretch;
        const float across = Sin(local) / stretch;
        nx[i] = Cos(local + angle);
        ny[i] = Sin(local + angle);
        touch[i] = radius * std::sqrt(along * along + across * across);
        const float d = touch[i] * (0.8f + 0.2f * unit(20u + i));
        const float steep = 1.2f + 1.4f * unit(30u + i);
        s.a[i] = -nx[i] * steep;
        s.b[i] = -ny[i] * steep;
        s.c[i] = d * steep;
    }
    // The outline lies within the polygon of the ellipse's tangents along the same normals: its corners bound it.
    float reach = 0.0f;
    for (u32 i = 0; i < s.sides; ++i)
    {
        const u32 j = (i + 1) % s.sides;
        const float det = nx[i] * ny[j] - ny[i] * nx[j];
        const float vx = (touch[i] * ny[j] - touch[j] * ny[i]) / det;
        const float vy = (touch[j] * nx[i] - touch[i] * nx[j]) / det;
        reach = std::max(reach, std::sqrt(vx * vx + vy * vy));
    }
    s.reach = reach + 1.0f;
    s.top = radius * (0.4f + 0.6f * unit(3));
    const float tilt = 0.08f + 0.55f * unit(4) * unit(4);
    const float tiltAngle = kTau * unit(5);
    const u32 facets = 1u + std::min(u32(unit(6) * 3.0f), 2u);
    s.planes = s.sides + facets;
    for (u32 j = 0; j < facets; ++j)
    {
        const float spread = j == 0 ? 0.0f : 0.15f + 0.3f * unit(40u + j);
        const float facetAngle = kTau * unit(50u + j);
        const u32 k = s.sides + j;
        s.a[k] = tilt * Cos(tiltAngle) + spread * Cos(facetAngle);
        s.b[k] = tilt * Sin(tiltAngle) + spread * Sin(facetAngle);
        s.c[k] = s.top * (j == 0 ? 1.0f : 0.92f + 0.12f * unit(60u + j));
    }
    return s;
}

// Scree and talus: angular stones of every size heaped at random. Seven octaves of sizes from 45 cm across down to 3 cm
// (the tile is 3 m; its second, larger scale in the bake adds blocks of a metre and more), each octave covering about
// half of the ground, the larger ones gathered in places and missing in others; most lie on the grit, partly sunk, a
// few smaller ones rest on stones already there, and the highest surface shows (the order of the stones does not
// matter). Each stone has its tone, its faces theirs (a few fresh fractures), worn edges, dirt and shade where it
// meets what it lies on, and lichen on some; the grit between them is dark.
TerrainLayer MakeScree(u32 n, u32 seed)
{
    Canvas c(n);
    const float size = float(n);
    const size_t count = size_t(n) * n;
    std::vector<float> height(count); // texels
    std::vector<u32> owner(count, kNoStone);
    std::vector<u8> face(count);
    std::vector<float> edge(count);  // how far the next plane lies above the face's: near zero at an edge
    std::vector<float> above(count); // the height above the stone's outline
    ForEachTexel(n, [&](u32 x, u32 y, float u, float v)
                 { height[size_t(y) * n + x] = 0.8f + 0.6f * TileFbm(u, v, 96, seed + 41u, 3); });
    std::vector<Stone> stones;
    std::vector<std::vector<u32>> bins;
    const float largest = 0.075f * size;
    float radius = largest;
    for (u32 octave = 0; octave < 7 && radius >= 1.0f; ++octave, radius *= 0.62f)
    {
        const size_t first = stones.size();
        const u32 candidates = u32(0.9f * size * size / (2.8f * radius * radius));
        float reach = 1.0f;
        for (u32 k = 0; k < candidates; ++k)
        {
            const u32 h = NoiseHash(i32(k), i32(octave), seed + 43u);
            const float u = NoiseUnit(h);
            const float v = NoiseUnit(h * 0x9e3779b9u + 1u);
            const float keep = (octave < 3 ? 0.45f : 0.6f) + 1.1f * TileFbm(u, v, 3, seed + 100u + octave, 2);
            if (NoiseUnit(h * 0x85ebca6bu + 2u) > keep)
            {
                continue;
            }
            Stone stone = MakeStone(u * size, v * size, radius * (0.75f + 0.5f * NoiseUnit(h * 0xc2b2ae35u + 3u)), h);
            const float rest = NoiseUnit(h * 0x27d4eb2fu + 4u);
            if (octave >= 2 && octave <= 4 && rest < 0.04f)
            {
                const u32 cx = std::min(u32(stone.x), n - 1);
                const u32 cy = std::min(u32(stone.y), n - 1);
                stone.base = height[size_t(cy) * n + cx] - 0.3f * stone.top;
            }
            else
            {
                stone.base = -0.45f * stone.top * rest * rest;
            }
            reach = std::max(reach, stone.reach);
            stones.push_back(stone);
        }
        // Bins over the tile, each stone in those its reach overlaps (once each where it spans them all).
        const u32 grid = std::max(1u, u32(size / (2.0f * reach)));
        const float cell = size / float(grid);
        bins.assign(size_t(grid) * grid, {});
        for (size_t k = first; k < stones.size(); ++k)
        {
            const Stone& s = stones[k];
            const i32 x0 = i32(std::floor((s.x - s.reach) / cell));
            const i32 x1 = i32(std::floor((s.x + s.reach) / cell));
            const i32 y0 = i32(std::floor((s.y - s.reach) / cell));
            const i32 y1 = i32(std::floor((s.y + s.reach) / cell));
            const i32 g = i32(grid);
            const i32 xs = std::min(x1 - x0 + 1, g);
            const i32 ys = std::min(y1 - y0 + 1, g);
            for (i32 j = 0; j < ys; ++j)
            {
                for (i32 i = 0; i < xs; ++i)
                {
                    const i32 bx = ((x0 + i) % g + g) % g;
                    const i32 by = ((y0 + j) % g + g) % g;
                    bins[size_t(by) * grid + size_t(bx)].push_back(u32(k));
                }
            }
        }
        ForEachTexel(n,
                     [&](u32 x, u32 y, float, float)
                     {
                         const size_t i = size_t(y) * n + x;
                         const float px = float(x) + 0.5f;
                         const float py = float(y) + 0.5f;
                         const u32 bx = std::min(u32(px / cell), grid - 1);
                         const u32 by = std::min(u32(py / cell), grid - 1);
                         for (u32 k : bins[size_t(by) * grid + bx])
                         {
                             const Stone& s = stones[k];
                             float qx = px - s.x;
                             float qy = py - s.y;
                             qx -= size * std::floor(qx / size + 0.5f);
                             qy -= size * std::floor(qy / size + 0.5f);
                             if (qx * qx + qy * qy > s.reach * s.reach)
                             {
                                 continue;
                             }
                             float lowest = 1e30f;
                             float second = 1e30f;
                             u32 which = 0;
                             for (u32 p = 0; p < s.planes; ++p)
                             {
                                 const float h = s.a[p] * qx + s.b[p] * qy + s.c[p];
                                 if (h < lowest)
                                 {
                                     second = lowest;
                                     lowest = h;
                                     which = p;
                                 }
                                 else if (h < second)
                                 {
                                     second = h;
                                 }
                             }
                             if (lowest > 0.0f && s.base + lowest > height[i])
                             {
                                 height[i] = s.base + lowest;
                                 owner[i] = k;
                                 face[i] = u8(which);
                                 edge[i] = second - lowest;
                                 above[i] = lowest;
                             }
                         }
                     });
    }
    const Rgb greys[4] = {Srgb(170, 166, 158), Srgb(150, 147, 141), Srgb(178, 170, 158), Srgb(138, 136, 132)};
    const Rgb fresh = Srgb(196, 190, 178);
    const Rgb grit = Srgb(58, 54, 50);
    const Rgb lichens[3] = {Srgb(56, 54, 51), Srgb(176, 180, 166), Srgb(162, 150, 102)};
    const float relief = 1.1f * largest;
    ForEachTexel(n,
                 [&](u32 x, u32 y, float u, float v)
                 {
                     const size_t i = size_t(y) * n + x;
                     const float grain = TileFbm(u, v, 256, seed + 47u, 2);
                     if (owner[i] == kNoStone)
                     {
                         c.height[i] = std::clamp(height[i] / relief, 0.0f, 1.0f);
                         c.color[i] = Scale(grit, 0.75f + 0.3f * TileFbm(u, v, 64, seed + 49u, 3) + 0.1f * grain);
                         c.roughness[i] = 0.95f;
                         return;
                     }
                     const Stone& s = stones[owner[i]];
                     const auto unit = [&](u32 k) { return NoiseUnit(NoiseHash(i32(k), 29, s.seed)); };
                     // Its surface pitted and knobbly, a little.
                     const float bumps = TileFbm(u, v, 80, seed + 53u, 3);
                     c.height[i] = std::clamp((height[i] + 0.02f * s.top * bumps) / relief, 0.0f, 1.0f);
                     Rgb color =
                         Scale(Mix(greys[s.seed % 4u], greys[(s.seed >> 5) % 4u], unit(0)), 0.82f + 0.3f * unit(1));
                     float roughness = 0.74f + 0.12f * unit(2);
                     // Faces: each weathered its own way, a few fresh fractures; the sides duller.
                     const bool top = face[i] >= s.sides;
                     const float tone = NoiseUnit(NoiseHash(i32(face[i]), 31, s.seed));
                     if (top && tone < 0.22f)
                     {
                         color = Mix(color, fresh, 0.6f);
                         roughness -= 0.06f;
                     }
                     color = Scale(color, (top ? 0.92f : 0.84f) + 0.16f * tone);
                     // Mottling, grain, worn edges, the dirt and shade where it meets what it lies on.
                     color = Scale(color, 0.9f + 0.2f * TileFbm(u, v, 24, seed + 57u + (s.seed & 3u), 3));
                     color = Scale(color, 0.93f + 0.14f * grain + 0.04f * bumps);
                     color = Scale(color, 1.0f + (top ? 0.1f : 0.05f) * (1.0f - SmoothStep(0.0f, 2.0f, edge[i])));
                     color = Scale(color, 0.5f + 0.5f * SmoothStep(0.0f, 0.45f * s.top, above[i]));
                     // Lichen on some stones' tops: black spots, pale crusts, now and then a yellow one.
                     if (top && unit(3) < 0.4f)
                     {
                         const float patches = TileFbm(u, v, 64, seed + 51u + (s.seed & 7u), 3);
                         const float from = 0.12f + 0.25f * unit(4);
                         const float amount = SmoothStep(from, from + 0.2f, patches);
                         const float kind = unit(5);
                         color = Mix(color, lichens[kind < 0.55f ? 0 : (kind < 0.9f ? 1 : 2)], 0.55f * amount);
                         roughness += (0.92f - roughness) * amount;
                     }
                     c.color[i] = color;
                     c.roughness[i] = roughness;
                 });
    // Where one stone meets another the highest surface folds sharply, in steps of a texel: smoothed over 3 x 3 texels
    // (edges worn a few millimetres round), so that its normals do not flicker along the steps.
    std::vector<float> rows(count);
    ForEachTexel(n,
                 [&](u32 x, u32 y, float, float)
                 {
                     rows[size_t(y) * n + x] =
                         0.25f * (c.height[c.Index(i32(x) - 1, i32(y))] + c.height[c.Index(i32(x) + 1, i32(y))]) +
                         0.5f * c.height[size_t(y) * n + x];
                 });
    ForEachTexel(n,
                 [&](u32 x, u32 y, float, float)
                 {
                     c.height[size_t(y) * n + x] =
                         0.25f * (rows[c.Index(i32(x), i32(y) - 1)] + rows[c.Index(i32(x), i32(y) + 1)]) +
                         0.5f * rows[size_t(y) * n + x];
                 });
    return Finish("scree", 3.0f, c, relief, 3.5f);
}

// Snow: soft drifts, wind ripples, a crust a little rougher in places.
TerrainLayer MakeSnow(u32 n, u32 seed)
{
    Canvas c(n);
    const Rgb white = Srgb(236, 240, 246);
    const Rgb grey = Srgb(212, 220, 230);
    ForEachTexel(n,
                 [&](u32 x, u32 y, float u, float v)
                 {
                     const size_t i = size_t(y) * n + x;
                     const float drift = TileFbm(u, v, 3, seed + 51u, 4);
                     const float warp = TileFbm(u, v, 5, seed + 53u, 3);
                     const float ripple = Sin((u * 2.0f + v * 26.0f + 1.2f * warp) * 2.0f * std::numbers::pi_v<float>);
                     const float grain = TileFbm(u, v, 160, seed + 55u, 2);
                     c.height[i] = 0.5f + 0.3f * drift + 0.06f * ripple * (0.5f + 0.5f * warp) + 0.02f * grain;
                     c.color[i] =
                         Scale(Mix(white, grey, SmoothStep(-0.3f, 0.6f, -drift) * 0.5f), 0.97f + 0.05f * grain);
                     c.roughness[i] = 0.55f + 0.15f * SmoothStep(-0.2f, 0.5f, warp);
                 });
    return Finish("snow", 4.0f, c, 1.5f, 0.8f);
}

} // namespace

TerrainLayer MakeTerrainLayer(std::string name, float tile, u32 size, std::vector<u32> color, std::vector<u32> surface)
{
    AIR_CHECK(size > 0 && std::has_single_bit(size) && color.size() == size_t(size) * size &&
                  surface.size() == color.size(),
              "terrain layer '{}': {} and {} texels for a power-of-two square of {}", name, color.size(),
              surface.size(), size);
    TerrainLayer layer;
    layer.name = std::move(name);
    layer.tile = tile;
    layer.size = size;
    layer.color.push_back(std::move(color));
    layer.surface.push_back(std::move(surface));
    AddMips(layer);
    return layer;
}

std::vector<TerrainLayer> MakeTerrainLayers(u32 size, u64 seed)
{
    AIR_CHECK(size >= 16 && std::has_single_bit(size), "terrain layers: {} texels, a power of two from 16", size);
    const u32 s = u32(seed * 0x2545f4914f6cdd1dull >> 32);
    std::vector<TerrainLayer> layers;
    layers.push_back(MakeGrass(size, s + 1u));
    layers.push_back(MakeSoil(size, s + 2u));
    layers.push_back(MakeRock(size, s + 3u));
    layers.push_back(MakeScree(size, s + 4u));
    layers.push_back(MakeSnow(size, s + 5u));
    layers.push_back(MakeSand(size, s + 6u));
    static_assert(u32(TerrainLayerKind::Count) == 6 && gpu::kTerrainLayers == 6);
    return layers;
}

} // namespace air::renderer
