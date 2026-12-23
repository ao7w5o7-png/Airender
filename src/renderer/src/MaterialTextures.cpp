// Procedural material textures (Scene.h): a height field per material whose slopes give the normal
// map, with colour, roughness and metallic laid out by the same pattern. Deterministic (integer hashes),
// so the images rendered from them match across platforms, and they repeat seamlessly.

#include "air/renderer/SceneDesc.h"

#include <algorithm>
#include <cmath>
#include <functional>

namespace air::renderer
{
namespace
{

using hlsl::float3;

// A hash of a lattice point and a seed in [0, 1).
float Hash(int x, int y, u32 seed)
{
    u32 h = u32(x) * 0x8DA6B343u ^ u32(y) * 0xD8163841u ^ seed * 0xCB1AB31Fu;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h >> 8) * (1.0f / 16777216.0f);
}

// Value noise with a period of `period` cells, smoothly interpolated, at (x, y) in cells.
float Noise(float x, float y, int period, u32 seed)
{
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const int x0 = int(fx);
    const int y0 = int(fy);
    auto wrap = [&](int v) { return ((v % period) + period) % period; };
    auto smooth = [](float t) { return t * t * (3.0f - 2.0f * t); };
    const float tx = smooth(x - fx);
    const float ty = smooth(y - fy);
    const float a = Hash(wrap(x0), wrap(y0), seed);
    const float b = Hash(wrap(x0 + 1), wrap(y0), seed);
    const float c = Hash(wrap(x0), wrap(y0 + 1), seed);
    const float d = Hash(wrap(x0 + 1), wrap(y0 + 1), seed);
    return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
}

// Fractal noise in [0, 1) over a texture of period 1 (u, v in [0, 1)), from `cells` cells per period.
float Fbm(float u, float v, int cells, int octaves, u32 seed)
{
    float sum = 0.0f;
    float amplitude = 0.5f;
    float total = 0.0f;
    for (int o = 0; o < octaves; ++o)
    {
        const int period = cells << o;
        sum += Noise(u * float(period), v * float(period), period, seed + u32(o) * 977u) * amplitude;
        total += amplitude;
        amplitude *= 0.5f;
    }
    return sum / total;
}

float EncodeSrgb(float c)
{
    c = std::clamp(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

u32 Pack(float r, float g, float b, float a)
{
    auto byte = [](float v) { return u32(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
    return byte(r) | byte(g) << 8 | byte(b) << 16 | byte(a) << 24;
}

// What a material's pattern says about one texel (u, v in [0, 1) over the repeating texture).
struct Texel
{
    float height = 0.0f;            // in texture widths: the slope of `height` is the normal's
    float3 color{0.5f, 0.5f, 0.5f}; // linear
    float roughness = 0.5f;
    float metallic = 0.0f;
    float alpha = 1.0f; // water: the foam's coverage (Scene.h Material::foam)
};

MaterialTextures Build(std::string name, u32 size, const std::function<Texel(float, float)>& pattern)
{
    MaterialTextures t;
    t.name = std::move(name);
    t.width = size;
    t.height = size;
    std::vector<Texel> texels(size_t(size) * size);
    for (u32 y = 0; y < size; ++y)
    {
        for (u32 x = 0; x < size; ++x)
        {
            texels[size_t(y) * size + x] = pattern((float(x) + 0.5f) / float(size), (float(y) + 0.5f) / float(size));
        }
    }
    t.color.resize(texels.size());
    t.surface.resize(texels.size());
    auto heightAt = [&](int x, int y)
    { return texels[size_t((y + int(size)) % int(size)) * size + size_t((x + int(size)) % int(size))].height; };
    for (u32 y = 0; y < size; ++y)
    {
        for (u32 x = 0; x < size; ++x)
        {
            const Texel& texel = texels[size_t(y) * size + x];
            // The slope along u and v (height and texture coordinates both in texture widths).
            const float du = (heightAt(int(x) + 1, int(y)) - heightAt(int(x) - 1, int(y))) * float(size) * 0.5f;
            const float dv = (heightAt(int(x), int(y) + 1) - heightAt(int(x), int(y) - 1)) * float(size) * 0.5f;
            const float3 n = hlsl::normalize(float3(-du, -dv, 1.0f));
            t.color[size_t(y) * size + x] =
                Pack(EncodeSrgb(texel.color.x), EncodeSrgb(texel.color.y), EncodeSrgb(texel.color.z), texel.alpha);
            t.surface[size_t(y) * size + x] =
                Pack(n.x * 0.5f + 0.5f, n.y * 0.5f + 0.5f, texel.roughness, texel.metallic);
        }
    }
    return t;
}

// The distance (in texture widths) from (u, v) to the nearest edge of the cell it is in, on a grid of
// `columns` x `rows` cells whose odd rows are shifted by `shift` of a cell; also the cell's index.
float CellEdge(float u, float v, int columns, int rows, float shift, int& cell)
{
    const float row = std::floor(v * float(rows));
    const float offset = (int(row) % 2 != 0) ? shift : 0.0f;
    const float x = u * float(columns) + offset;
    const float column = std::floor(x);
    const int wrappedColumn = ((int(column) % columns) + columns) % columns;
    cell = int(row) * columns + wrappedColumn;
    const float fx = (x - column) / float(columns);
    const float fy = (v * float(rows) - row) / float(rows);
    return std::min(std::min(fx, 1.0f / float(columns) - fx), std::min(fy, 1.0f / float(rows) - fy));
}

} // namespace

MaterialTextures MakeBrickTextures(u32 size)
{
    return Build("Bricks", size,
                 [](float u, float v)
                 {
                     int cell = 0;
                     const float edge = CellEdge(u, v, 4, 8, 0.5f, cell);
                     const float mortar = 0.008f;
                     const float bevel = 0.006f;
                     Texel t;
                     const float grain = Fbm(u, v, 16, 5, 7u);
                     if (edge < mortar)
                     {
                         t.height = 0.0f;
                         t.color = float3(0.42f, 0.40f, 0.37f) * (0.8f + 0.4f * grain);
                         t.roughness = 0.95f;
                     }
                     else
                     {
                         const float shade = 0.75f + 0.5f * Hash(cell, 0, 11u);
                         t.height = 0.004f * std::min((edge - mortar) / bevel, 1.0f) + 0.0015f * grain;
                         t.color = float3(0.45f, 0.17f, 0.10f) * shade * (0.7f + 0.6f * grain);
                         t.roughness = 0.8f + 0.15f * grain;
                     }
                     return t;
                 });
}

MaterialTextures MakeTileTextures(u32 size)
{
    return Build("Tiles", size,
                 [](float u, float v)
                 {
                     int cell = 0;
                     const float edge = CellEdge(u, v, 4, 4, 0.0f, cell);
                     const float grout = 0.006f;
                     Texel t;
                     const float speckle = Fbm(u, v, 32, 3, 23u);
                     if (edge < grout)
                     {
                         t.height = 0.0f;
                         t.color = float3(0.30f, 0.29f, 0.27f) * (0.8f + 0.4f * speckle);
                         t.roughness = 0.9f;
                     }
                     else
                     {
                         const float tint = Hash(cell, 1, 31u);
                         t.height = 0.002f * std::min((edge - grout) / 0.004f, 1.0f);
                         t.color = (tint < 0.5f ? float3(0.62f, 0.68f, 0.72f) : float3(0.12f, 0.20f, 0.32f)) *
                                   (0.92f + 0.16f * speckle);
                         t.roughness = 0.08f + 0.1f * speckle; // glazed
                     }
                     return t;
                 });
}

MaterialTextures MakeMetalPlateTextures(u32 size)
{
    return Build("MetalPlates", size,
                 [](float u, float v)
                 {
                     int cell = 0;
                     const float edge = CellEdge(u, v, 2, 2, 0.0f, cell);
                     Texel t;
                     // Brushed along u: noise stretched 32 times along the strokes.
                     const float brushed = Fbm(u, v * 32.0f, 8, 4, 41u);
                     t.metallic = 1.0f;
                     t.color = float3(0.75f, 0.74f, 0.72f) * (0.9f + 0.1f * Hash(cell, 2, 43u));
                     t.roughness = 0.22f + 0.2f * brushed;
                     t.height = 0.0006f * brushed;
                     if (edge < 0.004f)
                     {
                         t.height = -0.002f; // the seam
                         t.color = float3(0.3f, 0.3f, 0.3f);
                         t.roughness = 0.6f;
                     }
                     // Rivets near the plate's corners: domes.
                     const float pu = std::fmod(u * 2.0f, 1.0f);
                     const float pv = std::fmod(v * 2.0f, 1.0f);
                     for (const float cu : {0.06f, 0.94f})
                     {
                         for (const float cv : {0.06f, 0.94f})
                         {
                             const float d = std::hypot(pu - cu, pv - cv) * 0.5f; // texture widths
                             const float radius = 0.012f;
                             if (d < radius)
                             {
                                 t.height = std::sqrt(radius * radius - d * d) * 0.6f;
                                 t.roughness = 0.35f;
                             }
                         }
                     }
                     return t;
                 });
}

namespace
{

// A smooth step from 0 at e0 to 1 at e1.
float SmoothStep(float e0, float e1, float x)
{
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// The fraction of x.
float Fraction(float x)
{
    return x - std::floor(x);
}

constexpr float kTwoPi = 6.28318530718f;

} // namespace

MaterialTextures MakeSandTextures(u32 size)
{
    return Build("Sand", size,
                 [](float u, float v)
                 {
                     // Ripples across v, 6 per repeat, their crests wandering: a gentle stoss side and a steep lee
                     // side, darker finer sand in the troughs, over grains and scattered dark specks.
                     const float warp = Fbm(u, v, 4, 3, 101u);
                     const float phase = Fraction(v * 6.0f + 1.4f * warp + 0.3f * Fbm(u, v, 2, 2, 103u));
                     const float ripple =
                         phase < 0.75f ? SmoothStep(0.0f, 0.75f, phase) : SmoothStep(1.0f, 0.75f, phase);
                     const float grain = Fbm(u, v, 64, 3, 107u);
                     const float patches = Fbm(u, v, 8, 4, 109u);
                     Texel t;
                     t.height = 0.0035f * ripple + 0.0006f * grain;
                     t.color = float3(0.66f, 0.56f, 0.42f) * (0.78f + 0.34f * patches) * (0.86f + 0.14f * ripple) *
                               (0.9f + 0.2f * grain);
                     const float speck = Hash(int(u * 4096.0f), int(v * 4096.0f), 113u);
                     if (speck > 0.985f)
                     {
                         t.color *= speck > 0.995f ? 1.25f : 0.45f; // shell fragments, dark grains
                     }
                     t.roughness = 0.82f + 0.15f * grain;
                     return t;
                 });
}

MaterialTextures MakeRockTextures(u32 size)
{
    return Build("Rock", size,
                 [](float u, float v)
                 {
                     // Weathered stone: a lumpy surface cut by cracks (ridges of the noise's zero crossings),
                     // grey to brown in bands, with patches of green-brown algae.
                     const float lumps = Fbm(u, v, 3, 6, 211u);
                     const float crack = std::abs(Fbm(u, v, 6, 4, 223u) - 0.5f);
                     const float bands = Fbm(u * 0.5f + v, v, 2, 3, 227u);
                     const float algae = SmoothStep(0.55f, 0.7f, Fbm(u, v, 5, 4, 229u));
                     Texel t;
                     t.height = 0.012f * lumps - 0.004f * (1.0f - SmoothStep(0.0f, 0.04f, crack));
                     const float3 grey = float3(0.33f, 0.32f, 0.30f);
                     const float3 brown = float3(0.38f, 0.30f, 0.22f);
                     t.color = (grey + (brown - grey) * bands) * (0.65f + 0.55f * Fbm(u, v, 24, 3, 233u));
                     t.color = t.color + (float3(0.16f, 0.2f, 0.09f) - t.color) * (0.7f * algae);
                     t.color *= 0.6f + 0.4f * SmoothStep(0.0f, 0.05f, crack);
                     t.roughness = 0.7f + 0.25f * Fbm(u, v, 16, 3, 239u) - 0.15f * algae;
                     return t;
                 });
}

MaterialTextures MakePoolTileTextures(u32 size)
{
    return Build("PoolTiles", size,
                 [](float u, float v)
                 {
                     // A mosaic of 16 x 16 small glazed tiles in white grout, a few a shade darker or bluer.
                     int cell = 0;
                     const float edge = CellEdge(u, v, 16, 16, 0.0f, cell);
                     const float grout = 0.0028f;
                     const float speckle = Fbm(u, v, 64, 2, 307u);
                     Texel t;
                     if (edge < grout)
                     {
                         t.height = 0.0f;
                         t.color = float3(0.72f, 0.73f, 0.71f) * (0.85f + 0.2f * speckle);
                         t.roughness = 0.85f;
                     }
                     else
                     {
                         const float tint = Hash(cell, 3, 311u);
                         const float3 white = float3(0.86f, 0.9f, 0.92f);
                         const float3 blue = float3(0.62f, 0.8f, 0.9f);
                         t.color = (tint < 0.18f ? blue : white) * (0.9f + 0.12f * Hash(cell, 5, 313u)) *
                                   (0.96f + 0.08f * speckle);
                         t.height = 0.0012f * std::min((edge - grout) / 0.002f, 1.0f);
                         t.roughness = 0.06f + 0.08f * speckle;
                     }
                     return t;
                 });
}

MaterialTextures MakePavingTextures(u32 size)
{
    return Build("Paving", size,
                 [](float u, float v)
                 {
                     // Sandstone slabs, 2 x 4 per repeat in a running bond, with sunken joints and worn faces.
                     int cell = 0;
                     const float edge = CellEdge(u, v, 2, 4, 0.5f, cell);
                     const float grain = Fbm(u, v, 32, 4, 401u);
                     Texel t;
                     if (edge < 0.004f)
                     {
                         t.height = -0.001f;
                         t.color = float3(0.36f, 0.33f, 0.29f) * (0.8f + 0.4f * grain);
                         t.roughness = 0.95f;
                     }
                     else
                     {
                         const float shade = 0.85f + 0.25f * Hash(cell, 7, 403u);
                         const float wear = Fbm(u, v, 6, 4, 409u);
                         t.height = 0.002f * std::min((edge - 0.004f) / 0.006f, 1.0f) + 0.0015f * wear;
                         t.color = float3(0.72f, 0.64f, 0.52f) * shade * (0.82f + 0.3f * grain);
                         t.roughness = 0.7f + 0.2f * wear;
                     }
                     return t;
                 });
}

MaterialTextures MakeWaterRippleTextures(u32 size)
{
    return Build("Ripples", size,
                 [](float u, float v)
                 {
                     // Capillary ripples and short wind waves: 24 waves of whole wave numbers (so the texture
                     // repeats), their amplitudes falling with the wave number, slopes of a few percent. The colour
                     // scales the foam's (white), the alpha its coverage (1: the material's).
                     float height = 0.0f;
                     for (int k = 0; k < 24; ++k)
                     {
                         const float a = Hash(k, 1, 503u);
                         const float b = Hash(k, 2, 503u);
                         const float number = 3.0f + 21.0f * a * a;
                         const float angle = kTwoPi * b;
                         const float kx = std::round(number * std::cos(angle));
                         const float ky = std::round(number * std::sin(angle));
                         const float length = std::max(std::sqrt(kx * kx + ky * ky), 1.0f);
                         const float amplitude = 0.0016f / std::pow(length, 1.5f) * 5.2f;
                         height += amplitude * std::sin(kTwoPi * (kx * u + ky * v + Hash(k, 3, 503u)));
                     }
                     Texel t;
                     t.height = height;
                     t.color = float3(1.0f, 1.0f, 1.0f);
                     t.roughness = 1.0f;
                     return t;
                 });
}

MaterialTextures MakeShoreFoamTextures(u32 size)
{
    return Build("ShoreFoam", size,
                 [](float u, float v)
                 {
                     // Foam along a shore at v = 0.5 (the sea below): dense lace at the waterline, thinning into
                     // streaks and bubbles over 2 metres out, on ripples like MakeWaterRippleTextures'. The alpha is
                     // the coverage, the colour the foam's (slightly yellowed where thick).
                     const float band = SmoothStep(0.12f, 0.5f, v) * (1.0f - SmoothStep(0.5f, 0.56f, v));
                     const float lace = Fbm(u, v * 3.0f, 8, 5, 601u);
                     const float streaks = Fbm(u * 0.25f, v * 8.0f, 4, 4, 607u);
                     const float bubbles = Fbm(u, v, 48, 2, 613u);
                     float coverage = band * SmoothStep(0.42f, 0.6f, lace + 0.25f * band);
                     coverage = std::max(coverage, 0.6f * band * SmoothStep(0.62f, 0.72f, streaks));
                     coverage *= 0.75f + 0.25f * bubbles;
                     Texel t;
                     t.height = 0.0004f * (lace - 0.5f) + 0.0002f * bubbles;
                     t.color = float3(0.95f, 0.94f, 0.9f) - float3(0.0f, 0.02f, 0.08f) * coverage;
                     t.roughness = 1.0f;
                     t.alpha = std::clamp(coverage, 0.0f, 1.0f);
                     return t;
                 });
}

} // namespace air::renderer

namespace air::renderer
{

MaterialTextureMips BuildMaterialTextureMips(const MaterialTextures& set)
{
    // A level in floats: linear colour and alpha, the sum of the unit normals' mean (not normalized, so that
    // the next level's box filter averages exactly), roughness, metallic.
    struct Texel
    {
        float c[4];
        float n[3];
        float rough;
        float metal;
    };
    float decode[256];
    for (u32 i = 0; i < 256; ++i)
    {
        const float c = float(i) / 255.0f;
        decode[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }
    auto byte = [](float v) { return u32(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
    auto encode = [&](float c)
    { return byte(c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f); };

    u32 w = set.width;
    u32 h = set.height;
    std::vector<Texel> level(size_t(w) * h);
    for (size_t i = 0; i < level.size(); ++i)
    {
        const u32 c = set.color[i];
        const u32 s = set.surface[i];
        Texel& t = level[i];
        for (u32 k = 0; k < 3; ++k)
        {
            t.c[k] = decode[(c >> (8u * k)) & 0xFFu];
        }
        t.c[3] = float(c >> 24) / 255.0f;
        const float x = float(s & 0xFFu) / 255.0f * 2.0f - 1.0f;
        const float y = float((s >> 8) & 0xFFu) / 255.0f * 2.0f - 1.0f;
        const float z = std::sqrt(std::max(0.0f, 1.0f - x * x - y * y));
        const float length = std::sqrt(x * x + y * y + z * z);
        t.n[0] = x / length;
        t.n[1] = y / length;
        t.n[2] = z / length;
        t.rough = float((s >> 16) & 0xFFu) / 255.0f;
        t.metal = float(s >> 24) / 255.0f;
    }
    MaterialTextureMips mips;
    mips.sizes.emplace_back(w, h);
    mips.spread.emplace_back(level.size(), u8(0));
    while (w > 1 || h > 1)
    {
        const u32 nw = std::max(1u, w / 2);
        const u32 nh = std::max(1u, h / 2);
        std::vector<Texel> next(size_t(nw) * nh);
        std::vector<u32>& color = mips.color.emplace_back(next.size());
        std::vector<u32>& surface = mips.surface.emplace_back(next.size());
        std::vector<u8>& spread = mips.spread.emplace_back(next.size());
        for (u32 y = 0; y < nh; ++y)
        {
            for (u32 x = 0; x < nw; ++x)
            {
                Texel sum{};
                const u32 xs = w > 1 ? 2 : 1;
                const u32 ys = h > 1 ? 2 : 1;
                for (u32 dy = 0; dy < ys; ++dy)
                {
                    for (u32 dx = 0; dx < xs; ++dx)
                    {
                        const Texel& t = level[size_t((2 * y + dy) % h) * w + (2 * x + dx) % w];
                        for (u32 k = 0; k < 4; ++k)
                        {
                            sum.c[k] += t.c[k];
                        }
                        for (u32 k = 0; k < 3; ++k)
                        {
                            sum.n[k] += t.n[k];
                        }
                        sum.rough += t.rough;
                        sum.metal += t.metal;
                    }
                }
                const float inv = 1.0f / float(xs * ys);
                Texel& out = next[size_t(y) * nw + x];
                for (u32 k = 0; k < 4; ++k)
                {
                    out.c[k] = sum.c[k] * inv;
                }
                for (u32 k = 0; k < 3; ++k)
                {
                    out.n[k] = sum.n[k] * inv;
                }
                out.rough = sum.rough * inv;
                out.metal = sum.metal * inv;
                const size_t i = size_t(y) * nw + x;
                color[i] = encode(out.c[0]) | encode(out.c[1]) << 8 | encode(out.c[2]) << 16 | byte(out.c[3]) << 24;
                // The mean direction, which the shader rebuilds from x and y; its shortening is the spread.
                const float length = std::sqrt(out.n[0] * out.n[0] + out.n[1] * out.n[1] + out.n[2] * out.n[2]);
                const float nx = length > 0.0f ? out.n[0] / length : 0.0f;
                const float ny = length > 0.0f ? out.n[1] / length : 0.0f;
                surface[i] = byte(nx * 0.5f + 0.5f) | byte(ny * 0.5f + 0.5f) << 8 | byte(out.rough) << 16 |
                             byte(out.metal) << 24;
                spread[i] = u8(byte(std::sqrt(std::max(0.0f, 1.0f - length * length))));
            }
        }
        level = std::move(next);
        w = nw;
        h = nh;
        mips.sizes.emplace_back(w, h);
    }
    return mips;
}

} // namespace air::renderer
