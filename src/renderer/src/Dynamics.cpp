// Leaves and balls for a scene (Dynamics.h, docs/architecture.md §8.28): a leaf mesh's shape, the dry
// leaves made here (four outlines, an oak's, a maple's, a beech's and a linden's, in four colourings of fallen
// leaves: sixteen kinds on an atlas of 4 x 4 tiles of 256 x 256 texels with their veins, blotches, spots and browned
// rims, their blades cupped, bowed, twisted and crinkled, each with its stalk), the templates built in Blender from
// photos (tools/blender/leaves), leaves scattered for the first frame to drop, and balls to throw. Deterministic:
// integer hashes, and PCG32 streams whose draws each sit in a statement of their own.

#include "air/renderer/Dynamics.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/renderer/SceneDesc.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/detail/ParallelFor.h"
#include "air/renderer/detail/SceneBuilders.h"
#include "air/renderer/shader/ClusterShared.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <map>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace air::renderer
{
namespace
{

using detail::Random;
using hlsl::float2;

constexpr float kPi = std::numbers::pi_v<float>;
constexpr float kTwoPi = 2.0f * kPi;

float Square(float x)
{
    return x * x;
}

float Fract(float x)
{
    return x - std::floor(x);
}

// 0 at edge0, 1 at edge1 (either way round), smooth between.
float Smoothstep(float edge0, float edge1, float x)
{
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float3 Srgb(float r, float g, float b)
{
    auto linear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
    return float3(linear(r), linear(g), linear(b));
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

// A hash of a lattice point and a seed, in [0, 1).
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

// Value noise in [0, 1): the lattice's hashes, smoothly interpolated.
float Noise(float x, float y, u32 seed)
{
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const int x0 = int(fx);
    const int y0 = int(fy);
    auto smooth = [](float t) { return t * t * (3.0f - 2.0f * t); };
    const float tx = smooth(x - fx);
    const float ty = smooth(y - fy);
    const float a = Hash(x0, y0, seed);
    const float b = Hash(x0 + 1, y0, seed);
    const float c = Hash(x0, y0 + 1, seed);
    const float d = Hash(x0 + 1, y0 + 1, seed);
    return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
}

// Fractal noise in [0, 1): octaves of value noise, each twice as fine and half as strong.
float Fbm(float x, float y, u32 seed, int octaves)
{
    float sum = 0.0f;
    float amplitude = 0.5f;
    float total = 0.0f;
    for (int o = 0; o < octaves; ++o)
    {
        sum += Noise(x, y, seed + u32(o) * 977u) * amplitude;
        total += amplitude;
        x *= 2.03f;
        y *= 2.03f;
        amplitude *= 0.5f;
    }
    return sum / total;
}

// Cellular noise: the distances to the nearest and the second nearest of points jittered one per unit cell.
float2 Cells(float x, float y, u32 seed)
{
    const int cx = int(std::floor(x));
    const int cy = int(std::floor(y));
    float first = 1e9f;
    float second = 1e9f;
    for (int j = -1; j <= 1; ++j)
    {
        for (int i = -1; i <= 1; ++i)
        {
            const float px = float(cx + i) + Hash(cx + i, cy + j, seed);
            const float py = float(cy + j) + Hash(cx + i, cy + j, seed ^ 0x5BD1E995u);
            const float d = std::sqrt(Square(px - x) + Square(py - y));
            if (d < first)
            {
                second = first;
                first = d;
            }
            else if (d < second)
            {
                second = d;
            }
        }
    }
    return float2(first, second);
}

u32 FindOrAddMaterial(SceneDesc& scene, const Material& material)
{
    for (u32 i = 0; i < u32(scene.materials.size()); ++i)
    {
        if (scene.materials[i] == material)
        {
            return i;
        }
    }
    return detail::AddMaterial(scene, material);
}

template <typename Make> u32 FindOrAddTextures(SceneDesc& scene, std::string_view name, Make&& make)
{
    for (u32 i = 0; i < u32(scene.textureSets.size()); ++i)
    {
        if (scene.textureSets[i].name == name)
        {
            return i;
        }
    }
    scene.textureSets.push_back(make());
    return u32(scene.textureSets.size() - 1);
}

template <typename Make> u32 FindOrAddMesh(SceneDesc& scene, const std::string& name, Make&& make)
{
    const auto found = std::ranges::find(scene.meshes, name, &Mesh::name);
    return found != scene.meshes.end() ? u32(found - scene.meshes.begin()) : detail::AddMesh(scene, make());
}

// The normals of a mesh's vertices: its triangles' (cross(e1, e2)), weighted by their areas.
void ComputeNormals(Mesh& mesh)
{
    std::vector<float3> sums(mesh.vertices.size(), float3(0.0f));
    for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
    {
        const u32 a = mesh.indices[t];
        const u32 b = mesh.indices[t + 1];
        const u32 c = mesh.indices[t + 2];
        const float3 n = hlsl::cross(mesh.vertices[b].position - mesh.vertices[a].position,
                                     mesh.vertices[c].position - mesh.vertices[a].position);
        sums[a] += n;
        sums[b] += n;
        sums[c] += n;
    }
    for (size_t i = 0; i < mesh.vertices.size(); ++i)
    {
        const float length = std::sqrt(hlsl::dot(sums[i], sums[i]));
        mesh.vertices[i].normal = length > 0.0f ? sums[i] / length : float3(0.0f, 1.0f, 0.0f);
    }
}

// --- dry leaves made here ------------------------------------------------------------------------------------

enum class LeafForm : u32
{
    Oak,
    Maple,
    Beech,
    Linden
};
constexpr std::array<std::string_view, 4> kFormNames = {"Oak", "Maple", "Beech", "Linden"};
constexpr std::array<std::string_view, 4> kPaletteNames = {"Brown", "Tan", "Ochre", "Russet"};
constexpr u32 kLeafKinds = 16; // form * 4 + palette
constexpr u32 kLeafTile = 256;
constexpr u32 kLeafTiles = 4; // per side of the atlas
constexpr u32 kLeafAtlas = kLeafTile * kLeafTiles;
constexpr u32 kLeafDirections = 144; // samples of the outline
constexpr std::array<float, 4> kLeafRings = {0.3f, 0.6f, 0.84f, 1.0f};
constexpr std::string_view kLeafTexturesName = "DryLeaves";
constexpr std::string_view kLeavesName = "leaves"; // of their emitter

// An ellipse's radius in the direction theta, its half axes a along x and b along z.
float Ellipse(float theta, float a, float b)
{
    const float c = std::cos(theta) * b;
    const float s = std::sin(theta) * a;
    return a * b / std::sqrt(c * c + s * s);
}

// The angle between two directions, in [0, pi].
float AngleBetween(float a, float b)
{
    const float d = std::fmod(std::abs(a - b), kTwoPi);
    return d > kPi ? kTwoPi - d : d;
}

// The maple's lobes: their directions from the leaf's middle and their lengths.
constexpr float kMapleLobes[5][2] = {{0.0f, 1.0f}, {1.12f, 0.9f}, {-1.12f, 0.9f}, {2.1f, 0.55f}, {-2.1f, 0.55f}};

// A leaf's outline: the distance from its middle to its margin in the direction theta (0: towards its tip, +x; pi:
// towards its stalk), in metres, for a leaf of the form's usual size.
float Outline(LeafForm form, float theta)
{
    const float toBase = kPi - std::abs(theta); // 0 at the stalk
    const float tipward = std::max(std::cos(theta), 0.0f);
    switch (form)
    {
    case LeafForm::Oak:
    {
        // Obovate, rounded lobes between narrow sinuses (deepest half way along), narrowing to small auricles.
        const float egg = Ellipse(theta, 0.058f, 0.034f) * (1.0f + 0.12f * std::cos(theta));
        const float sinus = std::pow(0.5f - 0.5f * std::cos(9.0f * theta), 6.0f);
        const float base = 1.0f - 0.5f * std::exp(-Square(toBase / 0.5f));
        return egg * (1.0f - 0.42f * (1.0f - 0.5f * tipward * tipward) * sinus) * base;
    }
    case LeafForm::Maple:
    {
        // Palmate: five broad lobes ending in points, the lowest two small, with coarse teeth.
        float lobe = 0.0f;
        for (const auto& [at, length] : kMapleLobes)
        {
            const float d = AngleBetween(theta, at);
            lobe = std::max(lobe, length * (0.55f * std::exp(-d / 0.16f) + 0.45f * std::exp(-Square(d / 0.4f))));
        }
        const float teeth = 1.0f - 0.07f * Fract(std::abs(theta) * 26.0f / kTwoPi);
        return 0.062f * (0.32f + 0.68f * lobe) * teeth;
    }
    case LeafForm::Beech:
    {
        // Elliptic, an acuminate tip and a wavy margin.
        const float wave = 1.0f + 0.03f * std::sin(16.0f * theta);
        return Ellipse(theta, 0.042f, 0.026f) * (1.0f + 0.22f * std::pow(tipward, 6.0f)) * wave;
    }
    case LeafForm::Linden:
    default:
    {
        // Heart-shaped: broadest near its cordate base, an acuminate tip, a serrate margin.
        const float notch = 1.0f - 0.4f * std::exp(-Square(toBase / 0.2f));
        const float teeth = 1.0f - 0.045f * Fract(std::abs(theta) * 44.0f / kTwoPi);
        return Ellipse(theta, 0.040f, 0.036f) * (1.0f - 0.1f * std::cos(theta)) *
               (1.0f + 0.3f * std::pow(tipward, 10.0f)) * notch * teeth;
    }
    }
}

float StalkLength(LeafForm form)
{
    switch (form)
    {
    case LeafForm::Oak: return 0.007f;
    case LeafForm::Maple: return 0.035f;
    case LeafForm::Beech: return 0.01f;
    case LeafForm::Linden:
    default: return 0.028f;
    }
}

// A form's outline in its frame (the middle at the origin, the tip along +x): where its stalk joins and its tip lie
// on x, and the half size of its texture tile (the blade and the stalk, with a margin).
struct LeafFrame
{
    LeafForm form = LeafForm::Oak;
    float base = 0.0f;
    float tip = 0.0f;
    float extent = 0.0f;
    float stalk = 0.0f;
};

LeafFrame MakeLeafFrame(LeafForm form)
{
    LeafFrame f;
    f.form = form;
    f.base = -Outline(form, kPi);
    f.tip = Outline(form, 0.0f);
    f.stalk = StalkLength(form);
    float reach = 0.0f;
    for (u32 i = 0; i < 720; ++i)
    {
        reach = std::max(reach, Outline(form, kTwoPi * float(i) / 720.0f - kPi));
    }
    f.extent = std::max(reach, f.stalk - f.base) * 1.06f;
    return f;
}

// The half width of the stalk at x (which runs from base + 4 mm out to base - stalk), 0 beyond it.
float StalkHalfWidth(const LeafFrame& f, float x)
{
    if (x > f.base + 0.004f || x < f.base - f.stalk)
    {
        return 0.0f;
    }
    const float along = std::clamp((f.base - x) / f.stalk, 0.0f, 1.0f);
    return 0.0008f * (1.0f - 0.3f * along);
}

// 1 inside a vein of half width w at distance d, falling to 0 over `soft` metres.
float VeinProfile(float d, float w, float soft)
{
    return 1.0f - Smoothstep(w, w + soft, d);
}

// A distance to a segment from a to b, and where along it (0..1) the nearest point lies.
float2 SegmentDistance(float2 p, float2 a, float2 b)
{
    const float2 ab = b - a;
    const float t = std::clamp(hlsl::dot(p - a, ab) / std::max(hlsl::dot(ab, ab), 1e-12f), 0.0f, 1.0f);
    const float2 d = p - (a + ab * t);
    return float2(std::sqrt(hlsl::dot(d, d)), t);
}

// Pinnate secondary veins leaving a vein along `axis` (unit) from `start` for `length` metres at `angle` to it,
// `spacing` apart, curving towards its end by `bend`: how much of a vein lies at p, `w` their half width.
float PinnateVeins(float2 p, float2 start, float2 axis, float length, float angle, float spacing, float bend, float w,
                   float soft)
{
    const float2 rel = p - start;
    const float along = hlsl::dot(rel, axis);
    const float across = std::abs(axis.x * rel.y - axis.y * rel.x);
    const float from = along - across / std::tan(angle) - bend * across * across / std::max(length, 1e-4f);
    if (from < 0.25f * spacing || from > length - 0.6f * spacing)
    {
        return 0.0f;
    }
    const float d = std::abs(Fract(from / spacing) - 0.5f) * spacing * std::sin(angle);
    return VeinProfile(d, w, soft);
}

struct LeafPalette
{
    float3 base, dark, light, vein, edge, stalk;
};

LeafPalette MakeLeafPalette(u32 palette)
{
    switch (palette)
    {
    case 0: // brown
        return {Srgb(0.40f, 0.26f, 0.14f), Srgb(0.22f, 0.13f, 0.07f), Srgb(0.52f, 0.37f, 0.21f),
                Srgb(0.56f, 0.41f, 0.25f), Srgb(0.24f, 0.14f, 0.08f), Srgb(0.30f, 0.19f, 0.10f)};
    case 1: // tan
        return {Srgb(0.64f, 0.49f, 0.31f), Srgb(0.45f, 0.31f, 0.18f), Srgb(0.74f, 0.61f, 0.42f),
                Srgb(0.78f, 0.66f, 0.47f), Srgb(0.40f, 0.27f, 0.15f), Srgb(0.47f, 0.33f, 0.19f)};
    case 2: // ochre
        return {Srgb(0.76f, 0.56f, 0.19f), Srgb(0.56f, 0.36f, 0.11f), Srgb(0.84f, 0.68f, 0.30f),
                Srgb(0.86f, 0.74f, 0.44f), Srgb(0.46f, 0.29f, 0.10f), Srgb(0.55f, 0.40f, 0.17f)};
    case 3: // russet
    default:
        return {Srgb(0.58f, 0.24f, 0.11f), Srgb(0.38f, 0.14f, 0.07f), Srgb(0.68f, 0.36f, 0.16f),
                Srgb(0.70f, 0.45f, 0.24f), Srgb(0.29f, 0.12f, 0.06f), Srgb(0.40f, 0.20f, 0.10f)};
    }
}

struct LeafTexel
{
    float3 color{0.0f};
    float roughness = 0.75f;
    float height = 0.0f; // metres
    float coverage = 0.0f;
};

// A kind's texel at (x, z) of its frame, `unit` metres a texel.
LeafTexel LeafTexelAt(const LeafFrame& f, const LeafPalette& palette, u32 seed, float x, float z, float unit)
{
    LeafTexel t;
    const float2 p(x, z);
    const float r = std::sqrt(x * x + z * z);
    const float theta = std::atan2(z, x);
    const float margin = Outline(f.form, theta);
    const float rho = r / margin;
    const float blade = std::clamp((margin * 1.015f - r) / (1.5f * unit), 0.0f, 1.0f);
    const float stalkWidth = StalkHalfWidth(f, x);
    const float stalk = stalkWidth > 0.0f ? VeinProfile(std::abs(z), stalkWidth, unit) : 0.0f;
    t.coverage = std::max(blade, stalk);
    if (t.coverage <= 0.0f)
    {
        return t;
    }
    const float soft = 0.8f * unit;

    // Veins: the midrib and pinnate veins off it, or the maple's five veins from its stalk, each with pinnate veins of
    // its own; a fine net between them everywhere.
    float main = 0.0f;
    float secondary = 0.0f;
    const float fade = 1.0f - Smoothstep(0.84f, 0.97f, rho); // they loop before the margin
    if (f.form == LeafForm::Maple)
    {
        const float2 base(f.base * 0.9f, 0.0f);
        float nearest = 1e9f;
        float2 nearestTip(0.0f);
        for (const auto& [at, length] : kMapleLobes)
        {
            const float2 tipPoint = float2(std::cos(at), std::sin(at)) * (Outline(f.form, at) * 0.93f);
            const float2 d = SegmentDistance(p, base, tipPoint);
            const float w = 0.00075f * (1.0f - 0.7f * d.y) + 0.00012f;
            main = std::max(main, VeinProfile(d.x, w, soft));
            if (d.x < nearest)
            {
                nearest = d.x;
                nearestTip = tipPoint;
            }
        }
        const float2 axis = nearestTip - base;
        const float length = std::sqrt(hlsl::dot(axis, axis));
        secondary = PinnateVeins(p, base, axis / length, length, 0.85f, 0.0068f, 0.3f, 0.00022f, soft) * fade;
    }
    else
    {
        const float span = f.tip - f.base;
        const float along = std::clamp((x - f.base) / span, 0.0f, 1.0f);
        if (x > f.base - 0.001f && x < f.tip)
        {
            main = VeinProfile(std::abs(z), 0.0009f * (1.0f - 0.75f * along) + 0.00012f, soft);
        }
        float angle = 0.0f;
        float spacing = 0.0f;
        float bend = 0.0f;
        switch (f.form)
        {
        case LeafForm::Oak: angle = 0.95f, spacing = 0.0105f, bend = 0.35f; break;
        case LeafForm::Beech: angle = 0.72f, spacing = 0.0062f, bend = 0.15f; break;
        default: angle = 0.82f, spacing = 0.0088f, bend = 0.45f; break;
        }
        secondary = PinnateVeins(p, float2(f.base, 0.0f), float2(1.0f, 0.0f), span, angle, spacing, bend,
                                 0.00026f * (1.0f - 0.5f * rho), soft) *
                    fade;
        if (f.form == LeafForm::Linden)
        {
            // Its lowest veins spread from the stalk.
            for (const float side : {1.0f, -1.0f})
            {
                for (const float at : {1.05f, 1.75f})
                {
                    const float2 end = float2(std::cos(at), side * std::sin(at)) * (Outline(f.form, at) * 0.8f);
                    const float2 d = SegmentDistance(p, float2(f.base, 0.0f), end);
                    secondary = std::max(secondary, VeinProfile(d.x, 0.0003f * (1.0f - 0.6f * d.y), soft) * fade);
                }
            }
        }
    }
    const float2 cells = Cells(x / 0.0026f, z / 0.0026f, seed + 11u);
    const float net = (1.0f - Smoothstep(0.03f, 0.09f, cells.y - cells.x)) * fade * (rho < 1.0f ? 1.0f : 0.0f);
    const float veins = std::max({main, secondary * 0.85f, net * 0.35f});

    // The blade's colour: blotches and lighter patches, a rim browned first, spots with lighter halos, the veins
    // paler, a fine grain.
    const float blotch = Fbm(x / 0.016f, z / 0.016f, seed, 4);
    float3 color = hlsl::lerp(palette.base, palette.dark, Smoothstep(0.5f, 0.78f, blotch) * 0.85f);
    const float patch = Fbm(x / 0.03f + 7.1f, z / 0.03f - 3.3f, seed + 17u, 3);
    color = hlsl::lerp(color, palette.light, Smoothstep(0.55f, 0.8f, patch) * 0.45f);
    const float rimNoise = Fbm(x / 0.008f, z / 0.008f, seed + 23u, 3);
    const float rim = 1.0f - Smoothstep(0.05f + 0.12f * rimNoise, 0.14f + 0.2f * rimNoise, 1.0f - rho);
    color = hlsl::lerp(color, palette.edge, rim * 0.85f);
    const float2 spotCell(std::floor(x / 0.011f), std::floor(z / 0.011f));
    const float spotChance = Hash(int(spotCell.x), int(spotCell.y), seed + 31u);
    if (spotChance < 0.16f)
    {
        const float2 centre((spotCell.x + 0.2f + 0.6f * Hash(int(spotCell.x), int(spotCell.y), seed + 37u)) * 0.011f,
                            (spotCell.y + 0.2f + 0.6f * Hash(int(spotCell.x), int(spotCell.y), seed + 41u)) * 0.011f);
        const float radius = 0.0007f + 0.0018f * Hash(int(spotCell.x), int(spotCell.y), seed + 43u);
        const float d = std::sqrt(hlsl::dot(p - centre, p - centre));
        color = hlsl::lerp(color, palette.light, (1.0f - Smoothstep(radius, radius * 2.2f, d)) * 0.5f);
        color = hlsl::lerp(color, palette.edge * 0.55f, 1.0f - Smoothstep(radius * 0.8f, radius, d));
    }
    color = hlsl::lerp(color, palette.vein, std::max(main, secondary * 0.8f) * 0.7f + net * 0.12f);
    color = color * (0.93f + 0.14f * Noise(x / 0.0006f, z / 0.0006f, seed + 47u));
    if (stalk > blade)
    {
        color = hlsl::lerp(palette.stalk, palette.vein, 0.3f * Noise(x / 0.002f, 0.0f, seed + 53u));
    }
    t.color = color;
    t.roughness = std::clamp(0.74f + 0.14f * (blotch - 0.5f) - 0.12f * veins, 0.4f, 0.95f);
    // Raised veins over a crinkled blade.
    t.height = 0.00016f * main + 0.00007f * secondary + 0.00003f * net +
               0.00012f * (Fbm(x / 0.006f, z / 0.006f, seed + 5u, 3) - 0.5f);
    return t;
}

// The atlas: every kind's tile (rows in parallel), the mean of what its leaf covers filling the rest (what coarser
// mips blend in beyond its margin), normals from the heights' slopes.
MaterialTextures MakeLeafTextures()
{
    MaterialTextures atlas;
    atlas.name = std::string(kLeafTexturesName);
    atlas.width = kLeafAtlas;
    atlas.height = kLeafAtlas;
    atlas.color.resize(size_t(kLeafAtlas) * kLeafAtlas);
    atlas.surface.resize(size_t(kLeafAtlas) * kLeafAtlas);
    std::vector<LeafTexel> texels(size_t(kLeafTile) * kLeafTile);
    for (u32 kind = 0; kind < kLeafKinds; ++kind)
    {
        const LeafFrame frame = MakeLeafFrame(LeafForm(kind / 4));
        const LeafPalette palette = MakeLeafPalette(kind % 4);
        const u32 seed = 0x1EAF00u + kind * 131u;
        const float unit = 2.0f * frame.extent / float(kLeafTile);
        detail::ParallelFor(int(kLeafTile),
                            [&](int y)
                            {
                                for (u32 x = 0; x < kLeafTile; ++x)
                                {
                                    const float px = (float(x) + 0.5f) * unit - frame.extent;
                                    const float pz = (float(y) + 0.5f) * unit - frame.extent;
                                    texels[size_t(y) * kLeafTile + x] = LeafTexelAt(frame, palette, seed, px, pz, unit);
                                }
                            });
        float3 meanColor(0.0f);
        float meanRoughness = 0.0f;
        float covered = 0.0f;
        for (const LeafTexel& t : texels)
        {
            meanColor += t.color * t.coverage;
            meanRoughness += t.roughness * t.coverage;
            covered += t.coverage;
        }
        meanColor = meanColor / std::max(covered, 1.0f);
        meanRoughness /= std::max(covered, 1.0f);
        const u32 column = kind % kLeafTiles;
        const u32 row = kind / kLeafTiles;
        detail::ParallelFor(int(kLeafTile),
                            [&](int y)
                            {
                                auto height = [&](int hx, int hy)
                                {
                                    hx = std::clamp(hx, 0, int(kLeafTile) - 1);
                                    hy = std::clamp(hy, 0, int(kLeafTile) - 1);
                                    return texels[size_t(hy) * kLeafTile + size_t(hx)].height;
                                };
                                for (u32 x = 0; x < kLeafTile; ++x)
                                {
                                    const LeafTexel& t = texels[size_t(y) * kLeafTile + x];
                                    const float du = (height(int(x) + 1, y) - height(int(x) - 1, y)) / (2.0f * unit);
                                    const float dv = (height(int(x), y + 1) - height(int(x), y - 1)) / (2.0f * unit);
                                    const float3 n = hlsl::normalize(hlsl::lerp(
                                        float3(0.0f, 0.0f, 1.0f), hlsl::normalize(float3(-du, -dv, 1.0f)), t.coverage));
                                    const float3 color = hlsl::lerp(meanColor, t.color, t.coverage);
                                    const float roughness = std::lerp(meanRoughness, t.roughness, t.coverage);
                                    const size_t at = (size_t(row) * kLeafTile + size_t(y)) * kLeafAtlas +
                                                      size_t(column) * kLeafTile + x;
                                    atlas.color[at] =
                                        Pack(EncodeSrgb(color.x), EncodeSrgb(color.y), EncodeSrgb(color.z), 1.0f);
                                    atlas.surface[at] = Pack(n.x * 0.5f + 0.5f, n.y * 0.5f + 0.5f, roughness, 0.0f);
                                }
                            });
    }
    return atlas;
}

// A kind's mesh: its blade, rings of its outline around its middle, cupped across, bowed along, folded at the midrib,
// twisted and crinkled (by the kind's own draws), and its stalk curving up off the ground; centred on the blade's
// area, its middle at height 0. UVs into the kind's tile.
Mesh MakeLeafMesh(u32 kind)
{
    const LeafFrame f = MakeLeafFrame(LeafForm(kind / 4));
    const u32 seed = 0x1EAF00u + kind * 131u;
    Random random(0x5EED1EAFull + kind * 7919ull);
    const float cup = random.Range(0.1f, 0.42f);
    const float bow = random.Range(-0.08f, 0.16f);
    const float fold = random.Range(0.0f, 0.12f);
    const float twist = random.Range(-0.1f, 0.1f);
    const float crinkle = random.Range(0.02f, 0.06f);
    const float lift = random.Range(0.0f, f.form == LeafForm::Maple ? 0.25f : 0.1f);
    const float extent = f.extent;
    auto height = [&](float x, float z, float rho)
    {
        const float u = x / extent;
        const float w = z / extent;
        return extent * (cup * w * w + bow * u * u + fold * std::abs(w) + twist * u * w + lift * rho * rho * rho +
                         crinkle * (Fbm(x / 0.02f, z / 0.02f, seed + 61u, 3) - 0.5f));
    };
    const float tileSize = float(kLeafTile) / float(kLeafAtlas);
    const u32 tileColumn = kind % kLeafTiles, tileRow = kind / kLeafTiles;
    const float u0 = float(tileColumn) * tileSize;
    const float v0 = float(tileRow) * tileSize;
    auto vertex = [&](float x, float y, float z)
    {
        return gpu::Vertex{float3(x, y, z), u0 + (x / extent * 0.5f + 0.5f) * tileSize, float3(0.0f, 1.0f, 0.0f),
                           v0 + (z / extent * 0.5f + 0.5f) * tileSize};
    };

    Mesh mesh;
    mesh.name = std::format("DryLeaf_{}_{}", kFormNames[kind / 4], kPaletteNames[kind % 4]);
    mesh.vertices.push_back(vertex(0.0f, height(0.0f, 0.0f, 0.0f), 0.0f));
    for (const float ring : kLeafRings)
    {
        for (u32 j = 0; j < kLeafDirections; ++j)
        {
            const float theta = kTwoPi * float(j) / float(kLeafDirections) - kPi;
            const float r = Outline(f.form, theta) * ring;
            const float x = r * std::cos(theta);
            const float z = r * std::sin(theta);
            mesh.vertices.push_back(vertex(x, height(x, z, ring), z));
        }
    }
    // Wound so that cross(e1, e2) points up (+y) on the flat outline.
    auto triangle = [&](u32 a, u32 b, u32 c)
    {
        const float3 pa = mesh.vertices[a].position;
        const float3 pb = mesh.vertices[b].position;
        const float3 pc = mesh.vertices[c].position;
        const float up = (pb.z - pa.z) * (pc.x - pa.x) - (pb.x - pa.x) * (pc.z - pa.z);
        if (up >= 0.0f)
        {
            mesh.indices.insert(mesh.indices.end(), {a, b, c});
        }
        else
        {
            mesh.indices.insert(mesh.indices.end(), {a, c, b});
        }
    };
    auto ringVertex = [](u32 ring, u32 j) { return 1u + ring * kLeafDirections + j % kLeafDirections; };
    for (u32 j = 0; j < kLeafDirections; ++j)
    {
        triangle(0u, ringVertex(0, j + 1), ringVertex(0, j));
        for (u32 ring = 0; ring + 1 < u32(kLeafRings.size()); ++ring)
        {
            triangle(ringVertex(ring, j), ringVertex(ring + 1, j + 1), ringVertex(ring + 1, j));
            triangle(ringVertex(ring, j), ringVertex(ring, j + 1), ringVertex(ring + 1, j + 1));
        }
    }
    const u32 bladeTriangles = u32(mesh.indices.size() / 3);
    // The stalk: a ribbon from inside the blade out beyond its base, curving up.
    constexpr u32 kStalkSegments = 6;
    const float baseHeight = height(f.base, 0.0f, 1.0f);
    for (u32 i = 0; i <= kStalkSegments; ++i)
    {
        const float s = float(i) / float(kStalkSegments);
        const float x = f.base + 0.004f - (f.stalk + 0.004f) * s;
        const float w = StalkHalfWidth(f, std::min(x, f.base + 0.004f));
        const float y = baseHeight + 0.0006f + 0.18f * f.stalk * s * s;
        mesh.vertices.push_back(vertex(x, y, -w));
        mesh.vertices.push_back(vertex(x, y, w));
    }
    const u32 stalk = 1u + u32(kLeafRings.size()) * kLeafDirections;
    for (u32 i = 0; i < kStalkSegments; ++i)
    {
        const u32 a = stalk + 2 * i;
        triangle(a, a + 1, a + 3);
        triangle(a, a + 3, a + 2);
    }

    // Centred on the blade's area, its middle (the vertex nearest to it) at height 0.
    float area = 0.0f;
    float2 centroid(0.0f);
    for (u32 t = 0; t < bladeTriangles; ++t)
    {
        const float3 a = mesh.vertices[mesh.indices[3 * t]].position;
        const float3 b = mesh.vertices[mesh.indices[3 * t + 1]].position;
        const float3 c = mesh.vertices[mesh.indices[3 * t + 2]].position;
        const float part = 0.5f * std::abs((b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x));
        area += part;
        centroid += float2(a.x + b.x + c.x, a.z + b.z + c.z) * (part / 3.0f);
    }
    centroid = centroid / std::max(area, 1e-12f);
    float nearest = 1e30f;
    float middle = 0.0f;
    for (u32 i = 0; i < stalk; ++i)
    {
        const float3 p = mesh.vertices[i].position;
        const float d = Square(p.x - centroid.x) + Square(p.z - centroid.y);
        if (d < nearest)
        {
            nearest = d;
            middle = p.y;
        }
    }
    for (gpu::Vertex& v : mesh.vertices)
    {
        v.position = v.position - float3(centroid.x, middle, centroid.y);
    }
    ComputeNormals(mesh);
    return mesh;
}

// --- balls ---------------------------------------------------------------------------------------------------

constexpr u32 kBallWidth = 512;
constexpr u32 kBallHeight = 256;

// A beach ball's vinyl: six gores, white between red, blue and yellow, white caps, grooves at the seams. u around,
// v from the top (+y) down.
MaterialTextures MakeBallTextures()
{
    MaterialTextures t;
    t.name = "Ball";
    t.width = kBallWidth;
    t.height = kBallHeight;
    t.color.resize(size_t(kBallWidth) * kBallHeight);
    t.surface.resize(size_t(kBallWidth) * kBallHeight);
    const std::array<float3, 6> gores = {Srgb(0.86f, 0.10f, 0.07f), Srgb(0.93f, 0.92f, 0.88f),
                                         Srgb(0.06f, 0.28f, 0.76f), Srgb(0.93f, 0.92f, 0.88f),
                                         Srgb(0.96f, 0.76f, 0.06f), Srgb(0.93f, 0.92f, 0.88f)};
    const float3 white = Srgb(0.93f, 0.92f, 0.88f);
    constexpr float kCap = 0.16f; // of pi, from each pole
    auto depth = [&](float u, float v)
    {
        // Seams, in radians of arc: between the gores and around the caps.
        const float polar = v * kPi;
        const float gore = Fract(u * 6.0f);
        const float toGore = std::min(gore, 1.0f - gore) * (kTwoPi / 6.0f) * std::sin(polar);
        const float toCap = std::min(std::abs(polar - kCap * kPi), std::abs(polar - (1.0f - kCap) * kPi));
        const bool onCap = polar < kCap * kPi || polar > (1.0f - kCap) * kPi;
        const float seam = std::min(onCap ? 1.0f : toGore, toCap);
        return -0.004f * (1.0f - Smoothstep(0.004f, 0.012f, seam));
    };
    detail::ParallelFor(int(kBallHeight),
                        [&](int y)
                        {
                            const float v = (float(y) + 0.5f) / float(kBallHeight);
                            const float polar = v * kPi;
                            const float ringUnit = std::max(std::sin(polar), 0.05f) * kTwoPi / float(kBallWidth);
                            const float rowUnit = kPi / float(kBallHeight);
                            for (u32 x = 0; x < kBallWidth; ++x)
                            {
                                const float u = (float(x) + 0.5f) / float(kBallWidth);
                                const bool onCap = polar < kCap * kPi || polar > (1.0f - kCap) * kPi;
                                const float3 base = onCap ? white : gores[std::min(u32(u * 6.0f), 5u)];
                                const float grain = 0.97f + 0.06f * Noise(u * 300.0f, v * 150.0f, 0xBA11u);
                                const float3 color = base * grain;
                                const float du = (depth(u + 1.0f / kBallWidth, v) - depth(u - 1.0f / kBallWidth, v)) /
                                                 (2.0f * ringUnit);
                                const float dv = (depth(u, v + 1.0f / kBallHeight) - depth(u, v - 1.0f / kBallHeight)) /
                                                 (2.0f * rowUnit);
                                const float3 n = hlsl::normalize(float3(-du, -dv, 1.0f));
                                const size_t at = size_t(y) * kBallWidth + x;
                                t.color[at] = Pack(EncodeSrgb(color.x), EncodeSrgb(color.y), EncodeSrgb(color.z), 1.0f);
                                t.surface[at] = Pack(n.x * 0.5f + 0.5f, n.y * 0.5f + 0.5f, onCap ? 0.38f : 0.32f, 0.0f);
                            }
                        });
    return t;
}

// A sphere of radius 1: rings from the top down, u around (from +x towards +z), v down from the top.
Mesh MakeBallMesh()
{
    constexpr u32 kAround = 48;
    constexpr u32 kRings = 24;
    Mesh mesh;
    mesh.name = "Ball";
    for (u32 i = 0; i <= kRings; ++i)
    {
        const float v = float(i) / float(kRings);
        const float polar = v * kPi;
        for (u32 j = 0; j <= kAround; ++j)
        {
            const float u = float(j) / float(kAround);
            const float azimuth = u * kTwoPi;
            const float3 n(std::sin(polar) * std::cos(azimuth), std::cos(polar), std::sin(polar) * std::sin(azimuth));
            mesh.vertices.push_back({n, u, n, v});
        }
    }
    for (u32 i = 0; i < kRings; ++i)
    {
        for (u32 j = 0; j < kAround; ++j)
        {
            const u32 a = i * (kAround + 1) + j;
            const u32 b = a + 1;
            const u32 c = a + kAround + 1;
            const u32 d = c + 1;
            for (const std::array<u32, 3> t : {std::array<u32, 3>{a, c, d}, std::array<u32, 3>{a, d, b}})
            {
                const float3 pa = mesh.vertices[t[0]].position;
                const float3 e1 = mesh.vertices[t[1]].position - pa;
                const float3 e2 = mesh.vertices[t[2]].position - pa;
                const float3 n = hlsl::cross(e1, e2);
                if (hlsl::dot(n, n) < 1e-12f)
                {
                    continue; // at a pole
                }
                if (hlsl::dot(n, pa + e1 + e2) >= 0.0f)
                {
                    mesh.indices.insert(mesh.indices.end(), {t[0], t[1], t[2]});
                }
                else
                {
                    mesh.indices.insert(mesh.indices.end(), {t[0], t[2], t[1]});
                }
            }
        }
    }
    return mesh;
}

// A template's mesh with the file's transform applied: flat in x-z, centred on its area, its middle at height 0.
Mesh BakeLeafTemplate(const Mesh& source, const float transform[3][4], std::string name)
{
    Mesh mesh = source;
    mesh.name = std::move(name);
    for (gpu::Vertex& v : mesh.vertices)
    {
        v.position = TransformPoint(transform, v.position);
    }
    float area = 0.0f;
    float2 centroid(0.0f);
    for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
    {
        const float3 a = mesh.vertices[mesh.indices[t]].position;
        const float3 b = mesh.vertices[mesh.indices[t + 1]].position;
        const float3 c = mesh.vertices[mesh.indices[t + 2]].position;
        const float part = 0.5f * std::abs((b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x));
        area += part;
        centroid += float2(a.x + b.x + c.x, a.z + b.z + c.z) * (part / 3.0f);
    }
    centroid = centroid / std::max(area, 1e-12f);
    float nearest = 1e30f;
    float middle = 0.0f;
    for (const gpu::Vertex& v : mesh.vertices)
    {
        const float d = Square(v.position.x - centroid.x) + Square(v.position.z - centroid.y);
        if (d < nearest)
        {
            nearest = d;
            middle = v.position.y;
        }
    }
    for (gpu::Vertex& v : mesh.vertices)
    {
        v.position = v.position - float3(centroid.x, middle, centroid.y);
    }
    ComputeNormals(mesh);
    return mesh;
}

// A rigid transform with a uniform scale: its translation, rotation (a unit quaternion x, y, z, w) and scale.
void Decompose(const float m[3][4], float3& translation, hlsl::float4& rotation, float& scale)
{
    translation = {m[0][3], m[1][3], m[2][3]};
    const float3 c0{m[0][0], m[1][0], m[2][0]};
    const float3 c1{m[0][1], m[1][1], m[2][1]};
    const float3 c2{m[0][2], m[1][2], m[2][2]};
    scale = std::cbrt(std::abs(hlsl::dot(c0, hlsl::cross(c1, c2))));
    scale = scale > 1e-8f ? scale : 1.0f;
    const float3 x = c0 / scale;
    const float3 y = c1 / scale;
    const float3 z = c2 / scale;
    // The rotation's rows are (x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z).
    const float trace = x.x + y.y + z.z;
    hlsl::float4 q;
    if (trace > 0.0f)
    {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q = {(y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25f * s};
    }
    else if (x.x > y.y && x.x > z.z)
    {
        const float s = std::sqrt(1.0f + x.x - y.y - z.z) * 2.0f;
        q = {0.25f * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s};
    }
    else if (y.y > z.z)
    {
        const float s = std::sqrt(1.0f + y.y - x.x - z.z) * 2.0f;
        q = {(y.x + x.y) / s, 0.25f * s, (z.y + y.z) / s, (z.x - x.z) / s};
    }
    else
    {
        const float s = std::sqrt(1.0f + z.z - x.x - y.y) * 2.0f;
        q = {(z.x + x.z) / s, (z.y + y.z) / s, 0.25f * s, (x.y - y.x) / s};
    }
    const float length = std::sqrt(hlsl::dot(q, q));
    rotation = length > 0.0f ? q * (1.0f / length) : hlsl::float4(0.0f, 0.0f, 0.0f, 1.0f);
}

} // namespace

std::vector<u32> BuildDetailGrid(std::span<const float3> points, float cellSize, float3 margin)
{
    float3 lo(1e30f, 1e30f, 1e30f);
    float3 hi(-1e30f, -1e30f, -1e30f);
    for (const float3& p : points)
    {
        lo = hlsl::min(lo, p);
        hi = hlsl::max(hi, p);
    }
    if (points.empty())
    {
        lo = float3(0.0f, 0.0f, 0.0f);
        hi = lo;
    }
    lo = lo - margin;
    hi = hi + margin;
    // Cells: the box's, at most 2^26 in all (8 MB) and 2^15 along an axis (16 levels).
    float cell = std::max(cellSize, 1e-3f);
    std::array<u32, 3> cells{};
    for (;; cell *= 2.0f)
    {
        const float3 extent = hi - lo;
        cells = {u32(std::floor(extent.x / cell)) + 1, u32(std::floor(extent.y / cell)) + 1,
                 u32(std::floor(extent.z / cell)) + 1};
        if (u64(cells[0]) * cells[1] * cells[2] <= (1u << 26) && std::ranges::max(cells) <= (1u << 15))
        {
            break;
        }
    }
    std::vector<u32> grid(gpu::kDetailGridHeaderWords, 0u);
    grid[0] = hlsl::asuint(lo.x);
    grid[1] = hlsl::asuint(lo.y);
    grid[2] = hlsl::asuint(lo.z);
    grid[3] = hlsl::asuint(cell);
    grid[4] = cells[0];
    grid[5] = cells[1];
    grid[6] = cells[2];
    u32 words = gpu::kDetailGridHeaderWords;
    u32 levels = 0;
    for (bool last = false; !last; ++levels)
    {
        AIR_CHECK(levels < gpu::kDetailGridMaxLevels, "a detail grid of {} x {} x {} cells takes over {} levels",
                  cells[0], cells[1], cells[2], gpu::kDetailGridMaxLevels);
        const u32 side = 1u << levels;
        const u64 n = u64((cells[0] + side - 1) >> levels) * ((cells[1] + side - 1) >> levels) *
                      ((cells[2] + side - 1) >> levels);
        grid[8 + levels] = words;
        words += u32((n + 31) / 32);
        last = n == 1;
    }
    grid[7] = levels;
    grid.resize(words, 0u);
    for (const float3& p : points)
    {
        MarkDetailGrid(grid, p);
    }
    return grid;
}

u32 MarkDetailGrid(std::span<u32> grid, float3 p)
{
    const float origin[3] = {hlsl::asfloat(grid[0]), hlsl::asfloat(grid[1]), hlsl::asfloat(grid[2])};
    const float cell = hlsl::asfloat(grid[3]);
    const u32 cells[3] = {grid[4], grid[5], grid[6]};
    const u32 levels = grid[7];
    const float at[3] = {p.x, p.y, p.z};
    u32 lo[3];
    u32 hi[3];
    for (u32 a = 0; a < 3; ++a)
    {
        const float c = std::floor((at[a] - origin[a]) / cell);
        if (!(c >= 0.0f && c < float(cells[a])))
        {
            return 0;
        }
        const u32 i = u32(c);
        lo[a] = i > 0 ? i - 1 : 0;
        hi[a] = std::min(i + 1, cells[a] - 1);
    }
    u32 set = 0;
    for (u32 level = 0; level < levels; ++level)
    {
        const u32 side = 1u << level;
        const u32 nx = (cells[0] + side - 1) >> level;
        const u32 ny = (cells[1] + side - 1) >> level;
        const u32 offset = grid[8 + level];
        for (u32 z = lo[2] >> level; z <= hi[2] >> level; ++z)
        {
            for (u32 y = lo[1] >> level; y <= hi[1] >> level; ++y)
            {
                for (u32 x = lo[0] >> level; x <= hi[0] >> level; ++x)
                {
                    const u32 index = x + nx * (y + ny * z);
                    const u32 bit = 1u << (index & 31u);
                    u32& word = grid[offset + (index >> 5)];
                    set += (word & bit) == 0 ? 1u : 0u;
                    word |= bit;
                }
            }
        }
    }
    return set;
}

gpu::BodyState MakeLeafState(const float transform[3][4], u32 shape, bool dropped, float reach)
{
    gpu::BodyState s{};
    float3 position;
    Decompose(transform, position, s.orientation, s.scale);
    s.position = position;
    s.still = dropped ? std::max(reach, 1e-3f) : 1.0f;
    s.flags = shape << gpu::kBodyShapeShift | (dropped ? gpu::kBodyPlace : gpu::kBodyAsleep | gpu::kBodyContact);
    return s;
}

gpu::LeafShape LeafShapeOf(const Mesh& mesh)
{
    gpu::LeafShape s{};
    for (const gpu::Vertex& v : mesh.vertices)
    {
        s.halfLength = std::max(s.halfLength, std::abs(v.position.x));
        s.halfWidth = std::max(s.halfWidth, std::abs(v.position.z));
    }
    if (s.halfLength <= 0.0f || s.halfWidth <= 0.0f)
    {
        return s;
    }
    // The middle: the vertex nearest to the origin; the rim: the outermost vertices (by their distance relative to the
    // half extents), whose mean height above the middle is the curl.
    float outermost = 0.0f;
    float nearest = 1e30f;
    float middle = 0.0f;
    for (const gpu::Vertex& v : mesh.vertices)
    {
        const float rho = Square(v.position.x / s.halfLength) + Square(v.position.z / s.halfWidth);
        outermost = std::max(outermost, rho);
        const float d = Square(v.position.x) + Square(v.position.z);
        if (d < nearest)
        {
            nearest = d;
            middle = v.position.y;
        }
    }
    float rim = 0.0f;
    float count = 0.0f;
    for (const gpu::Vertex& v : mesh.vertices)
    {
        const float rho = Square(v.position.x / s.halfLength) + Square(v.position.z / s.halfWidth);
        if (rho >= 0.6f * outermost)
        {
            rim += v.position.y;
            count += 1.0f;
        }
    }
    s.curl = count > 0.0f ? rim / count - middle : 0.0f;
    // One side's area: the triangles', or half of them where as many face down as up (a leaf of two layers, its upper
    // side and its underside, as the templates from photos are).
    float up = 0.0f;
    float down = 0.0f;
    for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3)
    {
        const float3 a = mesh.vertices[mesh.indices[t]].position;
        const float3 n = hlsl::cross(mesh.vertices[mesh.indices[t + 1]].position - a,
                                     mesh.vertices[mesh.indices[t + 2]].position - a);
        (n.y >= 0.0f ? up : down) += 0.5f * std::sqrt(hlsl::dot(n, n));
    }
    s.area = std::min(up, down) > 0.5f * std::max(up, down) ? 0.5f * (up + down) : up + down;
    return s;
}

const ParticleEmitter* FindLeaves(const SceneDesc& desc)
{
    const auto e = std::ranges::find(desc.particles.emitters, kLeavesName, &ParticleEmitter::name);
    return e != desc.particles.emitters.end() && e->instanceCount > 0 ? &*e : nullptr;
}

LeafKinds MakeLeafKinds(SceneDesc& desc)
{
    const u32 set = FindOrAddTextures(desc, kLeafTexturesName, MakeLeafTextures);
    Material m;
    m.name = std::string(kLeafTexturesName);
    m.baseColor = float3(1.0f);
    m.roughness = 1.0f; // the textures' as they are
    m.textures = set;
    const u32 material = FindOrAddMaterial(desc, m);
    LeafKinds kinds;
    for (u32 kind = 0; kind < kLeafKinds; ++kind)
    {
        const std::string name = std::format("DryLeaf_{}_{}", kFormNames[kind / 4], kPaletteNames[kind % 4]);
        kinds.meshes.push_back(FindOrAddMesh(desc, name, [&] { return MakeLeafMesh(kind); }));
        kinds.materials.push_back(material);
    }
    return kinds;
}

LeafKinds LoadLeafTemplates(SceneDesc& desc, const std::string& directory, std::string* error)
{
    const std::filesystem::path file = std::filesystem::path(directory) / "leaves.glb";
    std::error_code missing;
    if (!std::filesystem::exists(file, missing))
    {
        if (error)
        {
            *error = std::format("{} is not built (python3 tools/air.py fetch-scenes leaves)", file.string());
        }
        return {};
    }
    SceneDesc models;
    ImportOptions options;
    options.maxTextureSize = 1024;
    if (!ImportModel(models, file, options, error))
    {
        return {};
    }
    // Each template is a mesh of the file named DryLeaf_*, of one primitive (instance "<template>.<primitive>").
    std::map<std::string, u32> templates; // ordered: the same order on every platform
    for (u32 i = 0; i < u32(models.instances.size()); ++i)
    {
        if (models.instances[i].name.starts_with("DryLeaf_"))
        {
            templates.emplace(models.instances[i].name, i);
        }
    }
    if (templates.empty())
    {
        if (error)
        {
            *error = std::format("{} holds no leaf templates (meshes named DryLeaf_*): build it again (python3 "
                                 "tools/air.py fetch-scenes leaves)",
                                 file.string());
        }
        return {};
    }
    std::vector<std::optional<u32>> materials(models.materials.size());
    LeafKinds kinds;
    for (const auto& [name, i] : templates)
    {
        const Instance& in = models.instances[i];
        const std::string meshName = "LeafTemplate_" + name;
        const u32 mesh = FindOrAddMesh(desc, meshName, [&]
                                       { return BakeLeafTemplate(models.meshes[in.mesh], in.transform, meshName); });
        std::optional<u32>& material = materials[in.material];
        if (!material)
        {
            const Material& source = models.materials[in.material];
            const auto found = std::ranges::find(desc.materials, source.name, &Material::name);
            if (found != desc.materials.end())
            {
                material = u32(found - desc.materials.begin());
            }
            else
            {
                Material copy = source;
                if (copy.textures != kNoTextures)
                {
                    desc.textureSets.push_back(models.textureSets[copy.textures]);
                    copy.textures = u32(desc.textureSets.size() - 1);
                }
                material = detail::AddMaterial(desc, copy);
            }
        }
        const gpu::LeafShape shape = LeafShapeOf(desc.meshes[mesh]);
        if (shape.halfLength <= 0.0f || shape.halfWidth <= 0.0f || shape.area <= 0.0f)
        {
            continue; // not a leaf lying in the x-z plane
        }
        kinds.meshes.push_back(mesh);
        kinds.materials.push_back(*material);
    }
    if (kinds.meshes.empty() && error)
    {
        *error = std::format("{}: no template lies flat (in the x-z plane)", file.string());
    }
    return kinds;
}

LeafKinds AddLeafKinds(SceneDesc& desc)
{
    std::string problem;
    LeafKinds kinds = LoadLeafTemplates(desc, (SceneAssetsDirectory() / "leaves").string(), &problem);
    if (!kinds.meshes.empty())
    {
        return kinds;
    }
    AIR_LOG(Info, "Scene", "leaves made here: {}", problem);
    return MakeLeafKinds(desc);
}

void ScatterLeaves(SceneDesc& desc, const LeafKinds& kinds, float3 centre, float radius, u32 count, u32 seed)
{
    const LeafPatch patch{.centre = centre, .u = {radius, 0.0f}, .v = {0.0f, radius}, .count = count};
    ScatterLeaves(desc, kinds, std::span(&patch, 1), seed);
}

namespace
{

// A leaf to add: its kind, where it is dropped from, its yaw, scale and how far below it looks for ground.
struct LeafPick
{
    u32 kind = 0;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float yaw = 0.0f;
    float scale = 1.0f;
    float reach = 200.0f;
    bool flip = false; // the underside up
};

// The leaves as the description's last instances, sorted by kind (raster views draw each kind at once), bodies of its
// emitter of leaves, dropped onto the first surface below in the first frame.
void AddLeafPicks(SceneDesc& desc, const LeafKinds& kinds, std::vector<LeafPick>& picks)
{
    AIR_CHECK(!kinds.meshes.empty() && kinds.meshes.size() == kinds.materials.size(),
              "leaves need leaf kinds (a mesh and a material each)");
    if (picks.empty())
    {
        return;
    }
    std::vector<ParticleEmitter>& emitters = desc.particles.emitters;
    auto e = std::ranges::find(emitters, kLeavesName, &ParticleEmitter::name);
    if (e == emitters.end())
    {
        ParticleEmitter leaves;
        leaves.name = kLeavesName;
        leaves.look = ParticleLook::Mesh;
        leaves.body = ParticleBody::Plate;
        leaves.bodyDensity = kLeafDensity;
        leaves.collide = true;
        leaves.firstInstance = u32(desc.instances.size());
        e = emitters.insert(emitters.end(), std::move(leaves));
    }
    AIR_CHECK(u64(e->firstInstance) + e->instanceCount == desc.instances.size(),
              "scene '{}': its leaves must be its last instances (scatter them before adding others)", desc.name);
    std::ranges::stable_sort(picks, {}, &LeafPick::kind);
    for (const LeafPick& p : picks)
    {
        Instance& in = detail::AddInstance(desc, std::format("Leaf{}", e->instanceCount), kinds.meshes[p.kind],
                                           kinds.materials[p.kind]);
        // Turned about y by the yaw, the underside up by a half turn about x.
        const float c = std::cos(p.yaw) * p.scale;
        const float s = std::sin(p.yaw) * p.scale;
        const float flip = p.flip ? -1.0f : 1.0f;
        const float m[3][4] = {{c, 0.0f, s * flip, p.x}, {0.0f, p.scale * flip, 0.0f, p.y}, {-s, 0.0f, c * flip, p.z}};
        std::copy(&m[0][0], &m[0][0] + 12, &in.transform[0][0]);
        e->reach.resize(e->dropped.size(), 200.0f);
        e->dropped.push_back(e->instanceCount);
        e->reach.push_back(p.reach);
        ++e->instanceCount;
    }
}

} // namespace

void ScatterLeaves(SceneDesc& desc, const LeafKinds& kinds, std::span<const LeafPatch> patches, u32 seed)
{
    AIR_CHECK(!kinds.meshes.empty() && kinds.meshes.size() == kinds.materials.size(),
              "ScatterLeaves needs leaf kinds (a mesh and a material each)");
    Random random(seed);
    std::vector<LeafPick> picks;
    for (const LeafPatch& patch : patches)
    {
        for (u32 i = 0; i < patch.count; ++i)
        {
            LeafPick p;
            p.kind = random.NextU32() % u32(kinds.meshes.size());
            const float r = std::pow(random.Next(), 0.75f); // denser towards the middle
            const float angle = random.Range(0.0f, kTwoPi);
            const float2 at = patch.u * (r * std::cos(angle)) + patch.v * (r * std::sin(angle));
            p.x = patch.centre.x + at.x;
            p.y = patch.centre.y;
            p.z = patch.centre.z + at.y;
            p.yaw = random.Range(0.0f, kTwoPi);
            p.scale = random.Range(0.8f, 1.25f);
            p.flip = random.Next() < 0.35f; // the underside up
            p.reach = patch.reach;
            picks.push_back(p);
        }
    }
    AddLeafPicks(desc, kinds, picks);
}

std::vector<LeafPose> LeafPosesOf(std::span<const float3> positions, std::span<const u32> indices,
                                  const float transform[3][4], float minLength)
{
    // Corners within half a millimetre are one (a leaf's seams), and the corners of a triangle one piece.
    const u32 n = u32(positions.size());
    std::vector<float3> world(n);
    std::vector<u32> parent(n);
    for (u32 i = 0; i < n; ++i)
    {
        world[i] = TransformPoint(transform, positions[i]);
        parent[i] = i;
    }
    auto find = [&](u32 x)
    {
        while (parent[x] != x)
        {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto join = [&](u32 a, u32 b)
    {
        a = find(a);
        b = find(b);
        parent[std::max(a, b)] = std::min(a, b);
    };
    constexpr float kWeld = 0.0005f;
    auto cellOf = [](float3 p, float size)
    {
        return std::array<i32, 3>{i32(std::floor(p.x / size + 0.5f)), i32(std::floor(p.y / size + 0.5f)),
                                  i32(std::floor(p.z / size + 0.5f))};
    };
    {
        std::map<std::array<i32, 3>, u32> cells;
        for (u32 i = 0; i < n; ++i)
        {
            const auto [at, added] = cells.emplace(cellOf(world[i], kWeld), i);
            if (!added)
            {
                join(i, at->second);
            }
        }
    }
    const size_t triangles = indices.size() / 3;
    auto valid = [&](size_t t) { return indices[3 * t] < n && indices[3 * t + 1] < n && indices[3 * t + 2] < n; };
    for (size_t t = 0; t < triangles; ++t)
    {
        if (valid(t))
        {
            join(indices[3 * t], indices[3 * t + 1]);
            join(indices[3 * t], indices[3 * t + 2]);
        }
    }
    // Per piece: its area's middle and second moments over the ground (x, z), whose major axis is its length's, then
    // its corners' extents along and across that.
    struct Piece
    {
        double area = 0.0;
        double mx = 0.0; // the middle, times the area
        double my = 0.0;
        double mz = 0.0;
        double sxx = 0.0; // the second moments
        double sxz = 0.0;
        double szz = 0.0;
        float2 axis{1.0f, 0.0f};
        float2 lo{1e30f};
        float2 hi{-1e30f};
    };
    std::vector<u32> pieceOf(n, ~0u);
    std::vector<Piece> pieces;
    for (size_t t = 0; t < triangles; ++t)
    {
        if (!valid(t))
        {
            continue;
        }
        const u32 root = find(indices[3 * t]);
        if (pieceOf[root] == ~0u)
        {
            pieceOf[root] = u32(pieces.size());
            pieces.emplace_back();
        }
        const float3 a = world[indices[3 * t]];
        const float3 b = world[indices[3 * t + 1]];
        const float3 c = world[indices[3 * t + 2]];
        const double area = 0.5 * double(hlsl::length(hlsl::cross(b - a, c - a)));
        Piece& p = pieces[pieceOf[root]];
        const double x = double(a.x) + b.x + c.x;
        const double z = double(a.z) + b.z + c.z;
        p.area += area;
        p.mx += x * (area / 3.0);
        p.my += (double(a.y) + b.y + c.y) * (area / 3.0);
        p.mz += z * (area / 3.0);
        // A triangle's integral of x x^T over its area: area / 12 (sum of its corners' x x^T + (sum of x)(sum of x)^T).
        p.sxx += area / 12.0 * (double(a.x) * a.x + double(b.x) * b.x + double(c.x) * c.x + x * x);
        p.sxz += area / 12.0 * (double(a.x) * a.z + double(b.x) * b.z + double(c.x) * c.z + x * z);
        p.szz += area / 12.0 * (double(a.z) * a.z + double(b.z) * b.z + double(c.z) * c.z + z * z);
    }
    for (Piece& p : pieces)
    {
        const double area = std::max(p.area, 1e-30);
        const double x = p.mx / area;
        const double z = p.mz / area;
        const double cxx = p.sxx / area - x * x;
        const double cxz = p.sxz / area - x * z;
        const double czz = p.szz / area - z * z;
        const double angle = 0.5 * std::atan2(2.0 * cxz, cxx - czz); // the major axis of the area
        p.axis = float2(float(std::cos(angle)), float(std::sin(angle)));
    }
    for (u32 i = 0; i < n; ++i)
    {
        const u32 k = pieceOf[find(i)];
        if (k == ~0u)
        {
            continue;
        }
        Piece& p = pieces[k];
        const float2 w(world[i].x, world[i].z);
        const float2 along(hlsl::dot(w, p.axis), p.axis.x * w.y - p.axis.y * w.x);
        p.lo = float2(std::min(p.lo.x, along.x), std::min(p.lo.y, along.y));
        p.hi = float2(std::max(p.hi.x, along.x), std::max(p.hi.y, along.y));
    }
    // The leaves, but for slivers and the second of two pieces on top of each other (a leaf's sides modelled apart).
    std::vector<LeafPose> poses;
    std::map<std::array<i32, 3>, std::vector<u32>> near;
    constexpr float kCell = 0.02f;
    for (const Piece& p : pieces)
    {
        LeafPose pose;
        const double area = std::max(p.area, 1e-30);
        pose.position = float3(float(p.mx / area), float(p.my / area), float(p.mz / area));
        pose.axis = p.axis;
        pose.length = p.hi.x - p.lo.x;
        pose.width = p.hi.y - p.lo.y;
        if (p.area <= 0.0 || pose.length < minLength)
        {
            continue;
        }
        const std::array<i32, 3> cell = cellOf(pose.position, kCell);
        bool twin = false;
        for (int dz = -1; dz <= 1 && !twin; ++dz)
        {
            for (int dy = -1; dy <= 1 && !twin; ++dy)
            {
                for (int dx = -1; dx <= 1 && !twin; ++dx)
                {
                    const auto at = near.find({cell[0] + dx, cell[1] + dy, cell[2] + dz});
                    for (u32 j = 0; at != near.end() && j < at->second.size() && !twin; ++j)
                    {
                        const LeafPose& other = poses[at->second[j]];
                        twin = hlsl::length(other.position - pose.position) < 0.2f * pose.length &&
                               std::abs(other.length - pose.length) < 0.25f * pose.length;
                    }
                }
            }
        }
        if (!twin)
        {
            near[cell].push_back(u32(poses.size()));
            poses.push_back(pose);
        }
    }
    return poses;
}

void PlaceLeaves(SceneDesc& desc, const LeafKinds& kinds, std::span<const LeafPose> poses, float reach, u32 seed)
{
    AIR_CHECK(!kinds.meshes.empty() && kinds.meshes.size() == kinds.materials.size(),
              "PlaceLeaves needs leaf kinds (a mesh and a material each)");
    // The kinds' lengths and widths, from their meshes.
    std::vector<float2> size(kinds.meshes.size());
    for (size_t k = 0; k < size.size(); ++k)
    {
        const gpu::LeafShape shape = LeafShapeOf(desc.meshes[kinds.meshes[k]]);
        size[k] = float2(2.0f * std::max(shape.halfLength, 1e-4f), 2.0f * std::max(shape.halfWidth, 1e-4f));
    }
    Random random(seed);
    std::vector<LeafPick> picks;
    picks.reserve(poses.size());
    for (const LeafPose& pose : poses)
    {
        // A kind within a fifth of its width for its length, chosen at random among those (else the closest).
        const float aspect = std::max(pose.width, 1e-4f) / std::max(pose.length, 1e-4f);
        u32 closest = 0;
        u32 within = 0;
        LeafPick p;
        float best = 1e30f;
        for (u32 k = 0; k < u32(size.size()); ++k)
        {
            const float apart = std::abs(std::log(size[k].y / size[k].x / aspect));
            if (apart < best)
            {
                best = apart;
                closest = k;
            }
            if (apart < 0.2f && random.Next() * float(++within) < 1.0f)
            {
                p.kind = k;
            }
        }
        p.kind = within > 0 ? p.kind : closest;
        p.scale = std::clamp(pose.length / size[p.kind].x, 0.4f, 2.5f);
        // Its length along the axis, either way round: the mesh's x turned by the yaw is (cos, 0, -sin).
        p.yaw = std::atan2(-pose.axis.y, pose.axis.x) + (random.Next() < 0.5f ? std::numbers::pi_v<float> : 0.0f);
        p.flip = random.Next() < 0.35f;
        p.x = pose.position.x;
        p.y = pose.position.y + 0.05f; // dropped from just above where it lay
        p.z = pose.position.z;
        p.reach = reach;
        picks.push_back(p);
    }
    AddLeafPicks(desc, kinds, picks);
}

void AddBalls(SceneDesc& desc, u32 count)
{
    count = std::min(count, gpu::kMaxBalls);
    Dynamics& d = desc.dynamics;
    if (count == 0 || d.ballCount > 0)
    {
        return;
    }
    const u32 set = FindOrAddTextures(desc, "Ball", MakeBallTextures);
    Material m;
    m.name = "Ball";
    m.baseColor = float3(1.0f);
    m.roughness = 1.0f; // the textures'
    m.textures = set;
    const u32 material = FindOrAddMaterial(desc, m);
    const u32 mesh = FindOrAddMesh(desc, "Ball", MakeBallMesh);
    d.firstBall = u32(desc.instances.size());
    d.ballCount = count;
    for (u32 i = 0; i < count; ++i)
    {
        // Out of sight until thrown (the dynamics hide them): where they are does not count (SceneBounds).
        Instance& in = detail::AddInstance(desc, std::format("Ball{}", i), mesh, material);
        in.transform[0][0] = in.transform[1][1] = in.transform[2][2] = 0.1f;
    }
}

} // namespace air::renderer
