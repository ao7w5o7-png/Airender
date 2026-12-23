// Lily pads and water lilies on a pond (AddLilyPads, LilyPads.h; docs/architecture.md §8.22): where they float
// (the pond's open water, by the bounds of what crosses its level), and what floats there. Templates made in Blender
// from photos (tools/blender/lilies, LoadLilyModels) are instanced where they are built; else the meshes of the pads,
// flowers and buds, and their textures, are made here: an atlas of 4 x 4 tiles of 512 x 512 texels (twelve pads'
// upper sides, a pad's underside, cream and blushing petals, sepals and stamens), which every pond's mesh shares
// through one material. Deterministic: integer hashes, and PCG32 streams whose draws each sit in a statement of
// their own.

#include "air/renderer/SceneFiles.h"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/detail/ParallelFor.h"
#include "air/renderer/detail/SceneBuilders.h"
#include "air/scenes/LilyPads.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <map>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;
namespace
{

using hlsl::float2;

constexpr float kPi = std::numbers::pi_v<float>;
constexpr float kTwoPi = 2.0f * kPi;

float3 Srgb(float r, float g, float b)
{
    auto linear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
    return float3(linear(r), linear(g), linear(b));
}

float3 Srgb(float3 c)
{
    return Srgb(c.x, c.y, c.z);
}

// 0 at edge0, 1 at edge1 (either way round), smooth between.
float Smoothstep(float edge0, float edge1, float x)
{
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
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

// --- where pads float ------------------------------------------------------------------------------------

// What a pad keeps clear of: the footprint (x, z) of something crossing the water's level.
struct Footprint
{
    float x0, z0, x1, z1;
    bool floating; // small (a bowl): not the open water's edge
};

float FootprintDistance(const Footprint& f, float x, float z)
{
    const float dx = std::max({f.x0 - x, 0.0f, x - f.x1});
    const float dz = std::max({f.z0 - z, 0.0f, z - f.z1});
    return std::sqrt(dx * dx + dz * dz);
}

struct LilyPond
{
    float x0 = 0.0f; // the water's extent
    float z0 = 0.0f;
    float x1 = 0.0f;
    float z1 = 0.0f;
    float level = 0.0f;
    std::vector<Footprint> footprints;

    // Whether a disc of radius r at (x, z) lies on open water.
    bool Open(float x, float z, float r) const
    {
        constexpr float kMargin = 0.04f;
        if (x - r < x0 + kMargin || x + r > x1 - kMargin || z - r < z0 + kMargin || z + r > z1 - kMargin)
        {
            return false;
        }
        return std::ranges::all_of(footprints,
                                   [&](const Footprint& f) { return FootprintDistance(f, x, z) >= r + kMargin; });
    }

    // How far (x, z) is from the open water's edge: the quad's sides and what stands in the water, not floats.
    float EdgeDistance(float x, float z) const
    {
        float d = std::min({x - x0, x1 - x, z - z0, z1 - z});
        for (const Footprint& f : footprints)
        {
            if (!f.floating)
            {
                d = std::min(d, FootprintDistance(f, x, z));
            }
        }
        return d;
    }
};

LilyPond MakeLilyPond(const SceneDesc& scene, const std::array<float3, 4>& water)
{
    LilyPond pond;
    pond.x0 = std::min({water[0].x, water[1].x, water[2].x, water[3].x});
    pond.x1 = std::max({water[0].x, water[1].x, water[2].x, water[3].x});
    pond.z0 = std::min({water[0].z, water[1].z, water[2].z, water[3].z});
    pond.z1 = std::max({water[0].z, water[1].z, water[2].z, water[3].z});
    pond.level = 0.25f * (water[0].y + water[1].y + water[2].y + water[3].y);
    const float area = (pond.x1 - pond.x0) * (pond.z1 - pond.z0);
    auto consider = [&](float3 lo, float3 hi, const float transform[3][4])
    {
        float3 worldLo(1e30f);
        float3 worldHi(-1e30f);
        for (u32 corner = 0; corner < 8; ++corner)
        {
            const float3 p =
                TransformPoint(transform, float3((corner & 1u) != 0u ? hi.x : lo.x, (corner & 2u) != 0u ? hi.y : lo.y,
                                                 (corner & 4u) != 0u ? hi.z : lo.z));
            worldLo = hlsl::min(worldLo, p);
            worldHi = hlsl::max(worldHi, p);
        }
        // Across the water's level (or a little above it: paving laid over the quad's margins), over the pond, and
        // smaller than a quarter of it: the floor holding the pond, and the water itself, are no obstacles.
        if (worldLo.y > pond.level + 0.3f || worldHi.y < pond.level - 0.05f || worldHi.x < pond.x0 ||
            worldLo.x > pond.x1 || worldHi.z < pond.z0 || worldLo.z > pond.z1 ||
            (worldHi.x - worldLo.x) * (worldHi.z - worldLo.z) > 0.25f * area)
        {
            return;
        }
        pond.footprints.push_back({worldLo.x, worldLo.z, worldHi.x, worldHi.z,
                                   std::max(worldHi.x - worldLo.x, worldHi.z - worldLo.z) < 0.6f});
    };
    std::vector<std::pair<float3, float3>> meshBounds(scene.meshes.size(), {float3(1e30f), float3(-1e30f)});
    for (size_t m = 0; m < scene.meshes.size(); ++m)
    {
        for (const gpu::Vertex& v : scene.meshes[m].vertices)
        {
            meshBounds[m].first = hlsl::min(meshBounds[m].first, v.position);
            meshBounds[m].second = hlsl::max(meshBounds[m].second, v.position);
        }
    }
    for (const Instance& in : scene.instances)
    {
        if (!scene.meshes[in.mesh].vertices.empty())
        {
            consider(meshBounds[in.mesh].first, meshBounds[in.mesh].second, in.transform);
        }
    }
    if (scene.clusterGeometry)
    {
        for (const ClusterInstance& in : scene.clusterInstances)
        {
            const ClusteredMesh& mesh = scene.clusterGeometry->meshes[in.mesh];
            consider(mesh.boundsMin, mesh.boundsMax, in.transform);
        }
    }
    return pond;
}

struct LilyPad
{
    float x, z, radius;
};

// Patches along the open water's edges (their seeds within 0.7 m of it, 2.5 m apart, one per 16 m2 of open water;
// 8 - 19 pads each, spread by 0.55 m about the seed, none overlapping), then as many pads alone within 1.5 m of
// the edges. Every coordinate is drawn in its own statement: the order of draws is the same on every compiler.
std::vector<LilyPad> ScatterLilyPads(const LilyPond& pond, Random& random)
{
    std::vector<LilyPad> pads;
    constexpr u32 kSamples = 4000;
    u32 open = 0;
    for (u32 i = 0; i < kSamples; ++i)
    {
        const float x = random.Range(pond.x0, pond.x1);
        const float z = random.Range(pond.z0, pond.z1);
        open += pond.Open(x, z, 0.0f) ? 1u : 0u;
    }
    const float area = (pond.x1 - pond.x0) * (pond.z1 - pond.z0) * float(open) / float(kSamples);
    // Too little open water, or bounds that cover most of the surface: curved walls' boxes round a basin (Zorah's
    // sunken pond, 8% open) hide where its water is, and their slivers held a stray patch of three pads.
    if (area < 6.0f || open < kSamples / 3u)
    {
        return pads;
    }
    auto fits = [&](float x, float z, float r)
    {
        return pond.Open(x, z, r) &&
               std::ranges::all_of(pads,
                                   [&](const LilyPad& p)
                                   {
                                       const float dx = x - p.x;
                                       const float dz = z - p.z;
                                       return dx * dx + dz * dz >= (r + p.radius) * (r + p.radius);
                                   });
    };
    const u32 patches = std::max(2u, u32(std::lround(area / 16.0f)));
    std::vector<float2> seeds;
    for (u32 i = 0; i < 2000 && seeds.size() < patches; ++i)
    {
        const float x = random.Range(pond.x0, pond.x1);
        const float z = random.Range(pond.z0, pond.z1);
        const bool apart = std::ranges::all_of(seeds, [&](float2 s) { return hlsl::length(s - float2(x, z)) >= 2.5f; });
        if (apart && pond.Open(x, z, 0.3f) && pond.EdgeDistance(x, z) < 0.7f)
        {
            seeds.push_back(float2(x, z));
        }
    }
    for (const float2 seed : seeds)
    {
        const u32 count = 8u + random.NextU32() % 12u;
        u32 placed = 0;
        for (u32 attempt = 0; attempt < count * 8u && placed < count; ++attempt)
        {
            const float u1 = std::max(random.Next(), 1e-6f);
            const float u2 = random.Next();
            const float spread = std::sqrt(-2.0f * std::log(u1)) * 0.55f; // Box-Muller
            const float x = seed.x + spread * std::cos(kTwoPi * u2);
            const float z = seed.y + spread * std::sin(kTwoPi * u2);
            const float r = random.Range(0.12f, 0.3f);
            if (fits(x, z, r))
            {
                pads.push_back({x, z, r});
                ++placed;
            }
        }
    }
    u32 alone = 0;
    for (u32 i = 0; i < patches * 40u && alone < patches; ++i)
    {
        const float x = random.Range(pond.x0, pond.x1);
        const float z = random.Range(pond.z0, pond.z1);
        const float r = random.Range(0.12f, 0.24f);
        if (pond.EdgeDistance(x, z) < 1.5f && fits(x, z, r))
        {
            pads.push_back({x, z, r});
            ++alone;
        }
    }
    return pads;
}

// --- noise -----------------------------------------------------------------------------------------------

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

// Cellular noise over points scattered one per unit cell: the distances from (x, y) to the nearest and the second
// nearest, and a hash of the nearest one's cell.
struct CellSample
{
    float nearest, second, id;
};

CellSample Cells(float x, float y, u32 seed)
{
    const int cx = int(std::floor(x));
    const int cy = int(std::floor(y));
    CellSample s{1e9f, 1e9f, 0.0f};
    for (int j = -1; j <= 1; ++j)
    {
        for (int i = -1; i <= 1; ++i)
        {
            const float px = float(cx + i) + Hash(cx + i, cy + j, seed);
            const float py = float(cy + j) + Hash(cx + i, cy + j, seed ^ 0x5BD1E995u);
            const float d = std::sqrt((px - x) * (px - x) + (py - y) * (py - y));
            if (d < s.nearest)
            {
                s.second = s.nearest;
                s.nearest = d;
                s.id = Hash(cx + i, cy + j, seed + 1u);
            }
            else if (d < s.second)
            {
                s.second = d;
            }
        }
    }
    return s;
}

// --- the atlas: its tiles --------------------------------------------------------------------------------

constexpr u32 kTiles = 4; // per side
constexpr u32 kTile = 512;
constexpr u32 kAtlas = kTiles * kTile;
constexpr u32 kLeafVariants = 12; // tiles 0 - 11: the pads' upper sides
constexpr u32 kUndersideTile = 12;
constexpr u32 kPetalTile = 13; // cream
constexpr u32 kBlushTile = 14; // blushing pink towards the tips
constexpr u32 kSepalTile = 15; // sepals (open flowers' above, buds' below) and stamens (right)
// A pad in its tile: centred, a leaf unit (the pad's radius) kLeafScale of the tile; its rim, at most 1.06 leaf units
// out, stays 12 texels inside it.
constexpr float kLeafScale = 0.45f;
constexpr float kLeafTexel = 1.0f / (float(kTile) * kLeafScale); // a texel, in leaf units

// Where blades lie in their tiles (s0, t0, s1, t1), across them along s, from base to tip along t.
struct Rect
{
    float s0, t0, s1, t1;
};
constexpr Rect kPetalRect = {0.03f, 0.03f, 0.97f, 0.97f};
constexpr Rect kSepalRect = {0.03f, 0.03f, 0.47f, 0.47f};
constexpr Rect kBudRect = {0.03f, 0.53f, 0.47f, 0.97f};
constexpr Rect kStamenRect = {0.53f, 0.03f, 0.97f, 0.97f};

// Where (s, t) of a tile (both in [0, 1]) lies in the atlas.
float2 AtlasUv(u32 tile, float s, float t)
{
    const u32 column = tile % kTiles, row = tile / kTiles;
    return float2((float(column) + s) / float(kTiles), (float(row) + t) / float(kTiles));
}

// A pad's outline in leaf units (its radius 1), the same in its tile and its mesh, so that the rim's colours follow
// the edge: a disc with a narrow cleft (the sinus, from the rim to the stalk at the centre, along +x), the lobes'
// tips beside it rounded, its rim a little wavy, older leaves' bitten (insects, snails).
struct LeafShape
{
    struct Bite
    {
        float angle, width, depth; // width: half of it, radians
    };
    float sinus = 0.05f;         // the cleft's half-width, radians
    std::array<float, 3> wave{}; // the rim's waves of 3, 5 and 9 per turn
    std::array<float, 3> phase{};
    std::vector<Bite> bites;

    // The rim's distance from the centre at angle a, in [sinus, 2 pi - sinus].
    float Edge(float a) const
    {
        float r = 1.0f + wave[0] * std::sin(3.0f * a + phase[0]) + wave[1] * std::sin(5.0f * a + phase[1]) +
                  wave[2] * std::sin(9.0f * a + phase[2]);
        const float tip = 1.0f - Smoothstep(0.0f, 0.3f, std::min(a - sinus, kTwoPi - sinus - a));
        r -= 0.08f * tip * tip;
        for (const Bite& b : bites)
        {
            const float d = std::abs(a - b.angle) / b.width;
            if (d < 1.0f)
            {
                r -= b.depth * std::sqrt(1.0f - d * d);
            }
        }
        return r;
    }
};

// The colours and marks of a pad's upper side (sRGB colours).
struct LeafLook
{
    float3 lamina;     // the blade
    float3 margin;     // a thin rim, reddish on many leaves
    float marginWidth; // leaf units
    float veins;       // how much lighter the veins are
    float3 blotch;     // mottling's colour
    float blotches;    // how much of the blade it covers (0: none)
    float blotchScale; // its patches per leaf unit
    float age;         // 0 young .. 1 old: yellowing towards the rim, dry patches along it, bites
    u32 spots;         // leaf spots (a fungus): dark cores in yellow halos
    u32 drops;         // water drops
    float gloss;       // the wax's roughness
};

// Fresh, deep and olive greens (olive rather than grass green: the demo's, under its sunset), one reddening towards
// its rim, mottled and speckled cultivars, older leaves yellowing and drying from the rim, some wet with drops.
constexpr std::array<LeafLook, kLeafVariants> kLeafLooks = {{
    {{0.19f, 0.31f, 0.1f}, {0.42f, 0.16f, 0.1f}, 0.012f, 0.55f, {}, 0.0f, 0.0f, 0.15f, 0, 3, 0.16f},
    {{0.13f, 0.25f, 0.08f}, {0.4f, 0.12f, 0.09f}, 0.015f, 0.5f, {}, 0.0f, 0.0f, 0.25f, 1, 0, 0.18f},
    {{0.25f, 0.31f, 0.11f}, {0.36f, 0.2f, 0.1f}, 0.01f, 0.5f, {}, 0.0f, 0.0f, 0.45f, 2, 0, 0.22f},
    {{0.2f, 0.29f, 0.1f}, {0.34f, 0.13f, 0.09f}, 0.12f, 0.45f, {}, 0.0f, 0.0f, 0.05f, 0, 2, 0.16f},
    {{0.18f, 0.29f, 0.1f}, {0.4f, 0.14f, 0.1f}, 0.012f, 0.5f, {0.26f, 0.1f, 0.1f}, 0.25f, 8.0f, 0.2f, 0, 0, 0.18f},
    {{0.27f, 0.33f, 0.11f}, {0.4f, 0.25f, 0.1f}, 0.01f, 0.5f, {}, 0.0f, 0.0f, 0.85f, 4, 0, 0.28f},
    {{0.17f, 0.3f, 0.1f}, {0.38f, 0.15f, 0.1f}, 0.012f, 0.55f, {}, 0.0f, 0.0f, 0.1f, 0, 6, 0.15f},
    {{0.12f, 0.22f, 0.08f}, {0.5f, 0.13f, 0.09f}, 0.022f, 0.5f, {}, 0.0f, 0.0f, 0.3f, 1, 0, 0.18f},
    {{0.21f, 0.3f, 0.1f}, {0.4f, 0.16f, 0.1f}, 0.012f, 0.5f, {0.22f, 0.09f, 0.1f}, 0.12f, 22.0f, 0.3f, 0, 2, 0.18f},
    {{0.24f, 0.3f, 0.12f}, {0.36f, 0.18f, 0.1f}, 0.01f, 0.4f, {}, 0.0f, 0.0f, 0.6f, 3, 0, 0.25f},
    {{0.2f, 0.31f, 0.1f}, {0.4f, 0.16f, 0.1f}, 0.012f, 0.5f, {}, 0.0f, 0.0f, 0.7f, 1, 1, 0.24f},
    {{0.14f, 0.26f, 0.09f}, {0.42f, 0.14f, 0.1f}, 0.014f, 0.55f, {}, 0.0f, 0.0f, 0.2f, 0, 5, 0.15f},
}};

LeafShape MakeLeafShape(u32 variant)
{
    Random random(0x1EAF0000u + variant);
    LeafShape shape;
    shape.sinus = random.Range(0.03f, 0.075f);
    for (u32 i = 0; i < 3; ++i)
    {
        shape.wave[i] = random.Range(0.0f, 0.02f - 0.006f * float(i));
        shape.phase[i] = random.Range(0.0f, kTwoPi);
    }
    const float age = kLeafLooks[variant].age;
    const u32 extra = random.NextU32();
    const u32 bites = age > 0.5f ? 1u + extra % 3u : (age > 0.25f ? extra % 2u : 0u);
    for (u32 i = 0; i < bites; ++i)
    {
        LeafShape::Bite b;
        b.angle = random.Range(shape.sinus + 0.5f, kTwoPi - shape.sinus - 0.5f);
        b.width = random.Range(0.1f, 0.22f);
        b.depth = random.Range(0.03f, 0.08f);
        shape.bites.push_back(b);
    }
    return shape;
}

// The pads' outlines, one per variant: the same for every pond, and in the textures.
const std::array<LeafShape, kLeafVariants>& LeafShapes()
{
    static const std::array<LeafShape, kLeafVariants> shapes = []
    {
        std::array<LeafShape, kLeafVariants> s;
        for (u32 i = 0; i < kLeafVariants; ++i)
        {
            s[i] = MakeLeafShape(i);
        }
        return s;
    }();
    return shapes;
}

// A piece of a vein (leaf units): from a to b, its half-width from wa to wb.
struct Vein
{
    float2 a, b;
    float wa, wb;
};

// A leaf's veins: primaries from the stalk at the centre, about evenly over the blade's angles, each forking twice
// on its way out (near 0.4 and 0.7 of the radius) into branches that part to keep the veins about evenly apart,
// ending short of the rim, where loops join their tips.
std::vector<Vein> MakeVeins(const LeafShape& shape, float widthScale, u32 seed)
{
    Random random(seed);
    std::vector<Vein> veins;
    const float lo = shape.sinus + 0.03f;
    const float hi = kTwoPi - shape.sinus - 0.03f;
    // From (r0, a0) to (r1, a1), polar; the angle eased out: a fork's branches part at once, then run out.
    auto grow = [&](float r0, float a0, float r1, float a1, float w0, float w1)
    {
        constexpr u32 kPieces = 8;
        float2 from(r0 * std::cos(a0), r0 * std::sin(a0));
        for (u32 i = 1; i <= kPieces; ++i)
        {
            const float t0 = float(i - 1) / float(kPieces);
            const float t = float(i) / float(kPieces);
            const float r = r0 + (r1 - r0) * t;
            const float a = a0 + (a1 - a0) * (1.0f - (1.0f - t) * (1.0f - t));
            const float2 to(r * std::cos(a), r * std::sin(a));
            veins.push_back({from, to, (w0 + (w1 - w0) * t0) * widthScale, (w0 + (w1 - w0) * t) * widthScale});
            from = to;
        }
    };
    struct Tip
    {
        float angle, radius;
    };
    std::vector<Tip> tips;
    const u32 count = 19u + random.NextU32() % 6u;
    const float spacing = (hi - lo) / float(count);
    for (u32 i = 0; i < count; ++i)
    {
        const float jitter = random.Range(-0.2f, 0.2f);
        const float bend = random.Range(-0.08f, 0.08f);
        const float fork1 = random.Range(0.3f, 0.45f);
        const float fork2 = random.Range(0.6f, 0.75f);
        const float a0 = std::clamp(lo + spacing * (float(i) + 0.5f + jitter), lo, hi);
        const float a1 = std::clamp(a0 + bend, lo, hi);
        grow(0.015f, a0, fork1, a1, 0.008f, 0.0055f);
        for (int side = -1; side <= 1; side += 2)
        {
            const float b = std::clamp(a1 + float(side) * 0.25f * spacing, lo, hi);
            grow(fork1, a1, fork2, b, 0.005f, 0.0036f);
            const bool forks = random.Next() < 0.85f;
            for (int twig = -1; twig <= (forks ? 1 : -1); twig += 2)
            {
                const float c = forks ? std::clamp(b + float(twig) * 0.125f * spacing, lo, hi) : b;
                const float end = 0.93f * shape.Edge(c);
                grow(fork2, b, end, c, 0.003f, 0.0014f);
                tips.push_back({c, end});
            }
        }
    }
    // Loops along the rim: from each tip to the next, bulging towards the rim.
    std::ranges::sort(tips, {}, &Tip::angle);
    for (size_t i = 0; i + 1 < tips.size(); ++i)
    {
        const Tip& p = tips[i];
        const Tip& q = tips[i + 1];
        if (q.angle - p.angle > spacing)
        {
            continue;
        }
        constexpr u32 kPieces = 4;
        float2 from(p.radius * std::cos(p.angle), p.radius * std::sin(p.angle));
        for (u32 k = 1; k <= kPieces; ++k)
        {
            const float t = float(k) / float(kPieces);
            const float a = p.angle + (q.angle - p.angle) * t;
            const float r =
                std::min(p.radius + (q.radius - p.radius) * t + 0.025f * std::sin(kPi * t), shape.Edge(a) - 0.02f);
            const float2 to(r * std::cos(a), r * std::sin(a));
            veins.push_back({from, to, 0.0012f * widthScale, 0.0012f * widthScale});
            from = to;
        }
    }
    return veins;
}

// A round mark on a leaf (leaf units): a spot, a drop.
struct Mark
{
    float2 at;
    float radius;
};

// Marks over the blade, apart from each other and clear of its edges.
std::vector<Mark> ScatterMarks(const LeafShape& shape, u32 count, float smallest, float largest, Random& random)
{
    std::vector<Mark> marks;
    for (u32 attempt = 0; attempt < count * 20u && marks.size() < count; ++attempt)
    {
        const float radius = random.Range(smallest, largest);
        const float r = random.Range(0.12f, 0.85f);
        const float a = random.Range(shape.sinus + 0.25f, kTwoPi - shape.sinus - 0.25f);
        const float2 at(r * std::cos(a), r * std::sin(a));
        const bool apart = std::ranges::all_of(marks, [&](const Mark& m)
                                               { return hlsl::length(m.at - at) > 1.5f * (m.radius + radius); });
        if (apart && r + 2.0f * radius < shape.Edge(a))
        {
            marks.push_back({at, radius});
        }
    }
    return marks;
}

// What a tile says about one texel.
struct TexelValue
{
    float3 color{}; // linear
    float roughness = 0.5f;
    float height = 0.0f;   // in the tile's units (TileContext::unit is a texel)
    float coverage = 1.0f; // how much of it the surface covers; the tile's mean fills the rest
};

// What one tile's texels are made from.
struct TileContext
{
    u32 tile = 0;
    float unit = 1.0f / float(kTile); // a texel in the units of the tile's heights
    // The pads' (upper sides and the underside):
    const LeafLook* look = nullptr;
    LeafShape shape;
    float3 lamina{}, margin{}, blotch{};
    std::vector<float> line, depth; // the veins stamped: how much of each texel they cover, how deep they lie
    std::vector<Mark> spots, drops;
};

// Stamps veins into a tile: `line` how much of a texel a vein covers (its strongest), `depth` how deep its groove or
// high its rib is (leaf units, depthPerWidth of the vein's half-width).
void StampVeins(const std::vector<Vein>& veins, float depthPerWidth, TileContext& context)
{
    constexpr float kThinnest = 0.75f; // texels: thinner veins are drawn this wide, and fainter
    auto texel = [](float2 p) {
        return float2((0.5f + p.x * kLeafScale) * float(kTile) - 0.5f, (0.5f + p.y * kLeafScale) * float(kTile) - 0.5f);
    };
    for (const Vein& v : veins)
    {
        const float2 a = texel(v.a);
        const float2 b = texel(v.b);
        const float wa = v.wa / kLeafTexel;
        const float wb = v.wb / kLeafTexel;
        const float reach = 3.0f * std::max({wa, wb, kThinnest});
        const int x0 = std::max(0, int(std::floor(std::min(a.x, b.x) - reach)));
        const int x1 = std::min(int(kTile) - 1, int(std::ceil(std::max(a.x, b.x) + reach)));
        const int y0 = std::max(0, int(std::floor(std::min(a.y, b.y) - reach)));
        const int y1 = std::min(int(kTile) - 1, int(std::ceil(std::max(a.y, b.y) + reach)));
        const float2 ab = b - a;
        const float length2 = std::max(hlsl::dot(ab, ab), 1e-12f);
        for (int y = y0; y <= y1; ++y)
        {
            for (int x = x0; x <= x1; ++x)
            {
                const float2 p = float2(float(x), float(y));
                const float t = std::clamp(hlsl::dot(p - a, ab) / length2, 0.0f, 1.0f);
                const float d = hlsl::length(p - (a + ab * t));
                const float w = wa + (wb - wa) * t;
                const float drawn = std::max(w, kThinnest);
                const float f = std::min(1.0f, w / kThinnest) * std::exp(-(d / drawn) * (d / drawn));
                const size_t i = size_t(y) * kTile + size_t(x);
                context.line[i] = std::max(context.line[i], f);
                context.depth[i] = std::max(context.depth[i], f * depthPerWidth * w * kLeafTexel);
            }
        }
    }
}

TileContext MakeTileContext(u32 tile)
{
    TileContext context;
    context.tile = tile;
    if (tile > kUndersideTile)
    {
        return context;
    }
    context.unit = kLeafTexel;
    context.line.assign(size_t(kTile) * kTile, 0.0f);
    context.depth.assign(size_t(kTile) * kTile, 0.0f);
    if (tile == kUndersideTile)
    {
        // The underside serves every pad's shape: no cleft, and its veins (ribs) out to beyond any rim.
        context.shape.sinus = 0.0f;
        StampVeins(MakeVeins(context.shape, 1.6f, 0x5E1A00FFu), 0.35f, context);
        return context;
    }
    const LeafLook& look = kLeafLooks[tile];
    context.look = &look;
    context.shape = LeafShapes()[tile];
    context.lamina = Srgb(look.lamina);
    context.margin = Srgb(look.margin);
    context.blotch = Srgb(look.blotch);
    StampVeins(MakeVeins(context.shape, 1.0f, 0x5E1A0000u + tile), 0.2f, context);
    Random random(0x5907u + tile);
    context.spots = ScatterMarks(context.shape, look.spots, 0.012f, 0.035f, random);
    context.drops = ScatterMarks(context.shape, look.drops, 0.008f, 0.03f, random);
    return context;
}

// A pad's upper side at (x, y), leaf units.
TexelValue LeafTexel(const TileContext& context, size_t index, float x, float y)
{
    const LeafLook& look = *context.look;
    const LeafShape& shape = context.shape;
    const u32 seed = 0x1EAFu * (context.tile + 1u);
    const float3 kYellow = Srgb(0.47f, 0.43f, 0.13f);
    const float3 kDry = Srgb(0.25f, 0.15f, 0.07f);
    const float3 kDryBorder = Srgb(0.17f, 0.1f, 0.05f);
    const float3 kSpotCore = Srgb(0.22f, 0.12f, 0.06f);
    const float3 kSpotRing = Srgb(0.38f, 0.17f, 0.09f);
    const float3 kHalo = Srgb(0.5f, 0.46f, 0.15f);

    const float r = std::sqrt(x * x + y * y);
    float a = std::atan2(y, x);
    a = a < 0.0f ? a + kTwoPi : a;
    const float edge = shape.Edge(std::clamp(a, shape.sinus, kTwoPi - shape.sinus));
    // How far the cleft's sides are (they meet at the centre), and the edges: the rim and the cleft's sides, which
    // carry the margin's colour (not the point where they meet).
    const float fromCleft = std::min(a - shape.sinus, kTwoPi - shape.sinus - a);
    const float toSides = fromCleft < 0.5f * kPi ? r * std::sin(fromCleft) : r;
    const float inside = std::min(toSides, edge - r);
    const float toMargin = std::min(edge - r, r > 0.05f && fromCleft < 0.5f * kPi ? toSides : 1.0f);
    const float line = context.line[index];
    const CellSample cells = Cells(x * 28.0f, y * 28.0f, seed + 7u);
    const float net = 1.0f - Smoothstep(0.0f, 0.1f, cells.second - cells.nearest);

    float3 c = context.lamina * (0.86f + 0.28f * Fbm(x * 2.2f, y * 2.2f, seed + 11u, 3));
    // Warmer patches, and lighter where the veins meet at the stalk.
    c = hlsl::lerp(c, c * float3(1.15f, 1.05f, 0.8f),
                   0.35f * Smoothstep(0.45f, 0.75f, Fbm(x * 1.3f + 5.0f, y * 1.3f, seed + 12u, 3)));
    c = hlsl::lerp(c, context.lamina * float3(1.4f, 1.35f, 1.0f), 0.55f * std::exp(-r * r / 0.005f));
    if (look.blotches > 0.0f)
    {
        const float m = Smoothstep(0.62f - 0.2f * look.blotches, 0.68f - 0.2f * look.blotches,
                                   Fbm(x * look.blotchScale, y * look.blotchScale, seed + 13u, 3));
        c = hlsl::lerp(c, context.blotch, 0.85f * m);
    }
    // The veins lighter and yellower, the net of finer veins between them fainter.
    c = hlsl::lerp(c, c * float3(1.5f, 1.45f, 1.05f), look.veins * line);
    c = c * (1.0f + 0.07f * net);
    // Older leaves yellow towards the rim, in patches, and dry from it: brown, a darker border, yellow ahead of it.
    const float rimward = Smoothstep(0.5f, 1.0f, r / edge);
    c = hlsl::lerp(c, kYellow,
                   look.age * 0.5f * rimward * Smoothstep(0.35f, 0.7f, Fbm(x * 2.5f, y * 2.5f, seed + 14u, 3)));
    float dry = 0.0f;
    if (look.age > 0.4f)
    {
        // Along the rim only (not the cleft's sides), ragged.
        const float reach = (look.age - 0.4f) * 0.35f * Smoothstep(0.45f, 0.75f, Noise(a * 2.5f, 0.5f, seed + 15u)) +
                            0.035f * (Fbm(x * 9.0f, y * 9.0f, seed + 16u, 3) - 0.5f) +
                            0.01f * (Fbm(x * 30.0f, y * 30.0f, seed + 19u, 2) - 0.5f);
        const float into = reach - (edge - r);
        dry = Smoothstep(-0.003f, 0.003f, into);
        c = hlsl::lerp(c, kYellow, 0.7f * Smoothstep(-0.03f, 0.0f, into) * (1.0f - dry));
        const float3 brown = hlsl::lerp(kDryBorder, kDry, Smoothstep(0.0f, 0.015f, into)) *
                             (0.75f + 0.5f * Fbm(x * 12.0f, y * 12.0f, seed + 20u, 3));
        c = hlsl::lerp(c, brown, dry);
    }
    float spot = 0.0f;
    for (const Mark& m : context.spots)
    {
        const float d =
            hlsl::length(float2(x, y) - m.at) / m.radius * (0.85f + 0.3f * Noise(x * 60.0f, y * 60.0f, seed + 17u));
        if (d < 1.8f)
        {
            const float core = Smoothstep(1.05f, 0.9f, d);
            c = hlsl::lerp(c, kHalo, 0.6f * Smoothstep(1.8f, 1.0f, d));
            c = hlsl::lerp(c, hlsl::lerp(kSpotCore, kSpotRing, Smoothstep(0.4f, 0.9f, d)), core);
            spot = std::max(spot, core);
        }
    }
    // Specks of dirt and algae on older leaves.
    if (look.age > 0.25f)
    {
        const CellSample specks = Cells(x * 40.0f, y * 40.0f, seed + 18u);
        const float speck = specks.id < 0.3f * look.age ? Smoothstep(0.12f, 0.05f, specks.nearest) : 0.0f;
        c = hlsl::lerp(c, c * float3(0.55f, 0.5f, 0.4f), 0.6f * speck);
    }
    c = hlsl::lerp(c, context.margin,
                   0.85f * Smoothstep(look.marginWidth, 0.3f * look.marginWidth, toMargin) * (1.0f - dry));
    // Drops: the leaf seen through water, darker; their surface glossy and domed.
    float drop = 0.0f;
    float dropHeight = 0.0f;
    for (const Mark& m : context.drops)
    {
        const float q = hlsl::length(float2(x, y) - m.at) / m.radius;
        if (q < 1.0f)
        {
            drop = std::max(drop, Smoothstep(1.0f, 0.85f, q));
            dropHeight = std::max(dropHeight, 0.6f * m.radius * std::sqrt(1.0f - q * q));
        }
    }
    c = hlsl::lerp(c, c * float3(0.7f, 0.78f, 0.7f), drop);

    TexelValue v;
    v.color = c;
    v.roughness = look.gloss * (0.85f + 0.3f * Fbm(x * 4.0f, y * 4.0f, seed + 21u, 3)) + 0.05f * line;
    v.roughness = std::lerp(v.roughness, 0.45f, spot);
    v.roughness = std::lerp(v.roughness, 0.42f, dry);
    v.roughness = std::lerp(v.roughness, 0.03f, drop);
    // Grooves along the veins, the blade bulging a little between the finer ones, a gentle swell over it, dry leaf
    // crinkled, drops.
    v.height = -context.depth[index] + 0.0004f * Smoothstep(0.0f, 0.3f, cells.second - cells.nearest) +
               0.004f * (Fbm(x * 1.6f, y * 1.6f, seed + 31u, 3) - 0.5f) +
               0.003f * dry * (Fbm(x * 25.0f, y * 25.0f, seed + 32u, 2) - 0.5f) + dropHeight;
    v.coverage = std::clamp(inside / kLeafTexel + 0.5f, 0.0f, 1.0f);
    return v;
}

// A pad's underside: red-purple, greener in patches, its veins pale raised ribs, matte. It covers the whole tile.
TexelValue UndersideTexel(const TileContext& context, size_t index, float x, float y)
{
    float3 c = Srgb(0.42f, 0.13f, 0.17f) * (0.82f + 0.36f * Fbm(x * 2.0f, y * 2.0f, 401u, 3));
    c = hlsl::lerp(c, Srgb(0.33f, 0.27f, 0.13f),
                   0.45f * Smoothstep(0.55f, 0.8f, Fbm(x * 1.4f + 3.0f, y * 1.4f, 402u, 3)));
    c = hlsl::lerp(c, Srgb(0.62f, 0.34f, 0.32f), 0.65f * context.line[index]);
    TexelValue v;
    v.color = c;
    v.roughness = 0.5f + 0.15f * (Fbm(x * 4.0f, y * 4.0f, 403u, 2) - 0.5f);
    v.height = context.depth[index] + 0.002f * (Fbm(x * 1.6f, y * 1.6f, 404u, 3) - 0.5f);
    return v;
}

// A petal at (a, b): across it and from its base to its tip, both in [0, 1]. Cream, yellow-green at the base, with
// fine veins along it; `blush`: pink towards the tip and the sides.
TexelValue PetalTexel(float a, float b, bool blush)
{
    float3 c = hlsl::lerp(Srgb(0.8f, 0.76f, 0.4f), Srgb(0.93f, 0.9f, 0.82f), Smoothstep(0.03f, 0.3f, b));
    const float x = 2.0f * a - 1.0f;
    if (blush)
    {
        c = hlsl::lerp(c, Srgb(0.94f, 0.6f, 0.68f), Smoothstep(0.4f, 1.0f, b) * (0.55f + 0.45f * std::abs(x)));
    }
    const float vein = std::pow(std::abs(std::cos(kPi * 6.5f * x)), 8.0f) * Smoothstep(0.98f, 0.6f, std::abs(x));
    c = c * (1.0f - 0.07f * vein) * (0.95f + 0.1f * Fbm(a * 6.0f, b * 2.0f, 501u, 3));
    TexelValue v;
    v.color = c;
    v.roughness = 0.42f + 0.08f * vein;
    v.height = -0.0008f * vein + 0.003f * (Fbm(a * 5.0f, b * 1.5f, 502u, 3) - 0.5f);
    return v;
}

// A sepal at (a, b), as a petal: green streaked darker along it, flecked purple-brown, pale at its edges; a bud's
// sepals part near its top, where the petals' white shows.
TexelValue SepalTexel(float a, float b, bool bud)
{
    const float x = 2.0f * a - 1.0f;
    const float streak =
        std::pow(std::abs(std::cos(kPi * 4.5f * x)), 10.0f) * (0.4f + 0.6f * Fbm(a * 3.0f, b * 6.0f, 601u, 2));
    float3 c = Srgb(0.3f, 0.39f, 0.16f) * (0.9f + 0.2f * Fbm(a * 4.0f, b * 3.0f, 602u, 3));
    c = hlsl::lerp(c, Srgb(0.15f, 0.2f, 0.07f), 0.6f * streak);
    const CellSample flecks = Cells(a * 14.0f, b * 30.0f, 603u);
    c = hlsl::lerp(c, Srgb(0.28f, 0.1f, 0.12f),
                   flecks.id < 0.35f ? 0.7f * Smoothstep(0.15f, 0.08f, flecks.nearest) : 0.0f);
    c = hlsl::lerp(c, Srgb(0.72f, 0.74f, 0.56f), Smoothstep(0.8f, 0.97f, std::abs(x)));
    if (bud)
    {
        c = hlsl::lerp(c, Srgb(0.92f, 0.82f, 0.82f), Smoothstep(0.6f, 0.85f, b) * Smoothstep(0.7f, 0.9f, std::abs(x)));
    }
    TexelValue v;
    v.color = c;
    v.roughness = 0.4f;
    v.height = -0.0006f * streak;
    return v;
}

// Stamens at (a, b): golden, orange at their base, brighter anthers at their tips, finely striped along.
TexelValue StamenTexel(float a, float b)
{
    float3 c = hlsl::lerp(Srgb(0.9f, 0.52f, 0.14f), Srgb(0.96f, 0.74f, 0.22f), Smoothstep(0.1f, 0.5f, b));
    c = hlsl::lerp(c, Srgb(0.98f, 0.84f, 0.35f), Smoothstep(0.7f, 0.85f, b));
    c = c * (0.9f + 0.1f * std::cos(kTwoPi * 8.0f * a));
    TexelValue v;
    v.color = c;
    v.roughness = 0.55f;
    return v;
}

// (s, t) of a tile in a blade's rect, as (a, b) in [0, 1].
float2 InRect(const Rect& rect, float s, float t)
{
    return float2(std::clamp((s - rect.s0) / (rect.s1 - rect.s0), 0.0f, 1.0f),
                  std::clamp((t - rect.t0) / (rect.t1 - rect.t0), 0.0f, 1.0f));
}

TexelValue TileTexel(const TileContext& context, u32 x, u32 y)
{
    const float s = (float(x) + 0.5f) / float(kTile);
    const float t = (float(y) + 0.5f) / float(kTile);
    const size_t index = size_t(y) * kTile + x;
    if (context.tile < kLeafVariants)
    {
        return LeafTexel(context, index, (s - 0.5f) / kLeafScale, (t - 0.5f) / kLeafScale);
    }
    if (context.tile == kUndersideTile)
    {
        return UndersideTexel(context, index, (s - 0.5f) / kLeafScale, (t - 0.5f) / kLeafScale);
    }
    if (context.tile == kPetalTile || context.tile == kBlushTile)
    {
        const float2 p = InRect(kPetalRect, s, t);
        return PetalTexel(p.x, p.y, context.tile == kBlushTile);
    }
    if (s >= 0.5f)
    {
        const float2 p = InRect(kStamenRect, s, t);
        return StamenTexel(p.x, p.y);
    }
    const bool bud = t >= 0.5f;
    const float2 p = InRect(bud ? kBudRect : kSepalRect, s, t);
    return SepalTexel(p.x, p.y, bud);
}

// The atlas, tile by tile (each tile's rows in parallel): its texels, the mean of what its surface covers filling
// the rest (what coarser levels of detail blend in from beyond a pad's rim), the normals from the heights' slopes.
MaterialTextures MakeLilyTextures()
{
    MaterialTextures atlas;
    atlas.name = "LilyPads";
    atlas.width = kAtlas;
    atlas.height = kAtlas;
    atlas.color.resize(size_t(kAtlas) * kAtlas);
    atlas.surface.resize(size_t(kAtlas) * kAtlas);
    std::vector<TexelValue> values(size_t(kTile) * kTile);
    for (u32 tile = 0; tile < kTiles * kTiles; ++tile)
    {
        const TileContext context = MakeTileContext(tile);
        ParallelFor(int(kTile),
                    [&](int y)
                    {
                        for (u32 x = 0; x < kTile; ++x)
                        {
                            values[size_t(y) * kTile + x] = TileTexel(context, x, u32(y));
                        }
                    });
        float3 meanColor(0.0f);
        float meanRoughness = 0.0f;
        float covered = 0.0f;
        for (const TexelValue& v : values)
        {
            meanColor += v.color * v.coverage;
            meanRoughness += v.roughness * v.coverage;
            covered += v.coverage;
        }
        meanColor = meanColor / std::max(covered, 1.0f);
        meanRoughness /= std::max(covered, 1.0f);
        const u32 column = tile % kTiles;
        const u32 row = tile / kTiles;
        ParallelFor(int(kTile),
                    [&](int y)
                    {
                        auto height = [&](int hx, int hy)
                        {
                            hx = std::clamp(hx, 0, int(kTile) - 1);
                            hy = std::clamp(hy, 0, int(kTile) - 1);
                            return values[size_t(hy) * kTile + size_t(hx)].height;
                        };
                        for (u32 x = 0; x < kTile; ++x)
                        {
                            const TexelValue& v = values[size_t(y) * kTile + x];
                            const float du = (height(int(x) + 1, y) - height(int(x) - 1, y)) / (2.0f * context.unit);
                            const float dv = (height(int(x), y + 1) - height(int(x), y - 1)) / (2.0f * context.unit);
                            const float3 n = hlsl::normalize(hlsl::lerp(
                                float3(0.0f, 0.0f, 1.0f), hlsl::normalize(float3(-du, -dv, 1.0f)), v.coverage));
                            const float3 color = hlsl::lerp(meanColor, v.color, v.coverage);
                            const float roughness = std::lerp(meanRoughness, v.roughness, v.coverage);
                            const size_t at = (size_t(row) * kTile + size_t(y)) * kAtlas + size_t(column) * kTile + x;
                            atlas.color[at] = Pack(EncodeSrgb(color.x), EncodeSrgb(color.y), EncodeSrgb(color.z), 1.0f);
                            atlas.surface[at] = Pack(n.x * 0.5f + 0.5f, n.y * 0.5f + 0.5f, roughness, 0.0f);
                        }
                    });
    }
    return atlas;
}

// --- meshes ----------------------------------------------------------------------------------------------

// Smooth normals for the vertices from `firstVertex` on, from the triangles from `firstIndex` on (by their areas).
void SmoothNormals(Mesh& mesh, u32 firstVertex, size_t firstIndex)
{
    std::vector<float3> sums(mesh.vertices.size() - firstVertex, float3(0.0f));
    for (size_t i = firstIndex; i + 2 < mesh.indices.size(); i += 3)
    {
        const u32 a = mesh.indices[i];
        const u32 b = mesh.indices[i + 1];
        const u32 c = mesh.indices[i + 2];
        const float3 n = hlsl::cross(mesh.vertices[b].position - mesh.vertices[a].position,
                                     mesh.vertices[c].position - mesh.vertices[a].position);
        sums[a - firstVertex] += n;
        sums[b - firstVertex] += n;
        sums[c - firstVertex] += n;
    }
    for (size_t i = 0; i < sums.size(); ++i)
    {
        const float length = hlsl::length(sums[i]);
        if (length > 1e-20f)
        {
            mesh.vertices[firstVertex + i].normal = sums[i] / length;
        }
    }
}

// How a pad lies: where, its variant (tile and outline), how its surface swells and its rim turns up.
struct PadPlan
{
    float x = 0.0f;
    float z = 0.0f;
    float radius = 0.2f;
    float y = 0.0f;      // its base's height
    float facing = 0.0f; // where its cleft points, radians about +y
    bool mirror = false;
    u32 variant = 0;
    float wave = 0.0f; // a gentle wave of its rim (leaf units, upwards)
    float wavePhase = 0.0f;
    float curl = 0.0f; // how far its rim turns up (leaf units; 0: flat), where and over how much of it
    float curlAt = 0.0f;
    float curlWidth = kPi; // half of the turned-up part, radians (pi: all round)
};

// A pad: its upper side over rings out to its outline (finer towards the rim, where it may turn up and roll in a
// little), textured by its variant's tile in leaf coordinates; under a rim that turns up, its underside, 1.5 mm
// below, textured by the underside's tile.
void AppendPad(Mesh& mesh, const PadPlan& pad, const LeafShape& shape)
{
    constexpr u32 kSegments = 72;
    constexpr std::array<float, 9> kRings = {0.06f, 0.18f, 0.34f, 0.5f, 0.65f, 0.78f, 0.88f, 0.95f, 1.0f};
    const float3 up(0.0f, 1.0f, 0.0f);
    const float cosine = std::cos(pad.facing);
    const float sine = std::sin(pad.facing);
    auto place = [&](float px, float pz, float h)
    {
        const float mz = pad.mirror ? -pz : pz;
        return float3(pad.x + pad.radius * (cosine * px - sine * mz), pad.y + pad.radius * h,
                      pad.z + pad.radius * (sine * px + cosine * mz));
    };
    auto leafUv = [](u32 tile, float lx, float lz)
    { return AtlasUv(tile, 0.5f + kLeafScale * lx, 0.5f + kLeafScale * lz); };
    const u32 first = u32(mesh.vertices.size());
    const size_t firstIndex = mesh.indices.size();
    std::vector<float2> leaf; // every vertex's leaf coordinates, for the underside's
    leaf.push_back(float2(0.0f, 0.0f));
    const float2 centreUv = leafUv(pad.variant, 0.0f, 0.0f);
    mesh.vertices.push_back({place(0.0f, 0.0f, 0.0f), centreUv.x, up, centreUv.y});
    for (const float f : kRings)
    {
        for (u32 j = 0; j <= kSegments; ++j)
        {
            const float a = shape.sinus + (kTwoPi - 2.0f * shape.sinus) * float(j) / float(kSegments);
            const float r = f * shape.Edge(a);
            const float lx = r * std::cos(a);
            const float lz = r * std::sin(a);
            const float wave = pad.wave * f * f * f * (0.5f + 0.5f * std::sin(4.0f * a + pad.wavePhase));
            float sector = 1.0f;
            if (pad.curlWidth < kPi)
            {
                float d = std::abs(a - pad.curlAt);
                d = std::min(d, kTwoPi - d);
                sector = Smoothstep(pad.curlWidth, 0.5f * pad.curlWidth, d);
            }
            const float curl = pad.curl * sector * std::pow(std::max(0.0f, (f - 0.62f) / 0.38f), 2.2f);
            const float pulled = std::max(r - 0.45f * curl, 0.0f) / std::max(r, 1e-6f);
            const float2 uv = leafUv(pad.variant, lx, lz);
            leaf.push_back(float2(lx, lz));
            mesh.vertices.push_back({place(lx * pulled, lz * pulled, wave + curl), uv.x, up, uv.y});
        }
    }
    // Counter-clockwise seen from above (cross(b - a, c - a) along +y), mirrored pads' the other way round.
    auto triangle = [&](u32 a, u32 b, u32 c)
    {
        if (pad.mirror)
        {
            std::swap(b, c);
        }
        mesh.indices.insert(mesh.indices.end(), {a, b, c});
    };
    auto vertex = [&](u32 ring, u32 j) { return first + 1u + ring * (kSegments + 1u) + j; };
    for (u32 j = 0; j < kSegments; ++j)
    {
        triangle(first, vertex(0, j + 1u), vertex(0, j));
    }
    for (u32 ring = 0; ring + 1 < kRings.size(); ++ring)
    {
        for (u32 j = 0; j < kSegments; ++j)
        {
            triangle(vertex(ring, j), vertex(ring, j + 1u), vertex(ring + 1u, j));
            triangle(vertex(ring + 1u, j), vertex(ring, j + 1u), vertex(ring + 1u, j + 1u));
        }
    }
    SmoothNormals(mesh, first, firstIndex);
    if (pad.curl <= 0.0f)
    {
        return;
    }
    const u32 under = u32(mesh.vertices.size());
    const size_t topIndices = mesh.indices.size();
    for (u32 i = 0; i < u32(leaf.size()); ++i)
    {
        const gpu::Vertex top = mesh.vertices[first + i];
        const float2 uv = leafUv(kUndersideTile, leaf[i].x, leaf[i].y);
        mesh.vertices.push_back({top.position - top.normal * 0.0015f, uv.x, -top.normal, uv.y});
    }
    for (size_t i = firstIndex; i < topIndices; i += 3)
    {
        mesh.indices.insert(mesh.indices.end(),
                            {under + (mesh.indices[i] - first), under + (mesh.indices[i + 2] - first),
                             under + (mesh.indices[i + 1] - first)});
    }
}

// How wide a petal is along it (of its widest): half at its base, widest near 0.4, pointed.
float BladeProfile(float b)
{
    return std::pow(std::sin(kPi * (0.12f + 0.88f * b)), 0.7f);
}

// A blade of a flower (a petal, sepal or stamen): pointed, `length` long and `width` wide at its widest, rising
// `rise` above the horizontal at its base and `arch` more by its tip, its sides raised towards the flower's axis by
// `cup` of its width; `sections` along it, then the tip, and `across` vertices across.
struct Blade
{
    float length, width, rise, arch, cup;
    u32 sections, across;
};

// Appends a blade from `base` along `out` (horizontal, away from the flower's axis), textured by `rect` of `tile`
// (across it along s, from its base along t). Its faces look towards the axis.
void AppendBlade(Mesh& mesh, float3 base, float3 out, const Blade& blade, u32 tile, const Rect& rect)
{
    const float3 up(0.0f, 1.0f, 0.0f);
    const float3 side = hlsl::normalize(hlsl::cross(up, out));
    const u32 first = u32(mesh.vertices.size());
    const size_t firstIndex = mesh.indices.size();
    float3 spine = base;
    for (u32 i = 0; i <= blade.sections; ++i)
    {
        const float b = float(i) / float(blade.sections);
        if (i > 0)
        {
            const float b0 = float(i - 1u) / float(blade.sections);
            const float mid = blade.rise + blade.arch * 0.5f * (b0 + b);
            spine += (out * std::cos(mid) + up * std::sin(mid)) * ((b - b0) * blade.length);
        }
        const float angle = blade.rise + blade.arch * b;
        const float3 inward = up * std::cos(angle) - out * std::sin(angle);
        const float t = rect.t0 + (rect.t1 - rect.t0) * b;
        if (i == blade.sections)
        {
            const float2 uv = AtlasUv(tile, 0.5f * (rect.s0 + rect.s1), t);
            mesh.vertices.push_back({spine, uv.x, inward, uv.y});
            break;
        }
        const float half = 0.5f * blade.width * BladeProfile(b);
        for (u32 k = 0; k < blade.across; ++k)
        {
            const float a = float(k) / float(blade.across - 1u);
            const float x = 2.0f * a - 1.0f;
            const float3 p = spine + side * (x * half) + inward * (2.0f * blade.cup * half * x * x);
            const float2 uv = AtlasUv(tile, rect.s0 + (rect.s1 - rect.s0) * a, t);
            mesh.vertices.push_back({p, uv.x, inward, uv.y});
        }
    }
    auto vertex = [&](u32 i, u32 k) { return first + i * blade.across + k; };
    const u32 tip = first + blade.sections * blade.across;
    for (u32 i = 0; i + 1u < blade.sections; ++i)
    {
        for (u32 k = 0; k + 1u < blade.across; ++k)
        {
            mesh.indices.insert(mesh.indices.end(), {vertex(i, k), vertex(i + 1u, k), vertex(i, k + 1u),
                                                     vertex(i, k + 1u), vertex(i + 1u, k), vertex(i + 1u, k + 1u)});
        }
    }
    for (u32 k = 0; k + 1u < blade.across; ++k)
    {
        mesh.indices.insert(mesh.indices.end(),
                            {vertex(blade.sections - 1u, k), tip, vertex(blade.sections - 1u, k + 1u)});
    }
    SmoothNormals(mesh, first, firstIndex);
}

float3 Outward(float a)
{
    return float3(std::cos(a), 0.0f, std::sin(a));
}

// A water lily's flower, cupped as the demo's: four green sepals nearly flat beneath it, four whorls of pointed
// petals (8, 8, 7, 6), each inner one shorter and steeper, and a crown of golden stamens round the stigma's disc.
// `size`: the outer petals' length; `blush`: petals blushing pink.
void AppendFlower(Mesh& mesh, float3 centre, float size, bool blush, Random& random)
{
    const float3 up(0.0f, 1.0f, 0.0f);
    const float turn = random.Range(0.0f, kTwoPi);
    for (u32 k = 0; k < 4; ++k)
    {
        const float a = turn + 0.25f + float(k) * 0.5f * kPi;
        const Blade sepal{0.92f * size, 0.3f * size, 0.1f, 0.35f, 0.12f, 6, 5};
        AppendBlade(mesh, centre + Outward(a) * (0.15f * size) - up * 0.006f, Outward(a), sepal, kSepalTile,
                    kSepalRect);
    }
    struct Whorl
    {
        u32 count;
        float length, rise, arch, cup, radius, lift;
    };
    // From the receptacle's rim inwards, round the stamens.
    constexpr std::array<Whorl, 4> kWhorls = {{{8, 1.0f, 0.3f, 0.55f, 0.16f, 0.14f, 0.0f},
                                               {8, 0.9f, 0.62f, 0.5f, 0.2f, 0.13f, 0.003f},
                                               {7, 0.78f, 0.95f, 0.4f, 0.24f, 0.12f, 0.006f},
                                               {6, 0.64f, 1.2f, 0.3f, 0.26f, 0.11f, 0.009f}}};
    const u32 petalTile = blush ? kBlushTile : kPetalTile;
    for (u32 w = 0; w < kWhorls.size(); ++w)
    {
        const Whorl& whorl = kWhorls[w];
        for (u32 k = 0; k < whorl.count; ++k)
        {
            const float jitter = random.Range(-0.12f, 0.12f);
            const float stretch = random.Range(0.92f, 1.06f);
            const float tilt = random.Range(-0.08f, 0.08f);
            const float a = turn + (float(k) + 0.5f * float(w % 2u)) * kTwoPi / float(whorl.count) + jitter;
            const float length = whorl.length * size * stretch;
            const Blade petal{length, 0.36f * length, whorl.rise + tilt, whorl.arch, whorl.cup, 7, 5};
            AppendBlade(mesh, centre + Outward(a) * (whorl.radius * size) + up * whorl.lift, Outward(a), petal,
                        petalTile, kPetalRect);
        }
    }
    for (u32 ring = 0; ring < 2; ++ring)
    {
        const u32 count = ring == 0 ? 24u : 16u;
        for (u32 k = 0; k < count; ++k)
        {
            const float lean = random.Range(-0.1f, 0.1f);
            const float a = turn + (float(k) + 0.5f * float(ring)) * kTwoPi / float(count);
            const float length = (ring == 0 ? 0.16f : 0.11f) * size;
            const Blade stamen{length, 0.03f * size, 1.25f + 0.2f * float(ring) + lean, 0.55f, 0.0f, 3, 2};
            AppendBlade(mesh, centre + Outward(a) * ((ring == 0 ? 0.09f : 0.06f) * size) + up * 0.006f, Outward(a),
                        stamen, kSepalTile, kStamenRect);
        }
    }
    // The stigma's disc, a little hollow.
    constexpr u32 kSides = 12;
    const u32 first = u32(mesh.vertices.size());
    const float3 disc = centre + up * 0.012f;
    const float2 centreUv = AtlasUv(kSepalTile, 0.75f, 0.2f);
    mesh.vertices.push_back({disc - up * 0.004f, centreUv.x, up, centreUv.y});
    for (u32 k = 0; k < kSides; ++k)
    {
        const float a = turn + float(k) * kTwoPi / float(kSides);
        const float2 uv = AtlasUv(kSepalTile, 0.75f + 0.2f * std::cos(a), 0.4f + 0.3f * std::sin(a));
        mesh.vertices.push_back({disc + Outward(a) * (0.07f * size), uv.x, up, uv.y});
    }
    for (u32 k = 0; k < kSides; ++k)
    {
        mesh.indices.insert(mesh.indices.end(), {first, first + 1u + (k + 1u) % kSides, first + 1u + k});
    }
}

// A bud: four green sepals closed round a pointed ovoid `length` long, rising from the water and leaning a little;
// where they part near its top, the petals' white shows.
void AppendBud(Mesh& mesh, float3 base, float length, Random& random)
{
    const float lean = random.Range(0.0f, 0.45f);
    const float leanAt = random.Range(0.0f, kTwoPi);
    const float turn = random.Range(0.0f, kTwoPi);
    const float3 axis(std::sin(lean) * std::cos(leanAt), std::cos(lean), std::sin(lean) * std::sin(leanAt));
    const float3 e1 = hlsl::normalize(hlsl::cross(axis, float3(0.0f, 0.0f, 1.0f)));
    const float3 e2 = hlsl::cross(axis, e1);
    constexpr std::array<float, 8> kRings = {0.0f, 0.1f, 0.22f, 0.36f, 0.5f, 0.64f, 0.78f, 0.9f}; // then the tip
    constexpr u32 kAcross = 5;
    for (u32 q = 0; q < 4; ++q)
    {
        const u32 first = u32(mesh.vertices.size());
        const size_t firstIndex = mesh.indices.size();
        for (const float t : kRings)
        {
            const float radius =
                0.15f * length * std::pow(std::sin(kPi * std::pow(t, 0.75f)), 0.8f) + 0.012f * length * (1.0f - t);
            for (u32 k = 0; k < kAcross; ++k)
            {
                const float across = float(k) / float(kAcross - 1u);
                const float phi = turn + (float(q) + across) * 0.5f * kPi;
                const float bulge = 1.0f + 0.05f * std::sin(kPi * across);
                const float3 p =
                    base + axis * (t * length) + (e1 * std::cos(phi) + e2 * std::sin(phi)) * (radius * bulge);
                const float2 uv = AtlasUv(kSepalTile, kBudRect.s0 + (kBudRect.s1 - kBudRect.s0) * across,
                                          kBudRect.t0 + (kBudRect.t1 - kBudRect.t0) * t);
                mesh.vertices.push_back({p, uv.x, axis, uv.y});
            }
        }
        const float2 tipUv = AtlasUv(kSepalTile, 0.5f * (kBudRect.s0 + kBudRect.s1), kBudRect.t1);
        mesh.vertices.push_back({base + axis * length, tipUv.x, axis, tipUv.y});
        // Faces outwards.
        auto vertex = [&](u32 i, u32 k) { return first + i * kAcross + k; };
        const u32 rings = u32(kRings.size());
        const u32 tip = first + rings * kAcross;
        for (u32 i = 0; i + 1u < rings; ++i)
        {
            for (u32 k = 0; k + 1u < kAcross; ++k)
            {
                mesh.indices.insert(mesh.indices.end(), {vertex(i, k), vertex(i, k + 1u), vertex(i + 1u, k),
                                                         vertex(i + 1u, k), vertex(i, k + 1u), vertex(i + 1u, k + 1u)});
            }
        }
        for (u32 k = 0; k + 1u < kAcross; ++k)
        {
            mesh.indices.insert(mesh.indices.end(), {vertex(rings - 1u, k), vertex(rings - 1u, k + 1u), tip});
        }
        SmoothNormals(mesh, first, firstIndex);
    }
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
    return AddMaterial(scene, material);
}

// The material every pond's lilies share, with the atlas: made by a scene's first pond.
u32 LilyMaterial(SceneDesc& scene)
{
    constexpr std::string_view kName = "LilyPads";
    u32 set = 0;
    while (set < u32(scene.textureSets.size()) && scene.textureSets[set].name != kName)
    {
        ++set;
    }
    if (set == u32(scene.textureSets.size()))
    {
        scene.textureSets.push_back(MakeLilyTextures());
    }
    Material m;
    m.name = std::string(kName);
    m.baseColor = float3(1.0f);
    m.roughness = 1.0f; // the textures' as they are
    m.textures = set;
    return FindOrAddMaterial(scene, m);
}

// --- templates made in Blender (tools/blender/lilies) ----------------------------------------------------

// The templates' instances in a model of them (LoadLilyModels), by kind: each template is a mesh of the file, whose
// primitives (one per material) import as meshes and instances named "<template>.<primitive>".
struct LilyKinds
{
    using Parts = std::vector<u32>; // instances of the model
    std::vector<Parts> pads, curled, buds, white, pink;

    bool Complete() const
    {
        return !pads.empty() && !curled.empty() && !buds.empty() && !white.empty() && !pink.empty();
    }
};

LilyKinds SortLilyKinds(const SceneDesc& models)
{
    std::map<std::string, LilyKinds::Parts> byName; // ordered: the same order on every platform
    for (u32 i = 0; i < u32(models.instances.size()); ++i)
    {
        const std::string& name = models.instances[i].name;
        byName[name.substr(0, name.rfind('.'))].push_back(i);
    }
    LilyKinds kinds;
    for (auto& [name, parts] : byName)
    {
        if (name.starts_with("LilyPadCurled_"))
        {
            kinds.curled.push_back(std::move(parts));
        }
        else if (name.starts_with("LilyPad_"))
        {
            kinds.pads.push_back(std::move(parts));
        }
        else if (name.starts_with("LilyBud_"))
        {
            kinds.buds.push_back(std::move(parts));
        }
        else if (name.starts_with("WaterLily_White"))
        {
            kinds.white.push_back(std::move(parts));
        }
        else if (name.starts_with("WaterLily_Pink"))
        {
            kinds.pink.push_back(std::move(parts));
        }
    }
    return kinds;
}

// A template in the scene being built: its parts' meshes and materials, where the file placed them, and how far
// below its origin it reaches (in its own units).
struct LilyTemplate
{
    struct Part
    {
        u32 mesh = 0;
        u32 material = 0;
        float transform[3][4] = {};
    };
    std::vector<Part> parts;
    float lowest = 0.0f;
};

struct LilyTemplates
{
    std::vector<LilyTemplate> pads, curled, buds, white, pink;
};

// The templates, with what they use of `models` copied into `scene` (meshes, materials and their texture sets) by
// the scene's first pond: the others find them by name.
LilyTemplates AdoptLilyTemplates(SceneDesc& scene, const SceneDesc& models, const LilyKinds& kinds)
{
    std::vector<std::optional<u32>> meshes(models.meshes.size());
    std::vector<std::optional<u32>> materials(models.materials.size());
    auto mesh = [&](u32 m)
    {
        if (!meshes[m])
        {
            const auto found = std::ranges::find(scene.meshes, models.meshes[m].name, &Mesh::name);
            meshes[m] =
                found != scene.meshes.end() ? u32(found - scene.meshes.begin()) : AddMesh(scene, models.meshes[m]);
        }
        return *meshes[m];
    };
    auto material = [&](u32 m)
    {
        if (!materials[m])
        {
            const auto found = std::ranges::find(scene.materials, models.materials[m].name, &Material::name);
            if (found != scene.materials.end())
            {
                materials[m] = u32(found - scene.materials.begin());
            }
            else
            {
                Material copy = models.materials[m];
                if (copy.textures != kNoTextures)
                {
                    scene.textureSets.push_back(models.textureSets[copy.textures]);
                    copy.textures = u32(scene.textureSets.size() - 1);
                }
                materials[m] = AddMaterial(scene, copy);
            }
        }
        return *materials[m];
    };
    auto adopt = [&](const LilyKinds::Parts& parts)
    {
        LilyTemplate t;
        t.lowest = 1e30f;
        for (const u32 i : parts)
        {
            const Instance& in = models.instances[i];
            LilyTemplate::Part& part = t.parts.emplace_back();
            part.mesh = mesh(in.mesh);
            part.material = material(in.material);
            std::copy(&in.transform[0][0], &in.transform[0][0] + 12, &part.transform[0][0]);
            for (const gpu::Vertex& v : models.meshes[in.mesh].vertices)
            {
                t.lowest = std::min(t.lowest, TransformPoint(in.transform, v.position).y);
            }
        }
        return t;
    };
    LilyTemplates out;
    for (const auto& [from, to] :
         {std::pair(&kinds.pads, &out.pads), std::pair(&kinds.curled, &out.curled), std::pair(&kinds.buds, &out.buds),
          std::pair(&kinds.white, &out.white), std::pair(&kinds.pink, &out.pink)})
    {
        for (const LilyKinds::Parts& parts : *from)
        {
            to->push_back(adopt(parts));
        }
    }
    return out;
}

// Where a template goes: its +x turned about +y towards (cos yaw, 0, sin yaw) (the pads' facing), then its +y
// tilted by `lean` towards (cos leanAt, 0, sin leanAt), scaled by `scale` and moved to `at`.
void PlaceLily(float3 at, float yaw, float scale, float lean, float leanAt, float out[3][4])
{
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    const float turn[3][3] = {{c, 0.0f, -s}, {0.0f, 1.0f, 0.0f}, {s, 0.0f, c}};
    // Rodrigues' rotation about the horizontal axis k across the lean: cos I + sin [k]x + (1 - cos) k k^T.
    const float k[3] = {std::sin(leanAt), 0.0f, -std::cos(leanAt)};
    const float cl = std::cos(lean);
    const float sl = std::sin(lean);
    const float cross[3][3] = {{0.0f, -k[2], k[1]}, {k[2], 0.0f, -k[0]}, {-k[1], k[0], 0.0f}};
    float tilt[3][3];
    for (int r = 0; r < 3; ++r)
    {
        for (int col = 0; col < 3; ++col)
        {
            tilt[r][col] = (r == col ? cl : 0.0f) + sl * cross[r][col] + (1.0f - cl) * k[r] * k[col];
        }
    }
    for (int r = 0; r < 3; ++r)
    {
        for (int col = 0; col < 3; ++col)
        {
            out[r][col] = scale * (tilt[r][0] * turn[0][col] + tilt[r][1] * turn[1][col] + tilt[r][2] * turn[2][col]);
        }
    }
    out[0][3] = at.x;
    out[1][3] = at.y;
    out[2][3] = at.z;
}

// An instance of each of the template's parts, placed by `placement` after the file's own transform.
void AddLilyTemplate(SceneDesc& scene, const LilyTemplate& t, const float placement[3][4])
{
    for (const LilyTemplate::Part& part : t.parts)
    {
        const std::string name = scene.meshes[part.mesh].name;
        Instance& in = AddInstance(scene, name, part.mesh, part.material);
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 4; ++c)
            {
                in.transform[r][c] = placement[r][0] * part.transform[0][c] + placement[r][1] * part.transform[1][c] +
                                     placement[r][2] * part.transform[2][c] + (c == 3 ? placement[r][3] : 0.0f);
            }
        }
    }
}

} // namespace

std::optional<SceneDesc> LoadLilyModels(std::string* error)
{
    const std::filesystem::path file = SceneAssetsDirectory() / "lilies" / "lilies.glb";
    std::error_code missing;
    if (!std::filesystem::exists(file, missing))
    {
        if (error)
        {
            *error = std::format("{} is not built (python3 tools/air.py fetch-scenes lilies)", file.string());
        }
        return std::nullopt;
    }
    SceneDesc models;
    ImportOptions options;
    options.maxTextureSize = 1024;
    if (!ImportModel(models, file, options, error))
    {
        return std::nullopt;
    }
    if (!SortLilyKinds(models).Complete())
    {
        if (error)
        {
            *error = std::format("{} lacks some of the templates (pads, curled pads, white and pink flowers, buds): "
                                 "build it again (python3 tools/air.py fetch-scenes lilies)",
                                 file.string());
        }
        return std::nullopt;
    }
    return models;
}

u32 AddLilyPads(SceneDesc& scene, const std::array<float3, 4>& water, u64 seed, const SceneDesc* models)
{
    const LilyPond pond = MakeLilyPond(scene, water);
    Random placement(seed);
    const std::vector<LilyPad> pads = ScatterLilyPads(pond, placement);
    if (pads.empty())
    {
        return 0;
    }
    // The pads' looks, flowers and buds from a stream of their own: the placement stays as it is.
    Random shapes(seed ^ 0x9e3779b97f4a7c15ull);
    // A flower by about one pad in five and a bud by one in ten, on open water beside it: its heart clear of the pads,
    // which may lie under its outer petals.
    struct Bloom
    {
        float x, z, size, reach;
        bool bud;
    };
    std::vector<Bloom> blooms;
    for (const LilyPad& pad : pads)
    {
        const float roll = shapes.Next();
        const float scale = shapes.Next();
        if (roll >= 0.22f + 0.1f)
        {
            continue;
        }
        const bool bud = roll >= 0.22f;
        const float size = bud ? 0.07f + 0.04f * scale : 0.1f + 0.04f * scale;
        const float reach = bud ? 0.04f : 1.05f * size; // the sepals' tips
        // Round the pad until it fits, four tries.
        for (u32 attempt = 0; attempt < 4; ++attempt)
        {
            const float a = shapes.Range(0.0f, kTwoPi);
            const float x = pad.x + (pad.radius + 0.25f * reach + 0.02f) * std::cos(a);
            const float z = pad.z + (pad.radius + 0.25f * reach + 0.02f) * std::sin(a);
            auto apart = [&](float px, float pz, float distance)
            { return (x - px) * (x - px) + (z - pz) * (z - pz) >= distance * distance; };
            if (pond.Open(x, z, reach) &&
                std::ranges::all_of(pads,
                                    [&](const LilyPad& p) { return apart(p.x, p.z, p.radius + 0.15f * reach); }) &&
                std::ranges::all_of(blooms, [&](const Bloom& b) { return apart(b.x, b.z, b.reach + reach); }))
            {
                blooms.push_back({x, z, size, reach, bud});
                break;
            }
        }
    }
    std::optional<LilyTemplates> templates;
    if (models)
    {
        const LilyKinds kinds = SortLilyKinds(*models);
        if (kinds.Complete())
        {
            templates = AdoptLilyTemplates(scene, *models, kinds);
        }
    }
    Mesh mesh;
    float where[3][4];
    for (const LilyPad& pad : pads)
    {
        PadPlan plan;
        plan.x = pad.x;
        plan.z = pad.z;
        plan.radius = pad.radius;
        const u32 variant = shapes.NextU32();
        plan.variant = variant % kLeafVariants;
        plan.mirror = (shapes.NextU32() & 1u) != 0u;
        plan.facing = shapes.Range(0.0f, kTwoPi);
        // A few millimetres apart in height: rims that touch never share a plane.
        plan.y = pond.level + shapes.Range(0.006f, 0.009f);
        plan.wave = shapes.Range(0.0f, 0.02f);
        plan.wavePhase = shapes.Range(0.0f, kTwoPi);
        const float curlRoll = shapes.Next();
        const float curl = shapes.Range(0.04f, 0.16f);
        const float curlAt = shapes.Range(0.0f, kTwoPi);
        const float curlWidth = shapes.Range(0.6f, 1.6f);
        const float allRound = shapes.Next();
        // Crowded pads turn their rims up, here and there or all round, showing their red undersides; not under a
        // flower's petals.
        const bool underBloom =
            std::ranges::any_of(blooms,
                                [&](const Bloom& b)
                                {
                                    const float d = pad.radius + b.reach + 0.05f;
                                    return (b.x - pad.x) * (b.x - pad.x) + (b.z - pad.z) * (b.z - pad.z) < d * d;
                                });
        if (curlRoll < 0.3f && !underBloom)
        {
            plan.curl = curl;
            plan.curlAt = curlAt;
            plan.curlWidth = allRound < 0.25f ? kPi : curlWidth;
        }
        if (templates)
        {
            // A template of the kind; its lowest point 1 - 4 mm above the water (the plan's few millimetres apart).
            const std::vector<LilyTemplate>& kind = plan.curl > 0.0f ? templates->curled : templates->pads;
            const LilyTemplate& t = kind[variant % kind.size()];
            PlaceLily(float3(pad.x, plan.y - 0.005f - t.lowest * pad.radius, pad.z), plan.facing, pad.radius, 0.0f,
                      0.0f, where);
            AddLilyTemplate(scene, t, where);
            continue;
        }
        AppendPad(mesh, plan, LeafShapes()[plan.variant]);
    }
    for (const Bloom& b : blooms)
    {
        if (b.bud)
        {
            if (templates)
            {
                const float lean = shapes.Range(0.0f, 0.45f);
                const float leanAt = shapes.Range(0.0f, kTwoPi);
                const float turn = shapes.Range(0.0f, kTwoPi);
                const LilyTemplate& t = templates->buds[shapes.NextU32() % templates->buds.size()];
                PlaceLily(float3(b.x, pond.level - 0.005f, b.z), turn, b.size, lean, leanAt, where);
                AddLilyTemplate(scene, t, where);
                continue;
            }
            AppendBud(mesh, float3(b.x, pond.level - 0.005f, b.z), b.size, shapes); // its stalk under water
        }
        else
        {
            const bool blush = shapes.Next() < 0.35f;
            if (templates)
            {
                // On the water: its sepals' lowest point a millimetre above it.
                const float turn = shapes.Range(0.0f, kTwoPi);
                const std::vector<LilyTemplate>& kind = blush ? templates->pink : templates->white;
                const LilyTemplate& t = kind[shapes.NextU32() % kind.size()];
                PlaceLily(float3(b.x, pond.level + 0.001f - t.lowest * b.size, b.z), turn, b.size, 0.0f, 0.0f, where);
                AddLilyTemplate(scene, t, where);
                continue;
            }
            AppendFlower(mesh, float3(b.x, pond.level + 0.016f, b.z), b.size, blush, shapes);
        }
    }
    if (templates)
    {
        return u32(pads.size());
    }
    const u32 material = LilyMaterial(scene);
    // The name apart from the mesh: the call's arguments may move the mesh before they copy its name.
    const std::string name = std::format("LilyPads{}", scene.meshes.size());
    mesh.name = name;
    AddInstance(scene, name, AddMesh(scene, std::move(mesh)), material);
    return u32(pads.size());
}

} // namespace air::scenes
