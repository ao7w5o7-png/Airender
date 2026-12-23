// The procedural world of props (World.h, MakePropWorld; docs/architecture.md §8.29): villages of half-timbered
// houses round paved squares, ruins of colonnades and walls, rings of standing stones, fields of boulders, towers,
// windmills and crags on a meadow, made cell by cell by a WorldCellSource. Every mesh is procedural and clustered (its
// parts are closed solids of one material each, so that no level of detail opens a crack between them), every
// placement a hash of the cell: the same world on every machine, with no downloads.
//
// The levels: 0 (256 m cells, loaded within 500 m) the small things (crates, barrels, carts, fences, hay, logs,
// stones), 1 (512 m, 1.6 km) the sites (a village, ruins or a stone circle) and the boulder fields, 2 (1 km, 5 km)
// the landmarks (towers, windmills, crags). A site's small things go to the level-0 cells they stand in: every cell
// computes the sites and landmarks it needs from their hashes, so a cell is made alone, on any thread.

#include "air/scenes/PropWorld.h"
#include "air/core/Log.h"
#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/SceneFiles.h"
#include "air/renderer/World.h"
#include "air/renderer/detail/ParallelFor.h"
#include "air/renderer/detail/SceneBuilders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <map>
#include <numbers>
#include <unordered_map>

namespace air::scenes
{

using namespace renderer;
using namespace renderer::detail;

namespace
{

using hlsl::float2;
using hlsl::float3;

constexpr float kPi = std::numbers::pi_v<float>;

// --- Hashes and noise ----------------------------------------------------------------------------

u32 Mix(u32 h)
{
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return h;
}

u32 HashCell(i32 x, i32 z, u32 level, u32 seed, u32 salt)
{
    return Mix(u32(x) * 0x8DA6B343u ^ Mix(u32(z) * 0xD8163841u ^ Mix(level * 0xCB1AB31Fu ^ seed * 0x165667B1u ^ salt)));
}

float Unit(u32 h)
{
    return float(h >> 8) * (1.0f / 16777216.0f);
}

float Hash3(i32 x, i32 y, i32 z, u32 seed)
{
    return Unit(Mix(u32(x) * 0x8DA6B343u ^ Mix(u32(y) * 0xD8163841u ^ Mix(u32(z) * 0xCB1AB31Fu ^ seed))));
}

float Smooth(float t)
{
    return t * t * (3.0f - 2.0f * t);
}

// Value noise in [0, 1), smoothly interpolated between lattice points.
float Noise3(float3 p, u32 seed)
{
    const float fx = std::floor(p.x);
    const float fy = std::floor(p.y);
    const float fz = std::floor(p.z);
    const i32 x = i32(fx);
    const i32 y = i32(fy);
    const i32 z = i32(fz);
    const float tx = Smooth(p.x - fx);
    const float ty = Smooth(p.y - fy);
    const float tz = Smooth(p.z - fz);
    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    const float a = lerp(Hash3(x, y, z, seed), Hash3(x + 1, y, z, seed), tx);
    const float b = lerp(Hash3(x, y + 1, z, seed), Hash3(x + 1, y + 1, z, seed), tx);
    const float c = lerp(Hash3(x, y, z + 1, seed), Hash3(x + 1, y, z + 1, seed), tx);
    const float d = lerp(Hash3(x, y + 1, z + 1, seed), Hash3(x + 1, y + 1, z + 1, seed), tx);
    return lerp(lerp(a, b, ty), lerp(c, d, ty), tz);
}

float Fbm3(float3 p, int octaves, u32 seed)
{
    float sum = 0.0f;
    float amplitude = 0.5f;
    float total = 0.0f;
    for (int o = 0; o < octaves; ++o)
    {
        sum += Noise3(p, seed + u32(o) * 1013u) * amplitude;
        total += amplitude;
        amplitude *= 0.5f;
        p = p * 2.03f;
    }
    return sum / total;
}

// Deterministic random numbers for one cell's or one mesh's choices.
class Dice
{
public:
    explicit Dice(u32 seed) : mState(seed) {}
    float Next()
    {
        mState = Mix(mState + 0x9E3779B9u);
        return Unit(mState);
    }
    float Range(float lo, float hi) { return lo + (hi - lo) * Next(); }
    u32 Below(u32 n) { return std::min(u32(Next() * float(n)), n - 1); }
    bool Chance(float p) { return Next() < p; }

private:
    u32 mState;
};

// --- Frames --------------------------------------------------------------------------------------

// A frame: the images of the unit axes and of the origin (no mirrors: windings stay outwards).
struct Xf
{
    float3 x{1.0f, 0.0f, 0.0f};
    float3 y{0.0f, 1.0f, 0.0f};
    float3 z{0.0f, 0.0f, 1.0f};
    float3 o{0.0f, 0.0f, 0.0f};

    float3 Point(float3 p) const { return o + x * p.x + y * p.y + z * p.z; }
    float3 Vector(float3 v) const { return x * v.x + y * v.y + z * v.z; }
};

Xf operator*(const Xf& a, const Xf& b) // b, then a
{
    return {a.Vector(b.x), a.Vector(b.y), a.Vector(b.z), a.Point(b.o)};
}

Xf Move(float3 t)
{
    Xf f;
    f.o = t;
    return f;
}

Xf Move(float x, float y, float z)
{
    return Move(float3(x, y, z));
}

Xf Yaw(float a) // about +y, +z towards +x
{
    const float c = std::cos(a);
    const float s = std::sin(a);
    return {{c, 0.0f, -s}, {0.0f, 1.0f, 0.0f}, {s, 0.0f, c}, {}};
}

Xf Pitch(float a) // about +x, +y towards +z
{
    const float c = std::cos(a);
    const float s = std::sin(a);
    return {{1.0f, 0.0f, 0.0f}, {0.0f, c, s}, {0.0f, -s, c}, {}};
}

Xf Roll(float a) // about +z, +x towards +y
{
    const float c = std::cos(a);
    const float s = std::sin(a);
    return {{c, s, 0.0f}, {-s, c, 0.0f}, {0.0f, 0.0f, 1.0f}, {}};
}

Xf Scale(float3 s)
{
    return {{s.x, 0.0f, 0.0f}, {0.0f, s.y, 0.0f}, {0.0f, 0.0f, s.z}, {}};
}

// --- Meshes --------------------------------------------------------------------------------------

struct PropPart
{
    std::vector<float3> positions;
    std::vector<u32> indices;
};

struct PropMesh
{
    std::string name;
    std::map<u32, PropPart> parts; // per material: closed solids (references to them stay valid)
    float radius = 1.0f;           // of its footprint, metres (placement keeps them apart)

    PropPart& Part(u32 material) { return parts[material]; }
};

void Triangle(PropPart& p, u32 a, u32 b, u32 c)
{
    p.indices.insert(p.indices.end(), {a, b, c});
}

void Quad(PropPart& p, u32 a, u32 b, u32 c, u32 d) // a b c d counter-clockwise seen from outside
{
    p.indices.insert(p.indices.end(), {a, b, c, a, c, d});
}

// A box from `lo` to `hi` in the frame.
void Box(PropPart& p, const Xf& f, float3 lo, float3 hi)
{
    const u32 b = u32(p.positions.size());
    for (u32 i = 0; i < 8; ++i)
    {
        p.positions.push_back(f.Point({(i & 1) ? hi.x : lo.x, (i & 2) ? hi.y : lo.y, (i & 4) ? hi.z : lo.z}));
    }
    static constexpr u32 kFaces[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4},
                                         {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    for (const auto& q : kFaces)
    {
        Quad(p, b + q[0], b + q[1], b + q[2], b + q[3]);
    }
}

// A box centred at `c` with half extents `h`.
void BoxAt(PropPart& p, const Xf& f, float3 c, float3 h)
{
    Box(p, f, c - h, c + h);
}

// A solid of revolution about the frame's y axis: the profile's (radius, height) points from bottom to top, each
// radius scaled per segment by `ripple` (empty: 1). A first or last radius of 0 is a pole; others are capped.
void Lathe(PropPart& p, const Xf& f, std::span<const float2> profile, u32 segments, std::span<const float> ripple = {},
           float phase = 0.0f)
{
    const u32 n = u32(profile.size());
    const bool bottomPole = profile.front().x <= 0.0f;
    const bool topPole = profile.back().x <= 0.0f;
    std::vector<u32> ring(n, 0);
    for (u32 i = 0; i < n; ++i)
    {
        ring[i] = u32(p.positions.size());
        if ((i == 0 && bottomPole) || (i == n - 1 && topPole))
        {
            p.positions.push_back(f.Point({0.0f, profile[i].y, 0.0f}));
            continue;
        }
        for (u32 s = 0; s < segments; ++s)
        {
            const float a = phase + 2.0f * kPi * float(s) / float(segments);
            const float r = profile[i].x * (ripple.empty() ? 1.0f : ripple[s % ripple.size()]);
            p.positions.push_back(f.Point({r * std::cos(a), profile[i].y, r * std::sin(a)}));
        }
    }
    for (u32 i = 0; i + 1 < n; ++i)
    {
        const bool lowPole = i == 0 && bottomPole;
        const bool highPole = i + 1 == n - 1 && topPole;
        for (u32 s = 0; s < segments; ++s)
        {
            const u32 t = (s + 1) % segments;
            if (lowPole)
            {
                Triangle(p, ring[i], ring[i + 1] + t, ring[i + 1] + s);
            }
            else if (highPole)
            {
                Triangle(p, ring[i] + s, ring[i + 1], ring[i] + t);
            }
            else
            {
                Quad(p, ring[i] + s, ring[i + 1] + s, ring[i + 1] + t, ring[i] + t);
            }
        }
    }
    auto cap = [&](u32 i, bool top)
    {
        const u32 centre = u32(p.positions.size());
        p.positions.push_back(f.Point({0.0f, profile[i].y, 0.0f}));
        for (u32 s = 0; s < segments; ++s)
        {
            const u32 t = (s + 1) % segments;
            if (top)
            {
                Triangle(p, centre, ring[i] + t, ring[i] + s);
            }
            else
            {
                Triangle(p, centre, ring[i] + s, ring[i] + t);
            }
        }
    };
    if (!bottomPole)
    {
        cap(0, false);
    }
    if (!topPole)
    {
        cap(n - 1, true);
    }
}

void Cylinder(PropPart& p, const Xf& f, float r0, float r1, float y0, float y1, u32 segments)
{
    const float2 profile[] = {{r0, y0}, {r1, y1}};
    Lathe(p, f, profile, segments);
}

// A ring of revolution (a closed loop of the profile, counter-clockwise in the (radius, height) plane).
void Ring(PropPart& p, const Xf& f, std::span<const float2> loop, u32 segments)
{
    const u32 n = u32(loop.size());
    const u32 base = u32(p.positions.size());
    for (u32 i = 0; i < n; ++i)
    {
        for (u32 s = 0; s < segments; ++s)
        {
            const float a = 2.0f * kPi * float(s) / float(segments);
            p.positions.push_back(f.Point({loop[i].x * std::cos(a), loop[i].y, loop[i].x * std::sin(a)}));
        }
    }
    for (u32 i = 0; i < n; ++i)
    {
        const u32 j = (i + 1) % n;
        for (u32 s = 0; s < segments; ++s)
        {
            const u32 t = (s + 1) % segments;
            Quad(p, base + i * segments + s, base + j * segments + s, base + j * segments + t, base + i * segments + t);
        }
    }
}

// A convex (or star-shaped about its first point's opposite, the centroid) polygon in the frame's xy plane,
// counter-clockwise seen from +z, extruded from z0 to z1.
void Prism(PropPart& p, const Xf& f, std::span<const float2> polygon, float z0, float z1)
{
    const u32 n = u32(polygon.size());
    const u32 base = u32(p.positions.size());
    float2 centroid{0.0f, 0.0f};
    for (const float2& v : polygon)
    {
        centroid = centroid + v * (1.0f / float(n));
    }
    for (const float z : {z0, z1})
    {
        for (const float2& v : polygon)
        {
            p.positions.push_back(f.Point({v.x, v.y, z}));
        }
        p.positions.push_back(f.Point({centroid.x, centroid.y, z}));
    }
    const u32 back = base;
    const u32 front = base + n + 1;
    for (u32 i = 0; i < n; ++i)
    {
        const u32 j = (i + 1) % n;
        Triangle(p, front + n, front + i, front + j);
        Triangle(p, back + n, back + j, back + i);
        Quad(p, back + i, back + j, front + j, front + i);
    }
}

// An icosahedron subdivided `levels` times, on the unit sphere.
void Icosphere(u32 levels, std::vector<float3>& positions, std::vector<u32>& indices)
{
    const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;
    positions = {{-1, t, 0},  {1, t, 0},  {-1, -t, 0}, {1, -t, 0}, {0, -1, t},  {0, 1, t},
                 {0, -1, -t}, {0, 1, -t}, {t, 0, -1},  {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1}};
    indices = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4,  11, 10, 2,  10, 7, 6, 7, 1, 8,
               3, 9,  4, 3, 4, 2, 3, 2, 6, 3, 6, 8,  3, 8,  9,  4, 9, 5, 2, 4,  11, 6,  2,  10, 8,  6, 7, 9, 8, 1};
    for (float3& v : positions)
    {
        v = hlsl::normalize(v);
    }
    for (u32 level = 0; level < levels; ++level)
    {
        std::unordered_map<u64, u32> midpoints;
        auto midpoint = [&](u32 a, u32 b)
        {
            const u64 key = u64(std::min(a, b)) << 32 | std::max(a, b);
            const auto [it, inserted] = midpoints.try_emplace(key, u32(positions.size()));
            if (inserted)
            {
                positions.push_back(hlsl::normalize(positions[a] + positions[b]));
            }
            return it->second;
        };
        std::vector<u32> finer;
        finer.reserve(indices.size() * 4);
        for (size_t i = 0; i < indices.size(); i += 3)
        {
            const u32 a = indices[i];
            const u32 b = indices[i + 1];
            const u32 c = indices[i + 2];
            const u32 ab = midpoint(a, b);
            const u32 bc = midpoint(b, c);
            const u32 ca = midpoint(c, a);
            finer.insert(finer.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
        }
        indices = std::move(finer);
    }
}

// A rock: a sphere cut by a few planes (the flat faces of split stone), roughened by noise, then scaled (`size`, its
// half extents) and moved by the frame.
void Rock(PropPart& p, const Xf& f, float3 size, u32 levels, u32 seed, float roughness)
{
    std::vector<float3> positions;
    std::vector<u32> indices;
    Icosphere(levels, positions, indices);
    Dice dice(seed);
    struct Cut
    {
        float3 normal;
        float offset;
    };
    std::vector<Cut> cuts;
    const u32 cutCount = 5 + dice.Below(5);
    for (u32 i = 0; i < cutCount; ++i)
    {
        const float a = dice.Range(0.0f, 2.0f * kPi);
        const float y = dice.Range(-0.7f, 0.95f);
        const float r = std::sqrt(std::max(1.0f - y * y, 0.0f));
        cuts.push_back({{r * std::cos(a), y, r * std::sin(a)}, dice.Range(0.62f, 0.9f)});
    }
    const u32 base = u32(p.positions.size());
    for (const float3& v : positions)
    {
        float radius = 1.0f;
        for (const Cut& c : cuts)
        {
            const float d = hlsl::dot(v, c.normal);
            if (d > 1e-3f)
            {
                radius = std::min(radius, c.offset / d);
            }
        }
        const float3 q = v * 2.3f + float3(float(seed % 97u), float(seed % 89u), float(seed % 83u));
        radius *= 1.0f + roughness * (Fbm3(q, 5, seed) - 0.5f) + 0.25f * roughness * (Noise3(q * 6.0f, seed) - 0.5f);
        const float3 local = v * radius;
        p.positions.push_back(f.Point(local * size));
    }
    for (u32 i : indices)
    {
        p.indices.push_back(base + i);
    }
}

// A clump of foliage: a sphere roughened by noise (no flat faces), scaled by `size` and moved by the frame.
void Blob(PropPart& p, const Xf& f, float3 size, u32 levels, u32 seed, float roughness)
{
    std::vector<float3> positions;
    std::vector<u32> indices;
    Icosphere(levels, positions, indices);
    const u32 base = u32(p.positions.size());
    const float3 shift(float(seed % 101u), float(seed % 103u), float(seed % 107u));
    for (const float3& v : positions)
    {
        const float3 q = v * 1.7f + shift;
        const float radius =
            1.0f + roughness * (Fbm3(q, 4, seed) - 0.5f) + 0.5f * roughness * (Noise3(q * 5.0f, seed + 7u) - 0.5f);
        p.positions.push_back(f.Point(v * size * radius));
    }
    for (u32 i : indices)
    {
        p.indices.push_back(base + i);
    }
}

// --- Materials -----------------------------------------------------------------------------------

enum Mat : u32
{
    PlasterCream,
    PlasterOchre,
    PlasterWhite,
    PlasterRose,
    RoofTerracotta,
    RoofSlate,
    RoofBrown,
    Timber,
    Planks,
    Limestone,
    Granite,
    DarkStone,
    Sandstone,
    Marble,
    Iron,
    Glass,
    Paving,
    PavingWarm,
    Brick,
    CragStone,
    DoorGreen,
    DoorBlue,
    ShutterRed,
    Straw,
    Water,
    BarkWood,
    Mortar,
    LeafGreen,
    LeafDark,
    Pine,
    MaterialCount
};
constexpr u32 kMaterialCount = Mat::MaterialCount;

void AddPalette(SceneDesc& scene)
{
    struct Entry
    {
        const char* name;
        float3 color;
        float roughness;
        float metallic;
    };
    static constexpr Entry kPalette[kMaterialCount] = {
        {"PlasterCream", {0.70f, 0.63f, 0.50f}, 0.92f, 0.0f},   {"PlasterOchre", {0.66f, 0.47f, 0.25f}, 0.92f, 0.0f},
        {"PlasterWhite", {0.78f, 0.77f, 0.72f}, 0.88f, 0.0f},   {"PlasterRose", {0.68f, 0.45f, 0.38f}, 0.92f, 0.0f},
        {"RoofTerracotta", {0.46f, 0.17f, 0.09f}, 0.62f, 0.0f}, {"RoofSlate", {0.13f, 0.14f, 0.16f}, 0.5f, 0.0f},
        {"RoofBrown", {0.30f, 0.19f, 0.12f}, 0.7f, 0.0f},       {"Timber", {0.16f, 0.10f, 0.06f}, 0.78f, 0.0f},
        {"Planks", {0.38f, 0.27f, 0.16f}, 0.8f, 0.0f},          {"Limestone", {0.60f, 0.56f, 0.47f}, 0.85f, 0.0f},
        {"Granite", {0.37f, 0.37f, 0.36f}, 0.8f, 0.0f},         {"DarkStone", {0.22f, 0.21f, 0.20f}, 0.85f, 0.0f},
        {"Sandstone", {0.58f, 0.42f, 0.28f}, 0.86f, 0.0f},      {"Marble", {0.78f, 0.76f, 0.71f}, 0.38f, 0.0f},
        {"Iron", {0.17f, 0.16f, 0.15f}, 0.45f, 0.85f},          {"Glass", {0.02f, 0.025f, 0.03f}, 0.06f, 0.0f},
        {"Paving", {0.42f, 0.40f, 0.36f}, 0.82f, 0.0f},         {"PavingWarm", {0.50f, 0.43f, 0.34f}, 0.82f, 0.0f},
        {"Brick", {0.40f, 0.15f, 0.09f}, 0.86f, 0.0f},          {"CragStone", {0.45f, 0.39f, 0.35f}, 0.88f, 0.0f},
        {"DoorGreen", {0.08f, 0.20f, 0.12f}, 0.55f, 0.0f},      {"DoorBlue", {0.09f, 0.14f, 0.28f}, 0.55f, 0.0f},
        {"ShutterRed", {0.38f, 0.07f, 0.05f}, 0.55f, 0.0f},     {"Straw", {0.58f, 0.46f, 0.20f}, 0.95f, 0.0f},
        {"Water", {0.01f, 0.015f, 0.015f}, 0.04f, 0.0f},        {"BarkWood", {0.12f, 0.09f, 0.06f}, 0.9f, 0.0f},
        {"Mortar", {0.33f, 0.30f, 0.26f}, 0.95f, 0.0f},         {"LeafGreen", {0.09f, 0.18f, 0.05f}, 0.75f, 0.0f},
        {"LeafDark", {0.05f, 0.11f, 0.035f}, 0.75f, 0.0f},      {"Pine", {0.035f, 0.075f, 0.04f}, 0.8f, 0.0f},
    };
    for (const Entry& e : kPalette)
    {
        AddMaterial(scene, {.name = e.name, .baseColor = e.color, .roughness = e.roughness, .metallic = e.metallic});
    }
}

// --- Mesh makers ---------------------------------------------------------------------------------

// `detail` scales the meshes' segment counts and subdivisions (1: as designed).
struct Detail
{
    float scale = 1.0f;
    u32 Segments(u32 n) const { return std::max(u32(std::lround(float(n) * scale)), 6u); }
    u32 Levels(u32 n) const { return scale >= 0.75f ? n : scale >= 0.35f ? n - 1 : std::max(n, 2u) - 2; }
};

// Windows and doors on a wall: the wall's frame has +z out of the wall, x along it, y up; `at` the opening's centre.
void Window(PropMesh& m, const Xf& wall, float2 at, float2 size, bool shutters, u32 shutterMaterial, u32 frameMaterial)
{
    const float w = size.x * 0.5f;
    const float h = size.y * 0.5f;
    BoxAt(m.Part(Mat::Glass), wall, {at.x, at.y, 0.012f}, {w, h, 0.012f});
    PropPart& frame = m.Part(frameMaterial);
    const float t = 0.06f;
    BoxAt(frame, wall, {at.x, at.y + h + t * 0.5f, 0.05f}, {w + t, t * 0.5f, 0.05f});
    BoxAt(frame, wall, {at.x - w - t * 0.5f, at.y, 0.05f}, {t * 0.5f, h, 0.05f});
    BoxAt(frame, wall, {at.x + w + t * 0.5f, at.y, 0.05f}, {t * 0.5f, h, 0.05f});
    BoxAt(frame, wall, {at.x, at.y, 0.035f}, {w, 0.02f, 0.02f}); // the cross bar
    BoxAt(frame, wall, {at.x, at.y, 0.035f}, {0.02f, h, 0.02f});
    BoxAt(m.Part(Mat::Limestone), wall, {at.x, at.y - h - 0.05f, 0.08f}, {w + 0.12f, 0.05f, 0.09f}); // the sill
    if (shutters)
    {
        PropPart& s = m.Part(shutterMaterial);
        for (const float side : {-1.0f, 1.0f})
        {
            const float cx = at.x + side * (w + t + w * 0.5f + 0.02f);
            BoxAt(s, wall, {cx, at.y, 0.035f}, {w * 0.5f, h + 0.03f, 0.025f});
            for (const float y : {-0.6f, 0.0f, 0.6f}) // battens
            {
                BoxAt(s, wall, {cx, at.y + y * h, 0.065f}, {w * 0.45f, 0.03f, 0.008f});
            }
        }
    }
}

void Door(PropMesh& m, const Xf& wall, float x, float2 size, u32 doorMaterial)
{
    const float w = size.x * 0.5f;
    PropPart& d = m.Part(doorMaterial);
    BoxAt(d, wall, {x, size.y * 0.5f, 0.03f}, {w, size.y * 0.5f, 0.03f});
    for (const float y : {0.25f, 0.5f, 0.75f}) // planks' battens
    {
        BoxAt(d, wall, {x, size.y * y, 0.07f}, {w * 0.92f, 0.04f, 0.012f});
    }
    PropPart& stone = m.Part(Mat::Limestone);
    const float t = 0.14f;
    BoxAt(stone, wall, {x - w - t * 0.5f, size.y * 0.5f, 0.06f}, {t * 0.5f, size.y * 0.5f, 0.06f});
    BoxAt(stone, wall, {x + w + t * 0.5f, size.y * 0.5f, 0.06f}, {t * 0.5f, size.y * 0.5f, 0.06f});
    BoxAt(stone, wall, {x, size.y + t * 0.5f, 0.07f}, {w + t, t * 0.5f, 0.07f});
    BoxAt(m.Part(Mat::Iron), wall, {x + w * 0.7f, size.y * 0.48f, 0.1f}, {0.025f, 0.025f, 0.03f}); // the handle
}

// A gabled roof over a box of `length` (x) by `depth` (z) at `height`: two slabs, rows of curved tiles (or slate
// courses), a ridge, and the gables' triangles in the wall's material.
void Roof(PropMesh& m, const Detail& detail, float length, float depth, float height, float pitch, float overhang,
          u32 roofMaterial, u32 gableMaterial)
{
    const float half = depth * 0.5f;
    const float rise = half * std::tan(pitch);
    const float ridge = height + rise;
    const float slope = (half + overhang) / std::cos(pitch);
    const float ends = length * 0.5f + overhang * 0.6f;
    PropPart& roof = m.Part(roofMaterial);
    const bool curved = roofMaterial == Mat::RoofTerracotta || roofMaterial == Mat::RoofBrown;
    const float spacing = curved ? 0.26f : 0.32f;
    const u32 columns = u32(2.0f * ends / spacing);
    const u32 courses = std::max(u32(slope / 0.38f), 2u);
    for (const float side : {1.0f, -1.0f})
    {
        // x along the ridge, y the slab's outward normal, z down the slope.
        Xf f;
        f.z = float3(0.0f, -std::sin(pitch), side * std::cos(pitch));
        f.y = float3(0.0f, std::cos(pitch), side * std::sin(pitch));
        f.x = hlsl::cross(f.y, f.z);
        f.o = float3(0.0f, ridge + 0.02f, 0.0f);
        Box(roof, f, {-ends, -0.12f, -0.05f}, {ends, 0.0f, slope});
        if (curved) // barrel tiles from eave to ridge
        {
            const u32 segments = detail.scale >= 0.75f ? 5 : 3;
            std::vector<float2> arc;
            for (u32 s = 0; s <= segments; ++s)
            {
                const float a = kPi * float(s) / float(segments);
                arc.push_back({0.11f * std::cos(a), 0.05f * std::sin(a)});
            }
            for (u32 c = 0; c < columns; ++c)
            {
                const float x = -ends + spacing * (float(c) + 0.5f);
                Prism(roof, f * Move(x, 0.0f, 0.0f), arc, 0.0f, slope);
            }
            for (u32 k = 1; k < courses; ++k) // the courses' lower edges
            {
                const float z = slope * float(k) / float(courses);
                Box(roof, f, {-ends, 0.0f, z - 0.03f}, {ends, 0.045f, z});
            }
        }
        else // slates in overlapping courses
        {
            for (u32 k = 0; k < courses; ++k)
            {
                const float z0 = slope * float(k) / float(courses);
                const float z1 = slope * float(k + 1) / float(courses);
                const float lift = 0.015f + 0.02f * float(k % 2);
                Box(roof, f, {-ends, 0.0f, z0}, {ends, lift, z1 + 0.04f});
            }
        }
    }
    // The ridge, and the gables.
    const float2 cap[] = {{-0.12f, 0.0f}, {0.12f, 0.0f}, {0.08f, 0.1f}, {-0.08f, 0.1f}};
    Prism(roof, Yaw(kPi * 0.5f) * Move(0.0f, ridge + 0.02f, 0.0f), cap, -ends, ends);
    const float2 gable[] = {{-half, height - 0.01f}, {half, height - 0.01f}, {0.0f, ridge}};
    Prism(m.Part(gableMaterial), Yaw(kPi * 0.5f), gable, -length * 0.5f, length * 0.5f);
}

// A house: a plinth, plastered walls (half-timbered upstairs or all over), windows with shutters, a door, a gabled
// roof and a chimney. Its front (the door) faces +z.
struct HouseStyle
{
    float length, depth, storeyHeight;
    u32 storeys;
    u32 wall, roof, door, shutter;
    bool timbered;
    float pitch;
    u32 seed;
};

PropMesh MakeHouse(const std::string& name, const HouseStyle& s, const Detail& detail)
{
    PropMesh m;
    m.name = name;
    const float height = s.storeyHeight * float(s.storeys);
    const float hx = s.length * 0.5f;
    const float hz = s.depth * 0.5f;
    m.radius = std::sqrt(hx * hx + hz * hz) + 0.6f;
    Box(m.Part(Mat::Limestone), {}, {-hx - 0.12f, -0.3f, -hz - 0.12f}, {hx + 0.12f, 0.45f, hz + 0.12f});
    Box(m.Part(s.wall), {}, {-hx, 0.3f, -hz}, {hx, height, hz});
    Dice dice(s.seed);
    // The walls' frames: +z out of the wall.
    const Xf front = Move(0.0f, 0.0f, hz);
    const Xf back = Yaw(kPi) * Move(0.0f, 0.0f, hz);
    const Xf right = Yaw(kPi * 0.5f) * Move(0.0f, 0.0f, hx);
    const Xf left = Yaw(-kPi * 0.5f) * Move(0.0f, 0.0f, hx);
    const float2 window{0.8f, 1.05f};
    const u32 frameMaterial = s.timbered ? Mat::Timber : Mat::Planks;
    const u32 bays = std::max(u32(s.length / 2.3f), 2u);
    const float bay = s.length / float(bays);
    const u32 doorBay = bays / 2;
    for (u32 storey = 0; storey < s.storeys; ++storey)
    {
        const float y = s.storeyHeight * float(storey) + 1.45f;
        for (u32 b = 0; b < bays; ++b)
        {
            const float x = -hx + bay * (float(b) + 0.5f);
            if (!(storey == 0 && b == doorBay))
            {
                Window(m, front, {x, y}, window, true, s.shutter, frameMaterial);
            }
            if (dice.Chance(0.75f))
            {
                Window(m, back, {x, y}, window, dice.Chance(0.5f), s.shutter, frameMaterial);
            }
        }
        const u32 sideBays = std::max(u32(s.depth / 3.0f), 1u);
        for (u32 b = 0; b < sideBays; ++b)
        {
            const float x = -hz + s.depth * (float(b) + 0.5f) / float(sideBays);
            if (storey > 0 || dice.Chance(0.6f))
            {
                Window(m, right, {x, y}, window, false, s.shutter, frameMaterial);
                Window(m, left, {-x, y}, window, false, s.shutter, frameMaterial);
            }
        }
    }
    Door(m, front, -hx + bay * (float(doorBay) + 0.5f), {1.05f, 2.15f}, s.door);
    if (s.timbered) // posts, rails and braces over the walls
    {
        PropPart& t = m.Part(Mat::Timber);
        const float d = 0.045f;
        for (const Xf* wall : {&front, &back})
        {
            for (u32 b = 0; b <= bays; ++b)
            {
                const float x = std::clamp(-hx + bay * float(b), -hx + 0.1f, hx - 0.1f);
                BoxAt(t, *wall, {x, height * 0.5f + 0.2f, d}, {0.1f, height * 0.5f - 0.1f, d});
            }
            for (u32 storey = 0; storey <= s.storeys; ++storey)
            {
                const float y = std::clamp(s.storeyHeight * float(storey) + 0.4f, 0.55f, height - 0.1f);
                BoxAt(t, *wall, {0.0f, y, d}, {hx, 0.09f, d});
            }
            for (u32 b = 0; b < bays; ++b) // braces under the upstairs windows
            {
                if (s.storeys < 2 || (wall == &front && b == doorBay))
                {
                    continue;
                }
                const float x = -hx + bay * (float(b) + 0.5f);
                const float y = s.storeyHeight + 0.55f;
                for (const float side : {-1.0f, 1.0f})
                {
                    const Xf brace = *wall * Move(x + side * bay * 0.25f, y, d) * Roll(side * 0.75f);
                    BoxAt(t, brace, {0.0f, 0.0f, 0.0f}, {0.07f, bay * 0.3f, d});
                }
            }
        }
        for (const Xf* wall : {&right, &left})
        {
            for (const float x : {-hz + 0.1f, 0.0f, hz - 0.1f})
            {
                BoxAt(t, *wall, {x, height * 0.5f + 0.2f, d}, {0.1f, height * 0.5f - 0.1f, d});
            }
            BoxAt(t, *wall, {0.0f, height - 0.1f, d}, {hz, 0.09f, d});
        }
    }
    Roof(m, detail, s.length, s.depth, height, s.pitch, 0.45f, s.roof, s.wall);
    // The chimney, through the roof near a gable.
    const float side = dice.Chance(0.5f) ? 1.0f : -1.0f; // (one draw a statement: the same world from any compiler)
    const float cx = hx * dice.Range(0.45f, 0.7f) * side;
    const float top = height + hz * std::tan(s.pitch) + 0.9f;
    BoxAt(m.Part(Mat::Brick), {}, {cx, (height + top) * 0.5f, -hz * 0.25f}, {0.32f, (top - height) * 0.5f, 0.32f});
    BoxAt(m.Part(Mat::Limestone), {}, {cx, top + 0.05f, -hz * 0.25f}, {0.4f, 0.06f, 0.4f});
    return m;
}

// A barn: plank walls of vertical boards, wide doors, a slate or brown roof.
PropMesh MakeBarn(const Detail& detail)
{
    PropMesh m;
    m.name = "Barn";
    const float hx = 7.0f;
    const float hz = 4.5f;
    const float height = 4.2f;
    m.radius = 9.0f;
    Box(m.Part(Mat::DarkStone), {}, {-hx - 0.1f, -0.3f, -hz - 0.1f}, {hx + 0.1f, 0.35f, hz + 0.1f});
    Box(m.Part(Mat::Planks), {}, {-hx, 0.3f, -hz}, {hx, height, hz});
    PropPart& boards = m.Part(Mat::Timber);
    for (const float side : {1.0f, -1.0f})
    {
        const Xf wall = Yaw(side > 0.0f ? 0.0f : kPi) * Move(0.0f, 0.0f, hz);
        for (float x = -hx + 0.35f; x < hx; x += 0.7f) // battens between boards
        {
            BoxAt(boards, wall, {x, height * 0.5f + 0.15f, 0.02f}, {0.04f, height * 0.5f - 0.15f, 0.02f});
        }
        if (side > 0.0f) // the doors
        {
            BoxAt(m.Part(Mat::BarkWood), wall, {0.0f, 1.7f, 0.05f}, {1.9f, 1.7f, 0.05f});
            for (const float d : {-1.0f, 1.0f})
            {
                const Xf brace = wall * Move(d * 0.95f, 1.7f, 0.11f) * Roll(d * 0.5f);
                BoxAt(boards, brace, {0.0f, 0.0f, 0.0f}, {0.08f, 1.8f, 0.02f});
            }
        }
    }
    Roof(m, detail, 2.0f * hx, 2.0f * hz, height, 0.62f, 0.5f, Mat::RoofSlate, Mat::Planks);
    return m;
}

// The paved square of a village: pavers of three stones in staggered rows on a bed of mortar, a kerb round it.
PropMesh MakeSquare(const Detail& detail, float size)
{
    PropMesh m;
    m.name = "Square";
    m.radius = size * 0.72f;
    const float half = size * 0.5f;
    const float paver = detail.scale >= 0.75f ? 0.42f : 0.84f;
    const u32 n = u32(size / paver);
    Box(m.Part(Mat::Mortar), {}, {-half - 0.02f, -0.15f, -half - 0.02f}, {half + 0.02f, 0.03f, half + 0.02f});
    for (u32 i = 0; i < n; ++i)
    {
        for (u32 j = 0; j < n; ++j)
        {
            const u32 h = Mix(i * 7919u + j * 104729u);
            const float x = -half + paver * (float(i) + 0.5f) + (float(j % 2) - 0.5f) * paver * 0.3f;
            const float z = -half + paver * (float(j) + 0.5f);
            if (std::abs(x) > half - paver * 0.5f)
            {
                continue;
            }
            const float top = 0.05f + Unit(h) * 0.015f;
            const float tone = Unit(Mix(h + 17u));
            PropPart& stone = m.Part(tone < 0.55f ? Mat::Paving : tone < 0.85f ? Mat::PavingWarm : Mat::Granite);
            BoxAt(stone, Move(x, 0.0f, z) * Yaw((Unit(h * 3u) - 0.5f) * 0.06f), {0.0f, top * 0.5f, 0.0f},
                  {paver * 0.45f, top * 0.5f, paver * 0.45f});
        }
    }
    PropPart& kerb = m.Part(Mat::Granite);
    for (u32 side = 0; side < 4; ++side)
    {
        const Xf f = Yaw(float(side) * kPi * 0.5f);
        BoxAt(kerb, f, {0.0f, 0.05f, half + 0.15f}, {half + 0.3f, 0.12f, 0.15f});
    }
    return m;
}

// A well: a round stone wall, dark water, two posts, a little roof and a windlass with its bucket.
PropMesh MakeWell(const Detail& detail)
{
    PropMesh m;
    m.name = "Well";
    m.radius = 1.6f;
    const u32 segments = detail.Segments(28);
    const float2 wall[] = {{0.72f, -0.1f}, {1.0f, -0.1f}, {1.0f, 0.8f}, {0.95f, 0.88f}, {0.77f, 0.88f}, {0.72f, 0.8f}};
    Ring(m.Part(Mat::Limestone), {}, wall, segments);
    Cylinder(m.Part(Mat::Water), {}, 0.73f, 0.73f, -0.1f, 0.45f, segments);
    PropPart& wood = m.Part(Mat::Timber);
    for (const float x : {-0.86f, 0.86f})
    {
        BoxAt(wood, {}, {x, 1.25f, 0.0f}, {0.07f, 1.2f, 0.07f});
    }
    BoxAt(wood, {}, {0.0f, 1.65f, 0.0f}, {0.95f, 0.05f, 0.05f}); // the windlass
    Cylinder(m.Part(Mat::Planks), Move(0.0f, 0.95f, 0.0f), 0.16f, 0.19f, 0.0f, 0.3f, 12);
    BoxAt(m.Part(Mat::Iron), {}, {0.0f, 1.4f, 0.0f}, {0.01f, 0.25f, 0.01f});
    for (const float side : {1.0f, -1.0f})
    {
        const Xf slab = Move(0.0f, 2.55f, 0.0f) * Pitch(side * 0.7f);
        Box(m.Part(Mat::RoofTerracotta), slab, {-1.15f, 0.0f, side > 0.0f ? -0.05f : -0.95f},
            {1.15f, 0.06f, side > 0.0f ? 0.95f : 0.05f});
    }
    return m;
}

// A colonnade of a ruined temple: three steps, fluted columns (some broken) and the architrave left on the standing
// ones, column drums fallen beside it.
PropMesh MakeColonnade(const Detail& detail)
{
    PropMesh m;
    m.name = "Colonnade";
    const u32 columns = 7;
    const float spacing = 3.1f;
    const float length = spacing * float(columns - 1);
    m.radius = length * 0.5f + 4.0f;
    PropPart& marble = m.Part(Mat::Marble);
    for (u32 step = 0; step < 3; ++step)
    {
        const float grow = 0.45f * float(2 - step);
        Box(marble, {}, {-length * 0.5f - 1.6f - grow, 0.32f * float(step) - 0.3f, -1.6f - grow},
            {length * 0.5f + 1.6f + grow, 0.32f * float(step + 1) - 0.3f, 1.6f + grow});
    }
    const u32 segments = detail.Segments(32);
    std::vector<float> flutes(segments);
    for (u32 s = 0; s < segments; ++s)
    {
        flutes[s] = s % 2 == 0 ? 1.0f : 0.94f;
    }
    Dice dice(77);
    const float top = 0.66f + 7.22f; // the abaci's tops
    std::vector<u32> standing;
    for (u32 c = 0; c < columns; ++c)
    {
        const float x = -length * 0.5f + spacing * float(c);
        const bool broken = c == 2 || c == 5;
        const float shaft = broken ? dice.Range(2.0f, 4.5f) : 6.4f;
        const Xf at = Move(x, 0.66f, 0.0f);
        const float2 base[] = {{0.78f, 0.0f}, {0.78f, 0.12f}, {0.7f, 0.2f}, {0.66f, 0.3f}};
        Lathe(marble, at, base, segments);
        const float taper = 0.1f * shaft / 6.4f; // a broken shaft ends where it broke
        const float2 profile[] = {
            {0.6f, 0.3f}, {0.6f - taper * 0.2f, 0.3f + shaft * 0.35f}, {0.6f - taper, 0.3f + shaft}};
        Lathe(marble, at, profile, segments, flutes);
        if (!broken)
        {
            const float2 capital[] = {{0.5f, 6.7f}, {0.72f, 6.95f}, {0.72f, 7.0f}};
            Lathe(marble, at, capital, segments);
            BoxAt(marble, at, {0.0f, 7.1f, 0.0f}, {0.85f, 0.12f, 0.85f});
            standing.push_back(c);
        }
        else // fallen drums lying by it
        {
            const float yaw = dice.Range(-0.6f, 0.6f);
            const float z = dice.Range(2.6f, 3.6f);
            const Xf drum = Move(x + dice.Range(-0.8f, 0.8f), 0.55f, z) * Yaw(yaw) * Roll(kPi * 0.5f);
            const float2 piece[] = {{0.58f, -0.6f}, {0.58f, 0.6f}};
            Lathe(marble, drum, piece, segments, flutes);
        }
    }
    // The architrave over runs of standing columns.
    for (size_t i = 0; i + 1 < standing.size(); ++i)
    {
        if (standing[i + 1] != standing[i] + 1)
        {
            continue;
        }
        const float x0 = -length * 0.5f + spacing * float(standing[i]) - 0.8f;
        const float x1 = -length * 0.5f + spacing * float(standing[i + 1]) + 0.8f;
        Box(marble, {}, {x0, top, -0.75f}, {x1, top + 0.75f, 0.75f});
        Box(marble, {}, {x0 - 0.05f, top + 0.75f, -0.82f}, {x1 + 0.05f, top + 0.97f, 0.82f});
    }
    return m;
}

// A ruined wall of coursed stone blocks in three stones, jagged where it fell, with a window's gap.
PropMesh MakeRuinWall(u32 variant, const Detail& detail)
{
    PropMesh m;
    m.name = std::format("RuinWall{}", variant);
    Dice dice(1000 + variant);
    const float length = variant == 0 ? 12.0f : 9.0f;
    const float height = variant == 0 ? 3.6f : 2.8f;
    m.radius = length * 0.5f + 1.0f;
    const u32 stones[] = {Mat::Limestone, Mat::Sandstone, Mat::Granite};
    const float course = detail.scale >= 0.75f ? 0.42f : 0.7f;
    const auto wall = [&](const Xf& f, float len)
    {
        u32 row = 0;
        for (float y = 0.0f; y < height; y += course, ++row)
        {
            float x = row % 2 == 0 ? 0.0f : -0.35f;
            while (x < len)
            {
                const float block = dice.Range(0.55f, 1.15f);
                const float x1 = std::min(x + block, len);
                const float cx = (x + x1) * 0.5f;
                // Jagged top: a fall line lower towards the ends, and a window's gap.
                const float fall = height * (0.45f + 0.55f * std::sin(kPi * cx / len)) + dice.Range(-0.5f, 0.3f);
                const bool gap = std::abs(cx - len * 0.5f) < 0.65f && y > 1.0f && y < 2.2f;
                if (y < fall && !gap && x1 > x + 0.1f)
                {
                    const float inset = dice.Range(0.0f, 0.04f);
                    Box(m.Part(stones[dice.Below(3)]), f, {x + 0.012f, y + 0.012f, -0.32f + inset},
                        {x1 - 0.012f, y + course - 0.012f, 0.32f - inset});
                }
                x = x1;
            }
        }
    };
    if (variant == 0)
    {
        wall(Move(-length * 0.5f, 0.0f, 0.0f), length);
    }
    else // an L: two walls at a corner
    {
        wall(Move(-length * 0.5f, 0.0f, 0.0f), length);
        wall(Move(-length * 0.5f, 0.0f, 0.0f) * Yaw(kPi * 0.5f) * Move(-6.0f, 0.0f, 0.0f), 6.0f);
    }
    // Rubble at its foot.
    for (u32 i = 0; i < 9; ++i)
    {
        const float yaw = dice.Range(0.0f, kPi);
        const float z = dice.Range(0.8f, 1.8f);
        const Xf f = Move(dice.Range(-length * 0.45f, length * 0.45f), 0.05f, z) * Yaw(yaw);
        Box(m.Part(stones[dice.Below(3)]), f, {-0.35f, -0.1f, -0.25f}, {0.35f, 0.3f, 0.25f});
    }
    return m;
}

// A ring of rough standing stones round a flat altar stone, one of them fallen.
PropMesh MakeStoneCircle(const Detail& detail)
{
    PropMesh m;
    m.name = "StoneCircle";
    m.radius = 12.0f;
    Dice dice(4242);
    const u32 count = 12;
    for (u32 i = 0; i < count; ++i)
    {
        const float a = 2.0f * kPi * float(i) / float(count) + dice.Range(-0.08f, 0.08f);
        const float r = 9.5f + dice.Range(-0.4f, 0.4f);
        const float tall = dice.Range(2.2f, 3.6f);
        const bool fallen = i == 7;
        Xf f =
            Move(r * std::cos(a), fallen ? 0.45f : tall * 0.45f, r * std::sin(a)) * Yaw(-a + dice.Range(-0.2f, 0.2f));
        if (fallen)
        {
            f = f * Roll(kPi * 0.5f) * Move(0.0f, 0.6f, 0.0f);
        }
        else
        {
            f = f * Roll(dice.Range(-0.06f, 0.06f));
        }
        Rock(m.Part(i % 3 == 0 ? Mat::DarkStone : Mat::Granite), f, {0.55f, tall * 0.55f, 0.35f}, detail.Levels(3),
             50 + i, 0.22f);
    }
    Rock(m.Part(Mat::Granite), Move(0.0f, 0.25f, 0.0f), {1.5f, 0.45f, 0.9f}, detail.Levels(3), 99, 0.12f);
    return m;
}

// A round keep: a battered base, a corbelled parapet with merlons, slit windows, a door, and a stair turret with a
// conical slate roof.
PropMesh MakeRoundTower(const Detail& detail)
{
    PropMesh m;
    m.name = "RoundTower";
    m.radius = 7.0f;
    const u32 segments = detail.Segments(40);
    const float2 body[] = {{5.4f, -0.5f},  {5.3f, 0.0f},  {4.7f, 3.0f},  {4.55f, 19.5f}, {4.6f, 20.0f},
                           {5.05f, 20.6f}, {5.1f, 23.0f}, {4.5f, 23.0f}, {4.5f, 21.8f},  {0.0f, 21.8f}};
    Lathe(m.Part(Mat::Limestone), {}, body, segments);
    const float2 band[] = {{4.62f, 9.8f}, {4.7f, 9.9f}, {4.7f, 10.2f}, {4.62f, 10.3f}};
    Ring(m.Part(Mat::Sandstone), {}, band, segments);
    PropPart& merlons = m.Part(Mat::Limestone);
    const u32 count = 18;
    for (u32 i = 0; i < count; ++i)
    {
        const Xf f = Yaw(2.0f * kPi * float(i) / float(count));
        BoxAt(merlons, f, {0.0f, 23.6f, 4.8f}, {0.5f, 0.6f, 0.28f});
    }
    for (u32 i = 0; i < 7; ++i) // slit windows up the walls
    {
        const float a = float(i) * 2.4f;
        const float y = 4.5f + float(i) * 2.2f;
        const float r = 4.55f + 0.12f * (19.5f - y) / 16.5f;
        const Xf wall = Yaw(a) * Move(0.0f, 0.0f, r);
        BoxAt(m.Part(Mat::Glass), wall, {0.0f, y, 0.02f}, {0.14f, 0.55f, 0.04f});
        BoxAt(m.Part(Mat::Sandstone), wall, {0.0f, y + 0.68f, 0.06f}, {0.32f, 0.13f, 0.08f});
        BoxAt(m.Part(Mat::Sandstone), wall, {0.0f, y - 0.66f, 0.06f}, {0.32f, 0.1f, 0.08f});
    }
    const Xf door = Move(0.0f, 0.0f, 5.05f) * Pitch(-0.19f);
    Door(m, door, 0.0f, {1.2f, 2.4f}, Mat::BarkWood);
    const Xf turret = Move(2.2f, 0.0f, -1.6f);
    Cylinder(m.Part(Mat::Limestone), turret, 1.25f, 1.25f, 21.8f, 26.0f, detail.Segments(20));
    const float2 cone[] = {{1.55f, 25.9f}, {0.0f, 29.6f}};
    Lathe(m.Part(Mat::RoofSlate), turret, cone, detail.Segments(20));
    return m;
}

// A square bell tower: string courses, a belfry of arched openings between piers, a cornice and a pyramid roof.
PropMesh MakeBellTower(const Detail& detail)
{
    PropMesh m;
    m.name = "BellTower";
    m.radius = 5.0f;
    const float h = 3.0f;
    Box(m.Part(Mat::Sandstone), {}, {-h - 0.3f, -0.5f, -h - 0.3f}, {h + 0.3f, 1.2f, h + 0.3f});
    Box(m.Part(Mat::Brick), {}, {-h, 1.0f, -h}, {h, 20.0f, h});
    PropPart& stone = m.Part(Mat::Limestone);
    for (const float y : {6.5f, 13.0f, 19.8f})
    {
        Box(stone, {}, {-h - 0.12f, y, -h - 0.12f}, {h + 0.12f, y + 0.35f, h + 0.12f});
    }
    // The belfry: corner piers and a middle pier per side, the openings dark, then the cornice.
    for (u32 side = 0; side < 4; ++side)
    {
        const Xf wall = Yaw(float(side) * kPi * 0.5f) * Move(0.0f, 0.0f, h);
        for (const float x : {-1.35f, 1.35f})
        {
            BoxAt(m.Part(Mat::Glass), wall, {x, 22.6f, -0.05f}, {0.85f, 2.0f, 0.1f});
            BoxAt(stone, wall, {x, 24.75f, 0.05f}, {1.0f, 0.15f, 0.08f});
        }
        BoxAt(stone, wall, {0.0f, 22.6f, 0.06f}, {0.22f, 2.3f, 0.1f});
        for (u32 k = 0; k < 4; ++k) // small windows lower down
        {
            BoxAt(m.Part(Mat::Glass), wall, {0.0f, 3.5f + float(k) * 4.2f, 0.02f}, {0.3f, 0.6f, 0.03f});
            BoxAt(stone, wall, {0.0f, 4.2f + float(k) * 4.2f, 0.05f}, {0.45f, 0.1f, 0.07f});
        }
    }
    Box(m.Part(Mat::Brick), {}, {-h, 20.0f, -h}, {h, 25.2f, h});
    Box(stone, {}, {-h - 0.3f, 25.2f, -h - 0.3f}, {h + 0.3f, 25.7f, h + 0.3f});
    const float2 pyramid[] = {{(h + 0.4f) * std::numbers::sqrt2_v<float>, 25.6f}, {0.0f, 31.5f}};
    Lathe(m.Part(Mat::RoofTerracotta), {}, pyramid, 4, {}, kPi * 0.25f);
    (void)detail;
    return m;
}

// A tower windmill: a whitewashed tower, a boat-shaped cap and four lattice sails.
PropMesh MakeWindmill(const Detail& detail)
{
    PropMesh m;
    m.name = "Windmill";
    m.radius = 6.0f;
    const u32 segments = detail.Segments(32);
    const float2 body[] = {{3.6f, -0.3f}, {3.4f, 0.4f}, {2.5f, 11.0f}, {2.6f, 11.2f}};
    Lathe(m.Part(Mat::PlasterWhite), {}, body, segments);
    const float2 cap[] = {{2.75f, 11.1f}, {2.7f, 11.9f}, {2.1f, 12.9f}, {1.0f, 13.6f}, {0.0f, 13.8f}};
    Lathe(m.Part(Mat::RoofSlate), {}, cap, segments);
    Door(m, Move(0.0f, 0.0f, 3.38f) * Pitch(-0.085f), 0.0f, {1.1f, 2.2f}, Mat::DoorGreen);
    for (u32 k = 0; k < 3; ++k)
    {
        const float y = 4.0f + 2.6f * float(k);
        const float r = 3.4f - 0.9f * (y - 0.4f) / 10.6f;
        Window(m, Yaw(0.8f + 2.1f * float(k)) * Move(0.0f, 0.0f, r) * Pitch(-0.085f), {0.0f, y}, {0.6f, 0.8f}, false,
               Mat::ShutterRed, Mat::Planks);
    }
    // The sails: a hub, the stocks, and a lattice of bars on each.
    const Xf hub = Move(0.0f, 12.4f, 2.9f) * Pitch(-0.12f);
    Cylinder(m.Part(Mat::Timber), hub * Pitch(kPi * 0.5f), 0.35f, 0.3f, -0.6f, 0.4f, 12);
    PropPart& wood = m.Part(Mat::Planks);
    for (u32 arm = 0; arm < 4; ++arm)
    {
        const Xf a = hub * Roll(0.35f + float(arm) * kPi * 0.5f);
        BoxAt(m.Part(Mat::Timber), a, {0.0f, 5.2f, 0.5f}, {0.13f, 5.2f, 0.1f});
        for (u32 bar = 0; bar < 14; ++bar)
        {
            const float y = 2.0f + float(bar) * 0.62f;
            BoxAt(wood, a, {0.75f, y, 0.5f}, {0.7f, 0.035f, 0.04f});
        }
        BoxAt(wood, a, {1.45f, 6.0f, 0.5f}, {0.04f, 4.1f, 0.05f});
        BoxAt(wood, a, {0.75f, 6.0f, 0.5f}, {0.03f, 4.1f, 0.03f});
    }
    return m;
}

// A crag: a great split rock rising out of the meadow.
PropMesh MakeCrag(u32 variant, const Detail& detail)
{
    PropMesh m;
    m.name = std::format("Crag{}", variant);
    const float3 size = variant == 0 ? float3(16.0f, 24.0f, 12.0f) : float3(22.0f, 15.0f, 15.0f);
    m.radius = std::max(size.x, size.z) * 1.1f;
    Rock(m.Part(Mat::CragStone), Move(0.0f, size.y * 0.55f, 0.0f), size, detail.Levels(5), 300 + variant, 0.45f);
    Rock(m.Part(Mat::Granite), Move(size.x * 0.75f, size.y * 0.15f, size.z * 0.3f), size * 0.32f, detail.Levels(4),
         310 + variant, 0.4f);
    return m;
}

PropMesh MakeBoulder(u32 variant, const Detail& detail)
{
    PropMesh m;
    m.name = std::format("Boulder{}", variant);
    const float3 size[] = {{1.0f, 0.72f, 0.85f}, {1.1f, 0.55f, 0.9f}, {0.8f, 0.9f, 0.75f}};
    const u32 stone[] = {Mat::Granite, Mat::CragStone, Mat::Sandstone};
    m.radius = 1.1f;
    Rock(m.Part(stone[variant]), Move(0.0f, size[variant].y * 0.6f, 0.0f), size[variant], detail.Levels(4),
         700 + variant * 13u, 0.32f);
    return m;
}

// A broadleaf tree: a tapering trunk, boughs into the crown, and the crown of leafy clumps in two greens.
PropMesh MakeBroadleaf(u32 variant, const Detail& detail)
{
    PropMesh m;
    m.name = std::format("Broadleaf{}", variant);
    Dice dice(1300 + variant * 7u);
    const float height = variant == 0 ? 11.0f : 8.0f;
    const float crown = variant == 0 ? 4.2f : 3.4f;
    m.radius = crown + 0.5f;
    const u32 segments = detail.Segments(10);
    const float2 trunk[] = {
        {0.42f, -0.3f}, {0.36f, 0.4f}, {0.3f, height * 0.35f}, {0.2f, height * 0.62f}, {0.0f, height * 0.8f}};
    Lathe(m.Part(Mat::BarkWood), {}, trunk, segments);
    for (u32 b = 0; b < 4; ++b)
    {
        const float a = float(b) * kPi * 0.5f + dice.Range(-0.4f, 0.4f);
        const float pitch = dice.Range(0.6f, 0.9f);
        const Xf bough = Move(0.0f, height * dice.Range(0.38f, 0.5f), 0.0f) * Yaw(a) * Pitch(pitch);
        Cylinder(m.Part(Mat::BarkWood), bough, 0.14f, 0.05f, 0.0f, crown * 0.75f, std::max(segments / 2, 6u));
    }
    const float3 centre(0.0f, height * 0.66f, 0.0f);
    Blob(m.Part(Mat::LeafDark), Move(centre), float3(crown * 0.8f, crown * 0.65f, crown * 0.8f), detail.Levels(3),
         1400 + variant, 0.35f);
    const u32 clumps = variant == 0 ? 11 : 8;
    for (u32 k = 0; k < clumps; ++k)
    {
        const float a = dice.Range(0.0f, 2.0f * kPi);
        const float y = dice.Range(-0.5f, 0.75f);
        const float r = std::sqrt(1.0f - y * y);
        const float3 at =
            centre + float3(std::cos(a) * r * crown * 0.75f, y * crown * 0.6f, std::sin(a) * r * crown * 0.75f);
        const float s = dice.Range(1.3f, 2.0f) * crown / 4.0f;
        Blob(m.Part(k % 3 == 0 ? Mat::LeafDark : Mat::LeafGreen), Move(at), float3(s, s * 0.8f, s), detail.Levels(2),
             1500 + variant * 31u + k, 0.4f);
    }
    return m;
}

// A conifer: a straight trunk under tiers of star-shaped cones of needles.
PropMesh MakeConifer(const Detail& detail)
{
    PropMesh m;
    m.name = "Conifer";
    m.radius = 3.2f;
    const u32 segments = std::max(detail.Segments(16) & ~1u, 8u); // even: the rim's points alternate
    Cylinder(m.Part(Mat::BarkWood), {}, 0.3f, 0.12f, -0.3f, 12.0f, std::max(segments / 2, 6u));
    std::vector<float> rim(segments);
    for (u32 s = 0; s < segments; ++s)
    {
        rim[s] = s % 2 == 0 ? 1.0f : 0.78f;
    }
    for (u32 tier = 0; tier < 6; ++tier)
    {
        const float t = float(tier) / 6.0f;
        const float y0 = 1.6f + t * 9.0f;
        const float r = 2.9f * (1.0f - t * 0.82f);
        const float2 cone[] = {{r * 0.25f, y0 + 0.2f}, {r, y0}, {r * 0.9f, y0 + 0.25f}, {0.0f, y0 + r * 1.25f + 0.6f}};
        Lathe(m.Part(Mat::Pine), {}, cone, segments, rim, float(tier) * 0.4f);
    }
    return m;
}

PropMesh MakeCrate(const Detail&)
{
    PropMesh m;
    m.name = "Crate";
    m.radius = 0.6f;
    const float h = 0.42f;
    Box(m.Part(Mat::Planks), {}, {-h + 0.03f, 0.03f, -h + 0.03f}, {h - 0.03f, 2.0f * h - 0.03f, h - 0.03f});
    PropPart& frame = m.Part(Mat::Timber);
    for (u32 e = 0; e < 12; ++e) // the edges' battens
    {
        const u32 axis = e / 4;
        const float a = (e & 1) ? h - 0.04f : -h + 0.04f;
        const float b = (e & 2) ? h - 0.04f : -h + 0.04f;
        float3 c{0.0f, h, 0.0f};
        float3 half{0.045f, 0.045f, 0.045f};
        if (axis == 0)
        {
            c = {0.0f, h + a, b};
            half.x = h;
        }
        else if (axis == 1)
        {
            c = {a, h, b};
            half.y = h;
        }
        else
        {
            c = {a, h + b, 0.0f};
            half.z = h;
        }
        BoxAt(frame, {}, c, half);
    }
    return m;
}

PropMesh MakeBarrel(const Detail& detail)
{
    PropMesh m;
    m.name = "Barrel";
    m.radius = 0.45f;
    const u32 segments = detail.Segments(24);
    std::vector<float> staves(segments);
    for (u32 s = 0; s < segments; ++s)
    {
        staves[s] = s % 2 == 0 ? 1.0f : 0.985f;
    }
    const float2 body[] = {{0.3f, 0.0f}, {0.37f, 0.25f}, {0.39f, 0.5f},  {0.37f, 0.75f},
                           {0.3f, 1.0f}, {0.27f, 0.98f}, {0.27f, 0.95f}, {0.0f, 0.95f}};
    Lathe(m.Part(Mat::Planks), {}, body, segments, staves);
    for (const float y : {0.12f, 0.36f, 0.64f, 0.88f})
    {
        const float r = 0.3f + 0.09f * std::sin(kPi * y) + 0.012f;
        const float2 hoop[] = {
            {r - 0.01f, y - 0.025f}, {r + 0.008f, y - 0.025f}, {r + 0.008f, y + 0.025f}, {r - 0.01f, y + 0.025f}};
        Ring(m.Part(Mat::Iron), {}, hoop, segments);
    }
    return m;
}

PropMesh MakeFence(const Detail&)
{
    PropMesh m;
    m.name = "Fence";
    m.radius = 2.2f;
    Dice dice(5150);
    PropPart& wood = m.Part(Mat::Planks);
    for (u32 i = 0; i < 3; ++i)
    {
        const float x = -2.0f + 2.0f * float(i);
        const float top = dice.Range(1.05f, 1.2f);
        BoxAt(m.Part(Mat::BarkWood), Move(x, 0.0f, 0.0f) * Yaw(dice.Range(-0.2f, 0.2f)),
              {0.0f, (top - 0.2f) * 0.5f, 0.0f}, {0.07f, (top + 0.2f) * 0.5f, 0.07f});
    }
    for (const float y : {0.45f, 0.9f})
    {
        const float roll = dice.Range(-0.02f, 0.02f);
        const Xf rail = Move(0.0f, y + dice.Range(-0.03f, 0.03f), 0.09f) * Roll(roll);
        BoxAt(wood, rail, {0.0f, 0.0f, 0.0f}, {2.08f, 0.06f, 0.025f});
    }
    return m;
}

PropMesh MakeHayBale(const Detail& detail)
{
    PropMesh m;
    m.name = "HayBale";
    m.radius = 0.9f;
    const u32 segments = detail.Segments(24);
    const float2 profile[] = {{0.0f, -0.6f}, {0.62f, -0.6f}, {0.72f, -0.5f}, {0.75f, 0.0f},
                              {0.72f, 0.5f}, {0.62f, 0.6f},  {0.0f, 0.6f}};
    const Xf lying = Move(0.0f, 0.72f, 0.0f) * Roll(kPi * 0.5f);
    Lathe(m.Part(Mat::Straw), lying, profile, segments);
    for (const float y : {-0.3f, 0.3f}) // the twine
    {
        const float2 twine[] = {{0.74f, y - 0.012f}, {0.765f, y - 0.012f}, {0.765f, y + 0.012f}, {0.74f, y + 0.012f}};
        Ring(m.Part(Mat::BarkWood), lying, twine, segments);
    }
    return m;
}

PropMesh MakeCart(const Detail& detail)
{
    PropMesh m;
    m.name = "Cart";
    m.radius = 2.0f;
    PropPart& planks = m.Part(Mat::Planks);
    PropPart& frame = m.Part(Mat::Timber);
    Box(planks, {}, {-0.75f, 0.62f, -1.1f}, {0.75f, 0.7f, 1.1f}); // the bed
    for (const float side : {-1.0f, 1.0f})
    {
        BoxAt(planks, {}, {side * 0.73f, 0.92f, 0.0f}, {0.03f, 0.22f, 1.1f});
        BoxAt(frame, {}, {side * 0.4f, 0.55f, 1.95f}, {0.05f, 0.05f, 1.0f}); // the shafts
    }
    BoxAt(planks, {}, {0.0f, 0.92f, -1.08f}, {0.75f, 0.22f, 0.03f});
    BoxAt(frame, {}, {0.0f, 0.5f, 0.0f}, {0.95f, 0.05f, 0.05f}); // the axle
    const u32 segments = detail.Segments(24);
    for (const float side : {-1.0f, 1.0f})
    {
        const Xf wheel = Move(side * 0.9f, 0.5f, 0.0f) * Roll(kPi * 0.5f);
        const float2 rim[] = {{0.42f, -0.05f}, {0.5f, -0.05f}, {0.5f, 0.05f}, {0.42f, 0.05f}};
        Ring(frame, wheel, rim, segments);
        Cylinder(frame, wheel, 0.09f, 0.09f, -0.08f, 0.08f, 12);
        for (u32 k = 0; k < 6; ++k)
        {
            BoxAt(frame, wheel * Yaw(float(k) * kPi / 6.0f), {0.0f, 0.0f, 0.0f}, {0.025f, 0.025f, 0.43f});
        }
    }
    // A load of sacks.
    for (u32 i = 0; i < 3; ++i)
    {
        Rock(m.Part(Mat::Straw), Move(-0.3f + 0.3f * float(i), 0.95f, -0.4f + 0.45f * float(i)), {0.3f, 0.22f, 0.38f},
             2, 900 + i, 0.08f);
    }
    return m;
}

PropMesh MakeLogPile(const Detail& detail)
{
    PropMesh m;
    m.name = "LogPile";
    m.radius = 1.8f;
    const u32 segments = detail.Segments(12);
    Dice dice(31337);
    u32 row = 0;
    for (u32 count = 5; count > 0; --count, ++row)
    {
        for (u32 i = 0; i < count; ++i)
        {
            const float r = dice.Range(0.13f, 0.17f);
            const float x = (float(i) - float(count - 1) * 0.5f) * 0.32f;
            const Xf log = Move(x, 0.16f + float(row) * 0.27f, dice.Range(-0.08f, 0.08f)) * Pitch(kPi * 0.5f);
            const float half = dice.Range(0.95f, 1.15f);
            Cylinder(m.Part(Mat::BarkWood), log, r, r, -half, half, segments);
            for (const float end : {-1.0f, 1.0f}) // cut ends, light wood
            {
                const float y = end * (half + 0.006f);
                Cylinder(m.Part(Mat::Planks), log, r * 0.92f, r * 0.92f, y - 0.008f, y + 0.008f, segments);
            }
        }
    }
    return m;
}

PropMesh MakeWaysideCross(const Detail&)
{
    PropMesh m;
    m.name = "WaysideCross";
    m.radius = 1.0f;
    PropPart& stone = m.Part(Mat::Limestone);
    Box(stone, {}, {-0.6f, -0.1f, -0.6f}, {0.6f, 0.3f, 0.6f});
    Box(stone, {}, {-0.4f, 0.3f, -0.4f}, {0.4f, 0.65f, 0.4f});
    Box(stone, {}, {-0.11f, 0.65f, -0.11f}, {0.11f, 2.6f, 0.11f});
    Box(stone, {}, {-0.5f, 2.0f, -0.1f}, {0.5f, 2.2f, 0.1f});
    return m;
}

// --- The world's meshes --------------------------------------------------------------------------

enum Prop : u32
{
    House0,
    House1,
    House2,
    House3,
    House4,
    Barn,
    Square,
    Well,
    Colonnade,
    RuinWall0,
    RuinWall1,
    StoneCircle,
    RoundTower,
    BellTower,
    Windmill,
    Crag0,
    Crag1,
    Boulder0,
    Boulder1,
    Boulder2,
    Crate,
    Barrel,
    Fence,
    HayBale,
    Cart,
    LogPile,
    WaysideCross,
    Broadleaf0,
    Broadleaf1,
    Conifer,
    PropCount
};
constexpr u32 kPropCount = Prop::PropCount;
constexpr u32 kHouseVariants = 5;
constexpr float kSquareSize = 22.0f;

PropMesh MakeProp(u32 prop, const Detail& d)
{
    switch (prop)
    {
    case Prop::House0:
        return MakeHouse("House0",
                         {9.0f, 6.5f, 2.9f, 2, Mat::PlasterCream, Mat::RoofTerracotta, Mat::DoorGreen, Mat::ShutterRed,
                          true, 0.72f, 11},
                         d);
    case Prop::House1:
        return MakeHouse(
            "House1",
            {7.0f, 6.0f, 3.0f, 1, Mat::PlasterWhite, Mat::RoofSlate, Mat::DoorBlue, Mat::DoorBlue, false, 0.8f, 12}, d);
    case Prop::House2:
        return MakeHouse(
            "House2",
            {11.5f, 7.0f, 2.8f, 2, Mat::PlasterOchre, Mat::RoofBrown, Mat::Timber, Mat::DoorGreen, false, 0.6f, 13}, d);
    case Prop::House3:
        return MakeHouse("House3",
                         {6.5f, 5.5f, 2.9f, 2, Mat::PlasterRose, Mat::RoofTerracotta, Mat::DoorBlue, Mat::PlasterWhite,
                          true, 0.78f, 14},
                         d);
    case Prop::House4:
        return MakeHouse("House4",
                         {13.0f, 6.0f, 3.1f, 1, Mat::PlasterWhite, Mat::RoofTerracotta, Mat::DoorGreen, Mat::DoorGreen,
                          true, 0.68f, 15},
                         d);
    case Prop::Barn: return MakeBarn(d);
    case Prop::Square: return MakeSquare(d, kSquareSize);
    case Prop::Well: return MakeWell(d);
    case Prop::Colonnade: return MakeColonnade(d);
    case Prop::RuinWall0: return MakeRuinWall(0, d);
    case Prop::RuinWall1: return MakeRuinWall(1, d);
    case Prop::StoneCircle: return MakeStoneCircle(d);
    case Prop::RoundTower: return MakeRoundTower(d);
    case Prop::BellTower: return MakeBellTower(d);
    case Prop::Windmill: return MakeWindmill(d);
    case Prop::Crag0: return MakeCrag(0, d);
    case Prop::Crag1: return MakeCrag(1, d);
    case Prop::Boulder0:
    case Prop::Boulder1:
    case Prop::Boulder2: return MakeBoulder(prop - Prop::Boulder0, d);
    case Prop::Crate: return MakeCrate(d);
    case Prop::Barrel: return MakeBarrel(d);
    case Prop::Fence: return MakeFence(d);
    case Prop::HayBale: return MakeHayBale(d);
    case Prop::Cart: return MakeCart(d);
    case Prop::LogPile: return MakeLogPile(d);
    case Prop::Broadleaf0:
    case Prop::Broadleaf1: return MakeBroadleaf(prop - Prop::Broadleaf0, d);
    case Prop::Conifer: return MakeConifer(d);
    default: return MakeWaysideCross(d);
    }
}

// --- Placement -----------------------------------------------------------------------------------

// A placed prop, in world metres (double: the world reaches far from its origin).
struct Placed
{
    u32 prop;
    double x, z;
    float y;
    float yaw;
    float scale;
};

struct Footprint
{
    double x, z;
    double radius;
};

// The world's levels and what each holds.
constexpr double kCellSize = 256.0;
constexpr u32 kSmallLevel = 0;
constexpr u32 kSiteLevel = 1;
constexpr u32 kLandmarkLevel = 2;

class PropWorldSource final : public WorldCellSource
{
public:
    PropWorldSource(const PropWorldOptions& options, i32 centreSiteX, i32 centreSiteZ)
        : mSeed(options.seed), mDensity(options.density), mCentreX(centreSiteX), mCentreZ(centreSiteZ)
    {
    }

    void MakeCell(const WorldCell& cell, std::vector<ClusterInstance>& instances) const override
    {
        std::vector<Placed> placed;
        if (cell.level == kLandmarkLevel)
        {
            Landmark(cell.x, cell.z, placed, nullptr);
        }
        else if (cell.level == kSiteLevel)
        {
            Site site = MakeSite(cell.x, cell.z);
            placed = std::move(site.large);
            Boulders(cell.x, cell.z, site, placed);
            Woods(cell.x, cell.z, site, placed);
        }
        else
        {
            SmallThings(cell.x, cell.z, placed);
        }
        const double size = kCellSize * double(1u << cell.level);
        const double ox = double(cell.x) * size;
        const double oz = double(cell.z) * size;
        instances.reserve(placed.size());
        for (const Placed& p : placed)
        {
            ClusterInstance in;
            in.mesh = p.prop;
            const float c = std::cos(p.yaw) * p.scale;
            const float s = std::sin(p.yaw) * p.scale;
            const float rows[3][4] = {
                {c, 0.0f, s, float(p.x - ox)}, {0.0f, p.scale, 0.0f, p.y}, {-s, 0.0f, c, float(p.z - oz)}};
            std::copy(&rows[0][0], &rows[0][0] + 12, &in.transform[0][0]);
            instances.push_back(std::move(in));
        }
    }

    // A level-1 cell's site: what stands there (large), its small things, and where it keeps boulders off.
    struct Site
    {
        enum class Kind
        {
            None,
            Village,
            Ruins,
            Circle
        };
        Kind kind = Kind::None;
        double x = 0.0;
        double z = 0.0;
        double radius = 0.0;
        float facing = 0.0f; // a village: the yaw its square faces
        std::vector<Placed> large;
        std::vector<Placed> small;
    };

    Site MakeSite(i32 cx, i32 cz) const
    {
        Site site;
        Dice dice(HashCell(cx, cz, kSiteLevel, mSeed, 0x51735u));
        const double size = kCellSize * 2.0;
        const bool centre = cx == mCentreX && cz == mCentreZ;
        const float pick = dice.Next();
        site.kind = centre || pick < 0.42f ? Site::Kind::Village
                    : pick < 0.6f          ? Site::Kind::Ruins
                    : pick < 0.7f          ? Site::Kind::Circle
                                           : Site::Kind::None;
        site.x = (double(cx) + 0.5) * size + double(dice.Range(-150.0f, 150.0f)) * (centre ? 0.0 : 1.0);
        site.z = (double(cz) + 0.5) * size + double(dice.Range(-150.0f, 150.0f)) * (centre ? 0.0 : 1.0);
        // Keep off the landmarks of the level-2 cells around it.
        std::vector<Footprint> landmarks;
        const i32 lx = i32(std::floor(site.x / (kCellSize * 4.0)));
        const i32 lz = i32(std::floor(site.z / (kCellSize * 4.0)));
        for (i32 z = lz - 1; z <= lz + 1; ++z)
        {
            for (i32 x = lx - 1; x <= lx + 1; ++x)
            {
                std::vector<Placed> ignored;
                Landmark(x, z, ignored, &landmarks);
            }
        }
        for (const Footprint& f : landmarks)
        {
            if (std::hypot(f.x - site.x, f.z - site.z) < f.radius + 70.0)
            {
                site.kind = centre ? site.kind : Site::Kind::None;
            }
        }
        switch (site.kind)
        {
        case Site::Kind::Village: Village(site, dice); break;
        case Site::Kind::Ruins: Ruins(site, dice); break;
        case Site::Kind::Circle:
            site.radius = 16.0;
            site.large.push_back({Prop::StoneCircle, site.x, site.z, 0.0f, dice.Range(0.0f, 2.0f * kPi), 1.0f});
            break;
        case Site::Kind::None: break;
        }
        return site;
    }

private:
    // A village: houses round a paved square with a well, a barn, fences, and its small things about them.
    void Village(Site& site, Dice& dice) const
    {
        site.facing = dice.Range(0.0f, 2.0f * kPi);
        site.large.push_back({Prop::Square, site.x, site.z, 0.0f, site.facing, 1.0f});
        site.large.push_back({Prop::Well, site.x, site.z, 0.04f, site.facing, 1.0f});
        const u32 houses = 7 + dice.Below(6);
        const double ring = std::max(kSquareSize * 0.5 + 9.0, 2.6 * double(houses)); // room for each
        double reach = ring;
        for (u32 h = 0; h < houses; ++h)
        {
            const float a = site.facing + 2.0f * kPi * (float(h) + dice.Range(-0.15f, 0.15f)) / float(houses);
            const double r = ring + double(dice.Range(0.0f, 7.0f)) + (h % 2 == 1 ? 4.0 : 0.0);
            const double x = site.x + std::sin(a) * r;
            const double z = site.z + std::cos(a) * r;
            const u32 prop = Prop::House0 + dice.Below(kHouseVariants);
            // Facing the square: its +z (the door) towards the centre.
            site.large.push_back({prop, x, z, 0.0f, a + kPi + dice.Range(-0.12f, 0.12f), 1.0f});
            reach = std::max(reach, r + 8.0);
            // Its small things: barrels and crates by the door, a log pile at the back, a cart sometimes.
            const float door = a + kPi;
            const double fx = x + std::sin(door) * 4.8;
            const double fz = z + std::cos(door) * 4.8;
            const float side = dice.Chance(0.5f) ? 1.0f : -1.0f;
            for (u32 k = 0; k < 1 + dice.Below(3); ++k)
            {
                const double ox = fx + std::cos(door) * side * (2.0 + 0.8 * k) + dice.Range(-0.2f, 0.2f);
                const double oz = fz - std::sin(door) * side * (2.0 + 0.8 * k) + dice.Range(-0.2f, 0.2f);
                site.small.push_back({dice.Chance(0.55f) ? Prop::Barrel : Prop::Crate, ox, oz, 0.0f,
                                      dice.Range(0.0f, 2.0f * kPi), dice.Range(0.9f, 1.1f)});
            }
            if (dice.Chance(0.6f))
            {
                site.small.push_back({Prop::LogPile, x - std::sin(door) * 5.5, z - std::cos(door) * 5.5, 0.0f,
                                      door + dice.Range(-0.3f, 0.3f), 1.0f});
            }
            if (dice.Chance(0.25f))
            {
                site.small.push_back({Prop::Cart, fx + std::cos(door) * -side * 3.5, fz - std::sin(door) * -side * 3.5,
                                      0.0f, door + dice.Range(0.8f, 2.2f), 1.0f});
            }
        }
        // A barn outside the ring, fences off it, a wayside cross by the way in, hay by the barn.
        const float barnAngle = site.facing + dice.Range(0.0f, 2.0f * kPi);
        const double barnR = reach + 12.0;
        const double bx = site.x + std::sin(barnAngle) * barnR;
        const double bz = site.z + std::cos(barnAngle) * barnR;
        site.large.push_back({Prop::Barn, bx, bz, 0.0f, barnAngle + kPi, 1.0f});
        for (u32 k = 0; k < 5; ++k)
        {
            const float a = barnAngle + 0.5f + float(k) * 0.18f;
            site.small.push_back(
                {Prop::HayBale, bx + std::sin(a) * 11.0, bz + std::cos(a) * 11.0, 0.0f, dice.Range(0.0f, kPi), 1.0f});
        }
        const u32 fences = 2 + dice.Below(3);
        for (u32 f = 0; f < fences; ++f)
        {
            const float a = site.facing + dice.Range(0.0f, 2.0f * kPi);
            const double r = reach + 4.0 + dice.Range(0.0f, 6.0f);
            const u32 segments = 4 + dice.Below(6);
            for (u32 k = 0; k < segments; ++k)
            {
                const float b = a + float(k) * float(4.1 / r);
                site.small.push_back({Prop::Fence, site.x + std::sin(b) * r, site.z + std::cos(b) * r, 0.0f,
                                      b + dice.Range(-0.04f, 0.04f), 1.0f}); // along the arc
            }
        }
        const float wayIn = site.facing + kPi * 0.25f;
        site.small.push_back({Prop::WaysideCross, site.x + std::sin(wayIn) * (reach + 6.0),
                              site.z + std::cos(wayIn) * (reach + 6.0), 0.0f, wayIn, 1.0f});
        // Trees about it, off the barn's side.
        const u32 trees = 3 + dice.Below(4);
        for (u32 t = 0; t < trees; ++t)
        {
            const float a = barnAngle + kPi * 0.5f + float(t) * (kPi / float(trees)) + dice.Range(-0.2f, 0.2f);
            const double r = reach + 6.0 + dice.Range(0.0f, 10.0f);
            site.large.push_back({dice.Chance(0.7f) ? Prop::Broadleaf0 : Prop::Broadleaf1, site.x + std::sin(a) * r,
                                  site.z + std::cos(a) * r, 0.0f, dice.Range(0.0f, 2.0f * kPi),
                                  dice.Range(0.85f, 1.2f)});
        }
        site.radius = barnR + 16.0;
    }

    // Ruins: a colonnade and broken walls round it, rubble stones about.
    void Ruins(Site& site, Dice& dice) const
    {
        const float yaw = dice.Range(0.0f, 2.0f * kPi);
        site.large.push_back({Prop::Colonnade, site.x, site.z, 0.0f, yaw, 1.0f});
        const u32 walls = 2 + dice.Below(3);
        for (u32 w = 0; w < walls; ++w)
        {
            const float a = yaw + kPi * 0.5f + float(w) * 1.7f + dice.Range(-0.3f, 0.3f);
            const double r = 20.0 + dice.Range(0.0f, 10.0f);
            site.large.push_back({dice.Chance(0.5f) ? Prop::RuinWall0 : Prop::RuinWall1, site.x + std::sin(a) * r,
                                  site.z + std::cos(a) * r, 0.0f, a + dice.Range(-0.4f, 0.4f), 1.0f});
        }
        for (u32 k = 0; k < 24; ++k)
        {
            const float a = dice.Range(0.0f, 2.0f * kPi);
            const double r = 6.0 + dice.Range(0.0f, 28.0f);
            site.small.push_back({Prop::Boulder0 + dice.Below(3), site.x + std::sin(a) * r, site.z + std::cos(a) * r,
                                  -0.05f, dice.Range(0.0f, 2.0f * kPi), dice.Range(0.25f, 0.6f)});
        }
        site.radius = 45.0;
    }

    // A level-2 cell's landmark (a tower, a windmill, crags, or none): its props and footprints.
    void Landmark(i32 cx, i32 cz, std::vector<Placed>& placed, std::vector<Footprint>* footprints) const
    {
        Dice dice(HashCell(cx, cz, kLandmarkLevel, mSeed, 0x1A2D3u));
        const double size = kCellSize * 4.0;
        const double x = (double(cx) + 0.5) * size + double(dice.Range(-330.0f, 330.0f));
        const double z = (double(cz) + 0.5) * size + double(dice.Range(-330.0f, 330.0f));
        const float pick = dice.Next();
        // None over the village the camera starts in.
        const double centreX = (double(mCentreX) + 0.5) * kCellSize * 2.0;
        const double centreZ = (double(mCentreZ) + 0.5) * kCellSize * 2.0;
        if (std::hypot(x - centreX, z - centreZ) < 180.0)
        {
            return;
        }
        auto add = [&](u32 prop, double px, double pz, float yaw, double radius)
        {
            placed.push_back({prop, px, pz, 0.0f, yaw, 1.0f});
            if (footprints)
            {
                footprints->push_back({px, pz, radius});
            }
        };
        if (pick < 0.22f)
        {
            add(Prop::RoundTower, x, z, dice.Range(0.0f, 2.0f * kPi), 12.0);
        }
        else if (pick < 0.4f)
        {
            add(Prop::BellTower, x, z, dice.Range(0.0f, 2.0f * kPi), 10.0);
        }
        else if (pick < 0.58f)
        {
            add(Prop::Windmill, x, z, dice.Range(-0.5f, 0.5f), 10.0);
        }
        else if (pick < 0.8f)
        {
            const u32 crags = 1 + dice.Below(3);
            for (u32 k = 0; k < crags; ++k)
            {
                const float a = dice.Range(0.0f, 2.0f * kPi);
                const double r = k == 0 ? 0.0 : 35.0 + dice.Range(0.0f, 25.0f);
                const u32 prop = dice.Chance(0.5f) ? Prop::Crag0 : Prop::Crag1;
                placed.push_back({prop, x + std::sin(a) * r, z + std::cos(a) * r, -1.5f, dice.Range(0.0f, 2.0f * kPi),
                                  dice.Range(0.8f, 1.25f)});
                if (footprints)
                {
                    footprints->push_back({x + std::sin(a) * r, z + std::cos(a) * r, 30.0});
                }
            }
        }
    }

    // Boulder fields over a level-1 cell: where a slow noise is high, off the site and the landmarks.
    void Boulders(i32 cx, i32 cz, const Site& site, std::vector<Placed>& placed) const
    {
        Dice dice(HashCell(cx, cz, kSiteLevel, mSeed, 0xB0B0u));
        const double size = kCellSize * 2.0;
        std::vector<Footprint> landmarks;
        std::vector<Placed> ignored;
        Landmark(i32(std::floor(cx / 2.0)), i32(std::floor(cz / 2.0)), ignored, &landmarks);
        const u32 candidates = u32(380.0f * mDensity);
        for (u32 i = 0; i < candidates && placed.size() < 440; ++i)
        {
            const double x = (double(cx) + double(dice.Next())) * size;
            const double z = (double(cz) + double(dice.Next())) * size;
            const float field = Fbm3(float3(float(x / 420.0), 0.5f, float(z / 420.0)), 3, mSeed + 17u);
            const float keep = dice.Next();
            if (keep > (field - 0.42f) * 3.2f)
            {
                continue;
            }
            if (site.kind != Site::Kind::None && std::hypot(x - site.x, z - site.z) < site.radius)
            {
                continue;
            }
            bool clear = true;
            for (const Footprint& f : landmarks)
            {
                clear = clear && std::hypot(x - f.x, z - f.z) > f.radius + 4.0;
            }
            if (!clear)
            {
                continue;
            }
            const float grown = dice.Chance(0.15f) ? 2.2f : 1.3f;
            const float scale = dice.Range(0.7f, 1.0f) * grown;
            placed.push_back(
                {Prop::Boulder0 + dice.Below(3), x, z, -0.12f * scale, dice.Range(0.0f, 2.0f * kPi), scale});
        }
    }

    // Woods over a level-1 cell: groves where another slow noise is high, a lone tree now and then in the fields.
    void Woods(i32 cx, i32 cz, const Site& site, std::vector<Placed>& placed) const
    {
        constexpr u32 kMostTrees = 300;
        Dice dice(HashCell(cx, cz, kSiteLevel, mSeed, 0x7AEEu));
        const double size = kCellSize * 2.0;
        std::vector<Footprint> landmarks;
        std::vector<Placed> ignored;
        Landmark(i32(std::floor(cx / 2.0)), i32(std::floor(cz / 2.0)), ignored, &landmarks);
        const u32 candidates = u32(1400.0f * mDensity);
        u32 trees = 0;
        for (u32 i = 0; i < candidates && trees < kMostTrees; ++i)
        {
            const double x = (double(cx) + double(dice.Next())) * size;
            const double z = (double(cz) + double(dice.Next())) * size;
            const float wood = Fbm3(float3(float(x / 350.0), 2.5f, float(z / 350.0)), 4, mSeed + 41u);
            const bool grove = dice.Next() < (wood - 0.52f) * 5.0f;
            const bool lone = dice.Next() < 0.004f;
            if (!grove && !lone)
            {
                continue;
            }
            if (site.kind != Site::Kind::None && std::hypot(x - site.x, z - site.z) < site.radius + 6.0)
            {
                continue;
            }
            const bool clear = std::ranges::all_of(landmarks, [&](const Footprint& f)
                                                   { return std::hypot(x - f.x, z - f.z) > f.radius + 6.0; });
            if (!clear)
            {
                continue;
            }
            const u32 kind = dice.Chance(wood > 0.62f ? 0.55f : 0.2f) ? Prop::Conifer
                             : dice.Chance(0.5f)                      ? Prop::Broadleaf0
                                                                      : Prop::Broadleaf1;
            placed.push_back({kind, x, z, 0.0f, dice.Range(0.0f, 2.0f * kPi), dice.Range(0.8f, 1.25f)});
            ++trees;
        }
    }

    // A level-0 cell: the small things of its level-1 cell's site that stand in it, stones scattered in the grass,
    // and now and then hay in a field.
    void SmallThings(i32 cx, i32 cz, std::vector<Placed>& placed) const
    {
        const double x0 = double(cx) * kCellSize;
        const double z0 = double(cz) * kCellSize;
        const Site site = MakeSite(i32(std::floor(cx / 2.0)), i32(std::floor(cz / 2.0)));
        for (const Placed& p : site.small)
        {
            if (p.x >= x0 && p.x < x0 + kCellSize && p.z >= z0 && p.z < z0 + kCellSize)
            {
                placed.push_back(p);
            }
        }
        Dice dice(HashCell(cx, cz, kSmallLevel, mSeed, 0x5A11u));
        const u32 stones = u32(dice.Range(20.0f, 90.0f) * mDensity);
        for (u32 i = 0; i < stones; ++i)
        {
            const double x = x0 + double(dice.Next()) * kCellSize;
            const double z = z0 + double(dice.Next()) * kCellSize;
            if (site.kind == Site::Kind::Village && std::hypot(x - site.x, z - site.z) < site.radius - 10.0)
            {
                continue;
            }
            placed.push_back(
                {Prop::Boulder0 + dice.Below(3), x, z, -0.04f, dice.Range(0.0f, 2.0f * kPi), dice.Range(0.18f, 0.45f)});
        }
        std::vector<Footprint> landmarks;
        std::vector<Placed> ignored;
        Landmark(i32(std::floor(cx / 4.0)), i32(std::floor(cz / 4.0)), ignored, &landmarks);
        const double hayX = x0 + double(dice.Range(30.0f, 226.0f));
        const double hayZ = z0 + double(dice.Range(30.0f, 226.0f));
        const bool clear = std::ranges::all_of(landmarks, [&](const Footprint& f)
                                               { return std::hypot(hayX - f.x, hayZ - f.z) > f.radius + 40.0; });
        if (dice.Chance(0.12f) && site.kind == Site::Kind::None && clear)
        {
            const double x = hayX;
            const double z = hayZ;
            const u32 bales = 4 + dice.Below(9);
            for (u32 k = 0; k < bales; ++k)
            {
                placed.push_back({Prop::HayBale, x + double(dice.Range(-25.0f, 25.0f)),
                                  z + double(dice.Range(-25.0f, 25.0f)), 0.0f, dice.Range(0.0f, kPi),
                                  dice.Range(0.95f, 1.05f)});
            }
        }
    }

    u32 mSeed;
    float mDensity;
    i32 mCentreX;
    i32 mCentreZ;
};

// --- The meadow ----------------------------------------------------------------------------------

float WrappedNoise(float x, float y, int period, u32 seed)
{
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    auto wrap = [&](int v) { return ((v % period) + period) % period; };
    const int x0 = int(fx);
    const int y0 = int(fy);
    const float tx = Smooth(x - fx);
    const float ty = Smooth(y - fy);
    const float a = Hash3(wrap(x0), wrap(y0), 0, seed);
    const float b = Hash3(wrap(x0 + 1), wrap(y0), 0, seed);
    const float c = Hash3(wrap(x0), wrap(y0 + 1), 0, seed);
    const float d = Hash3(wrap(x0 + 1), wrap(y0 + 1), 0, seed);
    return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
}

float WrappedFbm(float u, float v, int cells, int octaves, u32 seed)
{
    float sum = 0.0f;
    float amplitude = 0.5f;
    float total = 0.0f;
    for (int o = 0; o < octaves; ++o)
    {
        const int period = cells << o;
        sum += WrappedNoise(u * float(period), v * float(period), period, seed + u32(o) * 977u) * amplitude;
        total += amplitude;
        amplitude *= 0.5f;
    }
    return sum / total;
}

u32 PackTexel(float r, float g, float b, float a)
{
    auto byte = [](float v) { return u32(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)); };
    return byte(r) | byte(g) << 8 | byte(b) << 16 | byte(a) << 24;
}

float EncodeSrgb(float c)
{
    c = std::clamp(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

// Grass seen from above: patches of lush, dry and dark green, blades as fine streaks (their slopes the normal map),
// bare earth where the patches thin, and specks of clover and flowers. Repeats seamlessly.
MaterialTextures MakeMeadowTextures(u32 size)
{
    MaterialTextures t;
    t.name = "Meadow";
    t.width = size;
    t.height = size;
    std::vector<float> height(size_t(size) * size);
    std::vector<float3> color(height.size());
    std::vector<float> roughness(height.size());
    const float3 lush{0.075f, 0.14f, 0.035f};
    const float3 dry{0.2f, 0.19f, 0.07f};
    const float3 dark{0.04f, 0.075f, 0.02f};
    const float3 earth{0.17f, 0.12f, 0.075f};
    ParallelFor(int(size),
                [&](int row)
                {
                    const u32 y = u32(row);
                    for (u32 x = 0; x < size; ++x)
                    {
                        const float u = (float(x) + 0.5f) / float(size);
                        const float v = (float(y) + 0.5f) / float(size);
                        const float patches = WrappedFbm(u, v, 8, 5, 11u);
                        const float dryness = WrappedFbm(u, v, 12, 4, 23u);
                        // Blades: streaky noise, finer along one axis, in two crossing directions.
                        const float blades = 0.6f * WrappedFbm(u, v * 0.25f + u * 0.1f, 384, 2, 31u) +
                                             0.4f * WrappedFbm(u * 0.3f + v * 0.2f, v, 512, 2, 37u);
                        float3 c = hlsl::lerp(dark, lush, std::clamp(patches * 1.3f - 0.15f, 0.0f, 1.0f));
                        c = hlsl::lerp(c, dry, std::clamp((dryness - 0.52f) * 2.5f, 0.0f, 0.5f));
                        const float bare = std::clamp((0.3f - patches) * 6.0f, 0.0f, 1.0f) * (1.0f - blades);
                        c = hlsl::lerp(c, earth, bare);
                        c = c * (0.7f + 0.6f * blades);
                        // Specks: a few texels per fine cell lit white or yellow.
                        const int sx = int(u * 160.0f);
                        const int sy = int(v * 160.0f);
                        const float speck = Hash3(sx % 160, sy % 160, 7, 41u);
                        if (speck > 0.985f && bare < 0.5f)
                        {
                            const float fu = u * 160.0f - float(sx) - 0.5f;
                            const float fv = v * 160.0f - float(sy) - 0.5f;
                            if (fu * fu + fv * fv < 0.06f)
                            {
                                c = speck > 0.993f ? float3(0.7f, 0.6f, 0.12f) : float3(0.72f, 0.72f, 0.66f);
                            }
                        }
                        const size_t i = size_t(y) * size + x;
                        color[i] = c;
                        height[i] = blades * 0.0035f + patches * 0.002f;
                        roughness[i] = 0.82f + 0.15f * blades;
                    }
                });
    t.color.resize(height.size());
    t.surface.resize(height.size());
    auto heightAt = [&](int x, int y)
    { return height[size_t((y + int(size)) % int(size)) * size + size_t((x + int(size)) % int(size))]; };
    for (u32 y = 0; y < size; ++y)
    {
        for (u32 x = 0; x < size; ++x)
        {
            const size_t i = size_t(y) * size + x;
            const float du = (heightAt(int(x) + 1, int(y)) - heightAt(int(x) - 1, int(y))) * float(size) * 0.5f;
            const float dv = (heightAt(int(x), int(y) + 1) - heightAt(int(x), int(y) - 1)) * float(size) * 0.5f;
            const float3 n = hlsl::normalize(float3(-du, -dv, 1.0f));
            t.color[i] = PackTexel(EncodeSrgb(color[i].x), EncodeSrgb(color[i].y), EncodeSrgb(color[i].z), 1.0f);
            t.surface[i] = PackTexel(n.x * 0.5f + 0.5f, n.y * 0.5f + 0.5f, roughness[i], 0.0f);
        }
    }
    return t;
}

} // namespace

SceneDesc MakePropWorld(const PropWorldOptions& options)
{
    SceneDesc scene;
    scene.name = "prop_world";
    AddPalette(scene);
    const Detail detail{std::clamp(options.detail, 0.05f, 2.0f)};

    // The world: its extent in level-0 cells, about the origin.
    // (A multiple of 8 level-0 cells: both halves a whole number of level-2 cells.)
    const u32 cells = std::max((u32(std::ceil(double(options.sizeKm) * 1000.0 / kCellSize)) + 7u) & ~7u, 8u);
    auto world = std::make_shared<WorldDesc>();
    world->name = "prop_world";
    world->cellSize = kCellSize;
    // HLODs (when asked: PropWorldOptions::hlod) for the villages', woods' and boulder fields' cells only, which hold
    // most instances: their coarse levels merged (0.8 m: shown from some 900 m at 1080 lines). The small props near
    // the camera keep instancing's sharing (an HLOD of theirs would hold each prop's own triangles) and leave the TLAS
    // once smaller than a pixel or two.
    world->levels = {{.loadDistance = 500.0f, .maxInstancesPerCell = 256},
                     {.loadDistance = 1600.0f, .maxInstancesPerCell = 768, .hlodError = 0.8f},
                     {.loadDistance = 5000.0f, .maxInstancesPerCell = 4}};
    // The bound (every cell within reach at its level's most: 72k) is five times what the world loads anywhere (16k
    // in the middle of a large one): twice that is room enough, and keeps the TLAS and the instance tables smaller.
    world->instanceCapacity = 32768;
    world->minCellX = world->minCellZ = -i32(cells / 2);
    world->maxCellX = world->maxCellZ = i32(cells / 2);
    world->hysteresis = 1.25f;
    world->materialBase.assign(kPropCount, 0); // every prop's parts name palette entries
    world->dropPixels = options.dropPixels;

    // The meshes, clustered (in parallel).
    std::vector<PropMesh> meshes(kPropCount);
    ParallelFor(int(kPropCount), [&](int i) { meshes[size_t(i)] = MakeProp(u32(i), detail); });
    const std::shared_ptr<ClusterGeometry> geometry = BuildClusterGeometry(
        u32(kPropCount),
        [&](u32 i, std::vector<ClusterMeshPart>& parts)
        {
            for (const auto& [material, part] : meshes[i].parts)
            {
                parts.push_back({.positions = part.positions, .indices = part.indices, .material = material});
            }
            return meshes[i].name;
        });
    // The village by the world's centre (in the level-1 cell south-west of the origin), which the camera looks over.
    constexpr i32 kCentreSite = -1;
    auto source = std::make_shared<PropWorldSource>(options, kCentreSite, kCentreSite);
    world->source = source;
    // The HLODs are made at load for every cell and kept with the meshes (97 MB at 4 km): a larger world goes without
    // them, as they would have to be made with the cells.
    constexpr float kHlodMostKm = 8.0f;
    if (options.hlod && options.sizeKm > kHlodMostKm)
    {
        AIR_LOG(Info, "World", "prop_world: no HLODs past {} km (they are made at load for every cell)", kHlodMostKm);
    }
    else if (options.hlod)
    {
        const std::filesystem::path cache =
            options.hlodCached ? SceneAssetsDirectory() / "prop_world_hlod" /
                                     std::format("prop_world-{:g}km-detail{:g}-density{:g}-seed{}.hlod", options.sizeKm,
                                                 detail.scale, options.density, options.seed)
                               : std::filesystem::path();
        AddWorldHlods(*world, *geometry, cache, nullptr);
    }
    scene.clusterGeometry = geometry;
    scene.world = world;

    // The meadow: tiles of a textured quad over the extent and 16 km beyond it on every side (the horizon of an eye
    // 20 m up), 8 x 8 of them so that a hit's object-space coordinates stay within a tile's.
    scene.textureSets.push_back(MakeMeadowTextures(detail.scale >= 0.75f ? 2048u : 256u));
    const u32 meadow = AddMaterial(
        scene, {.name = "Meadow", .baseColor = {1.0f, 1.0f, 1.0f}, .roughness = 1.0f, .metallic = 1.0f, .textures = 0});
    const float extent = float(double(cells) * kCellSize) + 32000.0f;
    const float tile = extent / 8.0f;
    const float repeat = 24.0f; // metres per texture repeat: a tile holds a whole number of them
    Mesh ground = MakeQuad("MeadowTile", {-tile * 0.5f, 0.0f, tile * 0.5f}, {tile * 0.5f, 0.0f, tile * 0.5f},
                           {tile * 0.5f, 0.0f, -tile * 0.5f}, {-tile * 0.5f, 0.0f, -tile * 0.5f}, {0.0f, 1.0f, 0.0f});
    const float repeats = std::round(tile / repeat);
    for (gpu::Vertex& v : ground.vertices)
    {
        v.u *= repeats;
        v.v *= repeats;
    }
    const u32 groundMesh = AddMesh(scene, std::move(ground));
    for (u32 j = 0; j < 8; ++j)
    {
        for (u32 i = 0; i < 8; ++i)
        {
            Instance& in = AddInstance(scene, std::format("Meadow{}_{}", i, j), groundMesh, meadow);
            SetTransform(in,
                         {-extent * 0.5f + tile * (float(i) + 0.5f), 0.0f, -extent * 0.5f + tile * (float(j) + 0.5f)});
        }
    }

    // The camera: at the edge of the central village's square, across it to the houses.
    const PropWorldSource::Site site = source->MakeSite(kCentreSite, kCentreSite);
    const float3 centre(float(site.x), 0.0f, float(site.z));
    const float3 back(std::sin(site.facing + 0.5f), 0.0f, std::cos(site.facing + 0.5f));
    LookAt(scene.camera, centre + back * 9.5f + float3(0.0f, 1.7f, 0.0f),
           centre - back * 30.0f + float3(0.0f, 3.2f, 0.0f));
    scene.camera.verticalFov = 0.9f;
    scene.camera.ev100 = 14.2f;
    scene.sky = {.physical = true, .sunElevation = 34.0f, .sunAzimuth = 128.0f, .aerosolDepth = 0.09f};
    return scene;
}

} // namespace air::scenes
