// The procedural cumulus behind BuildCloudVolume (docs/architecture.md §8.10).
//
// A field of single clouds, made after photographs of real cumulus (humilis, mediocris, congestus): level bases at the
// condensation level, crisp outlines of round bulges at every scale with creases between, many small clouds and few
// large ones gathered into fields. Candidates lie on jittered grids of four sizes (from a few hundred metres to two
// kilometres across), each with a rank lowered where a regional field of gradient noise (12.8 to 3.2 km) is moist,
// so that they gather into fields with clear sky between; they are taken in that order until the requested fraction
// of the tile lies under them. A cloud is a heap of turrets (rising thermals side by side, the tallest near its
// middle), its height to width following a field of cloud types, from humilis (wider than tall) through mediocris to
// congestus; bubbles cover the turrets and smaller bubbles the bubbles, down to a little over a texel (a thermal's
// rising bubbles at every scale, Bouthors and Neyret 2004). Where the type is most convective, a share of the large
// ones (Clouds::towering) grow into congestus: over a broader body a column of thermals some three quarters as wide
// climbs 2.2 to 4.8 km, one or two lower ones beside it. The base texels hold the distance into the union of those
// parts, cut flat at the base and leaned by the wind's shear, in slices of 25 m up to 2 km over the base and thicker
// above (the columns' bubbles are larger); a periodic grid of finer cellular noise (1.024 km, 25 to the tile) erodes
// the fringe at render time (CloudLookup.hlsli) into the finer cauliflower, and the lookup sharpens the distance into
// crisp outlines over even interiors. The tile (25.6 km) repeats too far away to show from the ground. Everything is
// deterministic in the seed.

#include "air/renderer/Clouds.h"

#include "ParallelFor.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <vector>

namespace air::renderer
{
namespace
{

using detail::ParallelFor;

constexpr u32 kGridXZ = 1024;         // base voxels across the tile
constexpr float kVoxel = 25.0f;       // their width at scale 1, metres: a 25.6 km tile
constexpr float kVoxelHeight = 25.0f; // their height at scale 1 in the lowest kHeapTop
constexpr u32 kCellXZ = 8;            // base voxels per majorant cell (200 m)
constexpr u32 kCellY = 4;             // kVoxelHeight per majorant cell in height (100 m)
// The fair-weather cumulus' tops stay within this of the base (metres at scale 1): the shear leans them over it, and
// above it only the towers of congestus rise, in slices growing by kSliceGrowth metres a metre (25 m at 2 km, 85 m at
// 5 km): their bubbles are hundreds of metres, and the layer up to 6.5 km takes 142 slices instead of 200.
constexpr float kHeapTop = 2000.0f;
constexpr float kSliceGrowth = 0.02f;
// The smallest bubble, of a slice's height (28 m in the lowest kHeapTop): the base's distance interpolates a little
// over a texel.
constexpr float kMinBubble = 1.12f;
constexpr u32 kDetailGrid = 128;         // detail voxels along each axis
constexpr float kDetailPeriod = 1024.0f; // metres at scale 1 (the tile is 25 of them): detail voxels of 8 m
// How deep the detail erodes the fringe of the parts' distance, and the sharpening after it: the base's texels of 25 m
// cannot hold a crisp outline (a steeper distance showed their grid as contours), the detail's cellular noise of 8 m
// texels carves it. At 0.4 and 5 the outlines came out as soft cotton; sharper than 10, the base's 8 bits stepped.
constexpr float kDetailStrength = 0.6f;
constexpr float kSharpness = 10.0f;

// "lowbias32" integer hash (Wellons).
u32 Hash(u32 x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

u32 Hash(int x, int y, int z, u32 seed)
{
    return Hash(u32(x) ^ Hash(u32(y) ^ Hash(u32(z) ^ Hash(seed))));
}

float Unit(u32 h)
{
    return float(h >> 8) * (1.0f / 16777216.0f);
}

int Wrap(int i, int period)
{
    const int m = i % period;
    return m < 0 ? m + period : m;
}

float Saturate(float v)
{
    return std::clamp(v, 0.0f, 1.0f);
}

float Smoothstep(float a, float b, float v)
{
    const float t = Saturate((v - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

float Fade(float t)
{
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

// 2D gradient noise (about -0.7..0.7) on unit cells, repeating every `period` cells.
float Perlin(float x, float z, int period, u32 seed)
{
    const float fx = std::floor(x);
    const float fz = std::floor(z);
    const int x0 = int(fx);
    const int z0 = int(fz);
    const float tx = x - fx;
    const float tz = z - fz;
    float corner[2][2];
    for (int dz = 0; dz < 2; ++dz)
    {
        for (int dx = 0; dx < 2; ++dx)
        {
            const float angle = 6.28318530718f * Unit(Hash(Wrap(x0 + dx, period), 0, Wrap(z0 + dz, period), seed));
            corner[dz][dx] = std::cos(angle) * (tx - float(dx)) + std::sin(angle) * (tz - float(dz));
        }
    }
    const float u = Fade(tx);
    const float v = Fade(tz);
    const float a = corner[0][0] + (corner[0][1] - corner[0][0]) * u;
    const float b = corner[1][0] + (corner[1][1] - corner[1][0]) * u;
    return a + (b - a) * v;
}

// Distance (0..1) from a point to the nearest of one random point per unit cell, repeating every
// `period` cells in x and z, and every periodY cells in y (0: not in y).
float Worley(float x, float y, float z, int period, int periodY, u32 seed)
{
    const int cx = int(std::floor(x));
    const int cy = int(std::floor(y));
    const int cz = int(std::floor(z));
    float best = 8.0f;
    for (int dz = -1; dz <= 1; ++dz)
    {
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int ix = cx + dx;
                const int iy = cy + dy;
                const int iz = cz + dz;
                const u32 h = Hash(Wrap(ix, period), periodY > 0 ? Wrap(iy, periodY) : iy, Wrap(iz, period), seed);
                const float px = float(ix) + Unit(h) - x;
                const float py = float(iy) + Unit(Hash(h + 1u)) - y;
                const float pz = float(iz) + Unit(Hash(h + 2u)) - z;
                best = std::min(best, px * px + py * py + pz * pz);
            }
        }
    }
    return std::min(std::sqrt(best), 1.0f);
}

// How moist the air is over the tile's (u, w) in [0, 1)^2, about -0.5..0.5: fields of clouds and clear gaps, 12.8 to
// 3.2 km.
float Regional(float u, float w, u32 seed)
{
    float regional = 0.0f;
    float amplitude = 0.5f;
    for (int octave = 0, period = 2; octave < 3; ++octave, period *= 2)
    {
        regional += amplitude * Perlin(u * float(period), w * float(period), period, seed + u32(octave));
        amplitude *= 0.5f;
    }
    return regional;
}

// The cloud type over the tile: 0 stratocumulus, 0.5 cumulus, 1 congestus; fields of 12.8 to 3.2 km.
float CloudType(float u, float w, u32 seed)
{
    const float t =
        0.5f + 1.4f * Perlin(u * 2.0f, w * 2.0f, 2, seed + 51u) + 0.5f * Perlin(u * 8.0f, w * 8.0f, 8, seed + 52u);
    return Saturate(t);
}

// The base's slices in height (CloudLookup.hlsli CloudSlice): `height` metres each up to `linear` above the base,
// `height + growth (y - linear)` at a height y above that.
struct Slices
{
    float height = 0.0f;
    float linear = 0.0f;
    float growth = 0.0f;

    // The slice coordinate of a height (texel centres at whole numbers and a half), as the lookup computes it.
    float At(float y) const
    {
        const float above = y - linear;
        return above <= 0.0f ? y / height : linear / height + std::log(1.0f + growth * above / height) / growth;
    }
    // The height of a slice coordinate.
    float HeightOf(float s) const
    {
        const float above = s - linear / height;
        return above <= 0.0f ? s * height : linear + height * (std::exp(growth * above) - 1.0f) / growth;
    }
    // A slice's thickness at a height.
    float Thickness(float y) const { return height + growth * std::max(y - linear, 0.0f); }
};

// One cumulus: a heap of turrets on a flat base at the layer's bottom, covered in bubbles on bubbles; a congestus' also
// columns of rising bubbles over some of them. Metres within the tile (x, z) and above the base (y).
struct Tower
{
    float x = 0.0f; // from the cloud's centre
    float z = 0.0f;
    float radius = 0.0f;
    float height = 0.0f; // its turret's
    float top = 0.0f;    // a column of bubbles over the turret up to this height; 0: none
};
constexpr u32 kMaxTowers = 7;
constexpr float kWaist = 0.25f; // where a turret bulges widest, of its height
struct Cumulus
{
    float x = 0.0f;
    float z = 0.0f;
    float radius = 0.0f;      // its footprint's
    float height = 0.0f;      // its top above the base
    float rank = 0.0f;        // lower: taken first while the coverage grows
    float convection = -1.0f; // which large ones grow into congestus (the highest); negative: a small one
    u32 hash = 0;             // the seed of its bubbles
    bool congestus = false;
    u32 towerCount = 0;
    Tower towers[kMaxTowers];
};

// A part of a cloud in the tile's metres (x, z; y above the base): a turret (height > 0: a body that bulges a little
// above the base, a dome over it) or a bubble (a sphere).
struct Part
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float radius = 0.0f;
    float height = 0.0f;
    float outX = 0.0f; // a bubble's way out from its cloud's middle (horizontal, unit)
    float outZ = 0.0f;
    bool column = false; // of a congestus' column: fewer, smaller bubbles on it
};

// How far inside the part (metres, negative outside; about, near its surface) the point (x, y, z) lies.
float PartInside(const Part& part, float x, float y, float z)
{
    const float dx = x - part.x;
    const float dz = z - part.z;
    if (part.height <= 0.0f)
    {
        const float dy = y - part.y;
        return part.radius - std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    const float across = std::sqrt(dx * dx + dz * dz);
    const float waist = kWaist * part.height;
    if (y < waist)
    {
        const float below = 1.0f - y / waist;
        return part.radius * (1.0f - 0.15f * below * below) - across;
    }
    // The dome: an ellipsoid of the turret's radius across and the rest of its height up, its distance scaled by the
    // smaller of the two.
    const float up = part.height - waist;
    const float qx = across / part.radius;
    const float qy = (y - waist) / up;
    return (1.0f - std::sqrt(qx * qx + qy * qy)) * std::min(part.radius, up);
}

// The parts of one cloud: its turrets, bubbles over their domes and flanks (more towards the top), and on every bubble
// smaller ones over its upper, outer side, down to a little over a slice's height where they lie. Real cumulus are a
// thermal's rising bubbles at every scale, a cauliflower whose outline is round bulges with creases between (Bouthors
// and Neyret 2004 build them from such a hierarchy, after observing real clouds). A congestus' columns are stacks of
// such bubbles as wide as the column, its head the widest: the photographs' towers are domes on domes up to a
// cauliflower head, the creases between them filled with smaller bubbles.
void AddCloudParts(const Cumulus& c, const Slices& slices, std::vector<Part>& parts)
{
    const size_t maxParts = c.congestus ? 12000 : 1200;
    const size_t first = parts.size();
    auto minRadius = [&](float y) { return kMinBubble * slices.Thickness(y); };
    for (u32 i = 0; i < c.towerCount; ++i)
    {
        const Tower& t = c.towers[i];
        Part part;
        part.x = c.x + t.x;
        part.z = c.z + t.z;
        part.radius = t.radius;
        part.height = t.height;
        parts.push_back(part);
    }
    const size_t bubbles = parts.size();
    for (u32 i = 0; i < c.towerCount; ++i)
    {
        const Tower& t = c.towers[i];
        if (t.top <= t.height)
        {
            continue;
        }
        // The column: thermals side by side, one on its axis up to the column's top and others around it, a little
        // lower (domes stepping down from a broad head), each a stack of bubbles from a little below the turret's
        // dome up to its head, every bubble a sixth of its radius off the thermal's axis; the column leans a little
        // its own way (the shear leans them all). One stack as wide as the column made a smooth pillar; thermals
        // around it ending halfway up, a narrow neck under the head.
        const u32 h = Hash(c.hash + 7001u + i);
        const float leanAngle = 6.28318530718f * Unit(h);
        const float lean = 0.04f * Unit(Hash(h + 1u));
        const u32 thermals = 3u + Hash(h + 2u) % 2u;
        const float turn = Unit(Hash(h + 3u));
        for (u32 j = 0; j < thermals; ++j)
        {
            const u32 hj = Hash(h + 32u + j);
            float tx = t.x;
            float tz = t.z;
            float radius = 0.62f * t.radius;
            float top = t.top;
            if (j > 0)
            {
                const float angle = 6.28318530718f * (turn + (float(j) + 0.5f * Unit(hj)) / float(thermals - 1));
                const float out = t.radius * (0.42f + 0.1f * Unit(Hash(hj + 1u)));
                tx += out * std::cos(angle);
                tz += out * std::sin(angle);
                radius = t.radius * (0.45f + 0.1f * Unit(Hash(hj + 2u)));
                top = t.height + (t.top - t.height) * (0.72f + 0.26f * Unit(Hash(hj + 3u)));
            }
            const float head = radius * (1.05f + 0.2f * Unit(Hash(hj + 4u)));
            const float y0 = t.height - 0.3f * t.radius;
            const float y1 = std::max(top - head, y0);
            const u32 count = u32(std::lround((y1 - y0) / radius));
            for (u32 k = 0; k <= count; ++k)
            {
                const u32 hk = Hash(hj + 64u + k);
                const float y = count > 0 ? y0 + (y1 - y0) * float(k) / float(count) : y1;
                const float wobble = 0.15f * radius * Unit(Hash(hk + 1u));
                const float wobbleAngle = 6.28318530718f * Unit(Hash(hk + 2u));
                Part bubble;
                bubble.radius =
                    k == count ? head : radius * (0.85f + 0.2f * Unit(hk)) * (1.0f + 0.1f * float(k) / float(count));
                bubble.x = c.x + tx + lean * y * std::cos(leanAngle) + wobble * std::cos(wobbleAngle);
                bubble.y = y;
                bubble.z = c.z + tz + lean * y * std::sin(leanAngle) + wobble * std::sin(wobbleAngle);
                const float ox = bubble.x - c.x;
                const float oz = bubble.z - c.z;
                const float ol = std::max(std::sqrt(ox * ox + oz * oz), 1e-3f);
                bubble.outX = ox / ol;
                bubble.outZ = oz / ol;
                bubble.column = true;
                parts.push_back(bubble);
            }
        }
    }
    for (u32 i = 0; i < c.towerCount; ++i)
    {
        const Part t = parts[first + i];
        const float waist = kWaist * t.height;
        const float size = std::min(t.radius, t.height - waist);
        const u32 count = 10u + Hash(c.hash + 401u + i) % 5u;
        for (u32 k = 0; k < count && parts.size() - first < maxParts; ++k)
        {
            const u32 h = Hash(c.hash ^ Hash(1000u + i * 64u + k));
            // A point of the turret's surface: its azimuth, and the sine of its elevation from the waist (-0.7 low on
            // its flank .. 1 its top), evenly: real cumulus are widest low down, their flanks as bubbly as their tops
            // (bubbles gathered on the tops made mushrooms). Smaller towards the top.
            const float angle = 6.28318530718f * Unit(Hash(h + 1u));
            const float rise = -0.7f + 1.7f * Unit(Hash(h + 2u));
            const float radius = size * (0.28f + 0.22f * Unit(h)) * (1.0f - 0.35f * std::max(rise, 0.0f));
            const float up = rise >= 0.0f ? t.height - waist : waist;
            if (radius < minRadius(waist + up * rise))
            {
                continue;
            }
            const float flat = std::sqrt(std::max(1.0f - rise * rise, 0.0f));
            const float ca = std::cos(angle);
            const float sa = std::sin(angle);
            float nx = flat * ca / t.radius;
            float ny = rise / up;
            float nz = flat * sa / t.radius;
            const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
            nx /= nl;
            ny /= nl;
            nz /= nl;
            // Its middle under the surface by half its radius: half of it bulges out.
            Part bubble;
            bubble.radius = radius;
            bubble.x = t.x + t.radius * flat * ca - nx * 0.5f * radius;
            bubble.y = waist + up * rise - ny * 0.5f * radius;
            bubble.z = t.z + t.radius * flat * sa - nz * 0.5f * radius;
            const float ox = bubble.x - c.x;
            const float oz = bubble.z - c.z;
            const float ol = std::max(std::sqrt(ox * ox + oz * oz), 1e-3f);
            bubble.outX = ox / ol;
            bubble.outZ = oz / ol;
            parts.push_back(bubble);
        }
    }
    // Bubbles on the bubbles, breadth first.
    for (size_t i = bubbles; i < parts.size() && parts.size() - first < maxParts; ++i)
    {
        const Part parent = parts[i];
        if (parent.radius * 0.38f < minRadius(parent.y))
        {
            continue;
        }
        // A column's bubbles bear fewer and smaller ones: its domes stay whole under their cauliflower (as many
        // as on the heaps covered them in a froth of small bubbles).
        const u32 count = parent.column ? 4u + Hash(c.hash + u32(i - first) * 7919u) % 3u
                                        : 5u + Hash(c.hash + u32(i - first) * 7919u) % 4u;
        for (u32 k = 0; k < count && parts.size() - first < maxParts; ++k)
        {
            const u32 h = Hash(c.hash ^ Hash(u32(i - first) * 16u + k + 0x5bd1e995u));
            const float radius = parent.radius * (parent.column ? 0.3f + 0.12f * Unit(h) : 0.38f + 0.14f * Unit(h));
            if (radius < minRadius(parent.y))
            {
                continue;
            }
            // A way out of the parent, uniform over the sphere leaned upwards and a little outwards, never much below.
            const float cz = 2.0f * Unit(Hash(h + 1u)) - 1.0f;
            const float phi = 6.28318530718f * Unit(Hash(h + 2u));
            const float sz = std::sqrt(std::max(1.0f - cz * cz, 0.0f));
            float dx = sz * std::cos(phi) + 0.25f * parent.outX;
            float dy = cz + 0.45f;
            float dz = sz * std::sin(phi) + 0.25f * parent.outZ;
            float dl = std::sqrt(dx * dx + dy * dy + dz * dz);
            dx /= dl;
            dy /= dl;
            dz /= dl;
            if (dy < -0.25f)
            {
                dy = -0.25f;
                const float side = std::sqrt((1.0f - dy * dy) / std::max(dx * dx + dz * dz, 1e-6f));
                dx *= side;
                dz *= side;
            }
            Part bubble = parent;
            bubble.radius = radius;
            bubble.x = parent.x + dx * (parent.radius - 0.45f * radius);
            bubble.y = parent.y + dy * (parent.radius - 0.45f * radius);
            bubble.z = parent.z + dz * (parent.radius - 0.45f * radius);
            parts.push_back(bubble);
        }
    }
}

// A heap of turrets, the tallest near the middle, lower and narrower further out, more on larger clouds (rising
// thermals side by side: the outline from below is theirs).
void PlaceTurrets(Cumulus& c, float scale)
{
    const u32 h = c.hash;
    c.towerCount = std::min(kMaxTowers, 3u + (Hash(h + 5u) % 3u) + u32(c.radius / (400.0f * scale)));
    const float turn = Unit(Hash(h + 6u));
    for (u32 i = 0; i < c.towerCount; ++i)
    {
        const u32 ht = Hash(h + 16u + i);
        Tower& tower = c.towers[i];
        const float angle = 6.28318530718f * (turn + (float(i) + 0.7f * Unit(ht)) / float(c.towerCount - 1));
        const float out = i == 0 ? 0.15f * Unit(Hash(ht + 1u)) : 0.3f + 0.3f * Unit(Hash(ht + 1u));
        tower.radius = c.radius * (i == 0 ? 0.65f : 0.35f + 0.22f * Unit(Hash(ht + 2u)));
        tower.radius = std::min(tower.radius, c.radius * (1.0f - out));
        tower.x = out * c.radius * std::cos(angle);
        tower.z = out * c.radius * std::sin(angle);
        tower.height = c.height * (i == 0 ? 1.0f : (0.55f + 0.4f * Unit(Hash(ht + 3u))) * (1.0f - 0.4f * out));
        tower.top = 0.0f;
    }
}

// A large cumulus grown into congestus, after photographs of towering cumulus: a footprint 1.8 times as wide, a broad
// body of low turrets, from which a column some three quarters as wide climbs to 1.7 - 3 times the footprint's radius
// (2.2 to 4.8 km over the base at scale 1, within the layer), beside it one or two lower, narrower ones: towers over
// shoulders of lower ones, about as tall as wide to twice as tall. (Columns of a third of the footprint's width stood
// as rows of fingers; of 0.6 - 0.75 of a footprint 1.5 times as wide, 2 - 3.5 times its radius tall, as pillars beside
// the photographs' broad heads.) `depth`: the layer's thickness.
void MakeCongestus(Cumulus& c, float depth, float heapDepth, float scale)
{
    const u32 h = Hash(c.hash + 9001u);
    c.congestus = true;
    c.radius *= 1.8f;
    c.height = std::clamp(c.radius * (1.7f + 1.3f * Unit(h)), 2200.0f * scale, 4800.0f * scale);
    c.height = std::min(c.height, std::max(0.97f * depth - 300.0f * scale, 0.6f * depth));
    const float body = std::min({0.8f * c.radius, 1100.0f * scale, 0.97f * heapDepth, c.height});
    c.towerCount = std::min(kMaxTowers, 5u + Hash(h + 1u) % 3u);
    const u32 columns = 2u + Hash(h + 2u) % 2u; // the main one and one or two beside it
    const float turn = Unit(Hash(h + 3u));
    for (u32 i = 0; i < c.towerCount; ++i)
    {
        const u32 ht = Hash(h + 16u + i);
        Tower& tower = c.towers[i];
        const float angle = 6.28318530718f * (turn + (float(i) + 0.6f * Unit(ht)) / float(c.towerCount - 1));
        float out = 0.0f;
        if (i == 0)
        {
            out = 0.1f * Unit(Hash(ht + 1u));
            tower.radius = c.radius * (0.7f + 0.15f * Unit(Hash(ht + 2u)));
            tower.height = body;
            tower.top = c.height;
        }
        else if (i < columns)
        {
            out = 0.4f + 0.15f * Unit(Hash(ht + 1u));
            tower.radius = c.radius * (0.35f + 0.1f * Unit(Hash(ht + 2u)));
            tower.height = body * (0.75f + 0.25f * Unit(Hash(ht + 3u)));
            tower.top = std::max(c.height * (0.4f + 0.3f * Unit(Hash(ht + 4u))), tower.height);
        }
        else
        {
            out = 0.4f + 0.3f * Unit(Hash(ht + 1u));
            tower.radius = c.radius * (0.3f + 0.15f * Unit(Hash(ht + 2u)));
            tower.height = body * (0.5f + 0.4f * Unit(Hash(ht + 3u)));
            tower.top = 0.0f;
        }
        tower.radius = std::min(tower.radius, c.radius * (1.0f - out));
        tower.x = out * c.radius * std::cos(angle);
        tower.z = out * c.radius * std::sin(angle);
    }
}

u8 Texel(float value)
{
    return u8(std::lround(Saturate(value) * 255.0f));
}

} // namespace

CloudPhaseParams FitCloudPhase(float diameter)
{
    const double d = std::clamp(double(diameter), 5.0, 50.0);
    CloudPhaseParams p;
    p.gHg = float(std::exp(-0.0990567 / (d - 1.67154)));
    p.gDraine = float(std::exp(-2.20679 / (d + 3.91029) - 0.428934));
    p.alphaDraine = float(std::exp(3.62489 - 8.29288 / (d + 5.52825)));
    p.wDraine = float(std::exp(-0.599085 / (d - 0.641583) - 0.665888));
    return p;
}

// The threshold of the cirrus' noise (CirrusOpticalDepth in CloudLookup.hlsli) that the given fraction
// of the sky exceeds: the patches' noise is close to normal, mean 0.509 and deviation 0.172 (measured over
// 100 km).
float CirrusThreshold(float coverage)
{
    // The normal quantile by Acklam's rational approximation (relative error below 1.2e-9).
    const double p = std::clamp(1.0 - double(coverage), 1e-6, 1.0 - 1e-6);
    constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,  -2.759285104469687e+02,
                            1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
    constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                            6.680131188771972e+01, -1.328068155288572e+01};
    constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                            -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
    constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
    double z = 0.0;
    if (p < 0.02425)
    {
        const double q = std::sqrt(-2.0 * std::log(p));
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    else if (p > 1.0 - 0.02425)
    {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    else
    {
        const double q = p - 0.5;
        const double r = q * q;
        z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    return float(0.509 + 0.172 * z);
}

CloudVolume BuildCloudVolume(const Clouds& clouds)
{
    CloudVolume volume;
    gpu::CloudData& data = volume.data;
    data.bottom = clouds.bottom;
    data.top = clouds.top;
    data.tileSize = 1.0f;
    data.gridX = data.gridY = data.gridZ = 2;
    data.cellsX = data.cellsY = data.cellsZ = 1;
    data.detailPeriod = 1.0f;
    data.sliceHeight = 1.0f;
    if (!clouds.enabled)
    {
        return volume;
    }
    AIR_CHECK(clouds.top > clouds.bottom && clouds.scale > 0.0f, "clouds: empty layer or scale");

    const float scale = clouds.scale;
    const float thickness = clouds.top - clouds.bottom;
    const u32 n = kGridXZ;
    // Slices of 25 m up to 2 km over the base, thicker above (kSliceGrowth); majorant cells of 100 m in height, about.
    Slices slices;
    slices.height = kVoxelHeight * scale;
    slices.linear = kHeapTop * scale;
    slices.growth = kSliceGrowth;
    const u32 sliceCount = std::max(1u, u32(std::ceil(slices.At(thickness) - 1e-3f)));
    const u32 cellsY = std::max(1u, u32(std::lround(thickness / (float(kCellY) * kVoxelHeight * scale))));
    data.extinction = clouds.extinction;
    data.albedo = clouds.albedo;
    const float heading = clouds.windHeading * (3.14159265f / 180.0f);
    const float windU = std::cos(heading);
    const float windW = std::sin(heading);
    data.windX = clouds.windSpeed * windU;
    data.windZ = clouds.windSpeed * windW;
    data.flowAmount = std::max(clouds.flow, 0.0f);
    data.flowPeriod = std::max(clouds.flowPeriod, 0.1f);
    data.cirrusAltitude = clouds.cirrusAltitude;
    data.cirrusDepth = clouds.cirrus > 0.0f ? clouds.cirrusDepth : 0.0f;
    data.cirrusThreshold = CirrusThreshold(clouds.cirrus);
    data.tileSize = float(n) * kVoxel * scale;
    data.gridX = n;
    data.gridY = sliceCount;
    data.gridZ = n;
    data.cellsX = n / kCellXZ;
    data.cellsY = cellsY;
    data.sliceHeight = slices.height;
    data.sliceLinear = slices.linear;
    data.sliceGrowth = slices.growth;
    data.cellsZ = n / kCellXZ;
    data.enabled = 1;
    data.detailPeriod = kDetailPeriod * scale;
    data.detailStrength = kDetailStrength;
    data.sharpness = kSharpness;
    const CloudPhaseParams phase = FitCloudPhase(clouds.dropletDiameter);
    data.gHg = phase.gHg;
    data.gDraine = phase.gDraine;
    data.alphaDraine = phase.alphaDraine;
    data.wDraine = phase.wDraine;
    if (!clouds.exactPhase)
    {
        // Delta-M scaling (Wiscombe 1977): light scattered into the diffraction peak, the HG lobe
        // (a fraction 1 - wDraine of all scattering, within a fraction of a degree), goes on as if
        // it had not been scattered at all. The transport away from the forward direction stays the
        // same, while the rare paths that line up with the sun inside the peak, each carrying a
        // large share of the sun, no longer exist: far less noise, the same image a few degrees
        // away from the sun.
        const float forward = 1.0f - phase.wDraine;
        const float removed = forward * clouds.albedo;
        data.extinction = clouds.extinction * (1.0f - removed);
        data.albedo = clouds.albedo * (1.0f - forward) / (1.0f - removed);
        data.wDraine = 1.0f;
    }
    // The cirrus' ice scatters with the same phase function, scaled alike.
    data.cirrusDepth *= data.extinction / clouds.extinction;

    // The candidates: jittered grids of 12, 24, 48 and 96 cells across the tile (2.1 km to 270 m), one cloud a cell
    // of a radius drawn log-uniformly from the scale's range (under half the cell: a scale's clouds seldom merge),
    // ranked by a random number less the regional moisture, so that clouds gather into fields.
    const float tileSize = data.tileSize;
    const float heapDepth = std::min(thickness, kHeapTop * scale);
    std::vector<Cumulus> candidates;
    {
        struct Scale
        {
            int cells;
            float radiusMin; // metres at scale 1
            float radiusMax;
        };
        constexpr Scale kScales[] = {
            {12, 480.0f, 950.0f}, {24, 240.0f, 480.0f}, {48, 110.0f, 240.0f}, {96, 55.0f, 120.0f}};
        for (u32 si = 0; si < std::size(kScales); ++si)
        {
            const Scale& sc = kScales[si];
            const float cell = tileSize / float(sc.cells);
            for (int cz = 0; cz < sc.cells; ++cz)
            {
                for (int cx = 0; cx < sc.cells; ++cx)
                {
                    const u32 h = Hash(cx, int(si), cz, clouds.seed + 301u);
                    Cumulus c;
                    c.hash = h;
                    c.x = (float(cx) + 0.15f + 0.7f * Unit(h)) * cell;
                    c.z = (float(cz) + 0.15f + 0.7f * Unit(Hash(h + 1u))) * cell;
                    c.radius = sc.radiusMin * scale * std::pow(sc.radiusMax / sc.radiusMin, Unit(Hash(h + 2u)));
                    const float u = c.x / tileSize;
                    const float w = c.z / tileSize;
                    // (The smaller scales a little later: fields of a few large clouds, the smallest between.)
                    c.rank = Unit(Hash(h + 3u)) - 1.6f * Regional(u, w, clouds.seed) + 0.1f * float(si);
                    // Height to width by type (the photographs' fair-weather fields): humilis (0.35) flat heaps,
                    // mediocris (0.7), congestus (1.1) as tall as wide; each cloud a little apart from its
                    // neighbours. (Taller ones, up to 1.75, stood as a row of pillars towards the horizon.) Within
                    // kHeapTop of the base: higher up only congestus' columns rise.
                    const float type = CloudType(u, w, clouds.seed);
                    const float aspect =
                        (0.35f + 0.35f * Smoothstep(0.1f, 0.6f, type) + 0.4f * Smoothstep(0.75f, 1.0f, type)) *
                        (0.75f + 0.5f * Unit(Hash(h + 4u)));
                    c.height = std::clamp(aspect * 2.0f * c.radius, 60.0f * scale, 0.97f * heapDepth);
                    // The large ones where the type is most convective grow into congestus first.
                    c.convection = si == 0u ? type + 0.35f * Unit(Hash(h + 7u)) : -1.0f;
                    PlaceTurrets(c, scale);
                    candidates.push_back(c);
                }
            }
        }
    }
    // The share of the large candidates asked for, those of the highest convection, grow into congestus.
    if (clouds.towering > 0.0f)
    {
        std::vector<float> scores;
        for (const Cumulus& c : candidates)
        {
            if (c.convection >= 0.0f)
            {
                scores.push_back(c.convection);
            }
        }
        const size_t towering = size_t(std::lround(double(Saturate(clouds.towering)) * double(scores.size())));
        if (towering > 0)
        {
            std::nth_element(scores.begin(), scores.begin() + std::ptrdiff_t(scores.size() - towering), scores.end());
            const float threshold = scores[scores.size() - towering];
            for (Cumulus& c : candidates)
            {
                if (c.convection >= threshold)
                {
                    MakeCongestus(c, thickness, heapDepth, scale);
                }
            }
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Cumulus& a, const Cumulus& b) { return a.rank < b.rank; });

    // Taken in rank order until their footprints (the bodies' discs) cover the requested fraction of the tile.
    const float coverage = Saturate(clouds.coverage);
    std::vector<Cumulus> cumuli;
    {
        constexpr u32 kMask = 512;
        const float perTexel = tileSize / float(kMask);
        std::vector<u8> mask(size_t(kMask) * kMask, 0);
        size_t covered = 0;
        // The discs leave out the turrets' soft edges and the shear's lean, which add about a sixth.
        const size_t target = size_t(0.85 * double(coverage) * double(mask.size()));
        for (const Cumulus& c : candidates)
        {
            if (covered >= target)
            {
                break;
            }
            cumuli.push_back(c);
            const int r = int(std::ceil(c.radius / perTexel));
            const int x0 = int(std::floor(c.x / perTexel));
            const int z0 = int(std::floor(c.z / perTexel));
            for (int dz = -r; dz <= r; ++dz)
            {
                for (int dx = -r; dx <= r; ++dx)
                {
                    const float px = (float(x0 + dx) + 0.5f) * perTexel - c.x;
                    const float pz = (float(z0 + dz) + 0.5f) * perTexel - c.z;
                    if (px * px + pz * pz > c.radius * c.radius)
                    {
                        continue;
                    }
                    u8& m = mask[size_t(Wrap(z0 + dz, int(kMask))) * kMask + size_t(Wrap(x0 + dx, int(kMask)))];
                    covered += m == 0 ? 1u : 0u;
                    m = 1;
                }
            }
        }
    }

    // The clouds' parts, down to bubbles of a little over a texel (the detail's cellular noise carves the finer
    // cauliflower at render time).
    std::vector<Part> parts;
    for (const Cumulus& c : cumuli)
    {
        AddCloudParts(c, slices, parts);
    }

    // The base texels hold how far inside the clouds they lie, mapped from `outside` metres outside (0) over `span`
    // metres (1): the lookup erodes the fringe with the detail and sharpens what is left (times kSharpness: uneroded,
    // the density is full at the parts' surface). The texels' trilinear filter interpolates a distance well: bubbles
    // keep their round outlines between texels. (A density smoothed over 90 m before, and turrets without bubbles,
    // made soft blobs.)
    const float outside = 40.0f * scale;
    const float span = 10.0f * outside;
    // The wind's shear leans them: 500 m over the heaps' height (the layer's, if thinner) downwind, 150 m across
    // (veering), and the columns of congestus on at half that rate (at the full rate they leaned like the
    // photographs' few sheared towers, all of them).
    const float shearX = 500.0f * windU - 150.0f * windW;
    const float shearZ = 500.0f * windW + 150.0f * windU;
    auto leanAt = [&](float y) { return y <= heapDepth ? y / heapDepth : 0.5f + 0.5f * y / heapDepth; };
    const float voxel = kVoxel * scale;

    // Every part's texels, the largest value of all parts reaching one (their union), in slabs of rows: a slab's rows
    // are its thread's alone.
    struct Reach
    {
        int z0, z1, y0, y1; // texel ranges, unwrapped in z
        float x0, x1;       // metres, unsheared
    };
    std::vector<Reach> reaches(parts.size());
    constexpr u32 kSlabRows = 8;
    const u32 slabs = n / kSlabRows;
    std::vector<std::vector<u32>> slabParts(slabs);
    for (u32 i = 0; i < parts.size(); ++i)
    {
        const Part& part = parts[i];
        const float yLow = part.height > 0.0f ? 0.0f : std::max(part.y - part.radius - outside, 0.0f);
        const float yHigh =
            std::min(part.height > 0.0f ? part.height + outside : part.y + part.radius + outside, thickness);
        Reach& r = reaches[i];
        r.y0 = std::max(int(std::floor(slices.At(yLow) - 0.5f)), 0);
        r.y1 = std::min(int(std::ceil(slices.At(yHigh) - 0.5f)), int(data.gridY) - 1);
        const float shear0 = leanAt(std::min(yLow, yHigh));
        const float shear1 = leanAt(std::max(yLow, yHigh));
        const float zLow = part.z - part.radius - outside + std::min(shearZ * shear0, shearZ * shear1);
        const float zHigh = part.z + part.radius + outside + std::max(shearZ * shear0, shearZ * shear1);
        r.z0 = int(std::floor(zLow / voxel - 0.5f));
        r.z1 = int(std::ceil(zHigh / voxel - 0.5f));
        r.x0 = part.x - part.radius - outside;
        r.x1 = part.x + part.radius + outside;
        for (int z = r.z0; z <= r.z1; ++z)
        {
            std::vector<u32>& list = slabParts[u32(Wrap(z, int(n))) / kSlabRows];
            if (list.empty() || list.back() != i)
            {
                list.push_back(i);
            }
        }
    }

    // Base texels; slice y + 1 holds height y (the first and last slices stay empty).
    volume.base.assign(size_t(n) * n * (data.gridY + 2), 0);
    auto baseTexel = [&](u32 x, u32 y, u32 z) -> u8& { return volume.base[(size_t(y + 1) * n + z) * n + x]; };
    ParallelFor(int(slabs),
                [&](int slab)
                {
                    const int rowLow = slab * int(kSlabRows);
                    const int rowHigh = rowLow + int(kSlabRows);
                    for (u32 i : slabParts[size_t(slab)])
                    {
                        const Part& part = parts[i];
                        const Reach& r = reaches[i];
                        for (int zi = r.z0; zi <= r.z1; ++zi)
                        {
                            const int row = Wrap(zi, int(n));
                            if (row < rowLow || row >= rowHigh)
                            {
                                continue;
                            }
                            for (int y = r.y0; y <= r.y1; ++y)
                            {
                                const float height = slices.HeightOf(float(y) + 0.5f);
                                const float lean = leanAt(height);
                                const float pz = (float(zi) + 0.5f) * voxel - shearZ * lean;
                                const int x0 = int(std::floor((r.x0 + shearX * lean) / voxel - 0.5f));
                                const int x1 = int(std::ceil((r.x1 + shearX * lean) / voxel - 0.5f));
                                for (int xi = x0; xi <= x1; ++xi)
                                {
                                    const float px = (float(xi) + 0.5f) * voxel - shearX * lean;
                                    // The flat base: the condensation level cuts every part.
                                    const float inside = std::min(PartInside(part, px, height, pz), height);
                                    const float value = Saturate((inside + outside) / span);
                                    if (value <= 0.0f)
                                    {
                                        continue;
                                    }
                                    u8& texel = baseTexel(u32(Wrap(xi, int(n))), u32(y), u32(row));
                                    texel = std::max(texel, Texel(value));
                                }
                            }
                        }
                    }
                });

    // Detail texels: cellular noise repeating in all three axes, high between its points.
    volume.detailSize = kDetailGrid;
    volume.detail.assign(size_t(kDetailGrid) * kDetailGrid * kDetailGrid, 0);
    ParallelFor(int(kDetailGrid * kDetailGrid),
                [&](int row)
                {
                    const u32 y = u32(row) / kDetailGrid;
                    const u32 z = u32(row) % kDetailGrid;
                    for (u32 x = 0; x < kDetailGrid; ++x)
                    {
                        const float g = float(kDetailGrid);
                        const float px = (float(x) + 0.5f) / g;
                        const float py = (float(y) + 0.5f) / g;
                        const float pz = (float(z) + 0.5f) / g;
                        float detail = 0.0f;
                        const float weights[3] = {0.625f, 0.25f, 0.125f};
                        for (int octave = 0, period = 6; octave < 3; ++octave, period *= 2)
                        {
                            const float p = float(period);
                            detail += weights[octave] *
                                      Worley(px * p, py * p, pz * p, period, period, clouds.seed + 201u + u32(octave));
                        }
                        volume.detail[(size_t(y) * kDetailGrid + z) * kDetailGrid + x] = Texel(detail);
                    }
                });

    // Majorants: the largest density among the texels any point of the cell interpolates, which
    // reach one texel beyond the cell on every side (in height the slices the cell's heights fall between, and a
    // 256th of a slice beyond: the cells' heights do not fall on the thicker slices' boundaries, and the filter's
    // weights are 8-bit).
    volume.majorants.assign(size_t(data.cellsX) * data.cellsY * data.cellsZ, 0.0f);
    std::vector<u8> columnMax(size_t(n) * n, 0);
    std::vector<u32> rowCovered(n, 0);
    ParallelFor(int(n),
                [&](int z)
                {
                    for (u32 x = 0; x < n; ++x)
                    {
                        u32 m = 0;
                        for (u32 y = 0; y < data.gridY; ++y)
                        {
                            m = std::max(m, u32(baseTexel(x, y, u32(z))));
                        }
                        columnMax[size_t(z) * n + x] = u8(m);
                        rowCovered[size_t(z)] += m > 0 ? 1u : 0u;
                    }
                });
    u32 coveredColumns = 0;
    for (u32 covered : rowCovered)
    {
        coveredColumns += covered;
    }
    volume.coverage = float(coveredColumns) / float(n * n);
    const float cellHeight = thickness / float(data.cellsY);
    ParallelFor(int(data.cellsY * data.cellsZ),
                [&](int row)
                {
                    const u32 cy = u32(row) / data.cellsZ;
                    const u32 cz = u32(row) % data.cellsZ;
                    constexpr float kMargin = 1.0f / 256.0f;
                    const int y0 = std::max(0, int(std::floor(slices.At(float(cy) * cellHeight) - 0.5f - kMargin)));
                    const int y1 =
                        std::min(int(data.gridY) - 1,
                                 int(std::floor(slices.At(float(cy + 1) * cellHeight) - 0.5f + kMargin)) + 1);
                    for (u32 cx = 0; cx < data.cellsX; ++cx)
                    {
                        u32 m = 0;
                        for (int vz = int(cz * kCellXZ) - 1; vz <= int((cz + 1) * kCellXZ); ++vz)
                        {
                            for (int vx = int(cx * kCellXZ) - 1; vx <= int((cx + 1) * kCellXZ); ++vx)
                            {
                                const size_t column = size_t(Wrap(vz, int(n))) * n + size_t(Wrap(vx, int(n)));
                                if (columnMax[column] <= m)
                                {
                                    continue;
                                }
                                for (int vy = y0; vy <= y1; ++vy)
                                {
                                    m = std::max(m, u32(volume.base[(size_t(vy + 1) * n) * n + column]));
                                }
                            }
                        }
                        // As the lookup computes it, with a margin for rounding.
                        volume.majorants[(size_t(cy) * data.cellsZ + cz) * data.cellsX + cx] =
                            data.extinction * std::min(float(m) * (1.0f / 255.0f) * data.sharpness, 1.0f) * 1.00001f;
                    }
                });
    return volume;
}

} // namespace air::renderer
