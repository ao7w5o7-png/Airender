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
// above (the columns' bubbles are larger). Eddies raise the base and carve dry pockets between updrafts. Finer
// cellular noise erodes the moving fringe at render time (CloudLookup.hlsli). The tile (25.6 km) repeats too far
// away to show from the ground. Everything is deterministic in the seed.

#include "air/renderer/Clouds.h"

#include "air/core/Assert.h"
#include "air/renderer/detail/ParallelFor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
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
static_assert(kGridXZ % kCellXZ == 0 && ((kGridXZ / kCellXZ) & (kGridXZ / kCellXZ - 1)) == 0);
// The fair-weather cumulus' tops stay within this of the base (metres at scale 1): the shear leans them over it, and
// above it only the towers of congestus rise, in slices growing by kSliceGrowth metres a metre (25 m at 2 km, 85 m at
// 5 km): their bubbles are hundreds of metres, and the layer up to 6.5 km takes 142 slices instead of 200.
constexpr float kHeapTop = 2000.0f;
constexpr float kSliceGrowth = 0.02f;
// The smallest bubble, of a slice's height (28 m in the lowest kHeapTop): the base's distance interpolates a little
// over a texel.
constexpr float kMinBubble = 1.12f;
constexpr u32 kDetailGrid = 128; // detail voxels along each axis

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
// above the base, a dome over it), a bubble (a sphere) or the bounds of a dry cleft.
struct Part
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float radius = 0.0f;
    float height = 0.0f;
    float outX = 0.0f; // a bubble's way out from its cloud's middle (horizontal, unit)
    float outZ = 0.0f;
    bool column = false;  // of a congestus' column: fewer, smaller bubbles on it
    float stretch = 1.0f; // wind-aligned horizontal aspect of a low turret
};

// How far inside the part (metres, negative outside; about, near its surface) the point (x, y, z) lies.
float PartInside(const Part& part, float x, float y, float z, float windU, float windW)
{
    const float dx = x - part.x;
    const float dz = z - part.z;
    if (part.height <= 0.0f)
    {
        const float dy = y - part.y;
        return part.radius - std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    const float along = (windU * dx + windW * dz) / part.stretch;
    const float lateral = windU * dz - windW * dx;
    const float across =
        part.stretch == 1.0f ? std::sqrt(dx * dx + dz * dz) : std::sqrt(along * along + lateral * lateral);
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

// Distance into the cloud from the bent wall of a cleft. Its transverse axis runs
// from the taller updraft towards the lower one. Taper both ends back into the bank.
float CleftWall(const Part& gap, float x, float y, float z)
{
    const float dx = x - gap.x;
    const float dz = z - gap.z;
    const float along = (dx * gap.outZ - dz * gap.outX) / gap.radius;
    const float bend = gap.radius * (0.13f - 0.29f * along * along);
    const float across = dx * gap.outX + dz * gap.outZ + bend;
    const float rise = y - gap.y + 0.18f * across - 0.12f * gap.radius * along;
    const float radial = std::sqrt(across * across + 1.5f * rise * rise);
    return std::max(radial - gap.radius * (0.31f - 0.31f * along * along), (std::abs(along) - 0.81f) * gap.radius);
}

// The parts of one cloud: its turrets, bubbles over their domes and flanks (more towards the top), and on every bubble
// smaller ones over its upper, outer side, down to a little over a slice's height where they lie. Real cumulus are a
// thermal's rising bubbles at every scale, a cauliflower whose outline is round bulges with creases between (Bouthors
// and Neyret 2004 build them from such a hierarchy, after observing real clouds). A congestus' columns are stacks of
// such bubbles as wide as the column, its head the widest: the photographs' towers are domes on domes up to a
// cauliflower head, the creases between them filled with smaller bubbles.
void AddCloudParts(const Cumulus& c, const Slices& slices, std::vector<Part>& parts, bool marine = false)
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
        const float lean = (marine ? 0.13f : 0.18f) * Unit(Hash(h + 1u));
        const u32 thermals = (marine ? 6u : 5u) + Hash(h + 2u) % 3u;
        const float turn = Unit(Hash(h + 3u));
        for (u32 j = 0; j < thermals; ++j)
        {
            const u32 hj = Hash(h + 32u + j);
            float tx = t.x;
            float tz = t.z;
            float radius = (marine ? 0.43f : 0.48f) * t.radius;
            float top = t.top;
            if (j > 0)
            {
                const float angle = 6.28318530718f * (turn + (float(j) + 0.5f * Unit(hj)) / float(thermals - 1));
                // The outer thermals mix with drier air. Some spread into the
                // shoulder and peter out before reaching the central plume.
                const float phase = Unit(Hash(hj + 3u));
                // A pair of adjacent updrafts can share a cauliflower crown.
                // Stagger their peaks. A uniform halo of short turrets leaves
                // a lone, round bulb at the top of every deep column.
                const float reach = j == 1 ? 0.78f + 0.19f * phase : 0.14f + 0.67f * phase;
                const float out = t.radius * (0.49f + 0.16f * Unit(Hash(hj + 1u)) + 0.48f * (1.0f - reach));
                tx += out * std::cos(angle);
                tz += out * std::sin(angle);
                radius = t.radius * ((marine ? 0.28f : 0.32f) + 0.13f * Unit(Hash(hj + 2u)));
                if (j == 1)
                {
                    radius *= 1.19f;
                }
                top = t.height + (t.top - t.height) * reach;
            }
            // A rising maritime plume narrows as it mixes with the surrounding
            // air. Keep the largest thermals in the body, below the crown.
            const float head = radius * ((marine ? 0.98f : 1.10f) + 0.24f * Unit(Hash(hj + 4u)));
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
            const float radius = parent.radius * (parent.column ? 0.32f + 0.14f * Unit(h) : 0.38f + 0.14f * Unit(h));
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
            const float distance = parent.radius - (0.18f + 0.36f * Unit(Hash(h + 3u))) * radius;
            bubble.x = parent.x + dx * distance;
            bubble.y = parent.y + dy * distance;
            bubble.z = parent.z + dz * distance;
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
            tower.top = std::max(c.height * (0.46f + 0.37f * Unit(Hash(ht + 4u))), tower.height);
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

// Smooth periodic noise in tile coordinates. Separate horizontal slices give the cloud edges eddies
// at scales between the kilometre-wide thermals and the fine, moving erosion in CloudLookup.
float MarineNoise(float u, float w, int period, u32 seed)
{
    const float x = u * float(period);
    const float z = w * float(period);
    const int ix = int(std::floor(x));
    const int iz = int(std::floor(z));
    const float tx = Fade(x - float(ix));
    const float tz = Fade(z - float(iz));
    const int x0 = Wrap(ix, period);
    const int x1 = Wrap(ix + 1, period);
    auto row = [&](int i)
    {
        const u32 h = Hash(u32(Wrap(i, period)) ^ seed);
        const float a = Unit(Hash(u32(x0) ^ h));
        const float b = Unit(Hash(u32(x1) ^ h));
        return a + tx * (b - a);
    };
    const float a = row(iz);
    return a + tz * (row(iz + 1) - a) - 0.5f;
}

// Ripple the signed surface before it is clipped to the density volume. A
// shared tile makes overlapping bubbles agree at their joins. The tile is
// temporary: lighting, empty-space bounds and the camera all see the result.
constexpr u32 kRimGrid = 128;
static_assert(kGridXZ % kRimGrid == 0);

std::vector<u8> BakeCloudRim(u32 seed)
{
    const u32 n = kRimGrid;
    std::vector<u8> rim(n * n * n);
    ParallelFor(int(n * n),
                [&](int row)
                {
                    const u32 iv = u32(row) / n, iw = u32(row) % n;
                    const float v = (float(iv) + 0.5f) / float(n);
                    const float w = (float(iw) + 0.5f) / float(n);
                    for (u32 x = 0; x < n; ++x)
                    {
                        const float u = (float(x) + 0.5f) / float(n);
                        const auto noise = [](float a, float b, float c, int period, u32 key)
                        {
                            const float y = b * float(period);
                            const int iy = int(std::floor(y));
                            const auto plane = [&](int i)
                            { return MarineNoise(a, c, period, Hash(key + u32(Wrap(i, period)))); };
                            return std::lerp(plane(iy), plane(iy + 1), Fade(y - float(iy)));
                        };
                        // Bend smaller cells around the larger billows, with a different
                        // displacement on each axis. Integer periods close all six faces.
                        const float a = noise(u, v, w, 13, seed);
                        const float b = noise(w, u, v, 17, seed + 1u);
                        const float c = noise(v, w, u, 19, seed + 2u);
                        const float p = u + 0.042f * a;
                        const float q = v + 0.042f * b;
                        const float r = w + 0.042f * c;
                        const float roll = 0.52f - Worley(p * 28.0f, q * 28.0f, r * 28.0f, 28, 28, seed + 3u);
                        const float curl = noise(p + 0.021f * roll, q - 0.018f * roll, r + 0.014f * b, 52, seed + 4u);
                        // Keep patches of smooth contour between the torn tips.
                        const float relief = (1.1f * a + 1.9f * roll + 1.25f * curl) * (0.90f + 0.85f * b);
                        rim[size_t(row) * n + x] = Texel(0.5f + 0.5f * relief);
                    }
                });
    return rim;
}

// Deep convection forms a few complexes several kilometres across. Sample the
// same catchment for all four size classes so the small clouds gather around
// a head rather than peppering the clear air between two neighbouring banks.
float MarineConvergence(float u, float w, float windU, float windW, u32 seed)
{
    float strongest = 0.0f;
    for (u32 i = 0; i < 6; ++i)
    {
        const u32 h = Hash(seed + 977u + i);
        const float x = u + 0.5f - Unit(Hash(h));
        const float z = w + 0.5f - Unit(Hash(h + 1u));
        const float dx = x - std::round(x);
        const float dz = z - std::round(z);
        const float along = (dx * windU + dz * windW) / (0.16f + 0.10f * Unit(Hash(h + 2u)));
        const float across = (dz * windU - dx * windW) / (0.095f + 0.055f * Unit(Hash(h + 3u)));
        strongest = std::max(strongest, 1.0f - Smoothstep(0.0f, 1.0f, along * along + across * across));
    }
    return strongest;
}

// A complex has a rising core, a low humid shelf and a dry fringe. The tallest
// updraft in a neighbourhood feeds on the same air as the nearby smaller cells.
// Work from the unmodified centres and strengths so order cannot feed back into
// the result. Distances wrap at both edges of the weather tile.
void ShapeBanks(std::vector<Cumulus>& clouds, float tile, float streets, float capped)
{
    struct Core
    {
        float x, z, radius, strength;
    };
    std::vector<Core> cores;
    for (const auto& c : clouds)
        if (c.congestus)
            cores.push_back({c.x, c.z, c.radius, c.towers[0].top});
    for (auto& c : clouds)
    {
        float influence = 0, pullX = 0, pullZ = 0;
        for (const auto& core : cores)
        {
            if (core.strength <= c.towers[0].top)
                continue;
            const float dx = core.x - c.x - tile * std::round((core.x - c.x) / tile);
            const float dz = core.z - c.z - tile * std::round((core.z - c.z) / tile);
            const float reach = (3.1f - 0.8f * streets) * core.radius + c.radius;
            const float d2 = (dx * dx + dz * dz) / (reach * reach);
            const float weight = 1.0f - Smoothstep(0.04f, 1.0f, d2);
            if (weight > influence)
            {
                influence = weight;
                pullX = dx;
                pullZ = dz;
            }
        }
        const float pull = influence * (0.21f + 0.17f * (1.0f - streets));
        c.x += pull * pullX;
        c.z += pull * pullZ;
        // Draw the lower shoulders together. Suppress secondary heads inside
        // the main bank instead of stacking a full sphere on every short stem.
        const float cap = 1.0f - (0.44f - 0.22f * streets) * influence;
        for (u32 i = 0; i < c.towerCount; ++i)
        {
            Tower& t = c.towers[i];
            t.height *= cap;
            t.top *= cap;
            if (i == 0 && t.top > t.height + 0.56f * t.radius)
                t.top += 0.46f * (1.0f - influence) * (1.0f - capped) * (c.height - t.top);
        }
    }
}

// The bake descends a vertical column. Cache both noise planes while inside
// a cell, including the shared face when crossing into the cell below.
struct EddyColumn
{
    int level = -1;
    float low = 0.0f, high = 0.0f;

    float Sample(float u, float y, float w, int period, u32 seed)
    {
        const int slice = int(y);
        if (level != slice)
        {
            high = level == slice + 1 ? low : MarineNoise(u, w, period, Hash(seed + u32(slice) + 1u));
            low = MarineNoise(u, w, period, Hash(seed + u32(slice)));
            level = slice;
        }
        return low + Fade(y - float(slice)) * (high - low);
    }
};

// Draw out the turbulent underside along the local breeze. Integrating along a
// short streamline keeps the pattern periodic in both tile axes, even for a
// wind blowing diagonally across them. Evaluate once per occupied column.
float MarineFringe(float u, float w, float windU, float windW, u32 seed)
{
    const float bend = 0.011f * MarineNoise(u, w, 23, seed) + 0.003f * MarineNoise(u, w, 77, seed + 3u);
    const float a = u - windW * bend;
    const float b = w + windU * bend;
    const auto strand = [&](float offset)
    { return MarineNoise(a - windU * offset, b - windW * offset, 156, seed + 1u); };
    const float broad =
        strand(0.0f) + strand(0.004f) + strand(0.008f) + strand(0.012f) + strand(0.016f) + strand(0.02f);
    const float fine =
        MarineNoise(a, b, 313, seed + 2u) + MarineNoise(a - windU * 0.002f, b - windW * 0.002f, 313, seed + 2u);
    return std::clamp(0.49f * broad + 0.25f * fine, -1.0f, 1.0f);
}

// Integrate along the wind instead of rotating the tile, so the rows join across both
// seams. Keep the taps just under half a cell apart even in the finer mixing layer.
float CloudStreet(float u, float w, float windU, float windW, u32 seed, int period = 17)
{
    float sum = 0.0f;
    const float step = 0.493f / float(period);
    for (int i = 0; i < 7; ++i)
    {
        const float distance = float(i) * step;
        sum += MarineNoise(u - distance * windU, w - distance * windW, period, seed);
    }
    return sum / 7.0f;
}

// A low deck with broad openings and smaller rifts. Wind bends the field before the shorter
// wavelengths are added. Pick its water content at the requested percentile so changing seed
// rearranges the breaks without inadvertently turning an overcast day into a clear one.
std::vector<float> MarineDeck(u32 seed, float coverage, float windU, float windW)
{
    const u32 n = kGridXZ;
    std::vector<float> moisture(size_t(n) * n);
    ParallelFor(int(n),
                [&](int z)
                {
                    for (u32 x = 0; x < n; ++x)
                    {
                        const float u = (float(x) + 0.5f) / float(n);
                        const float w = (float(z) + 0.5f) / float(n);
                        const float bend =
                            0.054f * MarineNoise(u, w, 9, seed + 21u) + 0.014f * MarineNoise(u, w, 32, seed + 22u);
                        const float a = u + windU * bend + 0.016f * MarineNoise(u, w, 19, seed + 23u);
                        const float b = w + windW * bend + 0.016f * MarineNoise(u, w, 17, seed + 24u);
                        // The surface wind stretches rifts in the inversion layer
                        // into lanes. Keep their ragged edges at a much smaller scale.
                        const float lane = CloudStreet(a, b, windU, windW, seed + 26u);
                        moisture[size_t(z) * n + x] = 0.59f * MarineNoise(a, b, 5, seed + 25u) + 1.02f * lane +
                                                      0.17f * MarineNoise(a, b, 29, seed + 27u) +
                                                      0.12f * MarineNoise(a, b, 63, seed + 28u) +
                                                      0.08f * MarineNoise(a, b, 117, seed + 29u);
                    }
                });
    auto sorted = moisture;
    const size_t cut = std::min(size_t((1.0f - coverage) * float(sorted.size())), sorted.size() - 1);
    std::nth_element(sorted.begin(), sorted.begin() + std::ptrdiff_t(cut), sorted.end());
    for (float& m : moisture)
    {
        m -= sorted[cut];
    }
    return moisture;
}

// Lift the local condensation level coherently across each bank. Work down each row from above:
// every sample comes from the same slice or a lower one still untouched, with no second 3D grid.
// The broken deck uses the same turbulent erosion but grows out of a moisture field, with no towers.
void ShapeClouds(CloudVolume& volume, const Clouds& clouds, float windU, float windW, const std::vector<u32>& tops)
{
    const u32 n = kGridXZ;
    const size_t stride = size_t(n) * n;
    const u32 seed = clouds.seed + 4801u;
    const bool deck = clouds.profile == CloudProfile::Stratocumulus;
    const bool marine = clouds.profile == CloudProfile::Maritime;
    const auto moisture = deck ? MarineDeck(seed, Saturate(clouds.coverage), windU, windW) : std::vector<float>{};
    const int rows = int(volume.data.gridY);
    const float liftRange = std::min(1.0f, float(rows) / 110.0f);
    ParallelFor(
        int(n),
        [&](int z)
        {
            const float w = (float(z) + 0.5f) / float(n);
            for (u32 x = 0; x < n; ++x)
            {
                const size_t column = size_t(z) * n + x;
                const float u = (float(x) + 0.5f) / float(n);
                const float m = deck ? moisture[column] : 0.0f;
                if (m < 0.0f || (!deck && tops[column] == 0))
                {
                    continue;
                }
                const float roll = MarineNoise(u, w, 8, seed) + 0.54f * MarineNoise(u, w, 27, seed + 1u) +
                                   0.24f * MarineNoise(u, w, 91, seed + 2u);
                // Vary the lifting level over whole banks. A drier pocket raises the base
                // and thins its shallow fragments while the columns of deep cloud survive.
                float base = 5.0f + 2.7f * roll;
                float opacity = 1.0f;
                float plume = 0.0f;
                if (marine)
                {
                    float dry = MarineNoise(u, w, 4, seed + 47u);
                    dry += 0.45f * MarineNoise(u, w, 7, seed + 48u);
                    base = liftRange * (12.0f + 4.0f * roll + 21.0f * dry);
                    const float shallow = 1.0f - Smoothstep(7.0f, 26.0f, float(tops[column]));
                    opacity -= 0.73f * shallow * Smoothstep(-0.21f, 0.37f, dry);
                    // Lift neighbouring parts of a deep crown together over a
                    // humid core. Individual spheres should not all terminate
                    // at the same level. Deflect only upward so the in-place
                    // column walk always reads unmodified slices below it.
                    const float depth = Smoothstep(18.0f, 66.0f, float(tops[column]));
                    if (depth > 0.0f)
                    {
                        const float core =
                            MarineNoise(u, w, 29, seed + 131u) + 0.43f * MarineNoise(u, w, 72, seed + 132u);
                        plume = 26.0f * depth * Smoothstep(-0.26f, 0.34f, core - 0.30f * dry);
                    }
                }
                else if (!deck)
                {
                    // The flanks of a deep updraft evaporate higher than its moist centre.
                    // Lift the underside coherently, leaving small, shallow heaps intact.
                    const float depth = Smoothstep(12.0f, 45.0f, float(tops[column]));
                    const float dry = MarineNoise(u, w, 18, seed + 47u) + 0.44f * MarineNoise(u, w, 58, seed + 48u);
                    base += 2.7f * roll + depth * (4.5f + 16.0f * dry);
                }
                // A broad lifting surface joins neighbouring thermals under
                // a mature bank. Farther out, evaporation separates the wet
                // strands again. Use the depth before displacement, so the
                // transition follows the cloud rather than a world height.
                const float bank = marine ? Smoothstep(13.0f, 38.0f, float(tops[column])) : 0.0f;
                float wet = MarineFringe(u, w, windU, windW, seed + 71u);
                if (bank > 0.0f)
                {
                    // Bend the wet lanes across the bank on a smaller scale than
                    // the cloud itself. The dry lanes thin it from below.
                    const float bend = 0.009f * roll;
                    const float flow = CloudStreet(u - windW * bend, w + windU * bend, windU, windW, seed + 86u, 35);
                    wet = std::lerp(wet, 2.0f * flow, 0.65f * bank);
                    base -= 9.5f * liftRange * bank * flow;
                }
                // The dampest filaments condense lower. The noise displaces only the
                // lowest few hundred metres, leaving the updraft and its head intact.
                const float lift = std::clamp(base, 0.0f, float(rows) * 0.3f);
                // Vary the extinction more than the height at short wavelengths.
                // Deep, equally steep lobes read as teeth against a low sun.
                const float fringeDepth =
                    deck ? 1.55f : 0.9f + 2.9f * (1.0f - Smoothstep(9.0f, 35.0f, float(tops[column])));
                const float foot = std::clamp(lift - wet * fringeDepth, 0.0f, float(rows) * 0.3f);
                // A moist filament can stay dense down to its foot. In the gaps, mixed
                // air evaporates the bottom of the cloud over a longer vertical distance.
                const float entrainment = Smoothstep(-0.6f, 0.62f, 0.52f * roll - wet);
                const float dryRift = bank * Smoothstep(0.45f, 0.97f, entrainment);
                const float mixing = 2.7f * bank - 1.8f * dryRift;
                const float fadeDepth = 6.0f + 7.0f * entrainment + mixing + 4.0f * dryRift;
                const float damping = 0.89f + 0.09f * bank - 0.08f * dryRift;
                const float moistureBias = 0.12f * wet - 0.34f * entrainment + 0.08f * bank - 0.33f * dryRift;
                // Carry the eddies around the same bends as the visible shreds
                // beneath the cloud. A column keeps the same horizontal offset
                // over its full height, allowing the noise planes to be reused.
                const float bend = 0.010f * roll + 0.0019f * wet;
                const float a = u - windW * bend;
                const float b = w + windU * bend;
                EddyColumn broad, fine, fringe, dryAir, shreds;
                const float depth = deck ? std::min(0.51f * float(rows), 2.5f + 27.0f * Saturate(m * 1.9f)) : 0.0f;
                const int first =
                    std::min(rows, deck ? int(lift + depth + 9.0f)
                                        : int(tops[column]) + int(std::ceil(std::max(lift, foot) + plume)));
                for (int y = first; y > 0; --y)
                {
                    const float h = float(y) - 0.5f;
                    u8& texel = volume.base[stride * size_t(y) + column];
                    float value;
                    if (deck)
                    {
                        const float inside = std::min(h - foot, lift + depth - h);
                        if (inside < -6.0f)
                        {
                            continue;
                        }
                        value = std::min(0.12f + inside * 0.044f, 0.09f + 1.45f * m);
                    }
                    else
                    {
                        // Fade the displacement before the top of the layer, preserving headroom over a
                        // thermal.
                        const float crown = plume * Smoothstep(14.0f, 63.0f, h - lift);
                        const float displacement = std::lerp(foot, lift, Smoothstep(0.0f, 14.0f, h - lift)) + crown;
                        const float source =
                            std::max(0.0f, float(y) - displacement * Saturate(2.0f * (1.0f - h / float(rows))));
                        const size_t upper = size_t(std::ceil(source));
                        const float high = float(volume.base[stride * upper + column]);
                        const float low = upper ? float(volume.base[stride * (upper - 1) + column]) : 0.0f;
                        value = (high + (low - high) * (float(upper) - source)) / 255.0f;
                    }
                    if (deck ? (value > -0.14f && value < 0.8f) : value > 0.0f)
                    {
                        const float billow = broad.Sample(a, h / 15.0f, b, 47, seed + 3u);
                        const float eddy = fine.Sample(a, h / 6.0f, b, 136, seed + 17u);
                        const float wisp = fringe.Sample(a, h / 3.0f, b, 291, seed + 43u);
                        float rough = 0.37f * billow + 0.29f * eddy + 0.15f * wisp;
                        if (!deck)
                        {
                            // Pull thin strands off the boundary at a finer scale than the
                            // lobes. Their moving, cellular erosion is applied at lookup.
                            const float strand = shreds.Sample(a, h * 0.63f, b, 517, seed + 157u);
                            rough += (0.13f * wisp + 0.12f * strand) * (1.0f - Smoothstep(0.3f, 0.8f, value));
                        }
                        // Gradually replace the cellular relief with streaks below
                        // the rising core. Mixed air near the condensation level
                        // thins the base instead of cutting deep pits in it.
                        const float underside = 1.0f - Smoothstep(mixing, fadeDepth, h - foot);
                        const float breakup = deck ? 0.48f : (marine ? 1.83f : 1.68f) * Saturate(value * 8.0f);
                        value += rough * breakup * (1.0f - damping * underside);
                        value *= 1.0f + moistureBias * underside;
                        if (!deck)
                        {
                            // Bend connected pockets of dry air between updrafts. Thin the joins
                            // most, sparing the dense cores and the shared condensation shelf.
                            const float bendY = 0.5f + 0.48f * eddy + 0.26f * billow;
                            const float pocket = dryAir.Sample(a, h / 22.0f + bendY, b, 24, seed + 107u);
                            const float dry = pocket - 0.46f * billow - 0.32f * eddy - 0.17f * wisp;
                            const float exposed = 1.0f - 0.46f * Smoothstep(0.4f, 1.0f, value);
                            value *= 1.0f - Smoothstep(0.13f, 0.42f, dry) * exposed * (1.0f - underside);
                        }
                    }
                    texel = Texel(value * opacity);
                }
            }
        });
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
    const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,  -2.759285104469687e+02,
                        1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
    const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
                        -1.328068155288572e+01};
    const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                        -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
    const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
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

CloudVolume BuildCloudVolume(const Clouds& clouds, bool bakeDetail)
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
    // An integral number of periods over the tile keeps the moving fringe seamless. The
    // larger features are already in the base, so only the last few metres need sharpening.
    const bool deck = clouds.profile == CloudProfile::Stratocumulus;
    const bool marine = clouds.profile == CloudProfile::Maritime;
    data.cumulus = deck ? 0u : 1u;
    data.detailPeriod = data.tileSize / (deck ? 39.0f : marine ? 43.0f : 37.0f);
    data.detailStrength = deck ? 0.38f : marine ? 0.37f : 0.45f;
    data.sharpness = deck ? 3.2f : marine ? 4.6f : 6.5f;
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
    const float depthRatio = thickness / (kHeapTop * scale);
    const float streets = marine ? 1.0f - Smoothstep(0.9f, 1.3f, depthRatio) : 0.0f;
    // As the mixed layer contracts the convergence front moves across the
    // prevailing wind. Deep thermals and shallow cloud streets retain their
    // original catchments. Move each intervening bank as a unit before baking
    // its turbulent fringe, keeping the seeded fine texture reusable.
    const float capped = marine ? (1.0f - streets) * (1.0f - Smoothstep(1.2f, 1.6f, depthRatio)) : 0.0f;
    const float front = tileSize * 0.15f * capped;
    std::vector<Cumulus> candidates;
    if (!deck)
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
                    const float margin = marine ? -0.16f : 0.15f;
                    const float jitter = marine ? 1.32f : 0.7f;
                    c.x = (float(cx) + margin + jitter * Unit(h)) * cell;
                    c.z = (float(cz) + margin + jitter * Unit(Hash(h + 1u))) * cell;
                    c.radius = sc.radiusMin * scale * std::pow(sc.radiusMax / sc.radiusMin, Unit(Hash(h + 2u)));
                    if (marine && si == 0u)
                    {
                        // Allow neighbouring large thermals to share a broad base. Their heads
                        // still develop separately. Most stay small, a few grow past their cell.
                        const float plume = Unit(Hash(h + 84u));
                        c.radius *= 0.92f + 0.94f * plume * plume * plume;
                    }
                    const float u = c.x / tileSize;
                    const float w = c.z / tileSize;
                    // (The smaller scales a little later: fields of a few large clouds, the smallest between.)
                    const float region = Regional(u, w, clouds.seed);
                    c.rank = Unit(Hash(h + 3u)) - 1.6f * region + 0.1f * float(si);
                    float growth = 1.0f, convergence = 0.0f;
                    if (marine)
                    {
                        // Follow a meandering convergence band. Sample twice upwind along the
                        // same periodic field, so the lee scraps collect in banks separated by dry
                        // air. A constant rank bonus for all scales scattered tiny isolated puffs
                        // across gaps which should be blue right down to the horizon.
                        const float bend = 0.035f * MarineNoise(u, w, 5, clouds.seed + 91u);
                        const float a = u - windW * bend;
                        const float b = w + windU * bend;
                        const auto humidity = [&](float d)
                        { return MarineNoise(a - d * windU, b - d * windW, 9, clouds.seed + 75u); };
                        const float bank = 0.50f * humidity(0.0f) + 0.32f * humidity(0.043f) + 0.18f * humidity(0.09f);
                        // A wider humid sector feeds several neighbouring banks. Let small
                        // fragments survive there while keeping the dry corridors clear.
                        const float sector = MarineNoise(a, b, 3, clouds.seed + 413u);
                        const float moisture = 0.65f * bank + 0.35f * sector;
                        c.rank += 0.12f * float(si) - 1.18f * region - (2.1f + 0.44f * float(si)) * moisture;
                        if (streets < 1.0f)
                        {
                            convergence = (1.0f - streets) * MarineConvergence(a, b, windU, windW, clouds.seed);
                            c.rank -= (1.86f + 0.18f * float(si)) * convergence;
                        }
                        // Small thermals evaporate first in dry sectors. Leave a few large
                        // isolated heads on the edge of the bank and open sky between them.
                        c.rank += 0.14f * float(si) * Smoothstep(0.04f, 0.39f, -sector);
                        if (streets > 0.0f)
                        {
                            const float lane = CloudStreet(a, b, windU, windW, clouds.seed + 414u);
                            c.rank -= streets * (3.6f * lane + 0.08f * float(si));
                        }
                        // Broad swathes of sinking air cap convection. Stretch the cloud there
                        // into a thin shelf and let the stronger updrafts rise in groups.
                        const float updraft = MarineNoise(a, b, 5, clouds.seed + 337u);
                        const float buoyancy = Smoothstep(-0.31f, 0.32f, updraft + 0.32f * bank);
                        growth = (0.31f + 0.68f * buoyancy) * (0.63f + 0.75f * Unit(Hash(h + 8u)));
                        growth *= 1.0f - 0.36f * streets;
                        growth *= 1.0f + (0.50f * convergence - 0.19f) * (1.0f - streets);
                        if (si == 0u)
                            c.radius *= 0.92f + 0.47f * Smoothstep(-0.14f, 0.28f, moisture);
                    }
                    // Height to width by type (the photographs' fair-weather fields): humilis (0.35) flat heaps,
                    // mediocris (0.7), congestus (1.1) as tall as wide; each cloud a little apart from its
                    // neighbours. (Taller ones, up to 1.75, stood as a row of pillars towards the horizon.) Within
                    // kHeapTop of the base: higher up only congestus' columns rise.
                    const float type = CloudType(u, w, clouds.seed);
                    const float aspect =
                        (0.35f + 0.35f * Smoothstep(0.1f, 0.6f, type) + 0.4f * Smoothstep(0.75f, 1.0f, type)) *
                        (0.75f + 0.5f * Unit(Hash(h + 4u)));
                    c.height = std::min(std::max(growth * aspect * 2.0f * c.radius, 60.0f * scale), 0.97f * heapDepth);
                    // The large ones where the type is most convective grow into congestus first.
                    c.convection = si == 0u ? type + 0.35f * Unit(Hash(h + 7u)) : -1.0f;
                    if (marine && si == 0u)
                        c.convection += 0.74f * growth + 0.48f * convergence;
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
                    if (marine)
                    {
                        // Stagger the heads even in a shallow layer where many hit the same inversion.
                        const float pulse = Unit(Hash(c.hash + 101u));
                        const float growth = 0.34f + 0.66f * pulse * pulse;
                        for (u32 i = 0; i < c.towerCount; ++i)
                        {
                            Tower& tower = c.towers[i];
                            if (tower.top > tower.height)
                            {
                                const float reach = i == 0 ? growth : 0.32f + 0.66f * Unit(Hash(c.hash + 102u + i));
                                tower.top = tower.height + (tower.top - tower.height) * reach;
                            }
                        }
                    }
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
    if (marine)
        ShapeBanks(cumuli, tileSize, streets, capped);
    std::vector<Part> parts;
    for (Cumulus& c : cumuli)
    {
        if (!marine)
        {
            // Spread the older, lower updrafts into an asymmetric shoulder. The central
            // plume stays over its source while the smaller heads separate from it.
            if (c.congestus)
            {
                for (u32 i = 1; i < c.towerCount; ++i)
                {
                    Tower& t = c.towers[i];
                    const float spread = 1.30f + 0.74f * Unit(Hash(c.hash + 941u + i));
                    t.x *= spread;
                    t.z *= spread;
                    t.radius *= t.top > t.height ? 1.38f : 1.24f;
                }
            }
            AddCloudParts(c, slices, parts);
            continue;
        }
        // A rising head, lower lobes stretching downwind and separated scraps at the dry end.
        // Keep the head intact. The amount of spread and the local direction vary per thermal.
        const float angle = heading + (1.3f - 0.9f * streets) * (Unit(Hash(c.hash + 89u)) - 0.5f);
        const float spread = 0.21f + 1.42f * Unit(Hash(c.hash + 90u)) + 0.44f * streets;
        const float dx = std::cos(angle);
        const float dz = std::sin(angle);
        // Coherent shear within a bank. Sheltered clouds stay compact. In more exposed
        // air stretch the smaller lobes into a low skirt under the main updraft.
        const float exposure = 0.5f + MarineNoise(c.x / tileSize, c.z / tileSize, 6, clouds.seed + 721u);
        // Subsiding air caps several neighbouring thermals at once. This breaks
        // up the succession of equally tall domes along the horizon without
        // scattering isolated holes through the individual updrafts.
        const float subsidence =
            Smoothstep(-0.28f, 0.32f, MarineNoise(c.x / tileSize, c.z / tileSize, 4, clouds.seed + 872u));
        const float shelf = (1.0f - streets) * subsidence * (0.32f + 0.58f * exposure);
        // In sinking air the updraft fans out below the inversion. A single
        // convergence band can span several otherwise independent thermals.
        const float outflow = (1.0f - streets) * Smoothstep(0.56f, 0.94f, subsidence);
        // Shallow rows follow a meandering sea-breeze front. Bend a whole
        // stretch of a row together so aligned cells do not pile up end-on.
        const float bend = streets > 0.0f ? streets * tileSize * 0.117f *
                                                MarineNoise(c.x / tileSize, c.z / tileSize, 5, clouds.seed + 610u)
                                          : 0.0f;
        c.x -= windW * (front + bend);
        c.z += windU * (front + bend);
        // Drier, small thermals flatten below the inversion. The large, moist
        // heads retain their full vertical range.
        const float apron = c.congestus ? 0.0f : 1.0f - Smoothstep(170.0f, 690.0f, c.radius / scale);
        // A deep column needs a substantial feeder underneath it. Below the
        // inversion, blend shorter columns back into their lower deck so the
        // horizon alternates long, shallow banks and isolated rising towers.
        const float activity = Unit(Hash(c.hash + 97u));
        const float feeder = Smoothstep(1230.0f, 1720.0f, c.radius / scale);
        const float lift = c.congestus ? Smoothstep(0.42f, 0.67f, c.towers[0].top / thickness) * (1.0f - outflow) *
                                             (1.0f - streets) * (feeder + (1.0f - feeder) * 0.47f * activity * activity)
                                       : 0.0f;
        // Growing towers are vertically organised. Mature ones shed condensate
        // downwind and spread out under the inversion. Give their neighbours a
        // common crosswind while retaining the local gust of each thermal.
        const float mature = lift * Smoothstep(0.37f, 0.82f, activity);
        const float gust = MarineNoise(c.x / tileSize, c.z / tileSize, 5, clouds.seed + 881u);
        // The young updraft stays over its source. Shallow cells drift together
        // in a gust, while an older storm follows the veering upper wind farther
        // across the front. Move each whole complex before growing its parts.
        const float freeLayer = (1.0f - streets) * (1.0f - capped);
        const float alongWind = 0.08f * gust * (1.0f - lift) + 0.04f * mature;
        const float crossWind = 0.10f * (exposure - 0.5f) * (1.0f - lift) + 0.20f * (1.0f - subsidence) * mature;
        c.x += tileSize * freeLayer * (windU * alongWind - windW * crossWind);
        c.z += tileSize * freeLayer * (windW * alongWind + windU * crossWind);
        const float shear = 0.52f * exposure + 0.22f * Unit(Hash(c.hash + 93u)) - 0.29f + 0.41f * gust + 0.49f * mature;
        const float veer = (0.35f + 0.30f * exposure + 0.34f * gust) * lift - 0.86f * mature;
        // In high shear even an active but shallow thermal fans out, its
        // neighbours sharing the same inversion instead of forming separate caps.
        const float fan = (1.0f - lift) * (1.0f - streets) * Smoothstep(0.04f, 0.36f, std::abs(gust));
        // Partly developed columns fill in the gaps between shallow scraps
        // and the tall heads. Spread their shoulders without shrinking the heads.
        const float spreading = 4.0f * lift * (1.0f - lift) * freeLayer;
        const float flatten =
            (1.0f - lift) * (1.0f - 0.55f * streets) * (0.69f - (0.64f - 0.45f * fan) * activity * activity);
        const float cap =
            (1.0f - 0.15f * spreading) * (1.0f - flatten) * (1.0f - shelf * (c.congestus ? 0.43f : 0.83f));
        // A strong inversion limits the vertical reach of the whole row.
        // Viewed end-on, tall individual turrets otherwise stack into a
        // vertical plume where two cloud streets meet.
        const float ceiling = 135.0f * scale + (0.16f + 0.12f * activity) * c.radius;
        for (u32 i = 0; i < c.towerCount; ++i)
        {
            Tower& t = c.towers[i];
            t.height *= cap;
            t.top *= cap;
            t.height = std::lerp(t.height, std::min(ceiling, t.height), streets);
            const float rise = std::max(t.top - t.height, 0.0f) * lift * (1.0f - 0.33f * mature);
            if (rise < 0.58f * t.radius)
            {
                t.height += 0.72f * rise;
                t.top = 0;
            }
            else
            {
                t.top = t.height + rise;
                t.height += 0.29f * rise;
            }
        }
        c.towers[0].height *= (1.0f - apron * (0.22f + 0.22f * exposure)) * (1.0f - 0.15f * capped);
        for (u32 i = 1; i < c.towerCount; ++i)
        {
            Tower& t = c.towers[i];
            const float tail = Saturate(0.36f + (t.x * dx + t.z * dz) / c.radius);
            // Keep larger lobes near their parent. Long, detached spheres
            // otherwise read as a line of beads from the water.
            // In a capped column the lower lobes remain attached under the
            // spreading top. Only the small, shallow scraps drift free.
            const float reach = tail * spread *
                                (t.top > 0.0f ? 0.45f : 0.65f + 1.25f * exposure + 0.8f * apron * capped) *
                                (1.0f - 0.54f * capped * (1.0f - apron));
            const float drift = reach / (1.0f + 0.48f * reach) * (1.0f - 0.8f * lift + 0.35f * mature);
            const float curl = lift * tail * 0.25f;
            t.x += c.radius * (dx * drift + windW * curl);
            t.z += c.radius * (dz * drift - windU * curl);
            t.height *= (1.0f - (0.36f + 0.46f * exposure) * tail) * (1.0f - 0.26f * apron - 0.25f * capped);
            const float shoulder = 0.39f + 0.62f * Unit(Hash(c.hash + 200u + i));
            t.height = std::max(t.height, c.towers[0].height * shoulder * lift * (1.0f - tail * 0.46f));
            t.radius *= 1.0f + (0.26f - 0.46f * tail) * lift;
        }
        // A broad, moist skirt bridges the low turrets of developed columns.
        // It fans across the wind at the lifting level, below the veering
        // towers. Keep the outflow shallow to leave room for the blue gaps.
        if (lift > 0.25f)
        {
            Part skirt;
            const float offset = 0.42f + 0.22f * gust - 0.75f * mature;
            skirt.x = c.x - c.radius * (0.4f * windU + offset * windW);
            skirt.z = c.z - c.radius * (0.4f * windW - offset * windU);
            skirt.radius = c.radius * (0.99f + 0.54f * lift);
            skirt.stretch = 0.43f + 0.23f * mature + 0.28f * spreading;
            skirt.height = c.towers[0].height * (0.18f + 0.16f * activity);
            parts.push_back(skirt);

            // The low bank in WMO plate 5740 runs well past the outline of
            // the rising tower. Spread a broken line of shallow shelves along
            // the lifting front. Leave gaps at the dry end of each complex.
            if (lift > 0.48f && freeLayer > 0.32f)
            {
                const float side = gust < 0.f ? -1.f : 1.f;
                for (u32 lobe = 0; lobe < 4; ++lobe)
                {
                    const u32 id = Hash(c.hash + 1869u + lobe * 5u);
                    const float moisture = Unit(id);
                    if (lobe > 0 && moisture < 0.23f)
                        continue;
                    const float lateral = side * (0.82f + 0.66f * float(lobe) + 0.21f * Unit(Hash(id + 1u)));
                    const float lee = 0.24f * lateral * gust + 0.49f * Unit(Hash(id + 2u)) - 0.45f;
                    Part bank;
                    bank.x = c.x + c.radius * (windU * lee - windW * lateral);
                    bank.z = c.z + c.radius * (windW * lee + windU * lateral);
                    bank.radius = c.radius * (0.37f + 0.42f * moisture);
                    bank.stretch = 0.38f + 0.35f * Unit(Hash(id + 3u));
                    bank.height = std::max(88.f * scale, bank.radius * (0.16f + 0.27f * Unit(Hash(id + 4u))));
                    parts.push_back(bank);
                }
            }
        }
        const size_t first = parts.size();
        AddCloudParts(c, slices, parts, true);
        // Wind stretches thin remnants further than active columns. Distort the
        // whole body, moving its surface bubbles together and leaving the rising
        // core rounder than the low sheets alongside.
        const float elongation = 0.26f * spreading + 0.42f * fan +
                                 (c.congestus ? 0.12f + 0.24f * shelf + 0.55f * outflow + 0.32f * streets
                                              : 0.20f + 0.42f * exposure + 0.05f * streets + 0.26f * capped);
        const float width = 1.0f / (1.0f + 0.56f * elongation);
        for (size_t i = first; i < parts.size(); ++i)
        {
            Part& p = parts[i];
            const float along = ((p.x - c.x) * windU + (p.z - c.z) * windW) * elongation;
            const float lateral = ((p.z - c.z) * windU - (p.x - c.x) * windW) * (width - 1.0f);
            p.x += windU * along - windW * lateral;
            p.z += windW * along + windU * lateral;
            if (p.height > 0)
            {
                p.stretch = (1.0f + elongation) / width;
                p.radius *= width;
            }
            else if (!p.column)
            {
                // Pin secondary bubbles to the lee face of the stretched body.
                // Otherwise even a slight stretch can detach a line of pearls.
                p.x -= 0.22f * windU * along;
                p.z -= 0.22f * windW * along;
                p.radius *= (0.65f + 0.35f * width) * (1.0f - 0.55f * flatten);
            }
            // The general wind shear below leans every cloud alike. A local gust catches
            // only the exposed upper thermals. Bend their bubbles together so they stay
            // attached to the updraft beneath, with less drift in sheltered banks.
            if (p.column)
            {
                // The downwind flank is lower and offset across the flow.
                // Deform the smaller lobes with their parent, not individually.
                const float lee = Smoothstep(0.18f, 0.76f, ((p.x - c.x) * windU + (p.z - c.z) * windW) / c.radius);
                const float sway = 0.14f * lift * lee * c.radius;
                p.x += windW * sway;
                p.z -= windU * sway;
                p.y *= 1.0f - 0.25f * lee;
                const float rise = std::max(p.y - 0.62f * c.towers[0].height, 0.0f);
                p.x += (dx * shear - windW * veer) * rise;
                p.z += (dz * shear + windU * veer) * rise;
                const float upper =
                    Smoothstep(0.86f * c.towers[0].height, std::max(c.towers[0].height, c.towers[0].top), p.y);
                p.radius *= (1.10f - 0.23f * upper) * (1.0f - 0.17f * lee);
            }
        }
    }

    // Entrain dry air along the join between the two strongest updrafts. A sloping,
    // curved cleft can open through a narrow bank but only dents a broad one. Stamp
    // these last, before the same turbulent displacement as the surrounding lobes.
    const size_t solidParts = parts.size();
    for (const Cumulus& c : cumuli)
    {
        const Tower& head = c.towers[0];
        if (!c.congestus || head.top < 1550.0f * scale)
        {
            continue;
        }
        const Tower& shoulder = c.towers[1];
        const float dx = shoulder.x - head.x;
        const float dz = shoulder.z - head.z;
        const float distance = std::max(std::sqrt(dx * dx + dz * dz), 1.0f);
        const float offset = c.radius * (0.15f + 0.35f * Unit(Hash(c.hash + 961u)));
        Part gap;
        gap.outX = dx / distance;
        gap.outZ = dz / distance;
        gap.x = c.x + head.x + offset * gap.outX;
        gap.z = c.z + head.z + offset * gap.outZ;
        gap.y = head.top * (0.35f + 0.19f * Unit(Hash(c.hash + 962u)));
        gap.radius = std::min(1.14f * c.radius, 0.62f * head.top);
        parts.push_back(gap);
    }

    // The base texels hold how far inside the clouds they lie, mapped from `outside` metres outside (0) over `span`
    // metres (1). The lookup erodes the fringe with the detail and sharpens what is left.
    // The texels' trilinear filter interpolates a distance well: bubbles
    // keep their round outlines between texels. (A density smoothed over 90 m before, and turrets without bubbles,
    // made soft blobs.)
    const float outside = 40.0f * scale;
    const float span = 10.0f * outside;
    // A shallow cloud street has many small edges per unit of cover. Favour
    // inward cuts there so neighbouring wisps do not fill the clear lanes.
    const float rimWidth = (marine ? std::lerp(52.0f, 32.0f, streets) : 78.0f) * scale;
    const float outward = 1.0f - streets;
    const float rimScale = (1.0f + outward) / 255.0f; // map a byte to [-1, outward]
    const auto rim = solidParts ? BakeCloudRim(clouds.seed + 5149u) : std::vector<u8>{};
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
        float rim;          // maximum displacement of this part's surface
    };
    std::vector<Reach> reaches(parts.size());
    constexpr u32 kSlabRows = 8;
    const u32 slabs = n / kSlabRows;
    std::vector<std::vector<u32>> slabParts(slabs);
    for (u32 i = 0; i < parts.size(); ++i)
    {
        const Part& part = parts[i];
        Reach& r = reaches[i];
        r.rim = i < solidParts ? std::min(rimWidth, 0.7f * part.radius) : 0.0f;
        const float margin = outside + r.rim * outward;
        const float yLow = part.height > 0.0f ? 0.0f : std::max(part.y - part.radius - margin, 0.0f);
        const float yHigh =
            std::min(part.height > 0.0f ? part.height + margin : part.y + part.radius + margin, thickness);
        r.y0 = std::max(int(std::floor(slices.At(yLow) - 0.5f)), 0);
        r.y1 = std::min(int(std::ceil(slices.At(yHigh) - 0.5f)), int(data.gridY) - 1);
        const float shear0 = leanAt(std::min(yLow, yHigh));
        const float shear1 = leanAt(std::max(yLow, yHigh));
        const float extra = part.stretch * part.stretch - 1.0f;
        const float rx = (part.radius + margin) * std::sqrt(1.0f + windU * windU * extra);
        const float rz = (part.radius + margin) * std::sqrt(1.0f + windW * windW * extra);
        const float zLow = part.z - rz + std::min(shearZ * shear0, shearZ * shear1);
        const float zHigh = part.z + rz + std::max(shearZ * shear0, shearZ * shear1);
        r.z0 = int(std::floor(zLow / voxel - 0.5f));
        r.z1 = int(std::ceil(zHigh / voxel - 0.5f));
        r.x0 = part.x - rx;
        r.x1 = part.x + rx;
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
    std::vector<u32> tops(deck ? 0 : size_t(n) * n);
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
                                const float relief = r.rim * Smoothstep(0.0f, 180.0f * scale, height);
                                const size_t rimRow = (u32(y) % kRimGrid * kRimGrid + u32(row) % kRimGrid) * kRimGrid;
                                const float lean = leanAt(height);
                                const float pz = (float(zi) + 0.5f) * voxel - shearZ * lean;
                                const int x0 = int(std::floor((r.x0 + shearX * lean) / voxel - 0.5f));
                                const int x1 = int(std::ceil((r.x1 + shearX * lean) / voxel - 0.5f));
                                for (int xi = x0; xi <= x1; ++xi)
                                {
                                    const float px = (float(xi) + 0.5f) * voxel - shearX * lean;
                                    const u32 x = u32(Wrap(xi, int(n)));
                                    u8& texel = baseTexel(x, u32(y), u32(row));
                                    if (i >= solidParts)
                                    {
                                        if (texel != 0)
                                        {
                                            const float wall = CleftWall(part, px, height, pz);
                                            texel = std::min(texel, Texel((wall + outside) / span));
                                        }
                                        continue;
                                    }
                                    float inside = PartInside(part, px, height, pz, windU, windW);
                                    if (inside <= -outside - relief * outward)
                                        continue;
                                    // Leave the core and the condensation level alone.
                                    const float ripple = float(rim[rimRow + x % kRimGrid]) * rimScale - 1.0f;
                                    inside += relief * ripple * (1.0f - Smoothstep(0.0f, 180.0f * scale, inside));
                                    inside = std::min(inside, height);
                                    const float value = Saturate((inside + outside) / span);
                                    if (value <= 0.0f)
                                    {
                                        continue;
                                    }
                                    texel = std::max(texel, Texel(value));
                                    u32& top = tops[size_t(row) * n + x];
                                    top = std::max(top, u32(y + 1));
                                }
                            }
                        }
                    }
                });

    if (coverage > 0.0f)
    {
        ShapeClouds(volume, clouds, windU, windW, tops);
    }

    // Detail texels: cellular noise repeating in all three axes, high between its points.
    if (bakeDetail)
    {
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
                                detail += weights[octave] * Worley(px * p, py * p, pz * p, period, period,
                                                                   clouds.seed + 201u + u32(octave));
                            }
                            volume.detail[(size_t(y) * kDetailGrid + z) * kDetailGrid + x] = Texel(detail);
                        }
                    });
    }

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

namespace
{

// A multi-source flood on the torus gives the Chebyshev distance to the
// nearest occupied cell, including diagonal neighbours across the tile seam.
// Store the radius of the strictly empty square in otherwise zero entries.
void BakeCloudClearance(CloudVolume& volume)
{
    const u32 n = volume.data.cellsX;
    const u32 plane = n * n;
    ParallelFor(int(volume.data.cellsY),
                [&](int y)
                {
                    float* bounds = volume.majorants.data() + size_t(y) * plane;
                    std::vector<u32> queue;
                    queue.reserve(plane);
                    std::vector<u8> distance(plane, u8(n));
                    for (u32 i = 0; i < plane; ++i)
                    {
                        if (bounds[i] > 0.0f)
                        {
                            distance[i] = 0;
                            queue.push_back(i);
                        }
                    }
                    for (size_t head = 0; head < queue.size(); ++head)
                    {
                        const u32 i = queue[head];
                        for (int dz = -1; dz <= 1; ++dz)
                        {
                            const u32 row = ((i / n + u32(dz)) & (n - 1)) * n;
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                const u32 j = row + ((i + u32(dx)) & (n - 1));
                                if (distance[j] == n)
                                {
                                    distance[j] = u8(distance[i] + 1);
                                    queue.push_back(j);
                                }
                            }
                        }
                    }
                    for (u32 i = 0; i < plane; ++i)
                    {
                        if (distance[i] > 1)
                        {
                            bounds[i] = -float(distance[i] - 1);
                        }
                    }
                });
}

// Each brick owns 8^3 interpolation cells, including the texel on the far
// side of every cell. Wrapping applies to x and z only. Both altitude pads
// are already in the source, and the final brick may be partially filled.
void PackCloudBase(CloudVolume& volume)
{
    const u32 side = gpu::kCloudBrickSide;
    const u32 pitch = gpu::kCloudBrickPitch;
    const u32 across = gpu::kCloudAtlasSide;
    const u32 width = across * pitch;
    const u32 pages = kGridXZ / side;
    static_assert(kGridXZ % side == 0);
    const u32 height = volume.data.gridY + 2;
    const u32 layers = (height - 1 + side - 1) / side;
    std::vector<float> table(size_t(layers) * pages * pages);
    // With no wrapping in x the whole source row is contiguous. At the last
    // brick fetch its final texel from the first column of the same row.
    auto source = [&](u32 x, u32 z, u32 y)
    { return volume.base.data() + (size_t(y) * kGridXZ + z % kGridXZ) * kGridXZ + x; };
    ParallelFor(int(layers * pages),
                [&](int row)
                {
                    const u32 z = u32(row) % pages * side;
                    const u32 y = u32(row) / pages * side;
                    const u8 zero[side] = {};
                    for (u32 bx = 0; bx < pages; ++bx)
                    {
                        const u32 x = bx * side;
                        bool occupied = false;
                        for (u32 dy = 0; dy < pitch && y + dy < height && !occupied; ++dy)
                        {
                            for (u32 dz = 0; dz < pitch; ++dz)
                            {
                                const u8* src = source(x, z + dz, y + dy);
                                if (std::memcmp(src, zero, side) != 0 || *source((x + side) % kGridXZ, z + dz, y + dy))
                                {
                                    occupied = true;
                                    break;
                                }
                            }
                        }
                        table[size_t(row) * pages + bx] = occupied ? 1.0f : 0.0f;
                    }
                });
    u32 count = 0;
    for (float& slot : table)
    {
        if (slot != 0.0f)
        {
            slot = float(++count); // zero denotes a completely empty footprint
        }
    }
    const u32 depth = pitch * std::max(1u, (count + across * across - 1) / (across * across));
    const size_t bytes = size_t(width) * width * depth;
    if (depth > 2048 || bytes + table.size() * sizeof(float) >= volume.base.size())
    {
        return;
    }
    std::vector<u8> atlas(bytes);
    ParallelFor(int(table.size()),
                [&](int page)
                {
                    const u32 entry = u32(table[size_t(page)]);
                    if (entry == 0)
                    {
                        return;
                    }
                    const u32 slot = entry - 1;
                    const u32 x = u32(page) % pages * side;
                    const u32 z = u32(page) / pages % pages * side;
                    const u32 y = u32(page) / (pages * pages) * side;
                    const u32 ax = slot % across * pitch;
                    const u32 az = slot / across % across * pitch;
                    const u32 ay = slot / (across * across) * pitch;
                    for (u32 dy = 0; dy < pitch && y + dy < height; ++dy)
                    {
                        for (u32 dz = 0; dz < pitch; ++dz)
                        {
                            u8* dst = atlas.data() + ((size_t(ay + dy) * width + az + dz) * width + ax);
                            std::memcpy(dst, source(x, z + dz, y + dy), side);
                            dst[side] = *source((x + side) % kGridXZ, z + dz, y + dy);
                        }
                    }
                });
    volume.base = std::move(atlas);
    volume.majorants.insert(volume.majorants.end(), table.begin(), table.end());
    volume.data.atlasInvDepth = 1.0f / float(depth);
}

} // namespace

CloudVolume BuildGpuCloudVolume(const Clouds& clouds, bool bakeDetail, bool sparse)
{
    CloudVolume volume = BuildCloudVolume(clouds, bakeDetail);
    if (volume.data.enabled != 0 && volume.data.cumulus != 0)
    {
        BakeCloudClearance(volume);
        if (sparse)
        {
            PackCloudBase(volume);
        }
    }
    return volume;
}

} // namespace air::renderer
