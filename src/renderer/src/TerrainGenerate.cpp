// The procedural world of the `terrain` test scenes (Terrain.h, docs/architecture.md §8.30): a mountain range, plains
// around it and a wide valley winding between them. Layered noise, made in three passes of rising resolution so that
// 67 million samples take a second or two: the large shapes on a grid of 16 samples, the middle octaves on one of 4,
// the last ones per sample, each pass interpolating the one before (Catmull-Rom) and carrying on its sums. The large
// shapes are eroded (TerrainErosion.cpp) on a coarser grid of the whole world, whose change the second pass adds:
// valleys branching up into every slope, spurs and gullies between them. Every value depends only on the sample's place
// in the whole world, so a window of it has the same heights.
//
// The noise: ridged octaves for the ranges (warped, rounded over tens of metres), finer octaves weakened where the
// ones before them slope and on the rivers' floors. A coast (TerrainCoast.h) shapes the last pass's heights: its shape
// computed on the first pass's grid, interpolated for every sample.

#include "air/core/Assert.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/Terrain.h"
#include "air/renderer/TerrainCoast.h"
#include "air/renderer/TerrainErosion.h"
#include "air/renderer/detail/PortableMath.h"
#include "air/renderer/detail/TerrainNoise.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <utility>

namespace air::renderer
{
namespace
{

using detail::GradientNoise;
using detail::Noise2;
using detail::SmoothStep;

constexpr i32 kStrideA = 16; // samples between the first pass's points
constexpr i32 kStrideB = 4;  // and the second's

i32 FloorDiv(i32 a, i32 b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

// The mountains' octaves: wavelength kWavelength / 2^k metres, each turned against the last; the first kRidged
// ridged.
constexpr float kWavelength = 4000.0f;
constexpr u32 kOctaves = 10;
constexpr u32 kRidged = 2;

float OctaveAmplitude(u32 k)
{
    float a = 1.0f;
    for (u32 i = 0; i < k; ++i)
    {
        a *= i == 0 ? 0.38f : (i < 3 ? 0.42f : (i < 5 ? 0.37f : 0.5f)); // slopes do not add up over the large ones
    }
    return a;
}

// Where a pass computes octave k: 0 or 1 (the coarsest pass whose spacing gives it 8 or 5 points a wavelength), 2 (per
// sample), 3: none (finer than two samples).
u32 OctavePass(float wavelength, float spacing)
{
    if (wavelength >= 8.0f * float(kStrideA) * spacing)
    {
        return 0;
    }
    if (wavelength >= 5.0f * float(kStrideB) * spacing)
    {
        return 1;
    }
    return wavelength >= 2.0f * spacing ? 2 : 3;
}

// The mountains' state between their octaves.
struct Mountain
{
    float sum = 0.0f;
    float weight = 1.0f; // the ridges' weight for their next octave
    float dx = 0.0f;     // the octaves' slopes so far (each in its own units): the erosion
    float dz = 0.0f;
};

// Octave k of the mountains at world position (x, z); returns its noise.
float MountainOctave(Mountain& m, u32 k, float x, float z, u32 seed)
{
    // Ranges run from north-west to south-east: the coordinates stretched across them (the large octaves only: the
    // finer ones' features would line up across the world).
    const float stretch = k < 2 ? 1.6f : (k < 4 ? 1.25f : 1.0f);
    float u = (0.8f * x + 0.6f * z) / kWavelength;
    float v = (-0.6f * x + 0.8f * z) / kWavelength * stretch;
    for (u32 i = 0; i < k; ++i)
    {
        const float tu = 0.8f * u - 0.6f * v;
        const float tv = 0.6f * u + 0.8f * v;
        u = 2.0f * tu;
        v = 2.0f * tv;
    }
    if (k < kRidged)
    {
        // Warped, so that the crests do not close into rings.
        u += 0.45f * detail::Fbm(u * 1.7f + 3.1f, v * 1.7f, seed + 61u + k, 2);
        v += 0.45f * detail::Fbm(u * 1.7f, v * 1.7f + 7.3f, seed + 67u + k, 2);
    }
    const Noise2 n = GradientNoise(u, v, seed + k * 131u);
    const float amplitude = OctaveAmplitude(k);
    if (k < kRidged)
    {
        // Ridged: crests where the noise crosses zero, each weighted by the crest of the one before. Their edge is
        // rounded over some 80 m (a smooth absolute value), finer than the finer octaves make it but wider than the
        // first pass's points, whose interpolation rings at a sharp one.
        const float round = 0.03f * float(1u << k);
        const float magnitude = std::sqrt(n.value * n.value + round * round) - round;
        const float crest = 1.0f - magnitude;
        const float signal = crest * crest;
        const float sign = n.value / (magnitude + round);
        m.dx -= 0.9f * crest * sign * n.dx;
        m.dz -= 0.9f * crest * sign * n.dy;
        m.sum += amplitude * signal * m.weight;
        // At most 1, smoothly (a kink would ring in the passes' interpolation, as pits along a line).
        const float w = signal * 1.5f;
        m.weight = w / std::sqrt(std::sqrt(1.0f + w * w * w * w));
    }
    else
    {
        // Eroded: weaker where the octaves before slope.
        m.dx += 0.5f * n.dx;
        m.dz += 0.5f * n.dy;
        m.sum += amplitude * n.value * (0.35f + 0.65f * m.weight) / (1.0f + m.dx * m.dx + m.dz * m.dz);
    }
    return n.value;
}

// The first pass's results, interpolated for the second.
struct Fields
{
    float region = 0.0f; // 0 plains .. 1 mountains
    float valley = 1.0f; // 0 on the valley's floor .. 1 away from it
    float hills = 0.0f;  // the hills' octaves, in [-1, 1]
    float sum = 0.0f;    // Mountain
    float weight = 1.0f;
    float dx = 0.0f;
    float dz = 0.0f;
};
constexpr u32 kFieldCount = sizeof(Fields) / sizeof(float);
static_assert(sizeof(Fields) == kFieldCount * sizeof(float));

// The second pass's, for the third: the height so far, how it changes with the mountains' last octaves (linear over
// what they add), and their state.
struct Detail
{
    float base = 0.0f;
    float gain = 0.0f;   // metres per unit of the mountains' sum
    float plains = 0.0f; // metres of the plains' roughness
    float weight = 1.0f;
    float dx = 0.0f;
    float dz = 0.0f;
};

constexpr float kMountainScale = 1.0f / 1.1f; // the mountains' sum to about [0, 1]
constexpr float kMountainHeight = 1200.0f;

// The height made of the fields, and how it changes with the mountains' sum.
float FieldsHeight(const Fields& f, float& gain, float& plains)
{
    const float region = std::clamp(f.region, 0.0f, 1.0f); // interpolation overshoots
    const float valley = std::clamp(f.valley, 0.0f, 1.0f);
    const float hills = 0.5f + 0.5f * std::clamp(f.hills, -1.0f, 1.0f);
    const float lift = region * region * (3.0f - 2.0f * region) * kMountainHeight;
    // The mountains: the ridges' sum, the highest rounded off (a soft cap).
    const float r = std::max(f.sum * kMountainScale, 0.0f);
    const float cap = 1.0f / (1.0f + 0.25f * r);
    // Rolling hills between the plains and the mountains.
    const float hillHeight = 45.0f + 230.0f * SmoothStep(0.02f, 0.35f, region) * (1.0f - 0.65f * region);
    float h = 36.0f + hillHeight * hills * hills + lift * r * cap;
    gain = cap * cap * lift * kMountainScale;
    // The valley: its floor flat, a few metres above the plains, its flanks steeper the higher the land around.
    const float floorHeight = 32.0f + 24.0f * region;
    float carve = 1.0f;
    if (h > floorHeight)
    {
        carve = 0.03f + 0.97f * SmoothStep(0.0f, 1.0f, valley);
        h = floorHeight + (h - floorHeight) * carve;
    }
    gain *= carve;
    plains = (0.4f + 0.8f * (1.0f - region)) * (0.3f + 0.7f * carve);
    return h;
}

// The first pass: the world's large shapes at world position (x, z), metres from its centre.
Fields FirstPass(float x, float z, float half, float spacing, u32 seed)
{
    Fields f;
    // Mountains to the north-east, plains to the south-west, the boundary wandering.
    const float drift = detail::Fbm(x / 4500.0f, z / 4500.0f, seed + 11u, 2);
    float region = 0.75f * drift + 0.6f * (0.85f * z + 0.4f * x) / half + 0.36f;
    // Lower towards the border, so the world ends in low hills rather than cliffs: along a rounded, wobbling line
    // (a superellipse's distance from the centre, warped), so that the mountains do not stand in a square.
    const float ax = std::abs(x) / half;
    const float az = std::abs(z) / half;
    const float round = std::sqrt(std::sqrt(ax * ax * ax * ax + az * az * az * az));
    const float wobble = 0.14f * detail::Fbm(x / 2800.0f + 3.1f, z / 2800.0f - 7.4f, seed + 13u, 3);
    region -= 1.0f * SmoothStep(0.55f, 1.05f, round + wobble);
    f.region = SmoothStep(-0.7f, 0.9f, region);
    // A river valley winding from west to east: where warped noise crosses zero.
    const float wx = x + 700.0f * detail::Fbm(x / 2600.0f + 5.2f, z / 2600.0f, seed + 23u, 3);
    const float wz = z + 700.0f * detail::Fbm(x / 2600.0f, z / 2600.0f + 1.7f, seed + 29u, 3);
    const float course = detail::Fbm(wx / 6000.0f, wz / 6000.0f, seed + 31u, 3) + 0.25f * (z - 0.3f * x) / half - 0.05f;
    f.valley = SmoothStep(0.012f, 0.28f, std::abs(course));
    f.hills = detail::Fbm(x / 1500.0f, z / 1500.0f, seed + 41u, 5, 0.5f);
    Mountain m;
    for (u32 k = 0; k < kOctaves && OctavePass(kWavelength / float(1u << k), spacing) == 0; ++k)
    {
        MountainOctave(m, k, x, z, seed);
    }
    f.sum = m.sum;
    f.weight = m.weight;
    f.dx = m.dx;
    f.dz = m.dz;
    return f;
}

// The world's large shapes eroded (TerrainErosion.cpp): the first pass's heights on a grid of kErosionStride samples
// over the whole world, their change by the erosion and how much each point drains, interpolated into the second
// pass. The same for every window of a world: made once while any terrain of it lives.
constexpr i32 kErosionStride = 32;
constexpr float kErosionUplift = 40.0f; // metres a step where the first pass reached 3/4 of kMountainHeight or more

struct ErodedWorld
{
    u32 side = 0;
    std::vector<float> change;  // metres
    std::vector<float> channel; // 0 on slopes .. 1 in a valley draining a few square kilometres
};

std::shared_ptr<const ErodedWorld> MakeErodedWorld(i32 worldQuads, float spacing, u32 seed)
{
    auto eroded = std::make_shared<ErodedWorld>();
    const u32 side = u32(worldQuads / kErosionStride) + 1;
    const float half = 0.5f * float(worldQuads) * spacing;
    std::vector<float> heights(size_t(side) * side);
    TaskSystem::Current().ParallelFor(side,
                                      [&](u32 z)
                                      {
                                          for (u32 x = 0; x < side; ++x)
                                          {
                                              const float wx = float(x) * float(kErosionStride) * spacing - half;
                                              const float wz = float(z) * float(kErosionStride) * spacing - half;
                                              float gain = 0.0f;
                                              float plains = 0.0f;
                                              heights[size_t(z) * side + x] =
                                                  FieldsHeight(FirstPass(wx, wz, half, spacing, seed), gain, plains);
                                          }
                                      });
    // The uplift: the more the higher the first pass made the ground (none on the plains and the valley's floor), so
    // that the balance keeps the ranges where they were; the start roughened a little, so that flow on smooth slopes
    // gathers.
    const TerrainErosion settings;
    std::vector<float> uplift(heights.size());
    std::vector<float> start(heights.size());
    std::vector<float> talus(heights.size());
    for (size_t p = 0; p < heights.size(); ++p)
    {
        const float rise = std::clamp((heights[p] - 100.0f) / (0.75f * kMountainHeight - 100.0f), 0.0f, 1.0f);
        uplift[p] = kErosionUplift * rise;
        const size_t column = p % side, row = p / side;
        const float wx = float(column) * float(kErosionStride) * spacing;
        const float wz = float(row) * float(kErosionStride) * spacing;
        start[p] = heights[p] + 12.0f * detail::Fbm(wx / 300.0f, wz / 300.0f, seed + 73u, 2) +
                   3.0f * (detail::NoiseUnit(detail::NoiseHash(i32(column), i32(row), seed + 71u)) - 0.5f);
        // Harder and softer ground: slopes standing between 30 and 38 degrees low down.
        talus[p] = 0.68f + 0.12f * detail::Fbm(wx / 450.0f + 1.7f, wz / 450.0f, seed + 79u, 2);
    }
    const ErodedTerrain grid =
        ErodeTerrain(std::move(start), uplift, talus, side, float(kErosionStride) * spacing, settings);
    eroded->side = side;
    eroded->change.resize(heights.size());
    eroded->channel.resize(heights.size());
    const double low = detail::PortableLog(3e4);
    const double high = detail::PortableLog(2e6);
    for (size_t p = 0; p < heights.size(); ++p)
    {
        eroded->change[p] = grid.heights[p] - heights[p];
        eroded->channel[p] = float(std::clamp((detail::PortableLog(grid.area[p]) - low) / (high - low), 0.0, 1.0));
    }
    return eroded;
}

std::shared_ptr<const ErodedWorld> ErodedWorldOf(i32 worldQuads, float spacing, u32 seed)
{
    using Key = std::pair<std::pair<i32, float>, u32>;
    static std::mutex mutex;
    static std::vector<std::pair<Key, std::weak_ptr<const ErodedWorld>>> made;
    static std::shared_ptr<const ErodedWorld> last;
    const Key key{{worldQuads, spacing}, seed};
    const std::scoped_lock lock(mutex); // callers wait for the erosion rather than repeat it
    for (const auto& [k, world] : made)
    {
        if (k == key)
        {
            if (std::shared_ptr<const ErodedWorld> alive = world.lock())
            {
                return alive;
            }
        }
    }
    std::shared_ptr<const ErodedWorld> world = MakeErodedWorld(worldQuads, spacing, seed);
    last = world;
    std::erase_if(made, [](const auto& entry) { return entry.second.expired(); });
    made.emplace_back(key, world);
    return world;
}

// Uniform cubic B-spline weights at t in [0, 1): smooth, never overshooting (a valley's V stays a V).
void SplineWeights(float t, float* w)
{
    const float u = 1.0f - t;
    w[0] = u * u * u / 6.0f;
    w[1] = (3.0f * t * t * t - 6.0f * t * t + 4.0f) / 6.0f;
    w[2] = (-3.0f * t * t * t + 3.0f * t * t + 3.0f * t + 1.0f) / 6.0f;
    w[3] = t * t * t / 6.0f;
}

// The eroded world's change and channel at sample (gx, gz) of the world.
std::pair<float, float> SampleEroded(const ErodedWorld& e, i32 gx, i32 gz)
{
    const i32 ix = FloorDiv(gx, kErosionStride);
    const i32 iz = FloorDiv(gz, kErosionStride);
    float wx[4];
    float wz[4];
    SplineWeights(float(gx - ix * kErosionStride) / float(kErosionStride), wx);
    SplineWeights(float(gz - iz * kErosionStride) / float(kErosionStride), wz);
    float change = 0.0f;
    float channel = 0.0f;
    const i32 last = i32(e.side) - 1;
    for (i32 j = 0; j < 4; ++j)
    {
        const size_t row = size_t(std::clamp(iz - 1 + j, 0, last)) * e.side;
        for (i32 i = 0; i < 4; ++i)
        {
            const size_t p = row + size_t(std::clamp(ix - 1 + i, 0, last));
            change += wz[j] * wx[i] * e.change[p];
            channel += wz[j] * wx[i] * e.channel[p];
        }
    }
    return {change, channel};
}

// Catmull-Rom weights at t in [0, 1).
void CubicWeights(float t, float* w)
{
    const float t2 = t * t;
    const float t3 = t2 * t;
    w[0] = 0.5f * (-t3 + 2.0f * t2 - t);
    w[1] = 0.5f * (3.0f * t3 - 5.0f * t2 + 2.0f);
    w[2] = 0.5f * (-3.0f * t3 + 4.0f * t2 + t);
    w[3] = 0.5f * (t3 - t2);
}

// A pass's points: indices [first, first + count) a side of a grid of points `stride` samples apart.
template <typename T> struct Grid
{
    i32 firstX = 0;
    i32 firstZ = 0;
    i32 count = 0;
    std::vector<T> points;
    T* Row(i32 z) { return points.data() + size_t(z - firstZ) * size_t(count) - firstX; }
    const T* Row(i32 z) const { return points.data() + size_t(z - firstZ) * size_t(count) - firstX; }
};

// The first pass's fields at point (bx, bz) of the second's grid.
Fields InterpolateFields(const Grid<Fields>& grid, i32 bx, i32 bz)
{
    constexpr i32 kRatio = kStrideA / kStrideB;
    const i32 ix = FloorDiv(bx, kRatio);
    const i32 iz = FloorDiv(bz, kRatio);
    float wx[4];
    float wz[4];
    CubicWeights(float(bx - ix * kRatio) / float(kRatio), wx);
    CubicWeights(float(bz - iz * kRatio) / float(kRatio), wz);
    float out[kFieldCount] = {};
    for (i32 j = 0; j < 4; ++j)
    {
        const float* row = reinterpret_cast<const float*>(grid.Row(iz - 1 + j) + ix - 1);
        for (u32 c = 0; c < kFieldCount; ++c)
        {
            out[c] += wz[j] * (wx[0] * row[c] + wx[1] * row[kFieldCount + c] + wx[2] * row[2 * kFieldCount + c] +
                               wx[3] * row[3 * kFieldCount + c]);
        }
    }
    Fields f;
    std::memcpy(&f, out, sizeof(f));
    return f;
}

std::shared_ptr<const Terrain> Generate(const ProceduralTerrain& desc)
{
    const i32 worldQuads = i32(gpu::kTerrainGrid << desc.levels);
    const u32 windowQuads = desc.windowQuads ? desc.windowQuads : u32(worldQuads);
    AIR_CHECK(desc.windowX % 64 == 0 && desc.windowZ % 64 == 0 && windowQuads % gpu::kTerrainGrid == 0 &&
                  i64(desc.windowX) + windowQuads <= worldQuads && i64(desc.windowZ) + windowQuads <= worldQuads,
              "procedural terrain: window {} {} of {} quads outside the world or unaligned", desc.windowX, desc.windowZ,
              windowQuads);
    u32 levels = 0;
    while ((gpu::kTerrainGrid << levels) < windowQuads)
    {
        ++levels;
    }
    AIR_CHECK((gpu::kTerrainGrid << levels) == windowQuads, "procedural terrain: window of {} quads, not 8 << n",
              windowQuads);
    const float spacing = desc.spacing;
    const float half = 0.5f * float(worldQuads) * spacing;
    const u32 seed = u32(desc.seed * 0x9e3779b97f4a7c15ull >> 32);
    const i32 x0 = i32(desc.windowX);
    const i32 z0 = i32(desc.windowZ);
    const i32 samples = i32(windowQuads) + 1;
    const auto world = [&](i32 g) { return (float(g) - 0.5f * float(worldQuads)) * spacing; };
    TaskSystem& tasks = TaskSystem::Current();
    const std::shared_ptr<const ErodedWorld> eroded = ErodedWorldOf(worldQuads, spacing, seed);

    // First pass: the points of the coarse grid around the window (and those beyond, for the interpolation).
    Grid<Fields> a;
    a.firstX = FloorDiv(x0, kStrideA) - 4;
    a.firstZ = FloorDiv(z0, kStrideA) - 4;
    a.count = i32(windowQuads) / kStrideA + 9;
    a.points.resize(size_t(a.count) * size_t(a.count));
    tasks.ParallelFor(u32(a.count),
                      [&](u32 row)
                      {
                          const i32 az = a.firstZ + i32(row);
                          Fields* out = a.Row(az);
                          for (i32 ax = a.firstX; ax < a.firstX + a.count; ++ax)
                          {
                              out[ax] = FirstPass(world(ax * kStrideA), world(az * kStrideA), half, spacing, seed);
                          }
                      });
    // The coast's shape on the first pass's grid (bilinear for every sample).
    Grid<CoastPlace> c;
    if (desc.coast.enabled)
    {
        c.firstX = FloorDiv(x0, kStrideA);
        c.firstZ = FloorDiv(z0, kStrideA);
        c.count = i32(windowQuads) / kStrideA + 2;
        c.points.resize(size_t(c.count) * size_t(c.count));
        tasks.ParallelFor(u32(c.count),
                          [&](u32 row)
                          {
                              const i32 cz = c.firstZ + i32(row);
                              CoastPlace* out = c.Row(cz);
                              for (i32 cx = c.firstX; cx < c.firstX + c.count; ++cx)
                              {
                                  out[cx] = CoastPlaceAt(desc.coast, world(cx * kStrideA), world(cz * kStrideA),
                                                         2.0f * half, seed);
                              }
                          });
    }
    // Second pass.
    Grid<Detail> b;
    b.firstX = FloorDiv(x0, kStrideB) - 2;
    b.firstZ = FloorDiv(z0, kStrideB) - 2;
    b.count = i32(windowQuads) / kStrideB + 5;
    b.points.resize(size_t(b.count) * size_t(b.count));
    tasks.ParallelFor(
        u32(b.count),
        [&](u32 row)
        {
            const i32 bz = b.firstZ + i32(row);
            Detail* out = b.Row(bz);
            const float z = world(bz * kStrideB);
            for (i32 bx = b.firstX; bx < b.firstX + b.count; ++bx)
            {
                const float x = world(bx * kStrideB);
                Fields f = InterpolateFields(a, bx, bz);
                f.hills += 0.04f * detail::Fbm(x / 47.0f, z / 47.0f, seed + 43u, 2, 0.5f);
                Mountain m{f.sum, f.weight, f.dx, f.dz};
                for (u32 k = 0; k < kOctaves; ++k)
                {
                    if (OctavePass(kWavelength / float(1u << k), spacing) == 1)
                    {
                        MountainOctave(m, k, x, z, seed);
                    }
                }
                // The finer octaves weaker on the rivers' floors.
                const auto [change, channel] = SampleEroded(*eroded, bx * kStrideB, bz * kStrideB);
                const float fine = 1.0f - 0.6f * channel;
                f.sum += (m.sum - f.sum) * fine;
                Detail& d = out[bx];
                d.base = FieldsHeight(f, d.gain, d.plains) + change;
                d.gain *= fine;
                d.weight = m.weight;
                d.dx = m.dx;
                d.dz = m.dz;
            }
        },
        4);
    // Third pass: every sample, the height interpolated (Catmull-Rom), the octaves' state too (bilinear), its last
    // octaves, quantized.
    Terrain::Desc terrainDesc;
    terrainDesc.levels = levels;
    terrainDesc.spacing = spacing;
    terrainDesc.originX = world(x0);
    terrainDesc.originZ = world(z0);
    terrainDesc.heightBase = 0.0f;
    terrainDesc.heightStep = 1.0f / 32.0f;
    // At a 4% grade a single 1/32 m step terraces almost 80 cm of beach.
    // Center the fine band on the sea in world coordinates, also for windows.
    if (desc.coast.enabled)
    {
        const float start =
            std::floor(desc.coast.seaLevel / terrainDesc.heightStep + 0.5f) - 0.5f * float(gpu::kTerrainFineRange);
        if (start >= 0.0f && start <= float(gpu::kTerrainCoarseStart - gpu::kTerrainFineRange))
            terrainDesc.heightFocus = u32(start) + 1u;
    }
    float cubic[kStrideB][4];
    for (i32 t = 0; t < kStrideB; ++t)
    {
        CubicWeights(float(t) / float(kStrideB), cubic[t]);
    }
    u32 fine[kOctaves];
    u32 fineCount = 0;
    for (u32 k = 0; k < kOctaves; ++k)
    {
        if (OctavePass(kWavelength / float(1u << k), spacing) == 2)
        {
            fine[fineCount++] = k;
        }
    }
    std::vector<u16> heights(size_t(samples) * size_t(samples));
    u16* const heightOut = heights.data();
    const float inverseStep = 1.0f / terrainDesc.heightStep;
    tasks.ParallelFor(
        u32(samples),
        [&](u32 row)
        {
            const i32 gz = z0 + i32(row);
            const i32 iz = FloorDiv(gz, kStrideB);
            const i32 tz = gz - iz * kStrideB;
            const float* wz = cubic[tz];
            const float fz = float(tz) / float(kStrideB);
            const float z = world(gz);
            const Detail* rows[4] = {b.Row(iz - 1), b.Row(iz), b.Row(iz + 1), b.Row(iz + 2)};
            u16* line = heightOut + size_t(row) * size_t(samples);
            for (i32 i = 0; i < samples; ++i)
            {
                const i32 gx = x0 + i;
                const i32 ix = FloorDiv(gx, kStrideB);
                const i32 tx = gx - ix * kStrideB;
                const float* wx = cubic[tx];
                float base = 0.0f;
                for (i32 j = 0; j < 4; ++j)
                {
                    const Detail* p = rows[j] + ix - 1;
                    base += wz[j] * (wx[0] * p[0].base + wx[1] * p[1].base + wx[2] * p[2].base + wx[3] * p[3].base);
                }
                const float fx = float(tx) / float(kStrideB);
                const Detail& d00 = rows[1][ix];
                const Detail& d10 = rows[1][ix + 1];
                const Detail& d01 = rows[2][ix];
                const Detail& d11 = rows[2][ix + 1];
                const float w00 = (1.0f - fx) * (1.0f - fz);
                const float w10 = fx * (1.0f - fz);
                const float w01 = (1.0f - fx) * fz;
                const float w11 = fx * fz;
                Mountain m;
                m.weight = w00 * d00.weight + w10 * d10.weight + w01 * d01.weight + w11 * d11.weight;
                m.dx = w00 * d00.dx + w10 * d10.dx + w01 * d01.dx + w11 * d11.dx;
                m.dz = w00 * d00.dz + w10 * d10.dz + w01 * d01.dz + w11 * d11.dz;
                const float gain = w00 * d00.gain + w10 * d10.gain + w01 * d01.gain + w11 * d11.gain;
                const float plains = w00 * d00.plains + w10 * d10.plains + w01 * d01.plains + w11 * d11.plains;
                float rough = 0.0f;
                for (u32 o = 0; o < fineCount; ++o)
                {
                    rough +=
                        OctaveAmplitude(fine[o]) / OctaveAmplitude(7) * MountainOctave(m, fine[o], world(gx), z, seed);
                }
                float h = base + gain * m.sum + plains * rough;
                if (desc.coast.enabled)
                {
                    const i32 cx = FloorDiv(gx, kStrideA);
                    const i32 cz = FloorDiv(gz, kStrideA);
                    const float ux = float(gx - cx * kStrideA) / float(kStrideA);
                    const float uz = float(gz - cz * kStrideA) / float(kStrideA);
                    const CoastPlace* c0 = c.Row(cz);
                    const CoastPlace* c1 = c.Row(cz + 1);
                    const CoastPlace place =
                        CoastMix(CoastMix(c0[cx], c0[cx + 1], ux), CoastMix(c1[cx], c1[cx + 1], ux), uz);
                    h = CoastHeight(desc.coast, place, h);
                }
                const float value = std::floor(
                    gpu::TerrainHeightCode((h - terrainDesc.heightBase) * inverseStep, terrainDesc.heightFocus) + 0.5f);
                line[i] = u16(std::clamp(value, 0.0f, 65535.0f));
            }
        },
        16);
    std::vector<TerrainLayer> layers;
    if (desc.textureSize > 0)
    {
        layers = MakeTerrainLayers(desc.textureSize, desc.seed);
    }
    TerrainLook look = desc.look;
    if (desc.coast.enabled)
    {
        look.shoreLine = desc.coast.seaLevel + 2.5f;
        look.seaLevel = desc.coast.seaLevel;
    }
    return std::make_shared<const Terrain>(terrainDesc, std::move(heights), std::move(layers), look);
}

} // namespace

std::shared_ptr<const Terrain> MakeProceduralTerrain(const ProceduralTerrain& desc)
{
    // Scenes made of the same world share it (the test scenes' cameras): made once while any of them lives, and the
    // last one made is kept (scenes made one after the other, as the tests do, make it once).
    static std::mutex mutex;
    static std::vector<std::pair<ProceduralTerrain, std::weak_ptr<const Terrain>>> made;
    static std::shared_ptr<const Terrain> last;
    {
        const std::scoped_lock lock(mutex);
        for (const auto& [key, terrain] : made)
        {
            if (key == desc)
            {
                if (std::shared_ptr<const Terrain> alive = terrain.lock())
                {
                    return alive;
                }
            }
        }
    }
    std::shared_ptr<const Terrain> terrain = Generate(desc);
    const std::scoped_lock lock(mutex);
    last = terrain;
    std::erase_if(made, [](const auto& entry) { return entry.second.expired(); });
    made.emplace_back(desc, terrain);
    return terrain;
}

} // namespace air::renderer
