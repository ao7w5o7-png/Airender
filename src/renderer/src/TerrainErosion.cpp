// The procedural world's rivers and slopes (air/renderer/TerrainErosion.h, docs/architecture.md §8.30): heights on a
// coarse grid raised by an uplift and eroded by the stream power law, solved implicitly along the flow (Braun and
// Willett, 2013), towards the balance of the two that shapes real ranges: valleys branching up into every slope. Every
// step fills the grid's depressions and orders its points by a priority flood from the border (Barnes, Lehman and
// Mulla, 2014), routes each point to its steepest lower neighbour, counts the points each drains, lowers each towards
// its receiver by K dt A^m / distance (rivers cut their valleys, the more the larger their basin), then lets hillslopes
// creep and slopes steeper than the talus angle collapse. A^m comes from a table of the counts' powers made with the
// portable power (PortableMath.h): the C library's pow may round differently from platform to platform.

#include "air/renderer/TerrainErosion.h"

#include "air/core/Assert.h"
#include "air/core/TaskSystem.h"
#include "air/renderer/detail/PortableMath.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>

namespace air::renderer
{
namespace
{

constexpr i32 kOffsets[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};

// A height and a point as a key whose order is the heights' exactly (a float's bits order as it does with the sign bit
// set for positive ones and every bit flipped for negative ones), ties broken by the point: a total order, so that any
// heap pops the same sequence, and every point after each of its lower neighbours (one not popped yet would have been
// raised above it). Heights rounded to a key's 4 mm (2^-8 m at 32768 m) tied a filled flat's 1 mm steps, which then
// popped by index: points before the receivers they drain to, whose drained areas were lost downstream.
u64 FloodKey(float height, u32 point)
{
    const u32 bits = std::bit_cast<u32>(height + 0.0f); // -0 as +0
    return u64((bits >> 31) != 0u ? ~bits : bits | 0x80000000u) << 32 | point;
}

} // namespace

float TerrainSteepestSlope(float talus, float below, const TerrainErosion& settings)
{
    const float high = std::clamp((below - 200.0f) / (settings.talusHeight - 200.0f), 0.0f, 1.0f);
    return talus * (1.0f + settings.talusRise * high);
}

void FillTerrainDepressions(std::vector<float>& h, u32 side, float lift, std::vector<u32>& order)
{
    AIR_CHECK(side >= 3 && h.size() == size_t(side) * side, "terrain flood: {} heights for {} a side", h.size(), side);
    const u32 count = side * side;
    order.resize(count);
    std::vector<u8> visited(count);
    std::vector<u64> heap;
    heap.reserve(count);
    for (u32 z = 0; z < side; ++z)
    {
        for (u32 x = 0; x < side; ++x)
        {
            if (x == 0 || z == 0 || x == side - 1 || z == side - 1)
            {
                const u32 p = z * side + x;
                visited[p] = 1;
                heap.push_back(FloodKey(h[p], p));
            }
        }
    }
    std::make_heap(heap.begin(), heap.end(), std::greater<>());
    u32 popped = 0;
    while (!heap.empty())
    {
        std::pop_heap(heap.begin(), heap.end(), std::greater<>());
        const u32 p = u32(heap.back());
        heap.pop_back();
        order[popped++] = p;
        const i32 px = i32(p % side);
        const i32 pz = i32(p / side);
        for (const auto& offset : kOffsets)
        {
            const i32 nx = px + offset[0];
            const i32 nz = pz + offset[1];
            if (nx < 0 || nz < 0 || nx >= i32(side) || nz >= i32(side))
            {
                continue;
            }
            const u32 n = u32(nz) * side + u32(nx);
            if (visited[n])
            {
                continue;
            }
            visited[n] = 1;
            h[n] = std::max(h[n], h[p] + lift);
            heap.push_back(FloodKey(h[n], n));
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        }
    }
    AIR_CHECK(popped == count, "terrain flood: reached {} of {} points", popped, count);
}

ErodedTerrain ErodeTerrain(std::vector<float> h, std::span<const float> uplift, std::span<const float> talus, u32 side,
                           float spacing, const TerrainErosion& settings)
{
    AIR_CHECK(side >= 3 && h.size() == size_t(side) * side && uplift.size() == h.size() && talus.size() == h.size(),
              "terrain erosion: {} heights, {} uplifts and {} slopes for {} a side", h.size(), uplift.size(),
              talus.size(), side);
    TaskSystem& tasks = TaskSystem::Current();
    const u32 count = side * side;
    std::vector<u32> order;
    std::vector<u32> receiver(count);
    std::vector<float> reach(count); // the distance to the receiver
    std::vector<u32> drained(count); // points each drains, its own included
    std::vector<float> change(count);
    // A^m = spacing^2m n^m for n points drained.
    std::vector<float> power(count + 1);
    tasks.ParallelFor(
        count + 1, [&](u32 n) { power[n] = float(detail::PortablePow(double(n), double(settings.concavity))); }, 1024);
    const float areaPower = float(detail::PortablePow(double(spacing) * double(spacing), double(settings.concavity)));
    const float diagonal = spacing * std::sqrt(2.0f);
    const float distance[8] = {spacing, spacing, spacing, spacing, diagonal, diagonal, diagonal, diagonal};
    const float lift = 1e-3f; // a filled depression's slope a point, so that every point has a lower neighbour
    // What slides from point a to its neighbour b (direction k) a step: a tenth of how far a stands above the talus
    // slope from b.
    const auto slide = [&](u32 a, u32 b, u32 k)
    {
        const float excess = h[a] - h[b] - TerrainSteepestSlope(talus[a], h[b], settings) * distance[k];
        return excess > 0.0f ? 0.1f * excess : 0.0f;
    };
    for (u32 step = 0; step < settings.steps; ++step)
    {
        // Depressions filled and the points ordered from the border inwards, every one after its lower neighbours.
        FillTerrainDepressions(h, side, lift, order);
        // Each point's receiver: its steepest lower neighbour (the border's points are their own).
        tasks.ParallelFor(
            side,
            [&](u32 z)
            {
                for (u32 x = 0; x < side; ++x)
                {
                    const u32 p = z * side + x;
                    receiver[p] = p;
                    reach[p] = spacing;
                    if (x == 0 || z == 0 || x == side - 1 || z == side - 1)
                    {
                        continue;
                    }
                    float steepest = 0.0f;
                    for (u32 k = 0; k < 8; ++k)
                    {
                        const u32 n = (z + u32(kOffsets[k][1])) * side + x + u32(kOffsets[k][0]);
                        const float drop = (h[p] - h[n]) / distance[k];
                        if (drop > steepest)
                        {
                            steepest = drop;
                            receiver[p] = n;
                            reach[p] = distance[k];
                        }
                    }
                }
            },
            8);
        // The points each drains: down the flow, from the highest points.
        std::fill(drained.begin(), drained.end(), 1u);
        for (u32 o = count; o-- > 0;)
        {
            const u32 p = order[o];
            if (receiver[p] != p)
            {
                drained[receiver[p]] += drained[p];
            }
        }
        // The uplift and the rivers' incision, implicit: up the flow, each receiver already lowered; no steeper than
        // the talus angle towards it (what would be collapses).
        for (u32 o = 0; o < count; ++o)
        {
            const u32 p = order[o];
            const u32 r = receiver[p];
            if (r != p)
            {
                const float f = settings.erodibility * areaPower * power[drained[p]] / reach[p];
                const float steepest = TerrainSteepestSlope(talus[p], h[r], settings);
                h[p] = std::min((h[p] + uplift[p] + f * h[r]) / (1.0f + f), h[r] + steepest * reach[p]);
            }
        }
        // Hillslopes: creep, and what stands steeper than the talus angle slides down; each point gathers what leaves
        // it and what comes from its inner neighbours (the border sheds nothing).
        tasks.ParallelFor(
            side - 2,
            [&](u32 row)
            {
                const u32 z = row + 1;
                for (u32 x = 1; x + 1 < side; ++x)
                {
                    const u32 p = z * side + x;
                    float c = settings.creep * (h[p - 1] + h[p + 1] + h[p - side] + h[p + side] - 4.0f * h[p]);
                    for (u32 k = 0; k < 8; ++k)
                    {
                        const u32 nx = x + u32(kOffsets[k][0]);
                        const u32 nz = z + u32(kOffsets[k][1]);
                        const u32 n = nz * side + nx;
                        c -= slide(p, n, k);
                        if (nx != 0 && nz != 0 && nx != side - 1 && nz != side - 1)
                        {
                            c += slide(n, p, k);
                        }
                    }
                    change[p] = c;
                }
            },
            8);
        tasks.ParallelFor(
            side - 2,
            [&](u32 row)
            {
                const u32 z = row + 1;
                for (u32 x = 1; x + 1 < side; ++x)
                {
                    h[z * side + x] += change[z * side + x];
                }
            },
            8);
    }
    std::vector<float> area(count);
    for (u32 p = 0; p < count; ++p)
    {
        area[p] = float(drained[p]) * spacing * spacing;
    }
    return {std::move(h), std::move(area)};
}

} // namespace air::renderer
