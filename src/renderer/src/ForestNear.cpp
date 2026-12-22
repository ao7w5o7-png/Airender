#include "air/renderer/ForestNear.h"

#include "../shaders/ForestManageShared.h"
#include "air/core/Assert.h"

#include <algorithm>
#include <cmath>

namespace air::renderer
{

static_assert(kForestChunkPlants == gpu::kForestChunkPlants);

namespace
{

// A cell's plants are taken from its task this many Moves after it began, whether or not they could have been before:
// what a frame shows does not depend on how fast the tasks ran, and few frames find one that has not.
constexpr u64 kLatency = 8;
// Cells beyond a layer's reach are made this far ahead, and given up this far out (in cells).
constexpr float kAhead = 1.0f;
constexpr float kKeep = 1.5f;

// How far any of a layer's plants is drawn.
float LayerReach(const Forest& forest, const ForestLayer& layer)
{
    float reach = 0.0f;
    for (const u32 m : layer.models)
    {
        reach = std::max(reach, forest.models[m].radius);
    }
    return reach;
}

// From (x, z) to the nearest point of a layer's cell.
float CellDistance(const ForestLayer& layer, u32 cellX, u32 cellZ, float x, float z)
{
    const float x0 = layer.x + float(cellX) * layer.cellSize;
    const float z0 = layer.z + float(cellZ) * layer.cellSize;
    const float dx = std::max({x0 - x, x - (x0 + layer.cellSize), 0.0f});
    const float dz = std::max({z0 - z, z - (z0 + layer.cellSize), 0.0f});
    return std::sqrt(dx * dx + dz * dz);
}

// Calls fn(x, z) for the layer's cells within `radius` of (x, z), row by row.
template <typename F> void ForCellsWithin(const ForestLayer& layer, float x, float z, float radius, F&& fn)
{
    const float top = float(layer.side) - 1.0f;
    const auto cell = [&](float at, float corner)
    { return std::clamp(std::floor((at - corner) / layer.cellSize), 0.0f, top); };
    const u32 x0 = u32(cell(x - radius, layer.x));
    const u32 x1 = u32(cell(x + radius, layer.x));
    const u32 z1 = u32(cell(z + radius, layer.z));
    for (u32 cz = u32(cell(z - radius, layer.z)); cz <= z1; ++cz)
    {
        for (u32 cx = x0; cx <= x1; ++cx)
        {
            if (CellDistance(layer, cx, cz, x, z) <= radius)
            {
                fn(cx, cz);
            }
        }
    }
}

// The bits of a number below 2^16, apart by one each: two of them interleaved are a place along the Z-curve.
u32 Spread(u32 v)
{
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    v = (v | (v << 2)) & 0x33333333u;
    return (v | (v << 1)) & 0x55555555u;
}

// A cell's plants, those close to one another together: along the Z-curve through it.
std::vector<ForestPlant> CellPlants(const ForestLayer& layer, u32 x, u32 z)
{
    std::vector<ForestPlant> plants;
    layer.place(x, z, plants);
    const float x0 = layer.x + float(x) * layer.cellSize;
    const float z0 = layer.z + float(z) * layer.cellSize;
    std::vector<std::pair<u32, u32>> order(plants.size());
    for (size_t i = 0; i < plants.size(); ++i)
    {
        const auto step = [&](float at) { return u32(std::clamp(at / layer.cellSize * 1024.0f, 0.0f, 1023.0f)); };
        order[i] = {Spread(step(plants[i].x - x0)) | Spread(step(plants[i].z - z0)) << 1, u32(i)};
    }
    std::sort(order.begin(), order.end());
    std::vector<ForestPlant> sorted(plants.size());
    for (size_t i = 0; i < plants.size(); ++i)
    {
        sorted[i] = plants[order[i].second];
    }
    return sorted;
}

u32 ChunksOf(u32 plants)
{
    return (plants + kForestChunkPlants - 1) / kForestChunkPlants;
}

} // namespace

u32 ForestNearChunks(const Forest& forest)
{
    double chunks = 0.0;
    for (const ForestLayer& layer : forest.layers)
    {
        std::vector<float> values(layer.cellPlants.size());
        for (size_t c = 0; c < values.size(); ++c)
        {
            // (its last chunk partly empty)
            values[c] = layer.cellPlants[c] > 0.0f ? layer.cellPlants[c] / float(kForestChunkPlants) + 1.0f : 0.0f;
        }
        const float reach = LayerReach(forest, layer) + kKeep * layer.cellSize;
        const float r = reach / layer.cellSize;
        chunks += MostAboutCamera(layer, reach, values,
                                  [r](float x, float z)
                                  {
                                      const float dx = std::max({x, -x - 1.0f, 0.0f});
                                      const float dz = std::max({z, -z - 1.0f, 0.0f});
                                      return dx * dx + dz * dz <= r * r ? 1.0 : 0.0;
                                  });
    }
    return u32(std::ceil(1.5 * chunks));
}

double MostAboutCamera(const ForestLayer& layer, float reach, std::span<const float> values,
                       const std::function<double(float x, float z)>& weight)
{
    AIR_CHECK(values.size() == size_t(layer.side) * layer.side, "a layer of {} x {} cells, {} values", layer.side,
              layer.side, values.size());
    // The camera at four places of each cell: per place the cells about it that count.
    struct Neighbour
    {
        int x = 0;
        int z = 0;
        float weight = 0.0f;
    };
    const int side = int(layer.side);
    const int n = std::min(int(std::ceil(reach / layer.cellSize)) + 1, side);
    std::vector<double> best(layer.side, 0.0);
    for (u32 place = 0; place < 4; ++place)
    {
        const float atX = place % 2 == 0 ? 0.25f : 0.75f;
        const float atZ = place / 2 == 0 ? 0.25f : 0.75f;
        std::vector<Neighbour> cells;
        for (int z = -n; z <= n; ++z)
        {
            for (int x = -n; x <= n; ++x)
            {
                const double w = weight(float(x) - atX, float(z) - atZ);
                if (w != 0.0)
                {
                    cells.push_back({x, z, float(w)});
                }
            }
        }
        TaskSystem::Current().ParallelFor(layer.side,
                                          [&](u32 row)
                                          {
                                              for (int column = 0; column < side; ++column)
                                              {
                                                  double sum = 0.0;
                                                  for (const Neighbour& c : cells)
                                                  {
                                                      const int x = column + c.x;
                                                      const int z = int(row) + c.z;
                                                      if (x >= 0 && x < side && z >= 0 && z < side)
                                                      {
                                                          sum += double(c.weight *
                                                                        values[size_t(z) * layer.side + size_t(x)]);
                                                      }
                                                  }
                                                  best[row] = std::max(best[row], sum);
                                              }
                                          });
    }
    return best.empty() ? 0.0 : *std::max_element(best.begin(), best.end());
}

std::vector<ForestPlant> ForestLayerPlants(const Forest& forest, float3 eye)
{
    std::vector<ForestPlant> plants;
    for (const ForestLayer& layer : forest.layers)
    {
        std::vector<std::pair<u32, u32>> cells;
        ForCellsWithin(layer, eye.x, eye.z, LayerReach(forest, layer), [&](u32 x, u32 z) { cells.push_back({x, z}); });
        std::vector<std::vector<ForestPlant>> made(cells.size());
        TaskSystem::Current().ParallelFor(u32(cells.size()),
                                          [&](u32 i)
                                          {
                                              made[i] = CellPlants(layer, cells[i].first, cells[i].second);
                                              std::erase_if(
                                                  made[i], [&](const ForestPlant& p)
                                                  { return ChooseForestLevel(forest, p, eye) == kForestNoLevel; });
                                          });
        for (const std::vector<ForestPlant>& cell : made)
        {
            plants.insert(plants.end(), cell.begin(), cell.end());
        }
    }
    return plants;
}

ForestNearPlants::ForestNearPlants(const Forest& forest, u32 chunks)
{
    for (const ForestLayer& layer : forest.layers)
    {
        Layer& l = mLayers.emplace_back();
        l.layer = &layer;
        l.reach = LayerReach(forest, layer);
        // Wide enough that no two cells within what a Move keeps share a place.
        l.window = std::min(u32(std::ceil(2.0f * (l.reach / layer.cellSize + kKeep))) + 2, layer.side);
        l.cells.resize(size_t(l.window) * l.window);
    }
    mFree.resize(chunks);
    for (u32 i = 0; i < chunks; ++i)
    {
        mFree[i] = chunks - 1 - i;
    }
}

ForestNearPlants::~ForestNearPlants()
{
    for (const Layer& l : mLayers)
    {
        for (const Cell& cell : l.cells)
        {
            if (cell.task.IsValid())
            {
                cell.task.Wait();
            }
        }
    }
}

void ForestNearPlants::GiveUp(Cell& cell)
{
    if (cell.task.IsValid())
    {
        cell.task.Wait(); // (it writes the cell's plants)
        cell.task = {};
    }
    for (const u32 chunk : cell.chunks)
    {
        mChanges.push_back({chunk, {}});
        mLeaving.push_back({chunk, mMove});
    }
    mPlants -= cell.placed ? cell.plantCount : 0;
    cell.chunks.clear();
    cell.plants.clear();
    cell.placed = false;
    cell.used = false;
}

bool ForestNearPlants::Place(Cell& cell)
{
    if (cell.task.IsValid())
    {
        cell.task.Wait();
        cell.task = {};
        cell.plantCount = u32(cell.plants.size());
    }
    const u32 count = ChunksOf(cell.plantCount);
    if (count > mFree.size())
    {
        return false;
    }
    // Runs of the same length, but for one.
    for (u32 i = 0; i < count; ++i)
    {
        const u32 first = u32(u64(cell.plantCount) * i / count);
        const u32 end = u32(u64(cell.plantCount) * (i + 1) / count);
        const u32 chunk = mFree.back();
        mFree.pop_back();
        cell.chunks.push_back(chunk);
        mChanges.push_back({chunk, {cell.plants.data() + first, end - first}});
    }
    mPlants += cell.plantCount;
    mLast.push_back(std::move(cell.plants)); // (its storage stays where the changes say)
    cell.plants = {};
    cell.placed = true;
    return true;
}

void ForestNearPlants::TakeBack(u64 move, std::span<const u32> drawn)
{
    std::erase_if(mLeaving,
                  [&](const Leaving& l)
                  {
                      if (l.move > move || drawn[l.chunk] > 0)
                      {
                          return false;
                      }
                      mFree.push_back(l.chunk);
                      return true;
                  });
}

std::span<const ForestNearPlants::Change> ForestNearPlants::Move(float3 eye)
{
    ++mMove;
    mChanges.clear();
    mLast.clear();
    mWaiting = 0;
    for (Layer& l : mLayers)
    {
        const ForestLayer& layer = *l.layer;
        const auto cellAt = [&](u32 x, u32 z) -> Cell&
        { return l.cells[size_t(z % l.window) * l.window + x % l.window]; };
        for (Cell& cell : l.cells)
        {
            if (cell.used && CellDistance(layer, cell.x, cell.z, eye.x, eye.z) > l.reach + kKeep * layer.cellSize)
            {
                GiveUp(cell);
            }
        }
        // Every task begins before any is waited for: a cut's run side by side.
        ForCellsWithin(layer, eye.x, eye.z, l.reach + kAhead * layer.cellSize,
                       [&](u32 x, u32 z)
                       {
                           Cell& cell = cellAt(x, z);
                           if (!cell.used)
                           {
                               cell.used = true;
                               cell.x = x;
                               cell.z = z;
                               cell.due = mMove + kLatency;
                               // Normal, not Background: a frame may wait for it.
                               cell.task = TaskSystem::Current().Launch(
                                   "Forest.NearPlants", [&layer, &cell, x, z]
                                   { cell.plants = CellPlants(layer, x, z); }, {}, TaskPriority::Normal);
                           }
                       });
    }
    // Those within the reach first: the others can wait for chunks.
    for (const bool within : {true, false})
    {
        for (Layer& l : mLayers)
        {
            for (Cell& cell : l.cells)
            {
                if (cell.used && !cell.placed && (within || mMove >= cell.due) &&
                    (CellDistance(*l.layer, cell.x, cell.z, eye.x, eye.z) <= l.reach) == within && !Place(cell))
                {
                    mWaiting += within ? 1 : 0;
                }
            }
        }
    }
    return mChanges;
}

} // namespace air::renderer
