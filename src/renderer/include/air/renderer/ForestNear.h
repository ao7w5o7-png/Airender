#pragma once

// The plants of a forest's layers about a camera (Forest::layers, docs/architecture.md §8.42): undergrowth and small
// things on the ground, of which there are too many to keep them all. A layer's cells within its reach of the camera
// (the furthest any of its models is drawn) hold their plants; those a cell further out are made ahead of the camera,
// on tasks, and a cell is given up half a cell beyond that. So a plant is there before it is near enough to be drawn,
// however the camera moves: cells within the reach that are not ready (a cut) are waited for.
//
// A cell's plants lie in chunks: runs of at most kForestChunkPlants of them that stand close to one another, out
// of a fixed number of chunks, each a place in the GPU's tables (ForestScene) with a TLAS partition of its own. A chunk
// given up takes other plants once the GPU has none of its own at a level any more (TakeBack).

#include "air/core/TaskSystem.h"
#include "air/renderer/Forest.h"

#include <functional>
#include <span>
#include <vector>

namespace air::renderer
{

inline constexpr u32 kForestChunkPlants = 512;

// The chunks for the layers' plants: about what those about a camera take at most, wherever it is, and half as many
// again (the cells hold more than on average, and a camera leaves some behind).
u32 ForestNearChunks(const Forest& forest);
// The most that a layer's cells about a camera add up to, wherever over the layer it stands: `values` per cell, row by
// row, times `weight(x, z)` of where the cell's corner lies from the camera, in cells (0 beyond `reach` metres).
double MostAboutCamera(const ForestLayer& layer, float reach, std::span<const float> values,
                       const std::function<double(float x, float z)>& weight);

// The layers' plants a camera at `eye` draws (ChooseForestLevel), layer by layer and cell by cell.
std::vector<ForestPlant> ForestLayerPlants(const Forest& forest, float3 eye);

class ForestNearPlants
{
public:
    // A chunk that takes other plants: its own now, none where its cell was given up.
    struct Change
    {
        u32 chunk = 0;
        std::span<const ForestPlant> plants; // until the next Move
    };

    // `forest` (its models and layers) outlives this. `chunks`: how many there are (ForestNearChunks); a cell that
    // finds too few left waits for some.
    ForestNearPlants(const Forest& forest, u32 chunks);
    ~ForestNearPlants(); // waits for its tasks
    ForestNearPlants(const ForestNearPlants&) = delete;
    ForestNearPlants& operator=(const ForestNearPlants&) = delete;

    // The changes for a camera at `eye`, each chunk's at most once. A frame's: the one thread that builds it.
    std::span<const Change> Move(float3 eye);
    u64 Moves() const { return mMove; }

    // What the GPU drew at the end of the frame of Move number `move`: `drawn[c]` plants of chunk c. The chunks given
    // up by then of which it drew none are free again.
    void TakeBack(u64 move, std::span<const u32> drawn);

    u32 Plants() const { return mPlants; } // in the chunks, but those given up
    u32 FreeChunks() const { return u32(mFree.size()); }
    u32 Waiting() const { return mWaiting; } // cells within their reach that found too few chunks in the last Move

private:
    struct Cell
    {
        bool used = false;
        bool placed = false; // its plants are in its chunks
        u32 x = 0;
        u32 z = 0;
        u64 due = 0; // the Move that takes its plants from its task
        TaskHandle task;
        std::vector<ForestPlant> plants; // the task's; empty once their chunks have them
        u32 plantCount = 0;
        std::vector<u32> chunks;
    };
    struct Layer
    {
        const ForestLayer* layer = nullptr;
        float reach = 0.0f;
        u32 window = 0;          // cells along each side of the window about the camera
        std::vector<Cell> cells; // those of the window: cell (x, z) at (x mod window, z mod window)
    };

    void GiveUp(Cell& cell);
    bool Place(Cell& cell); // false: too few chunks left

    struct Leaving
    {
        u32 chunk = 0;
        u64 move = 0; // the Move that gave it up
    };

    std::vector<Layer> mLayers;
    std::vector<u32> mFree; // chunks that hold nothing, the last taken first
    std::vector<Leaving> mLeaving;
    std::vector<Change> mChanges;
    std::vector<std::vector<ForestPlant>> mLast; // the plants the last changes name
    u64 mMove = 0;
    u32 mPlants = 0;
    u32 mWaiting = 0;
};

} // namespace air::renderer
