#include "air/renderer/River.h"

#include "air/core/Assert.h"
#include "air/core/Log.h"
#include "air/core/TaskSystem.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <memory>
#include <numeric>
#include <optional>

namespace air::renderer
{
using hlsl::float2;
namespace
{

constexpr float kGravity = 9.81f;
constexpr float kDry = 2e-3f; // metres: water shallower than this neither flows nor shows
// A cell stores a share of the water its rising level takes in, so that a pool's level settles in a fraction of the
// time a real one's would; the steady flow is the same. At least this share, and twice Froude's number squared: over
// depths a step old the levels would swing at less than a quarter of that.
constexpr float kStore = 0.005f;

float SmoothStep(float low, float high, float x)
{
    const float t = std::clamp((x - low) / (high - low), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Loops over many cells go in chunks of this many, side by side. Sums add the chunks' own in their order: the flow does
// not depend on the threads.
constexpr size_t kChunk = 2048;

template <typename F> void EachChunk(size_t count, F&& body)
{
    const u32 chunks = u32((count + kChunk - 1) / kChunk);
    const auto run = [&](u32 i) { body(i * kChunk, std::min(count, (i + 1) * kChunk)); };
    if (chunks > 1)
    {
        TaskSystem::Current().ParallelFor(chunks, run);
    }
    else if (chunks == 1)
    {
        run(0);
    }
}

template <typename F> double SumChunks(size_t count, F&& body)
{
    std::vector<double> sums((count + kChunk - 1) / kChunk);
    EachChunk(count, [&](size_t from, size_t to) { sums[from / kChunk] = body(from, to); });
    return std::accumulate(sums.begin(), sums.end(), 0.0);
}

// Solves for the levels: the symmetric system diagonal[c] x[c] - the four neighbours' x times their face's coefficient
// (east[c]: between c and c + 1, south[c]: between c and the cell below) = b[c], over the cells of diagonal > 0.
// Conjugate gradients behind one V cycle of multigrid: a coarser cell is four, its faces' coefficients half the sums
// of the finer faces' they cover (twice as long, twice as far apart).
class LevelSolver
{
public:
    struct Grid
    {
        u32 width = 0;
        u32 height = 0;
        std::vector<float> east, south, diagonal, x, b;
        std::vector<u32> cells; // the red ones, then the black
        size_t reds = 0;
    };

    LevelSolver(u32 width, u32 height)
    {
        while (true)
        {
            Grid g;
            g.width = width;
            g.height = height;
            for (std::vector<float>* f : {&g.east, &g.south, &g.diagonal, &g.x, &g.b})
            {
                f->assign(size_t(width) * height, 0.0f);
            }
            mGrids.push_back(std::move(g));
            if (width <= 12 || height <= 12)
            {
                break;
            }
            width = (width + 1) / 2;
            height = (height + 1) / 2;
        }
        mP.assign(mGrids[0].x.size(), 0.0f);
        mQ.assign(mGrids[0].x.size(), 0.0f);
        mResidual.assign(mGrids[0].x.size(), 0.0f);
    }

    // The finest grid's coefficients, to be set before Solve (0 outside the cells that take part).
    Grid& Finest() { return mGrids[0]; }

    // Solves for `x`, from what it holds, until the equations are off by no more than `tolerance` in all: water made or
    // lost. On one thread: a cycle's loops are too short to be worth handing out.
    void Solve(std::vector<float>& x, const std::vector<float>& b, double tolerance)
    {
        for (size_t i = 0; i < mGrids.size(); ++i)
        {
            if (i > 0)
            {
                Coarsen(mGrids[i - 1], mGrids[i]);
            }
            Gather(mGrids[i]);
        }
        const Grid& g = mGrids[0];
        double off = 0.0;
        for (const u32 c : g.cells)
        {
            mResidual[c] = b[c] - Apply(g, x, c);
            off += std::abs(mResidual[c]);
        }
        double rz = 0.0;
        for (int i = 0; i < 60 && off > tolerance; ++i)
        {
            const std::vector<float>& z = Precondition();
            double next = 0.0;
            for (const u32 c : g.cells)
            {
                next += double(mResidual[c]) * z[c];
            }
            const float beta = i == 0 ? 0.0f : float(next / rz);
            rz = next;
            for (const u32 c : g.cells)
            {
                mP[c] = z[c] + beta * mP[c];
            }
            double pq = 0.0;
            for (const u32 c : g.cells)
            {
                mQ[c] = Apply(g, mP, c);
                pq += double(mP[c]) * mQ[c];
            }
            if (!(pq > 0.0))
            {
                break;
            }
            const float alpha = float(rz / pq);
            off = 0.0;
            for (const u32 c : g.cells)
            {
                x[c] += alpha * mP[c];
                mResidual[c] -= alpha * mQ[c];
                off += std::abs(mResidual[c]);
            }
        }
    }

private:
    static float Neighbours(const Grid& g, const std::vector<float>& x, size_t c)
    {
        return g.east[c] * x[c + 1] + g.east[c - 1] * x[c - 1] + g.south[c] * x[c + g.width] +
               g.south[c - g.width] * x[c - g.width];
    }
    static float Apply(const Grid& g, const std::vector<float>& x, size_t c)
    {
        return g.diagonal[c] * x[c] - Neighbours(g, x, c);
    }

    // Runs body(c) for the red cells of a grid, or the black ones.
    template <typename F> static void EachCell(const Grid& g, bool black, F&& body)
    {
        for (size_t i = black ? g.reds : 0, end = black ? g.cells.size() : g.reds; i < end; ++i)
        {
            body(g.cells[i]);
        }
    }

    // The finer grid's cells under cell (x, z) of the coarser, those at its border left out.
    template <typename F> static void EachChild(const Grid& g, u32 x, u32 z, F&& body)
    {
        for (u32 cz = std::max(2 * z, 1u); cz < std::min(2 * z + 2, g.height - 1); ++cz)
        {
            for (u32 cx = std::max(2 * x, 1u); cx < std::min(2 * x + 2, g.width - 1); ++cx)
            {
                body(size_t(cz) * g.width + cx);
            }
        }
    }

    // The coefficients of grid o from the next finer one's.
    static void Coarsen(const Grid& g, Grid& o)
    {
        for (u32 z = 0; z < o.height; ++z)
        {
            for (u32 x = 0; x < o.width; ++x)
            {
                float east = 0.0f;
                float south = 0.0f;
                float ties = 0.0f; // what ties the cells to a level given (storage, an outlet beside them)
                EachChild(g, x, z,
                          [&](size_t c)
                          {
                              if (g.diagonal[c] > 0.0f)
                              {
                                  east += (c % g.width & 1u) != 0 ? 0.5f * g.east[c] : 0.0f;
                                  south += (c / g.width & 1u) != 0 ? 0.5f * g.south[c] : 0.0f;
                                  ties += std::max(g.diagonal[c] - g.east[c] - g.east[c - 1] - g.south[c] -
                                                       g.south[c - g.width],
                                                   1e-7f * g.diagonal[c]);
                              }
                          });
                const size_t to = size_t(z) * o.width + x;
                o.east[to] = east;
                o.south[to] = south;
                o.diagonal[to] = ties;
            }
        }
    }

    // A grid's cells; a coarser one's diagonals get their faces' share.
    void Gather(Grid& g)
    {
        mBlack.clear();
        g.cells.clear();
        const bool coarser = &g != &mGrids[0];
        for (u32 z = 1; z + 1 < g.height; ++z)
        {
            for (u32 x = 1; x + 1 < g.width; ++x)
            {
                const u32 c = z * g.width + x;
                if (g.diagonal[c] > 0.0f)
                {
                    g.diagonal[c] += coarser ? g.east[c] + g.east[c - 1] + g.south[c] + g.south[c - g.width] : 0.0f;
                    (((x + z) & 1u) == 0 ? g.cells : mBlack).push_back(c);
                }
            }
        }
        g.reds = g.cells.size();
        g.cells.insert(g.cells.end(), mBlack.begin(), mBlack.end());
    }

    static void Relax(Grid& g, bool black)
    {
        EachCell(g, black, [&](u32 c) { g.x[c] = (g.b[c] + Neighbours(g, g.x, c)) / g.diagonal[c]; });
    }

    // One V cycle from zero for the residual: red cells and black ones relaxed on the way down, black and red on the
    // way up (symmetric, as the gradients need it).
    const std::vector<float>& Precondition()
    {
        Grid& finest = mGrids[0];
        for (const u32 c : finest.cells)
        {
            finest.b[c] = mResidual[c];
        }
        for (size_t i = 0; i < mGrids.size(); ++i)
        {
            Grid& g = mGrids[i];
            // The red cells relaxed from zero; the black ones' x is not read before they are.
            EachCell(g, false, [&](u32 c) { g.x[c] = g.b[c] / g.diagonal[c]; });
            Relax(g, true);
            if (i + 1 == mGrids.size())
            {
                for (int sweep = 0; sweep < 24; ++sweep)
                {
                    Relax(g, (sweep & 1) != 0);
                }
                Relax(g, false);
                break;
            }
            // What is left of the residual: nothing on the black cells.
            Grid& o = mGrids[i + 1];
            for (const u32 c : o.cells)
            {
                float left = 0.0f;
                EachChild(g, c % o.width, c / o.width,
                          [&](size_t child)
                          {
                              const bool red = ((child % g.width + child / g.width) & 1u) == 0;
                              left += red && g.diagonal[child] > 0.0f ? g.b[child] - Apply(g, g.x, child) : 0.0f;
                          });
                o.b[c] = left;
            }
        }
        for (size_t i = mGrids.size() - 1; i-- > 0;)
        {
            Grid& g = mGrids[i];
            const Grid& o = mGrids[i + 1];
            // The black cells, relaxed next, need the red ones' corrections only.
            EachCell(g, false, [&](u32 c) { g.x[c] += o.x[size_t(c / g.width / 2) * o.width + c % g.width / 2]; });
            Relax(g, true);
            Relax(g, false);
        }
        return finest.x;
    }

    std::vector<Grid> mGrids;
    std::vector<u32> mBlack;
    std::vector<float> mP, mQ, mResidual;
};

// The flow on one grid. u[c] is the velocity through the face between cell c and the next along x, v[c] along z.
class ShallowWater
{
public:
    ShallowWater(const RiverDesc& desc, RiverGrid bed)
        : mBed(std::move(bed)), mManning2(desc.manning * desc.manning), mLevels(mBed.width, mBed.height)
    {
        // Walls all round: the two rows at the border take no part, and every cell that does has neighbours.
        for (u32 z = 0; z < mBed.height; ++z)
        {
            for (u32 x = 0; x < mBed.width; ++x)
            {
                const bool inside = x >= 2 && z >= 2 && x + 2 < mBed.width && z + 2 < mBed.height;
                mBed.values[mBed.Index(x, z)] = inside ? mBed.values[mBed.Index(x, z)] : kRiverWall;
            }
        }
        const size_t count = mBed.values.size();
        mU.assign(count, 0.0f);
        mV.assign(count, 0.0f);
        mSource.assign(count, 0.0f);
        mHeld.assign(count, 0);
        level = mBed.values;
        for (const RiverSource& s : desc.sources)
        {
            const std::vector<size_t> cells = Disc(s.position, s.radius);
            mDischarge += cells.empty() ? 0.0f : s.discharge;
            for (size_t c : cells)
            {
                mSource[c] += s.discharge / float(cells.size());
            }
        }
        for (const RiverOutlet& o : desc.outlets)
        {
            for (size_t c : Disc(o.position, o.radius))
            {
                mHeld[c] = 1;
                level[c] = std::max(o.level, mBed.values[c]);
            }
        }
        mDry.assign(count, 0);
        mTakesPart.assign(count, 1); // the first Gather clears what does not
        mRows.resize(mBed.height - 4);
        for (std::vector<float>* f : {&mHu, &mHv, &mU1, &mV1, &mCu, &mCv, &mRhs, &mChange, &mTake, &mTies, &mAsked})
        {
            f->assign(count, 0.0f);
        }
    }

    // Fills the hollows below `to` that a source or an outlet lies in.
    void Fill(float to)
    {
        Flood(
            [&](size_t c)
            {
                if (mBed.values[c] >= to)
                {
                    return false;
                }
                level[c] = mHeld[c] ? level[c] : to;
                return true;
            });
    }

    float Discharge() const { return float(mDischarge); } // what its sources give, m^3/s

    // The cells with water that others with water join to a source or an outlet: not the puddles beside the stream that
    // a coarser grid left, whose cells are too wide for its narrow cuts.
    std::vector<u8> Joined() const
    {
        std::vector<u8> joined(level.size(), 0);
        Flood(
            [&](size_t c)
            {
                joined[c] = Depth(c) > kDry ? 1 : 0;
                return joined[c] != 0;
            });
        return joined;
    }

    // Goes from the sources and outlets over the cells beside each other that `enter` lets it into.
    template <typename Enter> void Flood(const Enter& enter) const
    {
        std::vector<size_t> open;
        for (size_t c = 0; c < level.size(); ++c)
        {
            if (mSource[c] > 0.0f || mHeld[c])
            {
                open.push_back(c);
            }
        }
        std::vector<u8> seen(level.size(), 0);
        while (!open.empty())
        {
            const size_t c = open.back();
            open.pop_back();
            if (seen[c] || !enter(c))
            {
                continue;
            }
            seen[c] = 1;
            const u32 x = u32(c % mBed.width);
            const u32 z = u32(c / mBed.width);
            if (x > 0)
            {
                open.push_back(c - 1);
            }
            if (x + 1 < mBed.width)
            {
                open.push_back(c + 1);
            }
            if (z > 0)
            {
                open.push_back(c - mBed.width);
            }
            if (z + 1 < mBed.height)
            {
                open.push_back(c + mBed.width);
            }
        }
    }

    // Takes over a coarser grid's state (cells of twice the size, the same origin corner).
    void Refine(const ShallowWater& coarse)
    {
        for (u32 z = 0; z < mBed.height; ++z)
        {
            for (u32 x = 0; x < mBed.width; ++x)
            {
                const size_t c = mBed.Index(x, z);
                const float cx = (float(x) + 0.5f) * 0.5f - 0.5f;
                const float cz = (float(z) + 0.5f) * 0.5f - 0.5f;
                if (!mHeld[c])
                {
                    // The highest water beside the place: a bank of the finer bed below it is under it.
                    const u32 px = std::min(x / 2, coarse.mBed.width - 1);
                    const u32 pz = std::min(z / 2, coarse.mBed.height - 1);
                    const size_t p = coarse.mBed.Index(px, pz);
                    const bool wet = coarse.level[p] > coarse.mBed.values[p] + kDry;
                    level[c] = wet ? std::max(coarse.level[p], mBed.values[c]) : mBed.values[c];
                }
                mU[c] = coarse.Sample(coarse.mU, cx, cz);
                mV[c] = coarse.Sample(coarse.mV, cx, cz);
            }
        }
    }

    // One step of `dt` seconds. The levels and the currents they drive are solved for together, over the depths the
    // step begins with, and no cell gives more water than it has (Casulli 2009, "A high-resolution wetting and drying
    // algorithm for free-surface hydrodynamics"): any step is stable. Returns what leaves through the outlets, m^3/s.
    float Step(float dt)
    {
        const u32 w = mBed.width;
        const float dx = mBed.cell;
        Gather();
        EachCell(
            [&](size_t c)
            {
                mHu[c] = FaceDepth(c, c + 1, mU[c]);
                mHv[c] = FaceDepth(c, c + w, mV[c]);
            });
        // What the current carries to each face, slowed by the bed.
        EachCell(
            [&](size_t c)
            {
                const size_t row = c / w;
                const float x = float(c % w);
                const float z = float(row);
                mU1[c] = mV1[c] = mCu[c] = mCv[c] = 0.0f;
                if (mHu[c] > 0.0f)
                {
                    const float across = 0.25f * (mV[c] + mV[c + 1] + mV[c - w] + mV[c - w + 1]);
                    const float2 from = Trace(x + 0.5f, z, mU[c], across, dt);
                    const float slowed = 1.0f + dt * Friction(std::sqrt(mU[c] * mU[c] + across * across), mHu[c]);
                    mCu[c] = kGravity * dt / (dx * slowed);
                    mU1[c] = Sample(mU, from.x - 0.5f, from.y) / slowed - mCu[c] * (level[c + 1] - level[c]);
                }
                if (mHv[c] > 0.0f)
                {
                    const float across = 0.25f * (mU[c] + mU[c + w] + mU[c - 1] + mU[c + w - 1]);
                    const float2 from = Trace(x, z + 0.5f, across, mV[c], dt);
                    const float slowed = 1.0f + dt * Friction(std::sqrt(mV[c] * mV[c] + across * across), mHv[c]);
                    mCv[c] = kGravity * dt / (dx * slowed);
                    mV1[c] = Sample(mV, from.x, from.y - 0.5f) / slowed - mCv[c] * (level[c + w] - level[c]);
                }
            });
        // A level's change d moves the faces' currents by -cu (their difference of d). What a cell takes up then and
        // what leaves it are its source: take (max(depth + d, 0) - depth) + ties d - the neighbours' = asked.
        LevelSolver::Grid& system = mLevels.Finest();
        EachCell(
            [&](size_t c)
            {
                const float e = dx * mHu[c] * mCu[c];
                const float s = dx * mHv[c] * mCv[c];
                const bool free = !mHeld[c]; // an outlet's level does not change
                const float u = std::max(std::abs(mU[c]), std::abs(mU[c - 1]));
                const float v = std::max(std::abs(mV[c]), std::abs(mV[c - w]));
                const float froude2 = (u * u + v * v) / (kGravity * std::max(Depth(c), kDry));
                const float share = mSource[c] > 0.0f ? 1.0f : std::clamp(2.0f * froude2, kStore, 1.0f);
                mTake[c] = share * dx * dx / dt;
                mTies[c] = e + s + dx * (mHu[c - 1] * mCu[c - 1] + mHv[c - w] * mCv[c - w]);
                mAsked[c] = mSource[c] - Leaves(mU1, mV1, c);
                system.diagonal[c] = 0.0f;
                system.east[c] = free && !mHeld[c + 1] ? e : 0.0f;
                system.south[c] = free && !mHeld[c + w] ? s : 0.0f;
            });
        // Newton's method on the cells that run dry: from the second round on their number only grows.
        for (int round = 0; round < 12; ++round)
        {
            EachCell(
                [&](size_t c)
                {
                    system.diagonal[c] = mHeld[c] ? 0.0f : mTies[c] + mTake[c] * (mDry[c] ? 1e-3f : 1.0f);
                    mRhs[c] = mAsked[c] + (mDry[c] ? mTake[c] * Depth(c) : 0.0f);
                });
            mLevels.Solve(mChange, mRhs, std::max(1e-3 * mDischarge, 1e-6));
            const double off = SumCells( // water given that was not there, or kept back
                [&](size_t c)
                {
                    const float left = Depth(c) + mChange[c];
                    const u8 dry = left < 0.0f && !mHeld[c] ? 1 : 0;
                    const float wrong = dry != mDry[c] ? mTake[c] * std::abs(left) : 0.0f;
                    mDry[c] = dry;
                    return wrong;
                });
            if (off <= 1e-3 * mDischarge)
            {
                break;
            }
        }
        EachCell(
            [&](size_t c)
            {
                mU[c] = mHu[c] > 0.0f ? mU1[c] - mCu[c] * (mChange[c + 1] - mChange[c]) : 0.0f;
                mV[c] = mHv[c] > 0.0f ? mV1[c] - mCv[c] * (mChange[c + w] - mChange[c]) : 0.0f;
            });
        return float(SumCells(
            [&](size_t c)
            {
                level[c] = mHeld[c] ? level[c] : mBed.values[c] + std::max(Depth(c) + mChange[c], 0.0f);
                return mHeld[c] ? -Leaves(mU, mV, c) : 0.0f;
            }));
    }

    float Depth(size_t c) const { return std::max(level[c] - mBed.values[c], 0.0f); }
    float2 Velocity(size_t c) const { return {0.5f * (mU[c] + mU[c - 1]), 0.5f * (mV[c] + mV[c - mBed.width])}; }
    const std::vector<size_t>& Cells() const { return mCells; }
    const RiverGrid& Bed() const { return mBed; }

    std::vector<float> level;

private:
    std::vector<size_t> Disc(float2 at, float radius) const
    {
        // The open cells within `radius` of a place, on a grid too coarse for that the nearest one: the rows at its
        // border, metres wide there, are walls.
        std::vector<size_t> cells;
        const float r = std::max(radius, 0.71f * mBed.cell);
        float nearest = 16.0f * mBed.cell * mBed.cell;
        std::optional<size_t> beside;
        for (u32 z = 2; z + 2 < mBed.height; ++z)
        {
            for (u32 x = 2; x + 2 < mBed.width; ++x)
            {
                const size_t c = mBed.Index(x, z);
                const float2 p(mBed.origin.x + float(x) * mBed.cell - at.x,
                               mBed.origin.y + float(z) * mBed.cell - at.y);
                const float d = p.x * p.x + p.y * p.y;
                if (mBed.values[c] < kRiverWall && d <= r * r)
                {
                    cells.push_back(c);
                }
                else if (mBed.values[c] < kRiverWall && d < nearest)
                {
                    nearest = d;
                    beside = c;
                }
            }
        }
        if (cells.empty() && beside)
        {
            cells.push_back(*beside);
        }
        if (cells.empty())
        {
            AIR_LOG(Warning, "River",
                    "no open cell of the bed near ({:.1f}, {:.1f}): the source or outlet there is left out", at.x,
                    at.y);
        }
        return cells;
    }

    // The cells with water and those beside them.
    void Gather()
    {
        const u32 w = mBed.width;
        LevelSolver::Grid& system = mLevels.Finest();
        TaskSystem::Current().ParallelFor(
            mBed.height - 4,
            [&](u32 row)
            {
                mRows[row].clear();
                for (u32 x = 2; x + 2 < w; ++x)
                {
                    const size_t c = mBed.Index(x, row + 2);
                    const auto wet = [&](size_t i) { return level[i] > mBed.values[i] + kDry; };
                    if (mBed.values[c] < kRiverWall &&
                        (wet(c) || wet(c - 1) || wet(c + 1) || wet(c - w) || wet(c + w) || mSource[c] > 0.0f))
                    {
                        mRows[row].push_back(c);
                        mTakesPart[c] = 1;
                    }
                    else if (mTakesPart[c])
                    {
                        mTakesPart[c] = mDry[c] = 0;
                        mChange[c] = mU[c] = mV[c] = mHu[c] = mHv[c] = mU1[c] = mV1[c] = mCu[c] = mCv[c] = 0.0f;
                        system.diagonal[c] = system.east[c] = system.south[c] = 0.0f;
                    }
                }
            },
            16);
        mCells.clear();
        for (const std::vector<size_t>& row : mRows)
        {
            mCells.insert(mCells.end(), row.begin(), row.end());
        }
    }

    template <typename F> void EachCell(F&& body) const
    {
        EachChunk(mCells.size(),
                  [&](size_t from, size_t to)
                  {
                      for (size_t i = from; i < to; ++i)
                      {
                          body(mCells[i]);
                      }
                  });
    }
    template <typename F> double SumCells(F&& body) const
    {
        return SumChunks(mCells.size(),
                         [&](size_t from, size_t to)
                         {
                             double sum = 0.0;
                             for (size_t i = from; i < to; ++i)
                             {
                                 sum += body(mCells[i]);
                             }
                             return sum;
                         });
    }

    // The depth of water a current u from cell a to cell b carries over their face: that of the cell it comes from.
    float FaceDepth(size_t a, size_t b, float u) const
    {
        const float bed = std::max(mBed.values[a], mBed.values[b]);
        const float from = u > 0.0f ? level[a] : u < 0.0f ? level[b] : std::max(level[a], level[b]);
        return bed < kRiverWall && from - bed > kDry ? from - bed : 0.0f;
    }

    // What leaves cell c, m^3/s.
    float Leaves(const std::vector<float>& u, const std::vector<float>& v, size_t c) const
    {
        const size_t up = c - mBed.width;
        return mBed.cell * (mHu[c] * u[c] - mHu[c - 1] * u[c - 1] + mHv[c] * v[c] - mHv[up] * v[up]);
    }

    float Friction(float speed, float depth) const
    {
        const float h = std::max(depth, 0.02f);
        return kGravity * mManning2 * speed / (h * std::cbrt(h));
    }

    // Where what arrives at (x, z) (in cells) was `dt` seconds ago: a midpoint step against the current.
    float2 Trace(float x, float z, float u, float v, float dt) const
    {
        const float s = 0.5f * dt / mBed.cell;
        const float mx = x - s * u;
        const float mz = z - s * v;
        const float mu = Sample(mU, mx - 0.5f, mz);
        const float mv = Sample(mV, mx, mz - 0.5f);
        return {x - 2.0f * s * mu, z - 2.0f * s * mv};
    }

    float Sample(const std::vector<float>& f, float x, float z) const
    {
        x = std::clamp(x, 0.0f, float(mBed.width) - 1.001f);
        z = std::clamp(z, 0.0f, float(mBed.height) - 1.001f);
        const u32 ix = u32(x);
        const u32 iz = u32(z);
        const float fx = x - float(ix);
        const float fz = z - float(iz);
        const size_t c = mBed.Index(ix, iz);
        const size_t d = c + mBed.width;
        return (f[c] * (1.0f - fx) + f[c + 1] * fx) * (1.0f - fz) + (f[d] * (1.0f - fx) + f[d + 1] * fx) * fz;
    }

    RiverGrid mBed;
    float mManning2;
    LevelSolver mLevels;
    std::vector<float> mU, mV, mSource;
    std::vector<u8> mHeld, mDry, mTakesPart;
    std::vector<size_t> mCells;
    std::vector<std::vector<size_t>> mRows;
    std::vector<float> mHu, mHv, mU1, mV1, mCu, mCv, mRhs, mChange, mTake, mTies, mAsked;
    double mDischarge = 0.0;
};

// The bed on cells of twice the size: the mean of the four, walls left out.
RiverGrid Halve(const RiverGrid& g)
{
    RiverGrid out;
    out.cell = 2.0f * g.cell;
    out.origin = {g.origin.x + 0.5f * g.cell, g.origin.y + 0.5f * g.cell};
    out.width = g.width / 2;
    out.height = g.height / 2;
    out.values.resize(size_t(out.width) * out.height);
    for (u32 z = 0; z < out.height; ++z)
    {
        for (u32 x = 0; x < out.width; ++x)
        {
            float sum = 0.0f;
            float n = 0.0f;
            for (const size_t c : {g.Index(2 * x, 2 * z), g.Index(2 * x + 1, 2 * z), g.Index(2 * x, 2 * z + 1),
                                   g.Index(2 * x + 1, 2 * z + 1)})
            {
                sum += g.values[c] < kRiverWall ? g.values[c] : 0.0f;
                n += g.values[c] < kRiverWall ? 1.0f : 0.0f;
            }
            out.values[out.Index(x, z)] = n > 1.5f ? sum / n : kRiverWall;
        }
    }
    return out;
}

// The state a grid starts from: a coarser one's, or still water.
void Start(ShallowWater& grid, const ShallowWater* coarser, float level)
{
    if (coarser)
    {
        grid.Refine(*coarser);
    }
    else
    {
        grid.Fill(level);
    }
}

// Carries values into the cells around those that have one, `rings` times: the mean of a cell's neighbours with one.
template <typename T> void Spread(const RiverGrid& grid, std::vector<u8>& has, std::vector<T>& values, u32 rings)
{
    const u32 w = grid.width;
    std::vector<size_t> made;
    for (u32 ring = 0; ring < rings; ++ring)
    {
        made.clear();
        for (u32 z = 1; z + 1 < grid.height; ++z)
        {
            for (u32 x = 1; x + 1 < w; ++x)
            {
                const size_t c = grid.Index(x, z);
                if (has[c])
                {
                    continue;
                }
                T sum{};
                float n = 0.0f;
                for (const size_t o : {c - 1, c + 1, c - w, c + w, c - w - 1, c - w + 1, c + w - 1, c + w + 1})
                {
                    if (has[o])
                    {
                        sum = sum + values[o];
                        n += 1.0f;
                    }
                }
                if (n > 0.0f)
                {
                    values[c] = sum * (1.0f / n);
                    made.push_back(c);
                }
            }
        }
        for (size_t c : made)
        {
            has[c] = 1;
        }
    }
}

} // namespace

RiverGrid MakeRiverBed(std::span<const float3> positions, std::span<const u32> indices, float2 low, float2 high,
                       float cell)
{
    AIR_CHECK(cell > 0.0f && high.x > low.x && high.y > low.y, "a river's bed needs a grid");
    RiverGrid bed;
    bed.cell = cell;
    bed.origin = {low.x + 0.5f * cell, low.y + 0.5f * cell};
    bed.width = std::max(8u, u32(std::ceil((high.x - low.x) / cell)));
    bed.height = std::max(8u, u32(std::ceil((high.y - low.y) / cell)));
    bed.values.assign(size_t(bed.width) * bed.height, -kRiverWall);
    for (size_t t = 0; t + 2 < indices.size(); t += 3)
    {
        const float3 a = positions[indices[t]];
        const float3 b = positions[indices[t + 1]];
        const float3 c = positions[indices[t + 2]];
        const float area = (b.z - a.z) * (c.x - a.x) - (b.x - a.x) * (c.z - a.z); // > 0: facing up
        if (area <= 1e-12f)
        {
            continue;
        }
        const float x0 = (std::min({a.x, b.x, c.x}) - bed.origin.x) / cell;
        const float x1 = (std::max({a.x, b.x, c.x}) - bed.origin.x) / cell;
        const float z0 = (std::min({a.z, b.z, c.z}) - bed.origin.y) / cell;
        const float z1 = (std::max({a.z, b.z, c.z}) - bed.origin.y) / cell;
        const int firstZ = std::max(0, int(std::ceil(z0)));
        const int lastZ = std::min(int(bed.height) - 1, int(std::floor(z1)));
        const int firstX = std::max(0, int(std::ceil(x0)));
        const int lastX = std::min(int(bed.width) - 1, int(std::floor(x1)));
        for (int z = firstZ; z <= lastZ; ++z)
        {
            for (int x = firstX; x <= lastX; ++x)
            {
                const float px = bed.origin.x + float(x) * cell;
                const float pz = bed.origin.y + float(z) * cell;
                const float wb = ((pz - a.z) * (c.x - a.x) - (px - a.x) * (c.z - a.z)) / area;
                const float wc = ((b.z - a.z) * (px - a.x) - (b.x - a.x) * (pz - a.z)) / area;
                if (wb >= -1e-4f && wc >= -1e-4f && wb + wc <= 1.0001f)
                {
                    float& height = bed.values[bed.Index(u32(x), u32(z))];
                    height = std::max(height, a.y + wb * (b.y - a.y) + wc * (c.y - a.y));
                }
            }
        }
    }
    for (float& h : bed.values)
    {
        h = h <= -kRiverWall ? kRiverWall : h;
    }
    return bed;
}

RiverFlow SolveRiver(const RiverDesc& desc)
{
    const auto start = std::chrono::steady_clock::now();
    AIR_CHECK(desc.bed.values.size() == size_t(desc.bed.width) * desc.bed.height && desc.bed.width >= 16 &&
                  desc.bed.height >= 16,
              "a river's bed is a grid of 16 x 16 cells at least");
    AIR_CHECK(!desc.outlets.empty(), "a river needs an outlet: its water would rise for ever");
    RiverFlow flow;
    // From coarse to fine: the levels settle on grids of four and two times the cells, what is small on the bed's own.
    // A cell's crossing at 1 m/s a step.
    std::vector<RiverGrid> beds = {desc.bed};
    while (beds.size() < 3 && std::min(beds.back().width, beds.back().height) >= 32)
    {
        beds.push_back(Halve(beds.back()));
    }
    constexpr std::array<float, 3> kShares = {0.4f, 0.3f, 0.3f}; // of the time, the finest first
    const auto stepsOn = [&](size_t i)
    {
        const float share =
            i + 1 == beds.size() ? std::accumulate(kShares.begin() + i, kShares.end(), 0.0f) : kShares[i];
        return std::max(8u, u32(std::ceil(share * desc.seconds / beds[i].cell)));
    };
    std::unique_ptr<ShallowWater> water;
    for (size_t i = beds.size() - 1; i > 0; --i)
    {
        auto grid = std::make_unique<ShallowWater>(desc, beds[i]);
        Start(*grid, water.get(), desc.level);
        for (u32 step = 0; step < stepsOn(i); ++step)
        {
            grid->Step(beds[i].cell);
        }
        water = std::move(grid);
    }
    ShallowWater fine(desc, desc.bed);
    Start(fine, water.get(), desc.level);
    flow.inflow = fine.Discharge();
    const float step = desc.bed.cell;
    const u32 steps = stepsOn(0);
    const size_t count = desc.bed.values.size();
    // The mean of the last quarter: what still sways (an eddy behind a stone) averages out. Of the depths, not the
    // levels: a cell that stands dry for a part of it is as much shallower.
    std::vector<float> depths(count, 0.0f);
    std::vector<float2> velocity(count, float2(0.0f, 0.0f));
    u32 averaged = 0;
    for (u32 i = 0; i < steps; ++i)
    {
        const float leaves = fine.Step(step);
        if (4 * i >= 3 * steps)
        {
            ++averaged;
            flow.outflow += leaves;
            for (size_t c : fine.Cells())
            {
                depths[c] += fine.Depth(c);
                velocity[c] = velocity[c] + fine.Velocity(c);
            }
        }
    }
    flow.outflow /= float(averaged);
    flow.level = desc.bed;
    flow.depth.assign(count, 0.0f);
    flow.velocity.assign(count, float2(0.0f, 0.0f));
    flow.foam.assign(count, 0.0f);
    const std::vector<u8> joined = fine.Joined();
    size_t wet = 0;
    float fastest = 0.0f;
    for (size_t c : fine.Cells())
    {
        const float depth = depths[c] / float(averaged);
        if (depth > kDry && fine.Depth(c) > kDry && joined[c] != 0)
        {
            flow.level.values[c] = desc.bed.values[c] + depth;
            flow.depth[c] = depth;
            flow.velocity[c] = velocity[c] * (1.0f / float(averaged));
            fastest = std::max(fastest, std::hypot(flow.velocity[c].x, flow.velocity[c].y));
            ++wet;
        }
    }
    // Foam: air beaten in where the water falls fast (its power g |u| |slope| over kBreak W/kg), carried down the
    // current, half of it gone after kFoamLife seconds.
    constexpr float kBreak = 0.5f;
    constexpr float kFoamLife = 0.6f;
    const u32 w = desc.bed.width;
    std::vector<float> made(count, 0.0f);
    for (size_t c : fine.Cells())
    {
        if (flow.depth[c] <= 0.0f)
        {
            continue;
        }
        const auto rise = [&](size_t a, size_t b)
        {
            const bool both = flow.depth[a] > 0.0f && flow.depth[b] > 0.0f;
            return both ? (flow.level.values[b] - flow.level.values[a]) / (2.0f * desc.bed.cell) : 0.0f;
        };
        const float falls = -(flow.velocity[c].x * rise(c - 1, c + 1) + flow.velocity[c].y * rise(c - w, c + w));
        made[c] = std::clamp(kGravity * falls - kBreak, 0.0f, 3.0f);
    }
    std::vector<float> next(count, 0.0f);
    const float foamStep = 0.1f;
    const float keep = std::exp2(-foamStep / kFoamLife);
    for (u32 i = 0; i < 120; ++i)
    {
        for (size_t c : fine.Cells())
        {
            if (flow.depth[c] <= 0.0f)
            {
                continue;
            }
            const size_t row = c / w;
            const float x =
                std::clamp(float(c % w) - foamStep / desc.bed.cell * flow.velocity[c].x, 0.0f, float(w) - 1.001f);
            const float z = std::clamp(float(row) - foamStep / desc.bed.cell * flow.velocity[c].y, 0.0f,
                                       float(desc.bed.height) - 1.001f);
            const size_t o = desc.bed.Index(u32(x), u32(z));
            const float fx = x - std::floor(x);
            const float fz = z - std::floor(z);
            const float carried = (flow.foam[o] * (1.0f - fx) + flow.foam[o + 1] * fx) * (1.0f - fz) +
                                  (flow.foam[o + w] * (1.0f - fx) + flow.foam[o + w + 1] * fx) * fz;
            next[c] = std::min(carried * keep + made[c] * foamStep, 1.0f);
        }
        std::swap(next, flow.foam);
    }
    AIR_LOG(Info, "River",
            "{} x {} cells of {} m, {} with water: {:.3f} m^3/s in, {:.3f} out, {:.2f} m/s at most, solved in {:.2f} s",
            desc.bed.width, desc.bed.height, desc.bed.cell, wet, flow.inflow, flow.outflow, fastest,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return flow;
}

Mesh MakeRiverMesh(std::string name, const RiverFlow& flow, u32 spacing)
{
    const RiverGrid& grid = flow.level;
    spacing = std::max(spacing, 1u);
    std::vector<u8> has(grid.values.size(), 0);
    std::vector<float> level = grid.values;
    for (size_t c = 0; c < has.size(); ++c)
    {
        has[c] = flow.depth[c] > 0.0f ? 1 : 0;
    }
    Spread(grid, has, level, 3 * spacing);
    // One pass of a small blur: the solver's last ripples from cell to cell would glitter.
    std::vector<float> smooth = level;
    for (u32 z = 1; z + 1 < grid.height; ++z)
    {
        for (u32 x = 1; x + 1 < grid.width; ++x)
        {
            const size_t c = grid.Index(x, z);
            if (!has[c])
            {
                continue;
            }
            float sum = 4.0f * level[c];
            float n = 4.0f;
            for (const size_t o : {c - 1, c + 1, c - grid.width, c + grid.width})
            {
                sum += has[o] ? level[o] : 0.0f;
                n += has[o] ? 1.0f : 0.0f;
            }
            smooth[c] = sum / n;
        }
    }
    Mesh mesh;
    mesh.name = std::move(name);
    std::vector<u32> vertexOf(has.size(), ~0u);
    const auto vertex = [&](u32 x, u32 z)
    {
        const size_t c = grid.Index(x, z);
        if (vertexOf[c] == ~0u)
        {
            const auto slope = [&](size_t a, size_t b, float over)
            { return has[a] && has[b] ? (smooth[b] - smooth[a]) / over : 0.0f; };
            const float sx = x > 0 && x + 1 < grid.width ? slope(c - 1, c + 1, 2.0f * grid.cell) : 0.0f;
            const float sz =
                z > 0 && z + 1 < grid.height ? slope(c - grid.width, c + grid.width, 2.0f * grid.cell) : 0.0f;
            const float3 at(grid.origin.x + float(x) * grid.cell, smooth[c], grid.origin.y + float(z) * grid.cell);
            vertexOf[c] = u32(mesh.vertices.size());
            mesh.vertices.push_back({at, at.x, normalize(float3(-sx, 1.0f, -sz)), at.z});
        }
        return vertexOf[c];
    };
    for (u32 z = 0; z + spacing < grid.height; z += spacing)
    {
        for (u32 x = 0; x + spacing < grid.width; x += spacing)
        {
            if (has[grid.Index(x, z)] && has[grid.Index(x + spacing, z)] && has[grid.Index(x, z + spacing)] &&
                has[grid.Index(x + spacing, z + spacing)])
            {
                const u32 a = vertex(x, z);
                const u32 b = vertex(x + spacing, z);
                const u32 c = vertex(x, z + spacing);
                const u32 d = vertex(x + spacing, z + spacing);
                mesh.indices.insert(mesh.indices.end(), {a, c, b, b, c, d}); // facing up
            }
        }
    }
    return mesh;
}

FlowMap MakeFlowMap(std::string name, const RiverFlow& flow)
{
    const RiverGrid& grid = flow.level;
    const size_t count = grid.values.size();
    std::vector<u8> wet(count, 0);
    std::vector<float> waves(count, 0.0f);
    for (size_t c = 0; c < count; ++c)
    {
        wet[c] = flow.depth[c] > 0.0f ? 1 : 0;
        // Waves stand in the current where it runs near the speed of long waves (Froude's number towards 1), from a
        // walking brook's dimples to a riffle's whole trains.
        const float speed = std::hypot(flow.velocity[c].x, flow.velocity[c].y);
        const float froude = speed / std::sqrt(kGravity * std::max(flow.depth[c], 0.03f));
        waves[c] = 0.16f * SmoothStep(0.1f, 0.9f, froude) * SmoothStep(0.12f, 0.4f, speed);
    }
    std::vector<float2> velocity = flow.velocity;
    std::vector<float> depth = flow.depth;
    std::vector<float> foam = flow.foam;
    for (std::vector<float>* f : {&waves, &depth, &foam})
    {
        std::vector<u8> has = wet;
        Spread(grid, has, *f, 4);
    }
    std::vector<u8> has = wet;
    Spread(grid, has, velocity, 4);
    FlowMap map;
    map.name = std::move(name);
    map.origin = grid.origin;
    map.cell = grid.cell;
    map.width = grid.width;
    map.height = grid.height;
    map.texels.resize(count);
    for (size_t c = 0; c < count; ++c)
    {
        map.texels[c] = MakeFlowTexel(velocity[c], depth[c], waves[c], foam[c]);
    }
    return map;
}

u32 AddRiver(SceneDesc& scene, std::string name, const RiverFlow& flow, const Material& water)
{
    AIR_CHECK(water.water, "a river's material is a water material (Water.h)");
    Material material = water;
    material.name = name;
    material.flow = u32(scene.flows.size());
    material.foam = 1.0f; // where the current has beaten some in: the flow map's coverage scales it
    scene.flows.push_back(std::make_shared<FlowMap>(MakeFlowMap(name, flow)));
    scene.materials.push_back(material);
    scene.meshes.push_back(MakeRiverMesh(name, flow));
    Instance instance;
    instance.name = std::move(name);
    instance.mesh = u32(scene.meshes.size() - 1);
    instance.material = u32(scene.materials.size() - 1);
    scene.instances.push_back(std::move(instance));
    return u32(scene.instances.size() - 1);
}

} // namespace air::renderer
