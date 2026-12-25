// The sun's virtual shadow maps (raytracing.virtualShadows, docs/architecture.md §8.32): the page cache's logic run on
// the CPU (VirtualShadowModel runs the passes' own code, VirtualShadowCache.hlsli: what is rendered, kept, evicted,
// invalidated and drawn, and what the lookup reads), and the passes on the Null backend (validation, pipelines, idle
// frames, the cascades as the alternative).

#include "TestHelpers.h"
#include "air/renderer/shader/VirtualShadowReceivers.hlsli"

#include "air/renderer/ClusterGeometry.h"
#include "air/renderer/Dynamics.h"
#include "air/renderer/Glass.h"
#include "air/renderer/VirtualShadows.h"
#include "air/scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <string>
#include <string_view>
#include <vector>

using namespace air;
using namespace airtest;
using hlsl::float3;
using pt::VirtualShadowModel;
using pt::VirtualShadowStats;

namespace
{

const float3 kSun = hlsl::normalize(float3(0.3f, 0.8f, 0.4f));
const float3 kUp(0.0f, 1.0f, 0.0f);

// A camera at eye height over the ground looking down the z axis: the ground's points it sees, each with the
// footprint of a pixel at its distance (60 degrees over 540 pixels).
struct Receiver
{
    float3 p;
    float footprint;
};

std::vector<Receiver> GroundView(float3 camera, float along = 12.0f, float across = 6.0f)
{
    std::vector<Receiver> out;
    const float pixelAngle = 2.0f * std::tan(0.5236f) / 540.0f;
    for (float z = 0.5f; z <= along; z += 0.05f)
    {
        for (float x = -across; x <= across; x += 0.05f)
        {
            const float3 p(camera.x + x, 0.0f, camera.z + z);
            out.push_back({p, hlsl::length(p - camera) * pixelAngle});
        }
    }
    return out;
}

VirtualShadowStats Frame(VirtualShadowModel& model, float3 camera, const std::vector<Receiver>& receivers,
                         float3 sun = kSun)
{
    model.BeginFrame(camera, sun);
    for (const Receiver& r : receivers)
    {
        model.Mark(r.p, r.footprint);
    }
    return model.EndFrame();
}

bool HasPass(const std::string& graph, std::string_view name)
{
    size_t at = 0;
    const std::string needle = "] " + std::string(name) + " (";
    while ((at = graph.find(needle, at)) != std::string::npos)
    {
        const size_t end = graph.find('\n', at);
        if (graph.substr(at, end - at).find("CULLED") == std::string::npos)
        {
            return true;
        }
        at = end;
    }
    return false;
}

const char* const kVirtualShadowPasses[] = {
    "VirtualShadow.Mark",   "VirtualShadow.Update",   "VirtualShadow.Evict",    "VirtualShadow.Allocate",
    "VirtualShadow.Args",   "VirtualShadow.Cull",     "VirtualShadow.DrawArgs", "VirtualShadow.Render",
    "VirtualShadow.Finish", "VirtualShadow.Readback",
};

// A bumpy grid of n x n quads over [-1, 1]^2, built into clustered geometry.
std::shared_ptr<renderer::ClusterGeometry> ClusteredGrid(u32 n)
{
    std::vector<float3> positions;
    std::vector<u32> indices;
    for (u32 z = 0; z <= n; ++z)
    {
        for (u32 x = 0; x <= n; ++x)
        {
            const float u = float(x) / float(n) * 2.0f - 1.0f;
            const float v = float(z) / float(n) * 2.0f - 1.0f;
            positions.push_back(float3(u, 0.1f * std::sin(u * 7.0f) * std::cos(v * 5.0f), v));
        }
    }
    for (u32 z = 0; z < n; ++z)
    {
        for (u32 x = 0; x < n; ++x)
        {
            const u32 a = z * (n + 1) + x;
            indices.insert(indices.end(), {a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2});
        }
    }
    return renderer::BuildClusterGeometry(1,
                                          [&](u32, std::vector<renderer::ClusterMeshPart>& parts)
                                          {
                                              parts.push_back({.positions = positions, .indices = indices});
                                              return std::string("Grid");
                                          });
}

} // namespace

TEST(VirtualShadow_StillCameraRendersNoPagesAfterItsFirstFrame)
{
    VirtualShadowModel model({});
    const float3 camera(3.0f, 1.7f, -2.0f);
    const std::vector<Receiver> view = GroundView(camera);
    const VirtualShadowStats first = Frame(model, camera, view);
    EXPECT(first.needed > 0);
    EXPECT(first.rendered == first.needed);
    EXPECT(first.cached == 0 && first.overflow == 0 && first.deferred == 0);
    // The pages span the levels from the nearest receivers' footprint to the blocker search's and beyond.
    EXPECT(model.FootprintLevel(view.front().footprint) < model.FootprintLevel(view.back().footprint));
    // The lookup finds every page its kernels reach at the receiver's level and the next coarser (what it marked).
    for (const Receiver& r : view)
    {
        const u32 level = model.FootprintLevel(r.footprint);
        EXPECT(model.IsRendered(r.p, level));
        EXPECT(model.LookupReads(r.p, kUp, level));
        EXPECT(model.LookupReads(r.p, kUp, level + 1));
    }
    for (int frame = 0; frame < 4; ++frame)
    {
        const VirtualShadowStats still = Frame(model, camera, view);
        EXPECT(still.rendered == 0);
        EXPECT(still.cached == first.needed);
        EXPECT(still.allocated == 0 && still.evicted == 0 && still.released == 0);
    }
}

TEST(VirtualShadow_MovingCameraRendersOnlyTheNewPages)
{
    VirtualShadowModel model({});
    float3 camera(0.0f, 1.7f, 0.0f);
    const VirtualShadowStats first = Frame(model, camera, GroundView(camera));
    u32 rendered = 0;
    u32 needed = 0;
    for (int frame = 0; frame < 20; ++frame)
    {
        camera.x += 0.05f; // a slow walk: 1.5 m/s at 30 frames a second
        const VirtualShadowStats s = Frame(model, camera, GroundView(camera));
        EXPECT(s.overflow == 0 && s.deferred == 0);
        rendered += s.rendered;
        needed += s.needed;
    }
    // A few pages a frame along the view's sides and the windows' edges, not the view's pages again.
    EXPECT(rendered > 0);
    EXPECT(rendered * 10 < needed);
    EXPECT(rendered < first.rendered);
}

TEST(VirtualShadow_ChangedCastersInvalidateWhereTheirChangeShows)
{
    VirtualShadowModel model({});
    const float3 camera(0.0f, 1.7f, 0.0f);
    const std::vector<Receiver> view = GroundView(camera);
    Frame(model, camera, view);
    Frame(model, camera, view);

    // A cluster's change by a millimetre is finer than the finest texel: nothing to render again.
    model.BeginFrame(camera, kSun);
    for (const Receiver& r : view)
    {
        model.Mark(r.p, r.footprint);
    }
    model.Change(float3(0.0f, 0.0f, 2.0f), 0.1f, 0.001f);
    VirtualShadowStats s = model.EndFrame();
    EXPECT(s.invalidated == 0 && s.rendered == 0);

    // By a centimetre it shows in the levels whose texels are at most that (1/512 m doubling: three of them), in
    // the pages under its sphere.
    model.BeginFrame(camera, kSun);
    for (const Receiver& r : view)
    {
        model.Mark(r.p, r.footprint);
    }
    model.Change(float3(0.0f, 0.0f, 2.0f), 0.1f, 0.01f);
    s = model.EndFrame();
    EXPECT(s.invalidated > 0 && s.invalidated <= 3 * 4);
    EXPECT(s.rendered == s.invalidated);
    EXPECT(s.cached + s.rendered == s.needed);

    // A tolerance of a thousand texels lets the bias cover it.
    VirtualShadowModel tolerant({.cutTolerance = 1000.0f});
    Frame(tolerant, camera, view);
    tolerant.BeginFrame(camera, kSun);
    tolerant.Change(float3(0.0f, 0.0f, 2.0f), 0.1f, 0.01f);
    EXPECT(tolerant.EndFrame().invalidated == 0);
}

TEST(VirtualShadow_AnotherSunStartsTheCacheAgain)
{
    VirtualShadowModel model({});
    const float3 camera(0.0f, 1.7f, 0.0f);
    const std::vector<Receiver> view = GroundView(camera);
    const VirtualShadowStats first = Frame(model, camera, view);
    EXPECT(Frame(model, camera, view).rendered == 0);
    const VirtualShadowStats moved = Frame(model, camera, view, hlsl::normalize(float3(-0.4f, 0.7f, 0.2f)));
    EXPECT(moved.resets == first.resets + 1);
    EXPECT(moved.rendered == moved.needed && moved.cached == 0);
}

TEST(VirtualShadow_BudgetLeavesPagesForTheNextFrames)
{
    VirtualShadowModel model({.budget = 16});
    const float3 camera(0.0f, 1.7f, 0.0f);
    const std::vector<Receiver> view = GroundView(camera);
    VirtualShadowStats s = Frame(model, camera, view);
    EXPECT(s.rendered == 16);
    EXPECT(s.deferred == s.needed - 16);
    u32 frames = 1;
    u32 total = s.rendered;
    while (s.deferred > 0 && frames < 1000)
    {
        s = Frame(model, camera, view);
        total += s.rendered;
        ++frames;
    }
    EXPECT(total == s.needed);
    EXPECT(frames == (s.needed + 15) / 16);
    EXPECT(Frame(model, camera, view).rendered == 0);
}

// A dirty page the budget leaves for later shows casters that moved by more than the tolerance: the lookup reads the
// next coarser level instead until the page is rendered again (VsmReadable).
TEST(VirtualShadow_DirtyPagesLeftForLaterAreNotRead)
{
    VirtualShadowModel model({.budget = 16});
    const float3 camera(0.0f, 1.7f, 0.0f);
    const std::vector<Receiver> view = GroundView(camera);
    while (Frame(model, camera, view).deferred > 0)
    {
    }
    // A change within 3 m of a point by 5 cm shows in the finest levels, in more pages than the budget.
    model.BeginFrame(camera, kSun);
    for (const Receiver& r : view)
    {
        model.Mark(r.p, r.footprint);
    }
    model.Change(float3(0.0f, 0.0f, 2.0f), 3.0f, 0.05f);
    VirtualShadowStats s = model.EndFrame();
    EXPECT(s.invalidated > 16 && s.rendered == 16 && s.deferred == s.invalidated - 16);
    u32 unread = 0;
    for (const Receiver& r : view)
    {
        unread += model.IsRendered(r.p, model.FootprintLevel(r.footprint)) ? 0u : 1u;
    }
    EXPECT(unread > 0);

    // Rendered again over the next frames, every page reads again.
    for (u32 frame = 0; frame < 100 && s.deferred > 0; ++frame)
    {
        s = Frame(model, camera, view);
    }
    EXPECT(s.deferred == 0);
    for (const Receiver& r : view)
    {
        EXPECT(model.IsRendered(r.p, model.FootprintLevel(r.footprint)));
    }
}

TEST(VirtualShadow_EvictsTheLeastRecentlyUsedPages)
{
    // A still camera looks at patches of ground around it in turn; the pool holds two of the larger ones.
    const float3 camera(0.0f, 1.7f, 0.0f);
    auto patch = [&](float x, float z, float size)
    {
        std::vector<Receiver> out;
        const float pixelAngle = 2.0f * std::tan(0.5236f) / 540.0f;
        for (float dz = -0.5f * size; dz <= 0.5f * size; dz += 0.05f)
        {
            for (float dx = -0.5f * size; dx <= 0.5f * size; dx += 0.05f)
            {
                const float3 p(x + dx, 0.0f, z + dz);
                out.push_back({p, hlsl::length(p - camera) * pixelAngle});
            }
        }
        return out;
    };
    const std::vector<Receiver> a = patch(5.0f, 0.0f, 2.0f);
    const std::vector<Receiver> b = patch(-5.0f, 0.0f, 2.0f);
    const std::vector<Receiver> c = patch(0.0f, -5.0f, 1.0f);
    std::vector<Receiver> both = a;
    both.insert(both.end(), b.begin(), b.end());
    VirtualShadowModel probe({});
    const u32 pagesA = Frame(probe, camera, a).needed;
    const u32 pagesBoth = Frame(probe, camera, both).needed;
    const u32 pagesC = Frame(probe, camera, c).needed;
    EXPECT(pagesC > 0 && pagesC < pagesA);

    VirtualShadowModel model({.poolPages = pagesBoth});
    EXPECT(Frame(model, camera, a).rendered == pagesA);
    const VirtualShadowStats second = Frame(model, camera, b);
    EXPECT(second.overflow == 0 && second.evicted == 0);
    // The third patch's pages take those of the patch looked at longest ago, and no more.
    const VirtualShadowStats third = Frame(model, camera, c);
    EXPECT(third.overflow == 0);
    EXPECT(third.rendered == pagesC);
    EXPECT(third.evicted > 0 && third.evicted <= pagesC);
    for (const Receiver& r : b)
    {
        EXPECT(model.IsRendered(r.p, model.FootprintLevel(r.footprint)));
    }
    bool lost = false;
    for (const Receiver& r : a)
    {
        lost = lost || !model.IsRendered(r.p, model.FootprintLevel(r.footprint));
    }
    EXPECT(lost);
    // The second patch again: all of it kept.
    EXPECT(Frame(model, camera, b).rendered == 0);
}

TEST(VirtualShadow_FullPoolNeverEvictsTheFramesOwnPages)
{
    // Needing more pages than the pool holds: the rest overflow (coarser levels stand in), none of the frame's own
    // pages is evicted for them, and nothing is rendered again in the next frames.
    const float3 camera(0.0f, 1.7f, 0.0f);
    VirtualShadowModel small({.poolPages = 64});
    const VirtualShadowStats over = Frame(small, camera, GroundView(camera));
    EXPECT(over.needed > 64);
    EXPECT(over.rendered == 64 && over.overflow == over.needed - 64 && over.evicted == 0);
    const VirtualShadowStats next = Frame(small, camera, GroundView(camera));
    EXPECT(next.rendered == 0 && next.evicted == 0 && next.cached == 64);
}

// A cluster's sphere wider than kVsmMaxVisits pages of a level (a coarse cluster seen from a fine level) walks the
// pool's pages there: every rendered page under it is made dirty, not only the rectangle's first rows.
TEST(VirtualShadow_WideChangesInvalidateEveryPageUnderThem)
{
    VirtualShadowModel model({});
    const float3 camera(0.0f, 1.7f, 0.0f);
    Frame(model, camera, GroundView(camera));
    u32 before[16] = {};
    for (u32 level = 0; level < 16; ++level)
    {
        before[level] = model.ReadablePages(level);
    }
    EXPECT(before[0] > 0 && before[1] > 0);
    // Not marked in this frame, the dirty pages are not rendered again. A change by 5 cm shows in levels 0 - 4
    // (texels up to 3.1 cm); 20 m around the view's middle covers all of its pages, and more than 4096 pages of the
    // windows of levels 0 and 1.
    model.BeginFrame(camera, kSun);
    model.Change(float3(0.0f, 0.0f, 6.0f), 20.0f, 0.05f);
    const VirtualShadowStats s = model.EndFrame();
    EXPECT(s.wide == 1);
    u32 dirty = 0;
    for (u32 level = 0; level < 16; ++level)
    {
        dirty += level <= 4 ? before[level] : 0u;
        EXPECT(model.ReadablePages(level) == (level <= 4 ? 0u : before[level]));
    }
    EXPECT(s.invalidated == dirty);
}

// A caster wider than kVsmMaxVisits pages to render of a level walks the render list there: it is drawn into every
// page to render under it.
TEST(VirtualShadow_WideCastersDrawIntoEveryPageUnderThem)
{
    VirtualShadowModel model({.poolPages = 8192, .budget = 8192});
    const float3 camera(0.0f, 1.7f, 0.0f);
    model.BeginFrame(camera, kSun);
    // 17 x 17 m of ground at a footprint of 1.5 mm: about 70 x 70 pages of level 0 to render.
    for (float z = -8.5f; z <= 8.5f; z += 0.1f)
    {
        for (float x = -8.5f; x <= 8.5f; x += 0.1f)
        {
            model.Mark(float3(x, 0.0f, z), 0.0015f);
        }
    }
    model.Caster(float3(0.0f, 0.0f, 0.0f), float3(12.0f, 0.5f, 12.0f));
    model.Caster(float3(30.0f, 0.0f, 30.0f), float3(0.5f, 0.5f, 0.5f)); // over none of them
    const VirtualShadowStats s = model.EndFrame();
    EXPECT(s.rendered == s.needed && s.deferred == 0 && s.overflow == 0);
    EXPECT(s.needed > 4096);
    EXPECT(s.wide == 1);
    EXPECT(model.CasterPairs(0) == s.rendered);
    EXPECT(model.CasterPairs(1) == 0);
    EXPECT(s.pairs == s.rendered);
}

// The shadow cut's clusters set their bits in the frames that compare it: one whose bits the last compared frame did
// not set (its slot holds another group now) makes the pages under it dirty, once.
TEST(VirtualShadow_NewClustersOfTheCutInvalidateTheirPages)
{
    VirtualShadowModel model({});
    const float3 camera(0.0f, 1.7f, 0.0f);
    const std::vector<Receiver> view = GroundView(camera);
    auto frame = [&](u32 secondGroup, bool compare)
    {
        model.BeginFrame(camera, kSun);
        for (const Receiver& r : view)
        {
            model.Mark(r.p, r.footprint);
        }
        if (compare)
        {
            model.Cluster(0, 10, 3, float3(0.0f, 0.0f, 3.0f), 0.2f, 0.02f);
            model.Cluster(0, 11, secondGroup, float3(1.0f, 0.0f, 4.0f), 0.2f, 0.02f);
        }
        return model.EndFrame();
    };
    VirtualShadowStats s = frame(4, true); // fills the first bits
    EXPECT(s.changedClusters == 0 && s.invalidated == 0 && s.rendered == s.needed);
    s = frame(4, true);
    EXPECT(s.changedClusters == 0 && s.invalidated == 0 && s.rendered == 0);
    s = frame(5, true);
    EXPECT(s.changedClusters == 1);
    EXPECT(s.invalidated > 0 && s.rendered == s.invalidated);
    s = frame(5, true);
    EXPECT(s.changedClusters == 0 && s.invalidated == 0 && s.rendered == 0);
    s = frame(5, false); // a still camera: its cut is not compared
    EXPECT(s.changedClusters == 0 && s.rendered == 0);
    s = frame(5, true);
    EXPECT(s.changedClusters == 0 && s.invalidated == 0 && s.rendered == 0);
}

// Pairs beyond their room drop the frame's renders (their pages render again later) and halve the budget, until a
// frame's pairs fit; every page is rendered once in the end.
TEST(VirtualShadow_OverflowingPairsHalveTheBudget)
{
    VirtualShadowModel model({.pairCapacity = 64}); // opaque and cutout pairs alike
    const float3 camera(0.0f, 1.7f, 0.0f);
    const std::vector<Receiver> view = GroundView(camera);
    u32 overflows = 0;
    u32 lowest = 1024;
    VirtualShadowStats s;
    for (u32 frame = 0; frame < 200; ++frame)
    {
        model.BeginFrame(camera, kSun);
        for (const Receiver& r : view)
        {
            model.Mark(r.p, r.footprint);
        }
        model.Caster(float3(0.0f, 0.0f, 6.0f), float3(20.0f, 1.0f, 20.0f));
        s = model.EndFrame();
        overflows += s.pairOverflow ? 1u : 0u;
        EXPECT(!s.pairOverflow || s.rendered == 0);
        lowest = std::min(lowest, s.budget);
        if (!s.pairOverflow && s.deferred == 0 && s.cached > 0)
        {
            break;
        }
    }
    EXPECT(overflows >= 4); // 1024, 512, 256 and 128 pages all pair more than 64 times
    EXPECT(lowest <= 64);
    EXPECT(!s.pairOverflow && s.deferred == 0);
    EXPECT(s.renderedTotal == s.needed);
    for (const Receiver& r : view)
    {
        EXPECT(model.IsRendered(r.p, model.FootprintLevel(r.footprint)));
    }
}

// The render origin's moves (docs/architecture.md §8.29) shift every position by whole steps, which are no whole
// number of pages in most levels: the levels' grids are the world's, so a still camera renders no page after a move,
// and each page keeps where the camera was when it was rendered, in the new coordinates (VsmShift).
TEST(VirtualShadow_RenderOriginMovesKeepEveryPage)
{
    VirtualShadowModel model({});
    const float3 camera(1000.3f, 1.7f, -999.6f);
    const std::vector<Receiver> view = GroundView(camera);
    const VirtualShadowStats first = Frame(model, camera, view);
    EXPECT(first.needed > 0 && first.rendered == first.needed && first.deferred == 0);
    const float3 step(1024.0f, 0.0f, -1024.0f);
    model.MoveOrigin(1024.0, 0.0, -1024.0);
    std::vector<Receiver> moved = view;
    for (Receiver& r : moved)
    {
        r.p = r.p - step;
    }
    const VirtualShadowStats after = Frame(model, camera - step, moved);
    EXPECT(after.rendered == 0 && after.allocated == 0 && after.released == 0 && after.evicted == 0);
    EXPECT(after.needed == first.needed && after.cached == first.needed);
    for (const Receiver& r : moved)
    {
        const u32 level = model.FootprintLevel(r.footprint);
        EXPECT(model.IsRendered(r.p, level));
        EXPECT(model.LookupReads(r.p, kUp, level));
        const hlsl::float4 rendered = model.Rendered(r.p, level);
        EXPECT(rendered.w >= 0.0f);
        EXPECT(hlsl::length(float3(rendered.x, rendered.y, rendered.z) - (camera - step)) < 1e-3f);
    }
    // The camera walking on from there renders only the new pages, as without a move.
    const VirtualShadowStats walk = Frame(model, camera - step + float3(0.05f, 0.0f, 0.0f), GroundView(camera - step));
    EXPECT(walk.rendered * 10 < walk.needed);
}

// The box of an instance that moves, placed on the GPU: around all the mesh's box holds, and no wider.
TEST(VirtualShadow_PlacesTheBoxOfWhatMoves)
{
    using hlsl::float4;
    const float4 rows[3] = {{0.0f, -2.0f, 0.0f, 5.0f}, {0.6f, 0.0f, -0.8f, 1.0f}, {0.8f, 0.0f, 0.6f, -3.0f}};
    const float3 centre(1.0f, 2.0f, 3.0f);
    const float3 extent(0.5f, 1.0f, 0.25f);
    float3 placed = centre;
    float3 half = extent;
    pt::gpu::VsmPlacedBox(rows[0], rows[1], rows[2], placed, half);
    float3 lo(1e30f);
    float3 hi(-1e30f);
    for (u32 k = 0; k < 8; ++k)
    {
        const float4 p(centre.x + ((k & 1) ? extent.x : -extent.x), centre.y + ((k & 2) ? extent.y : -extent.y),
                       centre.z + ((k & 4) ? extent.z : -extent.z), 1.0f);
        const float3 w(hlsl::dot(rows[0], p), hlsl::dot(rows[1], p), hlsl::dot(rows[2], p));
        lo = hlsl::min(lo, w);
        hi = hlsl::max(hi, w);
    }
    EXPECT(hlsl::length(placed - half - lo) < 1e-5f && hlsl::length(placed + half - hi) < 1e-5f);
}

// The hybrid frame's glass layer filters the sun through its panes itself: in the maps they would be boards. What moves
// casts where the rays do not look for it, but for blown leaves.
TEST(VirtualShadow_PanesAndLeavesCastNothing)
{
    renderer::SceneDesc desc;
    desc.meshes.push_back(renderer::MakeBox("Box", {1.0f, 1.0f, 1.0f}));
    desc.materials.resize(2);
    EXPECT(renderer::SetThinGlass(desc.materials[1]));
    desc.instances.push_back({.name = "Wall", .mesh = 0, .material = 0});
    desc.instances.push_back({.name = "Window", .mesh = 0, .material = 1});
    desc.instances.push_back({.name = "Walker", .mesh = 0, .material = 0});
    desc.instances.push_back({.name = "Leaf", .mesh = 0, .material = 0});
    desc.instances.push_back({.name = "Falling leaf", .mesh = 1, .material = 0});
    desc.instances.push_back({.name = "Chunk", .mesh = 0, .material = 0});
    desc.meshes.push_back(renderer::MakeBox("Leaf", {1.0f, 0.01f, 1.0f}));
    desc.firstMover = 2;
    desc.moverCount = 1;
    renderer::ParticleEmitter leaves;
    leaves.look = renderer::ParticleLook::Mesh;
    leaves.body = renderer::ParticleBody::Plate;
    leaves.firstInstance = 3;
    leaves.instanceCount = 1;
    renderer::ParticleEmitter falling = leaves;
    falling.instanceCount = 0;
    falling.meshes = {{.mesh = 1, .material = 0}};
    renderer::ParticleEmitter chunks;
    chunks.look = renderer::ParticleLook::Mesh;
    chunks.body = renderer::ParticleBody::Chunk;
    chunks.meshes = {{.mesh = 0, .material = 0}};
    desc.particles.emitters = {leaves, falling, chunks};
    desc.firstBody = 4;
    desc.bodyCount = 2;
    const auto casts = [&](bool movers, bool omitPanes)
    {
        std::string out;
        for (u32 i = 0; i < 6; ++i)
        {
            out += pt::CastsVirtualShadow(desc, i, movers, omitPanes) ? '1' : '0';
        }
        return out;
    };
    EXPECT(casts(false, false) == "110000"); // the kernel's maps: rays take the movers
    EXPECT(casts(true, true) == "101001");   // the hybrid's with a glass layer
    EXPECT(casts(true, false) == "111001");  // and without one: a window stops the sun as it stops the rays
}

// The pixels that ask for pages, and the footprint they are asked and read with.
TEST(VirtualShadow_ReceiversReadWhatTheyMark)
{
    EXPECT(pt::gpu::VsmReceives(0u, true) && pt::gpu::VsmReceives(0u, false));
    EXPECT(!pt::gpu::VsmReceives(pt::gpu::kVsmFlagSkipGrass, true));
    EXPECT(pt::gpu::VsmReceives(pt::gpu::kVsmFlagSkipGrass | pt::gpu::kVsmFlagChanges, false));
    EXPECT(pt::gpu::VsmReceives(pt::gpu::kVsmFlagSkipOthers, true));
    EXPECT(!pt::gpu::VsmReceives(pt::gpu::kVsmFlagSkipOthers, false));
    EXPECT((pt::gpu::kVsmFlagChanges & (pt::gpu::kVsmFlagSkipGrass | pt::gpu::kVsmFlagSkipOthers)) == 0u);
    // The grass a level coarser than what stands beside it, everywhere.
    for (float z = 1.0f; z < 1000.0f; z *= 1.37f)
    {
        const auto level = [&](bool grass)
        { return pt::gpu::VsmFootprintLevel(pt::gpu::VsmReceiverDepth(z, grass) * 1e-3f, 1e-4f, 0.0f, 16u); };
        EXPECT(level(true) == level(false) + 1u);
    }
}

// A particle asks for the pages of one level, those its lookup reads (VirtualShadowBall.hlsli), however large it is:
// its points, up to 0.7 of its radius from its middle, lie within them. A surface seen as finely asks for several
// levels.
TEST(VirtualShadow_ParticlesReadWhatTheyMark)
{
    const float3 camera(0.0f, 1.7f, 0.0f);
    const auto place = [](u32 i)
    {
        const u32 row = i / 8;
        return float3(0.37f * float(i % 8) - 1.3f, 0.5f * float(row), 3.0f + 0.21f * float(i));
    };
    u32 last = 0;
    for (float radius = 0.004f; radius < 30.0f; radius *= 1.7f)
    {
        VirtualShadowModel model({});
        model.BeginFrame(camera, kSun);
        u32 level = 0;
        for (u32 i = 0; i < 64; ++i)
        {
            level = model.MarkBall(place(i), radius);
        }
        const u32 needed = model.EndFrame().needed;
        EXPECT(needed > 0 && level >= last);
        last = level;
        const float texel = pt::gpu::VsmTexel(pt::gpu::kVsmFinestTexel, level);
        EXPECT(0.7f * radius + texel <= pt::gpu::kVsmKernelTexels * texel);
        for (u32 i = 0; i < 64; ++i)
        {
            EXPECT(model.LookupReads(place(i), float3(0.0f), level));
        }
        VirtualShadowModel surface({});
        surface.BeginFrame(camera, kSun);
        for (u32 i = 0; i < 64; ++i)
        {
            surface.Mark(place(i), texel);
        }
        EXPECT(surface.EndFrame().needed > needed);
    }
    EXPECT(last > 8);
    // A pixel far away is wider than a speck: the level follows the distance.
    pt::gpu::VirtualShadowData d{};
    d.anchor.w = 1e-3f;
    d.right.w = pt::gpu::kVsmFinestTexel;
    d.levels = 16;
    EXPECT(pt::gpu::VsmBallLevel(d, 0.01f, 400.0f) == pt::gpu::VsmBallLevel(d, 0.01f, 100.0f) + 2);
    EXPECT(pt::gpu::VsmBallLevel(d, 4.0f, 100.0f) == pt::gpu::VsmBallLevel(d, 4.0f, 1.0f));
}

// The march beside the surfaces (VirtualShadowLight.hlsl) reaches what a lookup's bias misses, and takes nothing for
// solid that is not.
TEST(VirtualShadow_BandReachesWhatTheBiasMisses)
{
    // 1080 rows over 60 degrees; clusters whose cuts lie 5 mm a metre apart; the finest texel a millimetre.
    pt::gpu::VirtualShadowData d{};
    d.anchor.w = 2.0f * std::tan(0.5236f) / 1080.0f;
    d.right.w = 0.001f;
    d.levels = 16u;
    d.searchLevel = 4u;
    const float texel = pt::gpu::VsmTexel(d.right.w, d.searchLevel);

    // A roof's tile, a step as high as the lookup starts above the surface, under a sun 8 degrees over the roof: its
    // shade is seven times as long as it is high. Reaching no farther than the bias, the march left the roof without.
    const float low = std::sin(0.14f);
    EXPECT(pt::gpu::VsmLookupBand(d, 8.0f, low, 0.5f, 8.0f).reach >= 1.5f * texel / low * 0.999f);
    EXPECT(pt::gpu::VsmLookupBand(d, 8.0f, 0.0f, 0.5f, 8.0f).reach < 1.0f); // not without end along the surface

    // Under any sun the march ends no nearer than the lookup begins: a texel and a half towards the sun from a start a
    // texel and a half off the surface. Shorter, a caster between the two threw no shadow.
    for (float sun = 1.0f; sun > 0.0f; sun -= 0.05f)
    {
        EXPECT(pt::gpu::VsmLookupBand(d, 8.0f, sun, 0.5f, 8.0f).reach >= 1.5f * texel * (1.0f + sun) * 0.999f);
    }

    // What the cuts lie apart is reached too, also from a page as old as its level allows.
    d.casterError = 0.005f;
    EXPECT(pt::gpu::VsmLookupBand(d, 60.0f, 1.0f, 0.5f, 60.0f).reach >= 2.0f * 0.005f * 60.0f);

    // A table's leg, seen 2 cm behind its front, stops the sun 2 m away.
    EXPECT(pt::gpu::VsmBandStops(pt::gpu::VsmLookupBand(d, 2.0f, 0.7f, 0.5f, 2.0f), 0.02f, 0.05f));
    // So does the next row of tiles, no higher than a pixel 25 m away: seen at a slant, its edge hides 8 cm.
    const float pixel = 25.0f * d.anchor.w;
    const pt::gpu::VsmBand roof = pt::gpu::VsmLookupBand(d, 25.0f, low, 0.35f, 25.0f);
    EXPECT(pt::gpu::VsmBandStops(roof, 0.08f, pixel));
    // The roof itself does not, whose texels' centres lie up to a pixel beside the march and as much nearer.
    EXPECT(!pt::gpu::VsmBandStops(roof, pixel, 0.0f) && !pt::gpu::VsmBandStops(roof, pixel, 0.1f * pixel));
    // A trunk 2 m in front of a wall 300 m away does not, though the cuts may lie 3 m apart there: the maps know it.
    const pt::gpu::VsmBand wall = pt::gpu::VsmLookupBand(d, 300.0f, 0.7f, 0.8f, 300.0f);
    EXPECT(wall.reach > 2.0f && !pt::gpu::VsmBandStops(wall, 2.0f, 2.0f));
    // Nor what lies behind the point.
    EXPECT(!pt::gpu::VsmBandStops(wall, 0.0f, 2.0f) && !pt::gpu::VsmBandStops(wall, -0.1f, 2.0f));
}

TEST(VirtualShadow_PassesRunHeadless)
{
    Headless h({"raytracing", "tonemap"});
    h.device->WaitIdle();
    h.scene = std::make_unique<renderer::Scene>(*h.device, BuiltinScene("sunset"));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
    EXPECT(h.runner->SetParameter("raytracing.virtualShadows", "1"));

    // The first frame starts the cache and runs every pass, the cascades none.
    renderer::FrameResult frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    for (const std::string& e : frame.validationErrors)
    {
        std::fprintf(stderr, "  %s\n", e.c_str());
    }
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Reset"));
    for (const char* pass : kVirtualShadowPasses)
    {
        EXPECT(HasPass(frame.graphText, pass));
    }
    EXPECT(!HasPass(frame.graphText, "ShadowCascades.Render"));
    EXPECT(!HasPass(frame.graphText, "VirtualShadow.Changes")); // no clusters
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'VirtualShadow.Pages'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'VirtualShadow.Mark'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'VirtualShadow.Cull'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'VirtualShadow.Clear'"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'VirtualShadow.Draw'"));
    EXPECT(ContainsLine(frame.commands, "DispatchMeshIndirect"));
    EXPECT(ContainsLine(frame.commands, "DispatchIndirect"));

    // Later frames keep the cache; a moving camera too.
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(!HasPass(frame.graphText, "VirtualShadow.Reset"));
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Render"));
    h.camera.position.x += 0.5f;
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(!HasPass(frame.graphText, "VirtualShadow.Reset"));
    EXPECT(!h.runner->FindFeature("raytracing")->GetStatus()["virtualShadows"]["idle"].AsBool());

    // Once a frame of a still camera found nothing to do (read back a few frames late: the Null device's counters
    // read zeros), its frames add no passes and sample the pages kept.
    for (u32 i = 0; i < 16 && HasPass(frame.graphText, "VirtualShadow.Mark"); ++i)
    {
        frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
    }
    EXPECT(!HasPass(frame.graphText, "VirtualShadow.Mark"));
    EXPECT(!HasPass(frame.graphText, "VirtualShadow.Readback"));
    EXPECT(h.runner->FindFeature("raytracing")->GetStatus()["virtualShadows"]["idle"].AsBool());

    // The debug view, and the cascades back at the switch.
    EXPECT(h.runner->SetParameter("raytracing.debugView", "21"));
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(h.runner->SetParameter("raytracing.debugView", "0"));
    EXPECT(h.runner->SetParameter("raytracing.virtualShadows", "0"));
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "ShadowCascades.Render"));
    EXPECT(!HasPass(frame.graphText, "VirtualShadow.Mark"));
    // Back on: the frames in between left the cache behind, it starts again.
    EXPECT(h.runner->SetParameter("raytracing.virtualShadows", "1"));
    frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Reset"));
    const std::string status = h.runner->DescribeFeatures().Dump(0);
    EXPECT(status.find("\"virtualShadows\"") != std::string::npos);
}

// The depths the pages hold stay while what is in sight lies within them. What flies away leaves them again and again,
// and begins the pages again a few times.
TEST(VirtualShadow_DepthsReachPastWhatMoves)
{
    pt::VirtualShadowDepths depths;
    depths.Follow(0.0, 10.0, true);
    EXPECT(depths.lo == -1.0 && depths.hi == 11.0);
    depths.Follow(-0.9, 10.9, false); // the same one, rounded where the render origin moved
    EXPECT(depths.lo == -1.0 && depths.hi == 11.0);
    depths.Follow(3.0, 4.0, false);
    EXPECT(depths.lo == 2.0 && depths.hi == 5.0);
    u32 begun = 0;
    for (double y = 3.0; y > -8192.0; y -= 1.5) // 90 m/s
    {
        const double before = depths.lo;
        depths.Follow(y, 4.0, false);
        EXPECT(depths.lo <= y && depths.hi == 5.0);
        begun += depths.lo != before ? 1u : 0u;
    }
    EXPECT(begun > 0 && begun < 16);
    depths.Follow(-5.0, 5.0, true);
    EXPECT(depths.lo == -6.0 && depths.hi == 6.0);
}

// A mover that comes into sight beyond those depths begins the pages again, or what it stands on would have no shadow;
// flying on, it does not. The cascades draw no mover, and stay whatever it does.
TEST(VirtualShadow_PagesReachWhereMoversComeHeadless)
{
    Headless h({"raytracing"});
    h.device->WaitIdle();
    renderer::SceneDesc desc = BuiltinScene("sunset");
    const u32 crate = u32(desc.instances.size());
    desc.instances.push_back({.name = "Crate", .mesh = u32(desc.meshes.size()), .hidden = true});
    desc.meshes.push_back(renderer::MakeBox("Crate", {0.5f, 0.5f, 0.5f}));
    desc.firstMover = crate;
    desc.moverCount = 1;
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
    EXPECT(h.runner->SetParameter("raytracing.virtualShadows", "1"));
    const auto draws = [&](std::string_view pass)
    {
        const renderer::FrameResult frame = h.Frame();
        EXPECT(frame.validationErrors.empty());
        return HasPass(frame.graphText, pass);
    };
    EXPECT(draws("VirtualShadow.Reset"));
    EXPECT(!draws("VirtualShadow.Reset"));
    const renderer::GpuScene& scene = h.scene->Get();
    const float size = hlsl::length(scene.boundsMax - scene.boundsMin);
    auto fly = [&, metres = 0.0f]() mutable
    {
        renderer::Instance pose;
        renderer::SetTransform(pose, scene.sky.sunDirection * (size + 10.0f + metres++), 0.0f);
        return h.scene->SetMoverTransform(crate, pose.transform);
    };
    for (int i = 0; i < 30; ++i)
    {
        EXPECT(fly() && draws("VirtualShadow.Reset") == (i == 0));
    }
    EXPECT(h.runner->SetParameter("raytracing.virtualShadows", "0"));
    for (int i = 0; i < 5; ++i)
    {
        EXPECT(fly() && draws("ShadowCascades.Render") == (i == 0));
    }
}

// What moves is found to have moved by where its pages show it (VirtualShadowPlace): a step, a turn on the spot,
// another pose, its coming and going; not by the rounding of a render origin's move.
TEST(VirtualShadow_MoversStandWhereTheirPagesShowThem)
{
    using pt::gpu::VirtualShadowPlace;
    using pt::gpu::VsmStands;
    const auto turn = [](float angle, hlsl::uint pose)
    {
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        return pt::gpu::VsmTurn({c, 0.0f, s, 5.0f}, {0.0f, 1.0f, 0.0f, 6.0f}, {-s, 0.0f, c, 7.0f}, pose);
    };
    const VirtualShadowPlace at{float3(5.0f, 1.0f, 7.0f), 0.5f, turn(0.3f, 4), 0, 0, 0};
    const auto with = [&](auto&& change)
    {
        VirtualShadowPlace place = at;
        change(place);
        return VsmStands(at, place);
    };
    EXPECT(with([](VirtualShadowPlace&) {}));
    EXPECT(with([](VirtualShadowPlace& p) { p.centre.x += 2e-4f; }));
    EXPECT(!with([](VirtualShadowPlace& p) { p.centre.y += 2e-3f; }));
    EXPECT(!with([](VirtualShadowPlace& p) { p.radius = 0.0f; }));
    EXPECT(!with([&](VirtualShadowPlace& p) { p.turn = turn(0.3f, 5); }));
    // Symmetric about the angle at which its box is widest, a turn leaves the box as it was, and still is one.
    EXPECT(turn(0.25f * 3.14159265f - 0.01f, 4) != turn(0.25f * 3.14159265f + 0.01f, 4));
}

// The dynamics' movers cast no pages (their shadows are traced): while only they move, a still camera's frames add
// no passes (what they hide and uncover reads its neighbours' pages, or a coarser level's).
TEST(VirtualShadow_StillCameraStaysIdleWhileMoversMoveHeadless)
{
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    const renderer::LeafKinds kinds = renderer::MakeLeafKinds(desc);
    renderer::ScatterLeaves(desc, kinds, {0.0f, 1.5f, 0.0f}, 0.8f, 100, 3);
    renderer::AddBalls(desc, 2);
    desc.dynamics.wind.speed = 5.0f;
    desc.sky.physical = true; // a sun
    desc.sky.sunElevation = 60.0f;
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, std::move(desc));
        const renderer::Camera camera = scene.Desc().camera;
        renderer::FrameRunner runner(*device, tasks, {.width = 32, .height = 18, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        EXPECT(runner.SetParameter("raytracing.accumulate", "0"));
        EXPECT(runner.SetParameter("raytracing.raster", "1"));
        EXPECT(runner.SetParameter("raytracing.virtualShadows", "1"));
        auto render = [&]
        {
            scene.Update();
            renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
            return result;
        };
        renderer::FrameResult result = render();
        for (u32 frame = 0; frame < 32 && HasPass(result.graphText, "VirtualShadow.Mark"); ++frame)
        {
            result = render();
        }
        EXPECT(!HasPass(result.graphText, "VirtualShadow.Mark"));
        // A ball thrown every frame: the movers move in each of them.
        const u64 motion = scene.Get().motionVersion;
        for (u32 frame = 0; frame < 12; ++frame)
        {
            EXPECT(scene.Throw(float3(0.0f, 1.0f, 2.0f), float3(0.0f, 1.0f, -3.0f), 0.11f));
            result = render();
            EXPECT(!HasPass(result.graphText, "VirtualShadow.Mark"));
        }
        EXPECT(scene.Get().motionVersion >= motion + 12);
    }
    device->WaitIdle();
}

TEST(VirtualShadow_CutoutsDrawWithTheirTestHeadless)
{
    Headless h({"raytracing"});
    h.device->WaitIdle();
    renderer::SceneDesc desc = BuiltinScene("textured");
    bool cutout = false;
    for (renderer::Material& m : desc.materials)
    {
        if (m.textures != renderer::kNoTextures && !cutout)
        {
            m.alphaCutoff = 0.5f;
            cutout = true;
        }
    }
    EXPECT(cutout);
    desc.sky.physical = true;
    desc.sky.sunElevation = 40.0f;
    h.scene = std::make_unique<renderer::Scene>(*h.device, std::move(desc));
    h.camera = h.scene->Desc().camera;
    EXPECT(h.runner->SetParameter("raytracing.accumulate", "0"));
    EXPECT(h.runner->SetParameter("raytracing.raster", "1"));
    EXPECT(h.runner->SetParameter("raytracing.virtualShadows", "1"));
    renderer::FrameResult frame = h.Frame();
    EXPECT(frame.validationErrors.empty());
    EXPECT(HasPass(frame.graphText, "VirtualShadow.Render"));
    EXPECT(ContainsLine(frame.commands, "SetPipeline pipeline 'VirtualShadow.DrawCutout'"));
}

TEST(VirtualShadow_ClustersCastAndInvalidateHeadless)
{
    renderer::SceneDesc desc = scenes::MakeCornellBox();
    desc.clusterGeometry = ClusteredGrid(48);
    const u32 materialBase = u32(desc.materials.size());
    desc.materials.push_back({.name = "Clustered"});
    for (u32 i = 0; i < 3; ++i)
    {
        renderer::ClusterInstance instance{.name = std::format("Grid{}", i), .mesh = 0, .materialBase = materialBase};
        instance.transform[0][0] = instance.transform[1][1] = instance.transform[2][2] = 0.3f;
        instance.transform[0][3] = float(i) * 0.6f - 0.6f;
        instance.transform[1][3] = 0.3f;
        desc.clusterInstances.push_back(instance);
    }
    desc.sky.physical = true; // a sun
    desc.sky.sunElevation = 60.0f;
    auto device = rhi::CreateDevice({.backend = rhi::Backend::Null});
    {
        TaskSystem tasks(2);
        renderer::FeatureRegistry registry;
        renderer::RegisterBuiltinFeatures(registry);
        renderer::Scene scene(*device, std::move(desc), {.geometryBytes = 8u << 20, .clasBytes = 8u << 20});
        renderer::Camera camera = scene.Desc().camera;
        renderer::FrameRunner runner(*device, tasks,
                                     {.width = 32, .height = 18, .captureCommands = true, .captureGraph = true});
        EXPECT(runner.AddFeature("raytracing", registry.Create("raytracing")));
        EXPECT(runner.SetParameter("raytracing.accumulate", "0"));
        EXPECT(runner.SetParameter("raytracing.raster", "1"));
        EXPECT(runner.SetParameter("raytracing.virtualShadows", "1"));
        auto render = [&]
        {
            scene.Update();
            renderer::FrameResult result = runner.RenderFrame(scene.Get(), camera);
            EXPECT(result.validationErrors.empty());
            for (const std::string& e : result.validationErrors)
            {
                std::fprintf(stderr, "  %s\n", e.c_str());
            }
            return result;
        };
        for (u32 frame = 0; frame < 64 && !(scene.GetClusterStats().coarseReady && frame >= 4); ++frame)
        {
            render();
        }
        EXPECT(scene.GetClusterStats().coarseReady);
        // A still camera does not compare the shadow cut again, and adds no passes once a frame of it found nothing
        // to do; one that moves does (its cut may differ).
        renderer::FrameResult result = render();
        EXPECT(!HasPass(result.graphText, "VirtualShadow.Changes"));
        for (u32 frame = 0; frame < 64 && HasPass(result.graphText, "VirtualShadow.Mark"); ++frame)
        {
            result = render();
        }
        EXPECT(!HasPass(result.graphText, "VirtualShadow.Mark"));
        camera.position.x += 0.1f;
        result = render();
        for (const char* pass : kVirtualShadowPasses)
        {
            EXPECT(HasPass(result.graphText, pass));
        }
        EXPECT(HasPass(result.graphText, "VirtualShadow.Changes"));
        // The culling and the invalidation take the clusters' own spheres from the slot table's (made with a slot).
        for (const char* pass : {"VirtualShadow.Changes", "VirtualShadow.Cull"})
        {
            EXPECT(PassReads(result.graphText, pass, "Clusters.SlotSpheres"));
        }
        EXPECT(!HasPass(result.graphText, "ShadowCascades.Render"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'VirtualShadow.Changes'"));
        EXPECT(ContainsLine(result.commands, "SetPipeline pipeline 'VirtualShadow.Draw'"));
    }
    device->WaitIdle();
}
