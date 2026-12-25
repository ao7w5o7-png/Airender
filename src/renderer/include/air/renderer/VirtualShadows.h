#pragma once

// Virtual shadow maps of the sun for the rasterized first surface (raytracing.virtualShadows, docs/architecture.md
// §8.32): what a frame did with its pages, and the page cache run on the CPU for tests.

#include "air/core/Types.h"
#include "air/renderer/shader/HlslCompat.h"

#include <memory>

namespace air::renderer
{
struct SceneDesc;
}

namespace air::pt
{

struct VirtualShadowSettings
{
    u32 pages = 2048;           // the pool's physical pages (128 x 128 texels each)
    u32 budget = 384;           // pages a frame renders at most; the others in the next frames
    float filterRadius = 30.0f; // metres: the farthest blocker a penumbra is searched for
    float lodBias = 0.0f;       // log2 of the texels per pixel footprint: positive is coarser
    float cutTolerance = 24.0f; // texels of a level a changed cluster must move to make its pages dirty
    bool traceEdges = true;     // the reader traces what the filter finds partly lit; off: the filter's value
    bool operator==(const VirtualShadowSettings&) const = default;
};

// A frame's pages (read back from the GPU a few frames late: `frame` is the frame they are of).
struct VirtualShadowStats
{
    bool active = false; // the last frame's sun shadows came from the virtual pages
    bool idle = false;   // it added no passes: nothing changed since a frame that found nothing to do
    u64 frame = 0;       // the cache's frame the counts below are of (0: none read back yet)
    u32 levels = 0;
    u32 poolPages = 0;
    u32 poolUsed = 0;          // physical pages that hold a page
    u32 needed = 0;            // pages the receivers needed
    u32 cached = 0;            // of them, kept from earlier frames
    u32 rendered = 0;          // rendered (new, or what they show changed)
    u32 deferred = 0;          // to render beyond the frame's budget, left for the next frames
    u32 allocated = 0;         // got a physical page
    u32 evicted = 0;           // given up for others (the least recently used)
    u32 released = 0;          // scrolled out of their level
    u32 overflow = 0;          // needed but found no physical page (the pool is full): coarser levels stand in
    u32 invalidated = 0;       // made dirty by changed casters
    u32 changedClusters = 0;   // clusters new in the shadow cut
    u32 pairs = 0;             // (caster, page) draws
    bool pairOverflow = false; // the draws did not fit: the frame's renders were dropped, the budget halved
    u32 wide = 0;              // casters and new clusters too wide to walk a level's pages: walked a list instead
    u32 budget = 0;            // pages a frame may render
    u32 meshCasters = 0;       // the groups of triangles of the meshes that cast (this frame's, not read back)
    u64 renderedTotal = 0;     // pages rendered since the cache began
    u32 resets = 0;            // times the cache began again (another sun, scene or pool)
    u64 memoryBytes = 0;       // the atlas, the state and the draw lists
};

// The page cache on the CPU: the GPU passes' own code (VirtualShadowCache.hlsli) run over a copy of their state
// buffer, a thread after the other in the passes' order: the pages a frame marks are needed, rendered when new or
// changed and kept otherwise, the least recently used evicted when the pool is full, the pages a caster's change
// shows in made dirty, the casters paired with the pages to render they cover. Tests drive it with receivers,
// clusters and casters instead of a visibility buffer and a scene.
class VirtualShadowModel
{
public:
    struct Config
    {
        u32 levels = 16;
        u32 poolPages = 2048;
        u32 budget = 1024;
        float lodBias = 0.0f;
        float searchRadius = 0.14f;  // metres: the blocker search's (sunTanRadius * shadowFilterRadius)
        float cutTolerance = 1.0f;   // texels
        u32 pairCapacity = 1u << 22; // (caster, page) pairs a frame draws, the last eighth for cutouts
    };
    explicit VirtualShadowModel(const Config& config);
    ~VirtualShadowModel();
    VirtualShadowModel(const VirtualShadowModel&) = delete;
    VirtualShadowModel& operator=(const VirtualShadowModel&) = delete;

    // The render origin moved to (x, y, z) in the world (docs/architecture.md §8.29): the next frames' positions are
    // relative to it (the levels' grids stay the world's; the pages' rendered anchors follow it in the next frame).
    void MoveOrigin(double x, double y, double z);
    // A frame: light space for the sun (another direction starts the cache again), its levels around the camera.
    void BeginFrame(hlsl::float3 camera, hlsl::float3 toSun);
    // A receiver at p whose pixel covers `footprint` metres: the pages its lookup reads are needed (VsmMarkReceiver).
    void Mark(hlsl::float3 p, float footprint);
    // A particle of `radius` metres at p that covers many pixels (VirtualShadowMarkParticles.hlsl): the level it asks
    // for.
    u32 MarkBall(hlsl::float3 p, float radius);
    // A cluster new in the shadow cut, its sphere and how far it lies from the surface it replaced: the pages under
    // it are made dirty where that shows (VsmInvalidate).
    void Change(hlsl::float3 centre, float radius, float error);
    // A cluster of the frame's shadow cut, each of them in a frame that compares the cut (VsmClusterIsNew): one not
    // in the last compared frame's cut changes the pages under it (Change).
    void Cluster(u32 instance, u32 slot, u32 group, hlsl::float3 centre, float radius, float error);
    // A caster of the frame, a box: paired with the pages to render it covers (VsmCullCaster; CasterPairs).
    void Caster(hlsl::float3 centre, hlsl::float3 halfSize);
    // The frame's update, eviction, allocation, render list, culling and end.
    VirtualShadowStats EndFrame();
    // Whether the page under a point at a level is readable (rendered, not dirty: VsmEntryReads).
    bool IsRendered(hlsl::float3 p, u32 level) const;
    // The readable page under a point at a level: where the camera was when it was rendered (xyz) and the cut's error
    // then (w); w < 0: no readable page.
    hlsl::float4 Rendered(hlsl::float3 p, u32 level) const;
    // Whether the trace's lookup of a point (geometric normal n) at a level finds every page its kernels reach.
    bool LookupReads(hlsl::float3 p, hlsl::float3 n, u32 level) const;
    // The level's readable pages.
    u32 ReadablePages(u32 level) const;
    // The pairs the last frame culled for its k-th caster.
    u32 CasterPairs(u32 caster) const;
    // The level a receiver's footprint picks.
    u32 FootprintLevel(float footprint) const;

private:
    struct State;
    std::unique_ptr<State> mState;
};

// The depths along the sun the maps hold, metres from the world's zero: a box around the scene and the places its
// movers came to (GpuScene::boundsMin, moversMin), and a metre more each way. They are kept while the box stays within,
// as every page begins again with others. Where it grew they reach further than it does: something that flies away
// would else begin the pages again in every frame.
struct VirtualShadowDepths
{
    double lo = 1e300;
    double hi = -1e300;
    double box = 0.0; // the size of the box they began with

    // The box reaches from boxLo to boxHi in this frame. `begin`: the sun or the scene is another one.
    void Follow(double boxLo, double boxHi, bool begin);
};

// Whether a mesh instance casts into the maps. What moves by itself does with `movers`, particles' chunks among it,
// blown leaves never: the pages under them would be rendered again every frame. With `omitPanes` the panes of the glass
// layer do not.
bool CastsVirtualShadow(const renderer::SceneDesc& desc, u32 instance, bool movers, bool omitPanes);

} // namespace air::pt
