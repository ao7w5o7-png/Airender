// The virtual shadow maps' page cache (VirtualShadowShared.h, docs/architecture.md §8.32): what each thread of the
// passes does with the cache's state (marking, invalidation, the page table's update, eviction, allocation, the
// render list, the culling's walk over the pages to render, the frame's end). Shared by the GPU's passes
// (VirtualShadowMark.hlsl, VirtualShadowMarkParticles.hlsl, VirtualShadowChanges.hlsl, VirtualShadowPages.hlsl,
// VirtualShadowCull.hlsl) and the CPU model of the cache the tests drive (VirtualShadowModel), which runs the passes'
// threads one after the other. The including code includes VirtualShadowPages.hlsli and defines, before including this
// file:
//   uint VsmLoad(uint at)                   the state's word at byte offset `at`
//   void VsmStore(uint at, uint value)
//   uint VsmAtomicAdd(uint at, uint value)  atomics on the state's words, returning the word before
//   uint VsmAtomicOr(uint at, uint value)
//   void VsmAtomicMin(uint at, uint value)
//   void VsmAtomicMax(uint at, uint value)
//   VirtualShadowLevel VsmLoadLevel(uint level)  the level's window this frame
//   void VsmStorePair(uint at, uint item, uint entry, bool cutout)
//       the culling's at-th pair (the at-th cutout one with `cutout`): caster `item` drawn into table entry `entry`
// and, in C++, the wave intrinsics used here (WaveActiveMin / Max, WaveActiveAllEqual, WaveIsFirstLane,
// WaveActiveCountBits) for a wave of one lane.
#ifndef AIR_PT_VIRTUAL_SHADOW_CACHE_HLSLI
#define AIR_PT_VIRTUAL_SHADOW_CACHE_HLSLI

#include "air/renderer/shader/VirtualShadowPages.hlsli"

// Pages of a level a rectangle visits at most (a coarse cluster or a large caster in a fine level's window): a wider
// one walks a list of pages for all such levels at once (the pool's for the invalidation, the render list for the
// culling) instead.
AIR_CONST uint kVsmMaxVisits = 4096u;

AIR_INLINE uint VsmCounter(uint counter)
{
    return VsmLoad(counter * 4u);
}

AIR_INLINE void VsmSetCounter(uint counter, uint value)
{
    VsmStore(counter * 4u, value);
}

// Adds the wave's lanes where `condition` holds to a counter, in one atomic.
AIR_INLINE void VsmCountLanes(uint counter, bool condition)
{
    uint n = WaveActiveCountBits(condition);
    if (WaveIsFirstLane() && n > 0u)
    {
        VsmAtomicAdd(counter * 4u, n);
    }
}

// The frame's render list's room: the budget, halved after the pairs overflowed.
AIR_INLINE uint VsmBudget(VirtualShadowData d)
{
    return min(VsmCounter(kVsmCounterBudget), d.budget);
}

// The free list's length after eviction.
AIR_INLINE uint VsmFreePages()
{
    return VsmCounter(kVsmCounterFree) + VsmCounter(kVsmCounterEvicted);
}

// kVsmModeReset, a thread per index: every page free and every bit clear, the counters started.
AIR_INLINE void VsmReset(VirtualShadowData d, uint i)
{
    uint entries = d.levels * kVsmLevelEntries;
    if (i < entries)
    {
        VsmStore(d.tableOffset + i * 8u, 0u);
        VsmStore(d.tableOffset + i * 8u + 4u, kVsmNoPage);
    }
    if (i < entries / 32u)
    {
        VsmStore(d.neededOffset + i * 4u, 0u);
    }
    if (i < d.poolPages)
    {
        for (uint word = 0u; word < 8u; ++word)
        {
            VsmStore(d.physicalOffset + i * 32u + word * 4u, word == 0u ? kVsmNoOwner : 0u);
        }
        VsmStore(d.freeOffset + i * 4u, i);
    }
    // Both arrays of cluster bits, one after the other.
    if (i < 2u * ((d.bloomMask + 1u) / 32u))
    {
        VsmStore(min(d.bloomOffset, d.bloomPrevOffset) + i * 4u, 0u);
    }
    if (i < kVsmCounterWords + kVsmHistogramWords)
    {
        VsmStore(i * 4u, i == kVsmCounterFree ? d.poolPages : (i == kVsmCounterBudget ? d.budget : 0u));
    }
}

// The first group of VirtualShadowMark.hlsl, a thread per word: the frame's counters started (all but the free
// list, the budget and the pages rendered in all), the rectangles of pages to render empty (their low corners at
// the largest value).
AIR_INLINE void VsmStartCounters(uint i)
{
    if (i >= kVsmCounterWords + kVsmHistogramWords)
    {
        return;
    }
    bool keep = i == kVsmCounterFree || i == kVsmCounterBudget || i == kVsmCounterRenderedLow ||
                i == kVsmCounterRenderedHigh;
    bool rectLow = i >= kVsmCounterRects && i < kVsmCounterBlocks && ((i - kVsmCounterRects) & 3u) < 2u;
    if (!keep)
    {
        VsmStore(i * 4u, rectLow ? 0xFFFFFFFFu : 0u);
    }
}

// A page needed this frame (kVsmNoEntry: none); a wave whose lanes all mark the same page marks it once.
AIR_INLINE void VsmMarkNeeded(VirtualShadowData d, uint entry)
{
    bool marks = entry != kVsmNoEntry;
    if (WaveActiveAllEqual(entry))
    {
        marks = marks && WaveIsFirstLane();
    }
    if (marks)
    {
        VsmAtomicOr(d.neededOffset + (entry >> 5u) * 4u, 1u << (entry & 31u));
    }
}

// The pages needed that a lookup at light space `position` (VsmLightPosition) reads in the levels `fine` to `coarse`, as
// far around it as it reaches (kVsmMarkTexels: up to 2 x 2 pages a level). A lane that asks for none (not `reads`) walks
// the levels of its wave's other lanes.
AIR_INLINE void VsmMarkLevels(VirtualShadowData d, bool reads, float2 position, uint fine, uint coarse)
{
    uint first = WaveActiveMin(reads ? fine : 0xFFFFFFFFu);
    uint last = WaveActiveMax(reads ? coarse : 0u);
    int lastPage = int(kVsmLevelPages) - 1;
    for (uint level = first; level <= last; ++level)
    {
        VirtualShadowLevel window = VsmLoadLevel(level);
        float size = VsmTexel(d.right.w, level);
        float tx = (position.x + window.anchorX) / size;
        float ty = (position.y + window.anchorY) / size;
        int x0 = VsmPageOf(tx - kVsmMarkTexels);
        int y0 = VsmPageOf(ty - kVsmMarkTexels);
        int x1 = VsmPageOf(tx + kVsmMarkTexels);
        int y1 = VsmPageOf(ty + kVsmMarkTexels);
        bool marks =
            reads && level >= fine && level <= coarse && x1 >= 0 && y1 >= 0 && x0 <= lastPage && y0 <= lastPage;
        x0 = max(x0, 0);
        y0 = max(y0, 0);
        x1 = min(x1, lastPage);
        y1 = min(y1, lastPage);
        AIR_UNROLL
        for (uint k = 0u; k < 4u; ++k)
        {
            bool right = (k & 1u) != 0u;
            bool below = (k & 2u) != 0u;
            bool repeat = (right && x1 == x0) || (below && y1 == y0);
            uint entry = marks && !repeat
                             ? VsmEntry(level, window.originX + (right ? x1 : x0), window.originY + (below ? y1 : y0))
                             : kVsmNoEntry;
            VsmMarkNeeded(d, entry);
        }
    }
}

// VirtualShadowMark.hlsl, a thread per pixel: the pages a surface's lookup reads needed, whose pixel covers `footprint`
// metres: every level from its footprint's to the blocker search's (VsmCoarsestLevel).
AIR_INLINE void VsmMarkReceiver(VirtualShadowData d, bool surface, float2 position, float footprint)
{
    uint fine = VsmFootprintLevel(footprint, d.right.w, d.cameraRight.w, d.levels);
    VsmMarkLevels(d, surface, position, fine, VsmCoarsestLevel(fine, d.searchLevel, d.levels));
}

AIR_INLINE bool VsmBitSet(uint offset, uint bit)
{
    return ((VsmLoad(offset + (bit >> 5u) * 4u) >> (bit & 31u)) & 1u) != 0u;
}

// VirtualShadowChanges.hlsl, a thread per cluster of the shadow cut: its two bits (hashes of its instance, slot and
// group) set in this frame's array. It is new if last frame's array lacks either (never in the frame that fills the
// first array: `fill`), counted by kVsmCounterChanged.
AIR_INLINE bool VsmClusterIsNew(VirtualShadowData d, uint instance, uint slot, uint group, bool fill)
{
    uint h1 = VsmHash(instance * 0x9E3779B9u ^ VsmHash(slot ^ VsmHash(group)));
    uint h2 = VsmHash(h1 ^ 0x68E31DA4u);
    uint b1 = h1 & d.bloomMask;
    uint b2 = h2 & d.bloomMask;
    VsmAtomicOr(d.bloomOffset + (b1 >> 5u) * 4u, 1u << (b1 & 31u));
    VsmAtomicOr(d.bloomOffset + (b2 >> 5u) * 4u, 1u << (b2 & 31u));
    if (fill || (VsmBitSet(d.bloomPrevOffset, b1) && VsmBitSet(d.bloomPrevOffset, b2)))
    {
        return false;
    }
    VsmAtomicAdd(kVsmCounterChanged * 4u, 1u);
    return true;
}

// The rendered page at the window's page (x, y) of a level made dirty: 1 if it was not yet.
AIR_INLINE uint VsmMakeDirty(VirtualShadowData d, VirtualShadowLevel window, uint level, int x, int y)
{
    int px = window.originX + x;
    int py = window.originY + y;
    uint at = d.tableOffset + VsmEntry(level, px, py) * 8u;
    if ((VsmLoad(at) & kVsmRendered) == 0u || VsmLoad(at + 4u) != VsmPackPage(px, py))
    {
        return 0u;
    }
    return (VsmAtomicOr(at, kVsmDirty) & kVsmDirty) == 0u ? 1u : 0u;
}

// The window's pages a sphere at light space `position` of `radius` metres covers in a level, clipped to the window.
AIR_INLINE VsmRect VsmSphereRect(VirtualShadowData d, VirtualShadowLevel window, uint level, float2 position,
                                 float radius)
{
    int lastPage = int(kVsmLevelPages) - 1;
    return VsmClipRect(VsmBoundsRect(d, window, level, position, float2(radius, radius)), 0, 0, lastPage, lastPage);
}

// VirtualShadowChanges.hlsl, for a new cluster: the rendered pages under its sphere at light space `position`, grown
// by its change (`reach` metres: what it replaced lies within), made dirty in every level whose texels are at most
// its change by `error` metres over the cut tolerance (where it shows). A level whose rectangle holds more than
// kVsmMaxVisits pages walks the pool's pages instead.
AIR_INLINE void VsmInvalidate(VirtualShadowData d, float2 position, float reach, float error)
{
    uint invalidated = 0u;
    uint wide = 0u; // levels whose rectangle holds more than kVsmMaxVisits pages
    for (uint level = 0u; level < d.levels; ++level)
    {
        if (!VsmChangeShows(error, VsmTexel(d.right.w, level), d.cutTolerance))
        {
            break; // nor in the coarser levels
        }
        VirtualShadowLevel window = VsmLoadLevel(level);
        VsmRect rect = VsmSphereRect(d, window, level, position, reach);
        if (VsmRectPages(rect) > kVsmMaxVisits)
        {
            wide |= 1u << level;
            continue;
        }
        for (int y = rect.y0; y <= rect.y1; ++y)
        {
            for (int x = rect.x0; x <= rect.x1; ++x)
            {
                invalidated += VsmMakeDirty(d, window, level, x, y);
            }
        }
    }
    if (wide != 0u)
    {
        VsmAtomicAdd(kVsmCounterWide * 4u, 1u);
        for (uint physical = 0u; physical < d.poolPages; ++physical)
        {
            uint entry = VsmLoad(d.physicalOffset + physical * 32u); // VirtualShadowPhysical::owner
            uint level = entry >> kVsmLevelShift;
            if (entry == kVsmNoOwner || ((wide >> level) & 1u) == 0u)
            {
                continue;
            }
            VirtualShadowLevel window = VsmLoadLevel(level);
            int x;
            int y;
            VsmEntryWindowPage(window, entry, x, y);
            if (VsmInRect(VsmSphereRect(d, window, level, position, reach), x, y))
            {
                invalidated += VsmMakeDirty(d, window, level, x, y);
            }
        }
    }
    if (invalidated > 0u)
    {
        VsmAtomicAdd(kVsmCounterInvalidated * 4u, invalidated);
    }
}

// Adds a page to render to its level's rectangle of them and sets its block's bit (the culling visits only those).
AIR_INLINE void VsmAddToRect(uint entry)
{
    uint level = entry >> kVsmLevelShift;
    int x;
    int y;
    VsmEntryWindowPage(VsmLoadLevel(level), entry, x, y);
    uint rect = (kVsmCounterRects + level * 4u) * 4u;
    VsmAtomicMin(rect, uint(x));
    VsmAtomicMin(rect + 4u, uint(y));
    VsmAtomicMax(rect + 8u, uint(x));
    VsmAtomicMax(rect + 12u, uint(y));
    uint block = (uint(y) / kVsmBlockPages) * kVsmLevelBlocks + uint(x) / kVsmBlockPages;
    VsmAtomicOr((kVsmCounterBlocks + level * kVsmBlockWordsPerLevel + block / 32u) * 4u, 1u << (block & 31u));
}

// Into the render list if the budget has room (else left for the next frames): the entry's flags with
// kVsmRenderNow.
AIR_INLINE uint VsmTryRender(VirtualShadowData d, uint entry, uint flags)
{
    uint at = VsmAtomicAdd(kVsmCounterRenders * 4u, 1u);
    if (at >= VsmBudget(d))
    {
        VsmAtomicAdd(kVsmCounterDeferred * 4u, 1u);
        return flags;
    }
    VsmStore(d.renderOffset + at * 4u, entry);
    VsmAddToRect(entry);
    return flags | kVsmRenderNow;
}

// A physical page onto the free list.
AIR_INLINE void VsmFreePage(VirtualShadowData d, uint physical)
{
    uint at = VsmAtomicAdd(kVsmCounterFree * 4u, 1u);
    VsmStore(d.freeOffset + at * 4u, physical);
    VsmStore(d.physicalOffset + physical * 32u, kVsmNoOwner);
}

// kVsmModeUpdate, a thread per table entry: freed if its page scrolled out of its level's window; if needed, its
// page stamped with the frame and into the render list when not rendered yet, listed at the requests' end for
// kVsmModeArgs when dirty, or requested without a physical page; if not needed, its page's age into the histogram
// eviction reads.
AIR_INLINE void VsmUpdate(VirtualShadowData d, uint entry)
{
    uint entries = d.levels * kVsmLevelEntries;
    if (entry >= entries)
    {
        return;
    }
    VirtualShadowLevel window = VsmLoadLevel(entry >> kVsmLevelShift);
    uint at = d.tableOffset + entry * 8u;
    uint flags = VsmLoad(at);
    uint page = VsmLoad(at + 4u);
    bool needed = ((VsmLoad(d.neededOffset + (entry >> 5u) * 4u) >> (entry & 31u)) & 1u) != 0u;
    bool released = false;
    if ((flags & kVsmAllocated) != 0u && page != VsmEntryPage(window, entry))
    {
        VsmFreePage(d, flags & kVsmPhysicalMask);
        flags = 0u;
        page = kVsmNoPage;
        released = true;
    }
    flags &= ~kVsmRenderNow;
    bool cached = false;
    if ((flags & kVsmAllocated) != 0u)
    {
        uint physical = d.physicalOffset + (flags & kVsmPhysicalMask) * 32u;
        if (needed)
        {
            VsmStore(physical + 4u, d.frame);
            if ((flags & kVsmRendered) == 0u)
            {
                flags = VsmTryRender(d, entry, flags); // allocated before but not rendered yet: a hole
            }
            else if ((flags & kVsmDirty) != 0u)
            {
                uint i = VsmAtomicAdd(kVsmCounterDirty * 4u, 1u);
                VsmStore(d.requestsOffset + (entries - 1u - i) * 4u, entry);
            }
            else
            {
                cached = true;
            }
        }
        else
        {
            uint age = min(d.frame - VsmLoad(physical + 4u), kVsmHistogramWords - 1u);
            VsmAtomicAdd((kVsmCounterWords + age) * 4u, 1u);
        }
    }
    else if (needed)
    {
        uint i = VsmAtomicAdd(kVsmCounterRequests * 4u, 1u);
        VsmStore(d.requestsOffset + i * 4u, entry);
    }
    VsmStore(at, flags);
    VsmStore(at + 4u, page);
    VsmCountLanes(kVsmCounterNeeded, needed);
    VsmCountLanes(kVsmCounterCached, cached);
    VsmCountLanes(kVsmCounterReleased, released);
}

// kVsmModeEvict: the requests the free list lacks (0: none, and the pass does nothing).
AIR_INLINE uint VsmEvictNeed()
{
    uint requests = VsmCounter(kVsmCounterRequests);
    uint free = VsmCounter(kVsmCounterFree);
    return requests > free ? requests - free : 0u;
}

// Then, by one thread, the least recently used pages that hold `need`: those unused for longer than `threshold`
// frames (the histogram's oldest ages until they hold enough pages), and of that age `limit` (as many as still lack).
// Fewer unused pages than needed: all of them.
AIR_INLINE void VsmEvictThreshold(uint need, AIR_OUT(uint) threshold, AIR_OUT(uint) limit)
{
    uint above = 0u;
    threshold = 1u;
    limit = 0xFFFFFFFFu;
    for (uint age = kVsmHistogramWords - 1u; age >= 1u; --age)
    {
        uint n = VsmLoad((kVsmCounterWords + age) * 4u);
        if (above + n >= need)
        {
            threshold = age;
            limit = need - above;
            break;
        }
        above += n;
    }
}

// Then a thread per physical page: given up if among them (not needed this frame), its entry emptied and the page
// onto the free list after its kVsmCounterFree pages, counted by kVsmCounterEvicted (the free count stays as the pass
// found it, the same for every group).
AIR_INLINE void VsmEvict(VirtualShadowData d, uint physical, uint threshold, uint limit)
{
    if (physical >= d.poolPages)
    {
        return;
    }
    uint at = d.physicalOffset + physical * 32u;
    uint owner = VsmLoad(at);
    uint lastUsed = VsmLoad(at + 4u);
    if (owner == kVsmNoOwner || lastUsed == d.frame)
    {
        return;
    }
    uint age = min(d.frame - lastUsed, kVsmHistogramWords - 1u);
    bool evict = age > threshold;
    if (age == threshold)
    {
        evict = VsmAtomicAdd(kVsmCounterEvictTaken * 4u, 1u) < limit;
    }
    if (evict)
    {
        VsmStore(d.tableOffset + owner * 8u, 0u);
        VsmStore(d.tableOffset + owner * 8u + 4u, kVsmNoPage);
        uint i = VsmAtomicAdd(kVsmCounterEvicted * 4u, 1u);
        VsmStore(d.freeOffset + (VsmCounter(kVsmCounterFree) + i) * 4u, physical);
        VsmStore(at, kVsmNoOwner);
    }
}

// kVsmModeAllocate, a thread per request: a physical page off the free list, into the render list (none left: the
// page stays missing, coarser levels stand in). The requests are served from the list's end: the entries were
// walked from the finest level up, and coarser pages, which stand in for the finer ones, go first when the pool runs
// short.
AIR_INLINE void VsmAllocate(VirtualShadowData d, uint request)
{
    uint requests = VsmCounter(kVsmCounterRequests);
    if (request >= requests)
    {
        return;
    }
    uint free = VsmFreePages();
    uint rank = requests - 1u - request;
    if (rank >= free)
    {
        VsmAtomicAdd(kVsmCounterOverflow * 4u, 1u);
        return;
    }
    uint physical = VsmLoad(d.freeOffset + (free - 1u - rank) * 4u);
    uint entry = VsmLoad(d.requestsOffset + request * 4u);
    VirtualShadowLevel window = VsmLoadLevel(entry >> kVsmLevelShift);
    VsmStore(d.tableOffset + entry * 8u, VsmTryRender(d, entry, physical | kVsmAllocated));
    VsmStore(d.tableOffset + entry * 8u + 4u, VsmEntryPage(window, entry));
    VsmStore(d.physicalOffset + physical * 32u, entry);
    VsmStore(d.physicalOffset + physical * 32u + 4u, d.frame);
    VsmAtomicAdd(kVsmCounterAllocated * 4u, 1u);
}

// kVsmModeArgs, by one thread first: the free list shortened by what was allocated; `renders`, the render list's
// length so far, and `take`, the dirty pages listed by kVsmModeUpdate the budget leaves room for (the others
// deferred). Then VsmArgsDirty for each taken, and the render list's length renders + take.
AIR_INLINE void VsmArgsBegin(VirtualShadowData d, AIR_OUT(uint) renders, AIR_OUT(uint) take)
{
    uint requests = VsmCounter(kVsmCounterRequests);
    uint free = VsmFreePages();
    VsmSetCounter(kVsmCounterFree, free - min(requests, free));
    uint budget = VsmBudget(d);
    renders = min(VsmCounter(kVsmCounterRenders), budget);
    uint dirty = VsmCounter(kVsmCounterDirty);
    take = min(dirty, budget - renders);
    VsmAtomicAdd(kVsmCounterDeferred * 4u, dirty - take);
}

// The i-th dirty page taken into the render list, after the `renders` listed.
AIR_INLINE void VsmArgsDirty(VirtualShadowData d, uint i, uint renders)
{
    uint entry = VsmLoad(d.requestsOffset + (d.levels * kVsmLevelEntries - 1u - i) * 4u);
    uint at = d.tableOffset + entry * 8u;
    VsmStore(at, VsmLoad(at) | kVsmRenderNow);
    VsmStore(d.renderOffset + (renders + i) * 4u, entry);
    VsmAddToRect(entry);
}

// A caster drawn into a page to render: the pair counted and stored (VsmStorePair), the cutout ones apart.
AIR_INLINE void VsmAppendPair(uint item, uint entry, bool cutout)
{
    uint at = VsmAtomicAdd((cutout ? kVsmCounterCutoutPairs : kVsmCounterPairs) * 4u, 1u);
    VsmStorePair(at, item, entry, cutout);
}

// The pages to render's rectangle in a level (empty: none there) clipped to those a caster's bounds cover.
AIR_INLINE VsmRect VsmCasterRect(VirtualShadowData d, VirtualShadowLevel window, uint level, float2 position,
                                 float2 extent)
{
    uint at = (kVsmCounterRects + level * 4u) * 4u;
    int x0 = int(VsmLoad(at)); // the low corner is the largest value while the rectangle is empty
    int y0 = int(VsmLoad(at + 4u));
    int x1 = int(VsmLoad(at + 8u));
    int y1 = int(VsmLoad(at + 12u));
    if (x0 < 0 || x0 > x1)
    {
        VsmRect none;
        none.x0 = 0;
        none.y0 = 0;
        none.x1 = -1;
        none.y1 = -1;
        return none;
    }
    return VsmClipRect(VsmBoundsRect(d, window, level, position, extent), x0, y0, x1, y1);
}

// VirtualShadowCull.hlsl, a thread per caster at light space `position`, half its bounds' size across the sun
// `extent`: a pair for every page in this frame's render list its bounds cover, a level at a time within the level's
// rectangle of pages to render and in its blocks of pages that hold any (a ground's large triangles cover whole
// windows). A level where that holds more than kVsmMaxVisits pages walks the render list instead.
AIR_INLINE void VsmCullCaster(VirtualShadowData d, uint item, float2 position, float2 extent, bool cutout)
{
    uint wide = 0u; // levels whose rectangle holds more than kVsmMaxVisits pages
    for (uint level = 0u; level < d.levels; ++level)
    {
        VirtualShadowLevel window = VsmLoadLevel(level);
        VsmRect rect = VsmCasterRect(d, window, level, position, extent);
        uint pages = VsmRectPages(rect);
        if (pages == 0u)
        {
            continue; // nothing to render under it in this level
        }
        if (pages > kVsmMaxVisits)
        {
            wide |= 1u << level;
            continue;
        }
        uint blocks = (kVsmCounterBlocks + level * kVsmBlockWordsPerLevel) * 4u;
        int side = int(kVsmBlockPages);
        for (int by = rect.y0 / side; by <= rect.y1 / side; ++by)
        {
            for (int bx = rect.x0 / side; bx <= rect.x1 / side; ++bx)
            {
                uint block = uint(by) * kVsmLevelBlocks + uint(bx);
                if (((VsmLoad(blocks + (block / 32u) * 4u) >> (block & 31u)) & 1u) == 0u)
                {
                    continue;
                }
                VsmRect inner = VsmClipRect(rect, bx * side, by * side, bx * side + side - 1, by * side + side - 1);
                for (int y = inner.y0; y <= inner.y1; ++y)
                {
                    for (int x = inner.x0; x <= inner.x1; ++x)
                    {
                        uint entry = VsmEntry(level, window.originX + x, window.originY + y);
                        if ((VsmLoad(d.tableOffset + entry * 8u) & kVsmRenderNow) != 0u)
                        {
                            VsmAppendPair(item, entry, cutout);
                        }
                    }
                }
            }
        }
    }
    if (wide != 0u)
    {
        VsmAtomicAdd(kVsmCounterWide * 4u, 1u);
        uint renders = VsmCounter(kVsmCounterRenders);
        for (uint i = 0u; i < renders; ++i)
        {
            uint entry = VsmLoad(d.renderOffset + i * 4u);
            uint level = entry >> kVsmLevelShift;
            if (((wide >> level) & 1u) == 0u)
            {
                continue;
            }
            VirtualShadowLevel window = VsmLoadLevel(level);
            int x;
            int y;
            VsmEntryWindowPage(window, entry, x, y);
            if (VsmInRect(VsmCasterRect(d, window, level, position, extent), x, y))
            {
                VsmAppendPair(item, entry, cutout);
            }
        }
    }
}

// kVsmModeDrawArgs: the pairs culled against their room (opaque ones from the start, cutout ones from the end); when
// they overflowed it none of them (the frame's renders are dropped: kVsmCounterPairOverflow). The counts left are the
// draws'.
AIR_INLINE void VsmDrawArgs(uint capacity)
{
    uint pairs = VsmCounter(kVsmCounterPairs);
    uint cutouts = VsmCounter(kVsmCounterCutoutPairs);
    bool overflow = pairs > capacity || cutouts > capacity - pairs;
    VsmSetCounter(kVsmCounterPairOverflow, overflow ? 1u : 0u);
    VsmSetCounter(kVsmCounterPairs, overflow ? 0u : pairs);
    VsmSetCounter(kVsmCounterCutoutPairs, overflow ? 0u : cutouts);
}

// kVsmModeShift, a thread per physical page, in frames the render origin moved (docs/architecture.md §8.29): the
// light space grid and the depths are the world's (VirtualShadowMaps), so every page stays valid; only where the camera
// was when it was rendered follows the GPU's positions (`shift`: the old origin less the new).
AIR_INLINE void VsmShift(VirtualShadowData d, uint physical, float3 shift)
{
    if (physical >= d.poolPages)
    {
        return;
    }
    uint at = d.physicalOffset + physical * 32u + 16u; // VirtualShadowPhysical::rendered
    VsmStore(at, asuint(asfloat(VsmLoad(at)) + shift.x));
    VsmStore(at + 4u, asuint(asfloat(VsmLoad(at + 4u)) + shift.y));
    VsmStore(at + 8u, asuint(asfloat(VsmLoad(at + 8u)) + shift.z));
}

// kVsmModeFinish, a thread per index: the pages rendered (with where the camera was and the cut's error: their
// casters' level of detail; dirty again when the pairs overflowed), the needed bits and, after a frame that compared
// the cut (`changes`), last frame's cluster bits cleared for the next frame; the budget adapted (halved after the
// pairs overflowed, doubled back while they fill less than half of their room).
AIR_INLINE void VsmFinish(VirtualShadowData d, uint i, bool changes, uint capacity)
{
    uint renders = VsmCounter(kVsmCounterRenders);
    bool overflow = VsmCounter(kVsmCounterPairOverflow) != 0u;
    if (i < renders)
    {
        uint entry = VsmLoad(d.renderOffset + i * 4u);
        uint at = d.tableOffset + entry * 8u;
        uint flags = VsmLoad(at);
        flags = overflow ? (flags & ~kVsmRendered) | kVsmDirty : (flags | kVsmRendered) & ~kVsmDirty;
        VsmStore(at, flags);
        if (!overflow)
        {
            uint physical = d.physicalOffset + (flags & kVsmPhysicalMask) * 32u; // VirtualShadowPhysical::rendered
            VsmStore(physical + 16u, asuint(d.anchor.x));
            VsmStore(physical + 20u, asuint(d.anchor.y));
            VsmStore(physical + 24u, asuint(d.anchor.z));
            VsmStore(physical + 28u, asuint(d.casterError));
        }
    }
    if (i < d.levels * kVsmLevelEntries / 32u)
    {
        VsmStore(d.neededOffset + i * 4u, 0u);
    }
    if (changes && i < (d.bloomMask + 1u) / 32u)
    {
        VsmStore(d.bloomPrevOffset + i * 4u, 0u);
    }
    if (i == 0u)
    {
        uint budget = VsmCounter(kVsmCounterBudget);
        if (overflow)
        {
            budget = max(budget / 2u, 16u);
        }
        else if ((VsmCounter(kVsmCounterPairs) + VsmCounter(kVsmCounterCutoutPairs)) * 2u < capacity)
        {
            budget = min(budget * 2u, d.budget);
        }
        VsmSetCounter(kVsmCounterBudget, budget);
        uint rendered = overflow ? 0u : renders;
        uint low = VsmCounter(kVsmCounterRenderedLow);
        VsmSetCounter(kVsmCounterRenderedLow, low + rendered);
        VsmSetCounter(kVsmCounterRenderedHigh, VsmCounter(kVsmCounterRenderedHigh) + (low + rendered < low ? 1u : 0u));
    }
}

#endif
