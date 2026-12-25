// The virtual shadow maps' page arithmetic (VirtualShadowShared.h, docs/architecture.md §8.32), shared by the GPU's
// passes (VirtualShadowCache.hlsli), the trace's lookups (VirtualShadowSample.hlsli) and the CPU model of the cache
// (VirtualShadowModel), so that the pages a receiver marks are those its lookup reads.
#ifndef AIR_PT_VIRTUAL_SHADOW_PAGES_HLSLI
#define AIR_PT_VIRTUAL_SHADOW_PAGES_HLSLI

#include "air/renderer/shader/VirtualShadowShared.h"

#ifdef __cplusplus
namespace air::pt::gpu
{
#endif

// Level `level`'s texel, metres.
AIR_INLINE float VsmTexel(float finest, uint level)
{
    return finest * float(1u << level);
}

// The level whose texels are at most a receiver's footprint (metres: what its pixel covers), shifted by `bias`
// (log2 of the texels per footprint: positive is coarser).
AIR_INLINE uint VsmFootprintLevel(float footprint, float finest, float bias, uint levels)
{
    float level = floor(log2(max(footprint / finest, 1e-6f)) + bias);
    return uint(clamp(level, 0.0f, float(levels - 1u)));
}

// The finest level whose texels make a kernel of `radius` metres at most kVsmKernelTexels texels wide (radius).
AIR_INLINE uint VsmKernelLevel(float radius, float finest, uint levels)
{
    float level = ceil(log2(max(radius / (kVsmKernelTexels * finest), 1e-6f)));
    return uint(clamp(level, 0.0f, float(levels - 1u)));
}

// The levels a receiver's lookup may read: from its footprint's (sharp shadows, the filter of narrow penumbrae)
// to the blocker search's (and one coarser than its footprint's at least: the trace's footprint, from the hit
// rather than the depth, may round to it).
AIR_INLINE uint VsmCoarsestLevel(uint fine, uint searchLevel, uint levels)
{
    return min(max(searchLevel, fine + 1u), levels - 1u);
}

// The table entry of the page at absolute page coordinates (x, y) of a level's grid.
AIR_INLINE uint VsmEntry(uint level, int x, int y)
{
    return (level << kVsmLevelShift) | ((uint(y) & (kVsmLevelPages - 1u)) * kVsmLevelPages) |
           (uint(x) & (kVsmLevelPages - 1u));
}

// The absolute page coordinate a table column (or row) holds in a window that starts at `origin`.
AIR_INLINE int VsmWindowPage(int origin, uint column)
{
    return origin + int((column - uint(origin)) & (kVsmLevelPages - 1u));
}

// The window's page (from its corner) entry `entry` of a level holds this frame.
AIR_INLINE void VsmEntryWindowPage(VirtualShadowLevel window, uint entry, AIR_OUT(int) x, AIR_OUT(int) y)
{
    uint slot = entry & (kVsmLevelEntries - 1u);
    x = VsmWindowPage(window.originX, slot % kVsmLevelPages) - window.originX;
    y = VsmWindowPage(window.originY, slot / kVsmLevelPages) - window.originY;
}

// A rectangle of a level's window's pages, (x0, y0) to (x1, y1) inclusive (empty: x1 < x0 or y1 < y0).
struct VsmRect
{
    int x0;
    int y0;
    int x1;
    int y1;
};

AIR_INLINE uint VsmRectPages(VsmRect r)
{
    return r.x1 < r.x0 || r.y1 < r.y0 ? 0u : uint(r.x1 - r.x0 + 1) * uint(r.y1 - r.y0 + 1);
}

AIR_INLINE bool VsmInRect(VsmRect r, int x, int y)
{
    return x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1;
}

AIR_INLINE VsmRect VsmClipRect(VsmRect r, int x0, int y0, int x1, int y1)
{
    VsmRect c;
    c.x0 = max(r.x0, x0);
    c.y0 = max(r.y0, y0);
    c.x1 = min(r.x1, x1);
    c.y1 = min(r.y1, y1);
    return c;
}

// The window's page holding a window texel position (unclipped).
AIR_INLINE int VsmPageOf(float texel)
{
    return int(floor(texel / float(kVsmPageTexels)));
}

// A point's light space position across the sun (VirtualShadowData::right, up), metres from the anchor.
AIR_INLINE float2 VsmLightPosition(VirtualShadowData d, float3 p)
{
    float3 r = p - float3(d.anchor.x, d.anchor.y, d.anchor.z);
    return float2(dot(r, float3(d.right.x, d.right.y, d.right.z)), dot(r, float3(d.up.x, d.up.y, d.up.z)));
}

// The window's pages of a level that bounds at light space `position`, `extent` metres from their centre across the
// sun, cover, grown by the tiles' ring of their neighbours' texels (unclipped).
AIR_INLINE VsmRect VsmBoundsRect(VirtualShadowData d, VirtualShadowLevel window, uint level, float2 position,
                                 float2 extent)
{
    float size = VsmTexel(d.right.w, level);
    float tx = (position.x + window.anchorX) / size;
    float ty = (position.y + window.anchorY) / size;
    float rx = extent.x / size + 1.0f;
    float ry = extent.y / size + 1.0f;
    VsmRect r;
    r.x0 = VsmPageOf(tx - rx);
    r.y0 = VsmPageOf(ty - ry);
    r.x1 = VsmPageOf(tx + rx);
    r.y1 = VsmPageOf(ty + ry);
    return r;
}

// A page table entry's second word: its page's absolute coordinates, 16 bits each (they wrap: the window moves
// far less than 32768 pages between two frames).
AIR_INLINE uint VsmPackPage(int x, int y)
{
    return (uint(x) & 0xFFFFu) | (uint(y) << 16u);
}

// The page entry `entry` holds in its level's window this frame (the second word it must have).
AIR_INLINE uint VsmEntryPage(VirtualShadowLevel window, uint entry)
{
    uint slot = entry & (kVsmLevelEntries - 1u);
    return VsmPackPage(VsmWindowPage(window.originX, slot % kVsmLevelPages),
                       VsmWindowPage(window.originY, slot / kVsmLevelPages));
}

// A physical page's tile: its first texel in the atlas.
AIR_INLINE uint VsmTileX(uint physical)
{
    return (physical % kVsmTilesPerRow) * kVsmTileTexels;
}
AIR_INLINE uint VsmTileY(uint physical)
{
    return (physical / kVsmTilesPerRow) * kVsmTileTexels;
}

// Whether a caster's change by `error` metres shows in a level whose texels are `texel` metres.
AIR_INLINE bool VsmChangeShows(float error, float texel, float tolerance)
{
    return error >= tolerance * texel;
}

// A page table entry's flags the lookup reads: rendered and not dirty. A dirty page the budget left for a later
// frame shows casters that changed by more than the tolerance: the next coarser level stands in.
AIR_INLINE bool VsmReadable(uint flags)
{
    return (flags & (kVsmRendered | kVsmDirty)) == kVsmRendered;
}

// Whether a page table entry (its two words) holds the page at absolute page coordinates (px, py) where a lookup
// reads it.
AIR_INLINE bool VsmEntryReads(uint flags, uint page, int px, int py)
{
    return VsmReadable(flags) && page == VsmPackPage(px, py);
}

// A receiver at a level as its lookup reads it: the point off the surface along its geometric normal by a texel and
// a half (against acne where the surface tilts away from the sun), in texels of the level's window (x, y), and its
// light space depth (z). `size`: the level's texel, metres.
AIR_INLINE float3 VsmLookupPlace(VirtualShadowData d, VirtualShadowLevel window, float size, float3 p, float3 n)
{
    float3 r = p + n * (1.5f * size) - float3(d.anchor.x, d.anchor.y, d.anchor.z);
    return float3((dot(r, float3(d.right.x, d.right.y, d.right.z)) + window.anchorX) / size,
                  (dot(r, float3(d.up.x, d.up.y, d.up.z)) + window.anchorY) / size,
                  d.toSun.w + dot(r, float3(d.toSun.x, d.toSun.y, d.toSun.z)) * d.up.w);
}

// The texels around a receiver a lookup's kernels and their bilinear taps reach in a level (within what it marked:
// kVsmMarkTexels).
AIR_CONST float kVsmBlockTexels = kVsmKernelTexels + 1.0f;

// The pages a lookup at window texel position (tx, ty) reads: up to 2 x 2 (its kernels are narrower than a page);
// false where they leave the window.
AIR_INLINE bool VsmLookupRect(float tx, float ty, AIR_OUT(VsmRect) rect)
{
    rect.x0 = VsmPageOf(tx - kVsmBlockTexels);
    rect.y0 = VsmPageOf(ty - kVsmBlockTexels);
    rect.x1 = VsmPageOf(tx + kVsmBlockTexels);
    rect.y1 = VsmPageOf(ty + kVsmBlockTexels);
    return rect.x0 >= 0 && rect.y0 >= 0 && rect.x1 < int(kVsmLevelPages) && rect.y1 < int(kVsmLevelPages);
}

#ifdef __cplusplus
} // namespace air::pt::gpu
#endif

#endif
