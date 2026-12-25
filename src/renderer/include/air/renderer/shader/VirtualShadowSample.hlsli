// The sun's virtual shadow maps at a rasterized first surface (TraceConstants::virtualShadows, VirtualShadowMaps,
// docs/architecture.md §8.32): the soft shadows of the cascades (RasterShadows.hlsli: a blocker search, then a
// percentage-closer filter over the penumbra the sun's disc casts from the blockers found, PCSS), each step at the
// level of the clipmap whose texels suit it: the search at the level whose texels make it kVsmKernelTexels wide at
// most, the filter at the finest level from the receiver's footprint's whose texels make the penumbra that wide.
// A step reads a block of up to 2 x 2 pages around the receiver, as far as any kernel reaches (VsmLookupRect,
// within what it marked: kVsmMarkTexels); where one of them is not readable (VsmEntryReads: the pool is full, the
// frame's budget left it for later, it is dirty) the next coarser level stands in, and with none the sun's rays
// decide (kSunShadowUncovered).
// Sharp edges go to rays across the sun's disc as with the cascades (kSunShadowEdge). Needs RasterShadows.hlsli
// (VogelDisc, InterleavedGradientNoise, gPointClamp).
#ifndef AIR_PT_VIRTUAL_SHADOW_SAMPLE_HLSLI
#define AIR_PT_VIRTUAL_SHADOW_SAMPLE_HLSLI

#include "air/renderer/shader/VirtualShadowPages.hlsli"

VirtualShadowData VsmLookupData(uint buffer, uint offset)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[buffer];
    return data.Load<VirtualShadowData>(offset);
}

VirtualShadowLevel VsmLookupLevel(uint buffer, uint offset, uint level)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[buffer];
    return data.Load<VirtualShadowLevel>(offset + kVsmDataBytes + level * 16u);
}

// A receiver at a level (VsmLookupPlace): its place in texels of the level's window, and its depth.
struct VsmLookup
{
    float2 texel;
    float depth;
    float size; // the level's texel, metres
};

VsmLookup VsmLookupAt(VirtualShadowData d, VirtualShadowLevel window, uint level, float3 p, float3 n)
{
    VsmLookup l;
    l.size = VsmTexel(d.right.w, level);
    float3 place = VsmLookupPlace(d, window, l.size, p, n);
    l.texel = place.xy;
    l.depth = place.z;
    return l;
}

// The up to 2 x 2 pages a kernel reads (VsmLookupRect; each readable, else the block is not there), their tiles in
// the atlas, and how far their casters may lie from the surfaces they shade: the cut's error when each was rendered,
// per metre from where the camera was then.
struct VsmBlock
{
    int2 page; // the window's page of tile0
    float2 tile0;
    float2 tile1; // x + 1
    float2 tile2; // y + 1
    float2 tile3;
    float error; // metres
};

// The block's caster error from a page's VirtualShadowPhysical::rendered.
float VsmPageError(float4 rendered, float3 p)
{
    return rendered.w * length(p - rendered.xyz);
}

bool VsmLoadBlock(VirtualShadowData d, ByteAddressBuffer state, VirtualShadowLevel window, uint level, float2 texel,
                  float3 p, out VsmBlock block)
{
    block = (VsmBlock)0;
    VsmRect rect;
    if (!VsmLookupRect(texel.x, texel.y, rect))
    {
        return false;
    }
    block.page = int2(rect.x0, rect.y0);
    // The four entries are loaded before any is tested (tested in turn, each load waited on the test before it), then
    // each page's render position and cut error in one load.
    int x0 = window.originX + rect.x0;
    int x1 = window.originX + rect.x1;
    int y0 = window.originY + rect.y0;
    int y1 = window.originY + rect.y1;
    uint2 e0 = state.Load2(d.tableOffset + VsmEntry(level, x0, y0) * 8u);
    uint2 e1 = state.Load2(d.tableOffset + VsmEntry(level, x1, y0) * 8u);
    uint2 e2 = state.Load2(d.tableOffset + VsmEntry(level, x0, y1) * 8u);
    uint2 e3 = state.Load2(d.tableOffset + VsmEntry(level, x1, y1) * 8u);
    bool reads = VsmEntryReads(e0.x, e0.y, x0, y0);
    reads = reads && VsmEntryReads(e1.x, e1.y, x1, y0);
    reads = reads && VsmEntryReads(e2.x, e2.y, x0, y1);
    reads = reads && VsmEntryReads(e3.x, e3.y, x1, y1);
    if (!reads)
    {
        return false;
    }
    uint4 physical = uint4(e0.x, e1.x, e2.x, e3.x) & kVsmPhysicalMask;
    uint4 at = d.physicalOffset + physical * 32u + 16u; // VirtualShadowPhysical::rendered
    float4 r0 = asfloat(state.Load4(at.x));
    float4 r1 = asfloat(state.Load4(at.y));
    float4 r2 = asfloat(state.Load4(at.z));
    float4 r3 = asfloat(state.Load4(at.w));
    block.error = max(max(VsmPageError(r0, p), VsmPageError(r1, p)), max(VsmPageError(r2, p), VsmPageError(r3, p)));
    block.tile0 = float2(VsmTileX(physical.x), VsmTileY(physical.x));
    block.tile1 = float2(VsmTileX(physical.y), VsmTileY(physical.y));
    block.tile2 = float2(VsmTileX(physical.z), VsmTileY(physical.z));
    block.tile3 = float2(VsmTileX(physical.w), VsmTileY(physical.w));
    return true;
}

// The tile holding a window texel position of the block, and the position in it (the page starts a texel in).
float2 VsmTileTexel(VsmBlock block, float2 texel, out float2 tile)
{
    float2 page = floor(texel / float(kVsmPageTexels));
    int2 k = clamp(int2(page) - block.page, 0, 1);
    tile = k.y == 0 ? (k.x == 0 ? block.tile0 : block.tile1) : (k.x == 0 ? block.tile2 : block.tile3);
    return texel - page * float(kVsmPageTexels) + 1.0f;
}

// The depths of the 2 x 2 texels around a position (w: (0, 0), z: (1, 0), x: (0, 1), y: (1, 1)), and its place
// between them.
float4 VsmGather(Texture2D<float> atlas, VirtualShadowData d, VsmBlock block, float2 texel, out float2 f)
{
    float2 tile;
    float2 st = VsmTileTexel(block, texel, tile) - 0.5f;
    float2 corner = floor(st);
    f = st - corner;
    return atlas.GatherRed(gPointClamp, (tile + corner + 1.0f) * float2(d.atlasTexelX, d.atlasTexelY));
}

float VsmPoint(Texture2D<float> atlas, VsmBlock block, float2 texel)
{
    float2 tile;
    float2 at = VsmTileTexel(block, texel, tile);
    return atlas.Load(int3(int2(tile + floor(at)), 0));
}

// The receiver's plane in light space: how much its depth grows per texel of a level (`size` metres) along the
// window's x and y, from its geometric normal. A kernel's taps compare the texels against the plane where they lie,
// not against the receiver's own depth: the search, at a coarser level than the filter, found the surface itself
// towards the sun as blockers, and the filter's taps beyond a texel and a half towards the sun shadowed it (stripes
// on ground near the camera at a low sun). Steeper than kVsmMaxSlope (lit at a grazing angle) it is clamped there.
static const float kVsmMaxSlope = 8.0f;

float2 VsmDepthSlope(VirtualShadowData d, float3 n, float size)
{
    float3 l = float3(dot(n, d.right.xyz), dot(n, d.up.xyz), dot(n, d.toSun.xyz));
    float2 slope = -l.xy / max(l.z, 1e-4f);
    float steep = length(slope);
    return (steep > kVsmMaxSlope ? slope * (kVsmMaxSlope / steep) : slope) * (size * d.up.w);
}

// The plane's depth at the four texels around a position (VsmGather's order) less the receiver's: `corner` is the
// (0, 0) texel's centre relative to the receiver, in texels.
float4 VsmPlane(float2 slope, float2 corner)
{
    float base = dot(slope, corner);
    return float4(base + slope.y, base + slope.x + slope.y, base + slope.x, base);
}

// How lit a receiver at depth `receiver` is at `offset` texels from it: the four texels around the position
// compared with its plane there and weighted bilinearly (ShadowTap's comparison).
float VsmTap(Texture2D<float> atlas, VirtualShadowData d, VsmBlock block, float2 texel, float2 offset, float receiver,
             float2 slope)
{
    float2 f;
    float4 depths = VsmGather(atlas, d, block, texel + offset, f);
    float4 lit = select(depths > receiver + VsmPlane(slope, offset - f), 0.0f, 1.0f);
    return lerp(lerp(lit.w, lit.z, f.x), lerp(lit.x, lit.y, f.x), f.y);
}

// How much of the sun's disc point p (geometric normal n, at `viewDepth` along the camera's forward axis) sees, or
// where rays should tell: kSunShadowUncovered (no level has its pages) or kSunShadowEdge (a sharp shadow's edge).
float VirtualShadowVisibility(uint buffer, uint offset, float3 p, float3 n, float viewDepth, uint2 pixel, uint frame)
{
    VirtualShadowData d = VsmLookupData(buffer, offset);
    ByteAddressBuffer state = ResourceDescriptorHeap[d.state];
    Texture2D<float> atlas = ResourceDescriptorHeap[d.atlas];
    uint fine = VsmFootprintLevel(viewDepth * d.anchor.w, d.right.w, d.cameraRight.w, d.levels);
    float fineTexel = VsmTexel(d.right.w, fine);
    // How far apart the camera's cut (the receivers) and the casters' cut may lie here, besides the pages' own.
    float receiverError = d.casterError * length(p - d.anchor.xyz);
    float angle = InterleavedGradientNoise(pixel, frame) * 6.28318531f;

    // The blockers: at the search's level, or the next coarser one with its pages.
    uint level = max(d.searchLevel, fine);
    VsmBlock block = (VsmBlock)0;
    VsmLookup at = (VsmLookup)0;
    bool found = false;
    for (; level < d.levels; ++level)
    {
        VirtualShadowLevel window = VsmLookupLevel(buffer, offset, level);
        at = VsmLookupAt(d, window, level, p, n);
        if (VsmLoadBlock(d, state, window, level, at.texel, p, block))
        {
            found = true;
            break;
        }
    }
    if (!found)
    {
        return kSunShadowUncovered;
    }
    float searchTexels = clamp(d.searchRadius / at.size, 1.0f, kVsmKernelTexels);
    // Depth grows towards the sun: a blocker lies deeper than the receiver, and than the bias of a texel and a
    // half plus how far casters and receivers may lie apart.
    float receiver = at.depth + (1.5f * at.size + max(block.error, receiverError)) * d.up.w;
    // The four texels around the point (a thin shadow the sparse disc misses must not read as lit), then a disc;
    // a blocker lies above the receiver's plane, and the penumbra follows its depth.
    float2 slope = VsmDepthSlope(d, n, at.size);
    float2 f;
    float4 around = VsmGather(atlas, d, block, at.texel, f);
    float4 aroundBlocks = select(around > receiver + VsmPlane(slope, -f), 1.0f, 0.0f);
    float blockerSum = dot(around, aroundBlocks);
    float blockerCount = dot(aroundBlocks, 1.0f);
    [unroll]
    for (uint i = 0u; i < 16u; ++i)
    {
        float2 tap = at.texel + VogelDisc(i, 16u, angle) * searchTexels;
        float depth = VsmPoint(atlas, block, tap);
        if (depth > receiver + dot(slope, floor(tap) + 0.5f - at.texel))
        {
            blockerSum += depth;
            blockerCount += 1.0f;
        }
    }
    if (blockerCount == 0.0f)
    {
        return 1.0f;
    }
    float penumbra = d.sunTanRadius * (blockerSum / blockerCount - at.depth) / d.up.w; // metres

    // The filter: at the finest level from the footprint's whose texels make the penumbra at most
    // kVsmKernelTexels wide and whose pages are rendered, else at the search's (a wider penumbra clamped to it).
    uint filterLevel = clamp(VsmKernelLevel(penumbra, d.right.w, d.levels), fine, level);
    for (; filterLevel < level; ++filterLevel)
    {
        VirtualShadowLevel window = VsmLookupLevel(buffer, offset, filterLevel);
        VsmLookup candidate = VsmLookupAt(d, window, filterLevel, p, n);
        VsmBlock pages;
        if (VsmLoadBlock(d, state, window, filterLevel, candidate.texel, p, pages))
        {
            at = candidate;
            block = pages;
            break;
        }
    }
    float penumbraTexels = clamp(penumbra / at.size, 0.5f, kVsmKernelTexels);
    receiver = at.depth + (1.5f * at.size + max(block.error, receiverError)) * d.up.w;
    slope = VsmDepthSlope(d, n, at.size);
    float lit = 0.0f;
    [unroll]
    for (uint j = 0u; j < 24u; ++j)
    {
        lit += VsmTap(atlas, d, block, at.texel, VogelDisc(j, 24u, angle + 1.5f) * penumbraTexels, receiver, slope);
    }
    lit /= 24.0f;
    // A sharp edge: rays across the sun's disc find where it lies (the kernel's SunDiscVisibility).
    if (d.traceEdges != 0u && penumbra < kTracedPenumbraTexels * fineTexel && lit > 0.0f && lit < 1.0f)
    {
        return kSunShadowEdge;
    }
    return lit;
}

// raytracing.debugView kDebugVirtualShadows at a first surface: its footprint's level (blue the finest, through
// cyan, green and yellow to red 8 levels coarser), its page's edges dark, the page bright where it was rendered
// this frame and magenta where it is missing (not rendered, dirty, or outside the level's window).
float3 VirtualShadowDebugColor(uint buffer, uint offset, float3 p, float viewDepth)
{
    VirtualShadowData d = VsmLookupData(buffer, offset);
    ByteAddressBuffer state = ResourceDescriptorHeap[d.state];
    float footprint = viewDepth * d.anchor.w;
    uint level = VsmFootprintLevel(footprint, d.right.w, d.cameraRight.w, d.levels);
    VirtualShadowLevel window = VsmLookupLevel(buffer, offset, level);
    VsmLookup at = VsmLookupAt(d, window, level, p, float3(0.0f, 0.0f, 0.0f));
    float t = saturate(float(level + 1u) / 9.0f);
    float3 color =
        saturate(float3(1.5f - abs(4.0f * t - 3.0f), 1.5f - abs(4.0f * t - 2.0f), 1.5f - abs(4.0f * t - 1.0f)));
    float2 page = floor(at.texel / float(kVsmPageTexels));
    if (any(page < 0.0f) || any(page >= float(kVsmLevelPages)))
    {
        return float3(1.0f, 0.0f, 1.0f);
    }
    int px = window.originX + int(page.x);
    int py = window.originY + int(page.y);
    uint2 e = state.Load2(d.tableOffset + VsmEntry(level, px, py) * 8u);
    if (!VsmEntryReads(e.x, e.y, px, py))
    {
        return float3(1.0f, 0.0f, 1.0f);
    }
    if ((e.x & kVsmRenderNow) != 0u)
    {
        color = lerp(color, float3(1.0f, 1.0f, 1.0f), 0.6f);
    }
    float2 local = at.texel - page * float(kVsmPageTexels);
    float edge = min(min(local.x, local.y), min(float(kVsmPageTexels) - local.x, float(kVsmPageTexels) - local.y));
    return edge < max(footprint / at.size, 1.0f) ? color * 0.25f : color;
}

#endif
