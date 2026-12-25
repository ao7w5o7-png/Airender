// Particles.Plain and Particles.Rich (ParticleDrawShared.h): a group per tile with something to draw, a thread per pixel.
// It looks through the tile's splats that are not soft, front to back up to its surfaces (ParticleBlend.hlsli), with what
// the four nodes around it noted of the soft ones at the depths it comes to: smoke is seen from fewer places than there
// are pixels, what stands in it is as sharp as ever. The including shader defines STAGE, whose tiles it takes, and
// LOOK_AT, the looks it knows (ParticleLooks.hlsli).
#include "ParticleTiles.hlsli"

SamplerState gLinearClamp : register(s0);
SamplerState gLinearWrap : register(s2);

static ParticleDrawFrame d;
static const float gSpacing = 1.0f; // pixels between the places the splats are looked at from

#include "ParticleBlend.hlsli"
#include "ParticleLooks.hlsli"

// What lies behind a pixel: a surface, or at an edge the nearer and the farther one.
struct Behind
{
    float2 depth;
    float2 share; // how much of the pixel each fills
    uint count;
};

// The guides' samples around a pixel lie on this or that side of an edge from one frame to the next: a single frame's
// would give it steps that flicker. What the nearer surface fills is therefore gathered over the frames (`edges`),
// every sample weighing by how near to the pixel's middle it lies, and followed as that surface moves.
Behind SurfacesBehind(uint2 pixel)
{
    Texture2D<float> viewDepth = ResourceDescriptorHeap[g.viewDepth];
    float2 guides = float2(d.depthWidth, d.depthHeight);
    float2 scale = guides / float2(d.width, d.height);
    int2 last = int2(guides) - 1;
    float2 place = (float2(pixel) + 0.5f) * scale - d.jitter - 0.5f;
    int2 corner = int2(round(place)) - 1;
    float depths[9];
    float nearest = 1e38f;
    float farthest = 0.0f;
    int2 at = corner; // the nearest one's
    float between = 0.0f;
    [unroll] for (uint i = 0u; i < 9u; ++i)
    {
        int2 sampled = clamp(corner + int2(i % 3u, i / 3u), int2(0, 0), last);
        float depth = viewDepth[sampled];
        depths[i] = depth;
        at = depth < nearest ? sampled : at;
        nearest = min(nearest, depth);
        farthest = max(farthest, depth);
        float2 tent = saturate(1.0f - abs(float2(corner + int2(i % 3u, i / 3u)) - place));
        between += tent.x * tent.y * depth;
    }
    Behind b;
    if (farthest <= 1.02f * nearest)
    {
        b.depth = float2(between, between);
        b.share = float2(1.0f, 0.0f);
        b.count = 1u;
        return b;
    }

    float split = sqrt(nearest) * sqrt(farthest);
    float2 sums = float2(0.0f, 0.0f); // of each one's weights,
    float2 mean = float2(0.0f, 0.0f); // and depths
    float now = 0.0f;                 // what the nearer one fills by this frame's samples: evenly between them,
    float sharp = 0.0f;               // and by those close to the pixel's middle,
    float seen = 0.0f;                // and how many these are
    [unroll] for (uint k = 0u; k < 9u; ++k)
    {
        float2 off = float2(corner + int2(k % 3u, k / 3u)) - place;
        float r2 = dot(off, off);
        float2 which = depths[k] < split ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f);
        float weight = exp(-r2);
        sums += which * weight;
        mean += which * (weight * min(depths[k], 1e30f));
        float2 tent = saturate(1.0f - abs(off));
        now += which.x * tent.x * tent.y;
        off /= scale;
        float close = exp(-2.0f * dot(off, off));
        sharp += which.x * close;
        seen += close;
    }
    b.depth = mean / max(sums, 1e-6f);
    b.count = 2u;

    float share = now;
    float held = 0.5f; // how many samples are in it
    if (g.edgesBefore != kInvalidIndex)
    {
        float2 from = float2(pixel);
        if (g.motion != kInvalidIndex)
        {
            Texture2D<float2> motion = ResourceDescriptorHeap[g.motion];
            from += motion[at] / scale;
        }
        Texture2D<float2> before = ResourceDescriptorHeap[g.edgesBefore];
        int2 low = int2(floor(from));
        float2 part = from - float2(low);
        float2 kept = float2(0.0f, 0.0f);
        float found = 0.0f;
        [unroll] for (uint n = 0u; n < 4u; ++n)
        {
            int2 texel = low + int2(n & 1u, n >> 1u);
            if (all(texel >= 0) && all(texel < int2(d.width, d.height)))
            {
                float2 its = before[texel];
                float weight = ((n & 1u) != 0u ? part.x : 1.0f - part.x) * ((n >> 1u) != 0u ? part.y : 1.0f - part.y);
                weight = its.x > 0.0f ? weight : 0.0f;
                kept += weight * its;
                found += weight;
            }
        }
        if (found > 0.25f)
        {
            share = saturate((kept.x / found * 255.0f - 1.0f) / 254.0f);
            held = kept.y / found * d.edgeSamples;
            if ((d.flags & kDrawKept) == 0u)
            {
                held = min(held + seen, d.edgeSamples);
                share = lerp(share, sharp / max(seen, 1e-6f), seen / max(held, 1e-6f));
            }
        }
    }
    RWTexture2D<float2> edges = ResourceDescriptorHeap[g.edges];
    edges[pixel] = float2((1.0f + 254.0f * share) / 255.0f, held / d.edgeSamples);
    b.share = float2(share, 1.0f - share);
    return b;
}

// What a pixel sees of the soft splats, from the nodes around it.
struct SoftView
{
    bool any;
    float first;    // where they begin,
    float last;     // and end
    float4 whole;   // the light and what is let through behind all of them
    uint depths[5]; // SortedTile::depths
    uint count;     // of them
    float2 place;   // the pixel's in its tile (0..1)
    uint notes;     // where in `notes` those at the depths begin,
    uint cells;     // of its side between the nodes that wrote them
    uint slab;      // the depths last looked between,
    float from;     // where they are,
    float to;
    float4 before;  // and the light and what is let through at the one
    float4 after;   // and at the other
};

// What the nodes around a place in its tile noted: so many `cells` to its side between them, `each` so many notes, the
// first node's at `first`.
float4 NotedAround(float2 place, uint cells, uint first, uint each)
{
    StructuredBuffer<uint2> notes = ResourceDescriptorHeap[g.notes];
    float2 q = place * float(cells);
    uint2 cell = min(uint2(q), cells - 1u);
    q -= float2(cell);
    uint at = first + (cell.y * (cells + 1u) + cell.x) * each;
    uint below = at + (cells + 1u) * each;
    return lerp(lerp(UnpackHalf4(notes[at]), UnpackHalf4(notes[at + each]), q.x),
                lerp(UnpackHalf4(notes[below]), UnpackHalf4(notes[below + each]), q.x), q.y);
}

// What they noted at one of the depths, or (`note` is their count) behind all of them. No more at a depth than behind all:
// the nodes that note the depths may lie wider apart (DepthCells), and smoke that only they see would end behind the last.
float4 Noted(SoftView v, uint note)
{
    float4 its = v.whole;
    if (note < v.count)
    {
        its = NotedAround(v.place, v.cells, v.notes + note, v.count);
        its = float4(min(its.rgb, v.whole.rgb), max(its.a, v.whole.a));
    }
    return its;
}

// The light the soft splats send from in front of a depth (rgb), and the share of that behind it they let through (a).
float4 SoftBefore(inout SoftView v, float depth)
{
    if (!v.any || depth <= v.first)
    {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    // Between which of the depths it is.
    float mark = MarkOf(depth);
    uint slab = 0u;
    float below = 0.0f;
    float above = float(kNoDepth);
    [unroll] for (uint k = 0u; k < kNodeDepths; ++k)
    {
        float its = float((v.depths[k >> 1u] >> (16u * (k & 1u))) & 0xFFFFu);
        if (its <= mark)
        {
            ++slab;
            below = its;
        }
        else
        {
            above = min(above, its);
        }
    }
    if (depth >= v.last)
    {
        slab = kNodeDepths + 1u;
    }
    if (slab != v.slab)
    {
        v.slab = slab;
        v.from = slab > 0u ? DepthOf(below) : v.first;
        v.to = slab < v.count ? DepthOf(above) : v.last;
        v.after = Noted(v, slab);
        v.before = slab == 0u ? float4(0.0f, 0.0f, 0.0f, 1.0f) : slab > v.count ? v.after : Noted(v, slab - 1u);
    }
    if (slab > v.count)
    {
        return v.after;
    }
    // Evenly filled in between.
    float along = saturate((depth - v.from) / max(v.to - v.from, 1e-6f));
    float ratio = clamp(v.after.a / max(v.before.a, 1e-6f), 1e-6f, 1.0f);
    float through = pow(ratio, along);
    float part = ratio > 0.999f ? along : (1.0f - through) / (1.0f - ratio);
    return float4(lerp(v.before.rgb, v.after.rgb, part), v.before.a * through);
}

// How far a pixel has come through both kinds.
struct Walk
{
    ParticleBlend fine; // the splats it goes through itself
    float ends;         // where the last of them it is in ends
    float4 smoke;       // the soft ones up to there
    float3 light;       // of both
};

// On to a depth; on the way past the end of those it is in, as the smoke behind them does not dim them.
void WalkTo(inout Walk w, inout SoftView view, float depth)
{
    for (uint leg = 0u; leg < 2u; ++leg)
    {
        float stop = leg == 0u ? min(depth, w.ends) : depth;
        if (stop > w.fine.depth)
        {
            float3 had = w.fine.light;
            float open = w.fine.transmittance;
            ParticleBlendTo(w.fine, stop);
            float4 smoke = SoftBefore(view, stop);
            w.light += (w.fine.light - had) * sqrt(w.smoke.a * smoke.a) +
                       max(smoke.rgb - w.smoke.rgb, 0.0f) * (0.5f * (open + w.fine.transmittance));
            w.smoke = smoke;
        }
    }
}

[numthreads(256, 1, 1)]
void Main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    d = LoadDrawFrame();
    uint number;
    if (!TileOfStage(d, STAGE, group, number))
    {
        return;
    }
    StructuredBuffer<uint> occupied = ResourceDescriptorHeap[g.occupied];
    uint at = occupied[number];
    // (Neighbours in the group's order lie next to each other: 8 x 4 pixels, then the next.)
    uint2 local = uint2((thread & 7u) + ((thread >> 5u) & 1u) * 8u, ((thread >> 3u) & 3u) + (thread >> 6u) * 4u);
    uint2 pixel = uint2(at % d.tilesX[0], at / d.tilesX[0]) * kSplatTile + local;
    if (pixel.x >= d.width || pixel.y >= d.height)
    {
        return;
    }
    StructuredBuffer<SortedTile> sortedTiles = ResourceDescriptorHeap[g.sortedTiles];
    SortedTile t = sortedTiles[number];
    float2 middle = float2(pixel) + 0.5f;
    TileWalk splatsAhead = WalkTile(t.fine, (local.y / kSplatBlock) * kSplatBlocks + local.x / kSplatBlock, false);
    uint i;
    bool ahead = NextNear(splatsAhead, middle, i);
    Behind behind = SurfacesBehind(pixel);

    SoftView view = (SoftView)0;
    view.any = t.soft != kNoChunk;
    view.first = t.first;
    view.last = t.last;
    view.depths = t.depths;
    view.count = t.depthCount;
    view.place = (float2(local) + 0.5f) / float(kSplatTile);
    view.notes = DepthNotesOf(d, number);
    view.cells = t.depthCells;
    view.slab = ~0u;
    if (view.any)
    {
        view.whole = NotedAround(view.place, t.cells, number * kNodes, 1u);
    }

    Walk walk;
    walk.fine = ParticleBlendBegin();
    walk.ends = 0.0f;
    walk.smoke = float4(0.0f, 0.0f, 0.0f, 1.0f);
    walk.light = float3(0.0f, 0.0f, 0.0f);
    float3 light = float3(0.0f, 0.0f, 0.0f); // of the surfaces' shares passed so far
    float left = 0.0f;
    uint passed = 0u;
    uint looked = 0u;
    StructuredBuffer<ParticleSplat> splats = ResourceDescriptorHeap[g.splats];
    for (uint step = 0u; step < kWalkMost && ahead && passed < behind.count &&
                         walk.fine.transmittance * walk.smoke.a > kOpaque;
         ++step, ahead = NextNear(splatsAhead, middle, i))
    {
        ParticleSplat s = splats[i];
        SplatPixel p = LOOK_AT(s, middle - s.centre);
        ++looked;
        if (p.tau <= 0.0f)
        {
            continue;
        }
        while (passed < behind.count && behind.depth[passed] <= s.front)
        {
            WalkTo(walk, view, behind.depth[passed]);
            light += walk.light * behind.share[passed];
            left += walk.fine.transmittance * walk.smoke.a * behind.share[passed];
            ++passed;
        }
        WalkTo(walk, view, s.front);
        ParticleBlendAdd(walk.fine, s.front + s.thickness, p.tau, p.glow);
        walk.ends = max(walk.ends, s.front + s.thickness);
    }
    for (; passed < behind.count; ++passed)
    {
        WalkTo(walk, view, behind.depth[passed]);
        light += walk.light * behind.share[passed];
        left += walk.fine.transmittance * walk.smoke.a * behind.share[passed];
    }

    RWTexture2D<float4> output = ResourceDescriptorHeap[g.output];
    if (d.view == 1u)
    {
        float x = saturate((float(looked) + SoftBefore(view, 1e30f).r) / 128.0f);
        output[pixel] = float4(saturate(float3(2.0f * x - 0.5f, 1.0f - abs(2.0f * x - 1.0f), 1.0f - 2.0f * x)), 1.0f);
    }
    else if (d.view == 2u)
    {
        output[pixel] = float4(float2(t.counts & 0xFFFFu, t.counts >> 16u) / 512.0f, all(local != 0u) ? 0.0f : 0.3f, 1.0f);
    }
    else if (left < 1.0f)
    {
        float4 frame = output[pixel];
        output[pixel] = float4(frame.rgb * left + light, frame.a);
    }
}
