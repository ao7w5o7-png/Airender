// Hybrid.AirTemporal (docs/architecture.md §8.9, §8.34): where the air in front of the hybrid frame's
// surfaces is lit, over frames, per cell of HybridAirRays' rays. A cell stands for the surface of one of its pixels: its
// centre, or where the centre takes no air's light (the sky, water) the first of its pixels in a fixed order that does
// (a roof's edge against the sky keeps a history of its own). Last frame's history is read where that pixel's point was
// (HybridSurfaces' motion) from the cells around there whose surface lay at the point's view depth then (bilinear
// weights; where none did, the nearest of the 3 x 3 cells around that did: the frame's jitter moves a pixel's sample
// across an edge), and takes this frame's rays where the pixel that traced them saw a surface at the cell's depth (the
// others' rays stand for a neighbour's surface, which the composition reads there). The rays of up to maxFrames frames
// while the camera stands still, movingFrames while it moves: the air's visibility along a ray changes slowly with the
// ray, and a long history keeps the binary rays' noise out of the frame. Writes the sun's and the sky's visibility,
// their frames and the depth.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/RaytracerShared.h"
#include "HybridShared.h"

[[vk::push_constant]] ConstantBuffer<HybridAirConstants> g : register(b0);

// The relative difference of two view depths that still is the same surface's air.
AIR_CONST float kAirDepthTolerance = 0.1f;

bool SameAir(float a, float b)
{
    return abs(a - b) <= kAirDepthTolerance * max(a, b);
}

// Whether the pixel takes the air's light in front of its surface (HybridSurfaces: not the sky, not the water kernels').
bool TakesAir(Texture2D<float4> sunLight, Texture2D<float> depth, uint2 pixel)
{
    return sunLight[pixel].w > 0.0f && depth[pixel] < kHybridSkyDepth;
}

[numthreads(8, 8, 1)]
void Main(uint2 id : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    uint2 size = uint2(f.width, f.height);
    uint2 cells = (size + g.cell - 1u) / g.cell;
    if (id.x >= cells.x || id.y >= cells.y)
    {
        return;
    }
    RWTexture2D<float4> history = ResourceDescriptorHeap[g.history];
    Texture2D<float> depth = ResourceDescriptorHeap[g.depth];
    Texture2D<float4> sunLight = ResourceDescriptorHeap[g.sunLight];
    Texture2D<float4> raysIn = ResourceDescriptorHeap[g.rays];
    uint2 corner = id * g.cell;
    uint2 pixel = min(corner + g.cell / 2u, size - 1u);
    bool found = TakesAir(sunLight, depth, pixel);
    for (uint k = 0u; k < g.cell * g.cell && !found; ++k)
    {
        uint2 p = min(corner + uint2(k % g.cell, k / g.cell), size - 1u);
        if (TakesAir(sunLight, depth, p))
        {
            pixel = p;
            found = true;
        }
    }
    if (!found)
    {
        history[id] = float4(0.0f, 0.0f, 0.0f, 0.0f); // none of its pixels takes the air's light, nor traced its rays
        return;
    }
    float z = depth[pixel];
    float4 ray = raysIn[id];

    // Last frame's, where the pixel's point was.
    float2 visibility = float2(0.0f, 0.0f);
    float frameCount = 0.0f;
    if (g.previousHistory != kInvalidIndex)
    {
        Texture2D<float4> motion = ResourceDescriptorHeap[g.motion];
        Texture2D<float4> previous = ResourceDescriptorHeap[g.previousHistory];
        float4 m = motion[pixel];
        float previousDepth = m.z; // the point's view depth in last frame's view
        float2 at = (float2(pixel) + 0.5f + m.xy - (float(g.cell / 2u) + 0.5f)) / float(g.cell);
        int2 base = int2(floor(at));
        float2 t = at - float2(base);
        float weightSum = 0.0f;
        float4 sum = float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint i = 0u; i < 4u; ++i)
        {
            int2 tap = base + int2(i & 1u, i >> 1u);
            if (any(tap < 0) || any(tap >= int2(cells)))
            {
                continue;
            }
            float4 h = previous[uint2(tap)];
            if (!(h.z > 0.0f) || !SameAir(h.w, previousDepth))
            {
                continue;
            }
            float w = ((i & 1u) != 0u ? t.x : 1.0f - t.x) * ((i >> 1u) != 0u ? t.y : 1.0f - t.y);
            weightSum += w;
            sum += w * h;
        }
        if (weightSum > 1e-4f)
        {
            visibility = sum.xy / weightSum;
            frameCount = sum.z / weightSum;
        }
        else
        {
            // None of them held the point's surface: the nearest of the cells around that did.
            int2 nearest = int2(floor(at + 0.5f));
            float best = 1e30f;
            for (uint k = 0u; k < 9u; ++k)
            {
                int2 tap = nearest + int2(int(k % 3u) - 1, int(k / 3u) - 1);
                if (any(tap < 0) || any(tap >= int2(cells)))
                {
                    continue;
                }
                float4 h = previous[uint2(tap)];
                float2 d = float2(tap) - at;
                if (h.z > 0.0f && SameAir(h.w, previousDepth) && dot(d, d) < best)
                {
                    best = dot(d, d);
                    visibility = h.xy;
                    frameCount = h.z;
                }
            }
        }
    }

    // This frame's rays, where they saw the cell's surface.
    float most = float(g.stillFrames > 0u ? g.maxFrames : g.movingFrames);
    if (ray.w > 0.0f && SameAir(ray.z, z))
    {
        frameCount = min(frameCount + 1.0f, max(most, 1.0f));
        visibility += (ray.xy - visibility) / frameCount;
    }
    else
    {
        frameCount = min(frameCount, max(most, 1.0f));
    }
    history[id] = float4(visibility, frameCount, z);
}
