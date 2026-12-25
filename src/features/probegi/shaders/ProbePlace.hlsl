// Probe GI screen probes (ProbeGiShared.h): one probe per tile of probeTile^2 pixels, on the surface a pixel
// of the tile sees. The pixel moves every placement (R2), so that over them the probes cover their tiles; a
// tile whose chosen pixel shows the sky tries its centre and corners. One thread per tile.
//   GiConstants: input0 view depth, input1 normal + roughness (Texture2D<float4>), input2 the placements so far (the
//   sequence's index: placed every few frames, frames would step it by as many and sweep the tiles slowly), input3 1:
//   the quarters' cycle (below), output probes (RWStructuredBuffer<ScreenProbe>; the adaptive probes' rows cleared),
//   counters the adaptive probes' count (RWByteAddressBuffer at 0: cleared).
// A probe's normal is that of the surface the depth buffer shows (ProbeFit.hlsli's DepthNormal), not a normal map's:
// the probes of a wall then share one hemisphere, fit each other and every pixel of it alike whatever its bricks'
// normals, and keep their histories; the pixels' own normals come in when their light is composed (kGiNormalDetail).

#include "ProbeFit.hlsli"

[[vk::push_constant]] ConstantBuffer<GiConstants> g : register(b0);

static const float kSkyDepth = 65000.0f;

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    GiFrame f = LoadFrame(g.frameData, g.frameOffset);
    if (id.x >= f.probesX || id.y >= f.probesY + f.adaptiveRows)
    {
        return;
    }
    RWStructuredBuffer<ScreenProbe> probes = ResourceDescriptorHeap[g.output];
    if (id.y >= f.probesY)
    {
        // The adaptive probes' rows: none until ProbeAdapt.hlsl places them.
        probes[id.y * f.probesX + id.x] = (ScreenProbe)0;
        if (all(id.xy == uint2(0u, f.probesY)))
        {
            RWByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
            counters.Store(0, 0u);
        }
        return;
    }
    Texture2D<float> depth = ResourceDescriptorHeap[g.input0];
    Texture2D<float4> normalRoughness = ResourceDescriptorHeap[g.input1];
    uint tile = f.probeTile;
    uint2 corner = id.xy * tile;
    uint2 last = uint2(f.width - 1u, f.height - 1u);
    // Placed every few frames (input3), the centres of the tile's 2 x 2 quarters in turn: the pixels' history, longer
    // than the cycle, averages the four evenly, where the R2 sequence, never repeating, left their light wandering
    // slowly as the probe went over the tile (sponza's still view: 11% less, a wall's swing 10 -> 5 of 255).
    uint quarter = (g.input2 + id.x * 7u + id.y * 13u) & 3u;
    float2 offset = g.input3 != 0u ? (float2(quarter & 1u, quarter >> 1) + 0.5f) * 0.5f
                                   : R2(g.input2 + (id.x * 7u + id.y * 13u) % 3u);
    uint2 candidates[5] = {uint2(offset * float(tile)), uint2(tile / 2u, tile / 2u), uint2(0u, 0u),
                           uint2(tile - 1u, tile - 1u), uint2(tile - 1u, 0u)};
    ScreenProbe probe = (ScreenProbe)0;
    for (uint i = 0u; i < 5u; ++i)
    {
        uint2 pixel = min(corner + candidates[i], last);
        float z = depth.Load(int3(pixel, 0));
        if (z < kSkyDepth && z > 0.0f)
        {
            float3 direction;
            probe.position = PixelPosition(f, pixel, z, direction);
            float3 n = normalRoughness.Load(int3(pixel, 0)).xyz;
            n = dot(n, n) > 0.0f ? normalize(n) : -direction;
            n = SurfaceNormal(f, depth, pixel, probe.position, z, direction, n);
            probe.normal = PackNormal(n);
            probe.depth = z;
            probe.pixel = pixel.x | (pixel.y << 16);
            probe.footprint = PixelFootprint(f, z);
            break;
        }
    }
    probes[id.y * f.probesX + id.x] = probe;
}
