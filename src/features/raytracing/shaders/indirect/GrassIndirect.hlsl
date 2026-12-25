// air-shader-target: cs_6_6
// Grass.Indirect (docs/architecture.md §8.31): the indirect light of the raster grass from the world radiance
// cache, without a ray of its own. Rays never land on grass (it is in no TLAS), but its light is that of the ground it
// stands on: the pixels asked for the cells of the ground under them (GrassAsk.hlsl) and take what those know. A cell
// holds the light on the ground; the sky's own shape (GrassSkyLight) says how much of it falls on a leaf facing another
// way, and the sward around adds what it throws back. Where no cell knows its light (none had room in the cache) the
// open sky stands in. Added to the frame's samples (noiseless: the pixels go around
// the denoiser) and, for the reflections that march the screen, to the first surfaces' light.
//   IndirectConstants: the cache's keys and cells, primaryHits, diffuseAlbedo, specularAlbedo, input0 the GrassSkyLight
//   (StructuredBuffer), input1 the sun's share (Texture2D<float>, GrassLight.hlsl), light the frame's samples and output0
//   the first surfaces' light (RWTexture2D<float4>).

#include "lighting/HybridShared.h"
#include "indirect/IndirectCommon.hlsli"

#include "GrassCell.hlsli"
#include "lighting/GrassSky.hlsli"

// The samples from which on a cell's light stands alone.
static const float kGrassKnown = 8.0f;
static const float kGrassHalfMax = 65504.0f;

// The light beyond at the cell the pixel's jitter picks, or where that one does not know it (few of its pixels showed
// this frame, none asked) at the other of the two levels it picks between, or one level coarser.
float4 GrassCellLight(IndirectFrame q, GrassCell c)
{
    float level = log2(max(c.distance * q.cellScale, 1e-6f));
    float other = c.jitter.x < 1.0f - frac(level) ? 0.99999f : 0.0f;
    float4 light = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < 3u && light.w <= 0.0f; ++i)
    {
        CacheKey key = CacheKeyAt(q, c.position, c.normal, i == 2u ? 2.0f * c.distance : c.distance,
                                  float3(i == 1u ? other : c.jitter.x, c.jitter.yz));
        uint slot = CacheFind(key);
        if (slot != kInvalidIndex)
        {
            CacheCell cell = CacheLoad(q, slot, key);
            light = float4(CacheBeyondEmitters(cell), cell.beyond.w); // the lamps' own light the grass has whole
        }
    }
    return light;
}

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    FrameData f = LoadFrame();
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    PrimaryHit h = LoadPrimaryHit(g.primaryHits, pixel.y * f.width + pixel.x);
    if ((h.flags & kPrimaryHitCacheLit) == 0u)
    {
        return;
    }
    IndirectFrame q = LoadIndirectFrame();
    float3 direction = CameraRayDirection(f.camera, float2(pixel) + 0.5f + f.jitter, float2(f.width, f.height));
    GrassCell c = GrassCellAt(f, pixel, direction, h.distance);
    StructuredBuffer<GrassSkyLight> skies = ResourceDescriptorHeap[g.input0];
    GrassSkyLight sky = skies[0];
    float3 open = GrassSkyIrradiance(sky, c.normal);
    float3 found = open;
    if ((q.flags & kIndirectNoCache) == 0u)
    {
        float4 light = GrassCellLight(q, c);
        found = lerp(open, light.xyz, saturate(light.w / kGrassKnown));
    }
    Texture2D<float> sunShares = ResourceDescriptorHeap[g.input1];
    float3 below = f.grass.sward * (kGrassThrownBack * (found + sky.sun.xyz * saturate(sunShares[pixel])));
    float3 share = found / max(open, 1e-6f);

    Texture2D<float4> diffuseAlbedo = ResourceDescriptorHeap[g.diffuseAlbedo];
    Texture2D<float4> specularAlbedo = ResourceDescriptorHeap[g.specularAlbedo];
    float3 n = DecodeNormal(h.normalAndRoughness);
    float3 light = diffuseAlbedo[pixel].xyz * GrassIndirectLight(sky, share, below, n) +
                   specularAlbedo[pixel].xyz * GrassIndirectLight(sky, share, below, reflect(direction, n));
    light *= InFront(f, pixel, h.distance);
    RWTexture2D<float4> samples = ResourceDescriptorHeap[g.light];
    samples[pixel] += float4(light * float(f.samplesPerPixel), 0.0f);
    if (g.output0 != kInvalidIndex)
    {
        RWTexture2D<float4> surfaceLight = ResourceDescriptorHeap[g.output0];
        float4 shown = surfaceLight[pixel];
        surfaceLight[pixel] = float4(min(shown.rgb + light * f.exposure, kGrassHalfMax), shown.a);
    }
}
