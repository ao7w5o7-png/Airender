// air-shader-target: cs_6_6
// PathTracer.WaterMirror (docs/architecture.md §8.37, pathtracer.waterMirror): what the mirror rays of the water the
// camera sees find, without a random choice, for pixels that go around the denoiser: the sky over the ray's angular
// width (OceanSky), other water, which mirrors the sky once more (OceanReflectedWater), or a surface lit by the sun's
// centre and the world radiance cache's cells around it (SteadyShading.hlsli). The water kernel appends the rays to the
// reflection paths' buffer (WaterShared.h, their pdf at most kOceanMirrorBranch); PathTracer.WaterBranch leaves them to
// this pass (kWaterMirrorCache), which runs beside PathTracer.WaterRefract with the cache bound.
// PathTracer.WaterMirror.Filter adds the image to the frame's samples. What falls on a body of water from the sky, its
// surroundings and the lamps, of which the kernel left what the pixel shows (foam, the water's own light), comes from
// the cache too and goes to the samples here.
//   IndirectConstants: input0 the paths, output0 / output1 the image and its lobes (RWTexture2D<float4>,
//   RWTexture2D<uint4>: WaterMirrorFilterConstants; the image cleared before); light the frame's samples
//   (RWTexture2D<float4>); input1 PathTracer.DirectLight, as WaterRefract.hlsl's output0 (RWTexture2D<float4>;
//   kInvalidIndex: none).

#define AIR_PT_WATER 1
#include "IndirectCommon.hlsli"
#include "SteadyShading.hlsli"
#include "WaterShared.h"

// The cells of the light on the water's surface have keys of their own (WaterCacheKey): the lamps' is in it and the
// sun's is the kernel's, which the air's cells know only together.
static const uint kWaterSurfaceCells = 0x57534B59u;

// The share of the pixels whose ray trains them: many pixels lie in a cell.
static const float kWaterSurfaceTrainShare = 1.0f / 16.0f;

// The light (irradiance / pi) that falls on the water at `p`, of normal `n`, from the sky, its surroundings and the
// lamps, all but the sun: from the cells around, which rays in cosine directions and random points on the lamps train,
// or the open sky's mean where none knows it yet (OpenSkyLight). Without the cache the pixel's own sample; `weight`:
// what that counts at the pixel.
float3 WaterSurfaceLight(FrameData f, IndirectFrame q, IntegratorParams params, float3 p, float3 n, float3 weight,
                         inout uint seed)
{
    float distance = length(p - f.camera.position.xyz);
    float4 around = CacheAround(q, p, n, distance, kWaterSurfaceCells);
    bool known = around.a > 0.0f;
    if (known && WaveReadLaneFirst(Rand(seed)) >= kWaterSurfaceTrainShare)
    {
        return around.rgb;
    }
    float3 direction = SampleCosineHemisphere(Rand2(seed));
    float3 light = float3(0.0f, 0.0f, 0.0f);
    if (direction.z > 0.0f)
    {
        light = TraceContinuation(params, q, f.camera.position.xyz, p, ToWorld(MakeFrame(n), direction),
                                  direction.z * kInvPi, p, n, seed).beyond;
    }
    if (params.lightCount > 0u && (params.flags & (kFlagNoNee | kFlagFurnace)) == 0u)
    {
        float3 wi;
        float dist;
        float3 lamp = WaterLampLight(params, p, n, 0u < params.lightTreeBounces, 0.0f, seed, wi, dist);
        light += any(lamp > 0.0f) ? lamp * PaneFilter(params.flags, p, wi, dist) : lamp;
    }
    if ((q.flags & kIndirectNoCache) != 0u)
    {
        return light * FireflyKeep(f, light * weight);
    }
    float at = TrainingDistance(distance, seed);
    CacheKey key = WaterCacheKey(q, CacheKeyAt(q, p, n, at, Rand3(seed)), kWaterSurfaceCells);
    uint slot = CacheInsert(q, key);
    CacheAddSample(q, slot, kCacheDirect, float3(0.0f, 0.0f, 0.0f), f.exposure, seed); // (puts it on the list)
    CacheAddSample(q, slot, kCacheBeyond, light, f.exposure, seed);
    return known ? around.rgb : OpenSkyLight(params, p, n);
}

static const float kHalfMax = 65504.0f; // the largest finite half float

[numthreads(kWaterBranchGroupSize, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    ByteAddressBuffer paths = ResourceDescriptorHeap[g.input0];
    if (id.x >= paths.Load(kWaterBranchCountOffset))
    {
        return;
    }
    WaterBranch b = paths.Load<WaterBranch>(kWaterBranchesOffset + id.x * kWaterBranchSize);
    if (b.pdf > kOceanMirrorBranch)
    {
        return; // a random path, PathTracer.WaterBranch's
    }
    FrameData f = LoadFrame();
    IndirectFrame q = LoadIndirectFrame();
    IntegratorParams params = FrameIntegratorParams(f);
    uint2 pixel = uint2(b.pixel & 0xFFFFu, (b.pixel >> 16) & 0x7FFFu);
    float spread = kOceanMirrorBranch - b.pdf; // the slopes the pixel averages away, as an angle
    uint seed = b.seed;
    RWTexture2D<float4> image = ResourceDescriptorHeap[g.output0];
    RWTexture2D<uint4> lobes = ResourceDescriptorHeap[g.output1];
    image[pixel] = MirrorImage(f, q, params, pixel, b.origin, b.direction, length(b.origin - f.camera.position.xyz),
                               spread, b.vertex, seed);
    lobes[pixel] = PackMirrorLobe(b.direction, spread, b.weight);
    float3 diffuse = UnpackShares(b.medium);
    if (any(diffuse > 0.0f))
    {
        float3 light = diffuse * WaterSurfaceLight(f, q, params, b.origin, b.vertex, diffuse, seed);
        RWTexture2D<float4> samples = ResourceDescriptorHeap[g.light];
        samples[pixel] += float4(light, 0.0f);
        if (g.input1 != kInvalidIndex)
        {
            RWTexture2D<float4> surfaceLight = ResourceDescriptorHeap[g.input1];
            float4 shown = surfaceLight[pixel];
            surfaceLight[pixel] = float4(min(shown.rgb + light * f.exposure, kHalfMax), shown.a);
        }
    }
}
