// Grass.Sky (docs/architecture.md §8.31, §8.34): the light of the sky and the clouds, without the sun's disc,
// and the sun's on level ground, for every blade of the frame (GrassSkyLight). The same 256 directions every frame,
// equal shares of the upper hemisphere on a spiral, so that it holds no noise and needs no history.

#include "lighting/HybridSurfaces.hlsli"

#include "GrassSky.hlsli"

static const uint kGrassSkyThreads = 64u;
static const uint kGrassSkyEach = 4u; // directions a thread

groupshared float4 gSums[kGrassSkyThreads][kGrassSkyTerms];

[numthreads(64, 1, 1)]
void Main(uint thread : SV_GroupIndex)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    IntegratorParams params = FrameIntegratorParams(f);
    float3 eye = f.camera.position.xyz;
    uint seed = Pcg(thread + 0x47534B59u); // the same every frame
    GrassSkyLight sky = (GrassSkyLight)0;
    for (uint k = 0u; k < kGrassSkyEach; ++k)
    {
        float index = float(thread * kGrassSkyEach + k);
        float y = (index + 0.5f) / float(kGrassSkyThreads * kGrassSkyEach);
        float across = sqrt(1.0f - y * y);
        float turn = index * 2.39996323f;
        float3 d = float3(across * cos(turn), y, across * sin(turn));
        GrassSkyAdd(sky, EscapeRadiance(params, eye, d, 1e30f, false, seed).rest, d,
                    2.0f * kPi / float(kGrassSkyThreads * kGrassSkyEach));
    }
    uint i;
    for (i = 0u; i < kGrassSkyTerms; ++i)
    {
        gSums[thread][i] = sky.radiance[i];
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u)
    {
        return;
    }
    for (i = 0u; i < kGrassSkyTerms; ++i)
    {
        for (uint j = 1u; j < kGrassSkyThreads; ++j)
        {
            sky.radiance[i] += gSums[j][i];
        }
    }
    float3 toSun = params.sky.sunDirection;
    if (HasSun(params.sky) && toSun.y > 0.0f)
    {
        float weight = SunSolidAngle(params.sky) * toSun.y * kInvPi;
        sky.sun = float4(params.sky.sunRadiance * (weight * CloudSunTransmittance(params, eye, toSun, seed)), 0.0f);
    }
    RWStructuredBuffer<GrassSkyLight> result = ResourceDescriptorHeap[g.grassSky];
    result[0] = sky;
}
