// Probe GI screen probes: the directions of a probe's rays (ProbeGiShared.h), the same in every pass that traces or
// integrates them. A ray per cell of a kScreenProbeTexels^2 grid over the hemisphere around the probe's normal (the
// hemi-octahedral map, cells of near-equal solid angle), jittered within its cell by the probe's offset this frame.
#ifndef AIR_PROBE_GI_PROBE_RAYS_HLSLI
#define AIR_PROBE_GI_PROBE_RAYS_HLSLI

#include "GiCommon.hlsli"

// Hemi-octahedral map: the square [-1, 1]^2 onto the hemisphere z >= 0.
float3 HemiOctDecode(float2 e)
{
    float2 t = float2(e.x + e.y, e.x - e.y) * 0.5f;
    float3 v = float3(t, 1.0f - abs(t.x) - abs(t.y));
    return normalize(v);
}

struct ProbeRayJitter
{
    float2 cell; // offset within the cells
    float march; // the screen trace's step offset
};

ProbeRayJitter ProbeJitter(GiFrame f, uint probe)
{
    uint seed = Pcg(probe ^ Pcg(f.frameIndex));
    ProbeRayJitter j;
    j.cell = Rand2(seed);
    j.march = Rand(seed);
    return j;
}

// A wave's worth of rays a frame (kProbeTracedCells of the cells): the cells k, k + 9, k + 18 and k + 27 are not
// traced, k another for each of the 3 x 3 probes around (so the ray filter takes their light from those, the
// probes' rays per direction, ProbeRayFilter.hlsl) and each frame. On a 32-wide wave a probe's group of 36 threads ran
// a second wave for 4 rays: as long as the first, and with probes on 32-pixel tiles twice the waves the GPU holds at
// once (the trace 0.15 ms against 0.09 at 960 x 540).
static const uint kProbeTracedCells = 32u;
static const uint kProbeSkipStride = kScreenProbeTexels * kScreenProbeTexels / (kScreenProbeTexels * kScreenProbeTexels - kProbeTracedCells);

uint ProbeSkip(GiFrame f, uint probe)
{
    uint x = probe % f.probesX;
    uint y = probe / f.probesX;
    return (x + 3u * y) % kProbeSkipStride;
}

// The cell a thread of a probe's group traces: the first kProbeTracedCells threads the traced cells in order, the
// others the skipped ones.
uint ProbeLaneCell(uint lane, uint skip)
{
    if (lane >= kProbeTracedCells)
    {
        return skip + kProbeSkipStride * (lane - kProbeTracedCells);
    }
    uint cell = lane;
    [unroll] for (uint j = 0u; j < kScreenProbeTexels * kScreenProbeTexels - kProbeTracedCells; ++j)
    {
        cell += cell >= skip + kProbeSkipStride * j ? 1u : 0u;
    }
    return cell;
}

float3 ProbeRayDirection(Basis basis, uint2 cell, float2 jitter)
{
    float2 e = (float2(cell) + jitter) / float(kScreenProbeTexels) * 2.0f - 1.0f;
    return ToWorld(basis, HemiOctDecode(e));
}

#endif
