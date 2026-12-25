// The currents of running water (renderer::FlowMap, docs/architecture.md §8.43) at a place of its surface, read from
// its map's table (FlowShared.h) a word at a time through the hook
//   uint FlowLoad(uint map, uint byteOffset)
// (the GPU's, below: a ByteAddressBuffer whose bindless index is MaterialData::flow; the CPU reference's:
// ReferenceScene.h).
#ifndef AIR_PT_FLOW_HLSLI
#define AIR_PT_FLOW_HLSLI

#include "air/renderer/shader/FlowWaves.hlsli"

#ifndef __cplusplus
uint FlowLoad(uint map, uint byteOffset)
{
    ByteAddressBuffer words = ResourceDescriptorHeap[NonUniformResourceIndex(map)];
    return words.Load(byteOffset);
}
#endif

// No current.
FlowSample FlowStill()
{
    FlowSample s;
    s.velocity = float2(0.0f, 0.0f);
    s.depth = 0.0f;
    s.waves = 0.0f;
    s.foam = 0.0f;
    return s;
}

// The current at p (metres along the river's x and z), between its map's texels; beyond its edges, theirs.
FlowSample SampleFlow(uint map, float2 p)
{
    float cell = asfloat(FlowLoad(map, 8u));
    uint width = FlowLoad(map, 12u);
    uint height = FlowLoad(map, 16u);
    float x = clamp((p.x - asfloat(FlowLoad(map, 0u))) / cell, 0.0f, float(width) - 1.01f);
    float z = clamp((p.y - asfloat(FlowLoad(map, 4u))) / cell, 0.0f, float(height) - 1.01f);
    uint ix = uint(floor(x));
    uint iz = uint(floor(z));
    float fx = x - floor(x);
    float fz = z - floor(z);
    FlowSample s = FlowStill();
    for (uint k = 0u; k < 4u; ++k)
    {
        uint at = kFlowHeaderBytes + kFlowTexelBytes * ((iz + (k >> 1u)) * width + ix + (k & 1u));
        uint velocity = FlowLoad(map, at);
        uint state = FlowLoad(map, at + 4u);
        float weight = ((k & 1u) != 0u ? fx : 1.0f - fx) * ((k >> 1u) != 0u ? fz : 1.0f - fz);
        s.velocity = float2(s.velocity.x + weight * f16tof32(velocity & 0xffffu),
                            s.velocity.y + weight * f16tof32(velocity >> 16u));
        s.depth += weight * f16tof32(state & 0xffffu);
        s.waves += weight * float((state >> 16u) & 255u) * (kFlowMaxWaves / 255.0f);
        s.foam += weight * float(state >> 24u) * (1.0f / 255.0f);
    }
    return s;
}

#endif
