// A gas volume's grid as its passes see it (ParticleGasAdvect.hlsl, ParticleGasStep.hlsl): the constants, the walls and
// the flow beyond the box's sides.
#ifndef AIR_RENDERER_PARTICLE_GAS_GRID_HLSLI
#define AIR_RENDERER_PARTICLE_GAS_GRID_HLSLI

#include "air/renderer/shader/ParticleGasShared.h"

[[vk::push_constant]] ConstantBuffer<GasConstants> g : register(b0);

SamplerState gLinearClamp : register(s0);

GasFrame LoadFrame()
{
    ByteAddressBuffer data = ResourceDescriptorHeap[g.frameData];
    return data.Load<GasFrame>(g.frameOffset);
}

// A wall: under the box's floor, or under the ground in its column.
bool Solid(int3 c, GasFrame f)
{
    if (c.y < 0)
    {
        return true;
    }
    if (c.x < 0 || c.z < 0 || c.x >= int(f.cellsX) || c.z >= int(f.cellsZ))
    {
        return false;
    }
    Texture2D<float> ground = ResourceDescriptorHeap[g.ground];
    return float(c.y) + 0.5f < ground[uint2(c.xz)];
}

bool Outside(int3 c, GasFrame f)
{
    return any(c < 0) || c.x >= int(f.cellsX) || c.y >= int(f.cellsY) || c.z >= int(f.cellsZ);
}

float3 VelocityAt(int3 c, GasFrame f)
{
    Texture3D<float4> velocity = ResourceDescriptorHeap[g.velocityIn];
    if (Solid(c, f))
    {
        return float3(0.0f, 0.0f, 0.0f);
    }
    if (Outside(c, f))
    {
        return velocity[clamp(c, int3(0, 0, 0), int3(f.cellsX, f.cellsY, f.cellsZ) - 1)].xyz; // flows out freely
    }
    return velocity[c].xyz;
}

#endif
