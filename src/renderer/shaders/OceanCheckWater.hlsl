// The sea the dynamics' bodies float on (DynamicsWater, DynamicsCommon.hlsli) read back for the GPU check
// (renderer::CheckOcean, aircli ocean-check): its surface's height at points in the GPU's coordinates, from a
// DynamicsFrame made as the dynamics make theirs (the sea's info buffer, its instance's translation), the points in
// the balls' place (f.balls: float4 x, y, z and `back` in; out the surface's height, its normal's y, and 1 where the
// sea answered).

#include "DynamicsCommon.hlsli"

[[vk::push_constant]] ConstantBuffer<DynamicsConstants> g : register(b0);

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    LoadFrame(g.frameData, g.frameOffset);
    if (id.x >= f.ballCount)
    {
        return;
    }
    RWStructuredBuffer<float4> points = ResourceDescriptorHeap[f.balls];
    float4 p = points[id.x];
    float surface;
    float3 flow;
    float3 normal;
    bool sea = DynamicsWater(p.xyz, p.w, surface, flow, normal);
    points[id.x] = float4(surface, normal.y, 0.0f, sea ? 1.0f : 0.0f);
}
