// The render origin moved (docs/architecture.md §8.29) in a frame in which the particles' bodies take no step, as the
// scene they lie on is not there yet or nothing stirs them: they move by it and do nothing else. A dispatch for each of
// their blocks, a thread for a body. (In a frame that steps them their step moves them, ParticleBodies.hlsl.)

#include "air/renderer/shader/BodyShared.h"
#include "air/renderer/shader/ParticleAccess.hlsli"
#include "DynamicsShift.hlsli"

[[vk::push_constant]] ConstantBuffer<BodyShiftConstants> g : register(b0);

[numthreads(kParticleGroup, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint i = ParticleGroupIndex(groupId) * kParticleGroup + thread;
    if (i >= g.count)
    {
        return;
    }
    RWStructuredBuffer<ParticleState> states = ResourceDescriptorHeap[g.states];
    ParticleState s = states[g.firstSlot + i];
    s.position -= g.shift;
    states[g.firstSlot + i] = s;
    ShiftInstance(g.instances, g.descs, g.firstInstance + i, g.shift);
}
