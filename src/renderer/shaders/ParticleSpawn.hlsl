// The frame's births (docs/architecture.md §8.44): each batch's particles into the slots their numbers give them.
#include "ParticleCommon.hlsli"

[numthreads(kParticleGroup, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint group = ParticleGroupIndex(groupId);
    if (group >= g.groups)
    {
        return;
    }
    ParticleTableData t = Tables();
    ParticleFrame f = ParticleLoadFrame(t);
    uint entry = ParticleFindEntry(t, f.batchOffset, sizeof(ParticleBatch), g.first, g.count, group);
    ParticleBatch b = ParticleLoadBatch(t, f, entry);
    uint i = (group - b.firstGroup) * kParticleGroup + thread;
    if (i >= b.count)
    {
        return;
    }
    ParticleEmitterData e = ParticleLoadEmitter(t, f, b.emitter);
    RWStructuredBuffer<ParticleState> states = ResourceDescriptorHeap[f.states];
    uint seed = ParticleSeed(b.seed, i) | b.scale;
    float age = ParticleBirthAge(b, i, seed);
    float dt = f.timeStep;
    // (the step moves what is born into the coordinates of a render origin that moved: it is born in those before)
    float3 at = lerp(b.position, b.from, dt > 0.0f ? saturate(age / dt) : 0.0f) + f.shift;
    float3 carrier = b.velocity;
    if (b.parent != kParticleNone)
    {
        // At a particle where it was then: the parents have not taken this frame's step yet, but for the bodies among
        // them when sprites are born.
        ParticleEmitterData parents = ParticleLoadEmitter(t, f, b.parent);
        uint slot = parents.firstSlot + (b.parentFirst + (b.parentNext + i) % b.parentCount) % parents.capacity;
        ParticleState parent = states[slot];
        bool stepped = (parents.flags & kParticleBody) != 0u && (e.flags & kParticleBody) == 0u;
        float since = (stepped ? 0.0f : dt) - age; // from the time of the parent's state to the birth
        float parentAge = parent.age + since;
        if (!(parentAge >= 0.0f && parentAge < min(ParticleLifetime(parents, parent.seed), b.parentAge)))
        {
            age = kParticleGone; // the slot is its birth's all the same: it holds none
        }
        at = parent.position + parent.velocity * since + (stepped ? f.shift : float3(0.0f, 0.0f, 0.0f));
        carrier = parent.velocity;
    }
    states[e.firstSlot + (b.first + i) % e.capacity] = ParticleBirth(e, seed, b.turn, at, carrier, b.strength, age, dt);
}
