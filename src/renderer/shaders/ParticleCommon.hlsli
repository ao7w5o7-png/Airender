// What the particles' simulation passes share (ParticleScene, docs/architecture.md §8.44).
#ifndef AIR_PARTICLE_COMMON_HLSLI
#define AIR_PARTICLE_COMMON_HLSLI

#include "air/renderer/shader/ParticleAccess.hlsli"
#include "air/renderer/shader/ParticleStep.hlsli"

#ifndef AIR_PARTICLE_CONSTANTS // (or a pass's own, which start with the same)
#define AIR_PARTICLE_CONSTANTS ParticleConstants
#endif
[[vk::push_constant]] ConstantBuffer<AIR_PARTICLE_CONSTANTS> g : register(b0);
SamplerState gLinearClamp : register(s0);

ParticleTableData Tables()
{
    ParticleTableData t;
    t.buffer = g.frameData;
    t.offset = g.frameOffset;
    return t;
}

// The turn that takes +y to the unit vector n.
float4 ParticleTurnTo(float3 n)
{
    float4 q = float4(n.z, 0.0f, -n.x, 1.0f + n.y);
    return q.w > 1e-6f ? normalize(q) : float4(1.0f, 0.0f, 0.0f, 0.0f);
}

// The flow of the gas that carries a particle at p, for ParticleAir.
float4 ParticleGasFlow(ParticleGasData gas, float3 p)
{
    float3 at;
    float share = gas.velocity != kParticleNone ? ParticleGasShare(gas, p, at) : 0.0f;
    if (share <= 0.0f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    Texture3D<float4> velocity = ResourceDescriptorHeap[NonUniformResourceIndex(gas.velocity)];
    return float4(velocity.SampleLevel(gLinearClamp, at, 0.0f).xyz, share);
}

// The births of a hit, or of an end, of the particle in slot `slot` of emitter e: `direction` (unit) their +y, `at` their
// place, `velocity` what they may inherit. Each particle has slots of its own for them, so no two write the same one
// (the next hit's births take them over); where the pool has no room for all of these, the last go without births.
void ParticleHit(ParticleFrame f, ParticleEmitterData e, RWStructuredBuffer<ParticleState> states, uint slot,
                 ParticleState s, float3 at, float3 direction, float3 velocity)
{
    uint births = e.hits & 0xFFu;
    ParticleEmitterData child = ParticleLoadEmitter(Tables(), f, e.hits >> 8u);
    uint first = e.hitSlot + (slot - e.firstSlot) * births;
    if (first + births > child.capacity)
    {
        return;
    }
    uint seed = ParticleHash(s.seed ^ asuint(s.age)); // another at every hit
    float4 turn = ParticleTurnTo(direction);
    // Alive from the next frame's step on, at the age 0 (ParticleBirth's age counts to the end of this one). A body's
    // sprites take this frame's step yet: they are born at its end, in the coordinates it starts in.
    bool early = (e.flags & kParticleBody) != 0u && (child.flags & kParticleBody) == 0u;
    float age = early ? 0.0f : f.timeStep;
    at += early ? f.shift : float3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < births; ++i)
    {
        states[child.firstSlot + first + i] =
            ParticleBirth(child, ParticleSeed(seed, i) | (kParticleScaleOne << kParticleScaleShift), turn, at, velocity,
                          1.0f, age, f.timeStep);
    }
}

#endif
