// How shaders read a frame of the particles (ParticleShared.h, docs/architecture.md §8.44): the ParticleFrame and the
// tables behind it in the frame's upload memory, and which of a dispatch's entries a group of threads works on.
#ifndef AIR_PARTICLE_ACCESS_HLSLI
#define AIR_PARTICLE_ACCESS_HLSLI

#include "air/renderer/shader/ParticleShared.h"

struct ParticleTableData
{
    uint buffer; // ByteAddressBuffer
    uint offset; // of the ParticleFrame; the tables' offsets count from there
};

ParticleFrame ParticleLoadFrame(ParticleTableData t)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[t.buffer];
    return data.Load<ParticleFrame>(t.offset);
}

ParticleEmitterData ParticleLoadEmitter(ParticleTableData t, ParticleFrame f, uint emitter)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[t.buffer];
    return data.Load<ParticleEmitterData>(t.offset + f.emitterOffset + emitter * sizeof(ParticleEmitterData));
}

ParticleLookData ParticleLoadLook(ParticleTableData t, ParticleFrame f, uint emitter)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[t.buffer];
    return data.Load<ParticleLookData>(t.offset + f.lookOffset + emitter * sizeof(ParticleLookData));
}

ParticleBatch ParticleLoadBatch(ParticleTableData t, ParticleFrame f, uint batch)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[t.buffer];
    return data.Load<ParticleBatch>(t.offset + f.batchOffset + batch * sizeof(ParticleBatch));
}

ParticleRun ParticleLoadRun(ParticleTableData t, ParticleFrame f, uint run)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[t.buffer];
    return data.Load<ParticleRun>(t.offset + f.runOffset + run * sizeof(ParticleRun));
}

ParticleForceData ParticleLoadForce(ParticleTableData t, ParticleFrame f, uint force)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[t.buffer];
    return data.Load<ParticleForceData>(t.offset + f.forceOffset + force * sizeof(ParticleForceData));
}

// The share of its life a particle has behind it: of its own, or of its emitter's `forever` where it does not end.
float ParticleLifeShare(ParticleLookData look, float age, float lifetime)
{
    return lifetime < 0.5f * kParticleForever ? age / lifetime : age / look.forever;
}

// How a particle looks at the share `life` of its life: between the samples of its emitter's curves (from `first` on).
ParticleCurveSample ParticleCurveAt(ParticleFrame f, uint first, float life)
{
    StructuredBuffer<ParticleCurveSample> curves = ResourceDescriptorHeap[f.curves];
    float x = saturate(life) * float(kParticleCurveSamples - 1u);
    uint i = min(uint(x), kParticleCurveSamples - 2u);
    ParticleCurveSample a = curves[first + i];
    ParticleCurveSample b = curves[first + i + 1u];
    float t = x - float(i);
    ParticleCurveSample s;
    s.color = lerp(a.color, b.color, t);
    s.opacity = lerp(a.opacity, b.opacity, t);
    s.emission = lerp(a.emission, b.emission, t);
    s.size = lerp(a.size, b.size, t);
    return s;
}

// What a particle takes of the sun's light: its optical depth over its cross section, m2 (the looks' profiles, from
// their middles to their rims, are this much of a disc as deep as their middles).
float ParticleShadeAmount(ParticleLookData look, float radius, float opacity)
{
    float profile = look.look == kParticleSmoke ? 0.4f : look.look == kParticleImage ? 0.5f : 0.333f;
    return look.shadow * opacity * profile * 3.14159265f * radius * radius;
}

ParticleGasData ParticleLoadGas(ParticleTableData t, ParticleFrame f, uint gas)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[t.buffer];
    return data.Load<ParticleGasData>(t.offset + f.gasOffset + gas * sizeof(ParticleGasData));
}

// The number of a group among a dispatch's.
uint ParticleGroupIndex(uint3 group)
{
    return group.y * kParticleGroupsWide + group.x;
}

// Which of the entries [first, first + count) of a table (its byte offset from the frame, an entry's bytes) group
// `group` of the dispatch works on: the last whose first group is not after it (batches and runs keep it in their fourth
// word).
uint ParticleFindEntry(ParticleTableData t, uint table, uint stride, uint first, uint count, uint group)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[t.buffer];
    uint low = first;
    uint high = first + count;
    while (high - low > 1u)
    {
        uint middle = (low + high) >> 1u;
        if (data.Load(t.offset + table + middle * stride + 12u) <= group)
        {
            low = middle;
        }
        else
        {
            high = middle;
        }
    }
    return low;
}

#endif
