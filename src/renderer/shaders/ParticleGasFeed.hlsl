// What the particles bring into their gas volumes in a step (ParticleGasFeed.hlsli, ParticleGasScene,
// docs/architecture.md §8.39): a group per slot of the runs whose emitters have something to give, after the particles
// took their step.
#include "air/renderer/shader/ParticleAccess.hlsli"
#include "air/renderer/shader/ParticleStep.hlsli"

#include "air/renderer/shader/ParticleGasShared.h"

[[vk::push_constant]] ConstantBuffer<GasFeedConstants> g : register(b0);

static ParticleGasData gGas;

bool GasGround(int x, int y, int z)
{
    if (y < 0)
    {
        return true;
    }
    if (x < 0 || z < 0 || x >= int(gGas.cellsX) || z >= int(gGas.cellsZ))
    {
        return false;
    }
    Texture2D<float> ground = ResourceDescriptorHeap[NonUniformResourceIndex(gGas.ground)];
    return float(y) + 0.5f < ground[uint2(x, z)];
}

void GasFeed(uint cell, uint channel, int amount)
{
    if (amount != 0)
    {
        RWByteAddressBuffer fed = ResourceDescriptorHeap[g.fed];
        fed.InterlockedAdd(gGas.fed + (cell * kGasFed + channel) * 4u, asuint(amount));
    }
}

#include "air/renderer/shader/ParticleGasFeed.hlsli"

// Its size over its birth's at a share of its life (ParticleCurveSample).
float SizeAt(ParticleFrame f, ParticleEmitterData e, float life)
{
    StructuredBuffer<ParticleCurveSample> curves = ResourceDescriptorHeap[f.curves];
    float at = saturate(life) * float(kParticleCurveSamples - 1u);
    uint i = min(uint(at), kParticleCurveSamples - 2u);
    return lerp(curves[e.curves + i].size, curves[e.curves + i + 1u].size, at - float(i));
}

// What the particle of a slot has to give; false: nothing.
bool LoadGift(uint group, uint slot, out GasGift gift, out float random)
{
    gift = (GasGift)0;
    random = 0.0f;
    if (group >= g.groups)
    {
        return false;
    }
    ParticleTableData t;
    t.buffer = g.frameData;
    t.offset = g.frameOffset;
    ParticleFrame f = ParticleLoadFrame(t);
    ParticleRun run =
        ParticleLoadRun(t, f, ParticleFindEntry(t, f.runOffset, sizeof(ParticleRun), g.first, g.count, group));
    uint i = (group - run.firstGroup) * kParticleGroup + slot;
    if (i >= run.count)
    {
        return false;
    }
    ParticleEmitterData e = ParticleLoadEmitter(t, f, run.emitter);
    gGas = ParticleLoadGas(t, f, e.gas);
    if (gGas.fed == kParticleNone)
    {
        return false;
    }
    StructuredBuffer<ParticleState> states = ResourceDescriptorHeap[g.states];
    ParticleState s = states[run.first + i];
    float lifetime = ParticleLifetime(e, s.seed);
    float seconds = GasSeconds(s.age, f.timeStep, lifetime);
    if (seconds <= 0.0f)
    {
        return false;
    }
    // One that stays gives its smoke again and again (ParticleEmitter::forever).
    float life = lifetime < kParticleForever ? lifetime : ParticleLoadLook(t, f, run.emitter).forever;
    float size = ParticleBirthSize(e, s.seed) * SizeAt(f, e, s.age / life);
    gift = MakeGasGift(e, gGas, s.position, s.velocity, size, life, seconds);
    random = ParticleRandom(s.seed ^ f.frame, kParticleRandomLook);
    return true;
}

groupshared float gOpen[kGasParts];

// Groups run over the runs' groups along x and y, over a group's slots along z.
[numthreads(kGasParts, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint part : SV_GroupIndex)
{
    GasGift gift;
    float random;
    GasReach reach = (GasReach)0;
    float mine = 0.0f;
    if (LoadGift(ParticleGroupIndex(groupId), groupId.z, gift, random))
    {
        reach = MakeGasReach(gGas, gift);
        mine = GasOpen(gift, reach, part);
    }
    gOpen[part] = mine;
    GroupMemoryBarrierWithGroupSync();
    if (int(part) < reach.rows)
    {
        float open = 0.0f;
        for (uint i = 0; i < kGasParts; ++i)
        {
            open += gOpen[i];
        }
        FeedGas(gGas, gift, reach, part, open, random);
    }
}
