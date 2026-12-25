// The particles' shadows (ParticleShadeShared.h), first pass: every particle whose emitter shades adds what it takes of
// the sun's light into the cells around it, in fixed point (ParticleShadeDeposit.hlsli).
#include "air/renderer/shader/ParticleAccess.hlsli"
#include "air/renderer/shader/ParticleShadeDeposit.hlsli"
#include "air/renderer/shader/ParticleStep.hlsli"

[[vk::push_constant]] ConstantBuffer<ParticleShadeConstants> g : register(b0);

[numthreads(kParticleGroup, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint group = ParticleGroupIndex(groupId);
    if (group >= g.groups)
    {
        return;
    }
    ParticleTableData t;
    t.buffer = g.frameData;
    t.offset = g.frameOffset;
    ParticleFrame f = ParticleLoadFrame(t);
    ParticleRun run = ParticleLoadRun(t, f, ParticleFindEntry(t, f.runOffset, sizeof(ParticleRun), g.first, g.count, group));
    uint i = (group - run.firstGroup) * kParticleGroup + thread;
    if (i >= run.count)
    {
        return;
    }
    ParticleEmitterData e = ParticleLoadEmitter(t, f, run.emitter);
    ParticleLookData look = ParticleLoadLook(t, f, run.emitter);
    StructuredBuffer<ParticleState> states = ResourceDescriptorHeap[g.states];
    ParticleState p = states[run.first + i];
    float lifetime = ParticleLifetime(e, p.seed);
    // Of very many a part stands for all of them: which, each keeps to for its life.
    if (p.age >= lifetime || ParticleRandom(p.seed, kParticleRandomLook + 8u) >= g.share)
    {
        return;
    }
    ParticleCurveSample c = ParticleCurveAt(f, e.curves, ParticleLifeShare(look, p.age, lifetime));
    float size = ParticleBirthSize(e, p.seed) * c.size;
    // Its optical depth over its whole cross section, m2.
    float amount = ParticleShadeAmount(look, size, c.opacity) / g.share;
    if (!(amount > 0.0f))
    {
        return;
    }
    ByteAddressBuffer data = ResourceDescriptorHeap[g.shade];
    ParticleShadeData s = data.Load<ParticleShadeData>(0u);
    RWStructuredBuffer<uint> cells = ResourceDescriptorHeap[g.cells];
    float3 axes = ParticleShadeAxes(s, p.position);
    float fineness = ParticleShadeFineness(s, size);
    float rest = 1.0f;
    for (uint level = uint(fineness); level < kParticleShadeLevels && rest > 0.0f; ++level)
    {
        float share = ParticleShadeShare(level, fineness, ParticleShadeInside(s, level, axes), rest);
        rest -= share;
        if (share <= 0.0f)
        {
            continue;
        }
        float cell = ParticleShadeCell(s, level);
        float3 at = ParticleShadeAt(s, level, axes);
        float2 reach = ParticleShadeReach(s, level, size);
        ParticleShadeSpan spanX = ParticleShadeSpanOf(at.x, reach.x);
        ParticleShadeSpan spanY = ParticleShadeSpanOf(at.y, reach.x);
        ParticleShadeSpan spanZ = ParticleShadeSpanOf(at.z, reach.y);
        int3 first = int3(spanX.first, spanY.first, spanZ.first);
        float fixed = amount * share / (cell * cell) * kParticleShadeOne;
        for (uint z = 0u; z < kParticleShadeWidest; ++z)
        {
            for (uint y = 0u; y < kParticleShadeWidest; ++y)
            {
                float row = fixed * spanZ.share[z] * spanY.share[y];
                if (row <= 0.0f)
                {
                    continue;
                }
                for (uint x = 0u; x < kParticleShadeWidest; ++x)
                {
                    float there = row * spanX.share[x];
                    int3 to = first + int3(x, y, z);
                    if (there > 0.0f && all(to >= 0) &&
                        all(to < int3(kParticleShadeCells, kParticleShadeCells, kParticleShadeSlices)))
                    {
                        // (Rounded up as often as its fraction says, always the same way for the same particle and
                        // cell: many faint ones add up to what they come to.)
                        uint dither = ParticleHash(p.seed + ParticleHash(uint(to.x + 4096 * (to.y + 1024 * to.z)))) >> 8u;
                        uint value = uint(there + float(dither) * (1.0f / 16777216.0f));
                        if (value > 0u)
                        {
                            InterlockedAdd(cells[ParticleShadeIndex(level, to.x, to.y, to.z)], value);
                        }
                    }
                }
            }
        }
    }
}
