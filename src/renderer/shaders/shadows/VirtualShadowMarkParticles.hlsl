// The pages the light of the scene's particles reads (VirtualShadowMaps::Use::particles, docs/architecture.md §8.44): a
// thread per slot of their pool; the lit ones the camera may see each need the one level their lookup reads
// (VsmBallLevel). Of very many a part asks, another every frame: a page many lie over is asked for in each all the same,
// and the others stay a while after they were. Beside the maps' own constants (VirtualShadowConstants) `list` is the pool
// (StructuredBuffer<ParticleState>), `listCount` and `listCapacity` the buffer and place of the frame's tables, `chunks`
// and `chunkCount` its runs, `width` their groups, of which every `height`-th asks.

#include "VirtualShadowCommon.hlsli"
#include "air/renderer/shader/ParticleAccess.hlsli"
#include "air/renderer/shader/ParticleStep.hlsli"
#include "air/renderer/shader/VirtualShadowReceivers.hlsli"

// Whether the camera sees some of a ball at r from it, `z` along its view: with room for the frame's jitter.
bool Seen(VirtualShadowData d, float3 r, float z, float radius)
{
    // (Both sides by how far the view reaches to that side at a metre, whose square `wide` is.)
    float2 wide = float2(dot(d.cameraRight.xyz, d.cameraRight.xyz), dot(d.cameraUp.xyz, d.cameraUp.xyz));
    float2 across = abs(float2(dot(r, d.cameraRight.xyz), dot(r, d.cameraUp.xyz)));
    return z > 0.0f && all(across <= wide * (1.02f * z) + sqrt(wide + wide * wide) * radius);
}

[numthreads(kParticleGroup, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    VirtualShadowData d = LoadShadowData();
    uint group = ParticleGroupIndex(groupId) * g.height + d.frame % g.height;
    if (group >= g.width)
    {
        return;
    }
    ParticleTableData t;
    t.buffer = g.listCount;
    t.offset = g.listCapacity;
    ParticleFrame f = ParticleLoadFrame(t);
    ParticleRun run =
        ParticleLoadRun(t, f, ParticleFindEntry(t, f.runOffset, sizeof(ParticleRun), g.chunks, g.chunkCount, group));
    uint i = (group - run.firstGroup) * kParticleGroup + thread;
    if (i >= run.count)
    {
        return;
    }
    ParticleEmitterData e = ParticleLoadEmitter(t, f, run.emitter);
    ParticleLookData look = ParticleLoadLook(t, f, run.emitter);
    StructuredBuffer<ParticleState> states = ResourceDescriptorHeap[g.list];
    ParticleState p = states[run.first + i];
    float lifetime = ParticleLifetime(e, p.seed);
    if (look.lit == 0u || p.age >= lifetime)
    {
        return;
    }
    float size =
        ParticleBirthSize(e, p.seed) * ParticleCurveAt(f, e.curves, ParticleLifeShare(look, p.age, lifetime)).size;
    float3 r = p.position - d.anchor.xyz;
    float z = dot(r, d.cameraForward.xyz);
    uint level = VsmBallLevel(d, size, z);
    VsmMarkLevels(d, Seen(d, r, z, size), VsmLightPosition(d, p.position), level, level);
}
