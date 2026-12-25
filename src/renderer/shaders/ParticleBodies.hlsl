// A frame's step of the particles that are bodies (docs/architecture.md §8.44, BodyShared.h), a thread for each slot of
// the dispatch's runs: a leaf (LeafStep.hlsli) or a chunk (ChunkStep.hlsli) ages, moves, meets the scene, sleeps, dies;
// where that changed its transform it writes its instance, InstanceData and TLAS instance both. The frame runs this
// after Dynamics.Bodies, whose balls and feet push the bodies about, and before the TLAS is built. What sleeps costs
// the reading of its state, and what could wake it.

#define AIR_PARTICLE_CONSTANTS BodyConstants
#include "air/renderer/shader/BodyShared.h"
#include "DynamicsCommon.hlsli"
#include "DynamicsShift.hlsli"
#include "ParticleCommon.hlsli"

groupshared Collider gColliders[kMaxColliders];
static ParticleFrame gParticles;
static bool gForces; // the scene's force fields act on this emitter's bodies,
static bool gRides;  // and a gas carries them:
static ParticleGasData gGas;

Collider LoadCollider(uint index)
{
    return gColliders[index];
}

void BodyForces(float3 p, inout float3 air, inout float3 push)
{
    if (gForces)
    {
        for (uint k = 0u; k < gParticles.forceCount; ++k)
        {
            ParticleForceAt(ParticleLoadForce(Tables(), gParticles, k), p, air, push);
        }
    }
}

float4 BodyFlow(float3 p)
{
    return gRides ? ParticleGasFlow(gGas, p) : float4(0.0f, 0.0f, 0.0f, 0.0f);
}

#include "air/renderer/shader/ChunkStep.hlsli"
#include "air/renderer/shader/LeafStep.hlsli"
#include "DynamicsWrite.hlsli"

AIR_CONST float kBodyHitSpeed = 0.5f; // m/s: a strike slower than this gives no births

// The detail grid's level 0 cell holding p, outside the grid too (ClusterShared.h).
int3 DetailCell(float3 p)
{
    RWByteAddressBuffer grid = ResourceDescriptorHeap[f.detailGrid];
    return int3(floor((p - asfloat(grid.Load3(0u))) / asfloat(grid.Load(12u))));
}

// renderer::MarkDetailGrid on the GPU: the cells around p, its level 0 cell and the 26 next to it, at every level of
// the detail grid. Returns how many bits it set that were clear.
uint MarkDetail(float3 p)
{
    RWByteAddressBuffer grid = ResourceDescriptorHeap[f.detailGrid];
    float3 origin = asfloat(grid.Load3(0u));
    float cell = asfloat(grid.Load(12u));
    uint3 cells = grid.Load3(16u);
    uint levels = grid.Load(28u);
    float3 at = floor((p - origin) / cell);
    if (any(at < 0.0f) || any(at >= float3(cells)))
    {
        return 0u;
    }
    uint3 i = uint3(at);
    uint3 lo = uint3(max(int3(i) - 1, 0));
    uint3 hi = min(i + 1u, cells - 1u);
    uint set = 0u;
    for (uint level = 0u; level < levels; ++level)
    {
        uint3 n = (cells + (1u << level) - 1u) >> level;
        uint offset = grid.Load((8u + level) * 4u);
        uint3 a = lo >> level;
        uint3 b = hi >> level;
        for (uint z = a.z; z <= b.z; ++z)
        {
            for (uint y = a.y; y <= b.y; ++y)
            {
                for (uint x = a.x; x <= b.x; ++x)
                {
                    uint index = x + n.x * (y + n.y * z);
                    uint bit = 1u << (index & 31u);
                    uint old;
                    grid.InterlockedOr((offset + (index >> 5u)) * 4u, bit, old);
                    set += (old & bit) == 0u ? 1u : 0u;
                }
            }
        }
    }
    return set;
}

// Its size relative to that at its birth, at an age (its emitter's size curve).
float BodySize(ParticleEmitterData e, float forever, float lifetime, float age)
{
    StructuredBuffer<ParticleCurveSample> curves = ResourceDescriptorHeap[gParticles.curves];
    float share = saturate(age / (lifetime < 0.5f * kParticleForever ? lifetime : max(forever, 1e-3f)));
    float at = share * float(kParticleCurveSamples - 1u);
    uint i = min(uint(at), kParticleCurveSamples - 2u);
    return lerp(curves[e.curves + i].size, curves[e.curves + i + 1u].size, at - float(i));
}

[numthreads(kParticleGroup, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    LoadFrame(g.dynamicsData, g.dynamicsOffset);
    if (thread < kMaxColliders)
    {
        StructuredBuffer<Collider> colliders = ResourceDescriptorHeap[g.colliders];
        gColliders[thread] = colliders[thread];
    }
    GroupMemoryBarrierWithGroupSync();
    uint group = ParticleGroupIndex(groupId);
    if (group >= g.groups)
    {
        return;
    }
    ParticleTableData t = Tables();
    gParticles = ParticleLoadFrame(t);
    uint entry = ParticleFindEntry(t, gParticles.runOffset, sizeof(ParticleRun), g.first, g.count, group);
    ParticleRun run = ParticleLoadRun(t, gParticles, entry);
    ByteAddressBuffer bodyData = ResourceDescriptorHeap[g.bodyData];
    BodyFrame bodies = bodyData.Load<BodyFrame>(g.bodyOffset);

    uint i = (group - run.firstGroup) * kParticleGroup + thread;
    bool living = false;
    bool awake = false;
    bool airborne = false;
    bool moved = false;
    float speed = 0.0f;
    uint marks = 0u;
    if (i < run.count)
    {
        ParticleEmitterData e = ParticleLoadEmitter(t, gParticles, run.emitter);
        BodyEmitterData own = bodyData.Load<BodyEmitterData>(g.bodyOffset + bodies.emitterOffset +
                                                             run.emitter * sizeof(BodyEmitterData));
        gForces = (e.flags & kParticleForces) != 0u && gParticles.forceCount > 0u;
        gRides = e.gas != kParticleNone;
        if (gRides)
        {
            gGas = ParticleLoadGas(t, gParticles, e.gas);
        }
        RWStructuredBuffer<ParticleState> states = ResourceDescriptorHeap[gParticles.states];
        RWStructuredBuffer<BodyPose> poses = ResourceDescriptorHeap[bodies.poses];
        uint slot = run.first + i;
        uint k = slot - e.firstSlot;
        uint kind = k % own.meshes;
        uint instance = BodyInstance(own, k);
        ParticleState s = states[slot];
        BodyPose pose = poses[slot - bodies.firstSlot];
        if (any(gParticles.shift != 0.0f))
        {
            ShiftInstance(f.instances, f.descs, instance, gParticles.shift);
        }
        float lifetime = ParticleLifetime(e, s.seed);
        if (s.age < lifetime)
        {
            float dt = gParticles.timeStep;
            float step = ParticleStepTime(s.age, dt) * bodies.pace;
            bool whole = s.age >= 0.0f;
            s.position -= gParticles.shift;
            s.age += dt;
            living = s.age < lifetime;

            BodyState b;
            b.position = s.position;
            b.velocity = s.velocity;
            b.orientation = pose.orientation;
            b.spin = pose.spin;
            b.still = pose.still;
            b.flags = pose.flags;
            b.scale = pose.scale;
            float forever = 0.0f;
            bool born = pose.seed != s.seed;
            if (born || (own.flags & kBodiesGrow) != 0u)
            {
                ParticleLookData look = ParticleLoadLook(t, gParticles, run.emitter);
                forever = look.forever;
                if (born)
                {
                    pose.scale = ParticleBirthSize(e, s.seed);
                    pose.seed = s.seed;
                    b.flags = (own.firstShape + kind) << kBodyShapeShift;
                    b.still = 0.0f;
                    b.orientation = float4(0.0f, 0.0f, 0.0f, 1.0f);
                    ChunkBirth(b, s.seed, look.rotation, look.spin);
                }
            }
            b.scale = BodyScale(pose.scale, 1.0f);
            float before = b.scale; // at the frame's start
            if ((own.flags & kBodiesGrow) != 0u)
            {
                b.scale = BodyScale(pose.scale, BodySize(e, forever, lifetime, s.age));
                before = born ? b.scale : BodyScale(pose.scale, BodySize(e, forever, lifetime, max(s.age - dt, 0.0f)));
            }
            bool visible = b.scale > kBodyLeastScale;

            StructuredBuffer<BodyShape> shapes = ResourceDescriptorHeap[bodies.shapes];
            BodyShape shape = shapes[b.flags >> kBodyShapeShift];
            BodyState start = b;
            float3 position = b.position; // at the frame's start, for the detail grid
            float3 velocity = b.velocity;
            float struck = 0.0f;
            float3 against = float3(0.0f, 1.0f, 0.0f);
            float3 rim = float3(0.0f, 0.0f, 0.0f); // from its middle to where it was struck
            bool placed = false;                   // put down: no motion
            if (own.model == kBodyPlate)
            {
                LeafBody body = MakeLeafBody(shape.leaf, b.scale, own.density, k);
                if ((b.flags & kBodyPlace) != 0u)
                {
                    LeafPlace(b, body);
                    placed = true;
                }
                else
                {
                    LeafFrameStep(b, body, f.wind, bodies.substeps,
                                  whole ? bodies.substep : step / float(max(bodies.substeps, 1u)), bodies.time,
                                  bodies.bottom);
                    // Now and then a sleeping leaf checks the ground under it: a clustered mesh's level of detail
                    // changes.
                    if ((b.flags & (kBodyAsleep | kBodyLost)) == kBodyAsleep && ((k + bodies.frame) & 31u) == 0u)
                    {
                        LeafReseat(b, body);
                    }
                    if ((b.flags & kBodyContact) != 0u && (start.flags & kBodyContact) == 0u)
                    {
                        struck = length(start.velocity);
                    }
                }
            }
            else
            {
                ChunkBody body = MakeChunkBody(shape, b.scale, own.density);
                if ((b.flags & kBodyContact) != 0u && b.scale != before)
                {
                    ChunkGrow(b, shape, before);
                }
                // (the threads of a group look for gaps in the same frames, and pay for one more ray in those alone)
                ChunkFrameStep(b, body, e, gParticles.wind, s.age, step, bodies.bottom, k / kParticleGroup + bodies.frame,
                               struck, against);
                rim = against * -ChunkExtent(body, MakeChunkAxes(b.orientation), against);
            }
            bool wrapped = false; // it left its box on one side and comes back on the other
            if ((e.flags & kParticleWrap) != 0u)
            {
                float3 at = ParticleWrapped(e, b.position);
                wrapped = any(abs(at - b.position) > e.wrap);
                b.position = wrapped ? at : b.position;
                b.flags = wrapped ? (b.flags & ~(kBodyAsleep | kBodyContact)) : b.flags;
            }
            s.position = b.position;
            s.velocity = b.velocity;

            bool lost = (b.flags & kBodyLost) != 0u;
            if (lost && (own.flags & kBodiesNamed) == 0u)
            {
                living = false; // its slot is free
            }
            bool gave = struck > kBodyHitSpeed && !lost && (e.hits & 0xFFu) != 0u && (e.flags & kParticleCollide) != 0u;
            if (gave)
            {
                ParticleHit(gParticles, e, states, slot, s, s.position + rim, against, s.velocity);
            }
            if ((e.flags & kParticleDie) != 0u && (b.flags & kBodyContact) != 0u && !placed)
            {
                living = false;
            }
            if (s.age >= lifetime && !gave && (e.flags & kParticleEnds) != 0u && (e.hits & 0xFFu) != 0u)
            {
                float fast = length(s.velocity);
                ParticleHit(gParticles, e, states, slot, s, s.position,
                            fast > 1e-4f ? s.velocity / fast : float3(0.0f, 1.0f, 0.0f), s.velocity);
            }

            bool jumped = placed || born || wrapped;
            bool shown = living && visible && !lost;
            moved = any(b.position != start.position) || any(b.orientation != start.orientation) || b.scale != before ||
                    shown != ((b.flags & kBodyShown) != 0u);
            // The clustered geometry stays fine around the bodies (the detail grid): one put down or come to another
            // cell sets the cells around it, and a moving one those where it will be in 0.3 s (ahead of streaming it
            // in).
            if (f.detailGrid != kNoDetailGrid && shown)
            {
                if (jumped || any(DetailCell(b.position) != DetailCell(position)))
                {
                    marks += MarkDetail(b.position);
                }
                float3 ahead = b.position + b.velocity * 0.3f;
                if ((b.flags & kBodyAsleep) == 0u && any(DetailCell(ahead) != DetailCell(position + velocity * 0.3f)))
                {
                    marks += MarkDetail(ahead);
                }
            }
            if (moved || jumped || (b.flags & kBodyMoved) != 0u)
            {
                // One born this frame came the way its velocity says, not from where its slot's last one ended.
                WriteInstance(instance, b.position, b.orientation, b.scale, shown ? shape.mask : 0u, jumped || !moved,
                              born ? b.velocity * (dt * bodies.pace) : float3(0.0f, 0.0f, 0.0f));
            }
            b.flags = moved && !placed ? (b.flags | kBodyMoved) : (b.flags & ~kBodyMoved);
            b.flags = shown ? (b.flags | kBodyShown) : (b.flags & ~kBodyShown);
            if (!living)
            {
                s.age = kParticleGone;
            }
            states[slot] = s;
            if (moved || jumped || b.flags != pose.flags || b.still != pose.still || any(b.spin != pose.spin))
            {
                pose.orientation = b.orientation;
                pose.spin = b.spin;
                pose.still = b.still;
                pose.flags = b.flags;
                poses[slot - bodies.firstSlot] = pose;
            }
            living = living && !lost;
            awake = living && (b.flags & kBodyAsleep) == 0u;
            airborne = awake && (b.flags & kBodyContact) == 0u;
            speed = living ? length(b.velocity) : 0.0f;
        }
        else if ((pose.flags & kBodyShown) != 0u)
        {
            // Its slot's particle is no more (or there was none yet): out of sight.
            WriteInstance(instance, s.position, float4(0.0f, 0.0f, 0.0f, 1.0f), 1e-3f, 0u, true,
                          float3(0.0f, 0.0f, 0.0f));
            pose.flags = 0u;
            poses[slot - bodies.firstSlot] = pose;
            moved = true;
        }
    }

    uint livingCount = WaveActiveCountBits(living); // the group's threads are all of one emitter
    uint awakeCount = WaveActiveCountBits(awake);
    uint airborneCount = WaveActiveCountBits(airborne);
    uint movedCount = WaveActiveCountBits(moved);
    float fastest = WaveActiveMax(speed);
    uint markCount = WaveActiveSum(marks);
    if (WaveIsFirstLane())
    {
        RWByteAddressBuffer counters = ResourceDescriptorHeap[gParticles.counters];
        uint at = gParticles.emitterCount * 4u; // BodyCounters
        counters.InterlockedAdd(run.emitter * 4u, livingCount);
        counters.InterlockedAdd(at, awakeCount);
        counters.InterlockedAdd(at + 4u, airborneCount);
        counters.InterlockedAdd(at + 8u, movedCount);
        counters.InterlockedMax(at + 12u, asuint(fastest));
        counters.InterlockedAdd(at + 16u, markCount);
    }
}
