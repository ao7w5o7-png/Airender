// The particles that are bodies (renderer::ParticleLook::Mesh, docs/architecture.md §8.44): fallen leaves, paper,
// chips, debris. Each wears an instance of the scene, which its step (ParticleBodies.hlsl) moves before the frame's
// TLAS is built. Shared by C++ and HLSL.
//
// A body is a particle first: its place, velocity, age and seed are its slot's of the pool (ParticleState), where
// emitters born at it find them. What a body has besides, its turning and how it lies, is its BodyPose.
#ifndef AIR_RENDERER_BODY_SHARED_H
#define AIR_RENDERER_BODY_SHARED_H

#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/ParticleShared.h"

#ifdef __cplusplus
namespace air::gpu
{
#endif

// Flags of a body besides the balls' (kBodyMoved .. kBodyAfloat, DynamicsShared.h); its mesh's BodyShape in the bits
// from kBodyShapeShift up.
AIR_CONST uint kBodyPlace = 16u; // a leaf to put on the first surface below it in the next frame (dropped)
AIR_CONST uint kBodyShown = 64u; // its instance is in sight
// A chunk in the air under a side of which the ground is higher than under its middle: the frames it goes on looking
// under its sides for, counted down from when it last saw that.
AIR_CONST uint kBodyUneven = 128u; // one frame
AIR_CONST uint kBodyUnevenMask = 896u;
AIR_CONST uint kBodyShapeShift = 16u;

// A body's scale is never nothing, as its instance's transform is inverted: one this small is out of sight.
AIR_CONST float kBodyLeastScale = 1e-4f;

// A body as its step sees it (LeafStep.hlsli, ChunkStep.hlsli).
struct BodyState
{
    float3 position;    // its middle, relative to the render origin
    float scale;        // its instance's uniform scale
    float4 orientation; // unit quaternion (x, y, z, w), object to world
    float3 velocity;    // m/s
    // Seconds it has lain still (after some of which it sleeps), or below zero those a leaf has been in the air. Until
    // a dropped leaf is put down (kBodyPlace): how far below it looks for ground (metres; none within: lost).
    float still;
    float3 spin; // angular velocity, radians per second, world space
    uint flags;
};

// What of it a frame keeps beside its ParticleState.
struct BodyPose
{
    float4 orientation;
    float3 spin;
    float still;
    float scale; // at birth: its emitter's size curve is over its life
    uint flags;
    uint seed; // of the birth it was made for: a slot whose particle has another holds a new body
    uint pad0;
};

// A leaf mesh's shape at scale 1 (renderer::LeafShapeOf): it lies in the x-z plane, upper side towards +y.
struct LeafShape
{
    float halfLength; // along x
    float halfWidth;  // along z
    float curl;       // how far its rim rises above its middle (y; negative: it droops)
    float area;       // square metres, one side
};

// A body's mesh at scale 1.
struct BodyShape
{
    LeafShape leaf;    // a plate's
    float3 halfExtent; // a chunk's box, its middle at the mesh's origin
    uint mask;         // of the TLAS instance that wears it (renderer::MoverMask)
};

// BodyEmitterData::model: renderer::ParticleBody, in its order.
AIR_CONST uint kBodyChunk = 0u;
AIR_CONST uint kBodyPlate = 1u;

// BodyEmitterData::flags
AIR_CONST uint kBodiesGrow = 1u;  // their size changes over their life
AIR_CONST uint kBodiesNamed = 2u; // the description placed them: one that is lost is remembered as such

// An emitter's bodies: which instances and meshes they wear. Slot k of it wears mesh k % meshes; the instances of one
// mesh lie side by side.
struct BodyEmitterData
{
    uint firstInstance; // InstanceData index
    uint meshes;        // (1 where the description placed the instances: their shapes are in their flags)
    uint perMesh;       // instances of every mesh; the first `more` meshes have one more
    uint more;
    uint firstShape;
    uint model;
    float density; // kg per cubic metre (a plate's: per square metre)
    uint flags;
};

// The InstanceData index of the body in slot k of its emitter.
AIR_INLINE uint BodyInstance(BodyEmitterData e, uint k)
{
    uint mesh = k % e.meshes;
    return e.firstInstance + mesh * e.perMesh + min(mesh, e.more) + k / e.meshes;
}

// What the bodies' step counts, behind the living of every emitter in the particles' counters.
struct BodyCounters
{
    uint awake;
    uint airborne;    // awake, touching nothing
    uint moved;       // whose transform changed
    uint fastestBits; // asuint() of the fastest's speed (m/s)
    uint detailMarks; // cells of the detail grid the leaves set (the clustered geometry's cut can change)
    uint pad0;
    uint pad1;
    uint pad2;
};

// A step's data of the bodies (upload memory), the emitters' behind it.
struct BodyFrame
{
    uint poses;         // RWStructuredBuffer<BodyPose>
    uint shapes;        // StructuredBuffer<BodyShape>
    uint emitterOffset; // BodyEmitterData per emitter of the scene, bytes from this struct's start
    uint firstSlot;     // the pool's first slot of a body: pose 0's
    float seconds;      // the step's motion (0: they hold still, though time passes for them)
    float pace;         // that relative to the time that passes
    uint substeps;      // of a leaf,
    float substep;      // seconds of each
    float time;         // seconds simulated by the step's end (wrapping every hour)
    float bottom;       // below this height a body is lost
    uint frame;
    uint pad0;
};

// The bodies' step: ParticleConstants, then where the dynamics' frame (DynamicsFrame) and the bodies' lie.
struct BodyConstants
{
    uint frameData;
    uint frameOffset;
    uint first;
    uint count;
    uint groups;
    uint colliders;
    uint dynamicsData; // ByteAddressBuffer
    uint dynamicsOffset;
    uint bodyData; // ByteAddressBuffer
    uint bodyOffset;
};

// DynamicsShiftBodies.hlsl: the render origin moved in a frame in which the bodies take no step. Every one of a block's
// moves by -shift, its state and its instance; which of them wears which does not matter to that.
struct BodyShiftConstants
{
    float3 shift;
    uint states;        // RWStructuredBuffer<ParticleState>
    uint instances;     // RWStructuredBuffer<InstanceData>: the scene's
    uint descs;         // RWByteAddressBuffer: the scene's regular TLAS instances
    uint firstSlot;     // of the block's bodies in the pool,
    uint firstInstance; // their first InstanceData index,
    uint count;         // and how many they are
    uint pad0;
    uint pad1;
    uint pad2;
};

#ifdef __cplusplus
static_assert(sizeof(BodyState) == 64);
static_assert(sizeof(BodyPose) == 48);
static_assert(sizeof(LeafShape) == 16);
static_assert(sizeof(BodyShape) == 32);
static_assert(sizeof(BodyEmitterData) == 32);
static_assert(sizeof(BodyCounters) == 32);
static_assert(sizeof(BodyFrame) == 48);
static_assert(sizeof(BodyConstants) == 40);
static_assert(sizeof(BodyShiftConstants) == 48);
} // namespace air::gpu
#endif

#endif
