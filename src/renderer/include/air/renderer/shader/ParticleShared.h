// The particles on the GPU (renderer/Particles.h, ParticleScene, docs/architecture.md §8.44), shared by C++ and HLSL
// (see HlslCompat.h).
//
// Every emitter owns a ring of slots in one pool. The CPU counts its births, never its deaths: birth number n takes the
// slot n % capacity, so a particle's slot and its random numbers follow from its number alone, whatever order the GPU
// works in, and the slots that may hold a living particle are always one window of the ring (from the oldest birth that
// can still be alive to the newest). No lists of the living or the dead, no counters to fight over, and a replay is the
// same to the bit.
#ifndef AIR_RENDERER_PARTICLE_SHARED_H
#define AIR_RENDERER_PARTICLE_SHARED_H

#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/WindShared.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kParticleGroup = 64u; // threads a group of the spawn and update passes, a particle each
AIR_CONST uint kMaxParticleEmitters = 1024u;
AIR_CONST uint kMaxParticleForces = 16u;
AIR_CONST uint kMaxParticleGases = 8u;
AIR_CONST uint kMaxParticleHits = 8u;       // particles one hit gives birth to
AIR_CONST uint kParticleCurveSamples = 32u; // of a particle's look over its life
AIR_CONST uint kParticleNone = 0xFFFFFFFFu;
AIR_CONST float kParticleGone = 1e30f;    // the age of a slot without a particle
AIR_CONST float kParticleForever = 1e20f; // the lifetime of a particle that stays

// A particle between frames.
struct ParticleState
{
    float3 position; // relative to the render origin
    float age;       // seconds; at its lifetime or beyond: none (its slot is free). The step it ends in leaves it at
                     // the age it reached, the next one at kParticleGone
    float3 velocity; // m/s
    uint seed;       // what its random numbers are drawn from; its birth's scale and kParticleResting besides
};
AIR_CONST uint kParticleResting = 0x80000000u; // lies where it came to rest: no step, no ray
// The seed's next five bits: what its birth's size was scaled by (ParticleShot::size), 2^((bits - 16) / 4).
AIR_CONST uint kParticleScaleShift = 26u;
AIR_CONST uint kParticleScaleOne = 16u;
AIR_CONST uint kParticleRandomBits = 0x03FFFFFFu;

// ParticleEmitterData::flags
AIR_CONST uint kParticleCollide = 1u; // meets the scene's surfaces (a ray per step)
AIR_CONST uint kParticleStick = 2u;   // stays where it hits
AIR_CONST uint kParticleDie = 4u;     // ends where it hits
AIR_CONST uint kParticleForces = 8u;  // the scene's force fields act on it
AIR_CONST uint kParticleWrap = 16u;   // leaves its box on one side, comes back on the other
AIR_CONST uint kParticleBodies = 32u; // the dynamics' bodies push the air around it
AIR_CONST uint kParticleEnds = 64u;   // its end gives births as a hit does
AIR_CONST uint kParticleBody = 128u;  // it wears a mesh (BodyShared.h): the frame steps it before the sprites

// ParticleEmitterData::shape
AIR_CONST uint kParticlePoint = 0u;
AIR_CONST uint kParticleSphere = 1u; // extent: its half axes
AIR_CONST uint kParticleBox = 2u;    // its half sides
AIR_CONST uint kParticleDisc = 3u;   // x, z: its half axes, y: half its height (a cylinder)
AIR_CONST uint kParticleRing = 4u;   // x: its radius, y: the tube's

// An emitter as the simulation sees it. The angles, shares and rates of renderer::ParticleEmitter, ready to use.
struct ParticleEmitterData
{
    uint firstSlot; // its ring of slots in the pool
    uint capacity;
    uint seed;
    uint flags;

    float3 extent;
    uint shape;

    float shell;   // 0: born throughout the shape .. 1: on its surface
    float spread;  // the cosine of the half angle of the cone of directions around its +y
    float radial;  // m/s away from the shape's centre (a disc's and a ring's: its axis)
    float inherit; // the share of the emitter's own motion

    float2 lifetime; // seconds, drawn evenly between the two; so are the others
    float2 speed;    // m/s along the direction

    float2 size;    // metres: the radius at birth
    float buoyancy; // m/s2 upwards at birth, gone at `cooling` per second
    float cooling;

    float gravity;     // m/s2 downwards
    float drag;        // per second, towards the air's motion
    float dragSquared; // per metre: the same, growing with the speed against the air
    float wind;        // the share of the wind in the air's motion

    float eddies;    // m/s: the spread of its own eddies in the air
    float eddyWave;  // 1 / their size
    float eddyChurn; // how far they have churned, in sizes
    float ground;    // the height the wind's profile starts from

    float bounce;   // the share of the speed into a surface that comes back
    float friction; // the share of the speed along it lost at a hit
    float contact;  // how far its middle keeps from a surface, relative to its size
    uint curves;    // its first of kParticleCurveSamples ParticleCurveSample

    float3 centre; // the emitter's middle, or that of the box kParticleWrap keeps it in, relative to the render origin
    uint gas;      // the gas volume that carries it and takes in what it brings, kParticleNone: none

    float3 wrap; // the box's half sides
    uint hits;   // births at each hit (0: none), and from bit 8 on the emitter they are of

    uint hitSlot;     // among that emitter's slots the first of those for the hits of this one's
    float gasDensity; // the smoke it brings into its gas over its life: extinction x volume, m2
    float gasHeat;    // per second, over a cubic metre
    float gasPush;    // how strongly its motion drives the gas: per second, over a cubic metre

    float flutter;    // m/s: the spread of its own swaying in the air
    float3 eddyShift; // from the render origin to where the eddies' field is anchored, in their sizes (ParticleEddies)
};

// The births of a frame: `count` of an emitter's, evenly spread between two ages. A burst's are of one age.
struct ParticleBatch
{
    uint emitter;
    uint first; // the slot of the first in the emitter's ring
    uint count;
    uint firstGroup; // the batches' groups before it (sorted, for a group to find its batch)

    float3 position; // the emitter's at the end of the frame, relative to the render origin
    float oldest;    // seconds: the age at the end of the frame where the first's share of the stream begins,
    float3 from;     // the emitter's at the start of the frame
    float youngest;  // and where the last's ends, below zero where that is after the frame's end (ParticleBirthAge)

    float4 turn;     // the rotation of its axes, a quaternion
    float3 velocity; // its own motion, m/s
    float strength;  // scales the births' speeds

    uint parent;      // born at the particles of this emitter instead (kParticleNone: at `position`):
    uint parentFirst; // the window of its slots that may be alive, one after the other,
    uint parentCount;
    uint parentNext; // from this one of them on

    uint seed;       // the first's: hashed with its number in the batch (ParticleSeed)
    uint scale;      // of their sizes, as the seeds' bits hold it (shifted)
    float parentAge; // seconds: only at parents younger than this
    uint pad;
};

// A window of an emitter's slots to step or to draw: at most two a frame and emitter, as a window may wrap around.
// The runs of one dispatch follow each other in the table.
struct ParticleRun
{
    uint emitter;
    uint first; // slot in the pool
    uint count;
    uint firstGroup; // the groups of the dispatch's runs before it (in the fourth word, as a batch's)
};

// ParticleForce::type
AIR_CONST uint kParticleAttract = 0u; // pulls towards its position (strength in m/s2; negative: pushes away)
AIR_CONST uint kParticleVortex = 1u;  // turns the air around its axis (m/s at the core's edge), lifts it, draws it in
AIR_CONST uint kParticleFan = 2u;     // blows the air along its axis (m/s)
AIR_CONST uint kParticleBlast = 3u;   // blows the air away from its position (m/s)

struct ParticleForceData
{
    float3 position; // relative to the render origin
    float radius;    // metres: nothing beyond
    float3 axis;     // unit
    float strength;
    uint type;
    float core; // a vortex's core, metres
    float lift; // the air's speed along a vortex's axis, relative to its strength
    float pull; // and towards it
};

// A gas volume as the particles it carries and those that feed it read it (ParticleGasFeed.hlsli).
struct ParticleGasData
{
    float3 corner; // of its box, the lowest, relative to the render origin
    float cell;    // metres
    uint cellsX;
    uint cellsY;
    uint cellsZ;
    uint velocity;       // Texture3D<float4>, m/s; kParticleNone: it sleeps, the air there is the open air
    uint fed;            // bytes: its first cell's in the step's fed buffer, kParticleNone: it takes nothing in
    uint ground;         // Texture2D<float>: per column, the ground's height above the box's floor in cells
    float perExtinction; // its density for an extinction of 1 / m
    uint density;        // Texture3D<float>, 0 - 1; kParticleNone: there is nothing in it
    float shade;         // what a density of 1 takes of the sun's light, 1 / m
    uint pad0;
    uint pad1;
    uint pad2;
};

// ParticleLookData::look: renderer::ParticleLook, in its order.
AIR_CONST uint kParticleSoft = 0u;
AIR_CONST uint kParticleImage = 1u;
AIR_CONST uint kParticleSmoke = 2u;
AIR_CONST uint kParticleStreak = 3u;
AIR_CONST uint kParticleSpray = 4u;
AIR_CONST uint kParticleMesh = 5u;
AIR_CONST uint kParticleGas = 6u;
AIR_CONST uint kParticleFlame = 7u;

// How an emitter's particles look, beside their curves: for what draws them.
struct ParticleLookData
{
    uint look;
    uint lit;      // by the sun, the sky and the lights
    uint material; // SceneDesc::materials: whose textures it wears, kParticleNone: none
    uint frames;   // a flipbook's columns, and from bit 16 on its rows

    float2 rotation; // radians at birth, drawn evenly between the two; so is the spin
    float2 spin;     // radians per second

    float framesPerSecond; // 0: all once over its life
    float stretch;         // seconds of its motion it is drawn out by
    float anisotropy;
    float detail;

    float softness; // its thickness along the view relative to its radius
    float shadow;   // the share of its opacity that shades what lies behind it from the sun
    float distance; // metres: not drawn beyond (0: any)
    float forever;  // seconds its curves run over where it does not die
};

// How a particle looks at a share of its life.
struct ParticleCurveSample
{
    float3 color;    // albedo
    float opacity;   // optical depth through its middle
    float3 emission; // nits, of an opaque one
    float size;      // relative to its size at birth
};

// The deposit of the particles' shadows (ParticleShadeDeposit.hlsli).
AIR_CONST float kParticleShadeOne = 16384.0f;  // an optical depth of 1 in its fixed point
AIR_CONST uint kParticleShadeMost = 1u << 17u; // particles that deposit in a frame; of more, some stand for all

struct ParticleShadeConstants
{
    uint frameData; // the ParticleFrame, as ParticleConstants
    uint frameOffset;
    uint first; // of its runs, those whose emitters shade
    uint count;
    uint groups;
    uint states; // StructuredBuffer<ParticleState>
    uint shade;  // ByteAddressBuffer: ParticleShadeData
    uint cells;  // RWStructuredBuffer<uint>
    uint depths; // RWTexture3D<float>
    float share; // of the particles that deposit, as much more each
};

// A frame of the particles: uploaded once, its tables behind it (byte offsets from its start).
struct ParticleFrame
{
    uint states;        // RWStructuredBuffer<ParticleState>, the pool: for the simulation's passes
    uint counters;      // RWByteAddressBuffer: per emitter, how many live, then BodyCounters
    uint curves;        // StructuredBuffer<ParticleCurveSample>, kParticleCurveSamples per emitter
    uint emitterOffset; // ParticleEmitterData per emitter

    uint lookOffset;  // ParticleLookData per emitter
    uint batchOffset; // ParticleBatch
    uint runOffset;   // ParticleRun
    uint emitterCount;

    uint forceOffset; // ParticleForceData
    uint forceCount;
    uint gasOffset; // ParticleGasData
    uint gasCount;

    uint colliderCount; // the dynamics' bodies (ParticleConstants::colliders), 0: none
    uint tlas;
    uint instances;
    float timeStep; // seconds

    float3 shift; // the render origin moved by this since the last frame: every position loses it
    uint frame;

    float3 traceShift; // from the coordinates the step is in to those of the TLAS it traces
    uint sea;          // the sea's info buffer (OceanShared.h) for a step that meets its waves, else kInvalidIndex

    float3 seaTranslation; // from the sea's coordinates to the step's
    uint seaBegin;         // its waves as the step begins (of OceanHeader's displacements)

    uint seaEnd;     // and as it ends; the same one: it stands still
    float seaTop;    // no wave is higher (in the step's coordinates),
    float seaBottom; // and none lower
    uint pad0;

    WindData wind;
};

// A dispatch over `count` of the frame's batches or runs from `first` on, a group of threads per kParticleGroup of
// their particles (a dispatch is kParticleGroupsWide groups wide and as high as they need).
AIR_CONST uint kParticleGroupsWide = 1024u;
struct ParticleConstants
{
    uint frameData; // ByteAddressBuffer holding the ParticleFrame at frameOffset
    uint frameOffset;
    uint first;
    uint count;
    uint groups;
    uint colliders; // StructuredBuffer<Collider> (DynamicsShared.h)
};

#ifdef __cplusplus
static_assert(sizeof(ParticleState) == 32);
static_assert(sizeof(ParticleEmitterData) == 192);
static_assert(sizeof(ParticleBatch) == 112);
static_assert(sizeof(ParticleRun) == 16);
static_assert(sizeof(ParticleForceData) == 48);
static_assert(sizeof(ParticleGasData) == 64);
static_assert(sizeof(ParticleLookData) == 64);
static_assert(sizeof(ParticleCurveSample) == 32);
static_assert(sizeof(ParticleShadeConstants) <= 128, "push constants are limited to 128 bytes");
static_assert(sizeof(ParticleFrame) == 128 + sizeof(WindData));
} // namespace air::gpu
#endif

#endif
