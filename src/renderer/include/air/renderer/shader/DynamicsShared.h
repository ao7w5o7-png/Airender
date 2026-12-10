// What moves in a scene (renderer::Dynamics, docs/architecture.md §8.28): the leaves the wind blows about, the balls
// thrown among them and the walker's feet, as DynamicsBodies.hlsl and DynamicsLeaves.hlsl keep them from frame to
// frame, and the frame's data they read. Shared by C++ and HLSL.
#ifndef AIR_RENDERER_DYNAMICS_SHARED_H
#define AIR_RENDERER_DYNAMICS_SHARED_H

#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/WindShared.h"

#ifdef __cplusplus
namespace air::gpu
{
using namespace air::hlsl;
#endif

AIR_CONST uint kMaxBalls = 8u;
AIR_CONST uint kMaxThrows = 4u;  // balls thrown in one frame
AIR_CONST uint kWalkerFeet = 2u; // colliders 0 and 1; the balls follow
AIR_CONST uint kMaxColliders = kWalkerFeet + kMaxBalls;
AIR_CONST uint kMaxDynamicsSubsteps = 8u;
AIR_CONST uint kNoDetailGrid = 0xFFFFFFFFu; // DynamicsFrame::detailGrid without clustered geometry
AIR_CONST uint kNoSea = 0xFFFFFFFFu;        // DynamicsFrame::sea without one

// LeafState::flags and BallState::flags (a leaf's shape index in the bits from kLeafShapeShift up).
AIR_CONST uint kBodyMoved = 1u;   // its transform changed in the last frame: InstanceData::previousToWorld differs
AIR_CONST uint kBodyContact = 2u; // it lay on the ground at the end of its last step
AIR_CONST uint kBodyAsleep = 4u;  // it lies still: no steps until the air or a collider stirs it
AIR_CONST uint kBodyLost = 8u;    // it fell below the scene: hidden, never stepped again
AIR_CONST uint kLeafPlace = 16u;  // a leaf to put on the first surface below it in the next frame (Dynamics::dropped)
AIR_CONST uint kBodyAfloat = 32u; // it floated on the sea at the end of its last step
AIR_CONST uint kLeafShapeShift = 16u;

// A leaf from frame to frame.
struct LeafState
{
    float3 position;    // its middle, world space
    float scale;        // its instance's uniform scale
    float4 orientation; // unit quaternion (x, y, z, w), object to world
    float3 velocity;    // m/s
    // Seconds it has lain still (from kLeafSleepSeconds on it sleeps), or below zero those it has been in the air.
    // Until a dropped leaf is put down (kLeafPlace): how far below it looks for ground (metres; none within: lost).
    float still;
    float3 spin; // angular velocity, radians per second, world space
    uint flags;
};

// A leaf mesh's shape at scale 1 (renderer::LeafShapeOf): it lies in the x-z plane, upper side towards +y.
struct LeafShape
{
    float halfLength; // along x
    float halfWidth;  // along z
    float curl;       // how far its rim rises above its middle (y; negative: it droops)
    float area;       // square metres, one side
};

// A ball from frame to frame.
struct BallState
{
    float3 position;
    float radius; // 0: not thrown yet (hidden)
    float3 velocity;
    float still; // seconds it has rested
    float4 orientation;
    float3 spin;
    uint flags;
};

// What the leaves meet besides the scene: a capsule from a to b (a ball: a == b; radius 0: none) whose surface moves
// at `velocity`.
struct Collider
{
    float3 a;
    float radius;
    float3 b;
    float pad0;
    float3 velocity;
    float pad1;
};

// The walker under the camera, from frame to frame: the point of the ground it stands on (its hips above it), how
// far its stride has come (cycles: each foot steps once per cycle) and where its feet were in the frame before.
struct WalkerState
{
    float3 hip;
    float phase;
    float3 heading; // the direction it walks, horizontal and unit
    float valid;    // 1: it stands on the ground
    float4 feet[2]; // xyz: the feet's colliders' middles in the frame before; w: 1 when known
};

// A ball thrown this frame.
struct BallThrow
{
    float3 position;
    float radius;
    float3 velocity;
    uint ball; // which (Dynamics::firstBall + ball is its instance)
};

// What the simulation counts each frame (DynamicsLeaves.hlsl), read back a few frames later.
struct DynamicsCounters
{
    uint awakeLeaves;
    uint airborneLeaves; // awake and off the ground
    uint movedLeaves;    // whose transform changed this frame
    uint fastestBits;    // asuint() of the fastest leaf's speed (m/s)
    uint detailMarks;    // cells of the detail grid the leaves set (the clustered geometry's cut can change)
    uint pad0;
    uint pad1;
    uint pad2;
};

// The frame's data (upload memory, read in place).
struct DynamicsFrame
{
    uint tlas;      // bindless RaytracingAccelerationStructure: the scene, built in the frame before
    uint instances; // RWStructuredBuffer<InstanceData>: the scene's
    uint descs;     // RWByteAddressBuffer: the scene's regular TLAS instances (kTlasInstanceBytes each)
    uint leaves;    // RWStructuredBuffer<LeafState>
    uint shapes;    // StructuredBuffer<LeafShape>
    uint balls;     // RWStructuredBuffer<BallState>
    uint colliders; // RWStructuredBuffer<Collider>: the feet, then the balls
    uint walker;    // RWStructuredBuffer<WalkerState>
    uint counters;  // RWByteAddressBuffer: DynamicsCounters
    uint firstLeaf; // InstanceData index of leaf 0
    uint leafCount;
    uint firstBall;
    uint ballCount;
    uint throwCount;
    uint walkerOn;
    uint substeps;     // this frame's
    float timeStep;    // seconds per substep (0: paused)
    float leafDensity; // kg per square metre of leaf
    float ballMass;    // kg
    float bottom;      // below this height a body is lost (the scene's bottom, less a margin)
    float3 walkerEyes; // the walker steps under them: the camera's position, or a point set (Scene::SetWalker)
    uint frame;
    float time; // seconds simulated by the frame's end (wrapping every hour)
    // RWByteAddressBuffer: the clustered geometry's detail grid (ClusterShared.h, renderer::BuildDetailGrid) the leaves
    // mark, or kNoDetailGrid
    uint detailGrid;
    // The sea the bodies float on (docs/architecture.md §8.36): its info buffer (ByteAddressBuffer, OceanHeader) as the
    // last frame wrote it (the sea's passes run after the steps), or kNoSea; the seconds its waves moved in that frame.
    uint sea;
    float seaStep;
    // In a frame after the render origin moved (Dynamics.Shift moved the bodies first): the move, by which the TLAS the
    // steps trace, built in the frame before, still lies off the bodies' new coordinates (its rays start at the
    // positions plus this). Zero in other frames.
    float3 traceShift;
    uint pad1;
    // The sea's instance translation in that frame: where its coordinates' zero lay in the GPU's then. x and z: its
    // anchor less the render origin, seldom zero (the anchor stays on its 4096 m grid while the origin moves in steps
    // of 1024 m, OceanScene.h); y: the description's zero.
    float3 seaTranslation;
    uint pad2;
    BallThrow throws[kMaxThrows];
    WindData wind;
};

struct DynamicsConstants
{
    uint frameData;   // ByteAddressBuffer: the frame's DynamicsFrame at frameOffset
    uint frameOffset; // bytes
    uint pad0;
    uint pad1;
};

// DynamicsShift.hlsl: the render origin moved by `shift` (docs/architecture.md §8.29), so every body moves by -shift in
// the GPU's coordinates: the leaves' and balls' states, InstanceData (with the transform before) and TLAS instances,
// the colliders, the walker and the detail grid's corner. A thread per leaf; the first ones take the rest too.
struct DynamicsShiftConstants
{
    uint instances;  // RWStructuredBuffer<InstanceData>: the scene's
    uint descs;      // RWByteAddressBuffer: the scene's regular TLAS instances
    uint leaves;     // RWStructuredBuffer<LeafState>
    uint balls;      // RWStructuredBuffer<BallState>
    uint colliders;  // RWStructuredBuffer<Collider>
    uint walker;     // RWStructuredBuffer<WalkerState>
    uint detailGrid; // RWByteAddressBuffer, or kNoDetailGrid
    uint firstLeaf;  // InstanceData index of leaf 0
    uint leafCount;
    uint firstBall;
    uint ballCount;
    uint pad0;
    float3 shift;
    uint pad1;
};

#ifdef __cplusplus
static_assert(sizeof(LeafState) == 64);
static_assert(sizeof(LeafShape) == 16);
static_assert(sizeof(BallState) == 64);
static_assert(sizeof(Collider) == 48);
static_assert(sizeof(WalkerState) == 64);
static_assert(sizeof(BallThrow) == 32);
static_assert(sizeof(DynamicsCounters) == 32);
static_assert(sizeof(DynamicsFrame) == 144 + 32 * kMaxThrows + sizeof(WindData));
static_assert(sizeof(DynamicsConstants) == 16);
static_assert(sizeof(DynamicsShiftConstants) == 64);
} // namespace air::gpu
#endif

#endif
