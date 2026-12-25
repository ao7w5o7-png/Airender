#pragma once

// The scene's particles (docs/architecture.md §8.44): emitters whose births, motion and look are described here and
// happen on the GPU (ParticleScene). One system for everything small and many: sparks, dust, rain, spray, fire and
// smoke as sprites; leaves, chips and debris as bodies with meshes of the scene (shadows, reflections and motion
// vectors like any instance's); gas volumes whose flow carries particles, and whose smoke particles bring.
//
// Every particle feels the scene's wind (Wind.h), gravity, drag and the force fields; those that ask for it meet the
// scene's surfaces. An emitter holds at most `capacity` particles at once, the oldest giving way: what it costs is
// bounded by its description.

#include "air/core/Types.h"
#include "air/renderer/shader/ParticleShared.h"

#include <span>
#include <string>
#include <vector>

namespace air::renderer
{

using hlsl::float3;
using hlsl::float4;

// A value drawn evenly between two ends, for each particle.
struct ParticleRange
{
    float min = 0.0f;
    float max = 0.0f;
    constexpr ParticleRange() = default;
    constexpr ParticleRange(float value) : min(value), max(value) {} // NOLINT(google-explicit-constructor): one value
    constexpr ParticleRange(float a, float b) : min(a), max(b) {}
    bool operator==(const ParticleRange&) const = default;
};

// A value over a particle's life (0: its birth, 1: its end; over the emitter's `forever` seconds for one that does not
// die): straight lines between the keys, constant before the first and after the last. No keys: 1 throughout.
struct ParticleCurve
{
    struct Key
    {
        float at = 0.0f;
        float value = 1.0f;
        bool operator==(const Key&) const = default;
    };
    std::vector<Key> keys;
    float At(float life) const;
    bool operator==(const ParticleCurve&) const = default;
};

// The same of colours (linear). No keys: white.
struct ParticleColors
{
    struct Key
    {
        float at = 0.0f;
        float3 color{1.0f, 1.0f, 1.0f};
        bool operator==(const Key&) const = default;
    };
    std::vector<Key> keys;
    float3 At(float life) const;
    bool operator==(const ParticleColors&) const = default;
};

enum class ParticleShape : u8
{
    Point,
    Sphere, // extent: its half axes
    Box,    // its half sides
    Disc,   // x and z: its half axes; y: half its height (a cylinder's)
    Ring    // x: its radius; y: its tube's
};

enum class ParticleLook : u8
{
    Soft,   // a soft disc: dust, embers, snow, mist
    Image,  // a material's textures on a quad, still or a flipbook of frames
    Smoke,  // a puff of smoke: a small volume with folds of its own, lit through its depth
    Streak, // a line along its motion as long as the shutter is open: sparks, rain
    Spray,  // water: drops drawn out into filaments that tear
    Mesh,   // a body with a mesh of the scene (ParticleEmitter::meshes)
    Gas,    // nothing of its own: what it brings into its gas volume (ParticleEmitter::gas), the fog shows
    Flame,  // a tongue of flame that stands on its place and reaches along its motion, sways and tears; best not lit
};

// What a body with a mesh is to the air and the ground.
enum class ParticleBody : u8
{
    Chunk, // a box of its mesh's size: it tumbles, bounces off its corners and comes to rest on a side
    Plate, // a thin plate: a leaf, a sheet of paper; it flutters, glides and lies flat
};

struct ParticleBurst
{
    float at = 0.0f; // seconds after the emitter starts (or starts again)
    u32 count = 0;
    float every = 0.0f; // again after so many seconds (0: once)
    bool operator==(const ParticleBurst&) const = default;
};

struct ParticleMesh
{
    u32 mesh = 0; // of SceneDesc::meshes, its middle at the origin
    u32 material = 0;
    bool operator==(const ParticleMesh&) const = default;
};

struct ParticleEmitter
{
    std::string name;
    bool enabled = true; // false: no births; what is alive lives on

    // Where: a shape whose +y points along `direction`, turned about it by `turn` degrees.
    float3 position{};
    float3 direction{0.0f, 1.0f, 0.0f};
    float turn = 0.0f;
    ParticleShape shape = ParticleShape::Point;
    float3 extent{};
    float shell = 0.0f; // 0: born throughout the shape .. 1: on its surface

    // When. Without `duration` it goes on forever; with it, `repeat` starts it again after so many seconds more.
    float rate = 0.0f;     // births per second
    float perMetre = 0.0f; // births per metre it moves (Scene::PlaceEmitter); without `capacity`, room for 20 m/s
    std::vector<ParticleBurst> bursts;
    float delay = 0.0f;
    float duration = 0.0f;
    float repeat = -1.0f;
    float warmUp = 0.0f; // seconds it has been going when the scene appears
    // At most so many at once (0: as its births and their lifetime come to, ParticleCapacity; with no births of its
    // own, only shots, Scene::EmitParticles: kParticleShotSlots). Born at others' hits, it has room for all of these
    // even where this says less.
    u32 capacity = 0;
    u32 seed = 0; // 0: its number in the scene. With another one it is another emitter (Scene::SetParticles)
    // Born at the particles of another emitter (its index; -1: at `position`): `rate` is then per living particle, with
    // `parentAge` above 0 only at those younger than so many seconds. A spark's glow, the trail of a chunk that flies
    // and none of one that lies where it fell.
    i32 parent = -1;
    float parentAge = 0.0f;

    // What a particle is born with.
    ParticleRange lifetime{1.0f}; // seconds; 0: it stays until its slot is needed
    ParticleRange speed;          // m/s, within `spread` degrees of `direction`
    float spread = 0.0f;
    float radial = 0.0f;       // m/s away from the shape's middle
    float inherit = 0.0f;      // the share of the emitter's (or the parent particle's) motion
    ParticleRange size{0.05f}; // metres: its radius (a mesh's scale)

    // What moves it.
    float gravity = 1.0f;  // times 9.81 m/s2
    float buoyancy = 0.0f; // m/s2 upwards at birth, going at `cooling` per second: warm smoke, flames
    float cooling = 0.0f;
    float drag = 0.0f;        // per second: how fast it takes on the air's motion
    float dragSquared = 0.0f; // per metre: the same growing with its speed (terminal speed: sqrt(gravity / this))
    float wind = 1.0f;        // the share of the scene's wind it feels
    float eddies = 0.0f;      // m/s: the root mean square speed of eddies of its own in the air around it,
    float eddySize = 1.0f;    // metres: the largest,
    float eddyRate = 1.0f;    // how fast they churn, relative to their own turnover
    float flutter = 0.0f; // m/s: the root mean square speed of a sprite's own swaying in the air, which no neighbour
                          // shares: flakes, petals, ash
    float ground = 0.0f;  // how high the emitter is above the ground (the wind is slower near it)
    bool forces = true;   // the scene's force fields act on it
    bool bodies = true;   // the air pushed aside by the dynamics' bodies does
    // Kept in a box of these half sides (0: free) around the camera: what leaves it comes back on the other side. Rain,
    // snow, dust in the air, wherever the camera goes.
    float3 around{};

    // What it does when it meets a surface of the scene (needs ray tracing).
    bool collide = false;
    float bounce = 0.3f;   // the share of its speed into the surface that comes back
    float friction = 0.2f; // the share along it that is lost
    float contact = 0.5f;  // how far its middle stays from the surface, relative to its size
    bool stick = false;    // it stays where it hits
    bool dieOnHit = false;
    // Each hit gives birth to `hits` particles of this emitter, thrown along the surface's normal; with `hitAtEnd` its
    // end does too, thrown along its motion (a shell that bursts), unless it hits something in that very step. The
    // emitter that gives them has no births but these: no rate, bursts or parent of its own.
    i32 hitEmitter = -1;
    u32 hits = 0;
    bool hitAtEnd = false;

    // The gas volume that carries it (Particles::gases; -1: none): within its box the gas's flow is the air's motion,
    // in place of the wind. And what each particle, of any look but Mesh, brings there, spread over the cells within
    // its size of it. A fire's flame that smokes, sparks that stir; look Gas shows nothing else.
    i32 gas = -1;
    float gasDensity = 0.0f; // the smoke it gives off over its life (one that stays: every `forever` seconds):
                             // extinction x volume, m2 (0.05: 0.05 / m over a cubic metre)
    float gasHeat = 0.0f;    // per second, over a cubic metre (below 0: cold, which sinks)
    float gasPush = 0.0f;    // how strongly its own motion drives the gas: per second, over a cubic metre

    // How it looks. Curves run over its life.
    ParticleLook look = ParticleLook::Soft;
    ParticleColors color;       // what it scatters (albedo)
    float opacity = 1.0f;       // optical depth through its middle at birth (a puff's thins as it grows)
    ParticleCurve opacityCurve; // times this
    ParticleCurve sizeCurve;
    ParticleColors emission;
    float emissionNits = 0.0f;
    ParticleCurve emissionCurve;
    float forever = 10.0f;                // seconds the curves run over where it does not die
    ParticleRange rotation{0.0f, 360.0f}; // degrees, at birth
    ParticleRange spin;                   // degrees per second
    float stretch = 0.0f;                 // seconds of its motion it is drawn out by (a streak's shutter)
    bool lit = true;                      // by the sun, the sky and the scene's lights
    float anisotropy = 0.3f;              // of its scattering: above 0 bright against the light
    float detail = 1.0f;                  // the depth of a puff's folds
    float softness = 1.0f; // its thickness along the view relative to its radius: how gently it meets surfaces
    float shadow = 0.0f;   // how much of its opacity shades the particles and surfaces behind it from the sun
    i32 material = -1;     // Image: whose colour (alpha: opacity) and normal textures it wears
    u32 columns = 1;       // a flipbook's
    u32 rows = 1;
    float framesPerSecond = 0.0f; // 0: once over its life
    float distance = 0.0f;        // metres: not drawn beyond (0: any)

    // Mesh: each particle wears one of these in turn, as instances of the scene. Scene appends hidden ones for them, as
    // many as the emitter has slots when the scene is made (Scene::TakesParticles); a description that places its
    // bodies itself (the leaves on the ground, Dynamics.h) names their instances instead: they are born with the scene,
    // where they lie, and stay, whatever the lifetime and the births. Bodies meet the scene's surfaces with `collide`
    // (plates always), not each other; `friction` is then their coefficient against the ground, and a strike slower
    // than half a metre a second gives no births. They need ray tracing, without which none is born.
    std::vector<ParticleMesh> meshes;
    ParticleBody body = ParticleBody::Chunk;
    float bodyDensity = 600.0f; // kg per cubic metre (a plate's: per square metre)
    u32 firstInstance = 0;
    u32 instanceCount = 0;
    // Plates among them (their numbers, ascending) that lie above ground still unknown, which the first frame looks for
    // below each, at most `reach` metres down, and lays them on.
    std::vector<u32> dropped;
    std::vector<float> reach;

    // It goes where the camera goes (around): `position` is its offset from there.
    bool FollowsCamera() const { return around.x > 0.0f && around.y > 0.0f && around.z > 0.0f; }
    bool operator==(const ParticleEmitter&) const = default;
};

enum class ParticleForceType : u8
{
    Attract, // pulls towards its position: strength in m/s2 (negative: pushes away)
    Vortex,  // turns the air around its axis: strength in m/s at `core` metres from it, `lift` and `pull` times that
             // along the axis and towards it
    Fan,     // blows the air along its axis, m/s
    Blast    // blows the air away from its position, m/s
};

// A force field: acts within `radius` of its position, fading to nothing at its edge.
struct ParticleForce
{
    bool enabled = true;
    ParticleForceType type = ParticleForceType::Attract;
    float3 position{};
    float3 axis{0.0f, 1.0f, 0.0f};
    float radius = 1.0f;
    float strength = 1.0f;
    float core = 0.5f;
    float lift = 0.0f;
    float pull = 0.0f;
    bool operator==(const ParticleForce&) const = default;
};

// A box of gas, `size` metres, its bottom centred on `position`: smoke, steam or fog whose flow a simulation on the GPU
// moves (ParticleGasScene, docs/architecture.md §8.39), an incompressible one on cells of a grid `resolution` cells
// along its longest side, carrying density and heat, lifted by buoyancy, weighed down by its density, dragged by the
// scene's wind, curled by vorticity confinement and pushed by the dynamics' bodies (the walker's feet, balls). What is
// in it the particles of the emitters that name it bring (ParticleEmitter::gas), and it carries them; the fog shows it
// (Fog.h). Its floor and the terrain under it are walls; its other faces are open.
struct ParticleGas
{
    std::string name;
    bool enabled = true;
    float3 position{};
    float3 size{16.0f, 6.0f, 16.0f};
    u32 resolution = 64;  // cells along the longest side (8 - 256)
    float density = 1.0f; // extinction per metre at density 1, the most a cell holds
    float albedo = 0.9f;
    float anisotropy = 0.3f;
    float buoyancy = 2.0f;     // m/s^2 per unit of heat
    float weight = 0.0f;       // m/s^2 per unit of density, downwards (cold fog sinks and pools: > 0)
    float vorticity = 2.0f;    // confinement's strength (keeps the small eddies)
    float dissipation = 0.05f; // of the density per second
    float cooling = 0.5f;      // of the heat per second
    float windDrag = 0.5f;     // per second: how fast the flow takes the scene's wind's velocity
    bool bodies = true;        // the dynamics' bodies push it
    float initialDensity =
        0.0f; // density the box starts with, in a layer over the ground (a third of the box, at most 1.2 m)

    bool operator==(const ParticleGas&) const = default;
};

// SceneDesc::particles.
struct Particles
{
    std::vector<ParticleEmitter> emitters;
    std::vector<ParticleForce> forces;
    std::vector<ParticleGas> gases;
    bool Any() const { return !emitters.empty() || !gases.empty(); }
    bool operator==(const Particles&) const = default;
};

// Births asked for by the application (Scene::EmitParticles): `count` of an emitter's at once, somewhere else than the
// emitter stands, scaled as wanted. An impact, a splash, a muzzle flash. Not of an emitter that is born where others
// hit (ParticleEmitter::hitEmitter), whose slots belong to those hits.
struct ParticleShot
{
    u32 emitter = 0;
    u32 count = 1;
    float3 position{};                  // relative to the description, as the emitters'
    float3 direction{0.0f, 1.0f, 0.0f}; // its +y
    float3 velocity{};                  // its motion (ParticleEmitter::inherit)
    float strength = 1.0f;              // times the speeds
    float size = 1.0f;                  // times the sizes
};

// A gas volume in the last frame.
struct ParticleGasStats
{
    u32 cells = 0;      // 0: it is not enabled
    u32 steps = 0;      // it took (0: paused, or asleep: nothing in it and nothing coming)
    float smoke = 0.0f; // what was in it a few frames ago: extinction x volume, m2,
    float heat = 0.0f;  // and its heat over a cubic metre
};

// What the simulation did last (Scene::GetParticleStats).
struct ParticleStats
{
    bool simulated = false; // its shaders are there
    u32 capacity = 0;       // slots of all emitters
    u32 births = 0;         // of the last frame
    u32 stepped = 0;        // slots the last frame stepped
    std::vector<u32> alive; // per emitter, as of a few frames ago (the GPU's count read back)
    std::vector<ParticleGasStats> gases;
    u32 Alive() const;
    // Of those with meshes, as the last frame read back that stepped them left them.
    u64 bodiesFrame = 0;      // that frame (0: none yet)
    u32 awakeBodies = 0;      // not lying still
    u32 airborneBodies = 0;   // of them, touching nothing
    u32 movedBodies = 0;      // whose instance changed
    float fastestBody = 0.0f; // m/s
};

// The slots emitter `index` gets: its capacity, or where it names none as many particles as its births and lifetimes
// let live at once (those born at another's particles: for all of that emitter's). Never fewer than one for every birth
// at a hit of every slot of those that hit for it.
u32 ParticleCapacity(const Particles& particles, u32 index);
std::vector<u32> ParticleCapacities(const Particles& particles); // every emitter's, in one pass over them
inline constexpr u32 kMaxParticleCapacity = 1u << 22;
inline constexpr u32 kParticleShotSlots = 1024;    // of an emitter that only gives shots and names no capacity
inline constexpr u32 kMaxParticleSlots = 1u << 26; // of all emitters: their states fill the largest buffer, 2 GiB
// Of all emitters whose bodies the description does not place: each body is an instance of the scene, each mesh a shape
// numbered in 16 bits among the placed ones'.
inline constexpr u32 kMaxParticleBodies = 1u << 20;
inline constexpr u32 kMaxParticleMeshes = 1u << 15;

// What is wrong with a description, empty when nothing is (ValidateSceneParticles asks, SceneDesc.h).
std::string ValidateParticles(const Particles& particles, u32 meshes, u32 materials);

// A gas's cells: `resolution` along its box's longest side, each side at least 4 (cellSize: metres).
void ParticleGasCells(const ParticleGas& gas, u32& x, u32& y, u32& z, float& cellSize);

// A steady source for gas `index` of the description: a stream of short-lived particles that show nothing of their own,
// within `radius` metres of `position` adding `rate` to the gas's density per second at their centre (less towards the
// edge) and `heat` to its heat, and driving it at `velocity` (at rest: they hold it still).
ParticleEmitter MakeGasSource(const ParticleGas& gas, u32 index, float3 position, float radius = 0.5f,
                              float rate = 1.0f, float heat = 1.0f, float3 velocity = {});

// The rotation taking +y to `direction` (any length but 0), after a turn of `degrees` about it, as a quaternion.
float4 ParticleTurn(float3 direction, float degrees);

// An emitter as the simulation's shaders read it. Its place in the pool, its curves' and its gas's are the caller's.
gpu::ParticleEmitterData MakeParticleEmitterData(const ParticleEmitter& emitter, u32 index);

// Its look: what stays the same, and over its life kParticleCurveSamples samples, the first at its birth, the last at
// its end.
gpu::ParticleLookData MakeParticleLookData(const ParticleEmitter& emitter);
void MakeParticleCurve(const ParticleEmitter& emitter, std::span<gpu::ParticleCurveSample> samples);

} // namespace air::renderer
