#pragma once

// The CPU's part in a frame of the particles (ParticleScene, docs/architecture.md §8.44): it counts every emitter's
// births and knows from their lifetimes which slots of its ring may hold a living particle, and hands both to the GPU
// as tables. What it does grows with the emitters, never with their particles.
//
// Births fall on moments of the emitter's own clock (the k-th of a stream between k and k + 1 times 1 / rate seconds,
// where its seed says), not on frames: the same particles are born at the same moments whatever the frame rate.

#include "air/renderer/Camera.h"
#include "air/renderer/Particles.h"
#include "air/renderer/shader/ParticleShadeShared.h"

#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace air::renderer
{

// Entries of a table one dispatch works through (gpu::ParticleConstants): their groups of threads and their particles.
struct ParticleSection
{
    u32 first = 0;
    u32 count = 0;
    u32 groups = 0;
    u32 particles = 0;
};

// Emitters whose steps may share a dispatch: none is born at another's hits. The hits of a stage's particles write into
// the slots of the stages before it, which have taken their step.
struct ParticleStage
{
    ParticleSection flying;    // of runs: what meets no surface,
    ParticleSection colliding; // what does (kParticleCollide),
    ParticleSection bodies;    // and those with meshes, which step before any of the others
};

// Slots of the pools there were whose particles live on in those made anew (ParticleSchedule::Kept): `count` from
// `from` on go to `to`.
struct ParticleSlotCopy
{
    u32 from = 0;
    u32 to = 0;
    u32 count = 0;
    bool operator==(const ParticleSlotCopy&) const = default;
};

struct ParticleTables
{
    std::vector<gpu::ParticleEmitterData> emitters;
    std::vector<gpu::ParticleLookData> looks;
    std::vector<gpu::ParticleForceData> forces;
    std::vector<gpu::ParticleBatch> batches;
    std::vector<gpu::ParticleRun> runs;
    ParticleSection births;     // of batches: the sprites'
    ParticleSection bodyBirths; // and those of bodies with meshes, whose slots lie behind the sprites' in the pool
    std::vector<ParticleStage> stages;       // of runs: the steps, one stage after the other
    ParticleSection drawn;                   // the sprites to draw,
    ParticleSection shading;                 // those of them that cast shadows,
    ParticleSection smoking;                 // what brings something into a gas
    std::vector<gpu::ParticleGasData> gases; // (ParticleGasScene's)
    u32 gasesFed = 0;                        // bit i: some of `smoking` are gas i's,
    u32 gasesCarry = 0;                      // some of the living ride on it
};

// What the last step did to the bodies with meshes, as far as the CPU knows.
struct BodyEvents
{
    bool changes = false; // some may have been born or have died: their instances come and go
    bool ages = false;    // some living ones die one day or change their size with their age: they have to be stepped
    bool atHits = false;  // some are born where others hit, which only the GPU counts,
    u32 births = 0;       // the rest of those born, each at a place of its own
};

class ParticleSchedule
{
public:
    // Takes a description. True: its rings of slots are not those there were (or these are the first): the pools have
    // to be made anew. The emitters that were there before go on in them, with what the slots of Kept() hold; the
    // others start, as those do whose slots cannot be told apart in a ring of another size (births at hits). False:
    // every emitter goes on from where it is.
    // `bodies`: for each emitter with meshes, in their order, how many instances the scene has for it: its slots,
    // whatever the description asks for (none given: as it does).
    bool Set(const Particles& particles, std::span<const u32> bodies = {});
    const Particles& Get() const { return mParticles; }
    // After a Set that returned true: the slots to copy from the pools before it, and whether an emitter goes on.
    std::span<const ParticleSlotCopy> Kept() const { return mKept; }
    bool GoesOn(u32 emitter) const { return mRings[emitter].started; }
    // The slots of the pool: the sprites', and behind them the bodies'.
    u32 Slots() const { return mSlots; }
    u32 BodySlots() const { return mBodySlots; }
    // An emitter's: the first in the pool, and how many.
    std::pair<u32, u32> SlotsOf(u32 emitter) const { return {mRings[emitter].firstSlot, mRings[emitter].capacity}; }

    // Where an emitter is from the next step on: what is born during it is born on the way there, unless it `jumps`.
    void Place(u32 emitter, float3 position, float3 direction, float turn, bool jumps);
    void Emit(const ParticleShot& shot) { mShots.push_back(shot); }
    bool BornAtHits(u32 emitter) const { return emitter < mAtHits.size() && mAtHits[emitter] != 0; }

    // The longest warm-up of an emitter that has yet to start: before their first frame the emitters step through it,
    // each through as much of its end as it asked for.
    float WarmUp() const { return mWarmUp; }
    // `seconds` on. `left`: of a step of the warm-up, how much of it there is from the start of this step on. An
    // emitter that takes no part in such a step (it goes on, or its own warm-up is shorter) waits: its particles are in
    // no run.
    void Step(double seconds, double left = 0.0);
    // A frame that does not step: nothing is born, and the runs hold every emitter's particles.
    void Hold();
    // The bodies wait (until the ground they would fall on is there): none is born, none ages.
    void HoldBodies(bool hold) { mBodiesHeld = hold; }
    BodyEvents Bodies() const { return mBodyEvents; } // of the last step
    // The tables of the last step. `origin`: where the GPU's zero is in the description's coordinates; `camera` is
    // relative to it. `everyBody`: the bodies' runs take in every slot, not only those that may hold a living one.
    void MakeTables(const WorldPosition& origin, float3 camera, bool everyBody, ParticleTables& tables) const;
    u32 Births() const { return mBirths; } // of the last step

private:
    struct Flow // a stream of births: by its rate, or along the emitter's way
    {
        double phase = 0.0;  // how far it has got, in births,
        double births = 0.0; // and how many it gave
    };
    struct Part // births of a ring that end at about the same time
    {
        u64 end = 0;        // the birth after the last of them
        double first = 0.0; // when the first of them is over
        double until = 0.0; // and the last
    };
    struct Ring
    {
        u32 firstSlot = 0;
        u32 capacity = 0;
        u64 births = 0; // so far
        u64 before = 0; // of them, those before the last step
        u64 oldest = 0; // the first that may be alive
        std::vector<Part> parts;
        u64 grown = 0;           // the first that may be young enough for children that want young parents (mYoung)
        std::vector<Part> young; // when those were born, from the oldest on
        double clock = 0.0;      // seconds since it started
        Flow stream;             // by its rate,
        Flow trail;              // and by its way
        double churn = 0.0;      // ParticleEmitterData::eddyChurn
        double hitUntil = -1.0;  // births at others' hits may be alive until then
        bool cleared = false;    // its slots hold no rubbish (births at hits do not come in the ring's order),
        bool readable = false;   // nor did they when the last step began
        bool started = false;    // it has taken a step that was not of a warm-up
        bool waits = false;      // it took no part in the last step, one of a warm-up
        bool jumps = true;
        bool carried = false;   // Place moves it: the description need not say where it is
        WorldPosition position; // at the end of the last step
        WorldPosition from;     // at its start
        float4 turn{0.0f, 0.0f, 0.0f, 1.0f};
        float3 velocity{};
    };
    struct Birth // a batch before it is one (FinishBirths)
    {
        gpu::ParticleBatch batch; // but for what follows from the births' numbers,
        u64 first = 0;            // the first of these,
        u64 count = 0;            // how many they are,
        double oldest = 0.0;      // and their ages (ParticleBatch::oldest and youngest)
        double youngest = 0.0;
        WorldPosition position; // the description's coordinates
        WorldPosition from;
    };
    struct Window
    {
        u32 first = 0; // slot in the ring
        u32 count = 0;
    };
    // For every emitter of `particles` the one of now that it is (~0u: a new one). Those with meshes keep their order
    // and number (FitsBodies). Of the others first those that stayed as they are, whatever comes before them in the
    // list by now, and what is carried, wherever it is; then the edited ones: the one of the same number, or one of the
    // same name that is in the same place. One with another seed is another one, and what is born at others' particles
    // goes on with these. `order`: BirthOrder of `particles`.
    [[nodiscard]] std::vector<u32> Match(const Particles& particles, const std::vector<u32>& order) const;
    // The rings go on in `rings`, those of a pool made anew for `particles`: which slots that keeps is in mKept.
    // `match`: Match of them.
    void Keep(const Particles& particles, const std::vector<u32>& match, const std::vector<u8>& atHits,
              const std::vector<float>& young, std::vector<Ring>& rings);
    // A ring of emitter `was` goes on with what is now emitter `e`; `young`: its children want parents of another age.
    void GoOn(Ring& ring, const ParticleEmitter& was, const ParticleEmitter& e, bool young) const;
    static void Wait(Ring& ring, double seconds);            // what lives in it ages by no step of so many seconds
    Window Alive(u32 emitter) const;                         // after the last step
    Window ParentsAlive(const ParticleEmitter& child) const; // those its births of the last step may be at
    static void AddPart(std::vector<Part>& parts, u64 end, double first, double until, double apart);
    static void EndParts(std::vector<Part>& parts, u64& oldest, double time);
    void StepEmitter(u32 emitter, double seconds);
    // A stream's births between two moments, given in seconds before the end of the step.
    void Stream(u32 emitter, Flow& flow, double rate, double from, double to);
    void AddBirths(u32 emitter, u64 count, double oldest, double youngest, const ParticleShot* shot = nullptr);
    // The births of the step as batches: of an emitter's as many as its ring holds, the last of them, so that no two
    // batches of a dispatch write the same slot.
    void FinishBirths();
    // `stage`: only its emitters' (none: every one's); `every`: with all their slots.
    void AddRuns(ParticleTables& tables, ParticleSection& section, bool (*wanted)(const ParticleEmitter&),
                 std::optional<u32> stage = std::nullopt, bool every = false) const;
    void NoteBodies(double before); // mBodyEvents, after a step that began at `before`

    Particles mParticles;
    std::vector<gpu::ParticleEmitterData> mData; // but for what moves (MakeTables)
    std::vector<gpu::ParticleLookData> mLooks;
    std::vector<Ring> mRings;
    std::vector<u32> mOrder;   // every emitter after those its births follow (its parent, those that hit for it)
    std::vector<u8> mAtHits;   // born at others' hits
    std::vector<float> mYoung; // the longest `parentAge` of an emitter's children; 0: none has one
    std::vector<u32> mStages;  // ParticleTables::stages' index
    u32 mStageCount = 1;
    std::vector<Birth> mBirthList;
    std::vector<ParticleSlotCopy> mKept;
    std::vector<ParticleShot> mShots; // (in a step: by their emitters)
    u32 mSlots = 0;
    u32 mBodySlots = 0;
    u32 mBirths = 0;
    float mWarmUp = 0.0f;
    double mTime = 0.0;    // at the end of the last step,
    double mSeconds = 0.0; // which took so long
    bool mBodiesHeld = false;
    BodyEvents mBodyEvents;
};

// The cells the particles' shadows are summed in (shader/ParticleShadeShared.h) for a camera at `camera`, relative to
// the render origin at `origin`, looking along `forward`, and a sun in the direction `sun`: before the camera, but
// always the same cells of the world, whatever it and the origin do. `depths`: the bindless index of their texture.
gpu::ParticleShadeData MakeParticleShade(const WorldPosition& origin, float3 camera, float3 forward, float3 sun,
                                         u32 depths);

} // namespace air::renderer
