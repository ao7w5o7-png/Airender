#include "ParticleSchedule.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace air::particle_cpu
{
using namespace air::gpu;
#include "air/renderer/shader/ParticleStep.hlsli"
} // namespace air::particle_cpu

namespace air::renderer
{

namespace
{

constexpr double kForever = std::numeric_limits<double>::infinity();
constexpr u32 kPartsPerLife = 32; // how finely a ring knows when its births end
constexpr u32 kMaxRounds = 16;    // of an emitter's emission, and of a burst, in one step

bool IsBody(const ParticleEmitter& e)
{
    return e.look == ParticleLook::Mesh;
}

bool BringsGas(const ParticleEmitter& e)
{
    return e.gas >= 0 && (e.gasDensity != 0.0f || e.gasHeat != 0.0f || e.gasPush > 0.0f);
}

// Bodies the description placed: they are there from the start, and stay.
bool IsPlaced(const ParticleEmitter& e)
{
    return IsBody(e) && e.instanceCount > 0;
}

double Life(const ParticleEmitter& e)
{
    return e.lifetime.max > 0.0f && !IsPlaced(e) ? double(e.lifetime.max) : kForever;
}

// How long after its time a particle still counts as living. The GPU adds up its age step by step, a little less than
// the clock says (each sum is off by up to 6e-8 of it, always to the same side where the steps are alike), and has to
// see it end: births may wait for that (ParticleEmitter::hitAtEnd), and a body would be left lying in the scene.
double Margin(const ParticleEmitter& e)
{
    const double life = double(e.lifetime.max);
    return IsBody(e) ? 0.1 + 0.005 * life : 0.001 + 1e-4 * life * life; // (enough for 1,600 steps a second)
}

// The slots an emitter born at others' hits needs: one for every birth at a hit of every slot of theirs.
u64 HitSlots(const Particles& particles, u32 emitter, const auto& capacityOf)
{
    u64 slots = 0;
    for (u32 i = 0; i < u32(particles.emitters.size()); ++i)
    {
        const ParticleEmitter& other = particles.emitters[i];
        slots += other.hits > 0 && other.hitEmitter == i32(emitter) ? u64(capacityOf(i)) * other.hits : 0;
    }
    return slots;
}

// Every emitter after those its births follow: its parent, and those that hit for it.
std::vector<u32> BirthOrder(const Particles& particles)
{
    const u32 count = u32(particles.emitters.size());
    std::vector<u32> order;
    order.reserve(count);
    std::vector<u8> seen(count, 0);
    const auto visit = [&](auto&& self, u32 i) -> void
    {
        if (seen[i] != 0)
        {
            return;
        }
        seen[i] = 1;
        if (particles.emitters[i].parent >= 0)
        {
            self(self, u32(particles.emitters[i].parent));
        }
        for (u32 j = 0; j < count; ++j)
        {
            if (particles.emitters[j].hits > 0 && particles.emitters[j].hitEmitter == i32(i))
            {
                self(self, j);
            }
        }
        order.push_back(i);
    };
    for (u32 i = 0; i < count; ++i)
    {
        visit(visit, i);
    }
    return order;
}

constexpr u32 kNoEmitter = ~0u;

bool SamePose(const ParticleEmitter& a, const ParticleEmitter& b)
{
    return a.position == b.position && a.direction == b.direction && a.turn == b.turn;
}

// Whether they are the same but for where they are, their names with `renamed`, and the numbers of the emitters they go
// by.
bool Alike(const ParticleEmitter& a, const ParticleEmitter& b, bool renamed = false)
{
    if ((a.name != b.name && !renamed) || (a.parent < 0) != (b.parent < 0) || (a.hitEmitter < 0) != (b.hitEmitter < 0))
    {
        return false;
    }
    ParticleEmitter c = b;
    c.name = a.name;
    c.position = a.position;
    c.direction = a.direction;
    c.turn = a.turn;
    c.parent = a.parent;
    c.hitEmitter = a.hitEmitter;
    return c == a;
}

} // namespace

std::vector<u32> ParticleSchedule::Match(const Particles& particles, const std::vector<u32>& order) const
{
    const std::vector<ParticleEmitter>& before = mParticles.emitters;
    const std::vector<ParticleEmitter>& now = particles.emitters;
    const u32 count = u32(before.size());
    std::vector<u32> match(now.size(), kNoEmitter);
    if (std::ranges::count_if(before, IsBody) == std::ranges::count_if(now, IsBody))
    {
        u32 was = 0;
        for (u32 i = 0; i < u32(now.size()); ++i)
        {
            if (IsBody(now[i]))
            {
                while (!IsBody(before[was]))
                {
                    ++was;
                }
                match[i] = now[i].seed == before[was].seed ? was : kNoEmitter;
                ++was;
            }
        }
    }
    // The others by generations: which of those born at another's particles they may be hangs on whom that one is.
    std::vector<u32> generation(now.size(), 0);
    u32 generations = 1;
    for (const u32 i : order)
    {
        if (now[i].parent >= 0)
        {
            generation[i] = generation[size_t(now[i].parent)] + 1;
            generations = std::max(generations, generation[i] + 1);
        }
    }
    std::vector<u8> taken(count, 0);
    const auto find = [&](u32 of, const auto& fits)
    {
        for (const u32 i : order)
        {
            const ParticleEmitter& e = now[i];
            for (u32 k = 0; k < count && generation[i] == of && match[i] == kNoEmitter && !IsBody(e); ++k)
            {
                const u32 was = (i + k) % count; // most are where they were, or a few further on
                const ParticleEmitter& w = before[was];
                const bool parents =
                    e.parent < 0 ? w.parent < 0 : w.parent >= 0 && match[size_t(e.parent)] == u32(w.parent);
                if (taken[was] == 0 && !IsBody(w) && e.seed == w.seed && parents && fits(i, was))
                {
                    match[i] = was;
                    taken[was] = 1;
                }
            }
        }
    };
    const auto stayed = [&](u32 i, u32 was) { return SamePose(now[i], before[was]) && Alike(now[i], before[was]); };
    const auto moved = [&](u32 i, u32 was) { return mRings[was].carried && Alike(now[i], before[was]); };
    const auto edited = [&](u32 i, u32 was)
    {
        // (Where others came or went at the same time, its number alone says little.)
        const bool here = SamePose(now[i], before[was]) || mRings[was].carried;
        const bool numbered = i == was && (now.size() == before.size() || (here && now[i].look == before[was].look));
        return now[i].name == before[was].name ? numbered || (here && !now[i].name.empty())
                                               : numbered && here && Alike(now[i], before[was], true);
    };
    for (u32 of = 0; of < generations; ++of)
    {
        find(of, stayed);
        find(of, moved);
        find(of, edited);
    }
    return match;
}

bool ParticleSchedule::Set(const Particles& particles, std::span<const u32> bodies)
{
    const u32 count = u32(particles.emitters.size());
    // An emitter keeps a ring that is large enough and not much too large: a value edited at runtime does not start
    // everything again.
    std::vector<Ring> rings(count);
    u32 slots = 0;
    u32 bodySlots = 0;
    std::vector<u32> fixed(count, 0); // the bodies'
    size_t body = 0;
    for (u32 i = 0; i < count; ++i)
    {
        fixed[i] = IsBody(particles.emitters[i]) && body < bodies.size() ? bodies[body++] : 0;
    }
    std::vector<u32> order = BirthOrder(particles);
    const std::vector<u32> match = Match(particles, order);
    const std::vector<u32> capacities = ParticleCapacities(particles);
    for (const u32 i : order) // (those that hit for an emitter have theirs before it)
    {
        const ParticleEmitter& e = particles.emitters[i];
        const u64 forHits = HitSlots(particles, i, [&](u32 j) { return rings[j].capacity; });
        u32 capacity = fixed[i];
        if (capacity == 0)
        {
            capacity = std::max(capacities[i], u32(std::min<u64>(forHits, kMaxParticleCapacity)));
            const u32 had = match[i] != kNoEmitter ? mRings[match[i]].capacity : 0;
            if (e.capacity == 0 && e.instanceCount == 0 && had >= capacity && had / 4 <= capacity)
            {
                capacity = had;
            }
        }
        rings[i].capacity = capacity;
    }
    for (u32 i = 0; i < count; ++i)
    {
        u32& pool = IsBody(particles.emitters[i]) ? bodySlots : slots;
        rings[i].firstSlot = pool;
        AIR_CHECK(pool + rings[i].capacity > pool,
                  "the particle emitters' capacities add up to more slots than 32 bits count");
        pool += rings[i].capacity;
    }
    AIR_CHECK(slots + bodySlots >= slots, "the particles' and bodies' slots add up to more than 32 bits count");
    bool same = mRings.size() == count && count > 0;
    for (u32 i = 0; i < count; ++i)
    {
        rings[i].firstSlot += IsBody(particles.emitters[i]) ? slots : 0;
        same = same && match[i] == i && mRings[i].capacity == rings[i].capacity &&
               mRings[i].firstSlot == rings[i].firstSlot;
    }
    std::vector<u8> atHits(count, 0);
    for (const ParticleEmitter& e : particles.emitters)
    {
        if (e.hits > 0 && e.hitEmitter >= 0)
        {
            atHits[size_t(e.hitEmitter)] = 1;
        }
    }
    same = same && atHits == mAtHits;
    std::vector<float> young(count, 0.0f);
    for (const ParticleEmitter& e : particles.emitters)
    {
        if (e.parent >= 0)
        {
            young[size_t(e.parent)] = std::max(young[size_t(e.parent)], e.parentAge);
        }
    }
    for (u32 i = 0; i < count && same; ++i)
    {
        GoOn(mRings[i], mParticles.emitters[i], particles.emitters[i], young[i] != mYoung[i]);
    }
    mKept.clear();
    if (!same)
    {
        Keep(particles, match, atHits, young, rings);
        mRings = std::move(rings);
        mSlots = slots;
        mBodySlots = bodySlots;
        mWarmUp = 0.0f;
        for (u32 i = 0; i < count; ++i)
        {
            const ParticleEmitter& e = particles.emitters[i];
            mWarmUp = e.enabled && !mRings[i].started ? std::max(mWarmUp, e.warmUp) : mWarmUp;
        }
    }
    mParticles = particles;
    mOrder = std::move(order);
    mAtHits = std::move(atHits);
    mYoung = std::move(young);
    mBirthList.clear();
    mBirths = 0;
    mBodyEvents = {};

    // How many hits lie between an emitter and one that is born of none: the deepest step first.
    mStages.assign(count, 0);
    mStageCount = 1;
    for (const u32 i : mOrder)
    {
        for (u32 j = 0; j < count && mAtHits[i] != 0; ++j)
        {
            if (mParticles.emitters[j].hits > 0 && mParticles.emitters[j].hitEmitter == i32(i))
            {
                mStages[i] = std::max(mStages[i], mStages[j] + 1);
            }
        }
        mStageCount = std::max(mStageCount, mStages[i] + 1);
    }
    for (u32& stage : mStages)
    {
        stage = mStageCount - 1 - stage;
    }

    mData.resize(count);
    mLooks.resize(count);
    std::vector<u32> hitSlots(count, 0);
    for (u32 i = 0; i < count; ++i)
    {
        const ParticleEmitter& e = mParticles.emitters[i];
        gpu::ParticleEmitterData& d = mData[i];
        d = MakeParticleEmitterData(e, i);
        d.firstSlot = mRings[i].firstSlot;
        d.capacity = mRings[i].capacity;
        d.curves = i * gpu::kParticleCurveSamples;
        d.gas = e.gas >= 0 ? u32(e.gas) : gpu::kParticleNone;
        if (d.hits != 0)
        {
            u32& next = hitSlots[size_t(e.hitEmitter)];
            d.hitSlot = next;
            next += d.capacity * (d.hits & 0xFFu);
            d.hits &= mParticles.emitters[size_t(e.hitEmitter)].enabled ? ~0u : ~0xFFu;
        }
        mLooks[i] = MakeParticleLookData(e);
    }
    return !same;
}

void ParticleSchedule::GoOn(Ring& ring, const ParticleEmitter& was, const ParticleEmitter& e, bool young) const
{
    if (young)
    {
        // What was born before counts as old: its trails end with the change.
        ring.young.clear();
        ring.grown = ring.births;
    }
    const double before = Life(was);
    const double life = Life(e);
    if (life == before)
    {
        return;
    }
    // The living take the new lifetime at once: from their births on, and where these are not known any more from now
    // on. Those it ends are in the next step's runs still, which clear their slots.
    if (life < kForever && before < kForever)
    {
        for (Part& part : ring.parts)
        {
            part.first = std::max(part.first + life - before, mTime);
            part.until = std::max(part.until + life - before, mTime);
        }
    }
    else
    {
        ring.parts.clear();
        if (life < kForever && ring.births > ring.oldest)
        {
            ring.parts.push_back({.end = ring.births, .first = mTime, .until = mTime + life});
        }
    }
    ring.hitUntil = ring.hitUntil > mTime ? mTime + life : ring.hitUntil;
}

void ParticleSchedule::Keep(const Particles& particles, const std::vector<u32>& match, const std::vector<u8>& atHits,
                            const std::vector<float>& young, std::vector<Ring>& rings)
{
    // The shots still to come go along with their emitters, whether these have begun or not.
    std::vector<u32> now(mParticles.emitters.size(), kNoEmitter);
    for (u32 i = 0; i < u32(rings.size()); ++i)
    {
        const u32 was = match[i];
        if (was != kNoEmitter && atHits[i] == 0)
        {
            now[was] = i;
        }
    }
    for (ParticleShot& shot : mShots)
    {
        shot.emitter = shot.emitter < now.size() ? now[shot.emitter] : kNoEmitter;
    }
    std::erase_if(mShots, [](const ParticleShot& shot) { return shot.emitter == kNoEmitter; });
    for (u32 i = 0; i < u32(rings.size()); ++i)
    {
        const u32 was = match[i];
        if (was == kNoEmitter || !mRings[was].started || mAtHits[was] != atHits[i])
        {
            continue;
        }
        const ParticleEmitter& e = particles.emitters[i];
        const u32 firstSlot = rings[i].firstSlot;
        const u32 capacity = rings[i].capacity;
        const Window alive = Alive(was);
        Ring r = mRings[was];
        if (capacity != r.capacity)
        {
            if (atHits[i] != 0 || IsBody(e))
            {
                continue;
            }
            // The k-th birth lies in slot k of the ring, going round: what lives moves to where that is in the new one.
            const u64 oldest = std::max(r.births - alive.count, r.births > capacity ? r.births - capacity : 0u);
            for (u64 k = oldest; k < r.births;)
            {
                const u32 from = u32(k % r.capacity);
                const u32 to = u32(k % capacity);
                const u32 run = u32(std::min<u64>(r.births - k, std::min(r.capacity - from, capacity - to)));
                mKept.push_back({.from = r.firstSlot + from, .to = firstSlot + to, .count = run});
                k += run;
            }
            r.oldest = std::max(r.oldest, oldest); // (those before have no slot in it, though it had room for them)
        }
        else
        {
            mKept.push_back({.from = r.firstSlot, .to = firstSlot, .count = capacity});
        }
        r.firstSlot = firstSlot;
        r.capacity = capacity;
        GoOn(r, mParticles.emitters[was], e, young[i] != mYoung[was]);
        rings[i] = std::move(r);
    }
}

void ParticleSchedule::Place(u32 emitter, float3 position, float3 direction, float turn, bool jumps)
{
    if (emitter >= mParticles.emitters.size())
    {
        return;
    }
    ParticleEmitter& e = mParticles.emitters[emitter];
    e.position = position;
    e.direction = direction;
    e.turn = turn;
    mRings[emitter].jumps = mRings[emitter].jumps || jumps;
    mRings[emitter].carried = true;
}

ParticleSchedule::Window ParticleSchedule::Alive(u32 emitter) const
{
    const Ring& r = mRings[emitter];
    if (mAtHits[emitter] != 0)
    {
        return {0, r.hitUntil + Margin(mParticles.emitters[emitter]) > mTime ? r.capacity : 0u};
    }
    const u64 oldest = std::max(r.oldest, r.births > r.capacity ? r.births - r.capacity : 0u);
    return {u32(oldest % r.capacity), u32(r.births - oldest)};
}

ParticleSchedule::Window ParticleSchedule::ParentsAlive(const ParticleEmitter& child) const
{
    const u32 emitter = u32(child.parent);
    const Ring& r = mRings[emitter];
    if (mAtHits[emitter] != 0)
    {
        return r.readable ? Alive(emitter) : Window{}; // (else its slots are cleared while the children read)
    }
    // Neither its births of this step, written while the children read, nor what they are written over.
    u64 oldest = std::max(r.oldest, r.births > r.capacity ? r.births - r.capacity : 0u);
    if (child.parentAge > 0.0f)
    {
        oldest = std::max(oldest, r.grown);
        for (const Part& part : r.young)
        {
            if (part.until + double(child.parentAge) > mTime)
            {
                break;
            }
            oldest = std::max(oldest, part.end);
        }
    }
    return {u32(oldest % r.capacity), u32(r.before > oldest ? r.before - oldest : 0u)};
}

// Births up to number `end`, the first over at `first` and the last at `until`: with those before where they end no
// more than `apart` later.
void ParticleSchedule::AddPart(std::vector<Part>& parts, u64 end, double first, double until, double apart)
{
    if (!parts.empty() && until <= parts.back().first + apart)
    {
        parts.back().end = end;
        parts.back().until = std::max(parts.back().until, until);
        return;
    }
    parts.push_back({.end = end, .first = first, .until = until});
}

// Drops those that are over at `time`; `oldest`: the first birth of the rest.
void ParticleSchedule::EndParts(std::vector<Part>& parts, u64& oldest, double time)
{
    size_t over = 0;
    while (over < parts.size() && parts[over].until <= time)
    {
        oldest = std::max(oldest, parts[over].end);
        ++over;
    }
    parts.erase(parts.begin(), parts.begin() + std::ptrdiff_t(over));
}

void ParticleSchedule::AddBirths(u32 emitter, u64 count, double oldest, double youngest, const ParticleShot* shot)
{
    const ParticleEmitter& e = mParticles.emitters[emitter];
    Ring& ring = mRings[emitter];
    if (count == 0 || IsPlaced(e))
    {
        return;
    }
    Birth birth{.batch = {},
                .first = ring.births,
                .count = count,
                .oldest = oldest,
                .youngest = youngest,
                .position = ring.position,
                .from = ring.from};
    gpu::ParticleBatch& b = birth.batch;
    b.emitter = emitter;
    b.turn = ring.turn;
    b.velocity = ring.velocity;
    b.strength = 1.0f;
    b.parent = gpu::kParticleNone;
    b.scale = gpu::kParticleScaleOne << gpu::kParticleScaleShift;
    if (shot)
    {
        birth.position = birth.from = WorldPosition{} + shot->position;
        b.turn = ParticleTurn(shot->direction, e.turn);
        b.velocity = shot->velocity;
        b.strength = shot->strength;
        const float steps = std::round(4.0f * std::log2(std::max(shot->size, 1e-3f)));
        b.scale = u32(std::clamp(float(gpu::kParticleScaleOne) + steps, 0.0f, 31.0f)) << gpu::kParticleScaleShift;
    }
    else if (e.parent >= 0)
    {
        const Window parents = ParentsAlive(e);
        if (parents.count == 0)
        {
            return;
        }
        b.parent = u32(e.parent);
        b.parentFirst = parents.first;
        b.parentCount = parents.count;
        b.parentAge = e.parentAge > 0.0f ? e.parentAge : gpu::kParticleForever;
    }
    mBirthList.push_back(birth);
    ring.births += count;
    // When they are over (their shares of a stream may reach out of the step, they do not).
    const double first = mTime - std::clamp(oldest, 0.0, mSeconds);
    const double last = mTime - std::clamp(youngest, 0.0, mSeconds);
    const double life = Life(e);
    if (life < kForever)
    {
        AddPart(ring.parts, ring.births, first + life, last + life, life / kPartsPerLife);
    }
    if (mYoung[emitter] > 0.0f)
    {
        AddPart(ring.young, ring.births, first, last, double(mYoung[emitter]) / kPartsPerLife);
    }
}

void ParticleSchedule::FinishBirths()
{
    mBirths = 0;
    for (Birth& birth : mBirthList)
    {
        gpu::ParticleBatch& b = birth.batch;
        const Ring& ring = mRings[b.emitter];
        const u64 oldest = ring.births > ring.capacity ? ring.births - ring.capacity : 0;
        if (birth.first < oldest)
        {
            const u64 over = std::min(oldest - birth.first, birth.count);
            birth.oldest += (birth.youngest - birth.oldest) * (double(over) / double(birth.count));
            birth.first += over;
            birth.count -= over;
        }
        b.first = u32(birth.first % ring.capacity);
        b.count = u32(birth.count);
        b.oldest = float(birth.oldest);
        b.youngest = float(birth.youngest);
        b.seed = particle_cpu::ParticleFirstSeed(mData[b.emitter].seed, u32(birth.first));
        b.parentNext = b.parentCount > 0 ? u32(birth.first % b.parentCount) : 0;
        mBirths += mAtHits[b.emitter] == 0 ? b.count : 0; // (those' slots are cleared by one)
    }
    std::erase_if(mBirthList, [](const Birth& birth) { return birth.count == 0; });
}

void ParticleSchedule::Stream(u32 emitter, Flow& flow, double rate, double from, double to)
{
    if (!(rate > 0.0) || !(from > to))
    {
        return;
    }
    // Birth k falls somewhere between k and k + 1, as far as its seed says (ParticleBirthAge): of the last one that has
    // to be known here, whether it is still to come.
    const double end = flow.phase + rate * (from - to);
    double next = std::max(std::floor(end), flow.births);
    const u32 number = u32(mRings[emitter].births + u64(next - flow.births));
    const u32 seed = particle_cpu::ParticleSeed(particle_cpu::ParticleFirstSeed(mData[emitter].seed, number), 0) |
                     (gpu::kParticleScaleOne << gpu::kParticleScaleShift);
    next += next + double(particle_cpu::ParticleRandom(seed, particle_cpu::kParticleRandomAge)) < end ? 1.0 : 0.0;
    if (next > flow.births)
    {
        AddBirths(emitter, u64(next - flow.births), to + (end - flow.births) / rate, to + (end - next) / rate);
    }
    flow = {.phase = end, .births = next};
}

void ParticleSchedule::StepEmitter(u32 emitter, double seconds)
{
    const ParticleEmitter& e = mParticles.emitters[emitter];
    Ring& ring = mRings[emitter];
    ring.from = ring.position;
    ring.position = WorldPosition{} + e.position;
    if (ring.jumps)
    {
        ring.from = ring.position;
        ring.jumps = false;
    }
    const float3 way = (ring.position - ring.from).ToFloat();
    ring.velocity = seconds > 0.0 ? way * float(1.0 / seconds) : float3{};
    ring.turn = ParticleTurn(e.direction, e.turn);
    ring.churn += seconds * double(e.eddies) * double(e.eddyRate) / std::max(double(e.eddySize), 1e-3);
    if (IsPlaced(e))
    {
        ring.births = ring.capacity;
        return;
    }

    if (mAtHits[emitter] != 0)
    {
        for (size_t j = 0; j < mParticles.emitters.size(); ++j)
        {
            const ParticleEmitter& other = mParticles.emitters[j];
            if (e.enabled && other.hits > 0 && other.hitEmitter == i32(emitter) && Alive(u32(j)).count > 0)
            {
                ring.hitUntil = std::max(ring.hitUntil, mTime + Life(e));
            }
        }
        if (!ring.cleared && ring.hitUntil > mTime)
        {
            // Births that are over before they are born: every slot holds a particle that is none.
            Birth birth{.batch = {},
                        .count = ring.capacity,
                        .oldest = double(gpu::kParticleGone),
                        .youngest = double(gpu::kParticleGone),
                        .position = ring.position,
                        .from = ring.from};
            birth.batch.emitter = emitter;
            birth.batch.turn = ring.turn;
            birth.batch.parent = gpu::kParticleNone;
            mBirthList.push_back(birth);
            ring.cleared = true;
        }
        return;
    }
    if (!e.enabled)
    {
        return;
    }
    const double start = ring.clock;
    const double end = start + seconds;
    ring.clock = end;
    double per = 1.0; // those born at another's particles: for each that lives
    if (e.parent >= 0)
    {
        per = double(ParentsAlive(e).count);
    }
    const double duration = e.duration > 0.0f ? double(e.duration) : kForever;
    const double period = e.duration > 0.0f && e.repeat >= 0.0f ? double(e.duration) + double(e.repeat) : 0.0;
    double round = period > 0.0 ? std::max(std::floor((start - double(e.delay)) / period), 0.0) : 0.0;
    for (u32 n = 0; n < kMaxRounds; ++n, round += 1.0)
    {
        const double begins = double(e.delay) + period * round;
        const double ends = begins + duration;
        if (begins >= end)
        {
            break;
        }
        const double from = std::max(start, begins);
        const double to = std::min(end, ends);
        if (to > from)
        {
            Stream(emitter, ring.stream, double(e.rate) * per, end - from, end - to);
            if (e.perMetre > 0.0f)
            {
                const double metres = double(hlsl::length(way));
                Stream(emitter, ring.trail, double(e.perMetre) * metres / seconds, end - from, end - to);
            }
        }
        for (const ParticleBurst& burst : e.bursts)
        {
            double at = begins + double(burst.at);
            if (burst.every > 0.0f && at < start)
            {
                at += std::ceil((start - at) / double(burst.every)) * double(burst.every);
            }
            for (u32 k = 0; k < kMaxRounds && at < end && at < ends; ++k)
            {
                if (at >= start)
                {
                    AddBirths(emitter, u64(double(burst.count) * per), end - at, end - at);
                }
                if (!(burst.every > 0.0f))
                {
                    break;
                }
                at += double(burst.every);
            }
        }
        if (!(period > 0.0))
        {
            break;
        }
    }
}

void ParticleSchedule::Step(double seconds, double left)
{
    mBirthList.clear();
    mBirths = 0;
    for (Ring& ring : mRings)
    {
        // What was over when the step began.
        const size_t i = size_t(&ring - mRings.data());
        EndParts(ring.parts, ring.oldest, mTime - Margin(mParticles.emitters[i]));
        EndParts(ring.young, ring.grown, mTime - double(mYoung[i]));
        ring.before = ring.births;
        ring.readable = ring.cleared;
    }
    const double before = mTime;
    mTime += seconds;
    mSeconds = seconds;
    const auto earlier = [](const ParticleShot& a, const ParticleShot& b) { return a.emitter < b.emitter; };
    if (left <= 0.0 && mShots.size() > 1)
    {
        std::stable_sort(mShots.begin(), mShots.end(), earlier);
    }
    for (const u32 i : mOrder)
    {
        Ring& ring = mRings[i];
        const bool held = mBodiesHeld && IsBody(mParticles.emitters[i]);
        ring.waits = left > 0.0 && (ring.started || double(mParticles.emitters[i].warmUp) < left - 1e-6);
        ring.started = ring.started || (left <= 0.0 && !held);
        if (held || ring.waits)
        {
            Wait(ring, seconds);
            continue;
        }
        StepEmitter(i, seconds);
        if (left <= 0.0 && !mShots.empty() && mAtHits[i] == 0)
        {
            // (before what is born at its particles chooses them: a shot may take their slots)
            const auto [first, last] =
                std::equal_range(mShots.begin(), mShots.end(), ParticleShot{.emitter = i}, earlier);
            for (auto shot = first; shot != last; ++shot)
            {
                AddBirths(i, shot->count, seconds, seconds, &*shot);
            }
        }
    }
    if (left <= 0.0)
    {
        const auto waits = [&](const ParticleShot& shot)
        { return mBodiesHeld && shot.emitter < mRings.size() && IsBody(mParticles.emitters[shot.emitter]); };
        std::erase_if(mShots, [&](const ParticleShot& shot) { return !waits(shot); });
    }
    FinishBirths();
    NoteBodies(before);
}

void ParticleSchedule::Wait(Ring& ring, double seconds)
{
    for (std::vector<Part>* parts : {&ring.parts, &ring.young})
    {
        for (Part& part : *parts)
        {
            part.first += seconds;
            part.until += seconds;
        }
    }
    ring.hitUntil += seconds;
}

void ParticleSchedule::NoteBodies(double before)
{
    mBodyEvents = {};
    if (mBodiesHeld)
    {
        return;
    }
    for (u32 i = 0; i < u32(mRings.size()); ++i)
    {
        const ParticleEmitter& e = mParticles.emitters[i];
        const Ring& r = mRings[i];
        if (!IsBody(e) || Alive(i).count == 0)
        {
            continue;
        }
        const double margin = Margin(e);
        mBodyEvents.births += u32(std::min<u64>(r.births - r.before, r.capacity));
        mBodyEvents.atHits = mBodyEvents.atHits || mAtHits[i] != 0;
        mBodyEvents.changes = mBodyEvents.changes || (r.births > r.before && !IsPlaced(e)) || mAtHits[i] != 0;
        for (const Part& part : r.parts)
        {
            mBodyEvents.changes =
                mBodyEvents.changes || (part.first - margin <= mTime && part.until + margin >= before);
        }
        mBodyEvents.ages = mBodyEvents.ages || Life(e) < kForever || !e.sizeCurve.keys.empty();
    }
}

void ParticleSchedule::Hold()
{
    mBirthList.clear();
    mBirths = 0;
    mBodyEvents = {};
    for (Ring& ring : mRings)
    {
        ring.waits = false;
    }
}

void ParticleSchedule::AddRuns(ParticleTables& tables, ParticleSection& section, bool (*wanted)(const ParticleEmitter&),
                               std::optional<u32> stage, bool every) const
{
    section = {.first = u32(tables.runs.size())};
    for (u32 i = 0; i < u32(mRings.size()); ++i)
    {
        const bool here = wanted(mParticles.emitters[i]) && (!stage || *stage == mStages[i]) && !mRings[i].waits;
        const Window w = !here ? Window{} : every ? Window{0, mRings[i].capacity} : Alive(i);
        const u32 head = std::min(w.count, mRings[i].capacity - w.first);
        for (const auto& [first, count] : {std::pair{w.first, head}, std::pair{0u, w.count - head}})
        {
            if (count > 0)
            {
                tables.runs.push_back(
                    {.emitter = i, .first = mRings[i].firstSlot + first, .count = count, .firstGroup = section.groups});
                section.groups += (count + gpu::kParticleGroup - 1) / gpu::kParticleGroup;
                section.particles += count;
                ++section.count;
            }
        }
    }
}

void ParticleSchedule::MakeTables(const WorldPosition& origin, float3 camera, bool everyBody,
                                  ParticleTables& tables) const
{
    tables.emitters = mData;
    tables.looks = mLooks;
    for (size_t i = 0; i < mData.size(); ++i)
    {
        const ParticleEmitter& e = mParticles.emitters[i];
        const Ring& r = mRings[i];
        gpu::ParticleEmitterData& d = tables.emitters[i];
        d.eddyChurn = float(r.churn);
        if (e.eddies > 0.0f)
        {
            const auto shift = [&](double at)
            { return float(std::fmod(at * double(d.eddyWave), double(particle_cpu::kParticleEddyPeriod))); };
            d.eddyShift = {shift(origin.x), shift(origin.y), shift(origin.z)};
        }
        d.ground = float(r.position.y - origin.y) - e.ground;
        const bool wraps = (d.flags & gpu::kParticleWrap) != 0u;
        d.centre = wraps ? camera + e.position : (r.position - origin).ToFloat();
        if (r.births - r.before > r.capacity)
        {
            // More births in a step than there are slots (a long one's, of a warm-up): what is left of them brings its
            // gas what all of them would.
            const float more = float(double(r.births - r.before) / double(r.capacity));
            d.gasDensity *= more;
            d.gasHeat *= more;
            d.gasPush *= more;
        }
    }
    tables.forces.clear();
    for (const ParticleForce& f : mParticles.forces)
    {
        if (!f.enabled || !(f.radius > 0.0f))
        {
            continue;
        }
        const float length = hlsl::length(f.axis);
        tables.forces.push_back({.position = (WorldPosition{} + f.position - origin).ToFloat(),
                                 .radius = f.radius,
                                 .axis = length > 0.0f ? f.axis * (1.0f / length) : float3{0.0f, 1.0f, 0.0f},
                                 .strength = f.strength,
                                 .type = u32(f.type),
                                 .core = std::max(f.core, 1e-3f),
                                 .lift = f.lift,
                                 .pull = f.pull});
    }
    tables.batches.clear();
    for (const bool bodies : {false, true})
    {
        ParticleSection& section = bodies ? tables.bodyBirths : tables.births;
        section = {.first = u32(tables.batches.size())};
        for (const Birth& birth : mBirthList)
        {
            const ParticleEmitter& e = mParticles.emitters[birth.batch.emitter];
            if (IsBody(e) != bodies)
            {
                continue;
            }
            gpu::ParticleBatch& b = tables.batches.emplace_back(birth.batch);
            b.firstGroup = section.groups;
            b.position = (birth.position - origin).ToFloat();
            b.from = (birth.from - origin).ToFloat();
            if ((mData[birth.batch.emitter].flags & gpu::kParticleWrap) != 0) // it goes where the camera goes
            {
                b.position = b.from = camera + e.position;
                b.velocity = float3{};
            }
            section.groups += (b.count + gpu::kParticleGroup - 1) / gpu::kParticleGroup;
            section.particles += b.count;
            ++section.count;
        }
    }
    tables.runs.clear();
    tables.stages.assign(mStageCount, {});
    for (u32 i = 0; i < mStageCount; ++i)
    {
        AddRuns(tables, tables.stages[i].flying, [](const ParticleEmitter& e) { return !IsBody(e) && !e.collide; }, i);
        AddRuns(
            tables, tables.stages[i].colliding, [](const ParticleEmitter& e) { return !IsBody(e) && e.collide; }, i);
        AddRuns(tables, tables.stages[i].bodies, [](const ParticleEmitter& e) { return IsBody(e); }, i, everyBody);
    }
    AddRuns(tables, tables.drawn, [](const ParticleEmitter& e) { return !IsBody(e) && e.look != ParticleLook::Gas; });
    AddRuns(tables, tables.shading,
            [](const ParticleEmitter& e) { return !IsBody(e) && e.look != ParticleLook::Gas && e.shadow > 0.0f; });
    AddRuns(tables, tables.smoking, [](const ParticleEmitter& e) { return !IsBody(e) && BringsGas(e); });
    tables.gasesFed = tables.gasesCarry = 0;
    for (u32 i = 0; i < u32(mRings.size()); ++i)
    {
        const ParticleEmitter& e = mParticles.emitters[i];
        if (e.gas >= 0 && !mRings[i].waits && Alive(i).count > 0)
        {
            tables.gasesFed |= !IsBody(e) && BringsGas(e) ? 1u << e.gas : 0u;
            const bool plate = IsBody(e) && e.body == ParticleBody::Plate; // whose drag is its own (LeafStep.hlsli)
            tables.gasesCarry |= plate || e.drag > 0.0f || e.dragSquared > 0.0f ? 1u << e.gas : 0u;
        }
    }
}

gpu::ParticleShadeData MakeParticleShade(const WorldPosition& origin, float3 camera, float3 forward, float3 sun,
                                         u32 depths)
{
    constexpr float kShadeCell = 0.125f; // metres: the finest cells
    gpu::ParticleShadeData s{};
    s.sun = hlsl::normalize(sun);
    s.right = hlsl::normalize(
        hlsl::cross(std::abs(s.sun.y) < 0.99f ? float3{0.0f, 1.0f, 0.0f} : float3{1.0f, 0.0f, 0.0f}, s.sun));
    s.up = hlsl::cross(s.sun, s.right);
    s.cell = kShadeCell;
    s.depths = depths;
    s.gases = 1.0f;
    const float3 axes[] = {s.right, s.up, s.sun};
    double eye[3];
    double zero[3];  // the render origin along the axes
    double ahead[3]; // from the camera to a level's middle: it stands in the last quarter of the level, looking into it
    for (int k = 0; k < 3; ++k)
    {
        zero[k] = origin.x * double(axes[k].x) + origin.y * double(axes[k].y) + origin.z * double(axes[k].z);
        eye[k] = zero[k] + double(hlsl::dot(camera, axes[k]));
        ahead[k] = 0.25 * double(gpu::kParticleShadeCells) * double(hlsl::dot(forward, axes[k]));
    }
    s.eye = {float(eye[0] - zero[0]), float(eye[1] - zero[1]), float(eye[2] - zero[2]), 0.0f};
    s.ahead = {float(ahead[0]), float(ahead[1]), float(ahead[2]), 0.0f};
    for (u32 level = 0; level < gpu::kParticleShadeLevels; ++level)
    {
        const double cell = double(kShadeCell) * double(1u << (2 * level));
        const double deep = cell * double(gpu::kParticleShadeDeep);
        s.centre[level] = {float(std::round(eye[0] / cell + ahead[0]) * cell - zero[0]),
                           float(std::round(eye[1] / cell + ahead[1]) * cell - zero[1]),
                           float(std::round((eye[2] + ahead[2] * cell) / deep) * deep - zero[2]), 0.0f};
    }
    return s;
}

} // namespace air::renderer
