// Particles.Project and Particles.Count (ParticleDrawShared.h): a thread per slot that may hold a living sprite. Those
// the camera sees become splats, each tile a splat goes to counts it, and what they cost is summed up.
#include "ParticleDraw.hlsli"

static const float kSmallest = 0.7f;   // pixels: smaller ones are drawn this large and thinner
static const float kFaintest = 0.004f; // of an optical depth: fainter ones, some are drawn for all

// Where on the screen a place is, seen from the camera.
float2 PixelOf(ParticleDrawFrame d, float3 toView)
{
    float pixels = d.right.w / max(dot(toView, d.forward.xyz), kNearest); // a metre at its depth
    return 0.5f * float2(d.width, d.height) + float2(dot(toView, d.right.xyz), -dot(toView, d.up.xyz)) * pixels;
}

// Adds up what the splats of a wave cost, bin by bin of what each does (CrowdCosts).
void AddCosts(ParticleDrawFrame d, RWByteAddressBuffer counters, ParticleSplat s, float2 axis, uint entries, uint touched)
{
    float each;
    float cost = SplatCost(d, s, axis, each);
    bool faint = s.opacity < kFaint;
    float takes = float(touched) * each;
    takes = faint ? takes : max(takes, float(entries));
    float unit = 1.0f / float(1u << d.costShift);
    float random = ParticleRandom(s.seed, kRandomCost);
    uint3 sums = uint3(uint(takes * unit + random), uint(min(takes / cost, 4.0f) * kCostParts + random),
                       faint ? uint(float(touched) * unit + random) : 0u);
    uint bin = min(firstbithigh(max(uint(cost), 1u)), kCostBins - 1u);
    bool left = true;
    while (left)
    {
        uint its = WaveReadLaneFirst(bin);
        if (its == bin)
        {
            uint3 all = uint3(WaveActiveSum(sums.x), WaveActiveSum(sums.y), WaveActiveSum(sums.z));
            if (WaveIsFirstLane())
            {
                counters.InterlockedAdd((kCounterCosts + bin) * 4u, all.x);
                counters.InterlockedAdd((kCounterCosts + kCostBins + bin) * 4u, all.y);
                if (all.z > 0u)
                {
                    counters.InterlockedAdd(kCounterFaint * 4u, all.z);
                }
            }
            left = false;
        }
    }
}

[numthreads(kParticleGroup, 1, 1)]
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    ParticleDrawFrame d = LoadDrawFrame();
    uint group = ParticleGroupIndex(groupId);
    if (group >= d.groups)
    {
        return;
    }
    ParticleTableData t = SceneTables(d);
    ParticleFrame f = ParticleLoadFrame(t);
    ParticleRun run =
        ParticleLoadRun(t, f, ParticleFindEntry(t, f.runOffset, sizeof(ParticleRun), d.firstRun, d.runCount, group));
    ByteAddressBuffer frameData = ResourceDescriptorHeap[g.frameData];
    uint crowds = frameData.Load(sizeof(ParticleDrawFrame) + (run.emitter >> 5u) * 4u);
    bool crowd = ((crowds >> (run.emitter & 31u)) & 1u) != 0u; // one that is thinned out
    ParticleEmitterData e = ParticleLoadEmitter(t, f, run.emitter);
    ParticleLookData look = ParticleLoadLook(t, f, run.emitter);
    uint i = (group - run.firstGroup) * kParticleGroup + thread;
    bool visible = false;
    ParticleSplat s = (ParticleSplat)0;
    float2 axis = float2(0.0f, 0.0f);
    if (i < run.count)
    {
        StructuredBuffer<ParticleState> states = ResourceDescriptorHeap[g.states];
        ParticleState p = states[run.first + i];
        float lifetime = ParticleLifetime(e, p.seed);
        float3 toView = p.position - d.position.xyz;
        float depth = dot(toView, d.forward.xyz);
        float distance = length(toView);
        if (p.age < lifetime && depth > kNearest && (look.distance <= 0.0f || distance < look.distance))
        {
            float life = ParticleLifeShare(look, p.age, lifetime);
            ParticleCurveSample c = ParticleCurveAt(f, e.curves, life);
            float size = ParticleBirthSize(e, p.seed) * c.size;
            s.centre = PixelOf(d, toView);
            // (To a card's corners.)
            s.radius = size * (d.right.w / depth) * (look.look == kParticleImage ? 1.41421356f : 1.0f);
            s.opacity = c.opacity;
            float reach = size * max(look.softness, 0.01f);
            if (look.look == kParticleStreak || look.look == kParticleFlame || look.stretch > 0.0f)
            {
                // Drawn out along the way it went past the camera while the shutter was open. A flame stands on its place
                // and reaches ahead, longer than it is wide.
                float3 tail = toView - (p.velocity - d.cameraVelocity.xyz) * look.stretch;
                bool flame = look.look == kParticleFlame;
                if (flame)
                {
                    float speed = length(p.velocity);
                    float3 ahead = speed > 1e-3f ? p.velocity / speed : float3(0.0f, 1.0f, 0.0f);
                    tail = toView + ahead * size;
                    s.centre = PixelOf(d, tail + ahead * (size + speed * look.stretch));
                }
                float2 foot = PixelOf(d, tail);
                axis = 0.5f * (s.centre - foot);
                // (Too long a one close to the eye is cut off at the end that is not its place.)
                float longest = 0.5f * float(d.height);
                float along = length(axis);
                axis *= along > longest ? longest / along : 1.0f;
                s.centre = flame ? foot + axis : s.centre - axis;
                // The light of a drop spread over the way: as much in all.
                s.opacity *= look.look == kParticleStreak ? s.radius / max(along, s.radius) : 1.0f;
            }
            // Fading: far out where it is asked for, and close to the eye, which would look at a single one.
            float fade = look.distance > 0.0f ? saturate(5.0f - 5.0f * distance / look.distance) : 1.0f;
            fade *= saturate((depth - kNearest) / max(1.5f * size, 1e-4f));
            s.opacity *= fade;
            s.lights = asuint(s.opacity);
            if (s.radius < kSmallest)
            {
                // As much hidden as by its own small disc (a card of it: evenly).
                float share = s.radius / kSmallest;
                share *= dot(axis, axis) > 0.25f ? 1.0f : share;
                s.opacity =
                    look.look == kParticleImage ? s.opacity * share : DepthOfCover(CoverOf(s.opacity) * share);
                s.radius = kSmallest;
            }
            // Of many faint ones a part is drawn, as much brighter: which, each keeps to for its life.
            if (s.opacity < kFaintest)
            {
                float share = s.opacity / kFaintest;
                s.opacity = ParticleRandom(p.seed, kParticleRandomLook + 7u) < share ? kFaintest : 0.0f;
            }
            s.axis = PackHalf2(axis.x, axis.y);
            axis = UnpackHalf2(s.axis); // (as Particles.Bin finds it: in the same tiles)
            float2 extent = abs(axis) + s.radius;
            // (Those around the eye, which begin before it, are sorted by where they do too, all of them close to it.)
            float begin = depth - reach;
            s.front = begin > kNearest ? begin : kNearest / (1.0f + kNearest - begin);
            s.thickness = depth + reach - s.front;
            visible = s.opacity > 0.0f && all(s.centre + extent > 0.0f) &&
                      all(s.centre - extent < float2(d.width, d.height));
            float turn = lerp(look.rotation.x, look.rotation.y, ParticleRandom(p.seed, kParticleRandomLook)) +
                         p.age * lerp(look.spin.x, look.spin.y, ParticleRandom(p.seed, kParticleRandomLook + 1u));
            // Which picture of its flipbook it shows, and how far it is on to the next.
            float pictures = float(max(look.frames & 0xFFFFu, 1u) * max(look.frames >> 16u, 1u));
            float picture = look.framesPerSecond > 0.0f ? fmod(p.age * look.framesPerSecond, pictures)
                                                        : saturate(life) * (pictures - 1.0f);
            s.turn = PackHalf2(fmod(turn, 6.28318531f), look.look == kParticleImage ? picture : life);
            s.kind = look.look | (any(c.emission > 0.0f) ? kSplatBurns : 0u) |
                     (uint(8.0f * ParticleRandom(p.seed, kRandomSpread)) << kSplatSpreadAt) |
                     (f32tof16(look.detail) << 16u);
            s.slot = run.first + i;
            s.emitter = run.emitter;
            s.seed = p.seed & ~kParticleResting;
            // Until Particles.Light lights it: its own light, its albedo, its radius in metres, what it puts into the
            // particles' shadows (as Particles.Deposit has it), and in `lights` its own optical depth.
            s.glow = PackColour(c.emission * d.exposure);
            s.sun = PackColour(c.color);
            s.up = asuint(size);
            s.down = asuint(ParticleShadeAmount(look, size, c.opacity));
        }
    }
    RWStructuredBuffer<ParticleTile> tiles = ResourceDescriptorHeap[g.tiles];
    SplatTiles at = TilesOf(d, s.centre, axis, s.radius);
    if (visible)
    {
        // Behind every surface of its tiles: not there.
        visible = false;
        for (int y = at.low.y; y <= at.high.y && !visible; ++y)
        {
            for (int x = at.low.x; x <= at.high.x && !visible; ++x)
            {
                visible = s.front < asfloat(tiles[TileIndex(d, at.level, uint2(x, y))].depth);
            }
        }
    }
    RWByteAddressBuffer counters = ResourceDescriptorHeap[g.counters];
    if (g.mip != 0u)
    {
        uint seen = WaveActiveCountBits(visible); // (a group is of one emitter)
        if (WaveIsFirstLane() && seen > 0u)
        {
            counters.InterlockedAdd((crowd ? kCounterSeen : kCounterOthers) * 4u, seen);
        }
        return;
    }
    // (The others are few enough to leave the crowds room: ParticlesFeature, PickCrowds.)
    uint room = RoomBeside(counters.Load(kCounterOthers * 4u), d.splatCapacity);
    float share = crowd ? SeenShare(counters.Load(kCounterSeen * 4u), room) : 1.0f;
    if (share < 1.0f)
    {
        float drawn = DrawnOf(CrowdRandom(s, kRandomSeen), share);
        visible = visible && drawn > 0.0f;
        share = MeanDrawn(share);
        // (An opaque picture is as opaque as it gets.)
        bool opaque = (s.kind & 0xFFu) == kParticleImage && s.opacity >= 1.0f;
        float larger = sqrt(opaque ? 1.0f / share : Thicken(s.opacity, share));
        s.opacity *= drawn;
        s.radius *= larger;
        axis *= larger;
        s.axis = PackHalf2(axis.x, axis.y);
        axis = UnpackHalf2(s.axis);
        at = TilesOf(d, s.centre, axis, s.radius);
    }
    uint count = WaveActiveCountBits(visible);
    uint first = 0u;
    if (WaveIsFirstLane() && count > 0u)
    {
        counters.InterlockedAdd(kCounterSplats * 4u, count, first);
        counters.InterlockedMax(kCounterSplatArgs * 4u, (min(first + count, d.splatCapacity) + 63u) / 64u);
    }
    uint index = WaveReadLaneFirst(first) + WavePrefixCountBits(visible);
    if (visible && index < d.splatCapacity)
    {
        RWStructuredBuffer<ParticleSplat> splats = ResourceDescriptorHeap[g.splats];
        splats[index] = s;
        uint entries = 0u;
        uint touched = 0u; // of the smallest tiles
        SplatTiles small = TilesAt(d, 0u, s.centre, axis, s.radius);
        int wide = int(1u << (2u * at.level)); // so many of them to a side of its own
        for (int y = at.low.y; y <= at.high.y; ++y)
        {
            for (int x = at.low.x; x <= at.high.x; ++x)
            {
                uint tile = TileIndex(d, at.level, uint2(x, y));
                if (s.front < asfloat(tiles[tile].depth))
                {
                    InterlockedAdd(tiles[tile].count, 1u);
                    ++entries;
                    int2 its = min(int2(x, y) * wide + wide - 1, small.high) - max(int2(x, y) * wide, small.low) + 1;
                    touched += uint(max(its.x, 0) * max(its.y, 0));
                }
            }
        }
        AddCosts(d, counters, s, axis, entries, touched);
    }
}
