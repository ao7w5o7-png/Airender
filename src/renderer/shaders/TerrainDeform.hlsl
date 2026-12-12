// The terrain's deformation map (docs/architecture.md §8.30, TerrainShared.h): tiles of 8 x 8 fine units, a group each.
//   - kTerrainDeformClear: tiles the window uncovered this frame (they held the far side's fine units) back to zero,
//     and the record of their cells.
//   - kTerrainDeformStamp: the ground the bodies press, within the regions the CPU named (whose nodes it makes again
//     this frame: nothing changes elsewhere). A walker's planted foot presses a boot's sole (29 x 10 cm: a heel and a
//     wider ball, SoleDistance) down to the depth the ground gives (TerrainBake.hlsl's capacity: snow 16 cm, mud 9 cm,
//     soil 5 cm, sand 3 cm, grass 2 cm, rock and scree none), heel and ball deeper than the arch, its walls sloping
//     out from the sole over 4 - 4.5 fine units (FootDepth: steeper walls, 1.5 - 3 fine units, left the rim's convex
//     edge on one or two of the 3 cm grid's triangles: a sawtooth along the curved walls, corners on the rim, spikes in
//     the sun's shadows), a smooth lip pushed up beyond them; snow's
//     walls and lip wander a little (it crumbles), mud's lip is higher. A ball resting on the ground sinks a third of its
//     radius at most, as deep as the ground gives, its dent the sphere's. Only bodies on the terrain press it (their
//     lowest point no higher than kGroundAbove over the heightfield there, no deeper than its give below: not a foot
//     on a rock lying on it). A fine unit keeps the deepest press it met (a rim only rises where nothing pressed), and its
//     cell's record the largest depth, which the CPU reads back for the cut's errors.

#include "air/renderer/shader/DynamicsShared.h"
#include "air/renderer/shader/TerrainSample.hlsli"

[[vk::push_constant]] ConstantBuffer<TerrainDeformConstants> g : register(b0);

SamplerState gLinearWrap : register(s2);

AIR_CONST float kPlantedSpeed = 0.5f; // m/s: a foot slower than this stands on the ground
AIR_CONST float kHeelRadius = 0.046f; // the sole: a circle round the heel (the foot's capsule's back end)
AIR_CONST float kBallRadius = 0.054f; // and a wider one round the ball, kToeReach beyond the capsule's front end
AIR_CONST float kToeReach = 0.03f;
AIR_CONST float kRimWidth = 0.04f; // metres of a print's lip beyond its wall, on either side of its crest
AIR_CONST float kBallSink = 0.35f; // of a ball's radius, at most

AIR_CONST float kGroundAbove = 0.04f; // metres a body's lowest point may lie above the ground and still press it

// The heightfield's height at p (the terrain's x, z) from its resident pages of mip 0 (Terrain::HeightAt's
// triangles); false where the page is not resident.
bool GroundHeight(float2 p, out float height)
{
    height = 0.0f;
    ByteAddressBuffer info = ResourceDescriptorHeap[g.info];
    TerrainHeader h = info.Load<TerrainHeader>(0);
    float2 s = (p - float2(g.originX, g.originZ)) / h.spacing;
    if (any(s < 0.0f) || any(s >= float(h.quads)))
    {
        return false;
    }
    uint2 q = uint2(s);
    uint perSide = TerrainPagesPerSide(h.quads, 0u);
    uint2 page = min(q / kTerrainPageQuads, perSide - 1u);
    StructuredBuffer<uint> table = ResourceDescriptorHeap[g.pageTable];
    uint slot = table[h.pageBase[0] + page.y * perSide + page.x];
    if (slot == kTerrainNoPage)
    {
        return false;
    }
    ByteAddressBuffer pages = ResourceDescriptorHeap[g.pages];
    int2 l = int2(q - page * kTerrainPageQuads);
    float v[4];
    for (uint c = 0u; c < 4u; ++c)
    {
        uint at = slot * kTerrainPageBytes + uint((l.y + int(c >> 1u) + 1) * int(kTerrainPagePitch) + l.x +
                                                  int(c & 1u) + 1) * 2u;
        v[c] = float((pages.Load(at & ~3u) >> ((at & 2u) * 8u)) & 0xFFFFu);
    }
    float2 f = s - float2(q);
    height = g.heightBase + TerrainFineValue(v[0], v[1], v[2], v[3], f.x, f.y, q.x, q.y) * g.heightStep;
    return true;
}

// The signed distance from p to a sole (negative inside): the hull of a circle of radius rHeel round `heel` and one of
// radius rBall round `ball` (an uneven capsule), and how far from heel to ball p lies (0 - 1).
float SoleDistance(float2 p, float2 heel, float2 ball, float rHeel, float rBall, out float along)
{
    float2 axis = ball - heel;
    float h = max(length(axis), 1e-4f);
    float2 dir = axis / h;
    float2 q = float2(abs(dot(p - heel, float2(-dir.y, dir.x))), dot(p - heel, dir)); // (across, along)
    along = saturate(q.y / h);
    float b = (rHeel - rBall) / h;
    float a = sqrt(max(1.0f - b * b, 0.0f));
    float k = dot(q, float2(-b, a));
    if (k < 0.0f)
    {
        return length(q) - rHeel;
    }
    if (k > a * h)
    {
        return length(q - float2(0.0f, h)) - rBall;
    }
    return dot(q, float2(a, b)) - rHeel;
}

// A planted foot's depth at signed distance d from its sole (negative inside): the floor (`floorDepth`) inside the sole,
// a wall sloping out over `wall` metres beyond it (C1), and a lip of height `lip` (negative depth) beyond the wall, a C1
// bump over the wall's outer half and kRimWidth on either side of its crest.
float FootDepth(float d, float floorDepth, float wall, float lip)
{
    float inside = 1.0f - smoothstep(0.0f, wall, d);
    float x = saturate((d - 0.5f * wall) / (0.5f * wall + 2.0f * kRimWidth));
    float bump = 16.0f * x * x * (1.0f - x) * (1.0f - x);
    return floorDepth * inside - lip * bump;
}

// Value noise over the fine units, four of them a cell (12 cm): about [0, 1], the same for every frame that stamps.
float Hash(int2 u)
{
    uint h = uint(u.x) * 0x8da6b343u ^ uint(u.y) * 0xd8163841u;
    h ^= h >> 13u;
    h *= 0x5bd1e995u;
    h ^= h >> 15u;
    return float(h & 0xFFFFu) / 65535.0f;
}
float UnitNoise(int2 unit)
{
    int2 c = unit >> 2;
    float2 f = float2(unit & 3) * 0.25f;
    f = f * f * (3.0f - 2.0f * f);
    return lerp(lerp(Hash(c), Hash(c + int2(1, 0)), f.x), lerp(Hash(c + int2(0, 1)), Hash(c + int2(1, 1)), f.x), f.y);
}

[numthreads(8, 8, 1)]
void Main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    uint index = group.y * 65535u + group.x;
    if (index >= g.tileCount)
    {
        return;
    }
    ByteAddressBuffer tiles = ResourceDescriptorHeap[g.tiles];
    RWTexture2D<float> map = ResourceDescriptorHeap[g.map];
    RWByteAddressBuffer cells = ResourceDescriptorHeap[g.cells];
    uint word = tiles.Load(g.tileOffset + index * 4u);
    int resolution = int(g.resolution);
    int2 stored = int2((word & 0xFFFFu) * kTerrainBakeTile + thread.x, (word >> 16u) * kTerrainBakeTile + thread.y);
    int2 window = int2(g.windowX, g.windowZ);
    int2 unit = window + ((stored - window) & (resolution - 1)); // the heightfield's fine unit it holds
    int cellsPerSide = resolution / int(kTerrainDeformCellUnits);
    int2 cell = (stored / int(kTerrainDeformCellUnits)) & (cellsPerSide - 1);
    uint cellAt = uint(cell.y * cellsPerSide + cell.x) * 4u;
    if (g.mode == kTerrainDeformClear)
    {
        map[stored] = 0.0f;
        if (all((stored % int(kTerrainDeformCellUnits)) == 0))
        {
            cells.Store(cellAt, 0u);
        }
        return;
    }

    float2 p = float2(g.originX, g.originZ) + float2(unit) * g.texel;
    ByteAddressBuffer info = ResourceDescriptorHeap[g.info];
    float capacity = TerrainDeformCapacity(info, gLinearWrap, float3(p.x, 0.0f, p.y), g.texel);
    if (capacity <= 1e-4f)
    {
        return;
    }
    float press = 0.0f;
    float rise = 0.0f;
    // Snow crumbles (its print's line and rim wander), mud is squeezed up smoothly into a higher rim.
    float snow = saturate((capacity - 0.06f) / 0.06f);
    float noise = UnitNoise(unit);
    float wander = snow * 0.004f * (noise - 0.5f) * 2.0f;
    float rimShare = lerp(0.3f, 0.2f * (0.7f + 0.6f * noise), snow);
    float wall = lerp(4.0f, 4.5f, snow) * g.texel;
    StructuredBuffer<Collider> colliders = ResourceDescriptorHeap[g.colliders];
    for (uint f = 0u; f < g.walkerFeet; ++f)
    {
        Collider c = colliders[f];
        if (c.radius <= 0.0f || length(c.velocity) > kPlantedSpeed)
        {
            continue;
        }
        // On the terrain: the sole's lowest point near the ground under the foot's middle.
        float ground;
        float2 middle = 0.5f * (c.a.xz + c.b.xz) + g.shift.xz;
        float lowest = min(c.a.y, c.b.y) + g.shift.y - c.radius;
        if (!GroundHeight(middle, ground) || lowest > ground + kGroundAbove || lowest < ground - capacity - 0.1f)
        {
            continue;
        }
        // The foot's capsule runs from its heel (a) to its toes (b).
        float2 heel = c.a.xz + g.shift.xz;
        float2 toes = c.b.xz + g.shift.xz;
        float2 ball = toes + normalize(toes - heel + 1e-6f) * kToeReach;
        float along;
        float d = SoleDistance(p, heel, ball, kHeelRadius, kBallRadius, along) + wander;
        // The heel and the ball press deepest, the arch least, the toes' tip less.
        float profile = 1.0f - 0.18f * exp(-((along - 0.5f) * (along - 0.5f)) / 0.015f) -
                        0.12f * smoothstep(0.85f, 1.0f, along);
        float depth = FootDepth(d, capacity * profile, wall, rimShare * capacity);
        press = max(press, depth);
        rise = max(rise, -depth);
    }
    StructuredBuffer<BallState> balls = ResourceDescriptorHeap[g.balls];
    for (uint b = 0u; b < g.ballCount; ++b)
    {
        BallState s = balls[b];
        if (s.radius <= 0.0f || (s.flags & kBodyContact) == 0u || (s.flags & kBodyLost) != 0u)
        {
            continue;
        }
        float r = s.radius;
        float ground;
        float lowest = s.position.y + g.shift.y - r;
        if (!GroundHeight(s.position.xz + g.shift.xz, ground) || lowest > ground + kGroundAbove ||
            lowest < ground - capacity - 0.1f)
        {
            continue;
        }
        float sink = min(capacity, kBallSink * r);
        float distance = length(p - (s.position.xz + g.shift.xz)) + wander;
        // The sphere's underside stands r - sqrt(r^2 - d^2) above its lowest point, which lies `sink` down.
        float lift = distance < r ? r - sqrt(r * r - distance * distance) : r;
        press = max(press, clamp(sink - lift, 0.0f, capacity));
        float edge = sqrt(max(r * r - (r - sink) * (r - sink), 0.0f)); // the dent's radius
        rise = max(rise, rimShare * sink * exp(-max(distance - edge, 0.0f) / kRimWidth) *
                             (distance > edge ? 1.0f : 0.0f));
    }
    float before = map[stored];
    float after = before;
    if (press > 0.0f)
    {
        after = max(before, press);
    }
    else if (rise > 0.0f && before <= 0.0f)
    {
        after = min(before, -rise);
    }
    if (after != before)
    {
        map[stored] = after;
        uint ignored;
        cells.InterlockedMax(cellAt, asuint(abs(after)), ignored);
    }
}
