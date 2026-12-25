// Grass blades (GrassFrameShared.h, docs/architecture.md §8.31): blade b of a patch from a hash of both, standing on
// the ground its maps hold, gathered in tussocks, arched by its own lean and bent by the wind and by what pressed it.
// The mesh shader (GrassBlades.hlsl) draws the blades with this code and GrassSurfaces.hlsl makes a visible one's
// triangle again with it, so both agree on every vertex. Includes nothing the other passes need: they read records.
#ifndef AIR_PT_GRASS_BLADE_HLSLI
#define AIR_PT_GRASS_BLADE_HLSLI

#include "air/renderer/shader/GrassGround.hlsli"

// The area of a stem's head (GrassBladeWidth with `flower` 1) of its height times its width.
static const float kGrassHeadShare = 0.45f;

float GrassPatchMetres(uint level)
{
    return kGrassPatchSize * float(1u << level);
}

// How many blades of a patch of `level` stand where the ground's density is 1, `distance` metres from the camera, which
// looks at it by `facing` (GrassFacing). Where
// a quarter of the sward's are left (GrassBladesKept) the lowest level's are gone and the next one's begin to go, each
// of a quarter of the density of the one below. Fractional: the last blade grows in as the count passes it.
float GrassPatchBlades(GrassFrame d, uint level, float distance, float facing)
{
    float all = min(d.density * kGrassPatchSize * kGrassPatchSize, float(kGrassMaxBlades));
    float share = GrassBladesKept(d, distance, facing) * float(1u << (2u * level));
    bool last = level + 1u >= d.levels;
    float keep = last ? saturate(share) : 0.75f * saturate((share - 0.25f) / 0.75f);
    return all * keep * saturate((d.radius - distance) / (0.25f * d.radius));
}

// A blade's segments by how many pixels long it is.
uint GrassSegments(GrassFrame d, float distance)
{
    float pixels = 1.3f * d.height / max(d.pixelAngle * distance, 1e-6f);
    return pixels > 80.0f ? 5u : (pixels > 40.0f ? 4u : (pixels > 20.0f ? 3u : (pixels > 8.0f ? 2u : 1u)));
}

struct GrassCurve
{
    float3 control; // the quadratic curve's middle point, from the root
    float3 tip;
};

struct GrassBlade
{
    float3 root;
    GrassCurve now;
    GrassCurve before; // the frame before
    float3 side;       // unit, horizontal: across the blade before it turns
    float2 roll;       // radians it turns about itself at its foot, and up to its tip besides
    float width;       // at its base; 0: no blade
    float height;      // its length
    float sward;       // metres: how tall the blades about it stand
    float distance;    // from the camera
    float flower;      // how far it stands for a flowering stem, 0 - 1
    float2 tone;       // its tussock's: how light and yellow it is, and how dry, 0 - 1
    uint state;        // the hash's, for GrassBladeColors
};

// The curve of a blade `height` metres long whose tip `offset` pulls aside, metres per metre of it. One pulled far
// arches over, its tip hanging below its highest point, but as far as it is pressed down (`flat`), when it lies, and
// as far as it is stiff (`straight`): then it leans from its foot.
GrassCurve GrassBend(float height, float2 offset, float flat, float straight)
{
    float pull = length(offset);
    float2 way = offset * (height / max(pull, 1e-5f));
    float reach = min(pull, lerp(0.92f, 0.97f, flat));
    float rise = sqrt(max(1.0f - reach * reach, 0.0144f));
    float over = smoothstep(0.45f, 1.25f, pull) * (1.0f - flat) * (1.0f - straight);
    float2 tip = lerp(float2(reach, rise), float2(0.74f, 0.22f), over); // both curves are as long as the blade
    float2 rising = lerp(float2(0.24f * reach, 0.61f * rise), float2(0.44f * reach, 0.53f * rise), straight);
    float2 control = lerp(rising, float2(0.3f, 0.74f), over);
    GrassCurve c;
    c.tip = float3(way.x * tip.x, height * tip.y, way.y * tip.x);
    c.control = float3(way.x * control.x, height * control.y, way.y * control.x);
    return c;
}

// How a plant of its own `phase` (0 - 1) sways in `wind` at `time`: along the wind and across it, metres per metre of
// its height. Whole cycles in kGrassTimeWrap.
float2 GrassSway(float2 wind, float phase, float time)
{
    float speed = length(wind);
    if (speed < 1e-3f)
    {
        return float2(0.0f, 0.0f);
    }
    float2 along = wind / speed;
    float cycles = (72.0f + floor(phase * 48.0f)) / kGrassTimeWrap; // 1.1 - 1.9 a second
    float a = 6.2831853f * (frac(cycles * time) + 7.0f * phase);
    float amount = 0.022f * min(speed, 6.0f);
    return amount * (along * sin(a) + 0.6f * float2(-along.y, along.x) * sin(1.0f + a * 1.0f + 11.0f * phase));
}

GrassBlade MakeGrassBlade(GrassFrame d, uint level, int2 patch, uint index)
{
    // The patch's place in the world seeds it: the blades stay where the render origin moves.
    int2 origin = int2(d.originX, d.originZ);
    int2 world = patch + ((2 * origin) >> int(level));
    uint state = GrassHash(uint(world.x) * 0x8da6b343u ^
                           GrassHash(uint(world.y) * 0xd8163841u ^ (index + 512u * level) * 0xcb1ab31fu));
    float across = GrassRandom(state);
    float along = GrassRandom(state);
    float2 xz = (float2(patch) + float2(across, along)) * GrassPatchMetres(level);
    // Its tussock: the blades of a cell drawn in towards a middle of its own, leaning out of it.
    int2 cell = int2(floor(xz * 4.0f));
    int2 tussock = cell + 4 * origin;
    uint tuft = GrassHash(uint(tussock.x) * 0x9e3779b1u ^ GrassHash(uint(tussock.y) * 0x85ebca77u));
    float tuftX = GrassRandom(tuft);
    float tuftZ = GrassRandom(tuft);
    float tuftTall = GrassRandom(tuft);
    float gather = d.tussock * smoothstep(0.1f, 0.5f, GrassRandom(tuft));
    float tuftLight = GrassRandom(tuft);
    float tuftDry = GrassRandom(tuft);
    float2 middle = (float2(cell) + 0.2f + 0.6f * float2(tuftX, tuftZ)) * 0.25f;
    float2 apart = xz - middle;
    xz = middle + apart * (1.0f - 0.68f * gather);

    GrassBlade b;
    GrassGround ground = GrassGroundAt(d, xz);
    b.root = float3(xz.x, ground.height - d.sink, xz.y);
    b.distance = length(b.root - d.eye);
    float facing = GrassFacing(d, ground.normal, b.root);
    float present = saturate(GrassPatchBlades(d, level, b.distance, facing) * ground.density - float(index));
    // A third of the blades are short ones that fill the sward's foot; a tussock's differ less among themselves.
    float tall = GrassRandom(state);
    float low = GrassRandom(state);
    float own = low < 0.3f ? 0.35f + 0.35f * tall : 0.7f + 0.6f * tall;
    b.sward = d.height * ground.tall * lerp(1.0f, 0.5f + tuftTall, max(gather, 0.35f)) *
              lerp(0.6f, 1.0f, saturate(ground.density));
    // The further away, the fewer of the plants among the blades are drawn: as many blades as their area asks for are
    // stems of theirs, as tall as they are and with a head on top (GrassBladeVertex, GrassBladeAlbedo).
    float missing = GrassHeadsAt(d, xz).w * GrassHeadsMissing(d, b.distance, facing);
    float stems = min(d.density, float(kGrassMaxBlades) / (kGrassPatchSize * kGrassPatchSize)) * ground.density *
                  kGrassHeadShare * d.headsHeight * d.width;
    b.flower = saturate((min(missing / max(stems, 1e-3f), 0.6f) - GrassRandom(state)) / 0.03f);
    b.height = lerp(b.sward * own, max(b.sward, d.headsHeight * (0.72f + 0.5f * tall)), b.flower) * present;
    float narrow = GrassRandom(state);
    b.width = present > 0.0f ? GrassWiden(d, d.width * (0.55f + 0.9f * narrow), b.distance) : 0.0f;

    b.tone = float2(tuftLight, tuftDry);

    // Which way it leans by itself: out of its tussock, more the further out it stands, and as its neighbours over a
    // few metres do, the way wind and rain have laid them.
    float angle = GrassRandom(state) * 6.2831853f;
    float2 lean = float2(cos(angle), sin(angle));
    float outwards = length(apart);
    float2 laid = float2(GrassNoise(xz / 2.0f + 31.7f, origin >> 1), GrassNoise(xz / 2.0f + 97.3f, origin >> 1));
    lean = normalize(lean + 1.5f * (laid - 0.5f) + gather * 14.0f * apart + float2(1e-5f, 0.0f));
    b.side = float3(lean.y, 0.0f, -lean.x);
    float arch = GrassRandom(state);
    arch = 0.05f + (d.arch + 1.6f * gather * outwards) * arch * (1.0f - 0.7f * b.flower);
    float stiff = GrassRandom(state);
    float phase = GrassRandom(state);
    float straight = GrassRandom(state);
    float turned = GrassRandom(state);
    float twisted = GrassRandom(state);
    b.roll = (1.0f - b.flower) * float2(2.2f * (turned - 0.5f), 1.6f * (twisted - 0.5f));
    b.state = state;

    float2 wind;
    float2 windBefore;
    GrassWindAt(d, xz, wind, windBefore);
    float2 pressed;
    float2 pressedBefore;
    GrassPressedAt(d, xz, pressed, pressedBefore);
    // Low in the sward the air hardly moves.
    float gives = d.stiffness * (0.7f + 0.6f * stiff) * saturate(0.25f + 1.9f * b.height);
    float flat = saturate(length(pressed));
    float flatBefore = saturate(length(pressedBefore));
    float2 offset = lean * arch + (wind * gives + GrassSway(wind, phase, d.time)) * (1.0f - flat) + 1.05f * pressed;
    float2 offsetBefore = lean * arch + (windBefore * gives + GrassSway(windBefore, phase, d.previousTime)) *
                                            (1.0f - flatBefore) + 1.05f * pressedBefore;
    b.now = GrassBend(b.height, offset, flat, straight);
    b.before = GrassBend(b.height, offsetBefore, flatBefore, straight);
    b.sward *= 1.0f - 0.85f * flat; // where the plants lie flat nothing stands above them
    return b;
}

float3 GrassCurvePoint(GrassCurve c, float t)
{
    return 2.0f * t * (1.0f - t) * c.control + t * t * c.tip;
}

float3 GrassCurveTangent(GrassCurve c, float t)
{
    return 2.0f * (1.0f - t) * c.control + 2.0f * t * (c.tip - c.control);
}

// The blade's face where its curve runs along `tangent`.
float3 GrassFace(float3 side, float3 tangent)
{
    float3 face = cross(side, tangent);
    return dot(face, face) > 1e-20f ? normalize(face) : float3(0.0f, 1.0f, 0.0f);
}

// Where vertex k of a blade of `segments` segments lies: pairs (left, right) up the blade, then its tip. x: across,
// -1 - 1; y: along, 0 - 1.
float2 GrassBladePlace(uint segments, uint k)
{
    bool tip = k >= 2u * segments;
    float t = tip ? 1.0f : float(k >> 1u) / float(segments);
    t = 1.0f - pow(1.0f - t, 1.3f); // shorter segments towards the tip, where the blade bends most
    return float2(tip ? 0.0f : ((k & 1u) != 0u ? 1.0f : -1.0f), t);
}

// How wide a blade is at `t` of its length, of its width; one that stands for a flowering stem (`flower`): thin up to
// its head, the upper half.
float GrassBladeWidth(float t, float flower)
{
    float leaf = (1.0f - pow(t, 1.8f)) * (0.9f + 0.35f * sin(3.14159265f * t));
    float head = lerp(0.22f, 1.15f, smoothstep(0.35f, 0.62f, t)) * (1.0f - t * t * t * t);
    return lerp(leaf, head, flower);
}

// Across a blade at `t` of its length: `side`, turned about the blade by its roll.
float3 GrassBladeSide(GrassCurve c, float3 side, float2 roll, float t)
{
    float3 along = GrassCurveTangent(c, t);
    along /= max(length(along), 1e-6f);
    float angle = roll.x + roll.y * t;
    return side * cos(angle) + cross(along, side) * sin(angle);
}

// A vertex from its root, on the curve `c` of a blade.
float3 GrassBladeVertex(GrassCurve c, float3 side, float2 roll, float width, float flower, float2 place)
{
    float t = place.y;
    float across = place.x * 0.5f * width * GrassBladeWidth(t, flower);
    return GrassCurvePoint(c, t) + GrassBladeSide(c, side, roll, t) * across;
}

// The corners of triangle j of a blade of `segments` segments (2 segments - 1 triangles).
uint3 GrassBladeTriangle(uint segments, uint j)
{
    uint k = j >> 1u;
    if (k + 1u < segments)
    {
        return (j & 1u) == 0u ? uint3(2u * k, 2u * k + 1u, 2u * k + 2u) : uint3(2u * k + 1u, 2u * k + 3u, 2u * k + 2u);
    }
    return uint3(2u * k, 2u * k + 1u, 2u * segments);
}

// A cell coordinate from its low 16 bits, the one nearest the camera's; cells `size` metres wide.
int GrassUnwrap(uint bits, float camera, float size)
{
    int reference = int(floor(camera / size));
    int delta = int((bits - uint(reference)) & 0xFFFFu);
    return reference + (delta >= 32768 ? delta - 65536 : delta);
}

uint2 GrassBladeIds(int2 patch, uint level, uint segments, uint blade, uint tri)
{
    return uint2(kGrassHitBit | (uint(patch.x) & 0xFFFFu) | (segments << 24u) | (level << 27u),
                 (uint(patch.y) & 0xFFFFu) | (blade << 16u) | (tri << 25u));
}

// A blade's look, drawn after its shape from the same hash.
struct GrassBladeLook
{
    float3 color; // its albedo half way up
    float3 foot;  // at its foot
    float dryTip; // how far its tip has dried, 0 - 1
    float shade;  // how light it is among the others, about 1
    float roughness;
};

GrassBladeLook GrassBladeColors(GrassFrame d, GrassBlade b, float3 fresh, float dry)
{
    uint state = b.state;
    float light = GrassRandom(state);
    float warm = GrassRandom(state) - 0.5f;
    float dead = GrassRandom(state);
    float tone = GrassRandom(state);
    float tip = GrassRandom(state);
    float rough = GrassRandom(state);
    GrassBladeLook l;
    l.shade = 0.68f + 0.64f * light;
    // The blades of a tussock are one plant's: alike.
    float2 tone2 = d.variety * (b.tone - 0.5f);
    fresh *= 1.0f + tone2.x * float3(1.0f, 0.6f, 0.1f);
    dry *= 1.0f + 1.8f * tone2.y;
    l.color = fresh * l.shade * float3(1.0f + 0.4f * warm, 1.0f, 1.0f - 0.5f * warm);
    l.foot = lerp(l.color, d.dry * 0.75f, min(0.15f + 1.2f * d.dryness, 0.6f)); // last year's sheaths
    l.dryTip = tip < 0.35f ? 0.3f + 1.6f * tip : 0.0f;
    if (dead < dry)
    {
        l.color = d.dry * (0.7f + 0.6f * tone) * float3(1.0f + 0.12f * warm, 1.0f, 1.0f - 0.35f * warm);
        l.foot = l.color * 0.85f;
        l.dryTip = 0.0f;
    }
    l.roughness = 0.42f + 0.25f * rough;
    return l;
}

// A blade's albedo at `place` (GrassBladePlace): paler at its foot, its dried tip, a lighter midrib and fine veins; a
// flowering stem's (GrassBlade::flower) from halfway up its heads', of albedo `heads`.
float3 GrassBladeAlbedo(GrassFrame d, GrassBladeLook l, float2 place, float flower, float3 heads)
{
    float3 c = lerp(l.foot, l.color, smoothstep(0.0f, 0.4f, place.y)) * lerp(0.92f, 1.12f, place.y);
    c = lerp(c, d.dry * 0.9f, l.dryTip * smoothstep(0.7f, 1.0f, place.y));
    c = lerp(c, heads * l.shade, 0.9f * flower * smoothstep(0.35f, 0.55f, place.y));
    float rib = 1.0f - abs(place.x);
    float veins = 0.5f + 0.5f * cos((place.x + 1.0f) * 3.14159265f * 5.0f);
    return c * (1.0f + 0.18f * rib * rib * rib * rib) * (1.0f - 0.08f * veins);
}

#endif
