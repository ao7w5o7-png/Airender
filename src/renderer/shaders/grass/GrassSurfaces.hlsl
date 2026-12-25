// Grass.Surfaces (docs/architecture.md §8.31): what each pixel shows of the raster grass, made again once
// from the ids in the visibility buffer, into a record (GrassRecord.hlsli) that the passes after it read. Three kinds:
//   a blade     its face where the camera ray meets it, coloured along its length (GrassBlade.hlsli); the thinner than
//               a pixel it is, the more it stands for the leaves around it and is lit as their mean (GrassLeaves);
//   a plant     a quad of its template (GrassPlant.hlsli), its crown's own shade on it;
//   the ground  under the sward: how much light comes down between the blades; and, as far as blades are missing for
//               the distance, the sward itself: a layer of leaves over the ground, seen from its top (GrassCanopy), so
//               that a grassland goes on beyond its last blade as it looked before.
// How deep in the sward a point lies decides how much of the sun and of the sky reaches it, by the leaf area above it.
#include "air/renderer/shader/ForestShared.h"
#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/GrassFrameShared.h"
#include "air/renderer/shader/RaytracerShared.h"

[[vk::push_constant]] ConstantBuffer<GrassSurfaceConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "air/renderer/shader/Camera.hlsli"
#include "GrassPlant.hlsli"
#include "air/renderer/shader/GrassRecord.hlsli"

// The camera ray's hit on a triangle, kept within it (the pixel's centre may lie just beside its edge); `t` as given
// where the ray runs along its plane.
void HitCorners(float3 p[3], float3 origin, float3 direction, inout float t, out float2 b)
{
    b = float2(1.0f / 3.0f, 1.0f / 3.0f);
    float3 e1 = p[1] - p[0];
    float3 e2 = p[2] - p[0];
    float3 pv = cross(direction, e2);
    float det = dot(e1, pv);
    if (abs(det) < 1e-20f)
    {
        return;
    }
    float inv = 1.0f / det;
    float3 tv = origin - p[0];
    float b1 = saturate(dot(tv, pv) * inv);
    float3 qv = cross(tv, e1);
    float b2 = saturate(dot(direction, qv) * inv);
    float s = b1 + b2;
    b = s > 1.0f ? float2(b1, b2) / s : float2(b1, b2);
    float hit = dot(e2, qv) * inv;
    t = hit > 0.0f ? hit : t;
}

// The share of light from direction cosine `mu` that comes through `area` of evenly turned leaves per square metre,
// gathered in clumps rather than spread (which lets more of it through).
float Through(float area, float mu)
{
    return exp(-0.5f * 0.85f * area / max(mu, 0.08f));
}

// The same for a place on a leaf, `metres` along it: in the sun or in another's shade, as often as that; in between as
// far as the leaf stands for many.
float ThroughTo(float share, uint state, float metres, float many)
{
    const float kStretch = 0.035f;
    uint at = uint(int(floor(metres / kStretch)) + 1024);
    uint here = GrassHash(state ^ (at * 0x9e3779b1u));
    uint next = GrassHash(state ^ ((at + 1u) * 0x9e3779b1u));
    float lit = GrassFleck(share, float(here >> 8u) * (1.0f / 16777216.0f), float(next >> 8u) * (1.0f / 16777216.0f),
                           frac(metres / kStretch));
    return lerp(lit, share, many);
}

// And of the sky's light, from all sides, the leaves' own scattering included.
float SkyThrough(float area)
{
    return 0.12f + 0.88f * exp(-0.62f * area);
}

GrassRecord BladeRecord(GrassFrame d, uint2 v, float3 eye, float3 direction, float depthT)
{
    uint segments = clamp((v.x >> 24u) & 7u, 1u, kGrassMaxSegments);
    uint level = (v.x >> 27u) & 7u;
    float size = GrassPatchMetres(level);
    int2 patch = int2(GrassUnwrap(v.x & 0xFFFFu, d.eye.x, size), GrassUnwrap(v.y & 0xFFFFu, d.eye.z, size));
    GrassBlade b = MakeGrassBlade(d, level, patch, (v.y >> 16u) & 0x1FFu);
    uint3 corners = GrassBladeTriangle(segments, v.y >> 25u);
    float2 places[3] = {GrassBladePlace(segments, corners.x), GrassBladePlace(segments, corners.y),
                        GrassBladePlace(segments, corners.z)};
    float3 now[3];
    float3 before[3];
    AIR_UNROLL
    for (uint k = 0u; k < 3u; ++k)
    {
        now[k] = GrassBladeVertex(b.now, b.side, b.roll, b.width, b.flower, places[k]);
        before[k] = GrassBladeVertex(b.before, b.side, b.roll, b.width, b.flower, places[k]);
    }
    float t = depthT;
    float2 at;
    HitCorners(now, eye - b.root, direction, t, at);
    float a = 1.0f - at.x - at.y;
    float2 place = places[0] * a + places[1] * at.x + places[2] * at.y;
    // Across its last triangle the sides close in on the tip, whose own place is the middle.
    float tip = (places[0].y >= 1.0f ? a : 0.0f) + (places[1].y >= 1.0f ? at.x : 0.0f) +
                (places[2].y >= 1.0f ? at.y : 0.0f);
    place.x = clamp(place.x / max(1.0f - tip, 0.05f), -1.0f, 1.0f);

    GrassRecord r = (GrassRecord)0;
    r.plant = true;
    r.distance = t;
    r.moved = (before[0] - now[0]) * a + (before[1] - now[1]) * at.x + (before[2] - now[2]) * at.y;

    // Its face, turned to the camera, bent about its rib like a gutter.
    float3 side = GrassBladeSide(b.now, b.side, b.roll, place.y);
    float3 face = GrassFace(side, GrassCurveTangent(b.now, place.y));
    face = dot(face, direction) > 0.0f ? -face : face;
    float3 n = normalize(face + side * (0.45f * place.x));
    r.canopy = GrassManyLeaves(d.width / GrassWiden(d, d.width, b.distance));

    GrassGround ground = GrassGroundAt(d, b.root.xz);
    float3 fresh;
    float dry;
    GrassColorAt(d, b.root.xz, fresh, dry);
    GrassBladeLook look = GrassBladeColors(d, b, fresh, dry);
    float4 heads = GrassHeadsAt(d, b.root.xz);
    float3 color = GrassBladeAlbedo(d, look, place, b.flower, heads.xyz);
    r.normal = normalize(lerp(n, ground.normal, 0.75f * r.canopy));
    r.normal = dot(r.normal, direction) > -0.02f ? normalize(r.normal - direction * (dot(r.normal, direction) + 0.05f))
                                                 : r.normal;

    // The leaves above it.
    float height = b.root.y + now[0].y * a + now[1].y * at.x + now[2].y * at.y + d.sink - ground.height;
    float above = GrassAreaAbove(d, height, b.sward, d.leafArea * ground.density * ground.tall, heads.w);
    float sky = SkyThrough(above);
    float sun = Through(above, d.sun.y);
    // Near the camera the blades in sight cast their own shadows (HybridSunRays' march): only the others' count.
    float marched = 1.0f - smoothstep(0.5f * d.contact, d.contact, t);
    sun = ThroughTo(lerp(sun, sqrt(sun), marched), b.state, place.y * b.height, r.canopy);
    // Both sides of a leaf see the sky: what it passes on adds to what it reflects.
    float both = 1.0f + 0.4f * d.translucency;
    r.color = color * (sky * both);
    r.sunlit = ground.sunlit * sun / (sky * both);
    r.open = saturate(sky * both); // (times `sunlit`: the sun's share)
    r.roughness = lerp(kGrassMatt, look.roughness, d.gloss);
    r.translucency = d.translucency;
    return r;
}

// How much of a line `halfWide` metres wide either side, `away` metres off, a pixel `pixel` metres wide shows.
float LineShown(float away, float halfWide, float pixel)
{
    return saturate(0.5f + (halfWide - away) / pixel) * min(2.0f * halfWide / pixel, 1.0f);
}

struct BroadLeaf
{
    float3 normal; // of its upper side
    float3 color;  // what its albedo is scaled by
    float passes;  // and what it lets through
    bool under;    // its lower side is in sight
    float metres;  // along it from its stalk
};

// A herb's broad leaf at a place on one of its strips (`corners`: GrassPlantCorners', `at`: the place on the triangle):
// the strips' bends smoothed out, its halves folded up along the rib, the blade puffed up between the veins, which are
// pale and let less light through, mottled, some leaves yellow from their margins on, its lower side paler.
BroadLeaf BroadLeafAt(GrassQuadLook look, float3 corners[4], bool second, float2 at, float3 n, float3 direction,
                      float pixel)
{
    // Across the strip -1 - 1 at its sides, along it 0 at its base.
    float a = 1.0f - at.x - at.y;
    float v = second ? at.x + at.y : at.y;
    float x = second ? (at.x - at.y) * look.shape - a : at.x - a + at.y * look.shape;
    float wide = lerp(1.0f, look.shape, v);
    float u = clamp(x / max(wide, 0.02f), -1.0f, 1.0f);
    float from = float(look.leaf & 0xFFu) / 255.0f;
    float to = float((look.leaf >> 8u) & 0xFFu) / 255.0f;
    float bend = (float((look.leaf >> 16u) & 0xFFu) - 128.0f) / 127.0f * kGrassLeafBend;
    float own = float(look.leaf >> 24u);
    float along = lerp(from, to, v);

    float3 side = corners[1] - corners[0];
    float halfWide = 0.5f * length(side);
    side /= max(2.0f * halfWide, 1e-7f);
    halfWide *= wide;
    float3 tip = 0.5f * (corners[2] + corners[3] - corners[0] - corners[1]) * (to >= from ? 1.0f : -1.0f);
    float strip = max(length(tip), 1e-6f);
    tip /= strip;
    float size = strip / max(abs(to - from), 0.02f); // the leaf's length

    BroadLeaf l;
    float3 up = n.y < 0.0f ? -n : n;
    l.under = dot(up, direction) > 0.0f;
    l.metres = along * size;
    pixel /= max(abs(dot(up, direction)), 0.2f);
    // Side veins leave the rib in turn and lean towards the tip.
    const float kVeins = 7.0f;
    float across = abs(u);
    float between = frac(along * kVeins - 0.9f * across * (1.0f - 0.35f * across) + (u > 0.0f ? 0.5f : 0.0f));
    float spacing = size / kVeins;
    float rib = LineShown(across * halfWide, size * lerp(0.011f, 0.003f, along), pixel);
    float vein = LineShown((0.5f - abs(between - 0.5f)) * spacing, 0.0035f * size, pixel) * (1.0f - rib);
    float relief = saturate(1.5f - 3.0f * pixel / spacing);
    l.normal = normalize(up + tip * (bend * ((to >= from ? v : 1.0f - v) - 0.5f)) - side * (0.4f * u / (across + 0.2f)) -
                         tip * (0.3f * relief * cos(3.14159265f * between)));

    float mottled = GrassNoise(float2(along * 11.0f, u * 3.0f) + own * 7.3f, int2(0, 0)) +
                    0.5f * GrassNoise(float2(along * 31.0f, u * 8.0f) + own * 3.1f, int2(0, 0)) - 0.75f;
    l.color = (1.0f + 0.55f * relief * mottled) * lerp(1.0f, 0.82f, relief * across).xxx;
    // Old ones, one in four or so, yellow from the margin and the tip.
    float old = smoothstep(0.7f, 1.0f, frac(own * 0.618034f));
    float worn = old * smoothstep(0.55f, 1.15f, max(across, along * along) + 0.6f * mottled);
    l.color *= lerp(float3(1.0f, 1.0f, 1.0f), float3(3.2f, 1.7f, 0.9f), worn);
    l.color *= lerp(float3(1.0f, 1.0f, 1.0f), float3(2.3f, 1.8f, 2.0f), saturate(0.8f * rib + 0.5f * vein));
    l.color *= l.under ? float3(1.45f, 1.3f, 1.6f) : float3(1.0f, 1.0f, 1.0f);
    l.passes = 1.0f - 0.6f * rib - 0.35f * vein;
    return l;
}

GrassRecord PlantRecord(GrassFrame d, uint2 v, float3 eye, float3 direction, float depthT)
{
    uint layer = min((v.x >> 22u) & 15u, max(d.plantLayers, 1u) - 1u);
    uint index = (v.x >> 17u) & 31u;
    uint quad = (v.x >> 1u) & 0xFFFFu;
    GrassPlantLayer l = LoadGrassPlantLayer(d, layer);
    int2 cell = int2(GrassUnwrap(v.y & 0xFFFFu, d.eye.x, l.cell), GrassUnwrap(v.y >> 16u, d.eye.z, l.cell));
    GrassPlant p = GrassPlantAt(d, l, layer, cell, index);
    GrassPlantTemplate shape = LoadGrassPlantTemplate(d, p.shape);
    GrassGround ground = GrassGroundAt(d, p.xz);
    GrassStand s = GrassStandAt(d, l, shape, p, index, ground);
    float3 now[4];
    float3 before[4];
    GrassQuadLook look;
    GrassPlantCorners(d, l, shape, p, s, LoadGrassPlantQuad(d, shape.firstQuad + min(quad, shape.quads - 1u)), quad,
                      now, before, look);
    bool second = (v.x & 1u) != 0u;
    float3 corners[3] = {now[0], second ? now[3] : now[1], second ? now[2] : now[3]};
    float3 moved[3] = {before[0] - now[0], second ? before[3] - now[3] : before[1] - now[1],
                       second ? before[2] - now[2] : before[3] - now[3]};
    float t = depthT;
    float2 at;
    HitCorners(corners, eye - s.root, direction, t, at);
    float a = 1.0f - at.x - at.y;

    GrassRecord r = (GrassRecord)0;
    r.plant = true;
    r.distance = t;
    r.moved = moved[0] * a + moved[1] * at.x + moved[2] * at.y;
    float3 place = corners[0] * a + corners[1] * at.x + corners[2] * at.y;

    float3 facing = float3(look.facing.x * p.turn.x + look.facing.z * p.turn.y, look.facing.y,
                           look.facing.z * p.turn.x - look.facing.x * p.turn.y);
    float3 n = cross(corners[1] - corners[0], corners[2] - corners[0]);
    n = dot(n, n) > 1e-24f ? normalize(n) : facing;
    if (look.stem)
    {
        // Round: its normal turns across it.
        float across = 2.0f * (second ? at.x : at.x + at.y) - 1.0f; // -1 - 1, from corners 0 and 2 to 1 and 3
        float3 side = normalize(now[1] - now[0] + float3(1e-7f, 0.0f, 0.0f));
        n = dot(n, direction) > 0.0f ? -n : n;
        n = normalize(n + side * clamp(across, -0.8f, 0.8f));
    }
    n = look.petal ? normalize(n + 1.5f * facing) : n;
    float roughness = look.stem ? 0.6f : (look.petal ? 0.7f : 0.5f);
    uint fleck = quad; // whose flecks of sun, and how far along it
    float along = length(place - now[0]);
    if (look.leaf != 0u)
    {
        BroadLeaf leaf = BroadLeafAt(look, now, second, at, n, direction, d.pixelAngle * t);
        n = leaf.normal;
        look.color *= leaf.color;
        look.translucency *= leaf.passes;
        roughness = leaf.under ? 0.7f : 0.45f;
        fleck = look.leaf >> 24u; // one leaf's, not each strip's
        along = leaf.metres * s.scale;
    }
    n = dot(n, direction) > 0.0f ? -n : n;
    r.canopy = look.stem ? 0.0f : GrassManyLeaves(look.own);
    float away = dot(facing, direction);
    float3 outside = away > 0.0f ? normalize(facing - 1.2f * away * direction) : facing;
    bool shrub = (l.flags & kGrassPlantShades) != 0u;
    r.normal = normalize(lerp(n, outside, look.petal ? 0.0f : (shrub ? 0.35f : 0.1f) + 0.55f * r.canopy));

    float shade = 1.0f + 0.5f * l.tintSpread * p.light;
    float warm = 0.45f * l.tintSpread * p.warm;
    float3 color = look.color * shade;
    color *= look.petal ? float3(1.0f, 1.0f, 1.0f) : float3(1.0f + warm, 1.0f, 1.0f - warm);
    float translucency = look.translucency;

    // Its own crown's shade, and the sward's on its foot.
    float3 local = float3(place.x * p.turn.x - place.z * p.turn.y, place.y, place.z * p.turn.x + place.x * p.turn.y) /
                   max(s.scale, 1e-3f);
    float3 sunLocal = float3(d.sun.x * p.turn.x - d.sun.z * p.turn.y, d.sun.y, d.sun.z * p.turn.x + d.sun.x * p.turn.y);
    float open = look.open;
    if (shrub)
    {
        // From afar only some of its leaves are drawn: what shows between them lies on the crown's outside and faces as
        // that does.
        float outer = 1.0f - 1.0f / s.widen;
        float3 back = float3(direction.z * p.turn.y - direction.x * p.turn.x, -direction.y,
                             -direction.z * p.turn.x - direction.x * p.turn.y);
        local += back * (outer * GrassCrownSpan(shape, local, back).y);
        float top = clamp((local.y - shape.crownMiddle) / shape.crownHalf, -1.0f, 1.0f);
        open = lerp(open, 0.8f + 0.2f * top, outer);
        float3 round = float3(local.x / shape.crownRadius, top * shape.crownRadius / shape.crownHalf,
                              local.z / shape.crownRadius);
        round = float3(round.x * p.turn.x + round.z * p.turn.y, round.y, round.z * p.turn.x - round.x * p.turn.y);
        r.normal = normalize(lerp(r.normal, normalize(round + float3(0.0f, 1e-4f, 0.0f)), 0.85f * outer));
    }
    r.normal = dot(r.normal, direction) > -0.02f ? normalize(r.normal - direction * (dot(r.normal, direction) + 0.05f))
                                                 : r.normal;
    float sun = GrassCrownLight(shape, local, sunLocal);
    float above = GrassAreaAbove(d, place.y, d.height * ground.tall, d.leafArea * ground.density * ground.tall,
                                 shrub ? 0.0f : 0.7f * GrassHeadsAt(d, p.xz).w);
    float sky = open * SkyThrough(above);
    sun *= ThroughTo(Through(above, d.sun.y), GrassHash(fleck ^ asuint(p.phase)), along, r.canopy);
    float both = 1.0f + 0.4f * translucency;
    // The shrubs' shade in the ground's map holds this one's own too: only smaller plants take it.
    sun *= shrub ? 1.0f : ground.sunlit;
    r.color = color * (sky * both);
    r.sunlit = sun / max(sky * both, 0.05f);
    r.open = saturate(sky * both);
    r.roughness = lerp(kGrassMatt, roughness, d.gloss);
    r.translucency = translucency;
    return r;
}

// The tufts the maps do not show: a field about 1 (x) and how its surface leans, along x and z. `fine`: how much of the
// smallest ones a pixel still shows.
float3 GrassTufts(GrassFrame d, float2 xz, float fine)
{
    int2 origin = int2(d.originX, d.originZ);
    const float kStep = 0.06f;
    float field[3];
    AIR_UNROLL
    for (uint k = 0u; k < 3u; ++k)
    {
        float2 p = xz + kStep * float2(k == 1u ? 1.0f : 0.0f, k == 2u ? 1.0f : 0.0f);
        field[k] = GrassNoise(p / 0.5f, origin * 2) + GrassNoise(p / 2.0f, origin >> 1) +
                   fine * (GrassNoise(p / 0.25f + 19.0f, origin * 4) - 0.5f);
    }
    return float3(field[0], (float2(field[1], field[2]) - field[0]) * (0.18f / kStep)); // tufts of a hand's breadth
}

GrassRecord GroundRecord(GrassFrame d, float3 position, float3 direction, float t)
{
    GrassRecord r = (GrassRecord)0;
    uint level = GrassMapLevelAt(d, position.xz);
    if (level >= kGrassMapLevels)
    {
        return r;
    }
    GrassGround ground = GrassGroundAt(d, position.xz);
    // Only what lies at the maps' ground: not the things that stand on it.
    float texel = kGrassMapTexel * float(1u << level);
    float slope = sqrt(saturate(1.0f - ground.normal.y * ground.normal.y)) / max(ground.normal.y, 0.2f);
    float tolerance = 0.12f + 0.6f * texel * slope + 0.003f * t;
    float here = 1.0f - smoothstep(tolerance, 2.0f * tolerance, abs(position.y - ground.height));
    if (here <= 0.0f || (ground.density <= 0.005f && ground.sunlit > 0.995f))
    {
        return r;
    }
    float muEye = max(dot(ground.normal, -direction), 0.03f);
    float area = d.leafArea * ground.density * ground.tall * here;
    float drawn = GrassBladesShare(d, t, muEye);
    float4 heads = GrassHeadsAt(d, position.xz);
    heads.w *= here;
    float pixel = d.pixelAngle * t / muEye; // of the ground, along the look
    float blur = saturate(1.6f - 2.0f * pixel); // of grain finer than the maps', gone where a pixel covers more than it
    // Heads stand in bunches half a metre across, not as a veil over the sward.
    float bunch = 2.0f * smoothstep(0.35f, 0.65f, GrassNoise(position.xz / 0.5f + 211.0f, int2(d.originX, d.originZ) * 2));
    float headsLeft = heads.w * GrassHeadsMissing(d, t, muEye) * lerp(1.0f, bunch, blur);
    // What the leaves that are missing would hide of the ground: those of the blades the distance leaves out, the short
    // ones that are never drawn (near the camera one sees that they are not there) and the plants' above. And the
    // sward's own look: the light it reflects of the sky's comes back out of a half space of leaves (single scattering,
    // their transmission with it), the short ones' from under the others.
    float low = (kGrassUndrawn - 1.0f) * saturate((d.pixelAngle * t - 0.004f) * 100.0f);
    float missing = area * (1.0f - drawn + low) + headsLeft;
    r.ground = true;
    r.canopy = 1.0f - Through(missing, muEye);
    float under = area * low / max(missing, 1e-4f);
    float3 fresh;
    float dry;
    GrassColorAt(d, position.xz, fresh, dry);
    float2 wind;
    float2 windBefore;
    GrassWindAt(d, position.xz, wind, windBefore);
    // Fronts of wind lay the leaves over, broad side up: a sheen that runs over the sward.
    float gust = clamp(length(wind) / max(0.55f * d.wind.speed, 0.5f) - 1.0f, -0.6f, 1.2f);
    gust *= d.wind.speed > 0.0f ? 1.0f : 0.0f;
    float outwards = 0.55f * (1.0f + d.translucency) * (1.0f - muEye * log((1.0f + muEye) / muEye)) + 0.06f;
    // Tufts and gaps, lit from their side.
    float3 tufts = GrassTufts(d, position.xz, saturate(1.6f - 5.0f * pixel));
    float grain = tufts.x;
    float3 sward = GrassMeanColor(d, fresh, dry);
    // The heads and flowers above it hide the more of it the flatter one looks.
    sward = lerp(sward * Through(heads.w, 0.7f), heads.xyz, 1.0f - Through(headsLeft, muEye));
    sward *= lerp(1.0f, SkyThrough(area * drawn), under);
    sward *= max(1.0f + 1.2f * d.variety * (grain - 1.0f) * blur, 0.2f) * (1.0f + 0.22f * gust);
    r.color = sward * outwards;
    r.normal = normalize(ground.normal - float3(tufts.y, 0.0f, tufts.z) * (d.variety * blur * r.canopy));
    r.translucency = d.translucency;
    // The leaves' gloss is the light's own, not scaled by what the sky's colour is (GrassLeaves).
    float gloss = 0.45f * d.gloss * outwards * (1.0f + 0.5f * gust);
    r.roughness = saturate((1.35f - gloss) / 1.5f);
    r.mirror = d.gloss;
    // Between the leaves, drawn or not: what of the sky and of the sun comes down to the ground.
    float over = kGrassUndrawn * area + heads.w;
    r.open = lerp(1.0f, SkyThrough(over), here);
    if (d.gaps > 0.0f && d.sun.y < 0.95f)
    {
        // The clump on the sun's side shades a gap.
        float tall = max(d.height * ground.tall, 0.6f * d.headsHeight);
        float2 beside = position.xz + d.sun.xz * min(0.6f * tall / max(d.sun.y, 0.2f), 1.5f);
        GrassGround clump = GrassGroundAt(d, beside);
        over = max(over, 0.8f * (kGrassUndrawn * d.leafArea * clump.density * clump.tall + GrassHeadsAt(d, beside).w));
    }
    float sun = lerp(1.0f, Through(over, d.sun.y) / r.open, here);
    r.sunlit = lerp(1.0f, ground.sunlit, here) * lerp(sun, 1.0f / outwards, r.canopy);
    return r;
}

[numthreads(8, 8, 1)]
void Main(uint2 pixel : SV_DispatchThreadID)
{
    StructuredBuffer<FrameData> frames = ResourceDescriptorHeap[g.frameData];
    FrameData f = frames[g.frameSlot];
    if (pixel.x >= f.width || pixel.y >= f.height)
    {
        return;
    }
    GrassFrame d = LoadGrassFrame(g.grass, g.grassOffset);
    Texture2D<uint2> visibility = ResourceDescriptorHeap[g.visibility];
    Texture2D<float> depths = ResourceDescriptorHeap[g.depth];
    uint2 v = visibility[pixel];
    GrassRecord r = (GrassRecord)0;
    if (v.x != 0u)
    {
        // The frame's camera ray, as the passes after it take it.
        float2 size = float2(f.width, f.height);
        float3 direction = CameraRayDirection(f.camera, float2(pixel) + f.jitter + 0.5f, size);
        float3 eye = f.camera.position.xyz;
        float t = d.nearPlane / (max(depths[pixel], 1e-9f) * max(dot(direction, f.camera.forward.xyz), 1e-3f));
        if (IsGrassHit(v.x))
        {
            if ((v.x & kGrassPlantBit) != 0u)
            {
                r = PlantRecord(d, v, eye, direction, t);
            }
            else
            {
                r = BladeRecord(d, v, eye, direction, t);
            }
        }
        else
        {
            StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
            uint id = v.x - 1u;
            // Not a forest's plants (their instances are made elsewhere) nor what moves.
            if ((id & kInstancePlant) == 0u && (instances[id].flags & kInstanceMoving) == 0u)
            {
                r = GroundRecord(d, eye + direction * t, direction, t);
            }
        }
    }
    RWTexture2D<uint4> records = ResourceDescriptorHeap[g.records];
    records[pixel] = GrassPackRecord(r);
}
