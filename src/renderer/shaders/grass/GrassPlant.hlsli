// The plants among the raster grass's blades (GrassPlantShared.h, docs/architecture.md §8.31): what stands in place
// `index` of a layer's cell, by a hash of the place, and the corners of a quad of its template, bent by the wind and by
// what pressed it down. The mesh shader (GrassPlants.hlsl) draws them with this code and GrassSurfaces.hlsl makes a
// visible one's quad again with it.
#ifndef AIR_PT_GRASS_PLANT_HLSLI
#define AIR_PT_GRASS_PLANT_HLSLI

#include "GrassBlade.hlsli"
#include "air/renderer/shader/GrassPlantShared.h"
#include "air/renderer/shader/GrassThin.hlsli"

GrassPlantLayer LoadGrassPlantLayer(GrassFrame d, uint index)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[d.plants];
    return data.Load<GrassPlantLayer>(d.plantsOffset + index * 96u);
}

GrassPlantTemplate LoadGrassPlantTemplate(GrassFrame d, uint index)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[d.plants];
    return data.Load<GrassPlantTemplate>(d.templatesOffset + index * 32u);
}

GrassPlantQuad LoadGrassPlantQuad(GrassFrame d, uint index)
{
    ByteAddressBuffer data = ResourceDescriptorHeap[d.plantQuads];
    return data.Load<GrassPlantQuad>(index * 32u);
}

struct GrassPlant
{
    bool there;
    float2 xz;
    float2 turn; // the cosine and sine of its yaw
    float scale; // of its template
    uint shape;  // its template
    float phase;
    float light; // how light and how warm it is among its kind, about 0
    float warm;
    float size;  // its share of its size the ground there lets it reach
};

// How thick the layer's plants stand at xz, 0 - 1: in patches, a field over patchSize metres broken up by a finer one,
// above the patches' edge.
float GrassPlantPatches(GrassFrame d, GrassPlantLayer l, uint layer, float2 xz)
{
    int2 lattice = int2(round(float2(d.originX, d.originZ) / l.patchSize));
    float2 shift = 19.7f * float(layer + 1u) + float2(0.0f, 7.3f * float(layer));
    float field = 0.65f * GrassNoise(xz / l.patchSize + shift, lattice) +
                  0.35f * GrassNoise(xz * 4.0f / l.patchSize + shift, lattice * 4);
    return smoothstep(l.patchShare - 0.07f, l.patchShare + 0.07f, field);
}

// What of all layers' plants stands above the sward at xz, GrassHeadsAt's.
float4 GrassHeadsOver(GrassFrame d, float2 xz, float density)
{
    float4 sum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint layer = 0u; layer < min(d.plantLayers, kGrassMaxPlantLayers); ++layer)
    {
        GrassPlantLayer l = LoadGrassPlantLayer(d, layer);
        if (l.headArea > 0.0f)
        {
            float plants = l.share * float(l.places) / (l.cell * l.cell) * GrassPlantPatches(d, l, layer, xz);
            float area = l.headArea * plants;
            sum += float4(l.headColor * area, area);
        }
    }
    sum.xyz /= max(sum.w, 1e-6f);
    sum.w *= smoothstep(0.2f, 0.6f, density);
    return sum;
}

// Whether a plant stands in place `index` of the layer's cell, and what is the same for it from any distance.
GrassPlant GrassPlantAt(GrassFrame d, GrassPlantLayer l, uint layer, int2 cell, uint index)
{
    int2 origin = int2(d.originX, d.originZ);
    int2 world = cell + int2(round(float2(origin) / l.cell));
    uint state = GrassHash(uint(world.x) * 0x9e3779b1u ^
                           GrassHash(uint(world.y) * 0x85ebca77u ^ (index + 64u * layer + 0x5000u) * 0xc2b2ae3du));
    GrassPlant p;
    float across = GrassRandom(state);
    float along = GrassRandom(state);
    p.xz = (float2(cell) + float2(across, along)) * l.cell;
    float taken = GrassRandom(state);
    p.there = taken < l.share;
    p.turn = float2(1.0f, 0.0f);
    p.scale = 0.0f;
    p.shape = l.firstTemplate;
    p.phase = 0.0f;
    p.light = 0.0f;
    p.warm = 0.0f;
    p.size = 0.0f;
    if (!p.there)
    {
        return p;
    }
    float here = GrassPlantPatches(d, l, layer, p.xz);
    p.there = taken < l.share * here;
    float yaw = GrassRandom(state) * 6.2831853f;
    if ((l.flags & kGrassPlantLee) != 0u && d.wind.speed > 0.0f)
    {
        // Down the prevailing wind, give or take a radian.
        yaw = yaw / 3.14159265f - 1.0f - atan2(d.wind.mean.z, d.wind.mean.x);
    }
    p.turn = float2(cos(yaw), sin(yaw));
    float big = GrassRandom(state);
    p.scale = lerp(l.minScale, l.maxScale, big) * lerp(0.75f, 1.0f, here);
    p.shape = l.firstTemplate + min(uint(GrassRandom(state) * float(l.templates)), l.templates - 1u);
    p.phase = GrassRandom(state);
    p.light = GrassRandom(state) - 0.5f;
    p.warm = GrassRandom(state) - 0.5f;
    p.size = 1.0f;
    return p;
}

// How much of a layer is drawn `distance` metres away.
struct GrassPlantDetail
{
    float places; // of a cell's (fractional: the last plant grows in)
    float share;  // of a template's quads
};

GrassPlantDetail GrassPlantDetailAt(GrassPlantLayer l, float distance)
{
    float r = distance / l.fullDistance;
    GrassPlantDetail detail;
    detail.places = float(l.places) * pow(max(r / kGrassPlantsStand, 1.0f), -l.thinning);
    detail.share = pow(max(r, 1.0f), -l.simplifying);
    return detail;
}

// A plant's stand: where it is rooted, how large it is drawn there and how it leans.
struct GrassStand
{
    float3 root;
    float distance;
    float scale;
    float quads; // of its template (fractional: the last grows in)
    float widen; // of its leaves on a side, for those left out
    float2 bend; // metres its top gives per metre of its height, this frame and the frame before
    float2 bendBefore;
    float2 wind;
    float2 windBefore;
};

// Metres from the camera to the last of a layer's plants where it looks at the ground by `facing` (GrassFacing). Shrubs
// stand above everything: from any side as far.
float GrassPlantRadius(GrassPlantLayer l, float facing)
{
    return l.radius * ((l.flags & kGrassPlantShades) != 0u ? 1.0f : GrassPlantsReach(facing));
}

// How many of a template's quads, its first, hold the plant up.
float GrassPlantFrame(GrassPlantLayer l)
{
    return l.leastQuads - float((l.flags & kGrassPlantShades) != 0u ? kGrassLeastShrubQuads : kGrassLeastQuads);
}

GrassStand GrassStandAt(GrassFrame d, GrassPlantLayer l, GrassPlantTemplate t, GrassPlant p, uint index,
                        GrassGround ground)
{
    GrassStand s;
    s.root = float3(p.xz.x, ground.height - 0.02f, p.xz.y);
    s.distance = length(s.root - d.eye);
    GrassPlantDetail detail = GrassPlantDetailAt(l, s.distance);
    float radius = GrassPlantRadius(l, GrassFacing(d, ground.normal, s.root));
    float grown = saturate(detail.places - float(index)) * saturate((radius - s.distance) / (0.2f * radius)) *
                  smoothstep(0.2f, 0.6f, ground.density);
    s.scale = p.scale * grown;
    s.quads = min(max(float(t.quads) * detail.share, l.leastQuads), float(t.quads));
    // (What holds it up is never left out.)
    s.widen = sqrt(max(float(t.quads) - GrassPlantFrame(l), 1.0f) / max(s.quads - GrassPlantFrame(l), 1.0f));
    float2 pressed;
    float2 pressedBefore;
    GrassPressedAt(d, p.xz, pressed, pressedBefore);
    GrassWindAt(d, p.xz, s.wind, s.windBefore);
    float free = 1.0f - saturate(length(pressed));
    float freeBefore = 1.0f - saturate(length(pressedBefore));
    s.bend = (s.wind + 12.0f * GrassSway(s.wind, p.phase, d.time)) * (l.sway * free) + pressed;
    s.bendBefore = (s.windBefore + 12.0f * GrassSway(s.windBefore, p.phase, d.previousTime)) * (l.sway * freeBefore) +
                   pressedBefore;
    return s;
}

// A point of the template (its own metres) in the world, less the plant's root.
float3 GrassPlantPoint(GrassPlant p, GrassStand s, GrassPlantTemplate t, float3 c, float2 bend)
{
    float3 r = float3(c.x * p.turn.x + c.z * p.turn.y, c.y, c.z * p.turn.x - c.x * p.turn.y) * s.scale;
    // It leans the more the higher up, keeping its length.
    float height = max(t.height * s.scale, 1e-4f);
    float up = saturate(r.y / height);
    float2 lean = bend * up;
    float amount = length(lean);
    lean *= amount > 0.96f ? 0.96f / amount : 1.0f;
    float upright = sqrt(1.0f - dot(lean, lean));
    r.xz += lean * max(r.y, 0.0f);
    r.y *= upright;
    return r;
}

struct GrassQuadLook
{
    bool stem;
    bool strip; // a stem or a flat length of leaf: straight sides
    bool petal;
    float3 color;
    float translucency;
    float3 facing; // what it stands on faces: its crown's outside (the template's axes)
    float open;    // how open its place is to the sky
    float own;     // the share of the least width anything is drawn at that is its own
    float shape;   // GrassPlantQuad's: where a leaf is widest, a strip's taper
    uint leaf;     // a broad leaf's strip: GrassPlantQuad::leaf
};

float3 GrassOctDecode(uint bits)
{
    float2 o = float2(float(bits & 0xFFu), float((bits >> 8u) & 0xFFu)) * (2.0f / 255.0f) - 1.0f;
    float3 n = float3(o.x, 1.0f - abs(o.x) - abs(o.y), o.y);
    if (n.y < 0.0f)
    {
        float2 s = float2(n.x >= 0.0f ? 1.0f : -1.0f, n.z >= 0.0f ? 1.0f : -1.0f);
        n.xz = (1.0f - abs(n.zx)) * s;
    }
    return normalize(n);
}

// Quad `index` of the plant's template: its corners less the plant's root, this frame and the frame before. The
// triangles are (0, 1, 3) and (0, 3, 2).
void GrassPlantCorners(GrassFrame d, GrassPlantLayer l, GrassPlantTemplate t, GrassPlant p, GrassStand s,
                       GrassPlantQuad quad, uint index, out float3 now[4], out float3 before[4], out GrassQuadLook look)
{
    float3 base = float3(f16tof32(quad.base0), f16tof32(quad.base0 >> 16u), f16tof32(quad.base1));
    float3 axis = float3(f16tof32(quad.base1 >> 16u), f16tof32(quad.axis), f16tof32(quad.axis >> 16u));
    float3 side = float3(f16tof32(quad.side0), f16tof32(quad.side0 >> 16u), f16tof32(quad.side1));
    float shape = float((quad.side1 >> 16u) & 0xFFu) * (1.0f / 255.0f);
    uint flags = quad.side1 >> 24u;
    look.stem = (flags & kGrassQuadStem) != 0u;
    look.strip = (flags & (kGrassQuadStem | kGrassQuadStrip)) != 0u;
    look.petal = (flags & kGrassQuadPetal) != 0u;
    float4 color = float4(float(quad.color & 0xFFu), float((quad.color >> 8u) & 0xFFu),
                          float((quad.color >> 16u) & 0xFFu), float(quad.color >> 24u)) * (1.0f / 255.0f);
    look.color = color.xyz * color.xyz;
    look.translucency = color.w;
    look.facing = GrassOctDecode(quad.normal);
    look.open = float((quad.normal >> 16u) & 0xFFu) * (1.0f / 255.0f);
    look.shape = shape;
    look.leaf = quad.leaf;
    float phase = float(quad.normal >> 24u) * (1.0f / 255.0f);

    float grown = saturate(s.quads - float(index));
    float pixel = (look.strip ? 0.35f : 0.3f) * d.pixelAngle * s.distance / max(s.scale, 1e-6f);
    look.own = saturate(length(side) / max(pixel, 1e-7f));
    axis *= look.strip ? 1.0f : s.widen * grown;
    // (A strip takes all of it across, but no more than makes it a little wider than it is, or than a pixel: a far bunch
    // of leaves is no sheaf of daggers.)
    float across = min(s.widen * s.widen, max(1.4f, 1.3f * pixel / max(length(side), 1e-7f)));
    side *= grown * (look.strip ? (float(index) < GrassPlantFrame(l) ? 1.0f : across) : s.widen);
    // Nothing is drawn much thinner than a pixel. Of what is thinner, stems and hanging grains mostly, so many are left
    // out, by a hash, that the others cover what all of them would: drawn all of them, as wide as that, they lie over
    // a meadow as a haze.
    float share = length(side) / max(pixel, 1e-7f);
    if (share < 1.0f)
    {
        uint state = GrassHash(index * 0x9e3779b1u ^ asuint(p.phase));
        side *= GrassThinned(share, GrassRandom(state)) / max(share, 1e-6f);
    }

    float3 corners[4];
    if (look.strip)
    {
        if (look.stem)
        {
            // Across the sight of it: the eye in the template's axes.
            float3 eye = d.eye - s.root;
            eye = float3(eye.x * p.turn.x - eye.z * p.turn.y, eye.y, eye.z * p.turn.x + eye.x * p.turn.y);
            float3 beside = cross(axis, eye - base * s.scale);
            float amount = length(beside);
            side = amount > 1e-9f ? beside * (length(side) / amount) : side;
        }
        corners[0] = base - side;
        corners[1] = base + side;
        corners[2] = base + axis - side * shape;
        corners[3] = base + axis + side * shape;
    }
    else
    {
        // A leaf's halves fold up along its rib.
        float3 face = cross(axis, side);
        float faceLength = length(face);
        float3 fold = faceLength > 1e-9f ? face * (0.3f * length(side) / faceLength) : float3(0.0f, 0.0f, 0.0f);
        fold *= fold.y < 0.0f ? -1.0f : 1.0f;
        corners[0] = base;
        corners[1] = base + axis * shape - side + fold;
        corners[2] = base + axis * shape + side + fold;
        corners[3] = base + axis;
    }
    AIR_UNROLL
    for (uint k = 0u; k < 4u; ++k)
    {
        now[k] = GrassPlantPoint(p, s, t, corners[k], s.bend);
        before[k] = GrassPlantPoint(p, s, t, corners[k], s.bendBefore);
    }
    if (!look.strip && l.flutter > 0.0f)
    {
        // The leaf turns about its base.
        float cycles = (128.0f + floor(phase * 96.0f)) / kGrassTimeWrap; // 2 - 3.5 a second
        float reach = length(axis) * s.scale * l.flutter;
        float3 away = float3(look.facing.x, 0.4f, look.facing.z) * reach;
        float turnNow = sin(6.2831853f * (frac(cycles * d.time) + phase + p.phase)) *
                        min(0.06f * length(s.wind), 0.45f);
        float turnBefore = sin(6.2831853f * (frac(cycles * d.previousTime) + phase + p.phase)) *
                           min(0.06f * length(s.windBefore), 0.45f);
        now[1] += away * (turnNow * shape);
        now[2] += away * (turnNow * shape);
        now[3] += away * turnNow;
        before[1] += away * (turnBefore * shape);
        before[2] += away * (turnBefore * shape);
        before[3] += away * turnBefore;
    }
}

// Where a ray from a point (its plant's axes and metres, scale 1) comes into the plant's crown, the ellipsoid its leaves
// lie in evenly, and where out of it again: metres along the unit vector `way`, 0 where it does not.
float2 GrassCrownSpan(GrassPlantTemplate t, float3 p, float3 way)
{
    float3 radii = float3(t.crownRadius, t.crownHalf, t.crownRadius);
    float3 o = (p - float3(0.0f, t.crownMiddle, 0.0f)) / radii;
    float3 v = way / radii;
    float a = dot(v, v);
    float b = dot(o, v);
    float root = sqrt(max(b * b - a * (dot(o, o) - 1.0f), 0.0f));
    return root > 0.0f ? max(float2(-b - root, -b + root) / a, 0.0f) : float2(0.0f, 0.0f);
}

// How much of the sun's light comes through a crown to a point in or behind it.
float GrassCrownLight(GrassPlantTemplate t, float3 p, float3 sun)
{
    float2 span = GrassCrownSpan(t, p, sun);
    return exp(-t.opacity * (span.y - span.x));
}

// The share of the sun's light at a point `lift` metres above the ground at xz that the shrubs around let through.
// `ground`: the ground's there, taken for theirs too.
float GrassShrubShade(GrassFrame d, float2 xz, float height, float3 normal, float density)
{
    float light = 1.0f;
    if ((d.flags & kGrassHasSun) == 0u || d.sun.y < 0.02f || density <= 0.2f)
    {
        return light;
    }
    float2 slide = d.sun.xz / max(d.sun.y, 0.12f); // metres its shadow falls away per metre of height
    for (uint layer = 0u; layer < min(d.plantLayers, kGrassMaxPlantLayers); ++layer)
    {
        GrassPlantLayer l = LoadGrassPlantLayer(d, layer);
        if ((l.flags & kGrassPlantShades) == 0u)
        {
            continue;
        }
        GrassPlantTemplate first = LoadGrassPlantTemplate(d, l.firstTemplate);
        float tallest = 1.2f * first.height * l.maxScale;
        float broadest = 1.3f * first.crownRadius * l.maxScale;
        float2 far = xz + slide * tallest;
        int2 lo = int2(floor((min(xz, far) - broadest) / l.cell));
        int2 hi = min(int2(floor((max(xz, far) + broadest) / l.cell)), lo + 5);
        for (int z = lo.y; z <= hi.y; ++z)
        {
            for (int x = lo.x; x <= hi.x; ++x)
            {
                for (uint i = 0u; i < l.places; ++i)
                {
                    GrassPlant p = GrassPlantAt(d, l, layer, int2(x, z), i);
                    if (!p.there)
                    {
                        continue;
                    }
                    GrassPlantTemplate t = LoadGrassPlantTemplate(d, p.shape);
                    float2 apart = xz - p.xz;
                    float rooted = height - dot(normal.xz, -apart) / max(normal.y, 0.3f);
                    float3 q = float3(apart.x, height + 0.5f * d.height - rooted, apart.y) / p.scale;
                    light *= GrassCrownLight(t, q, d.sun);
                }
            }
        }
    }
    return light;
}

uint2 GrassPlantIds(uint layer, int2 cell, uint plant, uint quad, uint tri)
{
    return uint2(kGrassHitBit | kGrassPlantBit | tri | (quad << 1u) | (plant << 17u) | (layer << 22u),
                 (uint(cell.x) & 0xFFFFu) | ((uint(cell.y) & 0xFFFFu) << 16u));
}

#endif
