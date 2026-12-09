// Grass blades (GrassShared.h, docs/architecture.md §8.31): blade b of patch p from a hash of both, standing on the
// ground the ground map holds, arched by its own lean and bent by the wind (WindField.hlsli) and by what pressed it
// down (the trample map). The mesh shader (GrassBlades.hlsl) makes the blades with this code and the trace kernel and
// the ReSTIR passes make a hit blade's triangle again with it (GrassSurface.hlsli), so both agree on every vertex. The
// including shader declares the sampler gLinearWrap (register s2).
#ifndef AIR_PT_GRASS_BLADE_HLSLI
#define AIR_PT_GRASS_BLADE_HLSLI

#include "air/renderer/shader/WindField.hlsli"
#include "GrassShared.h"

uint GrassHash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float GrassRandom(inout uint state)
{
    state = GrassHash(state + 0x9e3779b9u);
    return float(state >> 8u) * (1.0f / 16777216.0f);
}

// Value noise over a lattice of unit spacing, 0 - 1. `lattice`: what the lattice's cells add to be the world's (the
// render origin's, GrassData::originX / Z, in the noise's cells: a whole number, the origin moving by kilometres).
float GrassNoise(float2 p, int2 lattice)
{
    float2 i = floor(p);
    float2 f = p - i;
    f = f * f * (3.0f - 2.0f * f);
    uint x = uint(int(i.x) + lattice.x);
    uint z = uint(int(i.y) + lattice.y);
    float c[4];
    AIR_UNROLL
    for (uint k = 0u; k < 4u; ++k)
    {
        uint h = GrassHash((x + (k & 1u)) * 0x8da6b343u ^ GrassHash((z + (k >> 1u)) * 0xd8163841u + 0x632be5abu));
        c[k] = float(h >> 8u) * (1.0f / 16777216.0f);
    }
    return lerp(lerp(c[0], c[1], f.x), lerp(c[2], c[3], f.x), f.y);
}

bool IsGrassHit(uint instance)
{
    return (instance & kGrassHitBit) != 0u && instance != 0xFFFFFFFFu;
}

// The ground map at a world point: height, normal x and z, density; bilinear, wrapping like the map, except across a
// step (a table's or a rock's edge), where the texel the point lies in holds: a blend would stand blades in the air
// between the two levels.
float4 GrassGround(GrassData d, float2 xz)
{
    Texture2D<float4> map = ResourceDescriptorHeap[d.groundMap];
    float2 uv = xz / (kGrassMapTexel * float(kGrassMapSize));
    float4 h = map.GatherRed(gLinearWrap, uv);
    if (max(max(h.x, h.y), max(h.z, h.w)) - min(min(h.x, h.y), min(h.z, h.w)) > 0.3f)
    {
        int2 texel = int2(floor(xz / kGrassMapTexel)) & int(kGrassMapSize - 1u);
        return map.Load(int3(texel, 0));
    }
    return map.SampleLevel(gLinearWrap, uv, 0.0f);
}

// The level of detail of a patch `distance` metres from the camera: 0 (4 segments) .. kGrassLevels - 1 (1).
uint GrassLevel(GrassData d, float distance)
{
    float r = distance / d.fullDistance;
    return r < 0.6f ? 0u : (r < 1.5f ? 1u : (r < 3.0f ? 2u : 3u));
}

// How many blades patch p has this frame: all of its density's within fullDistance, beyond fewer by the square of the
// distance (each wider, GrassWiden), none beyond the radius (faded out before it). Fractional: the last blade grows in
// as the count passes it.
float GrassPatchBlades(GrassData d, int2 patch, out float distance, out float4 ground)
{
    float2 centre = (float2(patch) + 0.5f) * kGrassPatchSize;
    ground = GrassGround(d, centre);
    distance = length(float3(centre.x, ground.x, centre.y) - d.camera.xyz);
    float keep = min(1.0f, (d.fullDistance * d.fullDistance) / max(distance * distance, 1e-6f));
    keep *= saturate((d.radius - distance) / (0.15f * d.radius));
    return min(d.density * kGrassPatchSize * kGrassPatchSize * saturate(ground.w), float(kGrassMaxBlades)) * keep;
}

// How much wider a blade `distance` metres away is than near the camera: by the distance's 1.5th power, so the blades
// of a square metre cover a little more of it the farther it is (as far grass covers the ground it stands on).
float GrassWiden(GrassData d, float distance)
{
    float r = max(1.0f, distance / d.fullDistance);
    return r * sqrt(r);
}

struct GrassBlade
{
    float3 root;
    float3 control; // the quadratic curve's middle point
    float3 tip;
    float3 side;  // unit, horizontal: across the blade
    float width;  // at its base; 0: no blade
    float3 color; // its albedo half way up (GrassBladeColor)
    float dryTip; // how far its tip has dried, 0 - 1
    float roughness;
};

// Blade b of patch p, where it is this frame or (previous) was the frame before: only the wind's phases differ.
GrassBlade MakeGrassBlade(GrassData d, int2 patch, uint blade, bool previous)
{
    // The patch's place in the world (two patches a metre) seeds it: the blades stay where the render origin moves.
    int2 origin = int2(d.originX, d.originZ);
    int2 world = patch + 2 * origin;
    uint state = GrassHash(uint(world.x) * 0x8da6b343u ^ GrassHash(uint(world.y) * 0xd8163841u ^ blade * 0xcb1ab31fu));
    // One draw a statement: the order of a call's arguments is the compiler's to choose.
    float across = GrassRandom(state);
    float along = GrassRandom(state);
    float2 xz = (float2(patch) + float2(across, along)) * kGrassPatchSize;
    float distance;
    float4 centre;
    float count = GrassPatchBlades(d, patch, distance, centre);
    float4 ground = GrassGround(d, xz);
    // Where the ground's density falls within the patch, its blades thin out with it.
    bool dense = GrassRandom(state) * max(centre.w, 1e-3f) <= ground.w;
    float present = saturate(count - float(blade)) * (dense ? 1.0f : 0.0f);
    // Tufts (some 0.45 m across) with shorter grass between them, and the sward's height wandering over metres.
    // (Lattices of powers of two metres, which divide the origin's steps: arithmetic shifts floor them.)
    float tuft = smoothstep(0.15f, 0.85f, GrassNoise(xz / 0.5f, 2 * origin));
    float sward = lerp(0.75f, 1.2f, GrassNoise(xz / 4.0f + 17.0f, origin >> 2));
    float height = d.height * (0.55f + 0.9f * GrassRandom(state)) * lerp(0.35f, 1.15f, tuft) * sward;
    height *= lerp(0.6f, 1.0f, saturate(ground.w)) * present;

    GrassBlade b;
    b.width = present > 0.0f ? d.width * (0.5f + 0.9f * GrassRandom(state)) * GrassWiden(d, distance) : 0.0f;
    float facing = GrassRandom(state) * 6.2831853f;
    b.side = float3(cos(facing), 0.0f, sin(facing));
    b.root = float3(xz.x, ground.x - d.sink, xz.y);
    // Its own arch over its face, the wind half way up it (none in calm air) and what pressed it down.
    float arch = GrassRandom(state);
    float3 offset = float3(-b.side.z, 0.0f, b.side.x) * (height * (0.05f + 0.6f * arch * sqrt(arch)));
    WindData w = d.wind;
    if (previous)
    {
        AIR_UNROLL
        for (uint i = 0u; i < kWindEddyModes; ++i)
        {
            w.eddies[i].phase = d.previousPhases[i >> 2u][i & 3u];
        }
        AIR_UNROLL
        for (uint j = 0u; j < kWindGustModes; ++j)
        {
            w.gusts[j].z = d.previousPhases[3u][j];
        }
    }
    float3 air = WindVelocity(w, b.root + float3(0.0f, 0.5f * height, 0.0f), 0.5f * height);
    float2 pressed = float2(0.0f, 0.0f);
    int2 t = int2(floor(xz / kTrampleMapTexel)) - int2(d.trampleOriginX, d.trampleOriginZ);
    int last = int(kTrampleMapSize) - 1;
    if (d.trampleMap != 0xFFFFFFFFu && all(t >= int2(1, 1)) && all(t < int2(last, last)))
    {
        Texture2D<float4> trample = ResourceDescriptorHeap[d.trampleMap];
        pressed = trample.SampleLevel(gLinearWrap, xz / (kTrampleMapTexel * float(kTrampleMapSize)), 0.0f).xy;
    }
    float flat = saturate(length(pressed));
    offset += float3(air.x, 0.0f, air.z) * (d.stiffness * height * (1.0f - flat));
    offset += float3(pressed.x, 0.0f, pressed.y) * (1.05f * height);
    float reach = length(offset);
    float most = lerp(0.92f, 0.97f, flat) * height; // pressed blades lie flatter
    offset *= reach > most ? most / reach : 1.0f;
    float rise = sqrt(max(height * height - dot(offset, offset), 0.0144f * height * height));
    b.tip = b.root + float3(offset.x, rise, offset.z);
    b.control = b.root + float3(0.0f, 0.62f * rise, 0.0f) + 0.18f * offset;

    // Colour: the hue of the ground's albedo under it (the turf's photo) at a leaf's lightness, warmer or cooler,
    // now and then a dry blade, a third of them with drying tips.
    Texture2D<float4> groundColor = ResourceDescriptorHeap[d.groundColor];
    float3 soil = groundColor.SampleLevel(gLinearWrap, xz / (kGrassMapTexel * float(kGrassMapSize)), 0.0f).xyz;
    float luminance = dot(soil, float3(0.2126f, 0.7152f, 0.0722f));
    float3 hue = luminance > 1e-4f ? min(soil / luminance, float3(3.0f, 3.0f, 3.0f)) : float3(0.6f, 1.2f, 0.3f);
    // Patches some metres across lean yellower or bluer, lighter or darker.
    float warm = GrassRandom(state) - 0.5f + 0.9f * (GrassNoise(xz / 2.0f + 41.0f, origin >> 1) - 0.5f);
    float light = (0.7f + 0.6f * GrassRandom(state)) * lerp(0.8f, 1.2f, GrassNoise(xz / 2.0f + 7.0f, origin >> 1));
    b.color = hue * (0.07f * light) * float3(1.0f + 0.5f * warm, 1.0f, 1.0f - 0.6f * warm);
    if (GrassRandom(state) < 0.025f)
    {
        b.color = float3(0.24f, 0.2f, 0.09f) * (0.6f + 0.4f * GrassRandom(state));
    }
    b.dryTip = GrassRandom(state) < 0.22f ? 0.25f + 0.45f * GrassRandom(state) : 0.0f;
    b.roughness = 0.4f + 0.25f * GrassRandom(state);
    return b;
}

// Vertex k of a blade of `segments` segments: pairs (left, right) up the blade, then its tip. Its normal is the
// blade's face leaning out towards its edge (a blade's cross-section is curved); uv: across 0 - 1, along 0 - 1.
void GrassBladeVertex(GrassBlade b, uint segments, uint k, out float3 position, out float3 normal, out float2 uv)
{
    bool tip = k >= 2u * segments;
    float t = tip ? 1.0f : float(k >> 1u) / float(segments);
    t = 1.0f - pow(1.0f - t, 1.3f); // shorter segments towards the tip, where the blade bends most
    float s = tip ? 0.0f : ((k & 1u) != 0u ? 1.0f : -1.0f);
    float3 along = 2.0f * (1.0f - t) * (b.control - b.root) + 2.0f * t * (b.tip - b.control);
    float halfWidth = 0.5f * b.width * (1.0f - pow(t, 1.8f)) * (0.9f + 0.35f * sin(3.14159265f * t));
    float3 curve = (1.0f - t) * (1.0f - t) * b.root + 2.0f * t * (1.0f - t) * b.control + t * t * b.tip;
    position = curve + b.side * (s * halfWidth);
    float3 face = cross(b.side, along);
    face = dot(face, face) > 1e-20f ? normalize(face) : float3(0.0f, 1.0f, 0.0f);
    normal = normalize(face + b.side * (0.3f * s));
    uv = float2(0.5f + 0.5f * s, t);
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

// A patch coordinate from its low 16 bits, the one nearest the camera's.
int GrassUnwrap(uint bits, float camera)
{
    int reference = int(floor(camera / kGrassPatchSize));
    int delta = int((bits - uint(reference)) & 0xFFFFu);
    return reference + (delta >= 32768 ? delta - 65536 : delta);
}

uint2 GrassHitIds(int2 patch, uint level, uint blade, uint tri)
{
    return uint2(kGrassHitBit | (uint(patch.x) & 0xFFFFu) | (level << 16u),
                 (uint(patch.y) & 0xFFFFu) | (blade << 16u) | (tri << 24u));
}

// A hit blade's triangle (its ids as HitInfo keeps them): its corners in the world, their normals and uvs, and the
// blade (`previous`: where they were the frame before).
void GrassTriangle(GrassData d, uint instance, uint primitive, bool previous, out float3 p[3], out float3 n[3],
                   out float2 uv[3], out GrassBlade blade)
{
    int2 patch = int2(GrassUnwrap(instance & 0xFFFFu, d.camera.x), GrassUnwrap(primitive & 0xFFFFu, d.camera.z));
    uint segments = kGrassLevels - ((instance >> 16u) & 3u);
    blade = MakeGrassBlade(d, patch, (primitive >> 16u) & 0xFFu, previous);
    uint3 corners = GrassBladeTriangle(segments, (primitive >> 24u) & 7u);
    GrassBladeVertex(blade, segments, corners.x, p[0], n[0], uv[0]);
    GrassBladeVertex(blade, segments, corners.y, p[1], n[1], uv[1]);
    GrassBladeVertex(blade, segments, corners.z, p[2], n[2], uv[2]);
}

// A blade's albedo at uv: darker towards its root (the sward shades its own depths), its dried tip, a lighter midrib
// and fine veins along it.
float3 GrassBladeColor(GrassBlade b, float2 uv)
{
    float3 c = b.color * lerp(0.3f, 1.15f, smoothstep(0.0f, 0.75f, uv.y));
    c = lerp(c, float3(0.22f, 0.18f, 0.07f), b.dryTip * smoothstep(0.75f, 1.0f, uv.y));
    float rib = 1.0f - abs(uv.x - 0.5f) * 2.0f;
    float veins = 0.5f + 0.5f * cos(uv.x * 6.2831853f * 5.0f);
    return c * (1.0f + 0.18f * rib * rib * rib * rib) * (1.0f - 0.08f * veins);
}

#endif
