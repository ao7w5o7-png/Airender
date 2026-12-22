// The forest's plants on the GPU (docs/architecture.md §8.42), shared by C++ and HLSL.
#ifndef AIR_RENDERER_FOREST_SHARED_H
#define AIR_RENDERER_FOREST_SHARED_H

#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/WindShared.h"

#ifdef __cplusplus
#include <bit>

namespace air::gpu
{
using namespace air::hlsl;
#endif

#ifdef __cplusplus
AIR_INLINE uint PlantCountBits(uint v)
{
    return uint(std::popcount(v));
}
#else
uint PlantCountBits(uint v)
{
    return countbits(v);
}
#endif

// The micro-triangle of an opacity micromap of `level` (4^level micro-triangles, laid along the API's space-filling
// curve; renderer::OpacityMicroTriangle) that holds a hit's barycentrics (of the triangle's vertices 1 and 2): the
// curve's index from the micro-triangle's discrete barycentrics, a level of the curve's hierarchy at a time, coarsest
// first. Bit pair k of the index: whether the micro-triangle lies in the middle (inverted) one of its parent's four
// (the parent's discrete u and w agree there), and which of the other three it is, the curve's turn so far (the
// middles above it) deciding the order.
AIR_INLINE uint OpacityMicroTriangleIndex(float2 barycentrics, uint level)
{
    float n = float(1u << level);
    float w = 1.0f - barycentrics.x - barycentrics.y;
    uint top = (1u << level) - 1u;
    uint iu = uint(clamp(floor(barycentrics.x * n), 0.0f, float(top)));
    uint iv = uint(clamp(floor(barycentrics.y * n), 0.0f, float(top)));
    uint iw = uint(clamp(floor(w * n), 0.0f, float(top)));
    uint index = 0u;
    uint turned = 0u;
    for (uint k = level; k-- > 0u;)
    {
        uint u = (iu >> k) & 1u;
        uint v = (iv >> k) & 1u;
        uint middle = 1u - (u ^ (iw >> k & 1u));
        uint t = middle != 0u ? 1u - u : (u ^ turned);
        uint second = t ^ v ^ middle;
        turned ^= middle;
        index |= (middle << (2u * k)) | (second << (2u * k + 1u));
    }
    return index;
}

// What a card shows at a fragment from one side (renderer::PlantCards): the shading normal in the card's frame (u along
// the card's first edge, v along its second, the normal u x v), octahedral, 12 bits a coordinate; the material (an
// offset to the instance's first, 4 bits); the occlusion (4 bits, 15: open); the texture coordinates' fractions
// (textures repeat), unorm16 each.
struct PlantCardRecord
{
    uint normal; // x: bits 0 - 11, y: 12 - 23, material: 24 - 27, occlusion: 28 - 31
    uint uv;     // u: bits 0 - 15, v: 16 - 31
};
#ifdef __cplusplus
static_assert(sizeof(PlantCardRecord) == 8);
#endif

AIR_INLINE uint PlantEncodeCardRecordNormal(float3 n, uint material, float occlusion)
{
    float s = (n.x < 0.0f ? -n.x : n.x) + (n.y < 0.0f ? -n.y : n.y) + (n.z < 0.0f ? -n.z : n.z);
    float2 p = float2(n.x, n.y) / (s > 0.0f ? s : 1.0f);
    if (n.z < 0.0f)
    {
        float2 f = float2(1.0f - (p.y < 0.0f ? -p.y : p.y), 1.0f - (p.x < 0.0f ? -p.x : p.x));
        p = float2(p.x >= 0.0f ? f.x : -f.x, p.y >= 0.0f ? f.y : -f.y);
    }
    uint x = uint(floor(clamp(p.x * 0.5f + 0.5f, 0.0f, 1.0f) * 4095.0f + 0.5f));
    uint y = uint(floor(clamp(p.y * 0.5f + 0.5f, 0.0f, 1.0f) * 4095.0f + 0.5f));
    uint o = uint(floor(clamp(occlusion, 0.0f, 1.0f) * 15.0f + 0.5f));
    return x | (y << 12u) | ((material & 15u) << 24u) | (o << 28u);
}

AIR_INLINE float3 PlantDecodeCardRecordNormal(uint bits)
{
    float2 p = float2(float(bits & 4095u), float((bits >> 12u) & 4095u)) * (2.0f / 4095.0f) - 1.0f;
    float ax = p.x < 0.0f ? -p.x : p.x;
    float ay = p.y < 0.0f ? -p.y : p.y;
    float3 n = float3(p.x, p.y, 1.0f - ax - ay);
    if (n.z < 0.0f)
    {
        n = float3(p.x >= 0.0f ? 1.0f - ay : ay - 1.0f, p.y >= 0.0f ? 1.0f - ax : ax - 1.0f, n.z);
    }
    return normalize(n);
}

AIR_INLINE uint PlantCardRecordMaterial(uint bits)
{
    return (bits >> 24u) & 15u;
}
AIR_INLINE float PlantCardRecordOcclusion(uint bits)
{
    return float(bits >> 28u) / 15.0f;
}

AIR_INLINE uint PlantEncodeCardRecordUv(float2 uv)
{
    float u = uv.x - floor(uv.x);
    float v = uv.y - floor(uv.y);
    return uint(floor(clamp(u, 0.0f, 1.0f) * 65535.0f + 0.5f)) |
           (uint(floor(clamp(v, 0.0f, 1.0f) * 65535.0f + 0.5f)) << 16u);
}

AIR_INLINE float2 PlantDecodeCardRecordUv(uint bits)
{
    return float2(float(bits & 65535u), float(bits >> 16u)) * (1.0f / 65535.0f);
}

// A card triangle's vertices in a mesh (renderer::Material::plantCards): v is this marker, u the card triangle's index
// in its material's table (exact as a float), the normal the card's.
AIR_CONST float kPlantCardMarker = -1.0e6f;

// A plant's card table (a ByteAddressBuffer, renderer::PlantCardTableWords; read through PlantCards.hlsli): a header
// of four words (triangles, the records' byte offset, 0, 0); per card triangle four (its fragment mask's byte offset,
// its first record pair, its micromap's byte offset, its levels: the micromap's | the fragments' << 8); the fragment
// masks, per triangle (4^fragmentLevel + 31) / 32 pairs of words (32 fragments' bits, how many fragments before them
// hold records); the record pairs (four words each: front, back); each card triangle's micromap, a bit per
// micro-triangle (1: opaque) in (4^level + 31) / 32 words: what the any-hit shader and the raster's pixel shaders test
// where no opacity micromap does.
AIR_CONST uint kPlantCardTableHeader = 16u;

// The record pair of the fragment at bit `bit` of a mask word `bits` (`prefix` fragments before it in its triangle's
// mask hold records), its triangle's first pair `base`: its index (front; the back follows), or ~0u where it holds none
// (the micromap left it transparent).
AIR_INLINE uint PlantCardRecordIndex(uint bits, uint prefix, uint base, uint bit)
{
    if (((bits >> bit) & 1u) == 0u)
    {
        return ~0u;
    }
    return base + prefix + PlantCountBits(bits & ((1u << bit) - 1u));
}

// A forest's plants (renderer::Forest, SceneDesc::forest) as TLAS instances: an instance per part of a plant at its
// level of detail, its InstanceID kInstancePlant | its slot. A slot names the plant and the part, and the GPU makes the
// instance's InstanceData from them (PlantInstanceData, PlantInstances.hlsli): the part's mesh and material, and its
// transform: the part's own (where it rests in the plant), under its bones' poses where the wind moves it
// (PlantPartPose), under the plant's (its turn about +y and its scale, hashed from where it stands, at its place). The
// tables come with the scene's last InstanceData, their header (kInstanceHidden): vertexBuffer the plants
// (StructuredBuffer<PlantData>), indexBuffer the parts (StructuredBuffer<PlantPartData>), materialIndex the slots
// (StructuredBuffer<PlantSlot>), the render origin in objectToWorld's translations (the plants' places are the
// scene's), and in normalToWorld0's bits the motion's tables: x the bones (StructuredBuffer<PlantBoneData>), y the
// levels' moving parents (StructuredBuffer<uint>), z the wind (StructuredBuffer<PlantWindFrame>, one element, written
// every frame), w per slot where the wind has moved its instance (StructuredBuffer<uint>: an index of the posed rows,
// kPlantNoBone: at rest), and in normalToWorld1.x's the posed rows (StructuredBuffer<PlantPosedRows>), both written
// by Forest.Collect every frame the wind blows.
AIR_CONST uint kInstancePlant = 1u << 23u;

struct PlantData
{
    float x; // where it stands, the ground under its trunk (scene metres)
    float y;
    float z;
    uint model;
};

struct PlantPartData
{
    uint vertexBuffer; // the part's mesh and material, as InstanceData's
    uint indexBuffer;
    uint materialIndex;
    uint flags;
    float4 rest0; // the part in its plant: a row-major 3x4 transform
    float4 rest1;
    float4 rest2;
    float4 normal0; // the inverse transpose of rest's 3x3, rows
    float4 normal1;
    float4 normal2;
    // How the wind moves it (renderer::ForestPart::bone, ForestLevel::firstParent): the bone it moves with (an index of
    // the bones' table, kPlantNoBone: it rests), its level's moving parents (an index of their table: per bone of its
    // model, the nearest bone above it that moves at the level; kPlantNoBone: every bone moves, under its own parent),
    // its model's first bone; its plant's bounds at scale 1, a sphere about the point `centre` above its foot
    // (PlantWindReaches: centimetres, the centre in bits 0 - 15, the radius in bits 16 - 31).
    uint bone;
    uint parents;
    uint boneBase;
    uint sphere;
};

struct PlantSlot
{
    uint plant; // kPlantSlotFree: no plant's (a forest's slot given back, ForestScene.h)
    uint part;
};
AIR_CONST uint kPlantSlotFree = 0xFFFFFFFFu;
#ifdef __cplusplus
static_assert(sizeof(PlantData) == 16);
static_assert(sizeof(PlantPartData) == 128);
static_assert(sizeof(PlantSlot) == 8);
#endif

// Thomas Wang's integer hash.
AIR_INLINE uint PlantHash(uint seed)
{
    seed = (seed ^ 61u) ^ (seed >> 16u);
    seed *= 9u;
    seed = seed ^ (seed >> 4u);
    seed *= 0x27d4eb2du;
    seed = seed ^ (seed >> 15u);
    return seed;
}

// A plant's random numbers come from where it stands (the bits of its place's x and z): its turn about +y (radians) and
// its scale (0.8 - 1.0, as the pack's own viewer scales its plants).
AIR_INLINE uint PlantSeed(float x, float z)
{
    return PlantHash(asuint(x) ^ PlantHash(asuint(z) + 0x9e3779b9u));
}
AIR_INLINE float PlantYaw(uint seed)
{
    return float(PlantHash(seed) & 0xFFFFu) * (6.28318530718f / 65536.0f);
}
AIR_INLINE float PlantScale(uint seed)
{
    return 0.8f + 0.2f * float((PlantHash(seed) >> 8u) & 0xFFFFu) * (1.0f / 65536.0f);
}

// A plant's part's transform (rows of a row-major 3x4 object-to-world) and its normals' (the inverse transpose's rows):
// the part's own under the plant's, (c, 0, s, x), (0, scale, 0, y), (-s, 0, c, z) with c and s its yaw's cosine and
// sine times its scale, at its place less `origin`. The plant's normal matrix is its own over the square of its scale.
struct PlantRows
{
    float4 object0;
    float4 object1;
    float4 object2;
    float4 normal0;
    float4 normal1;
    float4 normal2;
};
AIR_INLINE PlantRows PlantInstanceRows(PlantData plant, PlantPartData part, float3 origin)
{
    uint seed = PlantSeed(plant.x, plant.z);
    float yaw = PlantYaw(seed);
    float scale = PlantScale(seed);
    float c = cos(yaw) * scale;
    float s = sin(yaw) * scale;
    float3 t = float3(plant.x, plant.y, plant.z) - origin;
    PlantRows r;
    r.object0 = c * part.rest0 + s * part.rest2 + float4(0.0f, 0.0f, 0.0f, t.x);
    r.object1 = scale * part.rest1 + float4(0.0f, 0.0f, 0.0f, t.y);
    r.object2 = c * part.rest2 - s * part.rest0 + float4(0.0f, 0.0f, 0.0f, t.z);
    float inverse = 1.0f / (scale * scale);
    r.normal0 = (c * part.normal0 + s * part.normal2) * inverse;
    r.normal1 = part.normal1 * (scale * inverse);
    r.normal2 = (c * part.normal2 - s * part.normal0) * inverse;
    return r;
}

// The wind (docs/architecture.md §8.42 "Wind"): every bone of a level that moves turns about its joint, relative to
// the bone above it that moves at that level, and a part moves with its bone and every moving bone above it, while its
// plant is in view (PlantWindReaches: out of it it rests, its instances unchanged from frame to frame). Stateless: a
// function of the bone, the plant (its place: its phase and the gusts there), the wind, the view and the time,
// evaluated where its TLAS instance is written (Forest.Collect, which keeps the result for the shading:
// PlantPosedRows), on the CPU too (renderer::ForestPartPose). The bones' frequencies are multiples of
// 1 / kPlantWindPeriod, so that the time, kept below it, wraps without a jump.
AIR_CONST uint kPlantNoBone = 0xFFFFFFFFu;
AIR_CONST uint kPlantMaxChain = 32u;       // moving bones from a part's to its root, at most
AIR_CONST float kPlantWindPeriod = 256.0f; // seconds
AIR_CONST float kPlantDesignWind = 12.0f;  // m/s: the wind of strength 1 (PlantWindFrame)

// The wind as the plants feel it in a frame and the frame before (ForestScene, from SceneDesc::dynamics.wind).
struct PlantWindFrame
{
    float2 direction; // where it blows to (x, z), unit
    float strength;   // the mean speed over kPlantDesignWind: 1 bends the bones to about half their largest angles
    float gustiness;  // WindData::gustiness
    float time;       // seconds, below kPlantWindPeriod
    float previousTime;
    float previousStrength;
    float previousGustiness;
    float2 previousDirection;
    float pad0;
    float pad1;
    float4 gusts[kWindGustModes]; // WindData::gusts this frame (wave vector x, z, phase, weight) and the frame before
    float4 previousGusts[kWindGustModes];
    // The planes of the view the wind moves plants in, this frame's and the frame before's
    // (renderer::MakePlantWindView: the camera's widened, in the scene's coordinates; a normal into it and its
    // distance). All zero: everywhere.
    float4 view[4];
    float4 previousView[4];
};

// A bone of a forest's model (renderer::ForestBone), at rest in its plant.
struct PlantBoneData
{
    float3 joint;        // where it turns
    uint parent;         // the bone above it (an index of the table), kPlantNoBone: a root
    float3 direction;    // towards its end, unit
    float maxAngle;      // radians: how far the strongest wind turns it relative to its parent
    float frequency;     // its sway's along the wind, Hz (a multiple of 1 / kPlantWindPeriod)
    float sideFrequency; // across it
    uint phase;          // the bone of its model whose phases it sways with (its limb's first: renderer::ForestBone)
    float pad1;
};
#ifdef __cplusplus
static_assert(sizeof(PlantWindFrame) == 48 + 32 * kWindGustModes + 128);
static_assert(sizeof(PlantBoneData) == 48);
#endif

// A pose: a row-major 3x4 transform of the plant's space, rest to moved.
struct PlantPose
{
    float4 row0;
    float4 row1;
    float4 row2;
};
AIR_INLINE PlantPose PlantPoseIdentity()
{
    PlantPose p;
    p.row0 = float4(1.0f, 0.0f, 0.0f, 0.0f);
    p.row1 = float4(0.0f, 1.0f, 0.0f, 0.0f);
    p.row2 = float4(0.0f, 0.0f, 1.0f, 0.0f);
    return p;
}

// A row of a ∘ b (b first): the row `r` of a's times b.
AIR_INLINE float4 PlantPoseRow(float4 r, PlantPose b)
{
    return r.x * b.row0 + r.y * b.row1 + r.z * b.row2 + float4(0.0f, 0.0f, 0.0f, r.w);
}
AIR_INLINE PlantPose PlantPoseCompose(PlantPose a, PlantPose b)
{
    PlantPose c;
    c.row0 = PlantPoseRow(a.row0, b);
    c.row1 = PlantPoseRow(a.row1, b);
    c.row2 = PlantPoseRow(a.row2, b);
    return c;
}

// The gusts' factor of the wind's speed at (x, z) (WindGust: a sum of waves travelling with the wind), this frame's or
// (previous) the frame before's.
AIR_INLINE float PlantGust(PlantWindFrame w, float x, float z, bool previous)
{
    float g = 0.0f;
    AIR_UNROLL
    for (uint i = 0u; i < kWindGustModes; ++i)
    {
        float4 m = previous ? w.previousGusts[i] : w.gusts[i];
        g += m.w * cos(m.x * x + m.y * z + m.z);
    }
    return max(1.0f + (previous ? w.previousGustiness : w.gustiness) * g, 0.1f);
}

// Whether the wind moves a plant in this frame (or, `previous`, the frame before): its bounds' sphere at its scale
// (PlantPartData::sphere) meets the view's planes. As the reference keeps off-camera plants still: out of view their
// motion shows little (in shadows, reflections and the light they pass on), and their instances need no writes.
AIR_INLINE bool PlantWindReaches(PlantWindFrame w, PlantData plant, uint sphere, bool previous)
{
    float scale = PlantScale(PlantSeed(plant.x, plant.z));
    float3 centre = float3(plant.x, plant.y + float(sphere & 0xFFFFu) * (0.01f * scale), plant.z);
    float radius = float(sphere >> 16u) * (0.01f * scale);
    bool inside = true;
    AIR_UNROLL
    for (uint i = 0u; i < 4u; ++i)
    {
        float4 p = previous ? w.previousView[i] : w.view[i];
        inside = inside && dot(float3(p.x, p.y, p.z), centre) + p.w >= -radius;
    }
    return inside;
}

// How the wind turns a bone relative to the bone above it, about its joint. `wind`: where it blows in the plant's space
// (x, z; unit), `load`: its strength times the gusts there (1: what the bones' largest angles are made for). Drag bends
// the bone downwind, with the square of the load, and it sways about that at its own frequency, along the wind and a
// little across it, its phases its plant's (`seed`) and its limb's (`bone`: PlantBoneData::phase, so that the bones of
// a limb bend together). Never beyond its largest angle: what the levels' motion groups take as the most it moves
// (PlantMergeSchedule).
AIR_INLINE PlantPose PlantBonePose(PlantBoneData b, uint bone, uint seed, float2 wind, float load, float time)
{
    float3 d = b.direction;
    float3 w = float3(wind.x, 0.0f, wind.y);
    float3 down = cross(d, w); // turning about it moves the bone's end downwind
    float size = length(down);
    if (size < 1.0e-4f || b.maxAngle <= 0.0f || load <= 0.0f)
    {
        return PlantPoseIdentity();
    }
    down = down / size;
    float3 across = cross(d, down); // turning about it moves the end across the wind
    uint h = PlantHash(seed ^ (bone * 0x9e3779b9u + 0x7f4a7c15u));
    float phase = float(h & 0xFFFFu) * (6.28318530718f / 65536.0f);
    float phase2 = float(h >> 16u) * (6.28318530718f / 65536.0f);
    float bend = min(0.5f * load * load, 0.6f) + 0.3f * load * sin(6.28318530718f * b.frequency * time + phase);
    float side = 0.15f * load * sin(6.28318530718f * b.sideFrequency * time + phase2);
    float3 r = b.maxAngle * (bend * down + side * across);
    float angle = length(r);
    if (angle < 1.0e-7f)
    {
        return PlantPoseIdentity();
    }
    float3 n = r / angle;
    angle = min(angle, b.maxAngle);
    float c = cos(angle);
    float s = sin(angle);
    float t = 1.0f - c;
    // Rodrigues' rotation about n, about the joint: x -> R (x - joint) + joint.
    float3 r0 = float3(c + t * n.x * n.x, t * n.x * n.y - s * n.z, t * n.x * n.z + s * n.y);
    float3 r1 = float3(t * n.x * n.y + s * n.z, c + t * n.y * n.y, t * n.y * n.z - s * n.x);
    float3 r2 = float3(t * n.x * n.z - s * n.y, t * n.y * n.z + s * n.x, c + t * n.z * n.z);
    float3 j = b.joint;
    PlantPose p;
    p.row0 = float4(r0, j.x - dot(r0, j));
    p.row1 = float4(r1, j.y - dot(r1, j));
    p.row2 = float4(r2, j.z - dot(r2, j));
    return p;
}

// The wind in a plant's space: where it blows (its direction turned back by the plant's yaw) and its load there.
struct PlantWind
{
    float2 direction;
    float load;
    float time;
};
AIR_INLINE PlantWind PlantWindAt(PlantWindFrame w, PlantData plant, bool previous)
{
    uint seed = PlantSeed(plant.x, plant.z);
    float yaw = PlantYaw(seed);
    float c = cos(yaw);
    float s = sin(yaw);
    float2 d = previous ? w.previousDirection : w.direction;
    PlantWind p;
    p.direction = float2(c * d.x - s * d.y, s * d.x + c * d.y);
    p.load = (previous ? w.previousStrength : w.strength) * PlantGust(w, plant.x, plant.z, previous);
    p.time = previous ? w.previousTime : w.time;
    return p;
}

// A part's rest transform and its normals' under a pose (a rotation and a move): the pose's rotation turns the normals.
AIR_INLINE PlantPartData PlantPosePart(PlantPartData part, PlantPose pose)
{
    PlantPose rest;
    rest.row0 = part.rest0;
    rest.row1 = part.rest1;
    rest.row2 = part.rest2;
    PlantPose moved = PlantPoseCompose(pose, rest);
    PlantPose normal;
    normal.row0 = part.normal0;
    normal.row1 = part.normal1;
    normal.row2 = part.normal2;
    PlantPose turn = pose;
    turn.row0.w = 0.0f;
    turn.row1.w = 0.0f;
    turn.row2.w = 0.0f;
    PlantPose turned = PlantPoseCompose(turn, normal);
    PlantPartData p = part;
    p.rest0 = moved.row0;
    p.rest1 = moved.row1;
    p.rest2 = moved.row2;
    p.normal0 = turned.row0;
    p.normal1 = turned.row1;
    p.normal2 = turned.row2;
    return p;
}

// The pose of a part the wind has moved, in its plant (Forest.Collect writes it with its TLAS instance,
// PlantInstanceData reads it): the part's rows as PlantPartData's under the wind this frame (PlantPosePart: rest and
// normal) and its rest rows the frame before (its pose then, or its rest). The plant's own transform is the shading's
// to apply (as it makes the TLAS instance's rows, PlantInstanceRows), and they hold no render origin.
struct PlantPosedRows
{
    float4 rest0;
    float4 rest1;
    float4 rest2;
    float4 normal0;
    float4 normal1;
    float4 normal2;
    float4 previous0;
    float4 previous1;
    float4 previous2;
};
#ifdef __cplusplus
static_assert(sizeof(PlantPosedRows) == 144);
#endif

#ifdef __cplusplus
} // namespace air::gpu
#endif

#endif
