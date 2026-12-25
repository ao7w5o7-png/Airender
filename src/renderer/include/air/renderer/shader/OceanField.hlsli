// The sea along a ray, from its waves' fields (docs/architecture.md §8.36): what the hybrid frame's rays meet in place
// of the sea's triangles, which its TLAS leaves out (slots::kSeaRays). Built every frame for rays that find little but
// a mirror of the sky, their cluster BLAS and the rays through it were a seventh of an open sea's frame.
//
// The search is OceanSearch.hlsli's. The hit is one of the sea's instance with kSeaFieldHit for a primitive and the rest
// point for barycentrics; the shaders load it as any other (LoadSeaTriangle, SceneAccess.hlsli). A sea that is more than
// its fields (an analytic coast's swell, a mover's wake) stays in the TLAS.
//
// Shadow rays do not look for it: what they leave is above the sea, or in it, whose shadow rays look for water first
// (WaterShadow). Where the sea itself is lit, WavesHideSun looks for the waves before a low sun, which draw the glitter
// on the far sea; a higher one no wave hides.
//
// Included by SceneAccess.hlsli, whose hooks it uses. A shader that never runs in a frame without the sea's triangles
// defines AIR_SEA_RAYS 0 before it: the paths' kernels but the hybrid frame's own (PathTracerKernel.hlsli).
#ifndef AIR_RENDERER_OCEAN_FIELD_HLSLI
#define AIR_RENDERER_OCEAN_FIELD_HLSLI

#ifndef AIR_SEA_RAYS
#define AIR_SEA_RAYS 1
#endif

// HitInfo::primitive of a hit on the fields, from the air and from the water. A triangle's names a slot below 2^20 and
// a triangle below 2^8.
static const uint kSeaFieldHit = 0xFFFFFFFEu;
static const uint kSeaFieldHitBelow = 0xFFFFFFFFu;

// The sea the frame's rays find in its fields (FrameData), set by the shader's start (SetSea).
struct SeaRays
{
    uint instance; // kInvalidIndex: none, or its triangles are in the TLAS
    float level;   // the mean surface's height, relative to the render origin
    float reach;   // how far the waves rise and fall from it at most
    float3 eye;    // the camera
    float spread;  // the angle of a pixel
};
// Which side of the sea's surface the rays that start on it are on (OceanSearch::side), where the shader knows.
static float gSeaSide = 0.0f;
static bool gSeaExact = false; // which side is what the ray asks: none starts on the surface
// Where the last ray that looked for the sea started, and what it found there (OceanCrossing::start): the next often
// starts at the same point.
static float3 gSeaOrigin = float3(0.0f, 0.0f, 0.0f);
static float2 gSeaStart = float2(0.0f, 0.0f);
static bool gSeaStarted = false;
static SeaRays gSea = {kInvalidIndex, 0.0f, 0.0f, float3(0.0f, 0.0f, 0.0f), 0.0f};

void SetSea(FrameData f)
{
    gSea.instance = f.seaInstance;
    gSea.level = f.seaLevel;
    gSea.reach = f.seaReach;
    gSea.eye = f.camera.position.xyz;
    gSea.spread = 2.0f * f.camera.position.w / float(f.height);
}

bool IsSeaFieldHit(InstanceData instance, uint primitive)
{
#if AIR_SEA_RAYS
    return primitive >= kSeaFieldHit && (instance.flags & kInstanceOcean) != 0u;
#else
    return false;
#endif
}

// The search's hooks (OceanSearch.hlsli): the cascades' mips, by the shallow water's factors where the ray crosses.
static OceanHeader gSeaHeader;
static OceanShallow gSeaShallow;
void OceanSearchStart(float2 rest)
{
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(LoadInstance(gSea.instance).indexBuffer)];
    gSeaHeader = OceanLoadHeader(info);
    gSeaShallow = OceanShallowAt(gSeaHeader, rest);
}
// OceanDisplacementAt from the nearest mip alone: the fields are 32-bit floats, whose filtering is most of what a search
// costs. A cascade whose tile is no more than 4 texels there (its waves are shorter than those) adds nothing.
float3 OceanSearchDisplacement(float2 rest, float footprint)
{
    Texture2DArray<float4> field = ResourceDescriptorHeap[NonUniformResourceIndex(gSeaHeader.displacement)];
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    for (uint c = 0u; c < gSeaHeader.surface.cascades; ++c)
    {
        float mip = round(OceanFootprintMip(gSeaHeader.surface, c, footprint));
        if (mip + 2.0f < float(gSeaHeader.surface.mips - 1u))
        {
            float3 d = field.SampleLevel(gLinearWrap, OceanTexcoord(gSeaHeader.surface, c, rest), mip).xyz;
            float side = OceanComponent(gSeaShallow.horizontal, c);
            sum += d * float3(side, OceanComponent(gSeaShallow.vertical, c), side);
        }
    }
    return sum;
}
#include "air/renderer/shader/OceanSearch.hlsli"

// A ray's closest hit `hit` over the TLAS, or the sea's where its waves lie before it; `any`: whether they do, not where.
HitInfo ClosestWithSea(HitInfo hit, float3 origin, float3 direction, float tMax, bool any)
{
#if AIR_SEA_RAYS
    [branch]
    if (gSea.instance != kInvalidIndex)
    {
        InstanceData sea = LoadInstance(gSea.instance);
        OceanSearch s;
        s.origin = origin - float3(sea.objectToWorld0.w, sea.objectToWorld1.w, sea.objectToWorld2.w);
        s.direction = direction;
        s.farthest = hit.hit ? hit.t : tMax;
        s.level = gSea.level - sea.objectToWorld1.w;
        s.reach = gSea.reach;
        s.pixel = gSeaExact ? 0.0f : max(gSea.spread * length(origin - gSea.eye), 0.002f);
        s.side = gSeaSide;
        s.any = any;
        s.started = gSeaStarted && all(origin == gSeaOrigin);
        s.start = gSeaStart;
        OceanCrossing crossing = FindOceanCrossing(s);
        if (crossing.started)
        {
            gSeaStarted = true;
            gSeaOrigin = origin;
            gSeaStart = crossing.start;
        }
        if (crossing.found)
        {
            hit.hit = true;
            hit.t = crossing.t;
            hit.instance = gSea.instance;
            hit.primitive = crossing.below ? kSeaFieldHitBelow : kSeaFieldHit;
            hit.barycentrics = crossing.rest;
        }
    }
#endif
    return hit;
}

HitInfo ClosestWithSea(HitInfo hit, float3 origin, float3 direction, float tMax)
{
    return ClosestWithSea(hit, origin, direction, tMax, false);
}

// Whether a wave hides the sun, along `direction`, from `origin` on the sea's surface: none does from a sun as high as
// kOceanSearchLeaves (Integrator.hlsli's hook).
bool WavesHideSun(float3 origin, float3 direction)
{
#if AIR_SEA_RAYS
    [branch]
    if (gSea.instance != kInvalidIndex && direction.y < kOceanSearchLeaves)
    {
        HitInfo none;
        none.hit = false;
        none.t = -1.0f;
        none.instance = kInvalidIndex;
        none.primitive = 0u;
        none.barycentrics = float2(0.0f, 0.0f);
        gSeaSide = 1.0f;
        HitInfo wave = ClosestWithSea(none, origin, direction, 1e30f, true);
        gSeaSide = 0.0f;
        return wave.hit && wave.primitive == kSeaFieldHit;
    }
#endif
    return false;
}

// The triangle LoadTriangle gives for a hit on the fields, met along `direction`: one in the surface's tangent plane
// there, its first vertex the hit (`barycentrics`, the hit's, become that vertex's).
void LoadSeaTriangle(InstanceData sea, HitInfo hit, float3 direction, out Vertex v0, out Vertex v1, out Vertex v2,
                     out uint material, inout float2 barycentrics)
{
    float2 rest = hit.barycentrics;
    float footprint = max(hit.t * kOceanSearchFootprint, kOceanSearchFinest);
    ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(sea.indexBuffer)];
    OceanHeader h = OceanLoadHeader(info);
    OceanShallow shallow = OceanShallowAt(h, rest);
    Texture2DArray<float4> displacement = ResourceDescriptorHeap[NonUniformResourceIndex(h.displacement)];
    Texture2DArray<float4> derivatives = ResourceDescriptorHeap[NonUniformResourceIndex(h.derivatives)];
    float3 at = float3(rest.x, h.surface.seaLevel, rest.y);
    float4 g = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float jxz = 0.0f;
    for (uint c = 0u; c < h.surface.cascades; ++c)
    {
        float mip = OceanFootprintMip(h.surface, c, footprint);
        if (mip < float(h.surface.mips - 1u))
        {
            float3 uv = OceanTexcoord(h.surface, c, rest);
            float4 d = displacement.SampleLevel(gLinearWrap, uv, mip);
            float4 s = derivatives.SampleLevel(gLinearWrap, uv, mip);
            float up = OceanComponent(shallow.vertical, c);
            float side = OceanComponent(shallow.horizontal, c);
            at += float3(d.x * side, d.y * up, d.z * side);
            g += float4(s.x * up, s.y * up, s.z * side, s.w * side);
            jxz += d.w * side;
        }
    }
    float3 n = normalize(OceanNormal(g.x, g.y, g.z, g.w, jxz));
    // The side it was met from: near a crest's edge the plane there may lean past the ray.
    float facing = hit.primitive == kSeaFieldHit ? -1.0f : 1.0f;
    float cosine = facing * dot(n, direction);
    n = cosine < 0.01f ? normalize(n + (facing * (0.01f - cosine)) * direction) : n;
    float3 e1 = normalize(float3(0.0f, -n.z, n.y));
    float3 e2 = cross(n, e1);
    v0.position = at;
    v0.normal = n;
    v0.u = rest.x;
    v0.v = rest.y;
    v1 = v0;
    v1.position += e1;
    v1.u += e1.x;
    v1.v += e1.z;
    v2 = v0;
    v2.position += e2;
    v2.u += e2.x;
    v2.v += e2.z;
    material = sea.materialIndex;
    barycentrics = float2(0.0f, 0.0f);
}

#endif
