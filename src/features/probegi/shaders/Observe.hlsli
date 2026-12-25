// Probe GI: the voxels from what the camera sees (ProbeGiShared.h, kSourceDepth). Each frame, per cascade:
//   ObserveSelect   per brick: those the views may show (or the cascade moved into), listed for the next two.
//   ObserveUpdate   per voxel, in every view that holds it (the camera's, and the auxiliary face of a cube around it
//                   this frame: renderer::slots::kAuxView): what the view's depth says of it (in front of the surface
//                   it shows, within thickness behind it, or far behind: occluded), and the nearest surface point found
//                   (the point the view shows on the voxel's ray, the foot of the perpendicular on that pixel's tangent
//                   plane, the point a ray through a random spot in the voxel shows); the remembered state kept where
//                   its check point still holds (off screen, hidden, on what the view shows, or too small for the view
//                   to tell) and the more trusted or nearer of the two taken; the auxiliary views only where the
//                   camera's does not observe the voxel; a neighbour's nearer check point taken over (one step of a
//                   flood a frame); a check point in the voxel shown where a view's pixel there shows the surface.
//                   Then the distance field, the fog, and which voxels hold a surface: slots freed, voxels marked for
//                   new ones.
//   ObserveSurface  per voxel: marked ones get slots; those whose surface a view shows take its albedo, normal, plane
//                   and direct light into their faces; the bricks rays must look into.
//   VoxelizeBricks  x3, as for triangles.
// A cascade that moved starts the voxels it did not cover as fog, or as empty where the next coarser cascade saw
// nothing near.
#ifndef AIR_PROBE_GI_OBSERVE_HLSLI
#define AIR_PROBE_GI_OBSERVE_HLSLI

#include "VoxelTrace.hlsli"

[[vk::push_constant]] ConstantBuffer<ObserveTable> gTable : register(b0);
static ObserveConstants g; // the cascade's a thread observes (UseCascade)

void UseCascade(uint slot)
{
    ByteAddressBuffer table = ResourceDescriptorHeap[gTable.table];
    g = table.Load<ObserveConstants>(gTable.offset + slot * kObserveConstantsBytes);
}

static const float kSkyDepth = 65000.0f;     // view depths from here on are the sky
static const float kNearDepth = 0.01f;       // metres: closer to the camera nothing is observed
static const float kFaceThreshold = 0.2f;    // a surface shows on the faces whose axis its normal faces by more than this
static const float kCameraClearance = 2.0f;  // voxels around the camera taken as empty (Chebyshev)

ObserveView LoadView(uint index)
{
    ByteAddressBuffer views = ResourceDescriptorHeap[g.views];
    return views.Load<ObserveView>(g.viewsOffset + index * 128u); // sizeof(ObserveView)
}

struct Geometry
{
    uint state;
    bool hasPoint; // `offset` holds a check point
    bool inside;   // behind the surface
    bool seen;     // a view shows its surface this frame: `view`
    uint view;
    float3 offset; // the check point from the voxel's centre, voxels
};

uint Rank(Geometry v)
{
    return v.state >= kStatePropagated ? 2u : v.state;
}

float PointDistance(Geometry v)
{
    return v.hasPoint ? length(v.offset) : 1e30f;
}

uint PackGeometry(Geometry v)
{
    uint bits = (v.state & kObserveStateMask) << kObserveStateShift;
    if (v.hasPoint)
    {
        int3 q = clamp(int3(round(v.offset * kObservePointScale)), -127, 127);
        bits |= (uint(q.x) & 0xFFu) | ((uint(q.y) & 0xFFu) << 8) | ((uint(q.z) & 0xFFu) << 16) | kObservePoint;
    }
    bits |= v.inside ? kObserveInside : 0u;
    bits |= v.seen ? kObserveSeen | (min(v.view, 3u) << kObserveSeenView) : 0u;
    return bits;
}

Geometry UnpackGeometry(uint bits)
{
    Geometry v;
    v.state = (bits >> kObserveStateShift) & kObserveStateMask;
    v.hasPoint = (bits & kObservePoint) != 0u;
    v.inside = (bits & kObserveInside) != 0u;
    v.seen = (bits & kObserveSeen) != 0u;
    v.view = bits >> kObserveSeenView;
    int3 q = int3(asint(bits << 24), asint(bits << 16), asint(bits << 8)) >> 24; // sign-extended bytes
    v.offset = float3(q) / kObservePointScale;
    return v;
}

Geometry MakeGeometry(uint state)
{
    Geometry v;
    v.state = state;
    v.hasPoint = false;
    v.inside = false;
    v.seen = false;
    v.view = 0u;
    v.offset = float3(0.0f, 0.0f, 0.0f);
    return v;
}

bool InCube(float3 offset, float margin)
{
    return all(abs(offset) <= 0.5f + margin);
}

bool Kept(int3 local)
{
    int3 keep = int3(g.keepX, g.keepY, g.keepZ);
    return g.incremental != 0u && all(local >= keep) && all(local < keep + int(kVoxelResolution));
}

// The voxel (storage coordinates) of a thread of the group of listed brick `brick` (ObserveSelect.hlsl); its cascade
// becomes the one observed (g).
uint3 ListedVoxel(uint brick, uint3 thread)
{
    StructuredBuffer<uint> list = ResourceDescriptorHeap[gTable.brickList];
    uint b = list[brick];
    UseCascade(b >> 15);
    return uint3(b & 31u, (b >> 5) & 31u, (b >> 10) & 31u) * kVoxelBrick + thread;
}

// Storage coordinates -> coordinates relative to the cascade's origin.
int3 LocalOf(uint3 storage, int3 origin)
{
    return int3((storage - uint3(origin & int(kVoxelResolution - 1u))) & (kVoxelResolution - 1u));
}

float2 ViewSize(ObserveView view)
{
    return float2(view.width, view.height);
}

// Pixel position of a world point in the view, its depth in .z (CameraProject).
float3 ViewProject(ObserveView view, float3 p)
{
    return CameraProject(view.camera, p, ViewSize(view));
}

// The pixel whose sample lies nearest a projected position (pixel centres at i + 0.5, the samples at
// i + 0.5 + jitter).
int2 PixelOf(ObserveView view, float2 projected)
{
    return clamp(int2(floor(projected - view.jitter)), int2(0, 0), int2(view.width, view.height) - 1);
}

bool OnScreen(ObserveView view, float3 s)
{
    return s.z > kNearDepth && all(s.xy >= 0.0f) && all(s.xy < ViewSize(view));
}

float LoadDepth(ObserveView view, int2 pixel)
{
    Texture2D<float> depth = ResourceDescriptorHeap[view.depth];
    return depth.Load(int3(pixel, 0));
}

// Metres a pixel of the view spans at view depth z.
float ViewFootprint(ObserveView view, float z)
{
    return 2.0f * view.camera.position.w * max(z, kNearDepth) / float(view.height);
}

// The surface the view shows along its ray through p, at the view depth of the pixel there.
float3 SurfaceOnRay(ObserveView view, float3 p, float viewDepth)
{
    float3 d = normalize(p - view.camera.position.xyz);
    return view.camera.position.xyz + d * (viewDepth / max(dot(d, view.camera.forward.xyz), 1e-4f));
}

// The surface point a pixel shows: its sample (the pixel's centre moved by the view's jitter) at its view depth.
// Exact wherever the view's pixels are large, unlike the point at that depth on another ray through the pixel.
float3 PixelSurface(ObserveView view, int2 pixel, float viewDepth)
{
    float3 d = CameraRay(view.camera, float2(pixel) + 0.5f + view.jitter, ViewSize(view));
    return view.camera.position.xyz + d * (viewDepth / max(dot(d, view.camera.forward.xyz), 1e-6f));
}

// Whether the view sees past p: each of the 2 x 2 pixels around it shows something farther than p by more than
// `voxels` voxels and `pixels` of its pixels' footprint there, or the sky. One pixel showing something nearer keeps
// p (a silhouette, a grazing surface: their depth changes much from pixel to pixel), and only a view whose pixels
// there span half a voxel at most says so: a coarser one misses thin surfaces between its samples, and each
// auxiliary view, every few frames, took away what the camera had found (the voxels flickered).
bool SeesPast(ObserveView view, float3 p, float voxelSize, float voxels, float pixels)
{
    float3 s = ViewProject(view, p);
    if (!OnScreen(view, s))
    {
        return false;
    }
    float footprint = ViewFootprint(view, s.z);
    if (footprint > 0.5f * voxelSize)
    {
        return false;
    }
    Texture2D<float> depth = ResourceDescriptorHeap[view.depth];
    float4 d = depth.GatherRed(gPointClamp, (s.xy - view.jitter) / ViewSize(view));
    d = select(d > 0.0f, d, (float4)1e30f); // nothing rendered there: no evidence
    float nearest = min(min(d.x, d.y), min(d.z, d.w));
    return nearest < 1e30f && nearest > s.z + voxels * voxelSize + pixels * footprint;
}

// Whether a remembered surface point still holds in the view: off screen, hidden behind what it shows there, on it,
// or too small for the view to tell.
bool PointHolds(ObserveView view, float3 p, float voxelSize)
{
    return !SeesPast(view, p, voxelSize, 0.75f, 2.0f);
}

bool PointHoldsInViews(float3 p, float voxelSize)
{
    for (uint i = 0u; i < g.viewCount; ++i)
    {
        if (!PointHolds(LoadView(i), p, voxelSize))
        {
            return false;
        }
    }
    return true;
}

#endif
