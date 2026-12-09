// A cut's clusters (slots::kClusterDrawList for the camera, kClusterShadowDrawList for the sun's cascades)
// culled into views' lists (PrimaryRaster), one thread per cluster, by the sphere of its group (the mesh instances'
// meshlets, RasterMeshlets.h, by their own, into the camera's lists of meshlets):
//   kRasterCullFrustum  into every view firstView .. + viewCount - 1 whose frustum it touches;
//   kRasterCullEarly    into the camera's if in its frustum and not behind last frame's depth pyramid (as last
//                       frame's camera saw it), else deferred;
//   kRasterCullLate     the deferred ones not behind this frame's pyramid (of the early ones' depth), into
//                       the late list: disoccluded clusters, which the early pass's guess missed.

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/TerrainAccess.hlsli"
#include "RasterShared.h"

[[vk::push_constant]] ConstantBuffer<RasterCullConstants> g : register(b0);

AIR_CONST uint kRasterViewBytes = 176u; // sizeof(RasterView)

RasterView LoadView(uint index)
{
    ByteAddressBuffer views = ResourceDescriptorHeap[g.views];
    return views.Load<RasterView>(g.viewsOffset + index * kRasterViewBytes);
}

bool InFrustum(RasterView view, float3 centre, float radius)
{
    for (uint p = 0u; p < view.planeCount; ++p)
    {
        if (dot(view.planes[p].xyz, centre) + view.planes[p].w < -radius)
        {
            return false;
        }
    }
    return true;
}

// Whether the sphere lies wholly behind the depth pyramid as `view` saw it: the rectangle of its bounding box
// on the screen and the box's nearest depth against the farthest depth there, read at the mip whose texels
// are at least as large as the rectangle (it then spans 2 x 2 of them at most). Off the screen, or reaching
// behind the camera, the pyramid knows nothing of it.
bool Occluded(RasterView view, float3 centre, float radius)
{
    float2 lo = float2(1e30f, 1e30f);
    float2 hi = float2(-1e30f, -1e30f);
    float nearest = 0.0f; // reversed depth: the largest is the nearest
    for (uint k = 0u; k < 8u; ++k)
    {
        float3 corner = centre + radius * float3((k & 1u) != 0u ? 1.0f : -1.0f, (k & 2u) != 0u ? 1.0f : -1.0f,
                                                 (k & 4u) != 0u ? 1.0f : -1.0f);
        float4 p = float4(corner, 1.0f);
        float4 clip = float4(dot(view.clip[0], p), dot(view.clip[1], p), dot(view.clip[2], p), dot(view.clip[3], p));
        if (clip.w <= 1e-4f)
        {
            return false;
        }
        float3 ndc = clip.xyz / clip.w;
        lo = min(lo, ndc.xy);
        hi = max(hi, ndc.xy);
        nearest = max(nearest, ndc.z);
    }
    if (any(hi < -1.0f) || any(lo > 1.0f))
    {
        return false;
    }
    // The rectangle in the depth's pixels (y down). Mip m's texels cover 2^(m+1) of them (RasterHzb.hlsl).
    float2 size = float2(g.hzbWidth, g.hzbHeight);
    float2 pixelLo = saturate(float2(lo.x, -hi.y) * 0.5f + 0.5f) * size;
    float2 pixelHi = saturate(float2(hi.x, -lo.y) * 0.5f + 0.5f) * size;
    float2 extent = pixelHi - pixelLo;
    uint level = uint(max(ceil(log2(max(max(extent.x, extent.y), 1.0f))) - 1.0f, 0.0f));
    level = min(level, g.hzbMips - 1u);
    uint2 levelSize = ((uint2(g.hzbWidth, g.hzbHeight) - 1u) >> (level + 1u)) + 1u;
    uint2 t0 = min(uint2(pixelLo) >> (level + 1u), levelSize - 1u);
    uint2 t1 = min(uint2(pixelHi) >> (level + 1u), levelSize - 1u);
    Texture2D<float> hzb = ResourceDescriptorHeap[g.hzb];
    float farthest = min(min(hzb.Load(int3(t0, level)), hzb.Load(int3(uint2(t1.x, t0.y), level))),
                         min(hzb.Load(int3(uint2(t0.x, t1.y), level)), hzb.Load(int3(t1, level))));
    return nearest < farthest;
}

// Into a list of `capacity` entries from `first`: a cutout's from its end (kRasterCounts).
void Append(RWStructuredBuffer<uint> counts, uint list, uint first, uint capacity, uint2 entry, bool cutout)
{
    RWStructuredBuffer<uint2> culled = ResourceDescriptorHeap[g.culled];
    uint at;
    InterlockedAdd(counts[cutout ? kRasterCounts + list : list], 1u, at);
    if (at < capacity)
    {
        culled[cutout ? first + capacity - 1u - at : first + at] = entry;
    }
}

[numthreads(64, 1, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> counts = ResourceDescriptorHeap[g.counts];
    // The late pass's list is the early pass's deferred clusters, counted in `counts`.
    uint listCount;
    if (g.mode == kRasterCullLate)
    {
        listCount = counts[kRasterDeferredCount];
    }
    else
    {
        StructuredBuffer<uint> cutCount = ResourceDescriptorHeap[g.listCount];
        listCount = cutCount[0];
    }
    if (id.x >= min(listCount, g.capacity))
    {
        return;
    }
    StructuredBuffer<uint2> list = ResourceDescriptorHeap[g.list];
    uint2 entry = list[id.x];
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    InstanceData instance = instances[entry.x];
    float3 centre;
    float radius;
    bool meshlet = (instance.flags & (kInstanceClustered | kInstanceTerrain)) == 0u; // into lists of their own
    bool cutout = meshlet && (entry.y & kRasterMeshletCutout) != 0u; // a terrain's never
    if ((instance.flags & kInstanceTerrain) != 0u)
    {
        // The terrain's slot: its node's sphere (TerrainHeader::boundsOffset), moved by the instance's translation.
        ByteAddressBuffer info = ResourceDescriptorHeap[NonUniformResourceIndex(instance.indexBuffer)];
        float4 sphere = TerrainSlotSphere(info, entry.y);
        centre = sphere.xyz + float3(instance.objectToWorld0.w, instance.objectToWorld1.w, instance.objectToWorld2.w);
        radius = sphere.w;
    }
    else
    {
        // A cluster: its group's sphere. A mesh instance's meshlet (RasterMeshlet): its own; a hidden instance's (a
        // dropped leaf before its first step, a ball not thrown) none.
        float4 sphere;
        if (!meshlet)
        {
            StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[g.slots];
            StructuredBuffer<ClusterGroupData> groups = ResourceDescriptorHeap[g.groups];
            ClusterSlotData slot = slots[entry.y];
            ClusterGroupData group = groups[slot.group];
            sphere = float4(group.center, group.radius);
            cutout = ClusterIsCutout(slot.counts);
        }
        else
        {
            if ((instance.flags & kInstanceHidden) != 0u)
            {
                return;
            }
            StructuredBuffer<RasterMeshlet> meshlets = ResourceDescriptorHeap[g.meshlets];
            RasterMeshlet meshlet = meshlets[entry.y & ~kRasterMeshletCutout];
            sphere = float4(meshlet.center, meshlet.radius);
        }
        float4 c = float4(sphere.xyz, 1.0f);
        centre = float3(dot(instance.objectToWorld0, c), dot(instance.objectToWorld1, c),
                        dot(instance.objectToWorld2, c));
        float3 column0 = float3(instance.objectToWorld0.x, instance.objectToWorld1.x, instance.objectToWorld2.x);
        float3 column1 = float3(instance.objectToWorld0.y, instance.objectToWorld1.y, instance.objectToWorld2.y);
        float3 column2 = float3(instance.objectToWorld0.z, instance.objectToWorld1.z, instance.objectToWorld2.z);
        radius = sphere.w * sqrt(max(dot(column0, column0), max(dot(column1, column1), dot(column2, column2))));
    }

    if (g.mode == kRasterCullLate)
    {
        if (!Occluded(LoadView(0u), centre, radius))
        {
            if (meshlet)
            {
                Append(counts, kRasterMeshletLateList, g.meshletFirst + g.meshletCapacity, g.meshletCapacity, entry,
                       cutout);
            }
            else
            {
                Append(counts, kRasterLateList, g.lateFirst, g.viewCapacity, entry, cutout);
            }
        }
        return;
    }
    for (uint v = g.firstView; v < g.firstView + g.viewCount; ++v)
    {
        if (!InFrustum(LoadView(v), centre, radius))
        {
            continue;
        }
        if (g.mode == kRasterCullEarly && g.hzb != kInvalidIndex && Occluded(LoadView(kRasterPreviousView), centre, radius))
        {
            RWStructuredBuffer<uint2> deferred = ResourceDescriptorHeap[g.deferred];
            uint at;
            InterlockedAdd(counts[kRasterDeferredCount], 1u, at);
            if (at < g.viewCapacity + g.meshletCapacity)
            {
                deferred[at] = entry;
            }
            continue;
        }
        if (meshlet) // the camera's only
        {
            Append(counts, kRasterMeshletList, g.meshletFirst, g.meshletCapacity, entry, cutout);
        }
        else
        {
            Append(counts, v, v * g.viewCapacity, g.viewCapacity, entry, cutout);
        }
    }
}
