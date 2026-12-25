// A cut's clusters (slots::kClusterDrawList for the camera, kClusterShadowDrawList for the sun's cascades)
// culled into views' lists (PrimaryRaster), one thread per cluster (rows of thread groups as many as the list holds,
// kRasterCullThreads), by its own sphere (slots::kClusterSlotSpheres;
// without them its group's, which bounds all of the group's clusters) (the mesh instances' meshlets, RasterMeshlets.h,
// by their own, into the camera's lists of meshlets):
//   kRasterCullFrustum  into every view firstView .. + viewCount - 1 whose frustum it touches;
//   kRasterCullEarly    into the camera's if in its frustum and not behind last frame's depth pyramid (as last
//                       frame's camera saw it), else deferred;
//   kRasterCullLate     the deferred ones not behind this frame's pyramid (of the early ones' depth), into
//                       the late list: disoccluded clusters, which the early pass's guess missed.
// The camera's cluster lists take those that split in halves from their start, the others from their end; the
// cascades' and the meshlets' lists their cutouts from their end (kRasterCounts).

#include "air/renderer/shader/SceneShared.h"
#include "air/renderer/shader/SkinningShared.h"
#include "air/renderer/shader/TerrainAccess.hlsli"
#include "air/renderer/shader/RasterShared.h"

[[vk::push_constant]] ConstantBuffer<RasterCullConstants> g : register(b0);
SamplerState gLinearWrap : register(s2);

#include "air/renderer/shader/PlantSway.hlsli"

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

// The range over the sphere (c, r) of a clip row's value over w (the sphere wholly in front of the camera): the
// values t at which the plane (row - t w) . p = 0 touches it, the roots of a t^2 - 2 b t + k = 0.
float2 ProjectedRange(float4 row, float4 w, float3 c, float r)
{
    float value = dot(row.xyz, c) + row.w;
    float depth = dot(w.xyz, c) + w.w;
    float r2 = r * r;
    float a = depth * depth - r2 * dot(w.xyz, w.xyz);
    float b = value * depth - r2 * dot(row.xyz, w.xyz);
    float k = value * value - r2 * dot(row.xyz, row.xyz);
    float d = sqrt(max(b * b - a * k, 0.0f));
    return float2(b - d, b + d) / a;
}

// Whether the sphere lies wholly behind the depth pyramid as `view` saw it: the rectangle of its projection on the
// screen and its nearest depth against the farthest depth there, read at the mip whose texels are at least a quarter as
// large as the rectangle (it then spans 5 x 5 of them at most: finer texels hide more than they cost). Off the screen,
// or reaching behind the camera, the pyramid knows nothing of it.
bool Occluded(RasterView view, float3 centre, float radius)
{
    if (dot(view.clip[3].xyz, centre) + view.clip[3].w - radius * length(view.clip[3].xyz) <= 1e-4f)
    {
        return false;
    }
    // A thousandth of the extents more, for the roots' rounding.
    float2 rangeX = ProjectedRange(view.clip[0], view.clip[3], centre, radius);
    float2 rangeY = ProjectedRange(view.clip[1], view.clip[3], centre, radius);
    float2 margin = 1e-3f * float2(rangeX.y - rangeX.x, rangeY.y - rangeY.x) + 1e-6f;
    float2 lo = float2(rangeX.x, rangeY.x) - margin;
    float2 hi = float2(rangeX.y, rangeY.y) + margin;
    float nearest = ProjectedRange(view.clip[2], view.clip[3], centre, radius).y; // reversed depth: the largest
    if (any(hi < -1.0f) || any(lo > 1.0f))
    {
        return false;
    }
    // The rectangle in the depth's pixels (y down). Mip m's texels cover 2^(m+1) of them (RasterHzb.hlsl).
    float2 size = float2(g.hzbWidth, g.hzbHeight);
    float2 pixelLo = saturate(float2(lo.x, -hi.y) * 0.5f + 0.5f) * size;
    float2 pixelHi = saturate(float2(hi.x, -lo.y) * 0.5f + 0.5f) * size;
    float2 extent = pixelHi - pixelLo;
    uint level = uint(max(ceil(log2(max(max(extent.x, extent.y), 1.0f))) - 3.0f, 0.0f));
    level = min(level, g.hzbMips - 1u);
    uint2 levelSize = ((uint2(g.hzbWidth, g.hzbHeight) - 1u) >> (level + 1u)) + 1u;
    uint2 t0 = min(uint2(pixelLo) >> (level + 1u), levelSize - 1u);
    uint2 t1 = min(uint2(pixelHi) >> (level + 1u), levelSize - 1u);
    Texture2D<float> hzb = ResourceDescriptorHeap[g.hzb];
    float farthest = 1.0f; // reversed depth: the smallest is the farthest
    for (uint y = t0.y; y <= t1.y; ++y)
    {
        for (uint x = t0.x; x <= t1.x; ++x)
        {
            farthest = min(farthest, hzb.Load(int3(x, y, level)));
        }
    }
    return nearest < farthest;
}

// Into a list of `capacity` entries from `first`: from its end where `fromEnd` (kRasterCounts).
void Append(RWStructuredBuffer<uint> counts, uint list, uint first, uint capacity, uint2 entry, bool fromEnd)
{
    RWStructuredBuffer<uint2> culled = ResourceDescriptorHeap[g.culled];
    uint at;
    InterlockedAdd(counts[fromEnd ? kRasterCounts + list : list], 1u, at);
    if (at < capacity)
    {
        culled[fromEnd ? first + capacity - 1u - at : first + at] = entry;
    }
}

// Into one of the camera's cluster lists: from its start if the cluster splits in halves (the first kRasterMaxHalves
// of them), else from its end.
void AppendCamera(RWStructuredBuffer<uint> counts, uint list, uint first, uint capacity, uint2 entry, bool halves)
{
    RWStructuredBuffer<uint2> culled = ResourceDescriptorHeap[g.culled];
    uint at = 0u;
    if (halves)
    {
        InterlockedAdd(counts[list], 1u, at);
        halves = at < kRasterMaxHalves;
    }
    if (!halves)
    {
        InterlockedAdd(counts[kRasterCounts + list], 1u, at);
    }
    if (at < capacity)
    {
        culled[halves ? first + at : first + capacity - 1u - at] = entry;
    }
}

[numthreads(64, 1, 1)] // kRasterCullThreads
void Main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint index = (groupId.y * kRasterGroupsX + groupId.x) * kRasterCullThreads + thread; // rows of groups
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
    if (index >= min(listCount, g.capacity))
    {
        return;
    }
    StructuredBuffer<uint2> list = ResourceDescriptorHeap[g.list];
    uint2 entry = list[index];
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[g.instances];
    InstanceData instance = instances[entry.x];
    float3 centre;
    float radius;
    bool meshlet = (instance.flags & (kInstanceClustered | kInstanceTerrain)) == 0u; // into lists of their own
    bool cutout = meshlet && (entry.y & kRasterMeshletCutout) != 0u; // a terrain's never
    bool halves = true; // a terrain's always (kClusterHalves: 81 vertices)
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
        // A cluster: its own sphere (else its group's). A mesh instance's meshlet (RasterMeshlet): its own; a hidden
        // instance's (a dropped leaf before its first step, a ball not thrown) none.
        float4 sphere;
        if (!meshlet)
        {
            StructuredBuffer<ClusterSlotData> slots = ResourceDescriptorHeap[g.slots];
            ClusterSlotData slot = slots[entry.y];
            if (g.spheres != kInvalidIndex)
            {
                StructuredBuffer<float4> spheres = ResourceDescriptorHeap[g.spheres];
                sphere = spheres[entry.y];
            }
            else
            {
                StructuredBuffer<ClusterGroupData> groups = ResourceDescriptorHeap[g.groups];
                ClusterGroupData group = groups[slot.group];
                sphere = float4(group.center, group.radius);
            }
            cutout = ClusterIsCutout(slot.counts);
            halves = ClusterSplitsInHalves(slot.counts);
        }
        else
        {
            if ((instance.flags & kInstanceHidden) != 0u)
            {
                return;
            }
            // A posed limb can extend beyond its bind-pose meshlet sphere. Draw it once in the camera's
            // first pass without frustum or depth-pyramid rejection until we have pose-dependent bounds.
            if ((instance.flags & kInstanceSkinned) != 0u)
            {
                if (g.mode != kRasterCullLate && g.firstView == 0u && g.viewCount != 0u)
                {
                    Append(counts, kRasterMeshletList, g.meshletFirst, g.meshletCapacity, entry, cutout);
                }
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
        [branch]
        if (g.sway != kInvalidIndex && (instance.flags & kInstanceSways) != 0u)
        {
            // Wherever the wind may take it, this frame and in the one whose depth pyramid it is held against.
            PlantSwayFrame d = LoadPlantSway(g.sway, g.swayOffset);
            PlantStand s = PlantStandOf(d, instance);
            radius += PlantReachNow(d, s, centre.y + radius - s.foot.y);
        }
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
                AppendCamera(counts, kRasterLateList, g.lateFirst, g.viewCapacity, entry, halves);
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
        else if (v == 0u)
        {
            AppendCamera(counts, 0u, 0u, g.viewCapacity, entry, halves);
        }
        else
        {
            Append(counts, v, v * g.viewCapacity, g.viewCapacity, entry, cutout);
        }
    }
}
