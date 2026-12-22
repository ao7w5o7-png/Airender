// The clustered meshes' level of detail test (ClusterShared.h, renderer::ClusterScene; docs/architecture.md
// §8.22), shared by C++ and HLSL: the traversal's (ClusterSeed.hlsl, ClusterTraverse.hlsl) and the tests'; and
// the test that leaves groups a moving camera would not see in detail unrequested (ClusterMotionHides).
#ifndef AIR_RENDERER_CLUSTER_LOD_HLSLI
#define AIR_RENDERER_CLUSTER_LOD_HLSLI

#include "air/renderer/shader/ClusterShared.h"

float3 ClusterToWorld(ClusterInstanceData instance, float3 p)
{
    float4 q = float4(p, 1.0f);
    return float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q), dot(instance.objectToWorld2, q));
}

// The detail grid's (ClusterShared.h) cells per axis at `level`, of n at level 0.
uint ClusterDetailCells(uint n, uint level)
{
    return (n + (1u << level) - 1u) >> level;
}

// floor(v), a cell of n along an axis, clamped to the grid.
uint ClusterDetailClamp(float v, uint n)
{
    uint i = v > 0.0f ? uint(v) : 0u;
    return i < n ? i : n - 1u;
}

// Whether the world-space sphere (c, r) touches a set cell of the detail grid `grid` (ClusterShared.h), at the finest
// level whose cells are as wide as the sphere at least: 2 x 2 x 2 cells at most. A sphere holding another touches
// every set cell that one does, at its level or a coarser one, so the test keeps a cut closed. The includer defines
// DetailGridWord(grid, index), the grid's word at index.
bool ClusterDetailTouches(uint grid, float3 c, float r)
{
    float3 origin = float3(asfloat(DetailGridWord(grid, 0u)), asfloat(DetailGridWord(grid, 1u)),
                           asfloat(DetailGridWord(grid, 2u)));
    float cell = asfloat(DetailGridWord(grid, 3u));
    uint nx = DetailGridWord(grid, 4u);
    uint ny = DetailGridWord(grid, 5u);
    uint nz = DetailGridWord(grid, 6u);
    uint levels = DetailGridWord(grid, 7u);
    float3 lo = (c - float3(r, r, r) - origin) / cell;
    float3 hi = (c + float3(r, r, r) - origin) / cell;
    if (hi.x < 0.0f || hi.y < 0.0f || hi.z < 0.0f || lo.x >= float(nx) || lo.y >= float(ny) || lo.z >= float(nz))
    {
        return false;
    }
    uint level = 0u;
    while (level + 1u < levels && cell * float(1u << level) < 2.0f * r)
    {
        ++level;
    }
    nx = ClusterDetailCells(nx, level);
    ny = ClusterDetailCells(ny, level);
    nz = ClusterDetailCells(nz, level);
    float scale = 1.0f / float(1u << level);
    uint x0 = ClusterDetailClamp(lo.x * scale, nx);
    uint x1 = ClusterDetailClamp(hi.x * scale, nx);
    uint y1 = ClusterDetailClamp(hi.y * scale, ny);
    uint z1 = ClusterDetailClamp(hi.z * scale, nz);
    uint offset = DetailGridWord(grid, 8u + level);
    for (uint z = ClusterDetailClamp(lo.z * scale, nz); z <= z1; ++z)
    {
        for (uint y = ClusterDetailClamp(lo.y * scale, ny); y <= y1; ++y)
        {
            for (uint x = x0; x <= x1; ++x)
            {
                uint index = x + nx * (y + ny * z);
                if (((DetailGridWord(grid, offset + (index >> 5u)) >> (index & 31u)) & 1u) != 0u)
                {
                    return true;
                }
            }
        }
    }
    return false;
}

// Whether a simplification of `error` (object space) within the sphere (centre, radius) is fine enough
// for the camera and the detail grid's bodies: projected to the screen, at most the threshold the scale
// holds, offscreenScale times more for a sphere wholly outside the view's cone (rays leaving the view see
// it: reflections, shadows, indirect light). A sphere holding another is never outside when that one is
// not, and is nearer, so coarser levels stay at least as far from fine enough as finer ones: the cut stays
// closed. The coarsest groups' error (3.4e38) never is fine enough.
// ClusterFineEnough of a sphere (c, r) and an error in world space: the quadtrees' nodes (QuadtreeCut), which have no
// transform. `foliage`: the instance's kClusterInstanceFoliage.
bool ClusterFineEnoughWorld(ClusterTraversalConstants view, float3 c, float r, float worldError, bool foliage)
{
    float3 d = c - view.cameraPosition;
    float centreDistance = length(d);
    float scale = view.errorScale;
    if (centreDistance > r)
    {
        // Outside: the angle to the axis exceeds the cone's half angle plus the sphere's angular radius.
        float sinR = r / centreDistance;
        float cosR = sqrt(max(1.0f - sinR * sinR, 0.0f));
        if (dot(d, view.viewForward) < (view.viewCos * cosR - view.viewSin * sinR) * centreDistance)
        {
            scale /= view.offscreenScale;
        }
    }
    float distance = max(centreDistance - r, view.zNear);
    if (!(worldError * scale <= distance))
    {
        return false;
    }
    // Where bodies rest on it, no coarser than detailError whatever the camera sees: behind the camera a cut 33 cm
    // coarse let leaves through gaps between its meshes to a valley 80 m down. Finer only, so the cut stays closed.
    return view.detailError <= 0.0f || worldError <= view.detailError || foliage ||
           !ClusterDetailTouches(view.detailGrid, c, r);
}

bool ClusterFineEnough(ClusterTraversalConstants view, ClusterInstanceData instance, float3 center, float radius,
                       float error)
{
    return ClusterFineEnoughWorld(view, ClusterToWorld(instance, center), radius * instance.scale, error * instance.scale,
                                  (instance.flags & kClusterInstanceFoliage) != 0u);
}

// ClusterTraverseConstants::motionXY / motionZR: the camera's translation in a frame (xyz) and rotation (w), times
// ClusterSettings::motionLod.
float4 ClusterUnpackMotion(uint xy, uint zr)
{
    return float4(f16tof32(xy & 0xFFFFu), f16tof32(xy >> 16u), f16tof32(zr & 0xFFFFu), f16tof32(zr >> 16u));
}

// Whether a simplification of `error` within the sphere (center, radius) that is too coarse for the view need not be
// streamed in while the camera moves (ClusterSettings::motionLod; docs/architecture.md §8.22, "Speed"): its error is
// below what the camera's motion of a frame (`motion`, ClusterUnpackMotion) carries its surface across the view. That
// is the translation's part across the directions to the sphere (the least over the sphere: none where the camera
// heads into it, whose detail the eye follows) and the rotation times the sphere's distance. Where bodies rest
// (ClusterFineEnough's detail grid) it is streamed in all the same. A sphere holding another spans the directions it
// does and is nearer, so it allows less: a coarser group is never skipped where a finer one is streamed in. Nothing is
// skipped for a still camera.
bool ClusterMotionHides(ClusterTraversalConstants view, float4 motion, ClusterInstanceData instance, float3 center,
                        float radius, float error)
{
    float3 c = ClusterToWorld(instance, center);
    float r = radius * instance.scale;
    float3 d = c - view.cameraPosition;
    float centreDistance = length(d);
    float distance = max(centreDistance - r, view.zNear);
    float3 heading = float3(motion.x, motion.y, motion.z);
    float translation = length(heading);
    float across = 0.0f;
    if (translation > 0.0f && centreDistance > r)
    {
        // The sines of the angles to the translation over the sphere's directions, [angle - spread, angle + spread]
        // within [0, pi]: the least at an end.
        float angle = acos(clamp(dot(d, heading) / (centreDistance * translation), -1.0f, 1.0f));
        float spread = asin(r / centreDistance);
        float least = min(sin(max(angle - spread, 0.0f)), sin(min(angle + spread, 3.14159265f)));
        across = translation * max(least, 0.0f);
    }
    float worldError = error * instance.scale;
    if (!(worldError < across + motion.w * distance))
    {
        return false;
    }
    return view.detailError <= 0.0f || worldError <= view.detailError ||
           (instance.flags & kClusterInstanceFoliage) != 0u || !ClusterDetailTouches(view.detailGrid, c, r);
}

#endif
