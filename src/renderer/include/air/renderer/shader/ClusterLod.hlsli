// The clustered meshes' level of detail test (ClusterShared.h, renderer::ClusterScene; docs/architecture.md
// §8.22), shared by C++ and HLSL: the traversal's (ClusterSeed.hlsl, ClusterTraverse.hlsl) and the tests'.
#ifndef AIR_RENDERER_CLUSTER_LOD_HLSLI
#define AIR_RENDERER_CLUSTER_LOD_HLSLI

#include "air/renderer/shader/ClusterShared.h"

float3 ClusterToWorld(ClusterInstanceData instance, float3 p)
{
    float4 q = float4(p, 1.0f);
    return float3(dot(instance.objectToWorld0, q), dot(instance.objectToWorld1, q), dot(instance.objectToWorld2, q));
}

// Whether a simplification of `error` (object space) within the sphere (centre, radius) is fine enough
// for the camera: projected to the screen, at most the threshold the scale holds, offscreenScale times
// more for a sphere wholly outside the view's cone (rays leaving the view see it: reflections, shadows,
// indirect light). A sphere holding another is never outside when that one is not, and is nearer, so
// coarser levels stay at least as far from fine enough as finer ones: the cut stays closed. The coarsest
// groups' error (3.4e38) never is fine enough.
bool ClusterFineEnough(ClusterTraversalConstants view, ClusterInstanceData instance, float3 center, float radius,
                       float error)
{
    float3 c = ClusterToWorld(instance, center);
    float r = radius * instance.scale;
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
    return error * instance.scale * scale <= distance;
}

#endif
