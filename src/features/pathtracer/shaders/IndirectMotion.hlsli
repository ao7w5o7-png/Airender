// Requires Camera.hlsli. The previous camera is already rebased to the current render origin.
#ifndef AIR_PT_INDIRECT_MOTION_HLSLI
#define AIR_PT_INDIRECT_MOTION_HLSLI

// The stored motion starts at the jittered ray. The reservoir keeps ray distance, whereas
// the motion's signed change is along the view axes. Return the prior point and its ray
// distance, or zero if the point was behind the previous camera.
float4 IndirectPreviousPoint(CameraData previous, float2 size, float2 samplePixel, float depth, float4 guide)
{
    float z = depth + guide.z;
    if (!(z > 0.0f))
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float3 ray = CameraRayDirection(previous, samplePixel + float2(guide.x, guide.y), size);
    float cosine = dot(ray, Xyz(previous.forward));
    if (!(cosine > 1e-6f))
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float distance = z / cosine;
    return float4(Xyz(previous.position) + ray * distance, distance);
}

#ifndef __cplusplus
float4 IndirectMotionGuide(uint index, uint2 pixel, uint withDepth)
{
    if (withDepth != 0u)
    {
        Texture2D<float4> guide = ResourceDescriptorHeap[index];
        float4 v = guide.Load(int3(pixel, 0));
        v.w = v.w > 1.5f ? 0.0f : v.w; // thin geometry (StoreMotion) is no tracked instance
        return v;
    }
    Texture2D<float2> motion = ResourceDescriptorHeap[index];
    return float4(motion.Load(int3(pixel, 0)), 0.0f, 0.0f);
}
#endif

#endif
